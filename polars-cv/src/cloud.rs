//! The transport behind every path-based read: local files, the
//! `object_store` backends (S3, GCS, Azure) and HTTP(S), configured by
//! `CloudOptions`.
//!
//! This module provides support for reading files from:
//! - Local filesystem (file:// or absolute/relative paths)
//! - Amazon S3 (s3://, s3a://)
//! - Google Cloud Storage (gs://, gcs://)
//! - Azure Blob Storage (az://, azure://, adl://, abfs://, abfss://)
//! - HTTP/HTTPS URLs (http://, https://)
//!
//! Credentials are resolved using the default chain:
//! 1. Explicit options passed via `CloudOptions` (see below)
//! 2. Environment variables (AWS_ACCESS_KEY_ID, GOOGLE_APPLICATION_CREDENTIALS, etc.)
//! 3. Instance metadata / IAM roles
//!
//! # Who builds the store
//!
//! For the object-store schemes this module builds **nothing**: it
//! translates our options ([`polars_options`]) and hands them to
//! `polars-io`'s [`build_object_store`], which owns a store cache,
//! credential-expiry refresh and rebuild-on-error retry. That is not a detail —
//! this crate previously built a store per *file*, so every image paid a fresh
//! DNS lookup, TLS handshake and connection pool, and under the streaming engine
//! it paid them again on every morsel.
//!
//! `http(s)://` is the exception, and deliberately: polars does not cache HTTP
//! stores (only Aws/Gcp/Azure take a cache key), which suits reading a few large
//! Parquet files and not many small images. That path keeps its own pooled
//! [`http_client`].
//!
//! # What is shared, and with whom
//!
//! A plugin links its **own copy** of polars, polars-io included, so
//! everything this module borrows from polars is the plugin's copy: the
//! object-store cache, the concurrency semaphore (`with_concurrency_budget`)
//! and the async runtime (`polars_core::runtime::ASYNC`). They are shared by
//! every read the plugin makes, across calls, morsels and queries, and by
//! nothing in the host: polars' own scans keep their own cache, semaphore and
//! runtime. Both copies read the same environment variables, so
//! `POLARS_CONCURRENCY_BUDGET` bounds the plugin's requests and, separately,
//! the host's. Each other mention of "shared" below means plugin-wide.
//!
//! The plugin runs **one** async runtime, polars' `ASYNC` (sized by
//! `POLARS_ASYNC_THREAD_COUNT`), which polars-io's stores already spawn onto
//! (DNS resolution, credential refresh). Every read here runs there:
//! `fetch::Fetcher` spawns each one on it ([`read_remote_budgeted`]), and
//! `clippy.toml` refuses building another runtime
//! (`tests/test_async_runtime.py` counts the threads).
//!
//! `CloudOptions.config` is a generic pass-through map keyed by
//! `object_store`'s own configuration keys (e.g. `aws_region`,
//! `google_service_account`, `google_application_credentials`,
//! `azure_storage_account_name`). Entries are validated against the backend's
//! own key vocabulary and then handed to polars — validated *by us* because
//! polars silently drops keys it does not recognise, which would turn a
//! misspelled option into a request that quietly does the wrong thing.
//!
//! Two keys are reserved and handled explicitly rather than passed through:
//! - `anonymous` → skip request signing for public buckets (S3, GCS, Azure).
//! - `bearer_token` → install a pre-obtained OAuth access token as a static
//!   GCS credential. This is the escape hatch for credential types
//!   `object_store` cannot parse natively (e.g. workforce/federated
//!   `external_account_authorized_user` Application Default Credentials): mint
//!   a token out of band and hand it over directly.

use object_store::aws::AmazonS3ConfigKey;
use object_store::azure::AzureConfigKey;
use object_store::gcp::GoogleConfigKey;
use object_store::path::Path as ObjectPath;
use object_store::ObjectStoreExt;
use polars::io::cloud::{build_object_store, CloudOptions as PlCloudOptions, CloudType};
use polars::io::pl_async::with_concurrency_budget;
use polars_utils::pl_path::{CloudScheme, PlRefPath};
use std::collections::HashMap;
use std::path::PathBuf;
use std::str::FromStr;
use thiserror::Error;
use url::Url;

use crate::fetch::PathPolicy;

/// Errors that can occur during cloud file operations.
#[derive(Error, Debug)]
pub enum CloudError {
    #[error("Failed to parse URL: {0}")]
    UrlParse(String),

    #[error("Failed to read file: {0}")]
    ReadError(String),

    #[error("Failed to build object store: {0}")]
    StoreError(String),
}

/// Cloud storage options for explicit credential configuration.
///
/// `config` holds pass-through options keyed by `object_store`'s native
/// configuration keys; the reserved `anonymous`, `bearer_token`, and
/// `token_command` inputs are lifted out into their own fields (see the module
/// docs).
#[derive(Clone, Default)]
pub struct CloudOptions {
    /// Options forwarded verbatim to the backend builder via `with_config`,
    /// keyed by `object_store`'s native config keys.
    pub config: HashMap<String, String>,
    /// Pre-obtained OAuth bearer token, installed as a static GCS credential.
    pub bearer_token: Option<String>,
    /// Argument vector of the program whose stdout is an OAuth access token,
    /// run (without a shell) to obtain a bearer credential for
    /// federated/brokered setups object_store can't load itself. Never empty,
    /// and `[0]` names the program ([`parse_token_command`]).
    pub token_command: Option<Vec<String>>,
    /// Skip request signing for public buckets (opt-in; default: signed
    /// requests using the credential chain).
    pub anonymous: Option<bool>,
}

/// Option names and the kind of credential, never a value: `config` carries
/// access keys and SAS tokens under names this module does not enumerate, so
/// every value is withheld, not only the ones known to be secret.
impl std::fmt::Debug for CloudOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut keys: Vec<&String> = self.config.keys().collect();
        keys.sort_unstable();
        f.debug_struct("CloudOptions")
            .field("config", &format_args!("{keys:?} (values withheld)"))
            .field(
                "bearer_token",
                &self
                    .bearer_token
                    .as_ref()
                    .map(|_| format_args!("<redacted>")),
            )
            .field("token_command", &self.token_command)
            .field("anonymous", &self.anonymous)
            .finish()
    }
}

impl CloudOptions {
    /// Create options from the wire map (string key/value pairs from Python).
    ///
    /// Most keys pass straight through to `config` using `object_store`'s
    /// native names. Three keys are reserved (`anonymous`, `bearer_token`,
    /// `token_command`), and a handful of historical polars-cv field names are
    /// translated to their canonical `object_store` equivalents for backwards
    /// compatibility. When a legacy name and its canonical name are both
    /// present, the explicit canonical value wins.
    ///
    /// Fallible because `token_command` is a JSON-encoded argument vector and
    /// the shape it had before it (a shell string) is refused here, not read
    /// as a program's name, and because `anonymous` is `"true"` or `"false"`
    /// and nothing else: any other spelling once read as `false`.
    pub fn from_map(map: &HashMap<String, String>) -> Result<Self, String> {
        let mut config: HashMap<String, String> = HashMap::new();

        // Pass 1: legacy field names -> canonical keys (lower precedence).
        for (k, v) in map {
            let canonical = match k.as_str() {
                // Historically a *path* to a service-account JSON file.
                "gcs_service_account_key" => "google_service_account",
                "azure_storage_account" => "azure_storage_account_name",
                "azure_storage_access_key" => "azure_storage_account_key",
                _ => continue,
            };
            config.insert(canonical.to_string(), v.clone());
        }

        // Pass 2: reserved keys + verbatim pass-through (higher precedence, so
        // an explicit canonical key overrides a legacy alias from pass 1).
        let mut bearer_token = None;
        let mut token_command = None;
        let mut anonymous = None;
        for (k, v) in map {
            match k.as_str() {
                "anonymous" => {
                    anonymous = Some(match v.as_str() {
                        "true" => true,
                        "false" => false,
                        other => {
                            return Err(format!(
                                "cloud option 'anonymous' must be \"true\" or \"false\", \
                                 got {other:?}"
                            ))
                        }
                    })
                }
                "bearer_token" => bearer_token = Some(v.clone()),
                "token_command" => token_command = Some(parse_token_command(v)?),
                "gcs_service_account_key"
                | "azure_storage_account"
                | "azure_storage_access_key" => {} // already translated in pass 1
                _ => {
                    config.insert(k.clone(), v.clone());
                }
            }
        }

        Ok(CloudOptions {
            config,
            bearer_token,
            token_command,
            anonymous,
        })
    }
}

/// The wire form of `token_command`: a JSON array of strings, the program
/// first. The wire map carries strings only, so Python encodes the argument
/// vector into one; anything else is refused, and in particular the shell
/// string this option used to be (which names no program a shell was ever
/// asked to evaluate any more).
fn parse_token_command(raw: &str) -> Result<Vec<String>, String> {
    const EXAMPLE: &str = r#"["gcloud", "auth", "print-access-token"]"#;
    let argv: Vec<String> = crate::wire::from_str(raw).map_err(|_| {
        format!(
            "token_command must be an argument vector such as {EXAMPLE}, got {raw:?}. \
             Shell evaluation of token_command was removed: the command runs as a \
             program with arguments, never through a shell"
        )
    })?;
    match argv.first() {
        None => Err(format!(
            "token_command must name a program; got an empty argument vector. Write {EXAMPLE}"
        )),
        Some(program) if program.trim().is_empty() => Err(format!(
            "token_command[0] must name a program, got {program:?}. Write {EXAMPLE}"
        )),
        Some(_) => Ok(argv),
    }
}

/// Reject a storage option no backend for this scheme recognises.
///
/// This exists because **polars does not do it**. `parse_untyped_config` is a
/// `filter_map` over `from_str(..).ok()` — its own comment reads *"Silently
/// ignores custom upstream storage_options"* — so a misspelled key reaches the
/// builder as nothing at all. A user who writes `aws_regionn="us-east-1"` would
/// get an unsigned or differently-signed request and no indication why.
///
/// polars can afford that: `storage_options` there is a shared bag that may
/// carry keys meant for a different layer. Ours is a checked surface (a typed
/// source refuses a setting its format does not read), so the key check has to be ours
/// too. Validating *before* handing the map over keeps the error at the caller's
/// spelling rather than at a request that quietly did the wrong thing.
///
/// Keys are lower-cased first because `parse_untyped_config` does, so this
/// accepts exactly what polars would then act on — no wider, no narrower.
fn validate_config_keys(
    cloud_type: &CloudType,
    config: &HashMap<String, String>,
) -> Result<(), CloudError> {
    for key in config.keys() {
        let lowered = key.to_ascii_lowercase();
        let (known, backend) = match cloud_type {
            CloudType::Aws => (AmazonS3ConfigKey::from_str(&lowered).is_ok(), "S3"),
            CloudType::Gcp => (GoogleConfigKey::from_str(&lowered).is_ok(), "GCS"),
            CloudType::Azure => (AzureConfigKey::from_str(&lowered).is_ok(), "Azure"),
            // `http(s)://` and local paths take no backend configuration at all.
            // Options are accepted and inert there, which is long-standing
            // behaviour: a column may mix schemes, so one set of credentials has
            // to be passable for the subset that needs them.
            _ => (true, ""),
        };
        if !known {
            return Err(CloudError::StoreError(format!(
                "unknown {backend} storage option '{key}'"
            )));
        }
    }
    Ok(())
}

/// Translate our wire options into the ones `polars-io` builds a store from.
///
/// The single place a [`PlCloudOptions`] is constructed. The reserved keys, the
/// strict key check and the credential choice are one act — split them and the
/// next caller gets a store built from a map nothing validated.
///
/// The scheme→backend mapping is read from polars' own
/// [`CloudType::from_cloud_scheme`] rather than re-enumerated here; `s3a`,
/// `abfss` and `azure` are all spellings this crate would otherwise have to
/// remember.
fn polars_options(
    scheme: CloudScheme,
    options: Option<&CloudOptions>,
) -> Result<PlCloudOptions, CloudError> {
    let cloud_type = CloudType::from_cloud_scheme(scheme);
    let mut config: HashMap<String, String> = options.map(|o| o.config.clone()).unwrap_or_default();

    if let Some(opts) = options {
        // S3 authenticates with SigV4, not an OAuth bearer token, so neither
        // bearer input can drive it. Reject rather than silently ignore a
        // credential the caller believes is in effect — `bearer_token` *was*
        // silently ignored here before, which is the same bug one field over.
        if matches!(cloud_type, CloudType::Aws) {
            if opts.token_command.is_some() {
                return Err(CloudError::StoreError(
                    "token_command produces an OAuth bearer token, which S3 does not \
                     use; supply AWS credentials via aws_access_key_id / \
                     aws_secret_access_key / aws_session_token or storage_options"
                        .to_string(),
                ));
            }
            if opts.bearer_token.is_some() {
                return Err(CloudError::StoreError(
                    "gcs_bearer_token is an OAuth bearer token, which S3 does not use; \
                     supply AWS credentials via aws_access_key_id / \
                     aws_secret_access_key / aws_session_token or storage_options"
                        .to_string(),
                ));
            }
        }

        validate_config_keys(&cloud_type, &config)?;

        // `anonymous` is our spelling of what every backend calls
        // `skip_signature`. polars has no `anonymous` concept, but the config
        // key exists for all three and is exactly what our builders used to set
        // through `with_skip_signature`.
        if opts.anonymous == Some(true) {
            let key = match cloud_type {
                CloudType::Aws => Some("aws_skip_signature"),
                CloudType::Gcp => Some("google_skip_signature"),
                CloudType::Azure => Some("azure_skip_signature"),
                _ => None,
            };
            if let Some(key) = key {
                config.insert(key.to_string(), "true".to_string());
            }
        }
    }

    // Sorted, because the map is a `HashMap` and polars' object-store cache key
    // is a *serialization* of the config rather than a hash of an unordered
    // set. Two identical option sets iterated in different orders would key two
    // separate cache entries, and the symptom would be a silent loss of
    // connection reuse rather than an error.
    let mut pairs: Vec<(&String, &String)> = config.iter().collect();
    pairs.sort_unstable_by(|a, b| a.0.cmp(b.0));

    let built = PlCloudOptions::from_untyped_config(Some(scheme), pairs)
        .map_err(|e| CloudError::StoreError(e.to_string()))?;

    // The bespoke credentials `object_store` cannot load itself: a supplied
    // bearer token, a token command, or a federated ADC delegated to `gcloud`.
    // `None` leaves the credential chain to `object_store`, which is what makes
    // an ordinary service-account setup keep working untouched.
    match crate::cloud_auth::credential_provider(&cloud_type, options)? {
        Some(provider) => Ok(built.with_credential_provider(Some(provider))),
        None => Ok(built),
    }
}

/// One remote read under one permit of the concurrency budget: what
/// `fetch::Fetcher` spawns per distinct path, and the only way the plugin
/// reaches the network.
///
/// **The bound is across calls, not per call.** The fan-out used to be a
/// constant 16 *per invocation*, and the streaming engine invokes the plugin
/// once per morsel concurrently across threads — so the real number of
/// in-flight requests was (morsels in flight x 16), unbounded by anything the
/// user could see or set. Every request takes one permit from polars-io's
/// semaphore, so the plugin's fetches, whatever calls they come from, stay
/// inside `POLARS_CONCURRENCY_BUDGET` (default: `max(rayon threads, 10)`).
/// That semaphore is the plugin's copy: the host's scans count against their
/// own (see the module docs).
///
/// **There is no barrier.** Reads were once fetched in waves of 16 scoped
/// threads, each wave joined before the next, so the slowest file stalled its
/// wave. Each read is now its own task that takes a permit when one frees.
///
/// `target` is what [`PathPolicy::check`] admitted, and `policy` is asked
/// again for every redirect an HTTP server answers with, so no hop of a read
/// is outside it.
pub(crate) async fn read_remote_budgeted(
    target: &Remote,
    options: Option<&CloudOptions>,
    reach: Reach,
    policy: &PathPolicy,
) -> Result<Vec<u8>, String> {
    with_concurrency_budget(1, || read_remote(target, options, reach, policy))
        .await
        .map_err(|e| e.to_string())
}

/// The object-store schemes polars-io serves: what its
/// `CloudType::from_cloud_scheme` maps to S3, GCS or Azure.
const OBJECT_SCHEMES: [&str; 9] = [
    "s3", "s3a", "gs", "gcs", "az", "azure", "adl", "abfs", "abfss",
];

/// Every remote spelling, as error messages list them.
pub(crate) fn supported_schemes() -> String {
    let all: Vec<String> = ["http", "https"]
        .iter()
        .chain(&OBJECT_SCHEMES)
        .map(|scheme| format!("{scheme}://"))
        .collect();
    all.join(", ")
}

/// A remote path, parsed once: what the `allowed_roots` check judges is the
/// value the read requests, so the two cannot read one string two ways.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Remote {
    /// `http(s)://`: the URL as it will be requested. Parsing has already
    /// resolved `.`/`..` segments (percent-encoded ones too), lower-cased the
    /// host and turned `\` into `/`, as the request would.
    Http(Url),
    /// One of [`OBJECT_SCHEMES`]: the path as written. polars splits it into
    /// bucket and key textually and the key is sent literally.
    Object(String),
}

impl Remote {
    /// `path` as a remote target; `None` for a local path. The only
    /// remote/local split the fetch path makes.
    ///
    /// A `scheme://` nothing here serves is an error, not a local file of
    /// that name. A one-letter scheme is a drive letter, and a name with a
    /// colon but no `://` is a filename.
    pub(crate) fn parse(path: &str) -> Result<Option<Self>, String> {
        let url = Url::parse(path);
        if let Ok(url) = &url {
            if matches!(url.scheme(), "http" | "https") {
                return Ok(Some(Remote::Http(url.clone())));
            }
        }
        let Some((scheme, _)) = path.split_once("://") else {
            return Ok(None);
        };
        let lowered = scheme.to_ascii_lowercase();
        if OBJECT_SCHEMES.contains(&lowered.as_str()) {
            // polars knows a scheme in lower case only, and a path is
            // compared with `allowed_roots` as it is written.
            if scheme != lowered {
                return Err(format!(
                    "cannot read '{path}': write its scheme in lower case, '{lowered}://'"
                ));
            }
            return Ok(Some(Remote::Object(path.to_string())));
        }
        let is_scheme = scheme.len() > 1
            && scheme.starts_with(|c: char| c.is_ascii_alphabetic())
            && scheme
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || "+-.".contains(c));
        if !is_scheme || lowered == "file" {
            return Ok(None);
        }
        if let (Err(e), "http" | "https") = (url, lowered.as_str()) {
            return Err(format!("invalid URL '{path}': {e}"));
        }
        Err(format!(
            "cannot read '{path}': unsupported scheme '{scheme}://'. Supported are {}; \
             a local file is a plain path or a file:// URL",
            supported_schemes()
        ))
    }
}

/// The most bytes one remote read may return, unless
/// `POLARS_CV_MAX_REMOTE_BYTES` says otherwise: a server chooses how much it
/// sends, and every byte of it is held in memory.
const DEFAULT_MAX_REMOTE_BYTES: u64 = 1 << 30;

/// The environment variable that replaces [`DEFAULT_MAX_REMOTE_BYTES`].
const MAX_REMOTE_BYTES_VAR: &str = "POLARS_CV_MAX_REMOTE_BYTES";

/// The cap in effect. A value that is not a byte count is an error, not the
/// default: a mistyped limit must not read as the limit having been set.
fn max_remote_bytes() -> Result<u64, CloudError> {
    remote_cap(std::env::var_os(MAX_REMOTE_BYTES_VAR).as_deref())
}

/// [`max_remote_bytes`] for the variable's value, unset when `None`.
fn remote_cap(raw: Option<&std::ffi::OsStr>) -> Result<u64, CloudError> {
    let Some(raw) = raw else {
        return Ok(DEFAULT_MAX_REMOTE_BYTES);
    };
    raw.to_str()
        .and_then(|raw| raw.trim().parse().ok())
        .ok_or_else(|| {
            CloudError::ReadError(format!(
                "{MAX_REMOTE_BYTES_VAR} must be a whole number of bytes, got {raw:?}"
            ))
        })
}

/// The refusal of a body larger than the cap, naming the way to raise it.
fn too_large(what: &str, cap: u64) -> String {
    format!(
        "{what} is larger than the {cap}-byte limit on one remote read; \
         set {MAX_REMOTE_BYTES_VAR} (bytes) to raise it"
    )
}

/// Read one remote file, whichever scheme names it: the single async remote
/// read, so a change to auth, retries or error text lands for every caller.
async fn read_remote(
    target: &Remote,
    options: Option<&CloudOptions>,
    reach: Reach,
    policy: &PathPolicy,
) -> Result<Vec<u8>, CloudError> {
    let cap = max_remote_bytes()?;
    match target {
        Remote::Http(url) => read_http(http_client(), url, reach, policy, cap).await,
        Remote::Object(path) => read_object(path, options, reach, cap).await,
    }
}

/// How much of a remote object a read takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Reach {
    /// The whole object: what a decode reads.
    Whole,
    /// Its first `n` bytes, or all of it when shorter: what a header-only
    /// metadata read asks for first. A server may send more (an HTTP server
    /// that ignores `Range` sends the whole body).
    Prefix(u64),
}

/// Read one object from S3, GCS or Azure through `polars-io`'s cached store.
///
/// The whole reason this delegates rather than building its own client: the
/// store comes from `polars-io`'s `OBJECT_STORE_CACHE` (plugin-wide), so the
/// second and every later read of a bucket is a map lookup rather than a fresh
/// DNS lookup, TLS handshake and connection pool. Under the streaming engine the
/// plugin is invoked once per morsel, so a per-call store is rebuilt on every
/// morsel however wide the batch is — which is what this crate did, and what the
/// benchmark measured as one connection per file.
///
/// `exec_with_rebuild_retry_on_err` is what makes caching a *credentialed* store
/// safe: on any `object_store` error it rebuilds the store with cached
/// credentials cleared and retries once, swapping the new store in place through
/// the `Arc` the cache holds — so a refresh reaches every reader without the
/// cache having to be invalidated.
///
/// Whole-object `get` rather than `head` + `get_range`: we read many small
/// files, so sizing first would double the request count for no benefit. It also
/// avoids nesting concurrency-budget acquisitions — `PolarsObjectStore::head`
/// and `get_range` take permits internally, and holding one while asking for
/// another is a deadlock at any budget smaller than twice the in-flight count.
/// A header read ([`Reach::Prefix`]) asks the raw store, inside the closure,
/// for one range of unknown-size object, which takes no permit of its own.
async fn read_object(
    path: &str,
    options: Option<&CloudOptions>,
    reach: Reach,
    cap: u64,
) -> Result<Vec<u8>, CloudError> {
    let url = PlRefPath::new(path);
    let scheme = url
        .scheme()
        .ok_or_else(|| CloudError::UrlParse(format!("no scheme in remote path '{path}'")))?;
    let pl_options = polars_options(scheme, options)?;
    let OpenObject { store, key, .. } = open_object(url, &pl_options)
        .await
        .map_err(CloudError::StoreError)?;
    store
        .exec_with_rebuild_retry_on_err(|store| {
            let key = &key;
            async move {
                // An object's size is known before its body is read. Too
                // large is this read's answer (the inner `Err`), not a store
                // error to rebuild the store and retry on.
                let whole = || async {
                    let object = store.get(key).await?;
                    if object.meta.size > cap {
                        return Ok(Err(too_large("the object", cap)));
                    }
                    object.bytes().await.map(Ok)
                };
                match reach {
                    Reach::Whole => whole().await,
                    // A range past the end returns the rest of the object
                    // (`GetRange::Bounded`). The raw store's `get_range`,
                    // inside the one budget permit this read holds:
                    // `PolarsObjectStore::get_range` would take a second.
                    Reach::Prefix(n) => match store.get_range(key, 0..n).await {
                        // An empty object has no byte 0 to start a range at
                        // (S3's `InvalidRange`, HTTP 416), which
                        // `object_store` reports as `Generic`. Any refusal a
                        // whole read would not meet the same way is retried
                        // as one, inside this read's permit.
                        Err(e) if !fails_whole_too(&e) => whole().await,
                        other => other.map(Ok),
                    },
                }
            }
        })
        .await
        .map_err(|e| CloudError::ReadError(e.to_string()))?
        .map(|bytes| bytes.to_vec())
        .map_err(CloudError::ReadError)
}

/// A remote object, or prefix, opened in the store a read of it uses.
struct OpenObject {
    store: polars::io::cloud::PolarsObjectStore,
    key: ObjectPath,
    /// The path names a prefix (it ends in `/`, or is the bucket itself).
    prefix: bool,
}

/// Open `url` under `pl_options` (the scheme's options, its credential
/// installed by [`polars_options`]): polars-io's cached store and the parsed
/// key. The one setup [`read_object`] and [`check_access`] share, so what a
/// check reaches is what a read reaches.
async fn open_object(url: PlRefPath, pl_options: &PlCloudOptions) -> Result<OpenObject, String> {
    // polars-io reads `gcs://` as GCS, but `object_store`'s builder knows only
    // `gs://`.
    let url = if url.scheme() == Some(CloudScheme::Gcs) {
        PlRefPath::new(format!("gs://{}", url.strip_scheme()))
    } else {
        url
    };
    let (location, store) = build_object_store(url, Some(pl_options), false)
        .await
        .map_err(|e| e.to_string())?;
    // `location.prefix` is the raw key after the authority. Parsed rather
    // than `Path::from`: `from` percent-encodes, and this string has already
    // been through the URL, so encoding it again turned `a b.png` into
    // `a%2520b.png` on the old S3 path.
    let key = ObjectPath::parse(&location.prefix)
        .map_err(|e| format!("bad object key '{}': {e}", location.prefix))?;
    let prefix = location.prefix.is_empty() || location.prefix.ends_with('/');
    Ok(OpenObject { store, key, prefix })
}

/// Whether a ranged read's error is about the object or its credentials
/// (a whole read fails the same way), rather than about the range.
fn fails_whole_too(e: &object_store::Error) -> bool {
    matches!(
        e,
        object_store::Error::NotFound { .. }
            | object_store::Error::PermissionDenied { .. }
            | object_store::Error::Unauthenticated { .. }
    )
}

/// What [`check_access`] found for one remote path.
#[derive(Debug)]
pub struct AccessReport {
    /// The object-store backend the path's scheme names (`gcp`, `aws`, …).
    pub backend: String,
    /// The credential in effect, as an error would name it.
    pub credential_source: String,
    /// What the probe found.
    pub access: Access,
}

/// What a [`check_access`] probe found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Access {
    /// The object (or prefix) is readable.
    Ok,
    /// The credentials were accepted, and there is no such object.
    NotFound,
    /// The request failed: the reason.
    Error(String),
}

impl Access {
    /// The status Python reads: `"ok"`, `"not_found"` or `"error"`.
    pub fn status(&self) -> &'static str {
        match self {
            Access::Ok => "ok",
            Access::NotFound => "not_found",
            Access::Error(_) => "error",
        }
    }
}

/// Resolve the credential a read of `path` would use and exercise it once: a
/// `HEAD` of an object, or a one-level listing of a prefix (a path ending in
/// `/`). Built through [`polars_options`] like every read, so what this checks
/// is what a pipeline would get.
///
/// `Err` is a caller mistake (no remote scheme, an invalid option); a
/// credential or access failure is a report with `status: "error"`, so the
/// caller can say which credential failed.
pub fn check_access(
    path: &str,
    options: Option<&CloudOptions>,
) -> Result<AccessReport, CloudError> {
    let remote = matches!(
        Remote::parse(path).map_err(CloudError::UrlParse)?,
        Some(Remote::Object(_))
    );
    let url = PlRefPath::new(path);
    let scheme = url.scheme().filter(|_| remote).ok_or_else(|| {
        CloudError::UrlParse(format!(
            "'{path}' is not a remote object-store path ({})",
            OBJECT_SCHEMES.map(|s| format!("{s}://")).join(", ")
        ))
    })?;
    let cloud_type = CloudType::from_cloud_scheme(scheme);
    let credential_source = crate::cloud_auth::credential_source(&cloud_type, options);
    let pl_options = polars_options(scheme, options)?;
    let backend = format!("{cloud_type:?}").to_lowercase();

    let probe = async {
        let OpenObject { store, key, prefix } = open_object(url, &pl_options).await?;
        store
            .exec_with_rebuild_retry_on_err(|store| {
                let key = &key;
                async move {
                    let found = if prefix {
                        // A store has no directories: a prefix exists by the
                        // objects (or deeper prefixes) under it.
                        store
                            .list_with_delimiter(Some(key))
                            .await
                            .map(|l| !(l.objects.is_empty() && l.common_prefixes.is_empty()))
                    } else {
                        store.head(key).await.map(|_| true)
                    };
                    match found {
                        Err(object_store::Error::NotFound { .. }) => Ok(false),
                        other => other,
                    }
                }
            })
            .await
            .map_err(|e| e.to_string())
    };
    let outcome = pyo3_polars::export::polars_core::runtime::ASYNC.block_on(probe);
    let access = match outcome {
        Ok(true) => Access::Ok,
        Ok(false) => Access::NotFound,
        Err(e) => Access::Error(e),
    };
    Ok(AccessReport {
        backend,
        credential_source,
        access,
    })
}

/// The filesystem path a local path names: a bare path as written, or a
/// `file://` URL's path, percent-decoded.
///
/// The one resolver for local paths: every local read and the `allowed_roots`
/// check ([`crate::fetch::PathPolicy`]) go through it, so the file judged is
/// the file read. A `file://` URL naming a host other than `localhost` names
/// no local file and is refused — read as a relative path for the check and
/// as an absolute one for the read, it once escaped `allowed_roots`. A bare
/// filename containing a colon (`img:2.png`, legal on Unix) is a path, not a
/// URL with scheme `img`.
pub fn local_file_path(path: &str) -> Result<PathBuf, CloudError> {
    if !path.starts_with("file://") {
        return Ok(PathBuf::from(path));
    }
    Url::parse(path)
        .ok()
        .and_then(|url| url.to_file_path().ok())
        .ok_or_else(|| {
            CloudError::UrlParse(format!(
                "'{path}' is not a local file URL: write file:///absolute/path \
                 (a file:// URL may name no host but localhost)"
            ))
        })
}

/// Open a local file to read as image bytes: a regular file, nothing else.
///
/// Local reads have no size cap, because a regular file has a size and a
/// large TIFF is a legitimate one. What has none is a device or a FIFO
/// (`/dev/zero` never ends, a pipe nobody writes to never starts), so those
/// are refused instead.
pub(crate) fn open_regular_file(path: &std::path::Path) -> std::io::Result<std::fs::File> {
    // The one open, behind `fetch::LocalFile::open`.
    #[allow(clippy::disallowed_methods)]
    let file = std::fs::File::open(path)?;
    if !file.metadata()?.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "not a regular file",
        ));
    }
    Ok(file)
}

/// The plugin-wide HTTP client, and therefore the plugin-wide connection pool.
///
/// A `reqwest::Client` *is* the pool: it owns the idle connections, the DNS
/// resolver and the TLS session cache, and cloning it is an `Arc` bump. Building
/// one per file — which is what this module used to do, inside [`read_http`] —
/// meant every file paid a fresh TCP handshake, and off loopback a fresh TLS
/// handshake too. The benchmark server counted it exactly: one connection per
/// request, no reuse at all.
///
/// Note where the sharing has to happen: the streaming engine calls the plugin
/// once per morsel, so a client scoped to a call is rebuilt on every morsel
/// however wide the batch is.
///
/// Deliberately *not* delegated to polars. `polars-io` builds an object-store
/// for `http://` but does not cache it (`object_store_setup.rs`: only Aws/Gcp/
/// Azure take a cache key), which is a reasonable trade for reading a few large
/// Parquet files and the wrong one for reading many small images.
fn http_client() -> &'static reqwest::Client {
    use std::sync::OnceLock;
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| build_http_client(HTTP_IDLE_TIMEOUT))
}

/// How long an HTTP read may go without receiving a byte (the response's
/// headers included) before it fails.
const HTTP_IDLE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

/// How many redirects one HTTP read follows.
const MAX_REDIRECTS: usize = 10;

/// The HTTP client, failing a read that stalls for `idle`.
// The one client (clippy.toml).
#[allow(clippy::disallowed_methods)]
fn build_http_client(idle: std::time::Duration) -> reqwest::Client {
    reqwest::Client::builder()
        .user_agent(concat!("polars-cv/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(std::time::Duration::from_secs(30))
        // Not a total timeout: this client fetches images of unknown size
        // over links of unknown speed, so only a stall is bounded. A server
        // that stops sending fails the read instead of holding its row, and
        // a budget permit, forever.
        .read_timeout(idle)
        // reqwest would follow a redirect wherever it points. [`read_http`]
        // follows them itself, asking the caller's `PathPolicy` about each:
        // the client is plugin-wide and the policy is per call.
        .redirect(reqwest::redirect::Policy::none())
        .build()
        // `build()` fails only on a bad TLS backend configuration, which is
        // fixed at compile time by the `rustls-tls` feature — not something
        // a caller's input can reach.
        .expect("failed to build the shared HTTP client")
}

/// Read an HTTP or HTTPS URL: at most `cap` bytes, every redirect on the way
/// admitted by `policy` before it is requested.
///
/// Async reqwest, driven on polars' `ASYNC` runtime by the callers.
async fn read_http(
    client: &reqwest::Client,
    url: &Url,
    reach: Reach,
    policy: &PathPolicy,
    cap: u64,
) -> Result<Vec<u8>, CloudError> {
    use reqwest::StatusCode;
    let (mut url, mut reach, mut redirects) = (url.clone(), reach, 0);
    loop {
        let mut request = client.get(url.clone());
        if let Reach::Prefix(n) = reach {
            request = request.header(reqwest::header::RANGE, format!("bytes=0-{}", n - 1));
        }
        let response = request
            .send()
            .await
            .map_err(|e| CloudError::ReadError(format!("HTTP request failed: {e}")))?;
        let status = response.status();
        if matches!(
            status,
            StatusCode::MOVED_PERMANENTLY
                | StatusCode::FOUND
                | StatusCode::SEE_OTHER
                | StatusCode::TEMPORARY_REDIRECT
                | StatusCode::PERMANENT_REDIRECT
        ) {
            redirects += 1;
            if redirects > MAX_REDIRECTS {
                return Err(CloudError::ReadError(format!(
                    "more than {MAX_REDIRECTS} redirects, last from {url}"
                )));
            }
            let location = response
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|l| l.to_str().ok())
                .and_then(|l| url.join(l).ok())
                .ok_or_else(|| {
                    CloudError::ReadError(format!(
                        "HTTP {status} from {url} names no location to redirect to"
                    ))
                })?;
            url = policy
                .admit_redirect(&location)
                .map_err(|e| CloudError::ReadError(format!("{url} redirects elsewhere: {e}")))?;
            continue;
        }
        // A range nothing satisfies: an empty object has no byte 0. Read it
        // whole, as any other object a header is not found in.
        if reach != Reach::Whole && status == StatusCode::RANGE_NOT_SATISFIABLE {
            reach = Reach::Whole;
            continue;
        }
        if !status.is_success() {
            return Err(CloudError::ReadError(format!(
                "HTTP {status} for URL: {url}"
            )));
        }
        return read_body(response, cap).await;
    }
}

/// A response's body, refused once it is known to pass `cap`: by its declared
/// length before a byte is read, and by what arrives otherwise.
async fn read_body(mut response: reqwest::Response, cap: u64) -> Result<Vec<u8>, CloudError> {
    let too_large = || CloudError::ReadError(too_large("the response body", cap));
    let declared = response.content_length();
    if declared.is_some_and(|len| len > cap) {
        return Err(too_large());
    }
    // A declared length is a hint to reserve by, bounded in case it is a lie.
    let mut body = Vec::with_capacity(declared.unwrap_or(0).min(1 << 20) as usize);
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|e| CloudError::ReadError(format!("Failed to read response body: {e}")))?
    {
        if (body.len() + chunk.len()) as u64 > cap {
            return Err(too_large());
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3_polars::export::polars_core::runtime::ASYNC;

    #[test]
    fn test_is_remote_path() {
        let is_remote_path = |path: &str| Remote::parse(path).unwrap().is_some();
        // Cloud storage paths
        assert!(is_remote_path("s3://bucket/key"));
        assert!(is_remote_path("gs://bucket/key"));
        assert!(is_remote_path("az://container/path"));
        assert!(is_remote_path("abfs://container/path"));
        // HTTP/HTTPS paths
        assert!(is_remote_path("http://example.com/image.png"));
        assert!(is_remote_path("https://example.com/image.png"));
        // Local paths
        assert!(!is_remote_path("/local/path/file.png"));
        assert!(!is_remote_path("relative/path.png"));
        assert!(!is_remote_path("file:///local/path.png"));
        // A colon is legal in a filename, and one letter is a drive.
        assert!(!is_remote_path("azure:scan.png"));
        assert!(!is_remote_path("C://images/a.png"));
        assert!(!is_remote_path("dir/a://b.png"));
    }

    /// Each listed scheme is one polars-io serves from S3, GCS or Azure, so
    /// an upgrade that moves one is noticed.
    #[test]
    fn every_object_scheme_is_one_polars_serves() {
        for scheme in OBJECT_SCHEMES {
            let path = format!("{scheme}://bucket/key");
            let native = PlRefPath::new(&path).scheme().unwrap();
            assert!(
                matches!(
                    CloudType::from_cloud_scheme(native),
                    CloudType::Aws | CloudType::Gcp | CloudType::Azure
                ),
                "{scheme}"
            );
            assert_eq!(Remote::parse(&path), Ok(Some(Remote::Object(path))));
            let upper = format!("{}://bucket/key", scheme.to_ascii_uppercase());
            let message = Remote::parse(&upper).expect_err(&upper);
            assert!(message.contains(&format!("'{scheme}://'")), "{message}");
        }
    }

    #[test]
    fn a_scheme_nothing_serves_is_refused_by_name() {
        for path in ["hf://datasets/x", "ftp://host/a", "S4://bucket/key"] {
            let message = Remote::parse(path).expect_err(path);
            assert!(message.contains("unsupported scheme"), "{message}");
            assert!(message.contains(&supported_schemes()), "{message}");
        }
    }

    /// The opt-in policy, for tests that are not about the sandbox.
    fn open() -> PathPolicy {
        PathPolicy::resolve(Some(&["*".to_string()])).unwrap()
    }

    fn remote(path: &str) -> Remote {
        Remote::parse(path).unwrap().unwrap()
    }

    fn map(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    // -- polars_options: the one translation into polars-io's CloudOptions ----

    /// A key no backend knows must be refused, not dropped.
    ///
    /// This is the guard for the one thing delegation would otherwise lose.
    /// polars' `parse_untyped_config` is a `filter_map` over `from_str(..).ok()`
    /// ("Silently ignores custom upstream storage_options"), so handing it an
    /// unvalidated map turns a misspelled option into a request that quietly
    /// does the wrong thing. Watched failing by removing the
    /// `validate_config_keys` call from `polars_options`: `from_untyped_config`
    /// returns `Ok` and this test reports "expected an error for an unknown key".
    #[test]
    fn unknown_storage_option_is_refused_for_every_backend() {
        for (scheme, backend) in [
            (CloudScheme::S3, "S3"),
            (CloudScheme::Gs, "GCS"),
            (CloudScheme::Az, "Azure"),
        ] {
            let opts = CloudOptions::from_map(&map(&[("not_a_real_key", "x")])).unwrap();
            let err = polars_options(scheme, Some(&opts))
                .expect_err("expected an error for an unknown key");
            assert!(
                matches!(err, CloudError::StoreError(_)),
                "expected StoreError, got {err:?}"
            );
            let message = err.to_string();
            assert!(
                message.contains("not_a_real_key") && message.contains(backend),
                "message should name the key and the backend, got {message:?}"
            );
        }
    }

    /// A key the backend *does* know must survive the same path.
    ///
    /// Without this the test above is satisfied by a validator that rejects
    /// everything, which would be green and useless.
    #[test]
    fn a_known_storage_option_passes_validation() {
        let opts = CloudOptions::from_map(&map(&[("aws_region", "us-east-1")])).unwrap();
        polars_options(CloudScheme::S3, Some(&opts)).expect("aws_region is a real S3 config key");
    }

    /// Keys are matched case-insensitively, because polars lower-cases before
    /// its own lookup — so accepting a narrower set here would reject options
    /// polars would have honoured.
    #[test]
    fn storage_option_keys_are_case_insensitive() {
        let opts = CloudOptions::from_map(&map(&[("AWS_REGION", "us-east-1")])).unwrap();
        polars_options(CloudScheme::S3, Some(&opts)).expect("keys are lower-cased first");
    }

    /// `anonymous` is our spelling of `skip_signature`, and it has to reach the
    /// built options or a public-bucket read starts getting signed.
    #[test]
    fn anonymous_becomes_skip_signature() {
        for scheme in [CloudScheme::S3, CloudScheme::Gs, CloudScheme::Az] {
            let anon = CloudOptions::from_map(&map(&[("anonymous", "true")])).unwrap();
            let signed = CloudOptions::from_map(&map(&[])).unwrap();
            assert_ne!(
                polars_options(scheme, Some(&anon)).unwrap(),
                polars_options(scheme, Some(&signed)).unwrap(),
                "anonymous must change the built options for {scheme:?}"
            );
        }
    }

    /// `token_command` is an argument vector. The shell string it used to be
    /// is refused at the wire, naming the form that works, rather than read as
    /// the name of a program.
    #[test]
    fn token_command_refuses_everything_but_an_argument_vector() {
        for old in [
            "printf tok",
            "echo a; echo b",
            "",
            "gcloud auth print-access-token",
        ] {
            let err = CloudOptions::from_map(&map(&[("token_command", old)])).unwrap_err();
            assert!(err.contains("argument vector"), "{old:?}: {err}");
            assert!(err.contains("Shell evaluation"), "{old:?}: {err}");
        }
        for bad in ["[]", r#"[""]"#, r#"["  "]"#, "[1]", r#"{"a": "b"}"#, "null"] {
            let err = CloudOptions::from_map(&map(&[("token_command", bad)])).unwrap_err();
            assert!(err.contains("token_command"), "{bad}: {err}");
        }
        let ok = CloudOptions::from_map(&map(&[(
            "token_command",
            r#"["printf", "%s", "a;b $(echo x)"]"#,
        )]))
        .unwrap();
        assert_eq!(
            ok.token_command.unwrap(),
            ["printf", "%s", "a;b $(echo x)"].map(String::from)
        );
    }

    /// Bearer credentials are an OAuth concept; S3 signs with SigV4. Both
    /// inputs must be refused rather than accepted and ignored.
    #[test]
    fn s3_refuses_both_bearer_inputs() {
        for (key, value) in [
            ("token_command", r#"["whatever"]"#),
            ("bearer_token", "whatever"),
        ] {
            let opts = CloudOptions::from_map(&map(&[(key, value)])).unwrap();
            let err = polars_options(CloudScheme::S3, Some(&opts))
                .expect_err("S3 must refuse an OAuth bearer credential");
            assert!(
                err.to_string().contains("S3 does not use"),
                "message should say why S3 cannot use it, got {err}"
            );
        }

        // The same inputs are accepted on the schemes that *do* use a bearer
        // token, so the rejection is about S3 and not about the key existing.
        for (key, value) in [
            ("token_command", r#"["whatever"]"#),
            ("bearer_token", "whatever"),
        ] {
            let opts = CloudOptions::from_map(&map(&[(key, value)])).unwrap();
            polars_options(CloudScheme::Gs, Some(&opts))
                .unwrap_or_else(|e| panic!("GCS should accept {key}, got {e}"));
        }
    }

    /// The same option map must always produce the same options, whatever order
    /// the `HashMap` iterates in. polars keys its object-store cache on a
    /// *serialization* of the config, so an order-dependent translation would
    /// silently split one cache entry into many — losing exactly the connection
    /// reuse this delegation exists to gain, with no error anywhere.
    #[test]
    fn translation_is_order_independent() {
        let pairs: &[(&str, &str)] = &[
            ("aws_region", "us-east-1"),
            ("aws_access_key_id", "AKIA"),
            ("aws_secret_access_key", "secret"),
            ("aws_endpoint", "https://minio.local:9000"),
        ];
        let forward = CloudOptions::from_map(&map(pairs)).unwrap();
        let reversed: Vec<(&str, &str)> = pairs.iter().rev().copied().collect();
        let backward = CloudOptions::from_map(&map(&reversed)).unwrap();

        assert_eq!(
            polars_options(CloudScheme::S3, Some(&forward)).unwrap(),
            polars_options(CloudScheme::S3, Some(&backward)).unwrap(),
        );
    }

    #[test]
    fn test_from_map_passthrough() {
        // Native object_store keys flow straight into `config`.
        let opts = CloudOptions::from_map(&map(&[
            ("aws_region", "eu-west-1"),
            ("google_application_credentials", "/adc.json"),
        ]))
        .unwrap();
        assert_eq!(opts.config.get("aws_region").unwrap(), "eu-west-1");
        assert_eq!(
            opts.config.get("google_application_credentials").unwrap(),
            "/adc.json"
        );
        assert!(opts.bearer_token.is_none());
        assert!(opts.anonymous.is_none());
    }

    #[test]
    fn test_from_map_reserved_keys() {
        let opts = CloudOptions::from_map(&map(&[
            ("anonymous", "true"),
            ("bearer_token", "ya29.token"),
        ]))
        .unwrap();
        assert_eq!(opts.anonymous, Some(true));
        assert_eq!(opts.bearer_token.as_deref(), Some("ya29.token"));
        // Reserved keys are lifted out, not forwarded to the backend config.
        assert!(!opts.config.contains_key("anonymous"));
        assert!(!opts.config.contains_key("bearer_token"));
    }

    #[test]
    fn test_from_map_legacy_aliases() {
        let opts = CloudOptions::from_map(&map(&[
            ("gcs_service_account_key", "/sa.json"),
            ("azure_storage_account", "acct"),
            ("azure_storage_access_key", "secret"),
        ]))
        .unwrap();
        // Legacy names are translated to canonical object_store keys.
        assert_eq!(
            opts.config.get("google_service_account").unwrap(),
            "/sa.json"
        );
        assert_eq!(
            opts.config.get("azure_storage_account_name").unwrap(),
            "acct"
        );
        assert_eq!(
            opts.config.get("azure_storage_account_key").unwrap(),
            "secret"
        );
        assert!(!opts.config.contains_key("gcs_service_account_key"));
    }

    #[test]
    fn test_from_map_explicit_key_overrides_legacy_alias() {
        // When both a legacy alias and its canonical key are supplied, the
        // explicit canonical value wins regardless of map iteration order.
        let opts = CloudOptions::from_map(&map(&[
            ("gcs_service_account_key", "/legacy.json"),
            ("google_service_account", "/explicit.json"),
        ]))
        .unwrap();
        assert_eq!(
            opts.config.get("google_service_account").unwrap(),
            "/explicit.json"
        );
    }

    #[test]
    fn test_unknown_gcs_option_errors() {
        // An unrecognized key should fail loudly at build time rather than be
        // silently dropped.
        //
        // Driven through the one remote read rather than a helper: the
        // point is that the *query* fails, and polars' own `parse_untyped_config`
        // would silently drop this key, so what is pinned here is our check
        // sitting in front of it. No store is built and no network is touched —
        // validation happens first — which is also what keeps this hermetic in a
        // shared test process.
        let opts = CloudOptions::from_map(&map(&[("not_a_real_key", "x")])).unwrap();
        let err = ASYNC
            .block_on(read_remote(
                &remote("gs://bucket/obj.png"),
                Some(&opts),
                Reach::Whole,
                &open(),
            ))
            .unwrap_err();
        assert!(
            matches!(err, CloudError::StoreError(_)),
            "expected StoreError, got {err:?}"
        );
        assert!(err.to_string().contains("not_a_real_key"));
    }

    #[test]
    fn test_s3_rejects_token_command() {
        // token_command is an OAuth-bearer concept; S3 uses SigV4. The S3 path
        // must reject it (before any network I/O) rather than silently ignore a
        // credential the user believes is in effect.
        let opts =
            CloudOptions::from_map(&map(&[("token_command", r#"["printf", "tok"]"#)])).unwrap();
        let err = ASYNC
            .block_on(read_remote(
                &remote("s3://bucket/obj.png"),
                Some(&opts),
                Reach::Whole,
                &open(),
            ))
            .unwrap_err();
        assert!(
            matches!(err, CloudError::StoreError(_)),
            "expected StoreError, got {err:?}"
        );
        assert!(err.to_string().contains("S3 does not"));
    }

    #[test]
    fn test_bearer_token_bypasses_unparseable_adc() {
        // Regression: a supplied `bearer_token` must let the GCS store build
        // even when the ambient Application Default Credentials are a federated
        // `external_account_authorized_user` file that object_store cannot parse.
        // In object_store 0.12 `build()` parsed ADC unconditionally and failed
        // here before honoring the static credential; 0.13 skips the ADC parse
        // whenever an explicit credential provider is installed.
        //
        // We point `google_application_credentials` at a poisoned file (rather
        // than touching the process-global HOME env) so the test is hermetic and
        // parallel-safe.
        let dir = std::env::temp_dir().join(format!("pcv_adc_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let adc = dir.join("application_default_credentials.json");
        std::fs::write(
            &adc,
            r#"{"type": "external_account_authorized_user", "audience": "x", "refresh_token": "y"}"#,
        )
        .unwrap();

        let opts = CloudOptions::from_map(&map(&[
            ("google_application_credentials", adc.to_str().unwrap()),
            ("bearer_token", "ya29.fake-token"),
        ]))
        .unwrap();

        // With the bearer token installed, building must succeed despite the
        // unparseable ADC file. (An explicit bearer also short-circuits our own
        // federated auto-mint, so this stays hermetic — no token exchange is
        // attempted, and no request is made.)
        //
        // The *reason* the property holds moved with the delegation and this
        // now pins the new one: it is no longer our builder's ordering but
        // polars' `build_gcp`, which uses `GoogleCloudStorageBuilder::new()`
        // rather than `from_env()` whenever a credential provider is installed,
        // so the poisoned ADC is never read. The user-visible fact is identical.
        let options = polars_options(CloudScheme::Gs, Some(&opts))
            .expect("translating options must not read the ADC");
        let built = ASYNC.block_on(build_object_store(
            PlRefPath::new("gs://bucket/obj.png"),
            Some(&options),
            false,
        ));
        assert!(
            built.is_ok(),
            "bearer_token should bypass unparseable ADC, got {built:?}"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    /// `anonymous` is `"true"` or `"false"`. Any other spelling once read as
    /// `false`: a caller who wrote `"True"` got signed requests and no word.
    #[test]
    fn anonymous_is_true_or_false_and_nothing_else() {
        let parsed = |v: &str| CloudOptions::from_map(&map(&[("anonymous", v)]));
        assert_eq!(parsed("true").unwrap().anonymous, Some(true));
        assert_eq!(parsed("false").unwrap().anonymous, Some(false));
        for bad in ["True", "TRUE", "1", "yes", "", " true", "False", "no"] {
            let err = parsed(bad).expect_err(bad);
            assert!(err.contains("'anonymous'"), "{bad:?}: {err}");
            assert!(err.contains(&format!("{bad:?}")), "{bad:?}: {err}");
        }
    }

    /// A `CloudOptions` in a log or a test failure names its options and
    /// never a value: the bearer token, and whatever `config` carries.
    #[test]
    fn cloud_options_do_not_print_their_secrets() {
        let opts = CloudOptions::from_map(&map(&[
            ("bearer_token", "ya29.secret-token"),
            ("aws_secret_access_key", "wJalr-secret-key"),
            ("azure_storage_sas_key", "sv=secret-sas"),
            ("aws_region", "eu-west-1"),
            ("anonymous", "false"),
        ]))
        .unwrap();
        let shown = format!("{opts:?} {:?}", Some(&opts));
        for secret in ["secret-token", "secret-key", "secret-sas"] {
            assert!(!shown.contains(secret), "{shown}");
        }
        // Still says which options are set.
        for name in ["aws_secret_access_key", "aws_region", "bearer_token"] {
            assert!(shown.contains(name), "{shown}");
        }
        assert!(shown.contains("<redacted>"), "{shown}");
        let unset = format!("{:?}", CloudOptions::default());
        assert!(unset.contains("bearer_token: None"), "{unset}");
    }

    /// A loopback server that reads one request per connection and then lets
    /// `respond` write whatever it likes to the socket.
    fn serve(respond: fn(&mut std::net::TcpStream)) -> Url {
        use std::io::{BufRead, BufReader};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}/x", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                std::thread::spawn(move || {
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut line = String::new();
                    while reader.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" {
                        line.clear();
                    }
                    respond(&mut stream);
                });
            }
        });
        Url::parse(&base).unwrap()
    }

    /// `read_http` as a read makes it, with the idle timeout and cap a test
    /// can wait for, within `limit` (a read that never returns fails here
    /// rather than hanging the suite).
    fn http(
        url: &Url,
        idle: std::time::Duration,
        cap: u64,
        limit: std::time::Duration,
    ) -> Result<Vec<u8>, String> {
        let (send, receive) = std::sync::mpsc::channel();
        let url = url.clone();
        std::thread::spawn(move || {
            let (client, policy) = (build_http_client(idle), open());
            let read = read_http(&client, &url, Reach::Whole, &policy, cap);
            let _ = send.send(ASYNC.block_on(read).map_err(|e| e.to_string()));
        });
        receive
            .recv_timeout(limit)
            .expect("the read did not return: nothing bounded it")
    }

    const SECOND: std::time::Duration = std::time::Duration::from_secs(1);

    /// A body is refused once it is known to pass the cap: by its declared
    /// length, and, for a server that declares none (or lies), as it arrives.
    #[test]
    fn an_http_body_past_the_cap_is_refused() {
        use std::io::Write;
        let declared = serve(|stream| {
            let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n");
            let _ = stream.write_all(&[0u8; 1000]);
        });
        // No length, and no end: the body stops when the reader does.
        let endless = serve(|stream| {
            let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n");
            while stream.write_all(&[0u8; 4096]).is_ok() {}
        });
        for url in [&declared, &endless] {
            let err = http(url, 10 * SECOND, 999, 20 * SECOND).unwrap_err();
            assert!(err.contains("larger than the 999-byte limit"), "{err}");
            assert!(err.contains("POLARS_CV_MAX_REMOTE_BYTES"), "{err}");
        }
        // At the cap exactly, it reads.
        let body = http(&declared, 10 * SECOND, 1000, 20 * SECOND).unwrap();
        assert_eq!(body.len(), 1000);
    }

    /// A server that stops sending fails the read after the idle timeout,
    /// whether it stalls before its headers or part-way through its body.
    #[test]
    fn a_stalled_http_read_times_out() {
        use std::io::Write;
        let silent = serve(|_stream| std::thread::sleep(60 * SECOND));
        let half = serve(|stream| {
            let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\nhalf");
            std::thread::sleep(60 * SECOND);
        });
        for url in [&silent, &half] {
            let err = http(url, SECOND / 4, u64::MAX, 20 * SECOND).unwrap_err();
            assert!(
                err.contains("HTTP request failed") || err.contains("Failed to read response"),
                "{err}"
            );
        }
        // A slow body that keeps arriving is not a stall: each read is inside
        // the idle timeout though the whole takes longer than one. Gaps of a
        // tenth of the timeout, so a loaded CI runner's scheduling delay is not
        // read as a stall (a 5x margin failed once on a macOS runner).
        let slow = serve(|stream| {
            let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 16\r\n\r\n");
            for _ in 0..16 {
                std::thread::sleep(SECOND / 10);
                let _ = stream.write_all(b"x");
            }
        });
        let body = http(&slow, SECOND, u64::MAX, 20 * SECOND).unwrap();
        assert_eq!(body, b"xxxxxxxxxxxxxxxx");
    }

    /// The cap's variable is a byte count or an error, never a silent default.
    #[test]
    fn the_remote_cap_is_a_byte_count_or_an_error() {
        use std::ffi::OsStr;
        assert_eq!(remote_cap(None).unwrap(), DEFAULT_MAX_REMOTE_BYTES);
        assert_eq!(remote_cap(Some(OsStr::new("4096"))).unwrap(), 4096);
        for bad in ["", "1GB", "-1", "1e9", "unlimited"] {
            let err = remote_cap(Some(OsStr::new(bad))).unwrap_err().to_string();
            assert!(err.contains(MAX_REMOTE_BYTES_VAR), "{bad:?}: {err}");
        }
    }

    // Integration test for HTTP - requires network access
    // Run with: cargo test --features cloud -- --ignored
    #[test]
    #[ignore]
    fn test_read_http_url() {
        // Use httpbin.org which returns known content
        let result = ASYNC.block_on(read_remote(
            &remote("https://httpbin.org/bytes/100"),
            None,
            Reach::Whole,
            &open(),
        ));
        assert!(result.is_ok());
        assert_eq!(result.unwrap().len(), 100);
    }

    #[test]
    #[ignore]
    fn test_read_http_image() {
        // Test with httpbin's PNG image endpoint
        let result = ASYNC.block_on(read_remote(
            &remote("https://httpbin.org/image/png"),
            None,
            Reach::Whole,
            &open(),
        ));
        assert!(result.is_ok());
        // PNG files start with these magic bytes
        let bytes = result.unwrap();
        assert!(bytes.len() > 8);
        assert_eq!(&bytes[0..4], &[0x89, 0x50, 0x4E, 0x47]); // PNG magic
    }
}
