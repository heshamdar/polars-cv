//! Bearer-token acquisition for federated / brokered cloud credentials,
//! obtained without reimplementing any provider's token-exchange protocol.
//!
//! Some credential types the OAuth-bearer backends accept cannot be loaded by
//! `object_store` itself — most notably Google Workload / Workforce Identity
//! Federation (`external_account*` ADC), which its GCS loader rejects. Rather
//! than own those protocols, polars-cv obtains an access token out of band and
//! installs it as a static credential. Two general sources exist, both yielding
//! an OAuth bearer token usable by the bearer backends (GCS and Azure):
//!
//! - a user-configured command (Python: `CloudOptions.token_command`) whose
//!   stdout is the token. Provider-agnostic: any broker, script, or CLI works.
//! - a detected federated `external_account*` ADC, delegated to
//!   `gcloud auth application-default print-access-token`, which understands the
//!   full federation matrix. Requires the `gcloud` CLI on `PATH`; set
//!   `POLARS_CV_DISABLE_GCS_FEDERATION=1` to turn it off.
//!
//! [`credential_provider`] is the single entry point: it decides which of those
//! applies and hands back a [`PlCredentialProvider`] for `polars-io` to install
//! on the store, or `None` to leave the chain to `object_store`.
//!
//! S3 uses SigV4 (access key / secret / session token), not bearer tokens, so
//! neither applies there — `cloud::polars_options` rejects a bearer input on an
//! `s3://` path rather than silently ignore it. Non-federated ambient GCS
//! credentials (`service_account` / `authorized_user`) are left to
//! `object_store`.
//!
//! # Why providers are memoized
//!
//! A provider is not just a way to get a token: its `Arc` address *is* the
//! identity polars keys its (plugin-wide) object-store cache on
//! (`PlCredentialProvider::stable_cache_key`). Handing back a fresh provider for
//! the same credential would therefore defeat that cache entirely — every read
//! would rebuild its store and its connection pool — while handing back a shared
//! provider for a *different* credential would serve a rotated token from a store
//! still holding the old one. Both are silent. See [`credential_provider`] and
//! its identity test.

use object_store::azure::AzureCredential;
use object_store::gcp::GcpCredential;
use polars::io::cloud::credential_provider::{ObjectStoreCredential, PlCredentialProvider};
use polars::io::cloud::CloudType;
use serde::Deserialize;
use std::collections::HashMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use crate::cloud::{CloudError, CloudOptions};

/// The delegation command used for a detected federated GCS ADC, as the
/// argument vector it runs; errors name it joined by spaces. Run without a
/// shell, so on Windows the program is `gcloud`'s batch wrapper, named with its
/// extension: a program is looked up as written.
fn gcloud_adc_argv() -> Vec<String> {
    let program = if cfg!(windows) {
        "gcloud.cmd"
    } else {
        "gcloud"
    };
    [program, "auth", "application-default", "print-access-token"]
        .map(String::from)
        .to_vec()
}
/// Assumed lifetime of a command-sourced token. GCS/Azure access tokens live
/// ~1h; we cache for a shorter window so a token that is a little shorter-lived
/// than that is still refreshed before it lapses.
const ASSUMED_TOKEN_TTL: Duration = Duration::from_secs(55 * 60);

/// GCS-specific: the path of an ambient ADC file that is a federated credential
/// `object_store` cannot parse, if one applies.
///
/// Returns `None` when there is nothing federated to handle — auto-delegation
/// disabled, an explicit service account was given, no ADC found, or the ADC is
/// a plain `service_account` / `authorized_user` file `object_store` handles
/// itself.
///
/// Returns the *path* rather than a token because the path (with its mtime) is
/// the credential's identity, and identity is what the provider memo is keyed
/// on. Rotating the file changes the key, which yields a new provider `Arc`,
/// which is what makes polars build a fresh store rather than reuse one holding
/// the superseded credential. The file's `type` comes with it, for the label
/// an error names the credential by.
///
/// `env` is the environment lookup — `std::env::var_os` outside tests — so
/// the ambient case is testable without mutating the process environment.
fn federated_adc_path(options: Option<&CloudOptions>, env: Env<'_>) -> Option<(PathBuf, String)> {
    if env("POLARS_CV_DISABLE_GCS_FEDERATION").is_some() {
        return None;
    }
    // An explicit service account is the caller's stated intent — don't override.
    if let Some(opts) = options {
        if opts.config.contains_key("google_service_account")
            || opts.config.contains_key("google_service_account_key")
        {
            return None;
        }
    }

    let path = locate_adc_path(options, env)?;
    probed_adc_type(&path, |p| std::fs::read(p)).map(|typ| (path, typ))
}

/// The federated `type` of the ADC file at `path` ([`federated_adc_type`]),
/// read through `read` once per version of the file.
///
/// This runs on every remote read that has no options, so the result is kept
/// per path against the file's [`AdcStamp`]: the file is read again only when
/// its mtime or size changes. An unreadable file is not cached, so fixing its
/// permissions takes effect on the next read.
fn probed_adc_type(
    path: &Path,
    read: impl FnOnce(&Path) -> std::io::Result<Vec<u8>>,
) -> Option<String> {
    type Probes = HashMap<PathBuf, (AdcStamp, Option<String>)>;
    static PROBES: OnceLock<Mutex<Probes>> = OnceLock::new();
    let stamp = AdcStamp::of(path)?;
    let probes = PROBES.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some((seen, typ)) = probes.lock().unwrap().get(path) {
        if *seen == stamp {
            return typ.clone();
        }
    }
    // Unreadable ADC: leave it to object_store to report in context.
    let bytes = read(path).ok()?;
    // service_account / authorized_user / unknown -> object_store's job.
    let typ = federated_adc_type(&bytes);
    probes
        .lock()
        .unwrap()
        .insert(path.to_path_buf(), (stamp, typ.clone()));
    typ
}

/// An ADC file's version: its path, mtime and size. Rotating the file changes
/// it, which is what re-probes the file and keys a fresh provider.
#[derive(Debug, Clone, PartialEq, Eq)]
struct AdcStamp {
    path: PathBuf,
    mtime_ns: u128,
    len: u64,
}

impl AdcStamp {
    /// `None` when the file cannot be stat'ed (and so cannot be read either).
    fn of(path: &Path) -> Option<Self> {
        let meta = std::fs::metadata(path).ok()?;
        let mtime_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        Some(Self {
            path: path.to_path_buf(),
            mtime_ns,
            len: meta.len(),
        })
    }
}

/// Locate the ADC file, mirroring `object_store`/gcloud resolution order:
/// explicit `google_application_credentials`, then GOOGLE_APPLICATION_CREDENTIALS,
/// then the well-known gcloud path.
fn locate_adc_path(options: Option<&CloudOptions>, env: Env<'_>) -> Option<PathBuf> {
    if let Some(opts) = options {
        if let Some(p) = opts.config.get("google_application_credentials") {
            if !p.is_empty() {
                return Some(PathBuf::from(p));
            }
        }
    }
    if let Some(p) = env("GOOGLE_APPLICATION_CREDENTIALS") {
        if !p.is_empty() {
            return Some(PathBuf::from(p));
        }
    }
    let home_var = if cfg!(windows) { "APPDATA" } else { "HOME" };
    let rel = if cfg!(windows) {
        "gcloud/application_default_credentials.json"
    } else {
        ".config/gcloud/application_default_credentials.json"
    };
    if let Some(home) = env(home_var) {
        let p = Path::new(&home).join(rel);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

/// The ADC file's `type` if it is a federated type `object_store` cannot load
/// itself, else `None`.
///
/// Only the `type` field is inspected, so `service_account` files (whose bodies
/// differ) don't trip a full-schema parse.
fn federated_adc_type(bytes: &[u8]) -> Option<String> {
    #[derive(Deserialize)]
    struct Probe {
        #[serde(rename = "type")]
        typ: Option<String>,
    }
    serde_json::from_slice::<Probe>(bytes)
        .ok()
        .and_then(|p| p.typ)
        .filter(|t| t == "external_account" || t == "external_account_authorized_user")
}

// ---------------------------------------------------------------------------
// Credential providers
// ---------------------------------------------------------------------------

/// Cache key suffix for an ADC file: its [`AdcStamp`], so rotating the file
/// forces a refresh.
fn cache_key(path: &Path) -> String {
    match AdcStamp::of(path) {
        Some(AdcStamp { mtime_ns, len, .. }) => format!("{}|{mtime_ns}|{len}", path.display()),
        None => format!("{}|missing", path.display()),
    }
}

/// Seconds since the UNIX epoch, which is the unit polars states expiries in.
fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Which backend a bearer token is being minted for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Bearer {
    Gcs,
    Azure,
}

impl Bearer {
    fn wrap(self, token: String) -> ObjectStoreCredential {
        match self {
            Bearer::Gcs => ObjectStoreCredential::Gcp(Arc::new(GcpCredential { bearer: token })),
            Bearer::Azure => {
                ObjectStoreCredential::Azure(Arc::new(AzureCredential::BearerToken(token)))
            }
        }
    }
}

/// Credential identity → provider, so the same credential always yields the
/// **same `Arc`**.
///
/// This is the load-bearing part of delegating to polars, and it is invisible in
/// the type system. `PlCredentialProvider::stable_cache_key` is
/// `Arc::as_ptr(..) as usize` — the pointer address — and polars folds that into
/// the key of its process-wide object-store cache. So a provider constructed
/// fresh on each call produces a different key every time, the store cache never
/// hits, and every read rebuilds its connection pool: exactly the bug this
/// delegation exists to fix, one layer down and with nothing to show for it.
///
/// Bounded and MRU like the compiled-graph cache in `graph/compiled/cache.rs`, for the
/// same reason: a caller minting a fresh `bearer_token` per query would
/// otherwise grow this without limit.
const PROVIDER_CACHE_CAP: usize = 32;

type ProviderEntries = Vec<(String, PlCredentialProvider)>;

fn provider_cache() -> &'static Mutex<ProviderEntries> {
    static CACHE: OnceLock<Mutex<ProviderEntries>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

/// Return the memoized provider for `key`, or build, store and return one.
fn memoized(key: String, build: impl FnOnce() -> PlCredentialProvider) -> PlCredentialProvider {
    let mut cache = provider_cache().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(pos) = cache.iter().position(|(k, _)| *k == key) {
        let entry = cache.remove(pos);
        let provider = entry.1.clone();
        cache.insert(0, entry);
        return provider;
    }
    let provider = build();
    cache.insert(0, (key, provider.clone()));
    cache.truncate(PROVIDER_CACHE_CAP);
    provider
}

/// A provider that returns a fixed token which never expires.
fn static_provider(kind: Bearer, token: String) -> PlCredentialProvider {
    PlCredentialProvider::from_func(move || {
        let credential = kind.wrap(token.clone());
        Box::pin(async move { Ok((credential, u64::MAX)) })
    })
}

/// A provider that runs `command` and uses its stdout as a bearer token.
///
/// The token is cached *inside the provider*, alongside polars' own
/// `FetchedCredentialsCache`, and that duplication is deliberate: polars builds
/// a fresh `FetchedCredentialsCache` every time it builds the store, and
/// `exec_with_rebuild_retry_on_err` rebuilds the store on **any** object-store
/// error — including a 404 for a missing key. Without a cache that outlives the
/// store, a batch of missing objects would spawn one subprocess per row.
///
/// The lock is held across the command run, which is what collapses a burst of
/// concurrent first-time reads into a single invocation instead of a stampede.
/// It is an async lock and the command runs on the runtime's blocking pool, so
/// the reads waiting on a slow broker are parked tasks, not blocked runtime
/// threads.
fn command_provider(kind: Bearer, command: Vec<String>, label: String) -> PlCredentialProvider {
    let cached: Arc<futures::lock::Mutex<Option<(String, u64)>>> = Arc::default();
    PlCredentialProvider::from_func(move || {
        let command = command.clone();
        let label = label.clone();
        let cached = cached.clone();
        Box::pin(async move {
            let mut guard = cached.lock().await;
            if let Some((token, expiry)) = guard.as_ref() {
                if *expiry > now_unix() {
                    return Ok((kind.wrap(token.clone()), *expiry));
                }
            }
            let token = pyo3_polars::export::polars_core::runtime::ASYNC
                .spawn_blocking(move || run_token_command(&command, TOKEN_COMMAND_TIMEOUT))
                .await
                .unwrap_or_else(|e| Err(format!("failed to run: {e}")))
                .map_err(|e| polars::prelude::polars_err!(ComputeError: "{label}: {e}"))?;
            // A token command's stdout is opaque, so a real expiry is not
            // obtainable in general. The assumed window is unchanged from when
            // it was this module's own cache TTL — what changes is that polars
            // now acts on it rather than it being invisible.
            let expiry = now_unix() + ASSUMED_TOKEN_TTL.as_secs();
            *guard = Some((token.clone(), expiry));
            Ok((kind.wrap(token), expiry))
        })
    })
}

/// An environment-variable lookup: `std::env::var_os` outside tests.
type Env<'a> = &'a dyn Fn(&str) -> Option<OsString>;

fn process_env(key: &str) -> Option<OsString> {
    std::env::var_os(key)
}

/// Which credential a remote read uses: the one decision, read by both
/// [`credential_provider`] (to install it) and [`credential_source`] (to name
/// it in an error), so the credential an error names is the one in effect.
#[derive(Clone, PartialEq, Eq)]
enum Choice {
    /// Unsigned requests (`anonymous=True`).
    Anonymous,
    /// Nothing bespoke: `object_store`'s own chain.
    Chain,
    /// A pre-obtained GCS bearer token.
    Static(String),
    /// A user-configured `token_command`, minting tokens for this backend.
    Command(Bearer, Vec<String>),
    /// A federated ambient ADC, delegated to `gcloud`: its path and `type`.
    FederatedAdc(PathBuf, String),
}

/// Every field but the bearer token, which is a secret: a test failure or a
/// log names the kind of credential, never its value.
impl std::fmt::Debug for Choice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Choice::Anonymous => f.write_str("Anonymous"),
            Choice::Chain => f.write_str("Chain"),
            Choice::Static(_) => f.write_str("Static(<redacted>)"),
            Choice::Command(bearer, command) => f
                .debug_tuple("Command")
                .field(bearer)
                .field(command)
                .finish(),
            Choice::FederatedAdc(path, typ) => f
                .debug_tuple("FederatedAdc")
                .field(path)
                .field(typ)
                .finish(),
        }
    }
}

impl Choice {
    /// How an error names this credential.
    fn label(&self, cloud_type: &CloudType) -> String {
        match self {
            Choice::Anonymous => "anonymous (unsigned requests)".to_string(),
            Choice::Chain => {
                let chain = match cloud_type {
                    CloudType::Gcp => {
                        "service account / authorized_user ADC, or the metadata server"
                    }
                    CloudType::Aws => "AWS env vars, profile, or instance role",
                    CloudType::Azure => "Azure env vars or managed identity",
                    _ => "the backend's defaults",
                };
                format!("object_store default credential chain ({chain})")
            }
            Choice::Static(_) => "gcs_bearer_token".to_string(),
            Choice::Command(_, argv) => format!("token_command {argv:?}"),
            Choice::FederatedAdc(path, typ) => format!(
                "gcloud ADC ({typ}, {}) via `{}`",
                path.display(),
                gcloud_adc_argv().join(" ")
            ),
        }
    }
}

/// Decide which credential applies. Ambient detection (a federated ADC) runs
/// whether or not any options were given: the default gcloud setup under
/// workforce federation passes none, and was once left to `object_store`,
/// which cannot parse it.
fn choose(cloud_type: &CloudType, options: Option<&CloudOptions>, env: Env<'_>) -> Choice {
    // Anonymous access is requested by skipping signing entirely; installing a
    // credential alongside it would contradict the request.
    if options.is_some_and(|o| o.anonymous == Some(true)) {
        return Choice::Anonymous;
    }
    // S3 signs with SigV4; `cloud::polars_options` rejects a bearer input
    // there before this is reached. The backends that take a bearer token,
    // named once: what a token command mints is decided here.
    let bearer = match cloud_type {
        CloudType::Gcp => Bearer::Gcs,
        CloudType::Azure => Bearer::Azure,
        _ => return Choice::Chain,
    };
    let gcs = bearer == Bearer::Gcs;
    if let Some(opts) = options {
        if let Some(token) = opts.bearer_token.as_ref().filter(|_| gcs) {
            return Choice::Static(token.clone());
        }
        if let Some(argv) = opts.token_command.as_ref() {
            return Choice::Command(bearer, argv.clone());
        }
    }
    if gcs {
        if let Some((path, typ)) = federated_adc_path(options, env) {
            return Choice::FederatedAdc(path, typ);
        }
    }
    Choice::Chain
}

/// Choose the credential provider for a remote read, if any.
///
/// `Ok(None)` means "nothing bespoke applies" and is the signal to leave the
/// credential chain to `object_store`. That distinction matters to polars:
/// `build_gcp` calls `GoogleCloudStorageBuilder::from_env()` **only** when no
/// provider is installed, which is what makes the bearer-token escape hatch
/// bypass an unparseable ambient ADC.
pub(crate) fn credential_provider(
    cloud_type: &CloudType,
    options: Option<&CloudOptions>,
) -> Result<Option<PlCredentialProvider>, CloudError> {
    provider_for(cloud_type, options, &process_env)
}

fn provider_for(
    cloud_type: &CloudType,
    options: Option<&CloudOptions>,
    env: Env<'_>,
) -> Result<Option<PlCredentialProvider>, CloudError> {
    let choice = choose(cloud_type, options, env);
    let label = choice.label(cloud_type);
    Ok(match choice {
        Choice::Anonymous | Choice::Chain => None,
        Choice::Static(token) => Some(memoized(format!("gcp:bearer:{token}"), || {
            static_provider(Bearer::Gcs, token.clone())
        })),
        Choice::Command(bearer, argv) => {
            let prefix = match bearer {
                Bearer::Gcs => "gcp",
                Bearer::Azure => "azure",
            };
            // The vector's own Debug form is the key: unlike a space-joined
            // string it cannot make two different vectors collide.
            Some(memoized(format!("{prefix}:cmd:{argv:?}"), || {
                command_provider(bearer, argv.clone(), label)
            }))
        }
        Choice::FederatedAdc(path, _) => {
            let key = format!("gcp:adc:{}", cache_key(&path));
            Some(memoized(key, || {
                command_provider(Bearer::Gcs, gcloud_adc_argv(), label)
            }))
        }
    })
}

/// How an error names the credential a read of `cloud_type` uses under
/// `options`: the same decision [`credential_provider`] installs.
pub(crate) fn credential_source(cloud_type: &CloudType, options: Option<&CloudOptions>) -> String {
    choose(cloud_type, options, &process_env).label(cloud_type)
}

/// How long a token command may run. Minting a token is a network round trip
/// at most; a command still running after this is waiting on something (a
/// prompt, a browser) no read can give it.
const TOKEN_COMMAND_TIMEOUT: Duration = Duration::from_secs(60);

/// The most a token command's stdout is read as a token, and the most of its
/// stderr an error repeats.
const TOKEN_MAX_BYTES: usize = 64 * 1024;
const STDERR_SHOWN_BYTES: usize = 512;

/// Run a token command and return its trimmed stdout. Errors do not repeat the
/// command: the caller's label names it.
///
/// `argv[0]` is the program and the rest are its arguments, handed to the
/// operating system as they are: no shell, on any platform, so a `;` or a
/// `$(...)` in an argument is that text and not a command. A caller that wants
/// shell syntax says so by naming the shell as the program (`["sh", "-c", ..]`).
///
/// The command gets no stdin (a prompt fails at once instead of waiting for a
/// terminal the plugin is not) and `timeout` to exit and close its output in;
/// past that it is killed. Blocking: call it off the async runtime's threads.
fn run_token_command(argv: &[String], timeout: Duration) -> Result<String, String> {
    use std::process::Stdio;
    use std::time::Instant;

    let (program, args) = argv
        .split_first()
        .ok_or_else(|| "failed to run: an empty argument vector".to_string())?;
    // The one child process (clippy.toml).
    #[allow(clippy::disallowed_methods)]
    let mut child = std::process::Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to run: {e}"))?;
    let deadline = Instant::now() + timeout;
    // Both pipes are drained as the command runs, or one that fills blocks it.
    let stdout = drain(child.stdout.take());
    let stderr = drain(child.stderr.take());

    let timed_out = |child: &mut std::process::Child| {
        // Best effort: the command may have exited in between.
        let _ = child.kill();
        let _ = child.wait();
        format!(
            "did not finish within {}s and was stopped",
            timeout.as_secs()
        )
    };
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() >= deadline => return Err(timed_out(&mut child)),
            Ok(None) => std::thread::sleep(Duration::from_millis(5)),
            Err(e) => return Err(format!("failed to run: {e}")),
        }
    };
    // The command has exited, but a process it started may hold a pipe open:
    // the output is waited for under the same deadline.
    let mut output = |pipe: &std::sync::mpsc::Receiver<Vec<u8>>| {
        pipe.recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .map_err(|_| timed_out(&mut child))
    };
    let (stdout, stderr) = (output(&stdout)?, output(&stderr)?);

    let token = String::from_utf8_lossy(&stdout).trim().to_string();
    if !status.success() {
        return Err(format!(
            "exited with {status}: {}",
            shown_stderr(&stderr, &token)
        ));
    }
    if token.is_empty() {
        return Err("produced no output".to_string());
    }
    Ok(token)
}

/// Read a child's pipe to its end on a thread, keeping the first
/// [`TOKEN_MAX_BYTES`] and discarding the rest.
fn drain(pipe: Option<impl std::io::Read + Send + 'static>) -> std::sync::mpsc::Receiver<Vec<u8>> {
    use std::io::Read;
    let (send, receive) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut kept = Vec::new();
        if let Some(mut pipe) = pipe {
            // A read error ends the output where it stopped.
            let _ = (&mut pipe)
                .take(TOKEN_MAX_BYTES as u64)
                .read_to_end(&mut kept);
            let _ = std::io::copy(&mut pipe, &mut std::io::sink());
        }
        let _ = send.send(kept);
    });
    receive
}

/// What an error repeats of a failed command's stderr.
///
/// It is kept because it is the only diagnosis there is ("broker down",
/// "no active account"), for a command the caller chose. It is bounded to its
/// last [`STDERR_SHOWN_BYTES`], where a failure's reason is, because an error
/// travels: into logs, and under `on_error="null_with_message"` into a
/// column. Whatever the command printed to stdout is taken to be a token and
/// never repeated.
fn shown_stderr(stderr: &[u8], stdout: &str) -> String {
    let text = String::from_utf8_lossy(stderr);
    let mut text = text.trim().to_string();
    if !stdout.is_empty() {
        text = text.replace(stdout, "<redacted>");
    }
    let mut start = text.len().saturating_sub(STDERR_SHOWN_BYTES);
    while !text.is_char_boundary(start) {
        start += 1;
    }
    if start == 0 {
        text
    } else {
        format!("…{}", &text[start..])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn opts_with(pairs: &[(&str, &str)]) -> CloudOptions {
        let map = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect::<HashMap<_, _>>();
        CloudOptions::from_map(&map).unwrap()
    }

    /// Options carrying `argv` as the wire carries it: a JSON array.
    fn opts_with_argv(argv: &[&str]) -> CloudOptions {
        opts_with(&[("token_command", &serde_json::to_string(argv).unwrap())])
    }

    fn write_adc(name: &str, body: &str) -> (PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!("pcv_cauth_{}_{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("adc.json");
        std::fs::write(&path, body).unwrap();
        (dir, path)
    }

    #[test]
    fn test_federated_adc_type() {
        let typ = |b: &[u8]| federated_adc_type(b);
        assert_eq!(
            typ(br#"{"type": "external_account"}"#).as_deref(),
            Some("external_account")
        );
        assert_eq!(
            typ(br#"{"type": "external_account_authorized_user"}"#).as_deref(),
            Some("external_account_authorized_user")
        );
        assert_eq!(typ(br#"{"type": "service_account"}"#), None);
        assert_eq!(typ(br#"{"type": "authorized_user"}"#), None);
        assert_eq!(typ(b"not json"), None);
    }

    /// The ADC probe runs on every remote read with no options, so
    /// it reads the file once per version of it: again only when its mtime
    /// or size changes.
    #[test]
    fn the_adc_probe_reads_the_file_once_per_version() {
        let (dir, path) = write_adc("probe_once", r#"{"type": "external_account"}"#);
        let reads = std::cell::Cell::new(0);
        let probe = || {
            probed_adc_type(&path, |p| {
                reads.set(reads.get() + 1);
                std::fs::read(p)
            })
        };
        assert_eq!(probe().as_deref(), Some("external_account"));
        assert_eq!(probe().as_deref(), Some("external_account"));
        assert_eq!(reads.get(), 1, "an unchanged ADC file is not read again");
        // Rotated (a new size): read again, and the new type is what applies.
        std::fs::write(&path, r#"{"type": "service_account", "x": 1}"#).unwrap();
        assert_eq!(probe(), None);
        assert_eq!(reads.get(), 2);
        assert_eq!(probe(), None);
        assert_eq!(reads.get(), 2);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// An environment holding only `vars`, so ambient detection is tested
    /// without touching the process environment the other tests share.
    fn env_of(vars: Vec<(&'static str, PathBuf)>) -> impl Fn(&str) -> Option<OsString> {
        move |key| {
            vars.iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| v.as_os_str().to_owned())
        }
    }

    #[test]
    fn ambient_federated_adc_applies_with_no_options() {
        // The default gcloud setup under workforce federation: an
        // `external_account_authorized_user` ADC and no cloud_options at all.
        // Watched failing: with `None` returning early, this chose `Chain`.
        let (dir, path) = write_adc("ambient", r#"{"type": "external_account_authorized_user"}"#);
        let env = env_of(vec![("GOOGLE_APPLICATION_CREDENTIALS", path.clone())]);
        assert_eq!(
            choose(&CloudType::Gcp, None, &env),
            Choice::FederatedAdc(path.clone(), "external_account_authorized_user".into())
        );
        assert!(provider_for(&CloudType::Gcp, None, &env).unwrap().is_some());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn no_options_and_no_federated_adc_leaves_the_chain() {
        let (dir, path) = write_adc("ambient_sa", r#"{"type": "service_account"}"#);
        let sa = env_of(vec![("GOOGLE_APPLICATION_CREDENTIALS", path.clone())]);
        assert_eq!(choose(&CloudType::Gcp, None, &sa), Choice::Chain);
        let empty = env_of(vec![]);
        assert_eq!(choose(&CloudType::Gcp, None, &empty), Choice::Chain);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A bearer token is a secret: `Choice`'s `Debug` (in a test failure, a
    /// log) names the kind of credential, never the token.
    #[test]
    fn a_choice_does_not_print_its_token() {
        let shown = format!("{:?}", Choice::Static("ya29.secret-token".into()));
        assert!(!shown.contains("secret-token"), "{shown}");
        assert!(shown.contains("Static"), "{shown}");
    }

    #[test]
    fn a_failing_credential_names_its_source() {
        let (dir, path) = write_adc("label", r#"{"type": "external_account"}"#);
        let label =
            Choice::FederatedAdc(path.clone(), "external_account".into()).label(&CloudType::Gcp);
        assert!(
            label.starts_with("gcloud ADC (external_account, "),
            "{label}"
        );
        assert!(label.contains(&path.display().to_string()), "{label}");

        let opts = opts_with_argv(&["sh", "-c", "echo broker down >&2; exit 3"]);
        let provider = credential_provider(&CloudType::Gcp, Some(&opts))
            .unwrap()
            .unwrap();
        let err = fetch(&provider).unwrap_err();
        assert!(
            err.contains(
                r#"token_command ["sh", "-c", "echo broker down >&2; exit 3"]: exited with"#
            ),
            "{err}"
        );
        assert!(err.contains("broker down"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Ask a provider for a GCS credential exactly the way `object_store` will.
    ///
    /// Goes through `into_gcp_provider()` rather than the closure directly, so
    /// what is exercised is the whole path a real read takes — including polars'
    /// own `FetchedCredentialsCache`, which this wraps the closure in.
    ///
    /// Note that each call to `into_gcp_provider()` builds a *fresh*
    /// `FetchedCredentialsCache`, which is precisely what happens every time
    /// polars rebuilds the store. That is what makes it the right tool for
    /// testing the cache that has to survive a rebuild.
    fn fetch(provider: &PlCredentialProvider) -> Result<String, String> {
        use polars::io::cloud::credential_provider::IntoCredentialProvider;

        let os_provider = provider.clone().into_gcp_provider();
        pyo3_polars::export::polars_core::runtime::ASYNC
            .block_on(os_provider.get_credential())
            .map(|c| c.bearer.clone())
            .map_err(|e| e.to_string())
    }

    #[test]
    fn test_token_command_is_run_and_used() {
        let opts = opts_with_argv(&["printf", "ya29.from-command"]);
        let provider = credential_provider(&CloudType::Gcp, Some(&opts))
            .unwrap()
            .expect("a token_command must install a provider");
        assert_eq!(fetch(&provider).unwrap(), "ya29.from-command");
    }

    /// An argument is text, not syntax: `;` and `$(...)` reach the program as
    /// they are. Held against the shell this option once ran through, which
    /// split `a;b $(echo x)` into a command named `b` (`sh: b: not found`).
    #[test]
    fn token_command_arguments_reach_the_program_literally() {
        let argv = ["printf", "%s", "a;b $(echo x)"].map(String::from);
        assert_eq!(
            run_token_command(&argv, TOKEN_COMMAND_TIMEOUT).unwrap(),
            "a;b $(echo x)"
        );
    }

    /// The same, through the option as the wire carries it and the provider a
    /// read installs, so the guarantee is the user-facing one.
    #[test]
    fn token_command_metacharacters_survive_the_wire() {
        let opts = opts_with_argv(&["printf", "%s", "tok;$(echo x)`id`"]);
        let provider = credential_provider(&CloudType::Gcp, Some(&opts))
            .unwrap()
            .unwrap();
        assert_eq!(fetch(&provider).unwrap(), "tok;$(echo x)`id`");
    }

    /// The program is looked up as written: nothing expands a `~`, a variable
    /// or a glob in it, and a missing one is an error naming the failure.
    #[test]
    fn a_missing_program_is_an_error_not_a_shell_lookup() {
        let argv = ["/nonexistent/polars-cv/broker".to_string()];
        let err = run_token_command(&argv, TOKEN_COMMAND_TIMEOUT).unwrap_err();
        assert!(err.starts_with("failed to run:"), "{err}");
    }

    fn sh(script: &str) -> Vec<String> {
        ["sh", "-c", script].map(String::from).to_vec()
    }

    /// A command that never finishes is stopped at its deadline and reported,
    /// instead of holding every read that waits on its token.
    #[test]
    fn a_token_command_that_hangs_is_stopped() {
        let started = std::time::Instant::now();
        let err = run_token_command(&sh("sleep 30"), Duration::from_millis(300)).unwrap_err();
        assert!(err.contains("did not finish within"), "{err}");
        assert!(started.elapsed() < Duration::from_secs(10), "{err}");
        // So is one that exits but leaves a process holding its output open.
        let started = std::time::Instant::now();
        let err = run_token_command(&sh("sleep 30 & printf tok"), Duration::from_millis(300))
            .unwrap_err();
        assert!(err.contains("did not finish within"), "{err}");
        assert!(started.elapsed() < Duration::from_secs(10), "{err}");
    }

    /// A token command has no stdin: one that reads it sees end-of-input at
    /// once, whatever the plugin's own stdin is.
    #[test]
    fn a_token_command_reads_no_stdin() {
        let argv = sh("if [ -t 0 ]; then printf tty; else cat; printf eof; fi");
        assert_eq!(
            run_token_command(&argv, Duration::from_secs(20)).unwrap(),
            "eof"
        );
    }

    /// A failed command's stderr is repeated for its diagnosis, but only its
    /// end, and never the stdout it printed: an error travels further than a
    /// broker's debug output should.
    #[test]
    fn a_failed_token_command_repeats_a_bounded_stderr_and_no_stdout() {
        let noisy = sh("i=0; while [ $i -lt 400 ]; do echo 0123456789abcdef >&2; \
             i=$((i+1)); done; echo broker down >&2; exit 3");
        let err = run_token_command(&noisy, Duration::from_secs(20)).unwrap_err();
        assert!(err.ends_with("broker down"), "{err}");
        assert!(err.len() < STDERR_SHOWN_BYTES + 100, "{} bytes", err.len());

        let leaky = sh("printf ya29.minted; echo 'refused token ya29.minted' >&2; exit 1");
        let err = run_token_command(&leaky, Duration::from_secs(20)).unwrap_err();
        assert!(!err.contains("ya29.minted"), "{err}");
        assert!(err.contains("refused token <redacted>"), "{err}");
    }

    /// More output than any token has does not block the command on a full
    /// pipe: it is read to its end and what is past the bound is dropped.
    #[test]
    fn a_token_command_with_a_flood_of_output_still_ends() {
        let flood = sh("head -c 1000000 /dev/zero | tr '\\0' x");
        let token = run_token_command(&flood, Duration::from_secs(20)).unwrap();
        assert_eq!(token.len(), TOKEN_MAX_BYTES);
    }

    #[test]
    fn test_no_token_command_returns_none() {
        // `aws_region` is not a credential, and S3 is not a bearer backend.
        let opts = opts_with(&[("aws_region", "eu-west-1")]);
        assert!(credential_provider(&CloudType::Aws, Some(&opts))
            .unwrap()
            .is_none());
        // No options and no federated ADC: the chain. (With a federated ADC
        // and no options, see `ambient_federated_adc_applies_with_no_options`.)
        assert!(provider_for(&CloudType::Gcp, None, &env_of(vec![]))
            .unwrap()
            .is_none());
    }

    /// The same credential must yield the *same* `Arc`, and a different one a
    /// different `Arc`.
    ///
    /// This is the guard for the property the whole delegation rests on.
    /// `PlCredentialProvider::stable_cache_key` is the `Arc`'s address, and
    /// polars folds it into the key of its process-wide object-store cache. So:
    ///
    /// * if the same credential produced a fresh `Arc` each time, the store
    ///   cache would never hit and every read would rebuild its connection pool
    ///   — silently, with no test failing;
    /// * if a *different* credential reused an `Arc`, a rotated token would be
    ///   served by a store still holding the superseded one.
    ///
    /// Watched failing in both directions: keying the memo on the scheme alone
    /// fails the `assert_ne`, and removing the memo fails the `assert_eq`.
    #[test]
    fn provider_identity_tracks_the_credential_and_only_the_credential() {
        let key = |provider: &PlCredentialProvider| provider.stable_cache_key().unwrap();

        let a = credential_provider(
            &CloudType::Gcp,
            Some(&opts_with(&[("bearer_token", "tok-a")])),
        )
        .unwrap()
        .unwrap();
        let a_again = credential_provider(
            &CloudType::Gcp,
            Some(&opts_with(&[("bearer_token", "tok-a")])),
        )
        .unwrap()
        .unwrap();
        let b = credential_provider(
            &CloudType::Gcp,
            Some(&opts_with(&[("bearer_token", "tok-b")])),
        )
        .unwrap()
        .unwrap();

        assert_eq!(
            key(&a),
            key(&a_again),
            "the same credential must reuse one provider, or polars' store cache never hits"
        );
        assert_ne!(
            key(&a),
            key(&b),
            "a changed credential must not reuse the provider, or a rotated token \
             is served by a store holding the old one"
        );
    }

    #[test]
    fn test_token_command_caches() {
        // The command appends to a file on each run; a second call within the
        // TTL must reuse the cached token and not run it again.
        //
        // This is the anti-stampede property: under the streaming engine a burst
        // of concurrent first-time reads must collapse to one subprocess, not
        // one per object. It matters more after delegation, not less —
        // `exec_with_rebuild_retry_on_err` rebuilds the store on *any*
        // object-store error including a 404, and each rebuild asks the provider
        // again.
        let dir = std::env::temp_dir().join(format!("pcv_cmd_cache_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let marker = dir.join("runs");
        // Quoted, with `/` separators: unquoted, `sh` reads a Windows
        // path's backslashes as escapes and appends somewhere else.
        let cmd = format!(
            "printf x >> '{m}'; printf 'tok-cache-{p}'",
            m = marker.display().to_string().replace('\\', "/"),
            p = std::process::id()
        );
        let opts = opts_with_argv(&["sh", "-c", cmd.as_str()]);

        let provider = credential_provider(&CloudType::Gcp, Some(&opts))
            .unwrap()
            .unwrap();
        // Two separate `into_gcp_provider()` conversions, i.e. what two store
        // builds look like. polars' own credential cache is fresh each time, so
        // only the cache *inside* our provider can collapse these.
        let first = fetch(&provider).unwrap();
        let second = fetch(&provider).unwrap();
        assert_eq!(first, second);
        // Command ran exactly once despite two calls.
        assert_eq!(std::fs::read(&marker).unwrap().len(), 1);

        // And once more through a freshly *obtained* provider, which the memo
        // must serve from cache rather than rebuild — otherwise the token cache
        // inside it would be discarded and the command would run again.
        let same = credential_provider(&CloudType::Gcp, Some(&opts))
            .unwrap()
            .unwrap();
        assert_eq!(fetch(&same).unwrap(), first);
        assert_eq!(std::fs::read(&marker).unwrap().len(), 1);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_token_command_reports_a_future_expiry() {
        // polars treats an expiry already in the past as a hard error, so the
        // assumed window must always be ahead of now. Asserted on the value the
        // provider reports rather than on the constant, since it is the sum that
        // has to be in the future.
        let opts = opts_with_argv(&["printf", "tok"]);
        let provider = credential_provider(&CloudType::Gcp, Some(&opts))
            .unwrap()
            .unwrap();
        // A successful fetch is itself the assertion: `FetchedCredentialsCache`
        // rejects a past expiry with "Invalid credential expiry".
        fetch(&provider).expect("a past expiry would be rejected by polars");
    }

    #[test]
    fn test_failing_token_command_errors() {
        // The failure now surfaces when the credential is *fetched* rather than
        // when the provider is chosen — the provider is a closure, so it cannot
        // report a subprocess failure before being called.
        let opts = opts_with_argv(&["sh", "-c", "exit 3"]);
        let provider = credential_provider(&CloudType::Gcp, Some(&opts))
            .unwrap()
            .unwrap();
        let err = fetch(&provider).unwrap_err();
        assert!(
            err.contains("exited with"),
            "expected the exit status in the message, got {err}"
        );
    }

    #[test]
    fn test_service_account_adc_is_left_to_object_store() {
        // A non-federated ADC must not be intercepted (no provider installed);
        // no command is run, and object_store's own chain handles it.
        let (dir, path) = write_adc("sa", r#"{"type": "service_account", "client_email": "x"}"#);
        let opts = opts_with(&[("google_application_credentials", path.to_str().unwrap())]);
        assert!(credential_provider(&CloudType::Gcp, Some(&opts))
            .unwrap()
            .is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_explicit_service_account_skips_delegation() {
        // Even with a federated file present, an explicit SA option means the
        // caller chose that credential; we must not override it.
        let (dir, path) = write_adc("fed", r#"{"type": "external_account"}"#);
        let opts = opts_with(&[
            ("google_service_account", "/some/sa.json"),
            ("google_application_credentials", path.to_str().unwrap()),
        ]);
        assert!(credential_provider(&CloudType::Gcp, Some(&opts))
            .unwrap()
            .is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_federated_adc_installs_a_provider() {
        // The positive half of the two tests above: a federated ADC is exactly
        // the case object_store cannot load, so it must install a provider.
        // Without this, deleting the detection entirely would leave both
        // negative tests green.
        let (dir, path) = write_adc("fed_pos", r#"{"type": "external_account"}"#);
        let opts = opts_with(&[("google_application_credentials", path.to_str().unwrap())]);
        assert!(
            credential_provider(&CloudType::Gcp, Some(&opts))
                .unwrap()
                .is_some(),
            "a federated ADC must be delegated"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_anonymous_installs_no_credential() {
        // Anonymous access is requested by skipping signing; installing a
        // credential alongside it would contradict the request.
        let opts = opts_with(&[("anonymous", "true"), ("bearer_token", "tok")]);
        assert!(credential_provider(&CloudType::Gcp, Some(&opts))
            .unwrap()
            .is_none());
    }
}
