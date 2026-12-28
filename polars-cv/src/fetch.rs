//! Stage one of every path-based read: a column of paths → bytes.
//!
//! The `file_path` source is two stages welded together — fetch the bytes a path
//! names, then decode them as an image. This module is the first stage on its
//! own, so both consumers share one mechanism:
//!
//! - graph execution (`graph::compiled`) fetches, then decodes;
//! - the `read_file_bytes` expression (`crate::read_bytes`) fetches, and stops.
//!
//! Keeping them on one implementation means a change to fetching — a new scheme,
//! a credential fix, a retry policy — lands once and applies to both, and the
//! error text a user sees is the same either way.
//!
//! # A window ahead of the rows
//!
//! Fetching is **per plugin call** — one morsel under the streaming engine,
//! which for a Parquet scan is a whole row group, and the whole column under
//! the in-memory engine. A [`Fetcher`] covers one call's path column. When a
//! row asks for its bytes ([`Fetcher::bytes`]), the fetcher starts fetching
//! that row's remote path and those of the next rows up to polars'
//! concurrency budget (`pl_async::get_concurrency_limit`, set by
//! `POLARS_CONCURRENCY_BUDGET`) on polars' `ASYNC` runtime, then waits for its
//! own. Each row thread therefore keeps a window of fetches in flight just
//! ahead of what it decodes. Network time overlaps decoding, and a call holds
//! a window's worth of encoded images rather than all of them. Each distinct
//! path is fetched once per call; its body is freed when the last row naming
//! it has read it. Local paths are read inline per row, one at a time.
//!
//! It does not fetch every remote path of the call before the first row
//! decodes (`tests/test_fetch_window.py`).
//!
//! # Security
//!
//! A path column is data, and data can come from somewhere you do not control.
//! [`PathPolicy`] is the allowlist both entry points check against, and it lives
//! here for the same reason the rest of this module does: it is the one stage
//! both consumers share, so a restriction lands for both at once and cannot be
//! set on one and forgotten on the other.
//!
//! It is **default-deny**: a path reader that is not told where it may read
//! reads nothing. `allowed_roots=` on `source("file_path", ...)`,
//! `.cv.read_bytes(...)` and the header-metadata functions names the locations,
//! and `allowed_roots=["*"]` is the explicit opt-in to reading anywhere the
//! process can. Every reader turns its `allowed_roots` (present or absent) into
//! a policy through [`PathPolicy::resolve`], the only constructor: there is no
//! `Default`, so a reader cannot be written that quietly reads everything.
//!
//! Both functions take the policy as a required argument rather than reading it
//! from a field somewhere: a caller that forgets it does not silently get the
//! unrestricted behaviour, it fails to compile.

use std::collections::HashMap;
use std::ops::Deref;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use futures::future::AbortHandle;
use polars::prelude::*;
use pyo3_polars::export::polars_core::runtime::ASYNC;

use url::Url;

use crate::cloud::{self, CloudOptions};

/// Make `path` absolute and resolve `.` / `..` textually.
///
/// Used when a path cannot be canonicalized (it does not exist yet). Purely
/// lexical, so it cannot see through a symlink — which is why
/// [`PathPolicy::check`] canonicalizes first and only falls back to this.
fn lexical_absolute(path: &Path) -> PathBuf {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("/"))
            .join(path)
    };
    let mut out = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::CurDir => {}
            // `..` above the root stays at the root, matching the kernel.
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Canonicalize `path` if it exists; otherwise resolve as much of it as does
/// exist and lexically reattach the missing suffix.
///
/// A plain `canonicalize` fails outright for a path that has not been created
/// yet, and falling all the way back to [`lexical_absolute`] leaves any
/// symlinked ancestor unresolved — on macOS, `std::env::temp_dir()` lives
/// under `/var`, itself a symlink to `/private/var`, so a not-yet-existing
/// file under an allowed temp-dir root would compare unequal to that root's
/// canonicalized form even though both denote the same location. Walking up
/// to the nearest existing ancestor and reattaching the missing suffix keeps
/// the two forms comparable.
fn resolve_best_effort(path: &Path) -> PathBuf {
    if let Ok(resolved) = std::fs::canonicalize(path) {
        return resolved;
    }
    let absolute = lexical_absolute(path);
    let mut suffix: Vec<&std::ffi::OsStr> = Vec::new();
    let mut ancestor = absolute.as_path();
    while let Some(parent) = ancestor.parent() {
        suffix.push(ancestor.file_name().unwrap_or_default());
        ancestor = parent;
        if let Ok(mut resolved) = std::fs::canonicalize(ancestor) {
            suffix.reverse();
            resolved.extend(suffix);
            return resolved;
        }
    }
    absolute
}

/// One allowed location: a local directory or a remote URI prefix.
#[derive(Debug, Clone)]
enum AllowedRoot {
    /// A local directory, resolved as far as it exists.
    Local(PathBuf),
    /// An `http(s)://` location, compared as a URL: see [`HttpRoot`].
    Http(HttpRoot),
    /// An object-store URI prefix, normalized to end in `/` so that
    /// `s3://bucket/public` cannot also admit `s3://bucket/public-evil/...`.
    /// Compared as text: an object key is sent as written.
    Object(String),
}

/// An allowed `http(s)://` location, held as the parts a request is made of.
///
/// A URL is not its text: `%2e%2e`, `\`, a tab inside `..`, an upper-case
/// host and an explicit default port all parse to something other than what
/// they spell, so a text prefix admits URLs that request something else. A
/// candidate is admitted when its parsed scheme, host and port equal the
/// root's and its path segments start with the root's.
#[derive(Debug, Clone)]
struct HttpRoot {
    /// The root as its denial shows it.
    shown: String,
    scheme: String,
    host: Option<String>,
    port: Option<u16>,
    /// Path segments, without the empty one a trailing `/` leaves.
    segments: Vec<String>,
}

impl HttpRoot {
    fn new(root: &str, url: &Url) -> Result<Self, String> {
        if !url.username().is_empty() || url.password().is_some() {
            return Err(format!(
                "allowed_roots entry '{root}' carries credentials (user@host), which \
                 an allowed location does not have. Write the host alone."
            ));
        }
        if url.query().is_some() || url.fragment().is_some() {
            return Err(format!(
                "allowed_roots entry '{root}' has a query or fragment; an allowed \
                 location is a scheme, a host and a path."
            ));
        }
        let mut shown = url.to_string();
        if !shown.ends_with('/') {
            shown.push('/');
        }
        Ok(Self {
            shown,
            scheme: url.scheme().to_string(),
            host: url.host_str().map(str::to_string),
            port: url.port_or_known_default(),
            segments: path_segments(url),
        })
    }

    fn admits(&self, url: &Url) -> bool {
        url.scheme() == self.scheme
            && url.host_str() == self.host.as_deref()
            && url.port_or_known_default() == self.port
            && path_segments(url).starts_with(&self.segments)
    }
}

/// A URL's path segments, without the empty one a trailing `/` leaves.
fn path_segments(url: &Url) -> Vec<String> {
    let mut segments: Vec<String> = url
        .path_segments()
        .map(|s| s.map(str::to_string).collect())
        .unwrap_or_default();
    if segments.last().is_some_and(String::is_empty) {
        segments.pop();
    }
    segments
}

/// Whether some reading of `path` has a `.` or `..` segment: as written, or
/// once `%2e`, `%2f` and `%5c` are decoded and `\` is taken for a separator.
///
/// URL parsing resolves the segments it recognises, but `..%2fsecret` is one
/// opaque segment to it and two to a server that decodes before it routes; an
/// object key goes out as written, through HTTP layers that may not leave it
/// so. Neither is a shape anybody writes on purpose, so under a policy both
/// are refused rather than reasoned about.
fn has_dot_segment(path: &str) -> bool {
    let mut decoded = String::with_capacity(path.len());
    let mut rest = path;
    while let Some(at) = rest.find('%') {
        decoded.push_str(&rest[..at]);
        let code = rest.get(at + 1..at + 3).map(str::to_ascii_lowercase);
        match code.as_deref() {
            Some("2e") => decoded.push('.'),
            Some("2f") => decoded.push('/'),
            Some("5c") => decoded.push('\\'),
            _ => {
                decoded.push('%');
                rest = &rest[at + 1..];
                continue;
            }
        }
        rest = &rest[at + 3..];
    }
    decoded.push_str(rest);
    decoded
        .split(['/', '\\'])
        .any(|segment| segment == "." || segment == "..")
}

/// A path the policy admitted, as the read takes it: the read is handed what
/// the check judged, not the string to read a second time.
pub(crate) enum Admitted<'p> {
    Local(LocalFile<'p>),
    Remote(cloud::Remote),
}

/// An admitted local path.
pub(crate) struct LocalFile<'p> {
    /// The file to open: resolved, under a list of roots.
    path: PathBuf,
    /// The roots it was admitted by; `None` under `["*"]`.
    roots: Option<&'p [AllowedRoot]>,
}

impl LocalFile<'_> {
    /// Open the file, and under a list of roots confirm that what opened is
    /// inside one.
    ///
    /// The check resolved a name, and a name can be re-pointed (a symlink
    /// swapped in) before it is opened. So the path opened is the resolved
    /// one, and where the platform can say which file a handle holds (Linux,
    /// macOS) that file's own path is checked again: a swap then finds the
    /// read refused, whatever it won. Elsewhere the window is narrowed to a
    /// swap of the resolved path itself, not closed.
    pub(crate) fn open(&self) -> std::io::Result<std::fs::File> {
        let file = cloud::open_regular_file(&self.path)?;
        if let Some(roots) = self.roots {
            if let Some(opened) = opened_path(&file) {
                if !inside_a_local_root(roots, &opened) {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "the path changed while it was being opened, and now \
                         resolves outside every allowed root",
                    ));
                }
            }
        }
        Ok(file)
    }

    /// The whole file, unless it says that it has more than `most` bytes.
    fn read(&self, most: u64) -> std::io::Result<Vec<u8>> {
        use std::io::Read;
        let mut file = self.open()?;
        let length = file.metadata()?.len();
        if length > most {
            return Err(std::io::Error::new(
                std::io::ErrorKind::FileTooLarge,
                too_large(length),
            ));
        }
        // `read_to_end` makes room for the length the file says it has, and gives an
        // error where there is none. `Vec::with_capacity` would end the process.
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        Ok(bytes)
    }
}

/// The most bytes that a value of a `Binary` column can have.
const MOST_IN_A_VALUE: u64 = u32::MAX as u64;

fn too_large(length: u64) -> String {
    format!("{length} bytes, and a Binary column holds values of up to {MOST_IN_A_VALUE}")
}

fn inside_a_local_root(roots: &[AllowedRoot], resolved: &Path) -> bool {
    roots.iter().any(|root| match root {
        AllowedRoot::Local(dir) => resolved.starts_with(dir),
        AllowedRoot::Http(_) | AllowedRoot::Object(_) => false,
    })
}

/// The path of the file `file` holds, where the platform records one.
#[cfg(target_os = "linux")]
fn opened_path(file: &std::fs::File) -> Option<PathBuf> {
    use std::os::fd::AsRawFd;
    // `None` without a mounted `/proc`.
    std::fs::read_link(format!("/proc/self/fd/{}", file.as_raw_fd())).ok()
}

/// The path of the file `file` holds, where the platform records one.
#[cfg(target_os = "macos")]
fn opened_path(file: &std::fs::File) -> Option<PathBuf> {
    use std::os::fd::AsRawFd;
    use std::os::unix::ffi::OsStrExt;
    let mut buf = [0u8; libc::PATH_MAX as usize];
    // SAFETY: `F_GETPATH` writes a NUL-terminated path of at most `PATH_MAX`
    // bytes into the buffer, which is that long; the descriptor is open for
    // as long as `file` is borrowed.
    let status = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETPATH, buf.as_mut_ptr()) };
    if status == -1 {
        return None;
    }
    let len = buf.iter().position(|&b| b == 0)?;
    Some(PathBuf::from(std::ffi::OsStr::from_bytes(&buf[..len])))
}

/// The path of the file `file` holds, where the platform records one.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn opened_path(_file: &std::fs::File) -> Option<PathBuf> {
    None
}

/// Where a path column is permitted to read from.
///
/// Built only by [`PathPolicy::resolve`] — there is no `Default` and no other
/// constructor, so "what does an unconfigured reader get" has one answer, an
/// error. Either a *deny by default* list (a path that matches no entry is
/// refused, rather than being read and hoped about) or the explicit
/// [`ALLOW_ANY`] opt-in.
///
/// Local and remote entries live in one list because they are one question —
/// "may this column read that?" — and splitting them is how a sandbox comes to
/// cover the filesystem while leaving `s3://` open. An entry is remote if it
/// parses as a remote URI (`cloud::Remote::parse`), local otherwise.
#[derive(Debug, Clone)]
pub struct PathPolicy {
    scope: Scope,
}

/// What a [`PathPolicy`] admits. Never empty: [`PathPolicy::resolve`] refuses
/// an empty list, which would deny everything while reading as a policy.
#[derive(Debug, Clone)]
enum Scope {
    /// `allowed_roots=["*"]`: any path the process can read, local or remote.
    Any,
    /// Only a path inside one of these.
    Roots(Vec<AllowedRoot>),
}

/// The `allowed_roots` entry that opts in to reading any path. Alone only.
pub const ALLOW_ANY: &str = "*";

impl PathPolicy {
    /// The policy for a reader's `allowed_roots`, given or absent: the one
    /// place that decides, so no reader has an open default of its own.
    ///
    /// - absent: an error. A path column is data, so reading it unconfigured
    ///   is a choice the caller has to make out loud.
    /// - `["*"]`: any path, local or remote ([`ALLOW_ANY`]).
    /// - otherwise: only the listed roots. An empty list is refused (it would
    ///   allow nothing, which is a mistake rather than a policy), and so is
    ///   `"*"` beside real roots (it would silently make them decoration).
    ///
    /// Local roots are canonicalized so the comparison in [`check`](Self::check)
    /// is between two resolved paths; a root that does not exist is kept in
    /// lexical form rather than dropped, so a typo'd root denies everything
    /// instead of silently widening the policy. An object-store root is a URI
    /// prefix; an `http(s)://` root is a URL ([`HttpRoot`]), refused when it
    /// carries credentials, a query or a fragment.
    pub fn resolve(allowed_roots: Option<&[String]>) -> Result<Self, String> {
        let Some(roots) = allowed_roots else {
            return Err(format!(
                "no path is readable because allowed_roots is not set. A path column \
                 is data, so nothing is allowed by default, local paths and remote \
                 URLs (s3://, gs://, az://, http(s)://) alike. Allow the locations it \
                 may name, e.g. allowed_roots=[\"/srv/images\", \"s3://bucket/public/\"], \
                 or opt in to reading any path the process can with \
                 allowed_roots=[\"{ALLOW_ANY}\"]."
            ));
        };
        if roots.is_empty() {
            return Err(format!(
                "allowed_roots=[] would allow no path at all. List the locations to \
                 allow, e.g. allowed_roots=[\"/srv/images\"], or opt in to reading any \
                 path with allowed_roots=[\"{ALLOW_ANY}\"]."
            ));
        }
        if roots.iter().any(|root| root == ALLOW_ANY) {
            return if roots.len() == 1 {
                Ok(Self { scope: Scope::Any })
            } else {
                Err(format!(
                    "allowed_roots={roots:?} mixes \"{ALLOW_ANY}\" (any path) with \
                     specific roots, which would make the roots meaningless. Use \
                     [\"{ALLOW_ANY}\"] alone, or list only the roots."
                ))
            };
        }
        let roots = roots
            .iter()
            .map(|root| {
                Ok(match cloud::Remote::parse(root)? {
                    Some(cloud::Remote::Http(url)) => AllowedRoot::Http(HttpRoot::new(root, &url)?),
                    Some(cloud::Remote::Object(mut prefix)) => {
                        if !prefix.ends_with('/') {
                            prefix.push('/');
                        }
                        AllowedRoot::Object(prefix)
                    }
                    None => AllowedRoot::Local(resolve_best_effort(Path::new(root))),
                })
            })
            .collect::<Result<_, String>>()?;
        Ok(Self {
            scope: Scope::Roots(roots),
        })
    }

    /// Refuse `path` unless it falls inside an allowed root; admitted, it
    /// comes back as the read takes it ([`Admitted`]).
    ///
    /// Local paths are canonicalized before comparison, so `..` segments and
    /// symlinks are resolved rather than compared as text — a check against the
    /// literal string would be defeated by `/allowed/../etc/passwd`. When the
    /// file itself does not exist, [`resolve_best_effort`] resolves as much of
    /// its ancestry as does exist so a symlinked root still compares equal; the
    /// read then fails as not-found, which is the same answer.
    ///
    /// The comparison is component-wise ([`Path::starts_with`]), so an allowed
    /// root of `/data/images` does not also admit `/data/images-private`.
    ///
    /// An `http(s)://` path is compared as the URL the request will be made
    /// to ([`HttpRoot`]), and that parsed URL is what the read is handed.
    pub(crate) fn check(&self, path: &str) -> Result<Admitted<'_>, String> {
        let roots = match &self.scope {
            Scope::Any => None,
            Scope::Roots(roots) => Some(roots.as_slice()),
        };
        if let Some(remote) = cloud::Remote::parse(path)? {
            if let Some(roots) = roots {
                Self::check_remote(roots, path, &remote)?;
            }
            return Ok(Admitted::Remote(remote));
        }
        // The file the read will open ([`cloud::local_file_path`]), not a
        // second reading of the string: a URL it refuses is refused here too.
        let candidate = cloud::local_file_path(path).map_err(|e| match roots {
            Some(roots) => Self::denial(roots, path, &e.to_string()),
            None => format!("Failed to read local file '{path}': {e}"),
        })?;
        let Some(roots) = roots else {
            return Ok(Admitted::Local(LocalFile {
                path: candidate,
                roots: None,
            }));
        };
        let resolved = resolve_best_effort(&candidate);
        if inside_a_local_root(roots, &resolved) {
            Ok(Admitted::Local(LocalFile {
                path: resolved,
                roots: Some(roots),
            }))
        } else {
            Err(Self::denial(
                roots,
                path,
                "it is outside every allowed root",
            ))
        }
    }

    fn check_remote(
        roots: &[AllowedRoot],
        path: &str,
        remote: &cloud::Remote,
    ) -> Result<(), String> {
        // For a URL, only its path: a query is not routed on.
        let routed = match remote {
            cloud::Remote::Http(_) => path.split(['?', '#']).next().unwrap_or(path),
            cloud::Remote::Object(_) => path,
        };
        if has_dot_segment(routed) {
            return Err(Self::denial(
                roots,
                path,
                "it contains a '.' or '..' segment",
            ));
        }
        let allowed = roots.iter().any(|root| match (root, remote) {
            (AllowedRoot::Http(root), cloud::Remote::Http(url)) => root.admits(url),
            (AllowedRoot::Object(prefix), cloud::Remote::Object(path)) => {
                path.starts_with(prefix.as_str())
                    // `s3://bucket/public/` also permits the exact prefix
                    // with no trailing slash.
                    || path.len() + 1 == prefix.len() && prefix.starts_with(path.as_str())
            }
            _ => false,
        });
        if allowed {
            Ok(())
        } else {
            Err(Self::denial(
                roots,
                path,
                "it is outside every allowed root",
            ))
        }
    }

    /// Admit the location an HTTP read was redirected to, or say why not.
    ///
    /// A redirect is the server choosing the next path, so it is judged as a
    /// path from the column is: by the same roots, before it is requested. An
    /// allowed host cannot send a read to another host, or to a part of
    /// itself the policy does not name.
    pub(crate) fn admit_redirect(&self, location: &Url) -> Result<Url, String> {
        // Only an http(s) location is ever followed, so the scheme is judged
        // before the roots: a `file:` or object-store location is then refused
        // the same way on every platform. Checked as a path first,
        // `file:///etc/passwd` is a local file on Unix but no local path at all
        // on Windows, and the refusal read differently on each.
        if !matches!(location.scheme(), "http" | "https") {
            return Err(format!(
                "the redirect to '{location}' is not followed: it is not an http(s) URL"
            ));
        }
        match self.check(location.as_str()) {
            Ok(Admitted::Remote(cloud::Remote::Http(url))) => Ok(url),
            Ok(_) => Err(format!(
                "the redirect to '{location}' is not followed: it is not an http(s) URL"
            )),
            Err(denial) => Err(format!(
                "the redirect is not followed: {denial} Add the location to \
                 allowed_roots to follow it."
            )),
        }
    }

    /// A denial that says what was refused and what would be accepted.
    fn denial(roots: &[AllowedRoot], path: &str, reason: &str) -> String {
        let roots: Vec<String> = roots
            .iter()
            .map(|root| match root {
                AllowedRoot::Local(dir) => dir.display().to_string(),
                AllowedRoot::Http(root) => root.shown.clone(),
                AllowedRoot::Object(prefix) => prefix.clone(),
            })
            .collect();
        format!(
            "path '{path}' is not permitted: {reason}. This column is restricted \
             by allowed_roots={roots:?}; a path is accepted only if it resolves \
             inside one of them."
        )
    }
}

/// One call's fetches for one path column: a window ahead of its rows (see
/// the module docs).
///
/// Built per call; building reads only the column (which rows name which
/// distinct remote path), so it makes no request. Shared by every thread that
/// runs the call's rows. Dropping it aborts the fetches no row waited for.
pub struct Fetcher<'a> {
    ca: &'a StringChunked,
    policy: &'a PathPolicy,
    /// Per row, the index in `entries` of its remote path, when the policy
    /// admits it; `None` for a null, local or refused path. A refused path is
    /// never requested: the point of a sandbox is that the request is not
    /// made, and [`Fetcher::bytes`] reports the refusal for the row.
    slots: Vec<Option<usize>>,
    /// One per distinct remote path.
    entries: Vec<Arc<Entry>>,
    shared: Arc<Shared>,
    /// How many rows past the one being read a read starts fetching: polars'
    /// concurrency budget, which also bounds the requests in flight.
    window: usize,
}

/// What a call's in-flight fetches share with it.
struct Shared {
    options: Option<CloudOptions>,
    /// The call's policy, for the redirects a fetch meets.
    policy: PathPolicy,
    /// How much of each object the window fetches: the whole of it, or for a
    /// header fetcher ([`Fetcher::headers`]) a prefix.
    reach: cloud::Reach,
    /// Fetched bodies held now, and the most held at once.
    resident: AtomicUsize,
    peak: AtomicUsize,
}

/// One distinct remote path of a call.
struct Entry {
    path: String,
    /// The path as the policy admitted it: what is requested.
    target: cloud::Remote,
    /// Rows that have yet to read this path. The body is freed when the last
    /// one has.
    uses_left: AtomicUsize,
    state: Mutex<State>,
    done: Condvar,
}

enum State {
    /// Not requested yet.
    Idle,
    /// Requested; the handle aborts it if the call ends first.
    Fetching(AbortHandle),
    /// Fetched (or failed), awaiting the rows that read it.
    Done(Result<Arc<Vec<u8>>, String>),
    /// Every row that names it has read it.
    Released,
}

impl Entry {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Start fetching, on polars' runtime, unless already started.
    fn start(self: &Arc<Self>, shared: &Arc<Shared>) {
        let mut state = self.lock();
        if !matches!(*state, State::Idle) {
            return;
        }
        let (entry, shared) = (Arc::clone(self), Arc::clone(shared));
        let (fetch, handle) = futures::future::abortable(async move {
            let unfinished = Unfinished(Arc::clone(&entry));
            let result = cloud::read_remote_budgeted(
                &entry.target,
                shared.options.as_ref(),
                shared.reach,
                &shared.policy,
            )
            .await;
            entry.finish(result, &shared);
            drop(unfinished);
        });
        *state = State::Fetching(handle);
        drop(state);
        drop(ASYNC.spawn(fetch));
    }

    fn finish(&self, result: Result<Vec<u8>, String>, shared: &Shared) {
        let mut state = self.lock();
        if !matches!(*state, State::Fetching(_)) {
            return;
        }
        if result.is_ok() {
            let now = shared.resident.fetch_add(1, Ordering::SeqCst) + 1;
            shared.peak.fetch_max(now, Ordering::SeqCst);
        }
        *state = State::Done(result.map(Arc::new));
        self.done.notify_all();
    }

    /// The fetched body, once fetched. The entry must have been started.
    fn wait(&self) -> Result<Arc<Vec<u8>>, String> {
        let mut state = self.lock();
        loop {
            match &*state {
                State::Done(result) => return result.clone(),
                State::Fetching(_) => {
                    state = self.done.wait(state).unwrap_or_else(|p| p.into_inner());
                }
                State::Idle | State::Released => {
                    return Err(format!(
                        "internal: '{}' read outside its fetch window",
                        self.path
                    ))
                }
            }
        }
    }

    /// One row has read this path; free the body after the last.
    fn release_one(&self, shared: &Shared) {
        if self.uses_left.fetch_sub(1, Ordering::SeqCst) != 1 {
            return;
        }
        let mut state = self.lock();
        if matches!(*state, State::Done(Ok(_))) {
            shared.resident.fetch_sub(1, Ordering::SeqCst);
        }
        *state = State::Released;
    }
}

/// Held by a fetch while it runs: dropped before [`Entry::finish`] has run
/// (the task panicked, or was aborted), it ends the fetch as an error.
///
/// [`Entry::wait`] has no timeout of its own, because a fetch has no honest
/// total one: every wait inside a fetch is bounded instead (connect and idle
/// timeouts, the body cap, a token command's deadline). That leaves a fetch
/// that ends without an answer, which would park its rows for good; this is
/// what answers them.
struct Unfinished(Arc<Entry>);

impl Drop for Unfinished {
    fn drop(&mut self) {
        let mut state = self.0.lock();
        if matches!(*state, State::Fetching(_)) {
            *state = State::Done(Err("the fetch ended without a result".to_string()));
            self.0.done.notify_all();
        }
    }
}

/// How much of a remote object a header read fetches first, as the first
/// local read takes: an image header is usually in the first few KiB.
const HEADER_PREFIX: usize = 64 * 1024;

impl<'a> Fetcher<'a> {
    /// The fetcher for `ca`, a call's path column.
    ///
    /// `policy` is required rather than optional so a new caller cannot reach
    /// the network by omitting it.
    pub fn new(
        ca: &'a StringChunked,
        options: Option<&CloudOptions>,
        policy: &'a PathPolicy,
    ) -> Self {
        Self::with_reach(ca, options, policy, cloud::Reach::Whole)
    }

    fn with_reach(
        ca: &'a StringChunked,
        options: Option<&CloudOptions>,
        policy: &'a PathPolicy,
        reach: cloud::Reach,
    ) -> Self {
        let mut index: HashMap<&str, usize> = HashMap::new();
        let mut entries: Vec<Arc<Entry>> = Vec::new();
        let slots = ca
            .iter()
            .map(|path| {
                let path = path?;
                let Ok(Admitted::Remote(target)) = policy.check(path) else {
                    return None;
                };
                let slot = *index.entry(path).or_insert_with(|| {
                    entries.push(Arc::new(Entry {
                        path: path.to_string(),
                        target,
                        uses_left: AtomicUsize::new(0),
                        state: Mutex::new(State::Idle),
                        done: Condvar::new(),
                    }));
                    entries.len() - 1
                });
                entries[slot].uses_left.fetch_add(1, Ordering::Relaxed);
                Some(slot)
            })
            .collect();
        Fetcher {
            ca,
            policy,
            slots,
            entries,
            shared: Arc::new(Shared {
                options: options.cloned(),
                policy: policy.clone(),
                reach,
                resident: AtomicUsize::new(0),
                peak: AtomicUsize::new(0),
            }),
            window: polars::io::pl_async::get_concurrency_limit().max(1) as usize,
        }
    }

    /// The cloud options this fetcher reads with (test instrumentation).
    #[cfg(test)]
    pub(crate) fn options(&self) -> Option<&CloudOptions> {
        self.shared.options.as_ref()
    }

    /// Row `row`'s bytes: `None` for a null path.
    ///
    /// Every read in the plugin passes through here (or
    /// [`HeaderFetcher::header`]), so the policy check here is what makes the
    /// sandbox total. A remote path's bytes are shared, not copied; a local
    /// file is read now.
    pub fn bytes(&self, row: usize) -> Result<Option<Bytes<'_>>, String> {
        self.fetched(row, u64::MAX)
    }

    /// Row `row`'s bytes as a value of a `Binary` column: a local file's as they were
    /// read, and a copy of what a remote path's rows share. What a value cannot hold is
    /// refused, a local file before it is read.
    pub fn value(&self, row: usize) -> Result<Option<Vec<u8>>, String> {
        let path = || self.ca.get(row).unwrap_or_default();
        let value = match self.fetched(row, MOST_IN_A_VALUE)? {
            None => return Ok(None),
            Some(Bytes::Local(bytes)) => bytes,
            Some(Bytes::Remote(remote)) => {
                let mut bytes = Vec::new();
                let room = bytes.try_reserve_exact(remote.body.len());
                room.map_err(|e| format!("No memory for remote file '{}': {e}", path()))?;
                bytes.extend_from_slice(&remote.body);
                bytes
            }
        };
        match value.len() as u64 {
            0..=MOST_IN_A_VALUE => Ok(Some(value)),
            length => Err(format!(
                "Failed to read '{}': {}",
                path(),
                too_large(length)
            )),
        }
    }

    /// Row `row`'s bytes as this fetcher's window fetched them: the body, or
    /// for a [`HeaderFetcher`]'s window a remote object's prefix. A local file
    /// with more than `most` is refused.
    fn fetched(&self, row: usize, most: u64) -> Result<Option<Bytes<'_>>, String> {
        let Some(path) = self.ca.get(row) else {
            return Ok(None);
        };
        let Some(slot) = self.slots[row] else {
            // Not an admitted remote path: a refusal, or a local file, read
            // as the check resolved it.
            return match self.policy.check(path)? {
                Admitted::Local(file) => file
                    .read(most)
                    .map(|b| Some(Bytes::Local(b)))
                    .map_err(|e| format!("Failed to read local file '{path}': {e}")),
                Admitted::Remote(_) => Err(format!("internal: remote path '{path}' has no fetch")),
            };
        };
        let entry = &self.entries[slot];
        for ahead in row..(row + 1 + self.window).min(self.slots.len()) {
            if let Some(slot) = self.slots[ahead] {
                self.entries[slot].start(&self.shared);
            }
        }
        match entry.wait() {
            Ok(body) => Ok(Some(Bytes::Remote(RemoteBytes {
                body,
                entry,
                shared: &self.shared,
            }))),
            Err(e) => {
                entry.release_one(&self.shared);
                Err(format!("Failed to read remote file '{path}': {e}"))
            }
        }
    }
}

/// Why the beginning of a file gave no header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoHeader {
    /// Nothing that is read here begins like it, whatever follows.
    Unknown,
    /// More of the file may give one.
    Unfinished,
}

/// The fetcher for header-only reads: its window fetches each remote
/// object's first [`HEADER_PREFIX`] bytes, as a local file's header is read,
/// rather than the whole object. It has no `bytes`: its window holds
/// prefixes, which no body reader may take for a whole object.
pub struct HeaderFetcher<'a> {
    window: Fetcher<'a>,
}

impl<'a> HeaderFetcher<'a> {
    /// The header fetcher for `ca`, a call's path column (`policy` as for
    /// [`Fetcher::new`]).
    pub fn new(
        ca: &'a StringChunked,
        options: Option<&CloudOptions>,
        policy: &'a PathPolicy,
    ) -> Self {
        HeaderFetcher {
            window: Fetcher::with_reach(
                ca,
                options,
                policy,
                cloud::Reach::Prefix(HEADER_PREFIX as u64),
            ),
        }
    }

    /// Read row `row`'s path only as far as `parse` needs: `parse` over the
    /// file's leading bytes, and whether they are all of it; `None` when they
    /// hold no header or the path is null.
    ///
    /// A local file is read in a growing prefix (64 KiB, then four times as
    /// much each time `parse` is [`Unfinished`](NoHeader::Unfinished)) until it
    /// answers or the file ends — an image header is usually in the first few KiB, but a
    /// JPEG's frame header may sit behind large EXIF/comment segments. A
    /// remote file's prefix is what the window fetched; when it cannot tell
    /// from that, the whole object is read once. The [`PathPolicy`] check
    /// applies to both.
    pub fn header<T>(
        &self,
        row: usize,
        parse: impl Fn(&[u8], bool) -> Result<T, NoHeader>,
    ) -> Result<Option<T>, String> {
        let is_answer = |found: &_| !matches!(found, Err(NoHeader::Unfinished));
        let window = &self.window;
        let Some(path) = window.ca.get(row) else {
            return Ok(None);
        };
        if let Some(slot) = window.slots[row] {
            let Some(prefix) = window.bytes(row)? else {
                return Ok(None);
            };
            // Only exactly a prefix's length is a cut-off prefix. Fewer is the
            // whole object; more is a server that ignored `Range` and sent it
            // all. Either way there is nothing more to read, and what `parse`
            // makes of it is the answer.
            let whole = prefix.len() != HEADER_PREFIX;
            let found = parse(&prefix, whole);
            if is_answer(&found) || whole {
                return Ok(found.ok());
            }
            drop(prefix);
            // Rare (a header behind a large segment), so read in line;
            // `block_in_place_on` is safe from any thread polars runs rows on.
            let object = ASYNC
                .block_in_place_on(cloud::read_remote_budgeted(
                    &window.entries[slot].target,
                    window.shared.options.as_ref(),
                    cloud::Reach::Whole,
                    window.policy,
                ))
                .map_err(|e| format!("Failed to read remote file '{path}': {e}"))?;
            return Ok(parse(&object, true).ok());
        }
        let Admitted::Local(file) = window.policy.check(path)? else {
            return Err(format!("internal: remote path '{path}' has no fetch"));
        };
        // One handle, read further each time: the file checked is the file
        // every prefix comes from.
        let failed = |e: std::io::Error| format!("Failed to read local file '{path}': {e}");
        let mut file = file.open().map_err(failed)?;
        let mut bytes = Vec::new();
        let mut limit = HEADER_PREFIX;
        loop {
            use std::io::Read;
            let more = limit - bytes.len();
            // Reading into it makes room as well, but ends the process where there is
            // none.
            bytes
                .try_reserve_exact(more)
                .map_err(|e| failed(e.into()))?;
            let read = (&mut file)
                .take(more as u64)
                .read_to_end(&mut bytes)
                .map_err(failed)?;
            let whole = read < more;
            let found = parse(&bytes, whole);
            if is_answer(&found) || whole {
                return Ok(found.ok());
            }
            limit = limit.saturating_mul(4);
        }
    }
}

impl Drop for Fetcher<'_> {
    fn drop(&mut self) {
        for entry in &self.entries {
            if let State::Fetching(handle) = &*entry.lock() {
                handle.abort();
            }
        }
        if !self.entries.is_empty() {
            LAST_PEAK_RESIDENT.store(self.shared.peak.load(Ordering::SeqCst), Ordering::SeqCst);
        }
    }
}

/// One row's bytes: a fetched remote body (shared with the call's other rows
/// naming the same path) or a local file read for this row.
pub enum Bytes<'f> {
    Remote(RemoteBytes<'f>),
    Local(Vec<u8>),
}

/// A fetched body held for one row; dropping it counts the row as read.
pub struct RemoteBytes<'f> {
    body: Arc<Vec<u8>>,
    entry: &'f Arc<Entry>,
    shared: &'f Shared,
}

impl Drop for RemoteBytes<'_> {
    fn drop(&mut self) {
        self.entry.release_one(self.shared);
    }
}

impl Deref for Bytes<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Bytes::Remote(remote) => remote.body.as_slice(),
            Bytes::Local(bytes) => bytes,
        }
    }
}

/// The most fetched remote bodies one call held at once, for the most recent
/// call that fetched any (`_lib._last_fetch_peak_resident`).
static LAST_PEAK_RESIDENT: AtomicUsize = AtomicUsize::new(0);

/// See [`LAST_PEAK_RESIDENT`].
pub(crate) fn last_peak_resident() -> usize {
    LAST_PEAK_RESIDENT.load(Ordering::SeqCst)
}

/// What an unreadable path does to the query.
///
/// Distinct from the graph's [`RowErrorPolicy`](crate::graph::RowErrorPolicy):
/// this one is settled at *fetch* time, before any graph node runs, and it is
/// the only policy the `read_bytes` expression has — that path has no graph at
/// all.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FetchErrorPolicy {
    /// An unreadable path fails the whole query (the default).
    #[default]
    Raise,
    /// An unreadable path yields null for that row only.
    Null,
}

view_buffer::naming::named_variants!(FetchErrorPolicy: "What an unreadable path does to the query.\n\nSettled at fetch time, before any graph node runs, which is why it is not\n:class:`RowErrorPolicy`: ``.cv.read_bytes()`` has no graph at all, and\n``source(\"file_path\")`` resolves its bytes before the graph starts.\n- RAISE: an unreadable path fails the whole query.\n- NULL: an unreadable path yields null for that row only." {
    "raise" => Raise,
    "null" => Null,
});

impl FetchErrorPolicy {
    /// Whether a failure nulls the row rather than failing the query.
    pub fn nulls_the_row(self) -> bool {
        self == FetchErrorPolicy::Null
    }
}

/// Parse an `on_error` setting into "nulls the row on failure".
///
/// Shared by the `file_path` source and the `read_file_bytes` expression so the
/// accepted values and the rejection message cannot drift between them.
/// `context` names what is being configured, e.g. `node 'src'`.
///
/// Reads [`FetchErrorPolicy::NAMED`] rather than matching on string literals,
/// so the values accepted here are exactly the generated Python enum's — the
/// expected-values half of the message included. Spelling them by
/// hand is how the two Python call sites came to carry their own copies of the
/// list.
pub fn parse_on_error(value: &str, context: &str) -> PolarsResult<bool> {
    match view_buffer::naming::lookup(FetchErrorPolicy::NAMED, value) {
        Some(policy) => Ok(policy.nulls_the_row()),
        None => Err(polars_err!(ComputeError:
            "Unknown on_error value '{}' for {} (expected one of {:?})",
            value, context, view_buffer::naming::names(FetchErrorPolicy::NAMED)
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn column(paths: &[Option<&str>]) -> StringChunked {
        StringChunked::from_iter_options("paths".into(), paths.iter().copied())
    }

    /// One path read through a one-row call's fetcher, as every consumer
    /// reads it.
    fn read(path: &str, policy: &PathPolicy) -> Result<Option<Vec<u8>>, String> {
        let ca = column(&[Some(path)]);
        let fetcher = Fetcher::new(&ca, None, policy);
        fetcher.bytes(0).map(|b| b.map(|b| b.to_vec()))
    }

    /// A loopback HTTP server answering every GET with `body`, and how many
    /// requests it has answered.
    fn serve(body: &'static [u8]) -> (String, Arc<AtomicUsize>) {
        use std::io::{BufRead, BufReader};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let hits = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&hits);
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let hits = Arc::clone(&counted);
                std::thread::spawn(move || {
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut stream = stream;
                    loop {
                        // One request: lines up to the blank one.
                        let mut line = String::new();
                        let mut saw_request = false;
                        loop {
                            line.clear();
                            if reader.read_line(&mut line).unwrap_or(0) == 0 {
                                return;
                            }
                            if line == "\r\n" {
                                break;
                            }
                            saw_request = true;
                        }
                        if !saw_request {
                            return;
                        }
                        hits.fetch_add(1, Ordering::SeqCst);
                        let head =
                            format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", body.len());
                        if stream.write_all(head.as_bytes()).is_err()
                            || stream.write_all(body).is_err()
                        {
                            return;
                        }
                    }
                });
            }
        });
        (base, hits)
    }

    fn policy(roots: &[&str]) -> PathPolicy {
        PathPolicy::resolve(Some(
            &roots.iter().map(|r| r.to_string()).collect::<Vec<_>>(),
        ))
        .unwrap()
    }

    /// The explicit opt-in, for tests of the fetch machinery that are not
    /// about the sandbox.
    fn open() -> PathPolicy {
        policy(&[ALLOW_ANY])
    }

    /// Deliberately replaces `default_policy_allows_everything`: the unrestricted
    /// default was removed (#171), so what is pinned now is that unrestricted is
    /// something a caller spells out.
    #[test]
    fn the_opt_in_allows_everything() {
        let p = open();
        for path in ["/etc/passwd", "relative.png", "s3://bucket/k", "http://h/x"] {
            assert!(p.check(path).is_ok(), "{path}");
        }
    }

    /// Absent `allowed_roots` is the one input with no policy: it names the
    /// option and both ways out.
    #[test]
    fn an_absent_allowed_roots_is_refused_naming_the_option_and_both_ways_out() {
        let err = PathPolicy::resolve(None).unwrap_err();
        assert!(err.contains("allowed_roots is not set"), "{err}");
        assert!(err.contains(r#"allowed_roots=["/srv/images""#), "{err}");
        assert!(err.contains(r#"allowed_roots=["*"]"#), "{err}");
    }

    #[test]
    fn an_empty_list_and_a_star_beside_roots_are_refused() {
        let err = PathPolicy::resolve(Some(&[])).unwrap_err();
        assert!(err.contains("allowed_roots=[]"), "{err}");
        assert!(err.contains(r#"["*"]"#), "{err}");

        let mixed = ["/srv".to_string(), "*".to_string()];
        let err = PathPolicy::resolve(Some(&mixed)).unwrap_err();
        assert!(err.contains("mixes"), "{err}");

        // Two stars are still not "a star alone".
        let twice = ["*".to_string(), "*".to_string()];
        assert!(PathPolicy::resolve(Some(&twice)).is_err());
    }

    /// `*` opts in only as the whole entry: a root that merely contains one is a
    /// path like any other, and admits only what it names.
    #[test]
    fn a_star_inside_a_root_is_not_the_opt_in() {
        let p = policy(&["/srv/*"]);
        assert!(p.check("/etc/passwd").is_err());
    }

    #[test]
    fn remote_prefix_matches_on_a_path_boundary() {
        let p = policy(&["s3://bucket/public"]);
        assert!(p.check("s3://bucket/public/a.png").is_ok());
        assert!(p.check("s3://bucket/public").is_ok(), "the prefix itself");
        // The classic prefix bug: a sibling key that merely starts with the
        // same characters must not be admitted.
        assert!(p.check("s3://bucket/public-evil/a.png").is_err());
        assert!(p.check("s3://bucket/private/a.png").is_err());
        assert!(p.check("s3://other/public/a.png").is_err());
    }

    #[test]
    fn remote_and_local_roots_do_not_cross_admit() {
        // One list, two kinds of entry: a local root must not admit a remote
        // URI that happens to share its text, or vice versa. Splitting these
        // into separate options is how a sandbox comes to cover the disk and
        // leave the network open.
        let p = policy(&["s3://bucket/public"]);
        assert!(p.check("/bucket/public/a.png").is_err());
        let p = policy(&["/srv/images"]);
        assert!(p.check("s3://srv/images/a.png").is_err());
    }

    #[test]
    fn remote_traversal_segments_are_refused() {
        let p = policy(&["https://host/pub"]);
        assert!(p.check("https://host/pub/../secret/x").is_err());
    }

    /// An `http(s)://` path is judged as the URL the request is made to. Each
    /// refused spelling here starts with the root's text and requests
    /// something outside it.
    #[test]
    fn an_http_path_is_judged_as_the_url_it_requests() {
        let p = policy(&["https://host/pub"]);
        for inside in [
            "https://host/pub/a.png",
            "https://host/pub",
            "https://host/pub/",
            "https://host/pub/deep/er/a.png?size=2#frag",
            // The same location, spelled otherwise.
            "https://HOST/pub/a.png",
            "HTTPS://host/pub/a.png",
            "https://host:443/pub/a.png",
            // An encoded separator alone walks nowhere.
            "https://host/pub/o%2Fa.png",
            "https://host/pub/a..b/..c/d...png",
        ] {
            assert!(p.check(inside).is_ok(), "{inside}");
        }
        for outside in [
            // Dot segments a URL parser resolves, however they are spelled.
            "https://host/pub/%2e%2e/private/x",
            "https://host/pub/%2E%2E/private/x",
            "https://host/pub/%2e./private/x",
            "https://host/pub/.%2E/private/x",
            "https://host/pub/./%2e%2e/private/x",
            "https://host/pub/.\t./private/x",
            "https://host/pub/.\n./private/x",
            "https://host/pub\\..\\private\\x",
            "https://host/pub/..\\private/x",
            // Ones it does not, which a server that decodes first would.
            "https://host/pub/..%2fprivate/x",
            "https://host/pub/%2e%2e%2Fprivate%2fx",
            "https://host/pub/..%5cprivate/x",
            "https://host/pub/a/%2f../x",
            // A dot segment that stays inside is still nothing anybody writes.
            "https://host/pub/a/../b.png",
            "https://host/pub/./a.png",
            // Not the root's path, host, port or scheme.
            "https://host/public-private/x",
            "https://host/pu",
            "https://host/PUB/a.png",
            "https://host.evil.com/pub/a.png",
            "https://host@evil.com/pub/a.png",
            "https://host:443@evil.com/pub/a.png",
            "https://host%2fpub@evil.com/pub/a.png",
            "https://evil.com/https://host/pub/a.png",
            "https://host:8443/pub/a.png",
            "http://host/pub/a.png",
            "http://host:443/pub/a.png",
            "https://host/?https://host/pub/a.png",
            "https://host/x#/pub/a.png",
        ] {
            let err = p
                .check(outside)
                .err()
                .unwrap_or_else(|| panic!("{outside}"));
            assert!(err.contains("is not permitted"), "{outside}: {err}");
        }
    }

    /// What is admitted is what is requested: the read gets the parsed URL
    /// the check compared, not the string to parse again.
    #[test]
    fn the_admitted_url_is_the_one_compared() {
        let p = policy(&["http://Host:80/pub/"]);
        let Ok(Admitted::Remote(cloud::Remote::Http(url))) = p.check("HTTP://HOST/pub/a%20b.png")
        else {
            panic!("not admitted as an http URL");
        };
        assert_eq!(url.as_str(), "http://host/pub/a%20b.png");
    }

    #[test]
    fn an_http_root_is_a_location_and_nothing_else() {
        // A bare host admits the whole host, and only that host.
        let p = policy(&["https://host"]);
        assert!(p.check("https://host/any/thing.png").is_ok());
        assert!(p.check("https://host.evil.com/any/thing.png").is_err());
        assert!(p.check("https://host@evil.com/").is_err());
        for bad in [
            "https://user@host/pub",
            "https://user:pw@host/pub",
            "https://host/pub?x=1",
            "https://host/pub#x",
        ] {
            let err = PathPolicy::resolve(Some(&[bad.to_string()])).unwrap_err();
            assert!(err.contains("allowed_roots entry"), "{bad}: {err}");
        }
    }

    /// An object key is sent as written, so it is compared as written; a dot
    /// segment in any spelling is still refused.
    #[test]
    fn an_object_key_with_a_dot_segment_is_refused_however_spelled() {
        let p = policy(&["s3://bucket/public"]);
        assert!(p.check("s3://bucket/public/a%20b/c.d..png").is_ok());
        for outside in [
            "s3://bucket/public/../private/x",
            "s3://bucket/public/%2e%2e/private/x",
            "s3://bucket/public/.%2E/private/x",
            "s3://bucket/public/..%2fprivate/x",
            "s3://bucket/public/./x",
            "S3://bucket/public/x",
            "s3://bucket@other/public/x",
        ] {
            assert!(p.check(outside).is_err(), "{outside}");
        }
    }

    /// A redirect is judged by the roots a path is, and its refusal names the
    /// target and the way to allow it.
    #[test]
    fn a_redirect_is_admitted_only_inside_the_roots() {
        let to = |s: &str| Url::parse(s).unwrap();
        let p = policy(&["https://host/pub"]);
        assert!(p.admit_redirect(&to("https://host/pub/b.png")).is_ok());
        for outside in [
            "https://host/private/x",
            "https://evil.com/pub/b.png",
            "http://169.254.169.254/latest/meta-data/",
        ] {
            let err = p.admit_redirect(&to(outside)).unwrap_err();
            assert!(err.contains(outside), "{err}");
            assert!(err.contains("allowed_roots"), "{err}");
        }
        // A location that is not http(s) is refused as such under any roots,
        // on every platform, before the roots are consulted.
        let err = p.admit_redirect(&to("file:///etc/passwd")).unwrap_err();
        assert!(err.contains("not an http(s) URL"), "{err}");
        // Under the opt-in any http(s) location is followed, and nothing else.
        assert!(open().admit_redirect(&to("http://other/x")).is_ok());
        for other in ["file:///etc/passwd", "s3://bucket/key", "ftp://host/x"] {
            let err = open().admit_redirect(&to(other)).unwrap_err();
            assert!(err.contains("not an http(s) URL"), "{err}");
        }
    }

    #[test]
    fn local_paths_are_resolved_before_comparison() {
        let root = std::env::temp_dir().join("polars_cv_policy_root");
        let inside = root.join("inside");
        std::fs::create_dir_all(&inside).unwrap();
        std::fs::write(inside.join("a.bin"), b"x").unwrap();

        let p = policy(&[root.to_str().unwrap()]);
        assert!(p.check(inside.join("a.bin").to_str().unwrap()).is_ok());
        // Textual containment is not enough: `..` must be resolved, or the
        // check is defeated by a path that literally contains the root.
        let escape = format!("{}/inside/../../etc/passwd", root.display());
        assert!(p.check(&escape).is_err(), "{escape}");
        // A sibling directory sharing the root's prefix is outside it.
        let sibling = format!("{}-other/a.bin", root.display());
        assert!(p.check(&sibling).is_err(), "{sibling}");
        // A file that does not exist cannot be canonicalized; it is still
        // judged, so a miss inside the root reads as not-found rather than as
        // a policy hole.
        assert!(p
            .check(inside.join("missing.bin").to_str().unwrap())
            .is_ok());
        assert!(p.check("/definitely/not/here.bin").is_err());

        std::fs::remove_dir_all(&root).ok();
    }

    /// A `file://` URL is judged as the file it reads, by the one resolver
    /// both use: a host component (`file://host/etc/passwd`) once passed the
    /// check as the relative path `host/etc/passwd` — inside a root holding
    /// the working directory — while the read opened `/etc/passwd`.
    #[test]
    fn a_file_url_is_judged_as_the_file_it_reads() {
        let p = policy(&["."]);
        let outside = std::env::temp_dir().join("polars_cv_file_url_escape.bin");
        std::fs::write(&outside, b"secret").unwrap();
        let escape = format!("file://anyhost{}", outside.display());
        assert!(p.check(&escape).is_err(), "{escape}");
        let err = read(&escape, &p).unwrap_err();
        assert!(!err.contains("secret"), "{err}");
        // Unrestricted, a host still names no local file: refused, not guessed.
        assert!(read(&escape, &open()).is_err());
        std::fs::remove_file(&outside).ok();

        // A percent-encoded file URL is the decoded file, for both.
        let root = std::env::temp_dir().join("polars_cv_file_url_root");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("a b.bin"), b"spaced").unwrap();
        let p = policy(&[root.to_str().unwrap()]);
        let url = format!("file://{}/a%20b.bin", root.display());
        assert!(p.check(&url).is_ok(), "{url}");
        assert_eq!(read(&url, &p).unwrap().unwrap(), b"spaced");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn a_nonexistent_root_denies_rather_than_widens() {
        // A typo'd root must not silently become "allow everything".
        let p = policy(&["/no/such/root/here"]);
        assert!(p.check("/etc/passwd").is_err());
        assert!(p.check("/no/such/root/here/a.png").is_ok());
    }

    #[test]
    fn a_denied_remote_path_is_never_fetched() {
        // The point of a sandbox is that the request is never made: a denied
        // path gets no fetch at all, and its row reports the refusal.
        let ca = column(&[Some("s3://blocked/a.png")]);
        let p = policy(&["s3://allowed/"]);
        let fetcher = Fetcher::new(&ca, None, &p);
        assert!(fetcher.entries.is_empty());
        let err = fetcher.bytes(0).err().unwrap();
        assert!(err.contains("is not permitted"), "{err}");
    }

    #[test]
    fn a_denied_local_path_is_refused_before_reading() {
        let dir = std::env::temp_dir().join("polars_cv_policy_deny");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("readable.bin");
        std::fs::write(&path, b"payload").unwrap();

        // The file exists and is readable; only the policy stands in the way.
        let err = read(path.to_str().unwrap(), &policy(&["/some/other/root"])).unwrap_err();
        assert!(err.contains("is not permitted"), "{err}");
        assert!(
            err.contains("allowed_roots"),
            "message must say what would be accepted: {err}"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn local_and_null_paths_make_no_fetch() {
        let ca = column(&[Some("/tmp/a.png"), None, Some("relative/b.png")]);
        let p = open();
        assert!(Fetcher::new(&ca, None, &p).entries.is_empty());
        assert!(Fetcher::new(&column(&[]), None, &p).entries.is_empty());
        assert!(Fetcher::new(&ca, None, &p).bytes(1).unwrap().is_none());
    }

    #[test]
    fn local_files_are_read_verbatim() {
        let dir = std::env::temp_dir().join("polars_cv_fetch_local");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bytes.bin");
        // Deliberately not valid image data: fetching must not care.
        let payload: Vec<u8> = (0u8..=255).collect();
        std::fs::File::create(&path)
            .unwrap()
            .write_all(&payload)
            .unwrap();

        let p = open();
        assert_eq!(read(path.to_str().unwrap(), &p).unwrap().unwrap(), payload);
        // The `file://` form resolves to the same file.
        let uri = format!("file://{}", path.to_str().unwrap());
        assert_eq!(read(&uri, &p).unwrap().unwrap(), payload);

        std::fs::remove_file(&path).ok();
    }

    /// A bare filename containing a colon (legal on Unix) is read literally,
    /// not parsed as a URL with the scheme before the colon.
    #[cfg(unix)]
    #[test]
    fn a_filename_with_a_colon_is_a_path() {
        let dir = std::env::temp_dir().join("polars_cv_fetch_colon");
        std::fs::create_dir_all(&dir).unwrap();
        let colon = dir.join("frame:2.txt");
        std::fs::write(&colon, b"colon").unwrap();
        assert_eq!(
            read(colon.to_str().unwrap(), &open()).unwrap().unwrap(),
            b"colon"
        );
        assert_eq!(
            read(colon.to_str().unwrap(), &policy(&[dir.to_str().unwrap()]))
                .unwrap()
                .unwrap(),
            b"colon"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A device is not a file to read as an image: it has no size, so no
    /// read of it ends by itself.
    #[cfg(unix)]
    #[test]
    fn a_path_that_is_not_a_regular_file_is_refused() {
        for path in ["/dev/null", "/dev/zero"] {
            let err = read(path, &open()).unwrap_err();
            assert!(err.contains("not a regular file"), "{path}: {err}");
        }
        let ca = column(&[Some("/dev/zero")]);
        let p = open();
        let err = HeaderFetcher::new(&ca, None, &p)
            .header(0, |_, _| Err::<(), _>(NoHeader::Unfinished))
            .unwrap_err();
        assert!(err.contains("not a regular file"), "{err}");
    }

    /// The parse of a local file's beginning is told whether that is all of the
    /// file, also where the file ends just where the read does. One that says no
    /// more can help is not asked again.
    #[test]
    fn a_header_parse_knows_whether_it_has_the_whole_file() {
        let path = std::env::temp_dir().join(format!("polars_cv_whole_{}", std::process::id()));
        let n = HEADER_PREFIX;
        for (size, expected) in [
            (0, vec![(0, true)]),
            (n - 1, vec![(n - 1, true)]),
            (n, vec![(n, false), (n, true)]),
            (n + 1, vec![(n, false), (n + 1, true)]),
            (4 * n, vec![(n, false), (4 * n, false), (4 * n, true)]),
        ] {
            std::fs::write(&path, vec![7; size]).unwrap();
            let (ca, p) = (column(&[path.to_str()]), open());
            for (no, expected) in [
                (NoHeader::Unknown, &expected[..1]),
                (NoHeader::Unfinished, &expected[..]),
            ] {
                let calls = std::cell::RefCell::new(vec![]);
                let answer = HeaderFetcher::new(&ca, None, &p).header(0, |bytes, whole| {
                    calls.borrow_mut().push((bytes.len(), whole));
                    Err::<(), _>(no)
                });
                assert_eq!(answer, Ok(None));
                assert_eq!(calls.into_inner(), expected, "{size} bytes, {no:?}");
            }
        }
        std::fs::remove_file(&path).ok();
    }

    /// A name that is re-pointed between the check and the open does not
    /// read what it now points at: a symlink inside the root is flipped
    /// between a file inside it and one outside while rows read it, and no
    /// read returns the outside file's bytes.
    #[cfg(unix)]
    #[test]
    fn a_symlink_swapped_after_the_check_does_not_escape() {
        use std::sync::atomic::AtomicBool;
        let base = std::env::temp_dir().join(format!("polars_cv_toctou_{}", std::process::id()));
        let (root, outside) = (base.join("root"), base.join("outside"));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(root.join("benign.bin"), b"benign").unwrap();
        std::fs::write(outside.join("secret.bin"), b"SECRET").unwrap();
        let link = root.join("link.bin");
        std::os::unix::fs::symlink(root.join("benign.bin"), &link).unwrap();

        let stop = Arc::new(AtomicBool::new(false));
        let flipper = {
            let (stop, root, outside, link) = (
                Arc::clone(&stop),
                root.clone(),
                outside.clone(),
                link.clone(),
            );
            std::thread::spawn(move || {
                let staged = root.join("staged");
                let mut out = false;
                while !stop.load(Ordering::Relaxed) {
                    out = !out;
                    let target = if out {
                        outside.join("secret.bin")
                    } else {
                        root.join("benign.bin")
                    };
                    // Atomic: the name always resolves, to one or the other.
                    std::os::unix::fs::symlink(target, &staged).unwrap();
                    std::fs::rename(&staged, &link).unwrap();
                }
            })
        };

        let p = policy(&[root.to_str().unwrap()]);
        let (mut read_benign, mut leaked) = (0, 0);
        for _ in 0..20_000 {
            match read(link.to_str().unwrap(), &p) {
                Ok(Some(bytes)) if bytes == b"benign" => read_benign += 1,
                Ok(Some(bytes)) if bytes == b"SECRET" => leaked += 1,
                Ok(other) => panic!("read {other:?}"),
                Err(_) => {}
            }
        }
        stop.store(true, Ordering::Relaxed);
        flipper.join().unwrap();
        std::fs::remove_dir_all(&base).ok();
        assert_eq!(leaked, 0, "the file outside the root was read");
        assert!(read_benign > 0, "the file inside the root never read");
    }

    /// A fetch that ends without an answer (its task panicked) reports to the
    /// rows waiting on it, which would otherwise wait for good.
    #[test]
    fn a_fetch_that_dies_answers_its_waiters() {
        let entry = Arc::new(Entry {
            path: "http://h/x".into(),
            target: cloud::Remote::parse("http://h/x").unwrap().unwrap(),
            uses_left: AtomicUsize::new(1),
            state: Mutex::new(State::Idle),
            done: Condvar::new(),
        });
        let dying = Arc::clone(&entry);
        let (fetch, handle) = futures::future::abortable(async move {
            let _unfinished = Unfinished(dying);
            std::thread::sleep(std::time::Duration::from_millis(50));
            panic!("a fetch task dying mid-read");
        });
        *entry.lock() = State::Fetching(handle);
        drop(ASYNC.spawn(fetch));
        let (send, receive) = std::sync::mpsc::channel();
        std::thread::spawn(move || send.send(entry.wait()));
        let waited = receive
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the waiter was never answered");
        assert!(waited.unwrap_err().contains("ended without a result"));
    }

    #[test]
    fn a_missing_local_file_is_reported() {
        let err = read("/nonexistent/polars-cv/missing.png", &open()).unwrap_err();
        assert!(err.contains("Failed to read local file"), "{err}");
        assert!(err.contains("missing.png"), "{err}");
    }

    #[test]
    fn a_failed_fetch_is_reported_at_its_row() {
        // An S3 store refuses a bearer-token command before any request.
        let ca = column(&[Some("s3://bucket/key.png")]);
        let options = CloudOptions::from_map(&HashMap::from([(
            "token_command".to_string(),
            r#"["printf", "tok"]"#.to_string(),
        )]))
        .unwrap();
        let p = open();
        let fetcher = Fetcher::new(&ca, Some(&options), &p);
        let err = fetcher.bytes(0).err().unwrap();
        assert!(
            err.contains("Failed to read remote file 's3://bucket/key.png'"),
            "{err}"
        );
        assert!(err.contains("S3 does not"), "{err}");
    }

    /// Rows naming one path share one fetch and one body, which is freed once
    /// the last of them has read it.
    #[test]
    fn rows_naming_one_path_share_one_fetch() {
        let (base, hits) = serve(b"body");
        let (a, b) = (format!("{base}/a.png"), format!("{base}/b.png"));
        let ca = column(&[Some(&a), Some(&b), Some(&a)]);
        let p = open();
        let fetcher = Fetcher::new(&ca, None, &p);
        assert_eq!(fetcher.entries.len(), 2);
        let first = fetcher.bytes(0).unwrap().unwrap();
        let again = fetcher.bytes(2).unwrap().unwrap();
        assert_eq!(&*first, b"body");
        assert_eq!(
            first.as_ptr(),
            again.as_ptr(),
            "one body, not a copy per row"
        );
        drop((first, again));
        assert_eq!(&*fetcher.bytes(1).unwrap().unwrap(), b"body");
        assert_eq!(hits.load(Ordering::SeqCst), 2);
        assert_eq!(
            fetcher.shared.resident.load(Ordering::SeqCst),
            0,
            "all freed"
        );
    }

    /// A read fetches its own row and the window after it: never more, and
    /// the window does fill.
    #[test]
    fn a_read_fetches_its_window_ahead() {
        let (base, hits) = serve(b"x");
        let window = polars::io::pl_async::get_concurrency_limit() as usize;
        let urls: Vec<String> = (0..window + 8).map(|i| format!("{base}/{i}.png")).collect();
        let ca = column(&urls.iter().map(|u| Some(u.as_str())).collect::<Vec<_>>());
        let p = open();
        let fetcher = Fetcher::new(&ca, None, &p);
        drop(fetcher.bytes(0).unwrap());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while hits.load(Ordering::SeqCst) < window + 1 {
            assert!(
                std::time::Instant::now() < deadline,
                "the window never filled"
            );
            std::thread::yield_now();
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(hits.load(Ordering::SeqCst), window + 1);
    }

    #[test]
    fn parse_on_error_accepts_exactly_raise_and_null() {
        assert!(!parse_on_error("raise", "node 'a'").unwrap());
        assert!(parse_on_error("null", "node 'a'").unwrap());
        let err = parse_on_error("skip", "node 'a'").unwrap_err().to_string();
        assert!(err.contains("Unknown on_error value 'skip'"), "{err}");
        assert!(err.contains("node 'a'"), "{err}");
    }
}
