//! The process-wide compiled-graph cache: one compilation per distinct graph,
//! a hit validated by full equality of the kwargs.

use polars::prelude::*;
use std::sync::{Arc, Mutex, OnceLock};

use super::compile::CompiledGraph;
use super::credentials::{split, Credentials};

// ============================================================================
// Process-wide compiled-graph cache
// ============================================================================

/// Maximum number of compiled graphs kept resident. Each entry is small
/// (the parsed spec, no data), so this mostly bounds pathological churn from
/// many distinct pipelines in one process.
pub(super) const GRAPH_CACHE_CAP: usize = 32;

pub(super) type CacheEntries = Vec<(u64, Arc<CompiledGraph>)>;

pub(super) fn graph_cache() -> &'static Mutex<CacheEntries> {
    static CACHE: OnceLock<Mutex<CacheEntries>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

/// The cache's entries, through a poisoned lock too. Every state the entries
/// pass through under the lock is a list of whole `(hash, graph)` pairs (a
/// lookup moves one to the front, an insert adds one and truncates), so a
/// panic while it was held leaves at worst one entry missing: a later miss.
/// Unwrapping the poison instead made every later pipeline call panic.
fn entries() -> std::sync::MutexGuard<'static, CacheEntries> {
    graph_cache().lock().unwrap_or_else(|p| p.into_inner())
}

pub(super) fn cache_key_hash(graph_json: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    graph_json.hash(&mut hasher);
    hasher.finish()
}

/// Fetch the compiled form of a graph, compiling and caching on miss, with
/// the call's own credentials beside it.
///
/// The cache keys on the graph with every `cloud_options` value redacted
/// ([`split`]): graphs differing only in credentials share one entry, and
/// each call reads with the credentials it brought, never a cached one.
/// A hit requires both the hash **and** full equality of the redacted JSON
/// against the stored copy — the hash alone is never trusted.
/// Most-recently-used entries are kept at the front; the lock is never held
/// during compilation.
pub(crate) fn get_or_compile(graph_json: &str) -> PolarsResult<(Arc<CompiledGraph>, Credentials)> {
    let (redacted, credentials) = split(graph_json)?;
    let key = redacted.json();
    let hash = cache_key_hash(key);

    {
        let mut cache = entries();
        if let Some(pos) = cache
            .iter()
            .position(|(h, compiled)| *h == hash && compiled.key.graph_json == key)
        {
            let entry = cache.remove(pos);
            let compiled = entry.1.clone();
            cache.insert(0, entry);
            return Ok((compiled, credentials));
        }
    }

    // Compile outside the lock; concurrent misses may compile the same graph
    // twice, which is harmless (the result is deterministic).
    let compiled = Arc::new(CompiledGraph::compile(&redacted)?);

    let mut cache = entries();
    let already_present = cache
        .iter()
        .any(|(h, c)| *h == hash && c.key.graph_json == key);
    if !already_present {
        cache.insert(0, (hash, compiled.clone()));
        cache.truncate(GRAPH_CACHE_CAP);
    }
    Ok((compiled, credentials))
}

/// Every cached graph's key, most recent first (test instrumentation).
#[cfg(test)]
pub(super) fn cached_keys() -> Vec<String> {
    entries()
        .iter()
        .map(|(_, c)| c.key.graph_json.clone())
        .collect()
}
