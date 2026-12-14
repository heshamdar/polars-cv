//! Credentials kept out of the compiled-graph cache: every `cloud_options`
//! value is lifted out of a graph before it is cached or compiled, and handed
//! to the call that brought it.

use std::borrow::Cow;
use std::collections::HashMap;

use polars::prelude::*;
use serde_json::Value;

use crate::cloud::CloudOptions;

/// What every `cloud_options` value reads as in a [`RedactedGraph`].
pub(crate) const REDACTED: &str = "<redacted>";

/// A graph's JSON with every `cloud_options` value replaced by [`REDACTED`]
/// (the option names stay). The only form the compiled-graph cache keys on and
/// compiles, and built only by [`split`], so no secret can reach the cache.
pub(crate) struct RedactedGraph<'a>(Cow<'a, str>);

impl RedactedGraph<'_> {
    pub(crate) fn json(&self) -> &str {
        &self.0
    }
}

/// One call's cloud options, by the id of the root whose source carried them.
/// Never cached: a call reads with its own, so a rotated token is used by the
/// next call.
#[derive(Default)]
pub(crate) struct Credentials(HashMap<String, CloudOptions>);

impl Credentials {
    /// The options node `id`'s source carried, parsed.
    pub(crate) fn for_node(&self, id: &str) -> Option<&CloudOptions> {
        self.0.get(id)
    }
}

/// Split `graph_json` into its credential-free form and this call's options.
///
/// Every value is lifted, not only the ones known to be secret: `cloud_options`
/// passes `object_store` keys through by name, so no list of secret keys could
/// be complete. Nothing in compilation reads the values. A map with a
/// non-string value is redacted but not lifted: the graph's parse refuses it.
pub(crate) fn split(graph_json: &str) -> PolarsResult<(RedactedGraph<'_>, Credentials)> {
    // The common case pays no parse: a `cloud_options` key cannot be written
    // without its name or a `\u` escape.
    if !graph_json.contains("cloud_options") && !graph_json.contains("\\u") {
        return Ok((
            RedactedGraph(Cow::Borrowed(graph_json)),
            Credentials::default(),
        ));
    }
    let Ok(mut graph) = crate::wire::from_str::<Value>(graph_json) else {
        // Not JSON: compiling it raises the parse error, which quotes no value.
        return Ok((
            RedactedGraph(Cow::Borrowed(graph_json)),
            Credentials::default(),
        ));
    };
    let mut lifted = HashMap::new();
    if let Some(nodes) = graph.get_mut("nodes").and_then(Value::as_object_mut) {
        for (id, node) in nodes {
            let Some(Value::Object(options)) =
                node.pointer_mut("/input/decode/source/cloud_options")
            else {
                continue;
            };
            let map: Option<HashMap<String, String>> = options
                .iter()
                .map(|(k, v)| Some((k.clone(), v.as_str()?.to_string())))
                .collect();
            for value in options.values_mut().filter(|v| v.is_string()) {
                *value = Value::from(REDACTED);
            }
            if let Some(map) = map {
                let parsed =
                    CloudOptions::from_map(&map).map_err(|e| polars_err!(ComputeError: "{e}"))?;
                lifted.insert(id.clone(), parsed);
            }
        }
    }
    Ok((
        RedactedGraph(Cow::Owned(graph.to_string())),
        Credentials(lifted),
    ))
}
