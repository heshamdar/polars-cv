//! What a `(domain, sink format)` pair produces — decided once.
//!
//! The sink contract has four halves, and each used to key on the
//! `(expected_domain, sink.format)` string pair for itself:
//!
//! | half | what it decides |
//! |------|-----------------|
//! | [`dtype_for_output`](super::encode::dtype_for_output) | the Polars dtype the planner publishes |
//! | [`encode_node_output`](super::encode::encode_node_output) | the value each row encodes to |
//! | [`null_row_result_for_spec`](super::encode::null_row_result_for_spec) | the typed null a skipped row pushes |
//! | [`build_series_from_spec`](super::encode::build_series_from_spec) | the Series the rows assemble into |
//!
//! Four copies of one table, and only the first two ended in an error. The
//! other two ended in `_ => Binary`, so a pair added to the first two and
//! forgotten in the last two published (say) `List(Float64)` at plan time and
//! produced an all-null **Binary** column at execution — with
//! `validate_output_schema` unable to see it, because it returns early for any
//! non-buffer output. That is not hypothetical: the `("vector", "array")` pair
//! was once added to the schema half without the encode half, and the comment
//! on `encode_node_output` records that "the pairs that did work did so by
//! coincidence of the two dispatches agreeing, not by construction."
//!
//! [`SinkKind`] is that table, resolved from the pair exactly once. The four
//! halves match on the *enum*, so a new kind is a compile error in all four at
//! once and there is no string pair left for a `_` arm to swallow. Adding a
//! `(domain, format)` pair means adding a [`SinkKind::resolve`] arm, and the
//! compiler then names every site that has to answer for it.

use polars::prelude::*;

use view_buffer::ImageCodec;

use super::types::OutputSpec;
use crate::formats::sink::Sink;
use crate::formats::Format as _;
use view_buffer::ops::Domain;

/// The output shape a `(domain, format)` pair resolves to.
///
/// Deliberately finer-grained than the Polars dtype: `EncodedImage` and `Blob`
/// both produce `Binary`, but only the former carries a codec precondition the
/// planner has to check, and collapsing them would put that check back behind a
/// runtime `if`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SinkKind {
    /// `buffer` × `tensor` — the zero-copy struct, tagged `polars_cv.ndarray`
    /// (the finished column is relabelled: [`crate::ext_types::ExtType::tag`]).
    Tensor,
    /// `buffer` × `png`/`jpeg`/`webp`/`tiff` — re-encoded through an image codec.
    EncodedImage,
    /// `buffer` × `blob` — the self-describing VIEW protocol, no precondition.
    Blob,
    /// `buffer` × `list` — nested `List`, one level per rank.
    BufferList,
    /// `buffer` × `array` — fixed-shape `Array`.
    BufferArray,
    /// A scalar's own type — `Float64`.
    Scalar,
    /// A vector's own type — a `List`.
    VectorList,
    /// `vector` × `array` — fixed-shape `Array`, e.g. a perceptual hash.
    VectorArray,
    /// A contour set's own type — `List(Struct)` matching `CONTOUR_SCHEMA`.
    Contours,
    /// `buffer` × `long` — one struct per pixel (`List(Struct)`).
    Long,
    /// Histogram buckets' own type, their only form: a list of
    /// `{lower_edge, upper_edge, count, normalized}` structs.
    HistogramBuckets,
}

impl SinkKind {
    /// Resolve an output's kind: its own type when no sink was given, else
    /// the `(domain, sink)` pair, rejecting anything the table does not name.
    ///
    /// The one place a sink is interpreted. Its error is the *only* answer
    /// for an unknown pair, and it names the sinks the output does take
    /// ([`explicit_sinks`]) — there is no fallback kind, because a fallback
    /// is exactly what let a mismatched pair reach execution disguised as a
    /// Binary column.
    pub(crate) fn resolve(spec: &OutputSpec) -> PolarsResult<Self> {
        let domain = spec.expected_domain;
        let Some(sink) = &spec.sink else {
            return Self::own(domain, spec.histogram_buckets).ok_or_else(|| {
                polars_err!(ComputeError:
                    "an image (buffer) output has no type of its own: choose how \
                     to encode it, sink(...) with one of {}",
                    explicit_sinks(domain, false).join(", ")
                )
            });
        };
        match (domain, spec.histogram_buckets, sink) {
            (Domain::Buffer, false, Sink::Tensor { .. }) => Ok(Self::Tensor),
            (Domain::Buffer, false, Sink::Png | Sink::Jpeg { .. } | Sink::WebP | Sink::Tiff) => {
                Ok(Self::EncodedImage)
            }
            (Domain::Buffer, false, Sink::Blob) => Ok(Self::Blob),
            (Domain::Buffer, false, Sink::List) => Ok(Self::BufferList),
            (Domain::Buffer, false, Sink::Array { .. }) => Ok(Self::BufferArray),
            (Domain::Buffer, false, Sink::Long { .. }) => Ok(Self::Long),
            (Domain::Vector, false, Sink::Array { .. }) => Ok(Self::VectorArray),
            (domain, buckets, sink) => {
                let what = match buckets {
                    true => "histogram(output=\"buckets\")".to_string(),
                    false => format!("a {} output", domain.name()),
                };
                let takes = explicit_sinks(domain, buckets);
                let instead = match takes.is_empty() {
                    true => "it has one form, its own type: use sink() with no format".to_string(),
                    false => format!(
                        "use sink() for its own type, or one of {}",
                        takes.join(", ")
                    ),
                };
                polars_bail!(ComputeError:
                    "the '{}' sink cannot write {what}: {instead}",
                    sink.name()
                )
            }
        }
    }

    /// An output's own type: the kind `sink()` with no format gives. A
    /// buffer has none (an image is written as a tensor, a PNG, a list, ...:
    /// one is chosen).
    fn own(domain: Domain, histogram_buckets: bool) -> Option<Self> {
        match (domain, histogram_buckets) {
            (_, true) => Some(Self::HistogramBuckets),
            (Domain::Scalar, false) => Some(Self::Scalar),
            (Domain::Vector, false) => Some(Self::VectorList),
            (Domain::Contour, false) => Some(Self::Contours),
            (Domain::Buffer, false) => None,
        }
    }

    /// The image codec, for the kind that encodes through one.
    ///
    /// Lets the planner's codec precondition read the codec off the kind
    /// rather than re-testing the sink it was resolved from.
    pub(crate) fn image_codec(self, spec: &OutputSpec) -> Option<ImageCodec> {
        matches!(self, Self::EncodedImage)
            .then(|| spec.sink.as_ref().and_then(Sink::image_codec))
            .flatten()
    }
}

/// The sinks an output takes beyond its own type, by name: what a refusal
/// offers instead. Read off [`SinkKind::resolve`]'s arms (the test
/// `explicit_sinks_are_the_resolvable_ones` holds the two together).
pub(crate) fn explicit_sinks(domain: Domain, histogram_buckets: bool) -> &'static [&'static str] {
    match (domain, histogram_buckets) {
        (Domain::Buffer, false) => &[
            "tensor", "png", "jpeg", "webp", "tiff", "blob", "list", "array", "long",
        ],
        (Domain::Vector, false) => &["array"],
        (_, true) | (Domain::Scalar, false) | (Domain::Contour, false) => &[],
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    /// The "format" of an output asked for with `sink()`: none given.
    const OWN: &str = "(own type)";

    fn spec(domain: &str, format: &str) -> OutputSpec {
        // Each format with its defaults; `long` has a required field.
        let sink = (format != OWN).then(|| {
            let mut wire = serde_json::json!({"format": format});
            if format == "long" {
                wire["names"] = serde_json::json!(["v"]);
            }
            serde_json::from_value::<crate::formats::sink::Sink>(wire).unwrap()
        });
        OutputSpec {
            node: "n".to_string(),
            sink,
            expected_domain: view_buffer::naming::lookup(Domain::NAMED, domain).unwrap(),
            expected_dtype: view_buffer::PlannedDType::Known(view_buffer::DType::U8),
            expected_shape: None,
            expected_ndim: None,
            expected_channels: None,
            histogram_buckets: false,
        }
    }

    /// Every pair the table names, and the kind it must resolve to.
    ///
    /// Written out rather than derived: this is the correspondence itself, and
    /// a test that re-derived it from `resolve` would agree with any answer.
    const PAIRS: &[(&str, &str, SinkKind)] = &[
        ("buffer", "tensor", SinkKind::Tensor),
        ("buffer", "png", SinkKind::EncodedImage),
        ("buffer", "jpeg", SinkKind::EncodedImage),
        ("buffer", "webp", SinkKind::EncodedImage),
        ("buffer", "tiff", SinkKind::EncodedImage),
        ("buffer", "blob", SinkKind::Blob),
        ("buffer", "list", SinkKind::BufferList),
        ("buffer", "array", SinkKind::BufferArray),
        ("buffer", "long", SinkKind::Long),
        ("scalar", OWN, SinkKind::Scalar),
        ("vector", OWN, SinkKind::VectorList),
        ("vector", "array", SinkKind::VectorArray),
        ("contour", OWN, SinkKind::Contours),
    ];

    /// A spec each kind can actually build a column from (the array kinds
    /// need a shape, the list kinds a rank).
    fn buildable_spec(domain: &str, format: &str) -> OutputSpec {
        let mut s = spec(domain, format);
        if let Some(Sink::Array { shape }) = &mut s.sink {
            *shape = Some(vec![crate::catalog::Literal(1)]);
        }
        s.expected_ndim = Some(1);
        s
    }

    /// A row of the wrong kind is an error, never a null.
    ///
    /// `encode_node_output` and `SinkKind` are two halves of one contract; if
    /// they ever disagree, `build_series_from_spec` used to publish the row as
    /// null through a `_ => None` arm, which reads as data rather than a bug.
    #[test]
    fn a_row_of_another_kind_is_an_error_not_a_null() {
        use crate::graph::encode::{build_series_from_spec, null_row_result_for_spec};
        use crate::graph::types::RowResult;
        for &(domain, format, kind) in PAIRS {
            let spec = buildable_spec(domain, format);
            let foreign = if kind == SinkKind::Scalar {
                RowResult::Binary(Some(vec![1]))
            } else {
                RowResult::Scalar(Some(1.0))
            };
            let result = build_series_from_spec("o".into(), &spec, vec![vec![foreign]], None);
            assert!(
                result.is_err(),
                "({domain}, {format}) published a foreign row instead of failing"
            );
            // The kind's own null row is still a null, not an error.
            let null = null_row_result_for_spec(&spec).unwrap();
            let series = build_series_from_spec("o".into(), &spec, vec![vec![null]], None)
                .unwrap_or_else(|e| panic!("({domain}, {format}) null row failed: {e}"));
            assert_eq!(series.null_count(), 1, "({domain}, {format})");
        }
    }

    #[test]
    fn every_named_pair_resolves_to_its_kind() {
        for &(domain, format, expected) in PAIRS {
            let resolved = SinkKind::resolve(&spec(domain, format))
                .unwrap_or_else(|e| panic!("({domain}, {format}) failed to resolve: {e}"));
            assert_eq!(resolved, expected, "({domain}, {format})");
        }
    }

    /// The name of a kind.
    ///
    /// Exhaustive, so adding a `SinkKind` fails to compile here. On its own
    /// that only forces *this match* to grow, which is the gap
    /// `every_kind_is_produced_by_some_pair` closes: it reads these arms back
    /// out of the source, so acknowledging a kind and proving it reachable are
    /// the same act. A hand-written `[SinkKind; N]` array beside this match was
    /// the first spelling, and a new variant escaped it silently.
    fn kind_name(kind: SinkKind) -> &'static str {
        match kind {
            SinkKind::Tensor => "Tensor",
            SinkKind::EncodedImage => "EncodedImage",
            SinkKind::Blob => "Blob",
            SinkKind::BufferList => "BufferList",
            SinkKind::BufferArray => "BufferArray",
            SinkKind::Long => "Long",
            SinkKind::Scalar => "Scalar",
            SinkKind::VectorList => "VectorList",
            SinkKind::VectorArray => "VectorArray",
            SinkKind::Contours => "Contours",
            SinkKind::HistogramBuckets => "HistogramBuckets",
        }
    }

    /// The kinds `kind_name` acknowledges, parsed from this file.
    ///
    /// Rust cannot enumerate an enum's variants without a derive or a second
    /// list, and a second list is exactly what this replaces. The parse asserts
    /// it found a plausible match rather than silently matching nothing — the
    /// failure mode a source scan has to be protected from. Same shape as
    /// `acknowledged_variants` in `view-buffer/tests/it/apply_op_coverage.rs`.
    fn acknowledged_kinds() -> Vec<String> {
        let src = include_str!("sink_kind.rs");
        let body = src
            .split("fn kind_name(kind: SinkKind) -> &'static str {")
            .nth(1)
            .expect("kind_name's definition moved — this scan reads nothing");
        let body = body
            .split("\n    }")
            .next()
            .expect("kind_name's body has no closing brace");
        let names: Vec<String> = body
            .lines()
            .filter_map(|line| line.trim().strip_prefix("SinkKind::"))
            .filter_map(|rest| rest.split(' ').next())
            .map(str::to_string)
            .collect();
        assert!(
            names.len() >= 11,
            "parsed {} arms from kind_name; the scan is out of date",
            names.len()
        );
        names
    }

    /// Every kind is reachable from some pair.
    ///
    /// A kind no pair produces is dead vocabulary that still has to be answered
    /// for in four matches. Driven from the acknowledgment match rather than a
    /// sibling array, so a variant cannot be acknowledged without being shown
    /// constructible.
    #[test]
    fn every_kind_is_produced_by_some_pair() {
        let mut produced: BTreeSet<&str> = PAIRS.iter().map(|&(_, _, k)| kind_name(k)).collect();
        let mut buckets = spec("vector", OWN);
        buckets.histogram_buckets = true;
        produced.insert(kind_name(SinkKind::resolve(&buckets).unwrap()));

        let missing: Vec<String> = acknowledged_kinds()
            .into_iter()
            .filter(|name| !produced.contains(name.as_str()))
            .collect();
        assert!(
            missing.is_empty(),
            "these SinkKinds are named by no (domain, format) pair — dead \
             vocabulary that four matches still have to answer for: {missing:?}"
        );
    }

    #[test]
    fn buckets_have_one_form_their_own_type() {
        for (domain, format) in PAIRS.iter().map(|&(d, f, _)| (d, f)) {
            let mut s = spec(domain, format);
            s.histogram_buckets = true;
            let resolved = SinkKind::resolve(&s);
            if format == OWN {
                assert_eq!(resolved.unwrap(), SinkKind::HistogramBuckets, "{domain}");
            } else {
                let err = resolved
                    .expect_err(&format!("{domain} x {format}"))
                    .to_string();
                assert!(
                    err.contains("use sink() with no format"),
                    "{domain} x {format}: {err}"
                );
            }
        }
    }

    /// The sinks a refusal offers are exactly the ones that resolve: over
    /// every domain, with and without the bucket encoding, and every sink the
    /// catalogue declares.
    #[test]
    fn explicit_sinks_are_the_resolvable_ones() {
        let formats: Vec<&str> = <Sink as crate::formats::Format>::formats()
            .iter()
            .map(|d| d.name)
            .collect();
        assert!(
            formats.len() >= 9,
            "read only {formats:?} from the catalogue"
        );
        for domain in ["buffer", "scalar", "vector", "contour"] {
            for buckets in [false, true] {
                let offered = explicit_sinks(
                    view_buffer::naming::lookup(Domain::NAMED, domain).unwrap(),
                    buckets,
                );
                for &format in &formats {
                    let mut s = spec(domain, format);
                    s.histogram_buckets = buckets;
                    assert_eq!(
                        SinkKind::resolve(&s).is_ok(),
                        offered.contains(&format),
                        "{domain} (buckets: {buckets}) x {format}"
                    );
                }
            }
        }
    }

    #[test]
    fn an_unknown_pair_is_rejected_not_defaulted() {
        // The failure this whole module exists to prevent: a pair nothing
        // names used to arrive as a Binary column of nulls.
        let err = SinkKind::resolve(&spec("contour", "png")).unwrap_err();
        assert!(
            err.to_string()
                .contains("the 'png' sink cannot write a contour output"),
            "unexpected error: {err}"
        );
        let err = SinkKind::resolve(&spec("scalar", "list")).unwrap_err();
        assert!(
            err.to_string().contains("use sink() with no format"),
            "{err}"
        );
        // A vector's own type is already a list: `list` is not a second name
        // for it.
        let err = SinkKind::resolve(&spec("vector", "list")).unwrap_err();
        assert!(err.to_string().contains("or one of array"), "{err}");
    }

    #[test]
    fn a_buffer_has_no_own_type_and_says_what_to_choose() {
        let err = SinkKind::resolve(&spec("buffer", OWN))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("no type of its own"),
            "unexpected error: {err}"
        );
        assert!(err.contains("tensor, png, jpeg"), "unexpected error: {err}");
    }

    #[test]
    fn native_is_no_longer_a_sink() {
        let err = serde_json::from_value::<Sink>(serde_json::json!({"format": "native"}))
            .unwrap_err()
            .to_string();
        assert!(err.contains("unknown sink format 'native'"), "{err}");
    }

    /// `"binary"` was carried as a dead arm in two of the four halves.
    ///
    /// No Python path emits it, `SinkFormat` has no such member, and the schema
    /// half never had an arm for it — so a graph carrying it was already
    /// rejected before those arms could run. It must stay rejected: now by the
    /// typed sink itself, before any kind is resolved.
    #[test]
    fn the_dead_binary_format_stays_rejected() {
        let err = serde_json::from_value::<Sink>(serde_json::json!({"format": "binary"}))
            .unwrap_err()
            .to_string();
        assert!(err.contains("unknown sink format 'binary'"), "{err}");
    }
}
