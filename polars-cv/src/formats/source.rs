//! Source formats: how a node's input column is decoded.

use std::collections::HashMap;
use std::num::NonZeroU32;

use polars::prelude::{DataType, Series};
use polars_cv_macros::Ops;
use view_buffer::DType;

use crate::catalog::Literal;
use crate::fetch::FetchErrorPolicy;
use crate::formats::Format as _;

/// Define the input source format.
///
/// The default ``"auto"`` infers the decode path from the column's Polars
/// dtype at runtime. Pass an explicit format to override the inference (or
/// when the column dtype cannot be routed, such as a plain numeric column).
///
/// Image sources (``"image_bytes"`` and ``"file_path"``) auto-detect the
/// encoding and preserve its dtype: PNG/JPEG decode to u8, 16-bit PNG to u16,
/// and TIFF may produce u8, u16, f32 or f64. Decoded images are always 3D
/// ``[H, W, C]``. Until then the dtype is ``"auto"``: a ``list``/``array``
/// sink needs it known at planning time, from ``dtype=`` here, a ``cast()``,
/// or an operation that fixes it.
///
/// A ``"contour"`` source decodes to the contour domain; rasterize it with
/// :meth:`rasterize`.
///
/// A ``"tensor"`` source reads what ``sink("tensor")`` writes, so its output
/// can feed another pipeline (after a Parquet round trip too); the same
/// struct without its extension tag reads the same. Each row carries its own dtype and shape, so the
/// dtype is ``"auto"`` unless declared and the rank is unknown at planning.
///
/// Each keyword applies to some formats and not others, and defaults to
/// ``None`` (the format's own default). One that does not apply to the chosen
/// format is **rejected**, naming the formats it applies to.
///
/// ``decode_max_size`` asserts the pipeline needs at most this many pixels on
/// the decoded long side, so a JPEG at least twice that size decodes with
/// IDCT scaling (1/8, 1/4 or 1/2), skipping work. The long side never drops
/// below ``min(decode_max_size, original)``, so a downstream resize to that
/// size never upscales. A JPEG with no reduction to make (smaller than twice
/// ``decode_max_size``) and every other encoding decode at full size, exactly
/// as without the option. A scaled decode followed by a resize is not
/// bit-identical to a full decode and the same resize, hence the explicit
/// opt-in.
///
/// ``decode_from_plan="approximate"`` lets a decode skip what the node's own
/// leading steps throw away. Before a
/// literal ``resize`` (first, or after a leading ``grayscale``) it decodes
/// with IDCT scaling at the smallest scale still covering the target on both
/// sides; before a leading ``grayscale`` (resize or not), it decodes only a
/// colour JPEG's luma, with an undeclared or u8 ``dtype`` (usually within a
/// level of the grayscale of the full decode; saturated colours, which the
/// full decode clips to RGB, can differ by ten or more). Before a leading
/// ``crop``, ``crop_clip`` or ``crop_pad``, a PNG decodes only down to its last
/// row: exact pixels, but damage or truncation below is never read. Other
/// encodings, and an image with nothing to skip, decode exactly as with
/// ``"off"`` (the default). It is refused beside ``decode_max_size``, which answers the same
/// question. A JPEG needs no option before a crop: where a decode can leave out
/// what the crop does (on Apple silicon, and on x86-64 with AVX2), it gives the same
/// pixels and fails the same rows.
///
/// ``orientation`` says which way up a decoded image is. A camera stores the
/// sensor's pixels and tags how to turn them for display (EXIF
/// ``Orientation``; TIFF's own tag). ``"stored"``, the default, ignores the
/// tag, as ``PIL.Image.open`` does; ``"exif"`` applies it, as
/// ``PIL.ImageOps.exif_transpose`` and ``cv2.imdecode`` do, so a tagged
/// portrait photo decodes as ``[H, W, C]`` with ``H > W``. The turn is flips
/// and a transpose: views, not a copy. A file with no tag, or one that does
/// not parse, decodes the same either way.
///
/// ``channels`` fixes the channel layout an image decodes to, so one pipeline
/// can read a column that mixes grayscale and colour files. ``"stored"``, the
/// default, keeps the file's own channels (gray ``[H, W, 1]``, RGBA
/// ``[H, W, 4]``, ...). ``"rgb"`` decodes every image to ``[H, W, 3]`` in its
/// own dtype, as ``PIL.Image.convert("RGB")``, torchvision's
/// ``ImageReadMode.RGB`` and ``cv2.IMREAD_COLOR`` (in RGB order) do: a gray
/// channel is repeated in all three and an alpha channel is dropped, not
/// composited. An ``"auto"`` source with ``"rgb"`` refuses a column that does
/// not route to an image decode.
///
/// ``allowed_roots`` names which locations a path column may read from, and a
/// path column reads nothing without it: reading is default-deny, and the
/// query fails naming this option (under every ``on_error``). An entry that
/// parses as a remote URI (``"s3://bucket/public/"``) is matched as a URI
/// prefix, anything else (``"/srv/images"``) as a local directory. Local
/// paths are canonicalized first, so ``..`` and symlinks cannot escape, and
/// matching is component-wise (``"/srv/images"`` does not admit
/// ``"/srv/images-private"``). A path matching no entry is refused, and the
/// refusal is subject to ``on_error``. ``["*"]`` alone opts in to reading any
/// path, local or remote; ``[]``, and ``"*"`` beside other entries, are
/// refused.
///
/// Example:
///     ```python
///     >>> # Decode PNG/JPEG bytes from a column
///     >>> pipe = Pipeline().source("image_bytes").resize(height=224, width=224)
///     >>>
///     >>> # Read from file paths or URLs, sandboxed
///     >>> pipe = Pipeline().source("file_path", allowed_roots=["/srv/images"])
///     >>>
///     >>> # Assert dtype for a list sink (cast if needed at runtime)
///     >>> pipe = Pipeline().source("image_bytes", dtype="f32")
///     >>>
///     >>> # Gracefully handle corrupt images as null
///     >>> pipe = Pipeline().source("image_bytes", on_error="null")
///     >>>
///     >>> # Rasterize a contour column to a mask
///     >>> pipe = Pipeline().source("contour").rasterize(width=64, height=64)
///     ```
/// Which way up an image source decodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Orientation {
    /// The pixels as the file stores them, whatever its orientation tag.
    #[default]
    Stored,
    /// Turned for display by the file's orientation tag.
    Exif,
}

view_buffer::naming::named_variants!(Orientation: "Which way up an image source decodes.\n\n- STORED: the pixels as the file stores them, ignoring its orientation tag (the default; what ``PIL.Image.open`` gives).\n- EXIF: turned for display by the file's EXIF (or TIFF) orientation tag, as ``PIL.ImageOps.exif_transpose`` does." {
    "stored" => Stored,
    "exif" => Exif,
});

/// The channel layout an image source decodes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChannelLayout {
    /// The channels the file stores.
    #[default]
    Stored,
    /// Three RGB channels: gray repeated, alpha dropped.
    Rgb,
}

view_buffer::naming::named_variants!(ChannelLayout: "The channel layout an image source decodes to.\n\n- STORED: the channels the file stores (gray ``[H, W, 1]``, RGBA ``[H, W, 4]``, ...; the default).\n- RGB: ``[H, W, 3]``, as ``PIL.Image.convert(\"RGB\")`` gives it: a gray channel repeated in all three, an alpha channel dropped." {
    "stored" => Stored,
    "rgb" => Rgb,
});

/// Whether an image decode may be shaped by the node's leading steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DecodeFromPlan {
    /// The full decode, whatever follows it.
    #[default]
    Off,
    /// A decode may skip what the leading steps discard.
    Approximate,
}

view_buffer::naming::named_variants!(DecodeFromPlan: "Whether an image source's decode may be shaped by the steps that follow it.\n\n- OFF: the full decode, exactly (the default).\n- APPROXIMATE: a JPEG decodes at a reduced IDCT scale before a leading ``resize``, or as luma only before a leading ``grayscale`` (close to, not identical with, the full decode); a PNG decodes only down to the last row a leading ``crop``, ``crop_clip`` or ``crop_pad`` reads, or the lowest of them when several branches share the decode (exact, but damage below it is never read). Which step leads a decode can depend on the logical passes (a no-op removed, a window moved), so with this setting a JPEG's pixels may differ between ``OptFlags`` settings." {
    "off" => Off,
    "approximate" => Approximate,
});

#[derive(Debug, Clone, PartialEq, Ops)]
pub enum Source {
    /// A Polars fixed-size `Array` column, one nesting level per axis.
    #[op(name = "array", sample = {"require_contiguous": true})]
    Array {
        /// Element dtype; inferred from the column when absent.
        dtype: Option<Literal<DType>>,
        /// Require rectangular data (zero-copy); jagged rows are then an error.
        #[param(default = false)]
        require_contiguous: Literal<bool>,
        /// "raise" or "null": what a row that cannot be decoded does.
        #[param(default = "raise")]
        on_error: Literal<FetchErrorPolicy>,
    },
    /// Infer the decode path from the column's Polars dtype: String → file_path,
    /// List/Array → list/array, Binary → blob if VIEW-tagged else image_bytes,
    /// the `tensor` sink's struct → tensor.
    #[op(name = "auto", sample = {"allowed_roots": ["/srv"], "decode_max_size": 64})]
    Auto {
        /// Asserted element dtype (a decoded image is cast to it).
        dtype: Option<Literal<DType>>,
        /// Require rectangular data when the column is a List/Array.
        #[param(default = false)]
        require_contiguous: Literal<bool>,
        /// Cloud-storage credentials: a ``CloudOptions`` or a dict.
        cloud_options: Option<HashMap<String, String>>,
        /// Locations a path column may read from; required to read one
        /// (``["*"]`` for any; see above).
        allowed_roots: Option<Vec<String>>,
        /// Decode only enough pixels for this long side (JPEG IDCT scaling;
        /// see above).
        decode_max_size: Option<Literal<NonZeroU32>>,
        /// "off" (default) decodes in full; "approximate" lets a JPEG decode
        /// skip what the leading ``resize``/``grayscale`` discards (see
        /// above).
        #[param(default = "off")]
        decode_from_plan: Literal<DecodeFromPlan>,
        /// "stored" (default) decodes the pixels as the file stores them;
        /// "exif" turns them for display by the file's orientation tag (see
        /// above).
        #[param(default = "stored")]
        orientation: Literal<Orientation>,
        /// "stored" (default) keeps the file's channels; "rgb" decodes every
        /// image to ``[H, W, 3]``: gray repeated in all three, alpha dropped.
        #[param(default = "stored")]
        channels: Literal<ChannelLayout>,
        /// "raise" or "null": what a row that cannot be decoded does.
        #[param(default = "raise")]
        on_error: Literal<FetchErrorPolicy>,
    },
    /// The self-describing VIEW protocol.
    #[op(name = "blob", sample = {})]
    Blob {
        /// Declared element dtype. A blob carries its own, so a declaration is
        /// checked at decode: a blob of another dtype is a row error.
        dtype: Option<Literal<DType>>,
        /// "raise" or "null": what a row that cannot be decoded does.
        #[param(default = "raise")]
        on_error: Literal<FetchErrorPolicy>,
    },
    /// A contour column (one contour or a set per row), decoded as the contour
    /// set `extract_contours` produces. A mask is the `rasterize` op's.
    #[op(name = "contour", sample = {"on_error": "null"})]
    Contour {
        /// "raise" or "null": what a row that cannot be decoded does.
        #[param(default = "raise")]
        on_error: Literal<FetchErrorPolicy>,
    },
    /// A path (local, s3://, gs://, az://, http://) whose contents decode like
    /// image bytes.
    #[op(name = "file_path",
         sample = {"cloud_options": {"aws_region": "eu-west-1"}, "dtype": "u16"})]
    FilePath {
        /// Asserted element dtype: a decoded image with another dtype is cast.
        dtype: Option<Literal<DType>>,
        /// Cloud-storage credentials: a ``CloudOptions`` or a dict.
        cloud_options: Option<HashMap<String, String>>,
        /// Locations a path column may read from; required to read one
        /// (``["*"]`` for any; see above).
        allowed_roots: Option<Vec<String>>,
        /// Decode only enough pixels for this long side (JPEG IDCT scaling;
        /// see above).
        decode_max_size: Option<Literal<NonZeroU32>>,
        /// "off" (default) decodes in full; "approximate" lets a JPEG decode
        /// skip what the leading ``resize``/``grayscale`` discards (see
        /// above).
        #[param(default = "off")]
        decode_from_plan: Literal<DecodeFromPlan>,
        /// "stored" (default) decodes the pixels as the file stores them;
        /// "exif" turns them for display by the file's orientation tag (see
        /// above).
        #[param(default = "stored")]
        orientation: Literal<Orientation>,
        /// "stored" (default) keeps the file's channels; "rgb" decodes every
        /// image to ``[H, W, 3]``: gray repeated in all three, alpha dropped.
        #[param(default = "stored")]
        channels: Literal<ChannelLayout>,
        /// "raise" or "null": what a row that cannot be read or decoded does.
        #[param(default = "raise")]
        on_error: Literal<FetchErrorPolicy>,
    },
    /// Encoded image bytes (PNG/JPEG/TIFF/...), always decoded to `[H, W, C]`.
    #[op(name = "image_bytes", sample = {"decode_max_size": 64, "channels": "rgb"})]
    ImageBytes {
        /// Asserted element dtype: a decoded image with another dtype is cast.
        dtype: Option<Literal<DType>>,
        /// Decode only enough pixels for this long side (JPEG IDCT scaling;
        /// see above).
        decode_max_size: Option<Literal<NonZeroU32>>,
        /// "off" (default) decodes in full; "approximate" lets a JPEG decode
        /// skip what the leading ``resize``/``grayscale`` discards (see
        /// above).
        #[param(default = "off")]
        decode_from_plan: Literal<DecodeFromPlan>,
        /// "stored" (default) decodes the pixels as the file stores them;
        /// "exif" turns them for display by the file's orientation tag (see
        /// above).
        #[param(default = "stored")]
        orientation: Literal<Orientation>,
        /// "stored" (default) keeps the file's channels; "rgb" decodes every
        /// image to ``[H, W, 3]``: gray repeated in all three, alpha dropped.
        #[param(default = "stored")]
        channels: Literal<ChannelLayout>,
        /// "raise" or "null": what a row that cannot be decoded does.
        #[param(default = "raise")]
        on_error: Literal<FetchErrorPolicy>,
    },
    /// A Polars nested `List` column, one nesting level per axis; its sizes
    /// may differ from row to row.
    #[op(name = "list", sample = {"dtype": "f32"})]
    List {
        /// Element dtype; inferred from the column when absent.
        dtype: Option<Literal<DType>>,
        /// Require rectangular data (zero-copy); jagged rows are then an error.
        #[param(default = false)]
        require_contiguous: Literal<bool>,
        /// "raise" or "null": what a row that cannot be decoded does.
        #[param(default = "raise")]
        on_error: Literal<FetchErrorPolicy>,
    },
    /// Raw bytes, decoded as a flat 1-D buffer of `dtype`.
    #[op(name = "raw", sample = {"dtype": "u8"})]
    Raw {
        /// The element dtype: raw bytes carry no type metadata, so it is required.
        dtype: Literal<DType>,
        /// "raise" or "null": what a row that cannot be decoded does.
        #[param(default = "raise")]
        on_error: Literal<FetchErrorPolicy>,
    },
    /// The struct the `tensor` sink writes, read where it lies at its own
    /// shape, strides and offset. A `float16` row reads
    /// as f32.
    #[op(name = "tensor", sample = {})]
    Tensor {
        /// Declared element dtype. A row carries its own, so a declaration is
        /// checked at decode: a row of another dtype is a row error.
        dtype: Option<Literal<DType>>,
        /// "raise" or "null": what a row that cannot be decoded does.
        #[param(default = "raise")]
        on_error: Literal<FetchErrorPolicy>,
    },
}

impl Source {
    /// The format `source()` reads when none is named.
    pub const DEFAULT_FORMAT: &'static str = "auto";
}

impl super::Format for Source {
    const KIND: &'static str = "source";
    /// Each field is checked by its type; the one cross-field rule is that
    /// `decode_from_plan="approximate"` and `decode_max_size` both decide how
    /// much of a JPEG to decode, so a source takes one or the other.
    fn check(&self) -> Result<(), String> {
        if self.decode_from_plan() == DecodeFromPlan::Approximate
            && self.decode_max_size().is_some()
        {
            return Err(format!(
                "source '{}': decode_from_plan=\"approximate\" and decode_max_size both decide \
                 how much of a JPEG to decode; set one or the other",
                self.name()
            ));
        }
        Ok(())
    }
    fn formats() -> &'static [view_buffer::mode::OpDesc] {
        static CATALOG: std::sync::LazyLock<Vec<view_buffer::mode::OpDesc>> =
            std::sync::LazyLock::new(Source::catalog);
        &CATALOG
    }
}

super::tagged_serde!(Source);

impl Source {
    /// The concrete source an `auto` source reads `column` as: the format the
    /// column's Polars dtype routes to, carrying the auto settings that format
    /// reads. `None` for a source that is already concrete.
    ///
    /// The dtype is constant across rows, so the route is taken once per
    /// batch. `Binary` columns are sniffed for the VIEW protocol magic to tell
    /// self-describing blobs apart from encoded image bytes (the image decoder
    /// auto-detects PNG/JPEG/TIFF internally, so `image_bytes` covers all
    /// non-VIEW binary).
    ///
    /// A channel layout other than the stored one is refused over a column
    /// that routes to no image decode.
    pub fn route(&self, column: &Series) -> Option<Result<Source, String>> {
        Some(
            self.route_by_column(column)?
                .and_then(|routed| self.keeps_channels(routed)),
        )
    }

    /// `routed`, unless this source asks for a channel layout other than the
    /// stored one and `routed` decodes no image.
    fn keeps_channels(&self, routed: Source) -> Result<Source, String> {
        match (self.channel_layout(), routed.channel_layout()) {
            (Some(layout), None) if layout != ChannelLayout::Stored => Err(format!(
                "channels=\"{}\" applies to an image decode, but the auto source \
                 reads this column as '{}'; drop channels= or pass encoded images or paths",
                layout.spelling(),
                routed.name()
            )),
            _ => Ok(routed),
        }
    }

    /// [`route`](Self::route) without the channel-layout check.
    fn route_by_column(&self, column: &Series) -> Option<Result<Source, String>> {
        let Source::Auto {
            dtype,
            require_contiguous,
            cloud_options,
            allowed_roots,
            decode_max_size,
            decode_from_plan,
            orientation,
            channels,
            on_error,
        } = self
        else {
            return None;
        };
        let (
            dtype,
            require_contiguous,
            decode_max_size,
            decode_from_plan,
            orientation,
            channels,
            on_error,
        ) = (
            *dtype,
            *require_contiguous,
            *decode_max_size,
            *decode_from_plan,
            *orientation,
            *channels,
            *on_error,
        );
        let routed = match column.dtype() {
            DataType::String => Ok(Source::FilePath {
                dtype,
                cloud_options: cloud_options.clone(),
                allowed_roots: allowed_roots.clone(),
                decode_max_size,
                decode_from_plan,
                orientation,
                channels,
                on_error,
            }),
            DataType::List(_) => Ok(Source::List {
                dtype,
                require_contiguous,
                on_error,
            }),
            DataType::Array(_, _) => Ok(Source::Array {
                dtype,
                require_contiguous,
                on_error,
            }),
            // The first present row decides: blobs carry the magic, images
            // don't. An all-null column reads as image bytes (null rows).
            DataType::Binary => {
                let blob = column.binary().ok().and_then(|ca| {
                    (0..ca.len())
                        .find_map(|i| ca.get(i))
                        .map(|bytes| bytes.starts_with(&view_buffer::protocol::MAGIC_BYTES))
                });
                Ok(if blob == Some(true) {
                    Source::Blob { dtype, on_error }
                } else {
                    Source::ImageBytes {
                        dtype,
                        decode_max_size,
                        decode_from_plan,
                        orientation,
                        channels,
                        on_error,
                    }
                })
            }
            // The tensor sinks' struct, whole: its fields' names and dtypes
            // as the one schema states them, not five names.
            tensor if *tensor == crate::output::numpy_output_dtype() => {
                Ok(Source::Tensor { dtype, on_error })
            }
            other => Err(format!(
                "auto source cannot infer a decode path for column dtype {other:?}; \
                 specify an explicit source format (e.g. source(\"image_bytes\"), \
                 source(\"list\"), source(\"blob\"))."
            )),
        };
        Some(routed)
    }

    /// Refuse a column no row of which this source could read, from its type
    /// alone, as the query is planned. It is the column's error and not a
    /// row's, so it raises under every `on_error`: a wrong column is never a
    /// column of nulls. (A column of nulls, of no type, is.)
    ///
    /// An `auto` source is checked as the format it routes to. What only the
    /// bytes reveal, such as a channel layout asked of a binary column that
    /// holds VIEW blobs, [`route`](Self::route) refuses per batch.
    pub fn check_column(&self, column: &DataType) -> Result<(), String> {
        let (expected, ok) = match self {
            _ if *column == DataType::Null => return Ok(()),
            Source::Auto { .. } => {
                let empty = Series::new_empty(polars::prelude::PlSmallStr::EMPTY, column);
                return match self.route_by_column(&empty) {
                    Some(routed) => self.keeps_channels(routed?)?.check_column(column),
                    None => Ok(()),
                };
            }
            Source::List { .. } | Source::Array { .. } => {
                return crate::graph::decode::check_grid_type(column, self.dtype())
            }
            Source::Contour { .. } => {
                return crate::namespaces::columns::check_column_type(
                    view_buffer::mode::ColumnKind::Contours,
                    column,
                )
            }
            Source::Blob { .. } | Source::ImageBytes { .. } | Source::Raw { .. } => {
                ("a Binary", *column == DataType::Binary)
            }
            Source::FilePath { .. } => ("a String", *column == DataType::String),
            Source::Tensor { .. } => (
                "a tensor (the struct sink(\"tensor\") writes)",
                *column == crate::output::numpy_output_dtype(),
            ),
        };
        if ok {
            return Ok(());
        }
        Err(format!(
            "source(\"{}\") reads {expected} column, got {column}",
            self.name()
        ))
    }

    /// Whether the element dtype and rank are resolved from the input column's
    /// Polars type when the query is planned with its input (a `list`/`array`
    /// column, or `auto` routing to one), rather than at build time.
    pub fn resolves_from_column(&self) -> bool {
        match self {
            Source::List { .. } | Source::Array { .. } | Source::Auto { .. } => true,
            Source::Blob { .. }
            | Source::Contour { .. }
            | Source::FilePath { .. }
            | Source::ImageBytes { .. }
            | Source::Raw { .. }
            | Source::Tensor { .. } => false,
        }
    }

    /// Whether the input column's type may fix the sizes too: a fixed-size
    /// `Array` column states every one (`auto` may route to one); a `List`
    /// column's vary per row.
    pub fn column_may_fix_sizes(&self) -> bool {
        match self {
            Source::Array { .. } | Source::Auto { .. } => true,
            Source::List { .. }
            | Source::Blob { .. }
            | Source::Contour { .. }
            | Source::FilePath { .. }
            | Source::ImageBytes { .. }
            | Source::Raw { .. }
            | Source::Tensor { .. } => false,
        }
    }

    /// Whether a row that cannot be decoded is nulled rather than failing the
    /// query.
    pub fn nulls_on_error(&self) -> bool {
        match self {
            Source::Array { on_error, .. }
            | Source::Auto { on_error, .. }
            | Source::Blob { on_error, .. }
            | Source::Contour { on_error }
            | Source::FilePath { on_error, .. }
            | Source::ImageBytes { on_error, .. }
            | Source::List { on_error, .. }
            | Source::Raw { on_error, .. }
            | Source::Tensor { on_error, .. } => on_error.get().nulls_the_row(),
        }
    }

    /// The declared element dtype, if any.
    pub fn dtype(&self) -> Option<DType> {
        match self {
            Source::Array { dtype, .. }
            | Source::Auto { dtype, .. }
            | Source::Blob { dtype, .. }
            | Source::FilePath { dtype, .. }
            | Source::ImageBytes { dtype, .. }
            | Source::List { dtype, .. }
            | Source::Tensor { dtype, .. } => dtype.map(|d| d.get()),
            Source::Raw { dtype, .. } => Some(dtype.get()),
            Source::Contour { .. } => None,
        }
    }

    /// Whether a nested-column decode must be zero-copy.
    pub fn require_contiguous(&self) -> bool {
        match self {
            Source::Array {
                require_contiguous, ..
            }
            | Source::Auto {
                require_contiguous, ..
            }
            | Source::List {
                require_contiguous, ..
            } => require_contiguous.get(),
            Source::Blob { .. }
            | Source::Contour { .. }
            | Source::FilePath { .. }
            | Source::ImageBytes { .. }
            | Source::Raw { .. }
            | Source::Tensor { .. } => false,
        }
    }

    /// The decode-scale assertion for an image decode.
    pub fn decode_max_size(&self) -> Option<u32> {
        match self {
            Source::Auto {
                decode_max_size, ..
            }
            | Source::FilePath {
                decode_max_size, ..
            }
            | Source::ImageBytes {
                decode_max_size, ..
            } => decode_max_size.map(|s| s.get().get()),
            Source::Array { .. }
            | Source::Blob { .. }
            | Source::Contour { .. }
            | Source::List { .. }
            | Source::Raw { .. }
            | Source::Tensor { .. } => None,
        }
    }

    /// Whether an image decode may be shaped by the node's leading steps.
    pub fn decode_from_plan(&self) -> DecodeFromPlan {
        match self {
            Source::Auto {
                decode_from_plan, ..
            }
            | Source::FilePath {
                decode_from_plan, ..
            }
            | Source::ImageBytes {
                decode_from_plan, ..
            } => decode_from_plan.get(),
            Source::Array { .. }
            | Source::Blob { .. }
            | Source::Contour { .. }
            | Source::List { .. }
            | Source::Raw { .. }
            | Source::Tensor { .. } => DecodeFromPlan::Off,
        }
    }

    /// Whether an image decode applies the file's orientation tag.
    pub fn applies_orientation(&self) -> bool {
        match self {
            Source::Auto { orientation, .. }
            | Source::FilePath { orientation, .. }
            | Source::ImageBytes { orientation, .. } => orientation.get() == Orientation::Exif,
            Source::Array { .. }
            | Source::Blob { .. }
            | Source::Contour { .. }
            | Source::List { .. }
            | Source::Raw { .. }
            | Source::Tensor { .. } => false,
        }
    }

    /// The channel layout an image decode produces; `None` for a source that
    /// decodes no image.
    pub fn channel_layout(&self) -> Option<ChannelLayout> {
        match self {
            Source::Auto { channels, .. }
            | Source::FilePath { channels, .. }
            | Source::ImageBytes { channels, .. } => Some(channels.get()),
            Source::Array { .. }
            | Source::Blob { .. }
            | Source::Contour { .. }
            | Source::List { .. }
            | Source::Raw { .. }
            | Source::Tensor { .. } => None,
        }
    }

    /// Cloud credentials and the path sandbox, for a source that reads paths.
    pub fn path_settings(&self) -> (Option<&HashMap<String, String>>, Option<&[String]>) {
        match self {
            Source::Auto {
                cloud_options,
                allowed_roots,
                ..
            }
            | Source::FilePath {
                cloud_options,
                allowed_roots,
                ..
            } => (cloud_options.as_ref(), allowed_roots.as_deref()),
            Source::Array { .. }
            | Source::Blob { .. }
            | Source::Contour { .. }
            | Source::ImageBytes { .. }
            | Source::List { .. }
            | Source::Raw { .. }
            | Source::Tensor { .. } => (None, None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(v: serde_json::Value) -> Result<Source, String> {
        serde_json::from_value(v).map_err(|e| e.to_string())
    }

    #[test]
    fn samples_round_trip_through_the_wire() {
        for source in Source::samples() {
            let wire = serde_json::to_value(&source).unwrap();
            assert_eq!(wire["format"], source.name());
            assert_eq!(parse(wire).unwrap(), source);
        }
    }

    /// An auto source reads a column as the format its dtype routes to,
    /// keeping the auto settings that format reads.
    #[test]
    fn auto_routes_by_column_dtype_keeping_its_settings() {
        use polars::prelude::*;
        let auto = parse(serde_json::json!({"format": "auto", "on_error": "null",
                                            "decode_max_size": 64, "dtype": "u8"}))
        .unwrap();
        let route = |s: Series| auto.route(&s).unwrap();
        let image = route(Series::new("b".into(), [Some(&b"\x89PNG"[..])])).unwrap();
        assert_eq!(image.name(), "image_bytes");
        assert_eq!(image.decode_max_size(), Some(64));
        assert!(image.nulls_on_error());
        assert_eq!(image.dtype(), Some(DType::U8));
        let approx =
            parse(serde_json::json!({"format": "auto", "decode_from_plan": "approximate"}))
                .unwrap();
        for column in [
            Series::new("b".into(), [Some(&b"\x89PNG"[..])]),
            Series::new("p".into(), ["/a.png"]),
        ] {
            let routed = approx.route(&column).unwrap().unwrap();
            assert_eq!(routed.decode_from_plan(), DecodeFromPlan::Approximate);
        }
        let blob = view_buffer::ViewBuffer::from_vec(vec![1u8, 2]).to_blob();
        assert_eq!(
            route(Series::new("b".into(), [&blob[..]])).unwrap().name(),
            "blob"
        );
        assert_eq!(
            route(Series::new("p".into(), ["/a.png"])).unwrap().name(),
            "file_path"
        );
        let err = route(Series::new("i".into(), [1i32])).unwrap_err();
        assert!(err.contains("cannot infer a decode path"), "{err}");
        let concrete = parse(serde_json::json!({"format": "raw", "dtype": "u8"})).unwrap();
        assert!(concrete.route(&Series::new("b".into(), [1i32])).is_none());
    }

    /// An auto source asking for a channel layout keeps it on an image
    /// route and refuses every other route: per batch, and from the column's
    /// dtype alone where the dtype decides it.
    #[test]
    fn a_channel_layout_routes_only_to_an_image_decode() {
        use polars::prelude::*;
        let auto = parse(serde_json::json!({"format": "auto", "channels": "rgb"})).unwrap();
        let route = |s: Series| auto.route(&s).unwrap();
        let image = route(Series::new("b".into(), [Some(&b"\x89PNG"[..])])).unwrap();
        assert_eq!(image.channel_layout(), Some(ChannelLayout::Rgb));
        let path = route(Series::new("p".into(), ["/a.png"])).unwrap();
        assert_eq!(path.channel_layout(), Some(ChannelLayout::Rgb));
        let blob = view_buffer::ViewBuffer::from_vec(vec![1u8, 2]).to_blob();
        let err = route(Series::new("b".into(), [&blob[..]])).unwrap_err();
        assert!(
            err.contains("channels=\"rgb\" applies to an image decode")
                && err.contains("as 'blob'"),
            "{err}"
        );
        let list = DataType::List(Box::new(DataType::UInt8));
        let err = auto.check_column(&list).unwrap_err();
        assert!(err.contains("as 'list'"), "{err}");
        assert!(auto.check_column(&DataType::Binary).is_ok());
        assert!(auto.check_column(&DataType::String).is_ok());
        assert!(auto.check_column(&DataType::Int32).is_err());
        assert!(auto.check_column(&DataType::Null).is_ok());
        // The stored layout routes anywhere, as before.
        let stored = parse(serde_json::json!({"format": "auto"})).unwrap();
        assert!(stored.check_column(&list).is_ok());
        assert_eq!(
            stored
                .route(&Series::new("b".into(), [&blob[..]]))
                .unwrap()
                .unwrap()
                .name(),
            "blob"
        );
    }

    /// A decode scale of zero pixels is no size: refused by the field's
    /// type, where Python used to check it beside the definition.
    #[test]
    fn decode_max_size_is_positive() {
        let err =
            parse(serde_json::json!({"format": "image_bytes", "decode_max_size": 0})).unwrap_err();
        assert!(
            err.contains("'decode_max_size'") && err.contains("positive"),
            "{err}"
        );
    }

    /// Both settings decide how much of a JPEG to decode: the wire refuses
    /// the pair, so no decoder has to pick one.
    #[test]
    fn decode_from_plan_is_refused_beside_decode_max_size() {
        for format in ["image_bytes", "file_path", "auto"] {
            let err = parse(serde_json::json!({"format": format, "decode_max_size": 64,
                                               "decode_from_plan": "approximate"}))
            .unwrap_err();
            assert!(
                err.contains("decode_from_plan=\"approximate\"") && err.contains("decode_max_size"),
                "{err}"
            );
            let off = parse(serde_json::json!({"format": format, "decode_max_size": 64,
                                               "decode_from_plan": "off"}))
            .unwrap();
            assert_eq!(off.decode_from_plan(), DecodeFromPlan::Off);
        }
    }

    #[test]
    fn absent_settings_take_their_defaults() {
        let source = parse(serde_json::json!({"format": "image_bytes"})).unwrap();
        assert!(!source.nulls_on_error());
        assert_eq!(source.dtype(), None);
        assert_eq!(source.decode_max_size(), None);
        assert_eq!(source.decode_from_plan(), DecodeFromPlan::Off);
    }

    /// Every parameter used to be accepted by every format on the wire, and
    /// dropped by the formats that do not read it.
    #[test]
    fn a_field_the_format_does_not_read_is_rejected_naming_where_it_applies() {
        let err = parse(serde_json::json!({"format": "image_bytes", "allowed_roots": ["/srv"]}))
            .unwrap_err();
        assert!(
            err.contains("source 'image_bytes'")
                && err.contains("'allowed_roots' does not apply")
                && err.contains("it applies to: auto, file_path"),
            "{err}"
        );
        let err = parse(serde_json::json!({"format": "contour", "dtype": "u8"})).unwrap_err();
        assert!(
            err.contains("'dtype' does not apply to the 'contour'"),
            "{err}"
        );
        let err = parse(serde_json::json!({"format": "png"})).unwrap_err();
        assert!(err.contains("unknown source format 'png'"), "{err}");
    }

    /// `on_error` was a string checked by a separate parser, and a raw source
    /// without a dtype failed per row.
    #[test]
    fn values_are_typed() {
        let err = parse(serde_json::json!({"format": "blob", "on_error": "skip"})).unwrap_err();
        assert!(err.contains("'on_error'") && err.contains("raise"), "{err}");
        let err = parse(serde_json::json!({"format": "raw"})).unwrap_err();
        assert!(err.contains("dtype"), "{err}");
        let err = parse(serde_json::json!({"format": "list", "dtype": "f128"})).unwrap_err();
        assert!(err.contains("'dtype'"), "{err}");
    }
}
