//! `read_file_bytes`: read the bytes a path column names, without decoding.
//!
//! This is [`crate::fetch`] exposed directly — the same stage the `file_path`
//! source runs before it decodes, with the decode omitted. The bytes are
//! returned verbatim, so an encoded file survives the round trip unchanged and
//! can be written back byte-for-byte. That is the one thing a decode cannot
//! offer: re-encoding a decoded JPEG never reproduces the original file, and
//! neither `ViewBuffer` nor the image sinks carry EXIF/ICC metadata.
//!
//! It also gives the header-only metadata family (`crate::image_metadata`) a
//! way to reach remote files: those functions take a `Binary` column, which
//! until now could only be produced outside the plugin.

use std::collections::HashMap;

use polars::prelude::*;
use polars_arrow::array::{MutableBinaryViewArray, View};
use polars_buffer::Buffer;
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use crate::cloud::CloudOptions;
use crate::fetch;

/// Static kwargs for [`read_file_bytes`].
///
/// Closed for the same reason as [`GraphKwargs`]: this is a plugin-boundary
/// struct, so a kwarg Python emits and Rust does not declare is drift, not a
/// value to discard in silence.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReadBytesKwargs {
    /// Cloud credentials, keyed as `CloudOptions::from_map` expects. Same map
    /// the `file_path` source spec carries.
    #[serde(default)]
    pub cloud_options: Option<HashMap<String, String>>,
    /// `"raise"` (default) or `"null"`, matching `source(on_error=...)`.
    #[serde(default)]
    pub on_error: Option<String>,
    /// Locations this call may read from, matching
    /// `source(allowed_roots=...)`. Absent is an error and `["*"]` the opt-in to
    /// any path (`fetch::PathPolicy::resolve`).
    #[serde(default)]
    pub allowed_roots: Option<Vec<String>>,
}

fn path_column(dtype: &DataType) -> PolarsResult<()> {
    polars_ensure!(
        matches!(dtype, DataType::String | DataType::Null),
        ComputeError: "read_bytes() expects a String column of paths, got {}", dtype
    );
    Ok(())
}

fn bytes_output(fields: &[Field]) -> PolarsResult<Field> {
    path_column(fields[0].dtype())?;
    Ok(Field::new(fields[0].name().clone(), DataType::Binary))
}

/// Read each path's bytes into a `Binary` column, without decoding.
#[polars_expr(output_type_func=bytes_output)]
fn read_file_bytes(inputs: &[Series], kwargs: ReadBytesKwargs) -> PolarsResult<Series> {
    let input = &inputs[0];
    let name = input.name().clone();

    let null_on_error = fetch::parse_on_error(
        kwargs.on_error.as_deref().unwrap_or("raise"),
        "read_bytes()",
    )?;
    let options = kwargs
        .cloud_options
        .as_ref()
        .map(CloudOptions::from_map)
        .transpose()
        .map_err(|e| polars_err!(ComputeError: "read_bytes(): {e}"))?;
    // Before the data is looked at, so a missing sandbox is the call's error
    // whatever the column holds, and under every `on_error`.
    let policy = fetch::PathPolicy::resolve(kwargs.allowed_roots.as_deref())
        .map_err(|e| polars_err!(ComputeError: "read_bytes(): {e}"))?;

    // An all-null column has no paths to read; keep it null rather than
    // failing the dtype check on a column that carries no paths either way.
    if input.dtype() == &DataType::Null {
        return Ok(Series::full_null(name, input.len(), &DataType::Binary));
    }

    path_column(input.dtype())?;
    let ca = input.str()?;

    // The same fetch window as the `file_path` source: remote rows fetch
    // ahead as the column is read, local ones are read per row.
    let fetcher = fetch::Fetcher::new(ca, options.as_ref(), &policy);

    let mut values = MutableBinaryViewArray::with_capacity(ca.len());
    for row in 0..ca.len() {
        match fetcher.value(row) {
            Ok(bytes) => push(&mut values, bytes),
            Err(_) if null_on_error => push(&mut values, None),
            Err(e) => return Err(polars_err!(ComputeError: "{}", e)),
        }
    }
    Ok(BinaryChunked::with_chunk(name, values.freeze()).into_series())
}

/// The bytes from which on a file has a buffer of the column to itself, the one it was
/// read into: there may be no room for it twice. Smaller ones are copied into buffers
/// that they share. A plugin that is handed a part of the column, 32 rows say, gets all of
/// its buffers one by one, so one for each file would make it wait for all files.
const OWN_BUFFER: usize = 1 << 20;

fn push(values: &mut MutableBinaryViewArray<[u8]>, file: Option<Vec<u8>>) {
    match file {
        Some(bytes) if bytes.len() >= OWN_BUFFER => {
            let buffer = Buffer::from(bytes);
            let view = View::new_from_bytes(&buffer, 0, 0);
            values.push_view(view, &[buffer]);
        }
        file => values.push(file),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Large files keep the memory that they were read into, and small ones share theirs.
    #[test]
    fn small_files_share_buffers_and_large_ones_are_not_copied() {
        let files = || {
            let small = |k: usize| Some(vec![k as u8; 13 + k % 3000]);
            let others = [None, Some(vec![]), Some(vec![1; 12])];
            let large = [Some(vec![7; OWN_BUFFER - 1]), Some(vec![8; OWN_BUFFER])];
            let first = (0..5000).map(small).chain(others);
            first.chain(large).chain((0..5000).map(small))
        };
        let mut values = MutableBinaryViewArray::with_capacity(0);
        let mut places = Vec::new();
        for file in files() {
            places.push(file.as_ref().map(|bytes| bytes.as_ptr()));
            push(&mut values, file);
        }
        let values = values.freeze();
        assert_eq!(values.len(), places.len());
        for ((value, file), place) in values.iter().zip(files()).zip(places) {
            assert!(value == file.as_deref());
            if value.is_some_and(|bytes| bytes.len() >= OWN_BUFFER) {
                assert_eq!(value.map(|bytes| bytes.as_ptr()), place);
            }
        }
        // 15 MB of small ones, in buffers of 8 kB, 16 kB, ... up to 16 MiB.
        assert!(
            values.data_buffers().len() < 40,
            "{}",
            values.data_buffers().len()
        );
    }
}
