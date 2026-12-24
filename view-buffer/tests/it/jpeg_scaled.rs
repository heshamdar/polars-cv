//! The vendored zune-jpeg's output, full-size and scaled (reduced IDCT), held
//! to libjpeg-turbo's.
//!
//! Every JPEG decode is `Jpeg` (`src/interop/jpeg.rs`): at full size, and for
//! `decode_max_size` and `decode_from_plan="approximate"` at 1/2, 1/4 or 1/8
//! scale and of the luma alone. The fixtures in `jpeg_scaled/` (regenerate
//! with its `generate.py`) span the subsamplings (4:4:4, 4:2:2, 4:2:0, 4:1:1,
//! 4:4:0), baseline (in one scan or one per channel) and progressive, restart
//! intervals, optimized Huffman tables, component ids that spell RGB,
//! grayscale and sizes that are not multiples of 8 or 16; each comes with
//! libjpeg-turbo's own decode at every scale, in colour and as luma. The
//! pixels must be those, so nothing the vendored patch does (two AC symbols a
//! lookup, in the 137x121 files; progressive scans left unread) may show.

use std::path::{Path, PathBuf};

use view_buffer::{Alone, ImageAdapter, Jpeg, JpegScale, ViewBuffer};
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

/// Every fixture with a reference at each scale, by file stem.
const CASES: &[&str] = &[
    "b444_61x37",
    "b422_61x37",
    "b420_61x37",
    "b420_130x97",
    "b420_17x9",
    "b420_rst_100x75",
    "b420_q100_100x75",
    "b420_137x121",
    "b420_q100_137x121",
    "b420_scans_61x37",
    "b444_ids_61x37",
    "b411_70x45",
    "b440_70x45",
    "p444_61x37",
    "p422_53x41",
    "p420_100x75",
    "p420_rst_77x50",
    "p422_rstrow_200x150",
    "bgray_45x29",
    "pgray_45x29",
];

/// Larger progressive files, with references at 1/8 only: 4:2:0 with and
/// without restart intervals, grayscale, and 4:4:4 with one DC scan per
/// component instead of interleaved ones.
const EIGHTH_CASES: &[&str] = &[
    "p420_512x384",
    "p420_rst_512x384",
    "pgray_256x192",
    "p444_dcsplit_100x75",
];

const EIGHTH: Scale = (8, Some(JpegScale::Eighth));

/// `(denominator, scale)`: the output is `1/denominator` of each dimension.
type Scale = (usize, Option<JpegScale>);
const SCALES: [Scale; 4] = [
    (1, None),
    (2, Some(JpegScale::Half)),
    (4, Some(JpegScale::Quarter)),
    EIGHTH,
];

/// Luma stored at half the chroma's size, in one MCU row.
const HALF_LUMA: &str = "bhalfluma_130x1";

fn read(name: &str) -> Vec<u8> {
    std::fs::read(fixture(&format!("{name}.jpg"))).unwrap()
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/it/jpeg_scaled")
        .join(name)
}

fn is_gray(name: &str) -> bool {
    name[1..].starts_with("gray")
}

/// The committed libjpeg-turbo decode of `name` at `1/denom`.
fn reference(name: &str, denom: usize, luma: bool) -> ViewBuffer {
    let kind = if luma && !is_gray(name) { ".L" } else { "" };
    let png = std::fs::read(fixture(&format!("{name}{kind}.s{denom}.png"))).unwrap();
    ImageAdapter::decode(&png).unwrap()
}

/// How `got` differs from `want`, if it does.
fn difference(got: &ViewBuffer, want: &ViewBuffer) -> Option<String> {
    if got.shape() != want.shape() {
        return Some(format!("shape {:?}, want {:?}", got.shape(), want.shape()));
    }
    let (got, want) = (got.as_slice::<u8>(), want.as_slice::<u8>());
    let max = got.iter().zip(want).map(|(g, w)| g.abs_diff(*w)).max()?;
    (max > 0).then(|| format!("off by up to {max}"))
}

fn assert_libjpeg_turbo(
    names: &[&str],
    scales: &[Scale],
    decode: impl Fn(&[u8], Option<JpegScale>, bool) -> ViewBuffer,
) {
    let mut failures = Vec::new();
    for &name in names {
        let bytes = read(name);
        for &(denom, scale) in scales {
            for luma in [false, true] {
                let got = decode(&bytes, scale, luma);
                if let Some(how) = difference(&got, &reference(name, denom, luma)) {
                    failures.push(format!("{name} 1/{denom} luma {luma}: {how}"));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "decodes that are not libjpeg-turbo's:\n{}",
        failures.join("\n")
    );
}

/// Every decode `Jpeg` offers, over every fixture that has the reference.
#[test]
fn every_decode_is_libjpeg_turbos() {
    let decode = |bytes: &[u8], scale: Option<JpegScale>, luma: bool| {
        let jpeg = Jpeg::open(bytes).unwrap();
        let (width, height) = jpeg.size();
        let size = scale.map_or((width, height), |scale| jpeg.scaled_size(scale).unwrap());
        let buf = match (scale, luma) {
            (None, false) => jpeg.decode(&Alone).unwrap(),
            _ => jpeg.decode_reduced(scale, luma, &Alone).unwrap(),
        };
        assert_eq!((buf.shape()[1], buf.shape()[0]), size);
        buf
    };
    assert_libjpeg_turbo(CASES, &SCALES, decode);
    assert_libjpeg_turbo(EIGHTH_CASES, &[EIGHTH], decode);
}

/// The strict decode reads every scan of a progressive file, whatever the
/// output needs, and gives the same pixels.
#[test]
#[allow(
    clippy::disallowed_methods,
    reason = "the engine's decode is not strict"
)]
fn a_strict_decode_is_libjpeg_turbos() {
    let decode = |bytes: &[u8], scale: Option<JpegScale>, luma: bool| {
        let gray = Jpeg::open(bytes).unwrap().channels() == 1;
        let output = match luma || gray {
            true => ColorSpace::Luma,
            false => ColorSpace::RGB,
        };
        let options = DecoderOptions::default()
            .set_strict_mode(true)
            .jpeg_set_out_colorspace(output)
            .jpeg_set_scale(scale);
        let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
        let pixels = decoder.decode().unwrap();
        let (w, h) = decoder.output_dimensions().unwrap();
        ViewBuffer::from_vec_with_shape(pixels, vec![h, w, output.num_components()])
    };
    assert_libjpeg_turbo(CASES, &SCALES, decode);
    assert_libjpeg_turbo(EIGHTH_CASES, &[EIGHTH], decode);
}

/// `bytes` with the entropy-coded data of every AC scan whose component
/// `garble` picks (by id) replaced by garbage: no 0xFF is written or
/// removed, so every marker stays where it was. Returns how many scans it
/// garbled.
fn garble_ac_scans(bytes: &mut [u8], garble: impl Fn(u8) -> bool) -> usize {
    let mut garbled = 0;
    let mut i = 2;
    while bytes[i + 1] != 0xD9 {
        let len = usize::from(u16::from_be_bytes([bytes[i + 2], bytes[i + 3]]));
        let end = i + 2 + len;
        if bytes[i + 1] != 0xDA {
            i = end;
            continue;
        }
        // One component per AC scan: [n, id, tables, Ss, Se, Ah|Al].
        let this = bytes[end - 3] != 0 && garble(bytes[i + 5]);
        let mut j = end;
        while bytes[j] != 0xFF || matches!(bytes[j + 1], 0x00 | 0xD0..=0xD7) {
            if this && bytes[j] != 0xFF && bytes[j - 1] != 0xFF {
                bytes[j] = (bytes[j] ^ 0x5A).min(0xFE);
            }
            j += 1;
        }
        garbled += usize::from(this);
        i = j;
    }
    garbled
}

/// The scans left unread are left unread: garbage in the luma AC scans leaves
/// the 1/8 decode as it was (a subsampled chroma's 1/8 IDCT is the 2x2, which
/// reads its AC scans), and garbage in the chroma ones a luma decode at any
/// scale. The 1/4 decode, which reads the luma scans, shows it.
#[test]
fn a_progressive_decode_does_not_read_unneeded_ac_scans() {
    let progressive = CASES.iter().filter(|name| name.starts_with('p'));
    for name in progressive.chain(EIGHTH_CASES) {
        let bytes = read(name);
        let at = |bytes: &[u8], scale, luma| {
            let jpeg = Jpeg::open(bytes).unwrap();
            jpeg.decode_reduced(scale, luma, &Alone).unwrap()
        };
        let same = |garbled: &[u8], scale, luma| {
            difference(&at(garbled, scale, luma), &at(&bytes, scale, luma)).is_none()
        };
        // The first component (luma) has id 1 in every fixture.
        let mut luma_ac = bytes.clone();
        assert!(garble_ac_scans(&mut luma_ac, |id| id == 1) > 0, "{name}");
        assert!(
            !same(&luma_ac, Some(JpegScale::Quarter), false),
            "{name}: the garbling reaches a decode that reads AC scans"
        );
        for luma in [false, true] {
            assert!(
                same(&luma_ac, Some(JpegScale::Eighth), luma),
                "{name}: the 1/8 decode (luma {luma}) read a luma AC scan"
            );
        }
        let mut chroma_ac = bytes.clone();
        let garbled = garble_ac_scans(&mut chroma_ac, |id| id != 1);
        assert_eq!(garbled > 0, !is_gray(name), "{name}");
        for (denom, scale) in SCALES {
            assert!(
                same(&chroma_ac, scale, true),
                "{name}: the 1/{denom} luma decode read a chroma AC scan"
            );
        }
    }
}

/// Only a luma plane as large as the image is its gray: a file whose chroma
/// is larger is decoded in full, colour and all, when its luma is asked for.
#[test]
fn a_subsampled_luma_is_not_decoded_alone() {
    for name in CASES.iter().chain(EIGHTH_CASES) {
        let plain = Jpeg::open(&read(name)).unwrap().has_plain_luma();
        assert_eq!(plain, !is_gray(name), "{name}");
    }
    let bytes = read(HALF_LUMA);
    let jpeg = Jpeg::open(&bytes).unwrap();
    assert!(!jpeg.has_plain_luma());
    let got = jpeg.decode_reduced(None, true, &Alone).unwrap();
    assert_eq!(difference(&got, &reference(HALF_LUMA, 1, false)), None);
}
