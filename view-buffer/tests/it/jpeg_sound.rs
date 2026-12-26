//! `JpegDecoder::decode_sound`, the vendored zune-jpeg's fast decode of sound
//! files, held to `decode`: baseline ones here (`vendor/zune-jpeg/src/sound.rs`),
//! progressive ones in `jpeg_progressive.rs`.
//!
//! Its contract: the pixels `decode` gives, or `None` and a decoder as if it
//! had not been asked. So a wrong pixel is the one way to fail, and a sound
//! photo left to `decode` only a slow one: both are tested here, on files
//! written coefficient by coefficient, to reach every Huffman code length,
//! coefficient and run that a file may have, and on damaged ones.
//!
//! The same goes for a window of an image, whose pixels are those cut out of
//! `decode`'s. It does not see all of a file, and so gives some of damaged ones
//! too: every file here is asked for a few ([`check`]).
#![cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#![allow(
    clippy::disallowed_methods,
    reason = "holds the crate's two decodes to each other"
)]

use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use view_buffer::{Alone, Team};
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;
use zune_jpeg::{JpegDecoder, JpegScale};

use crate::random::Random;

/// A Huffman table: how many codes there are of each length, and the symbols in
/// the order of their codes.
pub struct Table {
    pub counts: [u8; 16],
    pub symbols: Vec<u8>,
}

impl Table {
    /// Random code lengths for `symbols`: about equal for a `skew` of 0, from 1
    /// to 16 bits for one near 100.
    pub fn random(random: &mut Random, mut symbols: Vec<u8>, skew: usize) -> Table {
        // One more than there are symbols: a code of all ones is not allowed.
        let leaves = random.code_lengths(symbols.len() + 1, 16, skew);
        let mut counts = [0; 16];
        for &leaf in &leaves[..symbols.len()] {
            counts[usize::from(leaf) - 1] += 1;
        }
        random.shuffle(&mut symbols);
        Table { counts, symbols }
    }

    /// The code of `symbol` and its length.
    pub fn code(&self, symbol: u8) -> (u32, u32) {
        let at = self
            .symbols
            .iter()
            .position(|&other| other == symbol)
            .unwrap();
        let (mut code, mut first) = (0, 0);
        for (length, &count) in (1..).zip(&self.counts) {
            if at < first + usize::from(count) {
                return (code + (at - first) as u32, length);
            }
            code = (code + u32::from(count)) << 1;
            first += usize::from(count);
        }
        unreachable!("the symbol has a code")
    }
}

/// A baseline file to be, as its coefficients.
struct File {
    width: usize,
    height: usize,
    /// How many blocks of the first component an MCU has, across and down.
    sampling: (usize, usize),
    components: usize,
    /// MCUs from one restart marker to the next, 0 for none.
    interval: usize,
    quantization: [[u8; 64]; 2],
    dc: [Table; 2],
    ac: [Table; 2],
    /// Of every block in the order of the file: the DC value, then the AC ones
    /// in zigzag order.
    blocks: Vec<[i32; 64]>,
}

impl File {
    /// The component of each block of an MCU.
    fn mcu(components: usize, (across, down): (usize, usize)) -> Vec<usize> {
        let luma = if components == 1 { 1 } else { across * down };
        let mut mcu = vec![0; luma];
        mcu.extend(1..components);
        mcu
    }

    fn write(&self) -> Vec<u8> {
        let mut out = vec![0xFF, 0xD8];
        let mut segment = |marker: u8, body: Vec<u8>| {
            out.extend([0xFF, marker]);
            out.extend((body.len() as u16 + 2).to_be_bytes());
            out.extend(body);
        };
        for (id, table) in (0..).zip(&self.quantization) {
            segment(0xDB, [&[id][..], table].concat());
        }
        let mut frame = vec![8];
        frame.extend((self.height as u16).to_be_bytes());
        frame.extend((self.width as u16).to_be_bytes());
        frame.push(self.components as u8);
        for id in 0..self.components as u8 {
            let (across, down) = if id == 0 { self.sampling } else { (1, 1) };
            frame.extend([id + 1, (across << 4 | down) as u8, id.min(1)]);
        }
        segment(0xC0, frame);
        for (class, tables) in [(0x00, &self.dc), (0x10, &self.ac)] {
            for (id, table) in (0..).zip(tables) {
                segment(
                    0xC4,
                    [&[class | id][..], &table.counts, &table.symbols].concat(),
                );
            }
        }
        if self.interval > 0 {
            segment(0xDD, (self.interval as u16).to_be_bytes().to_vec());
        }
        let mut scan = vec![self.components as u8];
        for id in 0..self.components as u8 {
            scan.extend([id + 1, id.min(1) << 4 | id.min(1)]);
        }
        scan.extend([0, 63, 0]);
        segment(0xDA, scan);

        let mut bits = Bits::default();
        let mut predictions = [0; 3];
        let mcu = File::mcu(self.components, self.sampling);
        let interval = self.interval * mcu.len();
        let blocks = self.blocks.iter().zip(mcu.iter().cycle());
        for (at, (block, &component)) in blocks.enumerate() {
            if interval > 0 && at > 0 && at % interval == 0 {
                bits.end();
                bits.bytes
                    .extend([0xFF, 0xD0 + (at / interval - 1) as u8 % 8]);
                predictions = [0; 3];
            }
            let (dc, ac) = (&self.dc[component.min(1)], &self.ac[component.min(1)]);
            bits.value(dc, 0, block[0] - predictions[component]);
            predictions[component] = block[0];
            let last = block.iter().skip(1).rposition(|&value| value != 0);
            let mut run = 0;
            for &value in &block[1..last.map_or(1, |last| last + 2)] {
                if value == 0 {
                    run += 1;
                    continue;
                }
                while run > 15 {
                    bits.code(ac, 0xF0);
                    run -= 16;
                }
                bits.value(ac, run, value);
                run = 0;
            }
            if last != Some(62) {
                bits.code(ac, 0);
            }
        }
        bits.end();
        out.extend(bits.bytes);
        out.extend([0xFF, 0xD9]);
        out
    }
}

/// Entropy-coded data being written.
#[derive(Default)]
pub struct Bits {
    pub bytes: Vec<u8>,
    held: u64,
    count: u32,
}

impl Bits {
    pub fn push(&mut self, bits: u32, count: u32) {
        self.held = self.held << count | u64::from(bits);
        self.count += count;
        while self.count >= 8 {
            self.count -= 8;
            let byte = (self.held >> self.count) as u8;
            self.bytes.push(byte);
            if byte == 0xFF {
                self.bytes.push(0);
            }
        }
    }

    /// Fill the last byte with ones.
    pub fn end(&mut self) {
        self.push(0x7F, 7);
        self.count = 0;
    }

    fn code(&mut self, table: &Table, symbol: u8) {
        let (code, length) = table.code(symbol);
        self.push(code, length);
    }

    fn value(&mut self, table: &Table, run: u8, value: i32) {
        let size = 32 - value.unsigned_abs().leading_zeros();
        self.code(table, run << 4 | size as u8);
        let low = if value < 0 { value - 1 } else { value };
        self.push(low as u32 & ((1 << size) - 1), size);
    }
}

/// How a random file is made.
pub struct Kind {
    /// The largest AC value, of those a file can have.
    pub most: i32,
    /// The largest DC value once dequantized.
    pub most_dc: i32,
    /// The largest quantizer.
    pub quantizer: usize,
}

pub const ORDINARY: Kind = Kind {
    most: 40,
    most_dc: 1024,
    quantizer: 24,
};

fn random_file(random: &mut Random, kind: &Kind) -> File {
    let components = random.pick(&[1, 3, 3, 3]);
    let sampling = random.pick(&[(1, 1), (2, 1), (1, 2), (2, 2)]);
    // Smaller ones, and shorter intervals, are left to `decode`, which is as fast.
    let (width, height) = (81 + random.below(150), 81 + random.below(150));
    let quantization =
        std::array::from_fn(|_| std::array::from_fn(|_| 1 + random.below(kind.quantizer) as u8));
    let mut table = |symbols: Vec<u8>| {
        let skew = random.pick(&[0, 50, 90, 99]);
        Table::random(random, symbols, skew)
    };
    let dc = std::array::from_fn(|_| table((0..12).collect()));
    let ac = std::array::from_fn(|_| {
        let values = (0..16).flat_map(|run| (1..11).map(move |size| run << 4 | size));
        table(values.chain([0x00, 0xF0]).collect())
    });
    let (across, down) = if components == 1 { (1, 1) } else { sampling };
    let mcus = width.div_ceil(8 * across) * height.div_ceil(8 * down);
    let mcu = File::mcu(components, sampling);
    let most_dc = |component: usize| {
        let quantization: &[[u8; 64]; 2] = &quantization;
        (kind.most_dc / i32::from(quantization[component.min(1)][0])).min(1023)
    };
    let blocks = (0..mcus).flat_map(|_| mcu.iter()).map(|&component| {
        let mut block = [0; 64];
        block[0] = random.within(most_dc(component));
        // How far it reaches, and how many of the values there are.
        let reach = random.pick(&[1, 2, 3, 4, 10, 11, 15, 16, 21, 22, 28, 29, 43, 44, 64]);
        let filled = random.pick(&[5, 30, 100]);
        let most = random.pick(&[1, 3, kind.most]);
        for value in &mut block[1..reach] {
            if random.below(100) < filled {
                *value = random.within(most);
            }
        }
        if reach > 1 {
            block[reach - 1] = random.within(most);
        }
        block
    });
    let blocks = blocks.collect();
    let interval = random.pick(&[0, 0, 0, 4, 5, 7, 30, 500]);
    File {
        width,
        height,
        sampling,
        components,
        interval,
        quantization,
        dc,
        ac,
        blocks,
    }
}

/// Damage of the kinds files come with, at a byte or from there on: an end cut off,
/// bits flipped, bytes lost, markers in a scan, noise.
pub fn damage(random: &mut Random, bytes: &mut Vec<u8>, at: usize) {
    let end = bytes.len();
    match random.below(6) {
        0 => bytes.truncate(at),
        1 | 2 => bytes[at] ^= 1 << random.below(8),
        3 => drop(bytes.drain(at..(at + 1 + random.below(9)).min(end))),
        4 => drop(bytes.splice(at..at, [0xFF, random.pick(&[0xD0, 0xD9, 0xC4, 0xFF])])),
        _ => bytes[at..]
            .iter_mut()
            .take(20)
            .for_each(|byte| *byte = random.next() as u8),
    }
}

/// Every output a decode is asked for.
pub fn outputs() -> impl Iterator<Item = (ColorSpace, Option<JpegScale>)> {
    let scales = [
        None,
        Some(JpegScale::Half),
        Some(JpegScale::Quarter),
        Some(JpegScale::Eighth),
    ];
    let colours = [ColorSpace::RGB, ColorSpace::Luma];
    colours
        .into_iter()
        .flat_map(move |colour| scales.map(|scale| (colour, scale)))
}

fn decoder(
    bytes: &[u8],
    (colour, scale): (ColorSpace, Option<JpegScale>),
) -> Option<JpegDecoder<ZCursor<&[u8]>>> {
    let options = DecoderOptions::default()
        .set_strict_mode(false)
        .set_max_width(2048)
        .set_max_height(4096)
        .jpeg_set_out_colorspace(colour)
        .jpeg_set_scale(scale);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    decoder.decode_headers().ok()?;
    if decoder.input_colorspace() == Some(ColorSpace::Luma) {
        decoder.set_options(options.jpeg_set_out_colorspace(ColorSpace::Luma));
    }
    Some(decoder)
}

/// Rows and columns of pixels.
type Window = [Range<usize>; 2];

/// A window of an image, now and then up to an edge or of one line.
fn random_window(random: &mut Random, (width, height): (usize, usize)) -> Window {
    [height, width].map(|size| {
        let (a, b) = (random.below(size), random.below(size));
        match random.below(8) {
            0 => 0..size,
            1 => 0..a + 1,
            2 => a..size,
            3 => a..a + 1,
            _ => a.min(b)..a.max(b) + 1,
        }
    })
}

/// A window cut out of an image's pixels.
fn cut(pixels: &[u8], (width, height): (usize, usize), [rows, columns]: &Window) -> Vec<u8> {
    let channels = pixels.len() / (width * height);
    let lines = pixels.chunks_exact(width * channels).skip(rows.start);
    let own = columns.start * channels..columns.end * channels;
    lines
        .take(rows.len())
        .flat_map(|line| line[own.clone()].iter().copied())
        .collect()
}

/// Whether this processor has the kernels. An x86-64 one without AVX2 does not, and
/// leaves every file to `decode`: see [`a_processor_without_kernels_leaves_every_file`].
pub fn has_kernels() -> bool {
    zune_jpeg::has_sound_kernels()
}

/// What came of asking for a file.
pub struct Checked {
    /// Whether all of it was decoded without `decode`.
    pub sound: bool,
    /// How many of its windows were, of [`WINDOWS`].
    pub windows: usize,
}

pub const WINDOWS: usize = 4;

/// Hold all of a file and some windows of it to the pixels of `decode`. That still
/// gives the same afterwards, asked of the same decoder.
pub fn check(bytes: &[u8], output: (ColorSpace, Option<JpegScale>), name: &str) -> Checked {
    let Some(mut asked) = decoder(bytes, output) else {
        return Checked {
            sound: false,
            windows: 0,
        };
    };
    // A small file with other tables than the last one's is taken the second time.
    let sound = asked
        .decode_sound(None, &Alone)
        .or_else(|| decoder(bytes, output)?.decode_sound(None, &Alone));
    let mut random = Random(bytes.len() as u64);
    // By a damaged header it can have no lines.
    let size = asked.output_dimensions().unwrap_or_default();
    let count = if size.0 * size.1 > 0 { WINDOWS } else { 0 };
    let windows: Vec<_> = (0..count)
        .map(|_| random_window(&mut random, size))
        .map(|window| (asked.decode_sound(Some(window.clone()), &Alone), window))
        .collect();
    let decoded = decoder(bytes, output).unwrap().decode().ok();
    assert!(
        asked.decode().ok() == decoded,
        "{name} {output:?}: `decode` after `decode_sound`"
    );
    // The first decode has left the stream at some scan's end.
    assert!(
        asked.decode_sound(None, &Alone).is_none(),
        "{name} {output:?}"
    );
    if let Some(sound) = &sound {
        assert!(
            decoded.as_ref() == Some(sound),
            "{name} {output:?}: other pixels"
        );
    }
    for (pixels, window) in &windows {
        let Some(pixels) = pixels else {
            assert!(sound.is_none(), "{name} {output:?}: {window:?} is missing");
            continue;
        };
        let decoded = decoded.as_ref();
        let decoded = decoded.unwrap_or_else(|| panic!("{name}: only {window:?} decodes"));
        assert!(
            *pixels == cut(decoded, size, window),
            "{name} {output:?}: other pixels in {window:?} of {size:?}"
        );
    }
    Checked {
        sound: sound.is_some(),
        windows: windows.iter().filter(|(got, _)| got.is_some()).count(),
    }
}

/// Whether all of a file was decoded without `decode`: see [`check`].
pub fn is_sound(bytes: &[u8], output: (ColorSpace, Option<JpegScale>), name: &str) -> bool {
    check(bytes, output, name).sound
}

/// The kernels are chosen when the program runs, so a file is not refused for want of
/// them, but left.
#[test]
fn a_processor_without_kernels_leaves_every_file() {
    if has_kernels() {
        return;
    }
    let mut random = Random(9);
    for at in 0..20 {
        let bytes = random_file(&mut random, &ORDINARY).write();
        for output in outputs() {
            let checked = check(&bytes, output, &format!("file {at}"));
            assert!(
                !checked.sound && checked.windows == 0,
                "file {at} {output:?}"
            );
        }
    }
}

#[test]
fn a_sound_file_has_the_pixels_of_decode() {
    if !has_kernels() {
        return;
    }
    let mut random = Random(1);
    for at in 0..150 {
        let bytes = random_file(&mut random, &ORDINARY).write();
        for output in outputs() {
            assert!(
                is_sound(&bytes, output, &format!("file {at}")),
                "file {at} {output:?}"
            );
        }
    }
}

/// Values the 16-bit transform cannot take, and DC values that overflow.
#[test]
fn extreme_values_have_the_pixels_of_decode() {
    if !has_kernels() {
        return;
    }
    let mut random = Random(2);
    let mut sound = [0, 0];
    for at in 0..200 {
        let most_dc = random.pick(&[4096, 65_536, 300_000]);
        let kind = Kind {
            most: random.pick(&[300, 1023]),
            most_dc,
            quantizer: 255,
        };
        let bytes = random_file(&mut random, &kind).write();
        let output = outputs().nth(random.below(8)).unwrap();
        sound[usize::from(is_sound(&bytes, output, &format!("file {at}")))] += 1;
    }
    assert!(sound[1] > 100, "{sound:?}");
}

/// Damage of the kinds files come with: an end cut off, bits flipped, bytes
/// lost, markers in the scan.
#[test]
fn a_damaged_file_has_the_pixels_of_decode_or_is_left_to_it() {
    if !has_kernels() {
        return;
    }
    let mut random = Random(3);
    let (mut sound, mut windows) = (0, 0);
    for _ in 0..40 {
        let whole = random_file(&mut random, &ORDINARY).write();
        let scan = whole
            .windows(2)
            .position(|pair| pair == [0xFF, 0xDA])
            .unwrap()
            + 14;
        for kind in 0..100 {
            let mut bytes = whole.clone();
            let at = match kind % 4 {
                0 => 2 + random.below(scan - 2),
                _ => scan + random.below(bytes.len() - scan),
            };
            damage(&mut random, &mut bytes, at);
            let output = outputs().nth(random.below(8)).unwrap();
            let checked = check(&bytes, output, "a damaged file");
            match checked.sound {
                true => sound += 1,
                false => windows += checked.windows,
            }
        }
    }
    // A flipped bit of a value leaves a file as sound as it was.
    assert!((100..1500).contains(&sound), "{sound}");
    // And one below a window is not seen.
    assert!(windows > 500, "{windows}");
}

/// A window that holds no pixel, or that reaches past the image.
#[test]
fn a_window_that_is_not_in_the_image_is_none() {
    if !has_kernels() {
        return;
    }
    let mut random = Random(6);
    let bytes = random_file(&mut random, &ORDINARY).write();
    for output in outputs() {
        let (width, height) = decoder(&bytes, output)
            .unwrap()
            .output_dimensions()
            .unwrap();
        let ask = |rows: Range<usize>, columns: Range<usize>| {
            let mut decoder = decoder(&bytes, output).unwrap();
            decoder.decode_sound(Some([rows, columns]), &Alone)
        };
        assert!(ask(0..height, 0..width).is_some());
        assert_eq!(
            ask(height - 1..height, width - 1..width).map(|pixels| pixels.len() % 2),
            Some(1)
        );
        for (rows, columns) in [
            (3..3, 0..width),
            (0..height, 5..5),
            (0..height + 1, 0..width),
            (0..height, 0..width + 1),
            (height..height + 1, 0..width),
        ] {
            assert!(
                ask(rows.clone(), columns.clone()).is_none(),
                "{rows:?} {columns:?}"
            );
        }
    }
}

/// The files it is not for: `None`, and `decode` is as if never asked.
#[test]
fn other_files_are_left_to_decode() {
    if !has_kernels() {
        return;
    }
    let fixtures = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/it/jpeg_scaled/");
    let mut sound = Vec::new();
    for entry in std::fs::read_dir(fixtures).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|extension| extension == "jpg") {
            let bytes = std::fs::read(&path).unwrap();
            let name = path.file_stem().unwrap().to_string_lossy().into_owned();
            let all: Vec<_> = outputs()
                .map(|output| is_sound(&bytes, output, &name))
                .collect();
            assert!(all.iter().all(|&one| one == all[0]), "{name}: {all:?}");
            if all[0] {
                sound.push(name);
            }
        }
    }
    sound.sort();
    // The rest have a scan a component or other sampling, are progressive with
    // restart markers, or too small.
    let photos = [
        "b420_130x97",
        "b420_137x121",
        "b420_q100_100x75",
        "b420_q100_137x121",
        "b420_rst_100x75",
    ];
    let progressive = [
        "p420_100x75",
        "p420_512x384",
        "p422_53x41",
        "p444_61x37",
        "p444_dcsplit_100x75",
        "pgray_256x192",
        "pgray_45x29",
    ];
    assert_eq!(sound, [&photos[..], &progressive].concat());
}

/// A thread for every piece of work, whatever size it says it has, and how many
/// there have been.
struct Threads(usize, AtomicUsize);

impl Team for Threads {
    fn size(&self) -> usize {
        self.0
    }

    fn run(&self, pieces: usize, work: &(dyn Fn(usize) + Sync)) {
        self.1.fetch_add(pieces, Ordering::SeqCst);
        std::thread::scope(|scope| {
            for piece in 0..pieces {
                scope.spawn(move || work(piece));
            }
        });
    }
}

/// Images narrower than the 16 pixels the colour kernels work on, and than the
/// chroma columns the release needs for its filter: 3.
#[test]
fn a_narrow_image_has_the_pixels_of_decode() {
    if !has_kernels() {
        return;
    }
    let mut random = Random(5);
    let mut sound = 0;
    for width in 3..=20 {
        for sampling in [(1, 1), (2, 1), (1, 2), (2, 2)] {
            let mut file = random_file(&mut random, &ORDINARY);
            (file.width, file.height) = (width, 6400 / width + 1);
            (file.components, file.sampling) = (3, sampling);
            let (across, down) = sampling;
            let mcus = width.div_ceil(8 * across) * file.height.div_ceil(8 * down);
            let blocks = mcus * File::mcu(3, sampling).len();
            file.blocks = file.blocks.iter().copied().cycle().take(blocks).collect();
            let bytes = file.write();
            for output in outputs() {
                let name = format!("{width} wide, {sampling:?}");
                sound += usize::from(is_sound(&bytes, output, &name));
            }
        }
    }
    // All but those whose chroma is too narrow to be interpolated.
    assert!(sound > 480, "{sound}");
}

/// Blocks that are just enough to share.
const LARGE: usize = 24_000;

/// A random file whose blocks go on, over and over, until there are `count`.
fn large_file(random: &mut Random, width: usize, count: usize) -> File {
    let mut file = random_file(random, &ORDINARY);
    let mcu = File::mcu(file.components, file.sampling).len();
    let (across, down) = if file.components == 1 {
        (1, 1)
    } else {
        file.sampling
    };
    file.width = width;
    let to_a_row = width.div_ceil(8 * across);
    let rows = count.div_ceil(mcu * to_a_row);
    file.height = 8 * down * rows - width % 8;
    let blocks = to_a_row * rows * mcu;
    file.blocks = file.blocks.iter().copied().cycle().take(blocks).collect();
    file
}

/// Images large enough to share have the same pixels from any number of
/// threads, whatever the sampling and the output, with or without restart
/// markers.
#[test]
fn threads_that_share_an_image_give_the_pixels_of_decode() {
    if !has_kernels() {
        return;
    }
    let mut random = Random(4);
    let mut kinds = std::collections::HashSet::new();
    for at in 0..12 {
        let file = large_file(&mut random, 1000 + at, LARGE);
        let bytes = file.write();
        for output in [(ColorSpace::RGB, None), (ColorSpace::Luma, None)] {
            let decode = |team: &dyn Team| {
                decoder(&bytes, output)
                    .unwrap()
                    .decode_sound(None, team)
                    .expect("a sound file")
            };
            let alone = decode(&Alone);
            assert!(alone == decoder(&bytes, output).unwrap().decode().unwrap());
            for size in [2, 16] {
                let threads = Threads(size, AtomicUsize::new(0));
                assert!(decode(&threads) == alone, "file {at}, {size} threads");
                let pieces = threads.1.into_inner();
                assert!(pieces >= 6, "file {at} was not shared: {pieces} pieces");
            }
        }
        // An output of reduced size is asked for to save memory.
        let (threads, reduced) = (Threads(16, AtomicUsize::new(0)), Some(JpegScale::Half));
        let mut asked = decoder(&bytes, (ColorSpace::RGB, reduced)).unwrap();
        assert!(asked.decode_sound(None, &threads).is_some());
        assert_eq!(threads.1.into_inner(), 0);
        kinds.insert((file.components, file.sampling, file.interval > 0));
    }
    assert!(kinds.len() > 6, "{kinds:?}");
}

/// Windows of images that are shared: the pixels are those cut out of the image,
/// wherever the threads' parts of it start. A photo's rows take more bytes in one
/// place than in another, so that the guess where a window ends in the scan is too
/// near or too far: as it is here, where the blocks of one half are nearly empty.
#[test]
fn threads_that_share_a_window_give_the_pixels_of_decode() {
    if !has_kernels() {
        return;
    }
    let mut random = Random(8);
    let mut shared = 0;
    for at in 0..8 {
        let mut file = large_file(&mut random, 1000 + at, 2 * LARGE);
        let half = file.blocks.len() / 2;
        let empty = match at % 3 {
            0 => 0..0,
            1 => 0..half,
            _ => half..file.blocks.len(),
        };
        for block in &mut file.blocks[empty] {
            block[2..].fill(0);
        }
        let bytes = file.write();
        let output = (random.pick(&[ColorSpace::RGB, ColorSpace::Luma]), None);
        let all = decoder(&bytes, output).unwrap().decode().unwrap();
        let size = (file.width, file.height);
        for _ in 0..6 {
            let mut window = random_window(&mut random, size);
            // Down to a line with enough blocks above it, most of the time.
            window[0].end = window[0]
                .end
                .max(file.height * (40 + random.below(61)) / 100);
            let threads = Threads(random.pick(&[2, 5, 16]), AtomicUsize::new(0));
            let mut asked = decoder(&bytes, output).unwrap();
            let pixels = asked.decode_sound(Some(window.clone()), &threads);
            let pixels = pixels.expect("a sound file");
            assert!(
                pixels == cut(&all, size, &window),
                "file {at}: {window:?} of {size:?}"
            );
            shared += usize::from(threads.1.into_inner() > 0);
        }
    }
    assert!((30..48).contains(&shared), "{shared}");
}

/// Sixteen [`Threads`] that note how many pieces they had each time.
struct Noted(Mutex<Vec<usize>>);

impl Team for Noted {
    fn size(&self) -> usize {
        16
    }

    fn run(&self, pieces: usize, work: &(dyn Fn(usize) + Sync)) {
        self.0.lock().unwrap().push(pieces);
        Threads(16, AtomicUsize::new(0)).run(pieces, work);
    }
}

/// A scan of a few long restart intervals, fewer than the stretches it is cut into:
/// threads share it all the same, for the image and for windows of it. The cut goes
/// by the bytes, so that intervals with few of them go to one thread together. The
/// last interval, of a byte or two, is not lost.
#[test]
fn threads_share_a_scan_of_a_few_restart_intervals() {
    if !has_kernels() {
        return;
    }
    let mut random = Random(10);
    let (mut together, mut windows) = (0, 0);
    for at in 0..8 {
        let mut file = large_file(&mut random, 1000 + at, 2 * LARGE);
        let mcu = File::mcu(file.components, file.sampling).len();
        let intervals = 3 + at % 4;
        file.interval = (file.blocks.len() / mcu - 1) / (intervals - 1);
        let last = (intervals - 1) * file.interval * mcu;
        file.blocks[last..].fill([0; 64]);
        if at % 2 == 1 {
            for block in &mut file.blocks[..last / 2] {
                block[2..].fill(0);
            }
        }
        let (bytes, output) = (file.write(), (ColorSpace::RGB, None));
        let decode = |window: Option<Window>| {
            let team = Noted(Mutex::new(Vec::new()));
            let mut asked = decoder(&bytes, output).unwrap();
            let pixels = asked.decode_sound(window, &team).expect("a sound file");
            (pixels, team.0.into_inner().unwrap())
        };
        let (all, pieces) = decode(None);
        assert!(all == decoder(&bytes, output).unwrap().decode().unwrap());
        // To decode, to add up the DC values and to render: it was not given up after
        // the first.
        let [groups, stretches, _] = pieces[..] else {
            panic!("file {at}: {pieces:?}")
        };
        assert!(
            groups <= intervals && intervals < stretches,
            "file {at}: {intervals} intervals, {pieces:?}"
        );
        together += usize::from(groups < intervals);
        let size = (file.width, file.height);
        for _ in 0..4 {
            let window = random_window(&mut random, size);
            let (pixels, pieces) = decode(Some(window.clone()));
            let what = format!("file {at}: {window:?} of {size:?}, {pieces:?}");
            assert!(pixels == cut(&all, size, &window), "{what}");
            assert!(matches!(pieces.len(), 0 | 3), "{what}");
            windows += usize::from(pieces.len() == 3);
        }
    }
    assert!(together > 1, "{together}");
    assert!((8..32).contains(&windows), "{windows}");
}

/// Of the last restart interval a window needs, the threads decode no more than it
/// takes: they do not come to the damage below it, and their work is of use.
#[test]
fn a_shared_window_ends_inside_a_restart_interval() {
    if !has_kernels() {
        return;
    }
    let mut random = Random(11);
    for at in 0..4 {
        let mut file = large_file(&mut random, 1000 + at, 2 * LARGE);
        let mcu = File::mcu(file.components, file.sampling).len();
        file.interval = (file.blocks.len() / mcu).div_ceil(2);
        let mut bytes = file.write();
        // Cut short, though not after half a marker.
        let end = bytes.len() - 2;
        let last = bytes[..end - 1000].iter().rposition(|&byte| byte != 0xFF);
        bytes.drain(last.unwrap() + 1..end);
        let output = (ColorSpace::RGB, None);
        let size @ (width, height) = (file.width, file.height);
        let window = [height / 3..height * 7 / 10, 100..width - 100];
        let ask = |window: Option<Window>| {
            let team = Noted(Mutex::new(Vec::new()));
            let pixels = decoder(&bytes, output).unwrap().decode_sound(window, &team);
            (pixels, team.0.into_inner().unwrap().len())
        };
        assert_eq!(ask(None), (None, 1), "file {at}");
        let decoded = decoder(&bytes, output).unwrap().decode().unwrap();
        let (pixels, times) = ask(Some(window.clone()));
        assert!(pixels == Some(cut(&decoded, size, &window)), "file {at}");
        assert_eq!(times, 3, "file {at}");
    }
}

/// A window of an image that is too large to share is decoded by one thread, as the
/// image is, though its own blocks are few enough: where the first rows take few
/// bytes, as a plain sky does, the threads would hold many times as many.
#[test]
fn a_window_of_an_image_too_large_to_share_is_decoded_alone() {
    if !has_kernels() {
        return;
    }
    // A row of MCUs over and over, with a restart marker after each.
    let mut file = large_file(&mut Random(12), 16_000, 1);
    let to_a_row = file.blocks.len();
    file.interval = to_a_row / File::mcu(file.components, file.sampling).len();
    let row = file.write();
    let segment = |marker: u8| row.windows(2).position(|pair| pair == [0xFF, marker]);
    let height = segment(0xC0).unwrap() + 5;
    let scan = segment(0xDA).unwrap() + 8 + 2 * file.components;
    let window = [0..(2 * LARGE).div_ceil(to_a_row) * file.height, 0..100];
    let ask = |rows: usize| {
        let mut bytes = row[..scan].to_vec();
        bytes[height..height + 2].copy_from_slice(&((rows * file.height) as u16).to_be_bytes());
        for at in 0..rows {
            bytes.extend(&row[scan..row.len() - 2]);
            bytes.extend([0xFF, 0xD0 + at as u8 % 8]);
        }
        *bytes.last_mut().unwrap() = 0xD9;
        let mut asked = JpegDecoder::new(ZCursor::new(&bytes[..]));
        asked.decode_headers().unwrap();
        let team = Noted(Mutex::new(Vec::new()));
        let pixels = asked.decode_sound(Some(window.clone()), &team);
        (
            pixels.expect("a sound file"),
            team.0.into_inner().unwrap().len(),
        )
    };
    // Coefficients of 256 MB.
    let most = (2 << 20) / to_a_row;
    let (pixels, times) = ask(most / 2);
    assert_eq!(times, 3);
    assert!(ask(most + 1) == (pixels, 0));
}

/// Damage in a file that threads share: the pixels are those of `decode`, or it is
/// left to that.
#[test]
fn a_damaged_file_that_is_shared_has_the_pixels_of_decode_or_is_left_to_it() {
    if !has_kernels() {
        return;
    }
    let mut random = Random(21);
    let (mut sound, mut shared) = (0, 0);
    for at in 0..6 {
        let whole = large_file(&mut random, 1000 + at, LARGE).write();
        let scan = whole
            .windows(2)
            .position(|pair| pair == [0xFF, 0xDA])
            .unwrap()
            + 14;
        for _ in 0..25 {
            let mut bytes = whole.clone();
            // Most of it soon after the start of a thread's part, 48 KiB or more.
            let length = bytes.len() - scan;
            let part = length / (length / (48 << 10)).clamp(2, 48);
            let place = match random.below(4) {
                0 => random.below(length),
                _ => (random.below(length / part) * part + random.below(2000)).min(length - 1),
            };
            damage(&mut random, &mut bytes, scan + place);
            let output = (random.pick(&[ColorSpace::RGB, ColorSpace::Luma]), None);
            let Some(mut asked) = decoder(&bytes, output) else {
                continue;
            };
            let threads = Threads(16, AtomicUsize::new(0));
            let pixels = asked.decode_sound(None, &threads);
            shared += usize::from(threads.1.into_inner() > 0);
            // One that reaches down to the last lines, or nearly.
            let size @ (width, height) = asked.output_dimensions().unwrap();
            let window = [random.below(height / 2)..height - random.below(9), 7..width];
            let threads = Threads(16, AtomicUsize::new(0));
            let part = asked.decode_sound(Some(window.clone()), &threads);
            let decoded = decoder(&bytes, output).unwrap().decode().ok();
            if let Some(pixels) = &pixels {
                sound += 1;
                assert!(decoded.as_ref() == Some(pixels), "file {at}: other pixels");
            }
            assert!(
                part.is_some() || pixels.is_none(),
                "file {at}: no {window:?}"
            );
            if let Some(part) = part {
                let decoded = decoded.expect("a file that decodes");
                assert!(
                    part == cut(&decoded, size, &window),
                    "file {at}: other pixels in {window:?}"
                );
            }
        }
    }
    assert!(shared > 60 && sound > 5, "{shared} shared, {sound} sound");
}

/// Every pair of chroma values, at a few of luma: libjpeg's formulas, by either
/// decode. A block's DC value alone, times a quantizer of 8, is its samples.
#[test]
fn every_colour_is_converted_as_libjpeg_does() {
    if !has_kernels() {
        return;
    }
    let mut random = Random(7);
    let side = 256;
    let mut file = random_file(&mut random, &ORDINARY);
    (file.width, file.height) = (8 * side, 8 * side);
    (file.components, file.sampling, file.interval) = (3, (1, 1), 0);
    file.quantization = [[8; 64]; 2];
    let luma = |cb: usize, cr: usize| [0, 77, 128, 255][(cb / 3 + cr) % 4];
    file.blocks = (0..side * side)
        .flat_map(|at| {
            let (cb, cr) = (at / side, at % side);
            [luma(cb, cr), cb as i32, cr as i32].map(|sample| {
                let mut block = [0; 64];
                block[0] = sample - 128;
                block
            })
        })
        .collect();
    let bytes = file.write();
    let output = (ColorSpace::RGB, None);
    assert!(is_sound(&bytes, output, "every colour"));
    let pixels = decoder(&bytes, output).unwrap().decode().unwrap();
    for cb in 0..side {
        for cr in 0..side {
            let (y, b, r) = (luma(cb, cr), cb as i32 - 128, cr as i32 - 128);
            let expected = [
                y + ((91_881 * r + 32_768) >> 16),
                y + ((-22_554 * b - 46_802 * r + 32_768) >> 16),
                y + ((116_130 * b + 32_768) >> 16),
            ];
            let at = (cb * 8 * file.width + cr * 8) * 3;
            let expected = expected.map(|value| value.clamp(0, 255) as u8);
            assert_eq!(pixels[at..at + 3], expected, "{y} {cb} {cr}");
        }
    }
}
