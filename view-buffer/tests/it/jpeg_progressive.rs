//! `JpegDecoder::decode_sound` on progressive files
//! (`vendor/zune-jpeg/src/sound/progressive.rs`), held to `decode`.
//!
//! As `jpeg_sound.rs` does for baseline files: the pixels are those of `decode`,
//! or there are none and the decoder is as if it had not been asked. The files
//! are written coefficient by coefficient, with random scan scripts: bands and
//! bits split up in any way that a file may have.
#![cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]

use std::ops::Range;

use crate::jpeg_sound::{
    check, damage, has_kernels, is_sound, outputs, Bits, Kind, Table, ORDINARY,
};
use crate::random::Random;

/// What a scan is made of.
#[derive(Clone, Copy)]
enum Part {
    /// A symbol of the first or the second table.
    Symbol(usize, u8),
    /// Some bits, and how many.
    Bits(u32, u32),
}

/// A value of `size` bits as it follows its symbol.
fn value(value: i32) -> (u8, Part) {
    let size = 32 - value.unsigned_abs().leading_zeros();
    let low = if value < 0 { value - 1 } else { value };
    (size as u8, Part::Bits(low as u32 & ((1 << size) - 1), size))
}

struct Scan {
    components: Vec<usize>,
    band: Range<usize>,
    /// The bits missing before it, or `None` for all, and after it.
    high: Option<u32>,
    low: u32,
}

/// The blocks that a run of ends is about, and the corrections that go with it.
#[derive(Default)]
struct Ends {
    blocks: usize,
    corrections: Vec<Part>,
}

impl Ends {
    fn write(&mut self, parts: &mut Vec<Part>) {
        if self.blocks > 0 {
            let size = self.blocks.ilog2();
            parts.push(Part::Symbol(0, (size as u8) << 4));
            parts.push(Part::Bits((self.blocks - (1 << size)) as u32, size));
        }
        parts.append(&mut self.corrections);
        self.blocks = 0;
    }
}

/// A component's samples to a pixel, across and down, and its blocks in raster
/// order with those that pad the image: the DC value of each, then the AC ones in
/// zigzag order.
struct Component {
    sampling: (usize, usize),
    /// Blocks to a line, with and without those that pad the image.
    stride: usize,
    columns: usize,
    lines: usize,
    blocks: Vec<[i32; 64]>,
}

/// A progressive file to be.
struct File {
    width: usize,
    height: usize,
    mcus: usize,
    rows: usize,
    quantization: [[u8; 64]; 2],
    components: Vec<Component>,
    scans: Vec<Scan>,
    /// Of a hundred blocks, how many end in a run that goes on past their band.
    overstepping: usize,
}

impl File {
    /// The parts of a scan.
    fn parts(&self, random: &mut Random, scan: &Scan) -> Vec<Part> {
        let blocks: Vec<(usize, &[i32; 64])> = match scan.components[..] {
            [at] => {
                let Component {
                    stride,
                    columns,
                    lines,
                    blocks,
                    ..
                } = &self.components[at];
                let lines = blocks.chunks(*stride).take(*lines);
                lines
                    .flat_map(|line| &line[..*columns])
                    .map(|block| (at, block))
                    .collect()
            }
            _ => {
                let mut order = Vec::new();
                for mcu in 0..self.mcus * self.rows {
                    let (row, column) = (mcu / self.mcus, mcu % self.mcus);
                    for &at in &scan.components {
                        let Component {
                            sampling: (across, down),
                            stride,
                            blocks,
                            ..
                        } = &self.components[at];
                        for line in row * down..(row + 1) * down {
                            let first = line * stride + column * across;
                            order.extend(blocks[first..first + across].iter().map(|b| (at, b)));
                        }
                    }
                }
                order
            }
        };
        let mut parts = Vec::new();
        match (scan.band.start, scan.high) {
            (0, None) => {
                let mut last = [0; 3];
                for (at, block) in blocks {
                    let shifted = block[0] >> scan.low;
                    // The sum of the differences wraps.
                    let difference = (shifted - last[at]) as i16;
                    let (size, bits) = value(i32::from(difference).max(-32_767));
                    parts.extend([Part::Symbol(at.min(1), size), bits]);
                    last[at] = shifted;
                }
            }
            (0, Some(_)) => {
                let bit = |block: &[i32; 64]| Part::Bits((block[0] >> scan.low) as u32 & 1, 1);
                parts.extend(blocks.iter().map(|(_, block)| bit(block)));
            }
            (_, high) => {
                // An encoder may end a run of ends early.
                let early = random.pick(&[0, 0, 1, 30]);
                let mut ends = Ends::default();
                for (_, block) in blocks {
                    let write = if high.is_none() { first } else { refine };
                    let left = write(&block[scan.band.clone()], scan.low, &mut ends, &mut parts);
                    match left {
                        Some((run @ ..=15, corrections))
                            if random.below(100) < self.overstepping =>
                        {
                            ends.write(&mut parts);
                            let run = random.pick(&[run, 15]) as u8;
                            parts.extend([Part::Symbol(0, run << 4 | 1), Part::Bits(1, 1)]);
                            parts.extend(corrections);
                        }
                        Some((_, corrections)) => {
                            ends.blocks += 1;
                            ends.corrections.extend(corrections);
                        }
                        None => {}
                    }
                    if ends.blocks == 0x7FFF || random.below(100) < early {
                        ends.write(&mut parts);
                    }
                }
                ends.write(&mut parts);
            }
        }
        parts
    }

    fn write(&self, random: &mut Random) -> Vec<u8> {
        let mut out = vec![0xFF, 0xD8];
        let segment = |out: &mut Vec<u8>, marker: u8, body: Vec<u8>| {
            out.extend([0xFF, marker]);
            out.extend((body.len() as u16 + 2).to_be_bytes());
            out.extend(body);
        };
        for (id, table) in (0..).zip(&self.quantization) {
            segment(&mut out, 0xDB, [&[id][..], table].concat());
        }
        let mut frame = vec![8];
        frame.extend((self.height as u16).to_be_bytes());
        frame.extend((self.width as u16).to_be_bytes());
        frame.push(self.components.len() as u8);
        for (id, component) in (0..).zip(&self.components) {
            let (across, down) = component.sampling;
            frame.extend([id + 1, (across << 4 | down) as u8, id.min(1)]);
        }
        segment(&mut out, 0xC2, frame);
        for scan in &self.scans {
            let parts = self.parts(random, scan);
            let is_ac = scan.band.start > 0;
            // The tables have the symbols of the scan and maybe others, and any number.
            let first = random.below(4) as u8;
            let ids = [first, (first + 1 + random.below(3) as u8) % 4];
            let tables = [0, 1].map(|which| {
                let mut symbols: Vec<_> = (0..random.below(9)).map(|other| other as u8).collect();
                symbols.extend(parts.iter().filter_map(|part| match *part {
                    Part::Symbol(table, symbol) if table == which => Some(symbol),
                    _ => None,
                }));
                symbols.push(0);
                symbols.sort_unstable();
                symbols.dedup();
                let skew = random.pick(&[0, 50, 90, 99]);
                let table = Table::random(random, symbols, skew);
                let id = u8::from(is_ac) << 4 | ids[which];
                let body = [&[id][..], &table.counts, &table.symbols].concat();
                segment(&mut out, 0xC4, body);
                table
            });
            if random.below(5) == 0 {
                segment(&mut out, 0xFE, b"a comment \xFF\xD9".to_vec());
            }
            let mut header = vec![scan.components.len() as u8];
            for &at in &scan.components {
                let id = if is_ac { ids[0] } else { ids[at.min(1)] << 4 };
                header.extend([at as u8 + 1, id]);
            }
            header.extend([scan.band.start as u8, scan.band.end as u8 - 1]);
            header.push((scan.high.unwrap_or(0) << 4 | scan.low) as u8);
            segment(&mut out, 0xDA, header);
            let mut bits = Bits::default();
            for part in parts {
                let (code, length) = match part {
                    Part::Symbol(table, symbol) => tables[table].code(symbol),
                    Part::Bits(bits, count) => (bits, count),
                };
                bits.push(code, length);
            }
            bits.end();
            out.extend(bits.bytes);
        }
        out.extend([0xFF, 0xD9]);
        out
    }
}

/// The zeros at the end of a block's band, and the corrections among them.
type Left = Option<(usize, Vec<Part>)>;

/// The first scan of a block's band, but for its end.
fn first(band: &[i32], low: u32, ends: &mut Ends, parts: &mut Vec<Part>) -> Left {
    let mut run = 0;
    for &coefficient in band {
        let shifted = coefficient / (1 << low);
        if shifted == 0 {
            run += 1;
            continue;
        }
        ends.write(parts);
        for _ in 0..run / 16 {
            parts.push(Part::Symbol(0, 0xF0));
        }
        let (size, bits) = value(shifted);
        parts.extend([Part::Symbol(0, (run as u8 % 16) << 4 | size), bits]);
        run = 0;
    }
    (run > 0).then(|| (run, Vec::new()))
}

/// A refinement of a block's band, but for its end.
fn refine(band: &[i32], low: u32, ends: &mut Ends, parts: &mut Vec<Part>) -> Left {
    let shifted: Vec<_> = band
        .iter()
        .map(|value| value.unsigned_abs() >> low)
        .collect();
    let last_new = shifted.iter().rposition(|&value| value == 1);
    let (mut run, mut corrections) = (0, Vec::new());
    for (at, &value) in shifted.iter().enumerate() {
        if value == 0 {
            run += 1;
            continue;
        }
        while run > 15 && last_new.is_some_and(|last| at <= last) {
            ends.write(parts);
            parts.push(Part::Symbol(0, 0xF0));
            parts.append(&mut corrections);
            run -= 16;
        }
        if value > 1 {
            corrections.push(Part::Bits(value & 1, 1));
            continue;
        }
        ends.write(parts);
        parts.push(Part::Symbol(0, (run as u8) << 4 | 1));
        parts.push(Part::Bits(u32::from(band[at] > 0), 1));
        parts.append(&mut corrections);
        run = 0;
    }
    (run > 0 || !corrections.is_empty()).then_some((run, corrections))
}

/// Scans that bring every bit of every coefficient, in some order.
fn random_scans(random: &mut Random, components: usize) -> Vec<Scan> {
    let (most_low, split) = (random.pick(&[0, 1, 1, 2, 4]), random.pick(&[0, 10, 50]));
    // The bits that are missing of each coefficient.
    let mut missing = vec![[None; 64]; components];
    let mut scans = Vec::new();
    loop {
        let incomplete = |at: usize, place: usize| missing[at][place] != Some(0);
        let open: Vec<_> = (0..components)
            .flat_map(|at| [(at, 0), (at, 1)])
            .filter(|&(at, part)| match part {
                0 => incomplete(at, 0),
                _ => (1..64).any(|place| incomplete(at, place)),
            })
            .collect();
        if open.is_empty() {
            return scans;
        }
        let (at, part) = random.pick(&open);
        let (mut of, mut band) = (vec![at], 0..1);
        if part == 0 {
            // Together with others of which as much is there.
            if random.below(100) >= split {
                let is_as_far = |other: &usize| missing[*other][0] == missing[at][0];
                of = (0..components).filter(is_as_far).collect();
            }
        } else {
            let start = (1..64).find(|&place| incomplete(at, place)).unwrap();
            let is_as_far = |place: &usize| missing[at][*place] == missing[at][start];
            let end = (start..64).take_while(is_as_far).last().unwrap() + 1;
            band = start..end;
            if random.below(100) < split {
                let start = start + random.below(end - start);
                band = start..start + 1 + random.below(end - start);
            }
        }
        let high: Option<u32> = missing[at][band.start];
        let low = high.map_or_else(|| random.below(most_low + 1) as u32, |high| high - 1);
        for &at in &of {
            missing[at][band.clone()].fill(Some(low));
        }
        scans.push(Scan {
            components: of,
            band,
            high,
            low,
        });
    }
}

fn random_file(random: &mut Random, kind: &Kind) -> File {
    let count = random.pick(&[1, 3, 3, 3]);
    let sampling = random.pick(&[(1, 1), (2, 1), (1, 2), (2, 2)]);
    // Narrower ones are left to `decode`, as the colour kernels take no fewer pixels.
    let (width, height) = match random.below(4) {
        0 => (33 + random.below(1500), 1 + random.below(40)),
        _ => (33 + random.below(250), 1 + random.below(250)),
    };
    // A lone component's sampling factors say nothing.
    let (across, down) = if count == 1 { (1, 1) } else { sampling };
    let (mcus, rows) = (width.div_ceil(8 * across), height.div_ceil(8 * down));
    let quantization =
        std::array::from_fn(|_| std::array::from_fn(|_| 1 + random.below(kind.quantizer) as u8));
    let mut component = |at: usize| {
        let of_pixels = if at == 0 { (across, down) } else { (1, 1) };
        let quantization: &[[u8; 64]; 2] = &quantization;
        let most_dc = (kind.most_dc / i32::from(quantization[at.min(1)][0])).min(32_767);
        // Some blocks in a row have DC values alone, others none of these.
        let mut empty = 0;
        let often = random.pick(&[0, 2, 20]);
        let block = |_| {
            let mut block = [0; 64];
            block[0] = random.within(most_dc);
            if random.below(100) < often {
                empty = random.pick(&[1, 5, 100, 1000]);
            }
            if empty > 0 {
                empty -= 1;
                return block;
            }
            let reach = random.pick(&[1, 2, 5, 6, 15, 16, 33, 63, 64, 64]);
            let filled = random.pick(&[5, 30, 100]);
            let most = random.pick(&[1, 3, kind.most]);
            for value in &mut block[1..reach] {
                if random.below(100) < filled {
                    *value = random.within(most);
                }
            }
            block
        };
        let stride = mcus * of_pixels.0;
        Component {
            sampling: if at == 0 { sampling } else { (1, 1) },
            stride,
            columns: (width * of_pixels.0).div_ceil(8 * across),
            lines: (height * of_pixels.1).div_ceil(8 * down),
            blocks: (0..stride * rows * of_pixels.1).map(block).collect(),
        }
    };
    let components = (0..count).map(&mut component).collect();
    // `decode` takes a hundred scans.
    let scans = loop {
        let scans = random_scans(random, count);
        if scans.len() <= 100 {
            break scans;
        }
    };
    File {
        width,
        height,
        mcus,
        rows,
        quantization,
        components,
        scans,
        overstepping: 0,
    }
}

#[test]
fn a_sound_progressive_file_has_the_pixels_of_decode() {
    if !has_kernels() {
        return;
    }
    let mut random = Random(11);
    for at in 0..100 {
        let bytes = random_file(&mut random, &ORDINARY).write(&mut random);
        for output in outputs() {
            let name = format!("file {at}");
            assert!(is_sound(&bytes, output, &name), "{name} {output:?}");
        }
    }
}

/// Values the 16-bit transform cannot take, and DC values that overflow.
#[test]
fn extreme_values_of_a_progressive_file_have_the_pixels_of_decode() {
    if !has_kernels() {
        return;
    }
    let mut random = Random(12);
    let mut sound = [0, 0];
    for at in 0..100 {
        let kind = Kind {
            most: random.pick(&[300, 1023]),
            most_dc: random.pick(&[4096, 65_536, 4_000_000]),
            quantizer: 255,
        };
        let bytes = random_file(&mut random, &kind).write(&mut random);
        let output = outputs().nth(random.below(8)).unwrap();
        sound[usize::from(is_sound(&bytes, output, &format!("file {at}")))] += 1;
    }
    assert!(sound[1] > 30, "{sound:?}");
}

/// A run past the end of a band is no more than the end of its block to `decode`.
#[test]
fn a_run_past_its_band_has_the_pixels_of_decode_or_is_left_to_it() {
    if !has_kernels() {
        return;
    }
    let mut random = Random(15);
    for at in 0..200 {
        let mut file = random_file(&mut random, &ORDINARY);
        file.overstepping = random.pick(&[1, 10, 100]);
        let output = outputs().nth(random.below(8)).unwrap();
        is_sound(&file.write(&mut random), output, &format!("file {at}"));
    }
}

/// `decode` takes a hundred scans: here one a coefficient, and some refined.
#[test]
fn a_progressive_file_has_as_many_scans_as_decode_takes() {
    if !has_kernels() {
        return;
    }
    let mut random = Random(16);
    let gray = |random: &mut Random| loop {
        let file = random_file(random, &ORDINARY);
        if file.components.len() == 1 {
            break file;
        }
    };
    for count in [99, 100, 101] {
        let mut file = gray(&mut random);
        let refined = 1..count - 63;
        let scan = |place: usize, high: Option<u32>, low| Scan {
            components: vec![0],
            band: place..place + 1,
            high,
            low,
        };
        let first = (0..64).map(|place| scan(place, None, u32::from(refined.contains(&place))));
        let second = refined.clone().map(|place| scan(place, Some(1), 0));
        file.scans = first.chain(second).collect();
        assert_eq!(file.scans.len(), count);
        let bytes = file.write(&mut random);
        for output in outputs() {
            assert_eq!(is_sound(&bytes, output, "many scans"), count <= 100);
        }
    }
}

/// A file without its last scan, or with two of its scans in the wrong order, is
/// one that `decode` makes the best of.
#[test]
fn an_incomplete_progressive_file_is_left_to_decode() {
    let mut random = Random(13);
    for at in 0..50 {
        let mut file = random_file(&mut random, &ORDINARY);
        let last = file.scans.pop().unwrap();
        if random.below(2) == 0 {
            file.scans.insert(0, last);
            // First scans may come in any order.
            if file.scans[0].high.is_none() {
                continue;
            }
        }
        if file.scans.is_empty() {
            continue;
        }
        let bytes = file.write(&mut random);
        for output in outputs() {
            assert!(
                !is_sound(&bytes, output, &format!("file {at}")),
                "file {at} {output:?}"
            );
        }
    }
}

#[test]
fn a_damaged_progressive_file_has_the_pixels_of_decode_or_is_left_to_it() {
    if !has_kernels() {
        return;
    }
    let mut random = Random(14);
    let (mut sound, mut windows) = (0, 0);
    for _ in 0..40 {
        let whole = random_file(&mut random, &ORDINARY).write(&mut random);
        let headers: Vec<_> = whole
            .windows(2)
            .enumerate()
            .filter(|(_, pair)| matches!(pair, [0xFF, 0xC4 | 0xDA]))
            .map(|(at, _)| at)
            .collect();
        for kind in 0..60 {
            let mut bytes = whole.clone();
            let at = match kind % 4 {
                0 => random.pick(&headers) + random.below(30),
                _ => headers[0] + random.below(bytes.len() - headers[0]),
            };
            let at = at.min(bytes.len() - 1);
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
    // And one in the last scan is not seen above it.
    assert!(windows > 20, "{windows}");
}
