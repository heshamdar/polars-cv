//! Perceptual hashing operations.
//!
//! This module provides perceptual image hashing using various algorithms:
//! - Average Hash (aHash): Fastest, least robust
//! - Difference Hash (dHash): Gradient-based, good balance
//! - Perceptual Hash (pHash): DCT-based, most robust to transformations
//! - Blockhash: Block-based, good for cropped images
//!
//! The output is a fixed-length binary hash (as u8 bytes) that can be
//! compared using Hamming distance to determine image similarity.

use crate::core::buffer::ViewBuffer;
use crate::core::dtype::{DType, DTypeCategory, OutputDTypeRule};
use crate::ops::shape_rule::{OpShape, Sym};
use crate::ops::spatial_rule::{Refusal, SpatialDependency};
use crate::ops::traits::{IdentityRule, MemoryEffect, Op};
use crate::ops::validation::ValidationError;

use crate::mode::{Exec, Mode};
use polars_cv_macros::{Ops, Resolve};

/// Perceptual hash algorithm selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HashAlgorithm {
    /// Average Hash (aHash) - fastest, least robust.
    /// Computes average pixel value and compares each pixel to the mean.
    Average,

    /// Difference Hash (dHash) - gradient-based.
    /// Compares adjacent pixels for gradient direction.
    Difference,

    /// Perceptual Hash (pHash) - DCT-based, most robust.
    /// Uses Discrete Cosine Transform for frequency analysis.
    /// Best for detecting similar images under resize/compression.
    #[default]
    Perceptual,

    /// Blockhash.io algorithm - block-based.
    /// Divides image into blocks and compares block averages.
    /// More robust to cropping than other algorithms.
    Blockhash,
}

crate::naming::named_variants!(HashAlgorithm: "Perceptual hash algorithm selection.\n\nDifferent algorithms trade off speed vs robustness to transformations:\n- AVERAGE: Fastest, least robust. Good for exact/near-exact matches.\n- DIFFERENCE: Gradient-based, good balance of speed and robustness.\n- PERCEPTUAL: DCT-based, most robust to resize/compression. Recommended default.\n- BLOCKHASH: Block-based, good resistance to cropping." {
    "average" => Average,
    "difference" => Difference,
    "perceptual" => Perceptual,
    "blockhash" => Blockhash,
});

/// Compute a perceptual hash fingerprint.
///
/// Example:
///     >>> Pipeline().source("image_bytes").perceptual_hash()
#[derive(Debug, Clone, PartialEq, Ops, Resolve)]
#[op(name = "perceptual_hash", sample = {"algorithm": "average", "hash_size": 64})]
pub struct PerceptualHashOp<M: Mode = Exec> {
    /// "perceptual" (pHash), "average" (aHash), "difference" (dHash).
    #[param(default = "perceptual")]
    pub algorithm: M::L<HashAlgorithm>,
    /// Number of bits in the hash: the square of a power-of-two side of at
    /// least 4 (16, 64, 256, 1024, ...), each algorithm hashing a side x side
    /// grid into side² / 8 bytes. It fixes the output vector length, so it
    /// is literal-only.
    #[param(default = 64)]
    pub hash_size: M::L<u32>,
}

impl<M: Mode> PerceptualHashOp<M> {
    /// The sizes every algorithm can produce exactly: a `side x side` grid,
    /// one bit per cell, with `side` a power of two of at least 4 so the bits
    /// fill whole bytes (`hash_size / 8` of them, the declared shape). A side
    /// of 2 is 4 bits (half a byte), and a size that is not a square
    /// (32, 512) was hashed on a smaller grid than it named.
    pub fn check(&self) -> Result<(), String> {
        let hash_size = M::lit(&self.hash_size);
        let side = hash_size.isqrt();
        if side * side != hash_size || side < 4 || !side.is_power_of_two() {
            return Err(format!(
                "perceptual_hash: hash_size must be the square of a power of two of \
                 at least 4 (16, 64, 256, 1024, ...), got {hash_size}"
            ));
        }
        Ok(())
    }

    /// Output is always a 1D array of hash bytes.
    pub fn shape(&self) -> OpShape {
        OpShape::Fixed(vec![Sym::Known((M::lit(&self.hash_size) / 8) as usize)])
    }
}

impl PerceptualHashOp {
    /// Create a new perceptual hash operation with the given algorithm.
    ///
    /// Uses default hash size of 64 bits.
    pub fn new(algorithm: HashAlgorithm) -> Self {
        Self {
            algorithm,
            hash_size: 64,
        }
    }

    /// Create a new perceptual hash operation with default algorithm (pHash).
    pub fn phash() -> Self {
        Self::new(HashAlgorithm::Perceptual)
    }

    /// Set the hash size in bits.
    ///
    /// Must be a power of 2 (64, 128, 256, etc.).
    /// Larger hash sizes provide more precision but require more storage.
    pub fn with_hash_size(mut self, bits: u32) -> Self {
        self.hash_size = bits;
        self
    }

    /// Get the number of bytes in the output hash.
    pub fn hash_bytes(&self) -> usize {
        (self.hash_size / 8) as usize
    }

    /// Execute the perceptual hash operation on a buffer.
    ///
    /// The buffer should be an image in [H, W, C] or [H, W] format.
    /// Returns a 1D u8 buffer containing the hash bytes.
    pub fn execute(&self, buffer: &ViewBuffer) -> ViewBuffer {
        use crate::interop::image::ImageAdapter;
        use image_hasher::{BitOrder, HashAlg, HasherConfig};

        // The hash grid's side: 64 bits is an 8x8 grid.
        let hash_width = (self.hash_size as f64).sqrt() as u32;
        let n_bytes = self.hash_bytes();

        let hash_bytes = match self.algorithm {
            HashAlgorithm::Perceptual => {
                crate::kernels::phash::phash(buffer, hash_width as usize, n_bytes)
            }
            // Of no pixels, zeros: `image_hasher` reads a column all the same.
            HashAlgorithm::Blockhash if buffer.shape()[..2].contains(&0) => vec![0; n_bytes],
            alg @ (HashAlgorithm::Average
            | HashAlgorithm::Difference
            | HashAlgorithm::Blockhash) => {
                let dynamic_image = ImageAdapter::to_dynamic_image(buffer)
                    .expect("Failed to convert buffer to image for hashing");
                // image_hasher: Mean is aHash, Gradient dHash.
                let hash_alg = match alg {
                    HashAlgorithm::Average => HashAlg::Mean,
                    HashAlgorithm::Difference => HashAlg::Gradient,
                    HashAlgorithm::Blockhash => HashAlg::Blockhash,
                    HashAlgorithm::Perceptual => unreachable!(),
                };
                // Most significant bit first, row-major, as `phash` packs
                // its bits: one column type, one bit order (image_hasher's
                // default is least significant first).
                HasherConfig::new()
                    .hash_alg(hash_alg)
                    .bit_order(BitOrder::MsbFirst)
                    .hash_size(hash_width, hash_width)
                    .to_hasher()
                    .hash_image(&dynamic_image)
                    .as_bytes()
                    .to_vec()
            }
        };

        let len = hash_bytes.len();
        ViewBuffer::from_vec(hash_bytes).reshape(vec![len])
    }
}

impl Default for PerceptualHashOp {
    fn default() -> Self {
        Self::phash()
    }
}

#[deny(clippy::wildcard_enum_match_arm)]
impl<M: Mode> Op for PerceptualHashOp<M> {
    fn name(&self) -> &'static str {
        "PerceptualHash"
    }

    fn shape(&self) -> OpShape {
        PerceptualHashOp::shape(self)
    }

    fn memory_effect(&self) -> MemoryEffect {
        // Hashing requires the full image to be loaded
        MemoryEffect::RequiresContiguous
    }

    fn identity_rule(&self) -> IdentityRule {
        // Computes / combines / reduces — never a removable no-op.
        IdentityRule::Never
    }

    fn is_spatial_window(&self) -> bool {
        false // A perceptual hash is not an H/W crop window.
    }

    fn spatial_dependency(&self) -> SpatialDependency {
        // The hash is a global fingerprint of the whole image (downscale + DCT).
        SpatialDependency::Global
    }

    fn refusal(&self) -> Refusal {
        // Nothing is claimed: no window moves across a hash.
        Refusal::OnContent
    }

    fn infer_strides(
        &self,
        _input_shape: &[usize],
        _input_strides: &[isize],
    ) -> Option<Vec<isize>> {
        // Output is always contiguous
        None
    }

    fn validate(
        &self,
        input_shapes: &[&[crate::ops::Dim]],
        _input_dtypes: &[crate::PlannedDType],
    ) -> Result<(), ValidationError> {
        // Validate input is an image-like shape
        let shape = input_shapes[0];
        let show = crate::ops::shape_rule::show_dims(shape);
        if shape.len() < 2 || shape.len() > 3 {
            return Err(ValidationError::InvalidParameter {
                param: "input_shape".to_string(),
                reason: format!("Expected 2D or 3D image shape [H, W] or [H, W, C], got {show}"),
            });
        }

        // An unknown channel count is checked per row.
        let is_image = |c| (1..=4).contains(&c);
        if shape.len() == 3 && !shape[2].known().is_none_or(is_image) {
            return Err(ValidationError::InvalidParameter {
                param: "input_shape".to_string(),
                reason: format!("1 to 4 channels can be hashed as an image, got {show}"),
            });
        }

        // `hash_size` is `check`'s: it refuses every size no algorithm can
        // produce exactly.
        Ok(())
    }

    fn accepted_input_dtypes(&self) -> DTypeCategory {
        // Accept any numeric input - will be converted to U8 for image processing
        DTypeCategory::Numeric
    }

    fn working_dtype(&self) -> Option<DType> {
        // Internally works with U8 (image format)
        Some(DType::U8)
    }

    fn output_dtype_rule(&self) -> OutputDTypeRule {
        // Hash is always U8 bytes
        OutputDTypeRule::Fixed(DType::U8)
    }
}

/// Applies a perceptual hash operation to a buffer.
///
/// Perceptual hashing requires the buffer to be in image format.
/// The output is a 1D u8 buffer containing the hash bytes.
pub fn apply_perceptual_hash(buf: ViewBuffer, op: PerceptualHashOp) -> ViewBuffer {
    // Convert to U8 if needed (perceptual hash expects image format)
    let work_buf = crate::kernels::pixel::convert_to_u8_for_image(buf);

    // Execute the perceptual hash operation
    op.execute(&work_buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_image(width: usize, height: usize, seed: u8) -> ViewBuffer {
        // Create a simple test image with a pattern
        let mut data = Vec::with_capacity(width * height * 3);
        for y in 0..height {
            for x in 0..width {
                // Create a gradient pattern
                let r = ((x + seed as usize) % 256) as u8;
                let g = ((y + seed as usize) % 256) as u8;
                let b = (((x + y) + seed as usize) % 256) as u8;
                data.push(r);
                data.push(g);
                data.push(b);
            }
        }
        ViewBuffer::from_vec(data).reshape(vec![height, width, 3])
    }

    /// A flat image has energy only at DC, so only the first bit (the DC
    /// coefficient, row-major first, most significant) is above the median.
    /// With rows or columns but no pixel, a blockhash is zeros.
    #[test]
    fn a_blockhash_of_no_pixels_is_zeros() {
        for shape in [[5, 0, 3], [0, 5, 3], [0, 0, 1]] {
            let empty = ViewBuffer::from_vec_with_shape(Vec::<u8>::new(), shape.to_vec());
            let hash = PerceptualHashOp::new(HashAlgorithm::Blockhash).execute(&empty);
            assert_eq!(hash.as_slice::<u8>(), [0; 8], "{shape:?}");
        }
    }

    #[test]
    fn phash_of_a_flat_image_sets_only_the_dc_bit() {
        let buf = ViewBuffer::from_vec(vec![90u8; 50 * 40 * 3]).reshape(vec![50, 40, 3]);
        let out = PerceptualHashOp::phash().execute(&buf);
        let mut expected = vec![0u8; 8];
        expected[0] = 0x80;
        assert_eq!(out.as_slice::<u8>(), expected.as_slice());
    }

    /// Every algorithm packs its bits row-major, most significant first, as
    /// pHash does: a left-bright, right-dark image sets the left half of each
    /// row, which is the high nibble of each byte (0xF0), never the low one.
    #[test]
    fn every_algorithm_packs_bits_msb_first() {
        let (h, w) = (64usize, 64usize);
        let data: Vec<u8> = (0..h * w * 3)
            .map(|i| if (i / 3) % w < w / 2 { 220 } else { 20 })
            .collect();
        let buf = ViewBuffer::from_vec(data).reshape(vec![h, w, 3]);
        for alg in [HashAlgorithm::Average, HashAlgorithm::Blockhash] {
            let out = PerceptualHashOp::new(alg).execute(&buf);
            assert_eq!(out.as_slice::<u8>(), &[0xF0u8; 8], "{alg:?}");
        }
    }

    /// Two unrelated patterns differ in about half their bits, the property
    /// the mean-threshold version lost.
    #[test]
    fn phash_separates_unrelated_patterns() {
        let a = create_test_image(96, 64, 3);
        let blocks: Vec<u8> = (0..64 * 96)
            .flat_map(|i| {
                let (y, x) = (i / 96, i % 96);
                let v = if (y / 16 + x / 24) % 2 == 0 {
                    220u8
                } else {
                    30
                };
                [v, v, v]
            })
            .collect();
        let b = ViewBuffer::from_vec(blocks).reshape(vec![64, 96, 3]);
        let ha = PerceptualHashOp::phash().execute(&a);
        let hb = PerceptualHashOp::phash().execute(&b);
        let bits: u32 = ha
            .as_slice::<u8>()
            .iter()
            .zip(hb.as_slice::<u8>())
            .map(|(x, y)| (x ^ y).count_ones())
            .sum();
        assert!(bits >= 16, "{bits} differing bits");
    }

    #[test]
    fn test_phash_output_shape() {
        let img = create_test_image(64, 64, 0);
        let op = PerceptualHashOp::new(HashAlgorithm::Perceptual);
        let hash = op.execute(&img);

        // Default 64-bit hash = 8 bytes
        assert_eq!(hash.shape(), &[8]);
        assert_eq!(hash.dtype(), DType::U8);
    }

    #[test]
    fn test_ahash_output_shape() {
        let img = create_test_image(64, 64, 0);
        let op = PerceptualHashOp::new(HashAlgorithm::Average);
        let hash = op.execute(&img);

        assert_eq!(hash.shape(), &[8]);
        assert_eq!(hash.dtype(), DType::U8);
    }

    #[test]
    fn test_dhash_output_shape() {
        let img = create_test_image(64, 64, 0);
        let op = PerceptualHashOp::new(HashAlgorithm::Difference);
        let hash = op.execute(&img);

        assert_eq!(hash.shape(), &[8]);
        assert_eq!(hash.dtype(), DType::U8);
    }

    #[test]
    fn test_blockhash_output_shape() {
        let img = create_test_image(64, 64, 0);
        let op = PerceptualHashOp::new(HashAlgorithm::Blockhash);
        let hash = op.execute(&img);

        assert_eq!(hash.shape(), &[8]);
        assert_eq!(hash.dtype(), DType::U8);
    }

    #[test]
    fn test_same_image_same_hash() {
        let img = create_test_image(64, 64, 42);
        let op = PerceptualHashOp::phash();

        let hash1 = op.execute(&img);
        let hash2 = op.execute(&img);

        let bytes1 = hash1.as_slice::<u8>();
        let bytes2 = hash2.as_slice::<u8>();

        assert_eq!(bytes1, bytes2, "Same image should produce same hash");
    }

    #[test]
    fn test_different_images_different_hash() {
        // Create two fundamentally different images
        // img1: bright gradient
        let img1 = create_test_image(64, 64, 0);

        // img2: completely different - dark with inverted pattern
        let mut data2 = Vec::with_capacity(64 * 64 * 3);
        for y in 0..64 {
            for x in 0..64 {
                // Create an inverted and shifted pattern
                let r = 255 - ((x * 4) % 256) as u8;
                let g = 255 - ((y * 4) % 256) as u8;
                let b = ((x * y) % 256) as u8;
                data2.push(r);
                data2.push(g);
                data2.push(b);
            }
        }
        let img2 = ViewBuffer::from_vec(data2).reshape(vec![64, 64, 3]);

        let op = PerceptualHashOp::phash();
        let hash1 = op.execute(&img1);
        let hash2 = op.execute(&img2);

        let bytes1 = hash1.as_slice::<u8>();
        let bytes2 = hash2.as_slice::<u8>();

        // At least some bytes should differ
        assert_ne!(
            bytes1, bytes2,
            "Different images should produce different hashes"
        );
    }

    #[test]
    fn check_admits_exactly_the_sizes_every_algorithm_produces() {
        // Under 1100: the squares of powers of two from 4 up. 4 (a 2 x 2 grid)
        // is half a byte; 32 and 512 are not squares; 100 is not a power
        // of two's square.
        let admitted: Vec<u32> = (0..1100)
            .filter(|&n| {
                PerceptualHashOp::new(HashAlgorithm::Perceptual)
                    .with_hash_size(n)
                    .check()
                    .is_ok()
            })
            .collect();
        assert_eq!(admitted, vec![16, 64, 256, 1024]);
    }

    #[test]
    fn every_admitted_size_hashes_to_its_declared_length() {
        // The declared shape is what the planner publishes; the hash is what
        // a row gets. A size the kernel could not produce exactly (4 panicked,
        // 512 gave 61 of 64 bytes) is what `check` now refuses.
        let image = create_test_image(64, 64, 3);
        for algorithm in [
            HashAlgorithm::Perceptual,
            HashAlgorithm::Average,
            HashAlgorithm::Difference,
            HashAlgorithm::Blockhash,
        ] {
            for size in [16, 64, 256, 1024] {
                let op = PerceptualHashOp::new(algorithm).with_hash_size(size);
                assert!(op.check().is_ok());
                let declared = op.shape().concrete(&[&[64, 64, 3]]);
                let produced = op.execute(&image).shape().to_vec();
                assert_eq!(Some(produced), declared, "{algorithm:?} at {size} bits");
            }
        }
    }

    #[test]
    fn test_shape() {
        let op = PerceptualHashOp::new(HashAlgorithm::Perceptual).with_hash_size(64);
        let shape = op.shape().concrete(&[&[256, 256, 3]]);
        assert_eq!(shape, Some(vec![8])); // 64 bits = 8 bytes

        let op_large = PerceptualHashOp::new(HashAlgorithm::Perceptual).with_hash_size(256);
        let shape_large = op_large.shape().concrete(&[&[256, 256, 3]]);
        assert_eq!(shape_large, Some(vec![32])); // 256 bits = 32 bytes
    }
}
