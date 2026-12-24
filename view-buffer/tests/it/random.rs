//! Random numbers and Huffman codes for the tests that write files of their own.

/// Random numbers, the same ones every run.
pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let x = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    pub fn below(&mut self, end: usize) -> usize {
        (self.next() % end as u64) as usize
    }

    pub fn within(&mut self, most: i32) -> i32 {
        self.below(2 * most as usize + 1) as i32 - most
    }

    pub fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }

    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for at in (1..items.len()).rev() {
            items.swap(at, self.below(at + 1));
        }
    }

    /// The lengths of `count` codes that together are complete, the shortest
    /// first: about equal for a `skew` of 0, from 1 to `most` bits for one near
    /// 100.
    pub fn code_lengths(&mut self, count: usize, most: u8, skew: usize) -> Vec<u8> {
        // The leaves of a tree.
        let mut leaves = vec![0_u8];
        while leaves.len() < count {
            let splits: Vec<_> = (0..leaves.len()).filter(|&at| leaves[at] < most).collect();
            let deepest = splits.iter().copied().max_by_key(|&at| leaves[at]).unwrap();
            let shallowest = splits.iter().copied().min_by_key(|&at| leaves[at]).unwrap();
            // Every leaf left may have to be split all the way down.
            let room = leaves
                .iter()
                .map(|&leaf| (1_usize << (most - leaf)) - 1)
                .sum::<usize>();
            let deep = self.below(100) < skew && room > 4 * (count - leaves.len());
            let at = if deep { deepest } else { shallowest };
            leaves[at] += 1;
            leaves.push(leaves[at]);
        }
        leaves.sort_unstable();
        leaves
    }
}
