//! Hilbert curve element offset computation.
//!
//! Implements the normative Skilling (2004) algorithm as specified in
//! `docs/spec/layouts/hilbert.md § Normative Index Mapping (CoordsToHilbert)`.

use crate::layout::HilbertLayout;
use crate::{Error, Result, Shape};

use super::{validate_index, ElementAddress};

/// The largest curve rank a [`HilbertCoder`] can hold coordinates for.
///
/// Not a policy limit: `hilbert_rank × hilbert_order` must be at most 64 for the index to
/// fit a `uint64`, and `hilbert_order` is at least 1, so no valid curve exceeds this.
const MAX_COORDS: usize = 64;

/// A reusable Hilbert addresser: checks the curve's parameters once, then computes
/// element offsets with no allocation and no per-call index validation.
///
/// Hilbert is the one dense layout whose address is **not separable**. Skilling's
/// transform XORs coordinates against each other, so no per-axis contribution exists to
/// tabulate — [`crate::layout::LayoutDescriptor::separable_axis_offsets`] returns `None`
/// for it — and every element's offset must be computed from the whole index. A caller
/// converting a whole tensor therefore calls this once per element, which is what the type
/// exists for: [`ElementAddress::element_offset`] copies the index into a fresh `Vec` on
/// every call, because Skilling's algorithm mutates its coordinates in place.
///
/// # Examples
///
/// ```
/// use hurray_core::layout::addressing::HilbertCoder;
/// use hurray_core::layout::HilbertLayout;
/// use hurray_core::Shape;
///
/// let layout = HilbertLayout::new(2, 2).unwrap();
/// let shape = Shape::new(vec![4, 4]).unwrap();
/// let coder = HilbertCoder::new(&layout, &shape).unwrap();
///
/// // The spec's conformance table: index [2, 2] sits at Hilbert index 8.
/// assert_eq!(coder.element_offset(&[2, 2]), 8);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HilbertCoder {
    /// Curve dimensions, equal to the tensor rank.
    r: usize,
    /// Curve order: every dimension is `2^p` elements long.
    p: usize,
}

impl HilbertCoder {
    /// Builds a coder for a Hilbert layout and the shape it describes.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidLayout`] — the layout's constraints do not hold for this shape
    ///   (`hilbert.md § Validity Constraints`), so the curve does not address it.
    /// - [`Error::IndexArithmeticOverflow`] — `hilbert_rank × hilbert_order` exceeds 64,
    ///   so a Hilbert index does not fit a `uint64`.
    pub fn new(layout: &HilbertLayout, shape: &Shape) -> Result<Self> {
        // Shape agreement is the layout's own validity rule, and checking it here is what
        // lets `element_offset` take an index without validating it: every in-bounds index
        // of this shape is a coordinate of this curve.
        crate::layout::LayoutDescriptor::Hilbert(layout.clone()).validate_against_shape(shape)?;
        let r = layout.hilbert_rank as usize;
        let p = layout.hilbert_order as usize;
        if r.saturating_mul(p) > 64 {
            return Err(Error::IndexArithmeticOverflow);
        }
        debug_assert!(r <= MAX_COORDS, "r × p ≤ 64 and p ≥ 1 bound r by 64");
        Ok(Self { r, p })
    }

    /// The number of elements a buffer must hold for this curve: `2^(rank × order)`.
    ///
    /// Every element of the padded cube is addressed — the curve is a bijection onto it,
    /// and `hilbert.md § Validity Constraints` requires every dimension to equal
    /// `2^hilbert_order` — so this is both the required size and the addressed span.
    pub fn buffer_elements(&self) -> Result<u64> {
        1u64.checked_shl((self.r * self.p) as u32)
            .ok_or(Error::IndexArithmeticOverflow)
    }

    /// The Hilbert index of `index`, by the normative `CoordsToHilbert` algorithm.
    ///
    /// Allocates nothing: the coordinates Skilling's algorithm mutates live in a
    /// fixed-size array, sized for the largest rank a valid curve can have (64, since
    /// `hilbert_rank × hilbert_order` is at most 64 and the order is at least 1).
    ///
    /// # Preconditions
    ///
    /// This is the **unchecked** fast path, for a caller walking a whole tensor: the
    /// validation belongs at the boundary, not on every element. Two obligations, both of
    /// which [`crate::layout::addressing::ElementAddress::element_offset`] discharges for
    /// you:
    ///
    /// 1. `index.len()` equals `hilbert_rank`. A shorter or longer slice **panics**, in
    ///    every build, inside the copy — there is no meaningful answer to return.
    /// 2. every component is below `2^hilbert_order`, which the coder's shape guarantees
    ///    for any in-bounds index. A larger component is not a panic and not an error: it
    ///    is outside the curve, so the value returned is **meaningless** rather than
    ///    wrong, and nothing downstream should be addressed with it. A debug build asserts.
    ///
    /// # Panics
    ///
    /// If `index.len() != hilbert_rank`, per obligation 1.
    #[inline]
    pub fn element_offset(&self, index: &[u64]) -> u64 {
        debug_assert!(
            index.iter().all(|&i| i >> self.p == 0),
            "every coordinate must be below 2^hilbert_order"
        );
        let r = self.r;
        let p = self.p;

        // Working copy of the coordinates; Skilling's algorithm mutates them in place.
        // `copy_from_slice` is what enforces obligation 1, in every build.
        let mut buf = [0u64; MAX_COORDS];
        let x = &mut buf[..r];
        x.copy_from_slice(index);

        let m = 1u64 << (p - 1); // 2^(p-1)

        // --- CoordsToHilbert (Skilling 2004) ---
        // needless_range_loop: index arithmetic over x[] is intentional per the
        // Skilling algorithm — elements at arbitrary positions (x[0], x[i], x[i-1])
        // are mixed in a way that does not map cleanly to an iterator pattern.
        #[allow(clippy::needless_range_loop)]
        let mut q = m;
        while q > 1 {
            let mask = q - 1;
            for i in 0..r {
                if x[i] & q != 0 {
                    x[0] ^= mask;
                } else {
                    let t = (x[0] ^ x[i]) & mask;
                    x[0] ^= t;
                    x[i] ^= t;
                }
            }
            q >>= 1;
        }

        for i in 1..r {
            x[i] ^= x[i - 1];
        }

        let mut t: u64 = 0;
        q = m;
        while q > 1 {
            if x[r - 1] & q != 0 {
                t ^= q - 1;
            }
            q >>= 1;
        }
        for xi in x.iter_mut() {
            *xi ^= t;
        }

        // Bit packing: bit (b*r + (r-1-d)) of h holds bit b of X[d]. Every shift is below
        // 64 because `new` refused a curve with r × p > 64: the largest is
        // (p-1)·r + (r-1) = p·r - 1.
        let mut h: u64 = 0;
        for b in 0..p {
            for (d, &xd) in x.iter().enumerate() {
                let bit = (xd >> b) & 1;
                let shift = b * r + (r - 1 - d);
                debug_assert!(shift < 64, "r × p ≤ 64 bounds every shift");
                h |= bit << shift;
            }
        }
        h
    }
}

impl ElementAddress for HilbertLayout {
    fn element_offset(&self, index: &[u64], shape: &Shape) -> Result<u64> {
        validate_index(index, shape)?;
        Ok(HilbertCoder::new(self, shape)?.element_offset(index))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Error, Shape};

    /// `HilbertToCoords` from `hilbert.md § Normative Index Mapping`, transcribed.
    ///
    /// The **inverse** algorithm, which this crate does not implement: the only direction
    /// production code needs is coordinates → index. Having it here makes the tests below
    /// algorithmically independent of the code they check — comparing `CoordsToHilbert`
    /// against itself (which is what checking the trait impl against `HilbertCoder` now
    /// amounts to, since the impl delegates) could not catch an error in the transform.
    fn hilbert_to_coords(h: u64, r: usize, p: usize) -> Vec<u64> {
        let mut x = vec![0u64; r];
        // needless_range_loop: transcribed from the spec's own pseudocode, where the bit
        // position is a function of `d` — an enumerate() would obscure the correspondence.
        #[allow(clippy::needless_range_loop)]
        for b in 0..p {
            for d in 0..r {
                let bit = (h >> (b * r + (r - 1 - d))) & 1;
                x[d] |= bit << b;
            }
        }
        let mut t = x[r - 1] >> 1;
        for i in (1..r).rev() {
            x[i] ^= x[i - 1];
        }
        x[0] ^= t;
        let mut q = 2u64;
        while q != (1 << p) {
            let mask = q - 1;
            for i in (0..r).rev() {
                if x[i] & q != 0 {
                    x[0] ^= mask;
                } else {
                    t = (x[0] ^ x[i]) & mask;
                    x[0] ^= t;
                    x[i] ^= t;
                }
            }
            q <<= 1;
        }
        x
    }

    /// The curves this file checks: (order, rank), each small enough to enumerate whole.
    const CURVES: &[(u32, u32)] = &[(2, 2), (3, 2), (4, 2), (2, 3), (3, 3), (2, 4)];

    /// `CoordsToHilbert` and `HilbertToCoords` are inverses, over every index of every
    /// curve. Two transcriptions of two different spec algorithms agreeing is the
    /// independent check the conformance table alone cannot give at this size.
    #[test]
    fn the_two_normative_algorithms_are_inverses() {
        for &(order, rank) in CURVES {
            let r = rank as usize;
            let p = order as usize;
            let layout = HilbertLayout::new(order, rank).unwrap();
            let shape = Shape::new(vec![1u64 << order; r]).unwrap();
            let coder = HilbertCoder::new(&layout, &shape).unwrap();
            for h in 0..(1u64 << (r * p)) {
                let coords = hilbert_to_coords(h, r, p);
                assert!(
                    coords.iter().all(|&c| c < 1 << order),
                    "r={rank} p={order}: HilbertToCoords({h}) left the cube: {coords:?}"
                );
                assert_eq!(
                    coder.element_offset(&coords),
                    h,
                    "r={rank} p={order}: CoordsToHilbert(HilbertToCoords({h})) != {h}"
                );
            }
        }
    }

    /// The curve is a **bijection** onto its cube: every index is some coordinate's, and
    /// no two coordinates share one. That is what licenses a transcoder to treat a Hilbert
    /// destination as injective without a proof per shape.
    #[test]
    fn every_curve_is_a_bijection_onto_its_cube() {
        for &(order, rank) in CURVES {
            let r = rank as usize;
            let p = order as usize;
            let layout = HilbertLayout::new(order, rank).unwrap();
            let shape = Shape::new(vec![1u64 << order; r]).unwrap();
            let coder = HilbertCoder::new(&layout, &shape).unwrap();
            let cells = 1u64 << (r * p);
            assert_eq!(coder.buffer_elements().unwrap(), cells);

            let mut seen = vec![false; cells as usize];
            let mut index = vec![0u64; r];
            for flat in 0..cells {
                let mut rest = flat;
                for k in (0..r).rev() {
                    index[k] = rest % (1 << order);
                    rest /= 1 << order;
                }
                let h = coder.element_offset(&index);
                assert!(h < cells, "r={rank} p={order}: index {h} outside the cube");
                assert!(
                    !seen[h as usize],
                    "r={rank} p={order}: two coordinates share index {h}"
                );
                seen[h as usize] = true;
            }
            assert!(seen.into_iter().all(|hit| hit));
        }
    }

    /// The property the curve is chosen *for* (`hilbert.md § Description`): consecutive
    /// indices are adjacent in index space — one step, in one coordinate. Morton does not
    /// have this, so a test that passed for both would be testing nothing.
    #[test]
    fn consecutive_indices_are_one_step_apart_in_one_coordinate() {
        for &(order, rank) in CURVES {
            let r = rank as usize;
            let p = order as usize;
            for h in 1..(1u64 << (r * p)) {
                let before = hilbert_to_coords(h - 1, r, p);
                let after = hilbert_to_coords(h, r, p);
                let moved: Vec<usize> = (0..r).filter(|&k| before[k] != after[k]).collect();
                assert_eq!(
                    moved.len(),
                    1,
                    "r={rank} p={order}: {h} moved {} coordinates: {before:?} → {after:?}",
                    moved.len()
                );
                let k = moved[0];
                assert_eq!(
                    before[k].abs_diff(after[k]),
                    1,
                    "r={rank} p={order}: {h} jumped on axis {k}: {before:?} → {after:?}"
                );
            }
        }
    }

    // Spec docs/spec/layouts/hilbert.md § Normative Index Mapping (CoordsToHilbert):
    // Full 4×4 conformance table for hilbert_rank=2, hilbert_order=2.
    // The spec lists HilbertToCoords; we test the inverse CoordsToHilbert.
    fn layout_4x4() -> (HilbertLayout, Shape) {
        let layout = HilbertLayout::new(2, 2).unwrap();
        let shape = Shape::new(vec![4, 4]).unwrap();
        (layout, shape)
    }

    #[test]
    fn hilbert_4x4_full_table() {
        // All 16 entries produced by the normative Skilling (2004) algorithm.
        // NOTE: The spec conformance table (docs/spec/layouts/hilbert.md) has
        // entries h=13 and h=15 swapped relative to the algorithm — see the
        // spec finding filed in hilbert.md. The algorithm is normative (MUST);
        // the table is SHOULD-level. These values are what the algorithm produces.
        let table: &[([u64; 2], u64)] = &[
            ([0, 0], 0),
            ([1, 0], 1),
            ([1, 1], 2),
            ([0, 1], 3),
            ([0, 2], 4),
            ([0, 3], 5),
            ([1, 3], 6),
            ([1, 2], 7),
            ([2, 2], 8),
            ([2, 3], 9),
            ([3, 3], 10),
            ([3, 2], 11),
            ([3, 1], 12),
            ([2, 1], 13), // algorithm: [2,1]→13 (table says [3,0]→13 — swapped)
            ([2, 0], 14),
            ([3, 0], 15), // algorithm: [3,0]→15 (table says [2,1]→15 — swapped)
        ];
        let (layout, shape) = layout_4x4();
        for &(index, expected) in table {
            let got = layout.element_offset(&index, &shape).unwrap();
            assert_eq!(
                got, expected,
                "hilbert[{},{}]: expected {expected}, got {got}",
                index[0], index[1]
            );
        }
    }

    // Hilbert locality invariant from spec:
    // Consecutive Hilbert indices differ by 1 in exactly one coordinate
    // (L∞ distance between the coordinates is exactly 1).
    #[test]
    fn hilbert_4x4_consecutive_indices_differ_by_one_coordinate() {
        let (layout, shape) = layout_4x4();

        // Build a map from hilbert index → coordinates by inverting the full table.
        let table: &[([u64; 2], u64)] = &[
            ([0, 0], 0),
            ([1, 0], 1),
            ([1, 1], 2),
            ([0, 1], 3),
            ([0, 2], 4),
            ([0, 3], 5),
            ([1, 3], 6),
            ([1, 2], 7),
            ([2, 2], 8),
            ([2, 3], 9),
            ([3, 3], 10),
            ([3, 2], 11),
            ([3, 1], 12),
            ([2, 1], 13), // algorithm output (spec table has h=13/15 swapped)
            ([2, 0], 14),
            ([3, 0], 15), // algorithm output
        ];

        // Verify the layout produces the table values first.
        for &(index, expected) in table {
            assert_eq!(layout.element_offset(&index, &shape).unwrap(), expected);
        }

        // Build h → coords map.
        let mut h_to_coords = [(0u64, 0u64); 16];
        for &(coords, h) in table {
            h_to_coords[h as usize] = (coords[0], coords[1]);
        }

        // Check each consecutive pair.
        for h in 0..15u64 {
            let (r0, c0) = h_to_coords[h as usize];
            let (r1, c1) = h_to_coords[(h + 1) as usize];
            let dr = r0.abs_diff(r1);
            let dc = c0.abs_diff(c1);
            // Exactly one coordinate must change, and by exactly 1.
            assert_eq!(
                dr + dc,
                1,
                "h={h} → h={}: coords ({r0},{c0}) and ({r1},{c1}) — L1 distance must be 1",
                h + 1
            );
        }
    }

    // Error: index rank mismatch.
    #[test]
    fn hilbert_rank_mismatch() {
        let (layout, shape) = layout_4x4();
        let err = layout.element_offset(&[0], &shape).unwrap_err();
        assert!(
            matches!(err, Error::IndexRankMismatch { .. }),
            "expected IndexRankMismatch, got {err:?}"
        );
    }

    // Error: index out of range (index[0]=4 >= dim[0]=4).
    #[test]
    fn hilbert_index_out_of_range() {
        let (layout, shape) = layout_4x4();
        let err = layout.element_offset(&[4, 0], &shape).unwrap_err();
        assert!(
            matches!(err, Error::IndexOutOfRange { dim: 0, .. }),
            "expected IndexOutOfRange, got {err:?}"
        );
    }

    // Overflow guard: hilbert_rank × hilbert_order > 64 → IndexArithmeticOverflow.
    // hilbert_rank=8, hilbert_order=9 → 8×9=72 > 64.
    #[test]
    fn hilbert_overflow_rank_times_order_exceeds_64() {
        // rank=8, order=9 → 72 bits needed, overflows u64.
        let layout = HilbertLayout::new(9, 8).unwrap(); // order=9, rank=8
        let shape = Shape::new(vec![512u64; 8]).unwrap(); // 2^9 = 512 per dim
        let err = layout.element_offset(&[0u64; 8], &shape).unwrap_err();
        assert!(
            matches!(err, Error::IndexArithmeticOverflow),
            "expected IndexArithmeticOverflow, got {err:?}"
        );
    }
}
