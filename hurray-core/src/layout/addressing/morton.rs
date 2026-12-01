//! Morton (Z-order curve) element offset computation.
//!
//! Spec: docs/spec/layouts/morton.md § Morton Index Computation

use crate::layout::MortonLayout;
use crate::{Error, Result, Shape};

use super::{validate_index, ElementAddress};

impl ElementAddress for MortonLayout {
    fn element_offset(&self, index: &[u64], shape: &Shape) -> Result<u64> {
        validate_index(index, shape)?;
        if self.morton_bits.len() != shape.rank() {
            return Err(Error::IndexRankMismatch {
                index_rank: self.morton_bits.len(),
                shape_rank: shape.rank(),
            });
        }

        let rank = index.len();
        let total_bits: u32 = self.morton_bits.iter().sum();
        if total_bits > 64 {
            return Err(Error::IndexArithmeticOverflow);
        }

        let max_bits = self.morton_bits.iter().copied().max().unwrap_or(0);
        let mut morton_code: u64 = 0;

        // Bit interleaving: for each bit position b and dimension d, place bit b
        // of index[d] at output position b*rank+d. Round-robin LSB-first per spec.
        for b in 0..max_bits {
            for (d, (&idx_val, &bits_for_dim)) in
                index.iter().zip(self.morton_bits.iter()).enumerate()
            {
                if b < bits_for_dim {
                    let bit = (idx_val >> b) & 1;
                    let shift = b * rank as u32 + d as u32;
                    if shift >= 64 {
                        return Err(Error::IndexArithmeticOverflow);
                    }
                    morton_code |= bit << shift;
                }
            }
        }
        Ok(morton_code)
    }
}

/// The per-axis element-offset contributions of a Morton layout.
///
/// Morton addressing is **separable**: `morton.md § Morton Index Computation` sends bit
/// `b` of dimension `d` to code bit `b × rank + d`, so each dimension owns a disjoint set
/// of code bits and the interleaved code is the *sum* of per-dimension contributions.
/// Entry `k[i]` is what index `i` on axis `k` contributes, so
/// `element_offset(idx) == Σ_k tables[k][idx[k]]`.
///
/// Every entry is non-negative — the contributions are bit spreads of a non-negative
/// index — which is what lets a caller bound a partial sum by the total.
///
/// # Allocation
///
/// One table of `dims[k]` entries per axis, reserved fallibly: the padding a Morton layout
/// implies is in the *buffer*, not in the tables.
///
/// # Errors
///
/// - [`Error::IndexArithmeticOverflow`] — the bits sum past 64, so a code does not fit a
///   `uint64`.
/// - [`Error::IndexRankMismatch`] — `morton_bits.len()` does not equal the shape rank.
/// - [`Error::AddressOverflow`] — a code exceeds `int64`, which the signed offset
///   arithmetic every caller uses cannot carry.
/// - [`Error::AddressTableTooLarge`] — a table does not fit in memory.
pub(crate) fn axis_offsets(layout: &MortonLayout, dims: &[u64]) -> Result<Vec<Vec<i64>>> {
    if layout.morton_bits.len() != dims.len() {
        return Err(Error::IndexRankMismatch {
            index_rank: layout.morton_bits.len(),
            shape_rank: dims.len(),
        });
    }
    let total_bits: u32 = layout.morton_bits.iter().sum();
    if total_bits > 64 {
        return Err(Error::IndexArithmeticOverflow);
    }
    let rank = dims.len() as u32;
    let mut tables = Vec::with_capacity(dims.len());
    for (d, (&dim, &bits)) in dims.iter().zip(layout.morton_bits.iter()).enumerate() {
        let mut table = super::tiled::table_of(dim, d)?;
        for i in 0..dim {
            let mut code: u64 = 0;
            for b in 0..bits {
                let bit = (i >> b) & 1;
                // Σ bits ≤ 64 does not bound the shift: bits [60, 1] over rank 2 sums
                // to 61 and still sends bit 59 of dimension 0 to code bit 118. Checked
                // here for the same reason `element_offset` checks it.
                let shift = b * rank + d as u32;
                if shift >= 64 {
                    return Err(Error::IndexArithmeticOverflow);
                }
                code |= bit << shift;
            }
            table.push(i64::try_from(code).map_err(|_| Error::AddressOverflow)?);
        }
        tables.push(table);
    }
    Ok(tables)
}

/// The number of elements a buffer must hold for a Morton layout: `2^Σ morton_bits`,
/// per `morton.md § Buffer Size` — or `None` when the specification's own sections
/// disagree about it.
///
/// Larger than the element count whenever a dimension is not a power of two — the padding
/// `morton.md`'s own note warns about, bounded by `2^rank`.
///
/// # Why unequal bit counts return `None`
///
/// § Morton Index Computation places bit `b` of dimension `d` at code bit `b × rank + d`,
/// **skipping** dimensions that have run out of bits without reusing the positions they
/// would have occupied. With equal counts nothing is skipped and the codes fill
/// `0 ..= 2^Σ bits - 1` exactly, which is what § Buffer Size states. With unequal counts
/// the code has holes, and the highest code exceeds that size: over `morton_bits = [2, 3]`
/// the index `[3, 6]` encodes to 45, where § Buffer Size allows 32 elements. The
/// non-normative note's bound — "worst-case padding factor per dimension is strictly less
/// than 2×" — is violated too, and far more severely (`[1, 5]` reaches a factor above 10),
/// so the two size statements describe a **dense** code while the index formula produces a
/// sparse one. Which of the two is normative is a question for the specification, not for
/// this function to guess: the readings disagree about the *address* of an element, so
/// picking one would silently mis-order data for any peer that picked the other.
///
/// # Errors
///
/// [`Error::IndexArithmeticOverflow`] — the bits sum to 64 or more, so the size does not
/// fit a `uint64`.
pub(crate) fn buffer_elements(layout: &MortonLayout) -> Result<Option<u64>> {
    let bits = &layout.morton_bits;
    if bits.iter().any(|b| b != &bits[0]) {
        return Ok(None);
    }
    let total_bits: u32 = bits.iter().sum();
    Ok(Some(
        1u64.checked_shl(total_bits)
            .ok_or(Error::IndexArithmeticOverflow)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Error, Shape};

    // Spec docs/spec/layouts/morton.md § Morton Index Computation:
    // Bit interleaving: for index [i_0, i_1, …], place bit b of i_d at output
    // bit position b*rank + d (round-robin, LSB-first).
    //
    // Full 4×4 conformance table (morton_bits=[2,2], shape=[4,4]):
    //   [i_0, i_1] → morton code
    //   i_0 occupies bits 0,2; i_1 occupies bits 1,3.
    fn layout_2d_2bits() -> (MortonLayout, Shape) {
        let layout = MortonLayout::new(vec![2, 2]).unwrap();
        let shape = Shape::new(vec![4, 4]).unwrap();
        (layout, shape)
    }

    #[test]
    fn morton_4x4_full_table() {
        // Expected offsets from the spec conformance table.
        // Entry format: ([i_0, i_1], expected_offset)
        let table: &[([u64; 2], u64)] = &[
            ([0, 0], 0),
            ([1, 0], 1),
            ([0, 1], 2),
            ([1, 1], 3),
            ([2, 0], 4),
            ([3, 0], 5),
            ([2, 1], 6),
            ([3, 1], 7),
            ([0, 2], 8),
            ([1, 2], 9),
            ([0, 3], 10),
            ([1, 3], 11),
            ([2, 2], 12),
            ([3, 2], 13),
            ([2, 3], 14),
            ([3, 3], 15),
        ];
        let (layout, shape) = layout_2d_2bits();
        for &(index, expected) in table {
            let got = layout.element_offset(&index, &shape).unwrap();
            assert_eq!(
                got, expected,
                "morton[{},{}]: expected {expected}, got {got}",
                index[0], index[1]
            );
        }
    }

    // Spec example from task description:
    // shape [4,4], morton_bits [2,2], element [2,3]:
    // i_0=2=0b10, i_1=3=0b11
    // bit0(i_0)=0, bit0(i_1)=1, bit1(i_0)=1, bit1(i_1)=1 → 0b1110 = 14
    #[test]
    fn morton_4x4_spec_example_2_3() {
        let (layout, shape) = layout_2d_2bits();
        assert_eq!(layout.element_offset(&[2, 3], &shape).unwrap(), 14);
    }

    // Rank-3 Morton (morton_bits=[1,1,1], shape=[2,2,2]):
    // i_0 → bit 0,3; i_1 → bit 1,4; i_2 → bit 2,5
    // Each dimension contributes 1 bit.
    #[test]
    fn morton_2x2x2_full_table() {
        let layout = MortonLayout::new(vec![1, 1, 1]).unwrap();
        let shape = Shape::new(vec![2, 2, 2]).unwrap();
        let table: &[([u64; 3], u64)] = &[
            ([0, 0, 0], 0),
            ([1, 0, 0], 1),
            ([0, 1, 0], 2),
            ([1, 1, 0], 3),
            ([0, 0, 1], 4),
            ([1, 0, 1], 5),
            ([0, 1, 1], 6),
            ([1, 1, 1], 7),
        ];
        for &(index, expected) in table {
            let got = layout.element_offset(&index, &shape).unwrap();
            assert_eq!(
                got, expected,
                "morton[{},{},{}]: expected {expected}, got {got}",
                index[0], index[1], index[2]
            );
        }
    }

    // Overflow guard: total_bits > 64 must return IndexArithmeticOverflow.
    // morton_bits=[33, 33] → total = 66 > 64.
    #[test]
    fn morton_overflow_total_bits_exceeds_64() {
        let layout = MortonLayout::new(vec![33, 33]).unwrap();
        // Shape must accommodate 2^33 per dimension; use DYNAMIC to avoid
        // a shape-construction overflow.
        let _shape = Shape::new(vec![crate::DYNAMIC, crate::DYNAMIC]).unwrap();
        // validate_index will reject DYNAMIC before the overflow check; use a
        // shape whose dims are within index range but trigger the overflow path.
        // Since validate_index fires first on DYNAMIC, construct with large static dims.
        // 2^33 = 8_589_934_592
        let shape2 = Shape::new(vec![8_589_934_592u64, 8_589_934_592u64]).unwrap();
        let err = layout.element_offset(&[0, 0], &shape2).unwrap_err();
        assert!(
            matches!(err, Error::IndexArithmeticOverflow),
            "expected IndexArithmeticOverflow, got {err:?}"
        );
    }

    // Error: index rank mismatch.
    #[test]
    fn morton_rank_mismatch() {
        let (layout, shape) = layout_2d_2bits();
        let err = layout.element_offset(&[1], &shape).unwrap_err();
        assert!(
            matches!(err, Error::IndexRankMismatch { .. }),
            "expected IndexRankMismatch, got {err:?}"
        );
    }

    // Error: index out of range.
    #[test]
    fn morton_index_out_of_range() {
        let (layout, shape) = layout_2d_2bits();
        // Index [4,0] where shape[0]=4 → out of range.
        let err = layout.element_offset(&[4, 0], &shape).unwrap_err();
        assert!(
            matches!(err, Error::IndexOutOfRange { dim: 0, .. }),
            "expected IndexOutOfRange, got {err:?}"
        );
    }
}
