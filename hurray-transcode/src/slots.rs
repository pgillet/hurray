//! Which parameter slot a logical index falls in.
//!
//! Four of the five quantization schemes select a scale — and, for the two asymmetric
//! affine ones, a zero point — by the element's position rather than once for the whole
//! tensor. Both directions need that mapping and need it to agree: a dequantization reads
//! slot `b`'s scale where the quantization that produced the tensor wrote it, so the
//! derivation lives here once rather than in each direction
//! (`quantization/per-block-affine.md § Block Layout`).

use crate::error::{Error, Result};

/// How a scheme groups elements onto parameter slots — the two shapes the specification
/// defines, and the only difference between them: whether an element's *other* axes move
/// the slot.
///
/// Kept as a named choice rather than as a `block_size` of 1, which would be the same
/// arithmetic by accident: every block scheme's minimum `block_size` is at least 2, so
/// "one element per block" is unsayable in the format and a reader that inferred
/// per-channel from it would be relying on that.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Grouping {
    /// One slot per index along the quantized axis (per-channel affine).
    Channel,
    /// One slot per block of this many elements along it, at every outer position
    /// (per-block affine, NF4, MXFP).
    Blocks(u64),
}

impl Grouping {
    /// Elements per slot along the quantized axis.
    pub(crate) const fn block_size(self) -> u64 {
        match self {
            Grouping::Channel => 1,
            Grouping::Blocks(size) => size,
        }
    }
}

/// The map from a logical index to the parameter slot governing it, with the block
/// arithmetic factored per axis.
#[derive(Debug, Clone)]
pub(crate) struct SlotMap {
    axis: usize,
    block_size: u64,
    /// `outer`'s row-major multipliers, folded so that a slot is one dot product and one
    /// division. Zero on every axis of a per-channel scheme, whose slot is the index
    /// along its own axis alone.
    strides: Vec<u64>,
    count: u64,
    /// Distinct slots the quantized axis itself spans: its extent for a per-channel scheme,
    /// and its block count for a block one. One means the axis selects nothing, which is
    /// what [`SlotMap::affects_slot`] needs and the block count is the only way to know.
    slots_along_axis: u64,
}

impl SlotMap {
    /// Resolves `grouping` on `axis` against the shape `dims`.
    pub(crate) fn new(dims: &[u64], axis: usize, grouping: Grouping) -> Self {
        let block_size = grouping.block_size();
        let mut strides = vec![0u64; dims.len()];
        if let Grouping::Blocks(_) = grouping {
            // `outer` is the row-major index over every dimension but `axis`, and a block
            // slot is `outer * num_blocks_per_axis + i_axis / block_size`. Folding
            // `num_blocks_per_axis` into each axis's own multiplier turns that into one
            // dot product plus one division, with the quantized axis contributing nothing
            // to the first term.
            let mut running = dims[axis].div_ceil(block_size);
            for k in (0..dims.len()).rev() {
                if k == axis {
                    continue;
                }
                strides[k] = running;
                running = running.saturating_mul(dims[k]);
            }
        }
        // Each scheme's § Referenced Buffers states this number, and it is **not** derived
        // from the index space: a per-channel array holds one entry per index along its
        // axis whatever the other axes are, so a tensor with an empty *other* axis has no
        // elements and still declares its scales. A block array multiplies by those other
        // axes, which is what makes ADR-007's empty-axis waiver — zero blocks, zero-byte
        // buffers — fall out rather than need a case.
        //
        // That every index maps inside this count is the invariant the reads rely on, and
        // it is asserted as a test over the same `strides` rather than used as the
        // definition here: deriving the length from the largest slot got the per-channel
        // empty-axis case wrong in exactly the direction that refuses a conforming
        // descriptor.
        let count = match grouping {
            Grouping::Channel => dims[axis],
            Grouping::Blocks(size) => dims[axis].div_ceil(size).saturating_mul(
                dims.iter()
                    .enumerate()
                    .filter(|&(k, _)| k != axis)
                    .fold(1u64, |acc, (_, &d)| acc.saturating_mul(d)),
            ),
        };
        let slots_along_axis = match grouping {
            Grouping::Channel => dims[axis],
            Grouping::Blocks(size) => dims[axis].div_ceil(size),
        };
        Self {
            axis,
            block_size,
            strides,
            count,
            slots_along_axis,
        }
    }

    /// Entries each of this scheme's parameter arrays holds.
    pub(crate) const fn count(&self) -> u64 {
        self.count
    }

    /// Whether moving along axis `k` can change the slot.
    ///
    /// The question a broadcast collapse has to ask: two logical indices that differ only
    /// along a collapsed axis share one destination storage element, and they can share it
    /// only if they need the same quantum. Where this answers `true` they need not — the
    /// parameters selecting their quanta differ — so equal *source values* no longer imply
    /// an equal *encoding* (finding Q336-01).
    ///
    /// `true` for every non-quantized axis of a block scheme, whose `outer` factor folds
    /// them all into the slot, and for the quantized axis **only where it spans more than
    /// one slot**. A per-channel scheme answers `false` off its own axis — its slot is the
    /// index along that axis alone — and a block scheme whose whole axis is one block
    /// answers `false` on it too: `floor(i / block_size)` is then constant, so collapsing
    /// that axis crosses no parameter boundary and the conversion is admissible.
    ///
    /// Reading this off `k == axis` alone refused a conforming single-block collapse
    /// (finding Q336-11). The question is whether moving along the axis can change the
    /// slot, and the block count is what answers it.
    pub(crate) fn affects_slot(&self, k: usize) -> bool {
        if k == self.axis {
            return self.slots_along_axis > 1;
        }
        self.strides.get(k).is_some_and(|&stride| stride != 0)
    }

    /// The slot logical index `idx` falls in.
    ///
    /// `quantization/per-block-affine.md § Block Layout`'s
    /// `outer * num_blocks_per_axis + floor(i_axis / block_size)`.
    #[inline]
    pub(crate) fn slot(&self, idx: &[u64]) -> u64 {
        idx.iter()
            .zip(self.strides.iter())
            .fold(0u64, |acc, (&i, &stride)| acc + i * stride)
            + idx[self.axis] / self.block_size
    }

    /// The parameter count as a count of `entry_bytes`-sized elements this host can
    /// actually allocate, or a refusal.
    ///
    /// **The byte span, not the count.** A count that fits `usize` says nothing about
    /// whether a `Vec` of that many elements can exist: a survey's per-slot accumulator is
    /// 16 bytes wide, so `2^59` slots — a shape a conforming descriptor may declare, with a
    /// *zero-element* tensor — needs `2^63` bytes and panics with a capacity overflow one
    /// byte past `isize::MAX` (finding Q336-08). The count comes from the shape rather than
    /// from the index space, so no payload has to exist to reach it.
    pub(crate) fn entries(&self, entry_bytes: usize, what: &'static str) -> Result<usize> {
        let beyond = |value: i128| Error::BeyondHostLimit {
            what,
            value,
            limit: isize::MAX as i128,
        };
        let count = usize::try_from(self.count).map_err(|_| beyond(i128::from(self.count)))?;
        // Rust's allocator refuses any layout whose size exceeds `isize::MAX`, so that is
        // the bound to check against rather than `usize::MAX`.
        count
            .checked_mul(entry_bytes)
            .filter(|&span| span <= isize::MAX as usize)
            .ok_or_else(|| beyond(i128::from(self.count) * entry_bytes as i128))?;
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `per-block-affine.md § Block Layout`, evaluated the way it is written: `outer` is
    /// the row-major index over every dimension but `axis`, formed here with its own loop
    /// rather than with the folded multipliers under test.
    fn block_index(dims: &[u64], axis: usize, block_size: u64, idx: &[u64]) -> u64 {
        let mut outer = 0u64;
        for (k, (&i, &d)) in idx.iter().zip(dims.iter()).enumerate() {
            if k == axis {
                continue;
            }
            outer = outer * d + i;
        }
        outer * dims[axis].div_ceil(block_size) + idx[axis] / block_size
    }

    #[test]
    fn the_folded_strides_compute_the_specification_s_block_index() {
        let dims = vec![3u64, 8, 2];
        for axis in 0..dims.len() {
            for block_size in [2u64, 4] {
                if dims[axis] < block_size {
                    continue;
                }
                let map = SlotMap::new(&dims, axis, Grouping::Blocks(block_size));
                for i in 0..dims[0] {
                    for j in 0..dims[1] {
                        for k in 0..dims[2] {
                            let idx = [i, j, k];
                            assert_eq!(
                                map.slot(&idx),
                                block_index(&dims, axis, block_size, &idx),
                                "axis {axis}, block_size {block_size}, index {idx:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_per_channel_slot_is_the_index_along_its_own_axis() {
        let dims = vec![4u64, 5];
        for axis in 0..dims.len() {
            let map = SlotMap::new(&dims, axis, Grouping::Channel);
            assert_eq!(map.count(), dims[axis]);
            for i in 0..dims[0] {
                for j in 0..dims[1] {
                    assert_eq!(map.slot(&[i, j]), [i, j][axis]);
                }
            }
        }
    }

    #[test]
    fn every_index_falls_inside_the_declared_parameter_count() {
        let dims = vec![3u64, 7, 2];
        for axis in 0..dims.len() {
            for grouping in [Grouping::Channel, Grouping::Blocks(2), Grouping::Blocks(4)] {
                if grouping.block_size() > dims[axis] {
                    continue;
                }
                let map = SlotMap::new(&dims, axis, grouping);
                for i in 0..dims[0] {
                    for j in 0..dims[1] {
                        for k in 0..dims[2] {
                            assert!(
                                map.slot(&[i, j, k]) < map.count(),
                                "axis {axis}, {grouping:?}, index {:?} maps to {} of {}",
                                [i, j, k],
                                map.slot(&[i, j, k]),
                                map.count()
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn an_empty_axis_zeroes_a_block_count_but_not_every_channel_count() {
        // A per-channel scheme on a non-empty axis declares its scales whatever the other
        // axes are, and ADR-007's waiver is what the block arm produces instead.
        let dims = vec![0u64, 6];
        assert_eq!(SlotMap::new(&dims, 1, Grouping::Channel).count(), 6);
        assert_eq!(SlotMap::new(&dims, 1, Grouping::Blocks(2)).count(), 0);
        assert_eq!(SlotMap::new(&dims, 0, Grouping::Channel).count(), 0);
    }
}
