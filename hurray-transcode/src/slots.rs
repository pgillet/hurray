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
        Self {
            axis,
            block_size,
            strides,
            count,
        }
    }

    /// Entries each of this scheme's parameter arrays holds.
    pub(crate) const fn count(&self) -> u64 {
        self.count
    }

    /// The quantized axis.
    pub(crate) const fn axis(&self) -> usize {
        self.axis
    }

    /// Elements per slot along that axis.
    pub(crate) const fn block_size(&self) -> u64 {
        self.block_size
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

    /// The parameter count as a `usize`, or a refusal where this host cannot hold an
    /// array that long.
    ///
    /// The count comes from the **shape** rather than from the index space, so it is
    /// bounded by what a descriptor may declare and not by what a buffer may hold: a
    /// rank-2 shape with one enormous channel axis reaches this while the tensor itself
    /// has few elements.
    pub(crate) fn entries(&self, what: &'static str) -> Result<usize> {
        usize::try_from(self.count).map_err(|_| Error::BeyondHostLimit {
            what,
            value: i128::from(self.count),
            limit: usize::MAX as i128,
        })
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
