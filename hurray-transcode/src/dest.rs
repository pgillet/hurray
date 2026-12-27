//! Where a run writes its bytes.
//!
//! A run writes through this trait rather than directly into a slice, so that the serial
//! path and the `rayon` path share one engine. The serial path writes into a `&mut [u8]`
//! and contains no `unsafe`; the parallel path (feature `rayon`) implements the same
//! trait over a raw pointer, because handing every work item a `&mut [u8]` over the same
//! destination would create overlapping mutable references — unsound even when the bytes
//! each item writes are disjoint.

/// A destination buffer a run writes into.
///
/// Implementors may assume every `(offset, bytes)` pair is in bounds: a run validates the
/// destination against the plan's published size before it writes anything, and the plan
/// derives that size from the layout's own addressing span.
pub(crate) trait DestinationBytes {
    /// Copies `bytes` into the destination starting at `offset`.
    fn write_at(&mut self, offset: usize, bytes: &[u8]);

    /// Writes `len` zero bytes starting at `offset`.
    ///
    /// A separate method rather than a [`DestinationBytes::write_at`] of a zero slice,
    /// because the caller would have to own that slice: a sparse materialisation writes
    /// the zero every unstored coordinate denotes over a run that can be the whole
    /// destination, and allocating a buffer of zeros to copy from it would be an
    /// allocation the size of the output.
    fn fill_zero_at(&mut self, offset: usize, len: usize);

    /// Replaces the `mask` bits of the byte at `offset` with those of `bits`, leaving every
    /// other bit of that byte as it was.
    ///
    /// A packed element is a bit field, so writing one is a read-modify-write of the byte
    /// it shares with its neighbours. That is why the read belongs *here*, in the
    /// destination, rather than in the engine: each implementation reads and writes
    /// through its own access path, and the parallel one must do so through its pointer.
    ///
    /// Two work items read-modify-writing one byte would race whatever the bits each
    /// touches, so a plan that produces a packed destination has exactly **one** work item
    /// (see [`crate::remap::Remap::new`]). That is the invariant this method rests on, and
    /// it is established in the partition rather than assumed here.
    fn patch_at(&mut self, offset: usize, mask: u8, bits: u8);
}

impl DestinationBytes for &mut [u8] {
    #[inline]
    fn write_at(&mut self, offset: usize, bytes: &[u8]) {
        self[offset..offset + bytes.len()].copy_from_slice(bytes);
    }

    #[inline]
    fn fill_zero_at(&mut self, offset: usize, len: usize) {
        self[offset..offset + len].fill(0);
    }

    #[inline]
    fn patch_at(&mut self, offset: usize, mask: u8, bits: u8) {
        self[offset] = (self[offset] & !mask) | (bits & mask);
    }
}
