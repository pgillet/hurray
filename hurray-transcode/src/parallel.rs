//! The `rayon` edge: a destination several work items can write at once.
//!
//! This module exists because handing every work item a `&mut [u8]` over the same
//! destination would create overlapping mutable references, which is undefined behaviour
//! in Rust even when the bytes each item writes are disjoint. Writing through a raw
//! pointer is the formulation that matches what the plan actually guarantees.
//!
//! # The disjointness invariant, and where each part of it is established
//!
//! Two work items never write the same byte, and that follows from four facts rather than
//! from testing:
//!
//! 1. **Items partition the output cover's flat index range.** `run_items` converts an
//!    item range into `start..end` over `0..total` and walks exactly those positions, so
//!    distinct items cover disjoint sets of cover indices.
//! 2. **Distinct cover indices address distinct elements.** `Remap::new` admits a target
//!    only on `Distinctness::Distinct` from `hurray_core::strides_provably_distinct` — the
//!    *proof*, specifically, and not merely the absence of a proof of aliasing. The
//!    distinction is load-bearing now that the verdict has three values: `NotProven` is
//!    refused alongside `Aliases` precisely because this step needs a positive answer, and
//!    an injective-but-unproved target would make the safety of the `unsafe` below rest on
//!    a property nothing established. This is what makes the step hold for arbitrary
//!    strides — including `[1, 1]`, which has no zero stride and still aliases. A broadcast
//!    axis is clamped out of the cover before the check, so the one aliasing target this
//!    crate supports is the one whose repeats are never written twice.
//! 3. **Distinct elements occupy disjoint byte ranges.** Every element is exactly as long
//!    as the plan's address unit is scaled by, so two distinct element addresses are at
//!    least one element apart. For a **whole-byte** element type that unit is a byte and
//!    the ranges are disjoint. For a **packed** type it is a bit: two elements can share a
//!    byte, and writing one is a read-modify-write of it, so this step is false — which is
//!    why `Remap::new` gives a packed destination exactly **one** work item. The fan-out
//!    below then has nothing to overlap, and the step holds vacuously rather than by
//!    assumption. Layout-aware packed partitioning, where a worker owns every destination
//!    byte it may touch, is [#296](https://github.com/pgillet/hurray/issues/296).
//! 4. **Every byte written is inside the destination.** `Geometry` proves at plan time
//!    that every address lies in `[0, extent)` with `extent ≤ isize::MAX`, and a run
//!    refuses a destination shorter than `extent` before writing anything.
//!
//! Steps 1–3 give disjointness; step 4 gives in-bounds. Both are properties of the plan,
//! established before any thread starts, which is why the `unsafe` below can be audited
//! without reading the loop.

use crate::dest::DestinationBytes;

/// A destination addressed by raw pointer, so that work items running on different
/// threads can write into disjoint parts of it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SharedDestination {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: the pointer is derived from a `&mut [u8]` whose borrow is held by the caller of
// `run_parallel` for the whole fan-out, so the allocation outlives every use and no other
// reference to it exists. The only operation performed through the handle writes bytes
// that one work item owns exclusively, per the four-step argument in this module's
// documentation. Sending it to another thread is therefore no more than sending a disjoint
// `&mut [u8]` would be.
unsafe impl Send for SharedDestination {}
// SAFETY: as above — a shared reference to this handle grants no access path other than
// `write_at` and `patch_at`, whose disjointness argument is the one recorded on `Send`.
// `patch_at` reads the byte it writes, which is sound for the same reason: the byte belongs
// to one work item, and a packed destination has only one item at all.
unsafe impl Sync for SharedDestination {}

impl SharedDestination {
    pub(crate) fn new(dst: &mut [u8]) -> Self {
        Self {
            ptr: dst.as_mut_ptr(),
            len: dst.len(),
        }
    }
}

impl DestinationBytes for SharedDestination {
    #[inline]
    fn write_at(&mut self, offset: usize, bytes: &[u8]) {
        // A hard check, not a `debug_assert`: it is one branch per copied run — never per
        // byte — and it is the last thing standing between a defect in the address
        // arithmetic and an out-of-bounds write through a raw pointer. Step 4 above says
        // it cannot fire; if it ever does, a panic is the outcome to want.
        let end = offset
            .checked_add(bytes.len())
            .expect("destination offset overflows usize");
        assert!(
            end <= self.len,
            "destination overrun: {end} bytes into a {} byte destination",
            self.len
        );
        // SAFETY: `offset + bytes.len() <= self.len`, asserted immediately above, so the
        // written range lies inside the allocation `self.ptr` came from. That range belongs
        // to exactly one work item (steps 1–3 in this module's documentation), so no other
        // thread reads or writes it concurrently. `bytes` borrows the input, which is a
        // `&[u8]` the caller holds simultaneously with the destination's `&mut [u8]` — so
        // safe Rust has already established that the two do not overlap, which is what
        // `copy_nonoverlapping` requires.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr.add(offset), bytes.len());
        }
    }

    #[inline]
    fn fill_zero_at(&mut self, offset: usize, len: usize) {
        // A hard check for the same reason as in `write_at`, and once per filled run.
        let end = offset
            .checked_add(len)
            .expect("destination offset overflows usize");
        assert!(
            end <= self.len,
            "destination overrun: {end} bytes into a {} byte destination",
            self.len
        );
        // SAFETY: `offset + len <= self.len`, asserted immediately above, so the written
        // range lies inside the allocation `self.ptr` came from, and that range belongs to
        // exactly one work item (steps 1–3 in this module's documentation) — a sparse
        // materialisation, the only path that fills, being a single item in its entirety.
        unsafe {
            std::ptr::write_bytes(self.ptr.add(offset), 0, len);
        }
    }

    #[inline]
    fn patch_at(&mut self, offset: usize, mask: u8, bits: u8) {
        // A hard check for the same reason as in `write_at`, and once per element rather
        // than per byte: a packed write is the one path that reads the destination, so a
        // bad address here would be an out-of-bounds *read* as well as a write.
        assert!(
            offset < self.len,
            "destination overrun: byte {offset} of a {} byte destination",
            self.len
        );
        // SAFETY: `offset < self.len`, asserted immediately above, so the byte lies inside
        // the allocation `self.ptr` came from. A packed destination is a single work item
        // (step 3 in this module's documentation), so no other thread reads or writes that
        // byte concurrently and the read-modify-write cannot be torn.
        unsafe {
            let at = self.ptr.add(offset);
            let patched = (std::ptr::read(at) & !mask) | (bits & mask);
            std::ptr::write(at, patched);
        }
    }
}
