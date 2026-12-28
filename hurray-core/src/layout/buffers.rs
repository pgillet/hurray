//! What a layout implies about the size of each of its buffers.
//!
//! **A descriptor is a promise about bytes a consumer is about to read**, and the buffer
//! table is where that promise is made concrete: a `CooLayout` declaring 10 stored entries
//! over a four-byte `values` buffer encodes and decodes cleanly, and hands its consumer an
//! out-of-bounds read. The sizes a layout's own parameters imply are what catch that, and
//! they live here — once, for every consumer — rather than in each binding that validates a
//! descriptor it was handed (issue #349).
//!
//! The size a layout implies is its **physical extent**, not its element count: a tiled
//! layout holds whole tiles including boundary padding and a Morton layout its whole
//! `2^sum(morton_bits)` cube, so checking the element count would admit exactly the
//! out-of-bounds read above (issue #340). Over-sized buffers are otherwise legitimate —
//! alignment and padding slack are real — with one exception the specification states: an
//! **empty** tensor's data buffer is sized exactly (`data-model.md § Empty Tensors`).
//!
//! # The hole
//!
//! A private or unknown layout states no buffer count and no size: nothing in such a
//! descriptor says how many buffers it needs or how large they should be, and only its
//! definer knows. Those report nothing rather than guessing.

use crate::descriptor::ExtensionTypeDescriptor;
use crate::layout::LayoutDescriptor;
use crate::{ElementType, Shape};

/// Bytes per `uint64` index element — the element type of every sparse index buffer.
const INDEX_ELEMENT_BYTES: u128 = 8;

/// What a layout says about the size of one of its buffers.
///
/// A plain `Option<u64>` cannot carry this: `None` would mean both "the descriptor does
/// not state this size" and "the arithmetic overflowed", and the second silently disables
/// the check it was meant to make — the more extreme the descriptor, the less it is
/// validated (issue #332).
/// # Examples
///
/// ```
/// use hurray_core::layout::BufferMinimum;
/// use hurray_core::{ElementType, LayoutDescriptor, Shape};
///
/// // A 2×3 float32 row-major tensor needs 24 bytes in its one buffer.
/// let shape = Shape::new(vec![2, 3])?;
/// let minimums = LayoutDescriptor::RowMajor.buffer_minimums(&shape, ElementType::Float32, None, 0);
/// assert_eq!(minimums, vec![BufferMinimum::AtLeast(24)]);
/// # Ok::<(), hurray_core::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferMinimum {
    /// The descriptor does not determine this buffer's size: a CSF interior level, a
    /// block table whose length is `seq_ptr[num_seqs]`, or an extent the specification
    /// itself leaves open. A dynamic dimension lands here too — the size is not stated
    /// *yet*, which skips the same way.
    Unstated,
    /// The layout implies at least this many bytes. Alignment and padding slack above it
    /// are legitimate, so a larger buffer passes. A `0` here is a real requirement of
    /// zero, not an absent one.
    AtLeast(u64),
    /// The layout requires exactly this many bytes, and slack is not permitted:
    /// `data-model.md § Empty Tensors`.
    Exactly(u64),
    /// A requirement exists and exceeds what a `uint64 byte_size` can name. No buffer
    /// table can satisfy it, which is a property of the descriptor rather than of the
    /// buffers supplied with it.
    Unsatisfiable,
    /// The layout determines a size and this implementation cannot compute it — the
    /// addressing arithmetic overflows the width it is carried in (issue #343).
    ///
    /// Distinct from both neighbours, and the distinction is the point: it is not
    /// [`BufferMinimum::Unstated`], because the descriptor does state a requirement, and it is
    /// not [`BufferMinimum::Unsatisfiable`], because a buffer may well satisfy it. Treating it
    /// as either would be a claim this code cannot support — so it refuses, which is the
    /// one answer that is honest about not knowing.
    Indeterminate,
}

impl LayoutDescriptor {
    /// What the layout implies about each of its buffers' sizes, in table order.
    ///
    /// Every quantity **this function forms** is computed in `uint128` and narrowed once at
    /// the end, so an intermediate that leaves `uint64` is reported as
    /// [`BufferMinimum::Unsatisfiable`] rather than disabling the check (issue #332). That is
    /// not true of every quantity it *reads*: a strided or padded layout's extent comes from
    /// the addressing helpers, whose offsets are carried in `int64`, and a requirement those
    /// cannot express arrives here as [`BufferMinimum::Indeterminate`] — honestly, but less
    /// usefully than an arithmetic answer (issue #343). The contiguous family is sized here
    /// rather than through them for exactly that reason.
    /// # Examples
    ///
    /// ```
    /// use hurray_core::layout::{BufferMinimum, CooLayout};
    /// use hurray_core::{ElementType, LayoutDescriptor, Shape};
    ///
    /// // COO over a 4×4 tensor with three stored entries: 3 float32 values, and three
    /// // index tuples of two `uint64` coordinates each.
    /// let layout = LayoutDescriptor::Coo(CooLayout::new(3, true));
    /// let shape = Shape::new(vec![4, 4])?;
    /// assert_eq!(
    ///     layout.buffer_minimums(&shape, ElementType::Float32, None, 0),
    ///     vec![BufferMinimum::AtLeast(12), BufferMinimum::AtLeast(48)],
    /// );
    /// # Ok::<(), hurray_core::Error>(())
    /// ```
    pub fn buffer_minimums(
        &self,
        shape: &Shape,
        element_type: ElementType,
        extension_type: Option<&ExtensionTypeDescriptor>,
        byte_offset: u64,
    ) -> Vec<BufferMinimum> {
        let layout = self;
        let rank = shape.rank() as u128;
        // An extension type reports bit_width 0 as a sentinel, so the generic helper would
        // size every such buffer at zero bytes and wave an empty one through. The width is in
        // the section instead, which `metadata.md § Extension Type Section` requires a reader
        // to size from even when it cannot interpret the type's values.
        let bytes = |elements: u128| {
            let computed = match extension_type {
                Some(ext) => ext.buffer_size_bytes_checked(elements),
                None if matches!(element_type, ElementType::Extension(_)) => {
                    // An extension dtype with no section: nothing here knows the width.
                    return BufferMinimum::Unstated;
                }
                None => crate::buffer_size_bytes_checked(element_type, elements),
            };
            match computed {
                Some(n) => BufferMinimum::AtLeast(n),
                None => BufferMinimum::Unsatisfiable,
            }
        };
        let values = |nnz: u64| bytes(u128::from(nnz));
        let indices = |count: u128| match u64::try_from(count * INDEX_ELEMENT_BYTES) {
            Ok(n) => BufferMinimum::AtLeast(n),
            Err(_) => BufferMinimum::Unsatisfiable,
        };
        // A pointer array has one entry per slice along a dimension, plus one. A dynamic
        // dimension makes that count unknown, not enormous.
        let pointer_array = |dim: Option<&u64>| match dim {
            Some(&d) if d != crate::DYNAMIC => indices(u128::from(d) + 1),
            _ => BufferMinimum::Unstated,
        };

        let mut minimums = match layout {
            // The **contiguous** family, whose highest addressed offset is one less than the
            // element count. Computed here in `uint128` rather than through
            // `buffer_element_count`, which reaches it via `int64` offset arithmetic: a
            // shape of `[2^63 + 1]` needs `2^65 + 4` bytes of `float32`, a requirement no
            // buffer table can satisfy, and routing it through signed offsets reported
            // "cannot establish" instead (finding H352-02). A count beyond `int64` is not
            // ambiguous; it is simply large.
            LayoutDescriptor::RowMajor | LayoutDescriptor::ColMajor => {
                if shape.has_dynamic() {
                    vec![BufferMinimum::Unstated]
                // **Emptiness decides before the arithmetic does.** A zero extent makes the
                // product zero whatever the other dimensions are, and a checked fold that
                // meets them first overflows before it reaches the zero: `[2^63, 2^63, 4, 0]`
                // leaves `uint128` at the third factor and would report an *unsatisfiable*
                // requirement for a tensor that needs no bytes at all, while the same
                // dimensions permuted are accepted. Widening the multiplication moves that
                // boundary without removing it, which is why `Shape::element_count` and
                // `element_offset_span` both ask this question first (finding H352-03).
                } else if shape.is_empty_tensor() {
                    vec![bytes(0)]
                } else {
                    match shape
                        .dims()
                        .iter()
                        .try_fold(1u128, |acc, &d| acc.checked_mul(u128::from(d)))
                    {
                        Some(elements) => vec![bytes(elements)],
                        // A product of `uint64` dimensions beyond `uint128` is past every
                        // element type's byte requirement too, `float4_e2m1` included.
                        None => vec![BufferMinimum::Unsatisfiable],
                    }
                }
            }

            // A stride vector reaches both ways, and only the **upper** end sizes the
            // buffer: `memory-layout.md § Buffer Size for Packed Strided Layouts` counts
            // whole groups *upward from the anchor*, with the slack below it counted by
            // `byte_offset` itself. So the requirement is `offset_max + 1` elements and not
            // the inclusive span, which would double-count a reversed axis.
            LayoutDescriptor::Strided(_) => match layout.element_offset_span(shape) {
                Ok(Some((_, max))) if shape.is_empty_tensor() => {
                    let _ = max;
                    vec![bytes(0)]
                }
                Ok(Some((_, max))) => match u128::try_from(max) {
                    Ok(max) => vec![bytes(max + 1)],
                    // `element_offset_span` reports `offset_max` as the highest offset *any*
                    // index reaches, and element `[0, …, 0]` is always addressed, so it is
                    // never negative for a non-empty tensor.
                    Err(_) => vec![BufferMinimum::Indeterminate],
                },
                Ok(None) => vec![BufferMinimum::Indeterminate],
                Err(crate::Error::DynamicDimInIndexing { .. }) => vec![BufferMinimum::Unstated],
                Err(_) => vec![BufferMinimum::Indeterminate],
            },

            // The padded layouts, whose extent is larger than the element count: a tiled
            // layout holds whole tiles and a Morton layout its whole `2^sum(morton_bits)`
            // cube (issue #340). None of them addresses a negative offset.
            LayoutDescriptor::Tiled(_)
            | LayoutDescriptor::Morton(_)
            | LayoutDescriptor::Hilbert(_) => {
                match layout.buffer_element_count(shape) {
                    Ok(Some(n)) => vec![bytes(u128::from(n))],
                    // The spec itself states no extent for this descriptor — a strided tile
                    // grid, a recursive tiling that does not divide its parent, unequal
                    // morton_bits (issues #289, #291) — and its addressing formula still
                    // places elements this implementation cannot bound. The logical element
                    // count is NOT a defensible floor for these: a strided tile grid with
                    // `outer_strides = [4, 1]` over [3, 3] reaches byte 84 of a buffer the
                    // element count would size at 36. Refused, as an implementation limit,
                    // until those issues settle what the extent is.
                    Ok(None) => vec![BufferMinimum::Indeterminate],
                    // A dynamic dimension is the one error that is genuinely "not yet": the
                    // extent is unknowable until it resolves, by design.
                    Err(crate::Error::DynamicDimInIndexing { .. }) => vec![BufferMinimum::Unstated],
                    // Every other error means core could not carry the arithmetic, not that
                    // the descriptor states nothing. Refused rather than skipped (issue #343).
                    Err(_) => vec![BufferMinimum::Indeterminate],
                }
            }

            LayoutDescriptor::Coo(l) => {
                vec![values(l.nnz), indices(u128::from(l.nnz) * rank)]
            }

            // CSR: values, col_indices, row_ptr — row_ptr has one entry per row plus one.
            LayoutDescriptor::Csr(l) => vec![
                values(l.nnz),
                indices(u128::from(l.nnz)),
                pointer_array(shape.dims().first()),
            ],

            // CSC: values, row_indices, col_ptr.
            LayoutDescriptor::Csc(l) => vec![
                values(l.nnz),
                indices(u128::from(l.nnz)),
                pointer_array(shape.dims().get(1)),
            ],

            // CSF: values, then (pos_L, crd_L) per level. Only three of the 2·rank+1
            // sizes follow from the descriptor: pos_0 is always two entries, the leaf
            // crd holds one entry per non-zero, and the interior levels depend on counts
            // that live in the buffers themselves.
            LayoutDescriptor::Csf(l) => {
                let levels = l.mode_order.len();
                let mut minimums = vec![values(l.nnz)];
                for level in 0..levels {
                    // `pos_0` is always two entries. An interior level's length is a node
                    // count living in the buffer above it — except for an **empty** tree,
                    // where `csf.md § Storage Invariants` fixes every interior `pos_L` at
                    // `[0]`: one entry, stated rather than unstated.
                    minimums.push(match level {
                        0 => indices(2),
                        _ if l.nnz == 0 => indices(1),
                        _ => BufferMinimum::Unstated,
                    });
                    minimums.push(if level + 1 == levels {
                        indices(u128::from(l.nnz))
                    } else {
                        BufferMinimum::Unstated
                    });
                }
                minimums
            }

            // Block-paged: the page pool covers every page; seq_ptr has one entry per
            // sequence plus one. The block table's length is seq_ptr[num_seqs], which is
            // data, not descriptor.
            LayoutDescriptor::BlockPaged(l) => {
                // DYNAMIC is u64::MAX on the wire. Multiplying it in would turn an unresolved
                // dimension into a concrete enormous one and report a requirement no buffer
                // can meet, when the honest answer is that the extent is not known yet.
                let per_page: Option<u128> = shape
                    .dims()
                    .iter()
                    .enumerate()
                    .filter(|(axis, _)| *axis != l.paged_axis as usize)
                    .try_fold(1u128, |acc, (_, &dim)| {
                        if dim == crate::DYNAMIC {
                            None
                        } else {
                            acc.checked_mul(u128::from(dim))
                        }
                    });
                let pool = match per_page {
                    // An unresolved non-paged dimension: the pool's extent is not yet known.
                    None if shape.has_dynamic() => BufferMinimum::Unstated,
                    // A product of uint64 fields that leaves uint128: the byte size then
                    // exceeds 2^125 for every element type this format has.
                    None => BufferMinimum::Unsatisfiable,
                    Some(per) => match per
                        .checked_mul(u128::from(l.num_pages))
                        .and_then(|n| n.checked_mul(u128::from(l.page_size)))
                    {
                        Some(elements) => bytes(elements),
                        None => BufferMinimum::Unsatisfiable,
                    },
                };
                let index_bytes = l.block_table_index_type.element_bytes() as u128;
                vec![
                    pool,
                    BufferMinimum::Unstated,
                    match u64::try_from((u128::from(l.num_seqs) + 1) * index_bytes) {
                        Ok(n) => BufferMinimum::AtLeast(n),
                        Err(_) => BufferMinimum::Unsatisfiable,
                    },
                ]
            }

            // A composite head owns no buffers; private and unknown layouts declare none
            // whose size this implementation could know.
            _ => Vec::new(),
        };

        // ── Where the two rules agree, and where they do not ────────────────────────────
        //
        // An empty tensor's data buffer is sized exactly, not bounded below
        // (`data-model.md § Empty Tensors`), and `is_empty_tensor` is the predicate to ask:
        // `element_count() == Some(0)` is a product, and a product of a shape like
        // [2^32, 2^32, 0] overflows before it reaches the zero.
        //
        // Block-paged is the only layout this specification version gives an extent that
        // survives logical emptiness, so it keeps whatever the arm above computed. For every
        // other layout the exact requirement is zero whatever that arm could or could not
        // work out — no elements, so nothing to store and nothing to pad.
        //
        // **Only at `byte_offset = 0`.** `metadata.md § byte_offset` requires the offset to lie
        // inside its buffer whether or not an element follows it, and a non-zero offset into a
        // zero-byte buffer satisfies neither reading of the two sections together. Where they
        // conflict this states no exact requirement rather than adjudicating between them: the
        // corner is issue #304, and a lower bound of zero still applies.
        if shape.is_empty_tensor() && byte_offset == 0 {
            if let Some(first) = minimums.first_mut() {
                *first = match (layout, *first) {
                    (LayoutDescriptor::BlockPaged(_), BufferMinimum::AtLeast(extent)) => {
                        BufferMinimum::Exactly(extent)
                    }
                    (LayoutDescriptor::BlockPaged(_), other) => other,
                    // Exactness MUST NOT weaken a requirement the layout already stated. A
                    // sparse layout claiming stored entries over an empty shape states a
                    // non-zero one, and replacing it with zero accepted an empty values
                    // buffer for a one-element view. Core rejects that descriptor outright
                    // (`validate_against_shape`); this arm is what makes the override
                    // incapable of causing it in the first place.
                    (_, BufferMinimum::AtLeast(0)) | (_, BufferMinimum::Unstated) => {
                        BufferMinimum::Exactly(0)
                    }
                    (_, other) => other,
                };
            }
        }

        // ── Placement: the buffer must contain the tensor *where it sits* ───────────
        //
        // Every arm above sizes the layout's extent as if element `[0, …, 0]` were at byte
        // 0. It is at `byte_offset`, and `metadata.md § byte_offset` requires that offset to
        // be within buffer 0 — so a `float32` pair at offset 4 needs 12 bytes and not 8
        // (finding H352-01). `memory-layout.md § Buffer Size for Packed Strided Layouts`
        // states the same sum for a packed tensor,
        // `byte_offset + ceil((offset_max + 1) / P) * G`, which is what the group-aware
        // `bytes` above has already produced: whole groups counted upward from the anchor,
        // with the slack below it counted by `byte_offset` in bytes.
        //
        // **Buffer 0 only.** The offset addresses the data buffer; a sparse layout's index
        // arrays and a scheme's parameter arrays have no offset of their own, and every
        // sparse layout requires the offset to be zero anyway.
        //
        // An `Exactly` requirement is left alone: it belongs to an empty tensor at offset 0,
        // where there is nothing to displace. The `AtLeast(0)` an empty tensor gets at a
        // non-zero offset becomes `AtLeast(byte_offset)`, which is what `memory-layout.md`'s
        // "its buffer MUST still reach its `byte_offset`" asks of a tensor that addresses
        // nothing.
        if byte_offset != 0 {
            if let Some(first) = minimums.first_mut() {
                *first = match *first {
                    BufferMinimum::AtLeast(extent) => {
                        match u128::from(byte_offset)
                            .checked_add(u128::from(extent))
                            .and_then(|total| u64::try_from(total).ok())
                        {
                            Some(total) => BufferMinimum::AtLeast(total),
                            // The sum leaves `uint64`, so no buffer table can hold the
                            // tensor where this descriptor puts it.
                            None => BufferMinimum::Unsatisfiable,
                        }
                    }
                    other => other,
                };
            }
        }

        minimums
    }

    /// The spec's name for the buffer at `index` under this layout, for error messages.
    /// # Examples
    ///
    /// ```
    /// use hurray_core::layout::{CsrLayout, LayoutDescriptor};
    ///
    /// let layout = LayoutDescriptor::Csr(CsrLayout::new(5));
    /// assert_eq!(layout.buffer_role(0), "values");
    /// assert_eq!(layout.buffer_role(2), "row_ptr");
    /// ```
    pub fn buffer_role(&self, index: usize) -> &'static str {
        let layout = self;
        match (layout, index) {
            (LayoutDescriptor::Coo(_), 0)
            | (LayoutDescriptor::Csr(_), 0)
            | (LayoutDescriptor::Csc(_), 0)
            | (LayoutDescriptor::Csf(_), 0) => "values",
            (LayoutDescriptor::Coo(_), 1) => "indices",
            (LayoutDescriptor::Csr(_), 1) => "col_indices",
            (LayoutDescriptor::Csr(_), 2) => "row_ptr",
            (LayoutDescriptor::Csc(_), 1) => "row_indices",
            (LayoutDescriptor::Csc(_), 2) => "col_ptr",
            (LayoutDescriptor::Csf(_), i) if i % 2 == 1 => "pos",
            (LayoutDescriptor::Csf(_), _) => "crd",
            (LayoutDescriptor::BlockPaged(_), 0) => "page_pool",
            (LayoutDescriptor::BlockPaged(_), 1) => "block_table",
            (LayoutDescriptor::BlockPaged(_), 2) => "seq_ptr",
            _ => "data",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::layout::{
        BlockPagedLayout, BlockTableIndexType, CooLayout, CscLayout, CsfLayout, CsrLayout, KvRole,
    };

    fn shape(dims: &[u64]) -> Shape {
        Shape::new(dims.to_vec()).expect("valid shape")
    }

    #[test]
    fn dense_minimum_is_the_whole_element_grid() {
        let minimums = LayoutDescriptor::RowMajor.buffer_minimums(
            &shape(&[2, 3]),
            ElementType::Float32,
            None,
            0,
        );
        assert_eq!(minimums, vec![BufferMinimum::AtLeast(24)]);
    }

    #[test]
    fn coo_sizes_both_of_its_buffers() {
        let layout = LayoutDescriptor::Coo(CooLayout::new(3, false));
        // values: 3 * 4 bytes; indices: 3 * rank * 8 bytes.
        assert_eq!(
            layout.buffer_minimums(&shape(&[2, 2]), ElementType::Float32, None, 0),
            vec![BufferMinimum::AtLeast(12), BufferMinimum::AtLeast(48)]
        );
    }

    #[test]
    fn csr_row_ptr_has_one_entry_per_row_plus_one() {
        let layout = LayoutDescriptor::Csr(CsrLayout::new(4));
        assert_eq!(
            layout.buffer_minimums(&shape(&[3, 5]), ElementType::Float32, None, 0),
            vec![
                BufferMinimum::AtLeast(16),
                BufferMinimum::AtLeast(32),
                BufferMinimum::AtLeast(32)
            ]
        );
    }

    #[test]
    fn csc_col_ptr_uses_the_second_dimension() {
        let layout = LayoutDescriptor::Csc(CscLayout::new(4));
        assert_eq!(
            layout.buffer_minimums(&shape(&[3, 5]), ElementType::Float32, None, 0),
            vec![
                BufferMinimum::AtLeast(16),
                BufferMinimum::AtLeast(32),
                BufferMinimum::AtLeast(48)
            ]
        );
    }

    #[test]
    fn csf_sizes_only_what_the_descriptor_states() {
        let layout = LayoutDescriptor::Csf(CsfLayout::new(4, vec![0, 1, 2]));
        let minimums = layout.buffer_minimums(&shape(&[2, 3, 4]), ElementType::Float32, None, 0);

        assert_eq!(minimums.len(), 7, "2 * rank + 1 buffers");
        assert_eq!(
            minimums[0],
            BufferMinimum::AtLeast(16),
            "values: nnz * 4 bytes"
        );
        assert_eq!(
            minimums[1],
            BufferMinimum::AtLeast(16),
            "pos_0 is two entries"
        );
        assert_eq!(
            minimums[6],
            BufferMinimum::AtLeast(32),
            "leaf crd: one entry per non-zero"
        );
        // The interior levels depend on counts that live in the buffers themselves.
        assert_eq!(minimums[2], BufferMinimum::Unstated);
        assert_eq!(minimums[3], BufferMinimum::Unstated);
        assert_eq!(minimums[4], BufferMinimum::Unstated);
        assert_eq!(minimums[5], BufferMinimum::Unstated);
    }

    #[test]
    fn block_paged_cannot_size_its_block_table() {
        let layout = LayoutDescriptor::BlockPaged(BlockPagedLayout::new(
            2,
            2,
            0,
            1,
            KvRole::Key,
            None,
            BlockTableIndexType::U32,
        ));
        let minimums = layout.buffer_minimums(&shape(&[4, 2]), ElementType::Float32, None, 0);

        // page pool: num_pages * page_size * (dims except the paged axis) * 4 bytes.
        assert_eq!(minimums[0], BufferMinimum::AtLeast(32));

        // block_table's length is seq_ptr[num_seqs] — data, not descriptor.
        assert_eq!(minimums[1], BufferMinimum::Unstated);
        // seq_ptr: (num_seqs + 1) uint32 entries.
        assert_eq!(minimums[2], BufferMinimum::AtLeast(8));
    }

    /// Issue #340: a padded layout's buffer holds its physical extent, which is larger
    /// than the element count whenever a dimension does not fill its padding.
    #[test]
    fn padded_layouts_are_sized_by_their_physical_extent() {
        use crate::layout::{MortonLayout, TiledLayout};

        // Morton [3, 3] with 2 bits per dimension addresses the whole 4x4 cube: 16
        // slots, 64 bytes — not the 36 bytes nine elements would need.
        let morton = LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2]).expect("valid"));
        assert_eq!(
            morton.buffer_minimums(&shape(&[3, 3]), ElementType::Float32, None, 0),
            vec![BufferMinimum::AtLeast(64)]
        );

        // Tiled [6, 8] in 4x5 tiles is a 2x2 grid of 20-element tiles: 80 elements.
        let tiled = LayoutDescriptor::Tiled(Box::new(
            TiledLayout::new(vec![4, 5], 0x01, 0x01, None, None, None).expect("valid"),
        ));
        assert_eq!(
            tiled.buffer_minimums(&shape(&[6, 8]), ElementType::Float32, None, 0),
            vec![BufferMinimum::AtLeast(320)]
        );
    }

    /// A strided layout's buffer spans the reach of its strides, which exceeds the
    /// element count as soon as a stride skips.
    #[test]
    fn a_strided_layout_is_sized_by_its_span() {
        use crate::layout::StridedLayout;

        // Strides [8, 1] over [3, 4] reach offset 8*2 + 3 = 19, so twenty elements.
        let strided = LayoutDescriptor::Strided(StridedLayout::new(vec![8, 1]));
        assert_eq!(
            strided.buffer_minimums(&shape(&[3, 4]), ElementType::Float32, None, 0),
            vec![BufferMinimum::AtLeast(80)]
        );
    }

    /// Issue #332: an element extent beyond `uint64` still has a representable byte
    /// requirement for a sub-byte type, and that requirement must be stated, not skipped.
    #[test]
    fn an_overflowing_element_extent_still_states_its_byte_requirement() {
        let layout = LayoutDescriptor::BlockPaged(BlockPagedLayout::new(
            8,          // page_size
            1u64 << 61, // num_pages
            0,          // paged_axis
            1,          // num_seqs
            KvRole::Key,
            None,
            BlockTableIndexType::U32,
        ));
        // 2^61 pages * 8 slots * 1 * 1 = 2^64 elements, which no uint64 count can hold;
        // at 4 bits each that is 2^63 bytes, which a uint64 byte_size holds comfortably.
        let minimums = layout.buffer_minimums(&shape(&[16, 1, 1]), ElementType::Int4, None, 0);
        assert_eq!(minimums[0], BufferMinimum::AtLeast(1 << 63));
    }

    /// The same extent in a whole-byte type needs more bytes than `uint64` can name,
    /// which is a property of the descriptor: no buffer table satisfies it.
    #[test]
    fn a_byte_requirement_beyond_uint64_is_unsatisfiable() {
        let layout = LayoutDescriptor::BlockPaged(BlockPagedLayout::new(
            8,
            1u64 << 61,
            0,
            1,
            KvRole::Key,
            None,
            BlockTableIndexType::U32,
        ));
        let minimums = layout.buffer_minimums(&shape(&[16, 1, 1]), ElementType::Float32, None, 0);
        assert_eq!(minimums[0], BufferMinimum::Unsatisfiable);
    }

    /// An empty tensor's data buffer is sized exactly: `data-model.md § Empty Tensors`
    /// permits no unused storage that the layout does not itself require.
    #[test]
    fn an_empty_tensor_sizes_its_data_buffer_exactly() {
        assert_eq!(
            LayoutDescriptor::RowMajor.buffer_minimums(
                &shape(&[0, 2]),
                ElementType::Float32,
                None,
                0
            ),
            vec![BufferMinimum::Exactly(0)]
        );

        // A Morton layout's padding has nothing to pad once the tensor is empty.
        let morton =
            LayoutDescriptor::Morton(crate::layout::MortonLayout::new(vec![1, 1]).unwrap());
        assert_eq!(
            morton.buffer_minimums(&shape(&[0, 2]), ElementType::Float32, None, 0),
            vec![BufferMinimum::Exactly(0)]
        );
    }

    /// A block-paged pool is the extent the spec's own exception names: it is a function
    /// of `num_pages` and `page_size`, so it survives a batch that holds no sequences and
    /// must then be satisfied exactly rather than merely covered.
    #[test]
    fn an_empty_paged_batch_still_requires_its_whole_pool() {
        let layout = LayoutDescriptor::BlockPaged(BlockPagedLayout::new(
            2,
            2,
            0,
            1,
            KvRole::Key,
            None,
            BlockTableIndexType::U32,
        ));
        // Rank 3, as block-paged requires: [batch, num_heads, head_dim].
        let minimums = layout.buffer_minimums(&shape(&[0, 2, 2]), ElementType::Float32, None, 0);
        assert_eq!(
            minimums[0],
            BufferMinimum::Exactly(64),
            "2 pages * 2 slots * (2 * 2 per slot) * 4 bytes"
        );
    }

    #[test]
    fn an_extension_layout_declares_no_sizes() {
        let layout = LayoutDescriptor::Unknown(
            crate::layout::UnknownLayout::new(0x0C, vec![]).expect("valid tag"),
        );
        assert!(layout
            .buffer_minimums(&shape(&[4]), ElementType::Float32, None, 0)
            .is_empty());
    }

    #[test]
    fn buffer_roles_name_the_spec_fields() {
        let csr = LayoutDescriptor::Csr(CsrLayout::new(1));
        assert_eq!(csr.buffer_role(0), "values");
        assert_eq!(csr.buffer_role(1), "col_indices");
        assert_eq!(csr.buffer_role(2), "row_ptr");

        let csf = LayoutDescriptor::Csf(CsfLayout::new(1, vec![0, 1, 2]));
        assert_eq!(csf.buffer_role(1), "pos");
        assert_eq!(csf.buffer_role(2), "crd");
    }
}
