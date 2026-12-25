//! Three-tier validation of a layout against the buffers supplied with it.
//!
//! **The layout object is a declaration; the buffers are evidence. They must agree.**
//!
//! | Tier | Check | Error |
//! |---|---|---|
//! | Shape | rank and shape constraints (CSR rank 2, CSF rank ≥ 3, `len(strides) == rank`) | `InvalidDescriptorError` |
//! | Buffer count | supplied buffers ≥ the layout's required count; quantization indices fall beyond them | `InvalidDescriptorError` |
//! | Buffer size | each buffer as large as the layout's parameters imply | `BufferError` |
//!
//! ## Never reinterpret, never infer
//!
//! `CooLayout(nnz=4)` supplied with a two-element values buffer raises. The
//! descriptor is not silently corrected to `nnz=2`, and it is not accepted as given:
//! it would encode and decode cleanly and hand the consumer an out-of-bounds read.
//! Over-sized buffers are allowed — alignment and padding slack are legitimate.
//!
//! The size a layout implies is its **physical extent**, not its element count: a tiled
//! layout holds whole tiles including boundary padding, and a Morton layout the whole
//! `2^sum(morton_bits)` cube. Checking the smaller number would admit exactly the
//! out-of-bounds read above.
//!
//! ## The one place slack is not allowed
//!
//! An **empty** tensor's data buffer is sized exactly. `data-model.md § Empty Tensors`
//! permits no unused storage that the layout does not itself require, and names the one
//! exception: an extent that survives logical emptiness — a block-paged `page_pool`,
//! which is a function of `num_pages` and `page_size` rather than of `shape[0]` — governs
//! instead, and must then be satisfied exactly rather than merely covered.
//!
//! ## The hole
//!
//! A private or unknown layout has no statically knowable buffer count, so the count
//! and size tiers cannot run for it at all. Nothing in such a descriptor says how
//! many buffers it needs or how large they should be; only its definer knows.

use pyo3::prelude::*;

use hurray_core::descriptor::ExtensionTypeDescriptor;
use hurray_core::{
    buffer_size_bytes_checked, ElementType, LayoutDescriptor, QuantizationDescriptor, Shape,
};

use crate::errors::{BufferError, InvalidDescriptorError};

use super::layout_name;

/// Bytes per `uint64` index element — the element type of every sparse index buffer.
const INDEX_ELEMENT_BYTES: u128 = 8;

/// Run all three tiers for `layout` against the supplied buffer lengths.
pub(crate) fn validate_layout(
    layout: &LayoutDescriptor,
    shape: &Shape,
    element_type: ElementType,
    extension_type: Option<&ExtensionTypeDescriptor>,
    buffer_lens: &[usize],
) -> PyResult<()> {
    // Tier 1 — shape. Core owns every rank and dimension rule; the binding must not
    // grow a second copy of them that can drift.
    layout.validate_against_shape(shape).map_err(|e| {
        InvalidDescriptorError::new_err(format!("layout does not match this tensor's shape: {e}"))
    })?;

    // Tier 2 — buffer count. Core checks this too (Error::BufferTableTooSmall); the
    // binding checks first so the message can say how to supply the rest.
    if let Some(required) = layout.buffer_count() {
        let required = required.get() as usize;
        if buffer_lens.len() < required {
            return Err(InvalidDescriptorError::new_err(format!(
                "a {} layout needs {required} buffer(s), but {} were supplied; pass the \
                 rest via aux_buffers=[...]",
                layout_name(layout),
                buffer_lens.len(),
            )));
        }
    }

    // Tier 3a — the first element must be inside the buffer. A stride vector may reach
    // backwards from the origin, which is legitimate in the format (strided.md: negative
    // strides are valid) but needs a byte_offset that starts past the reversed extent.
    // `hurray.Tensor` writes byte_offset = 0, so a layout whose lowest offset is negative
    // describes bytes before the buffer no matter how large the buffer is, and size alone
    // can never catch it. A reversed axis of extent 1 reaches nothing and is unaffected.
    if let Ok(Some((min_offset, _))) = layout.element_offset_span(shape) {
        if min_offset < 0 {
            return Err(InvalidDescriptorError::new_err(format!(
                "this {} layout addresses element offset {min_offset}, which is before the \
                 start of the buffer; hurray.Tensor places element [0, ..., 0] at byte 0, so \
                 a layout reaching backwards needs a byte_offset this constructor cannot set",
                layout_name(layout),
            )));
        }
    }

    // Tier 3b — buffer size.
    for (index, minimum) in buffer_minimums(layout, shape, element_type, extension_type)
        .into_iter()
        .enumerate()
    {
        let Some(actual) = buffer_lens.get(index).map(|n| *n as u64) else {
            continue;
        };
        match minimum {
            Minimum::Unstated => continue,
            Minimum::AtLeast(minimum) if actual < minimum => {
                return Err(BufferError::new_err(format!(
                    "buffer {index} ({}) is {actual} bytes, but this {} layout implies at \
                     least {minimum}",
                    buffer_role(layout, index),
                    layout_name(layout),
                )));
            }
            Minimum::Exactly(required) if actual != required => {
                return Err(BufferError::new_err(format!(
                    "buffer {index} ({}) is {actual} bytes, but this {} layout requires \
                     exactly {required} for an empty tensor (spec § Empty Tensors permits no \
                     unused storage a layout does not itself require)",
                    buffer_role(layout, index),
                    layout_name(layout),
                )));
            }
            Minimum::Unsatisfiable => {
                return Err(BufferError::new_err(format!(
                    "buffer {index} ({}) needs more bytes than a uint64 byte_size can name \
                     under this {} layout; no buffer table can satisfy this descriptor",
                    buffer_role(layout, index),
                    layout_name(layout),
                )));
            }
            Minimum::Indeterminate => {
                return Err(BufferError::new_err(format!(
                    "buffer {index} ({}) has a size this {} layout determines and this \
                     implementation cannot establish — either the addressing arithmetic \
                     leaves the range it is carried in (issue #343), or the specification \
                     states no extent for this descriptor while its addressing formula \
                     still places elements (issues #289, #291). Refused rather than \
                     accepted unchecked",
                    buffer_role(layout, index),
                    layout_name(layout),
                )));
            }
            Minimum::AtLeast(_) | Minimum::Exactly(_) => {}
        }
    }

    Ok(())
}

/// What a layout says about the size of one of its buffers.
///
/// A plain `Option<u64>` cannot carry this: `None` would mean both "the descriptor does
/// not state this size" and "the arithmetic overflowed", and the second silently disables
/// the check it was meant to make — the more extreme the descriptor, the less it is
/// validated (issue #332).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Minimum {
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
    /// [`Minimum::Unstated`], because the descriptor does state a requirement, and it is
    /// not [`Minimum::Unsatisfiable`], because a buffer may well satisfy it. Treating it
    /// as either would be a claim this code cannot support — so it refuses, which is the
    /// one answer that is honest about not knowing.
    Indeterminate,
}

/// Reject a quantization parameter buffer that overlaps the layout's own buffers.
///
/// `hurray-core` enforces this rule too, at the descriptor seam, and is the backstop for
/// every producer. It runs here as well because this is the seam that knows what the
/// caller passed: the message can name `aux_buffers` and the layout the caller wrote,
/// where core has only the descriptor it was handed.
pub(crate) fn validate_quantization_indices(
    layout: &LayoutDescriptor,
    quantization: &QuantizationDescriptor,
) -> PyResult<()> {
    let Some(owned) = layout.buffer_count() else {
        return Ok(());
    };
    let owned = owned.get() as u32;
    for index in quantization_buffer_indices(quantization) {
        if index < owned {
            return Err(InvalidDescriptorError::new_err(format!(
                "quantization buffer index {index} is inside the {} layout's own \
                 buffers (indices 0..{}); quantization parameters must come after them",
                layout_name(layout),
                owned - 1,
            )));
        }
    }
    Ok(())
}

/// The buffer indices a quantization scheme references.
fn quantization_buffer_indices(q: &QuantizationDescriptor) -> Vec<u32> {
    match q {
        // Per-tensor affine is the one scheme whose parameters are inline.
        QuantizationDescriptor::PerTensorAffine(_) => Vec::new(),
        QuantizationDescriptor::PerChannelAffine(x) => {
            [Some(x.scale_buffer_index()), x.zero_point_buffer_index()]
                .into_iter()
                .flatten()
                .collect()
        }
        QuantizationDescriptor::PerBlockAffine(x) => {
            [Some(x.scale_buffer_index()), x.zero_point_buffer_index()]
                .into_iter()
                .flatten()
                .collect()
        }
        QuantizationDescriptor::Nf4(x) => vec![x.scale_buffer_index()],
        QuantizationDescriptor::Mxfp(x) => vec![x.scale_buffer_index()],
    }
}

/// What the layout implies about each of its buffers' sizes, in table order.
///
/// Every quantity is computed in `uint128` and narrowed once at the end, so an
/// intermediate that leaves `uint64` is reported as [`Minimum::Unsatisfiable`] rather
/// than disabling the check (issue #332).
fn buffer_minimums(
    layout: &LayoutDescriptor,
    shape: &Shape,
    element_type: ElementType,
    extension_type: Option<&ExtensionTypeDescriptor>,
) -> Vec<Minimum> {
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
                return Minimum::Unstated;
            }
            None => buffer_size_bytes_checked(element_type, elements),
        };
        match computed {
            Some(n) => Minimum::AtLeast(n),
            None => Minimum::Unsatisfiable,
        }
    };
    let values = |nnz: u64| bytes(u128::from(nnz));
    let indices = |count: u128| match u64::try_from(count * INDEX_ELEMENT_BYTES) {
        Ok(n) => Minimum::AtLeast(n),
        Err(_) => Minimum::Unsatisfiable,
    };
    // A pointer array has one entry per slice along a dimension, plus one. A dynamic
    // dimension makes that count unknown, not enormous.
    let pointer_array = |dim: Option<&u64>| match dim {
        Some(&d) if d != hurray_core::DYNAMIC => indices(u128::from(d) + 1),
        _ => Minimum::Unstated,
    };

    let mut minimums = match layout {
        // One data buffer, whose extent is the layout's own buffer-size rule — for the
        // padded layouts that is larger than the element count: a tiled layout holds whole
        // tiles, a Morton layout its whole 2^sum(morton_bits) cube (issue #340).
        LayoutDescriptor::RowMajor
        | LayoutDescriptor::ColMajor
        | LayoutDescriptor::Strided(_)
        | LayoutDescriptor::Tiled(_)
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
                Ok(None) => vec![Minimum::Indeterminate],
                // A dynamic dimension is the one error that is genuinely "not yet": the
                // extent is unknowable until it resolves, by design.
                Err(hurray_core::Error::DynamicDimInIndexing { .. }) => vec![Minimum::Unstated],
                // Every other error means core could not carry the arithmetic, not that
                // the descriptor states nothing. Refused rather than skipped (issue #343).
                Err(_) => vec![Minimum::Indeterminate],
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
                minimums.push(if level == 0 {
                    indices(2)
                } else {
                    Minimum::Unstated
                });
                minimums.push(if level + 1 == levels {
                    indices(u128::from(l.nnz))
                } else {
                    Minimum::Unstated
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
                    if dim == hurray_core::DYNAMIC {
                        None
                    } else {
                        acc.checked_mul(u128::from(dim))
                    }
                });
            let pool = match per_page {
                // An unresolved non-paged dimension: the pool's extent is not yet known.
                None if shape.has_dynamic() => Minimum::Unstated,
                // A product of uint64 fields that leaves uint128: the byte size then
                // exceeds 2^125 for every element type this format has.
                None => Minimum::Unsatisfiable,
                Some(per) => match per
                    .checked_mul(u128::from(l.num_pages))
                    .and_then(|n| n.checked_mul(u128::from(l.page_size)))
                {
                    Some(elements) => bytes(elements),
                    None => Minimum::Unsatisfiable,
                },
            };
            let index_bytes = l.block_table_index_type.element_bytes() as u128;
            vec![
                pool,
                Minimum::Unstated,
                match u64::try_from((u128::from(l.num_seqs) + 1) * index_bytes) {
                    Ok(n) => Minimum::AtLeast(n),
                    Err(_) => Minimum::Unsatisfiable,
                },
            ]
        }

        // A composite head owns no buffers; private and unknown layouts declare none
        // whose size this implementation could know.
        _ => Vec::new(),
    };

    // An empty tensor's data buffer is sized exactly, not bounded below
    // (`data-model.md § Empty Tensors`), and `is_empty_tensor` is the predicate to ask:
    // `element_count() == Some(0)` is a product, and a product of a shape like
    // [2^32, 2^32, 0] overflows before it reaches the zero.
    //
    // Block-paged is the only layout this specification version gives an extent that
    // survives logical emptiness, so it keeps whatever the arm above computed. For every
    // other layout the exact requirement is zero whatever that arm could or could not
    // work out — no elements, so nothing to store and nothing to pad.
    if shape.is_empty_tensor() {
        if let Some(first) = minimums.first_mut() {
            *first = match (&layout, *first) {
                (LayoutDescriptor::BlockPaged(_), Minimum::AtLeast(extent)) => {
                    Minimum::Exactly(extent)
                }
                (LayoutDescriptor::BlockPaged(_), other) => other,
                // Exactness MUST NOT weaken a requirement the layout already stated. A
                // sparse layout claiming stored entries over an empty shape states a
                // non-zero one, and replacing it with zero accepted an empty values
                // buffer for a one-element view. Core rejects that descriptor outright
                // (`validate_against_shape`); this arm is what makes the override
                // incapable of causing it in the first place.
                (_, Minimum::AtLeast(0)) | (_, Minimum::Unstated) => Minimum::Exactly(0),
                (_, other) => other,
            };
        }
    }

    minimums
}

/// The spec's name for the buffer at `index` under this layout, for error messages.
fn buffer_role(layout: &LayoutDescriptor, index: usize) -> &'static str {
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

#[cfg(test)]
mod tests {
    use super::*;

    use hurray_core::layout::{
        BlockPagedLayout, BlockTableIndexType, CooLayout, CscLayout, CsrLayout, KvRole,
    };
    use hurray_core::CsfLayout;

    fn shape(dims: &[u64]) -> Shape {
        Shape::new(dims.to_vec()).expect("valid shape")
    }

    #[test]
    fn dense_minimum_is_the_whole_element_grid() {
        let minimums = buffer_minimums(
            &LayoutDescriptor::RowMajor,
            &shape(&[2, 3]),
            ElementType::Float32,
            None,
        );
        assert_eq!(minimums, vec![Minimum::AtLeast(24)]);
    }

    #[test]
    fn coo_sizes_both_of_its_buffers() {
        let layout = LayoutDescriptor::Coo(CooLayout::new(3, false));
        // values: 3 * 4 bytes; indices: 3 * rank * 8 bytes.
        assert_eq!(
            buffer_minimums(&layout, &shape(&[2, 2]), ElementType::Float32, None),
            vec![Minimum::AtLeast(12), Minimum::AtLeast(48)]
        );
    }

    #[test]
    fn csr_row_ptr_has_one_entry_per_row_plus_one() {
        let layout = LayoutDescriptor::Csr(CsrLayout::new(4));
        assert_eq!(
            buffer_minimums(&layout, &shape(&[3, 5]), ElementType::Float32, None),
            vec![
                Minimum::AtLeast(16),
                Minimum::AtLeast(32),
                Minimum::AtLeast(32)
            ]
        );
    }

    #[test]
    fn csc_col_ptr_uses_the_second_dimension() {
        let layout = LayoutDescriptor::Csc(CscLayout::new(4));
        assert_eq!(
            buffer_minimums(&layout, &shape(&[3, 5]), ElementType::Float32, None),
            vec![
                Minimum::AtLeast(16),
                Minimum::AtLeast(32),
                Minimum::AtLeast(48)
            ]
        );
    }

    #[test]
    fn csf_sizes_only_what_the_descriptor_states() {
        let layout = LayoutDescriptor::Csf(CsfLayout::new(4, vec![0, 1, 2]));
        let minimums = buffer_minimums(&layout, &shape(&[2, 3, 4]), ElementType::Float32, None);

        assert_eq!(minimums.len(), 7, "2 * rank + 1 buffers");
        assert_eq!(minimums[0], Minimum::AtLeast(16), "values: nnz * 4 bytes");
        assert_eq!(minimums[1], Minimum::AtLeast(16), "pos_0 is two entries");
        assert_eq!(
            minimums[6],
            Minimum::AtLeast(32),
            "leaf crd: one entry per non-zero"
        );
        // The interior levels depend on counts that live in the buffers themselves.
        assert_eq!(minimums[2], Minimum::Unstated);
        assert_eq!(minimums[3], Minimum::Unstated);
        assert_eq!(minimums[4], Minimum::Unstated);
        assert_eq!(minimums[5], Minimum::Unstated);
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
        let minimums = buffer_minimums(&layout, &shape(&[4, 2]), ElementType::Float32, None);

        // page pool: num_pages * page_size * (dims except the paged axis) * 4 bytes.
        assert_eq!(minimums[0], Minimum::AtLeast(32));

        // block_table's length is seq_ptr[num_seqs] — data, not descriptor.
        assert_eq!(minimums[1], Minimum::Unstated);
        // seq_ptr: (num_seqs + 1) uint32 entries.
        assert_eq!(minimums[2], Minimum::AtLeast(8));
    }

    /// Issue #340: a padded layout's buffer holds its physical extent, which is larger
    /// than the element count whenever a dimension does not fill its padding.
    #[test]
    fn padded_layouts_are_sized_by_their_physical_extent() {
        use hurray_core::layout::{MortonLayout, TiledLayout};

        // Morton [3, 3] with 2 bits per dimension addresses the whole 4x4 cube: 16
        // slots, 64 bytes — not the 36 bytes nine elements would need.
        let morton = LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2]).expect("valid"));
        assert_eq!(
            buffer_minimums(&morton, &shape(&[3, 3]), ElementType::Float32, None),
            vec![Minimum::AtLeast(64)]
        );

        // Tiled [6, 8] in 4x5 tiles is a 2x2 grid of 20-element tiles: 80 elements.
        let tiled = LayoutDescriptor::Tiled(Box::new(
            TiledLayout::new(vec![4, 5], 0x01, 0x01, None, None, None).expect("valid"),
        ));
        assert_eq!(
            buffer_minimums(&tiled, &shape(&[6, 8]), ElementType::Float32, None),
            vec![Minimum::AtLeast(320)]
        );
    }

    /// A strided layout's buffer spans the reach of its strides, which exceeds the
    /// element count as soon as a stride skips.
    #[test]
    fn a_strided_layout_is_sized_by_its_span() {
        use hurray_core::layout::StridedLayout;

        // Strides [8, 1] over [3, 4] reach offset 8*2 + 3 = 19, so twenty elements.
        let strided = LayoutDescriptor::Strided(StridedLayout::new(vec![8, 1]));
        assert_eq!(
            buffer_minimums(&strided, &shape(&[3, 4]), ElementType::Float32, None),
            vec![Minimum::AtLeast(80)]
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
        let minimums = buffer_minimums(&layout, &shape(&[16, 1, 1]), ElementType::Int4, None);
        assert_eq!(minimums[0], Minimum::AtLeast(1 << 63));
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
        let minimums = buffer_minimums(&layout, &shape(&[16, 1, 1]), ElementType::Float32, None);
        assert_eq!(minimums[0], Minimum::Unsatisfiable);
    }

    /// An empty tensor's data buffer is sized exactly: `data-model.md § Empty Tensors`
    /// permits no unused storage that the layout does not itself require.
    #[test]
    fn an_empty_tensor_sizes_its_data_buffer_exactly() {
        assert_eq!(
            buffer_minimums(
                &LayoutDescriptor::RowMajor,
                &shape(&[0, 2]),
                ElementType::Float32,
                None
            ),
            vec![Minimum::Exactly(0)]
        );

        // A Morton layout's padding has nothing to pad once the tensor is empty.
        let morton =
            LayoutDescriptor::Morton(hurray_core::layout::MortonLayout::new(vec![1, 1]).unwrap());
        assert_eq!(
            buffer_minimums(&morton, &shape(&[0, 2]), ElementType::Float32, None),
            vec![Minimum::Exactly(0)]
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
        let minimums = buffer_minimums(&layout, &shape(&[0, 2, 2]), ElementType::Float32, None);
        assert_eq!(
            minimums[0],
            Minimum::Exactly(64),
            "2 pages * 2 slots * (2 * 2 per slot) * 4 bytes"
        );
    }

    #[test]
    fn an_extension_layout_declares_no_sizes() {
        let layout = LayoutDescriptor::Unknown(
            hurray_core::layout::UnknownLayout::new(0x0C, vec![]).expect("valid tag"),
        );
        assert!(buffer_minimums(&layout, &shape(&[4]), ElementType::Float32, None).is_empty());
    }

    #[test]
    fn buffer_roles_name_the_spec_fields() {
        let csr = LayoutDescriptor::Csr(CsrLayout::new(1));
        assert_eq!(buffer_role(&csr, 0), "values");
        assert_eq!(buffer_role(&csr, 1), "col_indices");
        assert_eq!(buffer_role(&csr, 2), "row_ptr");

        let csf = LayoutDescriptor::Csf(CsfLayout::new(1, vec![0, 1, 2]));
        assert_eq!(buffer_role(&csf, 1), "pos");
        assert_eq!(buffer_role(&csf, 2), "crd");
    }
}
