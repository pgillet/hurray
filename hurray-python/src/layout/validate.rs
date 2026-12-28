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
//! The sizes themselves come from `hurray_core::layout::LayoutDescriptor::buffer_minimums`,
//! which is where that arithmetic lives for every consumer (issue #349). What stays here is
//! the *messages*: this is the seam that knows what the caller passed, so it can name
//! `aux_buffers` and the buffer's role where core has only the descriptor it was handed.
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
use hurray_core::layout::BufferMinimum;
use hurray_core::{ElementType, LayoutDescriptor, QuantizationDescriptor, Shape};

use crate::errors::{BufferError, InvalidDescriptorError};

use super::layout_name;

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
    for (index, minimum) in layout
        // `hurray-core` owns this arithmetic (issue #349). The binding keeps the messages:
        // it is the seam that knows what the caller passed, and can name `aux_buffers` and
        // the buffer's role where core has only the descriptor it was handed.
        // `byte_offset` is 0: `hurray.Tensor` places element [0, …, 0] at byte 0, which is
        // also why Tier 3a above refuses a layout reaching backwards rather than asking for
        // the offset such a layout would need.
        .buffer_minimums(shape, element_type, extension_type, 0)
        .into_iter()
        .enumerate()
    {
        let Some(actual) = buffer_lens.get(index).map(|n| *n as u64) else {
            continue;
        };
        match minimum {
            BufferMinimum::Unstated => continue,
            BufferMinimum::AtLeast(minimum) if actual < minimum => {
                return Err(BufferError::new_err(format!(
                    "buffer {index} ({}) is {actual} bytes, but this {} layout implies at \
                     least {minimum}",
                    layout.buffer_role(index),
                    layout_name(layout),
                )));
            }
            BufferMinimum::Exactly(required) if actual != required => {
                return Err(BufferError::new_err(format!(
                    "buffer {index} ({}) is {actual} bytes, but this {} layout requires \
                     exactly {required} for an empty tensor (spec § Empty Tensors permits no \
                     unused storage a layout does not itself require)",
                    layout.buffer_role(index),
                    layout_name(layout),
                )));
            }
            BufferMinimum::Unsatisfiable => {
                return Err(BufferError::new_err(format!(
                    "buffer {index} ({}) needs more bytes than a uint64 byte_size can name \
                     under this {} layout; no buffer table can satisfy this descriptor",
                    layout.buffer_role(index),
                    layout_name(layout),
                )));
            }
            BufferMinimum::Indeterminate => {
                return Err(BufferError::new_err(format!(
                    "buffer {index} ({}) has a size this {} layout determines and this \
                     implementation cannot establish — either the addressing arithmetic \
                     leaves the range it is carried in (issue #343), or the specification \
                     states no extent for this descriptor while its addressing formula \
                     still places elements (issues #289, #291). Refused rather than \
                     accepted unchecked",
                    layout.buffer_role(index),
                    layout_name(layout),
                )));
            }
            BufferMinimum::AtLeast(_) | BufferMinimum::Exactly(_) => {}
        }
    }

    Ok(())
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
