//! Tensor descriptor — binary encoding and decoding.
//!
//! The [`TensorDescriptor`] type is the top-level carrier for all metadata
//! required to interpret a tensor's data buffer: element type, rank, shape,
//! memory layout, buffer handles, and optional quantization, shard, statistics,
//! and extension-type annotations.
//!
//! # Wire format
//!
//! Defined in `docs/spec/metadata.md`. Fixed header (20 bytes) followed by
//! variable-length core fields, layout-specific payload, buffer table, and
//! up to four optional sections selected by the `flags` bitmask.
//!
//! # Examples
//!
//! ```
//! use hurray_core::{
//!     BufferHandle, DeviceTag, ElementType, Shape, SyncMode, MIN_BUFFER_ALIGNMENT,
//!     descriptor::TensorDescriptor,
//!     layout::LayoutDescriptor,
//! };
//!
//! // Build a float32 [3, 4] row-major tensor descriptor (the spec's worked example).
//! let shape = Shape::new(vec![3, 4]).unwrap();
//! let buffer = BufferHandle::new(192, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced).unwrap();
//! let desc = TensorDescriptor::new(
//!     1, 0,
//!     ElementType::Float32,
//!     shape,
//!     0,
//!     LayoutDescriptor::RowMajor,
//!     vec![buffer],
//!     None, None, None, None,
//! ).unwrap();
//!
//! let encoded = desc.encode().unwrap();
//! assert_eq!(encoded.len(), 61); // spec worked example is 61 bytes
//!
//! let decoded = TensorDescriptor::decode(&encoded).unwrap();
//! assert_eq!(decoded, desc);
//! ```

// ── Sub-modules ───────────────────────────────────────────────────────────────

pub mod composite_member;
pub(crate) mod cursor;
mod decode;
mod encode;
pub mod ext_type;
pub mod layout_codec;
pub mod shard;
pub mod statistics;

// Internal type alias used by encode.rs / decode.rs to import TensorDescriptor
// without a circular path.
pub(crate) mod mod_types {
    pub(crate) use super::{DescriptorFlags, TensorDescriptor, RESERVED_FLAGS_MASK};
}

// ── Public re-exports ─────────────────────────────────────────────────────────

pub use composite_member::{CompositeMemberDescriptor, MemberRole};
pub use ext_type::ExtensionTypeDescriptor;
pub use shard::ShardDescriptor;
pub use statistics::{Statistics, StatisticsMask};

// ── Constants ─────────────────────────────────────────────────────────────────

/// Magic bytes that open every Hurray tensor descriptor: ASCII `"HRRY"`.
///
/// ```
/// use hurray_core::descriptor::MAGIC;
/// assert_eq!(&MAGIC, b"HRRY");
/// ```
pub const MAGIC: [u8; 4] = *b"HRRY";

/// Current major version of the descriptor format.
pub const DESCRIPTOR_VERSION_MAJOR: u8 = 1;

/// Current minor version of the descriptor format.
pub const DESCRIPTOR_VERSION_MINOR: u8 = 0;

/// Minimum valid value for the `descriptor_length` field (= fixed header size).
pub(crate) const MIN_DESCRIPTOR_LEN: u32 = 20;

/// Bitmask of all reserved flag bits (bits 5–31). Readers MUST reject descriptors
/// with any reserved bit set.
pub(crate) const RESERVED_FLAGS_MASK: u32 = !0x1F;

// ── DescriptorFlags ───────────────────────────────────────────────────────────

/// Descriptor flags bitmask (wire field `flags`, offset 10 in the fixed header).
///
/// Each bit selects an optional section that follows the buffer table. Bits 4–31
/// are reserved and MUST be `0`.
///
/// # Examples
///
/// ```
/// use hurray_core::descriptor::DescriptorFlags;
///
/// let f = DescriptorFlags(DescriptorFlags::HAS_QUANTIZATION | DescriptorFlags::HAS_SHARD);
/// assert!(f.has_quantization());
/// assert!(f.has_shard());
/// assert!(!f.has_statistics());
/// assert!(!f.has_extension_type());
/// assert!(!f.has_composite_member());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DescriptorFlags(pub u32);

impl DescriptorFlags {
    /// Bit 0: quantization section is present.
    pub const HAS_QUANTIZATION: u32 = 1 << 0;
    /// Bit 1: shard section is present.
    pub const HAS_SHARD: u32 = 1 << 1;
    /// Bit 2: extension type section is present.
    pub const HAS_EXTENSION_TYPE: u32 = 1 << 2;
    /// Bit 3: statistics section is present.
    pub const HAS_STATISTICS: u32 = 1 << 3;
    /// Bit 4: Composite Member section is present. Set on the members of an
    /// overlay composite; see `docs/spec/layouts/composite.md`.
    pub const HAS_COMPOSITE_MEMBER: u32 = 1 << 4;

    /// Returns `true` if the `HAS_QUANTIZATION` bit is set.
    #[inline]
    pub fn has_quantization(self) -> bool {
        self.0 & Self::HAS_QUANTIZATION != 0
    }

    /// Returns `true` if the `HAS_SHARD` bit is set.
    #[inline]
    pub fn has_shard(self) -> bool {
        self.0 & Self::HAS_SHARD != 0
    }

    /// Returns `true` if the `HAS_EXTENSION_TYPE` bit is set.
    #[inline]
    pub fn has_extension_type(self) -> bool {
        self.0 & Self::HAS_EXTENSION_TYPE != 0
    }

    /// Returns `true` if the `HAS_STATISTICS` bit is set.
    #[inline]
    pub fn has_statistics(self) -> bool {
        self.0 & Self::HAS_STATISTICS != 0
    }

    /// Returns `true` if the `HAS_COMPOSITE_MEMBER` bit is set.
    #[inline]
    pub fn has_composite_member(self) -> bool {
        self.0 & Self::HAS_COMPOSITE_MEMBER != 0
    }
}

// ── TensorDescriptor ──────────────────────────────────────────────────────────

use crate::descriptor::composite_member::CompositeMemberDescriptor as CompositeMemberDesc;
use crate::descriptor::ext_type::ExtensionTypeDescriptor as ExtDesc;
use crate::descriptor::shard::ShardDescriptor as ShardDesc;
use crate::descriptor::statistics::Statistics as Stats;
use crate::layout::BufferMinimum;
use crate::quantization::{
    param_buffer_indices, QuantizationDescriptor, QuantizationHeader, QuantizationSchemeTag,
};
use crate::{BufferHandle, ElementType, Error, LayoutDescriptor, Result, Shape};

/// The top-level tensor descriptor carrying all metadata required to interpret
/// a tensor's data buffer.
///
/// Construct via [`TensorDescriptor::new`], encode to bytes with
/// [`TensorDescriptor::encode`], and decode from bytes with
/// [`TensorDescriptor::decode`].
///
/// Derives `PartialEq` but NOT `Eq` — the `statistics` field may contain `f64`
/// values, and NaN semantics make `Eq` unsound for those fields.
///
/// # Examples
///
/// ```
/// use hurray_core::{
///     BufferHandle, DeviceTag, ElementType, Shape, SyncMode, MIN_BUFFER_ALIGNMENT,
///     descriptor::TensorDescriptor,
///     layout::LayoutDescriptor,
/// };
///
/// let shape  = Shape::new(vec![3u64, 4]).unwrap();
/// let buffer = BufferHandle::new(192, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced).unwrap();
/// let desc   = TensorDescriptor::new(
///     1, 0,
///     ElementType::Float32,
///     shape,
///     0,
///     LayoutDescriptor::RowMajor,
///     vec![buffer],
///     None, None, None, None,
/// ).unwrap();
///
/// assert_eq!(desc.version_major, 1);
/// assert_eq!(desc.element_type, ElementType::Float32);
/// assert_eq!(desc.shape.rank(), 2);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct TensorDescriptor {
    /// Major format version stored in the wire header.
    pub version_major: u8,
    /// Minor format version stored in the wire header.
    pub version_minor: u8,
    /// Element type tag for this tensor's data.
    pub element_type: ElementType,
    /// Tensor shape (rank and dimension sizes).
    pub shape: Shape,
    /// Byte offset from the start of buffer 0 to logical element `[0,…,0]`.
    pub byte_offset: u64,
    /// Memory layout descriptor.
    pub layout: LayoutDescriptor,
    /// Buffer handles (at least one required).
    pub buffers: Vec<BufferHandle>,
    /// Raw quantization payload (opaque `quantization_descriptor` bytes).
    ///
    /// When present the bytes are stored verbatim; typed decode is not performed
    /// in this layer (design decision: typed quantization decode is deferred to
    /// a higher layer that has schema context).
    pub quantization: Option<Vec<u8>>,
    /// Shard annotation (this tensor is a sub-region of a larger parent).
    pub shard: Option<ShardDesc>,
    /// Advisory statistics about the tensor's data buffer.
    pub statistics: Option<Stats>,
    /// Extension type descriptor (present iff `type_tag` is in `0xF0`–`0xFE`).
    pub extension_type: Option<ExtDesc>,
    /// Composite Member section (this tensor's role within an enclosing overlay
    /// composite). `None` by default; set via [`TensorDescriptor::with_composite_member`].
    ///
    /// Not a [`TensorDescriptor::new`] parameter — a composite head declares
    /// `member_count` before its members exist, so member-role assignment is
    /// necessarily a post-construction, opt-in step (see ADR-027).
    pub composite_member: Option<CompositeMemberDesc>,
}

/// The axis a scheme quantizes along, or `None` for a scheme that quantizes no axis.
///
/// Per-tensor affine is the `None`: its parameters describe the whole tensor, so there is
/// no axis to bound against the rank, and reading its reserved field as an axis would
/// invent a constraint the spec does not state.
fn quantized_axis(desc: &QuantizationDescriptor) -> Option<u32> {
    match desc {
        QuantizationDescriptor::PerTensorAffine(_) => None,
        QuantizationDescriptor::PerChannelAffine(x) => Some(x.axis()),
        QuantizationDescriptor::PerBlockAffine(x) => Some(x.axis()),
        QuantizationDescriptor::Nf4(x) => Some(x.axis()),
        QuantizationDescriptor::Mxfp(x) => Some(x.axis()),
    }
}

impl TensorDescriptor {
    /// Creates a new [`TensorDescriptor`], validating invariants.
    ///
    /// # Errors
    ///
    /// - [`Error::EmptyBufferTable`] — `buffers` is empty (and `layout` is not the
    ///   composite head, `layout_tag = 0x0B`, for which an empty buffer table is
    ///   the *only* valid table — see [`Error::CompositeHeadHasBuffers`]).
    /// - [`Error::CompositeHeadHasBuffers`] — `layout` is the composite head but
    ///   `buffers` is non-empty.
    /// - [`Error::CompositeHeadHasByteOffset`] — `layout` is the composite head but
    ///   `byte_offset != 0`.
    /// - [`Error::CompositeHeadHasQuantization`] — `layout` is the composite head but
    ///   `quantization` is `Some`.
    /// - [`Error::BufferTableTooSmall`] — `buffers` holds fewer entries than `layout`
    ///   requires (a minimum: quantization parameters occupy the entries above them).
    /// - [`Error::QuantizationBufferAliasesLayout`] — a quantization-parameter buffer
    ///   index falls inside the layout's own buffers.
    /// - [`Error::ExtensionTypeFlagMismatch`] — `extension_type` is `Some` but
    ///   `element_type.tag()` is not in `0xF0`–`0xFE`, or vice-versa.
    /// - [`Error::InvalidShape`] — `shard.parent_shape.len() != shape.rank()`.
    /// - [`Error::InvalidLayout`] — a block-paged or CSF layout carries a `shard` descriptor
    ///   (spec § Sharding).
    /// - [`Error::InvalidQuantization`] — a block-paged layout carries a `quantization`
    ///   descriptor incompatible with the paged layout (spec § Quantization Compatibility).
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::{
    ///     BufferHandle, DeviceTag, ElementType, Shape, SyncMode, MIN_BUFFER_ALIGNMENT,
    ///     descriptor::TensorDescriptor,
    ///     layout::LayoutDescriptor,
    /// };
    ///
    /// let shape  = Shape::new(vec![2u64, 3]).unwrap();
    /// let buffer = BufferHandle::new(64, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced).unwrap();
    /// let desc   = TensorDescriptor::new(
    ///     1, 0, ElementType::Float32, shape, 0,
    ///     LayoutDescriptor::RowMajor, vec![buffer],
    ///     None, None, None, None,
    /// ).unwrap();
    /// assert_eq!(desc.buffers.len(), 1);
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        version_major: u8,
        version_minor: u8,
        element_type: ElementType,
        shape: Shape,
        byte_offset: u64,
        layout: LayoutDescriptor,
        buffers: Vec<BufferHandle>,
        quantization: Option<Vec<u8>>,
        shard: Option<ShardDesc>,
        statistics: Option<Stats>,
        extension_type: Option<ExtDesc>,
    ) -> Result<Self> {
        // Invariant (ADR-027 D-1): buffer_count == 0 is allowed only for the composite
        // head (layout_tag 0x0B), which owns no data. A composite head additionally MUST
        // have byte_offset == 0 and MUST NOT carry a quantization section — checked here,
        // the seam where layout, buffers, byte_offset, and quantization are all in hand.
        let is_composite_head = matches!(&layout, LayoutDescriptor::Composite(_));
        if is_composite_head {
            if !buffers.is_empty() {
                return Err(Error::CompositeHeadHasBuffers {
                    count: buffers.len().min(u8::MAX as usize) as u8,
                });
            }
            if byte_offset != 0 {
                return Err(Error::CompositeHeadHasByteOffset { byte_offset });
            }
            if quantization.is_some() {
                return Err(Error::CompositeHeadHasQuantization);
            }
        } else if buffers.is_empty() {
            return Err(Error::EmptyBufferTable);
        }

        // Invariant: buffer_count fits in uint8 (wire field ceiling is 255).
        if buffers.len() > 255 {
            return Err(Error::InvalidLayout(format!(
                "buffer_count {} exceeds the maximum of 255 (uint8 ceiling)",
                buffers.len()
            )));
        }

        // The layout's own rules against this shape — rank constraints, index-length
        // constraints, and the bound on a sparse layout's stored-entry count. Core had
        // never called this from either construction path, so every one of those rules was
        // enforced for a Python caller and for nobody else; a descriptor built here or
        // decoded off the wire could claim a stored entry at a coordinate that does not
        // exist, and a component view over it promises a consumer an element that is not
        // there.
        layout.validate_against_shape(&shape)?;

        // Invariant: the table holds at least the buffers the layout names. A minimum,
        // not an equality — quantization parameters occupy the entries above them.
        if let Some(required) = layout.buffer_count() {
            if buffers.len() < required.get() as usize {
                return Err(Error::BufferTableTooSmall {
                    layout_tag: layout.tag(),
                    required: required.get(),
                    // The 255 ceiling above already bounds this.
                    actual: buffers.len() as u8,
                });
            }
        }

        // Invariant: HAS_EXTENSION_TYPE ↔ type_tag in 0xF0–0xFE.
        let is_ext_tag = matches!(element_type.tag(), 0xF0..=0xFE);
        let has_ext = extension_type.is_some();
        if is_ext_tag != has_ext {
            return Err(Error::ExtensionTypeFlagMismatch {
                flag_set: has_ext,
                type_tag: element_type.tag(),
                type_tag_in_range: if is_ext_tag {
                    "in 0xF0-0xFE"
                } else {
                    "not in 0xF0-0xFE"
                },
            });
        }

        // Invariant: shard rank matches tensor rank.
        if let Some(s) = &shard {
            if s.parent_shape.len() != shape.rank() {
                return Err(Error::InvalidShape(format!(
                    "shard.parent_shape.len() ({}) != shape.rank() ({})",
                    s.parent_shape.len(),
                    shape.rank()
                )));
            }

            // Spec (block-paged.md § Sharding): a block-paged descriptor MUST NOT
            // carry a shard descriptor. Enforced here — the cross-section seam where
            // both layout and shard are decoded — rather than in the layout codec.
            if matches!(&layout, LayoutDescriptor::BlockPaged(_)) {
                return Err(Error::InvalidLayout(
                    "block-paged layout MUST NOT carry a shard descriptor (spec § Sharding)"
                        .to_string(),
                ));
            }

            // Spec (csf.md § Sharding): a CSF descriptor MUST NOT carry a shard
            // descriptor in this version. Same cross-section seam as block-paged.
            if matches!(&layout, LayoutDescriptor::Csf(_)) {
                return Err(Error::InvalidLayout(
                    "CSF layout MUST NOT carry a shard descriptor (spec § Sharding)".to_string(),
                ));
            }
        }

        // The quantization section is decoded here for every layout, not only the paged
        // one: this is the single seam where the typed layout and the raw quantization
        // bytes are both in hand, and both rules below need them together. (The bytes are
        // stored raw on the descriptor, mirroring the shard rejections above.)
        //
        // Which tags are decoded, and which travel opaque, is three rules rather than one:
        //
        // 1. A section shorter than the fixed 4-byte header is not a quantization section
        //    at all, and 0x00 / 0xFF are permanently reserved (quantization.md § Scheme
        //    Tag Registry). Neither is an extension scheme, so both are rejected whatever
        //    the layout — no reading of the spec makes either valid.
        // 2. A tag this crate knows is decoded, for every layout, so the rules below can
        //    be evaluated against it.
        // 3. Any other tag (unallocated, reserved, private) has a payload the spec puts
        //    out of band (§ Extension Schemes), so no rule below can be evaluated for it.
        //    It stays opaque — EXCEPT under a block-paged layout, whose own compatibility
        //    rules then could not be checked either; refusing there is what this crate has
        //    always done for that layout, and it stands pending issue #342.
        let known_scheme = match &quantization {
            None => None,
            Some(q) => {
                if q.len() < QuantizationHeader::LEN {
                    return Err(Error::QuantizationDescriptorTooShort {
                        found: q.len(),
                        needed: QuantizationHeader::LEN,
                    });
                }
                let tag_byte = q[0];
                if tag_byte == 0x00 || tag_byte == 0xFF {
                    return Err(Error::InvalidQuantizationSchemeTag(tag_byte));
                }
                match QuantizationSchemeTag::from_byte(tag_byte) {
                    Ok(_) => Some(QuantizationDescriptor::decode(q)?.0),
                    Err(e) if matches!(&layout, LayoutDescriptor::BlockPaged(_)) => return Err(e),
                    Err(_) => None,
                }
            }
        };
        if let Some(qd) = &known_scheme {
            // Spec (quantization.md § Buffer Table Placement Rules 1–2): a parameter
            // buffer MUST NOT occupy an entry the layout itself uses. Core knew only the
            // data-buffer half of this rule; the layout's own count is what generalizes
            // it to CSR's row_ptr or a paged block table.
            if let Some(owned) = layout.buffer_count() {
                for index in param_buffer_indices(qd) {
                    if index < u32::from(owned.get()) {
                        return Err(Error::QuantizationBufferAliasesLayout {
                            index,
                            layout_buffer_count: owned.get(),
                        });
                    }
                }
            }

            // Spec (quantization.md § Buffer Table Placement Rules 2 and 4): a parameter
            // index must name an entry that exists, must not be the data buffer, and must
            // sit on the data buffer's device. The helper for all three has existed since
            // Layer 2, and nothing called it from the one seam that holds the buffer table.
            crate::quantization::validate_buffer_placement(qd, &buffers, 0)?;

            // Spec (per-channel-affine.md § Validity Constraints and its siblings): the
            // quantized axis MUST be within the tensor's rank. A scheme descriptor cannot
            // check this for itself — it does not know the shape — so this is the only
            // seam where it can be checked at all.
            if let Some(axis) = quantized_axis(qd) {
                crate::quantization::validate_axis(axis, shape.rank() as u32)?;
                // Every axis-bearing scheme additionally requires that dimension to be
                // resolved (per-channel-affine.md § Validity Constraints and the same
                // line in per-block-affine.md, nf4.md and mxfp.md): the parameter count
                // is a function of `shape[axis]`, so a dynamic one sizes nothing.
                if shape.dims().get(axis as usize) == Some(&crate::DYNAMIC) {
                    return Err(Error::InvalidQuantization(format!(
                        "quantized axis {axis} is a dynamic dimension; this scheme's parameter count is a \
                         function of shape[{axis}], which must be resolved before the \
                         descriptor is written"
                    )));
                }
            }

            // Spec (block-paged.md § Quantization Compatibility): a block-paged layout
            // carrying a quantization descriptor must use a quant axis/block_size
            // compatible with the paged layout.
            if let LayoutDescriptor::BlockPaged(bp) = &layout {
                let block_size = match qd {
                    QuantizationDescriptor::PerBlockAffine(x) => x.block_size(),
                    QuantizationDescriptor::Nf4(x) => x.block_size(),
                    QuantizationDescriptor::Mxfp(x) => x.block_size(),
                    QuantizationDescriptor::PerChannelAffine(_)
                    | QuantizationDescriptor::PerTensorAffine(_) => 0,
                };
                // Per-tensor affine quantizes no axis; the paged rule reads that as axis 0.
                let axis = quantized_axis(qd).unwrap_or(0);
                bp.validate_quantization_compatibility(qd.scheme_tag().tag(), axis, block_size)?;

                // Spec (block-paged.md § Paged-Axis Quantization Parameters rule 1.1):
                // per-tensor-affine carries its parameters inline, so a paged tensor using
                // it names exactly the three layout buffers and nothing more. Reported as
                // InvalidLayout rather than a cardinality variant: the bound comes from the
                // layout and the scheme together, not from the layout alone.
                if matches!(qd, QuantizationDescriptor::PerTensorAffine(_)) && buffers.len() != 3 {
                    return Err(Error::InvalidLayout(format!(
                        "a block-paged tensor with per-tensor-affine quantization MUST have \
                         exactly 3 buffers (spec § Paged-Axis Quantization Parameters), found {}",
                        buffers.len()
                    )));
                }
            }
        }

        // Last, and deliberately: **structure, then emptiness, then arithmetic**. Every
        // rule above is about what the descriptor *says* — a rank, a prohibition, a flag
        // pairing — and a caller whose descriptor breaks one of those is better told that
        // than told a byte count. A size is the arithmetic consequence of the structure,
        // so it is checked once the structure is known to hold (the ordering #344's review
        // settled, and the reason the block-paged sharding prohibition still reports
        // itself rather than its pool size).
        // Invariant: every buffer is the size the layout's own parameters imply. Core knew
        // how many buffers a layout needs and not how large they must be, so a `CooLayout`
        // declaring ten stored entries over a four-byte `values` buffer was valid here and
        // invalid in `hurray-python`, which had the arithmetic (issue #349). A lower bound
        // except where the specification permits no slack, which `BufferMinimum` is what
        // distinguishes.
        // Invariant: a layout that reaches its first element through an index structure
        // requires `byte_offset` to be 0 — there is no element for an offset to point at,
        // and honouring one would invent an addressing rule the format does not have.
        // `memory-layout.md § byte_offset` names the sparse four **and** the indirect family
        // in one sentence, and `block-paged.md § byte_offset` repeats it; keying this on a
        // stored-entry count covered the first group and silently left block-paged out,
        // which is a different property of a layout (issues #350, finding H352-04).
        if layout.requires_zero_byte_offset() && !layout.is_virtual() && byte_offset != 0 {
            return Err(Error::InvalidLayout(format!(
                "layout 0x{:02X} requires byte_offset = 0, found {byte_offset}: this \
                 layout reaches its first element through an index structure, not at a \
                 fixed offset (memory-layout.md § byte_offset)",
                layout.tag(),
            )));
        }

        // Invariant: the anchor itself is inside buffer 0. `metadata.md § byte_offset`
        // states it without reference to anything else — "MUST be less than or equal to the
        // byte size of buffer 0" — so it is decidable whatever the shape, the strides or
        // the packing, and it is checked here rather than through the per-buffer minimums
        // below: those report `Unstated` for an unresolved dimension and `Indeterminate`
        // for an extent this implementation cannot compute, and both skip, so a descriptor
        // whose anchor was already past its buffer was accepted on the strength of an
        // extent nobody could establish (finding H352-01). No resolution of a dynamic
        // dimension can make such an anchor valid.
        //
        // A layout owning no buffer is exempt: a composite head has an empty table and a
        // `byte_offset` its own rule has already forced to 0.
        if let Some(first) = buffers.first() {
            if byte_offset > first.byte_size() {
                return Err(Error::InvalidLayout(format!(
                    "byte_offset is {byte_offset}, past the end of buffer 0, which holds {} \
                     byte(s): metadata.md § byte_offset requires the offset to be within \
                     that buffer whether or not an element follows it",
                    first.byte_size(),
                )));
            }
        }

        // Invariant: the layout MUST NOT reach **below** its buffer either. A negative
        // stride reverses an axis, so element `[0, …, 0]` is not the lowest address the
        // tensor touches, and `memory-layout.md § Buffer Size for Packed Strided Layouts`
        // states the bound as a bit position: `anchor_bit + offset_min × B` MUST NOT be
        // negative, where the anchor is `byte_offset × 8`. "A reader MUST reject a
        // descriptor that violates either constraint" — the other being the size, below.
        // A tensor that addresses nothing has no such offset and is exempt.
        if !shape.is_empty_tensor() {
            if let Ok(Some((offset_min, _))) = layout.element_offset_span(&shape) {
                let bits = match &extension_type {
                    // An extension type's width is in its section: `element_type.bit_width()`
                    // reports 0 as a sentinel for one.
                    Some(ext) => ext.bit_width,
                    None => element_type.bit_width(),
                };
                let lowest =
                    i128::from(byte_offset) * 8 + i128::from(offset_min) * i128::from(bits);
                if lowest < 0 {
                    return Err(Error::InvalidLayout(format!(
                        "layout 0x{:02X} reaches {} bit(s) below the start of its buffer: \
                         element offset {offset_min} at a byte_offset of {byte_offset} \
                         addresses memory before buffer 0 (memory-layout.md § Buffer Size \
                         for Packed Strided Layouts)",
                        layout.tag(),
                        -lowest,
                    )));
                }
            }
        }

        let minimums =
            layout.buffer_minimums(&shape, element_type, extension_type.as_ref(), byte_offset);
        for (index, minimum) in minimums.iter().copied().enumerate() {
            let Some(handle) = buffers.get(index) else {
                // Fewer buffers than the layout names is the check above, and for a layout
                // with no stated count there is nothing to measure against.
                break;
            };
            let declared = handle.byte_size();
            let (needed, exact) = match minimum {
                BufferMinimum::Unstated => continue,
                BufferMinimum::AtLeast(needed) => (needed, false),
                BufferMinimum::Exactly(needed) => (needed, true),
                // A requirement that exceeds what a `uint64 byte_size` can name is a
                // property of the **descriptor**: no buffer table can satisfy it, whatever
                // the caller passes, so it is refused here.
                BufferMinimum::Unsatisfiable => {
                    return Err(Error::BufferSizeNotEstablished {
                        index,
                        role: layout.buffer_role(index),
                        layout_tag: layout.tag(),
                        reason: "exceeds what a uint64 byte_size can name, so no buffer \
                                 table can satisfy this descriptor",
                    })
                }
                // A requirement *this implementation* cannot compute is not evidence that
                // the descriptor is wrong, and refusing it here would make core unable to
                // represent a tensor the specification permits — a tiled layout with a
                // strided tile grid is conforming, and only its buffer *size* is unstated
                // (issues #289, #291, #343). Skipped, so that a consumer which never reads
                // the data — the C field accessors, a descriptor inspector — still works
                // with one. `hurray-python` refuses the same case, and the difference is
                // the seam: that constructor is handing a caller a view over real memory,
                // and an unchecked view is the thing it exists to prevent.
                BufferMinimum::Indeterminate => continue,
            };
            if if exact {
                declared != needed
            } else {
                declared < needed
            } {
                return Err(Error::BufferTooSmall {
                    index,
                    role: layout.buffer_role(index),
                    layout_tag: layout.tag(),
                    needed,
                    declared,
                    exact,
                });
            }
        }

        // Invariant: the **origin element** fits — the fallback for a layout whose complete
        // requirement the loop above could not use.
        //
        // The anchor bound says the offset is inside buffer 0; it does not say that the
        // element sitting there is. For a layout that addresses element `[0, …, 0]` at the
        // anchor — every dense one — and a shape statically known to be non-empty, that
        // element's storage is a bound this implementation can always establish, whatever it
        // can or cannot work out about the *complete* extent: `float32` over a `[8, 8]` tiled
        // tensor begins at the anchor whichever way issues #289 and #291 are resolved, and at
        // `byte_offset` 64 of a 64-byte buffer not even that element is addressable
        // (finding H352-05).
        //
        // **A fallback, not a precedence.** Where the complete requirement *is* a number the
        // loop has already checked it, and it is the stronger bound as well as the more
        // useful message — telling a caller the origin's 3 bytes when its tensor needs 96 is
        // a minimum nobody can act on. So this runs only where that requirement was not a
        // number.
        //
        // Deliberately narrow, and each exclusion is a different reason:
        //
        // - an **empty** tensor has no origin element (and `byte_offset` there is #304's
        //   question, which this does not adjudicate);
        // - a shape with a **dynamic** dimension has no settled answer about emptiness yet;
        // - **sparse, indirect and virtual** layouts do not reach their first element
        //   through this anchor at all, which is why they require it to be 0;
        // - a **private or unknown** layout's addressing is not ours to assume.
        let unestablished = matches!(
            minimums.first(),
            None | Some(BufferMinimum::Unstated) | Some(BufferMinimum::Indeterminate)
        );
        let addresses_origin_at_the_anchor = matches!(
            layout,
            LayoutDescriptor::RowMajor
                | LayoutDescriptor::ColMajor
                | LayoutDescriptor::Strided(_)
                | LayoutDescriptor::Tiled(_)
                | LayoutDescriptor::Morton(_)
                | LayoutDescriptor::Hilbert(_)
        );
        if unestablished
            && addresses_origin_at_the_anchor
            && !shape.has_dynamic()
            && !shape.is_empty_tensor()
        {
            if let Some(first) = buffers.first() {
                // One element **through the format's own rule**, which is group-aware: a
                // six-bit element's group is three bytes and a non-empty tensor has at least
                // one of them above its anchor (`element-types.md § Buffer Size Calculation`,
                // `memory-layout.md § Buffer Size for Packed Strided Layouts`). Asking the
                // same helper the extent asks is also what keeps a packing table out of this
                // constructor — `ceil(bit_width / 8)` was a bound of my own invention, and a
                // weaker one than the specification states.
                let origin = match &extension_type {
                    Some(ext) => ext.buffer_size_bytes_checked(1),
                    None => crate::buffer_size_bytes_checked(element_type, 1),
                };
                let origin_end = origin.map(|bytes| u128::from(byte_offset) + u128::from(bytes));
                match origin_end {
                    // Representable and unmet: a buffer too small for one element.
                    Some(end)
                        if end > u128::from(first.byte_size()) && end <= u128::from(u64::MAX) =>
                    {
                        return Err(Error::BufferTooSmall {
                            index: 0,
                            role: layout.buffer_role(0),
                            layout_tag: layout.tag(),
                            // Bounded by the arm's own guard.
                            needed: end as u64,
                            declared: first.byte_size(),
                            exact: false,
                        });
                    }
                    // Not representable: no buffer table can satisfy it, which is a different
                    // answer and a different error. An anchor within a few bytes of
                    // `u64::MAX` passes the bound above and still leaves no room for an
                    // element — reporting that as "too small" names a minimum the buffer
                    // already meets (finding H352-07).
                    None => {
                        return Err(Error::BufferSizeNotEstablished {
                            index: 0,
                            role: layout.buffer_role(0),
                            layout_tag: layout.tag(),
                            reason: "exceeds what a uint64 byte_size can name, so no buffer \
                                     table can satisfy this descriptor",
                        })
                    }
                    Some(end) if end > u128::from(u64::MAX) => {
                        return Err(Error::BufferSizeNotEstablished {
                            index: 0,
                            role: layout.buffer_role(0),
                            layout_tag: layout.tag(),
                            reason: "places the origin element past what a uint64 byte_size \
                                     can name, so no buffer table can satisfy this descriptor",
                        })
                    }
                    Some(_) => {}
                }
            }
        }

        Ok(Self {
            version_major,
            version_minor,
            element_type,
            shape,
            byte_offset,
            layout,
            buffers,
            quantization,
            shard,
            statistics,
            extension_type,
            composite_member: None,
        })
    }

    /// Attaches a [`CompositeMemberDesc`] (this tensor's role within an enclosing
    /// overlay composite), returning `self` for chaining.
    ///
    /// Opt-in and separate from [`TensorDescriptor::new`] because a composite head
    /// declares `member_count` before its members exist (see ADR-027 § D2); member
    /// role assignment is necessarily a step applied after a member descriptor is
    /// otherwise fully built.
    ///
    /// The one local cross-field invariant that applies regardless of composition
    /// context — a composite head (`layout_tag = 0x0B`) MUST NOT itself carry a
    /// Composite Member section — cannot be rejected here without breaking the
    /// infallible `Self` return type this builder is specified to have; it is
    /// re-validated at [`TensorDescriptor::encode`] / [`TensorDescriptor::decode`]
    /// time instead, so the invariant still holds for every descriptor that
    /// round-trips through the wire format.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::{
    ///     BufferHandle, DeviceTag, ElementType, Shape, SyncMode, MIN_BUFFER_ALIGNMENT,
    ///     descriptor::{CompositeMemberDescriptor, MemberRole, TensorDescriptor},
    ///     layout::LayoutDescriptor,
    /// };
    ///
    /// let shape  = Shape::new(vec![4u64]).unwrap();
    /// let buffer = BufferHandle::new(64, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced).unwrap();
    /// let member = TensorDescriptor::new(
    ///     1, 0, ElementType::Float32, shape, 0,
    ///     LayoutDescriptor::RowMajor, vec![buffer],
    ///     None, None, None, None,
    /// )
    /// .unwrap()
    /// .with_composite_member(CompositeMemberDescriptor::new(MemberRole::Base));
    ///
    /// assert!(member.flags().has_composite_member());
    /// ```
    pub fn with_composite_member(mut self, cm: CompositeMemberDesc) -> Self {
        self.composite_member = Some(cm);
        self
    }

    /// Derives the [`DescriptorFlags`] bitmask from which optional sections are present.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::{
    ///     BufferHandle, DeviceTag, ElementType, Shape, SyncMode, MIN_BUFFER_ALIGNMENT,
    ///     descriptor::{TensorDescriptor, DescriptorFlags},
    ///     layout::LayoutDescriptor,
    /// };
    ///
    /// let shape  = Shape::new(vec![4u64]).unwrap();
    /// let buffer = BufferHandle::new(64, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced).unwrap();
    /// let desc   = TensorDescriptor::new(
    ///     1, 0, ElementType::Float32, shape, 0,
    ///     LayoutDescriptor::RowMajor, vec![buffer],
    ///     None, None, None, None,
    /// ).unwrap();
    /// assert_eq!(desc.flags().0, 0);
    /// ```
    pub fn flags(&self) -> DescriptorFlags {
        let mut flags = 0u32;
        if self.quantization.is_some() {
            flags |= DescriptorFlags::HAS_QUANTIZATION;
        }
        if self.shard.is_some() {
            flags |= DescriptorFlags::HAS_SHARD;
        }
        if self.extension_type.is_some() {
            flags |= DescriptorFlags::HAS_EXTENSION_TYPE;
        }
        if self.statistics.is_some() {
            flags |= DescriptorFlags::HAS_STATISTICS;
        }
        if self.composite_member.is_some() {
            flags |= DescriptorFlags::HAS_COMPOSITE_MEMBER;
        }
        DescriptorFlags(flags)
    }

    /// Encodes this descriptor to its wire representation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DescriptorLengthMismatch`] if the encoded length exceeds
    /// `u32::MAX` (practically impossible for well-formed descriptors).
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::{
    ///     BufferHandle, DeviceTag, ElementType, Shape, SyncMode, MIN_BUFFER_ALIGNMENT,
    ///     descriptor::TensorDescriptor,
    ///     layout::LayoutDescriptor,
    /// };
    ///
    /// let shape  = Shape::new(vec![3u64, 4]).unwrap();
    /// let buffer = BufferHandle::new(192, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced).unwrap();
    /// let desc   = TensorDescriptor::new(
    ///     1, 0, ElementType::Float32, shape, 0,
    ///     LayoutDescriptor::RowMajor, vec![buffer],
    ///     None, None, None, None,
    /// ).unwrap();
    ///
    /// let bytes = desc.encode().unwrap();
    /// assert_eq!(bytes.len(), 61); // spec § Worked Example
    /// ```
    pub fn encode(&self) -> Result<Vec<u8>> {
        encode::encode(self)
    }

    /// Decodes a [`TensorDescriptor`] from its wire representation.
    ///
    /// # Errors
    ///
    /// Returns a variant of [`Error`] for any malformed field:
    /// - [`Error::InvalidMagic`] — magic bytes are not `"HRRY"`.
    /// - [`Error::UnsupportedDescriptorVersion`] — `version_major > 1`.
    /// - [`Error::DescriptorTooShort`] — `descriptor_length < 20`.
    /// - [`Error::DescriptorTruncated`] — byte slice ends before a field is complete.
    /// - [`Error::ReservedDescriptorFlagBitsSet`] — reserved flag bits are set.
    /// - [`Error::EmptyBufferTable`] — `buffer_count == 0`.
    /// - [`Error::DescriptorLengthMismatch`] — consumed bytes ≠ `descriptor_length`.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::{
    ///     BufferHandle, DeviceTag, ElementType, Shape, SyncMode, MIN_BUFFER_ALIGNMENT,
    ///     descriptor::TensorDescriptor,
    ///     layout::LayoutDescriptor,
    /// };
    ///
    /// let shape  = Shape::new(vec![3u64, 4]).unwrap();
    /// let buffer = BufferHandle::new(192, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced).unwrap();
    /// let desc   = TensorDescriptor::new(
    ///     1, 0, ElementType::Float32, shape, 0,
    ///     LayoutDescriptor::RowMajor, vec![buffer],
    ///     None, None, None, None,
    /// ).unwrap();
    ///
    /// let bytes   = desc.encode().unwrap();
    /// let decoded = TensorDescriptor::decode(&bytes).unwrap();
    /// assert_eq!(decoded, desc);
    /// ```
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        decode::decode(bytes)
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::LayoutDescriptor;
    use crate::{BufferHandle, DeviceTag, ElementType, Shape, SyncMode, MIN_BUFFER_ALIGNMENT};

    // Helper: a valid per-tensor-affine section. Every scheme tag core knows is decoded
    // by `new`, so a stub payload is no longer a usable stand-in for "some quantization".
    fn per_tensor_affine_bytes() -> Vec<u8> {
        QuantizationDescriptor::PerTensorAffine(crate::PerTensorAffine::new(0.5, 0).unwrap())
            .encode_to_vec()
    }

    // Helper: a row-major int8 tensor carrying `quantization` verbatim.
    fn row_major_with_quantization(quantization: Vec<u8>) -> Result<TensorDescriptor> {
        TensorDescriptor::new(
            1,
            0,
            ElementType::Int8,
            Shape::new(vec![4u64]).unwrap(),
            0,
            LayoutDescriptor::RowMajor,
            vec![test_buf()],
            Some(quantization),
            None,
            None,
            None,
        )
    }

    // Helper: build the spec's worked example (float32, [3,4], row-major, 1 buffer).
    fn worked_example() -> TensorDescriptor {
        let shape = Shape::new(vec![3u64, 4]).unwrap();
        let buffer = BufferHandle::new(
            192,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap();
        TensorDescriptor::new(
            1,
            0,
            ElementType::Float32,
            shape,
            0,
            LayoutDescriptor::RowMajor,
            vec![buffer],
            None,
            None,
            None,
            None,
        )
        .unwrap()
    }

    /// Spec § Worked Example: the exact 61-byte encoding.
    #[rustfmt::skip]
    const WORKED_EXAMPLE_BYTES: [u8; 61] = [
        // magic
        0x48, 0x52, 0x52, 0x59,
        // version 1.0
        0x01, 0x00,
        // descriptor_length = 61 (0x3D)
        0x3D, 0x00, 0x00, 0x00,
        // flags = 0
        0x00, 0x00, 0x00, 0x00,
        // type_tag = 0x03 (float32)
        0x03,
        // layout_tag = 0x01 (row-major)
        0x01,
        // rank = 2
        0x02, 0x00, 0x00, 0x00,
        // shape[0] = 3
        0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        // shape[1] = 4
        0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        // byte_offset = 0
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        // buffer_count = 1
        0x01,
        // buffer[0].byte_size = 192 (0xC0)
        0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        // buffer[0].alignment = 64 (0x40)
        0x40, 0x00, 0x00, 0x00,
        // buffer[0].device_tag = 0x00 (CPU)
        0x00,
        // buffer[0].sync_mode = 0x00 (ProducerSynced, ADR-018)
        0x00,
        // buffer[0]._reserved[2]
        0x00, 0x00,
    ];

    #[test]
    fn worked_example_encode_exact_bytes() {
        let desc = worked_example();
        let encoded = desc.encode().unwrap();
        assert_eq!(
            encoded.len(),
            61,
            "expected 61 bytes per spec worked example, got {}",
            encoded.len()
        );
        assert_eq!(
            encoded.as_slice(),
            &WORKED_EXAMPLE_BYTES,
            "encoded bytes do not match spec worked example"
        );
    }

    #[test]
    fn worked_example_decode_round_trip() {
        let desc = worked_example();
        let encoded = desc.encode().unwrap();
        let decoded = TensorDescriptor::decode(&encoded).unwrap();
        assert_eq!(decoded, desc);
    }

    #[test]
    fn worked_example_decode_from_spec_bytes() {
        let decoded = TensorDescriptor::decode(&WORKED_EXAMPLE_BYTES).unwrap();
        assert_eq!(decoded, worked_example());
    }

    // ── Negative tests ────────────────────────────────────────────────────────

    #[test]
    fn decode_bad_magic() {
        let mut bytes = WORKED_EXAMPLE_BYTES;
        bytes[0] = 0xFF;
        let err = TensorDescriptor::decode(&bytes).unwrap_err();
        assert!(matches!(err, Error::InvalidMagic { .. }));
    }

    #[test]
    fn decode_version_major_too_high() {
        let mut bytes = WORKED_EXAMPLE_BYTES;
        bytes[4] = 2; // version_major = 2 > DESCRIPTOR_VERSION_MAJOR
        let err = TensorDescriptor::decode(&bytes).unwrap_err();
        assert!(matches!(
            err,
            Error::UnsupportedDescriptorVersion { major: 2, .. }
        ));
    }

    #[test]
    fn decode_descriptor_too_short() {
        let mut bytes = WORKED_EXAMPLE_BYTES;
        // descriptor_length = 10 < MIN_DESCRIPTOR_LEN (20)
        bytes[6] = 10;
        bytes[7] = 0;
        bytes[8] = 0;
        bytes[9] = 0;
        let err = TensorDescriptor::decode(&bytes).unwrap_err();
        assert!(matches!(err, Error::DescriptorTooShort { length: 10 }));
    }

    #[test]
    fn decode_reserved_flag_bit_set() {
        let mut bytes = WORKED_EXAMPLE_BYTES;
        // Bit 4 is now HAS_COMPOSITE_MEMBER (ADR-027) and no longer reserved; set
        // bit 5 (the first genuinely-still-reserved flag bit) at offset 10.
        bytes[10] = 0x20;
        let err = TensorDescriptor::decode(&bytes).unwrap_err();
        assert!(matches!(err, Error::ReservedDescriptorFlagBitsSet { .. }));
    }

    #[test]
    fn decode_empty_buffer_table() {
        // Build a valid descriptor, then patch buffer_count to 0.
        let desc = worked_example();
        let mut bytes = desc.encode().unwrap();
        // buffer_count is at offset 44 in the worked example.
        bytes[44] = 0;
        let err = TensorDescriptor::decode(&bytes).unwrap_err();
        assert!(matches!(err, Error::EmptyBufferTable));
    }

    #[test]
    fn decode_truncated() {
        // Fewer than 10 bytes — cannot even read the header.
        let bytes = &[0x48u8, 0x52, 0x52];
        let err = TensorDescriptor::decode(bytes).unwrap_err();
        assert!(matches!(err, Error::DescriptorTruncated { .. }));
    }

    // ── flags() helper ────────────────────────────────────────────────────────

    #[test]
    fn flags_none_set() {
        assert_eq!(worked_example().flags().0, 0);
    }

    #[test]
    fn flags_quantization_set() {
        let shape = Shape::new(vec![4u64]).unwrap();
        let buf = BufferHandle::new(
            64,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap();
        let desc = TensorDescriptor::new(
            1,
            0,
            ElementType::Int8,
            shape,
            0,
            LayoutDescriptor::RowMajor,
            vec![buf],
            Some(per_tensor_affine_bytes()),
            None,
            None,
            None,
        )
        .unwrap();
        assert!(desc.flags().has_quantization());
        assert!(!desc.flags().has_shard());
    }

    // ── constructor validation ────────────────────────────────────────────────

    #[test]
    fn new_rejects_empty_buffers() {
        let shape = Shape::new(vec![4u64]).unwrap();
        let err = TensorDescriptor::new(
            1,
            0,
            ElementType::Float32,
            shape,
            0,
            LayoutDescriptor::RowMajor,
            vec![],
            None,
            None,
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, Error::EmptyBufferTable));
    }

    #[test]
    fn new_rejects_shard_rank_mismatch() {
        let shape = Shape::new(vec![4u64, 4]).unwrap(); // rank 2
        let buf = BufferHandle::new(
            64,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap();
        // shard with rank 1 (mismatch)
        let shard = ShardDescriptor::new(vec![10u64], vec![0u64]).unwrap();
        let err = TensorDescriptor::new(
            1,
            0,
            ElementType::Float32,
            shape,
            0,
            LayoutDescriptor::RowMajor,
            vec![buf],
            None,
            Some(shard),
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidShape(_)));
    }

    // ── The layout's rules against the shape (issue #347) ─────────────────────

    /// `TensorDescriptor::new` applies the layout's own shape rules. It had never called
    /// `validate_against_shape`, so every one of them — rank constraints included — was
    /// enforced for a caller that went through the Python binding and for nobody else.
    #[test]
    fn new_applies_the_layouts_rules_against_the_shape() {
        use crate::layout::{CooLayout, CscLayout, CsfLayout, CsrLayout};

        // The values buffer is given explicitly because an **empty** tensor's data buffer
        // must be exactly 0 bytes (`data-model.md § Empty Tensors`, enforced since #349),
        // while this test's subject is the shape rules rather than the sizes.
        let sparse = |layout: LayoutDescriptor, dims: Vec<u64>, values_bytes: u64| {
            let buffers = layout.buffer_count().map_or(1, |n| n.get() as usize);
            let mut table = vec![BufferHandle::new(
                values_bytes,
                MIN_BUFFER_ALIGNMENT,
                DeviceTag::Cpu,
                SyncMode::ProducerSynced,
            )
            .unwrap()];
            table.extend(std::iter::repeat_n(test_buf(), buffers.saturating_sub(1)));
            TensorDescriptor::new(
                1,
                0,
                ElementType::Float32,
                Shape::new(dims).unwrap(),
                0,
                layout,
                table,
                None,
                None,
                None,
                None,
            )
        };

        // An empty shape offers no coordinate to store an entry at — for every sparse
        // layout, and whether or not another dimension is still dynamic.
        for empty in [vec![0u64, 2], vec![2, 0], vec![0, crate::DYNAMIC]] {
            let err = sparse(
                LayoutDescriptor::Coo(CooLayout::new(1, false)),
                empty.clone(),
                64,
            )
            .unwrap_err();
            assert!(matches!(err, Error::InvalidLayout(_)), "{err:?}");
            assert!(sparse(LayoutDescriptor::Coo(CooLayout::new(0, false)), empty, 0).is_ok());
        }
        for layout in [
            LayoutDescriptor::Csr(CsrLayout::new(1)),
            LayoutDescriptor::Csc(CscLayout::new(1)),
        ] {
            let err = sparse(layout, vec![0, 2], 64).unwrap_err();
            assert!(matches!(err, Error::InvalidLayout(_)), "{err:?}");
        }
        let err = sparse(
            LayoutDescriptor::Csf(CsfLayout::new(1, vec![0, 1, 2])),
            vec![0, 2, 2],
            64,
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidLayout(_)), "{err:?}");

        // And a rank rule, which is the same seam: CSR is rank 2.
        let err = sparse(LayoutDescriptor::Csr(CsrLayout::new(0)), vec![2, 2, 2], 64).unwrap_err();
        assert!(matches!(err, Error::InvalidLayout(_)), "{err:?}");
    }

    /// The same rules on the wire. A struct literal bypasses `new`, so a descriptor like
    /// this can be encoded by a producer and must be refused when it is read back.
    #[test]
    fn decode_applies_the_layouts_rules_against_the_shape() {
        use crate::layout::CooLayout;

        let claims_one_over_nothing = TensorDescriptor {
            version_major: 1,
            version_minor: 0,
            element_type: ElementType::Float32,
            shape: Shape::new(vec![0, 2]).unwrap(),
            byte_offset: 0,
            layout: LayoutDescriptor::Coo(CooLayout::new(1, false)),
            buffers: vec![test_buf(), test_buf()],
            quantization: None,
            shard: None,
            statistics: None,
            extension_type: None,
            composite_member: None,
        };
        let err = TensorDescriptor::decode(&claims_one_over_nothing.encode().unwrap()).unwrap_err();
        assert!(matches!(err, Error::InvalidLayout(_)), "{err:?}");
    }

    // ── The buffer table is measured as well as counted (issue #349) ──────────

    /// Builds a descriptor with one buffer of `bytes`, for the size checks below.
    fn sized(
        ty: ElementType,
        dims: Vec<u64>,
        layout: LayoutDescriptor,
        sizes: &[u64],
        byte_offset: u64,
    ) -> Result<TensorDescriptor> {
        TensorDescriptor::new(
            1,
            0,
            ty,
            Shape::new(dims).unwrap(),
            byte_offset,
            layout,
            sizes
                .iter()
                .map(|&bytes| {
                    BufferHandle::new(
                        bytes,
                        MIN_BUFFER_ALIGNMENT,
                        DeviceTag::Cpu,
                        SyncMode::ProducerSynced,
                    )
                    .unwrap()
                })
                .collect(),
            None,
            None,
            None,
            None,
        )
    }

    /// The gap issue #349 reports: `hurray-python` measured a sparse layout's buffers and
    /// core did not, so the Rust API accepted a descriptor the binding rejected.
    #[test]
    fn new_rejects_a_buffer_smaller_than_its_layout_implies() {
        use crate::layout::{CooLayout, CsrLayout};

        // COO, 10 entries of float32: 40 bytes of values and 160 of index tuples.
        let layout = LayoutDescriptor::Coo(CooLayout::new(10, true));
        let err = sized(
            ElementType::Float32,
            vec![4, 4],
            layout.clone(),
            &[4, 160],
            0,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                Error::BufferTooSmall {
                    index: 0,
                    role: "values",
                    needed: 40,
                    declared: 4,
                    exact: false,
                    ..
                }
            ),
            "{err:?}"
        );
        // The index buffer is measured too, and named by its own role.
        let err = sized(
            ElementType::Float32,
            vec![4, 4],
            layout.clone(),
            &[40, 8],
            0,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                Error::BufferTooSmall {
                    index: 1,
                    role: "indices",
                    needed: 160,
                    ..
                }
            ),
            "{err:?}"
        );
        // Correctly sized, with slack: alignment and padding above a minimum are legitimate.
        assert!(sized(ElementType::Float32, vec![4, 4], layout, &[64, 192], 0).is_ok());

        // Not only sparse: a dense tensor's data buffer is the same promise.
        let err = sized(
            ElementType::Float32,
            vec![3, 4],
            LayoutDescriptor::RowMajor,
            &[8],
            0,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                Error::BufferTooSmall {
                    index: 0,
                    role: "data",
                    needed: 48,
                    declared: 8,
                    ..
                }
            ),
            "{err:?}"
        );

        // And a pointer array, whose length comes from the shape rather than from `nnz`.
        let err = sized(
            ElementType::Float32,
            vec![4, 5],
            LayoutDescriptor::Csr(CsrLayout::new(5)),
            &[20, 40, 8],
            0,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                Error::BufferTooSmall {
                    index: 2,
                    role: "row_ptr",
                    needed: 40,
                    ..
                }
            ),
            "{err:?}"
        );
    }

    /// `data-model.md § Empty Tensors`: an empty tensor's data buffer is 0 bytes, and the
    /// paragraph permits no unused storage a layout does not itself require.
    #[test]
    fn new_sizes_an_empty_tensors_data_buffer_exactly() {
        use crate::layout::CooLayout;

        let err = sized(
            ElementType::Float32,
            vec![0, 3],
            LayoutDescriptor::RowMajor,
            &[4],
            0,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                Error::BufferTooSmall {
                    needed: 0,
                    declared: 4,
                    exact: true,
                    ..
                }
            ),
            "{err:?}"
        );
        assert!(sized(
            ElementType::Float32,
            vec![0, 3],
            LayoutDescriptor::RowMajor,
            &[0],
            0
        )
        .is_ok());

        // A sparse one too, where `nnz` is 0 because no coordinate exists to store at.
        let coo = LayoutDescriptor::Coo(CooLayout::new(0, true));
        let err = sized(ElementType::Float32, vec![0, 3], coo.clone(), &[4, 0], 0).unwrap_err();
        assert!(
            matches!(err, Error::BufferTooSmall { exact: true, .. }),
            "{err:?}"
        );
        assert!(sized(ElementType::Float32, vec![0, 3], coo, &[0, 0], 0).is_ok());

        // At a **non-zero** `byte_offset` the exactness does not apply: § Empty Tensors and
        // `metadata.md § byte_offset` do not agree there — the offset must be inside its
        // buffer, which a zero-byte buffer cannot provide — so no exact requirement is
        // stated and the lower bound of zero governs (issue #304).
        assert!(sized(
            ElementType::Float32,
            vec![0, 3],
            LayoutDescriptor::RowMajor,
            &[64],
            16
        )
        .is_ok());
    }

    /// Two answers that are not "too small", and they are treated differently on purpose.
    #[test]
    fn new_separates_an_unsatisfiable_requirement_from_an_unestablishable_one() {
        use crate::layout::{CooLayout, InnerStrides, OuterStrides, TiledLayout};

        // Unsatisfiable: 2^62 float32 entries need 2^64 bytes, which no `uint64 byte_size`
        // can name — a property of the descriptor, so it is refused whatever is supplied.
        let err = sized(
            ElementType::Float32,
            vec![1 << 31, 1 << 31],
            LayoutDescriptor::Coo(CooLayout::new(1 << 62, false)),
            &[0, 0],
            0,
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::BufferSizeNotEstablished { index: 0, .. }),
            "{err:?}"
        );

        // Indeterminate: a tiled layout with a strided tile grid is a conforming descriptor
        // whose buffer size the specification does not state (issues #289, #291). Core
        // cannot check it and must not refuse it — a consumer reading only its fields, or
        // inspecting it, has every right to hold one.
        let strided_grid = LayoutDescriptor::Tiled(Box::new(
            TiledLayout::new(
                vec![2, 2],
                0x03,
                0x03,
                Some(OuterStrides::new(vec![32, 4])),
                Some(InnerStrides::new(vec![4, 1])),
                None,
            )
            .unwrap(),
        ));
        assert!(sized(ElementType::Float32, vec![8, 8], strided_grid, &[64], 0).is_ok());
    }

    /// Issue #350: all four sparse layout files require `byte_offset = 0`, and core enforced
    /// it for none of them — a non-zero one would have a consumer inventing an addressing
    /// rule the format does not have.
    #[test]
    fn new_rejects_a_non_zero_byte_offset_on_a_sparse_layout() {
        use crate::layout::{CooLayout, CscLayout, CsfLayout, CsrLayout};

        let cases: Vec<(LayoutDescriptor, Vec<u64>, Vec<u64>)> = vec![
            (
                LayoutDescriptor::Coo(CooLayout::new(0, true)),
                vec![2, 2],
                vec![0, 0],
            ),
            (
                LayoutDescriptor::Csr(CsrLayout::new(0)),
                vec![2, 2],
                vec![0, 0, 24],
            ),
            (
                LayoutDescriptor::Csc(CscLayout::new(0)),
                vec![2, 2],
                vec![0, 0, 24],
            ),
            (
                LayoutDescriptor::Csf(CsfLayout::new(0, vec![0, 1, 2])),
                vec![2, 2, 2],
                vec![0, 16, 0, 8, 0, 8, 0],
            ),
        ];
        for (layout, dims, sizes) in cases {
            let tag = layout.tag();
            let err = sized(
                ElementType::Float32,
                dims.clone(),
                layout.clone(),
                &sizes,
                8,
            )
            .unwrap_err();
            assert!(
                matches!(&err, Error::InvalidLayout(message) if message.contains("byte_offset")),
                "layout 0x{tag:02X}: {err:?}"
            );
            // The same descriptor at offset 0 is fine, so the refusal is about the offset.
            assert!(
                sized(ElementType::Float32, dims, layout, &sizes, 0).is_ok(),
                "layout 0x{tag:02X} at offset 0"
            );
        }
    }

    /// The same two rules on the wire. A struct literal bypasses `new`, so a producer can
    /// encode such a descriptor and a reader must refuse it.
    #[test]
    fn decode_applies_the_buffer_table_rules() {
        use crate::layout::CooLayout;

        let literal = |byte_offset: u64, values: u64| TensorDescriptor {
            version_major: 1,
            version_minor: 0,
            element_type: ElementType::Float32,
            shape: Shape::new(vec![4, 4]).unwrap(),
            byte_offset,
            layout: LayoutDescriptor::Coo(CooLayout::new(2, true)),
            buffers: vec![
                BufferHandle::new(
                    values,
                    MIN_BUFFER_ALIGNMENT,
                    DeviceTag::Cpu,
                    SyncMode::ProducerSynced,
                )
                .unwrap(),
                BufferHandle::new(
                    32,
                    MIN_BUFFER_ALIGNMENT,
                    DeviceTag::Cpu,
                    SyncMode::ProducerSynced,
                )
                .unwrap(),
            ],
            quantization: None,
            shard: None,
            statistics: None,
            extension_type: None,
            composite_member: None,
        };

        let too_small = literal(0, 4).encode().unwrap();
        assert!(
            matches!(
                TensorDescriptor::decode(&too_small).unwrap_err(),
                Error::BufferTooSmall { .. }
            ),
            "a values buffer of 4 bytes for 2 float32 entries"
        );
        let offset = literal(8, 8).encode().unwrap();
        assert!(
            matches!(
                TensorDescriptor::decode(&offset).unwrap_err(),
                Error::InvalidLayout(_)
            ),
            "a sparse descriptor at byte_offset 8"
        );
        assert!(TensorDescriptor::decode(&literal(0, 8).encode().unwrap()).is_ok());
    }

    /// Finding H352-01: the size a layout implies is the size of its extent **where it
    /// sits**. `metadata.md § byte_offset` puts element `[0, …, 0]` at that offset and
    /// requires the offset to be within buffer 0, so a `float32` pair at offset 4 needs 12
    /// bytes — and the validator returned 8, the extent alone.
    ///
    /// Every expected number here is derived from the specification's own formulas, not
    /// from `buffer_minimums`.
    #[test]
    fn new_accounts_for_where_the_tensor_sits_in_its_buffer() {
        use crate::layout::StridedLayout;

        // Two float32 at offset 4: bytes 4..12, so a buffer of 8 is 4 short.
        let err = sized(
            ElementType::Float32,
            vec![2],
            LayoutDescriptor::RowMajor,
            &[8],
            4,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                Error::BufferTooSmall {
                    needed: 12,
                    declared: 8,
                    ..
                }
            ),
            "{err:?}"
        );
        assert!(sized(
            ElementType::Float32,
            vec![2],
            LayoutDescriptor::RowMajor,
            &[12],
            4
        )
        .is_ok());

        // A packed tensor, where the rule is anchor-relative:
        // `byte_offset + ceil((offset_max + 1) / P) * G`. Two `float6_e2m3` with stride -1
        // put element [0] at offset 0 and element [1] at offset -1, so `offset_max` is 0 and
        // one group of three bytes is required above an offset of 1 — four bytes in all,
        // where the inclusive span of two elements would have said three.
        //
        // The reversed axis also has to fit *below* the anchor: one element of 6 bits needs
        // a byte, which the offset of 1 provides exactly.
        let reversed = LayoutDescriptor::Strided(StridedLayout::new(vec![-1]));
        let err = sized(ElementType::Float6E2M3, vec![2], reversed.clone(), &[3], 1).unwrap_err();
        assert!(
            matches!(
                err,
                Error::BufferTooSmall {
                    needed: 4,
                    declared: 3,
                    ..
                }
            ),
            "{err:?}"
        );
        assert!(sized(ElementType::Float6E2M3, vec![2], reversed.clone(), &[4], 1).is_ok());

        // And the lower bound, which is not a size at all: at offset 0 that same layout
        // addresses the bit before the buffer. `memory-layout.md` tells a reader to reject
        // it, and core had never looked.
        let err = sized(ElementType::Float6E2M3, vec![2], reversed, &[4], 0).unwrap_err();
        assert!(
            matches!(&err, Error::InvalidLayout(message) if message.contains("below the start")),
            "{err:?}"
        );

        // A whole-byte reversed axis, both ways: strides [-4, 1] over [3, 4] of `uint8`
        // reach 8 elements below element [0, 0], so the tensor needs 8 bytes of leading
        // space and 4 above the anchor.
        let strided = LayoutDescriptor::Strided(StridedLayout::new(vec![-4, 1]));
        assert!(sized(ElementType::Uint8, vec![3, 4], strided.clone(), &[12], 8).is_ok());
        let err = sized(ElementType::Uint8, vec![3, 4], strided, &[12], 7).unwrap_err();
        assert!(
            matches!(&err, Error::InvalidLayout(message) if message.contains("below the start")),
            "{err:?}"
        );
    }

    /// Finding H352-02: a requirement that provably exceeds what a `uint64 byte_size` can
    /// name is **unsatisfiable**, not indeterminate — and routing a contiguous layout's
    /// element count through signed offset arithmetic reported the latter, which core then
    /// skipped.
    #[test]
    fn new_tells_an_impossible_dense_requirement_from_an_unknowable_one() {
        // 2^63 + 1 float32 elements need 2^65 + 4 bytes. The count leaves `int64`, which is
        // what used to make this "cannot establish"; the byte requirement is arithmetic.
        let huge = vec![(1u64 << 63) + 1];
        assert_eq!(
            LayoutDescriptor::RowMajor.buffer_minimums(
                &Shape::new(huge.clone()).unwrap(),
                ElementType::Float32,
                None,
                0,
            ),
            vec![crate::layout::BufferMinimum::Unsatisfiable]
        );
        let err = sized(
            ElementType::Float32,
            huge.clone(),
            LayoutDescriptor::RowMajor,
            &[64],
            0,
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::BufferSizeNotEstablished { .. }),
            "{err:?}"
        );

        // The same count with a narrow enough element type is a *satisfiable* requirement:
        // 2^63 + 1 `int4` elements are ceil((2^63 + 1) / 2) = 2^62 + 1 bytes, which a
        // `uint64` names comfortably. A descriptor declaring that size is accepted, and one
        // byte short of it is refused — neither answer is "cannot establish".
        let needed = (1u64 << 62) + 1;
        assert_eq!(
            LayoutDescriptor::RowMajor.buffer_minimums(
                &Shape::new(huge.clone()).unwrap(),
                ElementType::Int4,
                None,
                0,
            ),
            vec![crate::layout::BufferMinimum::AtLeast(needed)]
        );
        assert!(sized(
            ElementType::Int4,
            huge.clone(),
            LayoutDescriptor::RowMajor,
            &[needed],
            0
        )
        .is_ok());
        let err = sized(
            ElementType::Int4,
            huge,
            LayoutDescriptor::RowMajor,
            &[needed - 1],
            0,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                Error::BufferTooSmall {
                    declared,
                    ..
                } if declared == needed - 1
            ),
            "{err:?}"
        );
    }

    /// Finding H352-03: emptiness decides before the arithmetic does. A checked fold that
    /// meets large dimensions before the zero overflows and reports an *unsatisfiable*
    /// requirement for a tensor that needs no bytes — and the same dimensions permuted are
    /// accepted, which makes a descriptor's validity depend on the position of its zero.
    #[test]
    fn new_accepts_an_empty_tensor_whatever_the_order_of_its_dimensions() {
        use crate::layout::BufferMinimum;

        let huge = 1u64 << 63;
        for layout in [LayoutDescriptor::RowMajor, LayoutDescriptor::ColMajor] {
            for dims in [
                vec![huge, huge, 4, 0],
                vec![0, huge, huge, 4],
                vec![huge, huge, 0, 4],
            ] {
                let shape = Shape::new(dims.clone()).unwrap();
                assert_eq!(
                    layout.buffer_minimums(&shape, ElementType::Uint8, None, 0),
                    vec![BufferMinimum::Exactly(0)],
                    "{layout:?} over {dims:?}"
                );
                // The zero-byte handle is accepted, and a non-empty one is not: an empty
                // tensor's data buffer is sized exactly.
                assert!(
                    sized(ElementType::Uint8, dims.clone(), layout.clone(), &[0], 0).is_ok(),
                    "{layout:?} over {dims:?}"
                );
                let err =
                    sized(ElementType::Uint8, dims.clone(), layout.clone(), &[1], 0).unwrap_err();
                assert!(
                    matches!(err, Error::BufferTooSmall { exact: true, .. }),
                    "{err:?}"
                );
                // And it survives the wire, which is where a producer's descriptor arrives
                // from.
                let encoded = sized(ElementType::Uint8, dims, layout.clone(), &[0], 0)
                    .unwrap()
                    .encode()
                    .unwrap();
                assert!(TensorDescriptor::decode(&encoded).is_ok());
            }

            // The same dimensions *without* the zero are genuinely unsatisfiable: the
            // emptiness shortcut must not swallow that answer.
            let shape = Shape::new(vec![huge, huge, 4]).unwrap();
            assert_eq!(
                layout.buffer_minimums(&shape, ElementType::Uint8, None, 0),
                vec![BufferMinimum::Unsatisfiable],
                "{layout:?}"
            );
        }
    }

    /// Finding H352-01, remaining half: the anchor bound is decidable on its own.
    /// `metadata.md § byte_offset` requires the offset to be within buffer 0 whatever the
    /// shape, so an extent nobody can establish must not excuse an offset that is already
    /// past the end.
    #[test]
    fn new_checks_the_anchor_even_when_the_extent_is_unknown() {
        use crate::layout::{InnerStrides, OuterStrides, TiledLayout};

        // A dynamic dimension: the extent is unstated, and no resolution of it can put the
        // anchor back inside a 64-byte buffer.
        let dynamic = vec![crate::DYNAMIC];
        let err = sized(
            ElementType::Float32,
            dynamic.clone(),
            LayoutDescriptor::RowMajor,
            &[64],
            65,
        )
        .unwrap_err();
        assert!(
            matches!(&err, Error::InvalidLayout(message) if message.contains("past the end of buffer 0")),
            "{err:?}"
        );
        // At exactly the buffer's size the anchor is inside it — "less than or equal to" —
        // and the extent is still unstated, so nothing else refuses it.
        assert!(sized(
            ElementType::Float32,
            dynamic,
            LayoutDescriptor::RowMajor,
            &[64],
            64
        )
        .is_ok());

        // An extent this implementation cannot establish, for the same test: a strided tile
        // grid (issues #289, #291). Its size is skipped; its anchor is not.
        let strided_grid = LayoutDescriptor::Tiled(Box::new(
            TiledLayout::new(
                vec![2, 2],
                0x03,
                0x03,
                Some(OuterStrides::new(vec![32, 4])),
                Some(InnerStrides::new(vec![4, 1])),
                None,
            )
            .unwrap(),
        ));
        let err = sized(
            ElementType::Float32,
            vec![8, 8],
            strided_grid.clone(),
            &[64],
            65,
        )
        .unwrap_err();
        assert!(
            matches!(&err, Error::InvalidLayout(message) if message.contains("past the end of buffer 0")),
            "{err:?}"
        );
        // At exactly the buffer's size the *anchor* is inside it — and the **origin
        // element** is not, which is a bound this implementation can establish whatever it
        // can say about a strided tile grid's complete extent (finding H352-05). An earlier
        // version of this test asserted the acceptance.
        for (offset, buffer) in [(64u64, 64u64), (62, 64)] {
            let err = sized(
                ElementType::Float32,
                vec![8, 8],
                strided_grid.clone(),
                &[buffer],
                offset,
            )
            .unwrap_err();
            assert!(
                matches!(
                    err,
                    Error::BufferTooSmall {
                        index: 0,
                        declared,
                        ..
                    } if declared == buffer
                ),
                "origin at {offset} in {buffer} bytes: {err:?}"
            );
        }
        // With room for its origin, the descriptor is kept for inspection — the extent is
        // still unestablished, and that policy is unchanged.
        //
        // Sized to hold the addresses this fixture actually reaches, not merely more than its
        // origin: `tiled.md § Element Address` puts logical `[7, 7]` at tile `[3, 3]`, so
        // `3 × 32 + 3 × 4 = 108` tiles of four elements plus an intra-tile offset of 5 is
        // element 437, ending at byte 1752. A positive example of the inspection policy
        // should not be a descriptor whose capacity its own addressing contradicts — 1024
        // bytes was, which is the kind of claim only enumeration catches.
        assert!(sized(
            ElementType::Float32,
            vec![8, 8],
            strided_grid.clone(),
            &[2048],
            0
        )
        .is_ok());

        // **One element means one packing group** where the format says so. A six-bit type
        // packs four elements into three bytes, and a non-empty tensor has at least one such
        // group above its anchor — so one byte for the origin's own bits is not the bound,
        // `element-types.md § Buffer Size Calculation` is. The four-bit and one-bit types
        // pack into single bytes, so their origin fits where a six-bit one does not.
        for (ty, offset, fits) in [
            (ElementType::Float32, 62u64, false),
            (ElementType::Float6E2M3, 63, false),
            (ElementType::Float6E3M2, 62, false),
            (ElementType::Int4, 63, true),
            (ElementType::Bool, 63, true),
        ] {
            let built = sized(ty, vec![8, 8], strided_grid.clone(), &[64], offset);
            assert_eq!(
                built.is_ok(),
                fits,
                "{ty} origin at {offset} in 64 bytes: {built:?}"
            );
        }
        // And the three bytes are the requirement the refusal names.
        let err = sized(
            ElementType::Float6E2M3,
            vec![8, 8],
            strided_grid.clone(),
            &[64],
            63,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                Error::BufferTooSmall {
                    needed: 66,
                    declared: 64,
                    ..
                }
            ),
            "{err:?}"
        );

        // The same boundary **through the fallback itself**, which the row-major cases below
        // do not reach: a singleton tiled tensor with a strided grid has an indeterminate
        // complete requirement, so the origin bound is what decides it. The branch is
        // asserted first, so this test cannot migrate to another validation path unnoticed.
        let singleton_grid = LayoutDescriptor::Tiled(Box::new(
            TiledLayout::new(
                vec![1, 1],
                0x03,
                0x03,
                Some(OuterStrides::new(vec![1, 1])),
                Some(InnerStrides::new(vec![1, 1])),
                None,
            )
            .unwrap(),
        ));
        let one_by_one = Shape::new(vec![1, 1]).unwrap();
        assert_eq!(
            singleton_grid.buffer_minimums(&one_by_one, ElementType::Float6E2M3, None, 0),
            vec![crate::layout::BufferMinimum::Indeterminate],
            "the fixture must take the indeterminate branch"
        );
        // One `float6_e2m3` element is one three-byte group, so `u64::MAX - 3` is the last
        // anchor whose origin a `uint64`-sized buffer can hold.
        assert!(sized(
            ElementType::Float6E2M3,
            vec![1, 1],
            singleton_grid.clone(),
            &[u64::MAX],
            u64::MAX - 3
        )
        .is_ok());
        let err = sized(
            ElementType::Float6E2M3,
            vec![1, 1],
            singleton_grid.clone(),
            &[u64::MAX],
            u64::MAX - 2,
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::BufferSizeNotEstablished { .. }),
            "{err:?}"
        );

        // And the extension branch, which sizes from the section rather than from a built-in
        // width. A 16-bit private type, because a *packed* one cannot be six bits: the format
        // admits 1, 2 and 4 only, so the three-byte group above has no extension-typed
        // counterpart to test. Two bytes per element puts the boundary one step lower.
        let packed_ext =
            ExtensionTypeDescriptor::new(16, 1, false, true, 0, 0, 0, 0, false, false).unwrap();
        let ext_descriptor = |offset: u64| {
            TensorDescriptor::new(
                1,
                0,
                ElementType::Extension(0xF0),
                Shape::new(vec![1, 1]).unwrap(),
                offset,
                singleton_grid.clone(),
                vec![BufferHandle::new(
                    u64::MAX,
                    MIN_BUFFER_ALIGNMENT,
                    DeviceTag::Cpu,
                    SyncMode::ProducerSynced,
                )
                .unwrap()],
                None,
                None,
                None,
                Some(packed_ext.clone()),
            )
        };
        assert!(ext_descriptor(u64::MAX - 2).is_ok());
        assert!(matches!(
            ext_descriptor(u64::MAX - 1).unwrap_err(),
            Error::BufferSizeNotEstablished { .. }
        ));

        // An origin the `uint64` cannot place is **unsatisfiable**, not "too small": the
        // anchor bound accepts `u64::MAX` against a buffer declaring the same, and no buffer
        // table can then hold an element above it (finding H352-07). Row-major here, where
        // the complete requirement answers first — the precedence asserted below.
        for offset in [u64::MAX, u64::MAX - 1] {
            let err = sized(
                ElementType::Float32,
                vec![1],
                LayoutDescriptor::RowMajor,
                &[u64::MAX],
                offset,
            )
            .unwrap_err();
            assert!(
                matches!(err, Error::BufferSizeNotEstablished { .. }),
                "offset {offset}: {err:?}"
            );
        }
        // Exactly representable, and met: `u64::MAX - 4` plus four bytes is `u64::MAX`.
        assert!(sized(
            ElementType::Float32,
            vec![1],
            LayoutDescriptor::RowMajor,
            &[u64::MAX],
            u64::MAX - 4
        )
        .is_ok());

        // A **known** complete requirement keeps precedence over the origin fallback, which
        // is why the fallback is a fallback: the useful minimum for a 256-byte tensor is 256,
        // not the origin's 4.
        let err = sized(
            ElementType::Float32,
            vec![8, 8],
            LayoutDescriptor::RowMajor,
            &[4],
            0,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                Error::BufferTooSmall {
                    needed: 256,
                    declared: 4,
                    ..
                }
            ),
            "{err:?}"
        );

        // A known extent with the anchor inside the buffer and not enough room above it is
        // the size check, which still reports itself.
        let err = sized(
            ElementType::Float32,
            vec![4],
            LayoutDescriptor::RowMajor,
            &[20],
            8,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                Error::BufferTooSmall {
                    needed: 24,
                    declared: 20,
                    ..
                }
            ),
            "{err:?}"
        );
        assert!(sized(
            ElementType::Float32,
            vec![4],
            LayoutDescriptor::RowMajor,
            &[24],
            8
        )
        .is_ok());

        // An **empty** tensor has no origin element, so the bound above does not apply to it
        // and #304's policy is untouched: its buffer must reach the anchor and no more is
        // claimed here.
        assert!(sized(
            ElementType::Float32,
            vec![0, 4],
            LayoutDescriptor::RowMajor,
            &[64],
            64
        )
        .is_ok());

        // And on the wire.
        let past_the_end = TensorDescriptor {
            version_major: 1,
            version_minor: 0,
            element_type: ElementType::Float32,
            shape: Shape::new(vec![crate::DYNAMIC]).unwrap(),
            byte_offset: 65,
            layout: LayoutDescriptor::RowMajor,
            buffers: vec![test_buf()],
            quantization: None,
            shard: None,
            statistics: None,
            extension_type: None,
            composite_member: None,
        };
        assert!(matches!(
            TensorDescriptor::decode(&past_the_end.encode().unwrap()).unwrap_err(),
            Error::InvalidLayout(_)
        ));
        // Through the **indeterminate** layout, which is the branch the fallback exists for:
        // a row-major descriptor would have been refused by its complete requirement, so it
        // establishes nothing about this path. Six-bit, so the missing packing group is what
        // refuses it.
        let no_room_for_the_origin = TensorDescriptor {
            version_major: 1,
            version_minor: 0,
            element_type: ElementType::Float6E2M3,
            shape: Shape::new(vec![8, 8]).unwrap(),
            byte_offset: 63,
            layout: strided_grid,
            buffers: vec![test_buf()],
            quantization: None,
            shard: None,
            statistics: None,
            extension_type: None,
            composite_member: None,
        };
        assert!(matches!(
            TensorDescriptor::decode(&no_room_for_the_origin.encode().unwrap()).unwrap_err(),
            Error::BufferTooSmall { .. }
        ));
    }

    /// Finding H352-04: `memory-layout.md § byte_offset` requires zero of the indirect
    /// family as well as the sparse one, and keying the rule on a stored-entry count left
    /// block-paged out — while the new placement arithmetic went on to treat its prohibited
    /// offset as leading storage.
    #[test]
    fn new_rejects_a_non_zero_byte_offset_on_a_block_paged_layout() {
        use crate::layout::{BlockPagedLayout, BlockTableIndexType, KvRole};

        let layout = || {
            LayoutDescriptor::BlockPaged(BlockPagedLayout::new(
                1,
                1,
                0,
                1,
                KvRole::Key,
                None,
                BlockTableIndexType::U32,
            ))
        };
        // One page of one slot over [1, 1, 1] float32: a four-byte pool.
        assert!(sized(ElementType::Float32, vec![1, 1, 1], layout(), &[4, 4, 8], 0).is_ok());

        // The same descriptor at offset 4, with a pool ample for both: still refused, and
        // for the offset rather than for a byte count.
        let err = sized(
            ElementType::Float32,
            vec![1, 1, 1],
            layout(),
            &[64, 4, 8],
            4,
        )
        .unwrap_err();
        assert!(
            matches!(&err, Error::InvalidLayout(message) if message.contains("byte_offset")),
            "{err:?}"
        );

        // A logically empty batch still carries its whole pool — the one extent this
        // specification gives that survives logical emptiness — and the rule is the same.
        // Both spellings of "empty": a zero extent, and the specification's own literal
        // case of a batch holding no sequences at all.
        assert!(sized(ElementType::Float32, vec![0, 1, 1], layout(), &[4, 4, 8], 0).is_ok());
        let no_sequences = LayoutDescriptor::BlockPaged(BlockPagedLayout::new(
            1,
            1,
            0,
            0,
            KvRole::Key,
            None,
            BlockTableIndexType::U32,
        ));
        assert!(sized(
            ElementType::Float32,
            vec![0, 1, 1],
            no_sequences.clone(),
            &[4, 4, 8],
            0
        )
        .is_ok());
        let err = sized(
            ElementType::Float32,
            vec![0, 1, 1],
            no_sequences,
            &[4, 4, 8],
            4,
        )
        .unwrap_err();
        assert!(
            matches!(&err, Error::InvalidLayout(message) if message.contains("byte_offset")),
            "{err:?}"
        );
        let err = sized(ElementType::Float32, vec![0, 1, 1], layout(), &[4, 4, 8], 4).unwrap_err();
        assert!(
            matches!(&err, Error::InvalidLayout(message) if message.contains("byte_offset")),
            "{err:?}"
        );

        // And on the wire, where a producer's descriptor actually arrives from.
        let offset = TensorDescriptor {
            version_major: 1,
            version_minor: 0,
            element_type: ElementType::Float32,
            shape: Shape::new(vec![1, 1, 1]).unwrap(),
            byte_offset: 4,
            layout: layout(),
            buffers: vec![test_buf(), test_buf(), test_buf()],
            quantization: None,
            shard: None,
            statistics: None,
            extension_type: None,
            composite_member: None,
        };
        assert!(matches!(
            TensorDescriptor::decode(&offset.encode().unwrap()).unwrap_err(),
            Error::InvalidLayout(_)
        ));
    }

    /// The empty shortcut must not skip the structural checks that have nothing to do with
    /// arithmetic. These helpers are public and callable without a validated descriptor.
    #[test]
    fn an_empty_shape_does_not_excuse_a_malformed_stride_rank() {
        use crate::layout::StridedLayout;

        let one_stride = LayoutDescriptor::Strided(StridedLayout::new(vec![1]));
        let rank_two = Shape::new(vec![0, 2]).unwrap();
        assert!(matches!(
            one_stride.element_offset_span(&rank_two),
            Err(Error::IndexRankMismatch {
                index_rank: 1,
                shape_rank: 2
            })
        ));
        assert!(one_stride.buffer_element_count(&rank_two).is_err());

        // A dynamic dimension is still an error for these helpers too, empty or not.
        let dynamic_and_empty = Shape::new(vec![0, crate::DYNAMIC]).unwrap();
        assert!(LayoutDescriptor::RowMajor
            .element_offset_span(&dynamic_and_empty)
            .is_err());

        // And the matching rank over an empty shape still spans nothing.
        let two_strides = LayoutDescriptor::Strided(StridedLayout::new(vec![2, 1]));
        assert_eq!(
            two_strides.element_offset_span(&rank_two).unwrap(),
            Some((0, 0))
        );
    }

    /// A statically empty tensor needs no addressing arithmetic to know it needs no bytes,
    /// and asking afterwards made the answer depend on where the zero dimension sat.
    #[test]
    fn an_empty_tensor_is_sized_wherever_its_zero_dimension_sits() {
        for dims in [
            vec![0u64, 1 << 32, 1 << 32],
            vec![1 << 32, 0, 1 << 32],
            vec![1 << 32, 1 << 32, 0],
        ] {
            let shape = Shape::new(dims.clone()).unwrap();
            assert_eq!(shape.element_count(), Some(0), "{dims:?}");
            for layout in [LayoutDescriptor::RowMajor, LayoutDescriptor::ColMajor] {
                assert_eq!(
                    layout.buffer_element_count(&shape).unwrap(),
                    Some(0),
                    "{layout:?} over {dims:?}"
                );
                assert_eq!(
                    layout.element_offset_span(&shape).unwrap(),
                    Some((0, 0)),
                    "{layout:?} over {dims:?}"
                );
            }
        }
    }

    // ── Buffer table cardinality (issue #329) ─────────────────────────────────

    /// Helper: one CPU buffer handle, for tables whose entries are placeholders.
    fn test_buf() -> BufferHandle {
        BufferHandle::new(
            64,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap()
    }

    /// Spec (layouts/csr.md § Buffer Table): CSR names values, col_indices and row_ptr.
    /// A consumer told so would index buffer 2 of a two-entry table.
    #[test]
    fn new_rejects_a_buffer_table_shorter_than_the_layout_requires() {
        use crate::layout::CsrLayout;

        let err = TensorDescriptor::new(
            1,
            0,
            ElementType::Float32,
            Shape::new(vec![3u64, 5]).unwrap(),
            0,
            LayoutDescriptor::Csr(CsrLayout::new(4)),
            vec![test_buf(); 2],
            None,
            None,
            None,
            None,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                Error::BufferTableTooSmall {
                    required: 3,
                    actual: 2,
                    ..
                }
            ),
            "{err:?}"
        );
    }

    /// The bound is a minimum, and what justifies an entry above it is a parameter that
    /// references it (quantization.md § Buffer Table Placement Rules). The fixture carries
    /// the reference rather than a bare surplus entry: whether an *unreferenced* surplus
    /// entry conforms is a separate question this crate does not answer (issue #345).
    #[test]
    fn new_accepts_the_parameter_buffers_above_a_layouts_own() {
        use crate::layout::CsrLayout;
        use crate::quantization::PerChannelAffine;

        // Per-channel symmetric on axis 0 of a [3, 5] tensor: three float32 scales, so
        // the scale entry is exactly 12 bytes (rule 3), at index 3 — the first CSR does
        // not claim.
        let quant = QuantizationDescriptor::PerChannelAffine(
            PerChannelAffine::new_symmetric(0, 3).unwrap(),
        )
        .encode_to_vec();
        let scales = BufferHandle::new(
            12,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap();
        let desc = TensorDescriptor::new(
            1,
            0,
            ElementType::Int8,
            Shape::new(vec![3u64, 5]).unwrap(),
            0,
            LayoutDescriptor::Csr(CsrLayout::new(4)),
            vec![test_buf(), test_buf(), test_buf(), scales],
            Some(quant),
            None,
            None,
            None,
        );
        assert!(desc.is_ok(), "{:?}", desc.unwrap_err());
    }

    /// The same rule on the wire. Every field of `TensorDescriptor` is public, so a
    /// producer can build a short table without passing through `new` — the decode path
    /// is what protects a consumer from one.
    #[test]
    fn decode_rejects_a_buffer_table_shorter_than_the_layout_requires() {
        use crate::layout::CsrLayout;

        let short = TensorDescriptor {
            version_major: 1,
            version_minor: 0,
            element_type: ElementType::Float32,
            shape: Shape::new(vec![3u64, 5]).unwrap(),
            byte_offset: 0,
            layout: LayoutDescriptor::Csr(CsrLayout::new(4)),
            buffers: vec![test_buf()],
            quantization: None,
            shard: None,
            statistics: None,
            extension_type: None,
            composite_member: None,
        };
        let err = TensorDescriptor::decode(&short.encode().unwrap()).unwrap_err();
        assert!(
            matches!(
                err,
                Error::BufferTableTooSmall {
                    required: 3,
                    actual: 1,
                    ..
                }
            ),
            "{err:?}"
        );
    }

    /// Spec (quantization.md § Buffer Table Placement Rules 1–2): a parameter buffer MUST
    /// occupy an entry the layout itself does not use. Index 2 is CSR's row_ptr, so a
    /// reader fed this descriptor would dequantize against a pointer array.
    #[test]
    fn new_rejects_a_quantization_index_inside_the_layouts_own_buffers() {
        use crate::layout::CsrLayout;
        use crate::quantization::PerChannelAffine;

        let quant = QuantizationDescriptor::PerChannelAffine(
            PerChannelAffine::new_symmetric(0, 2).unwrap(),
        )
        .encode_to_vec();
        let err = TensorDescriptor::new(
            1,
            0,
            ElementType::Int8,
            Shape::new(vec![3u64, 5]).unwrap(),
            0,
            LayoutDescriptor::Csr(CsrLayout::new(4)),
            vec![test_buf(); 4],
            Some(quant),
            None,
            None,
            None,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                Error::QuantizationBufferAliasesLayout {
                    index: 2,
                    layout_buffer_count: 3,
                }
            ),
            "{err:?}"
        );
    }

    /// The same scheme one entry higher is where it belongs. The scale entry is sized
    /// exactly — three `float32` scales for axis 0 of a [3, 5] tensor, so 12 bytes — because
    /// a positive control should be conforming in every respect, not only the one on trial
    /// (`quantization.md` § Buffer Table Placement Rules rule 3).
    #[test]
    fn new_accepts_a_quantization_index_above_the_layouts_own_buffers() {
        use crate::layout::CsrLayout;
        use crate::quantization::PerChannelAffine;

        let quant = QuantizationDescriptor::PerChannelAffine(
            PerChannelAffine::new_symmetric(0, 3).unwrap(),
        )
        .encode_to_vec();
        let scales = BufferHandle::new(
            12,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap();
        let desc = TensorDescriptor::new(
            1,
            0,
            ElementType::Int8,
            Shape::new(vec![3u64, 5]).unwrap(),
            0,
            LayoutDescriptor::Csr(CsrLayout::new(4)),
            vec![test_buf(), test_buf(), test_buf(), scales],
            Some(quant),
            None,
            None,
            None,
        );
        assert!(desc.is_ok(), "{:?}", desc.unwrap_err());
    }

    /// Spec (block-paged.md § Paged-Axis Quantization Parameters rule 1.1): per-tensor
    /// affine carries its parameters inline, so the table holds the three layout buffers
    /// and nothing else. ADR-046 recorded this as unenforced for want of this seam.
    #[test]
    fn new_rejects_a_per_tensor_affine_paged_tensor_with_a_fourth_buffer() {
        use crate::layout::{BlockPagedLayout, BlockTableIndexType, KvRole};

        let quant =
            QuantizationDescriptor::PerTensorAffine(crate::PerTensorAffine::new(0.5, 0).unwrap())
                .encode_to_vec();
        let layout = LayoutDescriptor::BlockPaged(BlockPagedLayout::new(
            4,
            5,
            0,
            2,
            KvRole::Key,
            Some(3),
            BlockTableIndexType::U32,
        ));
        let err = TensorDescriptor::new(
            1,
            0,
            ElementType::Int8,
            Shape::new(vec![6u64, 2, 8]).unwrap(),
            0,
            layout,
            vec![test_buf(); 4],
            Some(quant),
            None,
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidLayout(_)), "{err:?}");
    }

    /// Spec (quantization.md): a section shorter than the fixed 4-byte header is not a
    /// quantization section, and 0x00 / 0xFF are permanently reserved. Neither is an
    /// extension scheme, so neither is carried opaquely under any layout.
    #[test]
    fn new_rejects_a_section_that_cannot_be_a_header() {
        for bytes in [vec![], vec![0x01], vec![0x01, 0x00, 0x00]] {
            let found = bytes.len();
            let err = row_major_with_quantization(bytes).unwrap_err();
            assert!(
                matches!(err, Error::QuantizationDescriptorTooShort { found: f, .. } if f == found),
                "{err:?}"
            );
        }
        for tag in [0x00u8, 0xFF] {
            let err = row_major_with_quantization(vec![tag, 0x01, 0x00, 0x00]).unwrap_err();
            assert!(
                matches!(err, Error::InvalidQuantizationSchemeTag(t) if t == tag),
                "{err:?}"
            );
        }
    }

    /// A tag this crate cannot decode leaves a block-paged layout's own compatibility
    /// rules uncheckable, so that layout refuses it — which is what this crate has always
    /// done there, and the asymmetry with other layouts stands pending issue #342.
    #[test]
    fn new_refuses_an_undecodable_scheme_under_a_paged_layout() {
        use crate::layout::{BlockPagedLayout, BlockTableIndexType, KvRole};

        let paged = LayoutDescriptor::BlockPaged(BlockPagedLayout::new(
            4,
            1,
            0,
            1,
            KvRole::Key,
            None,
            BlockTableIndexType::U32,
        ));
        for (tag, is_private) in [(0x06u8, false), (0xF5, true)] {
            let err = TensorDescriptor::new(
                1,
                0,
                ElementType::Float16,
                Shape::new(vec![4u64, 1, 1]).unwrap(),
                0,
                paged.clone(),
                vec![test_buf(); 3],
                Some(vec![tag, 0x01, 0x00, 0x00]),
                None,
                None,
                None,
            )
            .unwrap_err();
            if is_private {
                assert!(
                    matches!(err, Error::PrivateQuantizationSchemeTag(_)),
                    "{err:?}"
                );
            } else {
                assert!(
                    matches!(err, Error::UnknownQuantizationSchemeTag(_)),
                    "{err:?}"
                );
            }
            // The same section under a layout with no rules of its own travels opaque.
            assert!(row_major_with_quantization(vec![tag, 0x01, 0x00, 0x00]).is_ok());
        }
    }

    /// Spec (per-channel-affine.md § Validity Constraints, and the same line in
    /// per-block-affine.md, nf4.md and mxfp.md): the quantized axis must be resolved, since
    /// the scheme's parameter count is a function of `shape[axis]`.
    #[test]
    fn new_rejects_a_quantized_axis_that_is_still_dynamic() {
        use crate::quantization::PerChannelAffine;

        let quant = QuantizationDescriptor::PerChannelAffine(
            PerChannelAffine::new_symmetric(0, 1).unwrap(),
        )
        .encode_to_vec();
        // Two float32 scales for the quantized axis of size 2: the scale entry is exactly
        // eight bytes, which rule 3 requires of a positive control.
        let scales = BufferHandle::new(
            8,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap();
        let with_shape = |dims: Vec<u64>| {
            TensorDescriptor::new(
                1,
                0,
                ElementType::Int8,
                Shape::new(dims).unwrap(),
                0,
                LayoutDescriptor::RowMajor,
                vec![test_buf(), scales],
                Some(quant.clone()),
                None,
                None,
                None,
            )
        };

        let err = with_shape(vec![crate::DYNAMIC, 2]).unwrap_err();
        assert!(matches!(err, Error::InvalidQuantization(_)), "{err:?}");

        // A dynamic dimension the scheme does not quantize is still permitted.
        assert!(with_shape(vec![2, crate::DYNAMIC]).is_ok());
        assert!(with_shape(vec![2, 2]).is_ok());
    }

    /// Spec (quantization.md § Buffer Table Placement Rules): an index must name an entry
    /// that exists and sit on the data buffer's device, and the axis must be within the
    /// rank. All three were checkable from this seam and none was checked.
    #[test]
    fn new_rejects_parameter_references_that_cannot_resolve() {
        use crate::layout::CsrLayout;
        use crate::quantization::PerChannelAffine;

        let csr = |buffers: Vec<BufferHandle>, axis: u32, index: u32, rank_two: bool| {
            let quant = QuantizationDescriptor::PerChannelAffine(
                PerChannelAffine::new_symmetric(axis, index).unwrap(),
            )
            .encode_to_vec();
            let shape = if rank_two {
                Shape::new(vec![2u64, 2]).unwrap()
            } else {
                Shape::new(vec![4u64]).unwrap()
            };
            let layout = if rank_two {
                LayoutDescriptor::Csr(CsrLayout::new(2))
            } else {
                LayoutDescriptor::RowMajor
            };
            TensorDescriptor::new(
                1,
                0,
                ElementType::Int8,
                shape,
                0,
                layout,
                buffers,
                Some(quant),
                None,
                None,
                None,
            )
        };

        // An index one past the end of the table names no buffer at all.
        let err = csr(vec![test_buf(); 3], 0, 3, true).unwrap_err();
        assert!(
            matches!(
                err,
                Error::QuantizationBufferIndexOutOfRange { index: 3, .. }
            ),
            "{err:?}"
        );

        // Rule 4: a parameter buffer sits on the data buffer's device.
        let cuda = BufferHandle::new(
            64,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cuda,
            SyncMode::ProducerSynced,
        )
        .unwrap();
        let err = csr(vec![test_buf(), test_buf(), test_buf(), cuda], 0, 3, true).unwrap_err();
        assert!(matches!(err, Error::DeviceTagMismatch { .. }), "{err:?}");

        // A scheme cannot bound its own axis: it does not know the rank.
        let err = csr(vec![test_buf(); 2], 7, 1, false).unwrap_err();
        assert!(
            matches!(err, Error::QuantizationAxisOutOfBounds { axis: 7, rank: 1 }),
            "{err:?}"
        );
    }

    /// A private scheme tag (0xF0–0xFE) has a payload the spec puts out of band
    /// (quantization.md § Extension Schemes), so none of the rules above can be evaluated
    /// for it. Its bytes travel unexamined rather than being rejected.
    #[test]
    fn new_carries_a_private_quantization_scheme_unexamined() {
        let desc = TensorDescriptor::new(
            1,
            0,
            ElementType::Int8,
            Shape::new(vec![4u64]).unwrap(),
            0,
            LayoutDescriptor::RowMajor,
            vec![test_buf()],
            // Four header bytes and a payload only its definer can read.
            Some(vec![0xF5, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03]),
            None,
            None,
            None,
        );
        assert!(desc.is_ok(), "{:?}", desc.unwrap_err());
    }

    /// A scheme core *does* know is decoded, so a truncated section is rejected rather
    /// than stored. This is what makes the placement rule above checkable at all.
    #[test]
    fn new_rejects_a_truncated_known_quantization_section() {
        let err = TensorDescriptor::new(
            1,
            0,
            ElementType::Int8,
            Shape::new(vec![4u64]).unwrap(),
            0,
            LayoutDescriptor::RowMajor,
            vec![test_buf()],
            // Tag 0x01 is per-tensor affine, whose section is 16 bytes.
            Some(vec![0x01, 0x00, 0x00, 0x00]),
            None,
            None,
            None,
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::QuantizationDescriptorTooShort { .. }),
            "{err:?}"
        );
    }

    #[test]
    fn new_rejects_block_paged_with_shard() {
        use crate::layout::{BlockPagedLayout, BlockTableIndexType, KvRole};

        // Block-paged is rank-3; give the shard a matching rank-3 parent_shape so the
        // rank check passes and we reach the block-paged § Sharding prohibition.
        let shape = Shape::new(vec![6u64, 2, 8]).unwrap();
        let buf = BufferHandle::new(
            64,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap();
        let shard = ShardDescriptor::new(vec![12u64, 2, 8], vec![0u64, 0, 0]).unwrap();
        let layout = LayoutDescriptor::BlockPaged(BlockPagedLayout::new(
            4,
            5,
            0,
            2,
            KvRole::Key,
            Some(3),
            BlockTableIndexType::U32,
        ));
        // page_pool, block_table, seq_ptr: a short table would be rejected before the
        // sharding rule this test is about.
        let err = TensorDescriptor::new(
            1,
            0,
            ElementType::Float16,
            shape,
            0,
            layout,
            vec![buf; 3],
            None,
            Some(shard),
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidLayout(_)));
    }

    #[test]
    fn new_rejects_block_paged_with_incompatible_quantization() {
        use crate::layout::{BlockPagedLayout, BlockTableIndexType, KvRole};
        use crate::quantization::PerChannelAffine;

        // Per-channel quantization on the paged axis (axis 0) is prohibited for a
        // block-paged layout (block-paged.md § Quantization Compatibility). This is the
        // cross-section check wired into TensorDescriptor::new.
        // Scale index 3 sits above the layout's own three buffers, so the placement rule
        // passes and the axis rule is what rejects this descriptor.
        let quant = QuantizationDescriptor::PerChannelAffine(
            PerChannelAffine::new_symmetric(0, 3).unwrap(),
        )
        .encode_to_vec();
        let shape = Shape::new(vec![6u64, 2, 8]).unwrap();
        let buf = BufferHandle::new(
            64,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap();
        let layout = LayoutDescriptor::BlockPaged(BlockPagedLayout::new(
            4,
            5,
            0,
            2,
            KvRole::Key,
            Some(3),
            BlockTableIndexType::U32,
        ));
        let err = TensorDescriptor::new(
            1,
            0,
            ElementType::Float16,
            shape,
            0,
            layout,
            vec![buf; 4],
            Some(quant),
            None,
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidQuantization(_)));
    }

    #[test]
    fn new_accepts_block_paged_with_compatible_quantization() {
        use crate::layout::{BlockPagedLayout, BlockTableIndexType, KvRole};
        use crate::quantization::PerChannelAffine;

        // Per-channel on axis 1 (num_heads) is permitted for block-paged. Scale index 3
        // sits above the layout's own three buffers.
        let quant = QuantizationDescriptor::PerChannelAffine(
            PerChannelAffine::new_symmetric(1, 3).unwrap(),
        )
        .encode_to_vec();
        let shape = Shape::new(vec![6u64, 2, 8]).unwrap();
        // The pool holds every page: 4 pages × 5 tokens × the non-paged dimensions (2 × 8)
        // × 2 bytes per float16 = 640. Sized because the buffer table is now measured as
        // well as counted (issue #349) — a 64-byte pool is a descriptor that promises its
        // consumer an out-of-bounds read.
        let pool = BufferHandle::new(
            640,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap();
        let buf = BufferHandle::new(
            64,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap();
        let layout = LayoutDescriptor::BlockPaged(BlockPagedLayout::new(
            4,
            5,
            0,
            2,
            KvRole::Key,
            Some(3),
            BlockTableIndexType::U32,
        ));
        let desc = TensorDescriptor::new(
            1,
            0,
            ElementType::Float16,
            shape,
            0,
            layout,
            vec![pool, buf, buf, buf],
            Some(quant),
            None,
            None,
            None,
        );
        assert!(desc.is_ok(), "{:?}", desc.unwrap_err());
    }

    // ── NF4 / MXFP at the descriptor-construction seam ──────────────────────────
    //
    // Spec (block-paged.md § Paged-Axis Quantization Parameters rule 1.3 / rule 2 /
    // rule 7): a block-structured scheme on a block-paged tensor MUST declare
    // axis = 0 and block_size == page_size, evaluated against the *physical* pool
    // extent (pool_extent = num_pages * page_size), never shape[0]; MXFP
    // additionally MUST be rejected on an empty pool.
    // `BlockPagedLayout::validate_quantization_compatibility` (see
    // `layout::block_paged::tests`) checks this directly; the tests below exercise
    // the seam one level up — `TensorDescriptor::new`, which decodes the raw
    // quantization bytes and must forward the *right* fields to that check.
    //
    // Every fixture here is built to be wrong in exactly one way. Two traps found
    // by external review (PR #330) recur across the fixtures below, so every one
    // is checked against both:
    //   - an off-axis fixture with block_size != page_size does not isolate the
    //     axis check — a seam that silently forwards axis = 0 would still be
    //     caught by the block_size mismatch (finding H330-04);
    //   - a block_size-mismatch fixture whose pool_extent is smaller than
    //     block_size also trips the scheme's own upper-bound rule, even though
    //     nothing in this seam currently enforces it — fixing that bound later
    //     must not make an existing test ambiguous.
    // Each negative fixture therefore has a positive control proving every other
    // field is valid, so the one remaining rejection is attributable to the field
    // under test — not a claim that the control is what a given mutation breaks.

    /// Patches `encoded`, replacing the *unique* occurrence of the `old` byte
    /// sequence with `new` (same length). Used to build a decode-only fixture for a
    /// quantization payload that `TensorDescriptor::new` would itself refuse to
    /// construct — the point of the patch is to prove `decode`, which routes
    /// through that same constructor, refuses it too. Panics (rather than silently
    /// picking the first match) if `old` does not occur in `encoded` exactly once,
    /// since a non-unique pattern means the patch may not be touching the field
    /// the caller intends.
    fn patch_bytes(encoded: &[u8], old: &[u8], new: &[u8]) -> Vec<u8> {
        assert_eq!(
            old.len(),
            new.len(),
            "a patch must not change the byte length"
        );
        let matches: Vec<usize> = encoded
            .windows(old.len())
            .enumerate()
            .filter(|(_, w)| *w == old)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(
            matches.len(),
            1,
            "expected exactly one occurrence of the byte sequence to patch, found {}",
            matches.len()
        );
        let mut out = encoded.to_vec();
        out[matches[0]..matches[0] + old.len()].copy_from_slice(new);
        out
    }

    /// Unwraps `result`'s error as [`Error::InvalidQuantization`] and asserts its
    /// message contains `needle`. Several fixtures below are now distinguished only
    /// by *which* layout rule fired, so asserting the bare variant is not enough —
    /// this pins the diagnostic instead.
    fn assert_invalid_quantization_containing<T: std::fmt::Debug>(
        result: crate::Result<T>,
        needle: &str,
    ) {
        match result {
            Err(Error::InvalidQuantization(msg)) => assert!(
                msg.contains(needle),
                "expected the message to mention {needle:?}, got {msg:?}"
            ),
            other => panic!(
                "expected Err(Error::InvalidQuantization(_)) containing {needle:?}, got {other:?}"
            ),
        }
    }

    /// NF4 (`0x04`) or MXFP (`0x05`), as a selector for
    /// `block_structured_block_paged_descriptor` — one builder serves every
    /// descriptor-seam test below instead of duplicating buffer-table arithmetic
    /// per scheme.
    #[derive(Clone, Copy)]
    enum BlockStructuredScheme {
        Nf4,
        Mxfp,
    }

    impl BlockStructuredScheme {
        /// One of the scheme's own valid storage types (`Nf4::valid_storage_types`
        /// / `Mxfp::valid_storage_types`). Not cross-checked by `TensorDescriptor::new`
        /// today, but used anyway so each fixture is realistic on its own terms.
        fn element_type(self) -> ElementType {
            match self {
                Self::Nf4 => ElementType::Uint4,
                Self::Mxfp => ElementType::Int8,
            }
        }

        /// Bytes needed to store `elements` values of this scheme's storage type.
        fn storage_bytes(self, elements: u64) -> u64 {
            match self {
                Self::Nf4 => elements.div_ceil(2), // uint4: 2 elements/byte
                Self::Mxfp => elements,            // int8: 1 element/byte
            }
        }

        /// Bytes needed for `n` entries of this scheme's own scale type.
        fn scale_bytes(self, n: u64) -> u64 {
            match self {
                Self::Nf4 => n * 4, // float32 absmax
                Self::Mxfp => n,    // float8_e8m0
            }
        }

        /// Encodes this scheme's quantization payload with the given fields.
        fn quant_bytes(self, axis: u32, block_size: u32, scale_buffer_index: u32) -> Vec<u8> {
            match self {
                Self::Nf4 => QuantizationDescriptor::Nf4(
                    crate::quantization::Nf4::new(axis, block_size, scale_buffer_index).unwrap(),
                )
                .encode_to_vec(),
                Self::Mxfp => QuantizationDescriptor::Mxfp(
                    crate::quantization::Mxfp::new(axis, block_size, scale_buffer_index).unwrap(),
                )
                .encode_to_vec(),
            }
        }
    }

    /// Every physical and logical quantity `block_structured_block_paged_descriptor`
    /// needs, as named fields rather than positional arguments.
    ///
    /// `block_size` and `page_size` are both `u32` and `num_pages`, `num_heads`,
    /// `head_dim` and `logical_tokens` are all `u64`: a positional parameter list
    /// of that shape lets any transposition among same-typed, adjacent fields
    /// compile, and in a rejection test a transposed call can still produce a
    /// rejection — passing for the wrong reason (the same failure mode this round
    /// of tests exists to fix; found by reading the result, not by review). A
    /// struct literal makes `page_size: 16, block_size: 32` visible at every call
    /// site and turns a transposition into a compile error.
    #[derive(Clone, Copy)]
    struct BlockStructuredFixture {
        pub axis: u32,
        pub block_size: u32,
        pub page_size: u32,
        pub num_pages: u64,
        pub num_heads: u64,
        pub head_dim: u64,
        /// `shape[0]`, deliberately independent of `pool_extent = num_pages *
        /// page_size`: the layout's paged-axis rules are defined in terms of the
        /// *physical* pool, never the logical token count (ADR-046), and a
        /// fixture that always sets this equal to `pool_extent` could not catch a
        /// later reintroduction of a logical-extent check.
        pub logical_tokens: u64,
    }

    impl Default for BlockStructuredFixture {
        /// `page_size = 16` is the one value that satisfies every block-structured
        /// scheme's own minimum `block_size` at once — per-block-affine's floor is
        /// 2, NF4's is 8, MXFP's is 16, and block-paged.md's own note observes
        /// that 16 and 32 admit all three — so this is a genuinely ordinary
        /// baseline rather than an arbitrary pick. The NF4 fixtures below
        /// deliberately use a different `page_size` (8) and are spelled out in
        /// full instead of overriding this default, since overriding most of its
        /// seven fields would not be shorter.
        fn default() -> Self {
            Self {
                axis: 0,
                block_size: 16,
                page_size: 16,
                num_pages: 1,
                num_heads: 16,
                head_dim: 1,
                logical_tokens: 16,
            }
        }
    }

    /// Builds a block-paged tensor with a block-structured (NF4/MXFP)
    /// quantization section. One sequence references `ceil(logical_tokens /
    /// page_size)` physical pages, `0..n`, when `logical_tokens > 0`; the batch
    /// has zero sequences when it is `0`.
    fn block_structured_block_paged_descriptor(
        scheme: BlockStructuredScheme,
        fixture: BlockStructuredFixture,
    ) -> crate::Result<TensorDescriptor> {
        use crate::layout::{BlockPagedLayout, BlockTableIndexType, KvRole};

        let BlockStructuredFixture {
            axis,
            block_size,
            page_size,
            num_pages,
            num_heads,
            head_dim,
            logical_tokens,
        } = fixture;

        const SCALE_BUFFER_INDEX: u32 = 3;
        let num_seqs: u32 = u32::from(logical_tokens > 0);
        let pages_referenced: u64 = if logical_tokens == 0 {
            0
        } else {
            logical_tokens.div_ceil(u64::from(page_size))
        };

        let quant = scheme.quant_bytes(axis, block_size, SCALE_BUFFER_INDEX);
        let shape = Shape::new(vec![logical_tokens, num_heads, head_dim]).unwrap();
        let page_pool = BufferHandle::new(
            scheme.storage_bytes(num_pages * u64::from(page_size) * num_heads * head_dim),
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )?;
        let block_table = BufferHandle::new(
            pages_referenced * 4, // physical page ids [0..pages_referenced), as uint32
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )?;
        let seq_ptr = BufferHandle::new(
            (u64::from(num_seqs) + 1) * 4, // uint32
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )?;
        let scales = BufferHandle::new(
            scheme.scale_bytes(num_pages * num_heads * head_dim),
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )?;
        let layout = LayoutDescriptor::BlockPaged(BlockPagedLayout::new(
            page_size,
            num_pages,
            0,
            num_seqs,
            KvRole::Key,
            Some(0),
            BlockTableIndexType::U32,
        ));
        TensorDescriptor::new(
            1,
            0,
            scheme.element_type(),
            shape,
            0,
            layout,
            vec![page_pool, block_table, seq_ptr, scales],
            Some(quant),
            None,
            None,
            None,
        )
    }

    /// Positive control for the NF4 off-axis and block-size-mismatch cases below:
    /// proves every field but `axis` is valid, so the negative tests' rejections
    /// are attributable to `axis`/`block_size` alone. Also round-trips the
    /// descriptor through the binary codec, since `decode` routes through this
    /// same constructor.
    #[test]
    fn new_accepts_block_paged_with_axis_0_nf4_quantization_and_round_trips() {
        let desc = block_structured_block_paged_descriptor(
            BlockStructuredScheme::Nf4,
            BlockStructuredFixture {
                axis: 0,
                block_size: 8,
                page_size: 8,
                num_pages: 1,
                num_heads: 8,
                head_dim: 1,
                logical_tokens: 8,
            },
        )
        .unwrap();
        let encoded = desc.encode().unwrap();
        let decoded = TensorDescriptor::decode(&encoded).unwrap();
        assert_eq!(decoded, desc);
    }

    /// `block_size == page_size (8)`, so the block-size check cannot fire;
    /// `axis = 1` is the only thing wrong with this descriptor.
    #[test]
    fn new_rejects_block_paged_with_off_axis_nf4_quantization() {
        let result = block_structured_block_paged_descriptor(
            BlockStructuredScheme::Nf4,
            BlockStructuredFixture {
                axis: 1,
                block_size: 8,
                page_size: 8,
                num_pages: 1,
                num_heads: 8,
                head_dim: 1,
                logical_tokens: 8,
            },
        );
        assert_invalid_quantization_containing(result, "requires axis = 0");

        // The same rejection must hold on decode. The invalid descriptor cannot be
        // built directly (that is the assertion above), so patch a validly-encoded
        // sibling's NF4 payload to the rejected axis instead.
        let valid = block_structured_block_paged_descriptor(
            BlockStructuredScheme::Nf4,
            BlockStructuredFixture {
                axis: 0,
                block_size: 8,
                page_size: 8,
                num_pages: 1,
                num_heads: 8,
                head_dim: 1,
                logical_tokens: 8,
            },
        )
        .unwrap()
        .encode()
        .unwrap();
        let valid_quant = BlockStructuredScheme::Nf4.quant_bytes(0, 8, 3);
        let invalid_quant = BlockStructuredScheme::Nf4.quant_bytes(1, 8, 3);
        let patched = patch_bytes(&valid, &valid_quant, &invalid_quant);
        let decoded = TensorDescriptor::decode(&patched);
        assert_invalid_quantization_containing(decoded, "requires axis = 0");
    }

    /// `axis = 0` is correct; `num_pages = 2` makes `pool_extent = 16 >= block_size`,
    /// so NF4's own upper-bound rule (`block_size <= pool_extent`) is satisfied too —
    /// `block_size = 16 != page_size (8)` is the only thing wrong with this
    /// descriptor.
    #[test]
    fn new_rejects_block_paged_with_nf4_block_size_mismatch() {
        let result = block_structured_block_paged_descriptor(
            BlockStructuredScheme::Nf4,
            BlockStructuredFixture {
                axis: 0,
                block_size: 16,
                page_size: 8,
                num_pages: 2,
                num_heads: 8,
                head_dim: 1,
                logical_tokens: 16,
            },
        );
        assert_invalid_quantization_containing(result, "requires block_size == page_size");

        let valid = block_structured_block_paged_descriptor(
            BlockStructuredScheme::Nf4,
            BlockStructuredFixture {
                axis: 0,
                block_size: 8,
                page_size: 8,
                num_pages: 2,
                num_heads: 8,
                head_dim: 1,
                logical_tokens: 16,
            },
        )
        .unwrap()
        .encode()
        .unwrap();
        let valid_quant = BlockStructuredScheme::Nf4.quant_bytes(0, 8, 3);
        let invalid_quant = BlockStructuredScheme::Nf4.quant_bytes(0, 16, 3);
        let patched = patch_bytes(&valid, &valid_quant, &invalid_quant);
        let decoded = TensorDescriptor::decode(&patched);
        assert_invalid_quantization_containing(decoded, "requires block_size == page_size");
    }

    /// A positive *physical* extent (`num_pages * page_size = 8 > 0`) with a
    /// zero-sized non-paged dimension (`num_heads = 0`): the paged-axis check must
    /// key off `pool_extent`, not off the tensor's total element count (which is
    /// zero here).
    #[test]
    fn new_accepts_block_paged_with_zero_sized_non_paged_dimension_under_nf4_and_round_trips() {
        let desc = block_structured_block_paged_descriptor(
            BlockStructuredScheme::Nf4,
            BlockStructuredFixture {
                axis: 0,
                block_size: 8,
                page_size: 8,
                num_pages: 1,
                num_heads: 0,
                head_dim: 1,
                logical_tokens: 8,
            },
        )
        .unwrap();
        let encoded = desc.encode().unwrap();
        let decoded = TensorDescriptor::decode(&encoded).unwrap();
        assert_eq!(decoded, desc);
    }

    /// NF4, unlike MXFP, has no positive-extent requirement — rule 7 names MXFP
    /// alone — so a genuinely empty pool (`num_pages = 0`, `num_seqs = 0`) composes
    /// fine for it; `axis = 0` and `block_size == page_size` are the only things
    /// this fixture requires. Reused below as the decode-fixture base for
    /// `new_rejects_block_paged_with_mxfp_on_empty_pool`.
    #[test]
    fn new_accepts_block_paged_with_empty_pool_nf4_quantization_and_round_trips() {
        let desc = block_structured_block_paged_descriptor(
            BlockStructuredScheme::Nf4,
            BlockStructuredFixture {
                num_pages: 0,
                logical_tokens: 0,
                ..Default::default()
            },
        )
        .unwrap();
        let encoded = desc.encode().unwrap();
        let decoded = TensorDescriptor::decode(&encoded).unwrap();
        assert_eq!(decoded, desc);
    }

    /// Positive control for the MXFP off-axis and block-size-mismatch cases below.
    /// `num_heads = 16 = pool_extent`, deliberately (external review, PR #330): at
    /// `axis = 1` the candidate extent is also `16`, a positive multiple of
    /// `block_size = 16`, so MXFP's own extent rule passes on *both* candidate
    /// axes and cannot stand in for the layout's axis check.
    #[test]
    fn new_accepts_block_paged_with_axis_0_mxfp_quantization_and_round_trips() {
        let desc = block_structured_block_paged_descriptor(
            BlockStructuredScheme::Mxfp,
            Default::default(),
        )
        .unwrap();
        let encoded = desc.encode().unwrap();
        let decoded = TensorDescriptor::decode(&encoded).unwrap();
        assert_eq!(decoded, desc);
    }

    /// `block_size == page_size (16)` and `num_heads (16)` is also a positive
    /// multiple of `16`, so MXFP's own extent rule does not discriminate between
    /// the two candidate axes; `axis = 1` is rejected for the layout's axis rule
    /// alone.
    #[test]
    fn new_rejects_block_paged_with_off_axis_mxfp_quantization() {
        let result = block_structured_block_paged_descriptor(
            BlockStructuredScheme::Mxfp,
            BlockStructuredFixture {
                axis: 1,
                ..Default::default()
            },
        );
        assert_invalid_quantization_containing(result, "requires axis = 0");

        let valid = block_structured_block_paged_descriptor(
            BlockStructuredScheme::Mxfp,
            Default::default(),
        )
        .unwrap()
        .encode()
        .unwrap();
        let valid_quant = BlockStructuredScheme::Mxfp.quant_bytes(0, 16, 3);
        let invalid_quant = BlockStructuredScheme::Mxfp.quant_bytes(1, 16, 3);
        let patched = patch_bytes(&valid, &valid_quant, &invalid_quant);
        let decoded = TensorDescriptor::decode(&patched);
        assert_invalid_quantization_containing(decoded, "requires axis = 0");
    }

    /// `axis = 0` is correct; `num_pages = 2` makes `pool_extent = 32`, a positive
    /// multiple of `block_size = 32`, so MXFP's own extent rule is satisfied —
    /// `block_size = 32 != page_size (16)` is the only thing wrong with this
    /// descriptor. This is the case a seam that forwards a constant `block_size`
    /// (rather than the scheme's own) reaches nothing else to reject: the positive
    /// control and the off-axis case above both use `block_size == page_size`.
    #[test]
    fn new_rejects_block_paged_with_mxfp_block_size_mismatch() {
        let result = block_structured_block_paged_descriptor(
            BlockStructuredScheme::Mxfp,
            BlockStructuredFixture {
                block_size: 32,
                num_pages: 2,
                logical_tokens: 32,
                ..Default::default()
            },
        );
        assert_invalid_quantization_containing(result, "requires block_size == page_size");

        let valid = block_structured_block_paged_descriptor(
            BlockStructuredScheme::Mxfp,
            BlockStructuredFixture {
                num_pages: 2,
                logical_tokens: 32,
                ..Default::default()
            },
        )
        .unwrap()
        .encode()
        .unwrap();
        let valid_quant = BlockStructuredScheme::Mxfp.quant_bytes(0, 16, 3);
        let invalid_quant = BlockStructuredScheme::Mxfp.quant_bytes(0, 32, 3);
        let patched = patch_bytes(&valid, &valid_quant, &invalid_quant);
        let decoded = TensorDescriptor::decode(&patched);
        assert_invalid_quantization_containing(decoded, "requires block_size == page_size");
    }

    /// `axis = 0` and `block_size == page_size (16)` are both otherwise valid;
    /// `num_pages = 0` is the only thing wrong with this descriptor (spec rule 7).
    #[test]
    fn new_rejects_block_paged_with_mxfp_on_empty_pool() {
        let empty_pool = BlockStructuredFixture {
            num_pages: 0,
            logical_tokens: 0,
            ..Default::default()
        };
        let result =
            block_structured_block_paged_descriptor(BlockStructuredScheme::Mxfp, empty_pool);
        assert_invalid_quantization_containing(result, "positive quantized extent");

        // The same rejection must hold on decode. `num_pages` lives in the
        // block-paged layout payload, not the quantization payload, so the
        // invalid combination cannot be reached by patching the quant section of
        // *this* fixture's own valid sibling (there is none: MXFP rejects every
        // num_pages = 0 descriptor). Instead, reuse the NF4 empty-pool fixture
        // above — same shape, same buffers, same layout, differing only in which
        // scheme the quant section names — since NF4 alone constructs on an empty
        // pool.
        let nf4_sibling =
            block_structured_block_paged_descriptor(BlockStructuredScheme::Nf4, empty_pool)
                .unwrap()
                .encode()
                .unwrap();
        let nf4_quant = BlockStructuredScheme::Nf4.quant_bytes(0, 16, 3);
        let mxfp_quant = BlockStructuredScheme::Mxfp.quant_bytes(0, 16, 3);
        let mut patched = patch_bytes(&nf4_sibling, &nf4_quant, &mxfp_quant);

        // The sibling's header still carries NF4's own storage type (uint4),
        // which is not a valid MXFP storage type — patch that too, so the empty
        // pool is the only invalid thing about the decoded descriptor, not
        // storage type as well. `type_tag` sits right after the fixed header
        // fields preceding it: 4-byte magic + 1-byte version_major + 1-byte
        // version_minor + 4-byte descriptor_length + 4-byte flags (see
        // `encode.rs`'s own field order).
        const TYPE_TAG_OFFSET: usize = 4 + 1 + 1 + 4 + 4;
        assert_eq!(
            patched[TYPE_TAG_OFFSET],
            ElementType::Uint4.tag(),
            "offset formula must point at NF4's own storage type (uint4) in the patched encoding"
        );
        patched[TYPE_TAG_OFFSET] = ElementType::Int8.tag();

        let decoded = TensorDescriptor::decode(&patched);
        assert_invalid_quantization_containing(decoded, "positive quantized extent");
    }

    /// MXFP's positive-extent requirement reads `pool_extent` alone: `num_heads = 0`
    /// here makes the page pool, the scale array, and every other buffer tied to
    /// `num_heads` or `head_dim` zero-sized (zero stored slots, zero parameters),
    /// while `pool_extent = num_pages * page_size = 16` stays a positive multiple
    /// of `block_size`. Without this test, a future change that rejected MXFP
    /// whenever the page pool's byte size is zero would pass every other test in
    /// this file — the empty-pool test above zeroes `pool_extent` itself, and the
    /// logical-token-count test below keeps `num_heads`/`head_dim` positive.
    #[test]
    fn new_accepts_block_paged_with_mxfp_quantization_despite_zero_stored_slots_and_round_trips() {
        let desc = block_structured_block_paged_descriptor(
            BlockStructuredScheme::Mxfp,
            BlockStructuredFixture {
                num_heads: 0,
                head_dim: 2,
                logical_tokens: 0,
                ..Default::default()
            },
        )
        .unwrap();
        let encoded = desc.encode().unwrap();
        let decoded = TensorDescriptor::decode(&encoded).unwrap();
        assert_eq!(decoded, desc);
    }

    /// The paged-axis rules are defined in terms of `pool_extent`, never
    /// `shape[0]` (ADR-046): a logical token count of 16 (a full page), 3 (a
    /// partial trailing page) or 0 (an empty batch over a nonempty pool) must all
    /// accept identically against one 16-slot page. This is the one property every
    /// *other* positive fixture in this file fails to exercise, since they all set
    /// `shape[0] == pool_extent`.
    #[test]
    fn new_accepts_block_paged_with_mxfp_quantization_regardless_of_logical_token_count() {
        for logical_tokens in [16u64, 3, 0] {
            let desc = block_structured_block_paged_descriptor(
                BlockStructuredScheme::Mxfp,
                BlockStructuredFixture {
                    logical_tokens,
                    ..Default::default()
                },
            )
            .unwrap_or_else(|e| {
                panic!("logical_tokens = {logical_tokens} should be accepted, got {e:?}")
            });
            let encoded = desc.encode().unwrap();
            let decoded = TensorDescriptor::decode(&encoded).unwrap();
            assert_eq!(decoded, desc, "logical_tokens = {logical_tokens}");
        }
    }

    #[test]
    fn new_rejects_csf_with_shard() {
        use crate::layout::CsfLayout;

        // CSF is rank-3+; give the shard a matching rank-3 parent_shape so the rank
        // check passes and we reach the CSF § Sharding prohibition.
        let shape = Shape::new(vec![2u64, 3, 4]).unwrap();
        let buf = BufferHandle::new(
            64,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap();
        let shard = ShardDescriptor::new(vec![4u64, 3, 4], vec![0u64, 0, 0]).unwrap();
        let layout = LayoutDescriptor::Csf(CsfLayout::new(4, vec![0, 1, 2]));
        // CSF owns 2 * rank + 1 buffers; a short table would be rejected before the
        // sharding rule this test is about.
        let err = TensorDescriptor::new(
            1,
            0,
            ElementType::Float32,
            shape,
            0,
            layout,
            vec![buf; 7],
            None,
            Some(shard),
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidLayout(_)));
    }

    // ── round-trip with optional sections ────────────────────────────────────

    #[test]
    fn round_trip_with_shard() {
        use crate::layout::LayoutDescriptor;
        let shape = Shape::new(vec![4u64, 8]).unwrap();
        let buf = BufferHandle::new(
            128,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap();
        let shard = ShardDescriptor::new(vec![10u64, 20], vec![0u64, 4]).unwrap();
        let desc = TensorDescriptor::new(
            1,
            0,
            ElementType::Float32,
            shape,
            0,
            LayoutDescriptor::RowMajor,
            vec![buf],
            None,
            Some(shard),
            None,
            None,
        )
        .unwrap();
        let decoded = TensorDescriptor::decode(&desc.encode().unwrap()).unwrap();
        assert_eq!(decoded, desc);
    }

    #[test]
    fn round_trip_with_quantization_payload() {
        let shape = Shape::new(vec![8u64]).unwrap();
        let buf = BufferHandle::new(
            64,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap();
        // A private scheme tag (0xF0-0xFE): core cannot decode the payload and does not
        // try, so this pins both the round trip and that pass-through.
        let quant_bytes = vec![0xF0u8, 0x00, 0x00, 0x00, 0xAB, 0xCD];
        let desc = TensorDescriptor::new(
            1,
            0,
            ElementType::Int8,
            shape,
            0,
            LayoutDescriptor::RowMajor,
            vec![buf],
            Some(quant_bytes),
            None,
            None,
            None,
        )
        .unwrap();
        let decoded = TensorDescriptor::decode(&desc.encode().unwrap()).unwrap();
        assert_eq!(decoded, desc);
    }

    #[test]
    fn round_trip_with_statistics() {
        use crate::descriptor::statistics::{Statistics, StatisticsMask};
        let shape = Shape::new(vec![16u64]).unwrap();
        let buf = BufferHandle::new(
            128,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap();
        let stats = Statistics {
            computed_mask: StatisticsMask(StatisticsMask::NNZ_VALID),
            nnz: 10,
            sparsity_ratio: 0.0,
            value_min: 0.0,
            value_max: 0.0,
            value_abs_max: 0.0,
            value_mean: 0.0,
            value_stddev: 0.0,
            nm_n: 0,
            nm_m: 0,
            has_nan: false,
            has_inf: false,
        };
        let desc = TensorDescriptor::new(
            1,
            0,
            ElementType::Float32,
            shape,
            0,
            LayoutDescriptor::RowMajor,
            vec![buf],
            None,
            None,
            Some(stats),
            None,
        )
        .unwrap();
        let encoded = desc.encode().unwrap();
        let decoded = TensorDescriptor::decode(&encoded).unwrap();
        assert_eq!(decoded.statistics.as_ref().unwrap().nnz, 10);
        assert!(decoded.flags().has_statistics());
    }

    #[test]
    fn round_trip_strided_layout() {
        use crate::layout::StridedLayout;
        let shape = Shape::new(vec![3u64, 4]).unwrap();
        let buf = BufferHandle::new(
            192,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap();
        let layout = LayoutDescriptor::Strided(StridedLayout::new(vec![8i64, 1]));
        let desc = TensorDescriptor::new(
            1,
            0,
            ElementType::Float32,
            shape,
            0,
            layout,
            vec![buf],
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let decoded = TensorDescriptor::decode(&desc.encode().unwrap()).unwrap();
        assert_eq!(decoded, desc);
    }

    #[test]
    fn round_trip_coo_layout() {
        use crate::layout::CooLayout;
        let shape = Shape::new(vec![10u64, 10]).unwrap();
        // COO requires 2 buffers (values + indices)
        let buf0 = BufferHandle::new(
            64,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap();
        let buf1 = BufferHandle::new(
            128,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap();
        let layout = LayoutDescriptor::Coo(CooLayout::new(5, true));
        let desc = TensorDescriptor::new(
            1,
            0,
            ElementType::Float32,
            shape,
            0,
            layout,
            vec![buf0, buf1],
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let decoded = TensorDescriptor::decode(&desc.encode().unwrap()).unwrap();
        assert_eq!(decoded, desc);
    }

    // ── C-1: Extension type round-trip ────────────────────────────────────────

    /// A descriptor with ElementType::Extension(0xF1) and a populated
    /// ExtensionTypeDescriptor must round-trip through encode/decode unchanged.
    #[test]
    fn round_trip_extension_element_type() {
        use crate::descriptor::ExtensionTypeDescriptor;
        let shape = Shape::new(vec![4u64]).unwrap();
        let buf = BufferHandle::new(
            64,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap();
        // 8-bit integer extension type, packing_factor=1.
        let ext =
            ExtensionTypeDescriptor::new(8, 1, false, true, 0, 0, 0, 0, false, false).unwrap();
        let desc = TensorDescriptor::new(
            1,
            0,
            ElementType::Extension(0xF1),
            shape,
            0,
            LayoutDescriptor::RowMajor,
            vec![buf],
            None,
            None,
            None,
            Some(ext.clone()),
        )
        .unwrap();
        let encoded = desc.encode().unwrap();
        let decoded = TensorDescriptor::decode(&encoded).unwrap();
        assert_eq!(decoded.element_type, ElementType::Extension(0xF1));
        assert_eq!(decoded.extension_type.as_ref().unwrap().bit_width, 8);
        assert_eq!(decoded, desc);
    }

    // ── H-1: Buffer count ceiling ─────────────────────────────────────────────

    /// Constructing a TensorDescriptor with 256 buffers must be rejected at
    /// new() with InvalidLayout, not silently truncated.
    #[test]
    fn new_rejects_buffer_count_exceeding_255() {
        let shape = Shape::new(vec![4u64]).unwrap();
        let buffers: Vec<BufferHandle> = (0..256)
            .map(|_| {
                BufferHandle::new(
                    64,
                    MIN_BUFFER_ALIGNMENT,
                    DeviceTag::Cpu,
                    SyncMode::ProducerSynced,
                )
                .unwrap()
            })
            .collect();
        let err = TensorDescriptor::new(
            1,
            0,
            ElementType::Float32,
            shape,
            0,
            LayoutDescriptor::RowMajor,
            buffers,
            None,
            None,
            None,
            None,
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::InvalidLayout(_)),
            "expected InvalidLayout, got {err:?}"
        );
    }

    // ── M-2: descriptor_length mismatch ───────────────────────────────────────

    /// Patching descriptor_length to declared+1 (without adding a real byte)
    /// must produce DescriptorLengthMismatch on decode.
    #[test]
    fn decode_descriptor_length_mismatch() {
        let desc = worked_example();
        let mut bytes = desc.encode().unwrap();
        // descriptor_length is a little-endian u32 at bytes[6..10].
        let declared = u32::from_le_bytes([bytes[6], bytes[7], bytes[8], bytes[9]]);
        let patched = declared + 1;
        bytes[6..10].copy_from_slice(&patched.to_le_bytes());
        let err = TensorDescriptor::decode(&bytes).unwrap_err();
        assert!(
            matches!(err, Error::DescriptorLengthMismatch { .. }),
            "expected DescriptorLengthMismatch, got {err:?}"
        );
    }

    // ── M-3: tiled nesting too deep ───────────────────────────────────────────

    /// A tiled descriptor nested 9 levels deep (exceeding MAX_RECURSION_DEPTH=8)
    /// must be rejected with SubpavingNestingTooDeep on decode.
    ///
    /// The layout bytes are hand-crafted to bypass TiledLayout::new's own depth
    /// guard (which fires at construction), producing wire bytes that the decoder
    /// must reject at the depth limit.
    #[test]
    fn decode_tiled_nesting_too_deep() {
        // Hand-craft 9-level nested tiled layout bytes for rank=1.
        // Each tiled level for rank=1 with inner_layout=TAG_TILED (0x04):
        //   tile_shape u64[1] = 8 bytes
        //   outer_layout u8   = 0x01 (row-major)
        //   inner_layout u8   = 0x04 (tiled, recurse) OR 0x01 (innermost)
        //   _reserved u16     = 0x0000
        // Total per level: 12 bytes.
        // 9 levels (0..=8): 9 × 12 = 108 bytes of layout payload.
        let mut layout_bytes: Vec<u8> = Vec::new();
        for level in 0..9u32 {
            // tile_shape[0] = 2 (LE u64)
            layout_bytes.extend_from_slice(&2u64.to_le_bytes());
            // outer_layout = 0x01 (row-major)
            layout_bytes.push(0x01);
            // inner_layout: 0x04 (nested tiled) for levels 0..8, 0x01 (row-major) for level 8
            if level < 8 {
                layout_bytes.push(0x04); // TAG_TILED — recurse
            } else {
                layout_bytes.push(0x01); // innermost — row-major
            }
            // _reserved[2]
            layout_bytes.extend_from_slice(&[0x00, 0x00]);
        }

        // Build a minimal valid descriptor for a rank-1 float32 tensor with a
        // shallow (1-level) tiled layout, then splice in the 9-level bytes.
        use crate::layout::TiledLayout;
        let shape = Shape::new(vec![2u64]).unwrap();
        let buf = BufferHandle::new(
            64,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap();
        let shallow = LayoutDescriptor::Tiled(Box::new(
            TiledLayout::new(vec![2u64], 0x01, 0x01, None, None, None).unwrap(),
        ));
        let desc = TensorDescriptor::new(
            1,
            0,
            ElementType::Float32,
            shape,
            0,
            shallow,
            vec![buf],
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let mut encoded = desc.encode().unwrap();

        // Splice: layout payload starts at offset 36
        // (fixed header 20 + shape u64[1] 8 + byte_offset u64 8).
        // The shallow 1-level tiled layout for rank=1: 12 bytes.
        let layout_start = 36usize;
        let shallow_layout_len = 12usize;
        let after_layout = layout_start + shallow_layout_len;

        let rest = encoded[after_layout..].to_vec();
        encoded.truncate(layout_start);
        encoded.extend_from_slice(&layout_bytes);
        encoded.extend_from_slice(&rest);

        // Back-patch descriptor_length (bytes 6..10).
        let new_len = encoded.len() as u32;
        encoded[6..10].copy_from_slice(&new_len.to_le_bytes());

        // Decoding must fail at the depth guard (MAX_RECURSION_DEPTH = 8).
        let err = TensorDescriptor::decode(&encoded).unwrap_err();
        assert!(
            matches!(err, Error::SubpavingNestingTooDeep),
            "expected SubpavingNestingTooDeep, got {err:?}"
        );
    }

    // ── ADR-027 D-1: composite head buffer-table carve-out ───────────────────

    fn composite_head(member_count: u32) -> TensorDescriptor {
        use crate::layout::{CompositeLayout, CompositionRule};
        let layout = LayoutDescriptor::Composite(
            CompositeLayout::new(CompositionRule::Group, member_count).unwrap(),
        );
        TensorDescriptor::new(
            1,
            0,
            ElementType::Float32,
            Shape::new(vec![4u64]).unwrap(),
            0,
            layout,
            vec![],
            None,
            None,
            None,
            None,
        )
        .unwrap()
    }

    /// A composite head (`layout_tag = 0x0B`) with an empty buffer table is the
    /// *only* valid buffer table for that layout, and round-trips cleanly.
    #[test]
    fn composite_head_empty_buffers_round_trips() {
        let desc = composite_head(0);
        let decoded = TensorDescriptor::decode(&desc.encode().unwrap()).unwrap();
        assert_eq!(decoded, desc);
        assert!(decoded.buffers.is_empty());
    }

    /// A non-empty buffer table on a composite head is rejected.
    #[test]
    fn composite_head_nonzero_buffer_count_rejected() {
        use crate::layout::{CompositeLayout, CompositionRule};
        let buf = BufferHandle::new(
            64,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap();
        let layout =
            LayoutDescriptor::Composite(CompositeLayout::new(CompositionRule::Group, 0).unwrap());
        let err = TensorDescriptor::new(
            1,
            0,
            ElementType::Float32,
            Shape::new(vec![4u64]).unwrap(),
            0,
            layout,
            vec![buf],
            None,
            None,
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, Error::CompositeHeadHasBuffers { count: 1 }));
    }

    /// A non-zero `byte_offset` on a composite head is rejected.
    #[test]
    fn composite_head_nonzero_byte_offset_rejected() {
        use crate::layout::{CompositeLayout, CompositionRule};
        let layout =
            LayoutDescriptor::Composite(CompositeLayout::new(CompositionRule::Group, 0).unwrap());
        let err = TensorDescriptor::new(
            1,
            0,
            ElementType::Float32,
            Shape::new(vec![4u64]).unwrap(),
            8, // non-zero byte_offset
            layout,
            vec![],
            None,
            None,
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            Error::CompositeHeadHasByteOffset { byte_offset: 8 }
        ));
    }

    /// A composite head MUST NOT set `HAS_QUANTIZATION` (it owns no stored data).
    #[test]
    fn composite_head_with_quantization_rejected() {
        use crate::layout::{CompositeLayout, CompositionRule};
        let layout =
            LayoutDescriptor::Composite(CompositeLayout::new(CompositionRule::Group, 0).unwrap());
        let err = TensorDescriptor::new(
            1,
            0,
            ElementType::Float32,
            Shape::new(vec![4u64]).unwrap(),
            0,
            layout,
            vec![],
            Some(vec![0x01, 0x00, 0x00, 0x00]),
            None,
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, Error::CompositeHeadHasQuantization));
    }

    /// A composite head carrying a Composite Member section itself (not a
    /// member of a further-enclosing composite) is rejected at encode time.
    #[test]
    fn composite_head_with_composite_member_rejected_at_encode() {
        use crate::descriptor::composite_member::CompositeMemberDescriptor;
        let desc = composite_head(0).with_composite_member(CompositeMemberDescriptor::new(
            crate::descriptor::MemberRole::Base,
        ));
        let err = desc.encode().unwrap_err();
        assert!(matches!(err, Error::InvalidLayout(_)));
    }

    /// The same invariant, enforced symmetrically on the decode path: a
    /// hand-crafted composite head with `HAS_COMPOSITE_MEMBER` set and a valid
    /// 16-byte Composite Member section appended is rejected.
    #[test]
    fn composite_head_with_composite_member_rejected_at_decode() {
        let desc = composite_head(0);
        let mut encoded = desc.encode().unwrap();

        // Set HAS_COMPOSITE_MEMBER (bit 4 = 0x10) in the flags field at offset 10.
        encoded[10] |= DescriptorFlags::HAS_COMPOSITE_MEMBER as u8;

        // Append a valid 16-byte Composite Member section (member_role=0x00, 15
        // zero reserved bytes) — this is the last section per spec wire order.
        let mut cm_bytes = vec![0x00u8]; // member_role = Correction
        cm_bytes.extend(std::iter::repeat_n(0u8, 15)); // _reserved
        encoded.extend_from_slice(&cm_bytes);

        // Back-patch descriptor_length.
        let new_len = encoded.len() as u32;
        encoded[6..10].copy_from_slice(&new_len.to_le_bytes());

        let err = TensorDescriptor::decode(&encoded).unwrap_err();
        assert!(matches!(err, Error::InvalidLayout(_)));
    }

    /// A non-composite descriptor with `with_composite_member` set round-trips
    /// through full encode/decode.
    #[test]
    fn with_composite_member_round_trips() {
        use crate::descriptor::composite_member::CompositeMemberDescriptor;
        let desc = worked_example().with_composite_member(CompositeMemberDescriptor::new(
            crate::descriptor::MemberRole::Base,
        ));
        assert!(desc.flags().has_composite_member());
        let decoded = TensorDescriptor::decode(&desc.encode().unwrap()).unwrap();
        assert_eq!(decoded, desc);
        assert_eq!(
            decoded.composite_member.unwrap().member_role,
            crate::descriptor::MemberRole::Base
        );
    }
}
