//! Layout descriptors for the Hurray tensor interchange format.
//!
//! Every tensor descriptor includes a **layout tag** (`uint8`) and a
//! layout-specific payload that together describe how elements are arranged in
//! memory. This module provides the [`LayoutDescriptor`] enum and all per-layout
//! payload structs.
//!
//! ## Layout tag space
//!
//! | Range | Allocation |
//! |-------|-----------|
//! | `0x00` | Reserved (permanently invalid) |
//! | `0x01`–`0x0B` | Core named layouts (Tier 1), including the Composite / Virtual head (`0x0B`, ADR-027) |
//! | `0x0C`–`0x3F` | Reserved for future specification versions |
//! | `0x40` | Hilbert curve layout (Tier 2) |
//! | `0x41`–`0x7F` | Reserved for future specification versions |
//! | `0x80`–`0xEF` | Reserved for future specification versions |
//! | `0xF0`–`0xFE` | Implementation-private extension layouts |
//! | `0xFF` | Reserved (permanently invalid) |
//!
//! ## Strict vs permissive mode
//!
//! The [`LayoutDescriptor`] enum's named variants (everything except
//! [`LayoutDescriptor::Unknown`]) correspond to tags this implementation
//! understands. A decoder operating in **strict mode** must reject any tag not
//! covered by a named variant; a decoder operating in **permissive mode** may
//! wrap unrecognised tags in [`LayoutDescriptor::Unknown`].
//!
//! [`LayoutDescriptor::tag`] and [`LayoutDescriptor::buffer_count`] work on all
//! variants including `Unknown`.
//!
//! See `docs/spec/memory-layout.md` for the normative definition.

pub mod addressing;
pub mod block_paged;
pub mod buffers;
pub mod col_major;
pub mod composite;
pub mod coo;
pub mod csc;
pub mod csf;
pub mod csr;
pub mod hilbert;
pub mod morton;
pub mod private_extension;
pub mod row_major;
pub mod strided;
pub mod tiled;
pub mod unknown;

pub use addressing::{byte_address_from_element_offset, ElementAddress};
pub use block_paged::{BlockPagedLayout, BlockTableIndexType, KvRole};
pub use buffers::BufferMinimum;
pub use composite::{CombineOp, CompositeLayout, CompositionRule};
pub use coo::CooLayout;
pub use csc::CscLayout;
pub use csf::CsfLayout;
pub use csr::CsrLayout;
pub use hilbert::HilbertLayout;
pub use morton::MortonLayout;
pub use private_extension::{
    PrivateExtensionLayout, PRIVATE_LAYOUT_TAG_MAX, PRIVATE_LAYOUT_TAG_MIN,
};
pub use strided::StridedLayout;
pub use tiled::{InnerStrides, OuterStrides, TiledLayout, MAX_TILED_DEPTH};
pub use unknown::UnknownLayout;

use std::num::NonZeroU8;

use crate::{Error, Result, Shape};

// ── Tag constants (public, for use in Layer 4 encoding) ──────────────────────

/// Layout tag for row-major (C-order) layout.
pub const TAG_ROW_MAJOR: u8 = 0x01;
/// Layout tag for column-major (Fortran-order) layout.
pub const TAG_COL_MAJOR: u8 = 0x02;
/// Layout tag for strided layout.
pub const TAG_STRIDED: u8 = 0x03;
/// Layout tag for tiled / blocked layout.
pub const TAG_TILED: u8 = 0x04;
/// Layout tag for Morton (Z-order) layout.
pub const TAG_MORTON: u8 = 0x05;
/// Layout tag for COO (Coordinate) sparse layout.
pub const TAG_COO: u8 = 0x06;
/// Layout tag for CSR (Compressed Sparse Row) layout.
pub const TAG_CSR: u8 = 0x07;
/// Layout tag for CSC (Compressed Sparse Column) layout.
pub const TAG_CSC: u8 = 0x08;
/// Layout tag for CSF (Compressed Sparse Fiber) layout.
pub const TAG_CSF: u8 = 0x09;
/// Layout tag for block-paged indirect layout.
pub const TAG_BLOCK_PAGED: u8 = 0x0A;
/// Layout tag for the composite / virtual head (ADR-027). See `docs/spec/layouts/composite.md`.
pub const TAG_COMPOSITE: u8 = 0x0B;
/// Layout tag for Hilbert curve layout.
pub const TAG_HILBERT: u8 = 0x40;

// ── Layout tag classification helpers ────────────────────────────────────────

/// Returns `true` if `tag` is permanently invalid (`0x00` or `0xFF`).
///
/// # Examples
///
/// ```
/// use hurray_core::layout::is_invalid_tag;
///
/// assert!(is_invalid_tag(0x00));
/// assert!(is_invalid_tag(0xFF));
/// assert!(!is_invalid_tag(0x01));
/// ```
#[inline]
pub fn is_invalid_tag(tag: u8) -> bool {
    tag == 0x00 || tag == 0xFF
}

/// Returns `true` if `tag` falls in a range reserved for future specification
/// versions (`0x0C`–`0x3F`, `0x41`–`0x7F`, `0x80`–`0xEF`).
///
/// Tag `0x0B` (composite / virtual head, ADR-027) is now a named Tier-1 tag and is
/// therefore no longer reserved — it moved out of this range when Composite was
/// implemented.
///
/// # Examples
///
/// ```
/// use hurray_core::layout::is_reserved_tag;
///
/// assert!(!is_reserved_tag(0x0A)); // block-paged — named tag
/// assert!(!is_reserved_tag(0x0B)); // composite / virtual head — named tag
/// assert!(is_reserved_tag(0x0C));
/// assert!(is_reserved_tag(0x3F));
/// assert!(is_reserved_tag(0x41));
/// assert!(is_reserved_tag(0xEF));
/// assert!(!is_reserved_tag(0x01));
/// assert!(!is_reserved_tag(0x40));
/// ```
#[inline]
pub fn is_reserved_tag(tag: u8) -> bool {
    matches!(tag, 0x0C..=0x3F | 0x41..=0x7F | 0x80..=0xEF)
}

/// Returns `true` if `tag` is in the private-extension range (`0xF0`–`0xFE`).
///
/// # Examples
///
/// ```
/// use hurray_core::layout::is_private_tag;
///
/// assert!(is_private_tag(0xF0));
/// assert!(is_private_tag(0xFE));
/// assert!(!is_private_tag(0xFF));
/// assert!(!is_private_tag(0x01));
/// ```
#[inline]
pub fn is_private_tag(tag: u8) -> bool {
    matches!(tag, PRIVATE_LAYOUT_TAG_MIN..=PRIVATE_LAYOUT_TAG_MAX)
}

/// Returns `true` if `tag` has a named [`LayoutDescriptor`] variant in this crate.
///
/// The complement of "unknown": a named tag carries structure this implementation
/// knows how to check, so it MUST NOT be wrapped in
/// [`UnknownLayout`], which has neither a buffer count nor shape
/// constraints.
///
/// # Examples
///
/// ```
/// use hurray_core::layout::is_named_tag;
///
/// assert!(is_named_tag(0x01));  // row-major
/// assert!(is_named_tag(0x0B));  // composite / virtual head
/// assert!(is_named_tag(0x40));  // Hilbert
/// assert!(!is_named_tag(0x0C)); // reserved for a future version
/// assert!(!is_named_tag(0xF0)); // private extension
/// ```
#[inline]
pub fn is_named_tag(tag: u8) -> bool {
    matches!(
        tag,
        TAG_ROW_MAJOR
            | TAG_COL_MAJOR
            | TAG_STRIDED
            | TAG_TILED
            | TAG_MORTON
            | TAG_COO
            | TAG_CSR
            | TAG_CSC
            | TAG_CSF
            | TAG_BLOCK_PAGED
            | TAG_COMPOSITE
            | TAG_HILBERT
    )
}

/// Validates a layout tag in **strict mode**, returning the appropriate error
/// for tags that are invalid, reserved, or private.
///
/// Named (known) tags return `Ok(())`. Unknown tags in allocated-but-unassigned
/// ranges return [`Error::UnknownLayoutTag`].
///
/// # Errors
///
/// | Tag range | Error |
/// |-----------|-------|
/// | `0x00`, `0xFF` | [`Error::InvalidLayoutTag`] |
/// | `0x0C`–`0x3F`, `0x41`–`0x7F`, `0x80`–`0xEF` | [`Error::ReservedLayoutTag`] |
/// | `0xF0`–`0xFE` | [`Error::PrivateLayoutTag`] |
/// | Any other unrecognised value | [`Error::UnknownLayoutTag`] |
///
/// # Examples
///
/// ```
/// use hurray_core::{Error, layout::validate_layout_tag_strict};
///
/// assert!(validate_layout_tag_strict(0x01).is_ok());
/// assert!(validate_layout_tag_strict(0x09).is_ok()); // CSF
/// assert!(validate_layout_tag_strict(0x0B).is_ok()); // composite / virtual head
/// assert!(matches!(validate_layout_tag_strict(0x00), Err(Error::InvalidLayoutTag(0x00))));
/// assert!(matches!(validate_layout_tag_strict(0xFF), Err(Error::InvalidLayoutTag(0xFF))));
/// assert!(matches!(validate_layout_tag_strict(0x0C), Err(Error::ReservedLayoutTag(0x0C))));
/// assert!(matches!(validate_layout_tag_strict(0xF0), Err(Error::PrivateLayoutTag(0xF0))));
/// ```
pub fn validate_layout_tag_strict(tag: u8) -> Result<()> {
    match tag {
        0x00 | 0xFF => Err(Error::InvalidLayoutTag(tag)),
        t if is_reserved_tag(t) => Err(Error::ReservedLayoutTag(tag)),
        t if is_private_tag(t) => Err(Error::PrivateLayoutTag(tag)),
        // One list of named tags, in is_named_tag, so strict validation and the
        // unknown-layout constructor cannot come to disagree about what is named.
        t if is_named_tag(t) => Ok(()),
        _ => Err(Error::UnknownLayoutTag(tag)),
    }
}

// ── LayoutDescriptor ─────────────────────────────────────────────────────────

/// The memory layout of a tensor's data buffer.
///
/// Every variant corresponds to a layout tag value defined in the Hurray spec
/// (`docs/spec/memory-layout.md`). The discriminant IS the tag byte; call
/// [`LayoutDescriptor::tag`] to retrieve it.
///
/// The enum is `#[non_exhaustive]` so that future spec versions can add new
/// named layouts without breaking existing `match` arms in downstream crates.
///
/// ## Construction
///
/// - `RowMajor`, `ColMajor`, and `Morton` are unit variants — construct them
///   directly (`LayoutDescriptor::RowMajor`). No separate constructor is needed
///   because they carry no configurable fields.
/// - All other variants wrap a payload struct. Construct the struct via its own
///   `new()` method (which validates invariants), then wrap it.
/// - `Unknown` is the permissive-mode fallback and is not produced by any
///   named-variant path.
///
/// ## Examples
///
/// ```
/// use hurray_core::layout::{LayoutDescriptor, StridedLayout, CooLayout};
///
/// // Unit variant — no constructor needed.
/// let rm = LayoutDescriptor::RowMajor;
/// assert_eq!(rm.tag(), 0x01);
///
/// // Strided layout with explicit strides.
/// let strided = LayoutDescriptor::Strided(StridedLayout::new(vec![4, 1]));
/// assert_eq!(strided.tag(), 0x03);
///
/// // Sparse COO layout.
/// let coo = LayoutDescriptor::Coo(CooLayout::new(42, true));
/// assert_eq!(coo.tag(), 0x06);
/// assert_eq!(coo.buffer_count().map(|n| n.get()), Some(2));
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LayoutDescriptor {
    /// Row-major (C-order) layout. Tag `0x01`.
    RowMajor,

    /// Column-major (Fortran-order) layout. Tag `0x02`.
    ColMajor,

    /// Strided layout with explicit per-dimension strides. Tag `0x03`.
    Strided(StridedLayout),

    /// Tiled / blocked layout. Tag `0x04`.
    ///
    /// Boxed because [`TiledLayout`] is recursive (inner tiles) and would
    /// otherwise make the enum size unbounded.
    Tiled(Box<TiledLayout>),

    /// Morton (Z-order curve) layout. Tag `0x05`.
    Morton(MortonLayout),

    /// COO (Coordinate) sparse layout. Tag `0x06`. Buffer count = 2.
    Coo(CooLayout),

    /// CSR (Compressed Sparse Row) layout. Tag `0x07`. Buffer count = 3.
    Csr(CsrLayout),

    /// CSC (Compressed Sparse Column) layout. Tag `0x08`. Buffer count = 3.
    Csc(CscLayout),

    /// CSF (Compressed Sparse Fiber) layout. Tag `0x09`. Buffer count = `2·rank+1`.
    ///
    /// The rank-N generalisation of CSR/CSC, storing a sparse tensor as a tree of
    /// `rank` levels. Only valid for rank ≥ 3. Buffer count is rank-dependent because
    /// each level contributes one `pos` and one `crd` buffer plus a single `values` buffer.
    ///
    /// See `docs/spec/layouts/csf.md`.
    Csf(CsfLayout),

    /// Block-paged indirect layout. Tag `0x0A`. Buffer count = 3 (+ optional quant buffers).
    ///
    /// Stores a KV-cache tensor whose paged axis is divided into fixed-size pages
    /// drawn from a shared page pool, with a block table mapping logical page
    /// positions to physical page IDs. Designed for PagedAttention KV caches.
    ///
    /// See `docs/spec/layouts/block-paged.md`.
    BlockPaged(BlockPagedLayout),

    /// Composite / Virtual head. Tag `0x0B`. Owns no data (`buffer_count = 0`).
    ///
    /// The head presents a single logical `shape`/`type_tag` view over an ordered
    /// set of **member** tensor descriptors bound by forward stream adjacency (see
    /// [`crate::composite::CompositeTensor`]). This is a new addressing category,
    /// **Virtual**, alongside Dense, Sparse, and Indirect.
    ///
    /// See `docs/spec/layouts/composite.md`.
    Composite(CompositeLayout),

    /// Hilbert curve layout. Tag `0x40`.
    Hilbert(HilbertLayout),

    /// Implementation-private extension layout. Tags `0xF0`–`0xFE`.
    PrivateExtension(PrivateExtensionLayout),

    /// Unrecognized layout accepted in permissive mode.
    ///
    /// A strict-mode reader MUST NOT produce this variant. A permissive-mode
    /// reader MAY produce it for tags not covered by any named variant above,
    /// but MUST NOT dereference or interpret the associated tensor data buffer.
    Unknown(UnknownLayout),
}

impl LayoutDescriptor {
    /// Returns the wire tag byte for this layout descriptor.
    ///
    /// The tag is the discriminant used in the binary encoding. It is always a
    /// single `uint8` value.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::layout::{CooLayout, CsfLayout, LayoutDescriptor, UnknownLayout};
    ///
    /// assert_eq!(LayoutDescriptor::RowMajor.tag(), 0x01);
    /// assert_eq!(LayoutDescriptor::ColMajor.tag(), 0x02);
    /// assert_eq!(LayoutDescriptor::Coo(CooLayout::new(0, false)).tag(), 0x06);
    /// assert_eq!(LayoutDescriptor::Csf(CsfLayout::new(0, vec![0, 1, 2])).tag(), 0x09);
    ///
    /// // Unknown passthrough (with a reserved tag outside the named set).
    /// let u = LayoutDescriptor::Unknown(UnknownLayout::new(0x0C, vec![]).unwrap());
    /// assert_eq!(u.tag(), 0x0C);
    /// ```
    #[inline]
    pub fn tag(&self) -> u8 {
        match self {
            Self::RowMajor => TAG_ROW_MAJOR,
            Self::ColMajor => TAG_COL_MAJOR,
            Self::Strided(_) => TAG_STRIDED,
            Self::Tiled(_) => TAG_TILED,
            Self::Morton(_) => TAG_MORTON,
            Self::Coo(_) => TAG_COO,
            Self::Csr(_) => TAG_CSR,
            Self::Csc(_) => TAG_CSC,
            Self::Csf(_) => TAG_CSF,
            Self::BlockPaged(_) => TAG_BLOCK_PAGED,
            Self::Composite(_) => TAG_COMPOSITE,
            Self::Hilbert(_) => TAG_HILBERT,
            Self::PrivateExtension(p) => p.tag,
            Self::Unknown(u) => u.tag,
        }
    }

    /// Returns the number of data buffers this layout requires, or `None` if the
    /// count is either not statically known ([`LayoutDescriptor::Unknown`],
    /// [`LayoutDescriptor::PrivateExtension`]) or is a virtual "known zero"
    /// ([`LayoutDescriptor::Composite`] — use [`LayoutDescriptor::is_virtual`] to
    /// tell the two apart).
    ///
    /// Dense layouts always require 1 buffer. Sparse layouts require a fixed
    /// number of component buffers as defined per format:
    ///
    /// | Layout | Buffer count |
    /// |--------|-------------|
    /// | RowMajor, ColMajor, Strided, Tiled, Morton, Hilbert | 1 |
    /// | COO | 2 |
    /// | CSR, CSC, BlockPaged | 3 |
    /// | CSF | `2·rank+1` (rank-dependent; embedded in `mode_order.len()`) |
    /// | Composite | `0`, not `NonZeroU8`-representable — reported as `None` |
    /// | PrivateExtension, Unknown | `None` (genuinely unknown) |
    ///
    /// > **Note:** This is the layout's **minimum** buffer count, not the total size
    /// > of the tensor descriptor's buffer table. Quantization-parameter buffers are
    /// > counted separately and appended after the layout's own buffers (so a quantized
    /// > block-paged tensor has `3 + n` buffers, matching the spec's `buffer_count >= 3`).
    ///
    /// # Examples
    ///
    /// ```
    /// use std::num::NonZeroU8;
    /// use hurray_core::layout::{CooLayout, CsrLayout, CsfLayout, LayoutDescriptor, UnknownLayout};
    ///
    /// assert_eq!(LayoutDescriptor::RowMajor.buffer_count(), NonZeroU8::new(1));
    /// assert_eq!(
    ///     LayoutDescriptor::Coo(CooLayout::new(0, false)).buffer_count(),
    ///     NonZeroU8::new(2),
    /// );
    /// assert_eq!(
    ///     LayoutDescriptor::Csr(CsrLayout::new(0)).buffer_count(),
    ///     NonZeroU8::new(3),
    /// );
    /// // CSF rank-3: 2*3+1 = 7 buffers.
    /// assert_eq!(
    ///     LayoutDescriptor::Csf(CsfLayout::new(0, vec![0, 1, 2])).buffer_count(),
    ///     NonZeroU8::new(7),
    /// );
    /// let u = LayoutDescriptor::Unknown(UnknownLayout::new(0x0C, vec![]).unwrap());
    /// assert_eq!(u.buffer_count(), None);
    /// ```
    #[inline]
    pub fn buffer_count(&self) -> Option<NonZeroU8> {
        match self {
            // Dense layouts: exactly one data buffer.
            Self::RowMajor
            | Self::ColMajor
            | Self::Strided(_)
            | Self::Tiled(_)
            | Self::Morton(_)
            | Self::Hilbert(_) => NonZeroU8::new(1),

            // COO: values + indices.
            Self::Coo(_) => NonZeroU8::new(2),

            // CSR / CSC / BlockPaged: values + index array + pointer array.
            Self::Csr(_) | Self::Csc(_) | Self::BlockPaged(_) => NonZeroU8::new(3),

            // CSF: 2·rank+1 buffers (values + rank pos arrays + rank crd arrays).
            // rank ≤ 64 (data-model.md), so 2·64+1 = 129 fits in u8 (max 255).
            // Saturate at u8::MAX if mode_order is somehow empty (would be caught
            // by validate_against_shape before any buffer-table use).
            Self::Csf(c) => {
                // 2·rank+1 with rank = mode_order.len(); rank ≥ 3 after validation.
                // Saturate rather than truncate so a malformed (pre-validation) rank
                // can never silently wrap to a small count.
                let count = (2 * c.mode_order.len() + 1).min(u8::MAX as usize) as u8;
                NonZeroU8::new(count)
            }

            // Composite: a virtual head owns exactly zero buffers, but "known zero" isn't
            // representable via NonZeroU8 — callers MUST use `is_virtual()` to distinguish
            // this case from PrivateExtension/Unknown's genuinely-unknown count.
            Self::Composite(_) => None,

            // Private and unknown: buffer requirements are not known statically.
            Self::PrivateExtension(_) | Self::Unknown(_) => None,
        }
    }

    /// The number of stored entries this layout declares, or `None` for a layout that
    /// declares no such count — which is every layout but the four sparse ones: the dense
    /// and curve layouts, block-paged, composite, private and unknown alike.
    ///
    /// This is the layout descriptor's `nnz` — the **stored** count, which `memory-layout.md`
    /// § Stored Entries and `nnz` makes authoritative for sizing and addressing, and which a
    /// stored zero still counts towards. It is not the statistics section's `nnz`.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::layout::{CooLayout, LayoutDescriptor};
    ///
    /// let coo = LayoutDescriptor::Coo(CooLayout::new(4, false));
    /// assert_eq!(coo.declared_stored_entries(), Some(4));
    /// assert_eq!(LayoutDescriptor::RowMajor.declared_stored_entries(), None);
    /// ```
    #[inline]
    pub fn declared_stored_entries(&self) -> Option<u64> {
        match self {
            Self::Coo(l) => Some(l.nnz),
            Self::Csr(l) => Some(l.nnz),
            Self::Csc(l) => Some(l.nnz),
            Self::Csf(l) => Some(l.nnz),
            _ => None,
        }
    }

    /// Returns `true` if this layout is **virtual** (owns no data buffer).
    ///
    /// Only [`LayoutDescriptor::Composite`] is virtual. This lets callers
    /// distinguish "buffer count is `None` because the layout is virtual (a
    /// known zero, per spec)" from "buffer count is `None` because it is not
    /// statically known" ([`LayoutDescriptor::Unknown`],
    /// [`LayoutDescriptor::PrivateExtension`]) — both report `None` from
    /// [`LayoutDescriptor::buffer_count`], but only the former is genuinely zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::layout::{CompositeLayout, CompositionRule, LayoutDescriptor};
    ///
    /// let composite = LayoutDescriptor::Composite(
    ///     CompositeLayout::new(CompositionRule::Group, 0).unwrap(),
    /// );
    /// assert!(composite.is_virtual());
    /// assert!(!LayoutDescriptor::RowMajor.is_virtual());
    /// ```
    #[inline]
    pub fn is_virtual(&self) -> bool {
        matches!(self, Self::Composite(_))
    }

    /// Whether this layout requires `byte_offset` to be `0`.
    ///
    /// Three families do, for one reason: none of them puts its first logical element at a
    /// fixed offset into buffer 0, so the field has nothing to address.
    /// `memory-layout.md § byte_offset` names all three —
    ///
    /// > For **sparse layouts** (COO, CSR, CSC, CSF, and future sparse tags) and
    /// > **indirect layouts** (block-paged, and future indirect tags), the concept of a
    /// > "first element at a fixed offset" does not apply […] For these tensors,
    /// > `byte_offset` MUST be set to `0x0000000000000000`.
    ///
    /// — and says the same of the virtual layout, which has no data buffer at all.
    ///
    /// Asked as its own question rather than inferred from another: keying it on
    /// [`LayoutDescriptor::declared_stored_entries`] covered the sparse four and silently
    /// left block-paged out, a stored-entry count and an offset semantics being different
    /// properties of a layout (finding H352-04).
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::layout::{CooLayout, LayoutDescriptor};
    ///
    /// assert!(LayoutDescriptor::Coo(CooLayout::new(0, true)).requires_zero_byte_offset());
    /// assert!(!LayoutDescriptor::RowMajor.requires_zero_byte_offset());
    /// ```
    pub fn requires_zero_byte_offset(&self) -> bool {
        matches!(
            self,
            Self::Coo(_)
                | Self::Csr(_)
                | Self::Csc(_)
                | Self::Csf(_)
                | Self::BlockPaged(_)
                | Self::Composite(_)
        )
    }

    /// Validates layout-specific constraints against the provided tensor shape.
    ///
    /// This method is called by Layer 4 (tensor descriptor) to check that the
    /// layout descriptor is consistent with the tensor's rank and dimension
    /// sizes. Constructors do not call this method because shape is not
    /// available at layout-descriptor construction time.
    ///
    /// ## Checked constraints
    ///
    /// | Layout | Constraint |
    /// |--------|-----------|
    /// | `Strided` | `strides.len() == shape.rank()` |
    /// | `Tiled` | `tile_shape.len() == shape.rank()`; each `tile_shape[k] > 0` |
    /// | `Morton` | `morton_bits.len() == shape.rank()`; `shape[k] <= 2^morton_bits[k]` for all static dims |
    /// | `Hilbert` | `hilbert_rank == shape.rank()`; `hilbert_rank >= 2`; each static dim == `2^hilbert_order` |
    /// | `Coo` | `shape.rank() >= 1` (no scalar sparse tensors) |
    /// | `Csr` | `shape.rank() == 2` |
    /// | `Csc` | `shape.rank() == 2` |
    /// | `Csf` | `shape.rank() >= 3`; `mode_order.len() == shape.rank()`; `mode_order` is a permutation of `0..rank` |
    /// | `Unknown` | always `Ok(())` |
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidLayout`] if any constraint is violated.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::{Shape, layout::{LayoutDescriptor, StridedLayout}};
    ///
    /// let shape = Shape::new(vec![3, 4]).unwrap();
    ///
    /// // Correct rank.
    /// let ok = LayoutDescriptor::Strided(StridedLayout::new(vec![4, 1]));
    /// assert!(ok.validate_against_shape(&shape).is_ok());
    ///
    /// // Wrong rank.
    /// let bad = LayoutDescriptor::Strided(StridedLayout::new(vec![1]));
    /// assert!(bad.validate_against_shape(&shape).is_err());
    /// ```
    pub fn validate_against_shape(&self, shape: &Shape) -> Result<()> {
        // Spec (ADR-007 decision 6; `coo.md` and siblings § Buffer Table): a stored entry
        // occupies a logical coordinate, and no coordinate may be stored twice, so a
        // sparse layout cannot declare more stored entries than the shape has coordinates
        // — and none at all when the shape has none.
        //
        // Checked here rather than left to a buffer-size rule, because the size rules
        // cannot catch it: an empty tensor's data buffer is sized to exactly zero bytes,
        // so `nnz = 1` over an empty shape would be satisfied by an empty values buffer
        // and hand a consumer a one-element view of nothing.
        if let Some(nnz) = self.declared_stored_entries() {
            if nnz > 0 {
                // A zero dimension settles it on its own: no coordinate exists to store
                // anything at, and an unresolved dimension elsewhere cannot add one. Asked
                // separately because `element_count` reports `None` for any shape carrying
                // a dynamic dimension, which would skip the bound below.
                if shape.is_empty_tensor() {
                    return Err(Error::InvalidLayout(format!(
                        "layout declares {nnz} stored entries, but this shape has a zero dimension \
                         and so offers no coordinates at all"
                    )));
                }
                if let Some(coordinates) = shape.element_count() {
                    if nnz > coordinates {
                        return Err(Error::InvalidLayout(format!(
                            "layout declares {nnz} stored entries, but this shape has only {coordinates} \
                             coordinate(s) to store them at"
                        )));
                    }
                }
            }
        }

        match self {
            Self::RowMajor | Self::ColMajor => {
                // No layout-specific constraints beyond what the tensor descriptor checks.
                Ok(())
            }

            Self::Strided(s) => {
                if s.strides.len() != shape.rank() {
                    return Err(Error::InvalidLayout(format!(
                        "strided layout: strides.len() ({}) != shape.rank() ({})",
                        s.strides.len(),
                        shape.rank()
                    )));
                }
                // Spec: MUST NOT be used for rank-0 (scalar) tensors.
                if shape.rank() == 0 {
                    return Err(Error::InvalidLayout(
                        "strided layout cannot be used for rank-0 (scalar) tensors".to_string(),
                    ));
                }
                Ok(())
            }

            Self::Tiled(t) => {
                if t.tile_shape.len() != shape.rank() {
                    return Err(Error::InvalidLayout(format!(
                        "tiled layout: tile_shape.len() ({}) != shape.rank() ({})",
                        t.tile_shape.len(),
                        shape.rank()
                    )));
                }
                // Spec: MUST NOT be used for rank-0 tensors.
                if shape.rank() == 0 {
                    return Err(Error::InvalidLayout(
                        "tiled layout cannot be used for rank-0 (scalar) tensors".to_string(),
                    ));
                }
                // tile_shape values > 0 already enforced by TiledLayout::new.
                Ok(())
            }

            Self::Morton(m) => {
                if m.morton_bits.len() != shape.rank() {
                    return Err(Error::InvalidLayout(format!(
                        "Morton layout: morton_bits.len() ({}) != shape.rank() ({})",
                        m.morton_bits.len(),
                        shape.rank()
                    )));
                }
                // Validate shape[k] <= 2^morton_bits[k] for all static (non-DYNAMIC) dims.
                for (k, (&bits, &dim)) in m.morton_bits.iter().zip(shape.dims().iter()).enumerate()
                {
                    if dim == crate::shape::DYNAMIC {
                        continue;
                    }
                    // 2^bits saturates at u64::MAX if bits >= 64.
                    let max_dim = if bits >= 64 { u64::MAX } else { 1u64 << bits };
                    if dim > max_dim {
                        return Err(Error::InvalidLayout(format!(
                            "Morton layout: shape[{k}] ({dim}) > 2^morton_bits[{k}] ({max_dim})"
                        )));
                    }
                }
                Ok(())
            }

            Self::Coo(_) => {
                if shape.rank() == 0 {
                    return Err(Error::InvalidLayout(
                        "COO layout cannot be used for rank-0 (scalar) tensors".to_string(),
                    ));
                }
                Ok(())
            }

            Self::Csr(_) => {
                if shape.rank() != 2 {
                    return Err(Error::InvalidLayout(format!(
                        "CSR layout requires rank 2, got rank {}",
                        shape.rank()
                    )));
                }
                Ok(())
            }

            Self::Csc(_) => {
                if shape.rank() != 2 {
                    return Err(Error::InvalidLayout(format!(
                        "CSC layout requires rank 2, got rank {}",
                        shape.rank()
                    )));
                }
                Ok(())
            }

            Self::Csf(c) => {
                let rank = shape.rank();
                // Spec csf.md §Validity Constraints: rank MUST be >= 3.
                if rank < 3 {
                    return Err(Error::InvalidLayout(format!(
                        "CSF layout requires rank >= 3, got rank {rank}"
                    )));
                }
                // mode_order length must equal rank.
                if c.mode_order.len() != rank {
                    return Err(Error::InvalidLayout(format!(
                        "CSF layout: mode_order.len() ({}) != shape.rank() ({rank})",
                        c.mode_order.len()
                    )));
                }
                // mode_order must be a permutation of 0..rank.
                // Use a presence-bitmap approach: O(rank), no allocation for rank ≤ 64.
                let mut seen = 0u64;
                for (level, &dim) in c.mode_order.iter().enumerate() {
                    if dim as usize >= rank {
                        return Err(Error::InvalidLayout(format!(
                            "CSF layout: mode_order[{level}]={dim} out of range [0, {rank})"
                        )));
                    }
                    let bit = 1u64 << dim;
                    if seen & bit != 0 {
                        return Err(Error::InvalidLayout(format!(
                            "CSF layout: mode_order contains duplicate value {dim}"
                        )));
                    }
                    seen |= bit;
                }
                Ok(())
            }

            Self::BlockPaged(bp) => {
                // Spec: block-paged is defined only for rank-3 tensors.
                if shape.rank() != 3 {
                    return Err(Error::InvalidLayout(format!(
                        "block-paged layout requires rank 3, got rank {}",
                        shape.rank()
                    )));
                }
                // Spec: paged_axis MUST be 0 in this version.
                if bp.paged_axis != 0 {
                    return Err(Error::InvalidLayout(format!(
                        "block-paged layout: paged_axis must be 0, got {}",
                        bp.paged_axis
                    )));
                }
                // Spec: page_size MUST be >= 1.
                if bp.page_size < 1 {
                    return Err(Error::InvalidLayout(
                        "block-paged layout: page_size must be >= 1".to_string(),
                    ));
                }
                // kv_role and block_table_index_type are strongly typed enums:
                // all wire-representable values are valid here. No additional
                // check needed — invalid wire bytes are rejected at decode time.
                Ok(())
            }

            Self::Composite(c) => {
                // Spec (composite.md § Head Descriptor): partition and overlay
                // heads present a coverage/box-addressed index space, so a DYNAMIC
                // dimension (unresolved size) would make coverage math ill-defined.
                // Group has no spatial semantics, so it is unaffected. This check has
                // the composition rule in hand here (unlike a bare shape check), so it
                // belongs at this layer rather than being deferred to the cross-member
                // validator in `crate::composite`, which only sees whole descriptors.
                let needs_static_shape = !matches!(c.rule, CompositionRule::Group);
                if needs_static_shape && shape.has_dynamic() {
                    return Err(Error::InvalidLayout(
                        "composite head: partition/overlay composition requires a fully \
                         static shape (no DYNAMIC dimension)"
                            .to_string(),
                    ));
                }
                Ok(())
            }

            Self::Hilbert(h) => {
                if h.hilbert_rank as usize != shape.rank() {
                    return Err(Error::InvalidLayout(format!(
                        "Hilbert layout: hilbert_rank ({}) != shape.rank() ({})",
                        h.hilbert_rank,
                        shape.rank()
                    )));
                }
                // hilbert_rank >= 2 already enforced by HilbertLayout::new.
                // Each static dim must equal 2^hilbert_order.
                let expected_dim = 1u64.checked_shl(h.hilbert_order).ok_or_else(|| {
                    Error::InvalidLayout(format!(
                        "Hilbert layout: hilbert_order ({}) would require dimension > u64::MAX",
                        h.hilbert_order
                    ))
                })?;
                for (k, &dim) in shape.dims().iter().enumerate() {
                    if dim == crate::shape::DYNAMIC {
                        continue;
                    }
                    if dim != expected_dim {
                        return Err(Error::InvalidLayout(format!(
                            "Hilbert layout: shape[{k}] ({dim}) != 2^hilbert_order ({expected_dim})"
                        )));
                    }
                }
                Ok(())
            }

            // Private-extension: shape constraints are implementation-defined.
            Self::PrivateExtension(_) => Ok(()),

            // Unknown: permissive mode — accept without validation.
            Self::Unknown(_) => Ok(()),
        }
    }

    /// Returns the linear element offset for a multi-dimensional logical index.
    ///
    /// Dispatches to the layout-specific [`addressing::ElementAddress`] implementation.
    /// For multi-buffer (sparse) layouts, returns [`Error::LayoutRequiresMultiBuffer`] —
    /// use the layout-specific addressing method instead.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::layout::LayoutDescriptor;
    /// use hurray_core::Shape;
    ///
    /// let shape = Shape::new(vec![3, 4]).unwrap();
    ///
    /// // Row-major: element [1, 2] → offset 1*4 + 2 = 6.
    /// assert_eq!(LayoutDescriptor::RowMajor.element_offset(&[1, 2], &shape).unwrap(), 6);
    ///
    /// // Column-major: element [1, 2] → offset 1*1 + 2*3 = 7.
    /// assert_eq!(LayoutDescriptor::ColMajor.element_offset(&[1, 2], &shape).unwrap(), 7);
    /// ```
    pub fn element_offset(&self, index: &[u64], shape: &Shape) -> crate::Result<u64> {
        use addressing::ElementAddress;
        match self {
            Self::RowMajor => addressing::row_major::element_offset(index, shape),
            Self::ColMajor => addressing::col_major::element_offset(index, shape),
            Self::Strided(s) => s.element_offset(index, shape),
            Self::Tiled(t) => t.element_offset(index, shape),
            Self::Morton(m) => m.element_offset(index, shape),
            Self::Hilbert(h) => h.element_offset(index, shape),
            Self::Coo(_) => Err(crate::Error::LayoutRequiresMultiBuffer {
                layout_tag: TAG_COO,
            }),
            Self::Csr(_) => Err(crate::Error::LayoutRequiresMultiBuffer {
                layout_tag: TAG_CSR,
            }),
            Self::Csc(_) => Err(crate::Error::LayoutRequiresMultiBuffer {
                layout_tag: TAG_CSC,
            }),
            // CSF is sparse multi-buffer; use addressing::csf::element_offset with index buffers.
            Self::Csf(_) => Err(crate::Error::LayoutRequiresMultiBuffer {
                layout_tag: TAG_CSF,
            }),
            // BlockPaged is indirect (multi-buffer); use addressing::block_paged directly.
            Self::BlockPaged(_) => Err(crate::Error::LayoutRequiresMultiBuffer {
                layout_tag: TAG_BLOCK_PAGED,
            }),
            // Composite is virtual (zero buffers, not "many buffers") — a distinct failure
            // mode from LayoutRequiresMultiBuffer, so it gets its own error rather than
            // overloading that variant's "use the layout-specific method instead" framing.
            // Addressing a composite means resolving to a member first; see
            // `crate::composite::CompositeTensor`.
            Self::Composite(_) => Err(crate::Error::LayoutIsVirtual {
                layout_tag: TAG_COMPOSITE,
            }),
            Self::PrivateExtension(p) => Err(crate::Error::PrivateLayoutTag(p.tag)),
            Self::Unknown(u) => Err(crate::Error::UnknownLayoutTag(u.tag)),
        }
    }
    /// Returns the per-dimension element strides of a layout whose addressing is an
    /// affine function of the logical index, or `None` for a layout that has no such
    /// form.
    ///
    /// Three layouts qualify: row-major and column-major, whose strides the
    /// specification derives from the shape, and strided, which declares them
    /// explicitly. Tiled, Morton, Hilbert, the sparse layouts, block-paged and
    /// composite address their storage by a rule that no stride vector expresses, and
    /// return `None`.
    ///
    /// Strides are in **logical elements** and signed, per
    /// `docs/spec/layouts/strided.md § Stride Semantics`: positive advances forward,
    /// negative reverses that dimension, zero broadcasts it.
    ///
    /// # Errors
    ///
    /// - [`Error::DynamicDimInIndexing`] — a dimension is [`crate::DYNAMIC`]. Every
    ///   caller of a stride vector needs it to size or address a buffer, which an
    ///   unresolved extent cannot do, so this is rejected for *all* three layouts
    ///   rather than only for the two that compute strides from the dims.
    /// - [`Error::IndexRankMismatch`] — a strided layout's `strides.len()` does not
    ///   equal the shape rank.
    /// - [`Error::AddressOverflow`] — the canonical stride product overflows `int64`.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::layout::{LayoutDescriptor, StridedLayout, MortonLayout};
    /// use hurray_core::Shape;
    ///
    /// let shape = Shape::new(vec![3, 4]).unwrap();
    ///
    /// // Row-major strides for a 3×4 tensor: [4, 1].
    /// assert_eq!(
    ///     LayoutDescriptor::RowMajor.dense_element_strides(&shape).unwrap(),
    ///     Some(vec![4, 1])
    /// );
    ///
    /// // Column-major strides for the same shape: [1, 3].
    /// assert_eq!(
    ///     LayoutDescriptor::ColMajor.dense_element_strides(&shape).unwrap(),
    ///     Some(vec![1, 3])
    /// );
    ///
    /// // A strided layout reports what it declares, reversal and broadcast included.
    /// let strided = LayoutDescriptor::Strided(StridedLayout::new(vec![-4, 0]));
    /// assert_eq!(strided.dense_element_strides(&shape).unwrap(), Some(vec![-4, 0]));
    ///
    /// // Morton addressing is not affine in the index: no stride vector exists.
    /// let morton = LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2]).unwrap());
    /// assert_eq!(morton.dense_element_strides(&shape).unwrap(), None);
    /// ```
    pub fn dense_element_strides(&self, shape: &Shape) -> crate::Result<Option<Vec<i64>>> {
        if let Some(dim) = shape.dims().iter().position(|&d| d == crate::DYNAMIC) {
            return Err(Error::DynamicDimInIndexing { dim: dim as u32 });
        }
        let dims = shape.dims();
        match self {
            // Row-major: stride[k] = product of dims after k (spec § Element Address).
            Self::RowMajor => {
                let mut strides = vec![0i64; dims.len()];
                let mut acc: i64 = 1;
                for k in (0..dims.len()).rev() {
                    strides[k] = acc;
                    acc = acc
                        .checked_mul(i64::try_from(dims[k]).map_err(|_| Error::AddressOverflow)?)
                        .ok_or(Error::AddressOverflow)?;
                }
                Ok(Some(strides))
            }
            // Column-major: stride[k] = product of dims before k.
            Self::ColMajor => {
                let mut strides = vec![0i64; dims.len()];
                let mut acc: i64 = 1;
                for k in 0..dims.len() {
                    strides[k] = acc;
                    acc = acc
                        .checked_mul(i64::try_from(dims[k]).map_err(|_| Error::AddressOverflow)?)
                        .ok_or(Error::AddressOverflow)?;
                }
                Ok(Some(strides))
            }
            Self::Strided(s) => {
                if s.strides.len() != dims.len() {
                    return Err(Error::IndexRankMismatch {
                        index_rank: s.strides.len(),
                        shape_rank: dims.len(),
                    });
                }
                Ok(Some(s.strides.clone()))
            }
            _ => Ok(None),
        }
    }

    /// Returns the lowest and highest element offset a layout addresses for a shape,
    /// or `None` for a layout with no affine stride form.
    ///
    /// Implements `docs/spec/layouts/strided.md § Buffer Size`:
    ///
    /// ```text
    /// max_offset = sum(max(0, strides[k] * (shape[k] - 1)))
    /// min_offset = sum(min(0, strides[k] * (shape[k] - 1)))
    /// ```
    ///
    /// The pair is inclusive, so a buffer covers the layout iff it holds
    /// `max_offset - min_offset + 1` elements, and `byte_offset` must be at least
    /// `-min_offset` elements into it — `min_offset` is non-zero exactly when some
    /// stride is negative, which is the case where the base address is not the lowest
    /// address the tensor reads.
    ///
    /// An **empty** tensor (any dimension zero) addresses nothing, and is reported as
    /// `Some((0, 0))`: the formula above has no meaning for it, and a caller sizing a
    /// buffer must use the element count, which is zero.
    ///
    /// # Errors
    ///
    /// The errors of [`LayoutDescriptor::dense_element_strides`], plus
    /// [`Error::AddressOverflow`] if the span itself overflows `int64`.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::layout::{LayoutDescriptor, StridedLayout};
    /// use hurray_core::Shape;
    ///
    /// let shape = Shape::new(vec![3, 4]).unwrap();
    ///
    /// // Row-major 3×4: offsets 0..=11, so the buffer needs 12 elements.
    /// assert_eq!(
    ///     LayoutDescriptor::RowMajor.element_offset_span(&shape).unwrap(),
    ///     Some((0, 11))
    /// );
    ///
    /// // The spec's own example: strides [-4, 1] reach -8 through 3, nine elements,
    /// // with element [0, 0] sitting eight elements into the buffer.
    /// let reversed = LayoutDescriptor::Strided(StridedLayout::new(vec![-4, 1]));
    /// assert_eq!(reversed.element_offset_span(&shape).unwrap(), Some((-8, 3)));
    ///
    /// // A broadcast dimension contributes nothing: four elements, read three times.
    /// let broadcast = LayoutDescriptor::Strided(StridedLayout::new(vec![0, 1]));
    /// assert_eq!(broadcast.element_offset_span(&shape).unwrap(), Some((0, 3)));
    /// ```
    pub fn element_offset_span(&self, shape: &Shape) -> crate::Result<Option<(i64, i64)>> {
        let dims = shape.dims();
        // Structure first, arithmetic second, and emptiness in between. A stride vector of
        // the wrong rank is malformed whether or not the tensor is empty, so the shortcut
        // below must not be reachable without this check; but the *products* of an empty
        // shape's dimensions are arithmetic the answer does not need, and for a row-major
        // [0, 2^32, 2^32] they overflow — which made the answer depend on where the zero
        // dimension happened to sit.
        if let Self::Strided(s) = self {
            if s.strides.len() != dims.len() {
                return Err(Error::IndexRankMismatch {
                    index_rank: s.strides.len(),
                    shape_rank: dims.len(),
                });
            }
        } else if !matches!(self, Self::RowMajor | Self::ColMajor) {
            // Not an affine layout: no stride form to span, empty or not.
            return Ok(None);
        }
        if let Some(dim) = dims.iter().position(|&d| d == crate::DYNAMIC) {
            return Err(Error::DynamicDimInIndexing { dim: dim as u32 });
        }
        if dims.contains(&0) {
            return Ok(Some((0, 0)));
        }
        let Some(strides) = self.dense_element_strides(shape)? else {
            return Ok(None);
        };
        let mut min_offset: i64 = 0;
        let mut max_offset: i64 = 0;
        for (&stride, &dim) in strides.iter().zip(dims.iter()) {
            let extent = i64::try_from(dim - 1).map_err(|_| Error::AddressOverflow)?;
            let term = stride.checked_mul(extent).ok_or(Error::AddressOverflow)?;
            if term < 0 {
                min_offset = min_offset.checked_add(term).ok_or(Error::AddressOverflow)?;
            } else {
                max_offset = max_offset.checked_add(term).ok_or(Error::AddressOverflow)?;
            }
        }
        Ok(Some((min_offset, max_offset)))
    }

    /// Returns the per-axis element-offset contributions of a layout whose addressing is
    /// **separable**, or `None` for a layout that has no such form.
    ///
    /// A layout is separable when each axis contributes to the element offset
    /// independently of the others:
    ///
    /// ```text
    /// element_offset(idx) = Σ tables[k][idx[k]]
    /// ```
    ///
    /// This is strictly weaker than having a stride vector, and that is the point. The
    /// affine layouts are separable with `tables[k][i] = i × stride[k]`; **tiled** and
    /// **Morton** are separable with contributions that are not linear in the index —
    /// tiled derives both the tile and the intra-tile index from `idx[k]` alone, and
    /// Morton gives each dimension a disjoint set of code bits. So one address formula
    /// covers all five, which is what lets a consumer walk any of them with the same loop.
    ///
    /// **Hilbert is the exception**: Skilling's transform XORs coordinates against each
    /// other, so no per-axis contribution exists and this returns `None`. Address a
    /// Hilbert layout through [`addressing::HilbertCoder`] instead. Sparse, indirect and
    /// composite layouts return `None` too, as they do from
    /// [`LayoutDescriptor::dense_element_strides`]: their addressing needs the tensor's
    /// index buffers or its members, not just the shape.
    ///
    /// # Allocation and complexity
    ///
    /// A table has one entry per *logical* index on its axis, so the tables hold
    /// `Σ shape[k]` `int64` entries in total — not the element count, and nothing
    /// proportional to a tile shape or to a Morton cube. For a strongly asymmetric tensor
    /// that can still exceed the payload: a `uint8` tensor of shape `[1, 1_000_000]` holds
    /// 1 MB and its tables hold 8 MB. An affine caller that only needs the strides should
    /// prefer [`LayoutDescriptor::dense_element_strides`], which allocates nothing per
    /// index.
    ///
    /// Every reservation is **fallible**: a dimension no machine can hold a table for is
    /// [`Error::AddressTableTooLarge`] rather than an abort, so a caller may plan against
    /// an untrusted descriptor. On a system that overcommits, a successful reservation is
    /// still not a promise that the memory is backed.
    ///
    /// An **empty** tensor (any dimension zero) returns one empty table per axis: it has no
    /// index to address, so there is nothing to tabulate — and a table sized from a
    /// non-empty axis of an empty tensor would be pure waste (shape `[0, 1_000_000_000]`
    /// would ask for 7.5 GiB to describe no elements at all).
    ///
    /// # Errors
    ///
    /// - [`Error::DynamicDimInIndexing`] — a dimension is [`crate::DYNAMIC`]: an
    ///   unresolved extent has no table.
    /// - [`Error::IndexRankMismatch`] — a layout field's length does not equal the rank.
    /// - [`Error::AddressOverflow`] — a contribution does not fit `int64`.
    /// - [`Error::IndexArithmeticOverflow`] — a Morton code does not fit `uint64`.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::layout::{LayoutDescriptor, MortonLayout, TiledLayout};
    /// use hurray_core::layout::addressing::ElementAddress;
    /// use hurray_core::Shape;
    ///
    /// // Row-major 3×4: the contributions are the strides, scaled.
    /// let shape = Shape::new(vec![3, 4]).unwrap();
    /// assert_eq!(
    ///     LayoutDescriptor::RowMajor.separable_axis_offsets(&shape).unwrap(),
    ///     Some(vec![vec![0, 4, 8], vec![0, 1, 2, 3]]),
    /// );
    ///
    /// // The tiled layout from `tiled.md § Example`: shape [6, 8] in 2×4 tiles. Element
    /// // [3, 5] sits at offset 29, and the tables sum to it: 24 + 5.
    /// let tiled = LayoutDescriptor::Tiled(Box::new(
    ///     TiledLayout::new(vec![2, 4], 0x01, 0x01, None, None, None).unwrap(),
    /// ));
    /// let shape = Shape::new(vec![6, 8]).unwrap();
    /// let tables = tiled.separable_axis_offsets(&shape).unwrap().unwrap();
    /// assert_eq!(tables[0][3] + tables[1][5], 29);
    /// assert_eq!(tiled.element_offset(&[3, 5], &shape).unwrap(), 29);
    ///
    /// // Morton: dimension 0 owns the even code bits, dimension 1 the odd ones.
    /// let morton = LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2]).unwrap());
    /// let shape = Shape::new(vec![4, 4]).unwrap();
    /// let tables = morton.separable_axis_offsets(&shape).unwrap().unwrap();
    /// assert_eq!(tables[0], vec![0, 1, 4, 5]);
    /// assert_eq!(tables[1], vec![0, 2, 8, 10]);
    /// assert_eq!(tables[0][2] + tables[1][3], 14); // the spec's own example
    /// ```
    pub fn separable_axis_offsets(&self, shape: &Shape) -> crate::Result<Option<Vec<Vec<i64>>>> {
        if let Some(dim) = shape.dims().iter().position(|&d| d == crate::DYNAMIC) {
            return Err(Error::DynamicDimInIndexing { dim: dim as u32 });
        }
        let dims = shape.dims();
        // An empty tensor addresses nothing, so every table is empty whatever the layout.
        // Checked before any table is built, because the axes of an empty tensor can still
        // be arbitrarily long.
        if dims.contains(&0) && self.separable_axis_offsets_exist() {
            return Ok(Some(vec![Vec::new(); dims.len()]));
        }
        match self {
            // The affine family: the tables are the stride vector, tabulated. Derived
            // from `dense_element_strides` rather than re-deriving the canonical strides,
            // so the two answers cannot drift apart.
            Self::RowMajor | Self::ColMajor | Self::Strided(_) => {
                let Some(strides) = self.dense_element_strides(shape)? else {
                    return Ok(None);
                };
                Ok(Some(addressing::tiled::strided_axis_offsets(
                    dims, &strides,
                )?))
            }
            Self::Tiled(t) => Ok(Some(addressing::tiled::axis_offsets(t, dims)?)),
            Self::Morton(m) => Ok(Some(addressing::morton::axis_offsets(m, dims)?)),
            _ => Ok(None),
        }
    }

    /// Whether this layout has a separable form at all, independent of the shape.
    ///
    /// Exists so the empty-tensor shortcut in
    /// [`LayoutDescriptor::separable_axis_offsets`] cannot turn a `None` layout into
    /// `Some(empty tables)` — a Hilbert layout has no tables for *any* shape, and saying
    /// otherwise for an empty one would be a different answer to the same question.
    fn separable_axis_offsets_exist(&self) -> bool {
        matches!(
            self,
            Self::RowMajor | Self::ColMajor | Self::Strided(_) | Self::Tiled(_) | Self::Morton(_)
        )
    }

    /// Returns the number of elements a buffer must hold for this layout and shape, or
    /// `None` when the specification does not determine it.
    ///
    /// This is the layout's own buffer-size rule, which for the padded layouts is **larger
    /// than the element count**: a tiled layout stores whole tiles including boundary
    /// padding (`tiled.md § Boundary Padding`), and a Morton layout stores the whole
    /// `2^Σ morton_bits` cube (`morton.md § Buffer Size`). A caller sizing a destination
    /// buffer needs this number and not the span of the offsets the tensor's own indices
    /// reach, which is smaller whenever a dimension does not fill its padding.
    ///
    /// `None` has two causes, and neither means the layout is invalid:
    ///
    /// - **the size depends on the data** — every sparse and indirect layout, where the
    ///   stored-entry count is in no descriptor field, and the composite head, which owns
    ///   no buffer at all;
    /// - **the specification states no size** — the three tiled variants whose tiles do
    ///   not sit one after another in `product(tile_shape)`-element slots (a strided outer
    ///   or inner layout, and a recursive tiling whose tile shape does not divide its
    ///   parent's), and a Morton layout whose `morton_bits` are not all equal, where
    ///   `morton.md`'s index formula and its buffer-size formula contradict each other.
    ///
    /// An **empty** tensor (any dimension zero) needs no storage and is reported as
    /// `Some(0)` for every layout, including the padded ones: it has no elements to
    /// address, so the padding has nothing to pad.
    ///
    /// # Errors
    ///
    /// - [`Error::DynamicDimInIndexing`] — a dimension is [`crate::DYNAMIC`].
    /// - [`Error::IndexRankMismatch`] — a layout field's length does not equal the rank.
    /// - [`Error::AddressOverflow`] — the total does not fit `uint64`.
    /// - [`Error::IndexArithmeticOverflow`] — a Morton or Hilbert index space exceeds
    ///   `uint64`.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::layout::{LayoutDescriptor, MortonLayout, StridedLayout, TiledLayout};
    /// use hurray_core::Shape;
    ///
    /// let shape = Shape::new(vec![6, 8]).unwrap();
    ///
    /// // Dense: the element count.
    /// assert_eq!(
    ///     LayoutDescriptor::RowMajor.buffer_element_count(&shape).unwrap(),
    ///     Some(48)
    /// );
    ///
    /// // Tiled in 4×5 tiles: the grid is 2×2 tiles of 20 elements — 80, not 48.
    /// let tiled = LayoutDescriptor::Tiled(Box::new(
    ///     TiledLayout::new(vec![4, 5], 0x01, 0x01, None, None, None).unwrap(),
    /// ));
    /// assert_eq!(tiled.buffer_element_count(&shape).unwrap(), Some(80));
    ///
    /// // Morton over a 3×3 tensor with 2 bits per dimension: the whole 4×4 cube.
    /// let morton = LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2]).unwrap());
    /// let small = Shape::new(vec![3, 3]).unwrap();
    /// assert_eq!(morton.buffer_element_count(&small).unwrap(), Some(16));
    ///
    /// // A strided layout's buffer spans its own reach: strides [-4, 1] over [3, 4]
    /// // reach -8 through 3, which is twelve elements.
    /// let reversed = LayoutDescriptor::Strided(StridedLayout::new(vec![-4, 1]));
    /// let shape = Shape::new(vec![3, 4]).unwrap();
    /// assert_eq!(reversed.buffer_element_count(&shape).unwrap(), Some(12));
    /// ```
    pub fn buffer_element_count(&self, shape: &Shape) -> crate::Result<Option<u64>> {
        if let Some(dim) = shape.dims().iter().position(|&d| d == crate::DYNAMIC) {
            return Err(Error::DynamicDimInIndexing { dim: dim as u32 });
        }
        let dims = shape.dims();
        match self {
            Self::RowMajor | Self::ColMajor | Self::Strided(_) => {
                // The span validates structure before it short-circuits on emptiness, so
                // a malformed stride rank is still an error here and an empty shape still
                // avoids the arithmetic it does not need: it spans (0, 0).
                let Some((min, max)) = self.element_offset_span(shape)? else {
                    return Ok(None);
                };
                if dims.contains(&0) {
                    return Ok(Some(0));
                }
                // Inclusive span, so the count is one more than the difference. A
                // broadcast axis contributes nothing to it, which is why a broadcast
                // tensor's buffer is smaller than its element count.
                let width = i128::from(max) - i128::from(min) + 1;
                Ok(Some(
                    u64::try_from(width).map_err(|_| Error::AddressOverflow)?,
                ))
            }
            Self::Tiled(t) => addressing::tiled::buffer_elements(t, dims),
            Self::Morton(m) => {
                if dims.contains(&0) {
                    return Ok(Some(0));
                }
                if m.morton_bits.len() != dims.len() {
                    return Err(Error::IndexRankMismatch {
                        index_rank: m.morton_bits.len(),
                        shape_rank: dims.len(),
                    });
                }
                addressing::morton::buffer_elements(m)
            }
            Self::Hilbert(h) => {
                let coder = addressing::HilbertCoder::new(h, shape)?;
                Ok(Some(coder.buffer_elements()?))
            }
            _ => Ok(None),
        }
    }
}

/// The answer [`strides_provably_distinct`] gives, as a verdict rather than a `bool`.
///
/// A `bool` invites exactly one misreading, and it is the one that matters: `false` does
/// **not** mean the strides alias. It means either that they do alias, or that the test
/// could not tell — and the two have different remedies. An aliasing layout is refusable
/// forever; an unrecognised one may be admitted by a stronger proof later. Naming them
/// apart is what stops a caller from reporting "this layout aliases" on an answer that
/// never made the claim.
///
/// # The enum is closed
///
/// These are **semantic verdicts about a stride vector and a shape**, not descriptions of
/// proof algorithms, and on those terms the trichotomy is complete. A later pass that
/// strengthens the proof refines the classification without adding a variant: stride
/// vectors migrate out of [`Distinctness::NotProven`] into whichever of the two proved
/// verdicts is true of them, and every existing `Distinct` and `Aliases` answer stands
/// unchanged. *Which* argument proved a case is deliberately not part of the answer — a
/// `DistinctByStructure` / `DistinctByEnumeration` pair would be proof strategy leaking
/// into the verdict, and a caller branching on it would be coupling to internals. If
/// diagnostics are ever wanted — a witness pair, the axis that failed — they arrive as a
/// separate return value beside the verdict, not as variants of it (ADR-045 § 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Distinctness {
    /// Proved: no two distinct indices of the shape address the same element.
    Distinct,
    /// Proved: two distinct indices of the shape address one element, so a witness pair
    /// exists. Writing a tensor through this layout loses a value, and a parallel writer
    /// can address one element from two work items.
    Aliases,
    /// Not proved either way. The strides may well be injective — the test did not
    /// recognise the interleaving — so this is a limitation of the proof rather than a
    /// property of the layout.
    NotProven,
}

/// Greatest common divisor, by the Euclidean algorithm. Private because it exists for the
/// two-axis exit below and `hurray-core` is not a numerics crate.
fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Whether a stride vector **provably** maps every index of `dims` to a distinct
/// element offset.
///
/// A layout whose strides alias — two logical indices sharing one stored element — is
/// legal in this format, and sometimes the whole point: a zero stride *is* a broadcast.
/// `docs/spec/layouts/strided.md § Aliasing` defines aliasing, requires a consumer to
/// accept such a descriptor, and deliberately specifies no test for it — the conservative
/// one below is this implementation's, and it decides nothing it cannot prove. Aliasing is
/// nonetheless a property a consumer needs to know about, because a tensor cannot be
/// *written* through an aliasing layout without losing values, and a parallel writer cannot
/// treat distinct indices as distinct destinations.
///
/// Zero strides are not the only way to alias, which is the trap this function exists to
/// close: strides `[1, 1]` over shape `[2, 2]` send both `[0, 1]` and `[1, 0]` to offset
/// `1`, with no zero stride anywhere.
///
/// # The four exits, and what [`Distinctness::NotProven`] means
///
/// Three of the four exits always answer with a proof, and only the fourth can decline. [`Distinctness::NotProven`] means exactly what it
/// says — the strides may be injective, and the test did not recognise the interleaving
/// (strides `[2, 3, 4]` over shape `[2, 2, 2]` is injective and comes back `NotProven`).
/// It is reachable only with **three or more axes that can move**. Deciding injectivity
/// exactly is a bounded subset-sum problem in general, but for two movable axes it is a
/// closed form, and that case is decided exactly below; everything wider falls back to a
/// sufficient condition, which admits every layout the format's own § Contiguity
/// definition calls dense, every permutation of it, and every padded variant.
///
/// Two reductions come first:
///
/// - **Sign does not matter.** Replacing `i_k` by `d_k - 1 - i_k` on a negative-stride axis
///   is a bijection of the index box onto itself and turns that axis's contribution into
///   `const + i_k · |s_k|`, so the map is injective exactly when the all-positive version
///   is. The same bijection carries a witness pair back to the original strides, shifting
///   both members by one constant.
/// - **An axis of extent 1 contributes nothing**, so it is dropped before any proof runs:
///   it can neither create a collision nor prevent one. This is also why "two movable
///   axes" below is a statement about *movable* axes and not about rank — a rank-5
///   descriptor with three singleton axes is decided by the exact test.
///
/// What remains, with the axes sorted by `|stride|` ascending, is decided by four exits.
/// The index pairs named below are coordinates in the **sign-normalized** space — the one
/// the first reduction produced — so for a negative stride the witness in the caller's own
/// index space is its image under `i_k ↦ d_k - 1 - i_k`. With strides `[1, -1]` over shape
/// `[2, 2]`, for instance, the colliding pair is `(0, 0)` and `(1, 1)`, not the `(1, 0)` and
/// `(0, 1)` the second exit names. The collision is equally real either way, because the
/// reduction is a bijection that shifts both members by one constant:
///
/// - **A zero magnitude** (on an axis of extent above 1, the only kind left) — two indices
///   differing only on that axis collide. [`Distinctness::Aliases`].
/// - **Two axes of equal magnitude** — `i_a = 1, i_b = 0` and `i_a = 0, i_b = 1` collide, at
///   any extents. [`Distinctness::Aliases`].
/// - **At most two movable axes** — decided exactly, and with no span arithmetic. With one
///   movable axis, or none, the map is `i ↦ i · |s_a|` with `|s_a|` non-zero by the exit
///   above, which is injective. With two, a collision is a solution of
///   `|s_a| · x = |s_b| · y` inside the index box, and with `g = gcd(|s_a|, |s_b|)` the
///   minimal non-trivial solution is `x = |s_b| / g`, `y = |s_a| / g` — every other
///   solution is a multiple of it. So a collision exists exactly when that witness fits
///   inside the box, which makes this exit [`Distinctness::Aliases`] or
///   [`Distinctness::Distinct`] and never `NotProven`.
/// - **Three or more movable axes — the magnitudes must be strictly nested**: each axis's
///   stride must exceed `reach`, the total span `Σ |s_j| · (d_j - 1)` of the axes of smaller magnitude. Above
///   it, the axis is out of their combined range. *Equal* to it is a collision rather than
///   a near miss, because `reach` is attained — put every smaller axis at its last index —
///   so [`Distinctness::Aliases`]. Below it is the genuine unknown, and it is two-sided:
///   `[2, 3, 4]` over shape `[2, 2, 2]` is injective, the same strides over shape
///   `[3, 2, 2]` alias (offset 4 twice).
///
/// Each exit is **recognised** from quantities the scan already holds — in constant time
/// but for the two-axis exit's `gcd`, which is logarithmic in the smaller magnitude — so
/// proving aliasing costs nothing over merely failing to prove distinctness. Materialising
/// a witness would be O(rank) — the `magnitude == reach` collision places every smaller
/// axis at `d_j - 1` — and this function never builds one, which is why the verdict stays
/// `Copy`.
///
/// # Errors
///
/// - [`Error::IndexRankMismatch`] — `strides.len() != dims.len()`.
/// - [`Error::AddressOverflow`] — the span arithmetic overflows `uint64`. Only the nesting
///   exit accumulates a span, so this is unreachable with fewer than three movable axes:
///   the two arithmetic-free proofs and the exact test for at most two movable axes all
///   answer before any span is needed, and what they answer is true whether or not the span
///   is representable. A stride vector that aliases is therefore reported as
///   [`Distinctness::Aliases`], and one proved injective on at most two movable axes as
///   [`Distinctness::Distinct`], even where the span is not representable; overflow is
///   raised on the one path that genuinely needs it.
///
/// # Examples
///
/// ```
/// use hurray_core::layout::{strides_provably_distinct, Distinctness};
///
/// // Row-major and column-major strides for a 3×4 tensor, and a padded variant.
/// let distinct = |s: &[i64], d: &[u64]| strides_provably_distinct(s, d).unwrap();
/// assert_eq!(distinct(&[4, 1], &[3, 4]), Distinctness::Distinct);
/// assert_eq!(distinct(&[1, 3], &[3, 4]), Distinctness::Distinct);
/// assert_eq!(distinct(&[8, 1], &[3, 4]), Distinctness::Distinct);
///
/// // A reversed axis is still distinct: the sign does not matter.
/// assert_eq!(distinct(&[-4, 1], &[3, 4]), Distinctness::Distinct);
///
/// // Aliasing with no zero stride in sight: [0,1] and [1,0] both land on offset 1.
/// assert_eq!(distinct(&[1, 1], &[2, 2]), Distinctness::Aliases);
/// // Still proved at extents where the nesting test alone would not fire, because two
/// // axes of equal magnitude collide whatever the extents are.
/// assert_eq!(distinct(&[1, 1], &[3, 3]), Distinctness::Aliases);
///
/// // A broadcast axis aliases by definition — unless its extent is 1, where it cannot move.
/// assert_eq!(distinct(&[0, 1], &[3, 4]), Distinctness::Aliases);
/// assert_eq!(distinct(&[0, 1], &[1, 4]), Distinctness::Distinct);
///
/// // An empty tensor has no two indices to collide.
/// assert_eq!(distinct(&[1, 1], &[0, 4]), Distinctness::Distinct);
///
/// // One movable axis is injective whatever its magnitude, and answering that needs no
/// // span — so an extreme stride is not an `AddressOverflow` here.
/// assert_eq!(distinct(&[i64::MAX], &[4]), Distinctness::Distinct);
///
/// // Two movable axes are decided exactly, interleaved or not. These two calls differ
/// // only in the extents the same stride vector is checked against.
/// assert_eq!(distinct(&[2, 3], &[3, 2]), Distinctness::Distinct);
/// assert_eq!(distinct(&[2, 3], &[4, 3]), Distinctness::Aliases);
///
/// // `NotProven` begins at three movable axes, and is not a claim that the strides
/// // alias: these do not.
/// assert_eq!(distinct(&[2, 3, 4], &[2, 2, 2]), Distinctness::NotProven);
/// ```
pub fn strides_provably_distinct(strides: &[i64], dims: &[u64]) -> crate::Result<Distinctness> {
    if strides.len() != dims.len() {
        return Err(Error::IndexRankMismatch {
            index_rank: strides.len(),
            shape_rank: dims.len(),
        });
    }
    // An empty index space contains no pair of indices to collide.
    if dims.contains(&0) {
        return Ok(Distinctness::Distinct);
    }
    // (|stride|, extent - 1) per axis that can move, which is where the sign reduction and
    // the extent-1 reduction in the doc comment are applied. Dropping extent-1 axes here,
    // before the proofs below, is load-bearing twice over: such an axis must not trip the
    // duplicate-magnitude proof, and a zero stride on one is not a broadcast.
    let mut axes: Vec<(u64, u64)> = Vec::with_capacity(dims.len());
    for (&stride, &dim) in strides.iter().zip(dims.iter()) {
        if dim == 1 {
            continue;
        }
        // unsigned_abs, not abs: i64::MIN has no positive counterpart and abs() panics.
        axes.push((stride.unsigned_abs(), dim - 1));
    }
    axes.sort_unstable();

    // The two proofs that need no arithmetic, established before `reach` accumulates so
    // that a stride vector which aliases is reported as such even when its span overflows.
    // Aliasing is the more permanent fact about it and is true whether or not the span is
    // representable (ADR-045 § 2).
    //
    // Sorted ascending, so a zero magnitude can only be the first element, and equal
    // magnitudes can only be adjacent.
    if axes.first().is_some_and(|&(magnitude, _)| magnitude == 0) {
        // Two indices differing only on that axis address one element.
        return Ok(Distinctness::Aliases);
    }
    if axes.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        // (1, 0) and (0, 1) on those two axes address one element, at any extents — in
        // the sign-normalized space, so a negative stride's witness is that pair's image
        // under the reduction rather than the pair itself.
        return Ok(Distinctness::Aliases);
    }

    // Fewer than two movable axes: a zero magnitude was ruled out just above, so the map
    // is i ↦ i·|s| and injective. Answered here rather than inside the loop below because
    // it needs no span — the loop would raise `AddressOverflow` on |s| × (d - 1) for a
    // stride this function can prove injective without multiplying anything. (`axes` is
    // empty for a rank-0 tensor and for one whose every axis is a singleton.)
    if axes.len() <= 1 {
        return Ok(Distinctness::Distinct);
    }

    // Two movable axes are decided exactly, and without touching a span. A collision is a
    // solution of a·x = b·y with x and y inside the index box; the minimal non-trivial one
    // is x = b/g, y = a/g and every other solution is a multiple of it, so the box holds a
    // collision exactly when that witness fits. Three or more movable axes are the bounded
    // subset-sum problem the nesting condition below stops at (ADR-045 § 2); this exit sits
    // ahead of that condition because the condition cannot decide an interleaving, and an
    // exact answer is available here for the price of one gcd.
    if let [(a, extent_a), (b, extent_b)] = axes[..] {
        // `extent_a` is d_a - 1, so "the witness fits" is `<=` rather than `<`. Both
        // magnitudes are non-zero by the proof above, so `g` is non-zero.
        let g = gcd(a, b);
        return Ok(if b / g <= extent_a && a / g <= extent_b {
            Distinctness::Aliases
        } else {
            Distinctness::Distinct
        });
    }

    let mut reach: u64 = 0;
    for (magnitude, extent) in axes {
        // Strictly nested: anything this axis can reach must lie beyond everything the
        // smaller axes can reach together.
        if magnitude == reach {
            // `reach` is attained, not merely bounded — set every smaller axis to its last
            // index — so this axis at index 1 collides with that point. (`reach == 0` would
            // need `magnitude == 0`, already excluded above.)
            return Ok(Distinctness::Aliases);
        }
        if magnitude < reach {
            // Subset-sum territory: the test stops at the edge of what it can decide.
            return Ok(Distinctness::NotProven);
        }
        reach = reach
            .checked_add(
                magnitude
                    .checked_mul(extent)
                    .ok_or(Error::AddressOverflow)?,
            )
            .ok_or(Error::AddressOverflow)?;
    }
    Ok(Distinctness::Distinct)
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── tag() ─────────────────────────────────────────────────────────────────

    #[test]
    fn tag_values_match_spec() {
        assert_eq!(LayoutDescriptor::RowMajor.tag(), 0x01);
        assert_eq!(LayoutDescriptor::ColMajor.tag(), 0x02);
        assert_eq!(
            LayoutDescriptor::Strided(StridedLayout::new(vec![1])).tag(),
            0x03
        );
        assert_eq!(
            LayoutDescriptor::Tiled(Box::new(
                TiledLayout::new(vec![4], 0x01, 0x01, None, None, None).unwrap()
            ))
            .tag(),
            0x04
        );
        assert_eq!(
            LayoutDescriptor::Morton(MortonLayout::new(vec![2]).unwrap()).tag(),
            0x05
        );
        assert_eq!(
            LayoutDescriptor::Coo(CooLayout {
                nnz: 0,
                is_sorted: false
            })
            .tag(),
            0x06
        );
        assert_eq!(LayoutDescriptor::Csr(CsrLayout { nnz: 0 }).tag(), 0x07);
        assert_eq!(LayoutDescriptor::Csc(CscLayout { nnz: 0 }).tag(), 0x08);
        assert_eq!(
            LayoutDescriptor::Csf(CsfLayout::new(0, vec![0, 1, 2])).tag(),
            0x09
        );
        assert_eq!(
            LayoutDescriptor::Hilbert(HilbertLayout::new(2, 2).unwrap()).tag(),
            0x40
        );
    }

    // ── buffer_count() ────────────────────────────────────────────────────────

    #[test]
    fn dense_layouts_have_buffer_count_1() {
        let dense = [
            LayoutDescriptor::RowMajor,
            LayoutDescriptor::ColMajor,
            LayoutDescriptor::Strided(StridedLayout::new(vec![4, 1])),
            LayoutDescriptor::Tiled(Box::new(
                TiledLayout::new(vec![4, 4], 0x01, 0x01, None, None, None).unwrap(),
            )),
            LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2]).unwrap()),
            LayoutDescriptor::Hilbert(HilbertLayout::new(2, 2).unwrap()),
        ];
        for layout in &dense {
            assert_eq!(
                layout.buffer_count(),
                NonZeroU8::new(1),
                "expected buffer_count=1 for {:?}",
                layout.tag()
            );
        }
    }

    #[test]
    fn coo_has_buffer_count_2() {
        assert_eq!(
            LayoutDescriptor::Coo(CooLayout {
                nnz: 0,
                is_sorted: false
            })
            .buffer_count(),
            NonZeroU8::new(2)
        );
    }

    #[test]
    fn csr_has_buffer_count_3() {
        assert_eq!(
            LayoutDescriptor::Csr(CsrLayout { nnz: 0 }).buffer_count(),
            NonZeroU8::new(3)
        );
    }

    #[test]
    fn csc_has_buffer_count_3() {
        assert_eq!(
            LayoutDescriptor::Csc(CscLayout { nnz: 0 }).buffer_count(),
            NonZeroU8::new(3)
        );
    }

    #[test]
    fn private_extension_buffer_count_is_none() {
        let layout = LayoutDescriptor::PrivateExtension(
            PrivateExtensionLayout::new(0xF0, 0, vec![]).unwrap(),
        );
        assert!(layout.buffer_count().is_none());
    }

    #[test]
    fn unknown_buffer_count_is_none() {
        // Use a tag in the reserved range (0x0A is now the last named tag, block-paged).
        let layout = LayoutDescriptor::Unknown(UnknownLayout {
            tag: 0x0C,
            raw_bytes: vec![],
        });
        assert!(layout.buffer_count().is_none());
    }

    // ── validate_layout_tag_strict ────────────────────────────────────────────

    #[test]
    fn known_tags_pass_strict_validation() {
        for tag in [
            0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x40,
        ] {
            assert!(
                validate_layout_tag_strict(tag).is_ok(),
                "tag 0x{tag:02X} should be valid"
            );
        }
    }

    #[test]
    fn invalid_sentinels_rejected() {
        assert!(matches!(
            validate_layout_tag_strict(0x00),
            Err(Error::InvalidLayoutTag(0x00))
        ));
        assert!(matches!(
            validate_layout_tag_strict(0xFF),
            Err(Error::InvalidLayoutTag(0xFF))
        ));
    }

    #[test]
    fn reserved_tags_rejected() {
        // 0x0A is block-paged and 0x0B is the composite / virtual head (ADR-027)
        // — both named tags, not reserved. 0x0C is now the lower boundary.
        for tag in [0x0C_u8, 0x3F, 0x41, 0x7F, 0x80, 0xEF] {
            assert!(
                matches!(
                    validate_layout_tag_strict(tag),
                    Err(Error::ReservedLayoutTag(_))
                ),
                "tag 0x{tag:02X} should be ReservedLayoutTag"
            );
        }
    }

    #[test]
    fn private_tags_rejected_in_strict_mode() {
        for tag in [0xF0_u8, 0xF5, 0xFE] {
            assert!(
                matches!(
                    validate_layout_tag_strict(tag),
                    Err(Error::PrivateLayoutTag(_))
                ),
                "tag 0x{tag:02X} should be PrivateLayoutTag"
            );
        }
    }

    // ── validate_against_shape ────────────────────────────────────────────────

    #[test]
    fn row_major_valid_for_any_rank() {
        let shape = Shape::new(vec![3, 4]).unwrap();
        assert!(LayoutDescriptor::RowMajor
            .validate_against_shape(&shape)
            .is_ok());
        assert!(LayoutDescriptor::ColMajor
            .validate_against_shape(&Shape::scalar())
            .is_ok());
    }

    #[test]
    fn strided_valid_when_strides_len_matches_rank() {
        let shape = Shape::new(vec![3, 4]).unwrap();
        let layout = LayoutDescriptor::Strided(StridedLayout::new(vec![4, 1]));
        assert!(layout.validate_against_shape(&shape).is_ok());
    }

    #[test]
    fn strided_invalid_when_strides_len_mismatches_rank() {
        let shape = Shape::new(vec![3, 4]).unwrap();
        let layout = LayoutDescriptor::Strided(StridedLayout::new(vec![1]));
        assert!(matches!(
            layout.validate_against_shape(&shape),
            Err(Error::InvalidLayout(_))
        ));
    }

    #[test]
    fn strided_invalid_for_scalar() {
        let layout = LayoutDescriptor::Strided(StridedLayout::new(vec![]));
        assert!(matches!(
            layout.validate_against_shape(&Shape::scalar()),
            Err(Error::InvalidLayout(_))
        ));
    }

    #[test]
    fn csr_valid_for_rank_2() {
        let shape = Shape::new(vec![4, 5]).unwrap();
        let layout = LayoutDescriptor::Csr(CsrLayout { nnz: 0 });
        assert!(layout.validate_against_shape(&shape).is_ok());
    }

    #[test]
    fn csr_invalid_for_rank_3() {
        let shape = Shape::new(vec![2, 3, 4]).unwrap();
        let layout = LayoutDescriptor::Csr(CsrLayout { nnz: 0 });
        assert!(matches!(
            layout.validate_against_shape(&shape),
            Err(Error::InvalidLayout(_))
        ));
    }

    #[test]
    fn coo_invalid_for_scalar() {
        let layout = LayoutDescriptor::Coo(CooLayout {
            nnz: 0,
            is_sorted: false,
        });
        assert!(matches!(
            layout.validate_against_shape(&Shape::scalar()),
            Err(Error::InvalidLayout(_))
        ));
    }

    #[test]
    fn coo_valid_for_rank_1() {
        let shape = Shape::new(vec![10]).unwrap();
        let layout = LayoutDescriptor::Coo(CooLayout {
            nnz: 3,
            is_sorted: true,
        });
        assert!(layout.validate_against_shape(&shape).is_ok());
    }

    #[test]
    fn hilbert_valid_for_4x4_order2() {
        let shape = Shape::new(vec![4, 4]).unwrap();
        let layout = LayoutDescriptor::Hilbert(HilbertLayout::new(2, 2).unwrap());
        assert!(layout.validate_against_shape(&shape).is_ok());
    }

    #[test]
    fn hilbert_invalid_when_dim_not_power_of_two_order() {
        let shape = Shape::new(vec![3, 4]).unwrap(); // 3 != 2^2
        let layout = LayoutDescriptor::Hilbert(HilbertLayout::new(2, 2).unwrap());
        assert!(matches!(
            layout.validate_against_shape(&shape),
            Err(Error::InvalidLayout(_))
        ));
    }

    #[test]
    fn morton_invalid_when_shape_exceeds_bits() {
        // morton_bits=[1,1] → max dim = 2^1 = 2; shape[0]=3 > 2.
        let shape = Shape::new(vec![3, 2]).unwrap();
        let layout = LayoutDescriptor::Morton(MortonLayout::new(vec![1, 1]).unwrap());
        assert!(matches!(
            layout.validate_against_shape(&shape),
            Err(Error::InvalidLayout(_))
        ));
    }

    #[test]
    fn unknown_always_passes_validation() {
        // 0x0A is now block-paged; use a reserved-range tag for Unknown.
        let layout = LayoutDescriptor::Unknown(UnknownLayout {
            tag: 0x0C,
            raw_bytes: vec![],
        });
        assert!(layout.validate_against_shape(&Shape::scalar()).is_ok());
        assert!(layout
            .validate_against_shape(&Shape::new(vec![100, 200]).unwrap())
            .is_ok());
    }
    // ── dense_element_strides / element_offset_span ───────────────────────────

    // Spec docs/spec/layouts/row-major.md § Element Address: stride[k] is the
    // product of the dimensions after k.
    #[test]
    fn row_major_strides_rank3() {
        let shape = Shape::new(vec![2, 3, 4]).unwrap();
        assert_eq!(
            LayoutDescriptor::RowMajor
                .dense_element_strides(&shape)
                .unwrap(),
            Some(vec![12, 4, 1])
        );
    }

    // Spec docs/spec/layouts/column-major.md § Element Address: stride[k] is the
    // product of the dimensions before k.
    #[test]
    fn col_major_strides_rank3() {
        let shape = Shape::new(vec![2, 3, 4]).unwrap();
        assert_eq!(
            LayoutDescriptor::ColMajor
                .dense_element_strides(&shape)
                .unwrap(),
            Some(vec![1, 2, 6])
        );
    }

    // The canonical strides must reproduce the dispatched element offsets exactly:
    // the two are the same spec formula, and a divergence would be a second
    // implementation of it.
    #[test]
    fn canonical_strides_agree_with_element_offset() {
        let shape = Shape::new(vec![3, 4, 5]).unwrap();
        for layout in [LayoutDescriptor::RowMajor, LayoutDescriptor::ColMajor] {
            let strides = layout.dense_element_strides(&shape).unwrap().unwrap();
            for i in 0..3u64 {
                for j in 0..4u64 {
                    for k in 0..5u64 {
                        let dispatched = layout.element_offset(&[i, j, k], &shape).unwrap();
                        let affine = (i as i64) * strides[0]
                            + (j as i64) * strides[1]
                            + (k as i64) * strides[2];
                        assert_eq!(dispatched as i64, affine, "{layout:?} at [{i},{j},{k}]");
                    }
                }
            }
        }
    }

    // A rank-0 tensor has no dimensions, so it has no strides and addresses offset 0.
    #[test]
    fn scalar_strides_are_empty() {
        let shape = Shape::scalar();
        assert_eq!(
            LayoutDescriptor::RowMajor
                .dense_element_strides(&shape)
                .unwrap(),
            Some(vec![])
        );
        assert_eq!(
            LayoutDescriptor::RowMajor
                .element_offset_span(&shape)
                .unwrap(),
            Some((0, 0))
        );
    }

    // A strided layout reports its declared strides verbatim.
    #[test]
    fn strided_reports_declared_strides() {
        let shape = Shape::new(vec![3, 4]).unwrap();
        let layout = LayoutDescriptor::Strided(StridedLayout::new(vec![1, 3]));
        assert_eq!(
            layout.dense_element_strides(&shape).unwrap(),
            Some(vec![1, 3])
        );
    }

    // A strided stride vector of the wrong rank is a rank mismatch, not a panic.
    #[test]
    fn strided_rank_mismatch_is_rejected() {
        let shape = Shape::new(vec![3, 4]).unwrap();
        let layout = LayoutDescriptor::Strided(StridedLayout::new(vec![1]));
        assert!(matches!(
            layout.dense_element_strides(&shape),
            Err(Error::IndexRankMismatch {
                index_rank: 1,
                shape_rank: 2
            })
        ));
    }

    // Every layout without an affine stride form reports None rather than erroring:
    // "no stride vector exists" is an answer, not a failure.
    #[test]
    fn non_affine_layouts_have_no_strides() {
        let shape = Shape::new(vec![4, 4]).unwrap();
        let layouts = [
            LayoutDescriptor::Tiled(Box::new(
                TiledLayout::new(vec![2, 2], 0x01, 0x01, None, None, None).unwrap(),
            )),
            LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2]).unwrap()),
            LayoutDescriptor::Hilbert(HilbertLayout::new(2, 2).unwrap()),
            LayoutDescriptor::Coo(CooLayout::new(4, false)),
            LayoutDescriptor::Csr(CsrLayout::new(4)),
        ];
        for layout in layouts {
            assert_eq!(
                layout.dense_element_strides(&shape).unwrap(),
                None,
                "{layout:?}"
            );
            assert_eq!(
                layout.element_offset_span(&shape).unwrap(),
                None,
                "{layout:?}"
            );
        }
    }

    // A DYNAMIC dimension makes the stride vector unsizeable, for every affine
    // layout — including strided, whose strides are declared rather than derived.
    #[test]
    fn dynamic_dim_is_rejected_for_every_affine_layout() {
        let shape = Shape::new(vec![3, crate::DYNAMIC]).unwrap();
        for layout in [
            LayoutDescriptor::RowMajor,
            LayoutDescriptor::ColMajor,
            LayoutDescriptor::Strided(StridedLayout::new(vec![4, 1])),
        ] {
            assert!(matches!(
                layout.dense_element_strides(&shape),
                Err(Error::DynamicDimInIndexing { dim: 1 })
            ));
        }
    }

    // Spec docs/spec/layouts/strided.md § Buffer Size, on that section's own example:
    // shape [3,4] with strides [-4,1] reaches -8 (element [2,0]) through 3 (element
    // [0,3]), which the formula makes 12 elements — the whole reversed matrix.
    //
    // The § Example prose says "from offset -8 to 0 (9 elements)", which contradicts
    // the formula directly above it; the formula and `element_offset` agree with each
    // other and with this test (see `span_bounds_every_addressed_offset`).
    #[test]
    fn span_matches_spec_negative_stride_example() {
        let shape = Shape::new(vec![3, 4]).unwrap();
        let layout = LayoutDescriptor::Strided(StridedLayout::new(vec![-4, 1]));
        let (min, max) = layout.element_offset_span(&shape).unwrap().unwrap();
        assert_eq!((min, max), (-8, 3));
        assert_eq!(max - min + 1, 12);
    }

    // The span must bound every offset the layout actually addresses — asserted
    // against the dispatched offsets, which are the authority.
    #[test]
    fn span_bounds_every_addressed_offset() {
        let shape = Shape::new(vec![3, 4]).unwrap();
        for layout in [
            LayoutDescriptor::RowMajor,
            LayoutDescriptor::ColMajor,
            LayoutDescriptor::Strided(StridedLayout::new(vec![-4, 1])),
            LayoutDescriptor::Strided(StridedLayout::new(vec![1, -3])),
            LayoutDescriptor::Strided(StridedLayout::new(vec![0, 1])),
            LayoutDescriptor::Strided(StridedLayout::new(vec![8, 1])),
        ] {
            let (min, max) = layout.element_offset_span(&shape).unwrap().unwrap();
            let mut seen_min = i64::MAX;
            let mut seen_max = i64::MIN;
            for i in 0..3u64 {
                for j in 0..4u64 {
                    let off = layout.element_offset(&[i, j], &shape).unwrap() as i64;
                    seen_min = seen_min.min(off);
                    seen_max = seen_max.max(off);
                }
            }
            assert_eq!((min, max), (seen_min, seen_max), "{layout:?}");
        }
    }

    // A padded strided layout spans more elements than the tensor holds: the gap is
    // part of the buffer the layout requires.
    #[test]
    fn span_includes_stride_padding() {
        let shape = Shape::new(vec![3, 4]).unwrap();
        // Row stride 8 for 4-element rows: 4 elements of padding per row.
        let layout = LayoutDescriptor::Strided(StridedLayout::new(vec![8, 1]));
        assert_eq!(layout.element_offset_span(&shape).unwrap(), Some((0, 19)));
    }

    // An empty tensor addresses nothing; the spec's (shape[k] - 1) formula has no
    // meaning for it, so the span is (0, 0) and the element count is what sizes a
    // buffer.
    #[test]
    fn empty_tensor_span_is_zero() {
        let shape = Shape::new(vec![0, 4]).unwrap();
        assert_eq!(
            LayoutDescriptor::RowMajor
                .element_offset_span(&shape)
                .unwrap(),
            Some((0, 0))
        );
        assert_eq!(shape.element_count(), Some(0));
    }
    // ── strides_provably_distinct ─────────────────────────────────────────────

    /// Brute force over a small box: the exact answer, computed independently of the
    /// function under test.
    fn actually_distinct(strides: &[i64], dims: &[u64]) -> bool {
        let total: u64 = dims.iter().product();
        let mut seen = std::collections::HashSet::new();
        for flat in 0..total {
            let mut rest = flat;
            let mut offset: i64 = 0;
            for k in (0..dims.len()).rev() {
                let idx = (rest % dims[k]) as i64;
                rest /= dims[k];
                offset += idx * strides[k];
            }
            if !seen.insert(offset) {
                return false;
            }
        }
        true
    }

    /// Every stride vector in `[-4, 4]^rank` over a handful of small shapes, fed to a
    /// closure. Both sweeps below need the same enumeration and neither may sample.
    fn for_every_small_stride_vector(mut check: impl FnMut(&[i64], &[u64])) {
        let dim_sets: [&[u64]; 6] = [&[4], &[2, 2], &[2, 3], &[3, 2], &[2, 2, 2], &[1, 3, 2]];
        for dims in dim_sets {
            let rank = dims.len();
            let candidates: Vec<i64> = (-4..=4).collect();
            let mut index = vec![0usize; rank];
            loop {
                let strides: Vec<i64> = index.iter().map(|&i| candidates[i]).collect();
                check(&strides, dims);
                // Odometer over the candidate grid.
                let mut k = rank;
                loop {
                    if k == 0 {
                        break;
                    }
                    k -= 1;
                    index[k] += 1;
                    if index[k] < candidates.len() {
                        break;
                    }
                    index[k] = 0;
                    if k == 0 {
                        break;
                    }
                }
                if index.iter().all(|&i| i == 0) {
                    break;
                }
            }
        }
    }

    /// The one direction that must never fail: `Distinct` is a *proof*. A false positive
    /// here is the memory-safety bug the predicate exists to prevent, so this sweeps every
    /// small stride vector rather than a chosen few.
    #[test]
    fn claimed_distinctness_is_always_real() {
        for_every_small_stride_vector(|strides, dims| {
            if strides_provably_distinct(strides, dims).unwrap() == Distinctness::Distinct {
                assert!(
                    actually_distinct(strides, dims),
                    "claimed distinct but is not: strides {strides:?} dims {dims:?}"
                );
            }
        });
    }

    /// The mirror of the sweep above, and it exists because `Aliases` is now a claim and
    /// not a shrug: every one of those verdicts must be a real collision.
    #[test]
    fn claimed_aliasing_is_always_real() {
        for_every_small_stride_vector(|strides, dims| {
            if strides_provably_distinct(strides, dims).unwrap() == Distinctness::Aliases {
                assert!(
                    !actually_distinct(strides, dims),
                    "claimed aliasing but is injective: strides {strides:?} dims {dims:?}"
                );
            }
        });
    }

    /// The unknown region is genuinely two-sided, which is what makes it an unknown rather
    /// than an unreported proof: `NotProven` covers injective and aliasing cases alike.
    ///
    /// It takes **three** movable axes to reach that region at all, which is why this test
    /// is stated at rank 3: with two, the exact test below decides every case, and the
    /// rank-2 pair this test used to be written on (`[2, 3]` over `[3, 2]` against
    /// `[4, 3]`) is now proved either way.
    #[test]
    fn the_unproven_region_holds_both_answers() {
        // Injective: the eight sums of 0/2, 0/3 and 0/4 are all different.
        assert!(actually_distinct(&[2, 3, 4], &[2, 2, 2]));
        assert_eq!(
            strides_provably_distinct(&[2, 3, 4], &[2, 2, 2]).unwrap(),
            Distinctness::NotProven,
            "an injective interleaving the conservative test gives up on"
        );
        // The same stride vector with one axis one extent longer, and now it aliases:
        // (2,0,0) and (0,0,1) both address offset 4. Still `NotProven`, because the
        // nesting condition does not reach it.
        assert!(!actually_distinct(&[2, 3, 4], &[3, 2, 2]));
        assert_eq!(
            strides_provably_distinct(&[2, 3, 4], &[3, 2, 2]).unwrap(),
            Distinctness::NotProven,
            "an aliasing interleaving the conservative test also gives up on"
        );
    }

    /// The exact two-axis test, stated as the property that makes it exact: over a dense
    /// sweep of stride pairs and extents, **no** rank-2 stride vector comes back
    /// `NotProven`, and every verdict agrees with brute force. A rank-2 vector has at most
    /// two movable axes, so the unknown region is empty there.
    #[test]
    fn two_movable_axes_leave_no_unknown_region() {
        for s0 in -6i64..=6 {
            for s1 in -6i64..=6 {
                for d0 in 1u64..=7 {
                    for d1 in 1u64..=7 {
                        let strides = [s0, s1];
                        let dims = [d0, d1];
                        let verdict = strides_provably_distinct(&strides, &dims).unwrap();
                        assert_ne!(
                            verdict,
                            Distinctness::NotProven,
                            "undecided at two movable axes: strides {strides:?} dims {dims:?}"
                        );
                        assert_eq!(
                            verdict == Distinctness::Distinct,
                            actually_distinct(&strides, &dims),
                            "wrong verdict {verdict:?}: strides {strides:?} dims {dims:?}"
                        );
                    }
                }
            }
        }
    }

    /// A single movable axis is injective by construction — `i ↦ i · |s|` with `|s|`
    /// non-zero — and establishing that needs no span, so an extreme magnitude must not come
    /// back as `AddressOverflow`. Every case here did before the exit was added.
    #[test]
    fn one_movable_axis_is_distinct_at_any_magnitude() {
        for (strides, dims) in [
            (vec![i64::MAX], vec![4u64]),
            (vec![i64::MIN], vec![4]),
            (vec![i64::MIN], vec![u64::MAX]),
            // The same, with singleton axes around it: the filter leaves one movable axis,
            // so this is a statement about movable axes and not about rank.
            (vec![i64::MIN, 7], vec![4, 1]),
            (vec![7, i64::MAX, 7], vec![1, 4, 1]),
        ] {
            assert_eq!(
                strides_provably_distinct(&strides, &dims).unwrap(),
                Distinctness::Distinct,
                "strides {strides:?} dims {dims:?}"
            );
        }
        // The exit sits *after* the zero-magnitude proof, and must: a lone broadcast axis
        // aliases, and "fewer than two axes" is no licence to call it injective.
        assert_eq!(
            strides_provably_distinct(&[0], &[4]).unwrap(),
            Distinctness::Aliases
        );
        assert_eq!(
            strides_provably_distinct(&[0, 7], &[4, 1]).unwrap(),
            Distinctness::Aliases
        );
    }

    /// The `gcd` does real work: with a common factor the minimal witness is smaller than
    /// either magnitude, so the verdict turns on `g` and not on the magnitudes alone. Every
    /// case here is `NotProven` under the nesting condition.
    #[test]
    fn the_two_axis_exit_turns_on_the_gcd_not_the_magnitudes() {
        // g = 2, so the minimal witness is (3, 2): it fits in the box at [4, 3] and not at
        // [3, 3], where axis 0 cannot reach index 3.
        for (dims, expected) in [
            ([3u64, 3], Distinctness::Distinct),
            ([4, 3], Distinctness::Aliases),
        ] {
            assert_eq!(
                strides_provably_distinct(&[4, 6], &dims).unwrap(),
                expected,
                "[4, 6] over {dims:?}"
            );
            assert_eq!(
                actually_distinct(&[4, 6], &dims),
                expected == Distinctness::Distinct,
                "oracle disagrees on [4, 6] over {dims:?}"
            );
        }
        // g = 3, same witness, so the same two answers.
        assert_eq!(
            strides_provably_distinct(&[6, 9], &[3, 3]).unwrap(),
            Distinctness::Distinct
        );
        assert_eq!(
            strides_provably_distinct(&[6, 9], &[4, 3]).unwrap(),
            Distinctness::Aliases
        );
    }

    /// "Two movable axes" is not "rank 2": extent-1 axes are dropped before any proof
    /// runs, so the exact test decides a descriptor of any rank whose movable axes number
    /// two. The interleaving here is the one the nesting condition cannot see.
    #[test]
    fn the_exact_two_axis_test_applies_at_any_rank() {
        for (strides, dims) in [
            (vec![2, 3, 7], vec![3, 2, 1]),
            (vec![7, 2, 3, 7, 7], vec![1, 3, 2, 1, 1]),
        ] {
            assert!(actually_distinct(&strides, &dims));
            assert_eq!(
                strides_provably_distinct(&strides, &dims).unwrap(),
                Distinctness::Distinct,
                "strides {strides:?} dims {dims:?}"
            );
        }
        // And the aliasing side of the same stride vector, at larger extents.
        assert!(!actually_distinct(&[2, 3, 7], &[4, 3, 1]));
        assert_eq!(
            strides_provably_distinct(&[2, 3, 7], &[4, 3, 1]).unwrap(),
            Distinctness::Aliases
        );
    }

    #[test]
    fn the_review_counterexample_is_proved_to_alias() {
        // The case that made a parallel run race: no zero stride, and [0,1] and [1,0]
        // both address element 1.
        assert_eq!(
            strides_provably_distinct(&[1, 1], &[2, 2]).unwrap(),
            Distinctness::Aliases
        );
        assert!(!actually_distinct(&[1, 1], &[2, 2]));
        // And at the scale where the collision crosses a work-item boundary.
        assert_eq!(
            strides_provably_distinct(&[1, 1], &[2, 300_000]).unwrap(),
            Distinctness::Aliases
        );
    }

    /// Obligation 5: equal magnitudes on two movable axes collide at *any* extents. At
    /// `[2, 2]` the nesting test would catch it anyway; at `[3, 3]` it would not, and
    /// without the duplicate-magnitude proof this would fall back to `NotProven`.
    #[test]
    fn equal_magnitudes_on_movable_axes_alias_at_every_extent() {
        for dims in [[2u64, 2], [3, 3], [5, 9], [300_000, 2]] {
            assert_eq!(
                strides_provably_distinct(&[1, 1], &dims).unwrap(),
                Distinctness::Aliases,
                "equal magnitudes over {dims:?}"
            );
        }
        // Signs do not rescue it: the reduction is on magnitude.
        assert_eq!(
            strides_provably_distinct(&[-4, 4], &[3, 3]).unwrap(),
            Distinctness::Aliases
        );
        // Three axes where only two of them share a magnitude.
        assert_eq!(
            strides_provably_distinct(&[12, 3, 3], &[2, 2, 2]).unwrap(),
            Distinctness::Aliases
        );
    }

    #[test]
    fn canonical_strides_of_every_rank_are_distinct() {
        for dims in [vec![7u64], vec![3, 4], vec![2, 3, 4], vec![2, 2, 2, 2]] {
            let shape = Shape::new(dims.clone()).unwrap();
            for layout in [LayoutDescriptor::RowMajor, LayoutDescriptor::ColMajor] {
                let strides = layout.dense_element_strides(&shape).unwrap().unwrap();
                assert_eq!(
                    strides_provably_distinct(&strides, &dims).unwrap(),
                    Distinctness::Distinct,
                    "{layout:?} over {dims:?}"
                );
            }
        }
    }

    #[test]
    fn a_rank_zero_tensor_is_distinct() {
        assert_eq!(
            strides_provably_distinct(&[], &[]).unwrap(),
            Distinctness::Distinct
        );
    }

    /// Obligation 1: an axis of extent 1 cannot move, so it can neither create a collision
    /// nor prevent one. Both halves matter, and the second is the subtle one — an extent-1
    /// axis sharing a magnitude with a movable axis must not trip the duplicate-magnitude
    /// proof.
    #[test]
    fn extent_one_axes_are_ignored_whatever_their_stride() {
        // Three axes of extent 1 and one that moves: no two indices exist to collide.
        for strides in [[0, 0, 0, 1], [7, 7, 7, 1]] {
            assert_eq!(
                strides_provably_distinct(&strides, &[1, 1, 1, 5]).unwrap(),
                Distinctness::Distinct
            );
        }
        // A zero magnitude on an extent-1 axis is not a broadcast: nothing repeats.
        assert_eq!(
            strides_provably_distinct(&[0, 1], &[1, 4]).unwrap(),
            Distinctness::Distinct
        );
        // An extent-1 axis sharing a magnitude with a movable one: still `Distinct`.
        assert_eq!(
            strides_provably_distinct(&[1, 1], &[1, 5]).unwrap(),
            Distinctness::Distinct
        );
        // And two extent-1 axes sharing a magnitude with each other.
        assert_eq!(
            strides_provably_distinct(&[3, 3, 1], &[1, 1, 6]).unwrap(),
            Distinctness::Distinct
        );
    }

    /// Obligation 2: any zero extent means no two valid indices exist, so there is no pair
    /// to collide. This must be `Distinct` and not `NotProven` — writing an empty tensor
    /// through any strides at all is sound.
    #[test]
    fn an_empty_tensor_is_distinct_vacuously() {
        for strides in [[1i64, 1], [0, 0], [i64::MIN, i64::MAX]] {
            for dims in [[0u64, 4], [4, 0], [0, 0]] {
                assert_eq!(
                    strides_provably_distinct(&strides, &dims).unwrap(),
                    Distinctness::Distinct,
                    "strides {strides:?} over empty {dims:?}"
                );
            }
        }
    }

    /// Obligation 3: the sign reduction is exercised on every exit, and `i64::MIN` is held
    /// in place because `stride.abs()` panics there — `unsigned_abs` is load-bearing and a
    /// later refactor must not quietly swap it back.
    #[test]
    fn negative_strides_reduce_on_every_exit_including_i64_min() {
        // Distinct.
        assert_eq!(
            strides_provably_distinct(&[-4, 1], &[3, 4]).unwrap(),
            Distinctness::Distinct
        );
        assert_eq!(
            strides_provably_distinct(&[i64::MIN, 1], &[2, 4]).unwrap(),
            Distinctness::Distinct
        );
        // Aliases, by duplicate magnitude — the two differ in sign only.
        assert_eq!(
            strides_provably_distinct(&[i64::MIN, i64::MIN], &[2, 2]).unwrap(),
            Distinctness::Aliases
        );
        // Aliases, by zero magnitude beside a negative stride.
        assert_eq!(
            strides_provably_distinct(&[0, -2], &[3, 4]).unwrap(),
            Distinctness::Aliases
        );
        // Distinct by the exact two-axis test, with the interleaving expressed negatively.
        assert_eq!(
            strides_provably_distinct(&[-2, -3], &[3, 2]).unwrap(),
            Distinctness::Distinct
        );
        // NotProven, which now takes three movable axes, also expressed negatively.
        assert_eq!(
            strides_provably_distinct(&[-2, -3, -4], &[2, 2, 2]).unwrap(),
            Distinctness::NotProven
        );
    }

    #[test]
    fn a_rank_mismatch_is_an_error_not_a_verdict() {
        assert!(matches!(
            strides_provably_distinct(&[1], &[2, 2]),
            Err(Error::IndexRankMismatch {
                index_rank: 1,
                shape_rank: 2
            })
        ));
    }

    /// Obligation 4, the error direction: on the one path that genuinely needs the span —
    /// the nesting condition, so three or more movable axes — an overflow is an error and
    /// never a verdict, least of all `Distinct`.
    #[test]
    fn a_span_that_overflows_is_an_error_not_a_verdict() {
        // |stride| × (dim - 1) beyond uint64: no answer rather than a wrapped one. The two
        // small axes are there to carry the count of movable axes past the exact test,
        // while staying strictly nested so the loop reaches the third.
        assert!(matches!(
            strides_provably_distinct(&[1, 2, i64::MAX], &[2, 2, 1 << 63]),
            Err(Error::AddressOverflow)
        ));
        // And the accumulation, rather than the product, as the thing that overflows:
        // 6 + i64::MAX × 2 is past uint64, while each factor and the product fit.
        assert!(matches!(
            strides_provably_distinct(&[1, 4, i64::MAX], &[3, 2, 3]),
            Err(Error::AddressOverflow)
        ));
    }

    /// The other half of the same obligation, and the deliberate consequence of deciding
    /// two movable axes exactly: that test computes no span, so a stride vector it proves
    /// injective answers `Distinct` even where its span is far beyond `uint64`. These two
    /// raised `AddressOverflow` before the exact test landed. Injectivity is a property of
    /// the strides and the extents, and it holds whether or not the span is representable;
    /// a caller that must also *address* the tensor does its own checked arithmetic.
    #[test]
    fn a_two_axis_target_whose_span_overflows_is_still_decided() {
        assert_eq!(
            strides_provably_distinct(&[i64::MAX, 1], &[u64::MAX / 2, 2]).unwrap(),
            Distinctness::Distinct
        );
        assert_eq!(
            strides_provably_distinct(&[1, i64::MAX], &[3, 3]).unwrap(),
            Distinctness::Distinct
        );
    }

    /// Obligation 4, the verdict direction: the two arithmetic-free proofs run before any
    /// span is accumulated, so a stride vector that aliases answers `Aliases` even where
    /// the span is not representable. This is the deliberate behaviour change of ADR-045
    /// § 2 — these cases raised `AddressOverflow` before.
    #[test]
    fn an_aliasing_target_whose_span_overflows_still_answers_aliases() {
        // Duplicate magnitude, with a span far beyond uint64.
        assert_eq!(
            strides_provably_distinct(&[i64::MIN, i64::MIN], &[3, 3]).unwrap(),
            Distinctness::Aliases
        );
        // Zero magnitude, beside an axis whose own span overflows.
        assert_eq!(
            strides_provably_distinct(&[0, i64::MAX], &[2, u64::MAX]).unwrap(),
            Distinctness::Aliases
        );
    }

    /// Obligation 4, the near miss: a span exactly at `uint64::MAX` must still answer
    /// `Distinct`, so the checked arithmetic is not over-eager. Three movable axes, because
    /// that is now the only path that accumulates a span at all.
    #[test]
    fn a_span_near_the_limit_still_answers_distinct() {
        // 65535 + 2^16 × 65535 + 2^32 × (2^32 - 1) = 2^64 - 1 exactly: the largest span
        // that fits, with every magnitude strictly beyond the reach of the smaller ones.
        assert_eq!(
            strides_provably_distinct(&[1, 1 << 16, 1 << 32], &[1 << 16, 1 << 16, 1 << 32])
                .unwrap(),
            Distinctness::Distinct
        );
    }

    // ── separable_axis_offsets ────────────────────────────────────────────────

    /// Every dense layout and shape in this list, in order: the layout, and the shape to
    /// test it against.
    fn separable_cases() -> Vec<(LayoutDescriptor, Vec<u64>)> {
        let tiled = |tile: Vec<u64>, outer: u8, inner: u8| {
            LayoutDescriptor::Tiled(Box::new(
                TiledLayout::new(tile, outer, inner, None, None, None).unwrap(),
            ))
        };
        vec![
            (LayoutDescriptor::RowMajor, vec![3, 4]),
            (LayoutDescriptor::ColMajor, vec![3, 4]),
            (
                LayoutDescriptor::Strided(StridedLayout::new(vec![8, 1])),
                vec![3, 4],
            ),
            (
                LayoutDescriptor::Strided(StridedLayout::new(vec![-4, 1])),
                vec![3, 4],
            ),
            (
                LayoutDescriptor::Strided(StridedLayout::new(vec![0, 1])),
                vec![3, 4],
            ),
            (LayoutDescriptor::RowMajor, vec![]),
            (LayoutDescriptor::RowMajor, vec![0, 4]),
            // Tiled: the spec's example, both grid orders, both inner orders, boundary
            // padding, a single tile, rank 3, and recursion.
            (tiled(vec![2, 4], 0x01, 0x01), vec![6, 8]),
            (tiled(vec![2, 2], 0x01, 0x01), vec![5, 5]),
            (tiled(vec![2, 2], 0x02, 0x01), vec![5, 5]),
            (tiled(vec![2, 2], 0x01, 0x02), vec![5, 5]),
            (tiled(vec![2, 2], 0x02, 0x02), vec![5, 5]),
            (tiled(vec![6, 6], 0x01, 0x01), vec![6, 6]),
            (tiled(vec![1, 4], 0x01, 0x01), vec![4, 4]),
            (tiled(vec![2, 2, 2], 0x01, 0x01), vec![3, 4, 5]),
            (tiled(vec![2, 2], 0x01, 0x01), vec![0, 5]),
            (
                LayoutDescriptor::Tiled(Box::new(
                    TiledLayout::new(
                        vec![4, 4],
                        0x01,
                        0x04,
                        None,
                        None,
                        Some(Box::new(
                            TiledLayout::new(vec![2, 2], 0x01, 0x01, None, None, None).unwrap(),
                        )),
                    )
                    .unwrap(),
                )),
                vec![8, 8],
            ),
            // Tiled with explicit outer and inner strides: the addressing is separable
            // even where the buffer size is not stated.
            (
                LayoutDescriptor::Tiled(Box::new(
                    TiledLayout::new(
                        vec![2, 2],
                        0x03,
                        0x03,
                        Some(OuterStrides::new(vec![3, 1])),
                        Some(InnerStrides::new(vec![1, 2])),
                        None,
                    )
                    .unwrap(),
                )),
                vec![4, 4],
            ),
            (
                LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2]).unwrap()),
                vec![4, 4],
            ),
            (
                LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2]).unwrap()),
                vec![3, 3],
            ),
            (
                LayoutDescriptor::Morton(MortonLayout::new(vec![2, 3]).unwrap()),
                vec![4, 7],
            ),
            (
                LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2, 2]).unwrap()),
                vec![3, 3, 3],
            ),
        ]
    }

    /// Every index of `dims`, in row-major order.
    fn all_indices(dims: &[u64]) -> Vec<Vec<u64>> {
        let total: u64 = dims.iter().product();
        (0..total)
            .map(|flat| {
                let mut rest = flat;
                let mut index = vec![0u64; dims.len()];
                for k in (0..dims.len()).rev() {
                    index[k] = rest % dims[k];
                    rest /= dims[k];
                }
                index
            })
            .collect()
    }

    /// The separability claim itself: the per-axis tables sum to exactly what
    /// `element_offset` computes, for every index of every case. The two are independent
    /// implementations of the same spec sections — `element_offset` derives a tile index
    /// and an intra-tile offset per call, the tables are built once per axis — so this is
    /// the test that would catch a wrong table.
    #[test]
    fn separable_axis_offsets_sum_to_the_element_offset() {
        for (layout, dims) in separable_cases() {
            let shape = Shape::new(dims.clone()).unwrap();
            let tables = layout
                .separable_axis_offsets(&shape)
                .unwrap()
                .expect("every case here is separable");
            assert_eq!(tables.len(), dims.len());
            // One entry per logical index — except for an empty tensor, which has no index
            // to address and so gets no entries, whatever its other axes measure.
            let expected = |k: usize| if dims.contains(&0) { 0 } else { dims[k] };
            for (k, table) in tables.iter().enumerate() {
                assert_eq!(table.len() as u64, expected(k));
            }
            for index in all_indices(&dims) {
                let summed: i64 = index
                    .iter()
                    .enumerate()
                    .map(|(k, &i)| tables[k][i as usize])
                    .sum();
                let direct = layout.element_offset(&index, &shape).unwrap() as i64;
                assert_eq!(
                    summed,
                    direct,
                    "layout 0x{:02X} over {dims:?} at {index:?}",
                    layout.tag()
                );
            }
        }
    }

    /// An empty tensor gets no table entries, however long its other axes are. Without
    /// the shortcut, shape `[0, 1_000_000_000]` asks for 7.5 GiB of tables to describe no
    /// elements — and `None` stays `None`, since Hilbert has no separable form for any
    /// shape.
    #[test]
    fn an_empty_tensor_tabulates_nothing() {
        let shape = Shape::new(vec![0, 1_000_000_000]).unwrap();
        for layout in [
            LayoutDescriptor::RowMajor,
            LayoutDescriptor::ColMajor,
            LayoutDescriptor::Strided(StridedLayout::new(vec![1_000_000_000, 1])),
            LayoutDescriptor::Tiled(Box::new(
                TiledLayout::new(vec![2, 2], 0x01, 0x01, None, None, None).unwrap(),
            )),
            LayoutDescriptor::Morton(MortonLayout::new(vec![30, 30]).unwrap()),
        ] {
            assert_eq!(
                layout.separable_axis_offsets(&shape).unwrap(),
                Some(vec![Vec::new(), Vec::new()]),
                "layout 0x{:02X}",
                layout.tag()
            );
        }
        let hilbert = LayoutDescriptor::Hilbert(HilbertLayout::new(2, 2).unwrap());
        assert_eq!(hilbert.separable_axis_offsets(&shape).unwrap(), None);
    }

    /// A table nothing can hold is an error, not an abort: the reservation is fallible, so
    /// a caller may plan against a descriptor it did not write.
    #[test]
    fn a_table_that_cannot_be_allocated_is_an_error() {
        // 2^60 entries of int64 is 8 EiB. The tensor itself is describable — the shape is
        // valid and its buffer size fits `uint64` — so nothing refuses this earlier.
        let shape = Shape::new(vec![1 << 60, 2]).unwrap();
        for layout in [
            LayoutDescriptor::RowMajor,
            LayoutDescriptor::Tiled(Box::new(
                TiledLayout::new(vec![2, 2], 0x01, 0x01, None, None, None).unwrap(),
            )),
            // Bits summing to at most 64, so the code arithmetic is not what refuses.
            LayoutDescriptor::Morton(MortonLayout::new(vec![60, 2]).unwrap()),
        ] {
            let err = layout.separable_axis_offsets(&shape).unwrap_err();
            assert!(
                matches!(
                    err,
                    Error::AddressTableTooLarge {
                        axis: 0,
                        entries: 1152921504606846976
                    }
                ),
                "layout 0x{:02X} gave {err:?}",
                layout.tag()
            );
        }
    }

    /// A tile far larger than the tensor costs nothing: an affine inner order contributes
    /// arithmetic rather than a table, so the only allocation is the final one.
    #[test]
    fn an_oversized_tile_does_not_allocate_for_its_own_shape() {
        let shape = Shape::new(vec![1, 2]).unwrap();
        // A tile of a billion elements on axis 1, over a tensor of two.
        let layout = LayoutDescriptor::Tiled(Box::new(
            TiledLayout::new(vec![1, 1_000_000_000], 0x01, 0x01, None, None, None).unwrap(),
        ));
        let tables = layout.separable_axis_offsets(&shape).unwrap().unwrap();
        assert_eq!(tables, vec![vec![0], vec![0, 1]]);

        // The same for a recursive tiling: the nested tables are built only for the
        // intra-tile indices this tensor can reach.
        let layout = LayoutDescriptor::Tiled(Box::new(
            TiledLayout::new(
                vec![1, 1_000_000_000],
                0x01,
                0x04,
                None,
                None,
                Some(Box::new(
                    TiledLayout::new(vec![1, 1_000_000], 0x01, 0x01, None, None, None).unwrap(),
                )),
            )
            .unwrap(),
        ));
        let tables = layout.separable_axis_offsets(&shape).unwrap().unwrap();
        assert_eq!(tables, vec![vec![0], vec![0, 1]]);
    }

    /// Hilbert is the exception the doc comment names: no per-axis form exists, so the
    /// answer is `None` rather than a wrong table. A caller addresses it through
    /// `HilbertCoder`.
    #[test]
    fn hilbert_has_no_separable_form() {
        let shape = Shape::new(vec![4, 4]).unwrap();
        let hilbert = LayoutDescriptor::Hilbert(HilbertLayout::new(2, 2).unwrap());
        assert_eq!(hilbert.separable_axis_offsets(&shape).unwrap(), None);
        // And the reason, demonstrated: were it separable, the offsets of [0,0], [0,1],
        // [1,0] and [1,1] would satisfy f(1,1) = f(1,0) + f(0,1) - f(0,0). The curve
        // answers 0, 3, 1, 2 — and 2 ≠ 1 + 3 - 0.
        let at = |i: u64, j: u64| hilbert.element_offset(&[i, j], &shape).unwrap() as i64;
        assert_eq!((at(0, 0), at(0, 1), at(1, 0), at(1, 1)), (0, 3, 1, 2));
        assert_ne!(at(1, 1), at(1, 0) + at(0, 1) - at(0, 0));
    }

    /// Sparse, indirect and composite layouts have no dense addressing at all, and answer
    /// the way they answer `dense_element_strides`: `None`, not an error.
    #[test]
    fn layouts_with_no_dense_addressing_have_no_separable_form() {
        let shape = Shape::new(vec![4, 4]).unwrap();
        for layout in [
            LayoutDescriptor::Coo(CooLayout::new(0, false)),
            LayoutDescriptor::Csr(CsrLayout::new(0)),
        ] {
            assert_eq!(layout.separable_axis_offsets(&shape).unwrap(), None);
            assert_eq!(layout.buffer_element_count(&shape).unwrap(), None);
        }
    }

    // ── buffer_element_count ──────────────────────────────────────────────────

    /// The buffer size covers everything the layout addresses, for every case — the
    /// invariant a destination allocation rests on. Checked against the addresses rather
    /// than against the formula, so a size that merely looks plausible fails here.
    #[test]
    fn a_buffer_element_count_covers_every_address() {
        for (layout, dims) in separable_cases() {
            let shape = Shape::new(dims.clone()).unwrap();
            let Some(count) = layout.buffer_element_count(&shape).unwrap() else {
                continue; // the variants whose size the specification does not state
            };
            let (mut lowest, mut highest) = (0i64, 0i64);
            for index in all_indices(&dims) {
                let at = layout.element_offset(&index, &shape).unwrap() as i64;
                lowest = lowest.min(at);
                highest = highest.max(at);
            }
            let addressed = if dims.contains(&0) {
                0
            } else {
                (highest - lowest + 1) as u64
            };
            assert!(
                count >= addressed,
                "layout 0x{:02X} over {dims:?}: buffer of {count} for {addressed} addressed",
                layout.tag()
            );
        }
    }

    /// The padded layouts store more than they address, which is the whole reason a caller
    /// cannot size a destination from the element count.
    #[test]
    fn a_padded_layout_counts_its_padding() {
        let shape = Shape::new(vec![5, 5]).unwrap();
        let tiled = LayoutDescriptor::Tiled(Box::new(
            TiledLayout::new(vec![2, 2], 0x01, 0x01, None, None, None).unwrap(),
        ));
        // A 3×3 grid of 2×2 tiles: 36 elements hold a tensor of 25.
        assert_eq!(tiled.buffer_element_count(&shape).unwrap(), Some(36));

        let shape = Shape::new(vec![3, 3]).unwrap();
        let morton = LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2]).unwrap());
        assert_eq!(morton.buffer_element_count(&shape).unwrap(), Some(16));

        let shape = Shape::new(vec![4, 4]).unwrap();
        let hilbert = LayoutDescriptor::Hilbert(HilbertLayout::new(2, 2).unwrap());
        assert_eq!(hilbert.buffer_element_count(&shape).unwrap(), Some(16));
    }

    /// The three tiled variants whose tiles do not occupy consecutive
    /// `product(tile_shape)`-element slots have no stated size — and their addressing is
    /// still available, which is what makes `None` a statement about the specification
    /// rather than about the layout.
    #[test]
    fn a_tiled_layout_the_spec_does_not_size_answers_none() {
        let shape = Shape::new(vec![4, 4]).unwrap();
        let cases = [
            TiledLayout::new(
                vec![2, 2],
                0x03,
                0x01,
                Some(OuterStrides::new(vec![2, 1])),
                None,
                None,
            )
            .unwrap(),
            TiledLayout::new(
                vec![2, 2],
                0x01,
                0x03,
                None,
                Some(InnerStrides::new(vec![1, 2])),
                None,
            )
            .unwrap(),
            // 3 does not divide 2: the nested tiling pads inside the tile.
            TiledLayout::new(
                vec![2, 2],
                0x01,
                0x04,
                None,
                None,
                Some(Box::new(
                    TiledLayout::new(vec![3, 3], 0x01, 0x01, None, None, None).unwrap(),
                )),
            )
            .unwrap(),
        ];
        for layout in cases {
            let layout = LayoutDescriptor::Tiled(Box::new(layout));
            assert_eq!(layout.buffer_element_count(&shape).unwrap(), None);
            assert!(layout.separable_axis_offsets(&shape).unwrap().is_some());
        }
    }

    /// A recursive tiling whose tile shape *divides* its parent's is sized: the nested
    /// level pads nothing, so the tile holds exactly `product(tile_shape)` elements.
    #[test]
    fn a_recursive_tiling_that_divides_is_sized() {
        let shape = Shape::new(vec![8, 8]).unwrap();
        let layout = LayoutDescriptor::Tiled(Box::new(
            TiledLayout::new(
                vec![4, 4],
                0x01,
                0x04,
                None,
                None,
                Some(Box::new(
                    TiledLayout::new(vec![2, 2], 0x01, 0x01, None, None, None).unwrap(),
                )),
            )
            .unwrap(),
        ));
        assert_eq!(layout.buffer_element_count(&shape).unwrap(), Some(64));
    }

    /// `morton.md` states two sizes for a layout with unequal bit counts, and they
    /// disagree: § Buffer Size allows `2^5 = 32` elements over `morton_bits = [2, 3]`,
    /// while § Morton Index Computation sends index `[3, 6]` to code 45. Until the
    /// specification settles which is normative, there is no size to report — and the
    /// addressing is still available, because the index formula is unambiguous.
    #[test]
    fn a_morton_layout_with_unequal_bits_has_no_stated_size() {
        let shape = Shape::new(vec![4, 7]).unwrap();
        let morton = LayoutDescriptor::Morton(MortonLayout::new(vec![2, 3]).unwrap());
        assert_eq!(morton.element_offset(&[3, 6], &shape).unwrap(), 45);
        assert_eq!(morton.buffer_element_count(&shape).unwrap(), None);
        assert!(morton.separable_axis_offsets(&shape).unwrap().is_some());

        // Equal counts have no holes, so the codes fill the cube exactly and the size is
        // stated.
        let shape = Shape::new(vec![4, 4]).unwrap();
        let morton = LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2]).unwrap());
        assert_eq!(morton.buffer_element_count(&shape).unwrap(), Some(16));
    }

    /// An empty tensor needs no storage, whatever the layout: there is no element to pad
    /// around.
    #[test]
    fn an_empty_tensor_needs_no_buffer_in_any_layout() {
        for dims in [vec![0u64, 4], vec![4, 0], vec![0, 0]] {
            let shape = Shape::new(dims.clone()).unwrap();
            for layout in [
                LayoutDescriptor::RowMajor,
                LayoutDescriptor::ColMajor,
                LayoutDescriptor::Strided(StridedLayout::new(vec![4, 1])),
                LayoutDescriptor::Tiled(Box::new(
                    TiledLayout::new(vec![2, 2], 0x01, 0x01, None, None, None).unwrap(),
                )),
                LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2]).unwrap()),
            ] {
                assert_eq!(
                    layout.buffer_element_count(&shape).unwrap(),
                    Some(0),
                    "layout 0x{:02X} over {dims:?}",
                    layout.tag()
                );
            }
        }
    }

    /// A dynamic dimension has no table and no size: both refuse, the way
    /// `dense_element_strides` does.
    #[test]
    fn a_dynamic_dimension_has_neither_tables_nor_a_size() {
        let shape = Shape::new(vec![crate::DYNAMIC, 4]).unwrap();
        for layout in [
            LayoutDescriptor::RowMajor,
            LayoutDescriptor::Tiled(Box::new(
                TiledLayout::new(vec![2, 2], 0x01, 0x01, None, None, None).unwrap(),
            )),
        ] {
            assert!(matches!(
                layout.separable_axis_offsets(&shape),
                Err(Error::DynamicDimInIndexing { dim: 0 })
            ));
            assert!(matches!(
                layout.buffer_element_count(&shape),
                Err(Error::DynamicDimInIndexing { dim: 0 })
            ));
        }
    }
}
