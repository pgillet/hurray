//! Block-paged layout descriptor.
//!
//! Tag `0x0A`. Rank MUST be 3. Buffer count = 3 (page_pool + block_table + seq_ptr).
//! See `docs/spec/layouts/block-paged.md`.

/// KV-cache role for a block-paged tensor.
///
/// The wire value is a `uint8` in the additional descriptor fields of a
/// block-paged layout (see `docs/spec/layouts/block-paged.md § Additional Descriptor Fields`).
///
/// # Examples
///
/// ```
/// use hurray_core::layout::KvRole;
///
/// assert_eq!(KvRole::Key.wire_byte(), 0x00);
/// assert_eq!(KvRole::Value.wire_byte(), 0x01);
/// assert_eq!(KvRole::Fused.wire_byte(), 0x02);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum KvRole {
    /// Key tensor (`kv_role = 0x00`).
    Key,
    /// Value tensor (`kv_role = 0x01`).
    Value,
    /// Fused or non-KV generic tensor (`kv_role = 0x02`).
    Fused,
}

impl KvRole {
    /// Returns the wire byte for this role.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::layout::KvRole;
    ///
    /// assert_eq!(KvRole::Key.wire_byte(), 0x00);
    /// assert_eq!(KvRole::Value.wire_byte(), 0x01);
    /// assert_eq!(KvRole::Fused.wire_byte(), 0x02);
    /// ```
    #[inline]
    pub fn wire_byte(self) -> u8 {
        match self {
            Self::Key => 0x00,
            Self::Value => 0x01,
            Self::Fused => 0x02,
        }
    }

    /// Constructs a [`KvRole`] from its wire byte.
    ///
    /// Returns `None` for unrecognized values (future spec extensions).
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::layout::KvRole;
    ///
    /// assert_eq!(KvRole::from_wire(0x00), Some(KvRole::Key));
    /// assert_eq!(KvRole::from_wire(0x03), None);
    /// ```
    #[inline]
    pub fn from_wire(byte: u8) -> Option<Self> {
        match byte {
            0x00 => Some(Self::Key),
            0x01 => Some(Self::Value),
            0x02 => Some(Self::Fused),
            _ => None,
        }
    }
}

/// Element type for the `block_table` and `seq_ptr` index buffers.
///
/// Both buffers share the same index type, selected by `block_table_index_type`
/// in the block-paged descriptor fields. `U32` addresses up to ~4 billion pages;
/// `U64` is required for larger pools.
///
/// See `docs/spec/layouts/block-paged.md § Additional Descriptor Fields`.
///
/// # Examples
///
/// ```
/// use hurray_core::layout::BlockTableIndexType;
///
/// assert_eq!(BlockTableIndexType::U32.wire_byte(), 0x00);
/// assert_eq!(BlockTableIndexType::U64.wire_byte(), 0x01);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BlockTableIndexType {
    /// 32-bit unsigned index (`block_table_index_type = 0x00`). Default.
    U32,
    /// 64-bit unsigned index (`block_table_index_type = 0x01`).
    U64,
}

impl BlockTableIndexType {
    /// Returns the wire byte for this index type.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::layout::BlockTableIndexType;
    ///
    /// assert_eq!(BlockTableIndexType::U32.wire_byte(), 0x00);
    /// assert_eq!(BlockTableIndexType::U64.wire_byte(), 0x01);
    /// ```
    #[inline]
    pub fn wire_byte(self) -> u8 {
        match self {
            Self::U32 => 0x00,
            Self::U64 => 0x01,
        }
    }

    /// Constructs a [`BlockTableIndexType`] from its wire byte.
    ///
    /// Returns `None` for unrecognized values (future spec extensions).
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::layout::BlockTableIndexType;
    ///
    /// assert_eq!(BlockTableIndexType::from_wire(0x00), Some(BlockTableIndexType::U32));
    /// assert_eq!(BlockTableIndexType::from_wire(0x02), None);
    /// ```
    #[inline]
    pub fn from_wire(byte: u8) -> Option<Self> {
        match byte {
            0x00 => Some(Self::U32),
            0x01 => Some(Self::U64),
            _ => None,
        }
    }

    /// Returns the size in bytes of a single index element for this type.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::layout::BlockTableIndexType;
    ///
    /// assert_eq!(BlockTableIndexType::U32.element_bytes(), 4);
    /// assert_eq!(BlockTableIndexType::U64.element_bytes(), 8);
    /// ```
    #[inline]
    pub fn element_bytes(self) -> usize {
        match self {
            Self::U32 => 4,
            Self::U64 => 8,
        }
    }
}

/// The wire sentinel for `layer_index` meaning "not layer-scoped".
///
/// When `layer_index` is `0xFFFFFFFF` on the wire the field encodes
/// [`None`] in Rust; any other value encodes `Some(n)`.
pub(crate) const LAYER_INDEX_NONE: u32 = 0xFFFF_FFFF;

/// Descriptor for the block-paged indirect layout.
///
/// Block-paged stores a KV-cache tensor whose **paged axis** is divided into
/// fixed-size pages drawn from a shared **page pool**, with a **block table**
/// mapping each logical page position to a physical page ID. It is the
/// interchange form of a PagedAttention KV cache.
///
/// This layout is **defined only for rank-3 tensors** in this version of the
/// specification: `[total_tokens, num_heads, head_dim]`.
///
/// Three buffers are always required:
///
/// | Buffer | Name | Description |
/// |--------|------|-------------|
/// | 0 | `page_pool` | Flat pool of fixed-size pages. |
/// | 1 | `block_table` | Concatenated per-sequence page-ID lists. |
/// | 2 | `seq_ptr` | CSR-style offset array into `block_table`. |
///
/// When the tensor carries quantization parameters, additional buffers appear
/// at indices 3 and above per `docs/spec/quantization.md § Buffer Table Placement Rules`.
///
/// See `docs/spec/layouts/block-paged.md` for the full normative definition.
///
/// # Examples
///
/// ```
/// use hurray_core::layout::{BlockPagedLayout, BlockTableIndexType, KvRole, LayoutDescriptor};
///
/// let layout = BlockPagedLayout::new(16, 128, 0, 4, KvRole::Key, Some(3), BlockTableIndexType::U32);
/// assert_eq!(layout.page_size, 16);
/// assert_eq!(layout.num_pages, 128);
/// assert_eq!(layout.num_seqs, 4);
/// assert_eq!(layout.layer_index, Some(3));
///
/// let desc = LayoutDescriptor::BlockPaged(layout);
/// assert_eq!(desc.tag(), 0x0A);
/// assert_eq!(desc.buffer_count().map(|n| n.get()), Some(3));
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct BlockPagedLayout {
    /// Tokens per page. MUST be >= 1.
    ///
    /// Common values are 16 and 32 (matching vLLM's default `block_size`).
    pub page_size: u32,

    /// Number of physical pages in `page_pool`.
    pub num_pages: u64,

    /// The axis subdivided into pages. MUST be 0 in this spec version.
    ///
    /// Kept as a field rather than a constant so that the wire format remains
    /// forward-compatible if a future spec version adds non-zero paged axes.
    pub paged_axis: u32,

    /// Number of sequences in the batch. MAY be 0 for an empty batch.
    pub num_seqs: u32,

    /// KV-cache role for this tensor (key, value, or fused/generic).
    pub kv_role: KvRole,

    /// Transformer layer index, or `None` if the tensor is not layer-scoped.
    ///
    /// Wire value `0xFFFFFFFF` maps to `None`; all other values map to `Some(n)`.
    pub layer_index: Option<u32>,

    /// Element type for both the `block_table` (buffer 1) and `seq_ptr` (buffer 2).
    ///
    /// `U32` is the default and addresses up to 4 billion pages.
    /// `U64` is required for larger pools.
    pub block_table_index_type: BlockTableIndexType,
}

impl BlockPagedLayout {
    /// Creates a new [`BlockPagedLayout`].
    ///
    /// # Arguments
    ///
    /// - `page_size` — tokens per page (MUST be validated >= 1 later via `validate_against_shape`).
    /// - `num_pages` — number of physical pages in the pool.
    /// - `paged_axis` — the axis subdivided into pages (MUST be 0 in this version).
    /// - `num_seqs` — number of sequences in the batch.
    /// - `kv_role` — KV-cache role for this tensor.
    /// - `layer_index` — transformer layer index (`None` = not layer-scoped).
    /// - `block_table_index_type` — element type for `block_table` and `seq_ptr` buffers.
    ///
    /// This constructor does not validate `page_size >= 1` or `paged_axis == 0` because
    /// the tensor shape is not available at construction time.  Call
    /// [`crate::layout::LayoutDescriptor::validate_against_shape`] to perform all invariant checks
    /// once the shape is known.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::layout::{BlockPagedLayout, BlockTableIndexType, KvRole};
    ///
    /// // Layer-3 key cache: page_size=16, 64 pages, 2 sequences, uint32 indices.
    /// let layout = BlockPagedLayout::new(
    ///     16, 64, 0, 2,
    ///     KvRole::Key,
    ///     Some(3),
    ///     BlockTableIndexType::U32,
    /// );
    /// assert_eq!(layout.page_size, 16);
    /// assert_eq!(layout.layer_index, Some(3));
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        page_size: u32,
        num_pages: u64,
        paged_axis: u32,
        num_seqs: u32,
        kv_role: KvRole,
        layer_index: Option<u32>,
        block_table_index_type: BlockTableIndexType,
    ) -> Self {
        Self {
            page_size,
            num_pages,
            paged_axis,
            num_seqs,
            kv_role,
            layer_index,
            block_table_index_type,
        }
    }

    /// Validates that a quantization scheme is compatible with this block-paged layout.
    ///
    /// Per `docs/spec/layouts/block-paged.md § Paged-Axis Quantization Parameters`:
    ///
    /// - **Per-tensor affine** (`scheme_tag = 0x01`): carries no buffer and no axis;
    ///   composes unchanged, always `Ok(())`.
    /// - **Per-channel affine** (`scheme_tag = 0x02`): MUST NOT declare axis 0 (the
    ///   paged axis) — it has no paged-axis block index for the paging to resolve.
    ///   `quant_axis` MUST be 1 (`num_heads`) or 2 (`head_dim`).
    /// - **The block-structured schemes** — per-block affine (`0x03`), NF4 (`0x04`),
    ///   MXFP (`0x05`) — MUST declare `quant_axis = 0` and `quant_block_size` MUST equal
    ///   `page_size`. MXFP additionally MUST be rejected on an empty pool
    ///   (`num_pages = 0`): MXFP requires the quantized extent to be a *positive*
    ///   multiple of `block_size`, and the substituted extent
    ///   `pool_extent = num_pages * page_size` is `0` in that case.
    /// - Unrecognized scheme tags: not validated here; returns `Ok(())`. Unknown-tag
    ///   rejection is `quantization.md`'s concern, not this layout's.
    ///
    /// Call this at the typed-quantization layer once you have a decoded
    /// [`crate::QuantizationDescriptor`]. The raw-bytes descriptor layer cannot
    /// perform this check.
    ///
    /// # Arguments
    ///
    /// - `scheme_tag` — the `scheme_tag` byte from the quantization descriptor header.
    /// - `quant_axis` — the `axis` field from the quantization descriptor (relevant for
    ///   per-channel and the block-structured schemes).
    /// - `quant_block_size` — the `block_size` field from the block-structured scheme's
    ///   descriptor (ignored for per-tensor and per-channel).
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::InvalidQuantization`] if the scheme/layout combination
    /// violates the spec rules above.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::layout::{BlockPagedLayout, BlockTableIndexType, KvRole};
    ///
    /// let layout = BlockPagedLayout::new(16, 64, 0, 2, KvRole::Key, Some(0), BlockTableIndexType::U32);
    ///
    /// // Per-tensor (0x01) is always valid.
    /// assert!(layout.validate_quantization_compatibility(0x01, 0, 0).is_ok());
    ///
    /// // Per-channel on axis 1 (num_heads) is valid.
    /// assert!(layout.validate_quantization_compatibility(0x02, 1, 0).is_ok());
    ///
    /// // Per-channel on axis 0 (paged axis) is forbidden.
    /// assert!(layout.validate_quantization_compatibility(0x02, 0, 0).is_err());
    ///
    /// // Per-block-affine with axis=0 and block_size==page_size is valid.
    /// assert!(layout.validate_quantization_compatibility(0x03, 0, 16).is_ok());
    ///
    /// // Per-block-affine with block_size != page_size is forbidden.
    /// assert!(layout.validate_quantization_compatibility(0x03, 0, 32).is_err());
    ///
    /// // NF4 (0x04) off the paged axis is forbidden; on axis 0 with block_size ==
    /// // page_size it is valid.
    /// assert!(layout.validate_quantization_compatibility(0x04, 1, 16).is_err());
    /// assert!(layout.validate_quantization_compatibility(0x04, 0, 16).is_ok());
    ///
    /// // MXFP (0x05) follows the same axis/block_size rule as NF4 and per-block-affine.
    /// assert!(layout.validate_quantization_compatibility(0x05, 1, 16).is_err());
    /// assert!(layout.validate_quantization_compatibility(0x05, 0, 16).is_ok());
    ///
    /// // MXFP on an empty pool (num_pages = 0) is rejected even on axis 0: pool_extent
    /// // would be 0, which is not a positive multiple of block_size.
    /// let empty_pool = BlockPagedLayout::new(16, 0, 0, 0, KvRole::Key, Some(0), BlockTableIndexType::U32);
    /// assert!(empty_pool.validate_quantization_compatibility(0x05, 0, 16).is_err());
    /// ```
    pub fn validate_quantization_compatibility(
        &self,
        scheme_tag: u8,
        quant_axis: u32,
        quant_block_size: u32,
    ) -> crate::Result<()> {
        const SCHEME_PER_CHANNEL: u8 = 0x02;
        const SCHEME_PER_BLOCK_AFFINE: u8 = 0x03;
        const SCHEME_NF4: u8 = 0x04;
        const SCHEME_MXFP: u8 = 0x05;

        match scheme_tag {
            SCHEME_PER_CHANNEL => {
                // Per-channel MUST NOT be applied to the paged axis (axis 0).
                // axis 1 (num_heads) and axis 2 (head_dim) are permitted.
                if quant_axis == 0 {
                    return Err(crate::Error::InvalidQuantization(
                        "block-paged: per-channel quantization (scheme 0x02) MUST NOT be applied \
                         to the paged axis (axis 0); use axis 1 (num_heads) or axis 2 (head_dim)"
                            .to_string(),
                    ));
                }
            }
            SCHEME_PER_BLOCK_AFFINE => {
                self.validate_block_structured_paged_axis(
                    "per-block-affine (scheme 0x03)",
                    quant_axis,
                    quant_block_size,
                )?;
            }
            SCHEME_NF4 => {
                self.validate_block_structured_paged_axis(
                    "NF4 (scheme 0x04)",
                    quant_axis,
                    quant_block_size,
                )?;
            }
            SCHEME_MXFP => {
                self.validate_block_structured_paged_axis(
                    "MXFP (scheme 0x05)",
                    quant_axis,
                    quant_block_size,
                )?;
                // MXFP additionally requires a positive quantized extent; an empty pool
                // substitutes pool_extent = 0, which is not a positive multiple of block_size.
                if self.num_pages == 0 {
                    return Err(crate::Error::InvalidQuantization(
                        "block-paged: MXFP (scheme 0x05) requires a positive quantized extent; \
                         num_pages = 0 substitutes pool_extent = 0"
                            .to_string(),
                    ));
                }
            }
            // Per-tensor (0x01) and unrecognized scheme tags compose without paged-layout
            // constraints; unknown-tag rejection belongs to quantization.md, not here.
            _ => {}
        }
        Ok(())
    }

    /// Checks the paged-axis constraint shared by every block-structured scheme:
    /// `axis` MUST be 0 and `block_size` MUST equal `page_size`.
    ///
    /// WHY one helper for three call sites rather than the rule restated per scheme:
    /// the constraint comes from the layout's indirection (resolving a block index
    /// through `block_table`), not from any scheme's own arithmetic, so per-block
    /// affine, NF4 and MXFP share it verbatim. `label` is supplied by each caller's
    /// own match arm rather than looked up from `scheme_tag` a second time, so the
    /// tag-to-label mapping has exactly one home — the match in
    /// [`Self::validate_quantization_compatibility`] — rather than two.
    fn validate_block_structured_paged_axis(
        &self,
        label: &'static str,
        quant_axis: u32,
        quant_block_size: u32,
    ) -> crate::Result<()> {
        // axis MUST be 0 (the paged / token axis).
        if quant_axis != 0 {
            return Err(crate::Error::InvalidQuantization(format!(
                "block-paged: {label} requires axis = 0, got axis = {quant_axis}"
            )));
        }
        // block_size MUST equal page_size so parameter groups align with pages.
        if quant_block_size != self.page_size {
            return Err(crate::Error::InvalidQuantization(format!(
                "block-paged: {label} requires block_size == page_size ({}), got \
                 block_size = {}",
                self.page_size, quant_block_size
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::LayoutDescriptor;
    use std::num::NonZeroU8;

    // ── KvRole wire mapping ───────────────────────────────────────────────────

    /// Spec §block-paged.md §Additional Descriptor Fields: kv_role wire bytes.
    #[test]
    fn kv_role_wire_byte_key_is_0x00() {
        assert_eq!(KvRole::Key.wire_byte(), 0x00);
    }

    #[test]
    fn kv_role_wire_byte_value_is_0x01() {
        assert_eq!(KvRole::Value.wire_byte(), 0x01);
    }

    #[test]
    fn kv_role_wire_byte_fused_is_0x02() {
        assert_eq!(KvRole::Fused.wire_byte(), 0x02);
    }

    #[test]
    fn kv_role_from_wire_round_trips_all_variants() {
        for variant in [KvRole::Key, KvRole::Value, KvRole::Fused] {
            let byte = variant.wire_byte();
            let decoded = KvRole::from_wire(byte);
            assert_eq!(
                decoded,
                Some(variant),
                "KvRole::from_wire(0x{byte:02X}) should return {variant:?}"
            );
        }
    }

    #[test]
    fn kv_role_from_wire_rejects_0x03() {
        assert_eq!(KvRole::from_wire(0x03), None);
    }

    #[test]
    fn kv_role_from_wire_rejects_0xff() {
        assert_eq!(KvRole::from_wire(0xFF), None);
    }

    // ── BlockTableIndexType wire mapping ──────────────────────────────────────

    /// Spec §block-paged.md §Additional Descriptor Fields: block_table_index_type wire bytes.
    #[test]
    fn block_table_index_type_wire_byte_u32_is_0x00() {
        assert_eq!(BlockTableIndexType::U32.wire_byte(), 0x00);
    }

    #[test]
    fn block_table_index_type_wire_byte_u64_is_0x01() {
        assert_eq!(BlockTableIndexType::U64.wire_byte(), 0x01);
    }

    #[test]
    fn block_table_index_type_from_wire_round_trips_all_variants() {
        for variant in [BlockTableIndexType::U32, BlockTableIndexType::U64] {
            let byte = variant.wire_byte();
            let decoded = BlockTableIndexType::from_wire(byte);
            assert_eq!(
                decoded,
                Some(variant),
                "BlockTableIndexType::from_wire(0x{byte:02X}) should return {variant:?}"
            );
        }
    }

    #[test]
    fn block_table_index_type_from_wire_rejects_0x02() {
        assert_eq!(BlockTableIndexType::from_wire(0x02), None);
    }

    #[test]
    fn block_table_index_type_from_wire_rejects_0xff() {
        assert_eq!(BlockTableIndexType::from_wire(0xFF), None);
    }

    #[test]
    fn block_table_index_type_element_bytes_u32_is_4() {
        assert_eq!(BlockTableIndexType::U32.element_bytes(), 4);
    }

    #[test]
    fn block_table_index_type_element_bytes_u64_is_8() {
        assert_eq!(BlockTableIndexType::U64.element_bytes(), 8);
    }

    // ── layer_index sentinel ─────────────────────────────────────────────────

    /// Spec §block-paged.md §Additional Descriptor Fields:
    /// wire value 0xFFFFFFFF encodes None; any other value encodes Some(n).
    #[test]
    fn layer_index_none_sentinel_value_is_0xffffffff() {
        assert_eq!(LAYER_INDEX_NONE, 0xFFFF_FFFF);
    }

    #[test]
    fn layer_index_some_zero_is_distinct_from_none() {
        // Some(0) must differ from None (0xFFFFFFFF sentinel).
        let layout_none =
            BlockPagedLayout::new(16, 64, 0, 2, KvRole::Key, None, BlockTableIndexType::U32);
        let layout_some_zero =
            BlockPagedLayout::new(16, 64, 0, 2, KvRole::Key, Some(0), BlockTableIndexType::U32);
        assert_ne!(layout_none, layout_some_zero);
        assert_eq!(layout_none.layer_index, None);
        assert_eq!(layout_some_zero.layer_index, Some(0));
    }

    #[test]
    fn layer_index_some_large_value_stored_correctly() {
        let n = 0xFFFF_FFFE_u32; // one below sentinel
        let layout =
            BlockPagedLayout::new(16, 64, 0, 2, KvRole::Key, Some(n), BlockTableIndexType::U32);
        assert_eq!(layout.layer_index, Some(n));
    }

    // ── BlockPagedLayout tag and buffer count ─────────────────────────────────

    /// Spec §block-paged.md: layout tag MUST be 0x0A.
    #[test]
    fn block_paged_layout_tag_is_0x0a() {
        let layout =
            BlockPagedLayout::new(16, 64, 0, 2, KvRole::Key, Some(0), BlockTableIndexType::U32);
        let desc = LayoutDescriptor::BlockPaged(layout);
        assert_eq!(desc.tag(), 0x0A);
    }

    /// Spec §block-paged.md §Buffer Table: buffer_count MUST be 3.
    #[test]
    fn block_paged_buffer_count_is_3() {
        let layout =
            BlockPagedLayout::new(16, 64, 0, 2, KvRole::Key, Some(0), BlockTableIndexType::U32);
        let desc = LayoutDescriptor::BlockPaged(layout);
        assert_eq!(desc.buffer_count(), NonZeroU8::new(3));
    }

    // ── Quantization compatibility ────────────────────────────────────────────

    /// Spec §block-paged.md §Quantization Compatibility: per-tensor (0x01) is always valid.
    #[test]
    fn quant_compat_per_tensor_always_accepted() {
        let layout =
            BlockPagedLayout::new(16, 64, 0, 2, KvRole::Key, Some(0), BlockTableIndexType::U32);
        // axis and block_size are irrelevant for per-tensor; any values pass.
        assert!(layout
            .validate_quantization_compatibility(0x01, 0, 0)
            .is_ok());
        assert!(layout
            .validate_quantization_compatibility(0x01, 99, 999)
            .is_ok());
    }

    /// Spec §block-paged.md §Quantization Compatibility: per-channel on axis 0 (paged axis) is forbidden.
    #[test]
    fn quant_compat_per_channel_on_axis_0_rejected() {
        let layout =
            BlockPagedLayout::new(16, 64, 0, 2, KvRole::Key, Some(0), BlockTableIndexType::U32);
        let result = layout.validate_quantization_compatibility(0x02, 0, 0);
        assert!(result.is_err(), "per-channel on axis 0 must be rejected");
        assert!(matches!(result, Err(crate::Error::InvalidQuantization(_))));
    }

    /// Spec §block-paged.md §Quantization Compatibility: per-channel on axis 1 (num_heads) is valid.
    #[test]
    fn quant_compat_per_channel_on_axis_1_accepted() {
        let layout =
            BlockPagedLayout::new(16, 64, 0, 2, KvRole::Key, Some(0), BlockTableIndexType::U32);
        assert!(layout
            .validate_quantization_compatibility(0x02, 1, 0)
            .is_ok());
    }

    /// Spec §block-paged.md §Quantization Compatibility: per-channel on axis 2 (head_dim) is valid.
    #[test]
    fn quant_compat_per_channel_on_axis_2_accepted() {
        let layout =
            BlockPagedLayout::new(16, 64, 0, 2, KvRole::Key, Some(0), BlockTableIndexType::U32);
        assert!(layout
            .validate_quantization_compatibility(0x02, 2, 0)
            .is_ok());
    }

    /// Spec §block-paged.md §Quantization Compatibility: per-block-affine with axis=0 and
    /// block_size == page_size is valid.
    #[test]
    fn quant_compat_per_block_affine_axis_0_block_size_eq_page_size_accepted() {
        let layout =
            BlockPagedLayout::new(16, 64, 0, 2, KvRole::Key, Some(0), BlockTableIndexType::U32);
        assert!(layout
            .validate_quantization_compatibility(0x03, 0, 16)
            .is_ok());
    }

    /// Spec §block-paged.md §Quantization Compatibility: per-block-affine off the
    /// paged axis (axis 1 or 2) is rejected.
    #[test]
    fn quant_compat_per_block_affine_axis_nonzero_rejected() {
        let layout =
            BlockPagedLayout::new(16, 64, 0, 2, KvRole::Key, Some(0), BlockTableIndexType::U32);
        for axis in [1, 2] {
            let result = layout.validate_quantization_compatibility(0x03, axis, 16);
            assert!(
                result.is_err(),
                "per-block-affine on axis {axis} must be rejected"
            );
            assert!(matches!(result, Err(crate::Error::InvalidQuantization(_))));
        }
    }

    /// Spec §block-paged.md §Quantization Compatibility: per-block-affine with
    /// block_size != page_size is rejected.
    #[test]
    fn quant_compat_per_block_affine_block_size_mismatch_rejected() {
        let layout =
            BlockPagedLayout::new(16, 64, 0, 2, KvRole::Key, Some(0), BlockTableIndexType::U32);
        let result = layout.validate_quantization_compatibility(0x03, 0, 32);
        assert!(
            result.is_err(),
            "per-block-affine with block_size=32 != page_size=16 must be rejected"
        );
        assert!(matches!(result, Err(crate::Error::InvalidQuantization(_))));
    }

    /// Spec §block-paged.md §Quantization Compatibility: a scheme tag this layout does
    /// not recognize composes without any layout-level constraint — unknown-tag
    /// rejection is `quantization.md`'s concern (see `QuantizationSchemeTag::from_byte`),
    /// not this method's. `0x06` and `0x3F` are the ends of the Unallocated Tier 1
    /// range and `0x40` is Tier 2 reserved-for-future-assignment
    /// (`quantization.md` §Scheme Tag Allocation); none of the three is `0x03`/`0x04`/
    /// `0x05`, so this test no longer overlaps the block-structured-scheme rule below.
    #[test]
    fn quant_compat_scheme_tag_layout_does_not_recognize_passes() {
        let layout =
            BlockPagedLayout::new(16, 64, 0, 2, KvRole::Key, Some(0), BlockTableIndexType::U32);
        for tag in [0x06, 0x3F, 0x40] {
            assert!(
                layout
                    .validate_quantization_compatibility(tag, 0, 0)
                    .is_ok(),
                "tag 0x{tag:02X} should pass through the layout's own check unconstrained"
            );
        }
    }

    // ── NF4 (0x04) and MXFP (0x05): the block-structured paged-axis rule ───────

    /// Spec §block-paged.md §Paged-Axis Quantization Parameters rule 1.3 / rule 2:
    /// NF4 with axis=0 and block_size == page_size is valid.
    #[test]
    fn quant_compat_nf4_axis_0_block_size_eq_page_size_accepted() {
        let layout =
            BlockPagedLayout::new(16, 64, 0, 2, KvRole::Key, Some(0), BlockTableIndexType::U32);
        assert!(layout
            .validate_quantization_compatibility(0x04, 0, 16)
            .is_ok());
    }

    /// Spec §block-paged.md §Paged-Axis Quantization Parameters rule 1.3: NF4 off the
    /// paged axis (axis 1 or 2) MUST be rejected.
    #[test]
    fn quant_compat_nf4_off_paged_axis_rejected() {
        let layout =
            BlockPagedLayout::new(16, 64, 0, 2, KvRole::Key, Some(0), BlockTableIndexType::U32);
        for axis in [1, 2] {
            let result = layout.validate_quantization_compatibility(0x04, axis, 16);
            assert!(result.is_err(), "NF4 on axis {axis} must be rejected");
            assert!(
                matches!(result, Err(crate::Error::InvalidQuantization(msg)) if msg.contains("NF4"))
            );
        }
    }

    /// Spec §block-paged.md §Paged-Axis Quantization Parameters rule 2: NF4 with
    /// block_size != page_size MUST be rejected even on axis 0.
    #[test]
    fn quant_compat_nf4_block_size_mismatch_rejected() {
        let layout =
            BlockPagedLayout::new(16, 64, 0, 2, KvRole::Key, Some(0), BlockTableIndexType::U32);
        let result = layout.validate_quantization_compatibility(0x04, 0, 32);
        assert!(
            result.is_err(),
            "NF4 with block_size=32 != page_size=16 must be rejected"
        );
        assert!(
            matches!(result, Err(crate::Error::InvalidQuantization(msg)) if msg.contains("NF4"))
        );
    }

    /// Spec §block-paged.md §Paged-Axis Quantization Parameters rule 1.3 / rule 2:
    /// MXFP with axis=0 and block_size == page_size is valid.
    #[test]
    fn quant_compat_mxfp_axis_0_block_size_eq_page_size_accepted() {
        let layout =
            BlockPagedLayout::new(16, 64, 0, 2, KvRole::Key, Some(0), BlockTableIndexType::U32);
        assert!(layout
            .validate_quantization_compatibility(0x05, 0, 16)
            .is_ok());
    }

    /// Spec §block-paged.md §Paged-Axis Quantization Parameters rule 1.3: MXFP off the
    /// paged axis (axis 1 or 2) MUST be rejected.
    #[test]
    fn quant_compat_mxfp_off_paged_axis_rejected() {
        let layout =
            BlockPagedLayout::new(16, 64, 0, 2, KvRole::Key, Some(0), BlockTableIndexType::U32);
        for axis in [1, 2] {
            let result = layout.validate_quantization_compatibility(0x05, axis, 16);
            assert!(result.is_err(), "MXFP on axis {axis} must be rejected");
            assert!(
                matches!(result, Err(crate::Error::InvalidQuantization(msg)) if msg.contains("MXFP"))
            );
        }
    }

    /// Spec §block-paged.md §Paged-Axis Quantization Parameters rule 2: MXFP with
    /// block_size != page_size MUST be rejected even on axis 0.
    #[test]
    fn quant_compat_mxfp_block_size_mismatch_rejected() {
        let layout =
            BlockPagedLayout::new(16, 64, 0, 2, KvRole::Key, Some(0), BlockTableIndexType::U32);
        let result = layout.validate_quantization_compatibility(0x05, 0, 32);
        assert!(
            result.is_err(),
            "MXFP with block_size=32 != page_size=16 must be rejected"
        );
        assert!(
            matches!(result, Err(crate::Error::InvalidQuantization(msg)) if msg.contains("MXFP"))
        );
    }

    /// Spec §block-paged.md §Paged-Axis Quantization Parameters rule 7: MXFP on an
    /// empty pool (num_pages = 0) MUST be rejected even with axis=0 and
    /// block_size == page_size, since pool_extent = num_pages * page_size = 0 is not a
    /// positive multiple of block_size.
    #[test]
    fn quant_compat_mxfp_empty_pool_rejected() {
        let empty_pool =
            BlockPagedLayout::new(16, 0, 0, 0, KvRole::Key, Some(0), BlockTableIndexType::U32);
        let result = empty_pool.validate_quantization_compatibility(0x05, 0, 16);
        assert!(
            result.is_err(),
            "MXFP on an empty pool (num_pages = 0) must be rejected"
        );
        assert!(
            matches!(result, Err(crate::Error::InvalidQuantization(msg)) if msg.contains("MXFP"))
        );
    }

    /// Control for the previous test: the *same* axis/block_size combination that an
    /// empty pool rejects is accepted once num_pages > 0. This is what distinguishes
    /// the empty-pool rule from a blanket refusal of MXFP on block-paged tensors.
    #[test]
    fn quant_compat_mxfp_nonempty_pool_with_same_axis_and_block_size_accepted() {
        let nonempty_pool =
            BlockPagedLayout::new(16, 1, 0, 0, KvRole::Key, Some(0), BlockTableIndexType::U32);
        assert!(nonempty_pool
            .validate_quantization_compatibility(0x05, 0, 16)
            .is_ok());
    }

    /// Spec §block-paged.md §Paged-Axis Quantization Parameters rule 7: the empty-pool
    /// refusal is MXFP's alone, because it derives from MXFP's own requirement that the
    /// quantized extent be a *positive* multiple of `block_size` — a requirement
    /// per-block affine does not have. An empty pool (`num_pages = 0`) with axis = 0
    /// and block_size == page_size MUST still be accepted for per-block affine.
    #[test]
    fn quant_compat_per_block_affine_empty_pool_is_not_rejected() {
        let empty_pool =
            BlockPagedLayout::new(2, 0, 0, 0, KvRole::Key, Some(0), BlockTableIndexType::U32);
        assert!(
            empty_pool
                .validate_quantization_compatibility(0x03, 0, 2)
                .is_ok(),
            "the empty-pool refusal is MXFP's alone; per-block affine has no positive-\
             multiple requirement for it to violate"
        );
    }

    /// Spec §block-paged.md §Paged-Axis Quantization Parameters rule 7: likewise for
    /// NF4 — the empty-pool refusal does not reach it either, for the same reason.
    #[test]
    fn quant_compat_nf4_empty_pool_is_not_rejected() {
        let empty_pool =
            BlockPagedLayout::new(8, 0, 0, 0, KvRole::Key, Some(0), BlockTableIndexType::U32);
        assert!(
            empty_pool
                .validate_quantization_compatibility(0x04, 0, 8)
                .is_ok(),
            "the empty-pool refusal is MXFP's alone; NF4 has no positive-multiple \
             requirement for it to violate"
        );
    }
}
