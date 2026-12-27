//! How wide one element is, and therefore what unit the engine addresses memory in.
//!
//! A whole-byte element is a byte range, so the engine scales a layout's element strides
//! by the element's **byte** width and every address it forms is a byte offset. A packed
//! element is a bit field, so the same engine scales the same strides by the element's
//! **bit** width and every address it forms is a bit offset. Nothing else about the
//! addressing changes — the unit does, and that is the whole of the sub-byte support
//! (ADR-044 § 2: the placement rule itself belongs to `hurray-core`, which states it as
//! [`hurray_core::PackedField`]).
//!
//! The distinction is carried as a type rather than as a bare multiplier so that the two
//! unit conversions a plan needs — a published buffer size and a published `byte_offset` —
//! cannot be reached without it.

use hurray_core::descriptor::ExtensionTypeDescriptor;
use hurray_core::{ElementType, SubByteWidth};

use crate::{Error, Result};

/// One element's width, in the unit the engine will address with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ElementWidth {
    /// A whole-byte element of this many bytes. Addresses are **byte** offsets.
    Bytes(u64),
    /// A packed element of this many bits. Addresses are **bit** offsets.
    Packed(SubByteWidth),
}

impl ElementWidth {
    /// The width of `ty`, consulting `ext` for an extension type.
    ///
    /// # Errors
    ///
    /// [`Error::UnsupportedConversion`] for an extension type with no descriptor — its
    /// `bit_width` is a sentinel, so there is nothing to compute from — and for a declared
    /// width the format has no element of: every sub-byte width is 1, 2, 4 or 6 bits, and
    /// a packed extension type is restricted to 1, 2 or 4
    /// (`metadata.md § Extension Type Section`).
    ///
    /// Neither refusal is reachable through [`plan`][crate::plan]: a `TensorDescriptor`
    /// with an extension tag carries its section or fails to encode, and
    /// `ExtensionTypeDescriptor::new` rejects a width the format does not have. The
    /// function is total regardless — a type whose width is unknown must not fall into the
    /// whole-byte arm by default.
    pub(crate) fn from_type(
        ty: ElementType,
        ext: Option<&ExtensionTypeDescriptor>,
    ) -> Result<Self> {
        let bits = match (ty.bit_width(), ext) {
            // An extension type declares `bit_width = 0` as a sentinel; its own descriptor
            // carries the real width, which is enough to *move* a value even though it is
            // not enough to interpret one (ADR-044 § 14g).
            (0, Some(e)) => e.bit_width,
            (0, None) => {
                return Err(Error::unsupported_element_type(
                    ty,
                    "the element width is unknown without an extension type descriptor",
                ))
            }
            (bits, _) => bits,
        };
        if bits >= 8 {
            if !bits.is_multiple_of(8) {
                return Err(Error::unsupported_element_type(
                    ty,
                    "an element wider than a byte must be a whole number of bytes",
                ));
            }
            return Ok(Self::Bytes(u64::from(bits) / 8));
        }
        SubByteWidth::new(bits).map(Self::Packed).ok_or_else(|| {
            Error::unsupported_element_type(
                ty,
                "the format packs elements of 1, 2, 4 or 6 bits and no other sub-byte width",
            )
        })
    }

    /// Address units per element: the multiplier that turns a layout's element strides and
    /// offset tables into addresses.
    pub(crate) fn scale(self) -> u64 {
        match self {
            Self::Bytes(bytes) => bytes,
            Self::Packed(width) => u64::from(width.bits()),
        }
    }

    /// Address units in one byte: `1` for a whole-byte element type, `8` for a packed
    /// one, whose addresses are bit offsets.
    pub(crate) fn units_per_byte(self) -> u64 {
        match self {
            Self::Bytes(_) => 1,
            Self::Packed(_) => 8,
        }
    }

    /// The bytes `elements` of this width occupy as a **volume moved**, which is not what
    /// a buffer of them has to be ([`ElementWidth::byte_span`]).
    ///
    /// The two differ for the 6-bit pair: one element is 1 byte of volume inside a 3-byte
    /// packing group, and a report of what a run wrote is not a report of what its
    /// destination had to allocate.
    ///
    /// It exists because the obvious expression is wrong in one of the two units. Scaling
    /// the element count by [`ElementWidth::scale`] and dividing by 8 is right for a packed
    /// type, whose scale is a bit count, and divides a *byte* count by 8 for a whole-byte
    /// type — which is how `float32` → `float16` over 16 elements came to report 4 bytes
    /// written where it wrote 32. One method, so the unit is decided once.
    pub(crate) fn volume_bytes(self, elements: u64) -> u64 {
        match self {
            Self::Bytes(bytes) => elements.saturating_mul(bytes),
            Self::Packed(width) => elements.saturating_mul(u64::from(width.bits())).div_ceil(8),
        }
    }

    /// The packed width, or `None` for a whole-byte element.
    pub(crate) fn packed(self) -> Option<SubByteWidth> {
        match self {
            Self::Bytes(_) => None,
            Self::Packed(width) => Some(width),
        }
    }

    /// The number of bytes a span of `units` address units occupies, measured **from a
    /// tensor's base**.
    ///
    /// For a packed type this is the type's own buffer rule, which rounds up to whole
    /// packing groups — one byte for the power-of-two widths, three bytes per four
    /// elements for the 6-bit pair. The rule itself is
    /// [`SubByteWidth::span_bytes`][hurray_core::SubByteWidth::span_bytes]: this crate
    /// decides nothing about packing, it only asks (ADR-044 § 2).
    ///
    /// Measured from the base, because the group structure is relative to a tensor's
    /// `byte_offset`: element `4k` of a 6-bit tensor begins at byte `byte_offset + 3k`, so
    /// a base of 8 bits does not shift the groups, it moves them.
    pub(crate) fn byte_span(self, units: u64) -> u64 {
        match self {
            Self::Bytes(_) => units,
            Self::Packed(width) => width.span_bytes(units),
        }
    }

    /// The `byte_offset` a base address of `units` denotes.
    ///
    /// Exact in both units: a whole-byte base already is a byte offset, and a packed base
    /// is a multiple of 8 bits because `memory-layout.md § byte_offset` requires a
    /// sub-byte tensor's `byte_offset` to point at a byte boundary — which is what
    /// `destination_geometry` rounds a packed destination's base up to, and what a
    /// source's declared `byte_offset` is by construction.
    pub(crate) fn byte_offset(self, units: u64) -> u64 {
        match self {
            Self::Bytes(_) => units,
            Self::Packed(_) => {
                debug_assert!(
                    units.is_multiple_of(8),
                    "a packed base of {units} bits is not a byte boundary"
                );
                units / 8
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use hurray_core::buffer_size_bytes;

    use super::*;

    fn ext(bit_width: u32, packing_factor: u8) -> ExtensionTypeDescriptor {
        ExtensionTypeDescriptor::new(
            bit_width,
            packing_factor,
            false,
            false,
            0,
            0,
            0,
            0,
            false,
            false,
        )
        .expect("a valid extension type descriptor")
    }

    #[test]
    fn a_whole_byte_type_addresses_bytes() {
        let width = ElementWidth::from_type(ElementType::Float32, None).expect("supported");
        assert_eq!(width, ElementWidth::Bytes(4));
        assert_eq!(width.scale(), 4);
        assert_eq!(width.packed(), None);
        assert_eq!(width.byte_span(40), 40);
    }

    #[test]
    fn a_packed_type_addresses_bits() {
        for (ty, bits) in [
            (ElementType::Bool, 1u32),
            (ElementType::Int2, 2),
            (ElementType::Uint4, 4),
            (ElementType::Float4E2M1, 4),
            (ElementType::Float6E3M2, 6),
        ] {
            let width = ElementWidth::from_type(ty, None).expect("supported");
            assert_eq!(width.scale(), u64::from(bits), "{ty:?}");
            assert_eq!(width.packed().map(SubByteWidth::bits), Some(bits), "{ty:?}");
        }
    }

    #[test]
    fn an_extension_type_takes_its_width_from_its_descriptor() {
        let whole = ext(16, 1);
        assert_eq!(
            ElementWidth::from_type(ElementType::Extension(0xF0), Some(&whole)).expect("supported"),
            ElementWidth::Bytes(2)
        );
        let packed = ext(4, 2);
        assert_eq!(
            ElementWidth::from_type(ElementType::Extension(0xF0), Some(&packed))
                .expect("supported")
                .scale(),
            4
        );
    }

    #[test]
    fn an_extension_type_without_a_descriptor_is_refused() {
        let error = ElementWidth::from_type(ElementType::Extension(0xF1), None)
            .expect_err("no width to compute from");
        assert!(
            error.to_string().contains("extension type descriptor"),
            "{error}"
        );
    }

    /// The published size of a packed buffer must be the specification's own formula.
    /// `byte_span` works from a bit span and `buffer_size_bytes` from an element count;
    /// for a contiguous tensor they describe the same buffer.
    #[test]
    fn a_published_packed_size_is_the_specifications_buffer_size() {
        for ty in [
            ElementType::Bool,
            ElementType::Int2,
            ElementType::Int4,
            ElementType::Float6E2M3,
        ] {
            let width = ElementWidth::from_type(ty, None).expect("supported");
            for elements in 0..40u64 {
                assert_eq!(
                    width.byte_span(elements * width.scale()),
                    buffer_size_bytes(ty, elements),
                    "{ty:?} × {elements}"
                );
            }
        }
    }

    #[test]
    fn a_packed_base_is_a_byte_boundary() {
        let width = ElementWidth::from_type(ElementType::Int4, None).expect("supported");
        assert_eq!(width.byte_offset(24), 3);
    }
}
