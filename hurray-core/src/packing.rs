//! Where a packed element's bits live.
//!
//! A sub-byte element type stores several elements per byte, so an element is a bit field
//! rather than a byte range. This module states that placement once, for every packed
//! width the format has, so that no consumer re-derives it:
//!
//! > The element at linear element offset `e` of a `B`-bit buffer whose element `0` begins
//! > at byte `byte_offset` occupies bits `[8 × byte_offset + e × B, … + B)` of the buffer
//! > read as an **LSB-first** bit stream — least significant bit of each byte first,
//! > bytes in ascending order.
//!
//! That one rule covers both forms the specification states:
//!
//! - For `B ∈ {1, 2, 4}` (`bool`, `int2`/`uint2`, `int4`/`uint4`/`float4_e2m1`, and every
//!   packed extension type) it reduces to `memory-layout.md § Sub-Byte Types`: byte
//!   `byte_offset + ⌊e / P⌋` and bit `(e mod P) × B` with `P = 8 / B`.
//! - For `B = 6` (`float6_e2m3`, `float6_e3m2`) it reproduces
//!   `element-types.md § 6-bit packing`'s group table — four elements in three bytes —
//!   because element `4g + p` of that table occupies bits `[6p, 6p + 6)` of the group's
//!   three bytes, and the group itself starts at bit `24g`. The model
//!   `memory-layout.md § Sub-Byte Types` forbids for 6-bit types, where `P = 8 / B` is not
//!   an integer, is never used: the stream is addressed in bits, not in elements per byte.

use crate::element_type::ElementType;

/// A packed element width, in bits: one of `1`, `2`, `4`, `6`.
///
/// Constructing one is the check; every other operation on a packed element then needs no
/// case analysis for a width the format does not have. `6` is reachable only through a
/// built-in type: `metadata.md § Extension Type Section` reserves non-power-of-two sub-byte
/// widths to the built-in tag space, so a packed extension type is 1, 2 or 4 bits and its
/// elements never span a byte boundary.
///
/// # Examples
///
/// ```
/// use hurray_core::{ElementType, SubByteWidth};
///
/// assert_eq!(SubByteWidth::of(ElementType::Int4).map(SubByteWidth::bits), Some(4));
/// assert_eq!(SubByteWidth::of(ElementType::Float6E2M3).map(SubByteWidth::bits), Some(6));
///
/// // Whole-byte types are not packed, and no other width exists.
/// assert!(SubByteWidth::of(ElementType::Float32).is_none());
/// assert!(SubByteWidth::new(3).is_none());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
// Serialize derives; Deserialize is written by hand below. A derived one would construct
// the type field-wise and so bypass `new` — the only thing that makes the invariant true —
// and a deserialized width of 0 would then divide by zero in `group`.
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct SubByteWidth(u32);

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for SubByteWidth {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let bits = u32::deserialize(deserializer)?;
        Self::new(bits).ok_or_else(|| {
            serde::de::Error::invalid_value(
                serde::de::Unexpected::Unsigned(u64::from(bits)),
                &"a packed element width of 1, 2, 4 or 6 bits",
            )
        })
    }
}

impl SubByteWidth {
    /// The packed width of `bits`, or `None` if the format has no packed type that wide.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::SubByteWidth;
    ///
    /// assert_eq!(SubByteWidth::new(1).map(SubByteWidth::bits), Some(1));
    /// assert_eq!(SubByteWidth::new(6).map(SubByteWidth::bits), Some(6));
    /// // 8 bits is a whole byte, and 3, 5 and 7 are not packed widths of this format.
    /// assert!(SubByteWidth::new(8).is_none());
    /// assert!(SubByteWidth::new(5).is_none());
    /// ```
    pub fn new(bits: u32) -> Option<Self> {
        matches!(bits, 1 | 2 | 4 | 6).then_some(Self(bits))
    }

    /// The packed width of `ty`, or `None` for a whole-byte or extension type.
    ///
    /// An extension type reports `bit_width == 0` as its sentinel, so its width comes from
    /// its own descriptor through [`SubByteWidth::new`] instead.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::{ElementType, SubByteWidth};
    ///
    /// assert_eq!(SubByteWidth::of(ElementType::Bool).map(SubByteWidth::bits), Some(1));
    /// assert_eq!(SubByteWidth::of(ElementType::Uint2).map(SubByteWidth::bits), Some(2));
    /// assert!(SubByteWidth::of(ElementType::Extension(0xF0)).is_none());
    /// ```
    pub fn of(ty: ElementType) -> Option<Self> {
        Self::new(ty.bit_width())
    }

    /// The width in bits.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::SubByteWidth;
    ///
    /// assert_eq!(SubByteWidth::new(4).map(SubByteWidth::bits), Some(4));
    /// ```
    pub fn bits(self) -> u32 {
        self.0
    }

    /// The packing group: how many elements are stored together, and in how many bytes.
    ///
    /// A power-of-two width packs into one byte at a time, so its group is `8 / B`
    /// elements in 1 byte. The 6-bit types pack four elements into three bytes
    /// (`element-types.md § 6-bit packing`), and that group — not the byte — is the unit
    /// their storage is measured and padded in.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::SubByteWidth;
    ///
    /// let int4 = SubByteWidth::new(4).expect("4 is a packed width");
    /// assert_eq!(int4.group(), (2, 1));
    ///
    /// let float6 = SubByteWidth::new(6).expect("6 is a packed width");
    /// assert_eq!(float6.group(), (4, 3));
    /// ```
    pub fn group(self) -> (u32, u32) {
        match self.0 {
            6 => (4, 3),
            // 1, 2 and 4 all divide a byte, which is then the whole group.
            bits => (8 / bits, 1),
        }
    }

    /// The bytes a span of `bits` bits of this type occupies, rounded up to whole packing
    /// groups.
    ///
    /// This is `element-types.md § Buffer Size Calculation` stated over a span rather than
    /// over an element count, and it agrees with
    /// [`buffer_size_bytes`][crate::buffer_size_bytes] element for element
    /// (`a_span_of_whole_elements_is_the_buffer_size`).
    ///
    /// # A span is rounded up to whole groups, never to a partial one
    ///
    /// `element-types.md § Buffer Size Calculation` gives the size as `⌈N / P⌉ × G` for `P`
    /// elements per group of `G` bytes, so a 6-bit span of one element is 3 bytes and not
    /// 1: an incomplete group is still "the final group of 3 bytes" whose unused high bits
    /// must be zeroed, so the group has to be there. The section used to write that size as
    /// `⌈N × 6 / 8⌉ = ⌈N / 4⌉ × 3`, whose two sides differ whenever `N mod 4` is 1 or 2
    /// (they agree for 0 and, coincidentally, for 3) — a defect this implementation
    /// reported and the specification has since corrected
    /// ([#299](https://github.com/pgillet/hurray/issues/299)). For the
    /// power-of-two widths the group is one byte and both forms agree.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::SubByteWidth;
    ///
    /// let int4 = SubByteWidth::new(4).expect("4 is a packed width");
    /// // Seven int4 elements span 28 bits and occupy 4 bytes.
    /// assert_eq!(int4.span_bytes(28), 4);
    ///
    /// let float6 = SubByteWidth::new(6).expect("6 is a packed width");
    /// // Five 6-bit elements span 30 bits and occupy two whole groups: 6 bytes.
    /// assert_eq!(float6.span_bytes(30), 6);
    /// assert_eq!(float6.span_bytes(0), 0);
    /// ```
    pub fn span_bytes(self, bits: u64) -> u64 {
        let (group_elements, group_bytes) = self.group();
        let group_bits = u64::from(group_elements) * u64::from(self.0);
        bits.div_ceil(group_bits) * u64::from(group_bytes)
    }
}

/// One packed element's bits: which byte they start in, and how they split if they cross
/// into the next one.
///
/// The field is the element's whole storage, so writing [`PackedField::low_mask`] and
/// [`PackedField::high_mask`] and nothing else is what makes a packed write touch one
/// element and leave its byte-mates alone.
///
/// [`PackedField::at_bit`] is the only constructor, which is what makes every accessor
/// here total: a field always holds at least one bit in its own byte and at most five in
/// the next, so neither mask can be built from an out-of-range shift. The parts were
/// public fields in review and are accessors now for exactly that reason — a struct whose
/// fields anyone may set cannot promise anything about them.
///
/// # Examples
///
/// ```
/// use hurray_core::{PackedField, SubByteWidth};
///
/// let int4 = SubByteWidth::new(4).expect("4 is a packed width");
///
/// // int4 element 1 is the high nibble of byte 0.
/// let field = PackedField::at_bit(4, int4);
/// assert_eq!((field.byte(), field.shift()), (0, 4));
/// assert_eq!((field.low_bits(), field.high_bits()), (4, 0));
/// assert_eq!(field.low_mask(), 0xF0);
///
/// // A 6-bit element can straddle two bytes: element 1 is B0[7:6] + B1[3:0].
/// let float6 = SubByteWidth::new(6).expect("6 is a packed width");
/// let field = PackedField::at_bit(6, float6);
/// assert_eq!((field.byte(), field.shift()), (0, 6));
/// assert_eq!((field.low_bits(), field.high_bits()), (2, 4));
/// assert_eq!((field.low_mask(), field.high_mask()), (0xC0, 0x0F));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedField {
    byte: u64,
    shift: u32,
    low_bits: u32,
    high_bits: u32,
}

impl PackedField {
    /// The field at `bit_offset` bits into the buffer, for an element `width` bits wide.
    ///
    /// The bit offset of a packed element is `8 × byte_offset + element_offset × width`
    /// (see this module's documentation), so a caller that knows a tensor's `byte_offset`
    /// and an element's linear offset has it by arithmetic.
    ///
    /// Any `bit_offset` is accepted and split honestly, including one no tensor produces.
    /// That matters for reading the split: a **6-bit** element is the only one that can
    /// cross a byte boundary *at the offsets a tensor's packing produces*, because a
    /// sub-byte `byte_offset` is a byte boundary and 8 is a multiple of 1, 2 and 4 — but
    /// `at_bit(5, four_bit)` is a 3 + 1 split, and that is the right answer for the offset
    /// it was asked about rather than a contradiction of the rule.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::{PackedField, SubByteWidth};
    ///
    /// let bool_ = SubByteWidth::new(1).expect("1 is a packed width");
    /// // bool element 11: byte 1, bit 3.
    /// let field = PackedField::at_bit(11, bool_);
    /// assert_eq!((field.byte(), field.shift(), field.low_bits()), (1, 3, 1));
    /// assert_eq!(field.low_mask(), 0b0000_1000);
    /// ```
    pub fn at_bit(bit_offset: u64, width: SubByteWidth) -> Self {
        Self::split(bit_offset, width.bits())
    }

    /// Index of the byte this element's low bits live in.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::{PackedField, SubByteWidth};
    ///
    /// let bools = SubByteWidth::new(1).expect("1 is a packed width");
    /// assert_eq!(PackedField::at_bit(11, bools).byte(), 1);
    /// ```
    pub fn byte(self) -> u64 {
        self.byte
    }

    /// Bit position of those low bits within that byte, counting from the least
    /// significant bit.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::{PackedField, SubByteWidth};
    ///
    /// let bools = SubByteWidth::new(1).expect("1 is a packed width");
    /// assert_eq!(PackedField::at_bit(11, bools).shift(), 3);
    /// ```
    pub fn shift(self) -> u32 {
        self.shift
    }

    /// How many of the element's bits live in [`PackedField::byte`]. Always at least 1.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::{PackedField, SubByteWidth};
    ///
    /// let float6 = SubByteWidth::new(6).expect("6 is a packed width");
    /// // Element 1 of a 6-bit buffer keeps two bits in byte 0.
    /// assert_eq!(PackedField::at_bit(6, float6).low_bits(), 2);
    /// ```
    pub fn low_bits(self) -> u32 {
        self.low_bits
    }

    /// How many live in the byte after it — zero unless the field crosses a byte boundary.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::{PackedField, SubByteWidth};
    ///
    /// let float6 = SubByteWidth::new(6).expect("6 is a packed width");
    /// assert_eq!(PackedField::at_bit(6, float6).high_bits(), 4);
    /// assert_eq!(PackedField::at_bit(18, float6).high_bits(), 0);
    /// ```
    pub fn high_bits(self) -> u32 {
        self.high_bits
    }

    fn split(bit_offset: u64, bits: u32) -> Self {
        let shift = (bit_offset % 8) as u32;
        // `shift ≤ 7`, so at least one bit always lands in `byte`: `low_bits ≥ 1`.
        let low_bits = bits.min(8 - shift);
        Self {
            byte: bit_offset / 8,
            shift,
            low_bits,
            high_bits: bits - low_bits,
        }
    }

    /// The bits of `byte` that belong to this element.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::{PackedField, SubByteWidth};
    ///
    /// let int2 = SubByteWidth::new(2).expect("2 is a packed width");
    /// // int2 element 2 is bits [5:4] of byte 0.
    /// assert_eq!(PackedField::at_bit(4, int2).low_mask(), 0b0011_0000);
    /// ```
    pub fn low_mask(self) -> u8 {
        // `low_bits ∈ [1, 8]`, so the shift is in range and the mask is non-zero.
        (u8::MAX >> (8 - self.low_bits)) << self.shift
    }

    /// The bits of the *next* byte that belong to this element, `0x00` when the field does
    /// not cross a byte boundary.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::{PackedField, SubByteWidth};
    ///
    /// let float6 = SubByteWidth::new(6).expect("6 is a packed width");
    /// // Element 2 of a 6-bit buffer is B1[7:4] + B2[1:0].
    /// let field = PackedField::at_bit(12, float6);
    /// assert_eq!((field.low_mask(), field.high_mask()), (0xF0, 0x03));
    /// // Element 3 ends on the group boundary and crosses nothing.
    /// assert_eq!(PackedField::at_bit(18, float6).high_mask(), 0x00);
    /// ```
    pub fn high_mask(self) -> u8 {
        if self.high_bits == 0 {
            0
        } else {
            u8::MAX >> (8 - self.high_bits)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_packed_widths_are_the_four_the_format_has() {
        for bits in 0..=16u32 {
            assert_eq!(
                SubByteWidth::new(bits).is_some(),
                matches!(bits, 1 | 2 | 4 | 6),
                "width {bits}"
            );
        }
    }

    #[test]
    fn every_built_in_sub_byte_type_has_a_width() {
        for ty in [
            ElementType::Bool,
            ElementType::Int2,
            ElementType::Uint2,
            ElementType::Int4,
            ElementType::Uint4,
            ElementType::Float4E2M1,
            ElementType::Float6E2M3,
            ElementType::Float6E3M2,
        ] {
            let width = SubByteWidth::of(ty).unwrap_or_else(|| panic!("{ty:?} is packed"));
            assert_eq!(width.bits(), ty.bit_width());
        }
        // The sentinel width of an extension type is not a packed width.
        assert!(SubByteWidth::of(ElementType::Extension(0xF0)).is_none());
    }

    /// `memory-layout.md § Sub-Byte Types`: byte `⌊e / P⌋`, bit `(e mod P) × B`, for the
    /// widths where `P = 8 / B` is an integer. The spec's own formula, independently
    /// evaluated — this is the check that the bit-stream model reduces to it.
    #[test]
    fn the_power_of_two_widths_match_the_specification_formula() {
        for bits in [1u32, 2, 4] {
            let width = SubByteWidth::new(bits).expect("a packed width");
            let packing_factor = 8 / bits;
            for e in 0..64u64 {
                let field = PackedField::at_bit(e * u64::from(bits), width);
                assert_eq!(
                    field.byte(),
                    e / u64::from(packing_factor),
                    "{bits}-bit, e={e}"
                );
                assert_eq!(
                    field.shift(),
                    (e % u64::from(packing_factor)) as u32 * bits,
                    "{bits}-bit, e={e}"
                );
                // A power-of-two width divides the byte, so no field ever spans one.
                assert_eq!(field.high_bits(), 0, "{bits}-bit, e={e}");
                assert_eq!(field.low_bits(), bits, "{bits}-bit, e={e}");
            }
        }
    }

    /// `element-types.md § 6-bit packing`'s group table, transcribed: the four elements of
    /// a group against the bytes and bit ranges the specification names for them. The
    /// table is the independent statement — nothing here computes `6 × e`.
    #[test]
    fn the_six_bit_group_table_is_what_the_stream_produces() {
        let width = SubByteWidth::new(6).expect("6 is a packed width");
        // (element in group, byte of its low bits, mask of those bits, mask in the next byte)
        //  4k+0 → B0[5:0]            4k+1 → B0[7:6] + B1[3:0]
        //  4k+2 → B1[7:4] + B2[1:0]  4k+3 → B2[7:2]
        let table = [
            (0usize, 0u64, 0b0011_1111u8, 0x00u8),
            (1, 0, 0b1100_0000, 0b0000_1111),
            (2, 1, 0b1111_0000, 0b0000_0011),
            (3, 2, 0b1111_1100, 0x00),
        ];
        for group in 0..8u64 {
            for &(p, byte_in_group, low_mask, high_mask) in &table {
                let e = group * 4 + p as u64;
                let field = PackedField::at_bit(e * 6, width);
                assert_eq!(field.byte(), group * 3 + byte_in_group, "element {e}");
                assert_eq!(field.low_mask(), low_mask, "element {e}");
                assert_eq!(field.high_mask(), high_mask, "element {e}");
                assert_eq!(field.low_bits() + field.high_bits(), 6, "element {e}");
            }
        }
    }

    /// A span of whole elements must be the buffer the specification sizes for them.
    #[test]
    fn a_span_of_whole_elements_is_the_buffer_size() {
        for (ty, bits) in [
            (ElementType::Bool, 1u64),
            (ElementType::Int2, 2),
            (ElementType::Int4, 4),
            (ElementType::Float6E2M3, 6),
        ] {
            let width = SubByteWidth::of(ty).expect("a packed type");
            for elements in 0..40u64 {
                assert_eq!(
                    width.span_bytes(elements * bits),
                    crate::buffer_size_bytes(ty, elements),
                    "{ty:?} × {elements}"
                );
            }
        }
    }

    /// `element-types.md § Buffer Size Calculation` is `⌈N / P⌉ × G`, and for the 6-bit
    /// pair the per-element form `⌈N × 6 / 8⌉` is **not** an equivalent expression: it
    /// differs whenever `N mod 4` is 1 or 2, agreeing only for 0 and 3. The section used
    /// to assert the two were equal (#299), so this states the group form independently —
    /// as a group count times three — and asserts the difference is real, which is what
    /// stops the per-element form from being reintroduced as a simplification.
    #[test]
    fn the_six_bit_size_is_the_group_form_for_every_residue() {
        let mut disagreements = 0;
        for n in 0..41u64 {
            // Counted, not computed with the same `div_ceil` the implementation uses:
            // one group begins at every fourth element, and each is three bytes.
            let groups = (0..n).step_by(4).count() as u64;
            let group_form = groups * 3;
            for ty in [ElementType::Float6E2M3, ElementType::Float6E3M2] {
                assert_eq!(crate::buffer_size_bytes(ty, n), group_form, "{ty:?} × {n}");
            }
            // A whole group is present even for one element, which is what the final
            // group's zeroing requirement needs: three bytes, not one.
            let per_element_form = (n * 6).div_ceil(8);
            match n % 4 {
                0 | 3 => assert_eq!(per_element_form, group_form, "N = {n}"),
                _ => {
                    assert!(per_element_form < group_form, "N = {n}");
                    disagreements += 1;
                }
            }
        }
        assert_eq!(disagreements, 20, "two residues of four, over 0..41");
    }

    /// The invariant `SubByteWidth` exists for must survive the wire, not only the
    /// constructor: a derived `Deserialize` would build the type field-wise and let a width
    /// of 0 through, which divides by zero in `group`.
    #[cfg(feature = "serde")]
    #[test]
    fn deserialization_refuses_a_width_the_format_does_not_have() {
        use serde::de::value::{Error, U32Deserializer};
        use serde::de::IntoDeserializer;
        use serde::Deserialize;

        // Deserialized straight from a number, which is what the derive would have done —
        // no serialization format needed to show the check is there.
        for bits in [0u32, 3, 5, 7, 8, 16, u32::MAX] {
            let source: U32Deserializer<Error> = bits.into_deserializer();
            assert!(
                SubByteWidth::deserialize(source).is_err(),
                "width {bits} was accepted"
            );
        }
        for bits in [1u32, 2, 4, 6] {
            let source: U32Deserializer<Error> = bits.into_deserializer();
            let width =
                SubByteWidth::deserialize(source).unwrap_or_else(|e| panic!("width {bits}: {e}"));
            assert_eq!(width.bits(), bits);
        }
    }

    /// `Serialize` derives and `Deserialize` is written by hand, so the two halves are held
    /// against each other through a real format: the wire form is the inner integer, and
    /// what one writes the other reads back.
    #[cfg(feature = "serde")]
    #[test]
    fn a_width_round_trips_through_a_serialization_format() {
        for bits in [1u32, 2, 4, 6] {
            let width = SubByteWidth::new(bits).expect("a packed width");
            let json = serde_json::to_string(&width).expect("serializable");
            assert_eq!(
                json,
                bits.to_string(),
                "the wire form is the integer itself"
            );
            assert_eq!(
                serde_json::from_str::<SubByteWidth>(&json).expect("round trip"),
                width
            );
        }
        // And the validation holds through that format too, not only through a bare
        // number: a width the format does not have is refused on the way in.
        for json in ["0", "3", "5", "7", "8", "4294967295"] {
            assert!(
                serde_json::from_str::<SubByteWidth>(json).is_err(),
                "{json} was accepted"
            );
        }
    }

    /// `at_bit` accepts any offset and splits it honestly. The rule that only a 6-bit
    /// element crosses a byte holds for the offsets a tensor's packing produces — a
    /// multiple of the width, since a sub-byte `byte_offset` is a byte boundary — and this
    /// pins what the function answers outside that set, so the contract is tested rather
    /// than only asserted in prose.
    #[test]
    fn an_unaligned_offset_is_split_rather_than_rejected() {
        let four = SubByteWidth::new(4).expect("4 is a packed width");
        let field = PackedField::at_bit(5, four);
        assert_eq!((field.byte(), field.shift()), (0, 5));
        assert_eq!((field.low_bits(), field.high_bits()), (3, 1));
        assert_eq!(
            (field.low_mask(), field.high_mask()),
            (0b1110_0000, 0b0000_0001)
        );

        // At every offset a tensor can produce — a multiple of the width — a power-of-two
        // width stays inside one byte.
        for bits in [1u32, 2, 4] {
            let width = SubByteWidth::new(bits).expect("a packed width");
            for e in 0..64u64 {
                for byte_offset in 0..4u64 {
                    let field = PackedField::at_bit(byte_offset * 8 + e * u64::from(bits), width);
                    assert_eq!(
                        field.high_bits(),
                        0,
                        "{bits}-bit, e={e}, byte {byte_offset}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_field_covers_exactly_its_own_bits() {
        for bits in [1u32, 2, 4, 6] {
            let width = SubByteWidth::new(bits).expect("a packed width");
            for e in 0..32u64 {
                let field = PackedField::at_bit(e * u64::from(bits), width);
                assert_eq!(
                    field.low_mask().count_ones() + field.high_mask().count_ones(),
                    bits,
                    "{bits}-bit, e={e}"
                );
                assert!(field.low_bits() >= 1, "{bits}-bit, e={e}");
            }
        }
    }
}
