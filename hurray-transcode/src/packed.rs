//! Moving one packed element.
//!
//! A packed element is a bit field, so a move is an extraction and an insertion rather
//! than a copy. Where the field lives is not decided here — [`hurray_core::PackedField`]
//! states that, once, for the whole format (ADR-044 § 2). What is here is the byte
//! shuffling that reads and writes it, and one property worth naming: **a byte outside
//! the field is never read and never written**. A 6-bit element may straddle two bytes but
//! does not always, so touching the second byte unconditionally would read past the end of
//! a minimally sized buffer whenever the last element happens to end on its final byte.

use hurray_core::{PackedField, SubByteWidth};

use crate::dest::DestinationBytes;

/// Reads the `width`-bit element whose field begins `bit` bits into `src`.
///
/// The value is the element's raw bit pattern, right-aligned. Nothing interprets it: a
/// layout conversion moves an encoding, so a `float4_e2m1` negative zero or a subnormal
/// arrives exactly as it left, uncanonicalised.
#[inline]
pub(crate) fn read(src: &[u8], bit: u64, width: SubByteWidth) -> u8 {
    let field = PackedField::at_bit(bit, width);
    let byte = field.byte() as usize;
    let low = (src[byte] & field.low_mask()) >> field.shift();
    if field.high_bits() == 0 {
        return low;
    }
    low | ((src[byte + 1] & field.high_mask()) << field.low_bits())
}

/// Writes the low `width` bits of `value` into the element whose field begins `bit` bits
/// into `dst`, leaving every other bit of the bytes it touches as it was.
#[inline]
pub(crate) fn write<D: DestinationBytes>(dst: &mut D, bit: u64, width: SubByteWidth, value: u8) {
    let field = PackedField::at_bit(bit, width);
    let byte = field.byte() as usize;
    dst.patch_at(
        byte,
        field.low_mask(),
        (value << field.shift()) & field.low_mask(),
    );
    if field.high_bits() != 0 {
        dst.patch_at(
            byte + 1,
            field.high_mask(),
            (value >> field.low_bits()) & field.high_mask(),
        );
    }
}

/// Clears the bits from `stored_end` to `padded_end`, the tail of a packed buffer that no
/// stored element occupies.
///
/// `element-types.md` requires it: the high nibble of the final byte of an odd-length
/// 4-bit buffer MUST be `0x0`, and so MUST the unused high-order bits of a partial 6-bit
/// group — which is up to 18 bits, so the tail is not always inside one byte.
///
/// Both bounds come from the destination's **physical storage extent**: `stored_end` is
/// one past the last bit any stored element occupies, padding elements of a tiled or
/// Morton layout included, and `padded_end` is one past the last bit of the buffer the
/// plan published. Neither is the last element the run happened to visit — what makes a
/// bit unused is that the published buffer has no element there, not that this conversion
/// did not write it. Padding *elements* are left exactly as the caller allocated them
/// (`tiled.md § Boundary Padding`), and no byte at or beyond `padded_end / 8` is touched,
/// however much larger the caller's buffer is.
#[inline]
pub(crate) fn clear_tail<D: DestinationBytes>(dst: &mut D, stored_end: u64, padded_end: u64) {
    debug_assert!(
        stored_end <= padded_end,
        "a stored element lies outside the buffer"
    );
    if stored_end >= padded_end {
        return;
    }
    let mut bit = stored_end;
    // The first byte of the tail may be shared with the last stored element, so it is
    // patched rather than overwritten.
    let phase = (bit % 8) as u32;
    if phase != 0 {
        let byte = (bit / 8) as usize;
        let end_of_byte = bit - u64::from(phase) + 8;
        let upto = end_of_byte.min(padded_end);
        let bits = (upto - bit) as u32;
        // The `bits` bits above `phase`: a tail that ends mid-byte leaves the rest alone,
        // which a 6-bit group's 18-bit tail does at neither end.
        let mask = (u8::MAX >> (8 - bits)) << phase;
        dst.patch_at(byte, mask, 0);
        bit = upto;
    }
    // Whole bytes beyond it belong to no element at all.
    while bit + 8 <= padded_end {
        dst.patch_at((bit / 8) as usize, u8::MAX, 0);
        bit += 8;
    }
    debug_assert_eq!(bit, padded_end, "a packed buffer ends on a byte boundary");
}
