//! Reading a stored element as a value, and writing a value back in another encoding.
//!
//! This is the module ADR-044 § 2 names when it calls this crate the first one that reads
//! payload bytes as **values**: every other module moves an encoding without interpreting
//! it. `hurray-core` keeps the bit *placement* — [`hurray_core::PackedField`] — and this
//! keeps the bit *meaning*.
//!
//! # One format description, every floating-point type
//!
//! A floating-point type is described by four facts — how many exponent bits, how many
//! mantissa bits, whether it has an infinity, whether it has a NaN — and everything else
//! follows: the bias is `2^(exp_bits - 1) - 1` for every format the specification defines,
//! the largest finite value falls out of whether the top exponent field is reserved, and
//! so does the canonical NaN. So there is one decoder and one encoder, driven by
//! [`FloatRepr`], rather than a conversion per pair. A new float type is a new constant.
//!
//! # `float64` is the carrier, and that is not an implementation detail
//!
//! Every float type the format defines other than `float64` is **exactly** representable
//! in `float64` — none has more than 53 significand bits or an exponent outside its range
//! — so decoding into `float64` and encoding out of it rounds exactly **once**. Routing
//! through `float32` instead would round twice for a `float64` source, and a double
//! rounding is observably different: `float64` → `float32` → `float16` disagrees with
//! `float64` → `float16` on values that round up at both steps.
//!
//! # The arithmetic is the specification's, not the hardware's
//!
//! `element-types.md § Conversion Arithmetic` pins what a conversion computes, and two of
//! its rules are *not* what an ordinary hardware cast does:
//!
//! - **A NaN loses its payload and its sign**, becoming the target's one canonical quiet
//!   NaN. Hardware preserves both, and so does every Rust `as` cast.
//! - **Overflow is decided after rounding**, against `2^(emax+1)` rather than against the
//!   largest finite value — so converting to `float16`, 65519 rounds to 65504 and 65520
//!   becomes an infinity.
//!
//! That is why the encoder here is written out rather than delegated to `as` or to a
//! half-precision crate: the two rules above would have to be bolted back on, and a
//! bolted-on special case over somebody else's rounding is harder to check than the
//! rounding itself.

use hurray_core::ElementType;

use crate::dest::DestinationBytes;
use crate::packed;
use crate::width::ElementWidth;
use crate::{Error, Result};

/// 2 raised to `exponent`, exactly.
///
/// Assembled from the bit pattern rather than computed, and valid only for an exponent
/// inside `float64`'s **normal** range — which is every exponent the decoder below needs,
/// because `float64` itself is decoded by identity and no other format's subnormals reach
/// `2^-1022`.
#[inline]
fn pow2(exponent: i32) -> f64 {
    debug_assert!(
        (-1022..=1023).contains(&exponent),
        "pow2 is exact only inside float64's normal range"
    );
    f64::from_bits(((exponent + 1023) as u64) << 52)
}

/// Significand bits of a `float64`, and the mask that selects them.
const F64_MANT_BITS: u32 = 52;
const F64_MANT_MASK: u64 = (1 << F64_MANT_BITS) - 1;

/// What a floating-point format is, as everything here needs to know it.
///
/// Four facts, and the rest derived. The derivations are what keep a new format from
/// being a new opportunity to state a bias or a maximum wrongly — the one number in the
/// specification that disagrees with its own formula is exactly a maximum
/// (`element-types.md` on `float6_e2m3`, whose `(1 + 7/8) × 2^(3-1)` is 7.5 and not the
/// 3.75 printed beside it; OCP MX v1.0 § 5.3, the normative reference, says 7.5 — issue
/// #309).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FloatRepr {
    exp_bits: u32,
    mant_bits: u32,
    /// Whether the format has an infinity. False for `float8_e4m3` and every sub-byte
    /// float, which makes the top exponent field ordinary finite storage.
    has_inf: bool,
    /// Whether the format has a NaN.
    has_nan: bool,
}

impl FloatRepr {
    const F64: Self = Self::ieee(11, 52);
    const F32: Self = Self::ieee(8, 23);
    const F16: Self = Self::ieee(5, 10);
    const BF16: Self = Self::ieee(8, 7);
    const F8E5M2: Self = Self::ieee(5, 2);
    /// 1-4-3 with a NaN but no infinity: the top exponent field stores finite values up
    /// to 448, and only an all-ones mantissa within it is the NaN (`element-types.md`
    /// § Float8 Variants).
    const F8E4M3: Self = Self {
        exp_bits: 4,
        mant_bits: 3,
        has_inf: false,
        has_nan: true,
    };
    const F4E2M1: Self = Self::finite_only(2, 1);
    const F6E2M3: Self = Self::finite_only(2, 3);
    const F6E3M2: Self = Self::finite_only(3, 2);

    /// An IEEE-754-shaped format: the top exponent field is reserved for the infinity and
    /// the NaNs.
    const fn ieee(exp_bits: u32, mant_bits: u32) -> Self {
        Self {
            exp_bits,
            mant_bits,
            has_inf: true,
            has_nan: true,
        }
    }

    /// A format with neither an infinity nor a NaN: every bit pattern is a finite value.
    const fn finite_only(exp_bits: u32, mant_bits: u32) -> Self {
        Self {
            exp_bits,
            mant_bits,
            has_inf: false,
            has_nan: false,
        }
    }

    /// `2^(exp_bits - 1) - 1`, which is the bias of every format the specification
    /// defines — the OCP sub-byte floats included.
    const fn bias(self) -> i32 {
        (1i32 << (self.exp_bits - 1)) - 1
    }

    const fn mant_mask(self) -> u64 {
        (1u64 << self.mant_bits) - 1
    }

    const fn exp_mask(self) -> u64 {
        (1u64 << self.exp_bits) - 1
    }

    const fn sign_shift(self) -> u32 {
        self.exp_bits + self.mant_bits
    }

    /// The exponent field of the largest finite value: one below the top where the top is
    /// reserved for non-finite values, and the top itself otherwise.
    const fn max_exp_field(self) -> u64 {
        if self.has_inf {
            self.exp_mask() - 1
        } else {
            self.exp_mask()
        }
    }

    /// The mantissa of the largest finite value. All ones, except where a NaN lives in
    /// the top exponent field without an infinity beside it (`float8_e4m3`): there the
    /// all-ones mantissa *is* the NaN, so the largest finite value is one below it.
    const fn max_mant(self) -> u64 {
        if self.has_nan && !self.has_inf {
            self.mant_mask() - 1
        } else {
            self.mant_mask()
        }
    }

    /// The unbiased exponent of the largest finite value, so that `2^(emax + 1)` is the
    /// first magnitude the format cannot reach — the threshold
    /// `element-types.md § Overflow` decides overflow against.
    const fn emax(self) -> i32 {
        self.max_exp_field() as i32 - self.bias()
    }

    /// The unbiased exponent of the smallest **normal** value. Below it the format's
    /// subnormals have one fixed quantum, which is what makes underflow gradual.
    const fn emin(self) -> i32 {
        1 - self.bias()
    }

    const fn is_f64(self) -> bool {
        self.mant_bits == F64_MANT_BITS
    }

    /// The largest finite magnitude's bit pattern, unsigned.
    const fn max_finite(self) -> u64 {
        (self.max_exp_field() << self.mant_bits) | self.max_mant()
    }

    /// The infinity's bit pattern, unsigned. Meaningful only where the format has one.
    const fn infinity(self) -> u64 {
        self.exp_mask() << self.mant_bits
    }

    /// The canonical quiet NaN `element-types.md § Non-Finite Values` tabulates.
    ///
    /// The mantissa's top bit for a format with an infinity — `0x7FC00000` for `float32`,
    /// `0x7E00` for `float16` — and an all-ones mantissa for `float8_e4m3`, whose only
    /// NaN pattern that is: with no infinity above them, the other patterns in that
    /// exponent field are finite values, so the usual "top mantissa bit" would name 384.
    const fn canonical_nan(self) -> u64 {
        let mant = if self.has_inf {
            1u64 << (self.mant_bits - 1)
        } else {
            self.mant_mask()
        };
        (self.exp_mask() << self.mant_bits) | mant
    }

    /// What a non-finite source value becomes: the target's infinity where it has one, and
    /// otherwise the largest finite magnitude.
    ///
    /// Reached for a **finite** source value that overflows. An infinite source never
    /// reaches a format without an infinity — the survey refuses that conversion — because
    /// clamping an infinity would substitute a finite value the target never declared
    /// (`element-types.md § Non-Finite Values`).
    const fn overflowed(self) -> u64 {
        if self.has_inf {
            self.infinity()
        } else {
            self.max_finite()
        }
    }

    /// The value a stored bit pattern denotes, exactly.
    fn decode(self, bits: u64) -> f64 {
        // `float64` is the carrier, so decoding one is the identity — and the only case
        // whose subnormals are float64 subnormals, which `pow2` deliberately excludes.
        if self.is_f64() {
            return f64::from_bits(bits);
        }
        let exp_field = (bits >> self.mant_bits) & self.exp_mask();
        let mant = bits & self.mant_mask();
        let magnitude = if exp_field == self.exp_mask() && (self.has_inf || self.has_nan) {
            if self.has_inf {
                // IEEE-shaped: the top field is the non-finite one, mantissa zero or not.
                if mant == 0 {
                    f64::INFINITY
                } else {
                    f64::NAN
                }
            } else if mant == self.mant_mask() {
                f64::NAN
            } else {
                // `float8_e4m3` again: a finite value sharing the NaN's exponent field.
                self.decode_finite(exp_field, mant)
            }
        } else {
            self.decode_finite(exp_field, mant)
        };
        if (bits >> self.sign_shift()) & 1 == 1 {
            -magnitude
        } else {
            magnitude
        }
    }

    /// The magnitude of a finite bit pattern. Exact: every operand is a sum of at most 53
    /// bits and every scaling is by a power of two.
    fn decode_finite(self, exp_field: u64, mant: u64) -> f64 {
        if exp_field == 0 {
            // Subnormal: no implicit leading bit, and one fixed quantum.
            mant as f64 * pow2(self.emin() - self.mant_bits as i32)
        } else {
            (1.0 + mant as f64 / pow2(self.mant_bits as i32)) * pow2(exp_field as i32 - self.bias())
        }
    }

    /// The bit pattern that stores `value` in this format, under
    /// `element-types.md § Conversion Arithmetic`.
    ///
    /// Total for every finite input. A non-finite input is only reached where this format
    /// has the value in question, which is what the plan's survey establishes.
    fn encode(self, value: f64) -> u64 {
        // Before the sign is read: a NaN keeps neither its payload nor its sign.
        if value.is_nan() {
            return self.canonical_nan();
        }
        let sign = u64::from(value.is_sign_negative()) << self.sign_shift();
        if value.is_infinite() {
            debug_assert!(self.has_inf, "an infinity reached a format without one");
            return sign | self.infinity();
        }
        if value == 0.0 {
            // Signed zero is preserved, and so is a value that rounds to zero from
            // below — which reaches this through the `rounded == 0` arm instead.
            return sign;
        }
        let bits = value.abs().to_bits();
        let exp_field = ((bits >> F64_MANT_BITS) & 0x7FF) as i32;
        // The magnitude as `significand × 2^(exponent - 52)`. A float64 subnormal is left
        // unnormalised, which the arithmetic below does not need it to be.
        let (significand, exponent) = if exp_field == 0 {
            (bits & F64_MANT_MASK, -1022)
        } else {
            (
                (bits & F64_MANT_MASK) | 1 << F64_MANT_BITS,
                exp_field - 1023,
            )
        };
        // Round onto this format's grid **as if its exponent range were unbounded**,
        // which is what lets overflow be decided afterwards rather than by comparing
        // against the largest finite value (§ Overflow). The grid's quantum is
        // `2^(binade - mant_bits)`, floored at the smallest normal: below that, gradual
        // underflow fixes the quantum instead of shrinking it with the value.
        let binade = exponent.max(self.emin());
        let drop = 52 + binade - self.mant_bits as i32 - exponent;
        debug_assert!(
            drop >= 0,
            "the target cannot have more precision than float64"
        );
        let rounded = round_ties_even(significand, drop as u32);
        if rounded == 0 {
            return sign;
        }
        let quantum = binade - self.mant_bits as i32;
        // `rounded` has `top + 1` significant bits, so the value is `2^(quantum + top)`
        // times something in [1, 2) — and `quantum + top` is its final exponent, carry
        // included: rounding 1.111… up lands on 10.000…, one binade higher.
        let top = 63 - rounded.leading_zeros() as i32;
        let final_exponent = quantum + top;
        if final_exponent > self.emax() {
            return sign | self.overflowed();
        }
        if final_exponent >= self.emin() {
            let field = (final_exponent + self.bias()) as u64;
            // The implicit bit drops out: `rounded`'s top bit is it, whether rounding
            // carried into the next binade (mantissa zero) or not.
            let mant = rounded & self.mant_mask();
            // The gap between the largest finite value and `2^(emax+1)`, which exists
            // only where a NaN sits in the top exponent field with no infinity above it.
            // § Overflow calls this "the nearest value the target has": the pattern the
            // unbounded rounding chose is the NaN, so the value the format actually has
            // is the largest finite one.
            if field == self.max_exp_field() && mant > self.max_mant() {
                return sign | self.max_finite();
            }
            return sign | (field << self.mant_bits) | mant;
        }
        // Subnormal in this format: the quantum is the fixed one, so the rounded
        // significand *is* the stored mantissa.
        debug_assert!(rounded <= self.mant_mask());
        sign | rounded
    }
}

/// `value` shifted right by `drop` bits, rounded to nearest with ties to even.
///
/// `element-types.md § Rounding` for every narrowing conversion the format defines.
#[inline]
fn round_ties_even(value: u64, drop: u32) -> u64 {
    debug_assert!(value < 1 << 53, "a float64 significand is at most 53 bits");
    if drop == 0 {
        return value;
    }
    if drop >= 64 {
        // Below half the quantum, so it rounds down: a 53-bit significand cannot reach
        // `2^(drop-1)` once `drop` is 54 or more.
        return 0;
    }
    let kept = value >> drop;
    let dropped = value & ((1u64 << drop) - 1);
    let half = 1u64 << (drop - 1);
    if dropped > half || (dropped == half && kept & 1 == 1) {
        kept + 1
    } else {
        kept
    }
}

/// How one element sits in a buffer: the unit the engine addresses in, and how many
/// components the element has.
///
/// A complex element is two components of its real counterpart, stored consecutively
/// (`element-types.md` § Complex Types), so a cast of one is the component cast applied
/// twice at two addresses. Everything else has one component.
///
/// # Why a component offset needs no proof of its own
///
/// The address handed in was proved at planning time to leave room for one whole element
/// (`remap.rs`'s maintenance rule 1 and the bound on `Remap::address_of`). A component
/// offset stays inside that element: the components partition it exactly — `stride` is the
/// element's width divided by their count — so the last byte any component touches is the
/// element's own last byte.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Storage {
    width: ElementWidth,
    components: u32,
}

impl Storage {
    /// The element width this storage addresses in.
    pub(crate) fn width(&self) -> ElementWidth {
        self.width
    }

    /// Address units from one component to the next.
    #[inline]
    fn stride(&self) -> usize {
        (self.width.scale() / u64::from(self.components)) as usize
    }

    /// The raw bit pattern of component `component` of the element at `at`.
    #[inline]
    pub(crate) fn read(&self, buffer: &[u8], at: usize, component: u32) -> u64 {
        debug_assert!(component < self.components, "component outside the element");
        let at = at + self.stride() * component as usize;
        match self.width.packed() {
            // A packed element is a bit field, and no packed type is complex, so the
            // address is the element's own bit offset.
            Some(width) => u64::from(packed::read(buffer, at as u64, width)),
            None => {
                let mut bytes = [0u8; 8];
                let len = self.stride();
                // Every component this crate casts fits in 64 bits: the widest is a
                // `complex128` part, which is a `float64`. `float128` is refused for
                // exactly the reason this holds (`not_cast_here`).
                debug_assert!(len <= 8, "a component wider than the carrier");
                bytes[..len].copy_from_slice(&buffer[at..at + len]);
                u64::from_le_bytes(bytes)
            }
        }
    }

    /// Writes `bits` as component `component` of the element at `at`.
    #[inline]
    pub(crate) fn write<D: DestinationBytes>(
        &self,
        dst: &mut D,
        at: usize,
        component: u32,
        bits: u64,
    ) {
        debug_assert!(component < self.components, "component outside the element");
        let at = at + self.stride() * component as usize;
        match self.width.packed() {
            Some(width) => packed::write(dst, at as u64, width, bits as u8),
            None => dst.write_at(at, &bits.to_le_bytes()[..self.stride()]),
        }
    }
}

/// What a value is, for the one question a survey asks of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ValueClass {
    Finite,
    Nan,
    Infinite,
}

/// A planned element-type conversion: the two encodings, and how to move between them.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Cast {
    src: FloatRepr,
    dst: FloatRepr,
    src_storage: Storage,
    dst_storage: Storage,
}

impl Cast {
    /// Plans the conversion from `from` to `to`, or `None` when the two are the same type
    /// and there is nothing to convert.
    ///
    /// # Errors
    ///
    /// [`Error::UnsupportedConversion`] naming both ends, for every pair this version
    /// does not cast. The reason says which end was refused and why.
    pub(crate) fn plan(
        from: ElementType,
        to: ElementType,
        src_width: ElementWidth,
    ) -> Result<Option<Self>> {
        if from == to {
            return Ok(None);
        }
        let refuse = |reason: &'static str| Error::UnsupportedConversion {
            from: format!("element type {from}"),
            to: format!("element type {to}"),
            reason,
        };
        let Some((src, src_components)) = float_form(from) else {
            return Err(refuse(not_cast_here(from)));
        };
        let Some((dst, dst_components)) = float_form(to) else {
            return Err(refuse(not_cast_here(to)));
        };
        if src_components != dst_components {
            return Err(refuse(
                "a complex type's conversion is its component type's applied to the real \
                 and imaginary parts (element-types.md § Conversion Arithmetic), so it is \
                 defined between complex types only: dropping an imaginary part discards \
                 a component of the value, and inventing one is not a conversion the \
                 specification governs",
            ));
        }
        Ok(Some(Self {
            src,
            dst,
            src_storage: Storage {
                width: src_width,
                components: src_components,
            },
            dst_storage: Storage {
                // Derived here rather than passed in, and the order is load-bearing: every
                // type `float_form` accepted has a width its tag alone determines, so an
                // extension target is refused above as the type pair it is instead of
                // failing as a width that cannot be computed without a descriptor.
                width: ElementWidth::from_type(to, None)?,
                components: dst_components,
            },
        }))
    }

    /// Components per element: 2 for a complex type, 1 otherwise.
    #[inline]
    pub(crate) fn components(&self) -> u32 {
        self.src_storage.components
    }

    pub(crate) fn src_storage(&self) -> Storage {
        self.src_storage
    }

    pub(crate) fn dst_storage(&self) -> Storage {
        self.dst_storage
    }

    /// The non-finite values this conversion cannot carry, as `(nan, infinity)`, or `None`
    /// when the target represents everything the source can hold.
    ///
    /// A target without an infinity has nothing for one to become, and clamping it to a
    /// finite magnitude would substitute a value the target never declared — a loss
    /// belonging to the conversion rather than to the representation, which ADR-044 § 1
    /// forbids. So the conversion is admissible only once the data is known to carry
    /// none, and that is a survey (ADR-044 § 15).
    ///
    /// Asked of the **source** too, so that a conversion between two formats that have
    /// neither value — `float4_e2m1` to `float6_e2m3` — needs no survey at all.
    pub(crate) fn refused_non_finite(&self) -> Option<(bool, bool)> {
        let nan = self.src.has_nan && !self.dst.has_nan;
        let infinity = self.src.has_inf && !self.dst.has_inf;
        (nan || infinity).then_some((nan, infinity))
    }

    /// Whether every value the source can hold is representable in the target exactly —
    /// which is what decides whether the source's **statistics** survive the conversion
    /// (ADR-044 § 7: an exact plan carries the section through unchanged, a plan with a
    /// target-declared loss drops it).
    ///
    /// Four comparisons, one per way a value can fail to survive: too many significand
    /// bits to keep, a magnitude the target's exponent cannot reach, a subnormal below the
    /// target's finest quantum, and a non-finite value the target does not have. A NaN's
    /// payload is not a value, so losing it does not make a conversion inexact — no
    /// statistic is a function of it.
    pub(crate) fn is_exact(&self) -> bool {
        let (src, dst) = (self.src, self.dst);
        dst.mant_bits >= src.mant_bits
            && dst.emax() >= src.emax()
            && dst.emin() - dst.mant_bits as i32 <= src.emin() - src.mant_bits as i32
            && (dst.has_nan || !src.has_nan)
            && (dst.has_inf || !src.has_inf)
    }

    /// Converts one component's bit pattern.
    #[inline]
    pub(crate) fn convert(&self, bits: u64) -> u64 {
        self.dst.encode(self.src.decode(bits))
    }

    /// Classifies one component's bit pattern, for a survey.
    #[inline]
    pub(crate) fn classify(&self, bits: u64) -> ValueClass {
        let value = self.src.decode(bits);
        if value.is_nan() {
            ValueClass::Nan
        } else if value.is_infinite() {
            ValueClass::Infinite
        } else {
            ValueClass::Finite
        }
    }
}

/// The floating-point format a type stores, and how many of them one element holds.
///
/// `None` for every type this version does not cast, each refused with its own reason by
/// [`not_cast_here`].
fn float_form(ty: ElementType) -> Option<(FloatRepr, u32)> {
    let form = match ty {
        ElementType::Float64 => (FloatRepr::F64, 1),
        ElementType::Float32 => (FloatRepr::F32, 1),
        ElementType::Float16 => (FloatRepr::F16, 1),
        ElementType::BFloat16 => (FloatRepr::BF16, 1),
        ElementType::Float8E5M2 => (FloatRepr::F8E5M2, 1),
        ElementType::Float8E4M3 => (FloatRepr::F8E4M3, 1),
        ElementType::Float4E2M1 => (FloatRepr::F4E2M1, 1),
        ElementType::Float6E2M3 => (FloatRepr::F6E2M3, 1),
        ElementType::Float6E3M2 => (FloatRepr::F6E3M2, 1),
        ElementType::Complex64 => (FloatRepr::F32, 2),
        ElementType::Complex128 => (FloatRepr::F64, 2),
        _ => return None,
    };
    Some(form)
}

/// Why `ty` is not an end of a cast in this version.
fn not_cast_here(ty: ElementType) -> &'static str {
    match ty {
        ElementType::Float8E8M0 => {
            "float8_e8m0 is a power-of-two scale type, not a data type: it represents \
             neither zero nor any negative value, both of its edge patterns are reserved \
             and invalidate a descriptor that stores them (element-types.md § Float8 \
             Variants), and deriving one from data is MXFP's quantization step rather than \
             a change of representation"
        }
        ElementType::Float128 => {
            "float128 arithmetic has no portable implementation here — Rust has no stable \
             128-bit float — and a soft-float path is its own pass; the bytes still move \
             unchanged under a layout or placement conversion"
        }
        ElementType::Extension(_) => {
            "an extension type's descriptor carries enough to size a buffer and not enough \
             to interpret a value, so a private type moves and repacks but never casts \
             (ADR-044 § 14g)"
        }
        _ => {
            "integer and bool casts are the integer pass's: an integer target declares no \
             out-of-range behaviour, so a conversion into one is admissible only once the \
             values are known to fit, and float-to-integer is quantization with a scale of \
             1 rather than a cast (element-types.md § Conversion Arithmetic, ADR-044 § 14a)"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every format's derived constants against the specification's own tables.
    #[test]
    fn derived_constants_match_the_specification() {
        // Biases, from the element type sections.
        assert_eq!(FloatRepr::F16.bias(), 15);
        assert_eq!(FloatRepr::BF16.bias(), 127);
        assert_eq!(FloatRepr::F32.bias(), 127);
        assert_eq!(FloatRepr::F64.bias(), 1023);
        assert_eq!(FloatRepr::F8E5M2.bias(), 15);
        assert_eq!(FloatRepr::F8E4M3.bias(), 7);
        assert_eq!(FloatRepr::F4E2M1.bias(), 1);
        assert_eq!(FloatRepr::F6E2M3.bias(), 1);
        assert_eq!(FloatRepr::F6E3M2.bias(), 3);

        // Canonical quiet NaNs, from § Non-Finite Values' table.
        assert_eq!(FloatRepr::F64.canonical_nan(), 0x7FF8000000000000);
        assert_eq!(FloatRepr::F32.canonical_nan(), 0x7FC00000);
        assert_eq!(FloatRepr::F16.canonical_nan(), 0x7E00);
        assert_eq!(FloatRepr::BF16.canonical_nan(), 0x7FC0);
        assert_eq!(FloatRepr::F8E5M2.canonical_nan(), 0x7E);
        assert_eq!(FloatRepr::F8E4M3.canonical_nan(), 0x7F);

        // Largest finite magnitudes, decoded rather than asserted as bit patterns.
        assert_eq!(FloatRepr::F16.decode(FloatRepr::F16.max_finite()), 65504.0);
        assert_eq!(
            FloatRepr::F8E5M2.decode(FloatRepr::F8E5M2.max_finite()),
            57344.0
        );
        assert_eq!(
            FloatRepr::F8E4M3.decode(FloatRepr::F8E4M3.max_finite()),
            448.0
        );
        assert_eq!(
            FloatRepr::F4E2M1.decode(FloatRepr::F4E2M1.max_finite()),
            6.0
        );
        // OCP MX v1.0 § 5.3, which element-types.md's formula agrees with and its
        // printed value does not.
        assert_eq!(
            FloatRepr::F6E2M3.decode(FloatRepr::F6E2M3.max_finite()),
            7.5
        );
        assert_eq!(
            FloatRepr::F6E3M2.decode(FloatRepr::F6E3M2.max_finite()),
            28.0
        );
    }

    /// Decoding a format against `f32`/`f64`'s own, for every bit pattern of the narrow
    /// ones and a sweep of the wide ones.
    #[test]
    fn decoding_agrees_with_the_host() {
        // A sweep with a stride coprime to the exponent field's stride, so it visits
        // every binade, the subnormals and the non-finite patterns — not four billion
        // comparisons.
        for bits in (0..=u32::MAX).step_by(0x10001) {
            let bits = u64::from(bits);
            let host = f32::from_bits(bits as u32);
            let ours = FloatRepr::F32.decode(bits);
            if host.is_nan() {
                assert!(ours.is_nan());
            } else {
                assert_eq!(ours, f64::from(host), "float32 bits {bits:#x}");
            }
        }
        // Every float16 bit pattern, against `f32`'s hardware conversion.
        for bits in 0..=0xFFFFu64 {
            let ours = FloatRepr::F16.decode(bits);
            let host = half_from_bits(bits as u16);
            if host.is_nan() {
                assert!(ours.is_nan(), "float16 bits {bits:#x}");
            } else {
                assert_eq!(ours, host, "float16 bits {bits:#x}");
            }
        }
    }

    /// An independent float16 decoder, written from IEEE 754 rather than from the code
    /// under test.
    fn half_from_bits(bits: u16) -> f64 {
        let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exp = ((bits >> 10) & 0x1F) as i32;
        let mant = f64::from(bits & 0x3FF);
        let magnitude = match exp {
            0 => mant / 1024.0 * 2f64.powi(-14),
            31 if mant == 0.0 => f64::INFINITY,
            31 => f64::NAN,
            _ => (1.0 + mant / 1024.0) * 2f64.powi(exp - 15),
        };
        sign * magnitude
    }

    /// Round-trip through every narrow format: a value the format holds comes back
    /// unchanged.
    #[test]
    fn a_representable_value_round_trips() {
        for repr in [
            FloatRepr::F16,
            FloatRepr::BF16,
            FloatRepr::F8E5M2,
            FloatRepr::F8E4M3,
            FloatRepr::F4E2M1,
            FloatRepr::F6E2M3,
            FloatRepr::F6E3M2,
        ] {
            let patterns = 1u64 << (1 + repr.exp_bits + repr.mant_bits);
            for bits in 0..patterns {
                let value = repr.decode(bits);
                if value.is_nan() {
                    assert_eq!(repr.encode(value), repr.canonical_nan());
                    continue;
                }
                assert_eq!(repr.encode(value), bits, "{repr:?} bits {bits:#x}");
                // And through float32, which holds every one of these exactly.
                let via_f32 = FloatRepr::F32.encode(value);
                assert_eq!(FloatRepr::F32.decode(via_f32), value);
            }
        }
    }

    /// § Overflow's own worked example: the threshold is the midpoint, not the largest
    /// finite value.
    #[test]
    fn overflow_is_decided_after_rounding() {
        let f16 = FloatRepr::F16;
        assert_eq!(f16.decode(f16.encode(65505.0)), 65504.0);
        assert_eq!(f16.decode(f16.encode(65519.0)), 65504.0);
        // 65520 is the tie between 65504 and 65536, and ties to even takes it up — into
        // the first magnitude float16 cannot reach.
        assert_eq!(f16.decode(f16.encode(65520.0)), f64::INFINITY);
        assert_eq!(f16.decode(f16.encode(65536.0)), f64::INFINITY);
        assert_eq!(f16.decode(f16.encode(-65520.0)), f64::NEG_INFINITY);

        // A target with no infinity saturates at the same threshold instead.
        let e4m3 = FloatRepr::F8E4M3;
        assert_eq!(e4m3.decode(e4m3.encode(1e30)), 448.0);
        assert_eq!(e4m3.decode(e4m3.encode(-1e30)), -448.0);
        // 464 is the tie between 448 and the NaN slot, and 470 rounds onto the slot:
        // both land on the largest value the format has.
        assert_eq!(e4m3.decode(e4m3.encode(464.0)), 448.0);
        assert_eq!(e4m3.decode(e4m3.encode(470.0)), 448.0);
        assert_eq!(e4m3.decode(e4m3.encode(511.0)), 448.0);
        assert_eq!(e4m3.decode(e4m3.encode(512.0)), 448.0);
    }

    #[test]
    fn rounding_is_ties_to_even() {
        let f16 = FloatRepr::F16;
        // The quantum at 1.0 is 2^-10, so 1 + 1.5 quanta is a tie.
        let quantum = 2f64.powi(-10);
        assert_eq!(f16.decode(f16.encode(1.0 + quantum * 0.5)), 1.0);
        assert_eq!(
            f16.decode(f16.encode(1.0 + quantum * 1.5)),
            1.0 + quantum * 2.0
        );
        assert_eq!(f16.decode(f16.encode(1.0 + quantum * 0.6)), 1.0 + quantum);
        assert_eq!(f16.decode(f16.encode(1.0 + quantum * 0.4)), 1.0);
    }

    #[test]
    fn subnormals_are_never_flushed_and_zero_keeps_its_sign() {
        let f16 = FloatRepr::F16;
        let smallest_subnormal = 2f64.powi(-24);
        assert_eq!(
            f16.decode(f16.encode(smallest_subnormal)),
            smallest_subnormal
        );
        // Half of it is a tie between zero and the smallest subnormal; ties to even
        // takes zero, and the sign survives.
        assert_eq!(f16.encode(smallest_subnormal / 2.0), 0);
        assert_eq!(f16.encode(-smallest_subnormal / 2.0), 0x8000);
        assert!(f16.decode(f16.encode(-1e-30)).is_sign_negative());
        assert_eq!(f16.encode(-0.0), 0x8000);
        assert_eq!(f16.encode(0.0), 0);
        // Rounding up from below the smallest subnormal is not a flush either.
        assert_eq!(
            f16.decode(f16.encode(smallest_subnormal * 0.6)),
            smallest_subnormal
        );
    }

    /// A NaN loses its payload **and** its sign; an infinity keeps its sign.
    #[test]
    fn non_finite_values_follow_the_specification() {
        for repr in [FloatRepr::F32, FloatRepr::F16, FloatRepr::F8E5M2] {
            assert_eq!(repr.encode(f64::NAN), repr.canonical_nan());
            assert_eq!(repr.encode(-f64::NAN), repr.canonical_nan());
            assert_eq!(repr.encode(f64::INFINITY), repr.infinity());
            assert_eq!(
                repr.encode(f64::NEG_INFINITY),
                repr.infinity() | 1 << repr.sign_shift()
            );
        }
        // float8_e4m3 has a NaN and no infinity: the NaN is canonical, and an infinity
        // never arrives — the survey refuses that conversion.
        assert_eq!(FloatRepr::F8E4M3.encode(f64::NAN), 0x7F);
    }

    /// Double rounding is what the float64 carrier exists to prevent: a value just below
    /// a tie rounds **down** in one step, while an intermediate type rounds it onto the
    /// tie first and ties-to-even then carries it the other way.
    #[test]
    fn a_narrowing_cast_rounds_exactly_once() {
        // float8_e5m2's quantum at 1.0 is 2^-2, so 1.375 is the tie between 1.25 (odd
        // mantissa) and 1.5 (even). Just below it the value rounds down to 1.25; a
        // float32 intermediate holds 2^-40 nowhere and lands exactly on the tie, which
        // ties-to-even then takes up to 1.5.
        let value = 1.375 - 2f64.powi(-40);
        let e5m2 = FloatRepr::F8E5M2;
        assert_eq!(e5m2.decode(e5m2.encode(value)), 1.25);
        let via_f32 = f64::from(f32::from_bits(FloatRepr::F32.encode(value) as u32));
        assert_eq!(via_f32, 1.375);
        assert_eq!(e5m2.decode(e5m2.encode(via_f32)), 1.5);
    }

    /// Every finite source value lands on the **nearest value the target can reach**,
    /// with ties to even — checked against the target's own value table rather than
    /// against the encoder's arithmetic.
    ///
    /// This is § Rounding and § Overflow stated together, and brute force is the honest
    /// way to check it: the table is built by decoding every bit pattern the target has,
    /// the nearest is found by comparison, and a tie is resolved on the stored mantissa's
    /// low bit. The table carries one value the format does **not** have — `2^(emax+1)`,
    /// the first magnitude out of its reach — because overflow is decided *after*
    /// rounding: a value nearest to that one overflows, whether it was one quantum above
    /// the largest finite value or a thousand binades above it. Nothing here shares a
    /// line with `FloatRepr::encode`.
    #[test]
    fn every_value_lands_on_the_nearest_the_target_can_reach() {
        // Every target whose value table can be enumerated: the five narrow formats, and
        // the two 16-bit ones, which are also the two a narrowing cast reaches for most.
        for &dst in &[
            FloatRepr::F4E2M1,
            FloatRepr::F6E2M3,
            FloatRepr::F6E3M2,
            FloatRepr::F8E4M3,
            FloatRepr::F8E5M2,
            FloatRepr::F16,
            FloatRepr::BF16,
        ] {
            // The target's finite magnitudes, paired with the pattern storing each, plus
            // the threshold the format cannot reach.
            let mut table: Vec<(f64, u64)> = (0..1u64 << (dst.exp_bits + dst.mant_bits))
                .map(|bits| (dst.decode(bits), bits))
                .filter(|(value, _)| value.is_finite())
                .collect();
            table.push((pow2(dst.emax() + 1), OVERFLOWED));
            table.sort_by(|a, b| a.0.total_cmp(&b.0));

            for &src in &[FloatRepr::F16, FloatRepr::BF16, FloatRepr::F32] {
                let patterns = 1u64 << (1 + src.exp_bits + src.mant_bits);
                // float32 is swept rather than enumerated; the two 16-bit formats are
                // exhaustive, and between them they cover every exponent and every
                // mantissa position the rounding can touch.
                let step = if src.mant_bits > 10 { 0x10001 } else { 1 };
                for bits in (0..patterns).step_by(step as usize) {
                    let value = src.decode(bits);
                    if !value.is_finite() {
                        continue;
                    }
                    let sign = u64::from(value.is_sign_negative()) << dst.sign_shift();
                    let want = match nearest(&table, value.abs()) {
                        OVERFLOWED => dst.overflowed() | sign,
                        magnitude => magnitude | sign,
                    };
                    assert_eq!(
                        dst.encode(value),
                        want,
                        "{src:?} {bits:#x} ({value}) → {dst:?}"
                    );
                }
            }
        }
    }

    /// Stands for `2^(emax+1)` in the table above: not a bit pattern, and deliberately
    /// not confusable with one.
    const OVERFLOWED: u64 = u64::MAX;

    /// The pattern in the sorted `table` whose magnitude is nearest `magnitude`, ties
    /// going to the even stored mantissa.
    ///
    /// Magnitudes, because that is how § Rounding and § Subnormals and Signed Zero divide
    /// the problem: the magnitude is rounded onto the format's grid and the sign is
    /// preserved, which is what makes a value rounding to zero from below reach `-0.0`.
    ///
    /// The nearest is found by **bracketing** rather than by scanning every distance,
    /// and that is not an optimization: the distance from `1e17` to 0 and to 8 are the
    /// same `float64` number, so a scan would see a tie between two candidates that are
    /// nowhere near each other. Between the two neighbours that actually bracket the
    /// value, every difference is exact.
    fn nearest(table: &[(f64, u64)], magnitude: f64) -> u64 {
        // The threshold's significand is all zeros — `2^(emax+1)` being a power of two —
        // so it wins a tie against the largest finite value, whose own mantissa is odd
        // in every format that has one.
        let even = |bits: u64| bits == OVERFLOWED || bits & 1 == 0;
        let above = table.partition_point(|&(candidate, _)| candidate < magnitude);
        if above == table.len() {
            // Past the last candidate, which is the threshold: nothing to compare.
            return table[above - 1].1;
        }
        if above == 0 {
            return table[0].1;
        }
        let (lower, low_bits) = table[above - 1];
        let (upper, high_bits) = table[above];
        let (to_lower, to_upper) = (magnitude - lower, upper - magnitude);
        if to_lower < to_upper || (to_lower == to_upper && even(low_bits)) {
            low_bits
        } else {
            high_bits
        }
    }

    #[test]
    fn a_refused_pair_names_the_end_it_refused() {
        let f32_width = ElementWidth::Bytes(4);
        let refusal = |from, to| {
            Cast::plan(from, to, ElementWidth::from_type(from, None).unwrap())
                .unwrap_err()
                .to_string()
        };
        assert!(
            refusal(ElementType::Float32, ElementType::Int32).contains("integer"),
            "an integer target is the integer pass's"
        );
        assert!(refusal(ElementType::Float32, ElementType::Float8E8M0).contains("scale type"));
        assert!(refusal(ElementType::Float32, ElementType::Float128).contains("float128"));
        assert!(refusal(ElementType::Complex64, ElementType::Float32).contains("imaginary"));
        // An extension type at either end is refused as a *type pair*, not as a width
        // that could not be computed — the two have different messages, and only one of
        // them tells the caller what to do.
        assert!(refusal(ElementType::Float32, ElementType::Extension(0xF1))
            .contains("private type moves and repacks but never casts"));

        // The same type is not a cast at all.
        assert!(
            Cast::plan(ElementType::Float32, ElementType::Float32, f32_width)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn which_conversions_need_a_survey() {
        let gate = |from, to| {
            Cast::plan(from, to, ElementWidth::from_type(from, None).unwrap())
                .unwrap()
                .unwrap()
                .refused_non_finite()
        };
        // A target with both: nothing to establish.
        assert_eq!(gate(ElementType::Float32, ElementType::Float16), None);
        // float8_e4m3 has a NaN but no infinity.
        assert_eq!(
            gate(ElementType::Float32, ElementType::Float8E4M3),
            Some((false, true))
        );
        // The sub-byte floats have neither.
        assert_eq!(
            gate(ElementType::Float32, ElementType::Float4E2M1),
            Some((true, true))
        );
        // Neither does the source: no survey, whatever the target lacks.
        assert_eq!(gate(ElementType::Float4E2M1, ElementType::Float6E2M3), None);
    }

    /// The property the statistics rule keys on, checked against the formats rather than
    /// against a widening/narrowing label — `float8_e4m3` into `float16` is exact, and
    /// `float16` into `bfloat16` is not, though both are "widening" by bit count.
    #[test]
    fn exactness_is_a_property_of_the_two_formats() {
        let exact = |from, to| {
            Cast::plan(from, to, ElementWidth::from_type(from, None).unwrap())
                .unwrap()
                .unwrap()
                .is_exact()
        };
        assert!(exact(ElementType::Float16, ElementType::Float32));
        assert!(exact(ElementType::Float8E4M3, ElementType::Float16));
        assert!(exact(ElementType::Float4E2M1, ElementType::Float6E2M3));
        assert!(exact(ElementType::Complex64, ElementType::Complex128));
        // Same width, three mantissa bits fewer: a value can round.
        assert!(!exact(ElementType::Float16, ElementType::BFloat16));
        // Wider exponent, narrower mantissa, and the reverse.
        assert!(!exact(ElementType::BFloat16, ElementType::Float16));
        assert!(!exact(ElementType::Float32, ElementType::Float16));
        // float16 holds every float6_e3m2 value, but not the other way round.
        assert!(exact(ElementType::Float6E3M2, ElementType::Float16));
        assert!(!exact(ElementType::Float16, ElementType::Float6E3M2));
    }
}
