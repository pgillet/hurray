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
//!
//! # An integer carries in `i128`, and never through the float carrier
//!
//! `i128` contains every integer range the format defines, `uint64`'s included, so an
//! integer-to-integer conversion is one decode, one range test and one encode with no
//! width-pair special cases — and the test is what makes it admissible at all, because
//! `element-types.md § Overflow` forbids both wrapping and saturating for an integer
//! target.
//!
//! An integer-to-float conversion does **not** route through `float64`: `int64` and
//! `uint64` reach magnitudes needing 64 significand bits, which `float64` rounds to 53,
//! so a narrower target would round twice. Instead the integer enters
//! [`FloatRepr::encode_grid`] directly as an exact `significand × 2^0`, which is the same
//! unbounded-rounding-then-overflow path a float source takes — one rounding, from the
//! exact value.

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
/// being a new opportunity to state a bias or a maximum wrongly: `element-types.md` had
/// printed 3.75 beside `float6_e2m3`'s own `(1 + 7/8) × 2^(3-1)`, which is 7.5 (issue
/// #309, fixed) — and a maximum is what a finite overflow clamps to, so a transcribed
/// one is wrong on ordinary data, not at an edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FloatRepr {
    exp_bits: u32,
    mant_bits: u32,
    /// Whether the format has an infinity. False for `float8_e4m3` and every sub-byte
    /// float, which makes the top exponent field ordinary finite storage.
    pub(crate) has_inf: bool,
    /// Whether the format has a NaN.
    pub(crate) has_nan: bool,
}

impl FloatRepr {
    pub(crate) const F64: Self = Self::ieee(11, 52);
    pub(crate) const F32: Self = Self::ieee(8, 23);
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
    pub(crate) const fn max_finite(self) -> u64 {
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

    /// Bytes one element of this format occupies. Whole bytes for every format a scale
    /// may be stored in — `float16`, `bfloat16`, `float32` — which is what this is for.
    pub(crate) const fn byte_width(self) -> usize {
        ((1 + self.exp_bits + self.mant_bits) / 8) as usize
    }

    /// Whether every value `src` can hold is representable in this format exactly.
    ///
    /// Four comparisons, one per way a value can fail to survive: too many significand
    /// bits to keep, a magnitude this format's exponent cannot reach, a subnormal below
    /// its finest quantum, and a non-finite value it does not have. A NaN's payload is
    /// not a value, so losing it does not make a conversion inexact — no statistic is a
    /// function of it.
    pub(crate) fn covers(self, src: Self) -> bool {
        self.mant_bits >= src.mant_bits
            && self.emax() >= src.emax()
            && self.emin() - self.mant_bits as i32 <= src.emin() - src.mant_bits as i32
            && (self.has_nan || !src.has_nan)
            && (self.has_inf || !src.has_inf)
    }

    /// The value a stored bit pattern denotes, exactly.
    pub(crate) fn decode(self, bits: u64) -> f64 {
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
    pub(crate) fn encode(self, value: f64) -> u64 {
        self.encode_checked(value).0
    }

    /// [`FloatRepr::encode`], also reporting whether the **unbounded-grid rounding left
    /// this format's range** and was therefore clamped to reach it.
    ///
    /// The distinction the boolean draws is not "is the result finite". § Overflow clamps
    /// a finite overflow to the largest finite magnitude for a format with no infinity, so
    /// a finite result is perfectly compatible with having overflowed — which is exactly
    /// the predicate a quantization's saturation count must not use (finding Q336-05).
    /// Rounding *onto* the largest finite value is not an overflow and reports `false`.
    pub(crate) fn encode_checked(self, value: f64) -> (u64, bool) {
        // Before the sign is read: a NaN keeps neither its payload nor its sign.
        if value.is_nan() {
            return (self.canonical_nan(), false);
        }
        let sign = u64::from(value.is_sign_negative()) << self.sign_shift();
        if value.is_infinite() {
            debug_assert!(self.has_inf, "an infinity reached a format without one");
            return (sign | self.infinity(), false);
        }
        if value == 0.0 {
            // Signed zero is preserved, and so is a value that rounds to zero from
            // below — which reaches this through the `rounded == 0` arm instead.
            return (sign, false);
        }
        let bits = value.abs().to_bits();
        let exp_field = ((bits >> F64_MANT_BITS) & 0x7FF) as i32;
        // The magnitude as `significand × 2^exponent`. A float64 subnormal is left
        // unnormalised, which the arithmetic below does not need it to be.
        let (significand, exponent) = if exp_field == 0 {
            (bits & F64_MANT_MASK, -1022 - F64_MANT_BITS as i32)
        } else {
            (
                (bits & F64_MANT_MASK) | 1 << F64_MANT_BITS,
                exp_field - 1023 - F64_MANT_BITS as i32,
            )
        };
        self.encode_grid(sign, u128::from(significand), exponent)
    }

    /// The smallest value this format represents that is **at or above** `exact`, or
    /// `None` where every finite value it has is below.
    ///
    /// What a derived quantization scale needs, and it has to be answered in the *stored*
    /// format rather than in `float32`: stepping a `float32` scale by one of its ulps says
    /// nothing about the `float16` the descriptor will carry, and a scale that rounds down
    /// when stored clips the very endpoint it was derived from (findings Q336-04, Q336-07).
    ///
    /// `None` is a refusal rather than a clamp: a conversion whose range needs a scale this
    /// format cannot hold has no conforming encoding at all.
    pub(crate) fn at_or_above(self, exact: f64) -> Option<f64> {
        debug_assert!(exact > 0.0, "a scale bound is positive");
        let (bits, overflowed) = self.encode_checked(exact);
        if overflowed {
            return None;
        }
        let rounded = self.decode(bits);
        if rounded >= exact {
            return Some(rounded);
        }
        // Rounding went down, so step to the next value this format has. For a positive
        // value an IEEE-shaped pattern is monotone in its bits, so incrementing the
        // pattern *is* the next representable magnitude — up to the largest finite one,
        // past which this format has nothing.
        if bits >= self.max_finite() {
            return None;
        }
        Some(self.decode(bits + 1))
    }

    /// The bit pattern that stores the integer `value` in this format.
    ///
    /// Not routed through [`FloatRepr::decode`]'s `float64` carrier: `int64` and `uint64`
    /// hold magnitudes needing up to 64 significand bits, so a `float64` intermediate
    /// would round before the target did and a narrow target would round a second time.
    /// The magnitude is exact here, and [`FloatRepr::encode_grid`] rounds it once.
    ///
    /// An integer zero is `+0.0`: no integer type represents a signed zero, so there is
    /// no negative zero for one to come from (`element-types.md § Subnormals and Signed
    /// Zero`).
    fn encode_int(self, value: i128) -> u64 {
        if value == 0 {
            return 0;
        }
        let sign = u64::from(value < 0) << self.sign_shift();
        self.encode_grid(sign, value.unsigned_abs(), 0).0
    }

    /// The bit pattern storing `significand × 2^exponent`, under § Rounding and
    /// § Overflow, for a non-zero significand, with [`FloatRepr::encode_checked`]'s
    /// overflow report.
    ///
    /// **The** place a value is rounded onto a format's grid: both a float source,
    /// decomposed from the carrier, and an integer source, which is its own exact
    /// significand, arrive here — so § Rounding is implemented once and the overflow
    /// threshold is applied to both the same way.
    fn encode_grid(self, sign: u64, significand: u128, exponent: i32) -> (u64, bool) {
        debug_assert!(significand != 0, "a zero never reaches the grid");
        // The value's own binade: `significand`'s top bit scaled by `exponent`.
        let value_exponent = exponent + (127 - significand.leading_zeros() as i32);
        // Round onto this format's grid **as if its exponent range were unbounded**,
        // which is what lets overflow be decided afterwards rather than by comparing
        // against the largest finite value (§ Overflow). The grid's quantum is
        // `2^(binade - mant_bits)`, floored at the smallest normal: below that, gradual
        // underflow fixes the quantum instead of shrinking it with the value.
        let binade = value_exponent.max(self.emin());
        let quantum = binade - self.mant_bits as i32;
        let drop = quantum - exponent;
        // A negative `drop` means the grid is finer than the source's unit — an integer
        // into a wide float — so the significand scales up exactly rather than rounding.
        // It cannot overflow `u128`: the shift is at most `mant_bits` and the significand
        // at most 64 bits, both bounded by the formats the crate casts.
        let rounded = if drop >= 0 {
            round_ties_even(significand, drop as u32)
        } else {
            significand << -drop
        };
        if rounded == 0 {
            return (sign, false);
        }
        // `rounded` has `top + 1` significant bits, so the value is `2^(quantum + top)`
        // times something in [1, 2) — and `quantum + top` is its final exponent, carry
        // included: rounding 1.111… up lands on 10.000…, one binade higher.
        let top = 127 - rounded.leading_zeros() as i32;
        let final_exponent = quantum + top;
        if final_exponent > self.emax() {
            return (sign | self.overflowed(), true);
        }
        let mant = (rounded & u128::from(self.mant_mask())) as u64;
        if final_exponent >= self.emin() {
            let field = (final_exponent + self.bias()) as u64;
            // The implicit bit drops out: `rounded`'s top bit is it, whether rounding
            // carried into the next binade (mantissa zero) or not.
            //
            // The gap between the largest finite value and `2^(emax+1)`, which exists
            // only where a NaN sits in the top exponent field with no infinity above it.
            // § Overflow calls this "the nearest value the target has": the pattern the
            // unbounded rounding chose is the NaN, so the value the format actually has
            // is the largest finite one.
            if field == self.max_exp_field() && mant > self.max_mant() {
                // The rounded pattern is the NaN of a format that reserves the top
                // exponent field for it with no infinity above: the value the format has
                // is the largest finite one, and reaching it this way *is* a clamp.
                return (sign | self.max_finite(), true);
            }
            return (sign | (field << self.mant_bits) | mant, false);
        }
        // Subnormal in this format: the quantum is the fixed one, so the rounded
        // significand *is* the stored mantissa.
        debug_assert!(rounded <= u128::from(self.mant_mask()));
        (sign | mant, false)
    }
}

/// What an integer format is: a width and a signedness, and the range follows.
///
/// `bool` is described here too, as a 1-bit unsigned domain — which is what makes
/// `bool` → integer fall out of the range test below rather than needing a rule of its
/// own (`element-types.md § Boolean Type`'s bit values are 0 and 1). Whether a *pair* of
/// types may be converted is decided in [`Cast::plan`] from the element types themselves,
/// so a derived range never admits a conversion the specification does not govern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct IntRepr {
    bits: u32,
    signed: bool,
}

impl IntRepr {
    const fn signed(bits: u32) -> Self {
        Self { bits, signed: true }
    }

    const fn unsigned(bits: u32) -> Self {
        Self {
            bits,
            signed: false,
        }
    }

    /// The lowest value the format represents.
    pub(crate) const fn min(self) -> i128 {
        if self.signed {
            -(1i128 << (self.bits - 1))
        } else {
            0
        }
    }

    /// The highest value the format represents.
    pub(crate) const fn max(self) -> i128 {
        if self.signed {
            (1i128 << (self.bits - 1)) - 1
        } else {
            (1i128 << self.bits) - 1
        }
    }

    /// The stored bits, as a mask of this width. `uint64`'s width is why this is `u128`
    /// arithmetic rather than a shift that would overflow.
    const fn mask(self) -> u128 {
        (1u128 << self.bits) - 1
    }

    /// The value a stored bit pattern denotes, exactly. Two's complement for a signed
    /// type (`element-types.md § Integer Types`).
    pub(crate) fn decode(self, bits: u64) -> i128 {
        let stored = u128::from(bits) & self.mask();
        if self.signed && (stored >> (self.bits - 1)) & 1 == 1 {
            stored as i128 - (1i128 << self.bits)
        } else {
            stored as i128
        }
    }

    /// The bit pattern storing `value`, which must be in range — a value that is not is
    /// refused by a survey rather than reduced to fit (§ Overflow).
    ///
    /// # The precondition, and what holds when a caller breaks it
    ///
    /// Reaching this with an out-of-range value requires running a survey-derived plan
    /// against bytes the survey did not read, which [`crate::ReadyPlan`] states is not
    /// permitted: a plan carrying a fact about particular bytes is valid for those bytes
    /// only. It is not checked here on purpose — re-establishing it would mean surveying
    /// again on every run, and a run that can fail on the data is exactly what the
    /// plan/survey split exists to prevent (ADR-044 § 4).
    ///
    /// So the assertion is a debug-build tripwire, not the guarantee. What holds in a
    /// release build is what ADR-044 § 4 promises of a broken precondition: a **wrong
    /// value** — the two's complement truncation below — and never a write outside a
    /// destination, since every bound comes from the buffers handed to
    /// [`crate::ReadyPlan::run`]. The float path has the same shape: a survey-gated cast
    /// run against an infinity the survey never saw would clamp it.
    pub(crate) fn encode(self, value: i128) -> u64 {
        debug_assert!(
            self.min() <= value && value <= self.max(),
            "an out-of-range value reached the encoder"
        );
        ((value as u128) & self.mask()) as u64
    }

    /// Whether this format's range contains `other`'s entirely, which is what makes a
    /// conversion into it exact for **every** value and so admissible without a survey.
    /// Bit width alone does not decide it: `uint8` → `int8` is narrowing by range and not
    /// by width (`element-types.md § Conversion Arithmetic`).
    const fn contains(self, other: Self) -> bool {
        self.min() <= other.min() && other.max() <= self.max()
    }

    /// The largest magnitude the format reaches, which is what an integer → float
    /// conversion's exactness is measured against.
    const fn max_magnitude(self) -> i128 {
        if self.signed {
            1i128 << (self.bits - 1)
        } else {
            self.max()
        }
    }
}

/// `value` shifted right by `drop` bits, rounded to nearest with ties to even.
///
/// `element-types.md § Rounding` for every narrowing conversion the format defines.
#[inline]
fn round_ties_even(value: u128, drop: u32) -> u128 {
    if drop == 0 {
        return value;
    }
    if drop >= 128 {
        // Below half the quantum, so it rounds down: no significand this crate forms
        // reaches `2^127`, let alone `2^(drop-1)`.
        return 0;
    }
    let kept = value >> drop;
    let dropped = value & ((1u128 << drop) - 1);
    let half = 1u128 << (drop - 1);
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
    /// One element of `width`, holding `components` of them — two for a complex type.
    pub(crate) const fn new(width: ElementWidth, components: u32) -> Self {
        Self { width, components }
    }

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

/// What a survey must establish about this cast's source values, and the predicate that
/// establishes it.
///
/// The gate carries the source representation, so it *is* the per-element test: there is
/// no combination of a gate and a cast that does not go together, and
/// [`Gate::refuse`] needs no unreachable arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Gate {
    /// The target lacks a NaN, an infinity, or both, and the source can hold one.
    NonFinite {
        src: FloatRepr,
        nan: bool,
        infinity: bool,
        /// Also refuse a value that is finite in `src` and **not** finite in the `float32`
        /// an operation's own arithmetic runs in.
        ///
        /// Set by quantization alone. ADR-044 § 15 narrows a wider source to `float32`
        /// before the division, so a `float64` value of `1e40` is finite where the gate
        /// reads it and an infinity where the encoder uses it — and no scheme's storage
        /// represents one. Checking the source's own representation let that value through
        /// to a silent saturation (finding Q336-07).
        carrier: bool,
    },
    /// The target integer type's range does not contain the source type's, so every
    /// value must be established to fit (`element-types.md § Overflow`).
    IntegerRange { src: IntRepr, min: i128, max: i128 },
}

impl Gate {
    /// Why this stored bit pattern cannot be converted, or `None` when it can.
    #[inline]
    pub(crate) fn refuse(&self, bits: u64) -> Option<Refused> {
        match *self {
            Gate::NonFinite {
                src,
                nan,
                infinity,
                carrier,
            } => {
                let value = src.decode(bits);
                if nan && value.is_nan() {
                    Some(Refused::Nan)
                } else if infinity && value.is_infinite() {
                    Some(Refused::Infinite)
                } else if carrier && value.is_finite() && !(value as f32).is_finite() {
                    // Tested by performing the narrowing, not by comparing against
                    // `f32::MAX`: a value just above that magnitude still rounds to a finite
                    // `float32`, so the comparison would refuse conversions that work.
                    Some(Refused::BeyondCarrier(value))
                } else {
                    None
                }
            }
            Gate::IntegerRange { src, min, max } => {
                let value = src.decode(bits);
                (value < min || value > max).then_some(Refused::OutOfRange(value))
            }
        }
    }
}

/// Why one value refuses a conversion.
// PartialEq only: the carrier variant holds an f64, whose NaN semantics make Eq unsound.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Refused {
    Nan,
    Infinite,
    /// Finite in the source's own type, and not in the `float32` carrier. Carries the value
    /// so the refusal can name it.
    BeyondCarrier(f64),
    /// The value, so a refusal can name it rather than only its index.
    OutOfRange(i128),
}

/// A planned element-type conversion: the two encodings, and how to move between them.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Cast {
    kind: CastKind,
    src_storage: Storage,
    dst_storage: Storage,
}

/// The three families of conversion `element-types.md § Conversion Arithmetic` governs
/// between this crate's castable types, each with its own arithmetic.
///
/// A complex type appears as its component's float form with two components in the
/// [`Storage`], not as a family of its own.
#[derive(Debug, Clone, Copy)]
enum CastKind {
    Float { src: FloatRepr, dst: FloatRepr },
    IntToInt { src: IntRepr, dst: IntRepr },
    IntToFloat { src: IntRepr, dst: FloatRepr },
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
        let Some(src_form) = value_form(from) else {
            return Err(refuse(not_cast_here(from)));
        };
        let Some(dst_form) = value_form(to) else {
            return Err(refuse(not_cast_here(to)));
        };
        let (src_components, dst_components) = (src_form.components(), dst_form.components());
        if src_components != dst_components {
            return Err(refuse(
                "a complex type's conversion is its component type's applied to the real \
                 and imaginary parts (element-types.md § Conversion Arithmetic), so it is \
                 defined between complex types only: dropping an imaginary part discards \
                 a component of the value, inventing one is not a conversion the \
                 specification governs, and no row governs a complex type paired with an \
                 integer or a bool at all",
            ));
        }
        // The type *pair* decides admissibility. Below are the pairs § Conversion
        // Arithmetic does not govern — a float into an integer or a `bool` — plus the
        // integer into `bool` this crate declines as policy. `bool` → float is governed
        // and answered above, which is why `bool` being a 1-bit unsigned domain internally
        // must not make it fall out of the integer → float rule by accident.
        let kind = match (src_form, dst_form) {
            (ValueForm::Float { repr: src, .. }, ValueForm::Float { repr: dst, .. }) => {
                CastKind::Float { src, dst }
            }
            (ValueForm::Int(src), ValueForm::Int(dst)) => CastKind::IntToInt { src, dst },
            (ValueForm::Int(src), ValueForm::Float { repr: dst, .. }) => {
                CastKind::IntToFloat { src, dst }
            }
            (ValueForm::Bool(src), ValueForm::Int(dst)) => CastKind::IntToInt { src, dst },
            // Not grouped with the refusals below, and the message says why: the
            // specification governs this pair, and what is missing is this crate's
            // coverage of it. The issue tracking that is named in the rustdoc and the
            // conversion matrix, not here — an error message a caller reads at runtime
            // should not carry a tracking number that outlives it.
            (ValueForm::Bool(_), ValueForm::Float { .. }) => {
                return Err(refuse(
                    "element-types.md § Conversion Arithmetic governs bool → float — \
                     false is +0.0 and true is +1.0, exact in every floating-point data \
                     type and admissible with no survey — but this implementation does \
                     not offer the conversion yet; the conversion matrix names the issue \
                     tracking it",
                ));
            }
            (ValueForm::Float { .. }, ValueForm::Int(_) | ValueForm::Bool(_))
            | (ValueForm::Int(_) | ValueForm::Bool(_), ValueForm::Bool(_)) => {
                return Err(refuse(not_a_conversion(from, to)));
            }
        };
        Ok(Some(Self {
            kind,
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
    ///
    /// An integer target gates on its **range** instead, and for a stricter reason: a
    /// float target without an infinity at least declares what it does with a magnitude
    /// it cannot reach, while an integer type declares no out-of-range behaviour at all,
    /// so neither wrapping nor saturating is the target's own (§ Overflow). The gate is
    /// absent exactly when the target's range contains the source type's entire range.
    pub(crate) fn gate(&self) -> Option<Gate> {
        match self.kind {
            CastKind::Float { src, dst } => {
                let nan = src.has_nan && !dst.has_nan;
                let infinity = src.has_inf && !dst.has_inf;
                (nan || infinity).then_some(Gate::NonFinite {
                    src,
                    nan,
                    infinity,
                    // A cast reads and writes in the carrier itself, so nothing is lost on
                    // the way in.
                    carrier: false,
                })
            }
            CastKind::IntToInt { src, dst } => (!dst.contains(src)).then_some(Gate::IntegerRange {
                src,
                min: dst.min(),
                max: dst.max(),
            }),
            // An integer source can hold neither a NaN nor an infinity, so the one thing
            // a cast's survey establishes about a float target cannot fail — a target
            // with neither value is reached unconditionally from an integer.
            CastKind::IntToFloat { .. } => None,
        }
    }

    /// Whether every value the source can hold is representable in the target exactly —
    /// which is what decides whether the source's **statistics** survive the conversion
    /// (ADR-044 § 7: an exact plan carries the section through unchanged, a plan with a
    /// target-declared loss drops it).
    pub(crate) fn is_exact(&self) -> bool {
        match self.kind {
            CastKind::Float { src, dst } => dst.covers(src),
            // Unconditionally true, and not because every integer pair is exact: an
            // integer conversion either reproduces the value or is **refused**, never
            // approximated, so a plan that runs at all converted every value exactly.
            // Where the ranges do not nest, that is what the survey established; where
            // they do, the descriptors did. Either way the statistics stay true.
            CastKind::IntToInt { .. } => true,
            // Two independent requirements, and conflating them was a bug: the target
            // needs the **precision** to name every integer up to the source's largest
            // magnitude — `2^p + 1` for `p` significand bits is the first integer it
            // cannot, above which it holds only every second one — and its finite
            // **range** has to reach that magnitude at all. Neither implies the other:
            // `float6_e2m3` has four significand bits and a largest finite value of 7.5,
            // so it holds every `int2` exactly and no `uint4` above 7.
            CastKind::IntToFloat { src, dst } => {
                let magnitude = src.max_magnitude();
                // The second comparison is in `f64` because a format's largest finite
                // value need not be an integer (7.5), and it is exact: the first
                // comparison bounds the magnitude by `2^p ≤ 2^53`, which `float64`
                // represents exactly, and `&&` evaluates it first.
                magnitude <= 1i128 << (dst.mant_bits + 1)
                    && magnitude as f64 <= dst.decode(dst.max_finite())
            }
        }
    }

    /// Converts one component's bit pattern.
    #[inline]
    pub(crate) fn convert(&self, bits: u64) -> u64 {
        match self.kind {
            CastKind::Float { src, dst } => dst.encode(src.decode(bits)),
            CastKind::IntToInt { src, dst } => dst.encode(src.decode(bits)),
            CastKind::IntToFloat { src, dst } => dst.encode_int(src.decode(bits)),
        }
    }
}

/// What one element of a type holds, as a conversion needs to know it.
///
/// `bool` is kept apart from the integer types even though its representation is an
/// integer one: the specification's table governs `bool` → integer and nothing else out
/// of a `bool`, and a form that merged the two would make that distinction unsayable.
#[derive(Debug, Clone, Copy)]
pub(crate) enum ValueForm {
    /// A floating-point format, and how many of them one element holds — two for a
    /// complex type, whose conversion is its component type's applied to each part.
    Float {
        repr: FloatRepr,
        components: u32,
    },
    Int(IntRepr),
    Bool(IntRepr),
}

impl ValueForm {
    const fn components(self) -> u32 {
        match self {
            ValueForm::Float { components, .. } => components,
            ValueForm::Int(_) | ValueForm::Bool(_) => 1,
        }
    }
}

/// The value form a type stores.
///
/// `None` for every type this version does not cast at all, each refused with its own
/// reason by [`not_cast_here`].
pub(crate) fn value_form(ty: ElementType) -> Option<ValueForm> {
    let float = |repr, components| Some(ValueForm::Float { repr, components });
    match ty {
        ElementType::Float64 => float(FloatRepr::F64, 1),
        ElementType::Float32 => float(FloatRepr::F32, 1),
        ElementType::Float16 => float(FloatRepr::F16, 1),
        ElementType::BFloat16 => float(FloatRepr::BF16, 1),
        ElementType::Float8E5M2 => float(FloatRepr::F8E5M2, 1),
        ElementType::Float8E4M3 => float(FloatRepr::F8E4M3, 1),
        ElementType::Float4E2M1 => float(FloatRepr::F4E2M1, 1),
        ElementType::Float6E2M3 => float(FloatRepr::F6E2M3, 1),
        ElementType::Float6E3M2 => float(FloatRepr::F6E3M2, 1),
        ElementType::Complex64 => float(FloatRepr::F32, 2),
        ElementType::Complex128 => float(FloatRepr::F64, 2),
        ElementType::Int8 => Some(ValueForm::Int(IntRepr::signed(8))),
        ElementType::Int16 => Some(ValueForm::Int(IntRepr::signed(16))),
        ElementType::Int32 => Some(ValueForm::Int(IntRepr::signed(32))),
        ElementType::Int64 => Some(ValueForm::Int(IntRepr::signed(64))),
        ElementType::Int4 => Some(ValueForm::Int(IntRepr::signed(4))),
        ElementType::Int2 => Some(ValueForm::Int(IntRepr::signed(2))),
        ElementType::Uint8 => Some(ValueForm::Int(IntRepr::unsigned(8))),
        ElementType::Uint16 => Some(ValueForm::Int(IntRepr::unsigned(16))),
        ElementType::Uint32 => Some(ValueForm::Int(IntRepr::unsigned(32))),
        ElementType::Uint64 => Some(ValueForm::Int(IntRepr::unsigned(64))),
        ElementType::Uint4 => Some(ValueForm::Int(IntRepr::unsigned(4))),
        ElementType::Uint2 => Some(ValueForm::Int(IntRepr::unsigned(2))),
        ElementType::Bool => Some(ValueForm::Bool(IntRepr::unsigned(1))),
        _ => None,
    }
}

/// Why a conversion *into* `ty` is not one the specification governs, for the two
/// destinations that are refused rather than deferred.
fn not_a_conversion(from: ElementType, to: ElementType) -> &'static str {
    // The two sources are refused for different reasons, and a caller can act on the
    // difference: an integer source is refused by this crate's policy, a float source by
    // the absence of any specified arithmetic.
    if to == ElementType::Bool {
        return if matches!(
            value_form(from),
            Some(ValueForm::Int(_) | ValueForm::Bool(_))
        ) {
            "this crate does not convert an integer type to bool, as a matter of policy \
             rather than of representation: false is the value 0 and true is the value 1, \
             so an integer tensor whose every element is 0 or 1 is logically equal to the \
             corresponding bool tensor (data-model.md § Logical Value and Logical \
             Equality) and element-types.md § Conversion Arithmetic governs the \
             conversion conditionally — but bool's domain holds two values, so one element \
             outside {0, 1} leaves the tensor with no bool form, and surveying for that \
             would charge a pass over the data to learn what the caller already knows"
        } else {
            "element-types.md § Conversion Arithmetic specifies no arithmetic for a \
             floating-point source with a bool target — float to integer is refused \
             outright, and no row covers this pair — so the conversion is unspecified \
             rather than refused on its merits"
        };
    }
    "a float rounded into an integer target without a scale is quantization with a scale \
     of 1, and the scale, the rounding and the zero point all belong to quantization.md: \
     element-types.md § Conversion Arithmetic states that 2.5 to int8, 127.4 to int8 and \
     -0.4 to uint8 have no answer it gives. A reinterpretation of the same bits is not an \
     alternative — -1 and 255 are not the same number"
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
        // Unreachable for every element type the format defines today — each is either a
        // value form this module decodes or one of the three named above. It is the arm a
        // *new* type lands in, and saying so is more useful than naming a family.
        _ => {
            "this element type is not one hurray-transcode reads as a value yet, so it \
             moves and repacks under a layout or placement conversion but does not cast \
             (element-types.md § Conversion Arithmetic)"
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
        // OCP MX v1.0 § 5.3, and element-types.md's formula with it.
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
            refusal(ElementType::Float32, ElementType::Int32).contains("quantization"),
            "a float into an integer is quantization with a scale of 1, not a cast"
        );
        // Into `bool`, the two sources are refused for different reasons and each says
        // which: an integer source by this crate's policy, a float source by the absence
        // of specified arithmetic.
        assert!(refusal(ElementType::Int8, ElementType::Bool).contains("as a matter of policy"));
        assert!(refusal(ElementType::Float32, ElementType::Bool).contains("no arithmetic"));
        // Neither claims the conversion maps many values to one — the reasoning the
        // specification dropped, because it condemns int32 → int8 equally.
        for from in [ElementType::Int8, ElementType::Float32] {
            assert!(!refusal(from, ElementType::Bool).contains("many values to one"));
        }
        // Out of `bool` into a float: the specification governs the pair, so the message
        // attributes the refusal to this crate's coverage rather than to missing
        // arithmetic — and it carries no issue number, which would outlive the refusal.
        let bool_to_float = refusal(ElementType::Bool, ElementType::Float32);
        assert!(
            bool_to_float.contains("does not offer the conversion yet"),
            "{bool_to_float}"
        );
        assert!(!bool_to_float.contains("no row"), "{bool_to_float}");
        assert!(
            !bool_to_float.contains("#"),
            "no tracking number in a runtime error"
        );
        // An integer paired with a complex type is governed by no row either.
        assert!(refusal(ElementType::Int32, ElementType::Complex64).contains("complex"));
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

    /// The gate of a cast, by type pair.
    fn gate_of(from: ElementType, to: ElementType) -> Option<Gate> {
        Cast::plan(from, to, ElementWidth::from_type(from, None).unwrap())
            .unwrap()
            .unwrap()
            .gate()
    }

    #[test]
    fn which_conversions_need_a_survey() {
        let non_finite = |from, to| match gate_of(from, to) {
            Some(Gate::NonFinite { nan, infinity, .. }) => Some((nan, infinity)),
            Some(other) => panic!("expected a non-finite gate, got {other:?}"),
            None => None,
        };
        // A target with both: nothing to establish.
        assert_eq!(non_finite(ElementType::Float32, ElementType::Float16), None);
        // float8_e4m3 has a NaN but no infinity.
        assert_eq!(
            non_finite(ElementType::Float32, ElementType::Float8E4M3),
            Some((false, true))
        );
        // The sub-byte floats have neither.
        assert_eq!(
            non_finite(ElementType::Float32, ElementType::Float4E2M1),
            Some((true, true))
        );
        // Neither does the source: no survey, whatever the target lacks.
        assert_eq!(
            non_finite(ElementType::Float4E2M1, ElementType::Float6E2M3),
            None
        );
    }

    /// An integer target gates on its range, and the range — not the bit width — is what
    /// decides it (`element-types.md § Conversion Arithmetic`).
    #[test]
    fn an_integer_target_gates_on_its_range_not_its_width() {
        let range = |from, to| match gate_of(from, to) {
            Some(Gate::IntegerRange { min, max, .. }) => Some((min, max)),
            Some(other) => panic!("expected a range gate, got {other:?}"),
            None => None,
        };
        // Nested ranges: unconditional, and the specification's own examples.
        assert_eq!(range(ElementType::Int8, ElementType::Int32), None);
        assert_eq!(range(ElementType::Uint8, ElementType::Int16), None);
        assert_eq!(range(ElementType::Int4, ElementType::Int8), None);
        assert_eq!(range(ElementType::Uint2, ElementType::Uint4), None);
        // Widening by bit count is not widening by range, in either signedness.
        assert_eq!(
            range(ElementType::Int8, ElementType::Uint16),
            Some((0, 65535))
        );
        assert_eq!(
            range(ElementType::Uint8, ElementType::Int8),
            Some((-128, 127))
        );
        // Same width, both directions, both refused as a *question*.
        assert_eq!(
            range(ElementType::Uint32, ElementType::Int32),
            Some((-2147483648, 2147483647))
        );
        assert_eq!(
            range(ElementType::Int64, ElementType::Uint64),
            Some((0, 18446744073709551615))
        );
        // Narrowing proper.
        assert_eq!(
            range(ElementType::Int32, ElementType::Int8),
            Some((-128, 127))
        );
        // bool's domain is {0, 1}, which every integer range contains.
        for to in [
            ElementType::Int2,
            ElementType::Uint2,
            ElementType::Int8,
            ElementType::Uint64,
        ] {
            assert_eq!(range(ElementType::Bool, to), None, "bool → {to}");
        }
        // An integer source carries no NaN and no infinity, so a float target that lacks
        // either is still reached unconditionally.
        assert_eq!(gate_of(ElementType::Int8, ElementType::Float4E2M1), None);
        assert_eq!(gate_of(ElementType::Int64, ElementType::Float16), None);
    }

    /// The gate is the predicate: it refuses exactly the values outside the range, and
    /// reports the value itself.
    #[test]
    fn a_range_gate_refuses_the_value_it_found() {
        let gate = gate_of(ElementType::Int32, ElementType::Int8).unwrap();
        assert_eq!(gate.refuse(127u32 as u64), None);
        assert_eq!(gate.refuse((-128i32) as u32 as u64), None);
        assert_eq!(
            gate.refuse(128u32 as u64),
            Some(Refused::OutOfRange(128)),
            "one past the top"
        );
        assert_eq!(
            gate.refuse((-129i32) as u32 as u64),
            Some(Refused::OutOfRange(-129)),
            "one past the bottom"
        );
        // A signed source is read as two's complement, not as the raw pattern: the
        // stored bits of -1 are 0xFFFFFFFF, and the value refused by a uint8 target is
        // -1 rather than 4294967295.
        let unsigned = gate_of(ElementType::Int32, ElementType::Uint8).unwrap();
        assert_eq!(
            unsigned.refuse(0xFFFF_FFFF),
            Some(Refused::OutOfRange(-1)),
            "a negative value is not its bit pattern"
        );
        // And the widest pair, where the carrier has to be wider than 64 bits.
        let wide = gate_of(ElementType::Uint64, ElementType::Int64).unwrap();
        assert_eq!(wide.refuse(i64::MAX as u64), None);
        assert_eq!(
            wide.refuse(u64::MAX),
            Some(Refused::OutOfRange(18446744073709551615))
        );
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

        // An integer conversion is exact whenever it runs at all — out of range it is
        // refused, never approximated — so a narrowing pair is exact too, and that is
        // what lets a survey-gated plan carry the statistics it established.
        assert!(exact(ElementType::Int32, ElementType::Int8));
        assert!(exact(ElementType::Uint64, ElementType::Int8));
        assert!(exact(ElementType::Bool, ElementType::Uint8));

        // Integer → float is exact only while the target hits every integer in the
        // source's range: int16's 32768 needs 16 significand bits, which float32 has and
        // float16 does not.
        assert!(exact(ElementType::Int16, ElementType::Float32));
        assert!(!exact(ElementType::Int16, ElementType::Float16));
        assert!(exact(ElementType::Int8, ElementType::Float16));
        assert!(!exact(ElementType::Int32, ElementType::Float32));
        assert!(exact(ElementType::Int32, ElementType::Float64));
        assert!(!exact(ElementType::Int64, ElementType::Float64));
        assert!(!exact(ElementType::Uint64, ElementType::Float64));
        // And the exponent range matters as much as the mantissa: float4_e2m1 has two
        // significand bits and holds int2's -2..=1, but uint4's 15 overflows it.
        assert!(exact(ElementType::Int2, ElementType::Float4E2M1));
        assert!(!exact(ElementType::Uint4, ElementType::Float4E2M1));
        // float6_e2m3 has four significand bits and a largest finite value of 7.5, which
        // separates the two requirements: it holds every int2 exactly, and no uint4 above
        // 7 — so neither the precision nor the range alone decides a pair.
        assert!(exact(ElementType::Int2, ElementType::Float6E2M3));
        assert!(!exact(ElementType::Uint4, ElementType::Float6E2M3));
        // And int4's -8..=7 is inside float6_e3m2's reach (28) at three significand bits.
        assert!(exact(ElementType::Int4, ElementType::Float6E3M2));
    }

    /// Every value of a narrow integer type, against the range and the two's complement
    /// `element-types.md § Integer Types` and § Sub-Byte Integer Types define.
    #[test]
    fn an_integer_format_decodes_two_s_complement() {
        let int4 = IntRepr::signed(4);
        assert_eq!((int4.min(), int4.max()), (-8, 7));
        assert_eq!(int4.decode(0x8), -8);
        assert_eq!(int4.decode(0xF), -1);
        assert_eq!(int4.decode(0x7), 7);
        // The pattern is read at the declared width: nothing above bit 3 participates.
        assert_eq!(int4.decode(0xFF), -1);
        assert_eq!(int4.encode(-8), 0x8);
        assert_eq!(int4.encode(-1), 0xF);

        let int2 = IntRepr::signed(2);
        assert_eq!((int2.min(), int2.max()), (-2, 1));
        assert_eq!(int2.decode(0b10), -2);
        assert_eq!(int2.decode(0b11), -1);

        let uint64 = IntRepr::unsigned(64);
        assert_eq!(uint64.max(), u64::MAX as i128);
        assert_eq!(uint64.decode(u64::MAX), u64::MAX as i128);
        assert_eq!(uint64.encode(u64::MAX as i128), u64::MAX);

        let int64 = IntRepr::signed(64);
        assert_eq!(int64.min(), i64::MIN as i128);
        assert_eq!(int64.decode(i64::MIN as u64), i64::MIN as i128);
        assert_eq!(int64.encode(i64::MIN as i128), i64::MIN as u64);

        // bool, as the 1-bit unsigned domain § Boolean Type defines.
        let b = IntRepr::unsigned(1);
        assert_eq!((b.min(), b.max()), (0, 1));
        assert_eq!(b.decode(0), 0);
        assert_eq!(b.decode(1), 1);
    }

    /// An integer reaches a float through its own exact magnitude, so a target narrower
    /// than the `float64` carrier rounds **once** — which is the whole reason the integer
    /// path does not decode to `f64` first.
    #[test]
    fn an_integer_to_float_cast_rounds_exactly_once() {
        // 2^64 - 1024 is representable in neither float64 (54 significand bits away) nor
        // float32. Through float64 it would round to 2^64, and 2^64 in float32 is the tie
        // at the top of the range... so the two paths are compared directly: the exact
        // integer is nearer to float32's 2^64 - 2^40 than the carrier's rounded value
        // would suggest.
        let value: i128 = (1i128 << 64) - 1024;
        let f32_direct = FloatRepr::F32.encode_int(value);
        // What a float64 intermediate would produce, for contrast.
        let via_f64 = FloatRepr::F32.encode(value as f64);
        // float32's quantum at 2^63 is 2^40, far above 1024, so both land on 2^64 here —
        // the formats are too far apart for this value to separate them.
        assert_eq!(FloatRepr::F32.decode(f32_direct), 2f64.powi(64));
        assert_eq!(FloatRepr::F32.decode(via_f64), 2f64.powi(64));

        // The separating case is a target whose grid is fine enough to see the tie the
        // carrier destroys. float64's quantum at 2^63 is 2^10 = 1024, so 2^63 + 512 is
        // exactly the tie between 2^63 and 2^63 + 1024: ties-to-even takes 2^63. One
        // more unit above the tie must round *up* instead, and only the exact integer
        // can tell the two apart.
        let tie: i128 = (1i128 << 63) + 512;
        assert_eq!(
            FloatRepr::F64.decode(FloatRepr::F64.encode_int(tie)),
            2f64.powi(63)
        );
        assert_eq!(
            FloatRepr::F64.decode(FloatRepr::F64.encode_int(tie + 1)),
            2f64.powi(63) + 1024.0
        );

        // An integer zero is a positive zero: no integer type has a negative one.
        assert_eq!(FloatRepr::F32.encode_int(0), 0);
        // A negative integer keeps its sign.
        assert_eq!(FloatRepr::F32.decode(FloatRepr::F32.encode_int(-3)), -3.0);
    }

    /// Every integer a small float target can hold, and the overflow behaviour of the
    /// ones it cannot — § Overflow applied to an integer source.
    #[test]
    fn an_integer_past_a_float_target_overflows_as_the_target_declares() {
        // float8_e5m2 has an infinity, and uint16's 65535 is past its 57344 maximum...
        // but below `2^(emax+1)` = 2^16, so § Overflow rounds it to the largest finite
        // value rather than to the infinity.
        let e5m2 = FloatRepr::F8E5M2;
        assert_eq!(e5m2.decode(e5m2.encode_int(57344)), 57344.0);
        assert_eq!(e5m2.decode(e5m2.encode_int(61439)), 57344.0);
        // 61440 is the tie between 57344 and 2^16, and ties-to-even takes it up — out of
        // the format's reach, so it becomes the infinity.
        assert_eq!(e5m2.decode(e5m2.encode_int(61440)), f64::INFINITY);
        assert_eq!(e5m2.decode(e5m2.encode_int(65535)), f64::INFINITY);
        assert_eq!(e5m2.decode(e5m2.encode_int(-65535)), f64::NEG_INFINITY);

        // float4_e2m1 has no infinity, so the same magnitudes saturate instead.
        let f4 = FloatRepr::F4E2M1;
        assert_eq!(f4.decode(f4.encode_int(6)), 6.0);
        assert_eq!(f4.decode(f4.encode_int(7)), 6.0);
        assert_eq!(f4.decode(f4.encode_int(127)), 6.0);
        assert_eq!(f4.decode(f4.encode_int(-127)), -6.0);
        // And its grid is coarse enough to round between: 5 is the tie between 4
        // (mantissa 0) and 6 (mantissa 1), so ties-to-even takes 4.
        assert_eq!(f4.decode(f4.encode_int(5)), 4.0);
        assert_eq!(f4.decode(f4.encode_int(3)), 3.0);
    }

    /// Every integer type's whole range through every float target that can hold it, and
    /// a sweep of the ones that cannot — checked against `f64`'s own arithmetic where
    /// `f64` is exact, which is every integer below 2^53.
    #[test]
    fn integer_to_float_agrees_with_exact_arithmetic() {
        for (ty, repr) in [
            (ElementType::Int8, IntRepr::signed(8)),
            (ElementType::Uint8, IntRepr::unsigned(8)),
            (ElementType::Int4, IntRepr::signed(4)),
            (ElementType::Uint4, IntRepr::unsigned(4)),
            (ElementType::Int2, IntRepr::signed(2)),
            (ElementType::Uint2, IntRepr::unsigned(2)),
        ] {
            for dst in [
                FloatRepr::F64,
                FloatRepr::F32,
                FloatRepr::F16,
                FloatRepr::BF16,
            ] {
                for value in repr.min()..=repr.max() {
                    // Every one of these ranges is inside float16's exact integers
                    // (2^11) except uint8's 128..=255, which bfloat16 also rounds — so
                    // the oracle is `dst.encode` of the exactly-converted f64, which is
                    // the one rounding either path performs.
                    assert_eq!(
                        dst.encode_int(value),
                        dst.encode(value as f64),
                        "{ty} {value} → {dst:?}"
                    );
                }
            }
        }
    }

    /// Exactness of an integer → float cast, decided by brute force rather than by a
    /// predicate: every value of every enumerable integer type, into every float target,
    /// converted and decoded back.
    ///
    /// This **is** the definition — a cast is exact when no value moves — so it is an
    /// oracle for `is_exact` rather than a restatement of it. It is what catches a
    /// predicate that conflates two independent requirements: `int2` → `float6_e2m3` is
    /// exact (four significand bits hold -2..=1) although the target's largest exponent
    /// is below its own significand width, and `uint4` → `float6_e2m3` is not (15 is
    /// past 7.5) although its significand would hold it.
    #[test]
    fn integer_to_float_exactness_is_decided_by_the_values() {
        let sources = [
            (ElementType::Int2, IntRepr::signed(2)),
            (ElementType::Uint2, IntRepr::unsigned(2)),
            (ElementType::Int4, IntRepr::signed(4)),
            (ElementType::Uint4, IntRepr::unsigned(4)),
            (ElementType::Int8, IntRepr::signed(8)),
            (ElementType::Uint8, IntRepr::unsigned(8)),
        ];
        let targets = [
            (ElementType::Float4E2M1, FloatRepr::F4E2M1),
            (ElementType::Float6E2M3, FloatRepr::F6E2M3),
            (ElementType::Float6E3M2, FloatRepr::F6E3M2),
            (ElementType::Float8E4M3, FloatRepr::F8E4M3),
            (ElementType::Float8E5M2, FloatRepr::F8E5M2),
            (ElementType::Float16, FloatRepr::F16),
            (ElementType::BFloat16, FloatRepr::BF16),
            (ElementType::Float32, FloatRepr::F32),
            (ElementType::Float64, FloatRepr::F64),
        ];
        for (src_ty, src) in sources {
            for (dst_ty, dst) in targets {
                let every_value_survives = (src.min()..=src.max())
                    .all(|value| dst.decode(dst.encode_int(value)) == value as f64);
                let cast = Cast::plan(
                    src_ty,
                    dst_ty,
                    ElementWidth::from_type(src_ty, None).unwrap(),
                )
                .unwrap()
                .unwrap();
                assert_eq!(
                    cast.is_exact(),
                    every_value_survives,
                    "{src_ty} → {dst_ty}: the predicate disagrees with the values"
                );
            }
        }
    }

    /// The two extremes no enumeration reaches, against every float target: `uint64`'s
    /// maximum and `int64`'s minimum.
    ///
    /// `int64::MIN` is `-2^63`, a power of two, so it is exact in any format whose
    /// exponent reaches it however few significand bits it has — `float8_e5m2` included.
    /// `uint64::MAX` is `2^64 - 1`, which needs 64 of them, so every target rounds it;
    /// where the rounded value is past the target's reach it overflows instead.
    #[test]
    fn the_widest_integer_extremes_convert_as_the_target_allows() {
        let min = i64::MIN as i128;
        let max = u64::MAX as i128;

        // float64 holds 2^63 exactly and rounds 2^64 - 1 up to 2^64.
        assert_eq!(
            FloatRepr::F64.decode(FloatRepr::F64.encode_int(min)),
            -9.223372036854776e18
        );
        assert_eq!(
            FloatRepr::F64.decode(FloatRepr::F64.encode_int(max)),
            2f64.powi(64)
        );
        // float32's emax is 127, so both are within its range.
        assert_eq!(
            FloatRepr::F32.decode(FloatRepr::F32.encode_int(min)),
            -(2f64.powi(63))
        );
        assert_eq!(
            FloatRepr::F32.decode(FloatRepr::F32.encode_int(max)),
            2f64.powi(64)
        );
        // float16's emax is 15: 2^63 is far past it, and it has an infinity.
        assert_eq!(
            FloatRepr::F16.decode(FloatRepr::F16.encode_int(min)),
            f64::NEG_INFINITY
        );
        assert_eq!(
            FloatRepr::F16.decode(FloatRepr::F16.encode_int(max)),
            f64::INFINITY
        );
        // float8_e5m2's emax is 15 too, with an infinity; e4m3's is 8 with none, so it
        // saturates at its largest finite value instead.
        assert_eq!(
            FloatRepr::F8E5M2.decode(FloatRepr::F8E5M2.encode_int(min)),
            f64::NEG_INFINITY
        );
        assert_eq!(
            FloatRepr::F8E4M3.decode(FloatRepr::F8E4M3.encode_int(min)),
            -448.0
        );
        assert_eq!(
            FloatRepr::F8E4M3.decode(FloatRepr::F8E4M3.encode_int(max)),
            448.0
        );
        // bfloat16 has float32's exponent range and eight significand bits: in range,
        // and rounded.
        assert_eq!(
            FloatRepr::BF16.decode(FloatRepr::BF16.encode_int(min)),
            -(2f64.powi(63))
        );
        assert_eq!(
            FloatRepr::BF16.decode(FloatRepr::BF16.encode_int(max)),
            2f64.powi(64)
        );

        // None of these pairs is exact, and the predicate agrees.
        for (src_ty, dst_ty) in [
            (ElementType::Int64, ElementType::Float64),
            (ElementType::Uint64, ElementType::Float64),
            (ElementType::Int64, ElementType::Float16),
        ] {
            let cast = Cast::plan(
                src_ty,
                dst_ty,
                ElementWidth::from_type(src_ty, None).unwrap(),
            )
            .unwrap()
            .unwrap();
            assert!(!cast.is_exact(), "{src_ty} → {dst_ty}");
        }
    }

    /// An integer-to-integer conversion reproduces the value, at every width and both
    /// signednesses — the one thing § Conversion Arithmetic requires of it.
    #[test]
    fn an_integer_to_integer_cast_reproduces_the_value() {
        let convert = |from: ElementType, to: ElementType, bits: u64| {
            Cast::plan(from, to, ElementWidth::from_type(from, None).unwrap())
                .unwrap()
                .unwrap()
                .convert(bits)
        };
        // Sign extension on the way up, and the same value on the way down.
        assert_eq!(
            convert(ElementType::Int8, ElementType::Int32, 0xFF),
            0xFFFF_FFFF
        );
        assert_eq!(
            convert(ElementType::Int32, ElementType::Int8, 0xFFFF_FFFF),
            0xFF
        );
        // Across signedness, inside the range.
        assert_eq!(convert(ElementType::Int8, ElementType::Uint16, 100), 100);
        assert_eq!(convert(ElementType::Uint8, ElementType::Int8, 127), 127);
        // Sub-byte, both signednesses: the value is what is carried, not the pattern.
        assert_eq!(convert(ElementType::Int4, ElementType::Int8, 0xF), 0xFF);
        assert_eq!(
            convert(ElementType::Int4, ElementType::Int32, 0x8),
            0xFFFF_FFF8
        );
        assert_eq!(convert(ElementType::Uint4, ElementType::Uint8, 0xF), 0x0F);
        assert_eq!(convert(ElementType::Int8, ElementType::Int4, 0xFF), 0xF);
        assert_eq!(convert(ElementType::Int2, ElementType::Int8, 0b11), 0xFF);
        // bool, whose 1 is true and whose 0 is false.
        assert_eq!(convert(ElementType::Bool, ElementType::Int8, 1), 1);
        assert_eq!(convert(ElementType::Bool, ElementType::Int8, 0), 0);
        assert_eq!(convert(ElementType::Bool, ElementType::Int32, 1), 1);
        // The widest pair, where the carrier is what makes it work.
        assert_eq!(
            convert(ElementType::Uint64, ElementType::Int64, i64::MAX as u64),
            i64::MAX as u64
        );
        // An out-of-range value never reaches the encoder — the survey refuses the
        // conversion first — which is why `IntRepr::encode` asserts rather than masks.
        assert_eq!(convert(ElementType::Int64, ElementType::Uint64, 42), 42);
    }
}
