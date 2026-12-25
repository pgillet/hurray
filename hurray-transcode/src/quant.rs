//! Quantization: a float tensor encoded as the quanta a scheme's parameters scale.
//!
//! The inverse of [`crate::dequant`], and not its mirror image. A dequantization has one
//! answer; a quantization has a *family* of them, since any scale and zero point produce a
//! conforming tensor. The specification splits the two halves and this module implements
//! the half it pins.
//!
//! # The arithmetic
//!
//! `quantization.md § Quantization Arithmetic` states the affine mapping, and
//! `quantization/nf4.md` and `quantization/mxfp.md` each carry a § Quantization Formula:
//!
//! | Scheme | Quantum stored for a value `x` |
//! |---|---|
//! | per-tensor / per-channel / per-block affine | `clamp(rne(x / s) + z, q_min, q_max)` |
//! | NF4 | the code whose grid entry is nearest `x / s`, ties to the even code |
//! | MXFP | `x / 2^(e - 127)`, encoded in the storage type |
//!
//! `element-types.md § Rounding` governs the division by the scale, and
//! `quantization.md § Source Normalization` refuses a NaN or an infinity outright: no
//! scheme's forward mapping defines an image for one, and clamping it to a finite value is
//! the substitution § Non-Finite Values forbids. That is a rule about the forward
//! conversion; what a storage type's own patterns may hold, and what decoding them yields,
//! are separate questions ([#339](https://github.com/pgillet/hurray/issues/339)).
//!
//! Two parts of that table are decisions the format now records, having been this crate's
//! until [#335](https://github.com/pgillet/hurray/issues/335) closed. The zero point is
//! added **after** the rounding, because `z` is an exact integer and folding it into the
//! quotient would round the sum rather than the division § Rounding names. And the division
//! is `float32`, the source value narrowed to `float32` first where it was wider: a
//! quantized tensor's logical value *is* a `float32` — that is what every dequantization
//! formula produces — so a `float64` source reaches its quanta through `float32` whatever
//! an implementation does, and rounding once at the end would make the pair of directions
//! disagree about the value they denote.
//!
//! What the format deliberately leaves open is the **derivation** of the parameters
//! (§ Parameter Derivation), which is the subject of the next section.
//!
//! # Where the parameters come from, which decides what clipping means
//!
//! ADR-044 § 9 settles clipping by provenance rather than by a flag:
//!
//! - **Derived** here from a survey of the data — [`Quant::derive`] — in which case
//!   nothing can clip: the scale covers the surveyed range by construction, verified in
//!   the arithmetic that will actually run rather than argued about in the reals.
//! - **Supplied** by the caller, in which case a value outside the range the parameters
//!   describe saturates, and the run **counts** how many did
//!   ([`crate::RunReport::saturated_elements`]). A caller that chose a percentile range
//!   chose its clipping; what § 9 refuses is clipping nobody can observe.

use hurray_core::{
    validate_axis, ElementType, Mxfp, Nf4, PerBlockAffine, PerChannelAffine, PerTensorAffine,
    QuantizationDescriptor, Shape, NF4_LUT,
};

use crate::cast::{value_form, FloatRepr, Gate, IntRepr, Storage, ValueForm};
use crate::dest::DestinationBytes;
use crate::error::{Error, Exhausted, Result};
use crate::scheme::{invalid_storage, quantum_of, scale_repr, Kind, Quantum};
use crate::slots::{Grouping, SlotMap};
use crate::width::ElementWidth;

/// A planned quantization: how a source value is read, what it becomes, and which
/// parameters govern it.
#[derive(Debug, Clone)]
pub(crate) struct Quant {
    /// What the descriptors determined: how the source is read, what the quantum is, and
    /// which scheme governs it.
    encoding: Encoding,
    /// The parameters, and how an index selects one.
    values: Values,
}

/// The parameters a scheme quantizes against.
///
/// Carried by value rather than read from a buffer, which is the structural difference
/// from [`crate::dequant`]: the parameters are an *input* to a quantization, and the run
/// writes them into the output's parameter buffers beside the quanta. A derived
/// quantization has them only after its survey, which is why that survey produces the
/// plan rather than merely approving one.
#[derive(Debug, Clone)]
pub(crate) enum Values {
    /// Per-tensor affine, whose scale and zero point are descriptor *fields*.
    Tensor { scale: f32, zero_point: i32 },
    /// A derived quantization before its survey: the parameters are a function of the
    /// data, so there are none yet.
    ///
    /// This arm exists so that a pre-survey plan is a well-formed value rather than a
    /// placeholder scale someone later mistakes for a derivation. It never reaches a run:
    /// it lives inside a [`crate::SurveyPlan`], whose only exit is
    /// [`crate::SurveyPlan::survey`], and that replaces it. Were a bug to run it anyway,
    /// what follows is what ADR-044 § 4 promises of any broken precondition — a **wrong
    /// value**, from an identity mapping, and never a write outside a destination.
    Uncalibrated {
        /// Whether the scheme's parameters are indexed, which decides whether an element's
        /// quantum depends on where it is. Carried because a pre-survey plan is asked that
        /// question — [`Quant::value_depends_on_index`] — before any parameter exists, and
        /// answering it from the absent arrays is how a broadcast collapse would come to
        /// discard values that differ.
        indexed: bool,
    },
    /// Every other scheme, one entry per slot.
    Indexed {
        slots: SlotMap,
        scale: Scales,
        /// Absent for a symmetric scheme, and for NF4 and MXFP, which have none.
        zero_point: Option<Vec<i32>>,
    },
}

/// A scheme's scales, in the form its buffer stores.
///
/// # The canonicalisation invariant
///
/// **Every value here is exactly what the parameter buffer will hold**, already round
/// tripped through the scheme's own `scale_type_tag`. That is not tidiness: per-block
/// affine may store its scales in `float16` or `bfloat16`, and quantizing against an `f32`
/// scale while *publishing* its rounded form means the encoder and every conforming reader
/// use different numbers. A supplied scale of `1.0004` stores as `float16` `1.0`, and the
/// quantum for `1.5003` is 1 against the first and 2 against the second — a wrong stored
/// quantum, not a rounding difference (finding Q336-04).
///
/// So [`Scales::canonical`] is the only constructor: it encodes and decodes before anything
/// reads a value, and validity is checked on the result rather than on the request.
#[derive(Debug, Clone)]
pub(crate) enum Scales {
    /// An affine or NF4 scale, held as the `float32` its stored form decodes to and written
    /// in the scheme's own `scale_type_tag`.
    Float { repr: FloatRepr, values: Vec<f32> },
    /// MXFP's shared exponent, one `float8_e8m0` byte per block.
    SharedExponent(Vec<u8>),
}

impl Scales {
    /// Scales as their stored form denotes them: each encoded into `repr` and decoded back,
    /// so that [`Values::at`] and [`Scales::encode`] cannot disagree.
    fn canonical(repr: FloatRepr, values: impl IntoIterator<Item = f32>) -> Self {
        Scales::Float {
            repr,
            values: values
                .into_iter()
                .map(|value| canonical_scale(repr, value))
                .collect(),
        }
    }

    /// Every scale, for validation. Empty for MXFP, whose shared exponents are validated
    /// as bytes.
    fn values(&self) -> &[f32] {
        match self {
            Scales::Float { values, .. } => values,
            Scales::SharedExponent(_) => &[],
        }
    }

    /// The entries, little-endian, as the parameter buffer holds them.
    fn encode(&self) -> Vec<u8> {
        match self {
            Scales::Float { repr, values } => {
                let width = repr.byte_width();
                let mut out = Vec::with_capacity(values.len() * width);
                for &value in values {
                    let bits = repr.encode(f64::from(value));
                    out.extend_from_slice(&bits.to_le_bytes()[..width]);
                }
                out
            }
            Scales::SharedExponent(bytes) => bytes.clone(),
        }
    }
}

/// `value` as its stored `repr` denotes it: encoded and decoded back.
///
/// The round trip is the point — see [`Scales`]. For a `float32` `repr` it is the identity,
/// which is why the schemes that lock `scale_type_tag` to `float32` are unaffected.
fn canonical_scale(repr: FloatRepr, value: f32) -> f32 {
    repr.decode(repr.encode(f64::from(value))) as f32
}

/// Bytes one zero point occupies, whatever the storage type's width
/// (`quantization/per-channel-affine.md § Referenced Buffers`).
const ZERO_POINT_BYTES: usize = 4;

impl Values {
    /// The bytes of each parameter buffer this scheme references, in the order the output
    /// buffer table carries them: scales, then an explicit zero-point array.
    ///
    /// Empty for per-tensor affine, whose parameters are descriptor fields.
    pub(crate) fn parameter_buffers(&self) -> Vec<Vec<u8>> {
        match self {
            Values::Tensor { .. } | Values::Uncalibrated { .. } => Vec::new(),
            Values::Indexed {
                scale, zero_point, ..
            } => {
                let mut buffers = vec![scale.encode()];
                if let Some(zero_points) = zero_point {
                    let mut bytes = Vec::with_capacity(zero_points.len() * ZERO_POINT_BYTES);
                    for &z in zero_points {
                        bytes.extend_from_slice(&z.to_le_bytes());
                    }
                    buffers.push(bytes);
                }
                buffers
            }
        }
    }

    /// Parameters an affine mapping leaves alone, which every scheme accepts as a
    /// descriptor field: used where a descriptor must exist before its parameters do.
    pub(crate) const fn identity_tensor() -> (f32, i32) {
        (1.0, 0)
    }

    /// The pair a per-tensor descriptor carries, or the identity where the scheme keeps
    /// its parameters in buffers and the descriptor has no pair to carry.
    fn tensor_pair(&self) -> (f32, i32) {
        match self {
            Values::Tensor { scale, zero_point } => (*scale, *zero_point),
            Values::Uncalibrated { .. } | Values::Indexed { .. } => Self::identity_tensor(),
        }
    }

    /// The scale and zero point at one parameter slot.
    #[inline]
    fn at_slot(&self, slot: usize) -> (f32, i128) {
        match self {
            Values::Tensor { scale, zero_point } => (*scale, i128::from(*zero_point)),
            Values::Uncalibrated { .. } => (SUBSTITUTE_SCALE, 0),
            Values::Indexed {
                scale, zero_point, ..
            } => {
                let scale = match scale {
                    // Indexing rather than `get`: every slot is below the count the arrays
                    // were built from, which `SlotMap`'s own test establishes over the same
                    // strides that produced it.
                    Scales::Float { values, .. } => values[slot],
                    Scales::SharedExponent(bytes) => hurray_core::Mxfp::scale_value(bytes[slot]),
                };
                (
                    scale,
                    zero_point.as_ref().map_or(0, |z| i128::from(z[slot])),
                )
            }
        }
    }

    /// The scale and zero point governing logical index `idx`.
    ///
    /// Resolves the slot and delegates: one parameter lookup, not two descriptions of the
    /// same one.
    #[inline]
    fn at(&self, idx: &[u64]) -> (f32, i128) {
        let slot = match self {
            Values::Indexed { slots, .. } => slots.slot(idx) as usize,
            // Neither arm has slots; `at_slot` ignores the index for both.
            Values::Tensor { .. } | Values::Uncalibrated { .. } => 0,
        };
        self.at_slot(slot)
    }
}

/// What one element's quantization did, which the affine and MXFP paths report so that a
/// run can count saturation without a second pass (ADR-044 § 9).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Quantized {
    pub(crate) bits: u64,
    /// Whether the computed quantum fell outside the storage range and was clamped to
    /// reach it. **Not** whether it landed on an endpoint: a value that quantizes to
    /// exactly `127` has been represented, not clipped, and a counter that fired on it
    /// would grow with how well the range fits the data.
    pub(crate) saturated: bool,
}

impl Quant {
    /// The first of `axes` whose collapse would change a parameter slot, if any. See
    /// [`Encoding::slot_affecting`].
    pub(crate) fn slot_affecting(&self, axes: &[u32]) -> Option<u32> {
        self.encoding.slot_affecting(axes)
    }

    /// How the quantum is written.
    pub(crate) fn dst_storage(&self) -> Storage {
        self.encoding.dst
    }

    /// Byte size of each parameter buffer this scheme's output carries. See
    /// [`Encoding::parameter_sizes`].
    pub(crate) fn parameter_sizes(&self) -> Result<Vec<u64>> {
        self.encoding.parameter_sizes()
    }

    /// The bytes of each of those buffers. See [`Values::parameter_buffers`].
    pub(crate) fn parameter_buffers(&self) -> Vec<Vec<u8>> {
        self.values.parameter_buffers()
    }

    /// The quantization descriptor the output tensor carries.
    pub(crate) fn descriptor(
        &self,
        scale_buffer: u32,
        zero_point_buffer: u32,
    ) -> Result<QuantizationDescriptor> {
        self.encoding
            .descriptor(&self.values, scale_buffer, zero_point_buffer)
    }

    /// Never: every scheme's storage is coarser than the float it encodes, so the loss is
    /// the target representation's own and the source's statistics are dropped
    /// (ADR-044 § 7).
    pub(crate) fn is_exact(&self) -> bool {
        false
    }

    /// The quantum that stands for the value `x`.
    #[inline]
    pub(crate) fn quantize(&self, x: f64, idx: &[u64]) -> Quantized {
        quantize_with(self.encoding.kind, x, self.values.at(idx))
    }

    /// Writes one quantum into the destination.
    #[inline]
    pub(crate) fn write<D: DestinationBytes>(&self, dst: &mut D, at: usize, bits: u64) {
        self.encoding.dst.write(dst, at, 0, bits);
    }

    /// Reads the source element at `at` as the value it denotes.
    #[inline]
    pub(crate) fn read(&self, data: &[u8], at: usize) -> f64 {
        self.encoding.read_value(data, at)
    }

    /// How the source element is read, so a survey can probe its bits.
    pub(crate) fn src_storage(&self) -> Storage {
        self.encoding.src
    }

    /// What a survey must establish before any scheme may quantize: that the data holds
    /// no NaN and no infinity.
    ///
    /// Unconditional, for every scheme. No scheme's storage represents either value —
    /// `element-types.md § Non-Finite Values` names "the storage of every quantization
    /// scheme" among the targets that accept no non-finite source at all — and a
    /// non-finite value also makes a derived range non-finite, so there would be no usable
    /// scale to derive from it either (ADR-044 § 15).
    pub(crate) fn gate(&self) -> Gate {
        self.encoding.gate()
    }

    /// Whether an element's quantum depends on **where** it is as well as on its value.
    ///
    /// True for every scheme whose parameters are indexed, which is every scheme but
    /// per-tensor affine. Two elements of equal value in different blocks quantize to
    /// different quanta, so a broadcast collapse over them is not value-preserving — the
    /// mirror of the rule [`crate::dequant::Dequant::value_depends_on_index`] states for
    /// the other direction.
    pub(crate) fn value_depends_on_index(&self) -> bool {
        match self.values {
            Values::Tensor { .. } => false,
            Values::Indexed { .. } => true,
            Values::Uncalibrated { indexed } => indexed,
        }
    }
}

/// The quantum that stands for `x` under one slot's parameters.
///
/// A free function of exactly what the arithmetic needs — the scheme's kind, the value,
/// and the parameter pair — so that the derived-plan verifier can call the run's own
/// encoding without owning a [`Quant`], and therefore without a copy of every parameter
/// array. Building one per slot to evaluate two scalar endpoints made verification
/// quadratic in the slot count: a 4096×4096 NF4 weight matrix has 262,144 blocks and a
/// 1 MiB scale array, which is 256 GiB of cumulative copying for two multiplications per
/// block (finding Q336-15).
#[inline]
pub(crate) fn quantize_with(kind: Kind, x: f64, (scale, zero_point): (f32, i128)) -> Quantized {
    // The source value in the division's own precision. A `float64` source narrows
    // here, once, under § Rounding — see this module's header for why the division is
    // not evaluated in `float64` instead. The survey has already refused any value this
    // narrowing would turn non-finite.
    let x = x as f32;
    match kind {
        Kind::Affine(repr) => {
            let quantum = round_to_integer(x / scale);
            clamp_to(quantum.saturating_add(zero_point), repr)
        }
        Kind::Nf4 => nearest_grid_code(x, scale),
        Kind::Mxfp(quantum) => {
            let scaled = x / scale;
            // A finite value divided by a valid but tiny shared exponent overflows
            // `float32` — `4.0 / 2^-126` does — and no storage type here encodes an
            // infinity. It saturates at the storage edge of its own sign, counted,
            // rather than reaching an encoder whose precondition is a finite input
            // (finding Q336-05).
            if !scaled.is_finite() {
                return saturate_to_edge(scaled, quantum);
            }
            match quantum {
                Quantum::Int(repr) => clamp_to(round_to_integer(scaled), repr),
                Quantum::Float(repr) => encode_finite(scaled, repr),
            }
        }
    }
}

/// `value` rounded to an integer, to nearest with ties to even
/// (`element-types.md § Rounding`).
///
/// Returns `i128` so that the zero point can be added exactly afterwards; a non-finite
/// quotient — which a tiny supplied scale can produce from a finite value — saturates the
/// conversion and is then clamped into the storage range, which is the saturation § 9
/// counts.
#[inline]
fn round_to_integer(value: f32) -> i128 {
    value.round_ties_even() as i128
}

/// `quantum` clamped into `repr`'s range, reporting whether it had to be.
#[inline]
fn clamp_to(quantum: i128, repr: IntRepr) -> Quantized {
    let clamped = quantum.clamp(repr.min(), repr.max());
    Quantized {
        bits: repr.encode(clamped),
        saturated: clamped != quantum,
    }
}

/// `value` encoded in `repr`, with an overflow saturated to the largest finite magnitude
/// rather than becoming an infinity.
///
/// MXFP's storage holds a factor of a finite logical value, so an infinity there would
/// denote a value the scheme cannot mean — `element-types.md § Overflow`'s infinity arm is
/// about a *float target*, and the target here is a quantized tensor.
///
/// **Whether it overflowed comes from the encoder, not from the result.** § Overflow already
/// clamps a finite overflow to the largest finite magnitude for a format with no infinity,
/// so "the result decodes to something finite" is true of a clamped value too — testing that
/// is how every element of a `float4_e2m1` block came to be clipped from 7.5 to 6.0 with a
/// reported saturation count of zero (finding Q336-05).
#[inline]
fn encode_finite(value: f32, repr: FloatRepr) -> Quantized {
    let (bits, overflowed) = repr.encode_checked(f64::from(value));
    if !overflowed {
        return Quantized {
            bits,
            saturated: false,
        };
    }
    Quantized {
        bits: repr.encode(largest_finite(repr).copysign(f64::from(value))),
        saturated: true,
    }
}

/// The storage edge of `value`'s sign, for a quotient that is not finite at all.
///
/// A NaN has no sign to follow and no magnitude to saturate towards, so it takes zero —
/// which is the honest answer for the `0 / 0` that is the only way to reach it from the
/// finite data a survey admits.
#[inline]
fn saturate_to_edge(value: f32, quantum: Quantum) -> Quantized {
    let bits = match (quantum, value.is_nan()) {
        (Quantum::Int(repr), true) => repr.encode(0),
        (Quantum::Float(repr), true) => repr.encode(0.0),
        (Quantum::Int(repr), false) => {
            repr.encode(if value > 0.0 { repr.max() } else { repr.min() })
        }
        (Quantum::Float(repr), false) => {
            repr.encode(largest_finite(repr).copysign(f64::from(value)))
        }
    };
    Quantized {
        bits,
        saturated: true,
    }
}

/// The code whose NF4 grid entry is nearest `x / scale`, ties to the even code, with the
/// saturation that reaching an endpoint from *outside* the grid implies.
///
/// # Why the endpoints are answered before the search
///
/// The grid spans `[-1, 1]`, so a quotient outside it saturates at an endpoint — and the
/// nearest-entry search cannot be trusted to find that endpoint. Every distance is computed
/// in `float32`, and for a large enough quotient all sixteen of them round to the *same*
/// value: the tie rule then fires sixteen times and keeps the last even code, 14, whose
/// entry is `+0.72…`. A quotient of `-1e10` came back as a **positive** number that way
/// (finding Q336-06), and an overflowed quotient is worse still, every distance being
/// infinite.
///
/// So the two ends are answered directly — which is also the only place saturation can arise
/// — and the search runs on the interior, where the distances mean something.
#[inline]
fn nearest_grid_code(x: f32, scale: f32) -> Quantized {
    // A zero scale is NF4's valid encoding of an all-zero block (`nf4.md`), and every value
    // it can represent is a zero: the grid times zero is a zero whatever the code. So the
    // quotient is not formed at all — it would be a NaN for `x = 0` and an infinity
    // otherwise — and the only question left is *which* zero, which the sign bits settle:
    // a product's zero sign is the exclusive or of its operands', so the grid's own `+0.0`
    // (code 7) carries the scale's sign and the negative entry nearest zero (code 6)
    // carries the opposite one. Taking the half that matches `x` keeps a signed zero that
    // these parameters can represent exactly — code 7 unconditionally dropped it, which is
    // a loss belonging to the conversion rather than to the representation (ADR-044 § 1,
    // and PR #338's round-4 review). A **non-zero** value is still clipped to zero, which
    // is saturation however small it was, and takes its own sign there too.
    if scale == 0.0 {
        let signs_agree = x.is_sign_negative() == scale.is_sign_negative();
        return Quantized {
            bits: if signs_agree {
                NF4_ZERO_CODE
            } else {
                NF4_NEAREST_NEGATIVE_CODE
            },
            saturated: x != 0.0,
        };
    }
    // A negative zero survives some **non-zero** scales too, and the nearest-grid rule
    // would drop it: the quotient is `-0.0`, code 7's entry is the nearest at distance
    // zero, and its product is `+0.0`. But a small enough scale makes a negative entry's
    // product underflow — `2^-149 * nf4[6]` rounds to `-0.0` — so the sign is representable
    // after all, which round 4 of PR #338's review established and round 5 found asserted
    // the other way in the specification. Code 6 is both the test and the answer: its
    // magnitude is the least of the negative entries, so if its product does not round to a
    // zero, no other negative code's does either.
    if x == 0.0 && x.is_sign_negative() {
        let candidate = scale * NF4_LUT[NF4_NEAREST_NEGATIVE_CODE as usize];
        if candidate == 0.0 && candidate.is_sign_negative() {
            return Quantized {
                bits: NF4_NEAREST_NEGATIVE_CODE,
                saturated: false,
            };
        }
    }
    let target = x / scale;
    if target < -1.0 {
        return Quantized {
            bits: 0,
            saturated: true,
        };
    }
    if target > 1.0 {
        return Quantized {
            bits: (NF4_LUT.len() - 1) as u64,
            saturated: true,
        };
    }
    let mut best = 0usize;
    let mut best_distance = f32::INFINITY;
    for (code, &level) in NF4_LUT.iter().enumerate() {
        let distance = (level - target).abs();
        // Strictly nearer wins, and an exact tie keeps the **even code**. The grid is not
        // uniform, so the rule has to be chosen rather than inherited from a uniform one:
        // ties-to-even on the stored code is the rule IEEE 754 applies to a stored
        // significand, which is what `element-types.md § Rounding` names for every other
        // narrowing this crate performs. A tie needs the pair's midpoint to be an `f32`
        // itself, which it is not for every pair — between codes 0 and 1 it is not, so
        // this branch never fires there (PR #338's review corrected the claim that every
        // adjacent midpoint is reachable).
        // "The lower of the two" would not be it — code 1 is the lower of the pair (1, 2)
        // and the odd one.
        if distance < best_distance || (distance == best_distance && code.is_multiple_of(2)) {
            best = code;
            best_distance = distance;
        }
    }
    Quantized {
        // Inside the grid's span, so nothing was clipped to get here — an exact `±1.0`
        // included, which is represented rather than saturated.
        bits: best as u64,
        saturated: false,
    }
}

/// The grid entry that is `0.0`, which is NF4's representation of an all-zero block.
const NF4_ZERO_CODE: u64 = 7;

/// The negative grid entry of least magnitude, which is the zero-signed counterpart of
/// [`NF4_ZERO_CODE`] under a zero scale: their products carry opposite zero signs.
///
/// "Least magnitude" rather than an arbitrary negative code, because the rest of this
/// encoder picks the nearest entry, and every negative code is equally exact here.
/// `the_negative_entry_nearest_zero_is_code_six` pins the index against the grid.
const NF4_NEAREST_NEGATIVE_CODE: u64 = 6;

/// The largest finite magnitude `repr` represents, decoded through the same `FloatRepr`
/// that will re-encode it so the two cannot disagree about it.
fn largest_finite(repr: FloatRepr) -> f64 {
    repr.decode(repr.max_finite())
}

// ── Planning ──────────────────────────────────────────────────────────────────

/// A quantization resolved from the descriptors alone: everything except the parameter
/// values.
///
/// Its own type rather than a `Quant` with the values absent, so that "a quantization
/// whose scale has not been decided" cannot reach the run loop. A supplied-parameter
/// target turns this into a [`Quant`] at plan time; a derived one only after its survey,
/// which is what makes that survey *produce* the plan rather than approve one
/// (ADR-044 § 8).
#[derive(Debug, Clone)]
pub(crate) struct Encoding {
    src: Storage,
    src_repr: FloatRepr,
    kind: Kind,
    dst: Storage,
    scheme: QuantizationScheme,
    /// Absent for per-tensor affine, whose one pair governs every element.
    slots: Option<SlotMap>,
}

/// The quantized representation a [`crate::Target`] asks for: a scheme and its structural
/// fields, without its parameters.
///
/// The parameters are deliberately absent. Which scheme a tensor carries, on which axis
/// and in blocks of what size are properties of the *representation*, decided before any
/// byte is read; the scale and zero point are either derived from the data or supplied
/// separately, and ADR-044 § 9 makes that difference decide what clipping means.
///
/// The **storage type** is absent too: it is the output tensor's `type_tag`, which
/// [`crate::Target::element_type`] already names. A quantization target without one asks
/// to quantize into the source's own float type, which no scheme permits, and is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum QuantizationScheme {
    /// One scale and zero point for the whole tensor, carried in the descriptor itself
    /// (`quantization/per-tensor-affine.md`).
    PerTensorAffine {
        /// Whether the zero point is fixed at zero. This scheme has no `SYMMETRIC` flag —
        /// its zero point is a field rather than an array — so a symmetric per-tensor
        /// tensor is simply one whose zero point is `0`.
        symmetric: bool,
    },
    /// One scale and zero point per index along `axis`
    /// (`quantization/per-channel-affine.md`).
    PerChannelAffine {
        /// The quantized axis, which must be below the tensor's rank.
        axis: u32,
        /// Whether the scheme's `SYMMETRIC` flag is set, in which case it carries no
        /// zero-point array at all.
        symmetric: bool,
    },
    /// One scale and zero point per block of `block_size` along `axis`, at every outer
    /// position (`quantization/per-block-affine.md`).
    PerBlockAffine {
        /// The quantized axis.
        axis: u32,
        /// Elements per block: a power of two, at least 2, and at most the axis's extent.
        block_size: u32,
        /// Whether the scheme's `SYMMETRIC` flag is set.
        symmetric: bool,
        /// How a scale is stored: `float16`, `bfloat16` or `float32`. This is the one
        /// scheme whose scale type is not locked to `float32`.
        scale_type: ElementType,
    },
    /// The format's fixed 16-level grid, scaled by each block's absolute maximum
    /// (`quantization/nf4.md`).
    Nf4 {
        /// The quantized axis.
        axis: u32,
        /// Elements per block: a power of two, at least 8.
        block_size: u32,
    },
    /// OCP microscaling: one `float8_e8m0` shared exponent per block
    /// (`quantization/mxfp.md`).
    Mxfp {
        /// The quantized axis, whose extent must be a positive multiple of `block_size` —
        /// this scheme permits no partial trailing block.
        axis: u32,
        /// Elements per block: a power of two in `[16, 2048]`.
        block_size: u32,
    },
}

impl QuantizationScheme {
    /// The quantized axis, or `None` for the one scheme that has none.
    const fn axis(self) -> Option<u32> {
        match self {
            QuantizationScheme::PerTensorAffine { .. } => None,
            QuantizationScheme::PerChannelAffine { axis, .. }
            | QuantizationScheme::PerBlockAffine { axis, .. }
            | QuantizationScheme::Nf4 { axis, .. }
            | QuantizationScheme::Mxfp { axis, .. } => Some(axis),
        }
    }

    /// How this scheme groups elements onto slots.
    const fn grouping(self) -> Option<Grouping> {
        match self {
            QuantizationScheme::PerTensorAffine { .. } => None,
            QuantizationScheme::PerChannelAffine { .. } => Some(Grouping::Channel),
            QuantizationScheme::PerBlockAffine { block_size, .. }
            | QuantizationScheme::Nf4 { block_size, .. }
            | QuantizationScheme::Mxfp { block_size, .. } => {
                Some(Grouping::Blocks(block_size as u64))
            }
        }
    }

    /// Whether the scheme carries an explicit zero-point array. NF4 and MXFP have none at
    /// all, so the question is only the affine schemes' `SYMMETRIC` flag.
    const fn has_zero_point_array(self) -> bool {
        match self {
            QuantizationScheme::PerChannelAffine { symmetric, .. }
            | QuantizationScheme::PerBlockAffine { symmetric, .. } => !symmetric,
            // Per-tensor's zero point is a descriptor field, not an array.
            QuantizationScheme::PerTensorAffine { .. }
            | QuantizationScheme::Nf4 { .. }
            | QuantizationScheme::Mxfp { .. } => false,
        }
    }

    /// Whether this scheme's zero point is fixed at zero.
    const fn symmetric(self) -> bool {
        match self {
            QuantizationScheme::PerTensorAffine { symmetric }
            | QuantizationScheme::PerChannelAffine { symmetric, .. }
            | QuantizationScheme::PerBlockAffine { symmetric, .. } => symmetric,
            // Neither has a zero point to place (`nf4.md`, `mxfp.md`).
            QuantizationScheme::Nf4 { .. } | QuantizationScheme::Mxfp { .. } => true,
        }
    }

    /// How one scale is stored.
    fn scale_entry(self) -> Result<ScaleForm> {
        Ok(match self {
            // Both lock `scale_type_tag` to `float32` in this version of the
            // specification (`per-tensor-affine.md`, `per-channel-affine.md`, [OQ-3]).
            QuantizationScheme::PerTensorAffine { .. }
            | QuantizationScheme::PerChannelAffine { .. }
            // NF4's scale is the block's absolute maximum, a `float32` (`nf4.md`).
            | QuantizationScheme::Nf4 { .. } => ScaleForm::Float(FloatRepr::F32),
            QuantizationScheme::PerBlockAffine { scale_type, .. } => {
                ScaleForm::Float(scale_repr(scale_type)?)
            }
            QuantizationScheme::Mxfp { .. } => ScaleForm::SharedExponent,
        })
    }
}

/// How one scale is stored, before any scale exists to store.
#[derive(Debug, Clone, Copy)]
enum ScaleForm {
    Float(FloatRepr),
    SharedExponent,
}

impl ScaleForm {
    /// The float form a scale is stored in. Every scheme but MXFP has one; MXFP's scale is
    /// a shared exponent byte, which is not a float format at all.
    fn float(self) -> Result<FloatRepr> {
        match self {
            ScaleForm::Float(repr) => Ok(repr),
            ScaleForm::SharedExponent => Err(hurray_core::Error::InvalidQuantization(
                "a shared exponent is not a float scale type".to_string(),
            )
            .into()),
        }
    }

    const fn bytes(self) -> usize {
        match self {
            ScaleForm::Float(repr) => repr.byte_width(),
            ScaleForm::SharedExponent => 1,
        }
    }
}

impl Encoding {
    /// Resolves `scheme` against the tensor it will annotate.
    ///
    /// # Errors
    ///
    /// [`Error::UnsupportedConversion`] for a source element type this crate cannot read
    /// as a value — an integer, a `bool`, a complex or an extension type, none of which is
    /// a float a scheme quantizes — and [`Error::Core`] for a scheme that contradicts the
    /// tensor: a storage type the scheme forbids, an axis outside the rank, a
    /// `block_size` the scheme does not permit or one that exceeds the quantized axis, and
    /// — for MXFP alone — a quantized axis that is not a whole multiple of it.
    pub(crate) fn resolve(
        from: ElementType,
        storage: ElementType,
        shape: &Shape,
        scheme: QuantizationScheme,
        src_width: ElementWidth,
        dst_width: ElementWidth,
    ) -> Result<Self> {
        let refuse = |reason: &'static str| Error::UnsupportedConversion {
            from: format!("element type {from}"),
            to: format!("storage type {storage} under quantization scheme {scheme:?}"),
            reason,
        };
        let Some(ValueForm::Float {
            repr: src_repr,
            components: 1,
        }) = value_form(from)
        else {
            return Err(refuse(
                "a quantization encodes a real-valued float: an affine scheme divides by \
                 a scale, NF4 selects a grid entry and MXFP scales by a shared exponent, \
                 none of which an integer, a bool, a complex or an extension source \
                 presents a value for. An integer source reaches a quantized tensor by \
                 casting to a float type first (element-types.md § Conversion Arithmetic)",
            ));
        };
        // Resolved through `hurray-core`, which owns every scheme's validity rules, so
        // that a target cannot describe a tensor the format would reject. The parameters
        // stand in only where the descriptor needs one to exist: a per-tensor scale of 1
        // and a zero point of 0 are what an identity affine mapping is, and the values
        // this validation is about are the structural fields beside them.
        let descriptor = scheme.descriptor(Values::identity_tensor(), 1, 2)?;
        if !descriptor.is_valid_storage_type(storage) {
            return Err(invalid_storage(&descriptor, storage));
        }
        let kind = quantum_of(&descriptor, storage)?;
        let slots = match (scheme.axis(), scheme.grouping()) {
            (Some(axis), Some(grouping)) => {
                validate_axis(axis, shape.rank() as u32)?;
                let axis = axis as usize;
                let extent = shape.dims()[axis];
                validate_block_extent(&descriptor, extent)?;
                Some(SlotMap::new(shape.dims(), axis, grouping))
            }
            // Per-tensor affine: no axis, no grouping, one pair for the whole tensor.
            _ => None,
        };
        Ok(Self {
            src: Storage::new(src_width, 1),
            src_repr,
            kind,
            dst: Storage::new(dst_width, 1),
            scheme,
            slots,
        })
    }

    /// Byte size of each parameter buffer the output's table will carry after its data
    /// buffer, in that order: the scales, then an explicit zero-point array.
    ///
    /// Known from the descriptors alone — a slot count is a function of the shape — which
    /// is what lets a plan publish the caller's allocation before the survey that fills
    /// it.
    pub(crate) fn parameter_sizes(&self) -> Result<Vec<u64>> {
        let Some(slots) = &self.slots else {
            return Ok(Vec::new());
        };
        let entry = self.scheme.scale_entry()?.bytes() as u64;
        let count = slots.count();
        // A count comes from the shape, not from the index space, so its byte span is a
        // place a conforming descriptor can leave the host's address space — and this
        // runs before the tensor's own addresses are proved representable, so there is no
        // earlier proof to lean on.
        let span = |width: u64| -> Result<u64> {
            count.checked_mul(width).ok_or(Error::BeyondHostLimit {
                what: "a quantization parameter array's byte span",
                value: i128::from(count) * i128::from(width),
                limit: u64::MAX as i128,
            })
        };
        let mut sizes = vec![span(entry)?];
        if self.scheme.has_zero_point_array() {
            sizes.push(span(ZERO_POINT_BYTES as u64)?);
        }
        Ok(sizes)
    }

    /// Whether the parameters have to come from a survey of the data, which is true of
    /// every scheme when the caller did not supply them (ADR-044 § 8).
    pub(crate) fn slot_count(&self) -> u64 {
        self.slots.as_ref().map_or(1, SlotMap::count)
    }

    /// The first of `axes` whose collapse would change a parameter slot, if any.
    ///
    /// See [`crate::slots::SlotMap::affects_slot`]. A per-tensor scheme has no slots to
    /// change and answers `None` for every axis, which is what keeps the broadcast collapse
    /// available to it.
    pub(crate) fn slot_affecting(&self, axes: &[u32]) -> Option<u32> {
        let slots = self.slots.as_ref()?;
        axes.iter()
            .copied()
            .find(|&axis| slots.affects_slot(axis as usize))
    }

    /// The slot logical index `idx` falls in — one slot for a per-tensor scheme.
    #[inline]
    pub(crate) fn slot(&self, idx: &[u64]) -> u64 {
        self.slots.as_ref().map_or(0, |slots| slots.slot(idx))
    }

    /// This encoding with its parameters, which is the only form that can run.
    pub(crate) fn with(&self, values: Values) -> Quant {
        Quant {
            encoding: self.clone(),
            values,
        }
    }

    /// This encoding's parameters before its survey has run. See
    /// [`Values::Uncalibrated`].
    pub(crate) fn uncalibrated(&self) -> Values {
        Values::Uncalibrated {
            indexed: self.slots.is_some(),
        }
    }

    /// Whether this scheme's parameters live in the descriptor rather than in a buffer,
    /// which is what makes a derived plan's output descriptor undetermined until its
    /// survey has run.
    ///
    /// True for per-tensor affine alone: its scale and zero point are fields of the
    /// scheme descriptor (`per-tensor-affine.md § Binary Encoding`), so a derivation
    /// changes the descriptor itself and not only a buffer's contents.
    pub(crate) fn descriptor_carries_parameters(&self) -> bool {
        self.slots.is_none()
    }

    /// The number of parameter slots, as a count of survey accumulators this host can hold.
    ///
    /// Sized against the accumulator the survey will allocate one of per slot, not against
    /// the count alone: a shape may declare more slots than a `Vec` of them can exist, and a
    /// tensor with no elements at all can declare them (finding Q336-08).
    pub(crate) fn slot_entries(&self) -> Result<usize> {
        match &self.slots {
            Some(slots) => slots.entries(
                core::mem::size_of::<ValueRange>(),
                "a quantization scheme's per-slot survey accumulators",
            ),
            None => Ok(1),
        }
    }

    /// The value the source element at `at` denotes, in the source's own precision.
    #[inline]
    pub(crate) fn read_value(&self, data: &[u8], at: usize) -> f64 {
        self.src_repr.decode(self.src.read(data, at, 0))
    }

    /// The same value **in the carrier the arithmetic runs in**, widened back for
    /// accumulation.
    ///
    /// What a parameter survey must accumulate: the derivation's job is to pick a scale for
    /// the values the run will divide, and those are the narrowed ones (finding Q336-13).
    /// Widening the `float32` back to `float64` is lossless, so the accumulator keeps one
    /// type for every source.
    #[inline]
    pub(crate) fn carrier_value(&self, data: &[u8], at: usize) -> f64 {
        f64::from(self.read_value(data, at) as f32)
    }

    /// What a survey must establish before any scheme may quantize: that the data holds
    /// no NaN and no infinity.
    ///
    /// Unconditional, for every scheme. No scheme's storage represents either value —
    /// `element-types.md § Non-Finite Values` names "the storage of every quantization
    /// scheme" among the targets that accept no non-finite source at all — and a
    /// non-finite value also makes the derived range non-finite, so there would be no
    /// usable scale to derive from it either (ADR-044 § 15).
    pub(crate) fn gate(&self) -> Gate {
        Gate::NonFinite {
            src: self.src_repr,
            nan: true,
            infinity: true,
            // The narrowing ADR-044 § 15 prescribes is part of this scheme's arithmetic, so
            // a value that does not survive it is one this conversion cannot encode — the
            // same refusal as a NaN, for the same reason.
            carrier: true,
        }
    }

    /// The quantization descriptor the output will carry.
    pub(crate) fn descriptor(
        &self,
        values: &Values,
        scale_buffer: u32,
        zero_point_buffer: u32,
    ) -> Result<QuantizationDescriptor> {
        self.scheme
            .descriptor(values.tensor_pair(), scale_buffer, zero_point_buffer)
    }

    /// The caller's parameters, checked against the shape this scheme needs.
    ///
    /// # Errors
    ///
    /// [`Error::QuantizationParameterShape`] when the supplied form is not the one the
    /// scheme carries — a single pair for a scheme with arrays, or arrays for per-tensor
    /// affine — [`Error::QuantizationParameterCount`] when an array's length is not the slot
    /// count the shape determines, and [`Error::SuppliedParameterInvalid`] for a value the
    /// scheme forbids.
    pub(crate) fn supplied(&self, parameters: Parameters) -> Result<Values> {
        let expected = self.slot_count();
        let values = match (&self.slots, parameters) {
            (None, Parameters::Tensor { scale, zero_point }) => {
                let repr = self.scheme.scale_entry()?.float()?;
                // Canonical for per-tensor too, where it is the identity — this version of
                // the specification locks that scheme's `scale_type_tag` to `float32` — so
                // that no path into a `Values` skips the round trip.
                Values::Tensor {
                    scale: canonical_scale(repr, scale),
                    zero_point,
                }
            }
            (Some(slots), parameters) => {
                let (scale, zero_point) = parameters.into_arrays(
                    self.scheme.scale_entry()?,
                    expected,
                    self.scheme.has_zero_point_array(),
                )?;
                Values::Indexed {
                    slots: slots.clone(),
                    scale,
                    zero_point: self.scheme.has_zero_point_array().then_some(zero_point),
                }
            }
            (None, _) => {
                return Err(Error::QuantizationParameterShape {
                    expected: "one scale and zero point, which is what per-tensor affine \
                               carries",
                })
            }
        };
        self.validate(&values)?;
        Ok(values)
    }

    /// Establishes that these parameters are ones their scheme permits.
    ///
    /// The mirror of [`crate::dequant::Dequant::validate_values`], which asks the same
    /// questions of a tensor arriving from elsewhere — and it has to be asked here too,
    /// because building the output descriptor through `hurray-core` cannot reach it: a dense
    /// descriptor carries an opaque scheme payload and buffer *handles*, so nothing in it
    /// inspects parameter bytes a run has yet to write (finding Q336-03).
    ///
    /// Applied to derived parameters as well as supplied ones, so that an internal
    /// derivation defect becomes a refusal rather than a published invalid tensor.
    pub(crate) fn validate(&self, values: &Values) -> Result<()> {
        let nf4 = matches!(self.kind, Kind::Nf4);
        let storage = match self.kind {
            Kind::Affine(repr) => Some(repr),
            Kind::Nf4 | Kind::Mxfp(_) => None,
        };
        match values {
            // Nothing to check: a pre-survey plan has no parameters yet, and the survey
            // validates what it derives.
            Values::Uncalibrated { .. } => Ok(()),
            Values::Tensor { scale, zero_point } => {
                check_scale(*scale, nf4, 0)?;
                // A symmetric per-tensor scheme has no `SYMMETRIC` flag to set: its zero
                // point simply *is* zero, and the descriptor this request builds carries 0
                // whatever the caller passed. Storing quanta against 5 while publishing 0
                // denotes values five steps from the ones asked for, so the contradiction is
                // refused rather than silently resolved either way (finding Q336-03).
                if self.scheme.symmetric() && *zero_point != 0 {
                    return Err(Error::SuppliedParameterInvalid {
                        role: "zero point",
                        slot: 0,
                        reason: "a symmetric scheme's zero point is zero, and its descriptor \
                                 cannot carry another",
                    });
                }
                if let Some(repr) = storage {
                    check_zero_point(i128::from(*zero_point), repr, 0)?;
                }
                Ok(())
            }
            Values::Indexed {
                scale, zero_point, ..
            } => {
                for (slot, &value) in scale.values().iter().enumerate() {
                    check_scale(value, nf4, slot as u64)?;
                }
                if let Scales::SharedExponent(bytes) = scale {
                    for (slot, &byte) in bytes.iter().enumerate() {
                        // `0x00` and `0xFF` are reserved NaN patterns of `float8_e8m0`, and
                        // MXFP forbids both in a scale buffer (`mxfp.md`, OCP MX v1.0 § 5.6).
                        if matches!(byte, 0x00 | 0xFF) {
                            return Err(Error::SuppliedParameterInvalid {
                                role: "scale",
                                slot: slot as u64,
                                reason: "0x00 and 0xFF are reserved float8_e8m0 patterns \
                                         that MXFP forbids in a scale buffer",
                            });
                        }
                    }
                }
                let (Some(zero_points), Some(repr)) = (zero_point, storage) else {
                    return Ok(());
                };
                for (slot, &value) in zero_points.iter().enumerate() {
                    check_zero_point(i128::from(value), repr, slot as u64)?;
                }
                Ok(())
            }
        }
    }
}

/// One scale, against its scheme's own rule.
///
/// Affine: finite and non-zero. NF4: finite and non-negative — its scale is a block's
/// absolute maximum (`nf4.md`), so zero validly encodes an all-zero block while a negative
/// value is not a magnitude at all.
fn check_scale(scale: f32, nf4: bool, slot: u64) -> Result<()> {
    let reason = if !scale.is_finite() {
        Some("a scale must be finite")
    } else if nf4 && scale < 0.0 {
        Some("NF4's scale is a block's absolute maximum, which cannot be negative")
    } else if !nf4 && scale == 0.0 {
        Some("an affine scale must be non-zero")
    } else {
        None
    };
    match reason {
        Some(reason) => Err(Error::SuppliedParameterInvalid {
            role: "scale",
            slot,
            reason,
        }),
        None => Ok(()),
    }
}

/// One zero point, against the storage type's range.
///
/// A zero point is subtracted from a stored quantum, so one outside that range is a value no
/// element could have been quantized against (`quantization.md § Zero-Point Convention`).
fn check_zero_point(zero_point: i128, repr: IntRepr, slot: u64) -> Result<()> {
    if zero_point < repr.min() || zero_point > repr.max() {
        return Err(Error::SuppliedParameterInvalid {
            role: "zero point",
            slot,
            reason: "a zero point must lie within the storage type's representable range",
        });
    }
    Ok(())
}

impl QuantizationScheme {
    /// This scheme as the descriptor a quantized tensor carries, built through
    /// `hurray-core` so that every validity rule is enforced in one place.
    ///
    /// `zero_point_buffer` is read only by a scheme that has an explicit zero-point array,
    /// which is why both indices are taken unconditionally rather than as an `Option` a
    /// caller would have to get right per scheme.
    fn descriptor(
        self,
        tensor_pair: (f32, i32),
        scale_buffer: u32,
        zero_point_buffer: u32,
    ) -> Result<QuantizationDescriptor> {
        let (scale, zero_point) = tensor_pair;
        Ok(match self {
            QuantizationScheme::PerTensorAffine { symmetric } => {
                // The flag is expressed in the value for this scheme alone: per-tensor
                // affine has no `SYMMETRIC` bit, its zero point being a field rather than
                // an array, so a symmetric per-tensor tensor is one whose zero point is 0
                // (`per-tensor-affine.md § Binary Encoding`).
                let zero_point = if symmetric { 0 } else { zero_point };
                QuantizationDescriptor::PerTensorAffine(PerTensorAffine::new(scale, zero_point)?)
            }
            QuantizationScheme::PerChannelAffine { axis, symmetric } => {
                QuantizationDescriptor::PerChannelAffine(if symmetric {
                    PerChannelAffine::new_symmetric(axis, scale_buffer)?
                } else {
                    PerChannelAffine::new_asymmetric(axis, scale_buffer, zero_point_buffer)?
                })
            }
            QuantizationScheme::PerBlockAffine {
                axis,
                block_size,
                symmetric,
                scale_type,
            } => QuantizationDescriptor::PerBlockAffine(if symmetric {
                PerBlockAffine::new_symmetric(axis, block_size, scale_buffer, scale_type)?
            } else {
                PerBlockAffine::new_asymmetric(
                    axis,
                    block_size,
                    scale_buffer,
                    zero_point_buffer,
                    scale_type,
                )?
            }),
            QuantizationScheme::Nf4 { axis, block_size } => {
                QuantizationDescriptor::Nf4(Nf4::new(axis, block_size, scale_buffer)?)
            }
            QuantizationScheme::Mxfp { axis, block_size } => {
                QuantizationDescriptor::Mxfp(Mxfp::new(axis, block_size, scale_buffer)?)
            }
        })
    }
}

/// The scheme's own constraints on the quantized axis's extent, each raised by the scheme
/// that owns it: a `block_size` above a non-empty extent for the three block schemes, and
/// additionally a partial trailing block for MXFP, which permits none
/// (`quantization.md § Partial Block Policy`).
fn validate_block_extent(descriptor: &QuantizationDescriptor, extent: u64) -> Result<()> {
    match descriptor {
        QuantizationDescriptor::PerBlockAffine(q) => q.validate_against_shape_axis(extent)?,
        QuantizationDescriptor::Nf4(q) => q.validate_against_shape_axis(extent)?,
        QuantizationDescriptor::Mxfp(q) => q.validate_against_shape_axis(extent)?,
        // Per-channel has no block size, and per-tensor no axis.
        QuantizationDescriptor::PerChannelAffine(_)
        | QuantizationDescriptor::PerTensorAffine(_) => {}
    }
    Ok(())
}

/// The parameters a caller supplies, in the shape its scheme carries them.
///
/// The crate's own derivation builds its parameters internally; this is the arm's-length
/// form ADR-044 § 9 gives a caller that already knows its calibration — and whose clipping
/// is therefore its own choice, counted rather than prevented.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Parameters {
    /// Per-tensor affine's one pair.
    Tensor { scale: f32, zero_point: i32 },
    /// One affine or NF4 scale per slot, and — for an asymmetric affine scheme — one zero
    /// point per slot. Both in slot order:
    /// `outer * blocks_per_axis + floor(i_axis / block_size)`, or the index along the
    /// quantized axis for a per-channel scheme.
    PerSlot {
        /// The scales, as the `float32` values they denote. A scheme storing them more
        /// narrowly rounds each under `element-types.md § Rounding`.
        scales: Vec<f32>,
        /// Empty for a symmetric scheme, which has no zero-point array.
        zero_points: Vec<i32>,
    },
    /// MXFP's shared exponents, one `float8_e8m0` byte per block.
    SharedExponents(Vec<u8>),
}

impl Parameters {
    /// The supplied arrays, checked against the form and count the scheme needs.
    fn into_arrays(
        self,
        form: ScaleForm,
        expected: u64,
        zero_point_array: bool,
    ) -> Result<(Scales, Vec<i32>)> {
        let (scale, zero_points) = match (self, form) {
            (
                Parameters::PerSlot {
                    scales,
                    zero_points,
                },
                ScaleForm::Float(repr),
                // Canonicalised here, before anything reads a value: the scale the encoder
                // divides by must be the scale the buffer publishes (see `Scales`).
            ) => (Scales::canonical(repr, scales), zero_points),
            (Parameters::SharedExponents(bytes), ScaleForm::SharedExponent) => {
                (Scales::SharedExponent(bytes), Vec::new())
            }
            (_, ScaleForm::SharedExponent) => {
                return Err(Error::QuantizationParameterShape {
                    expected: "one float8_e8m0 shared-exponent byte per block, which is what \
                               MXFP carries",
                })
            }
            (_, ScaleForm::Float(_)) => {
                return Err(Error::QuantizationParameterShape {
                    expected: "one scale per slot, and one zero point per slot where the \
                               scheme is asymmetric",
                })
            }
        };
        let found = match &scale {
            Scales::Float { values, .. } => values.len(),
            Scales::SharedExponent(bytes) => bytes.len(),
        };
        if found as u64 != expected {
            return Err(Error::QuantizationParameterCount {
                role: "scale",
                expected,
                found,
            });
        }
        // Cardinality is the **scheme's** question, not the array's. An asymmetric scheme
        // needs exactly one zero point per slot, and an empty vector satisfies that only for
        // a slotless tensor — reading the check off `is_empty()` let a missing array through
        // to a run that indexed it (finding Q336-02).
        let required = if zero_point_array { expected } else { 0 };
        if zero_points.len() as u64 != required {
            return Err(Error::QuantizationParameterCount {
                role: "zero point",
                expected: required,
                found: zero_points.len(),
            });
        }
        Ok((scale, zero_points))
    }
}

// ── Derivation ────────────────────────────────────────────────────────────────

/// What a survey observed of one slot's values.
///
/// Three exact facts — a minimum, a maximum and an absolute maximum — each associative,
/// so a survey over one partition of the work items answers what a survey over another
/// would (ADR-044 § 7). An untouched slot keeps the identity below, which is what a
/// tensor with an empty axis presents at every slot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ValueRange {
    min: f64,
    max: f64,
}

impl ValueRange {
    /// The identity: a slot no element fell in.
    pub(crate) const EMPTY: Self = Self {
        min: f64::INFINITY,
        max: f64::NEG_INFINITY,
    };

    /// Folds one value in. Non-finite values never reach here — the survey's gate refuses
    /// the conversion before any derivation runs — so the comparisons need no NaN arm.
    #[inline]
    pub(crate) fn update(&mut self, value: f64) {
        self.min = self.min.min(value);
        self.max = self.max.max(value);
    }

    /// Whether no element fell in this slot.
    const fn is_empty(self) -> bool {
        self.min > self.max
    }

    /// The largest magnitude observed.
    fn absmax(self) -> f64 {
        if self.is_empty() {
            return 0.0;
        }
        self.min.abs().max(self.max.abs())
    }
}

/// The smallest scale **this scheme stores** that is at or above `exact`, or a refusal
/// where it stores none.
///
/// Two findings meet here. ADR-044 § 9 wants a scale rounded away from zero, because one
/// rounded an ulp *below* the exact ratio makes the extreme value divide to just past the
/// storage maximum, which rounds outwards and leaves the range — in a scheme derived
/// precisely so that nothing would clip. And the rounding has to happen in the scale's own
/// stored format: stepping a `float32` by one of its ulps says nothing about the `float16`
/// the descriptor will carry (finding Q336-04).
///
/// A range needing a scale the format cannot hold is **refused**, not clamped: a clamped
/// scale is a scale that clips, which is the one thing a derived parameter promises not to
/// do (finding Q336-07).
fn scale_at_or_above(repr: FloatRepr, exact: f64) -> Result<f32> {
    // A NaN fails every comparison, which `is_finite` is what catches.
    if !exact.is_finite() || exact <= 0.0 {
        return Err(Error::QuantizationScaleUnrepresentable { exact });
    }
    repr.at_or_above(exact)
        .map(|scale| scale as f32)
        .filter(|scale| scale.is_finite() && *scale != 0.0)
        .ok_or(Error::QuantizationScaleUnrepresentable { exact })
}

/// The next scale above `scale` that this scheme stores, for the widening loop, or `None`
/// where it stores none.
fn next_scale_above(repr: FloatRepr, scale: f32) -> Option<f32> {
    let bits = repr.encode(f64::from(scale));
    if bits >= repr.max_finite() {
        return None;
    }
    let stepped = repr.decode(bits + 1) as f32;
    stepped.is_finite().then_some(stepped)
}

/// A scale no scheme rejects, for a slot whose values are all zero — or which holds no
/// value at all.
///
/// `quantization.md` requires a finite non-zero scale, and a constant tensor is an
/// ordinary tensor, so the derivation substitutes one rather than failing (ADR-044 § 9).
/// With every value zero, `rne(0 / 1) + z = z`, which dequantizes to `scale * 0 = 0`
/// exactly, so the substitution is not merely valid but exact.
const SUBSTITUTE_SCALE: f32 = 1.0;

impl Encoding {
    /// The parameters this scheme derives from what the survey observed, one entry per
    /// slot in slot order.
    ///
    /// # Errors
    ///
    /// [`Error::QuantizationRangeUnrepresentable`] where a symmetric scheme over unsigned
    /// storage meets a negative value, which no **positive** scale can place inside the
    /// storage range — and this crate derives positive scales, which is a policy rather than
    /// a limit of the format. [`Error::QuantizationScaleUnrepresentable`] where no scale the
    /// scheme can store satisfies the no-clipping contract for a slot's range.
    pub(crate) fn derive(&self, ranges: &[ValueRange]) -> Result<Values> {
        let symmetric = self.scheme.symmetric();
        // The format the scale will be **stored** in, which is the format the derivation
        // must round in: a `float32` ulp says nothing about the `float16` a per-block
        // descriptor carries (finding Q336-04).
        let scale_form = self.scheme.scale_entry()?;
        let values = match (&self.slots, self.kind) {
            (None, Kind::Affine(int)) => {
                let (scale, zero_point) =
                    derive_affine(ranges[0], int, scale_form.float()?, symmetric)?;
                Values::Tensor { scale, zero_point }
            }
            (Some(slots), kind) => {
                let mut scales = Vec::with_capacity(ranges.len());
                let mut zero_points = Vec::with_capacity(ranges.len());
                let mut exponents = Vec::with_capacity(ranges.len());
                for (slot, &range) in ranges.iter().enumerate() {
                    let slot = slot as u64;
                    match kind {
                        Kind::Affine(int) => {
                            let (scale, zero_point) =
                                derive_affine(range, int, scale_form.float()?, symmetric)
                                    .map_err(|e| at_slot(e, slot))?;
                            scales.push(scale);
                            zero_points.push(zero_point);
                        }
                        // NF4's scale *is* the block's absolute maximum (`nf4.md`), and a
                        // zero one is its valid encoding of an all-zero block — so unlike
                        // every affine scheme there is nothing to substitute. Rounded away
                        // from zero for the reason `scale_at_or_above` gives: a scale below
                        // the exact absolute maximum would make that element divide past
                        // the grid's `±1.0`.
                        Kind::Nf4 => {
                            let absmax = range.absmax();
                            scales.push(if absmax == 0.0 {
                                0.0
                            } else {
                                scale_at_or_above(scale_form.float()?, absmax)
                                    .map_err(|e| at_slot(e, slot))?
                            });
                        }
                        Kind::Mxfp(quantum) => exponents.push(
                            derive_shared_exponent(range, quantum).map_err(|e| at_slot(e, slot))?,
                        ),
                    }
                }
                let scale = match (kind, scale_form) {
                    (Kind::Mxfp(_), _) | (_, ScaleForm::SharedExponent) => {
                        Scales::SharedExponent(exponents)
                    }
                    // Already at or above their exact ratios *in this format*, so this is
                    // the identity — and it is applied anyway, because "canonical" is then
                    // a property of every path into `Scales` rather than of some of them.
                    (_, ScaleForm::Float(repr)) => Scales::canonical(repr, scales),
                };
                Values::Indexed {
                    slots: slots.clone(),
                    scale,
                    zero_point: self.scheme.has_zero_point_array().then_some(zero_points),
                }
            }
            // A per-tensor scheme is affine by definition — `PerTensorAffine` is the only
            // arm without an axis — so this pair cannot occur. Answered rather than
            // asserted, with the identity, which quantizes nothing.
            (None, _) => Values::Tensor {
                scale: SUBSTITUTE_SCALE,
                zero_point: 0,
            },
        };
        // A derived parameter is validated like a supplied one. A derivation that produced
        // an invalid scale is an internal defect rather than a caller error, and this is
        // what turns it into a refusal instead of a published non-conforming tensor
        // (finding Q336-07).
        self.validate(&values)?;
        self.verify_derived(&values, ranges)?;
        Ok(values)
    }

    /// Establishes ADR-044 § 9's guarantee over the parameters just derived: **no element
    /// clips, and no element's reconstruction is an infinity.**
    ///
    /// # Why this is one check and not five
    ///
    /// Three review rounds found the same shape of defect: an invariant stated generally,
    /// enforced in the arithmetic path that prompted it, and absent from the others. The
    /// affine derivation verified its endpoints; MXFP's did not, so a derived plan published
    /// `f32::MAX` as a tensor denoting an **infinity**, reporting no saturation
    /// (finding Q336-07, round 3).
    ///
    /// So the guarantee is checked **after** derivation, outside the per-scheme branches,
    /// through the run's own [`quantize_with`] and the one shared reconstruction formula
    /// ([`Kind::reconstruct`]). A scheme added later cannot be forgotten *here*, because
    /// there is nowhere per-scheme to forget it. The per-scheme endpoint checks inside the
    /// derivations stay — they are what *find* a good scale — but they are no longer what
    /// the guarantee rests on.
    ///
    /// # The precondition a new scheme must meet
    ///
    /// "Covered by construction" is about the *dispatch*, not about the sufficiency of
    /// checking two values, and the distinction is worth stating because it is a design
    /// precondition rather than a property of this function. Visiting only the surveyed
    /// minimum and maximum is sound for the five schemes here because each one's encoding
    /// and reconstruction are **monotone in the value, or bounded independently of it**: the
    /// affine schemes derive a positive scale and MXFP a positive power of two, so both
    /// encoders and both reconstructions preserve order; and NF4's reconstruction is bounded
    /// by its finite scale, the grid's magnitudes never exceeding one. A scheme whose
    /// encoding is neither monotone nor independently bounded would need this check over more
    /// than the endpoints, and adding one is the moment to revisit the loop below rather than
    /// to assume it still suffices.
    fn verify_derived(&self, values: &Values, ranges: &[ValueRange]) -> Result<()> {
        for (slot, range) in ranges.iter().enumerate() {
            if range.is_empty() {
                continue;
            }
            let parameters = values.at_slot(slot);
            for endpoint in [range.min, range.max] {
                let quantized = quantize_with(self.kind, endpoint, parameters);
                if quantized.saturated {
                    return Err(Error::QuantizationDerivationUnverified {
                        slot: slot as u64,
                        reason: "the surveyed range's endpoint saturates, which a derived \
                                 scale must never let happen",
                    });
                }
                // The value the published tensor would denote, through the same formula a
                // conforming reader will use.
                let (scale, zero_point) = parameters;
                let reconstructed = self.kind.reconstruct(scale, zero_point, quantized.bits);
                if !reconstructed.is_finite() {
                    return Err(Error::QuantizationDerivationUnverified {
                        slot: slot as u64,
                        reason: "the endpoint's quantum reconstructs as an infinity, so this \
                                 derived plan would publish a tensor denoting one",
                    });
                }
            }
        }
        Ok(())
    }
}

/// A derivation refusal, told which slot it came from.
///
/// A per-channel tensor with one bad channel out of a thousand should say which, and the
/// derivation works one slot at a time without knowing where it sits.
fn at_slot(error: Error, slot: u64) -> Error {
    match error {
        Error::QuantizationRangeUnrepresentable { value, .. } => {
            Error::QuantizationRangeUnrepresentable {
                value,
                slot: Some(slot),
            }
        }
        Error::QuantizationScaleSearchExhausted {
            first,
            last,
            exhausted,
            ..
        } => Error::QuantizationScaleSearchExhausted {
            slot: Some(slot),
            first,
            last,
            exhausted,
        },
        other => other,
    }
}

/// An affine scheme's scale and zero point for one slot's observed range.
///
/// Verified rather than argued: the candidate is computed, both endpoints are quantized
/// **through the arithmetic the run will use**, and the scale is widened by one `float32`
/// ulp until neither endpoint leaves the storage range. ADR-044 § 9 asks for exactly this,
/// because the interaction of two roundings with a clamp is where a hand-waved invariant
/// about real numbers fails.
fn derive_affine(
    range: ValueRange,
    repr: IntRepr,
    scale_repr: FloatRepr,
    symmetric: bool,
) -> Result<(f32, i32)> {
    let (mut scale, mut zero_point) = if symmetric {
        (symmetric_scale(range, repr, scale_repr)?, 0)
    } else {
        asymmetric_candidate(range, repr, scale_repr)?
    };
    // The candidate the search started from, kept so that a refusal can report it: the
    // final candidate is a different number and saying "from" about it is a diagnostic that
    // misdescribes its own search (finding Q336-14).
    let first = scale;
    // A bounded search, and the bound is a *policy* rather than a proof. It was once a
    // tripwire for the argument that one or two ulps settle every case — a larger
    // denominator cannot increase a quotient, so each widening moves both endpoints' quanta
    // towards zero. Requiring a finite **reconstruction** ended that: a larger scale shrinks
    // the quotient *and* multiplies the same quantum by more, so the two halves are no
    // longer both monotone in the scale and a scale a few percent larger can satisfy both
    // where four ulps did not. Refusing after a few steps is therefore a deliberate
    // conservative choice — refusing is safe, publishing an infinity is not, and hunting for
    // a scale by reconstruction error is a calibration policy ADR-044 § 3 keeps out of this
    // crate — and the refusal says so rather than claiming no scale exists.
    for _ in 0..WIDENING_LIMIT {
        if endpoints_fit(range, scale, zero_point, repr) {
            return Ok((scale, zero_point));
        }
        // Stepped in the scale's **stored** format, so what is verified is what the
        // descriptor will carry. Running out of representable scales is still a search that
        // ended without its invariant, not a scale the format cannot hold — the largest
        // finite `float16` *is* representable, and reporting it as unrepresentable describes
        // the wrong failure (finding Q336-14).
        let Some(stepped) = next_scale_above(scale_repr, scale) else {
            return Err(Error::QuantizationScaleSearchExhausted {
                slot: None,
                first: f64::from(first),
                last: f64::from(scale),
                exhausted: Exhausted::NoLargerScale,
            });
        };
        scale = stepped;
        if !symmetric {
            zero_point = place_zero_point(range, scale, repr);
        }
    }
    // Reaching the limit without establishing the invariant means the derivation failed.
    // Returning the last candidate anyway publishes a plan that clips while promising not to
    // (finding Q336-07).
    if endpoints_fit(range, scale, zero_point, repr) {
        Ok((scale, zero_point))
    } else {
        Err(Error::QuantizationScaleSearchExhausted {
            slot: None,
            first: f64::from(first),
            last: f64::from(scale),
            exhausted: Exhausted::StepLimit(WIDENING_LIMIT),
        })
    }
}

/// Widenings before the derivation stops trying. See [`derive_affine`].
const WIDENING_LIMIT: u32 = 4;

/// The scale a symmetric scheme needs: the one that places both endpoints inside the
/// storage range with the zero point fixed at zero.
///
/// Stated per endpoint rather than from an absolute maximum, because the storage range need
/// not be symmetric: `int8` reaches `-128` but only `+127`, and `uint8` reaches no negative
/// quantum at all — which, with a **positive** scale, is the one case no scale can fix.
///
/// "Positive" is load-bearing and is this crate's policy, not the format's rule: `scale`
/// need only be finite and non-zero, so a negative one is conforming and would encode a
/// wholly non-positive range here. It would not encode a range spanning both signs — one
/// fixed zero point and unsigned quanta reach only one side of zero — so the refusal below
/// is right for the mixed-sign case either way, and conservative for the non-positive one.
fn symmetric_scale(range: ValueRange, repr: IntRepr, scale_repr: FloatRepr) -> Result<f32> {
    let mut exact = 0.0f64;
    if range.max > 0.0 {
        exact = exact.max(range.max / repr.max() as f64);
    }
    if range.min < 0.0 {
        if repr.min() == 0 {
            return Err(Error::QuantizationRangeUnrepresentable {
                value: range.min,
                slot: None,
            });
        }
        exact = exact.max(range.min / repr.min() as f64);
    }
    if exact > 0.0 {
        scale_at_or_above(scale_repr, exact)
    } else {
        Ok(canonical_scale(scale_repr, SUBSTITUTE_SCALE))
    }
}

/// An asymmetric scheme's candidate scale and zero point.
///
/// The range is widened to include zero first. Two things follow from that, and both are
/// why it is done: the logical zero becomes exactly representable — which padding, masking
/// and a ReLU's output all depend on — and the zero-width case collapses to the all-zero
/// tensor alone, where the substituted scale is exact.
///
/// The scale has to satisfy **two** lower bounds, not one. The first is the obvious one:
/// the range's width must fit in the storage range's quanta. The second is that the zero
/// point placing it has to be *storable* — `zero_point` is an `int32` field whatever the
/// storage type's width (`per-channel-affine.md § Referenced Buffers`), so `uint32`
/// storage can reach quantum `2^32 - 1` and carry a zero point no higher than
/// `2^31 - 1`. A scale chosen from the width alone then needs a zero point the descriptor
/// cannot hold, and clamping it to one it can is how a range comes to be placed off its
/// own endpoint.
fn asymmetric_candidate(
    range: ValueRange,
    repr: IntRepr,
    scale_repr: FloatRepr,
) -> Result<(f32, i32)> {
    let scale = if range.is_empty() {
        canonical_scale(scale_repr, SUBSTITUTE_SCALE)
    } else {
        let lo = range.min.min(0.0);
        let hi = range.max.max(0.0);
        // Both denominators are exact in `float64`: the widest storage range is `uint32`'s
        // `2^32 - 1`, and the ceiling below only narrows it.
        let width = (hi - lo) / (repr.max() - repr.min()) as f64;
        let placement = -lo / (zero_point_ceiling(repr) - repr.min()) as f64;
        let exact = width.max(placement);
        if exact > 0.0 {
            scale_at_or_above(scale_repr, exact)?
        } else {
            canonical_scale(scale_repr, SUBSTITUTE_SCALE)
        }
    };
    Ok((scale, place_zero_point(range, scale, repr)))
}

/// The highest zero point a descriptor can carry for this storage type: its own maximum,
/// capped at what the `int32` field holds.
fn zero_point_ceiling(repr: IntRepr) -> i128 {
    repr.max().min(i128::from(i32::MAX))
}

/// The zero point that puts the range's low end on the storage range's low end.
///
/// Derived from the **quantized** low endpoint rather than from the real one:
/// `z = q_min - rne(lo / s)`, in the arithmetic the run will use. That makes the low end
/// exact by construction — quantizing `lo` yields `rne(lo / s) + z = q_min`, with no
/// rounding gap for a widening to chase — and leaves one endpoint for
/// [`endpoints_fit`] to check instead of two. Deriving it from `lo / s` as a real number
/// instead costs a second rounding that the per-element arithmetic then does differently,
/// which is how an `int32` range came to be placed hundreds of quanta off its own endpoint.
fn place_zero_point(range: ValueRange, scale: f32, repr: IntRepr) -> i32 {
    let lo = if range.is_empty() {
        0.0
    } else {
        range.min.min(0.0)
    };
    let quantized = round_to_integer(lo as f32 / scale);
    // `int32` is the zero point's own width (`per-channel-affine.md § Referenced
    // Buffers`) and every storage type's range fits inside it, so clamping into the
    // storage range also keeps the value an `int32`. The clamp bites only where the range
    // spans the whole storage range and a rounding pushes the placement one quantum past
    // its top, which is what the widening loop then resolves.
    let placed = repr.min().saturating_sub(quantized);
    placed.clamp(
        repr.min().max(i128::from(i32::MIN)),
        zero_point_ceiling(repr),
    ) as i32
}

/// Whether both ends of the observed range quantize inside the storage range, in the
/// arithmetic the run will use.
fn endpoints_fit(range: ValueRange, scale: f32, zero_point: i32, repr: IntRepr) -> bool {
    if range.is_empty() {
        return true;
    }
    [range.min, range.max].into_iter().all(|endpoint| {
        let quantum = round_to_integer(endpoint as f32 / scale);
        let placed = quantum.saturating_add(i128::from(zero_point));
        if placed < repr.min() || placed > repr.max() {
            return false;
        }
        // And the value it denotes must be finite. `quantization.md`'s dequantization
        // multiply is `float32` and may overflow, which the format permits — but a *derived*
        // plan turning a finite source into an infinite logical value is this crate
        // promising a fidelity it does not deliver, so the widening loop treats it as a
        // candidate that does not fit (finding Q336-07). A supplied scale may still do it:
        // that is the caller's parameters denoting what they denote.
        let reconstructed = (placed - i128::from(zero_point)) as f32 * scale;
        reconstructed.is_finite()
    })
}

/// MXFP's shared exponent for one block, as the `float8_e8m0` byte that stores it.
///
/// OCP MX v1.0's rule: the scale is `2^(floor(log2(absmax)) - emax_elem)`, which puts the
/// block's largest magnitude in the storage type's top binade. `0x00` and `0xFF` are
/// reserved patterns `mxfp.md` forbids in a scale buffer, so the byte is clamped inside
/// them.
fn derive_shared_exponent(range: ValueRange, quantum: Quantum) -> Result<u8> {
    let absmax = range.absmax();
    // An all-zero block: `2^0` is a scale, and every value in the block encodes as zero
    // under it. A reserved pattern is what a derivation from `log2(0)` would otherwise
    // produce.
    if absmax == 0.0 {
        return Ok(MXFP_UNIT_EXPONENT);
    }
    let exponent = floor_log2(absmax) - quantum_emax(quantum);
    let byte = (exponent + MXFP_UNIT_EXPONENT as i32).clamp(1, 254) as u8;
    // The same verify-and-widen the affine path uses, for the same reason: the division is
    // `float32` and the encoding rounds, so the endpoint can leave the storage range by a
    // rounding that the exponent arithmetic knows nothing about. A *larger* exponent is a
    // larger scale, hence a smaller quotient.
    for byte in (byte..=254).take(WIDENING_LIMIT as usize) {
        let scale = hurray_core::Mxfp::scale_value(byte);
        let scaled = (absmax as f32) / scale;
        // Asked of the *encoder*, not of the result: a format with no infinity clamps a
        // finite overflow to its largest finite value, so "the result is finite" is true of
        // a clipped value too, and the loop would declare success having clipped every
        // element of the block (finding Q336-05).
        let fits = scaled.is_finite()
            && match quantum {
                Quantum::Int(repr) => round_to_integer(scaled) <= repr.max(),
                Quantum::Float(repr) => !repr.encode_checked(f64::from(scaled)).1,
            };
        if fits {
            return Ok(byte);
        }
    }
    // The same rule the affine widening loop follows, and it was missing here: a bounded
    // search that returns its last candidate is not a tripwire. Returning an exponent whose
    // invariant failed published a *derived* plan that saturated every element of its block
    // while § 9 promises a derived plan cannot clip at all (finding Q336-07).
    Err(Error::QuantizationScaleUnrepresentable {
        exact: f64::from(absmax as f32),
    })
}

/// The `float8_e8m0` byte denoting `2^0`, which is the scale an all-zero block carries.
const MXFP_UNIT_EXPONENT: u8 = 127;

/// `floor(log2(value))` for a positive finite value, exactly.
///
/// `log2` then `floor` is almost right and wrong where it matters: a value just below a
/// power of two can round up to that power's logarithm, overstating the exponent by one
/// and halving the range the block then uses. The two corrections make it exact for every
/// input, subnormals included, at a cost paid once per block rather than per element.
fn floor_log2(value: f64) -> i32 {
    let mut exponent = value.log2().floor() as i32;
    if exp2(exponent) > value {
        exponent -= 1;
    }
    if exp2(exponent + 1) <= value {
        exponent += 1;
    }
    exponent
}

/// `2^exponent`, exact across the whole `float64` range including its subnormals.
fn exp2(exponent: i32) -> f64 {
    // `powi` rather than a shifted bit pattern: the exponent reaches below `float64`'s
    // normal range for a subnormal input, where a constructed pattern would need a
    // subnormal case of its own.
    2f64.powi(exponent)
}

/// The largest exponent the storage type reaches — `floor(log2(max))` of its largest
/// representable magnitude.
///
/// Derived rather than tabulated, so that a transcribed maximum cannot put a whole block
/// one binade off: `float8_e4m3` reaches 448 and `float6_e2m3` 7.5, and both numbers have
/// been printed wrongly in a specification before (issue #309).
fn quantum_emax(quantum: Quantum) -> i32 {
    match quantum {
        Quantum::Int(repr) => floor_log2(repr.max() as f64),
        Quantum::Float(repr) => floor_log2(largest_finite(repr)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::cast::value_form;

    fn int_repr(ty: ElementType) -> IntRepr {
        match value_form(ty) {
            Some(ValueForm::Int(repr)) => repr,
            _ => panic!("an integer storage type"),
        }
    }

    fn range(min: f64, max: f64) -> ValueRange {
        let mut r = ValueRange::EMPTY;
        r.update(min);
        r.update(max);
        r
    }

    /// The ranges worth deriving against: either side of zero, straddling it barely, at
    /// both ends of `float32`'s exponent span, and on a rounding boundary.
    fn interesting_ranges() -> Vec<ValueRange> {
        let mut ranges = vec![
            range(-1.0, 1.0),
            range(-6.0, 2.0),
            range(0.0, 1.0),
            range(-1.0, 0.0),
            range(0.1, 0.1 + f64::from(f32::EPSILON)),
            range(-1e-30, 3e-30),
            range(-3.0e38, 3.0e38),
            range(1.0e-38, 2.0e-38),
            // A width whose division by 255 lands exactly on a float32 tie.
            range(0.0, 255.0 * f64::from(f32::from_bits(0x3F80_0001))),
            range(-0.0, 0.0),
            range(7.0, 7.0),
            range(-7.5, -7.5),
            ValueRange::EMPTY,
        ];
        // A spread of pseudo-random asymmetric ranges, deterministic so a failure repeats.
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        for _ in 0..200 {
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                // A value spanning many binades, both signs.
                let exponent = ((state >> 32) % 60) as i32 - 30;
                let mantissa = ((state & 0xFFFF) as f64 / 65536.0) + 0.5;
                let sign = if state & 0x1_0000 == 0 { 1.0 } else { -1.0 };
                sign * mantissa * exp2(exponent)
            };
            let (a, b) = (next(), next());
            ranges.push(range(a.min(b), a.max(b)));
        }
        ranges
    }

    /// ADR-044 § 9's guarantee, as a property rather than a paragraph: a scale this crate
    /// derived cannot clip, so quantizing either endpoint of the surveyed range lands
    /// inside the storage range — in the arithmetic the run will use, which is where an
    /// argument about real numbers fails.
    #[test]
    fn a_derived_affine_scale_never_clips_its_own_range() {
        let storages = [
            ElementType::Int8,
            ElementType::Uint8,
            ElementType::Int4,
            ElementType::Uint4,
            ElementType::Int32,
            ElementType::Uint32,
        ];
        for ty in storages {
            let repr = int_repr(ty);
            for range in interesting_ranges() {
                for symmetric in [true, false] {
                    let derived = derive_affine(range, repr, FloatRepr::F32, symmetric);
                    let Ok((scale, zero_point)) = derived else {
                        // The one refusal: a symmetric scheme over unsigned storage
                        // meeting a negative value, which no scale can place.
                        assert!(
                            symmetric && repr.min() == 0 && range.min < 0.0,
                            "{ty} {range:?}"
                        );
                        continue;
                    };
                    assert!(
                        scale.is_finite() && scale != 0.0,
                        "{ty} {range:?} gave {scale}"
                    );
                    assert!(
                        endpoints_fit(range, scale, zero_point, repr),
                        "{ty} symmetric={symmetric} {range:?} derived scale {scale} zero point \
                         {zero_point}, which clips its own range"
                    );
                }
            }
        }
    }

    /// A symmetric scheme's zero point is zero, which is what makes its dequantization a
    /// plain multiplication.
    #[test]
    fn a_symmetric_derivation_places_no_zero_point() {
        let repr = int_repr(ElementType::Int8);
        for range in interesting_ranges() {
            if range.min < 0.0 && repr.min() == 0 {
                continue;
            }
            let (_, zero_point) =
                derive_affine(range, repr, FloatRepr::F32, true).expect("signed storage");
            assert_eq!(zero_point, 0, "{range:?}");
        }
    }

    /// An asymmetric derivation widens the range to include zero, so the logical zero is
    /// representable exactly — `scale * (z - z)`.
    #[test]
    fn an_asymmetric_derivation_represents_zero_exactly() {
        let repr = int_repr(ElementType::Uint8);
        for range in [range(1.0, 5.0), range(-5.0, -1.0), range(-2.0, 7.0)] {
            let (scale, zero_point) =
                derive_affine(range, repr, FloatRepr::F32, false).expect("asymmetric");
            let quantized = round_to_integer(0.0f32 / scale).saturating_add(i128::from(zero_point));
            assert!(
                repr.min() <= quantized && quantized <= repr.max(),
                "{range:?}"
            );
            // The round trip of the logical zero, through both directions' arithmetic.
            let value = (quantized - i128::from(zero_point)) as f32 * scale;
            assert_eq!(value, 0.0, "{range:?} round-tripped zero as {value}");
        }
    }

    /// A constant tensor is an ordinary tensor: `quantization.md` requires a finite
    /// non-zero scale, so the derivation substitutes one rather than failing.
    #[test]
    fn a_zero_width_range_still_derives_a_usable_scale() {
        let repr = int_repr(ElementType::Int8);
        for value in [0.0, 7.0, -7.5, 1e30] {
            for symmetric in [true, false] {
                let (scale, zero_point) =
                    derive_affine(range(value, value), repr, FloatRepr::F32, symmetric)
                        .expect("signed storage");
                assert!(scale.is_finite() && scale != 0.0);
                assert!(endpoints_fit(range(value, value), scale, zero_point, repr));
            }
        }
    }

    /// A symmetric scheme over unsigned storage has no encoding for a negative value under
    /// this crate's positive-scale derivation, and says so rather than clamping it to zero.
    #[test]
    fn a_symmetric_unsigned_scheme_refuses_a_negative_value() {
        let repr = int_repr(ElementType::Uint8);
        let refused = derive_affine(range(-1.0, 1.0), repr, FloatRepr::F32, true);
        assert!(matches!(
            refused,
            Err(Error::QuantizationRangeUnrepresentable { .. })
        ));
        // The same data with a zero point to place is fine.
        assert!(derive_affine(range(-1.0, 1.0), repr, FloatRepr::F32, false).is_ok());
    }

    #[test]
    fn floor_log2_is_exact_at_and_around_every_power_of_two() {
        for exponent in -1070..1024i32 {
            let power = exp2(exponent);
            if power == 0.0 || !power.is_finite() {
                continue;
            }
            assert_eq!(floor_log2(power), exponent, "2^{exponent}");
            let below = power - power * f64::EPSILON;
            if below > 0.0 && below < power {
                assert_eq!(floor_log2(below), exponent - 1, "just below 2^{exponent}");
            }
        }
    }

    /// The shared exponent puts a block's largest magnitude inside the storage type's
    /// range without saturating it — which is the whole point of deriving one.
    #[test]
    fn a_derived_shared_exponent_holds_its_block_s_largest_magnitude() {
        let quanta = [
            Quantum::Int(int_repr(ElementType::Int8)),
            Quantum::Int(int_repr(ElementType::Int4)),
            Quantum::Float(float_repr(ElementType::Float8E4M3)),
            Quantum::Float(float_repr(ElementType::Float8E5M2)),
            Quantum::Float(float_repr(ElementType::Float4E2M1)),
            Quantum::Float(float_repr(ElementType::Float6E2M3)),
            Quantum::Float(float_repr(ElementType::Float6E3M2)),
        ];
        for quantum in quanta {
            for range in interesting_ranges() {
                let Ok(byte) = derive_shared_exponent(range, quantum) else {
                    // A range this storage type cannot hold at any permitted exponent is a
                    // refusal, and the carrier gate refuses the inputs that reach it — so
                    // there is nothing to assert about the exponent it did not produce.
                    continue;
                };
                assert!(
                    byte != 0x00 && byte != 0xFF,
                    "a reserved float8_e8m0 pattern"
                );
                let absmax = range.absmax();
                if absmax == 0.0 {
                    assert_eq!(byte, MXFP_UNIT_EXPONENT);
                    continue;
                }
                let scale = hurray_core::Mxfp::scale_value(byte);
                let scaled = (absmax as f32) / scale;
                // The oracle is whether the *encoder* had to clamp, not whether its
                // result is finite. A format with no infinity clamps a finite overflow to
                // its largest finite value, so the finiteness test is true of a clipped
                // value too — reusing the implementation's own predicate as the oracle is
                // how this test passed while every element of a `float4_e2m1` block was
                // being clipped (finding Q336-05).
                match quantum {
                    Quantum::Int(repr) => assert!(
                        round_to_integer(scaled) <= repr.max(),
                        "{quantum:?} {range:?} scaled {scaled} past {}",
                        repr.max()
                    ),
                    Quantum::Float(repr) => assert!(
                        !repr.encode_checked(f64::from(scaled)).1,
                        "{quantum:?} {range:?} scaled {scaled} overflowed its storage"
                    ),
                }
            }
        }
    }

    fn float_repr(ty: ElementType) -> FloatRepr {
        match value_form(ty) {
            Some(ValueForm::Float { repr, .. }) => repr,
            _ => panic!("a float storage type"),
        }
    }

    #[test]
    fn the_grid_s_zero_is_where_the_table_says_it_is() {
        assert_eq!(NF4_LUT[NF4_ZERO_CODE as usize], 0.0);
    }

    /// A zero NF4 scale reconstructs **both** zeros, the sign following the product.
    ///
    /// Round 2 of PR #338's review had me assert that a `-0.0` scale leaves `+0.0`
    /// unrepresentable, by analogy with a negative affine scale. Round 3 disproved it: the
    /// grid holds seven negative entries, so `-0.0 * -1.0` is `+0.0` and code 0 denotes it.
    /// Asserted on bit patterns, because every value here compares equal to `0.0`.
    #[test]
    fn a_zero_nf4_scale_reconstructs_both_zeros() {
        for (scale, negative_half) in [(0.0f32, 0..7), (-0.0f32, 7..16)] {
            for code in 0..16u64 {
                let got = Kind::Nf4.reconstruct(scale, 0, code).to_bits();
                let expected = if negative_half.contains(&code) {
                    (-0.0f32).to_bits()
                } else {
                    0.0f32.to_bits()
                };
                assert_eq!(
                    got,
                    expected,
                    "scale {}{}, code {code}",
                    if scale.is_sign_negative() { "-" } else { "+" },
                    "0.0"
                );
            }
        }
        // The claim that matters for an exact sparse materialisation: under either zero
        // scale some code denotes `+0.0`, so no refusal is warranted.
        assert_eq!(
            Kind::Nf4.reconstruct(-0.0, 0, 0).to_bits(),
            0.0f32.to_bits()
        );
        assert_eq!(Kind::Nf4.reconstruct(0.0, 0, 7).to_bits(), 0.0f32.to_bits());
    }

    /// `mxfp.md § Quantization Formula`: a zero quotient keeps its sign where the storage
    /// type represents a signed zero, which every MXFP float storage type does —
    /// `float4_e2m1` encodes `-0.0` as `0x8` (`element-types.md § Sub-Byte Floating-Point
    /// Types`). The general exemption in § Subnormals and Signed Zero used to say no
    /// quantization storage represents one, which PR #338's review disproved for this
    /// family (finding H338-03); the specification now states the rule this asserts.
    #[test]
    fn an_mxfp_zero_quotient_keeps_its_sign() {
        let Some(ValueForm::Float { repr, .. }) = value_form(ElementType::Float4E2M1) else {
            panic!("float4_e2m1 is a float storage type");
        };
        let kind = Kind::Mxfp(Quantum::Float(repr));
        assert_eq!(quantize_with(kind, -0.0, (1.0, 0)).bits, 0x8);
        assert_eq!(quantize_with(kind, 0.0, (1.0, 0)).bits, 0x0);
        // A negative value that rounds to zero reaches the negative zero too. This type's
        // smallest magnitude is the subnormal 0.5, so -0.2 is below the 0.25 midpoint and
        // rounds to zero — with its sign, which is the whole point.
        assert_eq!(quantize_with(kind, -0.2, (1.0, 0)).bits, 0x8);
    }

    /// `quantization.md § Source Normalization`: a wider source narrows to `f32`
    /// **before** the division, and the order is observable. Against an NF4 scale of 3,
    /// this `float64` source and its `f32` form land on opposite sides of the midpoint
    /// between codes 0 and 1 — a midpoint `f32` cannot represent, which is precisely why
    /// the two orders can disagree — so narrowing first stores code 1 and dividing in
    /// `f64` first would store code 0, a whole grid level away.
    ///
    /// The expected codes are literal. Deriving them from this module's own search would
    /// assert the implementation against itself, which is the mistake PR #338's review
    /// found in the oracle beside this one (finding H338-04).
    #[test]
    fn an_nf4_source_narrows_before_the_division() {
        // -0x1.45ab44c000001p+1, which `f32` cannot hold exactly.
        let x = f64::from_bits(0xC004_5AB4_4C00_0001);
        assert_eq!(quantize_with(Kind::Nf4, x, (3.0, 0)).bits, 1);

        // The other order, evaluated here rather than in the encoder, to show the
        // counterexample is real and not an artefact of how the test reads.
        let divided_first = (x / 3.0) as f32;
        let narrowed_first = (x as f32) / 3.0;
        assert_ne!(divided_first, narrowed_first);
        assert_eq!(nearest_grid_code(divided_first, 1.0).bits, 0);
        assert_eq!(nearest_grid_code(narrowed_first, 1.0).bits, 1);
    }

    /// Which adjacent pairs admit an exact tie, named rather than derived.
    ///
    /// The oracle beside this one computes its expectation the way the encoder does, so it
    /// cannot catch a shared error in the distance arithmetic (PR #338's review, finding
    /// H338-04). This one lists the six pairs whose `f32` midpoint is equidistant from
    /// both entries — checked against `nf4.md § Quantization Formula`, which states the
    /// same six — and asserts the tie rule fires for exactly those and nowhere else. Four
    /// of them have the **upper** code as the even one, which is what makes ties-to-even
    /// and "the lower of the two" different rules rather than two names for one.
    #[test]
    fn exactly_six_adjacent_pairs_admit_a_tie() {
        const TIES: [(usize, usize); 6] = [(2, 3), (6, 7), (7, 8), (9, 10), (11, 12), (13, 14)];
        for code in 0..NF4_LUT.len() - 1 {
            let midpoint = f64::from(NF4_LUT[code]) / 2.0 + f64::from(NF4_LUT[code + 1]) / 2.0;
            let midpoint = midpoint as f32;
            let equidistant =
                (NF4_LUT[code] - midpoint).abs() == (NF4_LUT[code + 1] - midpoint).abs();
            assert_eq!(
                equidistant,
                TIES.contains(&(code, code + 1)),
                "pair ({code}, {})",
                code + 1
            );
            if equidistant {
                let chosen = nearest_grid_code(midpoint, 1.0).bits;
                assert_eq!(chosen % 2, 0, "a tie keeps the even code");
                let even = if code.is_multiple_of(2) {
                    code
                } else {
                    code + 1
                };
                assert_eq!(chosen, even as u64, "pair ({code}, {})", code + 1);
            }
        }
    }

    /// An exact midpoint between two adjacent grid entries keeps the **even** code, which
    /// is the upper one for four of the six pairs that admit a tie — adjacent codes differ
    /// in parity, so "the even code" and "the lower code" part company on half of them.
    #[test]
    fn a_grid_midpoint_ties_to_the_even_code() {
        for code in 0..NF4_LUT.len() - 1 {
            let midpoint = (NF4_LUT[code] + NF4_LUT[code + 1]) / 2.0;
            let chosen = nearest_grid_code(midpoint, 1.0).bits;
            // Only an exactly-representable midpoint is a tie; the others land nearer one
            // side and this asserts the choice the distances actually imply.
            let distances = (
                (NF4_LUT[code] - midpoint).abs(),
                (NF4_LUT[code + 1] - midpoint).abs(),
            );
            let expected = match distances.0.partial_cmp(&distances.1) {
                Some(std::cmp::Ordering::Less) => code,
                Some(std::cmp::Ordering::Greater) => code + 1,
                // An exact tie: the even code, which is what the rule says and what "the
                // lower of the two" would have got wrong for every odd-indexed pair.
                _ => {
                    if code.is_multiple_of(2) {
                        code
                    } else {
                        code + 1
                    }
                }
            };
            assert_eq!(
                chosen,
                expected as u64,
                "midpoint of codes {code} and {}",
                code + 1
            );
            if distances.0 == distances.1 {
                assert_eq!(chosen % 2, 0, "a tie must keep the even code");
            }
        }
    }

    #[test]
    fn a_zero_scale_encodes_the_grid_s_zero() {
        assert_eq!(nearest_grid_code(0.0, 0.0).bits, NF4_ZERO_CODE);
        assert_eq!(nearest_grid_code(5.0, 0.0).bits, NF4_ZERO_CODE);
    }

    /// The constant the zero-scale branch pairs with code 7, checked against the grid
    /// rather than trusted: it must be the negative entry closest to zero.
    #[test]
    fn the_negative_entry_nearest_zero_is_code_six() {
        let nearest = (0..NF4_LUT.len())
            .filter(|&c| NF4_LUT[c] < 0.0)
            .min_by(|&a, &b| NF4_LUT[a].abs().total_cmp(&NF4_LUT[b].abs()))
            .expect("the grid has negative entries");
        assert_eq!(nearest as u64, NF4_NEAREST_NEGATIVE_CODE);
    }

    /// A negative zero survives a **non-zero** scale wherever the arithmetic lets it: a
    /// scale small enough that a negative entry's product underflows reconstructs `-0.0`.
    ///
    /// The boundary is exact and worth pinning, because it is the evidence round 4 of PR
    /// #338's review supplied and round 5 found contradicted in the specification. With
    /// `u = 2^-149`, code 6's product rounds to `-0.0` for scales `u` through `5u` and to
    /// `-u` at `6u` — so `6u` is the first scale where a `-0.0` source has no exact
    /// encoding, and the loss there belongs to the representation.
    #[test]
    fn a_subnormal_scale_can_still_represent_a_negative_zero() {
        let u = f32::from_bits(1);
        for multiple in 1..=5u32 {
            let scale = u * multiple as f32;
            let got = nearest_grid_code(-0.0, scale);
            assert_eq!(
                got.bits, NF4_NEAREST_NEGATIVE_CODE,
                "scale {multiple}u must keep the sign"
            );
            assert!(!got.saturated, "an exactly represented zero is not clipped");
            assert_eq!(
                Kind::Nf4.reconstruct(scale, 0, got.bits).to_bits(),
                (-0.0f32).to_bits(),
                "scale {multiple}u"
            );
        }

        // The first scale with no negative-zero product, and an ordinary one: the nearest
        // entry wins and the sign is lost to the representation, which is a different kind
        // of loss (`element-types.md § Subnormals and Signed Zero`).
        for scale in [u * 6.0, 1.0] {
            let got = nearest_grid_code(-0.0, scale);
            assert_eq!(got.bits, NF4_ZERO_CODE, "scale {scale:e}");
            assert_eq!(
                Kind::Nf4.reconstruct(scale, 0, got.bits).to_bits(),
                0.0f32.to_bits(),
                "scale {scale:e} reconstructs a positive zero"
            );
        }

        // A positive zero needs nothing special: code 7's product is positive for every
        // positive scale.
        assert_eq!(nearest_grid_code(0.0, u).bits, NF4_ZERO_CODE);
        assert_eq!(nearest_grid_code(0.0, 1.0).bits, NF4_ZERO_CODE);
    }

    /// A zero scale preserves the source's zero sign, which these parameters can represent
    /// exactly: the stored code is whichever half of the grid makes the product match.
    ///
    /// All four sign combinations, asserted on the stored code *and* on the bit pattern it
    /// reconstructs — the values all compare equal to `0.0`, so only the bits distinguish
    /// them. Settles PR #338's round-4 decision (issue #341, question 2).
    #[test]
    fn a_zero_scale_keeps_the_source_s_zero_sign() {
        for (scale, source, code, reconstructed) in [
            (0.0f32, 0.0f32, NF4_ZERO_CODE, 0.0f32),
            (0.0, -0.0, NF4_NEAREST_NEGATIVE_CODE, -0.0),
            (-0.0, 0.0, NF4_NEAREST_NEGATIVE_CODE, 0.0),
            (-0.0, -0.0, NF4_ZERO_CODE, -0.0),
        ] {
            let got = nearest_grid_code(source, scale);
            assert_eq!(got.bits, code, "scale {scale:?}, source {source:?}");
            assert!(!got.saturated, "a zero is represented, not clipped");
            assert_eq!(
                Kind::Nf4.reconstruct(scale, 0, got.bits).to_bits(),
                reconstructed.to_bits(),
                "scale {scale:?}, source {source:?}"
            );
        }

        // A non-zero source is still clipped to zero, and keeps its own sign there.
        for (source, code) in [(5.0f32, NF4_ZERO_CODE), (-5.0, NF4_NEAREST_NEGATIVE_CODE)] {
            let got = nearest_grid_code(source, 0.0);
            assert_eq!(got.bits, code, "source {source:?}");
            assert!(
                got.saturated,
                "a non-zero value clipped to zero is saturation"
            );
        }
    }
}
