//! What a quantization scheme's arithmetic is, resolved from the scheme and its storage
//! type together.
//!
//! The classification is shared by both directions, and has to be: a quantization writes
//! the quanta a dequantization reads, so a storage type one of them treats as an integer
//! and the other as a float would make the pair disagree about the tensor it just
//! produced. The *arithmetic* is each direction's own — [`crate::dequant`] computes the
//! value a quantum stands for, [`crate::quant`] the quantum that stands for a value — and
//! only the classification lives here.

use hurray_core::{ElementType, QuantizationDescriptor};

use crate::cast::{value_form, FloatRepr, IntRepr, ValueForm};
use crate::error::{Error, Result};

/// What a stored quantum and its parameters come to, by scheme — the three formulas
/// `quantization.md` defines, with the storage interpretation each needs.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Kind {
    /// The affine schemes: `scale * (q - zero_point)`, `q` a stored integer.
    Affine(IntRepr),
    /// NF4: `scale * NF4_LUT[q]`, `q` a 4-bit index into the format's own grid.
    Nf4,
    /// MXFP: `scale * value_of(q)`, `q` an integer or a float by its storage type.
    Mxfp(Quantum),
}

/// How MXFP's storage element denotes a number: MXFP is the one scheme whose storage may
/// be a float type (MXFP8, MXFP6, MXFP4) as well as an integer one (MXINT8, MXINT4).
#[derive(Debug, Clone, Copy)]
pub(crate) enum Quantum {
    Int(IntRepr),
    Float(FloatRepr),
}

impl Quantum {
    /// The real number the stored element denotes, in the formula's `float32`.
    #[inline]
    pub(crate) fn value(self, bits: u64) -> f32 {
        match self {
            // Exact for every MXFP integer storage type: `int8` and `int4` magnitudes are
            // far below `float32`'s 24 significand bits.
            Quantum::Int(repr) => repr.decode(bits) as f32,
            // Exact likewise: every MXFP float storage type is a subset of `float32`,
            // NaN and infinity included.
            Quantum::Float(repr) => repr.decode(bits) as f32,
        }
    }

    /// Whether this storage can hold a NaN, which is the only way an MXFP tensor's
    /// dequantized value becomes one.
    pub(crate) fn has_nan(self) -> bool {
        match self {
            Quantum::Int(_) => false,
            Quantum::Float(repr) => repr.has_nan,
        }
    }
}

impl Kind {
    /// The `float32` a stored quantum denotes, under this scheme's own dequantization
    /// formula.
    ///
    /// **The** implementation of that arithmetic, and it is shared deliberately.
    /// [`crate::dequant`] uses it to convert a quantized tensor, and [`crate::quant`] uses
    /// it to check that a *derived* encoding reconstructs finitely — and a second copy is
    /// how the two would come to disagree about the tensor one of them just produced. The
    /// three rules each formula needs are here once:
    ///
    /// - The affine difference is exact in `i128`, where `quantization.md` specifies
    ///   `int32`: the two agree for every storage type whose range cannot overflow it, and
    ///   for `int32`/`uint32` storage — where the specified arithmetic can overflow and says
    ///   nothing about what then happens — this is the mathematical answer rather than a
    ///   wrap ([#319](https://github.com/pgillet/hurray/issues/319)). The cast to `float32`
    ///   rounds to nearest with ties to even, as the formula requires.
    /// - NF4's quantum is the low 4 bits, its storage type being `uint4`.
    /// - MXFP's storage denotes an integer or a float by its own type.
    #[inline]
    pub(crate) fn reconstruct(self, scale: f32, zero_point: i128, bits: u64) -> f32 {
        match self {
            Kind::Affine(repr) => (repr.decode(bits) - zero_point) as f32 * scale,
            Kind::Nf4 => scale * hurray_core::NF4_LUT[(bits & 0xF) as usize],
            Kind::Mxfp(q) => scale * q.value(bits),
        }
    }
}

/// How a scheme reads one stored quantum, from the scheme and the storage type together.
///
/// Fallible rather than total, and the error is the same one
/// [`QuantizationDescriptor::is_valid_storage_type`] raises: that check has already passed
/// when this runs, so the arms below cannot fail — but saying so with an error rather than
/// a panic is what keeps the two lists' agreement a fact to be rechecked instead of an
/// assumption to be crashed on.
pub(crate) fn quantum_of(scheme: &QuantizationDescriptor, storage: ElementType) -> Result<Kind> {
    let form = value_form(storage);
    let kind = match (scheme, form) {
        (
            QuantizationDescriptor::PerTensorAffine(_)
            | QuantizationDescriptor::PerChannelAffine(_)
            | QuantizationDescriptor::PerBlockAffine(_),
            Some(ValueForm::Int(repr)),
        ) => Kind::Affine(repr),
        // NF4's storage is `uint4`, and the code is an index rather than a number — the
        // grid is what gives it a value, so no integer form is needed.
        (QuantizationDescriptor::Nf4(_), Some(ValueForm::Int(_))) => Kind::Nf4,
        (QuantizationDescriptor::Mxfp(_), Some(ValueForm::Int(repr))) => {
            Kind::Mxfp(Quantum::Int(repr))
        }
        (QuantizationDescriptor::Mxfp(_), Some(ValueForm::Float { repr, .. })) => {
            Kind::Mxfp(Quantum::Float(repr))
        }
        _ => return Err(invalid_storage(scheme, storage)),
    };
    Ok(kind)
}

/// The float form of a `scale_type_tag`.
///
/// `float32` for per-tensor and per-channel affine, which this version of the
/// specification locks to it, and one of `float16`, `bfloat16` or `float32` for per-block
/// affine — a set `hurray-core` enforces when the scheme decodes, which is why the error
/// here is unreachable rather than a case a caller meets.
pub(crate) fn scale_repr(scale_type: ElementType) -> Result<FloatRepr> {
    match value_form(scale_type) {
        Some(ValueForm::Float { repr, .. }) => Ok(repr),
        _ => Err(hurray_core::Error::InvalidQuantization(format!(
            "element type {scale_type} is not a scale type any quantization scheme defines"
        ))
        .into()),
    }
}

/// The error a storage type the scheme does not permit raises.
pub(crate) fn invalid_storage(scheme: &QuantizationDescriptor, storage: ElementType) -> Error {
    hurray_core::Error::InvalidQuantization(format!(
        "element type {storage} is not a valid storage type for quantization scheme \
         0x{:02X}",
        scheme.scheme_tag().tag()
    ))
    .into()
}
