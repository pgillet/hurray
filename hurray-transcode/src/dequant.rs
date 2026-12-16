//! Dequantization: a quantized tensor read as the float values it stands for.
//!
//! A quantized tensor's logical value is not what its storage buffer holds — it is what
//! the scheme's dequantization formula computes from that storage and the scheme's
//! parameters. So converting one to a float type is not a cast of its `type_tag`: an
//! `int8` tensor under a per-tensor affine scheme and a plain `int8` tensor have the same
//! element type and different values, and only the first has a scale. That is why this
//! module exists beside [`crate::cast`] rather than inside it.
//!
//! # The arithmetic, which the specification pins
//!
//! Every scheme defines its own formula, and all four affine-family variants define it in
//! `float32`:
//!
//! | Scheme | Value of a stored quantum `q` |
//! |---|---|
//! | per-tensor / per-channel / per-block affine | `scale * (q - zero_point)` |
//! | NF4 | `scale * NF4_LUT[q]` |
//! | MXFP | `2^(e - 127) * value_of(q)`, `e` the block's `float8_e8m0` byte |
//!
//! The result type is `float32`, and a wider target **widens that result** rather than
//! recomputing the multiplication in `float64`
//! (`quantization/per-tensor-affine.md § Dequantization Formula`). Recomputing would be
//! more accurate and would produce different bytes from every other implementation, which
//! is the wrong trade for an interchange crate (ADR-044 § 15). MXFP is pinned to `float32`
//! on the same grounds, where its own section permits "`float32` (or higher)"
//! ([#276](https://github.com/pgillet/hurray/issues/276)).
//!
//! A narrower float target is this value **then a cast**, under
//! `element-types.md § Conversion Arithmetic` — so `float32` and `float64` are the only
//! exact destinations, which is what [`Dequant::is_exact`] reports and what decides
//! whether the source's statistics survive (ADR-044 § 7).

use hurray_core::descriptor::TensorDescriptor;
use hurray_core::{
    validate_axis, validate_buffer_placement, ElementType, Mxfp, QuantizationDescriptor, Shape,
    NF4_LUT,
};

use crate::cast::{value_form, FloatRepr, Gate, IntRepr, Storage, ValueForm};
use crate::dest::DestinationBytes;
use crate::error::{Error, Result};
use crate::width::ElementWidth;

/// A planned dequantization: how a stored quantum is read, which parameters govern it,
/// what the two come to, and how the result is written.
#[derive(Debug, Clone)]
pub(crate) struct Dequant {
    storage: Storage,
    kind: Kind,
    params: Params,
    dst: Storage,
    dst_repr: FloatRepr,
}

/// What a stored quantum and its parameters come to, by scheme — the three formulas of
/// this module's table, with the storage interpretation each needs.
#[derive(Debug, Clone, Copy)]
enum Kind {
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
enum Quantum {
    Int(IntRepr),
    Float(FloatRepr),
}

impl Quantum {
    /// The real number the stored element denotes, in the formula's `float32`.
    #[inline]
    fn value(self, bits: u64) -> f32 {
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
    fn has_nan(self) -> bool {
        match self {
            Quantum::Int(_) => false,
            Quantum::Float(repr) => repr.has_nan,
        }
    }
}

/// Which parameters govern which element.
#[derive(Debug, Clone)]
enum Params {
    /// Per-tensor affine, whose scale and zero point are descriptor *fields*: one pair
    /// for the whole tensor, read once at plan time and never from a buffer.
    Tensor { scale: f32, zero_point: i128 },
    /// Every other scheme, whose parameters live in buffers: one entry per index along
    /// `axis` (per-channel), or one per block of `block_size` along it (per-block affine,
    /// NF4, MXFP).
    ///
    /// Per-channel is the degenerate case of the same arithmetic — `block_size = 1` with
    /// no contribution from any other axis — which is why there is one arm here and not
    /// two. `quantization/per-block-affine.md § Block Layout` defines the block index as
    /// `outer * num_blocks_per_axis + floor(i_axis / block_size)` with `outer` the
    /// row-major index over the remaining dimensions, and `strides` is that `outer`
    /// factored per axis so the slot is one fold and one division.
    Indexed {
        axis: usize,
        block_size: u64,
        strides: Vec<u64>,
        /// Parameter entries, which both arrays have exactly one of.
        count: u64,
        scale: ScaleArray,
        /// Absent for a symmetric scheme, whose zero point is implicitly zero, and for
        /// NF4 and MXFP, which have none at all.
        zero_point: Option<ZeroPointArray>,
    },
}

/// How a scheme groups elements onto parameter slots — the two shapes the specification
/// defines, and the only difference between them: whether an element's *other* axes move
/// the slot.
///
/// Kept as a named choice rather than as a `block_size` of 1, which would be the same
/// arithmetic by accident: every block scheme's minimum `block_size` is at least 2, so
/// "one element per block" is unsayable in the format and a reader that inferred
/// per-channel from it would be relying on that.
#[derive(Debug, Clone, Copy)]
enum Grouping {
    /// One slot per index along the quantized axis (per-channel affine).
    Channel,
    /// One slot per block of this many elements along it, at every outer position
    /// (per-block affine, NF4, MXFP).
    Blocks(u64),
}

impl Grouping {
    /// Elements per slot along the quantized axis.
    const fn block_size(self) -> u64 {
        match self {
            Grouping::Channel => 1,
            Grouping::Blocks(size) => size,
        }
    }
}

/// Where a scale array sits, and how one of its entries is stored.
///
/// Scales and zero points are separate types rather than one with an entry kind, so that
/// "read this zero point as a scale" is not a state the code can reach: the two differ in
/// width, in validity rule and in arithmetic, and only the scale's width varies.
#[derive(Debug, Clone, Copy)]
struct ScaleArray {
    buffer: usize,
    /// Bytes from the buffer's start to the array's first entry. Always zero for a scale:
    /// a shared buffer entry puts the scales first
    /// (`quantization.md § Buffer Table Placement Rules` rule 3).
    base: usize,
    /// Bytes every entry occupies together, derived once under a check so that no later
    /// read has to multiply a count by a width again (see [`array_span`]).
    span: usize,
    entry: ScaleEntry,
}

/// How one scale is stored, which differs by scheme and by `scale_type_tag`.
#[derive(Debug, Clone, Copy)]
enum ScaleEntry {
    /// An affine or NF4 scale: `float32`, or — for per-block affine alone — a `float16`
    /// or `bfloat16` widened losslessly to `float32` before the multiplication
    /// (`quantization/per-block-affine.md § Dequantization Formula`).
    Float(FloatRepr),
    /// MXFP's shared exponent: one `float8_e8m0` byte denoting `2^(e - 127)`.
    SharedExponent,
}

/// Where a zero-point array sits. Its entries are `int32` whatever the storage type's
/// width (`quantization/per-channel-affine.md § Referenced Buffers`).
#[derive(Debug, Clone, Copy)]
struct ZeroPointArray {
    buffer: usize,
    /// Bytes every entry occupies together. See [`ScaleArray::span`].
    span: usize,
    /// Bytes from the buffer's start to the array's first entry. Zero, except where the
    /// two arrays share one buffer entry, which rule 3 makes the concatenation
    /// `[scales | zero_points]` — whose wording says both arrays start at offset 0, which
    /// a concatenation cannot ([#320](https://github.com/pgillet/hurray/issues/320)); the
    /// concatenation is what the same rule requires a reader to interpret, so that is
    /// what this follows.
    base: usize,
}

/// Bytes one zero point occupies.
const ZERO_POINT_BYTES: usize = 4;

impl ScaleEntry {
    /// Bytes one entry occupies.
    const fn bytes(self) -> usize {
        match self {
            ScaleEntry::Float(repr) => repr.byte_width(),
            ScaleEntry::SharedExponent => 1,
        }
    }
}

impl ScaleArray {
    /// Where entry `slot` starts. In bounds for every `slot` below the count the span was
    /// derived from, which is what [`array_span`]'s check established.
    #[inline]
    fn at(&self, slot: u64) -> usize {
        self.base + self.entry.bytes() * slot as usize
    }

    /// One past the array's last byte.
    #[inline]
    const fn end(&self) -> usize {
        self.base + self.span
    }

    /// The scale at `slot`, in the formula's `float32`.
    ///
    /// Indexing rather than `get`: the array was bounds-checked against this buffer by
    /// [`Dequant::validate_params`], which every entry point to a run or a survey passes
    /// through, and the slot by the distinctness proof that bounds every logical index.
    #[inline]
    fn read(&self, buffers: &[&[u8]], slot: u64) -> f32 {
        let at = self.at(slot);
        let bytes = &buffers[self.buffer][at..at + self.entry.bytes()];
        match self.entry {
            ScaleEntry::Float(repr) => {
                let mut raw = [0u8; 4];
                raw[..bytes.len()].copy_from_slice(bytes);
                // Lossless for all three permitted scale types: `float16` and `bfloat16`
                // are subsets of `float32`, which is what the per-block formula's
                // "widened losslessly" requires.
                repr.decode(u64::from(u32::from_le_bytes(raw))) as f32
            }
            // The format's own encoding, read through `hurray-core` rather than
            // re-derived here: `validate_params` has refused the two reserved patterns it
            // is not defined for.
            ScaleEntry::SharedExponent => Mxfp::scale_value(bytes[0]),
        }
    }
}

impl ZeroPointArray {
    /// Where entry `slot` starts. Bounded as [`ScaleArray::at`] is.
    #[inline]
    fn at(&self, slot: u64) -> usize {
        self.base + ZERO_POINT_BYTES * slot as usize
    }

    /// One past the array's last byte.
    #[inline]
    const fn end(&self) -> usize {
        self.base + self.span
    }

    /// The zero point at `slot`, bounded as [`ScaleArray::read`]'s scale is.
    #[inline]
    fn read(&self, buffers: &[&[u8]], slot: u64) -> i128 {
        let at = self.at(slot);
        let mut raw = [0u8; ZERO_POINT_BYTES];
        raw.copy_from_slice(&buffers[self.buffer][at..at + ZERO_POINT_BYTES]);
        i128::from(i32::from_le_bytes(raw))
    }
}

impl Dequant {
    /// Plans the dequantization of `source` into element type `to`.
    ///
    /// # Errors
    ///
    /// [`Error::UnsupportedConversion`] for a target that is not a float type this crate
    /// converts, and for the one scheme shape whose storage addressing the specification
    /// does not determine — a per-block affine or NF4 tensor with a partial trailing
    /// block. [`Error::Core`] for a quantization section that contradicts the tensor it
    /// annotates: an invalid scheme descriptor, a storage type the scheme does not
    /// permit, an axis outside the rank, a parameter buffer index that is out of range,
    /// aliases the data buffer or sits on another device. [`Error::ParameterBufferSize`]
    /// for a parameter buffer whose declared size is not the one its scheme requires.
    pub(crate) fn plan(
        source: &TensorDescriptor,
        scheme: &[u8],
        to: ElementType,
        src_width: ElementWidth,
    ) -> Result<Self> {
        // The section's bytes are an argument rather than a field read, so that "a
        // dequantization of an unquantized tensor" is not a state this function has to
        // have an answer for.
        let (scheme, _) = QuantizationDescriptor::decode(scheme)?;
        let shape = &source.shape;
        let storage = source.element_type;

        let refuse = |reason: &'static str| Error::UnsupportedConversion {
            from: format!(
                "a tensor quantized with scheme 0x{:02X}",
                scheme.scheme_tag().tag()
            ),
            to: format!("element type {to}"),
            reason,
        };
        // The target is read first, so a request for a type this crate cannot write is
        // named as the type pair it is rather than as a scheme that failed to validate.
        let Some(ValueForm::Float {
            repr: dst_repr,
            components: 1,
        }) = value_form(to)
        else {
            return Err(refuse(
                "dequantization produces a real-valued float32, which a float64 target \
                 widens and a narrower float target rounds (quantization.md); an integer, \
                 a bool or a complex target is not a float type the specification's \
                 dequantization formulas produce, and an extension type has no arithmetic \
                 at all (ADR-044 § 14g)",
            ));
        };
        if !scheme.is_valid_storage_type(storage) {
            return Err(invalid_storage(&scheme, storage));
        }
        // Buffer 0 holds the tensor data for every dense layout, and this version plans
        // dense layouts only (`quantization.md § Buffer Table Placement Rules` rule 1).
        validate_buffer_placement(&scheme, &source.buffers, 0)?;

        let kind = quantum_of(&scheme, storage)?;
        let params = Self::params(&scheme, shape, storage, &refuse)?;
        params.validate_sizes(source)?;

        Ok(Self {
            storage: Storage::new(src_width, 1),
            kind,
            params,
            dst: Storage::new(ElementWidth::from_type(to, None)?, 1),
            dst_repr,
        })
    }

    /// Resolves the scheme's parameter addressing against the shape it annotates.
    fn params(
        scheme: &QuantizationDescriptor,
        shape: &Shape,
        storage: ElementType,
        refuse: &impl Fn(&'static str) -> Error,
    ) -> Result<Params> {
        match scheme {
            QuantizationDescriptor::PerTensorAffine(q) => {
                q.validate_zero_point_for(storage)?;
                Ok(Params::Tensor {
                    scale: q.scale(),
                    zero_point: i128::from(q.zero_point()),
                })
            }
            QuantizationDescriptor::PerChannelAffine(q) => {
                let axis = Self::axis(q.axis(), shape)?;
                Params::indexed(
                    shape,
                    axis,
                    Grouping::Channel,
                    ScaleEntry::Float(scale_repr(q.scale_type())?),
                    q.scale_buffer_index(),
                    q.zero_point_buffer_index(),
                )
            }
            QuantizationDescriptor::PerBlockAffine(q) => {
                let axis = Self::axis(q.axis(), shape)?;
                q.validate_against_shape_axis(shape.dims()[axis])?;
                Self::whole_blocks(shape.dims()[axis], q.block_size(), refuse)?;
                Params::indexed(
                    shape,
                    axis,
                    Grouping::Blocks(u64::from(q.block_size())),
                    ScaleEntry::Float(scale_repr(q.scale_type())?),
                    q.scale_buffer_index(),
                    q.zero_point_buffer_index(),
                )
            }
            QuantizationDescriptor::Nf4(q) => {
                let axis = Self::axis(q.axis(), shape)?;
                q.validate_against_shape_axis(shape.dims()[axis])?;
                Self::whole_blocks(shape.dims()[axis], q.block_size(), refuse)?;
                Params::indexed(
                    shape,
                    axis,
                    Grouping::Blocks(u64::from(q.block_size())),
                    // NF4's scale is the block's absmax, a `float32` (`nf4.md`).
                    ScaleEntry::Float(FloatRepr::F32),
                    q.scale_buffer_index(),
                    None,
                )
            }
            QuantizationDescriptor::Mxfp(q) => {
                let axis = Self::axis(q.axis(), shape)?;
                // MXFP forbids a partial trailing block outright, so its own validation
                // is the whole-block check the other two block schemes need separately.
                q.validate_against_shape_axis(shape.dims()[axis])?;
                Params::indexed(
                    shape,
                    axis,
                    Grouping::Blocks(u64::from(q.block_size())),
                    ScaleEntry::SharedExponent,
                    q.scale_buffer_index(),
                    None,
                )
            }
        }
    }

    /// The quantization axis as an index into the shape.
    fn axis(axis: u32, shape: &Shape) -> Result<usize> {
        validate_axis(axis, shape.rank() as u32)?;
        Ok(axis as usize)
    }

    /// Refuses a per-block affine or NF4 tensor whose quantized axis does not divide into
    /// whole blocks.
    ///
    /// # Why a conformant descriptor is refused here
    ///
    /// `quantization/per-block-affine.md § Padding` requires that the storage buffer
    /// "still allocate space for a full block of `K` elements" for the final partial block
    /// **of each outer position**, with the unused trailing elements zeroed and ignored by
    /// a reader. That places storage between the valid elements of one outer position and
    /// the first element of the next — but a tensor's element addresses come from its
    /// **layout** alone, and no layout descriptor carries the padded stride that placement
    /// would need. `memory-layout.md § Buffer Size` sizes a buffer from the layout's own
    /// span, which has no room for it either.
    ///
    /// So the two readings disagree about where element `[1, 0]` of a `[4, 65]` tensor
    /// with `block_size = 32` sits — 96 elements above `[0, 0]` if the padding is in
    /// place, 65 if the layout determines the addresses — and the second reading leaves
    /// "a full block" and its mandatory zeros with no location at all. Whichever this
    /// crate picked would become an argument the specification then has to accommodate,
    /// which is the shape of ADR-044's routed finding 1. It picks neither
    /// ([#318](https://github.com/pgillet/hurray/issues/318)); the whole-block case, which
    /// the two readings agree on exactly, is supported.
    fn whole_blocks(
        shape_axis: u64,
        block_size: u32,
        refuse: &impl Fn(&'static str) -> Error,
    ) -> Result<()> {
        if !shape_axis.is_multiple_of(u64::from(block_size)) {
            return Err(refuse(
                "this tensor has a partial trailing block, and the specification does not \
                 determine where its mandatory padding sits: per-block-affine.md § Padding \
                 places a full block's storage at every outer position, while the layout \
                 descriptor — which is what addresses every element — carries no padded \
                 stride and memory-layout.md § Buffer Size leaves no room for one. A \
                 quantized axis that divides into whole blocks is unambiguous and is \
                 supported",
            ));
        }
        Ok(())
    }

    /// How the dequantized value is written.
    pub(crate) fn dst_storage(&self) -> Storage {
        self.dst
    }

    /// Whether the target reproduces every dequantized value exactly — which is what
    /// decides whether the source's statistics survive (ADR-044 § 7).
    ///
    /// True for `float32`, the type the formulas produce, and for `float64`, which widens
    /// it losslessly. A narrower target is a cast after the dequantization and rounds.
    pub(crate) fn is_exact(&self) -> bool {
        self.dst_repr.covers(FloatRepr::F32)
    }

    /// What a survey must establish about the dequantized values, or `None` when the
    /// target represents everything this scheme can produce.
    ///
    /// The gate is over `float32`, because that is what a dequantization produces: the
    /// value handed to [`Gate::refuse`] is the formula's own result, and the predicate is
    /// the one a `float32` source would get.
    ///
    /// Which non-finite values a scheme can produce is a property of its arithmetic:
    ///
    /// - **affine** — never a NaN (a finite non-zero scale times an integer difference),
    ///   but an infinity by overflow, a scale near `float32`'s maximum times a large
    ///   quantum leaving the finite range;
    /// - **NF4** — neither: the grid lies in `[-1, 1]` and the scale is finite, so the
    ///   product's magnitude never exceeds the scale's;
    /// - **MXFP** — a NaN exactly when its storage type has one, and an infinity by
    ///   overflow, a shared exponent reaching `2^127`.
    pub(crate) fn gate(&self) -> Option<Gate> {
        let (nan, infinity) = match self.kind {
            Kind::Affine(_) => (false, true),
            Kind::Nf4 => (false, false),
            Kind::Mxfp(q) => (q.has_nan(), true),
        };
        let nan = nan && !self.dst_repr.has_nan;
        let infinity = infinity && !self.dst_repr.has_inf;
        (nan || infinity).then_some(Gate::NonFinite {
            src: FloatRepr::F32,
            nan,
            infinity,
        })
    }

    /// Whether this scheme's parameter *values* live in buffers, and therefore need a
    /// survey to establish that they are values the scheme permits.
    pub(crate) fn surveys_parameters(&self) -> bool {
        matches!(self.params, Params::Indexed { .. })
    }

    /// Whether an element's value is selected by its logical **index** as well as by the
    /// element it stores — which is what decides whether one stored quantum shared by
    /// several indices is one value or several
    /// ([`crate::remap::Work::value_depends_on_index`]).
    ///
    /// A different question from [`Dequant::surveys_parameters`], and deliberately its own
    /// method although every scheme this version supports answers both the same way: a
    /// scheme keeps its parameters in buffers *because* it has one per channel or per
    /// block, so today "surveyed" and "index-selected" coincide. They are not the same
    /// property — a future scheme could carry per-index parameters inline, or buffered
    /// parameters that apply uniformly — and conflating them would make whichever one
    /// stopped being true the harder to find.
    pub(crate) fn value_depends_on_index(&self) -> bool {
        match &self.params {
            // One pair for the whole tensor: the index selects nothing.
            Params::Tensor { .. } => false,
            // The slot is computed from the index (`slot_of`), so two indices sharing a
            // stored quantum need not share a value.
            Params::Indexed { .. } => true,
        }
    }

    /// Establishes that each parameter array **fits** the buffer it was given.
    ///
    /// `O(1)` per array, and checked on every call that reads bytes, because it is what
    /// bounds every parameter read in the run loop: those index rather than `get`, and a
    /// buffer shorter than its array would otherwise reach them.
    pub(crate) fn validate_bounds(&self, buffers: &[&[u8]]) -> Result<()> {
        let Params::Indexed {
            scale, zero_point, ..
        } = &self.params
        else {
            return Ok(());
        };
        array_bytes(buffers, scale.buffer, Role::Scale, scale.end())?;
        if let Some(zero_point) = zero_point {
            array_bytes(
                buffers,
                zero_point.buffer,
                Role::ZeroPoint,
                zero_point.end(),
            )?;
        }
        Ok(())
    }

    /// Establishes that the parameter *values* are ones their scheme permits.
    ///
    /// A **survey**, and for the reason ADR-044 § 13 gives for every other data-level
    /// check: this is one pass over the parameters — the element count divided by the
    /// block size — and paying it on every run would tax the conforming case, quadratically
    /// so for a caller driving the work items itself. The specification puts it exactly
    /// here: a reader "MAY defer the per-element validity check on the scale and
    /// zero-point arrays to the first dequantization attempt"
    /// (`quantization/per-channel-affine.md § Validity Constraints`).
    ///
    /// What a run does afterwards is what ADR-044 § 4 says of any surveyed plan: against
    /// the bytes surveyed it is exact, and against parameters mutated since it produces a
    /// **wrong value** — never a read outside a buffer, which [`Dequant::validate_bounds`]
    /// keeps true on every call.
    pub(crate) fn validate_values(&self, buffers: &[&[u8]]) -> Result<()> {
        let Params::Indexed {
            count,
            scale,
            zero_point,
            ..
        } = &self.params
        else {
            // A per-tensor scale and zero point are descriptor fields, validated by
            // `hurray-core` when the scheme decoded and against the storage type at plan
            // time. There is nothing in a buffer to check.
            return Ok(());
        };

        let scales = array_bytes(buffers, scale.buffer, Role::Scale, scale.end())?;
        for slot in 0..*count {
            let invalid = match scale.entry {
                // `0x00` and `0xFF` are reserved NaN patterns of `float8_e8m0`, and MXFP
                // forbids both in a scale buffer (`mxfp.md`, OCP MX v1.0 § 5.6). Checked
                // on the stored byte, because reading one turns it into `0.0` or an
                // infinity — neither of which is a scale, and both of which would
                // otherwise pass a finiteness test in one direction or the other.
                ScaleEntry::SharedExponent => matches!(scales[scale.at(slot)], 0x00 | 0xFF),
                ScaleEntry::Float(_) => {
                    let value = scale.read(buffers, slot);
                    // Affine: finite and non-zero. NF4: finite and non-negative — its
                    // scale is a block's absolute maximum (`nf4.md`), so zero is the
                    // valid encoding of an all-zero block.
                    !value.is_finite()
                        || match self.kind {
                            Kind::Nf4 => value < 0.0,
                            _ => value == 0.0,
                        }
                }
            };
            if invalid {
                return Err(Error::InvalidQuantizationParameter {
                    buffer: scale.buffer,
                    role: Role::Scale.name(),
                    slot,
                });
            }
        }

        // A zero point is subtracted from a stored quantum, so one outside the storage
        // type's range is a value no element could have been quantized against. Only the
        // affine schemes have one at all.
        let (Some(zero_point), Kind::Affine(storage)) = (zero_point, self.kind) else {
            return Ok(());
        };
        array_bytes(
            buffers,
            zero_point.buffer,
            Role::ZeroPoint,
            zero_point.end(),
        )?;
        for slot in 0..*count {
            let value = zero_point.read(buffers, slot);
            if value < storage.min() || value > storage.max() {
                return Err(Error::InvalidQuantizationParameter {
                    buffer: zero_point.buffer,
                    role: Role::ZeroPoint.name(),
                    slot,
                });
            }
        }
        Ok(())
    }

    /// The value logical index `idx` stands for, as the formula's `float32` widened to
    /// the carrier every float encoding in this crate reads.
    ///
    /// Widened, never recomputed: `float64` holds every `float32` exactly, so this is the
    /// specification's "a wider target widens this `float32` result".
    #[inline]
    pub(crate) fn value(&self, data: &[u8], buffers: &[&[u8]], at: usize, idx: &[u64]) -> f64 {
        let (scale, zero_point) = self.params.at(buffers, idx);
        let bits = self.storage.read(data, at, 0);
        let value = match self.kind {
            // The difference is exact in `i128`, where `quantization.md` specifies
            // `int32`: the two agree for every storage type whose range cannot overflow
            // it, and for `int32`/`uint32` storage — where the specified arithmetic can
            // overflow and says nothing about what then happens — this is the
            // mathematical answer rather than a wrap
            // ([#319](https://github.com/pgillet/hurray/issues/319)). The cast to
            // `float32` rounds to nearest with ties to even, as the formula requires.
            Kind::Affine(repr) => (repr.decode(bits) - zero_point) as f32 * scale,
            // The low 4 bits are the whole quantum: NF4's storage type is `uint4`.
            Kind::Nf4 => scale * NF4_LUT[(bits & 0xF) as usize],
            Kind::Mxfp(q) => scale * q.value(bits),
        };
        f64::from(value)
    }

    /// Writes one dequantized value into the destination.
    #[inline]
    pub(crate) fn write<D: DestinationBytes>(&self, dst: &mut D, at: usize, value: f64) {
        self.dst.write(dst, at, 0, self.dst_repr.encode(value));
    }
}

/// The parameter slot logical index `idx` falls in.
///
/// `quantization/per-block-affine.md § Block Layout`'s
/// `outer * num_blocks_per_axis + floor(i_axis / block_size)`, with `outer`'s row-major
/// multipliers folded into `strides` — zero for every axis of a per-channel scheme, whose
/// slot is the index along its axis alone.
#[inline]
fn slot_of(axis: usize, block_size: u64, strides: &[u64], idx: &[u64]) -> u64 {
    idx.iter()
        .zip(strides.iter())
        .fold(0u64, |acc, (&i, &stride)| acc + i * stride)
        + idx[axis] / block_size
}

/// Which of a scheme's two parameter arrays a check is about, so a refusal names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    Scale,
    ZeroPoint,
}

impl Role {
    const fn name(self) -> &'static str {
        match self {
            Role::Scale => "scale",
            Role::ZeroPoint => "zero point",
        }
    }
}

impl Params {
    /// The scale and zero point governing logical index `idx`.
    ///
    /// The match is per element, deliberately: unlike [`crate::remap`]'s addressing —
    /// where resolving the form per element measurably cost a path whose leaf is a
    /// `memcpy` — this leaf is a division, a buffer read and a floating-point multiply,
    /// beside which a two-arm match is noise.
    #[inline]
    fn at(&self, buffers: &[&[u8]], idx: &[u64]) -> (f32, i128) {
        match self {
            Params::Tensor { scale, zero_point } => (*scale, *zero_point),
            Params::Indexed {
                axis,
                block_size,
                strides,
                scale,
                zero_point,
                ..
            } => {
                let slot = slot_of(*axis, *block_size, strides, idx);
                (
                    scale.read(buffers, slot),
                    zero_point.map_or(0, |zp| zp.read(buffers, slot)),
                )
            }
        }
    }

    /// The buffer-backed arm, with the block arithmetic factored per axis.
    fn indexed(
        shape: &Shape,
        axis: usize,
        grouping: Grouping,
        scale: ScaleEntry,
        scale_buffer: u32,
        zero_point_buffer: Option<u32>,
    ) -> Result<Self> {
        let dims = shape.dims();
        let block_size = grouping.block_size();
        let mut strides = vec![0u64; dims.len()];
        if let Grouping::Blocks(_) = grouping {
            // `outer` is the row-major index over every dimension but `axis`, and a block
            // slot is `outer * num_blocks_per_axis + i_axis / block_size`. Folding
            // `num_blocks_per_axis` into each axis's own multiplier turns that into one
            // dot product plus one division, with the quantized axis contributing nothing
            // to the first term.
            let mut running = dims[axis].div_ceil(block_size);
            for k in (0..dims.len()).rev() {
                if k == axis {
                    continue;
                }
                strides[k] = running;
                running = running.saturating_mul(dims[k]);
            }
        }
        // Each scheme's § Referenced Buffers states this number, and it is **not** derived
        // from the index space: a per-channel array holds one entry per index along its
        // axis whatever the other axes are, so a tensor with an empty *other* axis has no
        // elements and still declares its scales. A block array multiplies by those other
        // axes, which is what makes ADR-007's empty-axis waiver — zero blocks, zero-byte
        // buffers — fall out rather than need a case.
        //
        // That every index maps inside this count is the invariant the reads rely on, and
        // it is asserted as a test over the same `strides` rather than used as the
        // definition here: deriving the length from the largest slot got the per-channel
        // empty-axis case wrong in exactly the direction that refuses a conforming
        // descriptor.
        let count = match grouping {
            Grouping::Channel => dims[axis],
            Grouping::Blocks(size) => dims[axis].div_ceil(size).saturating_mul(
                dims.iter()
                    .enumerate()
                    .filter(|&(k, _)| k != axis)
                    .fold(1u64, |acc, (_, &d)| acc.saturating_mul(d)),
            ),
        };
        // Both spans are derived here, under a check: a shape may declare a parameter
        // count whose byte span this host cannot address — and the planner reaches this
        // *before* it proves the tensor's own addresses representable, so there is no
        // earlier proof to lean on.
        let scale_span = array_span(scale.bytes(), count, "a scale array's byte span")?;
        let zero_point_span =
            array_span(ZERO_POINT_BYTES, count, "a zero-point array's byte span")?;
        // The two arrays share one buffer entry exactly when both fields carry the same
        // index, and the buffer is then the concatenation `[scales | zero_points]`
        // (`quantization.md § Buffer Table Placement Rules` rule 3).
        let shared = zero_point_buffer == Some(scale_buffer);
        let base = if shared { scale_span } else { 0 };
        // The concatenation has to fit too, and its sum is one more place a count can
        // leave the host's address space.
        if base.checked_add(zero_point_span).is_none() {
            return Err(Error::BeyondHostLimit {
                what: "a shared parameter buffer's byte span",
                value: i128::try_from(base).unwrap_or(i128::MAX)
                    + i128::try_from(zero_point_span).unwrap_or(i128::MAX),
                limit: usize::MAX as i128,
            });
        }
        Ok(Params::Indexed {
            axis,
            block_size,
            strides,
            count,
            scale: ScaleArray {
                buffer: scale_buffer as usize,
                base: 0,
                span: scale_span,
                entry: scale,
            },
            zero_point: zero_point_buffer.map(|buffer| ZeroPointArray {
                buffer: buffer as usize,
                base,
                span: zero_point_span,
            }),
        })
    }

    /// Checks the parameter buffers' **declared** sizes against the scheme's requirement,
    /// at plan time, so a conversion whose metadata cannot hold its parameters is refused
    /// before a caller allocates anything.
    ///
    /// Exactly the required size, which is what every scheme's § Referenced Buffers
    /// states — except for the shared entry of rule 3, which must accommodate both arrays
    /// and is therefore checked as a lower bound.
    fn validate_sizes(&self, source: &TensorDescriptor) -> Result<()> {
        let Params::Indexed {
            scale, zero_point, ..
        } = self
        else {
            return Ok(());
        };
        let scales = scale.span;
        let zero_points = zero_point.map_or(0, |zp| zp.span);
        match zero_point {
            // Rule 3's shared entry, holding both arrays end to end. A lower bound,
            // because that rule asks only that the entry *accommodate* them.
            Some(zp) if zp.buffer == scale.buffer => {
                declares(source, scale.buffer, Role::Scale, zp.end(), Bound::AtLeast)
            }
            Some(zp) => {
                declares(source, scale.buffer, Role::Scale, scales, Bound::Exactly)?;
                declares(
                    source,
                    zp.buffer,
                    Role::ZeroPoint,
                    zero_points,
                    Bound::Exactly,
                )
            }
            None => declares(source, scale.buffer, Role::Scale, scales, Bound::Exactly),
        }
    }
}

/// The byte span `count` entries of `entry_bytes` occupy, or a refusal where this host
/// cannot address it.
///
/// `count` comes from the **shape** rather than from the index space (see
/// [`Params::indexed`]), so it is bounded by what a descriptor may declare and not by what
/// a buffer may hold: a rank-2 shape with one enormous channel axis reaches this with a
/// span past `usize` while the tensor itself has few elements.
fn array_span(entry_bytes: usize, count: u64, what: &'static str) -> Result<usize> {
    let span = u64::try_from(entry_bytes)
        .ok()
        .and_then(|width| count.checked_mul(width))
        .and_then(|span| usize::try_from(span).ok());
    span.ok_or(Error::BeyondHostLimit {
        what,
        // Exact in `i128`: a `uint64` count times a width of at most four bytes.
        value: i128::from(count) * i128::try_from(entry_bytes).unwrap_or(i128::MAX),
        limit: usize::MAX as i128,
    })
}

/// The buffer an array lives in, checked long enough to hold it.
///
/// A run's buffers were already matched against the descriptor's handles, and the handles
/// against the scheme's own requirement at plan time — so this cannot fail in a
/// conforming call, and it is what lets every read below index rather than `get`.
fn array_bytes<'a>(
    buffers: &'a [&'a [u8]],
    buffer: usize,
    role: Role,
    needed: usize,
) -> Result<&'a [u8]> {
    let found = buffers.get(buffer).map_or(0, |bytes| bytes.len());
    if found < needed {
        return Err(Error::ParameterBufferSize {
            buffer,
            role: role.name(),
            expected: needed,
            found,
        });
    }
    Ok(buffers[buffer])
}

/// Whether a parameter buffer must be its array's size exactly, or merely hold it.
#[derive(Debug, Clone, Copy)]
enum Bound {
    Exactly,
    AtLeast,
}

/// Checks one parameter buffer's **declared** size against what its scheme requires.
fn declares(
    source: &TensorDescriptor,
    buffer: usize,
    role: Role,
    needed: usize,
    bound: Bound,
) -> Result<()> {
    let declared = source.buffers[buffer].byte_size();
    let ok = match bound {
        Bound::Exactly => declared == needed as u64,
        Bound::AtLeast => declared >= needed as u64,
    };
    if ok {
        return Ok(());
    }
    Err(Error::ParameterBufferSize {
        buffer,
        role: role.name(),
        expected: needed,
        found: declared as usize,
    })
}

/// How a scheme reads one stored quantum, from the scheme and the storage type together.
///
/// Fallible rather than total, and the error is the same one
/// [`QuantizationDescriptor::is_valid_storage_type`] raises: that check has already passed
/// when this runs, so the arms below cannot fail — but saying so with an error rather than
/// a panic is what keeps the two lists' agreement a fact to be rechecked instead of an
/// assumption to be crashed on.
fn quantum_of(scheme: &QuantizationDescriptor, storage: ElementType) -> Result<Kind> {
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
fn scale_repr(scale_type: ElementType) -> Result<FloatRepr> {
    match value_form(scale_type) {
        Some(ValueForm::Float { repr, .. }) => Ok(repr),
        _ => Err(hurray_core::Error::InvalidQuantization(format!(
            "element type {scale_type} is not a scale type any quantization scheme defines"
        ))
        .into()),
    }
}

/// The error a storage type the scheme does not permit raises.
fn invalid_storage(scheme: &QuantizationDescriptor, storage: ElementType) -> Error {
    hurray_core::Error::InvalidQuantization(format!(
        "element type {storage} is not a valid storage type for quantization scheme \
         0x{:02X}",
        scheme.scheme_tag().tag()
    ))
    .into()
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// `per-block-affine.md § Block Layout`, evaluated the way it is written: `outer` is
    /// the row-major index over every dimension but `axis`, formed here with its own loop
    /// rather than with the folded multipliers under test.
    fn block_index(dims: &[u64], axis: usize, block_size: u64, idx: &[u64]) -> u64 {
        let mut outer = 0u64;
        for (k, (&i, &d)) in idx.iter().zip(dims.iter()).enumerate() {
            if k == axis {
                continue;
            }
            outer = outer * d + i;
        }
        outer * dims[axis].div_ceil(block_size) + idx[axis] / block_size
    }

    fn indexed(dims: Vec<u64>, axis: usize, grouping: Grouping) -> Params {
        indexed_or_err(dims, axis, grouping).expect("a span this host can address")
    }

    fn indexed_or_err(dims: Vec<u64>, axis: usize, grouping: Grouping) -> Result<Params> {
        Params::indexed(
            &Shape::new(dims).unwrap(),
            axis,
            grouping,
            ScaleEntry::Float(FloatRepr::F32),
            1,
            None,
        )
    }

    fn parts(params: &Params) -> (usize, u64, Vec<u64>, u64) {
        match params {
            Params::Indexed {
                axis,
                block_size,
                strides,
                count,
                ..
            } => (*axis, *block_size, strides.clone(), *count),
            Params::Tensor { .. } => panic!("an indexed scheme"),
        }
    }

    /// The folded multipliers compute the specification's block index, for every index of
    /// a rank-3 tensor and for every axis — including the two where `outer` skips a
    /// dimension in the middle and at the end.
    #[test]
    fn the_folded_strides_compute_the_specification_s_block_index() {
        let dims = vec![3u64, 5, 4];
        for axis in 0..3usize {
            for block_size in [2u64, 4] {
                if block_size > dims[axis] {
                    continue;
                }
                let params = indexed(dims.clone(), axis, Grouping::Blocks(block_size));
                let (_, _, strides, _) = parts(&params);
                for i in 0..dims[0] {
                    for j in 0..dims[1] {
                        for k in 0..dims[2] {
                            let idx = [i, j, k];
                            assert_eq!(
                                slot_of(axis, block_size, &strides, &idx),
                                block_index(&dims, axis, block_size, &idx),
                                "axis {axis}, block {block_size}, index {idx:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The entry count is the specification's `num_blocks` for a block scheme, and
    /// `shape[axis]` for a per-channel one — which is the case the block formula's outer
    /// factor gets wrong, since a per-channel slot ignores every other axis.
    #[test]
    fn the_entry_count_is_the_scheme_s_own_parameter_count() {
        let dims = vec![3u64, 5, 4];
        for axis in 0..3usize {
            let (_, _, _, channels) = parts(&indexed(dims.clone(), axis, Grouping::Channel));
            assert_eq!(channels, dims[axis], "per-channel on axis {axis}");

            let (_, _, _, blocks) = parts(&indexed(dims.clone(), axis, Grouping::Blocks(2)));
            let outer: u64 = dims
                .iter()
                .enumerate()
                .filter(|&(k, _)| k != axis)
                .map(|(_, &d)| d)
                .product();
            assert_eq!(
                blocks,
                dims[axis].div_ceil(2) * outer,
                "per-block on axis {axis}"
            );
        }
    }

    /// Every index maps inside the array the count declares — the bound the parameter
    /// reads rely on, stated over the same arithmetic that produced both.
    #[test]
    fn every_index_falls_inside_the_declared_parameter_array() {
        let dims = vec![2u64, 7, 3];
        for axis in 0..3usize {
            for grouping in [Grouping::Channel, Grouping::Blocks(2)] {
                let block_size = grouping.block_size();
                let params = indexed(dims.clone(), axis, grouping);
                let (_, _, strides, count) = parts(&params);
                for i in 0..dims[0] {
                    for j in 0..dims[1] {
                        for k in 0..dims[2] {
                            assert!(
                                slot_of(axis, block_size, &strides, &[i, j, k]) < count,
                                "axis {axis}, block {block_size}, index {:?}",
                                [i, j, k]
                            );
                        }
                    }
                }
            }
        }
    }

    /// An empty axis zeroes a **block** scheme's parameter count — ADR-007's waiver, which
    /// falls out of `num_blocks` multiplying by every other axis — and a per-channel
    /// scheme's only when the empty axis is its own. A tensor with an empty *other* axis
    /// has no elements and still declares one scale per channel, which is what
    /// `per-channel-affine.md § Referenced Buffers` sizes its buffer from.
    #[test]
    fn an_empty_axis_zeroes_a_block_count_but_not_every_channel_count() {
        // Blocks: zero either way, whichever axis is empty.
        let (_, _, _, count) = parts(&indexed(vec![0, 8], 1, Grouping::Blocks(4)));
        assert_eq!(count, 0);
        let (_, _, _, count) = parts(&indexed(vec![8, 0], 0, Grouping::Blocks(4)));
        assert_eq!(count, 0);

        // Channel: its own axis empty is zero; another axis empty is not.
        let (_, _, _, count) = parts(&indexed(vec![3, 0], 1, Grouping::Channel));
        assert_eq!(count, 0);
        let (_, _, _, count) = parts(&indexed(vec![0, 3], 1, Grouping::Channel));
        assert_eq!(count, 3);
    }

    /// One scale entry is the width its `scale_type_tag` names, and a shared exponent is
    /// one byte.
    #[test]
    fn an_entry_is_the_width_its_scheme_stores() {
        assert_eq!(ScaleEntry::Float(FloatRepr::F32).bytes(), 4);
        assert_eq!(
            ScaleEntry::Float(scale_repr(ElementType::Float16).unwrap()).bytes(),
            2
        );
        assert_eq!(
            ScaleEntry::Float(scale_repr(ElementType::BFloat16).unwrap()).bytes(),
            2
        );
        assert_eq!(ScaleEntry::SharedExponent.bytes(), 1);
        assert_eq!(ZERO_POINT_BYTES, 4);
    }
}
