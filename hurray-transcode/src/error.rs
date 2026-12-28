//! The crate's error type.
//!
//! One `thiserror` enum with a [`Result`] alias, the shape `hurray-core` and `hurray-io`
//! already have. There is **no** `std::io::Error` variant and there will not be one: the
//! crate performs no I/O, and the absence is a boundary marker in the type itself
//! (ADR-044 § 13).

use hurray_core::{DeviceTag, ElementType};

/// What ended a derivation's bounded scale search.
///
/// The two are different failures and were one message: running out of *representable*
/// scales is not the same as running out of *steps*, and the largest finite `float16` is
/// perfectly representable when it is the candidate that failed (finding Q336-14).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exhausted {
    /// The search took its full allowance of steps without establishing the invariant.
    StepLimit(u32),
    /// The scale type has no value above the last candidate, so there was nowhere to step.
    NoLargerScale,
}

impl std::fmt::Display for Exhausted {
    /// Says what ended the search **and what would encode the range instead**, because the
    /// two reasons have different remedies and one sentence cannot serve both: telling a
    /// caller that "a larger scale may satisfy both" is useless advice when the scale type
    /// has no larger value, which is precisely the `NoLargerScale` case.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Exhausted::StepLimit(steps) => write!(
                f,
                "stopped after its {steps}-step allowance; a larger scale may satisfy both, \
                 and supplying one encodes this range"
            ),
            Exhausted::NoLargerScale => write!(
                f,
                "this scale type has no larger value to try, so a wider scale type or a \
                 storage type with more range is what encodes this range"
            ),
        }
    }
}

/// The result type every fallible operation in this crate returns.
pub type Result<T> = std::result::Result<T, Error>;

/// Everything this crate can refuse, and when.
///
/// The variants fall into families, and *when* each is raised is part of the contract
/// (ADR-044 § 13):
///
/// | Family | Raised at | Variants |
/// |---|---|---|
/// | unsupported conversion | plan | [`Error::UnsupportedConversion`], [`Error::UnresolvedShape`], [`Error::NonHostBuffer`], [`Error::AliasingTarget`], [`Error::TargetNotProvablyDistinct`] |
/// | input mismatch | plan / survey / run | [`Error::InputTensorCount`], [`Error::InputBufferCount`], [`Error::InputBufferSize`], [`Error::SourceBufferTooSmall`], [`Error::LayoutReachesBelowBuffer`] |
/// | not representable here | plan | [`Error::BeyondHostLimit`], [`Error::AllocationFailed`] |
/// | unusable destination | run | [`Error::OutputTensorCount`], [`Error::DestinationCount`], [`Error::DestinationTooShort`], [`Error::DestinationMisaligned`] |
/// | conversion refused by survey | survey | [`Error::RepetitionNotHeld`], [`Error::NonFiniteNotRepresentable`], [`Error::IntegerOutOfRange`] |
/// | anything `hurray-core` rejects | any | [`Error::Core`] |
///
/// The enum is `#[non_exhaustive]`: the remaining families of § 13 — invalid data, and
/// the device variant — arrive with the conversions that raise them.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The (source, target) pair is not implementable or is out of scope. Names both
    /// ends, because a refusal that does not say what was refused is a dead end.
    #[error("unsupported conversion from {from} to {to}: {reason}")]
    UnsupportedConversion {
        /// The source representation, as the error should name it.
        from: String,
        /// The target representation, as the error should name it.
        to: String,
        /// Why this pair is refused.
        reason: &'static str,
    },

    /// The shape carries the dynamic-dimension sentinel. A plan is sizes, so it requires
    /// a fully resolved shape (ADR-044 § 14f); resolving the sentinel is a descriptor-only
    /// change and is not this crate's job.
    #[error(
        "dimension {dim} is dynamic: a plan computes sizes, so the shape must be fully \
         resolved before a conversion can be planned"
    )]
    UnresolvedShape {
        /// Index of the first unresolved dimension.
        dim: u32,
    },

    /// A source buffer is not host-resident. Device support is movement-only and is a
    /// separate API (ADR-044 § 11), so a conversion plan refuses device memory rather
    /// than appearing to convert it.
    #[error(
        "input tensor {tensor} buffer {buffer} is on device {device_tag}: conversion \
         requires host-resident buffers (stage to the host first)"
    )]
    NonHostBuffer {
        /// Index of the offending input tensor.
        tensor: usize,
        /// Index of the offending buffer within that tensor.
        buffer: usize,
        /// The buffer's device tag.
        device_tag: DeviceTag,
    },

    /// The number of input tensors handed to a survey or a run disagrees with the plan.
    #[error("input tensor count mismatch: the plan takes {expected}, got {found}")]
    InputTensorCount {
        /// What the plan takes.
        expected: usize,
        /// What was passed.
        found: usize,
    },

    /// An input tensor was handed a different number of buffers than its descriptor
    /// declares.
    #[error(
        "input tensor {tensor}: buffer count mismatch: the descriptor declares \
         {expected}, got {found}"
    )]
    InputBufferCount {
        /// Index of the offending input tensor.
        tensor: usize,
        /// What the descriptor declares.
        expected: usize,
        /// What was passed.
        found: usize,
    },

    /// An input buffer's byte length disagrees with its handle's `byte_size`.
    #[error(
        "input tensor {tensor} buffer {buffer}: {found} bytes passed, but the buffer \
         handle declares {expected}"
    )]
    InputBufferSize {
        /// Index of the offending input tensor.
        tensor: usize,
        /// Index of the offending buffer within that tensor.
        buffer: usize,
        /// What the handle declares.
        expected: u64,
        /// What was passed.
        found: usize,
    },

    /// A source descriptor's buffer is too small for the tensor it describes. Detected at
    /// plan time, from the layout's own addressing span — before any byte is read.
    #[error(
        "input tensor {tensor} buffer {buffer}: the layout addresses {needed} bytes but \
         the buffer handle declares {declared}"
    )]
    SourceBufferTooSmall {
        /// Index of the offending input tensor.
        tensor: usize,
        /// Index of the offending buffer within that tensor.
        buffer: usize,
        /// Bytes the layout addresses, counting from the buffer's start.
        needed: u64,
        /// Bytes the handle declares.
        declared: u64,
    },

    /// A source buffer is **larger** than its layout permits, where the specification
    /// permits no slack at all.
    ///
    /// The companion to [`Error::SourceBufferTooSmall`], and a separate variant rather than
    /// a flag on it, because "too small" is false of this case and an error that misnames
    /// what is wrong sends a caller looking in the wrong direction. One rule produces it:
    /// `data-model.md § Empty Tensors` sizes an empty tensor's data buffer at exactly zero
    /// bytes, permitting no unused storage a layout does not itself require.
    #[error(
        "input tensor {tensor} buffer {buffer}: the layout permits exactly {allowed} bytes \
         but the buffer handle declares {declared}"
    )]
    SourceBufferOversize {
        /// Index of the offending input tensor.
        tensor: usize,
        /// Index of the offending buffer within that tensor.
        buffer: usize,
        /// Bytes the layout permits, and requires.
        allowed: u64,
        /// Bytes the handle declares.
        declared: u64,
    },

    /// The number of output tensors handed to a run disagrees with the plan.
    #[error("output tensor count mismatch: the plan produces {expected}, got {found}")]
    OutputTensorCount {
        /// What the plan produces.
        expected: usize,
        /// What was passed.
        found: usize,
    },

    /// The number of destinations handed over for one output tensor disagrees with the
    /// number of [`crate::BufferPlan::Produce`] entries the plan published. Aliased
    /// buffers take no destination — the caller does not allocate them.
    #[error(
        "output tensor {tensor}: the plan produces {expected} buffer(s), got {found} \
         destination(s) (aliased buffers take no destination)"
    )]
    DestinationCount {
        /// Index of the offending output tensor.
        tensor: usize,
        /// How many destinations the plan expects.
        expected: usize,
        /// How many were passed.
        found: usize,
    },

    /// A destination is shorter than the plan published.
    #[error(
        "output tensor {tensor} buffer {buffer}: destination is {found} bytes, the plan \
         published {expected}"
    )]
    DestinationTooShort {
        /// Index of the offending output tensor.
        tensor: usize,
        /// Index of the offending buffer within that tensor.
        buffer: usize,
        /// What the plan published.
        expected: u64,
        /// What was passed.
        found: usize,
    },

    /// A destination's base address does not meet the alignment the plan published. The
    /// declared alignment is a promise a consumer may rely on for aligned SIMD loads
    /// (`buffer-protocol.md`), so writing into a less-aligned allocation would produce a
    /// tensor whose descriptor lies.
    #[error(
        "output tensor {tensor} buffer {buffer}: destination base address is \
         {actual}-byte aligned, the plan published {expected}"
    )]
    DestinationMisaligned {
        /// Index of the offending output tensor.
        tensor: usize,
        /// Index of the offending buffer within that tensor.
        buffer: usize,
        /// The alignment the plan published.
        expected: u32,
        /// The largest power of two the destination's base address is aligned to.
        actual: usize,
    },

    /// The target's strides **alias**: two distinct logical indices address one stored
    /// element. This transcoder refuses such a target unconditionally.
    ///
    /// A layout whose strides alias is legal in the format and is sometimes the point — a
    /// zero stride is a broadcast, and `docs/spec/layouts/strided.md § Aliasing` requires a
    /// consumer to accept one. What it cannot serve as is the *write* destination for
    /// an arbitrary tensor: strides `[1, 1]` over shape `[2, 2]` send `[0, 1]` and `[1, 0]`
    /// to the same element, so whichever is written second wins and the other value is
    /// gone. In parallel it is worse — the two writes can fall in different work items,
    /// which is a data race.
    ///
    /// Such a destination does hold, faithfully, exactly those tensors whose values already
    /// agree at the aliased indices. But a plan is built from descriptors and never sees
    /// values, so the refusal cannot be conditional on the data: it is unconditional, and
    /// it is *this transcoder's* refusal rather than a judgement the format makes
    /// (ADR-045 § 1).
    ///
    /// The broadcast *collapse* this crate does support is not this error: its axes are
    /// clamped out of the cover before the check, and the survey is what establishes that
    /// the discarded indices carried the same value.
    #[error(
        "target layout aliases: strides {strides:?} over the output cover {dims:?} map two \
         distinct indices to one element, so writing a tensor through it would lose a value"
    )]
    AliasingTarget {
        /// The target's strides.
        strides: Vec<i64>,
        /// The index space they were checked against — the shape with broadcast axes
        /// clamped to one element.
        dims: Vec<u64>,
    },

    /// The target's strides could not be *proved* to address every element distinctly.
    /// They may well do so; this crate's test did not establish it.
    ///
    /// That test is a sufficient condition once three or more axes can move — stride
    /// magnitudes strictly nested — so a few exotic interleavings that are genuinely
    /// injective are refused here as well: strides `[2, 3, 4]` over shape `[2, 2, 2]`
    /// address offsets `0, 4, 3, 7, 2, 6, 5, 9` and collide nowhere, yet come back
    /// unproved. Two movable axes leave no such gap — that case is decided exactly — so
    /// reaching this error takes a target with three. This crate will not write through a
    /// target it cannot prove distinct, because that proof is what the parallel path's
    /// disjointness argument rests on.
    ///
    /// Unlike [`Error::AliasingTarget`], this is a limitation and not a verdict: a stronger
    /// proof would admit these targets with no change to the format or to this API. See
    /// `hurray_core::strides_provably_distinct`.
    #[error(
        "target layout is not provably distinct: strides {strides:?} over the output cover \
         {dims:?} were not proved to address every element distinctly, so this crate \
         declines to write through them"
    )]
    TargetNotProvablyDistinct {
        /// The target's strides.
        strides: Vec<i64>,
        /// The index space they were checked against — the shape with broadcast axes
        /// clamped to one element.
        dims: Vec<u64>,
    },

    /// A layout addresses bytes before the start of its own buffer: the `byte_offset` is
    /// smaller than the distance its negative strides reach below the base.
    ///
    /// `docs/spec/layouts/strided.md § Element Address` requires `byte_offset` to be set
    /// so that every element is addressable within the buffer. The offset is either one a
    /// **source descriptor declares** — in which case that descriptor is invalid rather
    /// than its conversion unsupported — or one a **target requested** for a destination,
    /// in which case the request is refused and a higher offset is the remedy. A base the
    /// plan derives itself never reaches below its buffer.
    #[error(
        "a layout placed at byte_offset {byte_offset} reaches down to byte {below}, below \
         the start of the buffer: every element must be addressable within it"
    )]
    LayoutReachesBelowBuffer {
        /// The `byte_offset` the tensor was placed at, in **bytes** — a source's declared
        /// offset, or the one a [`crate::Target`] requested.
        byte_offset: u64,
        /// The lowest byte the layout addresses, relative to the buffer's start, and so
        /// negative. In **bytes** whatever the element type: a packed layout's addresses
        /// are bit offsets, and this is the floor of their conversion, so a layout
        /// reaching one bit below the buffer reports `-1`.
        below: i128,
    },

    /// The conversion is arithmetically well defined, but one of its quantities cannot be
    /// represented on this host.
    ///
    /// This is the line between a descriptor whose arithmetic overflows — which is
    /// [`Error::Core`] carrying `AddressOverflow` — and one that is perfectly consistent
    /// but asks for more than the machine can address. A tensor whose byte extent exceeds
    /// `isize::MAX` cannot be handed to a run as `&mut [u8]` at any allocation, and a work
    /// item count beyond `usize::MAX` cannot be indexed.
    #[error("{what} is {value}, beyond this host's limit of {limit}")]
    BeyondHostLimit {
        /// Which quantity exceeded the limit.
        what: &'static str,
        /// The value computed for it.
        value: i128,
        /// The largest value this host can represent for that quantity.
        limit: i128,
    },

    /// An [`crate::AlignedDestination`] could not be allocated.
    ///
    /// Returned rather than aborting, because the size and alignment come from a
    /// descriptor, which may have come off a wire: a process that aborts on a number a
    /// peer chose is a denial of service.
    #[error("could not allocate {byte_size} bytes at {alignment}-byte alignment")]
    AllocationFailed {
        /// Bytes requested.
        byte_size: u64,
        /// Alignment requested.
        alignment: u32,
    },

    /// A survey refused the conversion: collapsing a broadcast axis requires that the
    /// data actually repeat along it, and it does not.
    ///
    /// Nothing is wrong with the input — the caller's remedy is a different target, not a
    /// repair (ADR-044 § 13, *conversion refused by survey*).
    #[error(
        "broadcast collapse refused: the data does not repeat along dimension {dim} \
         (first difference at index {index:?})"
    )]
    RepetitionNotHeld {
        /// The collapsed dimension whose repetition does not hold.
        dim: u32,
        /// The first logical index at which the data differs from the element the
        /// collapsed layout would keep.
        index: Vec<u64>,
    },

    /// A survey refused the conversion: the data carries a NaN or an infinity, and the
    /// target element type has no such value.
    ///
    /// Substituting a finite value for it — clamping an infinity to the largest finite
    /// magnitude — would be a loss belonging to the conversion rather than to the target
    /// representation, which is the one kind of loss this crate may not introduce
    /// (`element-types.md § Non-Finite Values`, ADR-044 § 1).
    #[error(
        "cast refused: the data holds {found} at index {index:?}, which the target \
         element type cannot represent"
    )]
    NonFiniteNotRepresentable {
        /// Which value was found, as the message should name it.
        found: &'static str,
        /// The first logical index holding it.
        index: Vec<u64>,
    },

    /// A survey refused the conversion: the data holds a value outside the target integer
    /// type's range.
    ///
    /// Neither wrapping nor saturating is offered instead, and that is the point: an
    /// integer type declares no out-of-range behaviour of its own, so either would be a
    /// loss belonging to the conversion rather than to the target — and an implementation
    /// cannot know which the caller intended (`element-types.md § Overflow`). The remedy
    /// is a wider target, or a quantization scheme, which is where a scale and a zero
    /// point are stated.
    #[error(
        "cast refused: the data holds {value} at index {index:?}, which is outside the \
         target integer type's range"
    )]
    IntegerOutOfRange {
        /// The value found, named rather than merely located: which value overflowed is
        /// what tells a caller which wider target would hold the data.
        value: i128,
        /// The first logical index holding it.
        index: Vec<u64>,
    },

    /// A quantization-parameter buffer's declared size is not the one its scheme
    /// requires: one entry per channel, per block, or — for the scale and zero-point
    /// arrays sharing one buffer entry — room for both end to end
    /// (`quantization.md § Buffer Table Placement Rules`).
    ///
    /// Raised at plan time, from the buffer table alone, so a conversion whose metadata
    /// cannot hold its own parameters is refused before a caller allocates anything.
    #[error(
        "the {role} buffer (index {buffer}) holds {found} bytes, where its quantization \
         scheme requires {expected}"
    )]
    ParameterBufferSize {
        /// Index in the source's buffer table.
        buffer: usize,
        /// Which array: `"scale"` or `"zero point"`.
        role: &'static str,
        /// Bytes the scheme requires — exactly, unless the two arrays share the entry.
        expected: usize,
        /// Bytes the handle declares.
        found: usize,
    },

    /// A quantization-parameter value contradicts its scheme: a scale that is zero, not
    /// finite, or negative where the scheme defines it as a magnitude, a zero point
    /// outside the storage type's range, or a reserved `float8_e8m0` pattern in an MXFP
    /// scale buffer.
    ///
    /// The payload contradicts its descriptor, so this is *invalid data* and not a
    /// refusal: the remedy is a repair, not a different target (ADR-044 § 13). It is
    /// raised before any destination is written, which is what the specification's licence
    /// to defer the per-element parameter check "to the first dequantization attempt"
    /// allows.
    #[error(
        "the {role} at index {slot} of buffer {buffer} is not a value its quantization \
         scheme permits"
    )]
    InvalidQuantizationParameter {
        /// Index in the source's buffer table.
        buffer: usize,
        /// Which array: `"scale"` or `"zero point"`.
        role: &'static str,
        /// The entry's position in that array — a channel index, or a block index.
        slot: u64,
    },

    /// Supplied quantization parameters are not in the form the target scheme carries:
    /// a single scale and zero point for a scheme whose parameters live in arrays, arrays
    /// for per-tensor affine, or affine scales where MXFP wants shared exponents.
    ///
    /// A plan-time refusal about the *request*, not about the data: the shape a scheme's
    /// parameters take is a property of the scheme alone.
    #[error("this target's quantization scheme carries {expected}")]
    QuantizationParameterShape {
        /// What the scheme carries, so a caller can see what to send instead.
        expected: &'static str,
    },

    /// A supplied quantization-parameter array's length is not the slot count the shape
    /// determines.
    ///
    /// The count is `shape[axis]` for a per-channel scheme and `num_blocks` for a block
    /// one (`quantization/per-block-affine.md § Block Layout`), so an array of a different
    /// length would leave some element with no parameter or carry one no element selects.
    #[error("the {role} array holds {found} entries where this scheme needs {expected}")]
    QuantizationParameterCount {
        /// Which array: `"scale"` or `"zero point"`.
        role: &'static str,
        /// Entries the scheme's parameter count requires.
        expected: u64,
        /// Entries the caller supplied.
        found: usize,
    },

    /// A value is finite in the source's own element type and not in the `float32` the
    /// quantize arithmetic runs in.
    ///
    /// ADR-044 § 15 narrows a wider source to `float32` before the division, because a
    /// quantized tensor's logical value *is* a `float32`. A `float64` source may hold a
    /// magnitude that narrowing turns into an infinity, and no scheme's storage represents
    /// one — so the conversion is refused where the data holds it, exactly as a NaN is
    /// (finding Q336-07).
    #[error(
        "the value {value} at index {index:?} is finite in the source's element type but \
         not in the float32 this scheme quantizes in"
    )]
    QuantizationValueBeyondCarrier {
        /// The source value, in its own precision.
        value: f64,
        /// Where it is, in logical index order.
        index: Vec<u64>,
    },

    /// A supplied quantization parameter is not a value its scheme permits.
    ///
    /// Checked at plan time, against the **stored** representation of the parameter: a
    /// `float16` per-block scale is validated as the `float16` the buffer will hold, not as
    /// the `float32` the caller passed, because the first is what a reader sees
    /// (findings Q336-03, Q336-04).
    #[error("the supplied {role} at slot {slot} is not a value this scheme permits: {reason}")]
    SuppliedParameterInvalid {
        /// Which array: `"scale"` or `"zero point"`.
        role: &'static str,
        /// The entry's position in that array.
        slot: u64,
        /// What the scheme requires of it.
        reason: &'static str,
    },

    /// A derived plan failed the guarantee ADR-044 § 9 makes of it: that no element clips
    /// and no element's reconstruction is an infinity.
    ///
    /// Raised by the check that runs **after** derivation, over the run's own arithmetic and
    /// the specification's own dequantization formula — so it covers every scheme rather
    /// than the ones whose derivation remembered to look. A refusal here is this crate
    /// declining to publish a tensor it cannot stand behind, not a statement that the data
    /// is unquantizable: supplying parameters encodes the same range, with the clipping made
    /// observable instead.
    #[error(
        "the parameters derived for slot {slot} do not satisfy this crate's derived-plan \
         guarantee: {reason}"
    )]
    QuantizationDerivationUnverified {
        /// The parameter slot whose range failed — a channel or a block index, and `0` for
        /// a per-tensor scheme.
        slot: u64,
        /// Which half of the guarantee failed.
        reason: &'static str,
    },

    /// The scale this data's range requires is one the scheme cannot store.
    ///
    /// A refusal rather than a clamp, because a clamped scale is a scale that clips — the
    /// one thing a derived parameter promises not to do. A `float16` or `bfloat16` per-block
    /// scale reaches this long before `float32` does.
    ///
    /// This names a real representational limit. Where the derivation instead ran out of
    /// *search*, [`Error::QuantizationScaleSearchExhausted`] says so: the two were one
    /// variant, whose message claimed no conforming scale existed in cases where one did
    /// (finding Q336-14).
    #[error(
        "no scale this scheme can store is at or above {exact}, which this data's range \
         requires"
    )]
    QuantizationScaleUnrepresentable {
        /// The exact ratio a conforming scale would have to reach.
        exact: f64,
    },

    /// The derivation's bounded search did not find a scale satisfying its contract, which
    /// is **not** a proof that none exists.
    ///
    /// The search advances one representable step at a time from the smallest scale that
    /// covers the range. That was sound while the only requirement was that the quantum fit:
    /// a larger scale shrinks the quotient monotonically, so one or two steps settled it.
    /// Requiring the *reconstruction* to be finite broke the monotonicity — a larger scale
    /// multiplies the same quantum by more — so a range can be refused while a scale a few
    /// percent larger would satisfy both halves (finding Q336-14).
    ///
    /// Kept as a conservative refusal rather than widened into an unbounded search: refusing
    /// is safe, publishing an infinite logical value is not, and a derivation that hunts for
    /// a scale by reconstruction error is a calibration policy this crate does not own
    /// (ADR-044 § 3). A caller who wants that range encoded supplies the parameters.
    #[error(
        "this crate's bounded derivation search found no scale for slot {slot:?} that both \
         covers the range and reconstructs finitely: it began at {first}, ended at {last}, \
         and {exhausted}"
    )]
    QuantizationScaleSearchExhausted {
        /// The parameter slot, where the derivation knows it.
        slot: Option<u64>,
        /// The first candidate tried: the smallest stored scale covering the range.
        first: f64,
        /// The last candidate tried. **May equal `first`**: where the first candidate is
        /// already the largest value its scale type has, the search ends with
        /// [`Exhausted::NoLargerScale`] without having moved — the largest finite `float16`
        /// is exactly that case.
        last: f64,
        /// What ended the search.
        exhausted: Exhausted,
    },

    /// Deriving a scale from the data cannot place the surveyed range inside the storage
    /// type's own range, whatever the scale.
    ///
    /// The one case is a symmetric scheme over unsigned storage *under this crate's
    /// positive-scale derivation policy*: with the zero point fixed at zero and the scale
    /// positive, every quantum denotes a non-negative value. That is a property of the
    /// policy and not of the format, which permits a negative scale — and a negative one
    /// encodes a wholly non-positive range, though not a range spanning both signs, one
    /// fixed zero point and unsigned quanta reaching only one side of zero. An asymmetric
    /// scheme places the range with its zero point and has no such limit.
    #[error(
        "this crate derives positive scales, so a symmetric scheme over unsigned storage \
         has no encoding for the negative value {value} (slot {slot:?}): with the zero point \
         fixed at zero, a positive scale makes every quantum denote a non-negative value. \
         An asymmetric scheme or signed storage encodes this range. A supplied *negative* \
         scale — which the format permits, `scale` needing only to be finite and non-zero — \
         encodes a range that is wholly non-positive, but not one spanning both signs: with \
         one fixed zero point and unsigned quanta, a single scale reaches only one side of \
         zero"
    )]
    QuantizationRangeUnrepresentable {
        /// A value the scheme's derivation cannot place.
        value: f64,
        /// The parameter slot whose range it belongs to — a channel or a block index —
        /// or `None` for a per-tensor scheme, which has one.
        slot: Option<u64>,
    },

    /// A sparse source stores an entry at a coordinate outside its own shape.
    ///
    /// About the **input's conformance** rather than about whether the target fits, so the
    /// remedy is a repair and not a different target — as it is for
    /// [`Error::InvalidQuantizationParameter`], the other refusal over data no descriptor
    /// check could have caught. The coordinate is also what every address of a
    /// materialisation is formed from, which is why it is refused rather than clamped:
    /// clamping would write a value at an index the source never claimed.
    #[error(
        "input tensor 0: stored entry {entry} has coordinate {coordinate} on dimension \
         {dim}, whose extent is {extent}"
    )]
    SparseCoordinateOutOfBounds {
        /// Where the offending coordinate was read: the stored entry's position in the
        /// `values` buffer for COO, CSR, CSC and a CSF leaf — and, for a CSF *interior*
        /// level, the node's position in that level's `crd` array, which is the closest
        /// thing to an entry a node above the leaves has.
        entry: u64,
        /// The logical dimension whose extent the coordinate exceeds.
        dim: u32,
        /// The coordinate found.
        coordinate: u64,
        /// The extent it exceeds.
        extent: u64,
    },

    /// A sparse source stores two entries at one coordinate, which every sparse layout
    /// forbids (`coo.md` § Validity Constraints, `csr.md` § Storage Invariants).
    ///
    /// Detected for every sparse layout and every ordering: a list whose own order reveals
    /// a repeat is checked by the comparison that order already needs, and an unsorted COO
    /// list pays for a pass of its own (ADR-044 § 13 puts a duplicated coordinate in the
    /// *invalid data* family, which a run raises rather than producing garbage).
    #[error(
        "input tensor 0: stored entry {entry} shares its coordinate with an earlier entry, \
         and no sparse layout permits two entries at one coordinate"
    )]
    DuplicateSparseCoordinate {
        /// The later of the two entries sharing a coordinate, in storage order.
        entry: u64,
    },

    /// A sparse source's entries are not in the order its layout requires — a COO list
    /// declaring `is_sorted`, or the coordinates within one compressed slice or one CSF
    /// parent, each of which MUST increase strictly.
    #[error(
        "input tensor 0: stored entry {entry} is below the entry before it, and this \
             layout requires increasing order"
    )]
    SparseEntriesOutOfOrder {
        /// The out-of-order entry.
        entry: u64,
    },

    /// A sparse source's index structure breaks a rule of its own layout that is not
    /// about a single entry: a pointer array that does not start at zero, falls, or ends
    /// somewhere other than the stored-entry count, or a tree that reaches a different
    /// number of leaves than the descriptor declares.
    ///
    /// One variant with a built message rather than one per rule: each is a sentence about
    /// a different array at a different position, and a caller's remedy — repair the
    /// input — is the same for all of them.
    #[error("input tensor 0 does not conform to its sparse layout: {reason}")]
    SparseStructureInvalid {
        /// Which rule was broken, and where.
        reason: String,
    },

    /// Everything `hurray-core` rejects: an invalid descriptor, an invalid layout for a
    /// shape, address arithmetic that overflows.
    #[error(transparent)]
    Core(#[from] hurray_core::Error),
}

impl Error {
    /// Builds an [`Error::UnsupportedConversion`] for an element type this pass cannot
    /// move.
    pub(crate) fn unsupported_element_type(ty: ElementType, reason: &'static str) -> Self {
        Self::UnsupportedConversion {
            from: format!("element type {ty}"),
            to: format!("element type {ty}"),
            reason,
        }
    }
}
