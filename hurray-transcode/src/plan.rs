//! Plan, survey, run: the three shapes every data-touching operation takes.
//!
//! A plan is built from descriptors alone, publishes its output descriptor and its output
//! buffer handles *before any byte moves*, and is the only way to reach a run. Where the
//! admissibility of a conversion depends on the data, planning returns
//! [`Planned::NeedsSurvey`] instead, and the survey is what produces the [`ReadyPlan`] —
//! so "ran a plan whose precondition was never established" is unrepresentable rather
//! than an error variant (ADR-044 § 4).

use std::ops::Range;

use hurray_core::descriptor::TensorDescriptor;
use hurray_core::{BufferHandle, DeviceTag, ElementType, LayoutDescriptor, SyncMode};

use hurray_core::layout::addressing::HilbertCoder;

use crate::cast::{Cast, Gate};
use crate::dequant::Dequant;
use crate::dest::DestinationBytes;
use crate::quant::{Encoding, Parameters, QuantizationScheme};
use crate::remap::{
    destination_geometry, require_distinct, source_geometry, Addressing, Remap, Work,
};
use crate::sparse::{self, Scatter};
use crate::width::ElementWidth;
use crate::{Error, Result};

/// The buffers of one input tensor, in its descriptor's buffer-table order.
pub type TensorBuffers<'a> = &'a [&'a [u8]];

/// The destinations for one output tensor: one per [`BufferPlan::Produce`] the plan
/// published, in buffer-table order. Aliased buffers take no destination.
pub type TensorDestinations<'d, 'b> = &'d mut [&'b mut [u8]];

/// What the caller asks for: the representation the output should have.
///
/// A target is **not** a [`TensorDescriptor`], and the reason is structural rather than
/// stylistic: a descriptor carries its buffer table, and the buffer sizes are what the
/// plan exists to compute. Asking a caller to supply them in order to request a
/// conversion would invert the dependency. A target carries only what may differ between
/// two descriptions of the same logical value — which is also what makes corollary 1
/// unrepresentable: there is no field here for a shape, a rank or a version, so a reshape
/// cannot be requested through this type at all (ADR-044 § 1, § 14f).
///
/// Every field is optional, so that a caller re-placing a buffer never restates a layout
/// it is not touching — which would also be a layout it could restate wrongly, turning a
/// re-placement into a silent layout conversion. What an absent field means is **not
/// uniform**, and the difference is deliberate:
///
/// | Absent field | What the plan uses |
/// |---|---|
/// | `layout` | the source's layout |
/// | `element_type` | the source's element type |
/// | `alignment` | the source buffer's declared alignment |
/// | `byte_offset` | **the plan's own choice**: the source's offset when the output aliases its buffer, and otherwise the lowest offset the layout permits |
///
/// A layout and an alignment are *declarations* a conversion can carry across unchanged.
/// A `byte_offset` is a position in a buffer that may not exist yet, so there is nothing
/// to carry: a produced buffer is sized by the plan, and placing the tensor anywhere but
/// as low as the layout allows would make the caller allocate slack it never asked for.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Target {
    layout: Option<LayoutDescriptor>,
    element_type: Option<ElementType>,
    alignment: Option<u32>,
    byte_offset: Option<u64>,
    quantization: Option<Request>,
}

/// A quantization target, and where its parameters come from.
///
/// Provenance is a *variant* rather than a field, because ADR-044 § 9 makes it decide what
/// clipping means: a derived scale cannot clip, and a supplied one saturates and is
/// counted. A flag would have left the two indistinguishable at the point the difference
/// matters.
#[derive(Debug, Clone, PartialEq)]
enum Request {
    /// The crate derives the parameters from a survey of the data (ADR-044 § 8).
    Derived(QuantizationScheme),
    /// The caller supplied them.
    Supplied(QuantizationScheme, Parameters),
}

impl Request {
    const fn scheme(&self) -> QuantizationScheme {
        match self {
            Request::Derived(scheme) | Request::Supplied(scheme, _) => *scheme,
        }
    }
}

impl Target {
    /// A target that changes the memory layout and nothing else.
    ///
    /// # Which layouts are accepted as a destination
    ///
    /// **Tiled, Morton and Hilbert** are accepted outright: their addressing is injective
    /// by construction, so there is nothing to prove. The three variants whose buffer size
    /// the specification does not determine are the exception — a strided tile grid,
    /// strided intra-tile strides, and a recursive tiling whose tile shape does not divide
    /// its parent's — along with a Morton layout whose `morton_bits` are unequal, where
    /// `morton.md` states two sizes that disagree. Each is refused with
    /// [`Error::UnsupportedConversion`].
    ///
    /// For a **strided** target the set is the one ADR-045 § 1 decides: every layout whose
    /// stride magnitudes are strictly nested — row-major, column-major, any axis
    /// permutation of either, and any padded or reversed variant of those — and, where at
    /// most **two axes can move** at the shape being planned, every injective stride
    /// vector, interleaved or not: that case is decided exactly rather than approximated.
    /// That is the set a conversion can write into while provably addressing each element
    /// once, and a target outside it is refused at plan time with
    /// [`Error::AliasingTarget`] or [`Error::TargetNotProvablyDistinct`]. A zero stride in
    /// the *target* is the one deliberate exclusion — that is a broadcast collapse, which
    /// is reached through the survey rather than by writing the repeats.
    ///
    /// The check cannot move here, to construction, and the reason is not convenience:
    /// distinctness is a property of the strides **and** the shape — `[2, 3]` addresses
    /// every element distinctly at shape `[3, 2]`, and aliases at shape `[4, 3]`, where
    /// `[3, 0]` and `[0, 2]` both land on element 6 — and a `Target` carries no shape.
    /// So the earliest point at which the question is even well-posed is `plan()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::LayoutDescriptor;
    /// use hurray_transcode::Target;
    ///
    /// let target = Target::layout(LayoutDescriptor::ColMajor);
    /// assert_eq!(target.requested_layout(), Some(&LayoutDescriptor::ColMajor));
    /// ```
    pub fn layout(layout: LayoutDescriptor) -> Self {
        Self {
            layout: Some(layout),
            ..Self::empty()
        }
    }

    /// A target that re-places the tensor's buffer at `alignment` and changes nothing else.
    ///
    /// # Alignment is a lower bound
    ///
    /// A plan reads declarations, never addresses, so the question it can answer is
    /// whether the source buffer's *declared* alignment already meets the request. When it
    /// does, the output aliases the source buffer and nothing is copied (ADR-044 § 5), and
    /// the output declares the alignment that buffer actually has — which may be stronger
    /// than the one asked for. When it does not, the conversion is a copy into a buffer the
    /// caller allocates at exactly the requested alignment, even if the source's memory
    /// happens to be aligned more strongly than its handle admits: the remedy for a buffer
    /// whose declaration understates it is to declare it accurately.
    ///
    /// # It aligns the buffer, not the tensor
    ///
    /// `buffer-protocol.md § Minimum Alignment` is about a buffer's **base address**, and
    /// element `[0, …, 0]` sits `byte_offset` bytes above that base. So
    /// `Target::alignment(4096).with_byte_offset(64)` produces a page-aligned *buffer*
    /// whose first element is 64 bytes into it, and a consumer handing an element pointer
    /// to a GPU or an RDMA API is page-aligned only if the offset is a multiple of the
    /// alignment — which `Target::byte_offset(0)`, or any such multiple, is. Nothing in
    /// the format lets a descriptor state an alignment for the data rather than for the
    /// buffer, so this is the only place it can be said.
    ///
    /// # Errors
    ///
    /// Planning refuses an `alignment` that is not a power of two
    /// ([`hurray_core::Error::AlignmentNotPowerOfTwo`]) or is below
    /// [`hurray_core::MIN_BUFFER_ALIGNMENT`]
    /// ([`hurray_core::Error::AlignmentBelowMinimum`]) — the floor
    /// `buffer-protocol.md § Minimum Alignment` puts under every non-empty buffer, and so
    /// under every alignment a conforming producer already provides.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::PAGE_ALIGNMENT;
    /// use hurray_transcode::Target;
    ///
    /// // What a producer handing a buffer to a GPU or an RDMA transport asks for.
    /// let target = Target::alignment(PAGE_ALIGNMENT);
    /// assert_eq!(target.requested_alignment(), Some(4096));
    /// assert_eq!(target.requested_layout(), None); // the source's layout is kept
    /// ```
    pub fn alignment(alignment: u32) -> Self {
        Self {
            alignment: Some(alignment),
            ..Self::empty()
        }
    }

    /// A target that places the tensor at `byte_offset` in its buffer and changes nothing
    /// else.
    ///
    /// This is how several tensors are packed into one buffer at chosen offsets, and how
    /// one sitting at an offset is rebased to 0 (ADR-044 § 14e). Each conversion writes
    /// into a destination the caller allocates, so a tensor cannot be shifted *within* one
    /// buffer: the input is a `&[u8]` and the destination a `&mut [u8]`, and they may not
    /// be the same memory.
    ///
    /// # Three things a shared buffer is the caller's to get right
    ///
    /// A plan knows one conversion, so filling one allocation from several of them leaves
    /// three obligations outside what any single plan can check:
    ///
    /// - **Disjointness.** Two plans do not know about each other, and neither refuses an
    ///   offset that puts its tensor on top of another's. Each `byte_size` the plans
    ///   publish is the extent of *that* tensor from the start of the buffer, so the
    ///   caller's own arithmetic is what keeps the regions apart.
    /// - **Materialisation.** A request the source already satisfies is answered by an
    ///   alias, which writes **nothing** — so `Target::byte_offset(0)` on a tensor already
    ///   at 0 does not copy it into the shared allocation. Check
    ///   [`ReadyPlan::buffer_plans`] rather than assuming the bytes will arrive. This crate
    ///   has no way to demand a copy of a conversion that needs none.
    /// - **The published handles.** Each output descriptor's buffer handle is sized for its
    ///   own tensor's extent from the start of the buffer, so the handles differ and none is
    ///   *guaranteed* to describe the allocation they share — only the topmost tensor's
    ///   does, and only where the allocation is exactly that extent. A caller publishing the
    ///   shared buffer as one buffer rebuilds each descriptor with a handle of the
    ///   allocation's real size; one publishing each tensor separately uses the handles as
    ///   they stand, each being a truthful description of the bytes its own tensor occupies.
    ///
    /// Without a requested offset the plan places the tensor itself: at the source's own
    /// offset when the output aliases its buffer, and otherwise at the lowest offset the
    /// layout permits — which is 0 unless a stride is negative, since a reversed axis puts
    /// element `[0, …, 0]` above the tensor's lowest address rather than at it.
    ///
    /// # Errors
    ///
    /// Planning refuses an offset too low for the layout to fit above it with
    /// [`Error::LayoutReachesBelowBuffer`]. An offset *above* the minimum is accepted: the
    /// bytes below the tensor belong to no element, and the run leaves them exactly as the
    /// caller allocated them.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_transcode::Target;
    ///
    /// let target = Target::byte_offset(0); // rebase to the start of the buffer
    /// assert_eq!(target.requested_byte_offset(), Some(0));
    /// ```
    pub fn byte_offset(byte_offset: u64) -> Self {
        Self {
            byte_offset: Some(byte_offset),
            ..Self::empty()
        }
    }

    /// A target that converts the element type and changes nothing else.
    ///
    /// # What a cast converts, and what it refuses
    ///
    /// **Float to float**, in every direction, across `float64`, `float32`, `bfloat16`,
    /// `float16`, the two `float8` data types and the three sub-byte floats — and
    /// `complex64` to `complex128` and back, which is the component type's conversion
    /// applied to the real and imaginary parts. The arithmetic is
    /// `element-types.md § Conversion Arithmetic`'s: round to nearest with ties to even,
    /// overflow decided **after** rounding, subnormals never flushed, signed zero
    /// preserved, and a NaN reduced to the target's canonical quiet NaN — payload and sign
    /// both dropped.
    ///
    /// A target that lacks a value the source can hold makes the conversion
    /// **survey-gated** rather than lossy: `float8_e4m3` has a NaN and no infinity, and
    /// `float4_e2m1` and the two `float6` formats have neither, so a conversion into them
    /// is planned as [`Planned::NeedsSurvey`] and the survey refuses data carrying a value
    /// the target cannot represent. Clamping one to a finite magnitude would be a loss
    /// belonging to the conversion rather than to the target (ADR-044 § 1).
    ///
    /// The **integer** types convert too — `int8` through `int64`, `uint8` through
    /// `uint64`, the packed `int4`, `uint4`, `int2` and `uint2`, `bool` into any of them,
    /// and any of them into a float — and an integer target is gated by its **range**
    /// rather than by a non-finite value. An integer type declares no out-of-range
    /// behaviour, so neither wrapping nor saturating is the target's own and
    /// `element-types.md § Overflow` requires the conversion to be refused instead: it is
    /// unconditional where the target's range contains the source type's entire range,
    /// and otherwise [`Planned::NeedsSurvey`] with
    /// [`SurveyQuestion::IntegerRange`] — which bit width does not decide, `uint8` →
    /// `int8` being narrower by range at equal width. An integer into a float is never
    /// gated, an integer source carrying neither a NaN nor an infinity.
    ///
    /// # On a quantized source, this asks for a dequantization
    ///
    /// A quantized tensor's `type_tag` is its **storage** type and its logical value is
    /// what the scheme's dequantization formula computes, so a float target on one is a
    /// dequantization rather than a cast of the stored integer — reading an `int8` quantum
    /// as `-3` instead of as `scale * (-3 - zero_point)` would drop the scale and change
    /// the value. All five schemes convert: per-tensor, per-channel and per-block affine,
    /// NF4 and MXFP. `float32` is what every formula produces, `float64` widens that
    /// result, and a narrower float rounds it — exact into the first two, and lossy into
    /// the rest.
    ///
    /// A dequantization is survey-gated twice over. Every scheme that keeps its
    /// parameters in buffers — all but per-tensor affine — asks
    /// [`SurveyQuestion::QuantizationParameters`], because whether a scale is a scale is a
    /// question about data. And the cast's own question is asked of the values the formula
    /// produces: an affine scheme's multiply can overflow to an infinity, MXFP's storage
    /// can hold a NaN, and NF4's grid can produce neither, so only the first two raise it
    /// and only into a target that lacks the value in question. A quantized source with **no** target element type is refused: moving one
    /// as it stands, and the exact scheme promotions, belong to the quantized-to-quantized
    /// pass (ADR-044 § 14c).
    ///
    /// Refused with [`Error::UnsupportedConversion`], each for its own reason the error
    /// states: float-to-integer, which is quantization with a scale of 1 rather than a
    /// cast; an integer into `bool`, which this crate declines as policy — the values 0
    /// and 1 *are* false and true, so the conversion is value-preserving where they fit,
    /// but `bool`'s two-value domain means surveying for that charges a pass over the
    /// data to learn what the caller already knows; `bool` into a float, which the
    /// specification now governs and this crate does not offer yet (issue #337), and a
    /// float into `bool`, which no row of § Conversion Arithmetic governs;
    /// `float8_e8m0`, a power-of-two scale type that represents neither zero nor a
    /// negative value; `float128`, which has no portable arithmetic here; a complex type
    /// paired with a real one; and any cast of an extension-typed tensor, whose descriptor
    /// sizes a buffer without interpreting a value.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::ElementType;
    /// use hurray_transcode::Target;
    ///
    /// let target = Target::element_type(ElementType::Float16);
    /// assert_eq!(target.requested_element_type(), Some(ElementType::Float16));
    /// ```
    pub fn element_type(element_type: ElementType) -> Self {
        Self {
            element_type: Some(element_type),
            ..Self::empty()
        }
    }

    /// A target that asks for nothing, which every constructor builds on.
    const fn empty() -> Self {
        Self {
            layout: None,
            element_type: None,
            alignment: None,
            byte_offset: None,
            quantization: None,
        }
    }

    /// A target that quantizes, with the parameters **derived** from the data.
    ///
    /// Always reaches a survey: the parameters are a function of the values, and a plan
    /// reads descriptors only. That survey does more than approve the plan — it *produces*
    /// it, deriving the scales and zero points the output will carry, which is why
    /// [`SurveyPlan::outputs`] is `None` until it has run.
    ///
    /// Derived parameters cannot clip, and "cannot" is verified in the arithmetic that
    /// will run rather than argued about in the reals: the scale is rounded away from
    /// zero, both endpoints of the surveyed range are quantized through the run's own
    /// `float32` division, and the scale is widened by an ulp until neither leaves the
    /// storage range (ADR-044 § 9).
    ///
    /// The storage type comes from [`Target::element_type`], and quantizing without one is
    /// refused — the source's own float type is a storage type no scheme permits.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::ElementType;
    /// use hurray_transcode::{QuantizationScheme, Target};
    ///
    /// // A symmetric per-channel int8 tensor, scales derived from the data.
    /// let target = Target::quantization(QuantizationScheme::PerChannelAffine {
    ///     axis: 0,
    ///     symmetric: true,
    /// })
    /// .with_element_type(ElementType::Int8);
    /// assert_eq!(target.requested_element_type(), Some(ElementType::Int8));
    /// ```
    pub fn quantization(scheme: QuantizationScheme) -> Self {
        Self {
            quantization: Some(Request::Derived(scheme)),
            ..Self::empty()
        }
    }

    /// A target that quantizes against parameters the **caller** supplies.
    ///
    /// The path for a calibration the caller already holds — a percentile range computed
    /// elsewhere, or the parameters of a tensor this one must match. A value outside the
    /// range those parameters describe **saturates**, and the run reports how many did
    /// ([`RunReport::saturated_elements`]): a caller that chose the range chose its
    /// clipping, and what ADR-044 § 9 refuses is clipping nobody can observe.
    ///
    /// The parameters must be in the form the scheme carries and must hold exactly one
    /// entry per slot; both are checked at plan time, before any byte moves.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::ElementType;
    /// use hurray_transcode::{Parameters, QuantizationScheme, Target};
    ///
    /// let target = Target::quantization_with_parameters(
    ///     QuantizationScheme::PerTensorAffine { symmetric: false },
    ///     Parameters::Tensor { scale: 0.05, zero_point: 128 },
    /// )
    /// .with_element_type(ElementType::Uint8);
    /// assert_eq!(target.requested_element_type(), Some(ElementType::Uint8));
    /// ```
    pub fn quantization_with_parameters(
        scheme: QuantizationScheme,
        parameters: Parameters,
    ) -> Self {
        Self {
            quantization: Some(Request::Supplied(scheme, parameters)),
            ..Self::empty()
        }
    }

    /// The same target, also changing the layout. See [`Target::layout`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::{LayoutDescriptor, PAGE_ALIGNMENT};
    /// use hurray_transcode::Target;
    ///
    /// let target = Target::alignment(PAGE_ALIGNMENT).with_layout(LayoutDescriptor::ColMajor);
    /// assert_eq!(target.requested_layout(), Some(&LayoutDescriptor::ColMajor));
    /// ```
    pub fn with_layout(mut self, layout: LayoutDescriptor) -> Self {
        self.layout = Some(layout);
        self
    }

    /// The same target, also re-placing the buffer at `alignment`. See
    /// [`Target::alignment`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::{LayoutDescriptor, PAGE_ALIGNMENT};
    /// use hurray_transcode::Target;
    ///
    /// let target = Target::layout(LayoutDescriptor::ColMajor).with_alignment(PAGE_ALIGNMENT);
    /// assert_eq!(target.requested_alignment(), Some(PAGE_ALIGNMENT));
    /// ```
    pub fn with_alignment(mut self, alignment: u32) -> Self {
        self.alignment = Some(alignment);
        self
    }

    /// The same target, also placing the tensor at `byte_offset`. See
    /// [`Target::byte_offset`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::LayoutDescriptor;
    /// use hurray_transcode::Target;
    ///
    /// let target = Target::layout(LayoutDescriptor::RowMajor).with_byte_offset(128);
    /// assert_eq!(target.requested_byte_offset(), Some(128));
    /// ```
    pub fn with_byte_offset(mut self, byte_offset: u64) -> Self {
        self.byte_offset = Some(byte_offset);
        self
    }

    /// The same target, also converting the element type. See
    /// [`Target::element_type`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::{ElementType, LayoutDescriptor};
    /// use hurray_transcode::Target;
    ///
    /// let target =
    ///     Target::layout(LayoutDescriptor::ColMajor).with_element_type(ElementType::Float16);
    /// assert_eq!(target.requested_element_type(), Some(ElementType::Float16));
    /// ```
    pub fn with_element_type(mut self, element_type: ElementType) -> Self {
        self.element_type = Some(element_type);
        self
    }

    /// The same target quantizing with derived parameters. See [`Target::quantization`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::ElementType;
    /// use hurray_transcode::{QuantizationScheme, Target};
    ///
    /// // One pass converts the element type and quantizes.
    /// let target = Target::element_type(ElementType::Int8)
    ///     .with_quantization(QuantizationScheme::PerTensorAffine { symmetric: true });
    /// assert!(target.requested_quantization().is_some());
    /// ```
    pub fn with_quantization(mut self, scheme: QuantizationScheme) -> Self {
        self.quantization = Some(Request::Derived(scheme));
        self
    }

    /// The same target quantizing against supplied parameters. See
    /// [`Target::quantization_with_parameters`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::{ElementType, LayoutDescriptor};
    /// use hurray_transcode::{Parameters, QuantizationScheme, Target};
    ///
    /// let target = Target::layout(LayoutDescriptor::ColMajor)
    ///     .with_element_type(ElementType::Int8)
    ///     .with_quantization_parameters(
    ///         QuantizationScheme::PerTensorAffine { symmetric: true },
    ///         Parameters::Tensor { scale: 0.1, zero_point: 0 },
    ///     );
    /// assert!(target.requested_quantization().is_some());
    /// ```
    pub fn with_quantization_parameters(
        mut self,
        scheme: QuantizationScheme,
        parameters: Parameters,
    ) -> Self {
        self.quantization = Some(Request::Supplied(scheme, parameters));
        self
    }

    /// The quantization scheme this target asks for, or `None` where it asks for none.
    ///
    /// Says nothing about where the parameters come from, which is not a property of the
    /// representation: two tensors with the same descriptor are the same tensor whether
    /// their scales were derived or supplied.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_transcode::{QuantizationScheme, Target};
    ///
    /// let scheme = QuantizationScheme::Nf4 { axis: 1, block_size: 64 };
    /// let target = Target::quantization(scheme);
    /// assert_eq!(target.requested_quantization(), Some(scheme));
    /// ```
    pub fn requested_quantization(&self) -> Option<QuantizationScheme> {
        self.quantization.as_ref().map(Request::scheme)
    }

    /// The requested layout, or `None` to keep the source's.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::{LayoutDescriptor, layout::StridedLayout};
    /// use hurray_transcode::Target;
    ///
    /// let target = Target::layout(LayoutDescriptor::Strided(StridedLayout::new(vec![1, 3])));
    /// assert_eq!(target.requested_layout().map(LayoutDescriptor::tag), Some(0x03));
    /// assert_eq!(Target::byte_offset(0).requested_layout(), None);
    /// ```
    pub fn requested_layout(&self) -> Option<&LayoutDescriptor> {
        self.layout.as_ref()
    }

    /// The requested element type, or `None` to keep the source's.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::LayoutDescriptor;
    /// use hurray_transcode::Target;
    ///
    /// assert_eq!(Target::layout(LayoutDescriptor::ColMajor).requested_element_type(), None);
    /// ```
    pub fn requested_element_type(&self) -> Option<ElementType> {
        self.element_type
    }

    /// The requested buffer alignment, or `None` to keep the source's.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::LayoutDescriptor;
    /// use hurray_transcode::Target;
    ///
    /// assert_eq!(Target::layout(LayoutDescriptor::ColMajor).requested_alignment(), None);
    /// ```
    pub fn requested_alignment(&self) -> Option<u32> {
        self.alignment
    }

    /// The requested `byte_offset`, or `None` to let the plan place the tensor.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_core::LayoutDescriptor;
    /// use hurray_transcode::Target;
    ///
    /// assert_eq!(Target::layout(LayoutDescriptor::ColMajor).requested_byte_offset(), None);
    /// ```
    pub fn requested_byte_offset(&self) -> Option<u64> {
        self.byte_offset
    }
}

/// How one output buffer comes about.
///
/// Publishing this per buffer is what makes the cost of a conversion visible before it
/// runs: an [`BufferPlan::Alias`] shares memory with an input, so the output tensor
/// cannot outlive that input's buffers, and a caller that needs an independent copy must
/// ask for one (ADR-044 § 5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferPlan {
    /// The caller allocates this buffer and the run fills it.
    Produce {
        /// Bytes the buffer must hold.
        byte_size: u64,
        /// Alignment the buffer's base address must meet.
        alignment: u32,
    },
    /// Byte-identical to a buffer of an input tensor; nothing is written.
    ///
    /// Names a tensor and a buffer within it rather than a flat index, because inputs
    /// nest per tensor: a flat index would make the plan's meaning depend on how the
    /// caller flattened its inputs, and would be ambiguous for a many-to-one conversion.
    Alias {
        /// Index of the input tensor.
        input: usize,
        /// Index of the buffer within that input tensor.
        buffer: usize,
    },
}

/// A buffer the caller must allocate, as `run` expects it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Destination {
    /// Index of this buffer in the output tensor's buffer table.
    pub buffer: usize,
    /// Bytes the destination must hold.
    pub byte_size: u64,
    /// Alignment the destination's base address must meet.
    pub alignment: u32,
}

/// What a run did, beyond what the output descriptor can carry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct RunReport {
    elements: u64,
    bytes: u64,
    saturated: u64,
}

impl RunReport {
    pub(crate) fn new(elements: u64, bytes: u64) -> Self {
        Self {
            elements,
            bytes,
            saturated: 0,
        }
    }

    /// A quantization's report, which is the one conversion that can clamp a value to
    /// reach its target's range.
    pub(crate) fn quantized(elements: u64, bytes: u64, saturated: u64) -> Self {
        Self {
            elements,
            bytes,
            saturated,
        }
    }

    /// Elements written. Zero for an all-alias plan, which moves nothing.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_transcode::RunReport;
    ///
    /// assert_eq!(RunReport::default().elements_written(), 0);
    /// ```
    pub fn elements_written(&self) -> u64 {
        self.elements
    }

    /// Bytes of **element** data written.
    ///
    /// A quantization's parameter buffers are not counted: they are a fixed cost of the
    /// representation rather than a measure of the conversion's work, and folding them in
    /// would make the figure depend on the scheme's granularity instead of on the tensor.
    ///
    /// For a **packed** element type this is the volume the moved elements amount to —
    /// `⌈elements × bits / 8⌉` — and not a count of distinct bytes touched: eight `bool`
    /// elements share one byte, which is one byte of volume and eight bit-field writes.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_transcode::RunReport;
    ///
    /// assert_eq!(RunReport::default().bytes_written(), 0);
    /// ```
    pub fn bytes_written(&self) -> u64 {
        self.bytes
    }

    /// Elements whose computed quantum fell **outside** the target's storage range and
    /// was clamped to reach it.
    ///
    /// Only a quantization can report any, and only one whose parameters the **caller
    /// supplied**: a scale this crate derived covers the surveyed range by construction,
    /// which is verified in the arithmetic that runs rather than argued about
    /// (ADR-044 § 9). A caller that chose a narrower range — percentile calibration clips
    /// outliers deliberately — chose its clipping, and this is what makes it observable
    /// instead of silent.
    ///
    /// **Mapping *to* an endpoint is not saturation.** A value that quantizes to exactly
    /// `127` has been represented, not clipped; a counter that fired on an endpoint hit
    /// would grow with how well the range fits the data, which is the opposite of the
    /// signal this gives.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_transcode::RunReport;
    ///
    /// assert_eq!(RunReport::default().saturated_elements(), 0);
    /// ```
    pub fn saturated_elements(&self) -> u64 {
        self.saturated
    }

    /// Combines two reports, for a caller that drove the work items itself.
    ///
    /// # Examples
    ///
    /// ```
    /// use hurray_transcode::RunReport;
    ///
    /// let total = RunReport::default().combine(RunReport::default());
    /// assert_eq!(total.elements_written(), 0);
    /// ```
    pub fn combine(self, other: Self) -> Self {
        // Saturating: a caller driving `run_range` in a loop can combine arbitrarily many
        // reports, and a count that stops being exact is a better outcome than a panic in
        // a debug build. A single run cannot reach the ceiling — its totals are bounded by
        // the plan's byte extent.
        Self {
            elements: self.elements.saturating_add(other.elements),
            bytes: self.bytes.saturating_add(other.bytes),
            saturated: self.saturated.saturating_add(other.saturated),
        }
    }
}

/// The outcome of planning: either the plan is ready, or the data must be consulted first.
///
/// Deliberately **not** `#[non_exhaustive]`: there are two shapes and there will be two,
/// because both arms converge on one [`ReadyPlan`] with one run (ADR-044 § 4). A caller
/// is meant to match both, and forcing a wildcard arm on every one of them would cost
/// more than the breaking change a third arm would be — if a third arm were ever coming.
#[derive(Debug, Clone)]
pub enum Planned {
    /// Everything the conversion needs is known from the descriptors.
    Ready(ReadyPlan),
    /// The conversion is admissible only if the data says so. [`SurveyPlan::survey`] is
    /// the only way to a [`ReadyPlan`] from here.
    NeedsSurvey(SurveyPlan),
}

/// What a survey must establish before a conversion can run.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SurveyQuestion {
    /// Does the data repeat along each of these axes? Collapsing an axis to a broadcast
    /// stride preserves the value only if it does (ADR-044 § 14b).
    BroadcastRepetition {
        /// The axes the target collapses.
        axes: Vec<u32>,
    },
    /// Is every value one the target element type can represent? A float format without
    /// an infinity has nothing for one to become, and clamping it to a finite magnitude
    /// would substitute a value the target never declared
    /// (`element-types.md § Non-Finite Values`).
    NonFiniteValues {
        /// The target has no NaN, so a NaN in the data refuses the conversion.
        nan: bool,
        /// The target has no infinity, so an infinity in the data refuses the conversion.
        infinity: bool,
        /// The operation's own arithmetic runs in a narrower type than the source, so a
        /// value finite in the source and not in that type refuses the conversion too.
        ///
        /// Set by quantization alone, whose division ADR-044 § 15 pins to `float32`: a
        /// `float64` source value of `1e40` is finite where the data is read and an infinity
        /// where the quantum is computed, and no scheme's storage represents one.
        carrier: bool,
    },
    /// Are the quantization scheme's parameters ones it permits — every scale finite and
    /// non-zero (non-negative for NF4, whose scale is a block's absolute maximum), every
    /// zero point inside the storage type's range, and no reserved `float8_e8m0` pattern
    /// in an MXFP scale buffer?
    ///
    /// Asked whenever a scheme keeps its parameters in buffers, because those are **data**
    /// and no descriptor check could have caught them. One pass over the parameters —
    /// the element count divided by the block size — paid once here rather than on every
    /// run (ADR-044 § 13).
    ///
    /// Unlike the other questions this one is about the *input's conformance* rather than
    /// about whether the target fits: a refusal here is
    /// [`Error::InvalidQuantizationParameter`], whose remedy is a repair and not a
    /// different target.
    QuantizationParameters,
    /// What are this scheme's scale and zero point, over the data the conversion will
    /// read?
    ///
    /// Asked for every quantization whose parameters this crate derives, and never for
    /// one whose parameters the caller supplied. Unlike the other questions this one has
    /// no refusal to deliver: it *produces* the half of the plan the descriptors could not
    /// determine, which is why a derived quantization is `NeedsSurvey` even for an empty
    /// tensor, where every other question is already answered (ADR-044 § 8).
    ///
    /// Derived rather than read from the source's statistics section, deliberately:
    /// `metadata.md` makes every statistic advisory and forbids a reader from relying on
    /// one for correctness, and a scale derived from an understated `value_abs_max` clips
    /// — a loss the target does not declare, which is the very thing this crate exists not
    /// to do.
    DerivedQuantizationParameters,
    /// Does every value fit the target integer type's range? An integer type declares no
    /// out-of-range behaviour, so neither wrapping nor saturating is the target's own and
    /// the conversion is admissible only once the values are known to fit
    /// (`element-types.md § Overflow`).
    ///
    /// Asked when the target's range does not contain the source type's entire range,
    /// which bit width alone does not decide: `uint8` → `int8` narrows by range and not
    /// by width.
    IntegerRange {
        /// The lowest value the target represents.
        min: i128,
        /// The highest value the target represents.
        max: i128,
    },
}

/// A plan whose admissibility depends on the bytes.
#[derive(Debug, Clone)]
pub struct SurveyPlan {
    plan: ReadyPlan,
    /// Present for a quantization whose parameters this crate derives: what the survey
    /// needs in order to *complete* the plan rather than merely approve it
    /// (ADR-044 § 8).
    derive: Option<Encoding>,
    questions: Vec<SurveyQuestion>,
}

impl SurveyPlan {
    /// The output tensor descriptors, or `None` where the survey has yet to determine
    /// them.
    ///
    /// `None` for one case and one only: a **per-tensor affine** quantization whose
    /// parameters this crate derives. That scheme carries its scale and zero point as
    /// descriptor *fields* rather than in a buffer, so until the survey has run there is
    /// no descriptor to publish — and publishing one with a made-up scale would be
    /// publishing a wrong answer, which a caller has no way to tell from a right one.
    /// Every other scheme's descriptor is determined by the shape and the request, with
    /// only its parameter buffers' *contents* left to the survey.
    ///
    /// The destinations are published either way ([`SurveyPlan::destinations`]), because
    /// a slot count is a function of the shape: a caller can size its allocation, or
    /// refuse the conversion against a budget, before paying for the pass.
    pub fn outputs(&self) -> Option<&[TensorDescriptor]> {
        let undetermined = self
            .derive
            .as_ref()
            .is_some_and(Encoding::descriptor_carries_parameters);
        (!undetermined).then_some(self.plan.outputs.as_slice())
    }

    /// The buffers the caller must allocate, as the run will expect them — including a
    /// quantization's parameter buffers, whose sizes a slot count determines before any
    /// parameter exists.
    ///
    /// # Panics
    ///
    /// If `tensor` is not an output index of this plan.
    pub fn destinations(&self, tensor: usize) -> &[Destination] {
        self.plan.destinations(tensor)
    }

    /// What the survey will establish — enough for a caller to decide whether to pay for
    /// a pass over the data before asking for one.
    ///
    /// Never empty: a plan with nothing to establish is [`Planned::Ready`].
    pub fn questions(&self) -> &[SurveyQuestion] {
        &self.questions
    }

    /// Reads the data and either returns the ready plan or refuses the conversion.
    ///
    /// A refusal means the data conforms and simply does not fit the requested target, so
    /// the caller's remedy is a different target rather than a repair (ADR-044 § 13).
    ///
    /// The returned plan carries a fact about *these bytes*: it is valid for the buffers
    /// surveyed and no others. See [`ReadyPlan`] for the obligation that creates.
    pub fn survey(&self, inputs: &[TensorBuffers<'_>]) -> Result<ReadyPlan> {
        let src = self.plan.validate_inputs(inputs)?;
        let mut plan = self.plan.clone();
        match &plan.work {
            Some(Traversal::Dense(remap)) => {
                if let Work::Dequantize(dequant) = remap.work() {
                    dequant.validate_values(src)?;
                }
                remap.verify_repetition(src)?;
                // Before any derivation: a scale derived from data holding a NaN would not
                // be a scale, and the refusal is about the values rather than about them.
                remap.verify_representable(src)?;
            }
            // A materialisation has one question to answer and it is about the stored
            // values: no parameters to validate, and no broadcast axis to establish
            // repetition along, that target being refused at plan time.
            Some(Traversal::Materialise(scatter)) => scatter.verify_representable(src)?,
            None => {}
        }
        // The derivation, and with it the half of the output the descriptors could not
        // determine: the parameter values, the parameter buffers' contents, and — for
        // per-tensor affine, whose pair is a descriptor *field* — the output descriptor
        // itself.
        if let (Some(encoding), Some(remap)) =
            (&self.derive, plan.work.as_ref().and_then(Traversal::dense))
        {
            let values = remap.survey_ranges(src, encoding)?;
            plan.parameters = values.parameter_buffers();
            let quant = encoding.with(values);
            plan.outputs = vec![output_with_quantization(
                &plan.outputs[0],
                quant.descriptor(1, 2)?,
            )?];
            plan.work = Some(Traversal::Dense(
                remap.clone().with_work(Work::Quantize(quant)),
            ));
        }
        Ok(plan)
    }
}

/// How a conversion walks its tensors: the engine the plan selected.
///
/// Two arms, because a sparse layout is not a function from index to address and a loop
/// over the output index space cannot read one (see [`crate::sparse`]). What they share is
/// everything else — the element leaf, the geometries, the destinations a caller
/// allocates — so the split is in the traversal and nowhere else.
// A plan holds exactly one of these for its whole life, so boxing the larger arm would
// add an allocation to every conversion to save 264 bytes of a structure that is not in
// any hot path.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
pub(crate) enum Traversal {
    /// Both layouts are dense: one loop over the output cover.
    Dense(Remap),
    /// The source is sparse: the stored entries are enumerated and scattered into a dense
    /// destination, over a fill of the zero every unstored coordinate denotes.
    Materialise(Scatter),
}

impl Traversal {
    /// Work items this conversion partitions into.
    fn item_count(&self) -> usize {
        match self {
            Self::Dense(remap) => remap.item_count(),
            Self::Materialise(scatter) => scatter.item_count(),
        }
    }

    /// Runs work items `items`.
    ///
    /// Infallible for the dense engine, whose every refusal was settled at plan time or by
    /// a survey; fallible for a materialisation, which reads index structures that no
    /// descriptor describes and refuses a source that does not conform to its own layout.
    fn run_items<D: DestinationBytes>(
        &self,
        src: &[&[u8]],
        dst: &mut D,
        items: Range<usize>,
    ) -> Result<RunReport> {
        match self {
            Self::Dense(remap) => Ok(remap.run_items(src, dst, items)),
            // One item, so the only range that runs is the one holding it — keyed on
            // *containing* item 0 rather than on being non-empty, so that a caller driving
            // a partition item by item writes this conversion once and a range beyond the
            // partition writes nothing, which is what `run_range` promises of every
            // out-of-range range.
            Self::Materialise(scatter) => {
                if !items.contains(&0) {
                    return Ok(RunReport::default());
                }
                scatter.run(src, dst)
            }
        }
    }

    /// What a survey must establish about the data before this plan may run, if anything.
    fn gate(&self) -> Option<crate::cast::Gate> {
        match self {
            Self::Dense(remap) => remap.gate(),
            Self::Materialise(scatter) => scatter.gate(),
        }
    }

    /// Validates whatever this traversal reads that no descriptor describes.
    ///
    /// Nothing for the dense engine: every question it asks of the data is a survey, and
    /// `Planned::NeedsSurvey` is what makes the caller answer it.
    fn validate_data(&self, src: &[&[u8]]) -> Result<()> {
        match self {
            Self::Dense(_) => Ok(()),
            Self::Materialise(scatter) => scatter.validate_structure(src),
        }
    }

    /// The dense engine, or `None` for a materialisation.
    ///
    /// Every caller of this is a quantization path, and a quantized sparse tensor is
    /// refused at plan time — so `None` is "not that kind of conversion" rather than a
    /// case left unhandled.
    fn dense(&self) -> Option<&Remap> {
        match self {
            Self::Dense(remap) => Some(remap),
            Self::Materialise(_) => None,
        }
    }
}

/// A conversion that is ready to run.
///
/// # Reuse, and the one thing the compiler cannot check
///
/// A plan reached straight from [`Planned::Ready`] is a function of descriptors alone, so
/// it may be run any number of times on any buffers matching those descriptors. A plan
/// reached through [`SurveyPlan::survey`] carries a fact about the particular bytes the
/// survey read, and is valid for those bytes only: **mutating a surveyed input between
/// the survey and the run voids the plan — and so does running it against a different
/// buffer of the same shape — and this crate cannot detect that it happened.**
/// A [`BufferHandle`] carries no pointer and a plan keeps no digest of what it surveyed,
/// so there is nothing to compare against. A caller holding new data surveys again: a
/// [`SurveyPlan`] takes `&self`, so the same one answers for buffer after buffer.
///
/// What a broken precondition costs is a **wrong value**, and the examples are worth
/// knowing: a cast gated on an integer range, run against a value outside it, writes that
/// value's two's complement truncation rather than refusing; one gated on a non-finite
/// value clamps an infinity the survey never saw. Both contradict the exact-or-refused
/// guarantee, and neither is detectable from the descriptors — which is why the guarantee
/// is stated over a plan whose survey read the bytes being run.
///
/// The borrow checker does not help here, by construction: a plan holds no borrow of any
/// input — the buffers arrive as arguments to [`ReadyPlan::run`] — so safe Rust will let a
/// caller mutate a surveyed buffer while holding a plan. Taking a borrow instead would
/// lock a multi-gigabyte weight buffer for the plan's whole life and still miss the cases
/// where the memory is owned outside Rust.
///
/// What the obligation does not extend to is soundness. Sizes are checked against the
/// destinations actually passed, so a caller who breaks the contract gets a wrong value or
/// an error — never a write outside a destination (ADR-044 § 4).
#[derive(Debug, Clone)]
pub struct ReadyPlan {
    inputs: Vec<TensorDescriptor>,
    outputs: Vec<TensorDescriptor>,
    buffer_plans: Vec<Vec<BufferPlan>>,
    destinations: Vec<Vec<Destination>>,
    /// `None` when every output buffer is an alias: a supported conversion with an empty
    /// body, which is what a target implying the same bytes as the source produces
    /// (ADR-044 § 5). Not an error, and not corollary 1 either — the request was for a
    /// representation the caller already has.
    work: Option<Traversal>,
    /// The bytes of each quantization-parameter buffer, in output buffer-table order
    /// after the data buffer.
    ///
    /// Carried rather than computed in the run, because the parameters are an **input** to
    /// a quantization: a derived one has them from its survey and a supplied one from the
    /// caller, and in both cases they are known before a single quantum is written. That
    /// is also what keeps the parallel run sound — a scale is read, never accumulated, so
    /// no work item depends on another's block.
    ///
    /// Empty for every conversion that is not a quantization.
    parameters: Vec<Vec<u8>>,
}

/// `output` with its quantization section replaced by the one the survey derived.
///
/// Only a per-tensor affine output actually changes — its scale and zero point are
/// descriptor fields — but rebuilding unconditionally keeps one path rather than a
/// condition that has to agree with [`SurveyPlan::outputs`]'s.
fn output_with_quantization(
    output: &TensorDescriptor,
    scheme: hurray_core::QuantizationDescriptor,
) -> Result<TensorDescriptor> {
    let mut rebuilt = TensorDescriptor::new(
        output.version_major,
        output.version_minor,
        output.element_type,
        output.shape.clone(),
        output.byte_offset,
        output.layout.clone(),
        output.buffers.clone(),
        Some(scheme.encode_to_vec()),
        output.shard.clone(),
        output.statistics.clone(),
        output.extension_type.clone(),
    )?;
    if let Some(member) = output.composite_member {
        rebuilt = rebuilt.with_composite_member(member);
    }
    Ok(rebuilt)
}

impl ReadyPlan {
    /// The output tensor descriptors. Final: nothing about the output's description
    /// depends on the data.
    pub fn outputs(&self) -> &[TensorDescriptor] {
        &self.outputs
    }

    /// How each buffer of output tensor `tensor` comes about.
    ///
    /// # Panics
    ///
    /// If `tensor` is not an output index of this plan.
    pub fn buffer_plans(&self, tensor: usize) -> &[BufferPlan] {
        &self.buffer_plans[tensor]
    }

    /// The buffers the caller must allocate for output tensor `tensor`, in the order
    /// [`ReadyPlan::run`] expects them.
    ///
    /// # Panics
    ///
    /// If `tensor` is not an output index of this plan.
    pub fn destinations(&self, tensor: usize) -> &[Destination] {
        &self.destinations[tensor]
    }

    /// How many work items this plan's work is partitioned into.
    ///
    /// Running every item exactly once, in any order, produces byte-identical output to
    /// one [`ReadyPlan::run`]. Items partition the **output**: an input may be read by
    /// many items (a broadcast reads one element once per repeat), which is why the
    /// invariant is stated over writes (ADR-044 § 6).
    pub fn work_item_count(&self) -> usize {
        let data_items = self.work.as_ref().map_or(0, Traversal::item_count);
        // A quantization's parameter buffers belong to work item 0, so that item has to
        // exist even where the *data* cover is empty: an empty tensor with a non-empty
        // channel axis declares scales, and a caller driving `0..work_item_count()` would
        // otherwise write none of them while `run` wrote them all — the same plan producing
        // two different outputs (finding Q336-09).
        if data_items == 0 && !self.parameters.is_empty() {
            return 1;
        }
        data_items
    }

    /// Validates the payload bytes this plan reads that no descriptor describes, writing
    /// nothing and allocating nothing.
    ///
    /// A run is **not** all-or-nothing: a sparse source's index structures are data, so a
    /// structural defect is discovered at the entry that carries it, with the entries
    /// before it already written (ADR-044 § 13). A caller that needs all-or-nothing calls
    /// this first — the cost is one pass over the index structures, paid deliberately
    /// rather than charged to every run — and allocates its destination only once it has
    /// passed.
    ///
    /// What it checks is what the run checks, by construction: one enumeration, one set of
    /// rules. For a conversion with no such bytes — every dense one, whose questions about
    /// the data are surveys instead — it is a no-op that succeeds.
    ///
    /// # Errors
    ///
    /// The *invalid data* family: [`Error::SparseCoordinateOutOfBounds`],
    /// [`Error::DuplicateSparseCoordinate`], [`Error::SparseEntriesOutOfOrder`],
    /// [`Error::SparseStructureInvalid`], and [`Error::SourceBufferTooSmall`] for a read
    /// no descriptor could have bounded. Also the input-mismatch family, as [`ReadyPlan::run`]
    /// raises it.
    ///
    /// # Examples
    ///
    /// ```
    /// # use hurray_core::descriptor::TensorDescriptor;
    /// # use hurray_core::layout::CooLayout;
    /// # use hurray_core::{
    /// #     BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode,
    /// #     MIN_BUFFER_ALIGNMENT,
    /// # };
    /// # use hurray_transcode::{plan, Planned, Target};
    /// # fn main() -> hurray_transcode::Result<()> {
    /// // A 2×2 COO tensor whose single entry claims column 7.
    /// let values = 1.0f32.to_le_bytes().to_vec();
    /// let indices: Vec<u8> = [0u64, 7].iter().flat_map(|v| v.to_le_bytes()).collect();
    /// # let buffers = [&values, &indices]
    /// #     .iter()
    /// #     .map(|b| BufferHandle::new(
    /// #         b.len() as u64, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced,
    /// #     ))
    /// #     .collect::<hurray_core::Result<Vec<_>>>()?;
    /// # let source = TensorDescriptor::new(
    /// #     1, 0, ElementType::Float32, Shape::new(vec![2, 2])?, 0,
    /// #     LayoutDescriptor::Coo(CooLayout::new(1, true)), buffers,
    /// #     None, None, None, None,
    /// # )?;
    /// let Planned::Ready(ready) = plan(&source, &Target::layout(LayoutDescriptor::RowMajor))?
    /// else { unreachable!() };
    ///
    /// // Refused before anything is allocated, let alone written.
    /// assert!(ready.validate_data(&[&[&values, &indices]]).is_err());
    /// # Ok(())
    /// # }
    /// ```
    pub fn validate_data(&self, inputs: &[TensorBuffers<'_>]) -> Result<()> {
        let src = self.validate_inputs(inputs)?;
        match self.work.as_ref() {
            Some(traversal) => traversal.validate_data(src),
            None => Ok(()),
        }
    }

    /// Performs the conversion.
    ///
    /// An all-alias plan — a target that implies the same bytes as the source — writes
    /// nothing and reports nothing moved. That is a supported conversion with an empty
    /// body, not an error (ADR-044 § 5).
    pub fn run(
        &self,
        inputs: &[TensorBuffers<'_>],
        outputs: &mut [TensorDestinations<'_, '_>],
    ) -> Result<RunReport> {
        self.run_range(inputs, outputs, 0..self.work_item_count())
    }

    /// Performs work items `items` only, for a caller driving the partition itself.
    ///
    /// Inputs and destinations are validated on every call, so an out-of-range item range
    /// is an empty run rather than an error.
    pub fn run_range(
        &self,
        inputs: &[TensorBuffers<'_>],
        outputs: &mut [TensorDestinations<'_, '_>],
        items: Range<usize>,
    ) -> Result<RunReport> {
        let src = self.validate_inputs(inputs)?;
        self.validate_destinations(outputs)?;
        // The parameter buffers belong to work item 0, so exactly one range in any
        // partition writes them — the mirror of the packed tail clear, which belongs to the
        // last. Keyed on *containing* item 0 rather than on starting at it, so that the
        // empty range `0..0` writes nothing, as `run_range` promises of every empty range.
        if items.contains(&0) {
            self.write_parameters(outputs);
        }
        let (Some(mut dst), Some(traversal)) = (self.data_destination(outputs), self.work.as_ref())
        else {
            return Ok(RunReport::default());
        };
        traversal.run_items(src, &mut dst, items)
    }

    /// Copies each quantization-parameter buffer into the destination the plan published
    /// for it.
    ///
    /// A copy rather than a computation: the parameters were decided before the run — by
    /// the survey that derived them or by the caller that supplied them — which is what
    /// lets the quanta be written in any order and in parallel.
    fn write_parameters(&self, outputs: &mut [TensorDestinations<'_, '_>]) {
        for (destination, bytes) in outputs[0].iter_mut().skip(1).zip(self.parameters.iter()) {
            // Bounded by `validate_destinations`, which has already refused any
            // destination shorter than the size this plan published for it.
            destination[..bytes.len()].copy_from_slice(bytes);
        }
    }

    /// The destination holding the output's data buffer, or `None` for an all-alias plan,
    /// which produces no buffer at all.
    fn data_destination<'d>(
        &self,
        outputs: &'d mut [TensorDestinations<'_, '_>],
    ) -> Option<&'d mut [u8]> {
        if self.destinations[0].is_empty() {
            return None;
        }
        Some(&mut *outputs[0][0])
    }

    /// The input buffers the remap reads: the data buffer, and a quantization scheme's
    /// parameter buffers where there is one. Single-input for every conversion this
    /// version plans; the nesting is in the signature because the arity generalisation is
    /// not (ADR-044 § 5).
    fn validate_inputs<'a>(&self, inputs: &[TensorBuffers<'a>]) -> Result<&'a [&'a [u8]]> {
        if inputs.len() != self.inputs.len() {
            return Err(Error::InputTensorCount {
                expected: self.inputs.len(),
                found: inputs.len(),
            });
        }
        for (t, (buffers, descriptor)) in inputs.iter().zip(self.inputs.iter()).enumerate() {
            if buffers.len() != descriptor.buffers.len() {
                return Err(Error::InputBufferCount {
                    tensor: t,
                    expected: descriptor.buffers.len(),
                    found: buffers.len(),
                });
            }
            for (b, (bytes, handle)) in buffers.iter().zip(descriptor.buffers.iter()).enumerate() {
                if bytes.len() as u64 != handle.byte_size() {
                    return Err(Error::InputBufferSize {
                        tensor: t,
                        buffer: b,
                        expected: handle.byte_size(),
                        found: bytes.len(),
                    });
                }
            }
        }
        // A scheme's parameter arrays must *fit* their buffers before anything reads one:
        // the run loop indexes rather than bounds-checks, so this is what keeps every
        // parameter read inside the buffer it was handed. Whether those parameters are
        // *values the scheme permits* is a separate, more expensive question, and it is a
        // survey — see `Dequant::validate_values`.
        if let Some(Work::Dequantize(dequant)) = self
            .work
            .as_ref()
            .and_then(Traversal::dense)
            .map(Remap::work)
        {
            dequant.validate_bounds(inputs[0])?;
        }
        Ok(inputs[0])
    }

    /// Checks every destination against the plan's published sizes and alignments.
    ///
    /// Every buffer, not only the data one: a quantization's parameter buffers are
    /// destinations like any other, and the run writes into them without re-checking.
    fn validate_destinations(&self, outputs: &mut [TensorDestinations<'_, '_>]) -> Result<()> {
        if outputs.len() != self.outputs.len() {
            return Err(Error::OutputTensorCount {
                expected: self.outputs.len(),
                found: outputs.len(),
            });
        }
        for (t, (destinations, expected)) in
            outputs.iter().zip(self.destinations.iter()).enumerate()
        {
            if destinations.len() != expected.len() {
                return Err(Error::DestinationCount {
                    tensor: t,
                    expected: expected.len(),
                    found: destinations.len(),
                });
            }
            for (bytes, want) in destinations.iter().zip(expected.iter()) {
                if (bytes.len() as u64) < want.byte_size {
                    return Err(Error::DestinationTooShort {
                        tensor: t,
                        buffer: want.buffer,
                        expected: want.byte_size,
                        found: bytes.len(),
                    });
                }
                let addr = bytes.as_ptr() as usize;
                if want.byte_size > 0 && !addr.is_multiple_of(want.alignment as usize) {
                    return Err(Error::DestinationMisaligned {
                        tensor: t,
                        buffer: want.buffer,
                        expected: want.alignment,
                        // The largest power of two the address does satisfy.
                        actual: 1usize << addr.trailing_zeros().min(usize::BITS - 1),
                    });
                }
            }
        }
        Ok(())
    }
}

// ── Planning ──────────────────────────────────────────────────────────────────

/// Plans a conversion of `source` into the representation `target` asks for.
///
/// Reads descriptors only. The returned plan publishes the output descriptor and the
/// output buffer handles before any byte moves, so a caller can refuse a conversion
/// against a budget — which is what a broadcast materialisation needs, being the one
/// conversion whose output can be arbitrarily larger than its input (ADR-044 § 6).
///
/// # Errors
///
/// Every plan-time refusal is a precondition, and each names what it refused:
/// [`Error::UnresolvedShape`] for a dynamic dimension, [`Error::NonHostBuffer`] for device
/// memory, [`Error::SourceBufferTooSmall`] for a descriptor whose buffer cannot hold the
/// tensor it describes — padding included, for a tiled or Morton layout — and
/// [`Error::UnsupportedConversion`] for a pair this version does not implement: a sparse,
/// block-paged or composite layout, a quantized source with no target element type (which
/// is what asks for the dequantization), a quantized source *and* a quantization target
/// (which is requantization, and composes out of the two directions), or one of the four
/// dense variants whose buffer size the specification does not determine (a strided tile
/// grid, strided intra-tile strides, a recursive tiling whose tile shape does not divide its
/// parent's, and unequal `morton_bits`); and [`Error::BeyondHostLimit`] for a layout whose
/// span this host cannot address — eight times sooner for a packed element type, whose
/// addresses are bits, and for a quantization scheme declaring more parameter slots than
/// this host can hold an array of.
///
/// A quantization target adds the refusals its parameters imply:
/// [`Error::QuantizationParameterShape`] and [`Error::QuantizationParameterCount`] for
/// supplied parameters that are not the form or the cardinality the scheme carries,
/// [`Error::SuppliedParameterInvalid`] for a supplied value the scheme forbids, and
/// [`Error::UnsupportedConversion`] again for a broadcast destination whose collapsed axis
/// selects the scheme's parameters — where one stored quantum would have to stand for
/// logical elements whose scales differ.
///
/// A quantized source adds two more, both from its scheme's own requirements:
/// [`Error::ParameterBufferSize`] for a scale or zero-point buffer whose declared size is
/// not the one the scheme states, and [`Error::Core`] for a scheme descriptor that
/// contradicts the tensor it annotates — a storage type the scheme forbids, an axis
/// outside the rank, a parameter buffer index out of range, aliasing the data buffer, or
/// on another device.
///
/// A requested placement adds two: [`Error::LayoutReachesBelowBuffer`] for a `byte_offset`
/// too low for the layout to fit above it, and [`Error::Core`] carrying
/// `AlignmentNotPowerOfTwo` or `AlignmentBelowMinimum` for an alignment no conforming
/// buffer could declare.
///
/// # Examples
///
/// ```
/// use hurray_core::{
///     BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode,
///     MIN_BUFFER_ALIGNMENT, descriptor::TensorDescriptor,
/// };
/// use hurray_transcode::{plan, Planned, Target};
///
/// // A 3×4 float32 row-major tensor.
/// let shape = Shape::new(vec![3, 4]).unwrap();
/// let buffer = BufferHandle::new(48, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced).unwrap();
/// let source = TensorDescriptor::new(
///     1, 0, ElementType::Float32, shape, 0, LayoutDescriptor::RowMajor, vec![buffer],
///     None, None, None, None,
/// ).unwrap();
///
/// // Converting it to column-major is ready from the descriptors alone.
/// let planned = plan(&source, &Target::layout(LayoutDescriptor::ColMajor)).unwrap();
/// let Planned::Ready(ready) = planned else { panic!("no survey is needed") };
/// assert_eq!(ready.outputs()[0].layout, LayoutDescriptor::ColMajor);
/// assert_eq!(ready.destinations(0)[0].byte_size, 48);
/// ```
pub fn plan(source: &TensorDescriptor, target: &Target) -> Result<Planned> {
    let shape = &source.shape;
    // An absent field asks for the source's, so the layout is resolved before anything
    // reads it — including the refusals below, which name the pair they refused.
    let target_layout = target.layout.as_ref().unwrap_or(&source.layout);
    if let Some(dim) = shape.dims().iter().position(|&d| d == hurray_core::DYNAMIC) {
        return Err(Error::UnresolvedShape { dim: dim as u32 });
    }
    if let Some(alignment) = target.alignment {
        // Validated here rather than where the output handle is built, because an
        // all-alias plan builds no handle and a nonsense request must not pass merely
        // because the source buffer happens to satisfy it. The floor applies whatever the
        // tensor: `buffer-protocol.md § Minimum Alignment` exempts only an *empty*
        // buffer, and asking for less than every conforming buffer already provides buys
        // nothing worth a second rule.
        if !alignment.is_power_of_two() {
            return Err(hurray_core::Error::AlignmentNotPowerOfTwo { alignment }.into());
        }
        if alignment < hurray_core::MIN_BUFFER_ALIGNMENT {
            return Err(hurray_core::Error::AlignmentBelowMinimum {
                alignment,
                minimum: hurray_core::MIN_BUFFER_ALIGNMENT,
            }
            .into());
        }
    }
    let quantized = source.quantization.is_some();
    if quantized && target.quantization.is_some() {
        return Err(Error::UnsupportedConversion {
            from: "a quantized tensor".to_string(),
            to: "another quantization scheme".to_string(),
            reason: "requantization rewrites the data buffer, and the loss it adds belongs \
                     to the path rather than to either representation, so it is not one \
                     conversion here: dequantize to a float type, then quantize that. The \
                     scheme promotions that rewrite only the parameter buffers are the \
                     quantized-to-quantized pass's business (ADR-044 § 14c)",
        });
    }
    if quantized && target.element_type.is_none() {
        return Err(Error::UnsupportedConversion {
            from: "a quantized tensor".to_string(),
            to: format!("layout 0x{:02X}", target_layout.tag()),
            reason: "this version converts a quantized tensor by dequantizing it, which a \
                     target element type is what asks for; moving one as it stands, and \
                     the exact scheme promotions, are the quantized-to-quantized pass's \
                     business (ADR-044 § 14c)",
        });
    }
    // A sparse layout keeps its index structures in buffers of their own, and how many is
    // the layout's business — `Scatter::plan` validates each against the entries the
    // descriptor declares.
    let sparse_source = sparse::is_sparse(&source.layout);
    // A quantized tensor's buffer table carries its scheme's parameter buffers beside the
    // data, and how many is the scheme's business — `Dequant::plan` validates every index
    // against the table. Anything else is single-buffer in this version.
    if !quantized && !sparse_source && source.buffers.len() != 1 {
        return Err(Error::UnsupportedConversion {
            from: format!("a {}-buffer tensor", source.buffers.len()),
            to: format!("layout 0x{:02X}", target_layout.tag()),
            reason: "multi-buffer layouts are converted by the sparse and indirect passes",
        });
    }
    // Buffer 0 is the data buffer for every layout this crate plans, and every layout names
    // at least one — so an empty table is a descriptor no layout describes. Checked before
    // the index rather than by it: a `TensorDescriptor` is a struct with public fields, so a
    // descriptor that never passed through `TensorDescriptor::new` reaches here, and this
    // crate's library code raises an error where it could raise a panic (finding H351-06).
    let Some(&handle) = source.buffers.first() else {
        return Err(Error::InputBufferCount {
            tensor: 0,
            expected: usize::from(
                source
                    .layout
                    .buffer_count()
                    .map_or(1, std::num::NonZeroU8::get),
            ),
            found: 0,
        });
    };
    if handle.device_tag() != DeviceTag::Cpu {
        return Err(Error::NonHostBuffer {
            tensor: 0,
            buffer: 0,
            device_tag: handle.device_tag(),
        });
    }

    // One element's width per side, and with it the unit that side's addresses are in:
    // bytes for a whole-byte element type, bits for a packed one. The two differ only for
    // an element-type conversion, which is also the only thing that can read the target's
    // type: a cast is planned first, so a refused pair is named as a type pair rather than
    // as a width that could not be computed.
    let src_width = ElementWidth::from_type(source.element_type, source.extension_type.as_ref())?;
    let target_type = target.element_type.unwrap_or(source.element_type);
    if target.quantization.is_some() && target.element_type.is_none() {
        return Err(Error::UnsupportedConversion {
            from: format!("element type {}", source.element_type),
            to: "a quantized tensor".to_string(),
            reason: "a quantized tensor's type_tag is its storage type, which a target \
                     element type is what names; quantizing into the source's own float \
                     type is not something any scheme permits (quantization.md § Scope)",
        });
    }
    // A quantized source's `type_tag` is its **storage** type, not its logical one, so a
    // float target on it is a dequantization and never a cast of the stored integer: the
    // scale is what the two differ by, and a cast would silently drop it.
    // A quantization is resolved here too, and the three are exclusive by construction: a
    // quantized source asks to be dequantized, a quantization target asks for the reverse,
    // and a tensor that is neither casts or moves. The pair — a quantized source *and* a
    // quantization target — is the quantized-to-quantized pass's business and is refused
    // above.
    let (work, encoding) = if let Some(request) = &target.quantization {
        let encoding = Encoding::resolve(
            source.element_type,
            target_type,
            shape,
            request.scheme(),
            src_width,
            ElementWidth::from_type(target_type, None)?,
        )?;
        let values = match request {
            // The parameters are a function of the data, so the plan carries none yet and
            // the survey is what produces them (ADR-044 § 8).
            Request::Derived(_) => encoding.uncalibrated(),
            Request::Supplied(_, parameters) => encoding.supplied(parameters.clone())?,
        };
        let work = Work::Quantize(encoding.with(values));
        let derived = matches!(request, Request::Derived(_));
        (work, derived.then_some(encoding))
    } else if let Some(scheme) = source.quantization.as_deref() {
        (
            Work::Dequantize(Dequant::plan(source, scheme, target_type, src_width)?),
            None,
        )
    } else {
        let work = match Cast::plan(source.element_type, target_type, src_width)? {
            Some(cast) => Work::Cast(cast),
            None => Work::Move,
        };
        (work, None)
    };
    let dst_width = work.dst_width(src_width);

    // Both layouts must be valid for this shape before their strides mean anything.
    source.layout.validate_against_shape(shape)?;
    target_layout.validate_against_shape(shape)?;

    if sparse_source {
        return plan_materialisation(
            source,
            target,
            target_layout,
            target_type,
            work,
            src_width,
            dst_width,
        );
    }

    let source_side = layout_plan(&source.layout, source, target_layout, src_width)?;
    let target_side = layout_plan(target_layout, source, target_layout, dst_width)?;

    // Two descriptions imply the same bytes exactly when they address every index
    // identically. The comparison belongs here because this crate owns the arithmetic
    // that decides it — pushing it onto every caller is what § 5 refuses.
    //
    // Placement joins the comparison because an alias is the source buffer: it keeps that
    // buffer's base address, and with it the tensor's own `byte_offset`, so a target
    // asking for either to change cannot be answered by sharing. An alignment request is
    // satisfied by a *stronger* declaration — both are powers of two, so `>=` is
    // divisibility — while an offset must match exactly, there being no sense in which
    // one offset covers another.
    let keeps_placement = target.byte_offset.is_none_or(|o| o == source.byte_offset)
        && target.alignment.is_none_or(|a| handle.alignment() >= a);
    // A cast rewrites every element, so there is nothing to share however the two
    // layouts address — and the two sides' addresses are not even in the same unit when
    // the widths differ.
    let aliases = work.moves_bytes_unchanged()
        && keeps_placement
        && source_side
            .addressing
            .addresses_identically(&target_side.addressing);

    // The source's byte geometry, validated: every address its layout reaches is proved
    // representable and inside its own buffer here, before a run reads a byte. This is
    // also where a descriptor whose buffer cannot hold the tensor it describes is caught.
    let src_geometry = source_geometry(
        shape.dims(),
        source_side.addressing,
        source.byte_offset,
        src_width,
        source_side.buffer_elements,
    )?;
    if src_geometry.byte_extent() > handle.byte_size() {
        return Err(Error::SourceBufferTooSmall {
            tensor: 0,
            buffer: 0,
            needed: src_geometry.byte_extent(),
            declared: handle.byte_size(),
        });
    }

    // Identical addressing is necessary for an alias and not sufficient. Two layouts can
    // place every logical element at the same offset and still require different storage:
    // a tiled layout holds whole tiles, so `tile_shape = [1, 4]` over shape `[1, 2]` needs
    // four elements where `[1, 2]` needs two, with identical axis tables. Aliasing there
    // would publish an output descriptor whose buffer is smaller than its own layout
    // declares — a descriptor no conforming reader should accept — so the target's storage
    // is checked at the base the alias would keep, and a source buffer that cannot hold it
    // falls through to a real copy.
    if aliases {
        let as_target = source_geometry(
            shape.dims(),
            target_side.addressing.clone(),
            source.byte_offset,
            dst_width,
            target_side.buffer_elements,
        )?;
        if as_target.byte_extent() <= handle.byte_size() {
            // The handle is carried through as it stands, alignment included: an alias is
            // that very buffer, so the output must declare what the buffer has rather
            // than what the request asked for — and a request this plan aliased for is
            // one the declaration already meets.
            // An alias implies no cast, so the statistics are the source's untouched.
            let output = output_descriptor(
                source,
                target_layout,
                target_type,
                source.statistics.clone(),
                vec![handle],
                source.byte_offset,
                // An alias implies no quantization: a quantization rewrites every element,
                // so `moves_bytes_unchanged` is false and this path is unreachable for one.
                None,
            )?;
            return Ok(Planned::Ready(ReadyPlan {
                inputs: vec![source.clone()],
                outputs: vec![output],
                buffer_plans: vec![vec![BufferPlan::Alias {
                    input: 0,
                    buffer: 0,
                }]],
                destinations: vec![vec![]],
                work: None,
                parameters: Vec::new(),
            }));
        }
    }

    // The destination's geometry, by the same checked arithmetic. It also settles the
    // output's `byte_offset`: the target's, if it asked for one, and otherwise the lowest
    // the layout permits — a negative stride reverses an axis, so element [0, …, 0] is not
    // the lowest address the tensor reads, and the base has to sit that far in.
    let dst_geometry = destination_geometry(
        shape.dims(),
        target_side.addressing,
        dst_width,
        target_side.buffer_elements,
        target.byte_offset,
    )?;
    let dst_byte_size = dst_geometry.byte_extent();
    let dst_byte_offset = dst_geometry.byte_offset();
    // The requested alignment exactly, or the source's when none was asked for. Exactly,
    // rather than the stronger of the two: the caller allocates this buffer, and a plan
    // that quietly demanded more than was asked for would make a conforming request
    // unsatisfiable (ADR-044 § 5).
    let alignment = target.alignment.unwrap_or(handle.alignment());
    // The caller allocates this buffer, so the plan cannot know its memory class:
    // carrying the source's would make the output descriptor claim pinned or unified
    // memory for an ordinary allocation. Standard is the honest default, and asking for
    // a different class is a placement conversion of its own.
    let out_handle = BufferHandle::new(
        dst_byte_size,
        alignment,
        DeviceTag::Cpu,
        SyncMode::ProducerSynced,
    )?;
    // ADR-044 § 7: an exact plan carries the source's statistics section through
    // unchanged, and a plan with a target-declared loss drops it. A narrowing cast moves
    // all six groups — a small value rounds to zero and changes `nnz`, an overflow sets
    // `has_inf`, the range and the moments shift — and `metadata.md` has no encoding for
    // "approximately", so clearing beats carrying a bound.
    let statistics = work.is_exact().then(|| source.statistics.clone()).flatten();
    let remap = Remap::new(
        shape,
        source_side.strides,
        target_side.strides,
        work,
        src_geometry,
        dst_geometry,
    )?;
    // A quantization's output carries its scheme's parameter buffers beside the data, at
    // the indices `quantization.md § Buffer Table Placement Rules` fixes: the layout owns
    // index 0 for every dense layout, so the scales take 1 and an explicit zero-point
    // array takes 2. Distinct entries, each array at offset 0 in its own, which rule 3
    // says writers SHOULD prefer.
    let parameter_sizes = match (&target.quantization, remap.work()) {
        (Some(_), Work::Quantize(quant)) => quant.parameter_sizes()?,
        _ => Vec::new(),
    };
    let scheme = match (&target.quantization, remap.work()) {
        (Some(_), Work::Quantize(quant)) => Some(quant.descriptor(1, 2)?),
        _ => None,
    };
    let mut buffer_plans = vec![BufferPlan::Produce {
        byte_size: dst_byte_size,
        alignment,
    }];
    let mut destinations = vec![Destination {
        buffer: 0,
        byte_size: dst_byte_size,
        alignment,
    }];
    let mut handles = vec![out_handle];
    for (index, &byte_size) in parameter_sizes.iter().enumerate() {
        // The format's floor, not the tensor's alignment: a parameter array is read
        // element by element and `buffer-protocol.md § Minimum Alignment` is what every
        // conforming buffer already provides. Rule 3 makes a reader decode an array
        // whatever its internal position, so nothing stronger buys anything.
        let alignment = hurray_core::MIN_BUFFER_ALIGNMENT;
        buffer_plans.push(BufferPlan::Produce {
            byte_size,
            alignment,
        });
        destinations.push(Destination {
            buffer: index + 1,
            byte_size,
            alignment,
        });
        handles.push(BufferHandle::new(
            byte_size,
            alignment,
            // Rule 4: a parameter buffer's device tag MUST match the data buffer's, and
            // every buffer this crate produces is host memory.
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )?);
    }
    let output = output_descriptor(
        source,
        target_layout,
        target_type,
        statistics,
        handles,
        dst_byte_offset,
        scheme,
    )?;
    let parameters = match remap.work() {
        Work::Quantize(quant) => quant.parameter_buffers(),
        _ => Vec::new(),
    };
    let ready = ReadyPlan {
        inputs: vec![source.clone()],
        outputs: vec![output],
        buffer_plans: vec![buffer_plans],
        destinations: vec![destinations],
        work: Some(Traversal::Dense(remap)),
        parameters,
    };

    // Everything the data must establish before this plan may run. More than one, and
    // for one reason: a conversion can both collapse a broadcast axis and cast into a
    // format that has no infinity, and each is a separate fact about the bytes.
    let mut questions = Vec::new();
    let collapsed = ready
        .work
        .as_ref()
        .and_then(Traversal::dense)
        .map(Remap::collapsed_axes)
        .unwrap_or_default();
    if !collapsed.is_empty() {
        // A broadcast collapse writes one destination element for several logical indices,
        // and the survey that makes it sound establishes that their source *values* are
        // equal. For an indexed quantization that is necessary and not sufficient: the
        // parameters are selected by the logical index, so two equal values in different
        // slots need different quanta and cannot share a storage element. Published as
        // `Ready`, that silently denoted [2.0, 127.0] for a source of [2.0, 2.0] — the
        // forward counterpart of PR #321's dequantization regression (finding Q336-01).
        //
        // Refused rather than repaired, and the refusal is keyed on whether the collapsed
        // axis actually moves the slot: a per-channel scheme collapsing some *other* axis
        // keeps every shared index in one slot and stays admissible.
        if let Some(Work::Quantize(quant)) = ready
            .work
            .as_ref()
            .and_then(Traversal::dense)
            .map(Remap::work)
        {
            if let Some(axis) = quant.slot_affecting(&collapsed) {
                return Err(Error::UnsupportedConversion {
                    from: format!("element type {}", source.element_type),
                    to: format!(
                        "a tensor quantized with scheme {:?} broadcast along axis {axis}",
                        target.requested_quantization()
                    ),
                    reason: "collapsing an axis that selects this scheme's quantization \
                             parameters would make one stored quantum stand for logical \
                             elements whose scales differ, so equal source values no longer \
                             imply equal encodings. Materialise the axis, or quantize with a \
                             scheme whose parameters that axis does not select",
                });
            }
        }
        questions.push(SurveyQuestion::BroadcastRepetition { axes: collapsed });
    }
    // A derived quantization always surveys, whatever else the data has to establish: the
    // parameters are the plan's missing half rather than a fact to be checked, so there
    // is no shape of tensor — an empty one included — for which this plan is ready.
    if encoding.is_some() {
        questions.push(SurveyQuestion::DerivedQuantizationParameters);
    }
    // Asked first, because it is the cheapest and because a scale that is not a scale
    // makes every other answer about the data meaningless.
    if let Some(Work::Dequantize(dequant)) = ready
        .work
        .as_ref()
        .and_then(Traversal::dense)
        .map(Remap::work)
    {
        if dequant.surveys_parameters() {
            questions.insert(0, SurveyQuestion::QuantizationParameters);
        }
    }
    match ready.work.as_ref().and_then(Traversal::gate) {
        Some(Gate::NonFinite {
            nan,
            infinity,
            carrier,
            ..
        }) => {
            questions.push(SurveyQuestion::NonFiniteValues {
                nan,
                infinity,
                carrier,
            });
        }
        Some(Gate::IntegerRange { min, max, .. }) => {
            questions.push(SurveyQuestion::IntegerRange { min, max });
        }
        None => {}
    }
    if questions.is_empty() {
        Ok(Planned::Ready(ready))
    } else {
        Ok(Planned::NeedsSurvey(SurveyPlan {
            plan: ready,
            derive: encoding,
            questions,
        }))
    }
}

/// What one layout comes to for one shape: how it addresses, and how much storage it
/// needs.
struct LayoutSide {
    addressing: Addressing,
    /// Element strides, `Some` for the affine family only. [`Remap`] needs them for the
    /// two questions that are about strides rather than addresses.
    strides: Option<Vec<i64>>,
    /// The layout's own buffer size in elements, padding included, or `None` when the
    /// layout stores exactly what it addresses.
    buffer_elements: Option<u64>,
}

/// Plans a sparse source's materialisation into a dense destination.
///
/// Split out of [`plan`] rather than folded into it, because almost nothing on the dense
/// path applies: there is no source addressing to compare against the target's, so no
/// alias to recognise; no source geometry, the values buffer being `nnz` elements rather
/// than a tensor's span; and no broadcast collapse. What it does share is every decision
/// after the engine — the destination's geometry and size, the output descriptor, the
/// statistics rule, and the survey a gated cast needs.
#[allow(clippy::too_many_arguments)]
fn plan_materialisation(
    source: &TensorDescriptor,
    target: &Target,
    target_layout: &LayoutDescriptor,
    target_type: ElementType,
    work: Work,
    src_width: ElementWidth,
    dst_width: ElementWidth,
) -> Result<Planned> {
    let shape = &source.shape;
    // A materialisation writes the zero every unstored coordinate denotes, so it is the
    // one conversion that produces a value its source does not hold — and two element
    // types have no such value to produce. `float8_e8m0` has no zero at all, its `0x00`
    // being a reserved pattern `element-types.md § Float8 Variants` forbids as data; an
    // extension type's zero is not knowable outside the owner of the type (#348). Checked
    // on **both** ends, the cast being able to change which type the zero is written in.
    for ty in [source.element_type, target_type] {
        if !sparse::zero_is_known(ty) {
            return Err(Error::UnsupportedConversion {
                from: format!(
                    "layout 0x{:02X} of element type {}",
                    source.layout.tag(),
                    source.element_type
                ),
                to: format!("a dense layout of element type {target_type}"),
                reason: if matches!(ty, ElementType::Float8E8M0) {
                    "materialising a sparse tensor writes the zero every unstored \
                     coordinate denotes, and float8_e8m0 has none: it is an exponent-only \
                     scale type whose value is 2^(bits - 127), and the patterns 0x00 and \
                     0xFF are reserved — writing one would make the output a tensor a \
                     conforming reader MUST reject (element-types.md § Float8 Variants)"
                } else {
                    "materialising a sparse tensor writes the zero every unstored \
                     coordinate denotes, and `memory-layout.md § Stored Entries and nnz` \
                     states that value for integers, floats and complex numbers — not for \
                     an extension type, whose values only its owner can interpret"
                },
            });
        }
    }
    let target_side = layout_plan(target_layout, source, target_layout, dst_width)?;
    // A zero stride maps many coordinates onto one element. For a dense source that is a
    // collapse a survey can make sound, by establishing that the values repeat along the
    // axis; for a sparse one most of those coordinates are not stored at all, so the
    // question is about the zeros as much as about the entries, and the matrix defers it.
    let broadcast = sparse::broadcast_axes(target_side.strides.as_ref(), shape.dims());
    if let Some(axis) = broadcast.first() {
        return Err(Error::UnsupportedConversion {
            from: format!("layout 0x{:02X}", source.layout.tag()),
            to: format!(
                "layout 0x{:02X} broadcast along axis {axis}",
                target_layout.tag()
            ),
            reason: "a broadcast destination stores one element for several coordinates, \
                     and what makes that value-preserving is a survey establishing that \
                     the data repeats along the axis — a question this version answers for \
                     a dense source only",
        });
    }
    require_distinct(target_side.strides.as_ref(), shape.dims())?;
    let dst_geometry = destination_geometry(
        shape.dims(),
        target_side.addressing,
        dst_width,
        target_side.buffer_elements,
        target.byte_offset,
    )?;
    let dst_byte_size = dst_geometry.byte_extent();
    let dst_byte_offset = dst_geometry.byte_offset();
    // The requested alignment, or the values buffer's — floored at the format's minimum
    // whenever the destination is non-empty. A sparse source is the one case where that
    // floor is not already met: `buffer-protocol.md § Empty Buffers` exempts a zero-length
    // buffer from the 64-byte minimum, and an all-zero sparse tensor has empty buffers and
    // a *non-empty* dense output — so carrying the source's exempt alignment across would
    // publish a destination `BufferHandle::new` refuses (finding H351-03). An empty
    // destination keeps the exemption, since that is what the source declared.
    let alignment = match target.alignment {
        Some(requested) => requested,
        None if dst_byte_size == 0 => source.buffers[0].alignment(),
        None => source.buffers[0]
            .alignment()
            .max(hurray_core::MIN_BUFFER_ALIGNMENT),
    };
    let out_handle = BufferHandle::new(
        dst_byte_size,
        alignment,
        DeviceTag::Cpu,
        SyncMode::ProducerSynced,
    )?;
    // ADR-044 § 7, and the layout change is not what decides it: every statistic
    // `metadata.md` carries is a property of the tensor's logical values, which a
    // materialisation reproduces index for index — the statistics `nnz` counts non-zero
    // logical values and the implicit zeros were never among them. So an exact
    // materialisation carries the section through, and a lossy cast drops it, exactly as
    // on the dense path.
    let statistics = work.is_exact().then(|| source.statistics.clone()).flatten();
    let scatter = Scatter::plan(source, dst_geometry, work, src_width)?;
    let output = output_descriptor(
        source,
        target_layout,
        target_type,
        statistics,
        vec![out_handle],
        dst_byte_offset,
        // A materialisation's output is a plain dense tensor: a quantized sparse source is
        // refused in `Scatter::plan`, so there is no scheme to carry.
        None,
    )?;
    let ready = ReadyPlan {
        inputs: vec![source.clone()],
        outputs: vec![output],
        buffer_plans: vec![vec![BufferPlan::Produce {
            byte_size: dst_byte_size,
            alignment,
        }]],
        destinations: vec![vec![Destination {
            buffer: 0,
            byte_size: dst_byte_size,
            alignment,
        }]],
        work: Some(Traversal::Materialise(scatter)),
        parameters: Vec::new(),
    };
    // The one question a materialisation can have, and it is about the stored values: a
    // cast into a target that has no infinity, or no room for an integer. The zeros need
    // no gate of their own — every integer range contains zero and every float type this
    // format has represents `+0.0` — so a gate the stored values pass is one the whole
    // output passes.
    let questions = match ready.work.as_ref().and_then(Traversal::gate) {
        Some(Gate::NonFinite {
            nan,
            infinity,
            carrier,
            ..
        }) => vec![SurveyQuestion::NonFiniteValues {
            nan,
            infinity,
            carrier,
        }],
        Some(Gate::IntegerRange { min, max, .. }) => {
            vec![SurveyQuestion::IntegerRange { min, max }]
        }
        None => Vec::new(),
    };
    if questions.is_empty() {
        Ok(Planned::Ready(ready))
    } else {
        Ok(Planned::NeedsSurvey(SurveyPlan {
            plan: ready,
            derive: None,
            questions,
        }))
    }
}

/// Resolves a layout's addressing and buffer size, or refuses the conversion naming the
/// pair.
///
/// The order is capability-first rather than tag-first: a layout is affine, else
/// separable, else Hilbert, else not something this crate can walk. Only Hilbert is named,
/// because it is the one dense layout with neither of the two general forms.
fn layout_plan(
    layout: &LayoutDescriptor,
    source: &TensorDescriptor,
    target_layout: &LayoutDescriptor,
    width: ElementWidth,
) -> Result<LayoutSide> {
    let shape = &source.shape;
    let refuse = |reason: &'static str| Error::UnsupportedConversion {
        from: format!("layout 0x{:02X}", source.layout.tag()),
        to: format!("layout 0x{:02X}", target_layout.tag()),
        reason,
    };

    // The affine family stores exactly the span it addresses, and the geometry computes
    // that span in checked `int128` — so its size is left to the geometry rather than
    // taken from `buffer_element_count`, which would report an overflow for a stride
    // vector that is merely wider than this host can address.
    if let Some(strides) = layout.dense_element_strides(shape)? {
        return Ok(LayoutSide {
            addressing: Addressing::affine(&strides, width.scale())?,
            strides: Some(strides),
            buffer_elements: None,
        });
    }

    // Every other layout states its own buffer size, and the absence of one is the
    // sharper refusal: storage the specification does not determine can be neither
    // allocated for a destination nor bounds-checked for a source.
    let Some(buffer_elements) = layout.buffer_element_count(shape)? else {
        return Err(refuse(
            "this layout's buffer size is not determined by the specification: a sparse \
             or indirect layout sizes its buffers from the data (the sparse pass); a \
             tiled layout with strided outer or inner strides, or with a recursive tiling \
             whose tile shape does not divide its parent's, has no stated size at all \
             (tiled.md § Boundary Padding); and a Morton layout with unequal morton_bits \
             has two contradictory ones (morton.md § Buffer Size against § Morton Index \
             Computation)",
        ));
    };
    if let Some(tables) = layout.separable_axis_offsets(shape)? {
        return Ok(LayoutSide {
            addressing: Addressing::separable(tables, width.scale())?,
            strides: None,
            buffer_elements: Some(buffer_elements),
        });
    }
    if let LayoutDescriptor::Hilbert(h) = layout {
        return Ok(LayoutSide {
            addressing: Addressing::hilbert(HilbertCoder::new(h, shape)?, width.scale())?,
            strides: None,
            buffer_elements: Some(buffer_elements),
        });
    }
    Err(refuse(
        "this version converts between the dense layouts — row-major, column-major, \
         strided, tiled, Morton and Hilbert; sparse, block-paged and composite tensors \
         are converted by their own passes",
    ))
}

/// Builds the output descriptor through `hurray-core`'s own constructor, so it is valid
/// by construction and no output can be more permissive than a decoded one.
///
/// Every section but one is carried through unchanged. The exception is the statistics,
/// which the caller resolves: ADR-044 § 7 keys their propagation on the plan's fidelity,
/// carrying the section through mask and all for an exact plan — every advisory field
/// keeps exactly the truth value it had, the index-to-value mapping being preserved — and
/// dropping it where the target declares a loss.
fn output_descriptor(
    source: &TensorDescriptor,
    target_layout: &LayoutDescriptor,
    element_type: ElementType,
    statistics: Option<hurray_core::descriptor::Statistics>,
    buffers: Vec<BufferHandle>,
    byte_offset: u64,
    quantization: Option<hurray_core::QuantizationDescriptor>,
) -> Result<TensorDescriptor> {
    let mut output = TensorDescriptor::new(
        source.version_major,
        source.version_minor,
        element_type,
        source.shape.clone(),
        byte_offset,
        target_layout.clone(),
        buffers,
        quantization.map(|scheme| scheme.encode_to_vec()),
        source.shard.clone(),
        statistics,
        source.extension_type.clone(),
    )?;
    if let Some(member) = source.composite_member {
        output = output.with_composite_member(member);
    }
    Ok(output)
}

impl ReadyPlan {
    /// Runs every work item, fanning them over `rayon`'s thread pool.
    ///
    /// Byte-identical to [`ReadyPlan::run`] by construction: work items partition the
    /// output, so no two items write the same byte (ADR-044 § 6).
    ///
    /// Available with the `rayon` feature. A default build cannot spawn a thread, which
    /// is what keeps the crate callable from an async context — an async caller that wants
    /// the cores calls this inside `spawn_blocking`.
    #[cfg(feature = "rayon")]
    pub fn run_parallel(
        &self,
        inputs: &[TensorBuffers<'_>],
        outputs: &mut [TensorDestinations<'_, '_>],
    ) -> Result<RunReport> {
        use rayon::prelude::*;

        let src = self.validate_inputs(inputs)?;
        self.validate_destinations(outputs)?;
        self.write_parameters(outputs);
        let (Some(dst), Some(traversal)) = (self.data_destination(outputs), self.work.as_ref())
        else {
            return Ok(RunReport::default());
        };
        let shared = crate::parallel::SharedDestination::new(dst);
        let reports = (0..self.work_item_count())
            .into_par_iter()
            .map(|item| {
                let mut writer = shared;
                traversal.run_items(src, &mut writer, item..item + 1)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(reports
            .into_iter()
            .fold(RunReport::default(), RunReport::combine))
    }
}
