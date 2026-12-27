//! # hurray-transcode
//!
//! Representation conversion for the hurray tensor interchange format: the crate that
//! converts a tensor's **representation** and nothing else.
//!
//! ## What belongs here
//!
//! One rule decides membership, and it is the rule a future addition is measured against:
//!
//! > An operation belongs in this crate **iff** it changes only the tensor's
//! > representation, never its logical value — the mapping from index to value is
//! > preserved exactly, or with a precision loss the **target representation itself
//! > declares** — and the conversion is fully determined by the source and target
//! > descriptors.
//!
//! "Logical value" means the value *the format defines*: the element stored at an index
//! for a dense tensor, the dequantization arithmetic's result for a quantized one, the
//! `CombineOp` combination for an overlay composite. So this is not a compute library and
//! cannot become one: a matmul changes the value, `arange` has no source descriptor, and
//! a reshape moves no byte and is therefore a descriptor change rather than a conversion.
//!
//! The decided surface is [ADR-044]; which conversions this version actually performs is
//! the [conversion matrix].
//!
//! ## Three shapes
//!
//! | Shape | Reads | Produces |
//! |---|---|---|
//! | **plan** ([`plan`]) | descriptors only | an output descriptor, output buffer handles, and a partition of the work |
//! | **survey** ([`SurveyPlan::survey`]) | payload bytes | facts; never a tensor |
//! | **run** ([`ReadyPlan::run`]) | payload bytes | payload bytes |
//!
//! The caller allocates every destination, and a plan publishes the sizes before any byte
//! moves — so a conversion whose output would be too large can be refused against a
//! budget rather than discovered.
//!
//! ## What this version converts
//!
//! Between any two **dense** layouts: row-major, column-major and strided, whose
//! addressing is affine; tiled and Morton, whose addressing is separable but not linear;
//! and Hilbert, which is neither. The two
//! degenerate strides `docs/spec/layouts/strided.md` mandates support for are included —
//! a **negative** stride (a reversed axis) and a **zero** stride (a broadcast).
//! Materialising a broadcast is a plain conversion; collapsing a repeated axis back into
//! one is admissible only if the data repeats, so it is reached through a survey that can
//! refuse.
//!
//! Every element type moves, **packed types included** — `bool`, `int2`/`uint2`,
//! `int4`/`uint4`/`float4_e2m1`, the two 6-bit floats, and extension types declaring a
//! packed width. A packed element is a bit field rather than a byte range, so the engine
//! addresses **bits** instead of bytes and moves one element at a time; the encoding is
//! carried through exactly, and the unused tail bits of the last packing group are cleared
//! as `element-types.md` requires. A conversion that *produces* a packed destination is a
//! single work item, because two elements can share a byte and the invariant behind
//! parallel execution is that no two items write one byte.
//!
//! The padded layouts bring one property the affine family does not have: a tiled buffer
//! holds whole tiles and a Morton buffer a whole power-of-two cube, so a destination is
//! **larger than the tensor**. The plan publishes that size, and the run leaves the
//! padding exactly as the caller allocated it — the specification leaves those values
//! undefined and forbids a reader from addressing them.
//!
//! A target also states **where the output goes**, independently of its layout: a buffer
//! [`alignment`](Target::alignment) and the tensor's [`byte_offset`](Target::byte_offset)
//! within that buffer. Both are re-placement rather than reinterpretation — every element
//! keeps its layout position and its exact encoding, at a different address — so a request
//! the source already satisfies is answered by aliasing its buffer and moving nothing, and
//! anything else is a copy into a destination the caller allocates at the published
//! alignment. That is what packs several tensors into one buffer at chosen offsets, rebases
//! a tensor to offset 0, and promotes a 64-byte buffer to the page alignment a GPU or an
//! RDMA transport wants.
//!
//! What re-placement preserves is the **elements**, which is not quite the same as the
//! bytes: a destination's bytes that belong to no element are not carried across. The
//! unused tail bits of a packed tensor's final group are cleared rather than copied, and a
//! padded layout's padding keeps whatever the caller allocated. A tensor that fills whole
//! bytes and whole packing groups in an unpadded layout *is* byte-identical, but a
//! conversion is not the way to reproduce a buffer's checksum.
//!
//! The **element type** converts too, within the floating-point family: `float64`,
//! `float32`, `bfloat16`, `float16`, the two `float8` data types and the three sub-byte
//! floats, in every direction — and `complex64` to `complex128` and back, which is the
//! component type's conversion applied to the real and imaginary parts. This is the first
//! conversion that reads bytes as *values* rather than moving them, so the arithmetic is
//! pinned rather than left to the host: `element-types.md § Conversion Arithmetic` fixes
//! round-to-nearest-ties-to-even, overflow decided **after** rounding, subnormals never
//! flushed, signed zero preserved, and a NaN reduced to the target's canonical quiet NaN
//! with its payload *and its sign* dropped. Two of those are not what a hardware cast
//! does, which is why the conversion is written out rather than delegated.
//!
//! A cast whose target lacks a value the source can hold is **survey-gated** rather than
//! lossy. `float8_e4m3` has a NaN and no infinity; `float4_e2m1` and the two `float6`
//! formats have neither. Clamping an infinity to the largest finite magnitude would
//! substitute a value the target never declared — a loss belonging to the conversion
//! rather than to the representation — so the survey establishes that the data carries
//! none, and refuses otherwise. A conversion *between* two formats that have neither
//! needs no survey at all.
//!
//! The **integer** types cast too — `int8` through `int64`, `uint8` through `uint64`, the
//! packed `int4`, `uint4`, `int2` and `uint2`, and `bool` into any of them — and they are
//! gated by a different question. A float target declares what it does with a value it
//! cannot hold; an integer type declares nothing of the kind, so neither wrapping nor
//! saturating is the target's own and § Overflow requires the conversion to be
//! **refused** instead. Which means an integer conversion is exact or it does not happen:
//! unconditionally where the target's range contains the source type's entire range —
//! which the bit width does not decide, `uint8` → `int8` being narrower by range at equal
//! width — and otherwise once a survey has established that the values fit. An integer
//! into a float needs no survey at all, an integer source being unable to carry a NaN or
//! an infinity, and its loss is the target's own rounding.
//!
//! A cast composes with everything above: one pass converts the element type, the layout
//! and the placement together, and `float32` → `float4_e2m1` writes a packed destination
//! whose unused tail bits are cleared like any other.
//!
//! A **quantized** tensor converts the same way, by asking for a float element type — all
//! five schemes: per-tensor, per-channel and per-block affine, NF4 and MXFP. Its
//! `type_tag` is its *storage* type and its logical value is what the scheme's
//! dequantization formula computes, so a float target on one is a **dequantization**, and
//! reading the stored integer as a number would drop the scale and change the value. Each
//! formula is pinned where the specification pins it: the difference in exact integer
//! arithmetic, the multiply in `float32`, and a `float64` target *widening* that `float32`
//! result rather than recomputing the multiplication — which would be more accurate, and a
//! different answer from every other implementation. A narrower float target is that value
//! and then a cast, so `float32` and `float64` are the only exact destinations.
//!
//! What a dequantization reads beyond the data is the scheme's own parameter buffers,
//! which arrive in the same buffer table. Whether they hold values their scheme permits —
//! a scale that is neither zero nor infinite, a zero point inside the storage type's
//! range, no reserved `float8_e8m0` pattern — is a question about *data*, so it is a
//! **survey**, asked once for every scheme that keeps its parameters in buffers, which is
//! every scheme but per-tensor affine. A failure there is **invalid data** rather than a
//! refusal: nothing is wrong with the request, and the remedy is a repair. What every run
//! still checks is that each array fits its buffer, which is what bounds the reads.
//!
//! The second question is the cast's, asked of the values the formula produces — an affine
//! multiply can overflow to an infinity and MXFP's storage can hold a NaN, while NF4's
//! grid produces neither — so only a target lacking one of those values raises it.
//!
//! Moving a quantized tensor *as it stands*, and the exact scheme promotions a consumer
//! that implements one scheme needs, are the quantized-to-quantized pass's business and
//! are refused by name — as is requantization asked for as one conversion, whose route is
//! to dequantize to a float type and quantize that.
//!
//! A **partial trailing block** converts in both directions for the two schemes that permit
//! one. `per-block-affine.md § Partial Trailing Blocks` is what settles it, and what it
//! costs is nothing: a block groups logical indices and imposes no storage arrangement of
//! its own, so every element's address comes from the layout exactly as for an unquantized
//! tensor. MXFP permits no partial block and rejects such a descriptor, which is its own
//! validity rule rather than this crate's.
//!
//! The **reverse direction** is here too: a float tensor encoded as the quanta a scheme's
//! parameters scale, for the same five schemes. It is not the mirror image of the above.
//! A dequantization has one answer; a quantization has a *family* of them, since any scale
//! and zero point produce a conforming tensor. The specification draws the line between
//! the two halves: `quantization.md § Quantization Arithmetic`, and the § Quantization
//! Formula of `quantization/nf4.md` and `quantization/mxfp.md`, pin the mapping *given*
//! the parameters — the zero point added after the rounding, the division in `float32`
//! with a wider source narrowed to it first, NF4's nearest grid entry with ties to the
//! even code, an MXFP overflow saturating rather than becoming an infinity — while
//! § Parameter Derivation leaves the choice of parameters to the writer. Those sections
//! landed with [#335](https://github.com/pgillet/hurray/issues/335) and state what
//! ADR-044 § 15 had pinned meanwhile. One rule moved in the process: a **zero-signed
//! source** now takes the NF4 code whose product is that same zero where one exists —
//! code 6 rather than code 7 under a zero scale of the opposite sign, and under any scale
//! small enough that code 6's product underflows to `-0.0` — instead of dropping a sign
//! those parameters can represent exactly.
//!
//! **Where the parameters come from decides what clipping means**, which is why there are
//! two constructors and no flag.
//! [`Target::quantization`] *derives* them from a survey of the data, and clipping then
//! cannot occur: the scale covers the surveyed range by construction, verified in the
//! arithmetic that will run rather than argued about in the reals — rounded away from
//! zero, both endpoints quantized through the run's own `float32` division, and widened by
//! an ulp until neither leaves the storage range.
//! [`Target::quantization_with_parameters`] takes the caller's, a value outside their range
//! **saturates**, and the run reports how many elements were clamped
//! ([`RunReport::saturated_elements`]). A caller that chose a percentile range chose its
//! clipping; what is refused is clipping nobody can observe.
//!
//! Deriving the parameters makes the survey *produce* the plan rather than approve one.
//! For a derived **per-tensor affine** target that reaches the output descriptor itself —
//! its scale and zero point are descriptor fields rather than buffer contents — so
//! [`SurveyPlan::outputs`] is `None` until the survey has run, rather than publishing one
//! with a made-up scale a caller could not tell from a real one. The destinations are
//! published either way, a slot count being a function of the shape.
//!
//! A quantized output is also this crate's first **multi-buffer destination**: the scales
//! take buffer 1 of the output's table and an explicit zero-point array takes buffer 2, at
//! the indices `quantization.md § Buffer Table Placement Rules` fixes and as the distinct
//! entries rule 3 says writers should prefer. The run fills all of them.
//!
//! Four layout variants are refused because the specification does not determine their
//! buffer size: a tiled layout with strided outer or inner strides, a recursive tiling
//! whose tile shape does not divide its parent's, and a Morton layout with unequal
//! `morton_bits`, where `morton.md`'s index formula and its buffer-size formula
//! contradict each other.
//!
//! Float-to-integer never will be here: a float rounded into an integer without a scale
//! is quantization with a scale of 1, and the scale, the rounding and the zero point all
//! belong to `quantization.md`. An integer **into** `bool` is refused for a different
//! kind of reason — this crate's policy rather than the representations disagreeing.
//! `false` is the value 0 and `true` is the value 1, so an integer tensor holding only
//! those *is* logically equal to the corresponding `bool` tensor and the specification
//! governs the conversion conditionally; but `bool`'s domain holds two values, so one
//! element outside `{0, 1}` leaves the tensor with no `bool` form at all, and surveying
//! for that would charge a pass over the data to learn what the caller already knows.
//! `bool` into a float is **governed** — false is `+0.0` and true is `+1.0`, exact in
//! every floating-point data type and admissible with no survey — and this crate does not
//! offer it yet ([#337](https://github.com/pgillet/hurray/issues/337)). A float into
//! `bool` is refused as absent: no row of § Conversion Arithmetic governs it.
//! `float8_e8m0` is refused as a data type — it is a power-of-two scale with no zero and
//! no negative value — and `float128` for want of portable arithmetic.
//!
//! A **sparse** tensor — COO, CSR, CSC or CSF — is *materialised* into any of the dense
//! layouts, and that conversion is the one whose traversal differs. A sparse layout is not
//! a function from index to address: it enumerates stored entries, each carrying the index
//! it belongs to, so walking the output cover and asking the source for each element would
//! turn a conversion into a search per element. The entries are therefore read in storage
//! order and scattered at the coordinate each carries, over a **fill** of the zero that
//! every unstored coordinate denotes (`memory-layout.md § Stored Entries and nnz`). What
//! comes out is a complete dense tensor rather than a scatter over whatever the
//! destination held, and a stored zero is written like any other entry — a materialisation
//! elides nothing, so a stored `-0.0` stays negative while the unstored coordinates are
//! positive zeros.
//!
//! Its index structures are the first bytes this crate reads that no descriptor describes,
//! and they are validated **as they are read**: a coordinate outside the shape, a
//! duplicate, an order a COO descriptor claims and does not have, a pointer array or a CSF
//! tree that contradicts the declared `nnz`. Each is *invalid data* rather than a refusal —
//! the remedy is a repair — and the check on every coordinate is what keeps the scatter
//! inside its destination whatever the index buffers hold. One family of buffers cannot be
//! sized at plan time at all: a CSF interior level's `pos` array is as long as the level
//! above it has nodes, a count living in another buffer, so those reads are bounded one at
//! a time.
//!
//! Everything else — the sparse directions that *produce* a sparse tensor, the quantized-
//! to-quantized promotions, sharding, composites, byte order and device staging — is in
//! the crate's scope and not implemented yet. Each is refused by name rather than silently
//! mishandled.
//!
//! ## Example
//!
//! Converting a row-major tensor to column-major:
//!
//! ```
//! use hurray_core::{
//!     BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode,
//!     MIN_BUFFER_ALIGNMENT, descriptor::TensorDescriptor,
//! };
//! use hurray_transcode::{plan, AlignedDestination, Planned, Target};
//!
//! // A 2×3 uint8 tensor holding 1..=6 in row-major order.
//! let data: Vec<u8> = vec![1, 2, 3, 4, 5, 6];
//! let shape = Shape::new(vec![2, 3]).unwrap();
//! let handle = BufferHandle::new(
//!     6, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced,
//! ).unwrap();
//! let source = TensorDescriptor::new(
//!     1, 0, ElementType::Uint8, shape, 0, LayoutDescriptor::RowMajor, vec![handle],
//!     None, None, None, None,
//! ).unwrap();
//!
//! let Planned::Ready(ready) = plan(&source, &Target::layout(LayoutDescriptor::ColMajor))?
//! else { panic!("a layout permutation needs no survey") };
//!
//! // The plan says how much memory to allocate, and at what alignment, before
//! // anything is converted.
//! let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
//! let report = ready.run(&[&[&data]], &mut [&mut [out.as_mut_slice()]])?;
//!
//! assert_eq!(report.elements_written(), 6);
//! assert_eq!(out.as_slice(), &[1, 4, 2, 5, 3, 6]); // column-major order
//! # Ok::<(), hurray_transcode::Error>(())
//! ```
//!
//! ## Feature flags
//!
//! | Feature | Effect |
//! |---------|--------|
//! | `rayon` | Adds [`ReadyPlan::run_parallel`], which fans a plan's work items over `rayon`'s thread pool. Off by default: a default build cannot spawn a thread, so it stays callable from an async context. |
//!
//! [ADR-044]: https://github.com/pgillet/hurray/blob/main/docs/adr/ADR-044-hurray-transcode-crate.md
//! [conversion matrix]: https://github.com/pgillet/hurray/blob/main/docs/impl/transcode-matrix.md

// The modules are private and everything public is re-exported at the root: the crate's
// surface is one function and a handful of types, so a flat root is the better API — and
// `plan` can then be the function it should be, rather than a module shadowing it.
mod aligned;
mod cast;
mod dequant;
mod dest;
mod error;
mod packed;
#[cfg(feature = "rayon")]
mod parallel;
mod plan;
mod quant;
mod remap;
mod scheme;
mod slots;
mod sparse;
mod width;

pub use aligned::AlignedDestination;
pub use error::{Error, Exhausted, Result};
pub use plan::{
    plan, BufferPlan, Destination, Planned, ReadyPlan, RunReport, SurveyPlan, SurveyQuestion,
    Target, TensorBuffers, TensorDestinations,
};
pub use quant::{Parameters, QuantizationScheme};
