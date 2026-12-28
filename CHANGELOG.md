# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions
follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html). All crates in the
workspace share one version and are released together.

> **Pre-1.0 note:** while the version is `0.x`, the format and APIs may change between
> releases without a compatibility guarantee. A breaking change bumps the **minor** version
> (`0.x` convention). The `1.x` backward/forward-compatibility contract begins at `1.0.0`
> (see [`versioning`](docs/spec/versioning.md)).

## [Unreleased]

### Added

- **`hurray-transcode`: materialising a sparse tensor**
  ([#272](https://github.com/pgillet/hurray/issues/272), ADR-044 § 14). A COO, CSR, CSC or
  CSF tensor converts into any dense layout, composing with an element cast and a placement
  in the same pass — so a pruned CSR matrix becomes a dense `float64` column-major tensor at
  page alignment in one traversal.

  This is the first conversion whose **traversal** differs rather than its leaf. A sparse
  layout is not a function from index to address: it enumerates stored entries, each
  carrying the index it belongs to, so the dense engine's loop over the output cover would
  need a search per element. The entries are read in storage order and scattered at the
  coordinate each carries, over a **fill** of the zero that every unstored coordinate
  denotes (`memory-layout.md § Stored Entries and nnz`). The output is therefore a complete
  dense tensor rather than a scatter over whatever the destination held, and
  `RunReport::elements_written` reports the dense element count, each element once.

  A stored zero is written like any other entry, which `nnz` counting **stored entries**
  requires: a materialisation elides nothing, so a stored `-0.0` arrives as a negative zero
  while the unstored coordinates are positive ones — two values `data-model.md` makes
  distinct.

  The index structures are the first bytes this crate reads that no descriptor describes,
  and they are validated **as they are read**: a coordinate outside the shape
  (`Error::SparseCoordinateOutOfBounds`), a duplicate (`Error::DuplicateSparseCoordinate`),
  a COO list claiming an order it does not have (`Error::SparseEntriesOutOfOrder`), and a
  pointer array or CSF tree contradicting the declared `nnz`
  (`Error::SparseStructureInvalid`). Each says the input needs a repair rather than a
  different target, and the check on every coordinate *before* an address is formed from it
  is what keeps a scatter inside its destination whatever the index buffers hold. One family
  of buffers cannot be sized at plan time at all — a CSF interior level's `pos` array is as
  long as the level above it has nodes, a count living in another buffer — so those reads
  are bounded one at a time and report `Error::SourceBufferTooSmall` during the run.

  A duplicate coordinate is refused whatever the ordering, and what that costs depends on
  the layout: a sorted COO list, a CSR slice and a CSF parent's siblings each reveal a
  repeat through the comparison their own ordering already needs, while an unsorted COO
  list is remembered — one `uint64` pair per entry, sorted at the end, which is `nnz × 16`
  bytes and an `O(nnz log nnz)` pass, proportional to the entries rather than to the output.

  A caller that needs **all-or-nothing** has `ReadyPlan::validate_data`, new with this
  conversion: it makes exactly the checks the run makes, over the same enumeration, and
  touches no destination — so an input can be rejected before anything is allocated. A run
  is not all-or-nothing by design (ADR-044 § 13), and after a failed one the plan and the
  destination allocation both stay usable: repair the input and run again, with no
  re-planning and no reallocation.

  Refused rather than approximated: a `float8_e8m0` sparse tensor, a type that has **no
  zero** at all — it is an exponent-only scale whose `0x00` is a reserved pattern
  `element-types.md § Float8 Variants` forbids as data, so a fill would produce a tensor no
  conforming reader may accept; an extension-typed one, whose zero no consumer outside the
  type's owner knows ([#348](https://github.com/pgillet/hurray/issues/348)); a quantized
  sparse tensor, whose scheme selects parameters by a coordinate a sparse layout keeps in
  its index structures; and a broadcast destination, whose soundness needs a survey over
  values most of which are not stored. Moving a `float8_e8m0` or extension-typed tensor
  between *dense* layouts stays supported — that writes no value its source did not hold.
  Dense → sparse and sparse → sparse remain deferred.

  Two descriptor-level checks ride along, both of them things `hurray-core` accepts and
  should not ([#349](https://github.com/pgillet/hurray/issues/349),
  [#350](https://github.com/pgillet/hurray/issues/350)): a sparse layout's **exact** buffer
  count, where core enforces only the minimum, and a logically empty tensor's values buffer
  sized exactly, which `data-model.md § Empty Tensors` requires and which a lower bound
  cannot express. The count is checked **before** buffer 0 is read, so an empty buffer table
  is an `Error::InputBufferCount` rather than a panic, and a buffer that is too *large* for
  an exact requirement reports `Error::SourceBufferOversize` rather than being announced as
  too small.

  The duplicate-detection scratch is **host-bounded and fallibly reserved**: an entry count
  that fits a `usize` says nothing about whether sixteen bytes per entry fit the allocator,
  and `2^27` entries on a 32-bit host is 2 GiB against a ceiling of `isize::MAX`. The size is
  computed in `uint128`, checked against the host, and reserved with `try_reserve_exact`, so
  the three failures are three errors — `BeyondHostLimit` twice and `AllocationFailed` once —
  and none of them a panic. It is reserved before the destination is filled, so a failure
  that has nothing to do with the caller's data leaves the destination untouched.

- **`hurray-transcode`: quantization, for all five schemes**
  ([#272](https://github.com/pgillet/hurray/issues/272), ADR-044 §§ 8, 9, 15). The
  direction back: a float tensor encoded as the quanta a scheme's parameters scale —
  per-tensor, per-channel and per-block affine, NF4 and MXFP — composing with the layout,
  the placement and a packed destination in one pass, so `float32` row-major becomes
  per-block `uint4` column-major at page alignment in a single traversal.

  **Where the parameters come from decides what clipping means**, which is why there are
  two constructors and no flag. `Target::quantization(scheme)` derives them from a survey
  of the data and cannot clip: the scale is rounded away from zero, the zero point is
  placed from the *quantized* low endpoint, and both endpoints are then quantized through
  the run's own `float32` division and the scale widened by an ulp until neither leaves the
  storage range. `Target::quantization_with_parameters(scheme, parameters)` takes the
  caller's calibration — a percentile range clips outliers deliberately — saturates a value
  outside it, and reports how many elements were clamped through the new
  `RunReport::saturated_elements`. Mapping *to* an endpoint is not saturation: a value that
  quantizes to exactly `127` has been represented, not clipped.

  Deriving the parameters makes the survey **produce** the plan rather than approve one,
  which is new. For a derived per-tensor affine target that reaches the output descriptor
  itself — its scale and zero point are descriptor fields rather than buffer contents — so
  `SurveyPlan::outputs` now returns an `Option` and is `None` until that survey has run,
  rather than publishing a descriptor with a made-up scale a caller could not tell from a
  real one. Every other scheme's descriptor is determined by the shape and the request;
  `SurveyPlan::destinations` publishes the sizes either way.

  It is also the crate's first **multi-buffer output**: the scales take buffer 1 of the
  output's table and an explicit zero-point array buffer 2, at the indices
  `quantization.md § Buffer Table Placement Rules` fixes and as the distinct entries rule 3
  prefers. The run fills all of them.

  Four rounds of independent adversarial review were corrected before this landed. The fourth
  found a defect the third round's own correction introduced: the shared derived-plan verifier
  built an owning quantizer **per parameter slot**, deep-cloning every parameter array each
  time and making verification quadratic in the slot count — 256 GiB of cumulative copying for
  a 4096×4096 NF4 weight matrix, which is the workload per-block quantization exists for. The
  scalar encoding is now a free function of what the arithmetic actually needs, so the run and
  the verifier share it without either owning a parameter array.

  Three rounds preceded that. The third
  round found the same defect *shape* as the first two: an invariant stated for a family,
  enforced in the path that prompted it, absent from the others — round 2's "a derived plan
  does not denote an infinity" was enforced for affine and not for MXFP, which published
  `f32::MAX` as a tensor denoting `+inf` with no saturation reported. The guarantee is now
  checked **once, after derivation, outside the per-scheme branches**, through the run's own
  arithmetic and a single shared implementation of each scheme's dequantization formula; a
  scheme added later is covered by construction. The round also aligned the parameter survey
  with the narrowed arithmetic carrier — the previous round's own rule, applied to the gate
  and not to the range accumulator — and distinguished a bounded search's exhaustion from a
  scale the type genuinely cannot store.

  Two rounds of independent adversarial review preceded that. The second
  round's blocking defect was the same shape as the first round's: **a survey must establish
  its facts about the values the arithmetic will use, not the values the buffer holds.** The
  non-finite gate decoded the source's own element type, so a `float64` value of `1e40` was
  finite where the gate read it and an infinity where the encoder divided by it — and the
  narrowing ADR-044 § 15 prescribes happens between them. The survey now tests the narrowed
  value, for every scheme and whichever side supplied the parameters. That round also found
  that the previous round's rule — a bounded search must refuse rather than return its last
  candidate — had been applied to the affine derivation and not to MXFP's, which published a
  derived plan that saturated every element of its block; that derivation is now fallible. A
  derived plan additionally never denotes an infinity, and the broadcast refusal no longer
  rejects a single-block collapse, where no parameter slot varies.

  Ten findings from the first round were corrected before that,
  seven of them P1 correctness defects. Four shared one cause, now a rule: **the parameters
  the encoder divides by must be the parameters the descriptor publishes.** A scale is
  canonicalised into its scheme's own `scale_type_tag` before any element is quantized, a
  derived one is rounded outward *in that type*, and a range needing a scale the type cannot
  hold is refused. Supplied parameters are validated at plan time against that stored form —
  a zero or non-finite scale, a negative NF4 magnitude, a zero point outside the storage
  range and a reserved `float8_e8m0` byte were all previously published. Saturation is now
  what the encoder reports rather than what the result looks like, since § Overflow clamps a
  finite overflow to the largest finite magnitude and "the result is finite" is true of a
  clipped value too. An indexed quantization into a **broadcast** destination is refused
  where the collapsed axis selects the scheme's parameters: equal source values no longer
  imply equal encodings once a scale is chosen per slot.

  The **forward arithmetic is the format's**, as of the same release:
  `quantization.md § Quantization Arithmetic` and the § Quantization Formula of `nf4.md`
  and `mxfp.md` state `clamp(rne(x / s) + z, q_min, q_max)` with the zero point added
  *after* the rounding, the division in `float32` with a wider source narrowed to it first,
  NF4's nearest grid entry with ties to the **even code**, and an MXFP overflow saturating
  rather than becoming an infinity — the rules this crate had pinned in ADR-044 § 15 while
  [#335](https://github.com/pgillet/hurray/issues/335) was open — adopted unchanged except
  for NF4's zero-signed sources, which the review of that landing corrected (see
  § Changed). A derived scale is never taken from the
  descriptor's advisory statistics, which `metadata.md` forbids relying on for correctness
  and which would clip without a symptom (ADR-044 § 8).

- **`hurray-transcode`: dequantization, for all five quantization schemes**
  ([#272](https://github.com/pgillet/hurray/issues/272), ADR-044 §§ 7, 15,
  `quantization.md`). A quantized tensor converts to the float values it stands for:
  per-tensor, per-channel and per-block affine, NF4 and MXFP, into `float32`, `float64`,
  or — by composition with the element cast — any narrower float. It composes with the
  layout and the placement like every other conversion, so one pass can dequantize an NF4
  weight matrix into column-major `float32` at page alignment.

  There is no `dequantize` call: a float `Target::element_type(…)` on a quantized source
  *is* the dequantization. A quantized tensor's `type_tag` is its **storage** type while
  its logical value is what the scheme's formula computes, so a cast of the stored integer
  would drop the scale and change the value — the new internal `Work` sum type makes
  choosing both unrepresentable rather than merely wrong.

  The arithmetic is each scheme's own § Dequantization Formula, pinned rather than left to
  the host: the difference in exact integer arithmetic, the multiply in `float32`, and a
  `float64` target **widening that `float32` result** instead of recomputing the
  multiplication at a higher precision — which would be more accurate, and a different
  answer from every other implementation (ADR-044 § 15). So `float32` and `float64` are
  the exact destinations and carry the source's statistics section; a narrower target
  rounds and drops it.

  Which conversions ask the data first follows from the arithmetic: an affine multiply can
  overflow to an infinity, MXFP's storage can hold a NaN, and NF4's grid — bounded by
  `[-1, 1]` times a finite scale — can produce neither, so NF4 reaches `float4_e2m1` with
  no survey at all while an MXFP8 tensor into a `float6` is gated on both values.

  A scheme's parameter buffers travel in the tensor's own buffer table and a run is handed
  all of them. Whether they hold values their scheme permits is a question about data, so
  it is a **survey** — the new `SurveyQuestion::QuantizationParameters`, asked by every
  scheme that keeps its parameters in buffers, which is every one but per-tensor affine. A
  scale that is zero or not finite, a zero point outside the storage type's range or a
  reserved `float8_e8m0` pattern is **invalid data** through the new
  `Error::InvalidQuantizationParameter`: nothing is wrong with the request, and the remedy
  is a repair. Paid once rather than per run — a caller driving the work items itself would
  otherwise re-read every scale for every item, which grows with the tensor — while every
  run still checks the cheap half, that each array fits its buffer. A parameter buffer
  whose *declared* size is not the one its scheme states is refused at plan time through
  the new `Error::ParameterBufferSize`, and one whose span this host cannot address through
  `Error::BeyondHostLimit`. NF4 is the one scheme for which a zero scale is valid, being a
  block's absolute maximum. The scale and zero-point arrays sharing one buffer entry is
  supported, and a per-block affine scale may be `float16` or `bfloat16`, widened
  losslessly before the multiplication.

  One shortcut in the broadcast machinery had to go with it. Collapsing an axis the source
  *also* broadcasts needed no survey, on the ground that one stored element is one value —
  true where an element's value is a function of that element alone, and false for a
  dequantization whose parameters are indexed: a per-channel source with strides `[0, 1]`,
  quanta `[1, 2]` and scales `[1.0, 10.0]` denotes `[[1.0, 2.0], [10.0, 20.0]]`, and the
  shortcut published `[[1.0, 2.0], [1.0, 2.0]]`. Such an axis is now surveyed like any
  other, and the repetition question is asked of the **values**.

  Three specification questions came out of implementing it, each raised rather than
  decided: where a per-block affine or NF4 **partial trailing block**'s mandatory padding
  sits, which no layout descriptor can address
  ([#318](https://github.com/pgillet/hurray/issues/318)) — such a tensor is refused by
  name, while a quantized axis that divides into whole blocks converts; that the affine
  formula's `int32` subtraction **overflows** for `int32` and `uint32` storage
  ([#319](https://github.com/pgillet/hurray/issues/319)), which the crate computes exactly
  instead; and that a shared parameter buffer entry cannot satisfy its own "both arrays
  start at byte offset 0" ([#320](https://github.com/pgillet/hurray/issues/320)).

  `hurray-core` gains `Mxfp::scale_value(byte)`, the shared exponent's own encoding —
  `2^(e - 127)`, assembled as a bit pattern and therefore exact on every host. It belongs
  there rather than in the conversion loop for the reason `rust-reference.md` gives: a
  second implementation of the format's arithmetic living beside the first is the failure
  that rule prevents.

  [Dequantizing a Tensor](docs/cookbook/dequantizing-tensors.md),
  `cargo run --example dequantization -p hurray-transcode`, and the
  [conversion matrix](docs/impl/transcode-matrix.md).

- **`hurray-transcode`: integer element-type conversion**
  ([#272](https://github.com/pgillet/hurray/issues/272),
  `element-types.md § Conversion Arithmetic`, § Overflow). `Target::element_type(…)` now
  reaches the integer family: `int8` through `int64`, `uint8` through `uint64`, the packed
  `int4`, `uint4`, `int2` and `uint2`, `bool` into any of them, and any of them into a
  floating-point type. It composes with the layout and the placement like any other cast.

  An integer conversion is **exact or refused, never wrapped and never saturated**. An
  integer type declares no out-of-range behaviour of its own, so either choice would be a
  loss belonging to the conversion rather than to the target, and the specification
  requires a refusal instead. That splits integer targets by **range**, not by bit width:
  where the target's range contains the source type's entire range (`int8` → `int32`,
  `uint8` → `int16`, `int4` → `int8`) the plan is `Ready` and exact; where it does not
  (`int32` → `int8`, and `uint8` → `int8`, which is narrower by range at equal width) the
  plan is `NeedsSurvey` with the new `SurveyQuestion::IntegerRange { min, max }`, and the
  survey refuses with the new `Error::IntegerOutOfRange`, naming the offending **value**
  as well as its index — which value overflowed being what says how wide a target would
  hold the data.

  `bool` to an integer is exact at every width (false 0, true 1, read as the LSB-first bit
  field `element-types.md § Boolean Type` defines). An integer into a float is never
  gated, an integer source being unable to carry a NaN or an infinity, and its loss is the
  target's own rounding: exact below `2^(p+1)` for a target with `p` significand bits, and
  a magnitude past the target's range overflows exactly as a float source's would. The
  integer path does **not** route through the `float64` carrier — `int64` and `uint64`
  reach magnitudes needing 64 significand bits, so a carrier would round before the target
  did — and instead rounds the exact integer onto the target's grid once.

  Unlike a narrowing float cast, an integer cast **keeps the statistics section** even
  when it narrows (ADR-044 § 7): a conversion that narrows either reproduced every value
  or was refused, so the carried facts stay true.

  Refused, each naming its reason: `float` → integer (quantization with a scale of 1,
  whose scale, rounding and zero point belong to `quantization.md`); an integer → `bool`,
  which this crate declines as policy rather than as a disagreement between the
  representations; reinterpreting a signed integer's bits as unsigned at the same width
  (`-1` and `255` are not the same number); and an integer paired with a complex type.
  float → `bool` is refused for a different reason again: no row of
  `element-types.md § Conversion Arithmetic` governs it. `bool` → float was refused on that
  same ground and is now governed by a row of its own
  ([#313](https://github.com/pgillet/hurray/issues/313)), with
  [#337](https://github.com/pgillet/hurray/issues/337) to offer it.

  [Casting a Tensor's Element Type](docs/cookbook/casting-element-types.md) and
  `cargo run --example element_casts -p hurray-transcode` both cover the integer half.

- **`hurray-transcode`: element-type conversion across the floating-point family**
  ([#272](https://github.com/pgillet/hurray/issues/272), ADR-044 § 15,
  `element-types.md § Conversion Arithmetic`). `Target::element_type(…)` — and
  `with_element_type(…)` beside the layout and placement builders — converts a tensor's
  element type between any two of `float64`, `float32`, `bfloat16`, `float16`,
  `float8_e5m2`, `float8_e4m3`, `float4_e2m1`, `float6_e2m3` and `float6_e3m2`, and
  `complex64` ↔ `complex128`, which is the component type's conversion applied to the real
  and imaginary parts. It composes with everything already there: one pass converts the
  element type, the layout and the placement together, with no intermediate buffer, and a
  `float32` → `float4_e2m1` conversion writes a packed destination whose unused tail bits
  are cleared like any other.

  This is the first conversion that reads payload bytes as **values** rather than moving
  them, so the arithmetic is part of the contract rather than the host's business. Two of
  the specification's rules are *not* what an ordinary hardware cast does, and both are
  implemented as written: a NaN becomes the target's canonical quiet NaN with its payload
  **and its sign** dropped, and **overflow is decided after rounding** against
  `2^(emax+1)` rather than against the largest finite value — so converting to `float16`,
  65519 rounds to 65504 while 65520 reaches infinity. Rounding is round-to-nearest with
  ties to even, subnormals are never flushed, and signed zero is preserved, including a
  negative value that rounds to zero. Every conversion goes through a `float64` carrier,
  which rounds exactly once: a `float32` intermediate would round twice, and a double
  rounding is observably different.

  A target that lacks a value the source can hold makes the conversion **survey-gated**
  rather than lossy. `float8_e4m3` has a NaN and no infinity; `float4_e2m1` and the two
  `float6` formats have neither. Clamping an infinity to the largest finite magnitude would
  substitute a value the target never declared — a loss belonging to the conversion rather
  than to the representation — so `plan` returns `NeedsSurvey`, and the survey refuses with
  the new `Error::NonFiniteNotRepresentable`, naming what it found and the first index
  holding it. A conversion between two formats that have neither needs no survey at all.
  A *finite* value above the target's largest still saturates, that being the clamping
  `element-types.md` already mandates.

  Statistics now follow the plan's fidelity rather than being carried unconditionally
  (ADR-044 § 7): an exact cast keeps the section mask and all, and a narrowing one drops
  it, because a small value rounding to zero changes `nnz`, an overflow sets `has_inf`,
  and the range and the moments all shift.

  Refused, each naming its reason: `float8_e8m0`, a power-of-two scale type representing
  neither zero nor any negative value; `float128`, for want of portable 128-bit float
  arithmetic ([#310](https://github.com/pgillet/hurray/issues/310)); a complex type paired
  with a real one; and any cast of an extension-typed tensor, whose descriptor sizes a
  buffer without interpreting a value.

  New cookbook page: [Casting a Tensor's Element Type](docs/cookbook/casting-element-types.md),
  with `cargo run --example element_casts -p hurray-transcode` beside it.

- **`hurray-transcode`: buffer alignment and `byte_offset` re-placement**
  ([#272](https://github.com/pgillet/hurray/issues/272), ADR-044 § 5, § 14e). A `Target`
  now states **where** the output goes as well as how it is addressed:
  `Target::alignment(…)` asks for a buffer alignment and `Target::byte_offset(…)` for the
  tensor's offset within its buffer, each composable with the others through
  `with_layout` / `with_alignment` / `with_byte_offset`. That covers promoting a 64-byte
  buffer to the page alignment a GPU or an RDMA transport wants, rebasing a tensor to the
  start of its own buffer, and packing several tensors into one allocation at chosen
  offsets — each output descriptor naming its own offset, so the result is several
  self-describing tensors sharing a buffer.

  An **alignment is a lower bound**, and a plan reads declarations rather than addresses:
  a source buffer whose declared alignment already meets the request is aliased and
  nothing moves, while anything else is a copy into a destination the caller allocates at
  exactly the published alignment — even if the source's memory happens to be aligned more
  strongly than its handle admits, since a consumer relying on the output's declaration has
  to be right. A **`byte_offset`** behaves the other way: it must match exactly for an
  alias, there being no sense in which one offset covers another. Without a requested
  offset the plan places the tensor at the source's own offset when the output aliases its
  buffer, and otherwise at the lowest offset the layout permits, which is 0 unless a
  negative stride puts element `[0, …, 0]` above the tensor's lowest address.

  A requested offset the layout cannot sit above is refused with
  `Error::LayoutReachesBelowBuffer` before anything is allocated; one above the minimum is
  slack below the tensor, which belongs to no element and is left exactly as the caller
  allocated it. An alignment no conforming buffer could declare — not a power of two, or
  below the 64-byte minimum — is refused too, including where the source would have
  satisfied it, because a request becomes the output's own declaration. A packed tensor
  keeps its encoding across a move: `metadata.md § byte_offset` puts element `[0, …, 0]` at
  bit 0 of the byte the offset names, and an offset is a whole number of bytes.

  What re-placement preserves is every **element** — its position in the layout and its
  exact encoding — which is not quite every byte: a packed tensor's final group has its
  unused tail bits cleared rather than copied, and a padded layout's padding keeps whatever
  the caller allocated. A tensor filling whole bytes and whole packing groups in an
  unpadded layout is byte-identical, but a conversion is not a way to reproduce a buffer's
  checksum. The requested alignment is the **buffer's** base address, not the tensor's
  first element, which sits `byte_offset` bytes above it.

  Where the copy is contiguous it runs at roughly `memcpy` speed — 0.24 ms against 0.22 ms
  for one `memcpy` of 4 MiB, where the transpose of the same tensor is 37 ms. That is a
  property of a dense unpadded pair and not of placement in general: a reversed, padded or
  tiled tensor walks the same per-run engine as any other conversion of that layout.

  Filling one allocation from several plans leaves three obligations with the caller, since
  a plan knows one conversion: the regions must be kept disjoint, the published handles are
  each sized for their own tensor's extent from the start of the buffer, so none is
  guaranteed to describe the allocation they share, and a request the source already
  satisfies is answered by an **alias** that writes nothing — so
  `buffer_plans` has to be read rather than assumed
  ([#306](https://github.com/pgillet/hurray/issues/306) is whether a copy should be
  demandable). Shifting a tensor *within* one buffer is not expressible and is not
  performed: a run's input is a `&[u8]` and its destination a `&mut [u8]`.

- **`hurray-transcode`: layout conversion of packed (sub-byte) tensors**
  ([#272](https://github.com/pgillet/hurray/issues/272), ADR-044 § 14). Every element type
  now moves, not only the whole-byte ones: `bool`, `int2`/`uint2`,
  `int4`/`uint4`/`float4_e2m1`, `float6_e2m3`/`float6_e3m2`, and extension types declaring
  a packed width. A 4-bit quantized weight matrix can be retiled for a kernel, and a
  boolean mask transposed for a consumer, through the same `plan` / `run` split as any
  other layout conversion.

  The engine did not grow a second path for it. A packed element is a bit field rather
  than a byte range, so the same addressing is scaled by the element's **bit** width
  instead of its byte width and every address it forms is a bit offset; only the leaf
  changes, from a byte copy to a bit-field move. Where an element's bits live is
  `hurray-core`'s to say, and it now says it once: `PackedField::at_bit` and
  `SubByteWidth` are new public items there, covering both of the specification's
  statements — the byte-and-bit pair for 1, 2 and 4 bits, and the four-elements-in-three-
  bytes group for the 6-bit pair, which the LSB-first bit stream reproduces exactly.

  Three consequences are worth knowing before using it. A conversion that **produces** a
  packed destination is a single work item, because two elements can share a byte and the
  invariant behind parallel execution is that no two items write one byte — `run_parallel`
  still runs, with one item ([#296](https://github.com/pgillet/hurray/issues/296) is where
  a byte-owning partition becomes possible, and
  [#298](https://github.com/pgillet/hurray/issues/298) is run batching). The unused tail
  bits of a destination's final packing group are **cleared**, as `element-types.md`
  requires, while padding elements of a tiled or Morton buffer and the few slack bits below
  a reversed tensor's first element are left exactly as allocated. And a packed plan's
  address span is bounded in bits, so a tensor beyond `2^63` bits is refused by name
  rather than narrowed.

  Encodings are moved, never interpreted: a `float4_e2m1` negative zero and a 6-bit
  subnormal arrive bit-identical and uncanonicalised. The tests establish that against an
  independent oracle built from the specification's own placement statements, in each
  direction, rather than by round-tripping — two mutually wrong implementations round-trip
  perfectly.

- **`hurray-transcode`: a new crate for representation conversion**
  ([#272](https://github.com/pgillet/hurray/issues/272), ADR-044). The format specifies
  conversions — `interchange.md`'s layout negotiation and on-the-fly transcoding — that no
  implementation performed, and no crate in the workspace read a payload byte as a *value*:
  `BufferHandle` carries no pointer, `hurray-io` moves buffers it never interprets, and the
  cookbook's quantization page rebuilt a zero-point plane in the reader's own loop because
  there was nothing to call. This crate is where that work lives, under one rule — an
  operation belongs in it *iff* it changes only the tensor's representation, never its
  logical value, and is determined by the source and target descriptors. It depends on
  `hurray-core` alone.

  This first release converts between the layouts with an affine stride form — row-major,
  column-major and strided, in any direction — for whole-byte element types, including the
  two degenerate strides `strided.md` mandates support for: a negative stride (a reversed
  axis) and a zero stride (a broadcast). Materialising a broadcast is a plain conversion;
  collapsing a repeated axis back into one is admissible only if the data repeats, so it is
  reached through a survey that can refuse. A target that implies the same bytes as the
  source — row-major against its strided spelling, say — is a conversion with an empty body:
  the plan publishes the output buffer as an alias of the input's and the run writes nothing.

  Three shapes carry the whole surface. `plan` reads descriptors only and publishes the
  output descriptor and every destination's size and alignment before a byte moves, so a
  conversion whose output would be too large can be refused against a budget. A survey reads
  bytes and produces facts, never a tensor. A run reads bytes and writes bytes, into memory
  the **caller** allocated — which is what keeps a conversion straight into a NumPy array, a
  pinned staging buffer or an mmap'd region possible. `AlignedDestination` is there for
  callers with no aligned allocation of their own, since the format's 64-byte floor is a
  promise `Vec<u8>` does not keep.

  The crate is synchronous and a default build cannot spawn a thread, so it stays callable
  from inside an async task; the optional `rayon` feature adds `run_parallel`, which fans a
  plan's work items over the thread pool. Work items partition the *output*, so running every
  item exactly once in any order on any number of threads produces byte-identical output to
  one serial run.

  A target is admitted only on a *proof* that its strides address every element of the output
  cover distinctly. A zero stride is not the only way to lose that property — `[1, 1]` over
  shape `[2, 2]` addresses elements `0, 1, 1, 2` — and writing through such a layout loses a
  value serially and races in parallel. The two refusals are separate errors because they
  have different remedies: `Error::AliasingTarget` is proved and permanent (the destination
  can represent faithfully only those tensors whose values already agree at the aliased
  indices, and a plan sees descriptors rather than values, so the refusal is unconditional),
  while `Error::TargetNotProvablyDistinct` is the test giving up on a target that may well be
  injective, which a stronger proof would admit with no change to the format or the API
  (ADR-045 § 1, § 3). The broadcast collapse is the one aliasing target that is supported,
  because its axis is excluded from the cover and the survey establishes that the discarded
  indices carried the same value.

  Everything else in the crate's scope — sparse, sub-byte packing, element casts,
  quantization, sharding, composites, byte order, device staging — is refused by name rather
  than mishandled, and [`docs/impl/transcode-matrix.md`](docs/impl/transcode-matrix.md)
  says which is which, with the reason for every permanent refusal.

- **`hurray-transcode` converts the dense layouts with no stride vector**: tiled, Morton
  and Hilbert, at either end of a conversion ([#272](https://github.com/pgillet/hurray/issues/272)).
  A GEMM kernel wanting 32×32 tiles, a convolution wanting `NCHWc16`, and a volumetric
  sampler wanting a locality curve were the three requests the crate could not serve.

  It is one engine, not three, because tiled and Morton are **separable**: each axis still
  contributes to an element's offset independently, just not linearly — `tiled.md`'s own
  address formula derives the tile index and the intra-tile index from one coordinate each,
  and Morton gives every dimension a disjoint set of code bits. So a sum of per-axis
  contributions addresses five of the six dense layouts, and Hilbert is the exception that
  proves the rule: Skilling's transform XORs the coordinates against each other, so it gets
  a coder and no table. The run loop has no per-layout code.

  The padded layouts bring a property the affine family does not have. A tiled buffer holds
  whole tiles and a Morton buffer a whole power-of-two cube, so a **destination is larger
  than the tensor** — shape `[5, 5]` in 2×2 tiles needs 36 elements for 25 — which is why a
  caller cannot size one from the element count, and why the plan publishes the padded size
  before a byte moves. The run leaves those padding bytes exactly as the caller allocated
  them: the specification leaves their values undefined and forbids a reader from addressing
  them, so writing them would be wasted work. A caller that wants them zeroed allocates a
  zeroed buffer.

  Four variants are **refused rather than guessed at**, each because the specification does
  not determine the buffer's size, and each is now an issue rather than a silent gap: a
  strided tile grid and strided intra-tile strides, where `§ Boundary Padding`'s
  `total_tiles × tile_elements` no longer describes the layout
  ([#289](https://github.com/pgillet/hurray/issues/289)); a recursive tiling whose tile
  shape does not divide its parent's, where the nested padding makes consecutive tiles
  overlap ([#290](https://github.com/pgillet/hurray/issues/290)); and a Morton layout with
  unequal `morton_bits`, where `morton.md § Buffer Size` and § Morton Index Computation
  contradict each other — the index formula leaves holes in the code, so bits `[2, 3]` send
  index `[3, 6]` to 45 where § Buffer Size allows 32 elements
  ([#291](https://github.com/pgillet/hurray/issues/291)). The Morton case is the sharpest:
  the two readings disagree about an element's *address*, so picking one would silently
  mis-order data for a peer that picked the other.

- **`LayoutDescriptor::separable_axis_offsets` and `LayoutDescriptor::buffer_element_count`**
  in `hurray-core`, with **`HilbertCoder`**. The first reports the per-axis offset tables of
  any separable layout and `None` for Hilbert, which has no per-axis form at all; it is
  tested by summing the tables against `element_offset` over every index of every case,
  since two implementations of one spec section agreeing is the only real check on a table.
  The second reports the layout's **own** buffer size — the padded one, which exceeds what
  the tensor's indices reach — and returns `None` where the specification does not determine
  it, which is how the four refusals above reach a caller as a fact rather than as a policy.
  `HilbertCoder` is Skilling's algorithm without the per-call `Vec` that
  `ElementAddress::element_offset` allocated, which a per-element caller cannot afford; the
  trait implementation now delegates to it. Its `element_offset` is the **unchecked** fast
  path, and documents the two obligations it does not check.

  Both reservations are fallible, so a table no machine can hold is the new
  `Error::AddressTableTooLarge` rather than an abort — which is what lets a caller plan
  against a descriptor it did not write. An empty tensor tabulates nothing at all, however
  long its other axes measure, and an affine inner tile order contributes arithmetic rather
  than a table, so a tile larger than the tensor costs nothing.

- **`strides_provably_distinct`** and **`Distinctness`** in `hurray-core`: whether a stride
  vector provably maps every index of a shape to a distinct element. Aliasing strides are
  legal in this format and sometimes the point — a zero stride *is* a broadcast — but a
  consumer that *writes* through a layout needs to know, and the obvious test is wrong:
  `[1, 1]` over shape `[2, 2]` aliases with no zero stride anywhere. The answer is a
  verdict rather than a `bool`, because `false` conflates two answers with different
  remedies: `Distinctness::Aliases` is a *proof* that two indices collide and is refusable
  forever, while `Distinctness::NotProven` means the test did not decide — `[2, 3, 4]` over
  shape `[2, 2, 2]` is injective and still comes back `NotProven`. Three proofs are
  recognised from quantities the scan already holds: a zero magnitude on a movable axis, two
  movable axes of equal magnitude, and a magnitude equal to the reach of the smaller axes.
  Where **at most two axes can move** — at any rank, since axes of extent 1 are dropped
  first — the answer is **exact**: a collision is a solution of `|s_a| · x = |s_b| · y`
  inside the index box, and `gcd` writes down the minimal one, so `NotProven` is unreachable
  there ([#284](https://github.com/pgillet/hurray/issues/284)). Beyond that, `Distinct` is
  the sufficient condition — strides strictly nested by magnitude, which admits every dense
  layout, every permutation of one and every padded variant — and `NotProven` is the bounded
  subset-sum region the test stops at. The enum is deliberately **exhaustive**: these are
  semantic verdicts about a stride vector and a shape, so a stronger proof later refines the
  classification without adding a variant, and which argument proved a case is not part of
  the answer (ADR-045 § 2).

  Only the strictly-nested condition accumulates a span, so `AddressOverflow` is unreachable
  with fewer than three movable axes: a stride vector that aliases answers `Aliases`, and one
  proved injective on at most two movable axes answers `Distinct`, even where the span overflows
  `uint64`.
  Both answers are true whether or not the span is representable, and a caller that must also
  address the tensor does its own checked arithmetic.

- **`LayoutDescriptor::dense_element_strides` and `LayoutDescriptor::element_offset_span`**
  in `hurray-core`. The stride vector of a layout whose addressing is affine in the logical
  index (row-major and column-major, derived from the shape; strided, declared), and the
  lowest and highest element offset it addresses — `strided.md § Buffer Size`, which is what
  sizes a buffer and places a `byte_offset` when a stride is negative. Both report `None` for
  a layout with no affine form, so "no stride vector exists" is an answer rather than an
  error. Added here rather than derived in `hurray-transcode`: a second implementation of the
  format's own addressing arithmetic is exactly what ADR-044 § 2 forbids.

### Changed

- **Spec: a sparse layout's `nnz` counts stored entries; the statistics section's `nnz`
  counts non-zeros** ([#275](https://github.com/pgillet/hurray/issues/275)). COO, CSR, CSC
  and CSF each required the statistics `nnz` to *equal* the layout descriptor's, while
  forbidding only duplicate coordinates — so a writer that stores an explicit zero had two
  genuinely different numbers and the specification required them to be one. Both are now
  defined, each in its own terms: the layout's counts the entries the buffers hold and
  remains authoritative for sizing and addressing, the statistics section's counts
  structurally non-zero values and MUST be less than or equal to it, equal when no stored
  entry holds a zero, and **only while `NNZ_VALID` is set** — with that bit clear the field
  is unknown whatever it encodes, so no relation is asserted. New `metadata.md`
  § Statistics of a Sparse Tensor states the relation once, including that it is a writer's
  obligation rather than a reader's scan and that `sparsity_ratio` is undefined for an
  empty tensor, where `SPARSITY_VALID` MUST NOT be set; new `memory-layout.md` § Stored
  Entries and `nnz` states the storage side. The four layout files delegate to both.

  The predicate is over **logical** values, which for a quantized tensor are the
  dequantized ones — a storage quantum of `0` under an asymmetric affine scheme denotes
  `scale * (0 - zero_point)`, not zero, so the two questions are not the same question. Two
  further rules follow and are stated: an **unstored** coordinate denotes `+0.0` (and
  `(+0.0, +0.0)` for a complex type), and a reader materialising one into quantized storage
  writes a quantum whose dequantization produces exactly that — see the next paragraph for
  why that is not simply `zero_point`. And eliding a stored zero preserves the logical value for `+0.0` but **not** for
  `-0.0`, the two being distinct logical values with only the first having an unstored
  form, so "is zero" is not the elision predicate. ADR-044 § 7(c) carries an amendment: its
  claim that dropping a stored zero is value-preserving was true of the case it had in
  mind and false in general, and canonical sparse output keeps a stored negative zero. Naming the stored count `nnz` follows the sparse
  ecosystem rather than departing from it — SciPy's `.nnz` is the stored count, with
  `count_nonzero()` separate — and permitting a stored zero is what keeps append-only
  assembly and in-place pruning possible. No wire format and no implementation behaviour
  changes; `hurray-core`'s and `hurray-python`'s doc comments for the field follow the new
  wording. Settles the blocker `hurray-transcode`'s sparse pass was waiting on, and not in
  the way that pass assumed: canonical output drops a stored `+0.0` and **keeps** a stored
  `-0.0`, so its two counts coincide only where it retained no negative zero.

  Materialising the other direction has a limit worth stating, found by the second and
  third rounds of the independent review. An unstored coordinate denotes `+0.0` whatever the
  parameters, but a *quantum* denoting `+0.0` need not exist: under a negative affine scale
  — valid, since only zero, NaN and infinity are forbidden — the applicable `zero_point`
  denotes `-0.0` and no other quantum denotes any zero at all, so a conversion contracted to
  preserve the logical value MUST refuse rather than store the nearest zero. A new test
  enumerates all 256 `uint8` quanta under `scale = -1.0, zero_point = 3` and finds exactly
  one zero, negative.

  NF4 is **not** that case, though it reads like it: its reconstruction multiplies the scale
  by a grid entry, and the grid's seven negative entries mean a reconstructed zero takes the
  **product's** sign. Under a `+0.0` scale codes `0`–`6` denote `-0.0` and `7`–`15` denote
  `+0.0`; under `-0.0` the halves swap. Both zeros are representable either way, so the
  materialisation always exists — it simply must not assume code `7`. A test asserts the
  `to_bits()` of all sixteen codes under both zero scales.

  The forward direction follows the same arithmetic as of the fourth and fifth review
  rounds: **a source that is a zero takes the code whose product is that same zero,
  wherever one exists.** Under a zero scale that is code `7` where the source and the scale
  share a sign and code `6` — the negative entry of least magnitude — where they differ;
  under a non-zero scale small enough that code `6`'s product underflows, which with
  `u = 2^-149` is every scale from `u` to `5u`, a `-0.0` source takes code `6` as well.
  Only where no code's product is a negative zero does the sign go, and it goes to the
  representation rather than to the conversion.

  Storing code `7` unconditionally dropped it instead, and not only in exotic cases: a block
  of mixed signed zeros derives a scale of `+0.0`, and every `-0.0` in it became `+0.0` with
  an exact encoding available. A non-zero value is still clipped to zero and now takes its
  own sign there. Tests assert the four zero-scale sign combinations, the subnormal
  boundary at `5u`/`6u`, and an ordinary scale where the loss is the representation's —
  each on the stored code and on the bit pattern it reconstructs, since every value
  involved compares equal to `0.0`.

- **Spec: the quantize direction has a formula** ([#335](https://github.com/pgillet/hurray/issues/335)).
  `element-types.md § Conversion Arithmetic` routed "quantize … every scheme in
  `quantization.md`" to those sections' formulas, and no scheme section had one — all five
  stated a § Dequantization Formula and nothing in the other direction, leaving the clamp,
  the position of the zero point, NF4's forward mapping and MXFP's exponent arithmetic
  unstated. New `quantization.md § Quantization Arithmetic` has two parts: § Source
  Normalization, which governs **every** scheme — a non-finite source refused, a wider
  source narrowed to `float32` *before* the division and refused if that narrowing is not
  finite — and § Affine Schemes, which states `clamp(rne(x / s) + z, q_min, q_max)` step by
  step, with the zero point added *after* the rounding and the clamp applied to the sum and
  never to the quotient. `quantization/nf4.md` and `quantization/mxfp.md` each gain a
  § Quantization Formula referring to the same normalization: NF4's nearest grid entry with
  ties to the **even code**, except where the signed-zero rule stated earlier in this entry selects another code,
  and MXFP's `x / 2^(e - 127)` with an overflow saturating rather than becoming an infinity
  and a zero quotient keeping its sign.

  The narrowing order is normative because it is observable: against an NF4 scale of `3.0`,
  the `float64` source `-0x1.45ab44c000001p+1` selects code 1 when narrowed first and code 0
  when the wider quotient is narrowed afterwards — a whole grid level apart, the two
  quotients straddling a midpoint `float32` cannot represent. A writer MUST quantize
  against the scale **as the descriptor publishes it**, which is what makes a per-block
  `float16` scale usable. What stays open is now deliberate and named: § Parameter
  Derivation records that choosing the parameters is the writer's, so two conforming
  writers may pick different scales but owe the same quanta given the same ones. The rules
  are ADR-044 § 15's, adopted unchanged in every respect but one: NF4's treatment of a
  zero-signed source changed during this PR's review, and it is the only forward arithmetic
  this release moves (see the NF4 paragraph above).

- **Spec: `bool` → float is governed** ([#313](https://github.com/pgillet/hurray/issues/313)).
  § Conversion Arithmetic had a `bool` → integer row and none for a floating-point target,
  so a conversion that is exact in every floating-point **data** type the format defines was
  absent rather than decided — and `hurray-transcode` refused it alongside conversions
  refused because no arithmetic makes them value-preserving. The table now carries it
  ("false is `+0.0`, true is `+1.0`"), with `float8_e8m0` excluded as the scale type it is,
  and the section states that a `bool` **source** is unconditionally admissible: its domain
  is `{0, 1}`, both members are representable everywhere, and no survey can establish
  anything. Offering it in `hurray-transcode` is
  [#337](https://github.com/pgillet/hurray/issues/337); the matrix row moves from `refused`
  to `deferred`, and the runtime refusal now says the implementation does not offer the
  conversion yet rather than that its arithmetic is unspecified — the old message, and the
  test asserting it, outlived the defect they described. float → `bool` stays unaddressed:
  no row of § Conversion Arithmetic governs it.

- **Spec: MXFP's float storage does represent a signed zero.**
  `element-types.md § Subnormals and Signed Zero` exempted quantization wholesale — "no
  quantization scheme's storage represents a signed zero, so the requirement does not reach
  them" — which is false for every MXFP float storage type: `float4_e2m1` encodes `-0.0` as
  `0x8` and the `float6` pair encode zero sign-preservingly, as their own value maps state.
  The exemption now names what it actually covers (integer storage, and NF4's grid, whose
  single zero entry is `+0.0`) and the requirement reaches MXFP, where
  `hurray-transcode` was already preserving the sign. Found by the independent review of
  PR #338. The related claim that no quantization storage represents a NaN or an infinity
  is a design question rather than an editorial one and is filed as
  [#339](https://github.com/pgillet/hurray/issues/339).

- **Spec: six layout files sized sub-byte buffers with a per-byte divisor**
  ([#334](https://github.com/pgillet/hurray/issues/334)). `row-major.md`,
  `column-major.md`, `coo.md`, `csr.md`, `csc.md` and `csf.md` each restated sub-byte
  sizing as `ceil(n / packing_factor)`, which can only express a one-byte group and is
  therefore wrong for the 6-bit types: `element-types.md § Buffer Size Calculation`
  requires `ceil(N / 4) * 3`, so a `float6_e2m3` tensor of one element is 3 bytes and the
  restatements gave 1. All six now delegate to that section, as `block-paged.md` already
  does. `hurray-core` implements the canonical rule, so no buffer was ever mis-sized; a
  second implementation written from a layout file would have under-allocated.

- **Spec: an empty Morton tensor requires no storage**
  ([#333](https://github.com/pgillet/hurray/issues/333)). `morton.md § Buffer Size`
  required `2^sum(morton_bits)` elements unconditionally, and `morton_bits` mentions no
  dimension size — so the formula applied to a logically empty shape and demanded storage
  for it, against `data-model.md § Empty Tensors`. Morton was the only layout with this
  gap: every other extent is a function of the shape and collapses to zero on its own. The
  formula is now scoped to a non-empty tensor, with the empty case stated explicitly, which
  is what `hurray-core` has always implemented and leaves `data-model.md`'s physical-extent
  exception confined to block-paged.

- **`hurray-core` applies the block-paged quantization rule to NF4 and MXFP, and refuses
  MXFP on an empty pool** ([#325](https://github.com/pgillet/hurray/issues/325),
  `layouts/block-paged.md` § Paged-Axis Quantization Parameters rules 1, 2 and 7).
  `BlockPagedLayout::validate_quantization_compatibility` applied the paged-axis rule to
  per-block affine alone; NF4 (`0x04`) and MXFP (`0x05`) fell through its catch-all and
  were accepted on any axis with any `block_size`. All three now share one rule — `axis`
  MUST be `0`, `block_size` MUST equal `page_size` — because the constraint comes from the
  layout's indirection rather than from any scheme's arithmetic. MXFP is additionally
  refused when `num_pages = 0`, the substituted extent then being `0` rather than a
  positive multiple of `block_size`.

  **This rejects descriptors that were accepted before.** An NF4- or MXFP-quantized
  block-paged descriptor off the paged axis, or with `block_size != page_size`, now fails
  at construction. The specification stated no rule for those two schemes on this layout,
  so such a descriptor was never well defined; whether to admit them off the paged axis
  deliberately — blockwise-along-the-feature-axis being NF4's common form — is
  [#327](https://github.com/pgillet/hurray/issues/327).

- **Spec: `tensor`, `representation`, `variant` and `alias` are defined terms**
  ([#315](https://github.com/pgillet/hurray/issues/315)). `data-model.md` gains
  § Logical Value and Logical Equality and § Representation, Variant and Alias, giving a
  normative anchor to the relation every conversion rests on. A **tensor** is the mapping
  from an index space to values; a **representation** is how those values are encoded and
  stored; a **variant** of a reference tensor is a tensor represented differently whose
  logical value is either identical to the reference's or differs solely as the
  specification's conversion arithmetic for the target representation prescribes; an
  **alias** is a reference to the same physical storage. Logical equality is defined over
  a single value domain shared by all element types and MUST NOT be inferred from whether
  any conversion is defined or offered — which is the mistake the section exists to
  prevent.

  `variant` is deliberately **not** an equivalence relation: an *exact* variant is
  logically equal to its reference tensor and a *lossy* one is not, and both are variants.
  Exactness is a property of the **pair of tensors**, not of a conversion — a `float32`
  tensor of `[1.0, 2.0]` has an *exact* `float16` variant, though the same conversion is
  lossy on other data — and the logical-equality half of the definition needs no governed
  arithmetic at all, so two descriptors the specification cannot convert between can still
  be exact variants.
  A lossy variant is a tensor in its own right with its own exact logical values, not an
  imprecise description of its reference — the reading `element-types.md` § Dequantization
  and Wider Targets already requires ("an interchange format defines one logical value per
  descriptor"). The relation is anchored to a designated reference, is not symmetric for
  lossy variants, and is not transitive.

  A **group** composite is explicitly **not** a tensor under this definition: its members
  are independent tensors under one head identity with no spatial and no ordering
  semantics, and its head's `shape` and `type_tag` are advisory, so it has no index space
  of its own and denotes no value. It is a collection of tensors, and the relations above
  apply to its members individually. Partition and overlay composites *are* tensors — the
  composition determines the value at every index of the head's space. ADR-044 § 7 already
  relied on this ("they have no single logical tensor"); the specification now says it.

  Two corrections fall out. `data-model.md § Tensor` claimed that "the element type and
  shape fully determine the logical content of the tensor", which is false for a quantized
  tensor — § Element Type says the element type is a *storage* type and the quantization
  descriptor defines the mapping to values — and for a composite, whose values depend on
  its `combine_op`. And `buffer-protocol.md` now distinguishes **ownership**, **referencing**
  and **aliasing** in a new § Ownership, Referencing and Aliasing: exclusive ownership does
  not imply exclusive access, several descriptors MAY reference one buffer, and § Reference
  Counting already assumed as much. A consumer accordingly holds a **retained reference**
  rather than owning the buffer — § In-Process said the consumer "then owns the buffer",
  which cannot be read together with exactly-one-owner and multiple simultaneous
  consumers. The obligations are unchanged; only the word is. No wire change either —
  aliasing is an in-process relation between two handles, not a back-reference.

- **Spec: `integer` → `bool` is governed conditionally, and its refusal is policy**
  ([#315](https://github.com/pgillet/hurray/issues/315)). The conversion was listed among
  the operations § Conversion Arithmetic does not govern, on the ground that it "maps many
  values to one". That reasoning does not hold: `false` is the value 0 and `true` is the
  value 1, so the conversion is value-preserving wherever every value is 0 or 1 — and the
  same objection would equally condemn `int32` → `int8`, which *is* governed under exactly
  that condition. It now has a table row of its own ("exact where every value is 0 or 1;
  refused otherwise"), § Overflow covers a `bool` target explicitly, and the list it left
  is down to two members.

  `hurray-transcode` still refuses it, now as **conversion policy** rather than as a claim
  about representations, published in `docs/impl/transcode-matrix.md`: `bool`'s domain holds
  two values, so one element outside `{0, 1}` leaves the tensor with no `bool` form, and
  survey-gating it would charge a pass over the data to establish what a caller almost
  always already knows. The refusal messages say which kind of reason applies — an integer
  source is policy, a float source is unspecified arithmetic, and neither claims the
  conversion maps many values to one. No behaviour changes; ADR-044 § 14a carries an
  amendment note.

- **`hurray-transcode`: a survey answers several questions, not one.** `SurveyPlan::question()`
  becomes `SurveyPlan::questions()`, returning a slice. A conversion can need more than one
  fact about the bytes — collapsing a broadcast axis *and* casting into a format with no
  infinity are separate questions, and one `Target` can ask for both — so the plan reports
  all of them before the data is read. Never empty: a plan with nothing to establish is
  `Planned::Ready`. `hurray-transcode` has not been released, so no published API changes.

- **Specification: the arithmetic of a conversion is pinned, and the packed addressing
  rules say what they only implied**
  ([#278](https://github.com/pgillet/hurray/issues/278),
  [#299](https://github.com/pgillet/hurray/issues/299),
  [#300](https://github.com/pgillet/hurray/issues/300)). No wire format changes and no
  crate behaviour changes; what changes is what an implementation is *required* to do, so
  two implementations now agree where they previously could not.

  `element-types.md` gains a **§ Conversion Arithmetic**: round-to-nearest-ties-to-even for
  every narrowing float cast and for the quantize direction's divide; **overflow decided
  after rounding**, at IEEE 754's threshold of `2^(emax+1)` rather than at the target's
  largest finite value (65505 to `float16` is 65504, not an infinity), producing an infinity
  where the target has one and the largest finite magnitude where it does not; subnormals
  never flushed; signed zero preserved between float types; a NaN becoming the target's
  **one** canonical quiet NaN, neither payload nor **sign** preserved, with the bit pattern
  tabulated per type; and a conversion **refused** rather than clamped when the target does
  **not** represent that non-finite value (so `float8_e4m3`, which has a NaN and no
  infinity, takes a NaN and refuses an infinity). Dequantization produces the `float32`
  value its scheme specifies and a wider target widens that result rather than recomputing
  it. The rules constrain the observable result, not the technique — and the result they
  constrain is every addressed element's value, not a whole buffer, since bits belonging to
  no element are unspecified — byte-identity across runs is stated over identical source
  data, parameters and *initial destination contents*, and whether a producer preserves
  those bits or overwrites them is left to it (`hurray-transcode` preserves them, which
  ADR-044 § 5 now states as this crate's contract rather than the format's).

  Which conversions those rules govern is now a table rather than an implication, with the
  three that look like conversions and are not: **float to integer** is quantization with a
  scale and belongs to `quantization.md` (so `2.5` to `int8` has no answer here), **integer
  to `bool`** is a predicate, and reinterpreting a signed integer's bits as unsigned changes
  the value. An integer conversion rounds nothing — it is exact or refused — and is exact
  for every value exactly when the target's range contains the source type's whole range,
  so `int8` to `uint16` is conditional on the data despite being wider. The clamping rules
  of the sub-byte float types are correspondingly qualified as applying to **finite**
  values, and `per-tensor-affine.md` no longer declares conversion away from the dequantized
  `float32` out of scope.

  The 6-bit buffer size was written as `⌈N × 6 / 8⌉ = ⌈N / 4⌉ × 3`, whose two sides differ
  whenever `N mod 4` is 1 or 2. The **group** form is normative and the per-element form
  MUST NOT be used; § Buffer Size Calculation now states one formula, `⌈N / P⌉ × G`, for
  every packed width. `memory-layout.md` states the sub-byte rules by **bit width** rather
  than by a list that omitted `float4_e2m1` and packed extension types, and settles what a
  negative stride does to a packing grid: the grid is anchored at `byte_offset` whatever
  the stride signs, never re-anchored at the lowest addressed element, so a packed strided
  buffer is `byte_offset + ⌈(offset_max + 1) / P⌉ × G` bytes and a reversed two-element
  `float6` tensor needs four of them. Bits belonging to no addressed element are
  unspecified padding — a writer need not clear them and a reader MUST NOT depend on them —
  except the tail of the final packing group, which MUST still be zero and is now located
  **by address** rather than by element count: a count locates it only for a contiguous
  tensor, and four `float6` elements with stride 2 have a count divisible by four while
  ending part-way through a group. `element-types.md`'s count-based statements are marked
  as the contiguous case.
- **`hurray_transcode::Target::requested_layout` returns an `Option`**, every field of a
  `Target` now being optional. A caller asking only for a re-placement would otherwise have
  to restate a layout it is not changing — and a layout it can restate wrongly, turning a
  re-placement into a silent layout conversion. `Target::layout(…)` is unchanged. What an
  absent field means is deliberately **not uniform**: a layout and an alignment are
  declarations carried across from the source, while an absent `byte_offset` is the plan's
  own choice (the source's offset when the output aliases its buffer, otherwise the lowest
  the layout permits), because a position in a buffer the plan is about to size is not
  something there is anything to carry.
- **`Error::LayoutReachesBelowBuffer` reports bytes for a packed tensor too.** Its two
  numbers came from the plan's address unit, which is *bits* for a packed element type, so
  an `int4` layout reaching four bytes below its buffer reported `-32` beside a
  `byte_offset` that was also a bit count. Both are now bytes, with the reach floored, so
  one bit below the buffer reads as one byte below it. The message is reworded to suit a
  requested placement as well as a declared one.
- **An empty tensor's buffer reaches its own `byte_offset`.** The byte extent of a tensor
  with no elements was 0 whatever its base, which `metadata.md § byte_offset` does not
  allow: an offset MUST be within its buffer whether or not an element follows it. A plan
  asked to place an empty tensor at offset 128 now publishes a 128-byte destination rather
  than an output descriptor no conforming reader should accept, and a *source* declaring an
  offset outside its own buffer is refused with `Error::SourceBufferTooSmall`.

- **`strided.md` defines aliasing for every stride vector, not only the zero one**
  (ADR-045 § 4). The spec named the broadcast — a zero stride — and said nothing about a
  non-zero stride vector that maps two indices to one element, so `Strided([1, 1])` over
  shape `[2, 2]` was legal by omission: a consumer read four logical elements out of three
  stored ones and obtained a tensor silently constrained to `t[0,1] == t[1,0]`, with nothing
  in the format acknowledging the constraint. § Stride Semantics now has an *Aliasing*
  subsection that defines injectivity, keeps the zero stride as its mandated case, and
  states the consequence: a producer MUST NOT emit an aliasing descriptor unless the values
  it describes agree across each aliased index set, and a consumer MUST accept one and read
  the set as a single value. Agreement is **identical element encodings**, not numerical
  equality, which is the reading `element-types.md`'s exact-bit-pattern requirement already
  implies: a NaN broadcast is conforming when the payloads match, and `+0.0` does not stand
  for `-0.0`. That obligation is about fidelity, not validity — shared storage necessarily
  yields equal observed values, so only the producer's claim can be wrong, and a consumer
  MUST NOT reject an otherwise valid descriptor because its strides alias — and it says
  nothing about *writing*: a writer materialising arbitrary values SHOULD refuse an aliasing
  destination, which is the refusal `hurray-transcode` makes. The spec deliberately defines
  no test for injectivity, so no implementation's conservatism becomes a conformance rule.

  **§ Contiguity's density criterion was wrong**, not merely conflated with injectivity.
  "The stride magnitudes are a permutation of the row-major strides" fails on layouts that
  are dense and passes on layouts that are not: over shape `[2, 3]`, strides `[1, 2]` are
  dense and are not a permutation of `[3, 1]`, while `[1, 3]` is such a permutation and
  leaves offsets `2` and `5` unoccupied. The criterion is now the mixed-radix one — sort the
  dimensions of extent above 1 by absolute stride, and require each magnitude to equal the
  product of the extents before it — which is exact, and a zero extent is dense vacuously.
  A note records that density implies injectivity but not the reverse, so "not dense" no
  longer reads as "not writable": padded strides `[8, 1]` over shape `[3, 4]` are injective
  and not dense. § Example's element count is corrected to the 12 its own § Buffer Size
  formula gives (it claimed 9).

- **`hurray-core` no longer depends on `rayon`** (ADR-044 § 6, finding 4). The dependency
  was unconditional and appeared nowhere in `hurray-core/src`; it now belongs to
  `hurray-transcode`, optional and off by default. No API change.

### Fixed

- **`hurray-core` now measures the buffer table it already counted**
  ([#349](https://github.com/pgillet/hurray/issues/349),
  [#350](https://github.com/pgillet/hurray/issues/350)). The arithmetic for "how large does
  this layout's parameters say each of its buffers must be" lived in `hurray-python` alone,
  so the Rust API accepted descriptors the binding rejected: a COO layout declaring ten
  stored entries over a four-byte `values` buffer encoded and decoded cleanly and handed its
  consumer an out-of-bounds read. It is now
  `LayoutDescriptor::buffer_minimums`, with the five-way `BufferMinimum` the distinctions
  need, enforced by `TensorDescriptor::new` and by `decode`, and consumed by the binding and
  by `hurray-transcode` instead of being re-derived in each — which is what
  `docs/impl/rust-reference.md` § 2 and ADR-044 § 2 required all along, and whose absence had
  already produced one defect in the sparse pass's own requirements model.

  The requirement is the extent **where the tensor sits**, not the extent alone: two
  `float32` at `byte_offset` 4 occupy bytes 4..12 and need 12, and a packed tensor's groups
  are counted upward from its anchor, which is the sum
  `byte_offset + ceil((offset_max + 1) / P) * G` that `memory-layout.md § Buffer Size for
  Packed Strided Layouts` states. The same section's other half is enforced for the first
  time too, and it is not a size: a layout MUST NOT reach **below** its buffer, so a
  reversed axis now needs the leading space for everything it reaches.

  Two answers are not "too small" and are treated differently, deliberately.
  **Unsatisfiable** — a requirement beyond what a `uint64 byte_size` can name — is refused
  everywhere: no buffer table can satisfy it, so it is a property of the descriptor.
  **Indeterminate** — a size the specification states and this implementation cannot compute,
  such as a strided tile grid's ([#289](https://github.com/pgillet/hurray/issues/289),
  [#291](https://github.com/pgillet/hurray/issues/291)) — is refused by the *binding*, which
  is about to hand out a view over real memory, and accepted by *core*, where refusing it
  would make the Rust API unable to represent a conforming tensor at all.

  A contiguous layout's element count is computed in `uint128` rather than through signed
  offset arithmetic — **after** asking whether the tensor is empty, because a checked fold
  that meets a large dimension before the zero overflows and would report an *unsatisfiable*
  requirement for a tensor needing no bytes, making a descriptor's validity depend on where
  its zero sits — so a shape of `[2^63 + 1]` reports **unsatisfiable** for `float32` — a
  requirement of `2^65 + 4` bytes that no `uint64` can name — where routing it through
  `int64` offsets had reported "cannot establish" and been skipped. The same count in `int4`
  is a satisfiable `2^62 + 1` bytes, and is checked rather than waved through.

  Four rules about the **anchor** are enforced now, each of them decidable on its own:
  a layout that addresses element `[0, …, 0]` there must have room for *that element* in
  buffer 0 — through the format's own group-aware rule, so a six-bit element's origin needs
  its whole three-byte group — which holds whatever is or is not known about the layout's
  complete extent, and catches a `float32` tensor whose origin begins at byte 64 of a 64-byte
  buffer. It applies only where the complete requirement is not a number, that being both the
  stronger bound and the more useful message;
  `metadata.md § byte_offset` puts the offset within buffer 0 whatever the shape — so an
  unresolved dimension or an extent this implementation cannot compute no longer excuses an
  anchor already past the end — and `memory-layout.md § byte_offset` requires the offset to
  be zero for the **indirect** family as well as the sparse one, which keying the rule on a
  stored-entry count had silently left out (`LayoutDescriptor::requires_zero_byte_offset` is
  the question asked directly now).

  Also enforced for the first time: every sparse layout requires `byte_offset = 0`
  (`coo.md`, `csr.md`, `csc.md`, `csf.md` § Buffer Size), and core enforced it for none of
  them. An empty tensor's data buffer is sized **exactly**, which `data-model.md § Empty
  Tensors` requires — at `byte_offset = 0`, where that section and `metadata.md § byte_offset`
  agree; the corner where they do not is [#304](https://github.com/pgillet/hurray/issues/304)
  and states no exact requirement rather than being adjudicated here.

  **This rejects descriptors earlier versions accepted**, which is the point: every one of
  them promised a consumer bytes that were not there. Nine fixtures across the workspace were
  under-sized and are corrected; the tests that deliberately construct a non-conforming
  descriptor now build it as a struct literal, which is also the honest statement of what
  those guards defend against — `TensorDescriptor`'s fields are public, so a validating
  constructor is not a structural guarantee.

- **`hurray-transcode`: `RunReport::bytes_written` under-reported every cast into a
  whole-byte destination by a factor of eight.** The cast, dequantization and quantization
  loops computed the volume as `elements × width ÷ 8`, which is right for a packed
  destination — whose width is a bit count — and divides a *byte* count by eight for every
  other one: `float32` → `float16` over 16 elements reported 4 bytes written where it wrote
  32. The element count was always right, and the destination sizes the plan publishes were
  never affected. One `ElementWidth::volume_bytes` now decides the unit for all five run
  loops, with a regression test asserting the report for both a whole-byte and a packed
  destination.

- **`hurray-core` accepted a buffer table shorter than its layout requires**
  ([#329](https://github.com/pgillet/hurray/issues/329)). `LayoutDescriptor::buffer_count()`
  has always reported what each layout needs — 2 for COO, 3 for CSR, CSC and block-paged,
  `2 * rank + 1` for CSF — and nothing compared it against the table actually supplied. A
  block-paged descriptor carrying one buffer constructed and encoded cleanly, and a
  consumer that indexed buffer 1 for its block table, as `block-paged.md` § Buffer Table
  entitles it to, read out of bounds. `TensorDescriptor::new` now rejects a short table
  with the new `Error::BufferTableTooSmall`, and so does `decode`, which routes through the
  same seam — which matters because every field of `TensorDescriptor` is public, so a
  producer can build a short table without passing through either. The bound is a
  **minimum**: quantization parameters occupy the entries above the layout's own.

  The same seam gained the other half of `quantization.md` § Buffer Table Placement Rules
  1–2, raised by the external review of PR #330. Core knew only that a parameter index must
  not alias the *data* buffer; it did not know that a CSR layout owns indices 1 and 2 as
  well, so a `scale_buffer_index` of `2` designated the row-pointer array as scales — and a
  `uint64` row pointer read as a `float32` scale is an ordinary finite number, so nothing
  downstream would notice. New `Error::QuantizationBufferAliasesLayout`. With it,
  `block-paged.md` § Paged-Axis Quantization Parameters rule 1.1 — per-tensor affine
  carries its parameters inline, so a paged tensor using it has exactly three buffers — is
  enforced for the first time; ADR-046 recorded it as deliberately unenforced for want of
  this mechanism.

  Consequently a quantization section whose scheme tag this crate **knows** is now decoded
  at construction for every layout, not only the paged one, and a malformed or truncated
  section is rejected there rather than stored. A section too short to hold the fixed
  4-byte header, and the permanently reserved `0x00` / `0xFF` tags, are rejected under
  every layout — neither is an extension scheme under any reading. A tag this crate cannot
  decode (unallocated, reserved, private) travels unexamined, **except** under a
  block-paged layout, whose own compatibility rules could not be evaluated either: that
  layout refuses it, as this crate has always done, pending
  [#342](https://github.com/pgillet/hurray/issues/342).

  The same seam now also applies the placement rules it had the buffer table for and never
  called: a parameter index must name an entry that **exists**
  (`Error::QuantizationBufferIndexOutOfRange`), must sit on the data buffer's device
  (rule 4), and the quantized axis must be within the tensor's rank — which a scheme
  descriptor cannot check for itself, since it does not know the shape. A CSR tensor with
  three buffers and `scale_buffer_index = 3` used to construct and encode cleanly while
  naming a buffer nobody supplied.

- **`hurray-python`: a padded layout's buffer was sized by its logical element count**
  ([#340](https://github.com/pgillet/hurray/issues/340)). Tier 3 of the binding's layout
  validation put six layouts in one arm and sized them all by `shape.element_count()`,
  which is true of row-major and column-major and false of the other four: a tiled layout
  stores whole tiles including boundary padding, a Morton layout its whole
  `2^Σ morton_bits` cube, a strided layout the span its strides reach. A Morton `[3, 3]`
  tensor with two bits per dimension was accepted with 36 bytes though its own code for
  logical `[2, 2]` is 12 — a read starting at byte 48. `hurray_core::LayoutDescriptor::buffer_element_count`
  already computed every one of these correctly and was simply not called; it is now.

  An element's width is part of that extent. For an **extension** element type the generic
  element-type table reports a `0` bit-width sentinel, so Tier 3 sized every such buffer at
  zero bytes and waved an empty one through; the width lives in the extension section,
  which `metadata.md` § Extension Type Section requires a reader to size from even when it
  cannot interpret the type. The section now reaches the validator, and
  `ExtensionTypeDescriptor::buffer_size_bytes_checked` gives it the same overflow
  guarantees as the generic path.

  Buffer sizes are now checked in **one** place. `hurray.Tensor` also compared the first
  buffer against the logical element count, a weaker predicate over the same fact that
  disagreed with the layout in both directions: too small for a padded layout, and too
  large for a broadcast one, where a zero stride stores one element for many indices — so
  a valid broadcast descriptor (`strides=[0]` over `[2]`, four bytes) was rejected outright.
  That check is gone; the layout's own extent answers the question.

  A layout can also point outside its buffer without being the wrong size: negative strides
  are valid, but a layout reaching backwards needs a `byte_offset` past the reversed extent,
  and this constructor places element `[0, …, 0]` at byte `0`. Such a layout is now
  rejected rather than emitted — `strides=[-1]` over `[2]` put logical element 1 four bytes
  *before* the buffer, which no buffer size could ever fix. A reversed axis of extent `1`
  reaches nothing and is unaffected.

  An **empty** tensor's data buffer is also checked for equality rather than as a lower
  bound, which `data-model.md` § Empty Tensors requires: size `0`, and "no unused storage
  that a layout does not itself require". Emptiness is read from the shape directly rather
  than from an element count, which is a product: `[2^32, 2^32, 0]` is empty, and its
  product overflows `uint64` before it reaches the zero. Exactness never *lowers* a
  requirement the layout already stated, which is the other half of the sparse rule below.

  Where the **specification** states no extent for a descriptor whose addressing formula
  still places elements — a strided tile grid, a recursive tiling that does not divide its
  parent, unequal `morton_bits` ([#289](https://github.com/pgillet/hurray/issues/289),
  [#291](https://github.com/pgillet/hurray/issues/291)) — the descriptor is now **refused**
  rather than measured against its logical element count. That count is not a floor for
  such a layout: a tile grid with `outer_strides = [4, 1]` over `[3, 3]` addresses byte 80
  where the element count implies 36 bytes in total, and a negative outer stride reaches
  before the buffer entirely. An unresolved specification question is a reason to refuse a
  descriptor, not a reason to accept a buffer known to be too small. The exception it names is the one case where that
  number is not zero — a block-paged `page_pool` is a function of `num_pages` and
  `page_size` rather than of `shape[0]`, so it survives a batch holding no sequences and
  must then be satisfied exactly. `docs/impl/python-bindings.md` now scopes its own
  over-sized-buffers permission accordingly, which is the contradiction the issue surfaced.

- **`hurray-core` never applied a layout's own rules at construction or decoding**.
  `LayoutDescriptor::validate_against_shape` holds every rank and shape rule a layout
  states, and neither `TensorDescriptor::new` nor `decode` had ever called it — so those
  rules were enforced for a caller going through the Python binding and for nobody else. A
  CSR descriptor of rank 3, or one claiming a stored entry at a coordinate that does not
  exist, was accepted by core and by the wire decoder. Both paths now apply it, which is
  also what makes the sparse bound below reachable from anywhere but Python.

- **`hurray-core`: a sparse layout could declare more stored entries than the shape has
  coordinates** ([#347](https://github.com/pgillet/hurray/issues/347)). `nnz` counts stored
  entries, each occupying a logical coordinate, and `layouts/coo.md` § Storage Invariants
  forbids storing one coordinate twice — so `nnz` is bounded by the shape's coordinate
  count by pigeonhole, which needs none of the index data to see, and is `0` for an empty
  tensor (ADR-007 decision 6). `validate_against_shape` now enforces both.

  This is what the buffer-size rules could not reach. An empty tensor's data buffer is
  sized to exactly zero bytes, so a COO descriptor claiming one stored entry was satisfied
  by an **empty** values buffer — and `Tensor.values` then handed out a one-element
  `float32` view backed by no bytes at all, which a DLPack consumer would read. Three of
  `hurray-core`'s own tests asserted that `nnz = u64::MAX` over a 100×100 shape was
  structurally valid; they now assert the bound that makes it impossible.

  A shape that is both empty and dynamic is covered too: `element_count` reports `None` for
  any shape carrying a dynamic dimension, so the coordinate bound alone would have skipped
  `[0, None]` — and an unresolved dimension cannot add a coordinate to a shape that has
  none. Emptiness is asked separately, and first.

- **`hurray-python`: an overflowing size computation disabled the check it was making**
  ([#332](https://github.com/pgillet/hurray/issues/332), external review of PR #330 § 4.2).
  The per-buffer minimum was an `Option<u64>` in which `None` meant two different things —
  *this layout states no size for this buffer*, which is legitimate for a CSF interior
  level whose length is data, and *the arithmetic overflowed* — and the Tier 3 loop skipped both.
  The more extreme the descriptor, the less it was validated: a block-paged pool of `2^61`
  pages × 8 slots received no size check at all, though its `uint4` requirement of `2^63`
  bytes is one a `uint64 byte_size` names comfortably. The minimum is now a four-way
  `Minimum` — unstated, a bound (`0` included, as a real requirement rather than an absent
  one), and *unsatisfiable*, for a requirement beyond `uint64` that no buffer table can
  ever declare — computed in `uint128` and narrowed once at the end.

  Two more answers were being collapsed into "no minimum stated", and both are now their
  own: a **dynamic** dimension, where the extent is not stated *yet* (the paged pool used
  to multiply `DYNAMIC`'s `0xFFFF…FFFF` in as a concrete dimension and report a
  requirement no buffer could meet), and an extent the implementation **cannot compute**,
  where core's own addressing arithmetic overflows the width it is carried in. The second
  is refused rather than skipped: strides `[2^62]` over a shape of `[3]` need `2^63 + 1`
  bytes — three elements, and a requirement `uint64` names comfortably — which core cannot
  reach through its `int64` offsets, and a 3-byte buffer used to satisfy it
  ([#343](https://github.com/pgillet/hurray/issues/343) is the real fix; refusing is the
  honest stopgap).

- **`hurray_core::buffer_size_bytes` overflowed on whole-byte types**, having documented
  that it does not. The `bit_width >= 8` branch multiplied in `uint64` while the doc comment
  promised "128-bit intermediate arithmetic to avoid overflow for large `element_count`" —
  so `float32` over `2^62` elements panicked in a debug build and wrapped in a release one,
  understating a buffer requirement by `2^64` bytes. Both the generic function and
  `ExtensionTypeDescriptor::buffer_size_bytes` now compute in `uint128` and **saturate**,
  which is the safe direction for allocating a buffer or checking one, and the new
  `buffer_size_bytes_checked` reports the overflow instead for callers that must tell
  "enormous" from "not representable" — the distinction `hurray-python`'s validator needs.
  It takes the count as `uint128`, because a count that overflowed a `uint64` intermediate
  can still have a byte size `uint64` holds — and it is checked across that whole domain,
  which it was not when first written: a `u128` count multiplied by a width overflows
  `u128` too, so `2^126` `float32` elements panicked inside the function whose purpose is
  to report that overflow. Every branch is now `checked_mul`, and the sub-byte branch
  divides before it multiplies, where it cannot overflow at all.

- **`hurray-python`: an impossible allocation size reached `Vec` instead of the caller**
  ([#332](https://github.com/pgillet/hurray/issues/332)). `hurray.zeros` and its siblings
  sized their buffer from `element_count().unwrap_or(0)` and the saturating helper, so a
  shape whose product left `uint64` allocated **zero** bytes and built a tensor with an
  empty buffer, and a byte size past `uint64` arrived at `Vec` as `usize::MAX`. All the
  allocating constructors now resolve their size through one checked path that raises
  `hurray.BufferError` for a count beyond `uint64`, a byte size beyond `uint64`, and a size
  no `Vec` can hold. A size the machine merely does not have still aborts, which is
  [#346](https://github.com/pgillet/hurray/issues/346).

  `arange`, `linspace` and `eye` derive their own element counts rather than taking a
  shape, and each multiplied that count by an element width with no check at all:
  `hurray.eye(1, 2^62, k=-1)` wrapped to a zero-length buffer in a release build and then
  built a **non-empty** tensor over no bytes, because the negative diagonal wrote nothing.
  All three are checked now. So are the public size queries: `hurray.buffer_size_bytes`
  and `ExtensionType.buffer_size_bytes` return the exact size or raise, where they used to
  answer `2^64 - 1` to a question whose answer is `2^64`. The Rust helper keeps its
  documented saturation — and its doc comment no longer claims that saturation is *safe*
  for sizing a buffer, since a buffer declaring `u64::MAX` compares equal to a saturated
  requirement that was really larger.

- **`hurray-core`: emptiness was answered after arithmetic that emptiness makes
  unnecessary**, in three places, each of which made the answer depend on where the zero
  dimension sat. `Shape::element_count` multiplied left to right, so `[2^32, 2^32, 0]`
  overflowed before reaching the zero and returned `None` — `Tensor.size` then reported
  "unknown" for a statically empty tensor, and the allocation guard rejected `hurray.zeros`
  of a shape needing no allocation at all. `element_offset_span` and `buffer_element_count`
  computed strides first, and row-major strides are products of the *trailing* dimensions,
  so `[0, 2^32, 2^32]` overflowed where the same dimensions with the zero last did not:
  `hurray.Tensor(b"", float32, [0, 2^32, 2^32])` was refused while `hurray.zeros` of it
  succeeded. A fourth: `addressing::tiled::buffer_elements` asked whether the spec sizes
  the tiling before asking whether the tensor is empty, so an empty tensor's validity
  depended on its tiling subtype — a strided tile grid over `[0, 2]` was refused, though a
  grid with no tiles places none. All four ask first now.

  Asking first must not skip the checks that are *not* arithmetic, which the first version
  of this did: `element_offset_span` over an empty shape returned a span without looking at
  the stride vector, so a strided layout of the wrong rank stopped being an
  `IndexRankMismatch`. Structure is validated, then emptiness answered, then arithmetic
  attempted — in that order, which is also the order of what each step costs. A zero dimension is now answered before the product is taken.

- **`hurray-python`: three unchecked arithmetic paths behind public accessors**. `row_ptr`
  and `col_ptr` compute `shape[axis] + 1` entries, and `DYNAMIC` is `u64::MAX`, so an
  unresolved dimension wrapped to a zero-length view in a release build and panicked in a
  debug one — `data-model.md` § Dynamic Dimensions forbids sizing a buffer from one at all,
  and both accessors now say so. `eye`'s diagonal offset was `i as i64 + k`, which
  overflows for `k` near `i64::MAX` where the answer is simply an all-zero matrix; the
  diagonal's intersection with the matrix is now computed once in `i128`, which also stops
  the loop walking every row of a matrix whose diagonal misses it entirely. And DLPack
  export narrowed both halves of its metadata unchecked. A column-major stride product can
  leave `int64` — `[2^32, 2^32, 0]` implies `2^64` for its last axis — and so can a single
  **dimension**, since Hurray carries extents as `uint64`: `2^64 - 2` became `-2`, and an
  unresolved dimension was emitted as `-1` for "ask later", which DLPack has no convention
  for and a consumer reads as an extent. All three now raise `hurray.UnsupportedError`. A
  *descriptor* may state an unresolved or very large shape and `__hurray__` carries it
  unchanged; a **data capsule** publishes an extent somebody will read, which is the
  distinction `docs/impl/python-bindings.md` § Dynamic dimensions now states.

  A component view also refuses a shape with an unresolved dimension, and a count that
  collides with the `DYNAMIC` sentinel. The shape of a *view* is the extent its consumer
  will read, so "not yet known" is not a size it can be handed; the parent descriptor may
  carry dynamic dimensions, and materializing a component from one is where that stops.

- **`hurray-core`: a quantized axis could be a dynamic dimension**. Every axis-bearing
  scheme requires `shape[axis]` to be resolved, since the parameter count is a function of
  it (`per-channel-affine.md` § Validity Constraints and the same line in
  `per-block-affine.md`, `nf4.md`, `mxfp.md`). A descriptor quantizing along an unresolved
  axis was accepted. A dynamic dimension the scheme does *not* quantize remains valid.

- **`hurray-transcode`: a per-block affine or NF4 tensor with a partial trailing block
  converts** ([#318](https://github.com/pgillet/hurray/issues/318)). The crate refused one
  while the specification left the padding's position open; `per-block-affine.md § Partial
  Trailing Blocks` has since settled it, and what it costs is nothing — a block groups
  logical indices and "imposes no storage arrangement of its own", so every element's
  address comes from the layout exactly as for an unquantized tensor and the partial block
  needs no storage beyond its valid elements. The refusal is gone in both directions, and
  the scale array holds one entry per block, the partial one included. MXFP still permits
  none, which is its own validity rule.

- **Specification: a quantized block-paged tensor's parameter array had three
  incompatible definitions** ([#325](https://github.com/pgillet/hurray/issues/325),
  ADR-046, `layouts/block-paged.md`). § Per-page-slot parameters stated, for any quantized
  block-paged tensor, a scale array of `num_pages * page_size` entries selected by
  `(physical page, slot in page)`. § Per-scheme composition then permitted per-channel
  affine on axis 1 or 2, whose count is `shape[axis]`, and claimed that per-block affine's
  parameters "coincide exactly" with the per-page-slot ones. They do not: per-block affine
  gives one parameter per `(page, head, dim)`. And per-tensor affine references no buffer
  at all, so the rows describing one did not apply to it either.

  The counts disagreeing is the visible half. The dangerous half is that where they agree
  numerically — `page_size == num_heads * head_dim` — the two **selection functions** still
  differ, so two conforming readers dequantize one element with different parameters while
  every buffer is at its expected byte size. No size validation can detect that.

  The three subsections are replaced by one, § Paged-Axis Quantization Parameters, resting
  on a single substitution: on the paged axis, every quantity the active scheme derives
  from `shape[axis]` is derived from the storage extent `pool_extent = num_pages *
  page_size` instead. A block-structured scheme's parameters are therefore provisioned per
  **physical** page — `N = num_pages * num_heads * head_dim`, selected page-major by
  `(phys_page * num_heads + h) * head_dim + d` — which is what keeps every alias of a
  shared page numerically identical, and what makes a page's parameters one contiguous run
  as its values already are. ADR-046 records why the faithful transpose of per-block
  affine's own ordering was rejected.

  Three further defects fell out of the same reading. `per-block-affine.md` and `nf4.md`
  bound `block_size` by `shape[axis]`, and `mxfp.md` requires `shape[axis]` to be a
  positive multiple of `block_size`; on the paged axis all three now evaluate against
  `pool_extent`, without which a batch holding fewer tokens than one page is rejected
  although its pool is well formed. An empty batch (`num_seqs = 0`) does **not** by itself
  empty the parameter array, provisioning following `num_pages` rather than `num_seqs` —
  though `N` is a product, so an empty `num_heads` or `head_dim` does empty it even when
  the quantized extent is positive. And parameters are provisioned
  for pages no block-table entry names, so a writer must fill every entry with a value the
  active scheme considers valid — zero-filling a spare page's scales produces a `0.0` that
  per-block affine forbids and that is MXFP's reserved NaN byte `0x00`. NF4 permits a zero
  scale, an all-zero block's absolute maximum being zero.

- **Specification: `float6_e2m3`'s largest finite value is 7.5, not the 3.75 printed beside
  its own formula** ([#309](https://github.com/pgillet/hurray/issues/309),
  `element-types.md § Sub-Byte Floating-Point Types`). `(1 + 7/8) × 2^(3-1)` is 7.5, which
  is also what OCP MX v1.0 § 5.3 — the normative reference the same sentence names — gives,
  and what the sibling 6-bit and 4-bit formats' stated maxima are consistent with. One
  printed value was wrong.

  It is load-bearing rather than cosmetic: the largest finite magnitude is what a finite
  out-of-range value **clamps to** in a format with no infinity, so an implementation
  trusting 3.75 converted 5.0 to 3.75 where a conforming one keeps it exactly — a
  disagreement on ordinary data, not at an edge. No crate was affected:
  `hurray-transcode` derives each format's maximum from its four defining facts and pins
  it against OCP, so it already implemented 7.5.

- **A sink that closes before an item's first byte no longer poisons the writer**
  ([#265](https://github.com/pgillet/hurray/issues/265), ADR-041 § 6b). Both write cores
  retired themselves unconditionally when a driver declared the sink closed, so a sink that
  accepted *nothing* was recorded as `Unusable::IncompleteOutput` — the state of a genuinely
  truncated item. The effect was right either way, since a writer whose sink is gone cannot
  write again, but the recorded reason is consumed downstream as a claim about the peer:
  `hurray.aio.StreamWriter` told callers an earlier item had put bytes on the wire and left
  the stream truncated at the peer, and directed them to notify that peer or replace the
  connection — for a sink that had taken no byte of it. The C surface inherited the same
  classification, against the contract `c-ffi.md` already stated for both writer surfaces.

  The "nothing emitted" predicate is now the only thing that decides, which is what the
  `torn` flag has always been for: an item with a byte accepted is torn and the core stays
  poisoned, and an item that emitted nothing leaves the core exactly as it was — the same
  item, in a file under the same name, may be submitted again. `report_sink_closed` ends the
  operation and records nothing of its own. `Unusable::IncompleteOutput` now describes one
  state rather than two, and its message says which.

  Behavioural change for anyone driving the sans-io cores directly: a driver that relied on
  `report_sink_closed` to retire the core MUST consult `emitted()` itself.

## [0.2.0] - 2026-11-11

### Added

- **`hurray-ffi` — composites across the C stream and file surfaces**
  ([#258](https://github.com/pgillet/hurray/issues/258), ADR-041 § 10, closing the last
  open question that ADR carried). C has no sum type, and a composite is one: a tensor, or
  a head whose members are composites in turn. It now crosses the boundary as the shape the
  **format itself** carries — a head followed by its members, in preorder, with every node
  declaring how many of the nodes after it are its direct members. Nesting is that one
  column, and walking a composite from C is a loop with a stack of counts.

  `hurray_reader_next_item` is the assembled view of a stream, beside the flat
  `hurray_reader_next_tensor` that is unchanged — one core, two views.
  `hurray_file_reader_read_composite` reads a group by its head's name.
  `hurray_writer_write_composite` and `hurray_file_writer_write_composite` take the node
  array; the whole tree is validated before a byte reaches the sink, and the payload slices
  stay borrowed from the caller throughout. `HurrayItem` owns a whole subtree and
  `hurray_item_destroy` releases it in one call.

  A preorder array rather than a tree of pointers, and the reason is not ergonomics: a
  pointer tree crossing an ABI can be cyclic, and a walker on either side loops forever on
  one, while an array with member counts cannot describe a cycle. The `kind` tag is not
  redundant with the count, because the composite layout permits a head declaring zero
  members. Flat tagged structs rather than unions, as `HurrayKvValue` already is.

  With this, every row of the streaming and file table is ✅ in all three columns.

- **`hurray-ffi` — `HURRAY_ERR_NOT_COMPOSITE`**, for a composite read of a name that is a
  plain tensor, and for a composite write headed by one. Its own code for the reason
  `HURRAY_ERR_NOT_FOUND` has one: it is a question the caller asked wrongly, and nothing
  about the stream or the file is wrong.

- **`hurray-ffi` — `HurrayReaderOptions::max_composite_depth`**, the nesting limit a reader
  enforces on an untrusted stream. Pass `0` for the default of 64. It bounds the assembler
  rather than the byte machine, so `hurray_reader_next_tensor` is unaffected by it.

- **`hurray-python` — an `asyncio` surface: `hurray.aio.StreamReader` and
  `hurray.aio.StreamWriter`** ([#252](https://github.com/pgillet/hurray/issues/252),
  ADR-041 § 9, ADR-042). `async for item in hurray.aio.StreamReader(sock)` and
  `await writer.write(tensor)`, driven by Python's own event loop — there is no Rust
  runtime in the extension to bridge to. Same cores as the blocking surface, so the bytes
  are identical and either reader reads either writer's output; composites cross it whole,
  as one item. The driver is `hurray/aio.py`, checked-in Python source, which also makes
  the wheel a mixed Rust/Python package for the first time (the import path and every
  module identity are unchanged).

  Every `await` waits for the **descriptor** to become ready and never for a transfer: the
  transfer and its byte-count report happen in one synchronous call, which is what makes
  cancellation safe rather than merely unlikely (ADR-041 § 6a). So a read cancelled
  mid-tensor resumes on the same reader, and a write cancelled mid-item **poisons** the
  writer rather than silently truncating the stream at the peer — a fresh writer over the
  same connection is not a recovery, and the error says so. A write cancelled before its
  first byte leaves the writer intact and the item re-writable.

  Descriptors only, and so Unix-only (the same boundary as issue #215): the argument must
  be an object whose `fileno()` an event loop can poll — a socket or a pipe. A path,
  `bytes`, or a regular file is refused, naming the blocking class to use instead. There is
  deliberately **no async file API**: asyncio has no asynchronous random access, so one
  would be the synchronous API with a thread behind it, which `asyncio.to_thread` already
  expresses at a visible cost. See the cookbook's *Streaming Without Blocking*.

- **`hurray-io`** — `FileWriterCore::poison` is public. A composite group spans several
  write operations, so retiring the core when one begins and does not finish is the
  *driver's* decision, not the core's — and ADR-041 § 1 puts drivers at the edge, which
  for every binding but one means another crate. `WriteOp::mark_unusable` already covered
  the single-operation case; this covers the group.
- **`hurray-python`** — the frozen stream and file corpora in `hurray-io/tests/fixtures/`
  are now read through the Python surface too (`test_wire_compat.py`), alongside the Rust
  and C readers that already read them.
- **`hurray-io`** — a **random-access core for the file container**, so the `HRRYFILE`
  format can be read and written with no runtime linked (ADR-041 §§ 1, 7). Where the
  stream core is fed forwards, `FileReaderCore` is asked by *range*: it names the bytes
  `[offset, offset + len)` it needs — the trailer at `file_size - 40`, the index located
  from it, then one descriptor or buffer at a time — and the driver seeks there and reports
  how many arrived. `FileWriterCore` emits one forward pass, accumulating the footer index
  as tensors go out, and offers each payload **in place**: borrowed, one stretch at a time,
  never assembled, and never retained once the item is written. Padding is emitted from a
  shared zero page rather than materialised, so a 2 MiB `data_buffer_alignment` costs no
  2 MiB buffer. Each buffer a read returns is allocated at the alignment its handle
  *declares*, and the memory handed out is the memory the transport filled — the same
  `DestinationAlloc` seam the stream core uses, so a binding can still supply its own
  allocation. `flatten_composite` validates a composite tree and returns the order its
  tensors go on disk, which is what replaces the writer's recursion with an explicit stack.
  Runnable as `cargo run --example sans_io_file`; see
  [Random Access Without a Runtime](docs/cookbook/random-access-without-a-runtime.md).
- **`hurray-io`** — `hurray_io::file` is no longer gated on the `tokio` feature. Only
  `file::reader` and `file::writer` are, mirroring `stream`, so the container format,
  `KvValue`, `IndexEntry` and both cores are available to a consumer with no async runtime
  — which is what the C file surface will be built on.
- **`hurray-ffi`** — blocking stream read and write over a caller-supplied **transport
  vtable**, so a C consumer can finally obtain a tensor rather than only decode one handed
  to it (ADR-041 § 8). `HurrayReader` and `HurrayWriter` stop being empty forward
  declarations and become real handles: `hurray_reader_new` / `hurray_reader_next_tensor`
  / `hurray_reader_destroy` and `hurray_writer_new` /
  `hurray_writer_write_tensor` / `hurray_writer_destroy`, each over a `HurrayTransport`
  of caller callbacks — `read`, `write`, and an optional `release` for the context pointer
  Hurray never frees. Not a path and not a file descriptor: a vtable composes with a
  socket, a pipe, a memory span, or the caller's own object. The callbacks block; nothing
  inside Hurray does, because the decoding is `hurray-io`'s sans-io core and the C handles
  are a second driver for it. **No async runtime is linked into a C consumer's binary.**
  Payloads are passed as borrowed `HurrayIoSlice` values and are not retained after the
  call; each buffer a reader returns is allocated at the alignment its buffer handle
  *declares* and written into directly by the transport, so no copy of a payload happens
  after that write. Flat tensors only — composites and file containers are not reachable
  from this surface yet.
- **`hurray-ffi`** — blocking **`HRRYFILE` read and write** over the same transport
  vtable, so a C consumer can load one tensor out of a model file by name with no runtime
  linked (ADR-041 §§ 7, 8). `HurrayFileReader` opens a container — header, trailer, footer
  index, KV section — and then answers `hurray_file_reader_tensor_count` /
  `..._tensor_name` from the index without reading tensor data at all;
  `hurray_file_reader_read_descriptor` decodes one descriptor so a loader can decide
  whether it wants the tensor, and `hurray_file_reader_read_tensor` reads exactly the
  ranges that one tensor occupies. `HurrayFileWriter` emits one forward pass:
  `hurray_file_writer_new` (which writes the 64-byte header),
  `hurray_file_writer_write_tensor` per tensor, then `hurray_file_writer_finish` for the
  KV section, index and trailer. The vtable grew two callbacks for the read side —
  **`read_at(ctx, offset, dst, len, &filled)` and `size(ctx, &size)`** — because a
  container is *addressed* rather than consumed: its trailer sits at `size - 40`, and
  every request the core makes is absolute. That is also what makes a failed range read
  retryable in a way a stream read is not: re-issuing it reads *the same bytes*. A file
  writer needs only `write`. Flat tensors and the KV section; composites are not reachable
  from this surface yet. Runnable as
  `cargo run --example file_vtable -p hurray-ffi`, with C tabs on
  [Random Access Without a Runtime](docs/cookbook/random-access-without-a-runtime.md).
- **`hurray-ffi`** — the **KV metadata section in both directions**, through one tagged
  `HurrayKvValue` (and `HurrayKvEntry`) used for reads and writes alike, with the
  `HURRAY_KV_*` kinds being the section's own wire tags. An entry a reader hands back can
  be passed straight to another file's `hurray_file_writer_finish`, so copying a model's
  metadata from one container to another needs no transcription. All seven value kinds,
  arrays included.
- **`hurray-ffi`** — two status codes for the file surface: `HURRAY_ERR_NOT_FOUND` for a
  name that is not in the index — the one file-read failure that is a question rather than
  a defect — and `HURRAY_ERR_INVALID_FILE` for the container-format family. Bad magic and
  an unsupported container version keep reporting `HURRAY_ERR_INVALID_MAGIC` and
  `HURRAY_ERR_VERSION_MISMATCH`, which say more.
- **`hurray-ffi`** — `HurrayTensor`, a handle owning a descriptor **and** its buffers
  ([#174](https://github.com/pgillet/hurray/issues/174), the half of it a stream read
  forces). A tensor is that pair, and a consumer holding only one half has either bytes it
  cannot interpret or a description of bytes it does not have.
  `hurray_tensor_descriptor` and `hurray_tensor_buffers` hand back borrowed handles, and
  `hurray_tensor_destroy` releases both in one call whose order cannot be got wrong. The
  native-protocol capsule still carries a `HurrayBufferList` (ADR-030 § 2), so #174 stays
  open for that half.
- **`hurray-ffi`** — seven status codes for the stream surface:
  `HURRAY_ERR_TRANSPORT`, `HURRAY_ERR_SINK_CLOSED`, `HURRAY_ERR_UNEXPECTED_EOF`,
  `HURRAY_ERR_CORE_UNUSABLE`, `HURRAY_ERR_LIMIT_EXCEEDED`, `HURRAY_ERR_INVALID_STREAM`,
  and `HURRAY_END_OF_STREAM`. The last is the **first positive** status: a stream ending
  is not a failure, so consumers test for errors with `status < 0` rather than
  `status != HURRAY_OK`.

- **`hurray-ffi`** — descriptor field reads, completing Compliance Level 1 for the C
  surface and giving it the five optional sections. A consumer handed a CSR descriptor
  could previously read `layout_tag == 0x07` and nothing further — not `nnz`, not which
  buffer held `row_ptr` — and one handed a quantized tensor learned nothing about the
  scheme at all, so the C surface was effectively dense and unquantized. A field is now
  named by a `HurrayDescriptorField` identifier whose high half-word says which
  sub-object it addresses — layout payload, quantization, statistics, shard, extension
  type, composite member — and read through five typed accessors:
  `hurray_descriptor_field_u64`, `..._i64`, `..._f64`, `..._u64_array` and
  `..._i64_array`. That covers every layout-specific field of all twelve layouts and
  every field of all five sections. Two new status codes,
  `HURRAY_ERR_FIELD_NOT_PRESENT` and `HURRAY_ERR_FIELD_NOT_APPLICABLE`, keep an absent
  optional field distinguishable from a field belonging to another sub-object; a
  statistic whose `computed_mask` guard bit is clear reads as absent, so a C caller
  cannot read an uncomputed statistic by omitting the mask check. See
  [ADR-039](docs/adr/ADR-039-c-abi-structured-descriptor-fields.md) and
  [ADR-040](docs/adr/ADR-040-c-abi-section-field-identifiers.md).

### Changed

- **BREAKING: C ABI 9 → 10 — one `HurrayTensor` handle; the capsule carries a tensor, not
  a pair** ([#174](https://github.com/pgillet/hurray/issues/174), ADR-043). A tensor is a
  descriptor plus its buffers, and until now the ABI carried two shapes for that: the
  `HurrayTensor` a stream or file read produces, and a `HurrayBufferList` pointer paired
  with a `HurrayTensorContext` context on the native-protocol capsule side. The capsule
  now carries the same handle every other path produces.

  - `HurrayTensor` gained `hurray_tensor_new` (a public constructor), an `abi_version`
    and an opaque `owner` with its release callback, and `hurray_tensor_abi_version`.
  - **`HurrayTensorContext` is deleted**, with `hurray_tensor_context_new`,
    `_abi_version`, `_descriptor` and `_destroy`. That deletion is the break.
  - **The capsule is renamed** `"hurray_tensor_handle"` (consumed:
    `"used_hurray_tensor_handle"`), carries one pointer and **no context**. The rename is
    not optional and is not a counter: the pointer's type changed, and the version that
    would let a consumer detect that now lives inside the pointer, so a shared name would
    be undefined behaviour for a consumer that dereferences before checking.
    `hurray_tensor_abi_version` is normatively the stable first accessor, which is what
    keeps every later version additive and the name one-time.
  - **Teardown is one call.** `hurray_tensor_destroy` releases the descriptor, every
    buffer, and the owner reference. The ordered `hurray_tensor_context_destroy`-then-
    `hurray_buffer_list_destroy` pair is gone, and both halves obtained from
    `hurray_tensor_descriptor` / `hurray_tensor_buffers` are borrows — keep the handle
    alive while reading them.
  - `HurrayBufferList` survives as the **builder**: `new`/`push` accumulates, and
    `hurray_tensor_new` takes ownership of the finished list (on failure it stays the
    caller's).
  - **The descriptor is decoded at construction and only the decoded form is kept.**
    Construction therefore validates — a producer can no longer export a tensor whose
    descriptor does not parse — a null or zero-length descriptor is refused, and the
    encoded bytes are no longer reachable from C. Every descriptor *field* stays readable
    through ADR-039/ADR-040 on the borrowed `HurrayDescriptor *`; what goes is verbatim
    byte forwarding, which a read-produced tensor never had to offer anyway.
  - For Python callers nothing changes: `__hurray__` and `hurray.from_hurray` behave as
    before. For a C consumer or another binding, this is a rebuild and a port.

- **C ABI 8 → 9.** `HurrayReaderOptions` gained `max_composite_depth`, so a v8 consumer's
  struct is one field short of what the library reads. The composite entry points,
  `HurrayItem`, `HurrayItemNode`, `HurrayCompositeNode` and `HURRAY_ERR_NOT_COMPOSITE` are
  additive; the struct is not.

- **`hurray-python` drives the sans-io cores directly; no async runtime is linked into
  the extension** (ADR-041 § 9). `hurray.StreamReader`, `hurray.StreamWriter`,
  `hurray.load`, `hurray.load_kv` and `hurray.save` used to drive `hurray-io`'s Tokio
  drivers through a `block_on` — one runtime per stream object, one disposable runtime per
  file call. They now own a core and move the bytes themselves over `std::io`, with the
  GIL released around the I/O exactly as before. Nothing about the Python API changes, and
  every byte the writers emit is unchanged; `hurray-python` no longer depends on `tokio`
  or asks `hurray-io` for its `tokio` feature. The practical gain beyond the dependency is
  that a composite file write is no longer shaped by the bridge: `block_on` could not be
  called from inside another, so `save` drove the writer one step at a time to keep its
  borrowed node tree out of a nested call. That constraint is gone.
- **A mid-item write failure now poisons `StreamWriter` and `FileWriter`.** Previously the
  failing call reported `Error::Io` and the writer accepted further items; it now reports
  the same error, and the *next* call reports `Error::CoreUnusable`. A failure before an
  item's first byte is unaffected and remains retryable. The C surface loosens to match:
  `hurray_file_writer_write_tensor` no longer documents that a failed file write ends the
  file — it promises what the stream writer already did — and `hurray_file_writer_finish`
  may be retried if it emitted nothing. No symbol, struct or status changed, so the C ABI
  stays at 8.
- `FileWriterCore::header` returns a `Result` and must be driven before any tensor or
  footer, which replaces its previous promise that a driver which forgot it would still
  produce a correct file.
- `FileReader` and `FileWriter` are **drivers** over the new cores, with unchanged public
  signatures and byte-for-byte identical output. Between them they lost 600 lines of
  format logic: no descriptor decode, no offset arithmetic, no padding, no alignment, no
  index or KV parsing remains in either. A corpus of four `.hrry` files written by the
  pre-refactor writer is checked in and only ever read, so the compatibility test cannot
  become an assertion that the code agrees with itself.
- A file write that the sink refuses mid-item is now `Error::SinkClosed` rather than an
  `io::Error` of kind `WriteZero`, matching what the stream writer began reporting in the
  previous pass: a zero-length write is never progress, and a closed sink is a distinct
  signal rather than an error to retry. Both file drivers now drive the transport with
  `read`/`write` rather than `read_exact`/`write_all`, because a bulk helper that fails
  cannot report how many bytes it moved — and that count is the position.
- `FileReader::read_composite` and `FileWriter::write_composite` walk nesting with an
  explicit stack instead of `Box::pin` recursion (ADR-041 § 10). A non-composite name
  passed to `read_composite` is now refused as soon as its descriptor decodes, before its
  buffers are read; the error is unchanged.
- The workspace version is **0.2.0**. `HurrayReader` and `HurrayWriter` were publicly
  constructible unit structs in 0.1.0 and are now opaque handles, which the `0.x`
  convention makes a minor bump.
- `HURRAY_C_ABI_VERSION` is `8`: the header no longer describes the same library. Two
  forward declarations became real handles, `HurrayTensor` joined them, and
  `HurrayTransport` grew `read_at` and `size` — appended rather than grouped beside
  `read`, so a caller using positional initialisation gets null for the new fields instead
  of a release callback where a positional read belongs. A v6 or v7 consumer must relink.
- **A failed file write ends the file**, on every surface. By the time bytes move, a
  tensor has consumed its name in the footer index and staged its descriptor, so a retry
  under the same name would describe a file other than the one on the sink. The C writer
  therefore poisons itself whether the failure landed before or after the first byte; the
  status still distinguishes the two (`HURRAY_ERR_SINK_CLOSED` after, the transport's own
  status before) but the recovery is the same: write the file again from the start. This
  is a documented contract rather than a behaviour change — the underlying sharp edge is
  the Rust driver's too, and is reported as
  [#248](https://github.com/pgillet/hurray/issues/248).
- `hurray_io::Error::InvalidHeader` now maps to `HURRAY_ERR_INVALID_FILE` rather than
  `HURRAY_ERR_INVALID_STREAM` across the C surface. Every site that produces it is in the
  file container, and no C entry point could reach it before this release.
- `hurray-ffi` depends on `hurray-io` with `default-features = false`. The workspace
  dependency carries that default and the consumers that want the async drivers
  (`hurray-python`, the conformance harness) opt in with `features = ["tokio"]` — a
  workspace default of `true` silently overrides a member asking for `false`, which would
  have put tokio in the C library after all.
- The descriptor field identifier type and its accessors are named for the descriptor
  rather than for the layout, now that one identifier space covers both —
  `HurrayLayoutField` is `HurrayDescriptorField`, and the
  `hurray_descriptor_layout_field_*` functions dropped their `layout_` infix. The
  native-protocol capsule check is exact equality, so a capsule produced by an earlier
  build is refused by this one and vice versa.
- `website/check-coverage-matrix.py` now counts a `#define`d `HURRAY_*` constant as
  exported C surface, not only a declared function. The five section rows share their
  accessors with every other sub-object, so their identifier constants are the only
  header evidence specific to each one.

### Fixed

- **`hurray-ffi` no longer reports a caller's invalid composite as an internal error.**
  Every composite-validation variant of `hurray_core::Error` — a member count that
  disagrees with its head, a partition that does not cover its index space, an overlay
  whose base is not first, a head carrying buffers — mapped to `HURRAY_ERR_INTERNAL`, which
  blames the library for the caller's tree. They are layout-structural errors and now
  report `HURRAY_ERR_INVALID_LAYOUT`. No C entry point could run the composite validator
  before composite writes existed, which is why nothing had caught it.

- **`hurray-python` no longer copies a payload out of the core's destination, and no
  longer under-aligns it** ([#253](https://github.com/pgillet/hurray/issues/253)). Every
  tensor read through `hurray.StreamReader` or `hurray.load` was copied into a fresh
  allocation aligned only to the 64-byte floor, so a buffer whose handle declared 4096
  arrived on an address that satisfied 64 — a declaration `buffer-protocol.md § Minimum
  Alignment` makes a promise, and which a consumer's aligned SIMD load may rely on. A
  Python tensor now adopts the allocation the core read into, which is already placed at
  the declared alignment (ADR-041 §§ 2, 5). Two defects, one cause: the alignment is true
  again, and Python stops paying a tensor-sized copy per read — twice the memory and twice
  the traffic on a multi-gigabyte model, for bytes that were already correctly placed.
  `hurray-io` and `hurray-ffi` never paid it.
- A **file write that fails part-way no longer burns its tensor name or strands its
  descriptor** ([#248](https://github.com/pgillet/hurray/issues/248), ADR-041 § 6b). A
  writer core now commits nothing until an item reports written, and becomes unusable at
  that item's first emitted byte. So a write that fails *before* its first byte leaves the
  file completable and the name free — the retry produces a byte-identical file — while one
  that fails after it is terminal, which no forward-only writer could avoid. `finish` is an
  item under the same rule, so a footer that emitted nothing may be written again; that
  turns a wasted multi-gigabyte data write into a complete file, and resolves ADR-041's own
  deferred question about a late `finish` failure.
- `StreamWriter` and `FileWriter` no longer return a mid-item I/O error while leaving the
  core usable. The driver's own comment — "a write that errors put no bytes on the sink" —
  is true per write *call* and false per *item*, so bytes emitted earlier in the same item
  were already gone: `FileWriter` could emit a half-written tensor **and** a clean footer
  index, a self-consistent index over a non-conforming tensor region, with no error raised
  anywhere.
- `FileWriter::write_composite` no longer finishes cleanly over a torn composite group. A
  head followed by fewer than `member_count` members is an invalid file
  (`file-format.md § Composite Tensors`), and a member could fail — including at
  *submission*, on a duplicate name or a buffer-length mismatch — after the head was
  already on the sink.
- `FileReader` no longer panics on a file whose header declares a `data_buffer_alignment`
  of `0` — or any non-power-of-two. The value reached the padding arithmetic as a divisor,
  so a crafted multi-buffer file could divide by zero inside a parser; it is now rejected
  as `Error::InvalidHeader`, which `file-format.md` already required of the field.
- `FileReader::open` no longer trusts an index or KV section's own entry count when
  reserving memory for it, and checks the trailer's `index_offset + index_length` for
  overflow. A crafted footer claiming 2^40 entries in a 1 KiB file asked for an allocation
  that size, and the sum could wrap.
- `FileWriter` no longer pads a composite head's descriptor to `data_buffer_alignment`,
  which `file-format.md § Composite Tensors` forbids: a head declares no data buffer, so
  there is nothing to align. The writer padded before it looked at the buffer table, so
  every head cost a full alignment block — 4 KiB by default, and a model with one
  composite per layer paid that per layer. A head's index entry now records
  `data_offset = descriptor_offset + descriptor_length` with `data_length = 0`, and its
  first member follows at the ordinary 8-byte descriptor boundary. An *empty* tensor still
  declares one buffer of `byte_size = 0` and is still aligned as a buffer. Files written
  before the fix are unaffected on read — every offset comes from the footer index — and
  `tests/fixtures/file/nested_composite_padded_head.hrry` is kept as the 0.1.0 output that
  proves it.
- ADR-038 was on disk but absent from the documentation navigation, so it never appeared
  on the published site.

This release **breaks the C ABI**, from version 9 to 10, which a `0.x` minor bump is what
permits — the `1.x` compatibility contract has not been opened. `HURRAY_C_ABI_VERSION` is
now expected to be in its final pre-1.0 shape: no further break is known to be wanted, and
the two surfaces still missing from C — the Level 2 writer and Level 3 transport — are
additive when they land. The specification also remains **Draft**, so tag assignments are
not yet frozen; [#225](https://github.com/pgillet/hurray/issues/225) is the checklist that
ends both of those sentences.

As with 0.1.0, the [implementation status page](docs/impl/implementation-status.md) is
generated from the code and is the authoritative account of what each crate supports — the
specification describes more than any crate implements.

## [0.1.0] - 2026-09-30

First release. Everything below is new, because nothing preceded it.

### Added

- **`hurray-core`** — tensor descriptor with binary encode/decode; element-type system
  (Tier 1 + Tier 2, sub-byte and private extension types); buffer handle with device and
  memory-class tags and sync modes; quantization descriptors (per-tensor / per-channel /
  per-block affine, NF4, MXFP); and the twelve-layout memory vocabulary (row-major,
  column-major, strided, tiled, Morton, Hilbert, sparse COO/CSR/CSC/CSF, block-paged, and
  composite) with element-address computation.
- **`hurray-io`** — async streaming interchange and the `HRRYFILE` container (named tensors,
  footer index, typed key-value metadata), each with composite-tensor support.
- **`hurray-ffi`** — a stable C ABI over the core types (opaque handles, function table,
  release callbacks).
- **`hurray-python`** — Python bindings (PyO3) with NumPy/DLPack zero-copy interop, sparse
  and SciPy interop, and file I/O.
- **`hurray-inspect`** — a CLI to inspect descriptor files as an annotated hex table.
- A language-neutral **conformance corpus** (`conformance/`) validated by both the Rust and
  Python test suites.
- The full **format specification**, implementation requirements, cookbook, and ADRs,
  published as a versioned documentation site.

### Not implemented

0.1.0 does not implement everything the specification defines. The
[implementation status page](docs/impl/implementation-status.md) is generated from the code
and is the authoritative account; the gaps worth knowing before you depend on this release:

- **Level 3 network transport** — specified in
  [`interchange`](docs/spec/interchange.md), implemented by no crate. None of the message
  types, capability flags, or the RDMA data plane exist anywhere. `hurray-io` implements
  the stream framing and the file container — Levels 1 and 2 — and stops there.
- **`hurray-ffi` reads a descriptor but not every layout.** The C surface exposes the type
  tag, layout tag, rank, shape, byte offset and buffer table; layout-specific fields (CSR
  `nnz`, tile shape, the block table) have no accessor yet, so a C caller cannot interpret
  every layout it can decode. Level 2 (writing) is not exposed at all.
- **Streaming over a file descriptor in `hurray-python` is Unix-only.** Paths, `bytes` and
  the in-memory writer work everywhere; passing an object with `fileno()` raises
  `hurray.UnsupportedError` on Windows.

The specification remains **Draft** at this release, which is what a `0.x` ships against:
the `1.x` compatibility contract has not been opened, and tag assignments are not yet
frozen.

[Unreleased]: https://github.com/pgillet/hurray/compare/0.2.0...HEAD
[0.2.0]: https://github.com/pgillet/hurray/compare/0.1.0...0.2.0
[0.1.0]: https://github.com/pgillet/hurray/releases/tag/0.1.0
