# Transcode Conversion Matrix

Which representation conversions `hurray-transcode` performs, which it performs only after a
survey, which it refuses permanently, and which are not implemented yet. One row per
conversion, with the crate version it became available in.

This page is the versioned counterpart to
[ADR-044](../adr/ADR-044-hurray-transcode-crate.md) § 14. That section audits the
*architectural* surface — for every field of the tensor descriptor, whether it can differ
between two descriptors of the same logical value, and therefore whether a conversion exists
at all. It is deliberately larger than what the crate does, and a reader who needs to know
what works today should not have to infer it from an ADR's audit. Hence this table.

> **Note (non-normative):** No part of this page is normative. The format specification
> requires no implementation to transcode anything — `interchange.md`'s `TRANSCODING`
> capability is a negotiated Level 3 protocol feature, not a conversion requirement. What a
> conforming implementation must provide is in [Compliance](compliance.md); what the
> implementations actually provide is in [Implementation Status](implementation-status.md).
> This page covers one crate's conversion surface, which is neither.

**Status as of this writing:** `hurray-transcode` converts between any two **dense**
layouts — row-major, column-major and strided (reversed axes and broadcasts included),
tiled, Morton and Hilbert — for every element type, packed sub-byte types included; it
re-places a buffer at a different alignment or `byte_offset`; and it converts the
**element type** within the floating-point family, `complex64` ↔ `complex128` included,
within the integer family, and out of `bool` or an integer type into either, under the
arithmetic `element-types.md § Conversion Arithmetic` pins. It converts **quantization** in both directions, for all
five schemes — per-tensor, per-channel and per-block affine, NF4 and MXFP — dequantizing
into a float type and quantizing a float tensor into one, with the parameters either derived
from the data or supplied by the caller; both compose with everything above in one pass.
It **materialises** a sparse tensor — COO, CSR, CSC or CSF — into any of those dense
layouts, composing with the casts and placements above, and validating the source's index
structures as it reads them.
Four dense variants are `deferred` on a specification question rather than on implementation
work, each with its issue below. Every other implementable row reads `deferred`. The rows that read
`refused` are decided and permanent, and the reason is recorded with each.

Unlike [Implementation Status](implementation-status.md), this page is **hand-maintained**.
It is updated in the same pass that adds, gates or refuses a conversion — a matrix maintained
after the fact is a matrix nobody trusts. Whether it can instead be generated from the
crate's own dispatch table, and drift-checked in CI, is an open question for the pass that
writes that table.

**Status vocabulary**

| Status | Meaning |
|---|---|
| `supported` | Planned from descriptors, run from buffers. Available since the version named. |
| `survey-gated` | Supported, but a survey over the data must first establish that the conversion is admissible or size its output. A survey can refuse. |
| `deferred` | In scope, not implemented yet. |
| `refused` | Permanently out of scope. The reason is part of the published surface. |

A `refused` row is a decision, not a gap: re-proposing one means arguing with the reason in
its last column, which is the point of recording it.

## Element types

| Conversion | Status | Since | Governed by |
|---|---|---|---|
| float → float, target with a NaN **and** an infinity (`float64`, `float32`, `float16`, `bfloat16`, `float8_e5m2`) — widening and narrowing alike | `supported` | 0.3.0 | `element-types.md § Conversion Arithmetic`, § 15 |
| float → `float8_e4m3`, which has a NaN and **no infinity** | `survey-gated` | 0.3.0 | § Non-Finite Values — the survey refuses an infinity; a NaN converts to the canonical `0x7F`. |
| float → `float4_e2m1`, `float6_e2m3`, `float6_e3m2`, which have **neither** | `survey-gated` | 0.3.0 | § Non-Finite Values — the survey refuses a NaN and an infinity alike. A *finite* value above the target's largest saturates, which is the clamping `element-types.md` already mandates. |
| float → float where the **source** has neither (`float4_e2m1`/`float6` → anything) | `supported` | 0.3.0 | No source value can be non-finite, so nothing is gated whatever the target lacks. |
| `complex64` ↔ `complex128` | `supported` | 0.3.0 | § Conversion Arithmetic — the component type's rules applied to the real and imaginary parts independently. |
| integer → integer where the target's range contains the source type's **entire** range (`int8` → `int32`, `uint8` → `int16`, `int4` → `int8`, …) | `supported` | 0.3.0 | § Conversion Arithmetic — unconditionally exact, bit width alone not deciding it. |
| integer → integer otherwise (`int32` → `int8`, `int8` → `uint16`, `uint8` → `int8`, `int64` → `uint64`, …) | `survey-gated` | 0.3.0 | § Overflow — an integer type declares no out-of-range behaviour, so neither wrapping nor saturating is the target's own; the survey establishes that the values fit and otherwise refuses with `Error::IntegerOutOfRange`, naming the value. `uint8` → `int8` is the case the width hides: equal width, narrower range. |
| `bool` → any integer type over the `{0, 1}` domain | `supported` | 0.3.0 | § 14a, § Boolean Type — false is 0 and true is 1, and `{0, 1}` is inside every integer range, so no width is a special case. |
| integer → float (`int32` → `float32`, …) | `supported` | 0.3.0 | § Conversion Arithmetic's integer → float row, closing ADR-044's open question: the loss is the target's own rounding, exact below `2^(p+1)`, and a magnitude past the target's range overflows under § Overflow. Needs no survey even for a target without a NaN or an infinity, an integer source being unable to carry either. Not routed through `float64`: `int64`/`uint64` magnitudes need 64 significand bits, so the exact integer is rounded onto the target's grid once. |
| `bool` → float | `deferred` | — | **Governed as of the spec pass that closed [#313](https://github.com/pgillet/hurray/issues/313)**: § Conversion Arithmetic now states false → `+0.0` and true → `+1.0`, exact in every floating-point **data** type and unconditionally admissible, so no survey arises — `float8_e8m0` representing no zero is a scale type, refused at either end on its own grounds. Offering it is [#337](https://github.com/pgillet/hurray/issues/337): the pair reaches the existing integer → float machinery, so what is left is the admissibility decision and its surface, not arithmetic. |
| float → integer | `refused` | — | Without a scale this is quantization with a scale of 1; the scale, the rounding and the zero point belong to `quantization.md` (§ Conversion Arithmetic). |
| reinterpreting a signed integer's bits as unsigned at the same width | `refused` | — | A bit-identical reinterpretation with a different logical value: `-1` and `255` are not the same number (§ 14a). A *value-preserving* same-width conversion is the integer → integer row above, and is survey-gated rather than refused. |
| integer → `bool` | `refused` | — | **Conversion policy, not representation.** `false` is the value 0 and `true` is the value 1 (`data-model.md` § Logical Value and Logical Equality), so an integer tensor whose every element is 0 or 1 *is* logically equal to the corresponding `bool` tensor — a legitimate exact variant this crate declines to produce. `element-types.md § Conversion Arithmetic` governs the conversion conditionally (exact on `{0, 1}`, refused otherwise) and leaves offering it to an implementation. What makes it not worth offering is the width of the target domain: `bool` holds two values, so one element outside `{0, 1}` leaves the tensor with no `bool` form at all, and as a survey-gated conversion it would charge a full pass over the data to discover what the caller almost always already knows. The same objection does not reach `int32` → `int8`, whose domain is wide enough that a survey usually succeeds. `bool` in the other direction carries no condition and is supported above. |
| float → `bool` | `refused` | — | Not governed by § Conversion Arithmetic at all: float → integer is refused outright (below), and no row covers a float source with a `bool` target. Refusing it is therefore not a policy choice but the absence of specified arithmetic — unlike `bool` → float, which the specification now governs and this crate has merely yet to offer (the row above). |
| `float8_e8m0` at either end | `refused` | — | A power-of-two scale type, not a data type: it represents neither zero nor any negative value, and `0x00`/`0xFF` are reserved patterns that invalidate a descriptor storing them (`element-types.md § Float8 Variants`). Deriving one from data is MXFP's quantization step. |
| `float128` at either end | `deferred` | — | [#310](https://github.com/pgillet/hurray/issues/310) — no portable 128-bit float arithmetic: Rust has no stable `f128`, so decoding or encoding one needs a soft-float path, which is its own pass. The bytes still move unchanged under a layout, packing or placement conversion. |
| a complex type paired with a real one, either direction | `refused` | — | `complex64` → `float32` discards a component of the value; the reverse invents one. § Conversion Arithmetic governs neither. |
| any cast of an extension-typed (private) tensor | `refused` | — | The extension descriptor carries enough to size a buffer, not enough to interpret a value (§ 14g). |

The arithmetic of every cast above — rounding mode, overflow, subnormals, signed zero, NaN
payloads — is pinned by `element-types.md § Conversion Arithmetic`, which ADR-044 § 15
preceded and now agrees with.

## Layouts

| Conversion | Status | Since | Governed by |
|---|---|---|---|
| row-major ↔ column-major ↔ strided, any direction | `supported` | 0.3.0 | § 14, `memory-layout.md`, `strided.md` |
| tiled at either end, dense tile grid and dense intra-tile order (`outer_layout` and `inner_layout` in {`0x01`, `0x02`}) | `supported` | 0.3.0 | § 14, `tiled.md` |
| tiled with a recursive inner tiling (`inner_layout = 0x04`) whose tile shape **divides** its parent's | `supported` | 0.3.0 | § 14, `tiled.md § Recursive Tiling` |
| tiled with a strided tile grid (`outer_layout = 0x03`) or strided intra-tile strides (`inner_layout = 0x03`) | `deferred` | — | [#289](https://github.com/pgillet/hurray/issues/289) — `tiled.md § Boundary Padding`'s `total_tiles × tile_elements` does not describe a tile grid placed by arbitrary strides: the tiles may be spaced apart, reversed or overlapping, and the section states no size for any of those. Refused as `UnsupportedConversion` until the specification states one; the addressing itself is unambiguous, so admitting it later is additive. |
| tiled with a recursive inner tiling whose tile shape does **not** divide its parent's | `deferred` | — | [#290](https://github.com/pgillet/hurray/issues/290) — the nested tiling pads inside the tile, so the tile needs more than `product(tile_shape)` elements while § Element Address lays tiles down in slots of exactly that size: consecutive tiles overlap and two logical indices address one element. |
| Morton at either end, with **equal** `morton_bits` | `supported` | 0.3.0 | § 14, `morton.md` |
| Morton with unequal `morton_bits` | `deferred` | — | [#291](https://github.com/pgillet/hurray/issues/291) — `morton.md § Buffer Size` and § Morton Index Computation contradict each other: the index formula leaves holes in the code (bits `[2, 3]` send index `[3, 6]` to 45 where § Buffer Size allows 32 elements), so the two readings disagree about an element's *address*, not just the buffer's size. Choosing one would silently mis-order data for a peer that chose the other. |
| Hilbert at either end | `supported` | 0.3.0 | § 14, `hilbert.md` |
| a padded destination's padding bytes (boundary tiles, unused curve cells) | not written | 0.3.0 | `tiled.md § Boundary Padding`, `morton.md § Buffer Size` — their values are undefined and a reader MUST NOT address them, so the run leaves them as the caller allocated them. The plan publishes the padded size, so a caller that wants them zeroed allocates a zeroed buffer. |
| negative stride → positive stride (axis reversal normalised), and the reverse | `supported` | 0.3.0 | § 14b |
| zero stride materialised (broadcast expanded) | `supported` | 0.3.0 | § 14b |
| repeated axis collapsed back to a zero stride | `survey-gated` | 0.3.0 | § 14b — the survey refuses data that does not repeat along the collapsed axis. |
| a layout conversion of a sub-byte-typed tensor (`bool`, `int2`/`uint2`, `int4`/`uint4`/`float4_e2m1`, the `float6` pair) | `supported` | 0.3.0 | § 14, `memory-layout.md § Sub-Byte Types`, `element-types.md § 6-bit packing`. An element is a bit field, so the engine addresses bits rather than bytes and moves one element at a time. The encoding is carried through unchanged — no canonicalisation of a negative zero or a subnormal — and the unused tail bits of the final packing group are cleared, which `element-types.md` requires. Such a conversion is partitioned as a **single work item**: two elements can share a byte, and the invariant behind parallel execution is that no two items write one byte ([#301](https://github.com/pgillet/hurray/issues/301), [#296](https://github.com/pgillet/hurray/issues/296)). Run batching for packed moves is [#298](https://github.com/pgillet/hurray/issues/298). |
| a layout conversion of a rank-0 (scalar) tensor | `supported` | 0.3.0 | `data-model.md § Scalar Tensors` — one element, and only the affine layouts are valid for it. |
| a layout conversion of an extension-typed (private) tensor, packed or whole-byte | `supported` | 0.3.0 | § 14g — movement and repacking are permitted; only casting is refused. The width and packing come from the type's own descriptor (`metadata.md § Extension Type Section`), which restricts a packed private type to 1, 2 or 4 bits. |
| a **target** whose strides map two indices to one element (`[1, 1]` over shape `[2, 2]`) | `refused` | — | `Error::AliasingTarget`. Two logical indices would share one stored element, so the destination can represent faithfully only those tensors whose values already agree there — and a plan sees descriptors, never values, so the refusal is unconditional: the conversion would lose a value serially, and two work items could write one byte in parallel (§ 1, § 6). `strided.md` § Aliasing permits such a *descriptor* and places no obligation on a writer to materialise arbitrary values into one, which is the refusal this is. A zero stride is the one exception — that is the broadcast collapse above, where the axis is excluded from the output cover and the survey establishes that the discarded indices carried the same value. |
| a target whose strides are injective but not *provably* so, with **three or more movable axes** (`[2, 3, 4]` over shape `[2, 2, 2]`) | `deferred` | — | `Error::TargetNotProvablyDistinct`. With at most two axes of extent above 1 there is no gap left: that case is decided exactly by a `gcd`, so an interleaved two-axis target such as `[2, 3]` over shape `[3, 2]` is **supported**, and `[2, 3]` over shape `[4, 3]` is refused as aliasing rather than deferred. Beyond two movable axes the planning check is a sufficient condition — strides strictly nested by magnitude — which admits every dense layout, every permutation of one, and every padded variant; deciding injectivity there is the bounded subset-sum problem, and recognising more interleavings is a later pass, not a correctness gap. `deferred` here is not a scheduled promise: such a target is **unreachable through negotiation** — a layout preference is one tag byte, so no peer can request a stride vector — and no consumer has asked for one, so this waits for a caller rather than for a release. |
| dense → sparse (COO, CSR, CSC, CSF) | `deferred`, survey-gated | — | § 4, § 7(c) |
| sparse → dense: a descriptor whose buffer table does not match its layout | `refused` | 0.3.0 | Every sparse layout states an **exact** buffer count — 2 for COO, 3 for CSR and CSC, `2·rank+1` for CSF — where `hurray-core` enforces only the minimum, so a table with an entry nothing references is refused here (`Error::InputBufferCount`). Buffer *sizes* are lower bounds, slack being legitimate, with one exception the specification states: a **logically empty** tensor's values buffer must be 0 bytes exactly, `data-model.md § Empty Tensors` permitting no unused storage a layout does not itself require. Both are descriptor-only checks, and `hurray-core` makes them too since [#349](https://github.com/pgillet/hurray/issues/349) — this crate keeps them because a `TensorDescriptor` is a struct with public fields, so a descriptor that never went through `TensorDescriptor::new` can still reach a plan. The sizes come from core's `LayoutDescriptor::buffer_minimums` rather than from arithmetic of this crate's own. |
| sparse → dense: COO, CSR, CSC or CSF materialised into any dense layout | `supported` | 0.3.0 | § 14. The stored entries are enumerated in storage order and scattered at the coordinate each carries, over a fill of the zero every *unstored* coordinate denotes (`memory-layout.md § Stored Entries and nnz`) — so the output is a complete dense tensor and not a scatter over whatever the destination held. Composes with an element cast, a placement and a padded or packed destination in one pass. A stored zero is written like any other entry: a materialisation elides nothing, so a stored `-0.0` arrives as a negative zero and the unstored coordinates as positive ones. Partitioned as a **single work item** — a scatter's addresses are chosen by its data, so no partition of the entries bounds the destination bytes a worker may touch; bucketing them first is a sort, which is the sparse → sparse pass's machinery. |
| sparse → dense where the source's index structure does not conform to its own layout | `refused` | 0.3.0 | A coordinate outside the shape (`Error::SparseCoordinateOutOfBounds`), a duplicate coordinate (`Error::DuplicateSparseCoordinate`), a COO list claiming an order it does not have (`Error::SparseEntriesOutOfOrder`), or a pointer array or CSF tree that contradicts the declared `nnz` (`Error::SparseStructureInvalid`) — the empty CSF tree included, whose every array `csf.md § Storage Invariants` fixes and whose interior levels a descent visits nothing of — each of them data no descriptor check could have caught, so the remedy is a repair rather than a different target (§ 13). Every coordinate is checked **before** it is used to form an address, which is what keeps a scatter inside its destination whatever the index buffers hold. A failed run leaves the destination unspecified but initialised (§ 13), the entries before the refusal having been written. |
| sparse → dense: a duplicate coordinate, whatever the ordering | `refused` | 0.3.0 | `Error::DuplicateSparseCoordinate`. `coo.md` constraint 2 forbids duplicates independently of ordering and § 13 puts one in the *invalid data* family, so detection is not optional. What it costs depends on the layout: a sorted COO list, each CSR/CSC slice and each CSF parent's siblings reveal a repeat through the comparison their own ordering already needs, while an **unsorted** COO list is remembered — one `uint64` pair per entry, sorted at the end, which is `nnz × 16` bytes and an `O(nnz log nnz)` pass, proportional to the entries rather than to the output. The refusal names the later of the two entries in storage order. |
| sparse → dense of a **quantized** sparse tensor | `deferred` | — | A scheme's parameters are selected by the logical coordinate, which a sparse layout keeps in its index structures rather than in the order its values are stored, and `quantization.md` states no slot rule for one. Materialising into quantized storage has a second question of its own — `memory-layout.md § Stored Entries and nnz` requires the quantum whose dequantization reproduces `+0.0`, which a negative affine scale makes unrepresentable. |
| sparse → dense of a `float8_e8m0` tensor | `refused` | 0.3.0 | That type has **no zero**: it is an exponent-only scale whose value is `2^(bits - 127)` over `[0x01, 0xFE]`, and `element-types.md § Float8 Variants` reserves `0x00` and `0xFF`, forbidding them as data values and requiring a reader meeting one to treat the descriptor as invalid. A fill would write exactly that pattern, so the conversion is refused rather than producing a tensor no conforming reader may accept — the same reason the specification excludes this type from `bool` → float. Checked on both ends, a cast being able to change which type the zero is written in. Moving such a tensor between *dense* layouts stays supported. |
| sparse → dense of an **extension-typed** tensor | `refused` | 0.3.0 | A materialisation writes the zero an unstored coordinate denotes, and that value is stated per logical value family — integer `0`, floating-point `+0.0`, complex `(+0.0, +0.0)`. A private type is in none of them, so nothing outside its owner knows its zero ([#348](https://github.com/pgillet/hurray/issues/348)). Moving such a tensor between *dense* layouts stays supported: that writes no value the source did not hold. |
| sparse → dense into a **broadcast** destination (a zero stride over an axis of extent above 1) | `deferred` | — | What makes a collapse value-preserving is a survey establishing that the data repeats along the axis. For a sparse source most of those coordinates are not stored at all, so the question is about the implicit zeros as much as about the entries, and this version answers it for a dense source only. |
| sparse → sparse | `deferred` | — | § 14 |
| block-paged → dense (pages gathered) | `deferred` | — | § 14, § 6 |
| layout conversion of packed elements, preserving the format-defined LSB-first encoding | `supported` | 0.3.0 | § 14, `memory-layout.md § Sub-Byte Types`. Elements are repositioned within the packed destination; packing order is not independently configurable — the format defines one order and carries no field that could select another, so "repacking" only ever arises from a layout change. |
| rank change (reshape) | `refused` | — | Rank is logical: a reshape is a descriptor change, and materialising nothing is not this crate's job ([#113](https://github.com/pgillet/hurray/issues/113), corollary 1). |

Dense → sparse is survey-gated for sizing rather than admissibility: the number of stored
entries is in no descriptor. The same survey is what makes the run partitionable, since each
chunk's output offset is the exclusive prefix sum of the per-chunk counts (§ 6).

Sparse → dense needs no survey of its own — `nnz` is a descriptor field, so the output's size
is known before any byte is read — and it still reads bytes no descriptor describes: the
index structures. They are validated **as they are read**, which is both where the cost
belongs and what the address arithmetic rests on. One family of buffers cannot be sized at
plan time at all: a CSF interior level's `pos` array is as long as the level above it has
nodes, a count living in another buffer (`csf.md § Buffer Size`), so those reads are bounded
one at a time and report `Error::SourceBufferTooSmall` during the run.

## Buffer placement

| Conversion | Status | Since | Governed by |
|---|---|---|---|
| alignment re-placement | `supported` | 0.3.0 | § 5, `buffer-protocol.md § Minimum Alignment`. `Target::alignment`. An alignment is a **lower bound**: a source buffer whose *declared* alignment already meets it is aliased and nothing moves; anything else is a copy into a destination the caller allocates at exactly the published alignment. A request that is not a power of two, or is below the 64-byte minimum, is refused at plan time — including where the source would have satisfied it, since a request becomes the output's own declaration. The alignment is the **buffer's** base address: element `[0, …, 0]` sits `byte_offset` bytes above it, so an element pointer meets the alignment only when the offset is a multiple of it. |
| `byte_offset` rebasing (to offset 0, or packing tensors into one buffer) | `supported` | 0.3.0 | § 14e, `metadata.md § byte_offset`. `Target::byte_offset`. Without a request the plan places the tensor at the source's own offset when the output aliases its buffer, and otherwise at the lowest offset the layout permits (0 unless a stride is negative). A requested offset below that is refused with `Error::LayoutReachesBelowBuffer`; one above it is slack below the tensor, left exactly as the caller allocated it. A packed tensor keeps its encoding, a `byte_offset` being a whole number of bytes. A shift *within* one buffer is not expressible: a run's input is a `&[u8]` and its destination a `&mut [u8]`. Filling one allocation from several plans leaves three things with the caller, a plan knowing only its own conversion: keeping the regions disjoint, reconciling the per-tensor buffer handles — each sized for its own tensor's extent from the start of the buffer, so none is guaranteed to describe the allocation — if that allocation is to be published as one buffer, and noticing that a request the source already satisfies is answered by an alias that writes nothing ([#306](https://github.com/pgillet/hurray/issues/306)). |
| host → device, device → host, pinned-host staging | `deferred` (feature-gated, CI compile-tested only) | — | § 11 |
| on-device repacking (a device kernel that changes layout in place) | `refused` | — | A per-vendor repacking kernel is a kernel; the crate's name is the first argument against it (§ 11). Device → device is explicit composition: device → host, convert, host → device. |

## Quantization

| Conversion | Status | Since | Governed by |
|---|---|---|---|
| quantize: float → per-tensor / per-channel / per-block affine, NF4, MXFP, parameters **derived** | `survey-gated` | 0.3.0 | § 8, § 9, § 15. Always surveyed, and the survey *produces* the plan rather than approving one: the parameters are a function of the data, so a derived per-tensor affine target has no output descriptor to publish until it has run (that scheme's scale and zero point are descriptor fields). The survey refuses a NaN or an infinity, which no scheme's storage represents. Composes with a layout, a placement and a sub-byte destination in one pass. |
| quantize with the parameters **supplied** by the caller | `survey-gated` | 0.3.0 | § 9 — the provenance decides what clipping means. Supplied parameters saturate a value outside the range they describe, and the run reports how many elements were clamped (`RunReport::saturated_elements`); a derived scale cannot clip at all. Still surveyed, for the non-finite question every scheme asks. Refused at plan time where the parameter form is not the scheme's or an array's length is not the slot count. |
| quantize a `float64` source | `survey-gated` | 0.3.0 | § 15's amendment — the value is narrowed to `float32` and the division is `float32`, because a quantized tensor's logical value *is* a `float32`. Rounding once in `float64` would be more accurate and would make the two directions disagree about the value they denote. A value finite in `float64` and not in `float32` has no conforming encoding and **the survey refuses it**, for every scheme and whichever side supplied the parameters — tested by performing the narrowing, since a `float64` just above `float32`'s largest finite magnitude still rounds to a finite one. |
| quantize data whose range no derived scale can reconstruct finitely | `refused` | — | A derived plan must not turn a finite source into an infinite logical value. Quantizing `float32`'s largest finite magnitude into symmetric `int8` picks a scale for which the quantum `127` fits and `127 × scale` overflows; `quantization.md` permits a dequantization multiply to overflow, so the descriptor would be valid, but a *derived* plan denoting an infinity is a fidelity this crate does not promise. Checked for **every scheme** in one place after derivation, through the run's own arithmetic and the specification's own dequantization formula — not per scheme, which is how MXFP came to be left out of it. A **supplied** scale may still reach an infinity: those are the caller's parameters denoting what they denote. Two refusals are distinguished — a scale the type cannot store, and a bounded search that did not find one, where a larger scale may exist. |
| quantize with a `float16` or `bfloat16` per-block scale | `survey-gated` | 0.3.0 | The scale is **canonicalised** into its stored type before any element is quantized, so the encoder divides by exactly what the descriptor publishes; a derived scale is rounded outward *in that type*, and a range needing a magnitude the type cannot hold is refused rather than clamped. The other affine schemes lock `scale_type_tag` to `float32`, where the canonicalisation is the identity. |
| quantize into a **broadcast** destination whose collapsed axis selects the scheme's parameters | `refused` | — | The survey that makes a collapse sound establishes that the source *values* repeat, which for an indexed scheme does not establish that one stored quantum can stand for them: two equal values in different slots need different quanta. Refused at plan time, and only where the collapsed axis actually moves the slot: a per-channel scheme collapsing another axis, **and a block scheme whose whole quantized axis is one block**, both keep every shared index in one slot and convert. Per-tensor affine has no slots to move and is unaffected. |
| quantize into a storage type a scheme forbids, or without naming one | `refused` | — | Each scheme's § Valid Storage Types, enforced through `hurray-core`. The storage type is the output's `type_tag`, which `Target::element_type` names; a quantization target without one would ask for the source's own float type, which no scheme permits. |
| dequantize: any scheme → `float32` or `float64` | `supported` | 0.3.0 | § 7, § 15, each scheme's § Dequantization Formula. Exact: `float32` is what every formula produces and `float64` widens that result rather than recomputing the multiplication — which would be more accurate and a different answer (§ 15). Asked for with a float `Target::element_type`, a quantized tensor's `type_tag` being its *storage* type; composes with a layout, a cast and a placement in one pass. MXFP is pinned to `float32` where `mxfp.md` permits "`float32` (or higher)" ([#276](https://github.com/pgillet/hurray/issues/276)), and an affine difference is computed exactly where the specified `int32` can overflow for `int32`/`uint32` storage ([#319](https://github.com/pgillet/hurray/issues/319)). |
| dequantize → narrower float (`bfloat16`, `float16`, either `float8`, the sub-byte floats) | `supported` | 0.3.0 | § 7 (dequantize, then a narrowing cast — lossy by composition, so the statistics section is dropped). Survey-gated into a target lacking a value the scheme can produce: an affine multiply can overflow to an infinity and MXFP's storage can hold a NaN, while NF4's grid — bounded by `[-1, 1]` times a finite scale — produces neither, so NF4 reaches `float4_e2m1` with no survey at all. |
| a per-block affine or NF4 tensor with a **partial trailing block**, either direction | `supported` | 0.3.0 | `quantization.md § Partial Block Policy` permits one for both schemes, and `per-block-affine.md § Partial Trailing Blocks` settles what it costs — nothing: "a block is a group of logical indices. It imposes no storage arrangement of its own", so every element's address comes from the layout exactly as for an unquantized tensor, and the partial block needs no storage beyond its valid elements. The scale array holds one entry per block, the partial one included. This was `deferred` while that was an open question ([#318](https://github.com/pgillet/hurray/issues/318), closed by the rule above). MXFP permits no partial block and rejects the descriptor, which is its own § Validity Constraints rather than this crate's. |
| dequantize with the scale and zero-point arrays in **one shared buffer entry** | `supported` | 0.3.0 | `quantization.md § Buffer Table Placement Rules` rule 3, read as the concatenation `[scales \| zero_points]` that same rule requires a reader to interpret — its "both arrays start at byte offset 0" is unsatisfiable as written ([#320](https://github.com/pgillet/hurray/issues/320)). A shared entry's size is checked as a lower bound, a separate one's exactly. |
| per-block affine scale in `float16` or `bfloat16` | `supported` | 0.3.0 | `per-block-affine.md § Dequantization Formula` — widened losslessly to `float32` before the multiplication. The other affine schemes lock `scale_type_tag` to `float32` in this version. |
| move a quantized tensor unchanged (a layout, alignment or `byte_offset` change with the scheme carried) | `deferred` | — | § 14c's companion half: the storage buffer is remapped and the metadata buffers are aliased, where a promotion rewrites the metadata and leaves the storage alone. Refused by name today — a quantized source with no target element type — so that it cannot be mistaken for a dequantization. |
| requantization requested as one conversion (a quantized source with a quantization target) | `refused` | — | Refused by name at plan time, naming the two-step route: dequantize to a float type, then quantize that. The loss would be a property of the path rather than of either representation (§ 1), which is the same ground the row below stands on. |
| per-tensor affine → per-channel affine (scale and zero point replicated) | `deferred` | — | § 14c |
| per-channel affine → per-block affine (each channel's scale replicated over its blocks) | `deferred` | — | § 14c |
| symmetric → asymmetric (all-zero zero-point buffer) | `deferred` | — | § 14c |
| per-channel → per-tensor, per-block → per-channel, asymmetric → symmetric | `deferred`, survey-gated | — | § 14c — admissible only if every replicated scale is in fact equal and every zero point in fact zero. |
| requantization (any lossy scheme → scheme) | `refused` | — | The loss would be a property of the path, not of the target, and it compounds. A promotion leaves the storage buffer byte-identical; a requantization rewrites it — that is the test (§ 1, § 14c). |
| NF4 or MXFP ↔ affine, in either direction | `refused` | — | A non-uniform grid and a power-of-two shared exponent have no exact affine equivalent (§ 14c). |
| `scale_type_tag` conversion | `refused` | — | Per-tensor and per-channel affine lock `scale_type_tag` to `float32` in this version of the specification, so there is nothing to convert between; per-block affine permits `float16`, `bfloat16` and `float32`, and rewriting its scale array between them would change the parameters rather than the representation — a requantization by another name (§ 14c, `quantization.md`). Reading all three is supported above. |
| quantization of an extension-typed tensor | `refused` | — | § 14g. |

Quantization parameters this crate derives come from the data through a survey, never from
the descriptor's advisory statistics (§ 8): `metadata.md` forbids a reader from relying on a
statistic for correctness, and a scale derived from an understated `value_abs_max` clips — a
loss the target does not declare, which is the one thing this crate exists not to do. A
caller that supplies its own range gets saturation rather than an error, and the run reports
how many elements saturated (§ 9).

The **forward formulas are the format's** as of the spec pass that closed
[#335](https://github.com/pgillet/hurray/issues/335): `quantization.md § Quantization
Arithmetic` states the affine mapping and `quantization/nf4.md` and
`quantization/mxfp.md` each carry a § Quantization Formula. They state the rules ADR-044
§ 15 had pinned meanwhile, so this crate's arithmetic is unchanged by their landing — with
  one exception the landing itself introduced: a zero-signed source now takes the NF4 code
  whose product is that same zero, where one exists, rather than code `7` unconditionally
  (`quantization/nf4.md` § Quantization Formula). What
stays open is deliberate and the specification says so: **deriving** the parameters is a
writer's own (`quantization.md § Parameter Derivation`), so a writer choosing different
scales is still conforming — given the same parameters, two conforming writers now MUST
produce the same quanta.

A dequantization reads its scheme's parameter buffers alongside the data, and whether those
hold values the scheme permits is **survey-gated**: every scheme but per-tensor affine keeps
its parameters in buffers, so every one of them asks that question before a destination is
touched. A scale that is zero or not finite, a zero point outside the storage type's range
or a reserved `float8_e8m0` pattern is **invalid data** rather than a refusal — nothing is
wrong with the request, and the remedy is a repair.
`quantization/per-channel-affine.md § Validity Constraints` licenses exactly that placement,
permitting a reader to defer the per-element parameter check "to the first dequantization
attempt", and the cost is why it is a survey: one pass over the parameters, paid once
instead of on every call. NF4 is the one scheme for which a zero scale is valid, being a
block's absolute maximum.

## Sharding and composition

| Conversion | Status | Since | Governed by |
|---|---|---|---|
| shard split (one tensor → a shard grid, per ADR-004's shard section) | `deferred` | — | § 14d |
| shard merge (a complete shard set → its parent) | `deferred` | — | § 14d — an incomplete or overlapping set is refused at plan time, from the shard sections alone. |
| composite flatten (head + members → one dense tensor) | `deferred` | — | § 14, ADR-027 |
| composite split (one tensor → a partition composite) | `deferred` | — | § 14 |
| composite split into an **overlay**, `combine_op = replace` | `deferred` | — | § 14h — the target boxes determine every member's values. |
| composite split into an **overlay**, `combine_op = add` | `refused` | — | Infinitely many base-and-correction decompositions sum to the same tensor, so the plan is not a function of the descriptor sets (§ 1, § 14h). A caller that wants a residual overlay knows which residual it wants. |
| overlay materialisation applying `CombineOp` | `deferred` | — | § 14h, § 15 — the composite's logical value *is* the combination, so materialising it preserves that value; layer order follows ADR-027 and the additions happen in the head's element type with no wider accumulator. |

## Surveys and non-plan operations

| Operation | Status | Since | Governed by |
|---|---|---|---|
| statistics survey (the descriptor's statistics section, recomputed on request) | `deferred` | — | § 7 — an exact plan carries the source's section through unchanged today, which needs no pass over the data. |
| data-level validation of a **sparse** source's index structures — COO coordinates and ordering, `indptr` monotonicity and bounds, CSF tree consistency | `supported` | 0.3.0 | § 2, § 13. Made as the structures are read by a run, and available on its own through `ReadyPlan::validate_data`, which makes exactly the same checks and touches no destination — § 13's separate call, for a caller that needs all-or-nothing. |
| data-level validation of block tables, composite partitions and a buffer's actual alignment | `deferred` | — | § 2, § 13 — the conversions that read them are deferred, and `validate_data` is a no-op for every plan that has no such bytes. |
| canonical digest over the logical value | `deferred` | — | § 10 — not published until the algorithm is pinned, probably normatively: a canonical digest two implementations compute differently is worth nothing. |
| byte swap (`to_native` / `from_native`, in place, per buffer by that buffer's own element type) | `deferred` | — | § 12 — not a plan: the distinguishing input is which side of the format boundary the bytes sit on, which no descriptor records. |
| survey of an extension-typed tensor | `refused` | — | § 14g. |

## Not conversions at all

Three descriptor differences look like conversions and are not, because no byte moves. They
are listed so the audit's coverage is visible here too, and they belong to
[#113](https://github.com/pgillet/hurray/issues/113) rather than to this crate:

| Descriptor difference | Why it is out |
|---|---|
| `version_major` / `version_minor` | A descriptor rewrite; corollary 1. |
| `rank` and `shape` reinterpretation (reshape) | Rank and shape are logical; corollary 1. |
| A dynamic-dimension sentinel resolved to a concrete extent | A descriptor-only change, and a plan requires a fully resolved shape — an unresolved one is refused at plan time (§ 14f). |

A request whose plan turns out to be *all aliases* — a target equal to the source, an
alignment already satisfied, a `byte_offset` already zero — is **not** in this table and is
not an error: it is a supported conversion with an empty body, and it succeeds, writing
nothing (§ 5).
