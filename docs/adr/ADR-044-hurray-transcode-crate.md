# ADR-044: `hurray-transcode` — one membership rule, and a plan that is a function of two descriptors

## Status

Accepted (2026-11-18), proposed 2026-11-17

> Accepted after three review passes, which is what the revision notes below record. The
> direction stood throughout; two defects were corrected (an all-alias plan meant two
> opposite things, and the statistics merge was keyed on arity when it needed the cover) and
> five contracts that had been stated only in prose became operational. No implementation
> work has started: the crate does not exist, and the
> [conversion matrix](../impl/transcode-matrix.md) reads `deferred` on every implementable
> row until it does.

The architect pass for [issue #272](https://github.com/pgillet/hurray/issues/272): the
crate boundary against `hurray-core`, the error surface, and the sync-core/parallel-edge
shape, decided before the first line is written. It also resolves that issue's one open
question — **device support is movement-only** (§ 11).

> **The pass was run twice.** § 14's audit found eight conversions the issue's list did not
> name, so the decisions were re-derived against the larger scope rather than left standing
> on the smaller one. Four moved: a plan now publishes each output buffer as **aliased or
> produced** (§ 5), which makes corollary 1 computable rather than merely stated; work-item
> disjointness is an **output** property, not an input one (§ 6); statistics propagation
> needs an **arity** qualifier, because the first pass's rule was written for one-to-one and
> is wrong for a split (§ 7); and a survey can now **refuse** a conversion, which is a sixth
> error family (§ 13). The audit paid for itself before any code was written, which is the
> argument for running it on every pass that adds scope.

> **Then reviewed.** A review of the two passes found one internal contradiction and one
> false claim, and both are corrected here rather than argued with: a plan whose every
> output buffer is an alias was returned as a no-op by § 5 and refused at plan time by
> § 13 — it is now **`Ready` with zero work items** (§ 5), and corollary 1's refusals are
> stated separately from it; and § 7's claim that pairwise merging makes a survey
> independent of the chunking is **true only in exact arithmetic**, so the guarantees are
> now split three ways, with the digest pinned to index order (§ 7). It also found three
> holes where the design was silent rather than wrong, each of which becomes a contract
> here: the **numerical arithmetic** of a narrowing cast, which the spec declares out of its
> own scope and which is now pinned in full (§ 15, finding 5); what the **destinations hold
> after a failed run** (§ 13); and the fact that a `ReadyPlan` reached through a survey is
> **only as true as the bytes the survey read** (§ 4). The first was the expensive one to
> have found after publication, which is the argument for a review pass between the
> architect and the planner. Two smaller things came with it: § 1 now says that "logical
> value" means *the value the format defines*, which is what makes § 14h's `CombineOp::Add`
> an instance of the rule rather than an exception to it, and the versioned conversion
> matrix the audit is deliberately not becomes a documentation deliverable (§ 16).

> **Reviewed again**, and the second review found a third thing that was wrong rather than
> merely unstated. § 7's many-to-one merge is sound only over a **disjoint** cover: an
> overlay's output value is not one of its inputs' values at that index, so a base whose
> maximum is `3` and a correction whose maximum is `5` can produce `7`, and every merge
> built on the union of the input value multisets fails with it. The rule had been keyed on
> arity when the property it needed was the cover, and overlay flatten is now its own arm
> with two free entailments and nothing else (§ 7). Three smaller amendments came with it:
> the derived-quantization no-clipping invariant is established in § 15's arithmetic rather
> than in the reals, which constrains how the scale is rounded and separates an endpoint hit
> from a saturation (§ 9); an alias names `{ input, buffer }` rather than a flat index, which
> a one-to-many or many-to-one plan would otherwise leave ambiguous (§ 5); and § 15 now
> governs an overlay's additions explicitly, in the head's element type, with no wider
> accumulator (§ 15, § 14h). Splitting *into* an overlay also turns out to be admissible for
> `replace` only — `add` leaves the decomposition underdetermined, so § 1 refuses it
> (§ 14h).

> **Reviewed a third time**, with no P1 finding and no architectural change. What the pass
> added is the enforcement side of three contracts that were stated but not operational.
> § 4 now says that **the borrow checker enforces none of the survey-to-run obligation** —
> a plan holds no borrow, by construction — and says **which plans may be reused**: a
> descriptor-only plan any number of times on any conforming buffers, a survey-derived plan
> on the bytes it surveyed and no others. § 9 stops *arguing* that derived parameters cannot
> clip and instead **verifies and widens**: quantize both endpoints through § 15's arithmetic
> and step the scale by an ulp until they fit, which terminates and is testable, with the two
> degenerate ranges (zero-width, non-finite) given named answers. And the routed findings now
> say **which one gates a release** — finding 1 does, because the spec has two incompatible
> readings and the crate must choose; findings 2 and 5 do not, because the spec permits one
> and is silent on the other. Writing § 9's degenerate cases also found a real gap: **a
> survey refuses to quantize data containing a NaN or an infinity**, since no scheme encodes
> either — the first pass had that rule for sub-byte float targets only (§ 15).

**ADR-014** (layout address computation lives in `hurray-core`), **ADR-041 §§ 1–2**
(sans-io core; who owns payload memory) and **ADR-027** (composite composition rules) are
load-bearing here. None of them is amended.

## Context

No crate in this workspace reads a payload byte as a *value*. That is not an accident of
scheduling — it is the shape of the thing. `hurray_core::BufferHandle` carries a
`byte_size`, an `alignment`, a `DeviceTag`, a `SyncMode` and a `MemoryClass`, and **no
pointer**; `hurray-io` moves buffers it never interprets; `hurray-inspect` decodes
descriptors and prints payload bytes as hex. Dequantization appears nowhere in the
workspace. The cookbook page on converting an externally quantized tensor rebuilds a
zero-point plane by hand, in the user's own loop, because there is nothing to call.

Meanwhile the format specifies conversions that no implementation performs.
`interchange.md` § On-the-Fly Transcoding, § Layout Negotiation and § Server Layout
Selection are specified in full and implemented nowhere, and the Implementation Status
page says so: the whole Level 3 section reads `spec-only`. Four consumers are queued
behind the same missing mechanism —
[#110](https://github.com/pgillet/hurray/issues/110) (layout optimization policy),
[#226](https://github.com/pgillet/hurray/issues/226) (Compliance Level 3),
[#111](https://github.com/pgillet/hurray/issues/111) (Redis module) and
[#207](https://github.com/pgillet/hurray/issues/207) (foreign-file scanning) — and each
of them would otherwise grow its own conversion loops.

The risk is not that the crate is hard. It is that "convert a tensor" has no natural
stopping point, and the first thing `CLAUDE.md` says about this project is that it is not
a compute library. So the boundary has to be a rule that can refuse things, not a list
that can be appended to.

## Decision

### 1. The membership rule, and its executable form

The rule, as issue #272 states it:

> An operation belongs in `hurray-transcode` **iff** it changes only the tensor's
> representation, never its logical value — the mapping from index to value is preserved
> exactly, or with a precision loss the **target representation itself declares** — and
> the conversion is fully determined by the source and target descriptors.

With its two corollaries: **anything expressible as a descriptor change alone stays out**
(that is [#113](https://github.com/pgillet/hurray/issues/113) — materialising is in,
annotating is out), and **loss must be a property of the target, not of the path** (which
is what rules requantization out).

**"Logical value" means the value the format defines**, and the rule is relative to that
definition rather than to an intuition about arithmetic. For a dense tensor it is the
element stored at an index; for a quantized tensor it is the value the scheme's
dequantization arithmetic yields; for an overlay composite it is the `CombineOp`
combination ADR-027 defines over the layers. So § 14h's `CombineOp::Add` — which performs
additions — is admitted *by* the rule rather than excused from it, and an operation that
preserves a value Hurray never defined is not admitted at all. The boundary moves when the
format moves, and only then: the clause to argue with, when a future pass wants to widen
this crate, is the format's definition of the value, not this crate's taste.

The rule is not new to this project. `interchange.md` § On-the-Fly Transcoding already
says it normatively for the protocol: "the logical tensor (the values at every index) MUST
be identical before and after transcoding. Only the memory layout changes." This ADR
generalises that sentence to element types and quantization, where the loss is declared by
the target, and gives it a mechanical form:

> **The selection of a conversion and its rules are a pure function of the source
> descriptor and the target descriptor. Its admissibility and its output sizes may require
> the bytes.**

Both halves are load-bearing, and the first pass stated only the first — "a plan is a pure
function of two descriptors" is the sentence § 4's survey family contradicts. The size of a
COO `values` buffer is not in any descriptor, and neither is the fact that every `int32`
value in a buffer fits in `int8`. What *is* a function of the descriptors alone is **which**
transformation is performed and **by what rule**, and that is the half the membership test
needs: an operation whose very choice of transformation depends on the data is reading
values to decide what to compute, which is a compute library's job. A survey never changes
the rule; it establishes whether the rule applies and how much room its output needs.

The first half is also the rule as a type, not as prose. § 4 makes the plan a real object
built from two descriptors and nothing else, so an operation that cannot be planned from
descriptors alone cannot be expressed — a matmul has no plan, `arange` has no source
descriptor, a reshape annotation produces a plan with no work in it, and a requantization
needs to know which path the data took. The clause earns its keep twice: once as the
paragraph a future pass is measured against, and once as the signature that makes the
measurement automatic.

One generalisation, found by the § 14 audit: three operations are not one-to-one — shard
split and composite split are one-to-many, shard merge and composite flatten are
many-to-one. So the rule is over the source and target descriptor **sets**, and its first
half is a pure function of those two sets. Nothing else about it changes; the destinations
of § 5 are already a slice.

### 2. The crate boundary: the first crate that reads payload bytes as values

`hurray-core` **describes**; `hurray-transcode` is the first crate in the workspace that
**reads payload bytes as values**. That sentence is the whole boundary, and it is drawn
where the code already draws it: `BufferHandle` has no pointer, so everything `hurray-core`
can check is descriptor-internal, and everything this crate exists to do needs the bytes.

Three consequences, in the direction each must go:

- **No format semantics move into `hurray-transcode`.** Index-to-address computation stays
  in `hurray-core` (ADR-014; `byte_address_from_element_offset`, `ElementAddress`), and so
  do `NF4_LUT`, the MXFP scale encoding, `buffer_size_bytes`, packing factors,
  `valid_storage_types` and every validity constraint already implemented there. When a
  conversion needs a format fact `hurray-core` does not expose, the fix is to expose it
  from `hurray-core` — never to re-derive it here. A second implementation of the format's
  arithmetic, living next to the first, is the specific failure this rule exists to
  prevent.
- **No descriptor construction rules move in either.** An output descriptor is built
  through `hurray-core`'s own constructors and validators, so it is valid by construction
  and no output can be more permissive than a decoded one.
- **Nothing moves back out.** Data-dependent validation — COO coordinates sorted, in
  bounds and non-duplicated, CSR `indptr` monotonic, a block table within its pool, a
  composite partition covering its index space in the data, a base address actually
  meeting its declared alignment — stays *here*, even though it feels like validation,
  because it needs bytes. `CompositeValidator` stays in `hurray-core` and gains a
  data-level counterpart here, not a replacement.

### 3. Dependency direction, and why `hurray-io` is not a dependency

```
hurray-core  ←  hurray-transcode  ←  (later, optionally) hurray-io, hurray-ffi, hurray-python
```

`hurray-transcode` depends on `hurray-core` and nothing else in the workspace. It does not
depend on `hurray-io`, and the reason is the first consumer: #226's Level 3 server needs
`hurray-io` to *call* transcoding to honour `ALLOW_TRANSCODE`, which is only acyclic in
this direction. The crate also takes no `bytes` dependency and names no `Bytes` in its API
(§ 5), so it stays usable from a caller that has never heard of our I/O layer.

**The crate's scope is deliberately wider than the protocol's.** `TRANSCODING` and
`ALLOW_TRANSCODE` are layout-scoped and lossless: `interchange.md` permits a server to
change the memory layout, and nothing more. A server MUST NOT read this crate's element
casting or quantization as something negotiation authorises it to do on a client's behalf.
Policy — which conversion to perform, and whether a conversion is cheap enough to perform
at all (`TRANSCODE_LIMIT_EXCEEDED`) — belongs to the caller, as #272 requires: this crate
performs a conversion it is told to perform and holds no heuristic.

### 4. Three operation shapes: plan, survey, run

Every data-touching operation in the crate is one of three shapes, and the shapes are what
keeps § 1's rule enforceable.

| Shape | Reads | Produces | Example |
|---|---|---|---|
| **plan** | descriptors only | an output descriptor, output buffer handles, and a partition of the work | tiled → row-major |
| **survey** | payload bytes | facts; never a tensor | statistics, a digest, the `nnz` of a dense tensor |
| **run** | payload bytes | payload bytes | the conversion itself |

A plan is built from two descriptors, exposes the output descriptor and the output buffer
handles *before any byte moves*, and is the only way to reach a run. Its output descriptor
is final: the statistics propagation of § 7 is decided during planning, from descriptors,
so nothing about the output's description depends on the data — except in the one family
where it genuinely does.

**That family is dense → sparse, and a survey is how it is admitted rather than hidden.**
The size of a COO `values` buffer is the number of stored entries, which no descriptor
knows. So planning returns a sum type, not a struct:

```text
Planned::Ready(ReadyPlan)              // sizes known from descriptors alone
Planned::NeedsSurvey(SurveyPlan)       // sizes depend on the data
    SurveyPlan::survey(&inputs) -> ReadyPlan
```

Both arms converge on one `ReadyPlan` with one `run`, so "ran a plan whose sizes were
never determined" is unrepresentable rather than an error variant — the same preference for
a sum type over a flag plus a runtime check that ADR-041 § 6a settled for the C stream
surface. The survey that sizes a sparse output yields the exact `nnz` as a byproduct, which
is also what makes the subsequent run partitionable (§ 6).

**A survey serves two purposes, and the second one can say no.** Sizing is the first
(dense → sparse). *Admissibility* is the second, and § 14 is what put it there: integer
narrowing must establish that the data fits, collapsing a broadcast must establish that the
repetition holds, and demoting per-block to per-channel or asymmetric to symmetric must
establish that the scales are uniform or the zero points zero. So `survey` returns a
`ReadyPlan` **or refuses** — on conforming data, for a target it does not fit (§ 13). It
also means a survey reads *buffer* bytes rather than payload bytes specifically: the scale
and zero-point buffers are what the demotions interrogate.

**A `ReadyPlan` reached through a survey is only as true as the bytes it read.** A survey
establishes a fact about data — `nnz` is 412, every value fits in `int8`, every replicated
scale is equal — and the run that follows acts on it. The inputs handed to `run` MUST
therefore be the same bytes the survey read; **mutating an input between survey and run
voids the plan, and the crate cannot detect that it happened.** A `BufferHandle` carries no
pointer (§ 2) and a plan keeps no digest of what it surveyed, so there is nothing to
compare against, and adding a checksum would mean a second pass over the data to defend
against a caller mutating its own buffers mid-conversion. This is a documented caller
obligation, which is the only honest place for it.

What the obligation does *not* extend to is soundness. A plan's sizes are checked against
the destinations the caller actually passes (§ 13, unusable destination), and every
data-level validation a run performs is performed on the bytes in front of it, not on the
survey's recollection. So a caller that breaks the contract gets a wrong value, a
saturated element, or an error — never a write outside a destination. Bounds come from the
buffers presented to `run`; only *fidelity* came from the survey.

**The borrow checker cannot help here, by construction, and the rustdoc must say so.** A
plan holds no borrow of any input: a `BufferHandle` carries no pointer, and the buffers
arrive as arguments to `run`. Safe Rust can therefore mutate a surveyed buffer while holding
a `ReadyPlan`, and nothing will complain — the obligation above is not a lifetime that the
compiler enforces, and documenting it as though it were would be worse than stating the
truth. Taking a borrow instead was considered and rejected twice over: it would make a plan
an immutable lock on a multi-gigabyte weight buffer for its whole life, and it still would
not catch the FFI and Python cases, where the memory is owned outside Rust (ADR-043's
handle, a NumPy array) and no Rust borrow spans it.

**Which plans may be reused is part of the same contract.** A `ReadyPlan` that came straight
from `Planned::Ready` is a function of descriptors alone, so it may be run **any number of
times, on any buffers matching those descriptors** — that is the layout-negotiating server's
case, and it is why a plan is a value rather than a one-shot token. A `ReadyPlan` that came
from `SurveyPlan::survey` carries facts about *particular bytes*, so it is valid for those
bytes and no others: running it against a different buffer with the same descriptor is the
same violation as mutating the original, with the same consequences and the same absence of
detection. A phantom type parameter distinguishing the two was considered and rejected — the
arms deliberately converge on one `ReadyPlan` with one `run` (above), and a
`ReadyPlan<Surveyed>` would still not stop a caller from passing different buffers of the
same shape. It would move the unenforceable claim one level up while doubling the type
surface.

One case the reviewer of a device-backed consumer will ask about resolves itself: a plan
requires every source buffer to be host-resident and refuses otherwise (§ 11), so an
asynchronous device operation cannot invalidate a survey behind the crate's back. Staging is
the only path to device memory, and it carries no survey.

The three shapes also answer #272's statistics question without an exception: a statistic
*is* a survey (§ 7). The issue calls statistics "the one exception" because a reduction
reads a tensor and produces no tensor; in this architecture that is not an exception, it is
one of the three shapes, and the crate needed it anyway to size a sparse buffer.

### 5. The caller allocates every destination

A run takes its inputs as one buffer list **per input tensor** and its outputs as one
mutable buffer list per output tensor, sized and aligned per the handles the plan published.
**The crate allocates no output.**

The per-tensor nesting is there from the start because § 1's arity generalisation demands
it: shard and composite split are one-to-many, merge and flatten are many-to-one, and
adding a nesting level to a shipped signature is the retrofit the issue says to decide now
rather than later. One-to-one conversions pass a one-element slice and pay nothing.

**Each output buffer is published as either produced or aliased**:

```text
BufferPlan::Produce { byte_size, alignment }   // the caller allocates; the run fills it
BufferPlan::Alias { input, buffer }            // byte-identical to an input tensor's buffer
```

**An alias names a tensor and a buffer within it, never a flat index.** Inputs arrive as one
buffer list *per input tensor*, so `input` indexes the tensor list a run is given and
`buffer` indexes that tensor's own buffers; a one-to-one conversion aliases
`{ input: 0, buffer: n }` and pays nothing for the extra field. A single flattened index was
the obvious shorter spelling and is wrong: it would make a plan's meaning depend on the
order and arity of the caller's flattening, so the same plan applied to the same tensors
could name a different buffer, and a many-to-one merge — where several input tensors each
have a buffer at index 0 — would be ambiguous on its face. The two-field form costs a `usize`
in a struct built once per conversion.

§ 14c is what forces this, and it is not a micro-optimization. An exact quantization-scheme
promotion leaves the *storage buffer byte-identical* and changes only the scheme's metadata
buffers, so a `Produce`-only contract would copy a multi-gigabyte weight buffer in order to
add a few kilobytes of replicated scales. With aliasing, the caller allocates the small
buffers and shares the large one. The same arm covers every other no-op case the audit
turned up: an alignment the buffer already satisfies, a `byte_offset` already zero, a
target equal to the source.

The cost of the arm is one the caller must see: an aliased output buffer **shares memory
with its input**, so the output tensor cannot outlive the input's buffers and a caller that
needs an independent copy must ask for one. Publishing the arm per buffer is what makes that
visible before the run rather than surprising afterwards.

**A plan whose every output buffer is an `Alias` is `Ready` with zero work items, and is
not an error.** The first pass said both things in two places, and this is the one that
survives. Such a plan is what a target equal to the source produces, and an alignment the
buffer already satisfies, and a `byte_offset` already zero — a *materialisation* that
happens to need no byte moved. A caller performing layout negotiation reaches that case
routinely, and refusing it would push the comparison onto every caller, which is the
comparison this crate is best placed to make: it owns the arithmetic that decides whether
two descriptions imply the same bytes. So `run` is callable on it, writes nothing, and
reports nothing moved.

**That case is not corollary 1, and the distinction matters.** Corollary 1 is about
operations whose *definition* is a descriptor change — a reshape, a version bump, resolving
a dynamic dimension (§ 14f). Those are refused at plan time as unsupported pairs (§ 13) and
never produce a plan at all, because there is no representation change to ask for. An
all-alias plan is a supported conversion with an empty body. Conflating the two reads "I
asked for the representation I already have" as "I asked this crate to do something it does
not do", which is a different sentence and a worse error.

The precedent is in `hurray-core` already: `encode_into(&mut [u8])` with an
`encode_to_vec()` convenience over it. The same pair appears here, and the reasons it is
the right default are concrete:

- It is ADR-041's answer — payload memory is the edge's business — reached without
  importing ADR-041's `DestinationAlloc` trait, which transcoding does not need. "Tell me
  the sizes, then hand me the memory" is expressible as a sizing call plus `&mut [u8]`,
  with no trait and no type parameter.
- It makes the zero-copy cases possible at all: converting straight into a NumPy array, a
  pinned staging buffer, a `Bytes` the I/O layer will write, or an `AlignedBuf`. ADR-041's
  parked question of who allocates the aligned destination — and the GIL problem a NumPy
  allocator would have hit inside `py.detach` — does not arise when the caller has already
  allocated.
- It keeps the crate allocation-free in its hot path, which is the only way the
  parallel-edge split of § 6 means anything.

All runs are **out-of-place**. The single in-place operation in the crate is the byte swap
of § 12, which is in-place *only*.

> **Amended 2026-12-07 (review of #307):** **a run writes only what it addresses.** Every
> bit of the destination that belongs to no addressed element — the leading slack below a
> tensor's `byte_offset`, the holes a stride of magnitude above 1 leaves between elements,
> and a padded layout's own boundary cells — is left exactly as the caller allocated it.
> The one exception is the tail of a packed destination's final group, which
> `element-types.md` requires to be cleared.
>
> This is **this crate's contract and not the format's**. The format leaves those bits
> unspecified (`element-types.md` § Conversion Arithmetic § Reproducibility), so an
> implementation that cleared them would still produce conforming tensors; what it could
> not do is place a tensor into a buffer that already holds another, since one tensor's
> unaddressed bits are another's elements. § 5's premise — the caller allocates, and
> therefore owns, the destination — is what makes preservation the right default here: a
> crate handed memory it did not allocate has no business deciding what the rest of it
> means. The shared-buffer recipe of the placement pass depends on it, and
> `hurray-transcode`'s tests assert it region by region.

### 6. A sync core; parallelism is opt-in at the edge

The crate is **synchronous, and its default build cannot spawn a thread.** `rayon` is an
optional feature, off by default, and it contributes exactly one thing: a `run_parallel`
that fans the plan's work items over `run_range`. No code inside a plan ever calls into
`rayon`.

A plan therefore publishes a partition of its work into **disjoint, order-independent
items**, with one invariant that is also the acceptance test:

> Running every work item exactly once, in any order, on any number of threads, produces
> byte-identical output to the serial run.

**Disjointness is a property of the output, not of the input.** § 14 is full of conversions
where one source byte feeds many work items — materialising a broadcast reads the same
element once per repeat, sparse → dense reads a shared index buffer, a block-paged source
may point two logical positions at one page, and an overlay's base is read by every item.
Items therefore partition the *output*, read the input freely, and the invariant above is
stated over writes. An input is never mutated, so nothing is lost by it.

This is the discipline ADR-041 § 1 imposed on I/O, for the same reason and with the same
payoff: `CLAUDE.md` forbids mixing `rayon` into async contexts, and a default-featured
`hurray-transcode` *structurally cannot* violate that. An async caller runs `run_range`
inline in its own task; a caller that wants the cores calls
`spawn_blocking(|| plan.run_parallel(..))`. Transcoding inside a streaming write stays open
as a possibility instead of being foreclosed by a dependency.

Two notes on partitioning, because the easy cases hide a hard one. Layout permutations,
casts and quantization partition by output region trivially. Sparse → dense
partitions by output region, and CSR/CSC/CSF by row or fiber, cleanly. **Dense → sparse
does not partition without the survey**: each chunk's output offset is the exclusive prefix
sum of the per-chunk counts, so the survey that sizes the output is also what makes the run
parallel. One mechanism, two jobs — which is the argument for admitting it in § 4 rather
than hiding it.

> **Amended 2026-12-07 ([#301](https://github.com/pgillet/hurray/issues/301)):**
> **packing was in the "partition trivially" list above, and does not belong there.** The
> invariant is byte-identical output, so the unit a worker must exclusively own is every
> **destination byte it may modify** — not every destination element. For a whole-byte
> element type the two coincide. For a packed destination they do not: two logically
> distinct elements share a byte, writing one is a read-modify-write of that byte, and two
> items that touch one byte race even when the bits each writes are disjoint. Cross-byte
> fields (a 6-bit element spans two bytes) and the final group's tail clearing are part of
> the same obligation. A partition of the logical cover does not control which bytes an
> item touches, because the destination's addressing is not the cover's order — a
> column-major destination scatters one item's elements across the whole buffer.
>
> Pass 2b therefore gives a plan that **produces** a packed destination exactly **one**
> work item, reported as such by `work_item_count()`, rather than adding a lock, an atomic,
> or a second write path. An all-alias plan is unaffected: it carries no work at all (§ 5).
> [#296](https://github.com/pgillet/hurray/issues/296) is where a real partition becomes
> possible — planned traversal order is what lets the cut fall on destination byte
> boundaries instead of on cover indices. The invariant itself is untouched, and this ADR
> stays Accepted: what was overstated is only how easily a packed conversion is cut into
> items.

**Finding, routed below:** `rayon` is today an *unconditional* dependency of
`hurray-core` and appears nowhere in `hurray-core/src`. This crate is where that dependency
was going, and it should arrive here optional rather than stay there unused.

### 7. Statistics are a survey, never a side effect

#272 asks whether a transcode produces a new descriptor with statistics added or updated.
**A new descriptor, always — statistics recomputed, never, unless asked for.** The rule has
three parts.

**(a) A new descriptor is the only possibility.** `TensorDescriptor` is an immutable value
and the output's type, layout, buffer table or alignment differ by construction. Nothing is
edited in place; a plan publishes the output descriptor before the run.

**(b) The default is conservative propagation, decided at plan time.** Every field in the
72-byte statistics section — `nnz`, `sparsity_ratio`, `value_min`/`max`/`abs_max`,
`value_mean`/`stddev`, `nm_n`/`nm_m`, `has_nan`/`has_inf` — is a property of the **logical
value**, not of the representation. `metadata.md` makes them advisory and, decisively,
requires that a writer which cannot compute a valid statistic **omit** it rather than emit
an invalid one. So propagation follows the plan's fidelity, and nothing else:

| Plan fidelity | Conversions | Statistics on the output |
|---|---|---|
| **exact** | any layout → any layout (broadcast materialisation and stride normalisation included), sparse ↔ dense, sparse → sparse, alignment, `byte_offset`, sub-byte packing, composite flatten/split and shard split/merge (*fidelity* only — their propagation is the cover rules below), integer and `bool` widening, the § 14c scheme promotions, dequantization to `float32`/`float64` | the source's section is carried through **unchanged, mask and all** |
| **target-declared loss** | float → narrower float, quantization to any scheme | the section is **dropped** (`HAS_STATISTICS` cleared) |

An exact plan preserves the index-to-value mapping, so every field keeps exactly the truth
value it had — propagating costs no pass over the data and launders nothing, since an
advisory field the source asserted is neither improved nor degraded by being carried. A
lossy plan can move *all six* groups: a small value rounds to zero and changes `nnz`; a
narrowing cast overflows to infinity and changes `has_inf`; mean, variance and the range
all shift. Clearing beats carrying a bound, because `metadata.md` has no encoding for
"approximately".

**The table above is the one-to-one rule, and § 1's arity generalisation splits it in
three.** This is the correction the second pass owes the first: "carry the section through
unchanged" is right for one-to-one and wrong the moment a tensor is split.

- **One-to-one, exact** — carry the section through unchanged, as above. Integer narrowing
  belongs here once its survey has passed: the values are unchanged, so the conversion is
  provably exact and not merely bounded.
- **One-to-many over a disjoint cover** (shard split, partition split) — **clear every
  field**, with three entailment exceptions. The minimum, maximum, mean and variance of a
  *part* are not those of the whole, and neither is its `nnz`. But three source values do
  entail the same value on every part: `has_nan = false`, `has_inf = false`, and `nnz = 0`
  (with `sparsity_ratio = 1.0`). A `false` survives where the matching `true` does not,
  which is exact, free, and worth getting right once rather than rediscovering per layout.
  The cover is disjoint by construction in both cases — a shard grid tiles its parent, and
  a partition composite's boxes are exact-cover validated — and splitting *into* an overlay
  is a different operation that § 14h rules on separately.
- **Many-to-one over a disjoint cover** (shard merge, partition flatten) — **merge the
  inputs' declared sections, with no pass over the data**: the minimum of the minima, the
  maximum of the maxima, `nnz` as a sum, `sparsity_ratio` recomputed from it,
  `has_nan`/`has_inf` OR'd, and mean and variance combined pairwise — which is
  `Survey::merge` below, applied to declared sections instead of scanned chunks. A field is
  carried only when **every** input declares it, and dropped otherwise. `nm_n`/`nm_m` are
  dropped on both split and merge: an N:M pattern is over groups of consecutive elements,
  and a shard boundary can cut one.

  Every one of those merges is sound for exactly one reason: **each output value is exactly
  one input value**, so the multiset of output values is the union of the input multisets.
  That is a property of the *cover*, not of the arity, and it is already verified rather
  than assumed — a shard merge refuses an incomplete or overlapping set at plan time
  (§ 14d), and ADR-027 validates exact-cover and non-overlap for a partition composite at
  close time.
- **Many-to-one over an overlapping cover** (overlay flatten, either `combine_op`) —
  **clear the section**, with the narrow entailments below. This is what the second review
  found, and it is a correctness defect rather than an omission: an overlay's output value
  is *not* one of its inputs' values at that index, so the union argument above does not
  hold and every merge built on it is wrong. Under `add`, a base whose maximum is `3` and a correction whose maximum is
  `5` can produce `7`; under `replace`, a correction can overwrite the very element that
  carried the maximum, so the minimum and maximum degrade from values into *bounds*, and
  `metadata.md` has no encoding for a bound. `nnz` as a sum is wrong in both directions at
  once — a correction can zero a stored value or make a logical zero nonzero.

  What survives is worth stating per `combine_op`, because the two differ and both
  entailments are free:

  | Carried | `replace` | `add` |
  |---|---|---|
  | `nnz = 0` and `sparsity_ratio = 1.0`, when **every** input declares it | yes | yes — adding zeros to zeros yields zeros |
  | `has_nan = false`, when every input declares it | yes | only if every input *also* declares `has_inf = false`: `+inf + -inf` is the one way addition manufactures a NaN from inputs that had none |
  | `has_inf = false`, when every input declares it | yes | **no** — a sum of finite values overflows to an infinity in the head's element type |
  | anything else | no | no |

  A caller that wants real statistics on an overlay materialisation asks for a survey over
  the output, which is the path § 7's last paragraph already provides.

  **Group composites (`composition_rule = 0x03`) have no statistics rule at all**, because
  they have no single logical tensor: ADR-027 makes a group's members independent tensors
  under one head identity, with the head's `shape` and `type_tag` advisory. There is
  nothing to flatten and nothing to merge.

That the disjoint merge arm is free is the pleasant half; that the split arm and the overlay
arm are both *corrections*, found one pass apart, is the half worth learning from. Both have
the same cause: the rule was keyed on **arity**, because one-to-many and many-to-one are the
visible difference, when the property it actually needed was the **cover**. Disjointness was
load-bearing all along and went unnamed until an overlapping cover broke it.

**Exactness and statistics-carryability are different properties, and the table above keys
on the first.** An overlay flatten *is* an exact plan — the format defines the logical value
as the combination (§ 1), so materialising it reproduces that value — and it still cannot
carry a single moment of its inputs' statistics. Exactness is about reproducing the defined
value; carrying a statistic additionally requires that each output value be one of the
inputs' values, which overlap breaks. Reading the fidelity table as if it settled
propagation is precisely the mistake this bullet corrects.

Dequantization is exact because the spec fixes the arithmetic: per-tensor, per-channel,
per-block and NF4 all define the multiply in `float32`, and a `float32` or `float64` target
reproduces the defined value exactly. A `bfloat16`/`float16`/`float8` target is a narrowing
cast *after* dequantization, and is lossy by this table's second row.

**(c) Exactly one field is set automatically, and the spec forces it.** When the output is
sparse, `nnz` comes from the conversion's own count, never from the source's statistics —
`coo.md`, `csr.md`, `csc.md` and `csf.md` all make the layout descriptor's `nnz`
authoritative and require the statistics field to match it. The conversion counted the
entries to build the buffers, so `NNZ_VALID` and `SPARSITY_VALID` are set from facts in
hand, with no extra pass, even when the source had both bits clear. Sparse output is also
**canonical**: no explicitly stored zero is emitted, and one in a sparse source is dropped
rather than carried, which is value-preserving (a dropped stored zero decodes as an
implicit zero) and is what keeps the authoritative `nnz` and the statistical one the same
number.

> **Amendment (2026-12-24, #275 and PR #338's independent review).** Two claims in (c) are
> superseded.
>
> **The statistics field does not "match" the layout's `nnz`.** That requirement was the
> defect #275 reports: the four sparse files required equality while permitting a stored
> zero, so a writer storing one had to make one of the two numbers false. The layout's
> `nnz` now counts stored entries and the statistics field counts non-zero *logical*
> values, related by `≤` and equal only when every stored entry is logically non-zero
> (`metadata.md` § Statistics of a Sparse Tensor). A conversion still sets both from facts
> in hand — it counted the entries and knows which it wrote — but it sets two numbers, not
> one.
>
> **Dropping a stored zero is not unconditionally value-preserving.** An unstored
> coordinate denotes `+0.0`, and `+0.0` and `-0.0` are distinct logical values
> (`data-model.md` § Logical Value and Logical Equality), so dropping a stored `-0.0`
> yields a tensor that is **not** logically equal to the source. Canonical sparse output
> therefore drops a stored `+0.0` and **keeps** a stored `-0.0`; "is zero" is not the
> elision predicate. A consequence worth stating because it reads as a defect otherwise:
> canonical output's two counts coincide only when it retained no negative zero, and a
> canonical COO tensor with one has `nnz` one greater than its statistics `nnz`, correctly.
>
> For a quantized sparse output the same care applies to the storage side, and it is
> stronger than "use `zero_point`": the quantum that denotes zero is the **applicable**
> `zero_point` for an affine scheme with a positive scale, and `0` for MXFP — while under a
> **negative affine scale**, which the specification permits, *no* quantum denotes `+0.0`
> at all, so an exact conversion asked to materialise an unstored coordinate into that
> representation **refuses** rather than storing the quantum that denotes `-0.0`.
>
> NF4 is not that case: its reconstruction multiplies the scale by a grid entry, and the
> grid's seven negative entries mean a reconstructed zero takes the product's sign. Under a
> `+0.0` scale codes `0`–`6` denote `-0.0` and `7`–`15` denote `+0.0`; under `-0.0` they
> swap. Both zeros are representable under **either zero scale** — not under an arbitrary
> one, a scale of `1.0` giving no code a negative-zero product — so for a zero scale the
> conversion proceeds, and it MUST pick
> the code whose product is the required zero rather than assuming code `7`, which is the
> forward quantizer's answer to a different question (`memory-layout.md` § Stored Entries
> and `nnz`).
>
> **Two statistics rules in (b) and (c) need the empty case.** `metadata.md § computed_mask`
> now states that a statistic with no value MUST have its bit clear, and names
> `sparsity_ratio` over an empty tensor as that case: `(0 - 0) / 0` is not a number in
> `[0.0, 1.0]`. So (c)'s "`NNZ_VALID` and `SPARSITY_VALID` are set from facts in hand" holds
> for `NNZ_VALID` unconditionally — a conversion counts its own entries — and for
> `SPARSITY_VALID` only where `total_elements` is non-zero. The same condition reaches (b):
> the `nnz = 0` entailment carries `sparsity_ratio = 1.0` to a part **only** if that part is
> non-empty, and a merge recomputing the ratio from the summed `nnz` must leave the bit
> clear when the merged shape is empty. An empty output therefore carries a valid `nnz` of
> `0` and no ratio, which is the one combination the three texts agree on.

**Recomputation is a survey the caller asks for, on the output.** It is never a side effect
of a run, because a layout permutation need not interpret a single element and making it
decode every one — through a dequantization, for a quantized tensor — would turn a
memcpy-class operation into a value pass nobody requested.

And the accumulator is the API, which is what #272 asks for when it says the surface must
expose the purpose and not the statistic:

```text
Survey::update(&mut self, chunk)     // feed bytes
Survey::merge(self, other)           // combine two partial surveys
Survey -> Statistics                 // the descriptor section
Survey -> quantization parameters    // § 8
```

`merge` is doing two jobs: it is what makes a survey parallel over the same work items as a
run, and it is the shape that lets a survey be fed incrementally later — "cheap now, a
rewrite afterwards", as the issue puts it. Mean and variance merge pairwise
(Chan–Golub–LeVeque) rather than by accumulating a running total, which is what keeps the
result numerically sound for a large tensor.

**It does not make the result bit-reproducible across partitions, and § 6's invariant does
not reach a survey.** Pairwise merging is associative in exact arithmetic and not in
floating point, so two different chunkings of the same data can differ in the last bits of
`value_mean` and `value_stddev`. Three guarantees, stated apart, because conflating them is
how an elegant invariant comes to cover something it does not:

- **A run's output bytes** are partition-independent — § 6's invariant, which is an
  acceptance test precisely because it is testable.
- **A survey's exact facts** are partition-independent too, and for the same reason the run
  is: `nnz`, `value_min`, `value_max`, `value_abs_max`, `has_nan` and `has_inf` are a count,
  a min, a max and two ORs, all associative in the arithmetic that computes them.
- **A survey's accumulated moments** — `value_mean`, `value_stddev` — are deterministic for
  a given partition and not bit-identical across partitions. They do not need to be:
  `metadata.md` makes every statistic advisory and forbids a reader from relying on one for
  correctness (§ 8 is this crate obeying that rule about its own inputs). A last-bit
  difference in an advisory field is not a defect, and buying bit-identity with a fixed
  reduction tree would cost the parallelism the accumulator exists to allow.

**The digest is the exception, and it is pinned rather than advisory.** § 10's digest is a
survey whose whole value is that two implementations agree, so its merge is fixed to
row-major index order — partial digests combine in index order only, never in completion
order. That is a constraint on the digest's `merge`, not on the accumulator in general, and
it is the reason § 10 defers the algorithm to a normative home rather than letting each
implementation pick a reduction.

The accumulator's *scalar getters are not public*. A `Survey` converts to a `Statistics`
section or to quantization parameters, and those are its only outputs. This is the
principled refusal #272 wanted: there is no `min(tensor)` to generalise into a sum along
axis 2, because a sum along axis 2 has no descriptor section to land in.

### 8. Quantization parameters never come from advisory statistics

`derive_quant_params` computes from the **data**, through a survey, even when the source
descriptor already carries `VALUE_RANGE_VALID`.

Statistics are advisory, and `metadata.md` says a reader MUST NOT rely on one for
correctness. A scale derived from an understated `value_abs_max` clips, clipping is a loss
the target does not declare, and § 1's rule is then broken by the crate that owns it — so
"trust the descriptor" is not an optimization here, it is a correctness bug with no symptom.
A caller who knows its own statistics are trustworthy can say so explicitly, through a
separate constructor that takes the parameters (or the `Statistics`) as an input; that is
the caller's policy, held at arm's length, exactly where § 3 puts policy.

### 9. Clipping has no flag: the provenance of the parameters decides

Quantizing with a range narrower than the data is standard practice (percentile
calibration clips outliers deliberately) and is also the silent-corruption case the
cookbook's external-conversion page describes. Both are true, and `CLAUDE.md` forbids
settling it with an option, so the answer comes from where the parameters came from:

- **Derived** by the crate from a survey: clipping cannot occur — `value_abs_max` covers
  the data by construction. A clip here is an internal invariant violation, not a caller
  error.
- **Supplied** by the caller: values saturate at the representable range, because a caller
  who chose the range chose the clipping, **and the run reports how many elements
  saturated.**

The count rides in a `#[non_exhaustive]` report returned by a run — facts about the run
that the output descriptor cannot carry. The dangerous case is not clipping; it is
*unobservable* clipping, and a count removes it without adding a knob.

**The derived-parameter guarantee holds in § 15's arithmetic, not in the reals, and that is
a constraint on how the scale is derived.** "`value_abs_max` covers the data" is a statement
about real numbers, and the quantization that follows is `float32` division plus
round-to-nearest-even. Those two can disagree at the endpoint: with a symmetric `int8`
target, a scale rounded one ulp *below* the exact `abs_max / 127` makes `abs_max / scale`
exceed `127`, which rounds to `128` and leaves the range — the extreme value clipping in a
scheme derived precisely so that nothing would clip. So the derivation rounds the scale
**away from zero**, to the nearest `float32` at or above the exact ratio, which makes the
endpoint divide to at most the target maximum under the actual arithmetic; the asymmetric
case chooses its `zero_point` so that both endpoints land inside the range after the same
division and rounding. With that, the invariant is real and a clamp firing is a bug: it is
`debug_assert`ed in the derived path, and the boundary vectors — `±value_abs_max`, and both
endpoints of an asymmetric range — are named test cases rather than incidental ones.

**The asymmetric case earns its own answer, because an argument about it is not a proof.**
The scale is derived from the range width and the zero point from the range's position, and
the interaction of two roundings with a clamp into `[q_min, q_max]` is exactly where a
hand-waved invariant fails. So the derivation does not argue; it **verifies and widens**:
compute the candidate `scale` and `zero_point`, quantize both endpoints of the surveyed
range *through § 15's arithmetic*, and if either lands outside the storage range, widen the
scale to the next `float32` and recompute. This terminates — a larger denominator cannot
increase the quotient, and one or two ulps settle every case — and it replaces a claim about
real numbers with a check in the arithmetic that will actually run. The no-clipping invariant
is then a property test over generated ranges rather than a paragraph: strongly asymmetric
ranges either side of zero, ranges that straddle it barely, widths at both ends of
`float32`'s exponent span, and endpoints placed deliberately on a rounding boundary.

**Two degenerate ranges have named answers**, since a survey will meet both. A **zero-width
range** — `value_min == value_max`, which is every constant tensor and every all-zero one —
makes the exact scale zero, and `quantization.md` requires a finite non-zero `scale`. It is
not an error: a constant tensor is an ordinary tensor, so the derivation substitutes a
positive scale and places the zero point to represent the constant, and the verify-and-widen
step above governs the result as usual. A **non-finite range** — a NaN or an infinity in the
data — is refused by the survey rather than papered over, because no affine scheme can
encode either value and a range containing one cannot produce a usable scale at all (§ 15).

**Mapping *to* an endpoint is not saturation, and the counter must not conflate them.** A
value that quantizes to exactly `127` has been represented, not clipped; the count reports
elements whose computed quantum fell *outside* the target's range and was clamped to reach
it. A counter that fired on endpoint hits would report a number that grows with how well
the range fits the data, which is the opposite of the signal § 9 exists to give.

### 10. The canonical digest is a survey over the logical value

The digest is a function of the shape, the element type, and the logical values in
row-major index order — and of nothing else. Layout, alignment, device tag, buffer
partitioning, section flags and statistics are all excluded, which is what makes it equal
across representations of the same tensor and usable as a dedup key, an integrity check, and
`DEBUG DIGEST` in #111's Redis module.

It is a survey by § 4's definition: it reads bytes and produces no tensor. Two tensors whose
element types or stored values differ — a `float32` tensor and its NF4 quantization, for
instance — have different digests, correctly, because they are different values.

**The algorithm must be pinned before the digest is exposed**, and possibly in the spec
rather than here: a "canonical" digest that two implementations compute differently is
worth nothing. Deferred below, because it is a format question, not a crate question.

### 11. Device support is movement-only (resolves #272's open question)

**Decided: staging only. On-device repacking is out of scope, permanently.** Host → device
and device → host movement and pinned-host staging are in; a CUDA kernel that repacks tiled
to row-major on the GPU is not, and never will be, because a per-vendor repacking kernel is
a kernel and the crate's name is the first argument against it. `DeviceTag` is already in
the buffer protocol; the movement is representation change by § 1's rule, the kernel is not.

**Staging is a separate API, not a field of the conversion target.** Three structural
differences, not one preference:

1. A device destination cannot be handed over as `&mut [u8]`, so § 5's run contract cannot
   describe it.
2. Staging has no element coding and no partition into CPU work items, so § 6's invariant
   has nothing to quantify over.
3. It cannot be verified in CI, which has no GPU.

So the crate splits into two modules whose asymmetry is visible in the tree: deterministic
host-side conversion that runs and is tested everywhere, and staging that is feature-gated,
off by default, compile-tested in CI, and whose tests **skip rather than fail** — the
precedent `torch` already sets in this repo. A plan additionally requires that every source
buffer be host-resident and refuses otherwise, which is what keeps the two halves apart at
run time and not merely in the directory listing.

**A device-to-device representation change is explicit composition**: device → host,
convert, host → device. The crate documents the sequence and does **not** wrap it in one
call — the same treatment § 1 gives requantization, for the same reason. One call hides
two transfers and a host pass behind a signature that looks like a conversion.

### 12. Endianness is an ingest/egress operation, not a plan

The format is little-endian throughout, so a big-endian host has no other route in. But a
byte swap produces a tensor whose descriptor is **identical** to its input's: the
distinguishing input is which side of the format boundary the bytes sit on, which no
descriptor records. It therefore fails § 1's "determined by the source and target
descriptors" clause, and modelling it as a plan would mean adding the mode flag the rest of
this design does not need.

So it is its own pair of operations — `to_native` / `from_native`, in place, over a
descriptor and its buffers — and on a little-endian host both are the identity. It swaps
**per buffer, each by its own element type**: a swap that touches only the payload leaves
the COO index buffers, the scale buffers and the zero-point buffers wrong, and each of
those has a width the layout or the scheme declares rather than the one `type_tag` does. Together
with § 11 these are the crate's only two non-plan data operations, and they are the two
whose parameterisation lives outside the descriptor pair: host byte order, and device
residency.

### 13. The error surface

`hurray_transcode::Error`, a `#[non_exhaustive]` `thiserror` enum, with a `Result<T>` alias
— the shape `hurray-core` and `hurray-io` already have — carrying
`Core(#[from] hurray_core::Error)` for everything `hurray-core` rejects, as `hurray-io`
does.

**There is no `std::io::Error` variant, and there will not be one.** The crate performs no
I/O, and the absence is a boundary marker in the type itself.

Variants fall into five families, and *when* each is raised is part of the contract:

| Family | Raised at | Examples |
|---|---|---|
| **Unsupported conversion** | plan | the (source, target) pair is not implementable or is out of scope — a requantization asked for directly, `float` → `int` with no scale. Must name both ends. |
| **Input mismatch** | survey / run | buffer count or byte length disagrees with the descriptor (`hurray-io`'s `MultiBufferLengthMismatch` and `BufferSizeMismatch`, mirrored), plus their output-side counterparts. |
| **Unusable destination** | run | a destination shorter than the plan published, or a base address that does not meet the declared alignment. |
| **Invalid data** | survey / run | the payload contradicts its descriptor: COO coordinates out of bounds or duplicated, `indptr` non-monotonic, a block table past its pool, a partition not covering its index space. The validation surface, and what a run raises instead of producing garbage. |
| **Conversion refused by survey** | survey | the data conforms and simply does not fit the requested target: an integer narrowing with an out-of-range value, a broadcast collapse whose repetition does not hold, a demotion whose scales are not uniform or whose zero points are not zero (§ 14a, § 14b, § 14c), a NaN or an infinity bound for a target that represents neither (§ 15). Distinct from invalid data on purpose — nothing is wrong with the input, and the caller's remedy is a different target, not a repair. |
| **Device** | staging | one always-present variant carrying a backend name and a detail string. |

The audit also filled out the plan-time refusals, which are now the crate's whole
precondition surface in one place: an unresolved dynamic dimension (§ 14f), a cast,
quantization or survey of an extension type (§ 14g), an incomplete or overlapping shard set
offered to a merge (§ 14d), and a source buffer that is not host-resident (§ 11). A request
whose plan is *all aliases* is **not** among them — it is a conversion with an empty body,
and § 5 says why it succeeds.

**What the destinations hold after an error.** A run that returns an error leaves every
`Produce` destination **unspecified but initialised**: the caller handed over `&mut [u8]`,
so there is no uninitialised memory and no unsoundness, but the contents are neither the
conversion's output nor necessarily the caller's original bytes. Inputs and aliased buffers
are never written at all (§ 6: items partition the output), and the plan itself remains
valid — a caller that repairs its input may call `run` again on the same destinations
without re-planning and without reallocating. The rule is worth stating because the
alternative is worse in both directions: a crate that promised all-or-nothing would have to
buffer or re-zero the output, and a crate that said nothing would leave callers guessing
whether a half-converted buffer is safe to hand on.

**A caller that needs all-or-nothing validates first.** Data-level validation is a survey
by § 4's definition — it reads bytes and produces facts — so the structural checks of the
*invalid data* family are available as their own call (§ 2's data-level counterpart to
`CompositeValidator`) and can be run to completion before any destination is touched. What
a run cannot do is hoist those checks into planning for free: a sparse → dense conversion
discovers an out-of-bounds coordinate at the element that carries it, mid-write, and
paying for a validation pass on every run would tax the conforming case to tidy up the
failing one. Separate call, caller's choice, stated cost.

Two deliberate omissions. **No "survey required" variant** — § 4's sum type makes the
illegal order unrepresentable. **No "value not representable" variant** — a narrowing cast
rounds, saturates or overflows to an infinity per § 15's contract, and that is precisely the
loss § 1 permits the target to declare. Two cases where the loss would *not* be the
target's are handled elsewhere rather than by a variant here: a caller-supplied
quantization range, which § 9 reports as a saturation count, and a value the target has no
vocabulary for at all — a NaN or an infinity bound for `float4_e2m1` or a `float6` — which
§ 15 refuses through a survey, before any byte is written, instead of discovering it
element by element mid-run.

The device variant is **not feature-gated**, so the enum has the same shape in every build.
A variant that appears and disappears with a feature makes error matching differ per build
configuration, which costs more than the one unused variant saves.

### 14. Scope completeness: an audit over the descriptor's own fields

The in-scope list cannot be checked by remembering hard enough. The descriptor **is** the
definition of "representation", so completeness is an audit: for every field and section
of `metadata.md`, can it differ between two descriptors of the same logical value? If it
can, there is a conversion; if it cannot, there is nothing to convert. That is a check a
future pass can re-run, which a list cannot.

| Descriptor field or section | Differs for one logical value? | Conversion |
|---|---|---|
| `magic`, `descriptor_length`, `flags` | no — fixed or derived | — |
| `version_major` / `version_minor` | yes, but no byte moves | **out** — descriptor-only, corollary 1 (#113) |
| `type_tag` | yes | float → float (#272), **int → int, `bool` → int** (§ 14a) |
| `layout_tag` + layout fields | yes | every layout and sparse conversion (#272), **plus the degenerate strides** (§ 14b) |
| `rank` | no — rank is logical | a rank change is a reshape: **out**, #113 |
| `shape` | no | — , but a **dynamic dimension sentinel is refused at plan time** (§ 14f) |
| `byte_offset` | yes | **rebasing a tensor within its buffer** (§ 14e) |
| buffer table — `byte_size` | derived | — |
| buffer table — `alignment` | yes | re-placement (#272) |
| buffer table — `device_tag`, `sync_mode`, `memory_class` | yes | staging, movement-only (§ 11) |
| Quantization section | yes | quantize / dequantize (#272), **plus the exact promotions** (§ 14c); lossy requantization stays out |
| Shard section | yes | **shard split and merge** (§ 14d) |
| Statistics section | yes | a survey (§ 7) |
| Extension Type section | yes | **movement and repacking yes, value casting no** (§ 14g) |
| Composite Member section | yes | flatten / split (#272), **and an overlay applies its `CombineOp`** (§ 14h) |
| *(not in the descriptor)* | — | byte order (§ 12) |

Eight entries the issue's list does not name. Five are in scope, two are refusals worth
recording because they look free, and one is a precondition.

**(a) Integer and `bool` casts.** #272's casting row covers float → float only. Integer
widening (`int8` → `int32`, `uint8` → `uint32`) is exact and belongs here, as does `bool` →
`int8`/`uint8` over the `{0, 1}` domain `metadata.md` already defines for `bool`
statistics. Integer **narrowing** is admitted only through a survey: unlike IEEE-754, where
overflow to infinity is the target's own declared behaviour, an integer type declares no
overflow semantics, so wrapping would change the value and saturating would be a path loss.
The survey establishes the data fits, and the run refuses it otherwise — the same shape
§ 9 gives a caller-supplied quantization range.

Two refusals, both of which look like free conversions. **Signed ↔ unsigned at the same
width** is a bit-identical reinterpretation with a different logical value (`-1` and `255`
are not the same number): out permanently, and out as a matter of representation.
**int → `bool`** is also out, but for a weaker reason than this ADR first gave — see the
amendment note below.

> **Amendment (2026-12-10, [#315](https://github.com/pgillet/hurray/issues/315)):** this
> section originally justified refusing **int → `bool`** on the ground that it "is a
> predicate, not a representation", and called both refusals permanent on the same
> footing. The first half does not hold. `false` is the value 0 and `true` is the value 1
> (`data-model.md` § Logical Value and Logical Equality), so an integer tensor whose every
> element is 0 or 1 is *logically equal* to the corresponding `bool` tensor — a legitimate
> exact variant — and `element-types.md § Conversion Arithmetic` now governs the
> conversion conditionally, exactly as it governs `int32` → `int8`. The many-to-one
> objection would have condemned that one too. The refusal stands as **conversion policy**
> rather than as a claim about representations: `bool`'s domain holds two values, so one
> element outside `{0, 1}` leaves the tensor with no `bool` form, and survey-gating it
> would charge a pass over the data to establish what a caller almost always already
> knows. Published in `docs/impl/transcode-matrix.md`, which is where this crate's
> policy belongs. Nothing in the crate's behaviour changes.

**(b) The degenerate strides.** `strided.md` makes negative and zero strides valid and
mandates support for them, which puts two conversions inside "strided → row-major" that
have nothing in common with a general index remap. A **zero stride is a broadcast**:
materialising it expands the data, by a factor the descriptor states, so it is the one
conversion in the crate whose output can be arbitrarily larger than its input — and the
only one where a caller can ask for a terabyte by accident. The reverse — collapsing a
repeated axis back to a zero stride — is value-preserving only if the repetition actually
holds in the data, so it is survey-gated. A **negative stride reverses** an axis;
normalising it to a positive stride is a byte move, and it is the case where the source's
base address is not the lowest address it reads.

**(c) Exact quantization-scheme promotions are in; only *lossy* requantization is out.**
#272 rules out quantized → quantized because the loss compounds along the path. That
argument is exactly right about the lossy cases and does not reach a small, enumerable set
where **the storage buffer is byte-identical and only the scheme's metadata buffers
change**:

- per-tensor affine → per-channel affine, with the single scale and zero point replicated;
- per-channel affine → per-block affine, with each channel's scale replicated over its
  blocks;
- symmetric → asymmetric, with an all-zero zero-point buffer;
- and their reverses, which are survey-gated over the *scale and zero-point buffers* —
  admissible only if every replicated value is in fact equal, and every zero point is in
  fact zero.

"The storage buffer is byte-identical" is the test, and it is checkable mechanically. It
also states the requantization boundary better than fidelity does: **requantization
rewrites the data buffer; a promotion does not.** NF4 and MXFP have no exact affine
equivalent — a non-uniform grid and a power-of-two shared exponent are not an affine scale
— so they are not in this set in either direction. Scale-type conversion is not available
either, for a reason the amendment below corrects.

> **Amendment (2026-12-15, pass 4a).** This section said `scale_type_tag` "MUST be
> `float32` in this version of every affine scheme". That is true of per-tensor and
> per-channel affine and **false of per-block affine**, which permits `float16`,
> `bfloat16` and `float32` and requires a narrower scale to be widened losslessly before
> the multiplication (`per-block-affine.md` § Binary Encoding, § Dequantization Formula);
> `hurray-core` has enforced that set since the quantization-descriptor layer. The
> **decision is unchanged** — scale-type conversion stays out — but the reason is now the
> membership rule rather than an absent choice: rewriting a per-block scale array from
> `float32` to `float16` re-rounds every scale, which changes the parameters rather than
> the representation, and makes the loss a property of the path. Reading all three is a
> dequantization's business and is supported. Found while implementing dequantization,
> which has to read whichever of the three a descriptor declares.

This family is not academic. It is what a consumer that implements only per-block affine
needs in order to accept a per-tensor tensor at all, and it costs a metadata buffer rather
than a pass over the weights.

**(d) Shard split and merge.** #272 treats sharding as composite flatten/split, and that
covers the composite route — but ADR-004's **shard section** is a different mechanism: a
standalone tensor annotated with its `shard_offset` inside a `parent_shape`, with no head
descriptor binding the pieces together. Both routes exist in the format and they are not
interchangeable: a composite is self-describing as a whole, where shards are self-describing
*individually*. #226's parallel shard transfers and #111's cluster sharding both move
pieces independently, over separate streams and to separate nodes, so the shard route is
the one they need. Splitting a tensor into a shard grid, and merging a complete set back
into its parent, are in scope; a merge refuses an incomplete or overlapping set at plan
time, from the shard sections alone.

**(e) `byte_offset` rebasing.** A tensor may sit at a non-zero offset in its buffer, so
moving it to offset 0, or packing several tensors into one buffer at chosen offsets, is a
conversion in its own right. Mostly it falls out of alignment re-placement; it is named
here so that the `byte_offset` row of the audit is not blank, and because sub-byte types
constrain where a tensor may start.

**(f) A dynamic shape is refused at plan time.** `shape` may carry the dynamic-dimension
sentinel (`UINT64_MAX`), and `metadata.md` forbids computing buffer sizes, strides or
element counts for it until it is resolved. A plan is sizes, so it requires a fully
resolved shape and refuses one that is not. Resolving the sentinel is a descriptor-only
change and stays out by corollary 1.

**(g) Extension-typed tensors move and repack, but never cast.** ADR-001's extension
descriptor carries `bit_width`, `packing_factor` and `is_float` — enough to compute buffer
sizes, so every layout, alignment, packing and staging conversion works on a private type
and is not blocked by it. It is *not* enough to interpret a value, so casting, quantizing
and surveying a private type are refused. #207's foreign-file scanning will meet this
first, and the split is the useful one: the bytes can be rearranged for a consumer that
knows the type, by a crate that does not.

**(h) An overlay composite's materialisation applies `CombineOp`, and that is in scope.**
`CombineOp::Add` means the logical value at an index is the base plus the sum of every
covering correction, so flattening such a composite performs additions. That looks like
arithmetic, and the rule still admits it: the composite's logical value *is defined* as the
combination, so materialising it preserves that value exactly and computing something else
would be the violation. Two consequences. Floating-point addition is order-dependent, so
the materialisation follows ADR-027's validated layer order, and § 6's order-independence
invariant quantifies over work items, never over layers. And it is worth saying plainly:
`CombineOp::Add` is the only place in this crate where a value is computed rather than
moved or recoded, and it is admissible only because the format defines the result. Its
arithmetic is § 15's, including the head's element type as the accumulation type — ADR-027
fixes that, and § 15 says what follows from it.

**Splitting *into* an overlay is admissible for `replace` only.** Given a target box set,
`replace` determines every member's values — the base is the source, each correction is the
source within its box — so the plan is a function of the descriptor sets. `add` is not: for
any box set there are infinitely many base-and-correction decompositions that sum to the
same tensor, and choosing one is a decision no descriptor records. § 1's first half refuses
it, and the refusal is the rule working rather than a gap in it: a caller that wants a
residual overlay knows which residual it wants, and is the only party that does.

### 15. The numerical contract: what "a loss the target declares" is, in bytes

§ 1 permits a loss "the target representation itself declares", and § 13 declines a
*value not representable* error on the grounds that "a narrowing cast rounds or saturates
per the target type's own semantics". That sentence was doing work the target type does not
actually do. `element-types.md` pins bit patterns, pins the clamping of out-of-range values
for `float4_e2m1` and the `float6` pair, and requires that NaN payloads and subnormals
survive *zero-copy interchange* — it says nothing about the arithmetic of a **conversion**,
and the affine schemes go further and declare it out of scope explicitly: "A consumer MAY
further convert to `float64` or to a lower-precision float type; such conversion is out of
scope for this specification."

So the target declares the *destination*, and this crate must declare the *arithmetic*. It
is pinned here rather than left to the implementation, because an unpinned rounding mode
makes two conforming implementations produce different bytes for the same request, and
because a round-trip test cannot find it — two symmetric errors cancel.

- **Rounding is round-to-nearest, ties-to-even**, for every narrowing float cast and for
  the quantize direction's divide. It is IEEE 754's default, it is what the frameworks a
  tensor arrives from already use, and ties-to-away would bias a quantized weight
  distribution the one direction nobody wants.
- **Overflow follows the target's own vocabulary.** A magnitude above the target's finite
  range becomes an infinity where the target has one (`float16`, `bfloat16`,
  `float8_e5m2`) and saturates to the largest finite magnitude of the target's sign where
  it does not (`float8_e4m3`, `float4_e2m1`, `float6_e2m3`, `float6_e3m2`) — which is the
  clamping `element-types.md` already mandates for the sub-byte floats, applied to the
  whole family that lacks an infinity.
- **Subnormals are never flushed.** A source subnormal representable in the target is
  preserved exactly; one below the target's smallest subnormal rounds under the rule above,
  which is the target's own behaviour and not a flush.
- **Signed zero is preserved**, in both directions, including a value that rounds to zero
  from below reaching `-0.0`.
- **NaN survives as NaN, and its payload does not.** A NaN input becomes the target's
  canonical quiet NaN (`0x7F`/`0xFF` for `float8_e4m3`, per `element-types.md`); the
  payload bits are dropped, because preserving them across a mantissa narrowing is not
  generally possible and a partially preserved payload is worse than none. Infinity maps to
  the target's infinity where one exists.
- **A target with no NaN or infinity makes the cast survey-gated.** `float4_e2m1` and the
  `float6` pair have neither, so there is nothing for a NaN to become: clamping it to a
  finite number would substitute a value the target never declared, which is precisely the
  path loss § 1 forbids. The survey establishes that the data contains no NaN and no
  infinity, and refuses the conversion otherwise (§ 13's *conversion refused by survey*
  family, alongside integer narrowing). A statistics section claiming `has_nan = false` does
  not substitute for the survey — § 8's rule about advisory inputs applies here too.
- **Quantization is in that same family, for every scheme.** Writing § 9's degenerate cases
  is what surfaced it: no affine scheme encodes a NaN or an infinity — the storage type is
  an integer and the dequantization is a multiply — and NF4's grid and MXFP's shared
  exponent encode neither either. A non-finite value also makes the derived range
  non-finite, so there is no usable scale to derive. So **a survey refuses to quantize data
  containing a NaN or an infinity**, exactly as it refuses a cast to `float4_e2m1`, rather
  than letting a clamp invent a finite value for it. The first pass had this rule for
  sub-byte float targets only, which was the same gap in a narrower place.
> **Amendment (2026-12-24, #335 resolved).** The specification now states the forward
> direction, and this amendment is retained as the record of where those rules came from.
> `quantization.md § Quantization Arithmetic` states the affine mapping, `nf4.md` and
> `mxfp.md` each carry a § Quantization Formula, and `quantization.md § Parameter
> Derivation` records the asymmetry the amendment below opens with — the choice of
> parameters stays the writer's. The four rules were adopted unchanged — bar NF4's
> zero-signed sources, which the spec pass's own review corrected to preserve a zero sign
> the parameters can represent, so that one rule *did* move — and otherwise no arithmetic in
> this crate moved; what was pinned here meanwhile is now pinned where a second
> implementation will look for it.

> **Amendment (2026-12-22, #335).** The bullet above is the only part of the quantize
> direction the specification reaches. Implementing it found that
> `element-types.md § Conversion Arithmetic` routes "quantize … every scheme in
> `quantization.md`" to "those sections' formulas", and that **no scheme section has a
> forward formula at all** — all five state a § Dequantization Formula and nothing in the
> other direction. § Rounding reaches the division by a scale and § Non-Finite Values
> reaches the refusal; everything between them is unstated.
>
> That gap is filed as [#335](https://github.com/pgillet/hurray/issues/335) and is pinned
> here meanwhile, because `CLAUDE.md`'s no-flag rule means this crate must give exactly one
> answer. There is a real asymmetry to record first: the format defines the **decode**
> direction, so any encoder emitting a conforming descriptor is conforming and two
> implementations may legitimately choose different scales. But given the *same* parameters
> they should produce the same quanta, and these four rules are what make that so:
>
> | Scheme | Quantum stored for a value `x` |
> |---|---|
> | per-tensor / per-channel / per-block affine | `clamp(rne(x / s) + z, q_min, q_max)` |
> | NF4 | the code whose grid entry is nearest `x / s`, ties to the **even code** |
> | MXFP | `x / 2^(e - 127)`, encoded in the storage type, an overflow saturating to its largest finite magnitude |
>
> - **The zero point is added after the rounding.** `z` is an exact integer, and folding it
>   into the quotient would round the sum rather than the division § Rounding names. The two
>   differ at a tie.
> - **The division is `float32`, a wider source narrowed to it first.** A quantized tensor's
>   logical value *is* a `float32` — that is what every dequantization formula produces — so
>   a `float64` source reaches its quanta through `float32` whatever this crate does, and
>   rounding once at the end would make the two directions disagree about the value they
>   denote. It is the mirror of the "widens, never recomputes" rule below.
> - **NF4's tie goes to the even code**, which is the same rule IEEE 754 applies to a stored
>   significand, applied to the stored code. "The nearer, and the lower on a tie" is *not*
>   it: code 1 is the lower of the pair (1, 2) and the odd one.
> - **An MXFP overflow saturates rather than becoming an infinity.** § Overflow's infinity
>   arm is about a float *target*; the target here is a quantized tensor whose logical value
>   is finite, so an infinity in its storage would denote a value the scheme cannot mean.
>   Unreachable with a derived exponent; reachable with a supplied one, and counted as
>   saturation by § 9.
>
> Two further rules of § 9's derivation turned out to be load-bearing, and both were found
> by the property test that asserts a derived scale cannot clip rather than by reading:
>
> - **The zero point is placed from the *quantized* low endpoint**, `z = q_min - rne(lo / s)`,
>   not from `lo / s` as a real number. The second costs a rounding the per-element
>   arithmetic then does differently, and for `int32` storage — whose quanta a `float32`
>   quotient resolves only to steps of 256 — that placed the range hundreds of quanta off
>   its own endpoint. Deriving it from the quantized endpoint makes the low end exact by
>   construction and leaves one endpoint for the widening loop instead of two.
> - **An asymmetric scale has two lower bounds, not one.** Besides the range's width fitting
>   the storage range's quanta, the zero point placing it must be *storable*: `zero_point` is
>   an `int32` field whatever the storage type's width, so `uint32` storage reaches quantum
>   `2^32 - 1` and carries a zero point no higher than `2^31 - 1`. A scale chosen from the
>   width alone then needs a zero point the descriptor cannot hold, and clamping it to one it
>   can is how a conforming range comes to be placed off its own endpoint.

> **Amendment (2026-12-22, PR #336's independent review).** Ten findings against the first
> implementation of this section, all reproduced before being corrected. Seven were P1
> correctness defects, and four of them shared one cause worth stating as a rule:
>
> **The parameters the encoder divides by must be the parameters the descriptor publishes.**
> Nothing above said so, and four defects lived in the gap. Per-block affine may store its
> scales in `float16` or `bfloat16`, so quantizing against an `f32` scale while publishing
> its rounded form makes the encoder and every conforming reader use different numbers — a
> supplied `1.0004` stores as `1.0`, and `1.5003`'s quantum is 1 against the first and 2
> against the second. A derived scale whose exact ratio underflows the stored type rounds to
> **zero** when serialised, which is a scale `quantization.md` forbids. So a scale is
> canonicalised — encoded into its stored type and decoded back — before anything reads it,
> the derivation rounds outward *in that type* rather than by a `float32` ulp, and a range
> needing a scale the type cannot hold is refused rather than clamped.
>
> Three more rules the same round established:
>
> - **A broadcast collapse is not available to an indexed quantization.** The survey that
>   makes a collapse sound establishes that the source *values* repeat; for a scheme whose
>   parameters are selected by the logical index that is necessary and not sufficient, since
>   two equal values in different slots need different quanta and cannot share a storage
>   element. Published as `Ready`, it denoted `[2.0, 127.0]` for a source of `[2.0, 2.0]`.
>   Refused, and keyed on whether the collapsed axis actually moves the slot — a per-channel
>   scheme collapsing some other axis keeps every shared index in one slot and stays
>   admissible. This is the forward counterpart of the dequantization regression § 7's
>   broadcast rule already carried, and the third instance of the same class: *something
>   that identifies values was read as if it identified encodings.*
> - **Supplied parameters are validated at plan time, against their stored form.** Building
>   the output descriptor through `hurray-core` cannot reach them: a dense descriptor carries
>   an opaque scheme payload and buffer *handles*, so nothing in it inspects parameter bytes
>   a run has yet to write. A zero scale, a NaN, a negative NF4 magnitude, a zero point
>   outside the storage range and a reserved `float8_e8m0` byte were all published. Derived
>   parameters go through the same check, so that an internal derivation defect becomes a
>   refusal instead of a non-conforming tensor.
> - **Saturation is what the encoder reports, not what the result looks like.** § Overflow
>   clamps a finite overflow to the largest finite magnitude for a format with no infinity,
>   so "the result decodes to something finite" is true of a clamped value too. Testing that
>   let every element of a `float4_e2m1` block be clipped from 7.5 to 6.0 with a reported
>   saturation count of zero — in the derived path, which this section promises cannot clip.
>   The float encoder now reports whether the unbounded-grid rounding left the format's
>   range, and both the shared-exponent derivation and the saturation count ask *it*.
>
> Two smaller rules, each a refusal where the previous behaviour was a silent wrong answer:
> a quotient that is not finite at all — `4.0` divided by a valid `2^-126` shared exponent —
> saturates at the storage edge of its own sign rather than reaching an encoder whose
> precondition is a finite input; and an NF4 quotient outside the grid's `[-1, 1]` takes the
> endpoint of its own sign directly, because the nearest-entry search cannot find it (at a
> large enough magnitude every `float32` distance rounds to the same value, the tie rule
> fires sixteen times, and `-1e10` came back as a *positive* number).
>
> **A bounded search that returns its last candidate is not a tripwire.** The widening loop
> ran four times and then returned whatever it had, invariant established or not. It now
> refuses, which is the only way the loop's limit means anything.
>
> Finally, § 9's claim that a symmetric scheme over unsigned storage "cannot represent" a
> negative value was **wrong about the format**: `scale` need only be finite and non-zero, so
> a negative scale is conforming and `hurray-core`'s own constructor accepts one. What is
> true is narrower and is now what the refusal says: *this crate derives positive scales*, so
> a negative-only range has no encoding under that policy. The format's capability and the
> crate's policy are different statements, and only the second was ever load-bearing.

> **Amendment (2026-12-22, round 2 of the same review).** Eight of the ten findings above
> were resolved by that commit; two were not, and the round found two more. The one blocking
> defect had a cause worth naming, because it is the *same shape* as the invariant three
> paragraphs up:
>
> **A survey must establish its facts about the values the arithmetic will use, not the
> values the buffer holds.** The non-finite gate decoded the source's own element type, so a
> `float64` value of `1e40` is finite where the gate reads it and an infinity where the
> encoder divides by it — the narrowing this section prescribes happens *between* them. A
> supplied-parameter plan then published a saturation where this section's own matrix row
> says the value must be refused, and `Error::QuantizationValueBeyondCarrier` existed with no
> code constructing it. **An error variant is not evidence that a check runs.** The gate now
> carries a `carrier` flag and tests the narrowing by performing it — not by comparing against
> `float32`'s largest finite value, since a `float64` just above that still rounds to a finite
> `float32`.
>
> **And the bounded-search rule applies to every search, not the one that prompted it.** The
> previous amendment said "the widening loop now refuses"; that was true of `derive_affine`
> and false of `derive_shared_exponent`, which still returned its last candidate. A derived
> MXFP plan therefore saturated all sixteen elements of its block while § 9 promises a derived
> plan cannot clip at all. The MXFP derivation is now fallible. The lesson generalises past
> this crate: **a correction stated as a rule has to be applied everywhere the rule reaches,
> and the commit message claiming it is not the check.**
>
> Three smaller corrections:
>
> - **A derived plan must not denote an infinity either.** Quantizing `f32::MAX` into
>   symmetric `int8` chose a scale for which the quantum `127` fits and `127 × scale`
>   overflows to an infinity, with no saturation reported. `quantization.md` permits a
>   dequantization multiply to overflow, so that is not an invalid descriptor — but a derived
>   plan turning a finite source into an infinite logical value is this crate promising a
>   fidelity it does not deliver. The endpoint check now requires the reconstruction to be
>   finite, which makes such a range a refusal. A *supplied* scale may still reach an
>   infinity: those are the caller's parameters denoting what they denote.
> - **The broadcast refusal was too broad.** `affects_slot` answered `true` for the quantized
>   axis unconditionally, where the question is whether *moving along* that axis changes the
>   slot. A block scheme whose whole axis is one block has a constant `floor(i / block_size)`,
>   so collapsing it crosses no parameter boundary and the conversion is admissible. The
>   refusal now consults the slot count along the axis. The regression test that was supposed
>   to establish the original defect used exactly such a single-block geometry, so it had been
>   codifying the over-refusal rather than testing the corruption.
> - **§ 9's symmetric-unsigned refusal needed one more distinction.** Saying the restriction is
>   this crate's positive-scale policy was right; recommending a negative scale as the remedy
>   was not. A negative scale encodes a wholly *non-positive* range, and nothing encodes a
>   mixed-sign range with one fixed zero point and unsigned quanta. The diagnostic now says
>   both.

> **Amendment (2026-12-23, round 3).** Eleven of twelve findings resolved; the twelfth was
> the *same defect shape for the third time*, and the review named the pattern better than
> the previous two amendments did:
>
> 1. the invariant is formulated generally; 2. the correction is implemented in one
> arithmetic path; 3. another path retains the previous behaviour; 4. a regression test
> verifies the immediate symptom but not the full invariant.
>
> Round 2 added "a derived plan does not denote an infinity" and enforced it in
> `derive_affine`'s endpoint check. MXFP's derivation checked only that the *quantum* fit, so
> a derived plan published `f32::MAX` as a tensor denoting `+inf`, reporting no saturation —
> and the property test added in the same commit already contained the input that showed it
> (`3.0e38` into `float4_e2m1`), passing because it asserted on the saturation counter and
> never decoded anything.
>
> **So the guarantee is no longer enforced per scheme.** `Encoding::verify_derived` runs
> *after* derivation, outside the per-scheme branches, over every slot's surveyed endpoints:
> it quantizes through the run's own leaf and reconstructs through
> `Kind::reconstruct` — the one shared implementation of each scheme's dequantization
> formula, which [`crate::dequant`] now uses too. A scheme added later is covered by
> construction, because there is nowhere per-scheme to forget it. The endpoint checks inside
> the derivations stay: they are what *finds* a good scale, but they are no longer what the
> guarantee rests on.
>
> **Two structural lessons, and they outrank the defect.** First: when an invariant is stated
> for a family, enforce it at the point where the family converges, not in each member — a
> rule applied member by member will be applied to the member that prompted it. Second: a
> test asserting a *counter* does not establish a property of the *output*. Zero saturation
> and finite reconstruction are different claims, and only decoding the published tensor
> through its own descriptor distinguishes them.
>
> Two conservative-refusal corrections came with it:
>
> - **The parameter survey accumulated the wrong domain.** The previous amendment's own rule
>   — "a survey must establish its facts about the values the arithmetic will use" — was
>   applied to the non-finite gate and not to the range accumulator, which kept collecting
>   the source's `float64`. A `float64` just above `float32`'s largest finite magnitude
>   narrows to exactly `f32::MAX` and has a perfectly good NF4 encoding; deriving from the
>   un-narrowed value asked for a scale no `float32` can hold and refused it. The accumulator
>   now takes the narrowed value, widened back losslessly.
> - **Search exhaustion is not unrepresentability.** Requiring a finite reconstruction cost
>   the widening loop its monotonicity: a larger scale shrinks the quotient *and* multiplies
>   the same quantum by more, so "one or two ulps settle every case" is no longer true and a
>   scale a few percent larger can satisfy both halves where four steps did not. The loop
>   stays bounded — refusing is safe, publishing an infinity is not, and hunting for a scale
>   by reconstruction error is a calibration policy § 3 keeps out of this crate — but it now
>   reports `QuantizationScaleSearchExhausted`, which says a larger scale may exist, rather
>   than claiming none does.

> **Amendment (2026-12-23, round 4).** The numerical findings are resolved; this round's
> blocking defect was one the *previous* correction introduced, and it is worth recording
> because it is the cost of the structural fix done carelessly.
>
> **The shared verifier owned what it only needed to read.** `verify_derived` built an owning
> quantizer per slot — `self.with(values.clone())` inside the loop — which deep-clones every
> parameter array each iteration, making verification **quadratic in the slot count**. A
> 4096×4096 NF4 weight matrix has 262,144 blocks and a 1 MiB scale array: two multiplications
> per block at a cost of 256 GiB of cumulative copying, for the workload per-block
> quantization exists to serve. `CLAUDE.md` makes performance a first-class concern, and this
> is the shape it most often takes — not a slow algorithm, but an ownership decision made
> where a borrow would do.
>
> The correction keeps the architecture and fixes the ownership: the scalar encoding is now a
> free function of exactly what the arithmetic needs — the scheme's [`Kind`], the value, and
> the parameter pair — so the run and the verifier share it without either owning a parameter
> array. `Values::at` also delegates to `Values::at_slot` rather than describing the same
> lookup twice, which the centralisation effort should have done in the first place.
>
> **"Covered by construction" is about the dispatch, not about sufficiency.** The round-3
> amendment claimed a new scheme would be covered by the shared check; the review rightly
> qualified that. Visiting only the surveyed endpoints is sound here because every current
> scheme's encoding and reconstruction are monotone in the value (positive affine scales,
> positive power-of-two MXFP scales) or bounded independently of it (NF4's grid magnitudes
> never exceed one). A scheme that is neither would need the check over more than two values.
> That precondition is now documented on `verify_derived` itself, where someone adding a
> scheme will meet it.
>
> Finally, two diagnostics that described the wrong failure. The search-exhaustion error
> reported its *final* candidate as the one it "began at", and running out of representable
> scales was reported as the scale being unrepresentable — which is false exactly when the
> largest finite `float16` is the candidate that failed. The error now carries `first`,
> `last` and an `Exhausted` reason distinguishing a step limit from having nowhere left to
> step.

- **Dequantization reproduces the spec's arithmetic exactly, not something better.** The
  subtraction is exact, the difference is converted to `float32`, the multiply is `float32`,
  and a `float64` target widens that `float32` result rather than recomputing the multiply in
  `float64`. Recomputing would be *more* accurate and would produce different bytes from
  every other implementation, which is the wrong trade for an interchange crate. MXFP is
  pinned to `float32` on the same grounds (finding 2).

> **Amendment (2026-12-20, #319).** This section said the subtraction is `int32`, which
> `quantization.md` § Affine Dequantization Arithmetic has replaced with an exact
> difference: `int32` and `uint32` storage reach a difference of `2^32 - 1`, which an
> `int32` subtraction overflows. The crate's existing wide-integer difference is what the
> specification now requires, and the rounding order — convert, then multiply — is
> unchanged and now normative.
- **An overlay's `CombineOp::Add` is governed by every rule above, in the head's element
  type.** ADR-027 fixes the accumulation type — "overlay combine happens in `float16`" for
  its own `float16` example — so the base and its corrections are added in the head's
  `type_tag`, in ADR-027's emission order, with **each addition rounded by the first rule
  here**. No wider accumulator and no reassociation: a `float16` overlay is not accumulated
  in `float32` and narrowed at the end, even though that would be more accurate, because
  the format defines the value as the combination evaluated in the head's type and a more
  accurate answer is a different answer. Each addition's overflow, signed zero and NaN
  behaviour is IEEE 754's, which is why § 7's overlay merge rule can say that a sum of
  finite `float16` values may reach an infinity and that `+inf + -inf` is the one way an
  overlay manufactures a NaN.
- **The arithmetic is reproducible across platforms and across serial and parallel runs.**
  No fused multiply-add contraction inside a conversion, no extended-precision
  accumulation, no fast-math — and *inside a conversion* includes an overlay's additions,
  which is the one place in the crate where a contraction or a wider accumulator would
  otherwise be tempting. § 6's byte-identity invariant is unenforceable without this,
  and an acceptance test that depends on the host's FMA availability is not an acceptance
  test.

Two things this contract deliberately does not become. It does not become an *option* —
`CLAUDE.md`'s no-flag rule applies, and a caller who wants stochastic rounding or a
different saturation policy is asking for a quantization library, which this is not. And it
does not become a claim of agreement with any particular framework's cast: ties-to-even is
what the hardware does, but a framework that flushes subnormals or canonicalises NaN
differently will disagree in those cases, and the differential tests in Consequences are
written against IEEE 754 and the OCP specifications rather than against another library's
output.

Finding 5 routes the question of whether the spec should adopt this, which it should: the
rounding mode of a narrowing cast is no more implementation business than the NF4 lookup
table is.

### 16. What this crate does not add

**No coverage-matrix row and no new column.** The matrix's rows are *spec features* taken
from `compliance.md`, and the spec requires no implementation to transcode anything. The
existing `transcoding` and `layout_negotiation` rows belong to the Level 3 protocol and
stay `spec-only` until a Level 3 server exists (#226) — they describe a negotiated
capability, not the mechanism underneath it. This is the same reasoning that gave
`hurray.aio` no row in #264.

**No new `docs/impl/` conformance document**, for the same reason: `docs/impl/` states what
an implementation must do to conform, and conformance says nothing about transcoding. The
crate's contract is this ADR plus its rustdoc. `rust-reference.md` gains a paragraph
placing the crate in the stack.

**One new document that is not a conformance document: the conversion matrix**, at
`docs/impl/transcode-matrix.md`. § 14 is an audit of the *architectural* surface — what the
descriptor permits to differ, and therefore what a conversion crate could ever be asked to
do. It is deliberately not a statement about what the crate converts today, and a reader who
needs that answer should not have to infer it from an ADR. So the matrix is the versioned
counterpart: one row per conversion, with **status** (supported / survey-gated / refused /
deferred), the **crate version** a pair became supported in, and a pointer to the § of this
ADR that governs it. The refused rows carry their reason, because "signed ↔ unsigned at the
same width" (§ 14a) being permanently out is as much a part of the published surface as the
pairs that work.

It ships **with this ADR**, seeded with every pair § 14 names and with every implementable
row reading `deferred`, because the crate does not exist yet. That is not a placeholder: the
`refused` rows are decided today and are the half of the surface a caller most needs in
writing — re-proposing one means arguing with the reason in its last column. It is then
updated **in the same pass that adds, gates or refuses a conversion** — the discipline
`CLAUDE.md` already imposes for `website/coverage-matrix.toml`, for the same reason: a
matrix maintained after the fact is a matrix nobody trusts. It is hand-written for now;
whether it can be generated from the crate's own dispatch table, and drift-checked in CI
the way the coverage matrix is, is left to that pass.

**No new spec section** — with one possible exception, the digest (§ 10), which is deferred
below precisely because it is the one piece of this crate that two implementations would
need to agree on.

## Alternatives Considered

**Put it in `hurray-core`.** Rejected: `hurray-core`'s defining property is that it never
dereferences a payload, which is why `BufferHandle` has no pointer. Value-domain code there
makes every descriptor consumer — `hurray-inspect`, a binding that only reads metadata —
link conversion loops it will never call, and erases the one line in the workspace that is
easy to state and easy to check.

**Put it in `hurray-io`.** Rejected: it inverts the dependency the first consumer needs
(#226's server is `hurray-io` code calling transcoding), couples conversion to `bytes` and
to framing, and asserts a relationship that does not exist — repacking a tiled buffer has
nothing to do with moving bytes over a transport.

**Call it `hurray-compute`.** Rejected in #272 and endorsed here: the name is the boundary's
first line of defence, and a proposal to add a matmul should have to argue with it.

**One `transcode(source, target) -> owned tensor` call.** Rejected: it forecloses every
zero-copy destination, needs the allocator seam ADR-041 found awkward across the GIL, and
hides the data-dependent sizing of sparse outputs behind an allocator that must grow.

**On-device repacking kernels.** Rejected — § 11. Per-vendor kernels are a compute library
by any definition.

**Compute statistics on every run.** Rejected: it turns a byte move into a value pass,
emits advisory fields nobody asked for, and `metadata.md`'s omit-rather-than-invalidate rule
already points at propagate-or-clear as the useful default.

**A clipping policy option.** Rejected under `CLAUDE.md`'s no-flag rule; § 9 derives the
answer from the provenance of the parameters instead, which is information the crate already
has.

## Consequences

- The workspace gains a sixth published crate, and `rayon` moves to it as an optional
  dependency. `hurray-core` should drop the unconditional `rayon` it does not use, and
  `CLAUDE.md`'s crate-responsibility table needs the same edit.
- `hurray-transcode` is the first crate whose tests can be *numerically* wrong rather than
  structurally wrong. § 6's order-independence invariant and round-trip equality (convert
  and convert back, compare bytes) carry much of that weight, and frozen corpora remain the
  defence for anything the format pins — but **round-trip equality is not sufficient on its
  own**, because a pair of symmetric errors cancels: a wrong rounding mode applied in both
  directions, or a swapped stride in a permutation and its inverse, round-trips perfectly.
  So § 15's contract is tested against the external references that define it — IEEE 754
  and the OCP MX specification for the float formats, hand-computed vectors for the affine
  schemes — and the float edge cases are a named corpus of their own: NaN, both zeros, both
  infinities, subnormals at every boundary, and the ties that distinguish ties-to-even from
  ties-to-away. Sparse conversions get the same treatment with a corpus of degenerate
  structures (empty, all-zero, explicitly stored zeros, a single entry, a full tensor). Two
  further corpora follow from the second review: the quantization endpoints
  (`±value_abs_max`, and both ends of an asymmetric range, where a scale rounded the wrong
  way clips a value the derivation promised would fit — § 9), and overlay arithmetic in the
  head's element type, where accumulating in `float32` and narrowing at the end gives a
  different and *more accurate* answer than the one the format defines (§ 15).
- Two test families exist because a contract is only as good as what checks it. The
  **plan-reuse boundary** (§ 4) gets both halves: a descriptor-only plan run repeatedly on
  different conforming buffers must produce the right answer every time, and a survey-derived
  plan run against mutated bytes must produce a wrong value or an error and never a write
  outside a destination — asserted at the Rust boundary and again wherever the memory is
  owned outside Rust. And **every implemented conversion has a matrix row** (§ 16), which is
  the cheapest guard against the matrix drifting into fiction.
- The architectural surface and the implemented surface are deliberately different sizes,
  and § 16's `docs/impl/transcode-matrix.md` is where the difference is published. § 14's
  audit is the shape of the crate at completion; which pairs land in which pass is the
  planner's call, and no pair is claimed until it has a row.
- Two halves with different testability, by construction (§ 11). CI exercises the host half
  completely and compile-tests the other.
- `hurray-inspect` gains a backend it does not have today: data-level validation (§ 2) and
  a summary survey (§ 7). Its refactor is not part of this ADR.
- The Python and C surfaces are *not* part of this pass, and `CLAUDE.md`'s parity rule is
  written against `hurray-core` and `hurray-io`. Transcoding is the kind of mechanism a
  NumPy user wants directly, so parity is expected to apply — scheduled as its own pass
  once the Rust surface has stabilised, because a C surface means another ABI bump and the
  first consumers (#226, #111) are Rust-side.
- #226 and #111 stop needing their own conversion code, and #110 gets the mechanism it is
  the policy layer for.
- Broadcast materialisation (§ 14b) is the one conversion whose output can be arbitrarily
  larger than its input, by a factor the descriptor states. A plan publishes its output
  sizes before any byte moves, so a caller — a Level 3 server, say — can refuse it against
  a budget, which is exactly what `interchange.md`'s `TRANSCODE_LIMIT_EXCEEDED` is for.
  The budget is the caller's; the number is the plan's.

## Findings Routed Elsewhere

1. **(→ `format-spec-writer`, MEDIUM)** `coo.md` requires the statistics `nnz` to equal the
   COO descriptor's `nnz`, which is authoritative — but COO forbids only *duplicate*
   coordinates, not *explicitly stored zeros*. A source that stores an explicit zero makes
   the two counts genuinely different numbers, and the spec then forces a false statistical
   field. § 7(c) sidesteps it for this crate by emitting canonical sparse output; the spec
   should say which count `nnz` is, in `coo.md`, `csr.md`, `csc.md` and `csf.md` alike.
   **Wanted before this crate's sparse output ships**, not merely before 1.0: § 7(c) is the
   right answer under only one of the two readings, and a crate that has already shipped the
   other one becomes an argument the spec then has to accommodate.
2. **(→ `format-spec-writer`, MEDIUM)** `mxfp.md` § says dequantization arithmetic is
   performed in "`float32` (or higher) precision". "Or higher" makes the output bytes
   implementation-dependent, where the other three schemes pin `float32` exactly. A
   conversion crate must produce the same bytes as every other implementation; this one will
   pin `float32`, and the spec should too.
3. **(→ `format-spec-writer`, LOW)** `interchange.md` § On-the-Fly Transcoding should state
   that the `TRANSCODING` capability covers *layout* transcoding only, so a Level 3 server
   cannot read `ALLOW_TRANSCODE` as permission to cast or quantize on a client's behalf
   (§ 3).
4. **(→ a cleanup issue)** `rayon` is an unconditional dependency of `hurray-core` with no
   use anywhere in `hurray-core/src` (§ 6).
5. **(→ `format-spec-writer`, MEDIUM)** The spec pins no **conversion arithmetic**. It fixes
   every bit pattern, mandates clamping for the sub-byte floats, and requires NaN payloads
   and subnormals to survive zero-copy interchange — but it declares conversion *away* from
   the dequantized `float32` out of scope (`per-tensor-affine.md` § Dequantization Formula),
   and nowhere states a rounding mode, a NaN-payload rule or an overflow rule for a
   narrowing cast. Two conforming implementations can therefore transcode the same tensor
   to different bytes. § 15 pins the whole contract for this crate; the spec should adopt it
   — probably in `element-types.md`, since it is a property of the types rather than of a
   layout — on the same argument that put `NF4_LUT` in the spec instead of in an
   implementation. Related to finding 2, which is the same gap in one scheme.

**Only one of these gates a release, and the test is whether the spec *permits* what the
crate does.** Finding 1 does gate: `coo.md` has two mutually exclusive readings of `nnz`, the
crate must pick one to emit anything sparse at all, and whichever it picks becomes an
argument the spec then has to accommodate — so the normative answer is wanted before sparse
output ships. Findings 2 and 5 do not gate, for the same reason as each other: `float32` is
*within* what `mxfp.md`'s "`float32` (or higher)" permits, and § 15 pins arithmetic the spec
is *silent* on, so neither can put the crate in contradiction with the format. What they risk
is two implementations differing, which is an interoperability argument for amending the
spec, not a reason to withhold a conversion. Finding 4 is housekeeping and gates nothing.

## Open Questions Deferred

- **The digest algorithm, and whether it is normative.** Pinned before the digest is
  exposed; a spec section is the likely home (§ 10). Until then the digest is not published.
- **The Python and C surfaces**, and the ABI bump the C one implies (Consequences).
- **Whether `hurray-io` takes an optional dependency on `hurray-transcode`** for #226's
  `ALLOW_TRANSCODE`. The direction is settled (§ 3); the scheduling is not.
- **Whether transcoding ever runs inside a streaming write.** § 6 keeps it possible and
  nothing in this ADR commits to it.
- ~~**Whether integer → float casts are in scope.**~~ **Resolved, in scope**, by the first
  cast pass (3a, element types). § 1 admits it and the specification now has its own
  integer → float row (`element-types.md § Conversion Arithmetic`): exact while the
  magnitude is below `2^(p+1)`, rounded above it, and the rounding is the target's own
  declared behaviour rather than the path's — the same class as `float64` → `float32`. The
  deliberate part is the gate, and there is none: unlike integer *narrowing*, which is
  survey-gated because an integer target declares no out-of-range behaviour, an integer
  **source** cannot carry a NaN or an infinity, so the one thing a cast's survey exists to
  establish cannot fail. A target without an infinity still saturates a too-large finite
  value, which is the clamping `element-types.md` already mandates. Implemented with the
  integer family (pass 3b); the row in `docs/impl/transcode-matrix.md` carries the
  decision.
