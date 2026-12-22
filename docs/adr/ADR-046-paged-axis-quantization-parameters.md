# ADR-046: Paging indirects the parameter array, it does not replace the scheme

## Status

Draft (proposed 2026-12-21)

Amends **ADR-024** § 6 (quantization reuses existing schemes, paged through the same
block table), whose composition rules are restated here in a form that is internally
consistent. Resolves [issue #325](https://github.com/pgillet/hurray/issues/325).

Requires amendments to `docs/spec/layouts/block-paged.md` § Buffer Table, § Storage
Invariants, § Element Lookup and § Quantization Compatibility, and to the
cross-references in `quantization.md`, `quantization/per-channel-affine.md`,
`quantization/per-block-affine.md`, `quantization/nf4.md` and `quantization/mxfp.md`.
Nothing here is a wire-format change: no field is added, moved or reinterpreted. What
changes is the size and index order of a parameter array that no implementation computes
today.

## Context

`block-paged.md` § Quantization Compatibility states three rules that cannot all hold.

**§ Per-page-slot parameters** says, unconditionally, that a quantized block-paged
tensor's scales "have exactly `num_pages * page_size` entries" — one per physical token
slot, shared across heads and dims. **§ Per-scheme composition** then permits per-channel
affine on axis 1 or 2 with `shape[axis]` parameters, "independent of the paged
structure". With `num_pages = 2`, `page_size = 16` and `num_heads = 4`, the first demands
32 entries and the second 4. That is the contradiction #325 reports, and it is the
visible one.

Three more sit behind it.

**Per-tensor affine carries no buffer at all.** Its scale and zero point are inline in the
descriptor (`per-tensor-affine.md`: "no additional buffer table entries are required").
The per-page-slot sentence, and the `scales` / `zero_points` rows of § Buffer Table that
say "Present only when `HAS_QUANTIZATION` is set", describe buffers that for
`scheme_tag = 0x01` do not exist.

**The claim that per-block affine "coincide[s] exactly with the per-page-slot parameters"
is false twice over.** Per-block affine with `axis = 0` and `block_size == page_size`
yields one parameter per `(page, head, dim)` triple — `num_pages * num_heads * head_dim`
of them — selected by `(phys_page, h, d)`. The per-page-slot array yields
`num_pages * page_size` parameters selected by `(phys_page, offset_in_page)`. The counts
disagree; and in the configurations where they happen to agree numerically
(`page_size == num_heads * head_dim`) the *selection functions* still disagree, so two
conforming readers dequantize one element with different parameters while every buffer is
at its expected byte size. A contradiction that survives every size check is the worst
kind this format can carry.

**Nothing is implemented.** `hurray-core`'s
`BlockPagedLayout::validate_quantization_compatibility` checks `axis` and `block_size`
and computes no parameter count; no crate sizes a paged parameter buffer. The defect is
confined to the specification, which is the cheapest moment to fix it.

## Decision

### 1. Paging is an indirection applied to the parameter array, in the way it is applied to the values

The scheme keeps its mapping. The layout resolves the **paged-axis block index** through
`block_table` — exactly as § Element Lookup resolves the paged-axis element index — and
provisions the array per **physical** page. Nothing else about the active scheme changes.

Stated once, generally: on the paged axis, every quantity the active scheme derives from
`shape[axis]` is derived from the storage extent `pool_extent = num_pages * page_size`
instead. The formulas below follow from that substitution, and stating it generally is
what keeps the next constraint added to a scheme from re-opening this defect.

The consequences are one each per scheme family, and they are consequences rather than
rules:

- **Per-tensor affine (`0x01`)** references no buffer, so there is nothing to provision
  and no count to state. It composes unchanged.
- **Per-channel affine (`0x02`) on axis 1 or 2** is not indexed along the paged axis at
  all: it selects its parameter from `i_axis` alone, and paging does not alter `shape[1]`
  or `shape[2]`, so its count and selection are its own, unmodified. There is **no layout
  override for per-channel affine** — the hook in `per-channel-affine.md` § Referenced
  Buffers pointing at this layout is vacuous and must go. This reasoning reaches
  per-channel affine **only**; see § 3 for why it does not extend to a block-structured
  scheme off the paged axis.
- **A block-structured scheme (`0x03`, `0x04`, `0x05`) with `axis = 0`** has a paged-axis
  block index, and that index is what gets resolved. Its count becomes
  `num_pages * num_heads * head_dim`.
- **Per-channel affine with `axis = 0` stays refused.** The rule is expressible only for a
  scheme that *has* a paged-axis block index; per-channel has none. Overriding its count
  to `num_pages * page_size` would be the rejected alternative arriving by the back door.

The reason the indirection must be physical is unchanged from ADR-024 § 6 and is the one
part of the old text that was right: two sequences may name one physical page, and a
parameter array indexed by logical token would hand a shared prefix different scales
depending on which sequence reached it. Physical provisioning is what keeps every alias
of a page numerically identical.

### 2. Groups are ordered page-major: a page's parameters are contiguous

```text
N = num_pages * num_heads * head_dim
b = (phys_page * num_heads + h) * head_dim + d
```

`offset_in_page` does not appear: with `block_size == page_size`, every token in a page
shares the page's parameters.

A faithful substitution into per-block affine's own formula — `b = outer *
num_blocks_per_axis + floor(i_axis / K)`, with `outer` row-major over the non-quantized
axes — gives the transpose, `b = (h * head_dim + d) * num_pages + phys_page`. That
ordering is rejected under § Alternatives Considered, and the principle that
distinguishes this choice from the one that section rejects is worth stating in one line:

> **The scheme owns the partition of elements into parameter groups. The layout owns the
> ordering of those groups.**

Page-major preserves the partition exactly — same groups, same count, same dependency set
`(page, h, d)` — and permutes only the index arithmetic, which is a storage choice of the
same kind as row-major versus column-major and changes what no element's parameter means.
Three things follow from it that the transpose does not give:

- A page's parameters are one contiguous run of `num_heads * head_dim` entries at offset
  `phys_page * num_heads * head_dim`, as the page's values are one contiguous run of
  `page_size * num_heads * head_dim` elements. Under the transpose they are
  `num_heads * head_dim` single values strided by `num_pages` — for `num_heads = 8,
  head_dim = 128`, 1024 scattered reads per page in place of one 4 KB copy, charged to
  every page move by a layout that exists to move pages.
- ADR-024 § 6's own justification, "a page carries its own scales", becomes true of the
  bytes and not merely of the indexing.
- A pool that grows — which is what decode does — keeps every existing parameter index.
  Under the transpose, raising `num_pages` renumbers all of them. The parameter array is
  prefix-stable in `num_pages` exactly as `page_pool` is.

It is also § Element Lookup's `flat` formula with the `page_size` term deleted, so a
reader computes the parameter index from the nesting it just used for the value rather
than from an inverted one.

**What the ordering does not buy, so that the next reader does not over-claim it:**
aliasing coherence is delivered by *physical provisioning*, not by the ordering. Under
either ordering, two block-table entries naming page `p` reach the same parameter
entries, because the paged-axis index is resolved to a physical page before the parameter
index is computed. The ordering is chosen for locality, for prefix-stability, and for
agreeing with `page_pool`'s own nesting.

### 3. The rule is uniform over the block-structured schemes, and the refusals are derived

NF4 (`0x04`) and MXFP (`0x05`) compose on identical terms to per-block affine. All three
MUST declare `axis = 0` on a block-paged tensor, `block_size` MUST equal `page_size`, and
a reader MUST reject otherwise.

The `axis = 0` half is carried over rather than decided here: the superseded § Per-scheme
composition already required it of `0x03`, and `hurray-core` has always enforced it. What
is new is extending it to `0x04` and `0x05`, which the old text left unaddressed and the
validator accepted silently on any axis. Permitting it is
[#327](https://github.com/pgillet/hurray/issues/327), deliberately kept out of a defect
fix: it reverses an explicit `MUST`, so it is a behaviour change in `hurray-core` and not
a spec edit alone.

**The prohibition is not merely conservative, and an earlier draft of this ADR said
otherwise.** That draft argued a block-structured scheme on axis 1 or 2 would be
paging-independent "for the same reason per-channel affine is". It would not. Per-channel
affine selects from `i_axis` alone; a block scheme's index is
`b = outer * num_blocks_per_axis + floor(i_axis / block_size)`, where `outer` is the
row-major index over the *other* axes — **axis 0 among them**. Its parameter therefore
depends on the logical token position, which is exactly what physical provisioning exists
to eliminate: with `shape = [4, 1, 2]`, `page_size = 2`, `num_pages = 1`,
`block_table = [0, 0]` (two sequences aliasing page 0), `axis = 2`, `block_size = 2` and
scales `[1, 1, 10, 10]`, logical indices `[0, 0, 0]` and `[2, 0, 0]` reach the same stored
element and select parameters 0 and 2 — the same quantum reads as 1 through one sequence
and 10 through the other. Off-axis block quantization has a **different parameter
dependency set**, not an absence of dependence on the paged axis, so admitting it means
defining its mapping over a physical outer index — or deciding, as a separate semantic
choice, that shared storage may carry different logical values. Each scheme's **own** `block_size` constraints continue to apply unchanged —
power of two for all three, `>= 2` for `0x03`, `>= 8` for `0x04`, `[16, 2048]` for
`0x05`. Where `page_size` cannot satisfy them the combination is not expressible, and the
descriptor is rejected by the scheme's existing validity constraint rather than by a new
prohibition.

So `page_size = 4` admits per-block affine and refuses NF4 and MXFP; `page_size = 8`
admits per-block affine and NF4 and refuses MXFP; `page_size = 16` and `32` admit all
three; and a `page_size` that is not a power of two admits none of them. The layout keeps
requiring only `page_size >= 1` — constraining it to powers of two would restrict every
unquantized paged tensor to serve a quantization case.

The same substitution governs the schemes' **upper** bound on `block_size`, and this one
is a live interop break rather than a tidying. `per-block-affine.md` and `nf4.md` require
`block_size <= shape[axis]` whenever `shape[axis] > 0`. On the paged axis that bound MUST
be evaluated against `pool_extent`. Read against `shape[0]` instead, a batch holding
fewer tokens than one page — three tokens with `page_size = 4`, one token fewer than the
layout's own § Example — is rejected although its pool is well formed and every buffer is
correctly sized.

MXFP's prohibition on partial trailing blocks is **automatically satisfied**: evaluated
against `pool_extent`, which with `block_size == page_size` is `num_pages` whole blocks.
Partialness is a property of a sequence's final page, never of the pool.

### 4. Provisioning follows the pool, not the batch

`N` is a function of `num_pages`, `num_heads` and `head_dim` alone — independent of
`total_tokens`, `seq_ptr`, the contents of `block_table`, and aliasing. Three things
follow, and all three must be stated because each is a way to get the byte size wrong:

- **A partial trailing page needs no special treatment.** Its unused slots fall inside a
  page whose parameters its valid tokens require, so no parameter is undefined.
- **Pages no block-table entry names are provisioned too.** A writer MUST therefore write
  a value satisfying the active scheme's per-value constraints into *every* entry —
  zero-filling a spare page's scales produces a `0.0` that per-block affine forbids and
  that is MXFP's reserved NaN byte `0x00`. NF4 is the exception and an earlier draft of
  this ADR got it wrong: `nf4.md` requires a finite, *non-negative* `float32`, and an
  all-zero block's absolute maximum is zero, so a zero-filled NF4 scale array is valid on
  that ground. The obligation stands for the schemes that do constrain it. A reader MUST NOT make reachability a
  precondition for validity. Neither side performs reachability analysis.
- **An empty batch does not determine the array's size either way.** `N` and the pool's
  own size are functions of `num_pages` and the non-paged dimensions, so `num_seqs = 0`
  settles neither. A reader MUST NOT infer `N = 0` from `shape[0] == 0`, and MUST NOT
  infer `N > 0` from `num_pages > 0`: `N` is a *product*, so a zero-sized `num_heads` or
  `head_dim` makes it zero even where the effective quantized extent is positive. An
  earlier draft of this ADR asserted the second inference — that `num_seqs = 0` with
  `num_pages > 0` leaves `N` positive — and it is false for `shape = [0, 0, 2]`. MXFP
  eligibility turns on the **extent**; parameter-buffer sizing turns on the **count**.
  The ADR-007 empty-axis shortcut in `per-block-affine.md` and `nf4.md` is about the
  *substituted* extent, `pool_extent`.

An empty **pool** (`num_pages = 0`) does give `N = 0`, and so does a zero-sized
`num_heads` or `head_dim`, `N` being a product. Whenever `N` is `0` the parameter entry's
`byte_size` MUST be `0` and its pointer MAY be null — attributed per scheme, since
`quantization.md` § Buffer Table Placement Rules rule 3 is scoped to a scheme referencing
both a scale and an explicit zero-point array and is not a universal authority: a symmetric
affine scheme, NF4 and MXFP are sized by their own § Referenced Buffer(s). One derived refusal comes with it — MXFP requires the quantized
extent to be a *positive* multiple of `block_size`, so an MXFP-quantized descriptor over
an empty pool MUST be rejected. That is allowed to stand rather than waived: every other
scheme remains available for an empty pool, and a layout-specific waiver of a scheme's
constraint is the manoeuvre that produced this defect in the first place.

## Alternatives Considered

**Keep the per-physical-token-slot array (`num_pages * page_size` entries, shared across
heads and dims) and declare that the layout replaces the scheme's count *and* its
selection function.** Rejected. It changes the *partition* of elements into parameter
groups, not just the ordering: a parameter becomes a function of
`(phys_page, offset_in_page)` where the scheme makes it a function of `(phys_page, h, d)`
— two coordinates dropped, one added. The quantization granularity a reader is told it
has (`scheme_tag = 0x03`, `block_size`) would then not be the granularity it gets, which
is the opaque-quantization failure in its layout form: a reader cannot know what a
parameter covers from the scheme descriptor alone. It also leaves per-tensor affine
(which has no array) and axis-1/2 per-channel (which has an unrelated one) as carve-outs
from a rule stated unconditionally, which is how the contradiction arose.

**Outer-major ordering — the faithful substitution,
`b = (h * head_dim + d) * num_pages + phys_page`.** The real contender, and it is more
economical on paper: it is exactly per-block affine applied to the page pool read as a
dense row-major `[pool_extent, num_heads, head_dim]` tensor, so the entire composition
rule collapses to one substitution (`shape[0] <- pool_extent`,
`i_0 <- phys_page * page_size + offset_in_page`) with no count override, no selection
override, and no second code path in a reader that already has a block-index routine.
Rejected because the economy is in the prose and the cost is in the data. Stating either
selection function takes one line, and the line is written once; the strided gather over
a page's parameters, the renumbering of the whole array when the pool grows, and the
inversion of § Element Lookup's nesting are paid by every consumer, repeatedly. § 2's
principle is what licenses the trade: the ordering of groups is the layout's to choose,
and the layout's own order is page-outermost.

**Relax `block_size == page_size` to "`block_size` divides `page_size` or `page_size`
divides `block_size`".** This is the general condition under which blocks respect page
boundaries, and it would let NF4 and MXFP onto the paged axis at small page sizes. Not
now: `block_size > page_size` groups elements from physical pages that may belong to
different sequences entirely — a scale fitted across unrelated data — and
`block_size < page_size` subdivides a page, which is sound but changes `N` to
`num_pages * (page_size / block_size) * num_heads * head_dim` and buys a capability
nobody has asked for. Equality is what ADR-024 § 6 decided and what `hurray-core` already
enforces; widening it later is purely additive.

**Permit per-channel affine on axis 0, reading its index as physical.** Coherent under
physical provisioning, and it would give Hurray per-token KV scales. Rejected here: it is
the first alternative's array under another name, it needs an override of a count the
scheme derives from a logical extent that paging makes meaningless, and admitting it
would give the format two expressions of paged-axis quantization at two granularities
with no principle for choosing between them. The capability gap it leaves is real and
named under § Open Questions Deferred.

## Consequences

**Positive**

- Every parameter count and selection function in the layout is stated once, derived from
  the scheme, and consistent with the other four schemes' own text. The three sections
  that contradicted each other collapse to one.
- The failure mode that survives size checks is closed: two conforming readers cannot
  reach different parameters for one element.
- A page's values and its parameters are two contiguous runs, so an engine moving pages
  moves parameters the same way.
- Tier 2 schemes get a defined paged behaviour for the first time, with no text of their
  own.

**Negative**

- **The layout overrides a selection function.** That is a real cost — a reader of
  `per-block-affine.md` § Block Layout cannot compute a paged tensor's parameter index
  from that section alone, and must follow the pointer. The alternative was the
  transpose, and § 2 records why the pointer is the cheaper of the two.
- **Small pages lose the Tier 2 schemes on the paged axis.** `page_size = 4` cannot carry
  NF4 or MXFP there, and a non-power-of-two `page_size` carries none of the three. Derived
  from the schemes' own constraints, but it is a combination a writer can want and not
  get.
- **A writer must fill the parameters of pages nothing reaches.** One sentence of
  obligation to avoid a reachability analysis on both sides, and it will surprise someone.
- **One more place where the logical shape is not the sizing input.** `shape[0] == 0` no
  longer implies an empty parameter array. That asymmetry is the price of physical
  provisioning and has to be stated explicitly, because the naive shortcut is wrong in a
  way that only shows up on an empty batch.

**Risks**

- A reader that implements the substitution by *materialising* the pool as a dense tensor
  gets outer-major ordering for free and page-major only by writing the override. The spec
  must give the selection formula explicitly, not as a derivation, or that reader will be
  silently wrong in exactly the configurations where the counts agree.
- `page_size == num_heads * head_dim` is the configuration where the old and new arrays
  are the same size. Any fixture or test written against the old text keeps passing there
  and must be re-derived rather than re-run.

## Required Documentation Amendments

Normative, in `docs/spec/`:

| File | Change |
|---|---|
| `layouts/block-paged.md` § Buffer Table | Rows 3 and 4 are replaced by **one collective row** reserving indices `3` and above without assigning them: naming index 3 `scales` and index 4 `zero_points` claimed a placement authority `quantization.md` rule 3 owns, which permits one shared entry and fixes no order between the two arrays. A following paragraph states the division of authority. The "buffers 3 and up are present only when `HAS_QUANTIZATION` is set" preamble is narrowed to schemes that reference a parameter buffer, `0x01` referencing none. |
| `layouts/block-paged.md` § Storage Invariants | Invariant 5 takes § 2's count and the independence clause; the partial-trailing-page paragraph gains § 4's provisioning sentence; the empty-batch note gains "`N` follows `num_pages`, not `num_seqs`". |
| `layouts/block-paged.md` § Element Lookup | `scales[phys_page * page_size + offset_in_page]` becomes `scales[(phys_page * num_heads + h) * head_dim + d]`. |
| `layouts/block-paged.md` § Quantization Compatibility | Its three subsections become one, § Paged-Axis Quantization Parameters, carrying §§ 1–4 above. The name "Per-page-slot parameters" does not survive. The aliasing-coherence note is kept and sharpened, without claiming the ordering delivers the coherence. |
| `quantization.md` rule 3 | The parenthetical pointing at § Per-page-slot parameters is retargeted. |
| `quantization/per-channel-affine.md` § Referenced Buffers | The layout-override clause is **deleted**, not retargeted: under § 1 no override applies to per-channel, and a vacuous hook invites the next contradiction. |
| `quantization/per-block-affine.md` § Referenced Buffers | The same clause is retargeted; here the override genuinely exists. |
| `quantization/nf4.md` § Referenced Buffer | States `num_blocks` and `num_blocks * 4` unconditionally; takes the override qualification. |
| `quantization/mxfp.md` § Referenced Buffer | Same, for both the count sentence and the `num_blocks` formula restated there. |

Non-normative and implementation, applied in the same pass as the spec amendment:

- `hurray-core/src/layout/block_paged.rs` — `validate_quantization_compatibility` gained
  one arm covering `0x03`, `0x04` and `0x05` under § 3, replacing a `_ => {}` fallthrough
  that accepted the latter two silently, plus § 4's MXFP refusal on an empty pool. Whether
  the crate should also compute `N` remains open; nothing computes it today, and no
  parameter buffer is size-validated anywhere, so rules 1.1 and 3/5 are unenforced by
  design rather than by oversight.
- `hurray-python/src/layout/indirect.rs` — the same claim in a docstring.
- `docs/cookbook/block-paged-kv-cache.md` § Quantization compatibility, both language
  tabs; `hurray-python/examples/block_paged.py`; `hurray-python/tests/test_block_paged.py`.
- `website/coverage-matrix.toml`, if the `0x04`/`0x05` arms change what an implementation
  supports.

No fixture exists for a quantized block-paged descriptor, so nothing frozen is at risk.
A later implementation needs **both** cardinality cases, not one: an *unequal*-cardinality
vector catches wrong sizing, and an *equal*-cardinality one — `page_size == num_heads *
head_dim`, carrying **non-uniform** scale and zero-point values — catches wrong selection
while every buffer passes its size check. An earlier draft of this section said only to
avoid the equal case; avoiding it hides exactly the failure that survives size validation.
Uniform parameter values conceal it just as effectively, so the vectors must vary.

## Findings Routed Elsewhere

- **LOW, → `format-spec-writer`.** ADR-024 § 1 says block-paged "is assigned Tier-1 tag
  `0x0B` (tag `0x0A` is reserved for the future CSF layout)", and its closing section
  repeats the assignment. Both halves are stale: `memory-layout.md` assigns CSF `0x09`,
  block-paged `0x0A` and composite `0x0B`. Corrected in place here as an amendment note,
  since § 6 of the same ADR is being touched; no spec file is affected.

## Open Questions Deferred

- **Per-token paged quantization — one parameter per physical token slot, shared across
  heads and dims — is not expressible.** Per-block affine's `block_size >= 2` forbids it
  on the paged axis, and per-channel on axis 0 is refused (§ 1). This is the status quo
  rather than a regression, but this decision is what makes it visible. **Trigger:** a
  producer with per-token KV scales. The remedy is a scheme or a relaxation, not a layout
  override.
- **Block-structured schemes off the paged axis**, now prohibited by § 3 for all three.
  Blockwise-along-the-feature-axis is NF4's common form, so the configuration has a named
  producer rather than a hypothetical one — but, per § 3, it is **not** coherent under the
  ordinary off-axis mapping, whose `outer` index runs over the paged axis. Admitting it
  requires defining the mapping over a physical outer index, which is a design question
  rather than a relaxation. [#327](https://github.com/pgillet/hurray/issues/327).
- **Sub-page block quantization** (`block_size` dividing `page_size`), per § Alternatives
  Considered. **Trigger:** NF4 or MXFP wanted at `page_size < 16`.
- **Whether a future non-zero `paged_axis`** carries the same rule. Out of scope while
  `paged_axis` MUST be `0`.
