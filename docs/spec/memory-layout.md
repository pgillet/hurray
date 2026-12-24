# Memory Layout -- Hurray Format Specification

> **Status:** Draft

## Scope

This section defines how tensor elements are arranged in memory. It specifies the
addressing model that maps a tensor's logical index space to byte positions within a
data buffer. Hurray supports a range of memory layouts — from simple contiguous
arrangements to tiled, space-filling-curve, sparse, and composite (virtual) layouts —
to accommodate the diverse access patterns required by modern AI/ML inference pipelines.

> **Note (non-normative):** The unifying mathematical concept behind all Hurray dense
> layouts is the **subpaving**: a finite collection of non-overlapping boxes
> (rectangular regions) that together tile a tensor's index space. A contiguous
> row-major tensor is a trivial subpaving (one box). A tiled tensor is a regular
> subpaving. See [Subpaving (Wikipedia)](https://en.wikipedia.org/wiki/Subpaving).

## Normative Requirements

> This section uses RFC 2119 key words: MUST, MUST NOT, REQUIRED, SHALL, SHALL NOT,
> SHOULD, SHOULD NOT, RECOMMENDED, MAY, and OPTIONAL.

---

## Layout Taxonomy

Every tensor descriptor MUST include a **layout tag** (`uint8`) that identifies the
memory layout of the tensor's data. The tag space is partitioned as follows:

| Range | Allocation |
|-------|------------|
| `0x00` | Reserved (invalid) |
| `0x01` – `0x3F` | Core named layouts (Tier 1) |
| `0x40` – `0x7F` | Extended named layouts (Tier 2) |
| `0x80` – `0xEF` | Reserved for future specification versions |
| `0xF0` – `0xFE` | Implementation-private extension layouts |
| `0xFF` | Reserved (invalid) |

A conforming reader MUST reject a tensor descriptor containing a layout tag of `0x00`
or `0xFF`.

A conforming reader MUST reject a tensor descriptor containing a layout tag it does
not recognise, unless operating in permissive mode. In permissive mode, the reader
MAY accept the descriptor but MUST NOT dereference or interpret the tensor data buffer.

### Named Layout Tags

| Layout | Tag | Tier | Type |
|--------|-----|------|------|
| [Row-Major (C Order)](layouts/row-major.md) | `0x01` | 1 | Dense |
| [Column-Major (Fortran Order)](layouts/column-major.md) | `0x02` | 1 | Dense |
| [Strided](layouts/strided.md) | `0x03` | 1 | Dense |
| [Tiled / Blocked](layouts/tiled.md) | `0x04` | 1 | Dense |
| [Morton (Z-Order Curve)](layouts/morton.md) | `0x05` | 1 | Dense |
| [COO (Coordinate)](layouts/coo.md) | `0x06` | 1 | Sparse |
| [CSR (Compressed Sparse Row)](layouts/csr.md) | `0x07` | 1 | Sparse |
| [CSC (Compressed Sparse Column)](layouts/csc.md) | `0x08` | 1 | Sparse |
| [CSF (Compressed Sparse Fiber)](layouts/csf.md) | `0x09` | 1 | Sparse |
| [Block-Paged](layouts/block-paged.md) | `0x0A` | 1 | Indirect |
| [Composite / Virtual Tensor](layouts/composite.md) | `0x0B` | 1 | Virtual |
| [Hilbert Curve](layouts/hilbert.md) | `0x40` | 2 | Dense |

The **Type** column classifies each layout's addressing model:

- **Dense** — every logical element exists and maps to a physical position by an affine
  stride formula.
- **Sparse** — only stored entries are materialised; unstored coordinates are
  implicitly zero. See § Stored Entries and `nnz` below for what "stored" counts.
- **Indirect** — every logical element exists (no implicit zeros), but the mapping from
  a logical index to a physical position is non-affine and resolved through an index
  structure (e.g. a block table) rather than an affine stride formula.
- **Virtual** — the descriptor owns no data buffers; it presents a logical view assembled
  from a set of member tensors (the head of a composite; see `layouts/composite.md`).

> **Note (non-normative):** Rows marked "(reserved — planned)" name a tag that is
> earmarked for a layout whose spec section does not yet exist. A reader treats such a tag
> exactly as it treats any unrecognised tag: it MUST reject a descriptor bearing that tag
> unless operating in permissive mode, in which case it MUST NOT dereference the tensor
> data buffer (see the unrecognised-tag rule above). The reservation only records intent
> so the tag is not reassigned before the layout is specified.

Writers choose the layout. Hurray imposes no requirement on which layout a writer
selects; any layout from the table above (or from the extension range, by prior
agreement) is valid.

### Stored Entries and `nnz`

Every sparse layout (tags `0x06`, `0x07`, `0x08`, `0x09`, and future sparse tags) carries
an `nnz` field in its layout descriptor. That field counts the entries the layout
**stores**: it sizes the layout's buffers, and its index structures address exactly that
many entries. It is not a count of the tensor's non-zero logical values.

The two counts differ whenever a writer stores an entry whose logical value is zero, which
every sparse layout in this specification permits: none requires the stored set to exclude
zeros, and a reader cannot be required to exclude them, because detecting one means reading
the values. A reader MUST size and address a sparse layout's buffers from the layout
descriptor's `nnz`. The statistics section carries a field of the same name holding the
other count; `metadata.md` § Statistics of a Sparse Tensor states how the two relate, and
that it is advisory and MUST NOT be used for either purpose.

**What an unstored coordinate denotes.** An unstored coordinate's logical value is
**zero**, independently of the tensor's parameters: the integer `0` where the tensor's
logical values are integers, `+0.0` where they are floating-point — which includes every
quantized tensor, whose logical values are the `float32` its dequantization produces
whatever storage type `type_tag` names — and the pair `(+0.0, +0.0)` for a complex element
type (`data-model.md` § Logical Value and Logical Equality).

**Materialising one into storage is a separate question, and is not always possible.** A
reader writing an unstored coordinate into a quantized tensor's storage MUST write a
quantum whose dequantization produces that same logical value, the sign of its zero
included. That quantum is the **applicable** `zero_point` for an affine scheme with a
positive scale — the one its `axis` and `block_size` select for that coordinate — code `7`
for NF4 with a positive scale, and `0` for MXFP. It is the storage zero `0` exactly when
the applicable `zero_point` is `0`, which the `SYMMETRIC` flag guarantees and an asymmetric
scheme may also happen to carry; writing `0` with any other zero point denotes
`scale * (0 - zero_point)`, which is not zero.

Some parameter sets admit **no** such quantum, and the specification permits them. A
negative affine `scale` is valid (§ Validity Constraints forbids only zero, NaN and
infinity), and under one the applicable `zero_point` denotes `-0.0`: the exact difference
`q - zero_point` is `0`, which converts to `+0.0`, and a negative scale times `+0.0` is
`-0.0` — while no other quantum denotes any zero at all, the product being zero only where
that difference is. A conversion whose contract is logical equality MUST then **refuse**,
or choose parameters or a representation it can prove preserve the whole tensor; it MUST
NOT substitute the nearest zero and call the result exact.

NF4 is **not** such a case, and the two are worth distinguishing because they look alike.
Its reconstruction multiplies the scale by a grid entry and the grid holds seven negative
entries, so a reconstructed zero takes the sign of the **product**: under a `scale` of
`+0.0`, codes `0`–`6` denote `-0.0` and codes `7`–`15` denote `+0.0`; under a `scale` of
`-0.0`, which "finite, non-negative" permits, the two halves swap. Both zeros are
representable under either scale, so the materialisation is always possible — what it may
not do is assume code `7`. The quantum is whichever code's grid entry makes the product the
required zero, which is the general rule above and not a special case.

**Which stored entries may be elided.** A conversion whose contract is logical equality MAY
elide a stored entry **if and only if** its logical value is the one an unstored coordinate
denotes. For a floating-point tensor that is `+0.0` and not `-0.0`: the two are distinct
logical values and an unstored coordinate denotes the first, so dropping a stored `-0.0`
yields a tensor that is not logically equal to the source, however a numerical comparison
against zero behaves. For a complex tensor it is `(+0.0, +0.0)`, so an entry holding
`(-0.0, +0.0)` is no more elidable than a `-0.0` is. A writer MAY produce such a tensor as
it MAY round, but a conversion contracted to preserve the logical value MUST NOT. "Is
zero", "is elidable" and "counts towards the statistics `nnz`" are three predicates, and
no two of them coincide in general.

> **Note (non-normative):** Two counts are needed because both are true, and naming the
> stored count `nnz` follows the sparse ecosystem rather than departing from it: SciPy's
> `.nnz` is the stored-entry count, with `count_nonzero()` separate for the structural
> one. Permitting a stored zero is what makes append-only assembly possible — accumulating
> finite-element contributions, or a pruning pass that zeroes weights without rebuilding
> the index structure — and forbidding it would oblige a writer to filter and a reader to
> verify, at the cost of a pass over the values in both cases.

---

## Common Fields

All layouts share the following fields in the tensor descriptor. These fields are
defined once here; individual layout files specify additional layout-specific fields.

### Rank and Shape

- **`rank`** (`uint32`): the number of dimensions. `0` denotes a scalar tensor.
- **`shape`** (`uint64[rank]`): the size of each dimension. Each value MUST be
  greater than or equal to 0. A size of 0 indicates an empty tensor.

> **Note (non-normative):** Zero-size dimensions are valid for placeholder tensors
> or empty batches. A tensor with shape `[3, 0, 5]` has zero total elements.

The value `0xFFFFFFFFFFFFFFFF` (`UINT64_MAX`) is the **dynamic dimension sentinel**:
the dimension's size is not statically known and MUST be resolved before use.

### byte_offset

- **`byte_offset`** (`uint64`): offset in bytes from the start of buffer 0 to the
  element at logical index `[0, 0, ..., 0]`. MUST be ≤ the buffer's byte size.

For **sub-byte element types** — every type whose bit width is less than 8, which is
`bool`, `int2`, `uint2`, `int4`, `uint4`, `float4_e2m1`, `float6_e2m3`, `float6_e3m2`, and
any extension type declaring `bit_width < 8` (`metadata.md` § Extension Type Section) —
`byte_offset` MUST point to a byte boundary. The element at logical index `[0, 0, ..., 0]`
therefore begins at bit position 0 of that byte, and that byte anchors the type's packing
grid; see § Element Address Computation § Sub-Byte Types.

For **sparse layouts** (COO, CSR, CSC, CSF, and future sparse tags) and **indirect
layouts** (block-paged, and future indirect tags), the concept of a "first element at
a fixed offset" does not apply: the first logical element is located through an index
structure, not at a fixed offset. For these tensors, `byte_offset` MUST be set to
`0x0000000000000000`.

For the **virtual layout** (composite head, tag `0x0B`), there is no data buffer at all;
`byte_offset` MUST be set to `0x0000000000000000`. See `layouts/composite.md`.

---

## Element Address Computation

### Whole-Byte Types

For element types with bit width ≥ 8, the byte address of the element at linear
offset `offset` (as computed by the layout-specific addressing formula) is:

```text
byte_address = byte_offset + offset * (bit_width / 8)
```

### Sub-Byte Types

For every **sub-byte element type** — every type whose bit width is less than 8, which is
`bool`, `int2`, `uint2`, `int4`, `uint4`, `float4_e2m1`, `float6_e2m3`, `float6_e3m2`, and
any extension type declaring `bit_width < 8` (`metadata.md` § Extension Type Section) —
strides are expressed in **logical elements**, and the addressing below applies. The
format defines exactly one packing order per bit width and carries no descriptor field
that could select another, so a packed extension type is packed and addressed exactly as a
built-in type of the same bit width (`element-types.md` § Sub-Byte Integer Types § 4-bit
packing, § 2-bit packing, § Boolean Type). There is always such a width to follow:
`metadata.md` § Extension Type Section permits an extension type's sub-byte `bit_width` to
be only 1, 2 or 4, and requires a reader to reject every other sub-byte width — 3, 5, 6
and 7 included — so no extension type can declare a width the format has no packing order
for. The 6-bit pair is reachable only as a built-in type.

**The packing grid is anchored at `byte_offset`.** Let `B` be the element's bit width and

```text
anchor_bit = byte_offset * 8
```

which is exact, because § byte_offset requires a sub-byte tensor's `byte_offset` to point
at a byte boundary. The element at linear element offset `offset` — computed from the
strides by the layout's own addressing formula — occupies the `B` bits

```text
[anchor_bit + offset * B, anchor_bit + offset * B + B)
```

counting bits from the start of the buffer, LSB-first within each byte. For a bit width
that divides 8, this is equivalent to the packing-factor form: with `P = 8 / B` elements
per byte, the element lies in byte `byte_offset + floor(offset / P)` at bit position
`(offset mod P) * B` from that byte's LSB.

`offset` **MAY be negative**, because a negative stride makes element `[0, 0, ..., 0]`
something other than the lowest address the tensor occupies (`layouts/strided.md`). The
division and the modulo above are therefore floored (toward negative infinity) rather than
truncated, so that `offset = -1` with `P = 2` denotes the high nibble of the byte below
`byte_offset`, not the low nibble above it.

An implementation MUST NOT re-anchor the grid, for any stride sign: in particular, a
layout with a negative stride is **not** anchored at the lowest address it occupies.
`byte_offset` is the only anchor the descriptor names — it is defined as the address of
element `[0, 0, ..., 0]` — and two implementations that chose differently would write
different bytes for the same logical tensor and could not read each other's buffers.

#### 6-bit types

The 6-bit types (`float6_e2m3`, `float6_e3m2`) pack 4 elements into 3 bytes, so their bit
width does not divide 8 and the per-byte packing-factor form above does not apply to them:
there is no fixed bit position within a byte. The general bit-address form does apply, and
is how a 6-bit element is located:

- the element at linear offset `offset` occupies bits
  `[anchor_bit + offset * 6, anchor_bit + offset * 6 + 6)`;
- equivalently, it is element `offset mod 4` of **group** `floor(offset / 4)` — both
  floored, as above — where group `g` is the 3 bytes beginning at
  `byte_offset + g * 3`, and the bit layout within a group is normative in
  `element-types.md` § Sub-Byte Floating-Point Types § 6-bit packing.

An element's field MAY cross a byte boundary, so a reader MUST assemble it from the bytes
the range above spans, and a writer MUST leave the bits of that range's bytes which belong
to other elements unchanged.

#### Padding bits

Bits inside the buffer that belong to no addressed element — for example the bits below
the lowest addressed element, where `byte_offset` leaves room beneath the tensor or a
stride is negative, and the bits a stride of magnitude greater than 1 skips between
addressed elements — are **unspecified padding**. A writer is not required to zero them, and a
reader MUST NOT depend on their value. This holds for every sub-byte bit width.

The one exception is the **tail of the final packing group**, which MUST be set to `0x0`.
`element-types.md` states that requirement over an element count — the unused high-order
bits of the final byte for a `bool`, 2-bit or 4-bit count that does not fill it, and of the
final group of 3 bytes for a 6-bit count that is not a multiple of 4 — which describes a
**contiguous** tensor. An element count does not locate the tail of any other layout: a
tensor of 4 `float6_e2m3` elements with stride 2 has a count divisible by 4 and still ends
part-way through a group, and a tensor of 2 such elements with stride `-1` at
`byte_offset = 1` has its last *addressed* element below its anchor while its final group
lies above it.

Stated over addresses, which does locate it. Let `stored_extent` be the number of element
**slots** the layout stores, counted from the slot of element `[0, ..., 0]`:

- `offset_max + 1` for a layout with no padding, which stores exactly the span it
  addresses;
- the layout's own stored slot count for a layout that stores slots no index reaches: a
  padded layout's boundary tiles or unused curve cells (`layouts/tiled.md` § Boundary
  Padding, `layouts/morton.md` § Buffer Size), or a page pool's unreferenced and partially
  filled pages (`layouts/block-paged.md` § Storage Invariants).

`stored_extent` counts **element slots, before any rounding to whole packing groups** —
taking a padded layout's byte-rounded buffer size instead would make the interval below
empty and the tail would never be cleared. Then

```text
stored_end = anchor_bit + stored_extent * B
group_end  = anchor_bit + ceil(stored_extent / P) * 8 * G
```

and the bits from `stored_end` to `group_end` MUST be `0x0`. For a contiguous tensor this
is exactly `element-types.md`'s requirement. A tensor whose **`stored_extent` is `0`** has
no final packing group, so nothing is required to be cleared for it. A tensor with zero
logical elements has `stored_extent = 0` wherever the layout stores exactly the span it
addresses; where a layout instead explicitly defines a physical storage extent that remains
applicable to a logically empty tensor, that extent is its `stored_extent`, and a positive
one keeps the requirement however few logical elements the tensor holds.

> **Note (non-normative):** The two bounds differ only where the stored slots stop
> part-way through a group. Nine 6-bit slots are 54 bits and occupy three groups, so the
> buffer is 9 bytes and bits 54 to 72 — the three unused slots of the third group — MUST be
> zero. Taking the 9 bytes as the stored extent would put `stored_end` at 72 and clear
> nothing.
Everything else that belongs to no addressed element stays unspecified: the leading slack
below the anchor, the interior holes a stride of magnitude above 1 leaves between
elements, and a padded layout's own padding cells.

> **Note (non-normative):** Sub-byte types are almost always used with contiguous
> layouts. Strided sub-byte tensors are supported for completeness but require
> bit-level manipulation per element. Writers SHOULD prefer contiguous layouts for
> sub-byte data.

#### Buffer Size for Packed Strided Layouts

`element-types.md` § Buffer Size Calculation gives the buffer size of a **contiguous**
packed tensor, `ceil(N / P) * G` bytes for `P` elements per group of `G` bytes. For any
other layout the size follows from the grid anchored above. Element `[0, 0, ..., 0]` is at
offset 0 and, for a tensor with at least one element, is always addressed — so the highest
addressed offset `offset_max` is never negative, and the buffer size in bytes MUST be at
least:

```text
buffer_size = byte_offset + ceil((offset_max + 1) / P) * G
```

Whole groups are counted **upward from the anchor**, which is what leaves the final group
present for the zeroing requirement above; the slack below the anchor is counted by
`byte_offset` itself, in bytes. A padded layout (`layouts/tiled.md`, `layouts/morton.md`)
needs its own buffer size, which is larger; this is a lower bound.

The layout MUST NOT reach below its buffer either: writing `offset_min` for the lowest
addressed offset, the bit `anchor_bit + offset_min * B` MUST NOT be negative. A reader MUST
reject a descriptor that violates either constraint.

A tensor whose **`stored_extent` is `0`** addresses nothing, so neither bound applies to
it: its buffer MUST still reach its `byte_offset`, which `metadata.md` § byte_offset
requires to be within buffer 0 whether or not an element follows it, and needs nothing
beyond it. A tensor with zero logical elements has `stored_extent = 0` wherever the layout
stores exactly the span it addresses; where a layout instead explicitly defines a physical
storage extent that remains applicable to a logically empty tensor, that extent governs and
remains exact, under that layout's own buffer-size rule rather than the bound above.

> **Note (non-normative):** For a contiguous tensor `byte_offset` is 0 and
> `offset_max = N - 1`, so this reduces to `ceil(N / P) * G` and the two statements agree.
> Where they differ is a reversed axis: two `float6_e2m3` elements with stride `-1` at
> `byte_offset = 1` need 4 bytes, not 3 — element `[0]` sits at bit 8 and its group runs to
> bit 32, while element `[1]` sits at bits 2 to 8, below the anchor. Anchoring at the
> lowest addressed element instead would save that byte, which is not a reason to introduce
> a second addressing convention.

---

## Alignment

- The data buffer MUST be aligned to at least **64 bytes** regardless of layout or
  element type.
- For tiled layouts, each tile's data SHOULD start at a naturally aligned boundary.
  Writers SHOULD insert inter-tile padding when needed; tile stride values MUST
  account for any padding.
- For sub-byte element types (any type whose bit width is less than 8, extension types
  included), `byte_offset` MUST be byte-aligned.
- Page-aligned buffers (typically 4096 bytes) SHOULD be used when the tensor is shared
  across processes or with GPU devices. See `buffer-protocol.md`.

---

## Buffer Table

Every tensor descriptor contains a **buffer table**: an ordered list of buffer handles.
The buffer table is encoded as a `uint8` count followed by that many buffer handle
entries, as defined in `metadata.md`.

For **dense layouts** (tags `0x01`–`0x05`, `0x40`), the buffer table MUST contain at least **one** entry. Non-quantized dense tensors MUST have exactly `buffer_count = 0x01`. Quantized dense tensors MUST have `buffer_count = 0x01` plus the number of **distinct buffer table entries** the active scheme's parameter arrays occupy (see `quantization.md` § Buffer Table Placement Rules). Entries are counted, not arrays: a scale and zero-point array sharing one entry under rule 3 contribute one, so an asymmetric per-channel or per-block tensor has `buffer_count = 0x03` with separate entries and `0x02` with a shared one.

For **sparse layouts** (tags `0x06`, `0x07`, `0x08`, `0x09`, and future sparse tags),
the buffer table MUST contain the number of entries specified by that layout's
individual spec file. Each buffer holds a distinct component array (values, indices,
pointers). Most sparse layouts have a fixed buffer count; CSF (`0x09`) is the
exception, with a rank-dependent count of `2 × rank + 1` (see `layouts/csf.md`).

For **indirect layouts** (tag `0x0A`, and future indirect tags), the buffer table
MUST contain at least **three** entries (`buffer_count >= 3`): a values buffer plus the
index/pointer buffers that resolve the logical-to-physical mapping. For block-paged
(`0x0A`) these are buffer 0 = `page_pool`, buffer 1 = `block_table`, and buffer 2 =
`seq_ptr`. When the tensor is quantized, the quantization-parameter buffers follow at
indices 3 and up, per `quantization.md` § Buffer Table Placement Rules. See that
layout's individual spec file for the exact buffer table.

For the **virtual layout** (composite head, tag `0x0B`), the buffer table MUST be empty
(`buffer_count = 0x00`): the head owns no data and supplies its logical view through its
member tensors. See `layouts/composite.md`.

---

## Splittability and Sharding

A tensor MAY be described as a **shard**: a rectangular sub-region of a larger logical
tensor. A shard carries a **shard descriptor** in the tensor descriptor (see
`metadata.md` § Shard Section) indicating its position within the parent index space.

**Shard descriptor fields:**

- **`parent_shape`** (`uint64[rank]`): shape of the logical parent tensor.
- **`shard_offset`** (`uint64[rank]`): starting index of this shard within the parent
  along each dimension.

The constraint `shard_offset[k] + shape[k] <= parent_shape[k]` MUST hold for every
dimension `k`.

> **Note (non-normative):** Sharding always produces rectangular sub-regions
> (hyperrectangles), which covers all practical partitioning patterns in ML inference
> (batch splitting, tensor parallelism, pipeline stages). Protocol-level splitting of
> tensor data across stream frames is a separate concern covered in `interchange.md`.

---

## Extension Layouts

Layout tags in the range `0xF0`–`0xFE` are reserved for implementation-private
extension layouts. Tensors using these tags MUST NOT be exchanged between independent
implementations unless both parties have agreed on the layout semantics out of band.

An extension layout descriptor MUST include:

- **`extension_layout_id`** (`uint64`): implementation-defined unique identifier.
- **`extension_data`** (`byte sequence`): opaque layout-specific metadata, preceded
  by a `uint32` byte-length field.

> **Note (non-normative):** Extension layouts are the mechanism for hardware-specific
> panel/pack formats used between BLAS pipeline stages. A client advertises an
> extension layout tag with opaque hardware metadata during capability negotiation
> (see `interchange.md`); the server transcodes and packs accordingly.

---

## Custom Layouts

Any layout expressible as a composition of the named primitives — strides, tiling,
space-filling curves — using a composite partition (`layouts/composite.md`) or recursive
tiling is representable without the extension mechanism. Truly opaque custom layouts MUST
use extension tags (`0xF0`–`0xFE`) with an out-of-band semantic agreement.

---

## Interaction with Other Sections

- **Element Types (`element-types.md`)**: defines bit widths, packing rules, and
  natural alignment for each element type.
- **Quantization (`quantization.md`)**: block-quantized layouts interact with the
  memory layout tiling structure.
- **Buffer Protocol (`buffer-protocol.md`)**: defines buffer ownership, alignment
  requirements, and device memory semantics.
- **Metadata (`metadata.md`)**: defines the binary encoding of all layout-specific
  fields in the tensor descriptor.
- **Interchange (`interchange.md`)**: defines how tensor descriptors and data buffers
  are transmitted. Protocol-level data splitting is distinct from logical sharding.
