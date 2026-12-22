# Block-Paged Layout — Hurray Format Specification

> **Status:** Draft

**Layout tag:** `0x0A` | **Tier:** 1 | **Type:** Indirect

> This section uses RFC 2119 key words: MUST, MUST NOT, REQUIRED, SHALL, SHALL NOT,
> SHOULD, SHOULD NOT, RECOMMENDED, MAY, and OPTIONAL.

## Description

The block-paged format stores a tensor whose **paged axis** is divided into fixed-size
**pages** drawn from a shared **page pool**, with a **block table** mapping each logical
page position to a physical page ID. It is the interchange form of a PagedAttention KV
cache: one page pool plus a ragged set of per-sequence block tables, addressed CSR-style
by a `seq_ptr` offset array.

Block-paged is an **indirect-dense** layout: every logical element along the paged
axis exists (there are no implicit zeros, unlike sparse layouts), but the mapping from a
logical index to a physical buffer position is resolved through the block table rather
than by an affine stride formula. A block-paged descriptor describes a **static snapshot
of one whole batch** for one `{kv_role, layer_index}` pair. It carries no live allocator
state.

Prefix sharing across sequences is expressed as **static structure**: two block-table
entries MAY name the same physical page ID. The aliasing is internal to the block table;
it creates no shared buffer ownership (see § Prefix Sharing).

> **Note (non-normative):** Block-paged is defined only for **rank-3 tensors** in this
> version of the specification. Generalisation to other ranks is left to a future
> revision. The whole transformer KV cache (`[layers, 2, ...]`) is transmitted as a
> stream of descriptors, one per key/value role per layer (see ADR-024).

A conforming implementation MUST reject a block-paged descriptor whose `rank` is not 3.

> **Note (non-normative):** "Page" and "block" refer to the same fixed-size physical
> unit. "Page" names the storage slot in the `page_pool`; "block" names the entry in the
> index structure (`block_table`) that maps a logical page position to a physical page
> ID. This dual naming matches the vLLM convention (page pool, block table).

## Logical Shape

The logical shape is `[total_tokens, num_heads, head_dim]`, where `total_tokens` is the
sum of the per-sequence token counts across the batch. The ragged per-sequence structure
is carried by `seq_ptr` (see § Buffer Table), not by the shape, which remains a
hyperrectangle. The **paged axis** is the axis subdivided into pages; in this version it
MUST be axis 0 (`paged_axis = 0`).

## Buffer Table

A block-paged tensor descriptor MUST have `buffer_count >= 3` in the buffer table.
Buffers 0–2 are always present; buffers 3 and up are present only when the active
quantization scheme references a parameter buffer, per the placement rules in
`quantization.md` § Buffer Table Placement Rules.

| Buffer index | Name | Element type | Length | Description |
|---|---|---|---|---|
| 0 | `page_pool` | tensor storage type | `num_pages * page_size * num_heads * head_dim` elements | Flat pool of fixed-size pages. Page `p` occupies the contiguous slice `[p * page_size * num_heads * head_dim, (p + 1) * page_size * num_heads * head_dim)`. |
| 1 | `block_table` | `uint32` or `uint64` (per `block_table_index_type`) | `total_logical_pages` elements | Concatenation of every sequence's page-ID list, in sequence order. `block_table[k]` is the physical page ID of the `k`-th logical page across the batch. |
| 2 | `seq_ptr` | `uint32` or `uint64` (per `block_table_index_type`) | `num_seqs + 1` elements | Offset array into `block_table`. Sequence `s` owns `block_table[seq_ptr[s]..seq_ptr[s+1])`. `seq_ptr[0] = 0` and `seq_ptr[num_seqs] = total_logical_pages`. |
| 3 and above | quantization parameters | per the active scheme | per the active scheme | Present only when the active scheme references a parameter buffer. This layout reserves these entries; it does not assign them. |

where `total_logical_pages = seq_ptr[num_seqs]`.

Buffer indices `0`–`2` are this layout's own. Indices `3` and above hold the active
quantization scheme's parameter arrays, and this layout fixes neither which array occupies
which entry nor where within an entry it begins. Each array is located by the scheme's own
`*_buffer_index` field, under `quantization.md` § Buffer Table Placement Rules: two arrays
MAY share one entry, held end to end, and their relative index order is not constrained.
Entry count and `byte_size` follow from the active scheme's parameter count — given by
§ Paged-Axis Quantization Parameters rules 3 and 5 for a scheme carrying its parameters on
the paged axis, and by the scheme's own § Referenced Buffer(s) otherwise.

> **Note (non-normative):** Buffers 1 (`block_table`) and 2 (`seq_ptr`) share the same
> element type, selected by `block_table_index_type`.

> **Note (non-normative):** Empty batch (`num_seqs = 0`): `block_table` (buffer 1) is
> empty (`byte_size = 0`, and MAY be a null pointer per `buffer-protocol.md`), and
> `seq_ptr` (buffer 2) contains exactly one element, `seq_ptr[0] = 0`.

> **Note (non-normative):** `HAS_QUANTIZATION` being set is not by itself a reason for a
> fourth buffer. Per-tensor affine (`0x01`) sets the flag and carries its scale and zero
> point inline, so such a descriptor has `buffer_count = 3`. Nor does an empty batch by
> itself empty the parameter arrays: their entry count is derived without reference to
> `num_seqs` or `shape[0]`. Both points are normative in § Paged-Axis Quantization
> Parameters (rules 1 and 7).

## Additional Descriptor Fields

| Field | Type | Description |
|-------|------|-------------|
| `page_size` | `uint32` | Tokens per page. MUST be >= 1. Common values are 16 and 32. |
| `num_pages` | `uint64` | Number of physical pages in `page_pool`. |
| `paged_axis` | `uint32` | The axis subdivided into pages. MUST be 0 in this version. |
| `num_seqs` | `uint32` | Number of sequences in the batch. MAY be 0 for an empty batch. |
| `kv_role` | `uint8` | `0x00` = key, `0x01` = value, `0x02` = fused / non-KV generic. |
| `layer_index` | `uint32` | Transformer layer index. `0xFFFFFFFF` indicates the tensor is not layer-scoped. |
| `block_table_index_type` | `uint8` | `0x00` = `uint32` (default), `0x01` = `uint64`. Governs the element type of buffers 1 and 2. |
| `_reserved` | `uint8[6]` | MUST be `0x00`. Readers MUST reject a descriptor with any non-zero reserved byte. |

All multi-byte fields in the block-paged descriptor MUST be little-endian.

> **Note (non-normative):** A `uint32` block table addresses up to `0xFFFFFFFF`
> (4294967295) pages. Larger pools MUST use `uint64` (`block_table_index_type = 0x01`).

## byte_offset

For block-paged tensors, `byte_offset` MUST be set to `0x0000000000000000`.

> **Note (non-normative):** The `byte_offset` field in the common descriptor header is
> not meaningful for block-paged — logical position 0 is located via the block table,
> not at a fixed offset, exactly as for sparse layouts.

## Storage Invariants

A conforming writer MUST ensure:

1. `seq_ptr[0] = 0` and `seq_ptr[num_seqs] = total_logical_pages`.
2. `seq_ptr` is non-decreasing: `seq_ptr[s] <= seq_ptr[s+1]` for all `s`.
3. All physical page IDs are within bounds: `0 <= block_table[k] < num_pages` for all
   `k`.
4. The `page_pool` stores `stored_slots` element slots, where

   ```text
   stored_slots = num_pages * page_size * num_heads * head_dim
   ```

   and its buffer size is `stored_slots * element_byte_width` bytes (or the sub-byte
   equivalent, `ceil(stored_slots / packing_factor)`, where `packing_factor` is as
   defined in `memory-layout.md` § Sub-Byte Types).
5. When the active quantization scheme carries parameters on the paged axis, its `scale`
   array (and its `zero_point` array, when it carries one) holds exactly
   `num_pages * num_heads * head_dim` entries, indexed by resolving the paged-axis block
   index through the **same** `block_table` as the values (see § Paged-Axis Quantization
   Parameters). That entry count is a function of `num_pages`, `num_heads` and `head_dim`
   alone: it is independent of `shape[0]`, of `seq_ptr`, of the contents of `block_table`,
   and of any aliasing among page IDs.
6. `paged_axis = 0`.

A conforming reader SHOULD validate invariants (1)–(3) and (6) and MUST reject
descriptors that violate them, unless operating in permissive mode. A reader is **NOT**
required to validate that aliased page IDs carry identical content: aliasing is
expressible, not validated (see § Prefix Sharing).

**Logically empty batch.** A block-paged tensor with `num_seqs = 0` has `shape[0] = 0` and
therefore `element_count = 0`. Logical emptiness does not determine what the descriptor
stores. Invariant 4 governs `stored_slots`, and § Paged-Axis Quantization Parameters
rule 1 determines which composition rule the active scheme falls under and therefore how
its parameter arrays are counted; neither is derived from `shape[0]` or from `num_seqs`.
`stored_slots` is the physical storage extent that `data-model.md` § Empty Tensors and
`file-format.md` § Empty Tensors yield to, and the `stored_extent` on which
`memory-layout.md` § Sub-Byte Types § Padding bits keys the final-packing-group
requirement.

> **Note (non-normative):** This is the representation a decode worker holds between
> batches: allocated pages, no sequences in flight. Logical emptiness and physical storage
> emptiness are separate properties for this layout; `element_count = 0` remains the
> definition of an empty tensor. Whether `stored_slots` or a parameter count is positive
> follows from its own formula and from nothing else — both are products that include
> `num_heads` and `head_dim`, so a zero-sized non-paged dimension empties them however
> many pages the pool holds.

**Partial trailing page.** A sequence's token count need not be a multiple of
`page_size`; the slots in its final page beyond the valid token count are **undefined**.
A reader MUST NOT read past a sequence's valid token count (bounded by `seq_ptr` and the
sequence's token count). A writer SHOULD zero those unused slots when transferring across
a trust or tenant boundary.

Quantization parameters, by contrast, are provisioned for the whole page: a partial
trailing page creates no undefined parameter entries, and every provisioned entry MUST
hold a value valid under the active scheme (see § Paged-Axis Quantization Parameters,
rule 6).

## Element Lookup

To retrieve the value at token `t` of sequence `s`, head `h`, dimension `d`:

```text
page_in_seq    = t / page_size            (integer division)
offset_in_page = t mod page_size
phys_page      = block_table[seq_ptr[s] + page_in_seq]
flat           = ((phys_page * page_size + offset_in_page) * num_heads + h) * head_dim + d
value          = page_pool[flat]
```

When the tensor is quantized under a scheme that carries its parameters on the paged
axis, dequantize `value` using `scale[(phys_page * num_heads + h) * head_dim + d]` (and
the corresponding `zero_point` entry for an asymmetric scheme with an explicit
zero-point array), per the active scheme in `quantization.md`. `offset_in_page` does not
appear: every token in a page shares that page's parameters. § Paged-Axis Quantization
Parameters states which schemes this applies to and how the parameter arrays are sized.

> **Note (non-normative):** The parameter index is the `flat` formula above with the
> `page_size` term deleted, so a reader computes it from the nesting it has just used for
> the value.

## Prefix Sharing

Two sequences share a prefix when their block-table slices name the same physical page
IDs for the shared leading positions. For example, with

```text
seq 0 block-table slice: [12, 5, 7, 9]
seq 1 block-table slice: [12, 5, 7, 3]
```

sequences 0 and 1 share physical pages 12, 5, and 7. The aliasing is internal to the
`block_table` buffer: it creates no shared buffer ownership and no wire-level reference
count (see ADR-024 and ADR-009). The engine-internal copy-on-write reference counts that
govern live page lifetime are out of scope; a block-paged descriptor is a static
snapshot.

## Quantization Compatibility

Block-paged tensors MAY be quantized using the schemes defined in `quantization.md`. A
scheme that references parameter buffers places them at buffer indices 3 and up, per
`quantization.md` § Buffer Table Placement Rules. The section below governs how each
scheme composes with the paged structure.

### Paged-Axis Quantization Parameters

Paging is an **indirection applied to the parameter array exactly as it is applied to the
values**. The active scheme keeps its own partition of the tensor's elements into
parameter groups; the layout resolves the paged-axis block index through `block_table`,
provisions one group per **physical** page, and orders the groups page-major. Stated once:
**the scheme owns the partition of elements into parameter groups; the layout owns the
ordering of those groups.** The decision this section records, and the alternatives
weighed against it, are in `docs/adr/ADR-046-paged-axis-quantization-parameters.md`.

Throughout this section:

```text
num_heads   = shape[1]
head_dim    = shape[2]
pool_extent = num_pages * page_size
```

`pool_extent` is the extent of the paged axis **in storage**. It is unrelated to
`shape[0]` (`total_tokens`), which counts the valid logical tokens of the batch. On the
paged axis `pool_extent` is the **effective quantized extent** — the extent against which
the active scheme's constraints are evaluated, as `quantization.md` § Partial Block Policy
defines that term.

**The general rule.** On the paged axis, every quantity the active scheme derives from
`shape[axis]` MUST be derived from `pool_extent` instead. The rules below are what that
substitution yields for the schemes defined in this version; a reader MUST apply the
substitution to any paged-axis quantity the active scheme derives from `shape[axis]`,
whether or not that quantity is restated below.

> **Note (non-normative):** The substitution surfaces in the scheme files as three
> override hooks, and a generic reader must honour all three together: the **parameter
> count** (each scheme's § Referenced Buffer(s)), the **extent** a validity bound is
> evaluated against (§ Validity Constraints), and the **selection function** that maps an
> element to its parameter group (`quantization/per-block-affine.md` § Block Layout, which
> NF4 and MXFP follow). Rules 3, 2 and 4 below are what those three resolve to here.

1. **Which schemes the paging reaches.**
   1. A scheme that carries its parameters inline and references no buffer — per-tensor
      affine (`0x01`) — composes unchanged: it has no parameter array and no parameter
      count, and rules 2–7 do not apply to it. A block-paged descriptor using `0x01` MUST
      have `buffer_count = 3`.
   2. Per-channel affine (`0x02`) whose `axis` field is `1` or `2` composes unchanged. Its
      parameter count and its selection function are its own, computed from the logical
      shape, which paging does not alter on those axes. **No layout override applies to
      such a descriptor**; in particular, rules 2–7 do not.
   3. A block-structured scheme — per-block affine (`0x03`), NF4 (`0x04`), or MXFP
      (`0x05`) — on a block-paged tensor MUST declare `axis = 0`, and composes under
      rules 2–7. A reader MUST reject a block-paged descriptor in which a
      block-structured scheme declares any other axis.

      > **Note (non-normative):** For `0x03` this is the rule earlier drafts of this
      > layout already stated; `0x04` and `0x05` were left unaddressed there and are
      > brought under it here. Off-axis block quantization is not paging-independent. A
      > block scheme's parameter index is
      > `outer * num_blocks_per_axis + floor(i_axis / block_size)`, and `outer` is the
      > row-major index over the remaining axes — axis 0 among them — so the parameter
      > depends on the logical token position even when `axis` is 1 or 2. Two sequences
      > aliasing one physical page would then select different parameters for the same
      > stored element: with `shape = [4, 1, 2]`, `page_size = 2`,
      > `block_table = [0, 0]`, `axis = 2`, `block_size = 2` and scales `[1, 1, 10, 10]`,
      > one stored quantum reads as 1 through one sequence and as 10 through the other.
      > Permitting off-axis block quantization here would require the scheme's parameter
      > mapping to be defined over a *physical* outer index, so the prohibition is not
      > merely a conservative scope. What this section deliberately leaves open,
      > including revisiting the prohibition, is recorded in
      > `docs/adr/ADR-046-paged-axis-quantization-parameters.md` § Open Questions
      > Deferred.

   4. Per-channel affine (`0x02`) MUST NOT declare `axis = 0` on a block-paged tensor. A
      reader MUST reject such a descriptor.

   > **Note (non-normative):** Per-channel affine assigns one parameter per index along
   > its axis; it has no paged-axis *block* index for the paging to resolve, so the rule
   > of this section is not even expressible for it. The prohibition is the one earlier
   > drafts of this layout already stated; only its justification has changed.

2. **The paged-axis constraint.** For a block-structured scheme, `block_size` MUST equal
   `page_size`. A reader MUST reject a descriptor that violates this.

   The scheme's own `block_size` constraints apply unchanged: a power of two for all
   three schemes, greater than or equal to `2` for `0x03`, greater than or equal to `8`
   for `0x04`, and in the range `[16, 2048]` for `0x05`. Where `page_size` cannot satisfy
   them the combination is not expressible, and a reader MUST reject the descriptor — by
   the scheme's existing validity constraint, not by any prohibition added here. The
   smallest admissible `page_size` is therefore `2` for `0x03`, `8` for `0x04`, and `16`
   for `0x05`.

   `quantization/per-block-affine.md` and `quantization/nf4.md` § Validity Constraints
   additionally require `block_size` to be less than or equal to `shape[axis]` whenever
   `shape[axis]` is greater than `0`. On the paged axis that upper bound MUST be
   evaluated against `pool_extent`, not against `shape[0]`, per the general rule above. A
   reader MUST NOT reject a paged-axis descriptor on the ground that `block_size` exceeds
   `shape[0]`.

   > **Note (non-normative):** Without that last clause, a batch whose total token count
   > is below one page — three tokens with `page_size = 4` — would be rejected although
   > its pool is perfectly well formed.

   > **Note (non-normative):** `page_size` is not itself required to be a power of two,
   > and this layout does not constrain it: doing so would restrict every *unquantized*
   > paged tensor in order to serve a quantization case. The consequence is only that a
   > non-power-of-two `page_size` admits no block-structured scheme at all — rule 1.3
   > leaves such a scheme no axis other than the paged one to sit on. `page_size = 4`
   > admits `0x03` alone; `8` admits `0x03` and `0x04`; `16` and `32` admit all three.

3. **Parameter count.** For a block-structured scheme, the count `N` used by
   `quantization.md` § Buffer Table Placement Rules rule 3 and by the active scheme's
   § Referenced Buffer(s) is

   ```text
   N = num_pages * num_heads * head_dim
   ```

   replacing that scheme's `num_blocks`.

   `N` is a function of `num_pages`, `num_heads` and `head_dim` alone. It is independent
   of `shape[0]`, of `seq_ptr`, of the contents of `block_table`, and of any aliasing
   among page IDs. A reader MUST NOT derive `N` from `shape[0]`, and MUST NOT infer
   `N = 0` from `shape[0] = 0`.

   > **Note (non-normative):** `N` is the scheme's own `num_blocks` with `shape[0]`
   > replaced by `pool_extent` — `ceil(pool_extent / block_size) * num_heads * head_dim`,
   > which with `block_size = page_size` is `num_pages * num_heads * head_dim`. This is
   > the general rule applied to one formula, not a second formula.

4. **Selection function.** For the element at token `t` of sequence `s`, head `h`,
   dimension `d`, with `phys_page` as § Element Lookup computes it:

   ```text
   phys_page = block_table[seq_ptr[s] + t / page_size]
   b         = (phys_page * num_heads + h) * head_dim + d
   ```

   A reader MUST dequantize that element with `scale[b]`, and with `zero_point[b]` for an
   asymmetric scheme carrying an explicit zero-point array, applying the active scheme's
   dequantization formula. `offset_in_page` does not appear: every token in a page shares
   that page's parameters. Physical page `p`'s parameters therefore occupy the contiguous
   range `[p * num_heads * head_dim, (p + 1) * num_heads * head_dim)`.

   > **Note (non-normative):** This is § Element Lookup's `flat` formula with the
   > `page_size` term deleted, so a reader computes the parameter index from the nesting
   > it has just used for the value.

5. **Buffer sizing.** Placement and `byte_size` are governed by `quantization.md`
   § Buffer Table Placement Rules rule 3 with this `N`, unchanged: `N * W` bytes for the
   scale array, where `W` is the byte size of one value of the scheme's `scale_type_tag`,
   and `N * 4` bytes for an explicit zero-point array, the two held end to end with no
   padding between them when they share one entry. A symmetric `0x03` descriptor, and
   `0x04` and `0x05` which reference a scale array alone, size their entries per their own
   § Referenced Buffer(s) with this `N` — `N * 4` bytes for NF4's `float32` `absmax`
   values, `N` bytes for MXFP's `float8_e8m0` values.

   Quantization-parameter buffers occupy buffer indices `3` and above. A reader MUST
   reject a descriptor whose `scale_buffer_index`, or whose `zero_point_buffer_index`
   when that field is in use, is less than `3`.

6. **Provisioning covers the whole pool.** Parameters are provisioned for every physical
   page, including pages that no `block_table` entry names and the slots of a partial
   trailing page beyond a sequence's valid token count. A writer MUST write into **every**
   provisioned entry a value satisfying the active scheme's per-value constraints: a
   finite, non-zero scale for `0x03`, a finite, non-negative `float32` for `0x04`, and a
   byte other than `0x00` or `0xFF` for `0x05`. A reader MUST NOT treat reachability
   through `block_table` as a precondition for a parameter entry's validity.

   > **Note (non-normative):** The hazard this forecloses is a writer that zero-fills the
   > parameters of pages it regards as free. What a zero fill costs differs by scheme:
   > `0x03` forbids a zero scale outright, and `0x00` is one of MXFP's two reserved
   > exponent bytes, so for those two the result is an invalid descriptor. `0x04` does
   > permit a zero `absmax` — an all-zero block's absolute maximum is zero — so there a
   > zero fill stays valid but asserts that every element of those pages dequantizes to
   > zero. Neither side performs reachability analysis, and filling every entry with a
   > value the active scheme considers valid is cheaper than either side doing so.

7. **Empty cases.** `N` is derived from rule 3's formula and from nothing else. Four cases
   arise, and a reader MUST evaluate each on its own terms. They are four cases to check,
   not four independent conditions: the second and the fourth are one condition seen from
   two sides, since `pool_extent = num_pages * page_size` and `page_size` is at least `1`,
   so `pool_extent` is `0` exactly when `num_pages` is `0`.
   - **Empty logical batch** (`num_seqs = 0`, hence `shape[0] = 0`). This does not affect
     `N`: rule 3 derives `N` without reference to `shape[0]`. It does not trigger the
     empty-axis waiver in `quantization/per-block-affine.md` and `quantization/nf4.md`
     § Validity Constraints either, since rule 2 evaluates that waiver against
     `pool_extent`. What the descriptor stores is governed by invariant 4 and by rule 1's
     scheme-specific composition, not by `shape[0]`; see § Storage Invariants, and
     `data-model.md` § Empty Tensors for the general rule it yields to.
   - **Empty physical pool** (`num_pages = 0`). `N` is `0`.
   - **Empty non-paged dimension** (`num_heads = 0` or `head_dim = 0`, which ADR-007
     permits). `N` is `0` while `pool_extent` MAY be positive.
   - **Empty effective quantized extent** (`pool_extent = 0`) — the empty-pool condition
     above, read as an extent rather than as a count. MXFP (`0x05`) requires the effective
     quantized extent to be a **positive** multiple of `block_size`, so a reader MUST
     reject an MXFP descriptor on a block-paged tensor whose `pool_extent` is `0`.

   Whenever `N` is `0`, every parameter entry is empty: `byte_size` `0`, and a pointer that
   MAY be null. The authority for that differs by scheme, and rule 3 is not a universal
   one. For an asymmetric affine scheme referencing both a scale array and an explicit
   zero-point array — the only case rule 3's preamble covers — it is the `N = 0` branch of
   `quantization.md` § Buffer Table Placement Rules rule 3. For a symmetric affine scheme,
   for NF4 and for MXFP, it is the scheme's own § Referenced Buffer(s), whose exact byte
   sizes (`N * W`, `N * 4` and `N` respectively) evaluate to `0`.

   > **Note (non-normative):** A positive effective quantized extent and a zero parameter
   > count are not mutually exclusive, and nothing here requires `num_heads` or `head_dim`
   > to be positive. With `shape = [0, 0, 2]`, `num_pages = 1` and `page_size = 8`,
   > `pool_extent` is 8 and `N` is 0, and `page_pool` holds zero elements as well.
   > Conflating extent with count is how an earlier draft of this rule came to claim that
   > `num_seqs = 0` with `num_pages > 0` implies a positive `N`. MXFP's constraint turns
   > on the extent; buffer sizing turns on the count.

> **Note (non-normative):** Provisioning per *physical* page is what keeps prefix sharing
> numerically coherent. Because two sequences may name the same physical page ID in their
> `block_table` slices (see § Prefix Sharing), parameters provisioned per *logical*
> position in the batch would give the tokens of a shared page different parameters
> depending on which sequence reached them: the same storage bytes would dequantize to two
> different values. Resolving the paged-axis index through the same `block_table` as the
> values is what makes every aliased reference to a page numerically identical. The
> page-major *ordering* of the groups does not deliver that coherence — physical
> provisioning does. The ordering is chosen for locality, because it keeps the prefix of
> the parameter array stable as the pool grows, and because it matches `page_pool`'s own
> nesting.

> **Note (non-normative):** MXFP's prohibition on a partial trailing block is satisfied by
> construction on the paged axis: `pool_extent` is exactly `num_pages` whole blocks of
> `block_size = page_size`. A sequence's final page may hold fewer than `page_size` valid
> tokens, but that partialness is a property of the sequence, not of the pool.

## Sharding

A shard descriptor (see `memory-layout.md` § Splittability and Sharding) MUST NOT be
applied to a block-paged tensor in this version of the specification. A reader MUST reject
a block-paged descriptor that also carries a shard descriptor.

> **Note (non-normative):** Tensor-parallel / multi-GPU sharding of a block-paged KV cache
> (for example, splitting along the `num_heads` axis) is deferred to a future revision.
> Before sharding can be permitted, the interaction between a shard descriptor's
> `shard_offset` and the absolute `seq_ptr` offsets into the `block_table` must be resolved,
> since `seq_ptr` indexes the whole-batch block table rather than a shard-local slice. The
> normative rule for this version is stated above: a reader MUST reject a block-paged
> descriptor that also carries a shard descriptor.

## Alignment

All buffers MUST satisfy the alignment requirements in `buffer-protocol.md` (at least
64 bytes; page-aligned for GPU, IPC, or RDMA). All buffers in a block-paged descriptor
MUST share the same `device_tag` and `memory_class`.

## Framework Compliance

> **Note (non-normative):** There is no formal PagedAttention specification. This layout
> is designed to be faithful to the dominant inference frameworks, principally vLLM.
>
> In vLLM's FlashAttention / FlashInfer backend, the per-layer KV cache is stored as one
> tensor per key and per value with shape `[num_blocks, block_size, num_kv_heads,
> head_dim]`, and the default `block_size` is 16. The block table is a per-sequence list
> of physical block numbers, and sequences may share physical blocks (copy-on-write
> prefix sharing). These map onto Hurray as follows:
>
> | vLLM concept | Hurray block-paged |
> |---|---|
> | `num_blocks` | `num_pages` |
> | `block_size` (default 16) | `page_size` |
> | `num_kv_heads` | `num_heads` |
> | `head_dim` | `head_dim` |
> | per-K / per-V tensor | one descriptor per `kv_role` per `layer_index` |
> | per-sequence block table | `block_table` slice delimited by `seq_ptr` |
> | shared physical block | aliased page ID in `block_table` |
>
> Hurray encodes the **portable interchange layout**
> (`[num_blocks, block_size, num_kv_heads, head_dim]` per role), **not** a
> kernel-internal reshaped layout. In particular, the older `paged_attention_v1`
> key-cache reshape `[num_blocks, num_kv_heads, head_dim/x, block_size, x]` is an engine
> implementation detail and is out of scope for this layout. A producer that stores its
> cache in a kernel-internal layout MUST transpose to the interchange layout before
> emitting a block-paged descriptor.

## Example

A KV cache for layer 3, key role, with 2 sequences, `page_size = 4`, `num_pages = 5`,
`num_heads = 2`, `head_dim = 8`, element type `float16`. Sequence 0 has 6 tokens,
sequence 1 has 3 tokens, and sequence 1 reuses page 0 (a shared prefix):

```text
num_seqs    = 2
seq_ptr     (buffer 2): [0, 2, 3]
block_table (buffer 1): [0, 1, 0]
page_pool   (buffer 0): 5 * 4 * 2 * 8 = 320 float16 values

kv_role                = 0x00   (key)
layer_index            = 3
page_size              = 4
num_pages              = 5
paged_axis             = 0
block_table_index_type = 0x00   (uint32)
```

Sequence 0 occupies `block_table[0..2) = [0, 1]` (6 tokens span 2 pages: page 0 holds
tokens 0–3, page 1 holds tokens 4–5, with slots 6–7 of page 1 undefined). Sequence 1
occupies `block_table[2..3) = [0]` (3 tokens in page 0, slot 3 undefined), aliasing
page 0 — the shared prefix.
