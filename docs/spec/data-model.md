# Data Model — Hurray Format Specification

> **Status:** Draft

> This section uses RFC 2119 key words: MUST, MUST NOT, REQUIRED, SHALL, SHALL NOT,
> SHOULD, SHOULD NOT, RECOMMENDED, MAY, and OPTIONAL.

## Scope

This section defines the **logical data model** of a Hurray tensor: the abstract
description of its shape and element structure, independent of how it is stored
in memory or encoded on the wire. All other sections of the specification
operate on the model defined here.

---

## Tensor

A **tensor** is a mapping from a bounded index space to values. A tensor is
characterised by:

- a **rank** — the number of dimensions,
- a **shape** — the size of each dimension.

The rank and shape together define the tensor's **index space**: the set of valid
indices (§ Shape). The tensor assigns exactly one value to each index in that space.

A tensor is therefore independent of how its values are stored. The element type
(§ Element Type), the memory layout (`memory-layout.md`), any quantization scheme
(`quantization.md`) and the placement of the bytes in a buffer
(`buffer-protocol.md`) are properties of a tensor's **representation**, defined in
§ Representation, Variant and Alias below. One tensor has many representations.

> **Note (non-normative):** An earlier revision of this section said that the element
> type and shape "fully determine the logical content of the tensor". They do not, and
> § Element Type says why: the element type is a *storage* type, and for a quantized
> tensor the quantization descriptor defines the mapping to values. A composite tensor's
> values likewise depend on its `combine_op` (`layouts/composite.md`). What determines a
> tensor's values is its representation as a whole.

### Composites and this definition

A **partition** composite and an **overlay** composite are tensors in the sense defined
above: each has an index space — the head's — and the composition determines the value at
every index in it (`layouts/composite.md` § Composition Semantics).

A **group** composite is **not** a tensor in that sense. Its members are independent
tensors under one head identity, with no spatial and no ordering semantics, and its head's
`shape` and `type_tag` are advisory: members MAY differ arbitrarily in rank, shape,
element type, layout and device (`layouts/composite.md` § Group). A group therefore has no
index space of its own and assigns no value to any index. It is a **collection of
tensors** delivered under one identity.

Every requirement in this section that is stated over a tensor — § Logical Value and
Logical Equality, and § Representation, Variant and Alias — applies to a group composite's
**members individually**, and not to the group. A group has no logical value, so two
groups are neither logically equal nor variants of each other; those relations hold or fail
between their members.

> **Note (non-normative):** `docs/adr/ADR-044-hurray-transcode-crate.md` § 7 relies on
> exactly this, and states it the same way: a group composite has "no statistics rule at
> all, because they have no single logical tensor". The classification here is what that
> reasoning was already assuming.

---

## Rank

The **rank** of a tensor is a non-negative integer that counts the number of
dimensions. It is encoded as a `uint32` in the tensor descriptor (`metadata.md`).

- A rank-0 tensor is a **scalar**: it contains exactly one element and has no
  shape array.
- A rank-1 tensor is a **vector**.
- A rank-2 tensor is a **matrix**.
- Higher ranks are used for batched inputs, activation maps, and weight tensors
  in neural networks.

The maximum rank is **64**. A writer MUST NOT emit a descriptor with `rank > 64`.
A reader MUST reject a descriptor with `rank > 64`. A conforming implementation
MUST support tensors of rank `0` through `64` inclusive (see
`docs/adr/ADR-008-normative-rank-cap-64.md`).

> **Note (non-normative):** The `uint32` rank field can encode values above 64,
> but those values are reserved and will be rejected. The cap matches PyTorch's
> MAX_DIMS = 64 and bounds the shape-array size at 512 bytes (64 × 8), enabling
> stack allocation on the descriptor-parsing hot path.

---

## Shape

The **shape** of a tensor is an ordered sequence of `rank` dimension sizes,
indexed from `0`. Dimension `0` is the outermost (slowest-varying) dimension
in row-major order; dimension `rank − 1` is the innermost (fastest-varying).

Each dimension size is encoded as a `uint64`. A dimension size:

- MUST be greater than or equal to `0`.
- A size of `0` denotes an **empty dimension**: the tensor contains no elements
  along that axis. The total element count of a tensor with any zero-size
  dimension is `0`.
- The value `0xFFFFFFFFFFFFFFFF` (`UINT64_MAX`) is the **dynamic dimension
  sentinel** — see [§ Dynamic Dimensions](#dynamic-dimensions) below.
- Any other value in the range `[1, 0xFFFFFFFFFFFFFFFE]` is a **static**
  dimension size.

For a scalar tensor (`rank = 0`), the shape is the empty sequence; no shape
bytes are present in the descriptor.

### Total Element Count

For a tensor with no dynamic dimensions, the total number of logical elements
is:

```text
element_count = product(shape[i] for i in 0 .. rank-1)
```

This product is `1` for a scalar. For a tensor with one or more zero-size
dimensions, `element_count = 0`.

A reader MUST NOT compute `element_count` for a tensor that has any dynamic
dimension without first resolving all dynamic dimensions to concrete values.

---

## Dynamic Dimensions

A dimension whose size is `0xFFFFFFFFFFFFFFFF` is **dynamic**: its concrete
value is not known at descriptor-write time and MUST be supplied by the reader
or the interchange protocol before the tensor's data buffer can be safely
accessed.

Rules for dynamic dimensions:

1. A reader MUST NOT compute buffer sizes, strides, or element counts for a
   tensor containing a dynamic dimension without first resolving it to a
   concrete value.
2. A writer that sets a dimension to `0xFFFFFFFFFFFFFFFF` MUST ensure the
   interchange channel provides a mechanism to communicate the resolved value
   before the data buffer is transferred (see `interchange.md`).
3. A quantization scheme that requires a statically known dimension size along
   its quantization axis (`axis`) MUST reject a descriptor whose `shape[axis]`
   is `0xFFFFFFFFFFFFFFFF`. The specific constraint is documented per scheme in
   `quantization/`.
4. Shard descriptors MUST NOT use dynamic dimensions (see `metadata.md`
   § Shard Section).

> **Note (non-normative):** Dynamic dimensions are intended for streaming and
> just-in-time dispatch scenarios, where a model producer does not know the
> batch size or sequence length at graph-compilation time. They are not a
> substitute for shape polymorphism at the type level.

---

## Element Type

The **element type** of a tensor is identified by a `uint8` `type_tag` defined
in `element-types.md`. All elements in a tensor share the same type tag.

The element type describes the **storage** representation of each element in
the data buffer. When a tensor is quantized (`HAS_QUANTIZATION` flag set), the
storage type is an integer or float8 type and the quantization descriptor
defines the mapping to real-valued elements. The storage type is always
orthogonal to the quantization scheme: `type_tag` never encodes quantization
semantics.

---

## Logical Value and Logical Equality

The **logical value** of a tensor at an index is the value the tensor assigns to that
index (§ Tensor). It is what a tensor descriptor *denotes*, as distinct from what the
descriptor stores.

A descriptor that describes a tensor denotes exactly one logical value at each index of
its index space. (A group composite's head describes no tensor and denotes no value —
§ Composites and this definition.) Where a tensor is quantized, that value is the result
of the dequantization arithmetic its scheme specifies (`quantization.md`); where a tensor
is a partition or overlay composite, it is the result of the composition its
`composition_rule` and `combine_op` specify (`layouts/composite.md`
§ Composition Semantics).
A descriptor's logical values are never approximate, whatever conversion produced the
descriptor — `element-types.md` § Dequantization and Wider Targets states the same
requirement for the dequantization case: "an interchange format defines one logical value
per descriptor".

Values are drawn from a single domain shared by every element type, so that a value is
independent of the type storing it:

- An integer value and a floating-point value are the **same** value when they are the
  same number: the integer `1` and the floating-point `1.0` are one value.
- The two boolean values **are** the numbers `0` and `1`: `false` is `0` and `true` is
  `1` (§ Element Type, and `element-types.md` § Boolean Type, which fixes the bit
  values).
- A positive zero and a negative zero are **distinct** values
  (`layouts/strided.md` § Aliasing).
- All NaNs are **one** value: neither the payload nor the sign of a NaN participates
  (`element-types.md` § Non-Finite Values).
- A complex value is the pair of its real and imaginary components
  (`element-types.md` § Complex Types).

Two tensors are **logically equal** when their index spaces are equal and they assign the
same value to every index in that space.

Logical equality is weaker than the **agreement** `layouts/strided.md` § Aliasing
requires across an aliased index set, which is identity of *element encodings* — the same
bit pattern. Agreement implies logical equality; the converse does not hold, because two
NaNs with different payloads are one logical value and two distinct encodings. The two
relations are not interchangeable, and a requirement stated over one MUST NOT be read as a
requirement over the other.

Logical equality is a property of what two descriptors denote, and of nothing else. It
MUST NOT be inferred from, nor made conditional on, whether a conversion between the two
representations is defined, admissible, or offered by any implementation.
`element-types.md` § Conversion Arithmetic governs the arithmetic of a conversion an
implementation performs and requires no implementation to offer any particular one.

> **Note (non-normative):** That requirement is stated because the inference is tempting
> and wrong. `bool` → an integer type is an exact conversion, while `integer` → `bool` is
> conditional and an implementation MAY decline to offer it at all
> (`element-types.md` § Conversion Arithmetic). The asymmetry is about conversion, not
> about values: a `bool` tensor of `[true, false]` and an `int8` tensor of `[1, 0]` are
> logically equal.

---

## Representation, Variant and Alias

### Representation

A tensor's **representation** is how its logical values are encoded and stored. It
comprises the element type (§ Element Type), the memory layout
(`memory-layout.md`), the packing of sub-byte elements, any quantization scheme
(`quantization.md`), the byte order (`element-types.md` § Byte Order), and the placement
of the bytes — the buffer's alignment and the tensor's `byte_offset` within it
(`buffer-protocol.md`). A tensor descriptor (`metadata.md`) states one representation.

### Variant

A **variant** of a reference tensor is a tensor represented differently, whose logical
value is either identical to that of the reference tensor or differs solely as prescribed
by the specification's conversion arithmetic for the target representation
(`element-types.md` § Conversion Arithmetic, `quantization.md`).

A variant has the **same index space** as its reference tensor. A description with a
different index space describes a different tensor (§ Tensor), however many bytes the two
share: a reshape is therefore not a variant, and neither is a sub-region of a tensor.

A variant is **exact** when it is logically equal to its reference tensor, and **lossy**
otherwise. Both are variants.

Exactness is a property of the **pair of tensors**, not of any conversion that may relate
them. A conversion that is capable of losing precision yields an exact variant whenever no
value actually changes: a `float32` tensor holding `[1.0, 2.0]` converted to `float16` is
an **exact** variant, because `float16` represents both values, even though the same
conversion applied to other data would not be. So "lossy conversion" and "lossy variant"
are different statements, and only the second is defined here.

The two halves of the definition are also reached differently, and this matters when no
conversion is in view:

- The **first** disjunct — logical equality — stands on its own. Two descriptors that
  denote the same tensor are exact variants of each other whatever arithmetic does or does
  not relate their representations, and whether or not any implementation offers a
  conversion between them. This follows from § Logical Value and Logical Equality, which
  forbids making logical equality conditional on convertibility.
- The **second** disjunct — a difference the target representation's prescribed arithmetic
  accounts for — is the only one that requires governed arithmetic. Where the
  specification governs no conversion between two representations, two descriptors over
  them can still be exact variants, but they cannot be **lossy** variants: there is no
  prescribed difference for the difference to be.

> **Note (non-normative):** An implementation that must decide exactness from descriptors
> alone, before reading any data, necessarily answers a *conservative* version of the
> question — "does every value of the source representation survive into the target?" —
> which is a property of the two representations. That is a sound way to establish
> exactness and not a way to refute it: a representation pair that fails it still yields an
> exact variant on data that happens not to round.

A lossy variant is **not** an imprecise description of its reference tensor. It is a
tensor in its own right, denoting its own logical values exactly; what differs is which
tensor it denotes.

A quantized tensor is the worked case. A `float32` tensor quantized under a per-tensor
affine scheme is a variant of the `float32` tensor it was derived from — **lossy** for data
whose values do not all land on the scheme's representable grid, and exact for data whose
values do. Its own logical values are the `float32` values its scheme's dequantization
arithmetic specifies
(`quantization.md`, and `element-types.md` § Dequantization and Wider Targets, which
requires that `float32` result and forbids recomputing it at higher precision). So
dequantizing it to `float32` yields an **exact** variant of the quantized tensor — exact
against that specified `float32` interpretation, which *is* the quantized tensor's logical
value, and not against any real number the original data may have held. The original
`float32` tensor is in general recovered only approximately, and recovering it exactly is
not what makes the dequantization exact.

> **Note (non-normative):** The distinction matters because the two readings disagree
> wherever a scheme's arithmetic is not exactly invertible in the reals, which is almost
> everywhere. "Exact" here means "reproduces the value this descriptor denotes", never
> "recovers the value some earlier descriptor denoted". Dequantizing to `float64` is exact
> in the same sense, because § Dequantization and Wider Targets requires widening the
> specified `float32` result rather than recomputing in `float64`.

Three properties of the relation follow from the definition. An implementation or a later
section MUST NOT rely on any of the three holding more strongly than stated here:

- **A variant is a variant _of_ a designated reference tensor.** The relation is anchored,
  not free: naming a variant requires naming what it is a variant of.
- **The relation is not symmetric in general.** Exact variance is symmetric — logical
  equality is — but a lossy variant's reference tensor is not in general a variant of it.
- **The relation is not guaranteed to be transitive.** If `B` is a variant of `A` and `C`
  a variant of `B`, `C` need not be a variant of `A`. Converting through an intermediate
  representation MAY introduce a difference that no single conversion from `A` to `C`
  prescribes — double rounding is the usual mechanism — in which case `C` is not a variant
  of `A`. It also MAY coincide exactly with the direct conversion, in which case it is.
  Which of the two holds depends on the three representations and on the values, so a
  requirement stated over a variant of `A` MUST NOT be assumed to survive a chain, and a
  chain MUST NOT be assumed to break it.

  > **Note (non-normative):** `float32` → `float16` → `float8_e5m2` is the case to have in
  > mind. Each step rounds under § Rounding, and the composition can land on a different
  > `float8_e5m2` value than `float32` → `float8_e5m2` does directly — which is why
  > `element-types.md` § Dequantization and Wider Targets forbids recomputing a
  > dequantization at higher precision, and why a conforming implementation converting
  > `A` to `C` converts once rather than through a convenient intermediate.

> **Note (non-normative):** `docs/adr/ADR-044-hurray-transcode-crate.md` § 1 states the
> membership rule of the reference implementation's conversion crate in these terms — an
> operation belongs there when it changes a tensor's representation and not its logical
> value — and the definition above is what that rule quantifies over for a one-to-one
> conversion. That crate also assembles and splits tensors (shards, and the members of a
> composite), which relates index spaces rather than preserving one, and is therefore not
> a variant relation.
>
> The word carries one unrelated sense elsewhere in the specification:
> `element-types.md` § Float8 Variants names the members of the `float8` family. That is
> a statement about element *types*, not about tensors, and nothing in this section
> applies to it.

### Alias

An **alias** is a reference to the same physical storage as another reference. Aliasing is
a property of *storage*, never of logical values, and it occurs at every granularity the
format addresses:

| Granularity | Where | Two references that alias |
|---|---|---|
| element | `layouts/strided.md` § Aliasing | two indices of one tensor sharing one element offset |
| page | `layouts/block-paged.md` | two `block_table` entries naming one physical page |
| buffer | `buffer-protocol.md` § Ownership, Referencing and Aliasing | two tensor descriptors referencing one buffer |

Aliasing, variance and logical equality are **three distinct relations**, and the terms
MUST NOT be used interchangeably. Of any two descriptors one may ask:

1. Do they denote the same tensor? (§ Logical Value and Logical Equality)
2. Is one a variant of the other? (§ Variant)
3. Do they reference the same physical storage? (this subsection)

**Aliasing is independent of the other two**, in both directions: it neither establishes
nor is established by logical equality or variance. **Logical equality and variance are
not independent of each other**, and the definition is what ties them: for two descriptors
with the same index space and different representations, logical equality and an *exact*
variant relation are the same thing, and a *lossy* variant is by definition not logically
equal to its reference. So question 1 answers the exact/lossy half of question 2, and
question 3 answers neither.

Two descriptors MAY alias one buffer and denote different
tensors — a different shape, or an element type under which the same bytes mean something
else. Two descriptors MAY alias one buffer and denote the same tensor, including under
**different element types**: an `int8` descriptor and a `uint8` descriptor over bytes that
are all at most `0x7F` denote the same values, so they are exact variants of each other
*and* aliases. And two descriptors MAY be variants without aliasing, which is the ordinary
case whenever bytes had to be rewritten.

Aliasing depends on storage identity alone. In particular, an element type that differs
between two descriptors neither establishes nor precludes aliasing, and neither
establishes nor precludes logical equality.

> **Note (non-normative):** The `int8` / `uint8` case is worth following through, because
> it is the one where all three questions come apart. `element-types.md`
> § Conversion Arithmetic refuses *reinterpreting* a signed integer's bits as unsigned,
> on the ground that `-1` and `255` are not the same number — a statement about the
> conversion in general, which is value-changing for some data. For bytes that are all at
> most `0x7F` it changes nothing, and the two descriptors denote one tensor. A refused
> conversion and a pair of logically equal descriptors are not in conflict: the first is
> about what an implementation may compute, the second about what two descriptors mean.

### Examples

> **Note (non-normative):** This subsection illustrates the three questions above; it
> states no requirement. Every row names its **values**, because that is what two of the
> three answers depend on — none of these rows generalises to a conversion, an element type
> pair, or a layout pair on its own.
>
> The **Variant?** column reads left to right: it answers whether the *second* descriptor
> is a variant of the *first*, the first being the reference tensor. The direction is
> immaterial for an exact variant, logical equality being symmetric, and material for a
> lossy one (§ Variant).

| Two descriptors | Same tensor? | Variant? | Alias? |
|---|---|---|---|
| row-major and column-major over `[[1, 2], [3, 4]]` | yes | yes, exact | no — the two orders need different bytes |
| row-major and column-major over a rank-1 tensor, or any shape with at most one axis of extent above 1 | yes | yes, exact | **yes, possible** — the two layouts address identically, so one buffer serves both |
| `float16` `[1.0, 2.0]` and `float32` `[1.0, 2.0]` | yes | yes, exact | no |
| `float32` `[1.0, 2.0]` and `float16` `[1.0, 2.0]` | yes | yes, **exact** — `float16` holds both values, so nothing rounds | no |
| `float32` `[1.0, 65520.0]` and `float16` `[1.0, inf]` | no | yes, **lossy** — § Overflow prescribes the infinity | no |
| `int8` `[1, 2, 3]` and `uint8` `[1, 2, 3]` over one buffer | yes | yes, exact | **yes** |
| `int8` `[-1]` and `uint8` `[255]` over one buffer | no | no — no governed arithmetic produces one from the other, and they are not logically equal | **yes** |
| `float32` `[1.0, 2.0]` and `int8` `[1, 2]` | yes | yes, **exact** — logical equality needs no governed conversion | no |
| `float32` `[1.5]` and `int8` `[2]` | no | **no** — not logically equal, and no governed arithmetic prescribes the difference | no |
| a `float32` tensor and the per-tensor affine `int8` tensor quantized from it, where at least one value does not land on the grid | no | yes, lossy | no |
| a quantized `int8` tensor and the `float32` tensor dequantized from it | yes — against the specified `float32` interpretation (§ Variant) | yes, exact | no |
| `[[1, 2], [3, 4]]` and a `[4]`-shaped description of the same four elements | no — a different index space is a different tensor (§ Tensor) | **no** | possibly, and irrelevant to the first two answers |
| two descriptors over one buffer with different shapes | no | no | **yes** |

Four readings the table is meant to prevent:

- **"Narrowing is lossy."** Rows 4 and 5 differ only in their values. Whether a variant is
  exact is decided by the tensors, not by the representations.
- **"A different element type cannot alias."** Rows 6 and 7 share a buffer across a
  signedness change; what differs between them is only whether the values agree.
- **"Ungoverned arithmetic excludes a variant."** Rows 8 and 9 differ only in their values.
  The absence of a governed conversion prevents a *lossy* variant, never an exact one.
- **"A shared buffer means a shared tensor."** Rows 7, 12 and 13 alias and denote different
  tensors.

Successive conversions illustrate the transitivity caveat in § Variant. `float32` →
`float16` → `float8_e5m2` produces a tensor that is a variant of the `float16` one for
certain, and a variant of the `float32` one only where the two roundings agree with
rounding once. Nothing is wrong with the chain — each step is a conversion the
specification governs — but the relation to the original tensor is not something a chain
establishes.

---

## Scalar Tensors

A scalar tensor has `rank = 0`. Its shape is empty. It contains exactly one
element. The data buffer size is `sizeof(element_type)` bytes (or a partial
byte for sub-byte types; see `element-types.md` § Sub-Byte Packing).

A scalar tensor MUST NOT carry a strided, tiled, or sparse layout descriptor;
only row-major (`0x01`) is permitted for scalars.

> **Note (non-normative):** Scalar tensors arise as outputs of reduction
> operations (e.g., loss values) and as single-element configuration parameters.

---

## Empty Tensors

A tensor is **empty** if `element_count = 0`. This occurs when at least one
dimension has size `0`. An empty tensor is valid.

An empty tensor's data buffer has size `0` bytes, unless the layout explicitly
defines a physical storage extent that remains applicable to a logically empty
tensor, in which case that extent governs and MUST be satisfied exactly. Only
such an extent displaces the zero-byte rule: this paragraph permits no unused
storage that a layout does not itself require.

> **Note (non-normative):** `layouts/block-paged.md` is the case this
> specification defines. Its `page_pool` extent is a function of `num_pages`,
> `page_size` and the non-paged dimensions rather than of `shape[0]`, so it
> remains applicable when the batch holds no sequences — see
> `layouts/block-paged.md` § Storage Invariants. Logical emptiness and physical
> storage emptiness are separate properties there; `element_count = 0` remains
> the definition of an empty tensor. Which of that layout's quantities are
> positive follows from their own formulas and not from logical emptiness: both
> the stored slot count and the quantization-parameter count are products that
> include the non-paged dimensions, so a zero-sized one empties them however
> many pages the pool holds.

An empty tensor MUST still carry a complete, valid descriptor with a correct
element type, layout tag, buffer table, and any applicable quantization
descriptor. A reader MUST accept an empty tensor without treating it as an
error. A zero-length data buffer MAY be represented with a null pointer; the
64-byte alignment requirement does not apply to a zero-length buffer.

> **Note (non-normative):** The decision to permit empty tensors is recorded in
> `docs/adr/ADR-007-permit-empty-tensors.md`. The primary motivation is
> round-trip fidelity with PyTorch, NumPy, JAX, Apache Arrow, and DLPack, all
> of which permit zero-size dimensions.

---

## Relationship to Other Sections

- **`element-types.md`** defines the `type_tag` values, sub-byte packing rules,
  and the Tier 1 / Tier 2 type classification.
- **`memory-layout.md`** defines how the logical index space described by the
  shape is mapped to a linear buffer: strides, block shapes, sparse indices.
- **`metadata.md`** defines the binary encoding of rank, shape, and all other
  descriptor fields on the wire.
- **`quantization.md`** defines how storage elements are mapped to real-valued
  elements when `HAS_QUANTIZATION` is set.
- **`interchange.md`** defines how dynamic dimensions are resolved during
  runtime tensor exchange.
- **`buffer-protocol.md`** defines the buffers a representation's bytes live in,
  and distinguishes ownership, referencing and aliasing
  (§ Ownership, Referencing and Aliasing).
- **`layouts/composite.md`** defines the composition that determines a composite
  tensor's logical values.

---

## Open Questions

All open questions in this section are resolved. See `docs/adr/ADR-007-permit-empty-tensors.md` (OQ-2) and `docs/adr/ADR-008-normative-rank-cap-64.md` (OQ-1).
