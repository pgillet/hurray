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

A descriptor denotes exactly one logical value at each index of its index space. Where a
tensor is quantized, that value is the result of the dequantization arithmetic its scheme
specifies (`quantization.md`); where a tensor is a composite, it is the result of the
composition its `combine_op` specifies (`layouts/composite.md` § Composition Semantics).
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

A variant is **exact** when it is logically equal to its reference tensor, and **lossy**
otherwise. Both are variants.

A lossy variant is **not** an imprecise description of its reference tensor. It is a
tensor in its own right, denoting its own logical values exactly; what differs is which
tensor it denotes. A `float32` tensor quantized under a per-tensor affine scheme is a
lossy variant of the `float32` tensor it was derived from, and its own logical values are
exactly what its dequantization arithmetic specifies — so dequantizing it back to
`float32` yields an **exact** variant of the quantized tensor, while the original
`float32` tensor is in general recovered only approximately.

Three properties follow from the definition, and an implementation or a later section
MUST NOT assume otherwise:

- **A variant is a variant _of_ a designated reference tensor.** The relation is anchored,
  not free: naming a variant requires naming what it is a variant of.
- **The relation is not symmetric in general.** Exact variance is symmetric — logical
  equality is — but a lossy variant's reference tensor is not in general a variant of it.
- **The relation is not transitive.** A lossy variant of a lossy variant differs from the
  original reference tensor by more than any single target representation prescribes.

> **Note (non-normative):** `docs/adr/ADR-044-hurray-transcode-crate.md` § 1 states the
> membership rule of the reference implementation's conversion crate in these terms: an
> operation belongs there exactly when its output is a variant of its input. The
> definition above is what that rule quantifies over.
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

Aliasing and variance are independent, and the terms MUST NOT be used
interchangeably: two aliasing descriptors share bytes, while two variants of one tensor
in general do not. A conversion that leaves every byte in place produces a variant that
aliases its source; a conversion that changes the element type produces a variant that
cannot.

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
dimension has size `0`. An empty tensor is valid; its data buffer has size `0`
bytes.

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
