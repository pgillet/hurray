# Per-Block Affine Quantization — Hurray Format Specification

**Scheme tag:** `0x03` | **Tier:** 1

> This section uses RFC 2119 key words: MUST, MUST NOT, REQUIRED, SHALL, SHALL NOT,
> SHOULD, SHOULD NOT, RECOMMENDED, MAY, and OPTIONAL.

## Description

The tensor is divided into fixed-size blocks along a specified axis, contiguous
in logical index order along that axis and not necessarily contiguous in storage.
Each block carries its own `scale` (and optionally `zero_point`). This scheme
covers the **single-level** GGUF block-quantized formats — those carrying one
scale, and optionally one zero point, per block (e.g., `Q8_0`, `Q4_0`, `Q4_1`) —
at the descriptor level; those layouts are representable by choosing the
appropriate storage type, block size, and flags.

The GGUF K-quant family (`Q2_K`–`Q6_K`) is **not** expressible under this
scheme. Those formats apply a second, super-block scaling level: the per-block
scales are themselves quantized and scaled by a shared factor, which this
scheme's single `scale` array cannot represent. See `quantization.md` § Open
Questions, where nested and two-level scale descriptors are deferred to the
reserved `0x60`–`0x7F` tag range.

## Binary Encoding

Total descriptor length: **24 bytes**.

| Offset | Field | Type | Description |
|--------|-------|------|-------------|
| 0 | `scheme_tag` | `uint8` | MUST be `0x03`. |
| 1 | `scheme_version` | `uint8` | MUST be `0x01`. For the version compatibility policy, see `quantization.md` § Version Compatibility. |
| 2 | `flags` | `uint16` | Scheme-specific flags (see below). Reserved bits MUST be `0`. |
| 4 | `axis` | `uint32` | Index of the axis along which the tensor is divided into blocks. MUST be strictly less than `rank`. |
| 8 | `block_size` | `uint32` | Number of **logical elements** per block along `axis`. MUST be a power of two and MUST be greater than or equal to `2`. |
| 12 | `scale_buffer_index` | `uint32` | Index in the buffer table of the buffer holding the `scale` array. |
| 16 | `zero_point_buffer_index` | `uint32` | Index in the buffer table of the buffer holding the `zero_point` array. Ignored when the `SYMMETRIC` flag is set; writers SHOULD set it to `0xFFFFFFFF` in that case. |
| 20 | `scale_type_tag` | `uint8` | Storage type of the scale values. MUST be `0x01` (`float16`), `0x02` (`bfloat16`), or `0x03` (`float32`). |
| 21 | `_reserved` | `uint8[3]` | MUST be `0x00`. |

All multi-byte fields MUST be encoded in little-endian byte order.

**Flags bits:**

| Bit | Name | Meaning |
|-----|------|---------|
| 0 | `SYMMETRIC` | If set, the `zero_point` array is implicitly all zeros; `zero_point_buffer_index` MUST be `0xFFFFFFFF`. |
| 1–15 | (reserved) | MUST be `0`. |

## Block Layout

Let `S = shape[axis]` (resolved; MUST NOT be the dynamic dimension sentinel) and
`K = block_size`. The number of blocks along `axis` is:

```text
num_blocks_per_axis = ceil(S / K)
```

The total number of blocks across the whole tensor is:

```text
num_blocks = num_blocks_per_axis * product(shape[j] for j != axis)
```

Block index `b` at a tensor position `[i_0, ..., i_{rank-1}]` is computed as
follows. Let `outer` be the linear index formed from all dimensions except
`axis` using row-major order over those dimensions. Then:

```text
b = outer * num_blocks_per_axis + floor(i_axis / K)
```

Where a layout-specific composition rule substitutes a different selection function for
the quantized axis — for example `layouts/block-paged.md` § Paged-Axis Quantization
Parameters rule 4 — a reader MUST compute `b` by that rule instead.

> **Note (non-normative):** This mapping preserves the tensor's row-major
> traversal order along non-quantized dimensions, which matches GGUF's linear
> layout for 2-D weight matrices. Writers targeting column-major traversal
> SHOULD use a column-major tensor layout rather than altering the block
> mapping.

## Partial Trailing Blocks

If `S` is not a multiple of `K`, the final block along `axis` at each outer
position contains `S mod K` valid logical elements.

A block is a group of logical indices. It imposes no storage arrangement of its
own: no element stride, no alignment, and no allocation size. The storage address
of every valid element MUST be computed from the tensor's declared layout and
storage element type, exactly as for an unquantized tensor. A reader MUST NOT
derive a padded element stride from `block_size`, and a partial trailing block
requires no storage for positions outside the tensor's logical index space.

The scale (and zero-point) arrays MUST contain one entry per block, including
the partial final block.

Padding required by the declared layout or by the storage type's packing is
unaffected and remains governed by `memory-layout.md` and the layout's own
section.

> **Note (non-normative):** A writer that needs the physically padded arrangement
> an external block-quantized format uses — a full `K` elements of storage at
> every outer position — can still describe it, by declaring a strided layout
> whose stride along the enclosing axis reserves the padded extent. The padding
> then sits in gaps that layout already defines, and `memory-layout.md`
> § Buffer Size accounts for them. What this section forbids is *implying* such
> an arrangement by choosing a quantization scheme: the layout states where
> elements are, and the scheme states how to interpret them.
>
> No rule fixes the content of storage a partial block does not occupy, because
> under this section no such storage exists. A zero fill would not have been a
> neutral value in any case: under NF4 a storage code of `0` decodes to `-1.0`,
> not to a logical zero.

## Referenced Buffers

The `scale` array holds exactly `N` consecutive values of `scale_type_tag` in
little-endian byte order. When the `SYMMETRIC` flag is not set, the `zero_point`
array holds exactly `N` consecutive `int32` values in little-endian byte order.
`N` is `num_blocks`, unless a layout-specific composition rule states a
different parameter count — for example `layouts/block-paged.md` § Paged-Axis
Quantization Parameters — in which case that count is `N` instead.

Where each array begins within its buffer table entry, and how large that entry
MUST be, is governed by `quantization.md` § Buffer Table Placement Rules rule 3,
which uses this same `N`; this section does not restate those sizes. Rule 3 is
scoped to schemes that reference both arrays. For a symmetric per-block-affine
tensor, which references the `scale` array alone, that array MUST begin at byte
offset `0` within its entry and the entry's `byte_size` MUST be exactly
`N * sizeof(scale_type_tag)`.

A reader MUST reject a descriptor whose `scale_buffer_index` or (when
applicable) `zero_point_buffer_index` is greater than or equal to
`buffer_count`.

## Dequantization Formula

Let `b` be the block index for a storage element `q` at logical position
`[i_0, ..., i_{rank-1}]`, computed as above. Let `s = scale[b]` and, if the
`SYMMETRIC` flag is set, `z = 0`, else `z = zero_point[b]`.

```text
x_real = s * (q - z)
```

`quantization.md` § Affine Dequantization Arithmetic specifies how this
expression is evaluated: the difference `q - z` is computed exactly, converted to
`float32`, and then multiplied by `s` widened losslessly to `float32`.

`z` is subtracted exactly as stored. See `quantization.md` § Zero-Point
Convention for the normalization a writer MUST apply when converting from a
toolchain that stores a biased zero point — the case that arises when a
group-quantized GPTQ or AWQ tensor without activation-order permutation is
mapped onto this scheme.

The inverse mapping — which quantum a writer stores for a real value, given `s` and `z` — is
`quantization.md` § Quantization Arithmetic. Deriving `s` and `z` from data is out of
scope (§ Parameter Derivation there).

Because `scale_type_tag` admits `float16` and `bfloat16` here, a writer MUST quantize
against `s` as that type stores it, and never against a wider value it was rounded
from: the two differ, and every conforming reader uses the stored one.

## Validity Constraints

- `axis` MUST satisfy `axis < rank`.
- `block_size` MUST be a power of two and MUST be greater than or equal to `2`.
- When `shape[axis]` is greater than `0`, `block_size` MUST be less than or equal to `shape[axis]`. A reader MUST reject a descriptor whose `block_size` exceeds a non-zero `shape[axis]`. Where a layout-specific composition rule substitutes a different extent for the quantized axis — for example `layouts/block-paged.md` § Paged-Axis Quantization Parameters — this bound MUST be evaluated against that extent instead of against `shape[axis]`.
- When `shape[axis]` equals `0` (an empty quantization axis, per ADR-007), the upper-bound check is waived. The `block_size` field MUST still be a power of two greater than or equal to `2`, but its value has no effect on buffer sizing: `num_blocks` evaluates to `0`, and the scale and zero-point buffers MUST have byte size `0` (their pointers MAY be null per `buffer-protocol.md`). Where a layout-specific composition rule substitutes a different extent for the quantized axis, the waiver is triggered by that extent being `0`, not by `shape[axis]` being `0`.
- `shape[axis]` MUST NOT equal `0xFFFFFFFFFFFFFFFF`.
- Every `scale` value MUST be a finite, non-zero value.
- Every explicit `zero_point` value MUST lie within the representable range of the declared storage element type. For example, for a `uint4` storage type every `zero_point` MUST be in `[0, 15]`. A reader MUST reject a descriptor that violates this constraint.
- `scale_type_tag` MUST be one of `0x01`, `0x02`, `0x03`.

> **Note (non-normative):** Permitting `block_size` to exceed `shape[axis]` when the axis is empty preserves the producer's declared quantization granularity across shape changes (for example, a filter that selects zero rows from an otherwise per-block-quantized weight tensor). The descriptor remains structurally valid and round-trippable; no blocks are materialized.

> **Note (non-normative):** The case `block_size = shape[axis]` — a single
> block covering the entire quantized axis — is intentionally permitted. It
> is a degenerate but valid configuration that produces semantics equivalent
> to per-tensor affine quantization along that axis (one shared
> `scale`/`zero_point` pair per outer position). Readers MUST handle it
> identically to any other `block_size` value; there is no separate code
> path.

## Valid Storage Types

The storage type (`type_tag` in the tensor descriptor) MUST be one of:

- `int8` (`0x10`), `uint8` (`0x11`)
- `int4` (`0x48`), `uint4` (`0x49`)
- `int2` (`0x4A`), `uint2` (`0x4B`)

A reader MUST reject a descriptor whose storage type is not in this list.

> **Note (non-normative):** Wider integer storage types (`int16` and above) are
> not permitted for per-block affine because block quantization is only
> beneficial at low bit widths. A writer wishing to apply per-block scaling to
> wider storage types should use per-channel affine (`0x02`) instead.
