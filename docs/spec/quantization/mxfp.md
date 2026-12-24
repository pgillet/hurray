# MXFP (OCP Microscaling) Quantization — Hurray Format Specification

**Scheme tag:** `0x05` | **Tier:** 2

> This section uses RFC 2119 key words: MUST, MUST NOT, REQUIRED, SHALL, SHALL NOT,
> SHOULD, SHOULD NOT, RECOMMENDED, MAY, and OPTIONAL.

## Description

A block quantization format standardized by the Open Compute Project
Microscaling specification (OCP MX v1.0). A contiguous block of elements along
a chosen axis shares a single `float8_e8m0` exponent-only scale. Each element
within the block is stored as one of several supported narrow numeric types.
This is the format used by NVIDIA Blackwell Tensor Cores for MXFP8/MXFP6/MXFP4
compute.

The block size is a descriptor field (`block_size`). The OCP MX v1.0 canonical
value is `32`; other power-of-two values are permitted by this specification to
accommodate future OCP revisions and hardware variants.

The block index computation follows the same rule as Per-Block Affine
(see `quantization/per-block-affine.md` § Block Layout), with the
descriptor-specified `block_size`.

## Binary Encoding

Total descriptor length: **16 bytes**.

| Offset | Field | Type | Description |
|--------|-------|------|-------------|
| 0 | `scheme_tag` | `uint8` | MUST be `0x05`. |
| 1 | `scheme_version` | `uint8` | MUST be `0x01`. For the version compatibility policy, see `quantization.md` § Version Compatibility. |
| 2 | `flags` | `uint16` | MUST be `0x0000`. No flags are defined for this scheme. |
| 4 | `axis` | `uint32` | Index of the axis along which the tensor is divided into microscaling blocks. MUST be strictly less than `rank`. |
| 8 | `block_size` | `uint32` | Number of logical elements per microscaling block along `axis`. MUST be a power of two in the range `[16, 2048]`. The OCP MX v1.0 canonical value is `32`. |
| 12 | `scale_buffer_index` | `uint32` | Index in the buffer table of the buffer holding the per-block `float8_e8m0` scales. |

All multi-byte fields MUST be encoded in little-endian byte order.

## Referenced Buffer

The `scale` buffer MUST contain exactly `N` consecutive `float8_e8m0` values, one
byte each, starting at byte offset `0` within the referenced buffer. Its byte size
MUST be exactly `N` bytes.

`N` is `num_blocks`, unless a layout-specific composition rule states a different
parameter count — for example `layouts/block-paged.md` § Paged-Axis Quantization
Parameters — in which case that count is `N` instead.

`num_blocks` is computed identically to the Per-Block Affine scheme using the
descriptor-specified `block_size`, with the additional MXFP constraint that
`shape[axis]` is a positive multiple of `block_size` (no partial trailing
block — see Validity Constraints below). The full count across the whole
tensor is:

```text
num_blocks = (shape[axis] / block_size) * product(shape[j] for j ≠ axis)
```

(exact division — `shape[axis]` MUST be a positive multiple of `block_size`;
see Validity Constraints). See `quantization/per-block-affine.md` § Block
Layout for the derivation; MXFP differs only in disallowing partial trailing
blocks.

That derivation, and the block-index selection it defines, carry the layout
override stated there: where a layout-specific composition rule substitutes a
different selection function for the quantized axis — for example
`layouts/block-paged.md` § Paged-Axis Quantization Parameters rule 4 — a reader
MUST compute the block index by that rule instead.

The bit patterns `0x00` and `0xFF` in any scale byte are reserved (NaN per OCP MX v1.0 § 5.6; see `element-types.md` § float8_e8m0) and MUST NOT appear in the scale buffer. A reader encountering `0x00` or `0xFF` in the scale buffer MUST treat the descriptor as invalid.

## Dequantization Formula

Let `b` be the block index for a storage element at logical position
`[i_0, ..., i_{rank-1}]`. Let `e = scale[b]` be the `float8_e8m0` byte. The
shared exponent scale is:

```text
s = 2^(e - 127)
```

If the storage type is a float type (`float8_e4m3`, `float8_e5m2`, `float4_e2m1`, `float6_e2m3`, `float6_e3m2`):

```text
x_real = s * float_value_of(q)
```

where `float_value_of(q)` is the real number represented by the storage element
`q` interpreted according to `element-types.md` and the OCP MX v1.0 value maps
for the respective type.

If the storage type is an integer type (`int8`, `int4`):

```text
x_real = s * int_value_of(q)
```

where `int_value_of(q)` is the signed integer value of `q`. This MXFP integer
form is equivalent to per-block symmetric affine quantization with a
power-of-two scale and no zero point.

All arithmetic is performed in `float32` (or higher) precision; the shared
exponent `s` is itself exactly representable in `float32` for every valid
`float8_e8m0` bit pattern except `0xFF` (which is prohibited above).

## Quantization Formula

`quantization.md` § Source Normalization applies first: a non-finite source is
refused, and a wider source is narrowed to `float32` **before** the division.

Let `e` be the block's `float8_e8m0` byte and `s = 2^(e - 127)` its shared exponent
scale. The storage element for a normalized source value `x` is `x / s`, encoded in
the storage type:

- for a **float** storage type, by the narrowing conversion of `element-types.md`
  § Conversion Arithmetic — round to nearest with ties to even — subject to the
  saturation rule below;
- for an **integer** storage type (`int8`, `int4`), by rounding the quotient to an
  integer, to nearest with ties to even, and clamping it to the storage type's
  range. This is `quantization.md` § Quantization Arithmetic § Affine Schemes with
  `z = 0` — the forward direction of the equivalence § Dequantization Formula states.

The division is evaluated in `float32`. Three rules complete the mapping:

- **An overflow saturates to the largest finite magnitude of the quotient's sign,
  and MUST NOT produce an infinity.** This departs from `element-types.md`
  § Overflow, whose infinity arm covers `float8_e5m2` — and it has to, because that
  rule governs a conversion whose destination holds the **value**, where the
  target's infinity is its own answer for a magnitude it cannot reach. Here the
  destination holds a factor of the value, `x / s`, and § Dequantization Formula
  multiplies it back: an infinity stored for a finite `x` dequantizes to an
  infinity, substituting a non-finite value for a finite source, which
  `element-types.md` § Non-Finite Values forbids in the other direction for the same
  reason. The quotient itself can overflow `float32`, a shared exponent reaching
  `2^-126`, and saturates the same way.
- **A zero quotient keeps its sign** where the storage type represents a signed zero,
  which every float storage type this scheme permits does — `float4_e2m1` encodes
  `-0.0` as `0x8` and the `float6` pair encode zero sign-preservingly
  (`element-types.md` § Sub-Byte Floating-Point Types). A negative source value whose
  quotient rounds to zero therefore stores a negative zero, as
  `element-types.md` § Subnormals and Signed Zero requires of every floating-point
  destination. An integer storage type has no signed zero and the sign is dropped.
- **Overflow and saturation are properties of the conversion, not of the
  descriptor.** What a storage type's own bit patterns may encode, and what a
  dequantization of them may produce, are § Valid Storage Types' and
  § Dequantization Formula's questions.

How a writer derives `e` is out of scope, as `quantization.md` § Parameter
Derivation states for the affine schemes.

> **Note (non-normative):** OCP MX v1.0 derives it from the block's absolute
> maximum, as `s = 2^(floor(log2(absmax)) - emax_elem)` where `emax_elem` is the
> largest exponent of the storage type, and that derivation is the one MX-compatible
> hardware expects. It does **not** by itself keep the saturation rule above out of
> reach: a block of sixteen `7.5` values into `float4_e2m1` storage gives
> `floor(log2(7.5)) = 2` and `emax_elem = 2`, so `s = 1` and every element saturates
> at that type's largest finite magnitude, `6.0`. A writer that wants no saturation
> has to check the derived exponent against the quanta it produces and widen it.

## Validity Constraints

- `axis` MUST satisfy `axis < rank`.
- `block_size` MUST be a power of two in the range `[16, 2048]`. A reader MUST reject a descriptor whose `block_size` is not a power of two, is less than `16`, or exceeds `2048`. Values below 16 have no hardware Tensor Core support and are not valid under any OCP MX revision.
- `shape[axis]` MUST NOT equal `0xFFFFFFFFFFFFFFFF`.
- `shape[axis]` MUST be a positive multiple of `block_size`. Unlike Per-Block Affine and NF4, MXFP does NOT permit partial trailing blocks; all blocks MUST be full. A reader MUST reject a descriptor whose `shape[axis]` is not a positive multiple of `block_size`. Where a layout-specific composition rule substitutes a different extent for the quantized axis — for example `layouts/block-paged.md` § Paged-Axis Quantization Parameters — this constraint MUST be evaluated against that extent instead of against `shape[axis]`.
- `scale_buffer_index` MUST be a valid index into the buffer table and MUST NOT
  refer to the tensor data buffer.

## Valid Storage Types

The storage type (`type_tag` in the tensor descriptor) MUST be one of:

- `float8_e4m3` (`0x40`) — MXFP8
- `float8_e5m2` (`0x41`) — MXFP8
- `float4_e2m1` (`0x43`) — MXFP4
- `float6_e2m3` (`0x44`) — MXFP6
- `float6_e3m2` (`0x45`) — MXFP6
- `int8` (`0x10`) — MXINT8
- `int4` (`0x48`) — MXINT4 / MXFP4 integer-valued surrogate

A reader MUST reject an MXFP descriptor whose storage type is not in this list.
