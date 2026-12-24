# NF4 (NormalFloat4) Quantization — Hurray Format Specification

**Scheme tag:** `0x04` | **Tier:** 2

> This section uses RFC 2119 key words: MUST, MUST NOT, REQUIRED, SHALL, SHALL NOT,
> SHOULD, SHOULD NOT, RECOMMENDED, MAY, and OPTIONAL.

## Description

A non-linear 4-bit quantization scheme introduced by the QLoRA paper. Each
storage code in `[0, 15]` decodes to one of 16 fixed real-valued levels chosen
to be information-theoretically optimal for weights drawn from a standard
normal distribution. Each block carries a single `absmax` scale; there is no
per-element zero point.

The block index computation follows the same rule as Per-Block Affine
(see `quantization/per-block-affine.md` § Block Layout).

## Binary Encoding

Total descriptor length: **16 bytes**.

| Offset | Field | Type | Description |
|--------|-------|------|-------------|
| 0 | `scheme_tag` | `uint8` | MUST be `0x04`. |
| 1 | `scheme_version` | `uint8` | MUST be `0x01`. For the version compatibility policy, see `quantization.md` § Version Compatibility. |
| 2 | `flags` | `uint16` | MUST be `0x0000`. No flags are defined for this scheme. |
| 4 | `axis` | `uint32` | Index of the axis along which the tensor is divided into blocks. MUST be strictly less than `rank`. |
| 8 | `block_size` | `uint32` | Number of logical elements per block along `axis`. MUST be a power of two; RECOMMENDED values are `64` (bitsandbytes default) or `128`. |
| 12 | `scale_buffer_index` | `uint32` | Index in the buffer table of the buffer holding the per-block `absmax` scales. |

All multi-byte fields MUST be encoded in little-endian byte order.

## Lookup Table

The 16 NF4 levels are fixed by this specification and MUST NOT be altered by
readers or writers. Indexed by the unsigned 4-bit storage code `q`:

| `q` | `nf4[q]` |
|-----|----------|
| 0 | `-1.0` |
| 1 | `-0.6961928009986877` |
| 2 | `-0.5250730514526367` |
| 3 | `-0.39491748809814453` |
| 4 | `-0.28444138169288635` |
| 5 | `-0.18477343022823334` |
| 6 | `-0.09105003625154495` |
| 7 | `0.0` |
| 8 | `0.07958029955625534` |
| 9 | `0.16093020141124725` |
| 10 | `0.24611230194568634` |
| 11 | `0.33791524171829224` |
| 12 | `0.44070982933044434` |
| 13 | `0.5626170039176941` |
| 14 | `0.7229568362236023` |
| 15 | `1.0` |

The table values are given here as `float32` decimal expansions of the exact
levels from the QLoRA reference implementation. Implementations MUST use these
`float32` values verbatim; deriving the table from first principles at runtime
is NOT RECOMMENDED and MUST match these values bit-for-bit if attempted.

## Referenced Buffer

The `scale` buffer MUST contain exactly `N` consecutive `float32` `absmax` values
in little-endian byte order, starting at byte offset `0` within the referenced
buffer. Its byte size MUST be exactly `N * 4`.

`N` is `num_blocks`, computed identically to the Per-Block Affine scheme, unless a
layout-specific composition rule states a different parameter count — for example
`layouts/block-paged.md` § Paged-Axis Quantization Parameters — in which case that
count is `N` instead.

## Dequantization Formula

Let `b` be the block index for a storage element `q` at logical position
`[i_0, ..., i_{rank-1}]` (computed as in Per-Block Affine). Let `s = scale[b]`.

```text
x_real = s * nf4[q]
```

The multiplication is performed in `float32` arithmetic.

## Quantization Formula

`quantization.md` § Source Normalization applies first: a non-finite source is
refused, and a wider source is narrowed to `float32` **before** the division — not
after it, which would select a different code.

Let `b` be the block index for a normalized source value `x` and `s = scale[b]` that
block's `absmax`. The code stored for `x` is the one whose table entry is nearest
`x / s`:

```text
q = the code c in [0, 16) that minimises |nf4[c] - (x / s)|
```

The quotient and the comparison are evaluated in `float32`. Three rules complete the
mapping:

- **An exact tie stores the even code.** The grid is not uniform, so this rule has to
  be stated rather than inherited from a uniform one; ties to even is what
  `element-types.md` § Rounding applies to every other narrowing this specification
  governs, here applied to the stored code. "The lower of the two" is not the same
  rule — code 1 is the lower of the pair (1, 2) and the odd one. A tie arises only
  where the midpoint between two adjacent entries is itself a `float32`: between codes
  0 and 1 it is not, so every quotient there is strictly nearer one entry and this
  rule never fires. Six of the fifteen adjacent pairs admit one — `(2, 3)`, `(6, 7)`,
  `(7, 8)`, `(9, 10)`, `(11, 12)` and `(13, 14)` — and four of those have the **upper**
  code as the even one, which is why "the lower of the two" is a different rule and not a
  paraphrase of this one.
- **A quotient outside `[-1.0, 1.0]` stores the endpoint it passed** — code `0`
  below `-1.0`, code `15` above `+1.0`. Those are the nearest entries, and reaching
  one from outside the grid is this scheme's **clipping**: it arises only when `s`
  is below the block's true absolute maximum.
- **A zero scale stores the code whose product carries `x`'s sign of zero.** Zero is a
  valid `scale` value for this scheme, unlike for the affine schemes, and it encodes an
  all-zero block: *every* code dequantizes to a zero through it, so `x / s` is not formed
  at all and the only question is which zero. A product's zero sign is the exclusive or of
  its operands', so code `7` — whose entry is `+0.0` — reconstructs the scale's own sign of
  zero, and code `6` — the negative entry of least magnitude — reconstructs the opposite
  one. A writer MUST store `7` where `x` and the scale carry the same sign of zero and `6`
  where they differ, which makes a zero source exact under either zero scale. A non-zero
  `x` is clipped to zero, not refused, and takes the code carrying its own sign by the same
  rule.

  > **Note (non-normative):** Storing code `7` unconditionally would be simpler and would
  > discard a sign these parameters represent exactly: with a `scale` of `+0.0` it turns a
  > `-0.0` into a `+0.0`, which `data-model.md` § Logical Value and Logical Equality counts
  > as a different value. The case is not exotic — a block of mixed signed zeros derives a
  > scale of `+0.0` — and a loss that the representation does not force is the kind
  > `ADR-044 § 1` separates from a loss the target declares. Under a **non-zero** scale no
  > code reconstructs `-0.0` at all, so a `-0.0` source there is lost to the
  > representation, which is a different matter.

How a writer derives `scale[b]` is out of scope, as `quantization.md` § Parameter
Derivation states for the affine schemes. A writer that intends no clipping sets it
to at least the block's exact absolute maximum, so that no quotient leaves
`[-1.0, 1.0]`.

## Validity Constraints

- `axis` MUST satisfy `axis < rank`.
- `block_size` MUST be a power of two and MUST be greater than or equal to `8`.
- When `shape[axis]` is greater than `0`, `block_size` MUST be less than or equal to `shape[axis]`. A reader MUST reject a descriptor whose `block_size` exceeds a non-zero `shape[axis]`. Where a layout-specific composition rule substitutes a different extent for the quantized axis — for example `layouts/block-paged.md` § Paged-Axis Quantization Parameters — this bound MUST be evaluated against that extent instead of against `shape[axis]`.
- When `shape[axis]` equals `0` (an empty quantization axis, per ADR-007), the upper-bound check is waived. The `block_size` field MUST still be a power of two greater than or equal to `8`, but its value has no effect on buffer sizing: `num_blocks` evaluates to `0`, and the `absmax` scale buffer MUST have byte size `0`. Where a layout-specific composition rule substitutes a different extent for the quantized axis, the waiver is triggered by that extent being `0`, not by `shape[axis]` being `0`.
- `shape[axis]` MUST NOT equal `0xFFFFFFFFFFFFFFFF`.
- Every `scale` value MUST be a finite, non-negative `float32`.
- `scale_buffer_index` MUST be a valid index into the buffer table and MUST NOT
  refer to the tensor data buffer.

> **Note (non-normative):** The minimum block size of 8 reflects the
> information-theoretic minimum for NF4: below 8 elements per block, the
> 16-point quantization grid provides no statistical benefit over a
> lower-bit format.

## Valid Storage Types

The storage type (`type_tag` in the tensor descriptor) MUST be `uint4` (`0x49`).

A reader MUST reject an NF4 descriptor whose storage type is not `uint4`.

> **Note (non-normative):** NF4 storage codes are conceptually unsigned (they
> index into a signed-valued lookup table); `uint4` is the correct storage type.
> The packing order follows the standard `uint4` rule from `element-types.md`:
> element `2k` in the low nibble of byte `k`, element `2k+1` in the high nibble.
