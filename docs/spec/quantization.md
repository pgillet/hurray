# Quantization — Hurray Format Specification

> **Status:** Draft

> This section uses RFC 2119 key words: MUST, MUST NOT, REQUIRED, SHALL, SHALL NOT,
> SHOULD, SHOULD NOT, RECOMMENDED, MAY, and OPTIONAL.

## Scope

This section defines the binary encoding of the **quantization descriptor**: the
opaque payload that appears inside the Quantization Section of a tensor descriptor
(see `metadata.md` § Quantization Section). It specifies the set of supported
quantization schemes, the wire format for each scheme's parameters, and the
normative dequantization formula that a reader MUST apply to recover real-valued
elements from the quantized storage buffer.

A Hurray **quantized tensor** has two parts:

1. A **storage type** — an integer or float8 type tag defined in `element-types.md`
   that describes how each element is encoded in the tensor's data buffer.
2. A **quantization descriptor** — the subject of this file, which describes how
   to map those storage values to real-valued elements.

> **Note (non-normative):** The tensor descriptor's `type_tag` field always refers
> to the storage type. Hurray does not allocate separate type tags for quantized
> formats; a tensor is quantized if and only if the `HAS_QUANTIZATION` flag
> (bit 0 of `flags`) is set in the tensor descriptor. This separation keeps the
> type system orthogonal to the quantization scheme space.

---

## Relationship to Other Sections

- **`metadata.md`** defines the Quantization Section framing. The section is
  present if and only if the `HAS_QUANTIZATION` flag (bit 0) is set in the tensor
  descriptor. It consists of a `uint32` `quantization_length` prefix followed by
  `quantization_length` bytes of payload. This file defines the contents of those
  payload bytes.
- **`element-types.md`** defines the storage type tags (`type_tag` values) that
  may appear in a quantized tensor descriptor. Each scheme below lists the set of
  storage types it accepts.
- **`memory-layout.md`** defines the buffer table: an ordered list of buffer
  handles indexed from `0`. Several schemes store their per-block scale and
  zero-point arrays in buffers other than buffer 0; those schemes reference those
  buffers by index.

---

## Descriptor Header

Every quantization descriptor begins with a **fixed 4-byte header**.

| Offset | Field | Type | Description |
|--------|-------|------|-------------|
| 0 | `scheme_tag` | `uint8` | Identifies the quantization scheme. Values are assigned below. |
| 1 | `scheme_version` | `uint8` | Version of the scheme-specific encoding. Current value for all schemes defined here: `0x01`. |
| 2 | `flags` | `uint16` | Scheme-specific flags bitmask. Reserved bits MUST be `0`. |

All multi-byte fields in the quantization descriptor MUST be encoded in
little-endian byte order.

Immediately following the 4-byte header, **scheme-specific fields** are encoded.
The total length of the descriptor (header plus scheme-specific fields, plus any
trailing padding chosen by the writer) MUST equal the `quantization_length`
prefix defined in `metadata.md`.

A reader MUST dispatch on `scheme_tag` after reading the first byte. A reader
that does not recognise `scheme_tag` MUST reject the tensor descriptor, unless
operating in permissive mode. In permissive mode, the reader MAY skip past the
descriptor using the `quantization_length` prefix but MUST NOT dereference the
tensor data buffer.

A reader MUST reject a descriptor whose `scheme_version` exceeds the highest
version defined in this specification for the given `scheme_tag`.

A reader MUST reject a descriptor with any reserved `flags` bit set.

A reader MUST NOT read beyond `quantization_length` bytes when parsing the
descriptor.

---

## Scheme Tag Space

| Range | Allocation |
|-------|------------|
| `0x00` | Reserved (invalid) |
| `0x01` – `0x3F` | Tier 1 schemes (MUST be supported by conforming implementations that advertise quantization support) |
| `0x40` – `0x5F` | Tier 2 schemes (OPTIONAL) |
| `0x60` – `0x7F` | Reserved for future nested/composite schemes — implementations MUST NOT assign tags in this range |
| `0x80` – `0xEF` | Reserved for future specification versions |
| `0xF0` – `0xFE` | Implementation-private extension schemes |
| `0xFF` | Reserved (invalid) |

A reader MUST reject a descriptor whose `scheme_tag` is `0x00` or `0xFF`.

Implementations MUST NOT assign semantics to scheme tags in the range
`0x60`–`0x7F`; these are reserved for future nested/composite quantization
schemes defined by this specification.

Tags in the range `0x80` – `0xEF` MUST NOT be used by any implementation; they
are reserved for future specification versions.

Tags in the range `0xF0` – `0xFE` MAY be used by implementations for private
schemes. Tensors using private scheme tags MUST NOT be exchanged between
independent implementations unless both parties have agreed on the semantics
out of band.

> **Note (non-normative):** The three block-quantization schemes defined in this
> specification have different `block_size` lower bounds, reflecting their
> distinct design constraints:
>
> - **Per-block-affine** (Tier 1, `0x03`): `block_size ≥ 2`. Any positive block
>   size with even packing makes algebraic sense; the lower bound exists only
>   to forbid degenerate single-element blocks.
> - **NF4** (Tier 2, `0x04`): `block_size ≥ 8`. Below 8 elements per block the
>   16-point NF4 information content provides no statistical benefit over a
>   plain low-bit linear quantization, so the format is not meaningful at
>   smaller block sizes.
> - **MXFP** (Tier 2, `0x05`): `block_size ≥ 16`. Tier 2 microscaling formats
>   require hardware Tensor Core support; 16 is the minimum block size for
>   which any production silicon (NVIDIA Blackwell) currently implements MX
>   compute.

### Assigned Scheme Tags

| Scheme | Tag | Tier |
|--------|-----|------|
| [Per-Tensor Affine](quantization/per-tensor-affine.md) | `0x01` | 1 |
| [Per-Channel Affine](quantization/per-channel-affine.md) | `0x02` | 1 |
| [Per-Block Affine](quantization/per-block-affine.md) | `0x03` | 1 |
| [NF4 (NormalFloat4)](quantization/nf4.md) | `0x04` | 2 |
| [MXFP (OCP Microscaling)](quantization/mxfp.md) | `0x05` | 2 |

---

## Partial Block Policy

The block-quantization schemes defined in this specification differ in whether
they permit a partial trailing block — a final block along `axis` containing
fewer than `block_size` valid logical elements. The active scheme's policy
applies; readers implementing multiple schemes MUST apply the partial-block
rule of the active scheme.

Each policy below is stated in terms of the **effective quantized extent** `E`:
the extent of `axis` against which the active scheme's constraints are
evaluated. `E` is `shape[axis]`, unless a layout-specific composition rule
substitutes a different extent — for example `layouts/block-paged.md`
§ Paged-Axis Quantization Parameters. Each bullet delegates to the scheme's own
section, which is where the constraint is normative; this section does not
restate it.

- **Per-block-affine** (`0x03`): a partial trailing block is **permitted**. A
  block groups logical indices and imposes no storage arrangement of its own,
  so when `E` is not a multiple of `block_size`, the partial final block at each
  outer position holds exactly `E mod block_size` valid logical elements and no
  storage is required beyond them. The scale (and zero-point) arrays MUST contain
  one entry per block, including the partial final block. See
  `quantization/per-block-affine.md` § Partial Trailing Blocks for the
  normative rule.
- **NF4** (`0x04`): a partial trailing block is **permitted** under the same
  rules as per-block-affine, since NF4 derives its block index computation
  from per-block-affine. See `quantization/per-block-affine.md` § Partial
  Trailing Blocks.
- **MXFP** (`0x05`): a partial trailing block is **NOT permitted**; every block
  along `axis` is full, which requires `E` to be a positive multiple of
  `block_size`. This restriction is normative under the OCP MX v1.0
  specification: microscaling hardware assumes exact block alignment along the
  quantized axis.
  `quantization/mxfp.md` § Validity Constraints states the constraint and the
  rejection it requires, evaluated against `E`; for the paged case see also
  `layouts/block-paged.md` § Paged-Axis Quantization Parameters rule 7.

A reader that supports multiple schemes MUST dispatch on `scheme_tag` and
apply the corresponding partial-block rule. A reader MUST NOT cross-apply the
permissive per-block-affine partial-block rule to MXFP, nor reject a partial
final block of a per-block-affine or NF4 tensor on the basis of the MXFP
exact-multiple constraint.

---

## Affine Dequantization Arithmetic

This section governs every affine scheme (`0x01`, `0x02`, `0x03`). Let `q` be the
value of the storage element, `z` the applicable zero point (`0` when the
`SYMMETRIC` flag is set), and `s` the applicable scale.

A reader MUST perform the following steps, in this order:

1. Interpret `q` according to the declared storage type, preserving its signed or
   unsigned value.
2. Compute the exact integer difference `d = q - z`. The computation MUST NOT
   overflow, wrap, saturate, or truncate. Signed 64-bit arithmetic is sufficient
   for every storage type and zero point this version of the specification permits.
3. Convert `d` to `float32`, rounding to nearest with ties to even.
4. Interpret `s` as `float32`. A scale stored as `float16` or `bfloat16` MUST be
   widened to `float32` losslessly.
5. Multiply the `float32` difference by the `float32` scale, producing a `float32`
   result under `element-types.md` § Conversion Arithmetic.

A reader MUST NOT substitute floating-point subtraction of separately converted
operands, and MUST NOT evaluate the expression at a higher precision and round only
once at the end. A wider floating-point destination widens the `float32` result of
step 5 rather than recomputing the expression.

> **Note (non-normative):** Steps 3 and 5 round separately, and the difference is
> observable. With `int32` storage, `q = 16777217`, `z = 0` and `s = 1.5`, step 3
> rounds `d` to 16777216 and step 5 yields 25165824 (`0x4BC00000`); evaluating
> `1.5 * 16777217` exactly and rounding once yields 25165826. Only the former
> conforms.
>
> Step 2 needs more than 32 bits because `zero_point` is carried as `int32`
> independently of the storage type's width: `int32` storage reaches
> `|d| = 2^32 - 1`, and `uint32` storage reaches `d = 2^32 - 1` above and
> `d = -(2^31 - 1)` below. Narrower storage types cannot overflow `int32`, so for
> them the exact difference and a 32-bit one agree.

---

## Quantization Arithmetic

§ Affine Dequantization Arithmetic pins how a stored quantum becomes a real value.
This section pins the inverse: which quantum a writer stores for a real value,
**given** a scale and a zero point. § Source Normalization governs every scheme in
this specification; § Affine Schemes below governs the three affine ones, and
`quantization/nf4.md` § Quantization Formula and `quantization/mxfp.md`
§ Quantization Formula state the mapping of the other two.

### Source Normalization

Before any scheme's own mapping is applied to a source value `x`, a writer MUST:

1. **Refuse a non-finite source.** A writer MUST NOT substitute a finite value for a
   NaN or an infinity by clamping it, and no scheme's forward mapping defines any other
   image for one; `element-types.md` § Non-Finite Values states the general prohibition.
   This governs the forward conversion only. Which values a scheme's permitted storage
   types can encode, and what a dequantization of them may produce, are separate
   questions this rule does not answer.
2. **Narrow `x` to `float32`** where it is wider, rounding under `element-types.md`
   § Rounding — and refuse a source whose narrowed form is not finite. A `float64` whose
   rounded magnitude reaches `2^128` produces one; a finite value between `float32`'s
   largest finite magnitude and that threshold rounds to the largest finite magnitude
   instead and is not refused (§ Overflow decides overflow after rounding). A quantized
   tensor's logical value is a `float32`, so a source with no finite `float32` form has
   no quantum either.

The narrowing happens **before** the division by a scale, never after it. Dividing a
wider source and rounding the quotient afterwards is a different computation, and the
two land on different quanta often enough to matter.

> **Note (non-normative):** `float32` is where this happens because a quantized
> tensor's logical value *is* a `float32` — that is what § Affine Dequantization
> Arithmetic and each scheme's § Dequantization Formula produce — so a `float64`
> source reaches its quanta through `float32` whatever a writer does. Rounding once
> at the end instead would make the two directions disagree about the value a quantum
> denotes, which is the mirror of the fold that section's own note forbids.
>
> The orders are observably different. With an NF4 scale of `3.0` and the `float64`
> source `-0x1.45ab44c000001p+1`, narrowing first gives the `float32` quotient
> `-0x1.b239b0p-1` and selects code 1, while dividing in `float64` and narrowing the
> quotient gives `-0x1.b239b2p-1` and selects code 0 — a whole NF4 level apart, the
> two quotients straddling a grid midpoint that `float32` cannot represent.

### Affine Schemes

This part governs every affine scheme (`0x01`, `0x02`, `0x03`). Let `x` be the
normalized source value, `s` the applicable scale, `z` the applicable zero point
(`0` when the `SYMMETRIC` flag is set), and `q_min` and `q_max` the lowest and
highest values the declared storage type represents. The quantum stored for `x` is:

```text
q = clamp(rne(x / s) + z, q_min, q_max)
```

A writer MUST evaluate it in the following steps, in this order:

1. Take `s` to be the scale **as the descriptor publishes it**. Where
   `scale_type_tag` permits a type narrower than `float32` — per-block affine admits
   `float16` and `bfloat16` — the divisor MUST be that stored value widened back to
   `float32`, and not a wider value from which it was rounded.
2. Divide the normalized `x` by `s` in `float32` arithmetic.
3. Round the quotient to an integer, to nearest with ties to even
   (`element-types.md` § Rounding).
4. Add `z` to that integer exactly. The addition MUST NOT be folded into step 3:
   `rne(x / s) + z` and `rne(x / s + z)` differ at a tie, and this specification
   requires the first. The sum MUST NOT wrap or truncate before step 5 clamps it,
   and the clamp MUST NOT be applied to the quotient first: the quotient may exceed
   the storage range by any amount, so `clamp(rne(x / s) + z)` and
   `clamp(rne(x / s)) + z` differ whenever it does and `z` is not zero.
5. Clamp the sum to `[q_min, q_max]`. A sum outside that range MUST be clamped, and
   MUST NOT be wrapped or treated as a refusal. `element-types.md` § Overflow refuses
   an out-of-range **integer cast** instead, and the difference is what the storage
   element holds: there it holds the value itself, which a target outside whose range
   it lies cannot represent at all; here it holds a *quantum*, and which quanta are
   reachable follows from the parameters rather than from the value. A scale too small
   for the data therefore **clips** — a writer that wants no clipping chooses
   parameters that cannot clip (§ Parameter Derivation).

The **quotient** is a separate case from the source. Dividing a finite `float32` by a
very small scale can itself overflow to an infinity; that quotient is clamped by step
5 to the bound of its sign, like any other value past the storage range, and is **not**
refused. What § Source Normalization refuses is a source with no finite `float32` form
of its own.

A writer MUST NOT publish a scale or zero point other than the pair it quantized
against. Quantizing against one value and recording another leaves every conforming
reader computing from a different number than the writer used: the descriptor
satisfies every validity constraint, the data it describes is wrong, and no reader
can detect it. A writer whose chosen scale is not representable in `scale_type_tag`
MUST therefore either quantize against the stored form of that scale (step 1) or
choose a different scale — never quantize against the unrounded value.

### Parameter Derivation

How a writer arrives at `s` and `z` is **out of scope**. This specification defines
the decode direction, so any descriptor satisfying its scheme's validity constraints
is conforming, and two writers MAY legitimately choose different parameters for the
same tensor: a calibration method is a quality-of-implementation matter, not a
format question. The rules above fix only the step after that choice — given the
*same* parameters, two conforming writers MUST produce the same quantum for the same
value.

> **Note (non-normative):** The asymmetry is deliberate and is what makes a
> quantized Hurray tensor readable: a reader needs the decode direction to be exact
> and has no interest in how the parameters were calibrated. It does mean a
> round-trip test cannot certify a writer's calibration, only its encoding.

---

## Zero-Point Convention

The affine schemes (`0x01`, `0x02`, `0x03`) dequantize by subtracting
`zero_point` from the storage value, in the arithmetic specified in § Affine
Dequantization Arithmetic. The stored zero point is the value subtracted: Hurray
defines no implicit bias, and the descriptor carries no field selecting an
alternative convention.

A writer converting a tensor from an external quantization toolchain MUST
normalize that toolchain's zero-point values to this convention before placing
them in a Hurray buffer.

> **Note (non-normative):** Some external toolchains store a biased zero point
> and remove the bias in the loader rather than recording it in the file. GPTQ
> is the widely deployed case: its packed zero-point plane has conventionally
> held `zero_point - 1`. A descriptor built from un-normalized values is
> structurally valid — it satisfies every validity constraint of its scheme, and
> a reader has no way to detect the discrepancy — but dequantizes every affected
> element off by one scale step. Hurray records the zero point, not the
> convention that produced it, so this normalization is the writer's
> responsibility and cannot be recovered downstream.

---

## Buffer Table Placement Rules

Every scheme that references a buffer (per-channel, per-block, NF4, MXFP) adds
entries to the tensor descriptor's buffer table beyond the buffers used by the
layout itself. The following rules apply across all quantization schemes:

1. The tensor data buffer always occupies a buffer table index determined by
   the layout (typically `0` for dense layouts). Quantization-parameter buffers
   MUST occupy buffer table entries distinct from every entry the layout itself
   uses.
2. A quantization-parameter buffer MUST NOT be shared with the tensor data
   buffer. A reader MUST reject a descriptor that violates this rule.
3. When a scheme references both a scale array and an explicit zero-point array,
   the two arrays MAY occupy distinct buffer table entries or one shared entry.
   Since each parameter descriptor field specifies its own `*_buffer_index`, a
   shared entry is expressed by writing the same index into both fields.

   Let `N` be the parameter count the active scheme specifies, together with any
   layout-specific composition rule that applies to it (for example,
   `layouts/block-paged.md` § Paged-Axis Quantization Parameters). Let `W` be the byte size
   of one stored scale value. This rule governs the placement of the arrays; it
   does not define `N`.

   - **Distinct entries.** Each array MUST begin at byte offset `0` within its own
     entry. The scale entry's `byte_size` MUST be exactly `N * W`, and an explicit
     zero-point entry's `byte_size` MUST be exactly `N * 4`.
   - **A shared entry** MUST hold the two arrays end to end with no padding
     between them: the scale array occupies bytes `[0, N * W)` and the zero-point
     array bytes `[N * W, N * W + N * 4)`, each holding exactly `N` values in
     little-endian byte order. For `N > 0`, the entry's `byte_size` MUST be at
     least `N * W + N * 4`; any bytes beyond that extent belong to neither array
     and MUST NOT affect dequantization. For `N = 0`, the entry's `byte_size`
     MUST be `0`.
   - A reader MUST decode a parameter array correctly even when the array's
     starting address is not naturally aligned for its element type. A buffer
     handle's `alignment` field constrains the buffer's base address, not the
     position of an array within it.
   - A reader MUST compute `N * W`, `N * 4`, and their sum without integer
     overflow, and MUST reject a descriptor whose entry cannot contain the arrays
     it names.
   - A symmetric scheme has no explicit zero-point array; its unused
     `zero_point_buffer_index` is not a parameter-buffer reference and this rule
     does not apply to it.

   Writers SHOULD prefer distinct buffers for clarity; sharing is permitted only
   as an optimization.
4. A quantization-parameter buffer's `device_tag` (see `metadata.md` buffer
   handle format) MUST match the tensor data buffer's `device_tag`. A reader
   MUST reject a descriptor that violates this rule.

> **Note (non-normative):** The device-colocation rule ensures that quantized
> tensor kernels can dereference both the data and the quantization parameters
> without triggering cross-device transfers. A writer that needs to materialize
> quantization parameters on a different device must emit a separate tensor.

---

## Extension Schemes (`0xF0` – `0xFE`)

Implementations MAY define private quantization schemes using scheme tags in
`0xF0` – `0xFE`. The binary encoding of an extension scheme descriptor is
unconstrained beyond the fixed 4-byte header; the writer and reader MUST agree
on the payload format out of band.

> **Note (non-normative):** Extension schemes are the mechanism for
> implementation-specific or experimental quantization formats (e.g., GPTQ,
> AWQ group quantization with per-group permutations, or hardware-vendor-
> specific packings). Schemes that prove broadly useful are candidates for
> assignment in the Tier 1 or Tier 2 range through a specification revision.
>
> What sends these formats here is the *per-group permutation* — GPTQ
> activation-order grouping reorders the quantized axis, which per-block affine
> cannot express. The permutation-free subset is a different case: a
> group-quantized tensor whose groups are contiguous along one axis is
> representable under per-block affine (`0x03`) by choosing the appropriate
> storage type, block size, and flags, and does not need an extension scheme.
> See § Zero-Point Convention for the normalization such a conversion requires.

---

## Version Compatibility

Adding a new scheme tag MUST be accompanied by a minor version increment of the
overall format (`version_minor` in the fixed header; see `metadata.md`). A
reader at an earlier minor version will encounter an unrecognised `scheme_tag`
and reject the descriptor per the rules above, which is the intended behaviour.

Adding a new field to an existing scheme (or repurposing a reserved byte) MUST
be accompanied by a `scheme_version` increment for that scheme. A reader MUST
compare `scheme_version` against the highest version it supports for the given
`scheme_tag` and reject the descriptor if the version is newer than supported.

Removing a scheme or changing the dequantization formula for an existing
`(scheme_tag, scheme_version)` pair is a backward-incompatible change and MUST
be accompanied by a major version increment.

---

## Open Questions

**Double / nested quantization (deferred).** This version does not define a normative
encoding for double quantization (quantizing the scale buffer itself, as in bitsandbytes
QLoRA "nested" quantization). The scheme-tag range `0x60`–`0x7F` is reserved for a future
nested/composite scheme (see § Scheme Tag Space). A conforming implementation MAY express
double quantization today by representing the scale tensor as a separate quantized tensor
using existing scheme tags, with the relationship conveyed by application-layer convention.

> **Note (non-normative):** A recursive or two-level scale descriptor is deferred until the
> base quantization encoding has been validated through implementation; double quantization
> is primarily a weight-storage optimization rather than a runtime interchange primitive.
> The intended future occupant of `0x60`–`0x7F` is a nested-scale scheme compatible with
> bitsandbytes-style double quantization (NF4 data with quantized `float8` scales and a
> `float32` super-scale), to be specified in a future revision once implementation
> experience is available.

> **[OQ-2]:** ~~Should MXFP `block_size` be fixed at 32 or parameterised?~~ **Resolved:** `block_size` is parameterised. The field already exists in the binary encoding; the constraint is: MUST be a power of two in `[16, 2048]`. The lower bound of 16 excludes values with no hardware Tensor Core support. The OCP MX v1.0 canonical value of `32` is documented as the default. Rationale: avoids scheme tag proliferation for what is effectively one scheme with a size variation; future OCP revisions and hardware variants can use different block sizes under the same scheme tag.

> **[OQ-3]:** ~~Should per-channel affine support lower-precision scale types?~~ **Resolved:** Per-channel scales remain locked to `float32` (`scale_type_tag = 0x03`). Rationale: storage saving is negligible (~8–16 KB per layer) while accuracy cost is real for precision-critical per-channel weight quantization. A `scale_type_tag` field (+ 3 reserved bytes) has been added to the per-channel affine binary encoding at offset 16 to allow future relaxation without a wire-format break.

> **[OQ-4]:** ~~Should the descriptor include an explicit `num_blocks` field?~~ **Resolved:** `num_blocks` remains derived; `quantization/per-block-affine.md` § Block Layout states the formula, which accounts for both a partial trailing block and the non-quantized dimensions. Rationale: the value is fully determined by fields already present in the descriptor; an explicit field would be redundant and introduce a new mismatch failure mode. The formula is referenced rather than restated here for the reason recorded in [OQ-5]: a second copy is a copy that can diverge.

> **[OQ-5]:** ~~Should the NF4 lookup table be duplicated into a normative reference appendix?~~ **Resolved:** The table remains inline in `quantization/nf4.md`. Rationale: duplication would risk the two copies diverging; a single source of truth is safer. Spec audits (spec-checker) are the guard against accidental mutation.
