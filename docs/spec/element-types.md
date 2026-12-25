# Element Types

> **Status:** Draft

## Scope

This section defines the complete numeric element type system for the Hurray tensor format, including type identifiers, bit widths, encoding rules, and sub-byte packing conventions.

> **Note (non-normative):** Hurray is a strictly numeric tensor format. String types, structured types, and arbitrary user-defined element types are out of scope. The type system is designed to cover the full range of numeric precisions encountered in modern AI/ML inference, from float64 down to 2-bit quantized integers.

## Normative Requirements

> This section uses RFC 2119 key words: MUST, MUST NOT, REQUIRED, SHALL, SHALL NOT,
> SHOULD, SHOULD NOT, RECOMMENDED, MAY, and OPTIONAL.

## Byte Order

All multi-byte fields in the Hurray format — including element data, descriptor fields, and metadata — MUST be encoded in little-endian byte order (least significant byte at the lowest address). The format does not define a big-endian encoding and contains no endianness indicator field.

Implementations running on big-endian host architectures MUST convert to little-endian on write and from little-endian on read. The wire format is always little-endian regardless of host byte order.

> **Note (non-normative):** This matches the choice made by Apache Arrow, DLPack, and SafeTensors. All hardware platforms targeted by AI/ML inference workloads (x86, ARM, RISC-V, NVIDIA/AMD GPUs, Apple Silicon) are little-endian. A fixed byte order eliminates the need for byte-swap detection and preserves zero-copy semantics between any two conforming implementations.

## Type Identifier Encoding

Every element type is identified by a **type tag**, encoded as a `uint8` value in the binary tensor descriptor. The type tag space is partitioned as follows:

| Range | Allocation |
|-------|------------|
| `0x00` | Reserved (invalid) |
| `0x01` -- `0x3F` | Tier 1 core types |
| `0x40` -- `0x7F` | Tier 2 extended types |
| `0x80` -- `0xEF` | Reserved for future specification versions |
| `0xF0` -- `0xFE` | Reserved for implementation-private extensions |
| `0xFF` | Reserved (invalid) |

A conforming reader MUST reject a tensor descriptor containing a type tag of `0x00` or `0xFF`.

A conforming reader MUST reject a tensor descriptor containing a type tag it does not recognize, unless the reader is operating in an explicitly configured permissive mode. In permissive mode, the reader MAY accept the descriptor but MUST NOT attempt to interpret the tensor data buffer.

Implementations MUST NOT assign semantics to type tags in the range `0x80` -- `0xEF`; these are reserved for future versions of this specification.

Implementations MAY use type tags in the range `0xF0` -- `0xFE` for private extensions. Tensors using private extension type tags MUST NOT be exchanged between independent implementations unless both parties have agreed on the semantics out of band.

## Tier 1 -- Core Types

All conforming implementations MUST support every Tier 1 type. A conforming implementation MUST be able to read a tensor descriptor for any Tier 1 type and correctly interpret its metadata (shape, strides, buffer layout). Whether the implementation can perform computation on every Tier 1 type is outside the scope of this specification.

### Floating-Point Types

| Type | Tag | Bit Width | Description |
|------|-----|-----------|-------------|
| `float16` | `0x01` | 16 | IEEE 754 binary16 |
| `bfloat16` | `0x02` | 16 | Brain floating point |
| `float32` | `0x03` | 32 | IEEE 754 binary32 |
| `float64` | `0x04` | 64 | IEEE 754 binary64 |

#### float16 (`0x01`)

`float16` is the IEEE 754 binary16 format: 1 sign bit, 5 exponent bits, 10 significand (mantissa) bits. Total width is 16 bits (2 bytes). The two bytes MUST be stored in little-endian order (least significant byte first).

All IEEE 754 binary16 bit patterns are valid, including positive and negative zero, infinities, and NaN values. Implementations MUST preserve the bit pattern exactly during zero-copy interchange; they MUST NOT canonicalize NaN payloads or flush subnormals to zero.

#### bfloat16 (`0x02`)

`bfloat16` uses 1 sign bit, 8 exponent bits, and 7 significand (mantissa) bits. Total width is 16 bits (2 bytes). The two bytes MUST be stored in little-endian order.

> **Note (non-normative):** `bfloat16` has the same exponent range as `float32` but with reduced mantissa precision. It is widely used in machine learning training and inference.

All 16-bit patterns are valid `bfloat16` values, including infinities and NaN values. Implementations MUST preserve the bit pattern exactly during zero-copy interchange.

#### float32 (`0x03`)

`float32` is the IEEE 754 binary32 format: 1 sign bit, 8 exponent bits, 23 significand bits. Total width is 32 bits (4 bytes). The four bytes MUST be stored in little-endian order.

All IEEE 754 binary32 bit patterns are valid. Implementations MUST preserve the bit pattern exactly during zero-copy interchange.

#### float64 (`0x04`)

`float64` is the IEEE 754 binary64 format: 1 sign bit, 11 exponent bits, 52 significand bits. Total width is 64 bits (8 bytes). The eight bytes MUST be stored in little-endian order.

All IEEE 754 binary64 bit patterns are valid. Implementations MUST preserve the bit pattern exactly during zero-copy interchange.

### Integer Types

| Type | Tag | Bit Width | Signed | Range |
|------|-----|-----------|--------|-------|
| `int8` | `0x10` | 8 | yes | -128 to 127 |
| `uint8` | `0x11` | 8 | no | 0 to 255 |
| `int16` | `0x12` | 16 | yes | -32768 to 32767 |
| `uint16` | `0x13` | 16 | no | 0 to 65535 |
| `int32` | `0x14` | 32 | yes | -2147483648 to 2147483647 |
| `uint32` | `0x15` | 32 | no | 0 to 4294967295 |
| `int64` | `0x16` | 64 | yes | -2^63 to 2^63 - 1 |
| `uint64` | `0x17` | 64 | no | 0 to 2^64 - 1 |

All signed integer types use two's complement representation.

All multi-byte integer types MUST be stored in little-endian byte order.

`int8` and `uint8` occupy exactly one byte; byte order is not applicable.

All bit patterns within the specified width are valid for both signed and unsigned integer types. There are no trap representations.

### Boolean Type

| Type | Tag | Bit Width | Description |
|------|-----|-----------|-------------|
| `bool` | `0x20` | 1 | Boolean, packed 8 per byte |

A `bool` element represents a logical true or false value. Each boolean occupies a single bit. Booleans are packed 8 per byte using **LSB-first** (least significant bit first) order.

Packing rule: logical element at index `i` within a group of 8 is stored in bit `(i % 8)` of byte `floor(i / 8)`. Bit 0 is the least significant bit of the byte.

- A bit value of `0x1` represents **true**.
- A bit value of `0x0` represents **false**.

When the total number of boolean elements in a contiguous tensor is not a multiple of 8, the remaining high-order bits in the final byte MUST be set to `0x0`. For any other layout the same tail is located by address rather than by count; see `memory-layout.md` § Sub-Byte Types § Padding bits.

**Example:** A 1-D boolean tensor with shape `[5]` and values `[true, false, true, true, false]` is stored as a single byte: `0x0D` (binary `00001101`). Bits 5, 6, and 7 are padding and MUST be zero.

> **Note (non-normative):** This packing convention is identical to the one used by Apache Arrow for boolean arrays.

## Tier 2 -- Extended Types

Tier 2 types are OPTIONAL. Conforming implementations MAY support any subset of Tier 2 types, including none. Implementations that do not support a given Tier 2 type MUST still reject (or, in permissive mode, skip) descriptors using that type tag according to the rules in the Type Identifier Encoding section.

### Float8 Variants

| Type | Tag | Bit Width | Format | Description |
|------|-----|-----------|--------|-------------|
| `float8_e4m3` | `0x40` | 8 | 1-4-3 | IEEE-style: 1 sign, 4 exponent, 3 mantissa |
| `float8_e5m2` | `0x41` | 8 | 1-5-2 | IEEE-style: 1 sign, 5 exponent, 2 mantissa |
| `float8_e8m0` | `0x42` | 8 | 0-8-0 | Exponent-only: 8 exponent bits, no sign, no mantissa |

`float8_e4m3` and `float8_e5m2` follow the OCP (Open Compute Project) 8-bit Floating Point Specification (OFP8). Each occupies exactly 1 byte; byte order is not applicable.

**float8_e4m3 (`0x40`)**: 1 sign bit, 4 exponent bits, 3 mantissa bits. Exponent bias is 7. NaN is represented by the bit patterns `0x7F` and `0xFF` (all exponent and mantissa bits set). There are no infinity representations.

**float8_e5m2 (`0x41`)**: 1 sign bit, 5 exponent bits, 2 mantissa bits. Exponent bias is 15. This format supports infinities (`0x7C` and `0xFC`) and NaN values (exponent all ones, mantissa non-zero).

**float8_e8m0 (`0x42`)**: 8 exponent bits, no sign bit, no mantissa bits. This is a power-of-two scale factor format. The value is `2^(bits - 127)` where `bits` is the unsigned 8-bit integer in the range `[0x01, 0xFE]`. The bit patterns `0x00` and `0xFF` are reserved (NaN per OCP MX v1.0 § 5.6) and MUST NOT be used as data values. A reader encountering `0x00` or `0xFF` in a `float8_e8m0` buffer MUST treat the containing descriptor as invalid.

> **Note (non-normative):** `float8_e8m0` is primarily used as a scale factor type in microscaling (MX) quantization formats, not as a general-purpose element type.

Implementations MUST preserve all float8 bit patterns exactly during zero-copy interchange.

### Sub-Byte Floating-Point Types

| Type | Tag | Bit Width | Format | Description |
|------|-----|-----------|--------|-------------|
| `float4_e2m1` | `0x43` | 4 | 1-2-1 | OCP MX: 1 sign, 2 exponent, 1 mantissa |
| `float6_e2m3` | `0x44` | 6 | 1-2-3 | OCP MX: 1 sign, 2 exponent, 3 mantissa |
| `float6_e3m2` | `0x45` | 6 | 1-3-2 | OCP MX: 1 sign, 3 exponent, 2 mantissa |

**float4_e2m1 (`0x43`)**: 1 sign bit, 2 exponent bits, 1 mantissa bit. Exponent bias is 1. This is the MXFP4 format defined in the OCP Microscaling (MX) Specification. Each element occupies 4 bits.

`float4_e2m1` uses the same LSB-first 4-bit packing as `int4` (see § Sub-Byte Integer Types § 4-bit packing). When the total element count is odd, the high nibble of the final byte MUST be set to `0x0`.

The complete value map, per OCP MX v1.0 § 5.2, is:

| Bit pattern | Value |
|-------------|-------|
| `0x0` (`0b0000`) | +0.0 |
| `0x8` (`0b1000`) | -0.0 |
| `0x1`–`0x3` | positive subnormals: `(mantissa / 2) * 2^(1-bias)` = `0.5`, `1.0` |
| `0x9`–`0xB` | negative subnormals |
| `0x4`–`0x7` | positive normals: `(1 + mantissa / 2) * 2^(exponent - bias)` |
| `0xC`–`0xF` | negative normals |

Maximum representable value: `1.5 * 2^2 = 6.0`. There are no infinity or NaN representations; **finite** values outside `[-6.0, 6.0]` MUST be clamped to the nearer endpoint. A NaN or an infinity has no image in this type at all: a conversion carrying one MUST be refused rather than clamped (see § Conversion Arithmetic § Non-Finite Values).

Implementations MUST preserve all `float4_e2m1` bit patterns exactly during zero-copy interchange.

> **Note (non-normative):** `float4_e2m1` has native Tensor Core support on NVIDIA Blackwell (B100/B200) and is used in production quantized LLM inference. It is typically paired with `float8_e8m0` block scales under the MX quantization scheme (see `quantization.md`).

**float6_e2m3 (`0x44`) and float6_e3m2 (`0x45`)**: Both are OCP MX Specification 6-bit floating-point formats. Each element occupies 6 bits.

`float6_e2m3`: 1 sign bit, 2 exponent bits, 3 mantissa bits. Exponent bias is 1. Maximum representable value: `(1 + 7/8) * 2^(3-1) = 7.5`. Zero is represented by all-zero exponent and mantissa (sign-preserving). No infinity or NaN representations; **finite** out-of-range values MUST be clamped, and a conversion carrying a NaN or an infinity MUST be refused (see § Conversion Arithmetic § Non-Finite Values). Subnormals: exponent all-zero, mantissa non-zero → value = `(mantissa/8) * 2^(1-bias)`. Normative bit-pattern → value mapping per OCP MX v1.0 § 5.3.

`float6_e3m2`: 1 sign bit, 3 exponent bits, 2 mantissa bits. Exponent bias is 3. Maximum representable value: `(1 + 3/4) * 2^(7-3) = 28.0`. Zero is represented by all-zero exponent and mantissa (sign-preserving). No infinity or NaN representations; **finite** out-of-range values MUST be clamped, and a conversion carrying a NaN or an infinity MUST be refused (see § Conversion Arithmetic § Non-Finite Values). Subnormals: exponent all-zero, mantissa non-zero → value = `(mantissa/4) * 2^(1-bias)`. Normative bit-pattern → value mapping per OCP MX v1.0 § 5.4.

#### 6-bit packing

Four 6-bit elements are packed into 3 bytes using **LSB-first** order across byte boundaries. Given four elements at logical indices `4k`, `4k+1`, `4k+2`, `4k+3` stored in bytes `B0`, `B1`, `B2`:

| Element | Bits occupied |
|---------|--------------|
| `4k+0` | bits [5:0] of `B0` |
| `4k+1` | bits [7:6] of `B0`, bits [3:0] of `B1` |
| `4k+2` | bits [7:4] of `B1`, bits [1:0] of `B2` |
| `4k+3` | bits [7:2] of `B2` |

When the total number of elements in a contiguous tensor is not a multiple of 4, the unused high-order bits in the final group of 3 bytes MUST be set to `0x0`. For any other layout, see `memory-layout.md` § Sub-Byte Types § Padding bits.

Buffer size in bytes for `N` contiguous elements: `ceil(N / 4) * 3` — a whole number of 3-byte groups. See § Buffer Size Calculation, which also states why `ceil(N * 6 / 8)` is not an equivalent expression.

**Worked example.** Four 6-bit elements with bit patterns `0b000001`, `0b000010`, `0b000100`, `0b001000` (logical indices `0`, `1`, `2`, `3`) pack into bytes `B0`, `B1`, `B2` as follows.

| Source | Bits taken | Destination | Resulting byte bits |
|--------|-----------|-------------|---------------------|
| element 0 = `0b000001` | all 6 bits | `B0[5:0]` | `B0[5:0] = 000001` |
| element 1 = `0b000010` | bits [1:0] = `0b10` | `B0[7:6]` | `B0[7:6] = 10` |
| element 1 = `0b000010` | bits [5:2] = `0b0000` | `B1[3:0]` | `B1[3:0] = 0000` |
| element 2 = `0b000100` | bits [3:0] = `0b0100` | `B1[7:4]` | `B1[7:4] = 0100` |
| element 2 = `0b000100` | bits [5:4] = `0b00` | `B2[1:0]` | `B2[1:0] = 00` |
| element 3 = `0b001000` | all 6 bits | `B2[7:2]` | `B2[7:2] = 001000` |

Assembling each byte (MSB on the left):

```text
B0 = 10_000001 = 0x81
B1 = 0100_0000 = 0x40
B2 = 001000_00 = 0x20
```

The 3-byte packed group on the wire is therefore `0x81 0x40 0x20`.

Implementations MUST preserve all `float6_e2m3` and `float6_e3m2` bit patterns exactly during zero-copy interchange.

> **Note (non-normative):** `float6_e2m3` and `float6_e3m2` are defined in the OCP MX specification and intended for use with MX block quantization (see `quantization.md`). Hardware adoption is currently limited compared to MXFP4.

### Extended Floating-Point Types

| Type | Tag | Bit Width | Description |
|------|-----|-----------|-------------|
| `float128` | `0x46` | 128 | IEEE 754 binary128 (quad precision) |

**float128 (`0x46`)**: 1 sign bit, 15 exponent bits, 112 significand bits. Exponent bias is 16383. Total width is 128 bits (16 bytes). The sixteen bytes MUST be stored in little-endian order.

All IEEE 754 binary128 bit patterns are valid, including positive and negative zero, infinities, and NaN values. Implementations MUST preserve the bit pattern exactly during zero-copy interchange.

> **Note (non-normative):** `float128` is rarely used in ML inference. It is included for high-precision scientific computing workloads (e.g., physics simulations, climate modelling) that may share tensor data with inference pipelines via the array database use case (Core Property 10).

### Sub-Byte Integer Types

| Type | Tag | Bit Width | Signed | Range |
|------|-----|-----------|--------|-------|
| `int4` | `0x48` | 4 | yes | -8 to 7 |
| `uint4` | `0x49` | 4 | no | 0 to 15 |
| `int2` | `0x4A` | 2 | yes | -2 to 1 |
| `uint2` | `0x4B` | 2 | no | 0 to 3 |

Sub-byte integer types are packed into bytes using **LSB-first** order, analogous to the boolean packing rule.

#### 4-bit packing

Two 4-bit elements are packed per byte. The element at even logical index `2k` occupies bits [3:0] (the low nibble) of byte `k`. The element at odd logical index `2k+1` occupies bits [7:4] (the high nibble) of byte `k`.

**`int4`** values use two's complement representation within 4 bits. The valid bit patterns are `0x0` through `0xF`, representing values -8 (`0x8`) through 7 (`0x7`).

**`uint4`** values are unsigned. The valid bit patterns are `0x0` through `0xF`, representing values 0 through 15.

When the total number of 4-bit elements in a contiguous tensor is odd, the high nibble of the final byte MUST be set to `0x0`. For any other layout, see `memory-layout.md` § Sub-Byte Types § Padding bits.

**Example:** A 1-D `uint4` tensor with shape `[3]` and values `[5, 12, 3]` is stored as two bytes. Byte 0: element 0 in low nibble, element 1 in high nibble = `0xC5`. Byte 1: element 2 in low nibble, padding in high nibble = `0x03`.

#### 2-bit packing

Four 2-bit elements are packed per byte. The element at logical index `4k + j` (where `0 <= j < 4`) occupies bits `[2j+1 : 2j]` of byte `k`.

| Position in byte | Logical index offset | Bits |
|-----------------|---------------------|------|
| 0 | `4k + 0` | [1:0] |
| 1 | `4k + 1` | [3:2] |
| 2 | `4k + 2` | [5:4] |
| 3 | `4k + 3` | [7:6] |

**`int2`** values use two's complement representation within 2 bits. The valid bit patterns are `0b00` (0), `0b01` (1), `0b10` (-2), `0b11` (-1).

**`uint2`** values are unsigned. The valid bit patterns are `0b00` (0), `0b01` (1), `0b10` (2), `0b11` (3).

When the total number of 2-bit elements in a contiguous tensor is not a multiple of 4, the unused high-order bits in the final byte MUST be set to `0x0`. For any other layout, see `memory-layout.md` § Sub-Byte Types § Padding bits.

**Example:** A 1-D `uint2` tensor with shape `[3]` and values `[3, 1, 2]` is stored as one byte. Element 0 in bits [1:0] = `0b11`, element 1 in bits [3:2] = `0b01`, element 2 in bits [5:4] = `0b10`, padding in bits [7:6] = `0b00`. Result: `0x27` (binary `00100111`).

### Complex Types

| Type | Tag | Bit Width | Description |
|------|-----|-----------|-------------|
| `complex64` | `0x50` | 64 | Two `float32` values (real, imaginary) |
| `complex128` | `0x51` | 128 | Two `float64` values (real, imaginary) |

A `complex64` element consists of two consecutive `float32` values: the real part followed by the imaginary part. Total width is 64 bits (8 bytes). Each constituent `float32` MUST be stored in little-endian order.

A `complex128` element consists of two consecutive `float64` values: the real part followed by the imaginary part. Total width is 128 bits (16 bytes). Each constituent `float64` MUST be stored in little-endian order.

> **Note (non-normative):** Complex types are included for signal processing and scientific computing workloads that may share tensor data with ML inference pipelines. They are not commonly needed in LLM inference.

## Type Properties Summary

The following table summarizes all defined types and their properties.

| Type | Tag | Tier | Bit Width | Byte Width | Sub-Byte | Alignment (bytes) |
|------|-----|------|-----------|------------|----------|-------------------|
| `float16` | `0x01` | 1 | 16 | 2 | no | 2 |
| `bfloat16` | `0x02` | 1 | 16 | 2 | no | 2 |
| `float32` | `0x03` | 1 | 32 | 4 | no | 4 |
| `float64` | `0x04` | 1 | 64 | 8 | no | 8 |
| `int8` | `0x10` | 1 | 8 | 1 | no | 1 |
| `uint8` | `0x11` | 1 | 8 | 1 | no | 1 |
| `int16` | `0x12` | 1 | 16 | 2 | no | 2 |
| `uint16` | `0x13` | 1 | 16 | 2 | no | 2 |
| `int32` | `0x14` | 1 | 32 | 4 | no | 4 |
| `uint32` | `0x15` | 1 | 32 | 4 | no | 4 |
| `int64` | `0x16` | 1 | 64 | 8 | no | 8 |
| `uint64` | `0x17` | 1 | 64 | 8 | no | 8 |
| `bool` | `0x20` | 1 | 1 | n/a | yes | 1 |
| `float8_e4m3` | `0x40` | 2 | 8 | 1 | no | 1 |
| `float8_e5m2` | `0x41` | 2 | 8 | 1 | no | 1 |
| `float8_e8m0` | `0x42` | 2 | 8 | 1 | no | 1 |
| `float4_e2m1` | `0x43` | 2 | 4 | n/a | yes | 1 |
| `float6_e2m3` | `0x44` | 2 | 6 | n/a | yes | 1 |
| `float6_e3m2` | `0x45` | 2 | 6 | n/a | yes | 1 |
| `float128` | `0x46` | 2 | 128 | 16 | no | 16 |
| `int4` | `0x48` | 2 | 4 | n/a | yes | 1 |
| `uint4` | `0x49` | 2 | 4 | n/a | yes | 1 |
| `int2` | `0x4A` | 2 | 2 | n/a | yes | 1 |
| `uint2` | `0x4B` | 2 | 2 | n/a | yes | 1 |
| `complex64` | `0x50` | 2 | 64 | 8 | no | 4 |
| `complex128` | `0x51` | 2 | 128 | 16 | no | 8 |

The **Alignment** column specifies the minimum alignment requirement of the natural element type. This is the minimum alignment of an individual element within a contiguous buffer; the buffer itself has a separate, stricter alignment requirement (see `buffer-protocol.md`).

For sub-byte types, the alignment refers to the packed byte granularity: data for sub-byte types MUST start at a byte boundary within the buffer.

Tag `0x47` is reserved for future assignment by this specification. Implementations MUST NOT use tag `0x47`. Private extensions MUST NOT assign tag `0x47`.

> **Note (non-normative):** Tag `0x47` does not appear in the table because it is intentionally reserved. It is held for a future Tier 2 type whose assignment will be defined in a later revision.

> **Note (non-normative):** The alignment column for complex types reflects the natural alignment of the constituent floating-point element: `complex64` lists alignment `4` (per `float32` half) and `complex128` lists alignment `8` (per `float64` half). This matches the natural alignment of the constituent element type. Consumers loading a full complex value as a single 128-bit SIMD register must account for the fact that only the buffer-level alignment (64 bytes minimum, see `buffer-protocol.md`) guarantees register-width alignment, not the element-level alignment.

## Buffer Size Calculation

For whole-byte types with bit width `W >= 8`, the minimum buffer size in bytes for a contiguous tensor with `N` total elements is:

```text
buffer_size = N * (W / 8)
```

For sub-byte types with bit width `B < 8`, elements are packed in **groups**: `P` consecutive logical elements occupy `G` whole bytes, and a buffer MUST contain a whole number of groups. The minimum buffer size in bytes for a contiguous tensor with `N` total elements is:

```text
buffer_size = ceil(N / P) * G
```

where `ceil` denotes the ceiling function (rounding up to the next integer) and `P` and `G` are fixed by the bit width:

| Bit width `B` | Types | `P` (elements per group) | `G` (bytes per group) |
|---------------|-------|--------------------------|------------------------|
| 1 | `bool` | 8 | 1 |
| 2 | `int2`, `uint2` | 4 | 1 |
| 4 | `int4`, `uint4`, `float4_e2m1` | 2 | 1 |
| 6 | `float6_e2m3`, `float6_e3m2` | 4 | 3 |

An extension type declaring a sub-byte `bit_width` uses the row for that width; `metadata.md` § Extension Type Section permits `bit_width ∈ {1, 2, 4}`, so `G` is always 1 for one.

For `B ∈ {1, 2, 4}` the group is a single byte, `P = 8 / B`, and the result is equal to `ceil(N * B / 8)`. For `B = 6` it is **not**: `ceil(N / 4) * 3` is normative and `ceil(N * 6 / 8)` MUST NOT be used, because it yields a partial group — the two expressions differ whenever `N mod 4` is 1 or 2 (for `N = 1` they give 3 and 1 respectively). Four 6-bit elements pack into three bytes rather than into a whole number of elements per byte; see § Sub-Byte Floating-Point Types § 6-bit packing.

These formulas apply to contiguous (dense) layouts. For strided layouts, the buffer size depends on the strides — and for a packed type on where the group grid is anchored; see `memory-layout.md` § Element Address Computation and § Buffer Size for Packed Strided Layouts.

## Conversion Arithmetic

The sections above pin the bit patterns an element type stores. This section pins the
**arithmetic of a conversion between representations**, which is a separate question: an
unpinned rounding mode lets two conforming implementations produce different bytes for the
same request, and a round-trip test cannot detect it, because a pair of symmetric errors
cancels.

This section defines the arithmetic of a conversion an implementation performs. It does
**not** require any implementation to offer a particular conversion; which ones a given
implementation offers is its own documentation's to state.

The conversions governed, and the rule for each:

| Conversion | Rule |
|------------|------|
| float → float | § Rounding, § Overflow, § Subnormals and Signed Zero, § Non-Finite Values |
| integer → integer (either signedness) | Exact where the target represents the value; **refused** otherwise. No rounding arises: an integer value is representable or it is not. |
| `bool` → integer | Exact: false is 0, true is 1 (§ Boolean Type). |
| `bool` → float | Exact: false is `+0.0`, true is `+1.0`, for every floating-point **data** type (§ Boolean Type's bit values). No rounding and no overflow arises: every floating-point data type this specification defines represents both values exactly, `float4_e2m1` upward. `float8_e8m0` is excluded — it is a power-of-two scale type that represents neither zero nor a negative value (§ Float8 Variants). |
| integer → `bool` | Exact where every value is 0 or 1 (§ Boolean Type); **refused** otherwise. No rounding arises, for the same reason integer → integer admits none. |
| integer → float | § Rounding. Exact while the value's magnitude is below `2^(p+1)` for a target with `p` significand bits, and rounded above it. |
| dequantize, every scheme in `quantization.md` | `quantization.md` § Affine Dequantization Arithmetic for the affine schemes, and each scheme's § Dequantization Formula, under § Rounding, § Non-Finite Values and § Dequantization and Wider Targets. |
| quantize, every scheme in `quantization.md` | `quantization.md` § Quantization Arithmetic for the affine schemes, and § Quantization Formula in `quantization/nf4.md` and `quantization/mxfp.md`, under § Rounding and § Non-Finite Values. Those sections pin the mapping a given scale and zero point define; **deriving** the parameters is out of scope (`quantization.md` § Parameter Derivation). |
| an overlay composite's `combine_op` | § Rounding and § Reproducibility, evaluated in the head's `type_tag` (`layouts/composite.md` § Composition Semantics). |
| `complex64` ↔ `complex128` | The rules for the component type, applied to the real and imaginary parts independently. |

A `bool` **source** is the one case that needs no condition at all: its domain is the two
values 0 and 1, and both are representable in every integer type and in every floating-point
data type, so `bool` → integer and `bool` → float are unconditionally admissible: no source
value can make either fail, and no pass over the data is needed to establish that. The reverse direction carries the condition instead — integer → `bool` holds only
where every value is 0 or 1.

An integer → integer conversion is exact for **every** value, and therefore never refused,
exactly when the target's range contains the source type's entire range: `int8` → `int32`
always succeeds, while `int8` → `uint16` succeeds only for a non-negative value and
`uint8` → `int8` only for a value at most 127. Bit width alone does not decide it, so a
widening conversion is not automatically exact.

Two operations that look like conversions are **not** governed here, because no
arithmetic makes them value-preserving:

- **float → integer.** Without a scale this is quantization with a scale of 1, and it
  belongs to the quantization path (`quantization.md`), where the scale, the rounding and
  the zero point are all stated. An implementation MUST NOT round a float into an integer
  target as if it were a cast: `2.5` to `int8`, `127.4` to `int8` and `-0.4` to `uint8`
  have no answer this section gives.
- **Reinterpreting a signed integer's bits as unsigned** at the same width. `-1` and `255`
  are not the same number, so this changes the logical value for any source value whose
  top bit is set; a *value-preserving* signed-to-unsigned conversion is the integer →
  integer row above. (Where no such value is present the two descriptions denote one
  tensor, which makes them exact variants of each other and, over one buffer, aliases —
  `data-model.md` § Alias. That is a fact about two descriptors, not a conversion this
  section governs.)

> **Note (non-normative):** `integer` → `bool` was listed here in an earlier revision, on
> the ground that it "maps many values to one". That reasoning does not hold: `false` is
> the value 0 and `true` is the value 1 (`data-model.md` § Logical Value and Logical
> Equality), so the conversion is value-preserving wherever every value is 0 or 1 — and
> the same many-to-one objection would equally condemn `int32` → `int8`, which is governed
> above under exactly the same condition. It is now governed, conditionally, in the table.
> An implementation MAY still decline to offer it — `bool`'s domain is two values wide, so
> the condition fails for almost every integer tensor — but that is a choice the paragraph
> above leaves to an implementation's own documentation, not a property of the conversion.

None of the rules apply to zero-copy interchange, which transports bit patterns without
decoding them; the "MUST preserve all bit patterns exactly" requirements above continue to
govern that case.

**These rules constrain the observable result, not the technique.** An implementation MAY
evaluate a conversion at a higher internal precision, vectorise it, or use a lookup table,
provided every value it writes is identical to the value these rules specify.

### Rounding

A conversion whose target cannot represent the source value exactly MUST round to nearest,
with ties to even. This governs every narrowing floating-point cast and the division by a
scale in the quantize direction.

### Overflow

Overflow is decided **after** rounding, not by comparing the source magnitude against the
target's largest finite value. § Rounding is applied first, as if the target's exponent
range were unbounded; let `emax` be the target's largest exponent, so that `2^(emax+1)` is
the first magnitude its format cannot reach. A **finite** source value whose rounded
magnitude is at least `2^(emax+1)` overflows, and MUST produce:

- the target's **infinity** of the source's sign, for a target that has one — `float16`,
  `bfloat16`, `float32`, `float64`, `float8_e5m2`;
- the target's **largest finite magnitude** of the source's sign, for a target that has no
  infinity — `float8_e4m3`, `float4_e2m1`, `float6_e2m3`, `float6_e3m2`. This is the
  clamping already required of the sub-byte floating-point types, applied to the whole
  family that lacks an infinity.

A finite source value above the target's largest finite magnitude but below that threshold
does **not** overflow: it rounds to the largest finite magnitude under § Rounding, which is
the nearest value the target has.

> **Note (non-normative):** The distinction is the whole of IEEE 754's overflow rule and is
> easy to state backwards. Converting to `float16`, whose largest finite value is 65504 and
> whose `2^(emax+1)` is 65536, the threshold is the midpoint 65520: 65505 and 65519 both
> round to **65504**, while 65520 and anything above round to **infinity** — ties to even
> taking 65520 upward, 65536 having the even significand. A rule written as "above 65504
> becomes infinity" would require an infinity for 65505, which no ordinary hardware cast
> produces.

For an **integer** target, a source value outside the target's representable range MUST
NOT be wrapped and MUST NOT be saturated: the conversion MUST be refused. Unlike a
floating-point type, an integer type declares no out-of-range behaviour of its own, so
either choice would be a loss belonging to the conversion rather than to the target — and
an implementation cannot know which the caller intended. A conversion to an integer target
is therefore admissible only once the source values are established to fit. It is
**unconditionally** exact when the target's representable range contains the source type's
entire representable range, and otherwise conditional on the source values — bit width
alone does not decide it, as § Conversion Arithmetic's table states. (`bool` to an integer
type is unconditionally exact, mapping false to 0 and true to 1 as § Boolean Type's bit
values define.)

A **`bool`** target is governed by the same rule for the same reason. Its representable
range is `{0, 1}`, it declares no out-of-range behaviour of its own, and so a source value
outside that range MUST NOT be reduced to fit — neither to `true` on the ground that it is
non-zero, nor to `false` on the ground that it is not 1: the conversion MUST be refused.
A conversion to a `bool` target is therefore admissible only once the source values are
established to be 0 or 1, and it is never unconditionally exact, no source type's range
being contained in `{0, 1}`.

### Subnormals and Signed Zero

Subnormals MUST NOT be flushed to zero, in either direction. A source subnormal that the
target represents exactly MUST be preserved exactly; one below the target's smallest
subnormal MUST be rounded under § Rounding, which MAY yield a zero of the source's sign.

Between floating-point types, signed zero MUST be preserved in both directions: a
negative source value that rounds to zero MUST produce a negative zero. No integer type
represents a signed zero, so the requirement does not reach an integer target, nor the
integer storage of an affine scheme or of MXINT. NF4's grid holds one zero entry, `+0.0`,
so a signed zero survives there only through the product: `quantization/nf4.md`
§ Quantization Formula requires the code whose product is the source's own zero wherever
one exists — which covers every zero scale and every scale small enough that a negative
entry's product underflows to `-0.0`. Where no code's product is a negative zero, the sign
is beyond that representation and this requirement does not reach it. It **does** reach MXFP's floating-point storage types, every one of which
represents a negative zero — `float4_e2m1` encodes it as `0x8` and the `float6` pair
encode zero sign-preservingly (§ Sub-Byte Floating-Point Types) — so a value whose
quotient rounds to zero from below stores a negative zero there
(`quantization/mxfp.md` § Quantization Formula). A dequantized zero's sign is whatever
the specified arithmetic produces.

### Non-Finite Values

Each non-finite value is governed by whether the target represents **that** value, not by
whether it represents non-finite values in general:

- a **NaN** source MUST produce the target's **canonical quiet NaN** where the target has
  one, which is one bit pattern and not a family: neither the payload bits nor the **sign**
  of the source NaN is preserved. A payload cannot generally survive a mantissa narrowing,
  and a partially preserved payload is worse than none; a NaN's sign carries no more
  meaning than its payload, IEEE 754 leaves the sign of a NaN result unspecified, and a
  canonical content digest over a logical value must not depend on either. Where the target
  has no NaN, the conversion MUST be refused.

  | Target | Canonical quiet NaN |
  |--------|---------------------|
  | `float64` | `0x7FF8000000000000` |
  | `float32` | `0x7FC00000` |
  | `float16` | `0x7E00` |
  | `bfloat16` | `0x7FC0` |
  | `float8_e5m2` | `0x7E` |
  | `float8_e4m3` | `0x7F` |
  | `complex64`, `complex128` | the component type's pattern, in the affected component |

  `float8_e8m0` is a scale type whose only NaN pattern, `0xFF`, MUST NOT appear as a data
  value (§ Float8 Variants), so it is a target with no NaN.
- an **infinity** source MUST produce the target's infinity of the same sign where the
  target has one. Where the target has no infinity, the conversion MUST be refused — this
  includes a target that has a NaN but no infinity (`float8_e4m3`), because a NaN is not
  an infinity and substituting one is as much a change of value as clamping is.

A conversion MUST NOT substitute a finite value for a non-finite one. § Overflow's clamp
applies to finite source values only: clamping an infinity to the target's largest finite
magnitude, or to any other number, introduces a loss that belongs to the conversion path
rather than to the target representation, and would let two tensors with identical
descriptors carry different fidelity depending on how they were produced.

The targets that represent neither value, and therefore accept no non-finite source at
all, are `float4_e2m1`, `float6_e2m3`, `float6_e3m2`, and the storage of every
quantization scheme in `quantization.md`: an affine scheme's storage is an integer type,
NF4's grid is a table of finite values, and MXFP's shared exponent scales a finite storage
value. For the same reason there is no scale to derive from data containing a non-finite
value — the derived range would not be finite — so quantizing such data is refused rather
than clamped.

### Dequantization and Wider Targets

Dequantization MUST produce the `float32` value its scheme specifies (`quantization.md`
and the per-scheme sections under `quantization/`). A consumer that wants a wider
floating-point type MUST **widen that `float32` result**, and MUST NOT recompute the
dequantization at a higher precision. Recomputation is more accurate and is therefore a
different value; an interchange format defines one logical value per descriptor.

### Reproducibility

A conversion MUST produce, for every addressed element, the same value on every platform
and the same value however the work is partitioned across threads. In particular, no fused
multiply-add contraction, extended-precision accumulation, or reassociation may be
observable in a value written.

This is a requirement about **values and their encodings**, which is what interoperability
rests on, and it is deliberately not a claim about whole buffers: bits that belong to no
addressed element are unspecified (`memory-layout.md` § Sub-Byte Types § Padding bits for
the packed case, and the per-layout sections for a padded layout's own cells). Stated over
buffers, the requirement is therefore conditional on how they start:

> Given identical source data, identical conversion parameters and identical initial
> destination contents, two runs MUST produce byte-identical destination buffers,
> regardless of platform or work partitioning.

Identical initial contents are a **sufficient** condition and not a necessary one: two
destinations that begin differently may still end identical, because a conversion that
writes every byte of them overwrites the difference.

Whether a producer **preserves** the bits belonging to no addressed element or overwrites
them is not constrained here. Either produces a conforming tensor, since no reader may
depend on those bits.

> **Note (non-normative):** Preserving them is nonetheless a capability rather than an
> accident. A buffer may hold several tensors at different `byte_offset`s
> (`metadata.md § byte_offset`), and one tensor's unaddressed bits are then another
> tensor's elements — so a producer that clears what it does not address cannot be used to
> place a tensor beside an existing one. An implementation offering that is making a
> promise this section does not: `hurray-transcode` does, and states it in ADR-044 § 5.

A consequence for an overlay composite, where this is the one place the format defines a
computed value: the base and its corrections are added in the head's `type_tag`, in
emission order, with each addition rounded under § Rounding. Accumulating in a wider type
and narrowing once at the end is more accurate, and therefore produces a different value
than the one `layouts/composite.md` defines.

> **Note (non-normative):** None of the above is selectable. No descriptor field names a
> rounding mode or a saturation policy, and none is proposed: a caller that wants
> stochastic rounding, a different clamp, or a framework's bit-for-bit cast behaviour is
> asking for a quantization library rather than for this format. These rules are written
> against IEEE 754 and the OCP specifications, not against any implementation's output, so
> a framework that flushes subnormals or canonicalises NaN differently will disagree in
> exactly those cases.

## Interaction with Other Sections

- **Quantization (`quantization.md`)**: Quantized tensors use an element type from this section as their **storage type** and attach a quantization descriptor that defines the dequantization mapping. The storage type tag in the tensor descriptor always refers to a type defined here.
- **Memory Layout (`memory-layout.md`)**: Stride semantics for sub-byte types require special treatment. Strides are expressed in logical elements; the packing rules in this section define how logical element indices map to bit positions within the buffer.
- **Metadata (`metadata.md`)**: The type tag defined here is stored as a `uint8` field in the binary tensor descriptor.

## Relationship to the standard numeric vocabulary

> **Note (non-normative):** The Tier 1 numeric types — `bool`, `int8`, `uint8`, `int16`, `uint16`, `int32`, `uint32`, `int64`, `uint64`, `float16`, `bfloat16`, `float32`, `float64`, `complex64`, `complex128` — use the standard numeric dtype vocabulary shared by NumPy and the Python Array API Standard (data-apis.org/array-api). This alignment is intentional and is purely an *interop* convenience: a Hurray tensor carrying a Tier 1 element type maps to the corresponding NumPy dtype without translation when handed to the ecosystem. It does **not** imply that a Hurray tensor is an Array API array (see [Python Bindings](../impl/python-bindings.md) and ADR-029).

> **Note (non-normative):** Tier 2 types (`float8_e4m3`, `float8_e5m2`, `float8_e8m0`, `float4_e2m1`, `float6_e2m3`, `float6_e3m2`, `float128`, `int4`, `uint4`, `int2`, `uint2`) and quantized tensor types (see `quantization.md`) have no standard NumPy dtype and are exposed as `hurray`-namespaced dtype objects in the Python bindings. Requirements for the Python bindings are defined in [Python Bindings](../impl/python-bindings.md).

## Open Questions

> **[OQ-1]:** ~~Should `float8_e4m3` follow the OCP OFP8 convention (no infinities, two NaN values) or the IEEE 754 draft for binary8 (which may differ)?~~ **Resolved:** `float8_e4m3` normatively follows OCP OFP8 (no infinities, two NaN bit patterns, exponent bias 7), matching production hardware (NVIDIA H100/H200, AMD MI300). If IEEE 754 binary8 diverges when finalized, a separate type tag will be assigned rather than redefining this one.

> **[OQ-2]:** ~~Should the specification define a `float128` (IEEE 754 binary128) type?~~ **Resolved:** `float128` is added as a Tier 2 type with tag `0x46`. Note: the originally proposed tag `0x05` falls in the Tier 1 range (`0x01`–`0x3F`) and was corrected to `0x46` (Tier 2 range `0x40`–`0x7F`). Rationale: high-precision scientific computing workloads sharing tensor data with inference pipelines via the array database use case (Core Property 10).

> **[OQ-3]:** ~~Should the private extension range (`0xF0` -- `0xFE`) require implementations to include a type descriptor (name, bit width) in the tensor metadata so that readers can at least compute buffer sizes for unknown types?~~ **Resolved by ADR-001:** Private extension type tags MUST carry an inline descriptor encoding at minimum the bit width, packing, and floating-point parameters (sign/exponent/mantissa widths, exponent bias, NaN/Inf flags). See `docs/adr/ADR-001-private-extension-type-descriptors.md`. The descriptor binary encoding will be defined in `metadata.md`.

> **[OQ-4]:** ~~Should `float4_e2m1` (MXFP4) be added as a Tier 2 type?~~ **Resolved:** `float4_e2m1` is added as Tier 2 with tag `0x43`. Packing follows the LSB-first `int4` convention (two elements per byte). Rationale: native Tensor Core support on NVIDIA Blackwell and production use in quantized LLM inference.

> **[OQ-5]:** ~~Should `float6_e2m3` and `float6_e3m2` be added as Tier 2 types?~~ **Resolved:** Both are added as Tier 2 with tags `0x44` and `0x45` respectively. Packing: 4 elements per 3 bytes, LSB-first across byte boundaries. Buffer size: `ceil(N / 4) * 3` bytes.
