# Casting a Tensor's Element Type

A consumer reads `float16` and the weights arrived as `float32`. A producer wants MXFP4 on
the wire and holds `float32` in memory. A debugging tool wants `float64` so it can print
exact values.

All three ask for the same thing: the same logical tensor, stored in a different element
type. That is a conversion like any other — `type_tag` is a descriptor field, and two
descriptors of one logical value may differ in it — but it is the first one that reads the
payload as **values** rather than moving bytes, and that makes the arithmetic part of the
contract.

[Converting a Tensor's Layout](transcoding-layouts.md) covers the layout half and
[Buffer Alignment and Placement](buffer-placement.md) the placement half. A target can ask
for any combination:

```rust
use hurray_core::{ElementType, LayoutDescriptor};
use hurray_transcode::Target;

// The element type alone — the layout is not restated, so it cannot be restated wrongly.
let narrow = Target::element_type(ElementType::Float16);
assert_eq!(narrow.requested_layout(), None);

// Or together with a layout change and a placement, in any order.
let everything = Target::layout(LayoutDescriptor::ColMajor)
    .with_element_type(ElementType::Float16)
    .with_byte_offset(64);
assert_eq!(everything.requested_element_type(), Some(ElementType::Float16));
```

## What converts

Float to float, in every direction, across the nine floating-point data types the format
defines: `float64`, `float32`, `bfloat16`, `float16`, `float8_e5m2`, `float8_e4m3`,
`float4_e2m1`, `float6_e2m3` and `float6_e3m2`. `complex64` and `complex128` convert to
each other, which is the component type's conversion applied to the real and imaginary
parts independently.

Integer to integer, in every direction, across the twelve integer types — `int8` through
`int64`, `uint8` through `uint64`, and the packed `int4`, `uint4`, `int2` and `uint2` —
plus `bool` to any of them, and any of them to a float. Those are
[a different kind of conversion](#an-integer-is-exact-or-refused-never-wrapped): an
integer either arrives exactly or the conversion is refused.

A widening cast is **exact**: every `float16` value is a `float32` value, so nothing is
lost and the source's advisory statistics are carried through unchanged.

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::{
#     buffer_size_bytes, BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape,
#     SyncMode, MIN_BUFFER_ALIGNMENT,
# };
# use hurray_transcode::{plan, AlignedDestination, Planned, Target};
# fn main() -> Result<(), hurray_transcode::Error> {
// Three float16 values: 1.0, -2.5 and the smallest subnormal.
let data: Vec<u8> = [0x3C00u16, 0xC100, 0x0001]
    .iter()
    .flat_map(|v| v.to_le_bytes())
    .collect();
let shape = Shape::new(vec![3])?;
let handle = BufferHandle::new(6, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced)?;
let source = TensorDescriptor::new(
    1, 0, ElementType::Float16, shape, 0, LayoutDescriptor::RowMajor, vec![handle],
    None, None, None, None,
)?;

let Planned::Ready(ready) = plan(&source, &Target::element_type(ElementType::Float32))? else {
    unreachable!("float32 represents every float16 value");
};
assert_eq!(ready.outputs()[0].element_type, ElementType::Float32);
assert_eq!(ready.destinations(0)[0].byte_size, 12);

let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
ready.run(&[&[&data]], &mut [&mut [out.as_mut_slice()]])?;
let values: Vec<f32> = out
    .as_slice()
    .chunks_exact(4)
    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
    .collect();
assert_eq!(values[0], 1.0);
assert_eq!(values[1], -2.5);
// The subnormal is not flushed: 2^-24, exactly.
assert_eq!(values[2], 5.9604645e-8);
# Ok(())
# }
```

## The arithmetic is pinned, and it is not the hardware's

`element-types.md § Conversion Arithmetic` fixes what a narrowing cast computes, because
an unpinned rounding mode lets two conforming implementations produce different bytes for
the same request — and a round-trip test cannot find it, since a pair of symmetric errors
cancels.

| Rule | What it means |
|---|---|
| Rounding | Round to nearest, ties to even. |
| Overflow | Decided **after** rounding, against `2^(emax+1)` — not against the largest finite value. |
| Subnormals | Never flushed, in either direction. |
| Signed zero | Preserved, including a negative value that rounds to zero. |
| NaN | Becomes the target's canonical quiet NaN: payload **and sign** dropped. |
| Infinity | Keeps its sign, where the target has an infinity. |

Two of those are not what an ordinary cast does. A hardware cast preserves a NaN's sign
and payload, and the overflow rule is easy to state backwards: converting to `float16`,
whose largest finite value is 65504 and whose threshold is the midpoint 65520, **65519
rounds to 65504** while 65520 becomes an infinity.

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::{
#     BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode,
#     MIN_BUFFER_ALIGNMENT,
# };
# use hurray_transcode::{plan, AlignedDestination, Planned, Target};
# fn main() -> Result<(), hurray_transcode::Error> {
let values: [f32; 4] = [65519.0, 65520.0, -1e-30, f32::NAN];
let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
# let shape = Shape::new(vec![4])?;
# let handle = BufferHandle::new(16, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced)?;
# let source = TensorDescriptor::new(
#     1, 0, ElementType::Float32, shape, 0, LayoutDescriptor::RowMajor, vec![handle],
#     None, None, None, None,
# )?;
let Planned::Ready(ready) = plan(&source, &Target::element_type(ElementType::Float16))? else {
    unreachable!("float16 has both non-finite values, so nothing needs establishing");
};
let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
ready.run(&[&[&data]], &mut [&mut [out.as_mut_slice()]])?;
let words: Vec<u16> = out
    .as_slice()
    .chunks_exact(2)
    .map(|c| u16::from_le_bytes([c[0], c[1]]))
    .collect();
assert_eq!(
    words,
    [
        0x7BFF, // 65519 → 65504, the largest finite value
        0x7C00, // 65520 → +infinity, the tie going to even
        0x8000, // -1e-30 → negative zero, sign kept
        0x7E00, // NaN → the one canonical pattern
    ]
);
# Ok(())
# }
```

Because the loss is the target's own — a `float16` cannot hold more than eleven
significand bits, and says so — a narrowing cast needs no survey. What it does lose is the
statistics section: a small value rounding to zero changes `nnz`, an overflow sets
`has_inf`, and the range and the moments all shift, so the section is dropped rather than
carried as an approximation (ADR-044 § 7).

## A target with no NaN and no infinity asks the data first

Three of the formats have no infinity, and two of those have no NaN either:

| Target | Has a NaN | Has an infinity |
|---|---|---|
| `float16`, `bfloat16`, `float32`, `float64`, `float8_e5m2` | yes | yes |
| `float8_e4m3` | yes | **no** |
| `float4_e2m1`, `float6_e2m3`, `float6_e3m2` | **no** | **no** |

There is nothing for an infinity to *become* in a format that has none. Clamping it to the
largest finite magnitude would substitute a value the target never declared — a loss
belonging to the conversion rather than to the representation, which is the one kind this
crate may not introduce. So the conversion is planned as `NeedsSurvey`, and the survey
establishes that the data carries none.

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::{
#     BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode,
#     MIN_BUFFER_ALIGNMENT,
# };
# use hurray_transcode::{plan, AlignedDestination, Error, Planned, SurveyQuestion, Target};
# fn main() -> Result<(), hurray_transcode::Error> {
# let shape = Shape::new(vec![5])?;
# let handle = BufferHandle::new(20, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced)?;
# let source = TensorDescriptor::new(
#     1, 0, ElementType::Float32, shape, 0, LayoutDescriptor::RowMajor, vec![handle],
#     None, None, None, None,
# )?;
let target = Target::element_type(ElementType::Float4E2M1);
let Planned::NeedsSurvey(survey) = plan(&source, &target)? else {
    unreachable!("MXFP4 has neither value, so the data decides");
};
assert_eq!(
    survey.questions(),
    // `carrier` is quantization's: its division runs in float32, so a wider source can hold
    // a value that narrowing loses. A cast reads and writes in the carrier itself.
    [SurveyQuestion::NonFiniteValues { nan: true, infinity: true, carrier: false }]
);
// The output descriptor is already final: this is a question of admissibility, not size.
// (`outputs` is an `Option` because one survey *produces* its output rather than
// approving it — a quantization whose parameters this crate derives. A cast's is known.)
let outputs = survey.outputs().expect("a question of admissibility");
assert_eq!(outputs[0].element_type, ElementType::Float4E2M1);

// Finite data: admissible. Five 4-bit elements occupy three bytes, and the unused
// final nibble is cleared.
let finite: Vec<u8> = [0.5f32, 1.0, -1.5, 6.0, 0.0]
    .iter()
    .flat_map(|v| v.to_le_bytes())
    .collect();
let ready = survey.survey(&[&[&finite]])?;
let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
ready.run(&[&[&finite]], &mut [&mut [out.as_mut_slice()]])?;
assert_eq!(out.as_slice(), [0x21, 0x7B, 0x00]);

// One infinity refuses the conversion, and says where it is.
let infinite: Vec<u8> = [0.5f32, 1.0, f32::INFINITY, 6.0, 0.0]
    .iter()
    .flat_map(|v| v.to_le_bytes())
    .collect();
let err = survey.survey(&[&[&infinite]]).unwrap_err();
assert!(matches!(
    err,
    Error::NonFiniteNotRepresentable { found: "an infinity", .. }
));
# Ok(())
# }
```

A cast into a packed type is **one work item**, however large the tensor: two elements
share a byte, so writing one is a read-modify-write of a byte another element lives in,
and the invariant behind parallel execution is that no two items write the same byte. So
`float32` → `float4_e2m1` does not scale across cores — see
[One work item, by design](packed-sub-byte-tensors.md#one-work-item-by-design) for the
ownership argument and [#296](https://github.com/pgillet/hurray/issues/296) for the
partition that would lift it. The reverse direction, a cast *out of* a packed type into
whole bytes, partitions normally.

`float8_e4m3` is the in-between case: it has a NaN, so only an infinity is refused, and
the survey says exactly that — `NonFiniteValues { nan: false, infinity: true }`. A
conversion *between* two formats that have neither, such as `float4_e2m1` to
`float6_e2m3`, needs no survey at all: no source value can be non-finite in the first
place.

A finite value above the target's largest is a different matter, and is not refused: it
saturates, which is the clamping `element-types.md` already requires of the sub-byte
floats. Converting `1e30` to `float8_e4m3` gives 448.

## An integer is exact or refused, never wrapped

A floating-point target declares what it does with a value it cannot hold: it rounds, and
past its range it goes to an infinity or clamps. An integer type declares nothing of the
kind. `int8` does not say what becomes of 200 — wrapping gives -56, saturating gives 127,
and neither is the target's own answer, so choosing one would be a loss belonging to the
conversion rather than to the representation. `element-types.md § Overflow` therefore
requires the conversion to be **refused** instead.

That splits integer targets in two, and the line is the **range**, not the bit width:

- The target's range contains the source type's entire range — `int8` → `int32`,
  `uint8` → `int16`, `int4` → `int8`. Every value fits by construction, so the plan is
  ready and the conversion is exact.
- It does not — `int32` → `int8`, `uint8` → `int8`, `int64` → `uint64`. The plan is
  `NeedsSurvey`, and the survey establishes that the actual values fit.

`uint8` → `int8` is the case worth remembering: same width, no bits lost, and still gated,
because 200 is not an `int8`. The reverse reinterpretation — reading `int8`'s `0xFF` as
`uint8`'s 255 — is refused outright rather than gated: -1 and 255 are not the same number,
so that is a change of value, not of representation.

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::{
#     BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode,
#     MIN_BUFFER_ALIGNMENT,
# };
# use hurray_transcode::{plan, AlignedDestination, Error, Planned, SurveyQuestion, Target};
# fn main() -> Result<(), hurray_transcode::Error> {
# let shape = Shape::new(vec![3])?;
# let handle = BufferHandle::new(12, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced)?;
# let source = TensorDescriptor::new(
#     1, 0, ElementType::Int32, shape, 0, LayoutDescriptor::RowMajor, vec![handle],
#     None, None, None, None,
# )?;
// A 1-D int32 tensor of three elements, narrowing to int8.
let Planned::NeedsSurvey(survey) = plan(&source, &Target::element_type(ElementType::Int8))?
else {
    unreachable!("int32's range is not inside int8's");
};
assert_eq!(
    survey.questions(),
    [SurveyQuestion::IntegerRange { min: -128, max: 127 }]
);

// Values that fit convert exactly.
let fits: Vec<u8> = [-128i32, 0, 127].iter().flat_map(|v| v.to_le_bytes()).collect();
let ready = survey.survey(&[&[&fits]])?;
let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
ready.run(&[&[&fits]], &mut [&mut [out.as_mut_slice()]])?;
assert_eq!(out.as_slice(), [0x80, 0x00, 0x7F]);

// One value past the range refuses the conversion, naming the value and where it is —
// not wrapped to -128, and not saturated to 127.
let overflows: Vec<u8> = [1i32, 128, 3].iter().flat_map(|v| v.to_le_bytes()).collect();
let err = survey.survey(&[&[&overflows]]).unwrap_err();
assert!(matches!(err, Error::IntegerOutOfRange { value: 128, .. }));
# Ok(())
# }
```

A refusal names the value, because which value overflowed is what tells you which wider
target would hold the data. If you *want* 200 clamped to 127, that is quantization with a
scale of 1 — a scale, a rounding mode and a zero point, all stated in `quantization.md` —
and not this conversion.

`bool` to an integer is exact at every width: false is 0, true is 1, and a `bool` element's
domain is `{0, 1}`, which every integer range contains. The source is the LSB-first bit
field `element-types.md § Boolean Type` defines, so a mask unpacks straight into whole
bytes:

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::{
#     BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode,
#     MIN_BUFFER_ALIGNMENT,
# };
# use hurray_transcode::{plan, AlignedDestination, Planned, Target};
# fn main() -> Result<(), hurray_transcode::Error> {
# let shape = Shape::new(vec![5])?;
# let handle = BufferHandle::new(1, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced)?;
# let source = TensorDescriptor::new(
#     1, 0, ElementType::Bool, shape, 0, LayoutDescriptor::RowMajor, vec![handle],
#     None, None, None, None,
# )?;
// Five bools in one byte: 0x0D is [true, false, true, true, false].
let Planned::Ready(ready) = plan(&source, &Target::element_type(ElementType::Uint8))?
else {
    unreachable!("a bool is 0 or 1, which fits every integer range");
};
let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
ready.run(&[&[&[0x0D]]], &mut [&mut [out.as_mut_slice()]])?;
assert_eq!(out.as_slice(), [1, 0, 1, 1, 0]);
# Ok(())
# }
```

Integer to float is never gated, whatever the target lacks: an integer source cannot carry
a NaN or an infinity, so the one thing a cast's survey establishes cannot fail. The loss,
where there is one, is the target's own rounding — `int32` → `float32` is exact up to
2^24 and rounds above it, and a magnitude past the target's range overflows exactly as a
float source would. `bool` to a float is exact in every floating-point **data** type the
format defines — false is `+0.0` and true is `+1.0`, with no rounding and no overflow to
arise — and `element-types.md § Conversion Arithmetic` says so as of
[#313](https://github.com/pgillet/hurray/issues/313). The crate does not offer it yet;
that is [#337](https://github.com/pgillet/hurray/issues/337). (`float8_e8m0`, which
represents no zero at all, is not a data type and is refused at either end regardless.)

One consequence worth knowing if you read the output descriptor: an integer cast **keeps
the statistics section** even when it narrows. A narrowing float cast drops it, because
values move. An integer conversion that narrows either reproduced every value or was
refused, so the carried minimum and maximum are still true.

## One pass, several conversions

A cast composes with the layout and the placement. The engine reads at the source's
addressing, converts, and writes at the target's — in one pass, with no intermediate
buffer, whatever combination was asked for.

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::{
#     BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode,
#     MIN_BUFFER_ALIGNMENT,
# };
# use hurray_transcode::{plan, AlignedDestination, Planned, Target};
# fn main() -> Result<(), hurray_transcode::Error> {
// A 2×3 float32 row-major tensor holding 1..=6.
let data: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
    .iter()
    .flat_map(|v| v.to_le_bytes())
    .collect();
# let shape = Shape::new(vec![2, 3])?;
# let handle = BufferHandle::new(24, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced)?;
# let source = TensorDescriptor::new(
#     1, 0, ElementType::Float32, shape, 0, LayoutDescriptor::RowMajor, vec![handle],
#     None, None, None, None,
# )?;
let target =
    Target::layout(LayoutDescriptor::ColMajor).with_element_type(ElementType::Float16);
let Planned::Ready(ready) = plan(&source, &target)? else {
    unreachable!("neither half needs the data");
};
assert_eq!(ready.outputs()[0].layout, LayoutDescriptor::ColMajor);
assert_eq!(ready.outputs()[0].element_type, ElementType::Float16);

let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
ready.run(&[&[&data]], &mut [&mut [out.as_mut_slice()]])?;
// Column-major order, in float16: 1, 4, 2, 5, 3, 6.
let words: Vec<u16> = out
    .as_slice()
    .chunks_exact(2)
    .map(|c| u16::from_le_bytes([c[0], c[1]]))
    .collect();
assert_eq!(words, [0x3C00, 0x4400, 0x4000, 0x4500, 0x4200, 0x4600]);
# Ok(())
# }
```

A cast is never answered by sharing the source buffer, however little else changes: every
element has to be rewritten. Asking for the type the tensor already has is not a cast at
all, and still aliases.

## What is refused, and why

Each refusal is an `UnsupportedConversion` naming both ends and the reason.

| Refused | Why |
|---|---|
| float → integer | Without a scale this is quantization with a scale of 1, and the scale, the rounding and the zero point belong to `quantization.md`. |
| integer → `bool` | This crate's **policy**, not a disagreement between the representations: `false` is the value 0 and `true` is the value 1, so an integer tensor holding only those is logically equal to the matching `bool` tensor, and the specification governs the conversion wherever every value fits. `bool` holds two values, though, so one element outside `{0, 1}` leaves the tensor with no `bool` form at all — and surveying for that charges a full pass over the data to learn what you almost certainly already know. `bool` in the other direction carries no condition and is supported. |
| float → `bool` | Absent from `element-types.md § Conversion Arithmetic` rather than decided against — no row covers the pair. |
| `bool` → float | **Not refused on the format's account any more:** § Conversion Arithmetic governs it as of [#313](https://github.com/pgillet/hurray/issues/313) — false is `+0.0`, true is `+1.0`, exact in every floating-point data type. This crate has yet to offer it ([#337](https://github.com/pgillet/hurray/issues/337)). |
| reinterpreting a signed integer's bits as unsigned at the same width | A different logical value: -1 and 255 are not the same number. The value-preserving conversion is the survey-gated one above. |
| `float8_e8m0` at either end | A power-of-two scale type: it represents neither zero nor any negative value, and both its edge patterns are reserved. Deriving one from data is MXFP's quantization step. |
| `float128` at either end | No portable 128-bit float arithmetic here. The bytes still move under a layout or placement conversion. |
| a complex type paired with a real one | Dropping an imaginary part discards a component of the value; inventing one is not a conversion the specification governs. |
| any cast of an extension-typed tensor | Its descriptor carries enough to size a buffer and not enough to interpret a value, so a private type moves and repacks but never casts. |

## See also

- [Converting a Tensor's Layout](transcoding-layouts.md) — the layout half, and the survey
  a broadcast collapse needs.
- [Buffer Alignment and Placement](buffer-placement.md) — alignment and `byte_offset`.
- [Packed Sub-Byte Tensors](packed-sub-byte-tensors.md) — how a 4-bit or 6-bit destination
  is packed, and why its tail bits are cleared.
- [Dequantizing a Tensor](dequantizing-tensors.md) — where a float target means something
  else: on a quantized source it asks for the scheme's values, and a narrower float target
  composes this cast after them.
- `cargo run --example element_casts -p hurray-transcode` — every snippet on this page,
  runnable.
- [Transcode Conversion Matrix](../impl/transcode-matrix.md) — which conversions this
  version performs, and which it refuses.
