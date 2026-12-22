# Dequantizing a Tensor

A consumer that reads `float32` is handed NF4 weights. A debugging tool wants to print the
values an MXFP block stands for. A pipeline quantized on one machine and needs the floats
back on another.

All three ask for the same thing: the tensor the quantized one *is*. A quantized tensor's
logical value is not what its storage buffer holds — it is what the scheme's dequantization
formula computes from that storage and its parameters, and `quantization.md` defines that
formula for every scheme. Computing it is therefore not arithmetic this crate invented; it
is reading the value the format already defined.

[Authoring Quantized Tensors](authoring-quantized-tensors.md) is the descriptor side of
this, and [Converting an Externally Quantized Tensor](converting-external-quantized-tensors.md)
is how foreign parameters get in. This page is the direction back out.

## Asking for it

There is no `dequantize` call. A quantized tensor's `type_tag` is its **storage** type, so
asking for a float element type is what asks for its values:

```rust
use hurray_core::ElementType;
use hurray_transcode::Target;

// On a quantized source, this is a dequantization — not a cast of the stored integer.
let target = Target::element_type(ElementType::Float32);
assert_eq!(target.requested_element_type(), Some(ElementType::Float32));
```

The distinction matters because the two would differ silently. An `int8` tensor under a
per-tensor affine scheme and a plain `int8` tensor carry the same `type_tag`; reading the
first one's `-3` as the number −3 drops the scale and changes the value. So a float target
on a quantized source never takes the cast path, whatever its storage type is.

## What converts

All five schemes, into any float type this crate writes:

| Scheme | The value of a stored quantum `q` | Storage |
|---|---|---|
| per-tensor affine | `scale * (q - zero_point)`, both descriptor fields | `int8`…`uint32`, `int4`…`uint2` |
| per-channel affine | the same, one pair per index along `axis` | the same |
| per-block affine | the same, one pair per block of `block_size` | `int8`, `uint8`, `int4`, `uint4`, `int2`, `uint2` |
| NF4 | `scale * nf4[q]`, a fixed non-uniform grid | `uint4` |
| MXFP | `2^(e - 127) * value_of(q)`, `e` the block's shared exponent | the OCP MX set: `float8_e4m3`, `float8_e5m2`, `float4_e2m1`, both `float6`, `int8`, `int4` |

The parameter buffers travel in the tensor's own buffer table — see
[Multi-Buffer Tensors](multi-buffer-tensors.md) — and a run is handed all of them, in
buffer-table order:

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::{
#     buffer_size_bytes, BufferHandle, DeviceTag, ElementType, LayoutDescriptor,
#     PerChannelAffine, QuantizationDescriptor, Shape, SyncMode, MIN_BUFFER_ALIGNMENT,
# };
# use hurray_transcode::{plan, AlignedDestination, Planned, Target};
# fn main() -> Result<(), hurray_transcode::Error> {
# fn handle(byte_size: u64) -> BufferHandle {
#     BufferHandle::new(byte_size, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced)
#         .unwrap()
# }
// A 2×3 uint8 tensor, quantized per channel along axis 0: one scale and one zero point
// per row, in buffers 1 and 2.
let scheme = QuantizationDescriptor::PerChannelAffine(
    PerChannelAffine::new_asymmetric(0, 1, 2).unwrap(),
);
let source = TensorDescriptor::new(
    1, 0, ElementType::Uint8, Shape::new(vec![2, 3]).unwrap(), 0,
    LayoutDescriptor::RowMajor,
    vec![handle(6), handle(2 * 4), handle(2 * 4)],
    Some(scheme.encode_to_vec()),
    None, None, None,
).unwrap();

let data = [16u8, 128, 240, 16, 128, 240];
let scales: Vec<u8> = [0.01f32, 0.5].iter().flat_map(|s| s.to_le_bytes()).collect();
let zero_points: Vec<u8> = [128i32, 16].iter().flat_map(|z| z.to_le_bytes()).collect();

// A scheme whose parameters live in buffers surveys them first: whether a scale is a
// scale is a question about *data*, and the survey is where this crate asks one.
let Planned::NeedsSurvey(survey) = plan(&source, &Target::element_type(ElementType::Float32))?
else { panic!("a per-channel scheme surveys its parameter arrays") };
let ready = survey.survey(&[&[&data, &scales, &zero_points]])?;

let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
ready.run(
    &[&[&data, &scales, &zero_points]],
    &mut [&mut [out.as_mut_slice()]],
)?;

let values: Vec<f32> = out
    .as_slice()
    .chunks_exact(4)
    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
    .collect();
// Row 0 at scale 0.01 and zero point 128; row 1 at scale 0.5 and zero point 16.
assert_eq!(values, vec![-1.12, 0.0, 1.12, 0.0, 56.0, 112.0]);

// The output is an ordinary float tensor: no quantization section, and one buffer.
assert!(ready.outputs()[0].quantization.is_none());
assert_eq!(ready.outputs()[0].buffers.len(), 1);
# Ok(())
# }
```

## The result is a `float32`, and a wider target widens it

Every scheme defines its arithmetic in `float32`, and
`quantization/per-tensor-affine.md § Dequantization Formula` says what a wider consumer
does with that: it **widens the result**, rather than recomputing the multiplication at a
higher precision.

The two differ, and the more accurate one is the wrong answer — it is not the value the
format defines, and no other implementation would produce it:

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::{
#     BufferHandle, DeviceTag, ElementType, LayoutDescriptor, PerTensorAffine,
#     QuantizationDescriptor, Shape, SyncMode, MIN_BUFFER_ALIGNMENT,
# };
# use hurray_transcode::{plan, AlignedDestination, Planned, Target};
# fn main() -> Result<(), hurray_transcode::Error> {
# let handle = BufferHandle::new(1, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced).unwrap();
let scheme = QuantizationDescriptor::PerTensorAffine(PerTensorAffine::new(0.1, 0).unwrap());
let source = TensorDescriptor::new(
    1, 0, ElementType::Int8, Shape::new(vec![1]).unwrap(), 0,
    LayoutDescriptor::RowMajor, vec![handle],
    Some(scheme.encode_to_vec()), None, None, None,
).unwrap();

// Per-tensor affine keeps its scale and zero point in the *descriptor*, so there is
// nothing in a buffer to survey and the plan is ready as it stands.
let Planned::Ready(ready) = plan(&source, &Target::element_type(ElementType::Float64))?
else { panic!("a per-tensor scheme has no parameter buffers") };
let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
ready.run(&[&[&[3u8]]], &mut [&mut [out.as_mut_slice()]])?;

let value = f64::from_le_bytes(out.as_slice()[..8].try_into().unwrap());
// float32(0.1) * 3 in float32, widened.
assert_eq!(value.to_bits(), 0x3FD3_3333_4000_0000);
// Not float32(0.1) * 3 recomputed in float64, which is closer to 0.3.
assert_ne!(value.to_bits(), 0x3FD3_3333_3800_0000);
# Ok(())
# }
```

So `float32` and `float64` are the **exact** destinations. A `bfloat16`, `float16`,
`float8` or sub-byte float target is that value and then a cast, under
[the conversion arithmetic the element types pin](casting-element-types.md) — lossy by
composition, which is why the source's advisory statistics travel with the first two and
are dropped by the rest. A statistic describes the logical value, and a plan that rounds
every element can no longer vouch for the range or the moments it inherited.

## It composes with a layout change

One pass, not two: the element type, the layout and the placement convert together. The
block or channel a parameter governs is a property of the **logical** index, so reversing
an axis or writing column-major does not move it.

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::{
#     BufferHandle, DeviceTag, ElementType, LayoutDescriptor, PerChannelAffine,
#     QuantizationDescriptor, Shape, SyncMode, MIN_BUFFER_ALIGNMENT,
# };
# use hurray_transcode::{plan, AlignedDestination, Planned, Target};
# fn main() -> Result<(), hurray_transcode::Error> {
# fn handle(byte_size: u64) -> BufferHandle {
#     BufferHandle::new(byte_size, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced)
#         .unwrap()
# }
# let scheme = QuantizationDescriptor::PerChannelAffine(
#     PerChannelAffine::new_symmetric(0, 1).unwrap(),
# );
# let source = TensorDescriptor::new(
#     1, 0, ElementType::Int8, Shape::new(vec![2, 3]).unwrap(), 0,
#     LayoutDescriptor::RowMajor, vec![handle(6), handle(2 * 4)],
#     Some(scheme.encode_to_vec()), None, None, None,
# ).unwrap();
let data: Vec<u8> = [1i8, 2, 3, 4, 5, 6].iter().map(|q| *q as u8).collect();
let scales: Vec<u8> = [1.0f32, 10.0].iter().flat_map(|s| s.to_le_bytes()).collect();

let Planned::NeedsSurvey(survey) = plan(
    &source,
    &Target::element_type(ElementType::Float32).with_layout(LayoutDescriptor::ColMajor),
)? else { panic!("the scale array is surveyed") };
let ready = survey.survey(&[&[&data, &scales]])?;

let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
ready.run(&[&[&data, &scales]], &mut [&mut [out.as_mut_slice()]])?;

let values: Vec<f32> = out
    .as_slice()
    .chunks_exact(4)
    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
    .collect();
// Column-major order, with row 1's scale of 10 applied to row 1's elements.
assert_eq!(values, vec![1.0, 40.0, 2.0, 50.0, 3.0, 60.0]);
# Ok(())
# }
```

## Which conversions ask the data first

A target that lacks a value the conversion can produce is
[survey-gated](casting-element-types.md#a-target-with-no-nan-and-no-infinity-asks-the-data-first),
and which values a scheme can produce is a property of its arithmetic:

| Scheme | Can produce a NaN | Can produce an infinity |
|---|---|---|
| affine (all three) | no — a finite non-zero scale times an integer difference | yes, by overflow in the `float32` multiply |
| NF4 | no | no — the grid lies in `[-1, 1]`, so the product never exceeds the scale |
| MXFP | only if its storage type has one (`float8_e4m3`, `float8_e5m2`) | yes, a shared exponent reaching `2^127` |

So dequantizing NF4 into `float4_e2m1` asks nothing about the *values* at all — only about
its scale array, as every buffer-backed scheme does — while an MXFP8 tensor into either
`float6` asks about both non-finite values as well, and refuses data carrying one. Clamping
an infinity to the largest finite magnitude would substitute a value the target never
declared, which is a loss belonging to the conversion rather than to the representation.

## Parameters that contradict their scheme are invalid data

A scale of zero, a scale that is not finite, a zero point outside the storage type's range,
a reserved `float8_e8m0` pattern in an MXFP scale buffer: each is a value its scheme
forbids, and none of them is visible in a descriptor. Establishing that they conform is
therefore a **survey** — `SurveyQuestion::QuantizationParameters`, asked whenever a scheme
keeps its parameters in buffers, which is every scheme but per-tensor affine. The
specification puts the check exactly there, permitting a reader to defer "the per-element
validity check on the scale and zero-point arrays to the first dequantization attempt".

It is one pass over the parameters — the element count divided by the block size — paid
**once**, not per run. That is the whole reason it is a survey rather than a precondition
of every call: a caller driving the work items itself would otherwise re-read every scale
for every item, which grows with the tensor rather than staying beside it.

What a run checks on every call is the cheap half: that each parameter array *fits* the
buffer it was handed, which is what keeps every parameter read in bounds. Running a
surveyed plan against parameters mutated since gets what any surveyed plan gets — a wrong
value, never a read outside a buffer.

The error names the buffer, the array and the slot, and it is **invalid data** rather than
a refused conversion: nothing is wrong with the request, and the remedy is a repair.

NF4 is the exception worth knowing: its scale is a block's absolute maximum, so **zero is
valid** there and encodes an all-zero block, while a negative one is not.

## What is refused

| Request | Why |
|---|---|
| a quantized source with no target element type | Moving a quantized tensor as it stands, and the exact scheme promotions, belong to the quantized-to-quantized pass. |
| an integer, `bool` or complex target | A dequantization formula produces a real-valued float; the specification governs nothing else out of one. |
| an MXFP source whose axis is not a whole multiple of `block_size` | MXFP permits no partial trailing block (`mxfp.md § Validity Constraints`), so the descriptor itself is invalid. Per-block affine and NF4 both permit one and convert — see below. |
| requantization — one scheme to another, rewriting the data buffer | Out of scope permanently. The loss would be a property of the path rather than of the target, and it compounds. Dequantize and quantize is the explicit composition, which this crate documents and does not wrap in one call. |

## Scope

This converts buffers you already hold. There is no file reader here and no calibration:
the scale and zero point are whatever the descriptor and its buffers say, and this crate
computes the formula over them exactly.

A **partial trailing block** converts, for the two schemes that permit one.
`per-block-affine.md § Partial Trailing Blocks` is what settles it: a block groups logical
indices and "imposes no storage arrangement of its own", so every element's address comes
from the layout exactly as for an unquantized tensor and the partial block needs no storage
beyond its valid elements. The scale array holds one entry per block, the partial one
included. This crate refused the case while that was an open question
([#318](https://github.com/pgillet/hurray/issues/318), since closed).

Two things a dequantization deliberately does not do. It does not *re-derive* parameters —
a survey that computes a scale from data is [the quantize
direction](quantizing-tensors.md). And it does not
validate the structural parts of a scheme at run time beyond what it reads: an axis, a
block size and a buffer index are descriptor facts, refused at plan time, before a caller
allocates anything.

## See also

- [Quantizing a Tensor](quantizing-tensors.md) — the direction back, where the parameters
  come from and what clipping means
- [Authoring Quantized Tensors](authoring-quantized-tensors.md) — building the descriptor
  this page reads
- [Converting an Externally Quantized Tensor](converting-external-quantized-tensors.md) —
  getting foreign parameters in, and the zero-point convention that makes it subtle
- [Quantized Inference](quantized-inference.md) — choosing a scheme in the first place
- [Casting a Tensor's Element Type](casting-element-types.md) — the cast a narrower float
  target composes with
- [Converting a Tensor's Layout](transcoding-layouts.md) — the layout half of the same pass
- `cargo run --example dequantization -p hurray-transcode`
