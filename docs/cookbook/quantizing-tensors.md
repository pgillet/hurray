# Quantizing a Tensor

A `float32` checkpoint has to ship as `int8`. A KV cache has to fit in the memory a GPU
actually has. A consumer reads NF4 and the weights arrive as `float16`.

All three ask for the direction [Dequantizing a Tensor](dequantizing-tensors.md) runs
backwards: a float tensor encoded as the quanta a scheme's parameters scale. The two are
not mirror images, and the difference is worth knowing before anything else on this page.

**A dequantization has one answer and the specification states it.** `quantization.md`
fixes the arithmetic down to the order of the roundings, so a conforming reader has no
latitude: there is exactly one `float32` an NF4 code stands for.

**A quantization has a *family* of answers.** Any finite non-zero scale produces a
conforming tensor, so two writers may legitimately choose different ones. The format splits
the question in two and answers one half: `quantization.md § Quantization Arithmetic`, and
the § Quantization Formula of `quantization/nf4.md` and `quantization/mxfp.md`, fix which
quantum a value gets **given** a scale and a zero point, while § Parameter Derivation
leaves the choice of those parameters to the writer. So two conforming writers may still
pick different scales — but given the same scale they now owe you the same bytes.

## Asking for it

Two constructors, and which one you call decides what clipping means. That is the whole
design, and it is why there is no `clip: bool` anywhere:

```rust
use hurray_core::ElementType;
use hurray_transcode::{Parameters, QuantizationScheme, Target};

// Derived: this crate surveys the data and computes the parameters. Cannot clip.
let derived = Target::quantization(QuantizationScheme::PerChannelAffine {
    axis: 0,
    symmetric: true,
})
.with_element_type(ElementType::Int8);

// Supplied: the caller's calibration. Saturates, and the run says how often.
let supplied = Target::quantization_with_parameters(
    QuantizationScheme::PerTensorAffine { symmetric: false },
    Parameters::Tensor { scale: 0.05, zero_point: 128 },
)
.with_element_type(ElementType::Uint8);

assert_eq!(derived.requested_element_type(), Some(ElementType::Int8));
assert_eq!(supplied.requested_element_type(), Some(ElementType::Uint8));
```

The element type is the **storage** type — a quantized tensor's `type_tag` is what its
buffer holds, not what it means — so quantizing without naming one is refused: the source's
own float type is a storage type no scheme permits.

## What converts

All five schemes, from any float type this crate reads:

| Scheme | Quantum stored for a value `x` | Storage |
|---|---|---|
| per-tensor affine | `clamp(rne(x / s) + z, q_min, q_max)`, `s` and `z` descriptor fields | `int8`…`uint32`, `int4`…`uint2` |
| per-channel affine | the same, one pair per index along `axis` | the same |
| per-block affine | the same, one pair per block of `block_size` | `int8`, `uint8`, `int4`, `uint4`, `int2`, `uint2` |
| NF4 | the code whose grid entry is nearest `x / s`, ties to the even code | `uint4` |
| MXFP | `x / 2^(e - 127)`, encoded in the storage type | the OCP MX set |

Two entries in that table are decisions rather than readings. The zero point is added
**after** the rounding, because `z` is an exact integer and folding it into the quotient
would round the sum rather than the division § Rounding names — the two differ at a tie.
And NF4's tie goes to the even **code**, which is the rule IEEE 754 applies to a stored
significand; "the nearer, and the lower on a tie" is not it, code 1 being the lower of the
pair `(1, 2)` and the odd one.

A `float64` source is narrowed to `float32` and the division is `float32`. A quantized
tensor's logical value *is* a `float32` — that is what every dequantization formula
produces — so rounding once in `float64` would be more accurate and would make the two
directions disagree about the value they denote.

## The survey produces the plan

Every other survey in this crate answers a question of *admissibility*: it reads the data
and either approves the plan or refuses the conversion. A derived quantization's survey
does more — it **computes the half of the plan the descriptors could not determine**:

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::{
#     buffer_size_bytes, BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape,
#     SyncMode, MIN_BUFFER_ALIGNMENT,
# };
# use hurray_transcode::{plan, AlignedDestination, Planned, QuantizationScheme, Target};
# fn main() -> Result<(), hurray_transcode::Error> {
# let shape = Shape::new(vec![6]).unwrap();
# let buffer = BufferHandle::new(
#     buffer_size_bytes(ElementType::Float32, 6), MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu,
#     SyncMode::ProducerSynced,
# ).unwrap();
# let source = TensorDescriptor::new(
#     1, 0, ElementType::Float32, shape, 0, LayoutDescriptor::RowMajor, vec![buffer],
#     None, None, None, None,
# ).unwrap();
let values = [-0.84f32, -0.21, 0.0, 0.33, 0.61, 0.97];
let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

let target = Target::quantization(QuantizationScheme::PerTensorAffine { symmetric: true })
    .with_element_type(ElementType::Int8);

let Planned::NeedsSurvey(survey) = plan(&source, &target)? else {
    unreachable!("a derived quantization always surveys")
};

// Per-tensor affine carries its scale and zero point as descriptor *fields*, so until the
// survey runs there is no output descriptor to publish — and one with a made-up scale
// would be a wrong answer a caller could not tell from a right one.
assert!(survey.outputs().is_none());

// The destinations are published either way: a slot count is a function of the shape, so
// a caller can size its allocation before paying for the pass.
assert_eq!(survey.destinations(0)[0].byte_size, 6);

let ready = survey.survey(&[&[&data]])?;
// Now it exists.
assert!(ready.outputs()[0].quantization.is_some());
# Ok(())
# }
```

`SurveyPlan::outputs` is `None` for that one case and no other. Every other scheme keeps
its parameters in **buffers**, so its descriptor — the axis, the block size, the buffer
indices — is determined by the shape and the request, with only the buffers' contents left
to the survey.

## A quantized output has more than one buffer

This is the crate's first conversion whose output is a multi-buffer tensor. The scales take
buffer 1 of the output's table and an explicit zero-point array takes buffer 2, at the
indices `quantization.md § Buffer Table Placement Rules` fixes, as the distinct entries
rule 3 says writers should prefer. The run fills all of them, so a caller allocates one
destination per published `Destination`:

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::{
#     buffer_size_bytes, BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape,
#     SyncMode, MIN_BUFFER_ALIGNMENT,
# };
# use hurray_transcode::{plan, AlignedDestination, Planned, QuantizationScheme, Target};
# fn main() -> Result<(), hurray_transcode::Error> {
# let shape = Shape::new(vec![2, 3]).unwrap();
# let buffer = BufferHandle::new(
#     buffer_size_bytes(ElementType::Float32, 6), MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu,
#     SyncMode::ProducerSynced,
# ).unwrap();
# let source = TensorDescriptor::new(
#     1, 0, ElementType::Float32, shape, 0, LayoutDescriptor::RowMajor, vec![buffer],
#     None, None, None, None,
# ).unwrap();
// Two rows of wildly different magnitude: exactly what per-channel exists for.
let values = [800.0f32, -400.0, 120.0, 0.004, -0.002, 0.001];
let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

let target = Target::quantization(QuantizationScheme::PerChannelAffine {
    axis: 0,
    symmetric: true,
})
.with_element_type(ElementType::Int8);
let Planned::NeedsSurvey(survey) = plan(&source, &target)? else {
    unreachable!("a derived quantization always surveys")
};
let ready = survey.survey(&[&[&data]])?;

// Two destinations: six int8 quanta, and two float32 scales — one per row.
assert_eq!(ready.destinations(0).len(), 2);
assert_eq!(ready.destinations(0)[0].byte_size, 6);
assert_eq!(ready.destinations(0)[1].byte_size, 8);

let mut quanta = AlignedDestination::for_destination(ready.destinations(0)[0])?;
let mut scales = AlignedDestination::for_destination(ready.destinations(0)[1])?;
let report = ready.run(
    &[&[&data]],
    &mut [&mut [quanta.as_mut_slice(), scales.as_mut_slice()]],
)?;

// A derived scale covers the surveyed range by construction, so nothing clipped.
assert_eq!(report.saturated_elements(), 0);
// Each row against its own scale: the small row survives, where a single tensor-wide
// scale would have quantized all three of its values to zero.
let scale_of_row_1 = f32::from_le_bytes(scales.as_slice()[4..8].try_into().unwrap());
assert!(scale_of_row_1 < 1e-4);
# Ok(())
# }
```

## Why a derived scale cannot clip

ADR-044 § 9's guarantee is that a scale this crate derived never clips the data it was
derived from. "Cannot" is a strong word for floating-point arithmetic, so it is **verified
rather than argued**:

- The scale is rounded **away from zero**, to the nearest value *its stored type* has at or
  above the exact ratio. One rounded an ulp below makes the extreme value divide to just past
  the storage maximum, which rounds outwards and leaves the range — in a scheme derived
  precisely so that nothing would clip. The rounding happens in the stored type because
  stepping a `float32` by one of its ulps says nothing about the `float16` the descriptor
  will carry.
- The scale is **canonicalised**: whatever the caller supplied or the derivation computed is
  encoded into the scheme's own `scale_type_tag` and decoded back before any element is
  quantized. The encoder then divides by exactly the number the buffer publishes, which is
  what a conforming reader will multiply by.
- The zero point is placed from the **quantized** low endpoint, `z = q_min - rne(lo / s)`,
  which makes the low end exact by construction rather than leaving a rounding gap.
- Both endpoints are then quantized **through the run's own arithmetic**, and the scale is
  widened by an ulp until neither leaves the storage range.
- And the whole thing is verified once more after derivation, for every scheme in one place:
  each slot's endpoints are quantized through the run's leaf and reconstructed through the
  specification's own dequantization formula, and the plan is refused unless nothing clips
  and every reconstruction is finite. That check sits *outside* the per-scheme derivations
  deliberately — enforcing a family-wide invariant inside each member is how MXFP came to be
  the member it was not enforced for.

Two degenerate ranges have named answers, because a survey meets both. A **constant**
tensor — every value equal, an all-zero tensor included — makes the exact scale zero, which
`quantization.md` forbids; a positive scale is substituted, and an all-zero tensor then
encodes exactly. A **non-finite** value is refused rather than papered over: no scheme's
storage represents a NaN or an infinity, and a range containing one yields no usable scale
at all.

An asymmetric derivation widens the range to include zero first. That makes the logical
zero exactly representable — which padding, masking and a ReLU's output all depend on — and
collapses the zero-width case to the all-zero tensor alone.

## Supplied parameters clip, and say so

Clipping is not a bug to be prevented. Percentile calibration clips outliers deliberately,
and a tensor that must match another's parameters has no choice about its range. What
ADR-044 § 9 refuses is clipping **nobody can observe**:

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::{
#     buffer_size_bytes, BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape,
#     SyncMode, MIN_BUFFER_ALIGNMENT,
# };
# use hurray_transcode::{
#     plan, AlignedDestination, Parameters, Planned, QuantizationScheme, Target,
# };
# fn main() -> Result<(), hurray_transcode::Error> {
# let shape = Shape::new(vec![6]).unwrap();
# let buffer = BufferHandle::new(
#     buffer_size_bytes(ElementType::Float32, 6), MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu,
#     SyncMode::ProducerSynced,
# ).unwrap();
# let source = TensorDescriptor::new(
#     1, 0, ElementType::Float32, shape, 0, LayoutDescriptor::RowMajor, vec![buffer],
#     None, None, None, None,
# ).unwrap();
// A calibration that deliberately clips to ±1.0, and two outliers past it.
let values = [0.0f32, 0.5, 1.0, 12.0, -9.0, 0.25];
let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

let target = Target::quantization_with_parameters(
    QuantizationScheme::PerTensorAffine { symmetric: true },
    Parameters::Tensor { scale: 1.0 / 127.0, zero_point: 0 },
)
.with_element_type(ElementType::Int8);

let Planned::NeedsSurvey(survey) = plan(&source, &target)? else {
    unreachable!("every quantization surveys for non-finite values")
};
let ready = survey.survey(&[&[&data]])?;
let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
let report = ready.run(&[&[&data]], &mut [&mut [out.as_mut_slice()]])?;

// Two, not three: 1.0 itself maps to exactly 127, which is representation and not
// clipping. A counter that fired on an endpoint hit would grow with how well the range
// fits the data, which is the opposite of the signal this gives.
assert_eq!(report.saturated_elements(), 2);
# Ok(())
# }
```

Supplied parameters are checked against the scheme before any byte moves: the wrong *form*
— affine scales where MXFP wants shared exponents — and the wrong *count* are both plan-time
refusals.

## What it composes with, and what it refuses

A quantization is one pass with everything else this crate does: the layout, the placement,
and a packed destination. `float32` row-major into per-block `uint4` column-major at page
alignment is a single traversal.

What it refuses:

- **A broadcast destination whose collapsed axis selects the scheme's parameters.** A
  collapse writes one storage element for several logical indices, and the survey that makes
  it sound establishes that their source *values* are equal — which for an indexed scheme is
  not enough, since two equal values in different slots need different quanta. Two cases stay
  admissible, because no slot varies in them: a per-channel scheme collapsing some *other*
  axis, and a block scheme whose whole quantized axis is a single block.
- **Supplied parameters the scheme forbids**, at plan time: a zero or non-finite affine
  scale, a negative NF4 magnitude, a zero point outside the storage type's range, a reserved
  `float8_e8m0` byte, and a non-zero zero point on a symmetric scheme, whose descriptor has
  no field to carry one.
- **A range needing a scale the scheme cannot store**, which a `float16` or `bfloat16`
  per-block scale reaches long before `float32` does. Clamping it would be a scale that
  clips, which is the one thing a derived parameter promises not to do. A range no scale can
  *reconstruct* finitely is refused for the same reason — a derived plan does not turn a
  finite source into an infinite logical value, though a supplied scale may. Where the
  bounded search simply ran out of steps, the refusal says so rather than claiming no scale
  exists.
- **A value finite in the source's type and not in `float32`.** The division is `float32`, so
  a `float64` source holding `1e40` has no quantum at all: the survey refuses it exactly as
  it refuses a NaN.
- **Requantization asked for as one conversion** — a quantized source with a quantization
  target. The loss would belong to the path rather than to either representation, and it
  compounds. The route is explicit: dequantize to a float type, then quantize that.
- **A storage type the scheme forbids**, which is each scheme's own § Valid Storage Types.
- **A non-float source.** An integer tensor reaches a quantized one by casting to a float
  type first — see [Casting a Tensor's Element Type](casting-element-types.md).
- **An extension-typed source**, whose values this crate cannot interpret (ADR-044 § 14g).

One thing that is *not* refused, and used to be: a **partial trailing block**. Per-block
affine and NF4 both permit one, and `per-block-affine.md § Partial Trailing Blocks` settles
what it costs — nothing. A block groups logical indices and imposes no storage arrangement
of its own, so every element's address comes from the layout exactly as for an unquantized
tensor, and the scale array simply holds one entry per block, the partial one included.
MXFP permits no partial block and rejects such a descriptor, which is its own validity rule.

## Statistics do not survive

Quantizing is a loss the target representation declares, so the source's statistics section
is **cleared** rather than carried (ADR-044 § 7). A small value rounds to zero and changes
`nnz`; the range and the moments all shift; and `metadata.md` has no encoding for
"approximately". A caller that wants real statistics on the output asks for a survey over
it.

The parameters themselves are never read from that section either, even when the source
declares `VALUE_RANGE_VALID`. `metadata.md` makes every statistic advisory and forbids a
reader from relying on one for correctness — and a scale derived from an understated
`value_abs_max` clips, which is a loss the target does not declare. Trusting the descriptor
here would not be an optimization; it would be a correctness bug with no symptom.

## See also

- [Dequantizing a Tensor](dequantizing-tensors.md) — the direction back, and the one the
  specification states
- [Authoring Quantized Tensors](authoring-quantized-tensors.md) — building such a
  descriptor by hand
- [Converting an Externally Quantized Tensor](converting-external-quantized-tensors.md) —
  foreign parameters, and the zero-point convention that makes them subtle
- [Quantized Inference](quantized-inference.md) — choosing a scheme in the first place
- [Converting a Tensor's Layout](transcoding-layouts.md) — the layout half of the same pass
- `cargo run --example quantization -p hurray-transcode`
