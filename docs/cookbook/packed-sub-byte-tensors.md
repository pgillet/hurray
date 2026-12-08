# Packed Tensors: int4, bool and the 6-bit Floats

A 4-bit quantized weight matrix arrives row-major and the kernel wants it tiled. A boolean
mask comes in column-major and the consumer reads row-major. Both are ordinary layout
conversions, with one difference that runs through everything: an element is **smaller than
a byte**, so moving one is a bit-field edit rather than a copy.

[Converting a Tensor's Layout](transcoding-layouts.md) and
[Tiled, Morton and Hilbert Layouts](tiled-and-space-filling-layouts.md) cover the layouts.
This page covers what packing changes — and, as much, what it does not.

## Where a packed element lives

The format packs elements **LSB-first**: element `e` of a `B`-bit buffer whose element `0`
begins at byte `byte_offset` occupies bits `[8 × byte_offset + e × B, … + B)` of the buffer
read as a bit stream, least significant bit of each byte first.

`PackedField` is that rule, and it is the only place to get it from:

```rust
use hurray_core::{ElementType, PackedField, SubByteWidth};

let int4 = SubByteWidth::of(ElementType::Int4).expect("int4 is packed");

// Element 0 is the low nibble of byte 0, element 1 the high nibble.
let field = PackedField::at_bit(0, int4);
assert_eq!((field.byte(), field.shift(), field.low_mask()), (0, 0, 0x0F));
let field = PackedField::at_bit(4, int4);
assert_eq!((field.byte(), field.shift(), field.low_mask()), (0, 4, 0xF0));

// bool packs eight to a byte; element 11 is bit 3 of byte 1.
let bools = SubByteWidth::of(ElementType::Bool).expect("bool is packed");
let field = PackedField::at_bit(11, bools);
assert_eq!((field.byte(), field.shift()), (1, 3));

// A 6-bit element can straddle two bytes: element 1 is B0[7:6] plus B1[3:0].
let float6 = SubByteWidth::of(ElementType::Float6E2M3).expect("float6 is packed");
let field = PackedField::at_bit(6, float6);
assert_eq!((field.low_bits(), field.high_bits()), (2, 4));
assert_eq!((field.low_mask(), field.high_mask()), (0xC0, 0x0F));
```

The 6-bit types pack four elements into three bytes rather than a whole number per byte, so
their *group* — not the byte — is the unit their storage is measured in:

```rust
use hurray_core::{buffer_size_bytes, ElementType, SubByteWidth};

let int4 = SubByteWidth::new(4).expect("4 is a packed width");
assert_eq!(int4.group(), (2, 1)); // two elements, one byte

let float6 = SubByteWidth::new(6).expect("6 is a packed width");
assert_eq!(float6.group(), (4, 3)); // four elements, three bytes

// So one 6-bit element still costs a whole group, and five cost two.
assert_eq!(buffer_size_bytes(ElementType::Float6E2M3, 1), 3);
assert_eq!(buffer_size_bytes(ElementType::Float6E2M3, 5), 6);
// Seven int4 elements round up to a byte, not to a group of anything larger.
assert_eq!(buffer_size_bytes(ElementType::Int4, 7), 4);
```

## Converting one

The plan / run split is unchanged, and so is everything the plan publishes. A packed
destination's size is the type's own buffer rule, which is where the saving shows up: a
3×4 `int4` tensor is six bytes, not twelve.

```rust
use hurray_core::descriptor::TensorDescriptor;
use hurray_core::{
    buffer_size_bytes, BufferHandle, DeviceTag, ElementType, LayoutDescriptor, PackedField,
    Shape, SubByteWidth, SyncMode, MIN_BUFFER_ALIGNMENT,
};
use hurray_transcode::{plan, AlignedDestination, Planned, Target};

let width = SubByteWidth::of(ElementType::Int4).expect("int4 is packed");

// Twelve int4 elements holding 0..12, row-major, two to a byte.
let bytes = buffer_size_bytes(ElementType::Int4, 12);
assert_eq!(bytes, 6);
let mut data = vec![0u8; bytes as usize];
for e in 0..12u64 {
    let field = PackedField::at_bit(e * 4, width);
    data[field.byte() as usize] |= (e as u8) << field.shift();
}

let handle = BufferHandle::new(
    bytes, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced,
)?;
let source = TensorDescriptor::new(
    1, 0, ElementType::Int4, Shape::new(vec![3, 4])?, 0,
    LayoutDescriptor::RowMajor, vec![handle], None, None, None, None,
)?;

let Planned::Ready(ready) = plan(&source, &Target::layout(LayoutDescriptor::ColMajor))? else {
    panic!("a layout change needs no survey")
};
assert_eq!(ready.destinations(0)[0].byte_size, 6);

let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
let report = ready.run(&[&[&data]], &mut [&mut [out.as_mut_slice()]])?;
assert_eq!(report.elements_written(), 12);

// Column-major: the source's first column, 0, 4, 8, comes first.
let read = |e: u64| {
    let f = PackedField::at_bit(e * 4, width);
    (out.as_slice()[f.byte() as usize] & f.low_mask()) >> f.shift()
};
assert_eq!((read(0), read(1), read(2)), (0, 4, 8));
# Ok::<(), hurray_transcode::Error>(())
```

Every layout the crate converts works the same way — tiled, Morton and Hilbert included,
with the padding those layouts carry — and so do a reversed axis, a materialised broadcast
and a survey-gated collapse. The element type never changes: this is a layout conversion,
and casting between element types is a separate conversion.

## Encodings are moved, not interpreted

A conversion moves each element's **raw bit pattern**. A `float4_e2m1` negative zero
(`0b1000`) stays a negative zero, a 6-bit subnormal stays exactly the pattern it was, and
nothing is canonicalised on the way through — the crate's one rule is that the logical
value is preserved, and for a packed move that means the encoding is preserved bit for bit.

## The tail is cleared; the padding is not

Two kinds of bits in a packed destination belong to no element, and the format treats them
differently.

**The tail** — the bits after the last stored element, up to the end of the buffer — MUST
be zero (`element-types.md`: the high nibble of the final byte of an odd-length 4-bit
buffer, and the unused high bits of a partial 6-bit group). The run clears them:

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::layout::StridedLayout;
# use hurray_core::{
#     buffer_size_bytes, BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape,
#     SyncMode, MIN_BUFFER_ALIGNMENT,
# };
# use hurray_transcode::{plan, AlignedDestination, Planned, Target};
# fn main() -> Result<(), hurray_transcode::Error> {
// Five int4 elements: three bytes, and the final high nibble is nobody's.
let bytes = buffer_size_bytes(ElementType::Int4, 5);
let data = vec![0x21u8, 0x43, 0x05];
let handle = BufferHandle::new(
    bytes, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced,
)?;
let source = TensorDescriptor::new(
    1, 0, ElementType::Int4, Shape::new(vec![5])?, 0,
    LayoutDescriptor::RowMajor, vec![handle], None, None, None, None,
)?;

// Reversing the axis is a real move for a rank-1 tensor.
let reversed = LayoutDescriptor::Strided(StridedLayout::new(vec![-1]));
let Planned::Ready(ready) = plan(&source, &Target::layout(reversed))? else { unreachable!() };
let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
out.as_mut_slice().fill(0xFF);
ready.run(&[&[&data]], &mut [&mut [out.as_mut_slice()]])?;

// 1 2 3 4 5 reversed is 5 4 3 2 1 — and the unused high nibble is zero, not 0xF.
assert_eq!(out.as_slice(), &[0x45, 0x23, 0x01]);
# Ok(())
# }
```

One consequence worth knowing for the 6-bit pair: the group grid is anchored at the
tensor's `byte_offset`, because `element-types.md` puts element `4k` at a group's origin
counted from there. A **reversed** 6-bit tensor therefore needs a base of its own (the
reach below element 0, rounded up to a byte) plus whole groups above it, which can exceed
the contiguous `buffer_size_bytes` — two elements reversed need 4 bytes where two
contiguous need 3. The plan publishes it either way, so allocate what it asks for rather
than computing a size yourself.

**Padding elements** — the boundary tiles of a tiled buffer, the unused cells of a Morton
cube — are left exactly as the caller allocated them, as they are for whole-byte types.
Their values are undefined and a reader MUST NOT address them, so the conversion spends no
time on them. The same goes for the few bits of leading slack below a reversed packed
tensor's first element: a sub-byte `byte_offset` must land on a byte boundary, so a base
whose reach is not a whole number of bytes is rounded up, and the slack that leaves belongs
to no element and is not touched.

## One work item, by design

A packed **destination** is converted as a single work item, whatever its size. What
decides it is the destination alone: a work item has to own the bytes it *writes*, and a
packed source read by several items is no more a conflict than a broadcast source read by
a hundred.

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::{
#     buffer_size_bytes, BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape,
#     SyncMode, MIN_BUFFER_ALIGNMENT,
# };
# use hurray_transcode::{plan, Planned, Target};
# fn main() -> Result<(), hurray_transcode::Error> {
# fn descriptor(elem: ElementType, dims: Vec<u64>, bytes: u64)
#     -> Result<TensorDescriptor, hurray_core::Error> {
#     let handle = BufferHandle::new(
#         bytes, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced,
#     )?;
#     TensorDescriptor::new(
#         1, 0, elem, Shape::new(dims)?, 0, LayoutDescriptor::RowMajor, vec![handle],
#         None, None, None, None,
#     )
# }
let elements = 512 * 1024u64;

let packed = descriptor(ElementType::Int4, vec![512, 1024], buffer_size_bytes(ElementType::Int4, elements))?;
let Planned::Ready(ready) = plan(&packed, &Target::layout(LayoutDescriptor::ColMajor))? else {
    unreachable!()
};
assert_eq!(ready.work_item_count(), 1);

// The same tensor in whole bytes partitions into many: the rule is about packing, not size.
let whole = descriptor(ElementType::Uint8, vec![512, 1024], elements)?;
let Planned::Ready(ready) = plan(&whole, &Target::layout(LayoutDescriptor::ColMajor))? else {
    unreachable!()
};
assert!(ready.work_item_count() > 1);

// And a packed *source* whose destination is whole bytes partitions too — here a cast
// out of float4_e2m1, which no source value can make non-finite, so no survey is needed.
let mxfp4 = descriptor(
    ElementType::Float4E2M1,
    vec![512, 1024],
    buffer_size_bytes(ElementType::Float4E2M1, elements),
)?;
let Planned::Ready(ready) = plan(&mxfp4, &Target::element_type(ElementType::Float32))? else {
    unreachable!()
};
assert!(ready.work_item_count() > 1);
# Ok(())
# }
```

The reason is the ownership unit. Two logically distinct elements can share a byte, so
writing one is a read-modify-write of a byte another element lives in — and the invariant
that makes work items safe to run in parallel is that no two items write the same *byte*.
One item makes that hold with nothing to overlap, and `work_item_count` reports it, so a
caller sees the serial execution rather than discovering it. `run_parallel` still works; it
simply has one item to run. A partition that gives each worker whole destination bytes
needs planned traversal order and is tracked as
[#296](https://github.com/pgillet/hurray/issues/296).

The consequence worth planning around: **a conversion that produces a packed tensor does
not scale across cores**, however large it is. Quantizing a weight matrix to
`float4_e2m1`, or packing one to `int4`, runs on one thread until #296 lands — so a
pipeline that needs the cores should split the tensor itself (shards, or a composite's
members) and convert the pieces independently.

## Reading back without this crate

Nothing above requires `hurray-transcode` to *read* a packed tensor — `PackedField` lives
in `hurray-core`, so a consumer that only unpacks elements needs no conversion machinery:

```rust
use hurray_core::{ElementType, PackedField, SubByteWidth};

let width = SubByteWidth::of(ElementType::Uint2).expect("uint2 is packed");
let buffer = [0b11_10_01_00u8, 0b00_00_00_11];

let value = |e: u64| {
    let f = PackedField::at_bit(e * 2, width);
    (buffer[f.byte() as usize] & f.low_mask()) >> f.shift()
};
assert_eq!((value(0), value(1), value(2), value(3)), (0, 1, 2, 3));
assert_eq!(value(4), 3); // first element of the next byte
```

## See also

- [Converting a Tensor's Layout](transcoding-layouts.md) — the affine family, and the
  plan / survey / run split
- [Tiled, Morton and Hilbert Layouts](tiled-and-space-filling-layouts.md) — the layouts
  that pad, which pack exactly like any other
- [Element Types and Shape](layer-0-element-types-and-shape.md) — every packed type, its
  tag and its encoding
- [Conversion matrix](../impl/transcode-matrix.md) — what converts today, in one table
