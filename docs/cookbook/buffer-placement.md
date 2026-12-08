# Buffer Alignment and Placement

A consumer wants page-aligned memory because it is about to hand the buffer to a GPU. A
producer wants three tensors in one allocation, each at its own offset. A tensor arrives
sitting 128 bytes into someone else's buffer and the next stage wants it at the start of
its own.

None of these changes how the tensor is addressed — same layout, same element type, every
element at the same position with the same encoding. What changes is **where the buffer
lives and where the tensor sits in it**, and that is a conversion in its own right:
`alignment` and `byte_offset` are descriptor fields like any other, and two descriptors of
one logical value may differ in them (ADR-044 § 14e).

[Converting a Tensor's Layout](transcoding-layouts.md) covers the layout half. A target can
ask for either, or both:

```rust
use hurray_core::{LayoutDescriptor, PAGE_ALIGNMENT};
use hurray_transcode::Target;

// Re-placement alone — the layout is not restated, so it cannot be restated wrongly.
let page = Target::alignment(PAGE_ALIGNMENT);
assert_eq!(page.requested_layout(), None);

// Or together with a layout change, in any order.
let both = Target::layout(LayoutDescriptor::ColMajor)
    .with_alignment(PAGE_ALIGNMENT)
    .with_byte_offset(64);
assert_eq!(both.requested_byte_offset(), Some(64));
```

Every field of a `Target` is optional, and what an absent one means is **not uniform**:

| Absent field | What the plan uses |
|---|---|
| `layout` | the source's layout |
| `element_type` | the source's element type — see [Casting a Tensor's Element Type](casting-element-types.md) |
| `alignment` | the source buffer's declared alignment |
| `byte_offset` | **the plan's own choice** — see [Where the tensor starts](#where-the-tensor-starts) |

A layout and an alignment are declarations a conversion carries across unchanged. A
`byte_offset` is a position in a buffer that may not exist yet, so there is nothing to
carry.

## Alignment is a lower bound

A plan reads descriptors, never addresses, so the only question it can answer is whether
the source buffer's **declared** alignment already meets the request. When it does, there
is nothing to do: the output buffer *is* the input's, published as an
alias, and the run moves no byte.

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::{
#     BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode,
#     MIN_BUFFER_ALIGNMENT, PAGE_ALIGNMENT,
# };
# use hurray_transcode::{plan, BufferPlan, Planned, Target};
# fn main() -> Result<(), hurray_transcode::Error> {
// A 3×4 uint8 tensor whose buffer declares page alignment.
let handle = BufferHandle::new(12, PAGE_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced)?;
let source = TensorDescriptor::new(
    1, 0, ElementType::Uint8, Shape::new(vec![3, 4])?, 0, LayoutDescriptor::RowMajor,
    vec![handle], None, None, None, None,
)?;

let Planned::Ready(ready) = plan(&source, &Target::alignment(MIN_BUFFER_ALIGNMENT))? else {
    unreachable!("a re-placement never needs a survey")
};
assert_eq!(ready.buffer_plans(0), &[BufferPlan::Alias { input: 0, buffer: 0 }]);
assert_eq!(ready.work_item_count(), 0);

// The output declares 4096, not the 64 that was asked for: an alias is that very buffer,
// and the stronger declaration satisfies the weaker request.
assert_eq!(ready.outputs()[0].buffers[0].alignment(), PAGE_ALIGNMENT);
# Ok(())
# }
```

The other direction is a copy, and it is a copy even if the source's memory *happens* to be
page-aligned: a 64-byte declaration is all the plan can see, and a consumer relying on the
output's declaration has to be right. The remedy for a buffer whose handle understates it
is to declare it accurately.

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::{
#     BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode,
#     MIN_BUFFER_ALIGNMENT, PAGE_ALIGNMENT,
# };
# use hurray_transcode::{plan, AlignedDestination, BufferPlan, Planned, Target};
# fn main() -> Result<(), hurray_transcode::Error> {
# let handle = BufferHandle::new(12, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced)?;
# let source = TensorDescriptor::new(
#     1, 0, ElementType::Uint8, Shape::new(vec![3, 4])?, 0, LayoutDescriptor::RowMajor,
#     vec![handle], None, None, None, None,
# )?;
let data: Vec<u8> = (0..12).collect();

let Planned::Ready(ready) = plan(&source, &Target::alignment(PAGE_ALIGNMENT))? else {
    unreachable!()
};
assert_eq!(
    ready.buffer_plans(0),
    &[BufferPlan::Produce { byte_size: 12, alignment: PAGE_ALIGNMENT }],
);

let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
ready.run(&[&[&data]], &mut [&mut [out.as_mut_slice()]])?;
assert_eq!(out.as_slice(), &data[..]);           // the same bytes
assert_eq!(out.as_slice().as_ptr() as usize % 4096, 0); // at a new address
# Ok(())
# }
```

A run **refuses** a destination whose base address does not meet the alignment the plan
published (`Error::DestinationMisaligned`), which is why
`AlignedDestination::for_destination` exists: a `Vec<u8>` is aligned for `u8` and nothing
more.

One distinction to keep: `buffer-protocol.md § Minimum Alignment` aligns a buffer's **base
address**, and element `[0, …, 0]` sits `byte_offset` bytes above that base. So
`Target::alignment(4096).with_byte_offset(64)` gives a page-aligned *buffer* whose first
element is 64 bytes into it — if what you are about to hand a GPU or an RDMA API is the
*element* pointer, ask for an offset of 0, or a multiple of the alignment. The format has
no field for aligning the data rather than the buffer, so this is a property of the
request, not something a descriptor can state.

## Where the tensor starts

`byte_offset` is the distance from the start of buffer 0 to element `[0, …, 0]`. Asking for
one places the tensor there; asking for 0 rebases it to the start of its buffer.

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::{
#     BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode,
#     MIN_BUFFER_ALIGNMENT,
# };
# use hurray_transcode::{plan, AlignedDestination, Planned, Target};
# fn main() -> Result<(), hurray_transcode::Error> {
// The tensor sits 128 bytes into a 140-byte buffer.
let mut buffer = vec![0xAA; 128];
buffer.extend(0u8..12);
let handle = BufferHandle::new(140, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced)?;
let source = TensorDescriptor::new(
    1, 0, ElementType::Uint8, Shape::new(vec![3, 4])?, 128, LayoutDescriptor::RowMajor,
    vec![handle], None, None, None, None,
)?;

let Planned::Ready(ready) = plan(&source, &Target::byte_offset(0))? else { unreachable!() };
assert_eq!(ready.destinations(0)[0].byte_size, 12); // the slack is gone
assert_eq!(ready.outputs()[0].byte_offset, 0);

let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
ready.run(&[&[&buffer]], &mut [&mut [out.as_mut_slice()]])?;
assert_eq!(out.as_slice(), &(0u8..12).collect::<Vec<_>>()[..]);
# Ok(())
# }
```

Without a requested offset the plan places the tensor itself: at the source's own offset
when the output aliases its buffer, and otherwise at the **lowest offset the layout
permits** — 0 for every ordinary layout, and higher only when a negative stride puts
element `[0, …, 0]` above the tensor's lowest address. So a copy made for some other reason
does not carry the source's slack along with it; a caller that wants the offset preserved
asks for it with `.with_byte_offset(…)`.

An offset the layout cannot sit at is refused at plan time, before anything is allocated:

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::layout::StridedLayout;
# use hurray_core::{
#     BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode,
#     MIN_BUFFER_ALIGNMENT,
# };
# use hurray_transcode::{plan, Error, Target};
# fn main() -> Result<(), hurray_transcode::Error> {
// Strides [-4, 1] reverse the rows, so element [0, 0] is eight bytes *above* the
// tensor's lowest address: there is no way to put it at offset 0.
let handle = BufferHandle::new(20, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced)?;
let reversed = TensorDescriptor::new(
    1, 0, ElementType::Uint8, Shape::new(vec![3, 4])?, 8,
    LayoutDescriptor::Strided(StridedLayout::new(vec![-4, 1])),
    vec![handle], None, None, None, None,
)?;

assert!(matches!(
    plan(&reversed, &Target::byte_offset(0)),
    Err(Error::LayoutReachesBelowBuffer { byte_offset: 0, below: -8 }),
));
// Eight is the lowest offset that layout fits above.
assert!(plan(&reversed, &Target::byte_offset(8)).is_ok());
# Ok(())
# }
```

An alignment no conforming buffer could declare is refused the same way: not a power of
two, or below the 64-byte minimum `buffer-protocol.md § Minimum Alignment` puts under every
non-empty buffer. A request becomes the output's own declaration, so it is checked as one —
including when the plan would have answered it by aliasing.

## Packing several tensors into one buffer

A plan refuses a destination *shorter* than it published, never a longer one. So several
conversions, each planned at its own offset, can be run into one allocation:

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::{
#     BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode,
#     MIN_BUFFER_ALIGNMENT, PAGE_ALIGNMENT,
# };
# use hurray_transcode::{plan, AlignedDestination, Planned, Target};
# fn main() -> Result<(), hurray_transcode::Error> {
# let mut data = vec![0xAA; 128];
# data.extend(0u8..12);
# let handle = BufferHandle::new(140, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced)?;
# let source = TensorDescriptor::new(
#     1, 0, ElementType::Uint8, Shape::new(vec![3, 4])?, 128, LayoutDescriptor::RowMajor,
#     vec![handle], None, None, None, None,
# )?;
// The tensor from above, which sits at offset 128, written twice into one buffer:
// row-major at offset 0, column-major at offset 64.
let Planned::Ready(first) = plan(&source, &Target::byte_offset(0))? else { unreachable!() };
let Planned::Ready(second) =
    plan(&source, &Target::byte_offset(64).with_layout(LayoutDescriptor::ColMajor))?
else { unreachable!() };

let mut shared = AlignedDestination::zeroed(second.destinations(0)[0].byte_size, PAGE_ALIGNMENT)?;
shared.as_mut_slice().fill(0xEE); // a sentinel, to see what is written
first.run(&[&[&data]], &mut [&mut [shared.as_mut_slice()]])?;
second.run(&[&[&data]], &mut [&mut [shared.as_mut_slice()]])?;

assert_eq!(&shared.as_slice()[..12], &(0u8..12).collect::<Vec<_>>()[..]);
assert_eq!(&shared.as_slice()[64..76], &[0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]);
// The gap belongs to no element, and the run leaves it exactly as allocated.
assert!(shared.as_slice()[12..64].iter().all(|&b| b == 0xEE));
# Ok(())
# }
```

Each output descriptor names its own `byte_offset`, so the result is two self-describing
tensors sharing one buffer — which is what a file writer or a staging allocator wants.

A plan knows one conversion, though, so three things here are the caller's and not the
plan's:

- **Disjointness.** Neither plan knows about the other, and neither refuses an offset that
  puts its tensor on top of the other's. Each published `byte_size` is the extent of *that*
  tensor measured from the start of the buffer — 12 for the first, 76 for the second — so
  it is the caller's arithmetic that keeps the regions apart.
- **Materialisation.** A request the source already satisfies is answered by an alias,
  which writes nothing. `Target::byte_offset(0)` on a tensor *already* at offset 0 is
  exactly that case, so it will not copy the tensor into the shared allocation: check
  `buffer_plans` for a `Produce` rather than assuming the bytes arrive. There is no way to
  demand a copy of a conversion that needs none — tracked as
  [#306](https://github.com/pgillet/hurray/issues/306).
- **The published handles.** Each output's buffer handle is sized for its own tensor's
  extent from the start of the buffer: the first declares 12 bytes and the second 76. Only
  the topmost tensor's coincides with the allocation, and only because the allocation here
  is exactly its extent — no handle is *guaranteed* to describe the shared buffer, and the
  first plainly does not. Publishing the shared buffer as one buffer means rebuilding each
  descriptor with a handle of the allocation's real size; publishing each tensor on its own
  — to a file, or down a stream — uses the handles as they stand, since each is a truthful
  description of the bytes that tensor occupies.

What this does **not** do is shift a tensor within one buffer: a run takes its input as
`&[u8]` and its destination as `&mut [u8]`, and those may not be the same memory. An
in-place shift is a different operation, and not one this crate performs.

## What placement leaves alone

- **Every element.** Re-placement is exact: each element keeps its position in the layout
  and its exact encoding, and the element type, the layout and the statistics section are
  carried through unchanged (ADR-044 § 7).
- **Not every byte, though.** A destination's bytes that belong to no element are not
  carried across. The unused tail bits of a packed tensor's final group are **cleared**
  rather than copied, as `element-types.md` requires, and a padded layout's padding keeps
  whatever the caller allocated. A tensor filling whole bytes and whole packing groups in
  an unpadded layout *is* byte-identical after a re-placement — but a conversion is not the
  way to reproduce a buffer's checksum.
- **A packed element's bit position.** `metadata.md § byte_offset` puts element
  `[0, …, 0]` at bit 0 of the byte the offset names, and a `byte_offset` is a whole number
  of bytes, so moving an `int4` or `float6` tensor to another offset carries its packed
  bytes across unchanged, tail excepted (see
  [Packed Tensors](packed-sub-byte-tensors.md)).
- **The cost, where the copy is contiguous.** A re-placement that keeps a dense unpadded
  layout runs at roughly the speed of one `memcpy` of the same bytes — 0.24 ms against
  0.22 ms for 4 MiB on the author's machine, where the transpose of the same tensor is
  37 ms. That is a property of *that* pair, not of placement in general: re-placing a
  reversed, padded or tiled tensor walks the same per-run engine as any other conversion of
  that layout, and the plan is what to ask for the size, never an assumption about the
  speed.
- **The device.** Moving a buffer between host and device memory, or into pinned host
  memory, is staging rather than placement: it changes `device_tag` or `memory_class`, and
  it is not implemented yet (ADR-044 § 11).
