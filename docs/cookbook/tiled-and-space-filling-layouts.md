# Tiled, Morton and Hilbert Layouts

A GEMM kernel wants its weights in 32×32 tiles. A convolution wants its channels blocked
sixteen at a time. A volumetric sampler wants neighbouring voxels to be neighbours in
memory. None of those is a different tensor — each is the same logical tensor in a layout
whose addressing is not a stride vector.

[Converting a Tensor's Layout](transcoding-layouts.md) covers the affine family —
row-major, column-major, strided — where an element's offset is `Σ index[k] × stride[k]`.
This page covers the three that have no such form, and the one property that sets them
apart: they **pad**.

## One engine, three ways to address

The conversion is the same loop whichever layout is at either end. What differs is how an
index becomes an offset:

| Layout | Offset of `index` | Form |
|---|---|---|
| row-major, column-major, strided | `Σ index[k] × stride[k]` | affine |
| **tiled** | `Σ f_k(index[k])`, where `f_k` folds in the tile index | separable |
| **Morton** | `Σ f_k(index[k])`, where `f_k` spreads the bits of one dimension | separable |
| **Hilbert** | one transform over the whole index | neither |

Tiled and Morton are *separable*: each axis still contributes independently, just not
linearly. `tiled.md § Element Address` derives the tile index `floor(i_k / tile_shape[k])`
and the intra-tile index `i_k mod tile_shape[k]` from `i_k` alone, and Morton gives each
dimension a disjoint set of code bits — so the interleaved code is a sum. Hilbert is the
exception: Skilling's transform XORs the coordinates against each other, so no per-axis
contribution exists and the whole index goes in at once.

You do not have to care which one you are using. `LayoutDescriptor::separable_axis_offsets`
reports the per-axis tables for any layout that has them, and the conversion picks its own
path:

```rust
use hurray_core::layout::{LayoutDescriptor, MortonLayout, TiledLayout};
use hurray_core::Shape;

let shape = Shape::new(vec![6, 8])?;

// The tiled layout from `tiled.md § Example`: 2×4 tiles, row-major inside and out.
let tiled = LayoutDescriptor::Tiled(Box::new(
    TiledLayout::new(vec![2, 4], 0x01, 0x01, None, None, None)?,
));

// Element [3, 5] sits at offset 29 — and the per-axis tables sum to it.
let tables = tiled.separable_axis_offsets(&shape)?.expect("tiled is separable");
assert_eq!(tables[0][3] + tables[1][5], 29);

// Morton: dimension 0 owns the even code bits, dimension 1 the odd ones.
let morton = LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2]).unwrap());
let shape = Shape::new(vec![4, 4])?;
let tables = morton.separable_axis_offsets(&shape)?.expect("Morton is separable");
assert_eq!(tables[0], vec![0, 1, 4, 5]);
assert_eq!(tables[1], vec![0, 2, 8, 10]);

// Hilbert has no table at all.
# use hurray_core::layout::HilbertLayout;
let hilbert = LayoutDescriptor::Hilbert(HilbertLayout::new(2, 2)?);
assert_eq!(hilbert.separable_axis_offsets(&shape)?, None);
# Ok::<(), hurray_core::Error>(())
```

## Tiling a matrix

A 6×8 tensor in 2×4 tiles. The conversion is the same two steps as any other: plan, then
run.

```rust
use hurray_core::descriptor::TensorDescriptor;
use hurray_core::layout::TiledLayout;
use hurray_core::{
    BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode,
    MIN_BUFFER_ALIGNMENT,
};
use hurray_transcode::{plan, AlignedDestination, Planned, Target};

let data: Vec<u8> = (0u8..48).collect();
let handle = BufferHandle::new(
    48, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced,
)?;
let source = TensorDescriptor::new(
    1, 0, ElementType::Uint8, Shape::new(vec![6, 8])?, 0,
    LayoutDescriptor::RowMajor, vec![handle], None, None, None, None,
)?;

let tiled = LayoutDescriptor::Tiled(Box::new(
    TiledLayout::new(vec![2, 4], 0x01, 0x01, None, None, None)?,
));
let Planned::Ready(ready) = plan(&source, &Target::layout(tiled))? else {
    panic!("a dense target needs no survey")
};

let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
ready.run(&[&[&data]], &mut [&mut [out.as_mut_slice()]])?;

// The first tile holds the top-left 2×4 block: row 0 then row 1 of the source.
assert_eq!(&out.as_slice()[..8], &[0, 1, 2, 3, 8, 9, 10, 11]);
// The spec's own worked example: element [3, 5] lands at offset 29.
assert_eq!(out.as_slice()[29], 3 * 8 + 5);
# Ok::<(), hurray_transcode::Error>(())
```

### Blocking is tiling

`NCHW → NCHWc16` — the channel-blocked layout inference runtimes want — is a tiled layout
with one tile per sixteen channels. Note what does **not** change: the shape stays
`[N, C, H, W]`, because blocking rearranges storage and not the index space. A target names
a representation, never a shape.

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::layout::TiledLayout;
# use hurray_core::{
#     BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode,
#     MIN_BUFFER_ALIGNMENT,
# };
# use hurray_transcode::{plan, Planned, Target};
# fn main() -> Result<(), hurray_transcode::Error> {
let shape = Shape::new(vec![2, 32, 3, 3])?;
let handle = BufferHandle::new(
    576, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced,
)?;
let source = TensorDescriptor::new(
    1, 0, ElementType::Uint8, shape, 0, LayoutDescriptor::RowMajor, vec![handle],
    None, None, None, None,
)?;

// One tile per 16 channels: tile_shape [1, 16, 1, 1].
let blocked = LayoutDescriptor::Tiled(Box::new(
    TiledLayout::new(vec![1, 16, 1, 1], 0x01, 0x01, None, None, None)?,
));
let Planned::Ready(ready) = plan(&source, &Target::layout(blocked))? else {
    panic!("a dense target needs no survey")
};

// 32 channels divide evenly into blocks of 16, so nothing is padded.
assert_eq!(ready.destinations(0)[0].byte_size, 576);
// And the logical tensor is untouched: same shape, same element type.
assert_eq!(ready.outputs()[0].shape.dims(), &[2, 32, 3, 3]);
# Ok(())
# }
```

## Padding is the new part

A tiled buffer holds **whole tiles**, including the partial ones at a boundary
(`tiled.md § Boundary Padding`), and a Morton buffer holds the whole `2^Σ morton_bits`
cube (`morton.md § Buffer Size`). So the destination is larger than the tensor, and the
plan is where you find out — before you allocate anything.

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::layout::{MortonLayout, TiledLayout};
# use hurray_core::{
#     BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode,
#     MIN_BUFFER_ALIGNMENT,
# };
# use hurray_transcode::{plan, AlignedDestination, Planned, Target};
# fn main() -> Result<(), hurray_transcode::Error> {
# fn descriptor(dims: Vec<u64>, bytes: u64) -> Result<TensorDescriptor, hurray_core::Error> {
#     let handle = BufferHandle::new(
#         bytes, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced,
#     )?;
#     TensorDescriptor::new(
#         1, 0, ElementType::Uint8, Shape::new(dims)?, 0, LayoutDescriptor::RowMajor,
#         vec![handle], None, None, None, None,
#     )
# }
// 25 elements, tiled 2×2: a 3×3 grid of 4-element tiles is 36 bytes.
let source = descriptor(vec![5, 5], 25)?;
let tiled = LayoutDescriptor::Tiled(Box::new(
    TiledLayout::new(vec![2, 2], 0x01, 0x01, None, None, None)?,
));
let Planned::Ready(ready) = plan(&source, &Target::layout(tiled))? else { unreachable!() };
assert_eq!(ready.destinations(0)[0].byte_size, 36);

// 9 elements in a Morton cube of 2^(2+2): 16 bytes.
let source = descriptor(vec![3, 3], 9)?;
let morton = LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2]).unwrap());
let Planned::Ready(ready) = plan(&source, &Target::layout(morton))? else { unreachable!() };
assert_eq!(ready.destinations(0)[0].byte_size, 16);

// The padding is **not written**. The specification leaves its value undefined and
// forbids a reader from addressing it, so the conversion spends no time on it — a caller
// who wants it zeroed allocates a zeroed buffer.
let data: Vec<u8> = (1u8..=9).collect();
let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
out.as_mut_slice().fill(0xEE);
ready.run(&[&[&data]], &mut [&mut [out.as_mut_slice()]])?;
assert_eq!(out.as_slice()[15], 0xEE); // index [3, 3] does not exist in a 3×3 tensor
# Ok(())
# }
```

The same fact in reverse: a tiled *source* must declare a buffer big enough for its tiles.
A descriptor claiming 25 bytes for a 2×2-tiled 5×5 tensor is refused at plan time, because
the layout it declares addresses 36.

## Locality curves

Morton and Hilbert both linearise a multi-dimensional neighbourhood, and the trade is
stated in `hilbert.md § Description`: Morton is cheaper to compute and jumps at quadrant
boundaries; Hilbert never jumps — consecutive indices are always adjacent in index space —
and costs more per element.

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::layout::HilbertLayout;
# use hurray_core::{
#     BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode,
#     MIN_BUFFER_ALIGNMENT,
# };
# use hurray_transcode::{plan, AlignedDestination, Planned, Target};
# fn main() -> Result<(), hurray_transcode::Error> {
let data: Vec<u8> = (0u8..16).collect();
let handle = BufferHandle::new(
    16, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced,
)?;
let source = TensorDescriptor::new(
    1, 0, ElementType::Uint8, Shape::new(vec![4, 4])?, 0, LayoutDescriptor::RowMajor,
    vec![handle], None, None, None, None,
)?;

// A 4×4 Hilbert curve: order 2, rank 2. Every dimension MUST equal 2^order.
let hilbert = LayoutDescriptor::Hilbert(HilbertLayout::new(2, 2)?);
let Planned::Ready(ready) = plan(&source, &Target::layout(hilbert))? else { unreachable!() };
let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
ready.run(&[&[&data]], &mut [&mut [out.as_mut_slice()]])?;

// `hilbert.md § Conformance Check`: indices 0..4 of the curve are [0,0], [1,0], [1,1],
// [0,1] — one 2×2 quadrant, visited without a jump. Row-major value at [i, j] is i*4 + j.
assert_eq!(&out.as_slice()[..4], &[0, 4, 5, 1]);
# Ok(())
# }
```

Hilbert's constraints are strict and checked when the descriptor is built: every dimension
must equal `2^hilbert_order`, and the rank must be at least 2. A tensor that is not a cube
of a power of two cannot use it — tile it, or use Morton.

## Recursive tiling

Hierarchical blocking — 128×128 L2 tiles subdivided into 32×32 L1 tiles — is a tiled
layout whose inner layout is itself tiled (`inner_layout = 0x04`).

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::layout::TiledLayout;
# use hurray_core::{
#     BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode,
#     MIN_BUFFER_ALIGNMENT,
# };
# use hurray_transcode::{plan, AlignedDestination, Planned, Target};
# fn main() -> Result<(), hurray_transcode::Error> {
let data: Vec<u8> = (0u8..64).collect();
let handle = BufferHandle::new(
    64, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced,
)?;
let source = TensorDescriptor::new(
    1, 0, ElementType::Uint8, Shape::new(vec![8, 8])?, 0, LayoutDescriptor::RowMajor,
    vec![handle], None, None, None, None,
)?;

// 4×4 tiles, each subdivided into 2×2 tiles.
let recursive = LayoutDescriptor::Tiled(Box::new(TiledLayout::new(
    vec![4, 4], 0x01, 0x04, None, None,
    Some(Box::new(TiledLayout::new(vec![2, 2], 0x01, 0x01, None, None, None)?)),
)?));
let Planned::Ready(ready) = plan(&source, &Target::layout(recursive))? else { unreachable!() };
let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
ready.run(&[&[&data]], &mut [&mut [out.as_mut_slice()]])?;

// The first L1 tile of the first L2 tile is the top-left 2×2 block.
assert_eq!(&out.as_slice()[..4], &[0, 1, 8, 9]);
# Ok(())
# }
```

The inner tile shape must **divide** the outer one, as 2 divides 4 here. It is not a
stylistic rule: when it does not divide, the nested tiling pads inside the tile, so the
tile needs more than `product(tile_shape)` elements — and `§ Boundary Padding`'s formula,
which lays tiles down in slots of exactly that size, would make consecutive tiles overlap.
A conversion into such a layout is refused rather than guessed at.

## What is refused, and why

Three of these layouts' variants are refused, and in every case the reason is that the
specification does not determine the buffer's size:

| Request | Why |
|---|---|
| A tiled layout with `outer_layout = 0x03` (strided tile grid) | The outer strides are arbitrary `int64` in tile units, so tiles may be spaced apart or overlap; `§ Boundary Padding`'s `total_tiles × tile_elements` no longer describes the buffer |
| A tiled layout with `inner_layout = 0x03` (strided inside the tile) | The intra-tile strides may reach past the tile's own slot |
| A recursive tiling whose tile shape does not divide its parent's | The nested level pads inside the tile, so consecutive tiles would overlap |
| A Morton layout whose `morton_bits` are not all equal | `morton.md` states two sizes that disagree — see below |

The Morton case is the sharpest of the four, because it is not only about size.
§ Morton Index Computation places bit `b` of dimension `d` at code bit `b × rank + d`, and
**skips** a dimension that has run out of bits without reusing the positions it would have
occupied. With equal bit counts nothing is skipped: the codes fill `0 ..= 2^Σ bits - 1`
and § Buffer Size is exactly right. With unequal counts the code has holes — over
`morton_bits = [2, 3]`, index `[3, 6]` encodes to 45, where § Buffer Size allows 32
elements, and the non-normative "under 2× padding" bound is violated too (bits `[1, 5]`
reach a factor above 10). So the two size statements describe a *dense* code while the
index formula produces a sparse one, and the readings disagree about where an element
**lives**. Choosing one would silently mis-order data for a peer that chose the other, so
this crate chooses neither until the specification settles it.

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::layout::MortonLayout;
# use hurray_core::{
#     BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode,
#     MIN_BUFFER_ALIGNMENT,
# };
# use hurray_transcode::{plan, Error, Target};
# fn main() -> Result<(), hurray_core::Error> {
# let handle = BufferHandle::new(
#     28, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced,
# )?;
# let source = TensorDescriptor::new(
#     1, 0, ElementType::Uint8, Shape::new(vec![4, 7])?, 0, LayoutDescriptor::RowMajor,
#     vec![handle], None, None, None, None,
# )?;
let unequal = LayoutDescriptor::Morton(MortonLayout::new(vec![2, 3]).unwrap());
let err = plan(&source, &Target::layout(unequal)).unwrap_err();
assert!(matches!(err, Error::UnsupportedConversion { .. }));
# Ok(())
# }
```

## What each one costs

Measured on one host, for a 4 MiB `uint8` tensor of shape `[2048, 2048]`, converting out of
row-major. Absolute numbers are machine-specific; the **ratios** are the useful part, and
they follow from how each layout addresses rather than from this implementation.

| Target | Throughput | Planning |
|---|---|---|
| strided, padded rows (whole rows copied) | ~25 GB/s | <1 µs |
| tiled `[1, 2048]` (one tile per row) | ~1.5 GB/s | ~37 µs |
| tiled `[32, 32]` | ~0.8 GB/s | ~37 µs |
| column-major (element by element) | ~140 MB/s | <1 µs |
| Morton | ~90 MB/s | ~59 µs |
| Hilbert | ~8 MB/s | <1 µs |

Three things worth taking from it:

- **Contiguity is worth two orders of magnitude.** A conversion that can copy whole runs
  moves bytes at memcpy speed; one that moves single elements does not. A tiled target is
  in between because a tile *row* is contiguous — which is why `[1, 2048]` tiles beat
  `[32, 32]` tiles, and why both beat column-major.
- **Hilbert is the expensive one**, as `hilbert.md § Description` says it would be:
  Skilling's transform runs `rank × order` iterations per element and has no run to batch,
  so it is roughly an order of magnitude below Morton. Choose it for the locality it buys a
  *reader*, not for conversion throughput.
- **Planning is not free for the separable layouts.** It builds one offset table per axis —
  `Σ shape[k]` entries, not one per element — so it scales with the perimeter of the tensor
  rather than its volume. Hilbert plans in under a microsecond precisely because it has no
  table to build.

## The invariant to hold on to

A conversion into any of these layouts writes **each addressed byte exactly once**, and
writes no padding byte at all. That is what makes the work items safe to run in parallel,
and for these layouts it rests on the address function being injective — tiles partition
the index space, Morton's per-dimension bit sets are disjoint, and the Hilbert curve is a
bijection — rather than on the stride predicate the affine family uses.

A round trip is the practical check, and it holds for every pair:
`row-major → tiled → row-major` returns the tensor you started with, and so does
`tiled → Morton → tiled`.

## See also

- [Converting a Tensor's Layout](transcoding-layouts.md) — the affine family, the plan /
  survey / run split, and the aliasing-target refusal
- [Layout Descriptors](layer-3-layout-descriptors.md) — building these descriptors and what
  each field means
- [Conversion matrix](../impl/transcode-matrix.md) — what converts today, in one table
