# Materialising a Sparse Tensor

A pruned weight matrix arrives as CSR and the kernel that needs it reads dense rows. A
graph pipeline hands you COO and the framework on the other side wants an ordinary
`float32` array. A rank-3 tensor stored as CSF has to be written out in Morton order.

All three ask for the same conversion: a sparse tensor **materialised** into a dense
layout. [`hurray-transcode`](https://docs.rs/hurray-transcode) does it for all four sparse
layouts — COO, CSR, CSC and CSF — into any dense layout, composing with an element cast and
a placement in the same pass.

The direction this page does *not* cover is dense → sparse, which is
[deferred](../impl/transcode-matrix.md): the number of entries a dense tensor would store
is in no descriptor, so that conversion has to count before it can publish a size.

## What a materialisation writes

Two things, and forgetting the second is the usual way to get this wrong:

1. **the stored entries**, each at the coordinate its index structure carries;
2. **the zero every unstored coordinate denotes.**

`memory-layout.md` § Stored Entries and `nnz` states the second: an unstored coordinate's
logical value is zero — the integer `0` where the values are integers, `+0.0` where they
are floating-point, `(+0.0, +0.0)` for a complex element type. So the output is a complete
dense tensor, not a scatter over whatever your allocation happened to hold.

Note what that list does *not* cover. `float8_e8m0` is an exponent-only **scale** type whose
value is `2^(bits - 127)`: it has no zero at all, and the `0x00` a fill would write is a
reserved pattern `element-types.md § Float8 Variants` forbids as a data value. A sparse
tensor of that type is refused rather than materialised into one a conforming reader would
have to reject. An extension type is refused for the neighbouring reason — its zero is not
knowable outside the owner of the type. Moving either between *dense* layouts stays
supported: that writes no value the source did not hold.

```rust
use hurray_core::descriptor::TensorDescriptor;
use hurray_core::layout::CooLayout;
use hurray_core::{
    BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode,
    MIN_BUFFER_ALIGNMENT,
};
use hurray_transcode::{plan, AlignedDestination, Planned, Target};

fn main() -> hurray_transcode::Result<()> {
    // `coo.md § Example`: a 4×4 float32 tensor with three stored entries —
    // (0, 1) = 1.5, (2, 0) = -0.5, (3, 3) = 2.0.
    let values: Vec<u8> = [1.5f32, -0.5, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let indices: Vec<u8> = [0u64, 1, 2, 0, 3, 3].iter().flat_map(|v| v.to_le_bytes()).collect();

    // Buffer 0 is the values, buffer 1 the index tuples: two buffers, as COO requires.
    let buffers = vec![
        BufferHandle::new(
            values.len() as u64, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced,
        )?,
        BufferHandle::new(
            indices.len() as u64, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced,
        )?,
    ];
    let source = TensorDescriptor::new(
        1, 0, ElementType::Float32, Shape::new(vec![4, 4])?, 0,
        LayoutDescriptor::Coo(CooLayout::new(3, true)), buffers,
        None, None, None, None,
    )?;

    // `nnz` is a descriptor field, so the dense size is known before a byte is read.
    let Planned::Ready(ready) = plan(&source, &Target::layout(LayoutDescriptor::RowMajor))?
    else { unreachable!("materialising a sparse tensor needs no survey") };
    assert_eq!(ready.destinations(0)[0].byte_size, 64); // 16 float32

    let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
    let report = ready.run(&[&[&values, &indices]], &mut [&mut [out.as_mut_slice()]])?;

    // Sixteen elements written, not three: the zeros are part of the output.
    assert_eq!(report.elements_written(), 16);
    let dense: Vec<f32> = out
        .as_slice()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(dense[1], 1.5);
    assert_eq!(dense[8], -0.5);
    assert_eq!(dense[15], 2.0);
    assert_eq!(dense.iter().filter(|v| **v == 0.0).count(), 13);
    Ok(())
}
```

`elements_written()` counts the dense elements, each once. It is not the stored-entry
count, and that is the honest number: every one of those elements was written by this run.

## A stored zero is still an entry

Every sparse layout in this format permits a writer to store an entry whose value is zero —
which is what makes append-only assembly and in-place pruning possible — so `nnz` counts
**stored entries** and not non-zero values. A materialisation elides nothing, so such an
entry arrives as itself.

That matters for one value in particular. `+0.0` and `-0.0` are distinct logical values
(`data-model.md` § Logical Value and Logical Equality), and an unstored coordinate denotes
the *positive* one. So a stored `-0.0` has to survive, and a conversion that "dropped the
zeros" would change the tensor:

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::layout::CooLayout;
# use hurray_core::{
#     BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode,
#     MIN_BUFFER_ALIGNMENT,
# };
# use hurray_transcode::{plan, AlignedDestination, Planned, Target};
# fn main() -> hurray_transcode::Result<()> {
// A 2×2 tensor storing -0.0 at [0, 1] and 1.0 at [1, 1].
let values: Vec<u8> = [-0.0f32, 1.0].iter().flat_map(|v| v.to_le_bytes()).collect();
let indices: Vec<u8> = [0u64, 1, 1, 1].iter().flat_map(|v| v.to_le_bytes()).collect();
# let buffers = vec![
#     BufferHandle::new(
#         values.len() as u64, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced,
#     )?,
#     BufferHandle::new(
#         indices.len() as u64, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced,
#     )?,
# ];
# let source = TensorDescriptor::new(
#     1, 0, ElementType::Float32, Shape::new(vec![2, 2])?, 0,
#     LayoutDescriptor::Coo(CooLayout::new(2, true)), buffers,
#     None, None, None, None,
# )?;
# let Planned::Ready(ready) = plan(&source, &Target::layout(LayoutDescriptor::RowMajor))?
# else { unreachable!() };
# let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
# ready.run(&[&[&values, &indices]], &mut [&mut [out.as_mut_slice()]])?;
let dense: Vec<f32> = out
    .as_slice()
    .chunks_exact(4)
    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
    .collect();

// `==` cannot tell the two zeros apart; the sign bit can.
assert!(dense[1].is_sign_negative(), "the stored -0.0 kept its sign");
assert!(dense[0].is_sign_positive(), "an unstored coordinate is +0.0");
# Ok(())
# }
```

## Casting and placing in the same pass

A materialisation composes with everything a dense conversion offers: the target layout,
the element type, the buffer alignment and the tensor's `byte_offset`. One pass does all of
them.

```rust
# use hurray_core::descriptor::TensorDescriptor;
# use hurray_core::layout::CsrLayout;
# use hurray_core::{
#     BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode,
#     MIN_BUFFER_ALIGNMENT,
# };
# use hurray_transcode::{plan, AlignedDestination, Planned, Target};
# fn main() -> hurray_transcode::Result<()> {
// `csr.md § Example`: a 4×5 matrix with five non-zeros. Three buffers — the values, one
// column index per entry, and a row pointer with `nrows + 1` entries.
let values: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 5.0].iter().flat_map(|v| v.to_le_bytes()).collect();
let columns: Vec<u8> = [0u64, 3, 2, 1, 4].iter().flat_map(|v| v.to_le_bytes()).collect();
let row_ptr: Vec<u8> = [0u64, 2, 3, 5, 5].iter().flat_map(|v| v.to_le_bytes()).collect();
# let buffers = [&values, &columns, &row_ptr]
#     .iter()
#     .map(|b| BufferHandle::new(
#         b.len() as u64, MIN_BUFFER_ALIGNMENT, DeviceTag::Cpu, SyncMode::ProducerSynced,
#     ))
#     .collect::<hurray_core::Result<Vec<_>>>()?;
# let source = TensorDescriptor::new(
#     1, 0, ElementType::Float32, Shape::new(vec![4, 5])?, 0,
#     LayoutDescriptor::Csr(CsrLayout::new(5)), buffers,
#     None, None, None, None,
# )?;

// Column-major, widened to float64, on a 4096-byte boundary.
let target = Target::layout(LayoutDescriptor::ColMajor)
    .with_element_type(ElementType::Float64)
    .with_alignment(4096);
let Planned::Ready(ready) = plan(&source, &target)?
else { unreachable!("widening to float64 loses nothing") };

assert_eq!(ready.destinations(0)[0].byte_size, 160); // 20 float64
assert_eq!(ready.destinations(0)[0].alignment, 4096);
# let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
# ready.run(&[&[&values, &columns, &row_ptr]], &mut [&mut [out.as_mut_slice()]])?;
# let dense: Vec<f64> = out
#     .as_slice()
#     .chunks_exact(8)
#     .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
#     .collect();
# assert_eq!(dense[0], 1.0, "[0, 0], the first element of column 0");
# assert_eq!(dense[6], 4.0, "[2, 1]: column-major puts it at 1 * 4 + 2");
# Ok(())
# }
```

A cast whose target cannot hold every value is **survey-gated**, exactly as it is for a
dense source — `float8_e4m3` has no infinity, a narrowing integer cast has a range — and
the survey reads the stored values. The implicit zeros need no gate of their own: zero is
in every integer type's range and is a value of every float type the format has. A refusal
reports the **logical coordinate**, which is the thing you can look up in your own tensor:

```text
cast refused: the data holds an infinity at index [1, 1], which the target element
type cannot represent
```

## The index structures are data

A descriptor can promise how many entries a sparse tensor stores. It cannot promise that
their coordinates are inside the shape, that a pointer array rises, or that a CSF tree
reaches as many leaves as `nnz` claims. Those are **data**, so they are checked as they are
read — and a coordinate is always checked *before* an address is formed from it, which is
what keeps a scatter inside its destination whatever the index buffers hold.

| What is wrong | Refusal |
|---|---|
| a coordinate outside the shape | `SparseCoordinateOutOfBounds` |
| two entries at one coordinate | `DuplicateSparseCoordinate` |
| a COO list claiming `is_sorted` and not being sorted | `SparseEntriesOutOfOrder` |
| a pointer array that does not start at 0, falls, or ends somewhere other than `nnz` | `SparseStructureInvalid` |
| a CSF tree reaching a different number of leaves than `nnz` | `SparseStructureInvalid` |
| an empty CSF tree whose `pos_0` claims children, or whose interior `pos_L[0]` is not 0 | `SparseStructureInvalid` |
| a buffer too small for the entries the descriptor declares | `SourceBufferTooSmall` |

A buffer's **capacity** is not the length of the array stored in it: `csf.md` states array
lengths for an empty tree precisely — `pos_0` is `[0, 0]`, each interior `pos_L` is `[0]` —
and a buffer larger than those entries is carrying alignment or padding slack, which is
legitimate and unexamined. Every entry the length names is read; nothing above it is.

These say the input needs a repair, not that you asked for the wrong target. A run that
hits one has already written the entries before it, so the destination is left
**unspecified but initialised**: do not hand its contents on, and do not read them as
output. The allocation itself stays usable, and so does the plan — repair the input and call
`run` again on the same destinations, with no re-planning and no reallocation
(ADR-044 § 13). The fill writes every element before any entry is scattered, so the second
run's output is byte-identical to one that never failed.

If you need all-or-nothing instead, validate first:

```text
ready.validate_data(&[&[&values, &indices]])?;   // reads the index structures, writes nothing
let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
ready.run(&[&[&values, &indices]], &mut [&mut [out.as_mut_slice()]])?;
```

`validate_data` makes exactly the checks the run makes, so a structure it accepts is one the
run will not refuse — and it touches no destination, so nothing is allocated until the input
is known to be sound. The cost is one pass over the index structures, paid deliberately
rather than charged to every run.

Duplicates are refused whatever the ordering, and what that costs depends on the layout. A
sorted COO list, a CSR row and a CSF parent's siblings each reveal a repeat through the
comparison their own ordering already needs. An **unsorted** COO list reveals nothing by
comparison, so the enumeration remembers: one `uint64` pair per entry, sorted at the end —
`nnz × 16` bytes and an `O(nnz log nnz)` pass, proportional to the entries rather than to
the output.

## What is refused, and why

| Request | Outcome |
|---|---|
| a **sparse** destination (dense → sparse, sparse → sparse) | deferred — the stored-entry count is in no descriptor, so the conversion must count first |
| a **quantized** sparse tensor | deferred — a scheme's parameters are selected by the logical coordinate, and a sparse layout keeps coordinates in its index structures rather than in storage order |
| a `float8_e8m0` sparse tensor | refused — that type has no zero, and the `0x00` a fill would write is a pattern no conforming reader may accept as data |
| an **extension**-typed sparse tensor | refused — a materialisation has to write the zero an unstored coordinate denotes, and nothing outside a private type's owner knows what its zero is |
| a **broadcast** destination (a zero stride) | deferred — what makes a collapse value-preserving is a survey over the repeated values, and for a sparse source that question is about the implicit zeros as much as about the entries |
| a destination whose strides map two coordinates to one element | refused permanently — `AliasingTarget`, the same refusal a dense source gets |

## One work item

`work_item_count()` is always 1 for a materialisation, whatever the tensor's size, and
`run_parallel` therefore has nothing to fan out. The reason is in the shape of a scatter:
its addresses are chosen by its data, so no partition of the entries bounds the destination
bytes a worker might touch, and two workers could land in one byte. Bucketing the entries
by output region first is a sort — the machinery the sparse → sparse pass needs anyway.

## See also

- [Converting a Tensor's Layout](transcoding-layouts.md) — the dense families, and the
  plan/run split in general
- [Casting a Tensor's Element Type](casting-element-types.md) — the cast this composes with
- [Multi-Buffer Tensors](multi-buffer-tensors.md) — how a sparse descriptor's buffer table
  is built and read
- [Conversion matrix](../impl/transcode-matrix.md) — which conversions this version performs
