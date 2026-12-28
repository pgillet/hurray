# What a Descriptor Promises Its Consumer

A descriptor is not a description of bytes that exist. It is a **promise about bytes a
consumer is about to read**: this layout, this many buffers, each sized as the layout
requires. A
consumer that believes the promise indexes buffer 2 for a CSR `row_ptr` without checking
that buffer 2 was delivered, because the spec told it the promise holds.

So every rule below has the same shape. A descriptor that breaks it still encodes
cleanly, still decodes cleanly, and hands the consumer an out-of-bounds read. Validation
at construction is the only place the lie can be caught, because afterwards it is
indistinguishable from the truth.

**Where the rules live.** The sizes a layout's parameters imply are computed in
`hurray-core` — `LayoutDescriptor::buffer_minimums` — and enforced by
`TensorDescriptor::new` and by `decode`, so every consumer gets the same answer whatever
language it arrives in. They used to live in the Python bindings alone, which meant the
Rust API accepted descriptors the binding rejected (issue #349). The binding still owns the
*messages*: it is the seam that knows what the caller passed, so it can name `aux_buffers`
and tell you what to do about it.

## The buffer table holds what the layout names

Each layout states how many buffer-table entries it occupies: one for the dense and
space-filling layouts, two for COO, three for CSR, CSC and block-paged, `2·rank+1` for
CSF. `hurray-core` rejects a table shorter than that — at construction and on the wire,
which is the same seam.

<div class="lang-tabs">

```rust
use hurray_core::descriptor::TensorDescriptor;
use hurray_core::layout::{CsrLayout, LayoutDescriptor};
use hurray_core::{
    BufferHandle, DeviceTag, ElementType, Error, Shape, SyncMode, MIN_BUFFER_ALIGNMENT,
};

fn main() {
    let buffer = || {
        BufferHandle::new(
            64,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .expect("valid handle")
    };

    // CSR names values, col_indices and row_ptr. Two entries is a promise broken.
    let err = TensorDescriptor::new(
        1,
        0,
        ElementType::Float32,
        Shape::new(vec![3, 5]).expect("valid shape"),
        0,
        LayoutDescriptor::Csr(CsrLayout::new(4)),
        vec![buffer(), buffer()],
        None,
        None,
        None,
        None,
    )
    .unwrap_err();

    assert!(matches!(
        err,
        Error::BufferTableTooSmall {
            required: 3,
            actual: 2,
            ..
        }
    ));
    println!("{err}");
}
```

```python
import struct

import hurray

# The binding checks the same rule one step earlier, where it can say what to do.
try:
    hurray.Tensor(
        struct.pack("2f", 5.0, 7.0),
        hurray.float32,
        [2, 2],
        aux_buffers=[struct.pack("2Q", 0, 1)],  # col_indices, but no row_ptr
        layout=hurray.CsrLayout(nnz=2),
    )
    raise AssertionError("expected a rejection")
except hurray.InvalidDescriptorError as e:
    assert "3 buffer" in str(e)
    print(e)
```

</div>

The bound is a **minimum**, not an equality: quantization parameters occupy the entries
above the layout's own, so a quantized CSR tensor has four or five buffers and is
perfectly well formed.

## Quantization parameters come after the layout's buffers

Which is the other half of the same rule. A `scale_buffer_index` of `2` on a CSR tensor
names the row-pointer array as the scale array — and nothing about the bytes says
otherwise, since a `uint64` row pointer read as a `float32` scale is a perfectly ordinary
small number.

<div class="lang-tabs">

```rust
use hurray_core::descriptor::TensorDescriptor;
use hurray_core::layout::{CsrLayout, LayoutDescriptor};
use hurray_core::{
    BufferHandle, DeviceTag, ElementType, Error, PerChannelAffine, QuantizationDescriptor,
    Shape, SyncMode, MIN_BUFFER_ALIGNMENT,
};

fn main() {
    let buffer = || {
        BufferHandle::new(
            64,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .expect("valid handle")
    };
    let scale_buffer = || {
        BufferHandle::new(
            3 * 4,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .expect("valid handle")
    };
    let scales_at = |index| {
        QuantizationDescriptor::PerChannelAffine(
            PerChannelAffine::new_symmetric(0, index).expect("valid scheme"),
        )
        .encode_to_vec()
    };
    let csr = |quantization| {
        TensorDescriptor::new(
            1,
            0,
            ElementType::Int8,
            Shape::new(vec![3, 5]).expect("valid shape"),
            0,
            // Three float32 scales for axis 0 of a [3, 5] tensor: the scale entry is
            // exactly 12 bytes, which rule 3 requires.
            LayoutDescriptor::Csr(CsrLayout::new(4)),
            vec![buffer(), buffer(), buffer(), scale_buffer()],
            Some(quantization),
            None,
            None,
            None,
        )
    };

    // Index 2 is CSR's row_ptr.
    let err = csr(scales_at(2)).unwrap_err();
    assert!(matches!(
        err,
        Error::QuantizationBufferAliasesLayout { index: 2, .. }
    ));
    println!("{err}");

    // Index 3 is the first entry CSR does not claim.
    assert!(csr(scales_at(3)).is_ok());
}
```

```python
import struct

import hurray

try:
    hurray.Tensor(
        struct.pack("2b", 1, 2),
        hurray.int8,
        [2, 2],
        aux_buffers=[struct.pack("2Q", 0, 1), struct.pack("3Q", 0, 1, 2)],
        layout=hurray.CsrLayout(nnz=2),
        quantization=hurray.PerChannelAffine.symmetric(axis=0, scale_buffer_index=2),
    )
    raise AssertionError("expected a rejection")
except hurray.InvalidDescriptorError as e:
    assert "quantization buffer index 2" in str(e)
    print(e)
```

</div>

## A buffer is sized by its physical extent

The size a layout implies is **not** the tensor's element count. A tiled layout stores
whole tiles including boundary padding; a Morton layout stores its whole `2^Σ morton_bits`
cube; a strided layout stores the span its strides reach. Each of those is larger than the
element count whenever a dimension does not fill its padding.

Nor is it the extent alone: the extent sits at `byte_offset`, so the buffer must contain
both. Two `float32` at offset 4 occupy bytes 4..12 and need 12, and
`memory-layout.md § Buffer Size for Packed Strided Layouts` states the same sum for a packed
tensor — `byte_offset + ceil((offset_max + 1) / P) * G`, whole groups counted *upward from
the anchor*, with the slack below it counted by the offset itself. The same section states
the other half, which is not a size at all: a layout MUST NOT reach below its buffer, so a
reversed axis needs leading space for everything it reaches.

The padding itself is not the problem — most of those extra slots have no logical
coordinate at all. The problem is that a *valid* logical coordinate can address a position
beyond where the element count would put the end of the buffer, so checking the smaller
number admits the very read this tier exists to prevent.

A Morton `[3, 3]` tensor with two bits per dimension is the short version: logical index
`[2, 2]` has Morton code 12, so a consumer reads it at byte 48 of what a nine-element
count would size as 36 bytes.

<div class="lang-tabs">

```rust
use hurray_core::layout::{LayoutDescriptor, MortonLayout, TiledLayout};
use hurray_core::{buffer_size_bytes, ElementType, Shape};

fn main() {
    let shape = Shape::new(vec![3, 3]).expect("valid shape");

    // Nine elements, sixteen slots: 2^(2+2) addresses the whole 4x4 cube.
    let morton = LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2]).expect("valid bits"));
    let slots = morton
        .buffer_element_count(&shape)
        .expect("computable")
        .expect("stated");
    assert_eq!(shape.element_count(), Some(9));
    assert_eq!(slots, 16);
    assert_eq!(buffer_size_bytes(ElementType::Float32, slots), 64);

    // A 6x8 tensor in 4x5 tiles is a 2x2 grid of 20-element tiles: 80, not 48.
    let shape = Shape::new(vec![6, 8]).expect("valid shape");
    let tiled = LayoutDescriptor::Tiled(Box::new(
        TiledLayout::new(vec![4, 5], 0x01, 0x01, None, None, None).expect("valid tiling"),
    ));
    assert_eq!(shape.element_count(), Some(48));
    assert_eq!(tiled.buffer_element_count(&shape).expect("computable"), Some(80));
}
```

```python
import hurray

# 36 bytes is nine float32 elements — and not a Morton buffer.
try:
    hurray.Tensor(
        bytes(36), hurray.float32, [3, 3], layout=hurray.MortonLayout(morton_bits=[2, 2])
    )
    raise AssertionError("expected a rejection")
except hurray.BufferError as e:
    assert "at least 64" in str(e)
    print(e)

t = hurray.Tensor(
    bytes(64), hurray.float32, [3, 3], layout=hurray.MortonLayout(morton_bits=[2, 2])
)
assert t.shape == (3, 3)

# Over-sized is still fine: alignment and padding slack are legitimate.
assert hurray.Tensor(bytes(128), hurray.float32, [3, 3]).shape == (3, 3)
```

</div>

## A stride vector must reach inside the buffer

Size is not the only way a layout can point outside its storage. Negative strides are
valid in the format, but a layout that reaches backwards needs a `byte_offset` that starts
past the reversed extent — and `hurray.Tensor` places element `[0, …, 0]` at byte `0`. No
amount of extra storage after the base fixes an address before it, which is why this is a
check on the layout's lowest offset rather than on any buffer's length.

```python
import hurray

# Strides [-1] over [2]: logical element 1 sits four bytes before the buffer.
try:
    hurray.Tensor(bytes(8), hurray.float32, [2], layout=hurray.StridedLayout([-1]))
    raise AssertionError("expected a rejection")
except hurray.InvalidDescriptorError as e:
    assert "before the start of the buffer" in str(e)
    print(e)

# A reversed axis of extent 1 reaches nothing, and is accepted.
assert hurray.Tensor(
    bytes(4), hurray.float32, [1], layout=hurray.StridedLayout([-1])
).shape == (1,)

# A zero stride is the mirror image: two indices, one stored element, four bytes.
assert hurray.Tensor(
    bytes(4), hurray.float32, [2], layout=hurray.StridedLayout([0])
).shape == (2,)
```

## An empty tensor is sized exactly

Slack is permitted everywhere except one place. An **empty** tensor — any dimension zero —
has a data buffer of `0` bytes, and `data-model.md` § Empty Tensors permits it no unused
storage that the layout does not itself require. The exception that proves it is
block-paged: a `page_pool` is a function of `num_pages` and `page_size` rather than of
`shape[0]`, so it survives a batch holding no sequences, and that extent must then be
satisfied **exactly** rather than merely covered.

```python
import struct

import hurray

# Empty, so the data buffer is zero bytes — 16 is not slack, it is a contradiction.
try:
    hurray.Tensor(bytes(16), hurray.float32, [0, 2])
    raise AssertionError("expected a rejection")
except hurray.BufferError as e:
    assert "exactly 0 for an empty tensor" in str(e)
    print(e)

assert hurray.Tensor(bytes(0), hurray.float32, [0, 2]).shape == (0, 2)

# A paged batch with no sequences still carries its whole pool:
# 2 pages x 2 slots x (2 x 2 per slot) x 4 bytes = 64.
paged = hurray.BlockPagedLayout(page_size=2, num_pages=2, paged_axis=0, num_seqs=0)
empty_batch = hurray.Tensor(
    bytes(64),
    hurray.float32,
    [0, 2, 2],
    layout=paged,
    aux_buffers=[bytes(0), struct.pack("I", 0)],
)
assert empty_batch.shape == (0, 2, 2)
```

## A sparse layout cannot store more than the shape can hold

`nnz` counts stored entries, each of which occupies a logical coordinate — and `coo.md`
forbids storing one coordinate twice. So `nnz` is bounded by the shape's coordinate count,
and an **empty** tensor can store nothing at all. That bound follows from the descriptor
alone, and the buffer-size rules cannot stand in for it: an empty tensor's data buffer is
sized to exactly zero bytes, so `nnz = 1` over an empty shape would be satisfied by an
empty values buffer — and `t.values` would hand a consumer a one-element view of nothing.

```python
import struct

import hurray

try:
    hurray.Tensor(
        b"", hurray.float32, [0, 2],
        layout=hurray.CooLayout(nnz=1),
        aux_buffers=[struct.pack("<2Q", 0, 0)],
    )
    raise AssertionError("expected a rejection")
except hurray.InvalidDescriptorError as e:
    assert "stored entr" in str(e)
    print(e)

# Empty and storing nothing is the valid form.
assert hurray.Tensor(
    b"", hurray.float32, [0, 2], layout=hurray.CooLayout(nnz=0), aux_buffers=[b""]
).nnz == 0
```

## What is not checked, and why

Three holes, each for a reason that is not an oversight:

| Not checked | Why |
|---|---|
| A buffer whose length lives in the data — a CSF interior level, a block table whose length is `seq_ptr[num_seqs]` | The descriptor does not state it. A validator that guessed would be inventing a promise the producer never made. (A COO index array is *not* one of these: `nnz × rank × 8` is stated, and is checked.) |
| A buffer whose extent the **specification** does not state — a strided tile grid, unequal `morton_bits` | The two seams answer differently, on purpose. The **binding refuses** it: its constructor is about to hand you a view over real memory, and an unchecked view is the thing it exists to prevent. **Core accepts** it: such a descriptor is conforming, only its buffer size is unstated (issues #289, #291), and a consumer that reads its fields rather than its data — an inspector, the C accessors — has every right to hold one. Refusing it there would make the Rust API unable to represent a tensor the format defines. |
| Any buffer of a private or unknown layout | Nothing in such a descriptor says how many buffers it needs or how large they are; only its definer knows. |
| The payload of a private quantization scheme (`0xF0`–`0xFE`) | `quantization.md` § Extension Schemes puts that format out of band by design, so its parameter indices are not readable here. Its bytes travel unexamined rather than being rejected. |

A requirement that *is* stated but cannot be met is the opposite case, and **both** seams
reject it — core included, because no buffer table can ever satisfy it, which makes it a
property of the descriptor rather than of the buffers supplied with it: a block-paged pool of `2^61` pages × 8 slots needs `2^63` bytes in
`int4` — a real number a `uint64 byte_size` holds — and more than `uint64` can name in
`float32`, which is a descriptor no buffer table can ever satisfy.

Between the two sits a third answer, and it is the one worth naming: **the layout states a
size and this implementation cannot compute it.** This is the case the table above splits
between the two seams — the binding refuses, core skips — Element offsets are carried in `int64`,
so strides `[2^62]` over a shape of `[3]` reach an offset the arithmetic cannot represent —
three logical elements, a requirement of `2^63 + 1` bytes that a `uint64 byte_size` could
name perfectly well, and no way to get there from here. That is refused rather than
accepted unchecked: a validator that cannot establish a bound has not established it, and
saying so is the only honest answer available (issue #343).

```python
import hurray

try:
    hurray.Tensor(bytes(3), hurray.uint8, [3], layout=hurray.StridedLayout([1 << 62]))
    raise AssertionError("expected a rejection")
except hurray.BufferError as e:
    assert "cannot establish" in str(e)
    print(e)
```

## See also

- [Multi-Buffer Tensors](multi-buffer-tensors.md) — how the extra buffers travel
- [Buffer Alignment and Placement](buffer-placement.md) — the other half of a buffer's contract
- [Tiled, Morton and Hilbert Layouts](tiled-and-space-filling-layouts.md) — where the padded extents come from
- `docs/impl/python-bindings.md` § Layout — the three validation tiers, normatively
