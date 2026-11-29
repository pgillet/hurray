//! Tiling, blocking and space-filling curves, with `hurray-transcode`.
//!
//! The companion to `layout_conversion`, which covers the affine family. This one covers
//! the dense layouts that have no stride vector — tiled, Morton and Hilbert — and the
//! property that sets them apart: their buffers carry padding.
//!
//! Run with:
//!
//! ```sh
//! cargo run -p hurray-transcode --example tiled_layouts
//! ```

use hurray_core::descriptor::TensorDescriptor;
use hurray_core::layout::{HilbertLayout, MortonLayout, TiledLayout};
use hurray_core::{
    BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode, MIN_BUFFER_ALIGNMENT,
};
use hurray_transcode::{plan, AlignedDestination, Planned, Target};

/// Builds a descriptor for a single-buffer host tensor of `uint8`.
fn descriptor(
    dims: Vec<u64>,
    layout: LayoutDescriptor,
    byte_size: u64,
) -> hurray_transcode::Result<TensorDescriptor> {
    let handle = BufferHandle::new(
        byte_size,
        MIN_BUFFER_ALIGNMENT,
        DeviceTag::Cpu,
        SyncMode::ProducerSynced,
    )?;
    Ok(TensorDescriptor::new(
        1,
        0,
        ElementType::Uint8,
        Shape::new(dims)?,
        0,
        layout,
        vec![handle],
        None,
        None,
        None,
        None,
    )?)
}

/// A tiled layout with a row-major tile grid and row-major order inside each tile.
fn row_major_tiles(tile_shape: Vec<u64>) -> hurray_transcode::Result<LayoutDescriptor> {
    Ok(LayoutDescriptor::Tiled(Box::new(TiledLayout::new(
        tile_shape, 0x01, 0x01, None, None, None,
    )?)))
}

/// Converts `data` into `target`, printing what the plan published and what the run wrote.
///
/// The destination is filled with a sentinel first, so the padding a conversion leaves
/// behind is visible in the output rather than invisible among zeros.
fn convert(
    source: &TensorDescriptor,
    data: &[u8],
    target: LayoutDescriptor,
    label: &str,
) -> hurray_transcode::Result<Vec<u8>> {
    const SENTINEL: u8 = 0xEE;

    let Planned::Ready(ready) = plan(source, &Target::layout(target))? else {
        unreachable!("a dense target needs no survey");
    };
    let destination = ready.destinations(0)[0];
    let elements: u64 = source.shape.dims().iter().product();
    println!(
        "{label}: {} elements → {} bytes ({} of padding), {} work item(s)",
        elements,
        destination.byte_size,
        destination.byte_size - elements,
        ready.work_item_count()
    );

    let mut out = AlignedDestination::for_destination(destination)?;
    out.as_mut_slice().fill(SENTINEL);
    let report = ready.run(&[&[data]], &mut [&mut [out.as_mut_slice()]])?;
    // Printed in full only when it fits on a line or two; the point is the order of the
    // first few bytes, not a page of them.
    let shown = out.as_slice().len().min(48);
    println!(
        "  wrote {} elements, leaving {} byte(s) untouched: {:?}{}",
        report.elements_written(),
        destination.byte_size - report.bytes_written(),
        &out.as_slice()[..shown],
        if shown < out.as_slice().len() {
            " …"
        } else {
            ""
        }
    );
    Ok(out.as_slice().to_vec())
}

fn main() -> hurray_transcode::Result<()> {
    // ── 1. Tiling a matrix ───────────────────────────────────────────────────
    //
    // A 6×8 tensor in 2×4 tiles: the first tile holds the top-left block, which is row 0
    // followed by row 1 of the source.
    let data: Vec<u8> = (0u8..48).collect();
    let source = descriptor(vec![6, 8], LayoutDescriptor::RowMajor, 48)?;
    let tiled = convert(
        &source,
        &data,
        row_major_tiles(vec![2, 4])?,
        "6×8 in 2×4 tiles",
    )?;
    assert_eq!(&tiled[..8], &[0, 1, 2, 3, 8, 9, 10, 11]);
    // `tiled.md § Example` works this out by hand: element [3, 5] lands at offset 29.
    assert_eq!(tiled[29], 3 * 8 + 5);

    // ── 2. Padding: the plan says the size before you allocate ───────────────
    //
    // 25 elements in 2×2 tiles need a 3×3 grid of 4-element tiles — 36 bytes. The
    // conversion writes 25 of them and leaves the rest exactly as they were allocated:
    // the specification leaves padding values undefined and forbids a reader from
    // addressing them, so writing them would be wasted work.
    let data: Vec<u8> = (1u8..=25).collect();
    let source = descriptor(vec![5, 5], LayoutDescriptor::RowMajor, 25)?;
    let padded = convert(
        &source,
        &data,
        row_major_tiles(vec![2, 2])?,
        "5×5 in 2×2 tiles",
    )?;
    assert_eq!(padded.len(), 36);
    assert_eq!(padded.iter().filter(|&&b| b == 0xEE).count(), 11);

    // ── 3. Blocking is tiling ────────────────────────────────────────────────
    //
    // `NCHW → NCHWc16` is a tiled layout over the channel axis. The *shape* does not
    // change: blocking rearranges storage, not the index space.
    let data: Vec<u8> = (0..576).map(|i| (i % 251) as u8).collect();
    let source = descriptor(vec![2, 32, 3, 3], LayoutDescriptor::RowMajor, 576)?;
    let blocked = row_major_tiles(vec![1, 16, 1, 1])?;
    let Planned::Ready(ready) = plan(&source, &Target::layout(blocked.clone()))? else {
        unreachable!()
    };
    println!(
        "NCHW → NCHWc16: the shape is {:?} either way — blocking rearranges storage, not \
         the index space",
        ready.outputs()[0].shape.dims(),
    );
    convert(&source, &data, blocked, "NCHW → NCHWc16")?;

    // ── 4. Locality curves ───────────────────────────────────────────────────
    //
    // Morton interleaves the index bits; Hilbert visits neighbours without ever jumping,
    // at a higher cost per element. Hilbert requires every dimension to be 2^order.
    let data: Vec<u8> = (0u8..16).collect();
    let source = descriptor(vec![4, 4], LayoutDescriptor::RowMajor, 16)?;
    let morton = convert(
        &source,
        &data,
        LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2])?),
        "4×4 in Morton order",
    )?;
    // `morton.md § Example`: index [2, 3] encodes to 14.
    assert_eq!(morton[14], 2 * 4 + 3);

    let hilbert = convert(
        &source,
        &data,
        LayoutDescriptor::Hilbert(HilbertLayout::new(2, 2)?),
        "4×4 along a Hilbert curve",
    )?;
    // `hilbert.md § Conformance Check`: the curve opens [0,0], [1,0], [1,1], [0,1] — one
    // quadrant, with no jump between consecutive stores.
    assert_eq!(&hilbert[..4], &[0, 4, 5, 1]);

    // ── 5. Hierarchical blocking ─────────────────────────────────────────────
    //
    // 4×4 tiles subdivided into 2×2 tiles: an L2/L1 GEMM blocking, in one descriptor. The
    // inner tile shape must divide the outer one, or the nested padding would make
    // consecutive tiles overlap — and that layout is refused rather than guessed at.
    let data: Vec<u8> = (0u8..64).collect();
    let source = descriptor(vec![8, 8], LayoutDescriptor::RowMajor, 64)?;
    let recursive = LayoutDescriptor::Tiled(Box::new(TiledLayout::new(
        vec![4, 4],
        0x01,
        0x04,
        None,
        None,
        Some(Box::new(TiledLayout::new(
            vec![2, 2],
            0x01,
            0x01,
            None,
            None,
            None,
        )?)),
    )?));
    let nested = convert(&source, &data, recursive, "8×8 in 4×4 tiles of 2×2 tiles")?;
    assert_eq!(&nested[..4], &[0, 1, 8, 9]);

    // ── 6. Round trip ────────────────────────────────────────────────────────
    //
    // Back out of a tiled layout into row-major: the tensor is what it started as. The
    // tiled source's buffer must hold its padding — 36 bytes for 25 elements — which is
    // what the layout itself declares.
    let source = descriptor(vec![5, 5], row_major_tiles(vec![2, 2])?, 36)?;
    let restored = convert(
        &source,
        &padded,
        LayoutDescriptor::RowMajor,
        "2×2 tiles → row-major",
    )?;
    assert_eq!(restored, (1u8..=25).collect::<Vec<u8>>());

    println!("\nevery assertion held");
    Ok(())
}
