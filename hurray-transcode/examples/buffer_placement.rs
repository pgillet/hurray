//! Re-placing a tensor's buffer: its **alignment** and its **`byte_offset`**.
//!
//! The companion to `layout_conversion`, `tiled_layouts` and `packed_elements`, which all
//! change how a tensor is addressed. This one changes nothing about the addressing: the
//! same bytes, at a different address. That covers promoting a buffer to the page
//! alignment a GPU or an RDMA transport wants, rebasing a tensor to the start of its
//! buffer, and packing several tensors into one buffer at chosen offsets.
//!
//! Run with:
//!
//! ```sh
//! cargo run -p hurray-transcode --example buffer_placement
//! ```

use hurray_core::descriptor::TensorDescriptor;
use hurray_core::layout::StridedLayout;
use hurray_core::{
    BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode, MIN_BUFFER_ALIGNMENT,
    PAGE_ALIGNMENT,
};
use hurray_transcode::{plan, AlignedDestination, Planned, Target};

/// Builds a descriptor for a single-buffer host tensor.
fn descriptor(
    dims: Vec<u64>,
    layout: LayoutDescriptor,
    byte_size: u64,
    byte_offset: u64,
    alignment: u32,
) -> hurray_transcode::Result<TensorDescriptor> {
    let handle = BufferHandle::new(
        byte_size,
        alignment,
        DeviceTag::Cpu,
        SyncMode::ProducerSynced,
    )?;
    Ok(TensorDescriptor::new(
        1,
        0,
        ElementType::Uint8,
        Shape::new(dims)?,
        byte_offset,
        layout,
        vec![handle],
        None,
        None,
        None,
        None,
    )?)
}

fn main() -> hurray_transcode::Result<()> {
    // ── A 3×4 uint8 tensor sitting 128 bytes into its buffer ─────────────────
    //
    // The buffer declares the 64-byte minimum every non-empty hurray buffer has.
    let mut buffer = vec![0xAA; 128];
    buffer.extend(0u8..12);
    let source = descriptor(
        vec![3, 4],
        LayoutDescriptor::RowMajor,
        buffer.len() as u64,
        128,
        MIN_BUFFER_ALIGNMENT,
    )?;
    println!("A 3×4 uint8 tensor at byte_offset 128, in a 64-byte-aligned buffer");
    println!("  the buffer is {} bytes; the tensor is 12\n", buffer.len());

    // ── Asking for page alignment ────────────────────────────────────────────
    //
    // A plan sees declarations, never addresses: 64 does not satisfy 4096, so this is a
    // copy into a buffer the caller allocates at the alignment the plan publishes.
    let Planned::Ready(ready) = plan(&source, &Target::alignment(PAGE_ALIGNMENT))? else {
        unreachable!("a re-placement needs no survey");
    };
    let destination = ready.destinations(0)[0];
    println!("Target::alignment(4096)");
    println!(
        "  {:?}",
        ready.buffer_plans(0)[0] // Produce { byte_size: 12, alignment: 4096 }
    );
    println!(
        "  the output's byte_offset is {}: a fresh buffer carries no slack unless asked",
        ready.outputs()[0].byte_offset
    );
    let mut out = AlignedDestination::for_destination(destination)?;
    let report = ready.run(&[&[&buffer]], &mut [&mut [out.as_mut_slice()]])?;
    println!(
        "  moved {} elements: {:?}",
        report.elements_written(),
        out.as_slice()
    );
    println!(
        "  base address is 4096-aligned: {}\n",
        (out.as_slice().as_ptr() as usize).is_multiple_of(PAGE_ALIGNMENT as usize)
    );

    // ── Asking for an alignment the buffer already declares ──────────────────
    //
    // Nothing to do, and the plan says so: the output buffer *is* the input's.
    let page_aligned = descriptor(
        vec![3, 4],
        LayoutDescriptor::RowMajor,
        12,
        0,
        PAGE_ALIGNMENT,
    )?;
    let Planned::Ready(ready) = plan(&page_aligned, &Target::alignment(MIN_BUFFER_ALIGNMENT))?
    else {
        unreachable!()
    };
    println!("Target::alignment(64) on a buffer that declares 4096");
    println!("  {:?}", ready.buffer_plans(0)[0]); // Alias { input: 0, buffer: 0 }
    println!("  work items: {}", ready.work_item_count());
    println!(
        "  the output still declares {}: an alias is that very buffer\n",
        ready.outputs()[0].buffers[0].alignment()
    );

    // ── Packing two tensors into one buffer at chosen offsets ────────────────
    //
    // Each conversion is planned at its own `byte_offset` and run into the same
    // allocation. A plan refuses a destination *shorter* than it published, never a
    // longer one, so passing the whole buffer to each run is what composes them.
    let first = Target::byte_offset(0);
    let second = Target::byte_offset(64).with_layout(LayoutDescriptor::ColMajor);
    let Planned::Ready(a) = plan(&source, &first)? else {
        unreachable!()
    };
    let Planned::Ready(b) = plan(&source, &second)? else {
        unreachable!()
    };
    println!("Two tensors in one buffer");
    println!(
        "  row-major copy at 0 needs {} bytes; column-major copy at 64 needs {}",
        a.destinations(0)[0].byte_size,
        b.destinations(0)[0].byte_size
    );

    let mut shared = AlignedDestination::zeroed(b.destinations(0)[0].byte_size, PAGE_ALIGNMENT)?;
    // A sentinel fill, so the bytes neither run touches stay visible.
    shared.as_mut_slice().fill(0xEE);
    a.run(&[&[&buffer]], &mut [&mut [shared.as_mut_slice()]])?;
    b.run(&[&[&buffer]], &mut [&mut [shared.as_mut_slice()]])?;
    println!("  bytes  0..12: {:?}", &shared.as_slice()[..12]);
    println!("  bytes 64..76: {:?}", &shared.as_slice()[64..76]);
    println!(
        "  bytes 12..64 are untouched: {}",
        shared.as_slice()[12..64].iter().all(|&b| b == 0xEE)
    );
    println!("  (they belong to no element, and the format leaves them undefined)\n");

    // ── An offset the layout cannot sit at is refused ────────────────────────
    //
    // Strides [-4, 1] reverse the rows, so element [0, 0] is 8 bytes *above* the tensor's
    // lowest address. There is no way to put it at offset 0.
    let reversed = descriptor(
        vec![3, 4],
        LayoutDescriptor::Strided(StridedLayout::new(vec![-4, 1])),
        20,
        8,
        MIN_BUFFER_ALIGNMENT,
    )?;
    match plan(&reversed, &Target::byte_offset(0)) {
        Err(error) => println!("A reversed tensor at offset 0 is refused:\n  {error}"),
        Ok(_) => unreachable!("the layout reaches below the buffer"),
    }

    Ok(())
}
