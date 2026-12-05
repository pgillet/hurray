//! Converting the layout of a **packed** tensor — `int4`, `bool`, the 6-bit floats.
//!
//! The third companion to `layout_conversion` (the affine family) and `tiled_layouts` (the
//! layouts with no stride vector). Those move whole bytes; a packed element is a bit
//! field, several to a byte, so this one is about what that changes and what it does not.
//!
//! Run with:
//!
//! ```sh
//! cargo run -p hurray-transcode --example packed_elements
//! ```

use hurray_core::descriptor::TensorDescriptor;
use hurray_core::layout::StridedLayout;
use hurray_core::{
    buffer_size_bytes, BufferHandle, DeviceTag, ElementType, LayoutDescriptor, PackedField, Shape,
    SubByteWidth, SyncMode, MIN_BUFFER_ALIGNMENT,
};
use hurray_transcode::{plan, AlignedDestination, Planned, Target};

/// Builds a descriptor for a single-buffer host tensor of a packed type.
fn descriptor(
    elem: ElementType,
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
        elem,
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

/// Writes `value` into the `e`-th element of a packed buffer whose element 0 is at byte 0.
///
/// The placement comes from `hurray-core`: an element `width` bits wide, `e` of them in,
/// begins at bit `e × width`, and [`PackedField`] says which bits of which byte that is.
fn put(buffer: &mut [u8], e: u64, width: SubByteWidth, value: u8) {
    let field = PackedField::at_bit(e * u64::from(width.bits()), width);
    let byte = field.byte() as usize;
    buffer[byte] =
        (buffer[byte] & !field.low_mask()) | ((value << field.shift()) & field.low_mask());
    if field.high_bits() > 0 {
        let high = field.high_mask();
        buffer[byte + 1] = (buffer[byte + 1] & !high) | ((value >> field.low_bits()) & high);
    }
}

/// Reads the `e`-th element back.
fn get(buffer: &[u8], e: u64, width: SubByteWidth) -> u8 {
    let field = PackedField::at_bit(e * u64::from(width.bits()), width);
    let byte = field.byte() as usize;
    let low = (buffer[byte] & field.low_mask()) >> field.shift();
    if field.high_bits() == 0 {
        low
    } else {
        low | ((buffer[byte + 1] & field.high_mask()) << field.low_bits())
    }
}

fn main() -> hurray_transcode::Result<()> {
    // ── A 3×4 int4 tensor, row-major, holding 0..12 ──────────────────────────
    //
    // Twelve 4-bit elements are six bytes, two to a byte, low nibble first.
    let width = SubByteWidth::of(ElementType::Int4).expect("int4 is a packed type");
    let bytes = buffer_size_bytes(ElementType::Int4, 12);
    let mut data = vec![0u8; bytes as usize];
    for e in 0..12u64 {
        put(&mut data, e, width, e as u8);
    }
    println!("A 3×4 int4 tensor, row-major");
    println!("  12 elements in {bytes} bytes: {data:02X?}");
    println!(
        "  element 0 = {}, element 1 = {}",
        get(&data, 0, width),
        get(&data, 1, width)
    );
    println!("  (both in byte 0: the low nibble first)\n");

    let source = descriptor(
        ElementType::Int4,
        vec![3, 4],
        LayoutDescriptor::RowMajor,
        bytes,
    )?;

    // ── Transposing it moves bit fields, not bytes ───────────────────────────
    let Planned::Ready(ready) = plan(&source, &Target::layout(LayoutDescriptor::ColMajor))? else {
        unreachable!("a layout change of equal rank needs no survey");
    };
    let destination = ready.destinations(0)[0];
    println!("Transposed to column-major");
    println!("  the plan asks for {} bytes", destination.byte_size);
    // One work item, whatever the size: two elements of a packed destination can share a
    // byte, so writing one is a read-modify-write of it, and a single item is what keeps
    // two threads off the same byte.
    println!("  work items: {}", ready.work_item_count());

    let mut out = AlignedDestination::for_destination(destination)?;
    let report = ready.run(&[&[&data]], &mut [&mut [out.as_mut_slice()]])?;
    println!(
        "  moved {} elements, {} bytes of volume",
        report.elements_written(),
        report.bytes_written()
    );
    println!("  {:02X?}", out.as_slice());
    print!("  read back column-major: ");
    for e in 0..12u64 {
        print!("{} ", get(out.as_slice(), e, width));
    }
    println!("\n  (the first column of the source — 0, 4, 8 — is now first)\n");

    // ── An odd element count leaves a tail, and the format requires it zeroed ─
    //
    // Five int4 elements are three bytes, and the final byte's high nibble belongs to no
    // element. `element-types.md` requires it to be zero, so the run clears it — while
    // leaving every other bit of the caller's buffer alone.
    let odd_bytes = buffer_size_bytes(ElementType::Int4, 5);
    let mut odd = vec![0u8; odd_bytes as usize];
    for e in 0..5u64 {
        put(&mut odd, e, width, (e + 1) as u8);
    }
    let odd_source = descriptor(
        ElementType::Int4,
        vec![5],
        LayoutDescriptor::RowMajor,
        odd_bytes,
    )?;
    // Reversing the axis is a real move for a rank-1 tensor.
    let reversed = LayoutDescriptor::Strided(StridedLayout::new(vec![-1]));
    let Planned::Ready(ready) = plan(&odd_source, &Target::layout(reversed))? else {
        unreachable!("a reversal needs no survey");
    };
    let destination = ready.destinations(0)[0];
    let mut out = AlignedDestination::for_destination(destination)?;
    // A sentinel fill, so what the run does *not* touch is visible.
    out.as_mut_slice().fill(0xFF);
    ready.run(&[&[&odd]], &mut [&mut [out.as_mut_slice()]])?;
    println!("Five int4 elements, axis reversed");
    println!("  in:  {odd:02X?}");
    println!("  out: {:02X?}", out.as_slice());
    println!("  the last byte's high nibble is cleared: no element lives there");

    // ── The 6-bit pair: four elements, three bytes, fields that straddle ─────
    let width = SubByteWidth::of(ElementType::Float6E2M3).expect("float6 is a packed type");
    let (elements_per_group, bytes_per_group) = width.group();
    println!("\nfloat6_e2m3 packs {elements_per_group} elements per {bytes_per_group} bytes");
    for e in 0..4u64 {
        let field = PackedField::at_bit(e * 6, width);
        println!(
            "  element {e}: {} bits in byte {} at bit {}{}",
            field.low_bits(),
            field.byte(),
            field.shift(),
            if field.high_bits() > 0 {
                format!(", {} more in byte {}", field.high_bits(), field.byte() + 1)
            } else {
                String::new()
            }
        );
    }
    println!("  — which is `element-types.md § 6-bit packing`'s group table, and the");
    println!("    conversion moves each field whole, encoding preserved exactly.");

    Ok(())
}
