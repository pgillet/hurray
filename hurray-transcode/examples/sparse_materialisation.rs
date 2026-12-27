//! Materialising a sparse tensor into a dense one.
//!
//! A sparse layout stores the entries a writer chose to store and nothing else; every
//! other coordinate denotes zero. Materialising it writes both halves — the zeros first,
//! then the entries at the coordinates their index structures carry — so what comes out is
//! a complete dense tensor rather than a scatter over whatever the destination held.
//!
//! Run with:
//!
//! ```sh
//! cargo run -p hurray-transcode --example sparse_materialisation
//! ```

use hurray_core::descriptor::TensorDescriptor;
use hurray_core::layout::{CooLayout, CsrLayout};
use hurray_core::{
    BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode, MIN_BUFFER_ALIGNMENT,
};
use hurray_transcode::{plan, AlignedDestination, Planned, ReadyPlan, Target};

/// Builds a descriptor whose buffer table matches the byte slices it will be run with.
fn descriptor(
    ty: ElementType,
    dims: Vec<u64>,
    layout: LayoutDescriptor,
    buffers: &[&[u8]],
) -> hurray_transcode::Result<TensorDescriptor> {
    let handles = buffers
        .iter()
        .map(|bytes| {
            BufferHandle::new(
                bytes.len() as u64,
                MIN_BUFFER_ALIGNMENT,
                DeviceTag::Cpu,
                SyncMode::ProducerSynced,
            )
        })
        .collect::<hurray_core::Result<Vec<_>>>()?;
    Ok(TensorDescriptor::new(
        1,
        0,
        ty,
        Shape::new(dims)?,
        0,
        layout,
        handles,
        None,
        None,
        None,
        None,
    )?)
}

fn u64s(values: &[u64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32s(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Runs a plan over a destination filled with a sentinel, so that what the conversion
/// wrote is distinguishable from what it left alone.
fn run(ready: &ReadyPlan, buffers: &[&[u8]]) -> hurray_transcode::Result<Vec<u8>> {
    let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
    out.as_mut_slice().fill(0xEE);
    ready.run(&[buffers], &mut [&mut [out.as_mut_slice()]])?;
    Ok(out.as_slice().to_vec())
}

fn show(label: &str, bytes: &[u8], columns: usize) {
    println!("  {label}");
    let floats: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap_or([0; 4])))
        .collect();
    for row in floats.chunks(columns) {
        let cells: Vec<String> = row.iter().map(|v| format!("{v:>5}")).collect();
        println!("    [{}]", cells.join(" "));
    }
}

fn main() -> hurray_transcode::Result<()> {
    // ── COO into row-major ───────────────────────────────────────────────────
    //
    // `coo.md § Example`: a 4×4 tensor with three stored entries, as (coordinate, value)
    // pairs. Buffer 0 holds the values; buffer 1 holds one index tuple per entry.
    let values = f32s(&[1.5, -0.5, 2.0]);
    let indices = u64s(&[0, 1, 2, 0, 3, 3]);
    let coo = descriptor(
        ElementType::Float32,
        vec![4, 4],
        LayoutDescriptor::Coo(CooLayout::new(3, true)),
        &[&values, &indices],
    )?;

    let Planned::Ready(ready) = plan(&coo, &Target::layout(LayoutDescriptor::RowMajor))? else {
        unreachable!("`nnz` is a descriptor field, so the output's size is known")
    };
    println!("COO → row-major");
    println!(
        "  3 stored entries become {} bytes of dense tensor",
        ready.destinations(0)[0].byte_size
    );
    let dense = run(&ready, &[&values, &indices])?;
    show("the materialised tensor:", &dense, 4);
    println!("  every unstored coordinate is +0.0, written by the conversion\n");

    // ── CSR into column-major, casting on the way ────────────────────────────
    //
    // The layout, the element type and the placement all convert in one pass. CSR's three
    // buffers are the values, one column index per entry, and a row pointer.
    let csr_values = f32s(&[1.0, 2.0, 3.0, 4.0, 5.0]);
    let columns = u64s(&[0, 3, 2, 1, 4]);
    let row_ptr = u64s(&[0, 2, 3, 5, 5]);
    let csr = descriptor(
        ElementType::Float32,
        vec![4, 5],
        LayoutDescriptor::Csr(CsrLayout::new(5)),
        &[&csr_values, &columns, &row_ptr],
    )?;
    let Planned::Ready(ready) = plan(
        &csr,
        &Target::layout(LayoutDescriptor::ColMajor).with_element_type(ElementType::Float64),
    )?
    else {
        unreachable!("widening to float64 loses nothing, so no survey arises")
    };
    let widened = run(&ready, &[&csr_values, &columns, &row_ptr])?;
    println!("CSR → column-major float64");
    println!(
        "  {} bytes out, and the first column reads {:?}",
        ready.destinations(0)[0].byte_size,
        widened[..32]
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap_or([0; 8])))
            .collect::<Vec<_>>()
    );
    println!("  (column 0 of the matrix: 1.0 in row 0, zeros below)\n");

    // ── A source that does not conform to its own layout ─────────────────────
    //
    // The index structures are data: no descriptor can promise that a coordinate is inside
    // the shape, so the conversion checks each one before it forms an address from it.
    let bad_indices = u64s(&[0, 1, 2, 0, 9, 9]);
    let broken = descriptor(
        ElementType::Float32,
        vec![4, 4],
        LayoutDescriptor::Coo(CooLayout::new(3, true)),
        &[&values, &bad_indices],
    )?;
    let Planned::Ready(ready) = plan(&broken, &Target::layout(LayoutDescriptor::RowMajor))? else {
        unreachable!()
    };
    match run(&ready, &[&values, &bad_indices]) {
        Err(error) => println!("A coordinate outside the shape is refused:\n  {error}"),
        Ok(_) => unreachable!("coordinate 9 is outside a 4×4 tensor"),
    }

    Ok(())
}
