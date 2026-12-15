//! Reading a quantized tensor as floats: `cargo run --example dequantization`
//!
//! Six things this prints, in order:
//!
//! 1. A per-tensor affine `int8` weight tensor dequantized to `float32`.
//! 2. A per-channel affine tensor, where each row carries its own scale and zero point.
//! 3. An NF4 block, read through the format's own sixteen-point grid.
//! 4. An MXFP block, scaled by its shared power-of-two exponent.
//! 5. The carrier: a `float64` target widens the `float32` result rather than recomputing
//!    the multiplication, which is a different — and more accurate — answer.
//! 6. What is refused, and why: a partial trailing block, a non-float target, and a scale
//!    the scheme does not permit.

use hurray_core::descriptor::TensorDescriptor;
use hurray_core::{
    buffer_size_bytes, BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Mxfp, Nf4,
    PerBlockAffine, PerChannelAffine, PerTensorAffine, QuantizationDescriptor, Shape, SyncMode,
    MIN_BUFFER_ALIGNMENT,
};
use hurray_transcode::{plan, AlignedDestination, Error, Planned, Target};

fn main() -> Result<(), Error> {
    per_tensor()?;
    per_channel()?;
    nf4()?;
    mxfp()?;
    the_carrier()?;
    refusals()?;
    Ok(())
}

/// One scale and one zero point for the whole tensor, both descriptor fields.
fn per_tensor() -> Result<(), Error> {
    let scheme = QuantizationDescriptor::PerTensorAffine(PerTensorAffine::new(0.05, -12)?);
    let source = quantized(ElementType::Int8, vec![2, 3], &scheme, &[]);

    // Six int8 quanta, as a calibrated weight tensor might hold them.
    let data: Vec<u8> = [-40i8, -12, 0, 20, 60, 115]
        .iter()
        .map(|q| *q as u8)
        .collect();
    let values = dequantize(&source, ElementType::Float32, &[&data])?;

    println!("per-tensor affine, scale 0.05, zero point -12");
    println!("  quanta: [-40, -12, 0, 20, 60, 115]");
    println!("  values: {:?}", floats(&values));
    println!();
    Ok(())
}

/// One pair per index along the quantized axis — the usual shape for a weight matrix,
/// where each output channel is calibrated on its own.
fn per_channel() -> Result<(), Error> {
    let scheme =
        QuantizationDescriptor::PerChannelAffine(PerChannelAffine::new_asymmetric(0, 1, 2)?);
    let source = quantized(ElementType::Uint8, vec![2, 3], &scheme, &[2 * 4, 2 * 4]);

    let data = [16u8, 128, 240, 16, 128, 240];
    let scales: Vec<u8> = [0.01f32, 0.5]
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();
    let zero_points: Vec<u8> = [128i32, 16].iter().flat_map(|z| z.to_le_bytes()).collect();
    let values = dequantize(
        &source,
        ElementType::Float32,
        &[&data, &scales, &zero_points],
    )?;

    println!("per-channel affine on axis 0, two rows of identical quanta");
    println!(
        "  row 0 (scale 0.01, zero point 128): {:?}",
        &floats(&values)[..3]
    );
    println!(
        "  row 1 (scale 0.5,  zero point 16):  {:?}",
        &floats(&values)[3..]
    );
    println!();
    Ok(())
}

/// NF4: a `uint4` code indexes a fixed, non-uniform grid, and the block's scale is its
/// absolute maximum.
fn nf4() -> Result<(), Error> {
    let scheme = QuantizationDescriptor::Nf4(Nf4::new(0, 8, 1)?);
    let source = quantized(ElementType::Uint4, vec![8], &scheme, &[4]);

    // Codes 0, 3, 7, 8, 11, 15, 15, 0 — two to a byte, the first in the low nibble.
    let codes = [0u8, 3, 7, 8, 11, 15, 15, 0];
    let data: Vec<u8> = codes
        .chunks(2)
        .map(|pair| pair[0] | (pair[1] << 4))
        .collect();
    let scales = 2.0f32.to_le_bytes();
    let values = dequantize(&source, ElementType::Float32, &[&data, &scales])?;

    println!("NF4, one block of eight, absmax scale 2.0");
    println!("  codes:  {codes:?}");
    println!("  values: {:?}", floats(&values));
    println!("  (the grid is non-uniform: code 8 is 0.0796, not 1/8 of the way up)");
    println!();
    Ok(())
}

/// MXFP: the block's scale is a `float8_e8m0` byte denoting `2^(e - 127)`, and the stored
/// element is itself a float.
fn mxfp() -> Result<(), Error> {
    let scheme = QuantizationDescriptor::Mxfp(Mxfp::new(0, 16, 1)?);
    let source = quantized(ElementType::Float8E4M3, vec![16], &scheme, &[1]);

    // float8_e4m3: 0x38 is 1.0, 0x3C is 1.5, 0x40 is 2.0, 0xB8 is -1.0.
    let mut data = vec![0x38u8; 16];
    data[1] = 0x3C;
    data[2] = 0x40;
    data[3] = 0xB8;
    // e = 131 is 2^4 = 16.
    let values = dequantize(&source, ElementType::Float32, &[&data, &[131]])?;

    println!("MXFP8 (float8_e4m3 storage), shared exponent e = 131 → 2^4");
    println!("  stored: [1.0, 1.5, 2.0, -1.0, …]");
    println!("  values: {:?}", &floats(&values)[..4]);
    println!();
    Ok(())
}

/// The one place where "more accurate" is the wrong answer.
fn the_carrier() -> Result<(), Error> {
    let scheme = QuantizationDescriptor::PerTensorAffine(PerTensorAffine::new(0.1, 0)?);
    let source = quantized(ElementType::Int8, vec![1], &scheme, &[]);
    let wide = dequantize(&source, ElementType::Float64, &[&[3u8]])?;
    let as_f64 = f64::from_le_bytes(wide[..8].try_into().expect("eight bytes"));

    // What recomputing the multiplication in float64 would give instead.
    let recomputed = f64::from(0.1f32) * 3.0;

    println!("a float64 target widens the float32 result, and does not recompute it");
    println!("  widened:    {:#018X} ({as_f64})", as_f64.to_bits());
    println!(
        "  recomputed: {:#018X} ({recomputed})",
        recomputed.to_bits()
    );
    println!("  the second is closer to 0.3 and is not the value the format defines");
    println!();
    Ok(())
}

/// Three conversions this version declines, each naming its own reason.
fn refusals() -> Result<(), Error> {
    println!("refused, with the reason:");

    // A quantized axis that does not divide into whole blocks: the specification puts a
    // full block's storage at every outer position, and no layout can address it (#318).
    let partial = QuantizationDescriptor::PerBlockAffine(PerBlockAffine::new_symmetric(
        0,
        4,
        1,
        ElementType::Float32,
    )?);
    let source = quantized(ElementType::Int8, vec![6], &partial, &[2 * 4]);
    report(plan(&source, &Target::element_type(ElementType::Float32)));

    // Dequantization produces a real-valued float; an integer target is not one.
    let scheme = QuantizationDescriptor::PerTensorAffine(PerTensorAffine::new(0.5, 0)?);
    let source = quantized(ElementType::Int8, vec![4], &scheme, &[]);
    report(plan(&source, &Target::element_type(ElementType::Int16)));

    // A scale of zero is invalid *data* rather than a refusal: nothing is wrong with the
    // request, and the remedy is a repair.
    let scheme = QuantizationDescriptor::PerChannelAffine(PerChannelAffine::new_symmetric(0, 1)?);
    let source = quantized(ElementType::Int8, vec![2, 2], &scheme, &[2 * 4]);
    if let Planned::Ready(ready) = plan(&source, &Target::element_type(ElementType::Float32))? {
        let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
        let scales: Vec<u8> = [1.0f32, 0.0].iter().flat_map(|s| s.to_le_bytes()).collect();
        report(ready.run(
            &[&[&[1u8, 2, 3, 4], &scales]],
            &mut [&mut [out.as_mut_slice()]],
        ));
    }
    Ok(())
}

// ── Helpers ───────────────────────────────────────────────────────────────────

/// A row-major quantized tensor: a data buffer, then one buffer per parameter array.
fn quantized(
    storage: ElementType,
    dims: Vec<u64>,
    scheme: &QuantizationDescriptor,
    param_bytes: &[u64],
) -> TensorDescriptor {
    let shape = Shape::new(dims).expect("a valid shape");
    let data = buffer_size_bytes(storage, shape.element_count().expect("a resolved shape"));
    let buffers: Vec<BufferHandle> = std::iter::once(data)
        .chain(param_bytes.iter().copied())
        .map(|byte_size| {
            BufferHandle::new(
                byte_size,
                MIN_BUFFER_ALIGNMENT,
                DeviceTag::Cpu,
                SyncMode::ProducerSynced,
            )
            .expect("a valid buffer handle")
        })
        .collect();
    TensorDescriptor::new(
        1,
        0,
        storage,
        shape,
        0,
        LayoutDescriptor::RowMajor,
        buffers,
        Some(scheme.encode_to_vec()),
        None,
        None,
        None,
    )
    .expect("a valid descriptor")
}

/// Plans and runs the dequantization, returning the destination bytes.
fn dequantize(
    source: &TensorDescriptor,
    to: ElementType,
    buffers: &[&[u8]],
) -> Result<Vec<u8>, Error> {
    let ready = match plan(source, &Target::element_type(to))? {
        Planned::Ready(ready) => ready,
        // An affine or MXFP source converted into a format that lacks a NaN or an
        // infinity is gated on the data; none of the examples above needs that, but the
        // caller is the one who decides to pay for the pass.
        Planned::NeedsSurvey(survey) => survey.survey(&[buffers])?,
    };
    let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
    ready.run(&[buffers], &mut [&mut [out.as_mut_slice()]])?;
    Ok(out.as_slice().to_vec())
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("four bytes")))
        .collect()
}

fn report<T>(outcome: Result<T, Error>) {
    match outcome {
        Ok(_) => println!("  (nothing was refused)"),
        Err(error) => println!("  {error}"),
    }
}
