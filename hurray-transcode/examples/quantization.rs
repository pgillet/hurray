//! Encoding a float tensor as quanta: `cargo run --example quantization`
//!
//! Five things this prints, in order:
//!
//! 1. A `float32` weight tensor quantized to per-tensor affine `int8`, with the scale and
//!    zero point derived from the data — and the round trip back, to show what the
//!    representation cost.
//! 2. A per-channel tensor, where two rows of wildly different magnitude each get their
//!    own scale. A single tensor-wide scale would have crushed the smaller row.
//! 3. NF4, where the scale is each block's absolute maximum and the value lands on the
//!    format's own sixteen-point grid.
//! 4. Supplied parameters: a deliberately narrow range, the saturation it causes, and the
//!    count the run reports for it.
//! 5. What is refused, and why.

use hurray_core::descriptor::TensorDescriptor;
use hurray_core::{
    buffer_size_bytes, BufferHandle, DeviceTag, ElementType, LayoutDescriptor,
    QuantizationDescriptor, Shape, SyncMode, MIN_BUFFER_ALIGNMENT,
};
use hurray_transcode::{
    plan, AlignedDestination, Error, Parameters, Planned, QuantizationScheme, ReadyPlan, RunReport,
    Target,
};

fn main() -> Result<(), Error> {
    per_tensor()?;
    per_channel()?;
    nf4()?;
    supplied_parameters()?;
    refusals()?;
    Ok(())
}

/// One scale and one zero point for the whole tensor, derived from its values.
fn per_tensor() -> Result<(), Error> {
    let values = [-0.84f32, -0.21, 0.0, 0.33, 0.61, 0.97];
    let source = float_tensor(vec![2, 3]);
    let data = f32_bytes(&values);

    // Symmetric: the zero point stays at zero, so dequantizing is a plain multiplication.
    let target = Target::quantization(QuantizationScheme::PerTensorAffine { symmetric: true })
        .with_element_type(ElementType::Int8);

    // Always a survey: the parameters are a function of the data, and a plan reads
    // descriptors only.
    let Planned::NeedsSurvey(survey) = plan(&source, &target)? else {
        unreachable!("a derived quantization surveys")
    };
    println!("per-tensor affine, derived");
    println!("  the survey will establish: {:?}", survey.questions());
    // Per-tensor affine carries its scale and zero point as descriptor *fields*, so there
    // is no output descriptor to publish until the survey has run.
    println!("  descriptors before the survey: {:?}", survey.outputs());

    let ready = survey.survey(&[&[&data]])?;
    let (buffers, report) = run(&ready, &[&data])?;
    let quanta: Vec<i8> = buffers[0].iter().map(|&b| b as i8).collect();
    println!("  values {values:?}");
    println!("  quanta {quanta:?}");
    // A derived scale covers the surveyed range by construction, so nothing clipped.
    println!("  saturated: {}", report.saturated_elements());

    let scheme = decode(&ready);
    if let QuantizationDescriptor::PerTensorAffine(q) = scheme {
        println!("  scale {:e}, zero point {}", q.scale(), q.zero_point());
    }

    // The round trip, through the specification's own dequantization formula: what came
    // back differs from what went in by at most half a quantum, which is what
    // round-to-nearest means.
    let back = dequantize(&ready, &buffers, values.len())?;
    println!("  back   {back:?}");
    println!();
    Ok(())
}

/// One scale per index along an axis, which is what a tensor of mixed magnitudes needs.
fn per_channel() -> Result<(), Error> {
    // Row 0 in the hundreds, row 1 in the thousandths.
    let values = [800.0f32, -400.0, 120.0, 0.004, -0.002, 0.001];
    let source = float_tensor(vec![2, 3]);
    let data = f32_bytes(&values);

    let target = Target::quantization(QuantizationScheme::PerChannelAffine {
        axis: 0,
        symmetric: true,
    })
    .with_element_type(ElementType::Int8);
    let ready = survey(&source, &target, &[&data])?;

    // Two buffers in the output's table: the data at index 0 and the scales at index 1,
    // where `quantization.md § Buffer Table Placement Rules` puts them.
    println!("per-channel affine, derived");
    println!(
        "  output buffers: {:?}",
        ready.outputs()[0]
            .buffers
            .iter()
            .map(|b| b.byte_size())
            .collect::<Vec<_>>()
    );

    let (buffers, _) = run(&ready, &[&data])?;
    let scales: Vec<f32> = buffers[1]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap_or([0; 4])))
        .collect();
    println!("  scales {scales:?}");

    let back = dequantize(&ready, &buffers, values.len())?;
    println!("  values {values:?}");
    println!("  back   {back:?}");
    // The small row survives: it was quantized against its own scale, not the tensor's.
    println!();
    Ok(())
}

/// NF4: the scale is the block's absolute maximum, and the quantum is a grid index.
fn nf4() -> Result<(), Error> {
    let values = [2.0f32, -2.0, 0.0, 1.0, -0.5, 0.25, 1.5, -1.25];
    let source = float_tensor(vec![8]);
    let data = f32_bytes(&values);

    let target = Target::quantization(QuantizationScheme::Nf4 {
        axis: 0,
        block_size: 8,
    })
    .with_element_type(ElementType::Uint4);
    let ready = survey(&source, &target, &[&data])?;
    let (buffers, report) = run(&ready, &[&data])?;

    println!("NF4, derived");
    println!("  values {values:?}");
    let back = dequantize(&ready, &buffers, values.len())?;
    println!("  back   {back:?}");
    // NF4 cannot clip: its grid spans [-1, 1] and the scale is the block's own absolute
    // maximum, so every value divides into that span.
    println!("  saturated: {}", report.saturated_elements());
    // The endpoints are exact — the grid's own ±1.0 and 0.0, times the block's maximum.
    println!(
        "  the block's extremes came back exactly: {} {}",
        back[0], back[1]
    );
    println!();
    Ok(())
}

/// Parameters the caller chose, which is where clipping becomes possible — and counted.
fn supplied_parameters() -> Result<(), Error> {
    // A percentile calibration that deliberately clips its outliers to ±1.0.
    let values = [0.0f32, 0.5, 1.0, 12.0, -9.0, 0.25];
    let source = float_tensor(vec![6]);
    let data = f32_bytes(&values);

    let target = Target::quantization_with_parameters(
        QuantizationScheme::PerTensorAffine { symmetric: true },
        Parameters::Tensor {
            scale: 1.0 / 127.0,
            zero_point: 0,
        },
    )
    .with_element_type(ElementType::Int8);
    let ready = survey(&source, &target, &[&data])?;
    let (buffers, report) = run(&ready, &[&data])?;

    println!("per-tensor affine, supplied");
    println!("  values {values:?}");
    let quanta: Vec<i8> = buffers[0].iter().map(|&b| b as i8).collect();
    println!("  quanta {quanta:?}");
    // Two: the values outside ±1.0. Not three — 1.0 itself maps to exactly 127, which is
    // representation rather than clipping.
    println!("  saturated: {} of 6", report.saturated_elements());
    println!();
    Ok(())
}

/// Four requests this crate declines, each for a different reason.
fn refusals() -> Result<(), Error> {
    println!("refusals");

    // 1. A quantization target with no storage type. A quantized tensor's `type_tag` *is*
    //    its storage type, and the source's own float type is one no scheme permits.
    let source = float_tensor(vec![4]);
    let no_storage = Target::quantization(QuantizationScheme::PerTensorAffine { symmetric: true });
    println!("  no storage type: {}", refusal(&source, &no_storage));

    // 2. A storage type the scheme forbids. NF4's storage is `uint4` and nothing else.
    let wrong_storage = Target::quantization(QuantizationScheme::Nf4 {
        axis: 0,
        block_size: 8,
    })
    .with_element_type(ElementType::Int8);
    let eight = float_tensor(vec![8]);
    println!("  wrong storage type: {}", refusal(&eight, &wrong_storage));

    // 3. Supplied parameters of the wrong length. Three channels need three scales, and
    //    this is caught at plan time, before the caller allocates anything.
    let wrong_count = Target::quantization_with_parameters(
        QuantizationScheme::PerChannelAffine {
            axis: 0,
            symmetric: true,
        },
        Parameters::PerSlot {
            scales: vec![1.0, 1.0],
            zero_points: Vec::new(),
        },
    )
    .with_element_type(ElementType::Int8);
    let three_rows = float_tensor(vec![3, 2]);
    println!(
        "  wrong parameter count: {}",
        refusal(&three_rows, &wrong_count)
    );

    // 4. A NaN. No scheme's storage represents one, and clamping it to a finite value
    //    would substitute a value the target never declared.
    let nan_target = Target::quantization(QuantizationScheme::PerTensorAffine { symmetric: true })
        .with_element_type(ElementType::Int8);
    let data = f32_bytes(&[1.0, f32::NAN, 0.5, 0.25]);
    if let Planned::NeedsSurvey(s) = plan(&source, &nan_target)? {
        match s.survey(&[&[&data]]) {
            Err(e) => println!("  a NaN in the data: {e}"),
            Ok(_) => println!("  a NaN in the data: accepted, which it should not be"),
        }
    }
    Ok(())
}

// ── Helpers ───────────────────────────────────────────────────────────────────

/// An unquantized row-major `float32` tensor.
fn float_tensor(dims: Vec<u64>) -> TensorDescriptor {
    let shape = Shape::new(dims).unwrap_or_else(|_| Shape::new(vec![1]).expect("rank 1"));
    let byte_size = buffer_size_bytes(
        ElementType::Float32,
        shape.element_count().unwrap_or_default(),
    );
    let buffer = BufferHandle::new(
        byte_size,
        MIN_BUFFER_ALIGNMENT,
        DeviceTag::Cpu,
        SyncMode::ProducerSynced,
    )
    .expect("a conforming buffer handle");
    TensorDescriptor::new(
        1,
        0,
        ElementType::Float32,
        shape,
        0,
        LayoutDescriptor::RowMajor,
        vec![buffer],
        None,
        None,
        None,
        None,
    )
    .expect("a conforming descriptor")
}

/// Plans and surveys, which every quantization needs.
fn survey(
    source: &TensorDescriptor,
    target: &Target,
    buffers: &[&[u8]],
) -> Result<ReadyPlan, Error> {
    match plan(source, target)? {
        Planned::Ready(ready) => Ok(ready),
        Planned::NeedsSurvey(survey) => survey.survey(&[buffers]),
    }
}

/// Allocates every destination the plan published and runs it: the data buffer first, then
/// the scheme's parameter buffers.
fn run(ready: &ReadyPlan, buffers: &[&[u8]]) -> Result<(Vec<Vec<u8>>, RunReport), Error> {
    let mut allocated = ready
        .destinations(0)
        .iter()
        .map(|&d| AlignedDestination::for_destination(d))
        .collect::<Result<Vec<_>, _>>()?;
    let mut slices: Vec<&mut [u8]> = allocated
        .iter_mut()
        .map(AlignedDestination::as_mut_slice)
        .collect();
    let report = ready.run(&[buffers], &mut [slices.as_mut_slice()])?;
    drop(slices);
    Ok((
        allocated.iter().map(|d| d.as_slice().to_vec()).collect(),
        report,
    ))
}

/// Reads a quantized output back as `float32`, through the specification's own formula.
fn dequantize(ready: &ReadyPlan, buffers: &[Vec<u8>], count: usize) -> Result<Vec<f32>, Error> {
    let views: Vec<&[u8]> = buffers.iter().map(Vec::as_slice).collect();
    let back = survey(
        &ready.outputs()[0],
        &Target::element_type(ElementType::Float32),
        &views,
    )?;
    let (out, _) = run(&back, &views)?;
    Ok((0..count)
        .map(|i| f32::from_le_bytes(out[0][i * 4..i * 4 + 4].try_into().unwrap_or([0; 4])))
        .collect())
}

/// The scheme an output descriptor carries.
fn decode(ready: &ReadyPlan) -> QuantizationDescriptor {
    let bytes = ready.outputs()[0]
        .quantization
        .as_ref()
        .expect("a quantized output");
    QuantizationDescriptor::decode(bytes)
        .expect("a scheme this crate encoded")
        .0
}

/// The message a refused plan gives, for printing.
fn refusal(source: &TensorDescriptor, target: &Target) -> String {
    match plan(source, target) {
        Err(e) => e.to_string(),
        Ok(_) => "accepted, which it should not be".to_string(),
    }
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
