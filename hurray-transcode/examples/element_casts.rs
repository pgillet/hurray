//! Converting a tensor's element type: `cargo run --example element_casts`
//!
//! Four things this prints, in order:
//!
//! 1. A widening cast — exact, so the statistics section survives it.
//! 2. A narrowing cast, with the three results a hardware cast would get wrong.
//! 3. A cast into `float4_e2m1`, which has no NaN and no infinity, so the data is
//!    surveyed before the conversion is allowed to run.
//! 4. A cast and a layout change in one pass.

use hurray_core::descriptor::{Statistics, StatisticsMask, TensorDescriptor};
use hurray_core::{
    buffer_size_bytes, BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode,
    MIN_BUFFER_ALIGNMENT,
};
use hurray_transcode::{plan, AlignedDestination, Error, Planned, ReadyPlan, Target};

fn main() -> Result<(), Error> {
    widening()?;
    narrowing()?;
    survey_gated()?;
    cast_and_layout()?;
    Ok(())
}

/// `float16` → `float32`: every value is representable, so nothing is lost and the
/// source's advisory statistics are carried through.
fn widening() -> Result<(), Error> {
    // Three float16 values: 1.0 (0x3C00), -2.5 (0xC100) and the smallest subnormal
    // (0x0001).
    let data: Vec<u8> = [0x3C00u16, 0xC100, 0x0001]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut source = descriptor(ElementType::Float16, vec![3])?;
    source = with_range(source, -2.5, 1.0)?;

    let Planned::Ready(ready) = plan(&source, &Target::element_type(ElementType::Float32))? else {
        unreachable!("float32 represents every float16 value, so there is nothing to survey");
    };
    let out = run(&ready, &data)?;
    let values: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap_or([0; 4])))
        .collect();
    println!("widening   float16 → float32: {values:?}");
    println!(
        "           statistics carried: value_max = {:?}",
        ready.outputs()[0].statistics.as_ref().map(|s| s.value_max)
    );
    Ok(())
}

/// `float32` → `float16`: the three cases where the specification's arithmetic and an
/// ordinary hardware cast part company.
fn narrowing() -> Result<(), Error> {
    let values: [f32; 4] = [
        65519.0,  // just below the overflow threshold: rounds to the largest finite value
        65520.0,  // the threshold itself: ties to even, which reaches infinity
        -1e-30,   // rounds to zero, and keeps its sign
        f32::NAN, // becomes one canonical pattern, payload and sign dropped
    ];
    let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let source = descriptor(ElementType::Float32, vec![4])?;
    let Planned::Ready(ready) = plan(&source, &Target::element_type(ElementType::Float16))? else {
        unreachable!("float16 has both non-finite values, so nothing needs establishing");
    };
    let out = run(&ready, &data)?;
    let words: Vec<String> = out
        .chunks_exact(2)
        .map(|c| format!("{:#06X}", u16::from_le_bytes([c[0], c[1]])))
        .collect();
    println!("narrowing  float32 → float16: {}", words.join(" "));
    println!("           65504, +inf, -0.0, canonical NaN — none of them a clamp");
    Ok(())
}

/// `float32` → `float4_e2m1`: MXFP4 has neither a NaN nor an infinity, so the conversion
/// is admissible only once the data is known to carry neither.
fn survey_gated() -> Result<(), Error> {
    let source = descriptor(ElementType::Float32, vec![5])?;
    let target = Target::element_type(ElementType::Float4E2M1);
    let Planned::NeedsSurvey(survey) = plan(&source, &target)? else {
        unreachable!("a target with no infinity must consult the data");
    };
    println!("survey     asks the data: {:?}", survey.questions());

    // Finite data: admissible. Five elements of four bits occupy three bytes, and the
    // final unused nibble is cleared.
    let finite: Vec<u8> = [0.5f32, 1.0, -1.5, 6.0, 0.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let ready = survey.survey(&[&[&finite]])?;
    let out = run(&ready, &finite)?;
    println!("           packed into {} bytes: {out:02X?}", out.len());

    // One infinity refuses it, and says where.
    let infinite: Vec<u8> = [0.5f32, 1.0, f32::INFINITY, 6.0, 0.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    match survey.survey(&[&[&infinite]]) {
        Err(Error::NonFiniteNotRepresentable { found, index }) => {
            println!("           refused: {found} at index {index:?}");
        }
        other => unreachable!("an infinity has no image in float4_e2m1: {other:?}"),
    }
    Ok(())
}

/// One pass, two conversions: `float32` row-major becomes `float16` column-major.
fn cast_and_layout() -> Result<(), Error> {
    let data: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let source = descriptor(ElementType::Float32, vec![2, 3])?;
    let target = Target::layout(LayoutDescriptor::ColMajor).with_element_type(ElementType::Float16);
    let Planned::Ready(ready) = plan(&source, &target)? else {
        unreachable!("neither half needs the data");
    };
    let out = run(&ready, &data)?;
    let words: Vec<String> = out
        .chunks_exact(2)
        .map(|c| format!("{:#06X}", u16::from_le_bytes([c[0], c[1]])))
        .collect();
    println!(
        "combined   float32 row-major → float16 column-major: {}",
        words.join(" ")
    );
    println!(
        "           {} bytes in, {} out",
        data.len(),
        ready.destinations(0)[0].byte_size
    );
    Ok(())
}

// ── Helpers ───────────────────────────────────────────────────────────────────

fn descriptor(ty: ElementType, dims: Vec<u64>) -> Result<TensorDescriptor, Error> {
    let shape = Shape::new(dims)?;
    let elements = shape.element_count().unwrap_or(0);
    let handle = BufferHandle::new(
        buffer_size_bytes(ty, elements),
        MIN_BUFFER_ALIGNMENT,
        DeviceTag::Cpu,
        SyncMode::ProducerSynced,
    )?;
    Ok(TensorDescriptor::new(
        1,
        0,
        ty,
        shape,
        0,
        LayoutDescriptor::RowMajor,
        vec![handle],
        None,
        None,
        None,
        None,
    )?)
}

/// The same descriptor, asserting a value range — the section a lossy cast would drop.
fn with_range(source: TensorDescriptor, min: f64, max: f64) -> Result<TensorDescriptor, Error> {
    Ok(TensorDescriptor::new(
        source.version_major,
        source.version_minor,
        source.element_type,
        source.shape.clone(),
        source.byte_offset,
        source.layout.clone(),
        source.buffers.clone(),
        None,
        None,
        Some(Statistics {
            computed_mask: StatisticsMask(StatisticsMask::VALUE_RANGE_VALID),
            nnz: 0,
            sparsity_ratio: 0.0,
            value_min: min,
            value_max: max,
            value_abs_max: max.abs().max(min.abs()),
            value_mean: 0.0,
            value_stddev: 0.0,
            nm_n: 0,
            nm_m: 0,
            has_nan: false,
            has_inf: false,
        }),
        None,
    )?)
}

fn run(ready: &ReadyPlan, data: &[u8]) -> Result<Vec<u8>, Error> {
    let mut out = AlignedDestination::for_destination(ready.destinations(0)[0])?;
    ready.run(&[&[data]], &mut [&mut [out.as_mut_slice()]])?;
    Ok(out.as_slice().to_vec())
}
