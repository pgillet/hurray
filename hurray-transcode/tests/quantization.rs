//! Quantization, both directions: a quantized tensor read as the float values it stands
//! for, and a float tensor encoded as the quanta a scheme's parameters scale.
//!
//! The arithmetic under test is each scheme's own § Dequantization Formula in
//! `docs/spec/quantization/`, and these tests are written against **it**:
//!
//! - **Expectations are hand-computed**, from the scale and zero point the fixture puts in
//!   the buffer, never by running the conversion twice. Where a scheme's own table is the
//!   definition — NF4's sixteen levels — the table is transcribed here from `nf4.md`
//!   rather than imported from `hurray-core`, so a wrong table cannot agree with itself.
//! - **The carrier is asserted as bits.** `float32` is what every formula produces and a
//!   `float64` target *widens* that result; recomputing the multiplication in `float64`
//!   would be more accurate and would be a different answer, so the test that separates
//!   them compares the exact `float64` bit pattern.
//! - **A refusal is asserted by its variant**, not by a message, and the plan-time ones are
//!   asserted to happen before any destination is allocated.

use hurray_core::descriptor::{Statistics, StatisticsMask, TensorDescriptor};
use hurray_core::layout::{StridedLayout, TiledLayout};
use hurray_core::{
    buffer_size_bytes, BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Mxfp, Nf4,
    PerBlockAffine, PerChannelAffine, PerTensorAffine, QuantizationDescriptor, Shape, SyncMode,
    MIN_BUFFER_ALIGNMENT,
};
use hurray_transcode::{
    plan, AlignedDestination, Error, Exhausted, Parameters, Planned, QuantizationScheme, ReadyPlan,
    RunReport, SurveyQuestion, Target,
};

// ── The specification's own NF4 table, transcribed from `nf4.md § Lookup Table` ──

// Transcribed with the specification's own digits, which is more precision than float32
// needs: the table is normative and "MUST be used verbatim", so the literals say what
// `nf4.md` says rather than the shortest form that round-trips.
#[allow(clippy::excessive_precision)]
const NF4_LEVELS: [f32; 16] = [
    -1.0,
    -0.696_192_800_998_687_7,
    -0.525_073_051_452_636_7,
    -0.394_917_488_098_144_53,
    -0.284_441_381_692_886_35,
    -0.184_773_430_228_233_34,
    -0.091_050_036_251_544_95,
    0.0,
    0.079_580_299_556_255_34,
    0.160_930_201_411_247_25,
    0.246_112_301_945_686_34,
    0.337_915_241_718_292_24,
    0.440_709_829_330_444_34,
    0.562_617_003_917_694_1,
    0.722_956_836_223_602_3,
    1.0,
];

// ── Fixtures ──────────────────────────────────────────────────────────────────

/// A row-major quantized tensor: a data buffer sized by core's own rule, then one buffer
/// per entry in `param_bytes`, in buffer-table order.
fn quantized(
    storage: ElementType,
    dims: Vec<u64>,
    scheme: &QuantizationDescriptor,
    param_bytes: &[u64],
) -> TensorDescriptor {
    quantized_with(
        storage,
        dims,
        scheme,
        param_bytes,
        None,
        LayoutDescriptor::RowMajor,
    )
}

fn quantized_with(
    storage: ElementType,
    dims: Vec<u64>,
    scheme: &QuantizationDescriptor,
    param_bytes: &[u64],
    statistics: Option<Statistics>,
    layout: LayoutDescriptor,
) -> TensorDescriptor {
    let shape = Shape::new(dims).unwrap();
    let data = buffer_size_bytes(storage, shape.element_count().unwrap());
    let buffers: Vec<BufferHandle> = std::iter::once(data)
        .chain(param_bytes.iter().copied())
        .map(|byte_size| {
            BufferHandle::new(
                byte_size,
                MIN_BUFFER_ALIGNMENT,
                DeviceTag::Cpu,
                SyncMode::ProducerSynced,
            )
            .unwrap()
        })
        .collect();
    TensorDescriptor::new(
        1,
        0,
        storage,
        shape,
        0,
        layout,
        buffers,
        Some(scheme.encode_to_vec()),
        None,
        statistics,
        None,
    )
    .unwrap()
}

/// Plans a conversion and runs it, surveying first where the plan asks for it — which a
/// scheme keeping its parameters in buffers always does, since their *values* are data.
fn convert(source: &TensorDescriptor, target: &Target, buffers: &[&[u8]]) -> (Vec<u8>, ReadyPlan) {
    let ready = ready(source, target, buffers);
    let out = run(&ready, buffers).0;
    (out, ready)
}

fn ready(source: &TensorDescriptor, target: &Target, buffers: &[&[u8]]) -> ReadyPlan {
    match plan(source, target).expect("a plannable conversion") {
        Planned::Ready(ready) => ready,
        Planned::NeedsSurvey(survey) => survey
            .survey(&[buffers])
            .expect("conforming parameters and representable values"),
    }
}

fn run(ready: &ReadyPlan, buffers: &[&[u8]]) -> (Vec<u8>, RunReport) {
    let mut out = AlignedDestination::for_destination(ready.destinations(0)[0]).unwrap();
    let report = ready
        .run(&[buffers], &mut [&mut [out.as_mut_slice()]])
        .expect("a validated destination");
    (out.as_slice().to_vec(), report)
}

fn f32_at(bytes: &[u8], index: usize) -> f32 {
    f32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap())
}

fn f64_at(bytes: &[u8], index: usize) -> f64 {
    f64::from_le_bytes(bytes[index * 8..index * 8 + 8].try_into().unwrap())
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn i32_bytes(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Two `uint4` elements to a byte: element `2k` in the low nibble
/// (`element-types.md § Sub-Byte Types`).
fn nibbles(values: &[u8]) -> Vec<u8> {
    values
        .chunks(2)
        .map(|pair| pair[0] | (pair.get(1).copied().unwrap_or(0) << 4))
        .collect()
}

// ── The formulas ──────────────────────────────────────────────────────────────

#[test]
fn per_tensor_affine_applies_one_scale_and_zero_point_to_every_element() {
    // scale 0.5, zero point -3: both exact in float32, so the expectations are exact
    // decimals rather than bit patterns.
    let scheme = QuantizationDescriptor::PerTensorAffine(PerTensorAffine::new(0.5, -3).unwrap());
    let source = quantized(ElementType::Int8, vec![2, 3], &scheme, &[]);
    let data: Vec<u8> = vec![0i8, 1, -1, 5, -128, 127]
        .into_iter()
        .map(|q| q as u8)
        .collect();

    let (out, ready) = convert(
        &source,
        &Target::element_type(ElementType::Float32),
        &[&data],
    );

    assert_eq!(ready.outputs()[0].element_type, ElementType::Float32);
    // The quantization section is gone: the output is an ordinary float tensor, and its
    // buffer table has nothing but its data.
    assert!(ready.outputs()[0].quantization.is_none());
    assert_eq!(ready.outputs()[0].buffers.len(), 1);
    for (index, q) in [0i32, 1, -1, 5, -128, 127].into_iter().enumerate() {
        assert_eq!(
            f32_at(&out, index),
            0.5 * (q - (-3)) as f32,
            "element {index}"
        );
    }
}

#[test]
fn per_channel_affine_applies_each_channel_s_own_parameters() {
    // Axis 0 of a 2×3 tensor: two channels, each a row.
    let scheme = QuantizationDescriptor::PerChannelAffine(
        PerChannelAffine::new_asymmetric(0, 1, 2).unwrap(),
    );
    let source = quantized(ElementType::Uint8, vec![2, 3], &scheme, &[2 * 4, 2 * 4]);
    let data = vec![10u8, 20, 30, 40, 50, 60];
    let scales = f32_bytes(&[0.25, 2.0]);
    let zero_points = i32_bytes(&[8, 100]);

    let (out, _) = convert(
        &source,
        &Target::element_type(ElementType::Float32),
        &[&data, &scales, &zero_points],
    );

    for (index, q) in [10i32, 20, 30].into_iter().enumerate() {
        assert_eq!(f32_at(&out, index), 0.25 * (q - 8) as f32, "row 0, {index}");
    }
    for (index, q) in [40i32, 50, 60].into_iter().enumerate() {
        assert_eq!(
            f32_at(&out, 3 + index),
            2.0 * (q - 100) as f32,
            "row 1, {index}"
        );
    }
}

#[test]
fn per_channel_affine_indexes_the_axis_it_names_and_not_the_first_one() {
    // Axis 1 of the same 2×3 tensor: three channels, each a column. A scheme that keyed
    // on the wrong axis would still read three scales and apply them to the wrong
    // elements, so the two rows carry different quanta.
    let scheme =
        QuantizationDescriptor::PerChannelAffine(PerChannelAffine::new_symmetric(1, 1).unwrap());
    let source = quantized(ElementType::Int8, vec![2, 3], &scheme, &[3 * 4]);
    let data: Vec<u8> = vec![1i8, 2, 3, 4, 5, 6]
        .into_iter()
        .map(|q| q as u8)
        .collect();
    let scales = f32_bytes(&[1.0, 10.0, 100.0]);

    let (out, _) = convert(
        &source,
        &Target::element_type(ElementType::Float32),
        &[&data, &scales],
    );

    // A symmetric scheme's zero point is implicitly zero, with no buffer for it.
    assert_eq!(f32_at(&out, 0), 1.0);
    assert_eq!(f32_at(&out, 1), 20.0);
    assert_eq!(f32_at(&out, 2), 300.0);
    assert_eq!(f32_at(&out, 3), 4.0);
    assert_eq!(f32_at(&out, 4), 50.0);
    assert_eq!(f32_at(&out, 5), 600.0);
}

#[test]
fn per_block_affine_blocks_along_the_quantized_axis_at_every_outer_position() {
    // Shape [2, 8] with block_size 4 along axis 1: four blocks, in the order
    // `outer * num_blocks_per_axis + i_axis / block_size`
    // (`per-block-affine.md § Block Layout`).
    let scheme = QuantizationDescriptor::PerBlockAffine(
        PerBlockAffine::new_symmetric(1, 4, 1, ElementType::Float32).unwrap(),
    );
    let source = quantized(ElementType::Int8, vec![2, 8], &scheme, &[4 * 4]);
    let data: Vec<u8> = (1..=16u8).collect();
    let scales = f32_bytes(&[1.0, 2.0, 4.0, 8.0]);

    let (out, _) = convert(
        &source,
        &Target::element_type(ElementType::Float32),
        &[&data, &scales],
    );

    for (index, q) in (1..=16i32).enumerate() {
        let block = index / 4;
        let scale = f32::from(1u8 << block);
        assert_eq!(f32_at(&out, index), scale * q as f32, "element {index}");
    }
}

#[test]
fn a_per_block_scale_may_be_float16_and_is_widened_losslessly() {
    // `scale_type_tag` is one of three for per-block affine alone, and a float16 scale is
    // widened to float32 before the multiplication. 0.25 and 48.0 are exact in float16.
    let scheme = QuantizationDescriptor::PerBlockAffine(
        PerBlockAffine::new_symmetric(0, 2, 1, ElementType::Float16).unwrap(),
    );
    let source = quantized(ElementType::Int8, vec![4], &scheme, &[2 * 2]);
    let data: Vec<u8> = vec![2i8, 4, 6, 8].into_iter().map(|q| q as u8).collect();
    // float16 0.25 = 0x3400, 48.0 = 0x5200.
    let scales: Vec<u8> = [0x3400u16, 0x5200]
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();

    let (out, _) = convert(
        &source,
        &Target::element_type(ElementType::Float32),
        &[&data, &scales],
    );

    assert_eq!(f32_at(&out, 0), 0.5);
    assert_eq!(f32_at(&out, 1), 1.0);
    assert_eq!(f32_at(&out, 2), 288.0);
    assert_eq!(f32_at(&out, 3), 384.0);
}

#[test]
fn the_scale_and_zero_point_arrays_may_share_one_buffer_entry() {
    // `quantization.md § Buffer Table Placement Rules` rule 3: one entry holding the
    // concatenation `[scales | zero_points]`, expressed by writing the same index into
    // both fields.
    let scheme = QuantizationDescriptor::PerChannelAffine(
        PerChannelAffine::new_asymmetric(0, 1, 1).unwrap(),
    );
    let source = quantized(ElementType::Uint8, vec![2, 2], &scheme, &[2 * 4 + 2 * 4]);
    let data = vec![4u8, 6, 8, 10];
    let mut shared = f32_bytes(&[0.5, 0.25]);
    shared.extend(i32_bytes(&[4, 2]));

    let (out, _) = convert(
        &source,
        &Target::element_type(ElementType::Float32),
        &[&data, &shared],
    );

    assert_eq!(f32_at(&out, 0), 0.0); // 0.5 * (4 - 4)
    assert_eq!(f32_at(&out, 1), 1.0); // 0.5 * (6 - 4)
    assert_eq!(f32_at(&out, 2), 1.5); // 0.25 * (8 - 2)
    assert_eq!(f32_at(&out, 3), 2.0); // 0.25 * (10 - 2)
}

#[test]
fn nf4_reads_the_format_s_own_grid() {
    // Every one of the sixteen codes, against the table transcribed from the
    // specification at the top of this file.
    let scheme = QuantizationDescriptor::Nf4(Nf4::new(0, 8, 1).unwrap());
    let source = quantized(ElementType::Uint4, vec![16], &scheme, &[2 * 4]);
    let data = nibbles(&(0..16u8).collect::<Vec<_>>());
    let scales = f32_bytes(&[2.0, 0.5]);

    let (out, _) = convert(
        &source,
        &Target::element_type(ElementType::Float32),
        &[&data, &scales],
    );

    for (q, &level) in NF4_LEVELS.iter().enumerate() {
        let scale = if q < 8 { 2.0 } else { 0.5 };
        assert_eq!(f32_at(&out, q), scale * level, "code {q}");
    }
}

#[test]
fn mxfp_scales_a_float_storage_block_by_a_shared_power_of_two() {
    // `e = 130` is `2^3 = 8`; `e = 125` is `2^-2 = 0.25`.
    let scheme = QuantizationDescriptor::Mxfp(Mxfp::new(0, 16, 1).unwrap());
    let source = quantized(ElementType::Float8E4M3, vec![32], &scheme, &[2]);
    // float8_e4m3: 0x38 = 1.0, 0x40 = 2.0, 0x3C = 1.5, 0xB8 = -1.0.
    let mut data = vec![0x38u8; 16];
    data[1] = 0x40;
    data[2] = 0x3C;
    data[3] = 0xB8;
    data.extend(std::iter::repeat_n(0x38u8, 16));
    let scales = vec![130u8, 125];

    let (out, _) = convert(
        &source,
        &Target::element_type(ElementType::Float32),
        &[&data, &scales],
    );

    assert_eq!(f32_at(&out, 0), 8.0);
    assert_eq!(f32_at(&out, 1), 16.0);
    assert_eq!(f32_at(&out, 2), 12.0);
    assert_eq!(f32_at(&out, 3), -8.0);
    assert_eq!(f32_at(&out, 16), 0.25);
}

#[test]
fn mxfp_integer_storage_is_the_same_formula_over_an_integer_value() {
    // MXINT8: the shared exponent times the signed integer value.
    let scheme = QuantizationDescriptor::Mxfp(Mxfp::new(0, 16, 1).unwrap());
    let source = quantized(ElementType::Int8, vec![16], &scheme, &[1]);
    let data: Vec<u8> = (0..16i8).map(|q| (q - 8) as u8).collect();
    let scales = vec![129u8]; // 2^2 = 4

    let (out, _) = convert(
        &source,
        &Target::element_type(ElementType::Float32),
        &[&data, &scales],
    );

    for (index, q) in (-8i32..8).enumerate() {
        assert_eq!(f32_at(&out, index), 4.0 * q as f32, "element {index}");
    }
}

// ── The carrier ───────────────────────────────────────────────────────────────

#[test]
fn a_float64_target_widens_the_float32_result_rather_than_recomputing_it() {
    // The one assertion that separates "widen the float32 result" from "recompute the
    // multiplication in float64". With scale = float32(0.1) and q - z = 3:
    //
    //   float32:  0.1f32 * 3 → 0x3E99999A, widened to 0x3FD3333340000000
    //   float64:  0.1f32 as f64 * 3 →        0x3FD3333338000000
    //
    // The second is the more accurate answer and the wrong one: it is not the value the
    // specification defines, and every other implementation would disagree with it
    // (ADR-044 § 15).
    let scheme = QuantizationDescriptor::PerTensorAffine(PerTensorAffine::new(0.1, 0).unwrap());
    let source = quantized(ElementType::Int8, vec![1], &scheme, &[]);

    let (out, _) = convert(
        &source,
        &Target::element_type(ElementType::Float64),
        &[&[3u8]],
    );

    assert_eq!(f64_at(&out, 0).to_bits(), 0x3FD3_3333_4000_0000);
    assert_ne!(f64_at(&out, 0).to_bits(), 0x3FD3_3333_3800_0000);
}

#[test]
fn dequantization_to_a_float32_or_float64_target_carries_the_statistics() {
    // ADR-044 § 7: the section's fields are properties of the *logical value*, which a
    // dequantization to the type its formula produces reproduces exactly — so an exact
    // plan carries the section through, mask and all, and a narrowing one drops it.
    let statistics = Statistics {
        computed_mask: StatisticsMask(StatisticsMask::VALUE_RANGE_VALID),
        nnz: 0,
        sparsity_ratio: 0.0,
        value_min: -8.0,
        value_max: 8.0,
        value_abs_max: 8.0,
        value_mean: 0.0,
        value_stddev: 0.0,
        nm_n: 0,
        nm_m: 0,
        has_nan: false,
        has_inf: false,
    };
    let scheme = QuantizationDescriptor::PerTensorAffine(PerTensorAffine::new(1.0, 0).unwrap());
    let source = quantized_with(
        ElementType::Int8,
        vec![4],
        &scheme,
        &[],
        Some(statistics),
        LayoutDescriptor::RowMajor,
    );

    for (target, carried) in [
        (ElementType::Float32, true),
        (ElementType::Float64, true),
        (ElementType::Float16, false),
        (ElementType::BFloat16, false),
    ] {
        let Planned::Ready(ready) = plan(&source, &Target::element_type(target)).unwrap() else {
            panic!("no survey is needed for {target}");
        };
        assert_eq!(
            ready.outputs()[0].statistics.is_some(),
            carried,
            "statistics on a {target} output"
        );
    }
}

// ── Composition ───────────────────────────────────────────────────────────────

#[test]
fn dequantization_composes_with_a_layout_change_in_one_pass() {
    let scheme =
        QuantizationDescriptor::PerChannelAffine(PerChannelAffine::new_symmetric(0, 1).unwrap());
    let source = quantized(ElementType::Int8, vec![2, 3], &scheme, &[2 * 4]);
    let data: Vec<u8> = vec![1i8, 2, 3, 4, 5, 6]
        .into_iter()
        .map(|q| q as u8)
        .collect();
    let scales = f32_bytes(&[1.0, 10.0]);

    let (out, ready) = convert(
        &source,
        &Target::element_type(ElementType::Float32).with_layout(LayoutDescriptor::ColMajor),
        &[&data, &scales],
    );

    assert_eq!(ready.outputs()[0].layout, LayoutDescriptor::ColMajor);
    // Column-major: [0,0], [1,0], [0,1], [1,1], [0,2], [1,2] — with row 1's scale of 10.
    assert_eq!(
        (0..6).map(|i| f32_at(&out, i)).collect::<Vec<_>>(),
        vec![1.0, 40.0, 2.0, 50.0, 3.0, 60.0]
    );
}

#[test]
fn dequantization_composes_with_a_reversed_axis() {
    // A negative stride, which is where the source's base address is not the lowest
    // address it reads — composed with a per-block scheme, whose block index is a property
    // of the logical index and not of the address.
    let scheme = QuantizationDescriptor::PerBlockAffine(
        PerBlockAffine::new_symmetric(0, 2, 1, ElementType::Float32).unwrap(),
    );
    let source = quantized(ElementType::Int8, vec![4], &scheme, &[2 * 4]);
    let data: Vec<u8> = vec![1i8, 2, 3, 4].into_iter().map(|q| q as u8).collect();
    let scales = f32_bytes(&[1.0, 100.0]);
    let reversed = LayoutDescriptor::Strided(StridedLayout::new(vec![-1]));

    let (out, _) = convert(
        &source,
        &Target::element_type(ElementType::Float32).with_layout(reversed),
        &[&data, &scales],
    );

    // Logical [0] and [1] are block 0, [2] and [3] block 1; the destination stores them in
    // reverse order, so its first element is logical [3].
    assert_eq!(
        (0..4).map(|i| f32_at(&out, i)).collect::<Vec<_>>(),
        vec![400.0, 300.0, 2.0, 1.0]
    );
}

#[test]
fn dequantization_into_a_packed_float_clears_the_unused_tail_bits() {
    // NF4 into `float4_e2m1`: a packed destination, one work item, and the final group's
    // unused bits cleared as `element-types.md` requires. NF4 needs no survey for a target
    // with neither a NaN nor an infinity — its grid is bounded by its own scale.
    let scheme = QuantizationDescriptor::Nf4(Nf4::new(0, 8, 1).unwrap());
    let source = quantized(ElementType::Uint4, vec![8], &scheme, &[4]);
    // Codes 15 (1.0), 7 (0.0), 0 (-1.0), 15, then four more zeros.
    let data = nibbles(&[15, 7, 0, 15, 7, 7, 7, 7]);
    let scales = f32_bytes(&[2.0]);

    let (out, ready) = convert(
        &source,
        &Target::element_type(ElementType::Float4E2M1),
        &[&data, &scales],
    );

    assert_eq!(
        ready.work_item_count(),
        1,
        "a packed destination is one item"
    );
    // float4_e2m1: 2.0 is 0x4, 0.0 is 0x0, -2.0 is 0xC.
    assert_eq!(out[0] & 0x0F, 0x4);
    assert_eq!(out[0] >> 4, 0x0);
    assert_eq!(out[1] & 0x0F, 0xC);
    assert_eq!(out[1] >> 4, 0x4);
}

#[test]
fn dequantization_composes_with_a_padded_layout() {
    // A tiled destination, whose addressing is separable rather than affine — the other
    // dispatch path — and which holds whole tiles, so the destination is larger than the
    // tensor and its padding is left as the caller allocated it.
    let scheme =
        QuantizationDescriptor::PerChannelAffine(PerChannelAffine::new_symmetric(0, 1).unwrap());
    let source = quantized(ElementType::Int8, vec![2, 3], &scheme, &[2 * 4]);
    let data: Vec<u8> = vec![1i8, 2, 3, 4, 5, 6]
        .into_iter()
        .map(|q| q as u8)
        .collect();
    let scales = f32_bytes(&[1.0, 10.0]);
    let tiled = LayoutDescriptor::Tiled(Box::new(
        TiledLayout::new(vec![2, 2], 0x01, 0x01, None, None, None).unwrap(),
    ));

    let ready = ready(
        &source,
        &Target::element_type(ElementType::Float32).with_layout(tiled),
        &[&data, &scales],
    );
    // Two tiles of 2×2 for a 2×3 tensor: eight float32 slots for six elements.
    assert_eq!(ready.destinations(0)[0].byte_size, 8 * 4);

    let destination = ready.destinations(0)[0];
    let mut out = AlignedDestination::zeroed(destination.byte_size, destination.alignment).unwrap();
    ready
        .run(&[&[&data, &scales]], &mut [&mut [out.as_mut_slice()]])
        .unwrap();

    // Tile (0,0) holds [0,0], [0,1], [1,0], [1,1]; tile (0,1) holds [0,2] and [1,2] with
    // its other two cells unaddressed.
    let values: Vec<f32> = (0..8).map(|i| f32_at(out.as_slice(), i)).collect();
    assert_eq!(values[..4], [1.0, 2.0, 40.0, 50.0]);
    assert_eq!(values[4], 3.0);
    assert_eq!(values[6], 60.0);
}

#[test]
fn dequantization_composes_with_a_requested_placement() {
    // The page claims one pass converts the element type, the layout *and* the placement;
    // this is the placement half, which nothing else here exercises. The tensor is asked
    // for at a page-aligned buffer and 64 bytes above its base.
    let scheme = QuantizationDescriptor::PerTensorAffine(PerTensorAffine::new(0.5, 0).unwrap());
    let source = quantized(ElementType::Int8, vec![4], &scheme, &[]);
    let data: Vec<u8> = vec![2i8, 4, 6, 8].into_iter().map(|q| q as u8).collect();

    let Planned::Ready(ready) = plan(
        &source,
        &Target::element_type(ElementType::Float32)
            .with_alignment(hurray_core::PAGE_ALIGNMENT)
            .with_byte_offset(64),
    )
    .unwrap() else {
        panic!("no survey is needed");
    };

    let destination = ready.destinations(0)[0];
    assert_eq!(destination.alignment, hurray_core::PAGE_ALIGNMENT);
    // 64 bytes of slack below the tensor, then four float32 elements.
    assert_eq!(destination.byte_size, 64 + 4 * 4);
    assert_eq!(ready.outputs()[0].byte_offset, 64);

    let mut out = AlignedDestination::zeroed(destination.byte_size, destination.alignment).unwrap();
    ready
        .run(&[&[&data]], &mut [&mut [out.as_mut_slice()]])
        .unwrap();

    // The slack is the caller's, left as allocated; the values start at the offset.
    assert!(out.as_slice()[..64].iter().all(|&b| b == 0));
    let values: Vec<f32> = out.as_slice()[64..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(values, vec![1.0, 2.0, 3.0, 4.0]);
}

// ── Surveys ───────────────────────────────────────────────────────────────────

#[test]
fn an_affine_scheme_is_gated_only_on_the_infinity_its_multiply_can_reach() {
    // float8_e4m3 has a NaN and no infinity. An affine scheme cannot produce a NaN — a
    // finite non-zero scale times an integer difference — but it can overflow to an
    // infinity, so exactly one of the two questions is asked.
    let scheme = QuantizationDescriptor::PerTensorAffine(PerTensorAffine::new(1e38, 0).unwrap());
    let source = quantized(ElementType::Int8, vec![2], &scheme, &[]);

    let Planned::NeedsSurvey(survey) =
        plan(&source, &Target::element_type(ElementType::Float8E4M3)).unwrap()
    else {
        panic!("a target without an infinity gates an affine scheme");
    };
    assert_eq!(
        survey.questions(),
        [SurveyQuestion::NonFiniteValues {
            nan: false,
            infinity: true,
            carrier: false
        }]
    );

    // 1e38 * 1 is finite; 1e38 * 100 is not.
    assert!(survey.survey(&[&[&[1u8, 0]]]).is_ok());
    let refused = survey.survey(&[&[&[1u8, 100]]]).unwrap_err();
    assert!(
        matches!(&refused, Error::NonFiniteNotRepresentable { index, .. } if *index == vec![1]),
        "got {refused:?}"
    );
}

#[test]
fn mxfp_storage_that_holds_a_nan_gates_on_it() {
    // The one scheme whose storage can carry a NaN: MXFP over a float8 type. A float6
    // target has neither a NaN nor an infinity, so both questions are asked.
    let scheme = QuantizationDescriptor::Mxfp(Mxfp::new(0, 16, 1).unwrap());
    let source = quantized(ElementType::Float8E4M3, vec![16], &scheme, &[1]);
    let mut data = vec![0x38u8; 16]; // 1.0
    let scales = vec![127u8]; // 2^0

    let Planned::NeedsSurvey(survey) =
        plan(&source, &Target::element_type(ElementType::Float6E2M3)).unwrap()
    else {
        panic!("a float6 target gates on both values");
    };
    assert_eq!(
        survey.questions(),
        [
            SurveyQuestion::QuantizationParameters,
            SurveyQuestion::NonFiniteValues {
                nan: true,
                infinity: true,
                carrier: false
            }
        ]
    );
    assert!(survey.survey(&[&[&data, &scales]]).is_ok());

    data[5] = 0x7F; // float8_e4m3's canonical NaN
    let refused = survey.survey(&[&[&data, &scales]]).unwrap_err();
    assert!(
        matches!(&refused, Error::NonFiniteNotRepresentable { found, index } if *found == "a NaN" && *index == vec![5]),
        "got {refused:?}"
    );
}

#[test]
fn nf4_asks_about_its_parameters_and_never_about_its_values() {
    // NF4's grid lies in `[-1, 1]` and its scale is finite, so no value it produces can be
    // a NaN or an infinity — even `float4_e2m1`, which represents neither, needs no
    // question about the data. What remains is the scale array itself, which is data like
    // any other.
    let scheme = QuantizationDescriptor::Nf4(Nf4::new(0, 8, 1).unwrap());
    let source = quantized(ElementType::Uint4, vec![8], &scheme, &[4]);
    let Planned::NeedsSurvey(survey) =
        plan(&source, &Target::element_type(ElementType::Float4E2M1)).unwrap()
    else {
        panic!("the scale array is surveyed");
    };
    assert_eq!(survey.questions(), [SurveyQuestion::QuantizationParameters]);
}

// ── Broadcast collapse: which values count as repeating ──────────────────────

/// A 2×2 per-tensor affine tensor whose target collapses axis 0, surveyed against `data`.
fn collapse_survey(scale: f32, data: &[u8]) -> Result<(), Error> {
    let scheme = QuantizationDescriptor::PerTensorAffine(PerTensorAffine::new(scale, 0).unwrap());
    let source = quantized(ElementType::Int8, vec![2, 2], &scheme, &[]);
    let collapsed = LayoutDescriptor::Strided(StridedLayout::new(vec![0, 1]));
    let Planned::NeedsSurvey(survey) = plan(
        &source,
        &Target::element_type(ElementType::Float32).with_layout(collapsed),
    )
    .unwrap() else {
        panic!("collapsing a real axis is admissible only if the data repeats");
    };
    assert_eq!(
        survey.questions(),
        [SurveyQuestion::BroadcastRepetition { axes: vec![0] }]
    );
    survey.survey(&[&[data]]).map(|_| ())
}

#[test]
fn a_collapse_asks_for_logical_equality_of_the_dequantized_values() {
    // `data-model.md § Logical Value and Logical Equality` defines what "repeats" means,
    // and it is neither `==` nor bit equality. Here the question is asked of the values
    // the formula produces, not of the stored quanta.

    // Equal values repeat, whatever the quanta: both rows dequantize to [1.0, 2.0].
    assert!(collapse_survey(0.5, &[2, 4, 2, 4]).is_ok());

    // Different values do not.
    let refused = collapse_survey(0.5, &[2, 4, 2, 6]).unwrap_err();
    assert!(
        matches!(&refused, Error::RepetitionNotHeld { dim: 0, index } if *index == vec![1, 1]),
        "got {refused:?}"
    );
}

/// Under a negative affine scale **no** quantum denotes `+0.0`, which is what makes
/// `memory-layout.md § Stored Entries and nnz`'s refusal rule necessary rather than
/// cautious: an unstored sparse coordinate denotes `+0.0`, and such a representation has no
/// storage image for it. Every one of the 256 `uint8` quanta is checked, because "the zero
/// point is the zero quantum" is exactly the kind of claim that holds for the parameters one
/// has in mind (PR #338's round-2 review, finding H338-01).
#[test]
fn a_negative_scale_leaves_positive_zero_unrepresentable() {
    let scheme = QuantizationDescriptor::PerTensorAffine(PerTensorAffine::new(-1.0, 3).unwrap());
    let source = quantized(ElementType::Uint8, vec![256], &scheme, &[]);
    let quanta: Vec<u8> = (0..=255).collect();
    let (out, _) = convert(
        &source,
        &Target::element_type(ElementType::Float32),
        &[&quanta],
    );
    let zeros: Vec<usize> = (0..256).filter(|&i| f32_at(&out, i) == 0.0).collect();
    assert_eq!(
        zeros,
        vec![3],
        "only the quantum equal to the zero point is zero"
    );
    assert!(
        f32_at(&out, 3).is_sign_negative(),
        "and a negative scale makes that zero negative: -1.0 * (+0.0)"
    );
}

#[test]
fn a_negative_scale_produces_a_negative_zero_and_every_nan_collapses_as_one_value() {
    // **A negative zero is a value a dequantization reaches**, which is what makes the
    // signed-zero half of logical equality more than theoretical: the quantum `-0` does
    // not exist in two's complement, so a negative *scale* is the way there. Whether two
    // such zeros of opposite sign may be collapsed together is
    // `a_collapse_over_zeros_is_refused_when_the_scales_differ_in_sign` below — this half
    // only establishes that the value arrives, sign intact.
    let scheme = QuantizationDescriptor::PerTensorAffine(PerTensorAffine::new(-0.5, 0).unwrap());
    let source = quantized(ElementType::Int8, vec![2], &scheme, &[]);
    let (out, _) = convert(
        &source,
        &Target::element_type(ElementType::Float32),
        &[&[0u8, 2]],
    );
    assert!(
        f32_at(&out, 0).is_sign_negative(),
        "-0.5 * 0 is a negative zero"
    );
    assert_eq!(f32_at(&out, 0), 0.0);

    // **All NaNs are one value**, whatever their sign or payload — so an MXFP block
    // holding two differently-signed NaNs repeats. Whether the two reach the comparison
    // with different bits is the host's business: this crate's arithmetic drops a NaN's
    // payload, so only the sign can vary, and whether a `float32` multiply preserves it
    // is implementation-defined. What this test pins is the user-visible answer — the
    // collapse is accepted — while `logical_equality_is_neither_numeric_nor_bitwise` in
    // `remap.rs` checks the rule itself, where the NaN arm is reachable on every host.
    let scheme = QuantizationDescriptor::Mxfp(Mxfp::new(1, 16, 1).unwrap());
    let source = quantized(ElementType::Float8E4M3, vec![2, 16], &scheme, &[2]);
    let mut data = vec![0x38u8; 32]; // 1.0 everywhere
    data[3] = 0x7F; // float8_e4m3's canonical NaN, positive
    data[19] = 0xFF; // the same NaN, negative — one logical value, two encodings
    let scales = vec![127u8, 127];
    let collapsed = LayoutDescriptor::Strided(StridedLayout::new(vec![0, 1]));
    let Planned::NeedsSurvey(survey) = plan(
        &source,
        &Target::element_type(ElementType::Float32).with_layout(collapsed),
    )
    .unwrap() else {
        panic!("a collapse is survey-gated");
    };
    survey
        .survey(&[&[&data, &scales]])
        .expect("two NaNs are one logical value, so the axis repeats");
}

#[test]
fn a_collapse_compares_infinities_as_the_values_they_are() {
    // An infinity is an ordinary value here: two of the same sign repeat, and a sign
    // difference does not. The scale overflows the float32 multiply, which is the only way
    // an affine scheme reaches one.
    let scheme = QuantizationDescriptor::PerTensorAffine(PerTensorAffine::new(1e38, 0).unwrap());
    let source = quantized(ElementType::Int8, vec![2, 2], &scheme, &[]);
    let collapsed = LayoutDescriptor::Strided(StridedLayout::new(vec![0, 1]));
    let Planned::NeedsSurvey(survey) = plan(
        &source,
        &Target::element_type(ElementType::Float32).with_layout(collapsed),
    )
    .unwrap() else {
        panic!("a collapse is survey-gated");
    };

    // +inf over both rows: one value, so the axis repeats.
    survey
        .survey(&[&[&[100u8, 100, 100, 100]]])
        .expect("the same infinity repeats");

    // +inf against -inf: two values.
    let refused = survey.survey(&[&[&[100u8, 100, 156, 100]]]).unwrap_err();
    assert!(
        matches!(&refused, Error::RepetitionNotHeld { dim: 0, .. }),
        "got {refused:?}"
    );
}

// ── Refusals, and data that contradicts its descriptor ────────────────────────

#[test]
fn a_partial_trailing_block_dequantizes_from_the_layout_s_own_addresses() {
    // `shape[axis] = 6` with `block_size = 4`: one full block and one holding two valid
    // elements. `quantization.md § Partial Block Policy` permits it for per-block affine
    // and NF4, and `per-block-affine.md § Partial Trailing Blocks` settles what it costs —
    // nothing: "a block is a group of logical indices. It imposes no storage arrangement
    // of its own", so every element's address comes from the layout exactly as for an
    // unquantized tensor and the partial block needs no storage beyond its valid elements.
    //
    // This crate refused the case while that was an open question ([#318], closed by the
    // rule above). The scale array holds one entry per block, the partial one included.
    let scheme = QuantizationDescriptor::PerBlockAffine(
        PerBlockAffine::new_symmetric(0, 4, 1, ElementType::Float32).unwrap(),
    );
    let source = quantized(ElementType::Int8, vec![6], &scheme, &[2 * 4]);
    let data = [1i8, 2, 3, 4, 5, 6].map(|q| q as u8);
    let scales = f32_bytes(&[2.0, 10.0]);

    let (out, _) = convert(
        &source,
        &Target::element_type(ElementType::Float32),
        &[&data, &scales],
    );
    // The first four elements take block 0's scale and the last two block 1's, with no
    // gap between them: `[0]` through `[3]` are 2.0 times their quanta, `[4]` and `[5]`
    // are 10.0 times theirs.
    for (i, expected) in [2.0f32, 4.0, 6.0, 8.0, 50.0, 60.0].iter().enumerate() {
        assert_eq!(f32_at(&out, i), *expected, "element {i}");
    }
}

#[test]
fn a_whole_block_axis_dequantizes_block_by_block() {
    // The companion to the partial case above: eight elements in blocks of four, where
    // every block is full.
    let scheme = QuantizationDescriptor::PerBlockAffine(
        PerBlockAffine::new_symmetric(0, 4, 1, ElementType::Float32).unwrap(),
    );
    let source = quantized(ElementType::Int8, vec![8], &scheme, &[2 * 4]);
    let Planned::NeedsSurvey(survey) =
        plan(&source, &Target::element_type(ElementType::Float32)).expect("a plannable conversion")
    else {
        panic!("a scheme whose parameters live in buffers surveys them");
    };
    assert_eq!(survey.questions(), [SurveyQuestion::QuantizationParameters]);
}

#[test]
fn a_target_that_is_not_a_float_type_is_refused() {
    let scheme = QuantizationDescriptor::PerTensorAffine(PerTensorAffine::new(0.5, 0).unwrap());
    let source = quantized(ElementType::Int8, vec![4], &scheme, &[]);
    for target in [
        ElementType::Int32,
        ElementType::Uint8,
        ElementType::Bool,
        ElementType::Complex64,
    ] {
        let refused = plan(&source, &Target::element_type(target)).unwrap_err();
        assert!(
            matches!(refused, Error::UnsupportedConversion { .. }),
            "{target} should be refused, got {refused:?}"
        );
    }
}

#[test]
fn a_quantized_source_with_no_target_element_type_is_refused() {
    // Moving a quantized tensor as it stands — a layout change with the scheme carried —
    // is the quantized-to-quantized pass's business, not this one's.
    let scheme = QuantizationDescriptor::PerTensorAffine(PerTensorAffine::new(0.5, 0).unwrap());
    let source = quantized(ElementType::Int8, vec![2, 2], &scheme, &[]);
    let refused = plan(&source, &Target::layout(LayoutDescriptor::ColMajor)).unwrap_err();
    assert!(
        matches!(&refused, Error::UnsupportedConversion { from, .. } if from.contains("quantized")),
        "got {refused:?}"
    );
}

#[test]
fn a_parameter_buffer_of_the_wrong_size_is_refused_at_plan_time() {
    // One scale per channel, and this table declares room for three of them on a
    // two-channel axis. Refused from the buffer table alone, before a destination is
    // allocated.
    let scheme =
        QuantizationDescriptor::PerChannelAffine(PerChannelAffine::new_symmetric(0, 1).unwrap());
    let source = quantized(ElementType::Int8, vec![2, 2], &scheme, &[3 * 4]);
    let refused = plan(&source, &Target::element_type(ElementType::Float32)).unwrap_err();
    assert!(
        matches!(
            refused,
            Error::ParameterBufferSize {
                buffer: 1,
                role: "scale",
                expected: 8,
                found: 12
            }
        ),
        "got {refused:?}"
    );
}

#[test]
fn a_storage_type_the_scheme_forbids_is_rejected() {
    // Per-block affine permits int8 and narrower; int16 is per-channel's business.
    let scheme = QuantizationDescriptor::PerBlockAffine(
        PerBlockAffine::new_symmetric(0, 2, 1, ElementType::Float32).unwrap(),
    );
    let source = quantized(ElementType::Int16, vec![4], &scheme, &[2 * 4]);
    let refused = plan(&source, &Target::element_type(ElementType::Float32)).unwrap_err();
    assert!(matches!(refused, Error::Core(_)), "got {refused:?}");
}

#[test]
fn parameter_values_that_contradict_their_scheme_are_invalid_data() {
    let scheme = QuantizationDescriptor::PerChannelAffine(
        PerChannelAffine::new_asymmetric(0, 1, 2).unwrap(),
    );
    let source = quantized(ElementType::Int8, vec![2, 2], &scheme, &[2 * 4, 2 * 4]);
    let Planned::NeedsSurvey(survey) =
        plan(&source, &Target::element_type(ElementType::Float32)).unwrap()
    else {
        panic!("the parameter arrays are surveyed");
    };
    let data = vec![1u8, 2, 3, 4];

    for (scales, zero_points, role, slot) in [
        // A scale that is zero, not finite, or a NaN.
        (f32_bytes(&[1.0, 0.0]), i32_bytes(&[0, 0]), "scale", 1),
        (
            f32_bytes(&[f32::INFINITY, 1.0]),
            i32_bytes(&[0, 0]),
            "scale",
            0,
        ),
        (f32_bytes(&[f32::NAN, 1.0]), i32_bytes(&[0, 0]), "scale", 0),
        // A zero point outside int8's range: no element could have been quantized
        // against it.
        (
            f32_bytes(&[1.0, 1.0]),
            i32_bytes(&[0, 300]),
            "zero point",
            1,
        ),
    ] {
        let failed = survey
            .survey(&[&[&data, &scales, &zero_points]])
            .unwrap_err();
        assert!(
            matches!(&failed, Error::InvalidQuantizationParameter { role: r, slot: s, .. }
                if *r == role && *s == slot),
            "got {failed:?}"
        );
    }
}

#[test]
fn an_mxfp_reserved_scale_byte_is_invalid_data() {
    // 0x00 and 0xFF are float8_e8m0's reserved patterns, which `mxfp.md` forbids in a
    // scale buffer — and which would otherwise decode to zero and to an infinity.
    let scheme = QuantizationDescriptor::Mxfp(Mxfp::new(0, 16, 1).unwrap());
    let source = quantized(ElementType::Int8, vec![16], &scheme, &[1]);
    let Planned::NeedsSurvey(survey) =
        plan(&source, &Target::element_type(ElementType::Float32)).unwrap()
    else {
        panic!("the scale array is surveyed");
    };
    let data = vec![1u8; 16];
    for reserved in [0x00u8, 0xFF] {
        let failed = survey.survey(&[&[&data, &[reserved]]]).unwrap_err();
        assert!(
            matches!(failed, Error::InvalidQuantizationParameter { slot: 0, .. }),
            "got {failed:?} for {reserved:#04X}"
        );
    }
}

#[test]
fn an_nf4_scale_of_zero_is_an_all_zero_block_and_not_an_error() {
    // NF4's scale is a block's absolute maximum, so zero is its valid encoding of an
    // all-zero block — where an affine scale of zero is invalid. A negative one is not.
    let scheme = QuantizationDescriptor::Nf4(Nf4::new(0, 8, 1).unwrap());
    let source = quantized(ElementType::Uint4, vec![8], &scheme, &[4]);
    let data = nibbles(&[15, 15, 15, 15, 15, 15, 15, 15]);

    let (out, _) = convert(
        &source,
        &Target::element_type(ElementType::Float32),
        &[&data, &f32_bytes(&[0.0])],
    );
    assert_eq!(f32_at(&out, 0), 0.0);

    let Planned::NeedsSurvey(survey) =
        plan(&source, &Target::element_type(ElementType::Float32)).unwrap()
    else {
        panic!("the scale array is surveyed");
    };
    let failed = survey.survey(&[&[&data, &f32_bytes(&[-1.0])]]).unwrap_err();
    assert!(
        matches!(
            failed,
            Error::InvalidQuantizationParameter { role: "scale", .. }
        ),
        "got {failed:?}"
    );
}

// ── Invariants ────────────────────────────────────────────────────────────────

#[test]
fn an_empty_quantized_tensor_converts_to_nothing() {
    // ADR-007's empty quantization axis: no blocks, a zero-byte scale buffer, and no
    // element to dequantize.
    let scheme = QuantizationDescriptor::PerBlockAffine(
        PerBlockAffine::new_symmetric(0, 4, 1, ElementType::Float32).unwrap(),
    );
    let source = quantized(ElementType::Int8, vec![0, 3], &scheme, &[0]);
    let (out, ready) = convert(
        &source,
        &Target::element_type(ElementType::Float32),
        &[&[], &[]],
    );
    assert!(out.is_empty());
    assert_eq!(ready.destinations(0)[0].byte_size, 0);
}

#[test]
fn an_empty_tensor_still_declares_its_per_channel_scales() {
    // The quantized axis is not empty — another one is. `per-channel-affine.md`
    // § Referenced Buffers sizes the scale array from `shape[axis]` and nothing else, so
    // this tensor has three scales and no elements. (Per-block is the other way: ADR-007
    // waives its buffers to zero bytes, because `num_blocks` multiplies by the empty
    // axis.)
    let scheme =
        QuantizationDescriptor::PerChannelAffine(PerChannelAffine::new_symmetric(1, 1).unwrap());
    let source = quantized(ElementType::Int8, vec![0, 3], &scheme, &[3 * 4]);
    let scales = f32_bytes(&[1.0, 2.0, 4.0]);

    let (out, ready) = convert(
        &source,
        &Target::element_type(ElementType::Float32),
        &[&[], &scales],
    );
    assert!(out.is_empty());
    assert_eq!(ready.destinations(0)[0].byte_size, 0);
}

#[test]
fn work_items_partition_the_output() {
    // § 6's invariant on this path: driving the items in pieces produces the same bytes as
    // one run, and the reports sum.
    let scheme = QuantizationDescriptor::PerBlockAffine(
        PerBlockAffine::new_symmetric(1, 16, 1, ElementType::Float32).unwrap(),
    );
    // Over one work item's worth of output: 256 KiB is what a plan aims at per item.
    let blocks = 16 * 1024;
    let source = quantized(ElementType::Int8, vec![16, 16384], &scheme, &[blocks * 4]);
    let data: Vec<u8> = (0..16 * 16384).map(|i| (i % 251) as u8).collect();
    let scales = f32_bytes(&(0..blocks).map(|b| 1.0 + b as f32).collect::<Vec<_>>());

    let ready = ready(
        &source,
        &Target::element_type(ElementType::Float32),
        &[&data, &scales],
    );
    let (whole, report) = run(&ready, &[&data, &scales]);
    assert!(ready.work_item_count() > 1, "this plan should partition");

    let mut piecewise = AlignedDestination::for_destination(ready.destinations(0)[0]).unwrap();
    let mut total = RunReport::default();
    for item in 0..ready.work_item_count() {
        total = total.combine(
            ready
                .run_range(
                    &[&[&data, &scales]],
                    &mut [&mut [piecewise.as_mut_slice()]],
                    item..item + 1,
                )
                .unwrap(),
        );
    }
    assert_eq!(piecewise.as_slice(), whole.as_slice());
    assert_eq!(total, report);
}

#[cfg(feature = "rayon")]
#[test]
fn a_parallel_run_is_byte_identical_to_a_serial_one() {
    let scheme = QuantizationDescriptor::PerChannelAffine(
        PerChannelAffine::new_asymmetric(0, 1, 2).unwrap(),
    );
    let source = quantized(ElementType::Int8, vec![64, 512], &scheme, &[64 * 4, 64 * 4]);
    let data: Vec<u8> = (0..64 * 512).map(|i| (i % 253) as u8).collect();
    let scales = f32_bytes(&(0..64).map(|c| 0.5 + c as f32).collect::<Vec<_>>());
    let zero_points = i32_bytes(&(0..64).map(|c| c - 32).collect::<Vec<_>>());

    let ready = ready(
        &source,
        &Target::element_type(ElementType::Float32),
        &[&data, &scales, &zero_points],
    );
    let (serial, _) = run(&ready, &[&data, &scales, &zero_points]);
    let mut parallel = AlignedDestination::for_destination(ready.destinations(0)[0]).unwrap();
    ready
        .run_parallel(
            &[&[&data, &scales, &zero_points]],
            &mut [&mut [parallel.as_mut_slice()]],
        )
        .unwrap();
    assert_eq!(parallel.as_slice(), serial.as_slice());
}

#[test]
fn a_parameter_count_beyond_this_host_is_refused_rather_than_overflowing() {
    // A declared shape large enough that `shape[axis] * sizeof(scale)` leaves `usize`.
    // The planner reaches the parameter sizing *before* it proves the tensor's own
    // addresses representable, so this arithmetic cannot lean on that proof.
    let scheme =
        QuantizationDescriptor::PerChannelAffine(PerChannelAffine::new_symmetric(0, 1).unwrap());
    let source = quantized(ElementType::Int8, vec![1 << 62, 1], &scheme, &[64]);
    let refused = plan(&source, &Target::element_type(ElementType::Float32)).unwrap_err();
    assert!(
        matches!(
            refused,
            Error::BeyondHostLimit { .. } | Error::ParameterBufferSize { .. }
        ),
        "got {refused:?}"
    );
}

#[test]
fn a_broadcast_source_whose_scale_varies_along_the_axis_is_not_one_value() {
    // The storage broadcasts axis 0 — one stored quantum per column, shared by both rows —
    // while the scheme scales each row differently, so the *logical* values along that
    // axis differ. A target that broadcasts the same axis can hold only one of them, so
    // the conversion must be refused rather than silently keeping the first.
    //
    // The shortcut this guards against is a real one and was taken: a source that
    // broadcasts the axis the target collapses holds a single stored element along it, and
    // for a move or a cast that is a single value. It is not, when the value depends on the
    // index as well as on the element.
    let scales = f32_bytes(&[1.0, 10.0]);
    let data = vec![1u8, 2];
    let refused = collapse_a_broadcast_source(&data, &scales).unwrap_err();
    assert!(
        matches!(&refused, Error::RepetitionNotHeld { dim: 0, index } if *index == vec![1, 0]),
        "got {refused:?}"
    );

    // Equal scales make the values equal, and then the collapse is exactly what it claims:
    // one row standing for both, holding the values both rows denote.
    let uniform = f32_bytes(&[7.0, 7.0]);
    assert_eq!(collapsed_row(&data, &uniform), vec![7.0, 14.0]);
}

#[test]
fn materialising_a_broadcast_quantized_source_applies_each_channel_s_own_scale() {
    // The other direction of the same descriptor: the storage broadcasts axis 0 and the
    // target does not, so one stored quantum becomes one value per channel — which is the
    // behaviour that makes the collapse above a refusal rather than a no-op.
    let scheme =
        QuantizationDescriptor::PerChannelAffine(PerChannelAffine::new_symmetric(0, 1).unwrap());
    let handle = |n: u64| {
        BufferHandle::new(
            n,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap()
    };
    let source = TensorDescriptor::new(
        1,
        0,
        ElementType::Int8,
        Shape::new(vec![2, 2]).unwrap(),
        0,
        LayoutDescriptor::Strided(StridedLayout::new(vec![0, 1])),
        vec![handle(2), handle(2 * 4)],
        Some(scheme.encode_to_vec()),
        None,
        None,
        None,
    )
    .unwrap();
    let data = vec![1u8, 2];
    let scales = f32_bytes(&[1.0, 10.0]);

    let (out, _) = convert(
        &source,
        &Target::element_type(ElementType::Float32).with_layout(LayoutDescriptor::RowMajor),
        &[&data, &scales],
    );
    assert_eq!(
        (0..4).map(|i| f32_at(&out, i)).collect::<Vec<_>>(),
        vec![1.0, 2.0, 10.0, 20.0]
    );
}

#[test]
fn a_collapse_over_zeros_is_refused_when_the_scales_differ_in_sign() {
    // Zero quanta under scales of opposite sign: every value is a zero, and the two rows'
    // zeros differ in *sign*. `data-model.md § Logical Value and Logical Equality` makes
    // those distinct values, so the collapse is refused — where a comparison written as
    // `==` would have called them equal and collapsed the sign away.
    let signed = f32_bytes(&[0.5, -0.5]);
    let zeros = vec![0u8, 0];
    let refused = collapse_a_broadcast_source(&zeros, &signed).unwrap_err();
    assert!(
        matches!(&refused, Error::RepetitionNotHeld { dim: 0, .. }),
        "got {refused:?}"
    );

    // Same sign, same zero, one value: collapsing is value-preserving, and the zero it
    // keeps is the positive one both rows denote.
    let same = f32_bytes(&[0.5, 0.25]);
    let kept = collapsed_row(&zeros, &same);
    assert_eq!(kept, vec![0.0, 0.0]);
    assert!(
        kept.iter().all(|z| z.is_sign_positive()),
        "0.5 * 0 and 0.25 * 0 are both +0.0"
    );
}

/// A 2×2 per-channel tensor whose *storage* broadcasts axis 0, dequantized into a target
/// that broadcasts the same axis. Returns the surveyed plan, so a caller can run an
/// accepted collapse and read what it wrote.
fn collapse_a_broadcast_source(data: &[u8], scales: &[u8]) -> Result<ReadyPlan, Error> {
    let scheme =
        QuantizationDescriptor::PerChannelAffine(PerChannelAffine::new_symmetric(0, 1).unwrap());
    let broadcast = LayoutDescriptor::Strided(StridedLayout::new(vec![0, 1]));
    let handle = |n: u64| {
        BufferHandle::new(
            n,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap()
    };
    let source = TensorDescriptor::new(
        1,
        0,
        ElementType::Int8,
        Shape::new(vec![2, 2]).unwrap(),
        0,
        broadcast.clone(),
        vec![handle(2), handle(2 * 4)],
        Some(scheme.encode_to_vec()),
        None,
        None,
        None,
    )
    .unwrap();

    let Planned::NeedsSurvey(survey) = plan(
        &source,
        &Target::element_type(ElementType::Float32).with_layout(broadcast),
    )
    .unwrap() else {
        panic!("collapsing an axis whose values may differ is survey-gated");
    };
    assert!(
        survey
            .questions()
            .contains(&SurveyQuestion::BroadcastRepetition { axes: vec![0] }),
        "the collapsed axis must be surveyed even though the storage broadcasts it: {:?}",
        survey.questions()
    );
    survey.survey(&[&[data, scales]])
}

/// Runs an accepted collapse and returns the one row it kept.
fn collapsed_row(data: &[u8], scales: &[u8]) -> Vec<f32> {
    let ready = collapse_a_broadcast_source(data, scales).expect("an accepted collapse");
    let out = run(&ready, &[data, scales]).0;
    // The cover is one row of two: a collapsed axis writes each repeat once.
    assert_eq!(ready.destinations(0)[0].byte_size, 2 * 4);
    (0..2).map(|i| f32_at(&out, i)).collect()
}

// ── Quantization: the forward direction ───────────────────────────────────────
//
// `quantization.md § Quantization Arithmetic` and the § Quantization Formula of `nf4.md`
// and `mxfp.md` state the forward mapping a given scale and zero point define
// ([#335](https://github.com/pgillet/hurray/issues/335) closed), while the *derivation* of
// those parameters stays a writer's own (§ Parameter Derivation). So these tests assert the
// stated mapping, and assert the derivation only through the guarantee ADR-044 § 9 makes
// about it:
//
// - **The round trip is the oracle.** A quantum is checked by dequantizing it through the
//   same scheme's own § Dequantization Formula, which the format does state and which the
//   tests above cover independently. An encoder checked only against itself proves nothing.
// - **A derived plan is asserted to clip nothing**, which is ADR-044 § 9's guarantee and
//   the reason the derivation verifies rather than argues.
// - **A supplied plan is asserted to clip and to say so**, because unobservable clipping
//   is the failure § 9 exists to prevent.

/// Allocates every destination a plan published and runs it, returning them in
/// buffer-table order: the data buffer, then the scheme's parameter buffers.
fn run_all(ready: &ReadyPlan, buffers: &[&[u8]]) -> (Vec<Vec<u8>>, RunReport) {
    let mut allocated: Vec<AlignedDestination> = ready
        .destinations(0)
        .iter()
        .map(|&d| AlignedDestination::for_destination(d).unwrap())
        .collect();
    let mut slices: Vec<&mut [u8]> = allocated
        .iter_mut()
        .map(AlignedDestination::as_mut_slice)
        .collect();
    let report = ready
        .run(&[buffers], &mut [slices.as_mut_slice()])
        .expect("validated destinations");
    drop(slices);
    (
        allocated.iter().map(|d| d.as_slice().to_vec()).collect(),
        report,
    )
}

/// An unquantized row-major `float32` tensor.
fn float_source(dims: Vec<u64>) -> TensorDescriptor {
    let shape = Shape::new(dims).unwrap();
    let byte_size = buffer_size_bytes(ElementType::Float32, shape.element_count().unwrap());
    TensorDescriptor::new(
        1,
        0,
        ElementType::Float32,
        shape,
        0,
        LayoutDescriptor::RowMajor,
        vec![BufferHandle::new(
            byte_size,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap()],
        None,
        None,
        None,
        None,
    )
    .unwrap()
}

/// Quantizes `values` and dequantizes the result back to `float32`, returning what came
/// back along with the run's report.
///
/// The second half is the oracle: it is the specification's own dequantization formula,
/// planned from the descriptor the quantization published, so an encoder that wrote the
/// wrong quantum or the wrong scale cannot agree with it.
fn round_trip(values: &[f32], dims: Vec<u64>, target: &Target) -> (Vec<f32>, RunReport) {
    let source = float_source(dims);
    let data = f32_bytes(values);
    let forward = ready(&source, target, &[&data]);
    let (out, report) = run_all(&forward, &[&data]);
    let quantized = &forward.outputs()[0];

    let views: Vec<&[u8]> = out.iter().map(Vec::as_slice).collect();
    let back = ready(
        quantized,
        &Target::element_type(ElementType::Float32),
        &views,
    );
    let floats = run(&back, &views).0;
    let count = values.len();
    ((0..count).map(|i| f32_at(&floats, i)).collect(), report)
}

/// The largest error a scheme may introduce for a value, given the scale governing it:
/// half a quantum, which is what round-to-nearest means.
fn half_a_quantum(scale: f32) -> f32 {
    scale / 2.0
}

#[test]
fn per_tensor_affine_round_trips_within_half_a_quantum() {
    let values = [-1.0f32, -0.25, 0.0, 0.5, 1.0, 0.125, -0.875, 0.333];
    for symmetric in [true, false] {
        for storage in [ElementType::Int8, ElementType::Uint8] {
            if symmetric && storage == ElementType::Uint8 {
                // A symmetric scheme over unsigned storage denotes no negative value, and
                // the derivation refuses rather than clamping. Asserted on its own below.
                continue;
            }
            let target = Target::quantization(QuantizationScheme::PerTensorAffine { symmetric })
                .with_element_type(storage);
            let (back, report) = round_trip(&values, vec![8], &target);
            assert_eq!(
                report.saturated_elements(),
                0,
                "a derived scale clipped, which ADR-044 § 9 forbids"
            );
            // The scale is the range's width over the storage range's, so half a quantum
            // is bounded by the width over twice that count.
            let tolerance = half_a_quantum(2.0 / 254.0) + f32::EPSILON;
            for (value, got) in values.iter().zip(back.iter()) {
                assert!(
                    (value - got).abs() <= tolerance,
                    "{storage} symmetric={symmetric}: {value} came back as {got}"
                );
            }
        }
    }
}

#[test]
fn per_channel_affine_quantizes_each_channel_against_its_own_scale() {
    // Two channels of wildly different magnitude, which is what per-channel exists for: a
    // single tensor-wide scale would quantize the second row to almost nothing.
    let values = [1000.0f32, -500.0, 250.0, 0.001, -0.002, 0.0005];
    let target = Target::quantization(QuantizationScheme::PerChannelAffine {
        axis: 0,
        symmetric: true,
    })
    .with_element_type(ElementType::Int8);
    let (back, report) = round_trip(&values, vec![2, 3], &target);
    assert_eq!(report.saturated_elements(), 0);

    // Each row within half a quantum *of its own row's* scale, which is the property a
    // tensor-wide scale would not have.
    for (row, &absmax) in [1000.0f32, 0.002].iter().enumerate() {
        let tolerance = half_a_quantum(absmax / 127.0) * 1.01;
        for column in 0..3 {
            let i = row * 3 + column;
            assert!(
                (values[i] - back[i]).abs() <= tolerance,
                "row {row}: {} came back as {}",
                values[i],
                back[i]
            );
        }
    }
}

#[test]
fn the_output_carries_its_scheme_and_the_buffers_that_scheme_references() {
    let values: Vec<f32> = (0..8).map(|i| i as f32).collect();
    let source = float_source(vec![2, 4]);
    let data = f32_bytes(&values);

    // Asymmetric per-block: three buffers — data, scales, zero points — at the indices
    // `quantization.md § Buffer Table Placement Rules` fixes.
    let target = Target::quantization(QuantizationScheme::PerBlockAffine {
        axis: 1,
        block_size: 2,
        symmetric: false,
        scale_type: ElementType::Float32,
    })
    .with_element_type(ElementType::Int8);
    let ready = ready(&source, &target, &[&data]);
    let out = &ready.outputs()[0];
    assert_eq!(out.element_type, ElementType::Int8);
    assert_eq!(out.buffers.len(), 3);
    // Four blocks: two per row, at two outer positions.
    assert_eq!(out.buffers[1].byte_size(), 4 * 4);
    assert_eq!(out.buffers[2].byte_size(), 4 * 4);
    let (scheme, _) = QuantizationDescriptor::decode(out.quantization.as_ref().unwrap()).unwrap();
    let QuantizationDescriptor::PerBlockAffine(q) = scheme else {
        panic!("the scheme the target asked for")
    };
    assert_eq!(q.scale_buffer_index(), 1);
    assert_eq!(q.zero_point_buffer_index(), Some(2));
    assert!(!q.is_symmetric());

    // And the run fills all three, with values a reader can use.
    let (buffers, report) = run_all(&ready, &[&data]);
    assert_eq!(buffers.len(), 3);
    assert_eq!(report.saturated_elements(), 0);
    let scales: Vec<f32> = buffers[1]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let zero_points: Vec<i32> = buffers[2]
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(scales.len(), 4);
    assert_eq!(zero_points.len(), 4);
    for (slot, (&scale, &zero_point)) in scales.iter().zip(zero_points.iter()).enumerate() {
        assert!(
            scale.is_finite() && scale != 0.0,
            "slot {slot}: scale {scale}"
        );
        assert!(
            (-128..=127).contains(&zero_point),
            "slot {slot}: zero point {zero_point} outside int8's range"
        );
    }
    // The values themselves, read back through the specification's own formula: each block
    // of two holds consecutive integers, so an asymmetric int8 scheme reproduces them to
    // well within half a quantum of its own block's scale.
    let back = dequantize_output(&ready, &buffers, 8);
    for (i, (value, got)) in values.iter().zip(back.iter()).enumerate() {
        let scale = scales[(i / 2 % 2) + (i / 4) * 2];
        assert!(
            (value - got).abs() <= scale,
            "element {i}: {value} came back as {got}"
        );
    }
}

#[test]
fn a_symmetric_scheme_has_no_zero_point_buffer() {
    let source = float_source(vec![4]);
    let target = Target::quantization(QuantizationScheme::PerChannelAffine {
        axis: 0,
        symmetric: true,
    })
    .with_element_type(ElementType::Int8);
    let data = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
    let ready = ready(&source, &target, &[&data]);
    assert_eq!(ready.outputs()[0].buffers.len(), 2);
    assert_eq!(ready.destinations(0).len(), 2);
}

#[test]
fn nf4_round_trips_onto_its_own_grid() {
    // One block of eight, whose absolute maximum is 2.0: every value should come back as
    // 2.0 times a grid entry.
    let values = [2.0f32, -2.0, 0.0, 1.0, -0.5, 0.25, 1.5, -1.25];
    let target = Target::quantization(QuantizationScheme::Nf4 {
        axis: 0,
        block_size: 8,
    })
    .with_element_type(ElementType::Uint4);
    let (back, report) = round_trip(&values, vec![8], &target);
    assert_eq!(report.saturated_elements(), 0, "NF4 cannot clip");
    for (value, got) in values.iter().zip(back.iter()) {
        let nearest = NF4_LEVELS
            .iter()
            .map(|level| level * 2.0)
            .min_by(|a, b| (a - value).abs().total_cmp(&(b - value).abs()))
            .unwrap();
        assert_eq!(*got, nearest, "{value} came back as {got}");
    }
    // The endpoints are exact: the grid's own ±1.0 times the block's absolute maximum.
    assert_eq!(back[0], 2.0);
    assert_eq!(back[1], -2.0);
    assert_eq!(back[2], 0.0);
}

#[test]
fn mxfp_round_trips_through_a_shared_exponent() {
    let values = [1.0f32, 2.0, 4.0, 0.5, -1.0, -2.0, 3.0, 0.25];
    let values: Vec<f32> = values.iter().cycle().take(16).copied().collect();
    let target = Target::quantization(QuantizationScheme::Mxfp {
        axis: 0,
        block_size: 16,
    })
    .with_element_type(ElementType::Float8E4M3);
    let (back, report) = round_trip(&values, vec![16], &target);
    assert_eq!(report.saturated_elements(), 0);
    // Every value here is a power of two or a small multiple of one, and `float8_e4m3`
    // holds three significand bits, so the block's shared exponent reproduces them all
    // exactly.
    for (value, got) in values.iter().zip(back.iter()) {
        assert_eq!(value, got, "{value} came back as {got}");
    }
}

#[test]
fn supplied_parameters_saturate_and_the_run_says_how_often() {
    // A deliberately narrow range: a percentile calibration that clips its outliers.
    let values = [0.0f32, 0.5, 1.0, 10.0, -10.0, 0.25];
    let source = float_source(vec![6]);
    let data = f32_bytes(&values);
    let target = Target::quantization_with_parameters(
        QuantizationScheme::PerTensorAffine { symmetric: true },
        Parameters::Tensor {
            scale: 1.0 / 127.0,
            zero_point: 0,
        },
    )
    .with_element_type(ElementType::Int8);

    let Planned::NeedsSurvey(survey) = plan(&source, &target).expect("a plannable conversion")
    else {
        panic!("every quantization surveys for non-finite values")
    };
    // Supplied parameters need no derivation: the only question is the one every scheme
    // asks.
    assert_eq!(
        survey.questions(),
        [SurveyQuestion::NonFiniteValues {
            nan: true,
            infinity: true,
            carrier: true
        }]
    );
    let ready = survey.survey(&[&[&data]]).expect("finite values");
    let (_, report) = run_all(&ready, &[&data]);
    // The two values outside ±1.0, and only those: 1.0 itself maps to exactly 127, which
    // is representation and not clipping.
    assert_eq!(report.saturated_elements(), 2);
    assert_eq!(report.elements_written(), 6);
}

#[test]
fn a_derived_plan_surveys_even_when_nothing_else_needs_establishing() {
    // An empty tensor: no value can be a NaN, so the usual question is already answered —
    // and the parameters still have to come from somewhere.
    let source = float_source(vec![0]);
    let target = Target::quantization(QuantizationScheme::PerTensorAffine { symmetric: true })
        .with_element_type(ElementType::Int8);
    let Planned::NeedsSurvey(survey) = plan(&source, &target).expect("a plannable conversion")
    else {
        panic!("a derived quantization always surveys")
    };
    assert_eq!(
        survey.questions(),
        [SurveyQuestion::DerivedQuantizationParameters]
    );
    // Per-tensor affine's parameters are descriptor fields, so there is no descriptor to
    // publish until they exist.
    assert!(survey.outputs().is_none());
    // The destinations are published either way: a slot count is a function of the shape.
    assert_eq!(survey.destinations(0)[0].byte_size, 0);

    let ready = survey.survey(&[&[&[]]]).expect("an empty tensor");
    let out = &ready.outputs()[0];
    let (scheme, _) = QuantizationDescriptor::decode(out.quantization.as_ref().unwrap()).unwrap();
    let QuantizationDescriptor::PerTensorAffine(q) = scheme else {
        panic!("per-tensor affine")
    };
    // `quantization.md` requires a finite non-zero scale, and an empty tensor is an
    // ordinary tensor.
    assert!(q.scale().is_finite() && q.scale() != 0.0);
}

#[test]
fn a_buffered_scheme_publishes_its_descriptor_before_the_survey() {
    // Only per-tensor affine's descriptor depends on the data. A per-channel descriptor is
    // determined by the shape and the request, with only its buffers' contents left over.
    let source = float_source(vec![3, 2]);
    let target = Target::quantization(QuantizationScheme::PerChannelAffine {
        axis: 0,
        symmetric: true,
    })
    .with_element_type(ElementType::Int8);
    let Planned::NeedsSurvey(survey) = plan(&source, &target).expect("a plannable conversion")
    else {
        panic!("a derived quantization always surveys")
    };
    let outputs = survey
        .outputs()
        .expect("a scheme whose parameters are buffers");
    assert_eq!(outputs[0].buffers.len(), 2);
    assert_eq!(outputs[0].buffers[1].byte_size(), 3 * 4);
}

#[test]
fn quantizing_drops_the_source_s_statistics() {
    let mut source = float_source(vec![4]);
    source.statistics = Some(Statistics {
        computed_mask: StatisticsMask(StatisticsMask::VALUE_RANGE_VALID),
        nnz: 0,
        sparsity_ratio: 0.0,
        value_min: -1.0,
        value_max: 1.0,
        value_abs_max: 1.0,
        value_mean: 0.0,
        value_stddev: 0.0,
        nm_n: 0,
        nm_m: 0,
        has_nan: false,
        has_inf: false,
    });
    let data = f32_bytes(&[-1.0, 0.0, 0.5, 1.0]);
    let target = Target::quantization(QuantizationScheme::PerTensorAffine { symmetric: true })
        .with_element_type(ElementType::Int8);
    let ready = ready(&source, &target, &[&data]);
    // ADR-044 § 7: a plan with a target-declared loss clears the section rather than
    // carrying a bound, `metadata.md` having no encoding for "approximately".
    assert!(ready.outputs()[0].statistics.is_none());
}

#[test]
fn requantizing_is_refused_and_says_what_to_do_instead() {
    let scheme = QuantizationDescriptor::PerTensorAffine(PerTensorAffine::new(0.5, 0).unwrap());
    let source = quantized(ElementType::Int8, vec![4], &scheme, &[]);
    let target = Target::quantization(QuantizationScheme::PerTensorAffine { symmetric: true })
        .with_element_type(ElementType::Int8);
    let refused = plan(&source, &target).expect_err("a quantized source");
    assert!(matches!(refused, Error::UnsupportedConversion { .. }));
}

#[test]
fn quantizing_without_a_storage_type_is_refused() {
    let source = float_source(vec![4]);
    let target = Target::quantization(QuantizationScheme::PerTensorAffine { symmetric: true });
    let refused = plan(&source, &target).expect_err("no storage type");
    assert!(matches!(refused, Error::UnsupportedConversion { .. }));
}

#[test]
fn a_storage_type_the_scheme_forbids_is_refused() {
    let source = float_source(vec![8]);
    // NF4's storage is `uint4` and nothing else (`nf4.md § Valid Storage Types`).
    let target = Target::quantization(QuantizationScheme::Nf4 {
        axis: 0,
        block_size: 8,
    })
    .with_element_type(ElementType::Int8);
    assert!(plan(&source, &target).is_err());
}

#[test]
fn supplied_parameters_of_the_wrong_count_are_refused_at_plan_time() {
    let source = float_source(vec![3, 2]);
    let target = Target::quantization_with_parameters(
        QuantizationScheme::PerChannelAffine {
            axis: 0,
            symmetric: true,
        },
        // Three channels, two scales.
        Parameters::PerSlot {
            scales: vec![1.0, 1.0],
            zero_points: Vec::new(),
        },
    )
    .with_element_type(ElementType::Int8);
    let refused = plan(&source, &target).expect_err("two scales for three channels");
    assert!(matches!(
        refused,
        Error::QuantizationParameterCount {
            expected: 3,
            found: 2,
            ..
        }
    ));
}

#[test]
fn supplied_parameters_in_the_wrong_form_are_refused_at_plan_time() {
    let source = float_source(vec![16]);
    let target = Target::quantization_with_parameters(
        QuantizationScheme::Mxfp {
            axis: 0,
            block_size: 16,
        },
        // MXFP carries shared-exponent bytes, not affine scales.
        Parameters::PerSlot {
            scales: vec![1.0],
            zero_points: Vec::new(),
        },
    )
    .with_element_type(ElementType::Float8E4M3);
    let refused = plan(&source, &target).expect_err("affine scales for MXFP");
    assert!(matches!(refused, Error::QuantizationParameterShape { .. }));
}

#[test]
fn per_block_affine_quantizes_a_partial_trailing_block() {
    // Five elements in blocks of four: one full block and one partial, which
    // `quantization.md § Partial Block Policy` permits for per-block affine and NF4. The
    // scale array holds one entry per block, the partial one included.
    let values = [1.0f32, -1.0, 0.5, -0.5, 8.0];
    let target = Target::quantization(QuantizationScheme::PerBlockAffine {
        axis: 0,
        block_size: 4,
        symmetric: true,
        scale_type: ElementType::Float32,
    })
    .with_element_type(ElementType::Int8);
    let (back, report) = round_trip(&values, vec![5], &target);
    assert_eq!(report.saturated_elements(), 0);
    // The partial block has its own scale, derived from its own single value — so that
    // value comes back as itself rather than crushed by the first block's scale, which
    // would have quantized 8.0 against a range eight times too small.
    //
    // Within half a quantum of *its own* scale rather than exactly: a derived scale is
    // rounded away from zero so that the endpoint cannot clip (ADR-044 § 9), which costs
    // the endpoint one ulp of the scale in the other direction. Reproducing it exactly and
    // never clipping are not both available in `float32`.
    assert!(
        (back[4] - 8.0).abs() <= half_a_quantum(8.0 / 127.0) * 1.01,
        "the partial block's own value came back as {}",
        back[4]
    );
    for (value, got) in values.iter().zip(back.iter()).take(4) {
        assert!((value - got).abs() <= half_a_quantum(1.0 / 127.0) * 1.01);
    }
}

#[test]
fn mxfp_refuses_a_partial_trailing_block() {
    // MXFP permits none: every block along the axis must be full (`mxfp.md § Validity
    // Constraints`), and the refusal is the scheme's own rather than this crate's.
    let source = float_source(vec![20]);
    let target = Target::quantization(QuantizationScheme::Mxfp {
        axis: 0,
        block_size: 16,
    })
    .with_element_type(ElementType::Float8E4M3);
    assert!(plan(&source, &target).is_err());
}

#[test]
fn a_quantization_composes_with_a_layout_change_in_one_pass() {
    let values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let source = float_source(vec![2, 3]);
    let data = f32_bytes(&values);
    let target = Target::layout(LayoutDescriptor::ColMajor)
        .with_element_type(ElementType::Int8)
        .with_quantization(QuantizationScheme::PerTensorAffine { symmetric: true });
    let ready = ready(&source, &target, &[&data]);
    assert_eq!(ready.outputs()[0].layout, LayoutDescriptor::ColMajor);

    let (buffers, _) = run_all(&ready, &[&data]);
    // Column-major order, so the quanta ascend down each column: the largest value is
    // element [1, 2], which is the last of the column-major traversal.
    let quanta: Vec<i8> = buffers[0].iter().map(|&b| b as i8).collect();
    assert_eq!(quanta.len(), 6);
    assert_eq!(quanta[5], 127, "6.0 is the tensor's absolute maximum");
    assert_eq!(quanta[0], (127.0f32 / 6.0).round_ties_even() as i8);
}

// ── Regressions from the independent adversarial review of PR #336 ────────────
//
// Every one of these failed on the reviewed revision. They are kept as public-API tests
// rather than unit tests because each defect was reachable by an ordinary caller, and
// because the review's own counterexamples were written against the public surface.

/// Q336-01: the broadcast-collapse survey establishes that the source *values* repeat,
/// which for an indexed scheme does not establish that one stored quantum can stand for
/// them — the parameters are selected by the logical index.
///
/// The geometry matters and the first version of this test got it wrong: shape `[2]` with a
/// per-block `block_size` of 2 is a *single* block, where no slot varies at all, so it was
/// asserting an over-refusal rather than the defect (finding Q336-11). Each case below spans
/// at least two slots along the collapsed axis, and each asserts the refusal's own reason
/// rather than any error.
#[test]
fn collapsing_an_axis_that_selects_parameters_is_refused() {
    // Four elements along the collapsed axis: four channels, or two blocks of two.
    let source = float_source(vec![4]);
    let cases: Vec<(QuantizationScheme, ElementType, usize)> = vec![
        (
            QuantizationScheme::PerChannelAffine {
                axis: 0,
                symmetric: true,
            },
            ElementType::Int8,
            4,
        ),
        (
            QuantizationScheme::PerBlockAffine {
                axis: 0,
                block_size: 2,
                symmetric: true,
                scale_type: ElementType::Float32,
            },
            ElementType::Int8,
            2,
        ),
    ];
    for (scheme, storage, slots) in cases {
        let target = Target::layout(LayoutDescriptor::Strided(StridedLayout::new(vec![0])))
            .with_element_type(storage)
            .with_quantization(scheme);
        let refused = plan(&source, &target).expect_err("a collapse that moves the slot");
        assert!(
            matches!(&refused, Error::UnsupportedConversion { reason, .. }
                if reason.contains("selects this scheme's quantization parameters")),
            "{scheme:?} derived: {refused:?}"
        );
        // The supplied path is refused the same way, and with the *right* number of scales
        // so that the refusal cannot be a parameter-count error wearing its clothes.
        let supplied = Target::layout(LayoutDescriptor::Strided(StridedLayout::new(vec![0])))
            .with_element_type(storage)
            .with_quantization_parameters(
                scheme,
                Parameters::PerSlot {
                    scales: (0..slots).map(|i| 1.0 + i as f32).collect(),
                    zero_points: Vec::new(),
                },
            );
        let refused = plan(&source, &supplied).expect_err("a collapse that moves the slot");
        assert!(
            matches!(&refused, Error::UnsupportedConversion { reason, .. }
                if reason.contains("selects this scheme's quantization parameters")),
            "{scheme:?} supplied: {refused:?}"
        );
    }
}

/// Q336-11: a block scheme whose whole quantized axis is **one block** selects one slot for
/// every index along it, so collapsing that axis crosses no parameter boundary and the
/// conversion is admissible. Refusing it was a regression in supported behaviour.
#[test]
fn collapsing_a_single_block_axis_still_converts() {
    // One block either way: per-block over two elements, and NF4 over the eight its minimum
    // block size requires.
    let cases: Vec<(QuantizationScheme, ElementType, u64)> = vec![
        (
            QuantizationScheme::PerBlockAffine {
                axis: 0,
                block_size: 2,
                symmetric: true,
                scale_type: ElementType::Float32,
            },
            ElementType::Int8,
            2,
        ),
        (
            QuantizationScheme::Nf4 {
                axis: 0,
                block_size: 8,
            },
            ElementType::Uint4,
            8,
        ),
    ];
    for (scheme, storage, len) in cases {
        let source = float_source(vec![len]);
        let data = f32_bytes(&vec![2.0f32; len as usize]);
        let target = Target::layout(LayoutDescriptor::Strided(StridedLayout::new(vec![0])))
            .with_element_type(storage)
            .with_quantization(scheme);
        let forward = ready(&source, &target, &[&data]);
        let (buffers, report) = run_all(&forward, &[&data]);
        assert_eq!(report.saturated_elements(), 0, "{scheme:?}");
        // One stored element, which every logical index reads — correctly, because they all
        // share the slot whose scale governs it.
        assert_eq!(buffers[0].len(), 1, "{scheme:?}");

        // Read back through the specification's own formula, *materialised*: the output is
        // still a broadcast, so a row-major target is what expands it to every logical
        // element and shows the shared quantum denoting the same value at each.
        let views: Vec<&[u8]> = buffers.iter().map(Vec::as_slice).collect();
        let back_plan = ready(
            &forward.outputs()[0],
            &Target::layout(LayoutDescriptor::RowMajor).with_element_type(ElementType::Float32),
            &views,
        );
        let floats = run(&back_plan, &views).0;
        let back: Vec<f32> = (0..len as usize).map(|i| f32_at(&floats, i)).collect();
        for value in &back {
            assert_eq!(*value, back[0], "{scheme:?}: the shared element must agree");
        }
        assert!(
            (back[0] - 2.0).abs() <= 2.0 / 127.0,
            "{scheme:?}: {}",
            back[0]
        );
    }
}

/// The companion: a collapse the scheme's slots do not depend on stays admissible. A
/// per-channel scheme's slot is the index along its own axis, so collapsing a *different*
/// axis keeps every index sharing a destination element inside one slot.
#[test]
fn collapsing_an_axis_that_selects_nothing_still_converts() {
    let source = float_source(vec![2, 2]);
    // Each row constant, so the repetition along axis 1 holds.
    let data = f32_bytes(&[3.0, 3.0, -5.0, -5.0]);
    let target = Target::layout(LayoutDescriptor::Strided(StridedLayout::new(vec![1, 0])))
        .with_element_type(ElementType::Int8)
        .with_quantization(QuantizationScheme::PerChannelAffine {
            axis: 0,
            symmetric: true,
        });
    let ready = ready(&source, &target, &[&data]);
    let (buffers, report) = run_all(&ready, &[&data]);
    assert_eq!(report.saturated_elements(), 0);
    // One quantum per row, each at its own channel's own end of the storage range: a
    // symmetric derivation scales each endpoint against the quantum of *its* sign, and
    // `int8` reaches -128 below and only +127 above.
    assert_eq!(buffers[0].len(), 2);
    assert_eq!(buffers[0][0] as i8, 127, "row 0 holds +3.0, its maximum");
    assert_eq!(buffers[0][1] as i8, -128, "row 1 holds -5.0, its minimum");
}

/// Q336-02: an asymmetric scheme needs exactly one zero point per slot. Reading the check
/// off `is_empty()` let a missing array through to a run that indexed it.
#[test]
fn an_asymmetric_scheme_requires_one_zero_point_per_slot() {
    let source = float_source(vec![3, 2]);
    for zero_points in [vec![], vec![0, 0], vec![0, 0, 0, 0]] {
        let target = Target::quantization_with_parameters(
            QuantizationScheme::PerChannelAffine {
                axis: 0,
                symmetric: false,
            },
            Parameters::PerSlot {
                scales: vec![1.0; 3],
                zero_points: zero_points.clone(),
            },
        )
        .with_element_type(ElementType::Int8);
        let refused = plan(&source, &target).expect_err("the wrong zero-point count");
        assert!(
            matches!(
                refused,
                Error::QuantizationParameterCount {
                    role: "zero point",
                    expected: 3,
                    ..
                }
            ),
            "{} zero points: {refused:?}",
            zero_points.len()
        );
    }
    // Exactly three is accepted.
    let target = Target::quantization_with_parameters(
        QuantizationScheme::PerChannelAffine {
            axis: 0,
            symmetric: false,
        },
        Parameters::PerSlot {
            scales: vec![1.0; 3],
            zero_points: vec![0; 3],
        },
    )
    .with_element_type(ElementType::Int8);
    assert!(plan(&source, &target).is_ok());
}

/// A symmetric scheme carries no zero-point array, so supplying one is the same kind of
/// mismatch in the other direction.
#[test]
fn a_symmetric_scheme_accepts_no_zero_point_array() {
    let source = float_source(vec![3, 2]);
    let target = Target::quantization_with_parameters(
        QuantizationScheme::PerChannelAffine {
            axis: 0,
            symmetric: true,
        },
        Parameters::PerSlot {
            scales: vec![1.0; 3],
            zero_points: vec![0; 3],
        },
    )
    .with_element_type(ElementType::Int8);
    assert!(matches!(
        plan(&source, &target),
        Err(Error::QuantizationParameterCount {
            role: "zero point",
            expected: 0,
            found: 3
        })
    ));
}

/// Q336-03: a supplied parameter the scheme forbids is refused at plan time. Building the
/// descriptor through `hurray-core` cannot catch these — a dense descriptor carries an
/// opaque scheme payload and buffer handles, not the parameter bytes a run has yet to write.
#[test]
fn a_supplied_parameter_the_scheme_forbids_is_refused() {
    let affine = QuantizationScheme::PerChannelAffine {
        axis: 0,
        symmetric: false,
    };
    let cases: Vec<(&str, Vec<u64>, QuantizationScheme, ElementType, Parameters)> = vec![
        (
            "a zero affine scale",
            vec![1],
            QuantizationScheme::PerChannelAffine {
                axis: 0,
                symmetric: true,
            },
            ElementType::Int8,
            Parameters::PerSlot {
                scales: vec![0.0],
                zero_points: Vec::new(),
            },
        ),
        (
            "a NaN affine scale",
            vec![1],
            QuantizationScheme::PerChannelAffine {
                axis: 0,
                symmetric: true,
            },
            ElementType::Int8,
            Parameters::PerSlot {
                scales: vec![f32::NAN],
                zero_points: Vec::new(),
            },
        ),
        (
            "an infinite affine scale",
            vec![1],
            QuantizationScheme::PerChannelAffine {
                axis: 0,
                symmetric: true,
            },
            ElementType::Int8,
            Parameters::PerSlot {
                scales: vec![f32::INFINITY],
                zero_points: Vec::new(),
            },
        ),
        (
            "a negative NF4 scale",
            vec![8],
            QuantizationScheme::Nf4 {
                axis: 0,
                block_size: 8,
            },
            ElementType::Uint4,
            Parameters::PerSlot {
                scales: vec![-1.0],
                zero_points: Vec::new(),
            },
        ),
        (
            "a zero point outside uint4's range",
            vec![1],
            affine,
            ElementType::Uint4,
            Parameters::PerSlot {
                scales: vec![1.0],
                zero_points: vec![16],
            },
        ),
        (
            "a reserved float8_e8m0 pattern",
            vec![16],
            QuantizationScheme::Mxfp {
                axis: 0,
                block_size: 16,
            },
            ElementType::Float8E4M3,
            Parameters::SharedExponents(vec![0xFF]),
        ),
        (
            "the other reserved float8_e8m0 pattern",
            vec![16],
            QuantizationScheme::Mxfp {
                axis: 0,
                block_size: 16,
            },
            ElementType::Float8E4M3,
            Parameters::SharedExponents(vec![0x00]),
        ),
    ];
    for (name, dims, scheme, storage, parameters) in cases {
        let source = float_source(dims);
        let target =
            Target::quantization_with_parameters(scheme, parameters).with_element_type(storage);
        let refused = plan(&source, &target).expect_err(name);
        assert!(
            matches!(refused, Error::SuppliedParameterInvalid { .. }),
            "{name}: {refused:?}"
        );
    }
}

/// A symmetric per-tensor scheme's zero point *is* zero — its descriptor has no field for
/// another — so storing quanta against a supplied 5 while publishing 0 would denote values
/// five steps from the ones asked for. The contradiction is refused, not resolved silently.
#[test]
fn a_symmetric_per_tensor_request_refuses_a_non_zero_zero_point() {
    let source = float_source(vec![1]);
    let target = Target::quantization_with_parameters(
        QuantizationScheme::PerTensorAffine { symmetric: true },
        Parameters::Tensor {
            scale: 1.0,
            zero_point: 5,
        },
    )
    .with_element_type(ElementType::Int8);
    assert!(matches!(
        plan(&source, &target),
        Err(Error::SuppliedParameterInvalid {
            role: "zero point",
            ..
        })
    ));
}

/// Q336-04: the scale the encoder divides by must be the scale the buffer publishes. A
/// `float16` scale type rounds `1.0004` to exactly `1.0`, and the quantum for `1.5003` is
/// 2 against the stored scale where it was 1 against the unrounded one.
#[test]
fn a_narrow_scale_type_quantizes_against_the_scale_it_stores() {
    let source = float_source(vec![2]);
    let data = f32_bytes(&[1.5003, 1.5003]);
    let target = Target::quantization_with_parameters(
        QuantizationScheme::PerBlockAffine {
            axis: 0,
            block_size: 2,
            symmetric: true,
            scale_type: ElementType::Float16,
        },
        Parameters::PerSlot {
            scales: vec![1.0004],
            zero_points: Vec::new(),
        },
    )
    .with_element_type(ElementType::Int8);
    let ready = ready(&source, &target, &[&data]);
    let (buffers, _) = run_all(&ready, &[&data]);
    // `float16` 1.0 is 0x3C00, which is what the buffer holds.
    assert_eq!(
        u16::from_le_bytes(buffers[1][0..2].try_into().unwrap()),
        0x3C00
    );
    // So the quanta are `rne(1.5003 / 1.0)` = 2, not `rne(1.5003 / 1.0004)` = 1.
    assert_eq!(buffers[0][0] as i8, 2);
    assert_eq!(buffers[0][1] as i8, 2);
}

/// The derived half of the same rule: a scale whose exact ratio underflows its stored type
/// is rounded **up to the smallest value that type has**, never to the zero that
/// serialisation would otherwise produce. A zero scale is one `quantization.md` forbids, and
/// the reviewed revision published one while quantizing against the unrounded `f32`.
#[test]
fn a_derived_scale_that_underflows_its_type_rounds_up_into_it() {
    let source = float_source(vec![2]);
    // `float16`'s smallest positive subnormal is ~5.96e-8; the exact scale here is ~7.9e-11.
    let data = f32_bytes(&[1e-8, 1e-8]);
    let target = Target::quantization(QuantizationScheme::PerBlockAffine {
        axis: 0,
        block_size: 2,
        symmetric: true,
        scale_type: ElementType::Float16,
    })
    .with_element_type(ElementType::Int8);
    let ready = ready(&source, &target, &[&data]);
    let (buffers, report) = run_all(&ready, &[&data]);
    assert_eq!(report.saturated_elements(), 0);
    // The published scale is `float16`'s smallest positive subnormal, 0x0001 — finite and
    // non-zero, as every affine scheme requires.
    assert_eq!(
        u16::from_le_bytes(buffers[1][0..2].try_into().unwrap()),
        0x0001
    );
    // And the quanta were computed against that same scale, not against the exact ratio:
    // `rne(1e-8 / 5.96e-8)` is 0.
    assert_eq!(buffers[0][0] as i8, 0);
}

/// Q336-05: a derived shared exponent must leave room for the block's largest magnitude.
/// Testing "the encoded result is finite" cannot establish that — a format with no infinity
/// clamps an overflow to its largest finite value — so every element of this block was
/// silently clipped from 7.5 to 6.0 with a reported saturation count of zero.
#[test]
fn a_derived_mxfp_exponent_leaves_room_for_its_block() {
    let source = float_source(vec![16]);
    let data = f32_bytes(&[7.5f32; 16]);
    let target = Target::quantization(QuantizationScheme::Mxfp {
        axis: 0,
        block_size: 16,
    })
    .with_element_type(ElementType::Float4E2M1);
    let ready = ready(&source, &target, &[&data]);
    let (buffers, report) = run_all(&ready, &[&data]);
    assert_eq!(report.saturated_elements(), 0, "a derived exponent clipped");
    // `float4_e2m1` reaches 6.0, so 7.5 needs an exponent of 2^1 rather than 2^0.
    assert_eq!(buffers[1][0], 128, "the exponent byte for 2^1");
    // And the quanta are inside the grid: 7.5 / 2 = 3.75, which rounds to 4.0.
    let back = dequantize_output(&ready, &buffers, 16);
    for value in &back {
        assert_eq!(*value, 8.0, "7.5 came back as {value}");
    }
}

/// The supplied counterpart: an exponent that cannot hold the block saturates, and says so.
#[test]
fn a_supplied_mxfp_exponent_that_clips_reports_every_element() {
    let source = float_source(vec![16]);
    let data = f32_bytes(&[7.5f32; 16]);
    let target = Target::quantization_with_parameters(
        QuantizationScheme::Mxfp {
            axis: 0,
            block_size: 16,
        },
        // 2^0: every element then needs 7.5, which float4_e2m1 cannot reach.
        Parameters::SharedExponents(vec![127]),
    )
    .with_element_type(ElementType::Float4E2M1);
    let ready = ready(&source, &target, &[&data]);
    let (_, report) = run_all(&ready, &[&data]);
    assert_eq!(report.saturated_elements(), 16);
}

/// A finite value divided by a valid but tiny shared exponent overflows `float32`. That
/// reached a float encoder whose precondition is a finite input; it now saturates at the
/// storage edge of its own sign and is counted.
#[test]
fn an_overflowing_mxfp_quotient_saturates_rather_than_panicking() {
    let source = float_source(vec![16]);
    let mut values = vec![0.0f32; 16];
    values[0] = 4.0;
    values[1] = -4.0;
    let data = f32_bytes(&values);
    let target = Target::quantization_with_parameters(
        QuantizationScheme::Mxfp {
            axis: 0,
            block_size: 16,
        },
        // The smallest exponent a scale buffer may carry: 2^-126.
        Parameters::SharedExponents(vec![1]),
    )
    .with_element_type(ElementType::Float8E4M3);
    let ready = ready(&source, &target, &[&data]);
    let (buffers, report) = run_all(&ready, &[&data]);
    assert_eq!(report.saturated_elements(), 2);
    // The largest finite float8_e4m3 magnitude is 448, at 0x7E, with the sign bit above it.
    assert_eq!(buffers[0][0], 0x7E);
    assert_eq!(buffers[0][1], 0xFE);
}

/// Q336-06: an NF4 quotient outside the grid's `[-1, 1]` saturates at the endpoint of its
/// own sign. Searching for the nearest entry cannot find it — at a large enough magnitude
/// every `float32` distance rounds to the same value, the tie rule fires sixteen times, and
/// a quotient of `-1e10` came back as code 14, a *positive* number.
#[test]
fn an_nf4_outlier_saturates_at_the_endpoint_of_its_own_sign() {
    let source = float_source(vec![8]);
    let mut values = vec![0.0f32; 8];
    values[0] = -1e10;
    values[1] = 1e10;
    values[2] = -1.0;
    values[3] = 1.0;
    let data = f32_bytes(&values);
    let target = Target::quantization_with_parameters(
        QuantizationScheme::Nf4 {
            axis: 0,
            block_size: 8,
        },
        Parameters::PerSlot {
            scales: vec![1.0],
            zero_points: Vec::new(),
        },
    )
    .with_element_type(ElementType::Uint4);
    let ready = ready(&source, &target, &[&data]);
    let (buffers, report) = run_all(&ready, &[&data]);
    let code = |i: usize| (buffers[0][i / 2] >> ((i % 2) * 4)) & 0xF;
    assert_eq!(code(0), 0, "-1e10 must take the grid's -1.0");
    assert_eq!(code(1), 15, "+1e10 must take the grid's +1.0");
    // The exact endpoints are represented, not clipped, so only the two outliers count.
    assert_eq!(code(2), 0);
    assert_eq!(code(3), 15);
    assert_eq!(report.saturated_elements(), 2);
}

/// A **derived** all-zero NF4 block keeps each element's sign of zero.
///
/// The end-to-end case behind `nf4.md § Quantization Formula`'s zero-source rule, through
/// the derivation rather than supplied parameters: a block of mixed signed zeros has an
/// absolute maximum of zero, so the derived scale is `+0.0`, and the old rule stored code 7
/// for every element — turning this vector's two negative zeros into positive ones with an
/// exact encoding available (PR #338's rounds 4 and 5). Nibbles pack low-first, so a `-0.0`
/// at an even index and a `+0.0` at the odd one above it make `0x76`.
#[test]
fn a_derived_zero_scale_keeps_each_element_s_zero_sign() {
    let source = float_source(vec![8]);
    let data = f32_bytes(&[-0.0, 0.0, -0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let target = Target::quantization(QuantizationScheme::Nf4 {
        axis: 0,
        block_size: 8,
    })
    .with_element_type(ElementType::Uint4);
    let ready = ready(&source, &target, &[&data]);
    let (buffers, report) = run_all(&ready, &[&data]);
    assert_eq!(
        buffers[0],
        vec![0x76, 0x76, 0x77, 0x77],
        "code 6 carries the negative zeros, code 7 the positive ones"
    );
    assert_eq!(
        report.saturated_elements(),
        0,
        "every element is represented exactly"
    );
    // The derived scale is a positive zero, which is what makes code 6 the negative-zero
    // carrier rather than code 7.
    assert_eq!(buffers[1], vec![0x00, 0x00, 0x00, 0x00]);

    // And back through the public dequantization path, on bytes so the two zeros stay
    // distinguishable. A decoder defect specific to a *zero* scale would not be caught by
    // the subnormal vector's round trip, which is the coverage the commit claiming both
    // tests had this did not actually add (PR #338's round-8 review).
    let views: Vec<&[u8]> = buffers.iter().map(Vec::as_slice).collect();
    let (back, _) = convert(
        &ready.outputs()[0],
        &Target::element_type(ElementType::Float32),
        &views,
    );
    assert_eq!(back, data, "the round trip preserves every bit pattern");
}

/// The same rule at the **subnormal boundary**, through the derivation: a block whose
/// absolute maximum is the smallest positive `float32` derives exactly that scale, and code
/// 6's product underflows to `-0.0` under it, so the negative zeros survive there too.
///
/// The vector round 6 of PR #338's review proposed, which covers what the unit test cannot:
/// derivation, parameter serialisation, quantization and reconstruction in one pass. Codes
/// `[15, 6, 7, 6, 7, 7, 7, 7]` pack low-first into `6F 67 77 77`.
#[test]
fn a_derived_subnormal_scale_keeps_a_negative_zero() {
    let u = f32::from_bits(1);
    let source = float_source(vec![8]);
    let data = f32_bytes(&[u, -0.0, 0.0, -0.0, 0.0, 0.0, 0.0, 0.0]);
    let target = Target::quantization(QuantizationScheme::Nf4 {
        axis: 0,
        block_size: 8,
    })
    .with_element_type(ElementType::Uint4);
    let ready = ready(&source, &target, &[&data]);
    let (buffers, report) = run_all(&ready, &[&data]);
    assert_eq!(buffers[0], vec![0x6F, 0x67, 0x77, 0x77]);
    assert_eq!(
        buffers[1],
        u.to_le_bytes().to_vec(),
        "the derived scale is u"
    );
    assert_eq!(report.saturated_elements(), 0, "nothing was clipped");

    // And back, through the public dequantization path rather than the derivation's own
    // verifier: the forward assertions above would still hold if the decoder canonicalised a
    // reconstructed `-0.0` to `+0.0`, which is the coverage this test's header claims
    // (PR #338's round-7 review, finding H338-14). Byte equality is the oracle because every
    // element here is exactly representable and `-0.0 == 0.0` compares true.
    let views: Vec<&[u8]> = buffers.iter().map(Vec::as_slice).collect();
    let (back, _) = convert(
        &ready.outputs()[0],
        &Target::element_type(ElementType::Float32),
        &views,
    );
    assert_eq!(back, data, "the round trip preserves every bit pattern");
}

/// An NF4 block whose scale is zero represents only zero, so a non-zero value encoded into
/// it has been clipped — however small it was.
#[test]
fn a_zero_nf4_scale_reports_the_clipping_it_performs() {
    let source = float_source(vec![8]);
    let mut values = vec![0.0f32; 8];
    values[0] = 5.0;
    values[1] = -0.001;
    let data = f32_bytes(&values);
    let target = Target::quantization_with_parameters(
        QuantizationScheme::Nf4 {
            axis: 0,
            block_size: 8,
        },
        Parameters::PerSlot {
            scales: vec![0.0],
            zero_points: Vec::new(),
        },
    )
    .with_element_type(ElementType::Uint4);
    let ready = ready(&source, &target, &[&data]);
    let (buffers, report) = run_all(&ready, &[&data]);
    // Every element takes a zero, and which code carries it follows the element's sign
    // (`nf4.md § Quantization Formula`): code 7 reconstructs this scale's `+0.0` and code 6
    // the `-0.0`. Nibbles pack low-first, so element 0 (`5.0`, clipped positive) and
    // element 1 (`-0.001`, clipped negative) share the first byte as `0x67`.
    assert_eq!(
        buffers[0][0], 0x67,
        "a positive and a negative clipped zero"
    );
    for byte in &buffers[0][1..] {
        assert_eq!(*byte, 0x77, "the remaining elements are `+0.0`");
    }
    // Both non-zero elements were clipped; the six zeros were represented exactly.
    assert_eq!(report.saturated_elements(), 2);
}

/// Q336-07: a value finite in `float64` and not in the `float32` this scheme quantizes in
/// has no conforming encoding, and the refusal says so rather than publishing an infinite
/// scale.
#[test]
fn a_source_value_beyond_the_carrier_is_refused() {
    let shape = Shape::new(vec![8]).unwrap();
    let byte_size = buffer_size_bytes(ElementType::Float64, 8);
    let source = TensorDescriptor::new(
        1,
        0,
        ElementType::Float64,
        shape,
        0,
        LayoutDescriptor::RowMajor,
        vec![BufferHandle::new(
            byte_size,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap()],
        None,
        None,
        None,
        None,
    )
    .unwrap();
    let data: Vec<u8> = [1e40f64; 8].iter().flat_map(|v| v.to_le_bytes()).collect();
    let target = Target::quantization(QuantizationScheme::Nf4 {
        axis: 0,
        block_size: 8,
    })
    .with_element_type(ElementType::Uint4);
    let Planned::NeedsSurvey(survey) = plan(&source, &target).expect("a plannable conversion")
    else {
        panic!("a derived quantization surveys")
    };
    let refused = survey.survey(&[&[&data]]).expect_err("beyond float32");
    assert!(
        matches!(
            refused,
            Error::QuantizationScaleUnrepresentable { .. }
                | Error::QuantizationValueBeyondCarrier { .. }
        ),
        "{refused:?}"
    );
}

/// Q336-08: a parameter count that fits `usize` is not a parameter array that can be
/// allocated. A survey accumulator is 16 bytes, so `2^59` slots need `2^63` bytes — one
/// past what any Rust allocation may be — and the tensor reaching it has no elements at all.
#[test]
fn a_parameter_count_this_host_cannot_allocate_is_refused() {
    let shape = Shape::new(vec![1 << 59, 0]).unwrap();
    let source = TensorDescriptor::new(
        1,
        0,
        ElementType::Float32,
        shape,
        0,
        LayoutDescriptor::RowMajor,
        vec![BufferHandle::new(
            0,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap()],
        None,
        None,
        None,
        None,
    )
    .unwrap();
    let target = Target::quantization(QuantizationScheme::PerChannelAffine {
        axis: 0,
        symmetric: true,
    })
    .with_element_type(ElementType::Int8);
    let outcome = match plan(&source, &target) {
        Err(e) => Err(e),
        Ok(Planned::Ready(_)) => panic!("a derived quantization surveys"),
        Ok(Planned::NeedsSurvey(survey)) => survey.survey(&[&[&[]]]),
    };
    let refused = outcome.expect_err("an unallocatable parameter array");
    assert!(
        matches!(refused, Error::BeyondHostLimit { .. }),
        "{refused:?}"
    );
}

/// The positive control: a modest empty tensor with a non-empty channel axis still declares
/// its scales and converts.
#[test]
fn an_empty_tensor_with_channels_still_publishes_their_scales() {
    let source = float_source(vec![0, 3]);
    let target = Target::quantization(QuantizationScheme::PerChannelAffine {
        axis: 1,
        symmetric: true,
    })
    .with_element_type(ElementType::Int8);
    let ready = ready(&source, &target, &[&[]]);
    assert_eq!(ready.destinations(0)[1].byte_size, 3 * 4);
    let (buffers, _) = run_all(&ready, &[&[]]);
    // `quantization.md` requires a finite non-zero scale, and an empty tensor is ordinary.
    for scale in buffers[1].chunks_exact(4) {
        let scale = f32::from_le_bytes(scale.try_into().unwrap());
        assert!(scale.is_finite() && scale != 0.0, "scale {scale}");
    }
}

/// Q336-09: the parameter buffers belong to work item 0, so running every published work
/// item exactly once must reproduce what `run` writes — including where the *data* cover is
/// empty and item 0 exists only to carry the parameters.
#[test]
fn every_partition_of_a_quantization_writes_the_same_bytes() {
    for (dims, axis) in [(vec![0u64, 3], 1u32), (vec![4, 3], 1), (vec![2, 2], 0)] {
        let count = dims.iter().product::<u64>() as usize;
        let source = float_source(dims.clone());
        let values: Vec<f32> = (0..count).map(|i| (i as f32) - 1.5).collect();
        let data = f32_bytes(&values);
        let target = Target::quantization(QuantizationScheme::PerChannelAffine {
            axis,
            symmetric: false,
        })
        .with_element_type(ElementType::Int8);
        let ready = ready(&source, &target, &[&data]);

        let (serial, serial_report) = run_all(&ready, &[&data]);
        // An empty work range writes nothing, as `run_range` promises.
        let mut allocated = sentinel_destinations(&ready);
        {
            let mut slices: Vec<&mut [u8]> = allocated
                .iter_mut()
                .map(AlignedDestination::as_mut_slice)
                .collect();
            ready
                .run_range(&[&[&data]], &mut [slices.as_mut_slice()], 0..0)
                .expect("an empty range");
        }
        for buffer in &allocated {
            assert!(
                buffer.as_slice().iter().all(|&b| b == 0xAA),
                "{dims:?}: an empty range published bytes"
            );
        }

        // Every item, in order and reversed: both must reproduce the serial output.
        for reversed in [false, true] {
            let mut allocated = sentinel_destinations(&ready);
            let mut items: Vec<usize> = (0..ready.work_item_count()).collect();
            if reversed {
                items.reverse();
            }
            let mut report = RunReport::default();
            {
                let mut slices: Vec<&mut [u8]> = allocated
                    .iter_mut()
                    .map(AlignedDestination::as_mut_slice)
                    .collect();
                for item in items {
                    report = report.combine(
                        ready
                            .run_range(&[&[&data]], &mut [slices.as_mut_slice()], item..item + 1)
                            .expect("a published work item"),
                    );
                }
            }
            for (buffer, expected) in allocated.iter().zip(serial.iter()) {
                assert_eq!(
                    buffer.as_slice(),
                    expected.as_slice(),
                    "{dims:?} reversed={reversed}: partitioned output differs"
                );
            }
            assert_eq!(report.elements_written(), serial_report.elements_written());
            assert_eq!(
                report.saturated_elements(),
                serial_report.saturated_elements()
            );
        }
    }
}

/// Destinations prefilled with a sentinel, so that "never written" is distinguishable from
/// "written as zero".
fn sentinel_destinations(ready: &ReadyPlan) -> Vec<AlignedDestination> {
    let mut allocated: Vec<AlignedDestination> = ready
        .destinations(0)
        .iter()
        .map(|&d| AlignedDestination::for_destination(d).unwrap())
        .collect();
    for buffer in allocated.iter_mut() {
        buffer.as_mut_slice().fill(0xAA);
    }
    allocated
}

/// Q336-10's diagnostic: the refusal names the slot it came from, and the message no longer
/// claims the *format* cannot represent the range — it cannot, under this crate's choice of
/// a positive scale, and `scale` need only be finite and non-zero.
#[test]
fn a_symmetric_unsigned_refusal_names_its_slot() {
    let source = float_source(vec![2, 2]);
    let data = f32_bytes(&[1.0, 2.0, -1.0, 3.0]);
    let target = Target::quantization(QuantizationScheme::PerChannelAffine {
        axis: 0,
        symmetric: true,
    })
    .with_element_type(ElementType::Uint8);
    let Planned::NeedsSurvey(survey) = plan(&source, &target).expect("a plannable conversion")
    else {
        panic!("a derived quantization surveys")
    };
    let refused = survey.survey(&[&[&data]]).expect_err("a negative value");
    // Row 1 holds the negative value, so slot 1 is the one that cannot be placed.
    assert!(
        matches!(
            refused,
            Error::QuantizationRangeUnrepresentable { slot: Some(1), .. }
        ),
        "{refused:?}"
    );
}

/// Coverage the review found overstated: the non-finite refusal is every scheme's, not
/// per-tensor affine's alone.
#[test]
fn a_non_finite_value_refuses_each_of_the_five_schemes() {
    let schemes: Vec<(QuantizationScheme, ElementType, u64)> = vec![
        (
            QuantizationScheme::PerTensorAffine { symmetric: true },
            ElementType::Int8,
            8,
        ),
        (
            QuantizationScheme::PerChannelAffine {
                axis: 0,
                symmetric: true,
            },
            ElementType::Int8,
            8,
        ),
        (
            QuantizationScheme::PerBlockAffine {
                axis: 0,
                block_size: 2,
                symmetric: false,
                scale_type: ElementType::Float32,
            },
            ElementType::Int8,
            8,
        ),
        (
            QuantizationScheme::Nf4 {
                axis: 0,
                block_size: 8,
            },
            ElementType::Uint4,
            8,
        ),
        (
            QuantizationScheme::Mxfp {
                axis: 0,
                block_size: 16,
            },
            ElementType::Float8E4M3,
            16,
        ),
    ];
    for (scheme, storage, len) in schemes {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let source = float_source(vec![len]);
            let mut values = vec![0.5f32; len as usize];
            values[1] = value;
            let data = f32_bytes(&values);
            let target = Target::quantization(scheme).with_element_type(storage);
            let Planned::NeedsSurvey(survey) =
                plan(&source, &target).expect("a plannable conversion")
            else {
                panic!("a quantization surveys")
            };
            let refused = survey.survey(&[&[&data]]).expect_err("a non-finite value");
            let named = matches!(
                &refused, Error::NonFiniteNotRepresentable { index, .. } if index == &vec![1]
            );
            assert!(named, "{scheme:?} with {value}: {refused:?}");
        }
    }
}

/// And NF4's partial trailing block, which the per-block test alone did not cover.
#[test]
fn nf4_quantizes_a_partial_trailing_block() {
    // Twelve elements in blocks of eight: one full block and one holding four.
    let values: Vec<f32> = (0..12).map(|i| (i as f32) - 6.0).collect();
    let source = float_source(vec![12]);
    let data = f32_bytes(&values);
    let target = Target::quantization(QuantizationScheme::Nf4 {
        axis: 0,
        block_size: 8,
    })
    .with_element_type(ElementType::Uint4);
    let ready = ready(&source, &target, &[&data]);
    // Two blocks, so two scales — the partial one included.
    assert_eq!(ready.outputs()[0].buffers[1].byte_size(), 2 * 4);
    let (buffers, report) = run_all(&ready, &[&data]);
    assert_eq!(report.saturated_elements(), 0);
    let scales: Vec<f32> = buffers[1]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    // Each block's own absolute maximum: |-6| over the first eight, |5| over the last four.
    assert_eq!(scales[0], 6.0);
    assert_eq!(scales[1], 5.0);
    // Every element comes back on its own block's grid.
    let back = dequantize_output(&ready, &buffers, 12);
    for (i, (value, got)) in values.iter().zip(back.iter()).enumerate() {
        let scale = scales[i / 8];
        let nearest = NF4_LEVELS
            .iter()
            .map(|level| level * scale)
            .min_by(|a, b| (a - value).abs().total_cmp(&(b - value).abs()))
            .unwrap();
        assert_eq!(*got, nearest, "element {i}: {value} came back as {got}");
    }
}

/// Reads a quantized output back through the specification's own formula.
fn dequantize_output(forward: &ReadyPlan, buffers: &[Vec<u8>], count: usize) -> Vec<f32> {
    let views: Vec<&[u8]> = buffers.iter().map(Vec::as_slice).collect();
    let back = ready(
        &forward.outputs()[0],
        &Target::element_type(ElementType::Float32),
        &views,
    );
    let floats = run(&back, &views).0;
    (0..count).map(|i| f32_at(&floats, i)).collect()
}

/// Q336-12: the partition guarantee, over a tensor with **more than one** work item.
///
/// The first version of this test used shapes of 4 and 12 elements, which at a 256 KiB work
/// item is one item each — so reversing the order did nothing and the guarantee it claimed
/// to establish went unexercised. This one asserts the item count first.
#[test]
fn a_multi_item_quantization_is_order_independent() {
    // 600k int8 quanta across two channels: several data work items, two scales.
    let dims = vec![300_000u64, 2];
    let count: usize = dims.iter().product::<u64>() as usize;
    let source = float_source(dims);
    let values: Vec<f32> = (0..count).map(|i| ((i % 509) as f32) - 254.0).collect();
    let data = f32_bytes(&values);
    let target = Target::quantization(QuantizationScheme::PerChannelAffine {
        axis: 1,
        symmetric: false,
    })
    .with_element_type(ElementType::Int8);
    let ready = ready(&source, &target, &[&data]);
    let items = ready.work_item_count();
    assert!(
        items > 1,
        "this test needs a real partition, got {items} item(s)"
    );

    let (serial, serial_report) = run_all(&ready, &[&data]);

    // Reverse order, and uneven ranges out of order: both must reproduce the serial bytes.
    let reversed: Vec<std::ops::Range<usize>> = (0..items).rev().map(|i| i..i + 1).collect();
    let mut uneven = vec![items - 1..items, 0..1];
    if items > 2 {
        uneven.push(1..items - 1);
    }
    for (name, ranges) in [("reversed", reversed), ("uneven", uneven)] {
        let mut allocated = sentinel_destinations(&ready);
        let mut report = RunReport::default();
        {
            let mut slices: Vec<&mut [u8]> = allocated
                .iter_mut()
                .map(AlignedDestination::as_mut_slice)
                .collect();
            for range in ranges {
                report = report.combine(
                    ready
                        .run_range(&[&[&data]], &mut [slices.as_mut_slice()], range)
                        .expect("a published work item"),
                );
            }
        }
        for (buffer, expected) in allocated.iter().zip(serial.iter()) {
            assert_eq!(
                buffer.as_slice(),
                expected.as_slice(),
                "{name}: partitioned output differs from the serial run"
            );
        }
        assert_eq!(
            report.elements_written(),
            serial_report.elements_written(),
            "{name}"
        );
        assert_eq!(
            report.saturated_elements(),
            serial_report.saturated_elements(),
            "{name}"
        );
    }

    // And the rayon path, which writes the parameters on the calling thread and fans the
    // data items out: § 6's byte-identity invariant covers the parameter buffers too.
    #[cfg(feature = "rayon")]
    {
        let mut allocated = sentinel_destinations(&ready);
        let report = {
            let mut slices: Vec<&mut [u8]> = allocated
                .iter_mut()
                .map(AlignedDestination::as_mut_slice)
                .collect();
            ready
                .run_parallel(&[&[&data]], &mut [slices.as_mut_slice()])
                .expect("validated destinations")
        };
        for (buffer, expected) in allocated.iter().zip(serial.iter()) {
            assert_eq!(
                buffer.as_slice(),
                expected.as_slice(),
                "run_parallel differs from the serial run"
            );
        }
        assert_eq!(report.elements_written(), serial_report.elements_written());
    }
}

/// A `float64` row-major source, for the carrier tests.
fn f64_source(dims: Vec<u64>) -> TensorDescriptor {
    let shape = Shape::new(dims).unwrap();
    let byte_size = buffer_size_bytes(ElementType::Float64, shape.element_count().unwrap());
    TensorDescriptor::new(
        1,
        0,
        ElementType::Float64,
        shape,
        0,
        LayoutDescriptor::RowMajor,
        vec![BufferHandle::new(
            byte_size,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap()],
        None,
        None,
        None,
        None,
    )
    .unwrap()
}

fn f64_bytes(values: &[f64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Every scheme and both provenances, for the carrier rule.
fn carrier_cases() -> Vec<(QuantizationScheme, ElementType, u64, Parameters)> {
    vec![
        (
            QuantizationScheme::PerTensorAffine { symmetric: true },
            ElementType::Int8,
            16,
            Parameters::Tensor {
                scale: 1.0,
                zero_point: 0,
            },
        ),
        (
            QuantizationScheme::PerChannelAffine {
                axis: 0,
                symmetric: true,
            },
            ElementType::Int8,
            16,
            Parameters::PerSlot {
                scales: vec![1.0; 16],
                zero_points: Vec::new(),
            },
        ),
        (
            QuantizationScheme::PerBlockAffine {
                axis: 0,
                block_size: 2,
                symmetric: true,
                scale_type: ElementType::Float32,
            },
            ElementType::Int8,
            16,
            Parameters::PerSlot {
                scales: vec![1.0; 8],
                zero_points: Vec::new(),
            },
        ),
        (
            QuantizationScheme::Nf4 {
                axis: 0,
                block_size: 8,
            },
            ElementType::Uint4,
            16,
            Parameters::PerSlot {
                scales: vec![1.0; 2],
                zero_points: Vec::new(),
            },
        ),
        (
            QuantizationScheme::Mxfp {
                axis: 0,
                block_size: 16,
            },
            ElementType::Float8E4M3,
            16,
            Parameters::SharedExponents(vec![127]),
        ),
    ]
}

/// Q336-07: a value finite in `float64` and not in the `float32` ADR-044 § 15 pins the
/// division to is refused — **for every scheme, and whoever supplied the parameters**.
///
/// The first attempt at this tested derived NF4 alone, which happens to refuse `1e40` because
/// its absolute-maximum scale is unstorable. That left the carrier rule itself unexercised,
/// and `Error::QuantizationValueBeyondCarrier` existed with no code constructing it — the
/// existence of an error variant is not evidence that a check runs.
#[test]
fn a_value_beyond_the_float32_carrier_is_refused_by_every_scheme() {
    for (scheme, storage, len) in carrier_cases()
        .into_iter()
        .map(|(scheme, storage, len, _)| (scheme, storage, len))
    {
        for overflowing in [1.0e40f64, -1.0e40, f64::MAX, f64::MIN] {
            let source = f64_source(vec![len]);
            let mut values = vec![0.5f64; len as usize];
            values[3] = overflowing;
            let data = f64_bytes(&values);

            // Derived.
            let target = Target::quantization(scheme).with_element_type(storage);
            let Planned::NeedsSurvey(survey) =
                plan(&source, &target).expect("a plannable conversion")
            else {
                panic!("a quantization surveys")
            };
            let refused = survey.survey(&[&[&data]]).expect_err("beyond the carrier");
            let named = matches!(
                &refused,
                Error::QuantizationValueBeyondCarrier { index, .. } if index == &vec![3]
            );
            assert!(
                named,
                "{scheme:?} derived, {overflowing}: expected the carrier refusal, got \
                 {refused:?}"
            );
        }
    }
    // Supplied: the same refusal, from the same survey. A derivation is not what catches it.
    for (scheme, storage, len, parameters) in carrier_cases() {
        let source = f64_source(vec![len]);
        let mut values = vec![0.5f64; len as usize];
        values[3] = 1.0e40;
        let data = f64_bytes(&values);
        let target =
            Target::quantization_with_parameters(scheme, parameters).with_element_type(storage);
        let Planned::NeedsSurvey(survey) = plan(&source, &target).expect("a plannable conversion")
        else {
            panic!("a quantization surveys")
        };
        let refused = survey.survey(&[&[&data]]).expect_err("beyond the carrier");
        let named = matches!(
            &refused,
            Error::QuantizationValueBeyondCarrier { index, .. } if index == &vec![3]
        );
        assert!(named, "{scheme:?} supplied: {refused:?}");
    }
}

/// The boundary the carrier rule must *not* refuse: a `float64` value above `f32::MAX` that
/// still rounds to a finite `float32`. Testing the narrowing is what distinguishes it from a
/// comparison against `f32::MAX`, which would refuse these.
///
/// The first version of this test accepted a refusal as a pass, which made its name a claim
/// it did not establish. It now requires the conversion to **succeed** and the output to
/// decode finitely — which is also what caught that the parameter survey was accumulating
/// the `float64` values rather than the narrowed ones the arithmetic uses (finding Q336-13).
#[test]
fn a_float64_value_that_narrows_finitely_still_converts() {
    // Strictly below the midpoint between `f32::MAX` and `2^128`, so each rounds *down* to
    // `f32::MAX` rather than to the infinity ties-to-even would give at the midpoint itself.
    let largest = f64::from(f32::MAX);
    for value in [largest, largest * (1.0 + 1e-9), 3.4028235e38] {
        assert!((value as f32).is_finite(), "{value} should narrow finitely");
        // NF4 is round 3's own counterexample: a scale of `f32::MAX` with code 15
        // reconstructs to `f32::MAX`, so this must *succeed*. (MXFP at this magnitude is a
        // different story — its quantum times its shared exponent overflows whatever the
        // exponent, and refusing is then correct; `derived_mxfp_never_publishes_an_infinite
        // _reconstruction` covers that.)
        for (scheme, storage, len) in [(
            QuantizationScheme::Nf4 {
                axis: 0,
                block_size: 8,
            },
            ElementType::Uint4,
            8u64,
        )] {
            let source = f64_source(vec![len]);
            let values: Vec<f64> = (0..len as usize)
                .map(|i| if i % 2 == 0 { value } else { -value / 4.0 })
                .collect();
            let data = f64_bytes(&values);
            let target = Target::quantization(scheme).with_element_type(storage);
            let ready = ready(&source, &target, &[&data]);
            let (buffers, report) = run_all(&ready, &[&data]);
            assert_eq!(report.saturated_elements(), 0, "{scheme:?} at {value}");
            // And every decoded value is finite, which is the half a saturation count does
            // not establish.
            for decoded in dequantize_output(&ready, &buffers, len as usize) {
                assert!(
                    decoded.is_finite(),
                    "{scheme:?} at {value} decoded {decoded}"
                );
            }
        }
    }
}

/// ADR-044 § 9's guarantee, over every scheme and as the **observable output**: a derived
/// plan neither clips nor publishes a tensor denoting an infinity.
///
/// Both halves matter and the first version checked only the first. `saturated_elements()`
/// is a fact about the encoding operation; "the decoded value is finite" is a fact about the
/// tensor. A derived MXFP plan satisfied the counter and denoted `+inf` — and this very test
/// already contained the input that showed it, `3.0e38` into `float4_e2m1`, passing because
/// it never decoded anything (finding Q336-07, round 3).
#[test]
fn no_derived_quantization_clips_or_denotes_an_infinity() {
    let cases: Vec<(QuantizationScheme, ElementType, u64)> = vec![
        (
            QuantizationScheme::PerTensorAffine { symmetric: false },
            ElementType::Uint8,
            16,
        ),
        (
            QuantizationScheme::PerTensorAffine { symmetric: true },
            ElementType::Int8,
            16,
        ),
        (
            QuantizationScheme::PerChannelAffine {
                axis: 0,
                symmetric: true,
            },
            ElementType::Int8,
            16,
        ),
        (
            QuantizationScheme::PerBlockAffine {
                axis: 0,
                block_size: 4,
                symmetric: false,
                scale_type: ElementType::Float32,
            },
            ElementType::Int8,
            16,
        ),
        (
            QuantizationScheme::PerBlockAffine {
                axis: 0,
                block_size: 4,
                symmetric: true,
                scale_type: ElementType::Float16,
            },
            ElementType::Int8,
            16,
        ),
        (
            QuantizationScheme::Nf4 {
                axis: 0,
                block_size: 8,
            },
            ElementType::Uint4,
            16,
        ),
        (
            QuantizationScheme::Mxfp {
                axis: 0,
                block_size: 16,
            },
            ElementType::Float4E2M1,
            16,
        ),
        (
            QuantizationScheme::Mxfp {
                axis: 0,
                block_size: 16,
            },
            ElementType::Float8E4M3,
            16,
        ),
        (
            QuantizationScheme::Mxfp {
                axis: 0,
                block_size: 16,
            },
            ElementType::Float8E5M2,
            16,
        ),
        (
            QuantizationScheme::Mxfp {
                axis: 0,
                block_size: 16,
            },
            ElementType::Int8,
            16,
        ),
        (
            QuantizationScheme::Mxfp {
                axis: 0,
                block_size: 16,
            },
            ElementType::Int4,
            16,
        ),
    ];
    // Magnitudes across many binades, the ones that tempt an exponent off by one, and the
    // top of `float32`'s range where a reconstruction overflows.
    let magnitudes = [
        f32::MAX,
        3.0e38,
        1.7e38,
        65504.0,
        448.0,
        7.5,
        6.0,
        1.0,
        0.5,
        1e-8,
        1e8,
        1.175_494_4e-38,
        f32::MIN_POSITIVE,
    ];
    let mut converted = 0usize;
    for (scheme, storage, len) in cases {
        // Per combination, not only globally: the global guard below does not stop *one*
        // scheme's every case becoming a refusal, which would make its arm vacuous.
        let mut converted_here = 0usize;
        for magnitude in magnitudes {
            for sign in [1.0f32, -1.0] {
                let source = float_source(vec![len]);
                let values: Vec<f32> = (0..len as usize)
                    .map(|i| {
                        if i % 3 == 0 {
                            sign * magnitude
                        } else {
                            -sign * magnitude / 2.0
                        }
                    })
                    .collect();
                let data = f32_bytes(&values);
                let target = Target::quantization(scheme).with_element_type(storage);
                let Planned::NeedsSurvey(survey) =
                    plan(&source, &target).expect("a plannable conversion")
                else {
                    panic!("a derived quantization surveys")
                };
                // A refusal is an acceptable outcome — the guarantee is about what gets
                // *published* — but it must be one of the derivation's own, not an
                // unrelated regression.
                let ready = match survey.survey(&[&[&data]]) {
                    Ok(ready) => ready,
                    Err(
                        Error::QuantizationScaleUnrepresentable { .. }
                        | Error::QuantizationScaleSearchExhausted { .. }
                        | Error::QuantizationDerivationUnverified { .. }
                        | Error::QuantizationRangeUnrepresentable { .. },
                    ) => continue,
                    Err(other) => {
                        panic!("{scheme:?} into {storage} at {sign} × {magnitude}: {other:?}")
                    }
                };
                let (buffers, report) = run_all(&ready, &[&data]);
                assert_eq!(
                    report.saturated_elements(),
                    0,
                    "{scheme:?} into {storage} at {sign} × {magnitude}: a derived plan clipped"
                );
                for (i, decoded) in dequantize_output(&ready, &buffers, len as usize)
                    .into_iter()
                    .enumerate()
                {
                    assert!(
                        decoded.is_finite(),
                        "{scheme:?} into {storage} at {sign} × {magnitude}: element {i} \
                         decoded {decoded}"
                    );
                }
                converted += 1;
                converted_here += 1;
            }
        }
        assert!(
            converted_here > 0,
            "{scheme:?} into {storage}: every magnitude was refused, so this arm asserted \
             nothing"
        );
    }
    // A guard against the whole table quietly becoming refusals, which would make every
    // assertion above vacuous.
    assert!(
        converted > 100,
        "only {converted} conversions were exercised"
    );
}

/// The counterexamples round 3 named, each by storage type: `f32::MAX` and `3.0e38` into a
/// derived MXFP plan published a tensor denoting an infinity while reporting no saturation.
#[test]
fn derived_mxfp_never_publishes_an_infinite_reconstruction() {
    let storages = [
        ElementType::Int8,
        ElementType::Int4,
        ElementType::Float8E4M3,
        ElementType::Float8E5M2,
        ElementType::Float4E2M1,
        ElementType::Float6E2M3,
        ElementType::Float6E3M2,
    ];
    for storage in storages {
        for magnitude in [f32::MAX, 3.0e38, -f32::MAX, -3.0e38] {
            let source = float_source(vec![16]);
            let data = f32_bytes(&[magnitude; 16]);
            let target = Target::quantization(QuantizationScheme::Mxfp {
                axis: 0,
                block_size: 16,
            })
            .with_element_type(storage);
            let Planned::NeedsSurvey(survey) =
                plan(&source, &target).expect("a plannable conversion")
            else {
                panic!("a derived quantization surveys")
            };
            match survey.survey(&[&[&data]]) {
                // Refusing is the acceptable outcome, and it must name the guarantee.
                Err(Error::QuantizationDerivationUnverified { .. })
                | Err(Error::QuantizationScaleUnrepresentable { .. })
                | Err(Error::QuantizationScaleSearchExhausted { .. }) => {}
                Err(other) => panic!("{storage} at {magnitude:e}: {other:?}"),
                Ok(ready) => {
                    // Or it converts, and then every decoded value is finite.
                    let (buffers, report) = run_all(&ready, &[&data]);
                    assert_eq!(report.saturated_elements(), 0, "{storage} at {magnitude:e}");
                    for decoded in dequantize_output(&ready, &buffers, 16) {
                        assert!(
                            decoded.is_finite(),
                            "{storage} at {magnitude:e} decoded {decoded}"
                        );
                    }
                }
            }
        }
    }
}

/// The documented distinction: a **supplied** scale may denote an infinity, because those are
/// the caller's parameters denoting what they denote. Only the derived path promises more.
#[test]
fn a_supplied_mxfp_exponent_may_denote_an_infinity() {
    let source = float_source(vec![16]);
    // With a shared exponent of 2^127, `3e38` normalises to ~1.76 and rounds to a quantum of
    // 2 — which denotes 2^128, a magnitude `float32` cannot hold.
    let data = f32_bytes(&[3.0e38f32; 16]);
    let target = Target::quantization_with_parameters(
        QuantizationScheme::Mxfp {
            axis: 0,
            block_size: 16,
        },
        Parameters::SharedExponents(vec![254]),
    )
    .with_element_type(ElementType::Int8);
    let ready = ready(&source, &target, &[&data]);
    let (buffers, _) = run_all(&ready, &[&data]);
    let decoded = dequantize_output(&ready, &buffers, 16);
    assert!(
        decoded.iter().any(|v| !v.is_finite()),
        "a supplied exponent this large should reach an infinity: {decoded:?}"
    );
}

/// Q336-15: verification must be **linear** in the parameter-slot count.
///
/// The verifier built an owning quantizer per slot, which deep-cloned every parameter array
/// each time: a 4096×4096 NF4 weight matrix has 262,144 blocks and a 1 MiB scale array, so
/// two multiplications per block cost 256 GiB of cumulative copying. The quadratic behaviour
/// is in the *source*, not in a wall clock, so this test exercises the many-slot path rather
/// than timing it — a quadratic implementation makes it visibly slow, and an allocator
/// assertion would be the stronger instrument if one is ever wired up.
///
/// The existing coverage could not have caught it: the invariant tests use 16 elements, and
/// the partition test's 600k elements have two slots.
#[test]
fn a_many_slot_derived_quantization_verifies_linearly() {
    // 65,536 elements in blocks of 8: 8,192 populated parameter slots.
    let len = 65_536u64;
    let source = float_source(vec![len]);
    let values: Vec<f32> = (0..len as usize)
        .map(|i| ((i % 251) as f32 - 125.0) / 64.0)
        .collect();
    let data = f32_bytes(&values);
    let target = Target::quantization(QuantizationScheme::Nf4 {
        axis: 0,
        block_size: 8,
    })
    .with_element_type(ElementType::Uint4);
    let nf4 = ready(&source, &target, &[&data]);
    assert_eq!(
        nf4.outputs()[0].buffers[1].byte_size(),
        (len / 8) * 4,
        "one float32 scale per block"
    );
    let (buffers, report) = run_all(&nf4, &[&data]);
    assert_eq!(report.saturated_elements(), 0);
    // Every block's scale is its own absolute maximum, and every one is usable.
    let scales: Vec<f32> = buffers[1]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(scales.len() as u64, len / 8);
    for (slot, scale) in scales.iter().enumerate() {
        assert!(
            scale.is_finite() && *scale >= 0.0,
            "slot {slot}: scale {scale}"
        );
    }
    // And the same at an asymmetric affine geometry, where both parameter arrays are cloned
    // by the defective version.
    let target = Target::quantization(QuantizationScheme::PerBlockAffine {
        axis: 0,
        block_size: 8,
        symmetric: false,
        scale_type: ElementType::Float32,
    })
    .with_element_type(ElementType::Int8);
    let affine = ready(&source, &target, &[&data]);
    let (_, report) = run_all(&affine, &[&data]);
    assert_eq!(report.saturated_elements(), 0);
}

/// Q336-13's second counterexample, which the round-3 commit fixed without a test of its
/// own: a `float64` value that narrows to **negative zero** is not a negative value in the
/// arithmetic domain, so a symmetric unsigned derivation must accept it.
#[test]
fn a_negative_value_that_narrows_to_negative_zero_is_not_negative() {
    let source = f64_source(vec![4]);
    let data = f64_bytes(&[-1e-50, 0.0, 1.0, 0.5]);
    let target = Target::quantization(QuantizationScheme::PerTensorAffine { symmetric: true })
        .with_element_type(ElementType::Uint8);
    // Accepted: the surveyed range is `[-0.0, 1.0]`, whose minimum is not below zero.
    let ready = ready(&source, &target, &[&data]);
    let (buffers, report) = run_all(&ready, &[&data]);
    assert_eq!(report.saturated_elements(), 0);
    // `-1e-50` encodes as quantum 0, which denotes 0.0 — the nearest value the scheme has.
    assert_eq!(buffers[0][0], 0);
    // And the same tensor in `float32`, where the value *is* a genuine negative, is refused:
    // the two domains differ and the derivation now reasons in the one the run uses.
    let f32_source_desc = float_source(vec![4]);
    let f32_data = f32_bytes(&[-1.0, 0.0, 1.0, 0.5]);
    let Planned::NeedsSurvey(survey) =
        plan(&f32_source_desc, &target).expect("a plannable conversion")
    else {
        panic!("a derived quantization surveys")
    };
    assert!(matches!(
        survey.survey(&[&[&f32_data]]),
        Err(Error::QuantizationRangeUnrepresentable { .. })
    ));
}

/// Q336-14's diagnostic: the refusal reports the candidate it *began* at and the one it
/// *ended* at, which are different numbers, and says which kind of exhaustion ended it.
#[test]
fn a_search_exhaustion_refusal_describes_its_own_search() {
    let source = float_source(vec![4]);
    // `f32::MAX` symmetric into `int8`: the scale must reach `x / 127` to avoid clipping and
    // stay below `f32::MAX / 127` to reconstruct finitely, and rounding away from zero puts
    // the first candidate just outside the second bound.
    let data = f32_bytes(&[f32::MAX, -f32::MAX, 0.0, 1.0]);
    let target = Target::quantization(QuantizationScheme::PerTensorAffine { symmetric: true })
        .with_element_type(ElementType::Int8);
    let Planned::NeedsSurvey(survey) = plan(&source, &target).expect("a plannable conversion")
    else {
        panic!("a derived quantization surveys")
    };
    let refused = survey
        .survey(&[&[&data]])
        .expect_err("no scale satisfies both halves");
    let Error::QuantizationScaleSearchExhausted {
        first,
        last,
        exhausted,
        ..
    } = refused
    else {
        panic!("expected a search-exhaustion refusal, got {refused:?}")
    };
    // The two candidates are distinct, which is the whole point of reporting both: the
    // message used to call the final one the starting point.
    assert!(first < last, "first {first} should be below last {last}");
    assert_eq!(exhausted, Exhausted::StepLimit(4));
}

/// Q336-14's other exhaustion reason: the search can end having never moved, because its
/// *first* candidate is already the largest value the scale type has.
///
/// `[-98256.0, 16605264.0]` over an asymmetric `int8` block needs a scale of exactly 65504 —
/// the largest finite `float16` — and that candidate's own endpoints round to a quantum of
/// 128, one past the storage range. There is nowhere to step, so `first == last` and the
/// remedy is a wider scale type rather than a larger scale, which is what the message must
/// say: advising a larger `float16` would be advising something that does not exist.
#[test]
fn a_search_with_nowhere_to_step_says_so() {
    let source = float_source(vec![2]);
    let data = f32_bytes(&[-98256.0, 16605264.0]);
    let target = Target::quantization(QuantizationScheme::PerBlockAffine {
        axis: 0,
        block_size: 2,
        symmetric: false,
        scale_type: ElementType::Float16,
    })
    .with_element_type(ElementType::Int8);
    let Planned::NeedsSurvey(survey) = plan(&source, &target).expect("a plannable conversion")
    else {
        panic!("a derived quantization surveys")
    };
    let refused = survey
        .survey(&[&[&data]])
        .expect_err("the largest float16 scale still fails");
    let Error::QuantizationScaleSearchExhausted {
        slot,
        first,
        last,
        exhausted,
    } = refused
    else {
        panic!("expected a search-exhaustion refusal, got {refused:?}")
    };
    assert_eq!(exhausted, Exhausted::NoLargerScale);
    assert_eq!(slot, Some(0));
    // The largest finite `float16`, reported as both ends: the search never stepped.
    assert_eq!(first, 65504.0);
    assert_eq!(last, 65504.0);
    // And the remedy names a wider scale type, not a larger scale of this one.
    let message = refused.to_string();
    assert!(
        message.contains("no larger value to try") && message.contains("wider scale type"),
        "the remedy must suit this reason: {message}"
    );
}
