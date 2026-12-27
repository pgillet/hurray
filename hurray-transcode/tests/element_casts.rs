//! Element-type conversion: float to float, across every width the format defines.
//!
//! The arithmetic under test is `element-types.md § Conversion Arithmetic`, and these
//! tests are written against **it** rather than against the implementation's own idea of
//! it. Two habits keep that honest:
//!
//! - **Decoding is independent.** The expectations below read a destination through
//!   decoders written here from IEEE 754 and the OCP MX tables — a `float16` assembled
//!   from its three fields, the sixteen `float4_e2m1` values listed out — so a wrong
//!   encoder cannot agree with a wrong decoder and call it a pass.
//! - **The interesting cases are bit patterns, not numbers.** A canonical NaN, a negative
//!   zero, the largest finite value and the overflow threshold are asserted as the raw
//!   bytes the specification names, because those are what a peer implementation reads.
//!
//! Round-trip assertions appear only where the conversion is *exact* — a widening cast —
//! and never as the sole evidence that a narrowing one is right.

use hurray_core::descriptor::TensorDescriptor;
use hurray_core::descriptor::{ExtensionTypeDescriptor, Statistics, StatisticsMask};
use hurray_core::layout::StridedLayout;
use hurray_core::{
    buffer_size_bytes, BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode,
    MIN_BUFFER_ALIGNMENT,
};
use hurray_transcode::{
    plan, AlignedDestination, BufferPlan, Error, Planned, ReadyPlan, SurveyQuestion, Target,
};

// ── Independent decoders ──────────────────────────────────────────────────────

/// IEEE 754 binary16, from its three fields. Bias 15, ten mantissa bits.
fn f16_value(bits: u16) -> f64 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = ((bits >> 10) & 0x1F) as i32;
    let mantissa = f64::from(bits & 0x03FF);
    let magnitude = match exponent {
        0 => mantissa / 1024.0 * 2f64.powi(-14),
        31 if mantissa == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        _ => (1.0 + mantissa / 1024.0) * 2f64.powi(exponent - 15),
    };
    sign * magnitude
}

/// OCP MXFP4's sixteen values, listed rather than computed (OCP MX v1.0 § 5.2).
fn f4e2m1_value(bits: u8) -> f64 {
    const MAGNITUDES: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let magnitude = MAGNITUDES[(bits & 0x07) as usize];
    if bits & 0x08 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// OFP8 `float8_e4m3`: bias 7, three mantissa bits, no infinity, and `S.1111.111` the
/// only NaN.
fn f8e4m3_value(bits: u8) -> f64 {
    let sign = if bits & 0x80 != 0 { -1.0 } else { 1.0 };
    let exponent = ((bits >> 3) & 0x0F) as i32;
    let mantissa = f64::from(bits & 0x07);
    if exponent == 15 && mantissa == 7.0 {
        return f64::NAN;
    }
    let magnitude = if exponent == 0 {
        mantissa / 8.0 * 2f64.powi(-6)
    } else {
        (1.0 + mantissa / 8.0) * 2f64.powi(exponent - 7)
    };
    sign * magnitude
}

// ── Fixtures ──────────────────────────────────────────────────────────────────

/// A row-major tensor of `ty` over `dims`, with a buffer sized by core's own rule.
fn tensor(ty: ElementType, dims: Vec<u64>) -> TensorDescriptor {
    with_statistics(ty, dims, None)
}

/// The same, carrying a statistics section.
fn with_statistics(
    ty: ElementType,
    dims: Vec<u64>,
    statistics: Option<Statistics>,
) -> TensorDescriptor {
    let shape = Shape::new(dims).unwrap();
    let byte_size = buffer_size_bytes(ty, shape.element_count().unwrap());
    let handle = BufferHandle::new(
        byte_size,
        MIN_BUFFER_ALIGNMENT,
        DeviceTag::Cpu,
        SyncMode::ProducerSynced,
    )
    .unwrap();
    TensorDescriptor::new(
        1,
        0,
        ty,
        shape,
        0,
        LayoutDescriptor::RowMajor,
        vec![handle],
        None,
        None,
        statistics,
        None,
    )
    .unwrap()
}

/// Plans a conversion that needs no survey, and runs it into a fresh destination.
fn convert(source: &TensorDescriptor, target: &Target, bytes: &[u8]) -> (Vec<u8>, ReadyPlan) {
    let Planned::Ready(ready) = plan(source, target).expect("a plannable conversion") else {
        panic!("this conversion is decidable from the descriptors alone");
    };
    (run(&ready, bytes), ready)
}

fn run(ready: &ReadyPlan, bytes: &[u8]) -> Vec<u8> {
    let mut out = AlignedDestination::for_destination(ready.destinations(0)[0]).unwrap();
    ready
        .run(&[&[bytes]], &mut [&mut [out.as_mut_slice()]])
        .expect("a validated destination");
    out.as_slice().to_vec()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f16_words(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .collect()
}

// ── Widening: exact, and therefore round-trippable ────────────────────────────

#[test]
fn a_widening_cast_preserves_every_value() {
    // Every float16 bit pattern, widened to float32 and read back through an independent
    // float16 decoder.
    let source = tensor(ElementType::Float16, vec![0x10000]);
    let bytes: Vec<u8> = (0..=0xFFFFu32)
        .flat_map(|bits| (bits as u16).to_le_bytes())
        .collect();
    let (out, ready) = convert(&source, &Target::element_type(ElementType::Float32), &bytes);
    assert_eq!(ready.outputs()[0].element_type, ElementType::Float32);
    assert_eq!(ready.destinations(0)[0].byte_size, 0x10000 * 4);
    for (bits, chunk) in out.chunks_exact(4).enumerate() {
        let got = f64::from(f32::from_le_bytes(chunk.try_into().unwrap()));
        let want = f16_value(bits as u16);
        if want.is_nan() {
            // A NaN keeps nothing but its NaN-ness: float32's canonical quiet NaN.
            assert_eq!(chunk, 0x7FC00000u32.to_le_bytes(), "bits {bits:#06x}");
        } else {
            assert_eq!(got, want, "float16 bits {bits:#06x}");
            assert_eq!(
                got.is_sign_negative(),
                want.is_sign_negative(),
                "signed zero at bits {bits:#06x}"
            );
        }
    }
}

#[test]
fn a_widening_cast_carries_the_statistics_and_a_narrowing_one_drops_them() {
    let source = with_statistics(
        ElementType::Float16,
        vec![4],
        Some(Statistics {
            computed_mask: StatisticsMask(StatisticsMask::VALUE_RANGE_VALID),
            nnz: 0,
            sparsity_ratio: 0.0,
            value_min: -2.0,
            value_max: 2.0,
            value_abs_max: 2.0,
            value_mean: 0.0,
            value_stddev: 0.0,
            nm_n: 0,
            nm_m: 0,
            has_nan: false,
            has_inf: false,
        }),
    );
    assert!(source.flags().has_statistics());

    // float16 → float32 is exact: every advisory field keeps the truth value it had.
    let Planned::Ready(widened) =
        plan(&source, &Target::element_type(ElementType::Float32)).unwrap()
    else {
        panic!("a widening cast needs no survey")
    };
    assert_eq!(
        widened.outputs()[0]
            .statistics
            .as_ref()
            .map(|s| s.value_max),
        Some(2.0)
    );

    // float16 → bfloat16 keeps three mantissa bits fewer: the range can shift, so the
    // section goes (ADR-044 § 7).
    let Planned::Ready(narrowed) =
        plan(&source, &Target::element_type(ElementType::BFloat16)).unwrap()
    else {
        panic!("bfloat16 has both non-finite values")
    };
    assert!(narrowed.outputs()[0].statistics.is_none());
    assert!(!narrowed.outputs()[0].flags().has_statistics());
}

/// An exact cast canonicalises a NaN — dropping its payload *and* its sign — and carries
/// the statistics through. Both at once is the case worth pinning: the section stays
/// **true of the output**, because every field it carries is a function of the logical
/// values and none of them is a function of a NaN's bit pattern.
#[test]
fn canonicalising_a_nan_leaves_the_statistics_true() {
    // A signalling NaN with a payload, a *negative* quiet NaN, an infinity, and two
    // ordinary values — none of the NaN patterns canonical.
    let patterns: [u16; 5] = [0x7C01, 0xFE00, 0x7C00, 0xC100, 0x3C00];
    let data: Vec<u8> = patterns.iter().flat_map(|v| v.to_le_bytes()).collect();
    let source = with_statistics(
        ElementType::Float16,
        vec![5],
        Some(Statistics {
            computed_mask: StatisticsMask(
                StatisticsMask::NAN_INF_VALID
                    | StatisticsMask::VALUE_RANGE_VALID
                    | StatisticsMask::NNZ_VALID,
            ),
            nnz: 5,
            sparsity_ratio: 0.0,
            value_min: -2.5,
            value_max: 1.0,
            value_abs_max: 2.5,
            value_mean: 0.0,
            value_stddev: 0.0,
            nm_n: 0,
            nm_m: 0,
            has_nan: true,
            has_inf: true,
        }),
    );

    let (out, ready) = convert(&source, &Target::element_type(ElementType::Float32), &data);
    let values: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();

    // The canonicalisation happened, and it reached the sign: both NaNs, one signalling
    // and one negative, are the single pattern § Non-Finite Values names.
    assert_eq!(out[..4], 0x7FC00000u32.to_le_bytes());
    assert_eq!(out[4..8], 0x7FC00000u32.to_le_bytes());

    // The section came through unchanged …
    let carried = ready.outputs()[0]
        .statistics
        .as_ref()
        .expect("float16 → float32 is exact");
    assert_eq!(carried, source.statistics.as_ref().unwrap());

    // … and every field it declares valid is still true of the bytes that were written,
    // recomputed here rather than taken on trust.
    assert!(carried.computed_mask.nan_inf_valid());
    assert_eq!(carried.has_nan, values.iter().any(|v| v.is_nan()));
    assert_eq!(carried.has_inf, values.iter().any(|v| v.is_infinite()));

    assert!(carried.computed_mask.value_range_valid());
    let finite: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    assert_eq!(
        carried.value_min as f32,
        finite.iter().copied().fold(f32::INFINITY, f32::min)
    );
    assert_eq!(
        carried.value_max as f32,
        finite.iter().copied().fold(f32::NEG_INFINITY, f32::max)
    );
    assert_eq!(
        carried.value_abs_max as f32,
        finite.iter().map(|v| v.abs()).fold(0.0, f32::max)
    );

    assert!(carried.computed_mask.nnz_valid());
    assert_eq!(
        carried.nnz,
        values.iter().filter(|v| **v != 0.0).count() as u64,
        "a NaN is not a zero, in either encoding"
    );
}

// ── Narrowing: the specification's rounding, overflow and non-finite rules ─────

#[test]
fn overflow_is_decided_after_rounding() {
    // § Overflow's own worked example, as bytes: float16's largest finite value is
    // 0x7BFF (65504) and its threshold is the midpoint 65520.
    let source = tensor(ElementType::Float32, vec![6]);
    let bytes = f32_bytes(&[65504.0, 65505.0, 65519.0, 65520.0, 65536.0, -65520.0]);
    let (out, _) = convert(&source, &Target::element_type(ElementType::Float16), &bytes);
    assert_eq!(
        f16_words(&out),
        [0x7BFF, 0x7BFF, 0x7BFF, 0x7C00, 0x7C00, 0xFC00],
        "65519 rounds to the largest finite value; 65520 is the tie that reaches infinity"
    );
}

#[test]
fn rounding_is_ties_to_even() {
    // float16's quantum at 1.0 is 2^-10. A tie lands on the even mantissa, either way.
    let quantum = 2f32.powi(-10);
    let source = tensor(ElementType::Float32, vec![4]);
    let bytes = f32_bytes(&[
        1.0 + quantum * 0.5, // tie → 1.0 (mantissa 0, even)
        1.0 + quantum * 1.5, // tie → 1 + 2 quanta (mantissa 2, even)
        1.0 + quantum * 0.4,
        1.0 + quantum * 0.6,
    ]);
    let (out, _) = convert(&source, &Target::element_type(ElementType::Float16), &bytes);
    let values: Vec<f64> = f16_words(&out).into_iter().map(f16_value).collect();
    let quantum = f64::from(quantum);
    assert_eq!(values, [1.0, 1.0 + quantum * 2.0, 1.0, 1.0 + quantum]);
}

#[test]
fn subnormals_are_never_flushed_and_signed_zero_survives() {
    let smallest = 2f32.powi(-24); // float16's smallest subnormal
    let source = tensor(ElementType::Float32, vec![6]);
    let bytes = f32_bytes(&[
        smallest,
        smallest * 0.6,
        smallest * 0.5, // tie → zero, which is even
        -smallest * 0.5,
        -0.0,
        -1e-30,
    ]);
    let (out, _) = convert(&source, &Target::element_type(ElementType::Float16), &bytes);
    assert_eq!(
        f16_words(&out),
        [0x0001, 0x0001, 0x0000, 0x8000, 0x8000, 0x8000],
        "a rounded-away negative value keeps its sign"
    );
}

#[test]
fn a_nan_loses_its_payload_and_its_sign() {
    let source = tensor(ElementType::Float32, vec![4]);
    let mut bytes = Vec::new();
    for pattern in [0x7FC0_0000u32, 0xFFC0_0000, 0x7F80_0001, 0x7FFF_FFFF] {
        bytes.extend_from_slice(&pattern.to_le_bytes());
    }
    let (out, _) = convert(&source, &Target::element_type(ElementType::Float16), &bytes);
    // § Non-Finite Values' table: one pattern, not a family — and a signalling NaN and a
    // negative one reach the same one.
    assert_eq!(f16_words(&out), [0x7E00; 4]);
}

#[test]
fn an_infinity_keeps_its_sign_where_the_target_has_one() {
    let source = tensor(ElementType::Float32, vec![2]);
    let bytes = f32_bytes(&[f32::INFINITY, f32::NEG_INFINITY]);
    let (out, _) = convert(&source, &Target::element_type(ElementType::Float16), &bytes);
    assert_eq!(f16_words(&out), [0x7C00, 0xFC00]);
}

// ── Targets missing a non-finite value: survey-gated, never clamped ───────────

#[test]
fn a_target_without_an_infinity_asks_the_data_first() {
    let source = tensor(ElementType::Float32, vec![3]);
    let target = Target::element_type(ElementType::Float8E4M3);
    let Planned::NeedsSurvey(survey) = plan(&source, &target).unwrap() else {
        panic!("float8_e4m3 has no infinity, so the data must be consulted")
    };
    assert_eq!(
        survey.questions(),
        [SurveyQuestion::NonFiniteValues {
            nan: false,
            infinity: true,
            carrier: false
        }],
        "the target has a NaN, so only an infinity is refused"
    );
    // The output descriptor is known already: this is admissibility, not sizing.
    assert_eq!(
        survey.outputs().expect("the descriptors are determined")[0].element_type,
        ElementType::Float8E4M3
    );

    // Finite data, a NaN included: admissible, and the NaN becomes e4m3's canonical one.
    let finite = f32_bytes(&[1.5, f32::NAN, -448.0]);
    let ready = survey.survey(&[&[&finite]]).unwrap();
    let out = run(&ready, &finite);
    assert_eq!(out, [0x3C, 0x7F, 0xFE]);
    assert_eq!(f8e4m3_value(out[0]), 1.5);
    assert!(f8e4m3_value(out[1]).is_nan());
    assert_eq!(f8e4m3_value(out[2]), -448.0);

    // One infinity anywhere refuses the whole conversion, naming where it is.
    let infinite = f32_bytes(&[1.5, 2.0, f32::INFINITY]);
    let err = survey.survey(&[&[&infinite]]).unwrap_err();
    assert!(
        matches!(&err, Error::NonFiniteNotRepresentable { found, index }
            if *found == "an infinity" && index.as_slice() == [2]),
        "{err}"
    );
}

#[test]
fn a_finite_value_above_the_largest_saturates_where_there_is_no_infinity() {
    let source = tensor(ElementType::Float32, vec![4]);
    let target = Target::element_type(ElementType::Float8E4M3);
    let Planned::NeedsSurvey(survey) = plan(&source, &target).unwrap() else {
        panic!("survey-gated")
    };
    // 464 is the tie between 448 and the NaN slot; 470 rounds onto the slot; 1e30 is far
    // past the threshold. All three land on the largest value the format has.
    let bytes = f32_bytes(&[464.0, 470.0, 1e30, -1e30]);
    let ready = survey.survey(&[&[&bytes]]).unwrap();
    let out = run(&ready, &bytes);
    assert_eq!(out, [0x7E, 0x7E, 0x7E, 0xFE]);
    assert_eq!(f8e4m3_value(out[2]), 448.0);
}

#[test]
fn a_target_with_neither_value_refuses_both() {
    let source = tensor(ElementType::Float32, vec![2]);
    let target = Target::element_type(ElementType::Float4E2M1);
    let Planned::NeedsSurvey(survey) = plan(&source, &target).unwrap() else {
        panic!("float4_e2m1 has neither a NaN nor an infinity")
    };
    assert_eq!(
        survey.questions(),
        [SurveyQuestion::NonFiniteValues {
            nan: true,
            infinity: true,
            carrier: false
        }]
    );
    let with_nan = f32_bytes(&[1.0, f32::NAN]);
    let err = survey.survey(&[&[&with_nan]]).unwrap_err();
    assert!(
        matches!(&err, Error::NonFiniteNotRepresentable { found, index }
            if *found == "a NaN" && index.as_slice() == [1]),
        "{err}"
    );
}

#[test]
fn a_cast_between_two_formats_that_have_neither_needs_no_survey() {
    // float4_e2m1 → float6_e2m3: no source value is non-finite, so there is nothing to
    // establish — and the conversion is exact, every MXFP4 value being an MXFP6 value.
    let source = tensor(ElementType::Float4E2M1, vec![16]);
    let bytes: Vec<u8> = (0..8u8).map(|k| (2 * k) | ((2 * k + 1) << 4)).collect();
    let (out, ready) = convert(
        &source,
        &Target::element_type(ElementType::Float6E2M3),
        &bytes,
    );
    assert_eq!(ready.destinations(0)[0].byte_size, 12); // 16 × 6 bits
                                                        // Decoded through float6_e2m3's own fields: bias 1, three mantissa bits.
    for element in 0..16usize {
        let group = element / 4;
        let position = element % 4;
        let triple = &out[group * 3..group * 3 + 3];
        let packed =
            u32::from(triple[0]) | (u32::from(triple[1]) << 8) | (u32::from(triple[2]) << 16);
        let bits = ((packed >> (6 * position)) & 0x3F) as u8;
        let exponent = i32::from((bits >> 3) & 0x03);
        let mantissa = f64::from(bits & 0x07);
        let magnitude = if exponent == 0 {
            mantissa / 8.0
        } else {
            (1.0 + mantissa / 8.0) * 2f64.powi(exponent - 1)
        };
        let value = if bits & 0x20 != 0 {
            -magnitude
        } else {
            magnitude
        };
        assert_eq!(value, f4e2m1_value(element as u8), "element {element}");
    }
}

// ── Packed destinations and packed sources ────────────────────────────────────

#[test]
fn a_cast_into_a_packed_destination_clears_the_tail_bits() {
    // Five elements of four bits: three bytes, and the final high nibble belongs to no
    // element, so `element-types.md` requires it to be zero.
    let source = tensor(ElementType::Float32, vec![5]);
    let bytes = f32_bytes(&[0.5, 1.0, -1.5, 6.0, 0.0]);
    let target = Target::element_type(ElementType::Float4E2M1);
    let Planned::NeedsSurvey(survey) = plan(&source, &target).unwrap() else {
        panic!("survey-gated")
    };
    let ready = survey.survey(&[&[&bytes]]).unwrap();
    assert_eq!(ready.destinations(0)[0].byte_size, 3);
    // One work item: two elements share a byte, so a second item could not own its writes.
    assert_eq!(ready.work_item_count(), 1);

    let mut out = AlignedDestination::for_destination(ready.destinations(0)[0]).unwrap();
    out.as_mut_slice().fill(0xFF);
    let report = ready
        .run(&[&[&bytes]], &mut [&mut [out.as_mut_slice()]])
        .unwrap();
    assert_eq!(report.elements_written(), 5);
    let out = out.as_slice();
    let nibbles: Vec<u8> = (0..5)
        .map(|e| (out[e / 2] >> (4 * (e % 2))) & 0x0F)
        .collect();
    let values: Vec<f64> = nibbles.iter().copied().map(f4e2m1_value).collect();
    assert_eq!(values, [0.5, 1.0, -1.5, 6.0, 0.0]);
    assert_eq!(
        out[2] >> 4,
        0,
        "the tail nibble is cleared, not left as allocated"
    );
}

#[test]
fn a_packed_source_may_be_converted_in_several_work_items() {
    // The disjointness invariant is about what an item *writes*, so a packed source read
    // by two items is no obstacle — only a packed destination is.
    // Over 65536 elements, which is what one work item covers for a 4-byte destination.
    const ELEMENTS: usize = 150_000;
    let source = tensor(ElementType::Float4E2M1, vec![ELEMENTS as u64]);
    let bytes: Vec<u8> = (0..ELEMENTS / 2).map(|k| (k % 251) as u8).collect();
    let (whole, ready) = convert(&source, &Target::element_type(ElementType::Float32), &bytes);
    assert!(
        ready.work_item_count() > 1,
        "a byte-wide destination partitions"
    );
    // Driving the items by hand reproduces it byte for byte.
    let mut out = AlignedDestination::for_destination(ready.destinations(0)[0]).unwrap();
    let mut total = 0;
    for item in 0..ready.work_item_count() {
        let report = ready
            .run_range(
                &[&[&bytes]],
                &mut [&mut [out.as_mut_slice()]],
                item..item + 1,
            )
            .unwrap();
        total += report.elements_written();
    }
    assert_eq!(total, ELEMENTS as u64);
    assert_eq!(out.as_slice(), whole.as_slice());
    // And the values are MXFP4's own.
    for (element, chunk) in whole.chunks_exact(4).enumerate() {
        let nibble = (bytes[element / 2] >> (4 * (element % 2))) & 0x0F;
        let got = f64::from(f32::from_le_bytes(chunk.try_into().unwrap()));
        assert_eq!(got, f4e2m1_value(nibble), "element {element}");
    }
}

// ── A cast composes with the other conversions ───────────────────────────────

#[test]
fn a_cast_and_a_layout_change_are_one_conversion() {
    // 2×3 float32 row-major → float16 column-major: both at once, in one pass.
    let source = tensor(ElementType::Float32, vec![2, 3]);
    let bytes = f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let (out, ready) = convert(
        &source,
        &Target::layout(LayoutDescriptor::ColMajor).with_element_type(ElementType::Float16),
        &bytes,
    );
    assert_eq!(ready.outputs()[0].layout, LayoutDescriptor::ColMajor);
    assert_eq!(ready.outputs()[0].element_type, ElementType::Float16);
    let values: Vec<f64> = f16_words(&out).into_iter().map(f16_value).collect();
    assert_eq!(values, [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
}

#[test]
fn a_broadcast_collapse_and_a_cast_are_two_questions() {
    // Three identical rows collapsed onto one, cast into a format with no infinity: the
    // data must establish both, and the plan says so before reading a byte.
    let source = tensor(ElementType::Float32, vec![3, 2]);
    let collapsed = LayoutDescriptor::Strided(StridedLayout::new(vec![0, 1]));
    let target = Target::layout(collapsed).with_element_type(ElementType::Float8E4M3);
    let Planned::NeedsSurvey(survey) = plan(&source, &target).unwrap() else {
        panic!("neither question is decidable from descriptors")
    };
    assert_eq!(
        survey.questions(),
        [
            SurveyQuestion::BroadcastRepetition { axes: vec![0] },
            SurveyQuestion::NonFiniteValues {
                nan: false,
                infinity: true,
                carrier: false
            }
        ]
    );
    let repeating = f32_bytes(&[1.5, 2.0, 1.5, 2.0, 1.5, 2.0]);
    let ready = survey.survey(&[&[&repeating]]).unwrap();
    let out = run(&ready, &repeating);
    assert_eq!(out.len(), 2);
    assert_eq!([f8e4m3_value(out[0]), f8e4m3_value(out[1])], [1.5, 2.0]);

    // Either question can refuse on its own.
    let varying = f32_bytes(&[1.5, 2.0, 1.5, 9.0, 1.5, 2.0]);
    assert!(matches!(
        survey.survey(&[&[&varying]]),
        Err(Error::RepetitionNotHeld { dim: 0, .. })
    ));
    let with_infinity = f32_bytes(&[1.5, f32::INFINITY, 1.5, f32::INFINITY, 1.5, f32::INFINITY]);
    assert!(matches!(
        survey.survey(&[&[&with_infinity]]),
        Err(Error::NonFiniteNotRepresentable { .. })
    ));
}

#[test]
fn a_cast_is_never_answered_by_aliasing() {
    // The same layout and the same placement, so a layout-only target would alias — but
    // every element has to be rewritten.
    let source = tensor(ElementType::Float32, vec![4]);
    let (_, ready) = convert(
        &source,
        &Target::element_type(ElementType::Float64),
        &f32_bytes(&[1.0, 2.0, 3.0, 4.0]),
    );
    assert!(matches!(
        ready.buffer_plans(0)[0],
        BufferPlan::Produce { byte_size: 32, .. }
    ));

    // Asking for the type it already has is not a cast, and still aliases.
    let Planned::Ready(same) = plan(&source, &Target::element_type(ElementType::Float32)).unwrap()
    else {
        panic!("nothing to convert")
    };
    assert_eq!(
        same.buffer_plans(0)[0],
        BufferPlan::Alias {
            input: 0,
            buffer: 0
        }
    );
}

#[test]
fn an_empty_tensor_casts_to_nothing() {
    let source = tensor(ElementType::Float32, vec![0, 4]);
    let (out, ready) = convert(&source, &Target::element_type(ElementType::Float16), &[]);
    assert_eq!(ready.outputs()[0].element_type, ElementType::Float16);
    assert_eq!(ready.destinations(0)[0].byte_size, 0);
    assert!(out.is_empty());
    assert_eq!(ready.work_item_count(), 0);

    // And a survey-gated target needs no survey when there is no value to survey: an
    // empty tensor cannot hold the infinity float4_e2m1 has no room for.
    let Planned::Ready(packed) =
        plan(&source, &Target::element_type(ElementType::Float4E2M1)).unwrap()
    else {
        panic!("an empty tensor has nothing for a survey to establish")
    };
    assert_eq!(packed.destinations(0)[0].byte_size, 0);
}

#[test]
fn complex_converts_component_by_component() {
    let source = tensor(ElementType::Complex64, vec![2]);
    let bytes = f32_bytes(&[1.5, -2.5, 0.25, 3.0]);
    let (out, ready) = convert(
        &source,
        &Target::element_type(ElementType::Complex128),
        &bytes,
    );
    assert_eq!(ready.destinations(0)[0].byte_size, 32);
    let parts: Vec<f64> = out
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(parts, [1.5, -2.5, 0.25, 3.0]);

    // And back: the narrowing direction rounds each part on its own.
    let source = tensor(ElementType::Complex128, vec![1]);
    let bytes: Vec<u8> = [1.0 + 2f64.powi(-30), -0.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let (out, _) = convert(
        &source,
        &Target::element_type(ElementType::Complex64),
        &bytes,
    );
    assert_eq!(out[..4], 1.0f32.to_le_bytes());
    assert_eq!(out[4..], (-0.0f32).to_le_bytes());
}

// ── Refusals, each naming what it refused ────────────────────────────────────

#[test]
fn the_refused_pairs_say_why() {
    let float32 = tensor(ElementType::Float32, vec![4]);
    let cases: [(ElementType, &str); 5] = [
        // A float into an integer target is quantization with a scale of 1, which the
        // message says rather than offering a rounding mode.
        (ElementType::Int32, "quantization"),
        // A float source into bool: no arithmetic is specified for the pair at all.
        (ElementType::Bool, "no arithmetic"),
        (ElementType::Float8E8M0, "scale type"),
        (ElementType::Float128, "float128"),
        (ElementType::Complex64, "imaginary"),
    ];
    for (target, expected) in cases {
        let err = plan(&float32, &Target::element_type(target)).unwrap_err();
        assert!(
            matches!(&err, Error::UnsupportedConversion { reason, .. } if reason.contains(expected)),
            "{target:?}: {err}"
        );
    }

    // From the other side: an integer into `bool` is refused as this crate's policy —
    // the values 0 and 1 *are* false and true, so the conversion is value-preserving
    // where they fit, and the refusal says so rather than claiming otherwise.
    let int8 = tensor(ElementType::Int8, vec![4]);
    let err = plan(&int8, &Target::element_type(ElementType::Bool)).unwrap_err();
    assert!(
        matches!(&err, Error::UnsupportedConversion { reason, .. }
            if reason.contains("as a matter of policy") && !reason.contains("many values to one")),
        "{err}"
    );
    // And out of `bool` into a float is governed by the specification — the refusal is
    // this crate's own coverage, which is what the message has to say (issue #337).
    let boolean = tensor(ElementType::Bool, vec![8]);
    let err = plan(&boolean, &Target::element_type(ElementType::Float32)).unwrap_err();
    assert!(
        matches!(&err, Error::UnsupportedConversion { reason, .. }
            if reason.contains("does not offer the conversion yet") && !reason.contains("no row")),
        "{err}"
    );

    // An integer paired with a complex type is governed by no row in either direction.
    for (source, target) in [
        (ElementType::Int32, ElementType::Complex64),
        (ElementType::Complex64, ElementType::Int32),
    ] {
        let err = plan(&tensor(source, vec![4]), &Target::element_type(target)).unwrap_err();
        assert!(
            matches!(&err, Error::UnsupportedConversion { reason, .. } if reason.contains("complex")),
            "{source:?} → {target:?}: {err}"
        );
    }
}

// ── Integers: exact or refused, never wrapped and never saturated ─────────────

/// A widening-by-range integer conversion needs no survey, and carries the value.
#[test]
fn an_integer_target_containing_the_source_range_needs_no_survey() {
    let source = tensor(ElementType::Int8, vec![4]);
    let bytes: Vec<u8> = vec![0x00, 0x7F, 0x80, 0xFF]; // 0, 127, -128, -1
    let (out, ready) = convert(&source, &Target::element_type(ElementType::Int32), &bytes);
    assert_eq!(ready.outputs()[0].element_type, ElementType::Int32);
    let values: Vec<i32> = out
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(values, [0, 127, -128, -1], "sign extension, not zero fill");

    // Unsigned into a wider signed type is the specification's other example.
    let source = tensor(ElementType::Uint8, vec![2]);
    let (out, _) = convert(
        &source,
        &Target::element_type(ElementType::Int16),
        &[0x00, 0xFF],
    );
    let values: Vec<i16> = out
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(values, [0, 255]);
}

/// Where the ranges do not nest, the conversion is admissible only once the data says
/// so — and a value outside the range refuses it, naming the value and its index.
#[test]
fn an_integer_target_narrower_by_range_asks_the_data_first() {
    let source = tensor(ElementType::Int32, vec![3]);
    let target = Target::element_type(ElementType::Int8);
    let Planned::NeedsSurvey(survey) = plan(&source, &target).unwrap() else {
        panic!("int32 → int8 cannot be decided from the descriptors")
    };
    assert_eq!(
        survey.questions(),
        [SurveyQuestion::IntegerRange {
            min: -128,
            max: 127
        }]
    );
    assert_eq!(
        survey.outputs().expect("the descriptors are determined")[0].element_type,
        ElementType::Int8
    );

    // Values that fit: converted exactly.
    let fits: Vec<u8> = [-128i32, 0, 127]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let ready = survey.survey(&[&[&fits]]).unwrap();
    assert_eq!(run(&ready, &fits), [0x80, 0x00, 0x7F]);

    // One value past the range refuses the whole conversion — not wrapped to -128, and
    // not saturated to 127 (`element-types.md § Overflow`).
    let overflows: Vec<u8> = [1i32, 128, 3]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let err = survey.survey(&[&[&overflows]]).unwrap_err();
    assert!(
        matches!(&err, Error::IntegerOutOfRange { value, index }
            if *value == 128 && index.as_slice() == [1]),
        "{err}"
    );

    // And a negative value into an unsigned target is refused as the value it is, not as
    // the pattern it stores.
    let target = Target::element_type(ElementType::Uint8);
    let Planned::NeedsSurvey(survey) = plan(&source, &target).unwrap() else {
        panic!("int32 → uint8 is gated")
    };
    let negative: Vec<u8> = [1i32, -1, 3].iter().flat_map(|v| v.to_le_bytes()).collect();
    let err = survey.survey(&[&[&negative]]).unwrap_err();
    assert!(
        matches!(&err, Error::IntegerOutOfRange { value, .. } if *value == -1),
        "{err}"
    );
}

/// Same width, both signednesses: a conversion by **range**, which is why neither
/// direction is a reinterpretation of the bits.
#[test]
fn a_same_width_signedness_change_is_a_value_conversion() {
    let source = tensor(ElementType::Uint8, vec![2]);
    let Planned::NeedsSurvey(survey) =
        plan(&source, &Target::element_type(ElementType::Int8)).unwrap()
    else {
        panic!("uint8 → int8 is narrowing by range")
    };
    // 127 fits; 128 does not, and is not reinterpreted as -128.
    let ready = survey.survey(&[&[&[0x7F, 0x00]]]).unwrap();
    assert_eq!(run(&ready, &[0x7F, 0x00]), [0x7F, 0x00]);
    let err = survey.survey(&[&[&[0x7F, 0x80]]]).unwrap_err();
    assert!(
        matches!(&err, Error::IntegerOutOfRange { value, index }
            if *value == 128 && index.as_slice() == [1]),
        "{err}"
    );
}

/// `bool` to an integer: false is 0, true is 1, at every integer width, and the source is
/// read as the LSB-first bit field § Boolean Type defines.
#[test]
fn bool_to_an_integer_is_exact_at_every_width() {
    // Five elements in one byte: 0x0D is [true, false, true, true, false].
    let source = tensor(ElementType::Bool, vec![5]);
    let (out, ready) = convert(&source, &Target::element_type(ElementType::Uint8), &[0x0D]);
    assert_eq!(out, [1, 0, 1, 1, 0]);
    assert_eq!(ready.outputs()[0].element_type, ElementType::Uint8);

    // The widest integer target, and a packed 2-bit one: both exact, neither gated.
    let (out, _) = convert(&source, &Target::element_type(ElementType::Int64), &[0x0D]);
    let values: Vec<i64> = out
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(values, [1, 0, 1, 1, 0]);

    let (out, _) = convert(&source, &Target::element_type(ElementType::Int2), &[0x0D]);
    // Four 2-bit elements per byte, LSB-first: 1, 0, 1, 1 then 0 in the second byte.
    assert_eq!(out, [0b01_01_00_01, 0b00]);
}

/// Integer to float: no survey, and the loss is the target's own rounding.
#[test]
fn an_integer_to_float_cast_is_never_gated() {
    // int32 → float32 is inexact above 2^24, and still needs no survey: an integer
    // source cannot carry a NaN or an infinity, which is the only thing a cast's survey
    // establishes.
    let source = tensor(ElementType::Int32, vec![4]);
    let bytes: Vec<u8> = [0i32, -1, 16_777_217, -16_777_217]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let (out, ready) = convert(&source, &Target::element_type(ElementType::Float32), &bytes);
    assert_eq!(ready.outputs()[0].element_type, ElementType::Float32);
    let values: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    // 2^24 + 1 is the tie between 2^24 and 2^24 + 2; ties-to-even takes 2^24.
    assert_eq!(values, [0.0, -1.0, 16_777_216.0, -16_777_216.0]);
    // An integer zero is a *positive* zero: no integer type has a negative one.
    assert!(values[0].is_sign_positive());

    // A target with neither a NaN nor an infinity is reached unconditionally too, and a
    // magnitude past its largest finite value saturates as § Overflow requires.
    let source = tensor(ElementType::Int8, vec![4]);
    let (out, _) = convert(
        &source,
        &Target::element_type(ElementType::Float4E2M1),
        &[0x00, 0x06, 0x7F, 0x80], // 0, 6, 127, -128
    );
    // Two 4-bit elements per byte, LSB-first: 0 and 6, then the two saturated values.
    assert_eq!(out, [0b0111_0000, 0b1111_0111]);
    assert_eq!(f4e2m1_value(out[1] >> 4), -6.0);
}

/// A survey establishes a fact about the **bytes it read**, and a plan carrying one is
/// valid for those bytes only — the obligation `ReadyPlan` documents, and the reason a
/// caller with different data surveys again rather than reusing the plan.
///
/// `run` validates sizes and alignment, never values: a run that could fail on the data
/// is what the plan/survey split exists to prevent (ADR-044 § 4). So this test pins the
/// workflow that *is* guaranteed — the same `SurveyPlan` re-surveyed against the new
/// buffers, which refuses them — rather than the result of violating the contract, which
/// is deliberately unspecified.
#[test]
fn a_survey_speaks_only_for_the_bytes_it_read() {
    let source = tensor(ElementType::Int32, vec![3]);
    let Planned::NeedsSurvey(survey) =
        plan(&source, &Target::element_type(ElementType::Int8)).unwrap()
    else {
        panic!("int32 → int8 is gated")
    };

    // First buffer: every value fits, so the plan is admissible for *these* bytes.
    let first: Vec<u8> = [1i32, 127, -128]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let ready = survey.survey(&[&[&first]]).unwrap();
    assert_eq!(run(&ready, &first), [0x01, 0x7F, 0x80]);

    // A second buffer of the same shape, holding 128. The plan from the first survey says
    // nothing about it, and the surveyed plan is not the thing to reuse: surveying again
    // is what re-establishes admissibility, and it refuses.
    let second: Vec<u8> = [1i32, 128, -128]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let err = survey.survey(&[&[&second]]).unwrap_err();
    assert!(
        matches!(&err, Error::IntegerOutOfRange { value, index }
            if *value == 128 && index.as_slice() == [1]),
        "{err}"
    );

    // The plan is reusable across buffers that *do* conform — which is the distinction:
    // a survey-derived plan is a fact about values, not about an address.
    let third: Vec<u8> = [0i32, 5, -5].iter().flat_map(|v| v.to_le_bytes()).collect();
    let ready = survey.survey(&[&[&third]]).unwrap();
    assert_eq!(run(&ready, &third), [0x00, 0x05, 0xFB]);
}

/// Every value of every packed sub-byte integer type, end to end through the engine,
/// against an independent two's complement decoder.
///
/// Cheap and exhaustive: sixteen `int4` values, four `int2` ones, and the unsigned
/// counterparts — every bit pattern a packed source can hold.
#[test]
fn every_sub_byte_integer_value_converts_through_the_engine() {
    /// Two's complement of the low `bits` bits, written from § Sub-Byte Integer Types.
    fn signed(pattern: u8, bits: u32) -> i64 {
        let value = i64::from(pattern & ((1u8 << bits) - 1));
        if value >> (bits - 1) & 1 == 1 {
            value - (1i64 << bits)
        } else {
            value
        }
    }

    // int4: all sixteen patterns, into int8 (whose range contains int4's).
    let source = tensor(ElementType::Int4, vec![16]);
    // Two elements per byte, low nibble first: patterns 0x0..=0xF in logical order.
    let packed: Vec<u8> = (0..8u8).map(|k| (2 * k) | ((2 * k + 1) << 4)).collect();
    let (out, _) = convert(&source, &Target::element_type(ElementType::Int8), &packed);
    let want: Vec<u8> = (0..16u8).map(|p| signed(p, 4) as i8 as u8).collect();
    assert_eq!(out, want, "every int4 pattern, sign extended into int8");

    // uint4: the same patterns read unsigned.
    let source = tensor(ElementType::Uint4, vec![16]);
    let (out, _) = convert(&source, &Target::element_type(ElementType::Uint8), &packed);
    assert_eq!(out, (0..16u8).collect::<Vec<u8>>());

    // int2 and uint2: four patterns each, four per byte.
    let int2_packed = [0b11_10_01_00u8];
    let source = tensor(ElementType::Int2, vec![4]);
    let (out, _) = convert(
        &source,
        &Target::element_type(ElementType::Int8),
        &int2_packed,
    );
    let want: Vec<u8> = (0..4u8).map(|p| signed(p, 2) as i8 as u8).collect();
    assert_eq!(out, want, "0, 1, -2, -1");

    let source = tensor(ElementType::Uint2, vec![4]);
    let (out, _) = convert(
        &source,
        &Target::element_type(ElementType::Uint8),
        &int2_packed,
    );
    assert_eq!(out, [0, 1, 2, 3]);

    // And back into a packed destination: int8 → int4 over int4's whole range, which is
    // the direction that writes two elements to a byte.
    let source = tensor(ElementType::Int8, vec![16]);
    let bytes: Vec<u8> = (0..16u8).map(|p| signed(p, 4) as i8 as u8).collect();
    let Planned::NeedsSurvey(survey) =
        plan(&source, &Target::element_type(ElementType::Int4)).unwrap()
    else {
        panic!("int8's range is wider than int4's")
    };
    let ready = survey.survey(&[&[&bytes]]).unwrap();
    assert_eq!(
        run(&ready, &bytes),
        packed,
        "back to the patterns it came from"
    );
}

/// The two extremes no enumeration reaches, through the engine: `uint64::MAX` and
/// `int64::MIN` into the float targets.
#[test]
fn the_widest_integers_reach_every_float_target() {
    // int64::MIN is -2^63, a power of two: exact wherever the exponent reaches it.
    let source = tensor(ElementType::Int64, vec![1]);
    let bytes = i64::MIN.to_le_bytes();
    let (out, _) = convert(&source, &Target::element_type(ElementType::Float32), &bytes);
    assert_eq!(
        f32::from_le_bytes(out.try_into().unwrap()),
        -(2f32.powi(63))
    );

    // float16's exponent stops at 15, and it has an infinity.
    let (out, _) = convert(&source, &Target::element_type(ElementType::Float16), &bytes);
    assert_eq!(f16_words(&out), [0xFC00], "negative infinity");

    // uint64::MAX needs 64 significand bits: every target rounds it, and float32 rounds
    // it to 2^64 rather than refusing.
    let source = tensor(ElementType::Uint64, vec![1]);
    let bytes = u64::MAX.to_le_bytes();
    let (out, _) = convert(&source, &Target::element_type(ElementType::Float32), &bytes);
    assert_eq!(f32::from_le_bytes(out.try_into().unwrap()), 2f32.powi(64));
    // float8_e4m3 has no infinity, so it saturates at its largest finite value.
    let (out, _) = convert(
        &source,
        &Target::element_type(ElementType::Float8E4M3),
        &bytes,
    );
    assert_eq!(f8e4m3_value(out[0]), 448.0);
}

/// An integer narrowing and a layout change are one pass and two questions: the survey
/// answers the range, and the layout is settled from the descriptors.
#[test]
fn an_integer_narrowing_composes_with_a_layout_change() {
    // A 2×3 int32 row-major tensor holding 1..=6.
    let source = tensor(ElementType::Int32, vec![2, 3]);
    let bytes: Vec<u8> = (1i32..=6).flat_map(|v| v.to_le_bytes()).collect();
    let target = Target::layout(LayoutDescriptor::ColMajor).with_element_type(ElementType::Int8);
    let Planned::NeedsSurvey(survey) = plan(&source, &target).unwrap() else {
        panic!("the element type is gated even though the layout is not")
    };
    assert_eq!(
        survey.questions(),
        [SurveyQuestion::IntegerRange {
            min: -128,
            max: 127
        }],
        "the layout contributes no question"
    );
    assert_eq!(
        survey.outputs().expect("the descriptors are determined")[0].layout,
        LayoutDescriptor::ColMajor
    );

    let ready = survey.survey(&[&[&bytes]]).unwrap();
    // Column-major order, in int8: 1, 4, 2, 5, 3, 6.
    assert_eq!(run(&ready, &bytes), [1, 4, 2, 5, 3, 6]);
}

/// An empty tensor has no value a survey could refuse, so a narrowing integer cast over
/// one is `Ready` — the same reason a broadcast collapse over an empty tensor is.
#[test]
fn an_empty_tensor_narrows_without_a_survey() {
    let source = tensor(ElementType::Int32, vec![0, 4]);
    let Planned::Ready(ready) = plan(&source, &Target::element_type(ElementType::Int8)).unwrap()
    else {
        panic!("a survey over no elements would pass, so the caller must not pay for one")
    };
    assert_eq!(ready.outputs()[0].element_type, ElementType::Int8);
    // One destination is still published, of zero bytes: the output has a buffer, and it
    // is empty.
    assert_eq!(ready.destinations(0)[0].byte_size, 0);
    let mut out: [u8; 0] = [];
    let report = ready
        .run(&[&[&[]]], &mut [&mut [&mut out[..]]])
        .expect("an empty conversion is still a conversion");
    assert_eq!(report.elements_written(), 0);
}

/// Serial, item-by-item and parallel execution write the same bytes — the partition
/// invariant, on a cast large enough to be split.
#[test]
#[cfg(feature = "rayon")]
fn an_integer_cast_runs_the_same_on_every_path() {
    // Over 1 MiB of output, so the plan is several work items.
    let elements = 400_000u64;
    let source = tensor(ElementType::Int32, vec![elements]);
    let bytes: Vec<u8> = (0..elements as i32)
        .flat_map(|v| (v % 1000 - 500).to_le_bytes())
        .collect();
    let (serial, ready) = convert(&source, &Target::element_type(ElementType::Int64), &bytes);
    assert!(ready.work_item_count() > 1, "one item proves nothing here");

    let mut by_item = AlignedDestination::for_destination(ready.destinations(0)[0]).unwrap();
    for item in (0..ready.work_item_count()).rev() {
        ready
            .run_range(
                &[&[&bytes]],
                &mut [&mut [by_item.as_mut_slice()]],
                item..item + 1,
            )
            .unwrap();
    }
    assert_eq!(by_item.as_slice(), &serial[..], "items in reverse order");

    let mut parallel = AlignedDestination::for_destination(ready.destinations(0)[0]).unwrap();
    ready
        .run_parallel(&[&[&bytes]], &mut [&mut [parallel.as_mut_slice()]])
        .unwrap();
    assert_eq!(parallel.as_slice(), &serial[..], "on the thread pool");
}

/// An integer conversion carries the statistics section in both directions, which a
/// narrowing float cast does not: out of range it is refused rather than approximated,
/// so a plan that runs converted every value exactly (ADR-044 § 7).
#[test]
fn an_integer_cast_keeps_the_statistics_a_narrowing_float_cast_would_drop() {
    let source = with_statistics(
        ElementType::Int32,
        vec![2],
        Some(Statistics {
            computed_mask: StatisticsMask(StatisticsMask::VALUE_RANGE_VALID),
            nnz: 0,
            sparsity_ratio: 0.0,
            value_min: -5.0,
            value_max: 5.0,
            value_abs_max: 5.0,
            value_mean: 0.0,
            value_stddev: 0.0,
            nm_n: 0,
            nm_m: 0,
            has_nan: false,
            has_inf: false,
        }),
    );
    // Narrowing by range, so the plan is gated — and the section survives the survey.
    let Planned::NeedsSurvey(survey) =
        plan(&source, &Target::element_type(ElementType::Int8)).unwrap()
    else {
        panic!("int32 → int8 is gated")
    };
    assert_eq!(
        survey.outputs().expect("the descriptors are determined")[0]
            .statistics
            .as_ref()
            .map(|s| (s.value_min, s.value_max)),
        Some((-5.0, 5.0))
    );

    // int32 → float32 rounds above 2^24, so the section goes.
    let Planned::Ready(lossy) = plan(&source, &Target::element_type(ElementType::Float32)).unwrap()
    else {
        panic!("an integer source is never gated")
    };
    assert!(lossy.outputs()[0].statistics.is_none());
    assert!(!lossy.outputs()[0].flags().has_statistics());

    // An **exact** integer → float cast keeps it: float32 holds every int16, and
    // float6_e2m3 every int2 — the second being the pair where the target's largest
    // exponent is below its own significand width, which is no reason to drop anything.
    for (source_type, target_type) in [
        (ElementType::Int16, ElementType::Float32),
        (ElementType::Int2, ElementType::Float6E2M3),
    ] {
        let source = with_statistics(
            source_type,
            vec![2],
            Some(Statistics {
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
            }),
        );
        let Planned::Ready(exact) = plan(&source, &Target::element_type(target_type)).unwrap()
        else {
            panic!("{source_type} → {target_type} is not gated")
        };
        assert_eq!(
            exact.outputs()[0]
                .statistics
                .as_ref()
                .map(|s| (s.value_min, s.value_max)),
            Some((-1.0, 1.0)),
            "{source_type} → {target_type} is exact, so the section is true"
        );
    }
}

#[test]
fn an_extension_typed_tensor_moves_but_never_casts() {
    // 2×2 rather than 1-D: a rank-1 column-major target addresses identically to
    // row-major, which the plan answers by aliasing, and nothing would be converted.
    let shape = Shape::new(vec![2, 2]).unwrap();
    // A private 16-bit integer type: wide enough to size a buffer, opaque as a value.
    let extension =
        ExtensionTypeDescriptor::new(16, 1, false, true, 0, 0, 0, 0, false, false).unwrap();
    let handle = BufferHandle::new(
        8,
        MIN_BUFFER_ALIGNMENT,
        DeviceTag::Cpu,
        SyncMode::ProducerSynced,
    )
    .unwrap();
    let source = TensorDescriptor::new(
        1,
        0,
        ElementType::Extension(0xF1),
        shape,
        0,
        LayoutDescriptor::RowMajor,
        vec![handle],
        None,
        None,
        None,
        Some(extension),
    )
    .unwrap();

    // Casting it is refused in both directions.
    let err = plan(&source, &Target::element_type(ElementType::Float32)).unwrap_err();
    assert!(
        matches!(&err, Error::UnsupportedConversion { reason, .. } if reason.contains("extension")),
        "{err}"
    );
    let float32 = tensor(ElementType::Float32, vec![4]);
    let err = plan(
        &float32,
        &Target::element_type(ElementType::Extension(0xF1)),
    )
    .unwrap_err();
    assert!(
        matches!(&err, Error::UnsupportedConversion { reason, .. } if reason.contains("extension")),
        "{err}"
    );

    // Moving it is not: a layout conversion of the same private type still works.
    let (_, ready) = convert(
        &source,
        &Target::layout(LayoutDescriptor::ColMajor),
        &[1, 2, 3, 4, 5, 6, 7, 8],
    );
    assert_eq!(
        ready.outputs()[0].element_type,
        ElementType::Extension(0xF1)
    );
}

// ── What a run reports ────────────────────────────────────────────────────────

/// `RunReport::bytes_written` is the volume the run actually wrote, and a cast is where
/// that number used to be wrong: the two sides' element widths differ, and the destination
/// width's unit is bytes for a whole-byte type and bits for a packed one. Scaling the
/// element count and dividing by eight is right in one unit only — `float32` → `float16`
/// over 16 elements reported 4 bytes where it wrote 32.
#[test]
fn a_casts_byte_report_is_the_volume_it_wrote() {
    let source = tensor(ElementType::Float32, vec![4, 4]);
    let bytes = vec![0u8; 64];

    // A whole-byte destination: 16 `float16` elements are 32 bytes.
    let Planned::Ready(ready) = plan(&source, &Target::element_type(ElementType::Float16)).unwrap()
    else {
        panic!("widening to float16 from float32 is gated on nothing here")
    };
    let mut out = AlignedDestination::for_destination(ready.destinations(0)[0]).unwrap();
    let report = ready
        .run(&[&[&bytes]], &mut [&mut [out.as_mut_slice()]])
        .unwrap();
    assert_eq!(ready.destinations(0)[0].byte_size, 32);
    assert_eq!(report.elements_written(), 16);
    assert_eq!(report.bytes_written(), 32);

    // A packed destination: 16 `float4_e2m1` elements are 8 bytes, two to a byte. Surveyed
    // because that type has neither a NaN nor an infinity; all-zero data passes.
    let Planned::NeedsSurvey(survey) =
        plan(&source, &Target::element_type(ElementType::Float4E2M1)).unwrap()
    else {
        panic!("a target with no infinity is surveyed")
    };
    let ready = survey
        .survey(&[&[&bytes]])
        .expect("zeros are representable");
    let mut out = AlignedDestination::for_destination(ready.destinations(0)[0]).unwrap();
    let report = ready
        .run(&[&[&bytes]], &mut [&mut [out.as_mut_slice()]])
        .unwrap();
    assert_eq!(ready.destinations(0)[0].byte_size, 8);
    assert_eq!(report.elements_written(), 16);
    assert_eq!(report.bytes_written(), 8);
}
