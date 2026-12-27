//! The dense layouts with no stride vector: tiled, Morton and Hilbert.
//!
//! Every conversion here is checked against an **independent oracle** — `hurray-core`'s
//! own `LayoutDescriptor::element_offset`, which computes a tile index and an intra-tile
//! offset directly from the spec's formula rather than from the per-axis tables the engine
//! walks. Two implementations of one spec section agreeing is the whole point; a test that
//! compared the engine against itself would pass on a wrong formula.
//!
//! The second theme is **padding**. A tiled buffer holds whole tiles and a Morton buffer a
//! whole power-of-two cube (`tiled.md § Boundary Padding`, `morton.md § Buffer Size`), so
//! a conversion into one leaves bytes no logical index addresses. Their values are
//! undefined by the specification, which this crate honours by not writing them — so the
//! write-once invariant of `address_safety.rs` becomes write-*at-most*-once here, and
//! `padding_is_left_exactly_as_the_caller_allocated_it` is what pins the difference.

use hurray_core::descriptor::TensorDescriptor;
use hurray_core::layout::{HilbertLayout, MortonLayout, StridedLayout, TiledLayout};
use hurray_core::{
    BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode, MIN_BUFFER_ALIGNMENT,
};
use hurray_transcode::{
    plan, AlignedDestination, BufferPlan, Error, Planned, ReadyPlan, SurveyQuestion, Target,
};

// ── Fixtures ──────────────────────────────────────────────────────────────────

fn descriptor(
    dims: &[u64],
    layout: LayoutDescriptor,
    byte_size: u64,
    elem: ElementType,
) -> TensorDescriptor {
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
        elem,
        Shape::new(dims.to_vec()).unwrap(),
        0,
        layout,
        vec![handle],
        None,
        None,
        None,
        None,
    )
    .unwrap()
}

fn tiled(tile_shape: Vec<u64>, outer: u8, inner: u8) -> LayoutDescriptor {
    LayoutDescriptor::Tiled(Box::new(
        TiledLayout::new(tile_shape, outer, inner, None, None, None).unwrap(),
    ))
}

fn morton(bits: Vec<u32>) -> LayoutDescriptor {
    LayoutDescriptor::Morton(MortonLayout::new(bits).unwrap())
}

fn hilbert(order: u32, rank: u32) -> LayoutDescriptor {
    LayoutDescriptor::Hilbert(HilbertLayout::new(order, rank).unwrap())
}

/// Every index of `dims`, in row-major order.
fn indices(dims: &[u64]) -> Vec<Vec<u64>> {
    let total: u64 = dims.iter().product();
    (0..total)
        .map(|flat| {
            let mut rest = flat;
            let mut index = vec![0u64; dims.len()];
            for k in (0..dims.len()).rev() {
                index[k] = rest % dims[k];
                rest /= dims[k];
            }
            index
        })
        .collect()
}

/// The buffer size a layout needs, through core's own rule.
fn buffer_bytes(layout: &LayoutDescriptor, dims: &[u64], elem_bytes: u64) -> u64 {
    let shape = Shape::new(dims.to_vec()).unwrap();
    layout.buffer_element_count(&shape).unwrap().unwrap() * elem_bytes
}

/// The conversion, computed element by element from `element_offset` alone.
///
/// The oracle: no table, no stride vector, no work items — the spec's address formula
/// applied to every index in turn.
fn oracle(
    source: &[u8],
    dims: &[u64],
    from: &LayoutDescriptor,
    to: &LayoutDescriptor,
    elem_bytes: usize,
    fill: u8,
    out_bytes: usize,
) -> Vec<u8> {
    let shape = Shape::new(dims.to_vec()).unwrap();
    let mut out = vec![fill; out_bytes];
    for index in indices(dims) {
        let from_at = from.element_offset(&index, &shape).unwrap() as usize * elem_bytes;
        let to_at = to.element_offset(&index, &shape).unwrap() as usize * elem_bytes;
        out[to_at..to_at + elem_bytes].copy_from_slice(&source[from_at..from_at + elem_bytes]);
    }
    out
}

fn ready(source: &TensorDescriptor, target: &Target) -> ReadyPlan {
    match plan(source, target).unwrap() {
        Planned::Ready(ready) => ready,
        Planned::NeedsSurvey(_) => panic!("no survey is needed for a dense target"),
    }
}

/// Runs a conversion into a destination pre-filled with `fill`.
///
/// The fill is what makes padding visible: a byte the run does not write still holds it.
fn convert_with_fill(plan: &ReadyPlan, source: &[u8], fill: u8) -> Vec<u8> {
    let mut out = AlignedDestination::for_destination(plan.destinations(0)[0]).unwrap();
    out.as_mut_slice().fill(fill);
    plan.run(&[&[source]], &mut [&mut [out.as_mut_slice()]])
        .unwrap();
    out.as_slice().to_vec()
}

/// Every (dims, layout) pair this file converts in both directions.
fn cases() -> Vec<(Vec<u64>, LayoutDescriptor)> {
    vec![
        // The spec's own tiled example: shape [6, 8] in 2×4 tiles.
        (vec![6, 8], tiled(vec![2, 4], 0x01, 0x01)),
        // Boundary padding on both axes: a 3×3 grid of 2×2 tiles holds 25 elements in 36.
        (vec![5, 5], tiled(vec![2, 2], 0x01, 0x01)),
        // Column-major tile grid, and a column-major order inside each tile.
        (vec![5, 5], tiled(vec![2, 2], 0x02, 0x01)),
        (vec![5, 5], tiled(vec![2, 2], 0x01, 0x02)),
        (vec![6, 6], tiled(vec![6, 6], 0x01, 0x01)), // a single tile
        (vec![4, 4], tiled(vec![1, 4], 0x01, 0x01)), // one tile per row
        (vec![3, 4, 5], tiled(vec![2, 2, 2], 0x01, 0x01)),
        // NCHWc16's shape: blocking is a tiled layout over the channel axis.
        (vec![2, 32, 3, 3], tiled(vec![1, 16, 1, 1], 0x01, 0x01)),
        (vec![4, 4], morton(vec![2, 2])),
        (vec![3, 3], morton(vec![2, 2])), // padded cube
        (vec![3, 3, 3], morton(vec![2, 2, 2])),
        (vec![4, 4], hilbert(2, 2)),
        (vec![8, 8], hilbert(3, 2)),
        (vec![4, 4, 4], hilbert(2, 3)),
    ]
}

// ── 1. Spec fidelity, in both directions ─────────────────────────────────────

/// Into a layout with no stride vector: the engine's output is byte-identical to the
/// oracle's, padding excluded (the oracle leaves padding at the fill, and so does the
/// engine — which the next test is about).
#[test]
fn converting_into_a_non_affine_layout_matches_the_spec_address_formula() {
    const FILL: u8 = 0xAB;
    for (dims, target) in cases() {
        for elem in [
            ElementType::Uint8,
            ElementType::Uint16,
            ElementType::Float64,
        ] {
            let elem_bytes = elem.bit_width() as usize / 8;
            let total: usize = dims.iter().product::<u64>() as usize;
            let source: Vec<u8> = (0..total * elem_bytes).map(|i| (i % 251) as u8).collect();
            let from = LayoutDescriptor::RowMajor;
            let descriptor = descriptor(&dims, from.clone(), (total * elem_bytes) as u64, elem);
            let plan = ready(&descriptor, &Target::layout(target.clone()));
            let out = convert_with_fill(&plan, &source, FILL);
            let expected = oracle(&source, &dims, &from, &target, elem_bytes, FILL, out.len());
            assert_eq!(
                out,
                expected,
                "{dims:?} → layout 0x{:02X} at {elem_bytes} bytes/element",
                target.tag()
            );
        }
    }
}

/// Out of a layout with no stride vector, into row-major. The source buffer is built by
/// the oracle, so this direction is not the inverse of a function under test.
#[test]
fn converting_out_of_a_non_affine_layout_matches_the_spec_address_formula() {
    for (dims, from) in cases() {
        let elem_bytes = 2usize;
        let total: usize = dims.iter().product::<u64>() as usize;
        let logical: Vec<u8> = (0..total * elem_bytes).map(|i| (i % 251) as u8).collect();
        // The source *in* the exotic layout, laid out by the oracle from row-major data.
        let stored = oracle(
            &logical,
            &dims,
            &LayoutDescriptor::RowMajor,
            &from,
            elem_bytes,
            0,
            buffer_bytes(&from, &dims, elem_bytes as u64) as usize,
        );
        let descriptor = descriptor(
            &dims,
            from.clone(),
            stored.len() as u64,
            ElementType::Uint16,
        );
        let plan = ready(&descriptor, &Target::layout(LayoutDescriptor::RowMajor));
        let out = convert_with_fill(&plan, &stored, 0);
        assert_eq!(
            out,
            logical,
            "layout 0x{:02X} over {dims:?} → row-major",
            from.tag()
        );
    }
}

/// The spec's Hilbert conformance table, through a whole conversion rather than through
/// an address call: element `h` of the row-major source must land at index `X` of a 4×4
/// Hilbert destination.
#[test]
fn the_hilbert_conformance_table_survives_a_conversion() {
    // `hilbert.md § Conformance Check`, as (h, X[0], X[1]).
    let table: &[(usize, u64, u64)] = &[
        (0, 0, 0),
        (1, 1, 0),
        (2, 1, 1),
        (3, 0, 1),
        (4, 0, 2),
        (5, 0, 3),
        (6, 1, 3),
        (7, 1, 2),
        (8, 2, 2),
        (9, 2, 3),
        (10, 3, 3),
        (11, 3, 2),
        (12, 3, 1),
        (13, 2, 1),
    ];
    let source: Vec<u8> = (0u8..16).collect();
    let descriptor = descriptor(&[4, 4], LayoutDescriptor::RowMajor, 16, ElementType::Uint8);
    let plan = ready(&descriptor, &Target::layout(hilbert(2, 2)));
    let out = convert_with_fill(&plan, &source, 0);
    for &(h, x0, x1) in table {
        // The row-major value at [x0, x1] is x0 * 4 + x1.
        assert_eq!(
            out[h],
            (x0 * 4 + x1) as u8,
            "Hilbert index {h} should hold the element at [{x0}, {x1}]"
        );
    }
}

// ── 2. Padding ────────────────────────────────────────────────────────────────

/// A padded destination is sized for whole tiles — or a whole cube — and not for the
/// elements that exist. A caller budgeting an allocation sees that before any byte moves.
#[test]
fn a_padded_destination_is_sized_for_its_padding() {
    // 25 elements of uint8 in a 3×3 grid of 2×2 tiles: 36 bytes.
    let source = descriptor(&[5, 5], LayoutDescriptor::RowMajor, 25, ElementType::Uint8);
    let plan = ready(&source, &Target::layout(tiled(vec![2, 2], 0x01, 0x01)));
    assert_eq!(plan.destinations(0)[0].byte_size, 36);

    // 9 elements of uint8 in a Morton cube of 2^(2+2): 16 bytes.
    let source = descriptor(&[3, 3], LayoutDescriptor::RowMajor, 9, ElementType::Uint8);
    let plan = ready(&source, &Target::layout(morton(vec![2, 2])));
    assert_eq!(plan.destinations(0)[0].byte_size, 16);

    // The output descriptor's buffer handle agrees with the destination it asks for.
    assert_eq!(plan.outputs()[0].buffers[0].byte_size(), 16);
}

/// Padding bytes are **not written**: the specification leaves their values undefined and
/// forbids a reader from addressing them, so the conversion spends no time on them. A
/// caller who wants them zeroed zeroes its own allocation.
#[test]
fn padding_is_left_exactly_as_the_caller_allocated_it() {
    const FILL: u8 = 0x5A;
    for (dims, target) in cases() {
        let total: usize = dims.iter().product::<u64>() as usize;
        let source: Vec<u8> = (0..total).map(|i| (i % 251) as u8).collect();
        let shape = Shape::new(dims.clone()).unwrap();
        let descriptor = descriptor(
            &dims,
            LayoutDescriptor::RowMajor,
            total as u64,
            ElementType::Uint8,
        );
        let plan = ready(&descriptor, &Target::layout(target.clone()));
        let out = convert_with_fill(&plan, &source, FILL);

        // Every offset a logical index addresses, by the oracle.
        let addressed: std::collections::HashSet<usize> = indices(&dims)
            .iter()
            .map(|index| target.element_offset(index, &shape).unwrap() as usize)
            .collect();
        for (at, &byte) in out.iter().enumerate() {
            if !addressed.contains(&at) {
                assert_eq!(
                    byte,
                    FILL,
                    "layout 0x{:02X} over {dims:?} wrote padding byte {at}",
                    target.tag()
                );
            }
        }
        // And the padding is real for the padded cases: the test would be vacuous if the
        // addressed set covered the buffer in every case.
        if dims == vec![5, 5] {
            assert!(addressed.len() < out.len());
        }
    }
}

/// The property the write-at-most-once invariant rests on: the **specification's own**
/// address function sends distinct indices to distinct elements, for every supported
/// layout and shape.
///
/// Note what this does and does not observe. It walks `element_offset` — the reference
/// function — and not the engine's writes, so it establishes the premise rather than the
/// conclusion. That the engine then writes where the premise says is covered by the oracle
/// comparisons above, by `padding_is_left_exactly_as_the_caller_allocated_it`, and for the
/// raw-pointer path by `serial_and_parallel_agree_on_a_padded_destination` under Miri.
#[test]
fn the_reference_address_function_is_injective_for_every_supported_layout() {
    for (dims, target) in cases() {
        let shape = Shape::new(dims.clone()).unwrap();
        let mut writes = std::collections::HashMap::<u64, usize>::new();
        for index in indices(&dims) {
            *writes
                .entry(target.element_offset(&index, &shape).unwrap())
                .or_default() += 1;
        }
        assert!(
            writes.values().all(|&n| n == 1),
            "layout 0x{:02X} over {dims:?} addresses one element from two indices",
            target.tag()
        );
        let total: u64 = dims.iter().product();
        assert_eq!(writes.len() as u64, total);
    }
}

// ── 3. Plans with no work ─────────────────────────────────────────────────────

/// A target spelling the source's own layout is an alias, whichever layout that is: the
/// equality test is on the addressing, not on the stride vector that only three layouts
/// have.
#[test]
fn a_non_affine_target_equal_to_the_source_is_an_alias() {
    for (dims, layout) in cases() {
        let bytes = buffer_bytes(&layout, &dims, 1);
        let source = descriptor(&dims, layout.clone(), bytes, ElementType::Uint8);
        let plan = ready(&source, &Target::layout(layout.clone()));
        assert_eq!(
            plan.buffer_plans(0),
            [BufferPlan::Alias {
                input: 0,
                buffer: 0
            }],
            "layout 0x{:02X} over {dims:?} should alias itself",
            layout.tag()
        );
        assert_eq!(plan.work_item_count(), 0);
        assert!(plan.destinations(0).is_empty());
    }
}

/// A Morton layout with unequal `morton_bits` is refused, because `morton.md`'s index
/// formula and its buffer-size formula disagree about where the last element goes: the
/// code `b × rank + d` skips the positions an exhausted dimension would have used, so over
/// bits `[2, 3]` the index `[3, 6]` encodes to 45 where § Buffer Size allows 32 elements.
/// Choosing a reading would mis-order data for any peer that chose the other.
#[test]
fn a_morton_layout_with_unequal_bits_is_refused() {
    let source = descriptor(&[4, 7], LayoutDescriptor::RowMajor, 28, ElementType::Uint8);
    let err = plan(&source, &Target::layout(morton(vec![2, 3]))).unwrap_err();
    match err {
        Error::UnsupportedConversion { reason, .. } => {
            assert!(reason.contains("unequal morton_bits"), "{reason}");
        }
        other => panic!("expected an unsupported-conversion refusal, got {other}"),
    }
    // Equal bits over the same rank are converted: the contradiction is specific to the
    // unequal case, and this is what keeps the refusal from reading as "Morton is unsupported".
    let source = descriptor(&[4, 4], LayoutDescriptor::RowMajor, 16, ElementType::Uint8);
    assert!(plan(&source, &Target::layout(morton(vec![2, 2]))).is_ok());
}

/// An empty tensor addresses nothing, so a padded layout pads nothing: the destination is
/// zero bytes, not a grid of empty tiles.
#[test]
fn an_empty_tensor_in_a_padded_layout_needs_no_buffer() {
    for target in [tiled(vec![2, 2], 0x01, 0x01), morton(vec![2, 2])] {
        for dims in [vec![0u64, 4], vec![4, 0], vec![0, 0]] {
            let source = descriptor(&dims, LayoutDescriptor::RowMajor, 0, ElementType::Uint8);
            let plan = ready(&source, &Target::layout(target.clone()));
            assert_eq!(plan.destinations(0)[0].byte_size, 0);
            assert_eq!(plan.work_item_count(), 0);
            let report = plan.run(&[&[&[]]], &mut [&mut [&mut []]]).unwrap();
            assert_eq!(report.elements_written(), 0);
        }
    }
}

// ── 3b. Broadcast collapse out of a layout with no stride vector ─────────────

/// Collapsing an axis is admissible only if the data repeats along it, and **that is a
/// question about values, not about how the source addresses them**. A tiled, Morton or
/// Hilbert source addresses every index distinctly, so nothing but the data can say — the
/// plan must ask for a survey, and the survey must refuse data that does not repeat.
///
/// Reading the question off the source's addressing form instead was a silent value loss:
/// a tiled `[[1, 2], [3, 4]]` into strides `[0, 1]` planned as `Ready` and produced
/// `[[1, 2]]`, discarding 3 and 4.
#[test]
fn a_non_affine_source_into_a_broadcast_target_is_surveyed_and_refused() {
    let dims = [2u64, 2];
    let collapsing = LayoutDescriptor::Strided(StridedLayout::new(vec![0, 1]));
    for layout in [
        tiled(vec![2, 1], 0x01, 0x01),
        tiled(vec![1, 2], 0x02, 0x01),
        morton(vec![1, 1]),
        hilbert(1, 2),
    ] {
        // Logical [[1, 2], [3, 4]]: axis 0 does **not** repeat.
        let logical: Vec<u8> = vec![1, 2, 3, 4];
        let stored = oracle(
            &logical,
            &dims,
            &LayoutDescriptor::RowMajor,
            &layout,
            1,
            0,
            buffer_bytes(&layout, &dims, 1) as usize,
        );
        let source = descriptor(
            &dims,
            layout.clone(),
            stored.len() as u64,
            ElementType::Uint8,
        );

        let Planned::NeedsSurvey(survey) =
            plan(&source, &Target::layout(collapsing.clone())).unwrap()
        else {
            panic!(
                "layout 0x{:02X}: collapsing an axis of a non-affine source must ask the data",
                layout.tag()
            )
        };
        assert!(matches!(
            survey.questions(),
            [SurveyQuestion::BroadcastRepetition { axes }] if axes.as_slice() == [0]
        ));
        let err = survey.survey(&[&[&stored]]).unwrap_err();
        assert!(
            matches!(err, Error::RepetitionNotHeld { dim: 0, .. }),
            "layout 0x{:02X}: the survey must refuse data that does not repeat, got {err}",
            layout.tag()
        );
    }
}

/// The same conversion where the data *does* repeat: the survey passes, and the run writes
/// one row rather than two.
#[test]
fn a_non_affine_source_whose_values_repeat_collapses_after_a_survey() {
    let dims = [2u64, 2];
    let collapsing = LayoutDescriptor::Strided(StridedLayout::new(vec![0, 1]));
    for layout in [
        tiled(vec![2, 1], 0x01, 0x01),
        tiled(vec![1, 2], 0x02, 0x01),
        morton(vec![1, 1]),
        hilbert(1, 2),
    ] {
        // Logical [[7, 8], [7, 8]]: axis 0 repeats, so one row carries the whole tensor.
        let logical: Vec<u8> = vec![7, 8, 7, 8];
        let stored = oracle(
            &logical,
            &dims,
            &LayoutDescriptor::RowMajor,
            &layout,
            1,
            0,
            buffer_bytes(&layout, &dims, 1) as usize,
        );
        let source = descriptor(
            &dims,
            layout.clone(),
            stored.len() as u64,
            ElementType::Uint8,
        );

        let Planned::NeedsSurvey(survey) =
            plan(&source, &Target::layout(collapsing.clone())).unwrap()
        else {
            panic!("layout 0x{:02X}: a collapse is survey-gated", layout.tag())
        };
        let ready = survey.survey(&[&[&stored]]).unwrap();
        assert_eq!(ready.destinations(0)[0].byte_size, 2);
        let out = convert_with_fill(&ready, &stored, 0);
        assert_eq!(out, vec![7, 8], "layout 0x{:02X}", layout.tag());
    }
}

/// An affine source that already broadcasts the axis needs no survey: it holds one value
/// there by construction. The shortcut is about the *source's* zero stride, which is the
/// only thing the addressing form can settle.
#[test]
fn an_affine_source_that_already_broadcasts_needs_no_survey() {
    let broadcast = LayoutDescriptor::Strided(StridedLayout::new(vec![0, 1]));
    let source = descriptor(&[2, 2], broadcast.clone(), 2, ElementType::Uint8);
    assert!(matches!(
        plan(&source, &Target::layout(broadcast)).unwrap(),
        Planned::Ready(_)
    ));
}

// ── 3c. Identical addressing, different storage ──────────────────────────────

/// Two tiled layouts can place every logical element at the same offset and still need
/// different buffers, because a tiled buffer holds whole **tiles**. Aliasing on the
/// strength of equal addressing alone would publish an output descriptor whose buffer is
/// smaller than its own layout requires.
///
/// Both directions are asserted, because they are not symmetric: the larger tile needs a
/// copy, while the smaller one fits in the buffer it is handed and aliases legitimately.
#[test]
fn identical_addressing_with_a_larger_padding_requirement_is_not_aliased() {
    let dims = [1u64, 2];
    let narrow = tiled(vec![1, 2], 0x01, 0x01); // 2 elements, no padding
    let wide = tiled(vec![1, 4], 0x01, 0x01); // 4 elements, 2 of padding
    let shape = Shape::new(dims.to_vec()).unwrap();

    // The premise: the two layouts address the two logical elements identically.
    assert_eq!(
        narrow.separable_axis_offsets(&shape).unwrap(),
        wide.separable_axis_offsets(&shape).unwrap()
    );
    assert_eq!(narrow.buffer_element_count(&shape).unwrap(), Some(2));
    assert_eq!(wide.buffer_element_count(&shape).unwrap(), Some(4));

    // Narrow → wide: the source's two bytes cannot hold the target's four, so the plan
    // produces a buffer instead of aliasing one.
    let source = descriptor(&dims, narrow.clone(), 2, ElementType::Uint8);
    let plan_out = ready(&source, &Target::layout(wide.clone()));
    assert_eq!(
        plan_out.buffer_plans(0),
        [BufferPlan::Produce {
            byte_size: 4,
            alignment: MIN_BUFFER_ALIGNMENT
        }]
    );
    assert_eq!(plan_out.outputs()[0].buffers[0].byte_size(), 4);
    let out = convert_with_fill(&plan_out, &[5, 6], 0);
    assert_eq!(&out[..2], &[5, 6]);

    // Wide → narrow: four bytes hold the narrow layout's two, so this one aliases.
    let source = descriptor(&dims, wide, 4, ElementType::Uint8);
    let plan_back = ready(&source, &Target::layout(narrow));
    assert_eq!(
        plan_back.buffer_plans(0),
        [BufferPlan::Alias {
            input: 0,
            buffer: 0
        }]
    );
}

/// The storage check is made at the offset the alias would **keep**, not from byte 0. A
/// buffer with room for the target's layout at its start can still be short of it at the
/// source's `byte_offset`.
#[test]
fn an_alias_accounts_for_the_source_byte_offset() {
    let dims = [1u64, 2];
    let narrow = tiled(vec![1, 2], 0x01, 0x01); // needs 2 elements
    let wide = tiled(vec![1, 4], 0x01, 0x01); // needs 4, and addresses them identically
    let handle = BufferHandle::new(
        6,
        MIN_BUFFER_ALIGNMENT,
        DeviceTag::Cpu,
        SyncMode::ProducerSynced,
    )
    .unwrap();
    // Six bytes, the tensor starting at byte 4: the narrow layout fits (4 + 2 = 6) and the
    // wide one does not (4 + 4 = 8), though both address the two elements at 4 and 5.
    let source = TensorDescriptor::new(
        1,
        0,
        ElementType::Uint8,
        Shape::new(dims.to_vec()).unwrap(),
        4,
        narrow,
        vec![handle],
        None,
        None,
        None,
        None,
    )
    .unwrap();
    let plan_out = ready(&source, &Target::layout(wide));
    assert_eq!(
        plan_out.buffer_plans(0),
        [BufferPlan::Produce {
            byte_size: 4,
            alignment: MIN_BUFFER_ALIGNMENT
        }],
        "the alias must account for the 4 bytes the source offset consumes"
    );
    // And the produced output is based at 0, since its own layout has no negative reach.
    assert_eq!(plan_out.outputs()[0].byte_offset, 0);
}

// ── 4. Recursive tiling ───────────────────────────────────────────────────────

/// Hierarchical blocking — 4×4 L2 tiles of 2×2 L1 tiles — converts, because the inner
/// tile shape divides the outer one and the tile then holds exactly `product(tile_shape)`
/// elements. (The non-dividing case is refused; see `dense_layouts.rs`.)
#[test]
fn a_recursive_tiling_whose_tiles_divide_is_converted() {
    let recursive = LayoutDescriptor::Tiled(Box::new(
        TiledLayout::new(
            vec![4, 4],
            0x01,
            0x04,
            None,
            None,
            Some(Box::new(
                TiledLayout::new(vec![2, 2], 0x01, 0x01, None, None, None).unwrap(),
            )),
        )
        .unwrap(),
    ));
    let dims = [8u64, 8];
    let source: Vec<u8> = (0..64).map(|i| i as u8).collect();
    let descriptor = descriptor(&dims, LayoutDescriptor::RowMajor, 64, ElementType::Uint8);
    let plan = ready(&descriptor, &Target::layout(recursive.clone()));
    assert_eq!(plan.destinations(0)[0].byte_size, 64); // no padding: 8 divides 4 divides 2
    let out = convert_with_fill(&plan, &source, 0);
    let expected = oracle(
        &source,
        &dims,
        &LayoutDescriptor::RowMajor,
        &recursive,
        1,
        0,
        64,
    );
    assert_eq!(out, expected);

    // The first L2 tile holds the top-left 4×4 block, and within it the first L1 tile
    // holds the top-left 2×2 block: elements 0, 1, 8, 9 of the row-major source.
    assert_eq!(&out[..4], &[0, 1, 8, 9]);
}

// ── 5. A tiled source whose buffer omits the padding ─────────────────────────

/// A tiled descriptor whose buffer holds only its elements, not its tiles, is refused:
/// `§ Boundary Padding` requires storage for whole tiles, and the conversion would read
/// past the buffer's end.
#[test]
fn a_tiled_source_buffer_must_hold_its_padding() {
    let layout = tiled(vec![2, 2], 0x01, 0x01);
    // 25 elements, declared with 25 bytes where 36 are required — a 3×3 grid of 2×2 tiles.
    // `TensorDescriptor::new` refuses that descriptor since issue #349, so the plan's own
    // bound is reached through a struct literal: a producer that bypassed the constructor,
    // or a descriptor decoded by an older version, must still be refused here.
    let source = TensorDescriptor {
        version_major: 1,
        version_minor: 0,
        element_type: ElementType::Uint8,
        shape: Shape::new(vec![5, 5]).unwrap(),
        byte_offset: 0,
        layout,
        buffers: vec![BufferHandle::new(
            25,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap()],
        quantization: None,
        shard: None,
        statistics: None,
        extension_type: None,
        composite_member: None,
    };
    let err = plan(&source, &Target::layout(LayoutDescriptor::RowMajor)).unwrap_err();
    let message = err.to_string();
    assert!(
        message.contains("36") && message.contains("25"),
        "the refusal should name both sizes: {message}"
    );
}

// ── 6. Round trip ─────────────────────────────────────────────────────────────

/// Through every dense layout and back: the logical tensor is unchanged. A conversion
/// that lost or duplicated an element would show here even if both directions shared a
/// wrong address formula — the source is the comparison.
#[test]
fn a_round_trip_through_every_dense_layout_restores_the_source() {
    for (dims, exotic) in cases() {
        let total: usize = dims.iter().product::<u64>() as usize;
        let logical: Vec<u8> = (0..total).map(|i| (i % 251) as u8).collect();
        let rm = descriptor(
            &dims,
            LayoutDescriptor::RowMajor,
            total as u64,
            ElementType::Uint8,
        );
        let out_plan = ready(&rm, &Target::layout(exotic.clone()));
        let stored = convert_with_fill(&out_plan, &logical, 0);

        let back = descriptor(
            &dims,
            exotic.clone(),
            stored.len() as u64,
            ElementType::Uint8,
        );
        let back_plan = ready(&back, &Target::layout(LayoutDescriptor::RowMajor));
        let restored = convert_with_fill(&back_plan, &stored, 0);
        assert_eq!(
            restored,
            logical,
            "round trip through layout 0x{:02X} over {dims:?}",
            exotic.tag()
        );
    }
}

/// The same round trip between two exotic layouts, with no affine layout in between: a
/// tiled tensor to Morton and back.
#[test]
fn a_round_trip_between_two_non_affine_layouts_restores_the_source() {
    let dims = [4u64, 4];
    let from = tiled(vec![2, 2], 0x01, 0x01);
    let to = morton(vec![2, 2]);
    let logical: Vec<u8> = (0..16).collect();
    let stored = oracle(
        &logical,
        &dims,
        &LayoutDescriptor::RowMajor,
        &from,
        1,
        0,
        16,
    );

    let tiled_source = descriptor(&dims, from.clone(), 16, ElementType::Uint8);
    let to_morton = ready(&tiled_source, &Target::layout(to.clone()));
    let in_morton = convert_with_fill(&to_morton, &stored, 0);

    let morton_source = descriptor(&dims, to, 16, ElementType::Uint8);
    let back = ready(&morton_source, &Target::layout(from));
    let restored = convert_with_fill(&back, &in_morton, 0);
    assert_eq!(restored, stored);
}

// ── 7. The strided family still reaches these layouts ────────────────────────

/// A strided source — a reversed axis — into a tiled destination. The two sides use
/// different addressing forms, which is the pair the engine's loop exists to handle.
#[test]
fn a_reversed_source_converts_into_a_tiled_destination() {
    let dims = [4u64, 4];
    let reversed = LayoutDescriptor::Strided(StridedLayout::new(vec![-4, 1]));
    let target = tiled(vec![2, 2], 0x01, 0x01);
    // byte_offset 12 puts element [0, 0] at the end of the buffer, since axis 0 reverses.
    let handle = BufferHandle::new(
        16,
        MIN_BUFFER_ALIGNMENT,
        DeviceTag::Cpu,
        SyncMode::ProducerSynced,
    )
    .unwrap();
    let source = TensorDescriptor::new(
        1,
        0,
        ElementType::Uint8,
        Shape::new(dims.to_vec()).unwrap(),
        12,
        reversed,
        vec![handle],
        None,
        None,
        None,
        None,
    )
    .unwrap();
    let bytes: Vec<u8> = (0u8..16).collect();
    let plan = ready(&source, &Target::layout(target));
    let out = convert_with_fill(&plan, &bytes, 0);
    // Element [0, 0] is byte 12; the first 2×2 tile holds [0,0], [0,1], [1,0], [1,1] =
    // bytes 12, 13, 8, 9.
    assert_eq!(&out[..4], &[12, 13, 8, 9]);
}

// ── 7b. A long last axis between two tiled layouts ──────────────────────────

/// Two tiled layouts whose last-axis runs disagree — pairs against a whole row — over an
/// axis long enough for the cost to matter.
///
/// This is the pair that reaches the joint table walk in `run_len`: both sides are
/// separable and both can batch, so neither is settled in constant time. It is also a
/// **canary**. Asking the sides in turn makes the destination scan all 4096 of its
/// contiguous offsets before the source caps each copy at two elements, which is quadratic
/// in the row — about 67 million table reads here against 32 thousand. Measured at **0.47 s
/// against 0.07 s** in a debug build, and the gap widens with the axis. Nothing asserts a
/// duration, because a timing assertion in CI is a coin flip; a regression shows up as this
/// test's own runtime.
#[test]
fn a_long_last_axis_between_two_tiled_layouts_stays_linear() {
    // Miri interprets every table read, so it gets an axis long enough to exercise the
    // walk and short enough to finish; the cost property is a native-run concern.
    let width: u64 = if cfg!(miri) { 64 } else { 4096 };
    let dims = [8u64, width];
    let total = (dims[0] * dims[1]) as usize;
    let source_layout = tiled(vec![2, 2], 0x01, 0x01); // runs of two
    let target_layout = tiled(vec![1, width], 0x01, 0x01); // one tile per row
    let logical: Vec<u8> = (0..total).map(|i| (i % 251) as u8).collect();
    let stored = oracle(
        &logical,
        &dims,
        &LayoutDescriptor::RowMajor,
        &source_layout,
        1,
        0,
        buffer_bytes(&source_layout, &dims, 1) as usize,
    );
    let source = descriptor(
        &dims,
        source_layout,
        stored.len() as u64,
        ElementType::Uint8,
    );
    let plan = ready(&source, &Target::layout(target_layout.clone()));
    let out = convert_with_fill(&plan, &stored, 0);
    let expected = oracle(
        &logical,
        &dims,
        &LayoutDescriptor::RowMajor,
        &target_layout,
        1,
        0,
        out.len(),
    );
    assert_eq!(out, expected);
}

// ── 8. Parallel agreement ─────────────────────────────────────────────────────

/// The acceptance test ADR-044 § 6 names, for the padded destinations: the thread pool's
/// output is byte-identical to the serial run's, padding included — so a work item cannot
/// write a byte another item owns, and no item writes padding.
///
/// Miri interprets every element copy, so it gets a tensor sized to audit the raw-pointer
/// write path with these addressing forms rather than to span work items; the multi-item
/// case runs natively, where the assertion below holds.
#[cfg(feature = "rayon")]
const ROWS: u64 = if cfg!(miri) { 8 } else { 512 };
#[cfg(feature = "rayon")]
const COLS: u64 = if cfg!(miri) { 16 } else { 1024 };
/// Equal bit counts covering `COLS`, which is the larger axis.
#[cfg(feature = "rayon")]
const MORTON_BITS: u32 = if cfg!(miri) { 4 } else { 10 };

#[cfg(feature = "rayon")]
#[test]
fn serial_and_parallel_agree_on_a_padded_destination() {
    const FILL: u8 = 0x33;
    // Hilbert needs a cube of a power of two, so it gets its own shape; the other two take
    // the rectangle, which is what spans work items natively.
    let side = 1u64 << MORTON_BITS;
    let cases: &[(Vec<u64>, LayoutDescriptor)] = &[
        (vec![ROWS, COLS], tiled(vec![16, 16], 0x01, 0x01)),
        (vec![ROWS, COLS], morton(vec![MORTON_BITS, MORTON_BITS])),
        (vec![side, side], hilbert(MORTON_BITS, 2)),
    ];
    for (dims, target) in cases {
        let total = dims.iter().product::<u64>() as usize;
        let source: Vec<u8> = (0..total).map(|i| (i % 251) as u8).collect();
        let descriptor = descriptor(
            dims,
            LayoutDescriptor::RowMajor,
            total as u64,
            ElementType::Uint8,
        );
        let plan = ready(&descriptor, &Target::layout(target.clone()));
        if !cfg!(miri) {
            assert!(
                plan.work_item_count() > 1,
                "layout 0x{:02X} over {dims:?} should span work items natively",
                target.tag()
            );
        }

        let serial = convert_with_fill(&plan, &source, FILL);
        let mut parallel = AlignedDestination::for_destination(plan.destinations(0)[0]).unwrap();
        parallel.as_mut_slice().fill(FILL);
        plan.run_parallel(&[&[&source]], &mut [&mut [parallel.as_mut_slice()]])
            .unwrap();
        assert_eq!(
            serial,
            parallel.as_slice(),
            "layout 0x{:02X} over {dims:?}: serial and parallel disagree",
            target.tag()
        );
    }
}
