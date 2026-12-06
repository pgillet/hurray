//! Buffer placement: a target's `alignment` and `byte_offset`, end to end.
//!
//! Re-placement is the conversion that changes where the bytes live and not what they
//! are, so the properties under test are about addresses rather than values: a request the
//! source already meets is answered by aliasing its buffer (ADR-044 § 5), anything else
//! copies into a destination the caller allocates, the bytes below the tensor belong to no
//! element and are left alone, and a placement the layout cannot sit at is refused by name
//! (ADR-044 § 14e, `metadata.md § byte_offset`,
//! `buffer-protocol.md § Minimum Alignment`).

use hurray_core::descriptor::TensorDescriptor;
use hurray_core::layout::StridedLayout;
use hurray_core::{
    BufferHandle, DeviceTag, ElementType, Error as CoreError, LayoutDescriptor, Shape, SyncMode,
    MIN_BUFFER_ALIGNMENT, PAGE_ALIGNMENT,
};
use hurray_transcode::{
    plan, AlignedDestination, BufferPlan, Error, Planned, ReadyPlan, RunReport, Target,
};

// ── Fixtures ──────────────────────────────────────────────────────────────────

fn descriptor(
    ty: ElementType,
    dims: Vec<u64>,
    layout: LayoutDescriptor,
    byte_size: u64,
    byte_offset: u64,
    alignment: u32,
) -> TensorDescriptor {
    let handle = BufferHandle::new(
        byte_size,
        alignment,
        DeviceTag::Cpu,
        SyncMode::ProducerSynced,
    )
    .unwrap();
    TensorDescriptor::new(
        1,
        0,
        ty,
        Shape::new(dims).unwrap(),
        byte_offset,
        layout,
        vec![handle],
        None,
        None,
        None,
        None,
    )
    .unwrap()
}

/// A 3×4 uint8 row-major tensor at `byte_offset`, in a buffer declaring `alignment`.
fn rm_3x4(byte_offset: u64, alignment: u32) -> (TensorDescriptor, Vec<u8>) {
    let mut data = vec![0xAA; byte_offset as usize];
    data.extend(0u8..12);
    (
        descriptor(
            ElementType::Uint8,
            vec![3, 4],
            LayoutDescriptor::RowMajor,
            byte_offset + 12,
            byte_offset,
            alignment,
        ),
        data,
    )
}

fn ready(source: &TensorDescriptor, target: &Target) -> ReadyPlan {
    match plan(source, target).expect("planning succeeds") {
        Planned::Ready(r) => r,
        Planned::NeedsSurvey(_) => panic!("a re-placement needs no survey"),
    }
}

/// Runs a plan into a destination pre-filled with `0xEE`, so a byte the run did not write
/// is distinguishable from one it wrote as zero. Returns the whole destination.
fn convert_into_dirty(ready: &ReadyPlan, source: &[u8]) -> (Vec<u8>, RunReport) {
    let destination = ready.destinations(0)[0];
    let mut out = AlignedDestination::for_destination(destination).unwrap();
    out.as_mut_slice().fill(0xEE);
    let report = ready
        .run(&[&[source]], &mut [&mut [out.as_mut_slice()]])
        .expect("the run succeeds");
    (out.as_slice().to_vec(), report)
}

// ── A request the source already meets is an alias ────────────────────────────

#[test]
fn an_alignment_the_buffer_already_declares_is_an_alias() {
    let (source, _) = rm_3x4(0, PAGE_ALIGNMENT);
    let r = ready(&source, &Target::alignment(MIN_BUFFER_ALIGNMENT));

    assert_eq!(
        r.buffer_plans(0),
        &[BufferPlan::Alias {
            input: 0,
            buffer: 0
        }]
    );
    assert!(r.destinations(0).is_empty());
    assert_eq!(r.work_item_count(), 0);
    // The output declares what the buffer has, not what was asked for: an alias *is* that
    // buffer, and 4096 satisfies a request for 64.
    assert_eq!(r.outputs()[0].buffers[0].alignment(), PAGE_ALIGNMENT);
}

#[test]
fn the_offset_the_tensor_already_sits_at_is_an_alias() {
    let (source, _) = rm_3x4(128, MIN_BUFFER_ALIGNMENT);
    let r = ready(&source, &Target::byte_offset(128));

    assert_eq!(
        r.buffer_plans(0),
        &[BufferPlan::Alias {
            input: 0,
            buffer: 0
        }]
    );
    assert_eq!(r.outputs()[0].byte_offset, 128);
}

#[test]
fn an_alias_writes_nothing_and_reports_nothing() {
    let (source, data) = rm_3x4(0, PAGE_ALIGNMENT);
    let r = ready(&source, &Target::alignment(PAGE_ALIGNMENT));
    // One output tensor with no buffer to produce, which is what an alias publishes.
    let mut no_buffers: [&mut [u8]; 0] = [];
    let report = r
        .run(&[&[&data]], &mut [&mut no_buffers[..]])
        .expect("the run succeeds");

    assert_eq!(report.elements_written(), 0);
    assert_eq!(report.bytes_written(), 0);
}

// ── Anything else is a copy the caller allocates ──────────────────────────────

#[test]
fn a_stronger_alignment_than_the_buffer_declares_is_a_copy() {
    let (source, data) = rm_3x4(0, MIN_BUFFER_ALIGNMENT);
    let r = ready(&source, &Target::alignment(PAGE_ALIGNMENT));

    assert_eq!(
        r.buffer_plans(0),
        &[BufferPlan::Produce {
            byte_size: 12,
            alignment: PAGE_ALIGNMENT
        }],
        "a declaration of 64 does not satisfy a request for 4096, whatever the address \
         the memory happens to have"
    );
    assert_eq!(r.outputs()[0].buffers[0].alignment(), PAGE_ALIGNMENT);

    let (out, report) = convert_into_dirty(&r, &data);
    assert_eq!(
        out, data,
        "re-placement moves bytes, it does not change them"
    );
    assert_eq!(report.elements_written(), 12);
}

#[test]
fn a_weaker_alignment_than_the_source_declares_is_published_as_asked() {
    // The source is page-aligned but the conversion copies anyway, because the layout
    // changes; the output then declares exactly the alignment asked for. Publishing the
    // stronger of the two would make a conforming allocation insufficient.
    let (source, data) = rm_3x4(0, PAGE_ALIGNMENT);
    let r = ready(
        &source,
        &Target::layout(LayoutDescriptor::ColMajor).with_alignment(MIN_BUFFER_ALIGNMENT),
    );

    assert_eq!(
        r.destinations(0)[0].alignment,
        MIN_BUFFER_ALIGNMENT,
        "the plan publishes the request, not the source's stronger declaration"
    );
    let (out, _) = convert_into_dirty(&r, &data);
    assert_eq!(out, vec![0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]);
}

#[test]
fn a_tensor_is_rebased_to_the_start_of_its_buffer() {
    let (source, data) = rm_3x4(128, MIN_BUFFER_ALIGNMENT);
    let r = ready(&source, &Target::byte_offset(0));

    assert_eq!(r.destinations(0)[0].byte_size, 12);
    assert_eq!(r.outputs()[0].byte_offset, 0);
    let (out, _) = convert_into_dirty(&r, &data);
    assert_eq!(out, (0u8..12).collect::<Vec<_>>());
}

#[test]
fn a_tensor_is_placed_at_a_chosen_offset_and_the_slack_is_left_alone() {
    let (source, data) = rm_3x4(0, MIN_BUFFER_ALIGNMENT);
    let r = ready(&source, &Target::byte_offset(192));

    assert_eq!(
        r.destinations(0)[0].byte_size,
        192 + 12,
        "the buffer holds the slack below the tensor as well as the tensor"
    );
    assert_eq!(r.outputs()[0].byte_offset, 192);

    let (out, report) = convert_into_dirty(&r, &data);
    assert_eq!(
        &out[..192],
        &[0xEE; 192],
        "the bytes below the tensor belong to no element and are left as allocated"
    );
    assert_eq!(&out[192..], &(0u8..12).collect::<Vec<_>>()[..]);
    assert_eq!(report.bytes_written(), 12);
}

#[test]
fn a_copy_that_was_not_asked_to_keep_the_offset_rebases_to_the_lowest_one() {
    // The request is about alignment alone, and a fresh buffer has no reason to carry the
    // source's slack: the plan places the tensor at the lowest offset the layout permits.
    // A caller that wants the offset preserved asks for it.
    let (source, _) = rm_3x4(128, MIN_BUFFER_ALIGNMENT);
    let rebased = ready(&source, &Target::alignment(PAGE_ALIGNMENT));
    assert_eq!(rebased.outputs()[0].byte_offset, 0);
    assert_eq!(rebased.destinations(0)[0].byte_size, 12);

    let kept = ready(
        &source,
        &Target::alignment(PAGE_ALIGNMENT).with_byte_offset(128),
    );
    assert_eq!(kept.outputs()[0].byte_offset, 128);
    assert_eq!(kept.destinations(0)[0].byte_size, 140);
}

#[test]
fn placement_and_layout_are_requested_together() {
    let (source, data) = rm_3x4(0, MIN_BUFFER_ALIGNMENT);
    let target = Target::alignment(PAGE_ALIGNMENT)
        .with_layout(LayoutDescriptor::ColMajor)
        .with_byte_offset(64);
    let r = ready(&source, &target);

    assert_eq!(
        r.destinations(0)[0].byte_size,
        64 + 12,
        "size counts the requested offset"
    );
    assert_eq!(r.destinations(0)[0].alignment, PAGE_ALIGNMENT);
    assert_eq!(r.outputs()[0].layout, LayoutDescriptor::ColMajor);
    assert_eq!(r.outputs()[0].byte_offset, 64);

    let (out, _) = convert_into_dirty(&r, &data);
    assert_eq!(&out[..64], &[0xEE; 64]);
    assert_eq!(&out[64..], &[0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]);
}

#[test]
fn a_run_refuses_a_destination_that_does_not_meet_the_published_alignment() {
    let (source, data) = rm_3x4(0, MIN_BUFFER_ALIGNMENT);
    let r = ready(&source, &Target::alignment(PAGE_ALIGNMENT));

    // A page-aligned allocation, deliberately entered 64 bytes in.
    let mut backing = AlignedDestination::zeroed(PAGE_ALIGNMENT as u64 + 12, PAGE_ALIGNMENT)
        .expect("the allocation succeeds");
    let misaligned = &mut backing.as_mut_slice()[64..];
    let err = r
        .run(&[&[&data]], &mut [&mut [misaligned]])
        .expect_err("a misaligned destination is refused");

    assert!(
        matches!(
            err,
            Error::DestinationMisaligned {
                expected: PAGE_ALIGNMENT,
                actual: 64,
                ..
            }
        ),
        "unexpected error: {err}"
    );
}

// ── Refusals ──────────────────────────────────────────────────────────────────

#[test]
fn an_offset_too_low_for_the_layout_is_refused() {
    // Strides [-4, 1] reverse the rows, so element [0, 0] sits 8 elements above the
    // tensor's lowest address and the base cannot be 0.
    let layout = LayoutDescriptor::Strided(StridedLayout::new(vec![-4, 1]));
    let source = descriptor(
        ElementType::Uint8,
        vec![3, 4],
        layout,
        20,
        8,
        MIN_BUFFER_ALIGNMENT,
    );

    let err = plan(&source, &Target::byte_offset(0)).expect_err("the placement is refused");
    assert!(
        matches!(
            err,
            Error::LayoutReachesBelowBuffer {
                byte_offset: 0,
                below: -8
            }
        ),
        "unexpected error: {err}"
    );

    // One byte above the reach is enough, and the tensor's own offset moves with it.
    let ok = ready(&source, &Target::byte_offset(8));
    assert_eq!(ok.outputs()[0].byte_offset, 8);
}

#[test]
fn a_refused_placement_reports_bytes_for_a_packed_tensor_too() {
    // The plan addresses a packed tensor in bits, and `int4` strides of [-4, 1] reach 32
    // bits below element [0, 0]. Reporting 32 where a `byte_offset` is expected would name
    // a placement four times further down than the one that is wrong.
    let layout = LayoutDescriptor::Strided(StridedLayout::new(vec![-4, 1]));
    let source = descriptor(
        ElementType::Int4,
        vec![3, 4],
        layout,
        16,
        4,
        MIN_BUFFER_ALIGNMENT,
    );

    let err = plan(&source, &Target::byte_offset(1)).expect_err("the placement is refused");
    assert!(
        matches!(
            err,
            Error::LayoutReachesBelowBuffer {
                byte_offset: 1,
                below: -3
            }
        ),
        "unexpected error: {err}"
    );
}

#[test]
fn an_alignment_no_buffer_could_declare_is_refused() {
    let (source, _) = rm_3x4(0, MIN_BUFFER_ALIGNMENT);

    assert!(matches!(
        plan(&source, &Target::alignment(96)),
        Err(Error::Core(CoreError::AlignmentNotPowerOfTwo {
            alignment: 96
        }))
    ));
    assert!(matches!(
        plan(&source, &Target::alignment(32)),
        Err(Error::Core(CoreError::AlignmentBelowMinimum {
            alignment: 32,
            minimum: 64
        }))
    ));
}

#[test]
fn a_nonsense_alignment_is_refused_even_where_the_source_would_satisfy_it() {
    // The source's 4096-byte declaration meets any weaker requirement, so a comparison
    // alone would let this through and answer it by aliasing. A request becomes the
    // output's declaration, so it is checked as one.
    let (source, _) = rm_3x4(0, PAGE_ALIGNMENT);
    assert!(matches!(
        plan(&source, &Target::alignment(3)),
        Err(Error::Core(CoreError::AlignmentNotPowerOfTwo {
            alignment: 3
        }))
    ));
}

// ── Packed elements ───────────────────────────────────────────────────────────

/// `metadata.md § byte_offset` puts element `[0, …, 0]` at bit 0 of the byte the offset
/// names, so a whole-byte move leaves every element at the same bit within its byte: the
/// packed bytes are carried across unchanged, and the elements come home.
///
/// Every fixture here fills **whole packing groups**, which is what makes "the bytes are
/// carried" the exact claim: a partial group's tail bits hold no element, and the
/// conversion clears them rather than copying whatever the source left there
/// (`element-types.md § 6-bit packing`; the tail itself is covered in
/// `packed_elements.rs`).
#[test]
fn a_packed_tensor_moves_to_another_byte_offset_unchanged() {
    for (ty, dims, bytes) in [
        (ElementType::Int4, vec![3u64, 4], 6u64),
        (ElementType::Float6E3M2, vec![1, 4], 3),
        (ElementType::Float6E3M2, vec![2, 4], 6),
        (ElementType::Bool, vec![2, 4], 1),
    ] {
        let data: Vec<u8> = (0..bytes as u8).map(|b| b.wrapping_mul(37) | 1).collect();
        let source = descriptor(
            ty,
            dims.clone(),
            LayoutDescriptor::RowMajor,
            bytes,
            0,
            MIN_BUFFER_ALIGNMENT,
        );

        let r = ready(&source, &Target::byte_offset(3));
        assert_eq!(r.destinations(0)[0].byte_size, 3 + bytes);
        let (out, _) = convert_into_dirty(&r, &data);
        assert_eq!(&out[..3], &[0xEE; 3], "the slack below the tensor is slack");
        assert_eq!(&out[3..], &data[..], "{ty:?}: the packed bytes are carried");

        // And back, through the plan's own published descriptor.
        let back = ready(&r.outputs()[0].clone(), &Target::byte_offset(0));
        let (home, _) = convert_into_dirty(&back, &out);
        assert_eq!(home, data, "{ty:?}: every element comes home");
    }
}

// ── Partitioning ──────────────────────────────────────────────────────────────

/// A destination at a non-zero offset shifts every address a work item computes, so the
/// partition is exercised with the base in place: all items together must produce what one
/// serial run produces.
#[test]
fn items_in_any_order_match_the_serial_run_at_an_offset() {
    // A work item is ~256 KiB of output, so several items need a megabyte; Miri runs the
    // same test at a size it can finish.
    const ROWS: u64 = if cfg!(miri) { 4 } else { 512 };
    const COLS: u64 = if cfg!(miri) { 8 } else { 4096 };
    let bytes = ROWS * COLS;
    let data: Vec<u8> = (0..bytes).map(|i| (i % 251) as u8).collect();
    let source = descriptor(
        ElementType::Uint8,
        vec![ROWS, COLS],
        LayoutDescriptor::RowMajor,
        bytes,
        0,
        MIN_BUFFER_ALIGNMENT,
    );

    let r = ready(
        &source,
        &Target::layout(LayoutDescriptor::ColMajor).with_byte_offset(64),
    );
    if !cfg!(miri) {
        assert!(
            r.work_item_count() > 1,
            "a megabyte of output is more than one work item"
        );
    }

    let (serial, serial_report) = convert_into_dirty(&r, &data);

    let mut piecewise = AlignedDestination::for_destination(r.destinations(0)[0]).unwrap();
    piecewise.as_mut_slice().fill(0xEE);
    let mut report = RunReport::default();
    for item in (0..r.work_item_count()).rev() {
        report = report.combine(
            r.run_range(
                &[&[&data]],
                &mut [&mut [piecewise.as_mut_slice()]],
                item..item + 1,
            )
            .expect("the run succeeds"),
        );
    }

    assert_eq!(piecewise.as_slice(), &serial[..]);
    assert_eq!(report, serial_report);
    assert_eq!(&serial[..64], &[0xEE; 64], "the slack is still slack");
}

// ── The empty tensor ──────────────────────────────────────────────────────────

/// An empty tensor addresses nothing, so its placement is the only thing its geometry
/// has: the destination is the slack below a tensor with no elements, and nothing is
/// written into it.
#[test]
fn an_empty_tensor_is_placed_at_a_non_zero_offset() {
    let source = descriptor(
        ElementType::Uint8,
        vec![0, 4],
        LayoutDescriptor::RowMajor,
        0,
        0,
        MIN_BUFFER_ALIGNMENT,
    );

    let r = ready(
        &source,
        &Target::byte_offset(128).with_alignment(PAGE_ALIGNMENT),
    );
    assert_eq!(r.destinations(0)[0].byte_size, 128);
    assert_eq!(r.destinations(0)[0].alignment, PAGE_ALIGNMENT);
    assert_eq!(r.outputs()[0].byte_offset, 128);

    let (out, report) = convert_into_dirty(&r, &[]);
    assert_eq!(out, vec![0xEE; 128], "an empty tensor writes no byte");
    assert_eq!(report, RunReport::default());
}

// ── The target itself ─────────────────────────────────────────────────────────

#[test]
fn an_absent_field_means_the_sources() {
    let target = Target::byte_offset(0);
    assert_eq!(target.requested_layout(), None);
    assert_eq!(target.requested_alignment(), None);
    assert_eq!(target.requested_byte_offset(), Some(0));

    // The layout a plan uses for an absent one is the source's, so the output keeps it.
    let (source, _) = rm_3x4(128, MIN_BUFFER_ALIGNMENT);
    let r = ready(&source, &target);
    assert_eq!(r.outputs()[0].layout, LayoutDescriptor::RowMajor);

    let full = target
        .clone()
        .with_layout(LayoutDescriptor::ColMajor)
        .with_alignment(PAGE_ALIGNMENT);
    assert_eq!(full.requested_layout(), Some(&LayoutDescriptor::ColMajor));
    assert_eq!(full.requested_alignment(), Some(PAGE_ALIGNMENT));
    assert_eq!(full.requested_byte_offset(), Some(0));
}

#[cfg(feature = "rayon")]
#[test]
fn the_parallel_run_matches_the_serial_one_at_an_offset() {
    const ROWS: u64 = if cfg!(miri) { 4 } else { 256 };
    const COLS: u64 = if cfg!(miri) { 8 } else { 2048 };
    let bytes = ROWS * COLS;
    let data: Vec<u8> = (0..bytes).map(|i| (i % 253) as u8).collect();
    let source = descriptor(
        ElementType::Uint8,
        vec![ROWS, COLS],
        LayoutDescriptor::RowMajor,
        bytes,
        0,
        MIN_BUFFER_ALIGNMENT,
    );
    let r = ready(
        &source,
        &Target::layout(LayoutDescriptor::ColMajor).with_byte_offset(128),
    );

    let (serial, serial_report) = convert_into_dirty(&r, &data);
    let mut parallel = AlignedDestination::for_destination(r.destinations(0)[0]).unwrap();
    parallel.as_mut_slice().fill(0xEE);
    let report = r
        .run_parallel(&[&[&data]], &mut [&mut [parallel.as_mut_slice()]])
        .expect("the parallel run succeeds");

    assert_eq!(parallel.as_slice(), &serial[..]);
    assert_eq!(report, serial_report);
}
