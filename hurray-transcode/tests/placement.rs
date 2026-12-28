//! Buffer placement: a target's `alignment` and `byte_offset`, end to end.
//!
//! Re-placement changes where a tensor's elements live and not what they are, so most of
//! what is under test is about addresses: a request the source already meets is answered by
//! aliasing its buffer (ADR-044 § 5), anything else copies into a destination the caller
//! allocates, the bytes that belong to no element — the slack below the tensor, a padded
//! layout's padding, a packed group's tail — are left alone or cleared rather than carried,
//! and a placement the layout cannot sit at is refused by name (ADR-044 § 14e,
//! `metadata.md § byte_offset`, `buffer-protocol.md § Minimum Alignment`).
//!
//! The values are under test too, in the two places where a base that is not the lowest
//! address could silently reorder them: a reversed tensor, and a reversed packed one.

use hurray_core::descriptor::TensorDescriptor;
use hurray_core::layout::{HilbertLayout, MortonLayout, StridedLayout, TiledLayout};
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

/// Reads a `bits`-wide field at absolute bit position `bit` of an LSB-first bit stream,
/// which is what `memory-layout.md § Sub-Byte Types` makes a packed buffer. Bit by bit, so
/// it shares no arithmetic with the implementation under test.
fn get_bits(buffer: &[u8], bit: u64, bits: u32) -> u8 {
    let mut value = 0u8;
    for k in 0..u64::from(bits) {
        let at = bit + k;
        let on = (buffer[(at / 8) as usize] >> (at % 8)) & 1;
        value |= on << k;
    }
    value
}

/// Writes one, by the same rule.
fn put_bits(buffer: &mut [u8], bit: u64, bits: u32, value: u8) {
    for k in 0..u64::from(bits) {
        let at = bit + k;
        let byte = (at / 8) as usize;
        let mask = 1u8 << (at % 8);
        if (value >> k) & 1 == 1 {
            buffer[byte] |= mask;
        } else {
            buffer[byte] &= !mask;
        }
    }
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

// ── Relocating a layout whose base is not its lowest address ──────────────────

/// A negative stride reverses an axis, so element `[0, …, 0]` is *above* the tensor's
/// lowest address and the base is not the bottom of the buffer. Refusing an offset the
/// layout cannot sit at is covered above; this is the conversion that succeeds, with the
/// values checked rather than just the sizes.
#[test]
fn a_reversed_tensor_is_relocated_and_its_values_survive() {
    // Strides [-4, 1]: element [i, j] sits at byte 8 - 4i + j, so the buffer holds the
    // rows bottom-up and element [0, 0] is at byte 8.
    let layout = LayoutDescriptor::Strided(StridedLayout::new(vec![-4, 1]));
    let mut data = vec![0u8; 12];
    for i in 0..3u64 {
        for j in 0..4u64 {
            data[(8 - 4 * i + j) as usize] = (4 * i + j) as u8;
        }
    }
    assert_eq!(data, vec![8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3]);
    let source = descriptor(
        ElementType::Uint8,
        vec![3, 4],
        layout.clone(),
        12,
        8,
        MIN_BUFFER_ALIGNMENT,
    );

    // Moved up by eight bytes: the base follows, and so does the reach below it.
    let moved = ready(&source, &Target::byte_offset(16));
    assert_eq!(moved.destinations(0)[0].byte_size, 20);
    assert_eq!(moved.outputs()[0].byte_offset, 16);
    let (out, report) = convert_into_dirty(&moved, &data);
    assert_eq!(&out[8..20], &data[..], "the arrangement moves intact");
    assert_eq!(&out[..8], &[0xEE; 8], "nothing below the lowest address");
    assert_eq!(report.elements_written(), 12);

    // And the values are what they were, which only a normalisation shows: converting the
    // relocated tensor to row-major at offset 0 must give 0..12 in order.
    let normalised = ready(
        &moved.outputs()[0].clone(),
        &Target::layout(LayoutDescriptor::RowMajor).with_byte_offset(0),
    );
    let (home, _) = convert_into_dirty(&normalised, &out);
    assert_eq!(home, (0u8..12).collect::<Vec<_>>());
}

/// The same for a packed tensor, where the reach below the base is counted in **bits** and
/// the destination's own base is a byte boundary the elements run down from.
#[test]
fn a_reversed_packed_tensor_is_relocated_and_its_values_survive() {
    let layout = LayoutDescriptor::Strided(StridedLayout::new(vec![-4, 1]));
    let bits = 4; // int4
    let value = |i: u64, j: u64| ((4 * i + j + 1) & 0xF) as u8;
    // Element [i, j] is at element offset -4i + j from the base, which is bit 32.
    let mut data = vec![0u8; 6];
    for i in 0..3u64 {
        for j in 0..4u64 {
            let at = (32i64 + (-4 * i as i64 + j as i64) * i64::from(bits)) as u64;
            put_bits(&mut data, at, bits, value(i, j));
        }
    }
    let source = descriptor(
        ElementType::Int4,
        vec![3, 4],
        layout,
        6,
        4,
        MIN_BUFFER_ALIGNMENT,
    );

    let moved = ready(&source, &Target::byte_offset(8));
    assert_eq!(moved.destinations(0)[0].byte_size, 10);
    assert_eq!(moved.outputs()[0].byte_offset, 8);
    let (out, _) = convert_into_dirty(&moved, &data);

    for i in 0..3u64 {
        for j in 0..4u64 {
            let at = (64i64 + (-4 * i as i64 + j as i64) * i64::from(bits)) as u64;
            assert_eq!(
                get_bits(&out, at, bits),
                value(i, j),
                "element [{i}, {j}] after a packed relocation"
            );
        }
    }
    assert_eq!(
        &out[..4],
        &[0xEE; 4],
        "the bytes below the tensor's lowest address are not its own"
    );
}

/// A partial packing group placed at every byte offset its phase can take relative to the
/// **group grid**. A 6-bit group is three bytes, so an offset that is a multiple of three
/// leaves the grid where the buffer would have put it anyway and proves nothing: the
/// interesting offsets are the ones that do not divide, and the rule under test is that the
/// grid is anchored at the tensor's `byte_offset` rather than at the buffer's origin
/// (`element-types.md § 6-bit packing`, `metadata.md § byte_offset`).
#[test]
fn a_partial_packing_group_is_placed_at_every_offset_phase() {
    let bits = 6; // float6: four elements per three bytes
    let value = |e: u64| ((e * 7 + 1) & 0x3F) as u8;
    let mut data = vec![0xFFu8; 6]; // the tail starts out set, so a copy would show
    for e in 0..5u64 {
        put_bits(&mut data, e * u64::from(bits), bits, value(e));
    }
    let source = descriptor(
        ElementType::Float6E2M3,
        vec![5],
        LayoutDescriptor::RowMajor,
        6,
        0,
        MIN_BUFFER_ALIGNMENT,
    );

    for offset in 1..=5u64 {
        let r = ready(&source, &Target::byte_offset(offset));
        assert_eq!(
            r.destinations(0)[0].byte_size,
            offset + 6,
            "offset {offset}: the slack below two three-byte groups"
        );
        let (out, _) = convert_into_dirty(&r, &data);

        let base = offset * 8;
        for e in 0..5u64 {
            assert_eq!(
                get_bits(&out, base + e * u64::from(bits), bits),
                value(e),
                "element {e} at offset {offset}"
            );
        }
        assert_eq!(
            &out[..offset as usize],
            &vec![0xEE; offset as usize][..],
            "offset {offset}: the slack below the tensor"
        );
        // Five elements end 30 bits above the base; the rest of the second group belongs to
        // no element, and `element-types.md` requires it zeroed — up to 18 bits, crossing
        // bytes, so this is also where a tail write that stopped at a byte would show.
        for at in base + 30..base + 48 {
            assert_eq!(
                get_bits(&out, at, 1),
                0,
                "offset {offset}: bit {at} is tail, and the source had it set"
            );
        }
    }
}

// ── Offsets at the edge of what a host can address ────────────────────────────

/// A placement is a number from a descriptor or a caller, so it reaches the limits of host
/// addressing before it reaches anything absurd. The refusal names the quantity rather
/// than narrowing it.
#[test]
fn an_offset_beyond_what_this_host_can_address_is_refused() {
    for ty in [ElementType::Uint8, ElementType::Int4] {
        let source = descriptor(
            ty,
            vec![3, 4],
            LayoutDescriptor::RowMajor,
            16,
            0,
            MIN_BUFFER_ALIGNMENT,
        );
        for offset in [u64::MAX, isize::MAX as u64, isize::MAX as u64 - 4] {
            let err = plan(&source, &Target::byte_offset(offset))
                .expect_err("an offset this large cannot be addressed");
            assert!(
                matches!(err, Error::BeyondHostLimit { .. }),
                "{ty:?} at offset {offset}: unexpected error: {err}"
            );
        }
    }

    // The boundary itself is representable and plans fine — the refusal is about what the
    // host can address, not about what looks sensible. Nothing can allocate it.
    let source = descriptor(
        ElementType::Uint8,
        vec![3, 4],
        LayoutDescriptor::RowMajor,
        16,
        0,
        MIN_BUFFER_ALIGNMENT,
    );
    let at_the_edge = isize::MAX as u64 - 12;
    let r = ready(&source, &Target::byte_offset(at_the_edge));
    assert_eq!(r.destinations(0)[0].byte_size, isize::MAX as u64);
}

// ── Several tensors in one allocation ─────────────────────────────────────────

/// Two independently planned tensors, filled into one buffer. What the plans publish is
/// each tensor's extent *from the start of the buffer*, so the caller's arithmetic is what
/// keeps the regions apart — and the handles differ, neither describing the whole.
#[test]
fn two_tensors_are_packed_into_one_allocation() {
    let first_data: Vec<u8> = (0u8..12).collect();
    let first_source = descriptor(
        ElementType::Uint8,
        vec![3, 4],
        LayoutDescriptor::RowMajor,
        12,
        0,
        MIN_BUFFER_ALIGNMENT,
    );
    let second_data: Vec<u8> = (100u8..106).collect();
    let second_source = descriptor(
        ElementType::Uint8,
        vec![2, 3],
        LayoutDescriptor::RowMajor,
        6,
        0,
        MIN_BUFFER_ALIGNMENT,
    );

    let first = ready(
        &first_source,
        &Target::layout(LayoutDescriptor::ColMajor).with_byte_offset(0),
    );
    let second = ready(
        &second_source,
        &Target::layout(LayoutDescriptor::ColMajor).with_byte_offset(64),
    );
    assert_eq!(first.destinations(0)[0].byte_size, 12);
    assert_eq!(second.destinations(0)[0].byte_size, 70);
    assert_eq!(
        first.outputs()[0].buffers[0].byte_size(),
        12,
        "each handle is sized for its own tensor's extent from the start of the buffer, \
         so the lower tensor's does not describe the allocation at all"
    );
    assert_eq!(
        second.outputs()[0].buffers[0].byte_size(),
        70,
        "only the topmost tensor's coincides with it, and only because the allocation is \
         exactly its extent"
    );

    let mut shared = AlignedDestination::zeroed(70, PAGE_ALIGNMENT).unwrap();
    shared.as_mut_slice().fill(0xEE);
    first
        .run(&[&[&first_data]], &mut [&mut [shared.as_mut_slice()]])
        .expect("the first run succeeds");
    second
        .run(&[&[&second_data]], &mut [&mut [shared.as_mut_slice()]])
        .expect("the second run succeeds");

    assert_eq!(
        &shared.as_slice()[..12],
        &[0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]
    );
    assert_eq!(&shared.as_slice()[64..70], &[100, 103, 101, 104, 102, 105]);
    assert!(shared.as_slice()[12..64].iter().all(|&b| b == 0xEE));
}

/// The trap in filling a shared allocation: a plan whose request the source already
/// satisfies **writes nothing**, so the tensor never arrives in the buffer. A caller has to
/// read `buffer_plans` rather than assume, and there is no way to demand the copy
/// ([#306](https://github.com/pgillet/hurray/issues/306)).
#[test]
fn a_plan_that_aliases_puts_nothing_in_a_shared_allocation() {
    let (source, data) = rm_3x4(0, MIN_BUFFER_ALIGNMENT);
    let r = ready(&source, &Target::byte_offset(0));

    assert!(
        matches!(r.buffer_plans(0)[0], BufferPlan::Alias { .. }),
        "the tensor is already at offset 0, so the request is already met"
    );
    assert!(r.destinations(0).is_empty());

    // Running it against the shared buffer is legal and leaves it as it was.
    let mut shared = AlignedDestination::zeroed(64, PAGE_ALIGNMENT).unwrap();
    shared.as_mut_slice().fill(0xEE);
    let mut no_buffers: [&mut [u8]; 0] = [];
    let report = r
        .run(&[&[&data]], &mut [&mut no_buffers[..]])
        .expect("an alias runs");
    assert_eq!(report, RunReport::default());
    assert!(
        shared.as_slice().iter().all(|&b| b == 0xEE),
        "the bytes the caller expected are not there"
    );
}

// ── Placement of the layouts with no stride vector ────────────────────────────

/// A padded layout's destination is larger than its tensor, and a requested offset adds to
/// that size rather than eating into the padding. The converted bytes are the ones the same
/// conversion produces at offset 0, moved — which also says that the padding is not shifted
/// into, since it stays exactly as the caller allocated it either way.
#[test]
fn a_padded_layout_is_placed_at_an_offset() {
    // 3×3 into 2×2 tiles or a 4×4 Morton cube pads; a Hilbert curve cannot, its extent
    // having to be a power of two on every axis — so it is here for its addressing, which
    // is neither affine nor separable, rather than for its padding.
    for (dims, target, padded) in [
        (
            vec![3u64, 3],
            LayoutDescriptor::Tiled(Box::new(
                TiledLayout::new(vec![2, 2], 0x01, 0x01, None, None, None).unwrap(),
            )),
            true,
        ),
        (
            vec![3, 3],
            LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2]).unwrap()),
            true,
        ),
        (
            vec![4, 4],
            LayoutDescriptor::Hilbert(HilbertLayout::new(2, 2).unwrap()),
            false,
        ),
    ] {
        let elements: u64 = dims.iter().product();
        let data: Vec<u8> = (0..elements as u8).collect();
        let source = descriptor(
            ElementType::Uint8,
            dims.clone(),
            LayoutDescriptor::RowMajor,
            elements,
            0,
            MIN_BUFFER_ALIGNMENT,
        );

        let at_zero = ready(&source, &Target::layout(target.clone()));
        let size = at_zero.destinations(0)[0].byte_size;
        assert_eq!(
            size > elements,
            padded,
            "{target:?}: this fixture is here for its padding"
        );
        let (base, _) = convert_into_dirty(&at_zero, &data);

        let at_offset = ready(
            &source,
            &Target::layout(target.clone()).with_byte_offset(64),
        );
        assert_eq!(
            at_offset.destinations(0)[0].byte_size,
            64 + size,
            "{target:?}: the offset adds to the padded size"
        );
        assert_eq!(at_offset.outputs()[0].byte_offset, 64);
        let (moved, _) = convert_into_dirty(&at_offset, &data);
        assert_eq!(&moved[..64], &[0xEE; 64], "{target:?}: the slack");
        assert_eq!(&moved[64..], &base[..], "{target:?}: the same bytes, moved");
    }
}

// ── A source whose own placement does not fit its buffer ──────────────────────

/// An empty tensor addresses no byte, but `metadata.md § byte_offset` still requires its
/// offset to be inside its buffer — so a descriptor declaring an offset past the end of a
/// zero-length buffer is refused as a source, not quietly accepted because it holds
/// nothing.
///
/// `hurray-core` refuses that descriptor too since issue #349 —
/// `memory-layout.md § Buffer Size for Packed Strided Layouts` says a tensor addressing
/// nothing "MUST still reach its `byte_offset`" — so the plan's own guard is reached through
/// a struct literal. Which half of #304's question that settles is still open: the buffer
/// reaching the offset and § Empty Tensors' exact-zero rule still disagree above offset 0.
#[test]
fn an_empty_source_whose_offset_is_outside_its_buffer_is_refused() {
    assert!(
        TensorDescriptor::new(
            1,
            0,
            ElementType::Uint8,
            Shape::new(vec![0, 4]).unwrap(),
            128,
            LayoutDescriptor::RowMajor,
            vec![BufferHandle::new(
                0,
                MIN_BUFFER_ALIGNMENT,
                DeviceTag::Cpu,
                SyncMode::ProducerSynced
            )
            .unwrap()],
            None,
            None,
            None,
            None,
        )
        .is_err(),
        "core refuses an offset its buffer does not reach"
    );
    let source = TensorDescriptor {
        version_major: 1,
        version_minor: 0,
        element_type: ElementType::Uint8,
        shape: Shape::new(vec![0, 4]).unwrap(),
        byte_offset: 128,
        layout: LayoutDescriptor::RowMajor,
        buffers: vec![BufferHandle::new(
            0,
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

    let err = plan(&source, &Target::byte_offset(0)).expect_err("the source is invalid");
    assert!(
        matches!(
            err,
            Error::SourceBufferTooSmall {
                needed: 128,
                declared: 0,
                ..
            }
        ),
        "unexpected error: {err}"
    );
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
