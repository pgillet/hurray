//! Packed element types: `bool`, `int2`/`uint2`, `int4`/`uint4`/`float4_e2m1`, the 6-bit
//! pair, and packed extension types.
//!
//! Every conversion here is checked against an **independent oracle** built from the
//! specification's own two statements about where a packed element lives, neither of which
//! is the bit-stream multiplication the engine uses:
//!
//! - For 1, 2 and 4 bits, `memory-layout.md § Sub-Byte Types`'s byte/bit pair —
//!   `⌊e / P⌋` and `(e mod P) × B` with `P = 8 / B`.
//! - For 6 bits, `element-types.md § 6-bit packing`'s group **table**, transcribed entry
//!   by entry: which bits of which of the group's three bytes each of the four elements
//!   occupies.
//!
//! A round trip would not establish this. Two mutually wrong implementations round-trip
//! perfectly — pack MSB-first and unpack MSB-first and every element comes home — so the
//! oracle computes the expected buffer in **each direction** and the tests compare bytes
//! against it, not against a second conversion.
//!
//! Values are compared as **raw encodings**, never as decoded numbers: a layout conversion
//! moves a representation, so a `float4_e2m1` negative zero, a 6-bit subnormal and every
//! other special encoding must arrive bit-identical and uncanonicalised. The fixtures
//! therefore sweep *every* bit pattern a width has.

use hurray_core::descriptor::{ExtensionTypeDescriptor, TensorDescriptor};
use hurray_core::layout::{HilbertLayout, MortonLayout, StridedLayout, TiledLayout};
use hurray_core::{
    buffer_size_bytes, BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode,
    MIN_BUFFER_ALIGNMENT,
};
use hurray_transcode::{
    plan, AlignedDestination, Error, Planned, ReadyPlan, SurveyQuestion, Target,
};

// ── The specification's placement, independently stated ───────────────────────

/// One element's storage, as the specification describes it: the byte its low bits are in,
/// the bit position within that byte, and how many bits land there (the rest, if any, are
/// the low bits of the next byte).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Field {
    byte: usize,
    shift: u32,
    low_bits: u32,
}

/// `memory-layout.md § Sub-Byte Types` for `B ∈ {1, 2, 4}`, and
/// `element-types.md § 6-bit packing`'s group table for `B = 6`.
///
/// `element` is the linear element offset a layout computed, which a reversed axis makes
/// negative; `byte_offset` is the tensor's own, which the format requires to be a byte
/// boundary.
fn spec_field(byte_offset: u64, element: i64, bits: u32) -> Field {
    if bits == 6 {
        // The group table, verbatim: element 4k+p of the group stored in bytes B0, B1, B2.
        //   4k+0 → B0[5:0]              4k+1 → B0[7:6] + B1[3:0]
        //   4k+2 → B1[7:4] + B2[1:0]    4k+3 → B2[7:2]
        let group = element.div_euclid(4);
        let position = element.rem_euclid(4);
        let b0 = byte_offset as i64 + group * 3;
        let (byte, shift, low_bits) = match position {
            0 => (b0, 0, 6),
            1 => (b0, 6, 2),
            2 => (b0 + 1, 4, 4),
            _ => (b0 + 2, 2, 6),
        };
        return Field {
            byte: usize::try_from(byte).expect("a field inside the buffer"),
            shift,
            low_bits,
        };
    }
    // A power-of-two width divides the byte, so `P` elements sit in one and no field
    // spans two. `byte_offset` is a whole number of elements here — `P` per byte — which
    // is what lets the base fold into the element index.
    let packing_factor = i64::from(8 / bits);
    let absolute = byte_offset as i64 * packing_factor + element;
    assert!(absolute >= 0, "a negative absolute element index");
    Field {
        byte: usize::try_from(absolute / packing_factor).expect("a field inside the buffer"),
        shift: (absolute % packing_factor) as u32 * bits,
        low_bits: bits,
    }
}

fn mask(bits: u32) -> u8 {
    if bits == 0 {
        0
    } else {
        u8::MAX >> (8 - bits)
    }
}

/// Reads one element, through the specification's placement.
fn spec_read(buffer: &[u8], byte_offset: u64, element: i64, bits: u32) -> u8 {
    let f = spec_field(byte_offset, element, bits);
    let low = (buffer[f.byte] >> f.shift) & mask(f.low_bits);
    let high_bits = bits - f.low_bits;
    if high_bits == 0 {
        low
    } else {
        low | ((buffer[f.byte + 1] & mask(high_bits)) << f.low_bits)
    }
}

/// Writes one element, through the specification's placement.
fn spec_write(buffer: &mut [u8], byte_offset: u64, element: i64, bits: u32, value: u8) {
    let f = spec_field(byte_offset, element, bits);
    let low = mask(f.low_bits) << f.shift;
    buffer[f.byte] = (buffer[f.byte] & !low) | ((value << f.shift) & low);
    let high_bits = bits - f.low_bits;
    if high_bits > 0 {
        let high = mask(high_bits);
        buffer[f.byte + 1] = (buffer[f.byte + 1] & !high) | ((value >> f.low_bits) & high);
    }
}

// ── Fixtures ──────────────────────────────────────────────────────────────────

fn handle(byte_size: u64) -> BufferHandle {
    BufferHandle::new(
        byte_size,
        MIN_BUFFER_ALIGNMENT,
        DeviceTag::Cpu,
        SyncMode::ProducerSynced,
    )
    .expect("a valid buffer handle")
}

fn descriptor(
    elem: ElementType,
    dims: &[u64],
    layout: LayoutDescriptor,
    byte_size: u64,
    byte_offset: u64,
) -> TensorDescriptor {
    TensorDescriptor::new(
        1,
        0,
        elem,
        Shape::new(dims.to_vec()).expect("a valid shape"),
        byte_offset,
        layout,
        vec![handle(byte_size)],
        None,
        None,
        None,
        None,
    )
    .expect("a valid descriptor")
}

fn strided(strides: Vec<i64>) -> LayoutDescriptor {
    LayoutDescriptor::Strided(StridedLayout::new(strides))
}

fn tiled(tile_shape: Vec<u64>) -> LayoutDescriptor {
    LayoutDescriptor::Tiled(Box::new(
        TiledLayout::new(tile_shape, 0x01, 0x01, None, None, None).expect("a valid tiling"),
    ))
}

fn morton(bits: Vec<u32>) -> LayoutDescriptor {
    LayoutDescriptor::Morton(MortonLayout::new(bits).expect("a valid Morton layout"))
}

fn hilbert(order: u32, rank: u32) -> LayoutDescriptor {
    LayoutDescriptor::Hilbert(HilbertLayout::new(order, rank).expect("a valid curve"))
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

/// The linear element offset a layout gives an index — `hurray-core`'s own formula, which
/// is the layout oracle `non_affine_layouts.rs` already uses.
///
/// `element_offset` returns a `u64` into which a reversed axis's negative offset is cast,
/// so casting back recovers it exactly (`strided.md § Element Address` defines the offset
/// as signed).
fn offset_of(layout: &LayoutDescriptor, dims: &[u64], index: &[u64]) -> i64 {
    let shape = Shape::new(dims.to_vec()).expect("a valid shape");
    layout
        .element_offset(index, &shape)
        .expect("an addressable index") as i64
}

/// One past the last bit a **stored** element of this layout occupies, relative to the
/// buffer's start: the point the unused tail bits begin at.
///
/// Two cases, because two things are stored. An affine layout stores exactly the span it
/// addresses, so its last stored element is its highest (`strided.md § Buffer Size`). A
/// padded layout stores whole tiles or a whole curve cube, so its count comes from the
/// layout itself and exceeds what any logical index reaches.
fn stored_end_bits(layout: &LayoutDescriptor, dims: &[u64], byte_offset: u64, bits: u32) -> u64 {
    let shape = Shape::new(dims.to_vec()).expect("a valid shape");
    let base = byte_offset * 8;
    match layout
        .dense_element_strides(&shape)
        .expect("a resolvable layout")
    {
        Some(strides) => {
            let high: i64 = strides
                .iter()
                .zip(dims.iter())
                .map(|(&s, &n)| if s > 0 { s * (n as i64 - 1) } else { 0 })
                .sum();
            base + (high as u64 + 1) * u64::from(bits)
        }
        None => {
            let stored = layout
                .buffer_element_count(&shape)
                .expect("a sizable layout")
                .expect("a layout with a stated size");
            base + stored * u64::from(bits)
        }
    }
}

/// The conversion, computed from the specification's placement alone: every index in turn,
/// read at the source's offset and written at the target's, over the destination the
/// caller allocated — then the unused tail bits of the final packing group cleared, which
/// `element-types.md` requires and nothing else about this buffer may change.
#[allow(clippy::too_many_arguments)]
fn oracle(
    source: &[u8],
    dims: &[u64],
    from: &LayoutDescriptor,
    source_byte_offset: u64,
    to: &LayoutDescriptor,
    target_byte_offset: u64,
    bits: u32,
    initial_destination: &[u8],
) -> Vec<u8> {
    let mut out = initial_destination.to_vec();
    for index in indices(dims) {
        let value = spec_read(
            source,
            source_byte_offset,
            offset_of(from, dims, &index),
            bits,
        );
        spec_write(
            &mut out,
            target_byte_offset,
            offset_of(to, dims, &index),
            bits,
            value,
        );
    }
    let stored_end = stored_end_bits(to, dims, target_byte_offset, bits);
    for bit in stored_end..(out.len() as u64 * 8) {
        out[(bit / 8) as usize] &= !(1 << (bit % 8));
    }
    out
}

/// Every bit pattern of a `bits`-wide element, cycling — so a fixture of any length
/// carries every encoding the width has, special values included.
fn every_encoding(bits: u32, count: u64, byte_size: u64) -> Vec<u8> {
    let mut buffer = vec![0u8; byte_size as usize];
    let patterns = 1u16 << bits;
    for e in 0..count {
        let value = ((e % u64::from(patterns)) as u8) ^ (if e % 3 == 0 { 0 } else { 1 });
        spec_write(&mut buffer, 0, e as i64, bits, value & mask(bits));
    }
    buffer
}

/// A destination pre-filled with a pattern no conversion would produce, so that any byte
/// the run should not touch is visibly untouched.
fn dirty(byte_size: u64) -> Vec<u8> {
    (0..byte_size)
        .map(|i| 0xA5u8.rotate_left(i as u32 % 8))
        .collect()
}

/// Runs the whole conversion into a destination of the plan's published size and
/// alignment, pre-filled with [`dirty`]. Returns the bytes written and the fill they
/// started from, so a test can assert what was *not* touched as easily as what was.
fn run_into_dirty(plan: &ReadyPlan, source: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let destination = plan.destinations(0)[0];
    let initial = dirty(destination.byte_size);
    let mut out = AlignedDestination::for_destination(destination).expect("an aligned destination");
    out.as_mut_slice().copy_from_slice(&initial);
    plan.run(&[&[source]], &mut [&mut [out.as_mut_slice()]])
        .expect("the run");
    (out.as_slice().to_vec(), initial)
}

fn ready(source: &TensorDescriptor, target: LayoutDescriptor) -> ReadyPlan {
    match plan(source, &Target::layout(target)).expect("a plannable conversion") {
        Planned::Ready(ready) => ready,
        Planned::NeedsSurvey(_) => panic!("a layout change of equal rank needs no survey"),
    }
}

/// The widths this pass moves, with the element type that carries each.
const PACKED: [(ElementType, u32); 5] = [
    (ElementType::Bool, 1),
    (ElementType::Int2, 2),
    (ElementType::Int4, 4),
    (ElementType::Float4E2M1, 4),
    (ElementType::Float6E2M3, 6),
];

// ── The oracle itself ─────────────────────────────────────────────────────────

/// The group table of `element-types.md § 6-bit packing`, against the worked example the
/// section states beside it: four elements `0b000001`, `0b000010`, `0b000100`, `0b001000`
/// pack into `B0[5:0] = 000001`, `B0[7:6] = 10`, `B1[3:0] = 0000`, `B1[7:4] = 0100`, and
/// so on. If the oracle itself is wrong, every test below is worthless, so it is checked
/// against the one fixture the specification works out by hand.
// Bit groups follow the *field* boundaries the specification's table names, not even
// nibbles: the grouping is what makes the expectation readable against the table.
#[allow(clippy::unusual_byte_groupings)]
#[test]
fn the_six_bit_oracle_matches_the_specifications_worked_example() {
    let mut buffer = [0u8; 3];
    for (e, value) in [0b000001u8, 0b000010, 0b000100, 0b001000]
        .into_iter()
        .enumerate()
    {
        spec_write(&mut buffer, 0, e as i64, 6, value);
    }
    // B0: element 0 in [5:0] = 000001, element 1's low two bits in [7:6] = 10.
    assert_eq!(buffer[0], 0b10_000001);
    // B1: element 1's high four bits in [3:0] = 0000, element 2's low four in [7:4] = 0100.
    assert_eq!(buffer[1], 0b0100_0000);
    // B2: element 2's high two bits in [1:0] = 00, element 3 in [7:2] = 001000.
    assert_eq!(buffer[2], 0b001000_00);
    for (e, value) in [0b000001u8, 0b000010, 0b000100, 0b001000]
        .into_iter()
        .enumerate()
    {
        assert_eq!(spec_read(&buffer, 0, e as i64, 6), value, "element {e}");
    }
}

/// All four positions of a group, and a partial group of one, two and three elements: the
/// bytes a conversion is allowed to touch, and the ones it is not.
#[test]
fn a_partial_six_bit_group_touches_only_its_own_bits() {
    for count in 1..=4u64 {
        let dims = [count];
        let bytes = buffer_size_bytes(ElementType::Float6E2M3, count);
        assert_eq!(bytes, 3, "a group of {count} is still one group of 3 bytes");
        let source = every_encoding(6, count, bytes);
        let descriptor = descriptor(
            ElementType::Float6E2M3,
            &dims,
            LayoutDescriptor::RowMajor,
            bytes,
            0,
        );
        // Reversing the one axis is a real move: element e goes to count-1-e.
        let target = strided(vec![-1]);
        let plan = ready(&descriptor, target.clone());
        let (out, initial) = run_into_dirty(&plan, &source);
        let expected = oracle(
            &source,
            &dims,
            &LayoutDescriptor::RowMajor,
            0,
            &target,
            plan.outputs()[0].byte_offset,
            6,
            &initial,
        );
        assert_eq!(out, expected, "{count} six-bit elements reversed");
    }
}

// ── Every layout pair, every width, every encoding ────────────────────────────

/// The layout pairs this version converts, packed: the affine family in both directions
/// and with a reversed axis, tiled, Morton and Hilbert at either end.
fn layout_pairs() -> Vec<(&'static str, Vec<u64>, LayoutDescriptor, LayoutDescriptor)> {
    vec![
        (
            "row-major → column-major",
            vec![3, 4],
            LayoutDescriptor::RowMajor,
            LayoutDescriptor::ColMajor,
        ),
        (
            "column-major → row-major",
            vec![3, 4],
            LayoutDescriptor::ColMajor,
            LayoutDescriptor::RowMajor,
        ),
        (
            "row-major → reversed rows",
            vec![3, 4],
            LayoutDescriptor::RowMajor,
            strided(vec![-4, 1]),
        ),
        (
            "reversed rows → row-major",
            vec![3, 4],
            strided(vec![-4, 1]),
            LayoutDescriptor::RowMajor,
        ),
        (
            "row-major → tiled",
            vec![4, 4],
            LayoutDescriptor::RowMajor,
            tiled(vec![2, 2]),
        ),
        (
            "tiled → row-major",
            vec![4, 4],
            tiled(vec![2, 2]),
            LayoutDescriptor::RowMajor,
        ),
        (
            "tiled → tiled, boundary padding",
            vec![5, 3],
            tiled(vec![2, 2]),
            tiled(vec![3, 2]),
        ),
        (
            "row-major → Morton",
            vec![4, 4],
            LayoutDescriptor::RowMajor,
            morton(vec![2, 2]),
        ),
        (
            "Morton → column-major",
            vec![4, 4],
            morton(vec![2, 2]),
            LayoutDescriptor::ColMajor,
        ),
        (
            "row-major → Hilbert",
            vec![4, 4],
            LayoutDescriptor::RowMajor,
            hilbert(2, 2),
        ),
        (
            "Hilbert → tiled",
            vec![4, 4],
            hilbert(2, 2),
            tiled(vec![2, 2]),
        ),
    ]
}

/// The pass's core claim: for every supported layout pair and every packed width, the
/// bytes the engine writes are the bytes the specification's own placement says to write.
#[test]
fn every_layout_pair_moves_every_packed_encoding() {
    for (name, dims, from, to) in layout_pairs() {
        for (elem, bits) in PACKED {
            let shape = Shape::new(dims.clone()).expect("a valid shape");
            let stored = from
                .buffer_element_count(&shape)
                .expect("a sizable layout")
                .unwrap_or_else(|| dims.iter().product());
            let source_bytes = buffer_size_bytes(elem, stored);
            // A reversed source needs its base above its own reach, which is what a real
            // descriptor's `byte_offset` carries.
            let source_byte_offset = match from.dense_element_strides(&shape).expect("resolvable") {
                Some(strides) => {
                    let low: i64 = strides
                        .iter()
                        .zip(dims.iter())
                        .map(|(&s, &n)| if s < 0 { s * (n as i64 - 1) } else { 0 })
                        .sum();
                    ((-low) as u64 * u64::from(bits)).div_ceil(8)
                }
                None => 0,
            };
            let source_size = source_byte_offset + source_bytes;
            // Every encoding the width has, cycling over the cover, so a fixture of any
            // size carries all of them — special values included.
            let mut source = vec![0u8; source_size as usize];
            let patterns = u64::from(1u32 << bits);
            for (flat, index) in indices(&dims).iter().enumerate() {
                spec_write(
                    &mut source,
                    source_byte_offset,
                    offset_of(&from, &dims, index),
                    bits,
                    (flat as u64 % patterns) as u8,
                );
            }

            let descriptor = descriptor(elem, &dims, from.clone(), source_size, source_byte_offset);
            let plan = ready(&descriptor, to.clone());
            let (out, initial) = run_into_dirty(&plan, &source);
            let expected = oracle(
                &source,
                &dims,
                &from,
                source_byte_offset,
                &to,
                plan.outputs()[0].byte_offset,
                bits,
                &initial,
            );
            assert_eq!(out, expected, "{name}, {elem:?}");

            // And back: the oracle establishes each direction on its own, so the inverse
            // is a second independent comparison rather than a round trip.
            let back_descriptor = descriptor_for_output(&plan, elem, &dims, to.clone());
            let back = ready(&back_descriptor, from.clone());
            let (back_out, back_initial) = run_into_dirty(&back, &out);
            let back_expected = oracle(
                &out,
                &dims,
                &to,
                plan.outputs()[0].byte_offset,
                &from,
                back.outputs()[0].byte_offset,
                bits,
                &back_initial,
            );
            assert_eq!(back_out, back_expected, "{name} reversed, {elem:?}");
        }
    }
}

/// A descriptor over a plan's output buffer, for converting it back.
fn descriptor_for_output(
    plan: &ReadyPlan,
    elem: ElementType,
    dims: &[u64],
    layout: LayoutDescriptor,
) -> TensorDescriptor {
    descriptor(
        elem,
        dims,
        layout,
        plan.destinations(0)[0].byte_size,
        plan.outputs()[0].byte_offset,
    )
}

// ── Placement: the base, its rounding, and the slack it leaves ────────────────

/// A reversed axis puts element `[0, …]` above the tensor's lowest address. In bits that
/// reach is rarely a whole number of bytes, and a descriptor's `byte_offset` is a byte
/// count — so the base is rounded **up**, leaving leading slack bits that belong to no
/// element and must be left exactly as allocated.
#[test]
fn a_packed_destination_rounds_its_base_up_and_leaves_the_slack_alone() {
    // 5 int4 elements reversed: the reach below the base is 4 elements = 16 bits, which is
    // a whole byte count. 5 two-bit elements reach 8 bits. The case that bites is a width
    // whose reach is not byte-aligned: 3 six-bit elements reach 12 bits, so the base is
    // rounded from 12 up to 16 and bits [12, 16) of byte 1 are slack.
    let dims = [3u64];
    let source_bytes = buffer_size_bytes(ElementType::Float6E3M2, 3);
    let source = every_encoding(6, 3, source_bytes);
    let descriptor = descriptor(
        ElementType::Float6E3M2,
        &dims,
        LayoutDescriptor::RowMajor,
        source_bytes,
        0,
    );
    let target = strided(vec![-1]);
    let plan = ready(&descriptor, target.clone());
    let out_byte_offset = plan.outputs()[0].byte_offset;
    assert_eq!(out_byte_offset, 2, "12 bits of reach rounds up to 2 bytes");

    let (out, initial) = run_into_dirty(&plan, &source);
    let expected = oracle(
        &source,
        &dims,
        &LayoutDescriptor::RowMajor,
        0,
        &target,
        out_byte_offset,
        6,
        &initial,
    );
    assert_eq!(out, expected);

    // The slack is below the lowest element, not above the highest: the base sits at bit
    // 16 and the three elements run *down* from it to bit 4, so bits [0, 4) of byte 0
    // belong to no element and must still carry the caller's fill.
    let slack_mask = 0x0Fu8;
    assert_eq!(
        out[0] & slack_mask,
        initial[0] & slack_mask,
        "leading slack was overwritten"
    );
    // Everything from bit 4 up is element data, and the oracle comparison above pins it.
}

/// The tail: `element-types.md` requires the unused high bits of the final byte of an odd
/// 4-bit buffer, and of a partial 6-bit group, to be zero.
///
/// Every attainable phase is swept. A 3×m transpose stores 3m elements from byte 0, so the
/// unused tail is `-3m × B mod 8` bits for the power-of-two widths — all 8 phases for
/// `bool`, all 4 for 2-bit, both for 4-bit — and a whole 6-bit group's worth, 0 to 18
/// bits, for the 6-bit pair, which is the case whose tail is wider than one byte.
#[test]
fn the_unused_tail_bits_are_cleared_at_every_phase() {
    for (elem, bits) in PACKED {
        for m in 1..=8u64 {
            let dims = [3u64, m];
            let count = 3 * m;
            let source_bytes = buffer_size_bytes(elem, count);
            let source = every_encoding(bits, count, source_bytes);
            let descriptor = descriptor(elem, &dims, LayoutDescriptor::RowMajor, source_bytes, 0);
            let plan = ready(&descriptor, LayoutDescriptor::ColMajor);
            let padded_end = plan.destinations(0)[0].byte_size * 8;
            let (out, _) = run_into_dirty(&plan, &source);

            let stored_end = count * u64::from(bits);
            assert_eq!(
                padded_end,
                buffer_size_bytes(elem, count) * 8,
                "{elem:?} × {count}: the published size is the specification's"
            );
            for bit in stored_end..padded_end {
                let set = out[(bit / 8) as usize] & (1 << (bit % 8)) != 0;
                assert!(
                    !set,
                    "{elem:?} × {count}: tail bit {bit} of {padded_end} is set"
                );
            }
            // And nothing below the tail was cleared wholesale: every element is where the
            // column-major destination puts it.
            for row in 0..3u64 {
                for col in 0..m {
                    assert_eq!(
                        spec_read(&out, 0, (col * 3 + row) as i64, bits),
                        spec_read(&source, 0, (row * m + col) as i64, bits),
                        "{elem:?} × {count}: [{row}, {col}]"
                    );
                }
            }
        }
    }
}

/// A packed scalar has one element and no reordering to do: every dense layout places it
/// at the same offset, so the conversion is an alias with an empty body (ADR-044 § 5).
#[test]
fn a_packed_scalar_is_an_alias() {
    let descriptor = descriptor(ElementType::Int4, &[], LayoutDescriptor::RowMajor, 1, 0);
    let plan = ready(&descriptor, LayoutDescriptor::ColMajor);
    assert!(plan.destinations(0).is_empty());
    assert_eq!(plan.work_item_count(), 0);
    let report = plan
        .run(&[&[&[0x5Au8][..]]], &mut [&mut []])
        .expect("an alias writes nothing");
    assert_eq!(report.elements_written(), 0);
}

/// An empty tensor writes nothing at all — no element, and no tail.
#[test]
fn an_empty_packed_tensor_writes_nothing() {
    let dims = [0u64, 4];
    let descriptor = descriptor(ElementType::Int4, &dims, LayoutDescriptor::RowMajor, 0, 0);
    let plan = ready(&descriptor, LayoutDescriptor::ColMajor);
    assert_eq!(plan.destinations(0)[0].byte_size, 0);
    let report = plan.run(&[&[&[]]], &mut [&mut [&mut []]]).expect("the run");
    assert_eq!(report.elements_written(), 0);
    assert_eq!(report.bytes_written(), 0);
}

/// A padded destination — a tiled buffer holds whole tiles — keeps its padding *elements*
/// exactly as the caller allocated them, and only the sub-element tail of the last byte is
/// cleared.
#[test]
fn padding_elements_of_a_packed_destination_are_left_as_allocated() {
    let dims = [3u64, 3];
    let source_bytes = buffer_size_bytes(ElementType::Int4, 9);
    let source = every_encoding(4, 9, source_bytes);
    let descriptor = descriptor(
        ElementType::Int4,
        &dims,
        LayoutDescriptor::RowMajor,
        source_bytes,
        0,
    );
    // 2×2 tiles over a 3×3 tensor: four tiles of four elements, 16 stored for 9 logical.
    let target = tiled(vec![2, 2]);
    let plan = ready(&descriptor, target.clone());
    assert_eq!(
        plan.destinations(0)[0].byte_size,
        8,
        "16 int4 elements in 8 bytes"
    );
    let (out, initial) = run_into_dirty(&plan, &source);

    let addressed: Vec<i64> = indices(&dims)
        .iter()
        .map(|index| offset_of(&target, &dims, index))
        .collect();
    let mut untouched = 0;
    for e in 0..16i64 {
        if addressed.contains(&e) {
            continue;
        }
        assert_eq!(
            spec_read(&out, 0, e, 4),
            spec_read(&initial, 0, e, 4),
            "padding element {e} was written"
        );
        untouched += 1;
    }
    assert_eq!(untouched, 7, "nine logical elements of sixteen stored");
}

// ── Broadcast and collapse ────────────────────────────────────────────────────

/// A zero stride materialised: one stored element feeds a whole axis.
#[test]
fn a_packed_broadcast_is_materialised() {
    let dims = [3u64, 4];
    // A source that broadcasts its rows: stride 0 on axis 0, so it stores one row.
    let from = strided(vec![0, 1]);
    let source_bytes = buffer_size_bytes(ElementType::Int4, 4);
    let source = every_encoding(4, 4, source_bytes);
    let descriptor = descriptor(ElementType::Int4, &dims, from.clone(), source_bytes, 0);
    let plan = ready(&descriptor, LayoutDescriptor::RowMajor);
    assert_eq!(
        plan.destinations(0)[0].byte_size,
        6,
        "12 int4 elements in 6 bytes"
    );
    let (out, initial) = run_into_dirty(&plan, &source);
    let expected = oracle(
        &source,
        &dims,
        &from,
        0,
        &LayoutDescriptor::RowMajor,
        plan.outputs()[0].byte_offset,
        4,
        &initial,
    );
    assert_eq!(out, expected);
    // Every row is the stored row.
    for row in 0..3u64 {
        for col in 0..4u64 {
            assert_eq!(
                spec_read(&out, 0, (row * 4 + col) as i64, 4),
                spec_read(&source, 0, col as i64, 4),
                "[{row}, {col}]"
            );
        }
    }
}

/// Collapsing a repeated axis back into a zero stride is admissible only if the data
/// repeats, and the survey reads the packed elements to find out — so it accepts data that
/// repeats and refuses data that does not, where a byte comparison would answer neither
/// question for a 2-bit element.
#[test]
fn a_packed_collapse_survey_accepts_repetition_and_refuses_otherwise() {
    let dims = [3u64, 4];
    let source_bytes = buffer_size_bytes(ElementType::Uint2, 12);
    let descriptor = descriptor(
        ElementType::Uint2,
        &dims,
        LayoutDescriptor::RowMajor,
        source_bytes,
        0,
    );
    let target = Target::layout(strided(vec![0, 1]));

    // Repeating rows: the collapse keeps one and loses nothing.
    let mut repeating = vec![0u8; source_bytes as usize];
    for row in 0..3u64 {
        for col in 0..4u64 {
            spec_write(
                &mut repeating,
                0,
                (row * 4 + col) as i64,
                2,
                (col % 4) as u8,
            );
        }
    }
    let survey = match plan(&descriptor, &target).expect("a plannable conversion") {
        Planned::NeedsSurvey(survey) => survey,
        Planned::Ready(_) => panic!("collapsing an axis must be survey-gated"),
    };
    let [SurveyQuestion::BroadcastRepetition { axes }] = survey.questions() else {
        panic!("expected one repetition question")
    };
    assert_eq!(axes, &[0]);
    let ready = survey
        .survey(&[&[&repeating]])
        .expect("repeating data is admissible");
    assert_eq!(
        ready.destinations(0)[0].byte_size,
        1,
        "4 uint2 elements in one byte"
    );
    let (out, _) = run_into_dirty(&ready, &repeating);
    for col in 0..4u64 {
        assert_eq!(spec_read(&out, 0, col as i64, 2), (col % 4) as u8);
    }

    // One element differing in a *shared byte* is still a refusal: the survey compares
    // bit fields, not the bytes they live in.
    let mut not_repeating = repeating.clone();
    let differing = spec_read(&not_repeating, 0, 5, 2) ^ 0b11;
    spec_write(&mut not_repeating, 0, 5, 2, differing);
    let survey = match plan(&descriptor, &target).expect("a plannable conversion") {
        Planned::NeedsSurvey(survey) => survey,
        Planned::Ready(_) => panic!("collapsing an axis must be survey-gated"),
    };
    match survey.survey(&[&[&not_repeating]]).expect_err("a refusal") {
        Error::RepetitionNotHeld { dim, .. } => assert_eq!(dim, 0),
        other => panic!("expected a repetition refusal, got {other}"),
    }
}

// ── Extension types ───────────────────────────────────────────────────────────

/// A packed private type moves like any other: ADR-044 § 14g permits movement and
/// repacking of an extension type, whose width and packing come from its own descriptor.
#[test]
fn a_packed_extension_type_is_moved() {
    let ext = ExtensionTypeDescriptor::new(4, 2, false, true, 0, 0, 0, 0, false, false)
        .expect("a 4-bit packed extension type");
    let dims = [3u64, 4];
    let source_bytes = ext.buffer_size_bytes(12);
    assert_eq!(source_bytes, 6);
    let source = every_encoding(4, 12, source_bytes);
    let source_descriptor = TensorDescriptor::new(
        1,
        0,
        ElementType::Extension(0xF0),
        Shape::new(dims.to_vec()).expect("a valid shape"),
        0,
        LayoutDescriptor::RowMajor,
        vec![handle(source_bytes)],
        None,
        None,
        None,
        Some(ext),
    )
    .expect("a valid descriptor");
    let plan = ready(&source_descriptor, LayoutDescriptor::ColMajor);
    assert_eq!(plan.destinations(0)[0].byte_size, 6);
    let (out, initial) = run_into_dirty(&plan, &source);
    let expected = oracle(
        &source,
        &dims,
        &LayoutDescriptor::RowMajor,
        0,
        &LayoutDescriptor::ColMajor,
        plan.outputs()[0].byte_offset,
        4,
        &initial,
    );
    assert_eq!(out, expected);
}

// ── Buffers, partitions and the two execution paths ───────────────────────────

/// A minimally sized destination is enough, and an oversized one is accepted with its
/// extra bytes untouched.
#[test]
fn a_minimal_destination_suffices_and_an_oversized_one_is_untouched() {
    let dims = [3u64, 5];
    let source_bytes = buffer_size_bytes(ElementType::Int4, 15);
    let source = every_encoding(4, 15, source_bytes);
    let descriptor = descriptor(
        ElementType::Int4,
        &dims,
        LayoutDescriptor::RowMajor,
        source_bytes,
        0,
    );
    let plan = ready(&descriptor, LayoutDescriptor::ColMajor);
    let destination = plan.destinations(0)[0];
    let needed = destination.byte_size;
    assert_eq!(needed, 8, "15 int4 elements in 8 bytes");

    let (exact, _) = run_into_dirty(&plan, &source);

    // The same run into a longer buffer: the extra bytes are beyond the published size and
    // must come back exactly as they went in.
    let mut oversized = AlignedDestination::zeroed(needed + 4, destination.alignment)
        .expect("an aligned destination");
    let fill = dirty(needed + 4);
    oversized.as_mut_slice().copy_from_slice(&fill);
    plan.run(&[&[&source]], &mut [&mut [oversized.as_mut_slice()]])
        .expect("an oversized destination is accepted");
    assert_eq!(&oversized.as_slice()[..needed as usize], &exact[..]);
    assert_eq!(
        &oversized.as_slice()[needed as usize..],
        &fill[needed as usize..],
        "bytes beyond the published size were touched"
    );
}

/// A packed destination is one work item — the partition is what keeps two writers off a
/// shared byte — and an all-alias plan still reports none.
#[test]
fn a_packed_plan_partitions_into_exactly_one_item() {
    let rows = if cfg!(miri) { 4u64 } else { 512 };
    let cols = if cfg!(miri) { 8u64 } else { 1024 };
    let dims = [rows, cols];
    let elements = rows * cols;
    let source_bytes = buffer_size_bytes(ElementType::Int4, elements);
    let descriptor = descriptor(
        ElementType::Int4,
        &dims,
        LayoutDescriptor::RowMajor,
        source_bytes,
        0,
    );
    let plan = ready(&descriptor, LayoutDescriptor::ColMajor);
    assert_eq!(
        plan.work_item_count(),
        1,
        "{elements} packed elements must still be one item"
    );

    // A whole-byte tensor of the same size partitions into many: the one-item rule is
    // about packing, not about size.
    let whole = whole_byte_descriptor(
        ElementType::Uint8,
        &dims,
        LayoutDescriptor::RowMajor,
        elements,
        0,
    );
    let whole_plan = ready(&whole, LayoutDescriptor::ColMajor);
    if !cfg!(miri) {
        assert!(whole_plan.work_item_count() > 1);
    }

    // An all-alias plan carries no work at all, packed or not (ADR-044 § 5).
    let alias = ready(&descriptor, strided(vec![cols as i64, 1]));
    assert_eq!(alias.work_item_count(), 0);
}

/// A whole-byte descriptor, named apart so the packed one can shadow `descriptor` freely.
fn whole_byte_descriptor(
    elem: ElementType,
    dims: &[u64],
    layout: LayoutDescriptor,
    byte_size: u64,
    byte_offset: u64,
) -> TensorDescriptor {
    descriptor(elem, dims, layout, byte_size, byte_offset)
}

/// Everything a plan publishes about the output beyond its layout is the source's,
/// unchanged — the statistics section included, which a layout conversion carries through
/// exactly (ADR-044 § 13).
#[test]
fn a_packed_conversion_carries_the_descriptor_through() {
    let dims = [3u64, 4];
    let source_bytes = buffer_size_bytes(ElementType::Int4, 12);
    let source = descriptor(
        ElementType::Int4,
        &dims,
        LayoutDescriptor::RowMajor,
        source_bytes,
        0,
    );
    let plan = ready(&source, LayoutDescriptor::ColMajor);
    let output = &plan.outputs()[0];
    assert_eq!(output.element_type, source.element_type);
    assert_eq!(output.shape.dims(), source.shape.dims());
    assert_eq!(output.statistics, source.statistics);
    assert_eq!(output.quantization, source.quantization);
    assert_eq!(output.extension_type, source.extension_type);
    assert_eq!(output.layout.tag(), LayoutDescriptor::ColMajor.tag());
}

/// `run_range` over the single item, and the serial and parallel paths, must all produce
/// the same bytes — the parallel one through the raw-pointer destination, whose
/// read-modify-write is what the single-item partition exists to make sound.
#[test]
fn every_execution_path_writes_the_same_bytes() {
    let dims = [5u64, 7];
    let source_bytes = buffer_size_bytes(ElementType::Float6E2M3, 35);
    let source = every_encoding(6, 35, source_bytes);
    let descriptor = descriptor(
        ElementType::Float6E2M3,
        &dims,
        LayoutDescriptor::RowMajor,
        source_bytes,
        0,
    );
    let plan = ready(&descriptor, LayoutDescriptor::ColMajor);
    let destination = plan.destinations(0)[0];
    let fill = dirty(destination.byte_size);

    let (serial, _) = run_into_dirty(&plan, &source);

    let mut ranged =
        AlignedDestination::for_destination(destination).expect("an aligned destination");
    ranged.as_mut_slice().copy_from_slice(&fill);
    for item in 0..plan.work_item_count() {
        plan.run_range(
            &[&[&source]],
            &mut [&mut [ranged.as_mut_slice()]],
            item..item + 1,
        )
        .expect("one item at a time");
    }
    assert_eq!(ranged.as_slice(), &serial[..]);

    #[cfg(feature = "rayon")]
    {
        let mut parallel =
            AlignedDestination::for_destination(destination).expect("an aligned destination");
        parallel.as_mut_slice().copy_from_slice(&fill);
        plan.run_parallel(&[&[&source]], &mut [&mut [parallel.as_mut_slice()]])
            .expect("the parallel run");
        assert_eq!(parallel.as_slice(), &serial[..]);
    }
}

/// What a packed run reports: elements exactly, and bytes as the volume those elements
/// amount to rather than a count of distinct bytes touched — eight `bool` elements share
/// one byte and are one byte of volume.
#[test]
fn a_packed_run_reports_the_volume_it_moved() {
    let dims = [4u64, 4];
    let source_bytes = buffer_size_bytes(ElementType::Bool, 16);
    let source = every_encoding(1, 16, source_bytes);
    let descriptor = descriptor(
        ElementType::Bool,
        &dims,
        LayoutDescriptor::RowMajor,
        source_bytes,
        0,
    );
    let plan = ready(&descriptor, LayoutDescriptor::ColMajor);
    let destination = plan.destinations(0)[0];
    let mut out = AlignedDestination::for_destination(destination).expect("an aligned destination");
    let report = plan
        .run(&[&[&source]], &mut [&mut [out.as_mut_slice()]])
        .expect("the run");
    assert_eq!(report.elements_written(), 16);
    assert_eq!(report.bytes_written(), 2);
}

// ── Limits, without allocating anything ───────────────────────────────────────

/// A packed plan addresses bits, so the host limit bites eight times sooner than it does
/// for bytes — and it is refused by name at plan time, from the descriptors alone.
#[test]
fn a_packed_span_beyond_the_host_is_refused_at_plan_time() {
    // A shape no machine can hold, declared rather than allocated: the refusal is a
    // property of the descriptors.
    let huge = 1u64 << 61;
    let descriptor = descriptor(
        ElementType::Int4,
        &[huge],
        LayoutDescriptor::RowMajor,
        u64::MAX / 2,
        0,
    );
    match plan(&descriptor, &Target::layout(strided(vec![-1]))).expect_err("a refusal") {
        Error::BeyondHostLimit { what, .. } => {
            assert!(what.contains("packed"), "{what}");
        }
        other => panic!("expected a host-limit refusal, got {other}"),
    }
}

/// The same span as whole bytes is accepted, which is what makes the limit above a
/// property of the *unit* rather than of the shape.
#[test]
fn the_same_span_in_whole_bytes_is_not_refused() {
    let elements = 1u64 << 61;
    let descriptor = descriptor(
        ElementType::Int4,
        &[elements / 8],
        LayoutDescriptor::RowMajor,
        u64::MAX / 2,
        0,
    );
    assert!(plan(&descriptor, &Target::layout(strided(vec![-1]))).is_ok());
}

/// An empty packed tensor whose `byte_offset` is not zero: the span is empty while the base
/// is not, so the byte extent must not be computed as `extent - base`.
#[test]
fn an_empty_packed_tensor_at_a_nonzero_offset_has_no_extent() {
    let dims = [0u64, 4];
    let descriptor = descriptor(ElementType::Int4, &dims, LayoutDescriptor::RowMajor, 8, 4);
    let plan = ready(&descriptor, LayoutDescriptor::ColMajor);
    assert_eq!(plan.destinations(0)[0].byte_size, 0);
    let report = plan
        .run(&[&[&[0u8; 8][..]]], &mut [&mut [&mut [][..]]])
        .expect("the run");
    assert_eq!(report.elements_written(), 0);
}

/// What a packed run reports is the **volume** it moved, `⌈elements × bits / 8⌉`, and not
/// the storage its destination needed: the two differ for the 6-bit pair, whose buffer
/// rounds up to whole three-byte groups. A partial group is where a report that used the
/// buffer rule would overstate the move.
#[test]
fn a_packed_run_reports_volume_and_not_allocated_storage() {
    for (elem, bits, count, volume) in [
        // 6-bit: one element is one byte of volume, inside a three-byte group.
        (ElementType::Float6E2M3, 6u32, 1u64, 1u64),
        (ElementType::Float6E2M3, 6, 2, 2),
        (ElementType::Float6E2M3, 6, 3, 3),
        (ElementType::Float6E2M3, 6, 4, 3),
        (ElementType::Float6E2M3, 6, 5, 4),
        (ElementType::Float6E3M2, 6, 7, 6),
        // The power-of-two widths round to a byte, so volume and storage agree.
        (ElementType::Int4, 4, 5, 3),
        (ElementType::Int4, 4, 7, 4),
        (ElementType::Bool, 1, 9, 2),
        (ElementType::Int2, 2, 3, 1),
    ] {
        let dims = [count];
        let source_bytes = buffer_size_bytes(elem, count);
        let source = every_encoding(bits, count, source_bytes);
        let descriptor = descriptor(elem, &dims, LayoutDescriptor::RowMajor, source_bytes, 0);
        // A reversal moves every element, so the report covers the whole tensor.
        let plan = ready(&descriptor, strided(vec![-1]));
        let destination = plan.destinations(0)[0];
        let mut out =
            AlignedDestination::for_destination(destination).expect("an aligned destination");
        let report = plan
            .run(&[&[&source]], &mut [&mut [out.as_mut_slice()]])
            .expect("the run");
        assert_eq!(
            report.elements_written(),
            count,
            "{elem:?} × {count} elements"
        );
        assert_eq!(report.bytes_written(), volume, "{elem:?} × {count} volume");
        // The volume never exceeds the storage, and for a 6-bit partial group it is
        // strictly less — which is the distinction this test exists for.
        assert!(
            report.bytes_written() <= destination.byte_size,
            "{elem:?} × {count}: volume {} above storage {}",
            report.bytes_written(),
            destination.byte_size
        );
    }
}

// ── A stride that skips: interior holes and a partial final group ─────────────

/// A stride of magnitude above 1 leaves **holes** between its addressed elements, and the
/// element *count* then says nothing about where the buffer's own tail begins. Four 6-bit
/// elements with stride 2 are a count divisible by 4 whose last addressed element still
/// sits part-way through a group — so `element-types.md`'s count-based padding rule, which
/// describes a contiguous tensor, cannot locate the tail here and
/// `memory-layout.md § Sub-Byte Types § Padding bits` states it over addresses instead.
///
/// The three regions this test separates, because each has a different rule and a different
/// source: every addressed element is present, the tail above the last stored bit MUST be
/// zero (`element-types.md`, through § Padding bits), and an interior hole keeps exactly
/// what the caller allocated — which is **this crate's** contract, ADR-044 § 5, not the
/// format's: the format leaves those bits unspecified, and preserving them is what lets a
/// tensor be placed into a buffer that already holds another. A conversion that cleared the
/// holes would pass a "tail is zero" assertion and still break that.
#[test]
fn a_skipping_stride_clears_its_tail_and_keeps_its_holes() {
    // (dims, target strides, expected destination bytes, expected output byte_offset)
    //
    // 6-bit, dims [4] stride 2: offsets 0, 2, 4, 6 — stored end 7 × 6 = 42 bits, which
    // completes two 3-byte groups (48 bits), so 6 bytes with 6 tail bits to clear.
    // 6-bit, dims [3] stride 3: offsets 0, 3, 6 — the same 42 bits from three elements.
    // 6-bit, dims [3] stride -2: offsets 0, -2, -4 — reach 24 bits below the base, so a
    // 3-byte base, and one element above it completes one group: 6 bytes at offset 3.
    // 4-bit, dims [4] stride 2: offsets 0, 2, 4, 6 — stored end 28 bits, 4 bytes, and the
    // tail is the high nibble of the last byte.
    // (element type, bit width, dims, target strides, destination bytes, output offset)
    type Case = (ElementType, u32, &'static [u64], Vec<i64>, u64, u64);
    let cases: [Case; 5] = [
        (ElementType::Float6E2M3, 6, &[4], vec![2], 6, 0),
        (ElementType::Float6E3M2, 6, &[3], vec![3], 6, 0),
        (ElementType::Float6E2M3, 6, &[3], vec![-2], 6, 3),
        (ElementType::Int4, 4, &[4], vec![2], 4, 0),
        (ElementType::Bool, 1, &[4], vec![3], 2, 0),
    ];
    for (elem, bits, dims, strides, bytes, byte_offset) in &cases {
        let label = format!("{elem:?} {dims:?} strides {strides:?}");
        let count: u64 = dims.iter().product();
        let source_bytes = buffer_size_bytes(*elem, count);
        let source = every_encoding(*bits, count, source_bytes);
        let source_descriptor =
            descriptor(*elem, dims, LayoutDescriptor::RowMajor, source_bytes, 0);
        let target = strided(strides.clone());
        let plan = ready(&source_descriptor, target.clone());
        let destination = plan.destinations(0)[0];
        let out_byte_offset = plan.outputs()[0].byte_offset;
        assert_eq!(
            (destination.byte_size, out_byte_offset),
            (*bytes, *byte_offset),
            "{label}"
        );

        let (out, initial) = run_into_dirty(&plan, &source);

        // Every addressed element arrived, read back by the specification's placement.
        let offsets: Vec<i64> = indices(dims)
            .iter()
            .map(|index| offset_of(&target, dims, index))
            .collect();
        for (index, &offset) in indices(dims).iter().zip(offsets.iter()) {
            assert_eq!(
                spec_read(&out, out_byte_offset, offset, *bits),
                spec_read(
                    &source,
                    0,
                    offset_of(&LayoutDescriptor::RowMajor, dims, index),
                    *bits
                ),
                "{label}: element {index:?}"
            );
        }

        // The bits an addressed element owns, so the two assertions below can speak about
        // the bits none of them does.
        let mut owned = vec![false; (destination.byte_size * 8) as usize];
        for &offset in &offsets {
            let start = (out_byte_offset as i64 * 8 + offset * i64::from(*bits)) as u64;
            for bit in start..start + u64::from(*bits) {
                owned[bit as usize] = true;
            }
        }

        // The tail above the last stored bit: zero, to the end of the final group.
        let stored_end = stored_end_bits(&target, dims, out_byte_offset, *bits);
        for bit in stored_end..destination.byte_size * 8 {
            assert!(
                out[(bit / 8) as usize] & (1 << (bit % 8)) == 0,
                "{label}: tail bit {bit} is set"
            );
        }

        // Every other bit no element owns — the holes the stride skips, and any slack below
        // the lowest element — is exactly what the caller allocated. This is the half a
        // tail-only assertion misses: a hole is unspecified padding, not storage to clear.
        let mut holes = 0;
        for bit in 0..stored_end {
            if owned[bit as usize] {
                continue;
            }
            holes += 1;
            let mask = 1u8 << (bit % 8);
            assert_eq!(
                out[(bit / 8) as usize] & mask,
                initial[(bit / 8) as usize] & mask,
                "{label}: hole bit {bit} was written"
            );
        }
        assert!(holes > 0, "{label}: no hole, so the test proves nothing");
    }
}

// ── Negative strides against 6-bit packing groups ─────────────────────────────

/// The combination worth its own tests: signed addressing, a byte-aligned base, a physical
/// extent and group-relative padding at once.
///
/// What the sizes below follow from: the group grid is anchored at the tensor's
/// `byte_offset`, because `element-types.md` places element `4k` at the group's origin
/// counted from there. So the base is the reversed layout's reach rounded **up to a byte**
/// (a descriptor's `byte_offset` is a byte count), and the storage above it completes whole
/// groups from the base. A reversed 6-bit tensor can therefore need *more* than its
/// contiguous `buffer_size_bytes` — two elements reversed need 4 bytes where two contiguous
/// need 3 — and that is the minimum consistent with the group anchoring, not slack: element
/// 0 sits at bit 8, so its group runs to bit 32.
#[test]
fn negative_strides_and_six_bit_groups() {
    // (dims, target strides, expected destination bytes, expected output byte_offset)
    let cases: [(&[u64], Vec<i64>, u64, u64); 6] = [
        // One axis reversed. The reach below the base is (count - 1) × 6 bits, rounded up
        // to a byte; one group of 3 bytes sits above it for the single element at the base.
        (&[2], vec![-1], 4, 1),
        (&[3], vec![-1], 5, 2),
        (&[4], vec![-1], 6, 3),
        (&[5], vec![-1], 6, 3),
        // Two axes, the outer one reversed: reach 10 elements = 60 bits → base 8 bytes,
        // and 5 elements above it = 30 bits → two groups = 6 bytes.
        (&[3, 5], vec![-5, 1], 14, 8),
        // The inner axis reversed instead: reach 4 elements = 24 bits → base 3 bytes, and
        // 11 elements above it = 66 bits → three groups = 9 bytes.
        (&[3, 5], vec![5, -1], 12, 3),
    ];
    for (elem, bits) in [
        (ElementType::Float6E2M3, 6u32),
        (ElementType::Float6E3M2, 6),
    ] {
        for (dims, strides, bytes, byte_offset) in &cases {
            let count: u64 = dims.iter().product();
            let source_bytes = buffer_size_bytes(elem, count);
            let source = every_encoding(bits, count, source_bytes);
            let source_descriptor =
                descriptor(elem, dims, LayoutDescriptor::RowMajor, source_bytes, 0);
            let target = strided(strides.clone());
            let plan = ready(&source_descriptor, target.clone());
            let destination = plan.destinations(0)[0];
            let out_byte_offset = plan.outputs()[0].byte_offset;
            assert_eq!(
                (destination.byte_size, out_byte_offset),
                (*bytes, *byte_offset),
                "{elem:?} {dims:?} strides {strides:?}"
            );

            // Every byte, against the specification's own placement.
            let (out, initial) = run_into_dirty(&plan, &source);
            let expected = oracle(
                &source,
                dims,
                &LayoutDescriptor::RowMajor,
                0,
                &target,
                out_byte_offset,
                bits,
                &initial,
            );
            assert_eq!(out, expected, "{elem:?} {dims:?} strides {strides:?}");

            // The three regions of the buffer, each with its own rule: slack below the
            // lowest element is preserved, every element is present, and the tail above
            // the highest element is zero.
            let lowest = indices(dims)
                .iter()
                .map(|index| offset_of(&target, dims, index))
                .min()
                .expect("a non-empty tensor");
            let lowest_bit = (out_byte_offset as i64 * 8 + lowest * i64::from(bits)) as u64;
            for bit in 0..lowest_bit {
                let mask = 1u8 << (bit % 8);
                assert_eq!(
                    out[(bit / 8) as usize] & mask,
                    initial[(bit / 8) as usize] & mask,
                    "{elem:?} {dims:?} strides {strides:?}: slack bit {bit} was written"
                );
            }
            for index in indices(dims) {
                assert_eq!(
                    spec_read(
                        &out,
                        out_byte_offset,
                        offset_of(&target, dims, &index),
                        bits
                    ),
                    spec_read(
                        &source,
                        0,
                        offset_of(&LayoutDescriptor::RowMajor, dims, &index),
                        bits
                    ),
                    "{elem:?} {dims:?} strides {strides:?}: element {index:?}"
                );
            }
            let stored_end = stored_end_bits(&target, dims, out_byte_offset, bits);
            for bit in stored_end..(destination.byte_size * 8) {
                assert!(
                    out[(bit / 8) as usize] & (1 << (bit % 8)) == 0,
                    "{elem:?} {dims:?} strides {strides:?}: tail bit {bit} is set"
                );
            }

            // And back: the descriptor this plan *published* — its own `byte_offset`, its
            // own buffer size, which for a reversed 6-bit tensor exceeds the contiguous
            // formula — must be accepted by the source validation path and convert to a
            // contiguous destination holding what we started with. A published size the
            // planner would then refuse as a source would be a closed loop that does not
            // close.
            let produced = descriptor(
                elem,
                dims,
                target.clone(),
                destination.byte_size,
                out_byte_offset,
            );
            let back = ready(&produced, LayoutDescriptor::RowMajor);
            let (back_out, back_initial) = run_into_dirty(&back, &out);
            let back_expected = oracle(
                &out,
                dims,
                &target,
                out_byte_offset,
                &LayoutDescriptor::RowMajor,
                back.outputs()[0].byte_offset,
                bits,
                &back_initial,
            );
            assert_eq!(
                back_out, back_expected,
                "{elem:?} {dims:?} strides {strides:?} reversed back"
            );
            // The contiguous destination is the contiguous size again, and every element
            // came home.
            assert_eq!(
                back.destinations(0)[0].byte_size,
                buffer_size_bytes(elem, count),
                "{elem:?} {dims:?} strides {strides:?}: back to the contiguous size"
            );
            for (e, index) in indices(dims).iter().enumerate() {
                assert_eq!(
                    spec_read(&back_out, back.outputs()[0].byte_offset, e as i64, bits),
                    spec_read(
                        &source,
                        0,
                        offset_of(&LayoutDescriptor::RowMajor, dims, index),
                        bits
                    ),
                    "{elem:?} {dims:?} strides {strides:?}: element {index:?} did not come home"
                );
            }
        }
    }
}
