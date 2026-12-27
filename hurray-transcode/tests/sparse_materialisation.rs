//! Materialising a sparse tensor into a dense one: the public API, end to end.
//!
//! The conversions `docs/impl/transcode-matrix.md` marks `supported` for sparse → dense,
//! and every refusal it names. Three properties recur and are worth naming once:
//!
//! - **the implicit zeros are written**, so the output is a complete dense tensor and not
//!   a scatter over whatever the caller's allocation held;
//! - **a coordinate is checked before it is addressed**, so a nonconforming index
//!   structure is refused rather than written outside the tensor;
//! - **the two counts stay apart** — a stored entry whose value is zero is still an entry
//!   (`memory-layout.md` § Stored Entries and `nnz`).

use hurray_core::descriptor::{
    ExtensionTypeDescriptor, Statistics, StatisticsMask, TensorDescriptor,
};
use hurray_core::layout::{
    CooLayout, CscLayout, CsfLayout, CsrLayout, HilbertLayout, MortonLayout, StridedLayout,
    TiledLayout,
};
use hurray_core::{
    BufferHandle, DeviceTag, ElementType, LayoutDescriptor, Shape, SyncMode, MIN_BUFFER_ALIGNMENT,
};
use hurray_transcode::{plan, AlignedDestination, Error, Planned, ReadyPlan, Target};

// ── Fixtures ──────────────────────────────────────────────────────────────────

/// A descriptor whose buffer table is sized exactly for the byte slices it will be run
/// with — which is what `ReadyPlan::run` requires of every input.
fn sparse_descriptor(
    ty: ElementType,
    dims: Vec<u64>,
    layout: LayoutDescriptor,
    buffers: &[&[u8]],
) -> TensorDescriptor {
    let handles = buffers
        .iter()
        .map(|bytes| {
            BufferHandle::new(
                bytes.len() as u64,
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
        ty,
        Shape::new(dims).unwrap(),
        0,
        layout,
        handles,
        None,
        None,
        None,
        None,
    )
    .unwrap()
}

/// A descriptor built by **struct literal**, bypassing `TensorDescriptor::new`.
///
/// `TensorDescriptor`'s fields are public, so a validating constructor is not a structural
/// guarantee: a producer that skipped it, or a decoder from another version, hands this
/// crate exactly such a descriptor, and its own guards have to hold. Since issue #349 core
/// validates a sparse layout's buffer table at construction, so several of the descriptors
/// below cannot be built through it at all — the tests that care assert both ends.
fn nonconforming(
    ty: ElementType,
    dims: Vec<u64>,
    layout: LayoutDescriptor,
    buffers: &[&[u8]],
) -> TensorDescriptor {
    TensorDescriptor {
        version_major: 1,
        version_minor: 0,
        element_type: ty,
        shape: Shape::new(dims).unwrap(),
        byte_offset: 0,
        layout,
        buffers: buffers
            .iter()
            .map(|bytes| {
                BufferHandle::new(
                    bytes.len() as u64,
                    MIN_BUFFER_ALIGNMENT,
                    DeviceTag::Cpu,
                    SyncMode::ProducerSynced,
                )
                .unwrap()
            })
            .collect(),
        quantization: None,
        shard: None,
        statistics: None,
        extension_type: None,
        composite_member: None,
    }
}

fn u64s(values: &[u64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32s(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// `coo.md § Example`: a 4×4 `float32` tensor with three non-zeros.
fn coo_4x4() -> (TensorDescriptor, Vec<Vec<u8>>) {
    let values = f32s(&[1.5, -0.5, 2.0]);
    let indices = u64s(&[0, 1, 2, 0, 3, 3]);
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![4, 4],
        LayoutDescriptor::Coo(CooLayout::new(3, true)),
        &[&values, &indices],
    );
    (source, vec![values, indices])
}

/// `csr.md § Example`: a 4×5 `float32` matrix with five non-zeros.
fn csr_4x5() -> (TensorDescriptor, Vec<Vec<u8>>) {
    let values = f32s(&[1.0, 2.0, 3.0, 4.0, 5.0]);
    let columns = u64s(&[0, 3, 2, 1, 4]);
    let row_ptr = u64s(&[0, 2, 3, 5, 5]);
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![4, 5],
        LayoutDescriptor::Csr(CsrLayout::new(5)),
        &[&values, &columns, &row_ptr],
    );
    (source, vec![values, columns, row_ptr])
}

/// Column-major position of `[r, c]` in a 4×4 tensor.
fn cm_4x4(r: usize, c: usize) -> usize {
    c * 4 + r
}

/// Row-major position of `[i, j, k]` in a 2×3×4 tensor.
fn rm_2x3x4(i: usize, j: usize, k: usize) -> usize {
    (i * 3 + j) * 4 + k
}

fn ready(source: &TensorDescriptor, target: &Target) -> ReadyPlan {
    match plan(source, target).expect("planning succeeds") {
        Planned::Ready(r) => r,
        Planned::NeedsSurvey(_) => panic!("expected a plan that needs no survey"),
    }
}

/// Runs a plan whose input has several buffers, returning the destination bytes.
///
/// The destination is **poisoned with `0xFF` first**, and that is what makes every
/// assertion about an implicit zero mean something: `AlignedDestination` allocates zeroed
/// memory, so a conversion that wrote only its stored entries would satisfy a test for
/// zeros it never wrote. It is also how a padded layout's padding is observed — those
/// bytes belong to no element and must arrive as the caller left them.
fn convert(ready: &ReadyPlan, buffers: &[Vec<u8>]) -> Vec<u8> {
    let borrowed: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
    let mut out = AlignedDestination::for_destination(ready.destinations(0)[0]).unwrap();
    out.as_mut_slice().fill(0xFF);
    ready
        .run(&[&borrowed], &mut [&mut [out.as_mut_slice()]])
        .expect("the run succeeds");
    out.as_slice().to_vec()
}

/// Runs a plan expected to refuse its input, returning the refusal.
fn run_error(ready: &ReadyPlan, buffers: &[Vec<u8>]) -> Error {
    let borrowed: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
    let mut out = AlignedDestination::for_destination(ready.destinations(0)[0]).unwrap();
    ready
        .run(&[&borrowed], &mut [&mut [out.as_mut_slice()]])
        .expect_err("the run is refused")
}

/// The refusal `plan` gives for a pair it does not convert.
fn plan_error(source: &TensorDescriptor, target: &Target) -> Error {
    plan(source, target).expect_err("the conversion is refused")
}

// ── COO ───────────────────────────────────────────────────────────────────────

#[test]
fn coo_to_row_major_writes_entries_and_zeros() {
    let (source, buffers) = coo_4x4();
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    assert_eq!(r.destinations(0)[0].byte_size, 64, "4 × 4 float32");
    let borrowed: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
    let mut poisoned = AlignedDestination::for_destination(r.destinations(0)[0]).unwrap();
    poisoned.as_mut_slice().fill(0xFF);
    let report = r
        .run(&[&borrowed], &mut [&mut [poisoned.as_mut_slice()]])
        .expect("the run succeeds");
    // The whole dense tensor, counted once each: 16 elements and the 64 bytes they occupy,
    // not the 3 stored entries and not 3 × 4 bytes.
    assert_eq!(report.elements_written(), 16);
    assert_eq!(report.bytes_written(), 64);
    let out = read_f32s(&convert(&r, &buffers));
    let mut expected = vec![0.0f32; 16];
    expected[1] = 1.5;
    expected[8] = -0.5;
    expected[15] = 2.0;
    assert_eq!(out, expected);
}

#[test]
fn coo_to_column_major_places_entries_by_coordinate() {
    let (source, buffers) = coo_4x4();
    let r = ready(&source, &Target::layout(LayoutDescriptor::ColMajor));
    let out = read_f32s(&convert(&r, &buffers));
    // Column-major: element [r, c] is at c × 4 + r.
    let mut expected = vec![0.0f32; 16];
    expected[cm_4x4(0, 1)] = 1.5;
    expected[cm_4x4(2, 0)] = -0.5;
    expected[cm_4x4(3, 3)] = 2.0;
    assert_eq!(out, expected);
}

#[test]
fn an_unsorted_coo_source_materialises_the_same_tensor() {
    // The same three entries in a different storage order, with `is_sorted` false. Order
    // is a property of the storage, not of the tensor.
    let values = f32s(&[2.0, 1.5, -0.5]);
    let indices = u64s(&[3, 3, 0, 1, 2, 0]);
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![4, 4],
        LayoutDescriptor::Coo(CooLayout::new(3, false)),
        &[&values, &indices],
    );
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    let out = read_f32s(&convert(&r, &[values, indices]));
    let mut expected = vec![0.0f32; 16];
    expected[1] = 1.5;
    expected[8] = -0.5;
    expected[15] = 2.0;
    assert_eq!(out, expected);
}

#[test]
fn a_stored_zero_is_an_entry_and_materialises_as_itself() {
    // `memory-layout.md § Stored Entries and nnz`: a writer MAY store an entry whose
    // value is zero, and a stored negative zero is a distinct logical value that survives
    // the conversion — a materialisation elides nothing, so both arrive.
    let values = f32s(&[0.0, -0.0, 1.0]);
    let indices = u64s(&[0, 0, 0, 1, 1, 1]);
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![2, 2],
        LayoutDescriptor::Coo(CooLayout::new(3, true)),
        &[&values, &indices],
    );
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    let out = convert(&r, &[values, indices]);
    let floats = read_f32s(&out);
    assert_eq!(floats, vec![0.0, -0.0, 0.0, 1.0]);
    // `==` cannot see the difference, so the sign bit is what the claim rests on: the
    // stored `-0.0` at [0, 1] stayed negative, and the *unstored* [1, 0] is a positive
    // zero, which is what an unstored coordinate denotes.
    assert!(floats[1].is_sign_negative(), "the stored -0.0 survived");
    assert!(
        floats[2].is_sign_positive(),
        "an unstored coordinate is +0.0"
    );
}

#[test]
fn an_empty_sparse_tensor_materialises_to_all_zeros() {
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![2, 3],
        LayoutDescriptor::Coo(CooLayout::new(0, true)),
        &[&[], &[]],
    );
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    assert_eq!(r.destinations(0)[0].byte_size, 24);
    let out = convert(&r, &[Vec::new(), Vec::new()]);
    assert_eq!(out, vec![0u8; 24]);
}

#[test]
fn a_logically_empty_tensor_has_an_empty_destination() {
    // A zero extent: no coordinate exists, so there is nothing to fill and nothing to
    // scatter.
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![0, 3],
        LayoutDescriptor::Coo(CooLayout::new(0, true)),
        &[&[], &[]],
    );
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    assert_eq!(r.destinations(0)[0].byte_size, 0);
    let out = convert(&r, &[Vec::new(), Vec::new()]);
    assert!(out.is_empty());
}

// ── CSR and CSC ───────────────────────────────────────────────────────────────

#[test]
fn csr_to_row_major_reproduces_the_spec_example() {
    let (source, buffers) = csr_4x5();
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    let out = read_f32s(&convert(&r, &buffers));
    #[rustfmt::skip]
    let expected = vec![
        1.0, 0.0, 0.0, 2.0, 0.0,
        0.0, 0.0, 3.0, 0.0, 0.0,
        0.0, 4.0, 0.0, 0.0, 5.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    assert_eq!(out, expected);
}

#[test]
fn csc_compresses_the_other_axis() {
    // The transpose of the CSR example's structure, stored by column: the same four rows
    // and five columns, with `col_ptr` over the 5 columns.
    let values = f32s(&[1.0, 4.0, 3.0, 2.0, 5.0]);
    let rows = u64s(&[0, 2, 1, 0, 2]);
    let col_ptr = u64s(&[0, 1, 2, 3, 4, 5]);
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![4, 5],
        LayoutDescriptor::Csc(CscLayout::new(5)),
        &[&values, &rows, &col_ptr],
    );
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    let out = read_f32s(&convert(&r, &[values, rows, col_ptr]));
    #[rustfmt::skip]
    let expected = vec![
        1.0, 0.0, 0.0, 2.0, 0.0,
        0.0, 0.0, 3.0, 0.0, 0.0,
        0.0, 4.0, 0.0, 0.0, 5.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    assert_eq!(out, expected);
}

#[test]
fn a_csr_matrix_with_no_entries_at_all_is_all_zeros() {
    let row_ptr = u64s(&[0, 0, 0]);
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![2, 2],
        LayoutDescriptor::Csr(CsrLayout::new(0)),
        &[&[], &[], &row_ptr],
    );
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    let out = convert(&r, &[Vec::new(), Vec::new(), row_ptr]);
    assert_eq!(out, vec![0u8; 16]);
}

// ── CSF ───────────────────────────────────────────────────────────────────────

/// A rank-3 CSF tree over shape [2, 3, 4] with four entries, identity `mode_order`:
/// (0,0,1) = 1.0, (0,2,3) = 2.0, (1,1,0) = 3.0, (1,1,2) = 4.0.
fn csf_rank3() -> (TensorDescriptor, Vec<Vec<u8>>) {
    let values = f32s(&[1.0, 2.0, 3.0, 4.0]);
    let buffers = vec![
        values,
        u64s(&[0, 2]),       // pos_0: two level-0 nodes
        u64s(&[0, 1]),       // crd_0: dimension 0 coordinates
        u64s(&[0, 2, 3]),    // pos_1: node 0 has two children, node 1 has one
        u64s(&[0, 2, 1]),    // crd_1: dimension 1 coordinates
        u64s(&[0, 1, 2, 4]), // pos_2: leaves per level-1 node
        u64s(&[1, 3, 0, 2]), // crd_2: dimension 2 coordinates
    ];
    let borrowed: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![2, 3, 4],
        LayoutDescriptor::Csf(CsfLayout::new(4, vec![0, 1, 2])),
        &borrowed,
    );
    (source, buffers)
}

#[test]
fn csf_to_row_major_descends_the_tree() {
    let (source, buffers) = csf_rank3();
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    let out = read_f32s(&convert(&r, &buffers));
    let mut expected = vec![0.0f32; 24];
    expected[rm_2x3x4(0, 0, 1)] = 1.0;
    expected[rm_2x3x4(0, 2, 3)] = 2.0;
    expected[rm_2x3x4(1, 1, 0)] = 3.0;
    expected[rm_2x3x4(1, 1, 2)] = 4.0;
    assert_eq!(out, expected);
}

#[test]
fn a_csf_mode_order_permutes_which_dimension_each_level_holds() {
    // The same four entries with the levels in the order [2, 0, 1]: level 0 now holds
    // dimension 2. The materialised tensor is identical — `mode_order` is a property of
    // the storage, not of the value.
    let values = f32s(&[3.0, 1.0, 4.0, 2.0]);
    let buffers = vec![
        values,
        u64s(&[0, 4]),          // pos_0: four level-0 nodes
        u64s(&[0, 1, 2, 3]),    // crd_0: dimension 2, one node per distinct coordinate
        u64s(&[0, 1, 2, 3, 4]), // pos_1: one child each
        u64s(&[1, 0, 1, 0]),    // crd_1: dimension 0
        u64s(&[0, 1, 2, 3, 4]), // pos_2: one leaf each
        u64s(&[1, 0, 1, 2]),    // crd_2: dimension 1
    ];
    let borrowed: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![2, 3, 4],
        LayoutDescriptor::Csf(CsfLayout::new(4, vec![2, 0, 1])),
        &borrowed,
    );
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    let out = read_f32s(&convert(&r, &buffers));
    let mut expected = vec![0.0f32; 24];
    // Leaf order follows dimension 2 now, but the tensor does not.
    expected[rm_2x3x4(1, 1, 0)] = 3.0;
    expected[rm_2x3x4(0, 0, 1)] = 1.0;
    expected[rm_2x3x4(1, 1, 2)] = 4.0;
    expected[rm_2x3x4(0, 2, 3)] = 2.0;
    assert_eq!(out, expected);
}

// ── Composition: element casts ────────────────────────────────────────────────

#[test]
fn materialising_converts_the_element_type_in_the_same_pass() {
    let (source, buffers) = coo_4x4();
    let r = ready(
        &source,
        &Target::layout(LayoutDescriptor::RowMajor).with_element_type(ElementType::Float16),
    );
    assert_eq!(r.destinations(0)[0].byte_size, 32, "4 × 4 float16");
    let out = convert(&r, &buffers);
    let halves: Vec<u16> = out
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut expected = vec![0u16; 16];
    expected[1] = 0x3E00; // 1.5
    expected[8] = 0xB800; // -0.5
    expected[15] = 0x4000; // 2.0
    assert_eq!(
        halves, expected,
        "the zeros are float16 +0.0, which is 0x0000"
    );
}

#[test]
fn a_cast_whose_target_has_no_infinity_surveys_the_stored_values() {
    // `float8_e4m3` has a NaN and no infinity, so the conversion is admissible only once
    // the data is known to carry none — of the *stored* values, the implicit zeros being
    // representable in every float type there is.
    let values = f32s(&[1.0, f32::INFINITY]);
    let indices = u64s(&[0, 0, 1, 1]);
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![2, 2],
        LayoutDescriptor::Coo(CooLayout::new(2, true)),
        &[&values, &indices],
    );
    let target =
        Target::layout(LayoutDescriptor::RowMajor).with_element_type(ElementType::Float8E4M3);
    let survey = match plan(&source, &target).expect("planning succeeds") {
        Planned::NeedsSurvey(s) => s,
        Planned::Ready(_) => panic!("a target without an infinity must be surveyed"),
    };
    let buffers = [values, indices];
    let borrowed: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
    let error = survey
        .survey(&[&borrowed])
        .expect_err("an infinity has nothing to become");
    // The refusal names the logical coordinate, which is what a caller can look up — not
    // the entry's position in a buffer only the layout knows the shape of.
    match error {
        Error::NonFiniteNotRepresentable { found, index } => {
            assert_eq!(found, "an infinity");
            assert_eq!(index, vec![1, 1]);
        }
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn the_same_cast_passes_its_survey_when_the_values_fit() {
    let values = f32s(&[1.0, -2.0]);
    let indices = u64s(&[0, 0, 1, 1]);
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![2, 2],
        LayoutDescriptor::Coo(CooLayout::new(2, true)),
        &[&values, &indices],
    );
    let target =
        Target::layout(LayoutDescriptor::RowMajor).with_element_type(ElementType::Float8E4M3);
    let survey = match plan(&source, &target).expect("planning succeeds") {
        Planned::NeedsSurvey(s) => s,
        Planned::Ready(_) => panic!("a target without an infinity must be surveyed"),
    };
    let buffers = vec![values, indices];
    let borrowed: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
    let r = survey.survey(&[&borrowed]).expect("the values fit");
    let out = convert(&r, &buffers);
    // float8_e4m3: 1.0 is 0x38, -2.0 is 0xC0, +0.0 is 0x00.
    assert_eq!(out, vec![0x38, 0x00, 0x00, 0xC0]);
}

#[test]
fn an_integer_cast_is_gated_on_the_stored_values_range() {
    let values: Vec<u8> = [1i32, 300].iter().flat_map(|v| v.to_le_bytes()).collect();
    let indices = u64s(&[0, 0, 1, 1]);
    let source = sparse_descriptor(
        ElementType::Int32,
        vec![2, 2],
        LayoutDescriptor::Coo(CooLayout::new(2, true)),
        &[&values, &indices],
    );
    let target = Target::layout(LayoutDescriptor::RowMajor).with_element_type(ElementType::Int8);
    let survey = match plan(&source, &target).expect("planning succeeds") {
        Planned::NeedsSurvey(s) => s,
        Planned::Ready(_) => panic!("a narrowing integer cast must be surveyed"),
    };
    let buffers = [values, indices];
    let borrowed: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
    match survey
        .survey(&[&borrowed])
        .expect_err("300 does not fit int8")
    {
        Error::IntegerOutOfRange { value, index } => {
            assert_eq!(value, 300);
            assert_eq!(index, vec![1, 1]);
        }
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn a_packed_element_type_materialises_into_a_packed_destination() {
    // `int4`: two elements to a byte, so the fill and the scatter both address bits. The
    // source's `values` buffer is packed too — three entries in two bytes.
    let values = vec![0x21, 0x03]; // entries 1, 2, 3 — the fourth nibble is tail padding
    let indices = u64s(&[0, 1, 1, 0, 1, 2]);
    let source = sparse_descriptor(
        ElementType::Int4,
        vec![2, 3],
        LayoutDescriptor::Coo(CooLayout::new(3, true)),
        &[&values, &indices],
    );
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    assert_eq!(r.destinations(0)[0].byte_size, 3, "6 int4 elements");
    let out = convert(&r, &[values, indices]);
    // Row-major [2, 3]: [0,1] = 1 at nibble 1, [1,0] = 2 at nibble 3, [1,2] = 3 at
    // nibble 5 — each the *high* nibble of its byte, packing being LSB-first. Every other
    // nibble is zero, the unused tail of the last byte included.
    assert_eq!(out, vec![0x10, 0x20, 0x30]);
}

// ── Composition: layouts and placement ────────────────────────────────────────

#[test]
fn a_tiled_destination_keeps_the_padding_the_caller_allocated() {
    // A 3×4 tensor in 2×3 tiles: the tile grid is 2×2, so the destination holds 24
    // elements for a 12-element tensor. The 12 padding elements belong to no index, and
    // `tiled.md § Boundary Padding` forbids a reader from addressing them — so the run
    // leaves them exactly as they were.
    let values = f32s(&[7.0]);
    let indices = u64s(&[2, 3]);
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![3, 4],
        LayoutDescriptor::Coo(CooLayout::new(1, true)),
        &[&values, &indices],
    );
    let tiled = LayoutDescriptor::Tiled(Box::new(
        TiledLayout::new(vec![2, 3], 0x01, 0x01, None, None, None).unwrap(),
    ));
    let r = ready(&source, &Target::layout(tiled));
    assert_eq!(
        r.destinations(0)[0].byte_size,
        96,
        "2 × 2 tiles of 6 float32"
    );
    let out = convert(&r, &[values, indices]);
    let floats = read_f32s(&out);
    // Element [2, 3] lives in tile [1, 1], at intra-tile index [0, 0]: tile 3 of 4, so
    // element 18 of 24.
    assert_eq!(floats[18], 7.0);
    let poisoned = f32::from_le_bytes([0xFF; 4]);
    let padding: Vec<usize> = (0..24)
        .filter(|&i| floats[i].is_nan() && floats[i].to_bits() == poisoned.to_bits())
        .collect();
    // Tile [0, 1] holds columns 3..6 of rows 0..2, of which only column 3 exists: 4 of its
    // 6 elements are padding. Tile [1, 0] holds rows 2..4, of which only row 2 exists: 3
    // of 6. Tile [1, 1] keeps 1 element of 6. Twelve in all.
    assert_eq!(padding.len(), 12, "the padding is untouched");
}

#[test]
fn a_morton_destination_addresses_by_the_curve() {
    let values = f32s(&[1.0, 2.0]);
    let indices = u64s(&[0, 1, 1, 0]);
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![2, 2],
        LayoutDescriptor::Coo(CooLayout::new(2, true)),
        &[&values, &indices],
    );
    let morton = LayoutDescriptor::Morton(MortonLayout::new(vec![1, 1]).unwrap());
    let r = ready(&source, &Target::layout(morton));
    let out = read_f32s(&convert(&r, &[values, indices]));
    // Morton gives dimension `d` the code bits `b × rank + d`, so dimension 1 owns the
    // *low* bit of a rank-2 code: [0, 1] has code 0b10 = 2 and [1, 0] has code 0b01 = 1.
    assert_eq!(out, vec![0.0, 2.0, 1.0, 0.0]);
}

#[test]
fn a_negative_stride_reverses_an_axis() {
    let values = f32s(&[5.0]);
    let indices = u64s(&[0, 0]);
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![2, 2],
        LayoutDescriptor::Coo(CooLayout::new(1, true)),
        &[&values, &indices],
    );
    let reversed = LayoutDescriptor::Strided(StridedLayout::new(vec![-2, 1]));
    let r = ready(&source, &Target::layout(reversed));
    // Element [0, 0] is the *highest* address of a reversed first axis, so the tensor's
    // own `byte_offset` is two elements in.
    assert_eq!(r.outputs()[0].byte_offset, 8);
    let out = read_f32s(&convert(&r, &[values, indices]));
    assert_eq!(out, vec![0.0, 0.0, 5.0, 0.0]);
}

#[test]
fn a_requested_placement_is_honoured_and_its_slack_left_alone() {
    let (source, buffers) = coo_4x4();
    let r = ready(
        &source,
        &Target::layout(LayoutDescriptor::RowMajor)
            .with_byte_offset(8)
            .with_alignment(128),
    );
    assert_eq!(r.destinations(0)[0].byte_size, 72, "8 bytes of slack + 64");
    assert_eq!(r.destinations(0)[0].alignment, 128);
    assert_eq!(r.outputs()[0].byte_offset, 8);
    let out = convert(&r, &buffers);
    assert_eq!(
        &out[..8],
        &[0xFF; 8],
        "the slack below the tensor is not ours"
    );
    let floats = read_f32s(&out[8..]);
    assert_eq!(floats[1], 1.5);
    assert_eq!(floats[0], 0.0);
}

// ── Statistics ────────────────────────────────────────────────────────────────

#[test]
fn an_exact_materialisation_carries_the_statistics_section() {
    // Every statistic is a property of the logical values, which a materialisation
    // reproduces index for index: the statistics `nnz` counts non-zero logical values, and
    // the implicit zeros were never among them.
    let values = f32s(&[1.5, -0.5, 2.0]);
    let indices = u64s(&[0, 1, 2, 0, 3, 3]);
    let handles = vec![
        BufferHandle::new(
            values.len() as u64,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap(),
        BufferHandle::new(
            indices.len() as u64,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap(),
    ];
    let statistics = Statistics {
        computed_mask: StatisticsMask(StatisticsMask::NNZ_VALID),
        nnz: 3,
        sparsity_ratio: 0.0,
        value_min: -0.5,
        value_max: 2.0,
        value_abs_max: 2.0,
        value_mean: 0.0,
        value_stddev: 0.0,
        nm_n: 0,
        nm_m: 0,
        has_nan: false,
        has_inf: false,
    };
    let source = TensorDescriptor::new(
        1,
        0,
        ElementType::Float32,
        Shape::new(vec![4, 4]).unwrap(),
        0,
        LayoutDescriptor::Coo(CooLayout::new(3, true)),
        handles,
        None,
        None,
        Some(statistics),
        None,
    )
    .unwrap();
    let exact = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    let carried = exact.outputs()[0]
        .statistics
        .as_ref()
        .expect("an exact plan carries the section");
    assert_eq!(carried.nnz, 3);

    // A narrowing cast declares a loss, and `metadata.md` has no encoding for
    // "approximately": the section is dropped rather than carried as a bound.
    let lossy = ready(
        &source,
        &Target::layout(LayoutDescriptor::RowMajor).with_element_type(ElementType::Float16),
    );
    assert!(lossy.outputs()[0].statistics.is_none());
}

// ── The partition ─────────────────────────────────────────────────────────────

#[test]
fn a_materialisation_is_one_work_item() {
    let (source, buffers) = coo_4x4();
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    assert_eq!(r.work_item_count(), 1);
    // An empty range writes nothing, which is what `run_range` promises of every
    // partition — including one that a caller drives item by item.
    let borrowed: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
    let mut out = AlignedDestination::for_destination(r.destinations(0)[0]).unwrap();
    out.as_mut_slice().fill(0xFF);
    let report = r
        .run_range(&[&borrowed], &mut [&mut [out.as_mut_slice()]], 0..0)
        .expect("an empty range is not an error");
    assert_eq!(report.elements_written(), 0);
    assert_eq!(out.as_slice(), &[0xFF; 64]);
}

// ── A source that does not conform to its own layout ──────────────────────────

#[test]
fn a_coordinate_outside_the_shape_is_refused() {
    // The check every address of a materialisation rests on: the coordinate comes from the
    // data, so this is what keeps the write inside the tensor.
    let values = f32s(&[1.0]);
    let indices = u64s(&[0, 4]);
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![2, 2],
        LayoutDescriptor::Coo(CooLayout::new(1, true)),
        &[&values, &indices],
    );
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    match run_error(&r, &[values, indices]) {
        Error::SparseCoordinateOutOfBounds {
            entry,
            dim,
            coordinate,
            extent,
        } => {
            assert_eq!((entry, dim, coordinate, extent), (0, 1, 4, 2));
        }
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn a_duplicate_coordinate_in_a_sorted_coo_is_refused() {
    // `coo.md` constraint 2 forbids duplicates, and constraint 3 makes a sorted list
    // *strictly* increasing — so in a sorted list the duplicate is the tie.
    let values = f32s(&[1.0, 2.0]);
    let indices = u64s(&[1, 1, 1, 1]);
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![2, 2],
        LayoutDescriptor::Coo(CooLayout::new(2, true)),
        &[&values, &indices],
    );
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    assert!(matches!(
        run_error(&r, &[values, indices]),
        Error::DuplicateSparseCoordinate { entry: 1 }
    ));
}

#[test]
fn a_coo_claiming_an_order_it_does_not_have_is_refused() {
    let values = f32s(&[1.0, 2.0]);
    let indices = u64s(&[1, 1, 0, 0]);
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![2, 2],
        LayoutDescriptor::Coo(CooLayout::new(2, true)),
        &[&values, &indices],
    );
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    assert!(matches!(
        run_error(&r, &[values, indices]),
        Error::SparseEntriesOutOfOrder { entry: 1 }
    ));
}

#[test]
fn a_duplicate_in_an_unsorted_coo_is_refused_too() {
    // ADR-044 § 13 puts a duplicated COO coordinate in the *invalid data* family — what a
    // run raises rather than producing garbage — and `coo.md` constraint 2 forbids one
    // whatever the ordering. An unsorted list cannot reveal a repeat by comparison with its
    // neighbour, so the enumeration pays for a pass that can: the duplicates below are
    // **not adjacent** in storage order, which is the case an adjacency check would miss.
    let values = f32s(&[1.0, 2.0, 3.0]);
    let indices = u64s(&[1, 1, 0, 0, 1, 1]);
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![2, 2],
        LayoutDescriptor::Coo(CooLayout::new(3, false)),
        &[&values, &indices],
    );
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    assert!(
        matches!(
            run_error(&r, &[values, indices]),
            // The later of the two in storage order.
            Error::DuplicateSparseCoordinate { entry: 2 }
        ),
        "a non-adjacent duplicate in an unsorted list must be refused"
    );
}

#[test]
fn a_duplicate_is_refused_whatever_the_values_at_it() {
    // Equal values make the ambiguity invisible in the output, and a stored zero makes it
    // invisible to a numerical comparison. Neither is a reason to accept the input: the
    // descriptor says two entries, and two entries at one coordinate have no defined
    // logical value between them.
    for (pair, name) in [
        ([1.5f32, 1.5], "identical values"),
        ([0.0, 0.0], "two stored zeros"),
        ([0.0, -0.0], "a positive and a negative zero"),
    ] {
        let values = f32s(&pair);
        let indices = u64s(&[1, 0, 1, 0]);
        let source = sparse_descriptor(
            ElementType::Float32,
            vec![2, 2],
            LayoutDescriptor::Coo(CooLayout::new(2, false)),
            &[&values, &indices],
        );
        let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
        assert!(
            matches!(
                run_error(&r, &[values, indices]),
                Error::DuplicateSparseCoordinate { entry: 1 }
            ),
            "{name}"
        );
    }
}

#[test]
fn a_valid_unsorted_coo_still_converts() {
    // The detection must not cost a conforming list its conversion — including the
    // single-entry and two-distinct-entry cases either side of the scratch allocation's
    // threshold.
    for nnz in [1u64, 2, 3] {
        let all = [(0u64, 0u64, 7.0f32), (1, 1, 8.0), (0, 1, 9.0)];
        let entries = &all[..nnz as usize];
        let values = f32s(&entries.iter().map(|e| e.2).collect::<Vec<_>>());
        let indices = u64s(&entries.iter().flat_map(|e| [e.0, e.1]).collect::<Vec<_>>());
        let source = sparse_descriptor(
            ElementType::Float32,
            vec![2, 2],
            LayoutDescriptor::Coo(CooLayout::new(nnz, false)),
            &[&values, &indices],
        );
        let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
        let out = read_f32s(&convert(&r, &[values, indices]));
        let mut expected = vec![0.0f32; 4];
        for (row, column, value) in entries {
            expected[(row * 2 + column) as usize] = *value;
        }
        assert_eq!(out, expected, "nnz = {nnz}");
    }
}

#[test]
fn a_duplicate_is_refused_on_the_survey_path_too() {
    // A gated cast surveys the stored values, and that survey walks the same enumeration:
    // a structural defect is refused there rather than being discovered later by the run.
    let values = f32s(&[1.0, 2.0]);
    let indices = u64s(&[1, 1, 1, 1]);
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![2, 2],
        LayoutDescriptor::Coo(CooLayout::new(2, false)),
        &[&values, &indices],
    );
    let target =
        Target::layout(LayoutDescriptor::RowMajor).with_element_type(ElementType::Float8E4M3);
    let Planned::NeedsSurvey(survey) = plan(&source, &target).expect("planning succeeds") else {
        panic!("a target without an infinity is surveyed")
    };
    let buffers = [values, indices];
    let borrowed: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
    assert!(matches!(
        survey
            .survey(&[&borrowed])
            .expect_err("the structure is invalid"),
        Error::DuplicateSparseCoordinate { entry: 1 }
    ));
}

#[test]
fn a_duplicate_column_within_a_csr_row_is_refused() {
    let values = f32s(&[1.0, 2.0]);
    let columns = u64s(&[1, 1]);
    let row_ptr = u64s(&[0, 2, 2]);
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![2, 2],
        LayoutDescriptor::Csr(CsrLayout::new(2)),
        &[&values, &columns, &row_ptr],
    );
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    assert!(matches!(
        run_error(&r, &[values, columns, row_ptr]),
        Error::DuplicateSparseCoordinate { entry: 1 }
    ));
}

#[test]
fn a_pointer_array_that_does_not_start_at_zero_is_refused() {
    let values = f32s(&[1.0]);
    let columns = u64s(&[0]);
    let row_ptr = u64s(&[1, 1, 1]);
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![2, 2],
        LayoutDescriptor::Csr(CsrLayout::new(1)),
        &[&values, &columns, &row_ptr],
    );
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    let message = run_error(&r, &[values, columns, row_ptr]).to_string();
    assert!(message.contains("must start at 0"), "{message}");
}

#[test]
fn a_pointer_array_that_falls_is_refused() {
    let values = f32s(&[1.0, 2.0]);
    let columns = u64s(&[0, 1]);
    let row_ptr = u64s(&[0, 2, 1]);
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![2, 2],
        LayoutDescriptor::Csr(CsrLayout::new(2)),
        &[&values, &columns, &row_ptr],
    );
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    let message = run_error(&r, &[values, columns, row_ptr]).to_string();
    assert!(message.contains("non-decreasing"), "{message}");
}

#[test]
fn a_pointer_array_that_ends_short_of_the_stored_count_is_refused() {
    // `row_ptr[nrows]` MUST be `nnz`: a pointer array ending at 1 leaves the second stored
    // entry addressed by nothing, which is a descriptor that contradicts itself rather
    // than a tensor with a missing value.
    let values = f32s(&[1.0, 2.0]);
    let columns = u64s(&[0, 1]);
    let row_ptr = u64s(&[0, 1, 1]);
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![2, 2],
        LayoutDescriptor::Csr(CsrLayout::new(2)),
        &[&values, &columns, &row_ptr],
    );
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    let message = run_error(&r, &[values, columns, row_ptr]).to_string();
    assert!(message.contains("ends at 1"), "{message}");
}

#[test]
fn a_csf_tree_reaching_fewer_leaves_than_nnz_is_refused() {
    let (_, mut buffers) = csf_rank3();
    // pos_2 now stops at 3, so one of the four values is reached by no leaf.
    buffers[5] = u64s(&[0, 1, 2, 3]);
    let borrowed: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![2, 3, 4],
        LayoutDescriptor::Csf(CsfLayout::new(4, vec![0, 1, 2])),
        &borrowed,
    );
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    let message = run_error(&r, &buffers).to_string();
    assert!(message.contains("reaches 3 leaves"), "{message}");
}

// ── Buffers too small for what the descriptor declares ────────────────────────

#[test]
fn a_values_buffer_too_small_for_the_stored_count_is_refused_at_plan_time() {
    // Before a byte is read: `nnz` and the element type fix the values buffer's size, and
    // `coo.md § Buffer Size` is what fixes it.
    let values = f32s(&[1.0, 2.0]);
    let indices = u64s(&[0, 0, 0, 1, 1, 0, 1, 1]);
    let source = nonconforming(
        ElementType::Float32,
        vec![2, 2],
        LayoutDescriptor::Coo(CooLayout::new(4, true)),
        &[&values, &indices],
    );
    match plan_error(&source, &Target::layout(LayoutDescriptor::RowMajor)) {
        Error::SourceBufferTooSmall {
            buffer,
            needed,
            declared,
            ..
        } => assert_eq!((buffer, needed, declared), (0, 16, 8)),
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn a_coo_index_buffer_too_small_for_the_stored_count_is_refused_at_plan_time() {
    let values = f32s(&[1.0, 2.0]);
    let indices = u64s(&[0, 0, 1]);
    let source = nonconforming(
        ElementType::Float32,
        vec![2, 2],
        LayoutDescriptor::Coo(CooLayout::new(2, true)),
        &[&values, &indices],
    );
    match plan_error(&source, &Target::layout(LayoutDescriptor::RowMajor)) {
        Error::SourceBufferTooSmall {
            buffer,
            needed,
            declared,
            ..
        } => assert_eq!((buffer, needed, declared), (1, 32, 24)),
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn a_csf_interior_pointer_buffer_too_short_is_refused_as_it_is_read() {
    // The one family of buffers no plan can size: `pos_1`'s length is `n_0 + 1`, and `n_0`
    // lives in `pos_0` — data, not a descriptor field. So the bound is per read, and the
    // refusal arrives during the run rather than before it.
    let values = f32s(&[1.0, 2.0]);
    let buffers = vec![
        values,
        u64s(&[0, 2]),    // pos_0: two level-0 nodes
        u64s(&[0, 1]),    // crd_0
        u64s(&[0, 1]),    // pos_1: one entry short — node 1 has no end pointer
        u64s(&[0, 1]),    // crd_1
        u64s(&[0, 1, 2]), // pos_2
        u64s(&[0, 1]),    // crd_2
    ];
    let borrowed: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![2, 3, 4],
        LayoutDescriptor::Csf(CsfLayout::new(2, vec![0, 1, 2])),
        &borrowed,
    );
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    match run_error(&r, &buffers) {
        Error::SourceBufferTooSmall {
            buffer,
            needed,
            declared,
            ..
        } => assert_eq!((buffer, needed, declared), (3, 24, 16)),
        other => panic!("unexpected error: {other}"),
    }
}

// ── Refusals this version makes by decision ───────────────────────────────────

#[test]
fn a_sparse_destination_is_refused() {
    let (source, _) = coo_4x4();
    let message = plan_error(
        &source,
        &Target::layout(LayoutDescriptor::Csr(CsrLayout::new(3))),
    )
    .to_string();
    assert!(
        message.contains("sizes its buffers from the data"),
        "{message}"
    );
}

#[test]
fn a_broadcast_destination_is_refused() {
    let (source, _) = coo_4x4();
    let broadcast = LayoutDescriptor::Strided(StridedLayout::new(vec![0, 1]));
    let message = plan_error(&source, &Target::layout(broadcast)).to_string();
    assert!(message.contains("broadcast"), "{message}");
}

#[test]
fn an_aliasing_destination_is_refused() {
    // Two coordinates addressing one element: the invariant both engines rest on, and the
    // sparse path reaches the same refusal as the dense one.
    let (source, _) = coo_4x4();
    let aliasing = LayoutDescriptor::Strided(StridedLayout::new(vec![1, 1]));
    assert!(matches!(
        plan_error(&source, &Target::layout(aliasing)),
        Error::AliasingTarget { .. }
    ));
}

#[test]
fn a_quantized_sparse_source_is_refused() {
    use hurray_core::{PerTensorAffine, QuantizationDescriptor};

    let values = vec![1u8, 2, 3];
    let indices = u64s(&[0, 0, 0, 1, 1, 0]);
    let handles = vec![
        BufferHandle::new(
            3,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap(),
        BufferHandle::new(
            48,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap(),
    ];
    let scheme = QuantizationDescriptor::PerTensorAffine(PerTensorAffine::new(0.5, 0).unwrap());
    let source = TensorDescriptor::new(
        1,
        0,
        ElementType::Uint8,
        Shape::new(vec![2, 2]).unwrap(),
        0,
        LayoutDescriptor::Coo(CooLayout::new(3, true)),
        handles,
        Some(scheme.encode_to_vec()),
        None,
        None,
        None,
    )
    .unwrap();
    let _ = (values, indices);
    let target = Target::layout(LayoutDescriptor::RowMajor).with_element_type(ElementType::Float32);
    let message = plan_error(&source, &target).to_string();
    assert!(
        message.contains("selected by the logical coordinate"),
        "{message}"
    );
}

#[test]
fn a_non_host_buffer_is_refused() {
    let values = f32s(&[1.0]);
    let indices = u64s(&[0, 0]);
    let handles = vec![
        BufferHandle::new(
            4,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap(),
        BufferHandle::new(
            16,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cuda,
            SyncMode::ProducerSynced,
        )
        .unwrap(),
    ];
    let source = TensorDescriptor::new(
        1,
        0,
        ElementType::Float32,
        Shape::new(vec![2, 2]).unwrap(),
        0,
        LayoutDescriptor::Coo(CooLayout::new(1, true)),
        handles,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    let _ = (values, indices);
    // The index buffer, not the values buffer: every buffer a sparse conversion reads has
    // to be host memory, and the index structures are read by the host whatever the data.
    assert!(matches!(
        plan_error(&source, &Target::layout(LayoutDescriptor::RowMajor)),
        Error::NonHostBuffer { buffer: 1, .. }
    ));
}

#[test]
fn an_extension_typed_sparse_source_is_refused() {
    // ADR-044 § 14g permits an extension type to be *moved*, and a materialisation is
    // more than a move: it writes the zero an unstored coordinate denotes, and
    // `memory-layout.md` states that value for integers, floats and complex numbers only.
    // Nothing here knows a private type's zero, so the conversion is refused rather than
    // guessed at.
    let ext = ExtensionTypeDescriptor::new(16, 1, false, true, 0, 0, 0, 0, false, false)
        .expect("a 16-bit extension type");
    let values = vec![0u8; 2];
    let indices = u64s(&[0, 0]);
    let handles = vec![
        BufferHandle::new(
            2,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap(),
        BufferHandle::new(
            16,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap(),
    ];
    let source = TensorDescriptor::new(
        1,
        0,
        ElementType::Extension(0xF0),
        Shape::new(vec![2, 2]).unwrap(),
        0,
        LayoutDescriptor::Coo(CooLayout::new(1, true)),
        handles,
        None,
        None,
        None,
        Some(ext),
    )
    .unwrap();
    let _ = (values, indices);
    let message = plan_error(&source, &Target::layout(LayoutDescriptor::RowMajor)).to_string();
    assert!(
        message.contains("only its owner can interpret"),
        "{message}"
    );
}

#[test]
fn a_hilbert_destination_addresses_by_the_curve() {
    let values = f32s(&[1.0, 2.0]);
    let indices = u64s(&[0, 1, 1, 1]);
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![2, 2],
        LayoutDescriptor::Coo(CooLayout::new(2, true)),
        &[&values, &indices],
    );
    let hilbert = LayoutDescriptor::Hilbert(HilbertLayout::new(1, 2).unwrap());
    let r = ready(&source, &Target::layout(hilbert));
    let out = read_f32s(&convert(&r, &[values, indices]));
    // The order-1 curve in two dimensions visits [0,0], [0,1], [1,1], [1,0].
    assert_eq!(out, vec![0.0, 1.0, 2.0, 0.0]);
}

#[test]
#[cfg(feature = "rayon")]
fn the_parallel_path_produces_the_same_bytes() {
    // One work item, so `run_parallel` has nothing to fan out — and it must still write
    // the whole tensor rather than taking the empty-range branch.
    let (source, buffers) = csr_4x5();
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    let serial = convert(&r, &buffers);
    let borrowed: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
    let mut out = AlignedDestination::for_destination(r.destinations(0)[0]).unwrap();
    out.as_mut_slice().fill(0xFF);
    r.run_parallel(&[&borrowed], &mut [&mut [out.as_mut_slice()]])
        .expect("the parallel run succeeds");
    assert_eq!(out.as_slice(), &serial[..]);
}

#[test]
fn an_item_range_beyond_the_partition_writes_nothing() {
    // `run_range`'s contract for every engine: a range outside the partition is an empty
    // run rather than an error — and a materialisation being a single item, a caller
    // driving items one at a time must not get the whole conversion again at item 1.
    let (source, buffers) = coo_4x4();
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    let borrowed: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
    let mut out = AlignedDestination::for_destination(r.destinations(0)[0]).unwrap();
    out.as_mut_slice().fill(0xFF);
    let report = r
        .run_range(&[&borrowed], &mut [&mut [out.as_mut_slice()]], 1..2)
        .expect("a range beyond the partition is not an error");
    assert_eq!(report.elements_written(), 0);
    assert_eq!(out.as_slice(), &[0xFF; 64], "nothing was written");
}

#[test]
fn a_packed_source_widens_into_a_whole_byte_destination() {
    // The two sides address in different units — bits for the `int4` values buffer, bytes
    // for the `int32` destination — which is the case a single-width engine would get
    // wrong. `int4` → `int32` is exact in every direction, so no survey arises.
    let values = vec![0x71]; // nibble 0 = 1, nibble 1 = 7
    let indices = u64s(&[0, 2]);
    let source = sparse_descriptor(
        ElementType::Int4,
        vec![3],
        LayoutDescriptor::Coo(CooLayout::new(2, true)),
        &[&values, &indices],
    );
    let r = ready(
        &source,
        &Target::layout(LayoutDescriptor::RowMajor).with_element_type(ElementType::Int32),
    );
    assert_eq!(r.destinations(0)[0].byte_size, 12);
    let out = convert(&r, &[values, indices]);
    let ints: Vec<i32> = out
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(
        ints,
        vec![1, 0, 7],
        "a rank-1 COO, and the middle element is zero"
    );
}

#[test]
fn a_complex_entry_carries_both_components() {
    // `(+0.0, +0.0)` is what an unstored coordinate denotes for a complex element type,
    // and a stored entry is two components rather than one.
    let values: Vec<u8> = [1.5f32, -2.5]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let indices = u64s(&[1, 0]);
    let source = sparse_descriptor(
        ElementType::Complex64,
        vec![2, 2],
        LayoutDescriptor::Coo(CooLayout::new(1, true)),
        &[&values, &indices],
    );
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    assert_eq!(r.destinations(0)[0].byte_size, 32, "4 complex64 elements");
    let out = read_f32s(&convert(&r, &[values, indices]));
    // Element [1, 0] is the third of four: its two components are at floats 4 and 5.
    assert_eq!(out, vec![0.0, 0.0, 0.0, 0.0, 1.5, -2.5, 0.0, 0.0]);
}

// ── One tensor, three index structures ────────────────────────────────────────

#[test]
fn coo_csr_and_csc_of_one_tensor_materialise_identically() {
    // Three enumerators checked against each other rather than against a restatement of
    // one of them: the same 6×7 tensor written three ways must produce the same bytes,
    // and a defect in any one of the three shows up as a disagreement.
    let dense: Vec<f32> = (0..42)
        .map(|i| if i % 5 == 0 { (i + 1) as f32 } else { 0.0 })
        .collect();
    let entries: Vec<(u64, u64, f32)> = dense
        .iter()
        .enumerate()
        .filter(|(_, &v)| v != 0.0)
        .map(|(i, &v)| ((i / 7) as u64, (i % 7) as u64, v))
        .collect();
    let nnz = entries.len() as u64;

    // COO, in row-major (lexicographic) order.
    let coo_values = f32s(&entries.iter().map(|e| e.2).collect::<Vec<_>>());
    let coo_indices = u64s(&entries.iter().flat_map(|e| [e.0, e.1]).collect::<Vec<_>>());
    let coo = sparse_descriptor(
        ElementType::Float32,
        vec![6, 7],
        LayoutDescriptor::Coo(CooLayout::new(nnz, true)),
        &[&coo_values, &coo_indices],
    );

    // CSR: the same order, with a row pointer.
    let mut row_ptr = vec![0u64];
    for row in 0..6 {
        let count = entries.iter().filter(|e| e.0 == row).count() as u64;
        row_ptr.push(row_ptr[row as usize] + count);
    }
    let csr_columns = u64s(&entries.iter().map(|e| e.1).collect::<Vec<_>>());
    let csr_row_ptr = u64s(&row_ptr);
    let csr = sparse_descriptor(
        ElementType::Float32,
        vec![6, 7],
        LayoutDescriptor::Csr(CsrLayout::new(nnz)),
        &[&coo_values, &csr_columns, &csr_row_ptr],
    );

    // CSC: column-major order, with a column pointer.
    let mut by_column = entries.clone();
    by_column.sort_by_key(|e| (e.1, e.0));
    let mut col_ptr = vec![0u64];
    for column in 0..7 {
        let count = entries.iter().filter(|e| e.1 == column).count() as u64;
        col_ptr.push(col_ptr[column as usize] + count);
    }
    let csc_values = f32s(&by_column.iter().map(|e| e.2).collect::<Vec<_>>());
    let csc_rows = u64s(&by_column.iter().map(|e| e.0).collect::<Vec<_>>());
    let csc_col_ptr = u64s(&col_ptr);
    let csc = sparse_descriptor(
        ElementType::Float32,
        vec![6, 7],
        LayoutDescriptor::Csc(CscLayout::new(nnz)),
        &[&csc_values, &csc_rows, &csc_col_ptr],
    );

    let target = Target::layout(LayoutDescriptor::RowMajor);
    let from_coo = convert(&ready(&coo, &target), &[coo_values.clone(), coo_indices]);
    let from_csr = convert(
        &ready(&csr, &target),
        &[coo_values, csr_columns, csr_row_ptr],
    );
    let from_csc = convert(&ready(&csc, &target), &[csc_values, csc_rows, csc_col_ptr]);
    assert_eq!(
        read_f32s(&from_coo),
        dense,
        "COO against the tensor it encodes"
    );
    assert_eq!(from_csr, from_coo, "CSR against COO");
    assert_eq!(from_csc, from_coo, "CSC against COO");
}

// ── Validating without writing ────────────────────────────────────────────────

#[test]
fn structural_validation_runs_without_a_destination() {
    // ADR-044 § 13's separate call: a caller that needs all-or-nothing validates first and
    // allocates nothing until it has passed.
    let (source, buffers) = csr_4x5();
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    let borrowed: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
    r.validate_data(&[&borrowed]).expect("a conforming source");

    // The same call refuses a malformed one, with the refusal the run would have raised —
    // and no destination was passed, so nothing could have been written.
    let (source, mut broken) = csr_4x5();
    broken[1] = u64s(&[0, 3, 2, 1, 9]); // column 9 of a 5-column matrix
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    let borrowed: Vec<&[u8]> = broken.iter().map(|b| b.as_slice()).collect();
    assert!(matches!(
        r.validate_data(&[&borrowed])
            .expect_err("column 9 is out of bounds"),
        Error::SparseCoordinateOutOfBounds {
            entry: 4,
            dim: 1,
            coordinate: 9,
            extent: 5,
        }
    ));
}

#[test]
fn a_dense_conversion_has_no_data_to_validate() {
    // A no-op that succeeds, not a refusal: the dense engine's questions about the data are
    // surveys, and `Planned::NeedsSurvey` is what makes a caller answer them.
    let data: Vec<u8> = (0u8..12).collect();
    let handle = BufferHandle::new(
        12,
        MIN_BUFFER_ALIGNMENT,
        DeviceTag::Cpu,
        SyncMode::ProducerSynced,
    )
    .unwrap();
    let source = TensorDescriptor::new(
        1,
        0,
        ElementType::Uint8,
        Shape::new(vec![3, 4]).unwrap(),
        0,
        LayoutDescriptor::RowMajor,
        vec![handle],
        None,
        None,
        None,
        None,
    )
    .unwrap();
    let r = ready(&source, &Target::layout(LayoutDescriptor::ColMajor));
    r.validate_data(&[&[&data]]).expect("nothing to validate");
}

#[test]
fn a_repaired_input_reruns_on_the_same_plan_and_destination() {
    // ADR-044 § 13: after a failed run the destination's contents are unspecified, but the
    // plan stays valid and the allocation stays usable — the caller repairs its input and
    // runs again, without re-planning and without reallocating.
    let (source, mut buffers) = coo_4x4();
    let good = buffers[1].clone();
    buffers[1] = u64s(&[0, 1, 2, 0, 3, 9]); // the third entry claims column 9
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    let mut out = AlignedDestination::for_destination(r.destinations(0)[0]).unwrap();
    out.as_mut_slice().fill(0xFF);

    let borrowed: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
    assert!(r
        .run(&[&borrowed], &mut [&mut [out.as_mut_slice()]])
        .is_err());

    // Repair the index buffer — same length, so the plan's expectations are unchanged —
    // and run the *same* plan into the *same* destination.
    buffers[1] = good;
    let borrowed: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
    r.run(&[&borrowed], &mut [&mut [out.as_mut_slice()]])
        .expect("the plan is still valid");

    // Byte-identical to a conversion that never failed: the fill overwrites whatever the
    // failed run left, every element being written before any entry is scattered.
    let (fresh, fresh_buffers) = coo_4x4();
    let fresh = ready(&fresh, &Target::layout(LayoutDescriptor::RowMajor));
    assert_eq!(out.as_slice(), &convert(&fresh, &fresh_buffers)[..]);
}

// ── Findings from the independent review of this pass ─────────────────────────

/// H351-01: `float8_e8m0` has no zero. Its value is `2^(bits - 127)` over `[0x01, 0xFE]`
/// and both `0x00` and `0xFF` are reserved patterns that `element-types.md § Float8
/// Variants` forbids as data — so filling an unstored coordinate with a zero byte would
/// produce a tensor a conforming reader MUST reject. A same-type conversion is a `Move`,
/// which reaches no cast refusal, so the check has to be the materialisation's own.
#[test]
fn a_scale_typed_sparse_tensor_is_refused_because_it_has_no_zero() {
    for (nnz, values, name) in [
        (
            1u64,
            vec![0x7Fu8],
            "one stored entry and one unstored coordinate",
        ),
        (0, Vec::new(), "no stored entries at all"),
    ] {
        let indices = u64s(&[0][..nnz as usize]);
        let source = sparse_descriptor(
            ElementType::Float8E8M0,
            vec![2],
            LayoutDescriptor::Coo(CooLayout::new(nnz, true)),
            &[&values, &indices],
        );
        let message = plan_error(&source, &Target::layout(LayoutDescriptor::RowMajor)).to_string();
        assert!(
            message.contains("0x00 and 0xFF are reserved"),
            "{name}: {message}"
        );
    }
}

#[test]
fn a_dense_scale_typed_tensor_still_moves_between_layouts() {
    // The refusal above is the materialisation's, not the type's: a dense conversion writes
    // no value its source did not hold, so every encoding moves unchanged.
    let data: Vec<u8> = vec![0x7F, 0x80, 0x01, 0xFE, 0x7E, 0x02];
    let handle = BufferHandle::new(
        6,
        MIN_BUFFER_ALIGNMENT,
        DeviceTag::Cpu,
        SyncMode::ProducerSynced,
    )
    .unwrap();
    let source = TensorDescriptor::new(
        1,
        0,
        ElementType::Float8E8M0,
        Shape::new(vec![2, 3]).unwrap(),
        0,
        LayoutDescriptor::RowMajor,
        vec![handle],
        None,
        None,
        None,
        None,
    )
    .unwrap();
    let r = ready(&source, &Target::layout(LayoutDescriptor::ColMajor));
    let mut out = AlignedDestination::for_destination(r.destinations(0)[0]).unwrap();
    r.run(&[&[&data]], &mut [&mut [out.as_mut_slice()]])
        .expect("a move needs no zero");
    assert_eq!(out.as_slice(), &[0x7F, 0xFE, 0x80, 0x7E, 0x01, 0x02]);
}

/// One layout's all-empty buffer table: the layout, its handles, its bytes, and the shape
/// it describes. A named struct rather than a tuple, which at four fields is where a tuple
/// stops documenting itself.
struct EmptyCase(LayoutDescriptor, Vec<BufferHandle>, Vec<Vec<u8>>, Vec<u64>);

/// H351-03: `buffer-protocol.md § Empty Buffers` exempts a zero-length buffer from the
/// 64-byte minimum, so an all-zero sparse tensor's buffers may declare alignment 1 — and
/// its dense output is **not** empty. Carrying that exempt alignment into the destination
/// published a handle `BufferHandle::new` refuses.
#[test]
fn an_all_zero_sparse_tensor_with_genuinely_empty_buffers_converts() {
    let empty = || BufferHandle::empty(DeviceTag::Cpu);
    let pointer = u64s(&[0, 0, 0]);
    let pointer_handle = || {
        BufferHandle::new(
            24,
            MIN_BUFFER_ALIGNMENT,
            DeviceTag::Cpu,
            SyncMode::ProducerSynced,
        )
        .unwrap()
    };
    let cases: Vec<EmptyCase> = vec![
        EmptyCase(
            LayoutDescriptor::Coo(CooLayout::new(0, true)),
            vec![empty(), empty()],
            vec![Vec::new(), Vec::new()],
            vec![2, 3],
        ),
        EmptyCase(
            LayoutDescriptor::Csr(CsrLayout::new(0)),
            vec![empty(), empty(), pointer_handle()],
            vec![Vec::new(), Vec::new(), pointer.clone()],
            vec![2, 3],
        ),
        EmptyCase(
            LayoutDescriptor::Csc(CscLayout::new(0)),
            vec![empty(), empty(), pointer_handle()],
            vec![Vec::new(), Vec::new(), pointer.clone()],
            vec![3, 2],
        ),
        EmptyCase(
            LayoutDescriptor::Csf(CsfLayout::new(0, vec![0, 1, 2])),
            vec![
                empty(),
                BufferHandle::new(
                    16,
                    MIN_BUFFER_ALIGNMENT,
                    DeviceTag::Cpu,
                    SyncMode::ProducerSynced,
                )
                .unwrap(),
                empty(),
                BufferHandle::new(
                    8,
                    MIN_BUFFER_ALIGNMENT,
                    DeviceTag::Cpu,
                    SyncMode::ProducerSynced,
                )
                .unwrap(),
                empty(),
                BufferHandle::new(
                    8,
                    MIN_BUFFER_ALIGNMENT,
                    DeviceTag::Cpu,
                    SyncMode::ProducerSynced,
                )
                .unwrap(),
                empty(),
            ],
            vec![
                Vec::new(),
                u64s(&[0, 0]),
                Vec::new(),
                u64s(&[0]),
                Vec::new(),
                u64s(&[0]),
                Vec::new(),
            ],
            vec![2, 2, 2],
        ),
    ];
    for EmptyCase(layout, handles, buffers, dims) in cases {
        let tag = layout.tag();
        let elements: u64 = dims.iter().product();
        let source = TensorDescriptor::new(
            1,
            0,
            ElementType::Float32,
            Shape::new(dims).unwrap(),
            0,
            layout,
            handles,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
        let destination = r.destinations(0)[0];
        assert_eq!(destination.byte_size, elements * 4, "layout 0x{tag:02X}");
        assert_eq!(
            destination.alignment, MIN_BUFFER_ALIGNMENT,
            "layout 0x{tag:02X}: an empty buffer's exempt alignment must not become the \
             destination's"
        );
        let out = convert(&r, &buffers);
        assert_eq!(
            out,
            vec![0u8; (elements * 4) as usize],
            "layout 0x{tag:02X}"
        );
    }
}

/// H351-04: the canonical strides of a shape with a zero extent carry a zero stride that is
/// an artefact of the extent, not a broadcast — row-major over `[2, 0]` is `[0, 1]` — and
/// reading one as a collapse refused an ordinary empty tensor.
#[test]
fn an_empty_tensor_is_not_a_broadcast_whatever_its_target() {
    for dims in [vec![2u64, 0], vec![0, 3], vec![2, 0, 3]] {
        let targets = [
            LayoutDescriptor::RowMajor,
            LayoutDescriptor::ColMajor,
            LayoutDescriptor::Strided(StridedLayout::new(vec![1; dims.len()])),
        ];
        for target in targets {
            let tag = target.tag();
            let source = sparse_descriptor(
                ElementType::Float32,
                dims.clone(),
                LayoutDescriptor::Coo(CooLayout::new(0, true)),
                &[&[], &[]],
            );
            let r = ready(&source, &Target::layout(target));
            assert_eq!(
                r.destinations(0)[0].byte_size,
                0,
                "{dims:?} into layout 0x{tag:02X}"
            );
            assert!(convert(&r, &[Vec::new(), Vec::new()]).is_empty());
        }
    }
}

#[test]
fn a_real_broadcast_over_a_non_empty_tensor_is_still_refused() {
    let (source, _) = coo_4x4();
    let broadcast = LayoutDescriptor::Strided(StridedLayout::new(vec![0, 1]));
    assert!(plan_error(&source, &Target::layout(broadcast))
        .to_string()
        .contains("broadcast"));
}

/// H351-05: an empty CSF tree is validated rather than traversed — the descent visits
/// nothing, so a malformed interior level is never read. `csf.md § Storage Invariants`
/// fixes every array for `nnz = 0`.
#[test]
fn an_empty_csf_tree_is_checked_against_its_own_rule() {
    let tree = |pos1: Vec<u8>, pos2: Vec<u8>| {
        vec![
            Vec::new(),
            u64s(&[0, 0]),
            Vec::new(),
            pos1,
            Vec::new(),
            pos2,
            Vec::new(),
        ]
    };
    // A conforming empty tree converts.
    let buffers = tree(u64s(&[0]), u64s(&[0]));
    let borrowed: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![1, 1, 1],
        LayoutDescriptor::Csf(CsfLayout::new(0, vec![0, 1, 2])),
        &borrowed,
    );
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    assert_eq!(convert(&r, &buffers), vec![0u8; 4]);

    // A missing interior pointer array: for `nnz = 0` its length is not a node count living
    // in another buffer, it is the one entry the rule states — so `hurray-core` refuses the
    // descriptor outright, and the plan refuses a struct literal that skipped it.
    let buffers = tree(Vec::new(), u64s(&[0]));
    let borrowed: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
    assert!(matches!(
        TensorDescriptor::new(
            1,
            0,
            ElementType::Float32,
            Shape::new(vec![1, 1, 1]).unwrap(),
            0,
            LayoutDescriptor::Csf(CsfLayout::new(0, vec![0, 1, 2])),
            borrowed
                .iter()
                .map(|b| BufferHandle::new(
                    b.len() as u64,
                    MIN_BUFFER_ALIGNMENT,
                    DeviceTag::Cpu,
                    SyncMode::ProducerSynced
                )
                .unwrap())
                .collect(),
            None,
            None,
            None,
            None,
        ),
        Err(hurray_core::Error::BufferTooSmall { index: 3, .. })
    ));
    let source = nonconforming(
        ElementType::Float32,
        vec![1, 1, 1],
        LayoutDescriptor::Csf(CsfLayout::new(0, vec![0, 1, 2])),
        &borrowed,
    );
    assert!(matches!(
        plan_error(&source, &Target::layout(LayoutDescriptor::RowMajor)),
        Error::SourceBufferTooSmall { buffer: 3, .. }
    ));

    // A root claiming children is refused too, which the leaf count alone does not catch:
    // the descent would visit the node, find no leaf below it, and agree with `nnz = 0`.
    let mut buffers = tree(u64s(&[0, 0]), u64s(&[0]));
    buffers[1] = u64s(&[0, 1]);
    buffers[2] = u64s(&[0]);
    buffers[3] = u64s(&[0, 0]);
    let borrowed: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![1, 1, 1],
        LayoutDescriptor::Csf(CsfLayout::new(0, vec![0, 1, 2])),
        &borrowed,
    );
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    let message = run_error(&r, &buffers).to_string();
    assert!(message.contains("pos_0 is [0, 1]"), "{message}");

    // A non-zero singleton is refused when it is read: it says the level has children the
    // root does not.
    let buffers = tree(u64s(&[0]), u64s(&[7]));
    let borrowed: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![1, 1, 1],
        LayoutDescriptor::Csf(CsfLayout::new(0, vec![0, 1, 2])),
        &borrowed,
    );
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    let message = run_error(&r, &buffers).to_string();
    assert!(message.contains("pos_2[0] is 7"), "{message}");
}

/// H351-06: every sparse layout states an **exact** buffer count, and core enforces only
/// the minimum — so a descriptor carrying a buffer nothing references reached the engine.
#[test]
fn a_buffer_the_layout_does_not_name_is_refused() {
    let values = f32s(&[1.0]);
    let indices = u64s(&[0, 0]);
    let spare = vec![0u8; 64];
    let cases: Vec<(LayoutDescriptor, Vec<&[u8]>, usize)> = vec![
        (
            LayoutDescriptor::Coo(CooLayout::new(1, true)),
            vec![&values, &indices, &spare],
            2,
        ),
        (
            LayoutDescriptor::Csr(CsrLayout::new(1)),
            vec![&values, &indices, &indices, &spare],
            3,
        ),
        (
            LayoutDescriptor::Csc(CscLayout::new(1)),
            vec![&values, &indices, &indices, &spare],
            3,
        ),
    ];
    for (layout, buffers, expected) in cases {
        let tag = layout.tag();
        let source = nonconforming(ElementType::Float32, vec![2, 2], layout, &buffers);
        match plan_error(&source, &Target::layout(LayoutDescriptor::RowMajor)) {
            Error::InputBufferCount {
                expected: e, found, ..
            } => {
                assert_eq!((e, found), (expected, expected + 1), "layout 0x{tag:02X}");
            }
            other => panic!("layout 0x{tag:02X}: unexpected error: {other}"),
        }
    }
}

#[test]
fn an_empty_tensors_values_buffer_is_sized_exactly() {
    // `data-model.md § Empty Tensors`: an empty tensor's data buffer is 0 bytes, and that
    // paragraph permits no unused storage a layout does not itself require. No sparse
    // layout defines such an extent.
    let values = f32s(&[1.0]);
    let source = nonconforming(
        ElementType::Float32,
        vec![0, 3],
        LayoutDescriptor::Coo(CooLayout::new(0, true)),
        &[&values, &[]],
    );
    match plan_error(&source, &Target::layout(LayoutDescriptor::RowMajor)) {
        // Named for what is wrong: the buffer is too *large*, and a refusal that said
        // "too small" would send a caller looking for more bytes.
        Error::SourceBufferOversize {
            buffer,
            allowed,
            declared,
            ..
        } => assert_eq!((buffer, allowed, declared), (0, 0, 4)),
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn a_non_empty_tensor_may_carry_slack_in_its_buffers() {
    // The exactness above is the empty tensor's rule and nothing wider: alignment and
    // padding slack in a conforming tensor's buffers stays legitimate.
    let mut values = f32s(&[1.5, -0.5, 2.0]);
    values.extend_from_slice(&[0u8; 52]);
    let mut indices = u64s(&[0, 1, 2, 0, 3, 3]);
    indices.extend_from_slice(&[0u8; 16]);
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![4, 4],
        LayoutDescriptor::Coo(CooLayout::new(3, true)),
        &[&values, &indices],
    );
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    let out = read_f32s(&convert(&r, &[values, indices]));
    assert_eq!(out[1], 1.5);
    assert_eq!(out[8], -0.5);
    assert_eq!(out[15], 2.0);
}

// ── Coverage the review asked for ─────────────────────────────────────────────

#[test]
fn a_six_bit_sparse_tensor_packs_both_sides_in_groups_of_four() {
    // The 6-bit pair sizes its buffers in groups of four elements — three bytes per group —
    // so both the source's values buffer and the destination have a partial final group,
    // whose unused tail bits `element-types.md` requires to be zero. A move carries the
    // encodings through exactly, so the assertions are raw bit patterns.
    //
    // Two entries, 0b000001 and 0b111111, at coordinates 1 and 4 of a 5-element tensor.
    // Packed LSB-first: element 0 at bit 0, element 1 at bit 6, so the values buffer holds
    // 0x01 | (0x3F << 6) across its first two bytes and pads to three.
    let values = vec![0xC1, 0x0F, 0x00];
    let indices = u64s(&[1, 4]);
    let source = sparse_descriptor(
        ElementType::Float6E2M3,
        vec![5],
        LayoutDescriptor::Coo(CooLayout::new(2, true)),
        &[&values, &indices],
    );
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    assert_eq!(
        r.destinations(0)[0].byte_size,
        6,
        "5 elements is two groups of four, 3 bytes each"
    );
    let out = convert(&r, &[values, indices]);
    // Element 1 occupies bits 6..12 — two bits in byte 0, four in byte 1 — and element 4
    // bits 24..30, wholly inside byte 3. Everything else is a zero the fill wrote, the
    // final group's unused bits 30..48 included.
    assert_eq!(out, vec![0x40, 0x00, 0x00, 0x3F, 0x00, 0x00]);
}

#[test]
fn a_tiled_destinations_padding_is_exactly_the_slots_no_index_reaches() {
    // The same conversion as the padding test above, asserted position by position rather
    // than by counting: a count passes even if the wrong twelve slots were left alone.
    let values = f32s(&[7.0]);
    let indices = u64s(&[2, 3]);
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![3, 4],
        LayoutDescriptor::Coo(CooLayout::new(1, true)),
        &[&values, &indices],
    );
    let tiled = LayoutDescriptor::Tiled(Box::new(
        TiledLayout::new(vec![2, 3], 0x01, 0x01, None, None, None).unwrap(),
    ));
    let r = ready(&source, &Target::layout(tiled));
    let out = convert(&r, &[values, indices]);
    let words: Vec<u32> = out
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    // Tile (ti, tj) owns slots 6·(2·ti + tj)…+6, and within a tile the order is row-major
    // over [2, 3]: logical [i, j] lands at 6·(2·(i/2) + j/3) + 3·(i%2) + (j%3).
    let slot = |i: usize, j: usize| 6 * (2 * (i / 2) + j / 3) + 3 * (i % 2) + (j % 3);
    let mut reached = [false; 24];
    for i in 0..3 {
        for j in 0..4 {
            reached[slot(i, j)] = true;
        }
    }
    assert_eq!(reached.iter().filter(|r| **r).count(), 12);
    for (position, reached) in reached.iter().enumerate() {
        if *reached {
            let expected = if position == slot(2, 3) { 7.0f32 } else { 0.0 };
            assert_eq!(
                f32::from_bits(words[position]),
                expected,
                "slot {position} belongs to an index"
            );
        } else {
            assert_eq!(
                words[position], 0xFFFF_FFFF,
                "slot {position} belongs to no index and must be as allocated"
            );
        }
    }
}

#[test]
fn csf_structural_defects_are_caught_under_a_permuted_mode_order() {
    // The descent reads `mode_order[level]` to decide which dimension a level's coordinates
    // belong to, so a bounds check under a permutation is checking a different extent from
    // the one the level's position would suggest. Shape [2, 3, 4] with mode_order
    // [2, 0, 1]: level 0 holds dimension 2 (extent 4), level 2 holds dimension 1 (extent 3).
    let tree = |crd0: Vec<u8>, pos1: Vec<u8>, crd1: Vec<u8>, pos2: Vec<u8>, crd2: Vec<u8>| {
        vec![
            f32s(&[1.0, 2.0]),
            u64s(&[0, 2]),
            crd0,
            pos1,
            crd1,
            pos2,
            crd2,
        ]
    };
    let cases = [
        (
            tree(
                u64s(&[0, 0]),
                u64s(&[0, 1, 2]),
                u64s(&[0, 1]),
                u64s(&[0, 1, 2]),
                u64s(&[0, 1]),
            ),
            "duplicate siblings at level 0",
        ),
        (
            tree(
                u64s(&[3, 1]),
                u64s(&[0, 1, 2]),
                u64s(&[0, 1]),
                u64s(&[0, 1, 2]),
                u64s(&[0, 1]),
            ),
            "descending siblings at level 0",
        ),
        (
            tree(
                u64s(&[0, 1]),
                u64s(&[0, 1, 2]),
                u64s(&[0, 1]),
                u64s(&[0, 1, 2]),
                u64s(&[0, 3]),
            ),
            "a level-2 coordinate outside dimension 1's extent of 3",
        ),
    ];
    for (buffers, name) in cases {
        let borrowed: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
        let source = sparse_descriptor(
            ElementType::Float32,
            vec![2, 3, 4],
            LayoutDescriptor::Csf(CsfLayout::new(2, vec![2, 0, 1])),
            &borrowed,
        );
        let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
        let error = run_error(&r, &buffers);
        assert!(
            matches!(
                error,
                Error::DuplicateSparseCoordinate { .. }
                    | Error::SparseEntriesOutOfOrder { .. }
                    | Error::SparseCoordinateOutOfBounds { .. }
            ),
            "{name}: {error}"
        );
    }
}

#[test]
fn a_buffer_table_shorter_than_the_layout_names_is_refused_before_it_is_indexed() {
    // Finding H351-06: buffer 0 was read before the sparse count check, so an **empty**
    // table panicked instead of returning. A `TensorDescriptor` is a struct with public
    // fields, so this is reachable at the crate's own boundary whatever the constructor
    // guarantees — and testing only a surplus buffer cannot establish that the check comes
    // before the index.
    let values = f32s(&[1.0]);
    let indices = u64s(&[0, 0]);
    let pointers = u64s(&[0, 1, 1]);
    let families: Vec<(LayoutDescriptor, Vec<&[u8]>, usize)> = vec![
        (
            LayoutDescriptor::Coo(CooLayout::new(1, true)),
            vec![&values, &indices],
            2,
        ),
        (
            LayoutDescriptor::Csr(CsrLayout::new(1)),
            vec![&values, &indices, &pointers],
            3,
        ),
        (
            LayoutDescriptor::Csc(CscLayout::new(1)),
            vec![&values, &indices, &pointers],
            3,
        ),
        // Rank 3, so this family's table is 2·rank + 1 = 7 entries wide.
        (
            LayoutDescriptor::Csf(CsfLayout::new(1, vec![0, 1, 2])),
            vec![
                &values, &pointers, &indices, &pointers, &indices, &pointers, &indices,
            ],
            7,
        ),
    ];
    for (layout, buffers, required) in families {
        let tag = layout.tag();
        // CSF is defined for rank 3 and up; the others here are rank 2.
        let dims = if matches!(layout, LayoutDescriptor::Csf(_)) {
            vec![2, 2, 2]
        } else {
            vec![2, 2]
        };

        // Zero buffers: the case that distinguishes a check from an index.
        let empty = nonconforming(ElementType::Float32, dims.clone(), layout.clone(), &[]);
        match plan_error(&empty, &Target::layout(LayoutDescriptor::RowMajor)) {
            Error::InputBufferCount { found: 0, .. } => {}
            other => panic!("layout 0x{tag:02X} with no buffers: {other}"),
        }

        // One short of the count the layout names.
        let short = nonconforming(
            ElementType::Float32,
            dims.clone(),
            layout.clone(),
            &buffers[..required - 1],
        );
        match plan_error(&short, &Target::layout(LayoutDescriptor::RowMajor)) {
            Error::InputBufferCount {
                expected, found, ..
            } => {
                assert_eq!((expected, found), (required, required - 1), "0x{tag:02X}");
            }
            other => panic!("layout 0x{tag:02X} one buffer short: {other}"),
        }

        // One more than it names, which the exact count already refused.
        let mut surplus: Vec<&[u8]> = buffers.clone();
        surplus.push(&pointers);
        let long = nonconforming(ElementType::Float32, dims.clone(), layout.clone(), &surplus);
        match plan_error(&long, &Target::layout(LayoutDescriptor::RowMajor)) {
            Error::InputBufferCount {
                expected, found, ..
            } => {
                assert_eq!((expected, found), (required, required + 1), "0x{tag:02X}");
            }
            other => panic!("layout 0x{tag:02X} one buffer over: {other}"),
        }

        // And the conforming table converts, so the count check is not refusing everything.
        let source = sparse_descriptor(ElementType::Float32, dims, layout, &buffers);
        let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
        let owned: Vec<Vec<u8>> = buffers.iter().map(|b| b.to_vec()).collect();
        assert_eq!(read_f32s(&convert(&r, &owned))[0], 1.0, "0x{tag:02X}");
    }
}

#[test]
fn an_empty_csf_tree_may_carry_physical_slack_above_its_logical_arrays() {
    // `csf.md § Storage Invariants` states the **logical** array lengths for `nnz = 0`:
    // `pos_0` is `[0, 0]`, every interior `pos_L` is `[0]`, every `crd_L` is empty. A
    // buffer's capacity is not the length of the array stored in it, so slack above those
    // entries is legitimate — alignment and padding are why a buffer is ever larger than
    // what it holds. What is checked is the entries themselves.
    let buffers = vec![
        Vec::new(),
        u64s(&[0, 0, 9, 9]), // pos_0's two entries, then slack
        u64s(&[7, 7]),       // crd_0 is logically empty; these bytes belong to no entry
        u64s(&[0, 5]),       // pos_1's one entry, then slack
        u64s(&[7]),
        u64s(&[0, 5]),
        u64s(&[7]),
    ];
    let borrowed: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![1, 1, 1],
        LayoutDescriptor::Csf(CsfLayout::new(0, vec![0, 1, 2])),
        &borrowed,
    );
    let r = ready(&source, &Target::layout(LayoutDescriptor::RowMajor));
    assert_eq!(convert(&r, &buffers), vec![0u8; 4]);
}

// ── Seams between features that are each supported on their own ───────────────

#[test]
fn a_whole_byte_source_casts_into_a_packed_destination() {
    // The mirror of `a_packed_source_widens_into_a_whole_byte_destination`: the source
    // addresses bytes and the destination bits, and `int8` → `int4` is survey-gated on
    // range rather than admissible outright.
    let values: Vec<u8> = vec![7, 0xFB]; // 7 and -5 as int8
    let indices = u64s(&[1, 4]);
    let source = sparse_descriptor(
        ElementType::Int8,
        vec![5],
        LayoutDescriptor::Coo(CooLayout::new(2, true)),
        &[&values, &indices],
    );
    let target = Target::layout(LayoutDescriptor::RowMajor).with_element_type(ElementType::Int4);
    let Planned::NeedsSurvey(survey) = plan(&source, &target).expect("planning succeeds") else {
        panic!("a narrowing integer cast is surveyed")
    };
    let buffers = vec![values, indices];
    let borrowed: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect();
    let r = survey
        .survey(&[&borrowed])
        .expect("7 and -5 fit int4's range of -8..=7");
    assert_eq!(r.destinations(0)[0].byte_size, 3, "5 int4 elements");
    let out = convert(&r, &buffers);
    // Element 1 is the high nibble of byte 0, element 4 the low nibble of byte 2. int4's
    // -5 is 0xB. Every other nibble is a zero the fill wrote, the tail included.
    assert_eq!(out, vec![0x70, 0x00, 0x0B]);
}

#[test]
fn a_packed_destination_takes_a_placement_and_a_reversed_axis() {
    let values = vec![0x21]; // nibbles 1 and 2
    let indices = u64s(&[0, 2]);
    let source = sparse_descriptor(
        ElementType::Int4,
        vec![4],
        LayoutDescriptor::Coo(CooLayout::new(2, true)),
        &[&values, &indices],
    );

    // A non-zero byte_offset: the packing grid is anchored at the tensor's own base, so the
    // slack below it belongs to no element and keeps whatever the caller allocated.
    let r = ready(
        &source,
        &Target::layout(LayoutDescriptor::RowMajor).with_byte_offset(8),
    );
    assert_eq!(
        r.destinations(0)[0].byte_size,
        10,
        "8 bytes of slack + 4 int4"
    );
    let out = convert(&r, &[values.clone(), indices.clone()]);
    assert_eq!(&out[..8], &[0xFF; 8], "the slack is not ours to write");
    // Elements 0 and 2 hold 1 and 2: low nibble of byte 8, low nibble of byte 9.
    assert_eq!(&out[8..], &[0x01, 0x02]);

    // A reversed axis: element [0] is the *highest* address, so the tensor's own offset is
    // three elements in — and a packed base is rounded up to a byte boundary.
    let reversed = LayoutDescriptor::Strided(StridedLayout::new(vec![-1]));
    let r = ready(&source, &Target::layout(reversed));
    assert_eq!(
        r.outputs()[0].byte_offset,
        2,
        "3 int4 elements below, rounded to 2 bytes"
    );
    let out = convert(&r, &[values, indices]);
    // With a base of 16 bits, element k sits at bit 16 - 4k: element 0 at bit 16 (byte 2's
    // low nibble) and element 2 at bit 8 (byte 1's low nibble, not its high one).
    assert_eq!(out[2] & 0x0F, 1);
    assert_eq!(out[1] & 0x0F, 2);
}

#[test]
fn the_byte_report_is_the_volume_written_for_every_destination_shape() {
    // `RunReport::bytes_written` is the volume the run wrote, computed here from the
    // specification's own numbers rather than from the plan's published allocation — the
    // two differ for a padded destination and for a partial packing group.
    let values = f32s(&[1.0]);
    let indices = u64s(&[0, 0]);
    let source = sparse_descriptor(
        ElementType::Float32,
        vec![3, 4],
        LayoutDescriptor::Coo(CooLayout::new(1, true)),
        &[&values, &indices],
    );
    let borrowed: Vec<&[u8]> = [&values, &indices].iter().map(|b| b.as_slice()).collect();
    let run = |target: Target| {
        let r = ready(&source, &target);
        let mut out = AlignedDestination::for_destination(r.destinations(0)[0]).unwrap();
        let report = r
            .run(&[&borrowed], &mut [&mut [out.as_mut_slice()]])
            .expect("the run succeeds");
        (
            report.elements_written(),
            report.bytes_written(),
            r.destinations(0)[0].byte_size,
        )
    };

    // Column-major: 12 elements of 4 bytes, and the allocation is the same.
    assert_eq!(
        run(Target::layout(LayoutDescriptor::ColMajor)),
        (12, 48, 48)
    );

    // A genuinely **gapped** stride vector, where the two numbers part company with no
    // padding rule involved: strides [8, 1] over [3, 4] reach offset 8·2 + 3 = 19, so the
    // buffer holds 20 elements — 80 bytes — of which 12 belong to a logical coordinate.
    let gapped = LayoutDescriptor::Strided(StridedLayout::new(vec![8, 1]));
    assert_eq!(run(Target::layout(gapped)), (12, 48, 80));

    // Tiled 2×3 over [3, 4]: four tiles of six elements are allocated, 24 elements in all,
    // while the run writes the 12 that have a logical coordinate.
    let tiled = LayoutDescriptor::Tiled(Box::new(
        TiledLayout::new(vec![2, 3], 0x01, 0x01, None, None, None).unwrap(),
    ));
    assert_eq!(run(Target::layout(tiled)), (12, 48, 96));

    // Packed: 12 `float6_e2m3` elements are 72 bits of volume —
    // 9 bytes — inside three three-byte groups, which is 9 as well, so this case alone
    // cannot tell a volume from an allocation. The **partial** group below is where the two
    // part: 5 elements are 30 bits, which is 4 bytes of volume in a buffer of 6.
    let packed =
        Target::layout(LayoutDescriptor::RowMajor).with_element_type(ElementType::Float6E2M3);
    let Planned::NeedsSurvey(survey) = plan(&source, &packed).expect("planning succeeds") else {
        panic!("float32 → float6 has no infinity to carry, so it is surveyed")
    };
    let r = survey.survey(&[&borrowed]).expect("1.0 fits float6_e2m3");
    let mut out = AlignedDestination::for_destination(r.destinations(0)[0]).unwrap();
    let report = r
        .run(&[&borrowed], &mut [&mut [out.as_mut_slice()]])
        .expect("the run succeeds");
    assert_eq!((report.elements_written(), report.bytes_written()), (12, 9));
    assert_eq!(r.destinations(0)[0].byte_size, 9);

    // The partial group, asserted directly rather than through a test that discards the
    // report: five `float6_e2m3` elements are 30 bits — 4 bytes of volume — in a buffer of
    // 6, which is two whole three-byte groups.
    let one = f32s(&[1.0]);
    let at_one = u64s(&[1]);
    let short = sparse_descriptor(
        ElementType::Float32,
        vec![5],
        LayoutDescriptor::Coo(CooLayout::new(1, true)),
        &[&one, &at_one],
    );
    let borrowed: Vec<&[u8]> = [&one, &at_one].iter().map(|b| b.as_slice()).collect();
    let Planned::NeedsSurvey(survey) = plan(
        &short,
        &Target::layout(LayoutDescriptor::RowMajor).with_element_type(ElementType::Float6E2M3),
    )
    .expect("planning succeeds") else {
        panic!("a target with no infinity is surveyed")
    };
    let r = survey.survey(&[&borrowed]).expect("1.0 fits float6_e2m3");
    let mut out = AlignedDestination::for_destination(r.destinations(0)[0]).unwrap();
    let report = r
        .run(&[&borrowed], &mut [&mut [out.as_mut_slice()]])
        .expect("the run succeeds");
    assert_eq!((report.elements_written(), report.bytes_written()), (5, 4));
    assert_eq!(r.destinations(0)[0].byte_size, 6);
}
