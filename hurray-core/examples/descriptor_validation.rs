//! What a descriptor promises its consumer, and where the promise is checked.
//!
//! A descriptor that breaks one of these rules still encodes and decodes cleanly. The
//! consumer that trusts it is the one that pays, so construction is where it must fail.
//!
//! Run with: `cargo run -p hurray-core --example descriptor_validation`

use hurray_core::descriptor::TensorDescriptor;
use hurray_core::layout::{CsrLayout, LayoutDescriptor, MortonLayout, TiledLayout};
use hurray_core::{
    buffer_size_bytes, buffer_size_bytes_checked, BufferHandle, DeviceTag, ElementType, Error,
    PerChannelAffine, QuantizationDescriptor, Shape, SyncMode, MIN_BUFFER_ALIGNMENT,
};

fn buffer() -> BufferHandle {
    BufferHandle::new(
        64,
        MIN_BUFFER_ALIGNMENT,
        DeviceTag::Cpu,
        SyncMode::ProducerSynced,
    )
    .expect("valid handle")
}

/// Build a CSR descriptor over a 3x5 tensor with `buffers` entries and an optional scheme.
///
/// The last entry is sized for three `float32` scales — per-channel on axis 0 of a [3, 5]
/// tensor — because `quantization.md § Buffer Table Placement Rules` rule 3 requires a
/// scale entry of exactly `N * W` bytes. A positive control has to be conforming in every
/// respect, not only the one under test.
fn csr(buffers: usize, quantization: Option<Vec<u8>>) -> hurray_core::Result<TensorDescriptor> {
    let mut table = vec![buffer(); buffers];
    if quantization.is_some() {
        if let Some(last) = table.last_mut() {
            *last = BufferHandle::new(
                3 * 4,
                MIN_BUFFER_ALIGNMENT,
                DeviceTag::Cpu,
                SyncMode::ProducerSynced,
            )
            .expect("valid handle");
        }
    }
    TensorDescriptor::new(
        1,
        0,
        ElementType::Int8,
        Shape::new(vec![3, 5]).expect("valid shape"),
        0,
        LayoutDescriptor::Csr(CsrLayout::new(4)),
        table,
        quantization,
        None,
        None,
        None,
    )
}

fn scales_at(index: u32) -> Vec<u8> {
    QuantizationDescriptor::PerChannelAffine(
        PerChannelAffine::new_symmetric(0, index).expect("valid scheme"),
    )
    .encode_to_vec()
}

fn main() {
    // ── 1. The table holds what the layout names ─────────────────────────────
    // CSR names values, col_indices and row_ptr. A consumer told so indexes buffer 2.
    let err = csr(2, None).expect_err("a two-entry CSR table is not valid");
    assert!(matches!(
        err,
        Error::BufferTableTooSmall {
            required: 3,
            actual: 2,
            ..
        }
    ));
    println!("short table      → {err}");

    // The bound is a minimum: quantization parameters live above the layout's own, which
    // is what a fourth entry is for. Whether an entry nothing references conforms is a
    // separate question this crate does not answer (issue #345).
    assert!(csr(3, None).is_ok());
    assert!(csr(4, Some(scales_at(3))).is_ok());

    // The same rule holds on the wire, because decoding routes through the same seam.
    let encoded = csr(3, None)
        .expect("valid descriptor")
        .encode()
        .expect("encodes");
    assert!(TensorDescriptor::decode(&encoded).is_ok());

    // ── 2. Parameters do not claim a layout's buffer ─────────────────────────
    // Index 2 is row_ptr; a uint64 row pointer read as a float32 scale is an ordinary
    // small number, so nothing downstream would notice.
    let err = csr(4, Some(scales_at(2))).expect_err("index 2 is the row pointer array");
    assert!(matches!(
        err,
        Error::QuantizationBufferAliasesLayout { index: 2, .. }
    ));
    println!("aliased index    → {err}");
    assert!(csr(4, Some(scales_at(3))).is_ok());

    // ── 3. A buffer is sized by its physical extent ──────────────────────────
    // Not by the element count: the padded layouts address more slots than they hold
    // elements. Most of those slots have no logical coordinate — but a coordinate that
    // does exist can sit beyond where the element count would end the buffer, and that is
    // the read this check exists to prevent.
    let shape = Shape::new(vec![3, 3]).expect("valid shape");
    let morton = LayoutDescriptor::Morton(MortonLayout::new(vec![2, 2]).expect("valid bits"));
    let slots = morton
        .buffer_element_count(&shape)
        .expect("computable")
        .expect("stated");
    assert_eq!(shape.element_count(), Some(9), "nine logical elements");
    assert_eq!(slots, 16, "but 2^(2+2) addressable slots");
    println!(
        "morton [3, 3]    → {} bytes, not {}",
        buffer_size_bytes(ElementType::Float32, slots),
        buffer_size_bytes(ElementType::Float32, 9),
    );

    let shape = Shape::new(vec![6, 8]).expect("valid shape");
    let tiled = LayoutDescriptor::Tiled(Box::new(
        TiledLayout::new(vec![4, 5], 0x01, 0x01, None, None, None).expect("valid tiling"),
    ));
    assert_eq!(shape.element_count(), Some(48));
    assert_eq!(
        tiled.buffer_element_count(&shape).expect("computable"),
        Some(80),
        "a 2x2 grid of whole 4x5 tiles",
    );

    // ── 4. A requirement too large to name ───────────────────────────────────
    // An extent that overflows a uint64 *count* can still have a byte size uint64 holds:
    // 2^64 int4 elements need 2^63 bytes. The same count in float32 needs 2^66, which no
    // buffer table can declare — unsatisfiable, which is not the same as unknown.
    assert_eq!(
        buffer_size_bytes_checked(ElementType::Int4, 1u128 << 64),
        Some(1 << 63),
    );
    assert_eq!(
        buffer_size_bytes_checked(ElementType::Float32, 1u128 << 64),
        None,
    );
    println!("int4 2^64 slots  → {} bytes", 1u64 << 63);
}
