"""What a buffer declares about itself, and whether the declaration is true (ADR-037).

Before this, `hurray-python` had no way to ask a tensor about its buffers at all, and the
alignment it wrote into every descriptor was a hardcoded 64 that its own allocations did
not satisfy. These tests cover the accessor and — more importantly — the property the
accessor would otherwise be reporting falsely: an address really is aligned the way the
descriptor says it is.
"""

import struct
import sys

import numpy as np
import pytest

import hurray


def _f32(n: int = 4) -> hurray.Tensor:
    return hurray.Tensor(bytes(4 * n), hurray.float32, [n])


def _address(arr: np.ndarray) -> int:
    return arr.__array_interface__["data"][0]


def _aligned_array(count: int, alignment: int = 64) -> np.ndarray:
    """A float32 array whose base address is a multiple of `alignment`.

    NumPy will not do this for you — which is the whole reason `copy` exists — so
    over-allocate and slice to the boundary.
    """
    raw = np.zeros(count + alignment // 4, dtype=np.float32)
    offset = (-_address(raw) % alignment) // 4
    arr = raw[offset : offset + count]
    assert _address(arr) % alignment == 0
    return arr


# ── The class ─────────────────────────────────────────────────────────────────


def test_a_handle_reports_its_row_of_the_buffer_table():
    handle = _f32().buffer_handles[0]
    assert handle.byte_size == 16
    assert handle.alignment >= hurray.MIN_BUFFER_ALIGNMENT
    assert handle.sync_mode == "producer_synced"
    assert not handle.is_empty


def test_the_device_is_the_tensors_own_object():
    """Device Colocation: one device per descriptor, so there is one object to hand back."""
    t = _f32()
    assert t.buffer_handles[0].device is t.device


def test_handles_compare_and_hash_by_value():
    a, b = _f32().buffer_handles[0], _f32().buffer_handles[0]
    assert a == b
    assert len({a, b}) == 1
    assert a != _f32(8).buffer_handles[0]
    assert a != "not a handle"


def test_repr_names_the_fields():
    text = repr(_f32().buffer_handles[0])
    assert text.startswith("BufferHandle(byte_size=16")
    assert "sync_mode='producer_synced'" in text


def test_a_handle_is_not_constructible_from_python():
    """Nothing a caller could supply that the buffers do not already settle."""
    with pytest.raises(TypeError):
        hurray.BufferHandle()


def test_a_handle_is_frozen():
    handle = _f32().buffer_handles[0]
    for field in ("byte_size", "alignment", "sync_mode", "device"):
        with pytest.raises(AttributeError):
            setattr(handle, field, 1)


def test_an_empty_buffer_declares_alignment_one():
    """Matching BufferHandle::empty: there is no byte to load, so nothing to align."""
    handle = hurray.Tensor(b"", hurray.float32, [0]).buffer_handles[0]
    assert handle.is_empty
    assert handle.byte_size == 0
    assert handle.alignment == 1


# ── The tuple ─────────────────────────────────────────────────────────────────


def test_buffer_handles_is_a_tuple_with_one_entry_per_buffer():
    t = _f32()
    assert isinstance(t.buffer_handles, tuple)
    assert len(t.buffer_handles) == t.buffer_count == 1


def test_a_sparse_tensor_reports_every_buffer():
    csr = hurray.Tensor(
        struct.pack("2f", 5.0, 7.0),
        hurray.float32,
        [2, 2],
        aux_buffers=[struct.pack("2Q", 0, 1), struct.pack("3Q", 0, 1, 2)],
        layout=hurray.CsrLayout(nnz=2),
    )
    handles = csr.buffer_handles
    assert len(handles) == 3
    assert [h.byte_size for h in handles] == [8, 16, 24]
    assert all(h.device is csr.device for h in handles)


def test_a_handle_pins_nothing():
    """A metadata accessor that extends buffer lifetime is a defect in a zero-copy
    format — so a handle holds no reference to its tensor and none to any buffer."""
    t = _f32()
    before = sys.getrefcount(t)
    handles = t.buffer_handles

    assert sys.getrefcount(t) == before, "the handles took a reference to the tensor"
    assert handles[0].byte_size == 16  # still answers, having copied the row out


# ── Alignment is measured, not asserted (§ 5) ─────────────────────────────────


def test_a_declared_alignment_is_one_the_address_actually_has():
    """The bug this whole pass exists for: the binding declared 64 over allocations that
    had 1, inviting a consumer's aligned SIMD load to fault."""
    for count in (1, 16, 1024, 1 << 18):
        t = hurray.from_numpy(np.zeros(count, dtype=np.float32))
        address = np.asarray(t).__array_interface__["data"][0]
        alignment = t.buffer_handles[0].alignment
        assert alignment >= hurray.MIN_BUFFER_ALIGNMENT
        assert address % alignment == 0, f"declared {alignment}, address {address}"


def test_an_owned_buffer_is_aligned_because_it_was_allocated_that_way():
    for size in (1, 63, 64, 4096):
        t = hurray.Tensor(bytes(size), hurray.uint8, [size])
        address = np.asarray(t).__array_interface__["data"][0]
        assert address % t.buffer_handles[0].alignment == 0


def test_alignment_is_exempt_from_the_round_trip_obligation():
    """§ 9: alignment describes an address, and a rebuild has a different address. A
    tensor that arrived declaring 4096 honestly declares 64 after a rebuild through
    Python bytes — forcing equality would restore the fiction § 5 removed."""
    original = hurray.from_numpy(_aligned_array(1024, alignment=4096))
    assert original.buffer_handles[0].alignment == hurray.PAGE_ALIGNMENT

    rebuilt = hurray.Tensor(np.asarray(original).tobytes(), hurray.float32, [1024])
    assert rebuilt.buffer_handles[0].alignment >= hurray.MIN_BUFFER_ALIGNMENT
    assert rebuilt.dtype == original.dtype and rebuilt.shape == original.shape


def test_the_constants_mirror_the_format():
    assert hurray.MIN_BUFFER_ALIGNMENT == 64
    assert hurray.PAGE_ALIGNMENT == 4096


# ── copy: an under-aligned source is copied (§ 6) ─────────────────────────────


def test_an_aligned_source_is_shared():
    arr = _aligned_array(1024)
    t = hurray.from_numpy(arr, copy=False)

    arr[0] = 42.0
    assert np.asarray(t)[0] == 42.0, "the buffer was copied, not shared"


def test_an_under_aligned_source_is_copied_by_default():
    arr = _aligned_array(1024)[1:]  # 4-byte aligned
    assert _address(arr) % hurray.MIN_BUFFER_ALIGNMENT != 0

    t = hurray.from_numpy(arr)
    assert t.buffer_handles[0].alignment >= hurray.MIN_BUFFER_ALIGNMENT

    arr[0] = 42.0
    assert np.asarray(t)[0] == 0.0, "the under-aligned buffer was shared"


def test_copy_false_refuses_an_under_aligned_source_and_says_why():
    arr = _aligned_array(1024)[1:]
    with pytest.raises(hurray.CopyRequiredError) as exc:
        hurray.from_numpy(arr, copy=False)

    message = str(exc.value)
    assert "4-byte aligned" in message
    assert "64" in message


def test_copy_true_always_copies():
    arr = _aligned_array(1024)
    t = hurray.from_numpy(arr, copy=True)

    arr[0] = 42.0
    assert np.asarray(t)[0] == 0.0


def test_a_large_array_is_handled_honestly_whichever_way_it_lands():
    """A large array's alignment is not something a producer can arrange: glibc puts a
    16-byte chunk header before every mmap-served block, so a fresh one never reaches 64,
    but a recycled chunk inherits whatever the heap's history gives it.

    So this asserts the invariant rather than the outcome — whatever the address is, the
    declaration matches it and `copy=False` either shares or refuses, never lies."""
    arr = np.zeros(1 << 20, dtype=np.float32)  # 4 MiB
    qualifies = _address(arr) % hurray.MIN_BUFFER_ALIGNMENT == 0

    if qualifies:
        shared = hurray.from_numpy(arr, copy=False)
        assert shared.buffer_handles[0].alignment >= hurray.MIN_BUFFER_ALIGNMENT
    else:
        with pytest.raises(hurray.CopyRequiredError):
            hurray.from_numpy(arr, copy=False)

    # Either way the default produces a tensor that declares the truth.
    tensor = hurray.from_numpy(arr)
    address = np.asarray(tensor).__array_interface__["data"][0]
    assert address % tensor.buffer_handles[0].alignment == 0


def test_an_empty_array_needs_no_copy():
    t = hurray.from_numpy(np.zeros(0, dtype=np.float32), copy=False)
    assert t.buffer_handles[0].alignment == 1


def test_copy_reaches_the_sparse_constructors():
    values = _aligned_array(2)[1:]
    indices = np.array([[1, 1]], dtype=np.uint64)
    with pytest.raises(hurray.CopyRequiredError) as exc:
        hurray.sparse_coo(values, indices, [2, 2], copy=False)
    assert "values" in str(exc.value)

    t = hurray.sparse_coo(values, indices, [2, 2])
    assert all(h.alignment >= hurray.MIN_BUFFER_ALIGNMENT for h in t.buffer_handles)


def test_copy_reaches_from_dlpack():
    arr = _aligned_array(1024)[1:]
    with pytest.raises(hurray.CopyRequiredError):
        hurray.from_dlpack(arr, copy=False)


def test_from_scipy_decides_per_component():
    scipy_sparse = pytest.importorskip("scipy.sparse")
    matrix = scipy_sparse.csr_matrix(
        np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    )
    matrix.indices = matrix.indices.astype(np.uint64)
    matrix.indptr = matrix.indptr.astype(np.uint64)

    t = hurray.from_scipy(matrix)
    assert len(t.buffer_handles) == 3
    assert all(h.alignment >= hurray.MIN_BUFFER_ALIGNMENT for h in t.buffer_handles)


# ── sync_mode (§ 7) ───────────────────────────────────────────────────────────


def test_everything_this_binding_builds_is_producer_synced():
    """Not a default but a consequence: the interpreter cannot enqueue device work
    through this API, so it cannot promise anything else."""
    tensors = [
        _f32(),
        hurray.from_numpy(np.zeros(8, dtype=np.float32)),
        hurray.sparse_coo(
            np.array([5.0], dtype=np.float32),
            np.array([[0, 0]], dtype=np.uint64),
            [2, 2],
        ),
    ]
    for t in tensors:
        assert all(h.sync_mode == "producer_synced" for h in t.buffer_handles)


def test_sync_mode_cannot_be_set_at_construction():
    """A settable field could only author a contract nothing could honour: no Python API
    supplies the device event that 'event' promises a consumer can wait on."""
    with pytest.raises(TypeError):
        hurray.Tensor(bytes(16), hurray.float32, [4], sync_mode="event")


def test_sync_mode_survives_a_stream_round_trip():
    with hurray.StreamWriter() as writer:
        writer.write(_f32())
    (back,) = list(hurray.StreamReader(writer.getvalue()))
    assert back.buffer_handles[0].sync_mode == "producer_synced"



# ── A size no buffer can have is an exception, not a panic ────────────────────


def test_an_allocation_beyond_uint64_raises_rather_than_aborting():
    """`zeros` and its siblings allocate, so they must answer for an impossible size.

    2^62 float32 elements need 2^64 bytes. The saturating sizing helper reports
    u64::MAX, which reached `Vec` as a capacity and aborted the interpreter; before it
    saturated it wrapped to 0 and built a tensor with an empty buffer, which is worse.
    """
    for build in (
        lambda: hurray.zeros([1 << 62], dtype=hurray.float32),
        lambda: hurray.ones([1 << 62], dtype=hurray.float32),
        lambda: hurray.empty([1 << 62], dtype=hurray.float32),
        lambda: hurray.full([1 << 62], 1.0, dtype=hurray.float32),
    ):
        with pytest.raises(hurray.BufferError) as exc:
            build()
        assert "uint64" in str(exc.value) or "allocate" in str(exc.value)


def test_a_statically_empty_shape_still_allocates_nothing_and_succeeds():
    """A zero dimension makes the count zero wherever it sits — including after
    dimensions whose product overflows uint64, which is where the guard first looked
    like an overflow and rejected a tensor needing no allocation at all."""
    for shape in ([0, 1 << 32, 1 << 32], [1 << 32, 0, 1 << 32], [1 << 32, 1 << 32, 0]):
        for build in (
            lambda s=shape: hurray.zeros(s, dtype=hurray.float32),
            lambda s=shape: hurray.ones(s, dtype=hurray.float32),
            lambda s=shape: hurray.empty(s, dtype=hurray.float32),
            lambda s=shape: hurray.full(s, 1.0, dtype=hurray.float32),
        ):
            t = build()
            assert t.shape == tuple(shape)
            assert t.size == 0
            assert t.buffer_handles[0].byte_size == 0

    # And the direct constructor agrees with them.
    assert hurray.Tensor(b"", hurray.float32, [1 << 32, 1 << 32, 0]).size == 0


def test_the_other_allocating_constructors_are_checked_too():
    """arange, linspace and eye derive their own counts and multiplied them unchecked."""
    with pytest.raises(hurray.BufferError):
        hurray.arange(0, 1 << 62, dtype=hurray.float32)
    with pytest.raises(hurray.BufferError):
        hurray.linspace(0.0, 1.0, 1 << 61, dtype=hurray.float32)
    with pytest.raises(hurray.BufferError):
        # Wrapped to a zero-length buffer in release, and the k=-1 diagonal wrote
        # nothing, so a non-empty tensor was built over no bytes at all.
        hurray.eye(1, 1 << 62, k=-1, dtype=hurray.float32)
    with pytest.raises(hurray.BufferError):
        hurray.eye(1 << 32, 1 << 32, dtype=hurray.float32)

    # The ordinary cases still work.
    assert hurray.arange(0, 4, dtype=hurray.float32).size == 4
    assert hurray.linspace(0.0, 1.0, 5, dtype=hurray.float32).size == 5
    assert hurray.eye(3, dtype=hurray.float32).shape == (3, 3)


def test_the_public_size_queries_are_exact_or_raise():
    """A function answering "how many bytes?" must not answer 2^64 - 1 when it is 2^64."""
    assert hurray.buffer_size_bytes(hurray.float32, 60) == 240
    with pytest.raises(hurray.BufferError):
        hurray.buffer_size_bytes(hurray.float32, 1 << 62)

    ext = hurray.ExtensionType(bit_width=24)
    assert ext.buffer_size_bytes(10) == 30
    with pytest.raises(hurray.BufferError):
        ext.buffer_size_bytes(1 << 63)


def test_an_element_count_beyond_uint64_raises_rather_than_allocating_nothing():
    """A shape whose product overflows was read as zero elements and silently built."""
    with pytest.raises(hurray.BufferError) as exc:
        hurray.zeros([1 << 32, 1 << 32], dtype=hurray.uint8)
    assert "2^64" in str(exc.value)


def test_a_size_inside_uint64_but_past_what_a_vec_can_hold_raises():
    """uint64 names 2^62 float16 elements as 2^63 bytes; no Vec holds that many.

    This is the arithmetic boundary, checked before anything is requested from the
    allocator. A size the machine merely does not have is a different thing — a genuine
    allocation failure, which Rust answers by aborting (issue #346).
    """
    with pytest.raises(hurray.BufferError) as exc:
        hurray.zeros([1 << 62], dtype=hurray.float16)
    assert "allocate" in str(exc.value)


# ── A diagonal that misses the matrix is still an answer ──────────────────────


def test_an_out_of_range_eye_diagonal_is_an_all_zero_matrix():
    """`i as i64 + k` overflowed for k near i64::MAX, where the answer is simply zeros.

    It also walked every row to discover that the diagonal misses, so the bound is now
    computed once in i128 and the loop visits only the rows that have an entry.
    """
    import numpy as np

    for k in ((1 << 63) - 1, -(1 << 63), 1 << 40, -(1 << 40)):
        t = hurray.eye(2, 2, k=k, dtype=hurray.float32)
        assert np.from_dlpack(t).tolist() == [[0.0, 0.0], [0.0, 0.0]], f"k={k}"
        assert hurray.eye(2, 2, k=k, dtype=hurray.dtype.bool).shape == (2, 2)

    # The diagonals that do land are unchanged.
    assert np.from_dlpack(hurray.eye(2, 2, k=1, dtype=hurray.float32)).tolist() == [
        [0.0, 1.0],
        [0.0, 0.0],
    ]
    assert np.from_dlpack(hurray.eye(2, 2, k=-1, dtype=hurray.float32)).tolist() == [
        [0.0, 0.0],
        [1.0, 0.0],
    ]
    assert np.from_dlpack(hurray.eye(3, dtype=hurray.float32)).tolist() == [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]


def test_an_empty_eye_does_no_work_per_row():
    """A matrix with no columns has no diagonal, however many rows it declares."""
    assert hurray.eye(1 << 20, 0, dtype=hurray.float32).shape == (1 << 20, 0)
    assert hurray.eye(0, 1 << 20, dtype=hurray.float32).shape == (0, 1 << 20)


# ── A stride DLPack cannot carry is an exception, not a panic ──────────────────


def test_a_stride_beyond_int64_is_reported_not_wrapped():
    """Column-major strides are products of the leading dimensions.

    [2^32, 2^32, 0] implies 2^64 for its last axis, which DLPack carries as int64. The
    tensor itself is valid and empty; what cannot be expressed is its strides array.
    """
    t = hurray.Tensor(
        b"", hurray.float32, [1 << 32, 1 << 32, 0], layout=hurray.ColMajorLayout()
    )
    assert t.size == 0
    with pytest.raises(hurray.UnsupportedError) as exc:
        t.__dlpack__()
    assert "int64" in str(exc.value)

    # An ordinary column-major tensor still exports.
    import numpy as np

    ok = hurray.Tensor(bytes(24), hurray.float32, [2, 3], layout=hurray.ColMajorLayout())
    assert np.from_dlpack(ok).shape == (2, 3)


def test_a_dlpack_capsule_needs_a_concrete_representable_shape():
    """DLPack reads every shape entry as a number of elements.

    An unresolved dimension used to leave as -1 — which a consumer reads as an extent,
    not as "ask later" — and a dimension above int64 would be narrowed. A descriptor may
    state either; a data capsule cannot, and `__hurray__` carries it unchanged.
    """
    import numpy as np

    with pytest.raises(hurray.UnsupportedError) as exc:
        hurray.Tensor(b"", hurray.float32, [None]).__dlpack__()
    assert "unresolved" in str(exc.value)

    with pytest.raises(hurray.UnsupportedError):
        hurray.Tensor(b"", hurray.float32, [2, None, 3]).__dlpack__()

    # The native protocol still carries it.
    dynamic = hurray.Tensor(b"", hurray.float32, [None])
    assert hurray.from_hurray(dynamic).shape == (None,)

    # Representable empty shapes export, in both layouts.
    for layout in (None, hurray.ColMajorLayout()):
        kwargs = {} if layout is None else {"layout": layout}
        assert np.from_dlpack(hurray.Tensor(b"", hurray.float32, [0, 4], **kwargs)).shape == (0, 4)

    # And an ordinary tensor is untouched.
    assert np.from_dlpack(hurray.Tensor(bytes(24), hurray.float32, [2, 3])).tolist() == [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ]
