"""A layout is an object, not a string (ADR-032).

`t.layout` returns a `hurray.Layout` carrying that layout's parameters — `nnz`,
`strides`, `page_size` — none of which a string could hold. These tests pin the
hierarchy, the value semantics, the three validation tiers that keep a layout
declaration and its buffers in agreement, and the round-trip obligation.
"""

import struct

import numpy as np
import pytest

import hurray


def _dense():
    return hurray.Tensor(bytes(16), hurray.float32, [4])


def _csr_tensor():
    """A 2x2 CSR tensor with two stored values."""
    return hurray.Tensor(
        struct.pack("2f", 5.0, 7.0),
        hurray.float32,
        [2, 2],
        aux_buffers=[struct.pack("2Q", 0, 1), struct.pack("3Q", 0, 1, 2)],
        layout=hurray.CsrLayout(nnz=2),
    )


def _coo_tensor():
    values = np.array([5.0, 7.0], dtype=np.float32)
    indices = np.array([[0, 0], [1, 1]], dtype=np.uint64)
    return hurray.sparse_coo(values, indices, [2, 2])


# ── The hierarchy ─────────────────────────────────────────────────────────────


def test_layout_is_an_object_with_a_name():
    layout = _dense().layout
    assert isinstance(layout, hurray.Layout)
    assert isinstance(layout, hurray.RowMajorLayout)
    assert layout.name == "row_major"
    assert layout.tag == 0x01


def test_every_layout_class_shares_the_base():
    for layout in (
        hurray.RowMajorLayout(),
        hurray.ColMajorLayout(),
        hurray.StridedLayout([4, 1]),
        hurray.TiledLayout([4, 4]),
        hurray.MortonLayout([3, 3]),
        hurray.HilbertLayout(3, 2),
        hurray.CooLayout(nnz=2),
        hurray.CsrLayout(nnz=2),
        hurray.CscLayout(nnz=2),
        hurray.CsfLayout(nnz=2, mode_order=[0, 1, 2]),
        hurray.BlockPagedLayout(16, 64, 0, 2),
        hurray.CompositeLayout("group", 2),
        hurray.PrivateExtensionLayout(0xF0, 7, b""),
        hurray.UnknownLayout(0x0C),
    ):
        assert isinstance(layout, hurray.Layout), layout


def test_the_base_is_not_constructible():
    """There is no layout that is only 'a layout'."""
    with pytest.raises(TypeError):
        hurray.Layout()


def test_buffer_count_separates_virtual_from_unknown():
    assert hurray.RowMajorLayout().buffer_count == 1
    assert hurray.CooLayout(nnz=2).buffer_count == 2
    assert hurray.CsrLayout(nnz=2).buffer_count == 3
    # CSF is rank-dependent: 2 * 3 + 1.
    assert hurray.CsfLayout(nnz=2, mode_order=[0, 1, 2]).buffer_count == 7
    # A composite head owns a *known* zero buffers...
    assert hurray.CompositeLayout("group", 2).buffer_count == 0
    assert hurray.CompositeLayout("group", 2).is_virtual
    # ...where an extension's count is genuinely unknown.
    assert hurray.UnknownLayout(0x0C).buffer_count is None
    assert hurray.PrivateExtensionLayout(0xF0, 7, b"").buffer_count is None


def test_is_dense_tracks_the_addressing_category():
    assert hurray.RowMajorLayout().is_dense
    assert hurray.StridedLayout([4, 1]).is_dense
    assert not hurray.CsrLayout(nnz=2).is_dense
    assert not hurray.BlockPagedLayout(16, 64, 0, 2).is_dense


# ── Value semantics ───────────────────────────────────────────────────────────


def test_layouts_compare_by_value():
    assert hurray.CsrLayout(nnz=4) == hurray.CsrLayout(nnz=4)
    assert hurray.CsrLayout(nnz=4) != hurray.CsrLayout(nnz=5)
    assert hurray.CsrLayout(nnz=4) != hurray.CscLayout(nnz=4)


def test_layouts_hash_consistently_with_equality():
    assert len({hurray.CsrLayout(nnz=4), hurray.CsrLayout(nnz=4)}) == 1
    assert len({hurray.CsrLayout(nnz=4), hurray.CsrLayout(nnz=5)}) == 2
    assert {hurray.CooLayout(nnz=1): "a"}[hurray.CooLayout(nnz=1)] == "a"


def test_a_layout_never_equals_a_string():
    """The lossy comparison this hierarchy replaces stays dead."""
    layout = _dense().layout
    assert layout != "row_major"
    assert "row_major" != layout
    assert layout.name == "row_major"


def test_layout_is_a_fresh_object_but_an_equal_one():
    t = _dense()
    assert t.layout is not t.layout
    assert t.layout == t.layout


def test_layout_is_read_only():
    """Assigning a layout would silently reinterpret the existing buffers."""
    t = _dense()
    with pytest.raises(AttributeError):
        t.layout = hurray.ColMajorLayout()


# ── Every parameter is reachable ──────────────────────────────────────────────


def test_sparse_parameters():
    assert hurray.CooLayout(nnz=7, is_sorted=True).nnz == 7
    assert hurray.CooLayout(nnz=7, is_sorted=True).is_sorted
    assert hurray.CooLayout(nnz=7).is_sorted is False
    assert hurray.CsrLayout(nnz=4).nnz == 4
    assert hurray.CscLayout(nnz=4).nnz == 4

    csf = hurray.CsfLayout(nnz=5, mode_order=[2, 0, 1])
    assert csf.nnz == 5
    assert csf.mode_order == (2, 0, 1)


def test_dense_parameters():
    assert hurray.StridedLayout([4, 1]).strides == (4, 1)
    # Strides are in logical elements and may be negative or zero.
    assert hurray.StridedLayout([0, -1]).strides == (0, -1)
    assert hurray.MortonLayout([3, 3]).morton_bits == (3, 3)
    assert hurray.HilbertLayout(3, 2).hilbert_order == 3
    assert hurray.HilbertLayout(3, 2).hilbert_rank == 2


def test_tiled_parameters_including_nesting():
    flat = hurray.TiledLayout([4, 4], inner_layout="col_major")
    assert flat.tile_shape == (4, 4)
    assert flat.outer_layout == "row_major"
    assert flat.inner_layout == "col_major"
    assert flat.inner_tiled is None
    assert flat.outer_strides is None

    nested = hurray.TiledLayout(
        [64, 64], inner_layout="tiled", inner_tiled=hurray.TiledLayout([8, 8])
    )
    assert nested.inner_tiled.tile_shape == (8, 8)
    assert "inner_tiled=TiledLayout(tile_shape=(8, 8)" in repr(nested)


def test_block_paged_parameters():
    layout = hurray.BlockPagedLayout(
        page_size=16,
        num_pages=64,
        paged_axis=0,
        num_seqs=2,
        kv_role="fused",
        layer_index=3,
        block_table_index_type="uint64",
    )
    assert layout.page_size == 16
    assert layout.num_pages == 64
    assert layout.paged_axis == 0
    assert layout.num_seqs == 2
    assert layout.kv_role == "fused"
    assert layout.layer_index == 3
    assert layout.block_table_index_type == "uint64"


def test_composite_keeps_rule_and_combine_separate():
    overlay = hurray.CompositeLayout("overlay", member_count=3, combine_op="add")
    assert overlay.composition_rule == "overlay"
    assert overlay.combine_op == "add"
    assert overlay.member_count == 3

    # For a non-overlay rule the operation does not apply — it is not merely unset.
    assert hurray.CompositeLayout("partition", 2).combine_op is None
    assert hurray.CompositeLayout("group", 2).combine_op is None


def test_composite_rejects_a_combine_that_cannot_apply():
    with pytest.raises(ValueError):
        hurray.CompositeLayout("group", 2, combine_op="add")
    with pytest.raises(ValueError):
        hurray.CompositeLayout("overlay", 2)


def test_private_and_unknown_are_different_facts():
    private = hurray.PrivateExtensionLayout(0xF0, extension_layout_id=7, extension_data=b"\x01")
    unknown = hurray.UnknownLayout(0x0C, b"\x00\x01")

    assert isinstance(private, hurray.PrivateExtensionLayout)
    assert not isinstance(private, hurray.UnknownLayout)
    assert private.extension_layout_id == 7
    assert private.extension_data == b"\x01"

    assert unknown.tag == 0x0C
    assert unknown.raw_bytes == b"\x00\x01"
    # Both report the same name; isinstance is what tells them apart.
    assert private.name == unknown.name == "extension"


def test_unknown_rejects_a_tag_that_has_a_named_class():
    """Calling a known tag 'unknown' would smuggle a descriptor past every check."""
    with pytest.raises(ValueError) as exc:
        hurray.UnknownLayout(0x07)
    assert "CsrLayout" in str(exc.value)
    with pytest.raises(ValueError):
        hurray.UnknownLayout(0xF0)


# ── Repr ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("layout", "expected"),
    [
        (hurray.RowMajorLayout(), "RowMajorLayout()"),
        (hurray.CsrLayout(nnz=4), "CsrLayout(nnz=4)"),
        (hurray.CooLayout(nnz=2), "CooLayout(nnz=2, is_sorted=False)"),
        (hurray.StridedLayout([4, 1]), "StridedLayout(strides=(4, 1))"),
        (hurray.MortonLayout([3, 3]), "MortonLayout(morton_bits=(3, 3))"),
        (hurray.HilbertLayout(3, 2), "HilbertLayout(hilbert_order=3, hilbert_rank=2)"),
        (
            hurray.CsfLayout(nnz=5, mode_order=[0, 1, 2]),
            "CsfLayout(nnz=5, mode_order=(0, 1, 2))",
        ),
        (
            hurray.CompositeLayout("group", 2),
            "CompositeLayout(composition_rule='group', member_count=2)",
        ),
    ],
)
def test_repr_names_the_class_and_its_fields(layout, expected):
    assert repr(layout) == expected


# ── Authoring ─────────────────────────────────────────────────────────────────


def test_layout_keyword_builds_the_declared_layout():
    csr = _csr_tensor()
    assert csr.layout == hurray.CsrLayout(nnz=2)
    assert csr.nnz == 2
    assert csr.buffer_count == 3


def test_a_layout_string_is_not_accepted():
    """A string cannot carry nnz, so layout='csr' is a request that cannot be honoured."""
    with pytest.raises(TypeError) as exc:
        hurray.Tensor(bytes(16), hurray.float32, [4], layout="csr")
    assert "hurray.Layout" in str(exc.value)


def test_a_non_layout_object_is_rejected():
    with pytest.raises(TypeError):
        hurray.Tensor(bytes(16), hurray.float32, [4], layout=object())


def test_omitting_layout_means_row_major():
    assert _dense().layout == hurray.RowMajorLayout()


# ── Tier 1: shape ─────────────────────────────────────────────────────────────


def test_csr_rejects_a_rank_that_is_not_two():
    with pytest.raises(hurray.InvalidDescriptorError):
        hurray.Tensor(
            bytes(16),
            hurray.float32,
            [2, 2, 2],
            aux_buffers=[bytes(16), bytes(24)],
            layout=hurray.CsrLayout(nnz=2),
        )


def test_strides_must_match_the_rank():
    with pytest.raises(hurray.InvalidDescriptorError):
        hurray.Tensor(bytes(16), hurray.float32, [2, 2], layout=hurray.StridedLayout([1]))


# ── Tier 2: buffer count ──────────────────────────────────────────────────────


def test_too_few_buffers_for_the_layout():
    with pytest.raises(hurray.InvalidDescriptorError) as exc:
        hurray.Tensor(
            struct.pack("2f", 5.0, 7.0),
            hurray.float32,
            [2, 2],
            aux_buffers=[struct.pack("2Q", 0, 1)],  # missing row_ptr
            layout=hurray.CsrLayout(nnz=2),
        )
    assert "3 buffer" in str(exc.value)


def test_quantization_may_not_claim_a_layout_buffer():
    """A scale index of 2 on CSR would designate the row-pointer buffer as scales."""
    with pytest.raises(hurray.InvalidDescriptorError) as exc:
        hurray.Tensor(
            struct.pack("2b", 1, 2),
            hurray.int8,
            [2, 2],
            aux_buffers=[struct.pack("2Q", 0, 1), struct.pack("3Q", 0, 1, 2)],
            layout=hurray.CsrLayout(nnz=2),
            quantization=hurray.PerChannelAffine.symmetric(axis=0, scale_buffer_index=2),
        )
    assert "quantization buffer index 2" in str(exc.value)


# ── Tier 3: buffer size ───────────────────────────────────────────────────────


def test_nnz_is_never_inferred_from_a_short_buffer():
    """CooLayout(nnz=4) with two values raises; it does not quietly become nnz=2."""
    with pytest.raises(hurray.BufferError) as exc:
        hurray.Tensor(
            struct.pack("2f", 5.0, 7.0),
            hurray.float32,
            [2, 2],
            aux_buffers=[struct.pack("8Q", *range(8))],
            layout=hurray.CooLayout(nnz=4),
        )
    assert "values" in str(exc.value)


def test_an_index_buffer_that_is_too_small_is_rejected():
    with pytest.raises(hurray.BufferError) as exc:
        hurray.Tensor(
            struct.pack("2f", 5.0, 7.0),
            hurray.float32,
            [2, 2],
            aux_buffers=[struct.pack("2Q", 0, 1), struct.pack("2Q", 0, 1)],  # row_ptr short
            layout=hurray.CsrLayout(nnz=2),
        )
    assert "row_ptr" in str(exc.value)


def test_over_sized_buffers_are_allowed():
    """Alignment and padding slack are legitimate; only under-sized is a defect."""
    t = hurray.Tensor(
        struct.pack("8f", *range(8)),
        hurray.float32,
        [2, 2],
        aux_buffers=[struct.pack("8Q", *range(8)), struct.pack("8Q", *range(8))],
        layout=hurray.CsrLayout(nnz=2),
    )
    assert t.nnz == 2


def test_a_dense_tensor_still_checks_its_element_count():
    with pytest.raises(hurray.BufferError):
        hurray.Tensor(bytes(4), hurray.float32, [4])


# ── Tier 3: the physical extent, not the element count (issue #340) ───────────


def test_a_morton_buffer_must_hold_the_whole_cube():
    """Morton [3, 3] with 2 bits per dimension addresses 2^4 = 16 slots, so 64 bytes.

    Logical [2, 2] has Morton code 12 and starts at byte 48 — the out-of-bounds read
    Tier 3 exists to prevent, which sizing by the nine logical elements would admit.
    """
    with pytest.raises(hurray.BufferError) as exc:
        hurray.Tensor(
            bytes(36),
            hurray.float32,
            [3, 3],
            layout=hurray.MortonLayout(morton_bits=[2, 2]),
        )
    assert "at least 64" in str(exc.value)

    t = hurray.Tensor(
        bytes(64), hurray.float32, [3, 3], layout=hurray.MortonLayout(morton_bits=[2, 2])
    )
    assert t.layout.name == "morton"


def test_a_tiled_buffer_must_hold_its_padded_tile_grid():
    """[6, 8] in 4x5 tiles is a 2x2 grid of 20-element tiles: 80 elements, 320 bytes."""
    with pytest.raises(hurray.BufferError) as exc:
        hurray.Tensor(
            bytes(192), hurray.float32, [6, 8], layout=hurray.TiledLayout(tile_shape=[4, 5])
        )
    assert "at least 320" in str(exc.value)

    t = hurray.Tensor(
        bytes(320), hurray.float32, [6, 8], layout=hurray.TiledLayout(tile_shape=[4, 5])
    )
    assert t.layout.tile_shape == (4, 5)


def test_a_strided_buffer_must_span_the_reach_of_its_strides():
    """Strides [8, 1] over [3, 4] reach offset 19, so twenty elements — not twelve."""
    with pytest.raises(hurray.BufferError) as exc:
        hurray.Tensor(
            bytes(48), hurray.float32, [3, 4], layout=hurray.StridedLayout(strides=[8, 1])
        )
    assert "at least 80" in str(exc.value)


def test_a_non_empty_morton_control_is_undisturbed():
    """Equal morton_bits that exactly cover the shape need no padding at all."""
    t = hurray.Tensor(
        bytes(64), hurray.float32, [4, 4], layout=hurray.MortonLayout(morton_bits=[2, 2])
    )
    assert t.shape == (4, 4)


# ── Tier 3: an extent too large to name (issue #332) ──────────────────────────


def test_an_overflowing_element_extent_is_still_checked():
    """2^61 pages x 8 slots is 2^64 elements, which no uint64 count holds.

    At 4 bits each that is 2^63 bytes, a requirement a uint64 `byte_size` names
    comfortably — so it must be enforced, not skipped because an intermediate overflowed.
    """
    layout = hurray.BlockPagedLayout(
        page_size=8, num_pages=1 << 61, paged_axis=0, num_seqs=1
    )
    with pytest.raises(hurray.BufferError) as exc:
        hurray.Tensor(
            bytes(8),
            hurray.dtype.int4,
            [16, 1, 1],
            layout=layout,
            aux_buffers=[bytes(8), bytes(8)],
        )
    assert "at least 9223372036854775808" in str(exc.value)


def test_a_requirement_beyond_uint64_is_rejected_as_unsatisfiable():
    """The same extent in float32 needs 2^66 bytes, which no buffer table can declare."""
    layout = hurray.BlockPagedLayout(
        page_size=8, num_pages=1 << 61, paged_axis=0, num_seqs=1
    )
    with pytest.raises(hurray.BufferError) as exc:
        hurray.Tensor(
            bytes(8),
            hurray.float32,
            [16, 1, 1],
            layout=layout,
            aux_buffers=[bytes(8), bytes(8)],
        )
    assert "uint64" in str(exc.value)


def test_an_index_buffer_whose_length_is_data_is_still_skipped():
    """A block table's length is seq_ptr[num_seqs]: not in the descriptor, not checked.

    The rest of the fixture is consistent so that only that one property is on trial:
    two tokens in one sequence need one page of two slots, which is the single block-table
    entry seq_ptr = [0, 1] names.
    """
    layout = hurray.BlockPagedLayout(page_size=2, num_pages=2, paged_axis=0, num_seqs=1)
    t = hurray.Tensor(
        bytes(64),  # 2 pages x 2 slots x (2 x 2 per slot) x 4 bytes
        hurray.float32,
        [2, 2, 2],
        layout=layout,
        aux_buffers=[struct.pack("I", 0), struct.pack("2I", 0, 1)],
    )
    assert t.layout.num_pages == 2


# ── Tier 3: an empty tensor is sized exactly (issue #340) ─────────────────────


def test_an_empty_tensor_is_detected_without_multiplying():
    """[2^32, 2^32, 0] is empty, but its element count overflows before reaching the zero.

    The exactness rule asks the shape whether any dimension is zero, so the four-byte
    buffer is rejected rather than waved through as an unknown extent.
    """
    with pytest.raises(hurray.BufferError) as exc:
        hurray.Tensor(bytes(4), hurray.float32, [1 << 32, 1 << 32, 0])
    assert "exactly 0 for an empty tensor" in str(exc.value)

    assert hurray.Tensor(bytes(0), hurray.float32, [1 << 32, 1 << 32, 0]).shape == (
        1 << 32,
        1 << 32,
        0,
    )


def test_an_empty_tensor_permits_no_unused_storage():
    """data-model.md § Empty Tensors: size 0, and no slack a layout does not require."""
    with pytest.raises(hurray.BufferError) as exc:
        hurray.Tensor(bytes(16), hurray.float32, [0, 2])
    assert "exactly 0 for an empty tensor" in str(exc.value)

    assert hurray.Tensor(bytes(0), hurray.float32, [0, 2]).shape == (0, 2)


def test_an_empty_padded_tensor_pads_nothing():
    """A Morton layout's cube has nothing to address once a dimension is zero."""
    with pytest.raises(hurray.BufferError):
        hurray.Tensor(
            bytes(16), hurray.float32, [0, 2], layout=hurray.MortonLayout(morton_bits=[1, 1])
        )

    t = hurray.Tensor(
        bytes(0), hurray.float32, [0, 2], layout=hurray.MortonLayout(morton_bits=[1, 1])
    )
    assert t.shape == (0, 2)


def test_an_empty_paged_batch_still_carries_its_whole_pool():
    """The one exception the spec names: an extent that survives logical emptiness.

    A page pool is a function of num_pages and page_size, not of shape[0], so a batch
    holding no sequences still declares the whole pool — exactly, not merely at least.
    """
    layout = hurray.BlockPagedLayout(page_size=2, num_pages=2, paged_axis=0, num_seqs=0)
    t = hurray.Tensor(
        bytes(64),  # 2 pages x 2 slots x (2 x 2 per slot) x 4 bytes, batch or no batch
        hurray.float32,
        [0, 2, 2],
        layout=layout,
        aux_buffers=[bytes(0), struct.pack("I", 0)],
    )
    assert t.shape == (0, 2, 2)

    with pytest.raises(hurray.BufferError) as exc:
        hurray.Tensor(
            bytes(128),
            hurray.float32,
            [0, 2, 2],
            layout=layout,
            aux_buffers=[bytes(0), struct.pack("I", 0)],
        )
    assert "exactly 64 for an empty tensor" in str(exc.value)


# ── Sizing arithmetic must not fail open (issues #332, #343) ──────────────────


def test_a_physical_extent_beyond_uint128_is_still_rejected():
    """The checked helper must not overflow on the way to reporting an overflow.

    2^62 pages x 4 slots x 2^31 x 2^31 is exactly 2^126 elements; multiplying that by
    four bytes leaves uint128 itself, which used to panic (or, in a release build, wrap
    to a minimum of zero and accept the four-byte pool).
    """
    layout = hurray.BlockPagedLayout(
        page_size=4,
        num_pages=1 << 62,
        paged_axis=0,
        num_seqs=1,
        block_table_index_type="uint64",
    )
    with pytest.raises(hurray.BufferError) as exc:
        hurray.Tensor(
            bytes(4),
            hurray.float32,
            [1, 1 << 31, 1 << 31],
            layout=layout,
            aux_buffers=[struct.pack("<Q", 0), struct.pack("<2Q", 0, 1)],
        )
    assert "uint64" in str(exc.value)


def test_an_extent_the_implementation_cannot_compute_is_refused():
    """Three logical elements, a representable requirement, and no way to compute it.

    Strides [2^62] over [3] reach element offset 2^63, so the span is 2^63 + 1 bytes of
    uint8 — nameable in a uint64 byte_size. Core carries element offsets in int64, where
    that product overflows, and the answer to "the arithmetic failed" is a refusal, not
    an accepted three-byte buffer (issue #343).
    """
    with pytest.raises(hurray.BufferError) as exc:
        hurray.Tensor(bytes(3), hurray.uint8, [3], layout=hurray.StridedLayout([1 << 62]))
    assert "cannot establish" in str(exc.value)

    # Same class, reached through a logical element count that overflows uint64.
    with pytest.raises(hurray.BufferError):
        hurray.Tensor(bytes(4), hurray.float32, [1 << 32, 1 << 32])


def test_a_zero_page_pool_states_a_real_requirement_of_zero():
    """num_pages = 0 is a requirement of zero bytes, not the absence of a requirement.

    The negative half is what distinguishes the two: were the pool reported as unstated,
    a 16-byte buffer would pass as unchecked slack.
    """
    layout = hurray.BlockPagedLayout(page_size=2, num_pages=0, paged_axis=0, num_seqs=0)
    t = hurray.Tensor(
        bytes(0),
        hurray.float32,
        [0, 2, 2],
        layout=layout,
        aux_buffers=[bytes(0), struct.pack("I", 0)],
    )
    assert t.layout.num_pages == 0

    with pytest.raises(hurray.BufferError) as exc:
        hurray.Tensor(
            bytes(16),
            hurray.float32,
            [0, 2, 2],
            layout=layout,
            aux_buffers=[bytes(0), struct.pack("I", 0)],
        )
    assert "exactly 0 for an empty tensor" in str(exc.value)


def test_an_unresolved_dimension_is_not_an_enormous_one():
    """DYNAMIC is 0xFFFF...FFFF on the wire, and multiplying it in reports a requirement
    no buffer could ever meet — where the truth is that the extent is not known yet."""
    layout = hurray.BlockPagedLayout(page_size=2, num_pages=1, paged_axis=0, num_seqs=1)
    t = hurray.Tensor(
        bytes(8),
        hurray.float32,
        [1, None, 1],
        layout=layout,
        aux_buffers=[struct.pack("<I", 0), struct.pack("<2I", 0, 1)],
    )
    assert t.shape == (1, None, 1)

    # Resolved to 1, the same eight bytes are exactly the pool: 1 page x 2 slots x 4.
    assert hurray.Tensor(
        bytes(8),
        hurray.float32,
        [1, 1, 1],
        layout=layout,
        aux_buffers=[struct.pack("<I", 0), struct.pack("<2I", 0, 1)],
    ).shape == (1, 1, 1)

    # Resolved to 2, eight bytes is half of what the pool needs.
    with pytest.raises(hurray.BufferError):
        hurray.Tensor(
            bytes(8),
            hurray.float32,
            [1, 2, 1],
            layout=layout,
            aux_buffers=[struct.pack("<I", 0), struct.pack("<2I", 0, 1)],
        )


# ── The storage width comes from the extension section (issue #340) ───────────


def _int24():
    return hurray.ExtensionType(bit_width=24, is_signed=True)


def test_a_padded_extension_buffer_is_sized_by_the_section():
    """A Morton cube of 16 slots at 3 bytes each is 48, not the 27 nine elements take."""
    dtype = hurray.Dtype.from_tag(0xF2)
    with pytest.raises(hurray.BufferError) as exc:
        hurray.Tensor(
            bytes(27),
            dtype,
            [3, 3],
            extension_type=_int24(),
            layout=hurray.MortonLayout(morton_bits=[2, 2]),
        )
    assert "at least 48" in str(exc.value)

    t = hurray.Tensor(
        bytes(48),
        dtype,
        [3, 3],
        extension_type=_int24(),
        layout=hurray.MortonLayout(morton_bits=[2, 2]),
    )
    assert t.shape == (3, 3)


def test_an_empty_paged_extension_pool_is_sized_by_the_section():
    """The exactness rule must use the real width too, or it rejects a correct pool."""
    dtype = hurray.Dtype.from_tag(0xF2)
    layout = hurray.BlockPagedLayout(page_size=2, num_pages=2, paged_axis=0, num_seqs=0)
    t = hurray.Tensor(
        bytes(48),  # 2 pages x 2 slots x (2 x 2 per slot) x 3 bytes
        dtype,
        [0, 2, 2],
        extension_type=_int24(),
        layout=layout,
        aux_buffers=[b"", struct.pack("I", 0)],
    )
    assert t.shape == (0, 2, 2)

    with pytest.raises(hurray.BufferError):
        hurray.Tensor(
            bytes(0),
            dtype,
            [0, 2, 2],
            extension_type=_int24(),
            layout=layout,
            aux_buffers=[b"", struct.pack("I", 0)],
        )


# ── A stride vector must address the buffer it is given ───────────────────────


def test_a_layout_reaching_before_the_buffer_is_rejected():
    """Negative strides are valid in the format, but need a byte_offset to start from.

    `hurray.Tensor` places element [0, ..., 0] at byte 0, so strides [-1] over [2] put
    logical element 1 four bytes before the buffer however large the buffer is.
    """
    with pytest.raises(hurray.InvalidDescriptorError) as exc:
        hurray.Tensor(bytes(8), hurray.float32, [2], layout=hurray.StridedLayout([-1]))
    assert "before the start of the buffer" in str(exc.value)


def test_a_reversed_axis_of_extent_one_reaches_nothing():
    """A negative stride on a singleton axis is unobservable, and stays accepted."""
    t = hurray.Tensor(bytes(4), hurray.float32, [1], layout=hurray.StridedLayout([-1]))
    assert t.shape == (1,)


def test_a_broadcast_tensor_is_sized_by_its_physical_extent():
    """A zero stride stores one element for every index along its axis.

    The element count says eight bytes; the layout stores four. Sizing by the element
    count rejected a valid broadcast descriptor outright.
    """
    t = hurray.Tensor(bytes(4), hurray.float32, [2], layout=hurray.StridedLayout([0]))
    assert t.shape == (2,)

    # Partially broadcast: [3, 4] with strides [0, 1] spans four elements, not twelve.
    t = hurray.Tensor(
        bytes(16), hurray.float32, [3, 4], layout=hurray.StridedLayout([0, 1])
    )
    assert t.shape == (3, 4)


# ── A sparse layout cannot store what the shape cannot hold (#347) ────────────


def test_a_zero_dimension_sizes_an_empty_tensor_wherever_it_sits():
    """Row-major strides are products of the trailing dimensions, so a leading zero used
    to overflow on the way to an answer that needs no arithmetic: zero."""
    for dims in ([0, 1 << 32, 1 << 32], [1 << 32, 0, 1 << 32], [1 << 32, 1 << 32, 0]):
        for layout in (None, hurray.ColMajorLayout(), hurray.TiledLayout([1, 1, 1])):
            kwargs = {} if layout is None else {"layout": layout}
            t = hurray.Tensor(b"", hurray.float32, dims, **kwargs)
            assert t.size == 0
            assert t.shape == tuple(dims)

        # And storage slack is still refused for all of them.
        with pytest.raises(hurray.BufferError):
            hurray.Tensor(bytes(16), hurray.float32, dims)


def test_a_dynamic_dimension_beside_a_zero_is_still_empty():
    """An unresolved dimension cannot add a coordinate to a shape that has none."""
    with pytest.raises(hurray.InvalidDescriptorError) as exc:
        hurray.Tensor(
            struct.pack("f", 1.0),
            hurray.float32,
            [0, None],
            layout=hurray.CooLayout(nnz=1),
            aux_buffers=[struct.pack("<2Q", 0, 0)],
        )
    assert "no coordinates at all" in str(exc.value)

    # Dynamic without a zero is a different thing: the bound is unknown, not violated.
    t = hurray.Tensor(
        struct.pack("f", 1.0),
        hurray.float32,
        [2, None],
        layout=hurray.CooLayout(nnz=1),
        aux_buffers=[struct.pack("<2Q", 0, 0)],
    )
    assert t.nnz == 1


def test_an_empty_sparse_tensor_cannot_claim_a_stored_entry():
    """An empty tensor has no coordinates, so nnz MUST be 0 (ADR-007 decision 6).

    The buffer-size rules cannot catch this on their own: an empty tensor's data buffer
    is sized to exactly zero bytes, so `nnz = 1` was satisfied by an empty values buffer
    and `t.values` handed out a one-element view of nothing.
    """
    for layout, aux in (
        (hurray.CooLayout(nnz=1), [struct.pack("<2Q", 0, 0)]),
        (hurray.CsrLayout(nnz=1), [struct.pack("<Q", 0), struct.pack("<Q", 0)]),
        (hurray.CscLayout(nnz=1), [struct.pack("<Q", 0), struct.pack("<Q", 0)]),
    ):
        with pytest.raises(hurray.InvalidDescriptorError) as exc:
            hurray.Tensor(b"", hurray.float32, [0, 2], layout=layout, aux_buffers=aux)
        assert "stored entr" in str(exc.value)

        # A four-byte values buffer does not rescue it either: the shape, not the
        # buffer, is what makes the claim impossible — and this is the form no
        # buffer-size rule could ever have caught.
        with pytest.raises(hurray.InvalidDescriptorError):
            hurray.Tensor(
                struct.pack("f", 1.0),
                hurray.float32,
                [0, 2],
                layout=layout,
                aux_buffers=aux,
            )


def test_an_empty_sparse_tensor_with_no_stored_entries_is_valid():
    t = hurray.Tensor(
        b"", hurray.float32, [0, 2], layout=hurray.CooLayout(nnz=0), aux_buffers=[b""]
    )
    assert t.shape == (0, 2) and t.nnz == 0


def test_nnz_cannot_exceed_the_coordinates_the_shape_offers():
    """coo.md forbids duplicate coordinates, so five entries need five places."""
    with pytest.raises(hurray.InvalidDescriptorError) as exc:
        hurray.Tensor(
            struct.pack("5f", *range(5)),
            hurray.float32,
            [2, 2],
            layout=hurray.CooLayout(nnz=5),
            aux_buffers=[struct.pack("<10Q", *range(10))],
        )
    assert "coordinate" in str(exc.value)

    # One entry per coordinate is the boundary, and it is valid — with the four
    # coordinates of a 2x2 tensor, not eight ascending integers three of which are
    # outside it. A positive control should not lean on coordinate contents going
    # unchecked.
    t = hurray.Tensor(
        struct.pack("4f", *range(4)),
        hurray.float32,
        [2, 2],
        layout=hurray.CooLayout(nnz=4),
        aux_buffers=[struct.pack("<8Q", 0, 0, 0, 1, 1, 0, 1, 1)],
    )
    assert t.nnz == 4


# ── An empty tensor is empty whatever its tiling (#289 does not reach it) ─────


def test_an_empty_tile_grid_needs_no_storage_whatever_its_strides():
    """A strided tile grid over an empty tensor has no tiles to place.

    The unresolved question in #289 is where *non-empty* tiles sit; it does not reach a
    grid with none, so the extent is zero and the descriptor is valid. Sizing must not
    depend on the tiling subtype for a tensor that addresses nothing.
    """
    for strides in ([-1, 1], [4, 1], [1, 1]):
        layout = hurray.TiledLayout([1, 1], outer_layout="strided", outer_strides=strides)
        t = hurray.Tensor(b"", hurray.float32, [0, 2], layout=layout)
        assert t.size == 0 and t.shape == (0, 2)

        # Still exactly zero: an empty tensor permits no unused storage.
        with pytest.raises(hurray.BufferError):
            hurray.Tensor(bytes(16), hurray.float32, [0, 2], layout=layout)

    # A strided *inner* layout, the other half of the same question.
    inner = hurray.TiledLayout([1, 1], inner_layout="strided", inner_strides=[1, 1])
    assert hurray.Tensor(b"", hurray.float32, [0, 2], layout=inner).size == 0


# ── An extent the spec does not state is not a smaller extent (#289, #291) ────


def test_a_tiled_grid_whose_extent_is_unstated_is_refused():
    """A strided tile grid addresses positions no logical element count predicts.

    `outer_strides = [4, 1]` over [3, 3] in 2x2 tiles puts logical [2, 2] at element
    offset 20 — byte 80 — so reading it needs 84 bytes where the element count implies
    36. The specification states no buffer extent for this descriptor (#289), and the
    logical count is not a floor that can stand in for one.
    """
    layout = hurray.TiledLayout([2, 2], outer_layout="strided", outer_strides=[4, 1])
    with pytest.raises(hurray.BufferError) as exc:
        hurray.Tensor(bytes(64), hurray.float32, [3, 3], layout=layout)
    assert "cannot establish" in str(exc.value)

    # Nor does more storage help: the extent is unknown, not merely larger.
    with pytest.raises(hurray.BufferError):
        hurray.Tensor(bytes(4096), hurray.float32, [3, 3], layout=layout)


def test_a_tiled_grid_reaching_before_the_buffer_is_refused():
    """A negative outer stride puts tile [1, 0] one element before the origin."""
    layout = hurray.TiledLayout([1, 1], outer_layout="strided", outer_strides=[-1, 1])
    with pytest.raises(hurray.BufferError):
        hurray.Tensor(bytes(16), hurray.float32, [2, 2], layout=layout)


def test_an_ordinary_tiled_layout_is_undisturbed():
    """The control: a tile grid the specification does size, which still validates."""
    t = hurray.Tensor(
        bytes(320), hurray.float32, [6, 8], layout=hurray.TiledLayout([4, 5])
    )
    assert t.shape == (6, 8)
    with pytest.raises(hurray.BufferError):
        hurray.Tensor(bytes(192), hurray.float32, [6, 8], layout=hurray.TiledLayout([4, 5]))


# ── A component view must have an established extent ──────────────────────────


def test_a_pointer_array_needs_its_dimension_resolved():
    """row_ptr holds one entry per row plus one, so an unresolved row count has no shape.

    DYNAMIC is u64::MAX on the wire, so the addition wrapped to zero in a release build
    and panicked in a debug one — handing back a zero-length view of a buffer that is
    supposed to describe the rows of the tensor.
    """
    csr = hurray.Tensor(
        b"",
        hurray.float32,
        [None, 2],
        layout=hurray.CsrLayout(nnz=0),
        aux_buffers=[b"", struct.pack("<2Q", 0, 0)],
    )
    with pytest.raises(hurray.InvalidDescriptorError) as exc:
        csr.row_ptr
    assert "still dynamic" in str(exc.value)

    csc = hurray.Tensor(
        b"",
        hurray.float32,
        [2, None],
        layout=hurray.CscLayout(nnz=0),
        aux_buffers=[b"", struct.pack("<2Q", 0, 0)],
    )
    with pytest.raises(hurray.InvalidDescriptorError):
        csc.col_ptr

    # Resolved, the same accessor works: three entries for two rows.
    resolved = hurray.Tensor(
        b"",
        hurray.float32,
        [2, 2],
        layout=hurray.CsrLayout(nnz=0),
        aux_buffers=[b"", struct.pack("<3Q", 0, 0, 0)],
    )
    assert resolved.row_ptr.shape == (3,)


def test_an_undersized_csf_component_is_rejected():
    """CSF states three of its 2*rank+1 sizes, and each is a negative control."""
    # A conforming tree for the coordinates (0, 0, 0) and (0, 0, 1): each pos array
    # delimits the nodes of the level below it, and the leaf crd holds one entry per
    # stored value (csf.md § Storage Invariants). A positive control has to be a real
    # representation, not merely the right buffer lengths.
    rank3 = [2, 2, 2]
    ok = [
        struct.pack("2f", 1.0, 2.0),  # values: nnz = 2
        struct.pack("<2Q", 0, 1),  # pos_0: the root delimits one level-0 node
        struct.pack("<Q", 0),  # crd_0: that node's coordinate
        struct.pack("<2Q", 0, 1),  # pos_1: one node, delimiting one child
        struct.pack("<Q", 0),  # crd_1
        struct.pack("<2Q", 0, 2),  # pos_2: one node, delimiting two leaves
        struct.pack("<2Q", 0, 1),  # crd_2 (leaf): one entry per stored value
    ]
    layout = hurray.CsfLayout(nnz=2, mode_order=[0, 1, 2])
    t = hurray.Tensor(ok[0], hurray.float32, rank3, layout=layout, aux_buffers=ok[1:])
    assert t.layout.nnz == 2

    # Each of the three sizes the descriptor states, one entry short — and the message
    # must name the component that is short, not merely raise.
    for index, short, role in (
        (0, struct.pack("f", 1.0), "values"),
        (1, struct.pack("<Q", 0), "pos"),
        (6, struct.pack("<Q", 0), "crd"),
    ):
        buffers = list(ok)
        buffers[index] = short
        with pytest.raises(hurray.BufferError) as exc:
            hurray.Tensor(
                buffers[0], hurray.float32, rank3, layout=layout, aux_buffers=buffers[1:]
            )
        assert f"buffer {index} ({role})" in str(exc.value)


# ── Composite authoring ───────────────────────────────────────────────────────


def test_a_composite_layout_cannot_be_given_to_tensor():
    with pytest.raises(hurray.UnsupportedError) as exc:
        hurray.Tensor(bytes(16), hurray.float32, [4], layout=hurray.CompositeLayout("group", 2))
    assert "owns no buffers" in str(exc.value)


# ── The generic buffer accessor ───────────────────────────────────────────────


def test_buffer_returns_a_uint8_view_of_the_declared_size():
    csr = _csr_tensor()
    assert csr.buffer(0).shape == (8,)  # 2 float32 values
    assert csr.buffer(1).shape == (16,)  # 2 uint64 column indices
    assert csr.buffer(2).shape == (24,)  # 3 uint64 row pointers
    assert csr.buffer(0).dtype == hurray.uint8


def test_buffer_reaches_a_csf_tensors_levels():
    """CSF has 2*rank+1 buffers and no named accessors for them."""
    nnz = 4
    values = struct.pack("4f", 1.0, 2.0, 3.0, 4.0)
    pos_0 = struct.pack("2Q", 0, 2)
    crd_0 = struct.pack("2Q", 0, 1)
    pos_1 = struct.pack("3Q", 0, 2, 3)
    crd_1 = struct.pack("3Q", 0, 2, 1)
    pos_2 = struct.pack("4Q", 0, 1, 2, 4)
    crd_2 = struct.pack("4Q", 1, 3, 0, 2)

    t = hurray.Tensor(
        values,
        hurray.float32,
        [2, 3, 4],
        aux_buffers=[pos_0, crd_0, pos_1, crd_1, pos_2, crd_2],
        layout=hurray.CsfLayout(nnz=nnz, mode_order=[0, 1, 2]),
    )
    assert t.layout.mode_order == (0, 1, 2)
    assert t.buffer_count == 7
    assert t.buffer(6).shape == (32,)  # leaf crd: nnz uint64 entries


def test_buffer_rejects_an_index_that_does_not_exist():
    with pytest.raises(IndexError):
        _dense().buffer(1)


# ── Round-trip obligation ─────────────────────────────────────────────────────


def test_a_tensor_can_be_rebuilt_from_its_own_layout():
    """Handing a tensor's own layout back to the constructor reproduces it."""
    values = struct.pack("2f", 5.0, 7.0)
    col_indices = struct.pack("2Q", 0, 1)
    row_ptr = struct.pack("3Q", 0, 1, 2)
    original = _csr_tensor()

    rebuilt = hurray.Tensor(
        values,
        original.dtype,
        list(original.shape),
        aux_buffers=[col_indices, row_ptr],
        layout=original.layout,
        quantization=original.quantization,
        statistics=original.statistics,
        shard=original.shard,
    )
    assert rebuilt.layout == original.layout
    assert rebuilt.nnz == original.nnz
    assert rebuilt.buffer_count == original.buffer_count


def test_a_coo_tensor_round_trips_through_its_layout():
    original = _coo_tensor()
    assert original.layout == hurray.CooLayout(nnz=2, is_sorted=original.layout.is_sorted)

    rebuilt = hurray.Tensor(
        struct.pack("2f", 5.0, 7.0),
        original.dtype,
        list(original.shape),
        aux_buffers=[struct.pack("4Q", 0, 0, 1, 1)],
        layout=original.layout,
    )
    assert rebuilt.layout == original.layout


def test_an_unknown_layout_survives_a_rebuild():
    """A permissive relay must be able to write back what it decoded."""
    layout = hurray.UnknownLayout(0x0C, b"\x01\x02")
    t = hurray.Tensor(bytes(16), hurray.float32, [4], layout=layout)
    assert t.layout == layout
    assert t.layout.raw_bytes == b"\x01\x02"
