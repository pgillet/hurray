"""
What a descriptor promises its consumer, and where the promise is checked.

A descriptor is not a description of bytes that exist: it is a promise about bytes
a consumer is about to read — this layout, this many buffers, each this large. A
descriptor that breaks the promise still encodes and decodes cleanly, so the only
place to catch it is where it is built.

``hurray.Tensor`` checks three tiers: shape, buffer count, and buffer size. This
example walks the ones a producer is most likely to get wrong.

Run with:

    python hurray-python/examples/descriptor_validation.py
"""

import struct

import hurray


def rejected(label, build):
    """Call ``build``, print the rejection, and insist there was one."""
    try:
        build()
    except (hurray.InvalidDescriptorError, hurray.BufferError) as e:
        print(f"  {label}:\n    {type(e).__name__}: {e}")
        return
    raise AssertionError(f"{label} was accepted, and should not have been")


# ── Tier 2: the buffer table holds what the layout names ──────────────────────

print("=== A layout names its buffers ===")

rejected(
    "CSR with no row_ptr",
    lambda: hurray.Tensor(
        struct.pack("2f", 5.0, 7.0),
        hurray.float32,
        [2, 2],
        aux_buffers=[struct.pack("2Q", 0, 1)],
        layout=hurray.CsrLayout(nnz=2),
    ),
)

# The bound is a minimum, not an equality: a quantized CSR tensor carries its scale
# buffer in the entries above the three the layout claims.
csr = hurray.Tensor(
    struct.pack("2b", 1, 2),
    hurray.int8,
    [2, 2],
    aux_buffers=[struct.pack("2Q", 0, 1), struct.pack("3Q", 0, 1, 2), struct.pack("2f", 0.5, 0.25)],
    layout=hurray.CsrLayout(nnz=2),
    quantization=hurray.PerChannelAffine.symmetric(axis=0, scale_buffer_index=3),
)
print(f"  four buffers, scales at index 3: accepted (buffer_count={csr.buffer_count})")

rejected(
    "the same scales pointed at CSR's row_ptr",
    lambda: hurray.Tensor(
        struct.pack("2b", 1, 2),
        hurray.int8,
        [2, 2],
        aux_buffers=[struct.pack("2Q", 0, 1), struct.pack("3Q", 0, 1, 2)],
        layout=hurray.CsrLayout(nnz=2),
        quantization=hurray.PerChannelAffine.symmetric(axis=0, scale_buffer_index=2),
    ),
)

# ── Tier 3: a buffer is sized by its physical extent ──────────────────────────

print("\n=== A padded layout holds more slots than elements ===")

# Morton [3, 3] with two bits per dimension addresses the whole 4x4 cube: 16 slots.
# Logical [2, 2] has Morton code 12, so a consumer reads it at byte 48 — past the end
# of the 36 bytes nine float32 elements would occupy.
rejected(
    "Morton [3, 3] with nine elements' worth of bytes",
    lambda: hurray.Tensor(
        bytes(36), hurray.float32, [3, 3], layout=hurray.MortonLayout(morton_bits=[2, 2])
    ),
)

morton = hurray.Tensor(
    bytes(64), hurray.float32, [3, 3], layout=hurray.MortonLayout(morton_bits=[2, 2])
)
print(f"  64 bytes (16 slots): accepted, shape={morton.shape}")

# A 6x8 tensor in 4x5 tiles is a 2x2 grid of whole 20-element tiles: 80 elements.
rejected(
    "tiled [6, 8] in 4x5 tiles sized by its 48 elements",
    lambda: hurray.Tensor(
        bytes(192), hurray.float32, [6, 8], layout=hurray.TiledLayout(tile_shape=[4, 5])
    ),
)

tiled = hurray.Tensor(
    bytes(320), hurray.float32, [6, 8], layout=hurray.TiledLayout(tile_shape=[4, 5])
)
print(f"  320 bytes (80 slots): accepted, tile_shape={tiled.layout.tile_shape}")

# Slack above the requirement is legitimate — alignment and padding are real.
print(f"  128 bytes for a 24-byte row-major tensor: {hurray.Tensor(bytes(128), hurray.float32, [2, 3]).shape}")

# ── The one place slack is not allowed ────────────────────────────────────────

print("\n=== An empty tensor is sized exactly ===")

rejected(
    "an empty tensor declaring 16 bytes it cannot use",
    lambda: hurray.Tensor(bytes(16), hurray.float32, [0, 2]),
)
print(f"  zero bytes: accepted, shape={hurray.Tensor(bytes(0), hurray.float32, [0, 2]).shape}")

# The exception the spec names: a block-paged page_pool is a function of num_pages
# and page_size rather than of shape[0], so it survives a batch with no sequences --
# 2 pages x 2 slots x (2 x 2 per slot) x 4 bytes = 64, batch or no batch.
paged = hurray.BlockPagedLayout(page_size=2, num_pages=2, paged_axis=0, num_seqs=0)
empty_batch = hurray.Tensor(
    bytes(64),
    hurray.float32,
    [0, 2, 2],
    layout=paged,
    aux_buffers=[bytes(0), struct.pack("I", 0)],
)
print(f"  an empty paged batch still carries its whole pool: shape={empty_batch.shape}")

# ── What is not checked ───────────────────────────────────────────────────────

print("\n=== What a validator cannot know ===")

# A block table's length is seq_ptr[num_seqs] — a value in the data, not in the
# descriptor. Nothing here states it, so nothing here checks it.
pool = hurray.Tensor(
    bytes(64),
    hurray.float32,
    [4, 2, 2],
    layout=hurray.BlockPagedLayout(page_size=2, num_pages=2, paged_axis=0, num_seqs=1),
    aux_buffers=[bytes(4), struct.pack("2I", 0, 1)],
)
print(f"  a 4-byte block table passes: its length is data (num_pages={pool.layout.num_pages})")
print("  a private layout or quantization scheme: only its definer knows the sizes")
