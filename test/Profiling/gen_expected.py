#!/usr/bin/env python3
"""Compute the expected results for the profiling tests in this directory.

Each test checks a small buffer of per-group results (checksums, totals)
instead of its full output. This script recomputes those values on the CPU,
following each shader's algorithm, and writes them into the tests'
`Data: [...]` lines for the Expected* buffers.

FFT.test checks its own results in the shader, so it has nothing here.

Usage:
  python3 gen_expected.py            # rewrite the .test files in place
  python3 gen_expected.py --check    # exit 1 if any .test file is stale

Requires numpy.
"""

import argparse
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
M32 = np.uint64(0xFFFFFFFF)


def hash32(x):
    """The shaders' Hash(): lowbias32, on uint64 arrays holding 32-bit values."""
    x = np.asarray(x, dtype=np.uint64) & M32
    x ^= x >> np.uint64(16)
    x = (x * np.uint64(0x7FEB352D)) & M32
    x ^= x >> np.uint64(15)
    x = (x * np.uint64(0x846CA68B)) & M32
    x ^= x >> np.uint64(16)
    return x


def wrap_sum(values, axis=None):
    """Sum of uint64 values modulo 2^32, like a uint sum in the shader."""
    return (np.sum(values & M32, axis=axis, dtype=np.uint64) & M32)


def matrix_multiply():
    n, block = 1024, 64
    i = np.arange(n, dtype=np.int64)
    a = ((i[:, None] * 7 + i[None, :] * 13 + 3) % 17) - 8  # A[row][k]
    b = ((i[:, None] * 11 + i[None, :] * 5 + 1) % 19) - 9  # B[k][col]
    c = a @ b
    assert np.abs(c).max() < (1 << 24)
    index = np.arange(n * n, dtype=np.uint64).reshape(n, n)
    terms = ((c.astype(np.int64) & 0xFFFFFFFF).astype(np.uint64) * hash32(index)) & M32
    g = n // block
    blocks = terms.reshape(g, block, g, block).transpose(0, 2, 1, 3).reshape(g * g, -1)
    return {"ExpectedGroupHash": wrap_sum(blocks, axis=1)}


def prefix_scan():
    elements, groups = 1 << 24, 256
    e = np.arange(elements, dtype=np.uint64)
    values = (hash32(e) & np.uint64(0xFF)).reshape(groups, -1)
    scanned = np.cumsum(values, axis=1, dtype=np.uint64) & M32
    terms = (scanned * hash32(e).reshape(groups, -1)) & M32
    return {
        "ExpectedGroupSums": scanned[:, -1],
        "ExpectedGroupHash": wrap_sum(terms, axis=1),
    }


def tiled_light_culling():
    width, height, tile, group_tiles = 1920, 1088, 16, 4
    lights, max_per_tile = 4096, 256
    tiles_x, tiles_y = width // tile, height // tile
    groups_x = tiles_x // group_tiles

    # Depth pattern and per-tile bounds.
    y, x = np.mgrid[0:height, 0:width].astype(np.uint64)
    depth = (np.uint64(64) + (hash32(((y >> np.uint64(3)) << np.uint64(8)) | (x >> np.uint64(3))) & np.uint64(511))
             + ((x + y) >> np.uint64(3))).astype(np.int64)
    per_tile = depth.reshape(tiles_y, tile, tiles_x, tile).transpose(0, 2, 1, 3).reshape(tiles_y * tiles_x, -1)
    tmin, tmax = per_tile.min(axis=1), per_tile.max(axis=1)

    # Lights.
    li = np.arange(lights, dtype=np.uint64)
    h1, h2, h3 = hash32(li * 3 + 1), hash32(li * 3 + 2), hash32(li * 3 + 3)
    cx = (h1 % np.uint64(width)).astype(np.int64)
    cy = (h2 % np.uint64(height)).astype(np.int64)
    r = (np.uint64(8) + (h3 & np.uint64(63))).astype(np.int64)
    cz = ((h3 >> np.uint64(8)) % np.uint64(1024)).astype(np.int64)

    t = np.arange(tiles_x * tiles_y)
    x0 = (t % tiles_x) * tile
    y0 = (t // tiles_x) * tile
    dx = np.maximum(np.maximum(x0[:, None] - cx[None, :], 0), cx[None, :] - (x0[:, None] + tile - 1))
    dy = np.maximum(np.maximum(y0[:, None] - cy[None, :], 0), cy[None, :] - (y0[:, None] + tile - 1))
    overlaps = ((dx * dx + dy * dy <= r * r)
                & (cz + r >= tmin[:, None]) & (cz - r <= tmax[:, None]))

    counts = overlaps.sum(axis=1)
    assert counts.max() <= max_per_tile, "a tile's light list would overflow"
    position = np.cumsum(overlaps, axis=1) * overlaps  # 1-based slot in the list
    key = (t[:, None].astype(np.uint64) * np.uint64(lights) + li[None, :]) & M32
    tile_terms = wrap_sum((hash32(key) * position.astype(np.uint64)) & M32, axis=1)
    tile_terms = (tile_terms + ((counts.astype(np.uint64) * hash32(t.astype(np.uint64) ^ np.uint64(0x9E3779B9))) & M32)) & M32

    group = (t // tiles_x // group_tiles) * groups_x + (t % tiles_x) // group_tiles
    result = np.zeros(groups_x * (tiles_y // group_tiles), dtype=np.uint64)
    np.add.at(result, group, tile_terms)
    print(f"  light culling: {counts.mean():.1f} lights per tile on average, max {counts.max()}",
          file=sys.stderr)
    return {"ExpectedGroupHash": result & M32}


CONV_BATCH, CONV_SIZE, CONV_CHANNELS, CONV_TILE = 4, 56, 64, 8
WEIGHT_SALT = np.uint64(0x9E3779B9)


def unpack_int8(packed):
    """uint32 values -> 4 sign-extended bytes each, low byte first."""
    b = (packed[..., None] >> np.uint64(8) * np.arange(4, dtype=np.uint64)) & np.uint64(0xFF)
    return b.astype(np.int64) - (b >= 128) * 256


def unpack_nibbles(packed):
    """uint32 values -> the shaders' Pattern(): 4 integers from -8 to 7."""
    b = (packed[..., None] >> np.uint64(4) * np.arange(4, dtype=np.uint64)) & np.uint64(15)
    return b.astype(np.int64) - 8


def convolution(unpack):
    """Exact 3x3, padding 1 convolution sums, shape (batch, y, x, out channel)."""
    packs = CONV_CHANNELS // 4
    inputs = np.arange(CONV_BATCH * CONV_SIZE * CONV_SIZE * packs, dtype=np.uint64)
    x = unpack(hash32(inputs)).reshape(CONV_BATCH, CONV_SIZE, CONV_SIZE, CONV_CHANNELS)
    weights = np.arange(CONV_CHANNELS * 9 * packs, dtype=np.uint64)
    w = unpack(hash32(weights + WEIGHT_SALT)).reshape(CONV_CHANNELS, 3, 3, CONV_CHANNELS)
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    columns = np.stack([padded[:, ky:ky + CONV_SIZE, kx:kx + CONV_SIZE, :]
                        for ky in range(3) for kx in range(3)], axis=3)
    columns = columns.reshape(-1, 9 * CONV_CHANNELS).astype(np.float64)
    acc = columns @ w.reshape(CONV_CHANNELS, -1).T.astype(np.float64)  # exact: < 2^53
    return acc.astype(np.int64).reshape(CONV_BATCH, CONV_SIZE, CONV_SIZE, CONV_CHANNELS)


def conv_group_hash(terms):
    """Sum per-pixel checksum terms (batch, y, x, k) over each 8x8 tile."""
    t = CONV_SIZE // CONV_TILE
    terms = terms.reshape(CONV_BATCH, t, CONV_TILE, t, CONV_TILE, -1)
    return wrap_sum(terms.transpose(0, 1, 3, 2, 4, 5).reshape(CONV_BATCH * t * t, -1), axis=1)


def convolution_int8():
    acc = convolution(unpack_int8)
    q = np.clip((acc * 3) >> 13, 0, 127).astype(np.uint64)
    packed = (q.reshape(*q.shape[:3], -1, 4) << (np.uint64(8) * np.arange(4, dtype=np.uint64))).sum(axis=-1)
    index = np.arange(packed.size, dtype=np.uint64).reshape(packed.shape)
    return {"ExpectedGroupHash": conv_group_hash((packed * hash32(index)) & M32)}


def convolution_fp16():
    acc = convolution(unpack_nibbles)
    v = (np.clip(acc, 0, 2047) / 64.0).astype(np.float16)
    assert np.array_equal(v.astype(np.float64), np.clip(acc, 0, 2047) / 64.0)
    bits = v.view(np.uint16).astype(np.uint64).reshape(*v.shape[:3], -1, 2)
    pairs = bits[..., 0] | (bits[..., 1] << np.uint64(16))
    index = np.arange(pairs.size, dtype=np.uint64).reshape(pairs.shape)
    return {"ExpectedGroupHash": conv_group_hash((pairs * hash32(index)) & M32)}


TESTS = {
    "MatrixMultiply.test": matrix_multiply,
    "PrefixScan.test": prefix_scan,
    "TiledLightCulling.test": tiled_light_culling,
    "Convolution2D.int8.test": convolution_int8,
    "Convolution2D.fp16.test": convolution_fp16,
}


def format_data(values, indent="      ", per_line=8):
    values = [str(int(v)) for v in values]
    lines = [", ".join(values[i:i + per_line]) for i in range(0, len(values), per_line)]
    return "[\n" + ",\n".join(indent + line for line in lines) + "\n    ]"


def update(text, name, values):
    pattern = re.compile(r"(- Name: " + re.escape(name) + r"\n(?:\s+\w+: [^\n]*\n)*?\s+Data: )\[.*?\]", re.S)
    new, count = pattern.subn(lambda m: m.group(1) + format_data(values), text)
    if count != 1:
        raise SystemExit(f"couldn't find the Data line for {name}")
    return new


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="don't write; exit 1 if stale")
    args = parser.parse_args()

    stale = False
    for file, compute in TESTS.items():
        path = HERE / file
        print(f"{file}", file=sys.stderr)
        text = path.read_text()
        new = text
        for name, values in compute().items():
            new = update(new, name, values)
        if new != text:
            stale = True
            if not args.check:
                path.write_text(new)
    if args.check and stale:
        print("expected values are out of date; run gen_expected.py", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
