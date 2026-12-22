#!/usr/bin/env python3
"""Compute the expected results for the profiling tests in this directory.

Each test checks a small buffer of per-group results (checksums, totals)
instead of its full output. This script recomputes those values on the CPU,
following each shader's algorithm, and writes them into the tests'
`Data: [...]` lines for the Expected* buffers.

FFT.test checks its own results in the shader, so it has nothing here.
For ComputeSkinning.test it also generates the bone palette (an input).

Tests named <Name>.naive.test and <Name>.optimized.test are pairs that compute
the same thing, naively and hand-optimized. They get the same expected values,
and --check also fails if they differ anywhere but their OPTIMIZED line.

Usage:
  python3 gen_expected.py            # rewrite the .test files in place
  python3 gen_expected.py --check    # exit 1 if any .test file is stale

Requires numpy. If texture2ddecoder is installed (pip install
texture2ddecoder), the BC1 and BC7 encoders' output is also decoded with it,
as an independent check of the formats.
"""

import argparse
import functools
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
    n, block = 1536, 64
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
    lights, max_per_tile = 32768, 256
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

    def cull(t):
        """Light counts and checksum terms of the tiles t."""
        x0 = (t % tiles_x) * tile
        y0 = (t // tiles_x) * tile
        dx = np.maximum(np.maximum(x0[:, None] - cx[None, :], 0), cx[None, :] - (x0[:, None] + tile - 1))
        dy = np.maximum(np.maximum(y0[:, None] - cy[None, :], 0), cy[None, :] - (y0[:, None] + tile - 1))
        overlaps = ((dx * dx + dy * dy <= r * r)
                    & (cz + r >= tmin[t, None]) & (cz - r <= tmax[t, None]))
        counts = overlaps.sum(axis=1)
        position = np.cumsum(overlaps, axis=1) * overlaps  # 1-based slot in the list
        key = (t[:, None].astype(np.uint64) * np.uint64(lights) + li[None, :]) & M32
        terms = wrap_sum((hash32(key) * position.astype(np.uint64)) & M32, axis=1)
        terms = (terms + ((counts.astype(np.uint64) * hash32(t.astype(np.uint64) ^ np.uint64(0x9E3779B9))) & M32)) & M32
        return counts, terms

    # In chunks of tiles, since each needs a tiles x lights table.
    t = np.arange(tiles_x * tiles_y)
    chunks = [cull(t[i:i + 256]) for i in range(0, len(t), 256)]
    counts = np.concatenate([c for c, _ in chunks])
    tile_terms = np.concatenate([terms for _, terms in chunks])
    assert counts.max() <= max_per_tile, "a tile's light list would overflow"

    group = (t // tiles_x // group_tiles) * groups_x + (t % tiles_x) // group_tiles
    result = np.zeros(groups_x * (tiles_y // group_tiles), dtype=np.uint64)
    np.add.at(result, group, tile_terms)
    print(f"  light culling: {counts.mean():.1f} lights per tile on average, max {counts.max()}",
          file=sys.stderr)
    return {"ExpectedGroupHash": result & M32}


CONV_SIZE, CONV_CHANNELS, CONV_TILE = 56, 64, 8
INT8_BATCH, FP16_BATCH = 48, 24  # images in each test
WEIGHT_SALT = np.uint64(0x9E3779B9)


def unpack_int8(packed):
    """uint32 values -> 4 sign-extended bytes each, low byte first."""
    b = (packed[..., None] >> np.uint64(8) * np.arange(4, dtype=np.uint64)) & np.uint64(0xFF)
    return b.astype(np.int64) - (b >= 128) * 256


def unpack_nibbles(packed):
    """uint32 values -> the shaders' Pattern(): 4 integers from -8 to 7."""
    b = (packed[..., None] >> np.uint64(4) * np.arange(4, dtype=np.uint64)) & np.uint64(15)
    return b.astype(np.int64) - 8


def convolution(unpack, batch):
    """Exact 3x3, padding 1 convolution sums, shape (batch, y, x, out channel)."""
    packs = CONV_CHANNELS // 4
    inputs = np.arange(batch * CONV_SIZE * CONV_SIZE * packs, dtype=np.uint64)
    x = unpack(hash32(inputs)).reshape(batch, CONV_SIZE, CONV_SIZE, CONV_CHANNELS)
    weights = np.arange(CONV_CHANNELS * 9 * packs, dtype=np.uint64)
    w = unpack(hash32(weights + WEIGHT_SALT)).reshape(CONV_CHANNELS, 3, 3, CONV_CHANNELS)
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    columns = np.stack([padded[:, ky:ky + CONV_SIZE, kx:kx + CONV_SIZE, :]
                        for ky in range(3) for kx in range(3)], axis=3)
    columns = columns.reshape(-1, 9 * CONV_CHANNELS).astype(np.float64)
    acc = columns @ w.reshape(CONV_CHANNELS, -1).T.astype(np.float64)  # exact: < 2^53
    return acc.astype(np.int64).reshape(batch, CONV_SIZE, CONV_SIZE, CONV_CHANNELS)


def conv_group_hash(terms):
    """Sum per-pixel checksum terms (batch, y, x, k) over each 8x8 tile."""
    t = CONV_SIZE // CONV_TILE
    batch = terms.shape[0]
    terms = terms.reshape(batch, t, CONV_TILE, t, CONV_TILE, -1)
    return wrap_sum(terms.transpose(0, 1, 3, 2, 4, 5).reshape(batch * t * t, -1), axis=1)


def convolution_int8():
    acc = convolution(unpack_int8, INT8_BATCH)
    q = np.clip((acc * 3) >> 13, 0, 127).astype(np.uint64)
    packed = (q.reshape(*q.shape[:3], -1, 4) << (np.uint64(8) * np.arange(4, dtype=np.uint64))).sum(axis=-1)
    index = np.arange(packed.size, dtype=np.uint64).reshape(packed.shape)
    return {"ExpectedGroupHash": conv_group_hash((packed * hash32(index)) & M32)}


def convolution_fp16():
    acc = convolution(unpack_nibbles, FP16_BATCH)
    v = (np.clip(acc, 0, 2047) / 64.0).astype(np.float16)
    assert np.array_equal(v.astype(np.float64), np.clip(acc, 0, 2047) / 64.0)
    bits = v.view(np.uint16).astype(np.uint64).reshape(*v.shape[:3], -1, 2)
    pairs = bits[..., 0] | (bits[..., 1] << np.uint64(16))
    index = np.arange(pairs.size, dtype=np.uint64).reshape(pairs.shape)
    return {"ExpectedGroupHash": conv_group_hash((pairs * hash32(index)) & M32)}


def h32(x):
    """Scalar version of the shaders' Hash()."""
    x &= 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    x ^= x >> 16
    return x


def rotr(x, n):
    return ((x >> n) | (x << (32 - n))) & 0xFFFFFFFF


def sha256():
    import hashlib
    import struct
    groups, threads, nonces = 256, 64, 768
    fixed = [h32(i) for i in range(4, 13)]
    hits = np.zeros(groups, dtype=np.uint64)
    check = np.zeros(groups, dtype=np.uint64)
    for g in range(groups):
        h = c = 0
        for t in range(threads):
            for n in range(nonces):
                words = [0x484C534C, 0x70657266, g, (g * threads + t) * nonces + n] + fixed
                d = struct.unpack(">8I", hashlib.sha256(struct.pack(">13I", *words)).digest())
                h += d[0] < 0x00400000
                c += d[0] ^ rotr(d[7], 7) ^ d[3]
        hits[g], check[g] = h, c & 0xFFFFFFFF
    return {"ExpectedGroupHits": hits, "ExpectedGroupHash": check}


def x25519_scalar_mult(k, u):
    """RFC 7748 X25519, straight from the RFC's pseudocode."""
    p = 2**255 - 19
    k &= ~7
    k &= ~(1 << 255)
    k |= 1 << 254
    x1, x2, z2, x3, z3, swap = u, 1, 0, u, 1, 0
    for t in range(254, -1, -1):
        bit = (k >> t) & 1
        swap ^= bit
        if swap:
            x2, x3, z2, z3 = x3, x2, z3, z2
        swap = bit
        a, b = (x2 + z2) % p, (x2 - z2) % p
        aa, bb = a * a % p, b * b % p
        e = (aa - bb) % p
        c, d = (x3 + z3) % p, (x3 - z3) % p
        da, cb = d * a % p, c * b % p
        x3 = (da + cb) ** 2 % p
        z3 = x1 * (da - cb) ** 2 % p
        x2 = aa * bb % p
        z2 = e * (aa + 121665 * e) % p
    if swap:
        x2, x3, z2, z3 = x3, x2, z3, z2
    return x2 * pow(z2, p - 2, p) % p


def x25519():
    # RFC 7748 section 5.2 test vector.
    k = int.from_bytes(bytes.fromhex("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4"), "little")
    u = int.from_bytes(bytes.fromhex("e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c"), "little")
    u &= (1 << 255) - 1
    want = "c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552"
    assert x25519_scalar_mult(k, u).to_bytes(32, "little").hex() == want
    out = []
    for t in range(256):
        k = sum(h32(t * 8 + w) << (32 * w) for w in range(8))
        r = x25519_scalar_mult(k, 9)
        out += [(r >> (32 * w)) & 0xFFFFFFFF for w in range(8)]
    return {"ExpectedResults": np.array(out, dtype=np.uint64)}


def game_of_life():
    boards, gens = 256, 6144
    seeds = np.arange(boards * 128, dtype=np.uint64)
    words = hash32(seeds).reshape(boards, 64, 2)
    bits = (words[..., None] >> np.arange(32, dtype=np.uint64)) & np.uint64(1)
    alive = bits.reshape(boards, 64, 64).astype(bool)  # cell x = word * 32 + bit
    for _ in range(gens):
        n = sum(np.roll(np.roll(alive, dy, 1), dx, 2).astype(np.uint8)
                for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)
        alive = (n == 3) | (alive & (n == 2))
    packed = (alive.reshape(boards, 64, 2, 32).astype(np.uint64)
              << np.arange(32, dtype=np.uint64)).sum(axis=-1).reshape(boards, 128)
    return {"ExpectedGroupPopulation": alive.reshape(boards, -1).sum(axis=1).astype(np.uint64),
            "ExpectedGroupHash": wrap_sum((packed * hash32(seeds).reshape(boards, 128)) & M32, axis=1)}


def edit_distance():
    pairs, n = 2560, 256
    base = np.arange(pairs, dtype=np.uint64)[:, None] * np.uint64(2 * n)
    idx = np.arange(n, dtype=np.uint64)[None, :]
    a = (hash32(base + idx) & np.uint64(3)).astype(np.int64)
    src = np.where(idx < 128, idx, idx + 1).astype(np.int64)
    tail = (hash32(base[:, 0] + np.uint64(2 * n - 1)) & np.uint64(3)).astype(np.int64)
    s = np.where(src < n, np.take_along_axis(a, np.minimum(src, n - 1).repeat(pairs, 0), 1), tail[:, None])
    h = hash32(base + np.uint64(n) + idx)
    b = np.where((h & np.uint64(7)) == 0, (s + 1 + ((h >> np.uint64(3)) % np.uint64(3)).astype(np.int64)) & 3, s)
    # Row-by-row DP: row[j] = min(cand[j], row[j-1] + 1), via a running minimum.
    prev = np.broadcast_to(np.arange(n + 1), (pairs, n + 1)).copy()
    j = np.arange(n + 1)
    for i in range(1, n + 1):
        cand = np.empty_like(prev)
        cand[:, 0] = i
        cand[:, 1:] = np.minimum(prev[:, 1:] + 1, prev[:, :-1] + (a[:, i - 1:i] != b))
        prev = np.minimum.accumulate(cand - j, axis=1) + j
    return {"ExpectedDistances": prev[:, n].astype(np.uint64)}


def bitonic_sort():
    groups, keys, sets = 512, 2048, 12
    idx = np.arange(groups * keys, dtype=np.uint64).reshape(groups, keys)
    local = np.arange(keys, dtype=np.uint64)
    total = np.zeros(groups, dtype=np.uint64)
    for s in range(sets):
        seed = np.uint64(s * groups * keys)
        k = (hash32(seed + idx) & ~np.uint64(keys - 1) & M32) | local
        k = np.sort(k, axis=1)
        total += wrap_sum((k * hash32(seed + idx + np.uint64(0x9E3779B9))) & M32, axis=1)
    return {"ExpectedGroupHash": total & M32}


def software_rasterizer():
    size, tile, sub, batch, max_list = 512, 32, 16, 2048, 256
    tris = 32 * batch
    depth = np.full((size, size), 1 << 32, dtype=np.int64)
    ids = np.zeros((size, size), dtype=np.int64)
    # Triangles in each tile's list, per batch.
    per_tile = np.zeros((tris // batch, size // tile, size // tile), dtype=np.int64)

    def edge(a, b, px, py):
        return (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0])

    def covers(a, b, px, py):
        e = edge(a, b, px, py)
        top_left = b[1] < a[1] or (b[1] == a[1] and b[0] > a[0])
        return (e > 0) | ((e == 0) & top_left)

    for t in range(tris):
        h0 = h32(t * 4)
        cx, cy = (h0 & 511) * sub + sub // 2, ((h0 >> 9) & 511) * sub + sub // 2
        v = []
        for i in range(3):
            h = h32(t * 4 + 1 + i)
            v.append((cx + (h & 0x3FF) - 512, cy + ((h >> 10) & 0x3FF) - 512))
        z = h0 >> 18
        area = edge(v[0], v[1], *v[2])
        if area == 0:
            continue
        if area < 0:
            v[1], v[2] = v[2], v[1]
        lo = [min(p[k] for p in v) for k in (0, 1)]
        hi = [max(p[k] for p in v) for k in (0, 1)]
        # Tiles whose samples the bounding box overlaps, to check list sizes.
        t0 = [max(0, -(-(lo[k] - sub // 2 - (tile - 1) * sub) // (tile * sub))) for k in (0, 1)]
        t1 = [min(size // tile - 1, (hi[k] - sub // 2) // (tile * sub)) for k in (0, 1)]
        if t0[0] <= t1[0] and t0[1] <= t1[1]:
            per_tile[t // batch, t0[1]:t1[1] + 1, t0[0]:t1[0] + 1] += 1
        x0, x1 = max(0, -(-(lo[0] - sub // 2) // sub)), min(size - 1, (hi[0] - sub // 2) // sub)
        y0, y1 = max(0, -(-(lo[1] - sub // 2) // sub)), min(size - 1, (hi[1] - sub // 2) // sub)
        if x0 > x1 or y0 > y1:
            continue
        ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        px, py = xs * sub + sub // 2, ys * sub + sub // 2
        inside = covers(v[0], v[1], px, py) & covers(v[1], v[2], px, py) & covers(v[2], v[0], px, py)
        region = depth[y0:y1 + 1, x0:x1 + 1]
        win = inside & (z < region)
        region[win] = z
        ids[y0:y1 + 1, x0:x1 + 1][win] = t + 1
    assert per_tile.max() <= max_list, "a tile's triangle list would overflow"
    print(f"  rasterizer: {per_tile.mean():.1f} triangles per tile and batch on average, max {per_tile.max()}, "
          f"{(ids > 0).mean():.0%} of pixels covered", file=sys.stderr)
    index = np.arange(size * size, dtype=np.uint64).reshape(size, size)
    terms = (ids.astype(np.uint64) * hash32(index)) & M32
    g = size // tile
    blocks = terms.reshape(g, tile, g, tile).transpose(0, 2, 1, 3).reshape(g * g, -1)
    return {"ExpectedGroupHash": wrap_sum(blocks, axis=1)}


def bc_source_image(size):
    """The BC tests' source image, as int64 (size, size, 3)."""
    y, x = np.mgrid[0:size, 0:size].astype(np.uint64)
    region = hash32((y >> np.uint64(5)) * np.uint64(size // 32) + (x >> np.uint64(5)))
    base = np.stack([(region >> np.uint64(8 * k)) & np.uint64(0xFF) for k in range(3)], -1).astype(np.int64) >> 1
    grad = np.stack([(x & np.uint64(31)) * np.uint64(4), (y & np.uint64(31)) * np.uint64(4),
                     ((x + y) & np.uint64(63)) * np.uint64(2)], -1).astype(np.int64)
    noise = (hash32(y * np.uint64(size) + x) & np.uint64(15)).astype(np.int64)[..., None]
    return np.minimum(base + grad + noise, 255)


def to_blocks(img):
    """(size, size, c) -> (blocks_y, blocks_x, 16, c), pixels in row-major order."""
    n = img.shape[0] // 4
    return img.reshape(n, 4, n, 4, -1).transpose(0, 2, 1, 3, 4).reshape(n, n, 16, -1)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * np.log10(255.0 ** 2 / mse)


def bc1_encode():
    size = 1024
    img = bc_source_image(size)
    px = to_blocks(img)  # (256, 256, 16, 3)
    lo, hi = px.min(axis=2), px.max(axis=2)
    def to565(c):
        return ((c[..., 0] >> 3) << 11) | ((c[..., 1] >> 2) << 5) | (c[..., 2] >> 3)
    def from565(c):
        r, g, b = c >> 11, (c >> 5) & 63, c & 31
        return np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)], -1)
    # Every pair of insets for the two endpoints; the first with the least error wins.
    best = None
    for k_hi in range(8):
        for k_lo in range(8):
            a, b = to565(hi - (((hi - lo) * k_hi) >> 5)), to565(lo + (((hi - lo) * k_lo) >> 5))
            a, b = np.maximum(a, b), np.minimum(a, b)
            p0, p1 = from565(a), from565(b)
            pal = np.stack([p0, p1, (2 * p0 + p1) // 3, (p0 + 2 * p1) // 3], axis=2)  # (n, n, 4, 3)
            err = ((px[:, :, :, None, :] - pal[:, :, None, :, :]) ** 2).sum(-1)       # (n, n, 16, 4)
            total = err.min(-1).sum(-1)
            if best is None:
                best = [total, a, b, np.argmin(err, axis=-1)]  # first minimum
                continue
            better = total < best[0]
            best[0] = np.where(better, total, best[0])
            best[1] = np.where(better, a, best[1])
            best[2] = np.where(better, b, best[2])
            best[3] = np.where(better[..., None], np.argmin(err, axis=-1), best[3])
    _, c0, c1, idx = best
    indices = (idx.astype(np.uint64) << (2 * np.arange(16, dtype=np.uint64))).sum(-1)
    words = np.stack([(c0 | (c1 << 16)).astype(np.uint64), indices], -1)       # (n, n, 2)
    n = size // 4
    block = np.arange(n * n, dtype=np.uint64).reshape(n, n)
    terms = (words[..., 0] * hash32(2 * block) + words[..., 1] * hash32(2 * block + np.uint64(1))) & M32
    g = n // 16
    group_hash = wrap_sum(terms.reshape(g, 16, g, 16).transpose(0, 2, 1, 3).reshape(g * g, -1), axis=1)
    try:
        import texture2ddecoder
        raw = words.astype("<u4").tobytes()
        dec = np.frombuffer(texture2ddecoder.decode_bc1(raw, size, size), np.uint8).reshape(size, size, 4)
        print(f"  BC1: decodes with texture2ddecoder at {psnr(dec[..., 2::-1], img):.1f} dB PSNR", file=sys.stderr)
    except ImportError:
        print("  BC1: texture2ddecoder not installed; skipped the decode check", file=sys.stderr)
    return {"ExpectedGroupHash": group_hash}


BC7_PARTITIONS = [
    0xcccc, 0x8888, 0xeeee, 0xecc8, 0xc880, 0xfeec, 0xfec8, 0xec80,
    0xc800, 0xffec, 0xfe80, 0xe800, 0xffe8, 0xff00, 0xfff0, 0xf000,
    0xf710, 0x008e, 0x7100, 0x08ce, 0x008c, 0x7310, 0x3100, 0x8cce,
    0x088c, 0x3110, 0x6666, 0x366c, 0x17e8, 0x0ff0, 0x718e, 0x399c,
    0xaaaa, 0xf0f0, 0x5a5a, 0x33cc, 0x3c3c, 0x55aa, 0x9696, 0xa55a,
    0x73ce, 0x13c8, 0x324c, 0x3bdc, 0x6996, 0xc33c, 0x9966, 0x0660,
    0x0272, 0x04e4, 0x4e40, 0x2720, 0xc936, 0x936c, 0x39c6, 0x639c,
    0x9336, 0x9cc6, 0x817e, 0xe718, 0xccf0, 0x0fcc, 0x7744, 0xee22,
]
BC7_ANCHORS = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 2, 8, 2, 2, 8, 8, 15, 2, 8, 2, 2, 8, 8, 2, 2,
    15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6,
    6, 2, 6, 8, 15, 15, 2, 2, 15, 15, 15, 15, 15, 2, 2, 15,
]


def bc7_source_image(size):
    y, x = np.mgrid[0:size, 0:size].astype(np.uint64)
    region = hash32((y >> np.uint64(5)) * np.uint64(size // 32) + (x >> np.uint64(5)))
    noise = (hash32(y * np.uint64(size) + x) & np.uint64(15)).astype(np.int64)
    varying = 80 + ((x + np.uint64(2) * y) & np.uint64(31)).astype(np.int64) * 5 + noise
    alpha = np.where((region & np.uint64(0x1000000)) != 0, 255, varying)
    return np.concatenate([bc_source_image(size), np.minimum(alpha, 255)[..., None]], -1)


def bc7_encode():
    size = 256
    img = bc7_source_image(size)
    px = to_blocks(img).reshape(-1, 16, 4)
    n = len(px)
    w3 = np.array([0, 9, 18, 27, 37, 46, 55, 64])
    w4 = np.array([0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64])

    def interp(d0, d1, w):
        return ((64 - w) * d0 + w * d1 + 32) >> 6

    def endpoints(member):
        m = member[..., None]
        lo = np.where(m, px, 999).min(1)
        hi = np.where(m, px, -1).max(1)
        cnt = member.sum(1)
        tot = (px * m).sum(1)
        e0, e1 = lo.copy(), hi.copy()
        for c in (1, 2, 3):
            sc = (px[..., 0] * px[..., c] * member).sum(1)
            flip = cnt * sc - tot[:, 0] * tot[:, c] < 0
            e0[flip, c], e1[flip, c] = hi[flip, c], lo[flip, c]
        return e0, e1

    def best_indices(target, d0, d1, weights, member=None):
        pal = interp(d0[:, None, :], d1[:, None, :], weights[None, :, None])      # (n, k, c)
        err = ((target[:, :, None, :] - pal[:, None, :, :]) ** 2).sum(-1)       # (n, 16, k)
        idx = np.argmin(err, axis=-1)
        e = np.take_along_axis(err, idx[..., None], -1)[..., 0]
        if member is not None:
            e = e * member
        return idx, e.sum(1)

    # Mode 6.
    rgba = px
    e0a, e1a = endpoints(np.ones((n, 16), bool))
    alpha_err = ((255 - px[..., 3]) ** 2).sum(1)
    err6 = np.full(n, 1 << 40)
    m6 = {}
    for pp in range(4):
        p0, p1 = pp >> 1, pp & 1
        q0, q1 = np.clip((e0a - p0 + 1) >> 1, 0, 127), np.clip((e1a - p1 + 1) >> 1, 0, 127)
        idx, err = best_indices(rgba, (q0 << 1) | p0, (q1 << 1) | p1, w4)
        better = err < err6
        err6 = np.where(better, err, err6)
        for key, val in (("q0", q0), ("q1", q1), ("idx", idx)):
            m6[key] = np.where(better[:, None], val, m6.get(key, val))
        m6["pp"] = np.where(better, pp, m6.get("pp", np.zeros(n, int)))

    # Mode 1.
    err1 = np.full(n, 1 << 40)
    best_s = np.zeros(n, int)
    per_s = []
    for part in range(64):
        bits = (BC7_PARTITIONS[part] >> np.arange(16)) & 1
        total = np.zeros(n, dtype=np.int64)
        subs = []
        for sub in (0, 1):
            member = np.broadcast_to(bits == sub, (n, 16))
            a0, a1 = endpoints(member)
            cands = []
            for p in (0, 1):
                q0, q1 = np.clip(((a0[:, :3] >> 1) - p + 1) >> 1, 0, 63), np.clip(((a1[:, :3] >> 1) - p + 1) >> 1, 0, 63)
                v0, v1 = (q0 << 1) | p, (q1 << 1) | p
                idx, err = best_indices(px[..., :3], (v0 << 1) | (v0 >> 6), (v1 << 1) | (v1 >> 6), w3, member)
                cands.append((err, q0, q1, idx))
            use1 = cands[1][0] < cands[0][0]
            pick = lambda k: np.where(use1.reshape((-1,) + (1,) * (cands[0][k].ndim - 1)), cands[1][k], cands[0][k])
            subs.append({"p": use1.astype(int), "q0": pick(1), "q1": pick(2), "idx": pick(3), "member": bits == sub})
            total += np.minimum(cands[0][0], cands[1][0])
        per_s.append(subs)
        better = total < err1
        err1 = np.where(better, total, err1)
        best_s = np.where(better, part, best_s)

    # Pack each block exactly as the shader does.
    def put(words, pos, value, count):
        words[pos >> 5] |= (value << (pos & 31)) & 0xFFFFFFFF
        if (pos & 31) + count > 32:
            words[(pos >> 5) + 1] |= value >> (32 - (pos & 31))
        return pos + count

    blocks = np.zeros((n, 4), dtype=np.uint64)
    decoded = np.zeros((n, 16, 4), dtype=np.int64)
    modes = [0, 0]
    for b in range(n):
        words, pos = [0, 0, 0, 0], 0
        if err1[b] + alpha_err[b] < err6[b]:
            modes[0] += 1
            part = int(best_s[b])
            mask_bits = (BC7_PARTITIONS[part] >> np.arange(16)) & 1
            q = [None] * 4
            pbits = [0, 0]
            idx = [0] * 16
            for sub in (0, 1):
                d = per_s[part][sub]
                pbits[sub] = int(d["p"][b])
                q[2 * sub], q[2 * sub + 1] = [int(v) for v in d["q0"][b]], [int(v) for v in d["q1"][b]]
                for j in range(16):
                    if mask_bits[j] == sub:
                        idx[j] = int(d["idx"][b][j])
            anchors = [0, BC7_ANCHORS[part]]
            for sub in (0, 1):
                if idx[anchors[sub]] >= 4:
                    q[2 * sub], q[2 * sub + 1] = q[2 * sub + 1], q[2 * sub]
                    for j in range(16):
                        if mask_bits[j] == sub:
                            idx[j] = 7 - idx[j]
            pos = put(words, pos, 2, 2)
            pos = put(words, pos, part, 6)
            for c in range(3):
                for e in range(4):
                    pos = put(words, pos, q[e][c], 6)
            pos = put(words, pos, pbits[0], 1)
            pos = put(words, pos, pbits[1], 1)
            for j in range(16):
                pos = put(words, pos, idx[j], 2 if j in (0, anchors[1]) else 3)
            for j in range(16):
                sub = mask_bits[j]
                v0 = [(c << 1) | pbits[sub] for c in q[2 * sub]]
                v1 = [(c << 1) | pbits[sub] for c in q[2 * sub + 1]]
                d0 = [(x << 1) | (x >> 6) for x in v0]
                d1 = [(x << 1) | (x >> 6) for x in v1]
                decoded[b, j] = [interp(d0[c], d1[c], w3[idx[j]]) for c in range(3)] + [255]
        else:
            modes[1] += 1
            q0, q1 = [int(v) for v in m6["q0"][b]], [int(v) for v in m6["q1"][b]]
            pp = int(m6["pp"][b])
            p0, p1 = pp >> 1, pp & 1
            idx = [int(v) for v in m6["idx"][b]]
            if idx[0] >= 8:
                q0, q1, p0, p1 = q1, q0, p1, p0
                idx = [15 - i for i in idx]
            pos = put(words, pos, 64, 7)
            for c in range(4):
                pos = put(words, pos, q0[c], 7)
                pos = put(words, pos, q1[c], 7)
            pos = put(words, pos, p0, 1)
            pos = put(words, pos, p1, 1)
            for j in range(16):
                pos = put(words, pos, idx[j], 3 if j == 0 else 4)
            d0 = [(x << 1) | p0 for x in q0]
            d1 = [(x << 1) | p1 for x in q1]
            for j in range(16):
                decoded[b, j] = [interp(d0[c], d1[c], w4[idx[j]]) for c in range(4)]
        assert pos == 128
        blocks[b] = words

    nb = size // 4
    try:
        import texture2ddecoder
        raw = blocks.astype("<u4").tobytes()
        dec = np.frombuffer(texture2ddecoder.decode_bc7(raw, size, size), np.uint8).reshape(size, size, 4)
        mine = decoded.reshape(nb, nb, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(size, size, 4)
        theirs = np.concatenate([dec[..., 2::-1], dec[..., 3:4]], -1).astype(np.int64)
        assert np.array_equal(theirs, mine), "texture2ddecoder disagrees with the encoder's own palette"
        print(f"  BC7: {modes[0]} blocks in mode 1, {modes[1]} in mode 6; texture2ddecoder decodes them "
              f"exactly as intended, at {psnr(theirs, img):.1f} dB PSNR", file=sys.stderr)
    except ImportError:
        print("  BC7: texture2ddecoder not installed; skipped the decode check", file=sys.stderr)

    block = np.arange(n, dtype=np.uint64)
    terms = wrap_sum((blocks * hash32(block[:, None] * np.uint64(4) + np.arange(4, dtype=np.uint64))) & M32, axis=1)
    g = nb // 8
    by, bx = np.divmod(np.arange(n), nb)
    group = (by // 8) * g + bx // 8
    result = np.zeros(g * g, dtype=np.uint64)
    np.add.at(result, group, terms)
    return {"ExpectedGroupHash": result & M32}


def compute_skinning():
    verts, bones, threads, characters = 65536, 64, 256, 64
    rng = np.random.default_rng(1)
    # Bone palette: rotations of up to 60 degrees about random axes, small
    # translations, stored as float32 3x4 matrices.
    axis = rng.normal(size=(bones, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    angle = rng.uniform(0, np.pi / 3, bones)
    x, y, z = axis.T
    c, s_, t = np.cos(angle), np.sin(angle), 1 - np.cos(angle)
    rot = np.stack([np.stack([t * x * x + c, t * x * y - s_ * z, t * x * z + s_ * y], -1),
                    np.stack([t * x * y + s_ * z, t * y * y + c, t * y * z - s_ * x], -1),
                    np.stack([t * x * z - s_ * y, t * y * z + s_ * x, t * z * z + c], -1)], 1)
    palette = np.concatenate([rot, rng.uniform(-0.5, 0.5, (bones, 3, 1))], -1).astype(np.float32)

    v = np.arange(verts, dtype=np.uint64)
    h = [hash32(v * np.uint64(4) + np.uint64(k)) for k in range(4)]
    un = lambda x: (x & np.uint64(0xFFFF)).astype(np.float64) / 65536.0
    pos = np.stack([un(h[0]), un(h[0] >> np.uint64(16)), un(h[1])], -1) * 2 - 1
    normal = np.stack([un(h[1] >> np.uint64(16)) - 0.5, un(h[2]) - 0.5, 0.25 + un(h[2] >> np.uint64(16))], -1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    tangent = np.stack([-normal[:, 2], np.zeros(verts), normal[:, 0]], -1)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    hand = np.where((h[3] & np.uint64(0x80000000)) != 0, -1.0, 1.0)
    bone = np.stack([((h[3] >> np.uint64(6 * k)) % np.uint64(bones)).astype(np.int64) for k in range(4)], -1)
    weight = np.stack([(hash32(v * np.uint64(4) + np.uint64(0x9E3779B9 + k)) & np.uint64(255)).astype(np.float64) + 1
                       for k in range(4)], -1)
    weight /= weight.sum(1, keepdims=True)
    # Each character poses bone b with the palette's bone (b + c) % bones, and
    # stands at its own spot on an 8x8 grid.
    stats = np.zeros((verts, 3, 4))
    for c in range(characters):
        m = (weight[:, :, None, None] * palette.astype(np.float64)[(bone + c) % bones]).sum(1)  # (verts, 3, 4)
        out_pos = np.einsum("vij,vj->vi", m[:, :, :3], pos) + m[:, :, 3] + np.array([c % 8, 0, c // 8]) * 0.25
        out_n = np.einsum("vij,vj->vi", m[:, :, :3], normal)
        out_n /= np.linalg.norm(out_n, axis=1, keepdims=True)
        out_t = np.einsum("vij,vj->vi", m[:, :, :3], tangent)
        out_t /= np.linalg.norm(out_t, axis=1, keepdims=True)
        stats += np.stack([
            np.concatenate([out_pos, (out_pos ** 2).sum(1, keepdims=True)], 1),
            np.concatenate([out_n, (out_n * out_t).sum(1, keepdims=True)], 1),
            np.concatenate([out_t, hand[:, None]], 1)], 1)  # (verts, 3, 4)
    means = (stats / characters).reshape(verts // threads, threads, 3, 4).mean(1)
    return {"Palette": palette.reshape(-1), "ExpectedGroupStats": means.reshape(-1)}


def nbody():
    n, threads, soft2, dt = 32768, 256, 0.01, 0.01
    b = np.arange(n, dtype=np.uint64)
    h0, h1, h2 = (hash32(b * np.uint64(3) + np.uint64(k)) for k in range(3))
    un = lambda x: (x & np.uint64(0xFFFF)).astype(np.float64) / 65536.0
    pos = np.stack([un(h0), un(h0 >> np.uint64(16)), un(h1)], -1) * 2 - 1
    mass = 0.5 + un(h1 >> np.uint64(16))
    vel = (np.stack([un(h2), un(h2 >> np.uint64(16)), un(h2 ^ np.uint64(0x5BD1E995))], -1) - 0.5) * 0.1
    accel = np.zeros((n, 3))
    for i in range(0, n, 512):
        d = pos[None, :, :] - pos[i:i + 512, None, :]             # (512, n, 3)
        inv = 1.0 / np.sqrt((d * d).sum(-1) + soft2)
        accel[i:i + 512] = (d * (mass[None, :] * inv ** 3)[..., None]).sum(1)
    accel /= n
    new_vel = vel + accel * dt
    stats = np.stack([np.concatenate([accel, np.linalg.norm(accel, axis=1, keepdims=True)], 1),
                      np.concatenate([new_vel, (new_vel ** 2).sum(1, keepdims=True) * 100.0], 1)], 1)
    means = stats.reshape(n // threads, threads, 2, 4).mean(1)
    print(f"  N-body: mean |acceleration| {np.linalg.norm(accel, axis=1).mean():.3f}", file=sys.stderr)
    return {"ExpectedGroupStats": means.reshape(-1)}


def mandelbrot_double_single():
    """The shader's double-single arithmetic, in numpy float32 (which never
    fuses or reassociates)."""
    f = np.float32
    size, group, iters = 512, 16, 4096

    def two_sum(a, b):
        s = a + b
        v = s - a
        return s, (a - (s - v)) + (b - v)

    def quick_two_sum(a, b):
        s = a + b
        return s, b - (s - a)

    def split(a):
        t = f(4097.0) * a
        hi = t - (t - a)
        return hi, a - hi

    def two_prod(a, b):
        p = a * b
        ah, al = split(a)
        bh, bl = split(b)
        return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl

    def add(a, b):
        s, e = two_sum(a[0], b[0])
        return quick_two_sum(s, e + (a[1] + b[1]))

    def mul(a, b):
        p, e = two_prod(a[0], b[0])
        return quick_two_sum(p, e + (a[0] * b[1] + a[1] * b[0]))

    old = np.seterr(all="ignore")
    center_x, center_y, step = (f(-0.74364388), f(-7.146709e-09)), (f(0.131825909), f(-4.81318674e-09)), f(1.56250002e-12)
    j, i = np.mgrid[0:size, 0:size]
    zero = np.zeros((size, size), f)
    ox = ((i - size // 2).astype(f) + f(0.5)) * step
    oy = ((j - size // 2).astype(f) + f(0.5)) * step
    cx = add((zero + center_x[0], zero + center_x[1]), (ox, zero))
    cy = add((zero + center_y[0], zero + center_y[1]), (oy, zero))
    x, y = (zero, zero), (zero, zero)
    count = np.zeros((size, size), np.int64)
    alive = np.ones((size, size), bool)
    for _ in range(iters):
        x2, y2, xy = mul(x, x), mul(y, y), mul(x, y)
        alive &= ~(x2[0] + y2[0] > f(4.0))
        if not alive.any():
            break
        nx = add(add(x2, (-y2[0], -y2[1])), cx)
        ny = add((xy[0] * f(2), xy[1] * f(2)), cy)
        x = tuple(np.where(alive, a, b) for a, b in zip(nx, x))
        y = tuple(np.where(alive, a, b) for a, b in zip(ny, y))
        count += alive
    np.seterr(**old)
    g = size // group
    means = count.reshape(g, group, g, group).transpose(0, 2, 1, 3).reshape(g * g, -1).mean(1)
    print(f"  Mandelbrot: {len(np.unique(count))} distinct iteration counts, mean {count.mean():.0f}", file=sys.stderr)
    return {"ExpectedGroupMean": means}


def ray_march_sdf():
    size, group, sub = 256, 16, 5

    def length(v):
        return np.sqrt((v * v).sum(-1))

    def normalize(v):
        return v / length(v)[..., None]

    def sd_round_box(p, b, r):
        q = np.abs(p) - b
        return length(np.maximum(q, 0.0)) + np.minimum(q.max(-1), 0.0) - r

    def sd_torus(p, t):
        q = np.stack([np.sqrt(p[..., 0] ** 2 + p[..., 2] ** 2) - t[0], p[..., 1]], -1)
        return length(q) - t[1]

    def smin(a, b, k):
        h = np.maximum(k - np.abs(a - b), 0.0) / k
        return np.minimum(a, b) - h * h * k * 0.25

    def scene(p):
        d = smin(length(p) - 1.0, sd_round_box(p - [1.4, -0.3, 0.3], np.array([0.5, 0.5, 0.5]), 0.1), 0.4)
        d = np.minimum(d, sd_torus(p - [-1.8, -0.4, 0.6], (0.7, 0.25)))
        d = np.minimum(d, length(p - [0.4, -0.6, -1.4]) - 0.4)
        return np.minimum(d, p[..., 1] + 1.0)

    def normal(p):
        e = 0.001
        ks = [np.array(k, float) for k in ((1, -1, -1), (-1, -1, 1), (-1, 1, -1), (1, 1, 1))]
        return normalize(sum(k * scene(p + k * e)[..., None] for k in ks))

    def soft_shadow(p, l):
        res = np.ones(len(p))
        t = np.full(len(p), 0.02)
        active = np.ones(len(p), bool)
        for _ in range(32):
            if not active.any():
                break
            h = scene(p + l * t[:, None])
            res = np.where(active, np.minimum(res, 8.0 * h / t), res)
            t = np.where(active, t + np.clip(h, 0.02, 0.5), t)
            active &= ~((res < 0.001) | (t > 10.0))
        return np.clip(res, 0.0, 1.0)

    def ambient_occlusion(p, n):
        occ, w = np.zeros(len(p)), 1.0
        for i in range(1, 6):
            h = 0.03 * i
            occ += (h - scene(p + n * h)) * w
            w *= 0.6
        return np.clip(1.0 - 2.0 * occ, 0.0, 1.0)

    origin = np.array([0.0, 0.6, -4.5])
    forward = normalize(np.array([0.0, -0.2, 0.0]) - origin)
    right = normalize(np.cross([0.0, 1.0, 0.0], forward))
    up = np.cross(forward, right)

    def render(ox, oy):
        """Every pixel's colour from the ray at offset (ox, oy) within it."""
        y, x = np.mgrid[0:size, 0:size].astype(float)
        u = (x + ox) / size * 2 - 1
        v = -((y + oy) / size * 2 - 1)
        rd = normalize(forward * 1.5 + right * u[..., None] + up * v[..., None]).reshape(-1, 3)
        n_px = len(rd)
        t = np.zeros(n_px)
        hit = np.zeros(n_px, bool)
        active = np.ones(n_px, bool)
        for _ in range(128):
            d = scene(origin + rd * t[:, None])
            newly = active & (d < 0.001 * t + 0.0001)
            hit |= newly
            active &= ~newly
            t = np.where(active, t + d, t)
            active &= ~(t > 20.0)
        sky = lambda d: np.array([0.7, 0.8, 1.0]) + (np.array([0.3, 0.5, 0.9]) - [0.7, 0.8, 1.0]) * np.clip(d[:, 1:2] * 2, 0, 1)
        color = sky(rd)
        hp = origin + rd[hit] * t[hit, None]
        nrm = normal(hp)
        light = normalize(np.array([0.6, 0.8, -0.4]))
        albedo = 0.5 + 0.5 * nrm
        diffuse = np.clip((nrm * light).sum(-1), 0, 1) * soft_shadow(hp + nrm * 0.002, light)
        ambient = 0.3 * (0.5 + 0.5 * nrm[:, 1]) * ambient_occlusion(hp, nrm)
        lit = albedo * (diffuse[:, None] * [1.0, 0.9, 0.8] + ambient[:, None] * [0.4, 0.5, 0.7])
        fog = 1.0 - np.exp(-0.002 * t[hit] ** 2)
        color[hit] = lit + (color[hit] - lit) * fog[:, None]
        out = np.concatenate([np.sqrt(np.clip(color, 0, 1)), np.where(hit, np.minimum(t / 20.0, 1.0), 1.0)[:, None]], 1)
        return out, hit.mean()

    # The mean of a sub x sub grid of rays in each pixel.
    samples = [render((sx + 0.5) / sub, (sy + 0.5) / sub) for sy in range(sub) for sx in range(sub)]
    out = sum(o for o, _ in samples) / len(samples)
    hits = sum(h for _, h in samples) / len(samples)
    g = size // group
    means = out.reshape(g, group, g, group, 4).transpose(0, 2, 1, 3, 4).reshape(g * g, -1, 4).mean(1)
    print(f"  SDF: {hits:.0%} of rays hit", file=sys.stderr)
    return {"ExpectedGroupMean": means.reshape(-1)}


def path_tracer():
    size, group, spp, bounces = 256, 8, 256, 4
    spheres = np.array([[0.0, 0.0, -1.0, 0.5], [-1.05, 0.0, -1.2, 0.5], [1.05, 0.0, -1.2, 0.5], [0.0, 1.6, -1.4, 0.5]])
    materials = np.array([[0.7, 0.3, 0.3, 0.0], [0.8, 0.8, 0.8, 0.3], [0.8, 0.6, 0.2, 0.0], [4.0, 4.0, 3.5, 0.0]])
    kinds = np.array([0, 1, 1, 2, 0])  # index 4 is the ground plane
    mats = np.concatenate([materials, [[0.5, 0.5, 0.5, 0.0]]])

    def normalize(v):
        return v / np.sqrt((v * v).sum(-1, keepdims=True))

    def trace(pixels):
        """Tone-mapped colour of each pixel: the mean over its paths."""
        pixel = np.repeat(pixels, spp)
        sample = np.tile(np.arange(spp, dtype=np.uint64), len(pixels))
        base = (pixel * np.uint64(spp) + sample) * np.uint64(64)
        rnd = lambda k: (hash32(base + np.uint64(k)) >> np.uint64(8)).astype(np.float64) / 16777216.0
        px, py = (pixel % np.uint64(size)).astype(float), (pixel // np.uint64(size)).astype(float)
        eye = np.array([0.0, 0.3, 1.5])
        fwd = normalize(np.array([0.0, 0.1, -1.2]) - eye)
        right = normalize(np.cross(fwd, [0.0, 1.0, 0.0]))
        up = np.cross(right, fwd)
        u = (px + rnd(0)) / size * 2 - 1
        v = -((py + rnd(1)) / size * 2 - 1)
        n_paths = len(base)
        origin = np.broadcast_to(eye, (n_paths, 3)).copy()
        d = normalize(fwd * 1.2 + right * u[:, None] + up * v[:, None])
        throughput = np.ones((n_paths, 3))
        radiance = np.zeros((n_paths, 3))
        alive = np.ones(n_paths, bool)
        for bounce in range(bounces):
            best = np.full(n_paths, 1e30)
            hit_id = np.full(n_paths, -1)
            normal = np.zeros((n_paths, 3))
            for i, sp in enumerate(spheres):
                oc = origin - sp[:3]
                b = (oc * d).sum(1)
                c = (oc * oc).sum(1) - sp[3] ** 2
                disc = b * b - c
                root = np.sqrt(np.maximum(disc, 0))
                t = -b - root
                t = np.where(t < 0.001, -b + root, t)
                ok = (disc > 0) & (t > 0.001) & (t < best)
                best = np.where(ok, t, best)
                hit_id = np.where(ok, i, hit_id)
                normal = np.where(ok[:, None], (origin + d * t[:, None] - sp[:3]) / sp[3], normal)
            with np.errstate(divide="ignore", invalid="ignore"):
                tp = (-0.5 - origin[:, 1]) / d[:, 1]
            ok = (d[:, 1] < 0) & (tp > 0.001) & (tp < best)
            best = np.where(ok, tp, best)
            hit_id = np.where(ok, 4, hit_id)
            normal = np.where(ok[:, None], [0.0, 1.0, 0.0], normal)

            miss = alive & (hit_id < 0)
            sky = (np.array([1.0, 1.0, 1.0]) + (np.array([0.5, 0.7, 1.0]) - 1.0) * (0.5 * (d[:, 1:2] + 1.0))) * 0.5
            radiance = np.where(miss[:, None], radiance + throughput * sky, radiance)
            alive &= ~miss
            kind = kinds[np.maximum(hit_id, 0)]
            mat = mats[np.maximum(hit_id, 0)]
            light = alive & (kind == 2)
            radiance = np.where(light[:, None], radiance + throughput * mat[:, :3], radiance)
            alive &= ~light

            zz = 1.0 - 2.0 * rnd(2 + bounce * 2)
            rr = np.sqrt(np.maximum(0.0, 1.0 - zz * zz))
            phi = 2.0 * np.pi * rnd(3 + bounce * 2)
            unit = np.stack([rr * np.cos(phi), rr * np.sin(phi), zz], 1)
            new_origin = origin + d * best[:, None] + normal * 0.001
            scatter = normal + unit
            diffuse_dir = np.where(((scatter * scatter).sum(1) > 1e-8)[:, None], normalize(scatter), normal)
            refl = d - 2 * (d * normal).sum(1, keepdims=True) * normal + mat[:, 3:4] * unit
            absorbed = alive & (kind == 1) & ((refl * normal).sum(1) <= 0)
            alive &= ~absorbed
            with np.errstate(divide="ignore", invalid="ignore"):
                new_dir = np.where((kind == 0)[:, None], diffuse_dir, normalize(refl))
            origin = np.where(alive[:, None], new_origin, origin)
            d = np.where(alive[:, None], new_dir, d)
            throughput = np.where(alive[:, None], throughput * mat[:, :3], throughput)
        tone = radiance / (1.0 + radiance)
        return tone.reshape(len(pixels), spp, 3).mean(1)

    # In chunks, since every path's state is held at once.
    color = np.concatenate([
        trace(np.arange(first, min(first + 4096, size * size), dtype=np.uint64))
        for first in range(0, size * size, 4096)]).reshape(size, size, 3)
    out = np.concatenate([color, np.ones((size, size, 1))], -1)
    g = size // group
    means = out.reshape(g, group, g, group, 4).transpose(0, 2, 1, 3, 4).reshape(g * g, -1, 4).mean(1)
    return {"ExpectedGroupMean": means.reshape(-1)}


def sparse_matrix_multiply():
    """Y = A * X for the padded-CSR matrix and 8 vectors, exactly, in integers."""
    rows, cols, max_per_row, vectors = 65536, 65536, 192, 8
    r = np.arange(rows, dtype=np.uint64)
    length = (np.uint64(64) + (hash32(r) & np.uint64(127))).astype(np.int64)
    base = ((hash32(np.arange(cols, dtype=np.uint64)) & np.uint64(15)).astype(np.int64) - 8)
    y = np.zeros((rows, vectors), dtype=np.int64)
    for first in range(0, rows, 2048):
        block = np.arange(first, first + 2048)
        k = (block[:, None] * max_per_row + np.arange(max_per_row)[None, :]).astype(np.uint64)
        col = (hash32(k * np.uint64(2)) % np.uint64(cols)).astype(np.int64)
        a = (hash32(k * np.uint64(2) + np.uint64(1)) & np.uint64(15)).astype(np.int64) - 8
        a = np.where(np.arange(max_per_row)[None, :] < length[block, None], a, 0)
        x = base[col][..., None] + (np.arange(vectors) - 4)[None, None, :]   # (rows, max, vectors)
        y[block] = (a[..., None] * x).sum(1)
    assert np.abs(y).max() < (1 << 24), "sums must be exact in float"
    index = np.arange(rows * vectors, dtype=np.uint64)
    terms = ((y.reshape(-1) & 0xFFFFFFFF).astype(np.uint64) * hash32(index ^ np.uint64(0x9E3779B9))) & M32
    return {"ExpectedGroupHash": wrap_sum(terms.reshape(rows // 64, -1), axis=1)}


def particle_substeps():
    """The particles' symplectic Euler steps, in float64."""
    particles, threads, substeps, dt, floor_k = 131072, 256, 1024, 1.0 / 256.0, 200.0
    i = np.arange(particles, dtype=np.uint64)
    h0, h1, h2, h3 = (hash32(i * np.uint64(4) + np.uint64(k)) for k in range(4))
    un = lambda x: (x & np.uint64(0xFFFF)).astype(np.float64) / 65536.0
    pos = np.stack([un(h0), un(h0 >> np.uint64(16)), un(h1)], -1) * 2 - 1
    vel = np.stack([un(h1 >> np.uint64(16)), un(h2), un(h2 >> np.uint64(16))], -1) - 0.5
    anchor = pos * 0.5 + [0.0, 0.5, 0.0]
    stiffness = (4.0 + 8.0 * un(h3))[:, None]
    drag = (0.05 + 0.15 * un(h3 >> np.uint64(16)))[:, None]
    mass = (0.5 + un(h0 ^ h3))[:, None]
    gravity = np.array([0.0, -9.8, 0.0])
    for _ in range(substeps):
        force = gravity * mass + stiffness * (anchor - pos)
        force -= drag * np.linalg.norm(vel, axis=1, keepdims=True) * vel
        force[:, 1] += floor_k * np.maximum(0.0, -1.0 - pos[:, 1])
        vel = vel + force / mass * dt
        pos = pos + vel * dt
    stats = np.stack([np.concatenate([pos, (pos ** 2).sum(1, keepdims=True)], 1),
                      np.concatenate([vel, (vel ** 2).sum(1, keepdims=True)], 1)], 1)
    print(f"  particles: {np.mean(pos[:, 1] < -1.0):.1%} below the floor at the end, "
          f"mean speed {np.linalg.norm(vel, axis=1).mean():.2f}", file=sys.stderr)
    return {"ExpectedGroupStats": stats.reshape(particles // threads, threads, 2, 4).mean(1).reshape(-1)}


def recursive_filter():
    """The column filter's passes, in float64, all columns at once."""
    width, height, threads, passes, a = 4096, 1024, 64, 4, 0.25
    pixel = np.arange(width * height, dtype=np.uint64).reshape(height, width)
    img = (hash32(pixel) & np.uint64(255)).astype(np.float64) / 255.0
    for _ in range(passes):
        for y in range(1, height):
            img[y] = a * img[y] + (1 - a) * img[y - 1]
        for y in range(height - 2, -1, -1):
            img[y] = a * img[y] + (1 - a) * img[y + 1]
    above = np.concatenate([img[:1], img[:-1]])
    terms = np.stack([img, img * img, (img - above) ** 2, np.zeros_like(img)], -1)  # (y, x, 4)
    stats = terms.reshape(height, width // threads, threads, 4).mean((0, 2))  # (group, 4)
    return {"ExpectedGroupStats": stats.reshape(-1)}


def bvh_traversal():
    """Closest hits by testing every ray against every sphere, in float64."""
    size, group, levels, far = 512, 16, 15, 100.0
    p = np.arange(1 << levels, dtype=np.uint64)
    compact = lambda v: sum(((v >> np.uint64(3 * b)) & np.uint64(1)) << np.uint64(b) for b in range(5))
    cell = np.stack([compact(p), compact(p >> np.uint64(1)), compact(p >> np.uint64(2))], -1).astype(np.float64)
    h0, h1 = hash32(p * np.uint64(2)), hash32(p * np.uint64(2) + np.uint64(1))
    un = lambda x: (x & np.uint64(0xFFFF)).astype(np.float64) / 65536.0
    centre = cell + 0.5 + (np.stack([un(h0), un(h0 >> np.uint64(16)), un(h1)], -1) - 0.5) * 0.3
    radius = np.where((h1 >> np.uint64(30)) == 0, 0.15 + 0.2 * un(h1 >> np.uint64(16)), 0.0)
    occupied = radius > 0
    prims, centre, radius = np.nonzero(occupied)[0], centre[occupied], radius[occupied]

    def normalize(v):
        return v / np.linalg.norm(v, axis=-1, keepdims=True)
    origin = np.array([16.0, 22.0, -26.0])
    forward = normalize(np.array([16.0, 15.0, 16.0]) - origin)
    right = normalize(np.cross([0.0, 1.0, 0.0], forward))
    up = np.cross(forward, right)
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    u, v = (x + 0.5) / size * 2 - 1, -((y + 0.5) / size * 2 - 1)
    d = normalize(forward * 1.4 + right * u[..., None] + up * v[..., None]).reshape(-1, 3)

    oc = origin - centre                                   # (spheres, 3)
    oc2 = (oc * oc).sum(1)
    best_t = np.full(len(d), far)
    best = np.full(len(d), -1)
    margin = np.full(len(d), np.inf)  # how close the closest hit came to being a different one
    for first in range(0, len(d), 2048):
        b = d[first:first + 2048] @ oc.T                     # (rays, spheres)
        disc = radius ** 2 - (oc2 - b * b)  # radius^2 - squared distance from the ray
        with np.errstate(invalid="ignore"):
            t = np.where(disc > 0, -b - np.sqrt(np.maximum(disc, 0)), np.inf)
        t = np.where(t > 0, t, np.inf)
        i = np.argmin(t, axis=1)
        ti = t[np.arange(len(i)), i]
        hit = ti < far
        best_t[first:first + 2048] = np.where(hit, ti, far)
        best[first:first + 2048] = np.where(hit, i, -1)
        # Rays that pass within float error of a sphere's edge, nearer than the closest hit.
        near = np.where((np.abs(disc) < 1e-4) & (-b < ti[:, None] + 1.0), np.abs(disc), np.inf)
        margin[first:first + 2048] = near.min(axis=1)
    hit = best >= 0
    point_y = origin[1] + d[:, 1] * best_t
    normal_y = np.where(hit, (point_y - centre[np.maximum(best, 0), 1]) / radius[np.maximum(best, 0)], 0.0)
    out = np.stack([hit.astype(np.float64), np.where(hit, best_t / 32.0, 0.0), normal_y, np.zeros(len(d))], -1)
    g = size // group
    stats = out.reshape(g, group, g, group, 4).transpose(0, 2, 1, 3, 4).reshape(g * g, -1, 4).mean(1)
    print(f"  BVH: {hit.mean():.0%} of rays hit, {np.sum(margin < 1e-4)} pass within 1e-4 of a sphere's edge",
          file=sys.stderr)
    return {"ExpectedGroupStats": stats.reshape(-1)}


TESTS = {
    "MatrixMultiply.test": matrix_multiply,
    "PrefixScan.test": prefix_scan,
    "TiledLightCulling.test": tiled_light_culling,
    "Convolution2D.int8.test": convolution_int8,
    "Convolution2D.fp16.test": convolution_fp16,
    "SHA256.test": sha256,
    "X25519.test": x25519,
    "GameOfLife.test": game_of_life,
    "EditDistance.test": edit_distance,
    "BitonicSort.test": bitonic_sort,
    "SoftwareRasterizer.test": software_rasterizer,
    "BC1Encode.test": bc1_encode,
    "BC7Encode.test": bc7_encode,
    "ComputeSkinning.test": compute_skinning,
    "NBody.test": nbody,
    "MandelbrotDoubleSingle.test": mandelbrot_double_single,
    "RayMarchSDF.test": ray_march_sdf,
    "PathTracer.test": path_tracer,
}

# Tests that come as a naive and a hand-optimized version, which must compute the
# same results and differ only in their OPTIMIZED line.
PAIRS = {
    "SparseMatrixMultiply": sparse_matrix_multiply,
    "ParticleSubsteps": particle_substeps,
    "RecursiveFilter": recursive_filter,
    "BVHTraversal": bvh_traversal,
}
for _name, _compute in PAIRS.items():
    _compute = functools.cache(_compute)
    TESTS[f"{_name}.naive.test"] = _compute
    TESTS[f"{_name}.optimized.test"] = _compute


def format_data(values, indent="      ", per_line=8):
    values = np.asarray(values)
    if np.issubdtype(values.dtype, np.floating):
        values = [f"{float(v):.9g}" for v in values.astype(np.float32).ravel()]
        per_line = 4
    else:
        values = [str(int(v)) for v in values.ravel()]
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
    drifted = False
    for name in PAIRS:
        naive = (HERE / f"{name}.naive.test").read_text()
        optimized = (HERE / f"{name}.optimized.test").read_text()
        if naive.replace("#define OPTIMIZED 0\n", "#define OPTIMIZED 1\n", 1) != optimized:
            print(f"{name}.optimized.test should only differ from {name}.naive.test in its "
                  "OPTIMIZED line", file=sys.stderr)
            drifted = True
    if drifted:
        return 1
    if args.check and stale:
        print("expected values are out of date; run gen_expected.py", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
