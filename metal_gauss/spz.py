"""Read and write Niantic's compressed .spz splat format.

A 600k-splat .ply is about 140 MB; the same scene as .spz is about a tenth of
that, and SuperSplat, Spark and the PlayCanvas engine open it in a browser.

Format, as implemented by the reference library (github.com/nianticlabs/spz,
MIT), which `tests/fixtures/spz` checks against:

  * Every attribute is quantised to bytes: positions to 24-bit fixed point,
    log scales, alphas and the DC colour to 8 bits, the quaternion to 4 bytes
    ("smallest three"; 3 bytes in version 2), each higher SH coefficient to 8
    bits rounded to 5 (degree 1) or 4 (degrees 2+) significant bits.
  * The attributes are stored as separate streams, one attribute for all
    splats after another, which is what makes them compress.
  * Versions 1-3 gzip a 16-byte header and the streams as one block.
    Version 4 (reference library 3.0, May 2026) keeps a 32-byte header in the
    clear and compresses each stream separately with zstd.

This module writes version 3: every SPZ reader opens it, and it needs only
the standard library. It reads versions 2, 3 and 4; version 4 needs a zstd
module (`compression.zstd` from Python 3.14, else `pip install
'metal-gauss[spz]'`).

Coordinates: SPZ stores right-up-back (RUB, the three.js convention), and a
3DGS .ply is read as right-down-front (RDF) -- the reference's own PLY-to-SPZ
conversion. Writing turns this repo's frame into RUB, a 180 degree rotation
about x, and reading turns it back, so a .ply and its .spz are the same scene
in every viewer. The rotation flips the sign of y and z, of the quaternion's y
and z, and of every SH coefficient odd in y or z (`_SH_SIGNS`).
"""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np
import torch

MAGIC = 0x5053474E                 # b"NGSP", little-endian
WRITE_VERSION = 3
FRACTIONAL_BITS = 12               # 1/4096 m, the reference's choice
COLOR_SCALE = np.float32(0.15)     # DC coefficient -> byte, as in the reference
SQRT1_2 = np.float32(0.707106781186547524401)
FLAG_ANTIALIASED = 0x1
FLAG_HAS_EXTENSIONS = 0x2
EXT_COORDINATE_SYSTEM = 0xADBE0003  # SPZ_ADOBE_coordinate_system
# The reference's CoordinateSystem enum, standard family: 1..8 = {L,R} x {D,U} x {B,F}.
RUB, RDF = 4, 6
_LEGACY_HEADER = struct.Struct("<IIIBBBB")          # 16 bytes
_V4_HEADER = struct.Struct("<IIIBBBBI12s")          # 32 bytes
_INT24_MAX = (1 << 23) - 1


def _sh_signs(x: float, y: float, z: float) -> np.ndarray:
    """Sign of each higher SH coefficient (bases 1..15) under the axis flip diag(x, y, z).

    A real SH basis function is a polynomial in the direction, so flipping an
    axis negates exactly the bases odd in it. The order is this repo's (and
    3DGS's and SPZ's): band 1 is (y, z, x); band 2 is (xy, yz, 1, xz, 1); band
    3 is (y, xyz, y, z, x, z, x). tests/test_spz.py derives the same signs
    from `sh.eval_sh` rather than trusting this table.
    """
    return np.array([y, z, x,
                     x * y, y * z, 1, x * z, 1,
                     y, x * y * z, y, z, x, z, x], dtype=np.float32)


# RDF <-> RUB: a 180 degree rotation about x. Its own inverse.
_AXIS_SIGNS = np.array([1, -1, -1], dtype=np.float32)


def _quat_signs(signs: np.ndarray) -> np.ndarray:
    """What diag(x, y, z) does to a quaternion's (x, y, z); w never changes."""
    x, y, z = signs
    return np.array([y * z, x * z, x * y], dtype=np.float32)


def change_frame(means: np.ndarray, wxyz: np.ndarray, sh: np.ndarray,
                 signs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The same scene in axes flipped by diag(signs): positions, rotations and SH.

    With signs (1, -1, -1) this is a 180 degree rotation about x, which takes
    RDF to RUB and back. `sh` is (N, B, 3); its DC term never changes.
    """
    means = means * signs
    wxyz = wxyz.copy()
    wxyz[:, 1:] *= _quat_signs(signs)
    sh = sh.copy()
    bases = sh.shape[1]
    if bases > 1:
        sh[:, 1:, :] *= _sh_signs(*signs)[: bases - 1, None]
    return means, wxyz, sh


def _flip_signs(stored: int) -> np.ndarray:
    """Axis signs taking the stored frame to RDF, for the standard family only."""
    if not 1 <= stored <= 8:
        raise NotImplementedError(
            f"this .spz is stored in coordinate system {stored} of the reference's "
            "rotated family (a 90 degree turn about x); only the standard family "
            "(right/left, up/down, front/back flips) is supported")
    bits = stored - 1                 # bit 0: R, bit 1: U, bit 2: F
    rdf = RDF - 1
    return np.array([1 if ((bits >> i) & 1) == ((rdf >> i) & 1) else -1 for i in range(3)],
                    dtype=np.float32)


def _round(x: np.ndarray) -> np.ndarray:
    """C's std::round: half away from zero. np.round would round half to even."""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def _to_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(_round(x), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- write


def save_spz(splats, path: str | Path, antialiased: bool = False) -> None:
    """Write `splats` (this repo's RDF frame) as an SPZ version 3 file.

    Lossy, by design of the format. What is out of the format's range is
    clamped, as the reference does: log scales to [-10, 5.94], SH coefficients
    to about [-1, 1], the DC term to about [-3.3, 3.3]. Positions are refused
    instead, beyond +-2048 in any coordinate, because the reference would wrap
    them around silently.

    `antialiased` sets the format's flag for a scene trained with the 2D
    mip filter, so viewers apply it; nothing in a .ply records that.
    """
    means = splats.means.detach().cpu().numpy().astype(np.float32)
    quats = splats.quats.detach().cpu().numpy().astype(np.float32)        # wxyz
    scales = splats.scales.detach().cpu().numpy().astype(np.float32)
    opac = splats.opacities.detach().cpu().numpy().astype(np.float32)
    sh = splats.sh.detach().cpu().numpy().astype(np.float32)              # (N,B,3)
    degree = int(splats.sh_degree)
    n = means.shape[0]
    if not 0 <= degree <= 3:
        raise ValueError(f"SH degree {degree}: this writer supports 0 to 3")
    bases = (degree + 1) ** 2
    if sh.shape[1] < bases:
        raise ValueError(f"SH degree {degree} needs {bases} bases, got {sh.shape[1]}")
    for name, a in (("means", means), ("quats", quats), ("scales", scales),
                    ("opacities", opac), ("sh", sh)):
        if not np.isfinite(a).all():
            raise ValueError(f"{name} has non-finite values; SPZ cannot store them")
    means, quats, sh = change_frame(means, quats, sh[:, :bases], _AXIS_SIGNS)   # RDF -> RUB

    fixed = _round(means * np.float32(1 << FRACTIONAL_BITS))
    too_far = np.abs(fixed) > _INT24_MAX
    if too_far.any():
        limit = _INT24_MAX / (1 << FRACTIONAL_BITS)
        raise ValueError(f"{int(too_far.any(axis=1).sum())} splats lie beyond +-{limit:.0f} "
                         "in some coordinate, outside SPZ's 24-bit positions")
    fixed = fixed.astype(np.int32).reshape(-1).view(np.uint32)
    positions = np.stack([(fixed >> s) & 0xFF for s in (0, 8, 16)], axis=1).astype(np.uint8)

    alphas = _to_u8(opac * np.float32(255.0))
    colors = _to_u8(sh[:, 0, :] * (COLOR_SCALE * np.float32(255.0)) + np.float32(0.5 * 255.0))
    log_scales = np.log(np.maximum(scales, np.float32(1e-30)))
    packed_scales = _to_u8((log_scales + np.float32(10.0)) * np.float32(16.0))
    rotations = _pack_quats(quats)

    rest = sh[:, 1:, :]
    packed_sh = np.empty(rest.shape, np.uint8)
    if bases > 1:
        packed_sh[:, :3] = _quantize_sh(rest[:, :3], bits=5)
        packed_sh[:, 3:] = _quantize_sh(rest[:, 3:], bits=4)

    flags = FLAG_ANTIALIASED if antialiased else 0
    header = _LEGACY_HEADER.pack(MAGIC, WRITE_VERSION, n, degree, FRACTIONAL_BITS, flags, 0)
    payload = b"".join(a.tobytes() for a in (positions, alphas, colors, packed_scales,
                                              rotations, packed_sh))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # mtime=0: the same splats give the same bytes. Level 6 is zlib's default.
    Path(path).write_bytes(gzip.compress(header + payload, compresslevel=6, mtime=0))


def _quantize_sh(x: np.ndarray, bits: int) -> np.ndarray:
    """The reference's quantizeSH: 8 bits, rounded to the nearest of 2**bits buckets."""
    bucket = 1 << (8 - bits)
    q = (_round(x * np.float32(128.0)) + 128).astype(np.int64)
    q = (q + bucket // 2) // bucket * bucket
    return np.clip(q, 0, 255).astype(np.uint8)


def _pack_quats(wxyz: np.ndarray) -> np.ndarray:
    """Smallest-three encoding, 4 bytes per quaternion."""
    q = wxyz[:, [1, 2, 3, 0]].astype(np.float32)                # xyzw, as the reference
    q = q / np.linalg.norm(q, axis=1, keepdims=True).clip(1e-12)
    largest = np.argmax(np.abs(q), axis=1)
    negate = q[np.arange(len(q)), largest] < 0
    comp = largest.astype(np.uint32)
    for i in range(4):
        keep = largest != i
        negbit = ((q[:, i] < 0) ^ negate).astype(np.uint32)
        # The reference's order of operations, so the rounding matches it. The
        # clamp only bites where it would overflow into the sign bit.
        mag = (np.float32(511.0) * (np.abs(q[:, i]) / SQRT1_2) + np.float32(0.5))
        mag = np.minimum(mag.astype(np.uint32), 511)
        comp = np.where(keep, (comp << 10) | (negbit << 9) | mag, comp)
    return comp.astype("<u4").view(np.uint8).reshape(-1, 4)


# ----------------------------------------------------------------------------- read


def load_spz(path: str | Path, device: str = "cpu", dtype=torch.float32):
    """Read an SPZ file (version 2, 3 or 4) into this repo's RDF frame."""
    from metal_gauss.io import Splats

    data = Path(path).read_bytes()
    try:
        fields = _decode(data)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None
    means, quats, scales, opac, sh, degree = fields
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)
    return Splats(t(means), t(quats), t(scales), t(opac), t(sh), degree)


def _decode(data: bytes):
    if data[:2] == b"\x1f\x8b":
        streams, header, extensions = _read_legacy(data)
    elif data[:4] == struct.pack("<I", MAGIC):
        streams, header, extensions = _read_v4(data)
    else:
        raise ValueError("not an SPZ file (neither gzip nor an NGSP header)")
    n, degree, fractional_bits, version = header
    positions, alphas, colors, packed_scales, rotations, packed_sh = streams

    stored = RUB
    for kind, payload in extensions:
        if kind == EXT_COORDINATE_SYSTEM and len(payload) == 4:
            # UNSPECIFIED (0) means "no conversion" to the reference, i.e.
            # already in whatever frame the reader wants.
            stored = struct.unpack("<I", payload)[0] or RDF
    signs = _flip_signs(stored)

    raw = positions.reshape(n, 3, 3).astype(np.int32)
    fixed = raw[..., 0] | (raw[..., 1] << 8) | (raw[..., 2] << 16)
    fixed = np.where(fixed & 0x800000, fixed - (1 << 24), fixed)
    means = fixed.astype(np.float32) / np.float32(1 << fractional_bits)

    opac = alphas.astype(np.float32) / np.float32(255.0)
    scales = np.exp(packed_scales.reshape(n, 3).astype(np.float32) / np.float32(16.0)
                    - np.float32(10.0))
    if version >= 3:
        xyzw = _unpack_smallest_three(rotations.reshape(n, 4))
    else:
        xyz = rotations.reshape(n, 3).astype(np.float32) * np.float32(1 / 127.5) - 1
        w = np.sqrt(np.maximum(0.0, 1.0 - (xyz * xyz).sum(axis=1, keepdims=True)))
        xyzw = np.concatenate([xyz, w.astype(np.float32)], axis=1)
    quats = xyzw[:, [3, 0, 1, 2]]
    quats /= np.linalg.norm(quats, axis=1, keepdims=True).clip(1e-12)

    bases = (degree + 1) ** 2
    sh = np.empty((n, bases, 3), np.float32)
    sh[:, 0, :] = (colors.reshape(n, 3).astype(np.float32) / np.float32(255.0)
                   - np.float32(0.5)) / COLOR_SCALE
    if bases > 1:
        sh[:, 1:, :] = (packed_sh.reshape(n, bases - 1, 3).astype(np.float32) - 128) \
            / np.float32(128.0)
    means, quats, sh = change_frame(means, quats, sh, signs)          # stored -> RDF
    return means, quats, scales, opac, sh, degree


def _sizes(n: int, degree: int, version: int) -> list[int]:
    """Bytes in each stream: positions, alphas, colors, scales, rotations, sh."""
    rot = 4 if version >= 3 else 3
    return [9 * n, n, 3 * n, 3 * n, rot * n, 3 * ((degree + 1) ** 2 - 1) * n]


def _check_header(magic, version, n, degree, newest):
    if magic != MAGIC:
        raise ValueError("bad magic number; not an SPZ file")
    if version == 1:
        raise ValueError("SPZ version 1 (float16 positions, never released) is not supported")
    if not 2 <= version <= newest:
        raise ValueError(f"unsupported SPZ version {version}")
    if degree > 3:
        raise ValueError(f"SH degree {degree}: this renderer supports degrees 0 to 3")


def _split(blob: memoryview, sizes: list[int]) -> list[np.ndarray]:
    out, at = [], 0
    for size in sizes:
        out.append(np.frombuffer(blob[at:at + size], np.uint8))
        at += size
    return out


def _records(blob: bytes) -> list[tuple[int, bytes]]:
    """Extension records: [u32 type][u32 byteLength][payload], back to back."""
    out, at = [], 0
    while at + 8 <= len(blob):
        kind, length = struct.unpack_from("<II", blob, at)
        if at + 8 + length > len(blob):
            break
        out.append((kind, bytes(blob[at + 8:at + 8 + length])))
        at += 8 + length
    return out


def _read_legacy(data: bytes):
    try:
        blob = gzip.decompress(data)
    except (OSError, EOFError) as e:
        raise ValueError(f"corrupt gzip stream ({e})") from None
    if len(blob) < _LEGACY_HEADER.size:
        raise ValueError("truncated: shorter than the SPZ header")
    magic, version, n, degree, frac, flags, _ = _LEGACY_HEADER.unpack_from(blob)
    _check_header(magic, version, n, degree, newest=3)
    sizes = _sizes(n, degree, version)
    end = _LEGACY_HEADER.size + sum(sizes)
    if len(blob) < end:
        raise ValueError(f"truncated: {len(blob)} bytes, {n} splats need {end}")
    view = memoryview(blob)
    streams = _split(view[_LEGACY_HEADER.size:end], sizes)
    extensions = _records(blob[end:]) if flags & FLAG_HAS_EXTENSIONS else []
    return streams, (n, degree, frac, version), extensions


def _read_v4(data: bytes):
    if len(data) < _V4_HEADER.size:
        raise ValueError("truncated: shorter than the SPZ header")
    magic, version, n, degree, frac, flags, n_streams, toc, _ = _V4_HEADER.unpack_from(data)
    _check_header(magic, version, n, degree, newest=4)
    if version != 4:
        raise ValueError(f"an NGSP header must be version 4, not {version}")
    sizes = [s for s in _sizes(n, degree, version) if s]   # empty streams are omitted
    if n_streams != len(sizes):
        raise ValueError(f"{n_streams} streams; {n} splats at SH degree {degree} need {len(sizes)}")
    toc_end = toc + 16 * n_streams
    if toc < _V4_HEADER.size or toc_end > len(data):
        raise ValueError("table of contents lies outside the file")
    extensions = (_records(data[_V4_HEADER.size:toc])
                  if flags & FLAG_HAS_EXTENSIONS else [])
    decompress = _zstd_decompressor()
    streams, at = [], toc_end
    for i, expected in enumerate(sizes):
        compressed, uncompressed = struct.unpack_from("<QQ", data, toc + 16 * i)
        if uncompressed != expected or at + compressed > len(data):
            raise ValueError(f"stream {i} does not match the header")
        raw = decompress(data[at:at + compressed])
        if len(raw) != expected:
            raise ValueError(f"stream {i} decompresses to {len(raw)} bytes, not {expected}")
        streams.append(np.frombuffer(raw, np.uint8))
        at += compressed
    if degree == 0:
        streams.append(np.zeros(0, np.uint8))
    if n == 0:
        streams = [np.zeros(0, np.uint8)] * 6
    return streams, (n, degree, frac, version), extensions


def zstd_available() -> bool:
    try:
        _zstd_decompressor()
    except ImportError:
        return False
    return True


def _zstd_decompressor():
    """One zstd frame -> bytes. Trailing skippable frames (extension data) are ignored."""
    try:
        from compression import zstd                  # Python 3.14+

        def one_frame(blob: bytes) -> bytes:
            return zstd.ZstdDecompressor().decompress(blob)
        return one_frame
    except ImportError:
        pass
    try:
        import zstandard
    except ImportError:
        raise ImportError(
            "this .spz is format version 4, which is zstd-compressed. Reading it "
            "needs a zstd module: pip install 'metal-gauss[spz]' (or Python 3.14+)"
        ) from None

    def one_frame(blob: bytes) -> bytes:
        return zstandard.ZstdDecompressor().decompressobj().decompress(blob)
    return one_frame


def _unpack_smallest_three(packed: np.ndarray) -> np.ndarray:
    comp = packed.astype(np.uint8).copy().view("<u4").reshape(-1).astype(np.uint32)
    largest = (comp >> 30).astype(np.int64)
    q = np.zeros((len(comp), 4), np.float32)
    for i in (3, 2, 1, 0):
        take = largest != i
        mag = (comp & 0x1FF).astype(np.float32)
        neg = ((comp >> 9) & 1).astype(bool)
        value = SQRT1_2 * mag / np.float32(511.0)
        q[:, i] = np.where(take, np.where(neg, -value, value), q[:, i])
        comp = np.where(take, comp >> 10, comp)
    rows = np.arange(len(q))
    others = (q * q).sum(axis=1)               # the largest slot is still zero here
    q[rows, largest] = np.sqrt(np.maximum(0.0, 1.0 - others))
    return q
