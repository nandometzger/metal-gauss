"""Reading and writing .spz (#32), held to Niantic's reference library.

The fixtures under tests/fixtures/spz were written and read back by the reference
itself (tests/fixtures/spz/regenerate.py says how), so these tests compare against
the format's own implementation without building it. Everything here runs on
the CPU; the one render goes through torch_ref.
"""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from metal_gauss import spz
from metal_gauss.io import Splats, load_ply, load_splats, save_splats
from metal_gauss.sh import eval_sh

DATA = Path(__file__).parent / "fixtures" / "spz"
REF = np.load(DATA / "ref_decoded.npz")
STREAMS = ("positions", "alphas", "colors", "scales", "rotations", "sh")

needs_zstd = pytest.mark.skipif(not spz.zstd_available(),
                                reason="SPZ version 4 needs zstandard (or Python 3.14+)")


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x.astype(np.float64)))


def _random_splats(n: int, degree: int, seed: int = 0) -> Splats:
    g = torch.Generator().manual_seed(seed)
    bases = (degree + 1) ** 2
    q = torch.randn(n, 4, generator=g)
    sh = torch.empty(n, bases, 3).uniform_(-0.9, 0.9, generator=g)
    sh[:, 0] = torch.empty(n, 3).uniform_(-2.0, 2.0, generator=g)
    return Splats(
        means=torch.empty(n, 3).uniform_(-50.0, 50.0, generator=g),
        quats=q / q.norm(dim=1, keepdim=True),
        scales=torch.exp(torch.empty(n, 3).uniform_(-8.0, 4.0, generator=g)),
        opacities=torch.rand(n, generator=g),
        sh=sh, sh_degree=degree,
    )


def _streams(payload: bytes, degree: int, n: int, version: int = 3) -> dict[str, np.ndarray]:
    out, at = {}, 16
    for name, size in zip(STREAMS, spz._sizes(n, degree, version)):
        out[name] = np.frombuffer(payload[at:at + size], np.uint8).astype(int)
        at += size
    return out


# ---------------------------------------------------------------- against the reference


@pytest.mark.parametrize("degree", [0, 3])
@pytest.mark.parametrize("version", [2, 3, pytest.param(4, marks=needs_zstd)])
def test_reads_what_the_reference_reads(version, degree):
    """Each of the reference's files decodes to what the reference decodes."""
    key = f"v{version}_deg{degree}"
    sp = spz.load_spz(DATA / f"ref_{key}.spz")
    n = len(sp)
    ref = {a: REF[f"{key}_{a}"] for a in ("positions", "scales", "rotations",
                                          "alphas", "colors", "sh")}

    assert n == 48 and sp.sh_degree == degree
    np.testing.assert_allclose(sp.means.numpy(), ref["positions"].reshape(n, 3), atol=1e-6)
    np.testing.assert_allclose(np.log(sp.scales.numpy()), ref["scales"].reshape(n, 3),
                               atol=1e-5)
    np.testing.assert_allclose(sp.opacities.numpy(), _sigmoid(ref["alphas"]), atol=1e-6)
    np.testing.assert_allclose(sp.sh[:, 0].numpy(), ref["colors"].reshape(n, 3), atol=1e-6)
    if degree:
        np.testing.assert_allclose(sp.sh[:, 1:].numpy(), ref["sh"].reshape(n, -1, 3),
                                   atol=1e-6)
    q_ref = ref["rotations"].reshape(n, 4)[:, [3, 0, 1, 2]]              # xyzw -> wxyz
    q_ref /= np.linalg.norm(q_ref, axis=1, keepdims=True)
    assert np.abs((sp.quats.numpy() * q_ref).sum(1)).min() > 1 - 1e-6


@pytest.mark.parametrize("degree", [0, 3])
def test_writes_the_bytes_the_reference_writes(tmp_path, degree):
    """From the same .ply, our file holds the reference's version-3 bytes.

    Scales pass through a log and rotations through a normalisation, both in
    float32, where a last-bit difference between platforms could round one
    byte the other way. Those two allow that; the rest must be identical.
    """
    sp = load_ply(DATA / f"input_deg{degree}.ply")
    spz.save_spz(sp, tmp_path / "ours.spz")
    ours = gzip.decompress((tmp_path / "ours.spz").read_bytes())
    ref = gzip.decompress((DATA / f"ref_v3_deg{degree}.spz").read_bytes())

    assert len(ours) == len(ref)
    assert ours[:16] == ref[:16], "header"
    a, b = _streams(ours, degree, len(sp)), _streams(ref, degree, len(sp))
    for name in ("positions", "alphas", "colors", "sh"):
        assert (a[name] == b[name]).all(), name
    assert np.abs(a["scales"] - b["scales"]).max() <= 1
    qa = spz._unpack_smallest_three(a["rotations"].astype(np.uint8).reshape(-1, 4))
    qb = spz._unpack_smallest_three(b["rotations"].astype(np.uint8).reshape(-1, 4))
    assert np.abs((qa * qb).sum(1)).min() > 1 - 1e-5


# ---------------------------------------------------------------- the format itself


@pytest.mark.parametrize("degree", [0, 1, 2, 3])
def test_a_round_trip_stays_within_the_quantisation(tmp_path, degree):
    sp = _random_splats(500, degree, seed=degree)
    spz.save_spz(sp, tmp_path / "s.spz")
    back = spz.load_spz(tmp_path / "s.spz")

    assert len(back) == len(sp) and back.sh_degree == degree
    eps = 1e-5
    assert (back.means - sp.means).abs().max() <= 0.5 / 4096 + eps
    assert (back.scales.log() - sp.scales.log()).abs().max() <= 0.5 / 16 + eps
    assert (back.opacities - sp.opacities).abs().max() <= 0.5 / 255 + eps
    assert (back.sh[:, 0] - sp.sh[:, 0]).abs().max() <= 0.5 / (0.15 * 255) + eps
    if degree:
        # Rounded to 8 bits, then to 5 (degree 1) or 4 (degrees 2+) significant bits.
        assert (back.sh[:, 1:4] - sp.sh[:, 1:4]).abs().max() <= (0.5 + 4) / 128 + eps
    if degree >= 2:
        assert (back.sh[:, 4:] - sp.sh[:, 4:]).abs().max() <= (0.5 + 8) / 128 + eps
    dots = (back.quats * sp.quats).sum(1).abs()
    assert dots.min() > 1 - 2e-6, "smallest-three keeps 9 bits per component"


def test_exact_halves_round_away_from_zero_as_the_reference_does(tmp_path):
    """C's std::round, not numpy's round-half-to-even: 2.5 steps is 3, not 2."""
    sp = _random_splats(2, 0)
    step = 1 / 4096
    sp.means = torch.tensor([[2.5 * step, 0.0, 0.0], [-2.5 * step, 0.0, 0.0]])
    spz.save_spz(sp, tmp_path / "half.spz")
    back = spz.load_spz(tmp_path / "half.spz")
    torch.testing.assert_close(back.means[:, 0], torch.tensor([3 * step, -3 * step]))


def test_the_same_splats_give_the_same_bytes(tmp_path):
    sp = _random_splats(64, 3)
    spz.save_spz(sp, tmp_path / "a.spz")
    spz.save_spz(sp, tmp_path / "b.spz")
    assert (tmp_path / "a.spz").read_bytes() == (tmp_path / "b.spz").read_bytes()


def test_an_empty_scene_round_trips(tmp_path):
    sp = _random_splats(0, 3)
    spz.save_spz(sp, tmp_path / "e.spz")
    back = spz.load_spz(tmp_path / "e.spz")
    assert len(back) == 0 and back.sh_degree == 3 and back.sh.shape == (0, 16, 3)


def test_the_antialiased_flag_is_written(tmp_path):
    spz.save_spz(_random_splats(4, 0), tmp_path / "aa.spz", antialiased=True)
    header = gzip.decompress((tmp_path / "aa.spz").read_bytes())[:16]
    assert struct.unpack("<IIIBBBB", header)[5] & spz.FLAG_ANTIALIASED


# ---------------------------------------------------------------- the frame change


def test_sh_signs_follow_from_the_basis():
    """`_sh_signs` is what flipping each axis does to this repo's SH basis."""
    g = torch.Generator().manual_seed(0)
    coeffs = torch.randn(256, 16, 3, generator=g, dtype=torch.float64)
    dirs = torch.randn(256, 3, generator=g, dtype=torch.float64)
    dirs = dirs / dirs.norm(dim=1, keepdim=True)
    for signs in ([1, -1, -1], [-1, 1, 1], [1, 1, -1], [-1, -1, -1]):
        s = torch.tensor(signs, dtype=torch.float64)
        flipped = coeffs.clone()
        flipped[:, 1:] *= torch.as_tensor(spz._sh_signs(*signs), dtype=torch.float64)[:, None]
        torch.testing.assert_close(eval_sh(3, flipped, dirs * s), eval_sh(3, coeffs, dirs))


def test_what_is_stored_is_the_same_scene_turned_about_x():
    """Rendered through the matching camera, the RUB copy is the same image.

    This is the check on positions, rotations and view-dependent colour
    together: a sign wrong in any one of them changes the picture.
    """
    from metal_gauss import torch_ref

    sp = _random_splats(300, 3, seed=7)
    sp.means = sp.means * 0.02                     # inside a camera's view
    sp.scales = sp.scales.clamp(0.002, 0.05)
    flip = np.array([1, -1, -1], np.float32)
    m, q, sh = spz.change_frame(sp.means.numpy(), sp.quats.numpy(), sp.sh.numpy(), flip)

    W = H = 48
    K = torch.tensor([[60.0, 0, 24], [0, 60.0, 24], [0, 0, 1]])
    view = torch.eye(4)
    view[:3, :3] = torch.tensor([[0.96, 0.0, -0.28], [0.0, 1.0, 0.0], [0.28, 0.0, 0.96]])
    view[2, 3] = 2.0
    to_rub = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0]))   # RUB point -> RDF point

    a, _, _ = torch_ref.render(sp.means, sp.quats, sp.scales, sp.opacities, sp.sh, K, view,
                               W, H, sh_degree=3)
    b, _, _ = torch_ref.render(torch.as_tensor(m), torch.as_tensor(q), sp.scales,
                               sp.opacities, torch.as_tensor(sh), K, view @ to_rub,
                               W, H, sh_degree=3)
    assert a.abs().sum() > 0, "the camera must see something"
    torch.testing.assert_close(b, a, atol=1e-4, rtol=0)


# ---------------------------------------------------------------- refusals


def _legacy(payload: bytes, **fields) -> bytes:
    header = dict(zip(("magic", "version", "n", "degree", "frac", "flags", "reserved"),
                      struct.unpack("<IIIBBBB", payload[:16])))
    header.update(fields)
    return gzip.compress(struct.pack("<IIIBBBB", *header.values()) + payload[16:])


@pytest.fixture
def ref_payload() -> bytes:
    return gzip.decompress((DATA / "ref_v3_deg3.spz").read_bytes())


@pytest.mark.parametrize("change, message", [
    (dict(magic=0x12345678), "magic"),
    (dict(version=1), "version 1"),
    (dict(version=9), "unsupported SPZ version 9"),
    (dict(degree=4), "SH degree 4"),
    (dict(n=49), "truncated"),
])
def test_a_bad_header_is_refused_by_name(tmp_path, ref_payload, change, message):
    path = tmp_path / "bad.spz"
    path.write_bytes(_legacy(ref_payload, **change))
    with pytest.raises(ValueError, match=message):
        spz.load_spz(path)


def test_a_file_that_is_not_spz_is_refused(tmp_path):
    (tmp_path / "x.spz").write_bytes(b"ply\nformat ascii 1.0\n")
    with pytest.raises(ValueError, match="not an SPZ file"):
        spz.load_spz(tmp_path / "x.spz")


def test_positions_out_of_range_are_refused_not_wrapped(tmp_path):
    sp = _random_splats(8, 0)
    sp.means[3, 1] = 3000.0
    with pytest.raises(ValueError, match="2048"):
        spz.save_spz(sp, tmp_path / "far.spz")


def test_non_finite_values_are_refused(tmp_path):
    sp = _random_splats(8, 0)
    sp.scales[2, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        spz.save_spz(sp, tmp_path / "nan.spz")


def test_version_4_without_zstd_says_what_to_install(monkeypatch):
    def missing():
        raise ImportError("this .spz is format version 4, which is zstd-compressed. "
                          "Reading it needs a zstd module: pip install 'metal-gauss[spz]'")
    monkeypatch.setattr(spz, "_zstd_decompressor", missing)
    with pytest.raises(ImportError, match=r"metal-gauss\[spz\]"):
        spz.load_spz(DATA / "ref_v4_deg3.spz")


# ---------------------------------------------------------------- the coordinate extension


def _with_coordinate_system(payload: bytes, value: int) -> bytes:
    """The reference's file, declaring it is stored in coordinate system `value`."""
    record = struct.pack("<III", spz.EXT_COORDINATE_SYSTEM, 4, value)   # type, length, value
    flags = payload[14] | spz.FLAG_HAS_EXTENSIONS                        # header byte 14
    return _legacy(payload + record, flags=flags)


def test_a_file_stored_in_rdf_is_read_without_turning_it(tmp_path, ref_payload):
    plain = spz.load_spz(DATA / "ref_v3_deg3.spz")
    (tmp_path / "rdf.spz").write_bytes(_with_coordinate_system(ref_payload, spz.RDF))
    as_rdf = spz.load_spz(tmp_path / "rdf.spz")
    torch.testing.assert_close(as_rdf.means, plain.means * torch.tensor([1.0, -1.0, -1.0]))


def test_a_rotated_frame_is_refused_rather_than_misread(tmp_path, ref_payload):
    (tmp_path / "rfu.spz").write_bytes(_with_coordinate_system(ref_payload, 12))   # RFU
    with pytest.raises(NotImplementedError, match="rotated family"):
        spz.load_spz(tmp_path / "rfu.spz")


# ---------------------------------------------------------------- choosing by suffix


def test_the_suffix_picks_the_format(tmp_path):
    sp = _random_splats(32, 1)
    save_splats(sp, tmp_path / "s.spz")
    save_splats(sp, tmp_path / "s.ply")
    assert (tmp_path / "s.spz").read_bytes()[:2] == b"\x1f\x8b"
    assert (tmp_path / "s.ply").read_bytes()[:3] == b"ply"
    assert len(load_splats(tmp_path / "s.spz")) == len(load_splats(tmp_path / "s.ply")) == 32
    with pytest.raises(ValueError, match="unknown splat format"):
        save_splats(sp, tmp_path / "s.splat")


def test_the_trainer_exports_an_spz_that_matches_its_ply(tmp_path):
    """`--export scene.spz` writes the .ply's scene, quantised, with the AA flag."""
    from metal_gauss.train import export_ply

    g = torch.Generator().manual_seed(3)
    n = 200
    p = {"means": torch.empty(n, 3).uniform_(-5, 5, generator=g),
         "quats": torch.randn(n, 4, generator=g),
         "log_scales": torch.empty(n, 3).uniform_(-6, 0, generator=g),
         "logit_opac": torch.randn(n, generator=g),
         "sh_dc": torch.empty(n, 1, 3).uniform_(-1.5, 1.5, generator=g),
         "sh_rest": torch.empty(n, 15, 3).uniform_(-0.5, 0.5, generator=g)}
    export_ply(p, str(tmp_path / "s.ply"))
    export_ply(p, str(tmp_path / "s.spz"), antialiased=True)

    ply, packed = load_splats(tmp_path / "s.ply"), load_splats(tmp_path / "s.spz")
    assert packed.sh_degree == ply.sh_degree == 3
    assert (packed.means - ply.means).abs().max() <= 0.5 / 4096 + 1e-5
    assert (packed.opacities - ply.opacities).abs().max() <= 0.5 / 255 + 1e-5
    assert (packed.sh - ply.sh).abs().max() <= (0.5 + 8) / 128 + 1e-5
    assert (packed.quats * ply.quats).sum(1).abs().min() > 1 - 2e-6
    header = gzip.decompress((tmp_path / "s.spz").read_bytes())[:16]
    assert struct.unpack("<IIIBBBB", header)[5] & spz.FLAG_ANTIALIASED


def test_convert_writes_either_way(tmp_path, capsys):
    from metal_gauss.convert import main

    save_splats(_random_splats(100, 3), tmp_path / "a.ply")
    main([str(tmp_path / "a.ply"), str(tmp_path / "a.spz")])
    main([str(tmp_path / "a.spz"), str(tmp_path / "b.ply")])
    assert len(load_splats(tmp_path / "b.ply")) == 100
    assert "100 splats" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="same file"):
        main([str(tmp_path / "a.spz"), str(tmp_path / "a.spz")])


def test_convert_reports_small_file_sizes(tmp_path, capsys):
    from metal_gauss.convert import main

    dst = tmp_path / "scene.spz"
    main([str(DATA / "input_deg3.ply"), str(dst)])
    # Compressed size can vary with the zlib version.
    assert f"12.8 kB -> {dst.stat().st_size / 1000:.1f} kB" in capsys.readouterr().err


@pytest.mark.parametrize("size, expected", [
    (0, "0 B"),
    (999, "999 B"),
    (1_000, "1.0 kB"),
    # The unit follows the rounded value: no "1000.0 kB" just under a threshold.
    (999_949, "999.9 kB"),
    (999_950, "1.0 MB"),
    (1_000_000, "1.0 MB"),
    (141_600_000, "141.6 MB"),
    (999_949_999, "999.9 MB"),
    (999_950_000, "1.0 GB"),
    (1_000_000_000, "1.0 GB"),
])
def test_convert_size_units(size, expected):
    from metal_gauss.convert import _format_size

    assert _format_size(size) == expected
