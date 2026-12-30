"""`--init-ply`: start a new run from the splats in a .ply or .spz.

What must hold is that the trainer starts from the file and not from some
neighbour of it. A model whose quaternions came back normalised, whose
opacities went through a sigmoid and a logit, or whose higher SH bands were
dropped still trains, and still looks plausible; it just starts somewhere the
file never was, and the first held-out number of the new run stops being the
file's. So the round trip is checked bit for bit, the first rendered image
pixel for pixel, and the first held-out PSNR against the exporting run's last.
"""

from __future__ import annotations

import hashlib
import json
import sys

import numpy as np
import pytest
import torch

mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")

KEYS = ("means", "log_scales", "quats", "logit_opac", "sh_dc", "sh_rest")


def _trained(n=64, seed=0, device="cpu"):
    """Parameters as the trainer holds them: pre-activation, quats unnormalised."""
    g = torch.Generator().manual_seed(seed)
    p = {
        "means": torch.randn(n, 3, generator=g) * 0.4 + torch.tensor([0.0, 0.0, 3.0]),
        "log_scales": torch.randn(n, 3, generator=g) * 0.3 - 3.5,
        "quats": torch.randn(n, 4, generator=g) * 2.0,
        # wide enough that a sigmoid/logit trip would not come back exact
        "logit_opac": torch.randn(n, generator=g) * 8.0,
        "sh_dc": torch.randn(n, 1, 3, generator=g) * 0.5,
        "sh_rest": torch.randn(n, 15, 3, generator=g) * 0.1,
    }
    return {k: t.to(device) for k, t in p.items()}


def _load(path, budget, device="cpu"):
    from metal_gauss.train import init_params_from_file, split_sh

    p, info = init_params_from_file(path, budget, device)
    return split_sh(p), info


# ------------------------------------------------------------- the round trip

def test_export_then_init_gives_back_the_same_parameters(tmp_path):
    """Bit for bit, including the unnormalised quaternion and extreme logits."""
    from metal_gauss.train import export_ply

    p = _trained()
    export_ply(p, str(tmp_path / "a.ply"))
    q, info = _load(tmp_path / "a.ply", budget=64)

    for k in KEYS:
        assert torch.equal(q[k].detach(), p[k]), k
        assert q[k].requires_grad and q[k].is_leaf, k
    assert info["splats"] == 64 and info["kept"] == 64
    assert info["padded"] == 0 and info["dropped"] == 0
    assert info["sh_degree"] == 3


@mps
def test_the_first_image_of_an_init_run_is_the_exported_models_image(tmp_path):
    from metal_gauss.dataset import View
    from metal_gauss.render_path import intrinsics, look_at, world_to_camera
    from metal_gauss.train import export_ply, render_view

    n = 3000
    p = {k: t.requires_grad_(True) for k, t in _trained(n, seed=5, device="mps").items()}
    export_ply(p, str(tmp_path / "a.ply"))
    q, _ = _load(tmp_path / "a.ply", budget=n + 500, device="mps")

    eye = torch.tensor([0.3, -0.2, 0.0])
    vm = world_to_camera(look_at(eye, torch.tensor([0.0, 0.0, 3.0])), eye)
    W, H = 128, 96
    v = View("synthetic", torch.zeros(H, W, 3, dtype=torch.uint8), intrinsics(W, H, 50.0), vm)
    before, _, _ = render_view(p, v, n, 3, (1.0, 1.0, 1.0))
    after, _, _ = render_view(q, v, n, 3, (1.0, 1.0, 1.0))
    assert torch.equal(before, after)
    # and the padding rows, were they drawn, would add nothing visible
    padded, _, _ = render_view(q, v, n + 500, 3, (1.0, 1.0, 1.0))
    assert torch.equal(before, padded)


# ----------------------------------------------------------------- SH degree

def _splats_file(path, n, degree, seed=0):
    from metal_gauss.io import Splats, save_splats

    g = torch.Generator().manual_seed(seed)
    sp = Splats(torch.randn(n, 3, generator=g),
                torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=1),
                torch.rand(n, 3, generator=g) * 0.05 + 1e-3,
                torch.rand(n, generator=g) * 0.9 + 0.05,
                torch.randn(n, (degree + 1) ** 2, 3, generator=g), degree)
    save_splats(sp, path)
    return sp


@pytest.mark.parametrize("degree", [0, 1, 2])
def test_a_lower_degree_file_fills_the_missing_bands_with_zeros(tmp_path, degree):
    """A SHARP prediction is degree 0. Zero bands render as if absent."""
    sp = _splats_file(tmp_path / "low.ply", 20, degree)
    q, info = _load(tmp_path / "low.ply", budget=20)

    bases = (degree + 1) ** 2
    sh = torch.cat([q["sh_dc"], q["sh_rest"]], dim=1).detach()
    assert sh.shape == (20, 16, 3)
    assert torch.allclose(sh[:, :bases], sp.sh, atol=1e-6)
    assert torch.equal(sh[:, bases:], torch.zeros_like(sh[:, bases:]))
    assert info["sh_degree"] == degree


def test_a_higher_degree_file_keeps_the_three_bands_the_renderer_draws(tmp_path):
    sp = _splats_file(tmp_path / "deg4.ply", 10, 4)
    q, info = _load(tmp_path / "deg4.ply", budget=10)

    sh = torch.cat([q["sh_dc"], q["sh_rest"]], dim=1).detach()
    assert sh.shape == (10, 16, 3)
    assert torch.allclose(sh, sp.sh[:, :16], atol=1e-6)
    assert info["sh_degree"] == 4


@pytest.mark.parametrize("zero_from, expected", [(1, 0), (4, 1), (9, 2), (16, 3)])
def test_the_warmup_floor_is_the_highest_band_with_anything_in_it(tmp_path, zero_from, expected):
    """An export that never reached band 3 still stores 45 f_rest, all zero there.

    Its nominal degree is 3; nothing has learnt band 3, so warmup must still
    withhold it.
    """
    from metal_gauss.train import export_ply

    p = _trained(20)
    p["sh_rest"][:, zero_from - 1:] = 0.0
    export_ply(p, str(tmp_path / "a.ply"))
    _, info = _load(tmp_path / "a.ply", budget=20)
    assert info["sh_degree"] == 3
    assert info["sh_degree_learnt"] == expected


@pytest.mark.parametrize("step, warmup, floor, expected", [
    (1, 1000, 0, 0), (999, 1000, 0, 0), (1000, 1000, 0, 1), (5000, 1000, 0, 3),
    (1, 1000, 3, 3), (1, 1000, 1, 1), (2500, 1000, 1, 2), (1, 0, 0, 3),
    (1, 1000, 4, 3),
])
def test_sh_warmup_starts_at_the_bands_the_file_already_has(step, warmup, floor, expected):
    """Warmup withholds bands that are not learnt yet; a file's bands are.

    Starting a degree-3 file at degree 0 would render it without its view-
    dependent colour for the first 1000 steps and train the DC band to make
    up for it.
    """
    from metal_gauss.train import sh_degree_at

    assert sh_degree_at(step, warmup, floor) == expected


# -------------------------------------------------------------------- budget

def test_a_file_above_the_budget_keeps_its_most_opaque_splats_in_file_order(tmp_path):
    from metal_gauss.train import export_ply

    p = _trained(100, seed=1)
    export_ply(p, str(tmp_path / "big.ply"))
    q, info = _load(tmp_path / "big.ply", budget=40)
    again, _ = _load(tmp_path / "big.ply", budget=40)

    kept = torch.isin(p["means"][:, 0], q["means"][:, 0].detach())
    assert int(kept.sum()) == 40
    assert p["logit_opac"][kept].min() >= p["logit_opac"][~kept].max(), \
        "no dropped splat is more opaque than a kept one"
    keep = np.sort(np.argsort(-p["logit_opac"].numpy(), kind="stable")[:40])
    for k in KEYS:
        assert torch.equal(q[k].detach(), p[k][keep]), k
        assert torch.equal(q[k], again[k]), f"{k} is not deterministic"
    assert info["kept"] == 40 and info["dropped"] == 60 and info["padded"] == 0


def test_ties_at_the_cut_are_broken_by_file_order(tmp_path):
    from metal_gauss.train import export_ply

    p = _trained(10, seed=2)
    p["logit_opac"][:] = 1.0
    export_ply(p, str(tmp_path / "flat.ply"))
    q, _ = _load(tmp_path / "flat.ply", budget=4)
    assert torch.equal(q["means"].detach(), p["means"][:4])


def test_a_file_below_the_budget_is_padded_with_dead_splats(tmp_path):
    """Capacity the ramp can grow into, or MCMC can relocate onto under --no-grow."""
    from metal_gauss.mcmc import relocate
    from metal_gauss.train import export_ply

    p = _trained(30, seed=3)
    export_ply(p, str(tmp_path / "small.ply"))
    q, info = _load(tmp_path / "small.ply", budget=100)

    for k in KEYS:
        assert q[k].shape[0] == 100, k
        assert torch.equal(q[k][:30].detach(), p[k]), k
        assert torch.isfinite(q[k]).all(), k
    assert (torch.sigmoid(q["logit_opac"][30:]) < 0.005).all(), "padding must be dead"
    assert info["kept"] == 30 and info["padded"] == 70 and info["dropped"] == 0

    with torch.no_grad():
        moved = relocate({k: t.detach() for k, t in q.items()}, active=100)
    already_dead = int((torch.sigmoid(p["logit_opac"]) < 0.005).sum())
    assert moved == 70 + already_dead


def test_growth_clones_the_files_splats_into_the_padding(tmp_path):
    from metal_gauss.mcmc import grow
    from metal_gauss.train import export_ply

    p = _trained(30, seed=4)
    p["logit_opac"][:] = 2.0
    export_ply(p, str(tmp_path / "small.ply"))
    q, _ = _load(tmp_path / "small.ply", budget=100)
    q = {k: t.detach() for k, t in q.items()}

    assert grow(q, target=80, active=30) == 80
    assert (torch.sigmoid(q["logit_opac"][30:80]) > 0.005).all()
    # every clone sits exactly on one of the file's splats
    same = (q["means"][30:80, None, :] == p["means"][None]).all(dim=-1)
    assert same.any(dim=1).all()


# ----------------------------------------------------------------------- spz

def test_an_spz_file_maps_onto_the_same_fields(tmp_path):
    from metal_gauss.spz import load_spz
    from metal_gauss.train import export_ply

    p = _trained(50, seed=6)
    export_ply(p, str(tmp_path / "a.spz"))
    sp = load_spz(tmp_path / "a.spz")
    q, info = _load(tmp_path / "a.spz", budget=50)

    assert info["format"] == "spz" and info["sh_degree"] == 3
    assert torch.equal(q["means"].detach(), sp.means)
    assert torch.equal(q["quats"].detach(), sp.quats)
    # wxyz, the trainer's order, checked against what was written, up to sign
    want = torch.nn.functional.normalize(p["quats"], dim=1)
    got = q["quats"].detach()
    assert torch.minimum((got - want).abs().max(1).values,
                         (got + want).abs().max(1).values).max() < 0.01
    assert torch.allclose(torch.exp(q["log_scales"].detach()), sp.scales, rtol=1e-5)
    assert torch.allclose(torch.sigmoid(q["logit_opac"].detach()),
                          sp.opacities.clamp(1e-6, 1 - 1e-6), atol=1e-6)
    assert torch.equal(torch.cat([q["sh_dc"], q["sh_rest"]], 1).detach(), sp.sh)
    # and it is the scene that was written, up to the format's quantisation
    assert torch.allclose(q["means"].detach(), p["means"], atol=1e-3)


@pytest.mark.parametrize("key, value", [("means", float("nan")), ("log_scales", float("inf")),
                                        ("logit_opac", float("nan"))])
def test_a_file_with_non_finite_values_is_refused(tmp_path, key, value):
    """A NaN logit survives the opacity sort, and NaN trains into everything near it."""
    from metal_gauss.train import export_ply, init_params_from_file

    p = _trained(30)
    p[key][[3, 7]] = value
    export_ply(p, str(tmp_path / "bad.ply"))
    with pytest.raises(ValueError, match="2 of 30 splats"):
        init_params_from_file(tmp_path / "bad.ply", 30, "cpu")


def test_an_unknown_suffix_is_refused(tmp_path):
    from metal_gauss.train import init_params_from_file

    (tmp_path / "a.splat").write_bytes(b"\0" * 64)
    with pytest.raises(ValueError, match="unknown splat format"):
        init_params_from_file(tmp_path / "a.splat", 10, "cpu")


# --------------------------------------------------------------- the report

def test_the_report_records_the_init_file():
    import argparse

    from metal_gauss.train import _run_report

    args = argparse.Namespace(steps=10, budget=100)
    assert _run_report(args, [], 1.0, 100)["init"] == {"source": "scene"}
    init = {"source": "file", "path": "/x/a.ply", "sha256": "ab" * 32}
    assert _run_report(args, [], 1.0, 100, init=init)["init"] == init
    assert _run_report(args, [], 1.0, 100)["export"] is None
    export = {"path": "a.ply", "sha256": "cd" * 32}
    assert _run_report(args, [], 1.0, 100, export=export)["export"] == export


def _main(monkeypatch, *argv, train=None):
    import metal_gauss.train as train_mod

    seen = {}
    if train is None:
        monkeypatch.setattr(train_mod, "train", lambda args: seen.update(vars(args)))
    monkeypatch.setattr(sys, "argv", ["metal-gauss-train", *argv])
    train_mod.main()
    return seen


def test_an_auto_budget_never_drops_the_files_splats(tmp_path, monkeypatch):
    """auto_budget is tuned for a random init; it is no reason to prune a model."""
    _splats_file(tmp_path / "big.ply", 30_001, 0)
    seen = _main(monkeypatch, "--blender", "unused", "--steps", "10",
                 "--init-ply", str(tmp_path / "big.ply"))
    assert seen["budget"] == 30_001

    seen = _main(monkeypatch, "--blender", "unused", "--steps", "10",
                 "--init-ply", str(tmp_path / "big.ply"), "--budget", "500")
    assert seen["budget"] == 500, "an explicit budget subsamples"

    _splats_file(tmp_path / "small.ply", 50, 0)
    seen = _main(monkeypatch, "--blender", "unused", "--steps", "10",
                 "--init-ply", str(tmp_path / "small.ply"))
    assert seen["budget"] == 30_000, "room to grow stays"


def test_an_init_run_trains_at_full_resolution_unless_told_otherwise(tmp_path, monkeypatch):
    """Coarse-to-fine is a curriculum for a random init; it blurs a trained model.

    On lego it took a 27.69 dB export down to 21.27 at step 1000.
    """
    _splats_file(tmp_path / "a.ply", 50, 0)
    init = ("--init-ply", str(tmp_path / "a.ply"))
    assert _main(monkeypatch, "--blender", "x", *init)["num_downscales"] == 0
    assert _main(monkeypatch, "--blender", "x", *init, "--num-downscales", "2")["num_downscales"] == 2
    assert _main(monkeypatch, "--blender", "x")["num_downscales"] == 2
    assert _main(monkeypatch, "--blender", "x", "--num-downscales", "0")["num_downscales"] == 0


def test_the_ramp_notice_is_only_for_a_start_active_the_user_gave(tmp_path, monkeypatch,
                                                                  capsys):
    _splats_file(tmp_path / "a.ply", 50, 0)
    init = ("--blender", "x", "--init-ply", str(tmp_path / "a.ply"))
    _main(monkeypatch, *init)
    assert "--start-active" not in capsys.readouterr().out, "the user never passed it"
    _main(monkeypatch, *init, "--start-active", "1000")
    assert "starts at the file's 50 splats, not --start-active 1,000" in capsys.readouterr().out
    _main(monkeypatch, *init, "--start-active", "50")
    assert "--start-active" not in capsys.readouterr().out, "they agree"
    assert _main(monkeypatch, "--blender", "x", "--budget", "300000")["start_active"] \
        == 50_000, "a big budget still starts at 50k"


@pytest.mark.parametrize("name, content", [("nope.ply", None), ("junk.ply", b"junk"),
                                           ("a.splat", b"\0" * 64)])
def test_a_bad_init_file_stops_before_loading_a_scene(tmp_path, monkeypatch, capsys,
                                                      name, content):
    import metal_gauss.train as train_mod

    if content is not None:
        (tmp_path / name).write_bytes(content)
    monkeypatch.setattr(train_mod, "train", lambda args: pytest.fail("train() ran"))
    monkeypatch.setattr(sys, "argv", ["metal-gauss-train", "--blender", "unused",
                                      "--init-ply", str(tmp_path / name)])
    with pytest.raises(SystemExit):
        train_mod.main()
    assert "--init-ply" in capsys.readouterr().err


# ----------------------------------------------------------------- end to end

def _write_scene(root, n_train=4, n_test=3, size=32):
    """A miniature NeRF-synthetic scene the trainer can actually run on."""
    from PIL import Image

    rng = np.random.default_rng(0)
    for split, n in (("train", n_train), ("test", n_test)):
        (root / split).mkdir(parents=True, exist_ok=True)
        frames = []
        for i in range(n):
            px = rng.integers(0, 256, (size, size, 4), dtype=np.uint8)
            Image.fromarray(px, mode="RGBA").save(root / split / f"r_{i}.png")
            c2w = np.eye(4, dtype=np.float32)
            c2w[:3, 3] = [0.3 * i, 0.2 * (i % 2), 2.0]
            frames.append({"file_path": f"./{split}/r_{i}",
                           "transform_matrix": c2w.tolist()})
        (root / f"transforms_{split}.json").write_text(
            json.dumps({"camera_angle_x": 0.69, "frames": frames}))
    return root


@mps
def test_an_init_run_starts_at_the_exported_runs_psnr(tmp_path, monkeypatch):
    """The real check in miniature: export, start from it, compare step 0."""
    import metal_gauss.train as train_mod

    scene = _write_scene(tmp_path / "mini")
    common = ["--blender", str(scene), "--max-resolution", "32",
              "--eval-every", "1000", "--relocate-every", "10", "--sh-warmup", "10"]

    monkeypatch.setattr(sys, "argv", ["metal-gauss-train", *common, "--steps", "30",
                                      "--num-downscales", "0",
                                      "--budget", "3000", "--start-active", "1000",
                                      "--export", str(tmp_path / "a.ply"),
                                      "--report", str(tmp_path / "a.json")])
    train_mod.main()
    a = json.loads((tmp_path / "a.json").read_text())

    degrees = []
    real_render = train_mod.render_view

    def spy(p, v, active, sh_deg=3, *a, **kw):
        degrees.append(sh_deg)
        return real_render(p, v, active, sh_deg, *a, **kw)

    monkeypatch.setattr(train_mod, "render_view", spy)
    monkeypatch.setattr(sys, "argv", ["metal-gauss-train", *common, "--steps", "20",
                                      "--budget", "4000",
                                      "--init-ply", str(tmp_path / "a.ply"),
                                      "--report", str(tmp_path / "b.json")])
    train_mod.main()
    b = json.loads((tmp_path / "b.json").read_text())
    assert degrees == [3] * 20, "every step draws the file's three bands"

    n = a["metrics"]["n_splats"]
    first = b["log"][0]
    assert first["step"] == 0 and first["active"] == n
    assert first["psnr"] == a["final_psnr"], "the same splats must score the same"
    assert b["resolved"]["start_active"] == n, "growth ramps from the file's count"
    assert n < b["metrics"]["n_splats"] <= 4000, "and grows into the padding"
    assert b["resolved"]["num_downscales"] == 0, "full resolution unless asked"

    init = b["init"]
    assert init["source"] == "file"
    assert init["path"] == str(tmp_path / "a.ply"), "as given; the hash is the identity"
    assert init["sha256"] == hashlib.sha256((tmp_path / "a.ply").read_bytes()).hexdigest()
    assert a["export"] == {"path": str(tmp_path / "a.ply"), "sha256": init["sha256"]}, \
        "the exporting run's report names the file the init run started from"
    assert b["export"] is None
    assert (init["splats"], init["kept"], init["padded"]) == (n, n, 4000 - n)
    assert a["init"] == {"source": "scene"}


@mps
def test_a_failed_export_still_writes_the_report(tmp_path, monkeypatch):
    """The export is written before the report so the report can hash it. A full
    disk, or an .spz past its +-2048 range, must not take the report with it."""
    import metal_gauss.train as train_mod

    def full_disk(*a, **kw):
        raise OSError("No space left on device")

    scene = _write_scene(tmp_path / "mini")
    monkeypatch.setattr(train_mod, "export_ply", full_disk)
    monkeypatch.setattr(sys, "argv", ["metal-gauss-train", "--blender", str(scene),
                                      "--max-resolution", "32", "--steps", "5",
                                      "--budget", "2000", "--start-active", "1000",
                                      "--export", str(tmp_path / "a.ply"),
                                      "--report", str(tmp_path / "a.json")])
    with pytest.raises(OSError, match="No space left"):
        train_mod.main()
    rep = json.loads((tmp_path / "a.json").read_text())
    assert rep["export"] == {"path": str(tmp_path / "a.ply"),
                             "error": "OSError: No space left on device"}
    assert rep["final_psnr"] is not None
