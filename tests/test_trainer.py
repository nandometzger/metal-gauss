"""Trainer-component tests: SSIM vs skimage, MCMC invariants."""

from __future__ import annotations

import numpy as np
import pytest
import torch

mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")


@mps
def test_ssim_matches_skimage():
    from skimage.metrics import structural_similarity

    from metal_gauss.train import _gaussian_kernel, ssim

    rng = np.random.default_rng(0)
    a = rng.random((64, 96, 3)).astype(np.float32)
    b = np.clip(a + rng.normal(0, 0.1, a.shape).astype(np.float32), 0, 1)

    ours = ssim(torch.tensor(a, device="mps"), torch.tensor(b, device="mps"),
                _gaussian_kernel(device="mps")).item()
    theirs = structural_similarity(a, b, channel_axis=2, data_range=1.0,
                                   gaussian_weights=True, sigma=1.5,
                                   use_sample_covariance=False)
    assert abs(ours - theirs) < 0.02, f"{ours} vs skimage {theirs}"


def _params(n=500, dead_frac=0.3, device="cpu"):
    g = torch.Generator().manual_seed(0)
    logit = torch.full((n,), 2.0)
    dead = torch.randperm(n, generator=g)[: int(n * dead_frac)]
    logit[dead] = -8.0                       # sigmoid ~ 0.0003 < thresh
    return {
        "means": torch.randn(n, 3, generator=g),
        "log_scales": torch.randn(n, 3, generator=g) * 0.1 - 3,
        "quats": torch.randn(n, 4, generator=g),
        "logit_opac": logit,
        "sh": torch.randn(n, 16, 3, generator=g),
    }, dead


def test_relocate_preserves_budget_and_revives_dead():
    from metal_gauss.mcmc import relocate

    p, dead = _params()
    n = len(p["means"])
    moved = relocate(p)
    assert moved == len(dead)
    for k, t in p.items():
        assert len(t) == n, f"{k} changed size"     # fixed budget: never grows
    opac = torch.sigmoid(p["logit_opac"])
    assert (opac[dead] > 0.005).all(), "relocated gaussians must be alive"


def test_relocate_noop_when_all_alive():
    from metal_gauss.mcmc import relocate

    p, _ = _params(dead_frac=0.0)
    before = {k: t.clone() for k, t in p.items()}
    assert relocate(p) == 0
    for k in p:
        assert torch.equal(p[k], before[k])


def test_noise_only_moves_transparent_gaussians():
    from metal_gauss.mcmc import add_noise

    p, dead = _params()
    before = p["means"].clone()
    add_noise(p, lr_means=2e-4)
    delta = (p["means"] - before).norm(dim=1)
    alive = torch.ones(len(delta), dtype=bool)
    alive[dead] = False
    # transparent gaussians random-walk, opaque ones barely move
    assert delta[dead].mean() > 50 * max(delta[alive].mean().item(), 1e-12)


def test_selective_adam_matches_dense_on_fully_visible():
    """With everything visible, SelectiveAdam must equal torch.optim.Adam."""
    from metal_gauss.selective_adam import SelectiveAdam

    torch.manual_seed(0)
    a = torch.randn(50, 3, requires_grad=True)
    b = a.detach().clone().requires_grad_(True)
    dense = torch.optim.Adam([b], lr=1e-2, eps=1e-15)
    sel = SelectiveAdam([{"params": [a], "lr": 1e-2}], eps=1e-15)
    vis = torch.ones(50, dtype=torch.bool)

    for _ in range(5):
        for t in (a, b):
            t.grad = None
        (a.square().sum()).backward()
        (b.square().sum()).backward()
        sel.step(vis)
        dense.step()
    assert torch.allclose(a, b, atol=1e-6), (a - b).abs().max()


def test_selective_adam_leaves_invisible_untouched():
    from metal_gauss.selective_adam import SelectiveAdam

    torch.manual_seed(1)
    t = torch.randn(40, 3, requires_grad=True)
    before = t.detach().clone()
    sel = SelectiveAdam([{"params": [t], "lr": 1e-2}])
    vis = torch.zeros(40, dtype=torch.bool)
    vis[:10] = True
    t.grad = torch.randn(40, 3)
    sel.step(vis)
    assert not torch.allclose(t[:10], before[:10])
    assert torch.equal(t[10:], before[10:])


def test_selective_adam_pads_active_mask_for_preallocated_gaussians():
    """A high-visibility active set must not update inactive capacity rows."""
    from metal_gauss.selective_adam import SelectiveAdam

    t = torch.ones(12, 2, requires_grad=True)
    before = t.detach().clone()
    opt = SelectiveAdam([{"params": [t], "lr": 1e-2}])
    visible = torch.ones(8, dtype=torch.bool)  # active < preallocated budget
    t.grad = torch.ones_like(t)
    opt.step(visible)

    assert not torch.equal(t[:8], before[:8])
    assert torch.equal(t[8:], before[8:])
    assert torch.equal(opt.state[t]["steps"],
                       torch.cat([torch.ones(8), torch.zeros(4)]))


def test_selective_adam_matches_dense_for_an_auxiliary_group():
    """Appearance parameters must use ordinary Adam, not Gaussian indexing."""
    from metal_gauss.selective_adam import SelectiveAdam

    torch.manual_seed(2)
    gaussians = torch.randn(12, 3, requires_grad=True)
    appearance = torch.randn(4, 3, requires_grad=True)
    appearance_ref = appearance.detach().clone().requires_grad_(True)
    opt = SelectiveAdam([{"params": [gaussians], "lr": 1e-2}])
    opt.add_param_group({"params": [appearance], "lr": 3e-3,
                         "name": "appearance", "rowwise": False})
    dense = torch.optim.Adam([appearance_ref], lr=3e-3, eps=1e-15)
    visible = torch.zeros(12, dtype=torch.bool)
    visible[:3] = True

    for _ in range(3):
        gaussians.grad = torch.randn_like(gaussians)
        appearance.grad = torch.randn_like(appearance)
        appearance_ref.grad = appearance.grad.clone()
        opt.step(visible)
        dense.step()

    assert torch.allclose(appearance, appearance_ref, atol=1e-6)
    assert "step" in opt.state[appearance]
    assert "steps" not in opt.state[appearance]


def test_trainer_optimizer_updates_appearance_densely_under_selective_adam():
    """The trainer's appearance group has one row per image, not per Gaussian.

    Four images against twelve Gaussians: a rowwise update would either raise
    on the row count or index the images with a Gaussian visibility mask.
    """
    from metal_gauss.appearance import AppearanceModel
    from metal_gauss.train import make_optimizer

    torch.manual_seed(4)
    n = 12
    p = {"means": torch.randn(n, 3), "log_scales": torch.randn(n, 3),
         "quats": torch.randn(n, 4), "logit_opac": torch.randn(n),
         "sh_dc": torch.randn(n, 1, 3), "sh_rest": torch.randn(n, 15, 3)}
    appearance = AppearanceModel(4, "gain_bias", device="cpu")
    opt = make_optimizer(p, 1e-3, selective=True, appearance=appearance,
                         lr_appearance=1e-2)
    for t in list(p.values()) + list(appearance.parameters()):
        t.grad = torch.ones_like(t)
    visible = torch.zeros(n, dtype=torch.bool)
    visible[:3] = True

    opt.step(visible)

    assert torch.all(appearance.gain != 1.0), "every image's gain must move"
    assert torch.all(appearance.bias != 0.0), "every image's bias must move"


def test_trainer_selective_adam_defaults_to_sh_only_with_global_steps():
    """The one configuration that measured quality-neutral on NeRF-synthetic.
    Skipping geometry too, or bias-correcting per gaussian, cost 0.4-1.2 dB."""
    from metal_gauss.train import make_optimizer

    n = 12
    p = {"means": torch.randn(n, 3), "log_scales": torch.randn(n, 3),
         "quats": torch.randn(n, 4), "logit_opac": torch.randn(n),
         "sh_dc": torch.randn(n, 1, 3), "sh_rest": torch.randn(n, 15, 3)}
    opt = make_optimizer(p, 1e-3, selective=True)
    assert {g["name"]: g["rowwise"] for g in opt.param_groups} == {
        "means": False, "scales": False, "quats": False, "opac": False,
        "sh_dc": True, "sh_rest": True}
    assert opt.row_steps is False


def test_selective_adam_exposes_standard_state_and_resettable_steps():
    """MCMC can clear moments and per-Gaussian bias-correction history."""
    from metal_gauss.mcmc import reset_adam_state
    from metal_gauss.selective_adam import SelectiveAdam

    t = torch.ones(8, 2, requires_grad=True)
    opt = SelectiveAdam([{"params": [t], "lr": 1e-2}])
    visible = torch.ones(8, dtype=torch.bool)
    t.grad = torch.ones_like(t)
    opt.step(visible)

    state = opt.state[t]
    assert {"exp_avg", "exp_avg_sq", "steps"} <= state.keys()
    assert torch.all(state["steps"] == 1)
    assert state["exp_avg"].abs().sum() > 0

    reset_adam_state(opt, {"means": t}, torch.tensor([1, 6]))
    assert torch.equal(state["steps"][[1, 6]], torch.zeros(2))
    assert state["exp_avg"][[1, 6]].abs().sum() == 0
    assert state["exp_avg_sq"][[1, 6]].abs().sum() == 0
    assert torch.all(state["steps"][[0, 2, 3, 4, 5, 7]] == 1)


# ---------------------------------------------------------------- MCMC math

def test_relocation_opacity_composites_back():
    """N copies at o_new must composite back to the original opacity."""
    from metal_gauss.mcmc import relocate

    torch.manual_seed(0)
    n = 200
    p = {
        "means": torch.randn(n, 3), "quats": torch.randn(n, 4),
        "log_scales": torch.full((n, 3), -3.0), "sh": torch.randn(n, 16, 3),
        "logit_opac": torch.full((n,), 2.0),
    }
    p["logit_opac"][:120] = -8.0            # 120 dead onto 80 live -> N>2 forced
    o_before = torch.sigmoid(p["logit_opac"][120:]).clone()
    relocate(p)
    o_after = torch.sigmoid(p["logit_opac"])
    # every gaussian is now alive
    assert (o_after > 0.005).all()
    # and the *stack* is not systematically more opaque than the original
    assert o_after.max() <= o_before.max() + 1e-5


def test_relocation_handles_duplicate_picks():
    """Regression: multinomial(replacement=True) repeats must not last-write-win.

    With many dead and one live gaussian, every dead index picks the same
    target. The correct result is an N-way split (all copies much fainter
    than the source); the buggy scatter produced near-full-opacity clones.
    """
    from metal_gauss.mcmc import relocate

    n = 33
    p = {
        "means": torch.zeros(n, 3), "quats": torch.zeros(n, 4),
        "log_scales": torch.full((n, 3), -3.0), "sh": torch.zeros(n, 16, 3),
        "logit_opac": torch.full((n,), -8.0),
    }
    p["logit_opac"][0] = 4.0                      # exactly one live target
    o_src = torch.sigmoid(p["logit_opac"][0]).item()
    relocate(p)
    o = torch.sigmoid(p["logit_opac"])
    assert (o > 0.005).all(), "all should be revived"
    # N=33 way split: each copy must be far fainter than the source
    assert o.max() < o_src * 0.5, f"max {o.max():.3f} vs source {o_src:.3f}"


def test_relocation_zeroes_adam_state():
    from metal_gauss.mcmc import relocate

    n = 60
    p = {
        "means": torch.randn(n, 3, requires_grad=True),
        "quats": torch.randn(n, 4, requires_grad=True),
        "log_scales": torch.full((n, 3), -3.0, requires_grad=True),
        "sh": torch.randn(n, 16, 3, requires_grad=True),
        "logit_opac": torch.full((n,), 2.0, requires_grad=True),
    }
    with torch.no_grad():
        p["logit_opac"][:20] = -8.0
    opt = torch.optim.Adam(list(p.values()), lr=1e-3)
    for t in p.values():
        t.grad = torch.randn_like(t)
    opt.step()
    assert opt.state[p["means"]]["exp_avg"].abs().sum() > 0
    with torch.no_grad():
        relocate(p, opt=opt)
    dead_rows = opt.state[p["means"]]["exp_avg"][:20]
    assert dead_rows.abs().sum() == 0, "relocated rows must have zeroed momentum"


def test_grow_ramps_active_count():
    from metal_gauss.mcmc import grow

    n = 1000
    p = {
        "means": torch.randn(n, 3), "quats": torch.randn(n, 4),
        "log_scales": torch.full((n, 3), -3.0), "sh": torch.randn(n, 16, 3),
        "logit_opac": torch.full((n,), 2.0),
    }
    new_active = grow(p, target=400, active=200)
    assert new_active == 400
    assert (torch.sigmoid(p["logit_opac"][200:400]) > 0.005).all()
    # capped at the preallocated size
    assert grow(p, target=5000, active=400) == n


def test_noise_anneals_with_lr():
    from metal_gauss.mcmc import add_noise

    n = 500
    def fresh():
        torch.manual_seed(3)
        return {
            "means": torch.zeros(n, 3),
            "quats": torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1),
            "log_scales": torch.full((n, 3), -3.0),
            "sh": torch.zeros(n, 16, 3),
            "logit_opac": torch.full((n,), -8.0),      # all transparent
        }
    hot, cold = fresh(), fresh()
    add_noise(hot, lr_means=2e-4)
    add_noise(cold, lr_means=2e-6)                     # 100x decayed
    assert hot["means"].norm() > 50 * cold["means"].norm()


@mps
def test_grad_gate_densification_runs(tmp_path, monkeypatch):
    """`--densify-weight grad_gate` once named its gate tensor `live`, the
    viewer's handle, and crashed at the first densification step, viewer or not."""
    import json
    import sys

    import metal_gauss.train as train_mod
    from test_blender_loading import _write_scene

    gates = []
    real_relocate = train_mod.relocate

    def spy(p, *a, weights=None, **kw):
        gates.append((weights, kw["active"]))
        return real_relocate(p, *a, weights=weights, **kw)

    monkeypatch.setattr(train_mod, "relocate", spy)
    scene = _write_scene(tmp_path / "mini")
    monkeypatch.setattr(sys, "argv", [
        "metal-gauss-train", "--blender", str(scene), "--max-resolution", "16",
        "--steps", "30", "--relocate-every", "10", "--eval-every", "1000",
        "--num-downscales", "0", "--budget", "2000", "--start-active", "1000",
        "--densify-weight", "grad_gate", "--report", str(tmp_path / "r.json")])
    train_mod.main()

    assert json.loads((tmp_path / "r.json").read_text())["final_psnr"] > 0
    assert len(gates) == 2, "relocation ran at steps 10 and 20"
    gated = [(w, a) for w, a in gates if w is not None]
    assert gated, "no step had a gradient to gate on"
    # over the active rows only: the rows past `active` are always zero
    assert all(0 < int((w[:a] > 0).sum()) < a for w, a in gated), \
        "the gate should keep some active gaussians and drop others"


# ---------------------------------------------------------------- CLI + report

@pytest.mark.parametrize("flags, expected", [
    ([], True),
    (["--lr-scene-scaled"], True),
    (["--no-lr-scene-scaled"], False),
])
def test_lr_scene_scaled_can_be_switched_off(monkeypatch, flags, expected):
    import sys

    import metal_gauss.train as train_mod

    seen = {}
    monkeypatch.setattr(train_mod, "train", lambda args: seen.update(vars(args)))
    monkeypatch.setattr(sys, "argv",
                        ["metal-gauss-train", "--blender", "unused", *flags])
    train_mod.main()
    assert seen["lr_scene_scaled"] is expected


def test_the_viewer_flag_without_viser_stops_before_loading_anything(monkeypatch):
    """Missing the extra must cost a second, not a scene load and then a crash."""
    import sys

    import metal_gauss.train as train_mod

    monkeypatch.setitem(sys.modules, "viser", None)
    monkeypatch.setattr(train_mod, "train", lambda args: pytest.fail("train() ran"))
    monkeypatch.setattr(sys, "argv",
                        ["metal-gauss-train", "--blender", "unused", "--viewer"])
    with pytest.raises(SystemExit, match=r"metal-gauss\[viewer\]"):
        train_mod.main()


def test_run_report_records_preview_and_paused_time():
    import argparse

    from metal_gauss.train import _run_report

    out = _run_report(argparse.Namespace(steps=10, budget=100), [], 1.0, 100,
                      preview_s=0.25, paused_s=3.0)
    assert out["metrics"]["preview_s"] == 0.25
    assert out["metrics"]["paused_s"] == 3.0


def _repo(path, *, package_at):
    """A real git repo at `path` with a one-file package at `package_at`."""
    import subprocess

    pkg = path / package_at
    pkg.mkdir(parents=True)
    (pkg / "train.py").write_text("# stand-in for metal_gauss/train.py\n")
    (path / ".gitignore").write_text(".venv\n")
    for cmd in (("init", "-q"), ("add", "."),
                ("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")):
        subprocess.run(("git",) + cmd, cwd=path, check=True, capture_output=True)
    return pkg / "train.py"


def test_a_repository_that_merely_encloses_the_package_is_not_its_build(tmp_path):
    """pip install into a .venv inside someone's project: git answers for THAT repo.

    It walks up past the gitignored .venv and reports the user's own commit and
    dirty state as the build that produced the result -- worse than recording
    nothing, because it looks right.
    """
    from metal_gauss.train import _git_checkout_root

    source = _repo(tmp_path / "someones-project",
                   package_at=".venv/lib/site-packages/metal_gauss")
    assert _git_checkout_root(source) is None


def test_the_checkout_that_holds_the_package_is_its_build(tmp_path):
    from metal_gauss.train import _git_checkout_root

    root = tmp_path / "metal-gauss"
    source = _repo(root, package_at="metal_gauss")
    assert _git_checkout_root(source) == root.resolve()


def test_a_run_from_this_checkout_still_records_its_commit():
    """The normal case must keep working: this test suite runs from a checkout."""
    import argparse

    from metal_gauss.train import _run_report

    env = _run_report(argparse.Namespace(steps=10, budget=100), [], 1.0, 100)["env"]
    assert env["git"] and len(env["git"]) >= 7
    assert isinstance(env["dirty"], bool)


@mps
def test_the_live_preview_renders_exactly_what_training_renders():
    """Same activations, same slice, same filter, same SH degree, same pixels."""
    from metal_gauss.dataset import View
    from metal_gauss.render_path import intrinsics, look_at, world_to_camera
    from metal_gauss.train import render_view, splat_batch
    from metal_gauss.viewer import render_view as preview_render

    g = torch.Generator().manual_seed(5)
    n, active = 4000, 3000
    means = torch.randn(n, 3, generator=g) * 0.4 + torch.tensor([0.0, 0.0, 3.0])
    p = {k: t.to("mps").requires_grad_(True) for k, t in {
        "means": means,
        "log_scales": torch.randn(n, 3, generator=g) * 0.3 - 3.5,
        "quats": torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=1),
        "logit_opac": torch.randn(n, generator=g),
        "sh_dc": torch.randn(n, 1, 3, generator=g) * 0.5,
        "sh_rest": torch.randn(n, 15, 3, generator=g) * 0.1,
    }.items()}
    filter_3d = (torch.rand(n, generator=g) * 0.01).to("mps")
    eye = torch.tensor([0.3, -0.2, 0.0])
    vm = world_to_camera(look_at(eye, torch.tensor([0.0, 0.0, 3.0])), eye)
    W, H = 128, 96
    v = View("synthetic", torch.zeros(H, W, 3, dtype=torch.uint8), intrinsics(W, H, 50.0), vm)

    trained, _, _ = render_view(p, v, active, 1, (1.0, 1.0, 1.0), antialias=True,
                                filter_3d=filter_3d)
    with torch.no_grad():
        previewed = preview_render(splat_batch(p, active, 1, True, filter_3d),
                                   vm, v.K, W, H, (1.0, 1.0, 1.0), far=100.0)
    assert torch.equal(trained.detach().clamp(0.0, 1.0), previewed)


def test_run_report_records_the_version_of_the_code_that_ran():
    """A pip install has no .git, so the version is the only build identity.

    This suite runs from a checkout, so that is pyproject's version, whatever
    a stale editable install says.
    """
    import argparse
    from pathlib import Path

    tomllib = pytest.importorskip("tomllib")       # Python 3.11+

    from metal_gauss.train import _run_report

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    want = tomllib.loads(pyproject.read_text())["project"]["version"]
    out = _run_report(argparse.Namespace(steps=10, budget=100), [], 1.0, 100)
    assert out["env"]["version"] == want


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="sysctl names are macOS's")
def test_run_report_names_the_chip():
    """`machine: arm64` is every Apple Silicon Mac. Benchmark rows come from this
    report, and without the chip a September row and a December row could not
    say whether a speedup was the code or the hardware (#67)."""
    import argparse

    from metal_gauss.train import _run_report

    env = _run_report(argparse.Namespace(steps=10, budget=100), [], 1.0, 100)["env"]
    assert env["chip"] and env["chip"].startswith("Apple"), env
    assert env["memory_gb"] > 0 and env["model"]


# --------------------------------------------------------------------------
# Learning rates as options. spirula-studio's are 2-4x higher on scales,
# opacity and colour, with a decaying scales rate and a late drop; these
# options let that be measured. Their defaults must be today's trainer.
# --------------------------------------------------------------------------

def _lr_params(n=12):
    return {"means": torch.randn(n, 3), "log_scales": torch.randn(n, 3),
            "quats": torch.randn(n, 4), "logit_opac": torch.randn(n),
            "sh_dc": torch.randn(n, 1, 3), "sh_rest": torch.randn(n, 15, 3)}


def test_default_learning_rates():
    """Opacity 5e-2 and SH DC 5e-3 (from 1e-2 and 2.5e-3): +1.43 / +4.51 / +2.90
    dB at 500 / 1000 / 2000 steps on all 8 validation scenes, every scene up,
    and no regression to 15000 (bench/results/shortbudget/LOG.md)."""
    from metal_gauss.train import make_optimizer
    opt = make_optimizer(_lr_params(), 3e-4)
    lrs = {g["name"]: g["lr"] for g in opt.param_groups}
    assert lrs == pytest.approx({"means": 3e-4, "scales": 5e-3, "quats": 1e-3,
                                 "opac": 5e-2, "sh_dc": 5e-3, "sh_rest": 2.5e-4})


def test_the_trainer_cli_defaults_to_the_same_rates(monkeypatch):
    import sys

    import metal_gauss.train as train_mod

    seen = {}
    monkeypatch.setattr(train_mod, "train", lambda args: seen.update(vars(args)))
    monkeypatch.setattr(sys, "argv", ["metal-gauss-train", "--blender", "unused"])
    train_mod.main()
    assert (seen["lr_opac"], seen["lr_sh_dc"], seen["lr_scales"], seen["lr_quats"]) == \
        pytest.approx((5e-2, 5e-3, 5e-3, 1e-3))


def test_learning_rates_can_be_set_per_group():
    from metal_gauss.train import make_optimizer
    opt = make_optimizer(_lr_params(), 3e-4, lr_opac=2.5e-2, lr_scales=2e-2,
                         lr_quats=1.5e-3, lr_sh_dc=5e-3)
    lrs = {g["name"]: g["lr"] for g in opt.param_groups}
    assert lrs == pytest.approx({"means": 3e-4, "scales": 2e-2, "quats": 1.5e-3,
                                 "opac": 2.5e-2, "sh_dc": 5e-3, "sh_rest": 2.5e-4})


def test_scales_lr_decays_exponentially_to_its_end_value():
    from metal_gauss.train import lr_multipliers
    kw = dict(lr_scales=2e-2, lr_scales_end=5e-3, late_lr_scale=1.0, late_lr_start=0.85)
    assert lr_multipliers(0, 1000, **kw)["scales"] == pytest.approx(2e-2)
    assert lr_multipliers(500, 1000, **kw)["scales"] == pytest.approx(1e-2, abs=1e-9)
    assert lr_multipliers(1000, 1000, **kw)["scales"] == pytest.approx(5e-3)


def test_late_lr_drop_applies_after_its_start():
    from metal_gauss.train import lr_multipliers
    kw = dict(lr_scales=5e-3, lr_scales_end=None, late_lr_scale=0.1, late_lr_start=0.85)
    assert lr_multipliers(850, 1000, **kw)["late"] == 1.0
    assert lr_multipliers(851, 1000, **kw)["late"] == pytest.approx(0.1)


def test_defaults_make_every_multiplier_one():
    from metal_gauss.train import lr_multipliers
    for step in (0, 1, 500, 999, 1000):
        m = lr_multipliers(step, 1000, lr_scales=5e-3, lr_scales_end=None,
                           late_lr_scale=1.0, late_lr_start=0.85)
        assert m == {"scales": 5e-3, "late": 1.0}


# --------------------------------------------------------------------------
# Position steps scaled to each splat's size: a splat's position step in
# proportion to its own size relative to the median, clamped to [0.1, 10].
# --------------------------------------------------------------------------

def _moves(sizes, active=None):
    from metal_gauss.train import size_scaled_step
    n = len(sizes)
    old = torch.zeros(n, 3)
    new = torch.ones(n, 3)                         # Adam moved every row by 1
    log_scales = torch.log(torch.tensor(sizes, dtype=torch.float32))[:, None].repeat(1, 3)
    out = size_scaled_step(old, new, log_scales, n if active is None else active)
    return (out - old)[:, 0]


def test_a_splat_twice_the_median_size_moves_twice_as_far():
    d = _moves([1.0, 2.0, 4.0])
    assert d[2] / d[1] == pytest.approx(2.0)
    assert d[1] == pytest.approx(1.0)


def test_the_size_scaling_is_clamped_to_ten():
    d = _moves([1.0, 1.0, 100.0])
    assert d[2] == pytest.approx(10.0)


def test_inactive_rows_keep_what_the_optimizer_wrote():
    d = _moves([1.0, 2.0, 50.0], active=2)
    assert d[2] == pytest.approx(1.0)


def test_scene_mode_leaves_the_optimizer_step_alone():
    from metal_gauss.train import means_after_step
    old, new = torch.zeros(4, 3), torch.randn(4, 3)
    out = means_after_step("scene", old, new, torch.randn(4, 3), 4)
    assert out is new


# --------------------------------------------------------------------------
# How the random seed cloud starts: initial opacity and a size multiplier.
# --------------------------------------------------------------------------

def _tiny_scene(n=200):
    from types import SimpleNamespace
    rng = np.random.default_rng(1)
    return SimpleNamespace(points=rng.random((n, 3), dtype=np.float32),
                           colors=rng.random((n, 3), dtype=np.float32))


def test_default_init_is_unchanged():
    from metal_gauss.train import init_params
    torch.manual_seed(0)
    a = init_params(_tiny_scene(), 300, "cpu")
    assert torch.equal(a["logit_opac"], torch.full((300,), -2.0))
    torch.manual_seed(0)
    b = init_params(_tiny_scene(), 300, "cpu", init_opacity=None, init_scale_mult=1.0)
    assert torch.equal(a["log_scales"], b["log_scales"])


def test_init_opacity_sets_every_splat():
    from metal_gauss.train import init_params
    p = init_params(_tiny_scene(), 300, "cpu", init_opacity=0.3)
    assert torch.allclose(torch.sigmoid(p["logit_opac"]), torch.tensor(0.3), atol=1e-6)


def test_init_scale_mult_scales_every_splat():
    from metal_gauss.train import init_params
    torch.manual_seed(0)
    a = init_params(_tiny_scene(), 300, "cpu")
    torch.manual_seed(0)
    b = init_params(_tiny_scene(), 300, "cpu", init_scale_mult=2.0)
    assert torch.allclose(b["log_scales"] - a["log_scales"],
                          torch.tensor(np.log(2.0), dtype=torch.float32), atol=1e-6)
