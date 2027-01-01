"""bench/step_profile.py reports what relocation costs, from real firings.

Relocation fires once per --relocate-every steps. A median over steps drops it,
and the default 30-step window after 40 warmup steps never contained one. These
tests run the real profiling loop on a fake GPU queue: work only reaches the
clock at a sync, so a missing sync moves cost into the wrong phase.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.overrides import TorchFunctionMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench import readme_tables, step_profile  # noqa: E402

PHASES = {"render_fwd": 10, "loss_fwd": 2, "backward": 20, "adam": 5,
          "grad_accum": 4, "mcmc": 3}
RELOCATE_MS = [100, 100, 200, 500, 600]      # mean 300, median 200


class FakeGpu:
    def __init__(self):
        self.now_ms = self.queued_ms = self.step = 0
        self.relocated_at = []
        self.weights = []
        # What a step leaves behind: uv.grad (None: no gradient) and who was seen.
        self.uv_grad = lambda step: torch.ones(4, 2)
        self.visible = lambda step: torch.ones(4, dtype=torch.bool)
        # Cost of torch calls the loop makes itself, by name.
        self.op_ms = {"norm": PHASES["grad_accum"]}

    def work(self, ms):
        self.queued_ms += ms

    def sync(self):
        self.now_ms += self.queued_ms
        self.queued_ms = 0

    def render_view(self, p, v, active):
        self.step += 1
        self.work(PHASES["render_fwd"])
        rgb = torch.full((4, 6, 3), 0.5, requires_grad=True)
        uv = SimpleNamespace(grad=None)      # filled by the backward, as in training

        def backward(grad):
            self.work(PHASES["backward"])
            uv.grad = self.uv_grad(self.step)

        rgb.register_hook(backward)
        return rgb, None, {"uv": uv, "valid_mask": self.visible(self.step)}

    def ssim(self, rgb, gt, kernel):
        self.work(PHASES["loss_fwd"])
        return rgb.mean()

    def relocate(self, p, **kw):
        self.work(RELOCATE_MS[len(self.relocated_at) % len(RELOCATE_MS)])
        self.relocated_at.append(self.step)
        w = kw.get("weights")
        self.weights.append(None if w is None else w.tolist())
        return 7


class OpClock(TorchFunctionMode):
    """Queues work for torch calls by name, so real tensor code costs fake time."""

    def __init__(self, gpu):
        super().__init__()
        self.gpu = gpu

    def __torch_function__(self, func, types, args=(), kwargs=None):
        self.gpu.work(self.gpu.op_ms.get(getattr(func, "__name__", ""), 0))
        return func(*args, **(kwargs or {}))


@pytest.fixture
def profile(monkeypatch, tmp_path):
    gpu = FakeGpu()
    image = SimpleNamespace(shape=(4, 6, 3),
                            to=lambda dev: torch.zeros(4, 6, 3, dtype=torch.uint8))
    params = {"logit_opac": torch.zeros(4, requires_grad=True),
              "log_scales": torch.zeros(4, 3, requires_grad=True)}
    opt = SimpleNamespace(zero_grad=lambda set_to_none: None,
                          step=lambda mask=None: gpu.work(PHASES["adam"]))
    fakes = {
        "load_scene": lambda *a: SimpleNamespace(train=[SimpleNamespace(image=image)]),
        "init_params": lambda *a: params,
        "split_sh": lambda p: p,
        "_gaussian_kernel": lambda device: None,
        "scene_extent": lambda scene: 1.0,
        "make_optimizer": lambda *a, **kw: opt,
        "render_view": gpu.render_view,
        "ssim": gpu.ssim,
        "add_noise": lambda *a, **kw: gpu.work(PHASES["mcmc"]),
        "relocate": gpu.relocate,
        "sync": gpu.sync,
        "time": SimpleNamespace(perf_counter=lambda: gpu.now_ms / 1e3),
    }
    for name, fake in fakes.items():
        monkeypatch.setattr(step_profile, name, fake)

    def run(*argv):
        out = tmp_path / "profile.json"
        monkeypatch.setattr(sys, "argv", ["step_profile.py", "--out", str(out), *argv])
        with OpClock(gpu):
            step_profile.main()
        return json.loads(out.read_text())

    return SimpleNamespace(gpu=gpu, params=params, run=run)


def test_the_defaults_time_several_scheduled_relocations(profile):
    d = profile.run()
    assert profile.gpu.relocated_at == [100, 200, 300, 400, 500]
    assert d["median_ms"] == pytest.approx(PHASES)
    assert d["total_ms"] == pytest.approx(sum(PHASES.values()))
    r = d["relocation"]
    assert r["steps"] == [100, 200, 300, 400, 500]
    assert r["ms"] == pytest.approx(RELOCATE_MS)
    assert r["moved"] == [7] * 5
    assert (r["period"], r["firings"]) == (100, 5)
    assert r["mean_ms"] == pytest.approx(300)
    assert r["amortized_ms"] == pytest.approx(3)
    assert (r["densify_weight"], r["sample_position"]) == ("opacity_grad", True)


def test_a_relocation_during_warmup_is_not_timed(profile):
    d = profile.run("--warmup", "100")
    assert profile.gpu.relocated_at == [100, 200, 300, 400, 500, 600]
    assert d["relocation"]["steps"] == [200, 300, 400, 500, 600]


def test_relocation_inside_the_phase_window_stays_out_of_mcmc(profile):
    d = profile.run("--warmup", "2", "--iters", "5", "--relocate-every", "1")
    assert d["median_ms"]["mcmc"] == pytest.approx(PHASES["mcmc"])
    assert d["relocation"]["amortized_ms"] == pytest.approx(300)


def test_weight_and_reset_work_is_timed_as_relocation(profile):
    profile.gpu.op_ms.update(max=30, zero_=10)      # once and twice per firing
    d = profile.run("--warmup", "2", "--iters", "5", "--relocate-every", "1")
    assert d["median_ms"] == pytest.approx(PHASES)
    assert d["relocation"]["ms"] == pytest.approx([250, 550, 650, 150, 150])


def test_weights_are_opacity_times_the_mean_gradient_of_the_views_that_saw_it(profile):
    """Window 1 is three warmup steps and the phase step, window 2 all extension."""
    with torch.no_grad():
        profile.params["logit_opac"].copy_(torch.logit(torch.tensor([0.5, 0.8, 0.2, 0.9])))
    # Mean norms 5 (seen 4 times), 5 (once), 10 (twice) and 0 (never).
    seen = torch.tensor([[1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 0], [1, 0, 1, 0]]).bool()
    grad = torch.tensor([[3.0, 4.0], [4.0, -3.0], [0.0, 10.0], [0.0, 0.0]])
    profile.gpu.visible = lambda step: seen[(step - 1) % 4]
    profile.gpu.uv_grad = lambda step: grad * seen[(step - 1) % 4][:, None]
    profile.run("--warmup", "3", "--iters", "1", "--relocate-every", "4", "--relocations", "2")
    assert profile.gpu.relocated_at == [4, 8]
    assert profile.gpu.weights == [pytest.approx([0.25, 0.4, 0.2, 0.0], rel=1e-5)] * 2


def test_each_firing_clears_both_accumulators_warmup_included(profile):
    # Until the warmup firing at step 2 only row 0 is seen, at norm 10. After it rows
    # 0 and 1 are alike, so anything left over in either accumulator sets them apart.
    profile.gpu.visible = lambda step: torch.tensor([True, step > 2, False, False])
    profile.gpu.uv_grad = lambda step: torch.tensor(
        [[0.0, 10.0 if step <= 2 else 5.0], [0.0, 0.0 if step <= 2 else 5.0],
         [0.0, 0.0], [0.0, 0.0]])
    d = profile.run("--warmup", "2", "--iters", "1", "--relocate-every", "2",
                    "--relocations", "2")
    assert d["relocation"]["steps"] == [4, 6]
    assert profile.gpu.weights == [pytest.approx(w) for w in (
        [0.5, 0, 0, 0], [0.5, 0.5, 0, 0], [0.5, 0.5, 0, 0])]


def test_a_step_without_a_gradient_counts_no_views(profile):
    profile.gpu.visible = lambda step: torch.tensor([True, step == 2, False, False])
    profile.gpu.uv_grad = lambda step: None if step == 1 else torch.tensor(
        [[3.0, 4.0], [3.0, 4.0], [0.0, 0.0], [0.0, 0.0]])
    profile.run("--warmup", "0", "--iters", "1", "--relocate-every", "2", "--relocations", "1")
    assert profile.gpu.weights == [pytest.approx([0.5, 0.5, 0, 0])]


@pytest.mark.parametrize("grad", [None, torch.zeros(4, 2)], ids=["none", "zero"])
def test_a_window_without_signal_gives_zero_weights_not_nan(profile, grad):
    profile.gpu.uv_grad = lambda step: grad
    profile.run("--warmup", "0", "--iters", "1", "--relocate-every", "2", "--relocations", "1")
    assert profile.gpu.weights == [[0.0] * 4]


@pytest.mark.parametrize("asked", [0, 1])
def test_too_few_firings_are_reported_as_not_measured(profile, capsys, asked):
    r = profile.run("--relocations", str(asked))["relocation"]
    assert r["firings"] == asked
    assert r["amortized_ms"] is None
    assert "relocation NOT MEASURED" in capsys.readouterr().out


@pytest.mark.parametrize("flag, value", [
    ("--budget", "0"), ("--res", "0"), ("--iters", "0"),
    ("--warmup", "-1"), ("--relocate-every", "0"), ("--relocations", "-1")])
def test_out_of_range_arguments_are_refused(profile, capsys, flag, value):
    with pytest.raises(SystemExit) as e:
        profile.run(flag, value)
    assert e.value.code == 2
    assert f"argument {flag}" in capsys.readouterr().err


def _table(monkeypatch, **extra):
    d = {"budget": 600_000, "W": 6, "H": 4, "total_ms": 8.0,
         "median_ms": {"backward": 6.0, "mcmc": 2.0}, **extra}
    monkeypatch.setattr(readme_tables, "load", lambda fn: d)
    return readme_tables.table_step_profile()


def test_the_table_adds_amortised_relocation_to_the_total(monkeypatch):
    t = _table(monkeypatch, relocation={"period": 100, "firings": 5, "amortized_ms": 2.0})
    assert "| relocation | 2.0 | 20 % |" in t
    assert "| backward | 6.0 | 60 % |" in t
    assert "| **total** | **10.0** |" in t


def test_the_table_only_mentions_relocation_when_the_profile_does(monkeypatch):
    assert "elocation" not in _table(monkeypatch)
    t = _table(monkeypatch, relocation={"period": 100, "firings": 0, "amortized_ms": None})
    assert "Relocation was not measured" in t
    assert "| **total** | **8.0** |" in t
