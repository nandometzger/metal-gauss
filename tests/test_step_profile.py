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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench import readme_tables, step_profile  # noqa: E402

PHASES = {"render_fwd": 10, "loss_fwd": 2, "backward": 20, "adam": 5, "mcmc": 3}
RELOCATE_MS = [100, 100, 200, 500, 600]      # mean 300, median 200


class FakeGpu:
    def __init__(self):
        self.now_ms = self.queued_ms = self.step = 0
        self.relocated_at = []

    def work(self, ms):
        self.queued_ms += ms

    def sync(self):
        self.now_ms += self.queued_ms
        self.queued_ms = 0

    def render_view(self, p, v, active):
        self.step += 1
        self.work(PHASES["render_fwd"])
        rgb = torch.full((4, 6, 3), 0.5, requires_grad=True)
        rgb.register_hook(lambda grad: self.work(PHASES["backward"]))
        return rgb, None, {"valid_mask": None}

    def ssim(self, rgb, gt, kernel):
        self.work(PHASES["loss_fwd"])
        return rgb.mean()

    def relocate(self, p, **kw):
        self.work(RELOCATE_MS[len(self.relocated_at) % len(RELOCATE_MS)])
        self.relocated_at.append(self.step)
        return 7


@pytest.fixture
def profile(monkeypatch, tmp_path):
    gpu = FakeGpu()
    image = SimpleNamespace(shape=(4, 6, 3),
                            to=lambda dev: torch.zeros(4, 6, 3, dtype=torch.uint8))
    params = {"logit_opac": torch.zeros(8, requires_grad=True),
              "log_scales": torch.zeros(8, 3, requires_grad=True)}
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
        step_profile.main()
        return json.loads(out.read_text())

    return SimpleNamespace(gpu=gpu, run=run)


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


def test_a_relocation_during_warmup_is_not_timed(profile):
    d = profile.run("--warmup", "100")
    assert profile.gpu.relocated_at == [100, 200, 300, 400, 500, 600]
    assert d["relocation"]["steps"] == [200, 300, 400, 500, 600]


def test_relocation_inside_the_phase_window_stays_out_of_mcmc(profile):
    d = profile.run("--warmup", "2", "--iters", "5", "--relocate-every", "1")
    assert d["median_ms"]["mcmc"] == pytest.approx(PHASES["mcmc"])
    assert d["relocation"]["amortized_ms"] == pytest.approx(300)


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
