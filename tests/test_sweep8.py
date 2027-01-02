"""CPU-only checks that sweep8.py and pareto.py avoid checkout absolute paths."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.compare import pareto, sweep8  # noqa: E402

ALL_IMPLS = [
    "metal-gauss",
    "msplat-stock",
    "msplat-scaled",
    "brush",
    "spirula",
    "lichtfeld",
]


@pytest.mark.parametrize("impl", ALL_IMPLS)
def test_sweep8_build_cmd_uses_repo_relative_paths(impl):
    cmd = sweep8.build_cmd("lego", impl, 800)
    assert cmd is not None
    assert cmd[0] == sys.executable

    script = cmd[1]
    scene = cmd[cmd.index("--scene") + 1]
    out = cmd[cmd.index("--out") + 1]

    assert not Path(script).is_absolute(), script
    assert scene == "data/nerf_synthetic/lego"
    assert not Path(scene).is_absolute(), scene
    assert out == f"bench/results/sweep8/lego_{impl}.json"
    assert not Path(out).is_absolute(), out

    root = str(sweep8.ROOT)
    for arg in cmd[1:]:
        assert root not in arg, f"checkout root leaked into {arg}"
        assert "/Users/" not in arg and "/home/" not in arg and "-Users-" not in arg


def test_sweep8_build_cmd_unknown_impl_returns_none():
    assert sweep8.build_cmd("lego", "nonexistent", 800) is None


def test_sweep8_runs_subprocess_from_root(tmp_path, monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        seen["cwd"] = kw.get("cwd")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(sweep8.subprocess, "run", fake_run)
    ok, _ = sweep8.run(sweep8.build_cmd("lego", "metal-gauss", 800), tmp_path / "run.log")
    assert ok is True
    assert seen["cwd"] == str(sweep8.ROOT)


def test_pareto_default_scene_is_relative(tmp_path, monkeypatch):
    captured = {}

    def fake_run_trainer(spec):
        captured["blender"] = spec["blender"]
        return {"resolved": {"budget": 100_000, "blender": spec["blender"]}, "env": {}}

    monkeypatch.setattr(pareto, "run_trainer", fake_run_trainer)
    monkeypatch.setattr(pareto, "score", lambda ply, scene, res: {"psnr": 25.0, "ssim": 0.9, "n_splats": 100})
    monkeypatch.setattr(pareto, "OUT_PLY", tmp_path / "plys")
    out = tmp_path / "out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["pareto.py", "--impls", "metal-gauss", "--iters", "500", "--out", str(out)],
    )
    pareto.main()
    assert captured["blender"] == "data/nerf_synthetic/lego"
    data = json.loads(out.read_text())
    assert data["scene"] == "data/nerf_synthetic/lego"
    assert data["rows"][0]["resolved"]["blender"] == "data/nerf_synthetic/lego"


def test_pareto_brush_resolves_relative_scene_without_leaking_to_json(tmp_path, monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        seen["cwd"] = kw.get("cwd")
        ply = Path(cmd[cmd.index("--export-path") + 1]) / cmd[cmd.index("--export-name") + 1].replace("{iter}", "500")
        ply.write_bytes(b"ply")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(pareto, "OUT_PLY", tmp_path / "plys")
    monkeypatch.setattr(pareto.subprocess, "run", fake_run)
    monkeypatch.setattr(pareto, "score", lambda ply, scene, res: seen.setdefault("score_scene", str(scene)) and {"psnr": 20.0, "ssim": 0.8, "n_splats": 50})
    monkeypatch.setattr(pareto, "competitor_versions", lambda: {})
    out = tmp_path / "brush.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["pareto.py", "--impls", "brush", "--iters", "500", "--out", str(out)],
    )
    pareto.main()

    assert seen["cwd"] == str(tmp_path / "plys")
    assert Path(seen["cmd"][1]) == pareto.ROOT / "data/nerf_synthetic/lego"
    assert seen["score_scene"] == "data/nerf_synthetic/lego"
    assert json.loads(out.read_text())["scene"] == "data/nerf_synthetic/lego"
