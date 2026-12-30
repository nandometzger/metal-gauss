"""The convergence timelapse: every lane runs the trainer as its benchmark row does.

The timelapse is the README's first picture, so a lane configured differently
from the benchmark (spirula on black, say) shows a result no table contains.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.compare import collect_timelapse as ct  # noqa: E402
from bench.compare import run_lichtfeld, run_spirula  # noqa: E402


def test_spirula_lane_is_the_benchmark_command_plus_its_checkpoints(tmp_path):
    cmd, _ = ct.lane_cmd("spirula", Path("data/lego"), "/tmp/ns", 7000, 117, tmp_path, 800)
    cmd = [str(c) for c in cmd]
    base = run_spirula.train_cmd("/tmp/ns", 7000, "synthetic", tmp_path, "tl")
    assert cmd[:len(base)] == base
    i = cmd.index("--background-color")
    assert cmd[i + 1:i + 4] == ["1", "1", "1"]
    assert cmd[cmd.index("--save-only-latest-checkpoint") + 1] == "0"
    assert cmd[cmd.index("--steps-per-save") + 1] == "117"


def test_every_default_lane_has_a_step_count():
    assert set(ct.DEFAULT_IMPLS) <= set(ct.STEPS)
    assert "lichtfeld-ladder" in ct.DEFAULT_IMPLS


def test_lichtfeld_ladder_rises_to_its_step_count():
    rungs = ct.ladder_rungs("lichtfeld-ladder", 2000)
    assert rungs == sorted(set(rungs))
    assert rungs[-1] == 2000 and rungs[0] >= 100 and len(rungs) >= 8


def _fake_lichtfeld(calls):
    """Stands in for the binary: writes the export its command names."""
    def run(cmd, **kw):
        cmd = [str(c) for c in cmd]
        n, out = int(cmd[cmd.index("--iter") + 1]), Path(cmd[cmd.index("-o") + 1])
        out.mkdir(parents=True, exist_ok=True)
        (out / f"splat_{n}.ply").write_bytes(b"raw")
        (out / "project.licht").write_bytes(b"project")
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, f"Saving final project at iteration {n}\n", "")
    return run


def test_lichtfeld_lane_is_a_ladder_of_its_benchmark_runs(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(ct.subprocess, "run", _fake_lichtfeld(calls))
    monkeypatch.setattr(run_lichtfeld, "to_dataset_frame",
                        lambda src, dst: Path(dst).write_bytes(b"turned " + Path(src).read_bytes()))
    rows = ct.collect("lichtfeld-ladder", Path("data/lego"), "/tmp/ns", 1000, 0,
                      tmp_path / "lf", 800)
    frames = [r for r in rows if "ply" in r]
    assert [r["iters"] for r in frames] == ct.ladder_rungs("lichtfeld-ladder", 1000)
    for r, cmd in zip(frames, calls):
        assert r["impl"] == "lichtfeld"
        rundir = Path(cmd[cmd.index("-o") + 1])
        assert cmd == run_lichtfeld.train_cmd("/tmp/ns", r["iters"], rundir)
        # scored in the dataset's frame; the multi-GB raw export and project are gone
        assert Path(r["ply"]).read_bytes() == b"turned raw"
        assert not (rundir / f"splat_{r['iters']}.ply").exists()
        assert not (rundir / "project.licht").exists()
    assert rows[-1] == {"impl": "lichtfeld", "done_at": frames[-1]["t"]}


def test_a_rung_that_logs_another_step_count_is_dropped(tmp_path, monkeypatch):
    def run(cmd, **kw):
        cmd = [str(c) for c in cmd]
        out = Path(cmd[cmd.index("-o") + 1]); out.mkdir(parents=True, exist_ok=True)
        n = int(cmd[cmd.index("--iter") + 1])
        (out / f"splat_{n}.ply").write_bytes(b"raw")
        return subprocess.CompletedProcess(cmd, 0, "Saving final project at iteration 1\n", "")
    monkeypatch.setattr(ct.subprocess, "run", run)
    monkeypatch.setattr(run_lichtfeld, "to_dataset_frame",
                        lambda src, dst: Path(dst).write_bytes(b"x"))
    rows = ct.collect("lichtfeld-ladder", Path("data/lego"), "/tmp/ns", 500, 0,
                      tmp_path / "lf", 800)
    assert [r for r in rows if "ply" in r] == []


def test_splat_counts_fit_a_panel_readout():
    from bench.compare import render_timelapse_gif as gif
    assert gif.fmt_splats(5_000_000) == "5.0M"
    assert gif.fmt_splats(312_345) == "312k"
    assert gif.fmt_splats(9_876) == "9,876"


def test_lichtfeld_is_labelled_a_dev_build_wherever_it_is_shown():
    from bench.compare import build_timelapse_page as page
    from bench.compare import render_timelapse_gif as gif
    assert dict(gif.LANES)["lichtfeld"] == "LichtFeld (dev)"
    lane = next(l for l in page.LANES if l[0] == "lichtfeld")
    assert "(dev)" in lane[1] and "dev branch" in lane[2]


def test_metal_gauss_lane_is_a_step_count_the_benchmark_measured():
    """28000 steps resolved to 500k splats and trained at quarter resolution to
    step 9333: a run no benchmark row describes. It took 947 s, not 390, and
    showed 26 dB at 390 s against its own 15000-step row's 34.9 at 198 s."""
    import json
    root = Path(__file__).resolve().parents[1]
    rows = json.loads((root / "bench/results/sweep8_sb/lego_metal-gauss.json")
                      .read_text())["rows"]
    assert ct.STEPS["metal-gauss"] in {r["iters"] for r in rows}
