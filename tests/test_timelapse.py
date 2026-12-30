"""The convergence timelapse: every lane runs the trainer as its benchmark row does.

The timelapse is the README's first picture, so a lane configured differently
from the benchmark (spirula on black, say) shows a result no table contains.
"""
from __future__ import annotations

import json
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


def test_every_default_lane_is_a_ladder_of_finished_runs():
    """A frame is what you have if you stop training then. Mid-run checkpoints
    of one long run showed metal-gauss at 21-27 dB for its first 100 s (its
    coarse-to-fine schedule), while its finished 4000-step run has 32.6 at 46 s."""
    assert all(i.endswith("-ladder") for i in ct.DEFAULT_IMPLS)
    for impl in ct.DEFAULT_IMPLS:
        rungs = ct.ladder_rungs(impl, ct.STEPS[impl])
        assert rungs == sorted(set(rungs)) and rungs[-1] == ct.STEPS[impl]
        assert len(rungs) >= 9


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
    assert ct.STEPS["metal-gauss-ladder"] in {r["iters"] for r in rows}


# --------------------------------------------------------------------------
# The orbit. The GIF's panels follow one camera around the scene instead of
# holding the held-out view still; the numbers under them stay the 20-view
# held-out averages, so only the picture moves.
# --------------------------------------------------------------------------

def _look_at_origin(p):
    """World-to-camera (OpenCV: x right, y down, z forward) for a camera at p."""
    import numpy as np
    p = np.asarray(p, float)
    z = -p / np.linalg.norm(p)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c2w = np.eye(4); c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, z, p
    return np.linalg.inv(c2w)


def _centre(vm):
    import numpy as np
    return -vm[:3, :3].T @ vm[:3, 3]


def test_orbit_starts_at_the_held_out_camera_and_returns_to_it():
    import numpy as np
    from bench.compare import render_timelapse_orbit as orb
    v0 = _look_at_origin([0.0, 2.74, 2.96])
    np.testing.assert_allclose(orb.orbit_viewmat(v0, 0.0), v0, atol=1e-12)
    np.testing.assert_allclose(orb.orbit_viewmat(v0, 1.0), v0, atol=1e-9)


def test_orbit_keeps_its_distance_and_the_scene_centred():
    import numpy as np
    from bench.compare import render_timelapse_orbit as orb
    v0 = _look_at_origin([0.0, 2.74, 2.96])
    r0 = np.linalg.norm(_centre(v0))
    for u in np.linspace(0, 1, 37):
        vm = orb.orbit_viewmat(v0, u)
        assert abs(np.linalg.norm(_centre(vm)) - r0) < 1e-9
        o = vm @ np.array([0, 0, 0, 1.0])      # the origin, in camera coordinates
        assert abs(o[0]) < 1e-9 and abs(o[1]) < 1e-9 and o[2] > 0
        np.testing.assert_allclose(vm[:3, :3] @ vm[:3, :3].T, np.eye(3), atol=1e-9)


def test_orbit_turns_once_about_up_and_tilts_gently():
    import numpy as np
    from bench.compare import render_timelapse_orbit as orb
    v0 = _look_at_origin([0.0, 2.74, 2.96])
    def az_el(vm):
        c = _centre(vm)
        return (np.degrees(np.arctan2(c[1], c[0])),
                np.degrees(np.arcsin(c[2] / np.linalg.norm(c))))
    az0, el0 = az_el(v0)
    az, el = az_el(orb.orbit_viewmat(v0, 0.25))
    assert abs(((az - az0) % 360) - 90) < 1e-6
    els = [az_el(orb.orbit_viewmat(v0, u))[1] for u in np.linspace(0, 1, 101)]
    assert max(abs(e - el0) for e in els) <= orb.TILT_DEG + 1e-9
    assert max(abs(e - el0) for e in els) > orb.TILT_DEG / 2     # it does move


def test_gif_timeline_holds_the_end_while_the_camera_keeps_moving():
    from bench.compare import render_timelapse_gif as gif
    ts, us = zip(*gif.timeline(frames=5, hold=3, t_end=10.0))
    assert list(ts) == [0.0, 2.5, 5.0, 7.5, 10.0, 10.0, 10.0, 10.0]
    assert list(us) == sorted(set(us)) and us[0] == 0.0 and us[-1] < 1.0


def test_a_panel_shows_the_latest_checkpoint_at_its_time():
    from bench.compare import render_timelapse_gif as gif
    fr = [{"t": 1.0}, {"t": 3.0}, {"t": 7.0}]
    assert gif.current(fr, 0.5) is None
    assert gif.current(fr, 3.0) == {"t": 3.0}
    assert gif.current(fr, 6.9) == {"t": 3.0}
    assert gif.current(fr, 99) == {"t": 7.0}


def test_the_page_footnote_states_no_result_it_did_not_compute():
    """It said msplat 'finishes first and finishes worst' and placed a step in our
    curve 'near 147 s': true of one recording, hard-coded, wrong after the next."""
    from bench.compare import build_timelapse_page as page
    assert "finishes worst" not in page.TEMPLATE
    assert "147" not in page.TEMPLATE


def test_gif_palette_swatch_holds_every_colour_the_ui_draws():
    """The GIF has one shared palette. Built from moving panels alone, it gave
    LichtFeld's teal bar to grey and Brush's magenta to red."""
    from bench.compare import render_timelapse_gif as gif
    im = gif.palette_swatch(972, 338)
    have = {c for _, c in im.getcolors(maxcolors=1 << 16)}
    for c in list(gif.COL.values()) + [gif.BG, gif.PANEL, gif.INK, gif.DIM]:
        assert c in have


def test_gif_lane_colour_check_catches_a_drifted_bar():
    from PIL import Image
    from bench.compare import render_timelapse_gif as gif
    P, pad = 180, 12
    W = pad + (P + pad) * len(gif.LANES)
    im = Image.new("RGB", (W, 338), gif.BG)
    for j, (key, _) in enumerate(gif.LANES):
        x = pad + j * (P + pad)
        im.paste(gif.COL[key], (x, 62, x + P, 66))
    assert gif.lane_colour_errors(im, P, pad) == []
    im.paste((128, 128, 128), (pad + 2 * (P + pad), 62, pad + 2 * (P + pad) + P, 66))
    assert [k for k, _ in gif.lane_colour_errors(im, P, pad)] == ["lichtfeld"]


def test_recorded_builds_name_home_as_a_tilde(monkeypatch, tmp_path):
    """Committed results say ~/third_party/..., never the recording machine's home."""
    monkeypatch.setattr(ct.Path, "home", lambda: tmp_path)
    got = ct.portable({"brush": {"bin": f"{tmp_path}/third_party/brush/brush_app",
                                 "tag": "v0.3.0"}, "n": 3})
    assert got == {"brush": {"bin": "~/third_party/brush/brush_app", "tag": "v0.3.0"}, "n": 3}


def test_the_frames_renderer_reads_only_the_one_recording():
    """timelapse_msplat.json was a separate msplat recording; msplat is now a lane
    of timelapse.json, and reading both would show two msplat runs as one lane."""
    import inspect
    from bench.compare import render_timelapse
    assert "timelapse_msplat" not in inspect.getsource(render_timelapse)



# --------------------------------------------------------------------------
# Every rung is the benchmark's own run at that step count, timed from launch.
# --------------------------------------------------------------------------

def test_metal_gauss_rung_is_the_benchmark_run(tmp_path, monkeypatch):
    from bench.compare import pareto
    specs = []
    def fake_run(spec):
        specs.append(spec)
        Path(spec["export"]).write_bytes(b"ply")
        return {"resolved": {"steps": spec["steps"]}}
    monkeypatch.setattr(ct, "run_trainer", fake_run)
    rows = ct.collect("metal-gauss-ladder", Path("data/lego"), "/tmp/ns", 1000, 0,
                      tmp_path / "mg", 800)
    frames = [r for r in rows if "ply" in r]
    assert [r["iters"] for r in frames] == ct.ladder_rungs("metal-gauss-ladder", 1000)
    for r, spec in zip(frames, specs):
        assert r["impl"] == "metal-gauss" and r["t"] >= 0
        assert spec == pareto.metal_gauss_spec(Path("data/lego"), r["iters"], 800, r["ply"])
    assert rows[-1] == {"impl": "metal-gauss", "done_at": frames[-1]["t"]}


def test_brush_rung_is_the_benchmark_command(tmp_path, monkeypatch):
    from bench.compare import pareto
    calls = []
    def fake(cmd, **kw):
        cmd = [str(c) for c in cmd]
        calls.append((cmd, kw.get("cwd")))
        out = Path(cmd[cmd.index("--export-path") + 1])
        n = cmd[cmd.index("--total-steps") + 1]
        (out / cmd[cmd.index("--export-name") + 1].replace("{iter}", n)).write_bytes(b"ply")
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(ct.subprocess, "run", fake)
    rows = ct.collect("brush-ladder", Path("data/lego"), "/tmp/ns", 1000, 0,
                      tmp_path / "br", 800)
    frames = [r for r in rows if "ply" in r]
    assert [r["iters"] for r in frames] == ct.ladder_rungs("brush-ladder", 1000)
    for r, (cmd, cwd) in zip(frames, calls):
        want, want_cwd = pareto.brush_cmd(Path("data/lego"), r["iters"], 800, Path(r["ply"]))
        assert (cmd, cwd) == ([str(c) for c in want], want_cwd)
        assert Path(r["ply"]).exists()


def test_spirula_rung_is_the_benchmark_command_and_must_reach_its_steps(tmp_path, monkeypatch):
    calls = []
    def fake(cmd, **kw):
        cmd = [str(c) for c in cmd]
        calls.append(cmd)
        n = int(cmd[cmd.index("--num-iterations") + 1])
        run = Path(cmd[cmd.index("--output-dir-prefix") + 1]) / cmd[cmd.index("--output-dir-name") + 1]
        run.mkdir(parents=True, exist_ok=True)
        (run / f"{run.name}.ply").write_bytes(b"ply")
        # the 500-step rung claims to have stopped early
        (run / "run.json").write_text(json.dumps({"final_step": 499 if n == 500 else n}))
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(ct.subprocess, "run", fake)
    rows = ct.collect("spirula-ladder", Path("data/lego"), "/tmp/ns", 1000, 0,
                      tmp_path / "sp", 800)
    frames = [r for r in rows if "ply" in r]
    want = [n for n in ct.ladder_rungs("spirula-ladder", 1000) if n != 500]
    assert [r["iters"] for r in frames] == want
    for cmd in calls:
        n = int(cmd[cmd.index("--num-iterations") + 1])
        base = run_spirula.train_cmd("/tmp/ns", n, "synthetic", tmp_path / "sp", f"tl_{n:06d}")
        assert cmd == base


def test_gif_says_every_frame_is_a_finished_run():
    from bench.compare import render_timelapse_gif as gif
    assert "every frame is a finished run" in gif.SUBTITLE


def test_a_run_beaten_to_the_finish_by_a_longer_run_is_not_shown():
    """Brush's 8500-step run finished at 275 s, its 7000-step run at 285 s. Shown
    by finishing time, the panel would fall back to the shorter, worse run;
    what you have at 285 s is the 8500-step result."""
    from bench.compare.render_timelapse import undominated
    rows = [{"impl": "brush", "ply": "a", "t": 225.0, "iters": 6000},
            {"impl": "brush", "ply": "b", "t": 285.0, "iters": 7000},
            {"impl": "brush", "ply": "c", "t": 274.5, "iters": 8500},
            {"impl": "brush", "done_at": 321.2},
            {"impl": "msplat", "ply": "d", "t": 8.3, "iters": 1000},
            {"impl": "msplat", "ply": "e", "t": 6.6, "iters": 1500},
            # single-run checkpoints carry no step count and are kept as they are
            {"impl": "spirula", "ply": "f", "t": 9.0}, {"impl": "spirula", "ply": "g", "t": 4.0}]
    kept = undominated(rows)
    assert [r.get("ply") for r in kept] == ["a", "c", None, "e", "f", "g"]
