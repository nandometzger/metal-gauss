"""The two harness bugs that produced wrong published numbers, as tests.

Neither bug was in a kernel. Both were a harness telling the trainer one thing,
the trainer doing another, and the JSON recording the harness's intent. These
tests run without a GPU: they exercise argv construction and the requested-vs-
resolved check directly, which is exactly where both bugs lived.

**Nothing here may import `metal_gauss.train`.** CI installs pytest and nothing
else -- no numpy, no torch -- because a CI job that needs a GPU cannot pass and
is worse than no job at all. The auto_budget tests below once imported the
schedule through `train`, which pulls numpy at module load, so they failed on
every push for days while the other 18 passed. The schedule now lives in
`metal_gauss.schedule`, which has no third-party imports.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.runner import (RunDiverged, RunFailed, build_cmd,  # noqa: E402
                          check, gpu_competitors, require_gpu_exclusive, run)


def _report(**resolved):
    base = {"steps": 7000, "budget": 100_000, "num_downscales": 2,
            "start_active": 50_000, "seed": 0, "steps_scaler": 1.0}
    base.update(resolved)
    return {"schema": 1, "resolved": base, "env": {}, "metrics": {"psnr": 30.0}}


# --------------------------------------------------------------------------
# The regression: nerf_synthetic_sweep.py declared --budget default=300_000 and
# forwarded it to every child, so auto_budget() never ran and an 8-scene table
# labelled "old vs new defaults" held budget fixed at 300k in both arms.
# --------------------------------------------------------------------------

def test_unspecified_knob_is_not_forwarded():
    """A harness must not inject a default for a knob it was not asked about.

    This is the bug itself. build_cmd has no defaults of its own precisely so
    that "I didn't ask for a budget" cannot turn into "--budget 300000".
    """
    cmd = build_cmd({"blender": "/data/lego", "steps": 7000}, Path("/tmp/r.json"))
    assert "--budget" not in cmd
    assert "--num-downscales" not in cmd
    assert cmd.count("--report") == 1


def test_a_run_with_the_live_viewer_is_refused():
    """Preview renders share the GPU with training, so its timings mean nothing.

    Nobody asks the harness for --viewer, so comparing requested against
    resolved would never notice one. The trainer records it; this reads it.
    """
    bad = check({"steps": 7000}, _report(viewer=True))
    assert bad and "viewer" in bad[0]


def test_a_run_without_the_live_viewer_is_accepted():
    assert check({"steps": 7000}, _report(viewer=False)) == []
    assert check({"steps": 7000}, _report()) == [], "reports from before --viewer"


def _init_report(**resolved):
    rep = _report(init_ply="model.ply", **resolved)
    rep["init"] = {"source": "file", "path": "model.ply", "sha256": "ab" * 32}
    return rep


def test_a_run_started_from_a_file_is_refused_by_default():
    """A benchmark number is a from-scratch number, and a sweep row keeps no init hash."""
    bad = check({"steps": 7000}, _init_report())
    assert bad and "init" in bad[0] and "ab" * 32 in bad[0]


def test_a_run_started_from_a_file_is_accepted_only_when_asked():
    assert check({"steps": 7000}, _init_report(), allow_init_file=True) == []


def test_a_run_from_the_scene_is_accepted_with_or_without_an_init_block():
    rep = _report()
    assert check({"steps": 7000}, rep) == [], "reports from before --init-ply"
    rep["init"] = {"source": "scene"}
    assert check({"steps": 7000}, rep) == []


def _fake_trainer(monkeypatch, report):
    """subprocess.run that writes `report` where the trainer would, and nothing else."""
    import bench.runner as R

    class Done:
        returncode, stdout, stderr = 0, "", ""

    def fake(cmd, **kw):
        Path(cmd[cmd.index("--report") + 1]).write_text(json.dumps(report))
        return Done()

    monkeypatch.setattr(R.subprocess, "run", fake)


def test_the_opt_in_is_recorded_in_the_result(tmp_path, monkeypatch):
    _fake_trainer(monkeypatch, _init_report())
    with pytest.raises(RunDiverged, match="init"):
        run({"steps": 7000}, report=tmp_path / "r.json")
    rep = run({"steps": 7000}, report=tmp_path / "r.json", allow_init_file=True)
    assert rep["harness_allowed"] == ["init_file"]
    _fake_trainer(monkeypatch, _report())
    assert "harness_allowed" not in run({"steps": 7000}, report=tmp_path / "r.json")


def test_an_opted_in_init_run_keeps_its_hash_in_a_sweep_row():
    """A sweep row keeps `resolved` and `env`; the hash lives in `init`."""
    from bench.runner import provenance

    rep = _init_report()
    rep["harness_allowed"] = ["init_file"]
    row = provenance(rep)
    assert row["init"]["sha256"] == "ab" * 32
    assert row["harness_allowed"] == ["init_file"]
    assert row["resolved"] == rep["resolved"] and row["env"] == rep["env"]
    assert provenance(_report()) == {"resolved": _report()["resolved"], "env": {}}, \
        "a scene run's row is unchanged"


def test_the_sweeps_build_their_rows_through_it():
    import bench.mipnerf360_sweep as M
    import bench.nerf_synthetic_sweep as N
    from bench.runner import provenance

    assert M.provenance is provenance and N.provenance is provenance


def test_a_resumed_run_is_refused_outright():
    """Its wall_s spans two processes and harness_wall_s sees one, and nothing can
    attest that the GPU was exclusive across both. No opt-in."""
    rep = _report()
    rep["resume"] = {"path": "run.step001500.pt", "sha256": "cd" * 32, "step": 1500}
    bad = check({"steps": 7000}, rep)
    assert bad and "resume" in bad[0]
    assert check({"steps": 7000}, rep, allow_init_file=True), "the init opt-in is not one"


def test_a_run_that_was_not_resumed_is_accepted():
    rep = _report()
    rep["resume"] = None
    assert check({"steps": 7000}, rep) == []


def test_divergence_between_requested_and_actual_is_fatal():
    """Request 100k, have the trainer report 300k -> must be caught.

    The historical failure produced a plausible number under the wrong
    protocol and nothing complained for a week.
    """
    bad = check({"budget": 100_000}, _report(budget=300_000))
    assert bad and "budget" in bad[0]
    assert "100000" in bad[0].replace("_", "") or "100000" in bad[0]


def test_agreement_is_silent():
    assert check({"budget": 100_000, "steps": 7000}, _report()) == []


def test_unspecified_knob_is_still_recorded():
    """"Unspecified" must mean "trainer chose, and we wrote down what", not
    "unknown". Recording only what the harness passed is what hid both bugs."""
    rep = _report(budget=100_000)
    assert check({"steps": 7000}, rep) == []          # not requested, not checked
    assert rep["resolved"]["budget"] == 100_000        # but still on the record


# --------------------------------------------------------------------------
# Documented rewrites main() performs, which must be surfaced but not fatal.
# --------------------------------------------------------------------------

def test_steps_scaler_rewrite_is_a_transform_not_a_bug(capsys):
    bad = check({"steps": 7000, "steps_scaler": 0.5}, _report(steps=3500,
                                                             steps_scaler=0.5))
    assert bad == []
    assert "transform" in capsys.readouterr().out


def test_steps_scaler_allows_every_scaled_step_schedule():
    bad = check(
        {"steps": 30000, "steps_scaler": 0.1,
         "resolution_schedule": 2000, "filter_3d_every": 250,
         "export_every": 100, "checkpoint_every": 500},
        _report(steps=3000, steps_scaler=0.1, resolution_schedule=200,
                filter_3d_every=25, export_every=10, checkpoint_every=50),
    )
    assert bad == []


@pytest.mark.parametrize(
    ("key", "want", "wrong"),
    [
        ("steps", 30_000, 2_999),
        ("relocate_every", 100, 9),
        ("eval_every", 1_000, 99),
        ("sh_warmup", 1_000, 999),
        ("resolution_schedule", 2_000, 999),
        ("filter_3d_every", 250, 24),
        ("export_every", 100, 9),
        ("checkpoint_every", 500, 49),
    ],
)
def test_steps_scaler_rejects_wrong_scaled_value(key, want, wrong):
    bad = check(
        {"steps_scaler": 0.1, key: want},
        _report(steps_scaler=0.1, **{key: wrong}),
    )
    assert bad and key in bad[0]


@pytest.mark.parametrize("key", ["sh_warmup", "filter_3d_every", "export_every",
                                 "checkpoint_every"])
def test_steps_scaler_rejects_wrong_zero_sentinel_value(key):
    bad = check(
        {"steps_scaler": 0.1, key: 0},
        _report(steps_scaler=0.1, **{key: 1}),
    )
    assert bad and key in bad[0]


def test_start_active_clamp_is_a_transform():
    assert check({"budget": 10_000, "start_active": 150_000},
                 _report(budget=10_000, start_active=5_000)) == []


def test_string_and_numeric_forms_compare_equal():
    """Values cross the process boundary as argv strings; "7000" == 7000."""
    assert check({"steps": "7000"}, _report(steps=7000)) == []


# --------------------------------------------------------------------------
# Structural requirements on the report.
# --------------------------------------------------------------------------

def test_report_without_resolved_block_is_refused():
    with pytest.raises(RunFailed):
        check({"budget": 1}, {"schema": 1, "metrics": {"psnr": 30.0}})


def test_missing_report_raises_rather_than_returning_none(tmp_path):
    """splat-apple exited 0 on failure and got counted as a run. A missing
    report is a failure regardless of exit code."""
    with pytest.raises(RunFailed):
        run({"steps": 1}, report=tmp_path / "never_written.json",
            cwd=tmp_path)          # no trainer here, so nothing is written


def test_stale_report_is_not_reused(tmp_path, monkeypatch):
    """A leftover report from a previous run must never be read as this run's
    result -- that would silently republish an old number."""
    stale = tmp_path / "r.json"
    stale.write_text(json.dumps(_report(budget=999)))
    with pytest.raises(RunFailed):
        run({"steps": 1}, report=stale, cwd=tmp_path)
    assert not stale.exists()


def test_bool_knobs_become_flag_or_no_flag():
    assert "--fused-adam" in build_cmd({"fused_adam": True}, Path("/tmp/r"))
    assert "--no-fused-adam" in build_cmd({"fused_adam": False}, Path("/tmp/r"))


def test_boolean_divergence_true_to_false_is_fatal():
    """A requested true flag must not be reported as successfully resolved false."""
    bad = check({"fused_adam": True}, _report(fused_adam=False))
    assert bad and "fused_adam" in bad[0]


def test_boolean_divergence_false_to_true_is_fatal():
    """A requested false flag must not be reported as successfully resolved true."""
    bad = check({"fused_adam": False}, _report(fused_adam=True))
    assert bad and "fused_adam" in bad[0]


def test_boolean_agreement_is_silent():
    assert check({"fused_adam": True}, _report(fused_adam=True)) == []


def test_steps_divergence_without_a_scaler_is_NOT_excused():
    """The allow-list must check that its trigger actually fired.

    Listing `steps` as "the steps-scaler may rewrite it" would otherwise wave
    through a run that used 3500 steps when 7000 were requested and no scaler
    was set -- the exact bug class this module exists to catch.
    """
    bad = check({"steps": 7000}, _report(steps=3500, steps_scaler=1.0))
    assert bad and "steps" in bad[0]


def test_start_active_clamp_only_excused_when_it_actually_exceeded_budget():
    bad = check({"budget": 300_000, "start_active": 150_000},
                _report(budget=300_000, start_active=999))
    assert bad, "an unexplained start_active change must not be excused"


# --------------------------------------------------------------------------
# auto_budget's capacity schedule. Both ends of it have shipped wrong once.
# --------------------------------------------------------------------------

def test_auto_budget_plateau_covers_15000_steps():
    """The plateau must reach 15000, not stop at 10000.

    Measured at 15000 steps with budget as the only variable: 100k beats 300k
    by +3.90 dB on ficus and +0.34 on drums and is 2x faster on both, losing
    only on lego (-1.23). The three-scene mean favours 100k by 1.0 dB. A
    plateau ending at 10000 put 300k on every 15000-step run.
    """
    from metal_gauss.schedule import auto_budget
    assert auto_budget(10_000) == 100_000
    assert auto_budget(15_000) == 100_000


def test_auto_budget_still_reaches_500k_at_30000():
    """The calibration anchor must not move.

    lego at 30000 steps and the 500k cap scores 35.88 dB against 3DGS-MCMC's
    published 36.01. Flattening the ramp to fix the 15000-step case would have
    invalidated that number, so the plateau was moved rather than the ramp
    deleted.
    """
    from metal_gauss.schedule import auto_budget
    assert auto_budget(30_000) == 500_000


def test_auto_budget_short_run_tier_intact():
    from metal_gauss.schedule import auto_budget
    assert auto_budget(999) == 30_000
    assert auto_budget(1_000) == 100_000


# --------------------------------------------------------------------------
# Timing hygiene. A guard that can never pass is worse than no guard.
# --------------------------------------------------------------------------

def test_exclusivity_guard_does_not_match_itself():
    """The naive form matched the wrapper shell and the benchmark runner,
    reporting 4 competitors during a run that had one. Matching argv instead of
    the executable name is the bug; this pins the fix."""
    assert gpu_competitors() == [] or all(
        "python" not in h and "zsh" not in h for h in gpu_competitors())


def test_exclusivity_guard_raises_only_when_a_competitor_exists(monkeypatch):
    """State-independent: the first draft of this test called the real guard and
    failed the moment a benchmark was legitimately running in another shell,
    which is a test asserting "the machine is idle", not "the guard works"."""
    import bench.runner as R
    monkeypatch.setattr(R, "gpu_competitors", lambda *a, **k: [])
    R.require_gpu_exclusive()                       # silent when alone

    monkeypatch.setattr(R, "gpu_competitors", lambda *a, **k: ["brush (pid 1)"])
    with pytest.raises(RunFailed) as e:
        R.require_gpu_exclusive()
    assert "brush" in str(e.value) and "exclusive" in str(e.value)


# --------------------------------------------------------------------------
# Export filenames. A collision here does not raise -- it silently attaches
# one run's metrics to another run's row, so the rule gets a test.
# --------------------------------------------------------------------------

def test_export_tag_separates_msplat_variants():
    """Running the stock arm of an A/B overwrote the scaled arm's plys on drums
    and ficus, leaving only PSNR (already in JSON) and losing SSIM/LPIPS."""
    from bench.compare.pareto import export_tag
    stock = export_tag("ficus", "msplat", 7000, msplat_stock=True)
    scaled = export_tag("ficus", "msplat", 7000, msplat_stock=False)
    assert stock != scaled
    assert "stock" in stock and "scaled" in scaled


def test_export_tag_separates_scenes_and_iters():
    from bench.compare.pareto import export_tag
    t = lambda s, n: export_tag(s, "metal-gauss", n, msplat_stock=False)
    assert len({t("lego", 7000), t("drums", 7000), t("lego", 15000)}) == 3


def test_export_tag_has_no_variant_suffix_for_non_msplat():
    """The variant is an msplat knob; stamping it on other rows would repeat
    the `budget: 300000` mistake of recording a setting that had no effect."""
    from bench.compare.pareto import export_tag
    assert "stock" not in export_tag("lego", "brush", 7000, msplat_stock=True)


# --------------------------------------------------------------------------
# spirula's run folder. Its December builds moved the model from
# step-NNNNNNNNN.ckpt/splat.ply to <name>/<name>.ply with the step count in
# run.json, and a runner that only knew the old layout reported every finished
# run as FAILED. Both layouts are read, and the step count still comes from
# what spirula wrote rather than from the flag.
# --------------------------------------------------------------------------

def test_spirula_output_is_found_in_the_checkpoint_layout(tmp_path):
    from bench.compare.run_spirula import find_output
    ckpt = tmp_path / "lego_500" / "step-000000500.ckpt"
    ckpt.mkdir(parents=True)
    (ckpt / "splat.ply").write_bytes(b"")
    assert find_output(tmp_path / "lego_500") == (ckpt / "splat.ply", 500)


def test_spirula_output_is_found_in_the_run_json_layout(tmp_path):
    from bench.compare.run_spirula import find_output
    run = tmp_path / "lego_500"
    run.mkdir()
    (run / "lego_500.ply").write_bytes(b"")
    (run / "run.json").write_text(json.dumps({"status": "completed", "final_step": 480}))
    assert find_output(run) == (run / "lego_500.ply", 480)


def test_spirula_output_is_missing_when_no_model_was_written(tmp_path):
    from bench.compare.run_spirula import find_output
    run = tmp_path / "lego_500"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"status": "failed", "final_step": 0}))
    assert find_output(run) is None


# --------------------------------------------------------------------------
# blender_to_nerfstudio.py composites every image over WHITE and writes RGB,
# and score_ply.py scores over white. spirula's default background is black, so
# it had to paint the white backdrop with splats: ~38 dB on the training views,
# 21 dB on ficus's test views. The runner has to say which background the
# images were composited onto.
# --------------------------------------------------------------------------

def test_spirula_trains_on_the_white_background_its_images_were_composited_onto():
    from bench.compare.run_spirula import train_cmd
    cmd = train_cmd(data="/d", iters=500, preset="synthetic", outdir="/o", name="lego_500")
    i = cmd.index("--background-mode")
    assert cmd[i + 1] == "color"
    j = cmd.index("--background-color")
    assert cmd[j + 1:j + 4] == ["1", "1", "1"]


def test_spirula_command_still_disables_the_viewer_and_names_its_run():
    from bench.compare.run_spirula import train_cmd
    cmd = train_cmd(data="/d", iters=500, preset="synthetic", outdir="/o", name="lego_500")
    assert cmd[cmd.index("--disable-viewer") + 1] == "1"
    assert cmd[cmd.index("--num-iterations") + 1] == "500"
    assert cmd[cmd.index("--output-dir-name") + 1] == "lego_500"


# The version label came from config.json, which December builds no longer
# write it to, so every December row was labelled with the August default.
def test_spirula_version_is_read_from_the_run_it_labels(tmp_path):
    from bench.compare.run_spirula import run_version
    run = tmp_path / "lego_500"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"preset": "synthetic"}))
    (run / "run.json").write_text(json.dumps({"spirula_version": "2026.12.15 (d147dab)"}))
    assert run_version(run) == "2026.12.15 (d147dab)"


def test_spirula_version_is_unknown_rather_than_guessed(tmp_path):
    from bench.compare.run_spirula import run_version
    run = tmp_path / "lego_500"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"preset": "synthetic"}))
    assert run_version(run) is None


# --------------------------------------------------------------------------
# LichtFeld Studio. Its defaults are set for real captures, and two of them
# would quietly change what is measured on composited synthetic images:
# a black background (the trap that cost spirula 3-14 dB here) and two
# per-photo corrections whose learned state is not in the exported .ply.
# Its export is also in its own frame, not the dataset's.
# --------------------------------------------------------------------------

def test_lichtfeld_trains_on_the_white_background_its_images_were_composited_onto():
    from bench.compare.run_lichtfeld import train_cmd
    cmd = train_cmd(data="/d", iters=500, outdir="/o")
    assert cmd[cmd.index("--bg-color") + 1] == "#FFFFFF"


def test_lichtfeld_runs_headless_for_the_requested_steps_and_exports_a_ply():
    from bench.compare.run_lichtfeld import train_cmd
    cmd = train_cmd(data="/d", iters=500, outdir="/o")
    assert "--headless" in cmd
    assert cmd[cmd.index("--iter") + 1] == "500"
    assert cmd[cmd.index("--export") + 1] == "ply"
    assert cmd[cmd.index("-d") + 1] == "/d"
    assert cmd[cmd.index("-o") + 1] == "/o"


def test_lichtfeld_photo_corrections_are_off_for_synthetic_scenes():
    """Calibration correction and exposure correction learn per-photo state
    that the .ply does not carry, as the bilateral grid and per-pixel ISP do in
    spirula, whose synthetic preset turns those off."""
    from bench.compare.run_lichtfeld import train_cmd
    cmd = train_cmd(data="/d", iters=500, outdir="/o")
    assert "--no-calibration-correction" in cmd
    assert "--no-exposure-correction" in cmd


def test_lichtfeld_steps_come_from_what_it_logged():
    from bench.compare.run_lichtfeld import steps_done
    log = ("[07:22:16.178] [info] trainer.cpp:10023  Saving final project at iteration 500...\n"
           "✓ Training completed in 37.596s (avg 13.3 iter/s)\n")
    assert steps_done(log) == 500
    assert steps_done("✓ Training completed in 1.0s\n") is None


def _lichtfeld_style_ply(path, n=40, degree=3, seed=3):
    """A 3DGS ply with the extra normal fields LichtFeld writes."""
    from plyfile import PlyData, PlyElement
    rng = np.random.default_rng(seed)
    rest = 3 * ((degree + 1) ** 2 - 1)
    names = (["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
             + [f"f_rest_{i}" for i in range(rest)]
             + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"])
    v = np.zeros(n, dtype=[(k, "f4") for k in names])
    for k in names:
        v[k] = rng.normal(size=n).astype(np.float32)
    PlyData([PlyElement.describe(v, "vertex")]).write(str(path))
    return v


def test_lichtfeld_export_is_turned_back_into_the_dataset_frame(tmp_path):
    """LichtFeld trains a Blender/Nerfstudio scene with y and z negated and
    exports it that way: lego scored 10.9 dB as exported, 19.9 dB turned back."""
    from bench.compare.run_lichtfeld import to_dataset_frame
    from metal_gauss import spz
    from metal_gauss.io import load_ply

    src, dst = tmp_path / "splat_500.ply", tmp_path / "dataset.ply"
    _lichtfeld_style_ply(src)
    to_dataset_frame(src, dst)

    a, b = load_ply(src), load_ply(dst)
    m, q, sh = spz.change_frame(a.means.numpy(), a.quats.numpy(), a.sh.numpy(),
                                np.array([1, -1, -1], np.float32))
    np.testing.assert_allclose(b.means.numpy(), m, rtol=0, atol=0)
    np.testing.assert_allclose(b.quats.numpy(), q, rtol=0, atol=1e-7)
    np.testing.assert_allclose(b.sh.numpy(), sh, rtol=0, atol=0)
    # Nothing else is touched: sizes and opacities are frame-independent.
    np.testing.assert_array_equal(b.scales.numpy(), a.scales.numpy())
    np.testing.assert_array_equal(b.opacities.numpy(), a.opacities.numpy())


def test_lichtfeld_frame_change_keeps_every_other_field(tmp_path):
    from plyfile import PlyData
    from bench.compare.run_lichtfeld import to_dataset_frame
    src, dst = tmp_path / "splat_500.ply", tmp_path / "dataset.ply"
    v = _lichtfeld_style_ply(src)
    to_dataset_frame(src, dst)
    w = PlyData.read(str(dst))["vertex"].data
    assert w.dtype.names == v.dtype.names
    for k in ("x", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "f_dc_0", "f_dc_1", "f_dc_2"):
        np.testing.assert_array_equal(w[k], v[k])


def test_a_running_lichtfeld_counts_as_a_gpu_competitor(monkeypatch):
    """The timing guard matches executable names; LichtFeld's is its app name."""
    import subprocess as sp
    import bench.runner as R
    ps = "  101 /Users/x/third_party/LichtFeld-Studio/build-macos-release/LichtFeld-Studio\n"

    class Done:
        stdout = ps
    monkeypatch.setattr(sp, "run", lambda *a, **k: Done())
    assert R.gpu_competitors() == ["LichtFeld-Studio (pid 101)"]
