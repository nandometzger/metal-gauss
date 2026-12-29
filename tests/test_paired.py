"""Comparing a variant sweep with its control, and the adoption rule.

A default changes only when the 8-scene mean gain's paired 95% interval
excludes zero and no scene loses more than 0.3 dB. Two sweeps that did not run
the same protocol, or not on the same scenes, are not a pair at all, and the
comparison refuses them rather than averaging over the difference.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.nerf_synthetic_sweep import parse_value  # noqa: E402
from bench.paired import compare  # noqa: E402

SCENES = ["chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship"]


def _sweep(psnrs, **protocol):
    proto = {"steps": 1000, "budget": "auto", "resolution": 800, "repeats": 1,
             "split": "official Blender train/val", "background": "white", "set": {}}
    proto.update(protocol)
    return {"protocol": proto,
            "rows": [{"scene": s, "status": "ok", "psnr": p}
                     for s, p in zip(SCENES, psnrs)]}


BASE = [30.0, 25.0, 28.0, 35.0, 31.0, 27.0, 32.0, 29.0]


def test_parse_value_types():
    assert parse_value("2e-2") == 0.02
    assert parse_value("30000") == 30000 and isinstance(parse_value("30000"), int)
    assert parse_value("false") is False
    assert parse_value("true") is True
    assert parse_value("scale") == "scale"


def test_compare_reports_the_paired_mean_and_interval():
    deltas = [0.5, 0.4, 0.6, 0.5, 0.3, 0.7, 0.5, 0.5]
    r = compare(_sweep(BASE), _sweep([b + d for b, d in zip(BASE, deltas)],
                                     set={"lr_opac": 0.025}))
    assert r["mean"] == pytest.approx(0.5)
    assert r["ci95"][0] > 0
    assert r["per_scene"]["ficus"] == pytest.approx(0.6)
    assert r["worst"] == ("lego", pytest.approx(0.3))
    assert r["adopt"] is True


def test_one_scene_losing_more_than_0_3_db_blocks_adoption():
    deltas = [1.0] * 7 + [-0.31]
    r = compare(_sweep(BASE), _sweep([b + d for b, d in zip(BASE, deltas)]))
    assert r["ci95"][0] > 0
    assert r["adopt"] is False


@pytest.mark.parametrize("field,a,b", [
    ("split", "official Blender train/test", "official Blender train/val"),
    ("steps", 1000, 2000),
    ("resolution", 800, 400),
])
def test_protocol_mismatch_is_refused(field, a, b):
    with pytest.raises(ValueError, match=field):
        compare(_sweep(BASE, **{field: a}), _sweep(BASE, **{field: b}))


def test_missing_scene_is_refused():
    variant = _sweep(BASE)
    variant["rows"][2] = {"scene": "ficus", "status": "failed", "error": "boom"}
    with pytest.raises(ValueError, match="ficus"):
        compare(_sweep(BASE), variant)


# --------------------------------------------------------------------------
# A scene that seems to lose more than 0.3 dB is confirmed before it blocks:
# both sides re-run that scene three more times and the rule judges the mean
# of all runs. Identical runs move a scene by up to 0.37 dB at 1000 steps.
# --------------------------------------------------------------------------

def _confirm(scene, psnrs, **protocol):
    sweep = _sweep([], **protocol)
    sweep["protocol"]["repeats"] = len(psnrs)
    sweep["rows"] = [{"scene": scene, "status": "ok", "psnr": p} for p in psnrs]
    return sweep


GAIN_BUT_SHIP_DOWN = [1.0] * 7 + [-0.40]


def test_a_scene_below_the_bar_in_a_passing_variant_needs_confirmation():
    r = compare(_sweep(BASE), _sweep([b + d for b, d in zip(BASE, GAIN_BUT_SHIP_DOWN)]))
    assert r["adopt"] is False
    assert r["needs_confirmation"] == ["ship"]


def test_a_failing_interval_needs_no_confirmation():
    deltas = [0.5, -0.5, 0.4, -0.4, 0.1, -0.1, 0.0, -0.4]
    r = compare(_sweep(BASE), _sweep([b + d for b, d in zip(BASE, deltas)]))
    assert r["needs_confirmation"] == []


def test_confirmation_runs_that_clear_the_scene_let_it_pass():
    variant = _sweep([b + d for b, d in zip(BASE, GAIN_BUT_SHIP_DOWN)])
    # ship: control 29.0 then 29.1, 28.9, 29.0; variant 28.6 then 29.0, 29.1, 29.1
    r = compare(_sweep(BASE), variant,
                control_confirm=_confirm("ship", [29.1, 28.9, 29.0]),
                variant_confirm=_confirm("ship", [29.0, 29.1, 29.1]))
    assert r["per_scene"]["ship"] == pytest.approx((28.6 + 29.0 + 29.1 + 29.1) / 4 - 29.0)
    assert r["needs_confirmation"] == []
    assert r["adopt"] is True


def test_confirmation_runs_that_repeat_the_loss_keep_it_blocked():
    variant = _sweep([b + d for b, d in zip(BASE, GAIN_BUT_SHIP_DOWN)])
    r = compare(_sweep(BASE), variant,
                control_confirm=_confirm("ship", [29.0, 29.0, 29.0]),
                variant_confirm=_confirm("ship", [28.6, 28.5, 28.7]))
    assert r["adopt"] is False
    assert r["needs_confirmation"] == []
    assert r["confirmed_losses"] == ["ship"]


def test_a_confirmation_run_of_another_setting_is_refused():
    variant = _sweep([b + d for b, d in zip(BASE, GAIN_BUT_SHIP_DOWN)], set={"lr_opac": 0.05})
    with pytest.raises(ValueError, match="set"):
        compare(_sweep(BASE), variant,
                control_confirm=_confirm("ship", [29.0] * 3),
                variant_confirm=_confirm("ship", [29.0] * 3, set={"lr_opac": 0.025}))


# --------------------------------------------------------------------------
# What was run, not only what the protocol says: --set may not change the
# evaluation, a seed passed through --set must match, and two arms that ran
# different trainer settings outside --set (e.g. a control from before a
# default changed) are not a pair.
# --------------------------------------------------------------------------

from bench.nerf_synthetic_sweep import _settings  # noqa: E402


@pytest.mark.parametrize("pair, flag", [
    ("steps=2000", "--steps"), ("heldout-split=test", "--heldout-split"),
    ("max-resolution=400", "--resolution"), ("blender=x", "--data"),
    ("eval-every=10", "--steps"),
])
def test_set_cannot_change_what_the_sweep_evaluates(pair, flag):
    with pytest.raises(SystemExit, match=flag):
        _settings([pair])


def test_set_may_change_the_budget_and_the_seed():
    assert _settings(["budget=30000", "seed=1"]) == {"budget": 30000, "seed": 1}


def test_arms_at_different_seeds_are_refused():
    with pytest.raises(ValueError, match="seed"):
        compare(_sweep(BASE), _sweep(BASE, set={"seed": 1}))
    compare(_sweep(BASE, set={"seed": 1}), _sweep(BASE, set={"seed": 1, "lr_opac": 0.05}))


def _resolved(sweep, **res):
    base = {"lr_opac": 0.05, "lr_sh_dc": 0.005, "budget": 100000, "start_active": 50000,
            "report": "/tmp/a.json", "seed": 0}
    base.update(res)
    for r in sweep["rows"]:
        r["resolved"] = dict(base)
    return sweep


def test_arms_that_ran_different_trainer_settings_outside_set_are_refused():
    with pytest.raises(ValueError, match="lr_opac"):
        compare(_resolved(_sweep(BASE), lr_opac=0.01), _resolved(_sweep(BASE)))


def test_settings_named_in_set_and_output_only_ones_may_differ():
    control = _resolved(_sweep(BASE), lr_opac=0.01)
    variant = _resolved(_sweep(BASE, set={"lr_opac": 0.05}), report="/tmp/b.json")
    compare(control, variant)


def test_a_budget_in_set_lets_its_derived_start_active_differ():
    control = _resolved(_sweep(BASE))
    variant = _resolved(_sweep(BASE, set={"budget": 30000}), budget=30000, start_active=15000)
    compare(control, variant)


def test_output_only_keys_cover_what_a_resume_may_change():
    from bench.paired import OUTPUT_ONLY
    from metal_gauss.train import RESUME_MAY_DIFFER
    assert RESUME_MAY_DIFFER <= OUTPUT_ONLY


def test_a_control_from_before_the_defaults_changed_is_refused():
    """The committed 1000-step control ran lr_opac 1e-2; a run at today's
    defaults is the 5e-2 variant with nothing in --set."""
    import json
    R = Path(__file__).resolve().parents[1] / "bench" / "results" / "shortbudget"
    control = json.loads((R / "control_1000.json").read_text())
    today = json.loads((R / "L2o05_1000.json").read_text())
    today["protocol"]["set"] = {}
    with pytest.raises(ValueError, match="lr_opac"):
        compare(control, today)


def test_confirmation_runs_must_cover_the_same_scenes_on_both_sides():
    variant = _sweep([b + d for b, d in zip(BASE, GAIN_BUT_SHIP_DOWN)])
    with pytest.raises(ValueError, match="same scenes"):
        compare(_sweep(BASE), variant,
                control_confirm=_confirm("ship", [29.0] * 3),
                variant_confirm=_confirm("mic", [32.0] * 3))


def test_a_confirmation_scene_outside_the_sweeps_is_refused_by_name():
    variant = _sweep([b + d for b, d in zip(BASE, GAIN_BUT_SHIP_DOWN)])
    with pytest.raises(ValueError, match="kitchen"):
        compare(_sweep(BASE), variant,
                control_confirm=_confirm("kitchen", [29.0] * 3),
                variant_confirm=_confirm("kitchen", [29.0] * 3))
