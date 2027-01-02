"""CPU-only tests for bench/paired.py --equal-time mode (metal-gauss#85)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.paired import compare  # noqa: E402

SCENES = ["chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship"]
BASE = [30.0, 25.0, 28.0, 35.0, 31.0, 27.0, 32.0, 29.0]


def _sweep(psnrs, *, wall_s=100.0, total_wall_s=None, resolved=None, **protocol):
    proto = {"steps": 30000, "budget": "auto", "resolution": 800, "repeats": 1,
             "split": "official Blender train/val", "background": "white", "set": {}}
    proto.update(protocol)
    rows = []
    for s, p in zip(SCENES, psnrs):
        row = {"scene": s, "status": "ok", "psnr": p}
        if wall_s is not None:
            row["wall_s"] = wall_s
        if resolved is not None:
            row["resolved"] = dict(resolved)
        rows.append(row)
    out = {"protocol": proto, "rows": rows}
    if total_wall_s is not None:
        out["total_wall_s"] = total_wall_s
    return out


def _res(steps, budget, **extra):
    base = {
        "steps": steps,
        "budget": budget,
        "start_active": max(1000, min(50_000, budget // 2)),
        "resolution_schedule": max(1, steps // 3),
        "eval_every": steps,
        "lr_opac": 0.05,
        "seed": 0,
    }
    base.update(extra)
    return base


def test_default_mode_still_refuses_different_steps_and_budget():
    ctrl = _sweep(BASE, steps=30000, resolved=_res(30000, 100_000))
    var = _sweep([b + 0.5 for b in BASE], steps=15000, resolved=_res(15000, 300_000))
    with pytest.raises(ValueError, match="steps"):
        compare(ctrl, var)
    with pytest.raises(ValueError, match="budget"):
        compare(_sweep(BASE, budget=100_000), _sweep(BASE, budget=300_000))


def test_equal_time_allows_different_steps_budget_and_derived_defaults():
    deltas = [0.5, 0.4, 0.6, 0.5, 0.3, 0.7, 0.5, 0.5]
    ctrl = _sweep(BASE, steps=30000, wall_s=100.0, resolved=_res(30000, 30_000))
    var = _sweep([b + d for b, d in zip(BASE, deltas)], steps=15000, wall_s=90.0,
                 resolved=_res(15000, 100_000))
    r = compare(ctrl, var, equal_time=True)
    assert r["mean"] == pytest.approx(0.5)
    assert r["ci95"][0] > 0
    assert r["worst"] == ("lego", pytest.approx(0.3))
    assert r["time"] == {
        "control_wall_s": pytest.approx(800.0),
        "variant_wall_s": pytest.approx(720.0),
        "ratio": pytest.approx(0.9),
        "slower": False,
    }
    assert r["adopt"] is True


def test_equal_time_refuses_adoption_and_warns_when_variant_is_slower(tmp_path):
    ctrl = _sweep(BASE, steps=30000, wall_s=100.0, resolved=_res(30000, 100_000))
    var = _sweep([b + 1.0 for b in BASE], steps=15000, wall_s=125.0,
                 resolved=_res(15000, 300_000))
    r = compare(ctrl, var, equal_time=True)
    assert r["mean"] == pytest.approx(1.0)
    assert r["ci95"][0] > 0
    assert r["time"]["ratio"] == pytest.approx(1.25)
    assert r["time"]["slower"] is True
    assert r["adopt"] is False

    cpath = tmp_path / "control.json"
    vpath = tmp_path / "variant.json"
    cpath.write_text(json.dumps(ctrl))
    vpath.write_text(json.dumps(var))
    proc = subprocess.run(
        [sys.executable, str(ROOT / "bench" / "paired.py"),
         "--equal-time", str(cpath), str(vpath)],
        capture_output=True, text=True, check=True,
    )
    assert "ratio 1.25x" in proc.stdout
    assert "WARNING:" in proc.stdout
    assert "not an equal-time win" in proc.stdout
    assert "ADOPT" not in proc.stdout


@pytest.mark.parametrize("field,a,b", [
    ("split", "official Blender train/test", "official Blender train/val"),
    ("resolution", 800, 400),
    ("background", "white", "black"),
    ("antialias", False, True),
    ("num_downscales", "default", 1),
])
def test_equal_time_still_refuses_other_protocol_mismatches(field, a, b):
    ctrl = _sweep(BASE, steps=30000, **{field: a})
    var = _sweep(BASE, steps=15000, **{field: b})
    with pytest.raises(ValueError, match=field):
        compare(ctrl, var, equal_time=True)


@pytest.mark.parametrize("key,a,b", [
    ("seed", 0, 1),
    ("max_resolution", 800, 400),
    ("heldout_split", "val", "test"),
    ("blender", "data/a", "data/b"),
    ("eval_every", 1000, 2000),
])
def test_equal_time_still_refuses_other_pair_defining_set_fields(key, a, b):
    ctrl = _sweep(BASE, steps=30000, set={key: a})
    var = _sweep(BASE, steps=15000, set={key: b})
    with pytest.raises(ValueError, match=key):
        compare(ctrl, var, equal_time=True)


def test_equal_time_still_refuses_non_derived_trainer_drift():
    ctrl = _sweep(BASE, steps=30000, resolved=_res(30000, 100_000, lr_opac=0.01))
    var = _sweep(BASE, steps=15000, resolved=_res(15000, 300_000, lr_opac=0.05))
    with pytest.raises(ValueError, match="lr_opac"):
        compare(ctrl, var, equal_time=True)

    # Explicit non-default resolution_schedule must still be rejected.
    ctrl_rs = _sweep(BASE, steps=30000, resolved=_res(30000, 100_000, resolution_schedule=1000))
    var_rs = _sweep(BASE, steps=15000, resolved=_res(15000, 300_000))
    with pytest.raises(ValueError, match="resolution_schedule"):
        compare(ctrl_rs, var_rs, equal_time=True)

    # Non-default start_active with matching budget must still be rejected.
    ctrl_sa = _sweep(BASE, steps=30000, resolved=_res(30000, 300_000, start_active=150_000))
    var_sa = _sweep(BASE, steps=15000, resolved=_res(15000, 300_000, start_active=50_000))
    with pytest.raises(ValueError, match="start_active"):
        compare(ctrl_sa, var_sa, equal_time=True)

    # Non-default start_active with differing budget and no --set must still be rejected.
    ctrl_sa2 = _sweep(BASE, steps=30000, resolved=_res(30000, 100_000, start_active=50_000))
    var_sa2 = _sweep(BASE, steps=15000, resolved=_res(15000, 300_000, start_active=150_000))
    with pytest.raises(ValueError, match="start_active"):
        compare(ctrl_sa2, var_sa2, equal_time=True)


def test_equal_time_wall_clock_validation_and_total_wall_s_fallback():
    ctrl = _sweep(BASE, steps=30000, wall_s=None, total_wall_s=800.0)
    var = _sweep([b + 0.5 for b in BASE], steps=15000, wall_s=None, total_wall_s=640.0)
    r = compare(ctrl, var, equal_time=True)
    assert r["time"]["ratio"] == pytest.approx(0.8)
    assert r["adopt"] is True

    # Never mix row wall_s on one arm with total_wall_s on the other.
    ctrl_rows = _sweep(BASE, steps=30000, wall_s=100.0)
    with pytest.raises(ValueError, match="wall_s"):
        compare(ctrl_rows, var, equal_time=True)

    # Partial missing wall_s on a single row is refused.
    partial = _sweep(BASE, steps=15000, wall_s=80.0, total_wall_s=640.0)
    del partial["rows"][3]["wall_s"]
    with pytest.raises(ValueError, match="wall_s"):
        compare(ctrl_rows, partial, equal_time=True)

    # Non-finite, negative, or bool wall_s is refused.
    for bad in (float("nan"), float("inf"), -1.0, True):
        bad_var = _sweep(BASE, steps=15000, wall_s=bad)
        with pytest.raises(ValueError, match="wall_s"):
            compare(ctrl_rows, bad_var, equal_time=True)

    # Zero control wall time cannot produce a ratio.
    with pytest.raises(ValueError, match="positive"):
        compare(_sweep(BASE, steps=30000, wall_s=0.0),
                _sweep(BASE, steps=15000, wall_s=10.0), equal_time=True)

    # total_wall_s fallback is refused when confirmation runs are pooled in.
    def _confirm(scene, psnrs, steps):
        sw = _sweep([], steps=steps, wall_s=None)
        sw["protocol"]["repeats"] = len(psnrs)
        sw["rows"] = [{"scene": scene, "status": "ok", "psnr": p} for p in psnrs]
        return sw

    with pytest.raises(ValueError, match="wall_s"):
        compare(ctrl, var, equal_time=True,
                control_confirm=_confirm("ship", [29.0, 29.0], 30000),
                variant_confirm=_confirm("ship", [29.5, 29.5], 15000))


def test_equal_time_matches_capacity_val_reference_pairs():
    res_dir = ROOT / "bench" / "results"
    c30 = json.loads((res_dir / "capacity_val_30000_100k.json").read_text())
    v15 = json.loads((res_dir / "capacity_val_15000_300k.json").read_text())
    r = compare(c30, v15, equal_time=True)
    assert r["mean"] == pytest.approx(0.33, abs=0.01)
    assert r["ci95"][0] == pytest.approx(0.04, abs=0.01)
    assert r["ci95"][1] == pytest.approx(0.63, abs=0.01)
    assert r["worst"][0] == "drums"
    assert r["worst"][1] == pytest.approx(-0.01, abs=0.01)
    assert r["time"]["ratio"] < 1.0
    assert r["time"]["slower"] is False
    assert r["adopt"] is True

    c15 = json.loads((res_dir / "capacity_val_15000_100k.json").read_text())
    v7 = json.loads((res_dir / "capacity_val_7000_300k.json").read_text())
    r2 = compare(c15, v7, equal_time=True)
    assert r2["mean"] == pytest.approx(0.14, abs=0.01)
    assert r2["ci95"][0] == pytest.approx(-0.12, abs=0.01)
    assert r2["ci95"][1] == pytest.approx(0.40, abs=0.01)
    assert r2["time"]["ratio"] < 1.0
    assert r2["adopt"] is False


def test_equal_time_start_active_floor_matches_default_start_active():
    ctrl = _sweep(BASE, steps=1000, resolved=_res(1000, 1_000))
    var = _sweep([b + 0.5 for b in BASE], steps=500, resolved=_res(500, 4_000))
    assert ctrl["rows"][0]["resolved"]["start_active"] == 1000
    assert var["rows"][0]["resolved"]["start_active"] == 2000
    r = compare(ctrl, var, equal_time=True)
    assert r["adopt"] is True

    bad_ctrl = _sweep(BASE, steps=1000, resolved=_res(1000, 1_000, start_active=500))
    with pytest.raises(ValueError, match="start_active"):
        compare(bad_ctrl, var, equal_time=True)
