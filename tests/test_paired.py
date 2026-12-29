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
