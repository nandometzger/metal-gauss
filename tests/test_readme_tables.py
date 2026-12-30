"""The README's quality-per-minute tables: which results they read, and how.

Pure Python, like bench/readme_tables.py itself: CI's CPU job runs that script
with pytest alone installed.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench import readme_tables as rt  # noqa: E402


def test_each_trainer_is_read_from_its_current_measurement():
    """metal-gauss from the current defaults (#76), LichtFeld from its dev-build
    sweep (#77), the rest from the December re-measure."""
    src = dict(rt.FRONT)
    assert src["metal-gauss"] == [("sweep8_sb", "metal-gauss")]
    assert src["LichtFeld (dev)"] == [("sweep8_lf", "lichtfeld")]
    assert src["spirula"] == [("sweep8_v2", "spirula")]
    assert all((rt.RESULTS / d).is_dir() for cols in src.values() for d, _ in cols)


def _write(root, scene, impl, rows):
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{scene}_{impl}.json").write_text(json.dumps(
        {"rows": [dict(ok=True, **r) for r in rows]}))


def test_a_rung_missing_a_scene_is_never_averaged(tmp_path):
    for sc in ("a", "b"):
        _write(tmp_path / "s", sc, "x", [{"iters": 500, "wall_s": 10, "psnr": 20},
                                        {"iters": 1000, "wall_s": 20, "psnr": 24}])
    _write(tmp_path / "s", "a", "x", [{"iters": 500, "wall_s": 10, "psnr": 20},
                                     {"iters": 1000, "wall_s": 20, "psnr": 24},
                                     {"iters": 7000, "wall_s": 90, "psnr": 30}])
    front = rt.mean_front([("s", "x")], root=tmp_path, scenes=["a", "b"])
    assert front == [(10, 20), (20, 24)]


def test_the_front_keeps_only_runs_that_beat_every_cheaper_run(tmp_path):
    _write(tmp_path / "s", "a", "x", [{"iters": 1000, "wall_s": 8, "psnr": 13},
                                     {"iters": 2000, "wall_s": 7, "psnr": 19},
                                     {"iters": 4000, "wall_s": 16, "psnr": 18}])
    assert rt.mean_front([("s", "x")], root=tmp_path, scenes=["a"]) == [(7, 19)]


def test_time_to_reach_interpolates_on_a_log_time_axis():
    front = [(10.0, 20.0), (40.0, 30.0)]
    t, exact = rt.time_to_reach(front, 25.0)
    assert math.isclose(t, 20.0) and exact          # halfway in log time
    assert rt.time_to_reach(front, 30.0) == (40.0, True)
    assert rt.time_to_reach(front, 30.1) == (None, True)
    # reached by the cheapest run measured: no sooner time is known
    assert rt.time_to_reach(front, 15.0) == (10.0, False)


def test_the_readme_shows_only_the_current_defaults():
    """The previous defaults are documented in docs/BENCHMARKS.md, not here."""
    head = rt.table_speed().splitlines()[0]
    assert head == "| to reach | " + " | ".join(c for c, _ in rt.FRONT) + " |"
    assert "defaults" not in rt.table_headline() + rt.table_speed()
    assert not hasattr(rt, "PREVIOUS")


def test_the_headline_is_computed_from_the_tables_it_summarises():
    """Its numbers are the speed table's ratio ranges and the budget table's
    winners, so it cannot drift from them."""
    h = rt.table_headline()
    fronts = {c: rt.mean_front(s) for c, s in rt.FRONT}
    mg = fronts["metal-gauss"]
    for col in ("spirula", "LichtFeld (dev)"):
        r = [rt.time_to_reach(fronts[col], q)[0] / rt.time_to_reach(mg, q)[0]
             for q in rt.SPEED_LEVELS
             if rt.time_to_reach(fronts[col], q)[0] and rt.time_to_reach(mg, q)[0]]
        assert f"{min(r):.1f}–{max(r):.1f}×" in h
    st = rt.budget_standing()
    ahead = [b for b, (k, *_) in st.items() if k == "ahead"]
    assert ahead == rt.BUDGETS[:len(ahead)]          # contiguous from the shortest
    assert f"from {rt._budget_label(ahead[0])} to {rt._budget_label(ahead[-1])}" in h
    for b, (kind, rival, mine, theirs) in st.items():
        if kind == "level":
            assert f"level with {rt.FULL_NAME.get(rival, rival)} at {rt._budget_label(b)}" in h
        if kind == "behind":
            assert f"Given {rt._budget_label(b)}, {rt.FULL_NAME.get(rival, rival)}" in h


def test_a_lead_inside_the_noise_floor_is_called_level(monkeypatch):
    vals = {b: [30.0, 29.0, None, 20.0, 20.0] for b in rt.BUDGETS}
    vals[15] = [33.1, 33.0, None, 20.0, 20.0]
    vals[30] = [33.1, 33.5, None, 20.0, 20.0]
    monkeypatch.setattr(rt, "budget_values", lambda: vals)
    st = rt.budget_standing()
    assert st[6][0] == "ahead" and st[15][:2] == ("level", "spirula")
    assert st[30][:2] == ("behind", "spirula")


def _per_scene(src, iters):
    d, impl = src
    out = {}
    for sc in rt.SCENES:
        v = [r["psnr"] for r in rt._ok_rows(rt.RESULTS / d, sc, impl) if r["iters"] == iters]
        if v:
            out[sc] = max(v)
    return out


def test_the_margin_table_is_current_metal_gauss_against_every_trainer():
    t = rt.table_margin()
    src = dict(rt.FRONT)
    mg, sp = _per_scene(src["metal-gauss"][0], 7000), _per_scene(src["spirula"][0], 7000)
    mean = sum(mg[s] - sp[s] for s in rt.SCENES) / 8
    assert f"| spirula-studio | 7,000 | {mean:+.2f} dB |" in t
    assert "| LichtFeld Studio (dev) | 500 |" in t


def test_the_ladder_lists_lichtfeld_and_the_current_metal_gauss_rungs():
    t = rt.table_pareto_scenes()
    assert "| LichtFeld Studio (dev) | 4,000 |" in t
    assert "| metal-gauss | 700 |" in t           # only the current defaults ran 700
    assert "| LichtFeld Studio (dev) | 7,000 |" not in t   # 3 of 8 scenes: never averaged


def test_who_dominates_whom_is_generated_from_the_ladder():
    counts = rt.dominance_counts()
    assert set(counts) == {"Brush", "spirula-studio", "LichtFeld Studio (dev)",
                           "msplat (both variants)"}
    block = rt.table_dominance()
    for label, (p, ps, n) in counts.items():
        assert f"**{p}/{n} · {ps}/{n}**" in block
    assert counts["msplat (both variants)"][2] == 2 * counts["Brush"][2]
    # the same counts close the ladder table, so the two cannot disagree
    assert all(f"**{p}/{n}** / **{ps}/{n}** of {k}" in rt.table_pareto_scenes()
               for k, (p, ps, n) in counts.items())


def test_the_timelapse_table_reads_the_recorded_frames():
    t = rt.table_timelapse()
    frames = json.loads((rt.RESULTS / "timelapse_frames.json").read_text())["frames"]
    mg = [f for f in frames if f["impl"] == "metal-gauss"]
    last = max(mg, key=lambda f: f["t"])
    assert f"{last['psnr']:.2f}" in t and f"{last['iters']:,}" in t
    first30 = min(f["t"] for f in mg if f["psnr"] >= 30)
    assert f"{first30:.0f} s" in t
    assert "LichtFeld Studio (dev)" in t
