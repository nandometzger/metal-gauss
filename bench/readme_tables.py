"""Generate README tables from committed result JSONs.

Every headline number in the README has, at some point in this project, been
typed by hand. Three of them went stale without anyone noticing, and one
("materials is an unexplained outlier") survived two plan revisions after the
data that explained it had already been collected. Hand-typed numbers drift.

So the tables are generated. Each one lives between

    <!-- BEGIN:<name> -->  ...  <!-- END:<name> -->

markers in README.md and is rendered here from a JSON under bench/results/.
`--check` regenerates and diffs without writing; it exits non-zero if the
README disagrees with the data, which is what CI runs.

Adding a claim to the README means adding a renderer here. That is the point:
a number with no renderer has no provenance, and a number with no provenance
does not go in the README.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench" / "results"
README = ROOT / "README.md"

# Scene order is fixed so the table is stable across runs; alphabetical would
# reshuffle whenever a scene is added.
SCENES = ["chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship"]

# 3DGS as published, 30k iterations, for orientation only. Our column is a 7k
# protocol, so the honest reading of the gap is against the measured cost of
# the short protocol (lego, run at both), never against zero.
PUBLISHED_30K = {"chair": 35.8, "drums": 26.1, "ficus": 34.8, "hotdog": 37.7,
                 "lego": 35.8, "materials": 30.0, "mic": 35.4, "ship": 30.9}


def load(name: str) -> dict:
    p = RESULTS / name
    if not p.exists():
        raise SystemExit(f"MISSING RESULT: {p}\n"
                         f"  A README table cites data that is not committed.")
    d = json.loads(p.read_text())
    if d.get("provenance") == "incomplete":
        raise SystemExit(
            f"QUARANTINED: {p.name}\n"
            f"  This file has no `resolved` block, so it cannot say which\n"
            f"  settings produced its numbers. Two published tables were wrong\n"
            f"  for exactly that reason. Re-run it through bench/runner.py.")
    return d


def _rows_by_scene(d: dict) -> dict:
    """scene -> list of rows (a scene may be repeated for noise-floor work)."""
    out = {}
    for r in d.get("rows", d.get("scenes", [])):
        if r.get("psnr") is not None:
            out.setdefault(r["scene"], []).append(r)
    return out


def _fmt(x, nd=2, dash="—"):
    return dash if x is None else f"{x:.{nd}f}"


def table_nerf_synthetic(fn: str = "nerf_synthetic_7000_auto_v2.json") -> str:
    """Per-scene PSNR and wall-clock at the shipped defaults.

    The resolved budget is printed per row, not just in a caption. When a
    harness silently forced 300k on every scene, a per-row budget column would
    have shown it on the first line of the first table.
    """
    d = load(fn)
    by = _rows_by_scene(d)
    lines = ["| scene | PSNR | wall | splats | budget | 3DGS @30k | gap |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    psnrs, walls = [], []
    for sc in SCENES:
        rs = by.get(sc)
        if not rs:
            lines.append(f"| {sc} | — | — | — | — | — | — |")
            continue
        pm = sum(r["psnr"] for r in rs) / len(rs)
        wm = sum(r["wall_s"] for r in rs) / len(rs) / 60.0
        res = rs[0].get("resolved", {})
        n = rs[0].get("n_splats")
        rep = f" ×{len(rs)}" if len(rs) > 1 else ""
        pub = PUBLISHED_30K.get(sc)
        lines.append(f"| {sc}{rep} | {_fmt(pm)} | {_fmt(wm, 1)} min | "
                     f"{n:,} | {res.get('budget', '?'):,} | "
                     f"{_fmt(pub, 1)} | {_fmt(pub - pm, 1) if pub else '—'} |")
        psnrs.append(pm); walls.append(wm)
    if psnrs:
        pubs = [PUBLISHED_30K[k] for k in by if k in PUBLISHED_30K]
        mp = sum(pubs) / len(pubs) if pubs else None
        mm = sum(psnrs) / len(psnrs)
        lines.append(f"| **mean** | **{_fmt(mm)}** | "
                     f"**{_fmt(sum(walls), 1)} min total** | | | "
                     f"{_fmt(mp, 1)} | **{_fmt(mp - mm, 1) if mp else '—'}** |")
    env = (d.get("rows") or [{}])[0].get("env", {})
    p_ = d.get("protocol", {})
    lines += ["", f"*{p_.get('steps','?')} steps @ {p_.get('resolution','?')}px, "
                  f"official Blender train/test split, white background, "
                  f"budget `{p_.get('budget','?')}`, "
                  f"num_downscales `{p_.get('num_downscales','?')}`. "
                  f"Built from `{env.get('git','?')}`.*"]
    return "\n".join(lines)


SCENES_360 = ["bicycle", "flowers", "garden", "stump", "treehill",
              "room", "counter", "kitchen", "bonsai"]

# 3DGS as published (Kerbl et al. 2023, Table 5, per-scene Mip-NeRF 360 PSNR).
# The paper reports 7k as well as 30k, so here the 7k column IS our protocol --
# the one comparison in these docs that needs no short-protocol caveat.
PUBLISHED_360_7K = {"bicycle": 23.604, "flowers": 20.515, "garden": 26.245,
                    "stump": 25.709, "treehill": 22.085, "room": 28.139,
                    "counter": 26.705, "kitchen": 28.546, "bonsai": 28.850}
PUBLISHED_360_30K = {"bicycle": 25.246, "flowers": 21.520, "garden": 27.410,
                     "stump": 26.550, "treehill": 22.490, "room": 30.632,
                     "counter": 28.700, "kitchen": 30.317, "bonsai": 31.980}


def table_mipnerf360(fn: str = "mipnerf360_7000.json") -> str:
    """Per-scene PSNR on Mip-NeRF 360 against 3DGS at the same step count."""
    d = load(fn)
    by = _rows_by_scene(d)
    lines = ["| scene | PSNR | train wall | splats | 3DGS @7k | Δ vs 7k | 3DGS @30k |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    ours, pub7 = [], []
    for sc in SCENES_360:
        rs = by.get(sc)
        if not rs:
            lines.append(f"| {sc} | — | — | — | {_fmt(PUBLISHED_360_7K[sc])} | — | "
                         f"{_fmt(PUBLISHED_360_30K[sc])} |")
            continue
        pm = sum(r["psnr"] for r in rs) / len(rs)
        wm = sum(r["train_only_wall_s"] for r in rs) / len(rs) / 60.0
        p7 = PUBLISHED_360_7K[sc]
        lines.append(f"| {sc} | {_fmt(pm)} | {_fmt(wm, 1)} min | {rs[0]['n_splats']:,} | "
                     f"{_fmt(p7)} | {pm - p7:+.2f} | {_fmt(PUBLISHED_360_30K[sc])} |")
        ours.append(pm); pub7.append(p7)
    if ours:
        mo, m7 = sum(ours) / len(ours), sum(pub7) / len(pub7)
        lines.append(f"| **mean ({len(ours)})** | **{_fmt(mo)}** | | | {_fmt(m7)} | "
                     f"**{mo - m7:+.2f}** | |")
    env = (d.get("rows") or [{}])[0].get("env", {})
    p_ = d.get("protocol", {})
    note = f" {p_['note']}" if p_.get("note") else ""
    lines += ["", f"*{p_.get('steps', '?')} steps, budget `{p_.get('budget', '?')}`, "
                  f"outdoor scenes on `images_4` and indoor on `images_2`, every 8th image "
                  f"held out (3DGS's protocol), selective Adam "
                  f"`{p_.get('selective_adam', '?')}`. 3DGS columns: Kerbl et al. 2023, "
                  f"Table 5. Built from `{env.get('git', '?')}`.{note}*"]
    return "\n".join(lines)


def table_pareto(fn: str = "pareto_all.json") -> str:
    d = load(fn)
    rows = [r for r in d["rows"] if r.get("ok") and r.get("psnr") is not None]
    rows.sort(key=lambda r: r["wall_s"])
    var = d.get("msplat_variant", "?")
    lines = ["| implementation | iters | wall | PSNR | splats |",
             "|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['impl']} | {r['iters']:,} | {r['wall_s']/60:.2f} min | "
                     f"{r['psnr']:.2f} | {r.get('n_splats') or 0:,} |")
    lines += ["", f"*One evaluator (`bench/compare/score_ply.py`) on the official "
                  f"200-view test split, identical random init, strictly "
                  f"sequential. msplat variant: **{var}**.*"]
    return "\n".join(lines)


# Where each trainer's 8-scene ladder lives: metal-gauss at its current
# defaults (#76), LichtFeld at its dev build (#77), the other three from the
# December re-measure (#75). One machine, measured 27-29 December 2026.
FRONT = [("metal-gauss", [("sweep8_sb", "metal-gauss")]),
         ("spirula", [("sweep8_v2", "spirula")]),
         ("LichtFeld (dev)", [("sweep8_lf", "lichtfeld")]),
         ("msplat", [("sweep8_v2", "msplat-stock"), ("sweep8_v2", "msplat-scaled")]),
         ("Brush", [("sweep8_v2", "brush")])]


def _ok_rows(root: Path, scene: str, impl: str) -> list:
    f = root / f"{scene}_{impl}.json"
    if not f.exists():
        return []
    return [r for r in json.loads(f.read_text())["rows"]
            if r.get("ok") and r.get("psnr") is not None]


def mean_front(sources, root: Path = RESULTS, scenes=SCENES) -> list:
    """(mean wall_s, mean PSNR) of every step count measured on ALL scenes,
    from any of `sources`, keeping only runs that beat every cheaper run: the
    best-by-budget line the README's figure draws."""
    pts = []
    for d, impl in sources:
        by = {}
        for sc in scenes:
            for r in _ok_rows(root / d, sc, impl):
                by.setdefault(r["iters"], {})[sc] = r
        for per in by.values():
            if len(per) == len(scenes):          # never average a partial set
                pts.append((sum(r["wall_s"] for r in per.values()) / len(scenes),
                            sum(r["psnr"] for r in per.values()) / len(scenes)))
    front, best = [], -math.inf
    for t, q in sorted(pts):
        if q > best:
            front.append((t, q))
            best = q
    return front


def time_to_reach(front: list, q: float) -> tuple:
    """(seconds to reach PSNR q along `front`, exact). Between two measured runs
    the time is interpolated on a log axis, as the figure's lines are drawn.
    exact is False when the cheapest run measured already beats q, so the true
    time is at most that; (None, True) when no run reached q."""
    if not front:
        return None, True
    if q < front[0][1]:
        return front[0][0], False
    if q == front[0][1]:
        return front[0][0], True
    for (ta, qa), (tb, qb) in zip(front, front[1:]):
        if qa < q <= qb:
            return ta * (tb / ta) ** ((q - qa) / (qb - qa)), True
    return None, True


SPEED_LEVELS = (26, 28, 30, 31, 32, 33)
BUDGETS = [0.5, 1, 3, 6, 15, 30]
FULL_NAME = {"spirula": "spirula-studio", "LichtFeld (dev)": "LichtFeld Studio (dev)"}


def _budget_label(b: float) -> str:
    return f"{b:g} min" if b >= 1 else f"{b * 60:g} s"


def budget_values() -> dict:
    """{budget in minutes: [8-scene mean of each scene's best run within it, per
    FRONT column, None where a scene has nothing that fast]}."""
    out = {}
    for b in BUDGETS:
        vals = []
        for _, srcs in FRONT:
            per = []
            for sc in SCENES:
                cand = [r["psnr"] for d, impl in srcs for r in _ok_rows(RESULTS / d, sc, impl)
                        if r["wall_s"] <= b * 60]
                if cand:
                    per.append(max(cand))
            vals.append(sum(per) / len(per) if len(per) == len(SCENES) else None)
        out[b] = vals
    return out


# A lead smaller than this is "level": it is under the per-scene run-to-run
# noise of either trainer (metal-gauss 0.22 dB; spirula 0.15-1.27, see
# NEGATIVE_RESULTS.md), so one run per cell cannot order the two.
LEVEL_DB = 0.3


def budget_standing() -> dict:
    """{budget: (kind, rival column, metal-gauss value, rival value)} against
    the best other trainer in the budget table: "ahead" by LEVEL_DB or more,
    "level" within it either way, else "behind"."""
    names = [c for c, _ in FRONT]
    out = {}
    for b, v in budget_values().items():
        theirs, rival = max((v[k], names[k]) for k in range(1, len(v)) if v[k] is not None)
        mine = v[0]
        if mine is None or mine - theirs <= -LEVEL_DB:
            kind = "behind"
        else:
            kind = "ahead" if mine - theirs >= LEVEL_DB else "level"
        out[b] = (kind, rival, mine, theirs)
    return out


def _standing_text(subject: str, level: str = "level with") -> str:
    """'<subject> every budget from A to B**, level with X at C (...). Given D,
    X is ahead: ...' -- the budget table in words, bold on the claim."""
    st = budget_standing()
    ahead = [b for b in BUDGETS if st[b][0] == "ahead"]
    if not ahead or ahead != BUDGETS[:len(ahead)]:
        return (f"{subject} {len(ahead)} of the {len(BUDGETS)} budgets** in the budget "
                f"table, mean over the 8 NeRF-synthetic scenes.")
    txt = (f"{subject} every budget from {_budget_label(ahead[0])} to "
           f"{_budget_label(ahead[-1])}**")
    rest = BUDGETS[len(ahead):]
    for b in (b for b in rest if st[b][0] == "level"):
        _, rival, mine, theirs = st[b]
        txt += (f", and {level} {FULL_NAME.get(rival, rival)} at {_budget_label(b)} "
                f"({mine:.1f} against {theirs:.1f} dB, inside run-to-run noise)")
    txt += "."
    for b in rest:
        kind, rival, mine, theirs = st[b]
        if kind == "behind":
            txt += (f" Given {_budget_label(b)}, {FULL_NAME.get(rival, rival)} is ahead: "
                    f"{theirs:.1f} dB against {mine:.1f}.")
    return txt


def table_headline() -> str:
    """The two claims the README leads with, computed from the same results as
    the budget and speed tables, so CI catches them going stale."""
    lines = ["- " + _standing_text("**Best quality at")]
    mg = mean_front(FRONT[0][1])

    def ratios(src):
        f = mean_front(src)
        r = [time_to_reach(f, q)[0] / time_to_reach(mg, q)[0] for q in SPEED_LEVELS
             if time_to_reach(f, q)[0] and time_to_reach(mg, q)[0]]
        return f"{min(r):.1f}–{max(r):.1f}×" if min(r) != max(r) else f"{r[0]:.1f}×"

    src = dict(FRONT)
    lines.append(f"- **The same quality sooner:** it reaches each quality level in the speed "
                 f"table {ratios(src['spirula'])} sooner than spirula-studio and "
                 f"{ratios(src['LichtFeld (dev)'])} sooner than LichtFeld Studio's dev build.")
    return "\n".join(lines)


MARGIN_RUNGS = (500, 4000, 7000, 15000)


def _best_at(scene: str, srcs, iters: int):
    vals = [r["psnr"] for d, impl in srcs for r in _ok_rows(RESULTS / d, scene, impl)
            if r["iters"] == iters]
    return max(vals) if vals else None


def margin_rows() -> list:
    """Paired per-scene margin, current metal-gauss minus each other trainer,
    at each of MARGIN_RUNGS that both ran on all 8 scenes.

    Paired is the point. Each implementation ran the SAME eight scenes, so the
    right uncertainty is the spread of the per-scene difference, not the spread
    of either mean. Scene difficulty dominates the latter (SD 2.4-5.4 dB) and
    would make every series overlap, implying no difference where there is a
    large one.

    95% CI is Student-t with 7 degrees of freedom (t = 2.365). msplat takes its
    better variant per scene. Read by the forest plot too (plot_margin.py).
    """
    mine = FRONT[0][1]
    rows = []
    for col, srcs in FRONT[1:]:
        for n in MARGIN_RUNGS:
            d = []
            for sc in SCENES:
                a, b = _best_at(sc, mine, n), _best_at(sc, srcs, n)
                if a is not None and b is not None:
                    d.append(a - b)
            if len(d) != len(SCENES):
                continue
            m = sum(d) / len(d)
            sem = (sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d)) ** 0.5
            rows.append({"column": col, "label": FULL_NAME.get(col, col), "n": n, "m": m,
                         "lo": m - 2.365 * sem, "hi": m + 2.365 * sem,
                         "won": sum(1 for x in d if x > 0)})
    return rows


def table_margin() -> str:
    out = ["| vs | iters | mean Δ | 95% CI | scenes won |", "|---|---:|---:|---|---:|"]
    for r in margin_rows():
        ci = f"[{r['lo']:+.2f}, {r['hi']:+.2f}]"
        if r["lo"] <= 0 <= r["hi"]:
            ci = f"**{ci}** — includes 0"
        out.append(f"| {r['label']} | {r['n']:,} | {r['m']:+.2f} dB | {ci} | {r['won']}/8 |")
    out += ["", "*Current metal-gauss defaults minus each trainer at the same step count, "
                "per scene across all 8 scenes, 95% CI from Student-t (df 7); msplat takes "
                "its better variant per scene. A CI containing zero means the quality margin "
                "at that point is not resolved by 8 scenes, whatever the mean says. Equal "
                "steps are not equal time: see the budget table for that.*"]
    return "\n".join(out)


def _fmt_t(t: float) -> str:
    return f"{t:.0f} s" if t < 60 else f"{t / 60:.1f} min"


def table_speed() -> str:
    """How long each trainer takes to reach a quality level: the budget table
    read the other way. metal-gauss's previous defaults are compared in
    docs/BENCHMARKS.md (short-budget defaults), not here."""
    cols = FRONT
    fronts = [mean_front(src) for _, src in cols]
    out = ["| to reach | " + " | ".join(c for c, _ in cols) + " |",
           "|---|" + "---:|" * len(cols)]
    for q in SPEED_LEVELS:
        got = [time_to_reach(f, q) for f in fronts]
        mg = got[0][0]
        fastest = min((t for t, _ in got if t is not None), default=None)
        cells = []
        for k, (t, exact) in enumerate(got):
            if t is None:
                cells.append("—")
                continue
            c = ("" if exact else "≤ ") + _fmt_t(t)
            if t == fastest:
                c = f"**{c}**"
            if k and mg is not None:
                c += f" ({t / mg:.1f}×)"
            cells.append(c)
        out.append(f"| {q} dB | " + " | ".join(cells) + " |")
    out += ["", "*Time to reach each 8-scene-mean PSNR, read off the lines in the figure "
                "below: between two measured runs, interpolated on a log-time axis. In "
                "brackets, how many times as long as metal-gauss takes. Em dash: no run "
                "measured reaches it (metal-gauss's longest, 15,000 steps, reaches "
                f"{fronts[0][-1][1]:.1f} dB).*"]
    return "\n".join(out)


def table_budget() -> str:
    """Best 8-scene-mean PSNR reachable inside a given wall-clock budget.

    The full ladder (table_pareto_scenes) is 30 interleaved rows, which is
    correct but does not answer the question the section asks -- "given N
    minutes, what is the best reconstruction I can get?" This answers it
    directly: for each budget, the best each implementation manages without
    exceeding it, taking msplat's better variant at each point.
    """
    cols = FRONT
    out = ["| you have | " + " | ".join(c for c, _ in cols) + " |",
           "|---|" + "---:|" * len(cols)]
    for b, vals in budget_values().items():
        cells = []
        best_val = max([v for v in vals if v is not None], default=None)
        for v in vals:
            cells.append("—" if v is None
                         else (f"**{v:.1f}**" if v == best_val else f"{v:.1f}"))
        label = f"{b:g} min" if b >= 1 else f"{b*60:g} s"
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    out += ["", "*Best 8-scene-mean PSNR reachable without exceeding each budget; "
                "msplat takes its better variant at each point. LichtFeld (dev) is a "
                "development snapshot of LichtFeld Studio, not a release. Em dash means the "
                "implementation produces nothing within that budget on all 8 scenes. "
                "Full per-rung ladder in [docs/BENCHMARKS.md]"
                "(https://github.com/nandometzger/metal-gauss/blob/main/"
                "docs/BENCHMARKS.md).*"]
    return "\n".join(out)


def _best_per_scene(root, scenes, impls, seconds):
    """The best PSNR each scene reaches in `seconds`, None where nothing finished."""
    import json as _json
    per = []
    for sc in scenes:
        cand = []
        for i in impls:
            f = root / f"{sc}_{i}.json"
            if f.exists():
                cand += [r["psnr"] for r in _json.loads(f.read_text())["rows"]
                         if r.get("ok") and r.get("psnr") is not None and r["wall_s"] <= seconds]
        per.append(max(cand) if cand else None)
    return per


def _mean_or_none(per):
    return None if None in per else sum(per) / len(per)


def table_fastend(fn: str = "fastend8", was: str = "sweep8") -> str:
    """The short budgets, re-measured for metal-gauss and msplat on one day (#67).

    Only the rungs that can finish inside a minute were re-run, so this covers
    budgets up to 1 min and nothing longer. Next to each number is what the
    sweep behind the README's budget table gave for the same budget: its
    metal-gauss rows are from 2026-09-05, its msplat rows from August.
    """
    import json as _json
    root, old = RESULTS / fn, RESULTS / was
    scenes = ["lego", "drums", "ficus", "chair", "hotdog", "materials", "mic", "ship"]
    mg, ms = ["metal-gauss"], ["msplat-stock", "msplat-scaled"]
    fmt = lambda v: "—" if v is None else f"{v:.1f}"
    out = ["| you have | metal-gauss | msplat | margin | scenes metal-gauss wins |",
           "|---|---:|---:|---:|---:|"]
    for b in (15, 30, 45, 60):
        a, m = _best_per_scene(root, scenes, mg, b), _best_per_scene(root, scenes, ms, b)
        a0, m0 = (_mean_or_none(_best_per_scene(old, scenes, i, b)) for i in (mg, ms))
        won = sum(1 for x, y in zip(a, m) if x is not None and (y is None or x > y))
        am, mm = _mean_or_none(a), _mean_or_none(m)
        margin = "—" if None in (am, mm) else f"{am - mm:+.1f} dB"
        label = f"{b} s" if b < 60 else "1 min"
        out.append(f"| {label} | {fmt(am)} ({fmt(a0)}) | {fmt(mm)} ({fmt(m0)}) | {margin} | {won}/8 |")
    stamps = [_json.loads(f.read_text()).get("machine") or {}
              for sc in scenes for f in sorted(root.glob(f"{sc}_*.json"))]
    where = sorted({f"{e.get('chip') or '?'} ({e.get('model') or '?'}, {e.get('memory_gb') or '?'} GB), "
                    f"macOS {(e.get('platform') or '?-?').split('-')[1]}, torch {e.get('torch') or '?'}"
                    for e in stamps})
    builds = sorted({r["build"]["version"] for sc in scenes for f in sorted(root.glob(f"{sc}_*.json"))
                     for r in _json.loads(f.read_text())["rows"] if r.get("build")})
    out += ["", f"*Best 8-scene-mean PSNR within each budget, msplat taking its better variant; "
                f"the older sweep's number for the same budget in brackets (metal-gauss measured "
                f"2026-09-05, msplat in August). Every metal-gauss and "
                f"msplat rung that can finish inside a minute, re-run on one machine on one "
                f"day: {'; '.join(where)}; msplat {', '.join(builds) or '?'}. "
                f"From `bench/results/{fn}/`.*"]
    return "\n".join(out)


LINKS = {"spirula-studio": "https://github.com/harry7557558/spirula-studio",
         "LichtFeld Studio (dev)": "https://github.com/MrNeRF/LichtFeld-Studio",
         "Brush": "https://github.com/ArthurBrussee/brush",
         "msplat (both variants)": "https://github.com/rayanht/msplat"}


def _ladder_series():
    """(label, sweep, impl) per line of the 8-scene ladder: msplat's two
    variants separately, as the figure draws them."""
    out = []
    for col, srcs in FRONT:
        for d, impl in srcs:
            label = FULL_NAME.get(col, col)
            if impl.startswith("msplat-"):
                label = f"msplat ({impl.split('-', 1)[1]})"
            out.append((label, d, impl))
    return out


def dominance_counts() -> dict:
    """{trainer: (dominated on PSNR, dominated on PSNR and SSIM, points)}: how
    many of its measured runs some current metal-gauss run on the same scene
    beats on wall-clock and PSNR (and SSIM), never worse on either, better on
    one. Every scene's every run counts, partial rungs included.

    Both counts are reported. Adding an axis can only make domination
    harder, so quoting the PSNR-only figure alone would overstate it.
    """
    md, mi = FRONT[0][1][0]

    def dom(scene, d, impl, two_metric):
        mine = _ok_rows(RESULTS / md, scene, mi)
        theirs = _ok_rows(RESULTS / d, scene, impl)
        n = sum(1 for p in theirs
                if any(m["wall_s"] <= p["wall_s"] and m["psnr"] >= p["psnr"]
                       and (not two_metric or m["ssim"] >= p["ssim"])
                       and (m["wall_s"] < p["wall_s"] or m["psnr"] > p["psnr"])
                       for m in mine))
        return n, len(theirs)

    out = {}
    for col, srcs in FRONT[1:]:
        label = "msplat (both variants)" if col == "msplat" else FULL_NAME.get(col, col)
        p = ps = n = 0
        for sc in SCENES:
            for d, impl in srcs:
                a, k = dom(sc, d, impl, False)
                b, _ = dom(sc, d, impl, True)
                p, ps, n = p + a, ps + b, n + k
        out[label] = (p, ps, n)
    return out


def table_dominance() -> str:
    """The opening claim of docs/BENCHMARKS.md, from the same runs as the ladder."""
    parts = ", ".join(f"[{k}]({LINKS[k]}) **{p}/{n} · {ps}/{n}**"
                      for k, (p, ps, n) in dominance_counts().items())
    line = ("Runs of each trainer that a run of metal-gauss at its current defaults "
            "dominates (faster **and** better on the same scene), on PSNR / on PSNR and "
            f"SSIM: {parts}.")
    lead_line = _standing_text("**metal-gauss has the best 8-scene mean at",
                               level="is level with")
    return line + "\n\n" + lead_line


def table_pareto_scenes() -> str:
    """The competitor front averaged over all 8 NeRF-synthetic scenes.

    This replaces a lego-only front. A single scene cannot separate an
    implementation's behaviour from one scene's quirks, and that is exactly what
    made a lego-only front look like a statement about a method.

    msplat's two variants are listed separately rather than merged into a best-of.
    They are genuinely different operating points -- stock stays at quarter
    resolution far longer, so it is 3-6x faster and much weaker -- and collapsing
    them would hide the only region either of them wins.
    """
    out = ["| implementation | iters | wall (8-scene mean) | PSNR | SSIM |",
           "|---|---:|---:|---:|---:|"]
    body = []
    for label, d, impl in _ladder_series():
        by = {}
        for sc in SCENES:
            for r in _ok_rows(RESULTS / d, sc, impl):
                if r.get("ssim") is not None:
                    by.setdefault(r["iters"], []).append(r)
        for n, rs in by.items():
            if len(rs) < len(SCENES):
                continue          # never average a partial set across scenes
            body.append((sum(r["wall_s"] for r in rs) / len(rs), label, n,
                         sum(r["psnr"] for r in rs) / len(rs),
                         sum(r["ssim"] for r in rs) / len(rs)))
    for w, label, n, q, m in sorted(body):
        out.append(f"| {label} | {n:,} | {w/60:.2f} min | {q:.2f} | {m:.4f} |")
    out += ["", "*All 8 NeRF-synthetic scenes, official 200-view test split, one "
                "evaluator, identical seed point cloud per scene, strictly "
                "sequential. metal-gauss at its current defaults dominates (faster **and** "
                "better on PSNR / on PSNR **and** SSIM): "
            + ", ".join(f"**{p}/{n}** / **{ps}/{n}** of {k}"
                        for k, (p, ps, n) in dominance_counts().items())
            + ". LichtFeld's 7,000- and 15,000-step runs stopped after 3 scenes "
              "and are not averaged, but are counted. Single runs per cell; noise "
              "floors differ per implementation AND per scene (see "
              "NEGATIVE_RESULTS.md): metal-gauss 0.22 dB, Brush 0.74, msplat up to "
              "3.35 -- msplat's counts are indicative only. spirula's (0.15-1.27) "
              "was measured before its background fix and LichtFeld's not at all.*"]
    return "\n".join(out)


TIMELAPSE_LANES = [("metal-gauss", "metal-gauss"), ("spirula", "spirula-studio"),
                   ("lichtfeld", "LichtFeld Studio (dev)"), ("msplat", "msplat"),
                   ("brush", "Brush")]


def table_timelapse(fn: str = "timelapse_frames.json") -> str:
    """The numbers behind the timelapse GIF: each lane's runs on lego, read
    from the frames the GIF was rendered from."""
    frames = json.loads((RESULTS / fn).read_text())["frames"]
    levels = (25, 30, 33, 35)
    lanes = []
    for key, label in TIMELAPSE_LANES:
        fs = sorted((f for f in frames if f["impl"] == key), key=lambda f: f["t"])
        if not fs:
            continue
        first = [min((f["t"] for f in fs if f["psnr"] >= q), default=None) for q in levels]
        lanes.append((label, fs[-1], max(f["psnr"] for f in fs), first))
    best_final = max(l[1]["psnr"] for l in lanes)
    best_peak = max(l[2] for l in lanes)
    fastest = [min((l[3][k] for l in lanes if l[3][k] is not None), default=None)
               for k in range(len(levels))]

    def b(txt, on):
        return f"**{txt}**" if on else txt

    out = ["| | longest run | its PSNR | best PSNR | "
           + " | ".join(f"first {q} dB" for q in levels) + " |",
           "|---|---:|---:|---:|" + "---:|" * len(levels)]
    for label, last, peak, first in lanes:
        cells = [f"{last['iters']:,} it, {last['t']:.0f} s",
                 b(f"{last['psnr']:.2f}", last["psnr"] == best_final),
                 b(f"{peak:.2f}", peak == best_peak)]
        cells += ["—" if t is None else b(f"{t:.0f} s", t == fastest[k])
                  for k, t in enumerate(first)]
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    out += ["", "*lego, PSNR over 20 held-out views at 800 px. Every frame of a lane is a "
                "separate run, timed from launch to exit; \"first 30 dB\" is when the "
                "first run to reach 30 dB finished, so it is only as fine as the lane's "
                "step counts. Best PSNR differs from the longest run's where a trainer "
                "got worse with more steps.*"]
    return "\n".join(out)


def table_spirula(fn: str = "pareto_lego_spirula.json") -> str:
    """spirula-studio against our front on lego, on all three metrics.

    Reported as domination rather than a bare ladder, because spirula runs its
    shipped 1M-splat cap while we run 100k: matched ITERATIONS would say
    nothing, and final quality alone would hide that it takes five times as long.

    Both counts are printed on purpose. On PSNR alone we dominate every point.
    On PSNR+SSIM+LPIPS together we do not: at its longest run spirula wins SSIM
    and wins LPIPS clearly, losing only PSNR. Quoting the PSNR-only figure as
    "dominated at 6/6" would be the same single-metric shortcut this repo
    refuses everywhere else, and Brush's 18/18 is a three-metric claim.
    """
    d = load(fn)
    ours = [r for r in load("pareto_lego_metrics.json")["rows"]
            if r.get("impl") == "metal-gauss" and r.get("psnr") is not None]
    rows = sorted([r for r in d["rows"] if r.get("ok") and r.get("psnr") is not None],
                  key=lambda r: r["wall_s"])
    lines = ["| iters | wall | PSNR | SSIM | LPIPS | beaten on all three by |",
             "|---:|---:|---:|---:|---:|---|"]
    dom3 = dom1 = 0
    for r in rows:
        w = r["wall_s"]
        win3 = [o for o in ours if o["wall_s"] <= w and o["psnr"] >= r["psnr"]
                and o["ssim"] >= r["ssim"] and o["lpips"] <= r["lpips"]
                and (o["wall_s"] < w or o["psnr"] > r["psnr"])]
        dom1 += any(o["wall_s"] <= w and o["psnr"] >= r["psnr"]
                    and (o["wall_s"] < w or o["psnr"] > r["psnr"]) for o in ours)
        b = min(win3, key=lambda o: o["wall_s"]) if win3 else None
        dom3 += bool(b)
        cell = (f"{b['iters']:,} it — {b['wall_s']/60:.2f} min"
                if b else "**holds the front**")
        lines.append(f"| {r['iters']:,} | {w/60:.2f} min | {r['psnr']:.2f} | "
                     f"{r['ssim']:.4f} | {r['lpips']:.4f} | {cell} |")
    n = len(rows)
    lines += ["", f"*spirula-studio {d.get('spirula_version','?')}, `{d.get('preset','?')}` preset, "
                  f"shipped defaults (1M splat cap), same seed point cloud, one evaluator on the "
                  f"official 200-view test split. **Trained on a black background against "
                  f"images composited over white. The same mistake cost the December build "
                  f"3.3-13.5 dB per scene at 15,000 steps (see below). These numbers understate it and are kept only as the record of "
                  f"what was published.** Dominated at **{dom1}/{n}** on PSNR, "
                  f"**{dom3}/{n}** on PSNR+SSIM+LPIPS.*"]
    return "\n".join(lines)


def table_raster(fn: str = "stages_latest.json") -> str:
    """Forward and forward+backward raster cost, from bench/quick.py stages."""
    d = load(fn)
    rows = d.get("data", d if isinstance(d, list) else [])
    lines = ["| gaussians | resolution | forward | forward + backward |",
             "|---|---|---:|---:|"]
    for r in sorted(rows, key=lambda r: (r["gaussians"], r["res"])):
        lines.append(f"| {r['gaussians']:,} | {r['res']} | "
                     f"{r['fwd_ms']:.1f} ms | **{r['fwd_bwd_ms']:.1f} ms** |")
    env = d.get("env", {})
    lines += ["", f"*tile 16, after a 2 s sustained-load clock ramp. "
                  f"Built from `{env.get('git', '?')}`.*"]
    return "\n".join(lines)


def table_step_profile(fn: str = "step_profile_600000_270.json") -> str:
    """Per-phase cost of one training step."""
    d = load(fn)
    med, total = dict(d["median_ms"]), d["total_ms"]
    # Profiles from before relocation was timed have no such block, and say nothing.
    rel, note = d.get("relocation"), ""
    if rel and rel["amortized_ms"] is not None:
        med["relocation"] = rel["amortized_ms"]
        total += rel["amortized_ms"]
        note = (f" `relocation` is the mean of {rel['firings']} scheduled firings over "
                f"its {rel['period']}-step period; the other rows are medians.")
    elif rel:
        note = " Relocation was not measured and is not in the total."
    lines = ["| phase | ms | share |", "|---|---:|---:|"]
    for k, v in sorted(med.items(), key=lambda kv: -kv[1]):
        lines.append(f"| {k} | {v:.1f} | {100 * v / total:.0f} % |")
    lines.append(f"| **total** | **{total:.1f}** | 283 ms when this work started |")
    env = d.get("env", {})
    lines += ["", f"*{d.get('budget', '?'):,} gaussians @ {d.get('W','?')}×"
                  f"{d.get('H','?')}"
                  + (f", {d['scene'].split('/')[-1]}" if d.get('scene') else "")
                  + f". Phases separated by `mps.synchronize()`, so "
                  f"the total is an upper bound: compare phases with it, do not "
                  f"predict wall-clock. **`backward` is the whole autograd pass** "
                  f"— raster, projection/SH and loss backward together — not the "
                  f"raster backward alone.{note} Built from `{env.get('git', '?')}`.*"]
    return "\n".join(lines)


def table_calibration(fn: str = "lego_30k_v2.json",
                      score_fn: str = "lego_30k_v2.score.json") -> str:
    """lego at 30k against published numbers for the algorithm we implement.

    A private scene has no ground truth to be below, so a systematic deficit
    there is invisible. This is the one number that can catch it.
    """
    run, sc = load(fn), load(score_fn)
    ours, res, env = sc["psnr"], run["resolved"], run["env"]
    rows = [("3DGS-MCMC (paper, random init)", 36.01, False),
            ("**metal-gauss**", ours, True),
            ("3DGS baseline (paper, random init)", 35.84, False)]
    rows.sort(key=lambda r: -r[1])
    lines = ["| lego, 30 k steps | PSNR |", "|---|---:|"]
    for name, v, mine in rows:
        lines.append(f"| {name} | {'**' if mine else ''}{v:.2f}{'**' if mine else ''} |")
    lines += ["", f"*{res['budget']:,} splats, {run['metrics']['wall_s'] / 60:.1f} min, "
                  f"scored by `score_ply.py` over {sc['views']} official test views. "
                  f"Built from `{env.get('git', '?')}`.*"]
    return "\n".join(lines)


# Which file each table lives in. The README was split for public release:
# it is a landing page, and the full tables moved to docs/ rather than being
# deleted. A table's marker and its generator have to agree on the file, or
# --check silently passes by finding nothing to compare.
TARGETS = {
    # The lego-only ladder moved to the detailed doc when the headline became
    # the 8-scene aggregate: one scene is an example, not a claim about a method.
    "pareto": "docs/BENCHMARKS.md",
    "nerf-synthetic": "docs/BENCHMARKS.md",
    "mipnerf360": "docs/BENCHMARKS.md",
    "raster": "docs/BENCHMARKS.md",
    "step-profile": "docs/BENCHMARKS.md",
    "calibration": "docs/BENCHMARKS.md",
    "spirula": "docs/BENCHMARKS.md",
    "pareto-scenes": "docs/BENCHMARKS.md",
    "budget": "README.md",
    "speed": "README.md",
    "headline": "README.md",
    "fastend": "docs/BENCHMARKS.md",
    "dominance": "docs/BENCHMARKS.md",
    "timelapse": "docs/BENCHMARKS.md",
    # The forest plot and the exact CIs both live in the detailed doc.
    "margin": "docs/BENCHMARKS.md",
}

TABLES = {
    "fastend": table_fastend,
    "nerf-synthetic": table_nerf_synthetic,
    "mipnerf360": table_mipnerf360,
    "pareto": table_pareto,
    "raster": table_raster,
    "step-profile": table_step_profile,
    "calibration": table_calibration,
    "spirula": table_spirula,
    "pareto-scenes": table_pareto_scenes,
    "budget": table_budget,
    "speed": table_speed,
    "headline": table_headline,
    "dominance": table_dominance,
    "timelapse": table_timelapse,
    "margin": table_margin,
}


def splice(text: str, name: str, body: str) -> str:
    b, e = f"<!-- BEGIN:{name} -->", f"<!-- END:{name} -->"
    pat = re.compile(re.escape(b) + r".*?" + re.escape(e), re.S)
    if not pat.search(text):
        raise SystemExit(f"README has no {b} ... {e} block")
    return pat.sub(lambda _: f"{b}\n{body}\n{e}", text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="diff only; non-zero exit if a target file is stale")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()

    names = a.only or list(TABLES)
    stale = []
    for n in names:
        if n not in TABLES:
            raise SystemExit(f"unknown table {n!r}; known: {', '.join(TABLES)}")
        target = ROOT / TARGETS.get(n, "README.md")
        if not target.exists():
            raise SystemExit(f"{n}: target {target} does not exist")
        text = target.read_text()
        new = splice(text, n, TABLES[n]())
        if a.check:
            if new != text:
                stale.append((n, target, text, new))
        else:
            target.write_text(new)

    if a.check:
        if stale:
            import difflib
            for n, target, text, new in stale:
                print(f"STALE: {n} in {target.relative_to(ROOT)}")
                sys.stdout.writelines(difflib.unified_diff(
                    text.splitlines(True), new.splitlines(True),
                    str(target), "regenerated", n=2))
            raise SystemExit(1)
        print(f"tables match their JSONs ({', '.join(names)})")
        return
    print(f"regenerated: {', '.join(names)}")


if __name__ == "__main__":
    main()
