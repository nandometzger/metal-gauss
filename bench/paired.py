"""Compare a variant sweep with its control, scene by scene.

    python bench/paired.py CONTROL.json VARIANT.json [VARIANT.json ...]

Both are bench/nerf_synthetic_sweep.py outputs run at the same seed. The
comparison is paired: each scene's variant PSNR minus its control PSNR, then
the mean of those deltas and a Student-t 95% interval over scenes. The
adoption rule (docs/superpowers/specs/2026-12-29-short-budget-design.md) is
that interval excluding zero AND no scene losing more than 0.3 dB.

Identical runs move a scene by up to 0.37 dB (1000 steps; the Metal kernels
are not bit-deterministic), so a scene below the bar in a variant whose
interval passes is confirmed before it blocks: run that scene three more
times on both sides (`nerf_synthetic_sweep.py --scenes SCENE --repeats 3`) and
pass those sweeps with --confirm; the rule then judges the mean of all runs.

    python bench/paired.py CONTROL.json VARIANT.json --confirm CTRL_RE.json VAR_RE.json

Two sweeps that did not run the same protocol, or did not finish the same
scenes, are refused by name. Averaging over different scene sets, or across
splits, is how a comparison comes out confidently wrong.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

WORST_ALLOWED_DB = -0.3
# Trainer settings that change what a run writes or shows, never what it
# computes: the arms may differ on them. A superset of the trainer's
# RESUME_MAY_DIFFER (kept here so this tool does not import torch).
OUTPUT_ONLY = frozenset({
    "out", "report", "export", "export_every", "eval_every",
    "viewer", "viewer_host", "viewer_port", "viewer_budget",
    "checkpoint", "checkpoint_every", "resume",
})
# Passed through --set, these still define the pair, so both arms must agree.
PAIR_DEFINING = ("seed", "steps", "max_resolution", "heldout_split", "blender", "eval_every")
# Two-sided 95% Student-t critical values by degrees of freedom.
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160,
        14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
        20: 2.086}


def _per_scene(sweep: dict) -> dict[str, float]:
    by = {}
    for r in sweep["rows"]:
        if r.get("status") == "ok":
            by.setdefault(r["scene"], []).append(r["psnr"])
    return {k: sum(v) / len(v) for k, v in by.items()}


def _all_scenes(sweep: dict) -> set[str]:
    return {r["scene"] for r in sweep["rows"]}


def _same_protocol(a: dict, b: dict, ignore: set, what: str) -> None:
    for key in sorted((set(a) | set(b)) - ignore):
        if a.get(key) != b.get(key):
            raise ValueError(f"protocol differs on {key}: {what} {a.get(key)!r} "
                             f"vs {b.get(key)!r}")


def _ok_scenes(sweep: dict) -> set[str]:
    return {r["scene"] for r in sweep["rows"] if r.get("status") == "ok"}


def _same_trainer(control: dict, variant: dict) -> None:
    """Refuse two arms whose trainers ran different settings outside --set.

    `protocol` says how a sweep was called; each row's `resolved` says what
    the trainer ran. A control from before a default changed has the same
    protocol and an empty --set, and differs only there.
    """
    sa, sb = control["protocol"].get("set", {}), variant["protocol"].get("set", {})
    for key in PAIR_DEFINING:
        if sa.get(key) != sb.get(key):
            raise ValueError(f"--set differs on {key}, which defines the pair: control "
                             f"{sa.get(key)!r}, variant {sb.get(key)!r}")
    ignore = OUTPUT_ONLY | set(sa) | set(sb)
    if "budget" in sa or "budget" in sb:
        ignore |= {"start_active"}      # resolved from the budget
    first = lambda sweep: {r["scene"]: r["resolved"] for r in reversed(sweep["rows"])
                           if r.get("status") == "ok" and "resolved" in r}
    ra, rb = first(control), first(variant)
    for scene in sorted(set(ra) & set(rb)):
        a, b = ra[scene], rb[scene]
        for key in sorted((set(a) | set(b)) - ignore):
            if a.get(key) != b.get(key):
                raise ValueError(
                    f"trainer settings differ on {key} ({scene}): control {a.get(key)!r}, "
                    f"variant {b.get(key)!r}, and neither arm's --set names it: the arms "
                    f"ran different code or defaults")


def _pooled(main: dict, confirm: dict | None) -> dict:
    """`main` with the confirmation sweep's rows added, so each scene is the mean of all runs."""
    if confirm is None:
        return main
    _same_protocol(main["protocol"], confirm["protocol"], {"repeats"},
                   "sweep vs its confirmation runs:")
    return {"protocol": main["protocol"], "rows": main["rows"] + confirm["rows"]}


def compare(control: dict, variant: dict, *, control_confirm: dict | None = None,
            variant_confirm: dict | None = None) -> dict:
    """Paired per-scene deltas (variant - control), mean, 95% interval, verdict.

    `needs_confirmation` names the scenes below the per-scene bar in a variant
    whose interval passes; `confirmed_losses` those still below it once their
    confirmation runs are pooled in.
    """
    _same_protocol(control["protocol"], variant["protocol"], {"set"}, "control vs variant:")
    _same_trainer(control, variant)
    expected = _all_scenes(control) | _all_scenes(variant)
    confirmed = set()
    if (control_confirm is None) != (variant_confirm is None):
        raise ValueError("confirmation runs are needed on both sides")
    if control_confirm is not None:
        confirmed = _ok_scenes(control_confirm)
        if confirmed != _ok_scenes(variant_confirm):
            raise ValueError(
                "confirmation runs must cover the same scenes on both sides: control "
                f"{sorted(confirmed)}, variant {sorted(_ok_scenes(variant_confirm))}")
        if confirmed - expected:
            raise ValueError("confirmation runs of scenes not in the sweeps: "
                             + ", ".join(sorted(confirmed - expected)))
    control, variant = _pooled(control, control_confirm), _pooled(variant, variant_confirm)
    ca, cb = _per_scene(control), _per_scene(variant)
    missing = sorted(s for s in expected if s not in ca or s not in cb)
    if missing:
        raise ValueError(f"not completed in both sweeps: {', '.join(missing)}")
    per_scene = {s: cb[s] - ca[s] for s in sorted(ca)}
    d = list(per_scene.values())
    n = len(d)
    mean = sum(d) / n
    if n > 1:
        sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1))
        half = _T95.get(n - 1, 1.96) * sd / math.sqrt(n)
    else:
        half = math.inf
    worst = min(per_scene.items(), key=lambda kv: kv[1])
    interval_passes = (mean - half) > 0
    below = [s for s, v in per_scene.items() if v < WORST_ALLOWED_DB]
    return {"per_scene": per_scene, "mean": mean, "ci95": (mean - half, mean + half),
            "worst": worst,
            "needs_confirmation": [s for s in below if interval_passes and s not in confirmed],
            "confirmed_losses": [s for s in below if s in confirmed],
            "adopt": interval_passes and not below}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("control")
    ap.add_argument("variants", nargs="+")
    ap.add_argument("--confirm", nargs=2, metavar=("CONTROL_RE", "VARIANT_RE"),
                    help="confirmation runs of the flagged scenes (one variant only)")
    args = ap.parse_args()
    if args.confirm and len(args.variants) != 1:
        raise SystemExit("--confirm takes exactly one variant")
    load = lambda path: json.loads(Path(path).read_text())
    control = load(args.control)
    conf = ({"control_confirm": load(args.confirm[0]), "variant_confirm": load(args.confirm[1])}
            if args.confirm else {})
    for path in args.variants:
        r = compare(control, load(path), **conf)
        lo, hi = r["ci95"]
        print(f"{Path(path).name:<40} mean {r['mean']:+.2f} dB  "
              f"[{lo:+.2f}, {hi:+.2f}]  worst {r['worst'][0]} {r['worst'][1]:+.2f}  "
              f"{'ADOPT' if r['adopt'] else 'no'}")
        print("    " + "  ".join(f"{s} {v:+.2f}" for s, v in r["per_scene"].items()))
        if r["needs_confirmation"]:
            print(f"    confirm before rejecting: {', '.join(r['needs_confirmation'])} "
                  f"(--scenes ... --repeats 3 on both sides, then --confirm)")
        if r["confirmed_losses"]:
            print(f"    confirmed below -0.3 dB: {', '.join(r['confirmed_losses'])}")


if __name__ == "__main__":
    main()
