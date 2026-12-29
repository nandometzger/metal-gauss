"""Compare a variant sweep with its control, scene by scene.

    python bench/paired.py CONTROL.json VARIANT.json [VARIANT.json ...]

Both are bench/nerf_synthetic_sweep.py outputs run at the same seed. The
comparison is paired: each scene's variant PSNR minus its control PSNR, then
the mean of those deltas and a Student-t 95% interval over scenes. The
adoption rule (docs/superpowers/specs/2026-12-29-short-budget-design.md) is
that interval excluding zero AND no scene losing more than 0.3 dB.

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


def compare(control: dict, variant: dict) -> dict:
    """Paired per-scene deltas (variant - control), mean, 95% interval, verdict."""
    a, b = control["protocol"], variant["protocol"]
    for key in sorted((set(a) | set(b)) - {"set"}):
        if a.get(key) != b.get(key):
            raise ValueError(f"protocol differs on {key}: control {a.get(key)!r}, "
                             f"variant {b.get(key)!r}")
    ca, cb = _per_scene(control), _per_scene(variant)
    expected = _all_scenes(control) | _all_scenes(variant)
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
    return {"per_scene": per_scene, "mean": mean, "ci95": (mean - half, mean + half),
            "worst": worst,
            "adopt": (mean - half) > 0 and worst[1] >= WORST_ALLOWED_DB}


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    control = json.loads(Path(sys.argv[1]).read_text())
    for path in sys.argv[2:]:
        r = compare(control, json.loads(Path(path).read_text()))
        lo, hi = r["ci95"]
        print(f"{Path(path).name:<40} mean {r['mean']:+.2f} dB  "
              f"[{lo:+.2f}, {hi:+.2f}]  worst {r['worst'][0]} {r['worst'][1]:+.2f}  "
              f"{'ADOPT' if r['adopt'] else 'no'}")
        print("    " + "  ".join(f"{s} {v:+.2f}" for s, v in r["per_scene"].items()))


if __name__ == "__main__":
    main()
