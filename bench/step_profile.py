"""Where does a training step actually go?

Times the six phases of a real training step separately, with an explicit
mps.synchronize() between each so the async queue cannot smear one phase's
cost into the next. Reports quality NEVER -- this is a timing run.

Relocation is timed on its own. It fires once per --relocate-every steps, so a
median over steps drops it; the run continues past the --iters phase window
until --relocations scheduled firings have been timed, and reports their mean
divided by the period.

Relocation samples its targets as the trainer does by default
(--densify-weight opacity_grad). `grad_accum` is that signal's per-step cost;
turning it into weights and clearing it happen per firing, in `relocation`.

    python bench/step_profile.py --budget 600000 --res 270
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

# ROOT on sys.path so `bench.*` imports when this file is run directly. Without
# it sys.path[0] is bench/, which contains bench.py, and `import bench` resolves
# to that module instead of this package -- so this has to come BEFORE the
# first `from bench import`, not after it. And before the first
# `metal_gauss` import: the dev venv's editable install points at one
# checkout, and a run from another would profile that one's code.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metal_gauss.dataset import load_scene
from metal_gauss.mcmc import add_noise, grow, relocate
from metal_gauss.metal_backend import render
from metal_gauss.train import (_gaussian_kernel, init_params, make_optimizer,
                               render_view, scene_extent, split_sh, ssim)


from bench import paths as _paths  # noqa: E402

RESULTS = Path(__file__).parent / "results"
DEF_COLMAP = _paths.room1("colmap")
DEF_IMAGES = _paths.room1("images")


def sync():
    torch.mps.synchronize()


# Fewer timed firings than this is not a mean worth amortising.
MIN_FIRINGS = 2


def _int_at_least(low: int):
    def parse(text: str) -> int:
        value = int(text)
        if value < low:
            raise argparse.ArgumentTypeError(f"must be at least {low}, got {value}")
        return value
    parse.__name__ = "int"      # argparse names the type in its errors
    return parse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blender", default=None,
                    help="NeRF-synthetic scene dir. Without this the profile "
                         "runs on room1, which is PORTRAIT: --res 800 there "
                         "gives 450x800, not 800x800, so a profile meant to "
                         "match a square Blender scene silently lands at 56%% "
                         "of the pixel count on different geometry.")
    ap.add_argument("--colmap", default=DEF_COLMAP)
    ap.add_argument("--images", default=DEF_IMAGES)
    ap.add_argument("--budget", type=_int_at_least(1), default=600_000)
    ap.add_argument("--res", type=_int_at_least(1), default=270)
    ap.add_argument("--iters", type=_int_at_least(1), default=30,
                    help="timed steps behind the per-phase medians")
    ap.add_argument("--warmup", type=_int_at_least(0), default=40)
    ap.add_argument("--relocations", type=_int_at_least(0), default=5,
                    help="scheduled relocation firings to time after warmup; the run "
                         "is extended past --iters to reach them. 0 does not extend, "
                         "and relocation is then usually reported as not measured")
    ap.add_argument("--relocate-every", type=_int_at_least(1), default=100,
                    help="must match the trainer: relocating every step perturbs "
                         "scales and inflates every downstream phase")
    ap.add_argument("--out", default=None)
    ap.add_argument("--torch-adam", action="store_true",
                    help="profile torch.optim.Adam instead of the trainer's FusedAdam")
    ap.add_argument("--selective-adam", action=argparse.BooleanOptionalAction, default=True,
                    help="the trainer's default: only the SH of gaussians each view "
                         "sees is updated; --no-selective-adam profiles dense Adam")
    ap.add_argument("--selective-adam-groups", choices=["all", "sh"], default="sh")
    ap.add_argument("--selective-adam-steps", choices=["row", "global"], default="global")
    args = ap.parse_args()

    dev = "mps"
    if args.blender:
        from metal_gauss.blender import load_blender
        scene = load_blender(args.blender, args.res)
    else:
        scene = load_scene(args.colmap, args.images, args.res, 8)
    p = init_params(scene, args.budget, dev)
    p = split_sh(p)
    active = args.budget
    kernel = _gaussian_kernel(device=dev)
    extent = scene_extent(scene)

    # Same construction the trainer uses -- see the note in train.py.
    opt = make_optimizer(p, 2e-4 * extent, fused=not args.torch_adam,
                         selective=args.selective_adam,
                         selective_groups=args.selective_adam_groups,
                         selective_steps=args.selective_adam_steps)

    # Per-step phases only. Relocation is not in "mcmc" (that is the SGLD noise):
    # it is timed per firing below, because a median over steps drops it.
    t = {k: [] for k in ("render_fwd", "loss_fwd", "backward", "adam",
                         "grad_accum", "mcmc")}
    reloc = {"steps": [], "moved": [], "ms": []}
    views = scene.train

    # The trainer's accumulators: one row per gaussian, cleared at each firing.
    grad_sum = torch.zeros_like(p["logit_opac"])
    grad_hits = torch.zeros_like(p["logit_opac"])

    # Steps count from 1, as in the trainer, so relocation fires at the same
    # steps: 100, 200, ... and never before any training.
    steps = args.warmup + args.iters
    if args.relocations:
        first = (args.warmup // args.relocate_every + 1) * args.relocate_every
        steps = max(steps, first + (args.relocations - 1) * args.relocate_every)

    # Warmup here doubles as the GPU clock ramp -- see the note in
    # bench/quick.py. With --warmup 8 the first timed steps run at boost clock
    # and under-report a sustained run; at 270p a step is ~50 ms so 40 warmup
    # steps is the ~2 s needed to settle.
    for i in range(steps):
        step = i + 1
        v = views[i % len(views)]
        H, W = v.image.shape[:2]
        rec = args.warmup < step <= args.warmup + args.iters

        sync(); t0 = time.perf_counter()
        rgb, alpha, info = render_view(p, v, active)
        sync(); t1 = time.perf_counter()

        gt = v.image.to(dev).float() / 255.0
        l1 = (rgb - gt).abs().mean()
        loss = 0.8 * l1 + 0.2 * (1.0 - ssim(rgb, gt, kernel))
        loss = loss + 0.01 * torch.sigmoid(p["logit_opac"][:active]).mean() \
                    + 0.01 * torch.exp(p["log_scales"][:active]).mean()
        sync(); t2 = time.perf_counter()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        sync(); t3 = time.perf_counter()

        opt.step(info["valid_mask"]) if args.selective_adam else opt.step()
        sync(); t4 = time.perf_counter()

        # As in the trainer: after the optimizer step, on every step, warmup
        # included. A step with no gradient counts no views either.
        with torch.no_grad():
            guv = info["uv"].grad
            if guv is not None:
                grad_sum[:active] += guv.norm(dim=1)
                grad_hits[:active] += info["valid_mask"].to(grad_sum.dtype)
        sync(); t5 = time.perf_counter()

        with torch.no_grad():
            add_noise(p, 2e-4 * extent, 4e4, active=active)
        sync(); t6 = time.perf_counter()

        if step % args.relocate_every == 0:
            with torch.no_grad():
                # The trainer's defaults: opacity_grad weights, sampled placement.
                avg_grad = grad_sum / grad_hits.clamp_min(1.0)
                g = avg_grad / avg_grad.max().clamp_min(1e-12)
                w = torch.sigmoid(p["logit_opac"]) * g
                moved = relocate(p, opt=opt, active=active, weights=w,
                                 sample_position=True)
                grad_sum.zero_(); grad_hits.zero_()
            sync(); t7 = time.perf_counter()
            if step > args.warmup:
                reloc["steps"].append(step)
                reloc["moved"].append(int(moved))
                reloc["ms"].append((t7 - t6) * 1e3)

        if rec:
            t["render_fwd"].append((t1 - t0) * 1e3)
            t["loss_fwd"].append((t2 - t1) * 1e3)
            t["backward"].append((t3 - t2) * 1e3)
            t["adam"].append((t4 - t3) * 1e3)
            t["grad_accum"].append((t5 - t4) * 1e3)
            t["mcmc"].append((t6 - t5) * 1e3)

    med = {k: float(np.median(v)) for k, v in t.items()}
    total = sum(med.values())
    print(f"\n{active:,} gaussians @ {W}x{H}   ({args.iters} steps, warmup {args.warmup})")
    print(f"{'phase':<12} {'ms':>8} {'share':>8}")
    for k, v in sorted(med.items(), key=lambda kv: -kv[1]):
        print(f"{k:<12} {v:8.2f} {100 * v / total:7.1f}%")
    print(f"{'TOTAL':<12} {total:8.2f}   (medians, without relocation)")

    firings = len(reloc["ms"])
    mean = float(np.mean(reloc["ms"])) if firings else None
    amortized = mean / args.relocate_every if firings >= MIN_FIRINGS else None
    if amortized is None:
        print(f"relocation NOT MEASURED: {firings} firing(s) timed after warmup, "
              f"{MIN_FIRINGS} needed; raise --relocations")
    else:
        print(f"{'relocation':<12} {amortized:8.2f}   (mean {mean:.2f} ms over {firings} "
              f"firings / {args.relocate_every} steps; moved {reloc['moved']})")
        if 0 in reloc["moved"]:
            print("  a firing that moved 0 still includes weight computation and accumulator reset")

    out = Path(args.out) if args.out else RESULTS / f"step_profile_{args.budget}_{args.res}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    from bench.provenance import env as _env
    out.write_text(json.dumps(
        {"schema": 1, "env": _env(),
         "scene": (args.blender or args.colmap), "budget": active,
         "W": W, "H": H, "median_ms": med, "total_ms": total,
         "iters": args.iters, "warmup": args.warmup,
         "relocation": {"period": args.relocate_every, "firings": firings,
                        "mean_ms": mean, "amortized_ms": amortized,
                        "densify_weight": "opacity_grad", "sample_position": True,
                        **reloc},
         "iqr_pct": {k: float(100 * (np.percentile(v, 75) - np.percentile(v, 25))
                             / max(np.median(v), 1e-9)) for k, v in t.items()}},
        indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
