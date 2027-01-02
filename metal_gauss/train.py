"""3DGS trainer: metal-gauss rasterizer + MCMC densification.

    python -m metal_gauss.train --colmap sparse/0 --images images/ --steps 10000

Design notes, measurement-first: loss (0.8 L1 + 0.2 (1-SSIM)) and Adam run in
torch on MPS -- they are fused later only if profiling shows them hot. The
rasterizer is the fused-Metal fwd+bwd path. Densification is MCMC (fixed
budget, relocation + exploration noise) rather than ADC growth, so step time
stays flat.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from metal_gauss import render
from metal_gauss.dataset import Scene, downscaled, load_scene
from metal_gauss.io import splat_count
from metal_gauss.schedule import (auto_budget, format_duration,  # noqa: F401
                                  remaining_s, resolve_training_schedule,
                                  sfm_start_active)
from metal_gauss.schedule import cull_tau as cull_tau_at
from metal_gauss.appearance import AppearanceModel
from metal_gauss.mcmc import add_noise, grow, relocate
from metal_gauss.mipfilter import apply_3d_filter, compute_3d_filter
from metal_gauss.version import running_version
from metal_gauss.viewer import SplatBatch, TrainClock

C0 = 0.28209479177387814


# ---------------------------------------------------------------- SSIM (torch)

def _gaussian_kernel(size: int = 11, sigma: float = 1.5, device="mps", groups: int = 15):
    """1D gaussian window, shaped for a batched separable grouped conv2d.

    `groups` is 15 because SSIM needs five blurred quantities (x, y, x^2, y^2,
    x*y) of three channels each, and they are blurred in ONE grouped
    convolution rather than five separate calls.
    """
    x = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    return (g / g.sum()).view(1, 1, 1, size).expand(groups, 1, 1, size).contiguous()


def ssim(a: torch.Tensor, b: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """a, b: (H,W,3) in [0,1]. SSIM, 11-tap sigma=1.5 gaussian.

    Two optimisations over the textbook form, neither of which changes the
    result: the gaussian window is separable, so an 11x11 convolution becomes
    two 11-tap passes; and the five quantities SSIM needs are stacked into one
    15-channel grouped convolution, so the whole thing costs 2 dispatches
    instead of 10. Profiling put this loss at 39% of a training step -- more
    than the rasteriser -- almost all of it dispatch overhead rather than
    arithmetic.
    """
    return _SSIMFused.apply(a.contiguous(), b.contiguous(),
                            kernel[0, 0, 0].contiguous()).mean()


class _SSIMFused(torch.autograd.Function):
    """Whole SSIM in Metal: stack construction, both blur passes, and the tail.

    Replaces cat + two grouped conv2d + the tail. Three things go away:
      * the (1,15,H,W) stack, 86 MB at 900x1600, materialised every step;
      * the permute to (1,3,H,W) and its contiguous copy for BOTH inputs, since
        the kernels read (H,W,3) -- the layout render() and the ground truth
        already have;
      * torch's four convolution dispatches and their autograd graph.

    A symmetric gaussian is self-adjoint, so `ssim_blur15` is reused unchanged
    for the forward vertical pass and for both adjoint passes in the backward.
    Only the stack construction needs a separate forward and chain kernel.

    Zero padding matches F.conv2d exactly -- taps off the edge contribute
    nothing. A mismatch there only shows in a 5px border, which a mean-reduced
    loss hides well.
    """

    @staticmethod
    def forward(ctx, a, b, w):
        from metal_gauss.metal_backend import _load
        ext = _load()
        H, W = a.shape[0], a.shape[1]
        inter = ext.ssim_stack_blur_h(a, b, w, H, W)
        blurred = ext.ssim_blur15(inter, w, 1, H, W)
        ctx.save_for_backward(a, b, w, blurred)
        return ext.ssim_tail_forward(blurred, H, W)

    @staticmethod
    def backward(ctx, grad_out):
        from metal_gauss.metal_backend import _load
        ext = _load()
        a, b, w, blurred = ctx.saved_tensors
        H, W = a.shape[0], a.shape[1]
        d_blur = ext.ssim_tail_backward(blurred, grad_out.contiguous(), H, W)
        d_inter = ext.ssim_blur15(d_blur, w, 1, H, W)     # vertical adjoint
        d_stack = ext.ssim_blur15(d_inter, w, 0, H, W)    # horizontal adjoint
        return ext.ssim_chain_backward(a, b, d_stack, H, W), None, None


# ---------------------------------------------------------------- init

def photometric_loss(a: torch.Tensor, b: torch.Tensor, kernel: torch.Tensor,
                     lam: float = 0.2) -> torch.Tensor:
    """(1 - lam) mean|a - b| + lam (1 - SSIM(a, b)), the training loss.

    The same value and gradient as writing it out with ssim() above, in five
    Metal dispatches and one reduction: the gradient is computed in the
    forward pass, because a mean's upstream gradient is known in advance
    (SprintGS, arXiv 2611.33796, F-D). The backward only scales it.
    """
    return _PhotometricLoss.apply(a.contiguous(), b.contiguous(),
                                  kernel[0, 0, 0].contiguous(), float(lam))


class _PhotometricLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, w, lam):
        from metal_gauss.metal_backend import _load
        ext = _load()
        H, W = a.shape[0], a.shape[1]
        n = 3 * H * W
        inter = ext.ssim_stack_blur_h(a, b, w, H, W)
        blurred = ext.ssim_blur15(inter, w, 1, H, W)
        s_map, g9 = ext.ssim_tail_fused(blurred, H, W, -lam / n)
        g9 = ext.ssim_blur_planes(g9, w, 1, H, W, 9)        # vertical adjoint
        g9 = ext.ssim_blur_planes(g9, w, 0, H, W, 9)        # horizontal adjoint
        d_a, per_elem = ext.ssim_chain_fused(a, b, g9, s_map, H, W, (1.0 - lam) / n, lam)
        ctx.save_for_backward(d_a)
        return per_elem.mean()

    @staticmethod
    def backward(ctx, grad_out):
        d_a, = ctx.saved_tensors
        return d_a * grad_out, None, None, None


def scene_extent(scene: Scene) -> float:
    """Radius of the camera cloud -- the scale every position LR is relative to."""
    C = np.stack([(-v.viewmat[:3, :3].T @ v.viewmat[:3, 3]).numpy()
                  for v in scene.train])
    return float(np.linalg.norm(C - C.mean(0), axis=1).max())


def init_params(scene: Scene, budget: int, device: str, *,
                init_opacity: float | None = None, init_scale_mult: float = 1.0) -> dict:
    """Parameters for a run that starts from the scene's points.

    `init_opacity` None keeps the historical logit of exactly -2.0 (opacity
    0.119); `init_scale_mult` multiplies every initial size.
    """
    pts = scene.points
    cols = scene.colors
    if len(pts) > budget:
        sel = np.random.default_rng(0).choice(len(pts), budget, replace=False)
        pts, cols = pts[sel], cols[sel]
    n = len(pts)

    # knn-ish scale init: median distance to 3 nearest of a random subset
    from scipy.spatial import cKDTree
    d, _ = cKDTree(pts).query(pts, k=4)
    s0 = np.clip(d[:, 1:].mean(1), 1e-4, None)
    # Isolated sparse points get huge knn distances -> screen-covering splats
    # that made early steps ~10x slower (every tile walks them every frame).
    s0 = np.minimum(s0, np.quantile(s0, 0.9))

    means = torch.tensor(pts, dtype=torch.float32, device=device)
    if n < budget:                      # fill the budget with jittered copies
        extra = budget - n
        idx = torch.randint(0, n, (extra,), device=device)
        jit = torch.randn(extra, 3, device=device) * \
            torch.tensor(s0, dtype=torch.float32, device=device)[idx][:, None]
        means = torch.cat([means, means[idx] + jit])
        cols = np.concatenate([cols, cols[np.asarray(idx.cpu())]])
        s0 = np.concatenate([s0, s0[np.asarray(idx.cpu())]])

    sh = torch.zeros(budget, 16, 3, device=device)
    sh[:, 0] = (torch.tensor(cols, dtype=torch.float32, device=device) - 0.5) / C0

    log_scales = torch.log(torch.tensor(
        np.repeat(s0[:, None], 3, 1), dtype=torch.float32, device=device))
    if init_scale_mult != 1.0:
        log_scales = log_scales + math.log(init_scale_mult)
    logit0 = -2.0 if init_opacity is None else math.log(init_opacity / (1.0 - init_opacity))
    return {
        "means": means.requires_grad_(True),
        "log_scales": log_scales.requires_grad_(True),
        "quats": torch.cat([torch.ones(budget, 1, device=device),
                            torch.zeros(budget, 3, device=device)], 1).requires_grad_(True),
        "logit_opac": torch.full((budget,), logit0, device=device).requires_grad_(True),
        "sh": sh.requires_grad_(True),
    }


# Opacity 1e-6, the floor export_ply clamps to: far below relocate()'s 0.005,
# so padding is dead, and far below the rasteriser's 1/255 alpha cutoff, so it
# draws nothing even when it is active.
DEAD_LOGIT = math.log(1e-6 / (1.0 - 1e-6))


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def init_params_from_file(path, budget: int, device: str) -> tuple[dict, dict]:
    """Parameters from the splats in a .ply or .spz, fitted to `budget` rows.

    Same layout as init_params, so MCMC, growth and the optimiser cannot tell
    the difference. Returns the parameters and what was done to fit them,
    which the run report records.

    * A .ply is read as STORED (io.load_ply_params): an export round-trips bit
      for bit, unnormalised quaternions and large logits included. An .spz is
      lossy anyway and is read through its activations.
    * SH: the trainer always holds degree 3. Missing bands are zero, which
      renders exactly as if absent; bands past 3 are dropped, since the
      rasteriser draws at most degree 3. `sh_degree_learnt` is the highest
      band with any non-zero coefficient: an export that never reached band 3
      still stores it, all zero, and warmup must not skip it.
    * A file with non-finite values is refused: a NaN logit survives the
      opacity sort, and a NaN anywhere trains into everything near it.
    * Above the budget, the most opaque splats are kept, in file order, ties to
      the earlier one. No random draw: the same file and budget always keep
      the same splats, whatever the seed.
    * Below it, the remaining rows are dead copies of the file's splats
      (opacity 1e-6): capacity that --grow clones into, or that relocation
      revives under --no-grow, exactly as it would any dead splat.
    """
    from metal_gauss.io import _format, load_ply_params

    fmt = _format(path)
    if fmt == ".spz":
        from metal_gauss.spz import load_spz

        sp = load_spz(path)
        o = sp.opacities.double().clamp(1e-6, 1.0 - 1e-6)
        raw = {"means": sp.means.numpy(), "quats": sp.quats.numpy(),
               "log_scales": torch.log(sp.scales.double().clamp_min(1e-12)).numpy(),
               "logit_opac": torch.log(o / (1.0 - o)).numpy(), "sh": sp.sh.numpy()}
        degree = sp.sh_degree
    else:
        raw, degree = load_ply_params(path)
    n_file = len(raw["means"])
    if n_file == 0:
        raise ValueError(f"{path}: the file holds no splats")
    bad = ~np.isfinite(np.concatenate([v.reshape(n_file, -1) for v in raw.values()], axis=1)).all(1)
    if bad.any():
        raise ValueError(f"{path}: {int(bad.sum())} of {n_file} splats hold NaN or inf")

    if n_file > budget:
        keep = np.sort(np.argsort(-raw["logit_opac"], kind="stable")[:budget])
        raw = {k: v[keep] for k, v in raw.items()}
    n = len(raw["means"])

    bases = min((degree + 1) ** 2, 16)
    sh = np.zeros((n, 16, 3))
    sh[:, :bases] = raw["sh"][:, :bases]
    raw["sh"] = sh
    learnt = max((d for d in range(1, 4) if np.any(sh[:, d * d:(d + 1) ** 2])), default=0)

    pad = budget - n
    if pad > 0:
        src = np.arange(pad) % n
        raw = {k: np.concatenate([v, v[src]]) for k, v in raw.items()}
        raw["logit_opac"][n:] = DEAD_LOGIT

    def leaf(a):
        return torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(device).requires_grad_(True)

    p = {k: leaf(raw[k]) for k in ("means", "log_scales", "quats", "logit_opac", "sh")}
    # The path as given, like everything in `resolved`: an absolute one would
    # put a home directory into a committed result. The hash is the identity.
    info = {"source": "file", "path": str(path), "sha256": sha256_of(path),
            "format": fmt[1:], "splats": n_file, "sh_degree": degree,
            "sh_degree_learnt": learnt,
            "kept": n, "dropped": n_file - n, "padded": max(pad, 0)}
    return p, info


def sh_degree_at(step: int, sh_warmup: int, floor: int = 0) -> int:
    """SH degree drawn at `step`: one more band per `sh_warmup` steps, from `floor`.

    Warmup withholds bands that have not been learnt yet. A file's bands have
    been, so a run started from one begins at the file's degree: at 0 it would
    draw the file without its view-dependent colour for the first 1000 steps,
    and train the DC band to make up for it.
    """
    if not sh_warmup:
        return 3
    return min(3, max(floor, step // sh_warmup))


# ---------------------------------------------------------------- shared step

# bench/step_profile.py drifted from this file THREE times -- it profiled
# torch.optim.Adam after FusedAdam became the default, kept a per-step SH cat
# the split layout had removed, and left the pose on the GPU after render()
# started wanting it on the host. Each time it under-reported the very lever
# that had just landed. The definitions bench/step_profile.py imports from this
# file are the single definitions both use, so a profile cannot describe an
# optimiser or a call the trainer does not make.

def split_sh(p: dict) -> dict:
    """DC band and bands 1+ as separate leaves, for their different LRs."""
    p["sh_dc"] = p["sh"][:, :1].detach().clone().requires_grad_(True)
    p["sh_rest"] = p["sh"][:, 1:].detach().clone().requires_grad_(True)
    del p["sh"]
    return p


def lr_multipliers(step: int, steps: int, *, lr_scales: float,
                   lr_scales_end: float | None, late_lr_scale: float,
                   late_lr_start: float) -> dict[str, float]:
    """The scales group's LR at `step`, and the late multiplier for every group.

    The scales LR decays exponentially from `lr_scales` to `lr_scales_end`
    (constant when that is None, as it always was). After `late_lr_start` of
    the run every group is multiplied by `late_lr_scale` (1.0: no drop).
    """
    end = lr_scales if lr_scales_end is None else lr_scales_end
    scales = lr_scales * (end / lr_scales) ** (step / max(steps, 1))
    late = late_lr_scale if step > late_lr_start * steps else 1.0
    return {"scales": scales, "late": late}


def size_scaled_step(old: torch.Tensor, new: torch.Tensor, log_scales: torch.Tensor,
                     active: int) -> torch.Tensor:
    """Rescale each active splat's position step by its size relative to the median.

    The optimizer moved row i from old[i] to new[i]; this keeps the direction
    and scales the length by mean(size_i) / median(mean(size)), clamped to
    [0.1, 10], so a splat moves in proportion to how big it is rather than by
    one scene-wide rate. Rows at and past `active` keep what the optimizer wrote.
    """
    size = torch.exp(log_scales[:active]).mean(1)
    f = (size / size.median()).clamp(0.1, 10.0)
    out = new.clone()
    out[:active] = old[:active] + (new[:active] - old[:active]) * f[:, None]
    return out


def means_after_step(mode: str, old: torch.Tensor, new: torch.Tensor,
                     log_scales: torch.Tensor, active: int) -> torch.Tensor:
    """The positions after an optimizer step under --means-step."""
    if mode == "scene":
        return new
    return size_scaled_step(old, new, log_scales, active)


def make_optimizer(p: dict, lr_means0: float, *, lr_opac: float = 5e-2,
                   lr_scales: float = 5e-3, lr_quats: float = 1e-3,
                   lr_sh_dc: float = 5e-3,
                   sh_lr_div: float = 20.0, selective: bool = False,
                   selective_groups: str = "sh",
                   selective_steps: str = "global",
                   fused: bool = True, appearance: AppearanceModel | None = None,
                   lr_appearance: float = 1e-3):
    groups = [
        {"params": [p["means"]], "lr": lr_means0, "name": "means"},
        {"params": [p["log_scales"]], "lr": lr_scales, "name": "scales"},
        {"params": [p["quats"]], "lr": lr_quats, "name": "quats"},
        {"params": [p["logit_opac"]], "lr": lr_opac, "name": "opac"},
        {"params": [p["sh_dc"]], "lr": lr_sh_dc, "name": "sh_dc"},
        {"params": [p["sh_rest"]], "lr": lr_sh_dc / sh_lr_div, "name": "sh_rest"},
    ]
    if appearance is not None:
        # One row per training image, not per Gaussian: SelectiveAdam must not
        # index it with a visibility mask.
        groups.append({"params": list(appearance.parameters()),
                       "lr": lr_appearance, "name": "appearance",
                       "rowwise": False})
    if selective:
        from metal_gauss.selective_adam import SelectiveAdam
        if selective_groups == "sh":
            # Only colour skips hidden rows. Geometry and opacity stay dense:
            # their momentum and the MCMC regularisers act on every gaussian.
            for g in groups:
                if g["name"] not in ("sh_dc", "sh_rest"):
                    g["rowwise"] = False
        return SelectiveAdam(groups, eps=1e-15, fused=fused,
                             row_steps=selective_steps == "row")
    if fused:
        from metal_gauss.fused_adam import FusedAdam
        return FusedAdam(groups, eps=1e-15)
    return torch.optim.Adam(groups, eps=1e-15)


def _eta(step: int, args, step_times: list[float], eval_s: float) -> float | None:
    """Seconds left, from the recent step times and the curriculum still to run.

    The same window the stall detector keeps; a median, so one hiccup does not
    move it. Nothing is reported until that window means something.
    """
    if len(step_times) < 10:
        return None
    return remaining_s(
        step, steps=args.steps, recent_step_s=sorted(step_times)[len(step_times) // 2],
        eval_every=args.eval_every, eval_s=eval_s, num_downscales=args.num_downscales,
        resolution_schedule=args.resolution_schedule, grow=args.grow,
        start_active=args.start_active, budget=args.budget,
        grow_until_frac=args.grow_until_frac)


def _eta_suffix(eta: float | None) -> str:
    return f"  eta {format_duration(eta)}" if eta else ""


def splat_batch(p: dict, active: int, sh_deg: int = 3, antialias: bool = False,
                filter_3d=None) -> SplatBatch:
    """The active splats with their activations applied, as training draws them.

    Shared by `render_view` and the live viewer, so the preview cannot drift
    from what the loss actually sees.
    """
    scales = torch.exp(p["log_scales"][:active])
    opac = torch.sigmoid(p["logit_opac"][:active])
    if filter_3d is not None:
        # Mip-Splatting's 3D low-pass. Applied here rather than in the kernel
        # because it is a plain reparameterisation of scale and opacity, so
        # autograd carries it and no adjoint has to be written.
        scales, opac = apply_3d_filter(scales, opac, filter_3d[:active])
    return SplatBatch(p["means"][:active], p["quats"][:active], scales, opac,
                      p["sh_dc"][:active], p["sh_rest"][:active], sh_deg, antialias)


def render_view(p: dict, v, active: int, sh_deg: int = 3,
                background=(0.0, 0.0, 0.0), antialias: bool = False,
                absgrad_out=None, filter_3d=None, cull_tau=None):
    """One rendered view, exactly as training renders it.

    v.K and v.viewmat stay on the HOST on purpose: the kernel reads both there,
    and passing MPS tensors makes every call drain the queue.
    """
    H, W = v.image.shape[:2]
    b = splat_batch(p, active, sh_deg, antialias, filter_3d)
    return render(
        b.means, b.quats, b.scales, b.opacities, b.sh,
        v.K, v.viewmat, W, H,
        sh_degree=sh_deg, backend="metal", sh_rest=b.sh_rest,
        background=background, antialias=antialias, absgrad_out=absgrad_out,
        cull_tau=cull_tau)


# ---------------------------------------------------------------- checkpoints

CHECKPOINT_FORMAT = "metal-gauss-checkpoint"
CHECKPOINT_VERSION = 1

# Flags that change what a run writes or shows, never what it computes: a
# resume may change these. Every other flag must match, so a knob added later
# is compared by default rather than waved through. That also means a new flag
# refuses checkpoints written before it existed (the checkpoint has no value
# for it) until it is listed here, if it belongs here.
RESUME_MAY_DIFFER = frozenset({
    "out", "report", "export", "export_every", "eval_every",
    "viewer", "viewer_host", "viewer_port", "viewer_budget",
    "checkpoint", "checkpoint_every", "resume",
})
_PATH_FLAGS = ("blender", "colmap", "images", "init_ply")


def resume_config(args) -> dict:
    """The settings a checkpoint can only be continued under, as main() resolved them.

    Resolved, not as typed: an unset --budget is compared by the value it
    resolved to and --steps-scaler by the schedule it produced, so a default
    that resolves differently in a later version is caught as well. Paths are
    absolute, so a resume from another directory still names the same scene.
    """
    cfg = {k: v for k, v in sorted(vars(args).items()) if k not in RESUME_MAY_DIFFER}
    for k in _PATH_FLAGS:
        if cfg.get(k):
            cfg[k] = str(Path(cfg[k]).expanduser().resolve())
    return cfg


def resume_mismatches(saved: dict, now: dict) -> list[str]:
    """Every setting on which this run and the checkpoint's disagree, one line each."""
    missing = "(not set)"
    return [f"{k}: checkpoint {saved.get(k, missing)!r}, this run {now.get(k, missing)!r}"
            for k in sorted(set(saved) | set(now))
            if saved.get(k, missing) != now.get(k, missing)]


def optimizer_state(opt) -> dict:
    """Everything an optimiser needs to take its next step as if never stopped.

    state_dict() holds the moments and step counts of FusedAdam, torch's Adam
    and SelectiveAdam alike (they share torch's state layout, see
    fused_adam.py). SelectiveAdam's global step count is an attribute, not
    state, and its bias correction reads it, so it is carried separately.
    """
    return {"state_dict": opt.state_dict(), "global_step": getattr(opt, "_t", None)}


def restore_optimizer(opt, saved: dict) -> None:
    opt.load_state_dict(saved["state_dict"])
    if saved["global_step"] is not None:
        opt._t = saved["global_step"]
    if hasattr(opt, "groups"):
        # SelectiveAdam's compatibility alias; load_state_dict replaced the list
        opt.groups = opt.param_groups


def rng_state() -> dict:
    """Every random stream a run could draw from: torch CPU and MPS, numpy's, Python's.

    The trainer draws from MPS (relocation, growth, exploration noise) and from
    its own numpy Generator (the view order, saved with the rest of the
    schedule). The global numpy and Python streams are saved too, so a draw
    added later cannot silently break resume.
    """
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    st = {"torch": torch.get_rng_state(), "python": random.getstate(),
          "numpy": (kind, keys.tolist(), pos, has_gauss, cached)}
    if torch.backends.mps.is_available():
        st["mps"] = torch.mps.get_rng_state()
    return st


def restore_rng(st: dict) -> None:
    torch.set_rng_state(st["torch"])
    random.setstate(st["python"])
    kind, keys, pos, has_gauss, cached = st["numpy"]
    np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
    if "mps" in st:
        torch.mps.set_rng_state(st["mps"])


def _cpu(x):
    if torch.is_tensor(x):
        return x.detach().cpu()
    if isinstance(x, dict):
        return {k: _cpu(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_cpu(v) for v in x)
    return x


def write_checkpoint(path, ck: dict) -> None:
    """Write `ck` to `path` whole, or leave what was there.

    Through a temporary file and a rename: a run killed mid-write, which is
    when a checkpoint is wanted most, must not replace the last good one with a
    truncated one. There is no fsync, so this holds against a killed process,
    not against a power cut.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    try:
        torch.save(_cpu(ck), tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_checkpoint(path) -> dict:
    """A checkpoint written by write_checkpoint, its tensors on the CPU.

    weights_only: a checkpoint is only tensors and plain values, so loading one
    never runs code from the file. mmap: main() reads the config to check a
    resume before the scene loads, and should not read every tensor to do it.
    """
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(ck, dict) or ck.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: not a metal-gauss checkpoint (--checkpoint writes those)")
    if ck.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"{path}: checkpoint version {ck.get('version')}, "
                         f"this trainer reads version {CHECKPOINT_VERSION}")
    return ck


# ---------------------------------------------------------------- training

def train(args) -> dict:
    device = "mps"
    # Seed every torch RNG the run touches: the init jitter, relocate/grow's
    # multinomial, and add_noise's randn. The numpy streams (point subsample,
    # view order) were already fixed at 0.
    #
    # The point is PAIRED comparison. Two policies run at the same seed share
    # their draws, so the only difference between them is the thing under test.
    # Unpaired, the 10k/1600p configuration has a 0.49 dB run-to-run spread --
    # wider than any lever measured here, and wide enough that a single sample
    # produced two confidently wrong conclusions in one session.
    #
    # This does NOT make runs bit-reproducible. rasterize_backward accumulates
    # through atomics whose order is not controllable, worth ~1e-10 a step, and
    # 10k steps of that compounds. Seeding removes the large term, not all of it.
    torch.manual_seed(args.seed)
    if hasattr(torch.mps, "manual_seed"):
        torch.mps.manual_seed(args.seed)
    # Before anything below changes args (start_active, for an init run), so it
    # compares equal to what main() checks a resume against.
    config = resume_config(args)
    ck, resume = None, None
    if getattr(args, "resume", None):
        ck = read_checkpoint(args.resume)
        if ck["config"] != config:
            # main() checked this file; it may have been replaced since
            raise ValueError(f"{args.resume} changed after it was checked:\n  "
                             + "\n  ".join(resume_mismatches(ck["config"], config)))
        # The environment that trained the first part, and that part's own
        # resume if it was one: a chain of resumes stays attributable end to
        # end. The path as given, like the init path; the hash is the identity.
        resume = {"path": str(args.resume), "sha256": sha256_of(args.resume),
                  "step": ck["step"], "wall_s": ck["wall_s"], "env": ck["env"],
                  "preview_s": ck["preview_s"], "paused_s": ck["paused_s"],
                  "resumed": ck["resume"]}
    if args.blender:
        from metal_gauss.blender import load_blender
        scene = load_blender(args.blender, args.max_resolution,
                             heldout_split=args.heldout_split)
        # The Blender PNGs are composited over WHITE, so the renderer must
        # fill unoccupied pixels with white too. Leaving the default black
        # background here cost ~10 dB on lego and looks exactly like a broken
        # model rather than a convention mismatch.
        bg = (1.0, 1.0, 1.0)
    else:
        scene = load_scene(args.colmap, args.images, args.max_resolution,
                           args.eval_split_every)
        bg = (0.0, 0.0, 0.0)
    print(f"{len(scene.train)} train views, {len(scene.heldout)} held out, "
          f"{len(scene.points):,} sparse points, budget {args.budget:,}")

    # --selective-adam: in torch it measured SLOWER than dense Adam (15
    # gather/scatter launches); as one Metal kernel it halves Adam on room1
    # (600k, 9.60 -> 4.75 ms). What it skips decides the quality: skipping
    # every group with per-gaussian bias correction cost 0.86 dB on all 8
    # NeRF-synthetic scenes; skipping only the SH groups with the global step
    # count measured +0.03 dB [-0.04, +0.10] there and +0.23 dB on room1 at
    # 10k steps, 21% less wall time. So it is on by default, with those
    # settings; see bench/results/NEGATIVE_RESULTS.md.
    init = {"source": "scene"}
    if ck is not None:
        # Everything that is not derived from the step comes from the
        # checkpoint, which already holds the split SH layout.
        init = ck["init"]
        p = {k: v.to(device).requires_grad_(True) for k, v in ck["params"].items()}
        print(f"resuming {args.resume} after step {ck['step']:,} of {args.steps:,}")
    elif getattr(args, "init_ply", None):
        # A new run that starts from the file: fresh optimiser, every schedule
        # from step 0. Only the parameters come from the file.
        p, init = init_params_from_file(args.init_ply, args.budget, device)
        fit = (f"kept the {init['kept']:,} most opaque" if init["dropped"]
               else f"{init['padded']:,} dead rows of capacity" if init["padded"]
               else "exactly the budget")
        print(f"init from {args.init_ply}: {init['splats']:,} splats, SH degree "
              f"{init['sh_degree']} ({init['sh_degree_learnt']} with anything in it); {fit}")
        if init["sh_degree"] > 3:
            print("  SH bands above 3 dropped: the rasteriser draws at most degree 3")
        if args.filter_3d:
            print("  --filter-3d: a file exported under --filter-3d has it baked in, "
                  "and is now filtered twice")
    else:
        p = init_params(scene, args.budget, device, init_opacity=args.init_opacity,
                        init_scale_mult=args.init_scale_mult)
    sh_floor = 0
    if init["source"] == "file":
        sh_floor = init["sh_degree_learnt"]
        if args.grow:
            # The capacity ramp starts where the file is, not at a count chosen
            # for a random init; set on args so the report and ETA see it.
            args.start_active = init["kept"]
    # Position LR is relative to scene scale, and SH bands 1+ train 20x colder
    # than DC: with ~160 views, hot high-band SH memorises per-view shading and
    # costs held-out PSNR. Both conventions come from Inria 3DGS / Brush.
    extent = scene_extent(scene)
    lr_means0 = args.lr_means * extent if args.lr_scene_scaled else args.lr_means
    print(f"scene extent {extent:.2f}, initial means lr {lr_means0:.2e}")

    if ck is None:
        p = split_sh(p)
    appearance = None
    if args.appearance != "off":
        appearance = AppearanceModel(len(scene.train), args.appearance, device)
        if ck is not None:
            appearance.load_state_dict(ck["appearance"])
    opt = make_optimizer(p, lr_means0, lr_opac=args.lr_opac,
                         lr_scales=args.lr_scales, lr_quats=args.lr_quats,
                         lr_sh_dc=args.lr_sh_dc,
                         sh_lr_div=args.sh_lr_div,
                         selective=args.selective_adam,
                         selective_groups=args.selective_adam_groups,
                         selective_steps=args.selective_adam_steps,
                         fused=args.fused_adam,
                         appearance=appearance, lr_appearance=args.lr_appearance)
    # Every group's LR as configured, before any schedule touches it. Read
    # before a resume restores the groups: a checkpoint written after the late
    # drop holds the dropped rates, and they would be dropped again.
    base_lr = {g["name"]: g["lr"] for g in opt.param_groups}
    if ck is not None:
        restore_optimizer(opt, ck["optimizer"])
    if appearance is not None:
        print(f"appearance correction: {args.appearance} "
              f"({sum(x.numel() for x in appearance.parameters())} params "
              f"over {len(scene.train)} training images)")

    kernel = _gaussian_kernel(device=device)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(scene.train))
    oi = 0
    if ck is not None:
        rng.bit_generator.state = ck["views"]["rng"]
        order = ck["views"]["order"].numpy()
        oi = ck["views"]["next"]

    live = None
    if args.viewer:
        from metal_gauss.viewer import TrainingView, import_viser
        # The closure reads active, sh_deg and filter_3d when called, which is
        # after the step that last changed them.
        live = TrainingView(
            import_viser(), scene,
            lambda: splat_batch(p, active, sh_deg, args.antialias, filter_3d),
            background=bg, host=args.viewer_host, port=args.viewer_port,
            budget=args.viewer_budget)

    clock = TrainClock()
    log = list(ck["log"]) if ck is not None else []
    start = ck["step"] if ck is not None else 0
    # Wall-clock is the result's whole cost: what the checkpointed part took,
    # plus this process. The time between the two processes is not in it.
    wall_before = ck["wall_s"] if ck is not None else 0.0
    preview_before = ck["preview_s"] if ck is not None else 0.0
    paused_before_resume = ck["paused_s"] if ck is not None else 0.0

    # Capacity ramp: start small (cheap early steps) and grow to the cap by
    # grow_until. This is ADC's curriculum without ADC's bookkeeping -- and it
    # is a speed lever as much as a quality one.
    active = min(args.start_active, args.budget) if args.grow else args.budget
    if ck is not None:
        active = ck["active"]
    grow_until = int(args.grow_until_frac * args.steps)
    lr_decay = (args.lr_means_end / max(args.lr_means, 1e-12)) ** (1.0 / args.steps)
    relocate_until = int(args.relocate_until_frac * args.steps)

    # Screen-space positional gradient, accumulated per gaussian between
    # densification events. 3DGS-ADC's signal: a gaussian whose projected
    # centre is being pulled hard is straddling detail it cannot represent, and
    # is the one worth splitting. Averaged over the views that actually saw it,
    # because a gaussian visible in 3 views must not outrank one visible in 30.
    use_absgrad = args.densify_weight == "absgrad"
    filter_3d = None
    f3d_every = args.filter_3d_every or args.relocate_every
    if args.filter_3d and ck is None:
        filter_3d = compute_3d_filter(p["means"], scene.train)
    grad_sum = torch.zeros(args.budget, device=device)
    grad_hits = torch.zeros(args.budget, device=device)
    if ck is not None:
        # The filter is refreshed every f3d_every steps and the accumulators
        # cleared every relocate_every, so at a step between those events both
        # hold state that recomputing would lose.
        if ck["filter_3d"] is not None:
            filter_3d = ck["filter_3d"].to(device)
        grad_sum = ck["grad_sum"].to(device)
        grad_hits = ck["grad_hits"].to(device)

    env = _env()

    def checkpoint(path, step: int) -> None:
        write_checkpoint(path, {
            "format": CHECKPOINT_FORMAT, "version": CHECKPOINT_VERSION, "step": step,
            "config": config, "init": init,
            "params": {k: v.detach() for k, v in p.items()},
            "optimizer": optimizer_state(opt),
            "appearance": appearance.state_dict() if appearance is not None else None,
            "active": active, "filter_3d": filter_3d,
            "grad_sum": grad_sum, "grad_hits": grad_hits,
            "views": {"rng": rng.bit_generator.state, "order": torch.as_tensor(order),
                      "next": oi},
            "rng": rng_state(),
            "log": log, "wall_s": wall_before + clock.elapsed(),
            "preview_s": preview_before + (live.preview_s if live is not None else 0.0),
            "paused_s": paused_before_resume + clock.paused_s,
            "env": env, "resume": resume,
        })

    step_times: list[float] = []
    eval_s = 0.0
    sh_deg = sh_degree_at(start, args.sh_warmup, sh_floor)
    eval0_s = 0.0           # in wall_s like every eval, but not in the ms/step shown
    if init["source"] == "file" and ck is None:
        # The file's own score, before any step changes it: what this run is
        # measured against, and the check that it started where the file is.
        t_eval = time.perf_counter()
        psnr = evaluate(p, scene, device, sh_degree=sh_deg, active=active,
                        background=bg, antialias=args.antialias, filter_3d=filter_3d)
        if live is not None:
            live.set_psnr(psnr)
            live.heldout_ready()
        print(f"step {0:>6}  heldout PSNR {psnr:.2f} dB  {active/1000:.0f}k splats  "
              f"(the init file, before any step)", flush=True)
        log.append({"step": 0, "psnr": psnr, "wall_s": round(clock.elapsed(), 1),
                    "active": active})
        eval0_s = time.perf_counter() - t_eval
    if ck is not None:
        # Last, so nothing between here and the first step draws from them.
        restore_rng(ck["rng"])
        del ck
    for step in range(start + 1, args.steps + 1):
        t_step = time.perf_counter()
        paused_before = clock.paused_s
        if oi >= len(order):
            order = rng.permutation(len(scene.train))
            oi = 0
        view_idx = int(order[oi])
        v = scene.train[view_idx]
        oi += 1

        # anneal the position LR (and with it the exploration noise)
        cur_lr_means = lr_means0 * (lr_decay ** step)
        m = lr_multipliers(step, args.steps, lr_scales=args.lr_scales,
                           lr_scales_end=args.lr_scales_end,
                           late_lr_scale=args.late_lr_scale,
                           late_lr_start=args.late_lr_start)
        for g in opt.param_groups:
            g["lr"] = (cur_lr_means if g["name"] == "means" else
                       m["scales"] if g["name"] == "scales" else
                       base_lr[g["name"]]) * m["late"]
        # SH degree warmup: +1 band per warmup interval
        sh_deg = sh_degree_at(step, args.sh_warmup, sh_floor)

        # Coarse-to-fine: start at 1/2^num_downscales and double on a schedule.
        # Off by default (num_downscales=0) until the Pareto curve says it wins;
        # msplat's speed is roughly half this and half per-step cost.
        if args.num_downscales > 0:
            lvl = max(0, args.num_downscales - step // max(1, args.resolution_schedule))
            v = downscaled(v, 1 << lvl)
        H, W = v.image.shape[:2]
        # absgrad is accumulated by the backward kernel straight into grad_sum,
        # which is exactly the accumulator the other criteria fill by hand and
        # is zeroed on the same schedule.
        if filter_3d is not None and step % f3d_every == 0:
            # the gaussians have moved since the last refresh
            filter_3d = compute_3d_filter(p["means"], scene.train)
        rgb, alpha, info = render_view(p, v, active, sh_deg, bg,
                                       antialias=args.antialias,
                                       absgrad_out=grad_sum if use_absgrad else None,
                                       filter_3d=filter_3d,
                                       cull_tau=cull_tau_at(step, args.steps, args.cull_tau))
        gt = v.image.to(device).float() / 255.0
        # Correct the RENDER (not the ground truth) so the exported splat stays
        # in the true photometric space and held-out views need no transform.
        rgb_c = appearance(rgb, view_idx) if appearance is not None else rgb
        loss = photometric_loss(rgb_c, gt, kernel)
        if appearance is not None:
            loss = loss + args.appearance_reg * appearance.regulariser()
        # MCMC regularisers: keep opacity and scale mass in check
        # Regularisers ramp down: they exist to keep early growth honest, not
        # to fight the reconstruction at convergence (Brush's aux_loss_weight).
        aux = max(0.0, 1.0 - step / (0.9 * args.steps))
        loss = loss + aux * (args.opac_reg * torch.sigmoid(p["logit_opac"][:active]).mean()
                             + args.scale_reg * torch.exp(p["log_scales"][:active]).mean())

        opt.zero_grad(set_to_none=True) if not args.selective_adam else opt.zero_grad()
        loss.backward()
        means_before = p["means"].detach().clone() if args.means_step != "scene" else None
        opt.step(info["valid_mask"]) if args.selective_adam else opt.step()
        if means_before is not None:
            with torch.no_grad():
                p["means"].copy_(means_after_step(args.means_step, means_before,
                                                  p["means"].detach(),
                                                  p["log_scales"].detach(), active))

        if args.densify_weight != "opacity":
            with torch.no_grad():
                if use_absgrad:
                    # grad_sum was filled by the kernel; only the view count is
                    # left to record.
                    grad_hits[:active] += info["valid_mask"].to(grad_sum.dtype)
                else:
                    guv = info["uv"].grad
                    if guv is not None:
                        grad_sum[:active] += guv.norm(dim=1)
                        grad_hits[:active] += info["valid_mask"].to(grad_sum.dtype)

        with torch.no_grad():
            add_noise(p, cur_lr_means, args.noise_weight, active=active)
            densify_now = step % args.relocate_every == 0
            w = None
            if densify_now and args.densify_weight != "opacity":
                avg_grad = grad_sum / grad_hits.clamp_min(1.0)
                if args.densify_weight in ("grad", "absgrad"):
                    # same consumer: absgrad only changes how grad_sum was
                    # filled, not what relocation does with it.
                    w = avg_grad
                elif args.densify_weight == "opacity_grad":
                    # Opacity keeps MCMC's requirement that a target be a real
                    # gaussian worth splitting; the gradient says where the
                    # reconstruction is straining. Normalised so the product is
                    # not dominated by whichever term happens to be larger.
                    g = avg_grad / avg_grad.max().clamp_min(1e-12)
                    w = torch.sigmoid(p["logit_opac"]) * g
                else:                                   # "grad_gate"
                    # ADC densifies everything ABOVE a gradient threshold, and
                    # treats those equally. Sampling proportional to the
                    # gradient instead is far more concentrated, and gets worse
                    # with resolution: the p99/p50 ratio of the per-gaussian
                    # gradient is 93 at 270p and 212 at 1600p, so the top 1% of
                    # gaussians absorb 25% of the sampling mass at 270p but 37%
                    # at 1600p. That is the mechanism behind opacity_grad
                    # winning at 270p and losing at 1600p. A gate keeps the
                    # "where" signal without the concentration.
                    # not `live`: that is the viewer handle used below
                    seen = avg_grad[avg_grad > 0]
                    if seen.numel() > 0:
                        thr = torch.quantile(seen.float(),
                                             1.0 - args.densify_gate_frac)
                        w = torch.sigmoid(p["logit_opac"]) * (avg_grad > thr)
                    else:
                        w = None
            if densify_now and step < relocate_until:
                moved = relocate(p, opt=opt, active=active, weights=w,
                                 sample_position=args.relocate_sample_position)
                if moved:
                    log.append({"step": step, "relocated": moved})
            if args.grow and densify_now and step <= grow_until:
                target = int(args.start_active + (args.budget - args.start_active)
                             * min(1.0, step / max(grow_until, 1)))
                new_active = grow(p, target, active, opt=opt, weights=w,
                                  sample_position=args.relocate_sample_position)
                if new_active != active:
                    log.append({"step": step, "active": new_active})
                    active = new_active
            if densify_now:
                grad_sum.zero_(); grad_hits.zero_()

        if live is not None:
            live.after_step(step, active, loss, clock)
            live.hold(clock)

        # MPS driver-side allocations grow without bound if the queue never
        # drains: a 10k-step run died at ~25GB of "other allocations" before
        # the first eval. Sync + drain periodically; costs ~ms, saves the run.
        if step % 50 == 0:
            torch.mps.synchronize()
            torch.mps.empty_cache()
            if step % 200 == 0:
                da = torch.mps.driver_allocated_memory() / 1e9
                if da > 20.0:
                    print(f"  [mem] driver {da:.1f} GB at step {step}", flush=True)

        # Stall detector. A step that suddenly takes far longer than the
        # running median means something outside the model changed: the machine
        # swapping, another job taking the GPU, or -- as happened here -- the
        # Mac going to sleep mid-run and the log simply stopping. Any of those
        # is worth a loud line, because a process that has quietly stopped
        # logging looks identical to one that is merely slow, and that
        # ambiguity already produced one confidently wrong diagnosis.
        # Long unattended runs should go under `caffeinate -i`.
        if step > start + 20:
            dt_step = time.perf_counter() - t_step - (clock.paused_s - paused_before)
            step_times.append(dt_step)
            if len(step_times) > 50:
                step_times.pop(0)
            med = sorted(step_times)[len(step_times) // 2]
            if dt_step > max(10.0 * med, 30.0):
                print(f"  [STALL] step {step} took {dt_step:.1f}s against a "
                      f"{med * 1000:.0f} ms median. The machine is very likely "
                      f"swapping: {active:,} active gaussians at {W}x{H}. "
                      f"Reduce --budget or --max-resolution.", flush=True)

        eta = _eta(step, args, step_times, eval_s)
        if live is not None:
            live.set_eta(eta)

        if step == 100 or step % 500 == 0 and step % args.eval_every != 0:
            dt = clock.elapsed()
            print(f"step {step:>6}  loss {loss.item():.4f}  "
                  f"({1000 * (dt - eval0_s) / (step - start):.0f} ms/step){_eta_suffix(eta)}",
                  flush=True)
        if args.export and args.export_every and step % args.export_every == 0:
            # written before the eval so the mtime reflects training time, not
            # training plus a 200-view evaluation
            snap = Path(args.export).with_suffix(f".step{step:06d}.ply")
            export_ply({k: (v[:active] if torch.is_tensor(v) else v)
                        for k, v in p.items()}, str(snap), filter_3d=filter_3d)

        if step % args.eval_every == 0 or step == args.steps:
            torch.mps.empty_cache()
            if live is not None:
                live.set_status("evaluating held-out views")
            t_eval = time.perf_counter()
            psnr = evaluate(p, scene, device, sh_degree=sh_deg, active=active,
                            background=bg, antialias=args.antialias,
                            filter_3d=filter_3d)
            # An eval is 200 views, not a step; the ETA counts the ones to come.
            eval_s = time.perf_counter() - t_eval
            if live is not None:
                live.set_psnr(psnr)
                live.heldout_ready()            # evaluate() just decoded that split
            dt = clock.elapsed()
            print(f"step {step:>6}  loss {loss.item():.4f}  heldout PSNR {psnr:.2f} dB  "
                  f"{active/1000:.0f}k splats  {wall_before + dt:.0f}s  "
                  f"({1000 * (dt - eval0_s) / (step - start):.0f} ms/step)"
                  f"{_eta_suffix(_eta(step, args, step_times, eval_s))}", flush=True)
            log.append({"step": step, "psnr": psnr, "wall_s": round(wall_before + dt, 1),
                        "active": active})

        # Last in the step, so a resume starts exactly where step `step` ended.
        if args.checkpoint and args.checkpoint_every and step % args.checkpoint_every == 0:
            checkpoint(Path(args.checkpoint).with_suffix(f".step{step:06d}.pt"), step)

    wall_s = wall_before + clock.elapsed()
    saved, failed = None, None
    if args.checkpoint:
        # Like the export below: before the report so the report can hash it,
        # and a failed write is recorded and raised once the report is out.
        try:
            checkpoint(args.checkpoint, args.steps)
            saved = {"path": str(args.checkpoint), "sha256": sha256_of(args.checkpoint)}
            print(f"checkpoint {args.checkpoint}")
        except Exception as e:
            saved = {"path": str(args.checkpoint), "error": f"{type(e).__name__}: {e}"}
            failed = e
    export = None
    if args.export:
        # Before the report, so the report can name the file by its hash: that
        # is what a later --init-ply run records, and how its init block is
        # traced back to the run that made the file. A failed write (a full
        # disk, an .spz past its range) is recorded and raised after the report
        # is written, so it does not take the run's numbers with it.
        try:
            export_ply({k: (v[:active] if torch.is_tensor(v) else v) for k, v in p.items()},
                       args.export, filter_3d=filter_3d, antialiased=args.antialias)
            export = {"path": str(args.export), "sha256": sha256_of(args.export)}
            print(f"exported {args.export}")
        except Exception as e:
            export = {"path": str(args.export), "error": f"{type(e).__name__}: {e}"}
            failed = failed or e
    out = _run_report(args, log, wall_s, active,
                      preview_s=preview_before + (live.preview_s if live is not None else 0.0),
                      paused_s=paused_before_resume + clock.paused_s,
                      init=init, export=export, resume=resume, checkpoint=saved)
    for dest in (args.out, getattr(args, "report", None)):
        if dest:
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            Path(dest).write_text(json.dumps(out, indent=2, default=str))
    if failed is not None:
        raise failed
    if live is not None:
        print("training finished; the viewer keeps serving the final model until Ctrl-C",
              flush=True)
        live.finish()
    return out


@torch.no_grad()
def evaluate(p, scene: Scene, device: str, max_views: int | None = None,
             background=(0.0, 0.0, 0.0),
             sh_degree: int = 3, active: int | None = None,
             antialias: bool = False, filter_3d=None) -> float:
    """Held-out PSNR over ALL held-out views by default.

    This used to default to the first 10 of 21 views, which biased every
    number we reported by up to ~0.5 dB depending on which views happened to
    be easy. Metrics get fixed before levers get credited.

    The splats do not change between views, so they are activated once, by the
    same `splat_batch` training draws with, and SH reaches the kernel as its
    two split bands. Concatenating them inside the loop copied a (N,16,3)
    tensor per view: 115 MB at 600k, for each of 200 NeRF-synthetic views (#22).
    """
    a = len(p["means"]) if active is None else active
    if "sh_dc" not in p:                 # one (N,16,3) tensor, not yet split for Adam
        p = dict(p, sh_dc=p["sh"][:, :1].contiguous(), sh_rest=p["sh"][:, 1:].contiguous())
    b = splat_batch(p, a, sh_degree, antialias, filter_3d)
    psnrs = []
    for v in (scene.heldout if max_views is None else scene.heldout[:max_views]):
        H, W = v.image.shape[:2]
        rgb, _, _ = render(b.means, b.quats, b.scales, b.opacities, b.sh,
                           v.K, v.viewmat, W, H,
                           sh_degree=sh_degree, backend="metal", sh_rest=b.sh_rest,
                           background=background, antialias=antialias)
        gt = v.image.to(device).float() / 255.0
        mse = ((rgb.clamp(0, 1) - gt) ** 2).mean().item()
        psnrs.append(-10 * math.log10(max(mse, 1e-10)))
    return float(np.mean(psnrs))


@torch.no_grad()
def export_ply(p, path: str, filter_3d=None, antialiased: bool = False) -> None:
    """Write an INRIA-convention ply, or an .spz if `path` ends in .spz.

    With `filter_3d`, Mip-Splatting's 3D low-pass is BAKED IN: the widened
    scales and dimmed opacity are written in the file's pre-activation space,
    so a viewer that knows nothing about the filter renders the model exactly
    as this trainer does. That is the property the 2D Mip filter lacks -- it is
    screen-space and cannot be folded into a ply at all, which is why
    --antialias cannot be a default while this can.

    An .spz gets the same values, quantised, and `antialiased` sets its flag
    so viewers apply the 2D filter the scene was trained with.
    """
    import plyfile

    n = len(p["means"])
    names = (["x", "y", "z"] + [f"f_dc_{i}" for i in range(3)]
             + [f"f_rest_{i}" for i in range(45)] + ["opacity"]
             + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    data = np.zeros(n, dtype=[(nm, "f4") for nm in names])
    m = p["means"].detach().cpu().numpy()
    data["x"], data["y"], data["z"] = m.T
    sh = (torch.cat([p["sh_dc"], p["sh_rest"]], dim=1) if "sh_dc" in p
          else p["sh"]).detach().cpu().numpy()
    for c in range(3):
        data[f"f_dc_{c}"] = sh[:, 0, c]
        for b in range(15):
            data[f"f_rest_{c * 15 + b}"] = sh[:, b + 1, c]
    logit = p["logit_opac"].detach()
    log_scales = p["log_scales"].detach()
    if filter_3d is not None:
        f = filter_3d[:n].detach()
        sc, op = apply_3d_filter(torch.exp(log_scales), torch.sigmoid(logit), f)
        log_scales = torch.log(sc.clamp_min(1e-12))
        # back to logit space; clamp keeps a fully suppressed gaussian finite
        op = op.clamp(1e-6, 1.0 - 1e-6)
        logit = torch.log(op / (1.0 - op))
    if Path(path).suffix.lower() == ".spz":
        from metal_gauss.io import Splats
        from metal_gauss.spz import save_spz

        q = p["quats"].detach().cpu()
        save_spz(Splats(torch.as_tensor(m), q / q.norm(dim=1, keepdim=True).clamp_min(1e-12),
                        torch.exp(log_scales.cpu()), torch.sigmoid(logit.cpu()),
                        torch.as_tensor(sh), 3), path, antialiased=antialiased)
        return
    data["opacity"] = logit.cpu().numpy()
    ls = log_scales.cpu().numpy()
    for i in range(3):
        data[f"scale_{i}"] = ls[:, i]
    q = p["quats"].detach().cpu().numpy()
    for i in range(4):
        data[f"rot_{i}"] = q[:, i]
    plyfile.PlyData([plyfile.PlyElement.describe(data, "vertex")]).write(path)


def _git_checkout_root(source: Path) -> Path | None:
    """The checkout that holds `source`, or None if git only encloses it.

    `pip install metal-gauss` into a .venv that lives inside another git
    repository leaves the package sitting under that repository: git walks up
    past the gitignored .venv and answers for it, so a report would record the
    user's own project commit, and its dirty state, as the build that produced
    the result. That is worse than recording nothing, because it looks right.

    A checkout counts only if it holds THIS file at the path a checkout would,
    which a site-packages copy never does. Reports from elsewhere record a null
    revision and are identified by env.version instead.
    """
    try:
        out = subprocess.run(("git", "rev-parse", "--show-toplevel"),
                             cwd=source.resolve().parent, capture_output=True,
                             text=True, timeout=5)
        if out.returncode != 0:
            return None
        root = Path(out.stdout.strip()).resolve()
        if (root / "metal_gauss" / source.name).resolve() == source.resolve():
            return root
    except Exception:
        return None
    return None


def _env() -> dict:
    """Which code ran, and on what: the running version (version.running_version,
    not the installed distribution's), the commit and dirty state of the
    checkout that holds this file if it is one (see _git_checkout_root),
    torch, and the machine and its chip. torch is here because it changes
    numerics, so a resume that crossed a torch upgrade says so."""
    root = _git_checkout_root(Path(__file__))

    def _git(*a):
        if root is None:
            return None
        try:
            return subprocess.run(("git",) + a, cwd=root, capture_output=True,
                                  text=True, timeout=5).stdout.strip()
        except Exception:
            return None

    def _sysctl(name):
        try:
            return subprocess.run(("sysctl", "-n", name), capture_output=True,
                                  text=True, timeout=5).stdout.strip() or None
        except Exception:
            return None

    # `machine` is arm64 on every Apple Silicon Mac; the chip says which one.
    mem = _sysctl("hw.memsize")
    return {"version": running_version(), "git": _git("rev-parse", "--short", "HEAD"),
            "dirty": bool(_git("status", "--porcelain")),
            "torch": str(torch.__version__), "platform": platform.platform(),
            "machine": platform.machine(), "chip": _sysctl("machdep.cpu.brand_string"),
            "model": _sysctl("hw.model"),  # a fanless Air throttles on long runs
            "memory_gb": round(int(mem) / 2**30) if mem and mem.isdigit() else None}


def _run_report(args, log, wall_s, active, preview_s: float = 0.0, paused_s: float = 0.0,
                init: dict | None = None, export: dict | None = None,
                resume: dict | None = None, checkpoint: dict | None = None):
    """Everything needed to reproduce this run, recorded by the process that ran it.

    Records ALL of vars(args), not a curated subset. Curation is how knobs go
    unrecorded, and an unrecorded knob is how this project twice published a
    number produced by settings other than the ones it claimed: --steps-scaler
    once, then --budget, where a harness forwarded 300k to every child and
    auto_budget() never ran in any 8-scene sweep. Both were invisible because
    the harness recorded its own argparse namespace as "the protocol".

    args is read AFTER main() has resolved auto_budget, resolution_schedule,
    start_active clamping and the steps-scaler, so these are the values that
    actually ran, by construction rather than by convention.

    `init` says where the parameters started: the scene's own points, or a
    file, by its path and sha256. A path alone would not do: an
    --export-every snapshot is overwritten by the next run that writes it,
    and a number trained from a file nobody can identify is unattributable.
    `export` names the run's own --export the same way, so an init block's
    hash leads back to the run that wrote the file. `resume` does the same
    for a run continued from a --checkpoint: its path, sha256 and step, the
    wall-clock, preview and pause time and env of the part before it, and that
    part's own resume. A resumed run's init block is the original run's,
    carried in the checkpoint, and wall_s, preview_s and paused_s count both
    parts. `checkpoint` names the final --checkpoint by path and sha256.
    """

    resolved = {k: v for k, v in sorted(vars(args).items())}
    ms = (1000.0 * wall_s / args.steps) if args.steps else None
    return {
        "schema": 1,
        "resolved": resolved,
        "init": init if init is not None else {"source": "scene"},
        "export": export,
        "checkpoint": checkpoint,
        "resume": resume,
        "env": _env(),
        "metrics": {
            "psnr": log[-1]["psnr"] if log else None,
            "wall_s": round(wall_s, 1),
            "n_splats": int(active),
            "ms_per_step": round(ms, 2) if ms else None,
            # Both excluded from wall_s; recorded so a viewer run shows its cost.
            "preview_s": round(preview_s, 3),
            "paused_s": round(paused_s, 3),
        },
        # kept at the old top-level keys so existing readers of --out still work
        "steps": args.steps,
        "budget": args.budget,
        "wall_clock_s": round(wall_s, 1),
        "final_psnr": log[-1]["psnr"] if log else None,
        "log": log,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--colmap")
    ap.add_argument("--blender", help="NeRF-synthetic scene dir (transforms_*.json). "
                                      "Uses the published train/test split, for "
                                      "absolute calibration against reported numbers.")
    ap.add_argument("--images")
    ap.add_argument("--heldout-split", choices=["test", "val"], default="test",
                    help="with --blender: the split held out and scored. test is "
                         "what the benchmark reports; val is what defaults are "
                         "chosen on, so the reported split is not the tuned one.")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--budget", type=int, default=None,
                    help="gaussian capacity. Default scales with --steps; see "
                         "auto_budget(). Set explicitly to override.")
    ap.add_argument("--max-resolution", type=int, default=1600)
    ap.add_argument("--eval-split-every", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--relocate-every", type=int, default=100)
    ap.add_argument("--lr-means", type=float, default=2e-4)
    ap.add_argument("--noise-weight", type=float, default=4e4)
    ap.add_argument("--opac-reg", type=float, default=0.01)
    ap.add_argument("--scale-reg", type=float, default=0.01)
    ap.add_argument("--appearance", choices=["off", "gain_bias", "affine"],
                    default="off",
                    help="per-training-image photometric correction; held-out "
                         "views always render with the identity transform")
    ap.add_argument("--lr-appearance", type=float, default=1e-3)
    ap.add_argument("--appearance-reg", type=float, default=1e-2)
    ap.add_argument("--lr-means-end", type=float, default=2e-6)
    ap.add_argument("--lr-scene-scaled", action=argparse.BooleanOptionalAction,
                    default=True)
    # Opacity 5e-2 and SH DC 5e-3 (were 1e-2 and 2.5e-3): +1.4 to +4.5 dB at
    # 500-15000 steps on all 8 NeRF-synthetic validation scenes, every scene
    # up (bench/results/shortbudget/LOG.md). The slow opacity rate is what
    # made PSNR fall from 500 to 1000 steps on ficus and mic (validation split).
    ap.add_argument("--lr-opac", type=float, default=5e-2)
    ap.add_argument("--lr-scales", type=float, default=5e-3)
    ap.add_argument("--lr-scales-end", type=float, default=None,
                    help="decay the scales LR exponentially to this by the last "
                         "step; unset keeps it constant")
    ap.add_argument("--lr-quats", type=float, default=1e-3)
    ap.add_argument("--lr-sh-dc", type=float, default=5e-3,
                    help="SH DC colour; bands 1-3 use this / --sh-lr-div")
    ap.add_argument("--init-opacity", type=float, default=None,
                    help="opacity every splat starts at; unset keeps logit -2 "
                         "(0.119)")
    ap.add_argument("--init-scale-mult", type=float, default=1.0,
                    help="multiply every initial splat size by this")
    ap.add_argument("--means-step", choices=["scene", "size"], default="scene",
                    help="scene: one position rate for every splat; size: each "
                         "splat's position step scaled by its size relative to "
                         "the median, clamped to [0.1, 10]")
    ap.add_argument("--late-lr-scale", type=float, default=1.0,
                    help="multiply every LR by this after --late-lr-start")
    ap.add_argument("--late-lr-start", type=float, default=0.85,
                    help="fraction of the run after which --late-lr-scale applies")
    ap.add_argument("--sh-lr-div", type=float, default=20.0)
    ap.add_argument("--sh-warmup", type=int, default=1000,
                    help="steps per SH band; 0 disables warmup")
    ap.add_argument("--grow", action="store_true", default=True)
    ap.add_argument("--no-grow", dest="grow", action="store_false")
    ap.add_argument("--start-active", type=int, default=None,
                    help="splats active at step 1 under --grow (default half the "
                         "budget, at most 50000; a value above the budget is "
                         "clamped); an --init-ply run starts at the file's count "
                         "instead")
    ap.add_argument("--grow-until-frac", type=float, default=0.7)
    ap.add_argument("--relocate-until-frac", type=float, default=0.85)
    # LichtFeld's steps_scaler: scale EVERY schedule together so a short run is
    # a proportional miniature of a long one, not a truncation. Without this,
    # rankings measured on a 1k-step run do not transfer to 10k.
    ap.add_argument("--steps-scaler", type=float, default=1.0)
    ap.add_argument("--selective-adam", action=argparse.BooleanOptionalAction, default=True,
                    help="update only the SH of gaussians the view sees (default); "
                         "--no-selective-adam for dense Adam")
    ap.add_argument("--selective-adam-groups", choices=["all", "sh"], default="sh",
                    help="which parameters --selective-adam skips for hidden "
                         "gaussians: all of them, or only the SH colour")
    ap.add_argument("--selective-adam-steps", choices=["row", "global"], default="global",
                    help="bias-correct each gaussian with its own visible-step "
                         "count, or with the global step count (gsplat)")
    ap.add_argument("--densify-weight",
                    choices=["opacity", "grad", "opacity_grad", "grad_gate",
                             "absgrad"],
                    default="opacity_grad",
                    help="what relocation and growth sample proportional to. "
                         "'opacity' is the 3DGS-MCMC policy; 'grad' is ADC's "
                         "screen-space positional gradient; 'opacity_grad' is "
                         "their product; 'grad_gate' restricts opacity "
                         "sampling to the top --densify-gate-frac by gradient, "
                         "which is closer to what ADC actually does.")
    ap.add_argument("--cull-tau", type=float, default=0.1,
                    help="bin training renders at alpha >= this instead of 1/255 "
                         "until 80%% of the steps, falling to exact by 90%% "
                         "(SprintGS): fewer tile pairs to sort and blend. At 0.1, "
                         "the 8 NeRF-synthetic scenes train 14%% faster at 2,000 "
                         "and 7,000 steps for the same PSNR (+0.01 and +0.05 dB). "
                         "0 is exact throughout; evaluation is always exact.")
    ap.add_argument("--relocate-sample-position", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="place each relocated or grown copy at a draw from its own "
                         "gaussian instead of exactly on its target (arXiv "
                         "2610.13541). On the 8 NeRF-synthetic scenes (validation "
                         "views) +0.58 dB at 2,000 steps and +0.26 dB at 7,000, "
                         "every scene better at both. --no-relocate-sample-position "
                         "is the 3DGS-MCMC placement.")
    ap.add_argument("--filter-3d", action="store_true",
                    help="Mip-Splatting's 3D smoothing filter: band-limit each "
                         "gaussian to the sampling rate of the views that see "
                         "it. Unlike --antialias this is view-independent, so "
                         "it is BAKED INTO THE EXPORTED PLY and any viewer "
                         "renders it correctly without cooperation.")
    ap.add_argument("--filter-3d-every", type=int, default=0,
                    help="steps between recomputing the 3D filter; 0 means use "
                         "--relocate-every. Gaussians move under MCMC "
                         "relocation, so a filter computed once at init goes "
                         "stale, but recomputing every step is waste.")
    ap.add_argument("--antialias", action="store_true",
                    help="Mip-Splatting / gsplat antialiased rasterisation: "
                         "rescale opacity so the low-pass dilation preserves "
                         "energy instead of eroding sub-pixel gaussians. "
                         "Matters most when render and training resolution "
                         "differ, which --num-downscales makes the default.")
    ap.add_argument("--num-downscales", type=int, default=None,
                    help="start training at 1/2^N resolution and double on "
                         "--resolution-schedule. 0 disables (full res throughout). "
                         "Default 2, or 0 with --init-ply: coarse-to-fine is a "
                         "curriculum for a random init, and blurs a trained model.")
    ap.add_argument("--resolution-schedule", type=int, default=None,
                    help="steps between resolution doublings. Default steps//3, "
                         "so full resolution is reached two thirds through. "
                         "--steps-scaler scales this too, explicit value "
                         "included, so a scaled run keeps the same curriculum "
                         "in proportion.")
    ap.add_argument("--seed", type=int, default=0,
                    help="seeds torch RNG. Use the SAME seed on both arms of an "
                         "A/B so they share draws and only the tested variable "
                         "differs; atomics still make runs non-bit-reproducible.")
    ap.add_argument("--densify-gate-frac", type=float, default=0.30,
                    help="grad_gate: fraction of gaussians, by gradient, that "
                         "are eligible densification targets.")
    ap.add_argument("--fused-adam", action="store_true", default=True,
                    help="Adam in one Metal pass instead of torch's five (2.2x)")
    ap.add_argument("--no-fused-adam", dest="fused_adam", action="store_false")
    ap.add_argument("--viewer", action="store_true",
                    help="watch training live in the browser (needs the [viewer] "
                         "extra). The benchmark harness refuses such runs: preview "
                         "renders share the GPU with training.")
    ap.add_argument("--viewer-host", default="127.0.0.1",
                    help="0.0.0.0 serves the preview to the network")
    ap.add_argument("--viewer-port", type=int, default=8080)
    ap.add_argument("--viewer-budget", type=float, default=0.10,
                    help="largest share of wall-clock the preview may take while "
                         "training runs; adjustable in the browser")
    ap.add_argument("--out", default=None)
    ap.add_argument("--report", default=None,
                    help="write the resolved config, env and metrics as JSON. "
                         "Benchmarks must read this instead of parsing stdout.")
    ap.add_argument("--export", default=None,
                    help="write the trained scene here: a .ply, or an .spz (lossy, "
                         "about a tenth of the size, opens in web viewers)")
    ap.add_argument("--init-ply", default=None, metavar="PATH",
                    help="start from the splats in this .ply or .spz instead of "
                         "the scene's points: a new run, with a fresh optimiser "
                         "and the schedules from step 0, except that SH warmup "
                         "starts at the bands the file has and --num-downscales "
                         "defaults to 0. Above --budget the most opaque are kept; "
                         "an unset --budget grows to the file's count rather than "
                         "drop any.")
    ap.add_argument("--export-every", type=int, default=0,
                    help="also write a snapshot ply every N steps, named "
                         "<export>.stepNNNNNN.ply. Used to build the wall-clock "
                         "convergence comparison: the checkpoint's mtime gives "
                         "its real elapsed time, which beats interpolating from "
                         "the step count when per-step cost is not constant.")
    ap.add_argument("--checkpoint", default=None, metavar="PATH",
                    help="write the whole training state here when the run ends, as "
                         "a .pt: parameters, optimiser moments, schedule position, "
                         "densification state and random streams. --resume "
                         "continues from one; a .ply holds the parameters only.")
    ap.add_argument("--checkpoint-every", type=int, default=0, metavar="N",
                    help="also write one every N steps, named like --checkpoint "
                         "with .stepNNNNNN.pt in place of its suffix (run.pt -> "
                         "run.step005000.pt). --steps-scaler scales it.")
    ap.add_argument("--resume", default=None, metavar="PATH",
                    help="continue the run that wrote this checkpoint, from the step "
                         "after it. Give the command that run was given: output "
                         "flags may change, and any other difference is refused.")
    args = ap.parse_args()
    if not args.blender and not (args.colmap and args.images):
        ap.error("need --blender, or --colmap with --images")
    if args.viewer:
        from metal_gauss.viewer import import_viser
        import_viser()                  # before a scene load, not after it
    budget_was_auto = args.budget is None
    start_active_given = args.start_active is not None
    if args.num_downscales is None:
        args.num_downscales = 0 if args.init_ply else 2
        if args.init_ply:
            print("num_downscales 0 (--init-ply: a trained model starts at full resolution)")
    try:
        resolved = resolve_training_schedule(
            steps=args.steps,
            steps_scaler=args.steps_scaler,
            budget=args.budget,
            start_active=args.start_active,
            relocate_every=args.relocate_every,
            eval_every=args.eval_every,
            sh_warmup=args.sh_warmup,
            resolution_schedule=args.resolution_schedule,
            filter_3d_every=args.filter_3d_every,
            export_every=args.export_every,
            checkpoint_every=args.checkpoint_every,
        )
    except ValueError as e:
        ap.error(str(e))

    for name, value in resolved.items():
        setattr(args, name, value)

    if budget_was_auto:
        print(f"budget {args.budget:,} (auto, from {args.steps} steps)")
    ck = None
    if args.resume:
        try:
            ck = read_checkpoint(args.resume)
            ck_init, ck_step, ck_config = ck["init"], ck["step"], ck["config"]
        except Exception as e:          # missing, not a checkpoint, or incomplete
            ap.error(f"--resume {args.resume}: {e!r}" if isinstance(e, KeyError)
                     else f"--resume {args.resume}: {e}")
    if args.init_ply:
        # Read before the scene loads, so a wrong path costs a second. The
        # auto budget is tuned for a random init, and is no reason to drop
        # splats from a model: unset, it grows to hold the whole file.
        #
        # A resume takes the count the first part saw, from its checkpoint: it
        # never reads the file, so it must not need it, nor need it unchanged.
        n_file = None
        if ck is not None:
            if ck_init.get("source") == "file":
                n_file = ck_init["splats"]
        else:
            try:
                n_file = splat_count(args.init_ply)
            except Exception as e:          # missing, not a splat file, malformed
                ap.error(f"--init-ply {args.init_ply}: {e}")
        if budget_was_auto and n_file is not None and n_file > args.budget:
            args.budget = n_file
            print(f"budget {args.budget:,} (the --init-ply file's count, above the auto budget)")
        if n_file is not None:
            kept = min(n_file, args.budget)
            if args.grow and start_active_given and args.start_active != kept:
                print(f"the capacity ramp starts at the file's {kept:,} splats, "
                      f"not --start-active {args.start_active:,}")
    if args.colmap and not args.blender and not args.init_ply and args.grow \
            and not start_active_given:
        # The SfM points sit in the first rows, and growth overwrites every
        # row the ramp has not reached: start with all of them. Resolved here,
        # before train(), so the report, the ETA and a resume all see it.
        from metal_gauss.colmap import point_count
        try:
            n_points = point_count(args.colmap)
        except (OSError, struct.error) as e:
            ap.error(f"--colmap {args.colmap}: {e}")
        start = sfm_start_active(args.start_active, args.budget, n_points)
        if start != args.start_active:
            print(f"the capacity ramp starts with all {start:,} SfM points"
                  if start == n_points else
                  f"the capacity ramp starts with {start:,} of the {n_points:,} SfM "
                  f"points (half the budget)")
            args.start_active = start
    if args.checkpoint_every and not args.checkpoint:
        ap.error("--checkpoint-every needs --checkpoint PATH to name the files")
    if ck is not None:
        # Checked here, against everything main() resolved, before a scene
        # loads. A resume under other settings would not continue the run: it
        # would be some third run that starts from the checkpoint's state, and
        # its numbers would be credited to the settings it did not run under.
        bad = resume_mismatches(ck_config, resume_config(args))
        if bad:
            ap.error("--resume: these settings differ from the run that wrote the "
                     "checkpoint, so this would not continue it:\n  " + "\n  ".join(bad))
        if ck_step >= args.steps:
            ap.error(f"--resume: the checkpoint is at step {ck_step}, the end of this "
                     f"{args.steps}-step run, so there is nothing left to resume. To train "
                     f"further, start a new run from its export with --init-ply.")
        del ck
    if args.steps_scaler != 1.0:
        print(f"steps_scaler {args.steps_scaler}: {args.steps} steps, relocate every "
              f"{args.relocate_every}, eval every {args.eval_every}, "
              f"resolution every {args.resolution_schedule}, "
              f"sh warmup {args.sh_warmup}")
    train(args)


if __name__ == "__main__":
    main()
