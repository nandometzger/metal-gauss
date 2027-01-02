"""Training schedules. Pure arithmetic, no third-party imports.

Kept in its own module precisely because it has no dependencies. The tests that
pin this schedule run in CI on a machine with no GPU and no torch -- CI installs
pytest and nothing else, deliberately, since a CI job that cannot pass is worse
than no CI job. While `auto_budget` lived in train.py those tests had to import
it through a module that imports numpy and torch at load time, so they failed on
every push with ModuleNotFoundError while the other 18 passed.

The rule is measured, and the evidence is in the docstring below rather than in
a commit message, because this is the number a user silently inherits.
"""
from __future__ import annotations

import functools

import math


def _scale_step(value: int, factor: float, *, zero_is_disabled: bool = False) -> int:
    """Scale a step count or interval while preserving disabled zero values."""
    if value == 0 and zero_is_disabled:
        return 0
    return max(1, int(value * factor))


def resolve_training_schedule(*, steps: int, steps_scaler: float,
                              budget: int | None, start_active: int | None,
                              relocate_every: int, eval_every: int,
                              sh_warmup: int, resolution_schedule: int | None,
                              filter_3d_every: int,
                              export_every: int,
                              checkpoint_every: int = 0) -> dict[str, int | float]:
    """Resolve the step-dependent training settings in one place.

    ``--steps-scaler`` is intended to make a short run a proportional miniature
    of a longer run. That means it must be applied before defaults derived from
    the run length, especially ``auto_budget`` and the default resolution
    schedule. Explicit capacity remains an override because it is not a
    step-domain schedule.

    Zero is a meaningful sentinel for ``sh_warmup``, ``filter_3d_every``,
    ``export_every`` and ``checkpoint_every``: it disables that feature or
    requests the corresponding fallback, so those values are not rounded up to
    one.

    A resumed run resolves exactly as the run that wrote its checkpoint did,
    and the trainer refuses it otherwise, so nothing here sees a step offset: a
    resume continues the same schedule rather than starting a shorter one.
    """
    if not math.isfinite(steps_scaler) or steps_scaler <= 0:
        raise ValueError("steps_scaler must be finite and greater than zero")

    resolved_steps = _scale_step(steps, steps_scaler)
    resolved_resolution = (
        _scale_step(resolution_schedule, steps_scaler)
        if resolution_schedule is not None
        else max(1, resolved_steps // 3)
    )
    resolved_budget = auto_budget(resolved_steps) if budget is None else budget

    if start_active is None:
        resolved_start_active = default_start_active(resolved_budget)
    else:
        resolved_start_active = start_active
        if resolved_start_active > resolved_budget:
            # The parameter tensors are preallocated at `budget`; an active
            # count above that would read past the end.
            resolved_start_active = max(1000, resolved_budget // 2)

    return {
        "steps": resolved_steps,
        "budget": resolved_budget,
        "start_active": resolved_start_active,
        "relocate_every": _scale_step(relocate_every, steps_scaler),
        "eval_every": _scale_step(eval_every, steps_scaler),
        "sh_warmup": _scale_step(sh_warmup, steps_scaler,
                                  zero_is_disabled=True),
        "resolution_schedule": resolved_resolution,
        "filter_3d_every": _scale_step(filter_3d_every, steps_scaler,
                                         zero_is_disabled=True),
        "export_every": _scale_step(export_every, steps_scaler,
                                     zero_is_disabled=True),
        "checkpoint_every": _scale_step(checkpoint_every, steps_scaler,
                                         zero_is_disabled=True),
    }


def step_cost(step: int, *, steps: int, num_downscales: int, resolution_schedule: int,
              grow: bool, start_active: int, budget: int, grow_until_frac: float) -> float:
    """Relative cost of one training step: pixels times active splats.

    Both factors are normalised to the end of the run, where the cost is 1.
    They are the trainer's own curriculum: `--num-downscales` starts at
    1/2^N resolution and doubles on `--resolution-schedule`, and `--grow` ramps
    capacity from `--start-active` to `--budget` over the first
    `--grow-until-frac` of the run.

    A downscale level costs HALF the next one, not a quarter, even though it
    has a quarter of the pixels. Measured on lego (600 steps, 30k splats), the
    three levels ran at 13, 28 and 40 ms per step against pixel ratios of
    1:4:16 -- a small frame is bound by dispatch, Adam and Python rather than
    by pixels, so the cost tracks the side length. Scaling by pixels predicted
    208 ms for a step that took 40, and a 2.8x too-long ETA.

    Still an approximation: Adam runs over the whole budget rather than the
    active slice, and the constant differs with splat count and resolution.
    """
    lvl = (max(0, num_downscales - step // max(1, resolution_schedule))
           if num_downscales > 0 else 0)
    pixels = 0.5 ** lvl
    if grow and budget > 0:
        grow_until = max(1, int(grow_until_frac * steps))
        active = start_active + (budget - start_active) * min(1.0, step / grow_until)
        return pixels * active / budget
    return pixels


def remaining_s(step: int, *, steps: int, recent_step_s: float, eval_every: int,
                eval_s: float, **schedule) -> float | None:
    """Seconds of training left, with the curriculum applied. None if not yet known.

    Recent steps set the price of one unit of work and `step_cost` says how many
    units are left, so the constant cancels and nothing needs calibrating. Evals
    are added separately: a 200-view evaluation is not a step.
    """
    if recent_step_s <= 0.0:
        return None
    now = step_cost(step, steps=steps, **schedule)
    if now <= 0.0:
        return None
    if step >= steps:
        return 0.0
    # The trainer asks every step. Summing the steps left each time made a
    # 15,000-step run spend ~51 s of CPU on its progress line, on the thread
    # that feeds the GPU; the cumulative work is tabulated once per run instead.
    cum = _cumulative_cost(steps, **schedule)
    work = cum[steps] - cum[max(step, 0)]
    if eval_every > 0:
        evals = steps // eval_every - max(step, 0) // eval_every + (steps % eval_every != 0)
    else:
        evals = 1
    return recent_step_s * work / now + evals * eval_s


@functools.lru_cache(maxsize=4)
def _cumulative_cost(steps: int, **schedule) -> tuple:
    """cum[s] = the summed step_cost of steps 1..s, for s in 0..steps."""
    out, acc = [0.0], 0.0
    for s in range(1, steps + 1):
        acc += step_cost(s, steps=steps, **schedule)
        out.append(acc)
    return tuple(out)


def format_duration(seconds: float) -> str:
    """A duration for a progress line: 45s, 3m 20s, 1h 04m."""
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m {seconds % 60:02d}s"
    return f"{seconds // 3600}h {seconds % 3600 // 60:02d}m"


START_ACTIVE_CAP = 50_000


def default_start_active(budget: int) -> int:
    """Splats active at step 1 when --start-active is unset.

    Half the budget, and never more than 50k: the rest arrive through the
    growth ramp. A random splat starts at opacity 0.119, and too many at once
    fill the volume with a fog the optimiser clears slowly: all 100k of a
    budget active from step 0 lose 9.7 dB at 1,000 steps
    (bench/results/shortbudget/LOG.md).

    Above that the start count matters little. 8 NeRF-synthetic scenes,
    15,000 steps, validation views, same seed:

        300k from 50k  vs 100k from 50k     +0.32 dB [+0.03, +0.61]   worst ficus -0.10
        300k from 150k vs 100k from 50k     +0.28 dB [-0.02, +0.59]   worst ficus -0.21
        300k from 50k  vs 300k from 150k    +0.03 dB [-0.04, +0.11]

    The 50k start is the one that passed against 100k, and it trains fewer
    splats early on.
    """
    return max(1000, min(START_ACTIVE_CAP, budget // 2))


def sfm_start_active(start_active: int, budget: int, n_points: int) -> int:
    """Start of a run initialised from COLMAP: every SfM point, up to half the budget.

    init_params puts the SfM points in the first rows, and the ramp activates
    rows from the front. grow() fills each inactive row with a copy of a live
    splat, so a point beyond `start_active` is overwritten before it is ever
    trained. The 50k cap is for a random init (see default_start_active);
    a real scene's points are no fog. Mip-NeRF 360 at 7,000 steps and 1M
    splats, one run each, PSNR:

        scene     SfM points   start 50k   start 150k   all points
        kitchen      241,367       27.57        28.76        29.35
        bonsai       206,613       29.41            -        30.79
        counter      155,767       27.64            -        28.07
        garden       138,766       25.85            -        26.16
        room         112,627       30.04            -        30.39

    At most half the budget, so the ramp keeps room to grow. At the 100k
    auto budget kitchen has more points than rows, and starting all 100k
    active scored 26.80 dB against 26.86 from 50k, 30% slower.
    """
    return max(start_active, min(n_points, budget // 2))


def auto_budget(steps: int) -> int:
    """Capacity that suits the step budget.

    8 NeRF-synthetic scenes, validation views, same seed, on the code since
    perf round 2 (bench/results/capacity_val_*.json). Mean PSNR, and minutes
    for all 8 scenes on an M5 MacBook Air:

        steps    100k budget      300k budget      300k - 100k
         7000   33.30 @  9.5     33.86 @ 19.7     +0.56 dB [+0.15, +0.97]
        15000   33.71 @ 21.1     34.03 @ 40.8     +0.32 dB [+0.03, +0.61]
        30000   33.70 @ 46.3     33.91 @ 84.4     +0.21 dB [-0.10, +0.52]

    Capacity is raised where it wins for the same wall-clock, since time is
    what the user is spending. 300k at 15000 steps against 100k at 30000:
    +0.33 dB [+0.04, +0.63], worst scene -0.01, in less time. 300k at 7000
    against 100k at 15000: +0.14 dB [-0.12, +0.40], a tie, so a 7000-step run
    keeps 100k and its speed.

    So the 100k plateau runs to 10000 steps, the trainer's default, and rises
    40 splats a step to 300k at 15000. It holds 300k until the old ramp, which
    is unchanged, passes it at 20000 and reaches the 500k cap at 25000. Only
    the 15000-step point moved on evidence; the budgets between measured
    points are interpolated, and no run one step longer than another costs
    twice the time. 30000 steps keeps 500k, the configuration the calibration
    anchor was measured under (lego, test split: 35.88 dB at 500k against
    35.48 at 300k; 3DGS-MCMC publishes 36.01).
    The table says 30000 steps buy nothing over 15000 at either budget (-0.02
    dB at 100k, -0.12 at 300k): what limits a long run is the schedule, not
    capacity.

    The plateau ended at 10000 once before, which put 300k on a 15000-step
    run. On the code before perf round 2 that lost 3.9 dB on ficus, and 300k
    lost to 100k on lego at every step count up to 7000 (bench/results/
    capacity_sweep.json), so the plateau was moved to 15000. Neither holds
    now. The 7000 row ran on battery power, the others on mains.
    """
    if steps < 1_000:
        # Very short runs want far less capacity than the 100k floor. Measured
        # on all 8 Blender scenes at two step counts, scored on the official
        # test split (bench/results/shortrun_*.json):
        #
        #     steps   100k mean   30k mean   delta   scenes 30k wins   wall
        #       200     11.43       15.65    +4.21        8/8          0.74x
        #       500     18.85       21.53    +2.69        7/8          0.71x
        #
        # Better AND ~27% faster. It flips by 1000 steps (30k 22.89 vs 100k
        # 23.89 on lego), which is where the threshold sits. The one regression
        # is hotdog at 500 steps, -0.66 dB.
        #
        # This is deliberately 8-scene evidence: the same rule inferred from
        # lego alone would have put the threshold at 200, because lego is the
        # scene where the effect is weakest (+0.14 dB at 500 against +8.01 on
        # mic). Capacity effects here vary several-fold between scenes.
        return 30_000
    if steps <= 10_000:
        return 100_000
    if steps <= 15_000:
        return 100_000 + (steps - 10_000) * 40
    return max(300_000, min(500_000, 100_000 + (steps - 15_000) * 40))


# ---------------------------------------------------------------- tile culling

# The rasteriser composites a splat at a pixel only where alpha >= 1/255, and
# binning is exact at that level: a coarser threshold drops (splat, tile) pairs
# whose contribution is faint but not zero.
EXACT_CULL_TAU = 1.0 / 255.0


def cull_tau(step: int, steps: int, tau: float | None) -> float | None:
    """The binning threshold at `step`, or None for exact binning.

    SprintGS (arXiv 2611.33796, F-A): bin at alpha >= tau for most of the run,
    fall log-smoothly to 1/255 between 80% and 90% of the steps, and bin
    exactly for the last 10%, so the model a run ends on is trained, and then
    scored, on its exact footprint. A tau at or below 1/255 is exact throughout.
    """
    if not tau or tau <= EXACT_CULL_TAU:
        return None
    f = step / max(steps, 1)
    if f >= 0.9:
        return None
    if f <= 0.8:
        return float(tau)
    w = (f - 0.8) / 0.1
    return math.exp((1.0 - w) * math.log(tau) + w * math.log(EXACT_CULL_TAU))
