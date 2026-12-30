"""CPU-only tests for the trainer's step-dependent schedule resolution."""

from __future__ import annotations

import pytest

from metal_gauss.schedule import (EXACT_CULL_TAU, cull_tau, default_start_active,
                                   format_duration, remaining_s, resolve_training_schedule)


def _resolve(**overrides):
    values = {
        "steps": 30_000,
        "steps_scaler": 0.1,
        "budget": None,
        "start_active": 150_000,
        "relocate_every": 100,
        "eval_every": 1_000,
        "sh_warmup": 1_000,
        "resolution_schedule": None,
        "filter_3d_every": 0,
        "export_every": 0,
        "checkpoint_every": 0,
    }
    values.update(overrides)
    return resolve_training_schedule(**values)


# ------------------------------------------------------------------- the ETA

def _eta(**overrides):
    """A flat run by default: constant resolution, constant capacity, no evals."""
    values = {
        "steps": 1_000, "recent_step_s": 0.01, "eval_every": 10_000, "eval_s": 0.0,
        "num_downscales": 0, "resolution_schedule": 1_000, "grow": False,
        "start_active": 50_000, "budget": 100_000, "grow_until_frac": 0.7,
    }
    values.update(overrides)
    step = values.pop("step")
    return remaining_s(step, **values)


def test_a_flat_run_is_just_the_steps_that_are_left():
    assert _eta(step=0) == pytest.approx(10.0)
    assert _eta(step=900) == pytest.approx(1.0)


def test_the_last_step_has_nothing_left():
    assert _eta(step=1_000) == 0.0


def test_coarse_to_fine_makes_the_early_steps_a_bad_guide():
    """Training starts downscaled, so a flat guess is wildly optimistic.

    Steps 1-999 run at level 2, 1000-1999 at level 1 and the rest at full size,
    and a level costs half the next one, so from step 10 the work left is
    (989/4 + 1000/2 + 1001) / (1/4) = 6993 steps at the current price.
    """
    eta = _eta(step=10, steps=3_000, num_downscales=2, resolution_schedule=1_000)
    assert eta == pytest.approx(69.93, abs=0.05)
    assert 2_990 * 0.01 == pytest.approx(29.9), "what a flat guess would have said"


def test_capacity_growth_raises_the_estimate():
    """Splats ramp from 50k to 100k over the first 70% of the run."""
    assert _eta(step=10, grow=True) == pytest.approx(16.17, abs=0.05)


def test_the_evaluations_still_to_come_are_counted():
    """A 200-view eval is not a step; four of them at 20 s is 80 s on top."""
    assert _eta(step=100, steps=2_000, eval_every=500, eval_s=20.0) == pytest.approx(99.0)


def _remaining_by_summing(step, *, steps, recent_step_s, eval_every, eval_s, **schedule):
    """The estimate as first written: a sum over every remaining step."""
    from metal_gauss.schedule import step_cost
    now = step_cost(step, steps=steps, **schedule)
    work = sum(step_cost(s, steps=steps, **schedule) for s in range(step + 1, steps + 1))
    evals = len({s for s in range(step + 1, steps + 1)
                 if (eval_every > 0 and s % eval_every == 0) or s == steps})
    return recent_step_s * work / now + evals * eval_s


@pytest.mark.parametrize("over", [
    {}, {"grow": True}, {"num_downscales": 2, "resolution_schedule": 333},
    {"num_downscales": 2, "resolution_schedule": 333, "grow": True, "eval_every": 250,
     "eval_s": 3.0},
    {"eval_every": 0, "eval_s": 5.0}, {"eval_every": 1_000, "eval_s": 5.0},
])
def test_the_estimate_matches_summing_every_remaining_step(over):
    for step in (0, 1, 10, 332, 333, 500, 999, 1_000):
        values = {"steps": 1_000, "recent_step_s": 0.01, "eval_every": 10_000, "eval_s": 0.0,
                  "num_downscales": 0, "resolution_schedule": 1_000, "grow": False,
                  "start_active": 50_000, "budget": 100_000, "grow_until_frac": 0.7}
        values.update(over)
        want = _remaining_by_summing(step, **values)
        assert _eta(step=step, **over) == pytest.approx(want, rel=1e-9, abs=1e-9), step


def test_the_estimate_costs_the_same_late_and_early_in_a_long_run():
    """The trainer asks every step. Summing the steps left made a 15,000-step
    run spend ~51 s of CPU on its own progress line; with the work per step
    tabulated once, a call is a lookup."""
    import time
    kw = dict(steps=15_000, recent_step_s=0.01, eval_every=15_000, eval_s=1.0,
              num_downscales=2, resolution_schedule=5_000, grow=True,
              start_active=100_000, budget=100_000, grow_until_frac=0.5)
    remaining_s(1, **kw)                         # tabulates the run once
    t = time.perf_counter()
    for step in range(1, 15_001, 15):
        remaining_s(step, **kw)
    assert (time.perf_counter() - t) / 1_000 < 50e-6


def test_an_unknown_step_time_gives_no_estimate():
    assert remaining_s(10, steps=1_000, recent_step_s=0.0, eval_every=100, eval_s=0.0,
                       num_downscales=0, resolution_schedule=1_000, grow=False,
                       start_active=1, budget=1, grow_until_frac=0.7) is None


@pytest.mark.parametrize("seconds, want", [
    (0.4, "0s"), (5.0, "5s"), (65.0, "1m 05s"), (599.0, "9m 59s"), (3725.0, "1h 02m"),
])
def test_format_duration(seconds, want):
    assert format_duration(seconds) == want


def test_steps_scaler_resolves_defaults_from_scaled_steps():
    got = _resolve()

    assert got == {
        "steps": 3_000,
        "budget": 100_000,
        "start_active": 50_000,
        "relocate_every": 10,
        "eval_every": 100,
        "sh_warmup": 100,
        "resolution_schedule": 1_000,
        "filter_3d_every": 0,
        "export_every": 0,
        "checkpoint_every": 0,
    }


def test_steps_scaler_scales_explicit_step_intervals_but_not_budget():
    got = _resolve(budget=500_000, resolution_schedule=2_000,
                   filter_3d_every=250, export_every=100, checkpoint_every=500)

    assert got["steps"] == 3_000
    assert got["budget"] == 500_000
    assert got["resolution_schedule"] == 200
    assert got["filter_3d_every"] == 25
    assert got["export_every"] == 10
    assert got["checkpoint_every"] == 50


def test_zero_intervals_remain_disabled():
    got = _resolve(sh_warmup=0, filter_3d_every=0, export_every=0, checkpoint_every=0)

    assert got["sh_warmup"] == 0
    assert got["filter_3d_every"] == 0
    assert got["export_every"] == 0
    assert got["checkpoint_every"] == 0


def test_unit_scaler_keeps_original_defaults_and_explicit_values():
    got = _resolve(steps_scaler=1.0, resolution_schedule=777,
                   budget=123_000, start_active=100_000, relocate_every=37,
                   eval_every=211,
                   sh_warmup=59, filter_3d_every=31, export_every=43,
                   checkpoint_every=47)

    assert got == {
        "steps": 30_000,
        "budget": 123_000,
        "start_active": 100_000,
        "relocate_every": 37,
        "eval_every": 211,
        "sh_warmup": 59,
        "resolution_schedule": 777,
        "filter_3d_every": 31,
        "export_every": 43,
        "checkpoint_every": 47,
    }


@pytest.mark.parametrize("budget, start", [(1_000_000, 50_000), (500_000, 50_000),
                                           (300_000, 50_000), (100_000, 50_000),
                                           (60_000, 30_000), (30_000, 15_000)])
def test_an_unset_start_is_half_the_budget_and_never_above_50k(budget, start):
    got = _resolve(steps_scaler=1.0, budget=budget, start_active=None)
    assert got["start_active"] == start == default_start_active(budget)


def test_an_unset_start_under_the_auto_budget_starts_small_too():
    got = _resolve(steps=30_000, steps_scaler=1.0, budget=None, start_active=None)
    assert got["budget"] == 500_000
    assert got["start_active"] == 50_000


def test_a_start_the_user_gave_is_kept_even_above_50k():
    got = _resolve(steps_scaler=1.0, budget=300_000, start_active=150_000)
    assert got["start_active"] == 150_000


def test_steps_scaler_must_be_positive_and_finite():
    for value in (0.0, -0.5, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="greater than zero"):
            _resolve(steps_scaler=value)


# ---------------------------------------------------------------- tile culling

def test_culling_is_coarse_early_and_exact_for_the_last_tenth():
    """SprintGS's schedule: tau until 80% of the run, a log-smooth fall to
    1/255 by 90%, then exact -- so the model the run ends on is trained, and
    scored, on the exact footprint."""
    steps = 10_000
    assert cull_tau(1, steps, 0.10) == pytest.approx(0.10)
    assert cull_tau(8_000, steps, 0.10) == pytest.approx(0.10)
    mid = cull_tau(8_500, steps, 0.10)
    assert mid == pytest.approx((0.10 * EXACT_CULL_TAU) ** 0.5)   # halfway in log
    for s in (9_000, 9_001, 9_999, 10_000):
        assert cull_tau(s, steps, 0.10) is None


def test_culling_never_rises_during_a_run():
    steps = 3_000
    taus = [cull_tau(s, steps, 0.05) or EXACT_CULL_TAU for s in range(1, steps + 1)]
    assert all(a >= b for a, b in zip(taus, taus[1:]))
    assert min(taus) == EXACT_CULL_TAU


def test_culling_off_or_no_coarser_than_exact_is_always_exact():
    for tau in (0.0, None, EXACT_CULL_TAU, 1e-4):
        assert all(cull_tau(s, 1_000, tau) is None for s in (1, 500, 1_000))
