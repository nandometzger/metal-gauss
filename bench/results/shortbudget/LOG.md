# Short-budget experiments

Design: `docs/superpowers/specs/2026-12-29-short-budget-design.md`.
Plan: `docs/superpowers/plans/2026-12-29-short-budget.md`.

Every row is an 8-scene `bench/nerf_synthetic_sweep.py` run, scored on the
**validation** split (100 views per scene), seed 0, 800 px, compared with the
unchanged trainer at the same steps by `bench/paired.py`. Adoption rule: the
8-scene mean gain's paired 95% interval excludes zero, and no scene loses more
than 0.3 dB; a scene below that bar in a variant whose interval passes is
re-run three more times on both sides and judged on the mean of all runs
(decided after the A/A run below; `bench/paired.py --confirm`). None of the
screens below needed it.

Machine: MacBook Air (Mac17,3), Apple M5, 24 GB, fanless. Daytime runs; the
laptop was not otherwise idle, so wall-clock here is indicative only.

## Controls and noise floor

Unchanged trainer at commit 0824a6e (every new option at its default, so
the defaults before 5e79f64: opacity rate 1e-2, SH DC rate 2.5e-3). **These
controls are on the old defaults**: `bench/paired.py` refuses to pair them
with a run at today's defaults, and later work uses the `v2control_*` runs
below. PSNR on the validation split, dB; training time per scene in seconds
(the first scene of every sweep, chair, carries about 5 s of warm-up).

| run | steps | chair | drums | ficus | hotdog | lego | materials | mic | ship | mean | train s/scene |
|---|---|---|---|---|---|---|---|---|---|---|---|
| control_500 | 500 | 22.71 | 19.07 | 21.98 | 25.28 | 20.73 | 20.41 | 25.28 | 20.45 | **21.99** | 6.0 |
| control_1000 | 1000 | 22.89 | 21.51 | 19.50 | 31.29 | 24.27 | 21.26 | 22.73 | 24.93 | **23.55** | 18.4 |
| control_1000_b | 1000 | 22.73 | 21.47 | 19.47 | 31.26 | 24.32 | 21.27 | 22.36 | 24.92 | **23.48** | 18.4 |
| control_2000 | 2000 | 27.69 | 23.74 | 24.34 | 33.79 | 27.22 | 23.98 | 28.22 | 27.12 | **27.01** | 34.1 |

The 1000-step dip is there on the validation split too: ficus 21.98 -> 19.50
and mic 25.28 -> 22.73 from 500 to 1000 steps, where `auto_budget` goes from
30k to 100k splats.

### Noise floor (A/A)

`bench/paired.py control_1000.json control_1000_b.json`, the same command at
the same seed run twice:

    mean -0.07 dB  [-0.19, +0.04]  worst mic -0.37
    chair -0.16  drums -0.04  ficus -0.03  hotdog -0.03  lego +0.04
    materials +0.01  mic -0.37  ship -0.01

The interval includes zero, as it should. But one scene moved 0.37 dB between
identical runs (the Metal kernels are not bit-deterministic), which is more
than the adoption rule's 0.3 dB per-scene allowance. The rule was amended for
this: a scene below the bar is confirmed with three more runs per side before
it blocks.

Repeats at the other rungs show the noise is specific to 1000 steps:

| A/A pair | mean | 95% interval | worst scene |
|---|---|---|---|
| control_500 vs control_500_b | -0.01 | [-0.04, +0.02] | lego -0.05 |
| control_1000 vs control_1000_b | -0.07 | [-0.19, +0.04] | mic -0.37 |
| control_2000 vs control_2000_b | -0.04 | [-0.11, +0.03] | lego -0.14 |

At 1000 steps the run has just jumped from 30k to 100k splats, and the two
scenes that dip there (ficus, mic) are also the least repeatable: the first
learning-rate variant moved ficus by -3.3 dB and mic by +3.7 dB.

## Screening

Each variant against the control at the same steps. "passes" is the adoption
rule as written (interval excludes zero, no scene below -0.3 dB); train is
seconds per scene, variant vs control.

| idea | variant | steps | mean gain (dB) | 95% interval | worst scene | train s | rule |
|---|---|---|---|---|---|---|---|
| capacity | `B30k_1000` budget=30000 | 1000 | +1.12 | [-1.09, +3.33] | hotdog -1.66 | 11.3 vs 18.4 | fails |
| capacity | `B50k_1000` budget=50000 | 1000 | +1.31 | [-0.44, +3.06] | hotdog -0.79 | 13.2 vs 18.4 | fails |
| capacity | `SA100k_1000` start-active=100000 | 1000 | -9.68 | [-12.01, -7.36] | hotdog -14.33 | 18.5 vs 18.4 | fails |
| capacity | `B30k_2000` budget=30000 | 2000 | -0.30 | [-1.47, +0.87] | ship -1.75 | 20.6 vs 34.1 | fails |
| capacity | `B50k_2000` budget=50000 | 2000 | +0.07 | [-0.70, +0.85] | ship -0.91 | 24.4 vs 34.1 | fails |
| capacity | `SA100k_2000` start-active=100000 | 2000 | -9.66 | [-11.22, -8.10] | mic -13.17 | 34.0 vs 34.1 | fails |
| learning rates | `L1_1000` lr-scales=0.02 lr-scales-end=0.005 | 1000 | +0.23 | [-1.39, +1.84] | ficus -3.29 | 18.6 vs 18.4 | fails |
| learning rates | `L2_1000` lr-opac=0.025 | 1000 | +3.90 | [+1.67, +6.13] | ship +0.76 | 14.8 vs 18.4 | passes |
| learning rates | `L3_1000` lr-sh-dc=0.005 | 1000 | +0.62 | [-0.12, +1.37] | hotdog -0.39 | 19.1 vs 18.4 | fails |
| learning rates | `L4_1000` lr-scales=0.02 lr-scales-end=0.005 lr-opac=0.025 lr-sh-dc=0.005 | 1000 | +3.28 | [+1.84, +4.71] | ship +1.52 | 17.0 vs 18.4 | passes |
| learning rates | `L5_1000` lr-scales=0.02 lr-scales-end=0.005 lr-opac=0.025 lr-sh-dc=0.005 late-lr-scale=0.1 | 1000 | +2.85 | [+1.57, +4.14] | ship +1.40 | 17.0 vs 18.4 | passes |
| learning rates | `L2_500` lr-opac=0.025 | 500 | +0.81 | [+0.38, +1.24] | drums -0.13 | 5.6 vs 6.0 | passes |
| learning rates | `L2_2000` lr-opac=0.025 | 2000 | +2.14 | [+1.09, +3.18] | ship +0.57 | 28.6 vs 34.1 | passes |
| learning rates | `L2o05_1000` lr-opac=0.05 | 1000 | +4.30 | [+1.90, +6.70] | ship +1.03 | 14.4 vs 18.4 | passes |
| capacity | `SA100k_L2_1000` start-active=100000 lr-opac=0.025 | 1000 | -3.68 | [-4.86, -2.51] | chair -5.81 | 17.7 vs 18.4 | fails |
| learning rates | `L2o10_1000` lr-opac=0.1 | 1000 | +4.39 | [+1.98, +6.81] | ship +1.35 | 13.7 vs 18.4 | passes |
| learning rates | `L2o05_500` lr-opac=0.05 | 500 | +1.13 | [+0.59, +1.67] | drums -0.14 | 5.4 vs 6.0 | passes |
| learning rates | `L2o05_2000` lr-opac=0.05 | 2000 | +2.63 | [+1.31, +3.95] | hotdog +0.60 | 28.0 vs 34.1 | passes |
| position steps | `MS_500` means-step=size | 500 | +0.12 | [+0.03, +0.20] | mic +0.02 | 6.2 vs 6.0 | passes |
| capacity (on 5e-2) | `o5_B100k_500` lr-opac=0.05 budget=100000 | 500 | +1.51 | [+0.95, +2.08] | ship +0.41 | 7.5 vs 5.4 | passes |
| capacity (on 5e-2) | `o5_B50k_1000` lr-opac=0.05 budget=50000 | 1000 | -1.08 | [-1.54, -0.62] | lego -1.92 | 11.4 vs 14.4 | fails |
| capacity (on 5e-2) | `o5_B50k_2000` lr-opac=0.05 budget=50000 | 2000 | -1.03 | [-1.56, -0.50] | lego -2.47 | 21.9 vs 28.0 | fails |
| position steps (on 5e-2) | `o5_MS_500` lr-opac=0.05 means-step=size | 500 | -0.15 | [-0.45, +0.16] | mic -0.93 | 5.6 vs 5.4 | fails |
| position steps (on 5e-2) | `o5_MS_1000` lr-opac=0.05 means-step=size | 1000 | -0.11 | [-0.20, -0.02] | lego -0.24 | 14.7 vs 14.4 | fails |
| position steps (on 5e-2) | `o5_MS_2000` lr-opac=0.05 means-step=size | 2000 | -0.08 | [-0.14, -0.02] | chair -0.23 | 29.4 vs 28.0 | fails |
| initial state (on 5e-2) | `o5_IO05_1000` lr-opac=0.05 init-opacity=0.05 | 1000 | -0.15 | [-0.30, -0.00] | chair -0.43 | 13.8 vs 14.4 | fails |
| initial state (on 5e-2) | `o5_IO30_1000` lr-opac=0.05 init-opacity=0.3 | 1000 | -0.75 | [-1.19, -0.31] | ficus -1.60 | 14.2 vs 14.4 | fails |
| initial state (on 5e-2) | `o5_IO50_1000` lr-opac=0.05 init-opacity=0.5 | 1000 | -0.73 | [-1.11, -0.35] | ficus -1.36 | 14.1 vs 14.4 | fails |
| initial state (on 5e-2) | `o5_IS05_1000` lr-opac=0.05 init-scale-mult=0.5 | 1000 | +0.12 | [-0.30, +0.53] | hotdog -0.51 | 13.7 vs 14.4 | fails |
| initial state (on 5e-2) | `o5_IS20_1000` lr-opac=0.05 init-scale-mult=2.0 | 1000 | -2.79 | [-4.74, -0.83] | mic -8.25 | 14.1 vs 14.4 | fails |
| learning rates (on 5e-2) | `o5_L3_1000` lr-opac=0.05 lr-sh-dc=0.005 | 1000 | +0.20 | [+0.09, +0.31] | ficus +0.07 | 14.3 vs 14.4 | passes |
| capacity (on 5e-2) | `o5_B50k_500` lr-opac=0.05 budget=50000 | 500 | +0.82 | [+0.43, +1.22] | materials +0.27 | 6.0 vs 5.4 | passes |
| learning rates (on 5e-2) | `o5_L3_500` lr-opac=0.05 lr-sh-dc=0.005 | 500 | +0.30 | [+0.12, +0.48] | ship +0.03 | 5.4 vs 5.4 | passes |
| learning rates (on 5e-2) | `o5_L3_2000` lr-opac=0.05 lr-sh-dc=0.005 | 2000 | +0.27 | [+0.16, +0.38] | drums +0.11 | 28.0 vs 28.0 | passes |

Rows marked "(on 5e-2)" are compared with the opacity-rate-5e-2 run at the
same steps (`L2o05_<steps>`), not with the unchanged trainer: once that rate
had passed, the unchanged trainer's 1000-step regime was one the rate change
leaves behind. The dip goes with it (capacity, below), and so does the A/A
noise, as measured afterwards on the new defaults (`v2control_1000` against
`v2control_1000_b`: worst scene 0.12 dB, against 0.37 on the old ones).

### Reading

* **Opacity learning rate 2.5e-2 (`L2`) passes at all three rungs**, with
  every scene gaining at 1000 and 2000 steps and the worst at 500 (drums
  -0.13) inside the A/A noise there. It is also faster (14.8 vs 18.4 s per scene
  at 1000 steps); not yet measured why, the guess is fewer half-transparent
  splats and so fewer tile intersections. At 1000 steps it scores 27.45, above
  the unchanged trainer at 2000 (27.01).
* Adding the faster, decaying scales rate (`L1`) costs ficus about 3 dB, both
  alone and on top of `L2` (`L4` vs `L2`: -0.62, ficus -3.04); the late
  0.1x drop (`L5`) costs a further 0.4 at 1000 steps.
* **Every splat active from step 0 (`SA100k`) collapses** to 13.9 dB at 1000
  steps and 17.4 at 2000, on every scene. spirula-studio trains 100k
  splats active from step 0 to 23.8 dB on lego at 500 steps, so this is a
  weakness of this trainer, not of the setting.
* Capacity: on the old rate fewer splats help ficus and mic (+4 to +5 dB at
  1000) and cost hotdog, lego and ship; neither 30k nor 50k passes. On the
  5e-2 rate fewer splats lose everywhere (50k: -1.1 at 1000 and -1.0 at
  2000), so the 1000-step dip was the opacity rate, not `auto_budget`.
  More splats at 500 steps (100k: +1.51 at equal steps) cost 39% more time,
  and at equal time tie the 30k base run for 700 steps (24.63 vs 24.64 at
  7.5 s per scene, `o5_t700`). 50k at 500 steps is perhaps +0.4 at equal time
  by interpolating between 500 and 700 steps: too small and too indirect to
  change `auto_budget` on. **No capacity change.**
* Opacity rate: 5e-2 beats 2.5e-2 at every rung (+0.32, +0.41, +0.50) and
  1e-1 is flat against 5e-2 (+0.09 at 1000). 5e-2 is the lowest rate on the
  plateau.
* **Colour rate 5e-3 on the 5e-2 base passes at all three rungs** (+0.30,
  +0.20, +0.27, every scene up). On the old base it did not (+0.62 at 1000,
  hotdog -0.39), another reading confounded by the 1000-step regime.
* Size-scaled position steps: +0.12 at 500 on the old base, -0.15, -0.11 and
  -0.08 on the 5e-2 base. Rejected.
* Initial state: opacity 0.05, 0.3 and 0.5 all lose to 0.119 (-0.15, -0.75,
  -0.73), size x0.5 is mixed (+0.12, hotdog -0.51), x2 loses badly (-2.79,
  mic -8.25). The defaults stay.

### The combination

`lr-opac 5e-2` + `lr-sh-dc 5e-3` (`o5_L3_<steps>`) against the unchanged
trainer:

| steps | control | combination | gain | 95% interval | worst scene |
|---|---|---|---|---|---|
| 500 | 21.99 | 23.42 | +1.43 | [+0.94, +1.91] | drums +0.36 |
| 1000 | 23.55 | 28.06 | +4.51 | [+2.14, +6.88] | ship +1.27 |
| 2000 | 27.01 | 29.92 | +2.90 | [+1.59, +4.21] | ship +1.14 |

Confirmed at longer runs against controls at the same steps (`control_N`,
`combo_N`); the bar there was no fall of the mean beyond the 2000-step A/A
interval width (0.14 dB):

| steps | control | combination | gain | 95% interval | worst scene | train s, combination vs control |
|---|---|---|---|---|---|---|
| 4000 | 29.33 | 32.08 | +2.76 | [+1.29, +4.23] | ship +0.96 | 59.7 vs 65.6 |
| 7000 | 30.73 | 33.04 | +2.31 | [+0.85, +3.76] | drums +0.72 | 119.3 vs 115.2 |
| 15000 | 32.21 | 33.57 | +1.36 | [+0.25, +2.48] | hotdog -0.01 | 265.3 vs 267.3 |

Every scene gains at every rung but one (hotdog at 15000, -0.01). Adopted as
the defaults.

## Why every-splat-from-step-0 collapses

lego, 1000 steps, all 100k splats active from step 0 (`start_active` =
budget), one run each through `bench/runner.py`:

| run | split | PSNR |
|---|---|---|
| main before this work (2432bb2), with the ramp | test | 23.76 |
| main before this work, no ramp | test | 13.06 |
| this branch at defaults (0824a6e), with the ramp | test | 23.75 |
| this branch at defaults, no ramp | test | 13.07 |
| no ramp, exploration noise off | val | 13.26 |
| no ramp, opacity regulariser off | val | 12.24 |
| no ramp, relocation off | val | 13.56 |
| no ramp, the `L4` rates (scales 2e-2 to 5e-3, opacity 2.5e-2, SH DC 5e-3) | val | 14.64 |
| **no ramp, initial opacity 0.05** | val | **23.06** |

The collapse predates this work, and only the initial opacity fixes it:
100k splats at opacity 0.119 fill the cube with a fog the optimiser cannot
clear. The ramp hides it by activating half the splats at first. With the
faster opacity rate the fog clears partly (19.87 at 1000 steps, 8 scenes).
Screened on the new defaults (commit 5e79f64) against the combination
runs `o5_L3_<steps>`, every splat active from step 0 at initial opacity 0.05
(`NR_<steps>`) no longer collapses, but does not beat the ramp:

| steps | mean | 95% interval | worst scene |
|---|---|---|---|
| 500 | -0.72 | [-1.69, +0.25] | mic -3.50 |
| 1000 | -0.05 | [-0.16, +0.06] | lego -0.25 |
| 2000 | -0.11 | [-0.27, +0.05] | lego -0.50 |

The ramp stays.

The same runs check that this branch at its old defaults is the old
trainer: lego at 500 steps scores 20.47 against 20.50 on the code before
it, and the resolved settings differ only by the new options' keys.

## Controls at the new defaults

The trainer at 5e79f64, where the two rates are the defaults, nothing in
`--set`. Future screens pair with these; `bench/paired.py` refuses the
`control_*` runs above for that, since their trainer ran other rates.

| run | steps | chair | drums | ficus | hotdog | lego | materials | mic | ship | mean | train s/scene |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v2control_500 | 500 | 24.10 | 19.44 | 23.21 | 27.82 | 22.82 | 21.98 | 26.35 | 21.65 | **23.42** | 4.9 |
| v2control_1000 | 1000 | 29.86 | 23.42 | 28.51 | 33.34 | 28.78 | 24.90 | 29.52 | 26.10 | **28.05** | 11.3 |
| v2control_1000_b | 1000 | 29.83 | 23.44 | 28.53 | 33.31 | 28.66 | 24.93 | 29.54 | 26.18 | **28.05** | 13.0 |
| v2control_2000 | 2000 | 31.95 | 25.40 | 29.66 | 34.95 | 31.40 | 26.69 | 31.16 | 28.30 | **29.94** | 26.7 |

They reproduce the combination runs that set the same rates by `--set`
(23.42, 28.06, 29.92). A/A at 1000 steps:

    mean -0.00 dB  [-0.05, +0.05]  worst lego -0.12
    chair -0.03  drums +0.02  ficus +0.01  hotdog -0.03  lego -0.12
    materials +0.03  mic +0.02  ship +0.08

Inside the 0.3 dB per-scene bar, unlike the old defaults' 0.37 on mic.
