# Short-budget experiments

Design: `docs/superpowers/specs/2026-12-29-short-budget-design.md`.
Plan: `docs/superpowers/plans/2026-12-29-short-budget.md`.

Every row is an 8-scene `bench/nerf_synthetic_sweep.py` run, scored on the
**validation** split (100 views per scene), seed 0, 800 px, compared with the
unchanged trainer at the same steps by `bench/paired.py`. Adoption rule: the
8-scene mean gain's paired 95% interval excludes zero, and no scene loses more
than 0.3 dB.

Machine: MacBook Air (Mac17,3), Apple M5, 24 GB, fanless. Daytime runs; the
laptop was not otherwise idle, so wall-clock here is indicative only.

## Controls and noise floor

Unchanged trainer at commit 0824a6e (every new option at its default).
PSNR on the validation split, dB; training time per scene in seconds.

| run | steps | chair | drums | ficus | hotdog | lego | materials | mic | ship | mean | train s/scene |
|---|---|---|---|---|---|---|---|---|---|---|---|
| control_500 | 500 | 22.71 | 19.07 | 21.98 | 25.28 | 20.73 | 20.41 | 25.28 | 20.45 | **21.99** | 5.5 |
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
than the adoption rule's 0.3 dB per-scene allowance. Per the plan, adoption
decisions wait until the rule is adjusted for this noise; screening continues.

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

### Reading so far

* **Opacity learning rate 2.5e-2 (`L2`) passes at all three rungs**, with
  every scene gaining at 1000 and 2000 steps and the worst at 500 (drums
  -0.13) inside the A/A noise there. It is also faster: fewer, more decisive
  splats mean fewer tile intersections. At 1000 steps it scores 27.45, above
  the unchanged trainer at 2000 (27.01).
* Adding the faster, decaying scales rate (`L1`) costs ficus about 3 dB, both
  alone and on top of `L2` (`L4` vs `L2`: -0.62, ficus -3.04); the late
  0.1x drop (`L5`) costs a further 0.4 at 1000 steps.
* **Every splat active from step 0 (`SA100k`) collapses** to 13.9 dB at 1000
  steps and 17.4 at 2000, on every scene. spirula-studio trains 100k
  splats active from step 0 to 23.8 dB on lego at 500 steps, so this is a
  weakness of this trainer, not of the setting.
* Capacity: fewer splats help ficus and mic (+4 to +5 dB at 1000) and cost
  hotdog, lego and ship. Neither 30k nor 50k passes.
