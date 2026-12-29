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

| idea | variant | steps | mean gain | 95% interval | worst scene | verdict |
|---|---|---|---|---|---|---|
