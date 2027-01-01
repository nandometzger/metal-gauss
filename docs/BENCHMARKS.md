# Benchmarks

Full results, protocol and competitor setup. The short version, with the
figure, is in the [README](../README.md).

Every table here is generated from a committed JSON by
`python bench/readme_tables.py`; `--check` fails if any drifts from its data.

# 📊 Benchmarks

Measured on one machine: **Apple M5, 24 GB, macOS 26**. Every number traces to a JSON in
[`bench/results/`](../bench/results/) and a command in [Reproducing](#-reproducing).

> **On timing methodology.** Apple Silicon runs short bursts at a boost clock and settles lower
> under sustained load — the same kernel measured 11.6 ms and 19.8 ms on alternating runs, a 70 %
> swing that once made a no-op change look like a 26 % win here. Every timing below is taken
> after a 2-second sustained-load ramp, which is the clock a real training run actually sees.
> Burst numbers would be up to 40 % more flattering.

> **Selective Adam became the default on 2026-11-04. The tables below predate it and were not
> re-run.** On NeRF-synthetic it changes nothing measurable. Quality was +0.03 dB [−0.04, +0.10]
> over the 8 scenes. Adam takes 1.6 ms either way at 100 k gaussians, and paired wall times moved
> −3 % on mic and +9 % on ship, both inside run-to-run noise. So those tables still describe the
> defaults. A re-run at the new default is in `nerf_synthetic_7000_selective_default.json`; its PSNR
> matches, and its wall times come from a machine running ~30 % slow, so compare PSNR only. Where it
> does matter is a large real capture: on room1 at 600 k, Adam drops 9.60 → 4.75 ms and a 10 k run
> takes 21 % less wall time (head-to-head below). The step-profile table still shows dense Adam.

## Who dominates whom

<!-- BEGIN:dominance -->
Runs of each trainer that a run of metal-gauss at its current defaults dominates (faster **and** better on the same scene), on PSNR / on PSNR and SSIM: [spirula-studio](https://github.com/harry7557558/spirula-studio) **34/48 · 27/48**, [LichtFeld Studio (dev)](https://github.com/MrNeRF/LichtFeld-Studio) **37/38 · 36/38**, [msplat (both variants)](https://github.com/rayanht/msplat) **75/96 · 74/96**, [Brush](https://github.com/ArthurBrussee/brush) **48/48 · 48/48**.

**metal-gauss has the best 8-scene mean at every budget from 30 s to 6 min**, and is level with spirula-studio at 15 min (33.1 against 33.0 dB, inside run-to-run noise). Given 30 min, spirula-studio is ahead: 33.5 dB against 33.1.
<!-- END:dominance -->

Earlier versions of this page had spirula-studio dominated at 45/48: those runs trained it on the
wrong background (see [spirula-studio](#spirula-studio)). Once that was fixed it was ahead of
metal-gauss's previous defaults at every budget, until the
[short-budget defaults](#short-budget-defaults-2026-12-29).

## Watch it converge

Five trainers on lego, same seed cloud, against one clock. Every frame of a panel is a separate
run that had finished by then, timed from launch to exit, so a panel shows what you would have if
you stopped at that moment, never a half-trained checkpoint of a longer run. A run that a longer
run beat to the finish is left out. Each trainer runs its benchmark configuration at every step
count; the camera orbits the scene.

![Side-by-side convergence against wall-clock](https://raw.githubusercontent.com/nandometzger/metal-gauss/main/assets/timelapse.gif)

<!-- BEGIN:timelapse -->
| | longest run | its PSNR | best PSNR | first 25 dB | first 30 dB | first 33 dB | first 35 dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| metal-gauss | 15,000 it, 210 s | 35.15 | 35.15 | **13 s** | **24 s** | **61 s** | **210 s** |
| spirula-studio | 7,000 it, 378 s | **35.95** | **35.95** | 21 s | 52 s | 141 s | 248 s |
| LichtFeld Studio (dev) | 2,000 it, 431 s | 34.21 | 34.21 | 161 s | 224 s | 372 s | — |
| msplat | 20,000 it, 379 s | 19.13 | 24.14 | — | — | — | — |
| Brush | 10,000 it, 321 s | 26.81 | 26.81 | 275 s | — | — | — |

*lego, PSNR over 20 held-out views at 800 px. Every frame of a lane is a separate run, timed from launch to exit; "first 30 dB" is when the first run to reach 30 dB finished, so it is only as fine as the lane's step counts. Best PSNR differs from the longest run's where a trainer got worse with more steps.*
<!-- END:timelapse -->

Build the interactive version with `python bench/compare/build_timelapse_page.py`.

## Apple-Silicon head-to-head

Real capture, 162 images, COLMAP undistorted to PINHOLE so every implementation reads identical
data. Runs sequential, never concurrent.

**room1, 10 000 iterations, 600 k splats, 1600 px:**

| | PSNR | wall |
|---|---:|---:|
| **metal-gauss** (defaults before selective Adam) | **27.62** | **11.9 min** |
| metal-gauss (as published 2026-08-26) | 27.43 | 28.5 min |
| [Brush](https://github.com/ArthurBrussee/brush) ¹ | 27.55 | ~40–44 min |

¹ *Brush's number is from an earlier measurement whose JSON cannot state its own protocol
(`provenance: incomplete`); it is cited as a reference point, not as evidence.*

**Selective Adam, the default since that row,** was measured on the same capture, back to back
against `--no-selective-adam`. It ran on the distorted copy, because the undistorted one above was
staged under `/tmp` and has been purged. The settings were the same: 10 k, 600 k splats, 1600 px.
PSNR went **27.09 → 27.32 dB**, inside the run-to-run spread below, so read it as unchanged. Wall
time went **18.0 → 14.3 min, −21%**. Two 6K displays shared the GPU in both runs, which is why both
are slower than the row above.

**Read this as "matches Brush at roughly 3.5× the speed", not "beats Brush".** The 0.07 dB gap to
Brush and the 0.19 dB gain over our own earlier run are both **inside the measured 0.49 dB
run-to-run spread at 10 k** and mean nothing. The wall-clock change is the real result, and it
comes from coarse-to-fine plus kernel work, not from the capacity fix — this run pins budget at
600 k deliberately so the two rows stay comparable.

The msplat and splat-apple tables that stood here were produced under the harness bug below and
are quarantined rather than reprinted; the **8-scene comparison in the README is the
current, provenanced one**. What those measurements did establish, and what still holds:

- **msplat's speed is largely its progressive resolution schedule** (full resolution only after
  iteration 6 000), and that schedule is a real technique rather than a benchmark artifact —
  forced to full resolution its own score *drops*, 21.37 → 20.78. **We now implement this**
  (`--num-downscales`, default 2). Isolated from the capacity change it is worth about +0.07 dB
  mean across the 8 Blender scenes at ~1.6× the speed — a wall-clock win, not a quality one. (That
  isolation comes from two pre-fix sweeps whose JSONs are quarantined; the direction is clear, the
  exact figures are not re-measured.)
- **splat-apple exits 0 on failure.** It prints "Error loading colmap data" and returns success,
  which would land in any table as a completed run with a missing PSNR. The harness treats
  exit-0-with-error-text, and implausibly fast completion, as failure.

## Paired margins with confidence intervals

![Paired per-scene margin with 95% confidence intervals](https://raw.githubusercontent.com/nandometzger/metal-gauss/main/bench/results/margin_forest.svg)

Paired per scene, because every implementation ran the same 8 scenes. These are equal step
counts, not equal time: a metal-gauss step takes 1.7–4.8× less time than a spirula-studio step
(the gap grows with its splat count) and 5.5–13× less than a LichtFeld Studio dev-build step, so
the README's budget table is the fairer comparison. At equal steps spirula-studio is still
slightly ahead, by 0.2–0.4 dB from 4 000 steps on (two of those three intervals include zero, the
third ends at it) and by 1.7 dB at 500. LichtFeld's deficit at 500 steps is gone by 4 000.
metal-gauss is ahead of Brush and msplat on every scene at every rung.

These are the numbers behind the plot.

<!-- BEGIN:margin -->
| vs | iters | mean Δ | 95% CI | scenes won |
|---|---:|---:|---|---:|
| spirula-studio | 500 | -1.73 dB | [-2.50, -0.95] | 0/8 |
| spirula-studio | 4,000 | -0.22 dB | **[-0.72, +0.29]** — includes 0 | 4/8 |
| spirula-studio | 7,000 | -0.35 dB | **[-0.86, +0.17]** — includes 0 | 3/8 |
| spirula-studio | 15,000 | -0.38 dB | [-0.76, -0.00] | 1/8 |
| LichtFeld Studio (dev) | 500 | +2.43 dB | [+1.33, +3.52] | 8/8 |
| LichtFeld Studio (dev) | 4,000 | +0.32 dB | **[-0.94, +1.58]** — includes 0 | 5/8 |
| msplat | 500 | +9.40 dB | [+7.56, +11.24] | 8/8 |
| msplat | 4,000 | +11.28 dB | [+8.19, +14.37] | 8/8 |
| msplat | 7,000 | +10.70 dB | [+7.87, +13.54] | 8/8 |
| msplat | 15,000 | +10.53 dB | [+7.75, +13.32] | 8/8 |
| Brush | 500 | +10.10 dB | [+7.30, +12.91] | 8/8 |
| Brush | 4,000 | +10.51 dB | [+8.14, +12.89] | 8/8 |
| Brush | 7,000 | +8.95 dB | [+6.06, +11.83] | 8/8 |
| Brush | 15,000 | +6.17 dB | [+2.62, +9.73] | 8/8 |

*Current metal-gauss defaults minus each trainer at the same step count, per scene across all 8 scenes, 95% CI from Student-t (df 7); msplat takes its better variant per scene. A CI containing zero means the quality margin at that point is not resolved by 8 scenes, whatever the mean says. Equal steps are not equal time: see the budget table for that.*
<!-- END:margin -->

## The short budgets, re-measured

The README's budget table used to come from an older sweep: metal-gauss measured on 2026-09-05,
msplat in August. As a first check, on 2026-12-27 the rungs that can finish inside a minute were
run again for metal-gauss and both msplat variants, on one machine on one day, with the three
implementations interleaved within each scene. That is 500, 1 000 and 2 000 steps for metal-gauss
and scaled msplat, plus stock msplat's 4 000 and 7 000; Brush and spirula were not part of it. The
full re-run behind the README table now supersedes it, and its msplat short rungs are these rows.
This section stays as the record of that check.

<!-- BEGIN:fastend -->
| you have | metal-gauss | msplat | margin | scenes metal-gauss wins |
|---|---:|---:|---:|---:|
| 15 s | 21.5 (—) | 19.7 (19.9) | +1.8 dB | 6/8 |
| 30 s | 23.5 (21.6) | 19.8 (19.9) | +3.7 dB | 7/8 |
| 45 s | 24.8 (23.5) | 20.7 (20.2) | +4.1 dB | 7/8 |
| 1 min | 26.3 (24.7) | 21.5 (20.8) | +4.9 dB | 8/8 |

*Best 8-scene-mean PSNR within each budget, msplat taking its better variant; the older sweep's number for the same budget in brackets (metal-gauss measured 2026-09-05, msplat in August). Every metal-gauss and msplat rung that can finish inside a minute, re-run on one machine on one day: Apple M5 (Mac17,3, 24 GB), macOS 27.0.1, torch 2.13.0; msplat 1.1.4. From `bench/results/fastend8/`.*
<!-- END:fastend -->

What changed:

- **Both got faster, and not only from code.** msplat's rungs run 20–26 % faster than its
  August rows, and metal-gauss's 26–29 % faster than its September rows. The machine changed in
  between (macOS 26.6 → 27.0.1). The August rows don't record which msplat build ran: the binary
  lived in `/tmp` and is gone. So neither speedup can be split cleanly into code and machine.
  Quality at each rung is unchanged for both, within ±0.3 dB on the 8-scene mean.
- **metal-gauss gains at every short budget.** Its 1 000-step rung now finishes inside 30 s
  (25–29 s) and its 2 000-step rung inside 45 s (41–51 s), so each budget reaches a longer run.
- **msplat still takes a few scenes.** Stock msplat's 2 000-step run, 6–8 s at quarter
  resolution, wins lego and drums at 15 s and chair at 30 and 45 s. At 1 min metal-gauss wins all
  eight.

This ran as one long session on a fanless MacBook Air, so its wall-clock numbers are
sustained-load numbers. Comparing them is fair, since every implementation ran under
the same load. Read on their own, they understate what a cool machine does: see
[Caveats](#caveats).

### Short-budget defaults (2026-12-29)

The other trainers' tables, and metal-gauss's older ones in this document, were
measured before two learning rates changed: opacity from 1e-2 to 5e-2 and SH DC colour from 2.5e-3 to
5e-3 (higher SH bands follow at a twentieth). They were chosen on the
**validation** split, so the test split the tables report stays untuned, and
each was adopted only after its paired 95% interval over the 8 scenes
excluded zero with no scene losing more than 0.3 dB:

| steps | old defaults | new defaults | gain | 95% interval | worst scene |
|---:|---:|---:|---:|---|---|
| 500 | 21.99 | 23.42 | +1.43 | [+0.94, +1.91] | drums +0.36 |
| 1 000 | 23.55 | 28.06 | +4.51 | [+2.14, +6.88] | ship +1.27 |
| 2 000 | 27.01 | 29.92 | +2.90 | [+1.59, +4.21] | ship +1.14 |
| 4 000 | 29.33 | 32.08 | +2.76 | [+1.29, +4.23] | ship +0.96 |
| 7 000 | 30.73 | 33.04 | +2.31 | [+0.85, +3.76] | drums +0.72 |
| 15 000 | 32.21 | 33.57 | +1.36 | [+0.25, +2.48] | hotdog -0.01 |

*8-scene mean PSNR on the validation split (100 views per scene), over white,
800 px, seed 0; Apple M5 (Mac17,3, 24 GB), macOS 27.0.1, torch 2.13.0. Training
time per scene is lower at every rung (by 9-22 % up to 4 000 steps) except
7 000, where it is 3.5 % higher. The screening behind it, the
rejected ideas and the noise floor are in `bench/results/shortbudget/LOG.md`.*

On the **test** split, with the same harness as the December sweep
(`bench/compare/pareto.py`, scored by `bench/compare/score_ply.py`), plus 700
and 3 000 steps to fill the gaps between rungs:

| steps | December | new defaults | gain | worst scene | s/scene, December | s/scene, new |
|---:|---:|---:|---:|---|---:|---:|
| 500 | 21.55 | 22.94 | +1.39 | drums +0.15 | 9 | 8 |
| 700 | — | 24.38 | | | | 10 |
| 1 000 | 22.82 | 27.63 | +4.80 | ship +1.49 | 22 | 16 |
| 2 000 | 26.33 | 29.50 | +3.17 | ship +1.31 | 38 | 29 |
| 3 000 | — | 30.84 | | | | 43 |
| 4 000 | 28.80 | 31.72 | +2.92 | ship +1.20 | 68 | 58 |
| 7 000 | 30.32 | 32.63 | +2.31 | drums +0.80 | 112 | 103 |
| 15 000 | 31.93 | 33.11 | +1.18 | hotdog -0.23 | 265 | 240 |

*8-scene mean PSNR on the official test views, one run per cell
(`bench/results/sweep8_sb/`, build d3c3daf). The December runs were on an idle
machine at night, the new ones in the daytime with nothing else on the GPU;
the new defaults are faster at every rung regardless. The rows say
`dirty: true` because the sweep wrote its own results into the checkout it
measured; no tracked file there differed from d3c3daf.*

The slow opacity rate is also what made PSNR fall from 500 to 1 000 steps:
ficus, chair and mic fell on the test split in December (ficus 21.46 to
19.16), and all three now rise (ficus 22.83 to 29.18, chair 23.74 to 29.20,
mic 26.33 to 29.38). The one cell that loses is hotdog at 15 000 steps, by
0.23 dB in a single run, not repeated; the run-to-run noise at 15 000 steps
has not been measured. The README, the 8-scene ladder below, the paired
margins and the dominance counts above are built from these runs; the other
tables in this document still show earlier measurements.

## The full 8-scene ladder

Every implementation at every rung, sorted by wall-clock. The README carries the compact
"what do I get in N minutes" summary; this is the measurement behind it.

<!-- BEGIN:pareto-scenes -->
| implementation | iters | wall (8-scene mean) | PSNR | SSIM |
|---|---:|---:|---:|---:|
| msplat (stock) | 500 | 0.07 min | 12.07 | 0.7987 |
| msplat (stock) | 2,000 | 0.12 min | 19.47 | 0.8542 |
| msplat (stock) | 1,000 | 0.12 min | 13.58 | 0.8113 |
| metal-gauss | 500 | 0.14 min | 22.94 | 0.8749 |
| metal-gauss | 700 | 0.16 min | 24.38 | 0.8911 |
| spirula-studio | 500 | 0.23 min | 24.67 | 0.8826 |
| msplat (stock) | 4,000 | 0.27 min | 19.08 | 0.8743 |
| metal-gauss | 1,000 | 0.27 min | 27.63 | 0.9310 |
| Brush | 500 | 0.32 min | 12.84 | 0.7967 |
| msplat (scaled) | 500 | 0.35 min | 13.54 | 0.8113 |
| spirula-studio | 1,000 | 0.44 min | 26.25 | 0.9095 |
| metal-gauss | 2,000 | 0.49 min | 29.50 | 0.9485 |
| Brush | 1,000 | 0.57 min | 14.30 | 0.8043 |
| msplat (scaled) | 2,000 | 0.59 min | 18.22 | 0.8691 |
| msplat (scaled) | 1,000 | 0.71 min | 17.58 | 0.8331 |
| metal-gauss | 3,000 | 0.71 min | 30.84 | 0.9570 |
| msplat (stock) | 7,000 | 0.72 min | 21.46 | 0.9087 |
| LichtFeld Studio (dev) | 500 | 0.76 min | 20.52 | 0.8623 |
| spirula-studio | 2,000 | 0.91 min | 29.79 | 0.9504 |
| metal-gauss | 4,000 | 0.96 min | 31.72 | 0.9616 |
| Brush | 2,000 | 1.15 min | 18.36 | 0.8335 |
| msplat (scaled) | 4,000 | 1.27 min | 19.98 | 0.8972 |
| metal-gauss | 7,000 | 1.72 min | 32.63 | 0.9665 |
| msplat (scaled) | 7,000 | 2.22 min | 20.26 | 0.8991 |
| Brush | 4,000 | 2.45 min | 21.21 | 0.8647 |
| spirula-studio | 4,000 | 2.47 min | 31.94 | 0.9653 |
| LichtFeld Studio (dev) | 1,000 | 2.70 min | 25.59 | 0.9226 |
| msplat (stock) | 15,000 | 3.16 min | 21.38 | 0.9179 |
| metal-gauss | 15,000 | 4.01 min | 33.11 | 0.9686 |
| Brush | 7,000 | 4.31 min | 23.68 | 0.8976 |
| msplat (scaled) | 15,000 | 4.49 min | 21.50 | 0.9088 |
| spirula-studio | 7,000 | 6.12 min | 32.97 | 0.9697 |
| LichtFeld Studio (dev) | 2,000 | 6.74 min | 29.51 | 0.9532 |
| Brush | 15,000 | 9.66 min | 26.93 | 0.9363 |
| LichtFeld Studio (dev) | 4,000 | 12.89 min | 31.40 | 0.9632 |
| spirula-studio | 15,000 | 19.16 min | 33.49 | 0.9705 |

*All 8 NeRF-synthetic scenes, official 200-view test split, one evaluator, identical seed point cloud per scene, strictly sequential. metal-gauss at its current defaults dominates (faster **and** better on PSNR / on PSNR **and** SSIM): **34/48** / **27/48** of spirula-studio, **37/38** / **36/38** of LichtFeld Studio (dev), **75/96** / **74/96** of msplat (both variants), **48/48** / **48/48** of Brush. LichtFeld's 7,000- and 15,000-step runs stopped after 3 scenes and are not averaged, but are counted. Single runs per cell; noise floors differ per implementation AND per scene (see NEGATIVE_RESULTS.md): metal-gauss 0.22 dB, Brush 0.74, msplat up to 3.35 -- msplat's counts are indicative only. spirula's (0.15-1.27) was measured before its background fix and LichtFeld's not at all.*
<!-- END:pareto-scenes -->

## lego, as a worked example

The headline front in the README is the mean over all 8 scenes. This is the same measurement on a
single scene, kept because a per-scene ladder shows the shape that an average hides — in particular
how far msplat's fast configuration reaches before quality stops following wall-clock.

A single scene is an **example, not a claim about a method** — the headline front is the 8-scene
mean above.

<!-- BEGIN:pareto -->
| implementation | iters | wall | PSNR | splats |
|---|---:|---:|---:|---:|
| msplat | 500 | 0.10 min | 10.86 | 100,000 |
| msplat | 1,000 | 0.17 min | 12.64 | 100,000 |
| msplat | 2,000 | 0.17 min | 20.38 | 19,615 |
| metal-gauss | 500 | 0.30 min | 20.52 | 27,857 |
| msplat | 4,000 | 0.40 min | 20.23 | 50,021 |
| brush | 500 | 0.52 min | 12.28 | 10,540 |
| metal-gauss | 1,000 | 0.68 min | 23.67 | 100,000 |
| brush | 1,000 | 0.83 min | 14.24 | 10,540 |
| msplat | 7,000 | 1.01 min | 24.33 | 64,492 |
| metal-gauss | 2,000 | 1.16 min | 26.28 | 100,000 |
| brush | 2,000 | 1.81 min | 18.47 | 3,126 |
| metal-gauss | 4,000 | 1.94 min | 28.79 | 100,000 |
| metal-gauss | 7,000 | 3.13 min | 30.81 | 100,000 |
| brush | 4,000 | 3.45 min | 21.51 | 5,529 |
| msplat | 15,000 | 4.52 min | 24.35 | 126,384 |
| metal-gauss | 15,000 | 6.11 min | 33.01 | 100,000 |
| brush | 7,000 | 6.13 min | 25.03 | 14,620 |
| brush | 15,000 | 15.01 min | 28.74 | 44,838 |

*One evaluator (`bench/compare/score_ply.py`) on the official 200-view test split, identical random init, strictly sequential. msplat variant: **stock**.*
<!-- END:pareto -->

![Pareto front](../bench/results/pareto_lego.svg)

## spirula-studio

[spirula-studio](https://github.com/harry7557558/spirula-studio) validated macOS/Apple-Silicon
training in August 2026, after the original competitor survey was written, and was carried in
`STATUS.md` as a known gap rather than quietly omitted. It is now measured.

It builds from source on this machine (CMake fetches MoltenVK; no Xcode, no CUDA), exposes a real
`spirula train` CLI, and reads the Nerfstudio layout, so it takes the **same seed point cloud**
as metal-gauss and msplat — verified byte-identical by SHA-256, not assumed.

<!-- BEGIN:spirula -->
| iters | wall | PSNR | SSIM | LPIPS | beaten on all three by |
|---:|---:|---:|---:|---:|---|
| 500 | 0.37 min | 13.64 | 0.7769 | 0.4048 | 500 it — 0.30 min |
| 1,000 | 0.66 min | 15.93 | 0.8082 | 0.2924 | **holds the front** |
| 2,000 | 1.36 min | 17.59 | 0.8655 | 0.1765 | 2,000 it — 1.16 min |
| 4,000 | 3.58 min | 20.56 | 0.9110 | 0.1138 | 4,000 it — 1.94 min |
| 7,000 | 10.02 min | 27.63 | 0.9524 | 0.0496 | 15,000 it — 6.11 min |
| 15,000 | 30.20 min | 32.05 | 0.9703 | 0.0199 | **holds the front** |

*spirula-studio 2026.8.28, `synthetic` preset, shipped defaults (1M splat cap), same seed point cloud, one evaluator on the official 200-view test split. **Trained on a black background against images composited over white. The same mistake cost the December build 3.3-13.5 dB per scene at 15,000 steps (see below). These numbers understate it and are kept only as the record of what was published.** Dominated at **6/6** on PSNR, **4/6** on PSNR+SSIM+LPIPS.*
<!-- END:spirula -->

**It is the strongest trainer measured here, metal-gauss included.** Configured correctly, it
averages 33.49 dB over the 8 scenes at 15 000 iterations against our 31.93, and it leads at every
budget in the README table, from 30 s (26.0 dB against 23.9) to 30 min. metal-gauss dominates 4 of
its 48 points on PSNR and 2 of 48 once SSIM must hold too. Its 15 000-step run takes 19.2 min
against our 4.4.

**Earlier versions of this page concluded that spirula does not reconstruct better. That was
wrong.** They explained away its wins on lego by its scene-dependent noise floor and by our 100 k
capacity default; matched to 1 M splats, an earlier metal-gauss scored 35.41 on mic and 35.72 on
lego. The real cause was our harness, which trained spirula on a black background against images
composited over white (the fourth trap below). Configured correctly, spirula scores 36.41 on mic
and 36.20 on lego at 15 000 steps. It does use a 1 M splat cap where `auto_budget` gave us 100 k at the time,
and that remains a real difference in what the two defaults buy. It no longer explains the gap.

Four configuration traps. The first three were caught before they produced a number; the fourth
was not:

- **`--keep-viewer-alive` defaults to 1.** The process serves an HTTP viewer forever after
  training ends, so a naive wall-clock measures the viewer rather than the run. `--disable-viewer 1`
  is mandatory for any timing.
- **Its parser honours `ply_file_path` from `transforms.json` before falling back** to
  `sparse_pc.ply` / `pointcloud.ply`. Stage the seed cloud under the wrong name and the run starts
  from a *different initialisation* than every other row while still looking healthy.
- **The `synthetic` preset is the correct one for NeRF-synthetic** — it disables the bilateral grid
  and per-pixel ISP, which exist for real captures. Running the generic preset here would benchmark
  a misconfiguration, the same reasoning that made us scale msplat's schedules.
- **Its background defaults to black.** Our Nerfstudio staging composites every image over white,
  and the evaluator renders over white, so spirula had to paint the white backdrop with splats.
  That fits the training views (about 38 dB on ficus) and fails on the test views (21 dB). Every
  spirula row before December 2026 was trained this way. `run_spirula.py` now passes
  `--background-mode color --background-color 1 1 1`. At 15 000 steps that is worth **+3.3 to
  +13.5 dB per scene (mean +7.2)** and makes the run 1.3–2.0× faster.

Two further checks, recorded because their failure modes have bitten this repo before:

- **Coordinate frame verified by geometry, not by score** — splats centre on the origin
  (0, −0.01, 0) with radius median 1.40. No `--keep-crs` equivalent is needed, unlike msplat.
- **Background convention: this check passed, but it checked the wrong thing.** A model trained
  on black against white images scored 31.72 dB rendered over white and 31.71 over black, because
  it paints its own background opaquely. That showed the evaluator does not penalise it. It did not
  show that training was fair: painting the backdrop is the cost, and it is paid during training
  (the fourth trap above).

In its favour, and worth stating plainly: its parser **throws** when the seed cloud is missing in
trainer mode rather than silently random-initialising, and its schedules already scale to
`--num-iterations`. Nothing here is hand-tuned; this is stock.

## NeRF-synthetic, all 8 scenes

<!-- BEGIN:nerf-synthetic -->
| scene | PSNR | wall | splats | budget | 3DGS @30k | gap |
|---|---:|---:|---:|---:|---:|---:|
| chair | 32.43 | 2.7 min | 100,000 | 100,000 | 35.8 | 3.4 |
| drums | 24.94 | 2.7 min | 100,000 | 100,000 | 26.1 | 1.2 |
| ficus | 28.68 | 2.6 min | 100,000 | 100,000 | 34.8 | 6.1 |
| hotdog | 36.47 | 3.4 min | 100,000 | 100,000 | 37.7 | 1.2 |
| lego | 30.75 | 2.8 min | 100,000 | 100,000 | 35.8 | 5.0 |
| materials | 27.95 | 2.6 min | 100,000 | 100,000 | 30.0 | 2.1 |
| mic | 32.28 | 2.6 min | 100,000 | 100,000 | 35.4 | 3.1 |
| ship | 29.43 | 3.1 min | 100,000 | 100,000 | 30.9 | 1.5 |
| **mean** | **30.37** | **22.6 min total** | | | 33.3 | **2.9** |

*7000 steps @ 800px, official Blender train/test split, white background, budget `auto`, num_downscales `default`. Built from `e262019`.*
<!-- END:nerf-synthetic -->

**Read the gap column against the cost of the short protocol, not against zero.** lego is the one
scene run at both protocols: 30.75 dB at 7 k against 35.88 at 30 k, so **the short protocol itself
costs 5.1 dB**. The mean gap above is 2.9 dB — that is, at 7 k iterations most scenes land *better*
than the protocol penalty alone would predict, and none is now an outlier beyond it.

Run-to-run spread on this protocol, measured over two full sweeps of all 8 scenes: **0.07 dB
typical, 0.19 dB worst** (`python bench/reproducibility.py`).

## Mip-NeRF 360, all 9 scenes

Real, unbounded, public captures, run under 3DGS's own protocol:
- outdoor scenes on `images_4`, indoor scenes on `images_2`;
- every 8th image held out;
- the paper reports **7 k** as well as 30 k iterations, so its 7 k column is exactly this
  protocol, with no short-protocol caveat.

<!-- BEGIN:mipnerf360 -->
| scene | PSNR | train wall | splats | 3DGS @7k | Δ vs 7k | 3DGS @30k |
|---|---:|---:|---:|---:|---:|---:|
| bicycle | 24.15 | 6.4 min | 1,000,000 | 23.60 | +0.55 | 25.25 |
| flowers | 20.87 | 8.3 min | 1,000,000 | 20.52 | +0.36 | 21.52 |
| garden | 25.85 | 8.7 min | 1,000,000 | 26.25 | -0.39 | 27.41 |
| stump | 25.73 | 7.9 min | 1,000,000 | 25.71 | +0.02 | 26.55 |
| treehill | 22.83 | 7.7 min | 1,000,000 | 22.09 | +0.74 | 22.49 |
| room | 30.67 | 9.7 min | 1,000,000 | 28.14 | +2.53 | 30.63 |
| counter | 27.73 | 11.6 min | 1,000,000 | 26.70 | +1.03 | 28.70 |
| kitchen | 28.93 | 12.0 min | 1,000,000 | 28.55 | +0.38 | 30.32 |
| bonsai | 30.25 | 11.4 min | 1,000,000 | 28.85 | +1.40 | 31.98 |
| **mean (9)** | **26.33** | | | 25.60 | **+0.73** | |

*7000 steps, budget `1000000`, outdoor scenes on `images_4` and indoor on `images_2`, every 8th image held out (3DGS's protocol), selective Adam `default`. 3DGS columns: Kerbl et al. 2023, Table 5. Built from `a61cd2c`. Wall times are from a machine at the end of a day of load, partly on battery: read them as an upper bound. PSNR is unaffected.*
<!-- END:mipnerf360 -->

**Read this as quality per training step, not as kernel speed.** At the same 7 k steps we are
**+0.73 dB** over 3DGS on the 9-scene mean (95 % CI [+0.08, +1.39], 8 of 9 scenes ahead). That is
the training recipe: a fixed 1 M budget with MCMC relocation and coarse-to-fine. It is not a claim
that our kernels beat CUDA.

On time, the paper's Table 1 gives **6 min 25 s** average for 7 k on Mip-NeRF 360 on an **A6000**.
This laptop averaged **9.3 min** of training, measured at the end of a day of load and partly on
battery. That is the same order as the 2023 reference implementation on a workstation GPU. Current
CUDA implementations (gsplat, Taming-3DGS) on current GPUs are several times faster than that
reference, and none has been run here. Each scene ran once. The 0.49 dB figure quoted elsewhere in
this README was measured on room1 at 10 k/1600 px and does not apply here.

Every row is generated from a committed JSON carrying the trainer's own resolved configuration
(`python bench/readme_tables.py --check` fails if this table and the data disagree). That is not
ceremony. An earlier version of this table was produced by a harness that forced a 300 k budget on
every scene while reporting that it had not, which suppressed the capacity fix worth **+8.3 dB on
materials and +6.6 dB on ficus** and left both scenes documented as "unexplained outliers" across
two plan revisions. The post-mortem is in
[`bench/results/NEGATIVE_RESULTS.md`](../bench/results/NEGATIVE_RESULTS.md).

## Absolute calibration

A private scene has no ground truth to be below, so a systematic deficit there is invisible. The
Blender scenes have published numbers for exactly this algorithm:

<!-- BEGIN:calibration -->
| lego, 30 k steps | PSNR |
|---|---:|
| 3DGS-MCMC (paper, random init) | 36.01 |
| **metal-gauss** | **35.88** |
| 3DGS baseline (paper, random init) | 35.84 |

*500,000 splats, 35.3 min, scored by `score_ply.py` over 200 official test views. Built from `4927e7b`.*
<!-- END:calibration -->

**0.13 dB below the method we implement, and above the 3DGS baseline.** The previously published
figure here was 35.48 dB, 0.53 dB short; the difference is the capacity schedule, whose tail above
300 k splats was an untested extrapolation until this run. The MCMC implementation is sound.

## Raster speed

1.96 M gaussians, float32, steady-state clock, median of 11 trimmed.

<!-- BEGIN:raster -->
| gaussians | resolution | forward | forward + backward |
|---|---|---:|---:|
| 600,000 | 270x480 | 10.8 ms | **29.9 ms** |
| 600,000 | 900x1600 | 20.0 ms | **59.0 ms** |
| 1,000,000 | 270x480 | 17.8 ms | **48.4 ms** |
| 1,000,000 | 900x1600 | 33.8 ms | **90.4 ms** |
| 1,955,058 | 270x480 | 37.9 ms | **93.8 ms** |
| 1,955,058 | 900x1600 | 64.8 ms | **167.6 ms** |

*tile 16, after a 2 s sustained-load clock ramp. Built from `8065b0f`.*
<!-- END:raster -->

The pure-torch oracle (`torch_ref`) needs 4.81 s for the same forward at 270×480 and **runs out of
memory at 30.2 GB** on the backward.

That the reference cannot finish a backward pass at production scale is the point: `torch_ref` is
the float64-gradcheck **correctness oracle**, not a fallback. There is no degraded mode.

## Where a training step goes

600 k gaussians @ 270×480. Phases timed with `mps.synchronize()` between them, so the total is an
upper bound — use it to compare phases, not to predict wall-clock.
Relocation fires once per 100 steps, and `bench/step_profile.py` now times it separately as the mean
firing divided by that period. It also times the per-step gradient bookkeeping that relocation samples
by, as `grad_accum`. The profile below predates both, so it gives neither cost.

<!-- BEGIN:step-profile -->
| phase | ms | share |
|---|---:|---:|
| backward | 22.6 | 46 % |
| adam | 9.8 | 20 % |
| render_fwd | 9.6 | 19 % |
| mcmc | 5.6 | 11 % |
| loss_fwd | 1.7 | 4 % |
| **total** | **49.3** | 283 ms when this work started |

*600,000 gaussians @ 152×270. Phases separated by `mps.synchronize()`, so the total is an upper bound: compare phases with it, do not predict wall-clock. **`backward` is the whole autograd pass** — raster, projection/SH and loss backward together — not the raster backward alone. Built from `8065b0f`.*
<!-- END:step-profile -->

## Caveats

- msplat is **1.3–1.8× faster per step**. Our fixed startup was ~8.4 s, fell to ~3 s on
  2026-09-05 and is **1.3 s** now (`bench/results/startup_warm.json`). Of the 8.4 s, 6.1 s was
  decoding PNGs, and 4.1 s of that decoded the 200 held-out views a run without evaluation never
  reads. Every row of the README's budget table was measured in December, after that change. The
  short budgets were first re-measured for metal-gauss and msplat together on 2026-12-27: see
  [The short budgets, re-measured](#the-short-budgets-re-measured).
- The September re-measurement moved the **1 min** budget by +0.5 dB and nothing else, and
  **do not lean on that +0.5 dB**. It comes from three scenes whose 2 000-iteration rung cleared 60 s by 0.5, 0.9 and
  2.2 s; re-measured later the same day against a machine also driving a desktop, none of the eight
  cleared it. The rung boundary, not the loader, decides that row. What is solid is the saving
  itself: ~4 s, visible at the 500 rung (median −4.4 s over 8 scenes, every scene negative) and
  invisible past ~2 000, where run-to-run spread is ±40 s.
- Wall-clock rows need a machine that is not also drawing a screen. The same 2 000-iteration rung
  measured 57–68 s on an idle machine and 74–96 s while a browser was open. `require_gpu_exclusive()`
  catches a second trainer, not a compositor.
- On a fanless machine, wall-clock rows also need it cool. On this MacBook Air (Mac17,3), the
  50-step startup profile took 5.5–5.9 s right after an hour of training, and 4.0–4.2 s after five
  idle minutes. A sweep keeps the machine loaded for hours, so its rows sit nearer the first
  figure, and every implementation in it shares that. Rows written before 2026-12-27 don't record
  the model; the maintainer confirms they all came from this same machine.
- 7 k numbers are **not comparable to published 30 k numbers** — 5.1 dB apart.
- `--antialias` is off by default; worth **+6.68 dB at 200 px** render resolution.
- Selective Adam is **on** by default (`--no-selective-adam` turns it off): each step updates the
  SH of only the gaussians the view sees. **−21 % wall** on room1 at 600 k splats, neutral on
  NeRF-synthetic (+0.03 dB, same speed). Skipping geometry too cost 0.86 dB; see
  [NEGATIVE_RESULTS](https://github.com/nandometzger/metal-gauss/blob/main/bench/results/NEGATIVE_RESULTS.md).
- Run-to-run noise floors: ours **0.19 dB**, Brush **0.74**, msplat **3.35** (no seed flag).
  spirula's **0.15–1.27** was measured before its background fix and has not been measured again.
- `--budget` at 1 M splats: **+2.75 dB** lego, **+1.40** mic, **−0.20** ship, all at ~5× the time.
- Mip-NeRF 360, all 9 real scenes at 7 k steps and 1 M splats: **26.33 dB, +0.73 over 3DGS at the
  same 7 k** (8 of 9 scenes ahead). That is quality per step; on time, 9.3 min against the paper's
  6.4 min on an A6000.
  [Table](https://github.com/nandometzger/metal-gauss/blob/main/docs/BENCHMARKS.md#mip-nerf-360-all-9-scenes).

## 🔁 Reproducing

### Environment and staged inputs

The dev environment lives in `.venv/` **inside the repo**, not in `/tmp`. macOS purges `/tmp` files
older than three days, and it does so file-by-file: a venv there loses `pyvenv.cfg` and individual
`__init__.py` files while its 357 MB of package data sits intact, so imports fail in ways that look
like a broken install rather than a deleted one.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[bench,train]" pytest lpips scikit-image imageio tqdm torchvision
```

Competitor binaries and the private capture are located by environment variable, with a documented
default. None of these paths are hardcoded:

| variable | what | default |
|---|---|---|
| `METAL_GAUSS_THIRD_PARTY` | root holding competitor checkouts | `~/third_party` |
| `METAL_GAUSS_BRUSH` | Brush binary | `$THIRD_PARTY/brush/brush-app-aarch64-apple-darwin/brush_app` |
| `METAL_GAUSS_SPIRULA` | spirula-studio binary | `$THIRD_PARTY/spirula-studio/build/spirula` |
| `METAL_GAUSS_MSPLAT` | msplat-train | `/tmp/cmp_msplat/bin/msplat-train` |
| `METAL_GAUSS_ROOM1` | private real capture; benchmarks needing it are skipped when unset | unset |

Competitor inputs are staged under `/tmp/cmp_data/<scene>_ns` and **are** disposable: the seed point
cloud comes from `np.random.default_rng(0)`, so re-staging reproduces it byte-for-byte (verified:
lego is always `ed443e71…`). Rebuild all eight with

```bash
for s in lego drums ficus chair hotdog materials mic ship; do
  python bench/compare/blender_to_nerfstudio.py data/nerf_synthetic/$s /tmp/cmp_data/${s}_ns
done
```

The Brush and spirula binaries live under `third_party/` and persist; msplat is installed to
`/tmp/cmp_msplat` and needs reinstalling if that is purged.

Mip-NeRF 360 lives under `data/mipnerf360/<scene>/` (gitignored, 17 GB as downloaded). The sweep
reads only `sparse/0` plus `images_4` (outdoor) or `images_2` (indoor), so those are all that
need unpacking:

```bash
cd data/mipnerf360
curl -LO http://storage.googleapis.com/gresearch/refraw360/360_v2.zip            # 12.5 GB
curl -LO https://storage.googleapis.com/gresearch/refraw360/360_extra_scenes.zip # 4.5 GB
unzip -n 360_v2.zip '*/sparse/*' '*/images_4/*' '*/images_2/*'
unzip -n 360_extra_scenes.zip '*/sparse/*' '*/images_4/*'
```

### Tools

Every script under `bench/`, and what it is for. Eight of these were undocumented until this table
existed, which is how two dead ones (`plot_pareto.py`, superseded; `metal_gauss/quat_utils.py`,
zero callers) survived as long as they did.

| script | purpose |
|---|---|
| `bench/compare/sweep8.py` | the 8-scene sweep over all five trainers; resumable, skips completed cells |
| `bench/compare/pareto.py` | one implementation across the iteration ladder on one scene |
| `bench/compare/run_spirula.py` | spirula-studio driver (viewer disabled, seed cloud matched) |
| `bench/compare/variance.py` | repeat one configuration N times; reports mean, stdev, range |
| `bench/compare/plot_pareto_scenes.py` | the Pareto SVG; `--scenes lego` for the single-scene version |
| `bench/compare/run_lichtfeld.py` | LichtFeld Studio driver (white background, photo corrections off) |
| `bench/compare/plot_margin.py` | the paired-margin forest plot |
| `bench/compare/collect_timelapse.py` | the timelapse: a ladder of finished runs per trainer, each timed from launch to exit |
| `bench/compare/render_timelapse.py` | scores those runs into a frames JSON |
| `bench/compare/render_timelapse_orbit.py` | renders each frame's run from the orbiting camera |
| `bench/compare/build_timelapse_page.py` | the interactive timelapse page |
| `bench/compare/render_timelapse_gif.py` | the README GIF and MP4 |
| `bench/compare/blender_to_nerfstudio.py` | stage a scene for msplat/spirula with a deterministic seed cloud |
| `bench/compare/score_ply.py` | the single evaluator every implementation is scored by |
| `bench/compare/front_summary.py` | per-metric Pareto ownership across scored scenes |
| `bench/compare/rescore_front.py` | add SSIM/LPIPS to an existing front |
| `bench/readme_tables.py` | regenerate every table in README/docs; `--check` fails on drift |
| `bench/quarantine.py` | list results that cannot state the protocol they ran under |
| `bench/tile_sweep.py` | tile size at a given operating point |
| `bench/mipnerf360_sweep.py` | the 9-scene Mip-NeRF 360 table, 3DGS's resolution per scene and held-out split |

### Benchmarks

```bash
python bench/quick.py stages                  # raster speed table
python bench/step_profile.py --res 270        # step breakdown
python bench/nerf_synthetic_sweep.py          # 8-scene table   (22.6 min measured)
python bench/mipnerf360_sweep.py --budget 1000000   # 9-scene real-scene table (84 min measured)
python bench/compare/pareto.py --msplat-stock  # Pareto front vs msplat  (~35 min)
python bench/readme_tables.py --check         # fail if a README table drifts from its JSON
python bench/quarantine.py                    # list results that cannot state their own protocol
python bench/reproducibility.py a.json b.json # per-scene run-to-run spread from repeated sweeps
python bench/startup_profile.py               # how much of a short run is startup, and what caches
python bench/compare/run_compare.py --scene <colmap> --iters 7000   # head-to-head
```

Competitor install status — including three traps that make projects look broken when they are
not — is in [`bench/compare/STATUS.md`](../bench/compare/STATUS.md).

### How results are kept honest

Every wrong number this project ever published came from a benchmark harness, never from a kernel.
Twice, a harness supplied its own default for the very setting under test and then recorded its own
arguments as "the protocol" — which silently suppressed a **+3 dB** improvement and invented two
"unexplained outlier" scenes that were never anomalous. So:

- **`train.py --report` writes the *resolved* config**, all of it, after `auto_budget`, the
  steps-scaler and every other rewrite have been applied. Not a curated subset: curation is how a
  knob goes unrecorded, and an unrecorded knob is how both bugs stayed invisible.
- **`bench/runner.py` is the only way a benchmark starts the trainer, and it has no defaults.** A
  setting the caller does not pass produces no flag, so the trainer's own default applies *and is
  recorded*. A setting the caller does pass is checked against what actually ran, and a mismatch
  raises instead of quietly producing a number attributed to the wrong protocol.
- **Results that cannot state their own protocol are quarantined** (`bench/quarantine.py`) and the
  README generator refuses to render from them.
- **Every table above is generated** from a committed JSON; `bench/readme_tables.py --check` fails
  if any of them drifts from its data. It caught this table mislabelling its own resolution.
- **Deltas are compared against a measured floor**, not a remembered one
  (`bench/reproducibility.py`).

Both historical bugs are now regression tests in `tests/test_runner.py`.
