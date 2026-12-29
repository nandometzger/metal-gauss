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

Domination (faster **and** better) on PSNR / on PSNR+SSIM:
[Brush](https://github.com/ArthurBrussee/brush) **48/48 · 48/48**,
[spirula-studio](https://github.com/harry7557558/spirula-studio) **45/48 · 41/48**,
[msplat](https://github.com/rayanht/msplat) **66/96 · 50/96**.

## Watch it converge

Four trainers, same seed cloud, each given the **same ~390 s**, running however many iterations fit.

![Side-by-side convergence against wall-clock](https://raw.githubusercontent.com/nandometzger/metal-gauss/main/assets/timelapse.gif)

| | final PSNR | first 20 dB | first 24 dB | first 27 dB |
|---|---:|---:|---:|---:|
| **metal-gauss** (15 k it) | **33.26** | 19.4 s | **57.5 s** | **147.1 s** |
| Brush (7 k it) | 24.82 | 105.6 s | 270.0 s | — |
| spirula-studio (5.5 k it) | 24.31 | 147.8 s | 371.6 s | — |
| msplat (19 k it) | 23.33 | **7.9 s** | 58.5 s | — |

lego, panel at 400 px, metrics over 20 held-out views at 800 px. Build the interactive version with
`python bench/compare/build_timelapse_page.py`.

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
are quarantined rather than reprinted; the **Pareto front at the top of this README is the
current, provenanced comparison**. What those measurements did establish, and what still holds:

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

Paired per scene, because every implementation ran the same 8 scenes. One interval crosses zero:
our quality margin over spirula at 15 k is not resolved by 8 scenes, though the wall-clock margin
there (6.0 min vs 28.4) is not in question.

These are the numbers behind the plot.

<!-- BEGIN:margin -->
| vs | iters | mean Δ | 95% CI | scenes won |
|---|---:|---:|---|---:|
| spirula-studio | 500 | +7.78 dB | [+6.29, +9.27] | 8/8 |
| spirula-studio | 7,000 | +8.43 dB | [+5.47, +11.39] | 8/8 |
| spirula-studio | 15,000 | +2.65 dB | **[-0.13, +5.44]** — includes 0 | 7/8 |
| Brush | 500 | +8.70 dB | [+6.12, +11.29] | 8/8 |
| Brush | 7,000 | +6.68 dB | [+4.26, +9.11] | 8/8 |
| Brush | 15,000 | +4.93 dB | [+1.99, +7.87] | 8/8 |
| msplat | 500 | +8.01 dB | [+6.44, +9.58] | 8/8 |
| msplat | 7,000 | +8.27 dB | [+5.45, +11.09] | 8/8 |
| msplat | 15,000 | +10.28 dB | [+7.58, +12.97] | 8/8 |

*Per-scene difference across all 8 scenes, 95% CI from Student-t (df 7). A CI containing zero means the quality margin at that point is not resolved by 8 scenes, whatever the mean says.*
<!-- END:margin -->

## The short budgets, re-measured

The README's budget table comes from an earlier sweep: its metal-gauss rows were measured on
2026-09-05, its msplat rows in August. On 2026-12-27 the rungs that can finish
inside a minute were run again, for metal-gauss and both msplat variants, on one machine on one
day, with the three implementations interleaved within each scene. That is 500, 1 000 and
2 000 steps for metal-gauss and scaled msplat, plus stock msplat's 4 000 and 7 000. Brush and
spirula were not re-run; at these budgets they trail by 7 dB or more.

<!-- BEGIN:fastend -->
| you have | metal-gauss | msplat | margin | scenes metal-gauss wins |
|---|---:|---:|---:|---:|
| 15 s | 21.5 (—) | 19.7 (19.9) | +1.8 dB | 6/8 |
| 30 s | 23.5 (21.6) | 19.8 (19.9) | +3.7 dB | 7/8 |
| 45 s | 24.8 (23.5) | 20.7 (20.2) | +4.1 dB | 7/8 |
| 1 min | 26.3 (24.7) | 21.5 (20.8) | +4.9 dB | 8/8 |

*Best 8-scene-mean PSNR within each budget, msplat taking its better variant; the README table's number for the same budget in brackets (metal-gauss measured 2026-09-05, msplat in August). Every metal-gauss and msplat rung that can finish inside a minute, re-run on one machine on one day: Apple M5 (Mac17,3, 24 GB), macOS 27.0.1, torch 2.13.0; msplat 1.1.4. From `bench/results/fastend8/`.*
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

The tables in this document and the README were measured before two learning
rates changed: opacity from 1e-2 to 5e-2 and SH DC colour from 2.5e-3 to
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
has not been measured. The tables above, and the README's, still show the
December numbers until they are rebuilt with the other trainers.

## The full 8-scene ladder

Every implementation at every rung, sorted by wall-clock. The README carries the compact
"what do I get in N minutes" summary; this is the measurement behind it.

<!-- BEGIN:pareto-scenes -->
| implementation | iters | wall (8-scene mean) | PSNR | SSIM |
|---|---:|---:|---:|---:|
| msplat (stock) | 500 | 0.10 min | 12.06 | 0.7986 |
| msplat (stock) | 2,000 | 0.15 min | 19.65 | 0.8537 |
| msplat (stock) | 1,000 | 0.16 min | 13.50 | 0.8108 |
| metal-gauss | 500 | 0.23 min | 21.55 | 0.8501 |
| msplat (stock) | 4,000 | 0.34 min | 19.13 | 0.8754 |
| spirula-studio | 500 | 0.34 min | 13.77 | 0.8167 |
| brush | 500 | 0.43 min | 12.85 | 0.7967 |
| msplat (scaled) | 500 | 0.44 min | 13.54 | 0.8113 |
| metal-gauss | 1,000 | 0.60 min | 22.76 | 0.8842 |
| spirula-studio | 1,000 | 0.61 min | 15.12 | 0.8328 |
| msplat (scaled) | 2,000 | 0.73 min | 18.26 | 0.8690 |
| brush | 1,000 | 0.79 min | 14.35 | 0.8042 |
| msplat (scaled) | 1,000 | 0.88 min | 17.53 | 0.8330 |
| msplat (stock) | 7,000 | 0.90 min | 21.19 | 0.9067 |
| metal-gauss | 2,000 | 1.04 min | 26.31 | 0.9206 |
| spirula-studio | 2,000 | 1.32 min | 17.36 | 0.8665 |
| brush | 2,000 | 1.58 min | 18.44 | 0.8340 |
| msplat (scaled) | 4,000 | 1.59 min | 20.22 | 0.8977 |
| metal-gauss | 4,000 | 1.82 min | 28.82 | 0.9440 |
| msplat (scaled) | 7,000 | 2.74 min | 20.60 | 0.9021 |
| metal-gauss | 7,000 | 2.82 min | 30.38 | 0.9547 |
| brush | 4,000 | 3.19 min | 21.37 | 0.8677 |
| spirula-studio | 4,000 | 3.60 min | 19.60 | 0.8973 |
| msplat (stock) | 15,000 | 4.14 min | 20.58 | 0.9084 |
| brush | 7,000 | 5.67 min | 23.70 | 0.8979 |
| msplat (scaled) | 15,000 | 5.78 min | 21.04 | 0.9084 |
| metal-gauss | 15,000 | 5.93 min | 31.87 | 0.9639 |
| spirula-studio | 7,000 | 9.78 min | 21.95 | 0.9082 |
| brush | 15,000 | 12.57 min | 26.94 | 0.9358 |
| spirula-studio | 15,000 | 28.38 min | 29.22 | 0.9506 |

*All 8 NeRF-synthetic scenes, official 200-view test split, one evaluator, identical seed point cloud per scene, strictly sequential. metal-gauss dominates (faster **and** better on PSNR / on PSNR **and** SSIM): **48/48** / **48/48** of Brush, **47/48** / **45/48** of spirula-studio, **68/96** / **51/96** of msplat (both variants). Single runs per cell; noise floors differ per implementation AND per scene (see NEGATIVE_RESULTS.md): metal-gauss 0.22 dB, spirula 0.15-1.27, Brush 0.74, msplat up to 3.35 -- msplat's counts are indicative only.*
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

*spirula-studio 2026.8.28, `synthetic` preset, shipped defaults (1M splat cap), same seed point cloud, one evaluator on the official 200-view test split. **Single runs on one scene, superseded by the 8-scene front in the README.** Kept because it is the only table here carrying LPIPS. Read its 'holds the front' rows with the correction above in mind: repeating lego gives spirula 33.02 and 31.74 (1.27 dB spread), and the remaining gap is our 100k capacity default rather than its method. Dominated at **6/6** on PSNR, **4/6** on PSNR+SSIM+LPIPS.*
<!-- END:spirula -->

**It is the strongest competitor measured here.** Across all 8 scenes it averages 29.22 dB at
15 000 iterations, ahead of Brush's 26.94, and is dominated at 45/48 points on PSNR and 41/48 once
SSIM must hold too. It spends **28.4 min against our 6.0**.

**It briefly appeared to beat us, and the correction is instructive.** On the single-scene lego
ladder it scored 32.05 dB / SSIM 0.9703 / LPIPS 0.0199 against our 33.01 / 0.9694 / 0.0258 — winning
SSIM and LPIPS. Two things dissolved that:

- **Its noise floor is scene-dependent.** Repeating lego gives 33.02 and 31.74, a 1.27 dB spread,
  while mic repeats to 0.079 dB over three runs. The lego "tie" was a high draw; we average ahead.
- **The remaining gap was our capacity default, not its method.** It grows to a 1 M splat cap where
  `auto_budget` gives us 100 k. Matched to 1 M we score 35.41 on mic against its 35.53, and **35.72
  on lego — 2.7 dB above its best** — in slightly less wall-clock.

So spirula does not reconstruct better; it buys quality with 10× the splats and ~5× the time. That
is a legitimate trade and our default declines it deliberately.

Three configuration traps, each of which would have produced a wrong number:

- **`--keep-viewer-alive` defaults to 1.** The process serves an HTTP viewer forever after
  training ends, so a naive wall-clock measures the viewer rather than the run. `--disable-viewer 1`
  is mandatory for any timing.
- **Its parser honours `ply_file_path` from `transforms.json` before falling back** to
  `sparse_pc.ply` / `pointcloud.ply`. Stage the seed cloud under the wrong name and the run starts
  from a *different initialisation* than every other row while still looking healthy.
- **The `synthetic` preset is the correct one for NeRF-synthetic** — it disables the bilateral grid
  and per-pixel ISP, which exist for real captures. Running the generic preset here would benchmark
  a misconfiguration, the same reasoning that made us scale msplat's schedules.

Two checks that came back clean, recorded because their failure modes have bitten this repo before:

- **Coordinate frame verified by geometry, not by score** — splats centre on the origin
  (0, −0.01, 0) with radius median 1.40. No `--keep-crs` equivalent is needed, unlike msplat.
- **Background convention is irrelevant to its score.** It trains with `background-mode black`
  against white-background images, which is what made Brush score below a constant image. Rendered
  over white it scores 31.72 dB and over black 31.71 — a 0.01 dB difference, because it paints its
  own background opaquely. Our white-background evaluation does not penalise it.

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
  reads. The metal-gauss rows of the README's budget table were re-measured after the September
  change; its competitor rows were not, and predate it. The short budgets were re-measured for
  metal-gauss and msplat together on 2026-12-27: see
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
- Run-to-run noise floors: ours **0.19 dB**, Brush **0.74**, spirula **0.15–1.27**, msplat **3.35**
  (no seed flag).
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
| `bench/compare/sweep8.py` | the 8-scene x 4-implementation sweep; resumable, skips completed cells |
| `bench/compare/pareto.py` | one implementation across the iteration ladder on one scene |
| `bench/compare/run_spirula.py` | spirula-studio driver (viewer disabled, seed cloud matched) |
| `bench/compare/variance.py` | repeat one configuration N times; reports mean, stdev, range |
| `bench/compare/plot_pareto_scenes.py` | the Pareto SVG; `--scenes lego` for the single-scene version |
| `bench/compare/collect_timelapse.py` | checkpoints from all four trainers on an equal wall-clock budget |
| `bench/compare/render_timelapse.py` | scores those checkpoints into a frames JSON |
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
