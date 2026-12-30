# LichtFeld Studio, dev branch: NeRF-synthetic, all 8 scenes

**This is a development snapshot, not a release.** LichtFeld Studio trains on
Apple Silicon only on its `dev` branch, through a Metal backend that has not
shipped in a release. These rows are from dev commit `cdcaa3479`, the last dev
commit whose upstream macOS CI built green (dev `3217995` fails to link
without CUDA), built on 2026-12-29 with vcpkg `9eec002df1cd`. Every row
records this in its `build` field. A later dev commit, or the first release
with Metal support, may train differently.

## Protocol

The same staged scenes and scorer as `sweep8_v2` (`bench/compare/sweep8.py`):

- the official Blender test views, at 800 px;
- a white background;
- the same seed clouds, from `cmp_data/<scene>_ns`.

`bench/compare/run_lichtfeld.py` settles four things before its numbers mean
what the other trainers' rows mean:

- `--bg-color #FFFFFF`;
- per-photo calibration and exposure correction off;
- its export turned back into the dataset's frame;
- the step count read from its log.

Everything else is LichtFeld's stock setting: the MRNF strategy and its
5 000 000-splat cap, which every run from 1000 steps reaches. Each step count
is a separate run from scratch, and `--iter` rescales its schedule to that
length.

All runs were made on 29 December 2026, alone on the GPU, on a fanless M5
MacBook Air with 24 GB. The runner was at metal-gauss `685d09f` with a clean
tree. That commit has the same tree as `81322d6`, which is it rebased onto #75.

## 8-scene mean

| steps | PSNR | SSIM | s/scene |
|---:|---:|---:|---:|
| 500 | 20.52 | 0.862 | 46 |
| 1 000 | 25.59 | 0.923 | 162 |
| 2 000 | 29.51 | 0.953 | 405 |
| 4 000 | 31.40 | 0.963 | 773 |

LPIPS is not recorded, as for the other trainers in `sweep8_v2`.

## Past 4000 steps

At stock settings, LichtFeld lost quality on all three scenes run past 4000
steps:

| scene | 4000 | 7000 | 15000 |
|---|---:|---:|---:|
| lego | 35.31 | 34.66 (−0.65) | 32.83 (−2.49) |
| drums | 24.55 | 23.18 (−1.37) | 21.52 (−3.04) |
| ficus | 33.33 | 27.21 (−6.12) | 20.06 (−13.27) |

The cause was not investigated, so those rungs were stopped:

- chair was stopped after its 4000-step run;
- the other four scenes were run to 4000 steps only (`logs/sweep_lf_short.sh`).

Only the 500–4000-step rows are compared with the other trainers. The rows
above stay in the JSONs, so the decision can be checked.

## Repeat runs

`repeat/` holds an earlier run of the same binary, settings and scenes, at
500, 1000 and 2000 steps. It was made the same morning and is not used in any
comparison. Across the 24 scene-and-step pairs:

- **PSNR** moves by at most 0.21 dB (ficus, 2000 steps); the median is 0.03 dB.
- **8-scene mean** moves by under 0.03 dB.
- **Wall-clock** moved more. The morning run was 7–10% faster at every step
  count (42, 147 and 379 s against 46, 162 and 405 s). Read the time column to
  about that precision.

## Files

- `<scene>_lichtfeld.json`: one row per step count, with its build.
- `logs/<scene>_lichtfeld.log`: the runner's output.
- `logs/sweep_lf.sh`: the full ladder, 500–15000 steps.
- `logs/sweep_lf_short.sh`: the short-budget ladder.
- `logs/sweep_lf_full.log`: the full ladder's log, including its wait for the GPU lock.
- `logs/switch.log`: the change-over to the short-budget ladder. One line, a
  process listing, was removed from it.
- Paths in all of these are written relative to the repository, or to `~`.
