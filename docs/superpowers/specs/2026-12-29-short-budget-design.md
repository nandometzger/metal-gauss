# Short-budget quality: design

2026-12-29. Status: draft for approval.

## Intent

The December re-measure (bench/results/sweep8_v2) put metal-gauss second of the
four Apple Silicon trainers: spirula-studio leads at every time budget, by
2.1 dB at 30 s (26.0 vs 23.9, 8-scene mean) and 2.2 dB at 1 min. The aim is to
make metal-gauss competitive again, **short budgets first** (30 s to 3 min,
the rungs of 500 to 4000 steps), long budgets afterwards in a separate design.

## What the measurements already say

* At equal steps spirula is ahead from the first rung, and not because it has
  more splats: at 500 steps it has done no densification yet (it still holds
  its 100k seed splats) and scores 23.8 dB on lego against metal-gauss's 20.6
  with 27k. The early gap is how fast a fixed set of splats is optimised.
* metal-gauss's PSNR *falls* from 500 to 1000 steps on ficus (21.5 -> 19.2),
  chair (22.3 -> 21.8) and mic (25.1 -> 22.2). `auto_budget` jumps from 30k to
  100k splats at exactly 1000 steps, a threshold set from lego alone.
* Per-step cost is not the problem at these budgets: metal-gauss is the
  fastest per step of the four at 100k splats.

## Goals

* Higher 8-scene mean PSNR at 500, 1000, 2000 and 4000 steps, and therefore
  in the 30 s, 1 min and 3 min columns of the budget table.
* No regression at 7000 and 15000 steps beyond the noise floor.
* No slower per step, unless the PSNR gain at equal wall-clock pays for it.

## Non-goals

* Long budgets (capacity beyond 100k, longer schedules). Next design.
* Kernel speed. LichtFeld appears much cheaper per splat; a separate study.
* Features for real captures (appearance, exposure). Synthetic first.

## Anti-goals

* Copying code from spirula-studio or LichtFeld Studio. Both are GPL-3.0 and
  metal-gauss is MIT: ideas are reimplemented from their description, never
  from their source.
* Deciding from lego alone. That is how `auto_budget` came to cost ficus
  3.9 dB at 15k and how the 1000-step dip got in.
* Tuning on the split the benchmark reports. Until now defaults were chosen
  on the official test views; from here they are chosen on the validation
  split and the test split is only for reporting.

## Approaches considered

* **A. One idea at a time, measured (chosen).** Each idea enters as an opt-in
  flag, is compared against the unchanged trainer on all 8 scenes, and becomes
  a default only on evidence. Slower than B to the first big jump, but every
  default change carries its own measured worth, which is how this repository
  has always decided defaults (bench/results/NEGATIVE_RESULTS.md).
* B. Adopt spirula's whole short-run recipe, then ablate. Fastest to a large
  change, but attribution comes only afterwards, and a recipe tuned for one
  optimiser can regress scenes when transplanted.
* C. Speed first. Helps long budgets most; at short budgets metal-gauss is
  already the fastest per step.

## Candidate ideas, in test order

1. **Learning rates.** spirula's are 2-4x higher on scales (2e-2 decaying to
   5e-3, vs a constant 5e-3), opacity (2.5e-2 vs 1e-2), DC colour (5e-3 vs
   2.5e-3) and higher SH (2.5e-4 vs 1.25e-4), with a late drop to 0.1x after
   85% of the run.
2. **Capacity at 1000 steps.** The 30k/100k threshold in `auto_budget`, and
   the capacity ramp (`start_active`), re-measured on all 8 scenes.
3. **Scale-aware position steps.** Position updates proportional to each
   splat's own size rather than one scene-wide rate.
4. **Blur-tolerant SSIM.** Both spirula and LichtFeld use an SSIM variant
   tolerant of blur in place of plain SSIM. *Deferred:* it forgives a photo
   blurrier than the render, which helps real captures; these renders are
   exactly sharp, and LichtFeld turns its own version off below 1200 px.
5. **Initial sizes and opacities.** How the random seed cloud starts.

The LichtFeld short benchmark running today may add candidates (it grows to
5M splats by step 500); they join the list behind these.

## Protocol (decided)

* **Screening:** all 8 scenes at 500, 1000 and 2000 steps, seeded, each
  variant paired with the unchanged trainer at the same seed, scored on the
  **validation** split (100 views).
* **Adoption rule:** the 8-scene mean gain's paired 95% interval excludes
  zero at the rungs the idea targets, and no scene loses more than 0.3 dB.
  *Amended 2026-12-29 (user's decision, after the A/A run):* identical runs
  move a scene by up to 0.37 dB at 1000 steps, so a scene below the 0.3 dB bar
  in a variant whose interval passes is re-run three more times on both
  sides, and the bar applies to the mean of all runs (`bench/paired.py
  --confirm`).
  Ideas that pass are combined and re-screened together, since gains need not
  add.
* **Confirmation:** the combined defaults at 4000, 7000 and 15000 steps on
  validation (no regression), then the full metal-gauss ladder on the test
  split, overnight, for the README table. Wall-clock is recorded for every
  run; a change that costs time is judged at equal time.
* **Schedule:** GPU experiments in the daytime only; 22:00-07:00 belongs to
  the competitor sweeps. The GPU lock protocol applies.

## Left to the builder

* Flag names and the grid of values per idea.
* How the validation split is selected (`--heldout-split val` on the trainer,
  defaulting to test).
* The noise floor estimate used to read the intervals.
