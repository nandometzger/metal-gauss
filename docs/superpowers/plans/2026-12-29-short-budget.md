# Short-budget quality Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Raise metal-gauss's 8-scene mean PSNR at 500-4000 steps by testing five ideas one at a time against the unchanged trainer, and adopting only what the evidence supports.

**Architecture:** Every idea enters `metal_gauss/train.py` as an option whose default reproduces today's trainer exactly. `bench/nerf_synthetic_sweep.py` runs a variant on all 8 scenes, scored on the validation split; `bench/paired.py` compares a variant JSON against its control and applies the adoption rule. Adopted options become defaults in a final task.

**Tech Stack:** Python 3, torch (MPS), the repo's Metal kernels, pytest.

**Spec:** `docs/superpowers/specs/2026-12-29-short-budget-design.md`

## Global Constraints

- No code from spirula-studio or LichtFeld Studio (GPL-3.0); metal-gauss is MIT. Ideas only, written from their description.
- Decisions on the **validation** split; the test split only for reported numbers.
- Every variant is paired with a control at the same `--seed` (default 0), same steps, same scenes.
- Adoption rule: the 8-scene mean gain's paired 95% interval excludes zero at the rungs the idea targets, and no scene loses more than 0.3 dB.
- Every new option's default reproduces the current trainer bit-for-bit in its resolved config and in behaviour.
- GPU runs only 07:00-22:00, holding `~/.cache/gpu-bench.lock` ("metal-gauss-session <what> <end HH:MM>"), and never while another session's lock is present.
- No home-directory paths or usernames in committed files.
- Commits end with the session's Co-Authored-By / Claude-Session lines.
- Screening rungs: 500, 1000, 2000 steps. Results under `bench/results/shortbudget/`; every outcome, adopted or not, logged in `bench/results/shortbudget/LOG.md`, and rejected ideas also in `bench/results/NEGATIVE_RESULTS.md`.

## Review Focus

- Control and variant JSONs from different protocols (split, steps, scenes, seed, resolution): `paired.py` must refuse, naming the field, not compare.
- A scene failed or missing in one arm: `paired.py` must refuse rather than average over different scene sets.
- `--set` with a value that should be a number or bool: it must reach the trainer typed, or the runner's requested-vs-resolved check reports a false divergence.
- New options at their defaults must leave `resolved` identical apart from the new keys, so old sweep rows stay comparable.
- A checkpoint written before these options exists does not resume (its config lacks the new keys). That is the existing rule for any new option; it should fail with the usual mismatch message, not a KeyError.

---

### Task 1: Hold out the validation split

**Files:**
- Modify: `metal_gauss/blender.py` (`load_blender`), `metal_gauss/train.py` (argument + call site at the `load_blender(args.blender, ...)` line), `bench/nerf_synthetic_sweep.py` (argument, spec, protocol)
- Test: `tests/test_blender_loading.py`

**Interfaces:**
- Produces: `load_blender(root, max_resolution=800, n_init=100_000, seed=0, heldout_split: str = "test") -> Scene`; trainer flag `--heldout-split {test,val}` (default `test`), reported in `resolved["heldout_split"]`; sweep flag `--heldout-split` forwarded into the spec and written to `protocol["split"]` as `"official Blender train/<split>"`.

- [ ] **Step 1: Write the failing tests.** Extend `_write_scene` to also write a `val` split (n_val=4). Tests:
  - `test_heldout_split_defaults_to_test`: `len(load_blender(root).heldout) == 5`.
  - `test_heldout_split_val_reads_the_validation_views`: `len(load_blender(root, heldout_split="val").heldout) == 4`, and its first view's camera centre equals the val JSON's first `transform_matrix` translation.
  - `test_heldout_split_never_uses_training_views`: with `heldout_split="train"`, `load_blender` raises `ValueError` naming the allowed splits.
- [ ] **Step 2: Run** `python -m pytest -q tests/test_blender_loading.py`. Expected: the three new tests FAIL (unexpected keyword).
- [ ] **Step 3: Implement** the keyword in `load_blender` (allowed: `"test"`, `"val"`), the trainer flag (choices `test`, `val`) passed through, and the sweep flag.
- [ ] **Step 4: Run** `python -m pytest -q tests/`. Expected: all pass.
- [ ] **Step 5: Commit** "Let a run hold out the validation split instead of the test split".

### Task 2: Paired comparison and the controls

**Files:**
- Modify: `bench/nerf_synthetic_sweep.py` (repeatable `--set KEY=VALUE`)
- Create: `bench/paired.py`, `tests/test_paired.py`, `bench/results/shortbudget/LOG.md`

**Interfaces:**
- Produces:
  - sweep: `--set KEY=VALUE` (repeatable). Each value is parsed by `parse_value(s: str) -> int | float | bool | str` (`"true"`/`"false"` -> bool, then int, then float, else str), stored as `spec[KEY.replace("-", "_")]`, and listed in `protocol["set"]`.
  - `bench/paired.py`: `compare(control: dict, variant: dict) -> dict` with keys `per_scene` (scene -> variant minus control, dB), `mean`, `ci95` (tuple, paired t-interval, t = 2.365 for 8 scenes, t from the Student table for other n), `worst` (scene, delta), `adopt` (bool, the adoption rule). CLI: `python bench/paired.py CONTROL.json VARIANT.json [...]` prints one row per variant.
- Consumes: Task 1's `protocol["split"]`.

- [ ] **Step 1: Write the failing tests** in `tests/test_paired.py`:
  - `test_parse_value_types`: `parse_value("2e-2") == 0.02`, `parse_value("30000") == 30000` (an int), `parse_value("false") is False`, `parse_value("scale") == "scale"`.
  - `test_compare_reports_the_paired_mean_and_interval`: two synthetic JSONs over 8 scenes with deltas `[0.5, 0.4, 0.6, 0.5, 0.3, 0.7, 0.5, 0.5]` give `mean == 0.5` and `ci95[0] > 0` and `adopt is True`.
  - `test_one_scene_losing_more_than_0_3_db_blocks_adoption`: deltas all +1.0 except one -0.31 give `adopt is False`.
  - `test_protocol_mismatch_is_refused`: control with split test, variant with split val raises `ValueError` whose message contains `"split"`; the same for `steps` and `resolution`.
  - `test_missing_scene_is_refused`: a variant with 7 ok scenes raises `ValueError` naming the missing scene.
- [ ] **Step 2: Run** `python -m pytest -q tests/test_paired.py`. Expected: FAIL (no module).
- [ ] **Step 3: Implement** `parse_value` (in `bench/nerf_synthetic_sweep.py`, imported by the test) and `bench/paired.py`. Compare `protocol` on every key except `set`; compare scene sets on `status == "ok"` rows.
- [ ] **Step 4: Run** `python -m pytest -q tests/`. Expected: all pass.
- [ ] **Step 5: Commit** "Compare a variant with its control, scene by scene, and say whether it passes".
- [ ] **Step 6: Run the controls** (GPU, lock held): `python bench/nerf_synthetic_sweep.py --heldout-split val --steps N --out bench/results/shortbudget/control_N.json` for N in 500, 1000, 2000, plus a repeat `control_1000_b.json`.
- [ ] **Step 7: Noise floor.** `python bench/paired.py control_1000.json control_1000_b.json`. Record the A/A mean, interval and worst scene in LOG.md. If the A/A interval excludes zero or the worst scene exceeds 0.3 dB, stop and report: the adoption rule is not usable at that noise.
- [ ] **Step 8: Commit** the control JSONs and LOG.md.

### Task 3: Learning rates

**Files:**
- Modify: `metal_gauss/train.py` (`make_optimizer`, the per-step LR update in `train`, arguments)
- Test: `tests/test_trainer.py`

**Interfaces:**
- Produces: flags `--lr-scales` (default 5e-3), `--lr-scales-end` (default None = same as `--lr-scales`, constant), `--lr-quats` (default 1e-3), `--lr-sh-dc` (default 2.5e-3; SH rest stays `lr_sh_dc / --sh-lr-div`), `--late-lr-scale` (default 1.0), `--late-lr-start` (default 0.85, fraction of steps). Existing `--lr-opac` unchanged. `make_optimizer(p, lr_means0, *, lr_opac, lr_scales=5e-3, lr_quats=1e-3, lr_sh_dc=2.5e-3, sh_lr_div, ...)`. A pure function `lr_multipliers(step: int, steps: int, *, lr_scales: float, lr_scales_end: float | None, late_lr_scale: float, late_lr_start: float) -> dict[str, float]` returning the scales group's LR and the late multiplier for every group.
- Consumes: nothing new.

- [ ] **Step 1: Write the failing tests**:
  - `test_default_learning_rates_are_unchanged`: `make_optimizer` with defaults gives group LRs means=lr_means0, scales 5e-3, quats 1e-3, opac 1e-2, sh_dc 2.5e-3, sh_rest 1.25e-4.
  - `test_scales_lr_decays_exponentially_to_its_end_value`: `lr_scales=2e-2, lr_scales_end=5e-3, steps=1000`: scales LR 2e-2 at step 0, 5e-3 at step 1000, 1e-2 (within 1e-9) at step 500.
  - `test_late_lr_drop_applies_after_its_start`: `late_lr_scale=0.1, late_lr_start=0.85, steps=1000`: multiplier 1.0 at step 850, 0.1 at step 851.
  - `test_defaults_make_every_multiplier_one`.
- [ ] **Step 2: Run** `python -m pytest -q tests/test_trainer.py -k "learning_rate or lr_"`. Expected: FAIL.
- [ ] **Step 3: Implement** the flags, `lr_multipliers`, and its use in the step loop (scales group LR and the late multiplier on every group, means' existing decay times the multiplier).
- [ ] **Step 4: Run** `python -m pytest -q tests/`. Expected: all pass. Then one real 500-step lego run at defaults: its `resolved` differs from a pre-change run only by the new keys, and its PSNR matches the pre-change control to within 0.05 dB.
- [ ] **Step 5: Commit** "Make every learning rate an option, defaults unchanged".
- [ ] **Step 6: Screen at 1000 steps** (one sweep per variant, `--heldout-split val --steps 1000 --set ...`):
  - L1 `lr-scales=2e-2 lr-scales-end=5e-3`
  - L2 `lr-opac=2.5e-2`
  - L3 `lr-sh-dc=5e-3`
  - L4 L1+L2+L3
  - L5 L4 + `late-lr-scale=0.1`
- [ ] **Step 7: Confirm** the best of L1-L5 at 500 and 2000 steps. Compare each with `bench/paired.py`, log every row in LOG.md, the rejected ones also in NEGATIVE_RESULTS.md. Commit.

### Task 4: Capacity at 1000 steps

**Files:**
- Modify (only if the evidence says so): `metal_gauss/schedule.py` (`auto_budget` and its docstring table), `tests/test_schedule.py`

**Interfaces:**
- Consumes: existing flags `--budget`, `--start-active`.

- [ ] **Step 1: Screen** at 1000 and 2000 steps: `--set budget=30000`, `--set budget=50000`, and today's auto (100k), plus `--set start-active=100000` with budget 100k (no ramp). Compare each with the control. Log.
- [ ] **Step 2: If a setting passes the adoption rule**, write the failing test in `tests/test_schedule.py` pinning the new `auto_budget` value at the affected step counts (e.g. `auto_budget(1000) == <measured winner>`), run it (FAIL), change `auto_budget`, replace the lego-only rationale in its docstring with the 8-scene table, run `python -m pytest -q tests/` (PASS), commit "Choose the 1000-step capacity on all 8 scenes". Otherwise log the null result and commit the log.

### Task 5: Position steps scaled to each splat's size

**Files:**
- Modify: `metal_gauss/train.py` (argument; the step loop around `opt.step`)
- Test: `tests/test_trainer.py`

**Interfaces:**
- Produces: flag `--means-step {scene,size}` (default `scene`). Pure function `size_scaled_step(old: Tensor, new: Tensor, log_scales: Tensor, active: int) -> Tensor` returning `old + (new - old) * f`, where `f = (mean_i exp(log_scales_i)) / median over active rows`, clamped to [0.1, 10], applied to active rows only.

- [ ] **Step 1: Write the failing tests**: a splat twice the median size moves twice as far as one at the median; one 100x the median moves 10x (the clamp); inactive rows are returned unchanged; `--means-step scene` leaves `means` exactly as `opt.step` wrote it.
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement**: under `size`, copy the active means before `opt.step` and apply `size_scaled_step` after it (before `add_noise`).
- [ ] **Step 4: Run** `python -m pytest -q tests/`. Expected: all pass.
- [ ] **Step 5: Commit** "Optionally scale each splat's position step by its size".
- [ ] **Step 6: Screen** at 500/1000/2000, log, commit.

### Task 6: Initial opacity and size

**Files:**
- Modify: `metal_gauss/train.py` (`init_params`, arguments)
- Test: `tests/test_trainer.py`

**Interfaces:**
- Produces: flags `--init-opacity` (default `sigmoid(-2)` = 0.11920292) and `--init-scale-mult` (default 1.0); `init_params(scene, budget, device, *, init_opacity=0.11920292, init_scale_mult=1.0)`.

- [ ] **Step 1: Write the failing tests**: defaults give `logit_opac == -2.0` everywhere and the same `log_scales` as before; `init_opacity=0.3` gives `sigmoid(logit_opac) == 0.3` (within 1e-6); `init_scale_mult=2` adds `log(2)` to every `log_scales` entry.
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `python -m pytest -q tests/`. Expected: all pass.
- [ ] **Step 5: Commit** "Make the initial opacity and size options".
- [ ] **Step 6: Screen** at 1000 steps: opacity 0.05, 0.3, 0.5; scale mult 0.5, 2. Confirm the best at 500/2000. Log, commit.

### Task 7: Combine, confirm, adopt

**Files:**
- Modify: `metal_gauss/train.py` (defaults of the adopted options), `metal_gauss/schedule.py` if Task 4 changed it, `tests/test_trainer.py` (the default-pinning tests from Tasks 3, 5, 6 move to the new values), `docs/BENCHMARKS.md` (a short "short-budget defaults" note pointing at LOG.md)

- [ ] **Step 1: Screen the combination** of every adopted setting at 500/1000/2000 against the control; it must pass the rule on its own (gains need not add). If it fails, drop the smallest contributor and re-screen.
- [ ] **Step 2: Confirm** at 4000, 7000 and 15000 steps on val against controls at the same steps: the 7000 and 15000 means must not fall by more than the A/A interval's width. Log wall-clock alongside: a slower combination is judged at equal time.
- [ ] **Step 3: Change the defaults**, update the pinning tests first (FAIL), then the defaults (PASS), `python -m pytest -q tests/` all green.
- [ ] **Step 4: Commit** "Adopt the short-budget settings that held on all 8 scenes", with the per-rung 8-scene table in the message.
- [ ] **Step 5: Hand back** to the user: the table, and the request for an overnight test-split ladder (`bench/compare/sweep8.py --impls metal-gauss`) to update the README, scheduled around the competitor sweeps.

### Deferred: blur-tolerant SSIM

Not in this plan. It forgives a photo blurrier than the render, which helps real captures with defocus or motion blur; these renders are exactly sharp, and LichtFeld turns its own version off below 1200 px. Revisit for real-capture work.
