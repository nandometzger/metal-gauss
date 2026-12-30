"""Checkpoints from every trainer, indexed by WALL-CLOCK, for the
convergence comparison.

Every result in this repo is a number in a table. The claim those numbers make
-- that we reach a given quality soonest -- is far easier to see than to read,
so this collects the material for a side-by-side animation.

Two decisions worth stating.

**Wall-clock, not iteration.** Animating by step would show three methods
finishing together and hide the entire point. The x axis is elapsed seconds.

**Every frame is a finished run.** Each lane is a ladder of separate runs at
rising step counts, each the trainer's benchmark configuration, each timed from
launch to exit. A frame is what that trainer gives you if you stop at that
time, the measurement the equal-time chart makes. (Mid-run checkpoints of one
long run are a different measurement, and an uneven one: see STEPS.)

With --steps, the old single-run mode remains: one run per lane, its
checkpoints timed by file mtime, since per-step cost is not constant.

Runs are strictly sequential. The output is a wall-clock claim, so a contended
GPU would invalidate all of it.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bench.provenance import env as _env  # noqa: E402
from bench.runner import RunDiverged, RunFailed, require_gpu_exclusive  # noqa: E402
from bench.runner import run as run_trainer  # noqa: E402

from bench.compare import pareto, run_lichtfeld, run_spirula  # noqa: E402
from bench.paths import brush_bin, competitor_versions, msplat_bin  # noqa: E402

# EQUAL WALL-CLOCK, not equal iterations. Pinning every lane to the same step
# count is exactly the matched-iteration comparison this repo exists to reject,
# and it is what made msplat "finish" at 66s while metal-gauss ran to 187s --
# reading as though msplat had won the race by stopping first.
#
# Each lane instead gets ~390 seconds and runs however many iterations fit,
# sized from the measured lego timings (sweep8_v2; sweep8_sb for metal-gauss's
# current defaults; sweep8_lf for LichtFeld):
#   metal-gauss  7000 -> 82s, 15000 -> 198s     brush     7000 -> 265s, 15000 -> 617s
#   msplat       7000 -> 39s, 15000 -> 198s     spirula   7000 -> 398s
#   lichtfeld    1000 -> 158s, 2000 -> 386s
# msplat and brush are interpolated to land near 390s. Slight over/undershoot
# is harmless: the animation plots real elapsed time, so a lane that finishes
# at 370s or 410s simply stamps DONE there.
#
# metal-gauss is NOT extrapolated: it runs to 15000 steps, its largest
# benchmark row, and stamps DONE early. Past 15000 steps auto_budget ramps on to
# 500k splats and the default resolution schedule (steps // 3) stretches, so a
# longer run is a configuration no benchmark row measured. 28000 steps was
# tried: 500k splats, quarter resolution until step 9333, 947s, and 26 dB at 390s.
#
# EVERY lane is a ladder of finished runs. A frame is what you would have if
# you stopped training at that moment, which is what the equal-time chart
# measures. Mid-run checkpoints of one long run measure something else, and
# not evenly: metal-gauss's coarse-to-fine schedule left its 15000-step run at
# 21-27 dB for its first 100 s, while its finished 4000-step run has 32.6 dB at
# 46 s. msplat and LichtFeld were ladders already, because neither can keep its
# intermediate states, so the lanes also mixed two measurements.
WALL_BUDGET_S = 390
STEPS = {"metal-gauss-ladder": 15000, "spirula-ladder": 7000, "lichtfeld-ladder": 2000,
         "msplat-ladder": 20000, "brush-ladder": 10000}
DEFAULT_IMPLS = ["metal-gauss-ladder", "spirula-ladder", "lichtfeld-ladder",
                 "msplat-ladder", "brush-ladder"]
# The trainer each ladder runs, as rows and frames name it.
LADDER_TRAINER = {"metal-gauss-ladder": "metal-gauss", "spirula-ladder": "spirula",
                  "brush-ladder": "brush"}
# LichtFeld's cost rises steeply until it reaches its 5M-splat cap near 1000
# steps (500 -> 40s, 1000 -> 158s), so the rungs are dense there.
LICHTFELD_RUNGS = [100, 250, 500, 750, 1000, 1250, 1500, 1750, 2000]


def ladder_rungs(impl: str, steps: int) -> list[int]:
    """The step counts of a ladder lane's separate runs, rising to `steps`."""
    if impl == "lichtfeld-ladder":
        rungs = LICHTFELD_RUNGS
    elif impl == "metal-gauss-ladder":
        # The benchmark's step counts plus fill-ins, so the frames are about
        # evenly spaced in time: 13 runs, ~11 min on lego.
        rungs = [100, 250, 500, 750, 1000, 1500, 2000, 3000, 4000, 5000, 7000,
                 10000, 15000]
    elif impl == "spirula-ladder":
        # spirula's cost per step rises as it densifies (2000 -> 61s,
        # 7000 -> 398s), so the top end is dense: 11 runs, ~23 min.
        rungs = [100, 250, 500, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 7000]
    elif impl == "brush-ladder":
        # 11 runs, ~30 min: Brush is the slowest per step at these lengths.
        rungs = [250, 500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8500, 10000]
    elif impl == "msplat-ladder":
        # Rungs must cover the WALL-CLOCK span evenly, not the iteration span.
        # The original hardcoded list stopped at 6000 and jumped to `steps`;
        # at steps=19000 that left msplat's lane frozen from 40s to 379s, which
        # reads as a crashed run rather than a slow one. msplat's cost is
        # roughly quadratic in iterations here (6000 -> 40s, 19000 -> 379s), so
        # evenly spaced TIME needs rungs bunched toward the top end.
        rungs = [100, 250, 500, 750, 1000, 1500, 2000, 3000, 4000, 5000, 6000]
        if steps > 6000:
            n_hi = 8
            rungs = rungs + [int(round(steps * (t / n_hi) ** 0.51 / 100)) * 100
                             for t in range(1, n_hi + 1)]
    else:
        raise ValueError(f"{impl} is not a ladder lane")
    return sorted({r for r in rungs if r <= steps} | {steps})


def lane_cmd(impl: str, scene: Path, scene_ns: str, steps: int, every: int,
             outdir: Path, res: int) -> tuple[list, str]:
    """The command and working directory of a lane that is one run."""
    if impl == "spirula":
        # The benchmark's own command, so the lane trains as its rows do (on
        # white: the lane recorded on black understated it). Two additions:
        # --save-only-latest-checkpoint defaults to 1 and DELETES older
        # checkpoints as training proceeds, which would yield a one-frame
        # timelapse; and a checkpoint every `every` steps.
        cmd = run_spirula.train_cmd(scene_ns, steps, "synthetic", outdir, "tl") + [
            "--steps-per-save", str(every), "--save-only-latest-checkpoint", "0"]
        return cmd, "/tmp"
    if impl == "metal-gauss":
        return [sys.executable, "-m", "metal_gauss.train", "--blender", str(scene),
                "--steps", str(steps), "--max-resolution", str(res),
                "--eval-every", str(steps * 10),
                "--export", str(outdir / "mg.ply"), "--export-every", str(every)], str(ROOT)
    if impl == "msplat":
        return [msplat_bin(), "--input", scene_ns, "--num-iters", str(steps),
                "--keep-crs", "--output", str(outdir / "ms.ply"),
                "--save-every", str(every)], "/tmp"
    if impl == "brush":
        return [brush_bin(), str(scene), "--total-steps", str(steps),
                "--max-resolution", str(res), "--sh-degree", "3",
                "--export-every", str(every), "--export-path", str(outdir),
                "--export-name", "br_{iter}.ply"], str(outdir)
    raise SystemExit(f"unknown impl {impl}")


def collect_lichtfeld(scene_ns: str, steps: int, outdir: Path) -> list[dict]:
    """LichtFeld's lane: a ladder of separate runs, as msplat's.

    LichtFeld's --iter rescales its whole schedule, and a snapshot of its
    project is ~3 GB at 5M splats, so one run's intermediate states are not
    kept. Each frame is a run that ENDED at that step count, with its schedule
    finished, which flatters this lane against metal-gauss's mid-run
    checkpoints, never the reverse. Each run is the benchmark's own command,
    scored in the dataset's frame, and kept only if LichtFeld logged the step
    count it was asked for.
    """
    rows = []
    for n in ladder_rungs("lichtfeld-ladder", steps):
        rundir = outdir / f"run_{n:06d}"
        shutil.rmtree(rundir, ignore_errors=True)
        t1 = time.time()
        q = subprocess.run(run_lichtfeld.train_cmd(scene_ns, n, rundir),
                           capture_output=True, text=True)
        el = time.time() - t1
        exported = rundir / f"splat_{n}.ply"
        got = run_lichtfeld.steps_done(q.stdout + q.stderr)
        if q.returncode != 0 or not exported.exists() or got != n:
            tail = ((q.stderr or q.stdout).strip().splitlines() or ["?"])[-1]
            print(f"  lichtfeld {n:>6}: FAILED (logged {got} steps) {tail[:80]}", flush=True)
            shutil.rmtree(rundir, ignore_errors=True)
            continue
        dst = outdir / f"lf_{n:06d}.ply"
        run_lichtfeld.to_dataset_frame(exported, dst)
        exported.unlink()
        (rundir / "project.licht").unlink(missing_ok=True)
        rows.append({"impl": "lichtfeld", "ply": str(dst), "t": round(el, 2), "iters": n})
        print(f"  lichtfeld {n:>6} iters  {el:6.1f}s", flush=True)
    if rows:
        rows.append({"impl": "lichtfeld", "done_at": rows[-1]["t"]})
    return rows


def run_rung(trainer: str, n: int, scene: Path, scene_ns: str, outdir: Path,
             res: int) -> Path | None:
    """One finished run of `trainer` at n steps, exactly as its benchmark row
    ran it. Its exported ply, or None if it failed or stopped short."""
    if trainer == "metal-gauss":
        ply = outdir / f"mg_{n:06d}.ply"
        try:
            run_trainer(pareto.metal_gauss_spec(scene, n, res, ply))
        except (RunFailed, RunDiverged) as e:
            print(f"  metal-gauss {n:>6}: FAILED {str(e)[:90]}", flush=True)
            return None
        return ply if ply.exists() else None
    if trainer == "brush":
        ply = outdir / f"br_{n:06d}.ply"
        cmd, cwd = pareto.brush_cmd(scene, n, res, ply)
        p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, cwd=cwd)
        if not ply.exists():     # --export-name expands {iter}; adopt what it wrote
            cand = sorted(ply.parent.glob(ply.name.replace(".ply", "_*.ply")))
            if cand:
                cand[-1].rename(ply)
        return ply if p.returncode == 0 and ply.exists() else None
    if trainer == "spirula":
        name = f"tl_{n:06d}"
        shutil.rmtree(outdir / name, ignore_errors=True)
        p = subprocess.run(run_spirula.train_cmd(scene_ns, n, "synthetic", outdir, name),
                           capture_output=True, text=True, cwd="/tmp")
        found = run_spirula.find_output(outdir / name)
        # kept only if spirula says it reached the step count it was asked for
        if p.returncode != 0 or found is None or found[1] != n:
            return None
        return found[0]
    raise ValueError(f"no rung runner for {trainer}")


def collect_ladder(impl: str, scene: Path, scene_ns: str, steps: int, outdir: Path,
                   res: int) -> list[dict]:
    """A lane of separate finished runs, each timed from launch to exit."""
    trainer, rows = LADDER_TRAINER[impl], []
    for n in ladder_rungs(impl, steps):
        t0 = time.perf_counter()
        ply = run_rung(trainer, n, scene, scene_ns, outdir, res)
        wall = time.perf_counter() - t0
        if ply is None:
            print(f"  {trainer} {n:>6}: dropped (failed or stopped short)", flush=True)
            continue
        rows.append({"impl": trainer, "ply": str(ply), "t": round(wall, 2), "iters": n})
        print(f"  {trainer} {n:>6} iters  {wall:6.1f}s", flush=True)
    if rows:
        rows.append({"impl": trainer, "done_at": rows[-1]["t"]})
    return rows


def portable(obj):
    """obj with this machine's home directory written as ~, as committed results say it."""
    home = str(Path.home())
    if isinstance(obj, dict):
        return {k: portable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [portable(v) for v in obj]
    if isinstance(obj, str) and (obj == home or obj.startswith(home + "/")):
        return "~" + obj[len(home):]
    return obj


def collect(impl: str, scene: Path, scene_ns: str, steps: int, every: int,
            outdir: Path, res: int) -> list[dict]:
    outdir.mkdir(parents=True, exist_ok=True)
    for f in outdir.glob("*.ply"):
        f.unlink()

    if impl == "lichtfeld-ladder":
        return collect_lichtfeld(scene_ns, steps, outdir)

    if impl in LADDER_TRAINER:
        return collect_ladder(impl, scene, scene_ns, steps, outdir, res)

    if impl == "msplat-ladder":
        # msplat's --save-every OVERWRITES --output rather than writing
        # numbered files, so one run yields one checkpoint. Instead run a
        # ladder of separate runs at increasing iteration counts, each
        # contributing one point.
        #
        # This is fair rather than a workaround: metal-gauss's t0 is process
        # start, so its checkpoint times already include its startup, and each
        # ladder run includes its own. Every method's elapsed time therefore
        # means the same thing -- time from launch to reaching this state.
        # Rungs cover the wall-clock span evenly: see ladder_rungs.
        rows = []
        for n in ladder_rungs(impl, steps):
            dst = outdir / f"ms_{n:06d}.ply"
            t1 = time.time()
            q = subprocess.run([msplat_bin(), "--input", scene_ns, "--num-iters", str(n),
                                "--keep-crs", "--output", str(dst)],
                               capture_output=True, text=True, cwd="/tmp")
            el = time.time() - t1
            if not dst.exists():
                tail = ((q.stderr or q.stdout).strip().splitlines() or ["?"])[-1]
                print(f"  msplat {n:>6}: FAILED {tail[:90]}", flush=True)
                continue
            rows.append({"impl": "msplat", "ply": str(dst), "t": round(el, 2),
                         "iters": n})
            print(f"  msplat {n:>6} iters  {el:6.1f}s", flush=True)
        if rows:
            print(f"  {'msplat':<12} {len(rows):>3} ladder points, "
                  f"last at {rows[-1]['t']:.1f}s", flush=True)
            rows.append({"impl": "msplat", "done_at": rows[-1]["t"]})
        return rows

    cmd, cwd = lane_cmd(impl, scene, scene_ns, steps, every, outdir, res)

    t0 = time.time()
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, cwd=cwd)
    total = time.time() - t0
    # spirula nests each checkpoint in its own step-NNNNNN.ckpt directory.
    plys = sorted(outdir.glob("**/*.ply"), key=lambda f: f.stat().st_mtime)
    if not plys:
        tail = ((p.stderr or p.stdout).strip().splitlines() or ["?"])[-1]
        print(f"  {impl}: NO CHECKPOINTS  {tail[:120]}", flush=True)
        return []
    rows = [{"impl": impl, "ply": str(f), "t": round(f.stat().st_mtime - t0, 2)}
            for f in plys]
    # a checkpoint cannot precede the run that produced it
    rows = [r for r in rows if r["t"] >= 0]
    print(f"  {impl:<12} {len(rows):>3} checkpoints over {total/60:.2f} min "
          f"(last at {rows[-1]['t']:.1f}s)", flush=True)
    return rows + [{"impl": impl, "done_at": round(total, 2)}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=str(ROOT / "data" / "nerf_synthetic" / "lego"))
    ap.add_argument("--scene-ns", default="/tmp/cmp_data/lego_ns")
    ap.add_argument("--steps", type=int, default=0,
                    help="0 = per-implementation counts sized for an equal "
                         "WALL-CLOCK budget (see STEPS); a value here forces "
                         "the old matched-iteration behaviour")
    ap.add_argument("--frames", type=int, default=60,
                    help="checkpoints per single-run lane")
    ap.add_argument("--res", type=int, default=800)
    ap.add_argument("--impls", nargs="*", default=DEFAULT_IMPLS)
    ap.add_argument("--out", default=str(ROOT / "bench" / "results" / "timelapse.json"))
    a = ap.parse_args()

    require_gpu_exclusive()          # every row here is a wall-clock claim
    scene = Path(a.scene)
    allrows = []
    used = {}
    mode = ("equal wall-clock, ~%ds/lane" % WALL_BUDGET_S) if not a.steps \
        else f"matched iterations ({a.steps})"
    print(f"{scene.name}, {mode}, {a.frames} checkpoints per lane, "
          f"strictly sequential\n")
    for impl in a.impls:
        steps = a.steps or STEPS.get(impl)
        if steps is None:
            print(f"  {impl}: no step count configured, skipped", flush=True)
            continue
        used[impl] = steps
        # Checkpoint density is scaled per lane so every lane yields a similar
        # NUMBER of frames despite running different step counts -- otherwise
        # the lane with the most iterations animates smoothly and the others
        # stutter, which reads as a quality difference rather than a schedule one.
        every = max(1, round(steps / a.frames))
        allrows += collect(impl, scene, a.scene_ns, steps, every,
                           Path(f"/tmp/timelapse/{impl}"), a.res)
        Path(a.out).write_text(json.dumps(
            {"schema": 1, "env": _env(),
             "config": {"scene": scene.name, "steps_per_impl": used,
                        "wall_budget_s": None if a.steps else WALL_BUDGET_S,
                        "frames": a.frames, "resolution": a.res,
                        "builds": portable(competitor_versions())},
             "rows": allrows}, indent=2, default=str))
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
