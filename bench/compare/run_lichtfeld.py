"""Run LichtFeld Studio across the Pareto iteration ladder.

LichtFeld Studio trains on Apple Silicon only on its `dev` branch, through a
Metal backend; releases are CUDA-only. It reads the Nerfstudio layout and
honours `ply_file_path`, so it starts from the SAME seed cloud as every other
row, and with evaluation off it trains on all 100 training views.

Its defaults are set for real captures. Four things had to be settled before
a number from it means what the other rows mean:

  * the background defaults to black. blender_to_nerfstudio.py composites the
    images over WHITE and score_ply.py scores over white; training on black
    is the trap that cost spirula 3-14 dB per scene here.
  * calibration correction (a smooth per-photo warp) and exposure correction
    (a per-photo exposure / white-balance model with a residual grid) are on.
    Both learn per-photo state that the exported .ply does not carry, and
    synthetic scenes have exact cameras and one exposure. They are turned off,
    as spirula's synthetic preset turns off its bilateral grid and per-pixel
    ISP. At 500 steps on lego, exposure correction made no difference
    (19.91 vs 19.89 dB) and cost 7 s.
  * the export is in LichtFeld's own frame: it negates y and z of a
    Blender/Nerfstudio scene when loading it and does not undo that on export.
    Scored as exported, lego at 500 steps was 10.9 dB; turned back, 19.9 dB.
  * `--iter` sets the step count. It rescales LichtFeld's schedule in
    proportion, as the other trainers' schedules scale to their step counts.

Everything else is stock, including the strategy (MRNF) and the splat cap
(5,000,000, which it reaches within 500 steps on lego).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bench.paths import competitor_versions, lichtfeld_bin  # noqa: E402

BIN = Path(lichtfeld_bin())
RESULTS = ROOT / "bench" / "results"
# LichtFeld's internal frame is the dataset's with y and z negated: a 180
# degree turn about x, which is its own inverse.
# A tuple, not an array: this module is imported by the CPU-only CI job,
# which has no numpy, so numpy is imported only where a ply is edited.
_TURN_ABOUT_X = (1, -1, -1)


# The non-stock settings, recorded with every result. See the module docstring.
SETTINGS = [
    # White: what the images were composited onto and what they are scored against.
    "--bg-color", "#FFFFFF",
    "--no-calibration-correction", "--no-exposure-correction",
]


def train_cmd(data, iters: int, outdir) -> list[str]:
    """The headless LichtFeld command for one rung."""
    return [str(BIN), "--headless", "-d", str(data), "-o", str(outdir),
            "--iter", str(iters), *SETTINGS, "--export", "ply"]


def steps_done(log: str) -> int | None:
    """The step LichtFeld says it saved the final model at."""
    found = re.findall(r"Saving final project at iteration (\d+)", log)
    return int(found[-1]) if found else None


def to_dataset_frame(src: Path, dst: Path) -> None:
    """Write LichtFeld's export back in the dataset's frame.

    Edits the raw fields rather than round-tripping through Splats, so the
    scales, opacities and every field this does not need are byte-identical.
    """
    import numpy as np
    from plyfile import PlyData, PlyElement

    from metal_gauss.spz import change_frame

    v = PlyData.read(str(src))["vertex"].data.copy()
    names = v.dtype.names
    rest = sorted((n for n in names if n.startswith("f_rest_")),
                  key=lambda n: int(n.rsplit("_", 1)[1]))
    per = len(rest) // 3                       # stored channel-major
    means = np.stack([v["x"], v["y"], v["z"]], 1)
    wxyz = np.stack([v[f"rot_{i}"] for i in range(4)], 1)
    sh = np.zeros((len(v), 1 + per, 3), np.float32)
    for c in range(3):
        sh[:, 0, c] = v[f"f_dc_{c}"]
        for k in range(per):
            sh[:, 1 + k, c] = v[rest[c * per + k]]
    means, wxyz, sh = change_frame(means, wxyz, sh, np.array(_TURN_ABOUT_X, np.float32))
    for i, axis in enumerate("xyz"):
        v[axis] = means[:, i]
    for i in range(4):
        v[f"rot_{i}"] = wxyz[:, i]
    for c in range(3):
        for k in range(per):
            v[rest[c * per + k]] = sh[:, 1 + k, c]
    for axis in ("ny", "nz"):
        if axis in names:
            v[axis] = -v[axis]
    PlyData([PlyElement.describe(v, "vertex")]).write(str(dst))


def source_commit() -> str | None:
    """The commit the binary was built from, read from its source checkout."""
    src = BIN.parents[1]
    p = subprocess.run(["git", "-C", str(src), "rev-parse", "--short=9", "HEAD"],
                       capture_output=True, text=True)
    return p.stdout.strip() or None


def main() -> None:
    from bench.compare.run_spirula import score

    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=str(ROOT / "data/nerf_synthetic/lego"))
    ap.add_argument("--data", default="/tmp/cmp_data/lego_ns")
    ap.add_argument("--iters", nargs="*", type=int,
                    default=[500, 1000, 2000, 4000, 7000, 15000])
    ap.add_argument("--resolution", type=int, default=800)
    ap.add_argument("--tag", default="",
                    help="suffix for the output dir, so repeated runs of the "
                         "same (scene, iters) do not overwrite each other")
    ap.add_argument("--out", default=str(RESULTS / "pareto_lego_lichtfeld.json"))
    a = ap.parse_args()

    if not BIN.exists():
        raise SystemExit(f"LichtFeld Studio binary not built: {BIN}")
    scene, rows, commit = Path(a.scene), [], source_commit()

    for n in a.iters:
        name = f"{scene.name}_{n}{a.tag}"
        outdir = Path("/tmp/lichtfeld_out") / name
        shutil.rmtree(outdir, ignore_errors=True)
        t0 = time.perf_counter()
        p = subprocess.run(train_cmd(a.data, n, outdir), capture_output=True, text=True)
        wall = time.perf_counter() - t0
        (outdir / "train.log").parent.mkdir(parents=True, exist_ok=True)
        (outdir / "train.log").write_text(p.stdout + p.stderr)

        exported = outdir / f"splat_{n}.ply"
        got = steps_done(p.stdout + p.stderr)
        if p.returncode != 0 or not exported.exists() or got is None:
            tail = ((p.stderr or p.stdout).strip().splitlines() or ["?"])[-1]
            print(f"  lichtfeld {n:>6}  FAILED  {tail[:110]}", flush=True)
            rows.append({"impl": "lichtfeld", "iters": n, "ok": False, "tail": tail[:400]})
            continue
        ply = outdir / f"{name}.ply"
        to_dataset_frame(exported, ply)
        # The raw export and the project file are ~3 GB at 5M splats; the
        # dataset-frame copy is what gets scored and kept.
        exported.unlink()
        (outdir / "project.licht").unlink(missing_ok=True)

        s = score(ply, scene, a.resolution)
        row = {"impl": "lichtfeld", "iters": n, "resolved_steps": got,
               "ok": s.get("psnr") is not None, "wall_s": round(wall, 1), **s}
        build = competitor_versions().get("lichtfeld")
        if build:
            row["build"] = build
        if got != n:
            row["divergence"] = f"requested {n} steps, LichtFeld says {got}"
            print(f"    [DIVERGENCE] {row['divergence']}", flush=True)
        rows.append(row)
        q = f"{s['psnr']:.3f}" if s.get("psnr") else "score FAILED"
        print(f"  lichtfeld {n:>6}  {wall/60:6.2f} min  {q:>12} dB  "
              f"{s.get('n_splats', 0):>9,} splats", flush=True)
        Path(a.out).write_text(json.dumps(
            {"scene": str(scene), "resolution": a.resolution, "binary": str(BIN),
             "lichtfeld_commit": commit or "unrecorded",
             "settings": SETTINGS,
             "rows": rows}, indent=2, default=str))
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
