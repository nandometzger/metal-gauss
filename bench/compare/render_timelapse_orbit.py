"""Render the GIF's panels from a camera that orbits the scene.

The timelapse used to hold one held-out camera still, which shows a model from
one side only. Here the camera starts at that held-out view (r_0 on lego),
turns once about the world's up axis over the whole GIF, and tilts gently up
and down, so each model is seen all the way round as it trains, and keeps
turning through the final hold.

Only the picture moves. The PSNR and SSIM under each panel are still the
20-held-out-view averages from timelapse_frames.json: orbit views have no
ground-truth image, so nothing here is scored.

Each GIF frame shows, for every lane, the latest checkpoint written by that
frame's time (render_timelapse_gif.current, the same rule as the static GIF),
rendered from that frame's orbit pose. Output goes to a scratch directory,
not the repository: the GIF is the artefact. The defaults match
render_timelapse_gif.py's (90 frames, 12 fps, 2 s hold; 336px for its 168px
panels), so the published GIF is:

    python bench/compare/render_timelapse_orbit.py --out /tmp/timelapse_orbit
    python bench/compare/render_timelapse_gif.py --orbit /tmp/timelapse_orbit
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bench.compare.render_timelapse_gif import LANES, current, timeline  # noqa: E402

TURNS = 1.0        # full turns about world up over the GIF
TILT_DEG = 10.0    # elevation swings this far either side of the start view's
UP = np.array([0.0, 0.0, 1.0])   # NeRF-synthetic (Blender) world up


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """4x4 rotation by `angle` radians about `axis` through the origin."""
    a = axis / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    r = np.eye(4)
    r[:3, :3] = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)
    return r


def orbit_viewmat(viewmat0: np.ndarray, u: float, turns: float = TURNS,
                  tilt_deg: float = TILT_DEG) -> np.ndarray:
    """World-to-camera at orbit position u in [0, 1], starting from viewmat0.

    The start pose is moved rigidly about the origin, so whatever convention it
    is in, it stays in, and a camera that looked at the origin still does.
    Elevation changes first, about the horizontal axis perpendicular to the
    camera's position; then azimuth, about world up.
    """
    c2w0 = np.linalg.inv(np.asarray(viewmat0, dtype=np.float64))
    p0 = c2w0[:3, 3]
    side = np.cross(UP, p0)
    tilt = np.radians(tilt_deg) * np.sin(2 * np.pi * u)
    r = _rotation(UP, 2 * np.pi * turns * u)
    if np.linalg.norm(side) > 1e-9:          # a camera straight overhead has no tilt axis
        r = r @ _rotation(side, tilt)
    return np.linalg.inv(r @ c2w0)


def main() -> None:
    import torch
    from PIL import Image

    from metal_gauss import render
    from metal_gauss.blender import load_blender
    from metal_gauss.io import load_ply

    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-json", default=str(ROOT / "bench/results/timelapse_frames.json"))
    ap.add_argument("--timelapse", default=str(ROOT / "bench/results/timelapse.json"))
    ap.add_argument("--scene", default=str(ROOT / "data/nerf_synthetic/lego"))
    ap.add_argument("--out", default="/tmp/timelapse_orbit")
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--hold", type=float, default=2.0)
    ap.add_argument("--res", type=int, default=336,
                    help="render size; the GIF downsamples to its panel size")
    ap.add_argument("--quality", type=int, default=92)
    a = ap.parse_args()

    data = json.loads(Path(a.frames_json).read_text())
    ply_of = {(r["impl"], r["t"]): r["ply"]
              for r in json.loads(Path(a.timelapse).read_text())["rows"] if "ply" in r}
    lanes = {k: sorted((f for f in data["frames"] if f["impl"] == k), key=lambda f: f["t"])
             for k, _ in LANES}
    t_end = max(fr[-1]["t"] for fr in lanes.values())
    hold = int(a.hold * a.fps)
    tl = timeline(a.frames, hold, t_end)

    view_i = data["config"]["view_index"]
    v = load_blender(a.scene, a.res).heldout[view_i]
    H, W = v.image.shape[:2]
    vm0 = v.viewmat.cpu().numpy()
    out = Path(a.out)
    index = {}
    for key, fr in lanes.items():
        (out / key).mkdir(parents=True, exist_ok=True)
        index[key], loaded, sp = [], None, None
        for i, (t, u) in enumerate(tl):
            cur = current(fr, t)
            if cur is None:
                index[key].append(None)
                continue
            if cur["t"] != loaded:
                sp = load_ply(ply_of[(key, cur["t"])], device="mps")
                loaded = cur["t"]
            vm = torch.tensor(orbit_viewmat(vm0, u), dtype=v.viewmat.dtype)
            with torch.no_grad():
                rgb, _, _ = render(sp.means, sp.quats, sp.scales, sp.opacities, sp.sh,
                                   v.K, vm, W, H, sh_degree=3, backend="metal",
                                   background=(1.0, 1.0, 1.0))
            arr = (rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            Image.fromarray(arr).save(out / key / f"{i:04d}.jpg", quality=a.quality)
            index[key].append(cur["t"])
        print(f"  {key:<12} {sum(x is not None for x in index[key])} orbit frames", flush=True)
    (out / "index.json").write_text(json.dumps({
        "frames": a.frames, "hold": hold, "fps": a.fps, "t_end": t_end, "res": a.res,
        "start_view": data["config"].get("view_name"), "turns": TURNS,
        "tilt_deg": TILT_DEG, "lanes": index}))
    print(f"\n  {len(tl)} frames x {len(lanes)} lanes -> {out}")


if __name__ == "__main__":
    main()
