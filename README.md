<p align="center"><img src="https://raw.githubusercontent.com/nandometzger/metal-gauss/main/assets/logo.png" width="320"></p>

<p align="center"><b>3D Gaussian Splatting that trains on Apple Silicon. Metal kernels, no CUDA, no Xcode.</b></p>

<p align="center">
  <img alt="Apple Silicon" src="https://img.shields.io/badge/platform-Apple%20Silicon-000000?logo=apple&logoColor=white">
  <img alt="Metal" src="https://img.shields.io/badge/backend-Metal-A855F7">
  <img alt="PyTorch MPS" src="https://img.shields.io/badge/PyTorch-MPS-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white">
  <a href="https://pypi.org/project/metal-gauss/"><img alt="PyPI" src="https://img.shields.io/pypi/v/metal-gauss?color=0A7BBB&logo=pypi&logoColor=white"></a>
  <img alt="License MIT" src="https://img.shields.io/badge/license-MIT-22C55E">
  <img alt="No CUDA" src="https://img.shields.io/badge/CUDA-not%20required-6E7681">
  <img alt="No Xcode" src="https://img.shields.io/badge/Xcode-not%20required-6E7681">
</p>

---

3D Gaussian Splatting that **trains** on Apple Silicon. Metal compute kernels compiled at runtime,
so there is no CUDA and no Xcode — Command Line Tools are enough.

## 🏆 Quality per minute

Given N minutes, what is the best reconstruction you can get? All 8 NeRF-synthetic scenes, identical
seed cloud per scene, one evaluator on the official 200-view test split, strictly sequential.

<!-- BEGIN:budget -->
| you have | metal-gauss | msplat | Brush | spirula |
|---|---:|---:|---:|---:|
| 30 s | **21.6** | 19.9 | 12.8 | 13.8 |
| 1 min | **24.7** | 20.8 | 14.4 | 15.1 |
| 3 min | **29.8** | 22.1 | 18.4 | 17.4 |
| 6 min | **31.3** | 22.3 | 23.4 | 19.6 |
| 15 min | **31.9** | 22.4 | 26.9 | 22.1 |
| 30 min | **31.9** | 22.4 | 26.9 | 28.5 |

*Best 8-scene-mean PSNR reachable without exceeding each budget; msplat takes its better variant at each point. Em dash means the implementation produces nothing within that budget on all 8 scenes. Full per-rung ladder in [docs/BENCHMARKS.md](https://github.com/nandometzger/metal-gauss/blob/main/docs/BENCHMARKS.md).*
<!-- END:budget -->

![PSNR vs wall-clock, 8-scene mean](https://raw.githubusercontent.com/nandometzger/metal-gauss/main/bench/results/pareto_8scene.svg)

Lines trace best-achievable-by-budget. Hollow dots are measured but beaten by a cheaper run of the
same implementation. Whiskers are ±1 s.e.m. across the 8 scenes.

![Paired per-scene margin with 95% confidence intervals](https://raw.githubusercontent.com/nandometzger/metal-gauss/main/bench/results/margin_forest.svg)

Paired per scene, because every implementation ran the same 8 scenes. One interval crosses zero:
our quality margin over spirula at 15 k is not resolved by 8 scenes, though the wall-clock margin
there (6.0 min vs 28.4) is not in question.

Domination (faster **and** better) on PSNR / on PSNR+SSIM:
[Brush](https://github.com/ArthurBrussee/brush) **48/48 · 48/48**,
[spirula-studio](https://github.com/harry7557558/spirula-studio) **45/48 · 41/48**,
[msplat](https://github.com/rayanht/msplat) **66/96 · 50/96**.

## ⏱️ Watch it converge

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

## 📦 Install

```bash
pip install metal-gauss
```

macOS on Apple Silicon, Python ≥3.10, PyTorch ≥2.5. Metal kernels compile at **runtime** — no Xcode,
no `.metallib` step, and nothing to build at install time.

For the development version, or to run the benchmarks:

```bash
pip install "git+https://github.com/nandometzger/metal-gauss"
```

## 🚀 Train

```bash
metal-gauss-train --colmap scene/sparse/0 --images scene/images --steps 7000 --export scene.ply
metal-gauss-train --blender data/nerf_synthetic/lego --steps 30000
```

Every 8th view is held out. The exported `.ply` is standard INRIA-convention 3DGS. Capacity follows
the step count; `--budget` overrides it. Blender scenes are **not vendored** — unpack
[nerf_synthetic](https://github.com/bmild/nerf) into `data/nerf_synthetic/`.

### Start from a .ply

```bash
metal-gauss-train --blender data/nerf_synthetic/lego --steps 3000 --init-ply lego.ply
```

`--init-ply` starts from the splats in a `.ply` or `.spz` instead of the scene's points: an
`--export`, an `--export-every` snapshot, or a model made elsewhere. The file has to be in the
scene's world frame already; nothing here registers one to the other. It is a new run. The
optimiser starts empty, and the learning rate, capacity ramp and regularisers start at step 0. Two
defaults change, because both exist for a random init: SH warmup starts at the bands the file
already has, and `--num-downscales` defaults to 0. The run evaluates once before its first step,
which costs one more held-out pass. That number is the file's own score, the one the run has to
beat.

- **Exact:** a `.ply` this trainer wrote comes back bit for bit. Under the same `--antialias` and
  without `--filter-3d`, the first held-out PSNR is the exporting run's last. An `.spz` starts from
  its quantised values (27.62 dB for the 3000-step lego export below, against 27.69 as a `.ply`).
- **SH:** bands the file lacks start at zero, and bands above degree 3 are dropped. Warmup starts
  at the highest band with anything in it, so an export that never reached band 3 still warms it
  up.
- **Budget:** left unset, it grows to the file's count rather than drop a splat. Set below the
  file's count, the most opaque splats are kept, with no random draw, so the same file and budget
  always keep the same ones. On that lego export, keeping half this way scored 27.48 dB,
  against 23.35 for a seeded random half and 21.47 by opacity × volume. At a quarter, every rule
  fell far below the model, and this one was the worst of the three: 17.88, against 18.15 random
  and 19.21 by opacity × volume. Set above the file's count, the spare rows are capacity: growth
  ramps from the file's count (in place of `--start-active`), or with `--no-grow`, relocation
  fills them at the first densification step.
- **Coarse-to-fine is off unless asked for.** It is a curriculum for a random init, and a trained
  model pays for it. A 3000-step lego run exported at 27.69 dB, and a new 3000-step run from that
  file scored 27.69 before its first step, then 28.77, 30.01 and 30.71 at steps 1000, 2000 and
  3000. With `--num-downscales 2`, its first thousand steps ran at quarter resolution, and it fell
  to 21.27 at step 1000 before ending at 30.29. On chair the export scored 28.64, the default run
  30.34, 31.90 and 32.70, and at 2 it fell to 23.86 before ending at 31.95. One run each. A coarse
  prediction may still want coarse-to-fine, so the flag stays.
- **Report:** the run's `init` block holds the file's path and sha256, and the exporting run's
  `export` block holds the same hash.
- `--filter-3d` bakes its filter into an export, so a `--filter-3d` run started from such a file
  filters twice. The trainer says so when both are set.
- `bench/runner.py` refuses an init run's report unless the caller passes `allow_init_file=True`:
  it is not a from-scratch number.

### Resume a run

```bash
metal-gauss-train --blender data/nerf_synthetic/lego --steps 30000 --checkpoint lego.pt --checkpoint-every 5000
metal-gauss-train --blender data/nerf_synthetic/lego --steps 30000 --checkpoint lego.pt --resume lego.step015000.pt
```

A `.ply` holds the parameters and nothing else, so a run started from one is a new run. A
checkpoint holds everything a run needs to carry on: the parameters, Adam's moments and step
counts, the active count, the densification accumulators, the 3D filter, the view order and every
random stream. `--checkpoint` writes one when the run ends. `--checkpoint-every N` also writes one
every N steps, named like the checkpoint with `.stepNNNNNN.pt` in place of its suffix
(`lego.pt` gives `lego.step005000.pt`). `--resume` continues from the step after it, so the
learning rate keeps decaying from where it was, and the other schedules carry on too.

- **Same command:** give `--resume` the command the run started with. The output flags may change:
  `--report`, `--out`, `--export`, `--export-every`, `--eval-every`, `--checkpoint`,
  `--checkpoint-every` and the viewer's. Any other difference is refused, and the error lists
  each setting with both values. Settings are compared after `--steps-scaler` and the auto
  budget have resolved them, so a default that now resolves differently is caught too. To train
  past `--steps`, start a new run from the export with `--init-ply`.
- **Not bit for bit:** float atomics in the backward sum gradients in no fixed order, so two
  straight runs are not bit-identical either, and relocation turns a difference in the last bit
  into different splats. On lego at 3000 steps, two straight runs ended at 27.79 and 27.91 dB,
  0.12 apart. Two resumes of the first, from its step-1500 checkpoint, ended at 27.88 and 27.77:
  0.09 and 0.01 from the run they continued, and 0.11 from each other. One measurement at 3000
  steps; the 0.19 dB noise floor under Caveats is the 7k-step protocol's.
- **Size:** about three times the `.ply`, since Adam keeps two moments per parameter. 72 MB at
  100k splats.
- **Report:** the `resume` block holds the checkpoint's path, sha256 and step, and the commit,
  torch and machine of the part before it. `wall_s` counts both parts, and a resumed run keeps
  the original run's `init` block. The `checkpoint` block names the final checkpoint by its hash.
- `bench/runner.py` refuses a resumed run's report outright: its wall-clock spans two processes,
  and no harness timed the first.

## 🎥 Render

```bash
metal-gauss-render prediction.ply --out frame0.png --still --like-photo portrait.jpg
metal-gauss-render prediction.ply --out wiggle.mp4 --like-photo portrait.jpg
metal-gauss-render scene.ply --out orbit.mp4 --frame bbox --path orbit --sweep-deg 20
metal-gauss-render lego.ply --out lego.mp4 --frame bbox --up +z --path orbit --sweep-deg 60
```

Renders an existing `.ply` along a camera path the tool generates itself, so a file is no longer tied
to the dataset it came from. Training already wrote `.ply` files, but every render path in the repo
borrowed its cameras from a dataset, which left no way to look at a checkpoint, a scene trained
elsewhere, a download, or anything a feedforward model predicted. Point this at a file and get a png
or an mp4: `--path` picks still, wiggle or orbit, `--frame` picks what that path is built around,
and `--resolution`, `--fov`, `--background` and `--convention` do what they say.

`--frame input` anchors on the predicting camera, because a monocular predictor works in the input
photograph's frame and the identity world-to-camera matrix reproduces that shot. `--frame bbox`
places the camera around the cloud instead, for a trained scene that has no input camera, level
with it and orbiting its vertical axis. `--up` says which axis that is: the default `-y` is the
OpenCV world, and a scene trained with `--blender` keeps Blender's Z-up world, so it needs
`--up +z` or it is seen from underneath (`--up=-z` for a negative axis). The
default `auto` picks by the fraction of splats sitting in front of the origin, taking `input` above
**99%**.

`--like-photo` matters more than it looks, and it is the flag that makes a monocular prediction come
out right. A `.ply` carries no camera, but the prediction was made under one, taken from the
photograph's EXIF. Render it back at some other FOV and the geometry is right while the crop is not,
so frame 0 stops reproducing the photograph, which is the whole point of anchoring to it. Worked
example: Apple's [SHARP](https://github.com/apple/ml-sharp) reads `FocalLengthIn35mmFilm` and
converts it with `f_px = f_35mm · diag(W, H) / diag(36, 24)`; this flag reproduces that conversion
rather than approximating it, because the goal is to agree with the predictor and not to be
independently correct about the lens. Without the flag the FOV is fitted to the cloud and the tool
says so. The gap is not subtle: a 135 mm portrait is **12.9°**, SHARP's no-EXIF fallback of 30 mm
is **54°**. SHARP is also a fair test of the whole entry point, since its own video renderer
**requires CUDA** — predict on MPS, render here.

`--aperture` renders through a thin lens instead of a pinhole: the frame becomes the mean of many
views spread over the lens area, every one aimed at the focal plane, so that plane stays sharp and
everything else disperses. Defocus therefore needs no new rasteriser, only more cameras. Radius 0 is
the default and is bit-identical to the pinhole path. Below about 32 samples the sampling disc shows
as a lattice in the bokeh.

```bash
metal-gauss-render prediction.ply --out bokeh.mp4 --like-photo portrait.jpg \
    --aperture 0.03 --aperture-samples 96
```

Forward-only, so it is much faster than a training step: **69 fps** at 600k splats and 768², **91**
at 512², **481** at 100k splats and 384², on an M5 with the GPU to itself (`bench/render_fps.py`,
three round-robin repeats agreeing to within 10%). A defocused frame costs that times the sample
count.

Defaults are 60 frames at 30 fps, 512 px square, ±5° wiggle; `ffmpeg` on PATH writes the mp4.
`--still` dumps frame 0 as a `.png`, the cheap way to check a file's convention before rendering 60
frames of it; `--convention opengl` if it comes out flipped. A monocular prediction only has
evidence for what the photograph saw, so past roughly **8°** the sweep starts showing invented
surface. That is why the default sweep is small.

## 👀 View

```bash
pip install "metal-gauss[viewer]"
metal-gauss-view scene.ply --up +z
```

Open `http://127.0.0.1:8080`, drag to orbit and scroll to dolly. Every view is rendered on the Mac's
GPU and sent to the browser tab as an image, so the browser does no splatting of its own and the
viewer shows exactly what `metal-gauss-render` would. While the camera moves, a frame too slow for
30 fps is rendered at a lower resolution. Once the camera stops, it gets one full-resolution frame,
and after that nothing, so an idle viewer leaves the GPU alone.

The Lens panel is the same thin lens as `--aperture`. It refines while the camera is still, showing
the running mean at 8, 16, 32 and 64 samples and then at all of them. `--up`, `--convention`, `--fov`
and `--background` mean what they do for `metal-gauss-render`.

The Render panel's **Mode** shows colour, depth or alpha, which is the quickest way to tell whether
a scene that looks wrong has a geometry problem or a colour problem. Depth is each splat's
camera-space z, composited like colour and divided by alpha, so a soft edge reads at the depth of
its own surface. It is coloured with Turbo, near blue to far red, over the frame's own 2nd to 98th
percentile weighted by alpha, so the colours follow whatever is on screen and change as the camera
moves. The range is never narrower than 5% of the median depth, so a flat wall's splat jitter is
not stretched over the whole map, and what stands in front of or behind a wall takes the end
colours. Alpha is grey: white is opaque, black is empty. **SH degree** draws colour with only the
lower bands, down to 0, the view-independent base colour, which shows how much of a scene's look
depends on the view; a degree-0 file has no slider. Each browser keeps its own mode and degree.
Exported videos are always colour at the file's own degree, and a cropped file keeps all its bands.

The Crop panel cuts away what you do not want: drag the box, rotate it, or set its size, and
everything outside it disappears from the view, from an exported video, and from **Export cropped
.ply**. A short run leaves a haze of near-transparent floaters around the model, and this is what
removes them from the file rather than merely framing around them. Training is never affected.

The Path panel flies a camera through the scene and writes an mp4. **Orbit** and **Wiggle** lay
down keyframes around the current view; **Add keyframe** captures wherever you are, and the path
runs smoothly through them and loops. Frames, fps and resolution are yours to set, and the current
aperture can come along for a defocused video. Rendering happens here rather than in the browser,
so the video comes out at full resolution with the depth of field intact.

The server listens on localhost only. To view from another machine, tunnel it
(`ssh -L 8080:127.0.0.1:8080 your-mac`) or pass `--host 0.0.0.0` to serve it to the network.
[viser](https://github.com/nerfstudio-project/viser) is an optional extra, so the base install
does not pull it in. Keep the tab visible: a hidden one stops the browser's render loop, and the
page goes blank until you come back to it.

### Watch it train

```bash
metal-gauss-train --blender data/nerf_synthetic/lego --steps 7000 --viewer
```

The same page shows the model while it trains. It opens on the first training camera, with the up
direction taken from the cameras themselves. It is rendered between optimisation steps, on the
training thread, and may take at most `--viewer-budget` of wall-clock (10% by default, adjustable
from the page). The budget also pays for the GPU syncs the preview forces.

On lego, 2000 steps, in interleaved runs:
- **No browser connected:** no measurable cost (−1.2%, against 3.4% run-to-run noise).
- **One browser connected:** +5.4% ms/step on means and +8.6% on medians, against about 10% noise.

- **Training panel:** step, loss, held-out PSNR, an ETA, and the preview's share of wall-clock. The
  ETA prices the curriculum that is left — the resolution schedule, the capacity ramp and the evals
  still to come — so it does not read low early. It is in the terminal log too, with or without the
  viewer. **Pause**
  gives the preview the whole GPU, lens included; paused time is left out of every reported time.
- **Cameras:** the training cameras (blue) and held-out cameras (orange). Held-out cameras appear
  once that split has been loaded for evaluation. Click one to jump to it.
- **Snapped view:** shows that camera's PSNR, and **Show photo** swaps the render for its
  photograph, pixel-aligned.
- **When training ends,** the page keeps serving the final model until Ctrl-C.

Exporting a video while training shares the same budget, so it renders slowly and the model keeps
improving between frames — a progress flythrough rather than a turntable. Pause first for a
consistent one, which also runs at full speed.

`--viewer` is off by default. The benchmark harness refuses reports from runs that used it, because
the preview shares the GPU.

## 🗜️ Share as .spz

```bash
metal-gauss-convert scene.ply scene.spz
metal-gauss-train --colmap scene/sparse/0 --images scene/images --export scene.spz
```

[SPZ](https://github.com/nianticlabs/spz) is Niantic's compressed splat format, and it opens in
SuperSplat, Spark and other web viewers. On a 600k-splat scene from this trainer, the 141.6 MB `.ply`
becomes a 13.1 MB `.spz` (10.8× smaller), and renders of the two differ by 39–40 dB PSNR.
`metal-gauss-render`, `metal-gauss-view` and the viewer's crop export take either format, chosen by
the suffix.

- **Lossy:** positions are kept to 1/4096 of a unit, colour and opacity to 8 bits, higher SH to 4–5
  bits. Keep the `.ply` as the original.
- **The reference's bytes:** the file is what Niantic's own converter writes from the same `.ply`, in
  format version 3, which every SPZ reader opens. The tests check it against the reference library.
- **Reading:** versions 2 to 4. Version 4 is zstd-compressed and needs `pip install
  "metal-gauss[spz]"` before Python 3.14.
- **Antialiasing:** a `--antialias` run exports with the format's flag set, so viewers apply the same
  2D filter. A `.ply` cannot record that; for one, pass `--antialiased` to `metal-gauss-convert`.

## ⚠️ Caveats

- msplat is **1.3–1.8× faster per step**. Our fixed startup at that end was ~8.4 s and is now
  **~3 s**: 6.1 s of it was decoding PNGs, and 4.1 s of that decoded the 200 held-out views a run
  without evaluation never reads. The metal-gauss rows above were re-measured after that change;
  the competitor rows were not, and predate it.
- That re-measurement moves the **1 min** budget by +0.5 dB and nothing else — and **do not lean on
  that +0.5 dB**. It comes from three scenes whose 2 000-iteration rung cleared 60 s by 0.5, 0.9 and
  2.2 s; re-measured later the same day against a machine also driving a desktop, none of the eight
  cleared it. The rung boundary, not the loader, decides that row. What is solid is the saving
  itself: ~4 s, visible at the 500 rung (median −4.4 s over 8 scenes, every scene negative) and
  invisible past ~2 000, where run-to-run spread is ±40 s.
- Wall-clock rows need a machine that is not also drawing a screen. The same 2 000-iteration rung
  measured 57–68 s on an idle machine and 74–96 s while a browser was open. `require_gpu_exclusive()`
  catches a second trainer, not a compositor.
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

## 📚 More

| | |
|---|---|
| [docs/BENCHMARKS.md](https://github.com/nandometzger/metal-gauss/blob/main/docs/BENCHMARKS.md) | full results, protocol, calibration, noise floors |
| [docs/ARCHITECTURE.md](https://github.com/nandometzger/metal-gauss/blob/main/docs/ARCHITECTURE.md) | how it works, the kernels, correctness oracle |
| [bench/results/NEGATIVE_RESULTS.md](https://github.com/nandometzger/metal-gauss/blob/main/bench/results/NEGATIVE_RESULTS.md) | **every rejected lever and measurement lesson, with numbers** |
| [bench/compare/STATUS.md](https://github.com/nandometzger/metal-gauss/blob/main/bench/compare/STATUS.md) | every Apple-native implementation surveyed, and the traps |

`NEGATIVE_RESULTS.md` is the most useful file here: several published speedups measure near zero on
this hardware, and several of this repo's own conclusions were wrong until re-measured.

## 📄 License

MIT. Credits: [3DGS-MCMC](https://arxiv.org/abs/2404.09591),
[Taming 3DGS](https://arxiv.org/abs/2406.15643), [Speedy-Splat](https://arxiv.org/abs/2412.00578),
[LiteGS](https://arxiv.org/abs/2503.01199), [Mip-Splatting](https://arxiv.org/abs/2311.16493),
[gsplat](https://github.com/nerfstudio-project/gsplat),
[LichtFeld Studio](https://github.com/MrNeRF/LichtFeld-Studio),
[Brush](https://github.com/ArthurBrussee/brush), and the original
[INRIA rasterizer](https://github.com/graphdeco-inria/gaussian-splatting).
