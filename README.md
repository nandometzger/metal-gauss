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

Train a 3D Gaussian Splatting scene on your Mac's GPU, look at it in your browser, render a video
of it, and shrink it for the web. The kernels are Metal compute shaders compiled at runtime, so
`pip install` is the whole setup: no CUDA, no Xcode, nothing to build by hand.

Against the four other trainers that run on Apple Silicon, on the 8 NeRF-synthetic scenes:

<!-- BEGIN:headline -->
- **Best quality at every budget from 30 s to 6 min**, and level with spirula-studio at 15 min (33.1 against 33.0 dB, inside run-to-run noise). Given 30 min, spirula-studio is ahead: 33.5 dB against 33.1.
- **The same quality sooner:** it reaches each quality level in the speed table 1.8–2.3× sooner than spirula-studio, 14.2–15.5× sooner than LichtFeld Studio's dev build, and 2.9–3.6× sooner than its own previous defaults.
<!-- END:headline -->

![Five trainers converging side by side on lego](https://raw.githubusercontent.com/nandometzger/metal-gauss/main/assets/timelapse.gif)

*Five trainers on lego, against one clock. Every frame of a panel is a separate run that had
finished by then, timed from launch to exit: what you would have if you stopped at that moment.
Scores are over 20 held-out views; the camera orbits the scene. LichtFeld Studio is its
development branch, not a release.*

## 📦 Install

```bash
pip install metal-gauss                # trainer, renderer, .spz converter
pip install "metal-gauss[viewer]"      # adds the browser viewer
pip install "git+https://github.com/nandometzger/metal-gauss"   # development version
```

macOS on Apple Silicon, Python 3.10+, PyTorch 2.5+, and Apple's Command Line Tools
(`xcode-select --install`), not Xcode. Reading zstd-compressed `.spz` files before Python 3.14
needs `metal-gauss[spz]`.

## 🚀 Quick start

```bash
# train, about 2 minutes on an M5, and export the result
metal-gauss-train --blender data/nerf_synthetic/lego --steps 7000 --export lego.ply

# look at it at http://127.0.0.1:8080
metal-gauss-view lego.ply --up +z

# render an orbit video (needs ffmpeg)
metal-gauss-render lego.ply --out lego.mp4 --frame bbox --up +z --path orbit --sweep-deg 60

# about 10x smaller, for web viewers such as SuperSplat
metal-gauss-convert lego.ply lego.spz
```

The data isn't included: unpack [nerf_synthetic](https://github.com/bmild/nerf) into
`data/nerf_synthetic/`. Blender scenes are Z-up, hence `--up +z`. For your own capture, train
from COLMAP with `--colmap scene/sparse/0 --images scene/images`.

Every command and option is explained in **[docs/USAGE.md](https://github.com/nandometzger/metal-gauss/blob/main/docs/USAGE.md)**.

## ✨ What it does

- **Trains** from COLMAP or NeRF-synthetic data, with MCMC densification and selective Adam, and
  exports a standard 3DGS `.ply` or an `.spz`.
- **Picks up where you left off:** start from an existing `.ply` or `.spz` (`--init-ply`),
  or resume a run from a checkpoint (`--resume`).
- **Browser viewer:** colour, depth and alpha views, an SH-degree slider, a crop box that exports
  what it keeps, camera paths to mp4, and depth of field. `--viewer` shows the model while it
  trains.
- **Renders any `.ply`** along a camera path it builds itself, including single-photo predictions
  such as Apple's [SHARP](https://github.com/apple/ml-sharp) (`--like-photo`).
- **Writes `.spz`** exactly as Niantic's own converter does: 141.6 MB becomes 13.1 MB on a
  600k-splat scene.
- **Optional:** antialiasing (`--antialias`) and Mip-Splatting's 3D filter (`--filter-3d`).

## 🏆 Quality per minute

The best reconstruction each trainer reaches within a time budget. Mean PSNR over all 8
NeRF-synthetic scenes, the same starting point for every trainer, and one evaluator on the official
200-view test split.

<!-- BEGIN:budget -->
| you have | metal-gauss | spirula | LichtFeld (dev) | msplat | Brush |
|---|---:|---:|---:|---:|---:|
| 30 s | **28.8** | 26.0 | — | 19.8 | 13.3 |
| 1 min | **31.4** | 28.8 | 20.5 | 21.5 | 15.0 |
| 3 min | **32.6** | 31.8 | 25.6 | 21.9 | 21.2 |
| 6 min | **33.1** | 32.4 | 25.6 | 22.8 | 23.7 |
| 15 min | **33.1** | 33.0 | 31.4 | 22.8 | 26.9 |
| 30 min | 33.1 | **33.5** | 31.4 | 22.8 | 26.9 |

*Best 8-scene-mean PSNR reachable without exceeding each budget; msplat takes its better variant at each point. LichtFeld (dev) is a development snapshot of LichtFeld Studio, not a release. Em dash means the implementation produces nothing within that budget on all 8 scenes. Full per-rung ladder in [docs/BENCHMARKS.md](https://github.com/nandometzger/metal-gauss/blob/main/docs/BENCHMARKS.md).*
<!-- END:budget -->

The same results read the other way: how long each trainer takes to reach a quality level.

<!-- BEGIN:speed -->
| to reach | metal-gauss | metal-gauss, old defaults | spirula | LichtFeld (dev) | msplat | Brush |
|---|---:|---:|---:|---:|---:|---:|
| 26 dB | **12 s** | 36 s (2.9×) | 24 s (1.9×) | 3.0 min (14.3×) | — | 7.7 min (36.8×) |
| 28 dB | **18 s** | 56 s (3.1×) | 38 s (2.1×) | 4.7 min (15.5×) | — | — |
| 30 dB | **34 s** | 1.7 min (3.0×) | 60 s (1.8×) | 8.0 min (14.2×) | — | — |
| 31 dB | **45 s** | 2.7 min (3.6×) | 1.6 min (2.1×) | 11.2 min (15.0×) | — | — |
| 32 dB | **1.2 min** | — | 2.6 min (2.3×) | — | — | — |
| 33 dB | **3.3 min** | — | 6.5 min (2.0×) | — | — | — |

*Time to reach each 8-scene-mean PSNR, read off the lines in the figure below: between two measured runs, interpolated on a log-time axis. In brackets, how many times as long as metal-gauss takes. Em dash: no run measured reaches it (metal-gauss's longest, 15,000 steps, reaches 33.1 dB). Old defaults: metal-gauss before the learning-rate change of 29 December, measured 27–28 December, same machine and scenes.*
<!-- END:speed -->

![PSNR against wall-clock, 8-scene mean](https://raw.githubusercontent.com/nandometzger/metal-gauss/main/bench/results/pareto_8scene.svg)

*Lines trace the best result reachable within each budget; the dashed blue line is metal-gauss at
its previous defaults. Hollow dots were measured but beaten by a cheaper run of the same trainer.
Whiskers are ±1 s.e.m. across the 8 scenes.*

Good to know before reading too much into it:

- One machine, a fanless Apple M5 MacBook Air with 24 GB, with nothing else running. The same
  2,000-step run took 57–68 s on an idle machine and 74–96 s with a browser open.
- Measured on 27–29 December 2026: metal-gauss d3c3daf (2432bb2 for the previous defaults),
  spirula-studio d147dab, LichtFeld Studio's dev branch at cdcaa3479, msplat 1.1.4 and Brush
  v0.3.0.
- Until this update the table had spirula-studio ahead at every budget. That was against
  metal-gauss's previous defaults; two learning rates changed since, chosen on the validation
  split ([details](https://github.com/nandometzger/metal-gauss/blob/main/docs/BENCHMARKS.md#short-budget-defaults-2026-12-29)).
  Versions before that had metal-gauss ahead for a wrong reason: our harness trained spirula on a
  black background against images composited over white, which cost it 3–14 dB per scene
  ([details](https://github.com/nandometzger/metal-gauss/blob/main/docs/BENCHMARKS.md#spirula-studio)).
- LichtFeld Studio ran at its stock settings over white, with its photo corrections off. Its
  7,000- and 15,000-step runs scored below its 4,000-step ones (lego −2.5 dB and drums −3.0 at
  15,000 steps, ficus −6.1 at 7,000), so they were stopped after three scenes and its line ends at
  4,000 steps.
- msplat is 1.3–1.8× faster per step. metal-gauss still reaches better quality in the same time.
- Runs go up to 15,000 steps, so these are not comparable to published 30,000-step results.

Per-scene margins with confidence intervals, Mip-NeRF 360, the full ladders and every caveat:
**[docs/BENCHMARKS.md](https://github.com/nandometzger/metal-gauss/blob/main/docs/BENCHMARKS.md)**.

## 📚 Docs

| | |
|---|---|
| [docs/USAGE.md](https://github.com/nandometzger/metal-gauss/blob/main/docs/USAGE.md) | every command and option |
| [docs/BENCHMARKS.md](https://github.com/nandometzger/metal-gauss/blob/main/docs/BENCHMARKS.md) | full results, protocol, noise floors, caveats |
| [docs/ARCHITECTURE.md](https://github.com/nandometzger/metal-gauss/blob/main/docs/ARCHITECTURE.md) | how it works, the kernels, the correctness oracle |
| [bench/results/NEGATIVE_RESULTS.md](https://github.com/nandometzger/metal-gauss/blob/main/bench/results/NEGATIVE_RESULTS.md) | every idea that was measured and rejected, with numbers |
| [bench/compare/STATUS.md](https://github.com/nandometzger/metal-gauss/blob/main/bench/compare/STATUS.md) | the other Apple Silicon trainers, and how to run them |

`NEGATIVE_RESULTS.md` is the most useful file here: several published speedups measure near zero on
this hardware, and several of this repo's own conclusions were wrong until re-measured.

## 📄 License and credits

MIT. Built on ideas from [3DGS-MCMC](https://arxiv.org/abs/2404.09591),
[Taming 3DGS](https://arxiv.org/abs/2406.15643), [Speedy-Splat](https://arxiv.org/abs/2412.00578),
[LiteGS](https://arxiv.org/abs/2503.01199), [Mip-Splatting](https://arxiv.org/abs/2311.16493),
[gsplat](https://github.com/nerfstudio-project/gsplat),
[LichtFeld Studio](https://github.com/MrNeRF/LichtFeld-Studio),
[Brush](https://github.com/ArthurBrussee/brush) and the original
[INRIA rasterizer](https://github.com/graphdeco-inria/gaussian-splatting).

The other way round: LichtFeld Studio's Metal backend, in development, credits metal-gauss for its
threadgroup staging and simdgroup-reduced atomics ([source](https://github.com/MrNeRF/LichtFeld-Studio/blob/3217995503566cc60e85a703f16b5436634b56cb/src/training/kernels/metal/fast_raster.metal#L6-L7)).
