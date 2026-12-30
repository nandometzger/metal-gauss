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

On the 8 NeRF-synthetic scenes it is second of the four Apple Silicon trainers measured, at every
time budget from 30 seconds to 30 minutes: behind spirula-studio, ahead of msplat and Brush.

![Four trainers converging side by side on lego](https://raw.githubusercontent.com/nandometzger/metal-gauss/main/assets/timelapse.gif)

*Four trainers, same starting point, each given the same ~390 s on lego. The spirula panel was
recorded before the background fix described below and understates it.*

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
| you have | metal-gauss | msplat | Brush | spirula |
|---|---:|---:|---:|---:|
| 30 s | 23.9 | 19.8 | 13.3 | **26.0** |
| 1 min | 26.6 | 21.5 | 15.0 | **28.8** |
| 3 min | 30.3 | 21.9 | 21.2 | **31.8** |
| 6 min | 31.9 | 22.8 | 23.7 | **32.4** |
| 15 min | 31.9 | 22.8 | 26.9 | **33.0** |
| 30 min | 31.9 | 22.8 | 26.9 | **33.5** |

*Best 8-scene-mean PSNR reachable without exceeding each budget; msplat takes its better variant at each point. Em dash means the implementation produces nothing within that budget on all 8 scenes. Full per-rung ladder in [docs/BENCHMARKS.md](https://github.com/nandometzger/metal-gauss/blob/main/docs/BENCHMARKS.md).*
<!-- END:budget -->

![PSNR against wall-clock, 8-scene mean](https://raw.githubusercontent.com/nandometzger/metal-gauss/main/bench/results/pareto_8scene.svg)

*Lines trace the best result reachable within each budget. Hollow dots were measured but beaten by
a cheaper run of the same trainer. Whiskers are ±1 s.e.m. across the 8 scenes.*

Good to know before reading too much into it:

- One machine, a fanless Apple M5 MacBook Air with 24 GB, with nothing else running. The same
  2,000-step run took 57–68 s on an idle machine and 74–96 s with a browser open.
- Measured on 27–28 December 2026: metal-gauss 2432bb2, msplat 1.1.4, Brush v0.3.0 and
  spirula-studio d147dab.
- Earlier versions of this table had metal-gauss ahead at every budget. They were wrong about
  spirula: our harness trained it on a black background against images composited over white,
  which cost it 3–14 dB per scene. Details in
  [docs/BENCHMARKS.md](https://github.com/nandometzger/metal-gauss/blob/main/docs/BENCHMARKS.md#spirula-studio).
- msplat is 1.3–1.8× faster per step. metal-gauss still reaches better quality in the same time.
- These are 7k-step numbers, not comparable to published 30k-step results.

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
