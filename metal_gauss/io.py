"""Load/save 3D Gaussian Splatting .ply files.

The 3DGS .ply convention stores *parameterised* values, not the values the
rasteriser wants: opacity is a logit, scale is a log, and the quaternion is
unnormalised. Reading it naively -- which is easy to do, since every field has
a plausible-looking numeric range -- gives a scene that renders as fog.

SH layout follows the INRIA reference: f_dc_{0,1,2} is the degree-0 term per
channel, and f_rest_{0..44} is (3 channels x 15 higher bases) stored
channel-major, i.e. f_rest_[c*15 + (b-1)].
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class Splats:
    means: torch.Tensor      # (N,3) world
    quats: torch.Tensor      # (N,4) wxyz, normalised
    scales: torch.Tensor     # (N,3) linear
    opacities: torch.Tensor  # (N,)  in [0,1]
    sh: torch.Tensor         # (N,B,3)
    sh_degree: int

    def __len__(self) -> int:
        return self.means.shape[0]

    def to(self, device) -> "Splats":
        return Splats(
            self.means.to(device), self.quats.to(device), self.scales.to(device),
            self.opacities.to(device), self.sh.to(device), self.sh_degree,
        )

    def subset(self, idx) -> "Splats":
        return Splats(self.means[idx], self.quats[idx], self.scales[idx],
                      self.opacities[idx], self.sh[idx], self.sh_degree)


def save_ply(splats: Splats, path: str | Path) -> None:
    """Write `splats` in the INRIA convention `load_ply` reads.

    The inverse of the read: scales go back to logs and opacities back to
    logits, because the file stores parameterised values. A viewer holds the
    activated ones, so writing them straight out gives a file that loads as
    fog rather than as an error.

    `train.export_ply` writes the same layout from the trainer's own
    pre-activation parameters; this is for everything downstream of them -- a
    cropped scene from the viewer, or any Splats in hand.
    """
    import plyfile

    n, bases = len(splats), int(splats.sh.shape[1])
    per_channel = bases - 1
    names = (["x", "y", "z"] + [f"f_dc_{i}" for i in range(3)]
             + [f"f_rest_{i}" for i in range(3 * per_channel)] + ["opacity"]
             + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    data = np.zeros(n, dtype=[(nm, "f4") for nm in names])

    data["x"], data["y"], data["z"] = splats.means.detach().cpu().numpy().T
    sh = splats.sh.detach().cpu().numpy()
    for c in range(3):
        data[f"f_dc_{c}"] = sh[:, 0, c]
        for b in range(per_channel):
            data[f"f_rest_{c * per_channel + b}"] = sh[:, b + 1, c]

    # Clamped so a fully transparent or fully opaque splat stays finite.
    opac = splats.opacities.detach().cpu().clamp(1e-6, 1.0 - 1e-6)
    data["opacity"] = torch.log(opac / (1.0 - opac)).numpy()
    scales = torch.log(splats.scales.detach().cpu().clamp_min(1e-12)).numpy()
    for i in range(3):
        data[f"scale_{i}"] = scales[:, i]
    quats = splats.quats.detach().cpu().numpy()
    for i in range(4):
        data[f"rot_{i}"] = quats[:, i]

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plyfile.PlyData([plyfile.PlyElement.describe(data, "vertex")]).write(str(path))


def load_ply(path: str | Path, device: str = "cpu", dtype=torch.float32) -> Splats:
    raw, degree = load_ply_params(path)
    scales = np.exp(raw["log_scales"])
    opac = 1.0 / (1.0 + np.exp(-raw["logit_opac"]))                 # sigmoid
    quats = raw["quats"]
    quats = quats / np.linalg.norm(quats, axis=1, keepdims=True).clip(1e-12)

    t = lambda a: torch.as_tensor(a, dtype=dtype, device=device)
    return Splats(t(raw["means"]), t(quats), t(scales), t(opac), t(raw["sh"]), degree)


def splat_count(path: str | Path) -> int:
    """How many splats a .ply or .spz holds. A binary .ply answers from its header
    (plyfile maps the data, it does not read it); an ASCII one is parsed whole."""
    if _format(path) == ".spz":
        return len(load_splats(path))
    from plyfile import PlyData

    return PlyData.read(str(path))["vertex"].count


def load_ply_params(path: str | Path) -> tuple[dict[str, np.ndarray], int]:
    """The values a .ply stores, before any activation, and its SH degree.

    `means`, `quats` (wxyz, as stored: not normalised), `log_scales`,
    `logit_opac` and `sh` (N, bases, 3), as float64. A float32 file -- every
    file `export_ply` writes -- converts back to float32 exactly, so a trainer
    starting from these resumes the exported parameters bit for bit. Going
    through `load_ply` instead would not: normalising the quaternion changes
    the parameter, and a sigmoid then a logit does not return a large logit.
    """
    from plyfile import PlyData

    v = PlyData.read(str(path))["vertex"]
    names = {p.name for p in v.properties}

    def col(n):
        return np.asarray(v[n], dtype=np.float64)

    means = np.stack([col("x"), col("y"), col("z")], axis=1)
    quats = np.stack([col(f"rot_{i}") for i in range(4)], axis=1)   # wxyz
    log_scales = np.stack([col(f"scale_{i}") for i in range(3)], axis=1)
    logit_opac = col("opacity")

    n_rest = len([n for n in names if n.startswith("f_rest_")])
    # `// 3` on its own truncates: 46 coefficients would read as 45, silently
    # dropping a column and shifting the channel-major layout underneath it.
    # The whole-degree check below catches many such counts but not all.
    if n_rest % 3:
        raise ValueError(f"{path}: {n_rest} f_rest coefficients is not a whole "
                         f"number per channel")
    per_channel = n_rest // 3
    n_bases = per_channel + 1
    degree = int(round(n_bases ** 0.5)) - 1
    if (degree + 1) ** 2 != n_bases:
        raise ValueError(f"{path}: {n_rest} f_rest coefficients is not a whole SH degree")

    sh = np.zeros((len(means), n_bases, 3), np.float64)
    for c in range(3):
        sh[:, 0, c] = col(f"f_dc_{c}")
        for b in range(per_channel):
            sh[:, b + 1, c] = col(f"f_rest_{c * per_channel + b}")

    return {"means": means, "quats": quats, "log_scales": log_scales,
            "logit_opac": logit_opac, "sh": sh}, degree


SPLAT_SUFFIXES = (".ply", ".spz")


def _format(path: str | Path) -> str:
    suffix = Path(path).suffix.lower()
    if suffix not in SPLAT_SUFFIXES:
        raise ValueError(f"{path}: unknown splat format {suffix or '(no suffix)'!r}; "
                         f"expected one of {', '.join(SPLAT_SUFFIXES)}")
    return suffix


def load_splats(path: str | Path, device: str = "cpu", dtype=torch.float32) -> Splats:
    """Load a .ply or an .spz, chosen by the file's suffix."""
    if _format(path) == ".spz":
        from metal_gauss.spz import load_spz

        return load_spz(path, device=device, dtype=dtype)
    return load_ply(path, device=device, dtype=dtype)


def save_splats(splats: Splats, path: str | Path) -> None:
    """Save as .ply or .spz, chosen by the suffix. An .spz is lossy and about 10x smaller."""
    if _format(path) == ".spz":
        from metal_gauss.spz import save_spz

        save_spz(splats, path)
    else:
        save_ply(splats, path)
