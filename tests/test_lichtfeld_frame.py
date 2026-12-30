"""LichtFeld's export, turned back into the dataset's frame.

Kept out of tests/test_runner.py because these need numpy, plyfile and
metal_gauss.io, and CI's CPU job runs that file with pytest alone.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _lichtfeld_style_ply(path, n=40, degree=3, seed=3):
    """A 3DGS ply with the extra normal fields LichtFeld writes."""
    from plyfile import PlyData, PlyElement
    rng = np.random.default_rng(seed)
    rest = 3 * ((degree + 1) ** 2 - 1)
    names = (["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
             + [f"f_rest_{i}" for i in range(rest)]
             + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"])
    v = np.zeros(n, dtype=[(k, "f4") for k in names])
    for k in names:
        v[k] = rng.normal(size=n).astype(np.float32)
    PlyData([PlyElement.describe(v, "vertex")]).write(str(path))
    return v


def test_lichtfeld_export_is_turned_back_into_the_dataset_frame(tmp_path):
    """LichtFeld trains a Blender/Nerfstudio scene with y and z negated and
    exports it that way: lego scored 10.9 dB as exported, 19.9 dB turned back."""
    from bench.compare.run_lichtfeld import to_dataset_frame
    from metal_gauss import spz
    from metal_gauss.io import load_ply

    src, dst = tmp_path / "splat_500.ply", tmp_path / "dataset.ply"
    _lichtfeld_style_ply(src)
    to_dataset_frame(src, dst)

    a, b = load_ply(src), load_ply(dst)
    m, q, sh = spz.change_frame(a.means.numpy(), a.quats.numpy(), a.sh.numpy(),
                                np.array([1, -1, -1], np.float32))
    np.testing.assert_allclose(b.means.numpy(), m, rtol=0, atol=0)
    np.testing.assert_allclose(b.quats.numpy(), q, rtol=0, atol=1e-7)
    np.testing.assert_allclose(b.sh.numpy(), sh, rtol=0, atol=0)
    # Nothing else is touched: sizes and opacities are frame-independent.
    np.testing.assert_array_equal(b.scales.numpy(), a.scales.numpy())
    np.testing.assert_array_equal(b.opacities.numpy(), a.opacities.numpy())


def test_lichtfeld_frame_change_keeps_every_other_field(tmp_path):
    from plyfile import PlyData
    from bench.compare.run_lichtfeld import to_dataset_frame
    src, dst = tmp_path / "splat_500.ply", tmp_path / "dataset.ply"
    v = _lichtfeld_style_ply(src)
    to_dataset_frame(src, dst)
    w = PlyData.read(str(dst))["vertex"].data
    assert w.dtype.names == v.dtype.names
    for k in ("x", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "f_dc_0", "f_dc_1", "f_dc_2"):
        np.testing.assert_array_equal(w[k], v[k])
