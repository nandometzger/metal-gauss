"""Regenerate the SPZ fixtures with Niantic's reference library.

Not run by the test suite. The fixtures it writes are committed, so the tests
need neither the reference library nor its C++ build. Rerun it only to move to a
newer reference, and say which commit in the PR:

    python -m venv /tmp/spz-ref && /tmp/spz-ref/bin/pip install numpy plyfile \
        "spz @ git+https://github.com/nianticlabs/spz@467602e5fb483717f1b83a7cc3b63a11d1f1b6ab"
    /tmp/spz-ref/bin/python tests/fixtures/spz/regenerate.py

What it writes, next to this file:

  input_deg{0,3}.ply  random gaussians in the INRIA layout, written with plyfile
  ref_v{2,3,4}_deg{0,3}.spz
                      the reference's own conversion of that .ply, exactly as
                      its PLY-to-SPZ example does it: the .ply is read as RDF,
                      stored as SPZ's RUB, in format version 2, 3 or 4
  ref_decoded.npz     what the reference reads back from each .spz, converted
                      back to RDF: `v3_deg3_positions` and so on, in its own
                      layout (log scales, logit alphas, xyzw rotations)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import plyfile
import spz

HERE = Path(__file__).resolve().parent
N = 48


def write_ply(path: Path, degree: int, rng) -> None:
    rest = 3 * ((degree + 1) ** 2 - 1)
    names = (["x", "y", "z"] + [f"f_dc_{i}" for i in range(3)]
             + [f"f_rest_{i}" for i in range(rest)] + ["opacity"]
             + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    data = np.zeros(N, dtype=[(n, "f4") for n in names])
    xyz = rng.uniform(-3.0, 3.0, (N, 3))
    data["x"], data["y"], data["z"] = xyz.T
    for i in range(3):
        data[f"f_dc_{i}"] = rng.uniform(-1.5, 1.5, N)
        data[f"scale_{i}"] = rng.uniform(-6.0, 0.5, N)
    for i in range(rest):
        data[f"f_rest_{i}"] = rng.uniform(-0.6, 0.6, N)
    data["opacity"] = rng.uniform(-4.0, 4.0, N)
    for i in range(4):                       # deliberately unnormalised, like a real file
        data[f"rot_{i}"] = rng.normal(0.0, 1.0, N)
    plyfile.PlyData([plyfile.PlyElement.describe(data, "vertex")]).write(str(path))


def main() -> None:
    rng = np.random.default_rng(20261222)
    decoded = {}
    for degree in (0, 3):
        ply = HERE / f"input_deg{degree}.ply"
        write_ply(ply, degree, rng)

        to_rub = spz.UnpackOptions()
        to_rub.to_coord = spz.CoordinateSystem.RUB
        cloud = spz.load_splat_from_ply(str(ply), to_rub)
        assert cloud.num_points == N and cloud.sh_degree == degree

        for version in (2, 3, 4):
            out = HERE / f"ref_v{version}_deg{degree}.spz"
            pack = spz.PackOptions()
            pack.from_coord = spz.CoordinateSystem.RUB
            pack.version = version
            assert spz.save_spz(cloud, pack, str(out)), out

            to_rdf = spz.UnpackOptions()
            to_rdf.to_coord = spz.CoordinateSystem.RDF
            back = spz.load_spz(str(out), to_rdf)
            assert back.num_points == N, out
            key = f"v{version}_deg{degree}"
            for attr in ("positions", "scales", "rotations", "alphas", "colors", "sh"):
                decoded[f"{key}_{attr}"] = np.asarray(getattr(back, attr), np.float32)
            print(f"{out.name}: {out.stat().st_size} bytes")

    np.savez_compressed(HERE / "ref_decoded.npz", **decoded)


if __name__ == "__main__":
    main()
