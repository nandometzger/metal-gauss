"""Convert a splat file between .ply and .spz, chosen by the suffixes.

    metal-gauss-convert scene.ply scene.spz
    metal-gauss-convert shared.spz shared.ply

An .spz is lossy (positions to 1/4096, colours and opacity to 8 bits, higher
SH to 4-5 bits) and about a tenth of the size. It opens in SuperSplat, Spark
and other web viewers. Keep the .ply as the original.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from metal_gauss.io import load_splats, save_splats


def _format_size(size: int) -> str:
    if size < 1_000:
        return f"{size} B"
    # Pick the unit from the rounded value, so 999,950 B prints "1.0 MB" and
    # not "1000.0 kB".
    for scale, unit in ((1e3, "kB"), (1e6, "MB")):
        shown = f"{size / scale:.1f}"
        if float(shown) < 1_000:
            return f"{shown} {unit}"
    return f"{size / 1e9:.1f} GB"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        prog="metal-gauss-convert",
        description="Convert splats between .ply and .spz, chosen by the files' suffixes.")
    ap.add_argument("src", help="a .ply or an .spz")
    ap.add_argument("dst", help="a .ply or an .spz")
    ap.add_argument("--antialiased", action="store_true",
                    help="mark an .spz as trained with --antialias, so viewers apply "
                         "the same 2D filter. A .ply cannot record this.")
    a = ap.parse_args(argv)
    src, dst = Path(a.src), Path(a.dst)
    if src.resolve() == dst.resolve():
        raise SystemExit("metal-gauss-convert: source and destination are the same file")

    splats = load_splats(src)
    if dst.suffix.lower() == ".spz":
        from metal_gauss.spz import save_spz

        save_spz(splats, dst, antialiased=a.antialiased)
    else:
        save_splats(splats, dst)
    print(f"{len(splats):,} splats, SH degree {splats.sh_degree}: "
          f"{_format_size(src.stat().st_size)} -> {_format_size(dst.stat().st_size)}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
