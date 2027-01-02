"""A COLMAP run starts with every SfM point active, not the random-init cap.

init_params puts the scene's SfM points in the first rows and the capacity ramp
activates rows from the front; grow() then overwrites the inactive rows with
copies of live splats. With the 50k cap, kitchen (241,367 points) lost 79% of
its points before step 1 and scored 27.57 dB at 7,000 steps and 1M splats
against 29.35 dB from all of them.
"""
from __future__ import annotations

import struct
import sys

import pytest

from metal_gauss.colmap import point_count, read_model
from metal_gauss.schedule import sfm_start_active

POINTS_TXT = (
    "# 3D point list\n"
    "1 0.1 0.2 3.0 255 0 10 0.5 1 0 2 0\n"
    "2 -1.0 0.5 4.0 0 128 255 0.25 1 1\n"
    "3 0.0 0.0 5.0 9 9 9 0.1\n"
)


def _text_model(root, n_points=None):
    sparse = root / "sparse"
    sparse.mkdir(parents=True)
    (sparse / "cameras.txt").write_text("1 PINHOLE 64 48 50 55 32 24\n")
    (sparse / "images.txt").write_text("1 1 0 0 0 0 0 2 1 000.png\n\n")
    points = POINTS_TXT if n_points is None else "".join(
        f"{i} {i * 1e-3} 0 3 9 9 9 0.1\n" for i in range(1, n_points + 1))
    (sparse / "points3D.txt").write_text(points)
    return sparse


def test_point_count_reads_text_without_parsing_the_model(tmp_path):
    sparse = _text_model(tmp_path)
    assert point_count(sparse) == 3 == len(read_model(sparse).points)


def test_point_count_reads_the_binary_header(tmp_path):
    (tmp_path / "cameras.bin").write_bytes(b"")
    with open(tmp_path / "points3D.bin", "wb") as f:
        f.write(struct.pack("<Q", 2))
        for i in range(2):
            f.write(struct.pack("<Q3d3BdQ", i, 0.0, 1.0, 2.0, 1, 2, 3, 0.5, 1))
            f.write(struct.pack("<2i", 1, i))
    assert point_count(tmp_path) == 2


@pytest.mark.parametrize("start, budget, n_points, expected", [
    (50_000, 1_000_000, 241_367, 241_367),   # kitchen: every SfM point from step 1
    (50_000, 1_000_000, 32_049, 50_000),     # stump: fewer points, the usual start
    (50_000, 300_000, 241_367, 150_000),     # at most half the budget
    (50_000, 100_000, 241_367, 50_000),      # kitchen at the 7k auto budget: unchanged
    (15_000, 30_000, 0, 15_000),             # no points: unchanged
])
def test_an_sfm_start_keeps_every_point_up_to_half_the_budget(start, budget, n_points, expected):
    assert sfm_start_active(start, budget, n_points) == expected


def _main(monkeypatch, *argv):
    import metal_gauss.train as train_mod

    seen = {}
    monkeypatch.setattr(train_mod, "train", lambda args: seen.update(vars(args)))
    monkeypatch.setattr(sys, "argv", ["metal-gauss-train", *argv])
    train_mod.main()
    return seen


def test_a_colmap_run_starts_from_all_its_points(tmp_path, monkeypatch, capsys):
    sparse = _text_model(tmp_path, 60_000)
    scene = ("--colmap", str(sparse), "--images", str(tmp_path))
    # budget 200,000: the usual start is 50,000, the scene has 60,000 points
    assert _main(monkeypatch, *scene, "--budget", "200000")["start_active"] == 60_000
    assert "starts with all 60,000 SfM points" in capsys.readouterr().out
    # budget 100,000: half of it is 50,000, the usual start
    assert _main(monkeypatch, *scene, "--budget", "100000")["start_active"] == 50_000
    assert "SfM points" not in capsys.readouterr().out


def test_an_explicit_start_active_or_no_ramp_is_left_alone(tmp_path, monkeypatch):
    sparse = _text_model(tmp_path, 60_000)
    scene = ("--colmap", str(sparse), "--images", str(tmp_path), "--budget", "200000")
    assert _main(monkeypatch, *scene, "--start-active", "2000")["start_active"] == 2_000
    assert _main(monkeypatch, *scene, "--no-grow")["start_active"] == 50_000


def test_a_blender_run_keeps_the_random_init_start(monkeypatch):
    assert _main(monkeypatch, "--blender", "x", "--budget", "10000")["start_active"] == 5_000
