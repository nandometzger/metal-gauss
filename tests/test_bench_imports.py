"""Benchmark scripts measure the checkout they are run from.

The development venv has an editable install of one checkout. A script run from
another checkout (a worktree, a pinned copy for a sweep) that imports `bench` or
`metal_gauss` before putting its own root first on sys.path gets the installed
checkout's code, and its numbers silently describe that build instead.
Here a decoy package earlier on the path stands in for the installed checkout.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("script", ["bench/compare/pareto.py", "bench/step_profile.py",
                                    "bench/render_fps.py"])
def test_a_benchmark_script_imports_its_own_checkout(tmp_path, script):
    for pkg in ("bench", "metal_gauss"):
        (tmp_path / pkg).mkdir()
        (tmp_path / pkg / "__init__.py").write_text(
            f"raise ImportError('DECOY {pkg}: imported from outside this checkout')\n")
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    p = subprocess.run([sys.executable, str(ROOT / script), "--help"], cwd=tmp_path,
                       env=env, capture_output=True, text=True, timeout=120)
    assert "DECOY" not in p.stderr, p.stderr[-400:]
    assert p.returncode == 0, p.stderr[-400:]
