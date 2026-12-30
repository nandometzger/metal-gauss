"""CI's CPU job installs pytest and nothing else, and this checks that locally.

The job runs three test files on a runner without numpy, torch or plyfile.
Every other machine that runs this suite has all three installed, so a module-level
`import numpy` in one of those files, or in anything they import, passes here and
fails only on the runner. That happened twice: once through `metal_gauss.train`,
once through the LichtFeld runner. This test runs the same three files with those
packages made unimportable, so the full local suite catches it before a push.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "checks.yml"
# What the hosted runner lacks. Setting a module to None in sys.modules makes
# `import` of it raise ImportError, as an absent package would.
ABSENT = ("numpy", "torch", "torchvision", "plyfile", "PIL", "scipy", "lpips")


def cpu_job_test_files() -> list[str]:
    """The test files the provenance job runs, read from the workflow itself."""
    m = re.search(r"run:\s*pytest\s+((?:tests/\S+\.py\s*)+)", WORKFLOW.read_text())
    assert m, "the provenance job no longer runs pytest on named files"
    return m.group(1).split()


def test_the_cpu_job_test_files_are_read_from_the_workflow():
    files = cpu_job_test_files()
    assert "tests/test_runner.py" in files
    assert all((ROOT / f).exists() for f in files)


def test_the_cpu_job_tests_pass_without_numpy_torch_or_plyfile():
    files = cpu_job_test_files()
    block = "; ".join(f"sys.modules[{m!r}] = None" for m in ABSENT)
    code = (f"import sys; {block}; import pytest; "
            f"sys.exit(pytest.main({files!r} + ['-q', '-p', 'no:cacheprovider']))")
    p = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                       capture_output=True, text=True)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
