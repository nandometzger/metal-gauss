"""The version a run records is the version of the code that ran.

`importlib.metadata` answers for the installed distribution, not for the code
imported: a stale editable install, or a checkout on PYTHONPATH, reports some
other version. On one machine, reports from 0.4.0 code recorded 0.2.0, beside a
git SHA that was right.

CPU-only and torch-free, so the CI job that installs nothing but pytest runs it.
"""
from __future__ import annotations

import importlib.metadata
import sys
from pathlib import Path

import pytest

try:
    import tomllib
except ImportError:                     # Python 3.10
    tomllib = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metal_gauss.version import running_version  # noqa: E402


def _pyproject_version():
    if tomllib is None:
        pytest.skip("needs tomllib to read the expected version")
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]


def _package(root, pyproject=None):
    """A `metal_gauss` directory, with `pyproject` written beside it if given."""
    pkg = root / "metal_gauss"
    pkg.mkdir(parents=True)
    if pyproject is not None:
        (root / "pyproject.toml").write_text(pyproject)
    return pkg


def _installed(monkeypatch, version):
    """What importlib.metadata says is installed; None for nothing."""
    def fake(name):
        assert name == "metal-gauss"
        if version is None:
            raise importlib.metadata.PackageNotFoundError(name)
        return version
    monkeypatch.setattr(importlib.metadata, "version", fake)


@pytest.fixture(params=["tomllib", "python 3.10"])
def toml(request, monkeypatch):
    """Run each test with tomllib, and again as on 3.10, which has none."""
    if request.param == "python 3.10":
        monkeypatch.setitem(sys.modules, "tomllib", None)
    return request.param


_OURS = '''[project]
name = "metal-gauss"
version = "9.8.7"
description = "x"

[project.urls]
version = "not this one"
'''


def test_this_checkout_reports_its_pyproject_version(toml, monkeypatch):
    _installed(monkeypatch, "0.2.0")
    assert running_version() == _pyproject_version()


def test_a_checkout_wins_over_a_stale_install(tmp_path, toml, monkeypatch):
    _installed(monkeypatch, "0.2.0")
    assert running_version(_package(tmp_path, _OURS)) == "9.8.7"


def test_a_checkout_that_is_not_installed_still_has_a_version(tmp_path, toml, monkeypatch):
    _installed(monkeypatch, None)
    assert running_version(_package(tmp_path, _OURS)) == "9.8.7"


def test_an_installed_copy_reports_its_metadata(tmp_path, toml, monkeypatch):
    """site-packages has no pyproject.toml beside the package."""
    _installed(monkeypatch, "1.2.3")
    assert running_version(_package(tmp_path / "site-packages")) == "1.2.3"


def test_crlf_and_a_commented_header_still_read(tmp_path, toml, monkeypatch):
    _installed(monkeypatch, "0.2.0")
    text = _OURS.replace("[project]\n", "[ project ]  # the package\n")
    pkg = _package(tmp_path)
    (tmp_path / "pyproject.toml").write_bytes(text.replace("\n", "\r\n").encode())
    assert running_version(pkg) == "9.8.7"


def test_someone_elses_pyproject_is_not_ours(tmp_path, toml, monkeypatch):
    """A project that vendors the package beside its own pyproject."""
    _installed(monkeypatch, "1.2.3")
    other = _OURS.replace('"metal-gauss"', '"someones-project"')
    assert running_version(_package(tmp_path, other)) == "1.2.3"


def test_an_unreadable_pyproject_falls_back_to_the_metadata(tmp_path, toml, monkeypatch):
    _installed(monkeypatch, "1.2.3")
    assert running_version(_package(tmp_path, "[project\nname = ")) == "1.2.3"


def test_neither_a_checkout_nor_installed_is_none(tmp_path, toml, monkeypatch):
    _installed(monkeypatch, None)
    assert running_version(_package(tmp_path)) is None
