"""The version of the metal-gauss code that is running. No third-party imports.

`importlib.metadata.version()` answers for the installed distribution, which
need not be the code imported. An editable install (`pip install -e .`, as
CONTRIBUTING sets up) keeps the version it had when it was installed, and a
checkout on PYTHONPATH shadows whatever is installed. On one such machine,
reports from 0.4.0 code recorded 0.2.0, beside a git SHA that was right.

pyproject.toml stays the one place the version is written, because the release
workflow checks the tag against it. So a package that sits in a source
checkout reads it from there, and anything else asks the metadata.
"""
from __future__ import annotations

import importlib.metadata
import re
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parent


def running_version(package_dir: Path | None = None) -> str | None:
    """pyproject's version for a checkout, else the installed one, else None."""
    pyproject = (package_dir or _PACKAGE).parent / "pyproject.toml"
    project = _project_table(pyproject)
    if project.get("name") == "metal-gauss" and project.get("version"):
        return project["version"]
    try:
        return importlib.metadata.version("metal-gauss")
    except importlib.metadata.PackageNotFoundError:
        return None


def _project_table(pyproject: Path) -> dict:
    """The [project] table of `pyproject`, or {} if it has none or cannot be read."""
    try:
        text = pyproject.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return {}
    try:
        import tomllib
    except ImportError:                     # Python 3.10
        return _project_strings(text)
    try:
        project = tomllib.loads(text).get("project")
    except tomllib.TOMLDecodeError:
        return {}
    return project if isinstance(project, dict) else {}


def _project_strings(text: str) -> dict:
    """`key = "value"` lines of the [project] table, for a Python with no tomllib.

    Enough for name and version, which are plain one-line strings in any
    pyproject the release workflow accepts.
    """
    m = re.search(r"^\[[ \t]*project[ \t]*\][ \t]*(?:#[^\n]*)?$(.*?)(?=^[ \t]*\[|\Z)",
                  text, re.M | re.S)
    if m is None:
        return {}
    return dict(re.findall(r"""^[ \t]*([A-Za-z0-9_-]+)[ \t]*=[ \t]*["']([^"'\n]*)["']""",
                           m.group(1), re.M))
