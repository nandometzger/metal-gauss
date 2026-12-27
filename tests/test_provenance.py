"""bench.provenance.env() must say which machine produced a result (#67).

`machine: arm64` is true of every Apple Silicon Mac, so startup_warm.json's
8.4 s could not be told apart from today's 1.3 s by hardware or by code.
"""

from __future__ import annotations

import platform

import pytest

from bench import provenance


@pytest.mark.skipif(platform.system() != "Darwin", reason="sysctl names are macOS's")
def test_env_names_the_chip_and_its_memory():
    e = provenance.env()

    assert e["chip"] and e["chip"] != "arm64", e
    assert e["memory_gb"] > 0
    assert e["model"]                    # e.g. Mac17,3: says whether it has a fan


def test_env_survives_a_machine_without_sysctl(monkeypatch):
    def no_sysctl(*a, **k):
        raise FileNotFoundError("sysctl")

    monkeypatch.setattr(provenance.subprocess, "run", no_sysctl)

    e = provenance.env()
    assert e["chip"] is None and e["memory_gb"] is None and e["model"] is None
