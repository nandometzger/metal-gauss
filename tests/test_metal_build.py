"""The kernel build's lock file, checked without building anything.

torch waits on `<build_dir>/lock` with a bare `while os.path.exists(lock):
sleep(0.1)` and prints nothing, so a lock left behind by an interrupted build
makes every later run sit forever with no output. That looks exactly like a
hung GPU, which is the wrong thing to go debugging: one render here sat for
five minutes before a `sample` showed it asleep in `time_sleep`.

Nothing is deleted automatically -- two processes may legitimately build at
once -- so all of this is a message, and a message is testable on any machine.
"""

from __future__ import annotations

import os

from metal_gauss.metal_backend import stale_lock_message


def _lock(dir_path, age_s, now=1_000_000.0):
    lock = dir_path / "lock"
    lock.touch()
    os.utime(lock, (now - age_s, now - age_s))
    return lock


def test_no_lock_means_nothing_to_say(tmp_path):
    assert stale_lock_message(tmp_path, now=1_000_000.0) is None


def test_a_missing_build_directory_says_nothing(tmp_path):
    assert stale_lock_message(tmp_path / "never-built", now=1_000_000.0) is None


def test_a_fresh_lock_reports_another_build(tmp_path):
    """Seconds old: someone else is very likely compiling right now."""
    lock = _lock(tmp_path, age_s=5.0)
    message = stale_lock_message(tmp_path, now=1_000_000.0)

    assert message is not None
    assert str(lock) in message
    assert "5s" in message
    assert "stale" not in message.lower(), "a five-second-old lock is not stale"


def test_an_old_lock_is_named_as_stale_and_says_what_to_do(tmp_path):
    """Older than any build takes, so the wait will never end on its own."""
    lock = _lock(tmp_path, age_s=3_600.0)
    message = stale_lock_message(tmp_path, now=1_000_000.0)

    assert message is not None
    assert str(lock) in message
    assert "stale" in message.lower()
    assert "delete" in message.lower() or "remove" in message.lower()


def test_each_torch_version_builds_in_its_own_directory(tmp_path, monkeypatch):
    """Two environments with different torches must not share one `.so` (#47).

    torch's own default directory ignores the torch version, so a build in one
    environment silently replaced the binary the other had built.
    """
    import torch

    from metal_gauss.metal_backend import build_directory

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path))
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    old = build_directory()
    monkeypatch.setattr(torch, "__version__", "2.15.0+cpu")
    new = build_directory()

    assert old is not None and new is not None
    assert old != new
    assert os.path.dirname(old) == os.path.dirname(new) == str(tmp_path)
    assert "2.14.0" in os.path.basename(old)
    assert "+" not in os.path.basename(new), "the version is sanitised for a path"
