"""The kernel build's lock file, checked without building anything.

In torch 2.13 and earlier (a FileBaton), torch waits on `<build_dir>/lock`
with a bare `while os.path.exists(lock): sleep(0.1)` and prints nothing, so a
lock left behind by an interrupted build makes every later run sit forever
with no output. That looks exactly like a hung GPU, which is the wrong thing
to go debugging: one render here sat for five minutes before a `sample` showed
it asleep in `time_sleep`.

In torch 2.14 and 2.15 the same file is an flock(2) lock. The file stays after
every build and its existence blocks nobody; the kernel drops the lock when its
holder exits, however it exits. So there a leftover is never stale, and
deleting it is the one harmful thing to do: a second process would lock a new
file and build alongside the first.

Nothing is deleted automatically -- two processes may legitimately build at
once -- so all of this is a message, and a message is testable on any machine.
"""

from __future__ import annotations

import inspect
import os
import subprocess
import sys
from contextlib import contextmanager

from metal_gauss.metal_backend import stale_lock_message, torch_uses_advisory_lock


def _lock(dir_path, age_s, now=1_000_000.0):
    lock = dir_path / "lock"
    lock.touch()
    os.utime(lock, (now - age_s, now - age_s))
    return lock


def test_no_lock_means_nothing_to_say(tmp_path):
    assert stale_lock_message(tmp_path, now=1_000_000.0, advisory=False) is None


def test_a_missing_build_directory_says_nothing(tmp_path):
    assert stale_lock_message(tmp_path / "never-built", now=1_000_000.0, advisory=False) is None


def test_a_fresh_lock_reports_another_build(tmp_path):
    """Seconds old: someone else is very likely compiling right now."""
    lock = _lock(tmp_path, age_s=5.0)
    message = stale_lock_message(tmp_path, now=1_000_000.0, advisory=False)

    assert message is not None
    assert str(lock) in message
    assert "5s" in message
    assert "stale" not in message.lower(), "a five-second-old lock is not stale"


def test_an_old_lock_is_named_as_stale_and_says_what_to_do(tmp_path):
    """Older than any build takes, so the wait will never end on its own."""
    lock = _lock(tmp_path, age_s=3_600.0)
    message = stale_lock_message(tmp_path, now=1_000_000.0, advisory=False)

    assert message is not None
    assert str(lock) in message
    assert "stale" in message.lower()
    assert "delete" in message.lower() or "remove" in message.lower()


# torch 2.14 and 2.15: an flock(2) lock, held only while a build runs.

@contextmanager
def _held_elsewhere(lock):
    """Hold `lock` from another process, the way torch's build does."""
    holder = subprocess.Popen(
        [sys.executable, "-I", "-c",
         "import sys, filelock\n"
         "with filelock.FileLock(sys.argv[1]):\n"
         "    print('held', flush=True)\n"
         "    sys.stdin.read()\n",
         str(lock)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        yield holder
    finally:
        holder.kill()
        holder.wait()


def test_the_lock_kind_follows_how_this_torch_builds():
    """Read from torch's own build function, not from its version number."""
    from torch.utils.cpp_extension import _jit_compile

    assert torch_uses_advisory_lock() == ("FileLock(" in inspect.getsource(_jit_compile))


def test_an_advisory_lock_left_by_a_finished_build_says_nothing(tmp_path):
    """The file outlives every build; an hour old, it still blocks nobody."""
    _lock(tmp_path, age_s=3_600.0)

    assert stale_lock_message(tmp_path, now=1_000_000.0, advisory=True) is None


def test_an_advisory_lock_held_elsewhere_reports_the_build(tmp_path):
    lock = _lock(tmp_path, age_s=3_600.0)
    with _held_elsewhere(lock):
        message = stale_lock_message(tmp_path, now=1_000_000.0, advisory=True)

    assert message is not None
    assert str(lock) in message
    assert "compiling" in message
    assert "stale" not in message.lower(), "the kernel frees this lock; it cannot go stale"
    assert "rm " not in message and "delete" not in message.lower(), (
        "deleting a held flock lets a second build run alongside the first")


def test_an_advisory_lock_is_freed_when_its_holder_is_killed(tmp_path):
    """Why nothing here is ever stale: SIGKILL mid-build leaves no lock held."""
    lock = _lock(tmp_path, age_s=5.0)
    with _held_elsewhere(lock) as holder:
        holder.kill()
        holder.wait()

        assert lock.exists()
        assert stale_lock_message(tmp_path, now=1_000_000.0, advisory=True) is None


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
