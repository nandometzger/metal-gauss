"""`--checkpoint` and `--resume`: stop a run and carry on as if it had not stopped.

A .ply holds the parameters and nothing else. Continuing a run also needs what
the optimiser has learnt about them (Adam's moments and step counts), where the
run is in every schedule, the densification accumulators, and the random
streams. Without any one of them the continuation is a different run that
happens to start from the same splats, and it still trains, so nothing fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from test_init_ply import _write_scene

mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")

KEYS = ("means", "log_scales", "quats", "logit_opac", "sh_dc", "sh_rest")


# ---------------------------------------------------------------- the state

def _params(n=40, device="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    p = {"means": torch.randn(n, 3, generator=g), "log_scales": torch.randn(n, 3, generator=g),
         "quats": torch.randn(n, 4, generator=g), "logit_opac": torch.randn(n, generator=g),
         "sh_dc": torch.randn(n, 1, 3, generator=g), "sh_rest": torch.randn(n, 15, 3, generator=g)}
    return {k: t.to(device).requires_grad_(True) for k, t in p.items()}


def _steps(p, opt, n, selective, seed=1):
    g = torch.Generator().manual_seed(seed)
    for _ in range(n):
        for t in p.values():
            t.grad = torch.randn(t.shape, generator=g).to(t.device)
        if selective:
            opt.step((torch.rand(len(p["means"]), generator=g) > 0.5).to(p["means"].device))
        else:
            opt.step()


@mps
@pytest.mark.parametrize("kind", ["fused", "selective", "selective_rows", "torch"])
def test_the_optimizer_carries_on_exactly_where_it_stopped(tmp_path, kind):
    """Five steps, save, restore into a fresh optimiser, five more: the same as ten."""
    from metal_gauss.train import (make_optimizer, optimizer_state, read_checkpoint,
                                   restore_optimizer, write_checkpoint)

    selective = kind.startswith("selective")
    kw = dict(selective=selective, fused=kind != "torch",
              selective_steps="row" if kind == "selective_rows" else "global")

    p = _params(device="mps")
    opt = make_optimizer(p, 1e-3, **kw)
    _steps(p, opt, 5, selective)
    write_checkpoint(tmp_path / "c.pt", {"format": "metal-gauss-checkpoint", "version": 1,
                                         "optimizer": optimizer_state(opt),
                                         "params": {k: t.detach() for k, t in p.items()}})
    _steps(p, opt, 5, selective, seed=2)

    ck = read_checkpoint(tmp_path / "c.pt")
    q = {k: t.to("mps").requires_grad_(True) for k, t in ck["params"].items()}
    opt2 = make_optimizer(q, 1e-3, **kw)
    restore_optimizer(opt2, ck["optimizer"])
    _steps(q, opt2, 5, selective, seed=2)

    for k in KEYS:
        assert torch.equal(p[k], q[k]), k


def test_the_random_streams_carry_on_exactly_where_they_stopped():
    from metal_gauss.train import rng_state, restore_rng

    def draw():
        out = [torch.rand(4), torch.from_numpy(np.random.rand(4)), torch.tensor([random.random()])]
        if torch.backends.mps.is_available():
            out.append(torch.rand(4, device="mps").cpu())
        return out

    torch.manual_seed(3); np.random.seed(3); random.seed(3)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(3)
    saved = rng_state()
    want = draw()
    torch.manual_seed(9); np.random.seed(9); random.seed(9)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(9)
    restore_rng(saved)
    for w, g in zip(want, draw()):
        assert torch.equal(w, g)


def test_a_checkpoint_is_written_whole_or_not_at_all(tmp_path, monkeypatch):
    """An interrupted write must not leave a truncated file where a good one was.

    The fake torch.save writes a few bytes to whatever it was given and then
    dies, as a killed process does. Written straight onto the path, that
    leaves a file that is not a checkpoint.
    """
    from metal_gauss.train import read_checkpoint, write_checkpoint

    path = tmp_path / "c.pt"
    write_checkpoint(path, {"format": "metal-gauss-checkpoint", "version": 1, "step": 1})

    def killed_mid_write(obj, f, *a, **kw):
        Path(f).write_bytes(b"trunc")
        raise KeyboardInterrupt
    monkeypatch.setattr(torch, "save", killed_mid_write)
    with pytest.raises(KeyboardInterrupt):
        write_checkpoint(path, {"format": "metal-gauss-checkpoint", "version": 1, "step": 2})
    monkeypatch.undo()
    assert read_checkpoint(path)["step"] == 1
    assert [f.name for f in tmp_path.iterdir()] == ["c.pt"]


# ------------------------------------------------------------- the config

def _main(monkeypatch, *argv):
    import metal_gauss.train as train_mod

    seen = {}
    monkeypatch.setattr(train_mod, "train", lambda args: seen.update(vars(args)))
    monkeypatch.setattr(sys, "argv", ["metal-gauss-train", *argv])
    train_mod.main()
    return seen


def _checkpoint_from(monkeypatch, path, *argv, step=10, init=None):
    """What main() reads of a checkpoint written by this command line."""
    from metal_gauss.train import resume_config, write_checkpoint

    config = resume_config(argparse.Namespace(**_main(monkeypatch, *argv)))
    write_checkpoint(path, {"format": "metal-gauss-checkpoint", "version": 1,
                            "step": step, "config": config,
                            "init": init or {"source": "scene"}})
    return path


RUN = ("--blender", "scene", "--steps", "100")


def test_the_same_command_resumes(tmp_path, monkeypatch):
    ck = _checkpoint_from(monkeypatch, tmp_path / "c.pt", *RUN)
    seen = _main(monkeypatch, *RUN, "--resume", str(ck))
    assert seen["resume"] == str(ck)


def test_output_flags_may_change(tmp_path, monkeypatch):
    ck = _checkpoint_from(monkeypatch, tmp_path / "c.pt", *RUN, "--eval-every", "10",
                          "--checkpoint", "a.pt", "--checkpoint-every", "10")
    _main(monkeypatch, *RUN, "--resume", str(ck), "--eval-every", "50", "--report", "r.json",
          "--export", "x.ply", "--export-every", "20", "--checkpoint", "b.pt")


def test_a_relative_scene_path_is_the_same_scene(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ck = _checkpoint_from(monkeypatch, tmp_path / "c.pt", *RUN)
    _main(monkeypatch, "--blender", str(tmp_path / "scene"), "--steps", "100",
          "--resume", str(ck))


@pytest.mark.parametrize("change, key", [
    (("--steps", "200"), "steps"),
    (("--lr-means", "1e-4"), "lr_means"),
    (("--seed", "1"), "seed"),
    (("--no-selective-adam",), "selective_adam"),
    (("--steps-scaler", "0.5"), "steps"),
    (("--budget", "5000"), "budget"),
])
def test_a_command_that_trains_differently_is_refused_and_says_how(
        tmp_path, monkeypatch, capsys, change, key):
    ck = _checkpoint_from(monkeypatch, tmp_path / "c.pt", *RUN)
    argv = list(RUN)
    if change[0] in argv:
        i = argv.index(change[0])
        argv[i + 1] = change[1]
    else:
        argv += list(change)
    with pytest.raises(SystemExit):
        _main(monkeypatch, *argv, "--resume", str(ck))
    err = capsys.readouterr().err
    assert f"{key}:" in err and "checkpoint" in err


def test_resuming_an_init_run_does_not_need_its_file(tmp_path, monkeypatch):
    """main() takes the file's count from the checkpoint, as the first part saw it.

    Read from the file instead, a deleted file stopped the resume, and an
    --export-every snapshot overwritten under the same name moved the auto
    budget and refused it over a setting nobody changed.
    """
    from test_init_ply import _splats_file

    model = tmp_path / "a.ply"
    _splats_file(model, 30_001, 0)          # above the 30k auto budget of 100 steps
    init = ("--init-ply", str(model))
    ck = _checkpoint_from(monkeypatch, tmp_path / "c.pt", *RUN, *init,
                          init={"source": "file", "path": str(model), "splats": 30_001})
    model.unlink()
    assert _main(monkeypatch, *RUN, *init, "--resume", str(ck))["budget"] == 30_001
    _splats_file(model, 50, 0)
    assert _main(monkeypatch, *RUN, *init, "--resume", str(ck))["budget"] == 30_001


def test_a_checkpoint_missing_its_config_is_refused_not_a_traceback(tmp_path, monkeypatch, capsys):
    from metal_gauss.train import write_checkpoint

    write_checkpoint(tmp_path / "c.pt", {"format": "metal-gauss-checkpoint", "version": 1})
    with pytest.raises(SystemExit):
        _main(monkeypatch, *RUN, "--resume", str(tmp_path / "c.pt"))
    assert "--resume" in capsys.readouterr().err


def test_a_finished_run_is_not_resumed(tmp_path, monkeypatch, capsys):
    ck = _checkpoint_from(monkeypatch, tmp_path / "c.pt", *RUN, step=100)
    with pytest.raises(SystemExit):
        _main(monkeypatch, *RUN, "--resume", str(ck))
    assert "--init-ply" in capsys.readouterr().err, "say what to do instead"


def test_a_file_that_is_not_a_checkpoint_is_refused(tmp_path, monkeypatch, capsys):
    torch.save({"means": torch.zeros(3)}, tmp_path / "weights.pt")
    (tmp_path / "junk.pt").write_bytes(b"junk")
    for name in ("weights.pt", "junk.pt", "missing.pt"):
        with pytest.raises(SystemExit):
            _main(monkeypatch, *RUN, "--resume", str(tmp_path / name))
        assert "--resume" in capsys.readouterr().err


def test_checkpoint_every_needs_somewhere_to_write(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        _main(monkeypatch, *RUN, "--checkpoint-every", "10")
    assert "--checkpoint" in capsys.readouterr().err


def test_steps_scaler_scales_checkpoint_every(monkeypatch):
    seen = _main(monkeypatch, *RUN, "--steps-scaler", "0.5", "--checkpoint", "c.pt",
                 "--checkpoint-every", "40")
    assert seen["checkpoint_every"] == 20


# ----------------------------------------------------------------- end to end

# Everything that carries state across a step boundary is on: the capacity ramp
# and relocation (at 12, 24, 36, 48), the gradient accumulators (the checkpoint
# at 25 holds one step of them), the 3D filter (refreshed at 14, 28, 42, so steps
# 26 and 27 need the step-14 one from the checkpoint), coarse-to-fine, SH
# warmup, selective Adam, and a per-image appearance model.
FLAGS = ["--max-resolution", "32", "--steps", "50", "--budget", "3000",
         "--start-active", "1000", "--relocate-every", "12", "--sh-warmup", "10",
         "--num-downscales", "1", "--resolution-schedule", "20", "--filter-3d",
         "--filter-3d-every", "14", "--appearance", "gain_bias", "--eval-every", "1000"]


def _run(monkeypatch, scene, tmp_path, name, *extra):
    import metal_gauss.train as train_mod
    from metal_gauss.train import read_checkpoint

    monkeypatch.setattr(sys, "argv", ["metal-gauss-train", "--blender", str(scene), *FLAGS,
                                      "--checkpoint", str(tmp_path / f"{name}.pt"),
                                      "--report", str(tmp_path / f"{name}.json"), *extra])
    train_mod.main()
    return (read_checkpoint(tmp_path / f"{name}.pt"),
            json.loads((tmp_path / f"{name}.json").read_text()))


def _floats(ck) -> dict:
    """Every float tensor of a checkpoint's state, by a flat name."""
    out = {f"params.{k}": v for k, v in ck["params"].items()}
    for i, st in ck["optimizer"]["state_dict"]["state"].items():
        for k, v in st.items():
            if torch.is_tensor(v) and v.is_floating_point() and v.dim() > 0:
                out[f"adam.{i}.{k}"] = v
    for k, v in (ck["appearance"] or {}).items():
        out[f"appearance.{k}"] = v
    for k in ("grad_sum", "grad_hits", "filter_3d"):
        if ck[k] is not None:
            out[k] = ck[k]
    return out


def _differing(a, b) -> dict[str, float]:
    """Per tensor of float state, the fraction that is not bit-identical."""
    fa, fb = _floats(a), _floats(b)
    assert fa.keys() == fb.keys()
    return {k: (fa[k] != fb[k]).float().mean().item() for k in fa}


def _same_schedule(a, b, streams=("torch", "mps")) -> None:
    """What no float noise can change: where the run is and what it will draw next.

    The MPS stream only while nothing has relocated since the checkpoint:
    relocation draws one sample per dead splat, and float noise can move a
    splat across the dead threshold.
    """
    assert a["step"] == b["step"] and a["active"] == b["active"]
    assert torch.equal(a["views"]["order"], b["views"]["order"])
    assert a["views"]["next"] == b["views"]["next"]
    assert a["views"]["rng"] == b["views"]["rng"]
    for k in streams:
        if k in a["rng"]:
            assert torch.equal(a["rng"][k], b["rng"][k]), k
    assert a["rng"]["numpy"] == b["rng"]["numpy"] and a["rng"]["python"] == b["rng"]["python"]
    assert a["optimizer"]["global_step"] == b["optimizer"]["global_step"]


@mps
def test_half_a_run_and_a_resume_is_the_run(tmp_path, monkeypatch):
    """50 steps with a checkpoint at 25, and a resume from it.

    The pipeline is not bit-deterministic: rasterize_backward sums gradients
    with float atomics in no fixed order, and Adam turns a sign flip in a
    near-zero gradient into a full-size step. Two straight runs here usually
    first differ at step 2, in a handful of values, and relocation spreads it.

    So the check is five steps after the resume, with no densification in
    between. The schedule position and every random stream must be identical,
    and at most 1% of any one float tensor may differ. Measured over five tries
    of this test: no value differed in four, and 0.06% of one tensor in the
    fifth, while two straight runs differed in 0.8% to 73% at the same step. A
    resume that loses any one piece of state makes 18% to 100% of some tensor
    differ. Nothing is retried: a failure prints every tensor's fraction, so a
    flake can be told from a break.

    There is no float comparison at step 50. Against a second straight run or
    a second resume it would only compare two draws of the same noise.
    """
    scene = _write_scene(tmp_path / "mini")
    s1, r1 = _run(monkeypatch, scene, tmp_path, "s1", "--checkpoint-every", "5")
    half = tmp_path / "s1.step000025.pt"
    rs, rr = _run(monkeypatch, scene, tmp_path, "rs", "--resume", str(half),
                  "--checkpoint-every", "5")

    from metal_gauss.train import read_checkpoint

    a, b = read_checkpoint(tmp_path / "s1.step000030.pt"), read_checkpoint(tmp_path / "rs.step000030.pt")
    _same_schedule(a, b)
    fractions = _differing(a, b)
    assert max(fractions.values()) <= 0.01, \
        "differing at step 30: " + ", ".join(f"{k} {v:.4%}" for k, v in sorted(fractions.items()))
    _same_schedule(s1, rs, streams=("torch",))

    res = rr["resume"]
    assert res["path"] == str(half), "as given, like the init path"
    assert res["sha256"] == hashlib.sha256(half.read_bytes()).hexdigest()
    assert res["step"] == 25 and res["resumed"] is None
    assert res["env"]["git"] == r1["env"]["git"], "the build that trained the first part"
    assert res["env"]["torch"] == r1["env"]["torch"]
    assert 0 < res["wall_s"] <= rr["metrics"]["wall_s"], "wall-clock counts both parts"
    assert rr["checkpoint"] == {"path": str(tmp_path / "rs.pt"), "sha256": hashlib.sha256(
        (tmp_path / "rs.pt").read_bytes()).hexdigest()}
    assert r1["resume"] is None
    assert rr["init"] == r1["init"] == {"source": "scene"}
    assert [e["step"] for e in rr["log"] if e["step"] <= 25] == \
        [e["step"] for e in r1["log"] if e["step"] <= 25]
    assert rr["log"][-1]["step"] == 50

    # and a resume of a resume keeps the whole chain
    _, rr2 = _run(monkeypatch, scene, tmp_path, "rs2", "--resume",
                  str(tmp_path / "rs.step000045.pt"))
    assert rr2["resume"]["step"] == 45 and rr2["resume"]["resumed"]["step"] == 25


@mps
def test_a_resumed_init_run_is_still_attributed_to_its_file(tmp_path, monkeypatch):
    """The checkpoint carries the init block; the file is not read again."""
    from metal_gauss.train import export_ply

    from test_init_ply import _trained

    scene = _write_scene(tmp_path / "mini")
    export_ply(_trained(1500), str(tmp_path / "a.ply"))
    init = ("--init-ply", str(tmp_path / "a.ply"))
    s1, r1 = _run(monkeypatch, scene, tmp_path, "s1", *init, "--checkpoint-every", "25")
    (tmp_path / "a.ply").write_bytes(b"not the file any more")
    rs, rr = _run(monkeypatch, scene, tmp_path, "rs", *init,
                  "--resume", str(tmp_path / "s1.step000025.pt"))

    assert rr["init"] == r1["init"] and r1["init"]["source"] == "file"
    assert rr["resolved"]["start_active"] == r1["resolved"]["start_active"] == 1500
    assert rr["log"][0] == r1["log"][0] and rr["log"][0]["step"] == 0
    _same_schedule(s1, rs, streams=("torch",))


@mps
def test_a_failed_final_checkpoint_still_writes_the_report_and_the_export(tmp_path, monkeypatch):
    """The checkpoint is written before the report so the report can hash it.
    A failed write must not take the report, or the export after it, along."""
    import metal_gauss.train as train_mod

    def full_disk(*a, **kw):
        raise OSError("No space left on device")

    scene = _write_scene(tmp_path / "mini")
    monkeypatch.setattr(train_mod, "write_checkpoint", full_disk)
    monkeypatch.setattr(sys, "argv", ["metal-gauss-train", "--blender", str(scene),
                                      "--max-resolution", "32", "--steps", "5",
                                      "--budget", "2000", "--start-active", "1000",
                                      "--checkpoint", str(tmp_path / "c.pt"),
                                      "--export", str(tmp_path / "a.ply"),
                                      "--report", str(tmp_path / "a.json")])
    with pytest.raises(OSError, match="No space left"):
        train_mod.main()
    rep = json.loads((tmp_path / "a.json").read_text())
    assert rep["checkpoint"] == {"path": str(tmp_path / "c.pt"),
                                 "error": "OSError: No space left on device"}
    assert rep["export"]["sha256"] == hashlib.sha256((tmp_path / "a.ply").read_bytes()).hexdigest()
    assert rep["final_psnr"] is not None


@mps
def test_a_checkpoint_records_the_version_of_the_code_that_ran(tmp_path, monkeypatch):
    """Not the installed distribution's: a checkout on PYTHONPATH can be newer (#57)."""
    import metal_gauss.train as train_mod
    from metal_gauss.train import read_checkpoint

    monkeypatch.setattr(train_mod, "running_version", lambda: "0.0.0+running")
    scene = _write_scene(tmp_path / "mini")
    monkeypatch.setattr(sys, "argv", ["metal-gauss-train", "--blender", str(scene),
                                      "--max-resolution", "32", "--steps", "5",
                                      "--budget", "2000", "--start-active", "1000",
                                      "--checkpoint", str(tmp_path / "c.pt"),
                                      "--report", str(tmp_path / "c.json")])
    train_mod.main()
    assert read_checkpoint(tmp_path / "c.pt")["env"]["version"] == "0.0.0+running"
    assert json.loads((tmp_path / "c.json").read_text())["env"]["version"] == "0.0.0+running"


@mps
def test_a_resume_after_the_late_drop_keeps_the_dropped_rates(tmp_path, monkeypatch):
    """--late-lr-scale multiplies every group's configured rate once.

    A checkpoint written after the drop already holds the dropped rates in its
    optimizer state, so a resume must take the configured rates from the
    command, not from the restored groups, or the drop is applied twice.
    """
    scene = _write_scene(tmp_path / "mini")
    late = ["--late-lr-scale", "0.1", "--late-lr-start", "0.4"]   # from step 20 of 50
    _run(monkeypatch, scene, tmp_path, "s1", "--checkpoint-every", "5", *late)
    _run(monkeypatch, scene, tmp_path, "rs", "--resume", str(tmp_path / "s1.step000025.pt"),
         "--checkpoint-every", "5", *late)

    from metal_gauss.train import read_checkpoint

    def lrs(path):
        return {g["name"]: g["lr"]
                for g in read_checkpoint(path)["optimizer"]["state_dict"]["param_groups"]}

    straight, resumed = lrs(tmp_path / "s1.step000030.pt"), lrs(tmp_path / "rs.step000030.pt")
    assert resumed == pytest.approx(straight), (straight, resumed)
