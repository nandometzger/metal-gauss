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
    """An interrupted write must not leave a truncated file where a good one was."""
    from metal_gauss.train import read_checkpoint, write_checkpoint

    path = tmp_path / "c.pt"
    write_checkpoint(path, {"format": "metal-gauss-checkpoint", "version": 1, "step": 1})

    def boom(*a, **kw):
        raise KeyboardInterrupt
    monkeypatch.setattr(torch, "save", boom)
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


def _checkpoint_from(monkeypatch, path, *argv, step=10):
    """What main() reads of a checkpoint written by this command line."""
    from metal_gauss.train import resume_config, write_checkpoint

    config = resume_config(argparse.Namespace(**_main(monkeypatch, *argv)))
    write_checkpoint(path, {"format": "metal-gauss-checkpoint", "version": 1,
                            "step": step, "config": config})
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


def _differing(a, b) -> float:
    """The largest fraction of any one tensor of float state that is not bit-identical."""
    fa, fb = _floats(a), _floats(b)
    assert fa.keys() == fb.keys()
    return max((fa[k] != fb[k]).float().mean().item() for k in fa)


def _same_schedule(a, b) -> None:
    """What no float noise can change: where the run is and what it will draw next."""
    assert a["step"] == b["step"] and a["active"] == b["active"]
    assert torch.equal(a["views"]["order"], b["views"]["order"])
    assert a["views"]["next"] == b["views"]["next"]
    assert a["views"]["rng"] == b["views"]["rng"]
    for k in ("torch", "mps"):
        if k in a["rng"]:
            assert torch.equal(a["rng"][k], b["rng"][k]), k
    assert a["rng"]["numpy"] == b["rng"]["numpy"] and a["rng"]["python"] == b["rng"]["python"]
    assert a["optimizer"]["global_step"] == b["optimizer"]["global_step"]


@mps
def test_half_a_run_and_a_resume_is_the_run(tmp_path, monkeypatch):
    """Straight 50 steps twice, and 25 + resume 25.

    The pipeline is not bit-deterministic: rasterize_backward sums gradients
    with float atomics in no fixed order, and Adam turns a sign flip in a
    near-zero gradient into a full-size step. Two straight runs here usually
    first differ at step 2, in a handful of values, and relocation spreads it.

    So: five steps after the resume, with no densification in between, every
    float of the state must be bit-identical up to a few such values, and the
    schedule position and every random stream exactly so. A resume that loses
    any piece of state differs in far more. At the end, the resumed run must be
    no further from the run it continued than a second straight run is.
    """
    scene = _write_scene(tmp_path / "mini")
    s1, r1 = _run(monkeypatch, scene, tmp_path, "s1", "--checkpoint-every", "5")
    s2, _ = _run(monkeypatch, scene, tmp_path, "s2")
    half = tmp_path / "s1.step000025.pt"
    rs, rr = _run(monkeypatch, scene, tmp_path, "rs", "--resume", str(half),
                  "--checkpoint-every", "5")

    from metal_gauss.train import read_checkpoint

    a, b = read_checkpoint(tmp_path / "s1.step000030.pt"), read_checkpoint(tmp_path / "rs.step000030.pt")
    _same_schedule(a, b)
    assert _differing(a, b) <= 0.01, _differing(a, b)

    _same_schedule(s1, rs)
    straight, resumed = _differing(s1, s2), _differing(s1, rs)
    assert resumed <= straight + 0.02, (resumed, straight)
    if straight == 0.0:
        assert resumed == 0.0

    res = rr["resume"]
    assert res["path"] == str(half.resolve())
    assert res["sha256"] == hashlib.sha256(half.read_bytes()).hexdigest()
    assert res["step"] == 25 and res["resumed"] is None
    assert res["build"]["git"] == r1["env"]["git"], "the build that trained the first part"
    assert 0 < res["wall_s"] <= rr["metrics"]["wall_s"], "wall-clock counts both parts"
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
    with pytest.raises(SystemExit):
        # same command, but --init-ply's count is read by main(): it must exist
        _run(monkeypatch, scene, tmp_path, "rs", *init,
             "--resume", str(tmp_path / "s1.step000025.pt"))
    export_ply(_trained(1500), str(tmp_path / "a.ply"))
    rs, rr = _run(monkeypatch, scene, tmp_path, "rs", *init,
                  "--resume", str(tmp_path / "s1.step000025.pt"))

    assert rr["init"] == r1["init"] and r1["init"]["source"] == "file"
    assert rr["resolved"]["start_active"] == r1["resolved"]["start_active"] == 1500
    assert rr["log"][0] == r1["log"][0] and rr["log"][0]["step"] == 0
    _same_schedule(s1, rs)
