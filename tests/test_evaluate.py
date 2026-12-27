"""Held-out PSNR is scored on exactly the image training renders (#22).

`evaluate()` builds the active splats once and draws every held-out view with
them, the same `splat_batch` + split-SH `render` that `render_view` uses
during training. These tests hold it to that: the score must equal, to the
last bit, the PSNR of `render_view`'s image for each view, whatever the active
count, SH degree, 3D filter or antialiasing. The kernel's split and fused SH
layouts draw bit-identical images (tests/test_sh_split_layout.py), so a model
still holding one fused `sh` tensor scores the same as its split copy.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from metal_gauss.dataset import Scene, View

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(),
                                reason="requires MPS")

N, W, H = 3000, 64, 48


def _model(seed=0):
    g = torch.Generator().manual_seed(seed)
    means = torch.randn(N, 3, generator=g) * 0.4
    sh = torch.randn(N, 16, 3, generator=g) * 0.3
    p = dict(
        means=means,
        quats=torch.nn.functional.normalize(torch.randn(N, 4, generator=g), dim=1),
        log_scales=torch.log(torch.rand(N, 3, generator=g) * 0.05 + 0.01),
        logit_opac=torch.logit(torch.rand(N, generator=g) * 0.8 + 0.1),
        sh_dc=sh[:, :1].clone(),
        sh_rest=sh[:, 1:].clone(),
    )
    return {k: v.to("mps") for k, v in p.items()}


def _view(i, g):
    """A camera 3 units out on a circle, looking at the origin."""
    a = 2 * math.pi * i / 5
    eye = torch.tensor([3 * math.sin(a), 0.3, -3 * math.cos(a)])
    fwd = -eye / eye.norm()
    right = torch.linalg.cross(torch.tensor([0.0, 1.0, 0.0]), fwd)
    right = right / right.norm()
    up = torch.linalg.cross(fwd, right)
    R = torch.stack([right, -up, fwd])
    vm = torch.eye(4)
    vm[:3, :3], vm[:3, 3] = R, -R @ eye
    K = torch.tensor([[60.0, 0, W / 2], [0, 60.0, H / 2], [0, 0, 1]])
    image = torch.randint(0, 256, (H, W, 3), dtype=torch.uint8, generator=g)
    return View(f"v{i}", image, K, vm)


def _scene(views=4):
    g = torch.Generator().manual_seed(1)
    return Scene(train=[], heldout=[_view(i, g) for i in range(views)],
                 points=np.zeros((0, 3)), colors=np.zeros((0, 3)))


def _psnr_as_trained(p, scene, active, sh_degree, antialias, filter_3d):
    from metal_gauss.train import render_view

    psnrs = []
    for v in scene.heldout:
        rgb, _, _ = render_view(p, v, active, sh_degree, antialias=antialias,
                                filter_3d=filter_3d)
        gt = v.image.to("mps").float() / 255.0
        mse = ((rgb.clamp(0, 1) - gt) ** 2).mean().item()
        psnrs.append(-10 * math.log10(max(mse, 1e-10)))
    return float(np.mean(psnrs))


@pytest.mark.parametrize("active", [N, 2000])
@pytest.mark.parametrize("sh_degree", [0, 3])
@pytest.mark.parametrize("antialias", [False, True])
@pytest.mark.parametrize("with_filter", [False, True])
def test_the_score_is_the_psnr_of_what_training_renders(active, sh_degree, antialias,
                                                        with_filter):
    from metal_gauss.train import evaluate

    p, scene = _model(), _scene()
    filter_3d = (torch.rand(N, generator=torch.Generator().manual_seed(2)) * 0.02
                 ).to("mps") if with_filter else None

    got = evaluate(p, scene, "mps", sh_degree=sh_degree, active=active,
                   antialias=antialias, filter_3d=filter_3d)
    want = _psnr_as_trained(p, scene, active, sh_degree, antialias, filter_3d)

    assert 5.0 < want < 30.0, f"a degenerate scene scores {want:.2f} dB"
    assert got == want, f"evaluate {got!r} vs render_view {want!r}"


def test_max_views_scores_only_the_first_views():
    from metal_gauss.train import evaluate

    p, scene = _model(), _scene()
    first_two = Scene(train=[], heldout=scene.heldout[:2], points=scene.points,
                      colors=scene.colors)

    assert evaluate(p, scene, "mps", max_views=2) == evaluate(p, first_two, "mps")
    assert evaluate(p, scene, "mps", max_views=2) != evaluate(p, scene, "mps")


def test_a_model_with_one_fused_sh_tensor_scores_the_same():
    """Before the optimizer splits it, a model holds SH as one (N,16,3) tensor."""
    from metal_gauss.train import evaluate

    p, scene = _model(), _scene()
    fused = {k: v for k, v in p.items() if k not in ("sh_dc", "sh_rest")}
    fused["sh"] = torch.cat([p["sh_dc"], p["sh_rest"]], dim=1)

    for active in (N, 2000):
        assert evaluate(fused, scene, "mps", active=active) == evaluate(
            p, scene, "mps", active=active)
