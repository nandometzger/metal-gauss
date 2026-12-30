"""Where a relocated or grown copy is placed.

3DGS-MCMC puts each copy exactly on its target and leaves exploration to the
noise term. `sample_position=True` instead draws the copy's centre from the
copy's own (already shrunk) gaussian, as in arXiv 2610.13541, Sec. 4.3. The
functions keep the exact placement unless asked; the trainer asks, through
--relocate-sample-position, which is on by default.
"""
from __future__ import annotations

import math

import torch

from metal_gauss.mcmc import grow, relocate
from metal_gauss.torch_ref import quat_to_rotmat


def _one_live(n_dead: int, active: int | None = None):
    """Row 0 is live and rotated, with unequal axes; the rest are dead."""
    n = 1 + n_dead
    p = {
        "means": torch.zeros(n, 3),
        "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1),
        "log_scales": torch.full((n, 3), -6.0),
        "sh": torch.zeros(n, 16, 3),
        "logit_opac": torch.full((n,), -9.0),
    }
    half = math.radians(35.0) / 2
    p["means"][0] = torch.tensor([0.3, -0.2, 1.5])
    p["quats"][0] = torch.tensor([math.cos(half), 0.0, math.sin(half) * 0.6,
                                  math.sin(half) * 0.8])
    p["log_scales"][0] = torch.log(torch.tensor([0.20, 0.05, 0.10]))
    p["logit_opac"][0] = 4.0
    return p


def _cov_of(p, rows):
    R = quat_to_rotmat(p["quats"][rows[:1]])[0]
    s = torch.exp(p["log_scales"][rows[0]])
    return R @ torch.diag(s * s) @ R.T


def test_by_default_a_relocated_copy_lands_exactly_on_its_target():
    p = _one_live(50)
    target = p["means"][0].clone()
    assert relocate(p) == 50
    assert torch.equal(p["means"][1:], target.expand(50, 3))


def test_a_sampled_copy_is_drawn_from_its_own_gaussian():
    torch.manual_seed(0)
    p = _one_live(20_000)
    target = p["means"][0].clone()
    relocate(p, sample_position=True)
    d = p["means"][1:] - target
    want = _cov_of(p, torch.arange(1, 20_001))
    got = d.T @ d / d.shape[0]
    # centred on the target: within 5 standard errors of the mean
    assert (d.mean(0).abs() < 5 * want.diagonal().sqrt() / math.sqrt(d.shape[0])).all()
    assert (got - want).norm() < 0.05 * want.norm()


def test_sampling_never_moves_the_target_itself():
    torch.manual_seed(1)
    p = _one_live(200)
    target = p["means"][0].clone()
    relocate(p, sample_position=True)
    assert torch.equal(p["means"][0], target)


def test_a_grown_copy_is_sampled_the_same_way():
    torch.manual_seed(2)
    p = _one_live(20_000)
    target = p["means"][0].clone()
    assert grow(p, target=20_001, active=1, sample_position=True) == 20_001
    d = p["means"][1:] - target
    want = _cov_of(p, torch.arange(1, 20_001))
    got = d.T @ d / d.shape[0]
    assert (got - want).norm() < 0.05 * want.norm()
    assert torch.equal(p["means"][0], target)


def test_by_default_a_grown_copy_lands_exactly_on_its_target():
    p = _one_live(10)
    target = p["means"][0].clone()
    grow(p, target=11, active=1)
    assert torch.equal(p["means"][1:], target.expand(10, 3))
