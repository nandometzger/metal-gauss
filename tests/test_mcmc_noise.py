"""MCMC's exploration noise, fused into one Metal kernel (#64).

`add_noise` runs every training step. In torch it is about 15 kernels over the
active splats; fused it is one pass that reads opacity, scale, rotation and
the noise draw and moves the means in place. The draw itself stays torch's,
so a seeded run draws the same numbers either way. What the fused arithmetic
cannot match is torch's rounding order, so the means are compared with a
tolerance set against the size of the step itself, and everything the noise
must not touch is compared exactly.
"""

from __future__ import annotations

import pytest
import torch

from metal_gauss.mcmc import _add_noise_torch, add_noise

mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")

N = 5000


def _params(device, seed=0):
    g = torch.Generator().manual_seed(seed)
    quats = torch.randn(N, 4, generator=g)
    quats[:7] *= 1e-7                    # unnormalised, some nearly zero, as stored
    p = dict(
        means=torch.randn(N, 3, generator=g),
        quats=quats,
        log_scales=torch.log(torch.rand(N, 3, generator=g) * 0.1 + 1e-3),
        # opacities on both sides of the 0.005 gate, so the sigmoid gate is
        # exercised across its whole range rather than saturated
        logit_opac=torch.logit(torch.rand(N, generator=g) * 0.02 + 1e-4),
    )
    return {k: v.to(device) for k, v in p.items()}


def _run(fn, p, seed, **kw):
    torch.manual_seed(seed)
    fn(p, 1e-3, 4e4, **kw)
    if p["means"].device.type == "mps":
        torch.mps.synchronize()
    return p


@mps
@pytest.mark.parametrize("active", [N, 3001])
def test_the_fused_kernel_moves_the_means_as_torch_does(active):
    before = _params("mps")
    ref = _run(_add_noise_torch, {k: v.clone() for k, v in before.items()}, 7, active=active)
    got = _run(add_noise, {k: v.clone() for k, v in before.items()}, 7, active=active)

    step_ref = (ref["means"] - before["means"])[:active]
    step_got = (got["means"] - before["means"])[:active]
    assert float(step_ref.abs().max()) > 1e-3, "the noise moved nothing; the test is vacuous"
    # float32 rounding of a different operation order, relative to the step
    err = float((step_got - step_ref).abs().max())
    assert err <= 1e-5 * float(step_ref.abs().max()) + 1e-7, f"max error {err:.3e}"


@mps
def test_rows_past_active_and_other_parameters_are_untouched():
    before = _params("mps")
    got = _run(add_noise, {k: v.clone() for k, v in before.items()}, 7, active=3001)

    assert torch.equal(got["means"][3001:], before["means"][3001:])
    for k in ("quats", "log_scales", "logit_opac"):
        assert torch.equal(got[k], before[k]), k


@mps
def test_it_draws_what_torch_draws():
    """Same seed, same numbers: the random stream after the call is torch's too."""
    a = _params("mps")
    _run(_add_noise_torch, a, 11)
    after_ref = torch.randn(4, device="mps")
    b = _params("mps")
    _run(add_noise, b, 11)
    after_got = torch.randn(4, device="mps")

    assert torch.equal(after_ref, after_got)


def test_cpu_tensors_take_the_torch_path():
    before = _params("cpu")
    ref = _run(_add_noise_torch, {k: v.clone() for k, v in before.items()}, 3)
    got = _run(add_noise, {k: v.clone() for k, v in before.items()}, 3)

    assert torch.equal(got["means"], ref["means"])
