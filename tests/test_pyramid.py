"""`downscaled()`'s cache: one pyramid per view, and never another view's.

It was a module dict keyed by `id(view)` that kept the downscaled view but not
the source. Once a scene was freed, a new scene's view could be allocated at
the old address and be handed the old view's image, K and pose. Two miniature
Blender scenes loaded in turn, 20 times in one process, got 17 to 26 of 80
lookups wrong this way. It can hit any process that loads more than one scene
with downscaling on: a test suite that trains twice, a notebook, an in-process
sweep.
"""
from __future__ import annotations

import gc
import weakref

import torch

from metal_gauss.dataset import View, downscaled


def _parts(seed):
    """A view's fields, built before the view so building it allocates nothing else."""
    g = torch.Generator().manual_seed(seed)
    img = torch.randint(0, 256, (8, 8, 3), generator=g, dtype=torch.uint8)
    K = torch.tensor([[10.0, 0.0, 4.0], [0.0, 10.0, 4.0], [0.0, 0.0, 1.0]])
    vm = torch.eye(4)
    vm[0, 3] = float(seed)
    return f"v{seed}", img, K, vm


def test_a_view_at_a_freed_views_address_gets_its_own_pyramid():
    reused = 0
    for _ in range(20):
        a = View(*_parts(1))
        downscaled(a, 2)
        b_parts = _parts(2)
        addr = id(a)
        del a
        b = View(*b_parts)        # CPython hands the freed block straight back
        if id(b) != addr:
            continue
        reused += 1
        d = downscaled(b, 2)
        assert d.name == b.name and d.viewmat is b.viewmat, \
            "got the freed view's downscaled view"
        block_means = b.image.float().reshape(4, 2, 4, 2, 3).mean((1, 3))
        assert torch.equal(d.image, block_means.round().to(torch.uint8))
    assert reused, "no address was reused, so this test checked nothing"


def test_a_freed_views_pyramid_is_freed_with_it():
    v = View(*_parts(3))
    small = weakref.ref(downscaled(v, 2))
    assert small() is not None
    del v
    gc.collect()
    assert small() is None, "the cache kept a downscaled view whose source is gone"


def test_a_live_view_is_downscaled_once_per_factor():
    v = View(*_parts(4))
    assert downscaled(v, 2) is downscaled(v, 2)
    assert downscaled(v, 4) is downscaled(v, 4)
    assert downscaled(v, 2) is not downscaled(v, 4)
    assert downscaled(v, 2).image.shape == (4, 4, 3)
    assert downscaled(v, 1) is v
