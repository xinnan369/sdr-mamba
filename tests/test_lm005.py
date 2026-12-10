import os
from pathlib import Path

import pytest
import torch

from scripts.prepare_lm001 import source
from scripts.run_lm005 import slope
from sdr_mamba.lm001 import WindowSSDMixer
from sdr_mamba.lm005 import ControlledStep, WindowGain


REF = os.getenv("LM005_REFERENCE")
PIN = "4a0f7b023e314af8ac6fe3c8ea0390d3428dee63"


@pytest.mark.skipif(not REF, reason="requires a pinned local source object")
@pytest.mark.parametrize("axial", [False, True])
def test_exact_unity_and_shared_bounded_branches(axial):
    with source(Path(REF), PIN):
        from loopcrowd.model import WindowBlock, window_partition, window_reverse

        torch.manual_seed(42)
        block = WindowBlock(width=12, heads=3).double()
        if axial:
            block.attn = WindowSSDMixer(12, 8, 16, 4, 3).double()
        x = torch.randn(2, 5, 9, 12, dtype=torch.double, requires_grad=True)
        for mode in ("original", "fixed", "layerscale"):
            unity = ControlledStep(block, window_partition, window_reverse, mode=mode, width=12, fixed=1).double()
            torch.testing.assert_close(unity(x), block(x), atol=0, rtol=0)
        fixed = ControlledStep(block, window_partition, window_reverse, mode="fixed", width=12, fixed=.5).double()
        scaled = ControlledStep(block, window_partition, window_reverse, mode="layerscale", width=12, fixed=.5).double()
        torch.testing.assert_close(fixed(x), scaled(x), atol=0, rtol=0)
        adaptive = ControlledStep(block, window_partition, window_reverse, mode="scbrd", width=12).double()
        valid = torch.ones(x.shape[:-1], dtype=torch.bool)
        valid[0, :, 8] = False
        valid[1, 2, 3] = False
        poisoned = x.detach().masked_fill(~valid[..., None], float("nan"))
        clean = adaptive.components(x, valid)
        torch.testing.assert_close(clean.state, adaptive(poisoned, valid))
        assert clean.state[~valid].count_nonzero() == 0
        gains = clean.mixer_gain, clean.ffn_gain
        assert all(torch.all((g >= 0) & (g <= 1)) and g.shape == (3, 1) for g in gains)
        assert len({id(param) for param in adaptive.controls.parameters()}) == 4
        output = adaptive(adaptive(x, valid), valid)
        grads = torch.autograd.grad(output.square().mean(), (x, *adaptive.controls.parameters()))
        assert all(g.isfinite().all() and g.count_nonzero() for g in grads)
        assert grads[0][~valid].count_nonzero() == 0
        assert slope(adaptive, x.detach(), valid, torch.ones_like(x)) > 0


def test_gain_excludes_padding_and_disables_empty_windows():
    gate = WindowGain().double()
    x = torch.tensor([[[1., 2.], [3., 4.]], [[0., 0.], [0., 0.]]], dtype=torch.double)
    padding = torch.tensor([[False, True], [True, True]])
    expected = gate(x, x * .5, padding)
    poisoned = x.masked_fill(padding[..., None], float("nan"))
    torch.testing.assert_close(gate(poisoned, poisoned * .5, padding), expected)
    assert expected[1].item() == 0
    assert 0 < expected[0] < 1
