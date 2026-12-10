import copy
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.prepare_lm001 import source
from sdr_mamba.lm001 import WindowSSDMixer
from sdr_mamba.lm004 import Budget, FrozenDepth, bootstrap_mae, matched_points, transitions


REFERENCE = os.getenv("LM004_REFERENCE")
A2_SHA = "6471f222dbe1480ff7fca1ef0291215f2498d32f"
A5_SHA = "4a0f7b023e314af8ac6fe3c8ea0390d3428dee63"


@pytest.mark.skipif(REFERENCE is None, reason="requires existing local pinned reference objects")
@pytest.mark.parametrize("revision", [A2_SHA, A5_SHA])
def test_pinned_models_are_frozen(revision):
    with source(Path(REFERENCE), revision):
        from loopcrowd.ema import ParameterEMA
        from loopcrowd.model import LoopCrowd

        model = LoopCrowd("shared_2", pretrained=False).eval()
        if revision == A5_SHA:
            model.blocks[0].attn = WindowSSDMixer(192, 8, 224, 16, 32)
        other = copy.deepcopy(model)
        ema = ParameterEMA(model, .99)
        ema_before = {key: value.clone() for key, value in ema.shadow.items()}
        state = {key: value.clone() for key, value in model.state_dict().items()}
        sample = torch.rand(1, 3, 32, 48)
        rng = torch.get_rng_state().clone()
        np_rng = np.random.get_state()
        with torch.inference_mode():
            for depth in (1, 2, 4, 8):
                calls = []
                hook = model.blocks[0].register_forward_hook(lambda module, *_: calls.append(id(module)))
                wrapper = FrozenDepth(model, depth, [(48, 32)])
                actual = wrapper(sample)
                hook.remove()
                assert calls == [id(model.blocks[0])] * depth
                if depth <= 2:
                    expected = other.forward_stages(sample)["final"] if depth == 2 else other(sample, loop_count=1)
                    for key in actual:
                        torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
                if depth == 8:
                    assert len(wrapper.stats) == 8
            with pytest.raises(ValueError, match="inside"):
                model(sample, loop_count=4)
        assert torch.equal(rng, torch.get_rng_state())
        after_np = np.random.get_state()
        np.testing.assert_array_equal(np_rng[1], after_np[1])
        assert np_rng[2:] == after_np[2:]
        for key, value in model.state_dict().items():
            assert torch.equal(value, state[key])
        for key, value in ema.shadow.items():
            assert torch.equal(value, ema_before[key])
        assert all(left is not right for left, right in zip(model.parameters(), other.parameters()))


@pytest.mark.skipif(REFERENCE is None, reason="requires existing local pinned matcher")
def test_historical_score_tie_and_match_boundary():
    with source(Path(REFERENCE), A2_SHA):
        from loopcrowd.inference import TilePredictions
        from loopcrowd.metrics import image_matches, point_spacing

        gt = np.array([[0., 0.], [10., 0.]])
        rows = np.array([[5., 0., .9], [1., 0., .8], [0., 0., .8], [10., 0., .30],
                         [10., 0., .95]])
        pred = TilePredictions(rows, np.zeros(5), np.array([1, 1, 1, 1, 0], dtype=bool), [])
        count, hits = matched_points(gt, pred, image_matches, point_spacing)
        assert count == 3
        assert hits == {0: (1., .1)}


def test_transitions_and_paired_resampling():
    row = transitions({0: (1, .1), 1: (2, .2)}, {1: (1, .1), 2: (2, .2), 3: (1, .1)}, 5)
    assert (row["recovered"], row["lost"], row["persistent_hit"], row["persistent_miss"]) == (2, 1, 1, 1)
    assert row["pixel_after_mean"] == 1
    before, after = [5, 7, 10], [4, 4, 15]
    mean, lower, upper = bootstrap_mae(before, after, seed=4, repeats=1)
    rng = np.random.default_rng(4)
    indices = rng.integers(3, size=3)
    assert len(set(indices)) < len(indices)
    assert mean == 1 / 3
    assert lower == upper == np.array([-1, -3, 5])[indices].mean()


def test_image_and_postphase_limits():
    time = iter([0., 1., 1., 2., 2., 8.])
    records = []
    budget = Budget(lambda: None, lambda: 0, records.append, clock=lambda: next(time), seconds=5, images=3)
    with budget.image():
        pass
    with budget.image():
        pass
    with pytest.raises(RuntimeError, match="limit"):
        with budget.image():
            pass
    assert budget.used == 3 and records[-1]["cumulative"] == 8
    with pytest.raises(RuntimeError, match="limit"):
        with budget.image():
            pytest.fail("blocked phase must never begin")
    with pytest.raises(RuntimeError, match="limit"):
        with Budget(lambda: None, lambda: 7 * 2**30, records.append).image():
            pytest.fail("over-memory phase must never begin")
