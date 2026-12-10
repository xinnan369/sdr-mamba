"""Frozen depth inference and paired correction measurements."""

from contextlib import contextmanager
from time import perf_counter

import numpy as np
import torch
from torch import nn


DEPTHS = (1, 2, 4, 8)


class FrozenDepth(nn.Module):
    """Reuse the same shared block and decoder without editing the model depth."""

    def __init__(self, model, depth, tile_sizes=()):
        super().__init__()
        if (model.training or model.loops != 2 or not model.shared or len(model.blocks) != 1
                or model.shifted or model.embedding is not None or model.loop_gains() is not None
                or depth not in DEPTHS):
            raise ValueError("Expected the fixed, shared, ungated eval model")
        self.model = model
        self.depth = depth
        self.stride = model.stride
        self.sizes = iter(tile_sizes)
        self.stats = []

    @torch.inference_mode()
    def forward(self, images):
        p2 = self.model.p2(images)
        tokens = self.model.project(self.model.p3(p2)).permute(0, 2, 3, 1)
        size = next(self.sizes, None) if self.depth == 8 else None
        for _ in range(self.depth):
            previous = tokens
            tokens = self.model.blocks[0](tokens, 0)
            if size is not None:
                width, height = size
                current = tokens[:, :(height + 7) // 8, :(width + 7) // 8].float()
                before = previous[:, :(height + 7) // 8, :(width + 7) // 8].float()
                self.stats.append(torch.stack((current.square().sum(), (current - before).square().sum(),
                                               current.new_tensor(current.numel()))))
        return self.model._decode(p2, tokens)


def compare_predictions(left, right):
    return [key for key in ("candidates", "owned", "tile_ids")
            if not np.array_equal(getattr(left, key), getattr(right, key))]


def matched_points(points, predictions, matcher, spacing):
    active = predictions.count_candidates()
    active = active[active[:, 2] > .30]
    ranked, matches = matcher(points, active, (.50,))
    valid = matches[0] >= 0
    ids = matches[0, valid]
    distance = np.linalg.norm(active[ranked[valid], :2] - points[ids], axis=1)
    if len(ids) != len(set(ids.tolist())):
        raise ValueError("Matcher emitted duplicate ground-truth IDs")
    return len(active), dict(zip(ids.tolist(), zip(distance.tolist(), (distance / spacing(points)[ids]).tolist())))


def transitions(before, after, gt):
    lost, gained = sorted(before.keys() - after.keys()), sorted(after.keys() - before.keys())
    common = sorted(before.keys() & after.keys())
    result = {"recovered": len(gained), "lost": len(lost), "persistent_hit": len(common),
              "persistent_miss": gt - len(gained) - len(lost) - len(common)}
    if result["persistent_miss"] < 0 or len(gained) - len(lost) != len(after) - len(before):
        raise ValueError("GT transition ledger is inconsistent")
    for axis, name in enumerate(("pixel", "normalized")):
        result[f"{name}_before_mean"] = float(np.mean([before[k][axis] for k in common])) if common else None
        result[f"{name}_after_mean"] = float(np.mean([after[k][axis] for k in common])) if common else None
    return result


def bootstrap_mae(before, after, *, seed=17004, repeats=10000):
    before, after = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    if before.shape != after.shape or before.ndim != 1 or not before.size:
        raise ValueError("Bootstrap requires aligned paired images")
    difference = after - before
    rng = np.random.default_rng(seed)
    sampled = difference[rng.integers(difference.size, size=(repeats, difference.size))]
    return float(difference.mean()), *map(float, np.percentile(sampled.mean(axis=1), (2.5, 97.5)))


class Budget:
    def __init__(self, synchronize, reserved, save, *, clock=perf_counter, seconds=1800, gib=6, images=1440):
        self.sync, self.reserved, self.save, self.clock = synchronize, reserved, save, clock
        self.limit, self.memory, self.images = seconds, gib * 2**30, images
        self.used, self.elapsed, self.peak = 0, 0., 0

    def check(self, next_image=False):
        self.peak = max(self.peak, self.reserved())
        if self.elapsed >= self.limit or self.peak > self.memory or self.used + int(next_image) > self.images:
            raise RuntimeError("GPU resource limit reached")

    @contextmanager
    def image(self, **fields):
        self.sync()
        self.check(next_image=True)
        start = self.clock()
        self.used += 1
        completed = False
        try:
            yield
            completed = True
        finally:
            try:
                self.sync()
            finally:
                seconds = self.clock() - start
                self.elapsed += seconds
                peak = self.reserved()
                self.peak = max(self.peak, peak)
                self.save(fields | {"image_units": self.used, "seconds": seconds, "cumulative": self.elapsed,
                                    "peak_reserved_bytes": peak, "completed": completed})
        self.check()
