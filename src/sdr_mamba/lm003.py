"""CPU-testable parameter, error and line adapters for the LM-003 protocol."""

from itertools import product

import torch


WIDTH, INNER, HEAD_WIDTH, STATE, CONV_WIDTH = 32, 64, 16, 16, 4
MAPPING = {
    "in_proj.weight": "in_proj.weight",
    "conv1d.weight": "conv1d.weight",
    "conv1d.bias": "conv1d.bias",
    "dt_bias": "dt_bias",
    "a_log": "A_log",
    "d": "D",
    "norm_weight": "norm.weight",
    "out_proj.weight": "out_proj.weight",
}
TOLERANCES = {
    "fp32": {"output": (5e-4, 2e-3, 1e-6), "gradient": (1e-3, 5e-3, 1e-6)},
    "bf16": {"output": (6e-2, 7e-2, 1e-4), "gradient": (1.2e-1, 1.2e-1, 1e-4)},
}


def cases():
    return product(("fp32", "bf16"), ("fused", "non_fused"), (42, 123),
                   (1, 3, 8, 11), (1, 2), (False, True), (False, True))


def official_tensors(reference, d_per_channel):
    if set(reference) != set(MAPPING):
        raise ValueError("Unexpected reference parameter names")
    result = {target: reference[source] for source, target in MAPPING.items()}
    expected_d = (INNER // HEAD_WIDTH, HEAD_WIDTH if d_per_channel else 1)
    if result["D"].shape != expected_d:
        raise ValueError("Invalid reference D shape")
    result["D"] = result["D"].reshape(-1)
    return result


def load_official(backend, reference, d_per_channel):
    mapped = official_tensors(reference.state_dict(), d_per_channel)
    destination = backend.state_dict()
    if set(destination) != set(mapped):
        raise ValueError("Unexpected official parameter names")
    for name, tensor in mapped.items():
        if destination[name].shape != tensor.shape or destination[name].dtype != tensor.dtype:
            raise ValueError(f"Official parameter shape/dtype mismatch: {name}")
    backend.load_state_dict(mapped, strict=True)


def measure(expected, actual, tolerance):
    atol, max_relative_l2, near_zero_rms = tolerance
    if expected is None or actual is None:
        return {"status": "FAIL", "reason": "missing_gradient"}
    if expected.shape != actual.shape or expected.shape.numel() == 0:
        return {"status": "FAIL", "reason": "shape_mismatch"}
    expected, actual = expected.detach().double(), actual.detach().double()
    if not (expected.isfinite().all() and actual.isfinite().all()):
        return {"status": "FAIL", "reason": "nonfinite"}
    error = (actual - expected).abs()
    ref_rms = expected.square().mean().sqrt().item()
    actual_rms = actual.square().mean().sqrt().item()
    max_abs = error.max().item()
    if ref_rms <= near_zero_rms:
        # Relative error is uninterpretable near zero. Bound the candidate
        # energy separately so large tensors cannot pass on max-abs alone.
        rms_limit = 2 * near_zero_rms
        return {"status": "PASS_NEAR_ZERO" if max_abs <= atol and actual_rms <= rms_limit else "FAIL",
                "max_abs": max_abs, "relative_l2": None, "reference_rms": ref_rms, "actual_rms": actual_rms}
    relative_l2 = error.square().mean().sqrt().item() / ref_rms
    return {"status": "PASS" if max_abs <= atol and relative_l2 <= max_relative_l2 else "FAIL",
            "max_abs": max_abs, "relative_l2": relative_l2, "reference_rms": ref_rms, "actual_rms": actual_rms}


def compare(reference_output, official_output, reference_gradients, official_gradients, dtype, d_per_channel):
    reference_params = {name: reference_gradients[name] for name in MAPPING}
    if reference_params["d"] is None:
        mapped = {target: reference_params[source] for source, target in MAPPING.items()}
    else:
        mapped = official_tensors(reference_params, d_per_channel)
    mapped["input"] = reference_gradients["input"]
    return {"output": measure(reference_output, official_output, TOLERANCES[dtype]["output"])} | {
        name: measure(expected, official_gradients[name], TOLERANCES[dtype]["gradient"])
        for name, expected in mapped.items()
    }


def window_lines(height, width, window=8):
    """Yield (tile, direction, coordinates) for unpadded rectangular tiles."""
    for top in range(0, height, window):
        rows = range(top, min(top + window, height))
        for left in range(0, width, window):
            cols = range(left, min(left + window, width))
            tile = top // window, left // window
            for row in rows:
                line = tuple((row, col) for col in cols)
                yield tile, "east", line
                yield tile, "west", line[::-1]
            for col in cols:
                line = tuple((row, col) for row in rows)
                yield tile, "south", line
                yield tile, "north", line[::-1]


def axial_buckets(features, valid, line_forward, window=8):
    """Compare contiguous lines via actual-length buckets; reject interior gaps."""
    batch, height, width, _ = features.shape
    buckets = {}
    mask = valid.detach().cpu().tolist()
    for index in range(batch):
        for _, _, coords in window_lines(height, width, window):
            positions = [i for i, (r, c) in enumerate(coords) if mask[index][r][c]]
            if not positions:
                continue
            start, stop = positions[0], positions[-1] + 1
            if len(positions) != stop - start:
                raise ValueError("Interior mask gaps require an explicit masked low-level oracle")
            for_line = tuple((index, row, col) for row, col in coords[start:stop])
            buckets.setdefault(len(for_line), []).append(for_line)

    result = torch.zeros_like(features)
    for coords in buckets.values():
        indices = torch.tensor(coords, device=features.device)
        b, r, c = indices.unbind(-1)
        values = line_forward(features[b, r, c]).to(result.dtype)
        result = result.index_put((b.flatten(), r.flatten(), c.flatten()), values.flatten(0, 1), accumulate=True)
    return result / 4
