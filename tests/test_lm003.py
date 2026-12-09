import pytest
import torch
from torch import nn

from sdr_mamba.lm002 import AxialMamba2Reference
from sdr_mamba.lm003 import axial_buckets, cases, compare, load_official, measure, official_tensors, window_lines


class ShapeOnlyBackend(nn.Module):
    """Offline recipient with independent v2.2.4 tensor shapes."""

    def __init__(self, groups, d_per_channel):
        super().__init__()
        channels = 64 + 2 * groups * 16
        self.in_proj = nn.Linear(32, 64 + channels + 4, bias=False)
        self.conv1d = nn.Conv1d(channels, channels, 4, groups=channels)
        self.dt_bias = nn.Parameter(torch.zeros(4))
        self.A_log = nn.Parameter(torch.zeros(4))
        self.D = nn.Parameter(torch.zeros(64 if d_per_channel else 4))
        self.norm = nn.Module()
        self.norm.weight = nn.Parameter(torch.zeros(64))
        self.out_proj = nn.Linear(64, 32, bias=False)


@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize("d_per_channel", [False, True])
def test_weight_mapping_and_d_layout(groups, d_per_channel):
    reference = AxialMamba2Reference(32, inner=64, head_width=16, state=16, groups=groups,
                                     d_per_channel=d_per_channel)
    target = ShapeOnlyBackend(groups, d_per_channel)
    with torch.no_grad():
        for index, parameter in enumerate(reference.parameters()):
            parameter.copy_(torch.arange(parameter.numel()).reshape_as(parameter) + 100 * index)
    load_official(target, reference, d_per_channel)
    torch.testing.assert_close(target.A_log, reference.a_log)
    torch.testing.assert_close(target.D, reference.d.flatten())
    torch.testing.assert_close(target.norm.weight, reference.norm_weight)
    torch.testing.assert_close(target.conv1d.weight, reference.conv1d.weight)
    torch.testing.assert_close(target.conv1d.bias, reference.conv1d.bias)
    torch.testing.assert_close(target.in_proj.weight, reference.in_proj.weight)
    torch.testing.assert_close(target.out_proj.weight, reference.out_proj.weight)
    torch.testing.assert_close(target.dt_bias, reference.dt_bias)
    with pytest.raises(ValueError, match="dtype mismatch"):
        load_official(target.double(), reference, d_per_channel)


def test_metrics_distinguish_failure_modes():
    tolerance = (0.1, .03, 1e-5)
    signal = torch.ones(16)
    assert measure(signal, signal + .01, tolerance)["status"] == "PASS"
    assert measure(signal, signal + .06, tolerance)["status"] == "FAIL"
    values = torch.full((16,), 100.0)
    assert measure(values, values + .11, tolerance)["status"] == "FAIL"
    zero = torch.zeros(16)
    assert measure(zero, zero, tolerance)["status"] == "PASS_NEAR_ZERO"
    assert measure(zero, zero + .005, tolerance)["status"] == "FAIL"
    assert measure(signal, None, tolerance)["reason"] == "missing_gradient"
    assert measure(signal, signal[:, None], tolerance)["reason"] == "shape_mismatch"
    assert measure(signal, signal * float("inf"), tolerance)["reason"] == "nonfinite"


def test_every_gradient_and_input_detects_single_tensor_error():
    reference = AxialMamba2Reference(32, inner=64, head_width=16, state=16, d_per_channel=True)
    gradients = {name: torch.ones_like(value) for name, value in reference.named_parameters()}
    mapped = official_tensors(gradients, True)
    gradients["input"] = mapped["input"] = torch.ones(2, 3, 32)
    probe = torch.ones_like(gradients["input"])
    measurements = compare(probe, probe, gradients, mapped, "fp32", True)
    assert len(measurements) == 10 and all(item["status"] == "PASS" for item in measurements.values())
    for key, tensor in mapped.items():
        edited = mapped | {key: tensor + .1}
        measured = compare(probe, probe, gradients, edited, "fp32", True)
        assert [name for name, item in measured.items() if item["status"] == "FAIL"] == [key]
    assert compare(probe, probe, gradients | {"d": None}, mapped, "fp32", True)["D"]["status"] == "FAIL"


def test_matrix():
    matrix = list(cases())
    assert len(set(matrix)) == len(matrix) == 256
    assert {case[3] for case in matrix} == {1, 3, 8, 11}


def test_direction_order_edge_tiles_and_mask_rejection():
    lines = list(window_lines(9, 11))
    assert lines[0] == ((0, 0), "east", tuple((0, col) for col in range(8)))
    assert lines[1] == ((0, 0), "west", lines[0][2][::-1])
    assert lines[16] == ((0, 0), "south", tuple((row, 0) for row in range(8)))
    assert lines[17] == ((0, 0), "north", lines[16][2][::-1])
    assert ((1, 1), "east", ((8, 8), (8, 9), (8, 10))) in lines
    data = torch.arange(99.0).reshape(1, 9, 11, 1)
    valid = torch.ones_like(data[..., 0], dtype=torch.bool)
    torch.testing.assert_close(axial_buckets(data, valid, lambda x: x), data)
    valid[0, 1, 2] = False
    with pytest.raises(ValueError, match="Interior mask"):
        axial_buckets(data, valid, lambda x: x)


def test_cropped_buckets_match_padded_axial_reference_forward_and_backward():
    torch.manual_seed(91)
    model = AxialMamba2Reference(4, inner=16, head_width=4, state=3, groups=2).double()
    data = torch.randn(2, 9, 13, 4, dtype=torch.float64, requires_grad=True)
    valid = torch.ones(2, 9, 13, dtype=torch.bool)
    valid[1, :2] = valid[1, :, 12] = False

    def line_forward(lines):
        return model.forward_lines(lines, torch.ones_like(lines[..., 0], dtype=torch.bool))

    packed = axial_buckets(data, valid, line_forward)
    padded = model(data, valid)
    torch.testing.assert_close(packed, padded)
    tensors = (data, *model.parameters())
    grad_packed = torch.autograd.grad(packed.square().sum(), tensors)
    grad_padded = torch.autograd.grad(padded.square().sum(), tensors)
    for left, right in zip(grad_packed, grad_padded):
        torch.testing.assert_close(left, right, atol=1e-9, rtol=1e-8)
