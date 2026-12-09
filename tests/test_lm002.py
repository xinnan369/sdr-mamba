import copy

import pytest
import torch
from torch.nn import functional as F

from sdr_mamba.lm002 import AxialMamba2Reference


def stepwise(block, lines, valid):
    """Independent causal convolution and one-token SSD state update."""
    inputs = lines.masked_fill(~valid[..., None], 0)
    projected = F.linear(inputs, block.in_proj.weight)
    conv_size = block.inner + 2 * block.groups * block.state
    z, conv, clocks = projected.split([block.inner, conv_size, block.heads], dim=-1)
    length = lines.size(1)
    state = lines.new_zeros((lines.size(0), block.heads, block.head_width, block.state))
    outputs = []
    for t in range(length):
        convolved = block.conv1d.bias
        for lag in range(min(t + 1, block.conv_width)):
            convolved = convolved + conv[:, t - lag] * block.conv1d.weight[:, 0, -1 - lag]
        x, b, c = F.silu(convolved).split([block.inner, block.bc_width, block.bc_width], dim=-1)
        x = x.reshape(-1, block.heads, block.head_width)
        group = torch.arange(block.heads) // (block.heads // block.groups)
        b = b.reshape(-1, block.groups, block.state)[:, group]
        c = c.reshape(-1, block.groups, block.state)[:, group]
        dt = F.softplus(clocks[:, t] + block.dt_bias)
        decay = torch.exp(-dt * torch.exp(block.a_log))
        next_state = decay[..., None, None] * state + (dt[..., None] * x)[..., None] * b[..., None, :]
        state = torch.where(valid[:, t, None, None, None], next_state, state)
        y = (torch.einsum("bhpn,bhn->bhp", state, c) + x * block.d).flatten(1)
        gate = F.silu(z[:, t])
        if not block.norm_before_gate:
            y = y * gate
        y = torch.cat([
            values / (values.square().mean(1, keepdim=True) + 1e-5).sqrt()
            for values in y.chunk(block.groups, dim=1)
        ], dim=1) * block.norm_weight
        if block.norm_before_gate:
            y = y * gate
        outputs.append(F.linear(y, block.out_proj.weight).masked_fill(~valid[:, t, None], 0))
    return torch.stack(outputs, dim=1)


@pytest.mark.parametrize("length,groups,conv_width", [(1, 1, 1), (3, 2, 4), (8, 4, 4), (11, 2, 3)])
@pytest.mark.parametrize("norm_before_gate", [False, True])
def test_fp64_stepwise_output_and_gradients(length, groups, conv_width, norm_before_gate):
    torch.manual_seed(171)
    actual = AxialMamba2Reference(
        5, inner=12, head_width=3, state=2, groups=groups, conv_width=conv_width,
        norm_before_gate=norm_before_gate, d_per_channel=norm_before_gate,
    ).double()
    oracle = copy.deepcopy(actual)
    lines = torch.randn(4, length, 5, dtype=torch.float64, requires_grad=True)
    independent = lines.detach().clone().requires_grad_()
    indices = torch.arange(length)
    valid = torch.stack((indices >= 0, indices % 3 != 1, indices < length // 2, indices < 0))
    found = actual.forward_lines(lines, valid)
    expected = stepwise(oracle, independent, valid)
    torch.testing.assert_close(found, expected, atol=1e-12, rtol=1e-11)
    probe = torch.randn_like(found)
    received = torch.autograd.grad(found, (lines, *actual.parameters()), probe)
    target = torch.autograd.grad(expected, (independent, *oracle.parameters()), probe)
    for left, right in zip(received, target):
        torch.testing.assert_close(left, right, atol=1e-11, rtol=1e-10)
    assert received[0][~valid].count_nonzero() == 0


def test_causal_padding_and_direction():
    torch.manual_seed(317)
    model = AxialMamba2Reference(3, inner=8, head_width=2, state=2).double()
    lines = torch.randn(2, 8, 3, dtype=torch.float64)
    valid = torch.ones(2, 8, dtype=torch.bool)
    baseline = model.forward_lines(lines, valid)
    altered = lines.clone()
    altered[:, 4:] += 100
    torch.testing.assert_close(model.forward_lines(altered, valid)[:, :4], baseline[:, :4])
    torch.testing.assert_close(
        model.forward_lines(lines.flip(1), valid.flip(1)).flip(1),
        stepwise(model, lines.flip(1), valid.flip(1)).flip(1),
    )
    prefix = torch.cat((torch.full_like(lines[:, :2], float("nan")), lines), dim=1)
    mask = F.pad(valid, (2, 0))
    torch.testing.assert_close(model.forward_lines(prefix, mask)[:, 2:], baseline)


def test_non_square_packing_transpose_windows_and_padding_poison():
    torch.manual_seed(31)
    model = AxialMamba2Reference(3, inner=8, head_width=2, state=2, groups=2).double()
    features = torch.randn(2, 9, 18, 3, dtype=torch.float64, requires_grad=True)
    valid = torch.ones(2, 9, 18, dtype=torch.bool)
    valid[0, 1] = False
    valid[1, :, 16:] = False
    valid[:, 5, 4] = False
    out = model(features, valid)
    torch.testing.assert_close(out, model(features.transpose(1, 2), valid.transpose(1, 2)).transpose(1, 2))
    poison = features.detach().clone()
    poison[~valid] = float("nan")
    torch.testing.assert_close(model(poison, valid), out)
    poison[:, 8:] += 500
    poison[:, :, 8:] += 500
    torch.testing.assert_close(model(poison, valid)[:, :8, :8], out[:, :8, :8])
    torch.testing.assert_close(model(features[:, :8, :8], valid[:, :8, :8]), out[:, :8, :8])
    assert out[~valid].count_nonzero() == 0
    grad, = torch.autograd.grad(out[:, :8, :8].square().sum(), features)
    assert grad[:, 8:].count_nonzero() == grad[:, :, 8:].count_nonzero() == grad[~valid].count_nonzero() == 0


def test_actual_reachability_at_one_and_two_calls():
    torch.manual_seed(314)
    model = AxialMamba2Reference(3, inner=8, head_width=4, state=2).double()
    features = torch.randn(1, 8, 8, 3, dtype=torch.float64, requires_grad=True)
    first = model(features)
    second = model(first)
    first_grad, = torch.autograd.grad(first[0, 2, 5, 0], features, retain_graph=True)
    second_grad, = torch.autograd.grad(second[0, 2, 5, 0], features)
    axis = torch.zeros(8, 8, dtype=torch.bool)
    axis[2, :] = axis[:, 5] = True
    assert torch.equal(first_grad[0].ne(0).any(-1), axis)
    assert second_grad[0].ne(0).any(-1).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_finite_cpu_forward_backward(dtype):
    torch.manual_seed(12)
    model = AxialMamba2Reference(5, inner=16, head_width=4, state=3, groups=2)
    features = torch.randn(1, 7, 9, 5, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        output = model(features)
    assert output.dtype == dtype and torch.isfinite(output).all()
    gradients = torch.autograd.grad(output.float().square().mean(), (features, *model.parameters()))
    assert all(tensor.isfinite().all() for tensor in gradients)


def test_parameter_count_identity_initialization_and_shared_gradient():
    torch.manual_seed(891)
    shared = AxialMamba2Reference(5, inner=16, head_width=4, state=3, groups=2).double()
    first = copy.deepcopy(shared)
    second = AxialMamba2Reference(5, inner=16, head_width=4, state=3, groups=2).double()
    assert not torch.equal(second.in_proj.weight, shared.in_proj.weight)
    independent = torch.nn.Sequential(first, second)
    reused = torch.nn.Sequential(shared, shared)
    conv_channels, heads = 16 + 2 * 2 * 3, 4
    expected = 5 * (16 + conv_channels + heads) + conv_channels * (4 + 1) + 3 * heads + 16 + 16 * 5
    assert len(list(reused.parameters())) == len(list(shared.parameters()))
    assert len(list(independent.parameters())) == 2 * len(list(shared.parameters()))
    assert sum(param.numel() for param in reused.parameters()) == expected
    assert sum(param.numel() for param in independent.parameters()) == 2 * expected
    # Align the second initialization only for the gradient decomposition.
    second.load_state_dict(shared.state_dict())
    for left, middle, right in zip(reused.parameters(), first.parameters(), second.parameters()):
        torch.testing.assert_close(left, middle)
        torch.testing.assert_close(left, right)
        assert len({param.data_ptr() for param in (left, middle, right)}) == 3
    inputs = torch.randn(1, 8, 8, 5, dtype=torch.float64)
    output = reused(inputs)
    other = independent(inputs)
    torch.testing.assert_close(output, other)
    gradients = torch.autograd.grad(output.square().mean(), shared.parameters())
    split = torch.autograd.grad(other.square().mean(), independent.parameters())
    stride = len(gradients)
    for total, term1, term2 in zip(gradients, split[:stride], split[stride:]):
        torch.testing.assert_close(total, term1 + term2)
        assert term1.count_nonzero() and term2.count_nonzero()
