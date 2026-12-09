"""CPU reference for an unsharded, full-SSM Mamba-2 block in axial windows."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class AxialMamba2Reference(nn.Module):
    """Apply one shared line block in four directions on fixed 8×8 windows.

    Maps use [batch, height, width, channels] and masks use True for valid.
    A masked position consumes a convolution slot, with projected value zero,
    and leaves the SSD state unchanged. Each directed line starts from zero.
    """

    window = 8
    eps = 1e-5

    def __init__(
        self, width, *, inner, head_width, state, groups=1, conv_width=4,
        d_per_channel=False, norm_before_gate=False,
    ):
        super().__init__()
        if min(width, inner, head_width, state, groups, conv_width) < 1:
            raise ValueError("Block dimensions must be positive")
        if inner % (head_width * groups):
            raise ValueError("Each B/C group must contain the same number of whole heads")
        self.width = width
        self.inner = inner
        self.head_width = head_width
        self.heads = inner // head_width
        self.state = state
        self.groups = groups
        self.conv_width = conv_width
        self.norm_before_gate = norm_before_gate
        self.bc_width = groups * state
        conv_channels = inner + 2 * self.bc_width

        self.in_proj = nn.Linear(width, inner + conv_channels + self.heads, bias=False)
        self.conv1d = nn.Conv1d(conv_channels, conv_channels, conv_width, groups=conv_channels)
        dt = torch.empty(self.heads).uniform_(math.log(.001), math.log(.1)).exp()
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.a_log = nn.Parameter(torch.empty(self.heads).uniform_(1, 16).log())
        d_shape = (self.heads, head_width) if d_per_channel else (self.heads, 1)
        self.d = nn.Parameter(torch.ones(d_shape))
        self.norm_weight = nn.Parameter(torch.ones(inner))
        self.out_proj = nn.Linear(inner, width, bias=False)

    def forward_lines(self, lines, valid):
        """Read [lines, length, width] in the supplied causal order."""
        length = lines.size(1)
        projected = self.in_proj(lines.masked_fill(~valid[..., None], 0))
        z, xbc, dt = projected.split((self.inner, self.conv1d.in_channels, self.heads), dim=-1)
        xbc = xbc.masked_fill(~valid[..., None], 0)
        xbc = F.pad(xbc.transpose(1, 2), (self.conv_width - 1, 0))
        xbc = F.silu(self.conv1d(xbc).transpose(1, 2)).masked_fill(~valid[..., None], 0)
        x, b, c = xbc.split((self.inner, self.bc_width, self.bc_width), dim=-1)

        dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.to(dtype).unflatten(-1, (self.heads, self.head_width))
            dt = F.softplus(dt.to(dtype) + self.dt_bias.to(dtype))
            dt = dt.masked_fill(~valid[..., None], 0).transpose(1, 2)
            a = -self.a_log.to(dtype).exp()
            prefix = (dt * a[:, None]).cumsum(-1)
            causal = torch.ones((length, length), device=x.device, dtype=torch.bool).tril()
            decay = (prefix[..., :, None] - prefix[..., None, :]).masked_fill(~causal, -torch.inf).exp()
            b = b.to(dtype).unflatten(-1, (self.groups, self.state)).transpose(1, 2)
            c = c.to(dtype).unflatten(-1, (self.groups, self.state)).transpose(1, 2)
            content = (c @ b.transpose(-2, -1)).repeat_interleave(self.heads // self.groups, dim=1)
            y = (decay * content) @ (dt[..., None] * x.transpose(1, 2))
            y = (y.transpose(1, 2) + self.d.to(dtype) * x).flatten(-2)
            gate = F.silu(z.to(dtype))
            gated = y if self.norm_before_gate else y * gate
            grouped = gated.unflatten(-1, (self.groups, self.inner // self.groups))
            normalized = (grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + self.eps)).flatten(-2)
            normalized = normalized * self.norm_weight.to(dtype)
            if self.norm_before_gate:
                normalized = normalized * gate
        return self.out_proj(normalized.to(z.dtype)).masked_fill(~valid[..., None], 0)

    def forward(self, features, valid=None):
        batch, height, width, channels = features.shape
        if channels != self.width or min(height, width) < 1:
            raise ValueError("Expected a non-empty feature map with the configured width")
        if valid is None:
            valid = torch.ones(features.shape[:-1], dtype=torch.bool, device=features.device)
        window = self.window
        pad_h, pad_w = -height % window, -width % window
        tiles_h, tiles_w = (height + pad_h) // window, (width + pad_w) // window
        tiles = F.pad(features, (0, 0, 0, pad_w, 0, pad_h))
        tiles = tiles.reshape(batch, tiles_h, window, tiles_w, window, channels)
        tiles = tiles.transpose(2, 3).reshape(-1, window, window, channels)
        mask = F.pad(valid, (0, pad_w, 0, pad_h))
        mask = mask.reshape(batch, tiles_h, window, tiles_w, window)
        mask = mask.transpose(2, 3).reshape(-1, window, window)

        columns, column_mask = tiles.transpose(1, 2), mask.transpose(1, 2)
        directed = torch.stack((tiles, tiles.flip(2), columns, columns.flip(2)))
        masks = torch.stack((mask, mask.flip(2), column_mask, column_mask.flip(2)))
        output = self.forward_lines(directed.flatten(0, 2), masks.flatten(0, 2))
        east, west, south, north = output.reshape_as(directed).unbind(0)
        mixed = (east + west.flip(2) + south.transpose(1, 2) + north.flip(2).transpose(1, 2)) / 4
        mixed = mixed.reshape(batch, tiles_h, tiles_w, window, window, channels).transpose(2, 3)
        return mixed.reshape(batch, tiles_h * window, tiles_w * window, channels)[:, :height, :width]
