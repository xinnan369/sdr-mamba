"""CPU experiment for shared bounded gains on the historical residual branches."""

from typing import NamedTuple

import torch
from torch import nn


class Branches(NamedTuple):
    middle: torch.Tensor
    state: torch.Tensor
    mixer: torch.Tensor
    ffn: torch.Tensor
    mixer_gain: torch.Tensor | None
    ffn_gain: torch.Tensor | None


class WindowGain(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 1)
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor([[.5, -.5, -1.]]))
            self.linear.bias.zero_()

    def forward(self, state, update, padding):
        valid = (~padding)[..., None]
        state = state.masked_fill(~valid, 0)
        update = update.masked_fill(~valid, 0)
        count = (valid.sum(dim=1) * state.shape[-1]).clamp_min(1)
        state_ms = state.square().sum(dim=(1, 2))[:, None] / count
        update_ms = update.square().sum(dim=(1, 2))[:, None] / count
        eps = 1e-12
        cosine = (state * update).sum(dim=(1, 2))[:, None] / count
        cosine = cosine / ((state_ms + eps) * (update_ms + eps)).sqrt()
        summary = torch.cat((.5 * (state_ms + eps).log(), .5 * (update_ms + eps).log(),
                             cosine.clamp(-1, 1)), dim=-1)
        # Center the scaling controls at 0.5 for comparable neutral states.
        return self.linear(summary).sigmoid().masked_fill(~valid.any(dim=1), 0)


class ControlledStep(nn.Module):
    """Bind the original fixed-window block and its original pack/unpack functions."""

    def __init__(self, block, partition, reverse, *, mode, width, fixed=.5):
        super().__init__()
        if mode not in {"original", "fixed", "layerscale", "scbrd"} or not 0 <= fixed <= 1:
            raise ValueError("Invalid residual-control condition")
        self.block, self.partition, self.reverse = block, partition, reverse
        self.mode, self.fixed = mode, fixed
        if mode == "layerscale":
            self.scales = nn.Parameter(torch.full((2, width), float(fixed)))
        if mode == "scbrd":
            self.controls = nn.ModuleList((WindowGain(), WindowGain()))

    def apply_gain(self, index, state, update, valid):
        if self.mode == "original":
            return update, None
        if self.mode == "fixed":
            return update * self.fixed, update.new_tensor(self.fixed)
        if self.mode == "layerscale":
            return update * self.scales[index], self.scales[index]
        width = self.block.window_size
        packed, padding = self.partition(state, width)
        packed_update, _ = self.partition(update, width)
        mask, _ = self.partition(valid[..., None], width)
        padding = padding | ~mask.squeeze(-1)
        gain = self.controls[index](packed, packed_update, padding)
        scaled = self.reverse(packed_update * gain[..., None], update.shape, width)
        return scaled, gain[~padding.all(dim=1)]

    def components(self, tokens, valid=None):
        size = self.block.window_size
        if valid is None:
            valid = torch.ones(tokens.shape[:-1], dtype=torch.bool, device=tokens.device)
        tokens = tokens.masked_fill(~valid[..., None], 0)
        windows, padding = self.partition(self.block.norm1(tokens), size)
        mask, _ = self.partition(valid[..., None], size)
        padding = padding | ~mask.squeeze(-1)
        # A whole invalid window receives one zero sentinel key to keep
        # attention finite. Its state and result are still discarded.
        all_padding = padding.all(dim=1)
        safe_padding = padding.clone()
        safe_padding[:, 0] &= ~all_padding
        windows = windows.masked_fill(padding[..., None], 0)
        mixed, _ = self.block.attn(windows, windows, windows, key_padding_mask=safe_padding, need_weights=False)
        mixed = self.reverse(mixed, tokens.shape, size).masked_fill(~valid[..., None], 0)
        first, first_gain = self.apply_gain(0, tokens, mixed, valid)
        middle = tokens + first
        ffn = self.block.ffn(self.block.norm2(middle)).masked_fill(~valid[..., None], 0)
        second, second_gain = self.apply_gain(1, middle, ffn, valid)
        return Branches(middle, middle + second, mixed, ffn, first_gain, second_gain)

    def forward(self, tokens, valid=None):
        return self.components(tokens, valid).state
