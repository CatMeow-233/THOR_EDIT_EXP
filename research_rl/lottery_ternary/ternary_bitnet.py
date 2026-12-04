"""Training-time quantizers for the serialized LM comparison."""

from __future__ import annotations

import torch
from torch import nn


GROUP_SIZE = 128
BLOCK_SIZE = 8
_MIN_FP16 = 2 ** -24


class _StraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(ctx, shadow, effective):
        return effective

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None


def _ste(shadow, effective):
    return _StraightThrough.apply(shadow, effective)


def fp16_ste(weight: torch.Tensor) -> torch.Tensor:
    """Use binary16-rounded values in the FP32 forward and an identity backward."""
    return _ste(weight, weight.detach().to(torch.float16).to(weight.dtype))


def ternary_codes(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return absmean trits and one detached binary16 storage scale per matrix."""
    shadow = weight.detach()
    absmean = shadow.abs().mean().clamp_min(torch.finfo(torch.float32).tiny)
    codes = (shadow / absmean).round().clamp_(-1, 1)
    scale = absmean.clamp_min(_MIN_FP16).to(torch.float16).to(shadow.dtype)
    return codes, scale


def ternary_weight_ste(weight: torch.Tensor) -> torch.Tensor:
    codes, scale = ternary_codes(weight)
    return _ste(weight, codes * scale)


def activation_a8_ste(activation: torch.Tensor) -> torch.Tensor:
    """Simulate symmetric per-token absmax int8 at the input of a linear layer."""
    x = activation.detach()
    absmax = x.abs().amax(dim=-1, keepdim=True).clamp_min(torch.finfo(x.dtype).tiny)
    codes = (x / absmax * 127).round().clamp_(-127, 127)
    return _ste(activation, codes * (absmax / 127))


def grouped_int2_ste(weight: torch.Tensor, group_size: int = GROUP_SIZE) -> torch.Tensor:
    """Use four symmetric levels with one binary16 scale per contiguous group."""
    groups = weight.detach().reshape(-1, group_size)
    maxima = groups.abs().amax(dim=1, keepdim=True).double()
    scales = torch.where(maxima > 0, (maxima / 3).clamp_min(_MIN_FP16), 0)
    scale = scales.to(torch.float16).to(groups.dtype)
    step = 2 * scale
    codes = (groups > -step).to(torch.int8) + (groups >= 0) + (groups >= step)
    return _ste(weight, ((2 * codes - 3) * scale).reshape_as(weight))


def fp8_block_ste(weight: torch.Tensor, mask: torch.Tensor, block_size: int = BLOCK_SIZE) -> torch.Tensor:
    """Simulate block-scaled E4M3FN forward values with a binary16 scale."""
    rows, cols = weight.shape
    grid = (rows // block_size, cols // block_size, block_size, block_size)
    active = mask[::block_size, ::block_size]
    tiles = weight.detach().reshape(grid[0], block_size, grid[1], block_size).transpose(1, 2)
    values = tiles[active]
    maxima = values.abs().amax((1, 2), keepdim=True).double()
    scale = torch.where(maxima > 0, (maxima / 448).clamp_min(_MIN_FP16), 1)
    scale = scale.to(torch.float16).to(weight.dtype)
    fp8 = (values / scale).clamp_(-448, 448).to(torch.float8_e4m3fn)
    decoded = tiles.new_zeros(grid)
    decoded[active] = fp8.to(weight.dtype) * scale
    return _ste(weight, decoded.transpose(1, 2).reshape_as(weight))


def enable_per_token_a8(model: nn.Module, weight_names) -> None:
    """A8 applies to the selected Linear projections in both train and deploy forwards."""
    for name in weight_names:
        module_name, _, param_name = name.rpartition(".")
        module = model.get_submodule(module_name)
        if param_name != "weight" or not isinstance(module, nn.Linear):
            raise ValueError(f"{name} is not the weight of a Linear layer")
        module.register_forward_pre_hook(_quantize_linear_input)


def _quantize_linear_input(_module, args):
    return (activation_a8_ste(args[0]),)
