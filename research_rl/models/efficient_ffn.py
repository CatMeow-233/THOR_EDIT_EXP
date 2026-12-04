"""Fused SwiGLU projections and cosine-margin expert routing for PyTorch FFNs."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable
from copy import deepcopy

import torch
from torch import Tensor, nn
from torch.nn import functional as F


LinearBackend = Callable[[Tensor, Tensor, Tensor | None], Tensor]


# 修正：融合前向一律用 SiLU；原模組的激活不是 SiLU 時要報錯，不可安靜換掉模型函數。
def _require_silu(act_fn: object) -> None:
    if act_fn is F.silu or type(act_fn) is nn.SiLU:
        return
    x = torch.linspace(-6.0, 6.0, 25, device="cpu")  # also accepts e.g. transformers' SiLUActivation
    try:
        same = torch.equal(act_fn(x.clone()), F.silu(x))
    except Exception:
        same = False
    if not same:
        raise ValueError(f"FusedSwiGLUMLP always uses SiLU, but the source activation is {act_fn!r}")


class _SplitGateUpProjection(nn.Module):
    """Keep separately frozen parameters when packing would change optimizer behavior."""

    def __init__(self, gate_proj: nn.Linear, up_proj: nn.Linear) -> None:
        super().__init__()
        self.gate_proj = deepcopy(gate_proj)
        self.up_proj = deepcopy(up_proj)
        self.in_features = gate_proj.in_features
        self.out_features = gate_proj.out_features + up_proj.out_features

    @property
    def weight(self) -> Tensor:
        return torch.cat((self.gate_proj.weight, self.up_proj.weight))

    @property
    def bias(self) -> Tensor | None:
        gate_bias, up_bias = self.gate_proj.bias, self.up_proj.bias
        if gate_bias is None and up_bias is None:
            return None
        if gate_bias is None:
            gate_bias = torch.zeros_like(up_bias)
        if up_bias is None:
            up_bias = torch.zeros_like(gate_bias)
        return torch.cat((gate_bias, up_bias))

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight, self.bias)


def _swiglu_forward(
    x: Tensor,
    gate_up_proj: nn.Linear | _SplitGateUpProjection,
    down_proj: nn.Linear,
    linear_backend: LinearBackend | None,
) -> Tensor:
    if linear_backend is None:
        gate, up = gate_up_proj(x).chunk(2, dim=-1)
        return down_proj(F.silu(gate) * up)
    gate, up = linear_backend(x, gate_up_proj.weight, gate_up_proj.bias).chunk(2, dim=-1)
    return linear_backend(F.silu(gate) * up, down_proj.weight, down_proj.bias)


class _UnfusedSwiGLUMLP(nn.Module):
    def __init__(self, gate_proj: nn.Linear, up_proj: nn.Linear, down_proj: nn.Linear) -> None:
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj
        self.hidden_size = gate_proj.in_features
        self.intermediate_size = gate_proj.out_features
        self.act_fn = nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class FusedSwiGLUMLP(nn.Module):
    """Run one gate/up linear operation, with gate rows stored before up rows.

    ``linear_backend`` may override both projections and follows the call signature of
    ``torch.nn.functional.linear(input, weight, bias)``. It owns dtype/device support
    and autograd for its kernels. ``enable_compile`` wraps the forward in ``torch.compile``.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        bias: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        enable_compile: bool = False,
        linear_backend: LinearBackend | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_up_proj = nn.Linear(
            hidden_size, 2 * intermediate_size, bias=bias, device=device, dtype=dtype
        )
        self.down_proj = nn.Linear(
            intermediate_size, hidden_size, bias=bias, device=device, dtype=dtype
        )
        self.linear_backend = linear_backend
        self._compiled_forward = torch.compile(_swiglu_forward) if enable_compile else None

    @classmethod
    def from_mlp(
        cls,
        mlp: nn.Module,
        *,
        enable_compile: bool = False,
        linear_backend: LinearBackend | None = None,
    ) -> FusedSwiGLUMLP:
        """Copy a SwiGLU module with ``gate_proj``, ``up_proj`` and ``down_proj`` attributes."""
        fused = cls.from_projections(
            mlp.gate_proj,
            mlp.up_proj,
            mlp.down_proj,
            act_fn=getattr(mlp, "act_fn", None),
            enable_compile=enable_compile,
            linear_backend=linear_backend,
        )
        fused.training = getattr(mlp, "training", True)
        return fused

    @classmethod
    def from_projections(
        cls,
        gate_proj: nn.Linear,
        up_proj: nn.Linear,
        down_proj: nn.Linear,
        *,
        act_fn: object | None = None,
        enable_compile: bool = False,
        linear_backend: LinearBackend | None = None,
    ) -> FusedSwiGLUMLP:
        """Copy the projections without sharing parameter storage with the source.

        ``act_fn`` is the source activation and must be SiLU (``None``: the caller asserts SiLU).
        """
        if act_fn is not None:
            _require_silu(act_fn)
        if not all(isinstance(proj, nn.Linear) for proj in (gate_proj, up_proj, down_proj)):
            raise TypeError("SwiGLU projections must be nn.Linear modules")
        if (
            gate_proj.in_features != up_proj.in_features
            or gate_proj.out_features != up_proj.out_features
            or gate_proj.out_features != down_proj.in_features
            or gate_proj.in_features != down_proj.out_features
        ):
            raise ValueError("SwiGLU projection dimensions are incompatible")
        if (gate_proj.weight.device, gate_proj.weight.dtype) != (
            up_proj.weight.device, up_proj.weight.dtype
        ):
            raise ValueError("gate and up weights must share a device and dtype")

        gate_bias, up_bias = gate_proj.bias, up_proj.bias
        fused = cls(
            gate_proj.in_features,
            gate_proj.out_features,
            bias=gate_bias is not None,
            device=gate_proj.weight.device,
            dtype=gate_proj.weight.dtype,
            enable_compile=enable_compile,
            linear_backend=linear_backend,
        )
        if (
            gate_proj.weight.requires_grad != up_proj.weight.requires_grad
            or (gate_bias is None) != (up_bias is None)
            or (gate_bias is not None and gate_bias.requires_grad != up_bias.requires_grad)
        ):
            fused.gate_up_proj = _SplitGateUpProjection(gate_proj, up_proj)
        else:
            with torch.no_grad():
                gate_weight, up_weight = fused.gate_up_proj.weight.chunk(2)
                gate_weight.copy_(gate_proj.weight)
                up_weight.copy_(up_proj.weight)
                if gate_bias is not None:
                    gate_chunk, up_chunk = fused.gate_up_proj.bias.chunk(2)
                    gate_chunk.copy_(gate_bias)
                    up_chunk.copy_(up_bias)
                    fused.gate_up_proj.bias.requires_grad_(gate_bias.requires_grad)
            fused.gate_up_proj.weight.requires_grad_(gate_proj.weight.requires_grad)
            fused.gate_up_proj.training = gate_proj.training
        fused.down_proj = deepcopy(down_proj)
        return fused

    def forward(self, x: Tensor) -> Tensor:
        forward = self._compiled_forward or _swiglu_forward
        return forward(x, self.gate_up_proj, self.down_proj, self.linear_backend)

    def to_unfused(self, template: nn.Module | None = None) -> nn.Module:
        """Return fresh split projections, optionally in a copy of the supplied module type."""
        packed = self.gate_up_proj
        if isinstance(packed, _SplitGateUpProjection):
            gate_proj, up_proj = deepcopy(packed.gate_proj), deepcopy(packed.up_proj)
        else:
            weights = packed.weight.chunk(2)
            biases = (None, None) if packed.bias is None else packed.bias.chunk(2)
            projections = []
            for weight, bias in zip(weights, biases, strict=True):
                proj = nn.Linear(
                    self.hidden_size,
                    self.intermediate_size,
                    bias=bias is not None,
                    device=weight.device,
                    dtype=weight.dtype,
                )
                with torch.no_grad():
                    proj.weight.copy_(weight)
                    if bias is not None:
                        proj.bias.copy_(bias)
                        proj.bias.requires_grad_(packed.bias.requires_grad)
                proj.weight.requires_grad_(packed.weight.requires_grad)
                proj.training = packed.training
                projections.append(proj)
            gate_proj, up_proj = projections
        down_proj = deepcopy(self.down_proj)
        if template is None:
            mlp = _UnfusedSwiGLUMLP(gate_proj, up_proj, down_proj)
        else:
            if getattr(template, "act_fn", None) is not None:
                _require_silu(template.act_fn)  # 修正：還原用的範本也必須是 SiLU
            mlp = deepcopy(template)
            mlp.gate_proj, mlp.up_proj, mlp.down_proj = gate_proj, up_proj, down_proj
        mlp.training = self.training
        return mlp


class CrestMarginExpertRouter(nn.Module):
    """Select a replacement expert per token, falling back to the frozen base."""

    def __init__(
        self,
        base: nn.Module,
        experts: Iterable[nn.Module],
        prototypes: Tensor,
        *,
        min_similarity: float = 0.5,
        margin: float = 0.1,
    ) -> None:
        super().__init__()
        self.experts = nn.ModuleList(experts)
        if (
            prototypes.ndim != 3
            or prototypes.shape[0] != len(self.experts)
            or min(prototypes.shape) < 1
        ):
            raise ValueError("prototypes must have shape [experts, prototypes, hidden]")
        if not prototypes.is_floating_point() or not torch.isfinite(prototypes).all():
            raise ValueError("prototypes must be finite, real floating-point tensors")
        if not prototypes.ne(0).any(dim=-1).all():
            raise ValueError("each prototype must be nonzero")
        if not -1.0 <= min_similarity <= 1.0 or not 0.0 <= margin <= 2.0:
            raise ValueError("min_similarity must be in [-1, 1] and margin in [0, 2]")
        owned_tensors = _module_tensor_storage(base)
        for expert in self.experts:
            tensors = _module_tensor_storage(expert)
            if owned_tensors.intersection(tensors):
                raise ValueError("the base and every expert must own separate tensor storage")
            owned_tensors.update(tensors)

        self.base = base.requires_grad_(False).eval()
        for parameter in self.base.parameters():
            parameter.grad = None
        self.register_buffer("prototypes", prototypes.detach().clone())
        self.min_similarity = float(min_similarity)
        self.margin = float(margin)

    def train(self, mode: bool = True) -> CrestMarginExpertRouter:
        super().train(mode)
        self.base.eval()
        return self

    @torch.no_grad()
    def route(self, x: Tensor) -> Tensor:
        if not isinstance(x, Tensor):
            raise TypeError("routing accepts only a Tensor of token features")
        if not x.is_floating_point() or x.ndim < 1 or x.shape[-1] != self.prototypes.shape[-1]:
            raise ValueError("x must be floating point with the prototype hidden size")

        dtype = torch.promote_types(torch.float32, torch.promote_types(x.dtype, self.prototypes.dtype))
        flat = x.reshape(-1, x.shape[-1]).to(dtype=dtype)
        references = self.prototypes.to(device=x.device, dtype=dtype)
        # Scaling before the norm keeps cosine meaningful at very small or large magnitudes.
        flat_scale = flat.abs().amax(dim=-1, keepdim=True)
        scaled = flat / torch.where(flat_scale > 0, flat_scale, 1.0)
        references = references / references.abs().amax(dim=-1, keepdim=True)
        with torch.autocast(device_type=x.device.type, enabled=False):
            queries = F.normalize(scaled, dim=-1)
            keys = F.normalize(references, dim=-1).flatten(0, 1)
            similarities = queries @ keys.T
        scores = similarities.clamp(-1.0, 1.0).unflatten(-1, self.prototypes.shape[:2]).amax(dim=-1)
        top_scores, top_slots = scores.topk(min(2, len(self.experts)), dim=-1)
        best = top_scores[:, 0]
        admitted = (flat_scale[:, 0] > 0) & scores.isfinite().all(dim=-1) & (best >= self.min_similarity)
        if len(self.experts) > 1:
            gap = best - top_scores[:, 1]
            admitted = admitted & (gap > 0) & (gap >= self.margin)
        return torch.where(admitted, top_slots[:, 0], -1).reshape(x.shape[:-1])

    def forward(self, x: Tensor) -> Tensor:
        slots = self.route(x).reshape(-1)
        base_output = self.base(x)
        if base_output.ndim != x.ndim or base_output.shape[:-1] != x.shape[:-1]:
            raise ValueError("base must return one output feature vector per input token")
        flat_input = x.reshape(slots.numel(), x.shape[-1])
        flat_output = base_output.reshape(slots.numel(), base_output.shape[-1])
        for slot, expert in enumerate(self.experts):
            indices = (slots == slot).nonzero(as_tuple=True)[0]
            if indices.numel() == 0:
                continue
            replacement = expert(flat_input.index_select(0, indices))
            if replacement.shape != (indices.numel(), base_output.shape[-1]):
                raise ValueError("expert output shape must match the base for selected tokens")
            flat_output = flat_output.index_copy(0, indices, replacement)
        return flat_output.reshape(base_output.shape)


def _module_tensor_storage(module: nn.Module) -> set[torch.UntypedStorage]:
    return {value.untyped_storage() for value in (*module.parameters(), *module.buffers())}


def backbone_snapshot(module: nn.Module) -> dict[str, str]:
    """Hash the names, shapes, dtypes and exact logical bytes of parameters and buffers."""
    snapshot = {}
    for kind, tensors in (
        ("parameter", module.named_parameters(remove_duplicate=False)),
        ("buffer", module.named_buffers(remove_duplicate=False)),
    ):
        for name, value in tensors:
            tensor = value.detach().cpu().contiguous()
            raw = tensor.reshape(-1).view(torch.uint8).numpy()
            digest = hashlib.sha256(repr((str(tensor.dtype), tuple(tensor.shape))).encode())
            digest.update(raw)
            snapshot[f"{kind}:{name}"] = digest.hexdigest()
    return snapshot


def check_backbone_unchanged(module: nn.Module, snapshot: dict[str, str]) -> bool:
    """Compare exact bytes, including signed zero and single-bit changes."""
    return backbone_snapshot(module) == snapshot
