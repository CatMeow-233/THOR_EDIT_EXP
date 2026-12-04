"""Feature-only soft routing and audited, globally timed SGD updates."""

from __future__ import annotations

from math import isfinite, sqrt

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from research_rl.forward_only.guards import AuditViolation, fingerprint_tree


class RoteRouter(nn.Module):
    """Return soft probabilities, with the optional rejection slot at index zero.

    A candidate mask contains one Boolean per expert. Masked experts receive exactly
    zero weight. If all experts are masked, the rejection slot receives unit mass.
    Without an explicit rejection slot, such rows return all-zero probabilities.
    """

    def __init__(
        self,
        input_dim: int,
        num_experts: int = 4,
        hidden_dim: int | None = None,
        *,
        seed: int = 0,
        include_reject: bool = True,
    ) -> None:
        super().__init__()
        if input_dim < 1 or num_experts < 1 or (hidden_dim is not None and hidden_dim < 1):
            raise ValueError("router dimensions must be positive")
        output_dim = num_experts + int(include_reject)
        if hidden_dim is None:
            hidden_dim = max(1, round((274 - output_dim) / (input_dim + output_dim + 1)))
        self.input_dim = input_dim
        self.num_experts = num_experts
        self.include_reject = include_reject
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.input = nn.Linear(input_dim, hidden_dim, device="cpu", dtype=torch.float32)
            self.output = nn.Linear(hidden_dim, output_dim, device="cpu", dtype=torch.float32)

    def logits(self, features: Tensor) -> Tensor:
        if not isinstance(features, Tensor) or not features.is_floating_point():
            raise TypeError("router features must be a floating-point tensor")
        if features.ndim < 1 or features.shape[-1] != self.input_dim:
            raise ValueError("router feature width does not match input_dim")
        features = features.to(dtype=self.input.weight.dtype)
        normalized = F.normalize(features, dim=-1, eps=1e-6) * sqrt(self.input_dim)
        return self.output(self.input(normalized).tanh())

    def forward(self, features: Tensor, candidate_mask: Tensor | None = None) -> Tensor:
        logits = self.logits(features)
        if candidate_mask is None:
            return logits.softmax(dim=-1)
        if not isinstance(candidate_mask, Tensor) or candidate_mask.dtype != torch.bool:
            raise TypeError("the candidate mask must be Boolean")
        mask = torch.broadcast_to(candidate_mask, logits.shape[:-1] + (self.num_experts,))
        if self.include_reject:
            mask = torch.cat((torch.ones_like(mask[..., :1]), mask), dim=-1)
            return logits.masked_fill(~mask, -torch.inf).softmax(dim=-1)
        valid = mask.any(dim=-1, keepdim=True)
        logits = logits.masked_fill(~mask & valid, -torch.inf)
        return logits.softmax(dim=-1).masked_fill(~mask, 0.0)


def unique_storage_bytes(tensors, *, exclude=()) -> int:
    """Count the actual allocation once for each distinct tensor storage."""
    stores = {tensor.untyped_storage() for tensor in tensors}
    stores.difference_update(tensor.untyped_storage() for tensor in exclude)
    return sum(storage.nbytes() for storage in stores)


class RouterStepState:
    """Own the router's sole parameter writer and verify exact bytes at each step.

    Call once per optimizer step, after backward. Steps are consecutive and one-based.
    The timescale path includes one SGD update with the arithmetic mean per full window.
    The per-step controls use SGD at lr/T, with optional bias-corrected gradient EMA.
    """

    def __init__(
        self,
        router: nn.Module,
        method: str = "timescale",
        T: int = 1,
        lr: float = 0.1,
        ema: float = 0.9,
    ) -> None:
        if method not in {"timescale", "scaled_lr", "ema"}:
            raise ValueError("unknown router step method")
        if type(T) is not int or T not in (1, 4, 8, 16):
            raise ValueError("T must be one of 1, 4, 8, 16")
        if not isfinite(lr) or lr <= 0 or not 0 <= ema < 1:
            raise ValueError("expected positive finite lr and 0 <= ema < 1")
        self.method = method
        self.T = T
        self.lr = float(lr)
        self.ema = float(ema)
        self._router = router
        self._named = tuple(router.named_parameters())
        self._params = tuple(parameter for _, parameter in self._named)
        if not self._params or any(not parameter.requires_grad for parameter in self._params):
            raise ValueError("router state requires trainable parameters")
        if any(parameter.grad is not None for parameter in self._params):
            raise AuditViolation("router state initialized with stale gradients")
        self._buffers = (
            tuple(torch.zeros_like(parameter) for parameter in self._params)
            if method == "ema" or (method == "timescale" and T > 1)
            else ()
        )
        self.steps = 0
        self.pending = 0
        self.audit: list[dict] = []
        self.parameter_count = sum(parameter.numel() for parameter in self._params)
        self.parameter_bytes = unique_storage_bytes(self._params)
        self.initial_sha = self._fingerprint()
        self._last_sha = self.initial_sha

    @property
    def buffer_bytes(self) -> int:
        return unique_storage_bytes(self._buffers, exclude=self._params)

    def _fingerprint(self) -> str:
        current = tuple(self._router.named_parameters())
        if len(current) != len(self._named) or any(
            name != old_name or parameter is not old
            for (name, parameter), (old_name, old) in zip(current, self._named)
        ):
            raise AuditViolation("router parameter objects changed during its update stream")
        return fingerprint_tree(self._named)

    @torch.no_grad()
    def step(self, global_step: int) -> dict:
        if type(global_step) is not int or global_step != self.steps + 1:
            raise AuditViolation("router requires consecutive one-based global steps")
        before = self._fingerprint()
        if before != self._last_sha:
            raise AuditViolation(f"router changed outside its scheduled writer at step {global_step}")
        if any(not parameter.requires_grad for parameter in self._params):
            raise AuditViolation("router parameter trainability changed during its update stream")

        commits = self.method != "timescale" or global_step % self.T == 0
        used_grads = sum(parameter.grad is not None for parameter in self._params)
        nonzero_grads = sum(
            int(parameter.grad.count_nonzero()) for parameter in self._params if parameter.grad is not None
        )
        if self.method == "timescale" and self.T > 1:
            self.pending += 1
            for parameter, accumulated in zip(self._params, self._buffers):
                if parameter.grad is not None:
                    accumulated.add_(parameter.grad)
                if commits:
                    parameter.add_(accumulated, alpha=-self.lr / self.pending)
                    accumulated.zero_()
            if commits:
                self.pending = 0
        elif self.method == "ema":
            correction = 1 - self.ema**global_step
            for parameter, average in zip(self._params, self._buffers):
                average.mul_(self.ema)
                if parameter.grad is not None:
                    average.add_(parameter.grad, alpha=1 - self.ema)
                parameter.add_(average, alpha=-self.lr / (self.T * correction))
        else:
            for parameter in self._params:
                if parameter.grad is not None:
                    parameter.add_(parameter.grad, alpha=-self.lr / self.T)

        for parameter in self._params:
            parameter.grad = None
        after = self._fingerprint()
        if not commits and before != after:
            raise AuditViolation(f"router mutated on non-commit step {global_step}")

        self.steps = global_step
        self._last_sha = after
        row = {
            "step": global_step,
            "commit": commits,
            "before_sha256": before,
            "after_sha256": after,
            "pending_gradients": self.pending,
            "parameters_with_grad": used_grads,
            "nonzero_gradient_elements": nonzero_grads,
            "router_parameter_count": self.parameter_count,
            "actual_parameter_bytes": self.parameter_bytes,
            "actual_buffer_bytes": self.buffer_bytes,
        }
        self.audit.append(row)
        return row

