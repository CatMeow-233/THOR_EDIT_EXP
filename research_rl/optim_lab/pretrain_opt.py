"""Low-memory block-normalized momentum and its pretraining benchmark entry point."""

from __future__ import annotations

import hashlib
import math

import torch


STATIC_COEFFICIENTS = (0.85, 0.25)
FIT_CANDIDATES = (STATIC_COEFFICIENTS, (0.65, 0.25), (0.95, 0.50), (0.85, 0.65))


class PretrainLowmemOptimizer(torch.optim.Optimizer):
    """A BF16 EMA of block-RMS-normalized gradients, with a fixed direct term.

    The static and fitted variants execute the same update and store the same
    tensors. The two FP32 coefficients are (EMA decay, direct-gradient mix).
    With the RMS floor inactive, positive gradient rescaling within each block
    cancels before the EMA. FP32 arithmetic and BF16 rounding limit precision.
    """

    def __init__(self, params, lr=0.003, *, coefficients=STATIC_COEFFICIENTS, weight_decay=0.01):
        beta, direct_mix = coefficients
        if not (0 <= beta < 1 and 0 <= direct_mix <= 1):
            raise ValueError("expected EMA decay in [0, 1) and direct mix in [0, 1]")
        if not (math.isfinite(lr) and lr >= 0 and math.isfinite(weight_decay) and weight_decay >= 0):
            raise ValueError("learning rate and weight decay must be finite and non-negative")
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay))
        parameters = [parameter for group in self.param_groups for parameter in group["params"]]
        if not parameters:
            raise ValueError("expected optimizer parameters")
        self._coefficient_owner = parameters[0]
        if any(parameter.device != self._coefficient_owner.device for parameter in parameters):
            raise ValueError("expected all optimizer parameters on the same device")
        self.state[self._coefficient_owner]["coefficients"] = torch.tensor(
            coefficients, dtype=torch.float32, device=self._coefficient_owner.device,
        )

    @property
    def coefficients(self):
        return self.state[self._coefficient_owner]["coefficients"]

    def coefficient_sha256(self):
        return hashlib.sha256(self.coefficients.detach().cpu().numpy().tobytes()).hexdigest()

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        for saved_group, group in zip(state_dict["param_groups"], self.param_groups, strict=True):
            for saved_id, parameter in zip(saved_group["params"], group["params"], strict=True):
                saved_state = state_dict["state"].get(saved_id, {})
                for name, dtype in (("coefficients", torch.float32), ("ema", torch.bfloat16)):
                    if name in saved_state:
                        self.state[parameter][name] = saved_state[name].to(parameter.device, dtype, copy=True)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        beta, direct_mix = self.coefficients.unbind()
        incoming = 1 - beta
        for group in self.param_groups:
            lr = group["lr"]
            decay = 1 - lr * group["weight_decay"]
            for parameter in group["params"]:
                grad = parameter.grad
                if grad is None:
                    continue
                if grad.is_sparse or grad.layout != torch.strided:
                    raise RuntimeError("PretrainLowmemOptimizer requires dense gradients")
                # Keep the layout cheap for LM matrices, vectors, and tied embeddings.
                width = math.gcd(grad.numel(), 256)
                width = width if width >= 16 else grad.numel()
                blocks = grad.detach().float().reshape(-1, width)
                inverse_rms = blocks.square().mean(dim=1, keepdim=True).clamp_min_(1e-24).rsqrt_()
                normalized = (blocks * inverse_rms).reshape(parameter.shape)
                state = self.state[parameter]
                if "ema" not in state:
                    state["ema"] = torch.zeros_like(parameter, dtype=torch.bfloat16)
                ema = state["ema"].float().mul_(beta).add_(normalized * incoming)
                state["ema"].copy_(ema)
                update = ema.lerp_(normalized, direct_mix)
                parameter.mul_(decay).add_(update, alpha=-lr)
        return loss


def run_pretrain(seeds=(0, 1, 2), device="cpu", *, quick=False) -> dict:
    """Run the fit/dev/formal protocol and return strict-JSON-compatible results."""
    from .pt_experiment import run_experiment

    return run_experiment(seeds, device, quick=quick)
