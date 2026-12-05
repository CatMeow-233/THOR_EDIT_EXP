"""Modded-NanoGPT matrix-orthogonalized optimizers: PolarExpressMuon & NorMuon.

Key mathematical invariants enforced strictly:
  1. Polar-Express Newton-Schulz orthogonalization (Amsel et al., 2025 / modded-nanogpt):
     5-step minimax odd polynomial schedule with safety-rescaled pre-normalization so
     singular values across [1e-3, 1.0] snap rapidly to ~1.0 without instability.
  2. Post-Orthogonalization Scaling Iron Law (后置缩放铁律):
     ALL amplitude scaling (RMS-match `rms_scale * sqrt(max(m, n))` and NorMuon's
     per-neuron second-moment variance normalization) is applied STRICTLY AFTER
     polar orthogonalization. Pre-orthogonalization scaling is invariant/forbidden.
  3. Low-Memory Optimizer State:
     - PolarExpressMuon: 1 momentum buffer (50% less state than AdamW)
     - NorMuon: 1 momentum buffer + 1 factored row-variance vector O(m) (~49.5% less than AdamW)
  4. Hybrid 1D/non-matrix fallback:
     Parameters with `ndim < 2` or `group["use_muon"] == False` seamlessly use AdamW
     or factored Adafactor updates inside the same optimizer step.
  5. Exact zero-shock widening migration:
     `migrate_nano_optimizer_param` cleanly expands both `momentum_buffer` and
     `second_momentum_buffer` when `ExpandableTicketLayerV2` splits neurons.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import torch
from torch import nn

# Official 5-step Polar-Express minimax polynomial coefficients (Amsel et al. 2025 / modded-nanogpt).
POLAR_EXPRESS_COEFFS: tuple[tuple[float, float, float], ...] = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)

# Classic fixed 5-step Muon NS coefficients (retained for unit-test convergence comparison).
CLASSIC_NS_COEFF: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)


@torch.no_grad()
def polar_express_orthogonalize(
    grad_matrix: torch.Tensor,
    *,
    steps: int = 5,
    safety_factor: float = 1.01,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute near-polar orthogonal factor O of a 2D matrix via Polar-Express Newton-Schulz.

    Strictly invariant to positive scalar rescaling of `grad_matrix` (up to `eps`).
    For rectangular LoRA matrices (e.g. 12x3584 or 1024x12), always transposes so
    rows <= cols, making the Gram matrix A = X @ X^T tiny (e.g. 12x12).
    """
    if grad_matrix.ndim != 2:
        raise ValueError(f"polar_express_orthogonalize requires a 2D tensor, got shape {tuple(grad_matrix.shape)}")
    if steps < 1 or steps > len(POLAR_EXPRESS_COEFFS):
        raise ValueError(f"steps must be in [1, {len(POLAR_EXPRESS_COEFFS)}], got {steps}")

    x = grad_matrix.detach().float()
    norm = float(x.norm().item())
    if not math.isfinite(norm) or norm <= eps:
        return torch.zeros_like(x)

    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.mT

    # Guarantee sigma_max(x) <= 1 / 1.02 < 1.0 even for rank-1 matrices (since ||X||_2 <= ||X||_F).
    x = x / (norm * 1.02 + eps)

    s1 = float(safety_factor)
    s3 = s1 * s1 * s1
    s5 = s3 * s1 * s1

    for idx in range(steps):
        a, b, c = POLAR_EXPRESS_COEFFS[idx]
        if idx < steps - 1 and s1 > 1.0:
            a, b, c = a / s1, b / s3, c / s5
        gram = x @ x.mT
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x

    return x.mT if transposed else x


def post_orthogonal_rms_scale(shape: Sequence[int], *, rms_scale: float = 0.2) -> float:
    """Post-orthogonalization RMS-match scale factor: rms_scale * sqrt(max(m, n)).

    Because an orthogonalized (m, n) matrix O has ||O||_F ~= sqrt(min(m, n)), its elementwise RMS is:
        RMS(O) = sqrt(min(m, n) / (m * n)) = 1 / sqrt(max(m, n)).
    Multiplying strictly AFTER orthogonalization by `rms_scale * sqrt(max(m, n))` sets
        RMS(post_scale * O) ~= rms_scale
    independently of rank r and hidden dimension d!
    """
    if len(shape) != 2:
        return float(rms_scale)
    return float(rms_scale) * math.sqrt(float(max(int(shape[0]), int(shape[1]))))


class PolarExpressMuon(torch.optim.Optimizer):
    """Polar-Express Newton-Schulz Muon with strict post-orthogonalization scaling & 1D fallback.

    For 2D matrix parameters (with `use_muon=True`):
      1. Momentum update: M_t = beta * M_{t-1} + (1 - beta) * G_t (Nesterov optional)
      2. Polar-Express orthogonalization: O_t = polar_express_orthogonalize(U_t)
      3. Post-orthogonalization RMS-match scaling: delta = post_scale * O_t
      4. Optional decoupled weight decay + cautious update: W <- W*(1 - lr*wd) - lr * delta

    For 1D / non-matrix parameters (or groups with `use_muon=False`):
      Supports `fallback_1d="adamw"` or `"adafactor"`.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
        *,
        lr: float = 0.015,
        momentum: float = 0.90,
        nesterov: bool = True,
        ns_steps: int = 5,
        rms_scale: float = 0.2,
        weight_decay: float = 0.01,
        cautious_wd: bool = False,
        fallback_1d: str = "adamw",
        adam_betas: tuple[float, float] = (0.9, 0.95),
        adam_lr_scale: float = 0.15,
        eps: float = 1e-7,
    ) -> None:
        if lr < 0.0 or not math.isfinite(lr):
            raise ValueError(f"Invalid lr: {lr}")
        if not (0.0 <= momentum < 1.0):
            raise ValueError(f"Invalid momentum: {momentum}")
        if fallback_1d not in ("adamw", "adafactor"):
            raise ValueError(f"Unsupported fallback_1d={fallback_1d!r}; expected 'adamw' or 'adafactor'")
        defaults = dict(
            lr=float(lr),
            momentum=float(momentum),
            nesterov=bool(nesterov),
            ns_steps=int(ns_steps),
            rms_scale=float(rms_scale),
            weight_decay=float(weight_decay),
            cautious_wd=bool(cautious_wd),
            use_muon=True,
            fallback_1d=str(fallback_1d),
            adam_betas=(float(adam_betas[0]), float(adam_betas[1])),
            adam_lr_scale=float(adam_lr_scale),
            eps=float(eps),
        )
        super().__init__(params, defaults)
        self.last_post_orthogonal_scales: list[float] = []

    def _post_orthogonal_transform(
        self,
        ortho: torch.Tensor,
        param: torch.Tensor,
        state: dict[str, Any],
        group: dict[str, Any],
    ) -> tuple[torch.Tensor, float]:
        """Hook applied STRICTLY AFTER polar orthogonalization. Overridden by NorMuon."""
        scale = post_orthogonal_rms_scale(param.shape, rms_scale=float(group["rms_scale"]))
        return ortho * scale, scale

    def _step_1d_fallback(
        self,
        param: torch.Tensor,
        grad: torch.Tensor,
        state: dict[str, Any],
        group: dict[str, Any],
    ) -> None:
        step = int(state.get("step", 0)) + 1
        state["step"] = step
        lr_1d = float(group["lr"]) * float(group["adam_lr_scale"])
        wd = float(group["weight_decay"])
        eps = float(group["eps"])

        if wd > 0.0:
            param.mul_(1.0 - lr_1d * wd)

        if group["fallback_1d"] == "adafactor":
            v = state.get("v_1d")
            if v is None:
                v = state["v_1d"] = torch.zeros_like(param)
            obs_w = min(1.0, step ** -0.8)
            v.lerp_(grad.square(), obs_w)
            update = grad * v.clamp_min(eps * eps).rsqrt()
            rms = float(update.norm().item()) / math.sqrt(max(update.numel(), 1))
            update = update / max(1.0, rms)
            param.add_(update, alpha=-lr_1d)
            return

        # Standard AdamW 1D fallback
        b1, b2 = group["adam_betas"]
        m = state.get("exp_avg")
        v = state.get("exp_avg_sq")
        if m is None:
            m = state["exp_avg"] = torch.zeros_like(param)
            v = state["exp_avg_sq"] = torch.zeros_like(param)
        m.lerp_(grad, 1.0 - b1)
        v.lerp_(grad.square(), 1.0 - b2)
        m_hat = m / (1.0 - b1 ** step)
        v_hat = v / (1.0 - b2 ** step)
        param.add_(m_hat / (v_hat.sqrt() + eps), alpha=-lr_1d)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        scales_this_step: list[float] = []
        for group in self.param_groups:
            lr = float(group["lr"])
            beta = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_steps = int(group["ns_steps"])
            wd = float(group["weight_decay"])
            cautious_wd = bool(group["cautious_wd"])
            use_muon_group = bool(group.get("use_muon", True))
            eps = float(group["eps"])

            for param in group["params"]:
                grad = param.grad
                if grad is None or param.numel() == 0:
                    continue
                g = grad.detach().float()
                if not torch.isfinite(g).all():
                    continue
                state = self.state[param]

                if (not use_muon_group) or param.ndim != 2 or min(param.shape) < 1:
                    self._step_1d_fallback(param, g, state, group)
                    continue

                step = int(state.get("step", 0)) + 1
                state["step"] = step
                buf = state.get("momentum_buffer")
                if buf is None:
                    buf = state["momentum_buffer"] = torch.zeros_like(g)
                buf.lerp_(g, 1.0 - beta)
                update_in = g.lerp(buf, beta) if nesterov else buf

                # Step 1: Polar-Express orthogonalization FIRST (strictly scale-invariant).
                ortho = polar_express_orthogonalize(update_in, steps=ns_steps, eps=eps)

                # Step 2: STRICTLY POST-ORTHOGONALIZATION amplitude / neuron scaling.
                delta, eff_scale = self._post_orthogonal_transform(ortho, param, state, group)
                scales_this_step.append(eff_scale)

                # Step 3: Apply decoupled or cautious weight decay + step.
                if wd > 0.0:
                    if cautious_wd:
                        mask = (delta * param.data.float() >= 0).to(param.dtype)
                        param.data.sub_(param.data * mask, alpha=lr * wd)
                    else:
                        param.data.mul_(1.0 - lr * wd)
                param.data.add_(delta.to(param.dtype), alpha=-lr)

        self.last_post_orthogonal_scales = scales_this_step
        return loss


class NorMuon(PolarExpressMuon):
    """NorMuon (Adaptive Neuron-Normalized Polar-Express Muon, Li et al. 2025 / modded-nanogpt).

    Extends PolarExpressMuon by adding an ultra-low-memory factored per-neuron second-moment
    buffer `second_momentum_buffer` strictly AFTER polar orthogonalization:
      1. Polar-Express orthogonalization -> O_t (equalizes singular values across matrix)
      2. Compute per-neuron mean squared energy along the larger/inner axis:
           - If m <= n (e.g. LoRA A of shape (r, d_in)): row-wise mean -> shape (m, 1)
           - If m > n  (e.g. LoRA B of shape (d_out, r)): col-wise mean -> shape (1, n)
         Notice for LoRA A (r, d_in) and B (d_out, r), this tracks exact per-ticket-neuron
         variance in O(r) floats while for square/wide dense layers (d_out, d_in) it tracks
         per-output-neuron variance in O(d_out) floats!
      3. Normalize O_t by 1 / sqrt(v_hat + eps), then rescale to preserve exact pre-norm
         Frobenius energy ||O_hat||_F == ||O_t||_F, and finally multiply by the
         post-orthogonal RMS-match scale `rms_scale * sqrt(max(m, n))`.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
        *,
        lr: float = 0.020,
        momentum: float = 0.90,
        beta2: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        rms_scale: float = 0.2,
        weight_decay: float = 0.01,
        cautious_wd: bool = True,
        fallback_1d: str = "adamw",
        adam_betas: tuple[float, float] = (0.9, 0.95),
        adam_lr_scale: float = 0.15,
        eps: float = 1e-7,
    ) -> None:
        if not (0.0 <= beta2 < 1.0):
            raise ValueError(f"Invalid beta2: {beta2}")
        super().__init__(
            params,
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            rms_scale=rms_scale,
            weight_decay=weight_decay,
            cautious_wd=cautious_wd,
            fallback_1d=fallback_1d,
            adam_betas=adam_betas,
            adam_lr_scale=adam_lr_scale,
            eps=eps,
        )
        for group in self.param_groups:
            group.setdefault("beta2", float(beta2))

    def _post_orthogonal_transform(
        self,
        ortho: torch.Tensor,
        param: torch.Tensor,
        state: dict[str, Any],
        group: dict[str, Any],
    ) -> tuple[torch.Tensor, float]:
        beta2 = float(group.get("beta2", 0.95))
        eps = float(group["eps"])
        step = max(int(state.get("step", 1)), 1)

        # Track factored per-neuron variance along the smaller axis (r for LoRA A/B, out_dim for wide dense).
        reduce_dim = 1 if ortho.shape[0] <= ortho.shape[1] else 0
        v_cur = ortho.square().mean(dim=reduce_dim, keepdim=True)
        v_buf = state.get("second_momentum_buffer")
        if v_buf is None or v_buf.shape != v_cur.shape:
            v_buf = state["second_momentum_buffer"] = v_cur.clone()
        else:
            v_buf.lerp_(v_cur, 1.0 - beta2)

        bias_corr = 1.0 - (beta2 ** step)
        v_hat = v_buf / max(bias_corr, 1e-8)

        # Preserve exact Frobenius norm of the orthogonal update while balancing neuron energy.
        orig_norm = float(ortho.norm().item())
        normed = ortho * (v_hat + eps * eps).rsqrt()
        new_norm = float(normed.norm().item())
        if math.isfinite(orig_norm) and math.isfinite(new_norm) and new_norm > eps:
            normed = normed * (orig_norm / new_norm)

        scale = post_orthogonal_rms_scale(param.shape, rms_scale=float(group["rms_scale"]))
        return normed * scale, scale


def compute_optimizer_state_bytes(optimizer: torch.optim.Optimizer) -> int:
    """Exact deduplicated persistent tensor bytes inside an optimizer's state dict."""
    seen: set[tuple[str, int]] = set()
    total = 0
    for state in optimizer.state.values():
        if not isinstance(state, dict):
            continue
        for val in state.values():
            if isinstance(val, torch.Tensor):
                storage = val.untyped_storage()
                key = (str(val.device), int(storage._cdata))
                if key not in seen:
                    seen.add(key)
                    total += int(storage.nbytes())
    return total


@torch.no_grad()
def migrate_nano_optimizer_param(
    optimizer: torch.optim.Optimizer,
    *,
    old_param: nn.Parameter,
    new_param: nn.Parameter,
    pairs: Sequence[tuple[int, int]],
    dim: int,
    b_half_momentum: bool,
) -> None:
    """Migrate AdamW, PolarExpressMuon, or NorMuon state cleanly across a zero-shock neuron split."""
    for group in optimizer.param_groups:
        params = group["params"]
        for idx, p in enumerate(params):
            if p is old_param:
                params[idx] = new_param
                break

    old_state = optimizer.state.pop(old_param, None)
    if not old_state:
        return

    new_state: dict[str, Any] = {}
    r_old = int(old_param.shape[dim])
    r_new = int(new_param.shape[dim])

    for key, val in old_state.items():
        if not isinstance(val, torch.Tensor):
            new_state[key] = val
            continue
        if val.ndim == 0:
            new_state[key] = val.clone()
            continue

        # Full-matrix buffers (momentum_buffer, exp_avg, exp_avg_sq)
        if tuple(val.shape) == tuple(old_param.shape):
            expanded = torch.zeros_like(new_param.data, dtype=val.dtype, device=val.device)
            if dim == 0:
                expanded[:r_old].copy_(val)
                for src, dst in pairs:
                    expanded[dst].copy_(val[src])
            elif dim == 1:
                expanded[:, :r_old].copy_(val)
                half_key = key in ("exp_avg", "momentum_buffer")
                scale = 0.5 if (b_half_momentum and half_key) else 1.0
                for src, dst in pairs:
                    v_src = val[:, src] * scale
                    expanded[:, src].copy_(v_src)
                    expanded[:, dst].copy_(v_src)
            else:
                raise ValueError(f"Unsupported expand dim={dim}")
            new_state[key] = expanded
            continue

        # Factored per-neuron buffers (NorMuon second_momentum_buffer: (r, 1) for A or (1, r) for B)
        if val.ndim == new_param.ndim and val.shape[dim] == r_old:
            target_shape = list(val.shape)
            target_shape[dim] = r_new
            expanded = torch.zeros(target_shape, dtype=val.dtype, device=val.device)
            if dim == 0:
                expanded[:r_old].copy_(val)
                for src, dst in pairs:
                    expanded[dst].copy_(val[src])
            elif dim == 1:
                expanded[:, :r_old].copy_(val)
                for src, dst in pairs:
                    expanded[:, dst].copy_(val[:, src])
            new_state[key] = expanded
            continue

        # Factored along the non-expanding dimension (keep as-is)
        new_state[key] = val.clone()

    optimizer.state[new_param] = new_state


@torch.no_grad()
def split_system_with_nano_optimizer(
    system: Any,
    selected_neurons: Sequence[tuple[int, int]],
    *,
    conflict_dirs: dict[tuple[int, int], torch.Tensor] | None = None,
    epsilon_scale: float = 0.05,
    optimizer: torch.optim.Optimizer | None = None,
    probe_logits_fn: Any = None,
    step: int = 0,
    fallback_seed: int = 0,
) -> dict[str, Any]:
    """Execute zero-shock neuron splits on ExpandableTicketSystemV2 with full NorMuon/Muon state migration."""
    ranks_before = tuple(system.layer_ranks)
    logits_before: torch.Tensor | None = None
    if probe_logits_fn is not None:
        with system.eval_mode(), torch.no_grad():
            logits_before = probe_logits_fn().detach().float().cpu()

    # Partition into collision-free rounds so each (layer_idx, neuron_idx) splits at most once per round.
    rounds: list[list[tuple[int, int]]] = []
    for nid in selected_neurons:
        pair_id = (int(nid[0]), int(nid[1]))
        placed = False
        for rnd in rounds:
            if pair_id not in rnd:
                rnd.append(pair_id)
                placed = True
                break
        if not placed:
            rounds.append([pair_id])

    for rnd_idx, rnd in enumerate(rounds):
        by_layer: dict[int, list[int]] = {}
        for l_idx, j in rnd:
            by_layer.setdefault(l_idx, []).append(j)
        for l_idx, indices in sorted(by_layer.items()):
            layer = system.layers[l_idx]
            old_a = layer.a
            old_b = layer.b
            layer_conflicts: dict[int, torch.Tensor] = {}
            if rnd_idx == 0 and conflict_dirs is not None:
                for j in indices:
                    if (l_idx, j) in conflict_dirs:
                        layer_conflicts[j] = conflict_dirs[(l_idx, j)]
            pairs = layer.split_neurons(
                indices,
                conflict_dirs=layer_conflicts if rnd_idx == 0 else None,
                epsilon_scale=epsilon_scale,
                optimizer=None,
                fallback_seed=fallback_seed + 1009 * l_idx + 17 * step + 7919 * rnd_idx,
            )
            if optimizer is not None:
                migrate_nano_optimizer_param(
                    optimizer,
                    old_param=old_a,
                    new_param=layer.a,
                    pairs=pairs,
                    dim=0,
                    b_half_momentum=False,
                )
                migrate_nano_optimizer_param(
                    optimizer,
                    old_param=old_b,
                    new_param=layer.b,
                    pairs=pairs,
                    dim=1,
                    b_half_momentum=True,
                )

    max_shock: float | None = None
    if probe_logits_fn is not None and logits_before is not None:
        with system.eval_mode(), torch.no_grad():
            logits_after = probe_logits_fn().detach().float().cpu()
        max_shock = float((logits_after - logits_before).abs().max().item())

    return {
        "step": int(step),
        "selected_neurons": [list(n) for n in selected_neurons],
        "ranks_before": list(ranks_before),
        "ranks_after": list(system.layer_ranks),
        "max_logit_shock": max_shock,
        "rounds_executed": len(rounds),
    }
