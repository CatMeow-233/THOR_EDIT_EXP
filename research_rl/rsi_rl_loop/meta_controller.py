"""Lightweight (< 16 KB) trainable RL meta self-edit controller pi_phi(a_t | s_t)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from RSI.guard import tensor_fingerprint

from .diagnostics import BLOCK_FEATURE_DIM, GLOBAL_FEATURE_DIM
from .operators import OPERATOR_NAMES, STEP_MULTIPLIERS


MAX_CONTROLLER_BYTES = 16 * 1024  # Strict < 16 KB parameter budget


@dataclass(frozen=True)
class MetaAction:
    block_indices: list[int]
    op_id: int
    step_tier: int
    log_prob: torch.Tensor
    entropy: torch.Tensor
    op_probs: list[float]


class MetaSelfEditPolicy(nn.Module):
    """Parameter-efficient (< 16 KB) joint RL policy over (top-k blocks, operator, step tier)."""

    def __init__(
        self,
        block_dim: int = BLOCK_FEATURE_DIM,
        global_dim: int = GLOBAL_FEATURE_DIM,
        num_ops: int = len(OPERATOR_NAMES),
        num_steps: int = len(STEP_MULTIPLIERS),
        block_hidden: int = 24,
        head_hidden: int = 32,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.block_dim = int(block_dim)
        self.global_dim = int(global_dim)
        self.num_ops = int(num_ops)
        self.num_steps = int(num_steps)

        gen = torch.Generator(device="cpu").manual_seed(seed + 101)
        self.block_fc1 = nn.Linear(block_dim, block_hidden)
        self.block_fc2 = nn.Linear(block_hidden, 1)

        # Pooled block features (mean + max = 2 * block_dim) + global_dim
        ctx_dim = 2 * block_dim + global_dim
        self.ctx_fc1 = nn.Linear(ctx_dim, head_hidden)
        self.op_head = nn.Linear(head_hidden, num_ops)
        self.step_head = nn.Linear(head_hidden, num_steps)

        # Deterministic clean initialization
        for mod in (self.block_fc1, self.block_fc2, self.ctx_fc1, self.op_head, self.step_head):
            nn.init.xavier_uniform_(mod.weight, generator=gen, gain=0.6)
            nn.init.zeros_(mod.bias)

        if self.parameter_bytes() >= MAX_CONTROLLER_BYTES:
            raise RuntimeError(
                f"MetaSelfEditPolicy exceeds 16 KB budget: {self.parameter_bytes()} bytes"
            )

    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def parameter_bytes(self) -> int:
        return int(sum(p.numel() * p.element_size() for p in self.parameters()))

    def fingerprint(self) -> str:
        return tensor_fingerprint({k: v.detach().cpu() for k, v in self.state_dict().items()})

    def forward(
        self,
        block_features: torch.Tensor,
        global_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (block_logits [B], op_logits [5], step_logits [3])."""
        bf = block_features.float()
        gf = global_features.float()
        block_logits = self.block_fc2(torch.tanh(self.block_fc1(bf))).squeeze(-1)  # [B]

        mean_b = bf.mean(dim=0)
        max_b = bf.max(dim=0).values
        ctx = torch.cat([mean_b, max_b, gf], dim=0)
        h = torch.tanh(self.ctx_fc1(ctx))
        op_logits = self.op_head(h)
        step_logits = self.step_head(h)
        return block_logits, op_logits, step_logits

    def act(
        self,
        block_features: torch.Tensor,
        global_features: torch.Tensor,
        *,
        top_k: int = 3,
        deterministic: bool = False,
        policy_temperature: float = 1.0,
        rng: torch.Generator | None = None,
    ) -> MetaAction:
        """Sample or select (top-k blocks without replacement, operator, step tier)."""
        block_logits, op_logits, step_logits = self.forward(block_features, global_features)
        tau = max(0.05, float(policy_temperature))
        block_logits = block_logits / tau
        op_logits = op_logits / tau
        step_logits = step_logits / tau
        n_blocks = int(block_logits.shape[0])
        k = max(1, min(int(top_k), n_blocks))

        # Sequential Plackett-Luce without-replacement sampling for exact differentiable log-prob
        selected: list[int] = []
        block_log_prob = torch.zeros((), dtype=torch.float32)
        block_entropy = torch.zeros((), dtype=torch.float32)
        available_mask = torch.ones(n_blocks, dtype=torch.bool)

        for _ in range(k):
            masked_logits = block_logits.masked_fill(~available_mask, -1e9)
            probs = F.softmax(masked_logits, dim=-1)
            log_probs = F.log_softmax(masked_logits, dim=-1)
            # Analytical entropy over remaining available blocks
            ent = -(probs[available_mask] * log_probs[available_mask]).sum()
            block_entropy = block_entropy + ent
            if deterministic:
                choice = int(masked_logits.argmax().item())
            else:
                u = float(torch.rand((), generator=rng).item()) if rng is not None else float(torch.rand(()).item())
                cdf = probs.cumsum(dim=-1)
                choice = int((cdf <= u * float(cdf[-1].item())).sum().clamp(max=n_blocks - 1).item())
                # Guard against rare zero-prob rounding collision
                if not bool(available_mask[choice]):
                    choice = int(torch.nonzero(available_mask, as_tuple=False)[0].item())
            selected.append(choice)
            block_log_prob = block_log_prob + log_probs[choice]
            available_mask = available_mask.clone()
            available_mask[choice] = False

        op_dist = Categorical(logits=op_logits)
        step_dist = Categorical(logits=step_logits)
        if deterministic:
            op_idx = int(op_logits.argmax().item())
            step_idx = int(step_logits.argmax().item())
        else:
            op_probs = op_dist.probs.detach()
            u_op = float(torch.rand((), generator=rng).item()) if rng is not None else float(torch.rand(()).item())
            op_idx = int((op_probs.cumsum(dim=-1) <= u_op).sum().clamp(max=self.num_ops - 1).item())

            st_probs = step_dist.probs.detach()
            u_st = float(torch.rand((), generator=rng).item()) if rng is not None else float(torch.rand(()).item())
            step_idx = int((st_probs.cumsum(dim=-1) <= u_st).sum().clamp(max=self.num_steps - 1).item())

        op_t = torch.tensor(op_idx, dtype=torch.long)
        st_t = torch.tensor(step_idx, dtype=torch.long)
        total_lp = block_log_prob + op_dist.log_prob(op_t) + step_dist.log_prob(st_t)
        total_ent = (block_entropy / k) + op_dist.entropy() + step_dist.entropy()
        return MetaAction(
            block_indices=selected,
            op_id=op_idx,
            step_tier=step_idx,
            log_prob=total_lp,
            entropy=total_ent,
            op_probs=[float(x) for x in op_dist.probs.detach().tolist()],
        )

    def evaluate_action(
        self,
        block_features: torch.Tensor,
        global_features: torch.Tensor,
        block_indices: Sequence[int],
        op_id: int,
        step_tier: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Re-compute differentiable (log_prob, entropy) for a recorded action."""
        block_logits, op_logits, step_logits = self.forward(block_features, global_features)
        n_blocks = int(block_logits.shape[0])
        available_mask = torch.ones(n_blocks, dtype=torch.bool)
        block_lp = torch.zeros((), dtype=torch.float32)
        block_ent = torch.zeros((), dtype=torch.float32)
        for choice in block_indices:
            masked_logits = block_logits.masked_fill(~available_mask, -1e9)
            probs = F.softmax(masked_logits, dim=-1)
            log_probs = F.log_softmax(masked_logits, dim=-1)
            block_ent = block_ent - (probs[available_mask] * log_probs[available_mask]).sum()
            block_lp = block_lp + log_probs[int(choice)]
            available_mask = available_mask.clone()
            available_mask[int(choice)] = False

        op_dist = Categorical(logits=op_logits)
        step_dist = Categorical(logits=step_logits)
        total_lp = block_lp + op_dist.log_prob(torch.tensor(int(op_id))) + step_dist.log_prob(torch.tensor(int(step_tier)))
        total_ent = (block_ent / max(len(block_indices), 1)) + op_dist.entropy() + step_dist.entropy()
        return total_lp, total_ent


@dataclass
class MetaTransition:
    block_features: torch.Tensor
    global_features: torch.Tensor
    block_indices: list[int]
    op_id: int
    step_tier: int
    reward: float
    accepted: bool
    net_gain: float


class MetaRLTrainer:
    """Outer Meta-RL trainer updating phi -> phi* with GRPO-style group-relative baseline + entropy."""

    def __init__(
        self,
        policy: MetaSelfEditPolicy,
        *,
        lr: float = 1.5e-2,
        entropy_coef: float = 0.03,
        baseline_momentum: float = 0.75,
        grad_clip: float = 1.0,
    ) -> None:
        self.policy = policy
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=float(lr))
        self.entropy_coef = float(entropy_coef)
        self.baseline_momentum = float(baseline_momentum)
        self.grad_clip = float(grad_clip)
        self.running_baseline = 0.0
        self._has_baseline = False
        self.update_steps = 0

    def update(self, transitions: Sequence[MetaTransition]) -> dict:
        """Perform one variance-reduced policy gradient step on collected episode transitions."""
        if not transitions:
            return {"updated": False, "loss": 0.0, "entropy": 0.0, "grad_norm": 0.0}

        rewards = torch.tensor([float(t.reward) for t in transitions], dtype=torch.float32)
        mean_r = float(rewards.mean().item())
        if not self._has_baseline:
            self.running_baseline = mean_r
            self._has_baseline = True
        else:
            self.running_baseline = (
                self.baseline_momentum * self.running_baseline + (1.0 - self.baseline_momentum) * mean_r
            )

        # Combine group-relative advantage (when variance > 0) with EMA baseline so even uniform batches get clean sign
        std_r = float(rewards.std(unbiased=False).item())
        if std_r > 1e-4:
            advantages = 0.65 * ((rewards - rewards.mean()) / (std_r + 1e-4)) + 0.35 * (rewards - self.running_baseline)
        else:
            advantages = rewards - self.running_baseline
            # Ensure strictly negative uniform batch pushes probability away from failing actions
            if float(advantages.abs().max().item()) < 1e-4:
                advantages = rewards

        before = [p.detach().clone() for p in self.policy.parameters()]
        self.optimizer.zero_grad(set_to_none=True)
        pg_terms = []
        ent_terms = []
        for tr, adv in zip(transitions, advantages.tolist(), strict=True):
            lp, ent = self.policy.evaluate_action(
                tr.block_features, tr.global_features, tr.block_indices, tr.op_id, tr.step_tier
            )
            pg_terms.append(-lp * float(adv))
            ent_terms.append(ent)

        pg_loss = torch.stack(pg_terms).mean()
        mean_ent = torch.stack(ent_terms).mean()
        loss = pg_loss - self.entropy_coef * mean_ent
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.grad_clip).item())
        self.optimizer.step()
        self.update_steps += 1

        sq = sum(float(((p.detach() - b) ** 2).sum().item()) for p, b in zip(self.policy.parameters(), before, strict=True))
        return {
            "updated": True,
            "update_step": self.update_steps,
            "loss": float(loss.detach().item()),
            "pg_loss": float(pg_loss.detach().item()),
            "entropy": float(mean_ent.detach().item()),
            "mean_reward": mean_r,
            "running_baseline": float(self.running_baseline),
            "grad_norm": grad_norm,
            "phi_delta_norm": math.sqrt(max(0.0, sq)),
        }
