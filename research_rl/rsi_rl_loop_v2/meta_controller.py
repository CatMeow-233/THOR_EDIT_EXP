"""V2 lightweight (< 16 KB) meta self-edit controller pi_phi over 4 weight-modifying operators + entropy reg."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import Sequence

import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from RSI.guard import tensor_fingerprint
from research_rl.rsi_rl_loop.diagnostics import BLOCK_FEATURE_DIM, GLOBAL_FEATURE_DIM
from research_rl.rsi_rl_loop.meta_controller import MAX_CONTROLLER_BYTES, MetaAction, MetaTransition

from .operators import OPERATOR_NAMES_V2, STEP_MULTIPLIERS


def action_entropy_stats(
    op_ids: Sequence[int],
    op_names: Sequence[str] = OPERATOR_NAMES_V2,
) -> dict:
    """Compute exact action counts, probabilities, Shannon entropy (nats), and normalized entropy."""
    total = len(op_ids)
    raw_counts = Counter(int(i) for i in op_ids)
    counts = {name: int(raw_counts.get(idx, 0)) for idx, name in enumerate(op_names)}
    probs = {name: (counts[name] / total if total else 0.0) for name in op_names}
    ent = 0.0
    for p in probs.values():
        if p > 0.0:
            ent -= p * math.log(p)
    max_ent = math.log(len(op_names)) if len(op_names) > 1 else 1.0
    return {
        "total_actions": total,
        "action_counts": counts,
        "operator_distribution": probs,
        "action_entropy_nats": float(ent),
        "action_entropy_normalized": float(ent / max_ent) if max_ent > 0 else 0.0,
    }


class MetaSelfEditPolicyV2(nn.Module):
    """Parameter-efficient (< 16 KB) joint RL policy over (top-k blocks, 4 weight ops, step tier)."""

    def __init__(
        self,
        block_dim: int = BLOCK_FEATURE_DIM,
        global_dim: int = GLOBAL_FEATURE_DIM,
        num_ops: int = len(OPERATOR_NAMES_V2),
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

        ctx_dim = 2 * block_dim + global_dim
        self.ctx_fc1 = nn.Linear(ctx_dim, head_hidden)
        self.op_head = nn.Linear(head_hidden, num_ops)
        self.step_head = nn.Linear(head_hidden, num_steps)

        for mod in (self.block_fc1, self.block_fc2, self.ctx_fc1, self.op_head, self.step_head):
            nn.init.xavier_uniform_(mod.weight, generator=gen, gain=0.6)
            nn.init.zeros_(mod.bias)

        if self.parameter_bytes() >= MAX_CONTROLLER_BYTES:
            raise RuntimeError(
                f"MetaSelfEditPolicyV2 exceeds 16 KB budget: {self.parameter_bytes()} bytes"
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
        """Return (block_logits [B], op_logits [4], step_logits [3])."""
        bf = block_features.float()
        gf = global_features.float()
        block_logits = self.block_fc2(torch.tanh(self.block_fc1(bf))).squeeze(-1)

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
        """Sample or select (top-k blocks without replacement, operator in 0..3, step tier)."""
        block_logits, op_logits, step_logits = self.forward(block_features, global_features)
        tau = max(0.05, float(policy_temperature))
        block_logits = block_logits / tau
        op_logits = op_logits / tau
        step_logits = step_logits / tau
        n_blocks = int(block_logits.shape[0])
        k = max(1, min(int(top_k), n_blocks))

        selected: list[int] = []
        block_log_prob = torch.zeros((), dtype=torch.float32)
        block_entropy = torch.zeros((), dtype=torch.float32)
        available_mask = torch.ones(n_blocks, dtype=torch.bool)

        for _ in range(k):
            masked_logits = block_logits.masked_fill(~available_mask, -1e9)
            probs = F.softmax(masked_logits, dim=-1)
            log_probs = F.log_softmax(masked_logits, dim=-1)
            ent = -(probs[available_mask] * log_probs[available_mask]).sum()
            block_entropy = block_entropy + ent
            if deterministic:
                choice = int(masked_logits.argmax().item())
            else:
                u = float(torch.rand((), generator=rng).item()) if rng is not None else float(torch.rand(()).item())
                cdf = probs.cumsum(dim=-1)
                choice = int((cdf <= u * float(cdf[-1].item())).sum().clamp(max=n_blocks - 1).item())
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

    def evaluate_action_components(
        self,
        block_features: torch.Tensor,
        global_features: torch.Tensor,
        block_indices: Sequence[int],
        op_id: int,
        step_tier: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return differentiable (total_log_prob, total_entropy, op_entropy) for a recorded action."""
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
        op_ent = op_dist.entropy()
        total_lp = block_lp + op_dist.log_prob(torch.tensor(int(op_id))) + step_dist.log_prob(torch.tensor(int(step_tier)))
        total_ent = (block_ent / max(len(block_indices), 1)) + op_ent + step_dist.entropy()
        return total_lp, total_ent, op_ent


class MetaRLTrainerV2:
    """V2 outer Meta-RL trainer with debiased EMA+group baseline and explicit entropy regularization."""

    def __init__(
        self,
        policy: MetaSelfEditPolicyV2,
        *,
        lr: float = 1.8e-2,
        entropy_coef: float = 0.04,
        op_entropy_boost: float = 0.02,
        baseline_momentum: float = 0.70,
        grad_clip: float = 1.0,
    ) -> None:
        self.policy = policy
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=float(lr))
        self.entropy_coef = float(entropy_coef)
        self.op_entropy_boost = float(op_entropy_boost)
        self.baseline_momentum = float(baseline_momentum)
        self.grad_clip = float(grad_clip)
        self.running_baseline = 0.0
        self.baseline_steps = 0
        self.update_steps = 0

    def state_dict(self) -> dict:
        return {
            "optimizer": self.optimizer.state_dict(),
            "running_baseline": float(self.running_baseline),
            "baseline_steps": int(self.baseline_steps),
            "update_steps": int(self.update_steps),
            "entropy_coef": float(self.entropy_coef),
            "op_entropy_boost": float(self.op_entropy_boost),
            "baseline_momentum": float(self.baseline_momentum),
        }

    def load_state_dict(self, state: dict) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        self.running_baseline = float(state["running_baseline"])
        self.baseline_steps = int(state["baseline_steps"])
        self.update_steps = int(state["update_steps"])

    def update(self, transitions: Sequence[MetaTransition]) -> dict:
        """Perform one debiased REINFORCE + entropy-regularized policy gradient step."""
        if not transitions:
            return {
                "updated": False,
                "loss": 0.0,
                "entropy": 0.0,
                "op_entropy": 0.0,
                "grad_norm": 0.0,
                "phi_delta_norm": 0.0,
            }

        rewards = torch.tensor([float(t.reward) for t in transitions], dtype=torch.float32)
        mean_r = float(rewards.mean().item())

        # Debiased EMA baseline: compute baseline BEFORE incorporating current batch to avoid self-leakage
        if self.baseline_steps == 0:
            debiased_baseline = 0.0
        else:
            bias_corr = 1.0 - (self.baseline_momentum ** self.baseline_steps)
            debiased_baseline = self.running_baseline / max(bias_corr, 1e-6)

        std_r = float(rewards.std(unbiased=False).item())
        if len(transitions) > 1 and std_r > 1e-4:
            group_adv = (rewards - rewards.mean()) / (std_r + 1e-4)
            base_adv = rewards - debiased_baseline
            advantages = 0.60 * group_adv + 0.40 * base_adv
        else:
            advantages = rewards - debiased_baseline
            if float(advantages.abs().max().item()) < 1e-4:
                advantages = rewards

        # Update running EMA baseline after advantage calculation
        self.running_baseline = (
            self.baseline_momentum * self.running_baseline + (1.0 - self.baseline_momentum) * mean_r
        )
        self.baseline_steps += 1

        before = [p.detach().clone() for p in self.policy.parameters()]
        self.optimizer.zero_grad(set_to_none=True)
        pg_terms = []
        ent_terms = []
        op_ent_terms = []
        for tr, adv in zip(transitions, advantages.tolist(), strict=True):
            lp, ent, op_ent = self.policy.evaluate_action_components(
                tr.block_features, tr.global_features, tr.block_indices, tr.op_id, tr.step_tier
            )
            pg_terms.append(-lp * float(adv))
            ent_terms.append(ent)
            op_ent_terms.append(op_ent)

        pg_loss = torch.stack(pg_terms).mean()
        mean_ent = torch.stack(ent_terms).mean()
        mean_op_ent = torch.stack(op_ent_terms).mean()
        # Explicit entropy regularization (total entropy + extra operator-head anti-collapse term)
        loss = pg_loss - self.entropy_coef * mean_ent - self.op_entropy_boost * mean_op_ent
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.grad_clip).item())
        self.optimizer.step()
        self.update_steps += 1

        sq = sum(
            float(((p.detach() - b) ** 2).sum().item())
            for p, b in zip(self.policy.parameters(), before, strict=True)
        )
        return {
            "updated": True,
            "update_step": self.update_steps,
            "loss": float(loss.detach().item()),
            "pg_loss": float(pg_loss.detach().item()),
            "entropy": float(mean_ent.detach().item()),
            "op_entropy": float(mean_op_ent.detach().item()),
            "mean_reward": mean_r,
            "debiased_baseline": float(debiased_baseline),
            "grad_norm": grad_norm,
            "phi_delta_norm": math.sqrt(max(0.0, sq)),
        }


__all__ = [
    "MAX_CONTROLLER_BYTES",
    "MetaAction",
    "MetaTransition",
    "MetaSelfEditPolicyV2",
    "MetaRLTrainerV2",
    "action_entropy_stats",
]
