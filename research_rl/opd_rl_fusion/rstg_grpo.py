"""Distill Where You Fail (RSTG) + Dr. GRPO / CISPO + CW-NSR Trainer with KL Redline & BO Guardrails."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from .tt_opd import tt_opd_unbiased_reverse_kl_loss


@dataclass(frozen=True)
class GroupClassificationReport:
    """Zero-variance dead-zone audit across rollout groups."""

    total_groups: int
    group_size: int
    all_wrong_indices: tuple[int, ...]
    all_right_indices: tuple[int, ...]
    mixed_indices: tuple[int, ...]

    @property
    def all_wrong_count(self) -> int:
        return len(self.all_wrong_indices)

    @property
    def all_right_count(self) -> int:
        return len(self.all_right_indices)

    @property
    def mixed_count(self) -> int:
        return len(self.mixed_indices)

    @property
    def all_wrong_ratio(self) -> float:
        return self.all_wrong_count / float(max(self.total_groups, 1))

    @property
    def all_right_ratio(self) -> float:
        return self.all_right_count / float(max(self.total_groups, 1))

    @property
    def mixed_ratio(self) -> float:
        return self.mixed_count / float(max(self.total_groups, 1))

    @property
    def zero_variance_ratio(self) -> float:
        return (self.all_wrong_count + self.all_right_count) / float(max(self.total_groups, 1))

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_groups": self.total_groups,
            "group_size": self.group_size,
            "all_wrong_count": self.all_wrong_count,
            "all_right_count": self.all_right_count,
            "mixed_count": self.mixed_count,
            "all_wrong_ratio": round(self.all_wrong_ratio, 6),
            "all_right_ratio": round(self.all_right_ratio, 6),
            "mixed_ratio": round(self.mixed_ratio, 6),
            "zero_variance_ratio": round(self.zero_variance_ratio, 6),
            "all_wrong_indices": list(self.all_wrong_indices),
            "all_right_indices": list(self.all_right_indices),
            "mixed_indices": list(self.mixed_indices),
        }


def _normalize_reward_groups(
    group_rewards: Sequence[Sequence[float]] | Sequence[float],
    *,
    group_size: int | None = None,
) -> list[list[float]]:
    if not group_rewards:
        raise ValueError("group_rewards must be non-empty")
    first = group_rewards[0]
    if isinstance(first, (list, tuple)):
        groups = [[float(x) for x in g] for g in group_rewards]  # type: ignore[union-attr]
        k = len(groups[0])
        if k < 1 or any(len(g) != k for g in groups):
            raise ValueError("All rollout groups must have identical positive length")
        if group_size is not None and group_size != k:
            raise ValueError(f"group_size={group_size} disagrees with inferred group length {k}")
        return groups
    if group_size is None or group_size < 1:
        raise ValueError("group_size >= 1 is required when passing flat rewards")
    flat = [float(x) for x in group_rewards]  # type: ignore[arg-type]
    if len(flat) % group_size != 0:
        raise ValueError(f"len(rewards)={len(flat)} is not divisible by group_size={group_size}")
    return [flat[i : i + group_size] for i in range(0, len(flat), group_size)]


def classify_rollout_groups(
    group_rewards: Sequence[Sequence[float]] | Sequence[float],
    *,
    group_size: int | None = None,
    positive_threshold: float = 0.5,
) -> GroupClassificationReport:
    """Partition rollout groups into `all_wrong` (0/K), `all_right` (K/K), and `mixed` (contrastive)."""
    groups = _normalize_reward_groups(group_rewards, group_size=group_size)
    k = len(groups[0])
    all_wrong: list[int] = []
    all_right: list[int] = []
    mixed: list[int] = []
    for idx, grp in enumerate(groups):
        positives = sum(1 for r in grp if r >= positive_threshold)
        if positives == 0:
            all_wrong.append(idx)
        elif positives == k:
            all_right.append(idx)
        else:
            mixed.append(idx)
    return GroupClassificationReport(
        total_groups=len(groups),
        group_size=k,
        all_wrong_indices=tuple(all_wrong),
        all_right_indices=tuple(all_right),
        mixed_indices=tuple(mixed),
    )


def audit_rlvr_reward_log(path: Path | str, *, positive_threshold: float = 0.5) -> dict[str, Any]:
    """Offline CLI helper to scan historical RLVR reward logs (.json / .jsonl) for 0/K dead zones."""
    src = Path(path)
    text = src.read_text(encoding="utf-8").strip()
    groups: list[list[float]] = []
    if src.suffix == ".json":
        obj = json.loads(text)
        if isinstance(obj, dict) and "group_rewards" in obj:
            groups = _normalize_reward_groups(obj["group_rewards"])
        elif isinstance(obj, list):
            if obj and isinstance(obj[0], dict):
                for row in obj:
                    if "rewards" in row:
                        groups.append([float(x) for x in row["rewards"]])
            else:
                groups = _normalize_reward_groups(obj)
    else:
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if isinstance(row, dict) and "rewards" in row:
                groups.append([float(x) for x in row["rewards"]])
            elif isinstance(row, list):
                groups.append([float(x) for x in row])
    report = classify_rollout_groups(groups, positive_threshold=positive_threshold)
    summary = report.to_dict()
    summary["source"] = str(src)
    summary["rstg_recommended"] = report.all_wrong_ratio >= 0.15
    return summary


@dataclass(frozen=True)
class RSTGCISPOConfig:
    """Configuration for RSTG (Distill Where You Fail) + Dr. GRPO / CISPO + CW-NSR."""

    group_size: int = 4
    algo: str = "cispo"  # "cispo" or "dr_grpo"
    clip_eps: float = 0.25
    positive_threshold: float = 0.5
    cw_nsr_weight: float = 0.15
    kl_beta: float = 0.04
    kl_redline: float = 0.35
    teacher_guidance_weight: float = 0.5
    teacher_guidance_mode: str = "tt_opd"  # "tt_opd" or "filtered_sft"
    entropy_focus_quantile: float = 0.5
    dr_grpo_length_norm_constant: float | None = None
    max_grad_norm: float = 1.0

    def __post_init__(self) -> None:
        if self.group_size < 2:
            raise ValueError("group_size must be >= 2")
        if self.algo not in ("cispo", "dr_grpo"):
            raise ValueError(f"Unsupported algo '{self.algo}'; expected 'cispo' or 'dr_grpo'")
        if self.teacher_guidance_mode not in ("tt_opd", "filtered_sft"):
            raise ValueError("teacher_guidance_mode must be 'tt_opd' or 'filtered_sft'")
        if not 0.0 <= self.entropy_focus_quantile < 1.0:
            raise ValueError("entropy_focus_quantile must be in [0.0, 1.0)")


@dataclass
class RSTGLossOutput:
    """Structured loss and diagnostic telemetry from one RSTG-CISPO batch."""

    total_loss: torch.Tensor
    rl_loss: torch.Tensor
    cw_nsr_loss: torch.Tensor
    teacher_distill_loss: torch.Tensor
    kl_loss: torch.Tensor
    mean_kl: float
    kl_redline_triggered: bool
    classification: GroupClassificationReport
    active_rl_samples: int
    active_teacher_samples: int
    mixed_teacher_interference: float  # Always strictly 0.0 by construction!


def compute_dr_grpo_advantages(
    group_rewards: Sequence[Sequence[float]],
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Length- and std-unbiased Dr. GRPO group-centered advantages (r_i - mean_group(r))."""
    groups = _normalize_reward_groups(group_rewards)
    advs: list[float] = []
    for grp in groups:
        mu = sum(grp) / float(len(grp))
        advs.extend(r - mu for r in grp)
    return torch.tensor(advs, dtype=torch.float32, device=device)


def compute_high_entropy_divergence_mask(
    student_logits: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    sampled_ids: torch.Tensor | None = None,
    sampled_teacher_logprobs: torch.Tensor | None = None,
    focus_quantile: float = 0.5,
) -> torch.Tensor:
    """Select/weight high-entropy & high student-teacher divergence tokens inside `all_wrong` groups."""
    with torch.no_grad():
        log_p_s = F.log_softmax(student_logits.float(), dim=-1)
        p_s = log_p_s.exp()
        entropy = -torch.where(p_s > 0.0, p_s * log_p_s, torch.zeros_like(p_s)).sum(dim=-1)
        score = entropy
        if sampled_ids is not None and sampled_teacher_logprobs is not None:
            lp_s_y = log_p_s.gather(-1, sampled_ids.to(device=log_p_s.device, dtype=torch.long).unsqueeze(-1)).squeeze(-1)
            lp_t_y = sampled_teacher_logprobs.to(device=log_p_s.device, dtype=torch.float32)
            divergence = (lp_s_y - lp_t_y).abs()
            score = score + divergence

        active = response_mask.to(device=student_logits.device, dtype=torch.bool)
        if focus_quantile <= 0.0 or not bool(active.any().item()):
            return active.to(dtype=torch.float32)

        weights = torch.zeros_like(score, dtype=torch.float32)
        for b in range(score.shape[0]):
            pos = active[b]
            if not bool(pos.any().item()):
                continue
            vals = score[b][pos]
            thresh = torch.quantile(vals, q=float(focus_quantile))
            selected = pos & (score[b] >= thresh)
            if not bool(selected.any().item()):
                selected = pos
            weights[b] = selected.to(dtype=torch.float32)
        return weights


def low_variance_kl(cur_logprobs: torch.Tensor, ref_logprobs: torch.Tensor) -> torch.Tensor:
    """Non-negative Schulman low-variance KL estimator: exp(ref - cur) - (ref - cur) - 1."""
    delta = (ref_logprobs.float().detach() - cur_logprobs.float()).clamp(min=-10.0, max=10.0)
    return torch.expm1(delta) - delta


class RSTGCISPOTrainer:
    """Unified trainer fusing Distill Where You Fail (RSTG), Dr. GRPO/CISPO, CW-NSR, and KL/BO guardrails.

    Strict De-Conflict Invariant:
      - `mixed` groups (0 < positives < K): pure on-policy CISPO / Dr. GRPO + optional CW-NSR ONLY.
        Teacher distillation NEVER touches `mixed` groups (`mixed_teacher_interference == 0.0`).
      - `all_wrong` groups (0 / K zero-variance dead zone): on-demand teacher guidance ONLY
        (TT-OPD focused on high-entropy/high-divergence tokens, or filtered teacher positive-trajectory SFT).
      - `all_right` groups (K / K): zero policy gradient, zero teacher guidance.
    """

    def __init__(
        self,
        config: RSTGCISPOConfig | None = None,
        *,
        scheduler: Any | None = None,
    ) -> None:
        self.config = config or RSTGCISPOConfig()
        self.scheduler = scheduler
        self.history: list[dict[str, Any]] = []

    def compute_batch_loss(
        self,
        *,
        student_logits: torch.Tensor,
        sampled_ids: torch.Tensor,
        old_logprobs: torch.Tensor,
        response_mask: torch.Tensor,
        group_rewards: Sequence[Sequence[float]],
        ref_logprobs: torch.Tensor | None = None,
        teacher_topk_ids: torch.Tensor | None = None,
        teacher_topk_logprobs: torch.Tensor | None = None,
        teacher_sampled_logprobs: torch.Tensor | None = None,
        filtered_teacher_sft_logits: torch.Tensor | None = None,
        filtered_teacher_sft_targets: torch.Tensor | None = None,
        filtered_teacher_sft_mask: torch.Tensor | None = None,
    ) -> RSTGLossOutput:
        cfg = self.config
        device = student_logits.device
        groups = _normalize_reward_groups(group_rewards, group_size=cfg.group_size)
        classification = classify_rollout_groups(groups, positive_threshold=cfg.positive_threshold)

        n_samples = len(groups) * cfg.group_size
        if student_logits.shape[0] != n_samples:
            raise ValueError(f"Expected batch size {n_samples} (= G*K), got {student_logits.shape[0]}")

        mask_f = response_mask.to(device=device, dtype=torch.float32)
        s_ids = sampled_ids.to(device=device, dtype=torch.long)
        log_p_s = F.log_softmax(student_logits.float(), dim=-1)
        cur_lp = log_p_s.gather(-1, s_ids.unsqueeze(-1)).squeeze(-1)
        old_lp = old_logprobs.to(device=device, dtype=torch.float32).detach()

        # Build explicit sample-level boolean masks for mixed vs all_wrong groups.
        mixed_sample_idx: list[int] = []
        for g in classification.mixed_indices:
            mixed_sample_idx.extend(range(g * cfg.group_size, (g + 1) * cfg.group_size))

        all_wrong_sample_idx: list[int] = []
        for g in classification.all_wrong_indices:
            all_wrong_sample_idx.extend(range(g * cfg.group_size, (g + 1) * cfg.group_size))

        zero = student_logits.sum() * 0.0

        # 1. Mixed groups: pure on-policy Dr.GRPO / CISPO + optional CW-NSR (ZERO teacher interference).
        rl_loss = zero
        cw_nsr_loss = zero
        if mixed_sample_idx:
            idx_t = torch.tensor(mixed_sample_idx, dtype=torch.long, device=device)
            adv_all = compute_dr_grpo_advantages(groups, device=device)
            adv_mix = adv_all[idx_t].unsqueeze(-1)  # (N_mix, 1)
            cur_mix = cur_lp[idx_t]
            old_mix = old_lp[idx_t]
            mask_mix = mask_f[idx_t]

            ratio = (cur_mix - old_mix).clamp(min=-10.0, max=10.0).exp()
            low = max(1e-3, 1.0 - cfg.clip_eps)
            high = 1.0 + cfg.clip_eps
            if cfg.algo == "cispo":
                # CISPO: detached clipped importance weight preserves long-tail token gradients.
                weight = ratio.detach().clamp(min=low, max=high)
                token_obj = -(weight * cur_mix * adv_mix)
            else:
                # Dr. GRPO clipped surrogate with length-unbiased denominator.
                surr1 = ratio * adv_mix
                surr2 = ratio.clamp(min=low, max=high) * adv_mix
                token_obj = -torch.minimum(surr1, surr2)

            if cfg.dr_grpo_length_norm_constant is not None and cfg.dr_grpo_length_norm_constant > 0:
                denom = float(len(mixed_sample_idx)) * float(cfg.dr_grpo_length_norm_constant)
            else:
                denom = mask_mix.sum().clamp_min(1.0)
            rl_loss = (token_obj * mask_mix).sum() / denom

            # Optional CW-NSR: suppress high-confidence wrong trajectories inside mixed groups.
            if cfg.cw_nsr_weight > 0.0:
                flat_rewards = torch.tensor([r for grp in groups for r in grp], dtype=torch.float32, device=device)
                neg_mask = (flat_rewards[idx_t] < cfg.positive_threshold).to(dtype=torch.float32).unsqueeze(-1)
                if bool((neg_mask * mask_mix).sum().item() > 0):
                    # Confidence weight = detach(p_s(y)) penalizes confident mistakes more strongly.
                    conf = cur_mix.detach().exp()
                    # Minimizing +(conf * cur_mix) pushes down log-prob of high-confidence wrong tokens.
                    cw_denom = (neg_mask * mask_mix).sum().clamp_min(1.0)
                    cw_nsr_loss = (conf * cur_mix * neg_mask * mask_mix).sum() / cw_denom

        # 2. All-wrong groups (0/K zero-variance dead zone): on-demand RSTG teacher guidance ONLY.
        teacher_distill_loss = zero
        active_teacher_samples = 0
        if all_wrong_sample_idx and cfg.teacher_guidance_weight > 0.0:
            if cfg.teacher_guidance_mode == "tt_opd":
                if (
                    teacher_topk_ids is not None
                    and teacher_topk_logprobs is not None
                    and teacher_sampled_logprobs is not None
                ):
                    idx_w = torch.tensor(all_wrong_sample_idx, dtype=torch.long, device=device)
                    w_logits = student_logits[idx_w]
                    w_sampled = s_ids[idx_w]
                    w_topk_ids = teacher_topk_ids[idx_w]
                    w_topk_lp = teacher_topk_logprobs[idx_w]
                    w_sampled_t_lp = teacher_sampled_logprobs[idx_w]
                    w_mask = response_mask[idx_w].to(device=device, dtype=torch.bool)
                    focus_weights = compute_high_entropy_divergence_mask(
                        w_logits,
                        w_mask,
                        sampled_ids=w_sampled,
                        sampled_teacher_logprobs=w_sampled_t_lp,
                        focus_quantile=cfg.entropy_focus_quantile,
                    )
                    teacher_distill_loss = tt_opd_unbiased_reverse_kl_loss(
                        w_logits,
                        w_sampled,
                        w_topk_ids,
                        w_topk_lp,
                        w_sampled_t_lp,
                        mask=focus_weights,
                        reduction="mean",
                    )
                    active_teacher_samples = len(all_wrong_sample_idx)
            elif (
                cfg.teacher_guidance_mode == "filtered_sft"
                and filtered_teacher_sft_logits is not None
                and filtered_teacher_sft_targets is not None
            ):
                sft_logits = filtered_teacher_sft_logits.float()
                sft_targets = filtered_teacher_sft_targets.to(device=sft_logits.device, dtype=torch.long)
                ce = F.cross_entropy(
                    sft_logits.reshape(-1, sft_logits.shape[-1]),
                    sft_targets.reshape(-1),
                    reduction="none",
                ).reshape(sft_targets.shape)
                if filtered_teacher_sft_mask is not None:
                    sm = filtered_teacher_sft_mask.to(device=sft_logits.device, dtype=torch.float32)
                    teacher_distill_loss = (ce * sm).sum() / sm.sum().clamp_min(1.0)
                else:
                    teacher_distill_loss = ce.mean()
                active_teacher_samples = int(sft_targets.shape[0])

        # 3. Frozen reference KL guardrail (anti-drift redline from #31/#32-B lessons).
        kl_loss = zero
        mean_kl = 0.0
        kl_redline_triggered = False
        if ref_logprobs is not None:
            ref_lp = ref_logprobs.to(device=device, dtype=torch.float32).detach()
            kl_per_tok = low_variance_kl(cur_lp, ref_lp)
            kl_loss = (kl_per_tok * mask_f).sum() / mask_f.sum().clamp_min(1.0)
            mean_kl = float(kl_loss.detach().item())
            kl_redline_triggered = mean_kl > float(cfg.kl_redline)

        total_loss = (
            rl_loss
            + cfg.cw_nsr_weight * cw_nsr_loss
            + cfg.teacher_guidance_weight * teacher_distill_loss
            + cfg.kl_beta * kl_loss
        )
        return RSTGLossOutput(
            total_loss=total_loss,
            rl_loss=rl_loss,
            cw_nsr_loss=cw_nsr_loss,
            teacher_distill_loss=teacher_distill_loss,
            kl_loss=kl_loss,
            mean_kl=mean_kl,
            kl_redline_triggered=kl_redline_triggered,
            classification=classification,
            active_rl_samples=len(mixed_sample_idx),
            active_teacher_samples=active_teacher_samples,
            mixed_teacher_interference=0.0,
        )

    def optimization_step(
        self,
        *,
        params: Sequence[torch.nn.Parameter],
        optimizer: torch.optim.Optimizer,
        loss_output: RSTGLossOutput,
    ) -> dict[str, Any]:
        """Run guarded optimization step: refuses update on KL redline breach and ticks BO scheduler."""
        if loss_output.kl_redline_triggered:
            optimizer.zero_grad(set_to_none=True)
            rec = {
                "applied": False,
                "reason": "kl_redline_exceeded",
                "mean_kl": loss_output.mean_kl,
                "kl_redline": self.config.kl_redline,
            }
            self.history.append(rec)
            return rec

        if not loss_output.total_loss.requires_grad:
            rec = {
                "applied": False,
                "reason": "zero_grad_batch",
                "mean_kl": loss_output.mean_kl,
            }
            self.history.append(rec)
            return rec

        optimizer.zero_grad(set_to_none=True)
        loss_output.total_loss.backward()
        clip_norm = float(
            getattr(self.scheduler, "current_clip_norm", self.config.max_grad_norm)
            if self.scheduler is not None
            else self.config.max_grad_norm
        )
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, clip_norm).item())
        optimizer.step()
        if self.scheduler is not None and hasattr(self.scheduler, "step"):
            try:
                self.scheduler.step(grad_norm=grad_norm)
            except TypeError:
                self.scheduler.step()
        rec = {
            "applied": True,
            "loss": float(loss_output.total_loss.detach().item()),
            "rl_loss": float(loss_output.rl_loss.detach().item()),
            "teacher_distill_loss": float(loss_output.teacher_distill_loss.detach().item()),
            "mean_kl": loss_output.mean_kl,
            "grad_norm": grad_norm,
            "all_wrong_ratio": loss_output.classification.all_wrong_ratio,
            "mixed_ratio": loss_output.classification.mixed_ratio,
        }
        self.history.append(rec)
        return rec


def _main() -> None:
    parser = argparse.ArgumentParser(description="Audit offline RLVR reward logs for 0/K zero-variance dead zones.")
    parser.add_argument("--audit-log", required=True, help="Path to .json or .jsonl rollout rewards log.")
    parser.add_argument("--positive-threshold", type=float, default=0.5)
    args = parser.parse_args()
    summary = audit_rlvr_reward_log(args.audit_log, positive_threshold=args.positive_threshold)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _main()
