"""Multi-source neural diagnostic state extractor for RSI-RL self-editing.

Fixes the #24 static-demo limitation where confidence-only localization lost to random
selection by combining:
  1. Activation-difference lottery features (Ch.5 ``network/formula`` spirit):
     contrastive activation difference |a_fail - a_pass| between incorrect and correct
     samples on ``dev_support``.
  2. Neuron confidence & entropy calibration residual (Ch.6 ``RSI`` spirit):
     overconfident-error signal max(0, conf - correct) weighted by block activation.
  3. Adapter delta / gradient-perturbation sensitivity norm.
  4. Negative repulsion distance from recently rejected (block_mask, op_id) edit recipes.
  5. Optimizer (Adafactor+AutoClip) & ZeroProbeWatchdog health scalars.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch

from network.formula.ticket import count_hooks

from .channels import EditableQwenSystem, ScoredGeneration, generate_with_confidence
from .tasks import RSITask, verify_task_answer


BLOCK_FEATURE_DIM = 8
GLOBAL_FEATURE_DIM = 6


@dataclass(frozen=True)
class DiagnosticState:
    block_features: torch.Tensor          # [B, 8] FP32 CPU
    global_features: torch.Tensor         # [6] FP32 CPU
    activation_diff_scores: list[float]   # [B]
    block_confidences: list[float]        # [B]
    overconfident_error_scores: list[float]  # [B]
    support_rollouts: list[ScoredGeneration]
    support_verdicts: list[dict]
    support_rewards: list[int]
    support_accuracy: float
    support_brier: float
    support_format_rate: float
    hooks_after_cleanup: int


def compute_calibration_metrics(
    confidences: Sequence[float],
    corrects: Sequence[int],
    *,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute exact ECE, Brier score, mean confidence, accuracy, and calibration gap."""
    n = len(corrects)
    if n == 0:
        return {
            "accuracy": 0.0,
            "mean_confidence": 0.0,
            "calibration_gap": 0.0,
            "ece": 0.0,
            "brier": 0.0,
        }
    c = torch.tensor([float(x) for x in confidences], dtype=torch.float64).clamp(0.0, 1.0)
    y = torch.tensor([float(x) for x in corrects], dtype=torch.float64)
    acc = float(y.mean().item())
    mean_c = float(c.mean().item())
    brier = float(((c - y) ** 2).mean().item())
    ece = 0.0
    edges = torch.linspace(0.0, 1.0, n_bins + 1, dtype=torch.float64)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (c > lo) & (c <= hi) if b > 0 else (c >= lo) & (c <= hi)
        if bool(m.any()):
            ece += float(m.to(torch.float64).mean().item()) * abs(
                float(c[m].mean().item()) - float(y[m].mean().item())
            )
    return {
        "accuracy": acc,
        "mean_confidence": mean_c,
        "calibration_gap": mean_c - acc,
        "ece": ece,
        "brier": brier,
    }


class NegativeRepulsionArchive:
    """Tracks recently rejected edit recipes (block_mask, op_id) for negative repulsion features."""

    def __init__(self, num_blocks: int, *, maxlen: int = 16) -> None:
        self.num_blocks = int(num_blocks)
        self.maxlen = int(maxlen)
        self._records: list[tuple[torch.Tensor, int]] = []

    def record_rejection(self, block_indices: Sequence[int], op_id: int) -> None:
        mask = torch.zeros(self.num_blocks, dtype=torch.float32)
        for idx in block_indices:
            if 0 <= int(idx) < self.num_blocks:
                mask[int(idx)] = 1.0
        self._records.append((mask, int(op_id)))
        if len(self._records) > self.maxlen:
            del self._records[0]

    def block_repulsion_scores(self) -> list[float]:
        """Per-block repulsion intensity in [0, 1]: higher means recently rejected often."""
        if not self._records:
            return [0.0] * self.num_blocks
        # Exponentially decay older rejections so the archive stays responsive.
        weights = torch.tensor(
            [0.85 ** (len(self._records) - 1 - i) for i in range(len(self._records))],
            dtype=torch.float32,
        )
        stacked = torch.stack([rec[0] for rec in self._records], dim=0)  # [R, B]
        scores = (stacked * weights[:, None]).sum(dim=0) / weights.sum().clamp_min(1e-6)
        return [float(x) for x in scores.clamp(0.0, 1.0).tolist()]

    def reset(self) -> None:
        self._records.clear()


@torch.no_grad()
def extract_diagnostic_state(
    system: EditableQwenSystem,
    support_tasks: Sequence[RSITask],
    *,
    draws: int = 4,
    max_new_tokens: int = 10,
    temperature: float = 0.85,
    seed: int = 0,
    repulsion_archive: NegativeRepulsionArchive | None = None,
    recent_sensitivities: Sequence[float] | None = None,
    optimizer_norm_scale: float = 0.0,
    watchdog_reject_rate: float = 0.0,
    recent_accept_rate: float = 0.5,
) -> DiagnosticState:
    """Extract multi-source per-block & global diagnostics strictly from ``dev_support``."""
    prompts = [t.prompt for t in support_tasks]
    rollouts = generate_with_confidence(
        system.runtime,
        system.sparc_head,
        prompts,
        draws=draws,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        seed=seed,
        use_cache=True,
    )
    verdicts = [verify_task_answer(support_tasks[g.prompt_index], g.text) for g in rollouts]
    rewards = [int(v["correct"]) for v in verdicts]
    confs = [float(g.calibrated_confidence) for g in rollouts]
    ents = [float(g.mean_entropy) for g in rollouts]
    fmt_ok = [int(v["format_ok"]) for v in verdicts]

    calib = compute_calibration_metrics(confs, rewards)

    # Capture per-block activations on one clean forward pass over the support prompts
    # (one row per rollout sequence: prompt + generated tokens, pooling over response positions).
    n_blocks = system.num_blocks
    captured_means: list[list[torch.Tensor]] = [[] for _ in range(n_blocks)]
    handles = []

    def _make_hook(block_idx: int):
        def _hook(_mod, _inp, out):
            # out shape: [batch, seq_len, hidden]
            act = out.detach().float()
            # Pool last 4 tokens (answer decision region) -> [batch, hidden]
            tail = act[:, -min(4, act.shape[1]):, :].abs().mean(dim=1).cpu()
            captured_means[block_idx].append(tail)
        return _hook

    hooks_before = count_hooks(system.model)
    for idx, ch in enumerate(system.channels):
        handles.append(ch.register_forward_hook(_make_hook(idx)))
    try:
        # Batch rollouts cleanly in chunks of 8 to keep MPS memory tiny and fast.
        pad = system.tokenizer.pad_token_id
        batch_size = 8
        for start in range(0, len(rollouts), batch_size):
            chunk = rollouts[start:start + batch_size]
            seqs = [g.prompt_ids + g.completion_ids for g in chunk]
            width = max(len(s) for s in seqs)
            rows = [[pad] * (width - len(s)) + s for s in seqs]
            mask = [[0] * (width - len(s)) + [1] * len(s) for s in seqs]
            system.runtime.forward(rows, mask, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    hooks_after = count_hooks(system.model)
    if hooks_after != hooks_before:
        raise RuntimeError(f"Diagnostic forward hook leaked: before={hooks_before}, after={hooks_after}")

    reward_t = torch.tensor(rewards, dtype=torch.float32)       # [N]
    conf_t = torch.tensor(confs, dtype=torch.float32)           # [N]
    ent_t = torch.tensor(ents, dtype=torch.float32)             # [N]
    overconf_t = (conf_t - reward_t).clamp_min(0.0)             # [N]
    wrong_ent_t = (1.0 - reward_t) * torch.tanh(ent_t / 3.0)    # [N]
    pass_mask = reward_t > 0.5
    fail_mask = ~pass_mask

    repulsion = (
        repulsion_archive.block_repulsion_scores()
        if repulsion_archive is not None
        else [0.0] * n_blocks
    )
    sens_list = (
        list(recent_sensitivities)
        if recent_sensitivities is not None and len(recent_sensitivities) == n_blocks
        else [0.0] * n_blocks
    )

    block_rows: list[list[float]] = []
    act_diff_scores: list[float] = []
    block_confs: list[float] = []
    overconf_scores: list[float] = []

    opt_health = math.tanh(float(optimizer_norm_scale))
    wd_health = max(0.0, min(1.0, float(watchdog_reject_rate)))

    for b in range(n_blocks):
        acts = torch.cat(captured_means[b], dim=0)  # [N, D]
        sample_mag = acts.mean(dim=-1)              # [N]
        denom = sample_mag.sum().clamp_min(1e-6)

        # 1. Activation-difference lottery feature: |a_fail - a_pass| / (std + eps)
        std_vec = acts.std(dim=0, unbiased=False).clamp_min(1e-4)
        if bool(pass_mask.any()) and bool(fail_mask.any()):
            diff_vec = (acts[fail_mask].mean(dim=0) - acts[pass_mask].mean(dim=0)).abs() / std_vec
            act_diff = float(torch.tanh(diff_vec.mean()).item())
        else:
            # Contrastive fallback when all pass or all fail: normalized dispersion across samples
            act_diff = float(torch.tanh(std_vec.mean() / acts.mean().clamp_min(1e-4)).item())

        # 2. Activation dispersion across support batch
        act_var = float(torch.tanh(sample_mag.std(unbiased=False) / sample_mag.mean().clamp_min(1e-4)).item())

        # 3. Activation-weighted confidence (RSI.tracker)
        w_conf = float(((sample_mag * conf_t).sum() / denom).item())

        # 4. Overconfident-error residual (activation weighted)
        w_overconf = float(((sample_mag * overconf_t).sum() / denom).item())

        # 5. Entropy-weighted error activation
        w_wrong_ent = float(((sample_mag * wrong_ent_t).sum() / denom).item())

        # 6. Adapter delta & sensitivity norm
        delta_n = system.channels[b].delta_norm()
        sens_feat = float(math.tanh(delta_n + abs(float(sens_list[b]))))

        # 7. Negative repulsion feature from rejected recipes
        rep_feat = float(repulsion[b])

        # 8. Optimizer / watchdog health & normalized depth
        depth = b / max(n_blocks - 1, 1)
        health_feat = 0.4 * depth + 0.3 * opt_health + 0.3 * wd_health

        block_rows.append([
            act_diff,
            act_var,
            w_conf,
            w_overconf,
            w_wrong_ent,
            sens_feat,
            rep_feat,
            health_feat,
        ])
        act_diff_scores.append(act_diff)
        block_confs.append(w_conf)
        overconf_scores.append(w_overconf)

    block_features = torch.tensor(block_rows, dtype=torch.float32)  # [B, 8]
    global_features = torch.tensor(
        [
            float(calib["accuracy"]),
            float(overconf_t.mean().item()),
            float(calib["brier"]),
            float(math.tanh(sum(ents) / max(len(ents), 1) / 3.0)),
            1.0 - float(sum(fmt_ok) / max(len(fmt_ok), 1)),
            float(recent_accept_rate),
        ],
        dtype=torch.float32,
    )

    return DiagnosticState(
        block_features=block_features,
        global_features=global_features,
        activation_diff_scores=act_diff_scores,
        block_confidences=block_confs,
        overconfident_error_scores=overconf_scores,
        support_rollouts=rollouts,
        support_verdicts=verdicts,
        support_rewards=rewards,
        support_accuracy=float(calib["accuracy"]),
        support_brier=float(calib["brier"]),
        support_format_rate=float(sum(fmt_ok) / max(len(fmt_ok), 1)),
        hooks_after_cleanup=hooks_after,
    )


def confidence_only_top_k(diag: DiagnosticState, k: int) -> list[int]:
    """Arm 3 ablation: select k blocks strictly by lowest activation-weighted confidence."""
    ranked = sorted(range(len(diag.block_confidences)), key=lambda idx: (diag.block_confidences[idx], idx))
    return ranked[:max(1, min(k, len(ranked)))]
