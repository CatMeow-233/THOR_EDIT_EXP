"""Unbiased Top-K Tail-Corrected On-Policy Distillation (TT-OPD), Forward-KL Tail-Bucket, and Compact Cache."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


def _reduce_masked(per_token: torch.Tensor, mask: torch.Tensor | None, reduction: str) -> torch.Tensor:
    if mask is not None:
        m = mask.to(device=per_token.device, dtype=per_token.dtype)
        if m.shape != per_token.shape:
            raise ValueError(f"mask shape {tuple(m.shape)} must match per-token loss shape {tuple(per_token.shape)}")
        weighted = per_token * m
        if reduction == "none":
            return weighted
        if reduction == "sum":
            return weighted.sum()
        if reduction == "mean":
            return weighted.sum() / m.sum().clamp_min(1.0)
        raise ValueError(f"Unsupported reduction: {reduction}")
    if reduction == "none":
        return per_token
    if reduction == "sum":
        return per_token.sum()
    if reduction == "mean":
        return per_token.mean()
    raise ValueError(f"Unsupported reduction: {reduction}")


def exact_full_vocab_reverse_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    reduction: str = "mean",
) -> torch.Tensor:
    """Exact full-vocabulary Reverse-KL: sum_v p_s(v) * (log p_s(v) - log p_t(v)).

    Serves as the exact mathematical gold-standard reference for single-batch gradient parity checks.
    """
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"student_logits {tuple(student_logits.shape)} and teacher_logits {tuple(teacher_logits.shape)} must match"
        )
    log_p_s = F.log_softmax(student_logits.float(), dim=-1)
    p_s = log_p_s.exp()
    log_p_t = F.log_softmax(teacher_logits.float().detach(), dim=-1)
    kl = torch.where(p_s > 0.0, p_s * (log_p_s - log_p_t), torch.zeros_like(p_s)).sum(dim=-1)
    return _reduce_masked(kl, mask, reduction)


def biased_renorm_topk_reverse_kl_loss(
    student_logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_teacher_logprobs: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    reduction: str = "mean",
) -> torch.Tensor:
    """Classic BIASED anti-pattern: renormalizing top-k teacher & student logits before Reverse-KL.

    Included strictly as a contrast baseline to prove why naive top-k renormalization biases gradients
    and drops all tail penalty outside S_k.
    """
    ids = topk_ids.to(device=student_logits.device, dtype=torch.long)
    s_topk_logits = student_logits.float().gather(-1, ids)
    log_p_s_renorm = F.log_softmax(s_topk_logits, dim=-1)
    p_s_renorm = log_p_s_renorm.exp()
    log_p_t_renorm = F.log_softmax(topk_teacher_logprobs.to(device=student_logits.device, dtype=torch.float32).detach(), dim=-1)
    kl = torch.where(
        p_s_renorm > 0.0,
        p_s_renorm * (log_p_s_renorm - log_p_t_renorm),
        torch.zeros_like(p_s_renorm),
    ).sum(dim=-1)
    return _reduce_masked(kl, mask, reduction)


def tt_opd_unbiased_reverse_kl_loss(
    student_logits: torch.Tensor,
    sampled_ids: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_teacher_logprobs: torch.Tensor,
    sampled_teacher_logprobs: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    behavior_logprobs: torch.Tensor | None = None,
    importance_clip: float | None = None,
    use_uniform_tail_baseline: bool = True,
    tail_baseline: str = "uniform",
    reduction: str = "mean",
) -> torch.Tensor:
    """Unbiased Top-K Tail-Corrected Reverse-KL estimator (TT-OPD).

    Never renormalizes `topk_teacher_logprobs`! Decomposes D_KL(p_s || p_t) into:
      1. Exact analytic student negative entropy: sum_v p_s(v) log p_s(v)          [zero variance]
      2. Exact analytic top-k head cross-entropy: -sum_{v in S_k} p_s(v) log p_t(v) [zero variance]
      3. Analytic tail control variate:           -c * (1 - sum_{v in S_k} p_s(v))  [zero variance]
      4. Straight-through unbiased tail residual using the student's actual sampled token y ~ p_s:
         -I[y not in S_k] * rho * sg(log p_t(y) - c) * (log p_s(y) - sg(log p_s(y)) + 1)

    `tail_baseline`:
      - `"uniform"` (default): c = log((1 - sum_{v in S_k} p_t(v)) / (V - k)), the exact
        uniform-tail log-probability baseline. Empirically yields dramatically lower tail variance
        than `"topk_min"` on both 128-vocab synthetic tests and 248,320-vocab Qwen3.5-0.8B while
        preserving STRICT zero bias!
      - `"topk_min"`: c = min_{v in S_k} log p_t(v).
      - `"none"`: c = 0.

    Satisfies BOTH:
      E_{y ~ p_s}[L_TT_OPD] = D_KL(p_s || p_t)
      E_{y ~ p_s}[grad_theta L_TT_OPD] = grad_theta D_KL(p_s || p_t)
    identically for any vocabulary size V and any k >= 1.
    """
    device = student_logits.device
    vocab_size = int(student_logits.shape[-1])
    k = int(topk_ids.shape[-1])
    if k < 1 or k > vocab_size:
        raise ValueError(f"topk dimension k={k} must be in [1, vocab_size={vocab_size}]")

    ids_topk = topk_ids.to(device=device, dtype=torch.long)
    ids_sampled = sampled_ids.to(device=device, dtype=torch.long)
    lp_t_topk = topk_teacher_logprobs.to(device=device, dtype=torch.float32).detach()
    lp_t_sampled = sampled_teacher_logprobs.to(device=device, dtype=torch.float32).detach()

    log_p_s = F.log_softmax(student_logits.float(), dim=-1)
    p_s = log_p_s.exp()

    # 1. Exact analytic student negative entropy -H(p_s).
    neg_entropy = torch.where(p_s > 0.0, p_s * log_p_s, torch.zeros_like(p_s)).sum(dim=-1)

    # 2. Exact analytic top-k head cross-entropy -sum_{v in S_k} p_s(v) log p_t(v).
    p_s_topk = p_s.gather(-1, ids_topk)
    head_ce = -(p_s_topk * lp_t_topk).sum(dim=-1)

    # 3. Exact analytic tail-mass baseline -c * p_s(T_k) (never clamp p_s_tail to keep exact gradient).
    p_s_tail = 1.0 - p_s_topk.sum(dim=-1)
    mode = "none" if not use_uniform_tail_baseline else str(tail_baseline).strip().lower()
    if mode == "topk_min" and vocab_size > k:
        c = lp_t_topk.min(dim=-1).values.detach()
    elif mode == "uniform" and vocab_size > k:
        p_t_tail = (1.0 - lp_t_topk.exp().sum(dim=-1)).clamp(min=1e-12)
        c = torch.log(p_t_tail / float(vocab_size - k)).detach()
    elif mode == "none" or vocab_size == k:
        c = torch.zeros_like(p_s_tail)
    else:
        raise ValueError(f"Unsupported tail_baseline '{tail_baseline}'; expected 'topk_min', 'uniform', or 'none'")
    tail_baseline_ce = -c * p_s_tail

    # 4. Unbiased Monte Carlo tail residual on student-sampled token y ~ p_s (or behavior policy q).
    in_topk = (ids_topk == ids_sampled.unsqueeze(-1)).any(dim=-1)
    in_tail = (~in_topk).to(dtype=torch.float32)
    log_p_s_y = log_p_s.gather(-1, ids_sampled.unsqueeze(-1)).squeeze(-1)

    if behavior_logprobs is not None:
        lp_q = behavior_logprobs.to(device=device, dtype=torch.float32).detach()
        rho = (log_p_s_y.detach() - lp_q).clamp(min=-10.0, max=10.0).exp()
        if importance_clip is not None:
            rho = rho.clamp(max=float(importance_clip))
    else:
        rho = torch.ones_like(log_p_s_y)

    straight_through = log_p_s_y - log_p_s_y.detach() + 1.0
    tail_residual = -in_tail * rho * (lp_t_sampled - c) * straight_through

    per_token_kl = neg_entropy + head_ce + tail_baseline_ce + tail_residual
    return _reduce_masked(per_token_kl, mask, reduction)


def forward_kl_topk_tail_loss(
    student_logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_teacher_logprobs: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    eps: float = 1e-12,
    reduction: str = "mean",
) -> torch.Tensor:
    """Mode-covering Forward-KL over the (k + 1)-way partition {top-k tokens, aggregated tail bucket}.

    Never renormalizes top-k! Computes exact tail log-probability via masked logsumexp so there is
    zero catastrophic cancellation when student top-k mass approaches 1.0.
    Recommended OPD objective before downstream RL (`RL Starts Before RL`).
    """
    device = student_logits.device
    vocab_size = int(student_logits.shape[-1])
    k = int(topk_ids.shape[-1])
    ids_topk = topk_ids.to(device=device, dtype=torch.long)
    lp_t_topk = topk_teacher_logprobs.to(device=device, dtype=torch.float32).detach()
    p_t_topk = lp_t_topk.exp()

    logits_f = student_logits.float()
    full_lse = torch.logsumexp(logits_f, dim=-1)
    log_p_s_topk = logits_f.gather(-1, ids_topk) - full_lse.unsqueeze(-1)

    head_kl = (p_t_topk * (lp_t_topk - log_p_s_topk)).sum(dim=-1)

    if k < vocab_size:
        p_t_tail = (1.0 - p_t_topk.sum(dim=-1)).clamp(min=0.0)
        tail_logits = logits_f.scatter(-1, ids_topk, float("-inf"))
        tail_lse = torch.logsumexp(tail_logits, dim=-1)
        log_p_s_tail = (tail_lse - full_lse).clamp(max=0.0)
        safe_p_t_tail = p_t_tail.clamp(min=eps)
        tail_kl = torch.where(
            p_t_tail > eps,
            p_t_tail * (torch.log(safe_p_t_tail) - log_p_s_tail),
            torch.zeros_like(p_t_tail),
        )
    else:
        tail_kl = torch.zeros_like(head_kl)

    per_token_kl = head_kl + tail_kl
    return _reduce_masked(per_token_kl, mask, reduction)


def analytic_tail_bucket_reverse_kl_loss(
    student_logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_teacher_logprobs: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    eps: float = 1e-12,
    reduction: str = "mean",
) -> torch.Tensor:
    """Zero-variance Rao-Blackwellized (k + 1)-bucket Reverse-KL (Analytic 33rd Tail Bucket).

    Never renormalizes top-k! Exact KL divergence on the (k + 1)-way partition
    {v_1, ..., v_k, Tail}:
      sum_{v in S_k} p_s(v) * (log p_s(v) - log p_t(v)) + p_{tail,s} * (log p_{tail,s} - log p_{tail,t})

    Eliminates the high single-sample Monte Carlo tail variance on 151k-248k vocabularies while
    preserving exact head-to-tail mass conservation and strict non-negativity.
    """
    device = student_logits.device
    vocab_size = int(student_logits.shape[-1])
    k = int(topk_ids.shape[-1])
    if k < 1 or k > vocab_size:
        raise ValueError(f"topk dimension k={k} must be in [1, vocab_size={vocab_size}]")

    ids_topk = topk_ids.to(device=device, dtype=torch.long)
    lp_t_topk = topk_teacher_logprobs.to(device=device, dtype=torch.float32).detach()
    p_t_topk = lp_t_topk.exp()

    logits_f = student_logits.float()
    full_lse = torch.logsumexp(logits_f, dim=-1)
    log_p_s_topk = logits_f.gather(-1, ids_topk) - full_lse.unsqueeze(-1)
    p_s_topk = log_p_s_topk.exp()

    head_kl = (p_s_topk * (log_p_s_topk - lp_t_topk)).sum(dim=-1)

    if k < vocab_size:
        p_t_tail = (1.0 - p_t_topk.sum(dim=-1)).clamp(min=eps)
        log_p_t_tail = torch.log(p_t_tail)
        tail_logits = logits_f.scatter(-1, ids_topk, float("-inf"))
        tail_lse = torch.logsumexp(tail_logits, dim=-1)
        log_p_s_tail = (tail_lse - full_lse).clamp(max=0.0)
        p_s_tail = log_p_s_tail.exp()
        tail_kl = torch.where(
            p_s_tail > eps,
            p_s_tail * (log_p_s_tail - log_p_t_tail),
            torch.zeros_like(p_s_tail),
        )
    else:
        tail_kl = torch.zeros_like(head_kl)

    per_token_kl = head_kl + tail_kl
    return _reduce_masked(per_token_kl, mask, reduction)


def hybrid_opd_tail_bucket_loss(
    student_logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_teacher_logprobs: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    forward_weight: float = 0.5,
    eps: float = 1e-12,
    reduction: str = "mean",
) -> torch.Tensor:
    """Zero-variance Phase-1 OPD warmup loss combining Forward-KL and Reverse-KL Analytic Tail Buckets.

    Preserves mode-covering diversity for downstream RL (`RL Starts Before RL`) while maintaining
    exact head-vs-tail mass suppression without top-k renormalization or Monte Carlo tail spikes.
    """
    fw = float(forward_weight)
    if not 0.0 <= fw <= 1.0:
        raise ValueError(f"forward_weight must be in [0.0, 1.0], got {forward_weight}")
    if fw == 1.0:
        return forward_kl_topk_tail_loss(
            student_logits, topk_ids, topk_teacher_logprobs, mask=mask, eps=eps, reduction=reduction
        )
    if fw == 0.0:
        return analytic_tail_bucket_reverse_kl_loss(
            student_logits, topk_ids, topk_teacher_logprobs, mask=mask, eps=eps, reduction=reduction
        )
    fwd = forward_kl_topk_tail_loss(
        student_logits, topk_ids, topk_teacher_logprobs, mask=mask, eps=eps, reduction=reduction
    )
    rev = analytic_tail_bucket_reverse_kl_loss(
        student_logits, topk_ids, topk_teacher_logprobs, mask=mask, eps=eps, reduction=reduction
    )
    return fw * fwd + (1.0 - fw) * rev


def sample_sparse_logit_proposal(
    logits: torch.Tensor,
    *,
    num_samples: int = 32,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw `num_samples` i.i.d. token IDs from softmax(logits) and return `(sampled_ids, proposal_logprobs)`.

    Used by `sparse_logit_sampling_acl25_loss` (Anshumann et al., ACL 2025 Oral) to match a
    fixed sparse budget of K tokens per position without naive top-k renormalization bias.
    """
    if num_samples < 1:
        raise ValueError("num_samples must be >= 1")
    with torch.no_grad():
        log_q = F.log_softmax(logits.detach().float(), dim=-1)
        probs_cpu = log_q.exp().to("cpu")
        lead_shape = probs_cpu.shape[:-1]
        vocab = int(probs_cpu.shape[-1])
        flat_probs = probs_cpu.reshape(-1, vocab)
        sampled_flat = torch.multinomial(
            flat_probs, num_samples=int(num_samples), replacement=True, generator=generator
        )
        sampled_ids = sampled_flat.reshape(*lead_shape, int(num_samples)).to(device=logits.device, dtype=torch.long)
        proposal_logprobs = log_q.gather(-1, sampled_ids)
    return sampled_ids, proposal_logprobs


def sparse_logit_sampling_acl25_loss(
    student_logits: torch.Tensor,
    sampled_ids: torch.Tensor,
    sampled_teacher_logprobs: torch.Tensor,
    proposal_logprobs: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    kl_direction: str = "reverse",
    proposal_source: str = "teacher",
    use_rloo_baseline: bool = True,
    max_importance_weight: float | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Unbiased Sparse Logit Sampling KD estimator (Anshumann et al., ACL 2025 Oral).

    Given K i.i.d. tokens v_1, ..., v_K ~ q (matched K=32 sparse budget):
      - `kl_direction == "forward"`:
        L_fwd = (1/K) * sum_j sg(p_t(v_j) / q(v_j)) * (log p_t(v_j) - log p_s(v_j))
        Satisfies E_{v_j ~ q}[L_fwd] = D_KL(p_t || p_s) and E[grad L_fwd] = grad D_KL(p_t || p_s).
      - `kl_direction == "reverse"`:
        * When `proposal_source == "teacher"` (offline teacher-sampled cache, q = p_t):
          L_rev = (1/K) * sum_j (p_s(v_j) / sg(q(v_j))) * sg(log p_s(v_j) - log p_t(v_j))
          Satisfies E_{v_j ~ q}[L_rev] = D_KL(p_s || p_t) and E[grad L_rev] = grad D_KL(p_s || p_t).
        * When `proposal_source == "student"` (on-policy student-sampled K tokens, q = sg(p_s)):
          Uses straight-through score-function estimator with optional leave-one-out (RLOO)
          control variate b_j = mean_{i != j}(r_i), which keeps exact zero bias while reducing
          gradient variance for K >= 2.
    """
    direction = str(kl_direction).strip().lower()
    if direction not in ("forward", "reverse"):
        raise ValueError(f"Unsupported kl_direction '{kl_direction}'; expected 'forward' or 'reverse'")
    source = str(proposal_source).strip().lower()
    if source not in ("teacher", "student"):
        raise ValueError(f"Unsupported proposal_source '{proposal_source}'; expected 'teacher' or 'student'")

    device = student_logits.device
    ids = sampled_ids.to(device=device, dtype=torch.long)
    lp_t = sampled_teacher_logprobs.to(device=device, dtype=torch.float32).detach()
    lp_q = proposal_logprobs.to(device=device, dtype=torch.float32).detach()

    log_p_s_full = F.log_softmax(student_logits.float(), dim=-1)
    lp_s = log_p_s_full.gather(-1, ids)

    if direction == "forward":
        log_iw = (lp_t - lp_q).clamp(min=-20.0, max=20.0)
        iw = log_iw.exp()
        if max_importance_weight is not None:
            iw = iw.clamp(max=float(max_importance_weight))
        per_token = (iw * (lp_t - lp_s)).mean(dim=-1)
        return _reduce_masked(per_token, mask, reduction)

    # Reverse-KL: D_KL(p_s || p_t) = sum_v p_s(v) * (log p_s(v) - log p_t(v)).
    diff_sg = (lp_s - lp_t).detach()
    if source == "teacher":
        # Pathwise importance weighting through p_s(v_j) / q(v_j):
        # grad_theta [p_s(v) / q(v) * sg(log p_s(v) - log p_t(v))] = (grad_theta p_s(v) / q(v)) * (log p_s(v) - log p_t(v)).
        log_ratio = (lp_s - lp_q).clamp(min=-20.0, max=20.0)
        ratio = log_ratio.exp()
        if max_importance_weight is not None:
            # Clamp detached magnitude only when explicitly requested for training stability.
            cap = float(max_importance_weight)
            scale = (cap / ratio.detach().clamp_min(cap)).detach()
            ratio = ratio * scale
        per_token = (ratio * diff_sg).mean(dim=-1)
        return _reduce_masked(per_token, mask, reduction)

    # On-policy student proposal (q = sg(p_s), K draws from p_s):
    k_draws = int(ids.shape[-1])
    log_iw = (lp_s.detach() - lp_q).clamp(min=-20.0, max=20.0)
    iw = log_iw.exp()
    if max_importance_weight is not None:
        iw = iw.clamp(max=float(max_importance_weight))

    if use_rloo_baseline and k_draws >= 2:
        # Leave-one-out baseline b_j = (sum_i r_i - r_j) / (K - 1) is independent of v_j for i.i.d. draws -> zero bias!
        r_sum = diff_sg.sum(dim=-1, keepdim=True)
        baseline = (r_sum - diff_sg) / float(k_draws - 1)
        adv = diff_sg - baseline
        # Straight-through keeps E[value] == D_KL(p_s || p_t) while grad uses RLOO-centered advantage!
        per_sample = iw * (diff_sg + adv * (lp_s - lp_s.detach()))
    else:
        per_sample = iw * diff_sg * (lp_s - lp_s.detach() + 1.0)
    per_token = per_sample.mean(dim=-1)
    return _reduce_masked(per_token, mask, reduction)


def estimate_bytes_per_million_tokens(
    *,
    k: int = 32,
    vocab_size: int = 151_936,
    logprob_dtype: torch.dtype = torch.bfloat16,
    include_mask: bool = True,
    include_behavior_logprobs: bool = False,
) -> dict[str, float | int]:
    """Audit exact byte footprint per 1M supervised tokens vs full-vocabulary BF16 caching."""
    if k < 1 or vocab_size < 1 or k > vocab_size:
        raise ValueError(f"Invalid k={k}, vocab_size={vocab_size}")
    lp_bytes = int(torch.tensor([], dtype=logprob_dtype).element_size())
    id_bytes = 4  # int32

    full_vocab_bf16_bpt = vocab_size * 2
    topk_only_bpt = k * (id_bytes + lp_bytes)
    sampled_pair_bpt = id_bytes + lp_bytes
    mask_bpt = 1 if include_mask else 0
    behavior_bpt = lp_bytes if include_behavior_logprobs else 0
    compact_bpt = topk_only_bpt + sampled_pair_bpt + mask_bpt + behavior_bpt

    million = 1_000_000
    full_1m_bytes = full_vocab_bf16_bpt * million
    topk_only_1m_bytes = topk_only_bpt * million
    compact_1m_bytes = compact_bpt * million

    # 1 Gbps LAN payload throughput ~= 125 MB/s (1e9 bits/s / 8).
    lan_1gbps_bytes_per_sec = 125_000_000.0
    return {
        "vocab_size": int(vocab_size),
        "k": int(k),
        "logprob_bytes": lp_bytes,
        "full_vocab_bf16_bytes_per_token": full_vocab_bf16_bpt,
        "compact_cache_bytes_per_token": compact_bpt,
        "full_vocab_bf16_bytes_per_1m_tokens": full_1m_bytes,
        "full_vocab_bf16_gb_per_1m_tokens": round(full_1m_bytes / 1e9, 4),
        "topk_only_bytes_per_1m_tokens": topk_only_1m_bytes,
        "topk_only_mb_per_1m_tokens": round(topk_only_1m_bytes / 1e6, 4),
        "compact_cache_bytes_per_1m_tokens": compact_1m_bytes,
        "compact_cache_mb_per_1m_tokens": round(compact_1m_bytes / 1e6, 4),
        "compression_ratio": round(full_1m_bytes / float(compact_1m_bytes), 2),
        "gigabit_lan_transfer_seconds_per_1m_tokens": round(compact_1m_bytes / lan_1gbps_bytes_per_sec, 4),
    }


@dataclass
class StagedOPDCache:
    """Compact CPU-resident teacher supervision cache for single-GPU staged or LAN streaming OPD.

    Stores ONLY:
      - `topk_ids` (int32): (N, T-1, k)
      - `topk_teacher_logprobs` (bf16/fp16): (N, T-1, k) [unnormalized raw log_softmax values]
      - `sampled_ids` (int32): (N, T-1) [actual student-sampled next tokens input_ids[:, 1:]]
      - `sampled_teacher_logprobs` (bf16/fp16): (N, T-1)
      - `response_mask` (bool): (N, T-1)
      - Optional `input_ids` (int32): (N, T) and `behavior_logprobs` (bf16/fp16): (N, T-1)
    """

    topk_ids: torch.Tensor
    topk_teacher_logprobs: torch.Tensor
    sampled_ids: torch.Tensor
    sampled_teacher_logprobs: torch.Tensor
    response_mask: torch.Tensor
    input_ids: torch.Tensor | None = None
    behavior_logprobs: torch.Tensor | None = None
    vocab_size: int | None = None

    def __post_init__(self) -> None:
        if self.topk_ids.ndim != 3:
            raise ValueError(f"topk_ids must be 3D (N, L, k), got {tuple(self.topk_ids.shape)}")
        n, length, k = self.topk_ids.shape
        if self.topk_teacher_logprobs.shape != (n, length, k):
            raise ValueError("topk_teacher_logprobs shape mismatch")
        if self.sampled_ids.shape != (n, length):
            raise ValueError("sampled_ids shape mismatch")
        if self.sampled_teacher_logprobs.shape != (n, length):
            raise ValueError("sampled_teacher_logprobs shape mismatch")
        if self.response_mask.shape != (n, length):
            raise ValueError("response_mask shape mismatch")

        self.topk_ids = self.topk_ids.detach().to(device="cpu", dtype=torch.int32).contiguous()
        self.sampled_ids = self.sampled_ids.detach().to(device="cpu", dtype=torch.int32).contiguous()
        self.response_mask = self.response_mask.detach().to(device="cpu", dtype=torch.bool).contiguous()
        lp_dtype = self.topk_teacher_logprobs.dtype
        if lp_dtype not in (torch.bfloat16, torch.float16):
            lp_dtype = torch.bfloat16
        self.topk_teacher_logprobs = self.topk_teacher_logprobs.detach().to(device="cpu", dtype=lp_dtype).contiguous()
        self.sampled_teacher_logprobs = (
            self.sampled_teacher_logprobs.detach().to(device="cpu", dtype=lp_dtype).contiguous()
        )
        if self.input_ids is not None:
            self.input_ids = self.input_ids.detach().to(device="cpu", dtype=torch.int32).contiguous()
        if self.behavior_logprobs is not None:
            self.behavior_logprobs = self.behavior_logprobs.detach().to(device="cpu", dtype=lp_dtype).contiguous()

    @classmethod
    def from_teacher_logits(
        cls,
        teacher_logits: torch.Tensor,
        sampled_ids: torch.Tensor,
        response_mask: torch.Tensor,
        *,
        k: int = 32,
        input_ids: torch.Tensor | None = None,
        behavior_logprobs: torch.Tensor | None = None,
        logprob_dtype: torch.dtype = torch.bfloat16,
    ) -> "StagedOPDCache":
        """Extract compact top-k + sampled teacher logprobs from full teacher logits without retaining full logits."""
        with torch.no_grad():
            vocab_size = int(teacher_logits.shape[-1])
            k_eff = min(int(k), vocab_size)
            log_p_t = F.log_softmax(teacher_logits.float(), dim=-1)
            topk_vals, topk_idx = torch.topk(log_p_t, k=k_eff, dim=-1, largest=True, sorted=True)
            s_ids = sampled_ids.to(device=log_p_t.device, dtype=torch.long)
            sampled_lp = log_p_t.gather(-1, s_ids.unsqueeze(-1)).squeeze(-1)
            return cls(
                topk_ids=topk_idx.to(device="cpu", dtype=torch.int32),
                topk_teacher_logprobs=topk_vals.to(device="cpu", dtype=logprob_dtype),
                sampled_ids=s_ids.to(device="cpu", dtype=torch.int32),
                sampled_teacher_logprobs=sampled_lp.to(device="cpu", dtype=logprob_dtype),
                response_mask=response_mask.to(device="cpu", dtype=torch.bool),
                input_ids=None if input_ids is None else input_ids.to(device="cpu", dtype=torch.int32),
                behavior_logprobs=(
                    None if behavior_logprobs is None else behavior_logprobs.to(device="cpu", dtype=logprob_dtype)
                ),
                vocab_size=vocab_size,
            )

    @property
    def num_sequences(self) -> int:
        return int(self.topk_ids.shape[0])

    @property
    def seq_positions(self) -> int:
        return int(self.topk_ids.shape[1])

    @property
    def topk(self) -> int:
        return int(self.topk_ids.shape[2])

    @property
    def total_positions(self) -> int:
        return self.num_sequences * self.seq_positions

    @property
    def active_tokens(self) -> int:
        return int(self.response_mask.sum().item())

    def supervision_bytes(self) -> int:
        """Exact byte size of the five core supervision tensors (matching `estimate_bytes_per_million_tokens`)."""
        tensors = (
            self.topk_ids,
            self.topk_teacher_logprobs,
            self.sampled_ids,
            self.sampled_teacher_logprobs,
            self.response_mask,
        )
        total = sum(t.numel() * t.element_size() for t in tensors)
        if self.behavior_logprobs is not None:
            total += self.behavior_logprobs.numel() * self.behavior_logprobs.element_size()
        return int(total)

    def bytes_per_position(self) -> float:
        return self.supervision_bytes() / float(max(self.total_positions, 1))

    def slice_batch(self, indices: torch.Tensor | list[int], *, device: torch.device | str) -> dict[str, Any]:
        idx = torch.as_tensor(indices, dtype=torch.long)
        batch: dict[str, Any] = {
            "topk_ids": self.topk_ids[idx].to(device=device, dtype=torch.long),
            "topk_teacher_logprobs": self.topk_teacher_logprobs[idx].to(device=device, dtype=torch.float32),
            "sampled_ids": self.sampled_ids[idx].to(device=device, dtype=torch.long),
            "sampled_teacher_logprobs": self.sampled_teacher_logprobs[idx].to(device=device, dtype=torch.float32),
            "response_mask": self.response_mask[idx].to(device=device, dtype=torch.bool),
        }
        if self.input_ids is not None:
            batch["input_ids"] = self.input_ids[idx].to(device=device, dtype=torch.long)
        if self.behavior_logprobs is not None:
            batch["behavior_logprobs"] = self.behavior_logprobs[idx].to(device=device, dtype=torch.float32)
        return batch

    def save(self, path: Path | str) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "topk_ids": self.topk_ids,
            "topk_teacher_logprobs": self.topk_teacher_logprobs,
            "sampled_ids": self.sampled_ids,
            "sampled_teacher_logprobs": self.sampled_teacher_logprobs,
            "response_mask": self.response_mask,
            "input_ids": self.input_ids,
            "behavior_logprobs": self.behavior_logprobs,
            "vocab_size": self.vocab_size,
        }
        torch.save(payload, dest)
        return dest

    @classmethod
    def load(cls, path: Path | str) -> "StagedOPDCache":
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        return cls(**payload)
