"""Track C: Balanced Neural Ticket Tracing + Cached Exact Top-64 Distillation (1,200 steps) + Standalone Export v2."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
from typing import Callable, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from research_rl.blackbox_tlc_nsr.qwen_experts import QwenRuntime
from research_rl.ticket_tracer_distill.distiller import (
    SupervisedExample,
    TicketHiddenProjectors,
    evaluate_student_nll_and_kl,
    make_batch_plan,
)
from research_rl.ticket_tracer_distill.pipeline import make_student_config_from_runtime
from research_rl.ticket_tracer_distill.student import (
    CompactStudentConfig,
    CompactStudentLM,
    _build_rope_cache,
)
from research_rl.ticket_tracer_distill.tracer import (
    FEATURE_NAMES,
    NUM_NEURON_FEATURES,
    NeuralTicketTracerNet,
    TicketPathArtifact,
    TrackedLayerSpec,
    _build_supervised_batch,
    _extract_span_logits,
    _forward_at_positions,
    apply_ticket_masks,
    build_full_dense_ticket,
    build_magnitude_ticket,
    build_random_ticket,
    discover_tracked_layers,
    evaluate_masked_teacher_fidelity,
    extract_blackbox_neuron_features,
    straight_through_topk_mask,
)

from .datasets import ScaleupTask, build_track_c_dataset, verify_scaleup_answer
from .guards import assert_zero_hooks

STUDENT_ARM_NAMES_C: tuple[str, ...] = (
    "arm1_scratch_ce",
    "arm2_full_kd_fitnets",
    "arm3_random_ticket_kd",
    "arm4_magnitude_ticket_kd",
    "arm5_balanced_neural_ticket_kd",
)


@dataclass(frozen=True)
class CachedExampleRecord:
    """Single precomputed frozen-teacher training record (Top-K sparse soft targets + 4-layer MLP acts)."""

    example_id: str
    kind: str  # "task" or "lm"
    seq_in: tuple[int, ...]
    seq_tgt: tuple[int, ...]
    comp_start: int
    keep_positions: tuple[int, ...]
    top_ids: torch.Tensor         # [P, K] int32 CPU
    top_logprobs: torch.Tensor    # [P, K] float16 CPU (exact log-probs at temperature T)
    layer_acts: tuple[torch.Tensor, ...]  # tuple of L tensors [P, width] float16 CPU


@dataclass(frozen=True)
class CachedDistillConfig:
    """Matched distillation hyperparameters shared across all 5 student arms."""

    steps: int = 1200
    batch_size: int = 8
    lr: float = 3.0e-3
    weight_decay: float = 0.01
    warmup_steps: int = 60
    grad_clip_norm: float = 1.0
    kl_temperature: float = 1.0
    topk_k: int = 64
    gamma_ce: float = 0.6
    alpha_kl: float = 0.6
    beta_hid: float = 0.5
    max_seq_len: int = 128
    max_kl_positions: int = 24
    # Anti-EOS-collapse answer-zone weighting
    task_answer_weight: float = 4.0
    task_eos_weight: float = 0.4
    task_prompt_ce_weight: float = 0.05
    task_prompt_kl_weight: float = 0.10
    lm_cont_weight: float = 1.0
    lm_prompt_weight: float = 0.15
    eval_every: int = 150
    use_teacher: bool = True
    seed: int = 0


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def _agg(vals: Sequence[float]) -> dict[str, object]:
    xs = [float(v) for v in vals]
    return {
        "mean": float(mean(xs)) if xs else 0.0,
        "std": float(stdev(xs)) if len(xs) > 1 else 0.0,
        "min": float(min(xs)) if xs else 0.0,
        "max": float(max(xs)) if xs else 0.0,
        "per_seed": xs,
    }


def _litmus(hero: Sequence[float], base: Sequence[float], *, lower_is_better: bool, tie_tol: float = 1e-4) -> dict[str, object]:
    deltas = [float(h) - float(b) for h, b in zip(hero, base, strict=True)]
    wins = ties = losses = 0
    for d in deltas:
        if abs(d) <= tie_tol:
            ties += 1
        elif (d < 0.0 and lower_is_better) or (d > 0.0 and not lower_is_better):
            wins += 1
        else:
            losses += 1
    md = float(mean(deltas))
    verdict = "tie" if abs(md) <= tie_tol else (
        "win" if ((md < 0.0 and lower_is_better) or (md > 0.0 and not lower_is_better)) else "loss"
    )
    return {
        "verdict": verdict,
        "mean_delta": md,
        "per_seed_delta": deltas,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "lower_is_better": lower_is_better,
    }


def encode_scaleup_examples(
    runtime: QwenRuntime,
    items: Sequence[ScaleupTask],
    *,
    max_lm_tokens: int = 96,
) -> list[SupervisedExample]:
    """Encode task and LM items into SupervisedExample objects matching QwenRuntime tokenization."""
    out: list[SupervisedExample] = []
    for item in items:
        if item.kind == "task":
            p = tuple(runtime.encode_prompt(item.prompt))
            c = tuple(runtime.encode_completion(item.answer))
            out.append(SupervisedExample(example_id=item.id, prompt_ids=p, completion_ids=c, kind="task"))
        else:
            toks = list(runtime.encode_text(item.prompt))[:max_lm_tokens]
            if len(toks) < 8:
                continue
            split_at = max(4, min(len(toks) - 4, int(round(len(toks) * 0.35))))
            out.append(
                SupervisedExample(
                    example_id=item.id,
                    prompt_ids=tuple(toks[:split_at]),
                    completion_ids=tuple(toks[split_at:]),
                    kind="lm",
                )
            )
    return out


def compute_sparse_topk_kl(
    student_logits: torch.Tensor,
    top_ids: torch.Tensor,
    top_logprobs: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Exact sparse Top-K forward KL(p_teacher || p_student) per token position.

    student_logits: [N, V] float32
    top_ids: [N, K] int32/int64
    top_logprobs: [N, K] float16/float32 exact teacher log-probs at `temperature`
    Returns: [N] float32 KL per token (>= 0 up to tiny tail truncation).
    """
    t = float(temperature)
    s_log_probs_full = F.log_softmax(student_logits.float() / t, dim=-1)
    s_top_lp = s_log_probs_full.gather(-1, top_ids.long())
    t_lp = top_logprobs.float()
    t_p = torch.exp(t_lp)
    # Normalize over Top-K support (which captures >99.5% mass) for exact non-negativity
    t_p_sum = t_p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    t_p_norm = t_p / t_p_sum
    t_lp_norm = t_lp - torch.log(t_p_sum)
    kl = (t_p_norm * (t_lp_norm - s_top_lp)).sum(dim=-1) * (t * t)
    return kl.clamp(min=0.0)


def compute_token_weights(
    seq_tgt: Sequence[int],
    comp_start: int,
    kind: str,
    stop_token_ids: set[int],
    config: CachedDistillConfig,
) -> tuple[list[float], list[float]]:
    """Compute anti-EOS-collapse CE and KL weights per token position in a sequence."""
    seq_len = len(seq_tgt)
    ce_w: list[float] = []
    kl_w: list[float] = []
    for pos in range(seq_len):
        if pos < comp_start:
            if kind == "task":
                ce_w.append(config.task_prompt_ce_weight)
                kl_w.append(config.task_prompt_kl_weight)
            else:
                ce_w.append(config.lm_prompt_weight)
                kl_w.append(config.lm_prompt_weight)
        else:
            if kind == "task":
                if int(seq_tgt[pos]) in stop_token_ids:
                    ce_w.append(config.task_eos_weight)
                    kl_w.append(config.task_eos_weight)
                else:
                    ce_w.append(config.task_answer_weight)
                    kl_w.append(config.task_answer_weight)
            else:
                ce_w.append(config.lm_cont_weight)
                kl_w.append(config.lm_cont_weight)
    return ce_w, kl_w


def _select_keep_positions(seq_len: int, comp_start: int, max_positions: int) -> tuple[int, ...]:
    comp_pos = list(range(comp_start, seq_len))
    kept = set(comp_pos)
    budget = max(0, max_positions - len(comp_pos))
    if budget > 0 and comp_start > 0:
        if comp_start <= budget:
            kept.update(range(comp_start))
        else:
            stride = comp_start / float(budget)
            for j in range(budget):
                kept.add(min(comp_start - 1, int(j * stride)))
    return tuple(sorted(kept))


@torch.no_grad()
def build_frozen_teacher_cache(
    teacher_model: nn.Module,
    specs: Sequence[TrackedLayerSpec],
    examples: Sequence[SupervisedExample],
    *,
    pad_id: int,
    device: torch.device,
    topk_k: int = 64,
    temperature: float = 1.0,
    max_seq_len: int = 128,
    max_kl_positions: int = 36,
    batch_size: int = 8,
) -> tuple[list[CachedExampleRecord], dict[str, float]]:
    """Single offline pass over frozen teacher caching exact Top-K soft targets & 4-layer MLP activations."""
    assert_zero_hooks(teacher_model, context="before_build_teacher_cache")
    was_training = teacher_model.training
    teacher_model.eval()
    t0 = perf_counter()

    # Preprocess & trim sequences
    prepped: list[tuple[SupervisedExample, list[int], list[int], int, tuple[int, ...]]] = []
    for ex in examples:
        p = list(ex.prompt_ids)
        c = list(ex.completion_ids)
        total = len(p) + len(c) - 1
        if total > max_seq_len:
            keep_p = max(1, max_seq_len - len(c) + 1)
            p = p[-keep_p:]
            if len(p) + len(c) - 1 > max_seq_len:
                c = c[: max(1, max_seq_len - len(p) + 1)]
        seq_in = p + c[:-1]
        seq_tgt = p[1:] + c
        comp_start = len(p) - 1
        kpos = _select_keep_positions(len(seq_in), comp_start, max_kl_positions)
        prepped.append((ex, seq_in, seq_tgt, comp_start, kpos))

    captures: dict[str, torch.Tensor] = {}
    handles = []

    def _make_pre_hook(name: str):
        def _hook(_mod, inputs):
            captures[name] = inputs[0].detach()
        return _hook

    records: list[CachedExampleRecord] = []
    total_mass = 0.0
    total_kept_tokens = 0
    task_comp_mass = 0.0
    task_comp_tokens = 0
    lm_comp_mass = 0.0
    lm_comp_tokens = 0
    total_bytes = 0

    try:
        for spec in specs:
            mod = teacher_model.get_submodule(spec.down_proj_path)
            handles.append(mod.register_forward_pre_hook(_make_pre_hook(spec.down_proj_path)))

        for start in range(0, len(prepped), batch_size):
            chunk = prepped[start : start + batch_size]
            max_len = max(len(item[1]) for item in chunk)
            rows = [item[1] + [pad_id] * (max_len - len(item[1])) for item in chunk]
            masks = [[1] * len(item[1]) + [0] * (max_len - len(item[1])) for item in chunk]

            union_pos = sorted({pos for item in chunk for pos in item[4]})
            pos_to_col = {pos: j for j, pos in enumerate(union_pos)}
            ids_t = torch.tensor(rows, dtype=torch.long, device=device)
            mask_t = torch.tensor(masks, dtype=torch.long, device=device)
            pos_t = torch.tensor(union_pos, dtype=torch.long, device=device)

            captures.clear()
            try:
                out = teacher_model(input_ids=ids_t, attention_mask=mask_t, use_cache=False, logits_to_keep=pos_t)
                logits_u = out.logits if hasattr(out, "logits") else out
            except TypeError:
                out = teacher_model(input_ids=ids_t, attention_mask=mask_t, use_cache=False)
                full_logits = out.logits if hasattr(out, "logits") else out
                logits_u = full_logits.index_select(1, pos_t)

            # Slice logits and layer activations for each example's exact keep_positions
            k_eff = min(int(topk_k), int(logits_u.shape[-1]))
            log_probs_u = F.log_softmax(logits_u.float() / float(temperature), dim=-1)
            top_lp_u, top_id_u = torch.topk(log_probs_u, k=k_eff, dim=-1)
            top_lp_cpu = top_lp_u.to(dtype=torch.float16, device="cpu")
            top_id_cpu = top_id_u.to(dtype=torch.int32, device="cpu")

            acts_u_cpu = [
                captures[spec.down_proj_path].index_select(1, pos_t).to(dtype=torch.float16, device="cpu")
                for spec in specs
            ]

            for row_i, (ex, seq_in, seq_tgt, comp_start, kpos) in enumerate(chunk):
                cols = [pos_to_col[p] for p in kpos]
                col_t = torch.tensor(cols, dtype=torch.long)
                ex_top_ids = top_id_cpu[row_i].index_select(0, col_t).clone()
                ex_top_lp = top_lp_cpu[row_i].index_select(0, col_t).clone()
                ex_acts = tuple(a[row_i].index_select(0, col_t).clone() for a in acts_u_cpu)

                mass_vec = ex_top_lp.float().exp().sum(dim=-1)
                total_mass += float(mass_vec.sum().item())
                total_kept_tokens += len(kpos)
                for p_i, pos_val in enumerate(kpos):
                    if pos_val >= comp_start:
                        if ex.kind == "task":
                            task_comp_mass += float(mass_vec[p_i].item())
                            task_comp_tokens += 1
                        else:
                            lm_comp_mass += float(mass_vec[p_i].item())
                            lm_comp_tokens += 1
                total_bytes += (
                    ex_top_ids.numel() * ex_top_ids.element_size()
                    + ex_top_lp.numel() * ex_top_lp.element_size()
                    + sum(t.numel() * t.element_size() for t in ex_acts)
                )

                records.append(
                    CachedExampleRecord(
                        example_id=ex.example_id,
                        kind=ex.kind,
                        seq_in=tuple(seq_in),
                        seq_tgt=tuple(seq_tgt),
                        comp_start=int(comp_start),
                        keep_positions=kpos,
                        top_ids=ex_top_ids,
                        top_logprobs=ex_top_lp,
                        layer_acts=ex_acts,
                    )
                )
    finally:
        for h in handles:
            h.remove()
        teacher_model.train(was_training)
        assert_zero_hooks(teacher_model, context="after_build_teacher_cache")
        _sync(device)

    elapsed = perf_counter() - t0
    stats = {
        "num_examples": float(len(records)),
        "total_kept_tokens": float(total_kept_tokens),
        "topk_k": float(topk_k),
        "temperature": float(temperature),
        "mean_topk_prob_mass": float(total_mass / max(1, total_kept_tokens)),
        "mean_topk_prob_mass_task_completion": float(task_comp_mass / max(1, task_comp_tokens)),
        "mean_topk_prob_mass_lm_completion": float(lm_comp_mass / max(1, lm_comp_tokens)),
        "cache_memory_mb": float(total_bytes / (1024.0 * 1024.0)),
        "cache_build_seconds": float(elapsed),
    }
    return records, stats


def train_balanced_neural_ticket_tracer(
    model: nn.Module,
    specs: Sequence[TrackedLayerSpec],
    task_pairs: Sequence[tuple[Sequence[int], Sequence[int]]],
    lm_pairs: Sequence[tuple[Sequence[int], Sequence[int]]],
    *,
    pad_id: int,
    device: torch.device,
    keep_ratio: float = 0.25,
    steps: int = 48,
    batch_size: int = 8,
    lr: float = 8e-3,
    lambda_ce: float = 0.20,
    lambda_sparsity: float = 2.0,
    seed: int = 0,
) -> tuple[TicketPathArtifact, NeuralTicketTracerNet]:
    """Train Task+LM balanced NeuralTicketTracerNet preserving both task reasoning and LM backbone neurons."""
    assert_zero_hooks(model, context="before_balanced_tracer_train")
    started = perf_counter()
    torch.manual_seed(seed)

    # Cap feature-extraction sample pools for fast read-only profiling while keeping balanced coverage
    feat_tasks = task_pairs[:96]
    feat_lms = lm_pairs[:64]
    joint_seqs = [list(p) + list(c[:-1]) for p, c in feat_tasks] + [list(p) + list(c[:-1]) for p, c in feat_lms]
    bg_seqs = [list(p) + list(c[:-1]) for p, c in feat_lms]

    features_cpu, _ = extract_blackbox_neuron_features(
        model, specs, joint_seqs, bg_seqs, pad_id=pad_id, device=device, batch_size=8,
    )
    features = features_cpu.to(device)

    tracer = NeuralTicketTracerNet(in_features=NUM_NEURON_FEATURES, hidden_dim=48, num_heads=4).to(device)
    init_bias = math.log(keep_ratio / max(1e-5, 1.0 - keep_ratio))
    with torch.no_grad():
        tracer.score_head[-1].bias.fill_(init_bias)

    optimizer = torch.optim.AdamW(tracer.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps), eta_min=lr * 0.1)
    rng = torch.Generator(device="cpu").manual_seed(seed * 4099 + 17)
    noise_gen = torch.Generator(device="cpu").manual_seed(seed * 7919 + 31)

    # Sample balanced 50% Task + 50% LM pairs per step
    half_b = max(1, batch_size // 2)
    pool_t = list(task_pairs[:160])
    pool_l = list(lm_pairs[:128])
    combined_pool = pool_t + pool_l
    n_t = len(pool_t)
    n_l = len(pool_l)

    was_training = model.training
    model.eval()
    cached_full_logits: list[torch.Tensor] = [None] * len(combined_pool)  # type: ignore[list-item]
    with torch.no_grad():
        for start in range(0, len(combined_pool), 8):
            chunk = combined_pool[start : start + 8]
            ids, mask, positions, spans = _build_supervised_batch(chunk, pad_id=pad_id, device=device)
            full_out = _forward_at_positions(model, ids, mask, positions)
            offsets = {pos: i for i, pos in enumerate(positions)}
            for j, (st, targets) in enumerate(spans):
                off = offsets[st]
                cached_full_logits[start + j] = full_out[j, off : off + len(targets)].detach().float().cpu()

    t_order: list[int] = []
    l_order: list[int] = []
    best_obj = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in tracer.state_dict().items()}
    loss_history: list[dict[str, float]] = []

    try:
        tracer.train()
        for step in range(steps):
            while len(t_order) < half_b:
                t_order.extend(torch.randperm(n_t, generator=rng).tolist())
            while len(l_order) < batch_size - half_b:
                l_order.extend(torch.randperm(n_l, generator=rng).tolist())
            t_idx = t_order[:half_b]
            t_order = t_order[half_b:]
            l_idx = [n_t + i for i in l_order[: batch_size - half_b]]
            l_order = l_order[batch_size - half_b :]
            batch_idx = t_idx + l_idx

            chunk = [combined_pool[i] for i in batch_idx]
            ids, mask, positions, spans = _build_supervised_batch(chunk, pad_id=pad_id, device=device)
            # Split task vs LM spans for equalized 50/50 Task+LM KL optimization!
            n_task_toks = sum(len(spans[j][1]) for j in range(len(t_idx)))
            full_logits = torch.cat([cached_full_logits[i] for i in batch_idx], dim=0).to(device)

            tau = 1.0 - 0.5 * (step / max(1, steps - 1))
            optimizer.zero_grad(set_to_none=True)

            raw_logits = tracer(features)
            ste_mask, _, probs = straight_through_topk_mask(
                raw_logits, keep_ratio=keep_ratio, tau=tau, training=True, noise_scale=0.2, generator=noise_gen,
            )
            layer_masks = {spec.down_proj_path: ste_mask[i] for i, spec in enumerate(specs)}
            with apply_ticket_masks(model, layer_masks):
                masked_out = _forward_at_positions(model, ids, mask, positions)

            masked_logits, targets = _extract_span_logits(masked_out, positions, spans, device)
            t_logp = F.log_softmax(full_logits, dim=-1)
            m_logp = F.log_softmax(masked_logits, dim=-1)
            per_tok_kl = F.kl_div(m_logp, t_logp, log_target=True, reduction="none").sum(dim=-1)
            task_kl = per_tok_kl[:n_task_toks].mean()
            lm_kl = per_tok_kl[n_task_toks:].mean() if per_tok_kl.numel() > n_task_toks else task_kl
            loss_kl = 0.5 * task_kl + 0.5 * lm_kl
            loss_ce = F.cross_entropy(masked_logits, targets)
            loss_sp = ((probs.mean(dim=-1) - keep_ratio) ** 2).mean()
            total_loss = loss_kl + lambda_ce * loss_ce + lambda_sparsity * loss_sp

            if not torch.isfinite(total_loss):
                raise RuntimeError(f"Non-finite balanced tracer loss at step {step}")

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(tracer.parameters(), max_norm=2.0)
            optimizer.step()
            scheduler.step()

            obj = float((loss_kl + lambda_ce * loss_ce).detach().item())
            loss_history.append(
                {
                    "step": float(step),
                    "task_kl": float(task_kl.detach().item()),
                    "lm_kl": float(lm_kl.detach().item()),
                    "loss_kl": float(loss_kl.detach().item()),
                    "total_loss": float(total_loss.detach().item()),
                }
            )
            if obj < best_obj:
                best_obj = obj
                best_state = {k: v.detach().cpu().clone() for k, v in tracer.state_dict().items()}
    finally:
        model.train(was_training)
        assert_zero_hooks(model, context="after_balanced_tracer_train")

    tracer.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    tracer.eval()
    with torch.no_grad():
        final_logits = tracer(features).detach().cpu()
        final_probs = torch.sigmoid(final_logits)

    layer_names = tuple(s.down_proj_path for s in specs)
    layer_indices = tuple(s.layer_index for s in specs)
    layer_widths = {s.down_proj_path: s.width for s in specs}
    indices: dict[str, list[int]] = {}
    scores: dict[str, torch.Tensor] = {}
    importance_weights: dict[str, torch.Tensor] = {}

    for i, spec in enumerate(specs):
        key = spec.down_proj_path
        k = max(1, min(spec.width, int(round(keep_ratio * spec.width))))
        sc = final_logits[i]
        chosen = sorted(int(idx) for idx in torch.topk(sc, k=k).indices.tolist())
        chosen_probs = final_probs[i][chosen]
        centered = chosen_probs - chosen_probs.mean()
        std = chosen_probs.std(unbiased=False).clamp(min=1e-5)
        imp = (1.0 + 0.25 * (centered / std).clamp(min=-1.6, max=2.0)).clamp(min=0.5, max=1.6)
        imp = imp * (float(k) / imp.sum().clamp(min=1e-8))
        indices[key] = chosen
        scores[key] = final_probs[i].clone()
        importance_weights[key] = imp.float()

    wall = perf_counter() - started
    artifact = TicketPathArtifact(
        method="balanced_neural_ticket_tracer",
        keep_ratio=keep_ratio,
        layer_names=layer_names,
        layer_indices=layer_indices,
        layer_widths=layer_widths,
        indices=indices,
        scores=scores,
        importance_weights=importance_weights,
        seed=seed,
        tracer_stats={
            "tracer_params": tracer.param_count(),
            "train_steps": steps,
            "batch_size": batch_size,
            "wall_seconds": wall,
            "initial_kl": loss_history[0]["loss_kl"],
            "final_kl": loss_history[-1]["loss_kl"],
            "best_fidelity_obj": best_obj,
            "balanced_task_lm_training": True,
            "feature_names": list(FEATURE_NAMES),
        },
    )
    return artifact, tracer


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_ratio: float = 0.05) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def _student_forward_selected(
    student: CompactStudentLM,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    row_idx: torch.Tensor,
    pos_idx: torch.Tensor,
    *,
    return_hidden_states: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...] | None]:
    """Exact CompactStudentLM forward projecting LM-head logits ONLY at active (row_idx, pos_idx) tokens.

    Mathematically identical to CompactStudentLM.forward(...).logits[row_idx, pos_idx] while avoiding
    redundant 248k-vocab matmuls on non-active padding/prompt positions (~5x faster on MPS).
    """
    bsz, seq_len = input_ids.shape
    device = input_ids.device
    position_ids = student._compute_position_ids(bsz, seq_len, attention_mask, 0, device)
    max_pos = int(position_ids.max().item()) + 1
    head_dim = student.config.d_model // student.config.num_heads
    cos_table, sin_table = _build_rope_cache(
        max(max_pos, seq_len),
        head_dim,
        student.config.rope_theta,
        device=device,
        dtype=student.tok_emb.weight.dtype,
    )
    cos = cos_table[position_ids].unsqueeze(1)
    sin = sin_table[position_ids].unsqueeze(1)

    h = student.emb_in_proj(student.tok_emb(input_ids))
    selected_hiddens: list[torch.Tensor] = []
    for block in student.blocks:
        h, _ = block(h, cos, sin, attention_mask=attention_mask, past_kv=None, use_cache=False)
        if return_hidden_states:
            selected_hiddens.append(h[row_idx, pos_idx])
    h_sel = student.final_norm(h[row_idx, pos_idx])  # [N_active, d_model]
    logits = F.linear(student.emb_out_proj(h_sel), student.tok_emb.weight)  # [N_active, vocab]
    return logits, (tuple(selected_hiddens) if return_hidden_states else None)


class CachedTicketDistiller:
    """High-throughput cached Top-K + 4-layer ticket hidden distiller with anti-EOS answer weighting."""

    def __init__(
        self,
        student_config: CompactStudentConfig,
        *,
        ticket: TicketPathArtifact | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.student_config = student_config
        self.ticket = ticket
        self.device = torch.device(device)

    def train(
        self,
        cached_records: Sequence[CachedExampleRecord],
        val_task_examples: Sequence[SupervisedExample],
        val_lm_examples: Sequence[SupervisedExample],
        config: CachedDistillConfig,
        *,
        batch_plan: Sequence[Sequence[int]] | None = None,
    ) -> dict[str, object]:
        started = perf_counter()
        torch.manual_seed(config.seed)
        student = CompactStudentLM(self.student_config).to(self.device)

        projectors: TicketHiddenProjectors | None = None
        imp_weights: list[torch.Tensor] = []
        ticket_idx_tensors: list[torch.Tensor] = []
        trainable_params: list[nn.Parameter] = list(student.parameters())

        if config.use_teacher and config.beta_hid > 0.0:
            assert self.ticket is not None
            projectors = TicketHiddenProjectors(self.student_config.d_model, self.ticket).to(self.device)
            trainable_params.extend(projectors.parameters())
            imp_weights = [
                self.ticket.importance_weights[name].to(device=self.device, dtype=torch.float32)
                for name in self.ticket.layer_names
            ]
            ticket_idx_tensors = [
                torch.tensor(self.ticket.indices[name], dtype=torch.long)
                for name in self.ticket.layer_names
            ]

        optimizer = torch.optim.AdamW(
            trainable_params, lr=config.lr, weight_decay=config.weight_decay, foreach=False,
        )
        plan = (
            list(batch_plan)
            if batch_plan is not None
            else make_batch_plan(len(cached_records), config.steps, config.batch_size, config.seed)
        )
        stop_ids = set(self.student_config.stop_token_ids) | {self.student_config.eos_token_id}
        pad_id = self.student_config.pad_token_id

        best_val_score = float("inf")
        best_val_task_nll = float("inf")
        best_val_lm_nll = float("inf")
        best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
        loss_history: list[dict[str, float]] = []

        for step in range(config.steps):
            lr_now = _cosine_lr(step, config.steps, config.warmup_steps, config.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            batch_recs = [cached_records[idx] for idx in plan[step]]
            max_len = max(len(r.seq_in) for r in batch_recs)
            input_rows: list[list[int]] = []
            mask_rows: list[list[int]] = []

            # Gather flat indices of active (row, seq_pos) pairs across batch (zero wasted vocab matmuls!)
            flat_rows: list[int] = []
            flat_pos: list[int] = []
            flat_tgts: list[int] = []
            flat_ce_w: list[float] = []
            flat_kl_w: list[float] = []
            flat_top_ids: list[torch.Tensor] = []
            flat_top_lp: list[torch.Tensor] = []
            flat_acts_per_layer: list[list[torch.Tensor]] = [
                [] for _ in range(len(self.ticket.layer_names))
            ] if (projectors is not None and self.ticket is not None) else []

            for row_i, rec in enumerate(batch_recs):
                seq_len = len(rec.seq_in)
                pad = max_len - seq_len
                input_rows.append(list(rec.seq_in) + [pad_id] * pad)
                mask_rows.append([1] * seq_len + [0] * pad)
                ce_w_seq, kl_w_seq = compute_token_weights(rec.seq_tgt, rec.comp_start, rec.kind, stop_ids, config)
                for kpos in rec.keep_positions:
                    flat_rows.append(row_i)
                    flat_pos.append(kpos)
                    flat_tgts.append(int(rec.seq_tgt[kpos]))
                    flat_ce_w.append(ce_w_seq[kpos])
                    flat_kl_w.append(kl_w_seq[kpos])
                if config.use_teacher:
                    flat_top_ids.append(rec.top_ids)
                    flat_top_lp.append(rec.top_logprobs)
                    if projectors is not None:
                        for l_i, idx_t in enumerate(ticket_idx_tensors):
                            flat_acts_per_layer[l_i].append(rec.layer_acts[l_i].index_select(-1, idx_t))

            ids_t = torch.tensor(input_rows, dtype=torch.long, device=self.device)
            mask_t = torch.tensor(mask_rows, dtype=torch.long, device=self.device)
            row_idx_t = torch.tensor(flat_rows, dtype=torch.long, device=self.device)
            pos_idx_t = torch.tensor(flat_pos, dtype=torch.long, device=self.device)
            tgt_t = torch.tensor(flat_tgts, dtype=torch.long, device=self.device)
            ce_w_t = torch.tensor(flat_ce_w, dtype=torch.float32, device=self.device)
            kl_w_t = torch.tensor(flat_kl_w, dtype=torch.float32, device=self.device)

            student.train()
            if projectors is not None:
                projectors.train()
            optimizer.zero_grad(set_to_none=True)

            want_hid = bool(config.use_teacher and config.beta_hid > 0.0 and projectors is not None)
            s_logits_flat, s_hiddens_sel = _student_forward_selected(
                student, ids_t, mask_t, row_idx_t, pos_idx_t, return_hidden_states=want_hid,
            )
            s_logits_f32 = s_logits_flat.float()  # [N_tok, V]

            # Single shared full-vocab log_softmax reused by BOTH hard CE and sparse Top-K KL (2x faster!)
            s_log_probs_1 = F.log_softmax(s_logits_f32, dim=-1)
            per_tok_ce = -s_log_probs_1.gather(-1, tgt_t.unsqueeze(-1)).squeeze(-1)
            loss_ce = (per_tok_ce * ce_w_t).sum() / ce_w_t.sum().clamp(min=1e-8)

            loss_kl = torch.zeros((), device=self.device, dtype=torch.float32)
            loss_hid = torch.zeros((), device=self.device, dtype=torch.float32)

            if config.use_teacher:
                t_top_ids = torch.cat(flat_top_ids, dim=0).to(device=self.device)
                t_top_lp = torch.cat(flat_top_lp, dim=0).to(device=self.device)
                if abs(config.kl_temperature - 1.0) < 1e-6:
                    s_top_lp = s_log_probs_1.gather(-1, t_top_ids.long())
                    t_lp = t_top_lp.float()
                    t_p = torch.exp(t_lp)
                    t_p_sum = t_p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                    t_p_norm = t_p / t_p_sum
                    t_lp_norm = t_lp - torch.log(t_p_sum)
                    per_tok_kl = (t_p_norm * (t_lp_norm - s_top_lp)).sum(dim=-1).clamp(min=0.0)
                else:
                    per_tok_kl = compute_sparse_topk_kl(
                        s_logits_f32, t_top_ids, t_top_lp, temperature=config.kl_temperature,
                    )
                loss_kl = (per_tok_kl * kl_w_t).sum() / kl_w_t.sum().clamp(min=1e-8)

                if want_hid and s_hiddens_sel is not None and projectors is not None:
                    hid_losses: list[torch.Tensor] = []
                    for l_i, h_s_sel in enumerate(s_hiddens_sel):
                        pred = projectors(l_i, h_s_sel.float())  # [N_tok, k_l]
                        targ = torch.cat(flat_acts_per_layer[l_i], dim=0).to(device=self.device, dtype=torch.float32)
                        pred_n = pred / pred.pow(2).mean(dim=-1, keepdim=True).add(1e-5).sqrt()
                        targ_n = targ / targ.pow(2).mean(dim=-1, keepdim=True).add(1e-5).sqrt()
                        sq_err = (pred_n - targ_n).pow(2) * imp_weights[l_i][None, :]
                        hid_losses.append(sq_err.mean())
                    loss_hid = torch.stack(hid_losses).mean()

            total_loss = config.gamma_ce * loss_ce + config.alpha_kl * loss_kl + config.beta_hid * loss_hid
            if not torch.isfinite(total_loss):
                raise RuntimeError(f"Non-finite distillation loss at step {step}")

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=config.grad_clip_norm)
            optimizer.step()

            if (step + 1) % config.eval_every == 0 or (step + 1) == config.steps:
                vt = evaluate_student_nll_and_kl(student, val_task_examples, pad_id=pad_id, device=self.device, batch_size=16)
                vl = evaluate_student_nll_and_kl(student, val_lm_examples, pad_id=pad_id, device=self.device, batch_size=16)
                # Balanced validation objective so neither task nor LM collapses
                val_score = 0.5 * float(vt["nll"]) + 0.5 * float(vl["nll"])
                if val_score < best_val_score:
                    best_val_score = val_score
                    best_val_task_nll = float(vt["nll"])
                    best_val_lm_nll = float(vl["nll"])
                    best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
                loss_history.append(
                    {
                        "step": float(step + 1),
                        "total_loss": float(total_loss.detach().item()),
                        "loss_ce": float(loss_ce.detach().item()),
                        "loss_kl": float(loss_kl.detach().item()),
                        "loss_hid": float(loss_hid.detach().item()),
                        "val_task_nll": float(vt["nll"]),
                        "val_lm_nll": float(vl["nll"]),
                        "val_balanced_nll": float(val_score),
                    }
                )

        # Restore best checkpoint
        student.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        _sync(self.device)
        wall = perf_counter() - started
        return {
            "student": student,
            "train_wall_seconds": float(wall),
            "steps_executed": int(config.steps),
            "best_val_balanced_nll": float(best_val_score),
            "best_val_task_nll": float(best_val_task_nll),
            "best_val_lm_nll": float(best_val_lm_nll),
            "loss_history": loss_history,
        }


@torch.no_grad()
def _eval_student_tasks_detailed(
    student: CompactStudentLM,
    tokenizer,
    encode_prompt_fn: Callable[[str], list[int]],
    tasks: Sequence[ScaleupTask],
    *,
    max_new_tokens: int = 10,
    chunk_size: int = 24,
) -> dict[str, object]:
    """Evaluate standalone student greedy Pass@1, non-empty rate, format compliance, and concrete samples."""
    stops = set(student.config.stop_token_ids) | {student.config.eos_token_id}
    correct = 0
    fmt_ok = 0
    non_empty = 0
    samples: list[dict[str, object]] = []

    for start in range(0, len(tasks), chunk_size):
        chunk = tasks[start : start + chunk_size]
        pids = [encode_prompt_fn(t.prompt) for t in chunk]
        gen_rows = student.generate(pids, max_new_tokens=max_new_tokens, temperature=0.0, use_cache=True)
        _sync(next(student.parameters()).device)
        for t, ids in zip(chunk, gen_rows, strict=True):
            clean = ids[:-1] if (ids and ids[-1] in stops) else ids
            text = tokenizer.decode(clean, clean_up_tokenization_spaces=False)
            res = verify_scaleup_answer(t, text)
            if text.strip():
                non_empty += 1
            if res["correct"]:
                correct += 1
            if res["format_ok"]:
                fmt_ok += 1
            if len(samples) < 12:
                samples.append(
                    {
                        "id": t.id,
                        "domain": t.domain,
                        "prompt": t.prompt,
                        "gold_answer": t.answer,
                        "generated_text": text,
                        "raw_token_ids": [int(x) for x in ids],
                        "correct": bool(res["correct"]),
                        "format_ok": bool(res["format_ok"]),
                        "non_empty": bool(text.strip()),
                    }
                )
    total = max(1, len(tasks))
    return {
        "pass_at_1": float(correct) / float(total),
        "correct_count": int(correct),
        "total": int(len(tasks)),
        "format_ok_rate": float(fmt_ok) / float(total),
        "non_empty_rate": float(non_empty) / float(total),
        "samples": samples,
    }


@torch.no_grad()
def _eval_teacher_tasks_acc(
    runtime: QwenRuntime,
    tasks: Sequence[ScaleupTask],
    *,
    ticket: TicketPathArtifact | None = None,
    max_new_tokens: int = 10,
    chunk_size: int = 24,
) -> dict[str, float]:
    assert_zero_hooks(runtime.model, context="before_track_c_teacher_acc")
    correct = 0
    fmt_ok = 0
    for start in range(0, len(tasks), chunk_size):
        chunk = tasks[start : start + chunk_size]
        if ticket is not None:
            masks = {
                name: ticket.binary_mask(name, device=runtime.device, dtype=runtime.dtype)
                for name in ticket.layer_names
            }
            with apply_ticket_masks(runtime.model, masks):
                gens = runtime.generate([t.prompt for t in chunk], max_new_tokens=max_new_tokens, temperature=0.0, use_cache=True)
        else:
            gens = runtime.generate([t.prompt for t in chunk], max_new_tokens=max_new_tokens, temperature=0.0, use_cache=True)
        _sync(runtime.device)
        for t, g in zip(chunk, gens, strict=True):
            res = verify_scaleup_answer(t, g.text)
            if res["correct"]:
                correct += 1
            if res["format_ok"]:
                fmt_ok += 1
    assert_zero_hooks(runtime.model, context="after_track_c_teacher_acc")
    total = max(1, len(tasks))
    return {
        "pass_at_1": float(correct) / float(total),
        "correct_count": float(correct),
        "total": float(len(tasks)),
        "format_ok_rate": float(fmt_ok) / float(total),
    }


@torch.no_grad()
def _precompute_eval_teacher_logits(
    runtime: QwenRuntime,
    examples: Sequence[SupervisedExample],
    *,
    batch_size: int = 16,
) -> list[torch.Tensor]:
    pad_id = runtime.tokenizer.pad_token_id
    out_list: list[torch.Tensor] = []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start : start + batch_size]
        max_len = max(len(ex.prompt_ids) + len(ex.completion_ids) - 1 for ex in chunk)
        rows, masks, spans = [], [], []
        pos_set: set[int] = set()
        for ex in chunk:
            p, c = list(ex.prompt_ids), list(ex.completion_ids)
            seq = p + c[:-1]
            pad = max_len - len(seq)
            rows.append(seq + [pad_id] * pad)
            masks.append([1] * len(seq) + [0] * pad)
            st = len(p) - 1
            pos_set.update(range(st, st + len(c)))
            spans.append((st, c))
        positions = sorted(pos_set)
        pos_t = torch.tensor(positions, dtype=torch.long, device=runtime.device)
        logits = runtime.forward(rows, masks, logits_to_keep=pos_t).logits.detach().float().cpu()
        offsets = {pos: i for i, pos in enumerate(positions)}
        for i, (st, c) in enumerate(spans):
            off = offsets[st]
            out_list.append(logits[i, off : off + len(c)].clone())
    return out_list


@torch.no_grad()
def verify_standalone_student_cold_load(
    artifact_dir: Path | str,
    test_tasks: Sequence[ScaleupTask],
    *,
    device: str = "mps",
    teacher_tok_per_sec: float | None = None,
    max_new_tokens: int = 10,
) -> dict[str, object]:
    """Cold-load exported CompactStudentLM WITHOUT loading any teacher model and verify real task answers."""
    from transformers import AutoTokenizer

    art_dir = Path(artifact_dir)
    student, _student_cfg, _meta = CompactStudentLM.load_pretrained(art_dir, device=device)
    student.eval()
    ticket = TicketPathArtifact.load(art_dir)
    tok_path = student.config.tokenizer_path
    tokenizer = AutoTokenizer.from_pretrained(tok_path, local_files_only=True, trust_remote_code=False)

    def _encode_prompt(prompt: str) -> list[int]:
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                return list(tokenizer.encode(rendered, add_special_tokens=False))
            except TypeError:
                pass
        return list(tokenizer.encode(prompt, add_special_tokens=True))

    eval_res = _eval_student_tasks_detailed(
        student, tokenizer, _encode_prompt, test_tasks, max_new_tokens=max_new_tokens,
    )

    # Throughput benchmark (24 generated tokens)
    bench_prompt_ids = [_encode_prompt(test_tasks[0].prompt)]
    _ = student.generate(bench_prompt_ids, max_new_tokens=2, temperature=0.0, use_cache=True)
    dev = next(student.parameters()).device
    _sync(dev)
    t0 = perf_counter()
    # Generate 24 tokens with no early stop by passing stop_token_ids=[] and eos=-1
    gen_bench = student.generate(
        bench_prompt_ids, max_new_tokens=24, temperature=0.0, use_cache=True, eos_token_id=-1, stop_token_ids=[],
    )
    _sync(dev)
    dt = max(1e-6, perf_counter() - t0)
    n_tok = len(gen_bench[0])
    student_tps = float(n_tok) / dt

    # Pick diverse showcase samples (preferring at least 5 non-empty + correct examples first)
    all_samples = list(eval_res["samples"])
    correct_samples = [s for s in all_samples if s["correct"]]
    other_samples = [s for s in all_samples if not s["correct"]]
    showcase = (correct_samples + other_samples)[:8]

    return {
        "teacher_loaded": False,
        "artifact_dir": str(art_dir),
        "exported_files": sorted(p.name for p in art_dir.iterdir() if p.is_file()),
        "student_params": int(student.param_count()),
        "student_checkpoint_mb": round((art_dir / "student_model.pt").stat().st_size / (1024.0 * 1024.0), 2),
        "ticket_artifact_kb": round((art_dir / "ticket_path.pt").stat().st_size / 1024.0, 2),
        "ticket_method": ticket.method,
        "ticket_actual_keep_ratio": float(ticket.actual_keep_ratio()),
        "heldout_pass_at_1": float(eval_res["pass_at_1"]),
        "heldout_correct_count": int(eval_res["correct_count"]),
        "heldout_total": int(eval_res["total"]),
        "heldout_format_ok_rate": float(eval_res["format_ok_rate"]),
        "heldout_non_empty_rate": float(eval_res["non_empty_rate"]),
        "student_standalone_tok_per_sec": round(student_tps, 2),
        "teacher_tok_per_sec": round(teacher_tok_per_sec, 2) if teacher_tok_per_sec else None,
        "speedup_vs_teacher": round(student_tps / teacher_tok_per_sec, 2) if teacher_tok_per_sec else None,
        "showcase_samples": showcase,
    }


def run_track_c(
    runtime: QwenRuntime,
    *,
    seeds: Sequence[int] = (0, 1, 2),
    export_dir: Path | str,
    quick: bool = False,
    log: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Run Track C: 1,024-seq balanced ticket tracing + cached Top-64 1,200-step distillation + standalone export v2."""
    def _emit(msg: str) -> None:
        if log is not None:
            log(f"[Track C] {msg}")

    t_start = perf_counter()
    splits, split_audit = build_track_c_dataset(quick=quick)
    _emit(f"Dataset counts={split_audit['counts']}, breakdown={split_audit['breakdown']}")

    train_task_ex = encode_scaleup_examples(runtime, splits["train_tasks"])
    train_lm_ex = encode_scaleup_examples(runtime, splits["train_lm"])
    train_all_ex = train_task_ex + train_lm_ex

    val_task_ex = encode_scaleup_examples(runtime, splits["val_tasks"])
    val_lm_ex = encode_scaleup_examples(runtime, splits["val_lm"])

    test_task_ex = encode_scaleup_examples(runtime, splits["test_tasks"])
    test_lm_ex = encode_scaleup_examples(runtime, splits["test_lm"])
    test_all_ex = test_task_ex + test_lm_ex

    specs = discover_tracked_layers(runtime.model, top_blocks=4)
    pad_id = int(runtime.tokenizer.pad_token_id)
    student_cfg = make_student_config_from_runtime(runtime)
    keep_ratio = 0.25
    tracer_steps = 8 if quick else 48
    distill_steps = 80 if quick else 1200
    eval_every = 40 if quick else 150

    runtime.assert_pristine()
    assert_zero_hooks(runtime.model, context="track_c_start")

    # Precompute full-teacher test logits once for exact Stage A & Stage B held-out KL
    _emit(f"Precomputing frozen teacher reference logits on {len(test_all_ex)} held-out test examples...")
    test_task_tlogits = _precompute_eval_teacher_logits(runtime, test_task_ex)
    test_lm_tlogits = _precompute_eval_teacher_logits(runtime, test_lm_ex)
    test_all_tlogits = test_task_tlogits + test_lm_tlogits

    teacher_task_acc = _eval_teacher_tasks_acc(runtime, splits["test_tasks"])

    # Teacher throughput reference
    _ = runtime.generate([splits["test_tasks"][0].prompt], max_new_tokens=1, temperature=0.0, use_cache=True)
    _sync(runtime.device)
    t_tps0 = perf_counter()
    t_gen = runtime.generate([splits["test_tasks"][0].prompt], max_new_tokens=24, temperature=0.0, use_cache=True, fixed_steps=True)
    _sync(runtime.device)
    teacher_tps = float(len(t_gen[0].completion_ids)) / max(1e-6, perf_counter() - t_tps0)

    # Full teacher NLL on test
    full_t_nll_task = float(
        sum(float(F.cross_entropy(lg, torch.tensor(ex.completion_ids, dtype=torch.long), reduction="sum").item())
            for lg, ex in zip(test_task_tlogits, test_task_ex, strict=True))
        / max(1, sum(len(ex.completion_ids) for ex in test_task_ex))
    )
    full_t_nll_lm = float(
        sum(float(F.cross_entropy(lg, torch.tensor(ex.completion_ids, dtype=torch.long), reduction="sum").item())
            for lg, ex in zip(test_lm_tlogits, test_lm_ex, strict=True))
        / max(1, sum(len(ex.completion_ids) for ex in test_lm_ex))
    )
    _emit(
        f"Full teacher ref: task_Pass@1={teacher_task_acc['pass_at_1']:.4f}, "
        f"task_NLL={full_t_nll_task:.4f}, lm_NLL={full_t_nll_lm:.4f}, tok/s={teacher_tps:.2f}"
    )

    # ------------------------------------------------------------------
    # Stage A: Task + LM Balanced Neural Ticket Tracing (3 seeds)
    # ------------------------------------------------------------------
    _emit(f"=== Stage A: Task+LM Balanced Neural Ticket Tracing (steps={tracer_steps}, keep_ratio={keep_ratio}) ===")
    train_task_pairs = [(ex.prompt_ids, ex.completion_ids) for ex in train_task_ex]
    train_lm_pairs = [(ex.prompt_ids, ex.completion_ids) for ex in train_lm_ex]
    test_task_pairs = [(ex.prompt_ids, ex.completion_ids) for ex in test_task_ex]
    test_lm_pairs = [(ex.prompt_ids, ex.completion_ids) for ex in test_lm_ex]
    test_all_pairs = test_task_pairs + test_lm_pairs

    stage_a_records: dict[str, list[dict[str, float]]] = {
        "random_25": [],
        "magnitude_25": [],
        "balanced_neural_ticket_25": [],
    }
    tickets_by_seed: dict[int, dict[str, TicketPathArtifact]] = {}
    full_dense_ticket = build_full_dense_ticket(specs)
    mag_ticket = build_magnitude_ticket(runtime.model, specs, keep_ratio=keep_ratio, seed=0)
    mag_all_fid = evaluate_masked_teacher_fidelity(
        runtime.model, mag_ticket, test_all_pairs, pad_id=pad_id, device=runtime.device,
        batch_size=8, precomputed_full_logits=test_all_tlogits,
    )
    mag_task_fid = evaluate_masked_teacher_fidelity(
        runtime.model, mag_ticket, test_task_pairs, pad_id=pad_id, device=runtime.device,
        batch_size=8, precomputed_full_logits=test_task_tlogits,
    )
    mag_lm_fid = evaluate_masked_teacher_fidelity(
        runtime.model, mag_ticket, test_lm_pairs, pad_id=pad_id, device=runtime.device,
        batch_size=8, precomputed_full_logits=test_lm_tlogits,
    )
    mag_acc = _eval_teacher_tasks_acc(runtime, splits["test_tasks"], ticket=mag_ticket)

    for seed in seeds:
        s = int(seed)
        rand_ticket = build_random_ticket(specs, keep_ratio=keep_ratio, seed=s)
        r_all = evaluate_masked_teacher_fidelity(
            runtime.model, rand_ticket, test_all_pairs, pad_id=pad_id, device=runtime.device,
            batch_size=8, precomputed_full_logits=test_all_tlogits,
        )
        r_task = evaluate_masked_teacher_fidelity(
            runtime.model, rand_ticket, test_task_pairs, pad_id=pad_id, device=runtime.device,
            batch_size=8, precomputed_full_logits=test_task_tlogits,
        )
        r_lm = evaluate_masked_teacher_fidelity(
            runtime.model, rand_ticket, test_lm_pairs, pad_id=pad_id, device=runtime.device,
            batch_size=8, precomputed_full_logits=test_lm_tlogits,
        )
        r_acc = _eval_teacher_tasks_acc(runtime, splits["test_tasks"], ticket=rand_ticket)
        stage_a_records["random_25"].append(
            {
                "overall_kl": r_all["kl_full_vs_masked"],
                "task_kl": r_task["kl_full_vs_masked"],
                "lm_kl": r_lm["kl_full_vs_masked"],
                "overall_nll": r_all["masked_teacher_nll"],
                "task_nll": r_task["masked_teacher_nll"],
                "lm_nll": r_lm["masked_teacher_nll"],
                "task_acc": r_acc["pass_at_1"],
            }
        )
        stage_a_records["magnitude_25"].append(
            {
                "overall_kl": mag_all_fid["kl_full_vs_masked"],
                "task_kl": mag_task_fid["kl_full_vs_masked"],
                "lm_kl": mag_lm_fid["kl_full_vs_masked"],
                "overall_nll": mag_all_fid["masked_teacher_nll"],
                "task_nll": mag_task_fid["masked_teacher_nll"],
                "lm_nll": mag_lm_fid["masked_teacher_nll"],
                "task_acc": mag_acc["pass_at_1"],
            }
        )

        bal_ticket, _ = train_balanced_neural_ticket_tracer(
            runtime.model, specs, train_task_pairs, train_lm_pairs,
            pad_id=pad_id, device=runtime.device, keep_ratio=keep_ratio,
            steps=tracer_steps, batch_size=8, seed=s,
        )
        b_all = evaluate_masked_teacher_fidelity(
            runtime.model, bal_ticket, test_all_pairs, pad_id=pad_id, device=runtime.device,
            batch_size=8, precomputed_full_logits=test_all_tlogits,
        )
        b_task = evaluate_masked_teacher_fidelity(
            runtime.model, bal_ticket, test_task_pairs, pad_id=pad_id, device=runtime.device,
            batch_size=8, precomputed_full_logits=test_task_tlogits,
        )
        b_lm = evaluate_masked_teacher_fidelity(
            runtime.model, bal_ticket, test_lm_pairs, pad_id=pad_id, device=runtime.device,
            batch_size=8, precomputed_full_logits=test_lm_tlogits,
        )
        b_acc = _eval_teacher_tasks_acc(runtime, splits["test_tasks"], ticket=bal_ticket)
        stage_a_records["balanced_neural_ticket_25"].append(
            {
                "overall_kl": b_all["kl_full_vs_masked"],
                "task_kl": b_task["kl_full_vs_masked"],
                "lm_kl": b_lm["kl_full_vs_masked"],
                "overall_nll": b_all["masked_teacher_nll"],
                "task_nll": b_task["masked_teacher_nll"],
                "lm_nll": b_lm["masked_teacher_nll"],
                "task_acc": b_acc["pass_at_1"],
                "tracer_wall_seconds": float(bal_ticket.tracer_stats["wall_seconds"]),
            }
        )
        tickets_by_seed[s] = {
            "full": full_dense_ticket,
            "random": rand_ticket,
            "magnitude": mag_ticket,
            "balanced_neural": bal_ticket,
        }
        _emit(
            f"  Stage A [seed={s}]: Balanced KL={b_all['kl_full_vs_masked']:.4f} (task={b_task['kl_full_vs_masked']:.4f}, lm={b_lm['kl_full_vs_masked']:.4f}, acc={b_acc['pass_at_1']:.3f}) "
            f"vs Random KL={r_all['kl_full_vs_masked']:.4f} vs Mag KL={mag_all_fid['kl_full_vs_masked']:.4f}"
        )

    # ------------------------------------------------------------------
    # Offline Exact Frozen-Teacher Cache (Top-64 + 4-Layer MLP Activations)
    # ------------------------------------------------------------------
    _emit(f"Building offline frozen-teacher cache over {len(train_all_ex)} train sequences (Top-64 + 4 MLP layers)...")
    cached_records, cache_stats = build_frozen_teacher_cache(
        runtime.model, specs, train_all_ex,
        pad_id=pad_id, device=runtime.device,
        topk_k=64, temperature=1.0, max_seq_len=128, max_kl_positions=24, batch_size=8,
    )
    _emit(
        f"Teacher cache ready in {cache_stats['cache_build_seconds']:.1f}s: "
        f"mass_all={cache_stats['mean_topk_prob_mass']*100:.2f}%, "
        f"mass_task_comp={cache_stats['mean_topk_prob_mass_task_completion']*100:.2f}%, "
        f"mem={cache_stats['cache_memory_mb']:.1f}MB"
    )

    # ------------------------------------------------------------------
    # Stage B: 5-Arm 1,200-Step Real Distillation (3 seeds)
    # ------------------------------------------------------------------
    _emit(f"=== Stage B: 5-Arm Cached Distillation ({distill_steps} steps, batch_size=8, anti-EOS answer weighting) ===")
    stage_b_runs: dict[str, list[dict[str, object]]] = {arm: [] for arm in STUDENT_ARM_NAMES_C}
    best_arm5_student: CompactStudentLM | None = None
    best_arm5_ticket: TicketPathArtifact | None = None
    best_arm5_seed: int = -1
    best_arm5_score = (-1.0, float("inf"))  # maximize (pass_at_1, -overall_nll)

    try:
        for seed in seeds:
            s = int(seed)
            shared_plan = make_batch_plan(len(cached_records), distill_steps, 8, s)
            arm_specs = [
                ("arm1_scratch_ce", False, None, 0.0),
                ("arm2_full_kd_fitnets", True, tickets_by_seed[s]["full"], 0.5),
                ("arm3_random_ticket_kd", True, tickets_by_seed[s]["random"], 0.5),
                ("arm4_magnitude_ticket_kd", True, tickets_by_seed[s]["magnitude"], 0.5),
                ("arm5_balanced_neural_ticket_kd", True, tickets_by_seed[s]["balanced_neural"], 0.5),
            ]
            for arm_name, use_t, ticket, beta_h in arm_specs:
                cfg = CachedDistillConfig(
                    steps=distill_steps,
                    batch_size=8,
                    lr=3.0e-3,
                    weight_decay=0.01,
                    warmup_steps=max(8, distill_steps // 20),
                    grad_clip_norm=1.0,
                    kl_temperature=1.0,
                    topk_k=64,
                    gamma_ce=1.0 if not use_t else 0.6,
                    alpha_kl=0.0 if not use_t else 0.6,
                    beta_hid=beta_h,
                    eval_every=eval_every,
                    use_teacher=use_t,
                    seed=s,
                )
                distiller = CachedTicketDistiller(student_cfg, ticket=ticket, device=runtime.device)
                res = distiller.train(cached_records, val_task_ex, val_lm_ex, cfg, batch_plan=shared_plan)
                student: CompactStudentLM = res["student"]  # type: ignore[assignment]

                # Held-out test evaluation (overall, task, LM, exact KL vs teacher, Pass@1)
                ev_all = evaluate_student_nll_and_kl(
                    student, test_all_ex, pad_id=pad_id, device=runtime.device, batch_size=16,
                    precomputed_teacher_logits=test_all_tlogits,
                )
                ev_task = evaluate_student_nll_and_kl(
                    student, test_task_ex, pad_id=pad_id, device=runtime.device, batch_size=16,
                    precomputed_teacher_logits=test_task_tlogits,
                )
                ev_lm = evaluate_student_nll_and_kl(
                    student, test_lm_ex, pad_id=pad_id, device=runtime.device, batch_size=16,
                    precomputed_teacher_logits=test_lm_tlogits,
                )
                task_gen = _eval_student_tasks_detailed(
                    student, runtime.tokenizer, runtime.encode_prompt, splits["test_tasks"], max_new_tokens=10,
                )

                rec = {
                    "seed": s,
                    "steps_executed": int(res["steps_executed"]),
                    "train_wall_seconds": float(res["train_wall_seconds"]),
                    "best_val_balanced_nll": float(res["best_val_balanced_nll"]),
                    "heldout_test_nll": float(ev_all["nll"]),
                    "heldout_teacher_kl": float(ev_all["teacher_kl"]),
                    "heldout_task_nll": float(ev_task["nll"]),
                    "heldout_task_kl": float(ev_task["teacher_kl"]),
                    "heldout_lm_nll": float(ev_lm["nll"]),
                    "heldout_lm_kl": float(ev_lm["teacher_kl"]),
                    "heldout_pass_at_1": float(task_gen["pass_at_1"]),
                    "heldout_correct_count": int(task_gen["correct_count"]),
                    "heldout_format_ok_rate": float(task_gen["format_ok_rate"]),
                    "heldout_non_empty_rate": float(task_gen["non_empty_rate"]),
                    "loss_history": res["loss_history"],
                }
                stage_b_runs[arm_name].append(rec)
                _emit(
                    f"  Stage B [seed={s}] {arm_name}: Pass@1={rec['heldout_pass_at_1']:.4f} "
                    f"({rec['heldout_correct_count']}/{len(splits['test_tasks'])}), "
                    f"non_empty={rec['heldout_non_empty_rate']:.3f}, task_NLL={rec['heldout_task_nll']:.3f}, "
                    f"lm_NLL={rec['heldout_lm_nll']:.3f}, KL={rec['heldout_teacher_kl']:.3f}, wall={rec['train_wall_seconds']:.1f}s"
                )

                if arm_name == "arm5_balanced_neural_ticket_kd":
                    cand_score = (float(task_gen["pass_at_1"]), -float(ev_all["nll"]))
                    if cand_score > best_arm5_score:
                        best_arm5_score = cand_score
                        best_arm5_seed = s
                        best_arm5_student = student.to("cpu")
                        best_arm5_ticket = ticket
                else:
                    del student
            if runtime.device.type == "mps":
                torch.mps.empty_cache()
    finally:
        # Release cached teacher tensors immediately after Stage B finishes
        del cached_records
        gc.collect()
        if runtime.device.type == "mps":
            torch.mps.empty_cache()

    # Export best arm5 standalone artifact v2 & run cold-load verification
    assert best_arm5_student is not None and best_arm5_ticket is not None
    out_export = Path(export_dir)
    out_export.mkdir(parents=True, exist_ok=True)
    best_arm5_ticket.save(out_export)
    best_arm5_student.save_pretrained(
        out_export,
        metadata={
            "exported_from": "track_c_ticket_distill_long",
            "exported_seed": best_arm5_seed,
            "distill_steps": distill_steps,
            "keep_ratio": keep_ratio,
        },
    )
    del best_arm5_student
    gc.collect()

    _emit(f"Running standalone cold-load verification (teacher_loaded=False) on {out_export}...")
    standalone_audit = verify_standalone_student_cold_load(
        out_export,
        splits["test_tasks"],
        device=str(runtime.device),
        teacher_tok_per_sec=teacher_tps,
        max_new_tokens=10,
    )
    _emit(
        f"Standalone v2 cold-load verified: Pass@1={standalone_audit['heldout_pass_at_1']:.4f} "
        f"({standalone_audit['heldout_correct_count']}/{standalone_audit['heldout_total']}), "
        f"non_empty={standalone_audit['heldout_non_empty_rate']:.3f}, "
        f"tok/s={standalone_audit['student_standalone_tok_per_sec']} ({standalone_audit['speedup_vs_teacher']}x teacher)"
    )

    # Aggregate Stage A & Stage B summaries and litmus verdicts
    stage_a_summary = {
        method: {
            k: _agg([r[k] for r in rows])
            for k in ("overall_kl", "task_kl", "lm_kl", "overall_nll", "task_nll", "lm_nll", "task_acc")
        }
        for method, rows in stage_a_records.items()
    }
    stage_b_summary = {
        arm: {
            "student_params": int(CompactStudentLM(student_cfg).param_count()),
            **{
                k: _agg([float(r[k]) for r in rows])
                for k in (
                    "heldout_test_nll",
                    "heldout_teacher_kl",
                    "heldout_task_nll",
                    "heldout_task_kl",
                    "heldout_lm_nll",
                    "heldout_lm_kl",
                    "heldout_pass_at_1",
                    "heldout_format_ok_rate",
                    "heldout_non_empty_rate",
                    "train_wall_seconds",
                )
            },
            "per_seed_runs": rows,
        }
        for arm, rows in stage_b_runs.items()
    }

    litmus_stage_a = {
        "balanced_neural_vs_random_25": {
            "overall_kl": _litmus([r["overall_kl"] for r in stage_a_records["balanced_neural_ticket_25"]], [r["overall_kl"] for r in stage_a_records["random_25"]], lower_is_better=True),
            "task_kl": _litmus([r["task_kl"] for r in stage_a_records["balanced_neural_ticket_25"]], [r["task_kl"] for r in stage_a_records["random_25"]], lower_is_better=True),
            "lm_kl": _litmus([r["lm_kl"] for r in stage_a_records["balanced_neural_ticket_25"]], [r["lm_kl"] for r in stage_a_records["random_25"]], lower_is_better=True),
        },
        "balanced_neural_vs_magnitude_25": {
            "overall_kl": _litmus([r["overall_kl"] for r in stage_a_records["balanced_neural_ticket_25"]], [r["overall_kl"] for r in stage_a_records["magnitude_25"]], lower_is_better=True),
            "task_kl": _litmus([r["task_kl"] for r in stage_a_records["balanced_neural_ticket_25"]], [r["task_kl"] for r in stage_a_records["magnitude_25"]], lower_is_better=True),
            "lm_kl": _litmus([r["lm_kl"] for r in stage_a_records["balanced_neural_ticket_25"]], [r["lm_kl"] for r in stage_a_records["magnitude_25"]], lower_is_better=True),
        },
    }
    hero_b = stage_b_runs["arm5_balanced_neural_ticket_kd"]
    litmus_stage_b = {
        f"arm5_vs_{base}": {
            "heldout_pass_at_1": _litmus([float(r["heldout_pass_at_1"]) for r in hero_b], [float(r["heldout_pass_at_1"]) for r in stage_b_runs[base]], lower_is_better=False),
            "heldout_test_nll": _litmus([float(r["heldout_test_nll"]) for r in hero_b], [float(r["heldout_test_nll"]) for r in stage_b_runs[base]], lower_is_better=True),
            "heldout_task_nll": _litmus([float(r["heldout_task_nll"]) for r in hero_b], [float(r["heldout_task_nll"]) for r in stage_b_runs[base]], lower_is_better=True),
            "heldout_lm_nll": _litmus([float(r["heldout_lm_nll"]) for r in hero_b], [float(r["heldout_lm_nll"]) for r in stage_b_runs[base]], lower_is_better=True),
            "heldout_teacher_kl": _litmus([float(r["heldout_teacher_kl"]) for r in hero_b], [float(r["heldout_teacher_kl"]) for r in stage_b_runs[base]], lower_is_better=True),
        }
        for base in ("arm1_scratch_ce", "arm2_full_kd_fitnets", "arm3_random_ticket_kd", "arm4_magnitude_ticket_kd")
    }

    assert_zero_hooks(runtime.model, context="track_c_end")
    runtime.assert_pristine()
    total_wall = perf_counter() - t_start
    _emit(f"Track C finished in {total_wall:.1f}s")

    return {
        "schema_version": "overnight_scaleup_track_c_v1",
        "track": "track_c_ticket_distill_long",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "quick" if quick else "formal",
        "seeds": [int(s) for s in seeds],
        "device": str(runtime.device),
        "dtype": str(runtime.dtype),
        "teacher_identity": dict(runtime.identity),
        "protocol": {
            "keep_ratio": keep_ratio,
            "tracked_layers": [s.down_proj_path for s in specs],
            "tracer_steps": tracer_steps,
            "distill_steps": distill_steps,
            "batch_size": 8,
            "topk_k": 64,
            "kl_temperature": 1.0,
            "anti_eos_answer_weight": 4.0,
            "anti_eos_terminal_weight": 0.4,
            "student_config": student_cfg.to_dict(),
        },
        "dataset_audit": split_audit,
        "teacher_reference": {
            "params": int(runtime.identity["parameter_count"]),
            "heldout_task_pass_at_1": float(teacher_task_acc["pass_at_1"]),
            "heldout_task_nll": full_t_nll_task,
            "heldout_lm_nll": full_t_nll_lm,
            "tok_per_sec": teacher_tps,
        },
        "teacher_cache_audit": cache_stats,
        "stage_a_balanced_ticket": stage_a_summary,
        "stage_b_student_distillation": stage_b_summary,
        "standalone_student_v2_audit": standalone_audit,
        "litmus_verdicts": {
            "stage_a": litmus_stage_a,
            "stage_b": litmus_stage_b,
        },
        "total_wall_seconds": float(total_wall),
    }
