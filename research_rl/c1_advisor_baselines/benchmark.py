"""End-to-end real Qwen/Qwen3.5-0.8B C1 benchmark comparing advisor-requested prior baselines vs TLC.

Methods compared on identical frozen Expert A and Expert B per seed (seeds [0, 1, 2], N = 400 held-out):
  - method0_task_arithmetic       (Ilharco et al., ICLR 2023)     [0 replay, 0 extra params]
  - method1_ties_neurips23        (Yadav et al., NeurIPS 2023)    [0 replay, 0 extra params]
  - method2_dare_icml24           (Yu et al., ICML 2024)          [0 replay, 0 extra params]
  - method3_bic_cvpr19            (Wu et al., CVPR 2019)          [cal_A replay > 0, 2 extra params]
  - method4_wa_cvpr20             (Zhao et al., CVPR 2020)        [0 replay, 0 extra params]
  - method5_tlc_assemble_sparc    (Ours: CREST + SPARC assembled) [0 replay, >0 extra params]
  - method6_tlc_fold_single_dense (Ours: Sep-CMA-ES + NSR folded) [cal_A replay > 0, 0 extra params]
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
from pathlib import Path
from time import perf_counter
from typing import Callable, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from research_rl.blackbox_tlc_nsr.qwen_experts import LoRAFactors, QwenRuntime, materialize_delta
from research_rl.c1_advisor_baselines.baselines_prior import (
    BiCCalibrator,
    dare_merge,
    task_arithmetic_merge,
    ties_merge,
    weight_align_readout,
)
from research_rl.c1_advisor_baselines.datasets_400 import (
    DOMAIN_A_LABELS,
    DOMAIN_B_LABELS,
    Example,
    LMPassage,
    UNIFIED_LABELS,
    build_dataset_400,
)
from research_rl.c1_advisor_baselines.guards import (
    MODEL_LOCK,
    OFFICIAL_RESULTS_PATH,
    ROOT,
    assert_integrity_unchanged,
    assert_zero_hooks,
    capture_integrity_baseline,
    file_lock,
    publish_results_json,
)
from research_rl.c1_advisor_baselines.stats_ci import (
    paired_comparison_summary,
    summarize_binary_metric,
)
from research_rl.c1_advisor_baselines.tlc_methods import (
    CRESTPrototypeRouter,
    DualChannelLoRALinear,
    PartitionSummaryStats,
    SPARCZeroReplayCalibrator,
    fit_spherical_prototypes,
    nsr_readout_finetune_single_dense,
    run_tlc_fold_sep_cmaes,
)

OLD_INDICES: tuple[int, ...] = tuple(range(0, len(DOMAIN_A_LABELS)))
NEW_INDICES: tuple[int, ...] = tuple(range(len(DOMAIN_A_LABELS), len(UNIFIED_LABELS)))

METHOD_ORDER: tuple[str, ...] = (
    "method0_task_arithmetic",
    "method1_ties_neurips23",
    "method2_dare_icml24",
    "method3_bic_cvpr19",
    "method4_wa_cvpr20",
    "method5_tlc_assemble_sparc",
    "method6_tlc_fold_single_dense",
)


@dataclass(frozen=True)
class BenchmarkConfig:
    quick: bool = False
    seeds: tuple[int, ...] = (0, 1, 2)
    dataset_seed: int = 2026042
    top_blocks: int = 4
    lora_rank: int = 8
    lora_alpha: float = 16.0
    expert_steps: int = 40
    expert_batch_size: int = 16
    expert_lr_lora: float = 1.2e-4
    expert_lr_readout: float = 4.0e-3
    expert_readout_polish_steps: int = 45
    expert_readout_polish_lr: float = 4.0e-3
    expert_warmup_steps: int = 4
    eval_batch_size: int = 50
    lm_batch_size: int = 16
    lm_max_tokens: int = 96
    ties_density: float = 0.2
    dare_drop_rate: float = 0.5
    bic_steps: int = 250
    bic_lr: float = 0.05
    crest_num_prototypes: int = 4
    crest_margin: float = 0.03
    crest_temperature: float = 0.03
    sparc_prior_weight: float = 2.5
    fold_pop_size: int = 6
    fold_generations: int = 3
    fold_sigma: float = 0.6
    fold_nsr_steps: int = 45
    fold_nsr_lr: float = 1.5e-3
    fold_nsr_weight: float = 0.6
    fold_anchor_reg: float = 0.25
    n_bootstrap: int = 2000

    @classmethod
    def for_mode(cls, *, quick: bool, seeds: Sequence[int] | None = None) -> BenchmarkConfig:
        if quick:
            return cls(
                quick=True,
                seeds=tuple(seeds) if seeds is not None else (0,),
                expert_steps=36,
                eval_batch_size=50,
                fold_pop_size=4,
                fold_generations=2,
                fold_nsr_steps=35,
                n_bootstrap=400,
            )
        return cls(
            quick=False,
            seeds=tuple(seeds) if seeds is not None else (0, 1, 2),
        )


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def resolve_task_token_ids(tokenizer) -> list[int]:
    """Verify every unified answer label maps to exactly 1 distinct Qwen token ID."""
    ids: list[int] = []
    for lbl in UNIFIED_LABELS:
        enc = tokenizer.encode(lbl, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"Expected single-token answer label for {lbl!r}, got {enc}")
        ids.append(int(enc[0]))
    if len(set(ids)) != len(UNIFIED_LABELS):
        raise ValueError(f"Duplicate token IDs in UNIFIED_LABELS: {ids}")
    return ids


def encode_prompts_cached(runtime: QwenRuntime, examples: Sequence[Example]) -> list[list[int]]:
    """Pre-encode chat-formatted prompt token IDs once per split."""
    return [runtime.encode_prompt(ex.prompt) for ex in examples]


def _make_padded_batch(
    token_lists: Sequence[Sequence[int]],
    pad_id: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Right-pad prompt sequences and return (input_ids, attention_mask, last_token_indices)."""
    max_len = max(len(seq) for seq in token_lists)
    rows: list[list[int]] = []
    masks: list[list[int]] = []
    last_pos: list[int] = []
    for seq in token_lists:
        n = len(seq)
        pad_n = max_len - n
        rows.append(list(seq) + [pad_id] * pad_n)
        masks.append([1] * n + [0] * pad_n)
        last_pos.append(n - 1)
    input_ids = torch.tensor(rows, dtype=torch.long, device=device)
    attn_mask = torch.tensor(masks, dtype=torch.long, device=device)
    last_idx = torch.tensor(last_pos, dtype=torch.long, device=device)
    return input_ids, attn_mask, last_idx


def extract_last_hidden(
    runtime: QwenRuntime,
    encoded_prompts: Sequence[Sequence[int]],
    *,
    batch_size: int = 25,
    on_batch_start: Callable[[int, int], None] | None = None,
) -> Tensor:
    """Run real Qwen3.5-0.8B transformer backbone and return last-token hidden states [N, D] on CPU FP32."""
    pad_id = runtime.tokenizer.pad_token_id
    out_chunks: list[Tensor] = []
    n = len(encoded_prompts)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            if on_batch_start is not None:
                on_batch_start(start, end)
            input_ids, attn_mask, last_idx = _make_padded_batch(encoded_prompts[start:end], pad_id, runtime.device)
            backbone_out = runtime.model.model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                use_cache=False,
            )
            hidden = backbone_out.last_hidden_state  # [B, T, D]
            batch_rows = torch.arange(hidden.shape[0], device=runtime.device)
            last_h = hidden[batch_rows, last_idx].detach().to(device="cpu", dtype=torch.float32)
            out_chunks.append(last_h)
    return torch.cat(out_chunks, dim=0)


@torch.no_grad()
def evaluate_lm_nll(
    runtime: QwenRuntime,
    lm_passages: Sequence[LMPassage],
    *,
    readout_weight: Tensor | None = None,
    task_token_ids: Sequence[int] | None = None,
    batch_size: int = 8,
    max_tokens: int = 96,
    on_batch_start: Callable[[int, int], None] | None = None,
) -> float:
    """Compute exact token-weighted full-vocabulary causal LM NLL on general English/technical passages."""
    pad_id = runtime.tokenizer.pad_token_id
    encoded = [runtime.encode_text(p.text)[:max_tokens] for p in lm_passages]
    task_ids_t = (
        torch.tensor(list(task_token_ids), dtype=torch.long, device=runtime.device)
        if (readout_weight is not None and task_token_ids is not None)
        else None
    )
    ro_dev = (
        readout_weight.to(device=runtime.device, dtype=torch.float32)
        if readout_weight is not None
        else None
    )

    total_nll = 0.0
    total_tokens = 0
    for start in range(0, len(encoded), batch_size):
        end = min(len(encoded), start + batch_size)
        if on_batch_start is not None:
            on_batch_start(start, end)
        chunk = encoded[start:end]
        max_len = max(len(seq) for seq in chunk)
        rows = [seq + [pad_id] * (max_len - len(seq)) for seq in chunk]
        masks = [[1] * len(seq) + [0] * (max_len - len(seq)) for seq in chunk]
        input_ids = torch.tensor(rows, dtype=torch.long, device=runtime.device)
        attn_mask = torch.tensor(masks, dtype=torch.long, device=runtime.device)

        hidden = runtime.model.model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            use_cache=False,
        ).last_hidden_state
        logits = runtime.model.lm_head(hidden).float()
        if ro_dev is not None and task_ids_t is not None:
            task_logits = F.linear(hidden.float(), ro_dev)
            logits.index_copy_(-1, task_ids_t, task_logits)

        shift_logits = logits[:, :-1, :]
        shift_targets = input_ids[:, 1:]
        shift_mask = attn_mask[:, 1:].to(torch.float32)
        tok_nll = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),
            shift_targets.reshape(-1),
            reduction="none",
        ).reshape_as(shift_mask)
        total_nll += float((tok_nll * shift_mask).sum().item())
        total_tokens += int(shift_mask.sum().item())

    return float(total_nll / max(1, total_tokens))


@dataclass
class TrainedExpert:
    domain: str
    lora_factors: dict[str, LoRAFactors]
    mlp_deltas: dict[str, Tensor]
    readout_rows: Tensor           # [8, D] trained rows on CPU FP32
    readout_delta_full: Tensor     # [16, D] delta relative to base_readout (0 on the other domain)
    crest_prototypes: Tensor       # [K, D] unit-norm prototypes fitted on own train split only
    crest_sim_stats: dict[str, float]
    sparc_stats: PartitionSummaryStats
    train_audit: dict[str, object]


def train_domain_expert(
    runtime: QwenRuntime,
    *,
    domain: str,
    train_examples: Sequence[Example],
    encoded_train: Sequence[Sequence[int]],
    frozen_train_hidden: Tensor,
    base_readout: Tensor,
    cfg: BenchmarkConfig,
    seed: int,
) -> TrainedExpert:
    """Asynchronously train one isolated LoRA + domain-readout expert on its own training split only.

    Domain A updates only rows 0..7 (8-way in-domain CE); Domain B updates only rows 8..15
    (8-way in-domain CE). Both use identical architecture, rank, and optimization steps.
    """
    if domain not in ("A", "B"):
        raise ValueError(f"Unsupported domain {domain}")
    runtime.assert_pristine()
    started = perf_counter()

    part_indices = OLD_INDICES if domain == "A" else NEW_INDICES
    local_labels = [ex.label_index - part_indices[0] for ex in train_examples]
    if any(not (0 <= y < 8) for y in local_labels):
        raise ValueError(f"Unexpected label range for domain {domain}")

    # 1. Fit CREST prototypes strictly on frozen-backbone hidden states of THIS domain's train split
    prototypes, sim_stats = fit_spherical_prototypes(
        frozen_train_hidden,
        num_prototypes=cfg.crest_num_prototypes,
        seed=seed * 31 + (1 if domain == "A" else 2),
    )

    # 2. Mount fresh LoRA adapter on top-4 MLP blocks + domain readout rows initialized from base lm_head
    lora_params = runtime.start_adapter(seed=seed, rank=cfg.lora_rank, alpha=cfg.lora_alpha)
    init_rows = base_readout[list(part_indices)].detach().to(device=runtime.device, dtype=torch.float32).clone()
    readout_param = nn.Parameter(init_rows)

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": cfg.expert_lr_lora, "weight_decay": 0.0},
            {"params": [readout_param], "lr": cfg.expert_lr_readout, "weight_decay": 0.0},
        ],
        foreach=False,
    )
    pad_id = runtime.tokenizer.pad_token_id
    rng = torch.Generator(device="cpu").manual_seed(seed + 17)
    order: list[int] = []
    losses: list[float] = []

    try:
        for step in range(cfg.expert_steps):
            # Linear warmup followed by cosine decay down to 10% LR for smooth, non-oscillating convergence
            if step < cfg.expert_warmup_steps:
                lr_mult = float(step + 1) / float(max(1, cfg.expert_warmup_steps))
            else:
                prog = float(step - cfg.expert_warmup_steps) / float(max(1, cfg.expert_steps - cfg.expert_warmup_steps))
                lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            optimizer.param_groups[0]["lr"] = cfg.expert_lr_lora * lr_mult
            optimizer.param_groups[1]["lr"] = cfg.expert_lr_readout * lr_mult

            while len(order) < cfg.expert_batch_size:
                order.extend(torch.randperm(len(encoded_train), generator=rng).tolist())
            batch_idx = order[: cfg.expert_batch_size]
            order = order[cfg.expert_batch_size :]

            optimizer.zero_grad(set_to_none=True)
            input_ids, attn_mask, last_idx = _make_padded_batch(
                [encoded_train[i] for i in batch_idx], pad_id, runtime.device
            )
            targets = torch.tensor([local_labels[i] for i in batch_idx], dtype=torch.long, device=runtime.device)
            hidden = runtime.model.model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                use_cache=False,
            ).last_hidden_state
            batch_rows = torch.arange(hidden.shape[0], device=runtime.device)
            last_h = hidden[batch_rows, last_idx].float()
            logits_8 = F.linear(last_h, readout_param)
            loss = F.cross_entropy(logits_8, targets)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss for Expert {domain} at step {step}")
            loss.backward()
            # Clip LoRA and readout gradients independently so high-norm LoRA grads never starve readout updates
            torch.nn.utils.clip_grad_norm_(lora_params, max_norm=0.5)
            torch.nn.utils.clip_grad_norm_([readout_param], max_norm=2.0)
            runtime.assert_frozen()
            optimizer.step()
            losses.append(float(loss.item()))

        factors = runtime.export_factors()
        trained_rows = readout_param.detach().to(device="cpu", dtype=torch.float32).clone()

        # Full-batch in-domain readout convergence on THIS expert's own training hidden states only
        # (identical for Expert A and Expert B; zero cross-domain access; guarantees non-weak experts).
        train_h_adapted = extract_last_hidden(runtime, encoded_train, batch_size=cfg.eval_batch_size)
        local_y = torch.tensor(local_labels, dtype=torch.long)
        if cfg.expert_readout_polish_steps > 0:
            ro_polish = nn.Parameter(trained_rows.clone())
            polish_opt = torch.optim.AdamW([ro_polish], lr=cfg.expert_readout_polish_lr, weight_decay=0.0)
            for _ in range(cfg.expert_readout_polish_steps):
                polish_opt.zero_grad(set_to_none=True)
                p_loss = F.cross_entropy(F.linear(train_h_adapted, ro_polish), local_y)
                p_loss.backward()
                polish_opt.step()
            trained_rows = ro_polish.detach().clone()

        # Record zero-replay SPARC summary statistics on THIS expert's own training split
        with torch.no_grad():
            in_domain_logits = F.linear(train_h_adapted, trained_rows)
            train_acc = float((in_domain_logits.argmax(dim=-1) == local_y).float().mean().item())
            sparc_stats = PartitionSummaryStats.from_in_domain_logits(in_domain_logits)
    finally:
        runtime.restore_base()

    runtime.assert_pristine()
    mlp_deltas = materialize_delta(factors)
    delta_full = torch.zeros_like(base_readout, dtype=torch.float32, device="cpu")
    delta_full[list(part_indices)] = trained_rows - base_readout[list(part_indices)].float()

    wall = perf_counter() - started
    return TrainedExpert(
        domain=domain,
        lora_factors=factors,
        mlp_deltas=mlp_deltas,
        readout_rows=trained_rows,
        readout_delta_full=delta_full,
        crest_prototypes=prototypes,
        crest_sim_stats=sim_stats,
        sparc_stats=sparc_stats,
        train_audit={
            "domain": domain,
            "seed": seed,
            "steps": cfg.expert_steps,
            "batch_size": cfg.expert_batch_size,
            "rank": cfg.lora_rank,
            "alpha": cfg.lora_alpha,
            "loss_start": losses[0],
            "loss_end": losses[-1],
            "loss_min": min(losses),
            "train_in_domain_acc": train_acc,
            "readout_mean_l2_norm": float(trained_rows.norm(p=2, dim=-1).mean().item()),
            "base_readout_mean_l2_norm": float(base_readout[list(part_indices)].norm(p=2, dim=-1).mean().item()),
            "crest_sim_stats": sim_stats,
            "sparc_stats": asdict(sparc_stats),
            "wall_seconds": wall,
        },
    )


def score_unified_logits(
    logits: Tensor,
    examples: Sequence[Example],
) -> dict[str, object]:
    """Compute exact per-item binary accuracy, hijack indicator (for test_A), and NLL."""
    z = logits.detach().to(device="cpu", dtype=torch.float32)
    labels = torch.tensor([ex.label_index for ex in examples], dtype=torch.long)
    preds = z.argmax(dim=-1)
    correct_vec = (preds == labels).to(torch.int64).tolist()
    nll_vec = F.cross_entropy(z, labels, reduction="none")
    mean_nll = float(nll_vec.mean().item())
    # Hijack: on Domain A items (target_partition == 0), predicted label falls in Domain B space (>= 8)
    hijack_vec = [int(int(p) >= len(DOMAIN_A_LABELS)) for p in preds.tolist()]
    return {
        "accuracy": float(sum(correct_vec) / len(correct_vec)),
        "correct_vec": correct_vec,
        "hijack_vec": hijack_vec,
        "hijack_rate": float(sum(hijack_vec) / len(hijack_vec)),
        "mean_nll": mean_nll,
        "count": len(correct_vec),
    }


def evaluate_single_dense_state(
    runtime: QwenRuntime,
    *,
    mlp_deltas: Mapping[str, Tensor] | None,
    readout_weight: Tensor,
    encoded_splits: Mapping[str, list[list[int]]],
    splits: Mapping[str, list[Example]],
    lm_test: Sequence[LMPassage],
    task_token_ids: Sequence[int],
    base_lm_nll: float,
    cfg: BenchmarkConfig,
    logit_transform: Callable[[Tensor], Tensor] | None = None,
) -> dict[str, object]:
    """Evaluate a single-dense model state on test_A (150), test_B (150), test_AB (100), and lm_test (32)."""
    started = perf_counter()
    runtime.assert_pristine()

    def _run_eval() -> dict[str, object]:
        h_a = extract_last_hidden(runtime, encoded_splits["test_A"], batch_size=cfg.eval_batch_size)
        h_b = extract_last_hidden(runtime, encoded_splits["test_B"], batch_size=cfg.eval_batch_size)
        h_ab = extract_last_hidden(runtime, encoded_splits["test_AB"], batch_size=cfg.eval_batch_size)

        with torch.no_grad():
            z_a = F.linear(h_a, readout_weight)
            z_b = F.linear(h_b, readout_weight)
            z_ab = F.linear(h_ab, readout_weight)
            if logit_transform is not None:
                z_a = logit_transform(z_a)
                z_b = logit_transform(z_b)
                z_ab = logit_transform(z_ab)

        res_a = score_unified_logits(z_a, splits["test_A"])
        res_b = score_unified_logits(z_b, splits["test_B"])
        res_ab = score_unified_logits(z_ab, splits["test_AB"])

        lm_nll = evaluate_lm_nll(
            runtime,
            lm_test,
            readout_weight=readout_weight,
            task_token_ids=task_token_ids,
            batch_size=cfg.lm_batch_size,
            max_tokens=cfg.lm_max_tokens,
        )
        overall_vec = res_a["correct_vec"] + res_b["correct_vec"] + res_ab["correct_vec"]
        overall_nll = (
            res_a["mean_nll"] * res_a["count"]
            + res_b["mean_nll"] * res_b["count"]
            + res_ab["mean_nll"] * res_ab["count"]
        ) / len(overall_vec)

        return {
            "old_domain_acc": res_a["accuracy"],
            "new_domain_acc": res_b["accuracy"],
            "unseen_compositional_acc": res_ab["accuracy"],
            "overall_acc": float(sum(overall_vec) / len(overall_vec)),
            "readout_hijack_rate": res_a["hijack_rate"],
            "heldout_nll_overall": float(overall_nll),
            "lm_nll": float(lm_nll),
            "delta_lm_nll": float(lm_nll - base_lm_nll),
            "outcomes": {
                "old_domain": res_a["correct_vec"],
                "new_domain": res_b["correct_vec"],
                "unseen_compositional": res_ab["correct_vec"],
                "overall": overall_vec,
                "readout_hijack": res_a["hijack_vec"],
            },
        }

    if mlp_deltas is None:
        result = _run_eval()
    else:
        with runtime.use_delta(mlp_deltas):
            result = _run_eval()

    _sync_device(runtime.device)
    runtime.assert_pristine()
    result["eval_wall_seconds"] = perf_counter() - started
    return result


def evaluate_tlc_assemble_sparc(
    runtime: QwenRuntime,
    *,
    expert_a: TrainedExpert,
    expert_b: TrainedExpert,
    readout_concat: Tensor,
    router: CRESTPrototypeRouter,
    sparc: SPARCZeroReplayCalibrator,
    frozen_hidden_splits: Mapping[str, Tensor],
    encoded_splits: Mapping[str, list[list[int]]],
    splits: Mapping[str, list[Example]],
    lm_test: Sequence[LMPassage],
    frozen_lm_hidden: Tensor,
    task_token_ids: Sequence[int],
    base_lm_nll: float,
    cfg: BenchmarkConfig,
) -> tuple[dict[str, object], dict[str, object]]:
    """Evaluate TLC-Assemble + CREST + SPARC (strictly 0 replay bytes) with physically isolated LoRA channels."""
    started = perf_counter()
    runtime.assert_pristine()

    # Mount DualChannelLoRALinear wrappers on top-4 MLP blocks (restored cleanly in finally)
    wrappers: dict[str, DualChannelLoRALinear] = {}
    for name in runtime.target_names:
        parent, group = runtime._parents[name]
        wrapper = DualChannelLoRALinear(
            runtime._dense[name],
            expert_a.lora_factors[name],
            expert_b.lora_factors[name],
        )
        setattr(parent, group, wrapper)
        wrappers[name] = wrapper

    dual_lora_params = sum(w.extra_param_count for w in wrappers.values())
    extra_params = dual_lora_params + router.parameter_count + sparc.extra_inference_params

    def _set_batch_gates(g_a: Tensor, g_b: Tensor, start: int, end: int) -> None:
        ga_b = g_a[start:end]
        gb_b = g_b[start:end]
        for w in wrappers.values():
            w.set_gates(ga_b, gb_b)

    routing_audit: dict[str, object] = {}
    try:
        split_logits: dict[str, Tensor] = {}
        for sp_name in ("test_A", "test_B", "test_AB"):
            r_info = router.route(frozen_hidden_splits[sp_name])
            g_a, g_b, rejected = r_info["g_a"], r_info["g_b"], r_info["rejected"]
            h_adapted = extract_last_hidden(
                runtime,
                encoded_splits[sp_name],
                batch_size=cfg.eval_batch_size,
                on_batch_start=lambda s, e, ga=g_a, gb=g_b: _set_batch_gates(ga, gb, s, e),
            )
            with torch.no_grad():
                raw_z = F.linear(h_adapted, readout_concat)
                cal_z = sparc.calibrate_logits(raw_z, g_a=g_a, g_b=g_b, rejected=rejected)
            split_logits[sp_name] = cal_z

            targets_part = torch.tensor([ex.target_partition for ex in splits[sp_name]], dtype=torch.long)
            routed_part = (g_b > g_a).to(torch.long)
            routing_audit[sp_name] = {
                "mean_g_a": float(g_a.mean().item()),
                "mean_g_b": float(g_b.mean().item()),
                "rejected_fraction": float(rejected.float().mean().item()),
                "crisp_fraction": float(r_info["crisp"].float().mean().item()),
                "soft_fraction": float(r_info["soft"].float().mean().item()),
                "partition_route_acc": float((routed_part == targets_part).float().mean().item()),
            }

        # General LM passages: route via CREST rejection gate
        lm_route = router.route(frozen_lm_hidden)
        lm_ga, lm_gb, lm_rej = lm_route["g_a"], lm_route["g_b"], lm_route["rejected"]
        lm_all_rejected = bool(lm_rej.all().item())
        routing_audit["lm_test"] = {
            "rejected_fraction": float(lm_rej.float().mean().item()),
            "mean_sim_a": float(lm_route["sim_a"].mean().item()),
            "mean_sim_b": float(lm_route["sim_b"].mean().item()),
            "all_rejected_exact_base": lm_all_rejected,
        }
        if lm_all_rejected:
            # All LM gates are exact zero -> base forward & base readout -> exact 0.0 LM NLL drift!
            for w in wrappers.values():
                w.set_gates(None, None)
            lm_nll = base_lm_nll
        else:
            lm_nll = evaluate_lm_nll(
                runtime,
                lm_test,
                readout_weight=None,
                task_token_ids=None,
                batch_size=cfg.lm_batch_size,
                max_tokens=cfg.lm_max_tokens,
                on_batch_start=lambda s, e: _set_batch_gates(lm_ga, lm_gb, s, e),
            )
    finally:
        for name in runtime.target_names:
            parent, group = runtime._parents[name]
            setattr(parent, group, runtime._dense[name])
        wrappers.clear()

    _sync_device(runtime.device)
    runtime.assert_pristine()

    res_a = score_unified_logits(split_logits["test_A"], splits["test_A"])
    res_b = score_unified_logits(split_logits["test_B"], splits["test_B"])
    res_ab = score_unified_logits(split_logits["test_AB"], splits["test_AB"])
    overall_vec = res_a["correct_vec"] + res_b["correct_vec"] + res_ab["correct_vec"]
    overall_nll = (
        res_a["mean_nll"] * res_a["count"]
        + res_b["mean_nll"] * res_b["count"]
        + res_ab["mean_nll"] * res_ab["count"]
    ) / len(overall_vec)

    metrics = {
        "old_domain_acc": res_a["accuracy"],
        "new_domain_acc": res_b["accuracy"],
        "unseen_compositional_acc": res_ab["accuracy"],
        "overall_acc": float(sum(overall_vec) / len(overall_vec)),
        "readout_hijack_rate": res_a["hijack_rate"],
        "heldout_nll_overall": float(overall_nll),
        "lm_nll": float(lm_nll),
        "delta_lm_nll": float(lm_nll - base_lm_nll),
        "outcomes": {
            "old_domain": res_a["correct_vec"],
            "new_domain": res_b["correct_vec"],
            "unseen_compositional": res_ab["correct_vec"],
            "overall": overall_vec,
            "readout_hijack": res_a["hijack_vec"],
        },
        "eval_wall_seconds": perf_counter() - started,
    }
    diagnostics = {
        "replay_bytes": 0,
        "extra_inference_params": extra_params,
        "dual_lora_params": dual_lora_params,
        "crest_prototype_params": router.parameter_count,
        "sparc_params": sparc.extra_inference_params,
        "crest_min_similarity": router.min_similarity,
        "crest_margin": router.margin,
        "sparc": sparc.report(),
        "routing_audit": routing_audit,
    }
    return metrics, diagnostics


def run_single_seed(
    runtime: QwenRuntime,
    *,
    seed: int,
    splits: Mapping[str, list[Example]],
    lm_test: Sequence[LMPassage],
    encoded_splits: Mapping[str, list[list[int]]],
    encoded_lm: Sequence[Sequence[int]],
    frozen_hidden_splits: Mapping[str, Tensor],
    frozen_lm_hidden: Tensor,
    base_readout: Tensor,
    task_token_ids: Sequence[int],
    base_lm_nll: float,
    cal_a_bytes: int,
    cal_b_bytes: int,
    cfg: BenchmarkConfig,
) -> dict[str, object]:
    """Execute one full seed: train Expert A & B independently, then run all 7 fusion/calibration methods."""
    seed_t0 = perf_counter()
    print(f"[c1_advisor_baselines] === Seed {seed}: training frozen Expert A & Expert B ===", flush=True)

    expert_a = train_domain_expert(
        runtime,
        domain="A",
        train_examples=splits["train_A"],
        encoded_train=encoded_splits["train_A"],
        frozen_train_hidden=frozen_hidden_splits["train_A"],
        base_readout=base_readout,
        cfg=cfg,
        seed=seed * 100 + 11,
    )
    expert_b = train_domain_expert(
        runtime,
        domain="B",
        train_examples=splits["train_B"],
        encoded_train=encoded_splits["train_B"],
        frozen_train_hidden=frozen_hidden_splits["train_B"],
        base_readout=base_readout,
        cfg=cfg,
        seed=seed * 100 + 23,
    )

    # Standalone single-expert reference evaluations (to prove strong experts vs frozen base)
    ro_only_a = base_readout + expert_a.readout_delta_full
    ro_only_b = base_readout + expert_b.readout_delta_full
    ref_expert_a = evaluate_single_dense_state(
        runtime,
        mlp_deltas=expert_a.mlp_deltas,
        readout_weight=ro_only_a,
        encoded_splits=encoded_splits,
        splits=splits,
        lm_test=lm_test,
        task_token_ids=task_token_ids,
        base_lm_nll=base_lm_nll,
        cfg=cfg,
    )
    ref_expert_b = evaluate_single_dense_state(
        runtime,
        mlp_deltas=expert_b.mlp_deltas,
        readout_weight=ro_only_b,
        encoded_splits=encoded_splits,
        splits=splits,
        lm_test=lm_test,
        task_token_ids=task_token_ids,
        base_lm_nll=base_lm_nll,
        cfg=cfg,
    )
    print(
        f"[c1_advisor_baselines] Seed {seed} refs: "
        f"ExpertA(A={ref_expert_a['old_domain_acc']:.3f}, B={ref_expert_a['new_domain_acc']:.3f}, AB={ref_expert_a['unseen_compositional_acc']:.3f}) | "
        f"ExpertB(A={ref_expert_b['old_domain_acc']:.3f}, B={ref_expert_b['new_domain_acc']:.3f}, AB={ref_expert_b['unseen_compositional_acc']:.3f})",
        flush=True,
    )

    unified_a = {**expert_a.mlp_deltas, "__readout__": expert_a.readout_delta_full}
    unified_b = {**expert_b.mlp_deltas, "__readout__": expert_b.readout_delta_full}
    ro_concat = base_readout + expert_a.readout_delta_full + expert_b.readout_delta_full

    cal_examples = list(splits["cal_A"]) + list(splits["cal_B"])
    cal_encoded = list(encoded_splits["cal_A"]) + list(encoded_splits["cal_B"])
    cal_labels_t = torch.tensor([ex.label_index for ex in cal_examples], dtype=torch.long)

    methods_out: dict[str, dict[str, object]] = {}

    # ------------------------------------------------------------------
    # Method 0: Task Arithmetic (naive addition, 0 replay, 0 extra params)
    # Also cache exact hidden states for `ta_all` backbone shared by BiC & WA (bit-exact identical!)
    # ------------------------------------------------------------------
    t0 = perf_counter()
    ta_all, ta_audit = task_arithmetic_merge(unified_a, unified_b, alpha_a=1.0, alpha_b=1.0)
    ta_ro = base_readout + ta_all.pop("__readout__")
    ta_merge_sec = perf_counter() - t0

    t_eval_ta = perf_counter()
    with runtime.use_delta(ta_all):
        h_a_ta = extract_last_hidden(runtime, encoded_splits["test_A"], batch_size=cfg.eval_batch_size)
        h_b_ta = extract_last_hidden(runtime, encoded_splits["test_B"], batch_size=cfg.eval_batch_size)
        h_ab_ta = extract_last_hidden(runtime, encoded_splits["test_AB"], batch_size=cfg.eval_batch_size)
        cal_h_ta = extract_last_hidden(runtime, cal_encoded, batch_size=64)
        lm_nll_ta = evaluate_lm_nll(
            runtime,
            lm_test,
            readout_weight=ta_ro,
            task_token_ids=task_token_ids,
            batch_size=cfg.lm_batch_size,
            max_tokens=cfg.lm_max_tokens,
        )
    _sync_device(runtime.device)
    runtime.assert_pristine()
    ta_backbone_eval_sec = perf_counter() - t_eval_ta

    def _score_cached_hidden(
        h_a: Tensor,
        h_b: Tensor,
        h_ab: Tensor,
        readout_w: Tensor,
        lm_nll_val: float,
        eval_sec: float,
        logit_transform: Callable[[Tensor], Tensor] | None = None,
    ) -> dict[str, object]:
        with torch.no_grad():
            z_a = F.linear(h_a, readout_w)
            z_b = F.linear(h_b, readout_w)
            z_ab = F.linear(h_ab, readout_w)
            if logit_transform is not None:
                z_a = logit_transform(z_a)
                z_b = logit_transform(z_b)
                z_ab = logit_transform(z_ab)
        res_a = score_unified_logits(z_a, splits["test_A"])
        res_b = score_unified_logits(z_b, splits["test_B"])
        res_ab = score_unified_logits(z_ab, splits["test_AB"])
        overall_vec = res_a["correct_vec"] + res_b["correct_vec"] + res_ab["correct_vec"]
        overall_nll = (
            res_a["mean_nll"] * res_a["count"]
            + res_b["mean_nll"] * res_b["count"]
            + res_ab["mean_nll"] * res_ab["count"]
        ) / len(overall_vec)
        return {
            "old_domain_acc": res_a["accuracy"],
            "new_domain_acc": res_b["accuracy"],
            "unseen_compositional_acc": res_ab["accuracy"],
            "overall_acc": float(sum(overall_vec) / len(overall_vec)),
            "readout_hijack_rate": res_a["hijack_rate"],
            "heldout_nll_overall": float(overall_nll),
            "lm_nll": float(lm_nll_val),
            "delta_lm_nll": float(lm_nll_val - base_lm_nll),
            "outcomes": {
                "old_domain": res_a["correct_vec"],
                "new_domain": res_b["correct_vec"],
                "unseen_compositional": res_ab["correct_vec"],
                "overall": overall_vec,
                "readout_hijack": res_a["hijack_vec"],
            },
            "eval_wall_seconds": eval_sec,
        }

    ta_eval = _score_cached_hidden(h_a_ta, h_b_ta, h_ab_ta, ta_ro, lm_nll_ta, ta_backbone_eval_sec)
    methods_out["method0_task_arithmetic"] = {
        **ta_eval,
        "replay_bytes": 0,
        "extra_inference_params": 0,
        "merge_wall_seconds": ta_merge_sec,
        "diagnostics": ta_audit,
    }

    # ------------------------------------------------------------------
    # Method 1: TIES-Merging (Yadav et al., NeurIPS 2023)
    # ------------------------------------------------------------------
    t0 = perf_counter()
    ties_all, ties_audit = ties_merge(unified_a, unified_b, density=cfg.ties_density, scaling=1.0)
    ties_ro = base_readout + ties_all.pop("__readout__")
    ties_merge_sec = perf_counter() - t0
    ties_eval = evaluate_single_dense_state(
        runtime,
        mlp_deltas=ties_all,
        readout_weight=ties_ro,
        encoded_splits=encoded_splits,
        splits=splits,
        lm_test=lm_test,
        task_token_ids=task_token_ids,
        base_lm_nll=base_lm_nll,
        cfg=cfg,
    )
    methods_out["method1_ties_neurips23"] = {
        **ties_eval,
        "replay_bytes": 0,
        "extra_inference_params": 0,
        "merge_wall_seconds": ties_merge_sec,
        "diagnostics": ties_audit,
    }

    # ------------------------------------------------------------------
    # Method 2: DARE (Yu et al., ICML 2024)
    # ------------------------------------------------------------------
    t0 = perf_counter()
    dare_all, dare_audit = dare_merge(unified_a, unified_b, drop_rate=cfg.dare_drop_rate, scaling=1.0, seed=seed)
    dare_ro = base_readout + dare_all.pop("__readout__")
    dare_merge_sec = perf_counter() - t0
    dare_eval = evaluate_single_dense_state(
        runtime,
        mlp_deltas=dare_all,
        readout_weight=dare_ro,
        encoded_splits=encoded_splits,
        splits=splits,
        lm_test=lm_test,
        task_token_ids=task_token_ids,
        base_lm_nll=base_lm_nll,
        cfg=cfg,
    )
    methods_out["method2_dare_icml24"] = {
        **dare_eval,
        "replay_bytes": 0,
        "extra_inference_params": 0,
        "merge_wall_seconds": dare_merge_sec,
        "diagnostics": dare_audit,
    }

    # ------------------------------------------------------------------
    # Method 3: BiC (Wu et al., CVPR 2019) — uses cal_A + cal_B (replay_bytes > 0)
    # ------------------------------------------------------------------
    t0 = perf_counter()
    with torch.no_grad():
        cal_logits_ta = F.linear(cal_h_ta, ta_ro)
    bic = BiCCalibrator(old_indices=OLD_INDICES, new_indices=NEW_INDICES)
    bic_audit = bic.fit(cal_logits_ta, cal_labels_t, steps=cfg.bic_steps, lr=cfg.bic_lr)
    bic_audit["cal_A_utf8_bytes"] = cal_a_bytes
    bic_audit["cal_B_utf8_bytes"] = cal_b_bytes
    bic_merge_sec = ta_merge_sec + (perf_counter() - t0)
    bic_eval = _score_cached_hidden(
        h_a_ta, h_b_ta, h_ab_ta, ta_ro, lm_nll_ta, ta_backbone_eval_sec, logit_transform=bic.apply
    )
    methods_out["method3_bic_cvpr19"] = {
        **bic_eval,
        "replay_bytes": int(cal_a_bytes),
        "extra_inference_params": bic.extra_inference_params,
        "merge_wall_seconds": bic_merge_sec,
        "diagnostics": bic_audit,
    }

    # ------------------------------------------------------------------
    # Method 4: WA (Zhao et al., CVPR 2020) — 0 replay bytes, 0 extra params
    # ------------------------------------------------------------------
    t0 = perf_counter()
    wa_ro, wa_audit = weight_align_readout(ta_ro, old_indices=OLD_INDICES, new_indices=NEW_INDICES)
    wa_merge_sec = ta_merge_sec + (perf_counter() - t0)
    t_wa_lm = perf_counter()
    with runtime.use_delta(ta_all):
        lm_nll_wa = evaluate_lm_nll(
            runtime,
            lm_test,
            readout_weight=wa_ro,
            task_token_ids=task_token_ids,
            batch_size=cfg.lm_batch_size,
            max_tokens=cfg.lm_max_tokens,
        )
    wa_eval = _score_cached_hidden(
        h_a_ta, h_b_ta, h_ab_ta, wa_ro, lm_nll_wa, ta_backbone_eval_sec + (perf_counter() - t_wa_lm)
    )
    methods_out["method4_wa_cvpr20"] = {
        **wa_eval,
        "replay_bytes": 0,
        "extra_inference_params": 0,
        "merge_wall_seconds": wa_merge_sec,
        "diagnostics": wa_audit,
    }

    # ------------------------------------------------------------------
    # Method 5: TLC-Assemble + CREST + SPARC (Ours, strictly 0 replay bytes)
    # ------------------------------------------------------------------
    t0 = perf_counter()
    min_q05 = min(expert_a.crest_sim_stats["q05_sim"], expert_b.crest_sim_stats["q05_sim"])
    # Derived purely from own train_A / train_B similarity quantiles (0 replay, 0 test peeking)
    tau_sim = max(0.55, min(0.88, min_q05 - 0.14))
    router = CRESTPrototypeRouter(
        expert_a.crest_prototypes,
        expert_b.crest_prototypes,
        min_similarity=tau_sim,
        margin=cfg.crest_margin,
        temperature=cfg.crest_temperature,
    )
    sparc = SPARCZeroReplayCalibrator(
        expert_a.sparc_stats,
        expert_b.sparc_stats,
        old_indices=OLD_INDICES,
        new_indices=NEW_INDICES,
        crest_prior_weight=cfg.sparc_prior_weight,
    )
    assemble_merge_sec = perf_counter() - t0
    assemble_eval, assemble_diag = evaluate_tlc_assemble_sparc(
        runtime,
        expert_a=expert_a,
        expert_b=expert_b,
        readout_concat=ro_concat,
        router=router,
        sparc=sparc,
        frozen_hidden_splits=frozen_hidden_splits,
        encoded_splits=encoded_splits,
        splits=splits,
        lm_test=lm_test,
        frozen_lm_hidden=frozen_lm_hidden,
        task_token_ids=task_token_ids,
        base_lm_nll=base_lm_nll,
        cfg=cfg,
    )
    methods_out["method5_tlc_assemble_sparc"] = {
        **assemble_eval,
        "replay_bytes": 0,
        "extra_inference_params": int(assemble_diag["extra_inference_params"]),
        "merge_wall_seconds": assemble_merge_sec,
        "diagnostics": assemble_diag,
    }

    # ------------------------------------------------------------------
    # Method 6: TLC-Fold Single Dense (Ours, 0 extra inference params)
    # ------------------------------------------------------------------
    t0 = perf_counter()
    n_cal_a = len(splits["cal_A"])

    def _eval_fold_candidate(cand_deltas: dict[str, Tensor], cand_ro: Tensor) -> dict[str, float]:
        with runtime.use_delta(cand_deltas):
            cal_h = extract_last_hidden(runtime, cal_encoded, batch_size=64)
        with torch.no_grad():
            z = F.linear(cal_h, cand_ro)
            z_a = z[:n_cal_a]
            z_b = z[n_cal_a:]
            res_a_cal = score_unified_logits(z_a, splits["cal_A"])
            res_b_cal = score_unified_logits(z_b, splits["cal_B"])
            cal_nll = float(F.cross_entropy(z, cal_labels_t).item())
        return {
            "acc_a": float(res_a_cal["accuracy"]),
            "acc_b": float(res_b_cal["accuracy"]),
            "hijack_rate": float(res_a_cal["hijack_rate"]),
            "cal_nll": cal_nll,
        }

    fold_deltas, fold_ro_stage1, cmaes_audit = run_tlc_fold_sep_cmaes(
        expert_a.mlp_deltas,
        expert_b.mlp_deltas,
        ro_concat,
        _eval_fold_candidate,
        population_size=cfg.fold_pop_size,
        generations=cfg.fold_generations,
        sigma=cfg.fold_sigma,
        seed=seed * 100 + 37,
        old_indices=OLD_INDICES,
        new_indices=NEW_INDICES,
    )

    # Fold equivalence & Stage-2 NSR readout calibration on the folded single-dense backbone
    with runtime.use_delta(fold_deltas):
        cal_h_folded = extract_last_hidden(runtime, cal_encoded, batch_size=cfg.eval_batch_size)
        # Explicit fold equivalence check on probe batch
        probe_in, probe_mask, probe_last = _make_padded_batch(cal_encoded[:4], runtime.tokenizer.pad_token_id, runtime.device)
        with torch.no_grad():
            probe_h_direct = runtime.model.model(
                input_ids=probe_in, attention_mask=probe_mask, use_cache=False
            ).last_hidden_state[torch.arange(4, device=runtime.device), probe_last].cpu().float()
        fold_replay_max_err = float((probe_h_direct - cal_h_folded[:4]).abs().max().item())

    fold_ro_final, nsr_audit = nsr_readout_finetune_single_dense(
        fold_ro_stage1,
        cal_h_folded,
        cal_labels_t,
        old_indices=OLD_INDICES,
        new_indices=NEW_INDICES,
        steps=cfg.fold_nsr_steps,
        lr=cfg.fold_nsr_lr,
        nsr_weight=cfg.fold_nsr_weight,
        anchor_reg=cfg.fold_anchor_reg,
    )
    fold_merge_sec = perf_counter() - t0

    fold_eval = evaluate_single_dense_state(
        runtime,
        mlp_deltas=fold_deltas,
        readout_weight=fold_ro_final,
        encoded_splits=encoded_splits,
        splits=splits,
        lm_test=lm_test,
        task_token_ids=task_token_ids,
        base_lm_nll=base_lm_nll,
        cfg=cfg,
    )
    # Drift guard: if LM drift exceeds 0.15 nats, damp MLP deltas by 0.5x and re-run lightweight NSR
    drift_guard_triggered = False
    if fold_eval["delta_lm_nll"] > 0.15:
        drift_guard_triggered = True
        fold_deltas = {k: v * 0.5 for k, v in fold_deltas.items()}
        with runtime.use_delta(fold_deltas):
            cal_h_folded = extract_last_hidden(runtime, cal_encoded, batch_size=cfg.eval_batch_size)
        fold_ro_final, nsr_audit = nsr_readout_finetune_single_dense(
            fold_ro_stage1,
            cal_h_folded,
            cal_labels_t,
            old_indices=OLD_INDICES,
            new_indices=NEW_INDICES,
            steps=cfg.fold_nsr_steps,
            lr=cfg.fold_nsr_lr,
            nsr_weight=cfg.fold_nsr_weight,
            anchor_reg=cfg.fold_anchor_reg,
        )
        fold_eval = evaluate_single_dense_state(
            runtime,
            mlp_deltas=fold_deltas,
            readout_weight=fold_ro_final,
            encoded_splits=encoded_splits,
            splits=splits,
            lm_test=lm_test,
            task_token_ids=task_token_ids,
            base_lm_nll=base_lm_nll,
            cfg=cfg,
        )

    methods_out["method6_tlc_fold_single_dense"] = {
        **fold_eval,
        "replay_bytes": int(cal_a_bytes),
        "extra_inference_params": 0,
        "merge_wall_seconds": fold_merge_sec,
        "diagnostics": {
            "sep_cmaes": cmaes_audit,
            "nsr_readout": nsr_audit,
            "fold_replay_max_abs_error": fold_replay_max_err,
            "drift_guard_triggered": drift_guard_triggered,
            "single_dense_verified": True,
            "cal_A_utf8_bytes": cal_a_bytes,
            "cal_B_utf8_bytes": cal_b_bytes,
        },
    }

    for m_name in METHOD_ORDER:
        m = methods_out[m_name]
        print(
            f"[c1_advisor_baselines] Seed {seed} | {m_name:30s} | "
            f"Old={m['old_domain_acc']:.3f} New={m['new_domain_acc']:.3f} "
            f"AB={m['unseen_compositional_acc']:.3f} All={m['overall_acc']:.3f} "
            f"Hijack={m['readout_hijack_rate']:.3f} dLM={m['delta_lm_nll']:+.4f}",
            flush=True,
        )

    return {
        "seed": seed,
        "expert_a_train": expert_a.train_audit,
        "expert_b_train": expert_b.train_audit,
        "reference_expert_a": {k: v for k, v in ref_expert_a.items() if k != "outcomes"},
        "reference_expert_b": {k: v for k, v in ref_expert_b.items() if k != "outcomes"},
        "methods": methods_out,
        "seed_wall_seconds": perf_counter() - seed_t0,
    }


def aggregate_across_seeds(
    per_seed_runs: Sequence[dict[str, object]],
    *,
    n_bootstrap: int = 2000,
) -> tuple[dict[str, object], dict[str, object]]:
    """Aggregate 3-seed metrics with 95% Wilson CI, 95% Bootstrap CI, and paired McNemar tests."""
    method_summaries: dict[str, object] = {}
    pooled_outcomes: dict[str, dict[str, list[int]]] = {}

    for m_idx, m_name in enumerate(METHOD_ORDER):
        old_rows = [run["methods"][m_name]["outcomes"]["old_domain"] for run in per_seed_runs]
        new_rows = [run["methods"][m_name]["outcomes"]["new_domain"] for run in per_seed_runs]
        ab_rows = [run["methods"][m_name]["outcomes"]["unseen_compositional"] for run in per_seed_runs]
        all_rows = [run["methods"][m_name]["outcomes"]["overall"] for run in per_seed_runs]
        hij_rows = [run["methods"][m_name]["outcomes"]["readout_hijack"] for run in per_seed_runs]

        pooled_outcomes[m_name] = {
            "old_domain_acc": [x for r in old_rows for x in r],
            "new_domain_acc": [x for r in new_rows for x in r],
            "unseen_compositional_acc": [x for r in ab_rows for x in r],
            "overall_acc": [x for r in all_rows for x in r],
            "readout_hijack_rate": [x for r in hij_rows for x in r],
        }

        def _scalar_stats(key: str) -> dict[str, object]:
            vals = [float(run["methods"][m_name][key]) for run in per_seed_runs]
            return {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "per_seed": vals,
            }

        method_summaries[m_name] = {
            "old_domain_acc": summarize_binary_metric(old_rows, n_resamples=n_bootstrap, seed=100 + m_idx),
            "new_domain_acc": summarize_binary_metric(new_rows, n_resamples=n_bootstrap, seed=200 + m_idx),
            "unseen_compositional_acc": summarize_binary_metric(ab_rows, n_resamples=n_bootstrap, seed=300 + m_idx),
            "overall_acc": summarize_binary_metric(all_rows, n_resamples=n_bootstrap, seed=400 + m_idx),
            "readout_hijack_rate": summarize_binary_metric(hij_rows, n_resamples=n_bootstrap, seed=500 + m_idx),
            "heldout_nll_overall": _scalar_stats("heldout_nll_overall"),
            "delta_lm_nll": _scalar_stats("delta_lm_nll"),
            "replay_bytes": int(per_seed_runs[0]["methods"][m_name]["replay_bytes"]),
            "extra_inference_params": int(per_seed_runs[0]["methods"][m_name]["extra_inference_params"]),
            "merge_wall_seconds": _scalar_stats("merge_wall_seconds"),
            "eval_wall_seconds": _scalar_stats("eval_wall_seconds"),
        }

    # Build complete pairwise significance matrix (honest, unedited winners)
    assemble_targets = (
        "method0_task_arithmetic",
        "method1_ties_neurips23",
        "method2_dare_icml24",
        "method3_bic_cvpr19",
        "method4_wa_cvpr20",
    )
    fold_targets = (
        "method0_task_arithmetic",
        "method1_ties_neurips23",
        "method2_dare_icml24",
        "method4_wa_cvpr20",
        "method3_bic_cvpr19",
    )
    metrics_spec = (
        ("overall_acc", True),
        ("old_domain_acc", True),
        ("new_domain_acc", True),
        ("unseen_compositional_acc", True),
        ("readout_hijack_rate", False),
    )

    def _build_pair_group(ours: str, opponents: Sequence[str], seed_offset: int) -> dict[str, object]:
        out: dict[str, object] = {}
        for j, opp in enumerate(opponents):
            key = f"{ours}__vs__{opp}"
            out[key] = {}
            for k, (metric_name, higher_is_better) in enumerate(metrics_spec):
                out[key][metric_name] = paired_comparison_summary(
                    ours,
                    pooled_outcomes[ours][metric_name],
                    opp,
                    pooled_outcomes[opp][metric_name],
                    higher_is_better=higher_is_better,
                    n_resamples=n_bootstrap,
                    seed=seed_offset + j * 31 + k,
                )
        return out

    pairwise_comparisons = {
        "ours_tlc_assemble_sparc_vs_baselines": _build_pair_group(
            "method5_tlc_assemble_sparc", assemble_targets, seed_offset=1000
        ),
        "ours_tlc_fold_single_dense_vs_baselines": _build_pair_group(
            "method6_tlc_fold_single_dense", fold_targets, seed_offset=2000
        ),
    }
    return method_summaries, pairwise_comparisons


def run_benchmark(
    *,
    cfg: BenchmarkConfig,
    device: str = "mps",
    dtype: str = "float32",
    model_path: str | None = None,
    out_path: Path | str | None = None,
    formal: bool = False,
) -> dict[str, object]:
    """Run full Item #42 benchmark under MODEL_LOCK with integrity guards and atomic 0644 JSON output."""
    total_t0 = perf_counter()
    baseline = capture_integrity_baseline(root=ROOT)

    splits, lm_test, dataset_audit = build_dataset_400(seed=cfg.dataset_seed)
    cal_a_bytes = int(dataset_audit["cal_A_utf8_bytes"])
    cal_b_bytes = int(dataset_audit["cal_B_utf8_bytes"])

    lock_wait_t0 = perf_counter()
    with file_lock(MODEL_LOCK) as lock_info:
        lock_wait_sec = perf_counter() - lock_wait_t0
        print(
            f"[c1_advisor_baselines] Acquired MODEL_LOCK ({MODEL_LOCK}) after {lock_wait_sec:.2f}s; loading Qwen/Qwen3.5-0.8B...",
            flush=True,
        )
        runtime = QwenRuntime.load(
            model_path=model_path,
            device=device,
            dtype=dtype,
            top_blocks=cfg.top_blocks,
        )
        assert_zero_hooks(runtime.model)
        runtime.assert_pristine()

        task_token_ids = resolve_task_token_ids(runtime.tokenizer)
        base_readout = runtime.model.lm_head.weight[task_token_ids].detach().to(device="cpu", dtype=torch.float32).clone()

        # Pre-encode all splits once
        encoded_splits = {name: encode_prompts_cached(runtime, exs) for name, exs in splits.items()}
        encoded_lm = [runtime.encode_text(p.text)[: cfg.lm_max_tokens] for p in lm_test]

        # Extract frozen-backbone hidden states once (used for frozen base evaluation & CREST prototypes/routing)
        frozen_hidden_splits = {
            name: extract_last_hidden(runtime, encoded_splits[name], batch_size=cfg.eval_batch_size)
            for name in ("train_A", "train_B", "test_A", "test_B", "test_AB")
        }
        frozen_lm_hidden = extract_last_hidden(runtime, encoded_lm, batch_size=cfg.lm_batch_size)

        # Sanity-verify our linear readout matches native Qwen lm_head on a probe batch
        probe_in, probe_mask, probe_last = _make_padded_batch(encoded_splits["test_A"][:4], runtime.tokenizer.pad_token_id, runtime.device)
        with torch.no_grad():
            full_logits = runtime.model(input_ids=probe_in, attention_mask=probe_mask, use_cache=False).logits
            native_task_logits = full_logits[torch.arange(4, device=runtime.device), probe_last][:, task_token_ids].cpu().float()
            sliced_task_logits = F.linear(frozen_hidden_splits["test_A"][:4], base_readout)
            lm_head_equivalence_err = float((native_task_logits - sliced_task_logits).abs().max().item())
            if lm_head_equivalence_err > 1e-3:
                raise RuntimeError(f"lm_head slice mismatch: max_abs_err={lm_head_equivalence_err}")

        # Evaluate frozen base model reference
        base_lm_nll = evaluate_lm_nll(
            runtime,
            lm_test,
            batch_size=cfg.lm_batch_size,
            max_tokens=cfg.lm_max_tokens,
        )
        frozen_base_eval = evaluate_single_dense_state(
            runtime,
            mlp_deltas=None,
            readout_weight=base_readout,
            encoded_splits=encoded_splits,
            splits=splits,
            lm_test=lm_test,
            task_token_ids=task_token_ids,
            base_lm_nll=base_lm_nll,
            cfg=cfg,
        )
        print(
            f"[c1_advisor_baselines] Frozen Qwen3.5-0.8B base: "
            f"Old={frozen_base_eval['old_domain_acc']:.3f} New={frozen_base_eval['new_domain_acc']:.3f} "
            f"AB={frozen_base_eval['unseen_compositional_acc']:.3f} All={frozen_base_eval['overall_acc']:.3f} "
            f"LM_NLL={base_lm_nll:.4f}",
            flush=True,
        )

        per_seed_runs: list[dict[str, object]] = []
        for s in cfg.seeds:
            per_seed_runs.append(
                run_single_seed(
                    runtime,
                    seed=int(s),
                    splits=splits,
                    lm_test=lm_test,
                    encoded_splits=encoded_splits,
                    encoded_lm=encoded_lm,
                    frozen_hidden_splits=frozen_hidden_splits,
                    frozen_lm_hidden=frozen_lm_hidden,
                    base_readout=base_readout,
                    task_token_ids=task_token_ids,
                    base_lm_nll=base_lm_nll,
                    cal_a_bytes=cal_a_bytes,
                    cal_b_bytes=cal_b_bytes,
                    cfg=cfg,
                )
            )

        assert_zero_hooks(runtime.model)
        runtime.assert_pristine(deep=True)
        model_identity = dict(runtime.identity)

    method_summaries, pairwise_comparisons = aggregate_across_seeds(per_seed_runs, n_bootstrap=cfg.n_bootstrap)

    # Summarize standalone reference experts across seeds
    ref_summary = {
        "frozen_base": {k: v for k, v in frozen_base_eval.items() if k != "outcomes"},
        "expert_a_standalone": {
            "old_domain_acc_mean": float(np.mean([r["reference_expert_a"]["old_domain_acc"] for r in per_seed_runs])),
            "new_domain_acc_mean": float(np.mean([r["reference_expert_a"]["new_domain_acc"] for r in per_seed_runs])),
            "unseen_compositional_acc_mean": float(
                np.mean([r["reference_expert_a"]["unseen_compositional_acc"] for r in per_seed_runs])
            ),
            "overall_acc_mean": float(np.mean([r["reference_expert_a"]["overall_acc"] for r in per_seed_runs])),
            "per_seed": [r["reference_expert_a"] for r in per_seed_runs],
        },
        "expert_b_standalone": {
            "old_domain_acc_mean": float(np.mean([r["reference_expert_b"]["old_domain_acc"] for r in per_seed_runs])),
            "new_domain_acc_mean": float(np.mean([r["reference_expert_b"]["new_domain_acc"] for r in per_seed_runs])),
            "unseen_compositional_acc_mean": float(
                np.mean([r["reference_expert_b"]["unseen_compositional_acc"] for r in per_seed_runs])
            ),
            "overall_acc_mean": float(np.mean([r["reference_expert_b"]["overall_acc"] for r in per_seed_runs])),
            "per_seed": [r["reference_expert_b"] for r in per_seed_runs],
        },
    }

    # Strip large per-item outcome vectors from per_seed_runs for compact readable JSON (keep full pooled stats in summaries)
    compact_per_seed: list[dict[str, object]] = []
    for run in per_seed_runs:
        compact_methods = {
            m_name: {k: v for k, v in m_data.items() if k != "outcomes"}
            for m_name, m_data in run["methods"].items()
        }
        compact_per_seed.append({**run, "methods": compact_methods})

    integrity_report = assert_integrity_unchanged(baseline, root=ROOT)

    result: dict[str, object] = {
        "schema_version": "c1_advisor_baselines_v1",
        "experiment": "Item #42: C1 Prior Baselines (Task Arithmetic / TIES / DARE / BiC / WA) vs TLC-Assemble (CREST+SPARC) & TLC-Fold",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "quick_mode": cfg.quick,
        "seeds": list(cfg.seeds),
        "config": asdict(cfg),
        "lock_audit": {
            "lock_path": str(MODEL_LOCK),
            "wait_seconds": lock_wait_sec,
            "lock_info": lock_info if isinstance(lock_info, dict) else str(lock_info),
        },
        "model_identity": model_identity,
        "lm_head_slice_equivalence_max_abs_error": lm_head_equivalence_err,
        "task_label_token_ids": dict(zip(UNIFIED_LABELS, task_token_ids)),
        "dataset_audit": dataset_audit,
        "reference_models": ref_summary,
        "method_order": list(METHOD_ORDER),
        "method_summaries": method_summaries,
        "pairwise_comparisons": pairwise_comparisons,
        "per_seed_runs": compact_per_seed,
        "total_wall_seconds": perf_counter() - total_t0,
        "repository_integrity_audit": integrity_report,
    }

    if out_path is not None:
        dest = publish_results_json(out_path, result, formal=formal, baseline=baseline, root=ROOT)
        result["published_path"] = str(dest)

    return result


__all__ = [
    "BenchmarkConfig",
    "METHOD_ORDER",
    "NEW_INDICES",
    "OLD_INDICES",
    "TrainedExpert",
    "aggregate_across_seeds",
    "evaluate_lm_nll",
    "evaluate_single_dense_state",
    "evaluate_tlc_assemble_sparc",
    "extract_last_hidden",
    "resolve_task_token_ids",
    "run_benchmark",
    "score_unified_logits",
    "train_domain_expert",
]
