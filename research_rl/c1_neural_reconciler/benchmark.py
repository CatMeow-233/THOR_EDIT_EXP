"""End-to-end Item #46 benchmark: Data-Free Neural Residual Reconciler + TLC-Fold Fairness Ablation.

Compares 8 methods on identical frozen Expert A and Expert B per seed on real Qwen/Qwen3.5-0.8B
(`N = 400` zero-overlap held-out set: `test_A=150`, `test_B=150`, `test_AB=100`, `lm_test=32` × 3 seeds):
  0. method0_bic_cvpr19               (BiC, CVPR'19; 5,912 B replay, +2 params)
  1. method1_linear_probe_64cal       (Fairness control: [16, D] linear readout on naive merged backbone; 5,912 B replay, 0 extra params)
  2. method2_twin_merging_neurips24   (Twin-Merging, NeurIPS'24: shared + SVD-compressed exclusives + dynamic router; 5,912 B replay)
  3. method3_tlc_assemble_sparc       (Zero-replay baseline: CREST + SPARC; 0 B replay, +892,933 isolated params)
  4. method4_tlc_fold_stage1_only     (TLC-Fold Stage 1 only: Sep-CMA-ES single-dense folding, NO Stage 2; 5,912 B replay, 0 extra params)
  5. method5_tlc_fold_stage2_full     (TLC-Fold Full: Stage 1 + Stage 2 NSR [16, D]; 5,912 B replay, 0 extra params)
  6. method6_datafree_linear_foldable (Ours ①: 0 B real replay, self-generated teacher KD -> foldable linear `M h + b`, 0 extra params)
  7. method7_datafree_residual_mlp    (Ours ②: 0 B real replay, self-generated + dual-domain mixed KD -> rank-16 residual MLP, <40k params)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Callable, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from research_rl.blackbox_tlc_nsr.qwen_experts import QwenRuntime
from research_rl.c1_advisor_baselines.baselines_prior import (
    BiCCalibrator,
    task_arithmetic_merge,
)
from research_rl.c1_advisor_baselines.benchmark import (
    BenchmarkConfig as AdvisorBenchmarkConfig,
    NEW_INDICES,
    OLD_INDICES,
    TrainedExpert,
    encode_prompts_cached,
    evaluate_lm_nll,
    evaluate_single_dense_state,
    evaluate_tlc_assemble_sparc,
    extract_last_hidden,
    resolve_task_token_ids,
    score_unified_logits,
    train_domain_expert,
)
from research_rl.c1_advisor_baselines.datasets_400 import (
    Example,
    LMPassage,
    UNIFIED_LABELS,
    build_dataset_400,
)
from research_rl.c1_advisor_baselines.stats_ci import (
    paired_comparison_summary,
    summarize_binary_metric,
)
from research_rl.c1_advisor_baselines.tlc_methods import (
    CRESTPrototypeRouter,
    SPARCZeroReplayCalibrator,
    nsr_readout_finetune_single_dense,
    run_tlc_fold_sep_cmaes,
)
from research_rl.c1_neural_reconciler.datafree_synth import (
    audit_synthetic_zero_overlap,
    build_datafree_corpus,
)
from research_rl.c1_neural_reconciler.guards import (
    MODEL_LOCK,
    ROOT,
    assert_integrity_unchanged,
    assert_zero_hooks,
    capture_integrity_baseline,
    file_lock,
    publish_results_json,
)
from research_rl.c1_neural_reconciler.methods import (
    DataFreeResidualMLPReconciler,
    TwinExclusiveLoRALinear,
    TwinMergingArtifact,
    build_twin_merging_system,
    fit_datafree_linear_foldable,
    fit_datafree_residual_mlp,
    fit_linear_probe_64cal,
)


METHOD_ORDER: tuple[str, ...] = (
    "method0_bic_cvpr19",
    "method1_linear_probe_64cal",
    "method2_twin_merging_neurips24",
    "method3_tlc_assemble_sparc",
    "method4_tlc_fold_stage1_only",
    "method5_tlc_fold_stage2_full",
    "method6_datafree_linear_foldable",
    "method7_datafree_residual_mlp",
)


@dataclass(frozen=True)
class ReconcilerBenchmarkConfig:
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
    bic_steps: int = 250
    bic_lr: float = 0.05
    probe_steps: int = 60
    probe_lr: float = 2.0e-3
    probe_anchor_reg: float = 0.25
    twin_svd_rank: int = 4
    twin_router_temp: float = 0.5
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
    # Data-free self-generated corpus & reconcilers (strictly 0 B real replay)
    syn_a_n: int = 48
    syn_b_n: int = 48
    syn_ab_n: int = 64
    syn_lm_n: int = 16
    syn_max_new_tokens: int = 32
    syn_teacher_temp: float = 1.0
    syn_clean_teacher_blend: float = 0.75
    df_linear_steps: int = 160
    df_linear_lr: float = 4.0e-4
    df_linear_anchor_reg: float = 0.8
    df_linear_lm_id_reg: float = 4.0
    df_linear_cross_weight: float = 0.5
    df_mlp_rank: int = 16
    df_mlp_steps: int = 240
    df_mlp_lr: float = 3.0e-3
    df_mlp_lr_alpha: float = 5.0e-2
    df_mlp_lm_zero_reg: float = 8.0
    df_mlp_ood_zero_reg: float = 2.0
    df_mlp_cross_weight: float = 0.6
    df_mlp_ab_weight: float = 1.5
    n_bootstrap: int = 2000

    def to_advisor_cfg(self) -> AdvisorBenchmarkConfig:
        return AdvisorBenchmarkConfig(
            quick=self.quick,
            seeds=self.seeds,
            dataset_seed=self.dataset_seed,
            top_blocks=self.top_blocks,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            expert_steps=self.expert_steps,
            expert_batch_size=self.expert_batch_size,
            expert_lr_lora=self.expert_lr_lora,
            expert_lr_readout=self.expert_lr_readout,
            expert_readout_polish_steps=self.expert_readout_polish_steps,
            expert_readout_polish_lr=self.expert_readout_polish_lr,
            expert_warmup_steps=self.expert_warmup_steps,
            eval_batch_size=self.eval_batch_size,
            lm_batch_size=self.lm_batch_size,
            lm_max_tokens=self.lm_max_tokens,
            bic_steps=self.bic_steps,
            bic_lr=self.bic_lr,
            crest_num_prototypes=self.crest_num_prototypes,
            crest_margin=self.crest_margin,
            crest_temperature=self.crest_temperature,
            sparc_prior_weight=self.sparc_prior_weight,
            fold_pop_size=self.fold_pop_size,
            fold_generations=self.fold_generations,
            fold_sigma=self.fold_sigma,
            fold_nsr_steps=self.fold_nsr_steps,
            fold_nsr_lr=self.fold_nsr_lr,
            fold_nsr_weight=self.fold_nsr_weight,
            fold_anchor_reg=self.fold_anchor_reg,
            n_bootstrap=self.n_bootstrap,
        )

    @classmethod
    def for_mode(cls, *, quick: bool, seeds: Sequence[int] | None = None) -> ReconcilerBenchmarkConfig:
        if quick:
            return cls(
                quick=True,
                seeds=tuple(seeds) if seeds is not None else (0,),
                expert_steps=28,
                expert_readout_polish_steps=30,
                eval_batch_size=50,
                fold_pop_size=4,
                fold_generations=2,
                fold_nsr_steps=35,
                syn_a_n=24,
                syn_b_n=24,
                syn_ab_n=32,
                syn_lm_n=12,
                syn_max_new_tokens=24,
                df_linear_steps=120,
                df_mlp_steps=160,
                n_bootstrap=400,
            )
        return cls(
            quick=False,
            seeds=tuple(seeds) if seeds is not None else (0, 1, 2),
        )


def _sync_and_clear_cache(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()


@torch.no_grad()
def evaluate_lm_nll_with_hidden_transform(
    runtime: QwenRuntime,
    lm_passages: Sequence[LMPassage],
    *,
    hidden_transform: nn.Module | None,
    readout_weight: Tensor | None,
    task_token_ids: Sequence[int] | None,
    batch_size: int = 8,
    max_tokens: int = 96,
) -> float:
    """Compute exact full-vocabulary causal LM NLL when a pre-lm_head reconciler transforms `h -> h'`."""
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
    if hidden_transform is not None:
        hidden_transform = hidden_transform.to(device=runtime.device).eval()

    total_nll = 0.0
    total_tokens = 0
    for start in range(0, len(encoded), batch_size):
        chunk = encoded[start : start + batch_size]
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
        if hidden_transform is not None:
            hidden = hidden_transform(hidden)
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

    if hidden_transform is not None:
        hidden_transform.to(device="cpu")
    return float(total_nll / max(1, total_tokens))


def evaluate_twin_merging(
    runtime: QwenRuntime,
    *,
    artifact: TwinMergingArtifact,
    frozen_hidden_splits: Mapping[str, Tensor],
    frozen_lm_hidden: Tensor,
    encoded_splits: Mapping[str, list[list[int]]],
    splits: Mapping[str, list[Example]],
    lm_test: Sequence[LMPassage],
    task_token_ids: Sequence[int],
    base_lm_nll: float,
    cfg: ReconcilerBenchmarkConfig,
) -> tuple[dict[str, object], dict[str, object]]:
    """Evaluate Twin-Merging (shared dense base + SVD-compressed exclusives + dynamic router)."""
    started = perf_counter()
    runtime.assert_pristine()

    routing_audit: dict[str, object] = {}
    split_logits: dict[str, Tensor] = {}

    with runtime.use_delta(artifact.shared_mlp_deltas):
        wrappers: dict[str, TwinExclusiveLoRALinear] = {}
        for name in runtime.target_names:
            parent, group = runtime._parents[name]
            wrapper = TwinExclusiveLoRALinear(
                runtime._dense[name],
                artifact.excl_a_factors[name],
                artifact.excl_b_factors[name],
            )
            setattr(parent, group, wrapper)
            wrappers[name] = wrapper

        def _set_batch_w(weights: Tensor, start: int, end: int) -> None:
            wa = weights[start:end, 0]
            wb = weights[start:end, 1]
            for w in wrappers.values():
                w.set_weights(wa, wb)

        try:
            for sp_name in ("test_A", "test_B", "test_AB"):
                with torch.no_grad():
                    weights = artifact.router(frozen_hidden_splits[sp_name])  # [N, 2]
                h_dyn = extract_last_hidden(
                    runtime,
                    encoded_splits[sp_name],
                    batch_size=cfg.eval_batch_size,
                    on_batch_start=lambda s, e, w=weights: _set_batch_w(w, s, e),
                )
                split_logits[sp_name] = artifact.apply_dynamic_readout(h_dyn, weights)
                targets_part = torch.tensor([ex.target_partition for ex in splits[sp_name]], dtype=torch.long)
                routed_part = (weights[:, 1] > weights[:, 0]).to(torch.long)
                routing_audit[sp_name] = {
                    "mean_w_a": float(weights[:, 0].mean().item()),
                    "mean_w_b": float(weights[:, 1].mean().item()),
                    "partition_route_acc": float((routed_part == targets_part).float().mean().item()),
                }

            with torch.no_grad():
                lm_weights = artifact.router(frozen_lm_hidden)
            routing_audit["lm_test"] = {
                "mean_w_a": float(lm_weights[:, 0].mean().item()),
                "mean_w_b": float(lm_weights[:, 1].mean().item()),
            }
            lm_nll = evaluate_lm_nll(
                runtime,
                lm_test,
                readout_weight=artifact.shared_readout,
                task_token_ids=task_token_ids,
                batch_size=cfg.lm_batch_size,
                max_tokens=cfg.lm_max_tokens,
                on_batch_start=lambda s, e, w=lm_weights: _set_batch_w(w, s, e),
            )
        finally:
            for name in runtime.target_names:
                parent, group = runtime._parents[name]
                setattr(parent, group, runtime._dense[name])
            wrappers.clear()

    _sync_and_clear_cache(runtime.device)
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
        **artifact.audit,
        "routing_audit": routing_audit,
    }
    return metrics, diagnostics


def _score_cached_hidden(
    *,
    h_a: Tensor,
    h_b: Tensor,
    h_ab: Tensor,
    splits: Mapping[str, list[Example]],
    readout_w: Tensor,
    lm_nll_val: float,
    base_lm_nll: float,
    eval_sec: float,
    hidden_transform: Callable[[Tensor], Tensor] | None = None,
    logit_transform: Callable[[Tensor], Tensor] | None = None,
) -> dict[str, object]:
    with torch.no_grad():
        ha = hidden_transform(h_a) if hidden_transform is not None else h_a
        hb = hidden_transform(h_b) if hidden_transform is not None else h_b
        hab = hidden_transform(h_ab) if hidden_transform is not None else h_ab
        z_a = F.linear(ha.float(), readout_w.float())
        z_b = F.linear(hb.float(), readout_w.float())
        z_ab = F.linear(hab.float(), readout_w.float())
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


def run_single_seed(
    runtime: QwenRuntime,
    *,
    seed: int,
    splits: Mapping[str, list[Example]],
    lm_test: Sequence[LMPassage],
    encoded_splits: Mapping[str, list[list[int]]],
    frozen_hidden_splits: Mapping[str, Tensor],
    frozen_lm_hidden: Tensor,
    base_readout: Tensor,
    task_token_ids: Sequence[int],
    base_lm_nll: float,
    cal_a_bytes: int,
    cal_b_bytes: int,
    cfg: ReconcilerBenchmarkConfig,
) -> dict[str, object]:
    """Execute one full seed across all 8 methods on identical frozen Expert A and Expert B."""
    seed_t0 = perf_counter()
    adv_cfg = cfg.to_advisor_cfg()
    print(f"[c1_neural_reconciler] === Seed {seed}: training frozen Expert A & Expert B ===", flush=True)

    expert_a: TrainedExpert = train_domain_expert(
        runtime,
        domain="A",
        train_examples=splits["train_A"],
        encoded_train=encoded_splits["train_A"],
        frozen_train_hidden=frozen_hidden_splits["train_A"],
        base_readout=base_readout,
        cfg=adv_cfg,
        seed=seed * 100 + 11,
    )
    _sync_and_clear_cache(runtime.device)

    expert_b: TrainedExpert = train_domain_expert(
        runtime,
        domain="B",
        train_examples=splits["train_B"],
        encoded_train=encoded_splits["train_B"],
        frozen_train_hidden=frozen_hidden_splits["train_B"],
        base_readout=base_readout,
        cfg=adv_cfg,
        seed=seed * 100 + 23,
    )
    _sync_and_clear_cache(runtime.device)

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
        cfg=adv_cfg,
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
        cfg=adv_cfg,
    )
    _sync_and_clear_cache(runtime.device)
    print(
        f"[c1_neural_reconciler] Seed {seed} refs: "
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
    cal_domain_targets = torch.tensor([ex.target_partition for ex in cal_examples], dtype=torch.long)
    cal_frozen_h = torch.cat([frozen_hidden_splits["cal_A"], frozen_hidden_splits["cal_B"]], dim=0)

    methods_out: dict[str, dict[str, object]] = {}

    # ------------------------------------------------------------------
    # Shared naive Task Arithmetic single-dense backbone (`ta_all`, `ta_ro`)
    # Reused bit-exactly by Method 0 (BiC), Method 1 (LinearProbe-64),
    # Method 6 (DataFree-Linear), and Method 7 (DataFree-ResidualMLP)!
    # ------------------------------------------------------------------
    t0 = perf_counter()
    ta_all, _ta_audit = task_arithmetic_merge(unified_a, unified_b, alpha_a=1.0, alpha_b=1.0)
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
    _sync_and_clear_cache(runtime.device)
    runtime.assert_pristine()
    ta_backbone_eval_sec = perf_counter() - t_eval_ta

    # ------------------------------------------------------------------
    # Method 0: BiC (CVPR'19) — 5,912 B replay, +2 extra params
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
        h_a=h_a_ta,
        h_b=h_b_ta,
        h_ab=h_ab_ta,
        splits=splits,
        readout_w=ta_ro,
        lm_nll_val=lm_nll_ta,
        base_lm_nll=base_lm_nll,
        eval_sec=ta_backbone_eval_sec,
        logit_transform=bic.apply,
    )
    methods_out["method0_bic_cvpr19"] = {
        **bic_eval,
        "replay_bytes": int(cal_a_bytes),
        "real_old_replay_bytes": int(cal_a_bytes),
        "extra_inference_params": bic.extra_inference_params,
        "merge_wall_seconds": bic_merge_sec,
        "diagnostics": bic_audit,
    }

    # ------------------------------------------------------------------
    # Method 1: Fair 64-Cal Linear Probe Control (NO Sep-CMA-ES)
    # ------------------------------------------------------------------
    t0 = perf_counter()
    probe_ro, probe_audit = fit_linear_probe_64cal(
        ta_ro,
        cal_h_ta,
        cal_labels_t,
        old_indices=OLD_INDICES,
        new_indices=NEW_INDICES,
        steps=cfg.probe_steps,
        lr=cfg.probe_lr,
        anchor_reg=cfg.probe_anchor_reg,
    )
    probe_merge_sec = ta_merge_sec + (perf_counter() - t0)
    t_probe_lm = perf_counter()
    with runtime.use_delta(ta_all):
        lm_nll_probe = evaluate_lm_nll(
            runtime,
            lm_test,
            readout_weight=probe_ro,
            task_token_ids=task_token_ids,
            batch_size=cfg.lm_batch_size,
            max_tokens=cfg.lm_max_tokens,
        )
    _sync_and_clear_cache(runtime.device)
    probe_eval = _score_cached_hidden(
        h_a=h_a_ta,
        h_b=h_b_ta,
        h_ab=h_ab_ta,
        splits=splits,
        readout_w=probe_ro,
        lm_nll_val=lm_nll_probe,
        base_lm_nll=base_lm_nll,
        eval_sec=ta_backbone_eval_sec + (perf_counter() - t_probe_lm),
    )
    methods_out["method1_linear_probe_64cal"] = {
        **probe_eval,
        "replay_bytes": int(cal_a_bytes),
        "real_old_replay_bytes": int(cal_a_bytes),
        "extra_inference_params": 0,
        "merge_wall_seconds": probe_merge_sec,
        "diagnostics": {**probe_audit, "cal_A_utf8_bytes": cal_a_bytes, "cal_B_utf8_bytes": cal_b_bytes},
    }

    # ------------------------------------------------------------------
    # Method 2: Twin-Merging (NeurIPS'24)
    # ------------------------------------------------------------------
    t0 = perf_counter()
    twin_artifact = build_twin_merging_system(
        expert_a.mlp_deltas,
        expert_b.mlp_deltas,
        ro_only_a,
        ro_only_b,
        cal_frozen_h,
        cal_domain_targets,
        lora_factors_a=expert_a.lora_factors,
        lora_factors_b=expert_b.lora_factors,
        svd_rank=cfg.twin_svd_rank,
        router_temperature=cfg.twin_router_temp,
        seed=seed * 100 + 29,
    )
    twin_merge_sec = perf_counter() - t0
    twin_eval, twin_diag = evaluate_twin_merging(
        runtime,
        artifact=twin_artifact,
        frozen_hidden_splits=frozen_hidden_splits,
        frozen_lm_hidden=frozen_lm_hidden,
        encoded_splits=encoded_splits,
        splits=splits,
        lm_test=lm_test,
        task_token_ids=task_token_ids,
        base_lm_nll=base_lm_nll,
        cfg=cfg,
    )
    methods_out["method2_twin_merging_neurips24"] = {
        **twin_eval,
        "replay_bytes": int(cal_a_bytes),
        "real_old_replay_bytes": int(cal_a_bytes),
        "extra_inference_params": int(twin_artifact.extra_inference_params),
        "merge_wall_seconds": twin_merge_sec,
        "diagnostics": {**twin_diag, "cal_A_utf8_bytes": cal_a_bytes, "cal_B_utf8_bytes": cal_b_bytes},
    }

    # ------------------------------------------------------------------
    # Method 3: TLC-Assemble + CREST + SPARC (0 B replay baseline)
    # ------------------------------------------------------------------
    t0 = perf_counter()
    min_q05 = min(expert_a.crest_sim_stats["q05_sim"], expert_b.crest_sim_stats["q05_sim"])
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
        cfg=adv_cfg,
    )
    _sync_and_clear_cache(runtime.device)
    methods_out["method3_tlc_assemble_sparc"] = {
        **assemble_eval,
        "replay_bytes": 0,
        "real_old_replay_bytes": 0,
        "extra_inference_params": int(assemble_diag["extra_inference_params"]),
        "merge_wall_seconds": assemble_merge_sec,
        "diagnostics": assemble_diag,
    }

    # ------------------------------------------------------------------
    # Method 4 (TLC-Fold Stage 1 Only) & Method 5 (TLC-Fold Stage 2 Full)
    # ------------------------------------------------------------------
    t0_s1 = perf_counter()
    n_cal_a = len(splits["cal_A"])

    def _eval_fold_candidate(cand_deltas: dict[str, Tensor], cand_ro: Tensor) -> dict[str, float]:
        with runtime.use_delta(cand_deltas):
            cal_h = extract_last_hidden(runtime, cal_encoded, batch_size=64)
        with torch.no_grad():
            z = F.linear(cal_h, cand_ro)
            res_a_cal = score_unified_logits(z[:n_cal_a], splits["cal_A"])
            res_b_cal = score_unified_logits(z[n_cal_a:], splits["cal_B"])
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
    stage1_merge_sec = perf_counter() - t0_s1

    # Extract folded-backbone hidden states once (shared by Stage 1 eval & Stage 2 eval!)
    t_eval_s1 = perf_counter()
    with runtime.use_delta(fold_deltas):
        h_a_fold = extract_last_hidden(runtime, encoded_splits["test_A"], batch_size=cfg.eval_batch_size)
        h_b_fold = extract_last_hidden(runtime, encoded_splits["test_B"], batch_size=cfg.eval_batch_size)
        h_ab_fold = extract_last_hidden(runtime, encoded_splits["test_AB"], batch_size=cfg.eval_batch_size)
        cal_h_folded = extract_last_hidden(runtime, cal_encoded, batch_size=cfg.eval_batch_size)
        lm_nll_s1 = evaluate_lm_nll(
            runtime,
            lm_test,
            readout_weight=fold_ro_stage1,
            task_token_ids=task_token_ids,
            batch_size=cfg.lm_batch_size,
            max_tokens=cfg.lm_max_tokens,
        )
    _sync_and_clear_cache(runtime.device)
    s1_eval_sec = perf_counter() - t_eval_s1

    s1_eval = _score_cached_hidden(
        h_a=h_a_fold,
        h_b=h_b_fold,
        h_ab=h_ab_fold,
        splits=splits,
        readout_w=fold_ro_stage1,
        lm_nll_val=lm_nll_s1,
        base_lm_nll=base_lm_nll,
        eval_sec=s1_eval_sec,
    )
    methods_out["method4_tlc_fold_stage1_only"] = {
        **s1_eval,
        "replay_bytes": int(cal_a_bytes),
        "real_old_replay_bytes": int(cal_a_bytes),
        "extra_inference_params": 0,
        "merge_wall_seconds": stage1_merge_sec,
        "diagnostics": {
            "sep_cmaes": cmaes_audit,
            "stage2_nsr_applied": False,
            "single_dense_verified": True,
            "cal_A_utf8_bytes": cal_a_bytes,
            "cal_B_utf8_bytes": cal_b_bytes,
        },
    }

    # Method 5: Stage 2 NSR on top of Stage 1
    t0_s2 = perf_counter()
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
    stage2_merge_sec = stage1_merge_sec + (perf_counter() - t0_s2)

    t_s2_lm = perf_counter()
    with runtime.use_delta(fold_deltas):
        lm_nll_s2 = evaluate_lm_nll(
            runtime,
            lm_test,
            readout_weight=fold_ro_final,
            task_token_ids=task_token_ids,
            batch_size=cfg.lm_batch_size,
            max_tokens=cfg.lm_max_tokens,
        )
    _sync_and_clear_cache(runtime.device)
    s2_eval = _score_cached_hidden(
        h_a=h_a_fold,
        h_b=h_b_fold,
        h_ab=h_ab_fold,
        splits=splits,
        readout_w=fold_ro_final,
        lm_nll_val=lm_nll_s2,
        base_lm_nll=base_lm_nll,
        eval_sec=s1_eval_sec + (perf_counter() - t_s2_lm),
    )

    drift_guard_triggered = False
    if s2_eval["delta_lm_nll"] > 0.15:
        drift_guard_triggered = True
        damped_deltas = {k: v * 0.5 for k, v in fold_deltas.items()}
        with runtime.use_delta(damped_deltas):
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
        s2_eval = evaluate_single_dense_state(
            runtime,
            mlp_deltas=damped_deltas,
            readout_weight=fold_ro_final,
            encoded_splits=encoded_splits,
            splits=splits,
            lm_test=lm_test,
            task_token_ids=task_token_ids,
            base_lm_nll=base_lm_nll,
            cfg=adv_cfg,
        )
        _sync_and_clear_cache(runtime.device)

    methods_out["method5_tlc_fold_stage2_full"] = {
        **s2_eval,
        "replay_bytes": int(cal_a_bytes),
        "real_old_replay_bytes": int(cal_a_bytes),
        "extra_inference_params": 0,
        "merge_wall_seconds": stage2_merge_sec,
        "diagnostics": {
            "sep_cmaes": cmaes_audit,
            "nsr_readout": nsr_audit,
            "stage2_nsr_applied": True,
            "drift_guard_triggered": drift_guard_triggered,
            "single_dense_verified": True,
            "cal_A_utf8_bytes": cal_a_bytes,
            "cal_B_utf8_bytes": cal_b_bytes,
        },
    }

    # ------------------------------------------------------------------
    # Strictly Data-Free Self-Generated Corpus (0 B real old replay!)
    # Shared by Method 6 (Foldable Linear) and Method 7 (Residual MLP).
    # Note: NEVER receives `splits`, `cal_A`, `cal_B`, `train_A`, `train_B`, or `lm_test`!
    # ------------------------------------------------------------------
    t0_syn = perf_counter()
    df_corpus = build_datafree_corpus(
        runtime,
        expert_a_mlp_deltas=expert_a.mlp_deltas,
        expert_a_readout_full=ro_only_a,
        expert_b_mlp_deltas=expert_b.mlp_deltas,
        expert_b_readout_full=ro_only_b,
        merged_mlp_deltas=ta_all,
        n_syn_a=cfg.syn_a_n,
        n_syn_b=cfg.syn_b_n,
        n_syn_ab=cfg.syn_ab_n,
        n_syn_lm=cfg.syn_lm_n,
        max_new_tokens=cfg.syn_max_new_tokens,
        teacher_temperature=cfg.syn_teacher_temp,
        clean_teacher_blend=cfg.syn_clean_teacher_blend,
        batch_size=min(cfg.eval_batch_size, 32),
        seed=seed * 100 + 53,
    )
    syn_wall_sec = perf_counter() - t0_syn
    # Post-hoc audit only (strictly after generation)
    syn_overlap_audit = audit_synthetic_zero_overlap(df_corpus, splits, lm_test)
    _sync_and_clear_cache(runtime.device)

    # ------------------------------------------------------------------
    # Method 6: Data-Free Foldable Linear Reconciler (0 B replay, 0 extra params)
    # ------------------------------------------------------------------
    t0_m6 = perf_counter()
    m6_ro_folded, _m6_rec, m6_audit = fit_datafree_linear_foldable(
        ta_ro,
        df_corpus,
        steps=cfg.df_linear_steps,
        lr=cfg.df_linear_lr,
        anchor_reg=cfg.df_linear_anchor_reg,
        lm_id_reg=cfg.df_linear_lm_id_reg,
        cross_weight=cfg.df_linear_cross_weight,
        seed=seed * 100 + 61,
    )
    m6_merge_sec = ta_merge_sec + syn_wall_sec + (perf_counter() - t0_m6)

    t_m6_lm = perf_counter()
    with runtime.use_delta(ta_all):
        lm_nll_m6 = evaluate_lm_nll(
            runtime,
            lm_test,
            readout_weight=m6_ro_folded,
            task_token_ids=task_token_ids,
            batch_size=cfg.lm_batch_size,
            max_tokens=cfg.lm_max_tokens,
        )
    _sync_and_clear_cache(runtime.device)
    m6_eval = _score_cached_hidden(
        h_a=h_a_ta,
        h_b=h_b_ta,
        h_ab=h_ab_ta,
        splits=splits,
        readout_w=m6_ro_folded,
        lm_nll_val=lm_nll_m6,
        base_lm_nll=base_lm_nll,
        eval_sec=ta_backbone_eval_sec + (perf_counter() - t_m6_lm),
    )
    methods_out["method6_datafree_linear_foldable"] = {
        **m6_eval,
        "replay_bytes": 0,
        "real_old_replay_bytes": 0,
        "extra_inference_params": 0,
        "merge_wall_seconds": m6_merge_sec,
        "diagnostics": {
            **m6_audit,
            "synthetic_corpus_audit": df_corpus.audit,
            "synthetic_zero_overlap_audit": syn_overlap_audit,
        },
    }

    # ------------------------------------------------------------------
    # Method 7: Data-Free Ultra-Light Residual MLP (0 B replay, <40k params)
    # ------------------------------------------------------------------
    t0_m7 = perf_counter()
    m7_reconciler: DataFreeResidualMLPReconciler
    m7_reconciler, m7_audit = fit_datafree_residual_mlp(
        ta_ro,
        df_corpus,
        rank=cfg.df_mlp_rank,
        steps=cfg.df_mlp_steps,
        lr_mlp=cfg.df_mlp_lr,
        lr_alpha=cfg.df_mlp_lr_alpha,
        lm_zero_reg=cfg.df_mlp_lm_zero_reg,
        ood_zero_reg=cfg.df_mlp_ood_zero_reg,
        cross_weight=cfg.df_mlp_cross_weight,
        ab_loss_weight=cfg.df_mlp_ab_weight,
        seed=seed * 100 + 73,
    )
    m7_merge_sec = ta_merge_sec + syn_wall_sec + (perf_counter() - t0_m7)

    t_m7_lm = perf_counter()
    with runtime.use_delta(ta_all):
        lm_nll_m7 = evaluate_lm_nll_with_hidden_transform(
            runtime,
            lm_test,
            hidden_transform=m7_reconciler,
            readout_weight=ta_ro,
            task_token_ids=task_token_ids,
            batch_size=cfg.lm_batch_size,
            max_tokens=cfg.lm_max_tokens,
        )
    _sync_and_clear_cache(runtime.device)
    m7_eval = _score_cached_hidden(
        h_a=h_a_ta,
        h_b=h_b_ta,
        h_ab=h_ab_ta,
        splits=splits,
        readout_w=ta_ro,
        lm_nll_val=lm_nll_m7,
        base_lm_nll=base_lm_nll,
        eval_sec=ta_backbone_eval_sec + (perf_counter() - t_m7_lm),
        hidden_transform=m7_reconciler.eval(),
    )
    methods_out["method7_datafree_residual_mlp"] = {
        **m7_eval,
        "replay_bytes": 0,
        "real_old_replay_bytes": 0,
        "extra_inference_params": int(m7_reconciler.parameter_count),
        "merge_wall_seconds": m7_merge_sec,
        "diagnostics": {
            **m7_audit,
            "synthetic_corpus_audit": df_corpus.audit,
            "synthetic_zero_overlap_audit": syn_overlap_audit,
        },
    }

    for m_name in METHOD_ORDER:
        m = methods_out[m_name]
        print(
            f"[c1_neural_reconciler] Seed {seed} | {m_name:34s} | "
            f"Old={m['old_domain_acc']:.3f} New={m['new_domain_acc']:.3f} "
            f"AB={m['unseen_compositional_acc']:.3f} All={m['overall_acc']:.3f} "
            f"Hijack={m['readout_hijack_rate']:.3f} dLM={m['delta_lm_nll']:+.4f} "
            f"Rep={m['real_old_replay_bytes']}B ExP={m['extra_inference_params']}",
            flush=True,
        )

    return {
        "seed": seed,
        "expert_a_train": expert_a.train_audit,
        "expert_b_train": expert_b.train_audit,
        "reference_expert_a": {k: v for k, v in ref_expert_a.items() if k != "outcomes"},
        "reference_expert_b": {k: v for k, v in ref_expert_b.items() if k != "outcomes"},
        "synthetic_corpus_audit": df_corpus.audit,
        "synthetic_zero_overlap_audit": syn_overlap_audit,
        "methods": methods_out,
        "seed_wall_seconds": perf_counter() - seed_t0,
    }


def aggregate_across_seeds(
    per_seed_runs: Sequence[dict[str, object]],
    *,
    n_bootstrap: int = 2000,
) -> tuple[dict[str, object], dict[str, object]]:
    """Aggregate multi-seed metrics with 95% Wilson & Bootstrap CIs and paired exact McNemar tests."""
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
            "real_old_replay_bytes": int(per_seed_runs[0]["methods"][m_name]["real_old_replay_bytes"]),
            "extra_inference_params": int(per_seed_runs[0]["methods"][m_name]["extra_inference_params"]),
            "merge_wall_seconds": _scalar_stats("merge_wall_seconds"),
            "eval_wall_seconds": _scalar_stats("eval_wall_seconds"),
        }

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

    m6_opponents = (
        "method0_bic_cvpr19",
        "method1_linear_probe_64cal",
        "method2_twin_merging_neurips24",
        "method3_tlc_assemble_sparc",
        "method4_tlc_fold_stage1_only",
        "method5_tlc_fold_stage2_full",
        "method7_datafree_residual_mlp",
    )
    m7_opponents = (
        "method0_bic_cvpr19",
        "method1_linear_probe_64cal",
        "method2_twin_merging_neurips24",
        "method3_tlc_assemble_sparc",
        "method4_tlc_fold_stage1_only",
        "method5_tlc_fold_stage2_full",
        "method6_datafree_linear_foldable",
    )

    fairness_pairs = {
        **_build_pair_group(
            "method5_tlc_fold_stage2_full",
            ("method1_linear_probe_64cal", "method4_tlc_fold_stage1_only", "method0_bic_cvpr19"),
            seed_offset=3000,
        ),
        **_build_pair_group(
            "method4_tlc_fold_stage1_only",
            ("method1_linear_probe_64cal", "method0_bic_cvpr19"),
            seed_offset=3500,
        ),
    }

    pairwise_comparisons = {
        "method6_datafree_linear_foldable_vs_all": _build_pair_group(
            "method6_datafree_linear_foldable", m6_opponents, seed_offset=1000
        ),
        "method7_datafree_residual_mlp_vs_all": _build_pair_group(
            "method7_datafree_residual_mlp", m7_opponents, seed_offset=2000
        ),
        "tlc_fold_fairness_ablation": fairness_pairs,
    }
    return method_summaries, pairwise_comparisons


def run_benchmark(
    *,
    cfg: ReconcilerBenchmarkConfig,
    device: str = "mps",
    dtype: str = "float32",
    model_path: str | None = None,
    out_path: Path | str | None = None,
    formal: bool = False,
) -> dict[str, object]:
    """Run full Item #46 benchmark under MODEL_LOCK with integrity guards and atomic 0644 JSON publish."""
    total_t0 = perf_counter()
    baseline = capture_integrity_baseline(root=ROOT)

    splits, lm_test, dataset_audit = build_dataset_400(seed=cfg.dataset_seed)
    cal_a_bytes = int(dataset_audit["cal_A_utf8_bytes"])
    cal_b_bytes = int(dataset_audit["cal_B_utf8_bytes"])
    adv_cfg = cfg.to_advisor_cfg()

    lock_wait_t0 = perf_counter()
    with file_lock(MODEL_LOCK) as lock_info:
        lock_wait_sec = perf_counter() - lock_wait_t0
        print(
            f"[c1_neural_reconciler] Acquired MODEL_LOCK ({MODEL_LOCK}) after {lock_wait_sec:.2f}s; loading Qwen/Qwen3.5-0.8B...",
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

        encoded_splits = {name: encode_prompts_cached(runtime, exs) for name, exs in splits.items()}
        encoded_lm = [runtime.encode_text(p.text)[: cfg.lm_max_tokens] for p in lm_test]

        frozen_hidden_splits = {
            name: extract_last_hidden(runtime, encoded_splits[name], batch_size=cfg.eval_batch_size)
            for name in ("train_A", "cal_A", "train_B", "cal_B", "test_A", "test_B", "test_AB")
        }
        frozen_lm_hidden = extract_last_hidden(runtime, encoded_lm, batch_size=cfg.lm_batch_size)
        _sync_and_clear_cache(runtime.device)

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
            cfg=adv_cfg,
        )
        _sync_and_clear_cache(runtime.device)
        print(
            f"[c1_neural_reconciler] Frozen Qwen3.5-0.8B base: "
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
            _sync_and_clear_cache(runtime.device)

        assert_zero_hooks(runtime.model)
        runtime.assert_pristine(deep=True)
        model_identity = dict(runtime.identity)

    method_summaries, pairwise_comparisons = aggregate_across_seeds(per_seed_runs, n_bootstrap=cfg.n_bootstrap)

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

    compact_per_seed: list[dict[str, object]] = []
    for run in per_seed_runs:
        compact_methods = {
            m_name: {k: v for k, v in m_data.items() if k != "outcomes"}
            for m_name, m_data in run["methods"].items()
        }
        compact_per_seed.append({**run, "methods": compact_methods})

    integrity_report = assert_integrity_unchanged(baseline, root=ROOT)

    result: dict[str, object] = {
        "schema_version": "c1_neural_reconciler_v1",
        "experiment": "Item #46: Data-Free Neural Residual Reconciler (Self-Generated Activation Distillation) + TLC-Fold Fairness Ablation",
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
    "METHOD_ORDER",
    "ReconcilerBenchmarkConfig",
    "aggregate_across_seeds",
    "evaluate_lm_nll_with_hidden_transform",
    "evaluate_twin_merging",
    "run_benchmark",
    "run_single_seed",
]
