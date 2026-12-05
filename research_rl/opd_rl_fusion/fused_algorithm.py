"""Unified FusedOPDRSTGTrainer and 7-Arm Matched-Budget Benchmark Engine (incl. APEX-EVO Arm 6).

Fuses:
  - Phase 1 (OPD Warmstart): Streaming staged student-prefix rollouts + Analytic 33rd Tail-Bucket
    Hybrid KL (Forward-KL tail-bucket + Analytic Reverse-KL tail-bucket, zero top-k renormalization,
    zero Monte Carlo tail variance; RL Starts Before RL).
  - Phase 2 (Selective RSTG RL): Distill Where You Fail (`mixed` -> pure Dr.GRPO/CISPO + CW-NSR;
    `all_wrong` 0/K dead zones -> on-demand Analytic 33rd Tail-Bucket teacher guidance;
    `arm6` upgrades to ForkPointCausalWeighter + online DynamicPhaseGate with Relapse Valve).
  - Optimizer & Guardrails: Original #23 Adafactor+AutoClip (optional ActGRA), #29
    CosineWarmupOnlineBOScheduler, KL redline, and 0.0 bit-exact best-validation snapshot rollback.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
from hashlib import sha256 as _sha256
import json
import math
import re
from statistics import mean, stdev
from time import perf_counter
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from research_rl.blackbox_tlc_nsr.real_tasks import normalize_content
from research_rl.cosine_bo_scheduler import CosineWarmupOnlineBOScheduler
from research_rl.staged_apex_pipeline.data_mix import ApexTask, MixedDatasetBuilder
from research_rl.wild_path_lab.tri_hybrid_opt import _AdafactorAutoClip

from .apex_evo import DynamicPhaseGate, ForkPointCausalWeighter
from .rstg_grpo import (
    classify_rollout_groups,
    compute_dr_grpo_advantages,
    compute_high_entropy_divergence_mask,
    low_variance_kl,
)
from .staged_runner import _evaluate_parity_from_logits
from .stats_eval import (
    bootstrap_ci_95,
    paired_bootstrap_diff_ci_95,
    paired_mcnemar_test,
    wilson_ci_95,
)
from .tokenizer_audit import (
    audit_teacher_student_alignment,
    build_shifted_response_mask,
    verify_shift_and_mask_alignment,
)
from .tt_opd import (
    StagedOPDCache,
    analytic_tail_bucket_reverse_kl_loss,
    biased_renorm_topk_reverse_kl_loss,
    hybrid_opd_tail_bucket_loss,
    sample_sparse_logit_proposal,
    sparse_logit_sampling_acl25_loss,
)

ARM_NAMES_9: tuple[str, ...] = (
    "arm0_frozen_student",
    "arm1_teacher_sft_then_rl",
    "arm2_offpolicy_kd_then_rl",
    "arm3_direct_rl_only",
    "arm_biased_renorm_topk",
    "arm_sparse_logit_sampling_acl25",
    "arm4_tt_opd_only",
    "arm5_fused_opd_rstg_bo",
    "arm6_apex_evo_fork_gate",
)
# Backward-compatible alias.
ARM_NAMES_7: tuple[str, ...] = ARM_NAMES_9

METRIC_HIGHER_IS_BETTER: dict[str, bool] = {
    "heldout_id_pass_at_1": True,
    "heldout_id_pass_at_4": True,
    "heldout_id_nll": False,
    "ood_c_pass_at_1": True,
    "ood_c_nll": False,
    "overall_pass_at_1": True,
    "lm_test_nll": False,
    "delta_lm_nll": False,
}


@dataclass(frozen=True)
class FusedTask:
    """Multi-token 1-line reasoning task with exact deterministic verifier."""

    id: str
    domain: str  # "a", "b", "c", "lm"
    split: str
    prompt: str
    solution: str  # 1-line chain-of-thought ending in `Answer: <val>` (10-22 tokens)
    answer: str
    answer_style: str  # "int", "state", "bool", "lm"
    content: str


@dataclass(frozen=True)
class FusedDatasetBundle:
    """Strict 7-split zero-overlap dataset (teacher_pretrain + 6 student/eval splits)."""

    teacher_pretrain: tuple[FusedTask, ...]
    train_tasks: tuple[FusedTask, ...]
    val_tasks: tuple[FusedTask, ...]
    heldout_id_test: tuple[FusedTask, ...]
    heldout_ood_test: tuple[FusedTask, ...]
    lm_anchor_train: tuple[FusedTask, ...]
    lm_anchor_test: tuple[FusedTask, ...]
    overlap_audit: dict[str, Any]
    split_manifest: dict[str, dict[str, Any]]


def _make_cot_domain_a(idx: int, split: str) -> FusedTask:
    """Concise multi-step arithmetic/modular CoT task (~10-14 completion tokens, >10,000 unique items)."""
    k = idx // 3
    style = idx % 3
    a = 11 + (k % 41)
    b = 6 + ((k // 41) * 7 + (k % 23)) % 23
    c = 3 + ((k // 19) * 5 + (k % 13)) % 13
    if style == 0:
        s1 = a + b
        ans = s1 - c
        prompt = f"Solve briefly and end with 'Answer: <int>'. ({a} + {b}) - {c} ="
        sol = f"{a}+{b}={s1}, {s1}-{c}={ans}. Answer: {ans}"
        content = f"fused_a0:({a}+{b})-{c}"
    elif style == 1:
        mod = 4 + ((k // 7) + (k % 7)) % 7
        s1 = a + b
        ans = s1 % mod
        prompt = f"Solve briefly and end with 'Answer: <int>'. ({a} + {b}) % {mod} ="
        sol = f"{a}+{b}={s1}, {s1}%{mod}={ans}. Answer: {ans}"
        content = f"fused_a1:({a}+{b})%{mod}"
    else:
        p = 3 + (k % 12)
        q = 4 + ((k // 12) % 12)
        c2 = 2 + ((k // 144) * 3 + (k % 17)) % 17
        s1 = p * q
        ans = s1 + c2
        prompt = f"Solve briefly and end with 'Answer: <int>'. {p} * {q} + {c2} ="
        sol = f"{p}*{q}={s1}, {s1}+{c2}={ans}. Answer: {ans}"
        content = f"fused_a2:{p}*{q}+{c2}"
    return FusedTask(
        id=f"fused-{split}-a-{idx:04d}",
        domain="a",
        split=split,
        prompt=prompt,
        solution=sol,
        answer=str(ans),
        answer_style="int",
        content=content,
    )


def _make_cot_domain_b(idx: int, split: str) -> FusedTask:
    """Concise multi-step Python variable state trace CoT task (>3,000 unique items)."""
    k = idx // 2
    style = idx % 2
    x0 = 4 + (k % 23)
    d1 = 2 + ((k // 23) % 13)
    d2 = 1 + ((k // 299) * 3 + (k % 11)) % 11
    if style == 0:
        y = x0 + d1
        x1 = y - d2
        prompt = f"Trace briefly and end with 'Answer: <int>'. x={x0}; y=x+{d1}; x=y-{d2}; print(x)"
        sol = f"x={x0}, y={y}, x={x1}. Answer: {x1}"
        content = f"fused_b0:{x0},{d1},{d2}"
    else:
        y = x0 * 2
        x1 = y + d1 - d2
        prompt = f"Trace briefly and end with 'Answer: <int>'. x={x0}; y=x*2; x=y+{d1}-{d2}; print(x)"
        sol = f"x={x0}, y={y}, x={x1}. Answer: {x1}"
        content = f"fused_b1:{x0},{d1},{d2}"
    return FusedTask(
        id=f"fused-{split}-b-{idx:04d}",
        domain="b",
        split=split,
        prompt=prompt,
        solution=sol,
        answer=str(x1),
        answer_style="int",
        content=content,
    )


def _make_cot_domain_c_ood(idx: int, split: str) -> FusedTask:
    """Unseen OOD Domain C: 4-state cyclic FSM (144 unique) & 3-var boolean rules (64 unique) = 208 unique items."""
    states = ("A", "B", "C", "D")
    k = idx // 2
    if idx % 2 == 0:
        s0_i = k % 4
        step1 = 1 + (k // 4) % 6
        step2 = 1 + (k // 24) % 6
        s1_i = (s0_i + step1) % 4
        s2_i = (s1_i + step2) % 4
        prompt = (
            f"States cycle A->B->C->D->A. Start at {states[s0_i]}, move forward {step1}, "
            f"then move forward {step2}. Reply in one line ending with 'Answer: <A|B|C|D>'."
        )
        sol = f"Trace: {states[s0_i]} -> {states[s1_i]} -> {states[s2_i]}. Answer: {states[s2_i]}"
        return FusedTask(
            id=f"fused-{split}-c-{idx:04d}",
            domain="c",
            split=split,
            prompt=prompt,
            solution=sol,
            answer=states[s2_i],
            answer_style="state",
            content=f"fused_c_fsm:{s0_i},{step1},{step2}",
        )
    p = bool(k & 1)
    q = bool((k >> 1) & 1)
    r = bool((k >> 2) & 1)
    expr_id = (k >> 3) % 8
    p_s, q_s, r_s = ("TRUE" if p else "FALSE"), ("TRUE" if q else "FALSE"), ("TRUE" if r else "FALSE")
    if expr_id == 0:
        val, expr_txt = (p and (not q)) or r, "(P AND (NOT Q)) OR R"
    elif expr_id == 1:
        val, expr_txt = (p or q) and (not r), "(P OR Q) AND (NOT R)"
    elif expr_id == 2:
        val, expr_txt = (not p) or (q and r), "(NOT P) OR (Q AND R)"
    elif expr_id == 3:
        val, expr_txt = (p and q) or (not r), "(P AND Q) OR (NOT R)"
    elif expr_id == 4:
        val, expr_txt = (p != q) and r, "(P XOR Q) AND R"
    elif expr_id == 5:
        val, expr_txt = (p or r) and (not q), "(P OR R) AND (NOT Q)"
    elif expr_id == 6:
        val, expr_txt = (not (p and q)) and r, "(NOT (P AND Q)) AND R"
    else:
        val, expr_txt = (q and (not r)) or p, "(Q AND (NOT R)) OR P"
    ans = "TRUE" if val else "FALSE"
    prompt = (
        f"Evaluate {expr_txt} for P={p_s}, Q={q_s}, R={r_s}. "
        f"Reply in one line ending with 'Answer: <TRUE|FALSE>'."
    )
    sol = f"Eval: {expr_txt} = {ans}. Answer: {ans}"
    return FusedTask(
        id=f"fused-{split}-c-{idx:04d}",
        domain="c",
        split=split,
        prompt=prompt,
        solution=sol,
        answer=ans,
        answer_style="bool",
        content=f"fused_c_bool:{expr_id}:{p_s},{q_s},{r_s}",
    )


def _unique_tasks(
    maker: Callable[[int, str], FusedTask],
    split: str,
    count: int,
    start_idx: int,
    used: set[str],
) -> tuple[FusedTask, ...]:
    out: list[FusedTask] = []
    idx = start_idx
    max_attempts = max(count * 50, 2000)
    attempts = 0
    while len(out) < count:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(f"Could not generate {count} unique tasks for split '{split}' after {max_attempts} attempts")
        t = maker(idx, split)
        idx += 1
        kp = normalize_content(t.prompt)
        kc = normalize_content(t.content)
        if kp in used or kc in used:
            continue
        used.add(kp)
        used.add(kc)
        out.append(t)
    return tuple(out)


def verify_fused_answer(task: FusedTask, text: str) -> dict[str, Any]:
    """Strict deterministic verifier supporting `Answer: <val>` and fallback exact final token."""
    cleaned = text.strip()
    m_ans = re.search(r"Answer\s*:\s*([A-Za-z0-9_-]+)", cleaned, flags=re.IGNORECASE)
    candidate = m_ans.group(1).strip() if m_ans else None

    if task.answer_style == "int":
        if candidate is not None and re.fullmatch(r"-?\d+", candidate):
            parsed = str(int(candidate))
        else:
            nums = re.findall(r"-?\d+", cleaned)
            parsed = str(int(nums[-1])) if nums else None
        correct = parsed == task.answer
    elif task.answer_style == "state":
        if candidate is not None and candidate.upper() in ("A", "B", "C", "D"):
            parsed = candidate.upper()
        else:
            ms = re.findall(r"\b([ABCD])\b", cleaned.upper())
            parsed = ms[-1] if ms else None
        correct = parsed == task.answer
    elif task.answer_style == "bool":
        if candidate is not None and candidate.upper() in ("TRUE", "FALSE"):
            parsed = candidate.upper()
        else:
            mb = re.findall(r"\b(TRUE|FALSE)\b", cleaned.upper())
            parsed = mb[-1] if mb else None
        correct = parsed == task.answer
    else:
        return {"correct": False, "parsed": cleaned, "has_answer_tag": bool(m_ans)}

    return {
        "correct": bool(correct),
        "parsed": parsed,
        "has_answer_tag": bool(m_ans),
    }


def build_fused_dataset(*, quick: bool = False) -> FusedDatasetBundle:
    """Build strictly zero-overlap 7-split dataset (teacher_pretrain + 6 student/eval splits)."""
    used: set[str] = set()
    if quick:
        n_teacher_each = 6
        n_train_each = 4
        n_val_each = 2
        n_id_test_each = 3
        n_ood_test = 4
    else:
        # Expanded held-out evaluation suite: 240 ID (120 A + 120 B) + 120 OOD = N=360 items!
        n_teacher_each = 24
        n_train_each = 16
        n_val_each = 6
        n_id_test_each = 120
        n_ood_test = 120

    t_a = _unique_tasks(_make_cot_domain_a, "teacher_pretrain", n_teacher_each, 2000, used)
    t_b = _unique_tasks(_make_cot_domain_b, "teacher_pretrain", n_teacher_each, 2000, used)
    teacher_pretrain = tuple(x for pair in zip(t_a, t_b, strict=True) for x in pair)

    tr_a = _unique_tasks(_make_cot_domain_a, "train_tasks", n_train_each, 0, used)
    tr_b = _unique_tasks(_make_cot_domain_b, "train_tasks", n_train_each, 0, used)
    train_tasks = tuple(x for pair in zip(tr_a, tr_b, strict=True) for x in pair)

    va_a = _unique_tasks(_make_cot_domain_a, "val_tasks", n_val_each, 400, used)
    va_b = _unique_tasks(_make_cot_domain_b, "val_tasks", n_val_each, 400, used)
    val_tasks = tuple(x for pair in zip(va_a, va_b, strict=True) for x in pair)

    te_a = _unique_tasks(_make_cot_domain_a, "heldout_id_test", n_id_test_each, 800, used)
    te_b = _unique_tasks(_make_cot_domain_b, "heldout_id_test", n_id_test_each, 800, used)
    heldout_id_test = tuple(x for pair in zip(te_a, te_b, strict=True) for x in pair)

    heldout_ood_test = _unique_tasks(_make_cot_domain_c_ood, "heldout_ood_test", n_ood_test, 0, used)

    # Reuse strictly disjoint LM prose anchors (never touching the 4 locked markdown docs).
    base_lm = MixedDatasetBuilder(quick=quick).build()
    lm_train = tuple(
        FusedTask(
            id=f"fused-{t.id}",
            domain="lm",
            split="lm_anchor_train",
            prompt=t.prompt,
            solution="",
            answer="",
            answer_style="lm",
            content=t.content,
        )
        for t in base_lm.lm_anchor_train
    )
    lm_test = tuple(
        FusedTask(
            id=f"fused-{t.id}",
            domain="lm",
            split="lm_anchor_test",
            prompt=t.prompt,
            solution="",
            answer="",
            answer_style="lm",
            content=t.content,
        )
        for t in base_lm.lm_anchor_test
    )

    splits: dict[str, tuple[FusedTask, ...]] = {
        "teacher_pretrain": teacher_pretrain,
        "train_tasks": train_tasks,
        "val_tasks": val_tasks,
        "heldout_id_test": heldout_id_test,
        "heldout_ood_test": heldout_ood_test,
        "lm_anchor_train": lm_train,
        "lm_anchor_test": lm_test,
    }
    # Programmatic 0-overlap proof across all 7 splits.
    seen_ids: dict[str, str] = {}
    seen_prompts: dict[str, str] = {}
    seen_contents: dict[str, str] = {}
    for split_name, items in splits.items():
        for item in items:
            if item.id in seen_ids:
                raise RuntimeError(f"Duplicate task ID {item.id} across {seen_ids[item.id]} and {split_name}")
            seen_ids[item.id] = split_name
            kp = normalize_content(item.prompt)
            kc = normalize_content(item.content)
            if kp in seen_prompts:
                raise RuntimeError(f"Prompt overlap across {seen_prompts[kp]} and {split_name}")
            seen_prompts[kp] = split_name
            if kc in seen_contents:
                raise RuntimeError(f"Content overlap across {seen_contents[kc]} and {split_name}")
            seen_contents[kc] = split_name

    manifest: dict[str, dict[str, Any]] = {}
    for name, items in splits.items():
        blob = json.dumps([asdict(x) for x in items], ensure_ascii=False, sort_keys=True).encode("utf-8")
        manifest[name] = {
            "count": len(items),
            "sha256": _sha256(blob).hexdigest(),
            "domains": sorted({x.domain for x in items}),
        }

    return FusedDatasetBundle(
        teacher_pretrain=teacher_pretrain,
        train_tasks=train_tasks,
        val_tasks=val_tasks,
        heldout_id_test=heldout_id_test,
        heldout_ood_test=heldout_ood_test,
        lm_anchor_train=lm_train,
        lm_anchor_test=lm_test,
        overlap_audit={
            "zero_id_overlap": True,
            "zero_prompt_overlap": True,
            "zero_content_overlap": True,
            "total_unique_items": len(seen_ids),
        },
        split_manifest=manifest,
    )


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _clear_device_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def _peak_mem_bytes(device: torch.device) -> int:
    if device.type == "cuda":
        return int(torch.cuda.max_memory_allocated(device))
    if device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
        return int(torch.mps.current_allocated_memory())
    return 0


def snapshot_trainable_params(params: Sequence[torch.nn.Parameter]) -> list[torch.Tensor]:
    return [p.detach().to(device="cpu", copy=True) for p in params]


@torch.no_grad()
def restore_trainable_params(params: Sequence[torch.nn.Parameter], snap: Sequence[torch.Tensor]) -> float:
    """Restore parameters in-place from CPU snapshot and return bit-exact max abs drift (must be 0.0)."""
    max_drift = 0.0
    for p, saved in zip(params, snap, strict=True):
        p.copy_(saved.to(device=p.device, dtype=p.dtype))
        diff = float((p.detach().to("cpu") - saved).abs().max().item())
        if diff > max_drift:
            max_drift = diff
    return max_drift


def _collate_encoded(
    prompt_ids_list: Sequence[Sequence[int]],
    comp_ids_list: Sequence[Sequence[int]],
    *,
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    seqs = [list(p) + list(c) for p, c in zip(prompt_ids_list, comp_ids_list, strict=True)]
    prompt_lens = [len(p) for p in prompt_ids_list]
    tot_lens = [len(s) for s in seqs]
    max_len = max(max(tot_lens), 2)
    bsz = len(seqs)

    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    for b, (s, tlen) in enumerate(zip(seqs, tot_lens, strict=True)):
        input_ids[b, :tlen] = torch.tensor(s, dtype=torch.long)
        attn_mask[b, :tlen] = 1
    resp_mask = build_shifted_response_mask(max_len, prompt_lens, tot_lens)
    return input_ids, attn_mask, resp_mask, prompt_lens


def _forward_logits(runtime: Any, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    out = runtime.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    return out.logits if hasattr(out, "logits") else out


def _pad_token_id(runtime: Any) -> int:
    pid = getattr(runtime.tokenizer, "pad_token_id", None)
    if pid is not None:
        return int(pid)
    eid = getattr(runtime.tokenizer, "eos_token_id", None)
    return int(eid) if eid is not None else 0


class AdapterSwapTeacherScorer:
    """Frozen teacher scorer reusing QwenRuntime via <5ms CPU/device LoRA swap (zero extra model VRAM)."""

    def __init__(self, runtime: Any, teacher_factors: dict[str, Any]) -> None:
        self.runtime = runtime
        self.teacher_factors = teacher_factors
        self.swap_seconds: float = 0.0
        self.score_seconds: float = 0.0
        self.cache_bytes_written: int = 0

    @torch.no_grad()
    def score_to_cache(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        response_mask: torch.Tensor,
        prompt_lengths: Sequence[int],
        *,
        topk: int = 32,
        logprob_dtype: torch.dtype = torch.bfloat16,
    ) -> StagedOPDCache:
        dev = self.runtime.device
        t_sw0 = perf_counter()
        # Temporarily stash student LoRA weights on CPU and install frozen teacher factors.
        student_backup: dict[str, tuple[torch.Tensor, torch.Tensor, bool]] = {}
        for name, adapter in self.runtime._adapters.items():
            student_backup[name] = (
                adapter.a.detach().to("cpu", copy=True),
                adapter.b.detach().to("cpu", copy=True),
                bool(adapter.enabled),
            )
            tf = self.teacher_factors[name]
            adapter.a.copy_(tf.a.to(device=adapter.a.device, dtype=adapter.a.dtype))
            adapter.b.copy_(tf.b.to(device=adapter.b.device, dtype=adapter.b.dtype))
            adapter.enabled = True
        self.swap_seconds += perf_counter() - t_sw0

        t_sc0 = perf_counter()
        try:
            inp = input_ids.to(dev)
            attn = attention_mask.to(dev)
            t_logits = _forward_logits(self.runtime, inp, attn)
            verify_shift_and_mask_alignment(
                t_logits,
                inp,
                response_mask.to(dev),
                prompt_lengths=prompt_lengths,
                sampled_ids=inp[:, 1:],
            )
            cache = StagedOPDCache.from_teacher_logits(
                t_logits[:, :-1, :],
                sampled_ids=inp[:, 1:],
                response_mask=response_mask,
                k=topk,
                input_ids=input_ids,
                logprob_dtype=logprob_dtype,
            )
            _sync(dev)
        finally:
            self.score_seconds += perf_counter() - t_sc0
            t_sw1 = perf_counter()
            for name, adapter in self.runtime._adapters.items():
                sa, sb, en = student_backup[name]
                adapter.a.copy_(sa.to(device=adapter.a.device, dtype=adapter.a.dtype))
                adapter.b.copy_(sb.to(device=adapter.b.device, dtype=adapter.b.dtype))
                adapter.enabled = en
            self.swap_seconds += perf_counter() - t_sw1

        self.cache_bytes_written += cache.supervision_bytes()
        return cache

    @torch.no_grad()
    def score_sparse_ids(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        sparse_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Score teacher log-probabilities at K sparse token IDs per shifted position (for ACL'25 SLS)."""
        dev = self.runtime.device
        t_sw0 = perf_counter()
        student_backup: dict[str, tuple[torch.Tensor, torch.Tensor, bool]] = {}
        for name, adapter in self.runtime._adapters.items():
            student_backup[name] = (
                adapter.a.detach().to("cpu", copy=True),
                adapter.b.detach().to("cpu", copy=True),
                bool(adapter.enabled),
            )
            tf = self.teacher_factors[name]
            adapter.a.copy_(tf.a.to(device=adapter.a.device, dtype=adapter.a.dtype))
            adapter.b.copy_(tf.b.to(device=adapter.b.device, dtype=adapter.b.dtype))
            adapter.enabled = True
        self.swap_seconds += perf_counter() - t_sw0

        t_sc0 = perf_counter()
        try:
            inp = input_ids.to(dev)
            attn = attention_mask.to(dev)
            t_logits = _forward_logits(self.runtime, inp, attn)[:, :-1, :].float()
            log_p_t = F.log_softmax(t_logits, dim=-1)
            ids_d = sparse_ids.to(device=dev, dtype=torch.long)
            out_lp = log_p_t.gather(-1, ids_d).to(device="cpu", dtype=torch.bfloat16)
            _sync(dev)
        finally:
            self.score_seconds += perf_counter() - t_sc0
            t_sw1 = perf_counter()
            for name, adapter in self.runtime._adapters.items():
                sa, sb, en = student_backup[name]
                adapter.a.copy_(sa.to(device=adapter.a.device, dtype=adapter.a.dtype))
                adapter.b.copy_(sb.to(device=adapter.b.device, dtype=adapter.b.dtype))
                adapter.enabled = en
            self.swap_seconds += perf_counter() - t_sw1

        # Exact K-sparse budget bytes: int32 IDs + bf16 logprobs.
        self.cache_bytes_written += int(sparse_ids.numel() * 4 + out_lp.numel() * 2)
        return out_lp


class ExternalModelTeacherScorer:
    """Single-GPU staged swap teacher scorer for distinct HF models (e.g., 5090 Qwen3-4B -> Qwen3-0.6B)."""

    def __init__(self, teacher_model: nn.Module, student_runtime: Any) -> None:
        self.teacher_model = teacher_model.eval()
        for p in self.teacher_model.parameters():
            p.requires_grad_(False)
        self.student_runtime = student_runtime
        self.swap_seconds: float = 0.0
        self.score_seconds: float = 0.0
        self.cache_bytes_written: int = 0

    @torch.no_grad()
    def score_to_cache(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        response_mask: torch.Tensor,
        prompt_lengths: Sequence[int],
        *,
        topk: int = 32,
        logprob_dtype: torch.dtype = torch.bfloat16,
    ) -> StagedOPDCache:
        dev = self.student_runtime.device
        t_sw0 = perf_counter()
        if dev.type != "cpu":
            self.student_runtime.model.to("cpu")
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            elif dev.type == "mps":
                torch.mps.empty_cache()
            self.teacher_model.to(dev)
            _sync(dev)
        self.swap_seconds += perf_counter() - t_sw0

        t_sc0 = perf_counter()
        try:
            inp = input_ids.to(dev)
            attn = attention_mask.to(dev)
            out = self.teacher_model(input_ids=inp, attention_mask=attn, use_cache=False)
            t_logits = out.logits if hasattr(out, "logits") else out
            verify_shift_and_mask_alignment(
                t_logits,
                inp,
                response_mask.to(dev),
                prompt_lengths=prompt_lengths,
                sampled_ids=inp[:, 1:],
            )
            cache = StagedOPDCache.from_teacher_logits(
                t_logits[:, :-1, :],
                sampled_ids=inp[:, 1:],
                response_mask=response_mask,
                k=topk,
                input_ids=input_ids,
                logprob_dtype=logprob_dtype,
            )
            _sync(dev)
        finally:
            self.score_seconds += perf_counter() - t_sc0
            t_sw1 = perf_counter()
            if dev.type != "cpu":
                self.teacher_model.to("cpu")
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                elif dev.type == "mps":
                    torch.mps.empty_cache()
                self.student_runtime.model.to(dev)
                _sync(dev)
            self.swap_seconds += perf_counter() - t_sw1

        self.cache_bytes_written += cache.supervision_bytes()
        return cache

    @torch.no_grad()
    def score_sparse_ids(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        sparse_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Score external HF teacher log-probabilities at K sparse token IDs per shifted position."""
        dev = self.student_runtime.device
        t_sw0 = perf_counter()
        if dev.type != "cpu":
            self.student_runtime.model.to("cpu")
            _clear_device_cache(dev)
            self.teacher_model.to(dev)
            _sync(dev)
        self.swap_seconds += perf_counter() - t_sw0

        t_sc0 = perf_counter()
        try:
            inp = input_ids.to(dev)
            attn = attention_mask.to(dev)
            out = self.teacher_model(input_ids=inp, attention_mask=attn, use_cache=False)
            t_logits = (out.logits if hasattr(out, "logits") else out)[:, :-1, :].float()
            log_p_t = F.log_softmax(t_logits, dim=-1)
            ids_d = sparse_ids.to(device=dev, dtype=torch.long)
            out_lp = log_p_t.gather(-1, ids_d).to(device="cpu", dtype=torch.bfloat16)
            _sync(dev)
        finally:
            self.score_seconds += perf_counter() - t_sc0
            t_sw1 = perf_counter()
            if dev.type != "cpu":
                self.teacher_model.to("cpu")
                _clear_device_cache(dev)
                self.student_runtime.model.to(dev)
                _sync(dev)
            self.swap_seconds += perf_counter() - t_sw1

        self.cache_bytes_written += int(sparse_ids.numel() * 4 + out_lp.numel() * 2)
        return out_lp


@torch.no_grad()
def evaluate_fused_three_axis(
    runtime: Any,
    dataset: FusedDatasetBundle,
    *,
    eval_seed: int = 0,
    max_new_tokens: int = 14,
    pass_k: int = 4,
    frozen_lm_nll: float | None = None,
    include_pass_k: bool = True,
    max_items_per_split: int | None = None,
    max_pass_k_items: int = 24,
    return_item_records: bool = False,
) -> dict[str, Any]:
    """Evaluate heldout ID Pass@1/Pass@4/NLL, unseen OOD C Pass@1/NLL, overall Pass@1, and LM test NLL."""
    pad_id = _pad_token_id(runtime)
    id_tasks = dataset.heldout_id_test if max_items_per_split is None else dataset.heldout_id_test[:max_items_per_split]
    ood_tasks = dataset.heldout_ood_test if max_items_per_split is None else dataset.heldout_ood_test[:max_items_per_split]

    def _pass1(tasks: Sequence[FusedTask]) -> tuple[float, int, list[int]]:
        outcomes: list[int] = []
        for start in range(0, len(tasks), 12):
            chunk = tasks[start : start + 12]
            gens = runtime.generate(
                [t.prompt for t in chunk],
                draws=1,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                use_cache=True,
            )
            _sync(runtime.device)
            for t, g in zip(chunk, gens, strict=True):
                outcomes.append(1 if verify_fused_answer(t, g.text)["correct"] else 0)
        correct = sum(outcomes)
        return float(correct) / max(len(tasks), 1), correct, outcomes

    def _passk(tasks: Sequence[FusedTask]) -> tuple[float, int]:
        sub = tasks[: max(1, min(len(tasks), int(max_pass_k_items)))]
        solved = 0
        for start in range(0, len(sub), 6):
            chunk = sub[start : start + 6]
            gens = runtime.generate(
                [t.prompt for t in chunk],
                draws=pass_k,
                max_new_tokens=max_new_tokens,
                temperature=0.70,
                top_p=0.95,
                seed=eval_seed * 4093 + start * 19 + 5,
                use_cache=True,
            )
            _sync(runtime.device)
            by_p = {i: False for i in range(len(chunk))}
            for g in gens:
                if not by_p[g.prompt_index] and verify_fused_answer(chunk[g.prompt_index], g.text)["correct"]:
                    by_p[g.prompt_index] = True
            solved += sum(1 for ok in by_p.values() if ok)
        return float(solved) / max(len(sub), 1), solved

    def _task_nll(tasks: Sequence[FusedTask]) -> tuple[float, list[float]]:
        total_nll = 0.0
        total_tok = 0
        item_nlls: list[float] = []
        for start in range(0, len(tasks), 4):
            chunk = tasks[start : start + 4]
            p_ids = [runtime.encode_prompt(t.prompt) for t in chunk]
            c_ids = [runtime.encode_completion(t.solution) for t in chunk]
            inp, attn, rmask, _ = _collate_encoded(p_ids, c_ids, pad_id=pad_id)
            inp_d, attn_d, rmask_d = inp.to(runtime.device), attn.to(runtime.device), rmask.to(runtime.device)
            logits = _forward_logits(runtime, inp_d, attn_d)[:, :-1, :].float()
            targets = inp_d[:, 1:]
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").reshape(
                targets.shape
            )
            rmask_f = rmask_d.float()
            per_item_sum = (ce * rmask_f).sum(dim=-1)
            per_item_cnt = rmask_f.sum(dim=-1).clamp_min(1.0)
            item_nlls.extend(float(v) for v in (per_item_sum / per_item_cnt).to("cpu").tolist())
            total_nll += float(per_item_sum.sum().item())
            total_tok += int(rmask_d.sum().item())
            del logits, ce, inp_d, attn_d, rmask_d
        _sync(runtime.device)
        return total_nll / max(total_tok, 1), item_nlls

    def _lm_nll(lm_tasks: Sequence[FusedTask]) -> float:
        total_nll = 0.0
        total_tok = 0
        for t in lm_tasks:
            ids = list(runtime.encode_text(t.prompt))[:128]
            if len(ids) < 2:
                continue
            inp = torch.tensor([ids], dtype=torch.long, device=runtime.device)
            attn = torch.ones_like(inp)
            logits = _forward_logits(runtime, inp, attn)[:, :-1, :].float()
            targets = inp[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
            total_nll += float(loss.item())
            total_tok += int(targets.numel())
        _sync(runtime.device)
        return total_nll / max(total_tok, 1)

    id_p1, id_p1_cnt, id_outcomes = _pass1(id_tasks)
    if include_pass_k:
        id_p4, id_p4_cnt = _passk(id_tasks)
    else:
        id_p4, id_p4_cnt = id_p1, id_p1_cnt
    id_nll, id_item_nlls = _task_nll(id_tasks)
    ood_p1, ood_p1_cnt, ood_outcomes = _pass1(ood_tasks)
    ood_nll, ood_item_nlls = _task_nll(ood_tasks)
    overall_outcomes = id_outcomes + ood_outcomes
    overall_cnt = id_p1_cnt + ood_p1_cnt
    overall_p1 = float(overall_cnt) / max(len(overall_outcomes), 1)
    lm_nll = _lm_nll(dataset.lm_anchor_test)
    delta_lm = 0.0 if frozen_lm_nll is None else (lm_nll - float(frozen_lm_nll))

    res: dict[str, Any] = {
        "heldout_id_pass_at_1": round(id_p1, 6),
        "heldout_id_pass_at_1_count": int(id_p1_cnt),
        "heldout_id_total": int(len(id_tasks)),
        "heldout_id_pass_at_4": round(id_p4, 6),
        "heldout_id_pass_at_4_count": int(id_p4_cnt),
        "heldout_id_nll": round(id_nll, 6),
        "ood_c_pass_at_1": round(ood_p1, 6),
        "ood_c_pass_at_1_count": int(ood_p1_cnt),
        "ood_c_total": int(len(ood_tasks)),
        "ood_c_nll": round(ood_nll, 6),
        "overall_pass_at_1": round(overall_p1, 6),
        "overall_pass_at_1_count": int(overall_cnt),
        "overall_total": int(len(overall_outcomes)),
        "lm_test_nll": round(lm_nll, 6),
        "delta_lm_nll": round(delta_lm, 6),
    }
    if return_item_records:
        res["_item_records"] = {
            "id_outcomes": id_outcomes,
            "ood_outcomes": ood_outcomes,
            "overall_outcomes": overall_outcomes,
            "id_item_nlls": id_item_nlls,
            "ood_item_nlls": ood_item_nlls,
        }
    return res


@torch.no_grad()
def evaluate_val_nll(runtime: Any, val_tasks: Sequence[FusedTask]) -> float:
    """Validation NLL for #29 CosineWarmupOnlineBOScheduler & 0.0-drift best snapshot rollback."""
    pad_id = _pad_token_id(runtime)
    total_nll = 0.0
    total_tok = 0
    for start in range(0, len(val_tasks), 8):
        chunk = val_tasks[start : start + 8]
        p_ids = [runtime.encode_prompt(t.prompt) for t in chunk]
        c_ids = [runtime.encode_completion(t.solution) for t in chunk]
        inp, attn, rmask, _ = _collate_encoded(p_ids, c_ids, pad_id=pad_id)
        inp_d, attn_d, rmask_d = inp.to(runtime.device), attn.to(runtime.device), rmask.to(runtime.device)
        logits = _forward_logits(runtime, inp_d, attn_d)[:, :-1, :].float()
        targets = inp_d[:, 1:]
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").reshape(
            targets.shape
        )
        total_nll += float((ce * rmask_d.float()).sum().item())
        total_tok += int(rmask_d.sum().item())
    _sync(runtime.device)
    return total_nll / max(total_tok, 1)


@dataclass(frozen=True)
class FusedTrainerConfig:
    """Hyperparameters for FusedOPDRSTGTrainer (arm5 static fused & arm6 APEX-EVO)."""

    total_steps: int = 30
    phase1_ratio: float = 0.35
    lora_rank: int = 8
    lora_alpha: float = 16.0
    topk: int = 32
    opd_forward_weight: float = 0.60  # Hybrid 33rd-bucket Forward-KL + Analytic Reverse-KL
    opd_prompts_per_rollout: int = 4
    opd_updates_per_rollout: int = 2
    rl_prompts_per_rollout: int = 2
    rl_draws: int = 4
    rl_updates_per_rollout: int = 2
    rl_clip_eps: float = 0.25
    cw_nsr_weight: float = 0.15
    kl_beta: float = 0.04
    kl_redline: float = 0.45
    base_lambda_rstg: float = 0.55
    lr: float = 3.0e-2  # Calibrated #23 Adafactor+AutoClip relative step scale for FP32 LoRA
    weight_decay: float = 0.01
    clip_norm: float = 1.0
    max_new_tokens: int = 14
    sample_temperature: float = 0.75
    top_p: float = 0.95
    bo_window_steps: int = 6
    bo_warmup_steps: int = 2
    eval_pass_k: int = 4
    use_apex_evo: bool = False  # False => arm5 static fused; True => arm6 APEX-EVO (ForkPoint + DynamicPhaseGate)


def _make_adafactor_autoclip(params: Sequence[torch.nn.Parameter], *, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    return _AdafactorAutoClip(
        [{"params": list(params), "lr": float(lr), "weight_decay": float(weight_decay)}],
        lr=float(lr),
        weight_decay=float(weight_decay),
        clip_percentile=90.0,
        clip_window=32,
        clip_warmup=4,
        record_update_evidence=False,
    )


def _compute_ref_logprobs(
    runtime: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    sampled_ids: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        with runtime.adapter_enabled(False):
            ref_logits = _forward_logits(runtime, input_ids, attention_mask)[:, :-1, :].float()
            ref_lp = F.log_softmax(ref_logits, dim=-1).gather(-1, sampled_ids.unsqueeze(-1)).squeeze(-1)
    return ref_lp


class FusedOPDRSTGTrainer:
    """Unified trainer implementing `arm5_fused_opd_rstg_bo` and `arm6_apex_evo_fork_gate`.

    Zero-variance Analytic 33rd Tail-Bucket KL throughout (no top-k renormalization, no high-variance
    single-sample REINFORCE tail spikes). Strict de-conflict: `mixed` groups receive pure on-policy
    CISPO + CW-NSR with ZERO teacher interference; `all_wrong` (0/K) dead-zone groups receive
    on-demand Analytic 33-bucket TT-OPD (standard high-entropy in arm5; ForkPointCausalWeighter +
    online DynamicPhaseGate in arm6).
    """

    def __init__(self, config: FusedTrainerConfig | None = None) -> None:
        self.config = config or FusedTrainerConfig()
        self.fork_weighter = ForkPointCausalWeighter()

    def train(
        self,
        *,
        runtime: Any,
        params: Sequence[torch.nn.Parameter],
        teacher_scorer: Any,
        dataset: FusedDatasetBundle,
        seed: int,
        frozen_lm_nll: float | None = None,
    ) -> dict[str, Any]:
        cfg = self.config
        dev = runtime.device
        pad_id = _pad_token_id(runtime)
        t_start = perf_counter()

        optimizer = _make_adafactor_autoclip(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        scheduler = CosineWarmupOnlineBOScheduler(
            optimizer,
            total_steps=cfg.total_steps,
            warmup_steps=min(cfg.bo_warmup_steps, max(1, cfg.total_steps // 4)),
            window_steps=max(2, min(cfg.bo_window_steps, max(2, cfg.total_steps // 3))),
            min_lr_ratio=0.4,
            base_clip_norm=cfg.clip_norm,
            ei_stop_tol=1e-5,  # Avoid premature stop before Phase 2 RL completes
            stop_patience=3,
            degradation_patience=3,
            tracked_params=params,
            seed=seed,
        )
        init_val_nll = evaluate_val_nll(runtime, dataset.val_tasks)
        scheduler.observe_initial_validation(init_val_nll)
        best_val_nll = float(init_val_nll)
        best_snap = snapshot_trainable_params(params)
        max_rollback_drift = 0.0

        static_phase1_steps = max(1, int(round(cfg.total_steps * cfg.phase1_ratio)))
        phase_gate = (
            DynamicPhaseGate(
                total_steps=cfg.total_steps,
                min_warm_frac=0.25,
                max_warm_frac=0.50,
                base_lambda_rstg=cfg.base_lambda_rstg,
            )
            if cfg.use_apex_evo
            else None
        )

        # Telemetry accumulators.
        post_phase1_metrics: dict[str, Any] | None = None
        phase_switch_step: int | None = None
        total_groups = 0
        all_wrong_groups = 0
        mixed_groups = 0
        all_right_groups = 0
        rstg_triggered_groups = 0
        kl_redline_skips = 0
        fork_rel_positions: list[float] = []
        fork_window_shares: list[float] = []
        fork_win_tail_ratios: list[float] = []
        rollout_sec = 0.0
        update_sec = 0.0
        steps_executed = 0
        win_t0 = perf_counter()

        # Cached Phase-1 student rollout buffer refreshed every `opd_updates_per_rollout` steps.
        opd_cache: StagedOPDCache | None = None
        opd_attn: torch.Tensor | None = None
        opd_prompt_lens: list[int] | None = None
        opd_cache_uses = 0
        opd_round = 0

        # Cached Phase-2 RL rollout buffer refreshed every `rl_updates_per_rollout` steps (matched with CISPO baselines).
        rl_buf: dict[str, Any] | None = None
        rl_buf_uses = 0
        rl_round = 0

        for step in range(cfg.total_steps):
            in_phase1 = (phase_gate.current_phase() == "opd_warmstart") if phase_gate is not None else (step < static_phase1_steps)

            if in_phase1:
                # Stage 1: Staged student-prefix OPD warmup (Analytic 33-bucket Hybrid Forward+Reverse KL).
                if opd_cache is None or opd_cache_uses >= cfg.opd_updates_per_rollout:
                    t_r0 = perf_counter()
                    n_tr = len(dataset.train_tasks)
                    batch_tasks = [
                        dataset.train_tasks[(opd_round * cfg.opd_prompts_per_rollout + i) % n_tr]
                        for i in range(min(cfg.opd_prompts_per_rollout, n_tr))
                    ]
                    gens = runtime.generate(
                        [t.prompt for t in batch_tasks],
                        draws=1,
                        max_new_tokens=cfg.max_new_tokens,
                        temperature=cfg.sample_temperature,
                        top_p=cfg.top_p,
                        seed=seed * 10007 + step * 97 + 11,
                        use_cache=True,
                    )
                    _sync(dev)
                    rollout_sec += perf_counter() - t_r0

                    # Observe online training batch pass rate for DynamicPhaseGate (strictly training batch!).
                    batch_hits = [
                        1.0 if verify_fused_answer(batch_tasks[g.prompt_index], g.text)["correct"] else 0.0
                        for g in gens
                    ]
                    p_ids = [list(g.prompt_ids) for g in gens]
                    c_ids = [list(g.completion_ids) if g.completion_ids else [pad_id] for g in gens]
                    inp, attn, rmask, p_lens = _collate_encoded(p_ids, c_ids, pad_id=pad_id)
                    opd_cache = teacher_scorer.score_to_cache(
                        inp, attn, rmask, p_lens, topk=cfg.topk, logprob_dtype=torch.bfloat16
                    )
                    opd_attn = attn
                    opd_prompt_lens = p_lens
                    opd_cache_uses = 0
                    opd_round += 1
                    online_hit_rate = sum(batch_hits) / max(len(batch_hits), 1)
                else:
                    online_hit_rate = None

                assert opd_cache is not None and opd_attn is not None and opd_prompt_lens is not None
                t_u0 = perf_counter()
                sl = opd_cache.slice_batch(list(range(opd_cache.num_sequences)), device=dev)
                inp_d = sl["input_ids"]
                attn_d = opd_attn.to(dev)
                logits = _forward_logits(runtime, inp_d, attn_d)
                verify_shift_and_mask_alignment(
                    logits, inp_d, sl["response_mask"], prompt_lengths=opd_prompt_lens, sampled_ids=sl["sampled_ids"]
                )
                loss = hybrid_opd_tail_bucket_loss(
                    logits[:, :-1, :],
                    sl["topk_ids"],
                    sl["topk_teacher_logprobs"],
                    mask=sl["response_mask"],
                    forward_weight=cfg.opd_forward_weight,
                    reduction="mean",
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(params, scheduler.current_clip_norm).item())
                optimizer.step()
                scheduler.step(grad_norm=grad_norm)
                _sync(dev)
                update_sec += perf_counter() - t_u0
                opd_cache_uses += 1
                steps_executed += 1

                opd_kl_val = float(loss.detach().item())
                switched = False
                if phase_gate is not None:
                    # Estimate online mixed proxy during warmup from hit rate (0 < p < 1 -> mixed signal).
                    mix_proxy = None if online_hit_rate is None else (1.0 - abs(2.0 * online_hit_rate - 1.0))
                    aw_proxy = None if online_hit_rate is None else (1.0 - online_hit_rate)
                    dec = phase_gate.observe_and_decide(
                        step, mixed_ratio=mix_proxy, all_wrong_ratio=aw_proxy, opd_kl=opd_kl_val
                    )
                    if dec.switched_now:
                        switched = True
                        phase_switch_step = dec.step + 1
                elif step + 1 == static_phase1_steps:
                    switched = True
                    phase_switch_step = step + 1

                if switched and post_phase1_metrics is None:
                    post_phase1_metrics = evaluate_fused_three_axis(
                        runtime,
                        dataset,
                        eval_seed=seed * 31 + 17,
                        max_new_tokens=cfg.max_new_tokens,
                        pass_k=cfg.eval_pass_k,
                        frozen_lm_nll=frozen_lm_nll,
                        include_pass_k=False,
                        max_items_per_split=24,
                    )
            else:
                # Stage 2: Selective RSTG + CISPO + CW-NSR (+ ForkPoint & Relapse Valve in arm6).
                if rl_buf is None or rl_buf_uses >= cfg.rl_updates_per_rollout:
                    t_r0 = perf_counter()
                    n_tr = len(dataset.train_tasks)
                    batch_tasks = [
                        dataset.train_tasks[(rl_round * cfg.rl_prompts_per_rollout + i) % n_tr]
                        for i in range(min(cfg.rl_prompts_per_rollout, n_tr))
                    ]
                    gens = runtime.generate(
                        [t.prompt for t in batch_tasks],
                        draws=cfg.rl_draws,
                        max_new_tokens=cfg.max_new_tokens,
                        temperature=cfg.sample_temperature,
                        top_p=cfg.top_p,
                        seed=seed * 10007 + rl_round * 131 + 29,
                        use_cache=True,
                    )
                    _sync(dev)
                    rollout_sec += perf_counter() - t_r0

                    group_rewards: list[list[float]] = []
                    for g_i, task in enumerate(batch_tasks):
                        grp: list[float] = []
                        for d_i in range(cfg.rl_draws):
                            g_obj = gens[g_i * cfg.rl_draws + d_i]
                            grp.append(1.0 if verify_fused_answer(task, g_obj.text)["correct"] else 0.0)
                        group_rewards.append(grp)

                    cls = classify_rollout_groups(group_rewards, group_size=cfg.rl_draws)
                    total_groups += cls.total_groups
                    all_wrong_groups += cls.all_wrong_count
                    mixed_groups += cls.mixed_count
                    all_right_groups += cls.all_right_count

                    p_ids = [list(g.prompt_ids) for g in gens]
                    c_ids = [list(g.completion_ids) if g.completion_ids else [pad_id] for g in gens]
                    inp, attn, rmask, p_lens = _collate_encoded(p_ids, c_ids, pad_id=pad_id)

                    # Score teacher ONLY if there is at least one all_wrong (0/K) group!
                    teacher_cache: StagedOPDCache | None = None
                    if cls.all_wrong_count > 0:
                        teacher_cache = teacher_scorer.score_to_cache(
                            inp, attn, rmask, p_lens, topk=cfg.topk, logprob_dtype=torch.bfloat16
                        )
                        rstg_triggered_groups += cls.all_wrong_count

                    inp_d0 = inp.to(dev)
                    attn_d0 = attn.to(dev)
                    sampled_ids0 = inp_d0[:, 1:]
                    with torch.no_grad():
                        old_logits = _forward_logits(runtime, inp_d0, attn_d0)[:, :-1, :].float()
                        old_lp0 = F.log_softmax(old_logits, dim=-1).gather(-1, sampled_ids0.unsqueeze(-1)).squeeze(-1)
                    ref_lp0 = _compute_ref_logprobs(runtime, inp_d0, attn_d0, sampled_ids0)

                    rl_buf = {
                        "inp": inp,
                        "attn": attn,
                        "rmask": rmask,
                        "group_rewards": group_rewards,
                        "cls": cls,
                        "teacher_cache": teacher_cache,
                        "old_lp": old_lp0.detach().to("cpu"),
                        "ref_lp": ref_lp0.detach().to("cpu"),
                    }
                    rl_buf_uses = 0
                    rl_round += 1

                assert rl_buf is not None
                t_u0 = perf_counter()
                inp_d = rl_buf["inp"].to(dev)
                attn_d = rl_buf["attn"].to(dev)
                rmask_d = rl_buf["rmask"].to(dev)
                group_rewards = rl_buf["group_rewards"]
                cls = rl_buf["cls"]
                teacher_cache = rl_buf["teacher_cache"]
                old_lp = rl_buf["old_lp"].to(dev)
                ref_lp = rl_buf["ref_lp"].to(dev)
                sampled_ids = inp_d[:, 1:]
                rl_buf_uses += 1

                s_logits = _forward_logits(runtime, inp_d, attn_d)[:, :-1, :]
                log_p_s = F.log_softmax(s_logits.float(), dim=-1)
                cur_lp = log_p_s.gather(-1, sampled_ids.unsqueeze(-1)).squeeze(-1)
                mask_f = rmask_d.float()

                # Strict de-conflict: mixed -> pure CISPO + CW-NSR; all_wrong -> selective Analytic 33-bucket RSTG.
                zero = s_logits.sum() * 0.0
                rl_loss = zero
                cw_nsr_loss = zero
                mixed_idx: list[int] = []
                for g_i in cls.mixed_indices:
                    mixed_idx.extend(range(g_i * cfg.rl_draws, (g_i + 1) * cfg.rl_draws))
                if mixed_idx:
                    idx_t = torch.tensor(mixed_idx, dtype=torch.long, device=dev)
                    adv_all = compute_dr_grpo_advantages(group_rewards, device=dev)
                    adv_m = adv_all[idx_t].unsqueeze(-1)
                    cur_m, old_m, m_m = cur_lp[idx_t], old_lp[idx_t], mask_f[idx_t]
                    ratio = (cur_m - old_m).clamp(-10.0, 10.0).exp()
                    weight = ratio.detach().clamp(min=max(1e-3, 1.0 - cfg.rl_clip_eps), max=1.0 + cfg.rl_clip_eps)
                    rl_loss = (-(weight * cur_m * adv_m) * m_m).sum() / m_m.sum().clamp_min(1.0)
                    if cfg.cw_nsr_weight > 0.0:
                        flat_r = torch.tensor([r for grp in group_rewards for r in grp], dtype=torch.float32, device=dev)
                        neg_m = (flat_r[idx_t] < 0.5).float().unsqueeze(-1)
                        if bool((neg_m * m_m).sum().item() > 0):
                            cw_nsr_loss = (cur_m.detach().exp() * cur_m * neg_m * m_m).sum() / (neg_m * m_m).sum().clamp_min(1.0)

                lambda_rstg = phase_gate.lambda_rstg if phase_gate is not None else cfg.base_lambda_rstg
                teacher_loss = zero
                if cls.all_wrong_count > 0 and teacher_cache is not None and lambda_rstg > 0.0:
                    aw_idx: list[int] = []
                    for g_i in cls.all_wrong_indices:
                        aw_idx.extend(range(g_i * cfg.rl_draws, (g_i + 1) * cfg.rl_draws))
                    sl = teacher_cache.slice_batch(aw_idx, device=dev)
                    aw_logits = s_logits[aw_idx]
                    aw_mask = sl["response_mask"]

                    if cfg.use_apex_evo:
                        # Killer 1: Fork-Point Causal RSTG weighting (mean(w) == 1.0).
                        fw_res = self.fork_weighter.compute_weights(
                            aw_logits, sl["sampled_teacher_logprobs"], aw_mask
                        )
                        token_weights = fw_res.weights
                        fork_rel_positions.extend(fw_res.fork_rel_positions)
                        fork_window_shares.append(fw_res.fork_window_weight_share)
                        if fw_res.mean_window_to_tail_ratio > 0.0:
                            fork_win_tail_ratios.append(fw_res.mean_window_to_tail_ratio)
                    else:
                        token_weights = compute_high_entropy_divergence_mask(
                            aw_logits,
                            aw_mask,
                            sampled_ids=sl["sampled_ids"],
                            sampled_teacher_logprobs=sl["sampled_teacher_logprobs"],
                            focus_quantile=0.5,
                        )

                    # Zero-variance Analytic 33rd Tail-Bucket Reverse-KL weighted by RSTG token weights!
                    teacher_loss = analytic_tail_bucket_reverse_kl_loss(
                        aw_logits,
                        sl["topk_ids"],
                        sl["topk_teacher_logprobs"],
                        mask=token_weights,
                        reduction="mean",
                    )

                kl_per_tok = low_variance_kl(cur_lp, ref_lp)
                kl_loss = (kl_per_tok * mask_f).sum() / mask_f.sum().clamp_min(1.0)
                mean_kl = float(kl_loss.detach().item())

                if mean_kl > cfg.kl_redline:
                    kl_redline_skips += 1
                    optimizer.zero_grad(set_to_none=True)
                else:
                    total_loss = (
                        rl_loss
                        + cfg.cw_nsr_weight * cw_nsr_loss
                        + float(lambda_rstg) * teacher_loss
                        + cfg.kl_beta * kl_loss
                    )
                    if total_loss.requires_grad:
                        optimizer.zero_grad(set_to_none=True)
                        total_loss.backward()
                        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, scheduler.current_clip_norm).item())
                        optimizer.step()
                        scheduler.step(grad_norm=grad_norm)
                _sync(dev)
                update_sec += perf_counter() - t_u0
                steps_executed += 1

                if phase_gate is not None:
                    phase_gate.observe_and_decide(
                        step,
                        mixed_ratio=cls.mixed_ratio,
                        all_wrong_ratio=cls.all_wrong_ratio,
                    )

            # #29 CosineWarmupOnlineBOScheduler validation window + 0.0 bit-exact best-snapshot tracking.
            if scheduler.is_validation_step() and step + 1 < cfg.total_steps:
                val_nll = evaluate_val_nll(runtime, dataset.val_tasks)
                win_dt = perf_counter() - win_t0
                win_t0 = perf_counter()
                if val_nll < best_val_nll:
                    best_val_nll = float(val_nll)
                    best_snap = snapshot_trainable_params(params)
                dec_bo = scheduler.observe_validation(val_nll, window_wall_sec=win_dt)
                if dec_bo.rolled_back:
                    drift = restore_trainable_params(params, best_snap)
                    max_rollback_drift = max(max_rollback_drift, drift)
                if dec_bo.should_stop and step >= static_phase1_steps + 4:
                    break

        # Final validation check: ensure we finish at the exact best-validation snapshot (0.0 drift!).
        final_val_nll = evaluate_val_nll(runtime, dataset.val_tasks)
        if final_val_nll > best_val_nll:
            drift = restore_trainable_params(params, best_snap)
            max_rollback_drift = max(max_rollback_drift, drift)

        final_metrics = evaluate_fused_three_axis(
            runtime,
            dataset,
            eval_seed=seed * 31 + 99,
            max_new_tokens=cfg.max_new_tokens,
            pass_k=cfg.eval_pass_k,
            frozen_lm_nll=frozen_lm_nll,
            return_item_records=True,
        )
        item_records = final_metrics.pop("_item_records", None)
        if post_phase1_metrics is None:
            post_phase1_metrics = dict(final_metrics)

        out: dict[str, Any] = {
            "seed": int(seed),
            "steps_executed": int(steps_executed),
            "phase_switch_step": phase_switch_step if phase_switch_step is not None else static_phase1_steps,
            "post_phase1_opd": post_phase1_metrics,
            "post_phase2_final": final_metrics,
            "metrics": final_metrics,
            "_item_records": item_records,
            "all_wrong_group_ratio": round(all_wrong_groups / float(max(total_groups, 1)), 6),
            "mixed_group_ratio": round(mixed_groups / float(max(total_groups, 1)), 6),
            "all_right_group_ratio": round(all_right_groups / float(max(total_groups, 1)), 6),
            "rstg_triggered_groups": int(rstg_triggered_groups),
            "kl_redline_skips": int(kl_redline_skips),
            "max_rollback_weight_drift": float(max_rollback_drift),
            "best_val_nll": round(best_val_nll, 6),
            "peak_memory_bytes": _peak_mem_bytes(dev),
            "wall_seconds": round(perf_counter() - t_start, 4),
            "timing_breakdown": {
                "rollout_sec": round(rollout_sec, 4),
                "teacher_swap_sec": round(teacher_scorer.swap_seconds, 4),
                "teacher_score_sec": round(teacher_scorer.score_seconds, 4),
                "update_sec": round(update_sec, 4),
            },
            "cache_bytes_written": int(teacher_scorer.cache_bytes_written),
        }
        if phase_gate is not None:
            out["apex_evo_diagnostics"] = {
                **phase_gate.summary(),
                "mean_fork_token_rel_pos": round(
                    sum(fork_rel_positions) / max(len(fork_rel_positions), 1), 6
                ),
                "fork_window_weight_share": round(
                    sum(fork_window_shares) / max(len(fork_window_shares), 1), 6
                ),
                "mean_window_to_tail_ratio": round(
                    sum(fork_win_tail_ratios) / max(len(fork_win_tail_ratios), 1), 6
                ),
            }
        return out


def _run_sft_steps(
    runtime: Any,
    params: Sequence[torch.nn.Parameter],
    optimizer: torch.optim.Optimizer,
    tasks: Sequence[FusedTask],
    *,
    steps: int,
    batch_size: int = 4,
    clip_norm: float = 1.0,
) -> float:
    dev = runtime.device
    pad_id = _pad_token_id(runtime)
    t0 = perf_counter()
    n = len(tasks)
    for step in range(steps):
        chunk = [tasks[(step * batch_size + j) % n] for j in range(min(batch_size, n))]
        p_ids = [runtime.encode_prompt(t.prompt) for t in chunk]
        c_ids = [runtime.encode_completion(t.solution) for t in chunk]
        inp, attn, rmask, p_lens = _collate_encoded(p_ids, c_ids, pad_id=pad_id)
        inp_d, attn_d, rmask_d = inp.to(dev), attn.to(dev), rmask.to(dev)
        logits = _forward_logits(runtime, inp_d, attn_d)
        verify_shift_and_mask_alignment(logits, inp_d, rmask_d, prompt_lengths=p_lens, sampled_ids=inp_d[:, 1:])
        ce = F.cross_entropy(
            logits[:, :-1, :].float().reshape(-1, logits.shape[-1]),
            inp_d[:, 1:].reshape(-1),
            reduction="none",
        ).reshape(inp_d[:, 1:].shape)
        loss = (ce * rmask_d.float()).sum() / rmask_d.float().sum().clamp_min(1.0)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, clip_norm)
        optimizer.step()
    _sync(dev)
    return perf_counter() - t0


def _run_offpolicy_kd_steps(
    runtime: Any,
    params: Sequence[torch.nn.Parameter],
    optimizer: torch.optim.Optimizer,
    teacher_scorer: Any,
    tasks: Sequence[FusedTask],
    *,
    steps: int,
    topk: int = 32,
    forward_weight: float = 0.60,
    batch_size: int = 4,
    clip_norm: float = 1.0,
) -> float:
    dev = runtime.device
    pad_id = _pad_token_id(runtime)
    t0 = perf_counter()
    p_ids = [runtime.encode_prompt(t.prompt) for t in tasks]
    c_ids = [runtime.encode_completion(t.solution) for t in tasks]
    inp_all, attn_all, rmask_all, p_lens_all = _collate_encoded(p_ids, c_ids, pad_id=pad_id)
    # Pre-score the teacher solutions into compact Analytic 33-bucket cache in chunks.
    caches: list[tuple[StagedOPDCache, torch.Tensor, list[int]]] = []
    for start in range(0, len(tasks), batch_size):
        end = min(start + batch_size, len(tasks))
        c = teacher_scorer.score_to_cache(
            inp_all[start:end],
            attn_all[start:end],
            rmask_all[start:end],
            p_lens_all[start:end],
            topk=topk,
            logprob_dtype=torch.bfloat16,
        )
        caches.append((c, attn_all[start:end], p_lens_all[start:end]))

    for step in range(steps):
        c, attn_c, p_lens_c = caches[step % len(caches)]
        sl = c.slice_batch(list(range(c.num_sequences)), device=dev)
        inp_d = sl["input_ids"]
        attn_d = attn_c.to(dev)
        logits = _forward_logits(runtime, inp_d, attn_d)
        verify_shift_and_mask_alignment(
            logits, inp_d, sl["response_mask"], prompt_lengths=p_lens_c, sampled_ids=sl["sampled_ids"]
        )
        loss = hybrid_opd_tail_bucket_loss(
            logits[:, :-1, :],
            sl["topk_ids"],
            sl["topk_teacher_logprobs"],
            mask=sl["response_mask"],
            forward_weight=forward_weight,
            reduction="mean",
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, clip_norm)
        optimizer.step()
    _sync(dev)
    return perf_counter() - t0


def _run_standard_cispo_steps(
    runtime: Any,
    params: Sequence[torch.nn.Parameter],
    optimizer: torch.optim.Optimizer,
    tasks: Sequence[FusedTask],
    *,
    steps: int,
    seed: int,
    prompts_per_rollout: int = 2,
    draws: int = 4,
    updates_per_rollout: int = 2,
    clip_eps: float = 0.25,
    kl_beta: float = 0.04,
    max_new_tokens: int = 14,
    temperature: float = 0.75,
    top_p: float = 0.95,
    clip_norm: float = 1.0,
) -> dict[str, Any]:
    dev = runtime.device
    pad_id = _pad_token_id(runtime)
    t0 = perf_counter()
    total_groups = 0
    all_wrong_groups = 0
    mixed_groups = 0
    n = len(tasks)
    buf: dict[str, Any] | None = None
    buf_uses = 0
    rnd = 0
    for _step in range(steps):
        if buf is None or buf_uses >= updates_per_rollout:
            chunk = [tasks[(rnd * prompts_per_rollout + i) % n] for i in range(min(prompts_per_rollout, n))]
            gens = runtime.generate(
                [t.prompt for t in chunk],
                draws=draws,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed * 9973 + rnd * 101 + 7,
                use_cache=True,
            )
            group_rewards: list[list[float]] = []
            for g_i, task in enumerate(chunk):
                group_rewards.append(
                    [1.0 if verify_fused_answer(task, gens[g_i * draws + d].text)["correct"] else 0.0 for d in range(draws)]
                )
            cls = classify_rollout_groups(group_rewards, group_size=draws)
            total_groups += cls.total_groups
            all_wrong_groups += cls.all_wrong_count
            mixed_groups += cls.mixed_count

            p_ids = [list(g.prompt_ids) for g in gens]
            c_ids = [list(g.completion_ids) if g.completion_ids else [pad_id] for g in gens]
            inp, attn, rmask, _ = _collate_encoded(p_ids, c_ids, pad_id=pad_id)
            inp_d0, attn_d0 = inp.to(dev), attn.to(dev)
            sampled_ids0 = inp_d0[:, 1:]
            with torch.no_grad():
                old_lp0 = (
                    F.log_softmax(_forward_logits(runtime, inp_d0, attn_d0)[:, :-1, :].float(), dim=-1)
                    .gather(-1, sampled_ids0.unsqueeze(-1))
                    .squeeze(-1)
                )
            ref_lp0 = _compute_ref_logprobs(runtime, inp_d0, attn_d0, sampled_ids0)
            buf = {
                "inp": inp,
                "attn": attn,
                "rmask": rmask,
                "group_rewards": group_rewards,
                "old_lp": old_lp0.detach().to("cpu"),
                "ref_lp": ref_lp0.detach().to("cpu"),
            }
            buf_uses = 0
            rnd += 1

        assert buf is not None
        inp_d = buf["inp"].to(dev)
        attn_d = buf["attn"].to(dev)
        rmask_d = buf["rmask"].to(dev)
        sampled_ids = inp_d[:, 1:]
        old_lp = buf["old_lp"].to(dev)
        ref_lp = buf["ref_lp"].to(dev)
        group_rewards = buf["group_rewards"]
        buf_uses += 1

        logits = _forward_logits(runtime, inp_d, attn_d)[:, :-1, :].float()
        cur_lp = F.log_softmax(logits, dim=-1).gather(-1, sampled_ids.unsqueeze(-1)).squeeze(-1)
        mask_f = rmask_d.float()
        adv = compute_dr_grpo_advantages(group_rewards, device=dev).unsqueeze(-1)
        ratio = (cur_lp - old_lp).clamp(-10.0, 10.0).exp()
        weight = ratio.detach().clamp(min=max(1e-3, 1.0 - clip_eps), max=1.0 + clip_eps)
        rl_loss = (-(weight * cur_lp * adv) * mask_f).sum() / mask_f.sum().clamp_min(1.0)
        kl_loss = (low_variance_kl(cur_lp, ref_lp) * mask_f).sum() / mask_f.sum().clamp_min(1.0)
        total_loss = rl_loss + kl_beta * kl_loss
        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(params, clip_norm)
        optimizer.step()
    _sync(dev)
    return {
        "wall_seconds": perf_counter() - t0,
        "all_wrong_group_ratio": round(all_wrong_groups / float(max(total_groups, 1)), 6),
        "mixed_group_ratio": round(mixed_groups / float(max(total_groups, 1)), 6),
    }


def _run_tt_opd_only_steps(
    runtime: Any,
    params: Sequence[torch.nn.Parameter],
    optimizer: torch.optim.Optimizer,
    teacher_scorer: Any,
    tasks: Sequence[FusedTask],
    *,
    steps: int,
    seed: int,
    topk: int = 32,
    prompts_per_rollout: int = 4,
    updates_per_rollout: int = 2,
    max_new_tokens: int = 24,
    temperature: float = 0.75,
    top_p: float = 0.95,
    clip_norm: float = 1.0,
) -> float:
    dev = runtime.device
    pad_id = _pad_token_id(runtime)
    t0 = perf_counter()
    n = len(tasks)
    cache: StagedOPDCache | None = None
    attn_c: torch.Tensor | None = None
    p_lens_c: list[int] | None = None
    uses = 0
    rnd = 0
    for step in range(steps):
        if cache is None or uses >= updates_per_rollout:
            chunk = [tasks[(rnd * prompts_per_rollout + i) % n] for i in range(min(prompts_per_rollout, n))]
            gens = runtime.generate(
                [t.prompt for t in chunk],
                draws=1,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed * 8191 + step * 73 + 3,
                use_cache=True,
            )
            p_ids = [list(g.prompt_ids) for g in gens]
            c_ids = [list(g.completion_ids) if g.completion_ids else [pad_id] for g in gens]
            inp, attn, rmask, p_lens = _collate_encoded(p_ids, c_ids, pad_id=pad_id)
            cache = teacher_scorer.score_to_cache(
                inp, attn, rmask, p_lens, topk=topk, logprob_dtype=torch.bfloat16
            )
            attn_c, p_lens_c, uses = attn, p_lens, 0
            rnd += 1

        assert cache is not None and attn_c is not None and p_lens_c is not None
        sl = cache.slice_batch(list(range(cache.num_sequences)), device=dev)
        inp_d = sl["input_ids"]
        attn_d = attn_c.to(dev)
        logits = _forward_logits(runtime, inp_d, attn_d)
        verify_shift_and_mask_alignment(
            logits, inp_d, sl["response_mask"], prompt_lengths=p_lens_c, sampled_ids=sl["sampled_ids"]
        )
        # Zero-variance Analytic 33rd Tail-Bucket Reverse-KL for pure TT-OPD arm4.
        loss = analytic_tail_bucket_reverse_kl_loss(
            logits[:, :-1, :],
            sl["topk_ids"],
            sl["topk_teacher_logprobs"],
            mask=sl["response_mask"],
            reduction="mean",
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, clip_norm)
        optimizer.step()
        uses += 1
    _sync(dev)
    return perf_counter() - t0


def _run_biased_renorm_topk_steps(
    runtime: Any,
    params: Sequence[torch.nn.Parameter],
    optimizer: torch.optim.Optimizer,
    teacher_scorer: Any,
    tasks: Sequence[FusedTask],
    *,
    steps: int,
    seed: int,
    topk: int = 32,
    prompts_per_rollout: int = 4,
    updates_per_rollout: int = 2,
    max_new_tokens: int = 14,
    temperature: float = 0.75,
    top_p: float = 0.95,
    clip_norm: float = 1.0,
) -> float:
    """Matched-budget student-prefix distillation using biased renormalized top-k Reverse-KL."""
    dev = runtime.device
    pad_id = _pad_token_id(runtime)
    t0 = perf_counter()
    n = len(tasks)
    cache: StagedOPDCache | None = None
    attn_c: torch.Tensor | None = None
    p_lens_c: list[int] | None = None
    uses = 0
    rnd = 0
    for step in range(steps):
        if cache is None or uses >= updates_per_rollout:
            chunk = [tasks[(rnd * prompts_per_rollout + i) % n] for i in range(min(prompts_per_rollout, n))]
            gens = runtime.generate(
                [t.prompt for t in chunk],
                draws=1,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed * 8191 + step * 73 + 3,
                use_cache=True,
            )
            p_ids = [list(g.prompt_ids) for g in gens]
            c_ids = [list(g.completion_ids) if g.completion_ids else [pad_id] for g in gens]
            inp, attn, rmask, p_lens = _collate_encoded(p_ids, c_ids, pad_id=pad_id)
            cache = teacher_scorer.score_to_cache(
                inp, attn, rmask, p_lens, topk=topk, logprob_dtype=torch.bfloat16
            )
            attn_c, p_lens_c, uses = attn, p_lens, 0
            rnd += 1

        assert cache is not None and attn_c is not None and p_lens_c is not None
        sl = cache.slice_batch(list(range(cache.num_sequences)), device=dev)
        inp_d = sl["input_ids"]
        attn_d = attn_c.to(dev)
        logits = _forward_logits(runtime, inp_d, attn_d)
        verify_shift_and_mask_alignment(
            logits, inp_d, sl["response_mask"], prompt_lengths=p_lens_c, sampled_ids=sl["sampled_ids"]
        )
        loss = biased_renorm_topk_reverse_kl_loss(
            logits[:, :-1, :],
            sl["topk_ids"],
            sl["topk_teacher_logprobs"],
            mask=sl["response_mask"],
            reduction="mean",
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, clip_norm)
        optimizer.step()
        uses += 1
    _sync(dev)
    return perf_counter() - t0


def _run_sparse_logit_sampling_acl25_steps(
    runtime: Any,
    params: Sequence[torch.nn.Parameter],
    optimizer: torch.optim.Optimizer,
    teacher_scorer: Any,
    tasks: Sequence[FusedTask],
    *,
    steps: int,
    seed: int,
    topk: int = 32,
    prompts_per_rollout: int = 4,
    updates_per_rollout: int = 2,
    max_new_tokens: int = 14,
    temperature: float = 0.75,
    top_p: float = 0.95,
    clip_norm: float = 1.0,
) -> float:
    """Matched-budget student-prefix distillation using Sparse Logit Sampling (Anshumann et al., ACL 2025 Oral).

    Draws K=topk sparse tokens per position from the student distribution with RLOO variance reduction
    and queries the frozen teacher only at those K sampled token IDs (identical K=32 budget).
    """
    dev = runtime.device
    pad_id = _pad_token_id(runtime)
    t0 = perf_counter()
    n = len(tasks)
    gen = torch.Generator(device="cpu").manual_seed(seed * 7919 + 19)
    buf: dict[str, Any] | None = None
    uses = 0
    rnd = 0
    for step in range(steps):
        if buf is None or uses >= updates_per_rollout:
            chunk = [tasks[(rnd * prompts_per_rollout + i) % n] for i in range(min(prompts_per_rollout, n))]
            gens = runtime.generate(
                [t.prompt for t in chunk],
                draws=1,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed * 8191 + step * 73 + 3,
                use_cache=True,
            )
            p_ids = [list(g.prompt_ids) for g in gens]
            c_ids = [list(g.completion_ids) if g.completion_ids else [pad_id] for g in gens]
            inp, attn, rmask, p_lens = _collate_encoded(p_ids, c_ids, pad_id=pad_id)
            with torch.no_grad():
                s_logits0 = _forward_logits(runtime, inp.to(dev), attn.to(dev))[:, :-1, :].float()
                sparse_ids, prop_lp = sample_sparse_logit_proposal(s_logits0, num_samples=topk, generator=gen)
            teacher_sparse_lp = teacher_scorer.score_sparse_ids(inp, attn, sparse_ids.to("cpu"))
            buf = {
                "inp": inp,
                "attn": attn,
                "rmask": rmask,
                "p_lens": p_lens,
                "sparse_ids": sparse_ids.to("cpu"),
                "prop_lp": prop_lp.to("cpu", dtype=torch.bfloat16),
                "teacher_sparse_lp": teacher_sparse_lp,
            }
            uses = 0
            rnd += 1

        assert buf is not None
        inp_d = buf["inp"].to(dev)
        attn_d = buf["attn"].to(dev)
        rmask_d = buf["rmask"].to(dev)
        logits = _forward_logits(runtime, inp_d, attn_d)
        verify_shift_and_mask_alignment(
            logits, inp_d, rmask_d, prompt_lengths=buf["p_lens"], sampled_ids=inp_d[:, 1:]
        )
        loss = sparse_logit_sampling_acl25_loss(
            logits[:, :-1, :],
            buf["sparse_ids"].to(dev),
            buf["teacher_sparse_lp"].to(dev, dtype=torch.float32),
            buf["prop_lp"].to(dev, dtype=torch.float32),
            mask=rmask_d,
            kl_direction="reverse",
            proposal_source="student",
            use_rloo_baseline=True,
            max_importance_weight=5.0,
            reduction="mean",
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, clip_norm)
        optimizer.step()
        uses += 1
    _sync(dev)
    return perf_counter() - t0


def _mean_std(vals: Sequence[float]) -> dict[str, float]:
    xs = [float(v) for v in vals]
    if not xs:
        return {"mean": 0.0, "std": 0.0}
    return {
        "mean": round(float(mean(xs)), 6),
        "std": round(float(stdev(xs)), 6) if len(xs) > 1 else 0.0,
    }


def _compare_pair(
    cand_agg: dict[str, dict[str, float]],
    base_agg: dict[str, dict[str, float]],
) -> dict[str, Any]:
    deltas: dict[str, float] = {}
    wins = 0
    losses = 0
    ties = 0
    for metric, higher in METRIC_HIGHER_IS_BETTER.items():
        cm = cand_agg[metric]["mean"]
        bm = base_agg[metric]["mean"]
        d = round(cm - bm, 6)
        deltas[metric] = d
        improved = d > 1e-6 if higher else d < -1e-6
        worse = d < -1e-6 if higher else d > 1e-6
        if improved:
            wins += 1
        elif worse:
            losses += 1
        else:
            ties += 1
    id_p1_delta = deltas["heldout_id_pass_at_1"]
    id_nll_delta = deltas["heldout_id_nll"]
    lm_ok = cand_agg["delta_lm_nll"]["mean"] <= base_agg["delta_lm_nll"]["mean"] + 0.05
    verdict = "WIN" if (id_p1_delta > 0.0 or (abs(id_p1_delta) <= 1e-6 and id_nll_delta < -0.01)) and lm_ok else (
        "TIE" if abs(id_p1_delta) <= 1e-6 and abs(id_nll_delta) <= 0.01 else "LOSS"
    )
    return {
        "verdict": verdict,
        "metric_wins": wins,
        "metric_losses": losses,
        "metric_ties": ties,
        "deltas": deltas,
    }


def train_strong_teacher_adapter(
    runtime: Any,
    dataset: FusedDatasetBundle,
    *,
    steps: int = 56,
    lr: float = 3.0e-2,
    rank: int = 8,
    alpha: float = 16.0,
    seed: int = 777,
    max_new_tokens: int = 14,
    frozen_lm_nll: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train a frozen strong domain teacher LoRA on the strictly 0-overlap `teacher_pretrain` split."""
    t0 = perf_counter()
    params = runtime.start_adapter(rank=rank, alpha=alpha, seed=seed)
    opt = _make_adafactor_autoclip(params, lr=lr, weight_decay=0.01)
    _run_sft_steps(runtime, params, opt, dataset.teacher_pretrain, steps=steps, batch_size=4)
    teacher_eval = evaluate_fused_three_axis(
        runtime,
        dataset,
        eval_seed=777,
        max_new_tokens=max_new_tokens,
        pass_k=4,
        frozen_lm_nll=frozen_lm_nll,
    )
    teacher_factors = runtime.export_factors()
    runtime.restore_base()
    teacher_info = {
        "source": "disjoint_teacher_pretrain_lora_rank8",
        "teacher_pretrain_tasks": len(dataset.teacher_pretrain),
        "teacher_train_steps": int(steps),
        "teacher_train_wall_sec": round(perf_counter() - t0, 4),
        "metrics": teacher_eval,
    }
    return teacher_factors, teacher_info


def _summarize_arm_confidence_intervals(
    runs: Sequence[dict[str, Any]],
    item_records_by_seed: Sequence[dict[str, Any]],
    *,
    seed_offset: int = 0,
) -> dict[str, Any]:
    """Compute 95% Wilson CI (for accuracy proportions) and 95% Bootstrap CI (2,000 resamples)."""
    id_out: list[int] = []
    ood_out: list[int] = []
    ov_out: list[int] = []
    id_nlls: list[float] = []
    ood_nlls: list[float] = []
    for rec in item_records_by_seed:
        id_out.extend(rec["id_outcomes"])
        ood_out.extend(rec["ood_outcomes"])
        ov_out.extend(rec["overall_outcomes"])
        id_nlls.extend(rec["id_item_nlls"])
        ood_nlls.extend(rec["ood_item_nlls"])
    dlm_vals = [float(r["metrics"]["delta_lm_nll"]) for r in runs]
    return {
        "heldout_id_pass_at_1": {
            "wilson_95": wilson_ci_95(sum(id_out), len(id_out)),
            "bootstrap_95": bootstrap_ci_95(id_out, n_resamples=2000, seed=101 + seed_offset),
        },
        "ood_c_pass_at_1": {
            "wilson_95": wilson_ci_95(sum(ood_out), len(ood_out)),
            "bootstrap_95": bootstrap_ci_95(ood_out, n_resamples=2000, seed=202 + seed_offset),
        },
        "overall_pass_at_1": {
            "wilson_95": wilson_ci_95(sum(ov_out), len(ov_out)),
            "bootstrap_95": bootstrap_ci_95(ov_out, n_resamples=2000, seed=303 + seed_offset),
        },
        "heldout_id_nll": {
            "bootstrap_95": bootstrap_ci_95(id_nlls, n_resamples=2000, seed=404 + seed_offset),
        },
        "ood_c_nll": {
            "bootstrap_95": bootstrap_ci_95(ood_nlls, n_resamples=2000, seed=505 + seed_offset),
        },
        "delta_lm_nll": {
            "bootstrap_95": bootstrap_ci_95(dlm_vals, n_resamples=2000, seed=606 + seed_offset),
        },
    }


def _paired_significance_bundle(
    recs_a: Sequence[dict[str, Any]],
    recs_b: Sequence[dict[str, Any]],
    *,
    seed: int = 0,
) -> dict[str, Any]:
    id_a, id_b = [], []
    ood_a, ood_b = [], []
    ov_a, ov_b = [], []
    nll_a, nll_b = [], []
    for ra, rb in zip(recs_a, recs_b, strict=True):
        id_a.extend(ra["id_outcomes"])
        id_b.extend(rb["id_outcomes"])
        ood_a.extend(ra["ood_outcomes"])
        ood_b.extend(rb["ood_outcomes"])
        ov_a.extend(ra["overall_outcomes"])
        ov_b.extend(rb["overall_outcomes"])
        nll_a.extend(ra["id_item_nlls"])
        nll_b.extend(rb["id_item_nlls"])
    return {
        "heldout_id_pass_at_1": {
            "mcnemar": paired_mcnemar_test(id_a, id_b),
            "bootstrap_diff_95": paired_bootstrap_diff_ci_95(id_a, id_b, n_resamples=2000, seed=seed + 11),
        },
        "ood_c_pass_at_1": {
            "mcnemar": paired_mcnemar_test(ood_a, ood_b),
            "bootstrap_diff_95": paired_bootstrap_diff_ci_95(ood_a, ood_b, n_resamples=2000, seed=seed + 22),
        },
        "overall_pass_at_1": {
            "mcnemar": paired_mcnemar_test(ov_a, ov_b),
            "bootstrap_diff_95": paired_bootstrap_diff_ci_95(ov_a, ov_b, n_resamples=2000, seed=seed + 33),
        },
        "heldout_id_nll": {
            "bootstrap_diff_95": paired_bootstrap_diff_ci_95(nll_a, nll_b, n_resamples=2000, seed=seed + 44),
        },
    }


def run_fused_7arm_benchmark(
    *,
    runtime: Any,
    dataset: FusedDatasetBundle | None = None,
    seeds: Sequence[int] = (0, 1, 2),
    config: FusedTrainerConfig | None = None,
    external_teacher_model: nn.Module | None = None,
    external_teacher_tokenizer: Any | None = None,
    teacher_pretrain_steps: int = 56,
    quick: bool = False,
) -> dict[str, Any]:
    """Run the 9-arm matched-budget benchmark across seeds (incl. biased renorm top-k & ACL'25 Sparse Logit Sampling)
    with N=360 held-out items (240 ID + 120 OOD), 95% Wilson & Bootstrap CIs, and paired McNemar tests.
    """
    t_all = perf_counter()
    cfg = config or FusedTrainerConfig()
    ds = dataset or build_fused_dataset(quick=quick)

    t_tok = external_teacher_tokenizer if external_teacher_tokenizer is not None else runtime.tokenizer
    tok_audit = audit_teacher_student_alignment(
        t_tok,
        runtime.tokenizer,
        [t.prompt for t in ds.train_tasks[:4]],
    )

    runtime.restore_base()
    _clear_device_cache(runtime.device)
    frozen_base_eval = evaluate_fused_three_axis(
        runtime,
        ds,
        eval_seed=0,
        max_new_tokens=cfg.max_new_tokens,
        pass_k=cfg.eval_pass_k,
        frozen_lm_nll=None,
        return_item_records=True,
    )
    frozen_item_records = frozen_base_eval.pop("_item_records")
    frozen_lm_nll = float(frozen_base_eval["lm_test_nll"])
    print(
        f"[fused-9arm] Frozen student baseline (N={frozen_base_eval['overall_total']}): "
        f"ID P@1={frozen_base_eval['heldout_id_pass_at_1']:.3f} OOD P@1={frozen_base_eval['ood_c_pass_at_1']:.3f} "
        f"Overall P@1={frozen_base_eval['overall_pass_at_1']:.3f} ID NLL={frozen_base_eval['heldout_id_nll']:.3f} "
        f"LM NLL={frozen_lm_nll:.3f}",
        flush=True,
    )

    teacher_factors: dict[str, Any] | None = None
    if external_teacher_model is not None:
        teacher_info: dict[str, Any] = {"source": "external_hf_teacher_model"}
    else:
        teacher_factors, teacher_info = train_strong_teacher_adapter(
            runtime,
            ds,
            steps=teacher_pretrain_steps,
            rank=cfg.lora_rank,
            alpha=cfg.lora_alpha,
            max_new_tokens=cfg.max_new_tokens,
            frozen_lm_nll=frozen_lm_nll,
        )
        tm = teacher_info["metrics"]
        print(
            f"[fused-9arm] Frozen strong teacher ({teacher_pretrain_steps} steps on disjoint split): "
            f"ID P@1={tm['heldout_id_pass_at_1']:.3f} OOD P@1={tm['ood_c_pass_at_1']:.3f} "
            f"Overall P@1={tm['overall_pass_at_1']:.3f} ID NLL={tm['heldout_id_nll']:.3f} "
            f"({teacher_info['teacher_train_wall_sec']:.1f}s)",
            flush=True,
        )

    def _make_scorer():
        if external_teacher_model is not None:
            return ExternalModelTeacherScorer(external_teacher_model, runtime)
        assert teacher_factors is not None
        return AdapterSwapTeacherScorer(runtime, teacher_factors)

    per_arm_runs: dict[str, list[dict[str, Any]]] = {name: [] for name in ARM_NAMES_9}
    per_arm_item_records: dict[str, list[dict[str, Any]]] = {name: [] for name in ARM_NAMES_9}
    p1_steps = max(1, int(round(cfg.total_steps * cfg.phase1_ratio)))
    p2_steps = max(1, cfg.total_steps - p1_steps)

    for seed in seeds:
        lora_seed = int(seed) * 10007 + 42

        # Arm 0: Frozen student baseline.
        runtime.restore_base()
        _clear_device_cache(runtime.device)
        t0 = perf_counter()
        per_arm_runs["arm0_frozen_student"].append(
            {
                "seed": int(seed),
                "steps_executed": 0,
                "metrics": dict(frozen_base_eval),
                "max_rollback_weight_drift": 0.0,
                "wall_seconds": round(perf_counter() - t0, 4),
            }
        )
        per_arm_item_records["arm0_frozen_student"].append(frozen_item_records)

        # Arm 1: 35% Teacher answer SFT -> 65% Standard CISPO.
        runtime.restore_base()
        _clear_device_cache(runtime.device)
        t0 = perf_counter()
        params = runtime.start_adapter(rank=cfg.lora_rank, alpha=cfg.lora_alpha, seed=lora_seed)
        opt = _make_adafactor_autoclip(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        _run_sft_steps(runtime, params, opt, ds.train_tasks, steps=p1_steps, batch_size=4, clip_norm=cfg.clip_norm)
        p1_m = evaluate_fused_three_axis(
            runtime,
            ds,
            eval_seed=int(seed) * 31 + 17,
            max_new_tokens=cfg.max_new_tokens,
            pass_k=cfg.eval_pass_k,
            frozen_lm_nll=frozen_lm_nll,
            include_pass_k=False,
            max_items_per_split=24,
        )
        rl_stat = _run_standard_cispo_steps(
            runtime,
            params,
            opt,
            ds.train_tasks,
            steps=p2_steps,
            seed=int(seed),
            prompts_per_rollout=cfg.rl_prompts_per_rollout,
            draws=cfg.rl_draws,
            updates_per_rollout=cfg.rl_updates_per_rollout,
            clip_eps=cfg.rl_clip_eps,
            kl_beta=cfg.kl_beta,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.sample_temperature,
            top_p=cfg.top_p,
            clip_norm=cfg.clip_norm,
        )
        m1 = evaluate_fused_three_axis(
            runtime,
            ds,
            eval_seed=int(seed) * 31 + 99,
            max_new_tokens=cfg.max_new_tokens,
            pass_k=cfg.eval_pass_k,
            frozen_lm_nll=frozen_lm_nll,
            return_item_records=True,
        )
        per_arm_item_records["arm1_teacher_sft_then_rl"].append(m1.pop("_item_records"))
        w1 = round(perf_counter() - t0, 4)
        print(
            f"[seed {seed}] arm1_teacher_sft_then_rl done ({w1:.1f}s) | ID={m1['heldout_id_pass_at_1']:.3f} "
            f"OOD={m1['ood_c_pass_at_1']:.3f} Overall={m1['overall_pass_at_1']:.3f} NLL={m1['heldout_id_nll']:.3f}",
            flush=True,
        )
        per_arm_runs["arm1_teacher_sft_then_rl"].append(
            {
                "seed": int(seed),
                "steps_executed": cfg.total_steps,
                "post_phase1_opd": p1_m,
                "post_phase2_final": m1,
                "metrics": m1,
                "all_wrong_group_ratio": rl_stat["all_wrong_group_ratio"],
                "rstg_triggered_groups": 0,
                "max_rollback_weight_drift": 0.0,
                "peak_memory_bytes": _peak_mem_bytes(runtime.device),
                "wall_seconds": w1,
            }
        )

        # Arm 2: 35% Off-policy Analytic 33-bucket KD -> 65% Standard CISPO.
        runtime.restore_base()
        _clear_device_cache(runtime.device)
        t0 = perf_counter()
        params = runtime.start_adapter(rank=cfg.lora_rank, alpha=cfg.lora_alpha, seed=lora_seed)
        opt = _make_adafactor_autoclip(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        sc2 = _make_scorer()
        _run_offpolicy_kd_steps(
            runtime,
            params,
            opt,
            sc2,
            ds.train_tasks,
            steps=p1_steps,
            topk=cfg.topk,
            forward_weight=cfg.opd_forward_weight,
            batch_size=4,
            clip_norm=cfg.clip_norm,
        )
        p1_m2 = evaluate_fused_three_axis(
            runtime,
            ds,
            eval_seed=int(seed) * 31 + 17,
            max_new_tokens=cfg.max_new_tokens,
            pass_k=cfg.eval_pass_k,
            frozen_lm_nll=frozen_lm_nll,
            include_pass_k=False,
            max_items_per_split=24,
        )
        rl_stat2 = _run_standard_cispo_steps(
            runtime,
            params,
            opt,
            ds.train_tasks,
            steps=p2_steps,
            seed=int(seed),
            prompts_per_rollout=cfg.rl_prompts_per_rollout,
            draws=cfg.rl_draws,
            updates_per_rollout=cfg.rl_updates_per_rollout,
            clip_eps=cfg.rl_clip_eps,
            kl_beta=cfg.kl_beta,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.sample_temperature,
            top_p=cfg.top_p,
            clip_norm=cfg.clip_norm,
        )
        m2 = evaluate_fused_three_axis(
            runtime,
            ds,
            eval_seed=int(seed) * 31 + 99,
            max_new_tokens=cfg.max_new_tokens,
            pass_k=cfg.eval_pass_k,
            frozen_lm_nll=frozen_lm_nll,
            return_item_records=True,
        )
        per_arm_item_records["arm2_offpolicy_kd_then_rl"].append(m2.pop("_item_records"))
        w2 = round(perf_counter() - t0, 4)
        print(
            f"[seed {seed}] arm2_offpolicy_kd_then_rl done ({w2:.1f}s) | ID={m2['heldout_id_pass_at_1']:.3f} "
            f"OOD={m2['ood_c_pass_at_1']:.3f} Overall={m2['overall_pass_at_1']:.3f} NLL={m2['heldout_id_nll']:.3f}",
            flush=True,
        )
        per_arm_runs["arm2_offpolicy_kd_then_rl"].append(
            {
                "seed": int(seed),
                "steps_executed": cfg.total_steps,
                "post_phase1_opd": p1_m2,
                "post_phase2_final": m2,
                "metrics": m2,
                "all_wrong_group_ratio": rl_stat2["all_wrong_group_ratio"],
                "rstg_triggered_groups": 0,
                "max_rollback_weight_drift": 0.0,
                "cache_bytes_written": int(sc2.cache_bytes_written),
                "peak_memory_bytes": _peak_mem_bytes(runtime.device),
                "wall_seconds": w2,
            }
        )

        # Arm 3: 100% Direct standard CISPO/Dr.GRPO only.
        runtime.restore_base()
        _clear_device_cache(runtime.device)
        t0 = perf_counter()
        params = runtime.start_adapter(rank=cfg.lora_rank, alpha=cfg.lora_alpha, seed=lora_seed)
        opt = _make_adafactor_autoclip(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        rl_stat3 = _run_standard_cispo_steps(
            runtime,
            params,
            opt,
            ds.train_tasks,
            steps=cfg.total_steps,
            seed=int(seed),
            prompts_per_rollout=cfg.rl_prompts_per_rollout,
            draws=cfg.rl_draws,
            updates_per_rollout=cfg.rl_updates_per_rollout,
            clip_eps=cfg.rl_clip_eps,
            kl_beta=cfg.kl_beta,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.sample_temperature,
            top_p=cfg.top_p,
            clip_norm=cfg.clip_norm,
        )
        m3 = evaluate_fused_three_axis(
            runtime,
            ds,
            eval_seed=int(seed) * 31 + 99,
            max_new_tokens=cfg.max_new_tokens,
            pass_k=cfg.eval_pass_k,
            frozen_lm_nll=frozen_lm_nll,
            return_item_records=True,
        )
        per_arm_item_records["arm3_direct_rl_only"].append(m3.pop("_item_records"))
        w3 = round(perf_counter() - t0, 4)
        print(
            f"[seed {seed}] arm3_direct_rl_only done ({w3:.1f}s) | ID={m3['heldout_id_pass_at_1']:.3f} "
            f"OOD={m3['ood_c_pass_at_1']:.3f} Overall={m3['overall_pass_at_1']:.3f} NLL={m3['heldout_id_nll']:.3f}",
            flush=True,
        )
        per_arm_runs["arm3_direct_rl_only"].append(
            {
                "seed": int(seed),
                "steps_executed": cfg.total_steps,
                "metrics": m3,
                "all_wrong_group_ratio": rl_stat3["all_wrong_group_ratio"],
                "rstg_triggered_groups": 0,
                "max_rollback_weight_drift": 0.0,
                "peak_memory_bytes": _peak_mem_bytes(runtime.device),
                "wall_seconds": w3,
            }
        )

        # Arm Biased Renorm Top-K (100% staged student-prefix biased renormalized top-32 Reverse-KL).
        runtime.restore_base()
        _clear_device_cache(runtime.device)
        t0 = perf_counter()
        params = runtime.start_adapter(rank=cfg.lora_rank, alpha=cfg.lora_alpha, seed=lora_seed)
        opt = _make_adafactor_autoclip(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        sc_b = _make_scorer()
        _run_biased_renorm_topk_steps(
            runtime,
            params,
            opt,
            sc_b,
            ds.train_tasks,
            steps=cfg.total_steps,
            seed=int(seed),
            topk=cfg.topk,
            prompts_per_rollout=cfg.opd_prompts_per_rollout,
            updates_per_rollout=cfg.opd_updates_per_rollout,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.sample_temperature,
            top_p=cfg.top_p,
            clip_norm=cfg.clip_norm,
        )
        mb = evaluate_fused_three_axis(
            runtime,
            ds,
            eval_seed=int(seed) * 31 + 99,
            max_new_tokens=cfg.max_new_tokens,
            pass_k=cfg.eval_pass_k,
            frozen_lm_nll=frozen_lm_nll,
            return_item_records=True,
        )
        per_arm_item_records["arm_biased_renorm_topk"].append(mb.pop("_item_records"))
        wb = round(perf_counter() - t0, 4)
        print(
            f"[seed {seed}] arm_biased_renorm_topk done ({wb:.1f}s) | ID={mb['heldout_id_pass_at_1']:.3f} "
            f"OOD={mb['ood_c_pass_at_1']:.3f} Overall={mb['overall_pass_at_1']:.3f} NLL={mb['heldout_id_nll']:.3f}",
            flush=True,
        )
        per_arm_runs["arm_biased_renorm_topk"].append(
            {
                "seed": int(seed),
                "steps_executed": cfg.total_steps,
                "metrics": mb,
                "all_wrong_group_ratio": 0.0,
                "rstg_triggered_groups": 0,
                "max_rollback_weight_drift": 0.0,
                "cache_bytes_written": int(sc_b.cache_bytes_written),
                "peak_memory_bytes": _peak_mem_bytes(runtime.device),
                "wall_seconds": wb,
            }
        )

        # Arm Sparse Logit Sampling (Anshumann et al., ACL 2025 Oral; matched K=32 budget).
        runtime.restore_base()
        _clear_device_cache(runtime.device)
        t0 = perf_counter()
        params = runtime.start_adapter(rank=cfg.lora_rank, alpha=cfg.lora_alpha, seed=lora_seed)
        opt = _make_adafactor_autoclip(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        sc_sls = _make_scorer()
        _run_sparse_logit_sampling_acl25_steps(
            runtime,
            params,
            opt,
            sc_sls,
            ds.train_tasks,
            steps=cfg.total_steps,
            seed=int(seed),
            topk=cfg.topk,
            prompts_per_rollout=cfg.opd_prompts_per_rollout,
            updates_per_rollout=cfg.opd_updates_per_rollout,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.sample_temperature,
            top_p=cfg.top_p,
            clip_norm=cfg.clip_norm,
        )
        msls = evaluate_fused_three_axis(
            runtime,
            ds,
            eval_seed=int(seed) * 31 + 99,
            max_new_tokens=cfg.max_new_tokens,
            pass_k=cfg.eval_pass_k,
            frozen_lm_nll=frozen_lm_nll,
            return_item_records=True,
        )
        per_arm_item_records["arm_sparse_logit_sampling_acl25"].append(msls.pop("_item_records"))
        wsls = round(perf_counter() - t0, 4)
        print(
            f"[seed {seed}] arm_sparse_logit_sampling_acl25 done ({wsls:.1f}s) | ID={msls['heldout_id_pass_at_1']:.3f} "
            f"OOD={msls['ood_c_pass_at_1']:.3f} Overall={msls['overall_pass_at_1']:.3f} NLL={msls['heldout_id_nll']:.3f}",
            flush=True,
        )
        per_arm_runs["arm_sparse_logit_sampling_acl25"].append(
            {
                "seed": int(seed),
                "steps_executed": cfg.total_steps,
                "metrics": msls,
                "all_wrong_group_ratio": 0.0,
                "rstg_triggered_groups": 0,
                "max_rollback_weight_drift": 0.0,
                "cache_bytes_written": int(sc_sls.cache_bytes_written),
                "peak_memory_bytes": _peak_mem_bytes(runtime.device),
                "wall_seconds": wsls,
            }
        )

        # Arm 4: 100% Pure student-prefix Analytic 33-bucket TT-OPD only (no RL).
        runtime.restore_base()
        _clear_device_cache(runtime.device)
        t0 = perf_counter()
        params = runtime.start_adapter(rank=cfg.lora_rank, alpha=cfg.lora_alpha, seed=lora_seed)
        opt = _make_adafactor_autoclip(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        sc4 = _make_scorer()
        _run_tt_opd_only_steps(
            runtime,
            params,
            opt,
            sc4,
            ds.train_tasks,
            steps=cfg.total_steps,
            seed=int(seed),
            topk=cfg.topk,
            prompts_per_rollout=cfg.opd_prompts_per_rollout,
            updates_per_rollout=cfg.opd_updates_per_rollout,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.sample_temperature,
            top_p=cfg.top_p,
            clip_norm=cfg.clip_norm,
        )
        m4 = evaluate_fused_three_axis(
            runtime,
            ds,
            eval_seed=int(seed) * 31 + 99,
            max_new_tokens=cfg.max_new_tokens,
            pass_k=cfg.eval_pass_k,
            frozen_lm_nll=frozen_lm_nll,
            return_item_records=True,
        )
        per_arm_item_records["arm4_tt_opd_only"].append(m4.pop("_item_records"))
        w4 = round(perf_counter() - t0, 4)
        print(
            f"[seed {seed}] arm4_tt_opd_only done ({w4:.1f}s) | ID={m4['heldout_id_pass_at_1']:.3f} "
            f"OOD={m4['ood_c_pass_at_1']:.3f} Overall={m4['overall_pass_at_1']:.3f} NLL={m4['heldout_id_nll']:.3f}",
            flush=True,
        )
        per_arm_runs["arm4_tt_opd_only"].append(
            {
                "seed": int(seed),
                "steps_executed": cfg.total_steps,
                "metrics": m4,
                "all_wrong_group_ratio": 0.0,
                "rstg_triggered_groups": 0,
                "max_rollback_weight_drift": 0.0,
                "cache_bytes_written": int(sc4.cache_bytes_written),
                "peak_memory_bytes": _peak_mem_bytes(runtime.device),
                "wall_seconds": w4,
            }
        )

        # Arm 5: Standard FusedOPDRSTGTrainer (static 35%/65% + high-entropy Analytic 33-bucket RSTG + BO guardrail).
        runtime.restore_base()
        _clear_device_cache(runtime.device)
        params = runtime.start_adapter(rank=cfg.lora_rank, alpha=cfg.lora_alpha, seed=lora_seed)
        cfg5 = FusedTrainerConfig(**{**asdict(cfg), "use_apex_evo": False})
        res5 = FusedOPDRSTGTrainer(cfg5).train(
            runtime=runtime,
            params=params,
            teacher_scorer=_make_scorer(),
            dataset=ds,
            seed=int(seed),
            frozen_lm_nll=frozen_lm_nll,
        )
        per_arm_item_records["arm5_fused_opd_rstg_bo"].append(res5.pop("_item_records"))
        print(
            f"[seed {seed}] arm5_fused_opd_rstg_bo done ({res5['wall_seconds']:.1f}s) | "
            f"ID={res5['metrics']['heldout_id_pass_at_1']:.3f} OOD={res5['metrics']['ood_c_pass_at_1']:.3f} "
            f"Overall={res5['metrics']['overall_pass_at_1']:.3f} NLL={res5['metrics']['heldout_id_nll']:.3f} "
            f"RSTG={res5['rstg_triggered_groups']}",
            flush=True,
        )
        per_arm_runs["arm5_fused_opd_rstg_bo"].append(res5)

        # Arm 6: APEX-EVO (ForkPointCausalWeighter + calibrated DynamicPhaseGate + BO guardrail).
        runtime.restore_base()
        _clear_device_cache(runtime.device)
        params = runtime.start_adapter(rank=cfg.lora_rank, alpha=cfg.lora_alpha, seed=lora_seed)
        cfg6 = FusedTrainerConfig(**{**asdict(cfg), "use_apex_evo": True})
        res6 = FusedOPDRSTGTrainer(cfg6).train(
            runtime=runtime,
            params=params,
            teacher_scorer=_make_scorer(),
            dataset=ds,
            seed=int(seed),
            frozen_lm_nll=frozen_lm_nll,
        )
        per_arm_item_records["arm6_apex_evo_fork_gate"].append(res6.pop("_item_records"))
        print(
            f"[seed {seed}] arm6_apex_evo_fork_gate done ({res6['wall_seconds']:.1f}s) | "
            f"ID={res6['metrics']['heldout_id_pass_at_1']:.3f} OOD={res6['metrics']['ood_c_pass_at_1']:.3f} "
            f"Overall={res6['metrics']['overall_pass_at_1']:.3f} NLL={res6['metrics']['heldout_id_nll']:.3f} "
            f"sw={res6['phase_switch_step']} relapse={res6['apex_evo_diagnostics']['relapse_trigger_count']}",
            flush=True,
        )
        per_arm_runs["arm6_apex_evo_fork_gate"].append(res6)

    runtime.restore_base()
    _clear_device_cache(runtime.device)

    # Aggregate 3-seed means/stds, 95% Wilson CIs, and 95% Bootstrap CIs (2,000 resamples).
    aggregated: dict[str, dict[str, Any]] = {}
    for arm_idx, arm_name in enumerate(ARM_NAMES_9):
        runs = per_arm_runs[arm_name]
        agg_metrics = {m: _mean_std([r["metrics"][m] for r in runs]) for m in METRIC_HIGHER_IS_BETTER}
        ci_summary = _summarize_arm_confidence_intervals(
            runs, per_arm_item_records[arm_name], seed_offset=arm_idx * 97
        )
        entry: dict[str, Any] = {
            "metrics": agg_metrics,
            "confidence_intervals_95": ci_summary,
            "mean_wall_seconds": round(mean(r["wall_seconds"] for r in runs), 4),
            "max_rollback_weight_drift": max(float(r.get("max_rollback_weight_drift", 0.0)) for r in runs),
        }
        if "post_phase1_opd" in runs[0]:
            entry["post_phase1_opd_mean"] = {
                m: _mean_std([r["post_phase1_opd"][m] for r in runs]) for m in METRIC_HIGHER_IS_BETTER
            }
            entry["phase2_jump_id_pass_at_1"] = round(
                agg_metrics["heldout_id_pass_at_1"]["mean"]
                - entry["post_phase1_opd_mean"]["heldout_id_pass_at_1"]["mean"],
                6,
            )
        if "all_wrong_group_ratio" in runs[0]:
            entry["mean_all_wrong_group_ratio"] = round(
                mean(float(r.get("all_wrong_group_ratio", 0.0)) for r in runs), 6
            )
            entry["total_rstg_triggered_groups"] = int(sum(int(r.get("rstg_triggered_groups", 0)) for r in runs))
        if arm_name == "arm6_apex_evo_fork_gate":
            entry["apex_evo_summary"] = {
                "phase_switch_steps": [int(r["phase_switch_step"]) for r in runs],
                "total_relapse_trigger_count": int(sum(r["apex_evo_diagnostics"]["relapse_trigger_count"] for r in runs)),
                "mean_fork_token_rel_pos": round(
                    mean(r["apex_evo_diagnostics"]["mean_fork_token_rel_pos"] for r in runs), 6
                ),
                "mean_fork_window_weight_share": round(
                    mean(r["apex_evo_diagnostics"]["fork_window_weight_share"] for r in runs), 6
                ),
                "mean_window_to_tail_ratio": round(
                    mean(r["apex_evo_diagnostics"]["mean_window_to_tail_ratio"] for r in runs), 6
                ),
            }
        aggregated[arm_name] = entry

    baselines = (
        "arm1_teacher_sft_then_rl",
        "arm2_offpolicy_kd_then_rl",
        "arm3_direct_rl_only",
        "arm_biased_renorm_topk",
        "arm_sparse_logit_sampling_acl25",
        "arm4_tt_opd_only",
    )
    key_paired_comparisons = (
        ("arm4_tt_opd_only", "arm_sparse_logit_sampling_acl25"),
        ("arm4_tt_opd_only", "arm_biased_renorm_topk"),
        ("arm4_tt_opd_only", "arm1_teacher_sft_then_rl"),
        ("arm4_tt_opd_only", "arm3_direct_rl_only"),
        ("arm5_fused_opd_rstg_bo", "arm_sparse_logit_sampling_acl25"),
        ("arm5_fused_opd_rstg_bo", "arm_biased_renorm_topk"),
        ("arm5_fused_opd_rstg_bo", "arm1_teacher_sft_then_rl"),
        ("arm5_fused_opd_rstg_bo", "arm3_direct_rl_only"),
        ("arm6_apex_evo_fork_gate", "arm5_fused_opd_rstg_bo"),
        ("arm6_apex_evo_fork_gate", "arm_sparse_logit_sampling_acl25"),
        ("arm6_apex_evo_fork_gate", "arm_biased_renorm_topk"),
        ("arm6_apex_evo_fork_gate", "arm1_teacher_sft_then_rl"),
        ("arm6_apex_evo_fork_gate", "arm3_direct_rl_only"),
        ("arm6_apex_evo_fork_gate", "arm4_tt_opd_only"),
    )
    paired_significance = {
        f"{a}_vs_{b}": _paired_significance_bundle(
            per_arm_item_records[a], per_arm_item_records[b], seed=1000 + idx * 53
        )
        for idx, (a, b) in enumerate(key_paired_comparisons)
    }

    litmus_verdicts = {
        "arm4_analytic_tail_vs_sparse_baselines": {
            b: _compare_pair(aggregated["arm4_tt_opd_only"]["metrics"], aggregated[b]["metrics"])
            for b in ("arm_biased_renorm_topk", "arm_sparse_logit_sampling_acl25", "arm1_teacher_sft_then_rl", "arm3_direct_rl_only")
        },
        "arm5_vs_baselines": {
            b: _compare_pair(aggregated["arm5_fused_opd_rstg_bo"]["metrics"], aggregated[b]["metrics"])
            for b in baselines
        },
        "arm6_vs_arm5": _compare_pair(
            aggregated["arm6_apex_evo_fork_gate"]["metrics"],
            aggregated["arm5_fused_opd_rstg_bo"]["metrics"],
        ),
        "arm6_vs_baselines": {
            b: _compare_pair(aggregated["arm6_apex_evo_fork_gate"]["metrics"], aggregated[b]["metrics"])
            for b in baselines
        },
        "paired_significance_tests": paired_significance,
    }

    return {
        "protocol": "fused_opd_rstg_9arm_matched_budget_benchmark",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(runtime.device),
        "dtype": str(getattr(runtime, "dtype", "float32")),
        "seeds": [int(s) for s in seeds],
        "eval_item_counts": {
            "heldout_id_test": len(ds.heldout_id_test),
            "heldout_ood_test": len(ds.heldout_ood_test),
            "overall_heldout_total": len(ds.heldout_id_test) + len(ds.heldout_ood_test),
            "pooled_overall_observations_across_seeds": (len(ds.heldout_id_test) + len(ds.heldout_ood_test)) * len(seeds),
        },
        "config": asdict(cfg),
        "tokenizer_audit": tok_audit.to_dict(),
        "dataset_overlap_audit": ds.overlap_audit,
        "dataset_split_manifest": ds.split_manifest,
        "teacher_reference": teacher_info,
        "aggregated": aggregated,
        "litmus_verdicts": litmus_verdicts,
        "per_seed_runs": per_arm_runs,
        "total_wall_seconds": round(perf_counter() - t_all, 4),
    }


def verify_distinct_adapter_gradient_parity(
    *,
    runtime: Any,
    dataset: FusedDatasetBundle | None = None,
    teacher_pretrain_steps: int = 56,
    topk: int = 32,
    mc_samples: int = 256,
    seed: int = 0,
) -> dict[str, Any]:
    """Heterogeneous teacher-student gradient parity audit without synthetic logit noise.

    Teacher: domain LoRA trained on disjoint `teacher_pretrain` split.
    Student: un-finetuned frozen base `Qwen/Qwen3.5-0.8B` evaluated on held-out Domain A+B tasks.
    Measures genuine within-tail KL divergence and compares exact full-vocab Reverse-KL against
    biased top-k, ACL'25 Sparse Logit Sampling (teacher & on-policy RLOO proposals), TT-OPD MC,
    and zero-variance Analytic 33rd Tail-Bucket KL.
    """
    ds = dataset or build_fused_dataset(quick=True)
    dev = runtime.device
    pad_id = _pad_token_id(runtime)

    runtime.restore_base()
    base_lm_nll = evaluate_fused_three_axis(
        runtime, ds, eval_seed=seed, max_new_tokens=14, include_pass_k=False
    )["lm_test_nll"]
    teacher_factors, teacher_info = train_strong_teacher_adapter(
        runtime,
        ds,
        steps=teacher_pretrain_steps,
        rank=8,
        alpha=16.0,
        seed=777,
        max_new_tokens=14,
        frozen_lm_nll=float(base_lm_nll),
    )

    probe_tasks = ds.heldout_id_test[:4]
    p_ids = [runtime.encode_prompt(t.prompt) for t in probe_tasks]
    c_ids = [runtime.encode_completion(t.solution) for t in probe_tasks]
    inp, attn, rmask, p_lens = _collate_encoded(p_ids, c_ids, pad_id=pad_id)
    inp_d, attn_d, rmask_d = inp.to(dev), attn.to(dev), rmask.to(dev)

    # 1. Student logits: completely un-finetuned frozen base model (ZERO synthetic noise).
    runtime.restore_base()
    with torch.no_grad():
        s_logits_full = _forward_logits(runtime, inp_d, attn_d)
        student_base_logits = s_logits_full[:, :-1, :].float().detach()

    # 2. Teacher logits: trained strong domain LoRA installed on the same base.
    runtime.start_adapter(rank=8, alpha=16.0, seed=0)
    with torch.no_grad():
        for name, adapter in runtime._adapters.items():
            tf = teacher_factors[name]
            adapter.a.copy_(tf.a.to(device=adapter.a.device, dtype=adapter.a.dtype))
            adapter.b.copy_(tf.b.to(device=adapter.b.device, dtype=adapter.b.dtype))
            adapter.enabled = True
        t_logits_full = _forward_logits(runtime, inp_d, attn_d)
        teacher_logits = t_logits_full[:, :-1, :].float().detach()
    runtime.restore_base()

    verify_shift_and_mask_alignment(
        teacher_logits, inp_d, rmask_d, prompt_lengths=p_lens, sampled_ids=inp_d[:, 1:]
    )

    lm_head = getattr(runtime.model, "lm_head", None)
    if lm_head is None and hasattr(runtime.model, "get_output_embeddings"):
        lm_head = runtime.model.get_output_embeddings()
    w_out = (
        lm_head.weight.detach().float().to(dev)
        if (lm_head is not None and hasattr(lm_head, "weight") and lm_head.weight.shape[0] == teacher_logits.shape[-1])
        else None
    )

    parity = _evaluate_parity_from_logits(
        student_base_logits=student_base_logits,
        teacher_logits=teacher_logits,
        rmask=rmask_d,
        sampled_reference_ids=inp_d[:, 1:],
        topk=topk,
        mc_samples=mc_samples,
        seed=seed,
        w_out=w_out,
        regime_name="distinct_adapter_parity",
        optimistic_upper_bound=False,
        perturbation_description="trained_disjoint_domain_lora_teacher_vs_unfinetuned_base_student",
    )
    parity["teacher_adapter_summary"] = teacher_info
    return parity
