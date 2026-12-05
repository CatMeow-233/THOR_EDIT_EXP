"""Single-GPU Synchronous Staged 3-Arm OPD Litmus Runner, --chain-rl, and Real-Model TT-OPD Grad Parity."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import math
import re
from time import perf_counter
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rstg_grpo import RSTGCISPOConfig, RSTGCISPOTrainer
from .tokenizer_audit import (
    audit_teacher_student_alignment,
    build_shifted_response_mask,
    verify_shift_and_mask_alignment,
)
from .tt_opd import (
    StagedOPDCache,
    analytic_tail_bucket_reverse_kl_loss,
    biased_renorm_topk_reverse_kl_loss,
    estimate_bytes_per_million_tokens,
    exact_full_vocab_reverse_kl_loss,
    forward_kl_topk_tail_loss,
    hybrid_opd_tail_bucket_loss,
    sample_sparse_logit_proposal,
    sparse_logit_sampling_acl25_loss,
    tt_opd_unbiased_reverse_kl_loss,
)


@dataclass(frozen=True)
class MathProblem:
    """Deterministic arithmetic/math problem with exact verifiable integer answer."""

    problem_id: str
    prompt: str
    answer: str
    teacher_solution: str


def build_default_math_splits() -> tuple[list[MathProblem], list[MathProblem], list[str]]:
    """Deterministic zero-overlap train/eval math splits and fixed old-capability LM NLL texts."""
    train_specs = [
        ("tr_01", 12, 7, "+"),
        ("tr_02", 25, 13, "+"),
        ("tr_03", 19, 8, "-"),
        ("tr_04", 34, 15, "-"),
        ("tr_05", 6, 7, "*"),
        ("tr_06", 9, 8, "*"),
        ("tr_07", 41, 19, "+"),
        ("tr_08", 52, 24, "-"),
        ("tr_09", 11, 6, "*"),
        ("tr_10", 37, 14, "+"),
        ("tr_11", 48, 17, "-"),
        ("tr_12", 8, 9, "*"),
    ]
    eval_specs = [
        ("ev_01", 14, 9, "+"),
        ("ev_02", 29, 16, "+"),
        ("ev_03", 33, 18, "-"),
        ("ev_04", 45, 27, "-"),
        ("ev_05", 7, 8, "*"),
        ("ev_06", 12, 5, "*"),
        ("ev_07", 56, 23, "+"),
        ("ev_08", 61, 29, "-"),
    ]

    def _make(specs: list[tuple[str, int, int, str]]) -> list[MathProblem]:
        out: list[MathProblem] = []
        for pid, a, b, op in specs:
            ans = a + b if op == "+" else (a - b if op == "-" else a * b)
            prompt = f"Solve step by step and end with #### <number>.\nQuestion: What is {a} {op} {b}?\nAnswer:"
            sol = f" {a} {op} {b} = {ans}. #### {ans}"
            out.append(MathProblem(problem_id=pid, prompt=prompt, answer=str(ans), teacher_solution=sol))
        return out

    lm_texts = [
        "Gradient-based optimization updates model weights using first-order derivatives to minimize empirical risk.",
        "Knowledge distillation transfers dark knowledge from a larger teacher distribution into a compact student.",
        "Reinforcement learning balances exploration of diverse trajectories against exploitation of high-reward policies.",
        "Careful tokenizer alignment prevents silent one-token shift errors in autoregressive sequence training.",
    ]
    return _make(train_specs), _make(eval_specs), lm_texts


_NUM_RE = re.compile(r"####\s*(-?\d+)|(-?\d+)(?!.*\d)")


def extract_math_answer(text: str) -> str | None:
    """Extract canonical integer answer after `####` or fallback to the last integer in text."""
    m = re.search(r"####\s*(-?\d+)", text)
    if m:
        return m.group(1)
    nums = re.findall(r"-?\d+", text)
    return nums[-1] if nums else None


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _empty_device_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def _reset_peak_memory(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _peak_memory_bytes(device: torch.device, model: nn.Module | None = None) -> int:
    if device.type == "cuda":
        return int(torch.cuda.max_memory_allocated(device))
    if device.type == "mps":
        if hasattr(torch.mps, "current_allocated_memory"):
            return int(torch.mps.current_allocated_memory())
    if model is not None:
        return int(sum(p.numel() * p.element_size() for p in model.parameters()))
    return 0


def _model_logits(model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
    kwargs: dict[str, Any] = {"input_ids": input_ids}
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    try:
        out = model(**kwargs)
    except TypeError:
        out = model(input_ids)
    return out.logits if hasattr(out, "logits") else out


def _encode_text(tokenizer: Any, text: str) -> list[int]:
    if hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            ids = tokenizer.encode(text)
        return [int(x) for x in ids]
    res = tokenizer(text, add_special_tokens=False)["input_ids"]
    if isinstance(res, torch.Tensor):
        res = res.tolist()
    if res and isinstance(res[0], list):
        res = res[0]
    return [int(x) for x in res]


def _decode_ids(tokenizer: Any, ids: Sequence[int]) -> str:
    if hasattr(tokenizer, "decode"):
        try:
            return str(tokenizer.decode(list(ids), skip_special_tokens=True))
        except TypeError:
            return str(tokenizer.decode(list(ids)))
    return " ".join(str(x) for x in ids)


def _pad_id(tokenizer: Any) -> int:
    pid = getattr(tokenizer, "pad_token_id", None)
    if pid is not None:
        return int(pid)
    eid = getattr(tokenizer, "eos_token_id", None)
    return int(eid) if eid is not None else 0


@torch.no_grad()
def sample_sequences(
    model: nn.Module,
    prompt_ids_list: Sequence[list[int]],
    *,
    max_new_tokens: int,
    temperature: float,
    eos_token_id: int | None,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> tuple[list[list[int]], list[list[float]]]:
    """Autoregressive sampling returning generated token IDs and behavior log-probabilities."""
    model.eval()
    completions: list[list[int]] = []
    behavior_lps: list[list[float]] = []

    for p_ids in prompt_ids_list:
        cur = torch.tensor([p_ids], dtype=torch.long, device=device)
        gen_ids: list[int] = []
        gen_lps: list[float] = []
        for _ in range(max_new_tokens):
            logits = _model_logits(model, cur)[:, -1, :].float()
            log_probs = F.log_softmax(logits, dim=-1)
            if temperature <= 0.0:
                next_tok = int(log_probs.argmax(dim=-1).item())
                lp = float(log_probs[0, next_tok].item())
            else:
                scaled = F.log_softmax(logits / float(temperature), dim=-1)
                probs = scaled.exp().to("cpu")
                next_tok = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
                lp = float(log_probs[0, next_tok].item())
            gen_ids.append(next_tok)
            gen_lps.append(lp)
            next_t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            cur = torch.cat([cur, next_t], dim=1)
            if eos_token_id is not None and next_tok == eos_token_id:
                break
        completions.append(gen_ids)
        behavior_lps.append(gen_lps)
    return completions, behavior_lps


def _collate_prompt_completions(
    prompt_ids_list: Sequence[list[int]],
    completion_ids_list: Sequence[list[int]],
    *,
    pad_token_id: int,
    behavior_lps_list: Sequence[list[float]] | None = None,
) -> dict[str, Any]:
    seqs = [list(p) + list(c) for p, c in zip(prompt_ids_list, completion_ids_list)]
    prompt_lens = [len(p) for p in prompt_ids_list]
    total_lens = [len(s) for s in seqs]
    max_len = max(max(total_lens), 2)
    batch = len(seqs)

    input_ids = torch.full((batch, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch, max_len), dtype=torch.long)
    beh_tensor = torch.zeros((batch, max_len - 1), dtype=torch.float32) if behavior_lps_list is not None else None

    for b, (seq, p_len, tot_len) in enumerate(zip(seqs, prompt_lens, total_lens)):
        input_ids[b, :tot_len] = torch.tensor(seq, dtype=torch.long)
        attention_mask[b, :tot_len] = 1
        if beh_tensor is not None and behavior_lps_list is not None:
            lps = behavior_lps_list[b]
            start = p_len - 1
            for offset, lp in enumerate(lps):
                if start + offset < max_len - 1:
                    beh_tensor[b, start + offset] = float(lp)

    response_mask = build_shifted_response_mask(max_len, prompt_lens, total_lens)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "response_mask": response_mask,
        "prompt_lengths": prompt_lens,
        "total_lengths": total_lens,
        "behavior_logprobs": beh_tensor,
    }


@torch.no_grad()
def evaluate_math_and_lm_nll(
    model: nn.Module,
    tokenizer: Any,
    eval_problems: Sequence[MathProblem],
    lm_texts: Sequence[str],
    *,
    device: torch.device,
    max_new_tokens: int = 24,
) -> dict[str, float]:
    """Evaluate held-out math exact accuracy and old-capability LM NLL."""
    model.eval()
    eos_id = getattr(tokenizer, "eos_token_id", None)
    prompt_ids = [_encode_text(tokenizer, p.prompt) for p in eval_problems]
    completions, _ = sample_sequences(
        model,
        prompt_ids,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        eos_token_id=eos_id,
        device=device,
    )
    correct = 0
    for prob, comp in zip(eval_problems, completions):
        pred = extract_math_answer(_decode_ids(tokenizer, comp))
        if pred == prob.answer:
            correct += 1
    math_acc = correct / float(max(len(eval_problems), 1))

    total_nll = 0.0
    total_tokens = 0
    for text in lm_texts:
        ids = _encode_text(tokenizer, text)
        if len(ids) < 2:
            continue
        t_ids = torch.tensor([ids], dtype=torch.long, device=device)
        logits = _model_logits(model, t_ids)[:, :-1, :].float()
        targets = t_ids[:, 1:]
        loss_sum = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
        total_nll += float(loss_sum.item())
        total_tokens += int(targets.numel())
    lm_nll = total_nll / float(max(total_tokens, 1))
    return {"heldout_math_acc": round(math_acc, 6), "lm_nll": round(lm_nll, 6)}


def _compute_distill_loss(
    kl_mode: str,
    student_logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    if kl_mode == "analytic_tail":
        return analytic_tail_bucket_reverse_kl_loss(
            student_logits,
            batch["topk_ids"],
            batch["topk_teacher_logprobs"],
            mask=batch["response_mask"],
            reduction="mean",
        )
    if kl_mode == "hybrid_tail":
        return hybrid_opd_tail_bucket_loss(
            student_logits,
            batch["topk_ids"],
            batch["topk_teacher_logprobs"],
            mask=batch["response_mask"],
            forward_weight=0.5,
            reduction="mean",
        )
    if kl_mode == "tt_reverse":
        return tt_opd_unbiased_reverse_kl_loss(
            student_logits,
            batch["sampled_ids"],
            batch["topk_ids"],
            batch["topk_teacher_logprobs"],
            batch["sampled_teacher_logprobs"],
            mask=batch["response_mask"],
            behavior_logprobs=batch.get("behavior_logprobs"),
            importance_clip=2.0,
            reduction="mean",
        )
    if kl_mode == "forward":
        return forward_kl_topk_tail_loss(
            student_logits,
            batch["topk_ids"],
            batch["topk_teacher_logprobs"],
            mask=batch["response_mask"],
            reduction="mean",
        )
    if kl_mode == "biased_topk":
        return biased_renorm_topk_reverse_kl_loss(
            student_logits,
            batch["topk_ids"],
            batch["topk_teacher_logprobs"],
            mask=batch["response_mask"],
            reduction="mean",
        )
    raise ValueError(
        f"Unsupported kl_mode '{kl_mode}'; expected 'analytic_tail', 'hybrid_tail', 'tt_reverse', 'forward', or 'biased_topk'"
    )


@dataclass(frozen=True)
class StagedLitmusConfig:
    """Configuration for the single-GPU synchronous staged 3-arm OPD + optional chained RL benchmark."""

    kl_mode: str = "tt_reverse"  # "tt_reverse", "forward", "biased_topk"
    topk: int = 32
    steps: int = 12
    refresh_rounds: int = 2
    batch_size: int = 4
    lr: float = 2e-4
    max_new_tokens: int = 16
    sample_temperature: float = 0.8
    seed: int = 0
    chain_rl: bool = False
    rl_steps: int = 4
    rl_draws: int = 4
    rl_lr: float = 1e-4
    rl_kl_redline: float = 0.35


def _score_with_teacher_staged(
    teacher_model: nn.Module,
    student_model: nn.Module,
    collated: dict[str, Any],
    *,
    topk: int,
    device: torch.device,
    logprob_dtype: torch.dtype,
) -> tuple[StagedOPDCache, float, float]:
    """Single-GPU staged swap: offload student -> load teacher -> write compact cache -> restore student."""
    swap_t0 = perf_counter()
    if device.type != "cpu":
        student_model.to("cpu")
        _empty_device_cache(device)
        teacher_model.to(device)
        _sync_device(device)
    swap_sec = perf_counter() - swap_t0

    score_t0 = perf_counter()
    teacher_model.eval()
    with torch.no_grad():
        inp = collated["input_ids"].to(device)
        attn = collated["attention_mask"].to(device)
        t_logits = _model_logits(teacher_model, inp, attn)
        verify_shift_and_mask_alignment(
            t_logits,
            inp,
            collated["response_mask"].to(device),
            prompt_lengths=collated["prompt_lengths"],
            sampled_ids=inp[:, 1:],
        )
        cache = StagedOPDCache.from_teacher_logits(
            t_logits[:, :-1, :],
            sampled_ids=inp[:, 1:],
            response_mask=collated["response_mask"],
            k=topk,
            input_ids=collated["input_ids"],
            behavior_logprobs=collated.get("behavior_logprobs"),
            logprob_dtype=logprob_dtype,
        )
        _sync_device(device)
    score_sec = perf_counter() - score_t0

    swap_t1 = perf_counter()
    if device.type != "cpu":
        teacher_model.to("cpu")
        _empty_device_cache(device)
        student_model.to(device)
        _sync_device(device)
    swap_sec += perf_counter() - swap_t1
    return cache, swap_sec, score_sec


def _run_chained_rstg_rl(
    student_model: nn.Module,
    teacher_model: nn.Module,
    tokenizer: Any,
    train_problems: Sequence[MathProblem],
    eval_problems: Sequence[MathProblem],
    lm_texts: Sequence[str],
    *,
    config: StagedLitmusConfig,
    device: torch.device,
    logprob_dtype: torch.dtype,
) -> dict[str, Any]:
    """Run identical RSTG-CISPO RL phase from any distilled endpoint (RL Starts Before RL test)."""
    t0 = perf_counter()
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = _pad_id(tokenizer)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(config.seed + 909)

    trainable_params = [p for p in student_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=config.rl_lr, weight_decay=0.0)
    trainer = RSTGCISPOTrainer(
        RSTGCISPOConfig(
            group_size=config.rl_draws,
            algo="cispo",
            kl_redline=config.rl_kl_redline,
            teacher_guidance_mode="tt_opd",
            teacher_guidance_weight=0.5,
        )
    )

    # Snapshot frozen reference logprobs helper via initial weights copy on CPU (compact for litmus).
    ref_state = {k: v.detach().to("cpu", copy=True) for k, v in student_model.state_dict().items()}

    redline_triggers = 0
    all_wrong_groups_total = 0
    mixed_groups_total = 0
    total_groups = 0

    for step in range(config.rl_steps):
        prompts_batch = [
            train_problems[(step * 2 + i) % len(train_problems)]
            for i in range(min(2, len(train_problems)))
        ]
        repeated_prompts: list[list[int]] = []
        repeated_answers: list[str] = []
        for prob in prompts_batch:
            p_ids = _encode_text(tokenizer, prob.prompt)
            for _ in range(config.rl_draws):
                repeated_prompts.append(p_ids)
                repeated_answers.append(prob.answer)

        completions, beh_lps = sample_sequences(
            student_model,
            repeated_prompts,
            max_new_tokens=config.max_new_tokens,
            temperature=config.sample_temperature,
            eos_token_id=eos_id,
            device=device,
            generator=gen,
        )
        group_rewards: list[list[float]] = []
        for g_idx in range(len(prompts_batch)):
            grp: list[float] = []
            for d in range(config.rl_draws):
                idx = g_idx * config.rl_draws + d
                pred = extract_math_answer(_decode_ids(tokenizer, completions[idx]))
                grp.append(1.0 if pred == repeated_answers[idx] else 0.0)
            group_rewards.append(grp)

        collated = _collate_prompt_completions(
            repeated_prompts, completions, pad_token_id=pad_id, behavior_lps_list=beh_lps
        )
        # Score teacher compact cache only if there is an all_wrong (0/K) group!
        has_all_wrong = any(sum(g) == 0.0 for g in group_rewards)
        cache: StagedOPDCache | None = None
        if has_all_wrong:
            cache, _, _ = _score_with_teacher_staged(
                teacher_model,
                student_model,
                collated,
                topk=config.topk,
                device=device,
                logprob_dtype=logprob_dtype,
            )

        inp = collated["input_ids"].to(device)
        attn = collated["attention_mask"].to(device)
        rmask = collated["response_mask"].to(device)
        sampled_ids = inp[:, 1:]

        # Compute old & ref logprobs cleanly.
        student_model.eval()
        with torch.no_grad():
            old_lp_all = F.log_softmax(_model_logits(student_model, inp, attn)[:, :-1, :].float(), dim=-1)
            old_lp = old_lp_all.gather(-1, sampled_ids.unsqueeze(-1)).squeeze(-1)

        cur_state = {k: v.detach().to("cpu", copy=True) for k, v in student_model.state_dict().items()}
        student_model.load_state_dict(ref_state)
        with torch.no_grad():
            ref_lp_all = F.log_softmax(_model_logits(student_model, inp, attn)[:, :-1, :].float(), dim=-1)
            ref_lp = ref_lp_all.gather(-1, sampled_ids.unsqueeze(-1)).squeeze(-1)
        student_model.load_state_dict(cur_state)

        student_model.train()
        s_logits = _model_logits(student_model, inp, attn)[:, :-1, :]
        t_kwargs: dict[str, Any] = {}
        if cache is not None:
            sl = cache.slice_batch(list(range(cache.num_sequences)), device=device)
            t_kwargs = {
                "teacher_topk_ids": sl["topk_ids"],
                "teacher_topk_logprobs": sl["topk_teacher_logprobs"],
                "teacher_sampled_logprobs": sl["sampled_teacher_logprobs"],
            }

        loss_out = trainer.compute_batch_loss(
            student_logits=s_logits,
            sampled_ids=sampled_ids,
            old_logprobs=old_lp,
            response_mask=rmask,
            group_rewards=group_rewards,
            ref_logprobs=ref_lp,
            **t_kwargs,
        )
        total_groups += loss_out.classification.total_groups
        all_wrong_groups_total += loss_out.classification.all_wrong_count
        mixed_groups_total += loss_out.classification.mixed_count
        if loss_out.kl_redline_triggered:
            redline_triggers += 1
        trainer.optimization_step(params=trainable_params, optimizer=optimizer, loss_output=loss_out)

    post_eval = evaluate_math_and_lm_nll(
        student_model,
        tokenizer,
        eval_problems,
        lm_texts,
        device=device,
        max_new_tokens=config.max_new_tokens,
    )
    return {
        "rl_steps": config.rl_steps,
        "rl_draws": config.rl_draws,
        "post_rl_heldout_math_acc": post_eval["heldout_math_acc"],
        "post_rl_lm_nll": post_eval["lm_nll"],
        "total_groups": total_groups,
        "all_wrong_groups": all_wrong_groups_total,
        "mixed_groups": mixed_groups_total,
        "kl_redline_triggers": redline_triggers,
        "rl_wall_sec": round(perf_counter() - t0, 4),
    }


def run_three_arm_staged_litmus(
    *,
    teacher_model: nn.Module,
    student_factory: Callable[[], nn.Module],
    teacher_tokenizer: Any,
    student_tokenizer: Any,
    train_problems: Sequence[MathProblem] | None = None,
    eval_problems: Sequence[MathProblem] | None = None,
    lm_texts: Sequence[str] | None = None,
    config: StagedLitmusConfig | None = None,
    device: torch.device | str = "cpu",
    logprob_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Run the synchronous staged 3-arm OPD litmus benchmark on a single GPU (or CPU mock).

    Arms:
      - Arm 1 (`teacher_answer_sft`): SFT on teacher's verified math answers.
      - Arm 2 (`teacher_answer_logit_kd`): Compact top-k logit KD on the EXACT SAME teacher answers.
      - Arm 3 (`student_prefix_opd`): Staged on-policy distillation on student self-generated prefixes
        (student rollout -> model swap -> frozen teacher scoring -> compact cache -> student update).
    """
    cfg = config or StagedLitmusConfig()
    dev = torch.device(device)
    if train_problems is None or eval_problems is None or lm_texts is None:
        tr, ev, lm = build_default_math_splits()
        train_problems = tr if train_problems is None else train_problems
        eval_problems = ev if eval_problems is None else eval_problems
        lm_texts = lm if lm_texts is None else lm_texts

    audit = audit_teacher_student_alignment(
        teacher_tokenizer,
        student_tokenizer,
        [p.prompt for p in train_problems[:4]],
    )
    pad_id = _pad_id(student_tokenizer)
    eos_id = getattr(student_tokenizer, "eos_token_id", None)

    # Pre-encode teacher verified answers once (shared identically by Arm 1 & Arm 2).
    prompt_ids_all = [_encode_text(student_tokenizer, p.prompt) for p in train_problems]
    teacher_comp_ids = [_encode_text(student_tokenizer, p.teacher_solution) for p in train_problems]
    teacher_collated = _collate_prompt_completions(prompt_ids_all, teacher_comp_ids, pad_token_id=pad_id)

    arms_out: dict[str, Any] = {}
    arm_names = ("teacher_answer_sft", "teacher_answer_logit_kd", "student_prefix_opd")

    for arm_name in arm_names:
        torch.manual_seed(cfg.seed)
        _reset_peak_memory(dev)
        arm_t0 = perf_counter()

        student = student_factory().to(dev)
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)
        if dev.type != "cpu":
            teacher_model.to("cpu")

        eval_t0 = perf_counter()
        before_eval = evaluate_math_and_lm_nll(
            student,
            student_tokenizer,
            eval_problems,
            lm_texts,
            device=dev,
            max_new_tokens=cfg.max_new_tokens,
        )
        eval_sec = perf_counter() - eval_t0

        trainable = [p for p in student.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=0.0)

        rollout_sec = 0.0
        swap_sec = 0.0
        score_sec = 0.0
        update_sec = 0.0
        cache_bytes = 0
        losses: list[float] = []

        if arm_name == "teacher_answer_sft":
            upd_t0 = perf_counter()
            student.train()
            n_tr = len(train_problems)
            for step in range(cfg.steps):
                idx = [(step * cfg.batch_size + j) % n_tr for j in range(min(cfg.batch_size, n_tr))]
                inp = teacher_collated["input_ids"][idx].to(dev)
                attn = teacher_collated["attention_mask"][idx].to(dev)
                rmask = teacher_collated["response_mask"][idx].to(dev)
                p_lens = [teacher_collated["prompt_lengths"][i] for i in idx]

                logits = _model_logits(student, inp, attn)
                verify_shift_and_mask_alignment(
                    logits, inp, rmask, prompt_lengths=p_lens, sampled_ids=inp[:, 1:]
                )
                shifted = logits[:, :-1, :].float()
                targets = inp[:, 1:]
                ce = F.cross_entropy(
                    shifted.reshape(-1, shifted.shape[-1]),
                    targets.reshape(-1),
                    reduction="none",
                ).reshape(targets.shape)
                loss = (ce * rmask.float()).sum() / rmask.float().sum().clamp_min(1.0)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                losses.append(float(loss.detach().item()))
            _sync_device(dev)
            update_sec += perf_counter() - upd_t0

        elif arm_name == "teacher_answer_logit_kd":
            cache, s_swap, s_score = _score_with_teacher_staged(
                teacher_model,
                student,
                teacher_collated,
                topk=cfg.topk,
                device=dev,
                logprob_dtype=logprob_dtype,
            )
            swap_sec += s_swap
            score_sec += s_score
            cache_bytes = cache.supervision_bytes()

            upd_t0 = perf_counter()
            student.train()
            n_tr = cache.num_sequences
            for step in range(cfg.steps):
                idx = [(step * cfg.batch_size + j) % n_tr for j in range(min(cfg.batch_size, n_tr))]
                batch = cache.slice_batch(idx, device=dev)
                inp = batch["input_ids"]
                attn = teacher_collated["attention_mask"][idx].to(dev)
                logits = _model_logits(student, inp, attn)
                verify_shift_and_mask_alignment(
                    logits,
                    inp,
                    batch["response_mask"],
                    prompt_lengths=[teacher_collated["prompt_lengths"][i] for i in idx],
                    sampled_ids=batch["sampled_ids"],
                )
                loss = _compute_distill_loss(cfg.kl_mode, logits[:, :-1, :], batch)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                losses.append(float(loss.detach().item()))
            _sync_device(dev)
            update_sec += perf_counter() - upd_t0

        elif arm_name == "student_prefix_opd":
            rounds = max(1, cfg.refresh_rounds)
            steps_per_round = max(1, math.ceil(cfg.steps / float(rounds)))
            gen = torch.Generator(device="cpu")
            gen.manual_seed(cfg.seed + 1337)
            steps_done = 0

            for _r in range(rounds):
                if steps_done >= cfg.steps:
                    break
                # Clock A: student self-generated on-policy prefixes.
                r_t0 = perf_counter()
                student_comps, beh_lps = sample_sequences(
                    student,
                    prompt_ids_all,
                    max_new_tokens=cfg.max_new_tokens,
                    temperature=cfg.sample_temperature,
                    eos_token_id=eos_id,
                    device=dev,
                    generator=gen,
                )
                _sync_device(dev)
                rollout_sec += perf_counter() - r_t0

                opd_collated = _collate_prompt_completions(
                    prompt_ids_all, student_comps, pad_token_id=pad_id, behavior_lps_list=beh_lps
                )

                # Clock B: single-GPU staged model swap + frozen teacher scoring -> compact cache.
                cache, s_swap, s_score = _score_with_teacher_staged(
                    teacher_model,
                    student,
                    opd_collated,
                    topk=cfg.topk,
                    device=dev,
                    logprob_dtype=logprob_dtype,
                )
                swap_sec += s_swap
                score_sec += s_score
                cache_bytes = max(cache_bytes, cache.supervision_bytes())

                # Clock C: student on-policy updates from compact TT-OPD cache.
                u_t0 = perf_counter()
                student.train()
                n_tr = cache.num_sequences
                for local_step in range(steps_per_round):
                    if steps_done >= cfg.steps:
                        break
                    idx = [(local_step * cfg.batch_size + j) % n_tr for j in range(min(cfg.batch_size, n_tr))]
                    batch = cache.slice_batch(idx, device=dev)
                    inp = batch["input_ids"]
                    attn = opd_collated["attention_mask"][idx].to(dev)
                    logits = _model_logits(student, inp, attn)
                    verify_shift_and_mask_alignment(
                        logits,
                        inp,
                        batch["response_mask"],
                        prompt_lengths=[opd_collated["prompt_lengths"][i] for i in idx],
                        sampled_ids=batch["sampled_ids"],
                    )
                    loss = _compute_distill_loss(cfg.kl_mode, logits[:, :-1, :], batch)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step()
                    losses.append(float(loss.detach().item()))
                    steps_done += 1
                _sync_device(dev)
                update_sec += perf_counter() - u_t0

        eval_t1 = perf_counter()
        after_eval = evaluate_math_and_lm_nll(
            student,
            student_tokenizer,
            eval_problems,
            lm_texts,
            device=dev,
            max_new_tokens=cfg.max_new_tokens,
        )
        eval_sec += perf_counter() - eval_t1
        peak_bytes = _peak_memory_bytes(dev, student)
        total_wall_sec = perf_counter() - arm_t0

        arm_record: dict[str, Any] = {
            "arm": arm_name,
            "kl_mode": "sft" if arm_name == "teacher_answer_sft" else cfg.kl_mode,
            "before_heldout_math_acc": before_eval["heldout_math_acc"],
            "heldout_math_acc": after_eval["heldout_math_acc"],
            "delta_math_acc": round(after_eval["heldout_math_acc"] - before_eval["heldout_math_acc"], 6),
            "before_lm_nll": before_eval["lm_nll"],
            "lm_nll": after_eval["lm_nll"],
            "delta_lm_nll": round(after_eval["lm_nll"] - before_eval["lm_nll"], 6),
            "initial_loss": round(losses[0], 6) if losses else None,
            "final_loss": round(losses[-1], 6) if losses else None,
            "steps_executed": len(losses),
            "cache_bytes": int(cache_bytes),
            "peak_memory_bytes": int(peak_bytes),
            "timing": {
                "student_rollout_sec": round(rollout_sec, 4),
                "model_swap_sec": round(swap_sec, 4),
                "teacher_score_sec": round(score_sec, 4),
                "student_update_sec": round(update_sec, 4),
                "eval_sec": round(eval_sec, 4),
                "total_wall_sec": round(total_wall_sec, 4),
            },
        }

        if cfg.chain_rl:
            arm_record["chained_rl"] = _run_chained_rstg_rl(
                student,
                teacher_model,
                student_tokenizer,
                train_problems,
                eval_problems,
                lm_texts,
                config=cfg,
                device=dev,
                logprob_dtype=logprob_dtype,
            )

        arms_out[arm_name] = arm_record
        del student, optimizer
        _empty_device_cache(dev)

    return {
        "protocol": "single_gpu_staged_3arm_opd_litmus",
        "device": str(dev),
        "config": {
            "kl_mode": cfg.kl_mode,
            "topk": cfg.topk,
            "steps": cfg.steps,
            "refresh_rounds": cfg.refresh_rounds,
            "batch_size": cfg.batch_size,
            "lr": cfg.lr,
            "seed": cfg.seed,
            "chain_rl": cfg.chain_rl,
        },
        "tokenizer_audit": audit.to_dict(),
        "arms": arms_out,
    }


def _grad_metrics(approx_grad: torch.Tensor, exact_grad: torch.Tensor) -> dict[str, float]:
    a = approx_grad.detach().float().reshape(-1)
    e = exact_grad.detach().float().reshape(-1)
    e_norm = float(e.norm().item())
    a_norm = float(a.norm().item())
    cos = float(F.cosine_similarity(a.unsqueeze(0), e.unsqueeze(0)).item()) if (e_norm > 0 and a_norm > 0) else 0.0
    rel_l2 = float((a - e).norm().item() / max(e_norm, 1e-12))
    return {
        "cosine_similarity": round(cos, 6),
        "relative_l2_error": round(rel_l2, 6),
        "grad_norm": round(a_norm, 6),
        "exact_grad_norm": round(e_norm, 6),
    }


def _evaluate_parity_from_logits(
    *,
    student_base_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    rmask: torch.Tensor,
    sampled_reference_ids: torch.Tensor,
    topk: int,
    mc_samples: int,
    seed: int,
    w_out: torch.Tensor | None,
    regime_name: str,
    optimistic_upper_bound: bool,
    perturbation_description: str,
) -> dict[str, Any]:
    """Compare exact full-vocab Reverse-KL against biased renorm top-k, ACL'25 Sparse Logit Sampling
    (teacher-proposal & on-policy RLOO student-proposal), TT-OPD MC, and Analytic 33rd Tail-Bucket KL
    in both full-vocab logit space and penultimate hidden space, with cross-trial gradient variance.
    """
    t0 = perf_counter()
    dev = student_base_logits.device
    b_sz, l_sz, vocab_size = student_base_logits.shape
    k_eff = min(int(topk), int(vocab_size))
    m_draws = max(1, int(mc_samples))
    active_count = int(rmask.sum().item())

    with torch.no_grad():
        log_p_t = F.log_softmax(teacher_logits, dim=-1)
        topk_t_lp, topk_ids = torch.topk(log_p_t, k=k_eff, dim=-1, largest=True, sorted=True)
        p_s_fixed = F.softmax(student_base_logits, dim=-1)
        student_tail_mass_mean = float((1.0 - p_s_fixed.gather(-1, topk_ids).sum(dim=-1))[rmask].mean().item())
        teacher_tail_mass_mean = float((1.0 - topk_t_lp.exp().sum(dim=-1))[rmask].mean().item())

    # 1. Exact full-vocab Reverse-KL (gold standard).
    z_exact = student_base_logits.clone().requires_grad_(True)
    loss_exact = exact_full_vocab_reverse_kl_loss(z_exact, teacher_logits, mask=rmask)
    grad_exact = torch.autograd.grad(loss_exact, z_exact)[0].detach()
    exact_kl_val = float(loss_exact.detach().item())

    # 2. Biased renormalized top-k Reverse-KL (deterministic, variance = 0).
    z_biased = student_base_logits.clone().requires_grad_(True)
    loss_biased = biased_renorm_topk_reverse_kl_loss(z_biased, topk_ids, topk_t_lp, mask=rmask)
    grad_biased = torch.autograd.grad(loss_biased, z_biased)[0].detach()

    # 3. Zero-variance Analytic (k + 1)-th Tail-Bucket Reverse-KL (deterministic, variance = 0).
    z_analytic = student_base_logits.clone().requires_grad_(True)
    loss_analytic = analytic_tail_bucket_reverse_kl_loss(z_analytic, topk_ids, topk_t_lp, mask=rmask)
    grad_analytic = torch.autograd.grad(loss_analytic, z_analytic)[0].detach()
    analytic_kl_val = float(loss_analytic.detach().item())
    within_tail_kl = max(0.0, exact_kl_val - analytic_kl_val)

    # Helper to accumulate MC mean and exact cross-trial gradient variance: E[||g_m - E[g]||^2] = E[||g_m||^2] - ||E[g]||^2.
    def _mc_summary(
        name: str,
        grad_first: torch.Tensor,
        grad_sum: torch.Tensor,
        sq_norm_sum: float,
        h_first: torch.Tensor | None,
        h_sum: torch.Tensor | None,
        h_sq_norm_sum: float,
        exact_g: torch.Tensor,
        exact_h: torch.Tensor | None,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
        g_mc = grad_sum / float(m_draws)
        var_logit = max(0.0, (sq_norm_sum / float(m_draws)) - float(g_mc.pow(2).sum().item()))
        rel_std_logit = math.sqrt(var_logit) / max(float(exact_g.norm().item()), 1e-12)
        m1 = {**_grad_metrics(grad_first, exact_g), "cross_trial_grad_l2_variance": round(var_logit, 8), "cross_trial_rel_std": round(rel_std_logit, 6)}
        mm = {**_grad_metrics(g_mc, exact_g), "cross_trial_grad_l2_variance": round(var_logit, 8), "cross_trial_rel_std": round(rel_std_logit, 6)}
        if exact_h is not None and h_first is not None and h_sum is not None:
            h_mc = h_sum / float(m_draws)
            var_h = max(0.0, (h_sq_norm_sum / float(m_draws)) - float(h_mc.pow(2).sum().item()))
            rel_std_h = math.sqrt(var_h) / max(float(exact_h.norm().item()), 1e-12)
            hm1 = {**_grad_metrics(h_first, exact_h), "cross_trial_grad_l2_variance": round(var_h, 8), "cross_trial_rel_std": round(rel_std_h, 6)}
            hmm = {**_grad_metrics(h_mc, exact_h), "cross_trial_grad_l2_variance": round(var_h, 8), "cross_trial_rel_std": round(rel_std_h, 6)}
        else:
            hm1, hmm = None, None
        return m1, mm, hm1, hmm

    h_exact = torch.matmul(grad_exact, w_out) if w_out is not None else None

    # 4. TT-OPD MC (top-k + sampled token, S=1 and S=mc).
    gen_tt = torch.Generator(device="cpu").manual_seed(seed + 2026)
    probs_s_cpu = p_s_fixed.to("cpu").reshape(-1, vocab_size)
    tt_sum = torch.zeros_like(grad_exact)
    tt_first: torch.Tensor | None = None
    tt_sq_sum = 0.0
    tt_h_sum = torch.zeros_like(h_exact) if h_exact is not None else None
    tt_h_first: torch.Tensor | None = None
    tt_h_sq_sum = 0.0
    tt_losses: list[float] = []
    tail_hit_count = 0

    for _m in range(m_draws):
        draws_flat = torch.multinomial(probs_s_cpu, num_samples=1, generator=gen_tt).squeeze(-1)
        s_ids_m = draws_flat.reshape(b_sz, l_sz).to(device=dev, dtype=torch.long)
        s_t_lp_m = log_p_t.gather(-1, s_ids_m.unsqueeze(-1)).squeeze(-1)
        tail_hit_count += int(((~(topk_ids == s_ids_m.unsqueeze(-1)).any(dim=-1)) & rmask).sum().item())

        z_tt = student_base_logits.clone().requires_grad_(True)
        l_tt = tt_opd_unbiased_reverse_kl_loss(z_tt, s_ids_m, topk_ids, topk_t_lp, s_t_lp_m, mask=rmask)
        g_m = torch.autograd.grad(l_tt, z_tt)[0].detach()
        if tt_first is None:
            tt_first = g_m
        tt_sum.add_(g_m)
        tt_sq_sum += float(g_m.pow(2).sum().item())
        tt_losses.append(float(l_tt.detach().item()))
        if w_out is not None and tt_h_sum is not None:
            hm = torch.matmul(g_m, w_out)
            if tt_h_first is None:
                tt_h_first = hm
            tt_h_sum.add_(hm)
            tt_h_sq_sum += float(hm.pow(2).sum().item())

    assert tt_first is not None

    # 5a. Sparse Logit Sampling (ACL'25 Oral) — Teacher proposal q = p_t (K=k_eff draws, S=1 and S=mc).
    gen_sls_t = torch.Generator(device="cpu").manual_seed(seed + 4096)
    slst_sum = torch.zeros_like(grad_exact)
    slst_first: torch.Tensor | None = None
    slst_sq_sum = 0.0
    slst_h_sum = torch.zeros_like(h_exact) if h_exact is not None else None
    slst_h_first: torch.Tensor | None = None
    slst_h_sq_sum = 0.0
    slst_losses: list[float] = []

    for _m in range(m_draws):
        ids_m, q_lp_m = sample_sparse_logit_proposal(teacher_logits, num_samples=k_eff, generator=gen_sls_t)
        z_s = student_base_logits.clone().requires_grad_(True)
        l_s = sparse_logit_sampling_acl25_loss(
            z_s,
            ids_m,
            q_lp_m,
            q_lp_m,
            mask=rmask,
            kl_direction="reverse",
            proposal_source="teacher",
        )
        g_m = torch.autograd.grad(l_s, z_s)[0].detach()
        if slst_first is None:
            slst_first = g_m
        slst_sum.add_(g_m)
        slst_sq_sum += float(g_m.pow(2).sum().item())
        slst_losses.append(float(l_s.detach().item()))
        if w_out is not None and slst_h_sum is not None:
            hm = torch.matmul(g_m, w_out)
            if slst_h_first is None:
                slst_h_first = hm
            slst_h_sum.add_(hm)
            slst_h_sq_sum += float(hm.pow(2).sum().item())

    assert slst_first is not None

    # 5b. Sparse Logit Sampling (ACL'25 Oral) — On-policy student proposal q = sg(p_s) with RLOO baseline (K=k_eff draws).
    gen_sls_s = torch.Generator(device="cpu").manual_seed(seed + 8192)
    slss_sum = torch.zeros_like(grad_exact)
    slss_first: torch.Tensor | None = None
    slss_sq_sum = 0.0
    slss_h_sum = torch.zeros_like(h_exact) if h_exact is not None else None
    slss_h_first: torch.Tensor | None = None
    slss_h_sq_sum = 0.0
    slss_losses: list[float] = []

    for _m in range(m_draws):
        ids_m, q_lp_m = sample_sparse_logit_proposal(student_base_logits, num_samples=k_eff, generator=gen_sls_s)
        t_lp_m = log_p_t.gather(-1, ids_m)
        z_s = student_base_logits.clone().requires_grad_(True)
        l_s = sparse_logit_sampling_acl25_loss(
            z_s,
            ids_m,
            t_lp_m,
            q_lp_m,
            mask=rmask,
            kl_direction="reverse",
            proposal_source="student",
            use_rloo_baseline=True,
        )
        g_m = torch.autograd.grad(l_s, z_s)[0].detach()
        if slss_first is None:
            slss_first = g_m
        slss_sum.add_(g_m)
        slss_sq_sum += float(g_m.pow(2).sum().item())
        slss_losses.append(float(l_s.detach().item()))
        if w_out is not None and slss_h_sum is not None:
            hm = torch.matmul(g_m, w_out)
            if slss_h_first is None:
                slss_h_first = hm
            slss_h_sum.add_(hm)
            slss_h_sq_sum += float(hm.pow(2).sum().item())

    assert slss_first is not None

    biased_m = {**_grad_metrics(grad_biased, grad_exact), "cross_trial_grad_l2_variance": 0.0, "cross_trial_rel_std": 0.0}
    analytic_m = {**_grad_metrics(grad_analytic, grad_exact), "cross_trial_grad_l2_variance": 0.0, "cross_trial_rel_std": 0.0}
    tt_1_m, tt_mc_m, h_tt_1_m, h_tt_mc_m = _mc_summary(
        "tt_opd", tt_first, tt_sum, tt_sq_sum, tt_h_first, tt_h_sum, tt_h_sq_sum, grad_exact, h_exact
    )
    slst_1_m, slst_mc_m, h_slst_1_m, h_slst_mc_m = _mc_summary(
        "sls_teacher", slst_first, slst_sum, slst_sq_sum, slst_h_first, slst_h_sum, slst_h_sq_sum, grad_exact, h_exact
    )
    slss_1_m, slss_mc_m, h_slss_1_m, h_slss_mc_m = _mc_summary(
        "sls_student_rloo", slss_first, slss_sum, slss_sq_sum, slss_h_first, slss_h_sum, slss_h_sq_sum, grad_exact, h_exact
    )

    hidden_parity: dict[str, Any] | None = None
    if w_out is not None and h_exact is not None:
        h_biased = torch.matmul(grad_biased, w_out)
        h_analytic = torch.matmul(grad_analytic, w_out)
        hb_m = {**_grad_metrics(h_biased, h_exact), "cross_trial_grad_l2_variance": 0.0, "cross_trial_rel_std": 0.0}
        ha_m = {**_grad_metrics(h_analytic, h_exact), "cross_trial_grad_l2_variance": 0.0, "cross_trial_rel_std": 0.0}
        hidden_parity = {
            "hidden_dim": int(w_out.shape[1]),
            "biased_renorm_topk": hb_m,
            "analytic_tail_bucket_kl": ha_m,
            "sparse_logit_sampling_acl25_single": h_slst_1_m,
            "sparse_logit_sampling_acl25_mc_expected": h_slst_mc_m,
            "sparse_logit_sampling_acl25_onpolicy_rloo_single": h_slss_1_m,
            "sparse_logit_sampling_acl25_onpolicy_rloo_mc_expected": h_slss_mc_m,
            "tt_opd_single_sample": h_tt_1_m,
            "tt_opd_mc_expected": h_tt_mc_m,
            "analytic_beats_biased_cosine": ha_m["cosine_similarity"] > hb_m["cosine_similarity"],
            "analytic_beats_biased_rel_l2": ha_m["relative_l2_error"] < hb_m["relative_l2_error"],
            "analytic_beats_sls_single_cosine": ha_m["cosine_similarity"] > h_slst_1_m["cosine_similarity"],
            "analytic_beats_sls_rloo_single_cosine": ha_m["cosine_similarity"] > h_slss_1_m["cosine_similarity"],
            "tt_opd_beats_biased_cosine": h_tt_mc_m["cosine_similarity"] > hb_m["cosine_similarity"],
            "tt_opd_beats_biased_rel_l2": h_tt_mc_m["relative_l2_error"] < hb_m["relative_l2_error"],
        }

    cache_sample = StagedOPDCache.from_teacher_logits(
        teacher_logits,
        sampled_ids=sampled_reference_ids,
        response_mask=rmask,
        k=k_eff,
        logprob_dtype=torch.bfloat16,
    )
    byte_audit = estimate_bytes_per_million_tokens(k=k_eff, vocab_size=vocab_size, logprob_dtype=torch.bfloat16)

    _sync_device(dev)
    res: dict[str, Any] = {
        "regime": regime_name,
        "optimistic_upper_bound": bool(optimistic_upper_bound),
        "perturbation_or_pair": perturbation_description,
        "device": str(dev),
        "vocab_size": int(vocab_size),
        "topk": int(k_eff),
        "mc_samples": int(m_draws),
        "batch_size": int(b_sz),
        "shifted_seq_len": int(l_sz),
        "active_tokens": active_count,
        "kl_chain_rule_decomposition": {
            "exact_reverse_kl": round(exact_kl_val, 6),
            "analytic_tail_bucket_kl_head_plus_agg_tail": round(analytic_kl_val, 6),
            "within_tail_kl_residual": round(within_tail_kl, 6),
            "head_plus_agg_tail_share": round(analytic_kl_val / max(exact_kl_val, 1e-12), 6),
            "within_tail_residual_share": round(within_tail_kl / max(exact_kl_val, 1e-12), 6),
        },
        "distribution_stats": {
            "exact_reverse_kl": round(exact_kl_val, 6),
            "biased_renorm_topk_kl": round(float(loss_biased.detach().item()), 6),
            "analytic_tail_bucket_kl": round(analytic_kl_val, 6),
            "sparse_logit_sampling_acl25_mc_mean_kl": round(sum(slst_losses) / len(slst_losses), 6),
            "sparse_logit_sampling_acl25_onpolicy_rloo_mc_mean_kl": round(sum(slss_losses) / len(slss_losses), 6),
            "tt_opd_mc_mean_kl": round(sum(tt_losses) / len(tt_losses), 6),
            "student_tail_mass_outside_topk": round(student_tail_mass_mean, 6),
            "teacher_tail_mass_outside_topk": round(teacher_tail_mass_mean, 6),
            "mc_tail_sample_hits": tail_hit_count,
        },
        "gradient_parity": {
            "biased_renorm_topk": biased_m,
            "analytic_tail_bucket_kl": analytic_m,
            "sparse_logit_sampling_acl25_single": slst_1_m,
            "sparse_logit_sampling_acl25_mc_expected": slst_mc_m,
            "sparse_logit_sampling_acl25_onpolicy_rloo_single": slss_1_m,
            "sparse_logit_sampling_acl25_onpolicy_rloo_mc_expected": slss_mc_m,
            "tt_opd_single_sample": tt_1_m,
            "tt_opd_mc_expected": tt_mc_m,
            "analytic_beats_biased_cosine": analytic_m["cosine_similarity"] > biased_m["cosine_similarity"],
            "analytic_beats_biased_rel_l2": analytic_m["relative_l2_error"] < biased_m["relative_l2_error"],
            "analytic_beats_sls_single_cosine": analytic_m["cosine_similarity"] > slst_1_m["cosine_similarity"],
            "analytic_beats_sls_rloo_single_cosine": analytic_m["cosine_similarity"] > slss_1_m["cosine_similarity"],
            "tt_opd_beats_biased_cosine": tt_mc_m["cosine_similarity"] > biased_m["cosine_similarity"],
            "tt_opd_beats_biased_rel_l2": tt_mc_m["relative_l2_error"] < biased_m["relative_l2_error"],
        },
        "cache_memory_audit": {
            "actual_minibatch_supervision_bytes": cache_sample.supervision_bytes(),
            "actual_bytes_per_position": round(cache_sample.bytes_per_position(), 2),
            **byte_audit,
        },
        "wall_seconds": round(perf_counter() - t0, 4),
    }
    if hidden_parity is not None:
        res["hidden_state_gradient_parity"] = hidden_parity
    return res


def verify_tt_opd_gradient_parity(
    *,
    student_model: nn.Module,
    teacher_model: nn.Module | None,
    tokenizer: Any,
    prompts: Sequence[str] | None = None,
    topk: int = 32,
    mc_samples: int = 32,
    device: torch.device | str = "cpu",
    seed: int = 0,
    self_check_perturbation_std: float = 0.08,
) -> dict[str, Any]:
    """Single-mini-batch gradient parity check across exact, biased top-k, ACL'25 Sparse Logit Sampling,
    TT-OPD MC, and Analytic 33rd Tail-Bucket KL (both logit-space and hidden-state space).
    """
    dev = torch.device(device)
    sample_prompts = list(
        prompts
        or (
            "Question: What is 17 + 28? Answer: 17 + 28 = 45. #### 45",
            "Question: What is 63 - 29? Answer: 63 - 29 = 34. #### 34",
        )
    )
    pad_id = _pad_id(tokenizer)
    encoded = [_encode_text(tokenizer, p) for p in sample_prompts]
    max_len = max(len(x) for x in encoded)
    input_ids = torch.full((len(encoded), max_len), pad_id, dtype=torch.long, device=dev)
    attn = torch.zeros((len(encoded), max_len), dtype=torch.long, device=dev)
    prompt_lens: list[int] = []
    tot_lens: list[int] = []
    for b, ids in enumerate(encoded):
        input_ids[b, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
        attn[b, : len(ids)] = 1
        prompt_lens.append(max(1, len(ids) // 2))
        tot_lens.append(len(ids))
    rmask = build_shifted_response_mask(max_len, prompt_lens, tot_lens, device=dev)

    same_model_self_check = teacher_model is None or teacher_model is student_model
    student_model.eval()
    with torch.no_grad():
        if same_model_self_check:
            t_logits_full = _model_logits(student_model, input_ids, attn)
            gen_p = torch.Generator(device="cpu").manual_seed(seed + 42)
            logit_shift = (
                torch.randn(t_logits_full[:, :-1, :].shape, generator=gen_p, dtype=torch.float32)
                * float(self_check_perturbation_std)
            ).to(device=dev)
            teacher_logits = t_logits_full[:, :-1, :].float().detach()
            student_base_logits = (teacher_logits * 0.72 + logit_shift).detach()
        else:
            teacher_model.eval()
            t_logits_full = _model_logits(teacher_model, input_ids, attn)
            s_logits_full = _model_logits(student_model, input_ids, attn)
            teacher_logits = t_logits_full[:, :-1, :].float().detach()
            student_base_logits = s_logits_full[:, :-1, :].float().detach()

    verify_shift_and_mask_alignment(
        teacher_logits, input_ids, rmask, prompt_lengths=prompt_lens, sampled_ids=input_ids[:, 1:]
    )

    lm_head = getattr(student_model, "lm_head", None)
    if lm_head is None and hasattr(student_model, "get_output_embeddings"):
        lm_head = student_model.get_output_embeddings()
    w_out = (
        lm_head.weight.detach().float().to(dev)
        if (lm_head is not None and hasattr(lm_head, "weight") and lm_head.weight.shape[0] == teacher_logits.shape[-1])
        else None
    )

    out = _evaluate_parity_from_logits(
        student_base_logits=student_base_logits,
        teacher_logits=teacher_logits,
        rmask=rmask,
        sampled_reference_ids=input_ids[:, 1:],
        topk=topk,
        mc_samples=mc_samples,
        seed=seed,
        w_out=w_out,
        regime_name="same_model_temp_perturbation" if same_model_self_check else "distinct_models_parity",
        optimistic_upper_bound=same_model_self_check,
        perturbation_description=(
            f"scaled_logits_0.72_plus_gaussian_std_{self_check_perturbation_std}"
            if same_model_self_check
            else "distinct_teacher_and_student_models"
        ),
    )
    out["protocol"] = "tt_opd_single_batch_gradient_parity"
    out["same_model_self_check"] = same_model_self_check
    return out
