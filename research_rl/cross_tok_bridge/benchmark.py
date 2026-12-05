"""End-to-end 5-arm matched-budget cross-tokenizer conversion bridge benchmark on real Qwen/Qwen3.5-0.8B.

Five strictly matched-budget arms (N=300 held-out = 200 ID + 100 OOD, 3 seeds = 900 pooled evals/arm):
  - arm0_student_sft_gold        : Pure student custom-tokenizer gold SFT baseline (no teacher, no bridge)
  - arm1_pure_text_fork_luffy    : Pure-text cross-tokenizer baseline (verified teacher text re-encoded
                                   into student vocab + LUFFY p/(p+gamma) + 0/K Fork-Prefix + Dr. GSPO-CISPO)
  - arm2_bld_byte_bridge         : Detachable UTF-8 byte-level conversion bridge (BLD, ICML 2026 style);
                                   detached after training with extra_inference_params == 0 & 0.0 logit drift
  - arm3_xtoken_proj_bridge      : Detachable sparse-projection P-KL conversion bridge (X-Token, 2026 style);
                                   detached after training with extra_inference_params == 0 & 0.0 logit drift
  - arm4_bridge_plus_fork_luffy  : Best detachable bridge warmup (selected on student_val Pass@1) followed by
                                   0/K Fork-Prefix LUFFY + Dr. GSPO-CISPO (val Pass@1 guardrail ONLY,
                                   strictly NO val NLL rollback); detached after training (0 extra params)
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from research_rl.blackbox_tlc_nsr.qwen_experts import QwenRuntime
from research_rl.c1_advisor_baselines.stats_ci import (
    paired_comparison_summary,
    summarize_binary_metric,
)
from research_rl.cross_tok_bridge.bridges import (
    AlignedDistillTargets,
    BLDByteBridge,
    DetachableBridgeHost,
    TeacherTokenByteCache,
    TeacherTopKStep,
    XTokenProjBridge,
    XTokenSparseProjector,
    align_teacher_topk_to_student,
)
from research_rl.cross_tok_bridge.custom_tokenizer import (
    CustomHybridBPETokenizer,
    audit_tokenizer_mismatch,
    compute_teacher_token_byte_spans,
)
from research_rl.cross_tok_bridge.datasets_300 import (
    CrossTokDatasetBundle,
    CrossTokTask,
    build_dataset_300,
    verify_cross_tok_answer,
)
from research_rl.cross_tok_bridge.guards import (
    MODEL_LOCK,
    OFFICIAL_RESULTS_PATH,
    ROOT,
    assert_integrity_unchanged,
    assert_zero_hooks,
    capture_integrity_baseline,
    clear_device_cache,
    file_lock,
    probe_mps_bfloat16_stability,
    publish_results_json,
)

ARM_ORDER: tuple[str, ...] = (
    "arm0_student_sft_gold",
    "arm1_pure_text_fork_luffy",
    "arm2_bld_byte_bridge",
    "arm3_xtoken_proj_bridge",
    "arm4_bridge_plus_fork_luffy",
)


@dataclass(frozen=True)
class BenchmarkConfig:
    quick: bool = False
    seeds: tuple[int, ...] = (0, 1, 2)
    dataset_seed: int = 2026045
    student_vocab_size: int = 512
    student_max_token_bytes: int = 5
    top_blocks: int = 4
    lora_rank: int = 8
    lora_alpha: float = 16.0
    # Teacher LoRA pretraining on disjoint teacher_pretrain split
    teacher_steps: int = 36
    teacher_batch_size: int = 8
    teacher_lr: float = 2.5e-4
    teacher_topk: int = 32
    teacher_temperature: float = 1.25
    # Matched student optimization budget across all 5 arms
    total_steps: int = 48
    warmup_steps: int = 34
    batch_size: int = 8
    lr_lora: float = 1.2e-3
    lr_io: float = 2.5e-3
    lr_bridge: float = 2.5e-3
    weight_decay: float = 0.01
    clip_norm: float = 1.0
    # Bridge hyperparameters (additive soft-target KD regularizer on top of SFT)
    bridge_loss_weight: float = 0.35
    bld_bottleneck_dim: int = 256
    xtoken_rank: int = 128
    # LUFFY + Dr. GSPO-CISPO RL hyperparameters
    luffy_gamma: float = 0.1
    rl_draws: int = 4
    rl_prompts_per_rollout: int = 4
    rl_updates_per_rollout: int = 2
    rl_clip_eps: float = 0.25
    rl_kl_beta: float = 0.03
    rl_temperature: float = 0.75
    rl_top_p: float = 0.95
    # Evaluation settings
    max_new_tokens_teacher: int = 8
    max_new_tokens_student: int = 10
    eval_batch_size: int = 50
    pass4_prompt_chunk: int = 25
    pass4_temperature: float = 0.75
    pass4_top_p: float = 0.95
    n_bootstrap: int = 2000

    @classmethod
    def for_mode(cls, *, quick: bool, seeds: Sequence[int] | None = None) -> BenchmarkConfig:
        if quick:
            return cls(
                quick=True,
                seeds=tuple(seeds) if seeds is not None else (0,),
                teacher_steps=24,
                total_steps=20,
                warmup_steps=14,
                batch_size=8,
                rl_draws=4,
                rl_prompts_per_rollout=4,
                rl_updates_per_rollout=2,
                eval_batch_size=50,
                pass4_prompt_chunk=25,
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


def _tensor_sha256(tensor: Tensor) -> str:
    arr = tensor.detach().cpu().float().contiguous().numpy().tobytes()
    return hashlib.sha256(arr).hexdigest()


def _lr_scale(step: int, total_steps: int, warmup_steps: int = 4) -> float:
    w = min(warmup_steps, max(1, total_steps // 4))
    if step < w:
        return float(step + 1) / float(w)
    progress = float(step - w) / float(max(1, total_steps - w))
    return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _set_optimizer_lr_scales(optimizer: torch.optim.Optimizer, base_lrs: Sequence[float], scale: float) -> None:
    for group, base_lr in zip(optimizer.param_groups, base_lrs):
        group["lr"] = base_lr * scale


def _low_var_kl(cur_lp: Tensor, ref_lp: Tensor) -> Tensor:
    """Schulman low-variance unbiased KL estimator E[exp(ref - cur) - (ref - cur) - 1]."""
    diff = (ref_lp - cur_lp).clamp(min=-10.0, max=10.0)
    return (diff.exp() - diff - 1.0).mean()


def _sample_from_logits(logits: Tensor, *, temperature: float, top_p: float, uniforms: Tensor) -> tuple[Tensor, Tensor]:
    """Deterministic seeded token sampling returning (token_ids, model_logprobs)."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    if temperature <= 0.0:
        ids = logits.argmax(dim=-1, keepdim=True)
    else:
        scaled = logits.float() / float(temperature)
        if top_p >= 1.0:
            order = None
            probs = F.softmax(scaled, dim=-1)
        else:
            ordered, order = scaled.sort(dim=-1, descending=True)
            probs = F.softmax(ordered, dim=-1)
            discard = (probs.cumsum(dim=-1) - probs) >= float(top_p)
            probs = probs.masked_fill(discard, 0.0)
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        cdf = probs.cumsum(dim=-1)
        idx = (cdf <= uniforms * cdf[:, -1:]).sum(dim=-1, keepdim=True).clamp(max=probs.shape[-1] - 1)
        ids = idx if order is None else order.gather(-1, idx)
    model_lp = log_probs.gather(-1, ids)
    return ids.squeeze(-1), model_lp.squeeze(-1)


def _longest_common_prefix_len(seq_a: Sequence[int], seq_b: Sequence[int]) -> int:
    limit = min(len(seq_a), len(seq_b))
    k = 0
    while k < limit and int(seq_a[k]) == int(seq_b[k]):
        k += 1
    return k


def _student_prompt_text(task: CrossTokTask) -> str:
    return f"User: {task.prompt}\nAssistant: "


def _init_student_io_weights_from_teacher(
    teacher_model: nn.Module,
    teacher_tokenizer,
    student_tokenizer: CustomHybridBPETokenizer,
    *,
    seed: int,
) -> tuple[Tensor, Tensor]:
    """Deterministic static byte/char-subword transfer initialization for student embed & lm_head.

    All 5 arms receive the EXACT same initial student weights per seed.
    """
    with torch.no_grad():
        teacher_emb = teacher_model.get_input_embeddings().weight.detach().float().cpu()
        v_t, hidden_size = teacher_emb.shape
        v_s = student_tokenizer.vocab_size
        ref_slice = teacher_emb[: min(v_t, 32768)]
        ref_norm = float(ref_slice.norm(dim=-1).mean().item())
        if not math.isfinite(ref_norm) or ref_norm <= 1e-6:
            ref_norm = 1.0

        gen = torch.Generator(device="cpu").manual_seed(seed * 7919 + 4501)
        init_emb = torch.empty((v_s, hidden_size), dtype=torch.float32)

        t_eos = getattr(teacher_tokenizer, "eos_token_id", None)
        t_pad = getattr(teacher_tokenizer, "pad_token_id", None)
        if not isinstance(t_eos, int) or not (0 <= t_eos < v_t):
            t_eos = 0
        if not isinstance(t_pad, int) or not (0 <= t_pad < v_t):
            t_pad = t_eos

        for sid in range(v_s):
            if sid == student_tokenizer.eos_token_id:
                init_emb[sid] = teacher_emb[t_eos]
                continue
            if sid == student_tokenizer.pad_token_id:
                init_emb[sid] = teacher_emb[t_pad] * 0.25
                continue
            if sid in (student_tokenizer.bos_token_id, student_tokenizer.unk_token_id):
                vec = torch.randn(hidden_size, generator=gen, dtype=torch.float32)
                init_emb[sid] = vec * (ref_norm / vec.norm().clamp(min=1e-6))
                continue

            tb = student_tokenizer.token_bytes(sid)
            mapped = None
            try:
                text = tb.decode("utf-8")
                t_ids = teacher_tokenizer.encode(text, add_special_tokens=False)
                valid_ids = [int(i) for i in t_ids if 0 <= int(i) < v_t]
                if valid_ids:
                    mapped = teacher_emb[valid_ids].mean(dim=0)
            except UnicodeDecodeError:
                mapped = None

            if mapped is not None and torch.isfinite(mapped).all():
                init_emb[sid] = mapped
            else:
                vec = torch.randn(hidden_size, generator=gen, dtype=torch.float32)
                init_emb[sid] = vec * (ref_norm / vec.norm().clamp(min=1e-6))

        init_head = init_emb.clone()
        return init_emb, init_head


class CrossVocabStudent:
    """Student model with independent custom tokenizer, embed_tokens, lm_head, LoRA, and optional detachable bridge.

    Native inference path uses ONLY:
      student_embed -> shared frozen backbone (+ student LoRA) -> student_lm_head.
    Any training-time bridge (`BLDByteBridge` or `XTokenProjBridge`) sits strictly on a side branch
    and is removed via `detach_bridge()` before evaluation/deployment (0 extra params, 0.0 logit drift).
    """

    def __init__(
        self,
        runtime: QwenRuntime,
        student_tokenizer: CustomHybridBPETokenizer,
        *,
        init_embed: Tensor,
        init_head: Tensor,
        seed: int,
        lora_rank: int,
        lora_alpha: float,
    ) -> None:
        self.runtime = runtime
        self.tokenizer = student_tokenizer
        self.device = runtime.device
        self.backbone_dtype = runtime.dtype
        self.hidden_size = int(runtime.model.config.hidden_size)
        self.vocab_size = student_tokenizer.vocab_size
        self.backbone = getattr(runtime.model, "model", runtime.model)

        self.student_embed = nn.Embedding(self.vocab_size, self.hidden_size, device=self.device, dtype=torch.float32)
        self.student_lm_head = nn.Linear(self.hidden_size, self.vocab_size, bias=False, device=self.device, dtype=torch.float32)
        with torch.no_grad():
            self.student_embed.weight.copy_(init_embed.to(device=self.device, dtype=torch.float32))
            self.student_lm_head.weight.copy_(init_head.to(device=self.device, dtype=torch.float32))

        self._lora_params = list(runtime.start_adapter(seed=seed, rank=lora_rank, alpha=lora_alpha))
        self.bridge: nn.Module | None = None

    def attach_bridge(self, bridge: nn.Module) -> None:
        self.bridge = bridge.to(self.device)

    def detach_bridge(self) -> None:
        self.bridge = None

    def native_param_count(self) -> int:
        io_params = sum(p.numel() for p in self.student_embed.parameters()) + sum(
            p.numel() for p in self.student_lm_head.parameters()
        )
        lora_params = sum(p.numel() for p in self._lora_params)
        return int(io_params + lora_params)

    def extra_inference_param_count(self) -> int:
        if self.bridge is None:
            return 0
        return int(sum(p.numel() for p in self.bridge.parameters()))

    def state_fingerprint(self) -> str:
        parts = [
            ("student_embed", _tensor_sha256(self.student_embed.weight)),
            ("student_lm_head", _tensor_sha256(self.student_lm_head.weight)),
        ]
        for idx, p in enumerate(self._lora_params):
            parts.append((f"lora_{idx}", _tensor_sha256(p)))
        return hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()

    def snapshot_native_state(self) -> dict[str, Tensor]:
        snap: dict[str, Tensor] = {
            "embed": self.student_embed.weight.detach().cpu().clone(),
            "lm_head": self.student_lm_head.weight.detach().cpu().clone(),
        }
        for idx, p in enumerate(self._lora_params):
            snap[f"lora_{idx}"] = p.detach().cpu().clone()
        return snap

    @torch.no_grad()
    def restore_native_state(self, snapshot: dict[str, Tensor]) -> None:
        self.student_embed.weight.copy_(snapshot["embed"].to(device=self.device, dtype=torch.float32))
        self.student_lm_head.weight.copy_(snapshot["lm_head"].to(device=self.device, dtype=torch.float32))
        for idx, p in enumerate(self._lora_params):
            p.copy_(snapshot[f"lora_{idx}"].to(device=self.device, dtype=p.dtype))

    def release(self) -> None:
        self.detach_bridge()
        self.runtime.finish_adapter(fold=False)

    def encode_prompt(self, prompt: str) -> list[int]:
        return self.tokenizer.encode(prompt, add_bos=True, add_eos=False)

    def encode_completion(self, completion: str, *, eos: bool = True) -> list[int]:
        return self.tokenizer.encode(completion, add_bos=False, add_eos=eos)

    def forward_hidden(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        position_ids: Tensor | None = None,
        use_cache: bool = False,
        past_key_values=None,
    ):
        embeds = self.student_embed(input_ids).to(dtype=self.backbone_dtype)
        kwargs: dict[str, object] = {
            "inputs_embeds": embeds,
            "attention_mask": attention_mask,
            "use_cache": use_cache,
        }
        if position_ids is not None:
            kwargs["position_ids"] = position_ids
        if past_key_values is not None:
            kwargs["past_key_values"] = past_key_values
        return self.backbone(**kwargs)

    def forward_native_logits(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        """Pure native student inference path (strictly independent of any attached bridge)."""
        out = self.forward_hidden(input_ids, attention_mask, use_cache=False)
        return self.student_lm_head(out.last_hidden_state.float())

    def teacher_forcing_batch(
        self,
        sequences: Sequence[tuple[Sequence[int], Sequence[int]]],
        *,
        return_hidden: bool = False,
    ) -> tuple[list[Tensor], list[Tensor], list[Tensor] | None]:
        """Compute per-completion-token log-probs, full logits, and optional hidden states."""
        max_len = max(len(p) + len(c) - 1 for p, c in sequences)
        pad_id = self.tokenizer.pad_token_id
        rows: list[list[int]] = []
        masks: list[list[int]] = []
        for p, c in sequences:
            seq = list(p) + list(c[:-1])
            pad_n = max_len - len(seq)
            rows.append(seq + [pad_id] * pad_n)
            masks.append([1] * len(seq) + [0] * pad_n)
        input_ids = torch.tensor(rows, dtype=torch.long, device=self.device)
        attn_mask = torch.tensor(masks, dtype=torch.long, device=self.device)
        out = self.forward_hidden(input_ids, attn_mask, use_cache=False)
        hidden = out.last_hidden_state.float()
        logits_all = self.student_lm_head(hidden)

        logprobs_list: list[Tensor] = []
        logits_list: list[Tensor] = []
        hidden_list: list[Tensor] | None = [] if return_hidden else None

        for i, (p, c) in enumerate(sequences):
            start = len(p) - 1
            end = start + len(c)
            seq_logits = logits_all[i, start:end]
            targets = torch.as_tensor(c, dtype=torch.long, device=self.device)
            lp = seq_logits.gather(-1, targets[:, None]).squeeze(-1) - seq_logits.logsumexp(dim=-1)
            logprobs_list.append(lp)
            logits_list.append(seq_logits)
            if hidden_list is not None:
                hidden_list.append(hidden[i, start:end])
        return logprobs_list, logits_list, hidden_list

    @torch.no_grad()
    def generate(
        self,
        prompts: Sequence[str],
        *,
        draws: int = 1,
        max_new_tokens: int = 14,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
        use_cache: bool = True,
    ) -> list[dict[str, object]]:
        """Autoregressive decoding using ONLY student native embeddings & lm_head."""
        encoded = [self.encode_prompt(p) for p in prompts]
        prompt_ids = [ids for ids in encoded for _ in range(draws)]
        rows = len(prompt_ids)
        width = max(len(ids) for ids in prompt_ids)
        pad_id = self.tokenizer.pad_token_id
        eos_id = self.tokenizer.eos_token_id

        tokens = torch.tensor(
            [[pad_id] * (width - len(ids)) + ids for ids in prompt_ids],
            dtype=torch.long,
            device=self.device,
        )
        mask = torch.tensor(
            [[0] * (width - len(ids)) + [1] * len(ids) for ids in prompt_ids],
            dtype=torch.long,
            device=self.device,
        )

        gen = torch.Generator(device="cpu").manual_seed(seed)
        uniforms = torch.rand((max_new_tokens, rows, 1), generator=gen).to(self.device)
        completions: list[list[int]] = [[] for _ in range(rows)]
        model_lps: list[list[float]] = [[] for _ in range(rows)]
        active = [True] * rows
        cache = None

        for step in range(max_new_tokens):
            pos = (mask.cumsum(dim=1) - 1).clamp(min=0)
            has_cache = cache is not None and use_cache
            step_in = tokens[:, -1:] if has_cache else tokens
            step_pos = pos[:, -1:] if has_cache else pos
            out = self.forward_hidden(
                step_in,
                mask,
                position_ids=step_pos,
                use_cache=use_cache,
                past_key_values=cache if has_cache else None,
            )
            cache = out.past_key_values if use_cache else None
            last_h = out.last_hidden_state[:, -1].float()
            logits = self.student_lm_head(last_h)
            ids, lp = _sample_from_logits(logits, temperature=temperature, top_p=top_p, uniforms=uniforms[step])
            id_list = ids.tolist()
            lp_list = lp.tolist()
            for r_idx, (tid, lpv) in enumerate(zip(id_list, lp_list)):
                if active[r_idx]:
                    completions[r_idx].append(int(tid))
                    model_lps[r_idx].append(float(lpv))
                    if int(tid) == eos_id:
                        active[r_idx] = False
            if not any(active):
                break
            active_mask = torch.tensor(active, dtype=mask.dtype, device=self.device)[:, None]
            emitted = ids[:, None].masked_fill(active_mask == 0, pad_id)
            tokens = torch.cat((tokens, emitted), dim=1)
            mask = torch.cat((mask, active_mask), dim=1)

        results: list[dict[str, object]] = []
        for r_idx, (p_ids, comp) in enumerate(zip(prompt_ids, completions)):
            ended = bool(comp and comp[-1] == eos_id)
            body = comp[:-1] if ended else comp
            text = self.tokenizer.decode(body, skip_special_tokens=True)
            results.append(
                {
                    "prompt_index": r_idx // draws,
                    "draw_index": r_idx % draws,
                    "prompt_ids": list(p_ids),
                    "completion_ids": list(comp),
                    "text": text,
                    "eos": ended,
                    "model_logprobs": list(model_lps[r_idx]),
                }
            )
        return results


# ---------------------------------------------------------------------------
# Teacher LoRA Pretraining, Pure-Text Harvesting & Top-K Soft-Target Caching
# ---------------------------------------------------------------------------


def _train_teacher_lora(
    runtime: QwenRuntime,
    teacher_pretrain: Sequence[CrossTokTask],
    *,
    cfg: BenchmarkConfig,
    seed: int,
) -> tuple[dict[str, object], float]:
    """Train teacher LoRA on strictly disjoint teacher_pretrain split; keep adapter active on return."""
    t0 = perf_counter()
    params = runtime.start_adapter(seed=seed * 1009 + 17, rank=cfg.lora_rank, alpha=cfg.lora_alpha)
    encoded = [
        (runtime.encode_prompt(task.prompt), runtime.encode_completion(task.answer, eos=True))
        for task in teacher_pretrain
    ]
    optimizer = torch.optim.AdamW(params, lr=cfg.teacher_lr, weight_decay=cfg.weight_decay, foreach=False)
    gen = torch.Generator(device="cpu").manual_seed(seed * 2027 + 19)
    order: list[int] = []
    losses: list[float] = []

    for step in range(cfg.teacher_steps):
        while len(order) < cfg.teacher_batch_size:
            order.extend(torch.randperm(len(encoded), generator=gen).tolist())
        batch_idx = order[: cfg.teacher_batch_size]
        order = order[cfg.teacher_batch_size :]
        batch = [encoded[i] for i in batch_idx]

        _set_optimizer_lr_scales(optimizer, [cfg.teacher_lr], _lr_scale(step, cfg.teacher_steps))
        optimizer.zero_grad(set_to_none=True)
        lps = runtime.teacher_forcing_batch(batch)
        loss = torch.stack([-lp.mean() for lp in lps]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.clip_norm)
        optimizer.step()
        losses.append(float(loss.detach().item()))
        if (step + 1) % 16 == 0:
            clear_device_cache(runtime.device)

    _sync_device(runtime.device)
    wall = perf_counter() - t0
    return {
        "teacher_steps": cfg.teacher_steps,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "wall_seconds": wall,
    }, wall


@torch.no_grad()
def _eval_teacher_greedy(
    runtime: QwenRuntime,
    tasks: Sequence[CrossTokTask],
    *,
    cfg: BenchmarkConfig,
    seed: int,
) -> list[int]:
    outcomes: list[int] = []
    bs = cfg.eval_batch_size
    for start in range(0, len(tasks), bs):
        chunk = tasks[start : start + bs]
        gens = runtime.generate(
            [t.prompt for t in chunk],
            draws=1,
            max_new_tokens=cfg.max_new_tokens_teacher,
            temperature=0.0,
            seed=seed * 409 + start,
            use_cache=True,
        )
        for task, g in zip(chunk, gens):
            outcomes.append(1 if verify_cross_tok_answer(task, g.text) else 0)
        clear_device_cache(runtime.device)
    return outcomes


@torch.no_grad()
def _harvest_teacher_verified_texts(
    runtime: QwenRuntime,
    student_train: Sequence[CrossTokTask],
    *,
    cfg: BenchmarkConfig,
    seed: int,
) -> tuple[dict[str, str], dict[str, object]]:
    """Generate teacher pure-text completions on student_train and keep ONLY verifier-passed traces."""
    verified: dict[str, str] = {}
    bs = min(cfg.eval_batch_size, 40)
    # Pass 1: greedy decode
    missed: list[CrossTokTask] = []
    for start in range(0, len(student_train), bs):
        chunk = student_train[start : start + bs]
        gens = runtime.generate(
            [t.prompt for t in chunk],
            draws=1,
            max_new_tokens=cfg.max_new_tokens_teacher,
            temperature=0.0,
            seed=seed * 503 + start,
            use_cache=True,
        )
        for task, g in zip(chunk, gens):
            cleaned = g.text.strip()
            if cleaned and verify_cross_tok_answer(task, cleaned):
                verified[task.id] = cleaned
            else:
                missed.append(task)
        clear_device_cache(runtime.device)

    # Pass 2: K=2 stochastic retries on missed items (matching LUFFY/ReLIFT verified text harvesting).
    if missed:
        retry_chunk = 16
        for start in range(0, len(missed), retry_chunk):
            chunk = missed[start : start + retry_chunk]
            gens = runtime.generate(
                [t.prompt for t in chunk],
                draws=2,
                max_new_tokens=cfg.max_new_tokens_teacher,
                temperature=0.6,
                top_p=0.95,
                seed=seed * 811 + start,
                use_cache=True,
            )
            for idx, task in enumerate(chunk):
                for d in range(2):
                    cleaned = gens[idx * 2 + d].text.strip()
                    if cleaned and verify_cross_tok_answer(task, cleaned):
                        verified[task.id] = cleaned
                        break
            clear_device_cache(runtime.device)

    stats = {
        "total_train_tasks": len(student_train),
        "verified_teacher_text_count": len(verified),
        "verified_teacher_text_rate": len(verified) / max(1, len(student_train)),
    }
    return verified, stats


@torch.no_grad()
def _extract_teacher_topk_cache(
    runtime: QwenRuntime,
    student_train: Sequence[CrossTokTask],
    *,
    cfg: BenchmarkConfig,
) -> dict[str, list[TeacherTopKStep]]:
    """Run one chunked no-grad teacher forward pass to cache top-32 soft distributions on student_train."""
    cache: dict[str, list[TeacherTopKStep]] = {}
    eos_id = runtime.tokenizer.eos_token_id
    pad_id = runtime.tokenizer.pad_token_id
    k_eff = min(int(cfg.teacher_topk), int(runtime.model.config.vocab_size))
    bs = 16

    for start in range(0, len(student_train), bs):
        chunk = student_train[start : start + bs]
        prompt_ids_list = [runtime.encode_prompt(t.prompt) for t in chunk]
        comp_ids_list: list[list[int]] = []
        comp_spans_list: list[list[tuple[int, int]]] = []
        for t in chunk:
            c_ids, c_spans = compute_teacher_token_byte_spans(runtime.tokenizer, t.answer)
            comp_ids_list.append(c_ids + [eos_id])
            comp_spans_list.append(c_spans)

        max_len = max(len(p) + len(c) - 1 for p, c in zip(prompt_ids_list, comp_ids_list))
        rows: list[list[int]] = []
        masks: list[list[int]] = []
        keep_positions: set[int] = set()
        for p, c in zip(prompt_ids_list, comp_ids_list):
            seq = p + c[:-1]
            pad_n = max_len - len(seq)
            rows.append(seq + [pad_id] * pad_n)
            masks.append([1] * len(seq) + [0] * pad_n)
            keep_positions.update(range(len(p) - 1, len(p) + len(c) - 1))

        positions = sorted(keep_positions)
        pos_tensor = torch.tensor(positions, dtype=torch.long, device=runtime.device)
        logits = runtime.forward(rows, masks, logits_to_keep=pos_tensor).logits.float()
        pos_to_col = {pos: col for col, pos in enumerate(positions)}

        for idx, task in enumerate(chunk):
            p = prompt_ids_list[idx]
            c = comp_ids_list[idx]
            spans = comp_spans_list[idx]
            comp_byte_len = len(task.answer.encode("utf-8"))
            steps: list[TeacherTopKStep] = []
            for j in range(len(c)):
                col = pos_to_col[len(p) - 1 + j]
                row_logits = logits[idx, col] / float(cfg.teacher_temperature)
                top_vals, top_ids = torch.topk(row_logits, k=k_eff, dim=-1)
                top_probs = F.softmax(top_vals, dim=-1).cpu().tolist()
                top_id_list = top_ids.cpu().tolist()
                is_eos = j == len(c) - 1
                if not is_eos and j < len(spans):
                    b_start, b_end = spans[j]
                else:
                    b_start, b_end = comp_byte_len, comp_byte_len
                steps.append(
                    TeacherTopKStep(
                        byte_start=int(b_start),
                        byte_end=int(b_end),
                        is_eos_step=is_eos,
                        topk_token_ids=tuple(int(x) for x in top_id_list),
                        topk_probs=tuple(float(x) for x in top_probs),
                    )
                )
            cache[task.id] = steps
        clear_device_cache(runtime.device)
    return cache


def _prealign_student_targets(
    student_train: Sequence[CrossTokTask],
    teacher_topk_cache: dict[str, list[TeacherTopKStep]],
    student_tokenizer: CustomHybridBPETokenizer,
    teacher_tokenizer,
) -> tuple[dict[str, AlignedDistillTargets], float]:
    t0 = perf_counter()
    byte_cache = TeacherTokenByteCache(teacher_tokenizer)
    projector = XTokenSparseProjector(student_tokenizer)
    aligned: dict[str, AlignedDistillTargets] = {}
    for task in student_train:
        s_prompt_ids = student_tokenizer.encode(_student_prompt_text(task), add_bos=True, add_eos=False)
        aligned[task.id] = align_teacher_topk_to_student(
            completion_text=task.answer,
            teacher_steps=teacher_topk_cache[task.id],
            student_prompt_ids=s_prompt_ids,
            student_tokenizer=student_tokenizer,
            teacher_byte_cache=byte_cache,
            xtoken_projector=projector,
        )
    return aligned, perf_counter() - t0


# ---------------------------------------------------------------------------
# Student Evaluation (Pass@1, Pass@4, Teacher-Forced NLL)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_student_pass_at_1(
    student: CrossVocabStudent,
    tasks: Sequence[CrossTokTask],
    *,
    cfg: BenchmarkConfig,
    seed: int,
) -> list[int]:
    outcomes: list[int] = []
    bs = cfg.eval_batch_size
    for start in range(0, len(tasks), bs):
        chunk = tasks[start : start + bs]
        prompts = [_student_prompt_text(t) for t in chunk]
        gens = student.generate(
            prompts,
            draws=1,
            max_new_tokens=cfg.max_new_tokens_student,
            temperature=0.0,
            top_p=1.0,
            seed=seed * 1013 + start,
            use_cache=True,
        )
        for task, g in zip(chunk, gens):
            outcomes.append(1 if verify_cross_tok_answer(task, str(g["text"])) else 0)
        clear_device_cache(student.device)
    return outcomes


@torch.no_grad()
def evaluate_student_full(
    student: CrossVocabStudent,
    heldout_id: Sequence[CrossTokTask],
    heldout_ood: Sequence[CrossTokTask],
    *,
    cfg: BenchmarkConfig,
    seed: int,
) -> dict[str, object]:
    """Chunked evaluation of ID & OOD Pass@1, Pass@4, and teacher-forced NLL."""
    t0 = perf_counter()
    id_p1 = evaluate_student_pass_at_1(student, heldout_id, cfg=cfg, seed=seed * 71 + 1)
    ood_p1 = evaluate_student_pass_at_1(student, heldout_ood, cfg=cfg, seed=seed * 71 + 2)

    def _pass_at_4(tasks: Sequence[CrossTokTask], salt: int) -> list[int]:
        out: list[int] = []
        chunk_sz = cfg.pass4_prompt_chunk
        for start in range(0, len(tasks), chunk_sz):
            chunk = tasks[start : start + chunk_sz]
            prompts = [_student_prompt_text(t) for t in chunk]
            gens = student.generate(
                prompts,
                draws=4,
                max_new_tokens=cfg.max_new_tokens_student,
                temperature=cfg.pass4_temperature,
                top_p=cfg.pass4_top_p,
                seed=seed * 1307 + salt * 10000 + start,
                use_cache=True,
            )
            for idx, task in enumerate(chunk):
                ok = any(verify_cross_tok_answer(task, str(gens[idx * 4 + d]["text"])) for d in range(4))
                out.append(1 if ok else 0)
            clear_device_cache(student.device)
        return out

    def _mean_nll(tasks: Sequence[CrossTokTask]) -> float:
        total_nll = 0.0
        total_toks = 0
        bs = min(cfg.eval_batch_size, 25)
        for start in range(0, len(tasks), bs):
            chunk = tasks[start : start + bs]
            seqs = [
                (student.encode_prompt(_student_prompt_text(t)), student.encode_completion(t.answer, eos=True))
                for t in chunk
            ]
            lps, _, _ = student.teacher_forcing_batch(seqs, return_hidden=False)
            for lp in lps:
                total_nll += float((-lp).sum().item())
                total_toks += int(lp.numel())
            clear_device_cache(student.device)
        return total_nll / max(1, total_toks)

    id_p4 = _pass_at_4(heldout_id, salt=1)
    ood_p4 = _pass_at_4(heldout_ood, salt=2)
    id_nll = _mean_nll(heldout_id)
    ood_nll = _mean_nll(heldout_ood)
    overall_p1 = id_p1 + ood_p1
    overall_p4 = id_p4 + ood_p4
    overall_nll = (id_nll * len(heldout_id) + ood_nll * len(heldout_ood)) / max(1, len(overall_p1))
    eval_wall = perf_counter() - t0

    return {
        "id_pass_at_1_outcomes": id_p1,
        "ood_pass_at_1_outcomes": ood_p1,
        "overall_pass_at_1_outcomes": overall_p1,
        "id_pass_at_4_outcomes": id_p4,
        "ood_pass_at_4_outcomes": ood_p4,
        "overall_pass_at_4_outcomes": overall_p4,
        "id_pass_at_1": sum(id_p1) / len(id_p1),
        "ood_pass_at_1": sum(ood_p1) / len(ood_p1),
        "overall_pass_at_1": sum(overall_p1) / len(overall_p1),
        "id_pass_at_4": sum(id_p4) / len(id_p4),
        "ood_pass_at_4": sum(ood_p4) / len(ood_p4),
        "overall_pass_at_4": sum(overall_p4) / len(overall_p4),
        "id_nll": id_nll,
        "ood_nll": ood_nll,
        "overall_nll": overall_nll,
        "eval_wall_seconds": eval_wall,
    }


# ---------------------------------------------------------------------------
# Five Arm Training Procedures
# ---------------------------------------------------------------------------


def _make_student_optimizer(
    student: CrossVocabStudent,
    cfg: BenchmarkConfig,
) -> tuple[torch.optim.Optimizer, list[float], list[nn.Parameter]]:
    groups: list[dict[str, object]] = [
        {"params": list(student._lora_params), "lr": cfg.lr_lora},
        {"params": [student.student_embed.weight, student.student_lm_head.weight], "lr": cfg.lr_io},
    ]
    base_lrs = [cfg.lr_lora, cfg.lr_io]
    all_params: list[nn.Parameter] = list(student._lora_params) + [
        student.student_embed.weight,
        student.student_lm_head.weight,
    ]
    if student.bridge is not None:
        b_params = list(student.bridge.parameters())
        groups.append({"params": b_params, "lr": cfg.lr_bridge})
        base_lrs.append(cfg.lr_bridge)
        all_params.extend(b_params)
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay, foreach=False)
    return optimizer, base_lrs, all_params


def _train_sft_or_bridge_phase(
    student: CrossVocabStudent,
    student_train: Sequence[CrossTokTask],
    *,
    steps: int,
    cfg: BenchmarkConfig,
    seed: int,
    mode: str,  # "sft_gold", "pure_text_luffy", "bld", "xtoken"
    verified_teacher_texts: dict[str, str] | None = None,
    aligned_targets: dict[str, AlignedDistillTargets] | None = None,
) -> dict[str, object]:
    """Run `steps` gradient updates for gold SFT, pure-text LUFFY, BLD bridge, or X-Token bridge."""
    optimizer, base_lrs, all_params = _make_student_optimizer(student, cfg)
    gen = torch.Generator(device="cpu").manual_seed(seed * 3571 + len(mode) * 31)
    order: list[int] = []
    losses: list[float] = []
    aux_losses: list[float] = []

    # Pre-encode sequences once for clean deterministic indexing.
    encoded_gold: dict[str, tuple[list[int], list[int]]] = {
        t.id: (student.encode_prompt(_student_prompt_text(t)), student.encode_completion(t.answer, eos=True))
        for t in student_train
    }
    encoded_teacher_text: dict[str, tuple[list[int], list[int]]] = {}
    if verified_teacher_texts:
        for t in student_train:
            txt = verified_teacher_texts.get(t.id)
            if txt is not None:
                encoded_teacher_text[t.id] = (
                    student.encode_prompt(_student_prompt_text(t)),
                    student.encode_completion(txt, eos=True),
                )

    t0 = perf_counter()
    for step in range(steps):
        while len(order) < cfg.batch_size:
            order.extend(torch.randperm(len(student_train), generator=gen).tolist())
        batch_idx = order[: cfg.batch_size]
        order = order[cfg.batch_size :]
        batch_tasks = [student_train[i] for i in batch_idx]

        _set_optimizer_lr_scales(optimizer, base_lrs, _lr_scale(step, steps))
        optimizer.zero_grad(set_to_none=True)

        if mode == "sft_gold":
            seqs = [encoded_gold[t.id] for t in batch_tasks]
            lps, _, _ = student.teacher_forcing_batch(seqs, return_hidden=False)
            loss = torch.stack([-lp.mean() for lp in lps]).mean()
            aux_val = 0.0

        elif mode == "pure_text_luffy":
            # Pure-text cross-tokenizer LUFFY baseline (NO conversion bridge):
            # Re-encoded verified teacher text weighted by reshaped importance weight p/(p+gamma);
            # unverified tasks fall back to standard gold SFT so zero steps are wasted.
            seqs: list[tuple[list[int], list[int]]] = []
            is_teacher_trace: list[bool] = []
            for t in batch_tasks:
                if t.id in encoded_teacher_text:
                    seqs.append(encoded_teacher_text[t.id])
                    is_teacher_trace.append(True)
                else:
                    seqs.append(encoded_gold[t.id])
                    is_teacher_trace.append(False)
            lps, _, _ = student.teacher_forcing_batch(seqs, return_hidden=False)
            per_item: list[Tensor] = []
            luffy_w_sum = 0.0
            luffy_cnt = 0
            for lp, from_teacher in zip(lps, is_teacher_trace):
                if from_teacher:
                    p_det = lp.detach().clamp(min=-20.0, max=0.0).exp()
                    w = p_det / (p_det + float(cfg.luffy_gamma))
                    # Self-normalize relative LUFFY token weights to preserve p/(p+gamma) shaping
                    # without collapsing global step size at cold-start custom-vocab probabilities.
                    w_norm = w / w.mean().detach().clamp(min=0.05)
                    per_item.append(-(w_norm * lp).mean())
                    luffy_w_sum += float(w.mean().item())
                    luffy_cnt += 1
                else:
                    per_item.append(-lp.mean())
            loss = torch.stack(per_item).mean()
            aux_val = luffy_w_sum / max(1, luffy_cnt)

        elif mode in ("bld", "xtoken"):
            if student.bridge is None or aligned_targets is None:
                raise RuntimeError(f"Bridge and aligned_targets required for mode={mode}")
            batch_aligned = [aligned_targets[t.id] for t in batch_tasks]
            seqs = [(list(a.student_prompt_ids), list(a.student_completion_ids)) for a in batch_aligned]
            lps, logits_list, hidden_list = student.teacher_forcing_batch(seqs, return_hidden=True)
            assert hidden_list is not None

            sft_loss = torch.stack([-lp.mean() for lp in lps]).mean()
            cat_hidden = torch.cat(hidden_list, dim=0)
            cat_logits = torch.cat(logits_list, dim=0)
            if mode == "bld":
                cat_targets = torch.cat([a.bld_byte_targets for a in batch_aligned], dim=0).to(student.device)
            else:
                cat_targets = torch.cat([a.xtoken_proj_targets for a in batch_aligned], dim=0).to(student.device)

            bridge_loss, _ = student.bridge.compute_loss(cat_hidden, cat_logits, cat_targets)
            loss = sft_loss + float(cfg.bridge_loss_weight) * bridge_loss
            aux_val = float(bridge_loss.detach().item())
        else:
            raise ValueError(f"Unknown training phase mode: {mode}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, cfg.clip_norm)
        optimizer.step()
        losses.append(float(loss.detach().item()))
        aux_losses.append(aux_val)
        if (step + 1) % 16 == 0:
            clear_device_cache(student.device)

    _sync_device(student.device)
    wall = perf_counter() - t0
    return {
        "mode": mode,
        "steps": steps,
        "loss_first": losses[0] if losses else 0.0,
        "loss_last": losses[-1] if losses else 0.0,
        "aux_mean": sum(aux_losses) / max(1, len(aux_losses)),
        "wall_seconds": wall,
    }


def _train_fork_luffy_gspo_cispo_phase(
    student: CrossVocabStudent,
    student_train: Sequence[CrossTokTask],
    student_val: Sequence[CrossTokTask],
    verified_teacher_texts: dict[str, str],
    *,
    steps: int,
    cfg: BenchmarkConfig,
    seed: int,
) -> dict[str, object]:
    """Phase-2 online RL: 0/K all-wrong Fork-Prefix LUFFY + mixed-group Dr. GSPO-CISPO.

    Guardrail discipline:
      - Uses ONLY verifier greedy Pass@1 on `student_val` for checkpoint selection & rollback.
      - STRICTLY NEVER computes or uses validation NLL for rollback (`nll_rollback_used == False`).
    """
    t0 = perf_counter()
    # Reference snapshot from end of Phase 1 for low-variance KL anchor & initial Pass@1 guardrail.
    ref_snapshot = student.snapshot_native_state()
    best_snapshot = {k: v.clone() for k, v in ref_snapshot.items()}

    val_p1_init = evaluate_student_pass_at_1(student, student_val, cfg=cfg, seed=seed * 9001 + 1)
    best_val_p1 = sum(val_p1_init) / len(val_p1_init)
    val_p1_trace: list[dict[str, float | int]] = [{"step": 0, "val_pass_at_1": best_val_p1}]
    guardrail_rollbacks = 0

    # Train ONLY native student parameters during RL phase (bridge stays detached/untrained here).
    rl_groups = [
        {"params": list(student._lora_params), "lr": cfg.lr_lora * 0.45},
        {"params": [student.student_embed.weight, student.student_lm_head.weight], "lr": cfg.lr_io * 0.35},
    ]
    base_lrs = [cfg.lr_lora * 0.45, cfg.lr_io * 0.35]
    rl_params: list[nn.Parameter] = list(student._lora_params) + [
        student.student_embed.weight,
        student.student_lm_head.weight,
    ]
    optimizer = torch.optim.AdamW(rl_groups, weight_decay=cfg.weight_decay, foreach=False)

    gen = torch.Generator(device="cpu").manual_seed(seed * 6133 + 45)
    prompt_order: list[int] = []
    step_idx = 0
    round_idx = 0
    mixed_groups_total = 0
    all_wrong_groups_total = 0
    all_right_groups_total = 0
    fork_injections_total = 0
    checkpoint_step = max(1, steps // 2)

    while step_idx < steps:
        round_idx += 1
        b_prompts = min(cfg.rl_prompts_per_rollout, len(student_train))
        while len(prompt_order) < b_prompts:
            prompt_order.extend(torch.randperm(len(student_train), generator=gen).tolist())
        chosen = prompt_order[:b_prompts]
        prompt_order = prompt_order[b_prompts:]
        batch_tasks = [student_train[i] for i in chosen]

        # 1. On-policy group rollouts (K=cfg.rl_draws per prompt)
        prompts_text = [_student_prompt_text(t) for t in batch_tasks]
        gens = student.generate(
            prompts_text,
            draws=cfg.rl_draws,
            max_new_tokens=cfg.max_new_tokens_student,
            temperature=cfg.rl_temperature,
            top_p=cfg.rl_top_p,
            seed=seed * 2719 + round_idx * 97 + 13,
            use_cache=True,
        )

        # Partition groups: mixed -> Dr. GSPO-CISPO; 0/K all_wrong -> Fork-Prefix LUFFY.
        mixed_records: list[tuple[list[int], list[int], list[float], float]] = []
        fork_records: list[tuple[list[int], list[int], int]] = []  # (prompt_ids, teacher_comp_ids, fork_idx)

        for p_idx, task in enumerate(batch_tasks):
            grp = gens[p_idx * cfg.rl_draws : (p_idx + 1) * cfg.rl_draws]
            rewards = [1.0 if verify_cross_tok_answer(task, str(g["text"])) else 0.0 for g in grp]
            n_pos = int(sum(rewards))
            if 0 < n_pos < cfg.rl_draws:
                mixed_groups_total += 1
                mean_r = sum(rewards) / len(rewards)
                for g, r in zip(grp, rewards):
                    comp = list(g["completion_ids"])
                    if comp:
                        # Unbiased Dr. GRPO/GSPO group-centered advantage (no std division).
                        adv = float(r - mean_r)
                        mixed_records.append((list(g["prompt_ids"]), comp, list(g["model_logprobs"]), adv))
            elif n_pos == 0:
                all_wrong_groups_total += 1
                # 0/K dead-zone: inject verified teacher pure-text completion (re-encoded to student vocab)
                # at the longest common prefix fork point with the failed student rollouts.
                teacher_text = verified_teacher_texts.get(task.id)
                if teacher_text is not None:
                    p_ids = student.encode_prompt(_student_prompt_text(task))
                    t_comp = student.encode_completion(teacher_text, eos=True)
                    best_lcp = max(
                        (_longest_common_prefix_len(t_comp, g["completion_ids"]) for g in grp),
                        default=0,
                    )
                    # Ensure at least the final token after fork is trained.
                    fork_pos = min(best_lcp, max(0, len(t_comp) - 1))
                    fork_records.append((p_ids, t_comp, fork_pos))
                    fork_injections_total += 1
            else:
                all_right_groups_total += 1

        # Precompute reference log-probs for KL anchor on mixed records (zero extra memory copy via snapshot swap).
        ref_lps_mixed: list[Tensor] = []
        if mixed_records:
            live_snap = student.snapshot_native_state()
            student.restore_native_state(ref_snapshot)
            with torch.no_grad():
                ref_seqs = [(p, c) for p, c, _, _ in mixed_records]
                ref_raw, _, _ = student.teacher_forcing_batch(ref_seqs, return_hidden=False)
                ref_lps_mixed = [t.detach() for t in ref_raw]
            student.restore_native_state(live_snap)

        # 2. Inner PPO/CISPO + Fork-LUFFY updates for this rollout round.
        updates_this_round = min(cfg.rl_updates_per_rollout, steps - step_idx)
        for _ in range(updates_this_round):
            _set_optimizer_lr_scales(optimizer, base_lrs, _lr_scale(step_idx, steps, warmup_steps=2))
            optimizer.zero_grad(set_to_none=True)
            loss_terms: list[Tensor] = []

            if mixed_records:
                seqs = [(p, c) for p, c, _, _ in mixed_records]
                cur_lps, _, _ = student.teacher_forcing_batch(seqs, return_hidden=False)
                gspo_terms: list[Tensor] = []
                kl_terms: list[Tensor] = []
                low = max(1e-3, 1.0 - float(cfg.rl_clip_eps))
                high = 1.0 + float(cfg.rl_clip_eps)
                for cur_lp, ref_lp, (_, _, old_lp_list, adv) in zip(cur_lps, ref_lps_mixed, mixed_records):
                    old_lp = torch.tensor(old_lp_list, dtype=torch.float32, device=student.device)
                    # GSPO sequence-level length-normalized log importance ratio + CISPO detached clip.
                    seq_log_ratio = (cur_lp - old_lp).mean().clamp(min=-8.0, max=8.0)
                    seq_weight = seq_log_ratio.detach().exp().clamp(min=low, max=high)
                    gspo_terms.append(-(seq_weight * adv * cur_lp.mean()))
                    kl_terms.append(_low_var_kl(cur_lp, ref_lp))
                loss_terms.append(
                    torch.stack(gspo_terms).mean() + float(cfg.rl_kl_beta) * torch.stack(kl_terms).mean()
                )

            if fork_records:
                f_seqs = [(p, c) for p, c, _ in fork_records]
                f_lps, _, _ = student.teacher_forcing_batch(f_seqs, return_hidden=False)
                fork_terms: list[Tensor] = []
                for lp, (_, _, fork_pos) in zip(f_lps, fork_records):
                    # Apply LUFFY reshaped importance weight p/(p+gamma) on post-fork tokens.
                    suffix_lp = lp[fork_pos:] if fork_pos < lp.numel() else lp
                    p_det = suffix_lp.detach().clamp(min=-20.0, max=0.0).exp()
                    w = p_det / (p_det + float(cfg.luffy_gamma))
                    w_norm = w / w.mean().detach().clamp(min=0.05)
                    fork_terms.append(-(w_norm * suffix_lp).mean())
                loss_terms.append(torch.stack(fork_terms).mean())

            if loss_terms:
                total_loss = torch.stack(loss_terms).mean()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(rl_params, cfg.clip_norm)
                optimizer.step()

            step_idx += 1

            # Verifier Pass@1 guardrail check at mid-point and end (STRICTLY NO NLL rollback!).
            if step_idx == checkpoint_step or step_idx == steps:
                clear_device_cache(student.device)
                val_p1 = evaluate_student_pass_at_1(student, student_val, cfg=cfg, seed=seed * 9001 + step_idx + 5)
                cur_val_p1 = sum(val_p1) / len(val_p1)
                val_p1_trace.append({"step": step_idx, "val_pass_at_1": cur_val_p1})
                if cur_val_p1 >= best_val_p1:
                    best_val_p1 = cur_val_p1
                    best_snapshot = student.snapshot_native_state()
                else:
                    # Regressed on verifier Pass@1 -> restore best Pass@1 checkpoint.
                    student.restore_native_state(best_snapshot)
                    guardrail_rollbacks += 1

        clear_device_cache(student.device)

    # Ensure final state is the best verifier Pass@1 checkpoint.
    student.restore_native_state(best_snapshot)
    _sync_device(student.device)
    wall = perf_counter() - t0
    return {
        "steps": steps,
        "rollout_rounds": round_idx,
        "mixed_groups": mixed_groups_total,
        "all_wrong_groups": all_wrong_groups_total,
        "all_right_groups": all_right_groups_total,
        "fork_injections": fork_injections_total,
        "guardrail_metric": "val_pass_at_1",
        "nll_rollback_used": False,
        "val_pass_at_1_init": val_p1_trace[0]["val_pass_at_1"],
        "val_pass_at_1_best": best_val_p1,
        "val_pass_at_1_trace": val_p1_trace,
        "guardrail_rollbacks": guardrail_rollbacks,
        "wall_seconds": wall,
    }


# ---------------------------------------------------------------------------
# Single-Seed Orchestration & Multi-Seed Statistical Aggregation
# ---------------------------------------------------------------------------


def _run_single_seed(
    runtime: QwenRuntime,
    bundle: CrossTokDatasetBundle,
    student_tokenizer: CustomHybridBPETokenizer,
    *,
    cfg: BenchmarkConfig,
    seed: int,
) -> dict[str, object]:
    """Run teacher pretraining + all 5 matched-budget student arms for one seed."""
    print(f"\n[cross_tok_bridge] === Seed {seed} ===", flush=True)
    seed_t0 = perf_counter()

    # 1. Pretrain real teacher LoRA on disjoint teacher_pretrain split.
    runtime.restore_base()
    teacher_train_info, _ = _train_teacher_lora(runtime, bundle.teacher_pretrain, cfg=cfg, seed=seed)
    teacher_id_outcomes = _eval_teacher_greedy(runtime, bundle.heldout_id, cfg=cfg, seed=seed * 13 + 1)
    teacher_ood_outcomes = _eval_teacher_greedy(runtime, bundle.heldout_ood, cfg=cfg, seed=seed * 13 + 2)
    teacher_id_p1 = sum(teacher_id_outcomes) / len(teacher_id_outcomes)
    teacher_ood_p1 = sum(teacher_ood_outcomes) / len(teacher_ood_outcomes)
    teacher_overall_p1 = (sum(teacher_id_outcomes) + sum(teacher_ood_outcomes)) / (
        len(teacher_id_outcomes) + len(teacher_ood_outcomes)
    )

    # Harvest verified pure-text teacher completions & top-32 soft distributions on student_train.
    t_cache0 = perf_counter()
    verified_teacher_texts, harvest_stats = _harvest_teacher_verified_texts(
        runtime, bundle.student_train, cfg=cfg, seed=seed
    )
    teacher_topk_cache = _extract_teacher_topk_cache(runtime, bundle.student_train, cfg=cfg)
    teacher_cache_wall = perf_counter() - t_cache0

    # Release teacher LoRA cleanly so shared frozen backbone returns to pristine base weights.
    runtime.finish_adapter(fold=False)
    runtime.assert_pristine()
    clear_device_cache(runtime.device)

    print(
        f"  [teacher] ID P@1={teacher_id_p1*100:.1f}% OOD P@1={teacher_ood_p1*100:.1f}% "
        f"Overall={teacher_overall_p1*100:.1f}% | verified_train_text={harvest_stats['verified_teacher_text_count']}/{harvest_stats['total_train_tasks']} "
        f"(train={teacher_train_info['wall_seconds']:.1f}s, cache={teacher_cache_wall:.1f}s)",
        flush=True,
    )

    # Pre-align teacher top-32 targets to student token boundaries (exact UTF-8 byte alignment).
    aligned_targets, align_wall = _prealign_student_targets(
        bundle.student_train, teacher_topk_cache, student_tokenizer, runtime.tokenizer
    )

    # 2. Construct identical initial student weights shared across ALL 5 arms for this seed.
    init_embed, init_head = _init_student_io_weights_from_teacher(
        runtime.model, runtime.tokenizer, student_tokenizer, seed=seed
    )
    probe_texts = [_student_prompt_text(t) for t in bundle.student_val[:4]]
    probe_encoded = [student_tokenizer.encode(p, add_bos=True, add_eos=False) for p in probe_texts]
    probe_w = max(len(x) for x in probe_encoded)
    probe_ids = torch.tensor(
        [x + [student_tokenizer.pad_token_id] * (probe_w - len(x)) for x in probe_encoded],
        dtype=torch.long,
        device=runtime.device,
    )
    probe_mask = torch.tensor(
        [[1] * len(x) + [0] * (probe_w - len(x)) for x in probe_encoded],
        dtype=torch.long,
        device=runtime.device,
    )

    def _spawn_identical_student() -> CrossVocabStudent:
        runtime.assert_pristine()
        return CrossVocabStudent(
            runtime,
            student_tokenizer,
            init_embed=init_embed,
            init_head=init_head,
            seed=seed * 5003 + 45,
            lora_rank=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
        )

    # Measure untrained initial student baseline & exact SHA-256 fingerprint.
    init_student = _spawn_identical_student()
    init_fingerprint = init_student.state_fingerprint()
    init_id_p1_list = evaluate_student_pass_at_1(init_student, bundle.heldout_id, cfg=cfg, seed=seed * 29 + 1)
    init_ood_p1_list = evaluate_student_pass_at_1(init_student, bundle.heldout_ood, cfg=cfg, seed=seed * 29 + 2)
    init_student_id_p1 = sum(init_id_p1_list) / len(init_id_p1_list)
    init_student_ood_p1 = sum(init_ood_p1_list) / len(init_ood_p1_list)
    init_student.release()
    runtime.assert_pristine()
    clear_device_cache(runtime.device)
    print(
        f"  [init_student] ID P@1={init_student_id_p1*100:.1f}% OOD P@1={init_student_ood_p1*100:.1f}% "
        f"(sha256={init_fingerprint[:12]})",
        flush=True,
    )

    arms_out: dict[str, dict[str, object]] = {}
    val_p1_for_bridge_choice: dict[str, float] = {}

    # 3. Execute all 5 matched-budget arms from identical initial weights.
    for arm_name in ARM_ORDER:
        student = _spawn_identical_student()
        arm_init_sha = student.state_fingerprint()
        if arm_init_sha != init_fingerprint:
            student.release()
            raise RuntimeError(f"Initial student fingerprint mismatch for {arm_name}: {arm_init_sha} != {init_fingerprint}")

        arm_t0 = perf_counter()
        phase_logs: dict[str, object] = {}
        selected_bridge_for_arm4: str | None = None

        if arm_name == "arm0_student_sft_gold":
            phase_logs["sft"] = _train_sft_or_bridge_phase(
                student,
                bundle.student_train,
                steps=cfg.total_steps,
                cfg=cfg,
                seed=seed,
                mode="sft_gold",
            )
            detach_audit = DetachableBridgeHost.detach_and_audit(student, probe_ids, probe_mask)

        elif arm_name == "arm1_pure_text_fork_luffy":
            rl_steps = cfg.total_steps - cfg.warmup_steps
            phase_logs["phase1_pure_text_luffy"] = _train_sft_or_bridge_phase(
                student,
                bundle.student_train,
                steps=cfg.warmup_steps,
                cfg=cfg,
                seed=seed,
                mode="pure_text_luffy",
                verified_teacher_texts=verified_teacher_texts,
            )
            phase_logs["phase2_fork_luffy_gspo_cispo"] = _train_fork_luffy_gspo_cispo_phase(
                student,
                bundle.student_train,
                bundle.student_val,
                verified_teacher_texts,
                steps=rl_steps,
                cfg=cfg,
                seed=seed,
            )
            detach_audit = DetachableBridgeHost.detach_and_audit(student, probe_ids, probe_mask)

        elif arm_name == "arm2_bld_byte_bridge":
            bridge = BLDByteBridge(
                student.hidden_size,
                student_tokenizer,
                bottleneck_dim=cfg.bld_bottleneck_dim,
                temperature=cfg.teacher_temperature,
            )
            student.attach_bridge(bridge)
            phase_logs["bld_distill"] = _train_sft_or_bridge_phase(
                student,
                bundle.student_train,
                steps=cfg.total_steps,
                cfg=cfg,
                seed=seed,
                mode="bld",
                aligned_targets=aligned_targets,
            )
            detach_audit = DetachableBridgeHost.detach_and_audit(student, probe_ids, probe_mask)
            val_p1 = evaluate_student_pass_at_1(student, bundle.student_val, cfg=cfg, seed=seed * 701 + 2)
            val_p1_for_bridge_choice["bld"] = sum(val_p1) / len(val_p1)

        elif arm_name == "arm3_xtoken_proj_bridge":
            bridge = XTokenProjBridge(
                student.hidden_size,
                student_tokenizer.vocab_size,
                rank=cfg.xtoken_rank,
                temperature=cfg.teacher_temperature,
            )
            student.attach_bridge(bridge)
            phase_logs["xtoken_distill"] = _train_sft_or_bridge_phase(
                student,
                bundle.student_train,
                steps=cfg.total_steps,
                cfg=cfg,
                seed=seed,
                mode="xtoken",
                aligned_targets=aligned_targets,
            )
            detach_audit = DetachableBridgeHost.detach_and_audit(student, probe_ids, probe_mask)
            val_p1 = evaluate_student_pass_at_1(student, bundle.student_val, cfg=cfg, seed=seed * 701 + 3)
            val_p1_for_bridge_choice["xtoken"] = sum(val_p1) / len(val_p1)

        elif arm_name == "arm4_bridge_plus_fork_luffy":
            # Select best detachable bridge strictly on student_val Pass@1 (zero held-out leakage).
            bld_val = val_p1_for_bridge_choice.get("bld", 0.0)
            xtok_val = val_p1_for_bridge_choice.get("xtoken", 0.0)
            selected_bridge_for_arm4 = "xtoken" if xtok_val > bld_val else "bld"
            if selected_bridge_for_arm4 == "bld":
                bridge = BLDByteBridge(
                    student.hidden_size,
                    student_tokenizer,
                    bottleneck_dim=cfg.bld_bottleneck_dim,
                    temperature=cfg.teacher_temperature,
                )
            else:
                bridge = XTokenProjBridge(
                    student.hidden_size,
                    student_tokenizer.vocab_size,
                    rank=cfg.xtoken_rank,
                    temperature=cfg.teacher_temperature,
                )
            student.attach_bridge(bridge)
            rl_steps = cfg.total_steps - cfg.warmup_steps
            phase_logs["phase1_bridge_warmup"] = _train_sft_or_bridge_phase(
                student,
                bundle.student_train,
                steps=cfg.warmup_steps,
                cfg=cfg,
                seed=seed,
                mode=selected_bridge_for_arm4,
                aligned_targets=aligned_targets,
            )
            # Detach bridge before Phase-2 online RL & audit zero-drift detachment.
            detach_audit = DetachableBridgeHost.detach_and_audit(student, probe_ids, probe_mask)
            phase_logs["phase2_fork_luffy_gspo_cispo"] = _train_fork_luffy_gspo_cispo_phase(
                student,
                bundle.student_train,
                bundle.student_val,
                verified_teacher_texts,
                steps=rl_steps,
                cfg=cfg,
                seed=seed,
            )
        else:
            student.release()
            raise ValueError(f"Unknown arm: {arm_name}")

        train_wall = perf_counter() - arm_t0
        assert_zero_hooks(runtime.model)
        eval_metrics = evaluate_student_full(
            student, bundle.heldout_id, bundle.heldout_ood, cfg=cfg, seed=seed * 17 + ARM_ORDER.index(arm_name)
        )
        total_arm_wall = perf_counter() - arm_t0

        student.release()
        runtime.assert_pristine()
        clear_device_cache(runtime.device)

        arms_out[arm_name] = {
            "init_student_sha256": arm_init_sha,
            "total_gradient_steps": cfg.total_steps,
            "train_wall_seconds": train_wall,
            "step_wall_seconds": train_wall / max(1, cfg.total_steps),
            "eval_wall_seconds": eval_metrics["eval_wall_seconds"],
            "total_wall_seconds": total_arm_wall,
            "selected_bridge_kind": selected_bridge_for_arm4,
            "bridge_val_scores": dict(val_p1_for_bridge_choice) if arm_name == "arm4_bridge_plus_fork_luffy" else None,
            "detachment_audit": detach_audit,
            "extra_inference_params": detach_audit["extra_inference_params"],
            "max_abs_logit_diff_after_detach": detach_audit["max_abs_logit_diff"],
            "phase_logs": phase_logs,
            "metrics": eval_metrics,
        }
        print(
            f"  [{arm_name:28s}] ID P@1={eval_metrics['id_pass_at_1']*100:5.1f}% "
            f"OOD P@1={eval_metrics['ood_pass_at_1']*100:5.1f}% "
            f"All P@1={eval_metrics['overall_pass_at_1']*100:5.1f}% "
            f"P@4={eval_metrics['overall_pass_at_4']*100:5.1f}% "
            f"NLL={eval_metrics['overall_nll']:.3f} "
            f"ExtraP={detach_audit['extra_inference_params']} "
            f"Drift={detach_audit['max_abs_logit_diff']:.1f} "
            f"Wall={total_arm_wall:.1f}s",
            flush=True,
        )

    return {
        "seed": seed,
        "seed_wall_seconds": perf_counter() - seed_t0,
        "init_student": {
            "sha256": init_fingerprint,
            "id_pass_at_1": init_student_id_p1,
            "ood_pass_at_1": init_student_ood_p1,
            "overall_pass_at_1": (sum(init_id_p1_list) + sum(init_ood_p1_list))
            / (len(init_id_p1_list) + len(init_ood_p1_list)),
        },
        "teacher": {
            "train_info": teacher_train_info,
            "harvest_stats": harvest_stats,
            "cache_wall_seconds": teacher_cache_wall,
            "alignment_wall_seconds": align_wall,
            "id_pass_at_1": teacher_id_p1,
            "ood_pass_at_1": teacher_ood_p1,
            "overall_pass_at_1": teacher_overall_p1,
            "superior_to_init_student": bool(teacher_id_p1 > init_student_id_p1),
        },
        "arms": arms_out,
    }


def _aggregate_seeds(
    seed_results: Sequence[dict[str, object]],
    *,
    n_bootstrap: int,
) -> tuple[dict[str, object], dict[str, object]]:
    """Aggregate 3-seed metrics with exact Wilson CI, 2000-resample Bootstrap CI, and paired McNemar tests."""
    arm_summaries: dict[str, object] = {}
    pooled_overall: dict[str, list[int]] = {}
    pooled_id: dict[str, list[int]] = {}
    pooled_ood: dict[str, list[int]] = {}

    for arm in ARM_ORDER:
        id_p1_rows = [sr["arms"][arm]["metrics"]["id_pass_at_1_outcomes"] for sr in seed_results]
        ood_p1_rows = [sr["arms"][arm]["metrics"]["ood_pass_at_1_outcomes"] for sr in seed_results]
        ov_p1_rows = [sr["arms"][arm]["metrics"]["overall_pass_at_1_outcomes"] for sr in seed_results]
        id_p4_rows = [sr["arms"][arm]["metrics"]["id_pass_at_4_outcomes"] for sr in seed_results]
        ood_p4_rows = [sr["arms"][arm]["metrics"]["ood_pass_at_4_outcomes"] for sr in seed_results]
        ov_p4_rows = [sr["arms"][arm]["metrics"]["overall_pass_at_4_outcomes"] for sr in seed_results]

        pooled_id[arm] = [int(x) for row in id_p1_rows for x in row]
        pooled_ood[arm] = [int(x) for row in ood_p1_rows for x in row]
        pooled_overall[arm] = [int(x) for row in ov_p1_rows for x in row]

        nll_id_vals = [float(sr["arms"][arm]["metrics"]["id_nll"]) for sr in seed_results]
        nll_ood_vals = [float(sr["arms"][arm]["metrics"]["ood_nll"]) for sr in seed_results]
        nll_ov_vals = [float(sr["arms"][arm]["metrics"]["overall_nll"]) for sr in seed_results]
        step_walls = [float(sr["arms"][arm]["step_wall_seconds"]) for sr in seed_results]
        train_walls = [float(sr["arms"][arm]["train_wall_seconds"]) for sr in seed_results]
        total_walls = [float(sr["arms"][arm]["total_wall_seconds"]) for sr in seed_results]
        extra_params = [int(sr["arms"][arm]["extra_inference_params"]) for sr in seed_results]
        max_drifts = [float(sr["arms"][arm]["max_abs_logit_diff_after_detach"]) for sr in seed_results]

        arm_summaries[arm] = {
            "id_pass_at_1": summarize_binary_metric(id_p1_rows, n_resamples=n_bootstrap, seed=4501),
            "ood_pass_at_1": summarize_binary_metric(ood_p1_rows, n_resamples=n_bootstrap, seed=4502),
            "overall_pass_at_1": summarize_binary_metric(ov_p1_rows, n_resamples=n_bootstrap, seed=4503),
            "id_pass_at_4": summarize_binary_metric(id_p4_rows, n_resamples=n_bootstrap, seed=4504),
            "ood_pass_at_4": summarize_binary_metric(ood_p4_rows, n_resamples=n_bootstrap, seed=4505),
            "overall_pass_at_4": summarize_binary_metric(ov_p4_rows, n_resamples=n_bootstrap, seed=4506),
            "id_nll": {
                "mean": float(np.mean(nll_id_vals)),
                "std": float(np.std(nll_id_vals, ddof=1)) if len(nll_id_vals) > 1 else 0.0,
                "per_seed": nll_id_vals,
            },
            "ood_nll": {
                "mean": float(np.mean(nll_ood_vals)),
                "std": float(np.std(nll_ood_vals, ddof=1)) if len(nll_ood_vals) > 1 else 0.0,
                "per_seed": nll_ood_vals,
            },
            "overall_nll": {
                "mean": float(np.mean(nll_ov_vals)),
                "std": float(np.std(nll_ov_vals, ddof=1)) if len(nll_ov_vals) > 1 else 0.0,
                "per_seed": nll_ov_vals,
            },
            "step_wall_seconds": {
                "mean": float(np.mean(step_walls)),
                "per_seed": step_walls,
            },
            "train_wall_seconds": {
                "mean": float(np.mean(train_walls)),
                "per_seed": train_walls,
            },
            "total_wall_seconds": {
                "mean": float(np.mean(total_walls)),
                "per_seed": total_walls,
            },
            "extra_inference_params": max(extra_params),
            "max_abs_logit_diff_after_detach": max(max_drifts),
            "zero_extra_params_verified": all(p == 0 for p in extra_params) and all(d == 0.0 for d in max_drifts),
        }

    # Paired exact McNemar & 95% Bootstrap difference CI: every bridge arm vs arm0 & arm1 (+ arm1 vs arm0).
    comparisons: dict[str, object] = {}
    pairs_to_test = [
        ("arm2_bld_byte_bridge", "arm0_student_sft_gold"),
        ("arm2_bld_byte_bridge", "arm1_pure_text_fork_luffy"),
        ("arm3_xtoken_proj_bridge", "arm0_student_sft_gold"),
        ("arm3_xtoken_proj_bridge", "arm1_pure_text_fork_luffy"),
        ("arm4_bridge_plus_fork_luffy", "arm0_student_sft_gold"),
        ("arm4_bridge_plus_fork_luffy", "arm1_pure_text_fork_luffy"),
        ("arm4_bridge_plus_fork_luffy", "arm2_bld_byte_bridge"),
        ("arm4_bridge_plus_fork_luffy", "arm3_xtoken_proj_bridge"),
        ("arm1_pure_text_fork_luffy", "arm0_student_sft_gold"),
        ("arm2_bld_byte_bridge", "arm3_xtoken_proj_bridge"),
    ]
    for idx, (arm_a, arm_b) in enumerate(pairs_to_test):
        key = f"{arm_a}__vs__{arm_b}"
        ov_cmp = paired_comparison_summary(
            arm_a,
            pooled_overall[arm_a],
            arm_b,
            pooled_overall[arm_b],
            n_resamples=n_bootstrap,
            seed=4600 + idx * 3,
        )
        id_cmp = paired_comparison_summary(
            arm_a,
            pooled_id[arm_a],
            arm_b,
            pooled_id[arm_b],
            n_resamples=n_bootstrap,
            seed=4600 + idx * 3 + 1,
        )
        ood_cmp = paired_comparison_summary(
            arm_a,
            pooled_ood[arm_a],
            arm_b,
            pooled_ood[arm_b],
            n_resamples=n_bootstrap,
            seed=4600 + idx * 3 + 2,
        )
        diff = float(ov_cmp["diff_a_minus_b"])
        if diff > 1e-12:
            verdict = "WIN" if ov_cmp["significant_p05"] else "NUMERIC_WIN_NS"
        elif diff < -1e-12:
            verdict = "LOSS"
        else:
            verdict = "TIE"
        comparisons[key] = {
            "verdict_overall": verdict,
            "overall_pass_at_1": ov_cmp,
            "id_pass_at_1": id_cmp,
            "ood_pass_at_1": ood_cmp,
        }

    return arm_summaries, comparisons


# ---------------------------------------------------------------------------
# Main Real-Model & Mock-Model Entrypoints
# ---------------------------------------------------------------------------


def run_benchmark_with_runtime(
    runtime: QwenRuntime,
    *,
    cfg: BenchmarkConfig,
    bundle: CrossTokDatasetBundle | None = None,
    dtype_audit: dict[str, object] | None = None,
) -> dict[str, object]:
    """Run full 5-arm cross-tokenizer benchmark against any loaded QwenRuntime (real or mock)."""
    t0 = perf_counter()
    if bundle is None:
        bundle = build_dataset_300(dataset_seed=cfg.dataset_seed)

    student_tokenizer = CustomHybridBPETokenizer(
        vocab_size=cfg.student_vocab_size,
        max_token_bytes=cfg.student_max_token_bytes,
    )

    # Audit tokenizer mismatch & 100% lossless UTF-8 round-trip on held-out test samples.
    audit_texts = [f"{t.prompt} {t.answer}" for t in (bundle.heldout_id[:60] + bundle.heldout_ood[:40])]
    roundtrip_audit = student_tokenizer.verify_utf8_roundtrip(audit_texts)
    mismatch_audit = audit_tokenizer_mismatch(runtime.tokenizer, student_tokenizer, audit_texts)
    if not mismatch_audit.tokenizer_mismatch_verified:
        raise RuntimeError(f"Cross-tokenizer mismatch audit failed: {mismatch_audit.to_dict()}")
    if not roundtrip_audit["lossless_verified"]:
        raise RuntimeError(f"Custom tokenizer UTF-8 roundtrip audit failed: {roundtrip_audit}")

    seed_results: list[dict[str, object]] = []
    for seed in cfg.seeds:
        seed_results.append(
            _run_single_seed(runtime, bundle, student_tokenizer, cfg=cfg, seed=int(seed))
        )

    arm_summaries, comparisons = _aggregate_seeds(seed_results, n_bootstrap=cfg.n_bootstrap)

    teacher_id_rates = [float(sr["teacher"]["id_pass_at_1"]) for sr in seed_results]
    teacher_ood_rates = [float(sr["teacher"]["ood_pass_at_1"]) for sr in seed_results]
    init_id_rates = [float(sr["init_student"]["id_pass_at_1"]) for sr in seed_results]
    init_ood_rates = [float(sr["init_student"]["ood_pass_at_1"]) for sr in seed_results]

    return {
        "item": "item_45_cross_tok_bridge",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(cfg),
        "model_identity": dict(runtime.identity),
        "dtype_audit": dtype_audit or {"requested": str(runtime.dtype), "effective": str(runtime.dtype), "fallback": False},
        "custom_tokenizer": {
            "class": type(student_tokenizer).__name__,
            "vocab_size": student_tokenizer.vocab_size,
            "max_token_bytes": student_tokenizer.max_token_bytes,
            "vocab_fingerprint": student_tokenizer.vocab_fingerprint(),
            "utf8_roundtrip_audit": roundtrip_audit,
            "mismatch_audit": mismatch_audit.to_dict(),
            "tokenizer_mismatch_verified": mismatch_audit.tokenizer_mismatch_verified,
        },
        "dataset": {
            "overlap_audit": bundle.overlap_audit,
            "split_manifest": bundle.split_manifest,
        },
        "teacher_vs_init_student_summary": {
            "teacher_id_pass_at_1_mean": float(np.mean(teacher_id_rates)),
            "teacher_ood_pass_at_1_mean": float(np.mean(teacher_ood_rates)),
            "init_student_id_pass_at_1_mean": float(np.mean(init_id_rates)),
            "init_student_ood_pass_at_1_mean": float(np.mean(init_ood_rates)),
            "teacher_beats_init_student_all_seeds": all(sr["teacher"]["superior_to_init_student"] for sr in seed_results),
        },
        "arm_order": list(ARM_ORDER),
        "arm_summaries": arm_summaries,
        "paired_comparisons": comparisons,
        "per_seed_results": seed_results,
        "total_wall_seconds": perf_counter() - t0,
    }


def run_benchmark(
    *,
    cfg: BenchmarkConfig,
    device: str = "mps",
    dtype: str = "bfloat16",
    model_path: str | None = None,
    out_path: Path | str = ROOT / OFFICIAL_RESULTS_PATH,
    formal: bool = True,
) -> dict[str, object]:
    """Acquire repo-level MODEL_LOCK, probe MPS bfloat16 stability, run 5-arm benchmark, and publish JSON atomically."""
    baseline = capture_integrity_baseline(root=ROOT)
    t_total = perf_counter()

    with file_lock(MODEL_LOCK) as lock_info:
        print(f"[cross_tok_bridge] Acquired MODEL_LOCK ({MODEL_LOCK}, wait={lock_info['wait_seconds']:.2f}s)", flush=True)
        requested_dtype = str(dtype)
        effective_dtype = requested_dtype
        effective_cfg = cfg
        fallback_used = False
        fallback_reason = "none"

        runtime = QwenRuntime.load(model_path=model_path, device=device, dtype=requested_dtype, top_blocks=cfg.top_blocks)
        if runtime.device.type == "mps" and runtime.dtype == torch.bfloat16:
            stable, reason = probe_mps_bfloat16_stability(runtime.model, runtime.device)
            if not stable:
                print(
                    f"[cross_tok_bridge] WARNING: MPS bfloat16 probe failed ({reason}); falling back to float32 with small batch.",
                    flush=True,
                )
                del runtime
                clear_device_cache(torch.device("mps"))
                effective_dtype = "float32"
                fallback_used = True
                fallback_reason = reason
                effective_cfg = BenchmarkConfig(**{**asdict(cfg), "batch_size": min(4, cfg.batch_size), "eval_batch_size": min(25, cfg.eval_batch_size)})
                runtime = QwenRuntime.load(
                    model_path=model_path, device=device, dtype=effective_dtype, top_blocks=effective_cfg.top_blocks
                )

        dtype_audit = {
            "requested_dtype": requested_dtype,
            "effective_dtype": effective_dtype,
            "fallback_triggered": fallback_used,
            "fallback_reason": fallback_reason,
            "device": str(runtime.device),
        }
        print(
            f"[cross_tok_bridge] Loaded Qwen/Qwen3.5-0.8B on {runtime.device} ({runtime.dtype}); "
            f"seeds={effective_cfg.seeds}, total_steps={effective_cfg.total_steps}, quick={effective_cfg.quick}",
            flush=True,
        )

        result = run_benchmark_with_runtime(runtime, cfg=effective_cfg, dtype_audit=dtype_audit)
        runtime.assert_pristine(deep=True)
        clear_device_cache(runtime.device)

    integrity_after = assert_integrity_unchanged(baseline, root=ROOT)
    result["lock_info"] = lock_info
    result["integrity_audit"] = integrity_after
    result["total_wall_seconds"] = perf_counter() - t_total

    published = publish_results_json(out_path, result, formal=formal, baseline=baseline, root=ROOT)
    result["published_path"] = str(published)
    return result


# ---------------------------------------------------------------------------
# Lightweight CPU Mock Runtime for Fast Stdlib Unittest End-to-End Verification
# ---------------------------------------------------------------------------


class _MockTeacherTokenizer:
    """Word/piece-level mock teacher tokenizer (V_T = 1536) genuinely misaligned with V_S = 512."""

    def __init__(self, vocab_size: int = 1536) -> None:
        self.vocab_size = int(vocab_size)
        self.pad_token_id = 0
        self.eos_token_id = 1
        self._id_to_bytes: dict[int, bytes] = {0: b"", 1: b""}
        self._bytes_to_id: dict[bytes, int] = {}
        # Base 256 single bytes at IDs 2..257
        for b in range(256):
            tid = 2 + b
            self._id_to_bytes[tid] = bytes([b])
            self._bytes_to_id[bytes([b])] = tid
        # Word-level multi-char tokens at IDs 258.. to guarantee boundary & length mismatch with custom BPE.
        words = [
            "What is ", "Reply as: ", "Answer: ", "<integer>", "<letter>", "Trace Python code",
            "Compute", "Format:", "mid=", " ans=", "Trace", "Python", "code", "step", "final",
            "State cycle:", "Rule:", "signal", "moves", "Start at ", "Apply signals", "in order.",
            "abs(", "max(", "min(", "A -> B -> C -> D -> A.", " + ", " - ", " * ", " % ",
            "if x > ", "else:", "    x = x ",
            "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21", "22", "23", "24", "25",
        ]
        nxt = 258
        for w in words:
            wb = w.encode("utf-8")
            if wb not in self._bytes_to_id and nxt < self.vocab_size:
                self._id_to_bytes[nxt] = wb
                self._bytes_to_id[wb] = nxt
                nxt += 1
        # Fill remaining slots deterministically
        while nxt < self.vocab_size:
            wb = f"<tok_{nxt}>".encode("utf-8")
            self._id_to_bytes[nxt] = wb
            self._bytes_to_id[wb] = nxt
            nxt += 1
        self._sorted_words = sorted(
            [(wb, tid) for wb, tid in self._bytes_to_id.items() if len(wb) > 1],
            key=lambda kv: -len(kv[0]),
        )

    def __len__(self) -> int:
        return self.vocab_size

    def token_bytes(self, tid: int) -> bytes:
        return self._id_to_bytes.get(int(tid), b"")

    def encode_with_byte_spans(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        raw = text.encode("utf-8")
        ids: list[int] = []
        spans: list[tuple[int, int]] = []
        i = 0
        n = len(raw)
        while i < n:
            matched = False
            for wb, tid in self._sorted_words:
                if raw.startswith(wb, i):
                    ids.append(tid)
                    spans.append((i, i + len(wb)))
                    i += len(wb)
                    matched = True
                    break
            if not matched:
                b = raw[i]
                ids.append(2 + b)
                spans.append((i, i + 1))
                i += 1
        return ids, spans

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        ids, _ = self.encode_with_byte_spans(text)
        return ids

    def decode(self, ids: Sequence[int], *, clean_up_tokenization_spaces: bool = False) -> str:
        out = b"".join(self.token_bytes(int(i)) for i in ids if int(i) not in (self.pad_token_id, self.eos_token_id))
        return out.decode("utf-8", errors="replace")

    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return f"<|user|>{messages[0]['content']}<|assistant|>"


class _MockBackboneOutput:
    def __init__(self, last_hidden_state: Tensor, past_key_values=None) -> None:
        self.last_hidden_state = last_hidden_state
        self.past_key_values = past_key_values


class _MockCausalOutput:
    def __init__(self, logits: Tensor, past_key_values=None) -> None:
        self.logits = logits
        self.past_key_values = past_key_values


class _MockMLP(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, hidden_size * 2, bias=False)
        self.up_proj = nn.Linear(hidden_size, hidden_size * 2, bias=False)
        self.down_proj = nn.Linear(hidden_size * 2, hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MockLayer(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.mlp = _MockMLP(hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        # Lightweight causal prefix mixing so hidden states depend causally on context.
        csum = x.cumsum(dim=1)
        denom = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
        mixed = 0.7 * x + 0.3 * (csum / denom)
        return mixed + 0.25 * self.mlp(self.norm(mixed))


class _MockInnerModel(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, num_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([_MockLayer(hidden_size) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(hidden_size)

    def forward(
        self,
        input_ids: Tensor | None = None,
        attention_mask: Tensor | None = None,
        inputs_embeds: Tensor | None = None,
        position_ids: Tensor | None = None,
        use_cache: bool = False,
        past_key_values=None,
    ) -> _MockBackboneOutput:
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and past_key_values is not None:
            x_full = torch.cat([past_key_values, x], dim=1)
            new_cache = x_full
        else:
            x_full = x
            new_cache = x_full if use_cache else None
        h = x_full
        for layer in self.layers:
            h = layer(h)
        h = self.final_norm(h)
        if use_cache and past_key_values is not None:
            h = h[:, -x.shape[1] :]
        return _MockBackboneOutput(h, past_key_values=new_cache)


class _MockConfig:
    def __init__(self, vocab_size: int, hidden_size: int, num_layers: int) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_layers
        self.model_type = "mock_qwen3_5_text"


class _MockGenerationConfig:
    def __init__(self, eos_token_id: int) -> None:
        self.eos_token_id = eos_token_id


class _MockCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 1536, hidden_size: int = 64, num_layers: int = 4) -> None:
        super().__init__()
        self.config = _MockConfig(vocab_size, hidden_size, num_layers)
        self.generation_config = _MockGenerationConfig(eos_token_id=1)
        self.model = _MockInnerModel(vocab_size, hidden_size, num_layers)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        use_cache: bool = False,
        past_key_values=None,
        logits_to_keep=None,
    ) -> _MockCausalOutput:
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=use_cache,
            past_key_values=past_key_values,
        )
        h = out.last_hidden_state
        if isinstance(logits_to_keep, int):
            h = h[:, -logits_to_keep:]
        elif isinstance(logits_to_keep, Tensor):
            h = h[:, logits_to_keep]
        return _MockCausalOutput(self.lm_head(h), past_key_values=out.past_key_values)


def build_cpu_mock_runtime(*, seed: int = 0, hidden_size: int = 64, num_layers: int = 4) -> QwenRuntime:
    """Build a tiny deterministic CPU QwenRuntime with mock teacher tokenizer (V_T=1536) for unit tests."""
    torch.manual_seed(seed)
    tok = _MockTeacherTokenizer(vocab_size=1536)
    model = _MockCausalLM(vocab_size=1536, hidden_size=hidden_size, num_layers=num_layers)
    model.eval().requires_grad_(False)
    identity = {
        "model_id": "mock/qwen3.5-tiny-cpu",
        "revision": "mock",
        "device": "cpu",
        "dtype": "torch.float32",
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "text_parameter_sha256": hashlib.sha256(b"mock-qwen3.5-tiny-cpu").hexdigest(),
    }
    return QwenRuntime(model, tok, identity, top_blocks=num_layers)


__all__ = [
    "ARM_ORDER",
    "BenchmarkConfig",
    "CrossVocabStudent",
    "build_cpu_mock_runtime",
    "evaluate_student_full",
    "evaluate_student_pass_at_1",
    "run_benchmark",
    "run_benchmark_with_runtime",
]
