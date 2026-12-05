"""Strictly data-free (0 B real old-domain replay) self-generated activation distillation corpus.

Guarantees:
  - Structurally NEVER accepts `train_A`, `cal_A`, `test_A`, `train_B`, `cal_B`, `test_B`,
    `test_AB`, or `lm_test` as arguments.
  - Autoregressively self-generates synthetic Domain-A pseudo-prompts from Expert A,
    Domain-B pseudo-prompts from Expert B, and general English prose from the frozen base
    model using only minimal domain schema cues.
  - Builds dual-domain style-mixed pseudo-prompts (`syn_AB`) solely by pairing self-generated
    `syn_A` and `syn_B` bodies (zero `test_AB` template leakage, zero ground-truth labels).
  - Computes 100% label-free soft teacher targets solely from standalone Expert A and Expert B
    in-domain teacher logits (`real_old_replay_bytes == 0`).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import random
from typing import Mapping, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from research_rl.c1_advisor_baselines.datasets_400 import Example, LMPassage, normalize_text


_A_CHANNELS: tuple[str, ...] = ("pulse", "drift", "crest", "shard")
_B_ZONES: tuple[str, ...] = ("alpha", "beta", "gamma", "delta")

_A_DEVICES: tuple[str, ...] = ("module", "unit", "controller", "counter", "bus", "tracker", "meter", "link")
_B_VAR_TRIPLES: tuple[tuple[str, str, str], ...] = (
    ("v1", "v2", "res"),
    ("ok_a", "ok_b", "flag"),
    ("x_hi", "y_hi", "sig"),
    ("cond1", "cond2", "out"),
)

_A_PREFIX_TEMPLATES: tuple[str, ...] = (
    "[SIGMA-CALC] Device {dev} operates on channel={ch}.\nRegister trace: start at r0={n0}, add {n1} to get r1, then subtract {n2} to get r2. Compare r2 against threshold T=",
    "[SIGMA-CALC] Channel={ch} ({dev}).\nStep 1: r1 = {n0} + {n1}. Step 2: r2 = r1 - {n2}. Threshold T = ",
    "[SIGMA-CALC] Symbolic state machine on {dev} with mode {ch}.\nCompute r2 = ({n0} + {n1}) - {n2} and test whether r2 >= ",
    "[SIGMA-CALC] Register audit ({dev}, channel={ch}):\nInitial value={n0}; deposit={n1}; withdraw={n2}; cutoff=",
)

_B_PREFIX_TEMPLATES: tuple[str, ...] = (
    "[LOGIC-TRACE]\nzone = '{zn}'\n{vp} = ({u1} > {u2})\n{vq} = ({w1} > ",
    "[LOGIC-TRACE]\nExecute Python trace for zone='{zn}':\n  {vp} = {b1}\n  {vq} = ",
    "[LOGIC-TRACE]\nzone = '{zn}'; a = {u1}; b = {u2}; c = {w1}; d = ",
)

_LM_STARTER_CUES: tuple[str, ...] = (
    "In modern engineering, researchers frequently examine how",
    "Throughout the history of mathematics, a central idea has been",
    "When designing reliable software systems, architects consider",
    "Observations in atmospheric physics indicate that",
    "A classic result in information theory demonstrates that",
    "In evolutionary biology, adaptive mechanisms emerge when",
    "Modern optical instruments rely on careful calibration of",
    "In economic analysis, long-term productivity depends on",
    "Advances in materials science allow alloy designers to",
    "Within distributed storage engines, durability requires",
    "Acoustic resonance inside an enclosed chamber occurs when",
    "In statistical inference, variance reduction techniques help",
    "Planetary geologists infer subsurface structure by measuring",
    "Neural circuits maintain temporal precision through",
    "In compiler optimization, intermediate representations enable",
    "Thermal equilibrium between coupled reservoirs is reached when",
)


@dataclass(frozen=True)
class DataFreeCorpus:
    """Self-generated, strictly 0-real-replay activation distillation bundle."""

    syn_a_prompts: list[str]
    syn_b_prompts: list[str]
    syn_ab_prompts: list[str]
    syn_ab_target_domains: list[str]  # "A" or "B" (which domain code the mixed prompt requests)
    syn_lm_passages: list[str]

    # Merged-backbone hidden states (CPU FP32)
    h_merged_a: Tensor       # [N_a, D]
    h_merged_b: Tensor       # [N_b, D]
    h_merged_ab: Tensor      # [N_ab, D]
    h_merged_lm: Tensor      # [N_lm_tokens, D]

    # 100% label-free teacher soft distributions over the 16 unified classes (CPU FP32)
    q_teacher_a: Tensor      # [N_a, 16]
    q_teacher_b: Tensor      # [N_b, 16]
    q_teacher_ab: Tensor     # [N_ab, 16]

    # Metadata & strict accounting
    real_old_replay_bytes: int
    audit: dict[str, object]


def _text_sha256(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def _sample_next_token(logits: Tensor, *, temperature: float, top_p: float, uniforms: Tensor) -> Tensor:
    if temperature <= 0.0:
        return logits.argmax(dim=-1)
    scaled = logits / float(temperature)
    if top_p >= 1.0:
        probs = scaled.softmax(dim=-1)
        order = None
    else:
        ordered, order = scaled.sort(dim=-1, descending=True)
        probs = ordered.softmax(dim=-1)
        discard = (probs.cumsum(dim=-1) - probs) >= float(top_p)
        probs = probs.masked_fill(discard, 0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    cdf = probs.cumsum(dim=-1)
    idx = (cdf <= uniforms * cdf[:, -1:]).sum(dim=-1, keepdim=True).clamp(max=probs.shape[-1] - 1)
    chosen = idx if order is None else order.gather(-1, idx)
    return chosen.squeeze(-1)


@torch.no_grad()
def sample_raw_continuations(
    runtime,
    prefixes: Sequence[str],
    *,
    max_new_tokens: int = 32,
    temperature: float = 0.85,
    top_p: float = 0.92,
    seed: int = 0,
    batch_size: int = 16,
) -> list[str]:
    """Autoregressively sample raw text continuations directly from the active model state."""
    if not prefixes:
        return []
    pad_id = runtime.tokenizer.pad_token_id
    eos_id = getattr(runtime.tokenizer, "eos_token_id", None)
    stop_ids: set[int] = set()
    if eos_id is not None:
        stop_ids.add(int(eos_id))
    gen_cfg = getattr(runtime.model, "generation_config", None)
    if gen_cfg is not None and getattr(gen_cfg, "eos_token_id", None) is not None:
        raw_eos = gen_cfg.eos_token_id
        if isinstance(raw_eos, (list, tuple)):
            stop_ids.update(int(x) for x in raw_eos if x is not None)
        else:
            stop_ids.add(int(raw_eos))

    results: list[str] = []
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    for start in range(0, len(prefixes), batch_size):
        chunk_prefixes = prefixes[start : start + batch_size]
        enc_list = [runtime.encode_text(p) for p in chunk_prefixes]
        width = max(len(seq) for seq in enc_list)
        bsz = len(enc_list)

        tokens = torch.tensor(
            [[pad_id] * (width - len(seq)) + list(seq) for seq in enc_list],
            dtype=torch.long,
            device=runtime.device,
        )
        mask = torch.tensor(
            [[0] * (width - len(seq)) + [1] * len(seq) for seq in enc_list],
            dtype=torch.long,
            device=runtime.device,
        )
        uniforms = torch.rand((max_new_tokens, bsz, 1), generator=gen, dtype=torch.float32).to(runtime.device)
        generated_ids: list[list[int]] = [[] for _ in range(bsz)]
        active = [True] * bsz
        cache = None

        for step in range(max_new_tokens):
            pos = (mask.cumsum(dim=1) - 1).clamp(min=0)
            if cache is not None:
                step_in = tokens[:, -1:]
                step_pos = pos[:, -1:]
            else:
                step_in = tokens
                step_pos = pos
            out = runtime.model(
                input_ids=step_in,
                attention_mask=mask,
                position_ids=step_pos,
                use_cache=True,
                past_key_values=cache,
                logits_to_keep=1,
            )
            cache = getattr(out, "past_key_values", None)
            next_logits = out.logits[:, -1, :].float()
            next_tok = _sample_next_token(
                next_logits,
                temperature=temperature,
                top_p=top_p,
                uniforms=uniforms[step],
            )
            tok_list = next_tok.tolist()
            for r, tid in enumerate(tok_list):
                if active[r]:
                    if tid in stop_ids:
                        active[r] = False
                    else:
                        generated_ids[r].append(int(tid))
            if not any(active):
                break
            act_mask = torch.tensor(active, dtype=mask.dtype, device=runtime.device)[:, None]
            emitted = next_tok[:, None].masked_fill(act_mask == 0, pad_id)
            tokens = torch.cat((tokens, emitted), dim=1)
            mask = torch.cat((mask, act_mask), dim=1)

        for pref, gen_ids in zip(chunk_prefixes, generated_ids, strict=True):
            cont = runtime.tokenizer.decode(gen_ids, skip_special_tokens=True)
            results.append(pref + cont)

        if runtime.device.type == "mps":
            torch.mps.empty_cache()

    return results


def _finalize_synthetic_prompt(raw_text: str, *, domain: str) -> str:
    """Cleanly terminate a model-generated continuation with the domain's standard Code: cue."""
    text = raw_text.replace("\r\n", "\n").strip()
    marker = "Code:"
    idx = text.find(marker)
    if idx != -1:
        text = text[: idx + len(marker)]
    else:
        # Keep first 4 non-empty lines so prompts stay concise and well-formed
        lines = [ln.rstrip() for ln in text.split("\n") if ln.strip()][:4]
        body = "\n".join(lines)
        if domain == "A":
            text = f"{body}\nDetermine the SIGMA-CALC protocol code.\nCode:"
        else:
            text = f"{body}\nEmit only the LOGIC-TRACE protocol code.\nCode:"
    return text


def _strip_code_footer(prompt: str) -> str:
    """Remove trailing Code: instruction lines when pairing two self-generated bodies."""
    lines = [ln for ln in prompt.splitlines() if ln.strip()]
    while lines and (
        lines[-1].strip().startswith("Code:")
        or "protocol code" in lines[-1].lower()
    ):
        lines.pop()
    return "\n".join(lines)


@torch.no_grad()
def _extract_last_hidden_batch(
    runtime,
    encoded_prompts: Sequence[Sequence[int]],
    *,
    batch_size: int = 32,
) -> Tensor:
    pad_id = runtime.tokenizer.pad_token_id
    chunks: list[Tensor] = []
    for start in range(0, len(encoded_prompts), batch_size):
        chunk = encoded_prompts[start : start + batch_size]
        max_len = max(len(seq) for seq in chunk)
        rows = [list(seq) + [pad_id] * (max_len - len(seq)) for seq in chunk]
        masks = [[1] * len(seq) + [0] * (max_len - len(seq)) for seq in chunk]
        last_pos = [len(seq) - 1 for seq in chunk]
        input_ids = torch.tensor(rows, dtype=torch.long, device=runtime.device)
        attn_mask = torch.tensor(masks, dtype=torch.long, device=runtime.device)
        last_idx = torch.tensor(last_pos, dtype=torch.long, device=runtime.device)
        hidden = runtime.model.model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            use_cache=False,
        ).last_hidden_state
        batch_rows = torch.arange(hidden.shape[0], device=runtime.device)
        chunks.append(hidden[batch_rows, last_idx].detach().to(device="cpu", dtype=torch.float32))
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def _extract_lm_token_hidden(
    runtime,
    passages: Sequence[str],
    *,
    max_tokens: int = 64,
    max_vectors: int = 512,
    batch_size: int = 16,
    seed: int = 0,
) -> Tensor:
    """Extract token-level hidden states from self-generated general prose for LM identity regularization."""
    pad_id = runtime.tokenizer.pad_token_id
    encoded = [runtime.encode_text(p)[:max_tokens] for p in passages if p.strip()]
    all_vecs: list[Tensor] = []
    for start in range(0, len(encoded), batch_size):
        chunk = encoded[start : start + batch_size]
        max_len = max(len(seq) for seq in chunk)
        rows = [list(seq) + [pad_id] * (max_len - len(seq)) for seq in chunk]
        masks = [[1] * len(seq) + [0] * (max_len - len(seq)) for seq in chunk]
        input_ids = torch.tensor(rows, dtype=torch.long, device=runtime.device)
        attn_mask = torch.tensor(masks, dtype=torch.long, device=runtime.device)
        hidden = runtime.model.model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            use_cache=False,
        ).last_hidden_state
        valid = attn_mask.to(torch.bool)
        all_vecs.append(hidden[valid].detach().to(device="cpu", dtype=torch.float32))
    stacked = torch.cat(all_vecs, dim=0)
    if stacked.shape[0] > max_vectors:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        idx = torch.randperm(stacked.shape[0], generator=gen)[:max_vectors]
        stacked = stacked[idx]
    return stacked


def build_datafree_corpus(
    runtime,
    *,
    expert_a_mlp_deltas: Mapping[str, Tensor],
    expert_a_readout_full: Tensor,
    expert_b_mlp_deltas: Mapping[str, Tensor],
    expert_b_readout_full: Tensor,
    merged_mlp_deltas: Mapping[str, Tensor],
    n_syn_a: int = 48,
    n_syn_b: int = 48,
    n_syn_ab: int = 64,
    n_syn_lm: int = 16,
    max_new_tokens: int = 32,
    teacher_temperature: float = 1.0,
    off_partition_eps: float = 1e-3,
    clean_teacher_blend: float = 0.75,
    batch_size: int = 32,
    seed: int = 0,
) -> DataFreeCorpus:
    """Self-generate synthetic prompts & teacher soft distributions with STRICTLY 0 B real old replay.

    Notice this function structurally cannot access any real dataset split (`train_*`, `cal_*`, `test_*`, `lm_test`).
    """
    runtime.assert_pristine()
    rng = random.Random(int(seed) * 7919 + 46)

    # 1. Build minimal schema starter prefixes (zero real examples, zero ground-truth labels;
    #    random integer operands ensure diverse high/low decimal regimes while the model itself
    #    autoregressively completes the cutoff / logic operator and prompt text).
    a_prefixes: list[str] = []
    for i in range(n_syn_a):
        ch = _A_CHANNELS[i % len(_A_CHANNELS)]
        dev = _A_DEVICES[(i // len(_A_CHANNELS) + rng.randint(0, 7)) % len(_A_DEVICES)]
        tpl = _A_PREFIX_TEMPLATES[i % len(_A_PREFIX_TEMPLATES)]
        # Vary base scale across low & high numeric ranges so self-generated prompts cover both bits
        if (i // len(_A_CHANNELS)) % 2 == 0:
            n0 = rng.randint(20, 48)
            n1 = rng.randint(5, 18)
            n2 = rng.randint(14, 30)
        else:
            n0 = rng.randint(58, 95)
            n1 = rng.randint(14, 30)
            n2 = rng.randint(5, 16)
        a_prefixes.append(tpl.format(ch=ch, dev=dev, n0=n0, n1=n1, n2=n2))

    b_prefixes: list[str] = []
    for i in range(n_syn_b):
        zn = _B_ZONES[i % len(_B_ZONES)]
        vp, vq, _vo = _B_VAR_TRIPLES[(i // len(_B_ZONES) + rng.randint(0, 3)) % len(_B_VAR_TRIPLES)]
        tpl = _B_PREFIX_TEMPLATES[i % len(_B_PREFIX_TEMPLATES)]
        b1 = rng.choice(("True", "False"))
        u1 = rng.randint(12, 42)
        u2 = u1 - rng.randint(4, 12) if (i // len(_B_ZONES)) % 2 == 0 else u1 + rng.randint(4, 12)
        w1 = rng.randint(12, 42)
        b_prefixes.append(tpl.format(zn=zn, vp=vp, vq=vq, b1=b1, u1=u1, u2=u2, w1=w1))

    lm_prefixes = [_LM_STARTER_CUES[i % len(_LM_STARTER_CUES)] for i in range(n_syn_lm)]

    # 2. Autoregressively self-generate Domain-A from Expert A, Domain-B from Expert B, LM from Base
    with runtime.use_delta(expert_a_mlp_deltas):
        raw_a = sample_raw_continuations(
            runtime,
            a_prefixes,
            max_new_tokens=max_new_tokens,
            temperature=0.85,
            top_p=0.92,
            seed=seed * 1000 + 11,
            batch_size=min(batch_size, 16),
        )
    syn_a_prompts = [_finalize_synthetic_prompt(t, domain="A") for t in raw_a]

    with runtime.use_delta(expert_b_mlp_deltas):
        raw_b = sample_raw_continuations(
            runtime,
            b_prefixes,
            max_new_tokens=max_new_tokens,
            temperature=0.85,
            top_p=0.92,
            seed=seed * 1000 + 23,
            batch_size=min(batch_size, 16),
        )
    syn_b_prompts = [_finalize_synthetic_prompt(t, domain="B") for t in raw_b]

    syn_lm_passages = sample_raw_continuations(
        runtime,
        lm_prefixes,
        max_new_tokens=max_new_tokens + 8,
        temperature=0.80,
        top_p=0.92,
        seed=seed * 1000 + 37,
        batch_size=min(batch_size, 16),
    )

    # 3. Compose dual-domain style-mixed pseudo-prompts purely from syn_A + syn_B (no test_AB template!)
    syn_ab_prompts: list[str] = []
    syn_ab_target_domains: list[str] = []
    ab_src_a_idx: list[int] = []
    ab_src_b_idx: list[int] = []

    bodies_a = [_strip_code_footer(p) for p in syn_a_prompts]
    bodies_b = [_strip_code_footer(p) for p in syn_b_prompts]
    n_ab_a = n_syn_ab // 2
    n_ab_b = n_syn_ab - n_ab_a

    for k in range(n_ab_a):
        ia = k % len(bodies_a)
        ib = (k * 3 + rng.randint(0, len(bodies_b) - 1)) % len(bodies_b)
        ab_src_a_idx.append(ia)
        ab_src_b_idx.append(ib)
        syn_ab_target_domains.append("A")
        if k % 2 == 0:
            mixed = (
                f"Context 1:\n{bodies_b[ib]}\n"
                f"Context 2:\n{bodies_a[ia]}\n"
                f"Return only the resulting SIGMA-CALC protocol code.\nCode:"
            )
        else:
            mixed = (
                f"{bodies_b[ib]}\n\n"
                f"{bodies_a[ia]}\n"
                f"Output only the SIGMA-CALC protocol code.\nCode:"
            )
        syn_ab_prompts.append(mixed)

    for k in range(n_ab_b):
        ib = k % len(bodies_b)
        ia = (k * 5 + rng.randint(0, len(bodies_a) - 1)) % len(bodies_a)
        ab_src_a_idx.append(ia)
        ab_src_b_idx.append(ib)
        syn_ab_target_domains.append("B")
        if k % 2 == 0:
            mixed = (
                f"Context 1:\n{bodies_a[ia]}\n"
                f"Context 2:\n{bodies_b[ib]}\n"
                f"Return only the resulting LOGIC-TRACE protocol code.\nCode:"
            )
        else:
            mixed = (
                f"{bodies_a[ia]}\n\n"
                f"{bodies_b[ib]}\n"
                f"Output only the LOGIC-TRACE protocol code.\nCode:"
            )
        syn_ab_prompts.append(mixed)

    # 4. Encode all synthetic prompts once
    enc_a = [runtime.encode_prompt(p) for p in syn_a_prompts]
    enc_b = [runtime.encode_prompt(p) for p in syn_b_prompts]
    enc_ab = [runtime.encode_prompt(p) for p in syn_ab_prompts]

    # 5. Query standalone Teacher A and Teacher B for 100% label-free soft targets
    t_temp = max(float(teacher_temperature), 1e-3)
    eps = float(off_partition_eps)
    ro_a_in = expert_a_readout_full[:8].detach().to(device="cpu", dtype=torch.float32)
    ro_b_in = expert_b_readout_full[8:].detach().to(device="cpu", dtype=torch.float32)

    with runtime.use_delta(expert_a_mlp_deltas):
        h_ta_a = _extract_last_hidden_batch(runtime, enc_a, batch_size=batch_size)
        h_ta_ab = _extract_last_hidden_batch(runtime, enc_ab[:n_ab_a], batch_size=batch_size)
    with torch.no_grad():
        p_a_clean = (F.linear(h_ta_a, ro_a_in) / t_temp).softmax(dim=-1)          # [N_a, 8]
        p_a_mix = (F.linear(h_ta_ab, ro_a_in) / t_temp).softmax(dim=-1)          # [n_ab_a, 8]

    with runtime.use_delta(expert_b_mlp_deltas):
        h_tb_b = _extract_last_hidden_batch(runtime, enc_b, batch_size=batch_size)
        h_tb_ab = _extract_last_hidden_batch(runtime, enc_ab[n_ab_a:], batch_size=batch_size)
    with torch.no_grad():
        p_b_clean = (F.linear(h_tb_b, ro_b_in) / t_temp).softmax(dim=-1)          # [N_b, 8]
        p_b_mix = (F.linear(h_tb_ab, ro_b_in) / t_temp).softmax(dim=-1)          # [n_ab_b, 8]

    # Assemble 16-class unified soft targets (zero ground-truth labels!)
    off_a = torch.full((n_syn_a, 8), eps / 8.0, dtype=torch.float32)
    q_teacher_a = torch.cat([(1.0 - eps) * p_a_clean, off_a], dim=-1)

    off_b = torch.full((n_syn_b, 8), eps / 8.0, dtype=torch.float32)
    q_teacher_b = torch.cat([off_b, (1.0 - eps) * p_b_clean], dim=-1)

    blend = float(clean_teacher_blend)
    q_ab_rows: list[Tensor] = []
    for k in range(n_ab_a):
        ia = ab_src_a_idx[k]
        p_comb = blend * p_a_clean[ia] + (1.0 - blend) * p_a_mix[k]
        p_comb = p_comb / p_comb.sum().clamp_min(1e-8)
        row = torch.cat([(1.0 - eps) * p_comb, torch.full((8,), eps / 8.0, dtype=torch.float32)], dim=-1)
        q_ab_rows.append(row)
    for k in range(n_ab_b):
        ib = ab_src_b_idx[n_ab_a + k]
        p_comb = blend * p_b_clean[ib] + (1.0 - blend) * p_b_mix[k]
        p_comb = p_comb / p_comb.sum().clamp_min(1e-8)
        row = torch.cat([torch.full((8,), eps / 8.0, dtype=torch.float32), (1.0 - eps) * p_comb], dim=-1)
        q_ab_rows.append(row)
    q_teacher_ab = torch.stack(q_ab_rows, dim=0)

    # 6. Extract merged-backbone hidden states for all synthetic prompts & LM prose
    with runtime.use_delta(merged_mlp_deltas):
        h_merged_a = _extract_last_hidden_batch(runtime, enc_a, batch_size=batch_size)
        h_merged_b = _extract_last_hidden_batch(runtime, enc_b, batch_size=batch_size)
        h_merged_ab = _extract_last_hidden_batch(runtime, enc_ab, batch_size=batch_size)
        h_merged_lm = _extract_lm_token_hidden(
            runtime, syn_lm_passages, max_tokens=64, max_vectors=512, batch_size=16, seed=seed + 99
        )

    if runtime.device.type == "mps":
        torch.mps.empty_cache()
    runtime.assert_pristine()

    # Teacher entropy & class coverage diagnostics
    ent_a = float(-(p_a_clean * p_a_clean.clamp_min(1e-8).log()).sum(dim=-1).mean().item())
    ent_b = float(-(p_b_clean * p_b_clean.clamp_min(1e-8).log()).sum(dim=-1).mean().item())
    cov_a = int(p_a_clean.argmax(dim=-1).unique().numel())
    cov_b = int(p_b_clean.argmax(dim=-1).unique().numel())

    audit: dict[str, object] = {
        "real_old_replay_bytes": 0,
        "uses_real_cal_or_train_data": False,
        "n_syn_a": len(syn_a_prompts),
        "n_syn_b": len(syn_b_prompts),
        "n_syn_ab": len(syn_ab_prompts),
        "n_syn_lm_passages": len(syn_lm_passages),
        "n_syn_lm_token_vectors": int(h_merged_lm.shape[0]),
        "teacher_a_mean_entropy": ent_a,
        "teacher_b_mean_entropy": ent_b,
        "teacher_a_unique_top1_classes": cov_a,
        "teacher_b_unique_top1_classes": cov_b,
        "teacher_temperature": t_temp,
        "clean_teacher_blend": blend,
        "sample_syn_a_preview": syn_a_prompts[0][:220] if syn_a_prompts else "",
        "sample_syn_b_preview": syn_b_prompts[0][:220] if syn_b_prompts else "",
    }
    return DataFreeCorpus(
        syn_a_prompts=syn_a_prompts,
        syn_b_prompts=syn_b_prompts,
        syn_ab_prompts=syn_ab_prompts,
        syn_ab_target_domains=syn_ab_target_domains,
        syn_lm_passages=syn_lm_passages,
        h_merged_a=h_merged_a,
        h_merged_b=h_merged_b,
        h_merged_ab=h_merged_ab,
        h_merged_lm=h_merged_lm,
        q_teacher_a=q_teacher_a,
        q_teacher_b=q_teacher_b,
        q_teacher_ab=q_teacher_ab,
        real_old_replay_bytes=0,
        audit=audit,
    )


def audit_synthetic_zero_overlap(
    corpus: DataFreeCorpus,
    real_splits: Mapping[str, Sequence[Example]],
    lm_test: Sequence[LMPassage],
) -> dict[str, object]:
    """Post-hoc audit verifying 0 normalized-text overlap between synthetic corpus and every real split."""
    syn_all = (
        list(corpus.syn_a_prompts)
        + list(corpus.syn_b_prompts)
        + list(corpus.syn_ab_prompts)
        + list(corpus.syn_lm_passages)
    )
    syn_hashes = {_text_sha256(t) for t in syn_all}

    overlaps: dict[str, int] = {}
    for split_name, items in sorted(real_splits.items()):
        real_hashes = {_text_sha256(ex.prompt) for ex in items}
        overlaps[split_name] = len(syn_hashes & real_hashes)
    lm_hashes = {_text_sha256(p.text) for p in lm_test}
    overlaps["lm_test"] = len(syn_hashes & lm_hashes)

    max_ov = max(overlaps.values(), default=0)
    if max_ov != 0:
        raise ValueError(f"Nonzero synthetic-vs-real overlap detected: {overlaps}")
    return {
        "real_old_replay_bytes": int(corpus.real_old_replay_bytes),
        "total_synthetic_texts": len(syn_all),
        "per_split_overlap": overlaps,
        "max_overlap": max_ov,
        "zero_overlap_verified": max_ov == 0,
    }


__all__ = [
    "DataFreeCorpus",
    "audit_synthetic_zero_overlap",
    "build_datafree_corpus",
    "sample_raw_continuations",
]
