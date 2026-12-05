"""Byte-level tokenizer and shift-mask alignment guards for teacher-student OPD."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import torch


class TokenizerAlignmentError(RuntimeError):
    """Raised when teacher/student tokenizers or logit-label shifts fail strict alignment."""

    def __init__(self, message: str, *, report: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.report: dict[str, Any] = report or {}


@dataclass(frozen=True)
class TokenizerAuditReport:
    """Structured audit summary returned by `audit_teacher_student_alignment`."""

    aligned: bool
    teacher_vocab_size: int | None
    student_vocab_size: int | None
    special_id_checks: dict[str, dict[str, int | None]]
    tracked_token_checks: dict[str, dict[str, Any]]
    prompt_count: int
    chat_template_checked: bool
    mismatches: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "aligned": self.aligned,
            "teacher_vocab_size": self.teacher_vocab_size,
            "student_vocab_size": self.student_vocab_size,
            "special_id_checks": self.special_id_checks,
            "tracked_token_checks": self.tracked_token_checks,
            "prompt_count": self.prompt_count,
            "chat_template_checked": self.chat_template_checked,
            "mismatches": list(self.mismatches),
        }


def _vocab_size(tokenizer: Any) -> int | None:
    try:
        return int(len(tokenizer))
    except TypeError:
        val = getattr(tokenizer, "vocab_size", None)
        return None if val is None else int(val)


def _encode_ids(tokenizer: Any, text: str, *, add_special_tokens: bool = False) -> list[int]:
    if hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(text, add_special_tokens=add_special_tokens)
        except TypeError:
            ids = tokenizer.encode(text)
        return [int(x) for x in ids]
    out = tokenizer(text, add_special_tokens=add_special_tokens)
    input_ids = out["input_ids"]
    if isinstance(input_ids, torch.Tensor):
        input_ids = input_ids.tolist()
    if input_ids and isinstance(input_ids[0], list):
        input_ids = input_ids[0]
    return [int(x) for x in input_ids]


def _convert_token_to_id(tokenizer: Any, token: str) -> int | None:
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        tid = tokenizer.convert_tokens_to_ids(token)
        if isinstance(tid, int):
            return tid
        if isinstance(tid, (list, tuple)) and len(tid) == 1 and isinstance(tid[0], int):
            return tid[0]
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else None
    if isinstance(vocab, dict) and token in vocab:
        return int(vocab[token])
    return None


def _apply_template_ids(tokenizer: Any, prompt: str) -> list[int] | None:
    if not hasattr(tokenizer, "apply_chat_template"):
        return None
    chat_template = getattr(tokenizer, "chat_template", None)
    if chat_template is None and not getattr(tokenizer, "_force_chat_template", False):
        return None
    messages = [{"role": "user", "content": prompt}]
    try:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(messages, tokenize=True)
    if isinstance(rendered, dict) and "input_ids" in rendered:
        rendered = rendered["input_ids"]
    elif hasattr(rendered, "input_ids"):
        rendered = rendered.input_ids
    if isinstance(rendered, torch.Tensor):
        rendered = rendered.tolist()
    if rendered and isinstance(rendered[0], list):
        rendered = rendered[0]
    return [int(x) for x in rendered]


def audit_teacher_student_alignment(
    teacher_tok: Any,
    student_tok: Any,
    sample_prompts: Sequence[str],
    *,
    special_tokens: Sequence[str] = ("<think>", "</think>"),
    check_chat_template: bool = True,
) -> TokenizerAuditReport:
    """Strictly verify vocab size, special token IDs, prompt encodings, and chat template equality.

    Raises `TokenizerAlignmentError` with a structured `.report` payload on any discrepancy.
    """
    if not sample_prompts:
        raise ValueError("sample_prompts must be non-empty for tokenizer alignment auditing")

    mismatches: list[str] = []

    t_vocab = _vocab_size(teacher_tok)
    s_vocab = _vocab_size(student_tok)
    if t_vocab is None or s_vocab is None or t_vocab != s_vocab:
        mismatches.append(f"vocab_size mismatch: teacher={t_vocab} vs student={s_vocab}")

    special_id_checks: dict[str, dict[str, int | None]] = {}
    for attr in ("eos_token_id", "pad_token_id", "bos_token_id"):
        t_val = getattr(teacher_tok, attr, None)
        s_val = getattr(student_tok, attr, None)
        special_id_checks[attr] = {"teacher": t_val, "student": s_val}
        if t_val != s_val:
            mismatches.append(f"{attr} mismatch: teacher={t_val} vs student={s_val}")

    tracked_token_checks: dict[str, dict[str, Any]] = {}
    for tok in special_tokens:
        t_tid = _convert_token_to_id(teacher_tok, tok)
        s_tid = _convert_token_to_id(student_tok, tok)
        t_enc = _encode_ids(teacher_tok, tok, add_special_tokens=False)
        s_enc = _encode_ids(student_tok, tok, add_special_tokens=False)
        tracked_token_checks[tok] = {
            "teacher_id": t_tid,
            "student_id": s_tid,
            "teacher_encoded": t_enc,
            "student_encoded": s_enc,
        }
        if t_tid != s_tid:
            mismatches.append(f"special token '{tok}' id mismatch: teacher={t_tid} vs student={s_tid}")
        if t_enc != s_enc:
            mismatches.append(f"special token '{tok}' encode mismatch: teacher={t_enc} vs student={s_enc}")

    for idx, prompt in enumerate(sample_prompts):
        t_ids = _encode_ids(teacher_tok, prompt, add_special_tokens=False)
        s_ids = _encode_ids(student_tok, prompt, add_special_tokens=False)
        if t_ids != s_ids:
            mismatches.append(
                f"raw prompt[{idx}] token IDs mismatch: teacher_len={len(t_ids)} vs student_len={len(s_ids)} "
                f"(teacher[:8]={t_ids[:8]}, student[:8]={s_ids[:8]})"
            )

    chat_template_checked = False
    if check_chat_template:
        for idx, prompt in enumerate(sample_prompts):
            t_tpl = _apply_template_ids(teacher_tok, prompt)
            s_tpl = _apply_template_ids(student_tok, prompt)
            if t_tpl is None and s_tpl is None:
                continue
            chat_template_checked = True
            if t_tpl != s_tpl:
                mismatches.append(
                    f"chat_template prompt[{idx}] mismatch: teacher={t_tpl[:12] if t_tpl else None} "
                    f"vs student={s_tpl[:12] if s_tpl else None}"
                )

    report = TokenizerAuditReport(
        aligned=len(mismatches) == 0,
        teacher_vocab_size=t_vocab,
        student_vocab_size=s_vocab,
        special_id_checks=special_id_checks,
        tracked_token_checks=tracked_token_checks,
        prompt_count=len(sample_prompts),
        chat_template_checked=chat_template_checked,
        mismatches=tuple(mismatches),
    )
    if mismatches:
        raise TokenizerAlignmentError(
            "Teacher/student tokenizer alignment audit failed: " + "; ".join(mismatches),
            report=report.to_dict(),
        )
    return report


def build_shifted_response_mask(
    seq_len: int,
    prompt_lengths: Sequence[int],
    total_lengths: Sequence[int] | None = None,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build exact (B, seq_len - 1) boolean mask for `logits[:, :-1]` predicting `input_ids[:, 1:]`.

    For sequence `[p_0, ..., p_{P-1}, r_0, ..., r_{R-1}]` of total valid length `L = P + R`:
      - Shifted index `j` corresponds to target token `input_ids[j + 1]`.
      - Prompt targets have `j < P - 1` -> strictly masked to False.
      - Response targets have `P - 1 <= j < L - 1` -> strictly masked to True.
    """
    if seq_len < 2:
        raise ValueError(f"seq_len must be >= 2 for next-token prediction, got {seq_len}")
    batch = len(prompt_lengths)
    if total_lengths is None:
        total_lengths = [seq_len] * batch
    if len(total_lengths) != batch:
        raise ValueError("prompt_lengths and total_lengths must have identical length")
    mask = torch.zeros((batch, seq_len - 1), dtype=torch.bool, device=device)
    for b, (p_len, tot_len) in enumerate(zip(prompt_lengths, total_lengths)):
        if p_len < 1:
            raise ValueError(f"prompt_lengths[{b}] must be >= 1, got {p_len}")
        if tot_len > seq_len or tot_len < p_len:
            raise ValueError(
                f"Invalid lengths at batch {b}: prompt_len={p_len}, total_len={tot_len}, seq_len={seq_len}"
            )
        start = p_len - 1
        end = tot_len - 1
        if end > start:
            mask[b, start:end] = True
    return mask


def verify_shift_and_mask_alignment(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    prompt_lengths: Sequence[int] | None = None,
    sampled_ids: torch.Tensor | None = None,
    require_nonempty: bool = True,
) -> dict[str, int]:
    """Assert `logits[:, :-1, :]` aligns with `input_ids[:, 1:]`, prompt positions are zeroed, and targets match.

    Accepts either unshifted `logits` of shape `(B, T, V)` or pre-shifted `logits` of shape `(B, T - 1, V)`.
    Accepts `response_mask` of shape `(B, T - 1)` (preferred shifted coordinates) or `(B, T)` (auto-checked).
    Raises `TokenizerAlignmentError` on any 1-token shift error or prompt-mask leak.
    """
    if input_ids.ndim != 2:
        raise TokenizerAlignmentError(f"input_ids must be 2D (B, T), got shape {tuple(input_ids.shape)}")
    batch, seq_len = input_ids.shape
    if seq_len < 2:
        raise TokenizerAlignmentError(f"input_ids sequence length must be >= 2, got {seq_len}")

    if logits.ndim != 3 or logits.shape[0] != batch:
        raise TokenizerAlignmentError(
            f"logits must have shape (B, T or T-1, V) with B={batch}, got {tuple(logits.shape)}"
        )
    if logits.shape[1] not in (seq_len, seq_len - 1):
        raise TokenizerAlignmentError(
            f"logits time dimension {logits.shape[1]} does not match input_ids length {seq_len} or {seq_len - 1}"
        )

    shifted_len = seq_len - 1
    if response_mask.shape == (batch, shifted_len):
        shifted_mask = response_mask.to(dtype=torch.bool)
    elif response_mask.shape == (batch, seq_len):
        if bool(response_mask[:, 0].any().item()):
            raise TokenizerAlignmentError(
                "Unshifted response_mask has True at position 0 (token 0 has no predictive logit)"
            )
        shifted_mask = response_mask[:, 1:].to(dtype=torch.bool)
    else:
        raise TokenizerAlignmentError(
            f"response_mask shape {tuple(response_mask.shape)} incompatible with (B={batch}, T-1={shifted_len})"
        )

    expected_targets = input_ids[:, 1:]

    if prompt_lengths is not None:
        if len(prompt_lengths) != batch:
            raise TokenizerAlignmentError(
                f"prompt_lengths length {len(prompt_lengths)} != batch size {batch}"
            )
        for b, p_len in enumerate(prompt_lengths):
            if p_len < 1 or p_len > seq_len:
                raise TokenizerAlignmentError(f"Invalid prompt_lengths[{b}]={p_len} for seq_len={seq_len}")
            prompt_target_end = p_len - 1
            if prompt_target_end > 0 and bool(shifted_mask[b, :prompt_target_end].any().item()):
                bad_pos = torch.nonzero(shifted_mask[b, :prompt_target_end], as_tuple=False).flatten().tolist()
                raise TokenizerAlignmentError(
                    f"Prompt mask leak detected at batch={b}: shifted target indices {bad_pos[:8]} "
                    f"(< prompt_len-1={prompt_target_end}) must be zeroed",
                    report={"batch": b, "prompt_len": p_len, "leaked_shifted_indices": bad_pos[:16]},
                )

    if sampled_ids is not None:
        if sampled_ids.shape != (batch, shifted_len):
            raise TokenizerAlignmentError(
                f"sampled_ids shape {tuple(sampled_ids.shape)} must equal shifted targets {(batch, shifted_len)}"
            )
        active = shifted_mask
        if bool(active.any().item()):
            mismatched = (sampled_ids.to(expected_targets.device) != expected_targets) & active
            if bool(mismatched.any().item()):
                coords = torch.nonzero(mismatched, as_tuple=False)[:8].tolist()
                raise TokenizerAlignmentError(
                    "Shift misalignment detected: sampled_ids does not match input_ids[:, 1:] on active positions",
                    report={"first_mismatch_coords": coords},
                )

    active_tokens = int(shifted_mask.sum().item())
    if require_nonempty and active_tokens == 0:
        raise TokenizerAlignmentError("response_mask has zero active response tokens")

    return {
        "batch_size": batch,
        "seq_len": seq_len,
        "shifted_len": shifted_len,
        "vocab_size": int(logits.shape[-1]),
        "active_tokens": active_tokens,
    }
