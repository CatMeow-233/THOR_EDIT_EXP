"""Detachable cross-tokenizer conversion bridges: BLD (Byte-Level) & X-Token (Sparse Projection P-KL).

Implements two training-only, zero-inference-overhead detachable bridges:
  1. BLDByteBridge (Singh et al., ICML 2026 style):
     - Exact UTF-8 byte-prefix marginalization of teacher top-K soft distributions into
       a conserved 257-way next-byte distribution (256 UTF-8 bytes + BYTE_EOS).
     - Lightweight detachable byte-decoder MLP attached beside student hidden states,
       paired with exact byte-marginalized KL on the student's native `lm_head`.
  2. XTokenProjBridge (X-Token, 2026 style):
     - Constructs sparse row-stochastic prefix-overlap projection matrix P (K x V_S)
       mapping teacher top-K candidate strings into the student subword vocabulary.
     - Lightweight detachable low-rank projection bridge head + direct P-KL alignment
       on the student's native `lm_head`.

Both bridges sit strictly outside the student's native inference path: calling
`detach_bridge()` drops all bridge parameters cleanly, guaranteeing:
  - `extra_inference_params == 0`
  - `max_abs_logit_diff == 0.0` on the student's native `lm_head`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .custom_tokenizer import (
    BYTE_EOS_CLASS,
    CustomHybridBPETokenizer,
    EOS_ID,
    NUM_BYTE_CLASSES,
)


@dataclass(frozen=True)
class TeacherTopKStep:
    """Cached teacher top-K distribution at one teacher completion position."""

    byte_start: int
    byte_end: int
    is_eos_step: bool
    topk_token_ids: tuple[int, ...]
    topk_probs: tuple[float, ...]


@dataclass(frozen=True)
class AlignedDistillTargets:
    """Pre-aligned per-student-completion-position BLD byte targets and X-Token P-KL targets."""

    student_prompt_ids: tuple[int, ...]
    student_completion_ids: tuple[int, ...]   # Includes trailing student EOS_ID
    bld_byte_targets: Tensor                  # [L_comp, 257], float32, rows sum to 1
    xtoken_proj_targets: Tensor               # [L_comp, V_S], float32, rows sum to 1


class TeacherTokenByteCache:
    """Fast deterministic cache mapping teacher token IDs to (utf8_bytes, is_eos)."""

    def __init__(self, teacher_tokenizer) -> None:
        self.teacher_tokenizer = teacher_tokenizer
        eos_id = getattr(teacher_tokenizer, "eos_token_id", None)
        self.eos_ids: set[int] = set()
        if isinstance(eos_id, int):
            self.eos_ids.add(eos_id)
        elif isinstance(eos_id, (list, tuple, set)):
            self.eos_ids.update(int(x) for x in eos_id)
        self._cache: dict[int, tuple[bytes, bool]] = {}

    def lookup(self, token_id: int) -> tuple[bytes, bool]:
        tid = int(token_id)
        cached = self._cache.get(tid)
        if cached is not None:
            return cached
        if tid in self.eos_ids:
            val = (b"", True)
        elif hasattr(self.teacher_tokenizer, "token_bytes"):
            val = (bytes(self.teacher_tokenizer.token_bytes(tid)), False)
        else:
            decoded = self.teacher_tokenizer.decode([tid], clean_up_tokenization_spaces=False)
            val = (decoded.encode("utf-8"), False)
        self._cache[tid] = val
        return val


def marginalize_teacher_topk_to_bytes(
    candidates: Sequence[tuple[bytes, bool, float]],
    *,
    prefix_bytes: bytes = b"",
    fallback_byte_class: int = BYTE_EOS_CLASS,
) -> Tensor:
    """Exact UTF-8 byte-prefix marginalization (BLD) conserving total probability == 1.0.

    Args:
        candidates: Sequence of `(cand_utf8_bytes, is_eos, prob)` from teacher top-K.
        prefix_bytes: Already-observed UTF-8 prefix inside the current teacher token.
        fallback_byte_class: Ground-truth next byte (`0..255`) or `BYTE_EOS_CLASS` (`256`)
            used ONLY when zero top-K candidates survive exact prefix conditioning.

    Returns:
        1D float32 tensor of shape `(257,)` summing to 1.0 with zero NaNs/Infs.
    """
    if not (0 <= int(fallback_byte_class) < NUM_BYTE_CLASSES):
        raise ValueError(f"fallback_byte_class out of range: {fallback_byte_class}")

    p_byte = torch.zeros(NUM_BYTE_CLASSES, dtype=torch.float64)
    r = len(prefix_bytes)

    if r == 0:
        for cand_bytes, is_eos, prob in candidates:
            w = float(prob)
            if not (w > 0.0) or w != w:
                continue
            if is_eos:
                p_byte[BYTE_EOS_CLASS] += w
            elif len(cand_bytes) > 0:
                p_byte[cand_bytes[0]] += w
    else:
        for cand_bytes, is_eos, prob in candidates:
            w = float(prob)
            if not (w > 0.0) or w != w or is_eos:
                continue
            if len(cand_bytes) > r and cand_bytes.startswith(prefix_bytes):
                p_byte[cand_bytes[r]] += w

    total = float(p_byte.sum().item())
    if total > 1e-12:
        p_byte /= total
    else:
        p_byte.zero_()
        p_byte[int(fallback_byte_class)] = 1.0

    out = p_byte.to(dtype=torch.float32)
    # Final re-normalization in float32 guards against rounding drift.
    out_sum = float(out.sum().item())
    if out_sum > 0.0:
        out = out / out_sum
    return out


class XTokenSparseProjector:
    """Sparse row-stochastic projection builder P in R^{K x V_S} for X-Token P-KL distillation."""

    def __init__(self, student_tokenizer: CustomHybridBPETokenizer, *, prefix_power: float = 1.25) -> None:
        self.student_tokenizer = student_tokenizer
        self.prefix_power = float(prefix_power)
        self._row_cache: dict[bytes, tuple[tuple[int, ...], tuple[float, ...]]] = {}

    def sparse_row_for_bytes(self, rem_bytes: bytes) -> tuple[tuple[int, ...], tuple[float, ...]]:
        """Return sparse `(student_token_ids, normalized_weights)` for a non-empty UTF-8 byte string."""
        if not rem_bytes:
            return ((EOS_ID,), (1.0,))
        cached = self._row_cache.get(rem_bytes)
        if cached is not None:
            return cached

        candidates = self.student_tokenizer.tokens_starting_with_byte(rem_bytes[0])
        ids: list[int] = []
        weights: list[float] = []
        rem_len = len(rem_bytes)
        for tid, tok_bytes in candidates:
            tok_len = len(tok_bytes)
            if tok_bytes == rem_bytes:
                w = 2.0 * (float(tok_len) ** self.prefix_power)
            elif rem_bytes.startswith(tok_bytes):
                w = float(tok_len) ** self.prefix_power
            elif tok_bytes.startswith(rem_bytes):
                w = 0.5 * (float(rem_len) / float(tok_len))
            else:
                continue
            ids.append(int(tid))
            weights.append(w)

        if not ids:
            # Guaranteed unreachable because all 256 raw bytes are in student vocab, but safe fallback.
            fallback_tid = 4 + rem_bytes[0]
            result = ((fallback_tid,), (1.0,))
        else:
            total = sum(weights)
            result = (tuple(ids), tuple(w / total for w in weights))

        self._row_cache[rem_bytes] = result
        return result

    def build_projection_matrix(
        self,
        candidates: Sequence[tuple[bytes, bool, float]],
        *,
        prefix_bytes: bytes = b"",
    ) -> tuple[Tensor, Tensor]:
        """Construct dense-materialized view of sparse row-stochastic P (K_eff x V_S) and conditioned p_T (K_eff,)."""
        r = len(prefix_bytes)
        rows: list[tuple[tuple[int, ...], tuple[float, ...]]] = []
        probs: list[float] = []

        for cand_bytes, is_eos, prob in candidates:
            w = float(prob)
            if not (w > 0.0) or w != w:
                continue
            if r == 0:
                if is_eos:
                    rows.append(((EOS_ID,), (1.0,)))
                    probs.append(w)
                elif len(cand_bytes) > 0:
                    rows.append(self.sparse_row_for_bytes(cand_bytes))
                    probs.append(w)
            else:
                if (not is_eos) and len(cand_bytes) > r and cand_bytes.startswith(prefix_bytes):
                    rows.append(self.sparse_row_for_bytes(cand_bytes[r:]))
                    probs.append(w)

        v_s = self.student_tokenizer.vocab_size
        if not rows:
            return torch.zeros((0, v_s), dtype=torch.float32), torch.zeros((0,), dtype=torch.float32)

        p_mat = torch.zeros((len(rows), v_s), dtype=torch.float32)
        for k_idx, (col_ids, col_ws) in enumerate(rows):
            for cid, cw in zip(col_ids, col_ws):
                p_mat[k_idx, cid] = cw
        p_t = torch.tensor(probs, dtype=torch.float64)
        p_t = (p_t / p_t.sum()).to(dtype=torch.float32)
        return p_mat, p_t

    def project_teacher_topk_to_student(
        self,
        candidates: Sequence[tuple[bytes, bool, float]],
        *,
        prefix_bytes: bytes = b"",
        fallback_student_id: int = EOS_ID,
    ) -> Tensor:
        """Project teacher top-K distribution into student vocabulary simplex via q_proj = p_T^T P."""
        v_s = self.student_tokenizer.vocab_size
        if not (0 <= int(fallback_student_id) < v_s):
            raise ValueError(f"fallback_student_id out of range: {fallback_student_id}")

        r = len(prefix_bytes)
        q_proj = torch.zeros(v_s, dtype=torch.float64)
        mass_used = 0.0

        for cand_bytes, is_eos, prob in candidates:
            w = float(prob)
            if not (w > 0.0) or w != w:
                continue
            if r == 0:
                if is_eos:
                    q_proj[EOS_ID] += w
                    mass_used += w
                elif len(cand_bytes) > 0:
                    col_ids, col_ws = self.sparse_row_for_bytes(cand_bytes)
                    for cid, cw in zip(col_ids, col_ws):
                        q_proj[cid] += w * cw
                    mass_used += w
            else:
                if (not is_eos) and len(cand_bytes) > r and cand_bytes.startswith(prefix_bytes):
                    col_ids, col_ws = self.sparse_row_for_bytes(cand_bytes[r:])
                    for cid, cw in zip(col_ids, col_ws):
                        q_proj[cid] += w * cw
                    mass_used += w

        if mass_used > 1e-12:
            q_proj /= mass_used
        else:
            q_proj.zero_()
            q_proj[int(fallback_student_id)] = 1.0

        out = q_proj.to(dtype=torch.float32)
        out_sum = float(out.sum().item())
        if out_sum > 0.0:
            out = out / out_sum
        return out


def align_teacher_topk_to_student(
    *,
    completion_text: str,
    teacher_steps: Sequence[TeacherTopKStep],
    student_prompt_ids: Sequence[int],
    student_tokenizer: CustomHybridBPETokenizer,
    teacher_byte_cache: TeacherTokenByteCache,
    xtoken_projector: XTokenSparseProjector,
) -> AlignedDistillTargets:
    """Align cached teacher top-K completion steps to every student completion token via exact UTF-8 byte offsets."""
    comp_bytes = completion_text.encode("utf-8")
    comp_len = len(comp_bytes)
    s_comp_ids, s_comp_spans = student_tokenizer.encode_with_byte_spans(completion_text)
    full_s_comp_ids = list(s_comp_ids) + [student_tokenizer.eos_token_id]

    # Separate normal content teacher steps and the trailing EOS teacher step.
    content_steps = [st for st in teacher_steps if not st.is_eos_step]
    eos_steps = [st for st in teacher_steps if st.is_eos_step]
    eos_step = eos_steps[-1] if eos_steps else None

    def _find_teacher_step(byte_offset: int) -> tuple[TeacherTopKStep | None, bytes]:
        if byte_offset >= comp_len:
            return eos_step, b""
        for st in content_steps:
            if st.byte_start <= byte_offset < st.byte_end:
                return st, comp_bytes[st.byte_start : byte_offset]
        # Fallback: nearest teacher step starting at or before byte_offset.
        best = None
        for st in content_steps:
            if st.byte_start <= byte_offset:
                best = st
        if best is not None:
            return best, comp_bytes[best.byte_start : byte_offset]
        return (content_steps[0], b"") if content_steps else (eos_step, b"")

    bld_rows: list[Tensor] = []
    xtok_rows: list[Tensor] = []

    for pos_idx, s_tid in enumerate(full_s_comp_ids):
        if pos_idx < len(s_comp_spans):
            byte_offset = s_comp_spans[pos_idx][0]
            fallback_byte = comp_bytes[byte_offset] if byte_offset < comp_len else BYTE_EOS_CLASS
        else:
            byte_offset = comp_len
            fallback_byte = BYTE_EOS_CLASS

        t_step, prefix_bytes = _find_teacher_step(byte_offset)
        if t_step is None:
            candidates: list[tuple[bytes, bool, float]] = []
        else:
            candidates = [
                (*teacher_byte_cache.lookup(tid), prob)
                for tid, prob in zip(t_step.topk_token_ids, t_step.topk_probs)
            ]

        p_byte = marginalize_teacher_topk_to_bytes(
            candidates,
            prefix_bytes=prefix_bytes,
            fallback_byte_class=fallback_byte,
        )
        q_proj = xtoken_projector.project_teacher_topk_to_student(
            candidates,
            prefix_bytes=prefix_bytes,
            fallback_student_id=s_tid,
        )
        bld_rows.append(p_byte)
        xtok_rows.append(q_proj)

    return AlignedDistillTargets(
        student_prompt_ids=tuple(int(x) for x in student_prompt_ids),
        student_completion_ids=tuple(int(x) for x in full_s_comp_ids),
        bld_byte_targets=torch.stack(bld_rows, dim=0),
        xtoken_proj_targets=torch.stack(xtok_rows, dim=0),
    )


def soft_target_kl(target_probs: Tensor, student_logits: Tensor, *, temperature: float = 1.0) -> Tensor:
    """Numerically stable forward KL D_KL(target_probs || softmax(student_logits / T)) * T^2."""
    t = float(temperature)
    p = target_probs.float().clamp(min=1e-8)
    p = p / p.sum(dim=-1, keepdim=True)
    log_q = F.log_softmax(student_logits.float() / t, dim=-1)
    log_p = p.log()
    kl = (p * (log_p - log_q)).sum(dim=-1)
    return (kl.mean()) * (t * t)


def prob_space_kl(target_probs: Tensor, student_probs: Tensor) -> Tensor:
    """Numerically stable forward KL D_KL(target_probs || student_probs) in probability simplex."""
    p = target_probs.float().clamp(min=1e-8)
    p = p / p.sum(dim=-1, keepdim=True)
    q = student_probs.float().clamp(min=1e-8)
    q = q / q.sum(dim=-1, keepdim=True)
    return (p * (p.log() - q.log())).sum(dim=-1).mean()


class BLDByteBridge(nn.Module):
    """Detachable UTF-8 byte-level decoding conversion bridge (BLD, ICML 2026 style).

    Mounted strictly as a training-only side branch off student hidden states;
    removing it leaves the student's native `lm_head` and parameter count untouched.
    """

    bridge_kind: str = "bld_byte_bridge"

    def __init__(
        self,
        hidden_size: int,
        student_tokenizer: CustomHybridBPETokenizer,
        *,
        bottleneck_dim: int = 256,
        temperature: float = 1.5,
        head_marginal_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.bottleneck_dim = int(bottleneck_dim)
        self.temperature = float(temperature)
        self.head_marginal_weight = float(head_marginal_weight)

        self.norm = nn.LayerNorm(self.hidden_size)
        self.down = nn.Linear(self.hidden_size, self.bottleneck_dim)
        self.up = nn.Linear(self.bottleneck_dim, NUM_BYTE_CLASSES)
        self.register_buffer(
            "first_byte_matrix",
            student_tokenizer.first_byte_incidence_matrix(),
            persistent=False,
        )

    def forward_byte_logits(self, hidden_states: Tensor) -> Tensor:
        x = self.norm(hidden_states.float())
        return self.up(F.silu(self.down(x)))

    def compute_loss(
        self,
        hidden_states: Tensor,
        student_logits: Tensor,
        target_byte_probs: Tensor,
    ) -> tuple[Tensor, dict[str, float]]:
        byte_logits = self.forward_byte_logits(hidden_states)
        bridge_kl = soft_target_kl(target_byte_probs, byte_logits, temperature=self.temperature)

        # Exact byte marginalization of student's own lm_head probabilities (zero extra inference params).
        student_probs = F.softmax(student_logits.float() / self.temperature, dim=-1)
        student_byte_probs = student_probs @ self.first_byte_matrix.to(student_probs.device)
        head_kl = prob_space_kl(target_byte_probs, student_byte_probs) * (self.temperature * self.temperature)

        w = self.head_marginal_weight
        total = (1.0 - w) * bridge_kl + w * head_kl
        metrics = {
            "bld_bridge_kl": float(bridge_kl.detach().item()),
            "bld_head_byte_kl": float(head_kl.detach().item()),
            "bld_total_kl": float(total.detach().item()),
        }
        return total, metrics

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class XTokenProjBridge(nn.Module):
    """Detachable sparse-projection P-KL conversion bridge (X-Token, 2026 style).

    Mounted strictly as a training-only side branch off student hidden states;
    removing it leaves the student's native `lm_head` and parameter count untouched.
    """

    bridge_kind: str = "xtoken_proj_bridge"

    def __init__(
        self,
        hidden_size: int,
        student_vocab_size: int,
        *,
        rank: int = 128,
        temperature: float = 1.5,
        head_pkl_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.student_vocab_size = int(student_vocab_size)
        self.rank = int(rank)
        self.temperature = float(temperature)
        self.head_pkl_weight = float(head_pkl_weight)

        self.norm = nn.LayerNorm(self.hidden_size)
        self.proj_in = nn.Linear(self.hidden_size, self.rank)
        self.proj_out = nn.Linear(self.rank, self.student_vocab_size)

    def forward_projected_logits(self, hidden_states: Tensor) -> Tensor:
        x = self.norm(hidden_states.float())
        return self.proj_out(F.silu(self.proj_in(x)))

    def compute_loss(
        self,
        hidden_states: Tensor,
        student_logits: Tensor,
        target_proj_probs: Tensor,
    ) -> tuple[Tensor, dict[str, float]]:
        bridge_logits = self.forward_projected_logits(hidden_states)
        bridge_kl = soft_target_kl(target_proj_probs, bridge_logits, temperature=self.temperature)
        head_kl = soft_target_kl(target_proj_probs, student_logits, temperature=self.temperature)

        w = self.head_pkl_weight
        total = (1.0 - w) * bridge_kl + w * head_kl
        metrics = {
            "xtoken_bridge_pkl": float(bridge_kl.detach().item()),
            "xtoken_head_pkl": float(head_kl.detach().item()),
            "xtoken_total_pkl": float(total.detach().item()),
        }
        return total, metrics

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class DetachableBridgeHost:
    """Protocol mixin / helper auditing zero-drift detachment for any student model carrying `.bridge`."""

    @staticmethod
    @torch.no_grad()
    def detach_and_audit(
        student,
        probe_input_ids: Tensor,
        probe_attention_mask: Tensor | None = None,
    ) -> dict[str, object]:
        """Detach active bridge and verify 0.0 native logit drift and 0 extra inference params."""
        bridge_before = getattr(student, "bridge", None)
        bridge_kind = getattr(bridge_before, "bridge_kind", "none") if bridge_before is not None else "none"
        bridge_params_before = (
            sum(p.numel() for p in bridge_before.parameters()) if bridge_before is not None else 0
        )
        base_params_before = student.native_param_count()

        logits_before = student.forward_native_logits(probe_input_ids, probe_attention_mask).detach().float().cpu()
        student.detach_bridge()
        logits_after = student.forward_native_logits(probe_input_ids, probe_attention_mask).detach().float().cpu()

        max_abs_diff = float((logits_before - logits_after).abs().max().item())
        base_params_after = student.native_param_count()
        extra_inference_params = int(student.extra_inference_param_count())

        if extra_inference_params != 0:
            raise RuntimeError(f"Bridge detachment left {extra_inference_params} extra inference parameters")
        if max_abs_diff != 0.0:
            raise RuntimeError(f"Bridge detachment altered native lm_head logits by {max_abs_diff}")
        if base_params_before != base_params_after:
            raise RuntimeError(
                f"Native parameter count changed during bridge detachment: {base_params_before} -> {base_params_after}"
            )

        return {
            "bridge_kind": bridge_kind,
            "bridge_training_params": int(bridge_params_before),
            "native_student_params": int(base_params_after),
            "extra_inference_params": extra_inference_params,
            "max_abs_logit_diff": max_abs_diff,
            "zero_drift_verified": max_abs_diff == 0.0 and extra_inference_params == 0,
        }


__all__ = [
    "AlignedDistillTargets",
    "BLDByteBridge",
    "DetachableBridgeHost",
    "TeacherTokenByteCache",
    "TeacherTopKStep",
    "XTokenProjBridge",
    "XTokenSparseProjector",
    "align_teacher_topk_to_student",
    "marginalize_teacher_topk_to_bytes",
    "prob_space_kl",
    "soft_target_kl",
]
