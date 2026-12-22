"""Multi-teacher on-policy distillation building blocks.

This is *distillation* (not reinforcement learning) and it is distinct from the P²-MOPD parameter
prior (:mod:`research_rl.optim.parameter_prior`): here several teachers define the target
next-token distribution; there, task vectors constrain the student's weights. ``P2PriorRule``
works with any loss, including the ones built from this module.

What this module does **not** provide: the P²-MOPD distillation objective itself (paper Eq. 2-3,
App. A: per-prompt *routed* teacher π_{θ_d(x)}, a support-restricted top-16 / nucleus-0.99
reverse-KL reward used inside a policy-gradient surrogate). Concretely:

* :class:`TeacherEnsemble` passed to TRL ``DistillationTrainer`` gives a teacher with **one
  global, static weight vector** ``[K]`` (mixture or product). TRL 1.18 calls the teacher with
  ``input_ids`` / ``attention_mask`` (+ multimodal keys) only, so no per-sample domain reaches it:
  through TRL there is **no per-prompt routing**, and the loss is TRL's generalised JSD over the
  **full vocabulary** (``beta`` interpolates forward/reverse KL), not the paper's restricted reward.
* Per-prompt routing is available **offline** only: :class:`MultiTeacherBatch` /
  :func:`aggregate_teacher_logprobs` accept ``[K, B]`` (e.g. one-hot per domain) weights, and
  :func:`masked_reverse_kl` gives the routed reverse KL. No trainer in ResearchRL wires this up;
  it needs a custom ``compute_loss`` that reads the domain from the batch (not implemented).

Implemented and numerically tested:

* :func:`aggregate_teacher_logprobs` – ``"mixture"``: log Σ_i w_i p_i; ``"product"``: the
  normalised geometric mixture Σ_i w_i log p_i − logsumexp_v(Σ_i w_i log p_i). Weights may be
  global ``[K]``, per sample ``[K, B]`` (routing, e.g. one-hot per prompt domain) or per token.
  With ``normalize=False`` product mode takes raw **signed** weights (next section).
* :func:`masked_forward_kl` (KL(p_t‖p_s)) and :func:`masked_reverse_kl` (KL(p_s‖p_t)) with masks.
* :class:`MultiTeacherBatch` – student completion ids/mask + per-teacher log-probs + weights.
* :class:`TeacherEnsemble` – an ``nn.Module`` over several HF causal LMs whose ``forward().logits``
  are the aggregated log-probabilities, and which also exposes what TRL ``DistillationTrainer``
  actually reads from a teacher (TRL 1.18 computes the loss chunk-wise from
  ``teacher.base_model(...).last_hidden_state`` and ``teacher.get_output_embeddings()``; it never
  calls ``teacher(...).logits``):

  - product mode: hidden = concat_i(w_i·s_i·h_i), head = concat_i(W_i) (+ Σ w_i s_i b_i) — exact
    and memory-linear (a copy of the teachers' heads, V × Σ H_i),
  - mixture mode is not linear in any hidden state, so hidden = log-mixture (width V) and the head
    is the V×V identity. Exact, but O(V²) memory: guarded by ``max_identity_vocab``.

Signed log-linear teachers (opt-in: ``normalize=False``, product mode only)
---------------------------------------------------------------------------
Target ``pi(v) ∝ Π_j p_j(v)^{w_j}`` with raw weights of either sign, i.e. ``softmax(Σ_j w_j z_j)``.
The weights are never rescaled: that would change the target's temperature. Presets (each sums to 1):

* :meth:`TeacherEnsemble.delta` – ``z_A + Σ_i (z_{T_i} − z_{B_i})``, arXiv:2610.10460v2 (2026-10-20)
  Eq. 1/3/4. A = frozen student initialisation, B_i = the exact checkpoint T_i was trained from.
* :meth:`TeacherEnsemble.endpoint` – ``z_A + Σ_i (z_{T_i} − z_A)``, the control of the same Eq. 1.
* :meth:`TeacherEnsemble.extrapolated` – ``λ z_T + (1 − λ) z_ref``: the per-state target of the ExOPD
  baseline as described in arXiv:2610.13521v2 (2026-10-17) Eq. 14 and App. B.4 (λ = 1.25).

Our adaptation, not the papers': general signed weights, per-delta ``scales``, merging of identical
members, the zero-probability convention of :func:`aggregate_teacher_logprobs`, and the estimator. The
papers train on a sampled-token reward (2610.10460 centres it by the batch mean; ExOPD's omits the
per-state normaliser); TRL with ``beta=1`` minimises the full-vocabulary per-state reverse KL to the same
target, averaged over the batch's tokens. With ``temperature=T`` TRL's target is ``softmax(z / T)``.

Assumptions: all members share token ids. 2610.10460 restricts every model to the effective vocabulary
before composing; TRL's loss covers every row, and masking the teacher alone would make the reverse KL
infinite, so rows stay unmasked here: check them with :meth:`TeacherEnsemble.check_target`. Deltas are
not calibrated for differences in logit temperature between checkpoints (the paper's own caveat).
Not supported through TRL: ``PeftModel`` members (an error asks to merge the adapters first).
NOT_TESTED: any effect on model quality, GPU / Triton kernels. If the loss runs inside an active bf16
autocast, its matmuls round ``w·h`` and the heads to bf16; on CPU, TRL 1.18 with ``bf16=True`` evaluated
the loss outside autocast in fp32 (tested), other devices are NOT_TESTED.

Not covered (documented only): TRL's ``trl.experimental.async_distillation.AsyncDistillationTrainer``
needs a running vLLM server for teacher log-probs and was not exercised here; DeepSpeed/FSDP
sharding of the ensemble is NOT_TESTED (CPU only).
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import torch
from accelerate.utils import is_peft_model
from torch import nn
from transformers.modeling_outputs import BaseModelOutput, CausalLMOutputWithPast

AGGREGATION_MODES = ("mixture", "product")
# Config attributes TRL reads to post-process teacher logits (see DistillationTrainer._compute_loss).
_LOGIT_SCALE_ATTRS = ("logit_scale", "output_multiplier", "lm_head_multiplier", "logits_scaling")
_SOFTCAP_ATTR = "final_logit_softcapping"


# ===================================================================================== aggregation
def normalize_weights(weights: torch.Tensor | Sequence[float]) -> torch.Tensor:
    """Non-negative weights normalised to sum to 1 along dim 0 (the teacher axis), in float64."""
    w = torch.as_tensor(weights, dtype=torch.float64)
    if (w < 0).any():
        raise ValueError(
            "teacher weights must be non-negative (signed weights need mode='product' and normalize=False)"
        )
    total = w.sum(0, keepdim=True)
    if not torch.isfinite(total).all():  # NaN fails every comparison, so test it explicitly
        raise ValueError("teacher weights must be finite")
    if (total <= 0).any():
        raise ValueError("teacher weights must not all be zero")
    return w / total


def _raw_weights(weights: torch.Tensor | Sequence[float], mode: str) -> torch.Tensor:
    """Validate weights that are used as given (``normalize=False``), in float64."""
    w = torch.as_tensor(weights, dtype=torch.float64)
    if not torch.isfinite(w).all():
        raise ValueError("teacher weights must be finite")
    if (w == 0).all(0).any():
        raise ValueError("teacher weights must not all be zero")
    if mode == "mixture" and (w < 0).any():
        raise ValueError("a mixture cannot have negative weights; signed weights need mode='product'")
    return w


def _broadcast_weights(weights: torch.Tensor, logprobs: torch.Tensor) -> torch.Tensor:
    """Reshape ``[K, *prefix]`` weights to broadcast against ``[K, ..., V]`` log-probs."""
    w = weights.to(device=logprobs.device, dtype=logprobs.dtype)
    if w.shape[0] != logprobs.shape[0]:
        raise ValueError(f"{w.shape[0]} weights for {logprobs.shape[0]} teachers")
    if w.dim() > logprobs.dim() - 1 or tuple(w.shape[1:]) != tuple(logprobs.shape[1 : w.dim()]):
        raise ValueError(f"weights of shape {tuple(w.shape)} do not prefix log-probs {tuple(logprobs.shape)}")
    return w.reshape(*w.shape, *([1] * (logprobs.dim() - w.dim())))


def aggregate_teacher_logprobs(
    teacher_logprobs: torch.Tensor,
    weights: torch.Tensor | Sequence[float],
    mode: str = "mixture",
    *,
    normalize: bool = True,
) -> torch.Tensor:
    """Combine K teachers' log-probabilities ``[K, ..., V]`` into one log-distribution ``[..., V]``.

    ``mixture``: log Σ_i w_i p_i (zero-weight teachers contribute nothing).
    ``product``: Σ_i w_i log p_i, renormalised over the vocabulary.
    ``weights`` is ``[K]`` or ``[K, *prefix]`` (e.g. ``[K, B]`` per-sample routing).

    ``normalize=False`` uses the weights as given; in product mode they may then be negative. A token
    with probability 0 under a positive-weight teacher has probability 0 in the target, even when a
    negative-weight teacher also excludes it (so a vocabulary mask shared by all teachers survives).
    With negative weights it is an error if only a negative-weight teacher excludes a token (infinite
    ratio) or if no token is left.
    """
    if mode not in AGGREGATION_MODES:
        raise ValueError(f"mode must be one of {AGGREGATION_MODES}, got {mode!r}")
    w = normalize_weights(weights) if normalize else _raw_weights(weights, mode)
    w = _broadcast_weights(w, teacher_logprobs)
    if mode == "mixture":
        log_w = torch.where(w > 0, w.clamp_min(torch.finfo(w.dtype).tiny).log(), -torch.inf)
        return torch.logsumexp(log_w + teacher_logprobs, dim=0)
    # product: avoid 0 * (-inf) = nan for zero-weight teachers
    terms = torch.where(w != 0, w * teacher_logprobs, torch.zeros_like(teacher_logprobs))
    s = terms.sum(0)
    if (w < 0).any():
        s = s.masked_fill(((w > 0) & torch.isneginf(teacher_logprobs)).any(0), -torch.inf)
        if torch.isposinf(s).any():
            raise ValueError(
                "a negative-weight teacher gives probability 0 to a token that every positive-weight "
                "teacher allows: the signed product is unbounded there"
            )
        if torch.isneginf(s).all(-1).any():
            raise ValueError("the positive-weight teachers have no common token")
    return s - torch.logsumexp(s, dim=-1, keepdim=True)


def vocab_tail_mass(logprobs: torch.Tensor, effective_vocab: int) -> torch.Tensor:
    """Probability on ids ``>= effective_vocab`` (padding rows of the embedding matrix), per position."""
    if not 0 < effective_vocab <= logprobs.shape[-1]:
        raise ValueError(f"effective_vocab must be in [1, {logprobs.shape[-1]}], got {effective_vocab}")
    return logprobs[..., effective_vocab:].exp().sum(-1)


# ===================================================================================== KL helpers
def _reduce(per_token: torch.Tensor, mask: torch.Tensor | None, reduction: str) -> torch.Tensor:
    if mask is not None:
        m = mask.to(dtype=per_token.dtype, device=per_token.device)
        per_token = per_token * m
    if reduction == "none":
        return per_token
    if reduction == "sum":
        return per_token.sum()
    if reduction == "mean":
        n = per_token.numel() if mask is None else mask.sum()
        return per_token.sum() / torch.as_tensor(n, dtype=per_token.dtype).clamp_min(1)
    raise ValueError(f"reduction must be none/sum/mean, got {reduction!r}")


def _kl(p_logprobs: torch.Tensor, q_logprobs: torch.Tensor) -> torch.Tensor:
    """Σ_v p_v (log p_v − log q_v) with 0·log 0 = 0."""
    p = p_logprobs.exp()
    diff = torch.where(p > 0, p_logprobs - q_logprobs, torch.zeros_like(p_logprobs))
    return (p * diff).sum(-1)


def masked_forward_kl(
    teacher_logprobs: torch.Tensor,
    student_logprobs: torch.Tensor,
    mask: torch.Tensor | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """KL(p_teacher ‖ p_student) per token over the last (vocab) dim; ``mean`` averages valid tokens."""
    return _reduce(_kl(teacher_logprobs, student_logprobs), mask, reduction)


def masked_reverse_kl(
    student_logprobs: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    mask: torch.Tensor | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """KL(p_student ‖ p_teacher) per token (the on-policy distillation objective)."""
    return _reduce(_kl(student_logprobs, teacher_logprobs), mask, reduction)


# ===================================================================================== batch / specs
@dataclass
class TeacherSpec:
    """A teacher: a model id/path or an instantiated causal LM, plus its aggregation weight."""

    name: str
    model: str | nn.Module
    weight: float = 1.0
    revision: str | None = None

    def load(self, dtype: torch.dtype | str | None = None) -> nn.Module:
        if isinstance(self.model, nn.Module):
            return self.model
        from transformers import AutoModelForCausalLM

        return AutoModelForCausalLM.from_pretrained(self.model, revision=self.revision, dtype=dtype)


@dataclass
class MultiTeacherBatch:
    """Student completions with K teachers' next-token log-probs.

    ``teacher_logprobs`` is ``[K, B, T, V]`` aligned with ``completion_ids`` ``[B, T]`` (position t
    holds the distribution that predicts ``completion_ids[:, t]``); ``weights`` is ``[K]``,
    ``[K, B]`` (per-sample routing) or ``[K, B, T]``. ``normalize=False`` keeps the weights as given,
    e.g. a delta target routed per prompt: ``[K, B]`` with rows for anchor, teachers and bases.
    """

    completion_ids: torch.Tensor
    completion_mask: torch.Tensor
    teacher_logprobs: torch.Tensor
    weights: torch.Tensor
    teacher_names: list[str] = field(default_factory=list)
    normalize: bool = True

    def __post_init__(self) -> None:
        b, t = self.completion_ids.shape
        if tuple(self.completion_mask.shape) != (b, t):
            raise ValueError("completion_mask must match completion_ids")
        if self.teacher_logprobs.dim() != 4 or tuple(self.teacher_logprobs.shape[1:3]) != (b, t):
            raise ValueError(
                f"teacher_logprobs must be [K, {b}, {t}, V], got {tuple(self.teacher_logprobs.shape)}"
            )
        self.weights = torch.as_tensor(self.weights, dtype=torch.float64)
        _broadcast_weights(self.weights, self.teacher_logprobs)
        if self.teacher_names and len(self.teacher_names) != self.num_teachers:
            raise ValueError("one name per teacher")

    @property
    def num_teachers(self) -> int:
        return int(self.teacher_logprobs.shape[0])

    def aggregated(self, mode: str = "mixture") -> torch.Tensor:
        return aggregate_teacher_logprobs(self.teacher_logprobs, self.weights, mode, normalize=self.normalize)

    def teacher_token_logprobs(self) -> torch.Tensor:
        """``[K, B, T]`` log-prob each teacher assigns to the sampled completion tokens."""
        idx = self.completion_ids.unsqueeze(0).unsqueeze(-1).expand(self.num_teachers, -1, -1, 1)
        return self.teacher_logprobs.gather(-1, idx).squeeze(-1)

    def reverse_kl(self, student_logprobs: torch.Tensor, mode: str = "mixture") -> torch.Tensor:
        return masked_reverse_kl(student_logprobs, self.aggregated(mode), self.completion_mask)

    def forward_kl(self, student_logprobs: torch.Tensor, mode: str = "mixture") -> torch.Tensor:
        return masked_forward_kl(self.aggregated(mode), student_logprobs, self.completion_mask)


# ===================================================================================== ensemble
def _text_config(model: Any) -> Any:
    cfg = model.config
    return cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg


def _trl_logit_scale(cfg: Any) -> float:
    """The logit multiplier TRL's DistillationTrainer applies for this config (1.0 if none)."""
    for attr in ("logit_scale", "output_multiplier", "lm_head_multiplier"):
        v = getattr(cfg, attr, None)
        if v is not None:
            return float(v)
    if getattr(cfg, "logits_scaling", None) is not None:
        s = float(cfg.logits_scaling)
        return s if getattr(cfg, "model_type", None) == "hyperclovax" else 1.0 / s
    return 1.0


class _EnsembleHead(nn.Module):
    """Stand-in ``lm_head``: ``logits = hidden @ weight.T + bias`` (what TRL's chunked loss computes)."""

    weight: torch.Tensor

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None) -> None:
        super().__init__()
        self.register_buffer("weight", weight, persistent=False)
        self.bias: torch.Tensor | None
        if bias is None:
            self.bias = None
        else:
            self.register_buffer("bias", bias, persistent=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        bias = None if self.bias is None else self.bias.to(hidden.dtype)
        return nn.functional.linear(hidden, self.weight.to(hidden.dtype), bias)


class _EnsembleBackbone:
    """Callable returned by ``TeacherEnsemble.base_model`` (TRL calls ``base_model(**inputs)``)."""

    def __init__(self, ensemble: TeacherEnsemble) -> None:
        self._ensemble = ensemble

    def __call__(self, **inputs: Any) -> BaseModelOutput:
        return BaseModelOutput(last_hidden_state=self._ensemble.trl_hidden_states(**inputs))


class TeacherEnsemble(nn.Module):
    """Several frozen HF causal LMs (shared vocabulary) acting as one teacher with static weights.

    ``forward(...).logits`` are the aggregated log-probabilities (already normalised), so the
    module can be used anywhere a teacher's logits are consumed. For TRL ``DistillationTrainer``
    (``teacher_model=ensemble``) it also provides ``config``, ``base_model`` and
    ``get_output_embeddings()`` such that ``base_model(...).last_hidden_state @ head.weight.T +
    head.bias`` reproduces the aggregated distribution up to a per-position constant.

    The weights are one global ``[K]`` vector fixed at construction: inside TRL this is a global
    mixture / product teacher under TRL's full-vocabulary JSD, **not** the per-prompt routed
    teacher of MOPD (see the module docstring for the offline routed path).

    ``normalize=False`` (product mode only) keeps the weights as given and allows negative ones; see
    "Signed log-linear teachers" in the module docstring and the presets :meth:`delta`,
    :meth:`endpoint` and :meth:`extrapolated`. Signed terms cancel, so in this mode the TRL view is fp32
    whatever the members' dtype; ``forward()`` combines the logits as each member returns them, i.e.
    already rounded for bf16 members. Every member costs one forward per batch and one copy of its head.

    Members are frozen in place, so none may be the model being trained (it would silently stop
    learning). The trainer puts its model in train mode, which members never are: such a member raises at
    the first training step. Not detected: a separate module that merely shares parameter tensors.
    """

    # Declared for the type checker: buffers / module lists registered in __init__.
    weights: torch.Tensor
    teachers: Any

    def __init__(
        self,
        teachers: Sequence[nn.Module],
        weights: Sequence[float] | None = None,
        mode: str = "mixture",
        *,
        names: Sequence[str] | None = None,
        max_identity_vocab: int = 8192,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        if mode not in AGGREGATION_MODES:
            raise ValueError(f"mode must be one of {AGGREGATION_MODES}, got {mode!r}")
        if not normalize and mode != "product":
            raise ValueError("normalize=False (raw, possibly signed weights) needs mode='product'")
        if not teachers:
            raise ValueError("at least one teacher is required")
        vocab = {int(_text_config(t).vocab_size) for t in teachers}
        if len(vocab) != 1:
            raise ValueError(f"teachers must share a vocabulary, got vocab sizes {sorted(vocab)}")
        self.vocab_size = vocab.pop()
        self.mode = mode
        self.normalize = normalize
        self.max_identity_vocab = max_identity_vocab
        self.teachers = nn.ModuleList(teachers)
        self.teachers.requires_grad_(False)
        self.teachers.eval()
        raw = [1.0] * len(teachers) if weights is None else list(weights)
        w = normalize_weights(raw) if normalize else _raw_weights(raw, mode)
        if w.shape != (len(teachers),):
            raise ValueError("one weight per teacher")
        self.register_buffer("weights", w, persistent=False)
        self.names = list(names) if names is not None else [f"teacher{i}" for i in range(len(teachers))]
        cfg: Any = copy.deepcopy(cast(Any, teachers[0]).config)
        text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        for attr in (*_LOGIT_SCALE_ATTRS, _SOFTCAP_ATTR):  # scaling is folded into hidden/head below
            if getattr(text_cfg, attr, None) is not None:
                setattr(text_cfg, attr, None)
        self.config = cfg
        self._head: _EnsembleHead | None = None

    @classmethod
    def from_specs(
        cls,
        specs: Sequence[TeacherSpec],
        mode: str = "mixture",
        dtype: torch.dtype | str | None = None,
        *,
        normalize: bool = True,
    ) -> TeacherEnsemble:
        return cls(
            [s.load(dtype) for s in specs],
            [s.weight for s in specs],
            mode,
            names=[s.name for s in specs],
            normalize=normalize,
        )

    def train(self, mode: bool = True) -> TeacherEnsemble:
        """Members always stay in eval mode; not touching them here keeps :meth:`_check_frozen` sharp."""
        self.training = mode
        return self

    def _check_frozen(self) -> None:
        for name, t in zip(self.names, self.teachers):
            if any(m.training for m in t.modules()):
                raise RuntimeError(
                    f"ensemble member {name!r} is in train mode: it is (or shares modules with) a model being "
                    "trained, which this ensemble has frozen. Build the ensemble from copy.deepcopy(student)"
                )

    # ------------------------------------------------------------------ signed presets
    @classmethod
    def delta(
        cls,
        anchor: nn.Module,
        pairs: Sequence[tuple[nn.Module, nn.Module]],
        scales: Sequence[float] | None = None,
    ) -> TeacherEnsemble:
        """Target ``z_A + Σ_i c_i (z_{T_i} − z_{B_i})`` for ``pairs = [(T_i, B_i), ...]``.

        arXiv:2610.10460v2 Eq. 4, where every ``c_i`` is 1; ``scales`` is our addition. ``anchor`` is a
        frozen copy of the student's initial checkpoint, **not** the model being trained (members are
        frozen in place). ``B_i`` is the exact checkpoint ``T_i`` was post-trained from.

        Members that are the same object are merged and those left with weight 0 (up to rounding of the
        scales) are dropped, which saves forwards: with ``B_i is anchor`` a single teacher becomes plain distillation from ``T_i``. Two
        separately loaded copies of one checkpoint give the same target but are both evaluated.
        """
        c = [1.0] * len(pairs) if scales is None else [float(x) for x in scales]
        if not pairs or len(c) != len(pairs):
            raise ValueError("delta needs at least one (teacher, base) pair and one scale per pair")
        if not all(math.isfinite(ci) for ci in c):
            raise ValueError("scales must be finite")
        terms = [(anchor, 1.0, "anchor")]
        for i, ((teacher, base), ci) in enumerate(zip(pairs, c)):
            terms += [(teacher, ci, f"teacher{i}"), (base, -ci, f"base{i}")]
        merged: dict[int, tuple[nn.Module, float, str]] = {}
        for module, w, name in terms:
            if id(module) in merged:
                _, w0, name0 = merged[id(module)]
                w, name = w0 + w, f"{name0}={name}"
            merged[id(module)] = (module, w, name)
        residue = 1e-12 * max(1.0, *map(abs, c))  # 1 - .1 - .7 - .2 = 6e-17 in floating point
        kept = [m for m in merged.values() if abs(m[1]) > residue]
        return cls(
            [m[0] for m in kept], [m[1] for m in kept], "product", names=[m[2] for m in kept], normalize=False
        )

    @classmethod
    def endpoint(
        cls, anchor: nn.Module, teachers: Sequence[nn.Module], scales: Sequence[float] | None = None
    ) -> TeacherEnsemble:
        """Control for :meth:`delta`: ``z_A + Σ_i c_i (z_{T_i} − z_A)`` (arXiv:2610.10460v2 Eq. 1)."""
        return cls.delta(anchor, [(t, anchor) for t in teachers], scales)

    @classmethod
    def extrapolated(cls, teacher: nn.Module, reference: nn.Module, lam: float = 1.25) -> TeacherEnsemble:
        """Target ``λ z_T + (1 − λ) z_ref`` (ExOPD for ``λ > 1``; ``λ = 1`` is plain distillation).

        λ = 1.25 with ``reference`` = a frozen copy of the student's initialisation is the baseline of
        arXiv:2610.13521v2 App. B.4. Its advantage ``λ(log p_T − log p_ref) − (log p_s − log p_ref)``
        equals ``log target − log p_s`` up to the per-state log-normaliser.
        """
        if not lam > 0:
            raise ValueError(f"lam must be positive, got {lam}")
        return cls.delta(reference, [(teacher, reference)], [lam])

    # ------------------------------------------------------------------ plain forward
    def teacher_logprobs(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs: Any
    ) -> torch.Tensor:
        """``[K, B, L, V]`` fp32 log-probs of every teacher."""
        self._check_frozen()
        kwargs.pop("use_cache", None)
        out = []
        for t in self.teachers:
            logits = t(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, **kwargs).logits
            out.append(torch.log_softmax(logits.float(), dim=-1))
        return torch.stack(out)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs: Any
    ) -> CausalLMOutputWithPast:
        lp = self.teacher_logprobs(input_ids, attention_mask, **kwargs)
        agg = aggregate_teacher_logprobs(lp, self.weights, self.mode, normalize=self.normalize)
        return CausalLMOutputWithPast(logits=agg)

    @torch.no_grad()
    def check_target(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        effective_vocab: int,
        max_tail_mass: float = 1e-3,
    ) -> dict[str, float]:
        """Inspect the composed target on sample inputs; call it before training (TRL does not).

        The target is computed from the hidden states and head TRL would read, so members TRL cannot use
        raise here too. Raises if the target is NaN at any attended position, or if any attended position
        puts more than ``max_tail_mass`` (our default, not a paper's) on ids ``>= effective_vocab``
        (``len(tokenizer)``): signed sums of untrained padding rows can be large. Returns the mean entropy
        (nats), the mean top probability and the largest tail mass. Apply :func:`vocab_tail_mass` to the
        student's log-probs for its side.
        """
        logits = self.get_output_embeddings()(self.trl_hidden_states(input_ids, attention_mask).float())
        lp = torch.log_softmax(logits, dim=-1)
        lp = lp.flatten(0, 1) if attention_mask is None else lp[attention_mask.bool()]
        if torch.isnan(lp).any():
            raise ValueError("the target is NaN: a member returns non-finite hidden states or head weights")
        tail = float(vocab_tail_mass(lp, effective_vocab).max())
        if tail > max_tail_mass:
            raise ValueError(
                f"the target puts probability {tail:.3g} on ids >= {effective_vocab} (limit {max_tail_mass:g})"
            )
        return {
            "entropy": float(-_kl(lp, torch.zeros_like(lp)).mean()),
            "top_prob": float(lp.max(-1).values.exp().mean()),
            "tail_mass": tail,
        }

    # ------------------------------------------------------------------ TRL DistillationTrainer view
    @property
    def base_model(self) -> _EnsembleBackbone:
        return _EnsembleBackbone(self)

    def trl_hidden_states(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        logits_to_keep: int | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Hidden states that, through :meth:`get_output_embeddings`, give the aggregated logits."""
        kwargs.pop("use_cache", None)
        if self.mode == "mixture":
            self._check_identity_size()
            h = cast(torch.Tensor, self.forward(input_ids, attention_mask, **kwargs).logits)
        else:
            self._check_frozen()
            parts = []
            for w, t in zip(self.weights, self.teachers):
                cfg = _text_config(t)
                if is_peft_model(t):  # its .base_model is not the backbone, and head adapters would be lost
                    raise TypeError(
                        "PeftModel members are not supported: pass copy.deepcopy(peft_model).merge_and_unload()"
                    )
                if getattr(cfg, _SOFTCAP_ATTR, None) is not None:
                    raise ValueError(
                        "product mode cannot fold final_logit_softcapping (nonlinear) into a head"
                    )
                hs = t.base_model(
                    input_ids=input_ids, attention_mask=attention_mask, use_cache=False, **kwargs
                ).last_hidden_state
                if not self.normalize:
                    hs = hs.float()
                parts.append(hs * (float(w) * _trl_logit_scale(cfg)))
            h = torch.cat(parts, dim=-1)
        if logits_to_keep:
            h = h[:, -int(logits_to_keep) :, :]
        return h

    def _check_identity_size(self) -> None:
        if self.vocab_size > self.max_identity_vocab:
            raise ValueError(
                f"mixture mode exposes a {self.vocab_size}x{self.vocab_size} identity head to TRL (O(V^2) memory); "
                f"vocab exceeds max_identity_vocab={self.max_identity_vocab}. Use mode='product', raise the limit, "
                "or compute the mixture loss yourself with aggregate_teacher_logprobs + masked_reverse_kl."
            )

    def get_output_embeddings(self) -> _EnsembleHead:
        if self._head is None:
            first = self.teachers[0].get_output_embeddings()
            device = first.weight.device
            if self.mode == "mixture":
                self._check_identity_size()
                self._head = _EnsembleHead(torch.eye(self.vocab_size, device=device), None)
            else:
                weights, bias = [], None
                for w, t in zip(self.weights, self.teachers):
                    head = t.get_output_embeddings()
                    weights.append(head.weight.detach().to(device))
                    if getattr(head, "bias", None) is not None:
                        b = head.bias.detach().to(device)
                        if not self.normalize:
                            b = b.float()
                        b = b * (float(w) * _trl_logit_scale(_text_config(t)))
                        bias = b if bias is None else bias + b
                self._head = _EnsembleHead(torch.cat(weights, dim=1), bias)
        return self._head

    def get_input_embeddings(self) -> nn.Module:
        return self.teachers[0].get_input_embeddings()
