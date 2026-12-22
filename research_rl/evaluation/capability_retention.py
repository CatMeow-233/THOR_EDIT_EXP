"""Capability retention: does RL(VR) training degrade other capabilities, and does recovery help?

Research setting: a base policy is trained (e.g. RLVR on math), then optionally "recovered"
(replay, SFT on general data, merging, ...). A :class:`RetentionSuite` holds small probe tasks,
each measuring one capability, and evaluates any model on them with deterministic greedy
decoding. :class:`RetentionReport` turns the scores of ``base -> after_training -> after_recovery``
into drop / retention / recovery numbers, and :func:`logit_kl` measures how far the next-token
distributions on the probe prompts moved (``KL(base || current)``), which detects drift before it
shows up in task accuracy.

``degraded`` compares two point estimates; it is not a statistical claim, and "0 degraded" does not mean
"retained". For a three-state verdict pass the report, which keeps the per-example scores, to
:func:`research_rl.evaluation.retention_gate.gate_report`.

What is implemented: greedy generation via ``model.generate`` (bounded ``max_new_tokens``,
truncation at the first EOS id), per-capability mean scores, report arithmetic, logit-level KL,
and logging into :class:`~research_rl.core.experiment.ExperimentRecorder`. Probe *content* (which
prompts measure which capability) is the researcher's responsibility; nothing here claims that the
tiny test probes measure anything about real LLM capabilities.
"""

from __future__ import annotations

import math
import re
import unicodedata
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import takewhile
from typing import Any

import torch
from torch import nn
from transformers import GenerationConfig

from research_rl.evaluation.metrics import _position_chunks, exact_match, normalize_answer

Scorer = Callable[[str, str], float]  # (prediction, reference answer) -> score

# A word character of a script that separates words. Thai, Lao, Myanmar, Khmer, Han and kana do not, and
# Hangul attaches particles to the word, so a following character is no evidence of a longer word there.
_SPACED_WORD_CHAR = (
    r"[^\W\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff"
    r"\uff66-\uff9f\U00020000-\U0003ffff]"
)


def _is_mark(char: str) -> bool:
    """Combining accent or vowel sign (``\\w`` does not match them); variation selectors only pick a glyph."""
    return unicodedata.category(char).startswith("M") and not "\ufe00" <= char <= "\ufe0f"


def _continues_word(ref: str, rest: str) -> bool:
    """Whether ``rest`` prolongs the last word of ``ref``.

    A final token that starts and ends with a digit (``12``, ``1e5``) is a number, not a word: ``12km`` states 12.
    """
    end = len(ref)
    while end and _is_mark(ref[end - 1]):
        end -= 1
    word = ref[:end]
    if not rest or not re.search(r"\w$", word):
        return False
    if _is_mark(rest[0]):
        return True
    if word[-1].isdigit() and not re.search(rf"(?<!\w)(?!\d){_SPACED_WORD_CHAR}\w*$", word):
        return False
    return bool(re.match(_SPACED_WORD_CHAR, word[-1]) and re.match(_SPACED_WORD_CHAR, rest))


def exact_match_scorer(prediction: str, answer: str) -> float:
    """1.0 if the whitespace-normalised prediction equals the answer, else 0.0."""
    return 1.0 if exact_match(prediction, answer) else 0.0


def prefix_match_scorer(prediction: str, answer: str) -> float:
    """1.0 if the whitespace-normalised prediction *starts with* the answer.

    Useful when generation runs to ``max_new_tokens`` without emitting EOS. An empty answer never scores,
    and a number must not continue (``120``, ``12.5``, ``12,000`` and ``12/5`` do not match ``12``). An
    answer ending in a word must end at a word boundary (``Answer: B`` does not match ``A``, nor ``B1a``
    ``B1``), except in scripts written without spaces; after a number, letters are allowed (``12km``). The
    article in ``A good question`` still matches the choice ``A``.
    """
    pred, ref = normalize_answer(prediction), normalize_answer(answer)
    # 修正：空的參考答案對任何輸出都算對；"120" 開頭是 "12" 也被算對。
    if not ref or not pred.startswith(ref):
        return 0.0
    rest = pred[len(ref) :]
    if ref[-1].isdigit() and re.match(r"\d|[.,/]\d|[eE][-+]?\d", rest):
        return 0.0
    if re.search(r"\d[.,/]$", ref) and re.match(r"\d", rest):
        return 0.0
    # 修正："Answer: B" 開頭是 "A"，也被算成答對選項 A。
    if _continues_word(ref, rest):
        return 0.0
    return 1.0


@dataclass(frozen=True)
class ProbeTask:
    """One capability probe: ``(prompt, answer)`` examples scored by ``scorer``.

    ``cluster_ids`` (one per example, e.g. a template or passage id) marks examples that are not
    independent; the retention gate then uses clusters as its units. Mean scores ignore it.
    """

    name: str
    examples: tuple[tuple[str, str], ...]
    scorer: Scorer = exact_match_scorer
    max_new_tokens: int | None = None  # None: use the suite default
    cluster_ids: tuple[str, ...] | None = None  # None: every example is its own unit

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ProbeTask needs a non-empty name")
        examples = tuple((str(p), str(a)) for p, a in self.examples)
        if not examples:
            raise ValueError(f"ProbeTask {self.name!r} has no examples")
        if any(not p for p, _ in examples):
            raise ValueError(f"ProbeTask {self.name!r} has an empty prompt")
        object.__setattr__(self, "examples", examples)
        if self.cluster_ids is not None:
            clusters = tuple(str(c) for c in self.cluster_ids)
            if len(clusters) != len(examples):
                raise ValueError(
                    f"ProbeTask {self.name!r}: {len(clusters)} cluster_ids for {len(examples)} examples"
                )
            object.__setattr__(self, "cluster_ids", clusters)

    @property
    def prompts(self) -> list[str]:
        return [p for p, _ in self.examples]


@dataclass
class SuiteResult:
    """Per-capability mean score plus the raw predictions they were computed from."""

    scores: dict[str, float]
    predictions: dict[str, list[str]] = field(default_factory=dict)
    per_example_scores: dict[str, list[float]] = field(default_factory=dict)


@dataclass(frozen=True)
class KLResult:
    """Mean per-token ``KL(base || current)`` over probe prompt positions (natural log)."""

    mean_kl: float
    num_tokens: int
    per_prompt_kl: tuple[float, ...]  # summed over the positions of each prompt


def _encode(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def _device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def _save_modes(*models: nn.Module) -> list[tuple[nn.Module, bool]]:
    """``(module, training)`` of every module, roots first; take it before any ``eval()`` call."""
    return [(m, m.training) for model in models for m in (model, *model.modules())]


def _restore_modes(models: Sequence[nn.Module], modes: Sequence[tuple[nn.Module, bool]]) -> None:
    """Put every module back in its own saved mode.

    ``model.train(flag)`` alone would switch deliberately frozen (eval) submodules to train mode. It is
    still called first, so that custom ``train()`` overrides see the same calls as before.
    """
    # 修正：model.train(True) 會把刻意設成 eval 的子模組（凍結的 dropout / norm）一起切回 train。
    saved = dict(modes)
    for model in models:
        model.train(saved[model])
    for module, training in modes:
        module.training = training


def _stop_ids(tokenizer: Any, configs: Iterable[GenerationConfig]) -> list[int]:
    """The tokenizer's EOS plus every EOS id of ``configs`` (chat models often declare more than one)."""
    ids: list[int] = []
    for value in (tokenizer.eos_token_id, *(c.eos_token_id for c in configs)):
        ids += [int(i) for i in ([value] if isinstance(value, int) else value or [])]
    return list(dict.fromkeys(ids))


def _neutralise_generation_configs(model: nn.Module) -> list[tuple[nn.Module, GenerationConfig]]:
    """Swap every ``GenerationConfig`` stored on ``model``'s modules for a default one.

    Returns ``(module, original)`` pairs so the caller can restore them.
    """
    saved: list[tuple[nn.Module, GenerationConfig]] = []
    for module in model.modules():
        original = module.__dict__.get("generation_config")
        if isinstance(original, GenerationConfig):
            saved.append((module, original))
    for module, _ in saved:
        setattr(module, "generation_config", GenerationConfig())  # noqa: B010
    return saved


@torch.no_grad()
def greedy_generate(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    max_new_tokens: int,
    batch_size: int = 1,
) -> list[str]:
    """Deterministic greedy continuations of ``prompts`` (decoded, EOS and everything after removed).

    This is plain argmax decoding: the only stopping rules are ``max_new_tokens`` and the EOS ids, i.e. the
    tokenizer's EOS plus every ``eos_token_id`` in the model's ``generation_config`` (e.g. both
    ``<|im_end|>`` and ``<|endoftext|>``). Whatever else the model's ``generation_config`` carries
    (sampling, beams, repetition penalties, ``no_repeat_ngram_size``, ``suppress_tokens``, ``bad_words_ids``,
    ``min_length`` / ``min_new_tokens``, ``stop_strings``, forced tokens, ...) is ignored: HF
    ``generate`` fills every unset field of a passed config from ``self.generation_config``, so for
    the duration of the call every ``GenerationConfig`` held by ``model`` or one of its submodules
    (this also reaches the inner model of a PEFT wrapper) is replaced by a default one and restored
    afterwards. Not thread-safe with concurrent use of the same model. With ``batch_size > 1``
    prompts are left-padded (built here; the tokenizer's ``padding_side`` is not touched). The
    training mode of every submodule is restored.
    """
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad is None:
        raise ValueError("tokenizer needs a pad_token_id or eos_token_id for generation")
    device = _device(model)
    modes = _save_modes(model)
    saved = _neutralise_generation_configs(model)
    outputs: list[str] = []
    try:
        # 修正：只停在 tokenizer 的 EOS，generation_config 裡其餘的 EOS 被清掉，輸出會越過回合結尾。
        stops = _stop_ids(tokenizer, [original for _, original in saved])
        config = GenerationConfig(
            do_sample=False,
            num_beams=1,
            max_new_tokens=max_new_tokens,
            eos_token_id=stops or None,
            pad_token_id=int(pad),
        )
        model.eval()
        for start in range(0, len(prompts), batch_size):
            encoded = [_encode(tokenizer, p) for p in prompts[start : start + batch_size]]
            width = max(len(ids) for ids in encoded)
            input_ids = torch.full((len(encoded), width), int(pad), dtype=torch.long)
            attention = torch.zeros(len(encoded), width, dtype=torch.long)
            for row, ids in enumerate(encoded):
                if not ids:
                    raise ValueError("cannot generate from an empty prompt")
                input_ids[row, width - len(ids) :] = torch.tensor(ids)
                attention[row, width - len(ids) :] = 1
            generated = model.generate(  # type: ignore[operator]
                input_ids=input_ids.to(device),
                attention_mask=attention.to(device),
                generation_config=config,
            )
            for new_ids in generated[:, width:].tolist():
                kept = list(takewhile(lambda token: token not in stops, new_ids))
                outputs.append(tokenizer.decode(kept, skip_special_tokens=True))
    finally:
        _restore_modes([model], modes)
        for owner, original in saved:
            setattr(owner, "generation_config", original)  # noqa: B010
    return outputs


def _kl_terms(lp: torch.Tensor, lq: torch.Tensor) -> torch.Tensor:
    """Elementwise ``p (log p - log q)`` with the limits ``0 log 0 = 0`` and ``p log(p / 0) = +inf``.

    The naive product is NaN where ``log p = -inf`` (masked / constrained vocab heads).
    """
    zero_p = torch.isneginf(lp)
    terms = lp.exp() * (lp - lq)
    terms = torch.where(torch.isneginf(lq) & ~zero_p, torch.full_like(terms, math.inf), terms)
    return torch.where(zero_p, torch.zeros_like(terms), terms)


@torch.no_grad()
def logit_kl(base_model: nn.Module, model: nn.Module, tokenizer: Any, prompts: Iterable[str]) -> KLResult:
    """Token-weighted mean of ``KL(p_base || p_model)`` over every position of every prompt.

    At position ``t`` both models predict the next token from ``prompt[: t + 1]``;
    ``KL = sum_v p_base(v) (log p_base(v) - log p_model(v))`` is computed in float64. Each prompt is
    run unpadded, so the value does not depend on batching. Identical models give exactly 0.
    Vocabulary entries with ``p_base = 0`` (logit ``-inf``) contribute 0; an entry with ``p_base > 0``
    but ``p_model = 0`` makes the KL ``+inf``.
    """
    per_prompt: list[float] = []
    total, count = 0.0, 0
    modes = _save_modes(base_model, model)
    base_model.eval()
    model.eval()
    try:
        for prompt in prompts:
            ids = _encode(tokenizer, prompt)
            if not ids:
                raise ValueError("cannot compute KL on an empty prompt")
            x = torch.tensor([ids], dtype=torch.long)
            # 修正：先搬到 CPU 才轉 float64（MPS 不支援 float64），並按位置分塊以限制記憶體。
            base_logits = base_model(input_ids=x.to(_device(base_model))).logits[0].cpu()
            logits = model(input_ids=x.to(_device(model))).logits[0].cpu()
            offsets = _position_chunks(len(ids), base_logits.shape[-1])
            kl = 0.0
            for o in offsets:
                lp = torch.log_softmax(base_logits[o : o + offsets.step].double(), -1)
                lq = torch.log_softmax(logits[o : o + offsets.step].double(), -1)
                kl += float(_kl_terms(lp, lq).sum())
            per_prompt.append(kl)
            total += kl
            count += len(ids)
    finally:
        _restore_modes([base_model, model], modes)
    if count == 0:
        raise ValueError("no prompts given")
    return KLResult(mean_kl=total / count, num_tokens=count, per_prompt_kl=tuple(per_prompt))


SMALL_SAMPLE_SIZE = 30  # probes with fewer examples are flagged in the report


def _same_parameters(a: nn.Module, b: nn.Module) -> bool:
    """Same module object, or wrappers (e.g. PEFT) around exactly the same parameter objects."""
    return a is b or {id(p) for p in a.parameters()} == {id(p) for p in b.parameters()}


ALL_TASKS_KEY = "all"  # key of the token-weighted aggregate in RetentionSuite.logit_kl()


class RetentionSuite:
    """A set of :class:`ProbeTask` evaluated with deterministic greedy decoding."""

    def __init__(self, tasks: Sequence[ProbeTask], *, max_new_tokens: int = 32, batch_size: int = 1) -> None:
        names = [t.name for t in tasks]
        if not names:
            raise ValueError("RetentionSuite needs at least one task")
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate probe task names: {names}")
        if ALL_TASKS_KEY in names:
            raise ValueError(f"probe task name {ALL_TASKS_KEY!r} is reserved for the aggregate in logit_kl()")
        self.tasks = list(tasks)
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size

    def evaluate(self, model: nn.Module, tokenizer: Any) -> SuiteResult:
        result = SuiteResult(scores={})
        for task in self.tasks:
            preds = greedy_generate(
                model,
                tokenizer,
                task.prompts,
                max_new_tokens=task.max_new_tokens or self.max_new_tokens,
                batch_size=self.batch_size,
            )
            scores = [float(task.scorer(p, a)) for p, (_, a) in zip(preds, task.examples)]
            result.predictions[task.name] = preds
            result.per_example_scores[task.name] = scores
            result.scores[task.name] = sum(scores) / len(scores)
        return result

    def logit_kl(self, base_model: nn.Module, model: nn.Module, tokenizer: Any) -> dict[str, float]:
        """Per-task mean per-token KL plus ``"all"`` (token-weighted over every probe prompt)."""
        out: dict[str, float] = {}
        total, count = 0.0, 0
        for task in self.tasks:
            res = logit_kl(base_model, model, tokenizer, task.prompts)
            out[task.name] = res.mean_kl
            total += sum(res.per_prompt_kl)
            count += res.num_tokens
        out[ALL_TASKS_KEY] = total / count
        return out

    def report(
        self,
        base_model: nn.Module,
        trained_model: nn.Module,
        tokenizer: Any,
        recovered_model: nn.Module | None = None,
        *,
        with_kl: bool = True,
        drop_tolerance: float = 0.0,
    ) -> RetentionReport:
        """Evaluate all models and build a :class:`RetentionReport`.

        Warns (and stores the text in ``report.warnings``) when a compared model is the base model itself.
        """
        # 修正：基準與訓練後是同一個物件時，KL 必為 0、保留率必為 1，比較沒有意義。
        compared = {"after_training": trained_model, "after_recovery": recovered_model}
        aliased = tuple(
            stage
            for stage, other in compared.items()
            if other is not None and _same_parameters(base_model, other)
        )
        labels = {"after_training": "trained_model", "after_recovery": "recovered_model"}
        notes = [
            f"base_model and {labels[stage]} are the same object / share all parameters: "
            "the comparison is vacuous"
            for stage in aliased
        ]
        for note in notes:
            warnings.warn(note, UserWarning, stacklevel=2)
        base = self.evaluate(base_model, tokenizer)
        trained = self.evaluate(trained_model, tokenizer)
        recovered = self.evaluate(recovered_model, tokenizer) if recovered_model is not None else None
        # 修正：逐題分數在這裡被丟掉，報告只剩平均值，無法做任何檢定。
        per_example = {"base": base.per_example_scores, "after_training": trained.per_example_scores}
        if recovered is not None:
            per_example["after_recovery"] = recovered.per_example_scores
        kl_t = self.logit_kl(base_model, trained_model, tokenizer) if with_kl else None
        kl_r = (
            self.logit_kl(base_model, recovered_model, tokenizer)
            if with_kl and recovered_model is not None
            else None
        )
        return RetentionReport.from_scores(
            base.scores,
            trained.scores,
            None if recovered is None else recovered.scores,
            drop_tolerance=drop_tolerance,
            kl_after_training=kl_t,
            kl_after_recovery=kl_r,
            num_examples={t.name: len(t.examples) for t in self.tasks},
            warnings=notes,
            per_example_scores=per_example,
            cluster_ids={t.name: t.cluster_ids for t in self.tasks if t.cluster_ids is not None},
            aliased_stages=aliased,
        )


@dataclass(frozen=True)
class CapabilityRetention:
    """Retention numbers of one capability. ``None`` marks a quantity that is undefined.

    * ``absolute_drop = base - after_training`` (negative = training improved the capability)
    * ``relative_drop = absolute_drop / base``; ``None`` when ``base == 0``
    * ``retention_ratio = after_training / base``; ``None`` when ``base == 0``
    * ``recovered_retention_ratio = after_recovery / base``; ``None`` when ``base == 0`` or no recovery
    * ``recovery_ratio = (after_recovery - after_training) / absolute_drop``: the fraction of the lost
      score won back (1 = fully recovered, >1 overshoot, <0 recovery made it worse). It is ``None``
      when there was no recovery stage or when there was **no degradation**
      (``absolute_drop <= drop_tolerance``): with nothing lost the ratio has no meaning, and
      reporting 1.0 or 0.0 would bias averages.
    * ``degraded = absolute_drop > drop_tolerance`` compares point estimates and ignores sampling noise
    """

    name: str
    base: float
    after_training: float
    after_recovery: float | None
    absolute_drop: float
    relative_drop: float | None
    retention_ratio: float | None
    recovered_retention_ratio: float | None
    recovery_ratio: float | None
    degraded: bool

    @classmethod
    def compute(
        cls,
        name: str,
        base: float,
        after_training: float,
        after_recovery: float | None = None,
        *,
        drop_tolerance: float = 0.0,
    ) -> CapabilityRetention:
        for label, v in (
            ("base", base),
            ("after_training", after_training),
            ("after_recovery", after_recovery),
        ):
            if v is not None and not math.isfinite(v):
                raise ValueError(f"{name}: {label} score is not finite ({v})")
        if drop_tolerance < 0:
            raise ValueError("drop_tolerance must be >= 0")
        drop = base - after_training
        degraded = drop > drop_tolerance
        has_base = base != 0
        return cls(
            name=name,
            base=base,
            after_training=after_training,
            after_recovery=after_recovery,
            absolute_drop=drop,
            relative_drop=drop / base if has_base else None,
            retention_ratio=after_training / base if has_base else None,
            recovered_retention_ratio=(
                after_recovery / base if has_base and after_recovery is not None else None
            ),
            recovery_ratio=(
                (after_recovery - after_training) / drop if degraded and after_recovery is not None else None
            ),
            degraded=degraded,
        )


def _mean_defined(values: Iterable[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


@dataclass(frozen=True)
class RetentionReport:
    """Comparison ``base -> after_training -> after_recovery`` over all capabilities.

    ``per_example_scores[stage][capability]`` holds the paired scores behind the means (stages ``base``,
    ``after_training``, ``after_recovery``), in probe order; ``None`` when the report was built from means.
    ``aliased_stages`` names the stages whose model shares all its parameters with the base model.
    """

    capabilities: dict[str, CapabilityRetention]
    drop_tolerance: float = 0.0
    kl_after_training: dict[str, float] | None = None
    kl_after_recovery: dict[str, float] | None = None
    num_examples: dict[str, int] | None = None  # probe size per capability (None: unknown)
    warnings: tuple[str, ...] = ()
    per_example_scores: dict[str, dict[str, list[float]]] | None = None
    cluster_ids: dict[str, tuple[str, ...]] | None = None  # only the capabilities that declare clusters
    aliased_stages: tuple[str, ...] = ()

    @classmethod
    def from_scores(
        cls,
        base: Mapping[str, float],
        after_training: Mapping[str, float],
        after_recovery: Mapping[str, float] | None = None,
        *,
        drop_tolerance: float = 0.0,
        kl_after_training: Mapping[str, float] | None = None,
        kl_after_recovery: Mapping[str, float] | None = None,
        num_examples: Mapping[str, int] | None = None,
        warnings: Sequence[str] = (),
        per_example_scores: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
        cluster_ids: Mapping[str, Sequence[str]] | None = None,
        aliased_stages: Sequence[str] = (),
    ) -> RetentionReport:
        keys = set(base)
        # 修正：題數很少時一題之差就會被標成退化，在報告裡標明樣本數。
        small = {n: k for n, k in (num_examples or {}).items() if k < SMALL_SAMPLE_SIZE}
        notes = [*warnings]
        if small:
            notes.append(
                f"small probe sets (fewer than {SMALL_SAMPLE_SIZE} examples), score changes may be noise: "
                + ", ".join(f"{n}: n={k}" for n, k in small.items())
            )
        stages = [("after_training", after_training)]
        if after_recovery is not None:
            stages.append(("after_recovery", after_recovery))
        for label, scores in stages:
            if set(scores) != keys:
                raise ValueError(f"{label} capabilities {sorted(scores)} != base capabilities {sorted(keys)}")
        caps = {
            name: CapabilityRetention.compute(
                name,
                float(base[name]),
                float(after_training[name]),
                None if after_recovery is None else float(after_recovery[name]),
                drop_tolerance=drop_tolerance,
            )
            for name in base
        }
        return cls(
            capabilities=caps,
            drop_tolerance=drop_tolerance,
            kl_after_training=dict(kl_after_training) if kl_after_training is not None else None,
            kl_after_recovery=dict(kl_after_recovery) if kl_after_recovery is not None else None,
            num_examples=dict(num_examples) if num_examples is not None else None,
            warnings=tuple(notes),
            per_example_scores=(
                None
                if per_example_scores is None
                else {
                    stage: {n: [float(v) for v in values] for n, values in scores.items()}
                    for stage, scores in per_example_scores.items()
                }
            ),
            cluster_ids={n: tuple(c) for n, c in cluster_ids.items()} if cluster_ids else None,
            aliased_stages=tuple(aliased_stages),
        )

    def summary(self) -> dict[str, Any]:
        """Unweighted means over capabilities; ratio means use only capabilities where defined."""
        caps = list(self.capabilities.values())
        has_recovery = all(c.after_recovery is not None for c in caps)
        return {
            "num_capabilities": len(caps),
            "num_degraded": sum(c.degraded for c in caps),
            "mean_base": _mean_defined(c.base for c in caps),
            "mean_after_training": _mean_defined(c.after_training for c in caps),
            "mean_after_recovery": _mean_defined(c.after_recovery for c in caps) if has_recovery else None,
            "mean_absolute_drop": _mean_defined(c.absolute_drop for c in caps),
            "mean_retention_ratio": _mean_defined(c.retention_ratio for c in caps),
            "mean_recovery_ratio": _mean_defined(c.recovery_ratio for c in caps),
        }

    def to_dict(self, *, include_per_example: bool = False) -> dict[str, Any]:
        """JSON-able report; ``include_per_example`` adds the paired scores a later audit or gate needs."""
        out: dict[str, Any] = {
            "drop_tolerance": self.drop_tolerance,
            "capabilities": {
                n: {k: v for k, v in vars(c).items() if k != "name"} for n, c in self.capabilities.items()
            },
            "summary": self.summary(),
            "kl_after_training": self.kl_after_training,
            "kl_after_recovery": self.kl_after_recovery,
            "num_examples": self.num_examples,
            "warnings": list(self.warnings),
        }
        if include_per_example:
            out["per_example_scores"] = self.per_example_scores
            out["cluster_ids"] = (
                None if self.cluster_ids is None else {n: list(c) for n, c in self.cluster_ids.items()}
            )
            out["aliased_stages"] = list(self.aliased_stages)
        return out

    def log_to(self, recorder: Any, name: str = "capability_retention", step: int | None = None) -> None:
        """Append this report to an :class:`~research_rl.core.experiment.ExperimentRecorder`."""
        recorder.add_evaluation(name, self.to_dict(), step=step)
