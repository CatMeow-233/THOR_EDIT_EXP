"""Label-leakage audit of a train/eval pair: cue-only baselines, template overlap, residual accuracy.

Exact-text and id de-duplication says little about *generated* tasks: random numbers make every prompt
unique while the template and the label schedule repeat. This module asks two other questions: can the
label be predicted from a part of the input that should not determine it, and how many eval items are
instances of a template already present in train?

Sources
-------
* arXiv:2610.17747v1 (13 Oct 2026), "Auditing Failure Attribution". From the paper: restricted-input
  predictors ``h(r(X))`` that are fitted and chosen on data disjoint from evaluation (Sec. 3.1, App. A),
  exact accuracy ``A(h, r)``, residual accuracy, and ``A(f) - A(h, r) = G - L`` (Sec. 3.3, eq. 3).
* arXiv:2610.21229v1 (15 Oct 2026), "What Should We Remove?". From the paper: the lexical thresholds
  13-gram coverage >= 0.5 or Jaccard >= 0.7 (Sec. 4.2).

Our adaptation (in neither paper): the cue list, the lookup-table predictor, the permutation test with a
max-statistic correction over cues, the flag rule, the masked skeletons and the self-test. 2610.21229
estimates Jaccard with MinHash over unspecified shingles; we compute it exactly on 13-gram sets of
whitespace tokens. Its lexical rule starts with an exact/near-exact match (Tier 1); ours is exact only,
after NFKC, case and whitespace normalization, without its LaTeX-macro normalization.

Assumptions and limits
----------------------
* Under the null, eval labels (or labels of whole ``eval_groups``) are exchangeable given the cues.
* Only the listed cues are tested, one at a time: "not flagged" means "none of these cues predicts the
  label", never "no leak". A flag shows that a shortcut EXISTS, not that a model uses it; to show use,
  change the cue and re-score the same checkpoint.
* A printed serial number is found only at the prompt positions that :func:`default_cues` reads (first
  four and last two integers of the whole prompt); widen ``prompt_ints`` if yours sits elsewhere.
* The lookup needs labels that repeat between train and eval. For free-form answers pass a coarser
  ``answer`` (e.g. the last digit); otherwise the planted-leak self-test raises.
* ``id``, ``position`` and metadata are not visible to a model unless the prompt contains them. They are
  tested because they reveal a label schedule that a printed serial number would expose.

NOT_TESTED: any effect on model quality; cues that act only jointly; paraphrase or semantic overlap.
"""

from __future__ import annotations

import functools
import hashlib
import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

import numpy as np


class AuditItem(Protocol):
    """What the audit reads. Dataset classes with these attributes can be passed directly."""

    @property
    def id(self) -> str: ...
    @property
    def prompt(self) -> str: ...
    @property
    def answer(self) -> str: ...


@dataclass(frozen=True)
class LeakItem:
    """Minimal :class:`AuditItem`, e.g. for rows of a prompt dataset with a solution column."""

    id: str
    prompt: str
    answer: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


Cue = Callable[[Any, int], Hashable]
"""``cue(item, position_in_split) -> value``. ``None`` (cue absent) is an ordinary value."""


class LeakSelfTestError(RuntimeError):
    """The audit missed a planted leak, or flags shuffled labels, on this data: its verdict is void."""


# ---------------------------------------------------------------------------------- skeletons
# Thai/Lao, Myanmar, Khmer, kana, CJK, Hangul: words are written without spaces (or, for Hangul, with
# particles attached), so a neighbouring character of these scripts is not evidence of a longer word.
_UNSPACED = (
    "\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3005-\u3007\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff"
    "\uac00-\ud7af\uf900-\ufaff\U00020000-\U0003ffff"
)
_WORD_CHAR = rf"[^\W{_UNSPACED}]"
_ONE_NUMBER = (
    rf"(?:(?<!{_WORD_CHAR})(?<![)\].])-)?"  # a sign, not a binary minus
    rf"(?:\d+(?:\.\d+)?|(?<!{_WORD_CHAR})(?<![)\].])\.\d+)"
)
_NUMBER = re.compile(rf"{_ONE_NUMBER}(?:,{_ONE_NUMBER})*")


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def _whole_word(name: str) -> str:
    """Pattern for ``name`` that is not part of a longer word, on sides where a word boundary exists."""
    left = rf"(?<!{_WORD_CHAR})" if re.match(_WORD_CHAR, name[0]) else ""
    right = rf"(?!{_WORD_CHAR})" if re.match(_WORD_CHAR, name[-1]) else ""
    return f"{left}{re.escape(name)}{right}"


def skeleton(text: str, *, entities: Iterable[str] = ()) -> str:
    """Template of ``text``: NFKC, lowercase, collapsed whitespace, every number replaced by ``<num>``.

    Digits inside identifiers are masked too (``r1`` and ``r2`` coincide). A minus sign belongs to the
    number only when it cannot be a binary operator. Numbers joined by commas without spaces become ONE
    ``<num>``: ``12,345`` may be one number or two, and the template must not depend on which digits were
    drawn. ``[1,2]`` and ``[1,2,3]`` therefore coincide. Spelled-out numbers are not masked.

    Occurrences of ``entities`` (declared filler names, case-insensitive) become ``<ent>``: whole words in
    scripts that separate words by spaces, plain substrings in Chinese, Japanese, Korean, Thai, ...
    """
    out = _normalize(text)
    names = sorted({_normalize(e) for e in entities} - {""}, key=lambda name: (-len(name), name))
    if names:
        out = re.sub("|".join(map(_whole_word, names)), "<ent>", out)
    return _NUMBER.sub("<num>", out)


def skeleton_ids(texts: Iterable[str], *, entities: Iterable[str] = ()) -> list[str]:
    """One short id per text, equal iff the skeletons are equal (up to a 64-bit hash collision).

    The ids do not depend on the split or call, so they can be stored as item cluster ids for
    cluster-robust statistics and passed to :func:`group_disjoint_split`.
    """
    names = list(entities)
    return [hashlib.sha256(skeleton(t, entities=names).encode()).hexdigest()[:16] for t in texts]


@dataclass(frozen=True)
class TemplateOverlap:
    """Overlap of eval prompts with train prompts. Descriptive: nothing here is a pass/fail verdict."""

    n_eval: int
    n_eval_skeletons: int
    exact_text_share: float
    """Share of eval items whose normalized text is in train (what the older guards check)."""
    skeleton_item_share: float
    """Share of eval items whose skeleton is in train."""
    skeleton_share: float
    """Share of distinct eval skeletons that are in train."""
    seen: np.ndarray = field(repr=False, compare=False)
    """Boolean per eval item: skeleton occurs in train."""

    @property
    def split_kind(self) -> str:
        """Name to report the split under."""
        if not self.seen.any():
            return "held-out-template"
        return "in-template" if self.seen.all() else "mixed"

    def accuracy_split(self, correct: Sequence[float] | np.ndarray) -> dict[str, float | int | None]:
        """Model accuracy on seen- and unseen-skeleton items (``None`` where there is no such item)."""
        hit = _as_bool(correct, "correct")
        if hit.shape != self.seen.shape:
            raise ValueError(f"{hit.size} outcomes for {self.seen.size} eval items")
        out: dict[str, float | int | None] = {}
        for name, mask in (("seen", self.seen), ("unseen", ~self.seen)):
            out[f"n_{name}"] = int(mask.sum())
            out[f"accuracy_{name}"] = float(hit[mask].mean()) if mask.any() else None
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"split_kind": self.split_kind} | {k: v for k, v in vars(self).items() if k != "seen"}


def template_overlap(
    train_prompts: Sequence[str], eval_prompts: Sequence[str], *, entities: Iterable[str] = ()
) -> TemplateOverlap:
    """Exact-text and masked-skeleton overlap of ``eval_prompts`` with ``train_prompts``.

    Do not delete items on this evidence alone: a shared template is not a copied problem. Use it to
    name the split and to build a group-disjoint one.
    """
    if not len(train_prompts) or not len(eval_prompts):
        raise ValueError("train_prompts and eval_prompts must be non-empty")
    names = list(entities)
    train_text = {_normalize(p) for p in train_prompts}
    train_skel = {skeleton(p, entities=names) for p in train_prompts}
    eval_skel = [skeleton(p, entities=names) for p in eval_prompts]
    seen = np.array([s in train_skel for s in eval_skel])
    distinct = set(eval_skel)
    return TemplateOverlap(
        n_eval=len(eval_skel),
        n_eval_skeletons=len(distinct),
        exact_text_share=sum(_normalize(p) in train_text for p in eval_prompts) / len(eval_skel),
        skeleton_item_share=float(seen.mean()),
        skeleton_share=len(distinct & train_skel) / len(distinct),
        seen=seen,
    )


def lexical_overlap(
    train_prompts: Sequence[str],
    eval_prompts: Sequence[str],
    *,
    n: int = 13,
    containment: float = 0.5,
    jaccard: float = 0.7,
) -> list[bool | None]:
    """Per eval prompt: does the lexical rule of 2610.21229 match it to some train prompt?

    True if the normalized text is in train, or n-gram coverage or Jaccard with one train prompt reaches
    its threshold. ``None`` = no exact match and n-grams undefined (fewer than ``n`` whitespace tokens,
    hence also most text in scripts without spaces), which is not the same as "no match". Informational
    only. The thresholds were set for long math problems and barely react to short templated prompts, so a
    low rate is not evidence against template reuse; see :func:`template_overlap`.
    """

    def grams(text: str) -> set[tuple[str, ...]]:
        tokens = _normalize(text).split()
        return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}

    if n < 1:
        raise ValueError("n must be >= 1")
    train = [grams(p) for p in train_prompts]
    index: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for doc, doc_grams in enumerate(train):
        for gram in doc_grams:
            index[gram].append(doc)
    train_text = {_normalize(p) for p in train_prompts}
    out: list[bool | None] = []
    for prompt in eval_prompts:
        if _normalize(prompt) in train_text:
            out.append(True)
            continue
        own = grams(prompt)
        shared = Counter(doc for gram in own for doc in index.get(gram, ()))
        out.append(
            any(
                common / len(own) >= containment or common / (len(own) + len(train[doc]) - common) >= jaccard
                for doc, common in shared.items()
            )
            if own
            else None
        )
    return out


def _encode(values: Iterable[Hashable]) -> np.ndarray:
    """Equal values -> equal integer codes, numbered by first appearance."""
    table: dict[Hashable, int] = {}
    return np.array([table.setdefault(v, len(table)) for v in values], dtype=np.int64)


def group_disjoint_split(
    groups: Sequence[Hashable], *, eval_fraction: float, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """``(train_idx, eval_idx)`` such that no group (e.g. skeleton id) is on both sides.

    Groups are visited in random order and go to eval while they fit into ``eval_fraction * n`` items; if
    none fits, the smallest group does. The realised fraction can therefore be off target, and groups
    larger than the target never reach eval: check the sizes and the label counts of the result.
    """
    if not 0.0 < eval_fraction < 1.0:
        raise ValueError(f"eval_fraction must be in (0, 1), got {eval_fraction}")
    codes = _encode(groups)
    sizes = np.bincount(codes)
    if sizes.size < 2:
        raise ValueError("a group-disjoint split needs at least two groups")
    target = eval_fraction * len(codes)
    chosen: list[int] = []
    filled = 0
    for g in np.random.default_rng(seed).permutation(sizes.size):
        if filled + sizes[g] <= target:
            chosen.append(int(g))
            filled += int(sizes[g])
    if not chosen:
        chosen = [int(np.argmin(sizes))]
    in_eval = np.isin(codes, chosen)
    return np.flatnonzero(~in_eval), np.flatnonzero(in_eval)


# ---------------------------------------------------------------------------------- cues
def _first_line(text: str) -> str:
    return text.strip().split("\n", 1)[0]


def _last_line(text: str) -> str:
    return text.strip().rsplit("\n", 1)[-1]


def _token(text: str, n: int) -> str | None:
    tokens = text.split()
    return tokens[n] if tokens else None


def _nth_int_modulo(read: Callable[[Any, int], Sequence[int]], n: int, m: int) -> Cue:
    def cue(item: Any, position: int) -> Hashable:
        found = read(item, position)
        return found[n] % m if -len(found) <= n < len(found) else None

    return cue


def _metadata_cue(name: str) -> Cue:
    def cue(item: Any, position: int) -> Hashable:
        return repr(item.metadata.get(name))

    return cue


def default_cues(
    *,
    moduli: Iterable[int] = range(2, 17),
    prompt_ints: Iterable[int] = (0, 1, 2, 3, -1, -2),
    metadata_fields: Iterable[str] = (),
    entities: Iterable[str] = (),
) -> dict[str, Cue]:
    """The default cue family, name -> cue.

    * ``<source>%m`` for every modulus ``m``, with source ``prompt_int<k>`` (the k-th digit run of the
      WHOLE prompt, for k in ``prompt_ints``: by default the first four and, counted from the end, the
      last two), ``id_int-1`` / ``id_int-2`` (last two of the id) and ``position`` (index within the
      split). A serial number after more than three other integers and before more than one other is NOT
      covered; add its index to ``prompt_ints``. Operands are integers too: if a flagged one carries the
      task itself, declare it legitimate;
    * ``id_skeleton``; ``chars``, ``chars//10``, ``words``, ``lines`` (length); ``first_char``,
      ``last_char``, ``first_token``, ``last_token`` (words and tokens are split at whitespace);
    * ``skeleton``, ``first_line``, ``last_line`` (all masked with :func:`skeleton`);
    * ``metadata:<name>`` for the given ``metadata_fields`` only, because metadata often holds the
      generator's own answer variables.

    "Always answer option k" needs no cue of its own: it is the constant baseline.
    """
    names = list(entities)

    @functools.cache  # per call of default_cues, so it is freed together with the cues
    def integers(text: str) -> tuple[int, ...]:
        return tuple(int(run) for run in re.findall(r"\d+", text))

    sources: dict[str, tuple[Callable[[Any, int], Sequence[int]], int]] = {
        **{f"prompt_int{k}": (lambda item, position: integers(item.prompt), k) for k in prompt_ints},
        "id_int-1": (lambda item, position: integers(item.id), -1),
        "id_int-2": (lambda item, position: integers(item.id), -2),
        "position": (lambda item, position: (position,), 0),
    }
    cues: dict[str, Cue] = {
        f"{name}%{m}": _nth_int_modulo(read, k, m)
        for m in sorted(set(moduli))
        for name, (read, k) in sources.items()
    }
    cues |= {
        "id_skeleton": lambda item, position: skeleton(item.id),
        "chars": lambda item, position: len(item.prompt),
        "chars//10": lambda item, position: len(item.prompt) // 10,
        "words": lambda item, position: len(item.prompt.split()),
        "lines": lambda item, position: item.prompt.count("\n"),
        "first_char": lambda item, position: item.prompt.strip()[:1],
        "last_char": lambda item, position: item.prompt.strip()[-1:],
        "first_token": lambda item, position: _token(item.prompt, 0),
        "last_token": lambda item, position: _token(item.prompt, -1),
        "skeleton": lambda item, position: skeleton(item.prompt, entities=names),
        "first_line": lambda item, position: skeleton(_first_line(item.prompt), entities=names),
        "last_line": lambda item, position: skeleton(_last_line(item.prompt), entities=names),
    }
    return cues | {f"metadata:{name}": _metadata_cue(name) for name in metadata_fields}


# ---------------------------------------------------------------------------------- cue-only baselines
def _as_bool(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1 or not arr.size or not np.isin(arr, (0, 1)).all():
        raise ValueError(f"{name} must be a non-empty 1-D sequence of 0/1 outcomes")
    return arr.astype(bool)


def _lookup_predict(x: np.ndarray, y: np.ndarray, x_new: np.ndarray, n_labels: int) -> np.ndarray:
    """Majority label of ``y`` per value of ``x``; unseen value -> overall majority; tie -> lowest code."""
    table = np.full(max(x.max(), x_new.max()) + 1, np.bincount(y).argmax())
    pair, count = np.unique(x * n_labels + y, return_counts=True)
    value, label = np.divmod(pair, n_labels)
    order = np.lexsort((label, -count, value))
    value, first = np.unique(value[order], return_index=True)
    table[value] = label[order][first]
    return table[x_new]


@dataclass(frozen=True)
class CueResult:
    """One cue-only predictor, fitted on train labels and scored once on eval."""

    name: str
    accuracy: float
    train_cv_accuracy: float
    p_value: float
    """Permutation p of this cue alone. Not corrected for the search over cues."""
    p_adjusted: float
    """Max-statistic permutation p over all cues, times ``family_size``."""
    predictive: bool
    """The flag rule holds: ``p_adjusted <= alpha`` and at least ``min_excess`` above the constant."""
    flagged: bool
    """Predictive and not declared legitimate."""
    legitimate: str | None
    """Written reason if the cue was declared legitimate; it is then reported but never flagged."""
    correct: np.ndarray = field(repr=False, compare=False)
    """Boolean per eval item, input to :func:`residual_accuracy`."""

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in vars(self).items() if k != "correct"}


@dataclass(frozen=True)
class CueAudit:
    """All cue-only baselines of one train/eval pair."""

    cues: tuple[CueResult, ...]
    constant_accuracy: float
    """Eval accuracy of always answering the train majority label."""
    critical_accuracy: float
    """Smallest accuracy that would have been flagged. Above 1: no verdict; far above chance: low power."""
    best_cue: str
    """Best cue that is not declared legitimate, chosen by grouped K-fold accuracy on TRAIN."""
    n_train: int
    n_eval: int
    alpha: float
    min_excess: float
    n_permutations: int
    family_size: int
    seed: int

    def __getitem__(self, name: str) -> CueResult:
        for cue in self.cues:
            if cue.name == name:
                return cue
        raise KeyError(name)

    @property
    def flagged(self) -> tuple[CueResult, ...]:
        """Flagged cues, most accurate first."""
        return tuple(sorted((c for c in self.cues if c.flagged), key=lambda c: -c.accuracy))

    @property
    def statement(self) -> str:
        declared = [c for c in self.cues if c.legitimate is not None]
        listed = f"{len(self.cues) - len(declared)} listed cues"
        if declared:
            listed += " not declared legitimate"
        if self.critical_accuracy > 1:
            text = (
                f"No verdict: no accuracy on these {self.n_eval} eval items could have been flagged "
                f"(constant baseline {self.constant_accuracy:.3f})."
            )
        elif self.flagged:
            top = self.flagged[0]
            text = (
                f"{len(self.flagged)} of {listed} predict the label (most accurate: "
                f"{top.name}, {top.accuracy:.3f} vs constant {self.constant_accuracy:.3f}). A shortcut "
                "exists; this does not show that a model uses it."
            )
        else:
            text = (
                f"None of the {listed} predicts the label with accuracy >= "
                f"{self.critical_accuracy:.3f}. This does not show that there is no leak."
            )
        exempt = [f"{c.name} ({c.accuracy:.3f}, reason: {c.legitimate})" for c in declared if c.predictive]
        return f"{text} Declared legitimate and predictive: {'; '.join(exempt)}." if exempt else text

    def to_dict(self) -> dict[str, Any]:
        return {
            "statement": self.statement,
            "flagged": [c.name for c in self.flagged],
            **vars(self),
            "cues": [c.to_dict() for c in self.cues],
        }


@dataclass(frozen=True)
class _Coded:
    """A train/eval pair reduced to integer codes; the self-test swaps labels in and out of it."""

    names: tuple[str, ...]
    x_train: tuple[np.ndarray, ...]
    x_eval: tuple[np.ndarray, ...]
    y_train: np.ndarray
    y_eval: np.ndarray
    n_labels: int
    train_groups: np.ndarray
    eval_groups: np.ndarray


def _code_pair(
    train: Sequence[AuditItem],
    eval_items: Sequence[AuditItem],
    cues: Mapping[str, Cue],
    train_groups: Sequence[Hashable] | None,
    eval_groups: Sequence[Hashable] | None,
) -> _Coded:
    if not train or not eval_items or not cues:
        raise ValueError("train, eval_items and cues must be non-empty")
    if not all(isinstance(item.prompt, str) for item in (*train, *eval_items)):
        raise TypeError("prompts must be strings; flatten conversational prompts first")
    if train_groups is not None and len(train_groups) != len(train):
        raise ValueError("train_groups must have one entry per train item")
    if eval_groups is not None and len(eval_groups) != len(eval_items):
        raise ValueError("eval_groups must have one entry per eval item")
    coded = [
        _encode([cue(x, i) for split in (train, eval_items) for i, x in enumerate(split)])
        for cue in cues.values()
    ]
    # Codes follow the sorted label names, so that ties do not depend on label frequencies or item order.
    label_code = {a: i for i, a in enumerate(sorted({str(x.answer) for x in (*train, *eval_items)}))}
    y_eval = np.array([label_code[str(x.answer)] for x in eval_items])
    groups = _encode(eval_groups if eval_groups is not None else range(len(eval_items)))
    first_label = y_eval[np.unique(groups, return_index=True)[1]]
    if (first_label[groups] != y_eval).any():
        raise ValueError(
            "eval_groups must have one label per group (whole groups are permuted). If labels vary "
            "within groups and are exchangeable across items, pass eval_groups=None."
        )
    return _Coded(
        names=tuple(cues),
        x_train=tuple(c[: len(train)] for c in coded),
        x_eval=tuple(c[len(train) :] for c in coded),
        y_train=np.array([label_code[str(x.answer)] for x in train]),
        y_eval=y_eval,
        n_labels=len(label_code),
        train_groups=_encode(train_groups if train_groups is not None else range(len(train))),
        eval_groups=groups,
    )


def _shuffled_labels(y: np.ndarray, groups: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """``(n, len(y))`` label vectors in which the labels of whole groups are randomly reassigned."""
    group_labels = y[np.unique(groups, return_index=True)[1]]
    return rng.permuted(np.broadcast_to(group_labels, (n, group_labels.size)), axis=1)[:, groups]


def _train_cv_hits(data: _Coded, folds: int, rng: np.random.Generator) -> np.ndarray:
    """Out-of-fold hits per cue on train, with whole train groups held out."""
    n_groups = int(data.train_groups.max()) + 1
    k = min(folds, n_groups)
    if k < 2:
        raise ValueError("choosing the best cue needs folds >= 2 and at least two train groups")
    fold = (rng.permutation(n_groups) % k)[data.train_groups]
    hits = np.zeros(len(data.names), dtype=np.int64)
    for f in range(k):
        out = fold == f
        for c, x in enumerate(data.x_train):
            pred = _lookup_predict(x[~out], data.y_train[~out], x[out], data.n_labels)
            hits[c] += int((pred == data.y_train[out]).sum())
    return hits


def _max_stat_test(
    data: _Coded, n_permutations: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(correct[cue, item], n_exceed[cue], null_max_hits[permutation])`` with fixed predictions."""
    pred = np.stack(
        [_lookup_predict(a, data.y_train, b, data.n_labels) for a, b in zip(data.x_train, data.x_eval)]
    )
    correct = pred == data.y_eval
    observed = correct.sum(1)
    small = np.min_scalar_type(data.n_labels)  # only to make the comparisons below cheap
    pred, y_eval = pred.astype(small), data.y_eval.astype(small)
    exceed = np.zeros(len(pred), dtype=np.int64)
    null_max = []
    block = max(1, 4_000_000 // data.y_eval.size)
    for start in range(0, n_permutations, block):
        y = _shuffled_labels(y_eval, data.eval_groups, min(block, n_permutations - start), rng)
        hits = np.stack([np.count_nonzero(y == row, axis=1) for row in pred])  # (cue, permutation)
        exceed += (hits >= observed[:, None]).sum(1)
        null_max.append(hits.max(0))
    return correct, exceed, np.concatenate(null_max)


def _adjusted_p(hits: np.ndarray, null_max: np.ndarray, family_size: int) -> np.ndarray:
    """``family_size * (1 + #{null max >= hits}) / (R + 1)``, capped at 1."""
    exceed = (null_max[None, :] >= hits[:, None]).sum(1)
    return np.minimum(1.0, family_size * (1 + exceed) / (null_max.size + 1))


def _is_flagged(
    hits: np.ndarray, p_adjusted: np.ndarray, constant_hits: int, n: int, alpha: float, min_excess: float
) -> np.ndarray:
    return (p_adjusted <= alpha) & ((hits - constant_hits) / n >= min_excess)


def _constant_hits(data: _Coded) -> int:
    return int((data.y_eval == np.bincount(data.y_train).argmax()).sum())


def _run_cues(
    data: _Coded,
    *,
    legitimate: Mapping[str, str],
    alpha: float,
    min_excess: float,
    n_permutations: int,
    folds: int,
    family_size: int,
    seed: int,
) -> CueAudit:
    if not 0.0 < alpha < 1.0 or family_size < 1:
        raise ValueError("need 0 < alpha < 1 and family_size >= 1")
    if family_size / (n_permutations + 1) > alpha:
        raise ValueError(
            f"{n_permutations} permutations can never reach p <= {alpha} for family_size={family_size}"
        )
    for name, reason in legitimate.items():
        if name not in data.names:
            raise ValueError(f"legitimate cue {name!r} is not in the cue family")
        if not reason.strip():
            raise ValueError(f"legitimate cue {name!r} needs a written reason")
    candidates = [c for c, name in enumerate(data.names) if name not in legitimate]
    if not candidates:
        raise ValueError("every cue is declared legitimate; nothing is left to audit")
    n, constant = data.y_eval.size, _constant_hits(data)
    if (n - constant) / n < min_excess:
        raise ValueError(
            f"no verdict possible: the constant baseline scores {constant / n:.3f} on eval, so not even a "
            f"perfect cue is min_excess={min_excess} better. Rebalance the eval labels or lower min_excess."
        )
    rng = np.random.default_rng(seed)
    cv_hits = _train_cv_hits(data, folds, rng)
    # Ties go to the cue with fewer values, then to the earlier one.
    best = min(candidates, key=lambda c: (-cv_hits[c], np.unique(data.x_train[c]).size, c))

    correct, exceed, null_max = _max_stat_test(data, n_permutations, rng)
    hits = correct.sum(1)
    p_adjusted = _adjusted_p(hits, null_max, family_size)
    predictive = _is_flagged(hits, p_adjusted, constant, n, alpha, min_excess)
    levels = np.arange(n + 2)
    critical = levels[
        (levels > n)
        | _is_flagged(levels, _adjusted_p(levels, null_max, family_size), constant, n, alpha, min_excess)
    ][0]
    return CueAudit(
        cues=tuple(
            CueResult(
                name=name,
                accuracy=float(hits[c] / n),
                train_cv_accuracy=float(cv_hits[c] / data.y_train.size),
                p_value=float((1 + exceed[c]) / (n_permutations + 1)),
                p_adjusted=float(p_adjusted[c]),
                predictive=bool(predictive[c]),
                flagged=bool(predictive[c]) and name not in legitimate,
                legitimate=legitimate.get(name),
                correct=correct[c],
            )
            for c, name in enumerate(data.names)
        ),
        constant_accuracy=constant / n,
        critical_accuracy=float(critical / n),
        best_cue=data.names[best],
        n_train=data.y_train.size,
        n_eval=n,
        alpha=alpha,
        min_excess=min_excess,
        n_permutations=n_permutations,
        family_size=family_size,
        seed=seed,
    )


def cue_baselines(
    train: Sequence[AuditItem],
    eval_items: Sequence[AuditItem],
    cues: Mapping[str, Cue] | None = None,
    *,
    legitimate: Mapping[str, str] | None = None,
    train_groups: Sequence[Hashable] | None = None,
    eval_groups: Sequence[Hashable] | None = None,
    alpha: float = 0.01,
    min_excess: float = 0.05,
    n_permutations: int = 999,
    folds: int = 5,
    family_size: int = 1,
    seed: int = 0,
) -> CueAudit:
    """Score one lookup-table predictor per cue on eval and test them all jointly.

    A predictor maps a cue value to its majority train label (unseen value -> train majority). Eval labels
    are permuted with the predictions held fixed; each cue's accuracy is compared with the null
    distribution of the *maximum* accuracy over all cues, which controls the chance of any false flag at
    ``alpha`` however correlated the cues are. A cue is flagged when that p is ``<= alpha`` and it beats
    the constant predictor by at least ``min_excess``. The test is one-sided. Raises ``ValueError`` if the
    constant predictor is so accurate that no cue can beat it by ``min_excess``.

    Args:
        cues: Cue family, default :func:`default_cues`.
        legitimate: Cue name -> written reason. Such cues stay in the report and in the correction.
        train_groups: Items that must stay together in the train K-fold that picks ``best_cue``.
        eval_groups: Items sharing one label by construction (e.g. paraphrases); permuted as a block.
        family_size: Number of train/eval pairs audited together (Bonferroni factor).
    """
    data = _code_pair(train, eval_items, default_cues() if cues is None else cues, train_groups, eval_groups)
    return _run_cues(
        data,
        legitimate=legitimate or {},
        alpha=alpha,
        min_excess=min_excess,
        n_permutations=n_permutations,
        folds=folds,
        family_size=family_size,
        seed=seed,
    )


# ---------------------------------------------------------------------------------- residual accuracy
@dataclass(frozen=True)
class ResidualAccuracy:
    """Model accuracy where a cue-only predictor fails (2610.17747, Sec. 3.3). Counts are of items."""

    n: int
    n_residual: int
    """Items the cue gets wrong."""
    gains: int
    """Only the model is right; ``G = gains / n``."""
    losses: int
    """Only the cue is right; ``L = losses / n``."""
    model_accuracy: float
    cue_accuracy: float

    @property
    def residual_accuracy(self) -> float | None:
        """``gains / n_residual``; ``None`` if the cue is perfect."""
        return self.gains / self.n_residual if self.n_residual else None

    @property
    def statement(self) -> str:
        if self.residual_accuracy is None:
            return "The cue is right on every item: this dataset cannot separate reasoning from the cue."
        return (
            f"Residual accuracy {self.residual_accuracy:.3f} on {self.n_residual} of {self.n} items; "
            f"G={self.gains / self.n:.3f}, L={self.losses / self.n:.3f}, "
            f"model - cue = {(self.gains - self.losses) / self.n:+.3f}."
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "statement": self.statement,
            "n": self.n,
            "n_residual": self.n_residual,
            "residual_accuracy": self.residual_accuracy,
            "gain": self.gains / self.n,
            "loss": self.losses / self.n,
            "model_accuracy": self.model_accuracy,
            "cue_accuracy": self.cue_accuracy,
        }


def residual_accuracy(
    model_correct: Sequence[float] | np.ndarray, cue_correct: Sequence[float] | np.ndarray
) -> ResidualAccuracy:
    """Compare per-item outcomes of a model with those of a cue-only predictor on the same eval items.

    ``model_accuracy - cue_accuracy = G - L`` (eq. 3). Always read ``G`` and ``L`` together with the
    residual accuracy: the paper has a model at 60.0% on the cue's misses that trails the cue by 7.1
    points overall. Use ``audit[audit.best_cue].correct`` as ``cue_correct``.
    """
    model, cue = _as_bool(model_correct, "model_correct"), _as_bool(cue_correct, "cue_correct")
    if model.shape != cue.shape:
        raise ValueError(f"{model.size} model outcomes for {cue.size} cue outcomes")
    return ResidualAccuracy(
        n=model.size,
        n_residual=int((~cue).sum()),
        gains=int((model & ~cue).sum()),
        losses=int((~model & cue).sum()),
        model_accuracy=float(model.mean()),
        cue_accuracy=float(cue.mean()),
    )


# ---------------------------------------------------------------------------------- whole audit
_PLANTED = "planted_token"
_NULL_RUNS = 20


def _max_null_flags(alpha: float) -> int:
    """Smallest k with ``P(Binomial(20, alpha) > k) < 1e-4``; 3 at alpha = 0.01."""
    tail = 1.0
    for k in range(_NULL_RUNS + 1):
        tail -= math.comb(_NULL_RUNS, k) * alpha**k * (1 - alpha) ** (_NULL_RUNS - k)
        if tail < 1e-4:
            return k
    return _NULL_RUNS


@dataclass(frozen=True)
class SelfTest:
    """Controls run on the audited data itself; :func:`audit_dataset` raises if either fails."""

    planted_accuracy: float
    planted_p_adjusted: float
    null_runs: int
    null_flagged_runs: int
    """Runs with shuffled labels in which at least one cue was flagged (expected rate <= alpha)."""

    def to_dict(self) -> dict[str, float | int]:
        return dict(vars(self))


def _self_test(data: _Coded, settings: dict[str, Any]) -> SelfTest:
    planted_data = replace(
        data,
        names=(_PLANTED, *data.names),
        x_train=(data.y_train, *data.x_train),
        x_eval=(data.y_eval, *data.x_eval),
    )
    planted = _run_cues(planted_data, **settings)[_PLANTED]
    if not planted.flagged:
        cause = (
            "Some eval labels do not occur in train; pass a coarser answer."
            if planted.accuracy < 1
            else "There are too few eval items (or eval_groups), or one label dominates them."
        )
        raise LeakSelfTestError(
            f"a planted label token was not flagged (accuracy {planted.accuracy:.3f}, adjusted p "
            f"{planted.p_adjusted:.3g}). {cause}"
        )

    rng = np.random.default_rng([settings["seed"], 1])
    alpha, min_excess = settings["alpha"], settings["min_excess"]
    n_flagged = 0
    for _ in range(_NULL_RUNS):
        shuffled = replace(
            data,
            y_train=rng.permutation(data.y_train),
            y_eval=_shuffled_labels(data.y_eval, data.eval_groups, 1, rng)[0],
        )
        correct, _, null_max = _max_stat_test(shuffled, settings["n_permutations"], rng)
        hits = correct.sum(1)
        p = _adjusted_p(hits, null_max, settings["family_size"])
        n_flagged += bool(
            _is_flagged(hits, p, _constant_hits(shuffled), data.y_eval.size, alpha, min_excess).any()
        )
    if n_flagged > _max_null_flags(alpha):
        raise LeakSelfTestError(f"{n_flagged} of {_NULL_RUNS} label shuffles were flagged at alpha={alpha}")
    return SelfTest(planted.accuracy, planted.p_adjusted, _NULL_RUNS, n_flagged)


@dataclass(frozen=True)
class LeakageReport:
    """Result of :func:`audit_dataset`. There is deliberately no ``passed`` field: see ``statement``."""

    cues: CueAudit
    templates: TemplateOverlap
    self_test: SelfTest

    @property
    def flagged(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.cues.flagged)

    @property
    def statement(self) -> str:
        text = (
            f"{self.cues.statement} Split kind: {self.templates.split_kind} "
            f"({self.templates.skeleton_item_share:.1%} of eval items use a train template)."
        )
        if self.templates.exact_text_share > 0:
            text += f" CONTAMINATED: {self.templates.exact_text_share:.1%} of eval prompts occur verbatim in train."
        return text

    def to_dict(self) -> dict[str, Any]:
        return {
            "statement": self.statement,
            "flagged": list(self.flagged),
            "cues": self.cues.to_dict(),
            "templates": self.templates.to_dict(),
            "self_test": self.self_test.to_dict(),
        }


def audit_dataset(
    train: Sequence[AuditItem],
    eval_items: Sequence[AuditItem],
    cues: Mapping[str, Cue] | None = None,
    *,
    entities: Iterable[str] = (),
    legitimate: Mapping[str, str] | None = None,
    train_groups: Sequence[Hashable] | None = None,
    eval_groups: Sequence[Hashable] | None = None,
    alpha: float = 0.01,
    min_excess: float = 0.05,
    n_permutations: int = 999,
    folds: int = 5,
    family_size: int = 1,
    seed: int = 0,
) -> LeakageReport:
    """:func:`cue_baselines` plus :func:`template_overlap`, guarded by a self-test on the same data.

    Positive control: one more cue, which reads a label-coding token, is tested together with the family
    and must be flagged. This checks labels, sample size and test, not whether ``cues`` cover your leak.
    Negative control: labels are shuffled 20 times and at most 3 runs may flag anything (at alpha = 0.01; a
    correct test exceeds that with probability < 1e-4). Either failure raises :class:`LeakSelfTestError`.
    ``entities`` are masked in the default cues and in the template overlap.
    """
    names = list(entities)
    family = dict(default_cues(entities=names) if cues is None else cues)
    if _PLANTED in family:
        raise ValueError(f"cue name {_PLANTED!r} is reserved for the self-test")
    settings: dict[str, Any] = {
        "legitimate": legitimate or {},
        "alpha": alpha,
        "min_excess": min_excess,
        "n_permutations": n_permutations,
        "folds": folds,
        "family_size": family_size,
        "seed": seed,
    }
    data = _code_pair(train, eval_items, family, train_groups, eval_groups)
    result = _run_cues(data, **settings)
    return LeakageReport(
        cues=result,
        templates=template_overlap([x.prompt for x in train], [x.prompt for x in eval_items], entities=names),
        self_test=_self_test(data, settings),
    )


__all__ = [
    "AuditItem",
    "Cue",
    "CueAudit",
    "CueResult",
    "LeakItem",
    "LeakSelfTestError",
    "LeakageReport",
    "ResidualAccuracy",
    "SelfTest",
    "TemplateOverlap",
    "audit_dataset",
    "cue_baselines",
    "default_cues",
    "group_disjoint_split",
    "lexical_overlap",
    "residual_accuracy",
    "skeleton",
    "skeleton_ids",
    "template_overlap",
]
