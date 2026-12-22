"""Selection ledger, never-selected audit split and winner's-curse references for keep-if-better loops.

A loop that proposes edits, scores them on a small set and keeps what scores better reports progress on
the very numbers it selected on. This module records every look at such a set, keeps a separate audit
split away from the decisions, and reports the selection-set gain only next to the audit gain.

Sources
-------
* arXiv 2610.09239v1 (2026-10-07, Hu & Tang, "The Winner's Curse in LLM Self-Improvement Loops"). Paper:
  overstatement = selection-set gain - held-out gain; an audit set scored only for the start and the final
  incumbent (Section 6, Table 7: bias removed, but RMSE still about 6 points with 64 items); the best-of-K
  overstatement ``(1 - h_w^2) sigma_w kappa_K`` (eq. 2) with ``v_cc`` and ``s^2`` from item vectors
  (Sections 3, 5.1); an accepted single candidate of true effect ``-e`` overstates by 1.53e (Section 3.1).
* arXiv 2612.35155v1 (2026-12-21, Darzi & Demir, "The Winner's Curse in Recursive Self-Improvement").
  Paper: the cross-fitted score of eq. 2 with independent random tie breaking.
* OURS: the ledger (hash-chained JSONL shared by runs, id / group / content disjointness, the rule that a
  held-out look ends a loop's selection), clustered standard errors, the interval of the overstatement,
  and the general formula ``e phi(a) / (1 - Phi(a))`` for one accepted candidate.

Counter-evidence: neither paper supports using this to IMPROVE a loop. 2610.09239 found that its tested
acceptance rules, select-then-confirm included, did not beat greedy over whole runs, so there is no
acceptance gate here. arXiv 2612.20287v1 (tabular ML, 100 proposals per loop) found 88% of the summed
validation gain real with 200 rows and nearly all of it with 2000, although about 70% of the kept edits did
not improve the model beyond its threshold: the overstatement is not always large.

Assumptions and limits: the ledger sees only what is passed to it; it cannot detect a score that was
computed and not recorded, or a person acting on an audit number. A refused call that carried scores of a
registered held-out split does leave a record. Item and group ids must be unique within a file.
The hash chain reveals edits and deletions inside the file but not a cut-off tail: store ``head`` with the
results. POSIX only (``flock``; not reliable on some network file systems).

NOT_TESTED: any effect on model quality; the references on reused selection sets, where they do not hold.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
from collections import ChainMap, Counter
from collections.abc import Hashable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np

from research_rl.evaluation.inference import CrossedResult, InferenceRow, ItemOutcomes, crossed_paired_test
from research_rl.evaluation.leakage import group_disjoint_split

Role = Literal["select", "audit", "test"]
Decision = Literal["incumbent", "accept", "reject"]

MAX_ABS_SCORE = 1e50  # beyond this the variance formulas can overflow
ROLES = ("select", "audit", "test")
DECISIONS = ("incumbent", "accept", "reject")
LABEL_SELECTION = "optimistic, not a result"
LABEL_FRESH_REFERENCE = "fresh-set reference, not an estimate for a reused selection set"


class LedgerError(RuntimeError):
    """The ledger file or a call to it is inconsistent."""


class SelectionLeakError(LedgerError):
    """Held-out items and selection decisions would touch each other."""


class NotAResultError(LedgerError):
    """A selection-set number, or a number without an audit, was requested as a result."""


# ---------------------------------------------------------------------------------- splits
def _sha(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class EvalSplit:
    """A named set of items with one role. ``group_ids`` (default: every item its own group) are the
    clusters used for standard errors, e.g. ``leakage.skeleton_ids``; no group may cross roles.
    ``content_hashes`` make identical content under two ids visible; such items also share a cluster.
    """

    split_id: str
    role: Role
    item_ids: tuple[str, ...]
    group_ids: tuple[str, ...] | None = None
    content_hashes: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}, got {self.role!r}")
        if not isinstance(self.split_id, str) or not self.split_id:
            raise ValueError("split_id must be a non-empty string")
        for name in ("item_ids", "group_ids", "content_hashes"):
            ids = getattr(self, name)
            if ids is None:
                continue
            if isinstance(ids, str):
                raise TypeError(f"{name} must be a sequence of strings, not one string")
            ids = tuple(ids)
            object.__setattr__(self, name, ids)
            if any(not isinstance(x, str) or not x for x in ids):
                raise ValueError(f"{name} must be non-empty strings")
            if len(ids) != len(self.item_ids):
                raise ValueError(f"{len(ids)} {name} for {len(self.item_ids)} items")
        if not self.item_ids or len(set(self.item_ids)) != len(self.item_ids):
            raise ValueError("item_ids must be non-empty and unique")

    @property
    def groups(self) -> tuple[str, ...]:
        return self.item_ids if self.group_ids is None else self.group_ids

    @property
    def sha256(self) -> str:
        """Hash of role, items, groups and contents; independent of the name and the item order."""
        contents = self.content_hashes or ("",) * len(self.item_ids)
        return _sha([self.role, sorted(zip(self.item_ids, self.groups, contents))])


def _components(groups: Sequence[str], contents: Sequence[str] | None) -> list[str]:
    """One label per item; items linked by a chain of equal groups or equal contents share it."""
    if contents is None:
        return list(groups)
    parent: dict[tuple[str, str], tuple[str, str]] = {}

    def root(node: tuple[str, str]) -> tuple[str, str]:
        while parent.setdefault(node, node) != node:
            parent[node] = node = parent[parent[node]]
        return node

    for group, content in zip(groups, contents, strict=True):
        parent[root(("content", content))] = root(("group", group))
    return [root(("group", group))[1] for group in groups]


def make_splits(
    item_ids: Sequence[str],
    *,
    groups: Sequence[Hashable] | None = None,
    contents: Sequence[str] | None = None,
    audit_fraction: float,
    test_fraction: float = 0.0,
    seed: int = 0,
    prefix: str = "",
) -> dict[Role, EvalSplit]:
    """Split whole groups at random into ``select``, ``audit`` and, if ``test_fraction > 0``, ``test``.

    Groups that share an item with equal ``contents`` stay together. Register all parts in one call.
    Realised sizes follow :func:`leakage.group_disjoint_split` and can miss the target when groups are
    large. Check the audit size: 64 items left an RMSE of about 6 points in 2610.09239, and gains of a few
    points need a few hundred items.
    """
    if not (0.0 < audit_fraction < 1.0 and 0.0 <= test_fraction < 1.0 - audit_fraction):
        raise ValueError("need audit_fraction > 0, test_fraction >= 0 and items left for selection")
    labels = [str(g) for g in (item_ids if groups is None else groups)]
    if len(labels) != len(item_ids) or (contents is not None and len(contents) != len(item_ids)):
        raise ValueError("groups and contents need one entry per item")
    hashes = None if contents is None else [_sha(c) for c in contents]
    units = _components(labels, hashes)
    rest = np.arange(len(item_ids))
    parts: dict[Role, np.ndarray] = {}
    if test_fraction > 0.0:
        rest, parts["test"] = group_disjoint_split(units, eval_fraction=test_fraction, seed=seed)
    fraction = audit_fraction / (1.0 - test_fraction)
    keep, audit = group_disjoint_split([units[i] for i in rest], eval_fraction=fraction, seed=seed + 1)
    parts["select"], parts["audit"] = rest[keep], rest[audit]
    return {
        role: EvalSplit(
            split_id=f"{prefix}{role}",
            role=role,
            item_ids=tuple(item_ids[i] for i in idx),
            group_ids=tuple(labels[i] for i in idx),
            content_hashes=None if hashes is None else tuple(hashes[i] for i in idx),
        )
        for role, idx in parts.items()
    }


# ---------------------------------------------------------------------------------- report types
@dataclass(frozen=True)
class CommitReference:
    """One accepted edit: measured gain, its item-level SE, and what acceptance alone would add.

    ``n_candidates`` counts the candidate scorings of the generation, see :class:`LookCount`.
    ``reference`` is :func:`acceptance_overstatement` at true effect 0 and at true effect ``-noise_se``; the
    true effect is unknown, so the pair is a range of references, not an estimate. It is ``None`` when the
    generation had several candidate scorings (use :func:`best_of_k_overstatement`; a greedy commit is worse),
    when the gain is below the loop's declared threshold, or when the SE is zero or not estimable.
    """

    candidate_id: str
    generation: int
    n_candidates: int
    gain: float
    noise_se: float | None
    reference: tuple[float, float] | None
    label: str = LABEL_FRESH_REFERENCE


@dataclass(frozen=True)
class LookCount:
    """What a ledger holds about a set of items. A look is one recorded scoring that touches any of them.

    ``candidates`` counts SCORINGS on selection splits, decided or not, of anything but the start and the
    current incumbent. Ids are not used to merge them, because a resumed run may give an old id to a new
    model; so a candidate that is recorded twice counts twice and the number errs upwards. ``refused`` counts
    refused calls that carried scores of a held-out split.
    """

    looks: int
    decisions: int
    accepted: int
    candidates: int
    loops: int
    audits: int
    refused: int


@dataclass(frozen=True)
class SelectionReport:
    """Selection-set gain and audit gain of one loop, as of ledger state ``ledger_head``.

    ``audit_gain`` is the item-level row (clustered by group): it speaks about these two checkpoints on new
    items, not about new training runs; use :meth:`SelectionLedger.audit_across_loops` for the latter.
    ``overstatement_ci`` treats the self-reported number as fixed: it is ``self_reported - audit CI``.
    """

    loop: str
    metric: str
    start_id: str
    final_id: str
    self_reported_gain: float
    self_reported_label: str
    audit_gain: InferenceRow | None
    audit_label: str
    n_audit_items: int
    earlier_looks: int
    overstatement: float | None
    overstatement_ci: tuple[float, float] | None
    n_candidates: int
    n_generations: int
    n_accepted: int
    n_accepted_below_threshold: int
    selection_set: LookCount
    commits: tuple[CommitReference, ...]
    secondary: dict[str, InferenceRow]
    ledger_head: str

    @property
    def result(self) -> InferenceRow:
        """The only reportable gain; raises when the loop has not been audited."""
        if self.audit_gain is None:
            raise NotAResultError(
                f"loop {self.loop!r} has only a selection-set gain ({LABEL_SELECTION}); score its start and "
                "final incumbent on an audit split with SelectionLedger.audit"
            )
        return self.audit_gain

    @property
    def statement(self) -> str:
        text = (
            f"{self.metric} gain of {self.final_id} over {self.start_id}: {self.self_reported_gain:+.4f} on "
            f"the selection set ({LABEL_SELECTION}; {self.n_candidates} candidate scorings in "
            f"{self.n_generations} generations, {self.selection_set.looks} looks at these items in the ledger); "
        )
        if self.n_accepted_below_threshold:
            text += f"{self.n_accepted_below_threshold} edits accepted below the declared threshold; "
        if self.audit_gain is None:
            return text + "no audit"
        # a zero SE (e.g. no item changed) is "degenerate", not an exact result
        se = f"{self.audit_gain.se:.4f}" if self.audit_gain.status == "ok" else "not estimable"
        return text + (
            f"{self.audit_gain.estimate:+.4f} (SE {se}) on {self.n_audit_items} audit items "
            f"({self.audit_label}); overstatement {self.overstatement:+.4f}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "statement": self.statement}


# ---------------------------------------------------------------------------------- ledger
@dataclass
class _Commit:
    candidate_id: str
    generation: int
    gain: float
    noise_se: float | None


@dataclass(frozen=True)
class _Seen:
    """A look, an audit or a refused call, without its scores."""

    seq: int
    kind: str
    loop: str
    decision: str | None
    is_candidate: bool
    items: frozenset[str]


@dataclass
class _Loop:
    metric: str
    threshold: float
    start_id: str | None = None
    incumbent: str | None = None
    incumbent_scores: dict[str, float] = field(default_factory=dict)
    total_gain: dict[str, float] = field(default_factory=dict)  # accepted id -> gain over the start
    commits: list[_Commit] = field(default_factory=list)
    candidates: Counter[int] = field(default_factory=Counter)  # generation -> candidate scorings
    items: set[str] = field(default_factory=set)  # selection items seen
    held_out_look: int | None = None
    audit: dict[str, Any] | None = None


def _paired(
    final: Sequence[Sequence[float]],
    start: Sequence[Sequence[float]],
    split: EvalSplit,
    items: Sequence[str],
) -> CrossedResult:
    """``mean(final - start)`` over runs x items, clustered by the split's groups and equal contents."""
    cluster = dict(zip(split.item_ids, _components(split.groups, split.content_hashes)))
    clusters = tuple(cluster[i] for i in items)

    def outcomes(arm: str, scores: Sequence[Sequence[float]]) -> ItemOutcomes:
        return ItemOutcomes(arm, tuple(range(len(scores))), tuple(items), np.array(scores), clusters)

    return crossed_paired_test(outcomes("final", final), outcomes("start", start))


class SelectionLedger:
    """Append-only JSONL record of every scoring that a selection loop makes, shared by all runs that use
    the same items. Several processes may append to one file (each call takes an exclusive ``flock``).

    Usage::

        ledger = SelectionLedger("runs/selection_ledger.jsonl")
        splits = make_splits(ids, groups=skeletons, contents=prompts, audit_fraction=0.3)
        ledger.register(*splits.values())
        ledger.open_loop("rsi/seed0", metric="composite", threshold=5e-5)
        ledger.record("rsi/seed0", "select", "base", scores, decision="incumbent", generation=0)
        ledger.record("rsi/seed0", "select", "edit1", scores, decision="accept", generation=1)
        report = ledger.audit("rsi/seed0", "audit", start=("base", s0), final=("edit1", s1))

    ``scores`` maps item id to the per-item value of the metric the loop selects on, so that the audit gain
    is computed on the same metric. A loop may not decide anything after it looked at held-out items.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._splits: dict[str, EvalSplit] = {}
        self._role: dict[tuple[str, str], tuple[str, str]] = {}  # (kind, id) -> (role, split_id)
        self._content: dict[str, str] = {}  # item id -> content hash
        self._loops: dict[str, _Loop] = {}
        self._events: list[_Seen] = []
        self._item_sets: dict[frozenset[str], frozenset[str]] = {}  # one shared object per distinct set
        self._offset = 0
        self._seq = 0
        self._head = ""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._locked():
            pass

    # ------------------------------------------------------------------ file
    @contextmanager
    def _locked(self) -> Iterator[int]:
        """Exclusive lock with the in-memory state brought up to date with the file."""
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            size = os.fstat(fd).st_size
            if size < self._offset:
                raise LedgerError(f"{self.path} became shorter: the ledger is append-only")
            with os.fdopen(os.dup(fd), "rb") as handle:
                handle.seek(self._offset)
                new = handle.read()
            if new and not new.endswith(b"\n"):
                raise LedgerError(f"{self.path} ends in an incomplete line (interrupted write?)")
            for line in new.splitlines():
                self._load(line)
            self._offset = size
            yield fd
        finally:
            os.close(fd)

    def _load(self, line: bytes) -> None:
        try:
            event = json.loads(line)
            digest = event.pop("sha256")
            ok = digest == _sha(event) and event["prev"] == self._head and event["seq"] == self._seq
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise LedgerError(f"{self.path}: unreadable record {self._seq}") from error
        if not ok:
            raise LedgerError(
                f"{self.path}: record {self._seq} breaks the hash chain (edited or deleted line)"
            )
        try:
            self._apply(event)
        except (KeyError, TypeError, ValueError) as error:
            raise LedgerError(f"{self.path}: record {self._seq} does not fit the ones before it") from error
        self._head, self._seq = digest, self._seq + 1

    def _append(self, fd: int, event: dict[str, Any]) -> None:
        """Write one validated event. The caller holds the lock."""
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        event = {"seq": self._seq, "prev": self._head, "time": now, **event}
        line = json.dumps({**event, "sha256": _sha(event)}, ensure_ascii=False).encode() + b"\n"
        try:
            written = 0
            while written < len(line):
                written += os.write(fd, line[written:])
            os.fsync(fd)
        except OSError:
            os.ftruncate(fd, self._offset)  # never leave a torn record behind
            raise
        self._load(line)
        self._offset += len(line)

    def _apply(self, event: dict[str, Any]) -> None:
        kind = event["event"]
        if kind == "splits":
            for fields in event["splits"]:
                split = EvalSplit(**fields)
                self._splits[split.split_id] = split
                for name, ids in self._keys(split):
                    self._role.update(((name, i), (split.role, split.split_id)) for i in ids)
                self._content.update(zip(split.item_ids, split.content_hashes or ()))
        elif kind == "loop":
            self._loops[event["loop"]] = _Loop(event["metric"], event["threshold"])
        elif kind == "look":
            self._apply_look(event)
        elif kind in ("audit", "refused"):
            self._see(event, self._splits[event["split"]].item_ids)
            loop = self._loops.get(event["loop"])  # a refused call may name an unknown loop
            if loop is not None and loop.held_out_look is None:
                loop.held_out_look = event["seq"]
            if loop is not None and kind == "audit":
                loop.audit = event
        else:
            raise LedgerError(f"{self.path}: unknown event {kind!r}")

    def _see(self, event: dict[str, Any], items: Sequence[str], is_candidate: bool = False) -> None:
        seen = frozenset(items)
        seen = self._item_sets.setdefault(seen, seen)
        self._events.append(
            _Seen(event["seq"], event["event"], event["loop"], event.get("decision"), is_candidate, seen)
        )

    def _apply_look(self, event: dict[str, Any]) -> None:
        loop, split = self._loops[event["loop"]], self._splits[event["split"]]
        items = split.item_ids if event["items"] is None else tuple(event["items"])
        candidate, decision, generation = event["candidate"], event["decision"], event["generation"]
        if split.role != "select":
            self._see(event, items)
            if loop.held_out_look is None:
                loop.held_out_look = event["seq"]
            return
        is_candidate = decision != "incumbent" and candidate not in (loop.start_id, loop.incumbent)
        self._see(event, items, is_candidate)
        loop.items.update(items)
        if is_candidate:
            loop.candidates[generation] += 1
        if decision == "accept":
            assert loop.incumbent is not None  # checked by record()
            gain, noise_se = event["gain"]
            loop.commits.append(_Commit(candidate, generation, gain, noise_se))
            loop.total_gain[candidate] = loop.total_gain[loop.incumbent] + gain
        if decision == "incumbent" and loop.start_id is None:
            loop.start_id = candidate
            loop.total_gain[candidate] = 0.0
        if decision in ("incumbent", "accept"):
            loop.incumbent, loop.incumbent_scores = candidate, dict(zip(items, event["scores"]))

    @staticmethod
    def _keys(split: EvalSplit) -> list[tuple[str, tuple[str, ...]]]:
        return [("item", split.item_ids), ("group", split.groups), ("content", split.content_hashes or ())]

    # ------------------------------------------------------------------ lookups (state must be current)
    def _get_loop(self, loop: str) -> _Loop:
        if loop not in self._loops:
            raise LedgerError(f"unknown loop {loop!r}: call open_loop first")
        return self._loops[loop]

    def _get_split(self, split_id: str) -> EvalSplit:
        if split_id not in self._splits:
            raise LedgerError(f"unknown split {split_id!r}: call register first")
        return self._splits[split_id]

    @staticmethod
    def _values(scores: Mapping[str, float], items: Sequence[str]) -> list[float]:
        values = [float(scores[i]) for i in items]
        if not all(abs(v) <= MAX_ABS_SCORE for v in values):  # False for NaN
            raise ValueError(f"scores must be finite and at most {MAX_ABS_SCORE:g} in size")
        return values

    def _count(self, items: frozenset[str] | set[str], before: int | None = None) -> LookCount:
        hits = [e for e in self._events if (before is None or e.seq < before) and e.items & items]
        kinds = Counter(e.kind for e in hits)
        decisions = Counter(e.decision for e in hits)
        return LookCount(
            looks=kinds["look"],
            decisions=decisions["accept"] + decisions["reject"],
            accepted=decisions["accept"],
            candidates=sum(e.is_candidate for e in hits),
            loops=len({e.loop for e in hits}),
            audits=kinds["audit"],
            refused=kinds["refused"],
        )

    @staticmethod
    def _query(item_ids: Sequence[str]) -> frozenset[str]:
        if isinstance(item_ids, str):
            raise TypeError("item_ids must be a sequence of ids, not one string")
        if not item_ids:
            raise ValueError("no items")
        return frozenset(item_ids)

    # ------------------------------------------------------------------ writing
    def register(self, *splits: EvalSplit) -> None:
        """Add splits, all or none. Raises if an item, group or content already has another role, in ANY
        earlier run or in another split of this call.

        Pass all parts of one :func:`make_splits` together: a registered role can never change, so a set
        that is refused half way could not be corrected. Registering the same split again is a no-op. A set
        that was ever used for selection can therefore not come back as an audit set under another name.
        """
        with self._locked() as fd:
            known = ChainMap({}, self._splits)
            roles, content = ChainMap({}, self._role), ChainMap({}, self._content)
            new = []
            for split in splits:
                old = known.get(split.split_id)
                if old is not None:
                    if old.sha256 != split.sha256:
                        raise LedgerError(f"split {split.split_id!r} is already registered with other items")
                    continue
                for name, ids in self._keys(split):
                    clash = [i for i in ids if roles.get((name, i), (split.role, ""))[0] != split.role]
                    if clash:
                        role, other = roles[name, clash[0]]
                        raise SelectionLeakError(
                            f"{len(clash)} {name} ids of {split.role} split {split.split_id!r} are already "
                            f"in {role} split {other!r}, e.g. {clash[:3]}"
                        )
                    roles.update(((name, i), (split.role, split.split_id)) for i in ids)
                for item, digest in zip(split.item_ids, split.content_hashes or ()):
                    if content.setdefault(item, digest) != digest:
                        raise LedgerError(f"item id {item!r} is already registered with different content")
                known[split.split_id] = split
                new.append(asdict(split))
            if new:
                self._append(fd, {"event": "splits", "splits": new})

    def open_loop(self, loop: str, *, metric: str, threshold: float = 0.0, resume: bool = False) -> None:
        """Declare one selection loop (one run, one arm). ``metric`` names the per-item score it selects on
        and ``threshold`` is its minimum accepted gain. The threshold is declared, not enforced: an edit that
        is accepted below it is recorded as it happened, named in the report and gets no reference.

        An existing name raises unless ``resume=True``. After resuming from an older checkpoint, record the
        restored model as ``"incumbent"`` first; the looks and candidates scored after that checkpoint stay
        counted, also when the resumed run uses their ids again.
        """
        if not loop or not metric or not math.isfinite(threshold):
            raise ValueError("loop and metric must be non-empty and threshold finite")
        with self._locked() as fd:
            old = self._loops.get(loop)
            if old is None:
                self._append(
                    fd, {"event": "loop", "loop": loop, "metric": metric, "threshold": float(threshold)}
                )
            elif not resume:
                raise LedgerError(f"loop {loop!r} exists; use a new name, or resume=True to continue it")
            elif (old.metric, old.threshold) != (metric, float(threshold)):
                raise LedgerError(f"loop {loop!r} was opened with {old.metric!r}, threshold {old.threshold}")

    def record(
        self,
        loop: str,
        split_id: str,
        candidate_id: str,
        scores: Mapping[str, float],
        *,
        decision: Decision | None,
        generation: int,
    ) -> None:
        """Record one scoring call, once its decision is known.

        ``"incumbent"`` measures the current state: first the start, later a re-scoring on other items or a
        restored earlier state. ``"accept"`` / ``"reject"`` compare a candidate with the incumbent's latest
        scores, which must cover the same items. ``None`` is a look without a decision, the only kind
        allowed on a test split. Audit splits are refused: use :meth:`audit`.

        A refused call on an audit or test split is itself recorded: its scores exist, so the loop may not
        decide anything afterwards and the later audit is no longer labelled unbiased. A refused call on a
        selection split writes nothing.
        """
        with self._locked() as fd:
            split = self._get_split(split_id)
            with self._noting_refusal(fd, loop, split, candidate_id):
                event = self._look_event(loop, split, candidate_id, scores, decision, generation)
            self._append(fd, event)

    @contextmanager
    def _noting_refusal(self, fd: int, loop: str, split: EvalSplit, candidate: Any) -> Iterator[None]:
        try:
            yield
        except Exception as error:
            if split.role != "select":
                note = {"loop": str(loop), "split": split.split_id, "candidate": str(candidate)}
                self._append(fd, {"event": "refused", **note, "reason": str(error)})
            raise

    def _look_event(
        self,
        loop: str,
        split: EvalSplit,
        candidate_id: str,
        scores: Mapping[str, float],
        decision: Decision | None,
        generation: int,
    ) -> dict[str, Any]:
        """The validated event of :meth:`record`. The gain is computed here, before anything is written, and
        stored, so that no statistics can fail while a file is read back."""
        if decision is not None and decision not in DECISIONS:
            raise ValueError(f"decision must be one of {DECISIONS} or None, got {decision!r}")
        if not isinstance(candidate_id, str) or not candidate_id:
            raise ValueError("candidate_id must be a non-empty string")
        state = self._get_loop(loop)
        unknown = set(scores) - set(split.item_ids)
        if unknown or not scores:
            raise LedgerError(
                f"scores must cover items of {split.split_id!r} only, got e.g. {sorted(unknown)[:3]}"
            )
        items = tuple(i for i in split.item_ids if i in scores)
        values = self._values(scores, items)
        if split.role == "audit":
            raise SelectionLeakError(f"{split.split_id!r} is an audit split: it is scored once, by audit()")
        if decision is not None:
            if split.role == "test":
                raise SelectionLeakError(f"decision {decision!r} on test split {split.split_id!r}")
            if state.held_out_look is not None:
                raise SelectionLeakError(
                    f"loop {loop!r} looked at held-out items (record {state.held_out_look}); later "
                    "decisions could depend on them"
                )
        if decision == "incumbent" and state.start_id and candidate_id not in state.total_gain:
            raise LedgerError(f"{candidate_id!r} was never accepted in loop {loop!r}")
        gain = None
        if decision in ("accept", "reject"):
            if state.incumbent is None:
                raise LedgerError(f"loop {loop!r} has no incumbent: record its start first")
            if candidate_id in (state.incumbent, state.start_id):
                raise LedgerError(
                    f"{candidate_id!r} is the start or the incumbent; give every candidate its own id"
                )
            if set(items) != set(state.incumbent_scores):
                raise LedgerError("candidate and incumbent were scored on different items: re-score one")
        if decision == "accept":
            row = _paired([values], [[state.incumbent_scores[i] for i in items]], split, items).item_level
            gain = [row.estimate, row.se]
        return {
            "event": "look",
            "loop": loop,
            "split": split.split_id,
            "candidate": candidate_id,
            "decision": decision,
            "generation": int(generation),
            "items": None if items == split.item_ids else list(items),
            "scores": values,
            "gain": gain,
        }

    def audit(
        self,
        loop: str,
        split_id: str,
        *,
        start: tuple[str, Mapping[str, float]],
        final: tuple[str, Mapping[str, float]],
        secondary: Mapping[str, tuple[Mapping[str, float], Mapping[str, float]]] | None = None,
    ) -> SelectionReport:
        """Score the loop's start and final incumbent on a held-out split, once, and end the loop.

        ``start`` and ``final`` are ``(id, scores)`` on the loop's own metric and must be the recorded start
        and the current incumbent, so the audited model cannot be chosen by its audit score. All items of
        the split are required. ``secondary`` maps other metric names, e.g. plain accuracy, to
        ``(start scores, final scores)``. A test split that no loop selects on can serve as the audit split.
        A refused call is recorded, as in :meth:`record`; the corrected call then works, with a weaker label.
        """
        with self._locked() as fd:
            split = self._get_split(split_id)
            with self._noting_refusal(fd, loop, split, final[0]):
                event = self._audit_event(loop, split, start, final, secondary or {})
            self._append(fd, event)
            return self._report(loop)

    def _audit_event(
        self,
        loop: str,
        split: EvalSplit,
        start: tuple[str, Mapping[str, float]],
        final: tuple[str, Mapping[str, float]],
        secondary: Mapping[str, tuple[Mapping[str, float], Mapping[str, float]]],
    ) -> dict[str, Any]:
        state = self._get_loop(loop)
        if split.role == "select":
            raise SelectionLeakError(f"{split.split_id!r} is a selection split, not an audit")
        if state.audit is not None:
            raise SelectionLeakError(f"loop {loop!r} was already audited: an audit happens once")
        if state.start_id is None:
            raise LedgerError(f"loop {loop!r} has no recorded start")
        if (start[0], final[0]) != (state.start_id, state.incumbent):
            raise SelectionLeakError(
                f"audit must compare the start {state.start_id!r} with the current incumbent "
                f"{state.incumbent!r}, got {start[0]!r} and {final[0]!r}"
            )
        if state.metric in secondary:
            raise ValueError(f"{state.metric!r} is the primary metric")
        scores = {}
        for metric, pair in {state.metric: (start[1], final[1]), **secondary}.items():
            if any(set(s) != set(split.item_ids) for s in pair):
                raise LedgerError(
                    f"{metric!r}: an audit needs a score for exactly the items of {split.split_id!r}"
                )
            scores[metric] = [self._values(s, split.item_ids) for s in pair]
        return {
            "event": "audit",
            "loop": loop,
            "split": split.split_id,
            "start": start[0],
            "final": final[0],
            "scores": scores,
        }

    # ------------------------------------------------------------------ reading
    @property
    def head(self) -> str:
        """Hash of the last record. Store it with the results: it pins the whole ledger up to that point."""
        with self._locked():
            return self._head

    def looks(self, item_ids: Sequence[str]) -> LookCount:
        """Everything recorded on these items by any loop, run or split name.

        All zero means that nothing was recorded, not that the items are fresh: scores computed outside the
        ledger are unknown to it. Raises for unregistered ids, about which it knows nothing at all.
        """
        items = self._query(item_ids)
        with self._locked():
            unknown = sorted(i for i in items if ("item", i) not in self._role)
            if unknown:
                raise LedgerError(f"{len(unknown)} items are not registered, e.g. {unknown[:3]}")
            return self._count(items)

    def assert_reportable(self, item_ids: Sequence[str]) -> None:
        """Raise unless a score on these items may be reported as a result, i.e. all are held out."""
        items = self._query(item_ids)
        with self._locked():
            roles = Counter(self._role.get(("item", i), ("unregistered", ""))[0] for i in items)
        if roles["unregistered"]:
            raise NotAResultError(
                f"{roles['unregistered']} items are not registered: nothing is known about them"
            )
        if roles["select"]:
            raise NotAResultError(f"{roles['select']} items belong to a selection split: {LABEL_SELECTION}")

    def report(self, loop: str) -> SelectionReport:
        """The report of one loop; without an audit it holds no result."""
        with self._locked():
            return self._report(loop)

    def _report(self, loop: str) -> SelectionReport:
        state = self._get_loop(loop)
        if state.start_id is None or state.incumbent is None:
            raise LedgerError(f"loop {loop!r} has no recorded scores")
        self_reported = state.total_gain[state.incumbent]
        rows: dict[str, InferenceRow] = {}
        label, n_items, earlier, ci = "no audit", 0, 0, None
        if state.audit is not None:
            split = self._splits[state.audit["split"]]
            n_items = len(split.item_ids)
            for metric, (first, last) in state.audit["scores"].items():
                rows[metric] = _paired([last], [first], split, split.item_ids).item_level
            before = self._count(frozenset(split.item_ids), before=state.audit["seq"])
            earlier = before.audits + before.looks + before.refused
            label = "unbiased but noisy"
            if earlier:
                label = f"noisy; unbiased only if no choice since used the {earlier} earlier scorings of these items"
        main = rows.pop(state.metric, None)
        if main is not None and main.ci_low is not None and main.ci_high is not None:
            ci = (self_reported - main.ci_high, self_reported - main.ci_low)
        commits, n_below = [], 0
        for c in state.commits:
            k = state.candidates[c.generation]
            below = c.gain < state.threshold and not math.isclose(c.gain, state.threshold, abs_tol=1e-12)
            n_below += below
            reference = None
            if k == 1 and c.noise_se and not below:
                at = [acceptance_overstatement(c.noise_se, d, state.threshold) for d in (0.0, -c.noise_se)]
                reference = (at[0], at[1])
            commits.append(CommitReference(c.candidate_id, c.generation, k, c.gain, c.noise_se, reference))
        return SelectionReport(
            loop=loop,
            metric=state.metric,
            start_id=state.start_id,
            final_id=state.incumbent,
            self_reported_gain=self_reported,
            self_reported_label=LABEL_SELECTION,
            audit_gain=main,
            audit_label=label,
            n_audit_items=n_items,
            earlier_looks=earlier,
            overstatement=None if main is None else self_reported - main.estimate,
            overstatement_ci=ci,
            n_candidates=sum(state.candidates.values()),
            n_generations=len(state.candidates),
            n_accepted=len(state.commits),
            n_accepted_below_threshold=n_below,
            selection_set=self._count(state.items),
            commits=tuple(commits),
            secondary=rows,
            ledger_head=self._head,
        )

    def audit_across_loops(self, loops: Sequence[str], *, metric: str | None = None) -> CrossedResult:
        """Crossed test of ``final - start`` over several audited loops (e.g. one per seed) on one split.

        Its ``crossed`` row, unlike a single loop's audit, speaks about new runs of the same procedure.
        """
        with self._locked():
            audits = [self._get_loop(name).audit for name in loops]
            missing = [name for name, audit in zip(loops, audits) if audit is None]
            if missing or not loops:
                raise NotAResultError(f"loops without an audit: {missing}")
            if len(set(loops)) != len(loops):
                raise ValueError("duplicate loops")
            done = [a for a in audits if a is not None]
            metrics = {self._loops[name].metric for name in loops} if metric is None else {metric}
            if len({a["split"] for a in done}) != 1 or len(metrics) != 1:
                raise LedgerError("the loops were audited on different splits or metrics")
            name = metrics.pop()
            if any(name not in a["scores"] for a in done):
                raise LedgerError(f"metric {name!r} was not audited in every loop")
            split = self._splits[done[0]["split"]]
            return _paired(
                [a["scores"][name][1] for a in done],
                [a["scores"][name][0] for a in done],
                split,
                split.item_ids,
            )


# ---------------------------------------------------------------------------------- expected overstatement
def acceptance_overstatement(noise_se: float, true_effect: float = 0.0, threshold: float = 0.0) -> float:
    """``E[measured - true | measured > threshold]`` of ONE candidate: ``e phi(a) / (1 - Phi(a))``.

    ``a = (threshold - true_effect) / e`` and ``e`` is the standard error of the measured gain, normal and on
    fresh items. This is the K = 1 case, where eq. 2 of 2610.09239 gives 0 because it describes the candidate
    BEFORE acceptance. 0.80e at ``true_effect = 0``; 1.53e at ``-e`` (the paper's example, Section 3.1). The
    true effect is unknown, so quote both ends, not one number.
    """
    if not (noise_se > 0.0 and math.isfinite(noise_se)):
        raise ValueError(f"noise_se must be positive and finite, got {noise_se}")
    a = (threshold - true_effect) / noise_se
    if a > 30.0:  # the tail underflows; the asymptotic series is exact to 1e-6 here
        return noise_se * (a + 1.0 / a - 2.0 / a**3)
    tail = 0.5 * math.erfc(a / math.sqrt(2.0))
    return noise_se * math.exp(-0.5 * a * a) / math.sqrt(2.0 * math.pi) / tail


@lru_cache(maxsize=256)
def expected_normal_max(k: int) -> float:
    """``kappa_K``: expected maximum of ``k`` independent standard normals."""
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    z = np.linspace(0.0, 12.0, 6001)
    upper = np.array([0.5 * math.erfc(x / math.sqrt(2.0)) for x in z])  # 1 - Phi(z)
    # E max = int_0^inf P(max > z) dz - int_0^inf P(max < -z) dz
    f = -np.expm1(k * np.log1p(-upper)) - upper**k
    return float((f.sum() - 0.5 * (f[0] + f[-1])) * (z[1] - z[0]))


@dataclass(frozen=True)
class BestOfKOverstatement:
    """Eq. 2 of 2610.09239 for the best-measured of ``n_candidates`` BEFORE any acceptance filter."""

    n_candidates: int
    n_items: int
    kappa: float
    v_cc: float
    s2: float
    sigma_w: float
    h2_w: float
    overstatement: float
    label: str = LABEL_FRESH_REFERENCE

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def best_of_k_overstatement(scores: np.ndarray) -> BestOfKOverstatement:
    """Expected overstatement of the best of ``K >= 2`` candidates, from per-item scores.

    ``scores`` has shape ``[K, n]`` or, for several generations, ``[G, K, n]`` (averaged with equal
    weight, the paper's ``K_t - 1`` weights at constant K). Raw scores and gains over a common parent give
    the same answer. ``v_cc`` is half the per-item variance of the difference between two candidates,
    ``s2 = max(within-generation variance of the means - v_cc/n, 0)``.

    Assumes normal effects and noise, independent items and a fresh selection set. A greedy commit is worse,
    because acceptance conditions further. One generation gives a very imprecise ``s2``.
    """
    x = np.asarray(scores, dtype=np.float64)
    if x.ndim == 2:
        x = x[None]
    if x.ndim != 3 or not np.all(np.isfinite(x)):
        raise ValueError(f"scores must be a finite [K, n] or [G, K, n] array, got shape {x.shape}")
    _, k, n = x.shape
    if k < 2 or n < 2:
        raise ValueError("needs K >= 2 candidates and n >= 2 items; for K = 1 use acceptance_overstatement")
    # Half the mean pairwise Var(r_j - r_k) = between-candidate mean square of the item-centred deviations.
    dev = x - x.mean(axis=2, keepdims=True)
    dev = dev - dev.mean(axis=1, keepdims=True)
    v_cc = float((dev**2).sum(axis=(1, 2)).mean()) / ((k - 1) * (n - 1))
    s2 = max(float(x.mean(axis=2).var(axis=1, ddof=1).mean()) - v_cc / n, 0.0)
    sigma2 = s2 + v_cc / n
    h2 = s2 / sigma2 if sigma2 > 0.0 else 0.0
    kappa = expected_normal_max(k)
    sigma = math.sqrt(sigma2)
    return BestOfKOverstatement(k, n, kappa, v_cc, s2, sigma, h2, (1.0 - h2) * sigma * kappa)


# ---------------------------------------------------------------------------------- cross-fitted score
@dataclass(frozen=True)
class CrossFittedScore:
    """``score`` estimates the AVERAGE true gain of ``winner_a`` and ``winner_b``, not that of either one.

    ``pooled_gain`` is the usual winner's gain on all items: optimistic, not a result.
    """

    winner_a: int
    winner_b: int
    score_a: float
    score_b: float
    score: float
    pooled_winner: int
    pooled_gain: float
    n_items: int

    @property
    def agree(self) -> bool:
        return self.winner_a == self.winner_b

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "agree": self.agree, "pooled_gain_label": LABEL_SELECTION}


def cross_fitted_winner(gains: np.ndarray, *, seed: int) -> CrossFittedScore:
    """Cross-fitted winner score of 2612.35155 (Definition 2, eq. 2) from paired gains ``[K, m]``.

    The items are cut at random into two halves; each half picks its best candidate (ties by its own random
    permutation) and the OTHER half scores it: ``score = (S_A + S_B) / 2``.

    Unbiased only BEFORE any gate on the score, for a fixed candidate pool, independent items (average within
    clusters first) and items never used to build the pool or the parent; re-splitting a reused set does not
    restore this. Check freshness with ``SelectionLedger.looks``. Needs ``K >= 2``, so it does not apply to
    loops that propose one edit at a time. No acceptance rule is offered: the evidence on them conflicts.
    """
    d = np.asarray(gains, dtype=np.float64)
    if d.ndim != 2 or not np.all(np.isfinite(d)):
        raise ValueError(f"gains must be a finite [K, m] array, got shape {d.shape}")
    k, m = d.shape
    if k < 2 or m < 2 or m % 2:
        raise ValueError(f"needs K >= 2 candidates and an even number of items, got K={k}, m={m}")
    rng = np.random.default_rng(seed)

    def winner(means: np.ndarray) -> int:
        order = rng.permutation(k)
        return int(order[np.argmax(means[order])])

    items = rng.permutation(m)
    # Sorting the halves makes equal multisets sum identically, so exact ties stay exact.
    half_a, half_b = (np.sort(d[:, part], axis=1).mean(axis=1) for part in (items[: m // 2], items[m // 2 :]))
    a, b = winner(half_a), winner(half_b)
    pooled = np.sort(d, axis=1).mean(axis=1)
    best = winner(pooled)
    s_a, s_b = float(half_b[a]), float(half_a[b])
    return CrossFittedScore(a, b, s_a, s_b, 0.5 * (s_a + s_b), best, float(pooled[best]), m)
