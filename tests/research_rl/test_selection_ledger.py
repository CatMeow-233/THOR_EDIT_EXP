"""Selection ledger, audit guard and winner's-curse formulas against simulation and brute force."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import multiprocessing
import os
import time
import tracemalloc
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from research_rl.evaluation import selection as sel
from research_rl.evaluation.inference import ItemOutcomes, crossed_paired_test
from research_rl.evaluation.selection import (
    EvalSplit,
    LedgerError,
    NotAResultError,
    SelectionLeakError,
    SelectionLedger,
    acceptance_overstatement,
    best_of_k_overstatement,
    cross_fitted_winner,
    expected_normal_max,
    make_splits,
)

S = EvalSplit("sel", "select", tuple(f"s{i}" for i in range(8)))
A = EvalSplit("aud", "audit", tuple(f"a{i}" for i in range(8)), tuple(f"g{i // 2}" for i in range(8)))
T = EvalSplit("tst", "test", tuple(f"t{i}" for i in range(4)))


def sc(split: EvalSplit, values) -> dict[str, float]:
    values = [values] * len(split.item_ids) if np.isscalar(values) else values
    return {i: float(v) for i, v in zip(split.item_ids, values, strict=True)}


@pytest.fixture
def ledger(tmp_path) -> SelectionLedger:
    out = SelectionLedger(tmp_path / "ledger.jsonl")
    for split in (S, A, T):
        out.register(split)
    out.open_loop("L", metric="acc")
    out.record("L", "sel", "base", sc(S, 0), decision="incumbent", generation=0)
    return out


# ---------------------------------------------------------------------------------- splits
def test_make_splits_keeps_groups_together_and_covers_every_item():
    ids = [f"q{i}" for i in range(300)]
    groups = [i % 47 for i in range(300)]
    parts = make_splits(ids, groups=groups, contents=ids, audit_fraction=0.3, test_fraction=0.2, seed=3)
    assert set(parts) == {"select", "audit", "test"}
    assert sorted(i for p in parts.values() for i in p.item_ids) == sorted(ids)
    role_of: dict[int, set[str]] = {}
    for role, part in parts.items():
        for item in part.item_ids:
            role_of.setdefault(int(item[1:]) % 47, set()).add(role)
    assert all(len(roles) == 1 for roles in role_of.values())
    assert 60 <= len(parts["audit"].item_ids) <= 90 and 40 <= len(parts["test"].item_ids) <= 60
    assert set(make_splits(ids, audit_fraction=0.5)) == {"select", "audit"}


def test_make_splits_sizes_are_exact_without_groups():
    ids = [f"q{i}" for i in range(200)]
    parts = make_splits(ids, audit_fraction=0.3, test_fraction=0.5)
    assert {role: len(p.item_ids) for role, p in parts.items()} == {"select": 40, "audit": 60, "test": 100}


def test_make_splits_keeps_equal_contents_together(tmp_path):
    """Brute-force reference: transitive closure over 'same group or same content'."""
    rng = np.random.default_rng(0)
    n = 60
    ids = [f"q{i}" for i in range(n)]
    group, content = rng.integers(0, 70, n), rng.integers(0, 70, n)
    linked = (group[:, None] == group) | (content[:, None] == content)
    for _ in range(6):
        linked = (linked.astype(int) @ linked.astype(int)) > 0
    assert 5 < len({tuple(row) for row in linked}) < len(set(group))  # contents do merge groups here
    for seed in range(20):
        parts = make_splits(
            ids, groups=group.tolist(), contents=[f"p{c}" for c in content], audit_fraction=0.3, seed=seed
        )
        audit = np.isin(ids, parts["audit"].item_ids)
        assert not linked[np.ix_(audit, ~audit)].any() and audit.any()
        assert parts["audit"].groups == tuple(str(g) for g in group[audit])  # the ids stay the caller's
        SelectionLedger(tmp_path / f"{seed}.jsonl").register(*parts.values())
        three = make_splits(
            ids,
            groups=group.tolist(),
            contents=[f"p{c}" for c in content],
            audit_fraction=0.3,
            test_fraction=0.3,
            seed=seed,
        )
        role = np.array([next(r for r, p in three.items() if i in p.item_ids) for i in ids])
        assert len(three) == 3 and not (linked & (role[:, None] != role)).any()


def test_register_is_all_or_none(ledger):
    before = ledger.path.read_bytes()
    good = EvalSplit("new_sel", "select", ("n0", "n1"), content_hashes=("h0", "h1"))
    for bad in (
        EvalSplit("new_aud", "audit", ("n2",), content_hashes=("h1",)),  # clashes with `good` only
        EvalSplit("new_aud", "audit", ("s0",)),  # clashes with the file
        EvalSplit("new_sel", "audit", ("n2",)),
        EvalSplit("new_sel2", "select", ("n0",), content_hashes=("other",)),
    ):
        with pytest.raises(LedgerError):
            ledger.register(good, bad)
        assert ledger.path.read_bytes() == before
    # nothing was locked: the same items can still get other roles
    ledger.register(replace(good, role="audit"), EvalSplit("other", "select", ("n2",)), S)
    ledger.assert_reportable(["n0", "n1"])


def test_eval_split_rejects_malformed_fields():
    cases: list[dict[str, Any]] = [
        {"group_ids": ("g",)},
        {"content_hashes": ("a", "b", "c")},
        {"item_ids": ("i0", "i0")},
        {"item_ids": ()},
        {"item_ids": ("i0", "")},
        {"role": "train"},
        {"split_id": ""},
    ]
    good: dict[str, Any] = {"split_id": "x", "role": "audit", "item_ids": ("i0", "i1")}
    assert EvalSplit(**good).groups == ("i0", "i1")
    for bad in cases:
        with pytest.raises(ValueError):
            EvalSplit(**{**good, **bad})
    with pytest.raises(TypeError, match="one string"):
        EvalSplit(**{**good, "item_ids": "i0"})


def test_split_hash_ignores_name_and_order_but_not_items_groups_role_or_content():
    order = [3, 0, 7, 1, 2, 6, 5, 4]
    same = EvalSplit("x", "audit", tuple(A.item_ids[i] for i in order), tuple(A.groups[i] for i in order))
    assert same.sha256 == A.sha256
    changed = [
        replace(A, role="test"),
        replace(A, item_ids=("z", *A.item_ids[1:])),
        replace(A, group_ids=("z", *A.groups[1:])),
        replace(A, content_hashes=tuple("abcdefgh")),
    ]
    assert len({A.sha256, *(c.sha256 for c in changed)}) == 5


@pytest.mark.parametrize(
    ("split", "kind"),
    [
        (EvalSplit("new", "audit", ("fresh", "s3")), "item"),  # a used selection set under a new name
        (EvalSplit("new", "test", ("fresh",), ("g1",)), "group"),
        (EvalSplit("new", "audit", ("fresh",), content_hashes=("h0",)), "content"),
    ],
)
def test_no_item_group_or_content_can_change_role_across_runs(ledger, split, kind):
    ledger.register(EvalSplit("sel2", "select", ("s_other",), content_hashes=("h0",)))
    with pytest.raises(SelectionLeakError, match=kind):
        SelectionLedger(ledger.path).register(split)


def test_register_null_cases_and_redefinition(ledger):
    n = len(ledger.path.read_bytes().splitlines())
    ledger.register(S)  # idempotent
    assert len(ledger.path.read_bytes().splitlines()) == n
    ledger.register(EvalSplit("sel_sub", "select", S.item_ids[:3]))  # same role may overlap
    ledger.register(EvalSplit("aud2", "audit", ("b0", "b1")))
    with pytest.raises(LedgerError, match="other items"):
        ledger.register(EvalSplit("sel", "select", S.item_ids[:3]))
    ledger.register(EvalSplit("c1", "select", ("c",), content_hashes=("x",)))
    with pytest.raises(LedgerError, match="different content"):
        ledger.register(EvalSplit("c2", "select", ("c",), content_hashes=("y",)))


# ---------------------------------------------------------------------------------- the audit guard
@pytest.mark.parametrize("decision", ["incumbent", "accept", "reject", None])
def test_audit_scores_are_never_recorded_as_a_look(ledger, decision):
    ledger.record("L", "sel", "e1", sc(S, 1), decision="accept", generation=1)  # null: a selection split
    with pytest.raises(SelectionLeakError, match="audit split"):
        ledger.record("L", "aud", "e2", sc(A, 1), decision=decision, generation=2)
    count = ledger.looks(A.item_ids)
    assert (count.looks, count.refused, count.candidates) == (0, 1, 0)
    with pytest.raises(SelectionLeakError, match="held-out"):  # the scores exist: no decision after them
        ledger.record("L", "sel", "e2", sc(S, 1), decision="accept", generation=2)


def test_a_refused_audit_blocks_the_switch_to_the_audited_model(ledger):
    """audit(e2) refused -> accept e2 -> audit(e2) must not end as an unbiased result."""
    ledger.record("L", "sel", "e1", sc(S, 1), decision="accept", generation=1)
    ledger.record("L", "sel", "e2", sc(S, 1), decision="reject", generation=2)
    start = ("base", sc(A, 0))
    with pytest.raises(SelectionLeakError, match="current incumbent"):
        ledger.audit("L", "aud", start=start, final=("e2", sc(A, 1)))
    again = SelectionLedger(ledger.path)
    for decision in ("accept", "incumbent"):
        with pytest.raises(SelectionLeakError, match="held-out"):
            again.record("L", "sel", "e2", sc(S, 1), decision=decision, generation=3)
    # the corrected call is possible, but carries the earlier scoring in its label
    report = again.audit("L", "aud", start=start, final=("e1", sc(A, 1)))
    assert report.earlier_looks == 1 and "only if" in report.audit_label
    # another loop is not blocked, but its audit on these items counts all earlier scorings
    again.open_loop("M", metric="acc")
    again.record("M", "sel", "base", sc(S, 0), decision="incumbent", generation=0)
    again.record("M", "sel", "e2", sc(S, 1), decision="accept", generation=1)
    assert again.audit("M", "aud", start=start, final=("e2", sc(A, 1))).earlier_looks == 2


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"final": ("e1", {"a0": 1.0})}, "exactly the items"),
        ({"final": ("e1", {**sc(A, 1), "zz": 1.0})}, "exactly the items"),
        ({"final": ("e1", sc(A, math.inf))}, "finite"),
        ({"start": ("e1", sc(A, 0))}, "current incumbent"),
        ({"secondary": {"acc": (sc(A, 0), sc(A, 1))}}, "primary metric"),
        ({"loop": "typo"}, "unknown loop"),
        ({"loop": "empty"}, "no recorded start"),
    ],
)
def test_every_refused_audit_is_counted(ledger, changes, error):
    ledger.open_loop("empty", metric="acc")
    ledger.record("L", "sel", "e1", sc(S, 1), decision="accept", generation=1)
    ok = {"loop": "L", "split_id": "aud", "start": ("base", sc(A, 0)), "final": ("e1", sc(A, 1))}
    with pytest.raises((LedgerError, ValueError), match=error):
        ledger.audit(**{**ok, **changes})
    assert ledger.audit(**ok).earlier_looks == 1


def test_test_scores_cannot_decide_and_end_the_selection(ledger):
    ledger.record("L", "sel", "e1", sc(S, 1), decision="accept", generation=1)
    ledger.record("L", "tst", "e1", sc(T, 1), decision=None, generation=1)
    ledger.record("L", "sel", "e1", sc(S, 1), decision=None, generation=1)  # looking is still allowed
    for decision in ("incumbent", "accept", "reject"):
        with pytest.raises(SelectionLeakError, match="held-out"):
            SelectionLedger(ledger.path).record("L", "sel", "e2", sc(S, 1), decision=decision, generation=2)
    ledger.open_loop("M", metric="acc")  # another loop is not affected
    ledger.record("M", "sel", "base", sc(S, 0), decision="incumbent", generation=0)
    ledger.record("M", "sel", "e2", sc(S, 1), decision="accept", generation=1)
    with pytest.raises(SelectionLeakError, match="test split"):
        ledger.record("M", "tst", "e3", sc(T, 1), decision="accept", generation=2)


def test_a_test_look_weakens_a_later_audit_on_that_split(ledger):
    pair = {"start": ("base", sc(T, 0)), "final": ("base", sc(T, 1))}
    ledger.record("L", "tst", "base", sc(T, 0), decision=None, generation=0)
    report = ledger.audit("L", "tst", **pair)
    assert report.earlier_looks == 1 and "only if" in report.audit_label
    ledger.record("L", "tst", "base", sc(T, 0), decision=None, generation=0)
    assert ledger.report("L").earlier_looks == 1  # looks after the audit do not change it


def test_audit_is_one_shot_ends_the_loop_and_must_use_start_and_incumbent(ledger):
    ledger.record("L", "sel", "e1", sc(S, 1), decision="accept", generation=1)
    ledger.record("L", "sel", "e2", sc(S, 0), decision="reject", generation=2)
    ok = {"start": ("base", sc(A, 0)), "final": ("e1", sc(A, [1, 1, 0, 0, 1, 1, 0, 1]))}
    before = ledger.path.read_bytes()
    with pytest.raises(SelectionLeakError, match="selection split"):
        ledger.audit("L", "sel", start=("base", sc(S, 0)), final=("e1", sc(S, 1)))
    assert ledger.path.read_bytes() == before
    report = ledger.audit("L", "aud", **ok)
    assert report.result.estimate == pytest.approx(5 / 8) and report.earlier_looks == 0
    with pytest.raises(SelectionLeakError, match="once"):
        ledger.audit("L", "aud", **ok)
    with pytest.raises(SelectionLeakError, match="held-out"):
        ledger.record("L", "sel", "e3", sc(S, 1), decision="accept", generation=3)


def test_selection_numbers_are_refused_as_results(ledger):
    ledger.record("L", "sel", "e1", sc(S, 1), decision="accept", generation=1)
    report = ledger.report("L")
    with pytest.raises(NotAResultError, match="optimistic"):
        _ = report.result
    assert report.self_reported_gain == 1.0
    assert "optimistic, not a result" in report.statement and "no audit" in report.statement
    for items in (S.item_ids, ("a0", "s0"), ("a0", "unknown")):
        with pytest.raises(NotAResultError):
            ledger.assert_reportable(items)
    ledger.assert_reportable(A.item_ids + T.item_ids)
    with pytest.raises(NotAResultError):
        ledger.audit_across_loops(["L"])
    with pytest.raises(ValueError, match="no items"):
        ledger.assert_reportable([])


def test_the_start_is_not_a_candidate(ledger):
    ledger.record("L", "sel", "e1", sc(S, 1), decision="accept", generation=1)
    for decision in ("accept", "reject"):
        with pytest.raises(LedgerError, match="start or the incumbent"):
            ledger.record("L", "sel", "base", sc(S, 0), decision=decision, generation=2)
    ledger.record("L", "sel", "base", sc(S, 0), decision="incumbent", generation=2)  # going back is allowed


def test_looks_refuses_strings_and_unknown_items(ledger):
    assert ledger.looks(["s0"]).looks == 1 and ledger.looks(["a0"]).looks == 0
    for query in (ledger.looks, ledger.assert_reportable):
        with pytest.raises(TypeError, match="one string"):
            query("s0")
    with pytest.raises(LedgerError, match="1 items are not registered"):
        ledger.looks(["s0", "typo"])


def test_bad_records_are_refused_without_writing(ledger):
    before = ledger.path.read_bytes()
    for kwargs, error in (
        ({"scores": {"s0": 1.0}}, LedgerError),  # other items than the incumbent
        ({"scores": {**sc(S, 1), "zz": 1.0}}, LedgerError),
        ({"scores": sc(S, math.nan)}, ValueError),
        ({"scores": {**sc(S, 1), "s0": 1e300}, "decision": None}, ValueError),  # its square overflows
        ({"scores": {}}, LedgerError),
        ({"candidate_id": "base"}, LedgerError),
        ({"decision": "maybe"}, ValueError),
        ({"candidate_id": "e9", "decision": "incumbent"}, LedgerError),  # never accepted
        ({"loop": "nope"}, LedgerError),
        ({"split_id": "nope"}, LedgerError),
    ):
        base = {"loop": "L", "split_id": "sel", "candidate_id": "e1", "scores": sc(S, 1)}
        call = {**base, "decision": "accept", "generation": 1, **kwargs}
        with pytest.raises(error):
            ledger.record(**call)
    with pytest.raises(LedgerError, match="exists"):
        ledger.open_loop("L", metric="acc")
    with pytest.raises(LedgerError, match="opened with"):
        ledger.open_loop("L", metric="other", resume=True)
    with pytest.raises(LedgerError, match="opened with"):
        ledger.open_loop("L", metric="acc", threshold=0.1, resume=True)
    ledger.open_loop("L", metric="acc", resume=True)
    assert ledger.path.read_bytes() == before


# ---------------------------------------------------------------------------------- persistence
def test_look_counts_survive_reload_and_match_an_independent_tally(tmp_path):
    rng = np.random.default_rng(0)
    path = tmp_path / "d" / "ledger.jsonl"
    tally = []
    for run in range(3):  # a new object per run, split registered under another name each time
        ledger = SelectionLedger(path)
        ledger.register(replace(S, split_id=f"sel{run}"))
        ledger.open_loop(f"L{run}", metric="m")
        ledger.record(f"L{run}", f"sel{run}", "base", sc(S, 0), decision="incumbent", generation=0)
        tally.append((run, "base", "incumbent"))
        for g in range(1, 6):
            decision: sel.Decision = "accept" if rng.random() < 0.5 else "reject"
            scores = sc(S, rng.integers(0, 2, 8))
            ledger.record(f"L{run}", f"sel{run}", f"e{g}", scores, decision=decision, generation=g)
            tally.append((run, f"e{g}", decision))
    count = SelectionLedger(path).looks(["s2"])
    assert count.looks == len(tally) == 18
    assert count.accepted == sum(d == "accept" for *_, d in tally)
    assert (count.decisions, count.candidates, count.loops, count.audits) == (15, 15, 3, 0)
    on_disk = [json.loads(x) for x in path.read_text().splitlines()]
    assert sum(e["event"] == "look" for e in on_disk) == 18
    # the hash chain, recomputed here from its documented definition
    prev = ""
    for e in on_disk:
        digest = e.pop("sha256")
        text = json.dumps(e, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        assert e["prev"] == prev and hashlib.sha256(text.encode()).hexdigest() == digest
        prev = digest
    assert SelectionLedger(path).head == prev


def test_edits_and_deletions_are_detected(ledger, tmp_path):
    ledger.record("L", "sel", "e1", sc(S, 1), decision="reject", generation=1)
    ledger.record("L", "sel", "e2", sc(S, 1), decision="accept", generation=2)
    head, lines = ledger.head, ledger.path.read_bytes().splitlines(keepends=True)
    copy = tmp_path / "copy.jsonl"

    def reopen(content: list[bytes]) -> SelectionLedger:
        copy.write_bytes(b"".join(content))
        return SelectionLedger(copy)

    assert reopen(lines).head == head
    edited = lines[-2].replace(b'"reject"', b'"accept"')
    assert edited != lines[-2]

    def chained(line: bytes, **changes) -> bytes:  # an edit whose own hash was recomputed
        event = {**json.loads(line), **changes}
        event.pop("sha256")
        text = json.dumps(event, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return json.dumps({**event, "sha256": hashlib.sha256(text.encode()).hexdigest()}).encode() + b"\n"

    forged = chained(lines[-2], scores=[0.5] * 8)
    assert reopen([*lines[:-1], chained(lines[-1])]).head == head  # null: the helper itself is right
    for bad in (
        [*lines[:-2], lines[-1]],  # a look removed
        [*lines[:-2], forged, lines[-1]],
        [*lines[:-2], edited, lines[-1]],
        [*lines[:-2], lines[-1], lines[-2]],
        [*lines[:-1], b"{}\n"],
        [*lines[:-1], lines[-1].replace(b'"e2"', b'"e3"')],  # only the record's own hash can show this
        [*lines[:-1], lines[-1][:-5]],  # torn write
        [*lines[:-1], lines[-1][:-1]],  # only the line end is missing: the next record would run into it
        [*lines[:-1], chained(lines[-1], seq=99)],  # valid hash and predecessor, wrong position
        [*lines[:-1], chained(lines[-1], loop="nope")],
    ):
        with pytest.raises(LedgerError):
            reopen(bad)
    # a cut-off tail is only visible to an open ledger or through the stored head (documented limit)
    assert reopen(lines[:-1]).head != head
    ledger.path.write_bytes(b"".join(lines[:-1]))
    with pytest.raises(LedgerError, match="shorter"):
        ledger.looks(["s0"])


def test_reading_a_file_back_runs_no_statistics(ledger, monkeypatch):
    """A later failure in the statistics must not lock every run out of the shared file."""
    ledger.record("L", "sel", "e1", sc(S, [1, 0] * 4), decision="accept", generation=1)
    report, before = ledger.report("L"), ledger.path.read_bytes()

    def broken(*args, **kwargs):
        raise ValueError("statistics failed")

    monkeypatch.setattr(sel, "crossed_paired_test", broken)
    again = SelectionLedger(ledger.path)
    assert again.report("L") == report
    with pytest.raises(ValueError, match="statistics failed"):
        again.record("L", "sel", "e2", sc(S, 1), decision="accept", generation=2)
    assert ledger.path.read_bytes() == before


def test_largest_allowed_scores_can_be_recorded_and_audited(ledger):
    big = sel.MAX_ABS_SCORE
    ledger.record("L", "sel", "e1", sc(S, [-big, big] * 4), decision="accept", generation=1)
    report = ledger.audit("L", "aud", start=("base", sc(A, 0)), final=("e1", sc(A, [big, -big, big, 0] * 2)))
    json.dumps(report.to_dict(), allow_nan=False)
    assert report.commits[0].noise_se > 0 and report.result.status == "ok"


def test_memory_per_look_does_not_grow_with_the_split(ledger):
    wide = EvalSplit("wide", "select", tuple(f"item{i}" for i in range(2000)))
    ledger.register(wide)
    for g in range(40):
        ledger.record("L", "wide", f"c{g}", sc(wide, g + 0.5), decision=None, generation=g)
        part = {i: 0.5 for i in wide.item_ids[:1000]}
        ledger.record("L", "wide", f"p{g}", part, decision=None, generation=g)
    tracemalloc.start()
    try:
        SelectionLedger(ledger.path)  # warm-up of lazy caches
        base = tracemalloc.get_traced_memory()[0]
        kept = SelectionLedger(ledger.path)
        used = tracemalloc.get_traced_memory()[0] - base
    finally:
        tracemalloc.stop()
    assert kept.looks(["item0"]).looks == 80 and kept.looks(["item1500"]).looks == 40
    assert used / 80 < 20_000  # one frozenset of 2000 ids alone is over 100 kB


def test_failed_write_leaves_no_torn_record(ledger, monkeypatch):
    before, real = ledger.path.read_bytes(), os.write

    calls = []

    def full_disk(fd: int, data: bytes) -> int:
        calls.append(len(data))
        if len(calls) > 1:
            raise OSError("disk full")
        return real(fd, data[:20])

    monkeypatch.setattr(sel.os, "write", full_disk)
    with pytest.raises(OSError, match="disk full"):
        ledger.record("L", "sel", "e1", sc(S, 1), decision="accept", generation=1)
    monkeypatch.undo()
    assert ledger.path.read_bytes() == before
    ledger.record("L", "sel", "e1", sc(S, 1), decision="accept", generation=1)
    assert SelectionLedger(ledger.path).looks(["s0"]).looks == 2


def _append_looks(path: str, name: str) -> None:
    real = os.write

    def slow_write(fd: int, data: Any) -> int:
        time.sleep(0.001)  # widen the window between reading the chain and extending it
        return real(fd, data)

    sel.os.write = slow_write  # this process only
    ledger = SelectionLedger(path)
    ledger.open_loop(name, metric="acc")
    for g in range(25):
        ledger.record(name, "sel", f"c{g}", sc(S, 0), decision=None, generation=g)


def test_concurrent_processes_keep_one_valid_chain(ledger):
    ctx = multiprocessing.get_context("fork")
    workers = [ctx.Process(target=_append_looks, args=(str(ledger.path), f"P{i}")) for i in range(3)]
    for w in workers:
        w.start()
    for w in workers:
        w.join(60)
    assert [w.exitcode for w in workers] == [0, 0, 0]
    assert ledger.looks(["s0"]).looks == SelectionLedger(ledger.path).looks(["s0"]).looks == 1 + 75


# ---------------------------------------------------------------------------------- report
def test_self_reported_gain_is_the_sum_of_accepted_gains(ledger):
    rng = np.random.default_rng(1)
    best, total, series = np.zeros(8), 0.0, []
    for g in range(1, 30):
        cand = rng.random(8)
        gain = cand.mean() - best.mean()
        accept = gain > 0
        ledger.record(
            "L", "sel", f"e{g}", sc(S, cand), decision="accept" if accept else "reject", generation=g
        )
        if accept:
            best, total = cand, total + gain
            series.append(total)
    report = ledger.report("L")
    assert report.self_reported_gain == pytest.approx(total) == pytest.approx(best.mean())
    assert (report.n_accepted, report.n_candidates, report.n_generations) == (len(series), 29, 29)
    # resuming from an older checkpoint drops the gains accepted after it, but not the looks
    accepted = [c.candidate_id for c in report.commits]
    again = SelectionLedger(ledger.path)
    again.record("L", "sel", accepted[1], sc(S, 0.4), decision="incumbent", generation=30)
    assert again.report("L").self_reported_gain == pytest.approx(series[1])
    # a re-score on other items is a look, not a gain
    again.register(EvalSplit("sel2", "select", ("n0", "n1")))
    again.record("L", "sel2", accepted[1], {"n0": 0.9, "n1": 0.9}, decision="incumbent", generation=30)
    again.record("L", "sel2", "z", {"n0": 1.0, "n1": 1.0}, decision="accept", generation=31)
    assert again.report("L").self_reported_gain == pytest.approx(series[1] + 0.1)
    assert again.report("L").selection_set.looks == 33


def test_audit_numbers_match_a_hand_computed_clustered_se(ledger):
    ledger.record("L", "sel", "e1", sc(S, [1, 1, 1, 1, 1, 1, 0, 0]), decision="accept", generation=1)
    start, final = np.array([0, 0, 1, 0, 1, 1, 0, 0.0]), np.array([1, 1, 1, 1, 0, 1, 0, 0.0])
    report = ledger.audit(
        "L",
        "aud",
        start=("base", sc(A, start)),
        final=("e1", sc(A, final)),
        secondary={"brier": (sc(A, 0.5), sc(A, 0.25))},
    )
    d = final - start
    sums = np.array([(d[i : i + 2] - d.mean()).sum() for i in range(0, 8, 2)])  # clusters of two
    se = math.sqrt(4 / 3 * (sums**2).sum()) / 8
    row = report.result
    assert row.estimate == pytest.approx(0.25) and row.se == pytest.approx(se)
    half = 3.182446305284263 * se  # t quantile 0.975 at 3 df
    assert (row.ci_low, row.ci_high) == pytest.approx((0.25 - half, 0.25 + half))
    assert report.overstatement == pytest.approx(0.75 - 0.25)
    assert report.overstatement_ci == pytest.approx((0.5 - half, 0.5 + half))
    assert report.secondary["brier"].estimate == pytest.approx(-0.25)
    assert f"SE {se:.4f}" in report.statement and report.audit_label == "unbiased but noisy"
    assert SelectionLedger(ledger.path).report("L") == report
    json.dumps(report.to_dict(), allow_nan=False)


def test_reused_audit_set_loses_the_unbiased_label(ledger):
    pair = {"start": ("base", sc(A, 0)), "final": ("base", sc(A, 0))}
    assert ledger.audit("L", "aud", **pair).earlier_looks == 0
    ledger.open_loop("M", metric="acc")
    ledger.record("M", "sel", "base", sc(S, 0), decision="incumbent", generation=0)
    second = ledger.audit("M", "aud", **pair)
    assert second.earlier_looks == 1 and "only if" in second.audit_label
    assert ledger.report("L").audit_label == "unbiased but noisy"


@pytest.mark.parametrize("same", [0.0, 1.0])
def test_zero_standard_error_is_not_printed_as_an_exact_result(ledger, same):
    ledger.record("L", "sel", "e1", sc(S, 1), decision="accept", generation=1)
    report = ledger.audit("L", "aud", start=("base", sc(A, 0)), final=("e1", sc(A, same)))
    assert report.result.status == "degenerate"
    assert "(SE not estimable)" in report.statement and "SE 0.0000" not in report.statement


def test_one_dominant_cluster_has_no_standard_error(ledger):
    big = EvalSplit("big", "audit", tuple(f"b{i}" for i in range(20)), ("g",) * 19 + ("h",))
    ledger.register(big)
    final = np.random.default_rng(0).integers(0, 2, 20)
    report = ledger.audit("L", "big", start=("base", sc(big, 0)), final=("base", sc(big, final)))
    assert report.result.se is None and "(SE not estimable)" in report.statement


def test_equal_contents_share_a_cluster_in_the_audit(ledger):
    ids, values = tuple(f"c{i}" for i in range(12)), np.random.default_rng(0).random(12)
    by_content = EvalSplit("by_content", "audit", ids, content_hashes=tuple(f"h{i // 3}" for i in range(12)))
    ledger.register(by_content)
    got = ledger.audit(
        "L", "by_content", start=("base", sc(by_content, 0)), final=("base", sc(by_content, values))
    )
    sums = (values - values.mean()).reshape(4, 3).sum(axis=1)
    assert got.result.se == pytest.approx(math.sqrt(4 / 3 * (sums**2).sum()) / 12)


def test_audit_across_loops_refuses_mixed_splits_metrics_and_duplicates(ledger):
    ledger.register(EvalSplit("aud2", "audit", tuple(f"b{i}" for i in range(8))))
    values = [0, 1, 0, 1, 1, 0, 0, 1]
    for name, metric, split in (
        ("x", "acc", "aud"),
        ("y", "acc", "aud2"),
        ("z", "f1", "aud"),
        ("w", "acc", "aud"),
    ):
        ledger.open_loop(name, metric=metric)
        ledger.record(name, "sel", "base", sc(S, 0), decision="incumbent", generation=0)
        items = A if split == "aud" else EvalSplit("_", "audit", tuple(f"b{i}" for i in range(8)))
        other = {"acc" if metric == "f1" else "f1": (sc(items, 0), sc(items, values))}
        pair = {"start": ("base", sc(items, 0)), "final": ("base", sc(items, values))}
        ledger.audit(name, split, **pair, secondary=other)
    assert ledger.audit_across_loops(["x", "w"]).n_seeds == 2
    assert ledger.audit_across_loops(["x", "z"], metric="f1").n_seeds == 2
    with pytest.raises(LedgerError, match="different splits"):
        ledger.audit_across_loops(["x", "y"])
    with pytest.raises(LedgerError, match="different splits or metrics"):
        ledger.audit_across_loops(["x", "z"])
    with pytest.raises(LedgerError, match="not audited in every loop"):
        ledger.audit_across_loops(["x", "w"], metric="nope")
    with pytest.raises(ValueError, match="duplicate"):
        ledger.audit_across_loops(["x", "x"])


def test_audit_across_loops_is_the_crossed_test(ledger):
    rng = np.random.default_rng(2)
    start, final = rng.integers(0, 2, (3, 8)).astype(float), rng.integers(0, 2, (3, 8)).astype(float)
    for k in range(3):
        ledger.open_loop(f"seed{k}", metric="acc")
        ledger.record(f"seed{k}", "sel", "base", sc(S, 0), decision="incumbent", generation=0)
        ledger.record(f"seed{k}", "sel", "e", sc(S, 1), decision="accept", generation=1)
        ledger.audit(f"seed{k}", "aud", start=("base", sc(A, start[k])), final=("e", sc(A, final[k])))
    arms = [ItemOutcomes(n, (0, 1, 2), A.item_ids, x, A.group_ids) for n, x in (("f", final), ("s", start))]
    expected = crossed_paired_test(*arms)
    got = ledger.audit_across_loops(["seed0", "seed1", "seed2"])
    assert got.crossed == expected.crossed and got.v_union == expected.v_union
    with pytest.raises(NotAResultError):
        ledger.audit_across_loops(["seed0", "L"])


def test_greedy_loop_on_a_null_effect_overstates_and_the_audit_does_not(tmp_path, monkeypatch):
    """100 loops of 10 useless edits on 16 reused items: only the selection-set number shows a gain."""
    monkeypatch.setattr(sel.os, "fsync", lambda fd: None)
    rng = np.random.default_rng(3)
    ledger = SelectionLedger(tmp_path / "l.jsonl")
    select = EvalSplit("s", "select", tuple(f"s{i}" for i in range(16)))
    audit = EvalSplit("a", "audit", tuple(f"a{i}" for i in range(64)))
    ledger.register(select)
    ledger.register(audit)
    reported, audited, on_selection_set = [], [], []
    for r in range(100):
        name = f"L{r}"
        ledger.open_loop(name, metric="acc")
        ledger.record(name, "s", "e0", sc(select, 0.5), decision="incumbent", generation=0)
        incumbent, best = "e0", 0.5
        for g in range(1, 11):
            y = rng.random(16) < 0.5  # every candidate has true accuracy 0.5
            decision: sel.Decision = "accept" if y.mean() > best else "reject"
            ledger.record(name, "s", f"e{g}", sc(select, y), decision=decision, generation=g)
            if decision == "accept":
                incumbent, best = f"e{g}", y.mean()
        a0, a1 = rng.random(64) < 0.5, rng.random(64) < 0.5
        report = ledger.audit(name, "a", start=("e0", sc(audit, a0)), final=(incumbent, sc(audit, a1)))
        reported.append(report.self_reported_gain)
        audited.append(report.result.estimate)
        on_selection_set.append(best - 0.5)

    def looks_unbiased(x) -> bool:
        return abs(np.mean(x)) < 4 * np.std(x, ddof=1) / math.sqrt(len(x))

    assert looks_unbiased(audited)
    assert not looks_unbiased(on_selection_set)  # an "audit" on the selection set fails the same check
    assert reported == pytest.approx(on_selection_set) and np.mean(reported) > 0.1


# ---------------------------------------------------------------------------------- formulas
def test_acceptance_overstatement_matches_the_paper_and_simulation():
    assert acceptance_overstatement(2.0, -2.0) == pytest.approx(2 * 1.525135, rel=1e-6)  # "1.53e"
    assert acceptance_overstatement(1.0) == pytest.approx(math.sqrt(2 / math.pi))  # 0.80e
    rng = np.random.default_rng(0)
    for effect, threshold in ((0.0, 0.0), (-0.03, 0.0), (0.02, 0.01), (0.0, 0.05)):
        noise = rng.normal(0, 0.03, 400_000)
        kept = noise[effect + noise > threshold]
        mc = kept.std() / math.sqrt(kept.size)
        assert abs(kept.mean() - acceptance_overstatement(0.03, effect, threshold)) < 5 * mc
        assert kept.mean() > 10 * mc  # K = 1 is biased: eq. 2 would say 0
    # continuous where the asymptotic series takes over
    below, above = acceptance_overstatement(1.0, -29.999999), acceptance_overstatement(1.0, -30.000001)
    assert 0 < above - below < 1e-5
    with pytest.raises(ValueError, match="noise_se"):
        acceptance_overstatement(0.0)


def test_commit_reference_range_only_for_single_candidates(ledger):
    y = np.array([1, 1, 1, 0, 1, 0, 0, -1.0])
    ledger.record("L", "sel", "e1", sc(S, y), decision="accept", generation=1)
    ledger.record("L", "sel", "e2", sc(S, y + 1), decision="reject", generation=2)
    ledger.record(
        "L", "sel", "e3", sc(S, y + np.array([2, 1, 1, 0, 0, 0, 0, 0])), decision="accept", generation=2
    )
    one, two = ledger.report("L").commits
    se = y.std(ddof=1) / math.sqrt(8)
    assert one.noise_se == pytest.approx(se)
    assert one.reference == pytest.approx((0.797885 * se, 1.525135 * se), rel=1e-5)
    assert two.n_candidates == 2 and two.reference is None


def _se(values) -> float:
    return float(np.std(values, ddof=1)) / math.sqrt(len(values))


def test_candidates_are_counted_when_ids_repeat(ledger):
    """Six different models under one default id, with a restart in between."""
    rng = np.random.default_rng(0)
    for _ in range(5):
        ledger.record("L", "sel", "edit1", sc(S, rng.random(8)), decision="reject", generation=1)
    ledger = SelectionLedger(ledger.path)
    ledger.open_loop("L", metric="acc", resume=True)
    ledger.record("L", "sel", "edit1", sc(S, rng.random(8)), decision="accept", generation=1)
    report = ledger.report("L")
    assert (report.n_candidates, report.n_generations, report.selection_set.candidates) == (6, 1, 6)
    assert report.commits[0].n_candidates == 6 and report.commits[0].reference is None
    # going back to the start and accepting another "edit1" does not hide the first six
    ledger.record("L", "sel", "base", sc(S, 0), decision="incumbent", generation=0)
    ledger.record("L", "sel", "edit1", sc(S, rng.random(8)), decision="accept", generation=1)
    report = ledger.report("L")
    assert report.n_candidates == 7 and report.n_accepted == 2
    assert "7 candidate scorings in 1 generations" in report.statement
    assert all(c.reference is None for c in report.commits)


@pytest.mark.parametrize("winner_first", [False, True])
def test_undecided_losers_count_as_candidates(ledger, winner_first):
    def losers():
        for k in range(7):
            ledger.record("L", "sel", f"c{k}", sc(S, 0), decision=None, generation=1)

    winner = [1, 0, 1, 1, 0, 1, 0, 1]
    if not winner_first:
        losers()
    ledger.record("L", "sel", "w", sc(S, winner), decision="accept", generation=1)
    if winner_first:
        losers()
    report = ledger.report("L")
    assert report.n_candidates == report.commits[0].n_candidates == report.selection_set.candidates == 8
    assert report.commits[0].reference is None


def test_measuring_the_incumbent_again_is_not_a_candidate(ledger):
    winner = [1, 0, 1, 1, 0, 1, 0, 1]
    ledger.record("L", "sel", "e1", sc(S, winner), decision="accept", generation=1)
    ledger.record("L", "sel", "e1", sc(S, winner), decision=None, generation=1)
    ledger.record("L", "sel", "base", sc(S, 0), decision=None, generation=1)
    report = ledger.report("L")
    assert report.n_candidates == 1 and report.commits[0].reference is not None
    assert report.selection_set.looks == 4


def test_commit_reference_uses_the_declared_threshold(ledger):
    ledger.open_loop("H", metric="acc", threshold=0.5)
    ledger.record("H", "sel", "base", sc(S, 0), decision="incumbent", generation=0)
    y = np.array([1, 1, 1, 0, 1, 1, 0, 1.0])
    ledger.record("H", "sel", "e1", sc(S, y), decision="accept", generation=1)
    lower = y - np.array([1, 0, 0, 0, 1, 0, 0, 0])
    ledger.record("H", "sel", "e2", sc(S, lower), decision="accept", generation=2)  # gain -0.25
    report = ledger.report("H")
    first, second = report.commits
    noise = np.random.default_rng(0).normal(0, _se(y), 2_000_000)
    for got, effect in zip(first.reference, (0.0, -_se(y)), strict=True):
        kept = noise[effect + noise > 0.5]
        assert abs(kept.mean() - got) < 5 * kept.std() / math.sqrt(kept.size)
    assert second.gain == -0.25 and second.n_candidates == 1 and second.noise_se
    assert second.reference is None and report.n_accepted_below_threshold == 1
    assert "1 edits accepted below the declared threshold" in report.statement


def test_accepting_exactly_at_the_threshold_is_not_flagged(ledger):
    ledger.open_loop("H", metric="acc", threshold=0.3)
    ledger.record("H", "sel", "base", sc(S, 0.6), decision="incumbent", generation=0)
    y = 0.6 + 0.3 + np.array([0.1, -0.1] * 4)  # gain 0.3 up to rounding
    ledger.record("H", "sel", "e1", sc(S, y), decision="accept", generation=1)
    report = ledger.report("H")
    assert 0 < 0.3 - report.commits[0].gain < 1e-15  # the case is not trivial
    assert report.n_accepted_below_threshold == 0 and report.commits[0].reference is not None
    assert "below" not in report.statement


def test_expected_normal_max_against_published_values_and_simulation():
    published = {1: 0.0, 2: 1 / math.sqrt(math.pi), 4: 1.0294, 8: 1.4236, 16: 1.7660}  # 2612.35155, App. C
    for k, value in published.items():
        assert expected_normal_max(k) == pytest.approx(value, abs=5e-5)
    draws = np.random.default_rng(0).normal(size=(40_000, 200)).max(axis=1)
    assert abs(draws.mean() - expected_normal_max(200)) < 5 * draws.std() / 200


def test_best_of_k_components_against_brute_force():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 4, 10))
    pairs = [0.5 * np.var(g[j] - g[k], ddof=1) for g in x for j, k in itertools.combinations(range(4), 2)]
    got = best_of_k_overstatement(x)
    assert got.v_cc == pytest.approx(np.mean(pairs))
    parent = rng.normal(size=(3, 1, 10))
    shifted = best_of_k_overstatement(x - parent)
    assert shifted.v_cc == pytest.approx(got.v_cc) and best_of_k_overstatement(x[0]).n_candidates == 4
    with pytest.raises(ValueError, match="acceptance_overstatement"):
        best_of_k_overstatement(x[:, :1])
    assert best_of_k_overstatement(np.ones((3, 5))).overstatement == 0.0


@pytest.mark.parametrize("spread", [0.0, 0.1, 0.4])
def test_best_of_k_overstatement_predicts_the_simulated_winners_curse(spread):
    rng = np.random.default_rng(1)
    k, n, g = 6, 20, 6000
    true = rng.normal(0, spread, (g, k))
    scores = true[..., None] + rng.normal(size=(g, k, n)) + rng.normal(size=(g, 1, n))  # shared item noise
    measured = scores.mean(axis=2) - scores.mean(axis=(1, 2))[:, None]
    win = measured.argmax(axis=1)
    rows = np.arange(g)
    over = scores.mean(axis=2)[rows, win] - true[rows, win]
    predicted = best_of_k_overstatement(scores).overstatement
    assert abs(over.mean() - predicted) < 5 * over.std() / math.sqrt(g)
    assert predicted > 0.05


# ---------------------------------------------------------------------------------- cross-fitting
def _null_gains(rng, k=8, m=64):
    return rng.choice([-1.0, 0.0, 1.0], p=[0.25, 0.5, 0.25], size=(k, m))


def test_cross_fitted_score_is_unbiased_where_greedy_is_not():
    rng = np.random.default_rng(0)
    runs = [cross_fitted_winner(_null_gains(rng), seed=i) for i in range(6000)]

    def unbiased(x) -> bool:
        return abs(np.mean(x)) < 4 * np.std(x) / math.sqrt(len(x))

    score = np.array([r.score for r in runs])
    assert unbiased(score)
    greedy = [r.pooled_gain for r in runs]
    assert not unbiased(greedy) and np.mean(greedy) > 0.08
    agree = np.mean([r.agree for r in runs])
    assert agree < 1 / 8 + 4 * math.sqrt(1 / 8 * 7 / 8 / 6000)
    ratio = np.mean(score**2) / np.mean([r.score_a**2 for r in runs])
    assert 0.59 < ratio < 0.70  # 2612.35155, App. C: 0.645 at K = 8 in the Gaussian model


def test_cross_fitted_score_targets_the_average_true_gain_of_both_winners():
    rng = np.random.default_rng(1)
    true = np.array([0.3, 0.1, 0.0, -0.2])
    err = []
    for i in range(6000):
        r = cross_fitted_winner(true[:, None] + rng.normal(size=(4, 20)), seed=i)
        err.append(r.score - 0.5 * (true[r.winner_a] + true[r.winner_b]))
    assert abs(np.mean(err)) < 4 * np.std(err) / math.sqrt(len(err))


def test_cross_fit_against_enumeration_of_every_half_split():
    """Whatever half the seed draws, the result must be the definition's value for SOME half split."""
    d = np.random.default_rng(5).normal(size=(3, 6))
    possible = set()
    for half in itertools.combinations(range(6), 3):
        other = [i for i in range(6) if i not in half]
        a, b = d[:, half].mean(axis=1), d[:, other].mean(axis=1)
        ka, kb = int(a.argmax()), int(b.argmax())
        possible.add((ka, kb, round(b[ka], 9), round(a[kb], 9)))
    seen = set()
    for seed in range(400):
        r = cross_fitted_winner(d, seed=seed)
        seen.add((r.winner_a, r.winner_b, round(r.score_a, 9), round(r.score_b, 9)))
        assert r.score == pytest.approx((r.score_a + r.score_b) / 2)
        if r.agree:
            assert r.score == pytest.approx(d[r.winner_a].mean())
    assert seen == possible


def test_ties_are_broken_at_random_and_independently():
    same = np.tile(np.random.default_rng(0).choice([0.0, 0.1, 0.7], 10), (4, 1))
    runs = [cross_fitted_winner(same, seed=s) for s in range(2000)]
    for name in ("winner_a", "winner_b", "pooled_winner"):
        counts = np.bincount([getattr(r, name) for r in runs], minlength=4)
        assert np.all(np.abs(counts - 500) < 5 * math.sqrt(2000 * 0.25 * 0.75))
    assert abs(np.mean([r.agree for r in runs]) - 0.25) < 5 * math.sqrt(0.25 * 0.75 / 2000)


def test_cross_fit_needs_two_candidates_and_an_even_batch():
    for shape in ((1, 8), (3, 7), (3, 0)):
        with pytest.raises(ValueError, match="K >= 2"):
            cross_fitted_winner(np.zeros(shape), seed=0)
