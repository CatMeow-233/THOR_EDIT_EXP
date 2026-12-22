"""Leakage audit: the real datasets_400 leak, false-positive control, and independent references."""

from __future__ import annotations

import itertools
import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from research_rl.evaluation import leakage
from research_rl.evaluation.leakage import (
    LeakItem,
    LeakSelfTestError,
    audit_dataset,
    cue_baselines,
    default_cues,
    group_disjoint_split,
    lexical_overlap,
    residual_accuracy,
    skeleton,
    skeleton_ids,
    template_overlap,
)


def _clean(n: int, rng: random.Random, labels: str = "ABCD", start: int = 0) -> list[LeakItem]:
    """Two templates, a printed serial number, and labels drawn independently of everything."""
    return [
        LeakItem(
            id=f"item-{start + i:05d}",
            prompt=(
                f"[TASK #{start + i:04d}] add {rng.randint(10, 99)} and {rng.randint(10, 99)}.\nAnswer:"
                if rng.random() < 0.5
                else f"[TASK #{start + i:04d}] take {rng.randint(1, 99)} from {rng.randint(100, 999)}.\nCode:"
            ),
            answer=rng.choice(labels),
        )
        for i in range(n)
    ]


def _relabel(items, answers) -> list[LeakItem]:
    return [LeakItem(x.id, x.prompt, a) for x, a in zip(items, answers)]


def _column_cues(train_cols, eval_cols):
    """Cues that read precomputed columns; items carry their split in the id."""

    def make(a, b):
        return lambda item, position: (a if item.id == "t" else b)[position]

    return {f"c{j}": make(a, b) for j, (a, b) in enumerate(zip(train_cols, eval_cols))}


def _columns_pair(y_train, y_eval):
    return [LeakItem("t", "p", y) for y in y_train], [LeakItem("e", "p", y) for y in y_eval]


# ---------------------------------------------------------------------------------- the real leak
@pytest.fixture(scope="module")
def dataset_400():
    from research_rl.c1_advisor_baselines.datasets_400 import build_dataset_400

    return build_dataset_400(seed=2026042)


@pytest.mark.parametrize("train_name, eval_name", [("train_A", "test_A"), ("cal_B", "test_B")])
def test_detects_serial_leak_that_the_overlap_guard_misses(dataset_400, train_name, eval_name):
    splits, _, old_guard = dataset_400
    train, held_out = splits[train_name], splits[eval_name]
    assert old_guard["all_pairs_zero_overlap"] is True

    # Independent recomputation: read the serial from the header with plain string operations.
    def serial(x):
        return int(x.prompt.split("#")[1][:4])

    table = {serial(x) % 8: x.answer for x in train}
    assert all(table[serial(x) % 8] == x.answer for x in held_out)
    majority = Counter(x.answer for x in train).most_common(1)[0][0]

    report = audit_dataset(train, held_out)
    leak = report.cues["prompt_int0%8"]
    assert leak.accuracy == 1.0 and leak.flagged and leak.p_adjusted == 1 / 1000
    assert report.cues.best_cue == "prompt_int0%8"
    assert not report.cues["prompt_int0%7"].flagged
    assert report.cues.constant_accuracy <= max(Counter(x.answer for x in held_out).values()) / len(held_out)
    assert majority in {x.answer for x in held_out}
    assert "does not show that a model uses it" in report.statement
    json.dumps(report.to_dict())

    # Nobody can be scored "beyond the cue" here.
    residual = residual_accuracy(np.ones(len(held_out)), leak.correct)
    assert residual.residual_accuracy is None and "cannot separate" in residual.statement


LAYOUTS = {
    "header": "[TASK #{i:04d}] add {a} and {b}.",
    "system line": "You are a careful assistant.\n[TASK #{i:04d}] add {a} and {b}.",
    "numbers before": "Use 5 steps and 3 tries. Question {i}: add {a} and {b}.",
    "trailing": "add {a} and {b}.\n(item {i})",
    "middle": "1 2 3 4\n(item {i})\n5 6",
}


def _printed_serial(layout: str) -> tuple[list[LeakItem], list[LeakItem]]:
    """Label = serial % 8; shuffled rows and digit-free ids, so that only the prompt can leak it."""
    rng = random.Random(0)

    def split(serials):
        rows = [
            LeakItem(
                "".join(rng.choices("ghijk", k=12)),
                layout.format(i=i, a=rng.randint(10, 99), b=rng.randint(10, 99)),
                "ABCDEFGH"[i % 8],
            )
            for i in serials
        ]
        return rng.sample(rows, len(rows))

    return split(range(400)), split(range(400, 550))


@pytest.mark.parametrize("name", [n for n in LAYOUTS if n != "middle"])
def test_serial_leak_is_found_wherever_the_serial_is_printed(name):
    top = cue_baselines(*_printed_serial(LAYOUTS[name])).flagged[0]
    assert top.accuracy == 1.0 and top.name.startswith("prompt_int") and top.name.endswith("%8")


def test_prompt_ints_extends_the_documented_coverage():
    train, held_out = _printed_serial(LAYOUTS["middle"])  # four integers before it, two after it
    assert cue_baselines(train, held_out).flagged == ()
    assert cue_baselines(train, held_out, default_cues(prompt_ints=[4])).flagged[0].name == "prompt_int4%8"


def test_dataset_400_leak_survives_a_system_line_shuffling_and_neutral_ids(dataset_400):
    rng = random.Random(0)

    def disguise(items):
        rows = [LeakItem("x", f"You are a careful assistant.\n{x.prompt}", x.answer) for x in items]
        return rng.sample(rows, len(rows))

    audit = cue_baselines(disguise(dataset_400[0]["train_A"]), disguise(dataset_400[0]["test_A"]))
    assert audit["prompt_int0%8"].accuracy == 1.0 and audit["prompt_int0%8"].flagged


def test_same_prompts_with_shuffled_labels_are_not_flagged(dataset_400):
    splits, _, _ = dataset_400
    rng = random.Random(0)
    train, held_out = (
        _relabel(splits[s], rng.sample([x.answer for x in splits[s]], len(splits[s])))
        for s in ("train_A", "test_A")
    )
    report = audit_dataset(train, held_out)
    assert report.flagged == ()
    assert "does not show that there is no leak" in report.statement
    # Template reuse is a property of the prompts, so it is still reported.
    assert report.templates.skeleton_item_share == 1.0


def test_template_overlap_of_dataset_400(dataset_400):
    splits, _, _ = dataset_400
    overlap = template_overlap(*([x.prompt for x in splits[s]] for s in ("train_A", "test_A")))
    assert overlap.exact_text_share == 0.0 and overlap.split_kind == "in-template"
    lexical = lexical_overlap(*([x.prompt for x in splits[s]] for s in ("train_A", "test_A")))
    assert sum(map(bool, lexical)) / len(lexical) < 0.05  # n-grams barely see it


# ---------------------------------------------------------------------------------- false positives
def test_family_wise_false_positive_rate_on_clean_data():
    """Max-statistic correction holds alpha; the uncorrected rule on the same data does not."""
    alpha, runs = 0.05, 200
    corrected = raw = strict = raw_strict = 0
    for seed in range(runs):
        rng = random.Random(seed)
        audit = cue_baselines(
            _clean(120, rng),
            _clean(80, rng, start=120),
            alpha=alpha,
            min_excess=0.0,
            n_permutations=199,
            seed=seed,
        )
        corrected += bool(audit.flagged)
        raw += any(c.p_value <= alpha and c.accuracy >= audit.constant_accuracy for c in audit.cues)
        # The default rule, alpha = 0.01 and excess >= 0.05, on the same audits.
        clear = [c for c in audit.cues if c.accuracy - audit.constant_accuracy >= 0.05]
        strict += any(c.p_adjusted <= 0.01 for c in clear)
        raw_strict += any(c.p_value <= 0.01 for c in clear)
    print(f"{corrected=} {raw=} {strict=} {raw_strict=} of {runs}")
    slack = 3 * math.sqrt(alpha * (1 - alpha) / runs)
    assert 0 < corrected / runs <= alpha + slack  # controlled, but not a test that never fires
    assert raw / runs > 0.5
    assert strict / runs <= 0.01 + 3 * math.sqrt(0.01 * 0.99 / runs)
    assert raw_strict / runs > 0.1


def test_single_cue_p_values_are_valid_and_not_degenerate():
    p = []
    for seed in range(400):
        g = np.random.default_rng(seed)
        train, held_out = _columns_pair(g.choice(list("ABC"), 90), g.choice(list("ABC"), 60))
        cues = _column_cues([g.integers(0, 6, 90).tolist()], [g.integers(0, 6, 60).tolist()])
        p.append(cue_baselines(train, held_out, cues, n_permutations=199, seed=seed)["c0"].p_value)
    for level in (0.05, 0.1, 0.25, 0.5):
        rate = np.mean(np.array(p) <= level)
        assert rate <= level + 3 * math.sqrt(level * (1 - level) / 400)
        assert rate >= level / 3


def test_replicated_items_need_group_permutation():
    """12 independent questions with 10 paraphrases each, cue = question template, labels random."""
    flags = {"items": 0, "groups": 0}
    runs = 150
    for seed in range(runs):
        g = np.random.default_rng(seed)
        groups = np.repeat(np.arange(12), 10)
        train, held_out = _columns_pair(g.choice(list("AB"), 80), g.choice(list("AB"), 12)[groups])
        cues = _column_cues([g.integers(0, 4, 80).tolist()], [g.integers(0, 4, 12)[groups].tolist()])
        for name, eval_groups in (("items", None), ("groups", groups.tolist())):
            audit = cue_baselines(
                train, held_out, cues, eval_groups=eval_groups, alpha=0.05, min_excess=0.0, n_permutations=199
            )
            flags[name] += bool(audit["c0"].p_value <= 0.05)
    assert flags["groups"] / runs <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / runs)
    assert flags["items"] / runs > 0.2


def test_eval_groups_with_mixed_labels_are_rejected():
    train, held_out = _columns_pair("ABAB", "ABAB")
    with pytest.raises(ValueError, match="one label per group"):
        cue_baselines(train, held_out, eval_groups=[0, 0, 1, 1])


# ---------------------------------------------------------------------------------- exact references
@pytest.mark.parametrize("grouped", [False, True])
def test_p_values_match_full_enumeration(grouped):
    y_train = list("AAABBBCCAB")
    x_train = [[0, 0, 0, 1, 1, 1, 2, 2, 2, 0], [0, 1, 0, 1, 0, 1, 0, 1, 2, 2]]
    groups = [0, 0, 1, 2, 3, 4, 5] if grouped else list(range(7))
    y_eval = list("AABCBAC") if grouped else list("AABCBAB")
    x_eval = [[0, 0, 1, 2, 1, 0, 1], [1, 1, 1, 0, 1, 0, 7]]

    def predict(column, value):
        votes = Counter(y for x, y in zip(column, y_train) if x == value) or Counter(y_train)
        return min(votes, key=lambda y: (-votes[y], y))

    pred = [[predict(a, v) for v in b] for a, b in zip(x_train, x_eval)]
    observed = [sum(p == y for p, y in zip(row, y_eval)) for row in pred]
    group_label = {g: y for g, y in zip(groups, y_eval)}
    single, joint, total = [0, 0], [0, 0], 0
    for perm in itertools.permutations(group_label.values()):
        hits = [sum(p == perm[g] for p, g in zip(row, groups)) for row in pred]
        total += 1
        for c in range(2):
            single[c] += hits[c] >= observed[c]
            joint[c] += max(hits) >= observed[c]

    n_perm = 20_000
    train, held_out = _columns_pair(y_train, y_eval)
    audit = cue_baselines(
        train,
        held_out,
        _column_cues(x_train, x_eval),
        eval_groups=groups,
        n_permutations=n_perm,
        family_size=2,
    )
    for c in range(2):
        cue = audit[f"c{c}"]
        assert cue.accuracy == observed[c] / 7
        assert cue.correct.tolist() == [p == y for p, y in zip(pred[c], y_eval)]
        for got, count, factor in ((cue.p_value, single[c], 1), (cue.p_adjusted, joint[c], 2)):
            exact = count / total
            tolerance = 4 * math.sqrt(exact * (1 - exact) / n_perm) + 2 / n_perm
            assert got == pytest.approx(min(1.0, factor * exact), abs=factor * tolerance)
    assert audit["c0"].p_value < audit["c1"].p_value


def _with_hits(k: int, n: int = 40):
    """One cue that is right on exactly ``k`` of ``n`` eval items; the constant baseline is 1/2."""
    y_train, y_eval = "AB" * 20 + "C", "AB" * (n // 2)
    train, held_out = _columns_pair(y_train, y_eval)
    # Misses predict the other label or, every third time, C: otherwise all null counts have one parity.
    column = [y if i < k else "C" if i % 3 == 0 else "BA"[i % 2] for i, y in enumerate(y_eval)]
    return train, held_out, _column_cues([list(y_train)], [column])


@pytest.mark.parametrize("family_size", [1, 5])
def test_critical_accuracy_is_the_exact_flag_threshold(family_size):
    distance = set()
    for k, seed in itertools.product(range(20, 41), range(5)):
        audit = cue_baselines(*_with_hits(k), min_excess=0.0, family_size=family_size, seed=seed)
        assert audit["c0"].accuracy == k / 40
        assert audit["c0"].flagged == (k / 40 >= audit.critical_accuracy)
        distance.add(k - round(40 * audit.critical_accuracy))
    assert {-1, 0} <= distance  # both sides of the threshold were visited


def test_min_excess_is_inclusive():
    assert cue_baselines(*_with_hits(30), alpha=0.05, min_excess=0.25)["c0"].flagged
    assert not cue_baselines(*_with_hits(29), alpha=0.05, min_excess=0.25)["c0"].flagged
    assert cue_baselines(*_with_hits(40), min_excess=0.5)["c0"].flagged  # exactly enough headroom
    with pytest.raises(ValueError, match="no verdict possible"):
        cue_baselines(*_with_hits(40), min_excess=0.51)


def test_lookup_uses_train_majority_for_unseen_values_and_first_label_for_ties():
    train, held_out = _columns_pair("BABBB", "ABBA")
    audit = cue_baselines(train, held_out, _column_cues([[0, 0, 1, 1, 1]], [[0, 1, 9, 9]]))
    assert audit["c0"].correct.tolist() == [True, True, True, False]


def test_seed_controls_the_permutations():
    runs = [cue_baselines(*_with_hits(24), min_excess=0.0, seed=s).to_dict() for s in (0, 0, 1)]
    assert runs[0] == runs[1]
    assert runs[0]["cues"][0]["p_value"] != runs[2]["cues"][0]["p_value"]


def test_min_excess_blocks_significant_but_tiny_effects():
    y = np.array(list("AB") * 2000)
    x = np.where(np.random.default_rng(0).random(4000) < 0.06, y, "?")  # 6% of items reveal the label
    train, held_out = _columns_pair(y, y)
    cues = _column_cues([x.tolist()], [x.tolist()])
    assert cue_baselines(train, held_out, cues, min_excess=0.01)["c0"].flagged
    assert not cue_baselines(train, held_out, cues, min_excess=0.05)["c0"].flagged


# ---------------------------------------------------------------------------------- choice of best cue
def test_best_cue_is_chosen_on_train_not_on_eval():
    chosen, eval_best = [], []
    for seed in range(20):
        g = np.random.default_rng(seed)
        train, held_out = _columns_pair(g.choice(list("ABCD"), 100), g.choice(list("ABCD"), 100))
        cues = _column_cues(g.integers(0, 5, (200, 100)).tolist(), g.integers(0, 5, (200, 100)).tolist())
        audit = cue_baselines(train, held_out, cues, n_permutations=199)
        chosen.append(audit[audit.best_cue].accuracy)
        eval_best.append(max(c.accuracy for c in audit.cues))
    assert abs(np.mean(chosen) - 0.25) < 4 * math.sqrt(0.25 * 0.75 / 100 / 20)
    assert np.mean(eval_best) > 0.33


def test_train_groups_are_held_out_together():
    """A cue that identifies the group only memorises it: perfect in item folds, chance in group folds."""
    g = np.random.default_rng(0)
    groups = np.repeat(np.arange(60), 4)
    train, held_out = _columns_pair(g.choice(list("AB"), 60)[groups], "AB" * 20)
    cues = _column_cues([groups.tolist()], [list(range(40))])
    by_item = cue_baselines(train, held_out, cues)["c0"].train_cv_accuracy
    by_group = cue_baselines(train, held_out, cues, train_groups=groups.tolist())["c0"].train_cv_accuracy
    assert by_item > 0.95
    assert by_group < 0.65


def test_legitimate_cues_are_reported_with_reason_but_not_flagged():
    def items(n):
        return [LeakItem(str(i), f"op {'plus' if i % 2 else 'minus'}\nGo:", "AB"[i % 2]) for i in range(n)]

    cues = {"op": lambda x, _: x.prompt.split()[1], "words": lambda x, _: len(x.prompt.split())}
    assert [c.name for c in cue_baselines(items(40), items(40), cues).flagged] == ["op"]
    audit = cue_baselines(items(40), items(40), cues, legitimate={"op": "the operator defines the task"})
    assert audit.flagged == () and audit.best_cue == "words"
    assert audit["op"].accuracy == 1.0 and audit["op"].legitimate == "the operator defines the task"
    assert audit["op"].predictive and not audit["words"].predictive
    exempt = "Declared legitimate and predictive: op (1.000, reason: the operator defines the task)."
    assert audit.statement.startswith("None of the 1 listed cues not declared legitimate predicts")
    assert audit.statement.endswith(exempt)
    # Also next to a flag, and only for exempt cues that do predict the label.
    both = cue_baselines(
        items(40),
        items(40),
        {"copy": cues["op"], **cues},
        legitimate={"op": "the operator defines the task", "words": "harmless"},
    )
    assert both.statement.startswith("1 of 1 listed cues not declared legitimate predict the label")
    assert both.statement.endswith(exempt) and "harmless" not in both.statement
    with pytest.raises(ValueError, match="written reason"):
        cue_baselines(items(40), items(40), cues, legitimate={"op": " "})
    with pytest.raises(ValueError, match="not in the cue family"):
        cue_baselines(items(40), items(40), cues, legitimate={"typo": "x"})


def test_unreachable_alpha_is_an_error_not_a_pass():
    train, held_out = _columns_pair("AB" * 20, "AB" * 20)
    assert cue_baselines(train, held_out, alpha=0.01, n_permutations=99).flagged  # smallest p is 1/100
    with pytest.raises(ValueError, match="can never reach"):
        cue_baselines(train, held_out, alpha=0.01, n_permutations=98)


def test_dominant_label_is_no_verdict_instead_of_a_clean_result():
    items = [LeakItem("x", f"{'bad' if i % 25 == 0 else 'ok'} go", "NY"[i % 25 == 0]) for i in range(500)]
    for audit in (cue_baselines, audit_dataset):
        with pytest.raises(ValueError, match=r"constant baseline scores 0\.960"):
            audit(items, items)
    assert "first_token" in audit_dataset(items, items, min_excess=0.01).flagged  # headroom 0.04


def test_too_few_items_is_reported_as_no_verdict():
    train, held_out = _columns_pair("AB" * 20, "AB" * 2)
    audit = cue_baselines(train, held_out, _column_cues([list("AB" * 20)], [list("AB" * 2)]))
    assert audit["c0"].accuracy == 1.0 and audit.flagged == () and audit.critical_accuracy > 1
    assert audit.statement.startswith("No verdict")


@pytest.mark.parametrize(
    "cue, make",
    [
        ("id_int-1%3", lambda i, k: (f"x-{3 * i + k}", "Q\nA:")),
        ("id_int-2%3", lambda i, k: (f"x-{3 * i + k}-9", "Q\nA:")),
        ("id_skeleton", lambda i, k: (f"{'abc'[k]}-{i}", "Q\nA:")),
        ("prompt_int1%3", lambda i, k: (str(i), f"T7 #{3 * i + k}\nA:")),
        ("prompt_int3%3", lambda i, k: (str(i), f"use 1 2 3 #{3 * i + k} 7 8 9\nA:")),
        ("prompt_int-1%3", lambda i, k: (str(i), f"1 2 3 4 5 6 7\n#{3 * i + k}")),
        ("prompt_int-2%3", lambda i, k: (str(i), f"1 2 3 4 5 6 7\n#{3 * i + k} of 9")),
        ("chars", lambda i, k: (str(i), "Q" * (k + 1))),
        ("words", lambda i, k: (str(i), "Q " * (k + 1))),
        ("lines", lambda i, k: (str(i), "Q" + "\n" * k + "Q")),
        ("first_char", lambda i, k: (str(i), f"{'abc'[k]}{i} go")),
        ("last_char", lambda i, k: (str(i), f"go {i}{'abc'[k]}")),
        ("first_token", lambda i, k: (str(i), f"{k} go")),
        ("last_token", lambda i, k: (str(i), f"go {k}")),
        ("skeleton", lambda i, k: (str(i), f"go {i}\n{'abc'[k]} {i}\nend")),
        ("first_line", lambda i, k: (str(i), f"go {'abc'[k]} {i}\nend {i}")),
        ("last_line", lambda i, k: (str(i), f"go {i}\n{'abc'[k]} {i} end")),
        ("metadata:src", lambda i, k: (str(i), "Q")),
    ],
)
def test_each_default_cue_finds_its_own_leak(cue, make):
    def items(n, seed):
        rng = random.Random(seed)
        out = []
        for i in range(n):
            k = rng.randrange(3)
            item_id, prompt = make(i, k)
            out.append(LeakItem(item_id, prompt, "XYZ"[k], {"src": k}))
        return out

    result = cue_baselines(items(90, 0), items(60, 1), default_cues(metadata_fields=["src"]))[cue]
    assert result.accuracy == 1.0 and result.flagged


def test_position_cue():
    items = [LeakItem("x", "Q", "XYZ"[i % 3]) for i in range(60)]
    assert [c.name for c in cue_baselines(items, items).flagged if c.accuracy == 1.0] == [
        f"position%{m}" for m in (3, 6, 9, 12, 15)
    ]


# ---------------------------------------------------------------------------------- self-test
def test_self_test_raises_when_the_labels_cannot_be_predicted_from_train():
    rng = random.Random(0)
    train = _clean(60, rng)
    unseen = _relabel(_clean(60, rng), [str(i) for i in range(60)])
    with pytest.raises(LeakSelfTestError, match=r"planted.*do not occur in train"):
        audit_dataset(train, unseen)
    few = [LeakItem(x.id, x.prompt, a) for x, a in zip(train, "ABC")]
    with pytest.raises(LeakSelfTestError, match=r"planted.*too few eval items"):
        audit_dataset(train, few)


def test_audit_dataset_accepts_cues_that_read_extra_attributes():
    @dataclass
    class Row:
        id: str
        prompt: str
        answer: str
        template: str

    rows = [Row("x", "p", "AB"[i % 2], "uv"[i % 2]) for i in range(80)]
    assert audit_dataset(rows, rows, {"template": lambda x, _: x.template}).flagged == ("template",)


def test_audit_dataset_passes_groups_and_entities_on():
    """40 train and 30 eval questions, 4 paraphrases each; the cue is the question's (noisy) topic."""
    g = np.random.default_rng(3)
    train_groups, eval_groups = np.repeat(np.arange(40), 4).tolist(), np.repeat(np.arange(30), 4).tolist()

    def items(groups):
        label = g.integers(0, 2, max(groups) + 1)
        topic = np.where(g.random(label.size) < 0.6, label, 1 - label)
        return [LeakItem(str(q), f"topic {topic[q]}", "AB"[label[q]]) for q in groups]

    train, held_out = items(train_groups), items(eval_groups)
    cues = {"topic": lambda x, _: x.prompt, "question": lambda x, _: x.id}
    groups: dict[str, Any] = {"train_groups": train_groups, "eval_groups": eval_groups}
    got = audit_dataset(train, held_out, cues, **groups).cues.to_dict()
    assert got == cue_baselines(train, held_out, cues, **groups).to_dict()
    for name in groups:
        assert got != cue_baselines(train, held_out, cues, **(groups | {name: None})).to_dict()

    def named(names, n):
        return [LeakItem("x", f"{names[i % 2]} has {i}", "AB"[i // 2 % 2]) for i in range(n)]

    pair = named(["Tom", "Ann"], 80), named(["Bob", "Eve"], 80)
    masked = audit_dataset(*pair, entities=["Tom", "Ann", "Bob", "Eve"])
    assert masked.templates.split_kind == "in-template"
    assert audit_dataset(*pair).templates.split_kind == "held-out-template"

    # The default skeleton cue must be blind to the name as well: here the name IS the label.
    leaky = [LeakItem("x", f"{'Tom' if i % 2 else 'Ann'} has {i}", "AB"[i % 2]) for i in range(80)]
    assert audit_dataset(leaky, leaky).cues["skeleton"].accuracy == 1.0
    assert audit_dataset(leaky, leaky, entities=["Tom", "Ann"]).cues["skeleton"].accuracy == 0.5


def test_self_test_shuffles_train_labels_and_whole_eval_groups(monkeypatch):
    groups = np.repeat(np.arange(30), 4)
    g = np.random.default_rng(0)
    train = _clean(100, random.Random(0), labels="AB")
    held_out = _relabel(_clean(120, random.Random(1)), g.permutation(list("AB" * 15))[groups])
    seen, original = [], leakage._max_stat_test

    def spy(data, *args):
        seen.append(data)
        return original(data, *args)

    monkeypatch.setattr(leakage, "_max_stat_test", spy)
    audit_dataset(train, held_out, eval_groups=groups.tolist())
    main, _, *null = seen
    assert len(null) == 20
    for data in null:
        assert (data.y_train != main.y_train).any() and (data.y_eval != main.y_eval).any()
        assert sorted(data.y_train) == sorted(main.y_train)
        assert all(len(set(data.y_eval[groups == q])) == 1 for q in range(30))


def test_self_test_catches_a_broken_p_value(monkeypatch):
    rng = random.Random(1)
    train, held_out = _clean(100, rng), _clean(80, rng)
    healthy = audit_dataset(train, held_out).self_test
    assert healthy.planted_accuracy == 1.0 and healthy.null_flagged_runs <= 3 < healthy.null_runs

    monkeypatch.setattr(leakage, "_adjusted_p", lambda hits, null, family: np.ones(len(hits)))
    with pytest.raises(LeakSelfTestError, match="planted"):
        audit_dataset(train, held_out)
    monkeypatch.setattr(leakage, "_adjusted_p", lambda hits, null, family: np.zeros(len(hits)))
    with pytest.raises(LeakSelfTestError, match="label shuffles"):
        audit_dataset(train, held_out)


def test_self_test_limit_is_the_binomial_tail():
    draws = np.random.default_rng(0).binomial(20, 0.05, 400_000)
    limit = leakage._max_null_flags(0.05)
    assert np.mean(draws > limit) < 1.5e-4 < np.mean(draws > limit - 1)
    assert leakage._max_null_flags(0.01) == 3


# ---------------------------------------------------------------------------------- residual accuracy
def test_residual_accuracy_reproduces_the_paper_example():
    """2610.17747 App. E / Sec. 7, DVD: 27 of 45 cue misses found (60.0%), 39 lost, 7.1 points behind."""
    model = [1] * 84 + [0] * 39 + [1] * 27 + [0] * 18
    cue = [1] * 123 + [0] * 45
    r = residual_accuracy(model, cue)
    assert (r.n, r.n_residual, r.gains, r.losses) == (168, 45, 27, 39)
    assert r.residual_accuracy == pytest.approx(0.6)
    assert round(100 * (r.model_accuracy - r.cue_accuracy), 1) == -7.1


def test_gain_loss_identity_on_random_outcomes():
    g = np.random.default_rng(0)
    for _ in range(100):
        model, cue = g.integers(0, 2, (2, 37))
        r = residual_accuracy(model, cue)
        assert r.gains - r.losses == int(model.sum()) - int(cue.sum())
        misses = [m for m, c in zip(model, cue) if not c]
        assert r.residual_accuracy == pytest.approx(sum(misses) / len(misses))
    with pytest.raises(ValueError, match="0/1"):
        residual_accuracy([0.5, 1.0], [0, 1])
    with pytest.raises(ValueError, match="outcomes"):
        residual_accuracy([1, 0, 1], [0, 1])


# ---------------------------------------------------------------------------------- skeletons, splits
def test_skeleton_masks_numbers_and_declared_entities_only():
    assert skeleton("Tom has  12 apples,\n buys 3.") == skeleton("tom has 1,204 apples, buys 0.75.")
    assert skeleton("x = -5") == skeleton("x = 5") == skeleton("Ｘ = ５")
    assert skeleton("9 - 5") != skeleton("9 + 5")
    assert skeleton("Tom has 3") != skeleton("Ann has 3")
    names = ["Tom", "Ann", "Ann Lee", "bit0"]
    assert (
        len({skeleton(t, entities=names) for t in ("Tom has 3", "ANN LEE has 4", "ann has 1", "bit0 has 2")})
        == 1
    )
    assert skeleton("Tomas has 3", entities=names) == "tomas has <num>"


def test_skeleton_does_not_depend_on_which_digits_were_drawn():
    rng = random.Random(0)
    for template in ("sort [{},{},{}]", "point ({},{})", "f(-{},{}) = {}", "{} - {} = .{}", "差是-{},和是{}"):
        slots = template.count("{}")
        drawn = {skeleton(template.format(*(rng.randint(0, 2000) for _ in range(slots)))) for _ in range(300)}
        assert len(drawn) == 1, drawn
    assert skeleton("value .5") == skeleton("value 0.5") == skeleton("value -.5")
    assert skeleton("温度是-5度") == skeleton("温度是5度")
    assert skeleton("see 1.2.3") == "see <num>.<num>"
    assert skeleton("1, 2") != skeleton("1, 2, 3")


def test_entities_are_masked_in_text_without_spaces():
    names = ["小明", "小红", "Tom", "x1"]
    assert skeleton("小明有3个苹果", entities=names) == "<ent>有<num>个苹果"
    assert skeleton("问小红和Tom有x1个", entities=names) == "问<ent>和<ent>有<ent>个"
    assert skeleton("Tomas有ax1个", entities=names) == "tomas有ax<num>个"  # part of a longer word
    overlap = template_overlap(["小明有3个苹果"], ["小红有5个苹果", "小红吃5个苹果"], entities=names)
    assert overlap.seen.tolist() == [True, False]


def test_template_overlap_and_accuracy_split():
    assert template_overlap(["Add 1  and 2"], ["add 1 AND 2"]).exact_text_share == 1.0
    train = ["add 1 and 2", "add 5 and 6", "negate 7"]
    held_out = ["add 3 and 4", "add 1 and 2", "double 4", "double 5"]
    overlap = template_overlap(train, held_out)
    assert overlap.seen.tolist() == [True, True, False, False]
    assert (overlap.exact_text_share, overlap.skeleton_item_share, overlap.skeleton_share) == (0.25, 0.5, 0.5)
    assert overlap.split_kind == "mixed"
    assert overlap.accuracy_split([1, 0, 0, 0]) == {
        "n_seen": 2,
        "accuracy_seen": 0.5,
        "n_unseen": 2,
        "accuracy_unseen": 0.0,
    }
    assert template_overlap(train, held_out[:2]).accuracy_split([1, 1])["accuracy_unseen"] is None
    assert template_overlap(train, held_out[2:]).split_kind == "held-out-template"


def test_skeleton_ids_give_a_template_disjoint_split(dataset_400):
    prompts = [x.prompt for s in ("train_B", "test_B") for x in dataset_400[0][s]]
    ids = skeleton_ids(prompts)
    # Equal ids iff equal skeletons, and independent of what else is in the call.
    assert len(set(zip(ids, map(skeleton, prompts)))) == len(set(ids)) == len(set(map(skeleton, prompts)))
    assert skeleton_ids(prompts[-5:]) == ids[-5:]

    train_idx, eval_idx = group_disjoint_split(ids, eval_fraction=0.3, seed=1)
    assert sorted([*train_idx, *eval_idx]) == list(range(len(prompts)))
    assert 0.25 < len(eval_idx) / len(prompts) <= 0.3
    split = template_overlap([prompts[i] for i in train_idx], [prompts[i] for i in eval_idx])
    assert split.split_kind == "held-out-template"
    # The same check fails for an ordinary random split.
    perm = np.random.default_rng(0).permutation(len(prompts))
    mixed = template_overlap([prompts[i] for i in perm[105:]], [prompts[i] for i in perm[:105]])
    assert mixed.skeleton_item_share > 0.5


def test_group_split_edge_cases():
    train_idx, eval_idx = group_disjoint_split(["a"] * 9 + ["b"] * 5, eval_fraction=0.1)
    assert eval_idx.tolist() == list(range(9, 14)) and train_idx.tolist() == list(range(9))
    with pytest.raises(ValueError, match="two groups"):
        group_disjoint_split(["a", "a"], eval_fraction=0.5)


def test_lexical_overlap_matches_pairwise_definition():
    rng = random.Random(0)

    def text(length):
        return " ".join(rng.choices("abc", k=length))

    train = [text(rng.randint(2, 12)) for _ in range(15)]
    held_out = [text(rng.randint(2, 12)) for _ in range(40)]

    def grams(t):
        words = t.split()
        return {" ".join(words[i : i + 3]) for i in range(len(words) - 2)}

    train.append(next(t for t in held_out if len(t.split()) < 3))  # an exact match without any 3-gram

    expected: list[bool | None] = []
    for text_, e in zip(held_out, map(grams, held_out)):
        if text_ in train:  # Tier 1
            expected.append(True)
            continue
        pairs = [(len(e & t), len(e | t)) for t in map(grams, train)]
        expected.append(any(i / len(e) >= 0.9 or i / u >= 0.5 for i, u in pairs) if e else None)
    assert lexical_overlap(train, held_out, n=3, containment=0.9, jaccard=0.5) == expected
    assert {True, False, None} == set(expected)
    assert {e for t, e in zip(held_out, expected) if len(t.split()) < 3} == {True, None}


def test_lexical_overlap_exact_tier_does_not_need_n_tokens():
    assert lexical_overlap(["What is 2 plus 2"], ["what is  2 plus 2", "what is 2 plus 3"]) == [True, None]
    assert lexical_overlap(["小明有三个苹果,小红有五个"], ["小明有三个苹果,小红有五个"]) == [True]
