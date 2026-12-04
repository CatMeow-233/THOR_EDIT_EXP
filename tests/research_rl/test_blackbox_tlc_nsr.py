"""Unit checks for the offline experiment protocol; no weights loaded here."""

from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace
from contextlib import contextmanager
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from research_rl.blackbox_tlc_nsr import guards
from research_rl.blackbox_tlc_nsr.real_tasks import (
    build_tasks, describe_tasks, interpret, normalize_content, verify_answer,
)
from research_rl.blackbox_tlc_nsr.runner import (
    Protocol, aggregate_generation, aggregate_ranks, split_seeds,
)


def test_task_counts_and_source_separation():
    full = build_tasks(quick=False)
    quick = build_tasks(quick=True)
    assert {key: len(value) for key, value in full.items()} == {
        "train_a": 32, "train_b": 32, "dev_a": 4, "dev_b": 4,
        "test_a": 8, "test_b": 8, "test_combo": 8, "lm_dev": 4,
        "lm_test": 8, "commonsense_test": 8,
    }
    assert {key: len(value) for key, value in quick.items()} == {
        "train_a": 4, "train_b": 4, "dev_a": 2, "dev_b": 2,
        "test_a": 2, "test_b": 2, "test_combo": 2, "lm_dev": 2,
        "lm_test": 2, "commonsense_test": 2,
    }
    assert all(tuple(full[key][:len(value)]) == value for key, value in quick.items())
    description = describe_tasks(full)
    assert description["normalized_content_overlap"] == dict.fromkeys(("train/dev", "train/test", "dev/test"), 0)
    assert description == describe_tasks(build_tasks(quick=False))
    assert normalize_content(" A\tＢ\n。 ") == "a b 。"
    assert len(set(row.source for row in full["lm_test"])) == 8
    assert all(row.domain != "combo" for key, rows in full.items() if key != "test_combo" for row in rows)
    assert all(row.content.count("\n") > 1 and not row.choices for row in full["test_combo"])
    assert all(len(row.choices) == 4 for row in full["commonsense_test"])
    assert {"int", "list", "label"} <= {row.answer_style for rows in full.values() for row in rows}


def test_normalized_prompt_or_program_overlap_is_rejected():
    groups = build_tasks(quick=True)
    rows = list(groups["test_b"])
    rows[0] = replace(rows[0], content=groups["train_b"][0].content + "\n   ")
    groups["test_b"] = tuple(rows)
    with _raises(ValueError, "overlap"):
        describe_tasks(groups)


BAD_PROGRAMS = (
    "x = f()", "import os", "for x in y:\n    y = x", "x = 2 ** 300",
    "if x == 0:\n    x = 1\nelse:\n    x = f()", "x = 1000001", "x = True",
    "x = 0\nif 0 < x < 10:\n    x = 4", "x = y = 1", "x = z",
)

def test_restricted_interpreter_refuses_unsupported_programs():
    for program in BAD_PROGRAMS:
        with _raises(ValueError):
            interpret(program, {"x": 0})


def test_trace_assignments_and_negative_python_modulo():
    source = "a = -7\nb = a % 3\nif b == 2:\n    a = a // 3\nelse:\n    a = 0\nc = a * b"
    assert interpret(source) == {"a": -3, "b": 2, "c": -6}


def test_exact_verifier_over_the_complete_output():
    item = SimpleNamespace(answer_style="list", answer="[1, -12]")
    assert verify_answer(item, " \n[ 1 , -12 ] ") == {
        "correct": True, "format_ok": True, "garbled": False, "parsed": [1, -12],
    }
    for reply in ("[1, -12].", "[1, -12]\n[1, -12]", "Here is [1, -12]",
                  "[1, -12]\ufffd", "[1, −12]", "[１, -12]", "[01, -12]"):
        assert not verify_answer(item, reply)["correct"]
        assert not verify_answer(item, reply)["format_ok"]
    assert verify_answer(item, "[1, 12]")["format_ok"]
    assert not verify_answer(item, "[1, 12]")["correct"]
    assert verify_answer(item, "[1, -12]\x00")["garbled"]
    for cases in build_tasks(quick=False).values():
        for case in cases:
            if case.answer:
                assert verify_answer(case, case.answer)["correct"]


def test_pass_at_k_uses_first_slot_and_all_four_draws():
    groups = []
    for correct in ((False, True, False, False), (True, False, False, True)):
        groups.append({"draws": [
            {"draw_index": i, "correct": found, "format_ok": True, "garbled": False,
             "natural_eos": i != 1, "truncated": i == 1, "completion_ids": [i, 42]}
            for i, found in enumerate(correct)
        ]})
    summary = aggregate_generation(groups, draws=4)
    assert summary["pass_at_1"] == 0.5
    assert summary["pass_at_4"] == 1
    assert summary["question_denominator"] == 2
    assert summary["completion_denominator"] == 8
    assert summary["any_naturally_terminated_exact_match_count"] == 1
    assert summary["completion_counts"]["correct"] == 3
    assert summary["completion_counts"]["truncated"] == 2
    groups[0]["draws"][0]["draw_index"] = 1
    with _raises(guards.ProtocolError, "槽"):
        aggregate_generation(groups, draws=4)


def _output_aliases(tmp_path):
    path = tmp_path / "nested/results.json"
    path.parent.mkdir()
    path.write_text("sealed")
    expected = {"nested/results.json": guards.sha256(path)}
    symlink, hard = tmp_path / "symlink.json", tmp_path / "hard.json"
    symlink.symlink_to(path)
    os.link(path, hard)
    parent_link = tmp_path / "linked_dir"
    parent_link.symlink_to(path.parent, target_is_directory=True)
    for candidate in (path, Path(os.path.relpath(path)), symlink, hard, parent_link / "results.json"):
        with _raises(guards.ProtocolError, "保护"):
            guards.validate_output(candidate, formal=True, root=tmp_path, history=expected)
    with _raises(guards.ProtocolError, "保护"):
        guards.validate_output(Path(os.path.relpath(path.parent)) / "../nested/results.json",
                               formal=True, root=tmp_path, history=expected)
    assert guards.protected_snapshot(root=tmp_path, history=expected) == expected


def _atomic_output(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    protected = project / "protected.json"
    protected.write_text("sealed")
    digests = {protected.name: guards.sha256(protected)}
    destination = tmp_path / "reports/new.json"
    kwargs = {"formal": False, "history_before": digests, "sources_before": {"source": "sealed"},
              "root": project, "history": digests}

    with _raises(ValueError):
        guards.publish_result(destination, destination, {"value": float("nan")}, **kwargs)
    assert not destination.exists()
    guards.publish_result(destination, destination, {"status": "完毕"}, **kwargs)
    assert json.loads(destination.read_text()) == {"status": "完毕"}
    protected.write_text("changed")
    with _raises(guards.ProtocolError, "SHA-256"):
        guards.publish_result(destination, destination, {"status": "replaced"}, **kwargs)
    assert json.loads(destination.read_text()) == {"status": "完毕"}
    assert list(destination.parent.iterdir()) == [destination]


def _formal_output(tmp_path):
    guarded = tmp_path / guards.OFFICIAL_OUTPUT
    with _raises(guards.ProtocolError, "保护"):
        guards.validate_output(guarded, formal=False, root=tmp_path, history={})
    assert guards.validate_output(guarded, formal=True, root=tmp_path, history={}) == guarded
    source = tmp_path / "framework.py"
    source.write_text("frozen_code = True")
    with _raises(guards.ProtocolError, "唯一允许"):
        guards.validate_output(source, formal=True, root=tmp_path, history={})


def test_two_rank_seed_routes_and_global_budget():
    seeds = (0, 1, 2)
    assert split_seeds(seeds, 0, 2) == (0, 2)
    assert split_seeds(seeds, 1, 2) == (1,)
    rank_rows = [{"offline_frozen_deep_rehash": True, "seeds": [
        {"seed": seed, "root_forward_budget": {"phase": {"calls": seed + 20, "sequence_rows": 2}}}
        for seed in split_seeds(seeds, rank, 2)
    ]} for rank in range(2)]
    rows, totals = aggregate_ranks(rank_rows, seeds)
    assert [row["seed"] for row in rows] == [0, 1, 2]
    assert totals["total"] == {"calls": 63, "sequence_rows": 6}
    with _raises(guards.ProtocolError, "实际种子"):
        aggregate_ranks(rank_rows[::-1], seeds)


def _shared_model_lock(tmp_path):
    path = tmp_path / "lock"
    with guards.file_lock(path) as first:
        inode = path.stat().st_ino
        assert first["inode"] == inode
    with guards.file_lock(path) as second:
        assert second["inode"] == inode


def test_preregistered_protocol_and_sealed_history():
    quick, full = Protocol.for_mode(True), Protocol.for_mode(False)
    assert (quick.expert_steps, quick.population, quick.rl_updates, quick.max_new_tokens) == (2, 2, 1, 16)
    assert (full.expert_steps, full.population, full.rl_updates, full.max_new_tokens) == (16, 6, 4, 24)
    assert full.temperature == quick.temperature == 0.8
    assert full.top_p == quick.top_p == 1.0
    assert len(guards.SEALED_HISTORY) == 13
    assert len(guards.protected_snapshot()) == 16


@contextmanager
def _raises(error_type, pattern=None):
    case = unittest.TestCase()
    context = case.assertRaises(error_type) if pattern is None else case.assertRaisesRegex(error_type, pattern)
    with context:
        yield


def test_output_rejects_direct_relative_symbolic_and_hard_aliases():
    with TemporaryDirectory() as directory:
        _output_aliases(Path(directory))


def test_atomic_publish_pins_history_and_refuses_nonfinite_json():
    with TemporaryDirectory() as directory, patch.object(guards, "source_snapshot", return_value={"source": "sealed"}):
        _atomic_output(Path(directory).resolve())


def test_formal_output_cannot_receive_quick_or_subset():
    with TemporaryDirectory() as directory:
        _formal_output(Path(directory).resolve())


def test_shared_model_lock_does_not_replace_inode():
    with TemporaryDirectory() as directory:
        _shared_model_lock(Path(directory))


def load_tests(loader, suite, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(test)
        for name, test in sorted(globals().items())
        if name.startswith("test_") and callable(test)
    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
