"""Independent acceptance and anti-cheating checks for the sequence benchmark."""

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import torch
from torch import nn

from research_rl.failure_driven_seq import data
from research_rl.failure_driven_seq.diagnostics import causal_controls, symbolic_queries
from research_rl.failure_driven_seq.guards import (
    HISTORICAL_SHA256, OFFICIAL, PROTECTED_OTHER, ROOT, GuardError, atomic_publish, formal_lock,
    history_snapshot, validate_output,
)
from research_rl.failure_driven_seq.negative_synthesis import (
    TEACHERS, GroupDRO, TeacherLeakError, freeze_training_teacher, label_failures,
)
from research_rl.failure_driven_seq.runner import (
    COMPACT, CONFIG, DIAGNOSTICS, NEGATIVE, QUICK, evaluate, train_candidate, weakness_diagnostics,
)
from research_rl.failure_driven_seq.super_operator import (
    StateCapExceeded, audit_stream, build_model, check_stream_equivalence, extract_recipe,
)


CLI = ROOT / "examples/failure_driven_seq_benchmark.py"


class StubModel(nn.Module):
    """Test scorer with fixed per-document predictions, keyed by observed input."""

    def __init__(self, by_features, fallback=(0, 0)):
        super().__init__()
        self.by_features = by_features
        self.fallback = fallback

    def forward(self, features):
        choices = [self.by_features.get(row.numpy().tobytes(), self.fallback) for row in features]
        labels = torch.tensor(choices)
        scores = nn.functional.one_hot(labels, data.CLASSES).float()
        return tuple(scores[:, head, None].expand(-1, features.shape[1], -1) for head in range(2))


class FailureDrivenSequenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_causal_overwrites_indirect_anchor_and_joint_exact(self):
        joint = data.make_document(11, "unseen", 4, 192)
        events = list(joint.events)
        query = joint.query
        anchor = [event[1] for event in events[:query] if event[0] == data.ANCHOR][-1]
        recall_position = max(i for i, event in enumerate(events[:query]) if event[:2] == (data.WRITE, anchor))
        changed = list(events)
        old_write = changed[recall_position]
        changed[recall_position] = (*old_write[:3], (old_write[3] + 1) % data.CLASSES)
        original = data.causal_targets(events)[query]
        recall_changed = data.causal_targets(changed)[query]
        self.assertEqual(recall_changed, ((original[0] + 1) % data.CLASSES, original[1]))
        track = events[query][2]
        track_position = next(i for i, event in enumerate(events[:query]) if (event[0], event[2]) == (data.ADD, track))
        old_add = changed[track_position]
        changed[track_position] = (*old_add[:3], (old_add[3] + 1) % data.CLASSES)
        track_changed = data.causal_targets(changed)[query]
        self.assertEqual(track_changed, (recall_changed[0], (original[1] + 1) % data.CLASSES))
        reach = CONFIG.layers * (CONFIG.window - 1)
        self.assertEqual(events[query - reach:query + 1], changed[query - reach:query + 1])
        self.assertEqual(data.causal_targets(events[:query + 1]), data.causal_targets(events))
        self.assertEqual(events[query], (data.JOINT, data.NONE, track, data.NONE))
        batch = data.make_batch((joint,))
        self.assertEqual(batch.features.shape, (1, 192, data.FEATURES))
        partial_model = StubModel({}, (original[0], (original[1] + 1) % data.CLASSES))
        metric = evaluate(partial_model, (batch,))["groups"][data.TASKS[4]]
        self.assertEqual((metric["recall"]["accuracy"], metric["tracking"]["accuracy"], metric["exact"]["accuracy"]), (1, 0, 0))

    def test_data_split_and_content_only_overlap_rejected(self):
        splits = {name: tuple(data.documents(0, name, data.LONG_LENGTHS if name in ("long", "unseen")
                                             else data.SHORT_LENGTHS, 2)) for name in data.SPLITS}
        report, seed_ids, content_ids = data.split_audit(splits)
        self.assertEqual(2 * len(seed_ids), len(content_ids))
        self.assertEqual(report["unseen"]["groups"], [data.TASKS[4]])
        self.assertEqual(report["fit"]["lengths"], [48, 56, 64])
        self.assertEqual(report["long"]["lengths"], [192, 224, 256])
        duplicate = replace(splits["fit"][0], split="dev", seed=123456789)
        with self.assertRaisesRegex(ValueError, "重叠"):
            data.split_audit({**splits, "dev": (duplicate, *splits["dev"])})
        changed_suffix = replace(duplicate, events=(*duplicate.events[:-1], (data.NOISE, 0, 0, 0)))
        self.assertNotEqual(duplicate.fingerprint, changed_suffix.fingerprint)
        with self.assertRaisesRegex(ValueError, "重叠"):
            data.split_audit({**splits, "dev": (changed_suffix, *splits["dev"])})
        with self.assertRaisesRegex(ValueError, "重叠"):
            data.split_audit({"fit": (replace(splits["unseen"][0], split="fit"),)})

    def test_weakness_guard_requires_independent_solving_reference(self):
        calibration = tuple(data.documents(3, "calibration", (64, 192), 4))
        by_method = {name: {} for pair in DIAGNOSTICS for name in pair}
        for batch in data.evaluation_batches(calibration):
            for doc, features in zip(batch.docs, batch.features, strict=True):
                weak, reference = DIAGNOSTICS[doc.task]
                key = features.numpy().tobytes()
                by_method[reference][key] = tuple(max(0, answer) for answer in doc.target)
                by_method[weak][key] = tuple((answer + 1) % data.CLASSES for answer in doc.target)
        scored = {name: StubModel(table) for name, table in by_method.items()}
        checks = weakness_diagnostics(scored, calibration)["checks"]
        self.assertTrue(all(row["exposed"] and row["gap"] == 1 for row in checks.values()))
        tied = dict(scored)
        weak, reference = DIAGNOSTICS[0]
        tied[reference] = scored[weak]
        rejected = weakness_diagnostics(tied, calibration)["checks"][data.TASKS[0]]
        self.assertFalse(rejected["exposed"])
        self.assertEqual(rejected["reference"]["correct"], 0)

    def test_symbolic_positive_and_locally_indistinguishable_calibration_pairs(self):
        calibration = tuple(data.documents(4, "calibration", (64, 192), 4))
        raw = calibration[-1]
        self.assertEqual(symbolic_queries(raw.events)[raw.query], raw.target)
        self.assertEqual(symbolic_queries(raw.events[:raw.query + 1])[raw.query], raw.target)
        controls = causal_controls({
            name: build_model(name, CONFIG).eval()
            for name in ("pure_mamba_ssm", "pure_bounded_attn", "local_conv")
        }, calibration, CONFIG)
        reference = controls["symbolic_positive_reference"]
        for scores in reference["scores"].values():
            self.assertTrue(all(row["exact_correct"] == row["documents"] == 4 for row in scores.values()))
        self.assertFalse(reference["included_in_model_ranking"])
        self.assertFalse(controls["feeds_training_selection_or_distillation"])
        for name, reach in (("bounded_attention_counterfactual", 29), ("local_conv_counterfactual", 13)):
            probe = controls[name]
            self.assertTrue(probe["passed"])
            self.assertEqual(probe["receptive_field_including_query_tokens"], reach)
            self.assertEqual(probe["bitwise_equal_logits_pairs"], probe["different_oracle_label_pairs"])
            self.assertEqual(probe["model_correct_on_both"], 0)
        self.assertEqual(set(controls["ssm_key_load"]["recall_by_distinct_write_keys"]), {"1", "2", "3", "4"})
        self.assertEqual(calibration, tuple(data.documents(4, "calibration", (64, 192), 4)))

    def test_actual_negative_training_path_and_bad_mining_inputs(self):
        fit = tuple(data.documents(7, "fit", (48,), 2))
        batches = data.training_batches(fit, QUICK.steps, 7, 2)
        dev = data.evaluation_batches(data.documents(7, "dev", (48,), 2))
        teachers = {name: freeze_training_teacher(build_model(name, CONFIG)) for name in TEACHERS}
        failures, mining = label_failures(teachers, batches)
        self.assertEqual(mining["fit_forward_calls"], len(batches) * len(TEACHERS))
        with self.assertRaisesRegex(ValueError, "只能标注"):
            label_failures(teachers, dev)
        fresh_teachers = dict(teachers)
        fresh_teachers[TEACHERS[0]] = build_model(TEACHERS[0], CONFIG)
        with self.assertRaisesRegex(ValueError, "冻结"):
            label_failures(fresh_teachers, batches)
        _, run = train_candidate(NEGATIVE, 123, batches, dev, QUICK.learning_rates[0], failures=failures)
        self.assertNotEqual(run["initial_sha256"], run["trained_sha256"])
        self.assertTrue(any(step["margin_nonzero_events"] for step in run["step_metrics"]))
        self.assertTrue(any(step["nonuniform_weights"] for step in run["step_metrics"]))
        self.assertTrue(all(step["resource_nonzero"] for step in run["step_metrics"]))
        with self.assertRaisesRegex(ValueError, "负例机制"):
            train_candidate(NEGATIVE, 123, batches, dev, QUICK.learning_rates[0])
        with self.assertRaisesRegex(ValueError, "指纹"):
            GroupDRO().objective(None, batches[0], replace(failures[0], fingerprints=("wrong",)), None)
        with self.assertRaisesRegex(ValueError, "可微"):
            GroupDRO().objective(None, batches[0], failures[0], torch.zeros(()))

    def test_teacher_leak_in_real_eval_entry_for_both_candidates(self):
        batch, = data.evaluation_batches(data.documents(4, "unseen", (192,), 2))
        superop = build_model("super_operator", CONFIG)
        teacher = build_model(TEACHERS[0], CONFIG)
        raw_forward, raw_step = teacher.forward, teacher.step
        leaf = teacher.layers[0].branches["ssm"]
        raw_leaf_forward, raw_leaf_step = leaf.forward, leaf.step
        freeze_training_teacher(teacher)
        stream = teacher.stream()
        next(stream)
        frozen_super = freeze_training_teacher(build_model("super_operator", CONFIG))
        evidence, = data.evaluation_batches(data.documents(4, "extraction_fit", (48,), 2))
        compact = build_model(COMPACT, CONFIG, recipe=extract_recipe(frozen_super, evidence.features))
        try:
            for model in (superop, compact):
                self.assertEqual(set(evaluate(model, (batch,))["groups"]), {data.TASKS[4]})
                with self.assertRaisesRegex(TeacherLeakError, "禁止调用"):
                    evaluate(model, (batch,), injection=lambda candidate, item: teacher(item.features))
                for attachment in (teacher, {"nested": [teacher, leaf]}, {"nested": [raw_leaf_forward]}):
                    model._teacher_reference = attachment
                    with self.assertRaisesRegex(TeacherLeakError, "引用"):
                        evaluate(model, (batch,), injection=lambda candidate, item: teacher.forward(item.features))
                    del model._teacher_reference

                def suppress_bypass(model, item):
                    hidden = item.features[..., :CONFIG.d]
                    for callback, arguments in (
                        (raw_forward, (item.features,)), (raw_step, (item.features[:, 0],)),
                        (raw_leaf_forward, (hidden,)), (raw_leaf_step, (hidden[:, 0], None)),
                    ):
                        with self.assertRaises(TeacherLeakError):
                            callback(*arguments)

                with self.assertRaisesRegex(TeacherLeakError, "企图 4 次"):
                    evaluate(model, (batch,), injection=suppress_bypass)
                try:
                    with self.assertRaisesRegex(TeacherLeakError, "运行中引用"):
                        evaluate(model, (batch,), injection=lambda candidate, item: setattr(
                            candidate, "_late_alias", {"nested": [raw_step]}))
                finally:
                    del model._late_alias
            with self.assertRaisesRegex(TeacherLeakError, "禁止调用"):
                evaluate(superop, (batch,), injection=lambda candidate, item: stream.send(item.features[:, 0]))
        finally:
            stream.close()
        self.assertEqual(teacher(batch.features)[0].shape[1], 192)
        self.assertEqual(raw_leaf_forward(batch.features[..., :CONFIG.d])[0].shape[1], 192)

    def test_model_causality_and_retained_cache_guard(self):
        torch.manual_seed(0)
        model = build_model("super_operator", CONFIG).eval()
        features = torch.randn(1, 64, data.FEATURES)
        changed = features.clone()
        changed[:, 32:] += 12
        with torch.no_grad():
            for a, b in zip(model(features), model(changed), strict=True):
                torch.testing.assert_close(a[:, :32], b[:, :32], atol=1e-5, rtol=1e-5)
        self.assertTrue(check_stream_equivalence(model, features[:, :34])["passed"])
        for length in (64, 256):
            audit = audit_stream(model, torch.randn(1, length, data.FEATURES), fail_on_cap=True)
            self.assertTrue(audit["within_cap"])
            self.assertEqual(max(audit["peak_layer_bytes"]), CONFIG.cap_bytes())
            self.assertGreater(audit["inference_flops"], 0)

        def local_view(model, states, index):
            return {0: torch.zeros(1, 256, CONFIG.d)[:, :1]} if index == 0 else None

        def hidden_attribute(model, states, index):
            model.layers[1]._concealed = {"kv": torch.zeros(1, 256, CONFIG.d)}

        def hidden_class_attribute(model, states, index):
            type(model.layers[1])._concealed = {"nested": [torch.zeros(1, 256, CONFIG.d)[:, :1]]}

        layer_type = type(model.layers[1])
        for injection in (local_view, hidden_attribute, hidden_class_attribute):
            try:
                with self.assertRaises(StateCapExceeded):
                    audit_stream(model, features, injection=injection, fail_on_cap=True)
            finally:
                if "_concealed" in vars(model.layers[1]):
                    del model.layers[1]._concealed
                if "_concealed" in vars(layer_type):
                    delattr(layer_type, "_concealed")

        class DerivedOperator(type(model)):
            pass

        derived = DerivedOperator("super_operator", CONFIG, None)
        operator_base = type(model)

        def hidden_inherited_view(operation, states, index):
            if index == 1:
                setattr(operator_base, "_inherited_secret", {"nested": [torch.zeros(1, 256, CONFIG.d)[:, :1]]})

        try:
            result = audit_stream(derived, features[:, :3], injection=hidden_inherited_view, measure_training=False)
            self.assertFalse(result["within_cap"])
            self.assertEqual(result["first_cap_breach"]["token"], 2)
            self.assertEqual(result["first_cap_breach"]["layer"], 0)
            self.assertGreater(result["first_cap_breach"]["bytes"], CONFIG.cap_bytes())
        finally:
            if "_inherited_secret" in vars(operator_base):
                delattr(operator_base, "_inherited_secret")
        with self.assertRaises(StateCapExceeded):
            audit_stream(model, features, cap_bytes=1, fail_on_cap=True)

    def test_protected_file_aliases_and_strict_atomic_publish(self):
        self.assertEqual(history_snapshot("测试"), HISTORICAL_SHA256)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            historic = root / next(iter(HISTORICAL_SHA256))
            other = root / PROTECTED_OTHER
            for file in (historic, other):
                file.parent.mkdir(parents=True)
                file.write_bytes(b"sealed")
            expected = {str(historic.relative_to(root)): hashlib.sha256(b"sealed").hexdigest()}
            for index, protected in enumerate((historic, other)):
                soft, hard, parent_alias = (root / f"{index}-{name}" for name in ("soft", "hard", "parent"))
                soft.symlink_to(protected)
                os.link(protected, hard)
                parent_alias.symlink_to(protected.parent, target_is_directory=True)
                for target in (protected, Path(os.path.relpath(protected)), soft, hard, parent_alias / protected.name):
                    with self.assertRaisesRegex(GuardError, "保护目标"):
                        validate_output(target, formal=True, root=root, expected=expected)
            other.unlink()
            with self.assertRaisesRegex(GuardError, "保护目标"):
                validate_output(root / "1-parent" / other.name, formal=True, root=root, expected=expected)
            with self.assertRaisesRegex(GuardError, "正式结果"):
                validate_output(root / OFFICIAL, formal=False, root=root, expected=expected)
            out = root / "publication.json"
            resolved = validate_output(out, formal=True, root=root, expected=expected)
            with self.assertRaises(ValueError):
                atomic_publish(out, resolved, {"x": float("nan")}, formal=True, root=root, expected=expected)
            self.assertFalse(out.exists())
            atomic_publish(out, resolved, {"x": 1}, formal=True, root=root, expected=expected)
            self.assertEqual(json.loads(out.read_text()), {"x": 1})
            with self.assertRaises(GuardError):
                atomic_publish(out, resolved, {"x": 2}, formal=True, root=root, expected=expected)
            self.assertEqual(history_snapshot("测试后", root=root, expected=expected), expected)

    def test_formal_lock_keeps_same_inode_and_blocks_second_process(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "lock"
            with formal_lock(path=path) as first:
                child = subprocess.run([sys.executable, "-B", "-c",
                                        "import fcntl,sys; fcntl.flock(open(sys.argv[1]), fcntl.LOCK_EX|fcntl.LOCK_NB)",
                                        str(path)], capture_output=True, text=True, timeout=10)
                self.assertNotEqual(child.returncode, 0)
                self.assertIn("BlockingIOError", child.stderr)
            with formal_lock(path=path) as second:
                self.assertEqual(first["st_ino"], second["st_ino"])
            self.assertTrue(path.exists())

    def test_cli_rejects_protected_outputs_before_execution(self):
        for target in (*HISTORICAL_SHA256, str(PROTECTED_OTHER)):
            result = subprocess.run([sys.executable, "-B", str(CLI), "--quick", "--out", target], cwd=ROOT,
                                    text=True, capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn("保护目标", result.stdout)
            self.assertNotIn('"event": "execution_start"', result.stdout)

    def test_cli_quick_end_to_end(self):
        with TemporaryDirectory() as directory:
            out = Path(directory) / "quick.json"
            result = subprocess.run([sys.executable, "-B", str(CLI), "--quick", "--out", str(out)], cwd=ROOT,
                                    text=True, capture_output=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = json.loads(out.read_text(), parse_constant=lambda value: self.fail(value))
            self.assertTrue(report["gates"]["paired_initial_batches_steps_and_candidate"])
            self.assertTrue(report["gates"]["negative_mechanisms_observed"])
            self.assertTrue(report["gates"]["bounded_state_T64_T256"])
            self.assertTrue(report["gates"]["class_owned_nested_cache_view_rejected"])
            self.assertTrue(report["gates"]["evaluation_teacher_alias_direct_and_swallowed_attempts_rejected"])
            self.assertTrue(report["gates"]["symbolic_reference_solves_all_isolated_calibration_examples"])
            self.assertTrue(report["gates"]["actual_local_models_have_bounded_receptive_field"])
            self.assertTrue(report["gates"]["thirteen_history_sha256_unchanged"])
            self.assertEqual(set(report["gates"]["weakness_exposure_on_calibration"]), set(data.TASKS[:4]))
            self.assertEqual(report["meta"]["torch_num_threads"], 1)
            self.assertEqual(report["meta"]["torch_num_interop_threads"], 1)


if __name__ == "__main__":
    unittest.main()
