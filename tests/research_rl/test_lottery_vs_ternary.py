"""Positive and deliberately falsified controls for the integrated benchmark."""

from copy import deepcopy
from dataclasses import replace
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
import torch
from torch import nn

from examples import lottery_vs_ternary_benchmark as cli
from research_rl.lottery_ternary import byte_matched_experiment as byte_matched
from research_rl.lottery_ternary import equivariant_searcher as graph
from research_rl.lottery_ternary import packed_formats as formats
from research_rl.lottery_ternary import pruning_baselines as pruning
from research_rl.lottery_ternary import qwen_probe
from research_rl.lottery_ternary import ticket_experiment as ticket


class HistoricalOutputTests(unittest.TestCase):
    def setUp(self):
        self.assertEqual(cli.history_snapshot(), cli.HISTORICAL_SHA256)
        self.directory = tempfile.TemporaryDirectory(dir=Path(tempfile.gettempdir()).resolve())
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def _command(self, output):
        return subprocess.run([sys.executable, "-B", str(Path(cli.__file__)), "--quick", "--out", str(output)],
                              cwd=cli.ROOT, text=True, capture_output=True, timeout=30)

    def test_ten_history_paths_rejected_absolute_and_relative(self):
        for name in cli.HISTORICAL_SHA256:
            for path in (name, cli.ROOT / name, Path("runs") / ".." / name):
                with self.subTest(path=path), self.assertRaises(cli.ProtocolError):
                    cli.validate_output(path)
        result = self._command("runs/forward_only/results.json")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("受保护的历史结果", result.stderr)

    def test_history_file_links_parent_links_and_lexical_detours_rejected(self):
        history = cli.ROOT / "runs/forward_only/results.json"
        file_link, hard_link = self.root / "symbolic.json", self.root / "hard.json"
        file_link.symlink_to(history)
        os.link(history, hard_link)
        parent_link = self.root / "parent"
        parent_link.symlink_to(history.parent, target_is_directory=True)
        nested_link = self.root / "nested"
        nested_link.symlink_to(cli.ROOT / "runs", target_is_directory=True)
        linked = (file_link, hard_link, parent_link / "results.json", parent_link / "new.json",
                  nested_link / "forward_only/results.json", parent_link / ".." / "new.json")
        for path in linked:
            relative = Path(os.path.relpath(self.root, cli.ROOT)) / path.relative_to(self.root)
            for request in (path, relative):
                with self.subTest(path=request), self.assertRaises(cli.ProtocolError):
                    cli.validate_output(request)
        for path in (file_link, hard_link, parent_link / "results.json"):
            result = self._command(path)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("禁止符号链接", result.stderr)
        self.assertEqual(cli.history_snapshot(), cli.HISTORICAL_SHA256)

    def test_safe_atomic_replacement_and_late_link_rejection(self):
        output = self.root / "new" / "result.json"
        destination = cli.validate_output(output)
        cli.write_report(output, destination, {"new": 1})
        with output.open() as original:
            cli.write_report(output, destination, {"new": 2})
            self.assertEqual(cli.load_report(original), {"new": 1})
        with output.open() as current:
            self.assertEqual(cli.load_report(current), {"new": 2})
        with self.assertRaises(ValueError):
            cli.write_report(output, destination, {"bad": float("nan")})
        with output.open() as current:
            self.assertEqual(cli.load_report(current), {"new": 2})
        self.assertEqual(list(output.parent.iterdir()), [output])
        output.unlink()
        output.symlink_to(cli.ROOT / next(iter(cli.HISTORICAL_SHA256)))
        with self.assertRaises(cli.ProtocolError):
            cli.write_report(output, destination, {"cannot": 3})
        self.assertEqual(cli.history_snapshot(), cli.HISTORICAL_SHA256)

    def test_numeric_parser_rejects_constants_and_exponent_overflow(self):
        for bad in ("NaN", "Infinity", "-Infinity", "1e309", "-1e309"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                cli.load_report(StringIO(f'{{"number": {bad}}}'))
        self.assertEqual(cli.load_report(StringIO('{"number": 1e-100}')), {"number": 1e-100})

    def test_quick_uses_actual_cli_and_each_runner(self):
        output = self.root / "quick.json"
        result = self._command(output)
        self.assertEqual(result.returncode, 0, result.stderr[-9000:])
        with output.open(encoding="utf-8") as stream:
            report = cli.load_report(stream)
        self.assertTrue(report["gates"]["all_passed"])
        self.assertTrue(report["gates"]["historical_sha256"]["pass"])
        self.assertTrue(report["gates"]["cpu_single_thread"]["pass"])
        self.assertEqual(report["meta"]["profile"], "quick")
        self.assertEqual(report["meta"]["source_sha256"], cli.source_snapshot())
        self.assertEqual(tuple(report["tracks"]), tuple(cli.RUNNERS))
        self.assertEqual(report["meta"]["deterministic_evidence_sha256"], cli.deterministic_evidence_sha256(report))
        for name, figure in report["figures"].items():
            with self.subTest(figure=name):
                self.assertTrue(figure["series"])
                self.assertEqual(ElementTree.fromstring(figure["svg"]).tag, "{http://www.w3.org/2000/svg}svg")
        for name in cli.RUNNERS:
            track = report["tracks"][name]
            if name == "qwen_probe" and track.get("status") in {"skipped", "NOT_TESTED"}:
                self.assertIsNone(report["gates"]["qwen_probe.execution"]["pass"])
                self.assertTrue(track.get("reason"))
            else:
                self.assertTrue(report["gates"][f"{name}.execution"]["pass"])


class PruningExecutionTests(unittest.TestCase):
    def setUp(self):
        self.thread_count = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.thread_count)
        self.generator = torch.Generator().manual_seed(214)
        self.model = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 8))
        with torch.no_grad():
            for weight in self.model.parameters():
                weight.copy_(torch.randn(weight.shape, generator=self.generator) / 4)
        self.inputs = torch.randn(4, 8, generator=self.generator)
        self.targets = torch.randn(4, 8, generator=self.generator)

    @staticmethod
    def loss(model, batch):
        inputs, targets = batch
        return nn.functional.mse_loss(model(inputs), targets)

    def test_shuffle_changes_each_available_layer_and_detects_fake(self):
        for block_size in (1, 2):
            with self.subTest(block_size=block_size):
                masks = {}
                for name, weight in pruning.eligible_parameters(self.model).items():
                    mask = torch.zeros_like(weight, dtype=torch.bool)
                    mask[:block_size, :block_size * 2] = True
                    masks[name] = mask
                shuffled = pruning.select_masks(self.model, "shuffle", density=0.10, seed=63,
                                               block_size=block_size, reference=masks)
                counts = pruning.validate_masks(self.model, masks, block_size=block_size)
                self.assertEqual(counts, pruning.validate_masks(self.model, shuffled, block_size=block_size))
                self.assertTrue(all(count > 0 for count in pruning.assert_shuffled(
                    self.model, shuffled, masks, block_size=block_size).values()))
                with self.assertRaisesRegex(ValueError, "unshuffled"):
                    pruning.assert_shuffled(self.model, {key: mask.clone() for key, mask in masks.items()},
                                            masks, block_size=block_size)

    def test_actual_parameters_gradients_and_momentum_cut_every_step(self):
        mask = pruning.select_masks(self.model, "random", seed=745)
        seen = []
        actual_step = torch.optim.SGD.step

        def audited_step(optimizer, *args, **kwargs):
            self.assertEqual(pruning.assert_sparse_integrity(self.model, mask, optimizer, require_grad=True),
                             {"weight": 0, "gradient": 0, "optimizer_state": 0})
            result = actual_step(optimizer, *args, **kwargs)
            pruning.assert_sparse_integrity(self.model, mask, optimizer, require_grad=True)
            seen.append(torch.count_nonzero(optimizer.param_groups[0]["params"][0].grad).item())
            return result

        with patch.object(torch.optim.SGD, "step", audited_step):
            report = pruning.run_sparse(self.model, mask, [(self.inputs, self.targets)] * 4, self.loss)
        self.assertEqual(len(seen), 4)
        self.assertGreater(sum(seen), 0)
        self.assertEqual([row["step"] for row in report["step_audit"]], [1, 2, 3, 4])
        self.assertEqual(report["initial_mask_hash"], report["final_mask_hash"])

    def test_rigl_regrows_only_after_agreed_steps_and_rejects_early_write(self):
        mask = pruning.select_masks(self.model, "random", seed=304)
        batches = [(self.inputs, self.targets)] * 4
        with patch.object(pruning, "_regrow", wraps=pruning._regrow) as regrow:
            report = pruning.run_sparse(self.model, mask, batches, self.loss, rigl_steps=(2, 4))
        self.assertEqual(regrow.call_count, 2)
        self.assertEqual([event["step"] for event in report["rigl_events"]], [2, 4])
        self.assertEqual(len({row["active_units"] for row in report["step_audit"]}), 1)
        self.assertEqual(report["training_backwards"], 6)
        for event in report["rigl_events"]:
            self.assertEqual(event["dropped_units"], event["grown_units"])
            self.assertGreater(event["grown_units"], 0)
            self.assertNotEqual(event["before_mask_hash"], event["after_mask_hash"])
        actual_step = torch.optim.SGD.step

        def unauthorized_growth(optimizer, *args, **kwargs):
            result = actual_step(optimizer, *args, **kwargs)
            name, weight = next(iter(pruning.eligible_parameters(self.model).items()))
            with torch.no_grad():
                weight.masked_fill_(~mask[name], 1)
            return result

        with patch.object(torch.optim.SGD, "step", unauthorized_growth):
            with self.assertRaisesRegex(ValueError, "off-mask resurrection"):
                pruning.run_sparse(self.model, mask, batches, self.loss, rigl_steps=(2, 4))
        with self.assertRaisesRegex(ValueError, "one-based"):
            pruning.run_sparse(self.model, mask, batches, self.loss, rigl_steps=(0,))


class EquivarianceTests(unittest.TestCase):
    @staticmethod
    def snapshot(seed, name):
        rng = torch.Generator().manual_seed(seed)
        weights = tuple(torch.randn(shape, generator=rng) * 0.25 for shape in ((8, 4), (12, 8), (4, 12)))
        probe = graph.ProbeSummary(
            tuple(torch.rand(w.shape[1], 2, generator=rng) for w in weights),
            tuple(torch.rand(w.shape[0], 2, generator=rng) for w in weights),
            tuple(torch.randn(*w.shape, 2, generator=rng) for w in weights),
        )
        return graph.Snapshot(weights, probe, sample_id=name)

    @classmethod
    def example(cls, seed, name):
        snapshot = cls.snapshot(seed, name)
        return graph.FitExample(snapshot, tuple(w.abs() for w in snapshot.weights), name)

    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.fit, cls.dev = cls.example(273, "fit"), cls.example(315, "dev")
        cls.scorers = graph.fit_searchers([cls.fit], [cls.dev], seed=350, epochs=2, width=8)
        cls.evaluation = cls.snapshot(331, "eval")

    @staticmethod
    def moved(edges, orders):
        return tuple(edge.index_select(0, row).index_select(1, col)
                     for edge, (row, col) in zip(edges, zip(orders[1:], orders[:-1], strict=True), strict=True))

    @staticmethod
    def max_error(expected, actual):
        return max((x - y).abs().max().item() for x, y in zip(expected, actual, strict=True))

    def test_arbitrary_hidden_permutation_edge_scores_and_flat_negative(self):
        for seed in (7, 29, 31):
            hidden = graph.random_hidden_permutations(self.evaluation, seed=seed)
            moved = graph.permute_snapshot(self.evaluation, hidden)
            orders = (torch.arange(4), hidden[1], hidden[2], torch.arange(4))
            self.assertEqual(len(hidden), 2)
            for stage in graph.STAGES:
                with self.subTest(seed=seed, stage=stage):
                    baseline = self.scorers.predict(self.evaluation, stage=stage)
                    actual = self.scorers.predict(moved, stage=stage)
                    self.assertLessEqual(self.max_error(self.moved(baseline, orders), actual), 1e-5)
                    flat = self.scorers.predict(self.evaluation, stage=stage, method="flat_mlp")
                    actual_flat = self.scorers.predict(moved, stage=stage, method="flat_mlp")
                    self.assertGreater(self.max_error(self.moved(flat, orders), actual_flat), 1e-5)

    def test_block_preserving_subgroup_and_independent_edge_means(self):
        ordered = {1: torch.tensor([7, 6, 4, 5, 3, 2, 0, 1]),
                   2: torch.tensor([11, 8, 9, 10, 1, 3, 2, 0, 6, 4, 5, 7])}
        block_orders = (torch.arange(1), torch.tensor([1, 0]), torch.tensor([2, 0, 1]), torch.arange(1))
        moved = graph.permute_snapshot(self.evaluation, ordered)
        for stage in graph.STAGES:
            with self.subTest(stage=stage):
                edges = self.scorers.predict(self.evaluation, stage=stage)
                blocks = self.scorers.rank(self.evaluation, stage=stage, block_size=4)
                expected = tuple(torch.stack(tuple(torch.stack(tuple(
                    edge[row:row + 4, col:col + 4].double().mean().float()
                    for col in range(0, edge.shape[1], 4))) for row in range(0, edge.shape[0], 4)))
                    for edge in edges)
                self.assertLessEqual(self.max_error(expected, blocks), 1e-5)
                self.assertLessEqual(self.max_error(self.moved(blocks, block_orders),
                                                    self.scorers.rank(moved, stage=stage, block_size=4)), 1e-5)
        measured = graph.permutation_gates(self.scorers, self.evaluation, seed=45, block_size=4)
        self.assertTrue(measured["passed"], measured)
        self.assertTrue(measured["arbitrary_left_block_subgroup"])
        self.assertTrue(measured["tracked_block_pass"])
        for result in measured["stages"].values():
            self.assertGreater(result["fixed_grid_same_slot_max_abs_delta_under_arbitrary"], 1e-5)

    def test_fit_dev_overlap_and_formal_initialization_alias_rejected(self):
        with self.assertRaisesRegex(ValueError, "partitions overlap"):
            graph.fit_searchers([self.fit], [self.fit], epochs=1)
        disguised = replace(self.fit.snapshot, sample_id="eval_disguised")
        with self.assertRaisesRegex(ValueError, "initialization overlaps"):
            self.scorers.predict(disguised)
        repeated_id = replace(self.evaluation, sample_id="dev")
        with self.assertRaisesRegex(ValueError, "sample ID overlaps"):
            self.scorers.predict(repeated_id)

    def test_ticket_guard_detects_real_parameter_write_inside_prediction(self):
        fitted = deepcopy(self.scorers)
        method, stage = "equivariant", "init"
        expected = ticket._frozen_state(fitted, method, stage, phase="unittest baseline")
        _, guard = ticket._guarded_predict(fitted, self.evaluation, method=method, stage=stage, expected=expected)
        self.assertEqual(set(guard.values()), {expected})
        scorer = fitted.models[method, stage]

        def mutate_before_return(*_):
            with torch.no_grad():
                next(scorer.parameters()).view(-1)[0].add_(1)

        hook = scorer.register_forward_hook(mutate_before_return)
        self.addCleanup(hook.remove)
        with self.assertRaisesRegex(RuntimeError, "after prediction"):
            ticket._guarded_predict(fitted, self.evaluation, method=method, stage=stage, expected=expected)
        with self.assertRaisesRegex(RuntimeError, "before prediction"):
            ticket._guarded_predict(fitted, self.evaluation, method=method, stage=stage, expected=expected)


class DataIsolationTests(unittest.TestCase):
    def test_actual_stream_data_seed_and_role_reuse_are_rejected(self):
        task = ticket._TASKS[0]
        seeds = {"fit": 47, "dev": 67, "eval_iid": 79}
        streams = {role: ticket._stream(task, seed, role, "cpu", steps=2, batch_size=4)
                   for role, seed in seeds.items()}
        self.assertTrue(ticket._validate_roles(streams, seeds)["passed"])
        with self.assertRaisesRegex(ValueError, "seed or data shard"):
            ticket._validate_roles(streams, seeds | {"dev": 47})
        true_fit = streams["fit"]
        copied = replace(true_fit, seed=seeds["eval_iid"], shard="eval_iid")
        with self.assertRaisesRegex(ValueError, "isolation failed"):
            ticket._validate_roles(streams | {"eval_iid": copied}, seeds)
        image, target = streams["dev"][0]
        altered = replace(streams["dev"], batches=((image + 1, target), *streams["dev"][1:]))
        with self.assertRaisesRegex(ValueError, "actual data order or content"):
            ticket._validate_roles(streams | {"dev": altered}, seeds)
        repeated_dev_seed = ticket._stream(task, seeds["fit"], "dev", "cpu", steps=2, batch_size=4)
        with self.assertRaisesRegex(ValueError, "isolation failed"):
            ticket._validate_roles(streams | {"dev": repeated_dev_seed}, seeds | {"dev": seeds["fit"]})

    def test_formal_runner_rejects_actual_frozen_searcher_parameter_mutation(self):
        original = byte_matched._predict_scores
        touched = []

        def mutate_after_prediction(model, fitted, identity):
            result = original(model, fitted, identity)
            if identity.startswith("formal/") and not touched:
                scorer = next(iter(fitted.models.values()))
                parameter = next(scorer.parameters())
                self.assertFalse(parameter.requires_grad)
                before = parameter.detach().clone()
                with torch.no_grad():
                    parameter.flatten()[0].add_(1)
                self.assertFalse(torch.equal(before, parameter))
                touched.append(identity)
            return result

        with patch.object(byte_matched, "_predict_scores", mutate_after_prediction):
            with self.assertRaisesRegex((RuntimeError, ValueError), "frozen|freeze"):
                byte_matched.run_byte_matched((0,), device="cpu", quick=True)
        self.assertEqual(len(touched), 1)

    def test_missing_qwen_cache_remains_unverified(self):
        with patch.object(qwen_probe, "_local_weight", side_effect=FileNotFoundError("local cache unavailable")):
            report = qwen_probe.run_qwen_probe(seed=0, device="cpu", quick=True)
        self.assertEqual(report["status"], "NOT_TESTED")
        self.assertEqual(report["methods"], {})
        self.assertIn("local cache unavailable", report["reason"])
        self.assertEqual(cli._status(report), "skipped")


class PackedFormatTests(unittest.TestCase):
    def assert_roundtrip(self, packed, expected):
        literal = packed.to_bytes()
        decoded = formats.PackedMatrix.from_bytes(literal)
        self.assertEqual(decoded.to_bytes(), literal)
        np.testing.assert_array_equal(formats.unpack_matrix(decoded).numpy().view(np.uint32),
                                      expected.to(torch.float32).numpy().view(np.uint32))
        audit = formats.audit_packed(decoded)
        accounted = ("header_bytes", "value_bytes", "mask_bytes", "index_bytes", "row_ptr_bytes",
                     "scale_bytes", "padding_bytes")
        self.assertEqual(sum(audit[key] for key in accounted), len(literal))
        self.assertEqual(audit["bits_per_parameter"], 8 * len(literal) / expected.numel())
        return literal, audit

    def test_dense_and_each_packed_quantized_weight_representation(self):
        src = torch.arange(35, dtype=torch.float32).reshape(5, 7) / 3
        self.assert_roundtrip(formats.pack_matrix(src, "dense_fp16"), src.half())
        trits = (torch.arange(35).reshape(5, 7) % 3) - 1
        for encoding in ("ternary_trit5", "ternary_2bit"):
            with self.subTest(encoding=encoding):
                record = formats.pack_matrix(trits, encoding, scale=0.25, codes=True)
                _, audit = self.assert_roundtrip(record, trits * 0.25)
                self.assertEqual(audit["value_bytes"], 7 if encoding == "ternary_trit5" else 9)
                self.assertEqual(audit["scale_bytes"], 2)
        codes = torch.arange(35).reshape(5, 7) % 4
        scales = torch.tensor([0.5, 0.25, 1.5, 2, 4], dtype=torch.float16)
        record = formats.pack_matrix(codes, "grouped_int2", scale=scales, codes=True, group_size=8)
        expected = (2 * codes - 3) * scales.repeat_interleave(8)[:35].reshape(5, 7)
        _, audit = self.assert_roundtrip(record, expected)
        self.assertEqual(audit["scale_bytes"], 10)

    def test_each_sparse_roundtrip_and_missing_components_refused(self):
        weight = torch.tensor([[448, 112, 224, 56], [56, 224, -112, -448],
                               [224, 56, 448, -224], [-112, 448, -56, 56]], dtype=torch.float32)
        bitmap = torch.tensor([[True, False], [False, True]])
        block_mask = bitmap.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1)
        cases = (("unstructured_fp16_bitmask", block_mask, ("mask",)),
                 ("unstructured_fp16_csr16", block_mask, ("indices", "row_ptr")),
                 ("block_fp16", bitmap, ("mask",)), ("block_fp8", bitmap, ("mask", "scales")))
        for encoding, mask, components in cases:
            with self.subTest(encoding=encoding):
                record = formats.pack_matrix(weight, encoding, mask=mask, block_size=2)
                literal, audit = self.assert_roundtrip(record, weight.masked_fill(~block_mask, 0))
                self.assertGreater(audit["value_bytes"], 0)
                parts = ("values", "mask", "indices", "row_ptr", "scales", "padding")
                for component in components:
                    self.assertGreater(len(getattr(record, component)), 0)
                    with self.assertRaisesRegex(ValueError, "component lengths"):
                        replace(record, **{component: b""})
                    index = parts.index(component)
                    start = audit["header_bytes"] + sum(map(len, record.components[:index]))
                    end = start + len(getattr(record, component))
                    with self.assertRaisesRegex(ValueError, "truncated"):
                        formats.PackedMatrix.from_bytes(literal[:start] + literal[end:])
        ternary = formats.pack_matrix(weight, "ternary_trit5")
        with self.assertRaisesRegex(ValueError, "component lengths"):
            replace(ternary, scales=b"")

    def test_exact_joint_bytes_include_common_parameters_and_padding(self):
        weights = [torch.arange(4096, dtype=torch.float32).reshape(64, 64) / 513,
                   torch.arange(6144, dtype=torch.float32).reshape(96, 64) / 795]
        common = [torch.ones(17), torch.ones(11, 3)]
        metadata = b"abc"
        fixed_bytes = 2 * sum(w.numel() for w in common) + len(metadata)
        trits = [formats.pack_matrix(w, "ternary_trit5") for w in weights]
        budget = formats.audit_model(trits, fixed_weights=common, fixed_metadata=metadata)["serialized_bytes"]
        self.assertEqual(budget, sum(len(p.to_bytes()) for p in trits) + fixed_bytes)
        for encoding in ("block_fp16", "block_fp8"):
            with self.subTest(encoding=encoding):
                plan = formats.plan_block_budgets([w.shape for w in weights], encoding, target_bytes=budget,
                                                  fixed_bytes=fixed_bytes)
                packed = [formats.pack_matrix(w, encoding, mask=formats.select_block_mask(w, p.selected_count),
                                              padding_bytes=p.padding_bytes)
                          for w, p in zip(weights, plan.plans, strict=True)]
                actual = formats.audit_model(packed, fixed_weights=common, fixed_metadata=metadata)
                self.assertEqual(plan.serialized_bytes, actual["serialized_bytes"])
                self.assertEqual(actual["serialized_bytes"], budget)
                self.assertEqual(actual["matrix_parameter_count"], sum(w.numel() for w in weights))
                self.assertEqual(actual["fixed_parameter_count"], sum(w.numel() for w in common))
                self.assertEqual(actual["fixed_weight_bytes"] + actual["fixed_metadata_bytes"], fixed_bytes)
                self.assertTrue(formats.check_byte_match(packed, trits, left_fixed_bytes=fixed_bytes,
                                                         right_fixed_bytes=fixed_bytes))
                self.assertFalse(formats.check_byte_match(packed, trits, left_fixed_bytes=fixed_bytes - 1,
                                                          right_fixed_bytes=fixed_bytes))
        bitmap_format = "unstructured_fp16_bitmask"
        bitmap_plan = formats.plan_sparse_budgets([w.shape for w in weights], bitmap_format, target_bytes=budget,
                                                  fixed_bytes=fixed_bytes)
        equalized = []
        for weight, plan in zip(weights, bitmap_plan.plans, strict=True):
            mask = torch.zeros_like(weight, dtype=torch.bool)
            mask.flatten()[:plan.selected_count] = True
            packed = formats.pack_matrix(weight, bitmap_format, mask=mask, padding_bytes=plan.padding_bytes)
            _, accounting = self.assert_roundtrip(packed, weight.half().float().masked_fill(~mask, 0))
            self.assertGreater(accounting["mask_bytes"], 0)
            equalized.append(packed)
        self.assertTrue(formats.check_byte_match(equalized, trits, left_fixed_bytes=fixed_bytes,
                                                 right_fixed_bytes=fixed_bytes))
        with self.assertRaises(formats.ByteBudgetError):
            formats.plan_block_budget((64, 64), "block_fp8", target_bytes=33)


if __name__ == "__main__":
    unittest.main()
