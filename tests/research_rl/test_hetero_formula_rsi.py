"""Stdlib unittest suite for Item #48: Heterogeneous Formula Neural Network (Safe-EQL x KAN x MDL Hard-Zero) RSI."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import tempfile
import unittest

import torch

from research_rl.hetero_formula_rsi import (
    FormulaCompiler,
    HeteroFormulaRSIConfig,
    HomoSiLUMLP,
    MockQwenRLRuntime,
    ProtocolError,
    RLTask,
    SafeHeteroFormulaNet,
    TRACK_A_ARMS,
    TRACK_B_METHODS,
    assert_integrity_unchanged,
    build_track_a_dataset,
    capture_integrity_baseline,
    fit_safe_hetero_formula,
    publish_results_json,
    run_dual_track_benchmark,
    run_track_a_benchmark,
    run_track_b_benchmark,
    validate_output_path,
    verify_zero_overlap_splits,
)
from research_rl.hetero_formula_rsi.guards import OFFICIAL_RESULTS_PATH, ROOT, SEALED_31_RUNS


class TestSafeHeteroFormulaNetAndCompiler(unittest.TestCase):
    def test_no_nan_or_inf_under_extreme_inputs(self) -> None:
        net = SafeHeteroFormulaNet(
            in_features=4,
            feature_names=("p", "r", "H", "A_hat"),
            out_clip=(-2.0, 2.0),
            seed=7,
        )
        extreme = torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0],
                [1e-9, -1e-9, 0.0, 1e-12],
                [1e5, -1e5, 1e4, -1e4],
                [-1e3, 0.0, -0.2, 50.0],
                [0.5, 1.0, 0.3, -0.7],
            ],
            dtype=torch.float32,
        )
        for prog in (0.0, 0.29, 0.30, 0.75, 1.0):
            net.set_curriculum_progress(prog)
            out = net(extreme)
            self.assertTrue(torch.isfinite(out).all().item(), f"Non-finite output at progress={prog}")
            self.assertTrue((out >= -2.0 - 1e-6).all().item())
            self.assertTrue((out <= 2.0 + 1e-6).all().item())
            loss = out.pow(2).mean() + net.mdl_penalty()
            self.assertTrue(torch.isfinite(loss).item())
            net.zero_grad(set_to_none=True)
            loss.backward()
            for name, p in net.named_parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all().item(), f"Non-finite grad for {name}")

    def test_progressive_unlock_curriculum_locks_mul_div_before_30_pct(self) -> None:
        net = SafeHeteroFormulaNet(in_features=3, feature_names=("p", "H", "A_hat"), seed=3)
        x = torch.randn(32, 3)

        # First 30%: coupling channels strictly locked to 0.0 and receive 0.0 gradient
        net.set_curriculum_progress(0.15)
        self.assertFalse(net.coupling_unlocked)
        feats, _ = net.evaluate_channels(x)
        for meta in net.term_meta:
            if meta.is_coupling:
                self.assertEqual(float(feats[:, meta.index].abs().max().item()), 0.0)

        net.zero_grad(set_to_none=True)
        loss = net(x).pow(2).mean()
        loss.backward()
        self.assertIsNone(net.pdiv_u_w.grad)
        self.assertIsNone(net.mul_u_w.grad)

        # After 30%: coupling channels unlock and receive non-zero gradients
        net.set_curriculum_progress(0.30)
        self.assertTrue(net.coupling_unlocked)
        net.zero_grad(set_to_none=True)
        loss2 = net(x).pow(2).mean()
        loss2.backward()
        self.assertIsNotNone(net.pdiv_u_w.grad)
        self.assertGreater(float(net.pdiv_u_w.grad.abs().sum().item()), 0.0)
        self.assertIsNotNone(net.mul_u_w.grad)
        self.assertGreater(float(net.mul_u_w.grad.abs().sum().item()), 0.0)

    def test_mdl_hard_zero_pruning_and_compiler_equivalence_under_1e6(self) -> None:
        g = torch.Generator().manual_seed(123)
        p = torch.rand(180, generator=g) * 0.9 + 0.05
        gam = torch.rand(180, generator=g) * 0.45 + 0.05
        x_tr = torch.stack([p, gam], dim=-1)
        y_tr = p / (p + gam)

        p_v = torch.rand(80, generator=g) * 0.9 + 0.05
        gam_v = torch.rand(80, generator=g) * 0.45 + 0.05
        x_va = torch.stack([p_v, gam_v], dim=-1)
        y_va = p_v / (p_v + gam_v)

        fit = fit_safe_hetero_formula(
            x_tr,
            y_tr,
            x_va,
            y_va,
            feature_names=("p", "gamma"),
            steps=120,
            max_terms=5,
            seed=0,
        )
        net: SafeHeteroFormulaNet = fit["model"]  # type: ignore[assignment]
        self.assertFalse(fit["has_nan"])
        self.assertLessEqual(net.active_term_count(), 5)
        self.assertGreaterEqual(net.active_term_count(), 1)

        # Verify all masked weights are exact 0.0
        zeroed = net.alpha_mask == 0.0
        if zeroed.any():
            self.assertEqual(float(net.alpha.data[zeroed].abs().max().item()), 0.0)

        compiled = FormulaCompiler.compile(net, max_terms=5)
        self.assertLessEqual(compiled.active_term_count, 5)
        self.assertIsInstance(compiled.expression, str)
        self.assertGreater(len(compiled.expression), 3)

        # Verify equivalence on both ID and 2x OOD inputs (< 1e-6)
        x_ood = torch.stack([p_v + 1.0, gam_v + 0.5], dim=-1)
        eq_id = FormulaCompiler.verify_equivalence(net, compiled, x_va, atol=1e-6)
        eq_ood = FormulaCompiler.verify_equivalence(net, compiled, x_ood, atol=1e-6)
        self.assertTrue(eq_id["passed"], f"ID equivalence failed: {eq_id}")
        self.assertTrue(eq_ood["passed"], f"OOD equivalence failed: {eq_ood}")
        self.assertLess(float(eq_id["max_abs_err"]), 1e-6)
        self.assertLess(float(eq_ood["max_abs_err"]), 1e-6)

        # Verify microsecond latency benchmark works cleanly
        mlp = HomoSiLUMLP(in_features=2, hidden_dim=32, seed=0)
        lat = FormulaCompiler.benchmark_latency(net, compiled, mlp, x_va[:32], warmup=10, iters=100)
        for key in ("compiled_us", "compiled_scalar_us", "hetero_net_us", "online_mlp_us"):
            self.assertGreater(lat[key], 0.0)

    def test_compiler_rejects_unpruned_over_budget_and_handles_kan_fallback(self) -> None:
        net = SafeHeteroFormulaNet(in_features=2, feature_names=("u", "v"), use_kan_fallback=True, seed=5)
        net.set_curriculum_progress(1.0)
        with torch.no_grad():
            net.alpha.fill_(0.5)
            net.kan_channel.coeffs.normal_(0.0, 0.2)
            net.alpha_kan.fill_(0.4)
        self.assertGreater(net.active_term_count(), 5)
        with self.assertRaises(ValueError):
            FormulaCompiler.compile(net, max_terms=5)

        # Keep only 1 symbolic term + KAN fallback -> verify exact equivalence even with KAN active
        with torch.no_grad():
            net.alpha_mask.zero_()
            net.alpha_mask[0] = 1.0
            net.kan_mask.fill_(1.0)
            net.apply_masks_to_params()
        comp = FormulaCompiler.compile(net, max_terms=5)
        self.assertTrue(comp.uses_kan_fallback)
        self.assertEqual(comp.active_term_count, 2)
        self.assertIn("BSplineKAN", comp.expression)
        x_probe = torch.randn(40, 2) * 1.5
        eq = FormulaCompiler.verify_equivalence(net, comp, x_probe, atol=1e-6)
        self.assertTrue(eq["passed"], f"KAN fallback equivalence failed: {eq}")


class TestTrackBAndTrackAEndToEndCPU(unittest.TestCase):
    def test_track_b_five_baselines_cpu_mock(self) -> None:
        res = run_track_b_benchmark(runtime=None, seeds=(0, 1), steps=60, max_terms=5, quick=True)
        # Strict JSON serializability without NaN/Inf
        json.dumps(res, allow_nan=False)
        gs = res["global_summary"]
        self.assertEqual(gs["num_surfaces"], 4)
        self.assertTrue(gs["ours_all_compiled_within_budget"])
        self.assertLessEqual(gs["ours_max_active_terms"], 5)
        self.assertTrue(gs["compiler_equivalence_passed"])
        self.assertLess(gs["compiler_max_abs_err_across_all_runs"], 1e-6)
        self.assertEqual(gs["ours_mean_nan_rate"], 0.0)
        for sname in ("qwen_lottery_response", "luffy_rational", "entropy_gated_adv", "log_snr_decay"):
            self.assertIn(sname, res["surfaces"])
            methods = res["surfaces"][sname]["methods"]
            for m in TRACK_B_METHODS:
                self.assertIn(m, methods)

    def test_track_a_six_arms_cpu_mock_and_no_val_nll_criterion(self) -> None:
        runtime = MockQwenRLRuntime()
        res = run_track_a_benchmark(runtime, seeds=(0, 1), rl_steps=2, max_terms=5, eval_chunk_size=16, quick=True)
        json.dumps(res, allow_nan=False)
        self.assertTrue(res["dataset_overlap_audit"]["zero_overlap_verified"])
        outer = res["outer_loop_discovery"]
        self.assertFalse(outer["val_nll_used_as_criterion"])
        self.assertEqual(outer["meta_splits_used_exclusively"], ["meta_train", "meta_val"])
        self.assertLessEqual(outer["compiled_active_terms"], 5)
        self.assertLess(outer["compiler_max_abs_err"], 1e-6)
        for arm in TRACK_A_ARMS:
            self.assertIn(arm, res["arms"])
            self.assertIn("wilson_95_ci", res["arms"][arm]["overall"])
            self.assertIn("bootstrap_95_ci", res["arms"][arm]["overall"])
        hl = res["honest_headline"]
        self.assertIn(hl["verdict_vs_strongest_handcrafted"], ("WIN", "TIE", "LOSS"))
        self.assertLessEqual(hl["discovered_active_terms"], 5)
        for other in TRACK_A_ARMS:
            if other != "arm5_compiled_hetero_formula_rsi":
                self.assertIn(other, res["paired_comparisons_arm5_vs_others"])
                self.assertIn("mcnemar_exact_p", res["paired_comparisons_arm5_vs_others"][other]["overall"])

    def test_dual_track_orchestrator_mock_cpu_with_atomic_0644_publish(self) -> None:
        cfg = HeteroFormulaRSIConfig.for_mode(quick=True, mock_cpu=True, seeds=(0,), track_b_steps=50, track_a_rl_steps=2)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "mock_results.json"
            report = run_dual_track_benchmark(cfg, output_path=out_path, formal=False)
            self.assertTrue(out_path.is_file())
            mode = stat.S_IMODE(out_path.stat().st_mode)
            self.assertEqual(mode, 0o644)
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["protocol"], report["protocol"])
            self.assertTrue(loaded["integrity_verification"]["git_diff_empty"])
            self.assertFalse(loaded["integrity_verification"]["runs_total_count_hardcoded"])


class TestZeroOverlapAndRepoIntegrityGuards(unittest.TestCase):
    def test_formal_track_a_dataset_exact_n300_zero_overlap(self) -> None:
        from research_rl.hetero_formula_rsi.track_b_distill import _build_lottery_prompt_splits

        tb_splits = _build_lottery_prompt_splits(quick=False)
        tb_audit = verify_zero_overlap_splits(tb_splits)
        self.assertTrue(tb_audit["zero_overlap_verified"])
        self.assertEqual(tb_audit["counts"], {"train": 96, "val": 32, "test_id": 48, "test_ood": 48})

        bundle = build_track_a_dataset(quick=False)
        self.assertEqual(len(bundle.heldout_id_200), 200)
        self.assertEqual(len(bundle.heldout_ood_100), 100)
        self.assertEqual(len(bundle.heldout_all), 300)
        self.assertTrue(bundle.overlap_audit["zero_overlap_verified"])
        self.assertEqual(bundle.overlap_audit["pair_count"], 10)
        for v in bundle.overlap_audit["id_overlaps"].values():
            self.assertEqual(v, 0)
        for v in bundle.overlap_audit["prompt_overlaps"].values():
            self.assertEqual(v, 0)
        for v in bundle.overlap_audit["content_overlaps"].values():
            self.assertEqual(v, 0)

    def test_zero_overlap_guard_catches_leakage(self) -> None:
        t1 = RLTask("id-1", "a", "meta_train", "What is 5 + 3?", "8", "int", "5+3")
        t2 = RLTask("id-2", "a", "heldout_id_200", "what is   5 + 3? ", "8", "int", "different")
        with self.assertRaises(ProtocolError):
            verify_zero_overlap_splits({"meta_train": [t1], "heldout_id_200": [t2]})

    def test_repo_integrity_clean_git_diff_and_protected_paths(self) -> None:
        baseline = capture_integrity_baseline(root=ROOT)
        checks = assert_integrity_unchanged(baseline, root=ROOT)
        self.assertTrue(checks["git_diff_empty"])
        self.assertEqual(checks["git_diff_tracked_files"], [])
        self.assertFalse(checks["runs_total_count_hardcoded"])
        self.assertEqual(checks["sealed_31_verified_count"], 31)

        # Guard rejects writing to any sealed run or writing non-formal to official output
        some_sealed = next(iter(SEALED_31_RUNS))
        with self.assertRaises(ProtocolError):
            validate_output_path(ROOT / some_sealed, formal=True, root=ROOT)
        with self.assertRaises(ProtocolError):
            validate_output_path(ROOT / OFFICIAL_RESULTS_PATH, formal=False, root=ROOT)

        # Guard allows publishing dev output outside workspace with 0o644 permissions
        with tempfile.TemporaryDirectory() as tmpdir:
            dest = Path(tmpdir) / "atomic_test.json"
            published = publish_results_json(dest, {"ok": True}, formal=False, baseline=baseline, root=ROOT)
            self.assertEqual(published.resolve(), dest.resolve())
            self.assertEqual(stat.S_IMODE(published.stat().st_mode), 0o644)


if __name__ == "__main__":
    unittest.main()
