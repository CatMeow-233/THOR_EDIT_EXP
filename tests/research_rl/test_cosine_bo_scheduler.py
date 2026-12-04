"""Standard-library unittest suite for CosineWarmupOnlineBOScheduler, GP-BO math, and repo invariants."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import unittest

import torch

from research_rl.cosine_bo_scheduler import (
    CosineWarmupOnlineBOScheduler,
    GPBOConfig,
    HyperparamBounds,
    HyperparamPoint,
    OnlineTrustRegionGPBO,
    compute_window_utility,
    cosine_warmup_factor,
    expected_improvement,
    matern52_ard_kernel,
)
from research_rl.cosine_bo_scheduler.benchmark import build_disjoint_splits, build_scenarios
from research_rl.cosine_bo_scheduler.guards import (
    OFFICIAL_OUTPUT,
    ROOT,
    SEALED_22_RUNS,
    ProtocolError,
    assert_integrity_unchanged,
    capture_integrity_baseline,
    validate_output,
    verify_sealed_22_runs,
    verify_zero_split_overlap,
)


class TestOnlineTrustRegionGPBO(unittest.TestCase):
    """Test mathematical correctness and numerical robustness of Matérn-5/2 ARD GP-BO."""

    def test_matern52_kernel_symmetry_diagonal_and_positive_definiteness(self) -> None:
        torch.manual_seed(42)
        X = torch.rand((16, 3), dtype=torch.float64)
        ell = torch.tensor([0.25, 0.4, 0.6], dtype=torch.float64)
        sig_var = 1.75
        K = matern52_ard_kernel(X, X, ell, sig_var)

        self.assertEqual(tuple(K.shape), (16, 16))
        self.assertTrue(torch.allclose(K, K.T, atol=1e-12))
        self.assertTrue(torch.allclose(torch.diagonal(K), torch.full((16,), sig_var, dtype=torch.float64), atol=1e-12))
        eigvals = torch.linalg.eigvalsh(K)
        self.assertGreater(float(eigvals.min().item()), 0.0)

    def test_gp_interpolation_accuracy_and_uncertainty_collapse(self) -> None:
        cfg = GPBOConfig(
            noise_var=1e-6,
            recency_noise_growth=0.0,
            empirical_bayes_mll=False,
            signal_var=1.0,
            seed=7,
        )
        bo = OnlineTrustRegionGPBO(cfg)
        pts = [
            HyperparamPoint(lr_mult=0.25, clip_norm=0.5, wd_scale=0.5),
            HyperparamPoint(lr_mult=1.00, clip_norm=1.0, wd_scale=1.0),
            HyperparamPoint(lr_mult=2.50, clip_norm=3.0, wd_scale=2.2),
            HyperparamPoint(lr_mult=0.60, clip_norm=2.0, wd_scale=0.2),
        ]
        vals = [0.2, 1.5, -0.8, 0.9]
        for pt, y in zip(pts, vals, strict=True):
            bo.observe(pt, y)

        unit_obs = torch.tensor([bo.bounds.to_unit(p) for p in pts], dtype=torch.float64)
        mean_obs, std_obs = bo.predict(unit_obs)
        for pred, target in zip(mean_obs.tolist(), vals, strict=True):
            self.assertAlmostEqual(pred, target, places=2)
        # Uncertainty at observed points must be much smaller than at a far unobserved point.
        far_pt = torch.tensor([[0.95, 0.05, 0.95]], dtype=torch.float64)
        _, std_far = bo.predict(far_pt)
        self.assertLess(float(std_obs.max().item()), float(std_far.item()) * 0.2)

    def test_ei_decreases_as_observations_converge_near_optimum(self) -> None:
        cfg = GPBOConfig(
            noise_var=1e-4,
            recency_noise_growth=0.0,
            empirical_bayes_mll=False,
            xi=0.001,
            tr_init=0.25,
            seed=11,
        )
        bo = OnlineTrustRegionGPBO(cfg)
        opt_u = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float64)

        def f(u: list[float]) -> float:
            d2 = sum((a - 0.5) ** 2 for a in u)
            return 1.0 - 3.0 * d2

        # Initial sparse observations far from optimum
        bo.observe(bo.bounds.from_unit([0.1, 0.1, 0.1]), f([0.1, 0.1, 0.1]))
        bo.observe(bo.bounds.from_unit([0.5, 0.5, 0.5]), f([0.5, 0.5, 0.5]))
        early_ei = bo.suggest().ei_max

        # Densely sample around the optimum in the trust region
        for delta in (-0.12, -0.06, 0.06, 0.12):
            for axis in range(3):
                u = [0.5, 0.5, 0.5]
                u[axis] += delta
                bo.observe(bo.bounds.from_unit(u), f(u))
        late_ei = bo.suggest().ei_max
        self.assertLess(late_ei, early_ei)
        self.assertGreaterEqual(late_ei, 0.0)

        # Direct analytical EI sanity check
        ei_hi = expected_improvement(torch.tensor([1.5]), torch.tensor([0.3]), best_y=1.0)
        ei_lo = expected_improvement(torch.tensor([0.2]), torch.tensor([0.05]), best_y=1.0)
        self.assertGreater(float(ei_hi.item()), float(ei_lo.item()))

    def test_trust_region_expansion_shrinkage_bounds_and_nonfinite_guard(self) -> None:
        bounds = HyperparamBounds(
            lr_mult_min=0.15,
            lr_mult_max=3.50,
            clip_norm_min=0.20,
            clip_norm_max=5.00,
            wd_scale_min=0.00,
            wd_scale_max=3.00,
        )
        cfg = GPBOConfig(
            bounds=bounds,
            tr_init=0.30,
            tr_min=0.08,
            tr_max=0.70,
            success_tolerance=2,
            failure_tolerance=2,
            seed=3,
        )
        bo = OnlineTrustRegionGPBO(cfg)
        r0 = bo.tr_radius

        # 2 consecutive improvements -> trust region expands
        bo.observe(HyperparamPoint(1.0, 1.0, 1.0), 0.5)
        bo.observe(HyperparamPoint(1.2, 1.1, 0.9), 1.0)
        r_expanded = bo.tr_radius
        self.assertGreater(r_expanded, r0)
        self.assertLessEqual(r_expanded, cfg.tr_max)

        # Non-finite utilities + duplicate points must be sanitized and shrink trust region safely
        for bad_u in (float("nan"), float("inf"), float("-inf")):
            sanitized = bo.observe(HyperparamPoint(3.5, 5.0, 3.0), bad_u)
            self.assertTrue(math.isfinite(sanitized))
            self.assertLess(sanitized, 0.0)
        self.assertLess(bo.tr_radius, r_expanded)
        self.assertGreaterEqual(bo.tr_radius, cfg.tr_min)

        sug = bo.suggest()
        self.assertTrue(bounds.lr_mult_min <= sug.point.lr_mult <= bounds.lr_mult_max)
        self.assertTrue(bounds.clip_norm_min <= sug.point.clip_norm <= bounds.clip_norm_max)
        self.assertTrue(bounds.wd_scale_min <= sug.point.wd_scale <= bounds.wd_scale_max)
        self.assertTrue(math.isfinite(sug.ei_max) and math.isfinite(sug.ucb_max))
        self.assertLess(sug.bo_overhead_ms, 50.0)

        # Non-finite utility helper test
        u_nan, pen, unstable = compute_window_utility(2.0, float("nan"), 1.0)
        self.assertTrue(math.isfinite(u_nan) and u_nan < 0.0 and pen > 0.0 and unstable)


class TestCosineWarmupOnlineBOScheduler(unittest.TestCase):
    """Test warmup curve, live optimizer mutation, zero-drift rollback, EI early stop, and checkpointing."""

    def _make_model_and_opt(self, *, base_lr: float = 1e-3, wd: float = 0.01):
        torch.manual_seed(0)
        model = torch.nn.Linear(8, 4, bias=False)
        opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=wd, foreach=False)
        return model, opt

    def test_warmup_curve_and_live_param_group_updates(self) -> None:
        model, opt = self._make_model_and_opt(base_lr=2e-3, wd=0.01)
        sched = CosineWarmupOnlineBOScheduler(
            opt,
            total_steps=30,
            warmup_steps=6,
            window_steps=3,
            min_lr_ratio=0.05,
            base_clip_norm=1.0,
            seed=0,
        )
        sched.observe_initial_validation(2.5)

        # Verify monotonic smooth half-cosine warmup ramp during warmup steps 0..5
        warmup_lrs = []
        val_losses = [2.2, 1.9, 1.65, 1.50, 1.42]
        val_idx = 0
        for step in range(15):
            warmup_lrs.append(opt.param_groups[0]["lr"])
            if step < 6:
                expected = 2e-3 * cosine_warmup_factor(step, 6, 0.05)
                self.assertAlmostEqual(opt.param_groups[0]["lr"], expected, places=9)
            # Fake gradient step
            loss = (model.weight ** 2).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), sched.current_clip_norm).item())
            opt.step()
            sched.step(grad_norm=gn)
            if sched.is_validation_step():
                sched.observe_validation(val_losses[val_idx], window_wall_sec=0.5)
                val_idx += 1

        # Warmup LRs strictly rise across steps 0..5
        for a, b in zip(warmup_lrs[:5], warmup_lrs[1:6], strict=True):
            self.assertLess(a, b)

        # Online BO phase actually mutated live hyperparameters in optimizer.param_groups
        self.assertGreaterEqual(sched.hyperparam_updates_count, 1)
        post_warmup_actions = [h["action"] for h in sched.hyperparam_history if h["step"] >= 6]
        self.assertIn("bo_live_update", post_warmup_actions)
        self.assertTrue(
            abs(sched.current_clip_norm - 1.0) > 1e-6
            or abs(opt.param_groups[0]["weight_decay"] - 0.01) > 1e-6
            or abs(sched.current_point.lr_mult - 1.0) > 1e-6
        )

    def test_validation_spike_triggers_zero_drift_rollback(self) -> None:
        model, opt = self._make_model_and_opt(base_lr=5e-3, wd=0.01)
        sched = CosineWarmupOnlineBOScheduler(
            opt,
            total_steps=24,
            warmup_steps=6,
            window_steps=3,
            base_clip_norm=1.0,
            seed=1,
        )
        sched.observe_initial_validation(2.0)

        # Window 1: good improvement -> saves best snapshot
        for _ in range(3):
            loss = (model.weight ** 2).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step(grad_norm=0.5)
        dec1 = sched.observe_validation(1.5, window_wall_sec=0.5)
        self.assertFalse(dec1.rolled_back)
        best_weights_ref = model.weight.detach().cpu().clone()

        # Window 2: corrupt weights dramatically + validation spike -> must roll back bit-exact!
        with torch.no_grad():
            model.weight.add_(5.0)
        for _ in range(3):
            sched.step(grad_norm=50.0)
        dec2 = sched.observe_validation(4.8, window_wall_sec=0.5)

        self.assertTrue(dec2.rolled_back)
        self.assertEqual(dec2.rollback_max_weight_drift, 0.0)
        self.assertEqual(sched.rollback_max_weight_drift, 0.0)
        self.assertEqual(float((model.weight.detach().cpu() - best_weights_ref).abs().max().item()), 0.0)
        self.assertLess(sched.current_point.lr_mult, 1.0)

    def test_ei_saturation_early_stop_and_best_snapshot_restore(self) -> None:
        model, opt = self._make_model_and_opt(base_lr=1e-3, wd=0.01)
        sched = CosineWarmupOnlineBOScheduler(
            opt,
            total_steps=48,
            warmup_steps=6,
            window_steps=3,
            ei_stop_tol=0.05,
            ei_pos_stop_tol=0.05,
            stop_patience=2,
            min_val_delta=0.005,
            seed=2,
        )
        sched.observe_initial_validation(2.0)

        # Descend to best at step 6, then plateau/degrade
        val_seq = [1.60, 1.25, 1.26, 1.27, 1.28, 1.29, 1.30, 1.31]
        best_weights_at_step6 = None
        stopped_step = None
        w_idx = 0
        for step in range(24):
            with torch.no_grad():
                model.weight.add_(0.01 * (step + 1))
            sched.step(grad_norm=0.4)
            if sched.is_validation_step():
                val = val_seq[w_idx]
                w_idx += 1
                if sched.current_step == 6:
                    best_weights_at_step6 = model.weight.detach().cpu().clone()
                dec = sched.observe_validation(val, window_wall_sec=1.0)
                if dec.should_stop:
                    stopped_step = sched.current_step
                    break

        self.assertTrue(sched.should_stop)
        self.assertIsNotNone(stopped_step)
        self.assertLess(stopped_step, 24)
        self.assertIsNotNone(best_weights_at_step6)
        self.assertEqual(sched.rollback_max_weight_drift, 0.0)
        self.assertEqual(float((model.weight.detach().cpu() - best_weights_at_step6).abs().max().item()), 0.0)

    def test_state_dict_checkpoint_resume_consistency(self) -> None:
        m1, o1 = self._make_model_and_opt(base_lr=1e-3, wd=0.01)
        s1 = CosineWarmupOnlineBOScheduler(o1, total_steps=24, warmup_steps=6, window_steps=3, seed=5)
        s1.observe_initial_validation(2.0)

        # Advance 9 steps (3 windows), then checkpoint
        vals = [1.8, 1.5, 1.4, 1.38, 1.37]
        for w in range(3):
            for _ in range(3):
                s1.step(grad_norm=0.5)
            s1.observe_validation(vals[w], window_wall_sec=0.5)

        ckpt = s1.state_dict()

        # Resume into a fresh scheduler s2
        m2, o2 = self._make_model_and_opt(base_lr=1e-3, wd=0.01)
        s2 = CosineWarmupOnlineBOScheduler(o2, total_steps=24, warmup_steps=6, window_steps=3, seed=99)
        s2.load_state_dict(ckpt)

        # Advance both for 2 more windows and assert identical decisions & hyperparams
        for w in range(3, 5):
            for _ in range(3):
                s1.step(grad_norm=0.4)
                s2.step(grad_norm=0.4)
            d1 = s1.observe_validation(vals[w], window_wall_sec=0.5)
            d2 = s2.observe_validation(vals[w], window_wall_sec=0.5)
            self.assertAlmostEqual(d1.lr, d2.lr, places=12)
            self.assertAlmostEqual(d1.clip_norm, d2.clip_norm, places=12)
            self.assertAlmostEqual(d1.weight_decay, d2.weight_decay, places=12)
            self.assertAlmostEqual(d1.ei_max, d2.ei_max, places=12)
            self.assertEqual(d1.action, d2.action)
            self.assertEqual(d1.should_stop, d2.should_stop)


class TestSplitsAndRepositoryInvariants(unittest.TestCase):
    """Verify zero train/val/test overlap, empty git diff, and all 22 sealed runs + 77 sources + 4 docs."""

    def test_disjoint_splits_zero_overlap(self) -> None:
        for quick in (False, True):
            splits, audit = build_disjoint_splits(quick=quick)
            self.assertTrue(audit["zero_overlap_verified"])
            for v in audit["id_overlaps"].values():
                self.assertEqual(v, 0)
            for v in audit["normalized_content_overlaps"].values():
                self.assertEqual(v, 0)
            for sc in build_scenarios(quick=quick):
                if sc.train_subset_per_domain is None:
                    tr = splits["train"]
                else:
                    k = sc.train_subset_per_domain
                    tr = splits["train_a"][:k] + splits["train_b"][:k]
                sc_audit = verify_zero_split_overlap(tr, splits["val"], splits["test"])
                self.assertTrue(sc_audit["zero_overlap_verified"])

    def test_git_diff_empty_and_22_sealed_runs_77_sources_4_docs_unchanged(self) -> None:
        # 1. Verify git diff --name-only is completely empty (zero modifications to tracked files)
        proc = subprocess.run(
            ["git", "diff", "--name-only"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "", f"Tracked files modified: {proc.stdout}")

        # 2. Verify all 22 sealed JSON runs, 77 locked sources, and 4 fixed LM docs
        sealed = verify_sealed_22_runs(root=ROOT)
        self.assertEqual(len(sealed), 22)
        baseline = capture_integrity_baseline(root=ROOT)
        self.assertEqual(len(baseline["sealed_22_runs"]), 22)
        self.assertEqual(len(baseline["locked_77_sources"]), 77)
        self.assertEqual(len(baseline["fixed_4_corpus_docs"]), 4)
        checks = assert_integrity_unchanged(baseline, root=ROOT)
        self.assertTrue(all(checks.values()))

    def test_output_guard_protects_sealed_runs_and_workspace(self) -> None:
        # Reject overwriting any sealed run
        for rel in (
            "runs/rsi_rl_loop/results.json",
            "runs/rsi_rl_loop_v2/results.json",
            "runs/rsi_rl_loop_v2/ai_judge_results.json",
        ):
            with self.assertRaises(ProtocolError):
                validate_output(ROOT / rel, formal=True, root=ROOT)

        # Reject non-formal write to official workspace output
        with self.assertRaises(ProtocolError):
            validate_output(ROOT / OFFICIAL_OUTPUT, formal=False, root=ROOT)

        # Reject arbitrary workspace output path
        with self.assertRaises(ProtocolError):
            validate_output(ROOT / "runs/cosine_bo_scheduler/quick.json", formal=False, root=ROOT)

        # Accept external /tmp path for quick mode and official path for formal mode
        self.assertEqual(
            validate_output(Path("/tmp/test_cosine_bo_quick.json"), formal=False, root=ROOT),
            Path("/tmp/test_cosine_bo_quick.json").resolve(),
        )
        self.assertEqual(
            validate_output(ROOT / OFFICIAL_OUTPUT, formal=True, root=ROOT),
            (ROOT / OFFICIAL_OUTPUT).resolve(),
        )


if __name__ == "__main__":
    unittest.main()
