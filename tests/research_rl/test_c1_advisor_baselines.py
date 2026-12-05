"""CPU unit tests for Item #42 (c1_advisor_baselines).

Verifies:
  - Task Arithmetic, TIES-Merging (trim / sign election / disjoint merge), DARE (unbiasedness & drop rate),
    BiC (affine bias correction on new-domain logits), and WA (exact norm-ratio alignment).
  - CREST frozen multi-prototype margin router, zero-replay SPARC calibration, DualChannelLoRALinear,
    and TLC-Fold (Sep-CMA-ES + NSR single-dense).
  - stats_ci (exact Wilson 95% CI, seeded Bootstrap 95% CI, paired difference Bootstrap CI, exact McNemar p).
  - datasets_400 (exact N=400 held-out counts, all-pairs zero overlap, deterministic SHA-256).
  - Concurrent-safe repository integrity guards (sealed_31_runs, locked_77_sources, fixed_4_corpus_docs,
    git diff == [], atomic 0o644 publish, and zero hardcoded total runs count).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import stat
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from research_rl.blackbox_tlc_nsr.qwen_experts import LoRAFactors
from research_rl.c1_advisor_baselines.baselines_prior import (
    BiCCalibrator,
    dare_drop_and_rescale,
    dare_merge,
    task_arithmetic_merge,
    ties_merge,
    weight_align_readout,
)
from research_rl.c1_advisor_baselines.benchmark import (
    METHOD_ORDER,
    aggregate_across_seeds,
    score_unified_logits,
)
from research_rl.c1_advisor_baselines.datasets_400 import (
    DOMAIN_A_LABELS,
    DOMAIN_B_LABELS,
    UNIFIED_LABELS,
    build_dataset_400,
)
from research_rl.c1_advisor_baselines.guards import (
    OFFICIAL_RESULTS_PATH,
    ProtocolError,
    ROOT,
    SEALED_31_RUNS,
    assert_integrity_unchanged,
    capture_integrity_baseline,
    publish_results_json,
    validate_output_path,
)
from research_rl.c1_advisor_baselines.stats_ci import (
    Z_95,
    bootstrap_ci,
    mcnemar_test,
    paired_comparison_summary,
    paired_diff_bootstrap_ci,
    summarize_binary_metric,
    wilson_ci,
)
from research_rl.c1_advisor_baselines.tlc_methods import (
    CRESTPrototypeRouter,
    DualChannelLoRALinear,
    LayerwiseMergeRecipeSpace,
    PartitionSummaryStats,
    SPARCZeroReplayCalibrator,
    fit_spherical_prototypes,
    nsr_readout_finetune_single_dense,
    run_tlc_fold_sep_cmaes,
)


class TestPriorBaselines(unittest.TestCase):
    def test_task_arithmetic_exact_addition(self) -> None:
        a = {"w": torch.tensor([[1.0, -2.0], [3.0, 4.0]])}
        b = {"w": torch.tensor([[-1.0, 5.0], [1.0, -2.0]])}
        merged, audit = task_arithmetic_merge(a, b, alpha_a=1.0, alpha_b=0.5)
        expected = torch.tensor([[0.5, 0.5], [3.5, 3.0]])
        self.assertTrue(torch.allclose(merged["w"], expected, atol=1e-6))
        self.assertEqual(audit["method"], "task_arithmetic")

    def test_ties_trim_elect_sign_and_disjoint_merge(self) -> None:
        # 5 elements each; density=0.6 keeps top 3 by magnitude per expert
        # Expert A: [ 10.0, -8.0,  6.0, 0.5, -0.1] -> trimmed: [10.0, -8.0, 6.0, 0.0, 0.0]
        # Expert B: [  4.0,  2.0, -9.0, 0.2,  5.0] -> trimmed: [ 0.0,  0.0,-9.0, 0.0, 5.0] (top 3: -9, 5, 4 -> indices 2,4,0)
        # Wait: let's check top 3 of B: |-9|=9, |5|=5, |4|=4 -> trimmed B = [4.0, 0.0, -9.0, 0.0, 5.0]
        # Coordinate-by-coordinate:
        #   0: A=+10, B=+4 -> sum=+14 -> sign=+1 -> both agree -> mean = (10+4)/2 = 7.0
        #   1: A=-8,  B=0  -> sum=-8  -> sign=-1 -> only A active -> -8.0
        #   2: A=+6,  B=-9 -> sum=-3  -> sign=-1 -> sign conflict, B wins -> -9.0
        #   3: A=0,   B=0  -> sum=0   -> 0.0
        #   4: A=0,   B=+5 -> sum=+5  -> sign=+1 -> only B active -> 5.0
        a = {"w": torch.tensor([10.0, -8.0, 6.0, 0.5, -0.1])}
        b = {"w": torch.tensor([4.0, 2.0, -9.0, 0.2, 5.0])}
        merged, audit = ties_merge(a, b, density=0.6, scaling=1.0)
        expected = torch.tensor([7.0, -8.0, -9.0, 0.0, 5.0])
        self.assertTrue(torch.allclose(merged["w"], expected, atol=1e-6), f"got {merged['w']}")
        self.assertEqual(audit["sign_conflict_elements"], 1)
        self.assertEqual(audit["agree_both_elements"], 1)
        self.assertEqual(audit["single_active_elements"], 3)

    def test_dare_drop_and_rescale_unbiasedness(self) -> None:
        torch.manual_seed(0)
        base = torch.tensor([1.5, -2.25, 0.75, 4.0, -0.5], dtype=torch.float32)
        drop_rate = 0.7
        trials = 4000
        acc = torch.zeros_like(base)
        obs_drops = []
        gen = torch.Generator(device="cpu").manual_seed(12345)
        for _ in range(trials):
            rescaled, d = dare_drop_and_rescale(base, drop_rate=drop_rate, generator=gen)
            acc += rescaled
            obs_drops.append(d)
        mean_est = acc / trials
        # Unbiased estimator: E[DARE(T)] == T
        self.assertTrue(torch.allclose(mean_est, base, atol=0.12), f"mean_est={mean_est} vs base={base}")
        self.assertAlmostEqual(float(np.mean(obs_drops)), drop_rate, delta=0.02)

        # Deterministic dare_merge reproducibility
        da = {"w": torch.randn(16, 16)}
        db = {"w": torch.randn(16, 16)}
        m1, _ = dare_merge(da, db, drop_rate=0.5, seed=7)
        m2, _ = dare_merge(da, db, drop_rate=0.5, seed=7)
        self.assertTrue(torch.equal(m1["w"], m2["w"]))

    def test_bic_fixes_new_domain_hijacking(self) -> None:
        # Synthetic scenario: old domain classes 0..7 have true logit ~2.0,
        # new domain classes 8..15 have inflated scale (2.5x) and positive bias (+4.0) causing heavy hijacking.
        rng = torch.Generator(device="cpu").manual_seed(7)
        n_per = 64
        labels = torch.cat([torch.arange(n_per) % 8, 8 + (torch.arange(n_per) % 8)])
        logits = torch.randn(2 * n_per, 16, generator=rng) * 0.4
        for i, y in enumerate(labels.tolist()):
            logits[i, y] += 3.5
        # Inflate new-domain logits (classes 8..15)
        logits[:, 8:] = logits[:, 8:] * 2.2 + 4.5

        old_preds_before = logits[:n_per].argmax(dim=-1)
        hijack_before = float((old_preds_before >= 8).float().mean().item())
        self.assertGreater(hijack_before, 0.7)

        bic = BiCCalibrator()
        audit = bic.fit(logits, labels, steps=300, lr=0.08)
        cal_logits = bic.apply(logits)
        # Old logits strictly unchanged
        self.assertTrue(torch.equal(cal_logits[:, :8], logits[:, :8]))
        old_preds_after = cal_logits[:n_per].argmax(dim=-1)
        hijack_after = float((old_preds_after >= 8).float().mean().item())
        self.assertLess(hijack_after, 0.05)
        self.assertGreater(audit["acc_after"], 0.95)
        self.assertLess(audit["nll_after"], audit["nll_before"])
        self.assertEqual(bic.extra_inference_params, 2)
        self.assertGreater(bic.alpha, 0.0)
        self.assertLess(bic.beta, -1.0)

    def test_weight_align_exact_norm_ratio(self) -> None:
        torch.manual_seed(3)
        w = torch.randn(16, 64)
        # Normalize old rows to norm 1.0 and new rows to norm 3.0
        w[:8] = w[:8] / w[:8].norm(p=2, dim=-1, keepdim=True) * 1.0
        w[8:] = w[8:] / w[8:].norm(p=2, dim=-1, keepdim=True) * 3.0

        w_aligned, audit = weight_align_readout(w, old_indices=range(0, 8), new_indices=range(8, 16))
        self.assertAlmostEqual(audit["gamma"], 1.0 / 3.0, places=5)
        self.assertAlmostEqual(audit["mean_old_norm_after"], audit["mean_new_norm_after"], places=5)
        self.assertTrue(torch.equal(w_aligned[:8], w[:8]))
        self.assertEqual(audit["replay_bytes"], 0)
        self.assertEqual(audit["extra_inference_params"], 0)


class TestTLCMethods(unittest.TestCase):
    def test_crest_routing_and_zero_drift_rejection(self) -> None:
        torch.manual_seed(11)
        # Construct well-separated domain A, domain B, and orthogonal OOD LM features
        d = 32
        base_a = torch.zeros(d); base_a[:8] = 1.0
        base_b = torch.zeros(d); base_b[8:16] = 1.0
        base_lm = torch.zeros(d); base_lm[16:] = 1.0

        h_a = base_a + 0.08 * torch.randn(40, d)
        h_b = base_b + 0.08 * torch.randn(40, d)
        h_lm = base_lm + 0.08 * torch.randn(20, d)

        pa, stats_a = fit_spherical_prototypes(h_a, num_prototypes=4, seed=1)
        pb, stats_b = fit_spherical_prototypes(h_b, num_prototypes=4, seed=2)
        self.assertGreater(stats_a["mean_sim"], 0.9)
        self.assertGreater(stats_b["mean_sim"], 0.9)

        router = CRESTPrototypeRouter(pa, pb, min_similarity=0.5, margin=0.05, temperature=0.05)
        ra = router.route(h_a)
        rb = router.route(h_b)
        rlm = router.route(h_lm)

        self.assertTrue(bool((ra["g_a"] == 1.0).all().item()))
        self.assertTrue(bool((ra["g_b"] == 0.0).all().item()))
        self.assertTrue(bool((rb["g_b"] == 1.0).all().item()))
        self.assertTrue(bool((rb["g_a"] == 0.0).all().item()))
        self.assertTrue(bool(rlm["rejected"].all().item()))
        self.assertTrue(bool((rlm["g_a"] == 0.0).all().item()))
        self.assertTrue(bool((rlm["g_b"] == 0.0).all().item()))

        # DualChannelLoRALinear produces bit-exact base output when rejected (g_a=g_b=0)
        dense = nn.Linear(d, d, bias=False)
        fa = LoRAFactors(torch.randn(4, d), torch.randn(d, 4), 2.0)
        fb = LoRAFactors(torch.randn(4, d), torch.randn(d, 4), 2.0)
        dual = DualChannelLoRALinear(dense, fa, fb)
        x = torch.randn(5, 3, d)
        dual.set_gates(torch.zeros(5), torch.zeros(5))
        self.assertTrue(torch.equal(dual(x), dense(x)))

    def test_sparc_zero_replay_calibration(self) -> None:
        # Domain A has mean 1.0, std 1.0; Domain B is shifted (+6.0) and inflated (3.0x)
        torch.manual_seed(5)
        in_a = torch.randn(100, 8) * 1.0 + 1.0
        in_b = torch.randn(100, 8) * 3.0 + 7.0
        sa = PartitionSummaryStats.from_in_domain_logits(in_a)
        sb = PartitionSummaryStats.from_in_domain_logits(in_b)

        sparc = SPARCZeroReplayCalibrator(sa, sb, crest_prior_weight=1.0)
        self.assertEqual(sparc.replay_bytes, 0)
        self.assertLess(sparc.scale_b, sparc.scale_a)

        # On a Domain A sample whose raw logits are hijacked by Domain B's +6 shift
        raw = torch.zeros(4, 16)
        raw[:, 2] = 3.0   # true class 2 in Domain A
        raw[:, :8] += 1.0
        raw[:, 8:] = 6.5  # Domain B baseline hijacks raw argmax!
        self.assertTrue(bool((raw.argmax(dim=-1) >= 8).all().item()))

        cal = sparc.calibrate_logits(raw, g_a=torch.ones(4), g_b=torch.zeros(4), rejected=torch.zeros(4, dtype=torch.bool))
        self.assertTrue(bool((cal.argmax(dim=-1) == 2).all().item()))

    def test_tlc_fold_cmaes_and_nsr_single_dense(self) -> None:
        torch.manual_seed(9)
        da = {"model.layers.20.mlp.up_proj.weight": torch.randn(8, 8) * 0.1}
        db = {"model.layers.20.mlp.up_proj.weight": torch.randn(8, 8) * 0.1}
        ro = torch.randn(16, 16)
        ro[8:] *= 2.5

        def fake_eval(deltas: dict[str, torch.Tensor], readout: torch.Tensor) -> dict[str, float]:
            ratio = float(readout[8:].norm() / (readout[:8].norm() + 1e-6))
            pen = abs(ratio - 1.0)
            return {"acc_a": max(0.0, 0.9 - 0.3 * pen), "acc_b": 0.9, "hijack_rate": min(1.0, 0.4 * pen), "cal_nll": 0.3 + pen}

        best_d, best_ro, audit = run_tlc_fold_sep_cmaes(
            da, db, ro, fake_eval, population_size=4, generations=2, seed=0
        )
        self.assertIn("model.layers.20.mlp.up_proj.weight", best_d)
        self.assertEqual(best_ro.shape, (16, 16))
        self.assertEqual(audit["candidates_evaluated"], 1 + 4 * 2)

        # Test Stage 2 NSR single-dense readout finetuning
        h = torch.randn(64, 16)
        y = torch.arange(64) % 16
        for i in range(64):
            h[i, y[i]] += 2.5
        w_init = torch.eye(16)
        w_init[8:] *= 3.0  # induce hijack
        w_out, nsr_audit = nsr_readout_finetune_single_dense(w_init, h, y, steps=60, lr=0.05)
        self.assertEqual(w_out.shape, w_init.shape)
        self.assertEqual(nsr_audit["extra_inference_params"], 0)
        self.assertLessEqual(nsr_audit["nll_after"], nsr_audit["nll_before"])
        self.assertGreaterEqual(nsr_audit["acc_after"], nsr_audit["acc_before"])


class TestStatsCI(unittest.TestCase):
    def test_wilson_ci_analytical(self) -> None:
        # Exact closed-form check at k=80, n=100
        lo, hi = wilson_ci(80, 100)
        p = 0.8
        z = Z_95
        denom = 1.0 + z * z / 100.0
        center = (p + z * z / 200.0) / denom
        margin = (z / denom) * math.sqrt(p * (1 - p) / 100.0 + z * z / 40000.0)
        self.assertAlmostEqual(lo, center - margin, places=10)
        self.assertAlmostEqual(hi, center + margin, places=10)

        # Boundary checks: 0/100 and 100/100
        lo0, hi0 = wilson_ci(0, 100)
        self.assertEqual(lo0, 0.0)
        self.assertGreater(hi0, 0.0)
        lo1, hi1 = wilson_ci(100, 100)
        self.assertLess(lo1, 1.0)
        self.assertEqual(hi1, 1.0)

    def test_bootstrap_and_paired_diff_ci(self) -> None:
        a = [1] * 85 + [0] * 15
        b = [1] * 60 + [0] * 40
        ci1 = bootstrap_ci(a, n_resamples=2000, seed=42)
        ci2 = bootstrap_ci(a, n_resamples=2000, seed=42)
        self.assertEqual(ci1, ci2)
        self.assertLess(ci1[0], 0.85)
        self.assertGreater(ci1[1], 0.85)

        diff, (d_lo, d_hi) = paired_diff_bootstrap_ci(a, b, n_resamples=2000, seed=42)
        self.assertAlmostEqual(diff, 0.25, places=6)
        self.assertGreater(d_lo, 0.15)
        self.assertLess(d_hi, 0.35)

    def test_mcnemar_exact_p(self) -> None:
        # 10 discordant pairs all favoring A (n10=10, n01=0) -> exact two-sided p = 2 * 0.5^10 = 1/512
        a = [1] * 15 + [0] * 5
        b = [1] * 5 + [0] * 15
        res = mcnemar_test(a, b)
        self.assertEqual(res["n10"], 10)
        self.assertEqual(res["n01"], 0)
        self.assertAlmostEqual(res["exact_p"], 2.0 * (0.5 ** 10), places=12)
        self.assertTrue(res["significant_p05"])

        # Identical outcomes -> p = 1.0
        tie = mcnemar_test(a, a)
        self.assertEqual(tie["exact_p"], 1.0)
        self.assertFalse(tie["significant_p05"])

        # Honest winner check
        comp = paired_comparison_summary("ours", b, "baseline", a, higher_is_better=True, n_resamples=500)
        self.assertEqual(comp["winner"], "baseline")
        self.assertLess(comp["diff_a_minus_b"], 0.0)

    def test_aggregate_across_seeds_schema(self) -> None:
        fake_runs = []
        for s in (0, 1, 2):
            methods = {}
            for idx, m_name in enumerate(METHOD_ORDER):
                p_old = min(0.95, 0.55 + 0.06 * idx)
                n_ok = int(round(150 * p_old))
                old_vec = [1] * n_ok + [0] * (150 - n_ok)
                new_vec = [1] * 135 + [0] * 15
                ab_vec = [1] * (60 + 5 * idx) + [0] * (40 - 5 * idx)
                hij_vec = [0] * n_ok + [1] * (150 - n_ok)
                methods[m_name] = {
                    "outcomes": {
                        "old_domain": old_vec,
                        "new_domain": new_vec,
                        "unseen_compositional": ab_vec,
                        "overall": old_vec + new_vec + ab_vec,
                        "readout_hijack": hij_vec,
                    },
                    "heldout_nll_overall": 0.4 - 0.02 * idx,
                    "delta_lm_nll": 0.0 if m_name == "method5_tlc_assemble_sparc" else 0.01,
                    "replay_bytes": 4096 if m_name in ("method3_bic_cvpr19", "method6_tlc_fold_single_dense") else 0,
                    "extra_inference_params": 2 if m_name == "method3_bic_cvpr19" else (1000 if m_name == "method5_tlc_assemble_sparc" else 0),
                    "merge_wall_seconds": 0.5,
                    "eval_wall_seconds": 2.0,
                }
            fake_runs.append({"seed": s, "methods": methods})
        summaries, pairs = aggregate_across_seeds(fake_runs, n_bootstrap=400)
        self.assertEqual(set(summaries.keys()), set(METHOD_ORDER))
        self.assertEqual(summaries["method5_tlc_assemble_sparc"]["overall_acc"]["pooled_total"], 1200)
        self.assertIn("ours_tlc_assemble_sparc_vs_baselines", pairs)
        self.assertIn("ours_tlc_fold_single_dense_vs_baselines", pairs)
        self.assertEqual(len(pairs["ours_tlc_assemble_sparc_vs_baselines"]), 5)
        self.assertEqual(len(pairs["ours_tlc_fold_single_dense_vs_baselines"]), 5)


class TestDataset400(unittest.TestCase):
    def test_counts_and_zero_overlap_and_determinism(self) -> None:
        splits1, lm1, audit1 = build_dataset_400(seed=2026042)
        splits2, lm2, audit2 = build_dataset_400(seed=2026042)

        self.assertEqual(audit1["split_sha256"], audit2["split_sha256"])
        self.assertEqual(len(splits1["train_A"]), 200)
        self.assertEqual(len(splits1["cal_A"]), 32)
        self.assertEqual(len(splits1["test_A"]), 150)
        self.assertEqual(len(splits1["train_B"]), 200)
        self.assertEqual(len(splits1["cal_B"]), 32)
        self.assertEqual(len(splits1["test_B"]), 150)
        self.assertEqual(len(splits1["test_AB"]), 100)
        self.assertEqual(len(lm1), 32)
        self.assertEqual(audit1["heldout_reasoning_total"], 400)
        self.assertTrue(audit1["all_pairs_zero_overlap"])
        self.assertEqual(audit1["max_id_overlap"], 0)
        self.assertEqual(audit1["max_normalized_text_overlap"], 0)
        self.assertGreater(audit1["cal_A_utf8_bytes"], 0)

        # Label partition invariants
        self.assertTrue(all(ex.answer in DOMAIN_A_LABELS and ex.target_partition == 0 for ex in splits1["test_A"]))
        self.assertTrue(all(ex.answer in DOMAIN_B_LABELS and ex.target_partition == 1 for ex in splits1["test_B"]))
        ab_a = sum(1 for ex in splits1["test_AB"] if ex.target_partition == 0)
        ab_b = sum(1 for ex in splits1["test_AB"] if ex.target_partition == 1)
        self.assertEqual((ab_a, ab_b), (50, 50))


class TestGuards(unittest.TestCase):
    def test_concurrent_safe_integrity_guards_and_atomic_publish(self) -> None:
        self.assertEqual(len(SEALED_31_RUNS), 31)
        baseline = capture_integrity_baseline(root=ROOT)
        report = assert_integrity_unchanged(baseline, root=ROOT)
        self.assertTrue(report["sealed_31_runs"])
        self.assertEqual(report["sealed_31_verified_count"], 31)
        self.assertTrue(report["locked_77_sources"])
        self.assertEqual(report["locked_77_sources_verified_count"], 77)
        self.assertTrue(report["fixed_4_corpus_docs"])
        self.assertEqual(report["fixed_4_corpus_docs_verified_count"], 4)
        self.assertTrue(report["git_diff_empty"])
        self.assertFalse(report["runs_total_count_hardcoded"])

        # Sealed path must be rejected
        sealed_target = ROOT / next(iter(SEALED_31_RUNS))
        with self.assertRaises(ProtocolError):
            validate_output_path(sealed_target, formal=True, root=ROOT)

        # Official path rejected when formal=False
        with self.assertRaises(ProtocolError):
            validate_output_path(ROOT / OFFICIAL_RESULTS_PATH, formal=False, root=ROOT)

        # Atomic 0o644 publish outside workspace succeeds
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "smoke.json"
            dest = publish_results_json(out_file, {"ok": True}, formal=False, baseline=baseline, root=ROOT)
            self.assertTrue(dest.is_file())
            mode = stat.S_IMODE(os.stat(dest).st_mode)
            self.assertEqual(mode, 0o644)
            self.assertEqual(json.loads(dest.read_text(encoding="utf-8")), {"ok": True})


if __name__ == "__main__":
    unittest.main()
