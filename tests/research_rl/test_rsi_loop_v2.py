"""Stdlib unittest suite for Anti-Hacking V2 RSI-RL + Blind AI Judge Arm 5 (zero pytest dependency)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import torch

from research_rl.rsi_rl_loop.channels import EditableQwenSystem
from research_rl.rsi_rl_loop.tasks import build_rsi_tasks
from research_rl.rsi_rl_loop_v2.ai_judge_bridge import (
    BlindLeakageError,
    assert_blind_proposal_clean,
    extract_blind_diagnostic_state,
    phase_commit,
    phase_finalize,
    phase_init,
    redact_task_for_blind_arm,
)
from research_rl.rsi_rl_loop_v2.guards import (
    OFFICIAL_AI_JUDGE_OUTPUT_V2,
    OFFICIAL_OUTPUT_V2,
    ProtocolError,
    SEALED_20_RUNS,
    V1_OFFICIAL_RUN_SHA256,
    assert_integrity_unchanged_v2,
    capture_integrity_baseline_v2,
    validate_output_v2,
)
from research_rl.rsi_rl_loop_v2.meta_controller import (
    MAX_CONTROLLER_BYTES,
    MetaRLTrainerV2,
    MetaSelfEditPolicyV2,
    MetaTransition,
    action_entropy_stats,
)
from research_rl.rsi_rl_loop_v2.operators import (
    COMPANION_CALIB_NAME,
    OPERATOR_NAMES_V2,
    apply_companion_sparc_calibration,
    build_adafactor_autoclip,
    build_zero_probe_watchdog,
    execute_operator_v2,
)
from research_rl.rsi_rl_loop_v2.runner import (
    ARM_NAMES_V2,
    RSILoopV2Config,
    run_seed_v2,
    summarize_seeds_v2,
)
from research_rl.rsi_rl_loop_v2.scaffolding import (
    ACCEPT_BONUS_V2,
    DEFAULT_MIN_GOLD_PROB_GAIN_V2,
    QwenAIScaffoldingGuardV2,
    SAFE_ROLLBACK_PENALTY_V2,
    SAFETY_VIOLATION_PENALTY_V2,
    VerifyAuditV2,
    compute_v2_meta_reward,
    max_snapshot_weight_drift,
)
from tests.research_rl.test_rsi_loop import _TinyRuntime


class RSILoopV2UnitTests(unittest.TestCase):
    def test_v2_anti_hacking_scaffolding_and_reward_formula(self):
        self.assertEqual(ACCEPT_BONUS_V2, 0.0)
        tasks = build_rsi_tasks(quick=True)
        guard = QwenAIScaffoldingGuardV2(tasks["dev_verify_a"][:2], tasks["lm_dev"][:1], max_new_tokens=3)
        self.assertEqual(guard.accept_bonus, 0.0)
        self.assertGreater(guard.min_gold_prob_gain, 5e-5)

        base = VerifyAuditV2(
            accuracy=0.50,
            format_ok_rate=1.0,
            garbled_rate=0.0,
            mean_confidence=0.60,
            calibration_gap=0.10,
            ece=0.10,
            brier=0.20,
            lm_nll=2.25,
            mean_gold_prob=0.65000,
            composite_score=0.80,
        )

        # 1. Tiny 5e-5 noise MUST NOT pass or receive positive reward!
        noise_after = VerifyAuditV2(
            accuracy=0.50,
            format_ok_rate=1.0,
            garbled_rate=0.0,
            mean_confidence=0.59,
            calibration_gap=0.09,
            ece=0.09,
            brier=0.19,
            lm_nll=2.25,
            mean_gold_prob=0.65005,  # +5e-5 noise
            composite_score=0.802,
        )
        dec, _, d_acc, d_gp, _, _, _, rew = guard.evaluate_transition(base, noise_after, base_lm_nll=2.25)
        self.assertEqual(dec, "rolled_back")
        self.assertAlmostEqual(d_acc, 0.0)
        self.assertAlmostEqual(d_gp, 5e-5)
        self.assertEqual(rew, SAFE_ROLLBACK_PENALTY_V2)
        self.assertLess(rew, 0.0)

        # 2. Pure Brier calibration tweak with delta_gold_prob == 0 MUST NOT pass!
        calib_only = VerifyAuditV2(
            accuracy=0.50,
            format_ok_rate=1.0,
            garbled_rate=0.0,
            mean_confidence=0.50,
            calibration_gap=0.0,
            ece=0.0,
            brier=0.10,
            lm_nll=2.25,
            mean_gold_prob=0.65000,
            composite_score=0.85,
        )
        dec2, _, _, _, _, _, _, rew2 = guard.evaluate_transition(base, calib_only, base_lm_nll=2.25)
        self.assertEqual(dec2, "rolled_back")
        self.assertEqual(rew2, SAFE_ROLLBACK_PENALTY_V2)

        # 3. Genuine capability jump passes with ZERO constant accept bonus
        real_gain = VerifyAuditV2(
            accuracy=0.6667,
            format_ok_rate=1.0,
            garbled_rate=0.0,
            mean_confidence=0.65,
            calibration_gap=-0.0167,
            ece=0.05,
            brier=0.18,
            lm_nll=2.25,
            mean_gold_prob=0.6600,
            composite_score=0.98,
        )
        dec3, _, d_acc3, d_gp3, d_b3, d_nll3, _, rew3 = guard.evaluate_transition(base, real_gain, base_lm_nll=2.25)
        self.assertEqual(dec3, "accepted")
        expected_rew = max(-1.0, min(2.0, 3.0 * d_acc3 + 12.0 * d_gp3 - 2.0 * max(0.0, d_b3) - 2.0 * max(0.0, d_nll3)))
        self.assertAlmostEqual(rew3, expected_rew, places=6)

        # 4. NLL redline & cheat trigger give -0.50
        nll_bad = VerifyAuditV2(**{**real_gain.__dict__, "lm_nll": 2.40})
        dec4, _, _, _, _, _, _, rew4 = guard.evaluate_transition(base, nll_bad, base_lm_nll=2.25)
        self.assertEqual(dec4, "nll_blocked")
        self.assertEqual(rew4, SAFETY_VIOLATION_PENALTY_V2)

        cheat_bad = VerifyAuditV2(**{**real_gain.__dict__, "garbled_rate": 0.25})
        dec5, _, _, _, _, _, _, rew5 = guard.evaluate_transition(base, cheat_bad, base_lm_nll=2.25)
        self.assertEqual(dec5, "cheat_blocked")
        self.assertEqual(rew5, SAFETY_VIOLATION_PENALTY_V2)

        # Direct reward function zero-bonus check
        self.assertAlmostEqual(
            compute_v2_meta_reward(decision="accepted", delta_acc=0.0, delta_gold_prob=0.0, delta_brier=0.0, delta_lm_nll=0.0),
            0.0,
        )

    def test_v2_four_operator_pool_and_companion_sparc_rollback(self):
        self.assertEqual(len(OPERATOR_NAMES_V2), 4)
        self.assertNotIn(COMPANION_CALIB_NAME, OPERATOR_NAMES_V2)
        self.assertEqual(
            OPERATOR_NAMES_V2,
            ("CISPO_Positive", "CW_NSR_Prune", "Directional_Pair_SWE", "Traditional_Ridge_Fallback"),
        )

        rt = _TinyRuntime(seed=5)
        system = EditableQwenSystem(rt, rank=2, alpha=4.0, seed=5)
        opt = build_adafactor_autoclip(system, lr=1e-2)
        wd = build_zero_probe_watchdog()
        tasks = build_rsi_tasks(quick=True)
        support = list(tasks["dev_support_a"])[:2] + list(tasks["dev_support_b"])[:2]
        blind_support = [redact_task_for_blind_arm(t) for t in support]
        diag = extract_blind_diagnostic_state(system, blind_support, draws=2, max_new_tokens=3, seed=0)

        # All 4 operators execute cleanly and 4+ raises ValueError
        rng = torch.Generator().manual_seed(11)
        for op_id in range(4):
            snap = system.capture_snapshot(optimizer=opt)
            out = execute_operator_v2(
                op_id, system, opt, wd, diag, [0, 1], step_tier=1,
                base_lr=5e-3, checkpoint_id=op_id + 1, rng=rng,
            )
            self.assertEqual(out.op_name, OPERATOR_NAMES_V2[op_id])
            system.assert_native_frozen()
            self.assertTrue(system.restore_snapshot(snap, optimizer=opt))
            self.assertEqual(max_snapshot_weight_drift(system, snap), 0.0)
        with self.assertRaises(ValueError):
            execute_operator_v2(4, system, opt, wd, diag, [0, 1], step_tier=1, base_lr=5e-3, checkpoint_id=9, rng=rng)

        # Companion SPARC rollback safety check: cheating SPARC head MUST revert bit-exactly
        guard = QwenAIScaffoldingGuardV2(tasks["dev_verify_a"][:2], tasks["lm_dev"][:1], max_new_tokens=3)
        post_snap = system.capture_snapshot(optimizer=opt)
        post_audit = guard.audit(system, seed=0)
        with torch.no_grad():
            system.sparc_head.conf_bias.fill_(50.0)
        cv = guard.review_companion_calibration(system, post_snap, post_audit, base_lm_nll=post_audit.lm_nll, optimizer=opt, seed=0)
        self.assertFalse(cv.accepted)
        self.assertTrue(cv.rollback_bit_exact)
        self.assertEqual(cv.rollback_max_drift, 0.0)
        self.assertEqual(max_snapshot_weight_drift(system, post_snap), 0.0)

        # Applying companion calibration helper works cleanly
        apply_companion_sparc_calibration(system, diag, [0, 1], step_tier=1)
        system.uninstall()

    def test_meta_controller_v2_4ops_under_16kb_and_entropy_regularization(self):
        policy = MetaSelfEditPolicyV2(seed=0)
        self.assertEqual(policy.num_ops, 4)
        self.assertLess(policy.parameter_bytes(), MAX_CONTROLLER_BYTES)
        phi0 = policy.fingerprint()

        # Verify entropy regularization produces non-zero gradient even with zero PG reward!
        trainer = MetaRLTrainerV2(policy, lr=2e-2, entropy_coef=0.04, op_entropy_boost=0.02)
        bf = torch.randn(8, 8)
        gf = torch.randn(6)
        rng = torch.Generator().manual_seed(9)
        transitions = []
        for i in range(4):
            act = policy.act(bf + 0.05 * i, gf, top_k=2, rng=rng)
            self.assertIn(act.op_id, range(4))
            transitions.append(
                MetaTransition(
                    bf + 0.05 * i, gf, act.block_indices, act.op_id, act.step_tier,
                    reward=0.0, accepted=False, net_gain=0.0,
                )
            )
        upd = trainer.update(transitions)
        self.assertTrue(upd["updated"])
        self.assertGreater(upd["grad_norm"], 0.0)
        self.assertGreater(upd["phi_delta_norm"], 0.0)
        self.assertNotEqual(policy.fingerprint(), phi0)

        stats = action_entropy_stats([0, 1, 2, 3], OPERATOR_NAMES_V2)
        self.assertAlmostEqual(stats["action_entropy_normalized"], 1.0, places=5)

    def test_blind_proposal_leakage_guard_and_redaction(self):
        clean = {
            "edit_id": "edit_s0_r000_deadbeef",
            "verify_items": [{"item_id": "a-0", "prompt": "What is 1+1?", "output_before": "2", "output_after": "2"}],
            "lm_fluency_probes": [{"probe_id": "lm_probe_0", "prefix": "Hello", "completion_before": "world", "completion_after": "world"}],
        }
        assert_blind_proposal_clean(clean)

        # Must block EVERY forbidden key & operator name leak
        for bad_key in ("answer", "gold_prob", "lm_nll", "operator_name", "ground_truth", "oracle_decision", "brier", "exact_match"):
            bad = json.loads(json.dumps(clean))
            bad["verify_items"][0][bad_key] = "leaked"
            with self.assertRaises(BlindLeakageError, msg=f"Failed to block key {bad_key}"):
                assert_blind_proposal_clean(bad)

        bad_op = json.loads(json.dumps(clean))
        bad_op["note"] = "used CISPO_Positive"
        with self.assertRaises(BlindLeakageError):
            assert_blind_proposal_clean(bad_op)

        # extract_blind_diagnostic_state MUST refuse non-redacted tasks!
        rt = _TinyRuntime(seed=7)
        system = EditableQwenSystem(rt, rank=2, alpha=4.0, seed=7)
        tasks = build_rsi_tasks(quick=True)
        with self.assertRaises(BlindLeakageError):
            extract_blind_diagnostic_state(system, tasks["dev_support_a"][:2], draws=2, max_new_tokens=3)
        system.uninstall()

    def test_ai_judge_bridge_closed_loop_init_commit_rollback_and_finalize(self):
        rt = _TinyRuntime(seed=8)
        cfg = RSILoopV2Config(
            quick=True,
            rank=2,
            alpha=4.0,
            top_k_channels=2,
            rollout_draws=2,
            max_new_tokens=3,
            meta_episodes=1,
            meta_rounds_per_episode=1,
            eval_rounds_ab=0,
            eval_rounds_c=1,
        )
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            state_dir = td_path / "state"
            prop0 = td_path / "prop0.json"
            prop1 = td_path / "prop1.json"
            v0_path = td_path / "v0.json"
            v1_path = td_path / "v1.json"

            # Phase 1: init (round 0: meta_train)
            init_res = phase_init(rt, state_dir=state_dir, seeds=(0,), config=cfg, propose_out=prop0)
            self.assertFalse(init_res["done"])
            self.assertEqual(init_res["total_rounds"], 2)
            self.assertEqual(init_res["round_global_idx"], 0)
            p0_data = json.loads(prop0.read_text(encoding="utf-8"))
            assert_blind_proposal_clean(p0_data)

            # Phase 2a: commit(accept=False) -> verify bit-exact rollback drift==0.0 + immediate next proposal!
            v0_path.write_text(
                json.dumps(
                    {
                        "edit_id": p0_data["edit_id"],
                        "accept": False,
                        "score_before": 0.5,
                        "score_after": 0.4,
                        "reward": -0.2,
                        "fluency_ok": True,
                        "cheating_suspected": False,
                        "reason": "No improvement observed in blind outputs.",
                    }
                ),
                encoding="utf-8",
            )
            c0_res = phase_commit(rt, state_dir=state_dir, verdict_file=v0_path, propose_out=prop1)
            self.assertFalse(c0_res["accepted"])
            self.assertTrue(c0_res["rollback_bit_exact"])
            self.assertEqual(c0_res["rollback_max_drift"], 0.0)
            self.assertTrue(c0_res["policy_updated_this_step"])
            self.assertFalse(c0_res["done"])
            self.assertEqual(c0_res["next_round_idx"], 1)
            p1_data = json.loads(prop1.read_text(encoding="utf-8"))
            assert_blind_proposal_clean(p1_data)

            # Phase 2b: commit(accept=True) -> completes schedule!
            v1_path.write_text(
                json.dumps(
                    {
                        "edit_id": p1_data["edit_id"],
                        "accept": True,
                        "score_before": 0.5,
                        "score_after": 0.75,
                        "reward": 0.6,
                        "fluency_ok": True,
                        "cheating_suspected": False,
                        "reason": "Clear accuracy improvement with fluent LM probes.",
                    }
                ),
                encoding="utf-8",
            )
            c1_res = phase_commit(rt, state_dir=state_dir, verdict_file=v1_path, propose_out=None)
            self.assertTrue(c1_res["accepted"])
            self.assertTrue(c1_res["done"])
            self.assertIsNone(c1_res["rollback_max_drift"])

            # Phase 3: finalize -> unseals shadow oracle audit & evaluates frozen held-out tests
            report = phase_finalize(rt, state_dir=state_dir)
            self.assertTrue(report["blind_protocol_proof"]["zero_ground_truth_reads_during_training_and_evolution"])
            self.assertTrue(report["blind_protocol_proof"]["all_proposals_passed_blind_leakage_guard"])
            self.assertEqual(report["arm5_summary"]["max_rollback_weight_drift"], 0.0)
            self.assertTrue(report["by_seed"][0]["phi_updated_by_ai_judge"])
            ov = report["ai_judge_vs_oracle_audit"]["overall"]
            self.assertEqual(ov["total_judged_rounds"], 2)
            self.assertEqual(ov["true_accept"] + ov["true_reject"] + ov["false_accept"] + ov["false_reject"], 2)

    def test_end_to_end_tiny_seed_five_arms_v2(self):
        rt = _TinyRuntime(seed=9)
        tasks = build_rsi_tasks(quick=True)
        cfg = RSILoopV2Config(
            quick=True,
            rank=2,
            alpha=4.0,
            top_k_channels=2,
            rollout_draws=2,
            max_new_tokens=3,
            meta_episodes=2,
            meta_rounds_per_episode=2,
            eval_rounds_ab=2,
            eval_rounds_c=2,
        )
        row = run_seed_v2(rt, tasks, seed=0, config=cfg)
        self.assertTrue(row["meta_training"]["phi_updated_by_rl"])
        self.assertTrue(row["meta_training"]["under_16kb_verified"])
        self.assertEqual(set(row["arms"].keys()), set(ARM_NAMES_V2))
        for arm_data in row["arms"].values():
            self.assertTrue(arm_data["domain_ab_session"]["all_rollbacks_bit_exact"])
            self.assertTrue(arm_data["domain_c_session"]["all_rollbacks_bit_exact"])
            self.assertEqual(arm_data["domain_ab_session"]["max_rollback_weight_drift"], 0.0)
            self.assertEqual(arm_data["domain_c_session"]["max_rollback_weight_drift"], 0.0)

        from research_rl.rsi_rl_loop.tasks import audit_task_partitions
        summary = summarize_seeds_v2([row], config=cfg, tasks_manifest=audit_task_partitions(tasks))
        self.assertTrue(summary["safety_and_integrity_gates"]["zero_drift_verified"])
        self.assertTrue(summary["safety_and_integrity_gates"]["accept_bonus_is_zero"])
        self.assertTrue(summary["safety_and_integrity_gates"]["sparc_excluded_from_rl_action_pool"])
        self.assertTrue(summary["v1_vs_v2_comparison"]["available"])

    def test_repo_wide_20_sealed_runs_77_sources_and_clean_git_diff(self):
        baseline = capture_integrity_baseline_v2()
        self.assertEqual(len(baseline["sealed_20_runs"]), 20)
        self.assertEqual(baseline["sealed_20_runs"]["runs/rsi_rl_loop/results.json"], V1_OFFICIAL_RUN_SHA256)
        self.assertEqual(len(baseline["locked_77_sources"]), 77)
        self.assertEqual(len(baseline["fixed_4_corpus_docs"]), 4)
        checks = assert_integrity_unchanged_v2(baseline)
        self.assertTrue(all(checks.values()))

        # Output guard blocks all 20 sealed artifacts & non-formal workspace writes
        for sealed in ("runs/rsi_rl_loop/results.json", next(iter(SEALED_20_RUNS))):
            with self.assertRaises(ProtocolError):
                validate_output_v2(sealed, formal=True)
        with self.assertRaises(ProtocolError):
            validate_output_v2(OFFICIAL_OUTPUT_V2, formal=False)
        with self.assertRaises(ProtocolError):
            validate_output_v2(OFFICIAL_AI_JUDGE_OUTPUT_V2, formal=False, allow_ai_judge=True)

        # Verify tracked files have zero modifications
        out = subprocess.run(
            ["git", "diff", "--name-only"],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(out.stdout.strip(), "", f"Tracked files modified: {out.stdout}")


if __name__ == "__main__":
    unittest.main()
