"""Comprehensive stdlib unittest suite for Item #45: Cross-Tokenizer Detachable Conversion Bridges."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import tempfile
import unittest

import torch

from research_rl.c1_advisor_baselines.stats_ci import (
    bootstrap_ci,
    mcnemar_test,
    paired_diff_bootstrap_ci,
    wilson_ci,
)
from research_rl.cross_tok_bridge.benchmark import (
    ARM_ORDER,
    BenchmarkConfig,
    CrossVocabStudent,
    build_cpu_mock_runtime,
    run_benchmark_with_runtime,
)
from research_rl.cross_tok_bridge.bridges import (
    BLDByteBridge,
    DetachableBridgeHost,
    TeacherTokenByteCache,
    TeacherTopKStep,
    XTokenProjBridge,
    XTokenSparseProjector,
    align_teacher_topk_to_student,
    marginalize_teacher_topk_to_bytes,
)
from research_rl.cross_tok_bridge.custom_tokenizer import (
    BYTE_EOS_CLASS,
    CustomHybridBPETokenizer,
    NUM_BYTE_CLASSES,
    audit_tokenizer_mismatch,
)
from research_rl.cross_tok_bridge.datasets_300 import (
    build_dataset_300,
    extract_final_answer,
    verify_cross_tok_answer,
)
from research_rl.cross_tok_bridge.guards import (
    OFFICIAL_RESULTS_PATH,
    ProtocolError,
    ROOT,
    assert_integrity_unchanged,
    capture_integrity_baseline,
    publish_results_json,
    validate_output_path,
)


class TestCustomTokenizerMismatchAndRoundtrip(unittest.TestCase):
    def test_vocab_bounds_and_deterministic_fingerprint(self) -> None:
        tok_a = CustomHybridBPETokenizer(vocab_size=512)
        tok_b = CustomHybridBPETokenizer(vocab_size=512)
        self.assertEqual(len(tok_a), 512)
        self.assertGreaterEqual(len(tok_a), 384)
        self.assertLessEqual(len(tok_a), 1024)
        self.assertEqual(tok_a.vocab_fingerprint(), tok_b.vocab_fingerprint())
        with self.assertRaises(ValueError):
            CustomHybridBPETokenizer(vocab_size=300)
        with self.assertRaises(ValueError):
            CustomHybridBPETokenizer(vocab_size=2048)

    def test_utf8_roundtrip_100_percent_lossless(self) -> None:
        tok = CustomHybridBPETokenizer(vocab_size=512)
        samples = [
            "Compute (18 + 27) - 9. Format: mid=<step1> ans=<final>",
            "mid=45 ans=36",
            "x = 12\nif x > 10:\n    x = x - 3\nelse:\n    x = x + 5",
            "FSM cycle A->B->C->D->A. Start at C, apply [1, 0].",
            "跨词表可拆卸转化桥：中文、ASCII、emoji 🚀🔥 与负号 -128 均须 100% 无损往返！",
            "   leading and trailing\twhitespace\n\n",
        ]
        audit = tok.verify_utf8_roundtrip(samples)
        self.assertTrue(audit["lossless_verified"])
        self.assertEqual(audit["exact_roundtrip_rate"], 1.0)
        self.assertEqual(audit["exact_span_rate"], 1.0)

    def test_cross_tokenizer_strict_mismatch_audit(self) -> None:
        runtime = build_cpu_mock_runtime(seed=0)
        student_tok = CustomHybridBPETokenizer(vocab_size=512)
        bundle = build_dataset_300(dataset_seed=2026045)
        texts = [f"{t.prompt} {t.answer}" for t in bundle.heldout_id[:30] + bundle.heldout_ood[:20]]
        audit = audit_tokenizer_mismatch(runtime.tokenizer, student_tok, texts)
        self.assertNotEqual(audit.teacher_vocab_size, audit.student_vocab_size)
        self.assertTrue(audit.vocab_size_mismatch)
        self.assertGreaterEqual(audit.boundary_mismatch_fraction, 0.90)
        self.assertEqual(audit.utf8_roundtrip_exact_fraction, 1.0)
        self.assertTrue(audit.tokenizer_mismatch_verified)


class TestByteMarginalizationAndXTokenProjection(unittest.TestCase):
    def test_bld_byte_probability_conservation_and_prefix_conditioning(self) -> None:
        candidates = [
            (b"mid=", False, 0.50),
            (b"max(", False, 0.25),
            (b"min(", False, 0.15),
            (b"", True, 0.10),
        ]
        # At offset 0 (empty prefix): 'm' gets 0.50 + 0.25 + 0.15 = 0.90, EOS gets 0.10
        p0 = marginalize_teacher_topk_to_bytes(candidates, prefix_bytes=b"", fallback_byte_class=ord("m"))
        self.assertEqual(tuple(p0.shape), (NUM_BYTE_CLASSES,))
        self.assertTrue(torch.isfinite(p0).all().item())
        self.assertTrue((p0 >= 0).all().item())
        self.assertAlmostEqual(float(p0.sum().item()), 1.0, places=6)
        self.assertAlmostEqual(float(p0[ord("m")].item()), 0.90, places=6)
        self.assertAlmostEqual(float(p0[BYTE_EOS_CLASS].item()), 0.10, places=6)

        # Inside teacher token after prefix b"m": 'i' gets (0.50+0.15)/0.90, 'a' gets 0.25/0.90
        p1 = marginalize_teacher_topk_to_bytes(candidates, prefix_bytes=b"m", fallback_byte_class=ord("i"))
        self.assertAlmostEqual(float(p1.sum().item()), 1.0, places=6)
        self.assertAlmostEqual(float(p1[ord("i")].item()), 0.65 / 0.90, places=5)
        self.assertAlmostEqual(float(p1[ord("a")].item()), 0.25 / 0.90, places=5)

        # Fallback when no candidate matches prefix -> exact conserved 1-hot, zero NaN
        p_fb = marginalize_teacher_topk_to_bytes(candidates, prefix_bytes=b"zzz", fallback_byte_class=ord("7"))
        self.assertTrue(torch.isfinite(p_fb).all().item())
        self.assertAlmostEqual(float(p_fb.sum().item()), 1.0, places=6)
        self.assertAlmostEqual(float(p_fb[ord("7")].item()), 1.0, places=6)

    def test_bld_multibyte_utf8_and_xtoken_sparse_projection_conservation(self) -> None:
        student_tok = CustomHybridBPETokenizer(vocab_size=512)
        projector = XTokenSparseProjector(student_tok)
        utf8_candidates = [
            ("桥".encode("utf-8"), False, 0.6),
            ("ans=42".encode("utf-8"), False, 0.3),
            (b"", True, 0.1),
        ]
        p_byte = marginalize_teacher_topk_to_bytes(utf8_candidates, prefix_bytes=b"", fallback_byte_class=0)
        self.assertAlmostEqual(float(p_byte.sum().item()), 1.0, places=6)

        p_mat, p_t = projector.build_projection_matrix(utf8_candidates, prefix_bytes=b"")
        self.assertEqual(p_mat.shape[1], student_tok.vocab_size)
        # Each row of sparse projection matrix P sums to 1.0
        for row_idx in range(p_mat.shape[0]):
            self.assertAlmostEqual(float(p_mat[row_idx].sum().item()), 1.0, places=6)
            # Sparse: far fewer than full vocab_size non-zeros per row
            self.assertLess(int((p_mat[row_idx] > 0).sum().item()), 32)
        self.assertAlmostEqual(float(p_t.sum().item()), 1.0, places=6)

        q_proj = projector.project_teacher_topk_to_student(utf8_candidates, prefix_bytes=b"")
        self.assertTrue(torch.isfinite(q_proj).all().item())
        self.assertAlmostEqual(float(q_proj.sum().item()), 1.0, places=6)
        # Verify q_proj matches p_t^T @ P exactly
        direct = p_t @ p_mat
        self.assertLess(float((q_proj - direct).abs().max().item()), 1e-5)

    def test_align_teacher_topk_to_student_exact_conservation(self) -> None:
        runtime = build_cpu_mock_runtime(seed=1)
        student_tok = CustomHybridBPETokenizer(vocab_size=512)
        byte_cache = TeacherTokenByteCache(runtime.tokenizer)
        projector = XTokenSparseProjector(student_tok)
        comp = "mid=31 ans=24"
        t_ids, t_spans = runtime.tokenizer.encode_with_byte_spans(comp)
        steps = [
            TeacherTopKStep(
                byte_start=s,
                byte_end=e,
                is_eos_step=False,
                topk_token_ids=(tid, 2 + ord("1"), 2 + ord("2")),
                topk_probs=(0.7, 0.2, 0.1),
            )
            for tid, (s, e) in zip(t_ids, t_spans)
        ]
        steps.append(
            TeacherTopKStep(
                byte_start=len(comp.encode("utf-8")),
                byte_end=len(comp.encode("utf-8")),
                is_eos_step=True,
                topk_token_ids=(runtime.tokenizer.eos_token_id, 2 + ord(" ")),
                topk_probs=(0.9, 0.1),
            )
        )
        aligned = align_teacher_topk_to_student(
            completion_text=comp,
            teacher_steps=steps,
            student_prompt_ids=student_tok.encode("User: test\nAssistant: ", add_bos=True),
            student_tokenizer=student_tok,
            teacher_byte_cache=byte_cache,
            xtoken_projector=projector,
        )
        self.assertEqual(aligned.bld_byte_targets.shape[0], len(aligned.student_completion_ids))
        self.assertEqual(aligned.xtoken_proj_targets.shape[0], len(aligned.student_completion_ids))
        self.assertTrue(torch.allclose(aligned.bld_byte_targets.sum(dim=-1), torch.ones(len(aligned.student_completion_ids)), atol=1e-5))
        self.assertTrue(torch.allclose(aligned.xtoken_proj_targets.sum(dim=-1), torch.ones(len(aligned.student_completion_ids)), atol=1e-5))


class TestBridgeDetachmentZeroDrift(unittest.TestCase):
    def _run_detach_check(self, bridge_type: str) -> None:
        runtime = build_cpu_mock_runtime(seed=2)
        student_tok = CustomHybridBPETokenizer(vocab_size=512)
        init_emb = torch.randn(student_tok.vocab_size, runtime.model.config.hidden_size)
        init_head = init_emb.clone()
        student = CrossVocabStudent(
            runtime,
            student_tok,
            init_embed=init_emb,
            init_head=init_head,
            seed=42,
            lora_rank=4,
            lora_alpha=8.0,
        )
        try:
            if bridge_type == "bld":
                bridge = BLDByteBridge(student.hidden_size, student_tok, bottleneck_dim=32)
            else:
                bridge = XTokenProjBridge(student.hidden_size, student_tok.vocab_size, rank=32)
            student.attach_bridge(bridge)
            self.assertGreater(student.extra_inference_param_count(), 0)

            # Verify one training gradient step flows cleanly through BOTH bridge and native student weights.
            probe_ids = torch.tensor([student_tok.encode("User: Compute 5 + 3\nAssistant: mid=8", add_bos=True)])
            probe_mask = torch.ones_like(probe_ids)
            out = student.forward_hidden(probe_ids, probe_mask)
            h = out.last_hidden_state.float()
            logits = student.student_lm_head(h)
            if bridge_type == "bld":
                target = torch.full((h.shape[0] * h.shape[1], NUM_BYTE_CLASSES), 1.0 / NUM_BYTE_CLASSES)
            else:
                target = torch.full((h.shape[0] * h.shape[1], student_tok.vocab_size), 1.0 / student_tok.vocab_size)
            loss, _ = student.bridge.compute_loss(h.view(-1, student.hidden_size), logits.view(-1, student_tok.vocab_size), target)
            loss.backward()
            self.assertIsNotNone(student.student_lm_head.weight.grad)
            self.assertIsNotNone(student.student_embed.weight.grad)
            self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum().item()) > 0 for p in student.bridge.parameters()))

            # Detach bridge and verify EXACT 0.0 native lm_head logit drift & 0 extra inference params.
            audit = DetachableBridgeHost.detach_and_audit(student, probe_ids, probe_mask)
            self.assertEqual(audit["extra_inference_params"], 0)
            self.assertEqual(audit["max_abs_logit_diff"], 0.0)
            self.assertTrue(audit["zero_drift_verified"])
            self.assertGreater(audit["bridge_training_params"], 0)
        finally:
            student.release()

    def test_bld_bridge_detach_zero_drift(self) -> None:
        self._run_detach_check("bld")

    def test_xtoken_bridge_detach_zero_drift(self) -> None:
        self._run_detach_check("xtoken")


class TestDataset300AndVerifier(unittest.TestCase):
    def test_zero_overlap_n300_splits(self) -> None:
        bundle = build_dataset_300(dataset_seed=2026045)
        self.assertEqual(len(bundle.heldout_id), 200)
        self.assertEqual(len(bundle.heldout_ood), 100)
        self.assertEqual(bundle.overlap_audit["heldout_total"], 300)
        self.assertTrue(bundle.overlap_audit["zero_id_overlap"])
        self.assertTrue(bundle.overlap_audit["zero_prompt_overlap"])
        self.assertTrue(bundle.overlap_audit["zero_content_overlap"])

        # Independent cross-split check on raw IDs & prompts
        all_splits = bundle.as_split_dict()
        seen_ids: set[str] = set()
        seen_prompts: set[str] = set()
        for name, tasks in all_splits.items():
            for t in tasks:
                self.assertNotIn(t.id, seen_ids, msg=f"ID overlap in {name}")
                self.assertNotIn(t.prompt, seen_prompts, msg=f"Prompt overlap in {name}")
                seen_ids.add(t.id)
                seen_prompts.add(t.prompt)
                # Ground-truth answer must pass verifier
                self.assertTrue(verify_cross_tok_answer(t, t.answer))

    def test_verifier_rejects_noise_and_wrong_answers(self) -> None:
        bundle = build_dataset_300(dataset_seed=2026045)
        arith_task = next(t for t in bundle.heldout_id if t.domain == "id_arith")
        wrong_int = str(int(arith_task.final_answer) + 7)
        self.assertTrue(verify_cross_tok_answer(arith_task, f"Answer: {arith_task.final_answer}"))
        self.assertTrue(verify_cross_tok_answer(arith_task, arith_task.final_answer))
        self.assertFalse(verify_cross_tok_answer(arith_task, f"Answer: {wrong_int}"))
        self.assertFalse(verify_cross_tok_answer(arith_task, f"First {arith_task.final_answer}, Answer: {wrong_int}"))
        self.assertFalse(verify_cross_tok_answer(arith_task, ""))

        fsm_task = next(t for t in bundle.heldout_ood if t.domain == "ood_fsm")
        wrong_state = next(s for s in ("A", "B", "C", "D") if s != fsm_task.final_answer)
        self.assertEqual(extract_final_answer(fsm_task, f"Answer: {fsm_task.final_answer}"), fsm_task.final_answer)
        self.assertTrue(verify_cross_tok_answer(fsm_task, f"Answer: {fsm_task.final_answer}"))
        self.assertFalse(verify_cross_tok_answer(fsm_task, f"Answer: {wrong_state}"))


class TestStatisticalTests(unittest.TestCase):
    def test_wilson_bootstrap_and_exact_mcnemar(self) -> None:
        lo, hi = wilson_ci(150, 300)
        self.assertAlmostEqual((lo + hi) / 2.0, 0.5, places=3)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)

        vals = [1] * 60 + [0] * 40
        b_lo, b_hi = bootstrap_ci(vals, n_resamples=2000, seed=7)
        self.assertGreater(b_lo, 0.45)
        self.assertLess(b_hi, 0.75)

        # Paired exact McNemar: n10=20, n01=2 -> strongly significant (p < 0.001)
        a = [1] * 50 + [1] * 20 + [0] * 2 + [0] * 28
        b = [1] * 50 + [0] * 20 + [1] * 2 + [0] * 28
        mcn = mcnemar_test(a, b)
        self.assertEqual(mcn["n10"], 20)
        self.assertEqual(mcn["n01"], 2)
        self.assertLess(mcn["exact_p"], 0.001)
        self.assertTrue(mcn["significant_p05"])
        diff, (d_lo, d_hi) = paired_diff_bootstrap_ci(a, b, n_resamples=2000, seed=7)
        self.assertAlmostEqual(diff, 0.18, places=6)
        self.assertGreater(d_lo, 0.0)
        self.assertGreater(d_hi, d_lo)


class TestEndToEndCPUMockAndGuards(unittest.TestCase):
    def test_end_to_end_5_arm_cpu_mock_and_atomic_publish(self) -> None:
        baseline = capture_integrity_baseline(root=ROOT)
        runtime = build_cpu_mock_runtime(seed=0, hidden_size=48, num_layers=4)
        bundle = build_dataset_300(
            dataset_seed=2026045,
            n_teacher_pretrain=16,
            n_student_train=16,
            n_student_val=8,
            n_heldout_id=20,
            n_heldout_ood=10,
        )
        cfg = BenchmarkConfig(
            quick=True,
            seeds=(0,),
            student_vocab_size=512,
            top_blocks=4,
            lora_rank=4,
            lora_alpha=8.0,
            teacher_steps=3,
            teacher_batch_size=4,
            total_steps=4,
            warmup_steps=2,
            batch_size=4,
            bld_bottleneck_dim=32,
            xtoken_rank=32,
            rl_draws=2,
            rl_prompts_per_rollout=2,
            rl_updates_per_rollout=1,
            max_new_tokens_teacher=6,
            max_new_tokens_student=6,
            eval_batch_size=10,
            pass4_prompt_chunk=5,
            n_bootstrap=200,
        )
        result = run_benchmark_with_runtime(runtime, cfg=cfg, bundle=bundle)
        self.assertTrue(result["custom_tokenizer"]["tokenizer_mismatch_verified"])
        self.assertEqual(set(result["arm_summaries"].keys()), set(ARM_ORDER))

        seed0 = result["per_seed_results"][0]
        init_sha = seed0["init_student"]["sha256"]
        for arm in ARM_ORDER:
            arm_rec = seed0["arms"][arm]
            self.assertEqual(arm_rec["init_student_sha256"], init_sha)
            self.assertEqual(arm_rec["extra_inference_params"], 0)
            self.assertEqual(arm_rec["max_abs_logit_diff_after_detach"], 0.0)
            self.assertTrue(result["arm_summaries"][arm]["zero_extra_params_verified"])

        # Verify RL guardrail strictly uses val_pass_at_1 and NEVER val NLL rollback.
        for rl_arm in ("arm1_pure_text_fork_luffy", "arm4_bridge_plus_fork_luffy"):
            rl_log = seed0["arms"][rl_arm]["phase_logs"]["phase2_fork_luffy_gspo_cispo"]
            self.assertEqual(rl_log["guardrail_metric"], "val_pass_at_1")
            self.assertFalse(rl_log["nll_rollback_used"])

        # Verify atomic 0o644 publish outside workspace & rejection of unauthorized paths inside workspace.
        with self.assertRaises(ProtocolError):
            validate_output_path(ROOT / OFFICIAL_RESULTS_PATH, formal=False, root=ROOT)
        with self.assertRaises(ProtocolError):
            validate_output_path(ROOT / "runs/cross_tok_bridge/unauthorized.json", formal=True, root=ROOT)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "mock_cross_tok_results.json"
            published = publish_results_json(out_file, result, formal=False, baseline=baseline, root=ROOT)
            self.assertEqual(published, out_file.resolve())
            mode = stat.S_IMODE(out_file.stat().st_mode)
            self.assertEqual(mode, 0o644)
            loaded = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(loaded["item"], "item_45_cross_tok_bridge")

        integrity = assert_integrity_unchanged(baseline, root=ROOT)
        self.assertTrue(integrity["git_diff_empty"])
        self.assertFalse(integrity["runs_total_count_hardcoded"])


if __name__ == "__main__":
    unittest.main()
