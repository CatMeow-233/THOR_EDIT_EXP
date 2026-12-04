"""Stdlib unittest suite for Item #32 overnight_scaleup (zero-overlap datasets, Top-K KL, anti-EOS, budgets, 25 sealed runs)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F

from research_rl.overnight_scaleup.datasets import (
    ScaleupTask,
    build_track_a_dataset,
    build_track_b_dataset,
    build_track_c_dataset,
    build_track_d_harder_c_dataset,
    verify_scaleup_answer,
)
from research_rl.overnight_scaleup.guards import (
    ROOT,
    SEALED_25_RUNS,
    ProtocolError,
    assert_integrity_unchanged,
    capture_integrity_baseline,
    publish_overnight_json,
    validate_overnight_output,
    verify_sealed_25_runs,
)
from research_rl.overnight_scaleup.track_a_cosine_bo import build_long_scenarios
from research_rl.overnight_scaleup.track_b_staged_apex import LongApexConfig
from research_rl.overnight_scaleup.track_c_ticket_distill import (
    CachedDistillConfig,
    CachedExampleRecord,
    CachedTicketDistiller,
    _student_forward_selected,
    compute_sparse_topk_kl,
    compute_token_weights,
)
from research_rl.overnight_scaleup.track_d_rsi_harder_c import build_track_d_config
from research_rl.rsi_rl_loop.tasks import verify_task_answer
from research_rl.ticket_tracer_distill.distiller import SupervisedExample
from research_rl.ticket_tracer_distill.student import CompactStudentConfig, CompactStudentLM
from research_rl.ticket_tracer_distill.tracer import TicketPathArtifact


class TestOvernightDatasets(unittest.TestCase):
    """Verify 0-overlap, exact counts, deterministic verifiers, and zero locked-doc touch across all 4 tracks."""

    def test_track_a_formal_counts_and_zero_overlap(self) -> None:
        splits, audit = build_track_a_dataset(quick=False)
        self.assertTrue(audit["zero_overlap_verified"])
        self.assertEqual(len(splits["train"]), 320)
        self.assertEqual(len(splits["overfit_train"]), 48)
        self.assertEqual(len(splits["val"]), 64)
        self.assertEqual(len(splits["test"]), 96)
        for item in splits["test"]:
            self.assertTrue(verify_scaleup_answer(item, item.answer)["correct"])
            self.assertFalse(verify_scaleup_answer(item, "GARBAGE_XYZ")["correct"])

    def test_track_b_formal_counts_and_zero_overlap(self) -> None:
        bundle = build_track_b_dataset(anchor_ratio=0.20, quick=False)
        self.assertTrue(bundle.overlap_audit["zero_overlap_verified"])
        self.assertEqual(len(bundle.train_tasks), 240)
        self.assertEqual(len(bundle.val_tasks), 48)
        self.assertEqual(len(bundle.heldout_id_test), 96)
        self.assertEqual(len(bundle.heldout_ood_test), 96)
        self.assertEqual(len(bundle.lm_anchor_train), 24)
        self.assertEqual(len(bundle.lm_anchor_test), 24)
        for item in bundle.heldout_ood_test:
            self.assertEqual(item.domain, "c")
            self.assertTrue(verify_scaleup_answer(item, item.answer)["correct"])

    def test_track_c_formal_counts_and_zero_overlap(self) -> None:
        splits, audit = build_track_c_dataset(quick=False)
        self.assertTrue(audit["zero_overlap_verified"])
        self.assertEqual(len(splits["train"]), 1024)
        self.assertEqual(len(splits["train_tasks"]), 716)
        self.assertEqual(len(splits["train_lm"]), 308)
        self.assertEqual(len(splits["val"]), 128)
        self.assertEqual(len(splits["val_tasks"]), 96)
        self.assertEqual(len(splits["val_lm"]), 32)
        self.assertEqual(len(splits["test"]), 128)
        self.assertEqual(len(splits["test_tasks"]), 96)
        self.assertEqual(len(splits["test_lm"]), 32)
        for item in splits["test_tasks"]:
            self.assertTrue(verify_scaleup_answer(item, item.answer)["correct"])

    def test_track_d_harder_c_counts_and_verifier_compat(self) -> None:
        splits, audit = build_track_d_harder_c_dataset(quick=False)
        self.assertTrue(audit["zero_overlap_verified"])
        self.assertEqual(len(splits["domain_c_support"]), 24)
        self.assertEqual(len(splits["domain_c_verify"]), 24)
        self.assertEqual(len(splits["domain_c_test"]), 60)
        # Ensure 100% compatibility with V2's rsi_rl_loop.tasks.verify_task_answer
        styles = {t.answer_style for t in splits["domain_c_test"]}
        self.assertEqual(styles, {"state", "bool", "int"})
        for t in splits["domain_c_test"]:
            self.assertTrue(verify_task_answer(t, t.answer)["correct"])
            self.assertFalse(verify_task_answer(t, "WRONG")["correct"])


class TestTopKTeacherCacheAndAntiEOS(unittest.TestCase):
    """Verify Top-K (K=64) sparse KL accuracy (>99.5% mass, tiny KL error) and anti-EOS answer weighting."""

    def test_topk_sparse_kl_matches_exact_full_vocab_kl(self) -> None:
        torch.manual_seed(123)
        n_tok, vocab, k = 32, 4096, 64
        # Realistic peaked teacher logits (mimicking pretrained LLM distribution)
        teacher_logits = torch.randn(n_tok, vocab) * 0.8
        # Spike top 12 tokens per row to mimic real LLM sharp next-token distribution (~12-18 nats above background)
        for i in range(n_tok):
            hot = torch.randint(0, vocab, (12,))
            teacher_logits[i, hot] += torch.linspace(9.0, 16.0, 12)
        student_logits = torch.randn(n_tok, vocab, requires_grad=True)

        t_log_probs = F.log_softmax(teacher_logits, dim=-1)
        t_probs = torch.exp(t_log_probs)
        top_lp, top_ids = torch.topk(t_log_probs, k=k, dim=-1)
        mass_covered = float(top_lp.exp().sum(dim=-1).mean().item())
        self.assertGreater(mass_covered, 0.995, f"Expected >99.5% probability mass in Top-64, got {mass_covered:.5f}")

        # Exact full-vocab KL
        s_log_probs = F.log_softmax(student_logits, dim=-1)
        exact_kl = (t_probs * (t_log_probs - s_log_probs)).sum(dim=-1)

        # Sparse Top-64 KL
        sparse_kl = compute_sparse_topk_kl(student_logits, top_ids.to(torch.int32), top_lp.to(torch.float16), temperature=1.0)
        max_abs_err = float((exact_kl - sparse_kl).abs().max().item())
        rel_err = float(((exact_kl - sparse_kl).abs() / exact_kl.clamp(min=1e-6)).mean().item())
        self.assertLess(max_abs_err, 0.05)
        self.assertLess(rel_err, 0.01)

        # Verify gradients are finite and push student toward teacher
        sparse_kl.mean().backward()
        self.assertIsNotNone(student_logits.grad)
        self.assertTrue(torch.isfinite(student_logits.grad).all())

    def test_anti_eos_answer_weights_and_non_empty_distillation(self) -> None:
        cfg = CachedDistillConfig(steps=45, batch_size=4, lr=1e-2, warmup_steps=5, eval_every=15, use_teacher=True, seed=0)
        stop_ids = {99}
        # Sequence: 4 prompt tokens, 2 answer tokens (12, 15), 1 EOS (99)
        seq_tgt = [2, 3, 4, 5, 12, 15, 99]
        ce_w, kl_w = compute_token_weights(seq_tgt, comp_start=4, kind="task", stop_token_ids=stop_ids, config=cfg)
        self.assertEqual(ce_w[:4], [cfg.task_prompt_ce_weight] * 4)
        self.assertEqual(ce_w[4:6], [cfg.task_answer_weight, cfg.task_answer_weight])
        self.assertEqual(ce_w[6], cfg.task_eos_weight)
        self.assertGreater(ce_w[4] / ce_w[6], 5.0)

        # Verify tiny CompactStudentLM trained via CachedTicketDistiller learns non-EOS answer token
        student_cfg = CompactStudentConfig(
            vocab_size=128, d_emb=16, d_model=32, num_layers=2, num_heads=4, mlp_dim=64,
            max_seq_len=32, eos_token_id=99, pad_token_id=98, stop_token_ids=(98, 99),
        )
        ticket = TicketPathArtifact(
            method="test_ticket",
            keep_ratio=0.5,
            layer_names=("l0", "l1"),
            layer_indices=(0, 1),
            layer_widths={"l0": 16, "l1": 16},
            indices={"l0": list(range(8)), "l1": list(range(8))},
            scores={"l0": torch.ones(16), "l1": torch.ones(16)},
            importance_weights={"l0": torch.ones(8), "l1": torch.ones(8)},
        )
        records = []
        val_tasks = []
        val_lms = []
        for idx in range(8):
            ans_tok = 20 + (idx % 4)
            prompt = (1, 2, 10 + (idx % 4), 3)
            comp = (ans_tok, 99)
            seq_in = prompt + comp[:-1]
            seq_t = prompt[1:] + comp
            kpos = (3, 4)
            top_ids = torch.full((2, 4), 5, dtype=torch.int32)
            top_ids[0, 0] = ans_tok
            top_ids[1, 0] = 99
            top_lp = torch.tensor([[-0.01, -5.0, -6.0, -7.0], [-0.01, -5.0, -6.0, -7.0]], dtype=torch.float16)
            acts = (torch.ones(2, 16, dtype=torch.float16), torch.ones(2, 16, dtype=torch.float16))
            records.append(
                CachedExampleRecord(
                    example_id=f"ex-{idx}", kind="task", seq_in=seq_in, seq_tgt=seq_t,
                    comp_start=3, keep_positions=kpos, top_ids=top_ids, top_logprobs=top_lp, layer_acts=acts,
                )
            )
            val_tasks.append(SupervisedExample(example_id=f"vt-{idx}", prompt_ids=prompt, completion_ids=comp, kind="task"))
            val_lms.append(SupervisedExample(example_id=f"vl-{idx}", prompt_ids=prompt, completion_ids=comp, kind="lm"))

        distiller = CachedTicketDistiller(student_cfg, ticket=ticket, device="cpu")
        out = distiller.train(records, val_tasks, val_lms, cfg)
        student = out["student"]
        # Generate greedily on the first prompt: must NOT collapse to single-token EOS [99]
        gens = student.generate([[1, 2, 10, 3]], max_new_tokens=4, temperature=0.0, use_cache=True)
        self.assertTrue(len(gens[0]) >= 1)
        self.assertEqual(gens[0][0], 20, f"Expected first generated token 20 (anti-EOS), got {gens[0]}")

    def test_student_forward_selected_exact_equivalence(self) -> None:
        torch.manual_seed(7)
        cfg = CompactStudentConfig(
            vocab_size=256, d_emb=16, d_model=32, num_layers=2, num_heads=4, mlp_dim=64,
            max_seq_len=32, eos_token_id=99, pad_token_id=98, stop_token_ids=(98, 99),
        )
        student = CompactStudentLM(cfg)
        student.eval()
        ids = torch.randint(0, 90, (3, 10))
        mask = torch.tensor([[1]*10, [1]*8 + [0]*2, [1]*6 + [0]*4], dtype=torch.long)
        row_idx = torch.tensor([0, 0, 1, 2, 2], dtype=torch.long)
        pos_idx = torch.tensor([2, 9, 7, 1, 5], dtype=torch.long)
        with torch.no_grad():
            full_out = student(ids, attention_mask=mask, return_hidden_states=True)
            sel_logits, sel_hids = _student_forward_selected(
                student, ids, mask, row_idx, pos_idx, return_hidden_states=True,
            )
        ref_logits = full_out.logits[row_idx, pos_idx]
        self.assertLess(float((sel_logits - ref_logits).abs().max().item()), 1e-5)
        assert sel_hids is not None and full_out.hidden_states is not None
        for h_sel, h_full in zip(sel_hids, full_out.hidden_states, strict=True):
            self.assertLess(float((h_sel - h_full[row_idx, pos_idx]).abs().max().item()), 1e-5)


class TestBudgetsAndIntegrityGuards(unittest.TestCase):
    """Verify step-budget conservation across all 4 tracks and 25 sealed runs / 77 locked sources / 4 LM docs."""

    def test_track_a_b_d_budget_conservation(self) -> None:
        scenarios = build_long_scenarios(quick=False)
        self.assertEqual([s.name for s in scenarios], ["clean_long", "misspecified_lr_long", "overfit_long"])
        for sc in scenarios:
            self.assertEqual(sc.lora_rank, 8)
            self.assertGreaterEqual(sc.max_steps, 240)
            self.assertEqual(sc.window_steps, 24)
            self.assertLess(sc.warmup_steps, sc.max_steps)

        cfg_b = LongApexConfig.for_mode(quick=False)
        self.assertEqual(cfg_b.total_budget, 160)
        self.assertEqual(cfg_b.stage2_steps + cfg_b.stage3_steps + cfg_b.stage4_steps, 160)
        self.assertEqual((cfg_b.stage2_steps, cfg_b.stage3_steps, cfg_b.stage4_steps), (24, 104, 32))
        self.assertAlmostEqual(cfg_b.micro_sft_lr_ratio, 0.35)
        with self.assertRaises(ValueError):
            LongApexConfig(total_budget=160, stage2_steps=20, stage3_steps=100, stage4_steps=30)

        cfg_d = build_track_d_config(quick=False)
        self.assertEqual((cfg_d.meta_episodes, cfg_d.meta_rounds_per_episode, cfg_d.eval_rounds_c), (8, 4, 10))

    def test_25_sealed_runs_77_locked_sources_4_lm_docs_and_atomic_0644_publish(self) -> None:
        sealed = verify_sealed_25_runs(root=ROOT)
        self.assertEqual(len(sealed), 25)
        baseline = capture_integrity_baseline(root=ROOT)
        self.assertEqual(len(baseline["sealed_25_runs"]), 25)
        self.assertEqual(len(baseline["locked_77_sources"]), 77)
        self.assertEqual(len(baseline["fixed_4_corpus_docs"]), 4)
        checks = assert_integrity_unchanged(baseline, root=ROOT)
        self.assertTrue(checks["no_new_tracked_modifications"])

        # Writing to any sealed run must be rejected
        with self.assertRaises(ProtocolError):
            validate_overnight_output(ROOT / next(iter(SEALED_25_RUNS)), formal=True, root=ROOT)

        # Writing to official path in non-formal mode must be rejected
        with self.assertRaises(ProtocolError):
            validate_overnight_output(ROOT / "runs/overnight_scaleup/cosine_bo_long.json", formal=False, root=ROOT)

        # Atomic publish to /tmp must succeed with 0o644 permissions
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "smoke_test.json"
            published = publish_overnight_json(target, {"ok": True}, formal=False, baseline=baseline, root=ROOT)
            self.assertEqual(json.loads(published.read_text(encoding="utf-8")), {"ok": True})
            mode = published.stat().st_mode & 0o777
            self.assertEqual(mode, 0o644, f"Expected 0644 permissions, got {oct(mode)}")


if __name__ == "__main__":
    unittest.main()
