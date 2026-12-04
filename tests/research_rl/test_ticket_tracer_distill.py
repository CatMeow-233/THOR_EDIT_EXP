"""Stdlib unittest suite for Item #30: NeuralTicketTracerNet + CompactStudentLM Distillation."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from research_rl.ticket_tracer_distill.distiller import (
    DistillConfig,
    SupervisedExample,
    TicketPathDistiller,
    evaluate_student_nll_and_kl,
    make_batch_plan,
)
from research_rl.ticket_tracer_distill.guards import (
    OFFICIAL_ARTIFACT_DIR,
    OFFICIAL_OUTPUT,
    ProtocolError,
    ROOT,
    SEALED_23_RUNS,
    assert_integrity_unchanged,
    assert_zero_hooks,
    capture_integrity_baseline,
    count_hooks,
    git_diff_tracked_files,
    validate_artifact_dir,
    validate_output,
    verify_sealed_23_runs,
)
from research_rl.ticket_tracer_distill.pipeline import build_disjoint_dataset
from research_rl.ticket_tracer_distill.student import CompactStudentConfig, CompactStudentLM
from research_rl.ticket_tracer_distill.tracer import (
    NUM_NEURON_FEATURES,
    NeuralTicketTracerNet,
    TicketPathArtifact,
    apply_ticket_masks,
    build_full_dense_ticket,
    build_magnitude_ticket,
    build_random_ticket,
    discover_tracked_layers,
    evaluate_masked_teacher_fidelity,
    extract_blackbox_neuron_features,
    straight_through_topk_mask,
    train_neural_ticket_tracer,
)


def _make_mini_teacher(vocab_size: int = 128, num_layers: int = 4) -> CompactStudentLM:
    """Create a small frozen real SwiGLU causal Transformer teacher for deterministic CPU tests."""
    torch.manual_seed(1234)
    cfg = CompactStudentConfig(
        vocab_size=vocab_size,
        d_emb=24,
        d_model=48,
        num_layers=num_layers,
        num_heads=4,
        mlp_dim=64,
        max_seq_len=64,
        eos_token_id=2,
        pad_token_id=0,
        stop_token_ids=(2,),
    )
    teacher = CompactStudentLM(cfg)
    teacher.eval().requires_grad_(False)
    return teacher


def _make_mini_sequences(vocab_size: int = 128, n: int = 12) -> tuple[list[SupervisedExample], list[list[int]]]:
    gen = torch.Generator(device="cpu").manual_seed(99)
    examples: list[SupervisedExample] = []
    for i in range(n):
        p = torch.randint(3, vocab_size, (8,), generator=gen).tolist()
        c = torch.randint(3, vocab_size, (4,), generator=gen).tolist() + [2]
        examples.append(SupervisedExample(f"mini-{i:02d}", tuple(p), tuple(c), "task"))
    bg = [torch.randint(3, vocab_size, (10,), generator=gen).tolist() for _ in range(6)]
    return examples, bg


class TestNeuralTicketTracerNet(unittest.TestCase):
    def test_forward_backward_ste_exact_sparsity_and_param_budget(self) -> None:
        torch.manual_seed(7)
        tracer = NeuralTicketTracerNet(in_features=NUM_NEURON_FEATURES, hidden_dim=48, num_heads=4)
        kb = tracer.param_bytes() / 1024.0
        self.assertGreaterEqual(kb, 30.0)
        self.assertLessEqual(kb, 180.0)

        feats = torch.randn(4, 64, NUM_NEURON_FEATURES)
        logits = tracer(feats)
        self.assertEqual(tuple(logits.shape), (4, 64))

        keep_ratio = 0.25
        ste_mask, hard_mask, probs = straight_through_topk_mask(
            logits, keep_ratio=keep_ratio, tau=0.8, training=True,
        )
        # Forward values of ste_mask must exactly equal binary hard_mask with exact 25% sparsity
        self.assertTrue(torch.equal(ste_mask.detach(), hard_mask))
        self.assertEqual(hard_mask.sum(dim=-1).tolist(), [16.0, 16.0, 16.0, 16.0])
        self.assertAlmostEqual(float(hard_mask.mean().item()), keep_ratio, places=6)

        # Verify nonzero gradients flow through STE mask back to NeuralTicketTracerNet weights
        target_signal = torch.randn_like(ste_mask)
        loss = (ste_mask * target_signal).pow(2).mean() + ((probs.mean(dim=-1) - keep_ratio) ** 2).mean()
        loss.backward()
        grad_norms = [p.grad.norm().item() for p in tracer.parameters() if p.grad is not None]
        self.assertEqual(len(grad_norms), len(list(tracer.parameters())))
        self.assertTrue(any(g > 1e-6 for g in grad_norms))

    def test_ticket_artifact_serialization_roundtrip(self) -> None:
        teacher = _make_mini_teacher()
        specs = discover_tracked_layers(teacher, top_blocks=4)
        ticket = build_magnitude_ticket(teacher, specs, keep_ratio=0.25, seed=3)
        ticket.fidelity_self_check = {"kl_full_vs_masked": 0.1234, "masked_teacher_nll": 2.345}

        with tempfile.TemporaryDirectory() as tmp:
            pt_path, json_path = ticket.save(tmp)
            self.assertTrue(pt_path.is_file())
            self.assertTrue(json_path.is_file())

            reloaded = TicketPathArtifact.load(tmp)
            self.assertEqual(reloaded.method, ticket.method)
            self.assertEqual(reloaded.keep_ratio, ticket.keep_ratio)
            self.assertEqual(reloaded.layer_names, ticket.layer_names)
            self.assertEqual(reloaded.indices, ticket.indices)
            self.assertAlmostEqual(reloaded.actual_keep_ratio(), 0.25, places=6)
            for name in ticket.layer_names:
                self.assertTrue(torch.equal(reloaded.scores[name], ticket.scores[name]))
                self.assertTrue(torch.equal(reloaded.importance_weights[name], ticket.importance_weights[name]))


class TestHookCleanupDiscipline(unittest.TestCase):
    def test_hooks_zero_after_normal_and_exception_paths(self) -> None:
        teacher = _make_mini_teacher()
        specs = discover_tracked_layers(teacher, top_blocks=4)
        self.assertEqual(count_hooks(teacher), 0)

        masks = {s.down_proj_path: torch.ones(s.width) for s in specs}
        # Normal path
        with apply_ticket_masks(teacher, masks):
            self.assertEqual(count_hooks(teacher), 4)
            _ = teacher(torch.tensor([[4, 5, 6, 7]]))
        self.assertEqual(count_hooks(teacher), 0)
        assert_zero_hooks(teacher, context="normal_exit")

        # Exception inside masked context must still clean every hook
        with self.assertRaises(RuntimeError):
            with apply_ticket_masks(teacher, masks):
                self.assertEqual(count_hooks(teacher), 4)
                raise RuntimeError("forced failure inside masked forward")
        self.assertEqual(count_hooks(teacher), 0)
        assert_zero_hooks(teacher, context="exception_exit")


class TestCompactStudentLMStandalone(unittest.TestCase):
    def test_full_qwen_vocab_param_budget_and_compression(self) -> None:
        cfg = CompactStudentConfig()  # default Qwen3.5 248,320 vocab, d_emb=48, d_model=192, 4 layers
        student = CompactStudentLM(cfg)
        params = student.param_count()
        # Spec requires 10M ~ 18M params (40x ~ 75x smaller than 752.4M teacher)
        self.assertGreaterEqual(params, 10_000_000)
        self.assertLessEqual(params, 18_000_000)
        compression = 752_393_024 / float(params)
        self.assertGreaterEqual(compression, 40.0)
        self.assertLessEqual(compression, 75.0)

    def test_save_cold_load_bit_exact_forward_and_generate_kv_cache(self) -> None:
        torch.manual_seed(42)
        cfg = CompactStudentConfig(
            vocab_size=128,
            d_emb=16,
            d_model=32,
            num_layers=4,
            num_heads=4,
            mlp_dim=64,
            eos_token_id=2,
            pad_token_id=0,
            stop_token_ids=(2,),
        )
        student = CompactStudentLM(cfg).eval()
        prompt = [[5, 9, 12, 17, 23], [7, 11, 15]]
        inp = torch.tensor([[5, 9, 12, 17, 23]], dtype=torch.long)

        with torch.no_grad():
            logits_orig = student(inp).logits
            gen_cached = student.generate(prompt, max_new_tokens=8, temperature=0.0, use_cache=True)
            gen_uncached = student.generate(prompt, max_new_tokens=8, temperature=0.0, use_cache=False)

        # KV-cache decode must match uncached causal decode bit-for-bit
        self.assertEqual(gen_cached, gen_uncached)

        with tempfile.TemporaryDirectory() as tmp:
            model_pt, cfg_json = student.save_pretrained(tmp, metadata={"tag": "cold_test"})
            self.assertTrue(model_pt.is_file())
            self.assertTrue(cfg_json.is_file())

            loaded, loaded_cfg, meta = CompactStudentLM.load_pretrained(tmp, device="cpu", dtype=torch.float32)
            self.assertEqual(loaded_cfg, cfg)
            self.assertEqual(meta["tag"], "cold_test")
            with torch.no_grad():
                logits_loaded = loaded(inp).logits
                gen_loaded = loaded.generate(prompt, max_new_tokens=8, temperature=0.0, use_cache=True)

            self.assertTrue(torch.equal(logits_orig, logits_loaded))
            self.assertEqual(gen_cached, gen_loaded)


class TestMiniSixArmClosedLoop(unittest.TestCase):
    def test_end_to_end_six_arm_smoke_and_loss_decrease(self) -> None:
        teacher = _make_mini_teacher(vocab_size=96, num_layers=4)
        specs = discover_tracked_layers(teacher, top_blocks=4)
        examples, bg_seqs = _make_mini_sequences(vocab_size=96, n=12)
        train_ex = examples[:8]
        val_ex = examples[8:10]
        test_ex = examples[10:12]
        train_pairs = [(ex.prompt_ids, ex.completion_ids) for ex in train_ex]
        test_pairs = [(ex.prompt_ids, ex.completion_ids) for ex in test_ex]

        # Extract features & verify shape [L=4, width=64, F=14]
        feats, _ = extract_blackbox_neuron_features(
            teacher, specs,
            [list(p) + list(c[:-1]) for p, c in train_pairs],
            bg_seqs, pad_id=0, device=torch.device("cpu"), batch_size=4,
        )
        self.assertEqual(tuple(feats.shape), (4, 64, NUM_NEURON_FEATURES))
        self.assertEqual(count_hooks(teacher), 0)

        # Stage A: Random, Magnitude, and trained NeuralTicketTracerNet at exact 25% sparsity
        full_ticket = build_full_dense_ticket(specs)
        rand_ticket = build_random_ticket(specs, keep_ratio=0.25, seed=0)
        mag_ticket = build_magnitude_ticket(teacher, specs, keep_ratio=0.25, seed=0)
        neural_ticket, _ = train_neural_ticket_tracer(
            teacher, specs, train_pairs, bg_seqs,
            pad_id=0, device=torch.device("cpu"),
            keep_ratio=0.25, steps=6, batch_size=4, lr=1e-2, seed=0,
        )
        self.assertAlmostEqual(neural_ticket.actual_keep_ratio(), 0.25, places=6)
        self.assertGreater(int(neural_ticket.tracer_stats["nonzero_grad_steps"]), 0)
        self.assertEqual(count_hooks(teacher), 0)

        for tkt in (rand_ticket, mag_ticket, neural_ticket):
            fid = evaluate_masked_teacher_fidelity(
                teacher, tkt, test_pairs, pad_id=0, device=torch.device("cpu"), batch_size=2,
            )
            self.assertGreaterEqual(fid["kl_full_vs_masked"], 0.0)
            self.assertTrue(torch.isfinite(torch.tensor(fid["masked_teacher_nll"])))

        # Verify teacher weights remained strictly frozen (zero grad anywhere)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in teacher.parameters()))

        # Stage B: All 5 student arms on matched batch plan
        s_cfg = CompactStudentConfig(
            vocab_size=96, d_emb=16, d_model=32, num_layers=4, num_heads=4, mlp_dim=48,
            eos_token_id=2, pad_token_id=0, stop_token_ids=(2,),
        )
        plan = make_batch_plan(len(train_ex), steps=8, batch_size=4, seed=0)
        arms = [
            ("arm1_scratch", False, None),
            ("arm2_full_kd", True, full_ticket),
            ("arm3_rand_kd", True, rand_ticket),
            ("arm4_mag_kd", True, mag_ticket),
            ("arm5_neural_kd", True, neural_ticket),
        ]
        for name, use_teacher, tkt in arms:
            cfg = DistillConfig(
                steps=8, batch_size=4, lr=8e-3, warmup_steps=2, eval_every=4,
                gamma_ce=1.0 if not use_teacher else 0.5,
                alpha_kl=0.0 if not use_teacher else 0.5,
                beta_hid=0.0 if not use_teacher else 0.5,
                use_teacher=use_teacher, seed=0,
            )
            dist = TicketPathDistiller(s_cfg, teacher_model=teacher if use_teacher else None, ticket=tkt, device="cpu")
            res = dist.train(train_ex, val_ex, cfg, batch_plan=plan)
            self.assertLess(res.final_loss, res.initial_loss, msg=f"{name} loss did not decrease")
            ev = evaluate_student_nll_and_kl(
                res.student, test_ex, pad_id=0, device=torch.device("cpu"), teacher_model=teacher,
            )
            self.assertTrue(torch.isfinite(torch.tensor(ev["nll"])))
            self.assertGreaterEqual(ev["teacher_kl"], 0.0)
            self.assertEqual(count_hooks(teacher), 0)


class TestRepositoryInvariantsAndDataDisjointness(unittest.TestCase):
    def test_disjoint_dataset_has_zero_overlap(self) -> None:
        ds = build_disjoint_dataset(quick=False, root=ROOT)
        self.assertTrue(ds.overlap_audit["zero_overlap_verified"])
        self.assertTrue(ds.overlap_audit["bg_zero_overlap_with_val_test"])
        self.assertEqual(ds.overlap_audit["id_overlaps"], {"train/val": 0, "train/test": 0, "val/test": 0})
        self.assertEqual(
            ds.overlap_audit["normalized_content_overlaps"],
            {"train/val": 0, "train/test": 0, "val/test": 0},
        )

    def test_all_23_sealed_runs_locked_77_sources_4_docs_and_no_new_tracked_mods(self) -> None:
        self.assertEqual(len(SEALED_23_RUNS), 23)
        verified = verify_sealed_23_runs(root=ROOT)
        self.assertEqual(len(verified), 23)
        baseline = capture_integrity_baseline(root=ROOT)
        checks = assert_integrity_unchanged(baseline, root=ROOT)
        self.assertTrue(checks["no_new_tracked_modifications"])
        self.assertEqual(checks["sealed_runs_verified_count"], 23)
        self.assertEqual(checks["locked_sources_verified_count"], 77)
        self.assertEqual(checks["fixed_corpus_docs_verified_count"], 4)
        # Ensure none of the 77 locked sources or 4 fixed LM docs appear in git diff
        dirty = set(git_diff_tracked_files(root=ROOT))
        self.assertEqual(dirty & set(baseline["locked_77_sources"]), set())
        self.assertEqual(dirty & set(baseline["fixed_4_corpus_docs"]), set())

    def test_output_guard_blocks_sealed_runs_and_unauthorized_workspace_writes(self) -> None:
        # Sealed Item #29 run must be blocked
        with self.assertRaises(ProtocolError):
            validate_output(ROOT / "runs/cosine_bo_scheduler/results.json", formal=True, root=ROOT)
        # Official output blocked for non-formal runs
        with self.assertRaises(ProtocolError):
            validate_output(ROOT / OFFICIAL_OUTPUT, formal=False, root=ROOT)
        # Official artifact dir blocked for non-formal runs
        with self.assertRaises(ProtocolError):
            validate_artifact_dir(ROOT / OFFICIAL_ARTIFACT_DIR, formal=False, root=ROOT)
        # Formal official paths allowed
        self.assertEqual(validate_output(ROOT / OFFICIAL_OUTPUT, formal=True, root=ROOT), (ROOT / OFFICIAL_OUTPUT).resolve())
        self.assertEqual(
            validate_artifact_dir(ROOT / OFFICIAL_ARTIFACT_DIR, formal=True, root=ROOT),
            (ROOT / OFFICIAL_ARTIFACT_DIR).resolve(),
        )
        # External /tmp path allowed for quick runs
        self.assertEqual(
            validate_output(Path("/tmp/ticket_tracer_test_out.json"), formal=False, root=ROOT),
            Path("/tmp/ticket_tracer_test_out.json").resolve(),
        )


if __name__ == "__main__":
    unittest.main()
