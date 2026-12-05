"""Comprehensive CPU unit tests for Item #39 (research_rl.nano_speed_fusion)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import stat
import tempfile
import types
import unittest

import torch
from torch import nn

from research_rl.emergence_widening_v2.expandable_channels import ExpandableTicketSystemV2
from research_rl.nano_speed_fusion.benchmark import (
    ARM_NAMES,
    SpeedFusionConfig,
    run_nano_speed_fusion_benchmark,
)
from research_rl.nano_speed_fusion.guards import (
    ITEM_33_SHA256,
    ITEM_34_SHA256,
    OFFICIAL_RESULTS_PATH,
    ROOT,
    SEALED_32_RUNS,
    ProtocolError,
    assert_integrity_unchanged,
    capture_integrity_baseline,
    publish_results_json,
    validate_output_path,
)
from research_rl.nano_speed_fusion.nano_tlc_blocks import (
    NanoTLCTransformer,
    ScratchAuditConfig,
    StandardGPTBaseline,
    run_nano_tlc_scratch_audit,
)
from research_rl.nano_speed_fusion.optimizers_nano import (
    CLASSIC_NS_COEFF,
    NorMuon,
    PolarExpressMuon,
    compute_optimizer_state_bytes,
    polar_express_orthogonalize,
    post_orthogonal_rms_scale,
    split_system_with_nano_optimizer,
)
from research_rl.nano_speed_fusion.schedules_and_tricks import (
    LowFreqBOGuard,
    OnlineLearnabilityBatchSelector,
    TailWeightAverager,
    ZeroOverheadConflictTracker,
    cosine_lr,
    logit_softcap,
    teacher_forcing_loss_with_softcap,
    wsd_lr,
)


class _TinyBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.mlp.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp.down_proj(torch.relu(self.mlp.up_proj(x)))


class _TinyQwenLikeModel(nn.Module):
    def __init__(self, vocab_size: int = 64, d_model: int = 24, d_ff: int = 48, n_layers: int = 8) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(num_hidden_layers=n_layers, hidden_size=d_model)
        self.model = nn.Module()
        self.model.embed = nn.Embedding(vocab_size, d_model)
        self.model.layers = nn.ModuleList([_TinyBlock(d_model, d_ff) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.eval().requires_grad_(False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, logits_to_keep=None, **kwargs):
        x = self.model.embed(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        if logits_to_keep is not None:
            if isinstance(logits_to_keep, int):
                x = x[:, -logits_to_keep:, :]
            else:
                x = x[:, logits_to_keep, :]
        logits = self.lm_head(x)
        return types.SimpleNamespace(logits=logits)


@dataclass
class _MockGen:
    text: str


class _MockQwenRuntime:
    def __init__(self, n_layers: int = 8) -> None:
        torch.manual_seed(42)
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.model = _TinyQwenLikeModel(vocab_size=64, d_model=24, d_ff=48, n_layers=n_layers)
        self.tokenizer = types.SimpleNamespace(pad_token_id=0, eos_token_id=1)
        self.identity = {"model_id": "mock-qwen-tiny", "device": "cpu", "dtype": "torch.float32"}

    def encode_text(self, text: str) -> list[int]:
        ids = [2 + (b % 60) for b in text.encode("utf-8")[:24]]
        return ids or [2, 3]

    def encode_prompt(self, prompt: str) -> list[int]:
        return self.encode_text(prompt)

    def encode_completion(self, completion: str, *, eos: bool = True) -> list[int]:
        ids = [2 + (b % 60) for b in completion.encode("utf-8")[:4]]
        if eos:
            ids.append(1)
        return ids

    def forward(self, input_ids, attention_mask=None, **kwargs):
        tokens = torch.as_tensor(input_ids, dtype=torch.long, device=self.device)
        if tokens.ndim == 1:
            tokens = tokens.unsqueeze(0)
        return self.model(input_ids=tokens, attention_mask=attention_mask, **kwargs)

    def teacher_forcing_batch(self, sequences, *, temperature: float = 1.0):
        max_len = max(len(p) + len(c) - 1 for p, c in sequences)
        rows, masks, pos_set = [], [], set()
        for p, c in sequences:
            pad = max_len - len(p) - len(c) + 1
            rows.append(list(p) + list(c[:-1]) + [0] * pad)
            masks.append([1] * (len(p) + len(c) - 1) + [0] * pad)
            pos_set.update(range(len(p) - 1, len(p) + len(c) - 1))
        positions = sorted(pos_set)
        logits = self.forward(rows, masks, logits_to_keep=torch.tensor(positions)).logits
        offsets = {pos: i for i, pos in enumerate(positions)}
        out = []
        for i, (p, c) in enumerate(sequences):
            start = offsets[len(p) - 1]
            pred = logits[i, start : start + len(c)].float() / temperature
            tgt = torch.as_tensor(c, dtype=torch.long)
            out.append(pred.gather(-1, tgt[:, None]).squeeze(-1) - pred.logsumexp(dim=-1))
        return out

    @torch.no_grad()
    def generate(self, prompts, *, max_new_tokens: int = 6, temperature: float = 0.0, use_cache: bool = True):
        return [_MockGen(text="TRUE") for _ in prompts]

    def assert_pristine(self, *, deep: bool = False) -> dict:
        return {"pristine": True, "deep": deep}


class TestNanoOptimizers(unittest.TestCase):
    def test_polar_express_orthogonalization_and_scale_invariance(self) -> None:
        torch.manual_seed(0)
        # Wide matrix (LoRA A shape), Tall matrix (LoRA B shape), Rank-1, and Ill-conditioned
        u, _ = torch.linalg.qr(torch.randn(12, 12))
        v, _ = torch.linalg.qr(torch.randn(128, 12))
        sv = torch.logspace(-3, 0, 12)
        ill = (u * sv) @ v.T

        o_ill = polar_express_orthogonalize(ill, steps=5)
        sv_pe = torch.linalg.svdvals(o_ill)
        self.assertTrue(torch.isfinite(o_ill).all())
        self.assertGreater(float(sv_pe.min().item()), 0.70)
        self.assertLess(float(sv_pe.max().item()), 1.15)

        # Positive scalar invariance (proves pre-orthogonal scaling cannot leak!)
        o_scaled = polar_express_orthogonalize(ill * 42.5, steps=5)
        self.assertLess(float((o_ill - o_scaled).abs().max().item()), 1e-5)

        # Classic NS vs Polar-Express on tiny singular value 1e-3
        x_cls = ill / (ill.norm() + 1e-7)
        a, b, c = CLASSIC_NS_COEFF
        for _ in range(5):
            g = x_cls @ x_cls.mT
            x_cls = a * x_cls + (b * g + c * (g @ g)) @ x_cls
        sv_cls = torch.linalg.svdvals(x_cls)
        self.assertGreater(float(sv_pe.min().item()), float(sv_cls.min().item()))

        # Tall matrix + Rank-1 matrix stability
        tall = torch.randn(128, 12)
        o_tall = polar_express_orthogonalize(tall, steps=5)
        self.assertEqual(tuple(o_tall.shape), (128, 12))
        self.assertTrue(torch.isfinite(o_tall).all())

        rank1 = torch.randn(12, 1) @ torch.randn(1, 64)
        o_r1 = polar_express_orthogonalize(rank1, steps=5)
        self.assertTrue(torch.isfinite(o_r1).all())

    def test_post_orthogonal_scaling_iron_law_and_memory_savings(self) -> None:
        torch.manual_seed(7)
        w1 = nn.Parameter(torch.randn(12, 64))
        w2 = nn.Parameter(w1.detach().clone())
        bias1 = nn.Parameter(torch.zeros(12))
        bias2 = nn.Parameter(torch.zeros(12))

        opt1 = NorMuon([w1, bias1], lr=0.02, weight_decay=0.0, fallback_1d="adamw")
        opt2 = NorMuon([w2, bias2], lr=0.02, weight_decay=0.0, fallback_1d="adafactor")

        g = torch.randn_like(w1)
        w1.grad = g.clone()
        w2.grad = g.clone() * 100.0  # 100x pre-scaling must yield identical 2D orthogonal update!
        bias1.grad = torch.ones_like(bias1)
        bias2.grad = torch.ones_like(bias2)
        opt1.step()
        opt2.step()

        self.assertLess(float((w1.data - w2.data).abs().max().item()), 1e-5)
        self.assertAlmostEqual(post_orthogonal_rms_scale((12, 3584), rms_scale=0.2), 0.2 * (3584 ** 0.5), places=5)

        # Verify state memory savings vs AdamW
        p_adam = nn.Parameter(torch.randn(12, 256))
        p_muon = nn.Parameter(torch.randn(12, 256))
        p_normuon = nn.Parameter(torch.randn(12, 256))
        o_adam = torch.optim.AdamW([p_adam], lr=1e-3)
        o_muon = PolarExpressMuon([p_muon], lr=1e-2)
        o_normuon = NorMuon([p_normuon], lr=1e-2)
        for p, o in ((p_adam, o_adam), (p_muon, o_muon), (p_normuon, o_normuon)):
            p.grad = torch.randn_like(p)
            o.step()
        b_adam = compute_optimizer_state_bytes(o_adam)
        b_muon = compute_optimizer_state_bytes(o_muon)
        b_normuon = compute_optimizer_state_bytes(o_normuon)
        self.assertLessEqual(b_muon * 2, b_adam)
        self.assertEqual(b_muon, p_muon.numel() * 4)
        self.assertLess(b_normuon, int(b_adam * 0.55))

    def test_zero_shock_widening_with_normuon_state_migration(self) -> None:
        rt = _MockQwenRuntime(n_layers=4)
        sys_exp = ExpandableTicketSystemV2(rt.model, num_layers=4, r_init=2, r_max=8, alpha=1.0, seed=0)
        tracker = ZeroOverheadConflictTracker(num_layers=4)
        with sys_exp.attached():
            opt = NorMuon(sys_exp.parameters(), lr=0.02, weight_decay=0.01)
            seq1 = [(rt.encode_prompt("compute 1 + 2"), rt.encode_completion("3"))]
            seq2 = [(rt.encode_prompt("compute 4 + 5"), rt.encode_completion("9"))]
            for seq in (seq1, seq2):
                sys_exp.zero_grad()
                loss = teacher_forcing_loss_with_softcap(rt, seq, softcap=30.0)
                loss.backward()
                tracker.record_from_system(sys_exp)
                opt.step()

            nids, scores, cdirs = tracker.compute_conflict_scores_and_dirs(sys_exp)
            chosen = sys_exp.select_top_k_eligible(nids, scores, 4, allow_multi_round=True)
            probe = rt.encode_prompt("test probe")
            rep = split_system_with_nano_optimizer(
                sys_exp,
                chosen,
                conflict_dirs=cdirs,
                epsilon_scale=0.05,
                optimizer=opt,
                probe_logits_fn=lambda: rt.forward([probe], logits_to_keep=1).logits[0, -1],
                step=2,
            )
            self.assertIsNotNone(rep["max_logit_shock"])
            self.assertLessEqual(float(rep["max_logit_shock"]), 1e-5)
            self.assertEqual(sys_exp.total_neurons, 12)

            # Verify migrated NorMuon state shapes match expanded parameters and step cleanly
            for layer in sys_exp.layers:
                st_a = opt.state[layer.a]
                st_b = opt.state[layer.b]
                self.assertEqual(tuple(st_a["momentum_buffer"].shape), tuple(layer.a.shape))
                self.assertEqual(tuple(st_a["second_momentum_buffer"].shape), (layer.rank, 1))
                self.assertEqual(tuple(st_b["momentum_buffer"].shape), tuple(layer.b.shape))
                self.assertEqual(tuple(st_b["second_momentum_buffer"].shape), (1, layer.rank))

            sys_exp.zero_grad()
            loss3 = teacher_forcing_loss_with_softcap(rt, seq1, softcap=30.0)
            loss3.backward()
            opt.step()
            self.assertTrue(all(torch.isfinite(p).all() for p in sys_exp.parameters()))


class TestSchedulesAndTricks(unittest.TestCase):
    def test_wsd_ema_softcap_and_learnability(self) -> None:
        # WSD stays flat at peak LR during middle plateau while cosine decays early
        self.assertAlmostEqual(wsd_lr(1.0, 50, 100, warmup_steps=10, cooldown_frac=0.25), 1.0, places=6)
        self.assertLess(cosine_lr(1.0, 50, 100, warmup_steps=10, min_lr_ratio=0.1), 0.70)
        self.assertLess(wsd_lr(1.0, 99, 100, warmup_steps=10, cooldown_frac=0.25, min_lr_ratio=0.05), 0.10)

        # Logit softcap strictly bounded and softcap=None matches runtime.teacher_forcing_batch
        raw = torch.tensor([-100.0, 0.0, 100.0])
        capped = logit_softcap(raw, cap=30.0)
        self.assertLess(float(capped.abs().max().item()), 30.0001)
        self.assertAlmostEqual(float(capped[1].item()), 0.0, places=6)

        rt = _MockQwenRuntime(n_layers=4)
        seqs = [(rt.encode_prompt("alpha beta"), rt.encode_completion("12"))]
        l_ref = -torch.cat(rt.teacher_forcing_batch(seqs)).mean()
        l_new = teacher_forcing_loss_with_softcap(rt, seqs, softcap=None)
        self.assertAlmostEqual(float(l_ref.item()), float(l_new.item()), places=5)

        # Tail EMA exact live restoration
        p = nn.Parameter(torch.tensor([1.0, 2.0]))
        ema = TailWeightAverager(start_step=2, mode="ema", decay=0.5)
        self.assertFalse(ema.update([p], step_idx=1))
        self.assertTrue(ema.update([p], step_idx=2))
        with torch.no_grad():
            p.data.copy_(torch.tensor([5.0, 6.0]))
        self.assertTrue(ema.update([p], step_idx=3))
        with ema.use_averaged([p]) as applied:
            self.assertTrue(applied)
            self.assertAlmostEqual(float(p.data[0].item()), 3.0, places=5)
        self.assertAlmostEqual(float(p.data[0].item()), 5.0, places=6)

        # RHO learnability selector + in-batch reweight
        enc = [(rt.encode_prompt(f"task {i}"), rt.encode_completion(str(i))) for i in range(6)]
        sel = OnlineLearnabilityBatchSelector([1.0] * 6, ref_weight=0.5)
        chosen_idx, chosen_seqs, dt = sel.select_batch(rt, [0, 1, 2, 3, 4, 5], enc, select_k=2)
        self.assertEqual(len(chosen_idx), 2)
        self.assertEqual(len(chosen_seqs), 2)
        self.assertGreaterEqual(dt, 0.0)
        self.assertEqual(sel.stats.total_samples_skipped, 4)

        loss_inb = sel.inbatch_learnability_loss(rt, [0, 1], enc, softcap=30.0)
        self.assertTrue(torch.isfinite(loss_inb))

    def test_low_freq_bo_guard_zero_drift_rollback(self) -> None:
        rt = _MockQwenRuntime(n_layers=4)
        sys_exp = ExpandableTicketSystemV2(rt.model, num_layers=4, r_init=2, r_max=8, alpha=1.0, seed=1)
        with sys_exp.attached():
            opt = NorMuon(sys_exp.parameters(), lr=0.02)
            guard = LowFreqBOGuard(seed=0, rebound_redline=0.02, patience_windows=2)
            guard.init_baseline(sys_exp, 1.50, step=0)
            best_snap_a0 = sys_exp.layers[0].a.detach().clone()

            # Mutate weights and report two consecutive bad rebounds
            with torch.no_grad():
                sys_exp.layers[0].a.add_(0.5)
            r1 = guard.observe_and_update(system=sys_exp, optimizer=opt, step=15, val_nll=1.60, window_wall_sec=1.0, max_grad_norm=1.0)
            self.assertFalse(r1["rolled_back"])
            r2 = guard.observe_and_update(system=sys_exp, optimizer=opt, step=30, val_nll=1.62, window_wall_sec=1.0, max_grad_norm=1.0)
            self.assertTrue(r2["rolled_back"])
            self.assertEqual(r2["rollback_drift"], 0.0)
            self.assertEqual(guard.max_rollback_drift, 0.0)
            self.assertEqual(float((sys_exp.layers[0].a - best_snap_a0).abs().max().item()), 0.0)


class TestNanoTLCBlocksAndBenchmark(unittest.TestCase):
    def test_nano_tlc_scratch_audit_and_param_parity(self) -> None:
        gpt = StandardGPTBaseline(vocab_size=256, d_model=192, n_layers=6, n_heads=6, mlp_hidden=616)
        nano = NanoTLCTransformer(vocab_size=256, d_model=192, n_layers=6, n_heads=6, mlp_hidden=576)
        p_gpt = sum(p.numel() for p in gpt.parameters())
        p_nano = sum(p.numel() for p in nano.parameters())
        rel_diff = abs(p_gpt - p_nano) / float(p_gpt)
        self.assertLess(rel_diff, 0.02, f"Expected matched params within 2%, got {p_gpt} vs {p_nano}")

        # Quick CPU end-to-end scratch audit
        texts = [f"Compute ({i} + {i+1}) * 3 = {(2*i+1)*3}. State transition A -> B -> C." for i in range(40)]
        cfg = ScratchAuditConfig(
            d_model=64,
            n_layers=4,
            n_heads=4,
            nano_mlp_hidden=128,
            gpt_mlp_hidden=148,
            seq_len=32,
            batch_size=4,
            total_steps=8,
            eval_interval=4,
            target_val_loss=5.0,
            seed=0,
        )
        out = run_nano_tlc_scratch_audit(texts[:30], texts[30:], device="cpu", config=cfg)
        self.assertEqual(set(out["arms"].keys()), {"gpt_baseline_adamw", "nano_tlc_arch_adamw", "nano_tlc_arch_normuon_wsd"})
        for arm in out["arms"].values():
            self.assertTrue(all(v == v for v in (arm["init_val_loss"], arm["final_val_loss"])))

    def test_end_to_end_8arm_benchmark_mock_runtime(self) -> None:
        rt = _MockQwenRuntime(n_layers=8)
        cfg = SpeedFusionConfig(
            num_layers=8,
            r_init_static=4,
            r_init_widen=2,
            r_max=8,
            total_steps=8,
            eval_checkpoints=(4, 8),
            growth_steps=(2, 4),
            split_per_event=8,  # 16 -> 24 -> 32 == 8 * 4 static exact parity!
            batch_size=2,
            eval_batch_size=4,
            warmup_steps_cosine=2,
            warmup_steps_wsd=2,
            ema_start_step=5,
            milestone_1_val_nll=4.10,
            milestone_2_val_nll=3.95,
            max_new_tokens=4,
            lm_max_tokens=24,
            scratch_total_steps=6,
            scratch_eval_interval=3,
            scratch_target_val_loss=5.0,
        )
        res = run_nano_speed_fusion_benchmark(rt, seeds=(0, 1), config=cfg, quick=True)
        self.assertEqual(tuple(res["arm_summaries"].keys()), ARM_NAMES)
        self.assertTrue(res["physics_and_guard_audit"]["exact_final_param_parity_verified"])
        self.assertTrue(res["physics_and_guard_audit"]["zero_shock_verified"])
        self.assertTrue(res["physics_and_guard_audit"]["zero_rollback_drift_verified"])
        self.assertIsNotNone(res["physics_and_guard_audit"]["arm7_learnability_gate_decision"])
        # Strict JSON serializability (no NaN/Inf)
        encoded = json.dumps(res, allow_nan=False)
        self.assertGreater(len(encoded), 1000)


class TestConcurrentSafeGuards(unittest.TestCase):
    def test_integrity_baseline_and_atomic_publish(self) -> None:
        self.assertEqual(len(SEALED_32_RUNS), 32)
        self.assertEqual(SEALED_32_RUNS["runs/emergence_widening_ticket/results.json"], ITEM_33_SHA256)
        self.assertEqual(SEALED_32_RUNS["runs/emergence_widening_v2/results.json"], ITEM_34_SHA256)

        baseline = capture_integrity_baseline(root=ROOT)
        checks = assert_integrity_unchanged(baseline, root=ROOT)
        self.assertTrue(checks["sealed_32_runs"])
        self.assertTrue(checks["item_33_sha256_verified"])
        self.assertTrue(checks["item_34_sha256_verified"])
        self.assertTrue(checks["locked_77_sources"])
        self.assertTrue(checks["fixed_4_corpus_docs"])
        self.assertTrue(checks["git_diff_empty"])

        # Official path forbidden for non-formal runs; sealed runs always forbidden
        with self.assertRaises(ProtocolError):
            validate_output_path(ROOT / OFFICIAL_RESULTS_PATH, formal=False, root=ROOT)
        with self.assertRaises(ProtocolError):
            validate_output_path(ROOT / "runs/emergence_widening_v2/results.json", formal=True, root=ROOT)

        # Atomic publish outside workspace with 0644 permissions
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "smoke.json"
            published = publish_results_json(out_path, {"ok": True}, formal=False, baseline=baseline, root=ROOT)
            self.assertTrue(published.is_file())
            mode = stat.S_IMODE(published.stat().st_mode)
            self.assertEqual(mode, 0o644)
            self.assertEqual(json.loads(published.read_text()), {"ok": True})


if __name__ == "__main__":
    unittest.main()
