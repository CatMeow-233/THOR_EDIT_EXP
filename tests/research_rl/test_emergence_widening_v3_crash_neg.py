"""Stdlib unittest suite for Item #38: Mixed Growth + Crash-Negative Data Co-Training."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import stat
import tempfile
from time import perf_counter
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from research_rl.emergence_widening_v2.datasets import build_emergence_dataset_v2
from research_rl.emergence_widening_v3_crash_neg.benchmark import (
    ARM_NAMES,
    PARITY_ARMS,
    BenchmarkConfigV3,
    build_meta_lm_tasks,
    run_emergence_widening_v3_crash_neg_benchmark,
)
from research_rl.emergence_widening_v3_crash_neg.crash_buffer import (
    CRASH_LM_FORGETTING,
    CRASH_POST_SPLIT_CHOKE,
    CRASH_VAL_SPIKE,
    CrashEventRecord,
    CrashNegativeBuffer,
    SafePositiveBuffer,
    SafeTransitionRecord,
    classify_window_outcome,
)
from research_rl.emergence_widening_v3_crash_neg.guards import (
    OFFICIAL_RESULTS_PATH,
    ROOT,
    SEALED_32_RUNS,
    ProtocolError,
    assert_integrity_unchanged,
    assert_zero_hooks,
    capture_integrity_baseline,
    git_diff_tracked_files,
    publish_results_json,
    validate_output_path,
    verify_zero_overlap_splits,
)
from research_rl.emergence_widening_v3_crash_neg.joint_controller import (
    ACTION_DIM,
    JOINT_FEATURE_DIM,
    LAMBDA_ANCHOR_MAX,
    LR_DAMP_MAX,
    LR_DAMP_MIN,
    PRUNE_OVERFIT_MAX,
    P_DROP_MAX,
    SPLIT_PROT_MAX,
    CrashRepulsionTrainer,
    JointGrowthRegulator,
    ProtectedExpandableSystem,
    build_joint_growth_features,
    joint_controls_to_norm,
    norm_to_joint_controls,
)


# ---------------------------------------------------------------------------
# Minimal mock 8-layer Qwen-like Transformer for fast CPU end-to-end testing
# ---------------------------------------------------------------------------

class _MockConfig:
    def __init__(self, num_hidden_layers: int = 8, hidden_size: int = 24, intermediate_size: int = 32, vocab_size: int = 64):
        self.num_hidden_layers = num_hidden_layers
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.vocab_size = vocab_size


class _MockMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.up_proj(x)))


class _MockBlock(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.mlp = _MockMLP(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * self.mlp(self.norm(x))


class _MockInnerModel(nn.Module):
    def __init__(self, cfg: _MockConfig) -> None:
        super().__init__()
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([_MockBlock(cfg.hidden_size, cfg.intermediate_size) for _ in range(cfg.num_hidden_layers)])


@dataclass
class _MockOut:
    logits: torch.Tensor


class _MockCausalLM(nn.Module):
    def __init__(self, cfg: _MockConfig) -> None:
        super().__init__()
        self.config = cfg
        self.model = _MockInnerModel(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> _MockOut:
        h = self.model.embed(input_ids)
        for block in self.model.layers:
            h = block(h)
        return _MockOut(logits=self.lm_head(h))


@dataclass
class _MockGen:
    text: str


class _MockRuntime:
    def __init__(self, num_layers: int = 8) -> None:
        torch.manual_seed(42)
        self.cfg = _MockConfig(num_hidden_layers=num_layers, hidden_size=24, intermediate_size=32, vocab_size=64)
        self.model = _MockCausalLM(self.cfg).eval().requires_grad_(False)
        self.device = torch.device("cpu")
        self.identity = {"model_id": "mock-qwen-v3", "num_layers": num_layers}
        self._base_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}

    def encode_text(self, text: str) -> list[int]:
        ids = [(ord(ch) % (self.cfg.vocab_size - 4)) + 2 for ch in text[:20]]
        return ids if len(ids) >= 2 else [2, 3]

    def encode_prompt(self, prompt: str) -> list[int]:
        return self.encode_text(prompt)[:12]

    def encode_completion(self, answer: str) -> list[int]:
        return [(ord(ch) % (self.cfg.vocab_size - 4)) + 2 for ch in (answer or "0")[:4]] + [1]

    def forward(self, input_ids) -> _MockOut:
        t = torch.as_tensor(input_ids, dtype=torch.long, device=self.device)
        if t.ndim == 1:
            t = t.unsqueeze(0)
        return self.model(t)

    def teacher_forcing_batch(self, sequences) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for p, c in sequences:
            seq = list(p) + list(c[:-1])
            logits = self.forward(seq).logits[0]
            pred = logits[len(p) - 1 : len(p) - 1 + len(c)].float()
            targets = torch.tensor(c, dtype=torch.long, device=self.device)
            lp = pred.gather(-1, targets[:, None]).squeeze(-1) - pred.logsumexp(dim=-1)
            out.append(lp)
        return out

    @torch.no_grad()
    def generate(self, prompts, *, max_new_tokens: int = 6, temperature: float = 0.0, use_cache: bool = True):
        gens = []
        for p in prompts:
            ids = self.encode_prompt(p)
            logits = self.forward(ids).logits[0, -1]
            tok = int(logits.argmax().item())
            gens.append(_MockGen(text="TRUE" if tok % 2 == 0 else "42"))
        return gens

    def assert_pristine(self, *, deep: bool = False) -> dict[str, object]:
        for name, param in self.model.named_parameters():
            if param.requires_grad or param.grad is not None:
                raise RuntimeError(f"Frozen mock param modified: {name}")
            if not torch.equal(param.detach(), self._base_state[name]):
                raise RuntimeError(f"Frozen mock param drifted: {name}")
        return {"mock_pristine": True, "deep": deep}


# ---------------------------------------------------------------------------
# Test Cases
# ---------------------------------------------------------------------------

class TestEmergenceWideningV3CrashNeg(unittest.TestCase):
    def test_01_guards_sealed_32_concurrent_safe_and_atomic_publish(self) -> None:
        self.assertEqual(len(SEALED_32_RUNS), 32)
        self.assertIn("runs/emergence_widening_ticket/results.json", SEALED_32_RUNS)
        self.assertIn("runs/emergence_widening_v2/results.json", SEALED_32_RUNS)
        self.assertEqual(git_diff_tracked_files(root=ROOT), [])

        baseline = capture_integrity_baseline(root=ROOT)
        checks = assert_integrity_unchanged(baseline, root=ROOT)
        self.assertTrue(checks["sealed_32_runs"])
        self.assertTrue(checks["v1_package_unchanged"])
        self.assertTrue(checks["v2_package_unchanged"])
        self.assertEqual(checks["sealed_32_verified_count"], 32)
        # Ensure we do NOT hardcode total runs/*.json count (safe for parallel #37!)
        self.assertNotIn("all_prior_run_jsons", baseline)

        # Reject sealed path and non-formal writes to official path
        with self.assertRaises(ProtocolError):
            validate_output_path(ROOT / "runs/emergence_widening_v2/results.json", formal=True, root=ROOT)
        with self.assertRaises(ProtocolError):
            validate_output_path(ROOT / OFFICIAL_RESULTS_PATH, formal=False, root=ROOT)

        # Atomic 0644 publish to external temp dir
        with tempfile.TemporaryDirectory() as tmpdir:
            dest = Path(tmpdir) / "v3_smoke.json"
            published = publish_results_json(dest, {"ok": True, "val": 1.25}, formal=False, baseline=baseline, root=ROOT)
            self.assertEqual(published, dest.resolve())
            mode = stat.S_IMODE(published.stat().st_mode)
            self.assertEqual(mode, 0o644)
            self.assertEqual(json.loads(published.read_text(encoding="utf-8")), {"ok": True, "val": 1.25})

    def test_02_seven_way_zero_overlap_including_meta_lm(self) -> None:
        ds = build_emergence_dataset_v2(quick=False)
        meta_lm = build_meta_lm_tasks(quick=False)
        self.assertEqual(len(meta_lm), 4)
        self.assertEqual(len(ds.eval_train), 320)
        self.assertEqual(len(ds.eval_val), 48)
        self.assertEqual(len(ds.heldout_test), 96)
        self.assertEqual(len(ds.lm_test), 16)

        audit = verify_zero_overlap_splits(
            {
                "meta_train": ds.meta_train,
                "meta_val": ds.meta_val,
                "meta_lm": meta_lm,
                "eval_train": ds.eval_train,
                "eval_val": ds.eval_val,
                "heldout_test": ds.heldout_test,
                "lm_test": ds.lm_test,
            }
        )
        self.assertTrue(audit["zero_overlap_verified"])

    def test_03_crash_classifier_three_types_and_buffers(self) -> None:
        # 1. val_spike_crash
        r1 = classify_window_outcome(
            delta_val_nll=0.040,
            delta_gap=0.020,
            delta_lm_nll=0.005,
            triggered_rollback=False,
            just_split=False,
            mean_p_drop=0.05,
            mean_lr_damp=0.90,
            mean_split_prot_gate=0.80,
        )
        self.assertTrue(r1["is_crash"])
        self.assertIn(CRASH_VAL_SPIKE, r1["crash_types"])
        self.assertGreaterEqual(r1["severity_weight"], 1.0)
        self.assertFalse(r1["is_safe_positive"])

        # 2. lm_forgetting_crash
        r2 = classify_window_outcome(
            delta_val_nll=-0.020,
            delta_gap=0.005,
            delta_lm_nll=0.045,
            triggered_rollback=False,
            just_split=False,
            mean_p_drop=0.02,
            mean_lr_damp=0.95,
            mean_split_prot_gate=0.80,
        )
        self.assertTrue(r2["is_crash"])
        self.assertIn(CRASH_LM_FORGETTING, r2["crash_types"])
        self.assertFalse(r2["is_safe_positive"])

        # 3. post_split_choke_crash (directly targets #34 arm5!)
        r3 = classify_window_outcome(
            delta_val_nll=0.001,
            delta_gap=0.000,
            delta_lm_nll=0.000,
            triggered_rollback=False,
            just_split=True,
            mean_p_drop=0.25,
            mean_lr_damp=0.50,
            mean_split_prot_gate=0.20,
        )
        self.assertTrue(r3["is_crash"])
        self.assertIn(CRASH_POST_SPLIT_CHOKE, r3["crash_types"])
        self.assertFalse(r3["is_safe_positive"])

        # 4. Safe positive transition
        r4 = classify_window_outcome(
            delta_val_nll=-0.025,
            delta_gap=-0.005,
            delta_lm_nll=0.004,
            triggered_rollback=False,
            just_split=True,
            mean_p_drop=0.05,
            mean_lr_damp=0.94,
            mean_split_prot_gate=0.90,
        )
        self.assertFalse(r4["is_crash"])
        self.assertTrue(r4["is_safe_positive"])
        self.assertGreater(r4["realized_utility"], 0.0)

    def test_04_joint_growth_regulator_under_48kb_bounds_and_sub_ms_forward(self) -> None:
        torch.manual_seed(7)
        net = JointGrowthRegulator(input_dim=JOINT_FEATURE_DIM, hidden_dim=32, num_heads=4)
        self.assertLess(net.parameter_bytes, 48 * 1024)
        self.assertEqual(JOINT_FEATURE_DIM, 12)
        self.assertEqual(ACTION_DIM, 5)

        feats = torch.randn(8, JOINT_FEATURE_DIM)
        ctrl = net.predict_control(feats)
        self.assertEqual(ctrl.action_norm.shape, (8, 5))
        for v in ctrl.p_drop:
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, P_DROP_MAX + 1e-6)
        for v in ctrl.lambda_anchor:
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, LAMBDA_ANCHOR_MAX + 1e-6)
        for v in ctrl.lr_damp:
            self.assertGreaterEqual(v, LR_DAMP_MIN - 1e-6)
            self.assertLessEqual(v, LR_DAMP_MAX + 1e-6)
        for v in ctrl.split_protection_gate:
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, SPLIT_PROT_MAX + 1e-6)
        for v in ctrl.prune_overfit_ratio:
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, PRUNE_OVERFIT_MAX + 1e-6)

        # Warm up & check fast CPU forward latency (<5ms generous CI bound; typically <0.5ms)
        _ = net.predict_control(feats)
        t0 = perf_counter()
        for _ in range(20):
            _ = net.predict_control(feats)
        avg_ms = (perf_counter() - t0) * 1000.0 / 20.0
        self.assertLess(avg_ms, 5.0)

    def test_05_crash_repulsion_pushes_policy_away_from_crash_actions(self) -> None:
        torch.manual_seed(12)
        L = 8
        safe_buf = SafePositiveBuffer()
        crash_buf = CrashNegativeBuffer()

        # Construct contrasting post-split states where choke crashes and protected release succeeds
        safe_act = joint_controls_to_norm([0.04] * L, [0.008] * L, [0.95] * L, [0.92] * L, [0.02] * L)
        choke_act = joint_controls_to_norm([0.27] * L, [0.072] * L, [0.45] * L, [0.10] * L, [0.02] * L)
        steady_safe = joint_controls_to_norm([0.14] * L, [0.030] * L, [0.78] * L, [0.40] * L, [0.12] * L)
        loose_crash = joint_controls_to_norm([0.00] * L, [0.000] * L, [1.00] * L, [0.10] * L, [0.00] * L)

        for i in range(4):
            s_post = torch.zeros(L, JOINT_FEATURE_DIM)
            s_post[:, 10] = 0.05 * i  # steps_since_split_norm near 0
            s_post[:, 11] = 0.50      # newly_split_fraction high
            s_post[:, 9] = torch.linspace(0.0, 1.0, L)
            safe_buf.add_strict(
                SafeTransitionRecord(
                    state_features=s_post,
                    action_norm=safe_act,
                    realized_utility=0.05,
                    delta_val_nll=-0.05,
                    delta_lm_nll=0.0,
                    delta_gap=-0.01,
                    just_split=True,
                    round_idx=0,
                    step=16 + i,
                    seed=0,
                )
            )
            crash_buf.add(
                CrashEventRecord(
                    state_features=s_post,
                    action_norm=choke_act,
                    crash_types=(CRASH_POST_SPLIT_CHOKE,),
                    severity_weight=2.5,
                    delta_val_nll=0.02,
                    delta_lm_nll=0.0,
                    delta_gap=0.01,
                    triggered_rollback=False,
                    just_split=True,
                    round_idx=0,
                    step=16 + i,
                    seed=0,
                )
            )

            s_steady = torch.zeros(L, JOINT_FEATURE_DIM)
            s_steady[:, 0] = 0.08     # high gen_gap
            s_steady[:, 2] = 0.05     # val_rebound
            s_steady[:, 10] = 1.0     # fully steady state
            s_steady[:, 11] = 0.0
            s_steady[:, 9] = torch.linspace(0.0, 1.0, L)
            safe_buf.add_strict(
                SafeTransitionRecord(
                    state_features=s_steady,
                    action_norm=steady_safe,
                    realized_utility=0.03,
                    delta_val_nll=-0.03,
                    delta_lm_nll=0.0,
                    delta_gap=-0.01,
                    just_split=False,
                    round_idx=0,
                    step=48 + i,
                    seed=0,
                )
            )
            crash_buf.add(
                CrashEventRecord(
                    state_features=s_steady,
                    action_norm=loose_crash,
                    crash_types=(CRASH_VAL_SPIKE,),
                    severity_weight=2.5,
                    delta_val_nll=0.05,
                    delta_lm_nll=0.03,
                    delta_gap=0.04,
                    triggered_rollback=True,
                    just_split=False,
                    round_idx=0,
                    step=48 + i,
                    seed=0,
                )
            )

        net_repel = JointGrowthRegulator(input_dim=JOINT_FEATURE_DIM, hidden_dim=32, num_heads=4)
        trainer_repel = CrashRepulsionTrainer(net_repel, lambda_crash=1.5, crash_margin=0.80, lambda_pair=0.8)
        audit_repel = trainer_repel.fit(safe_buf, crash_buf, use_crash_repulsion=True, epochs=100, seed=5)

        self.assertGreater(
            audit_repel["mean_distance_from_crash_actions_after"],
            audit_repel["mean_distance_from_crash_actions_before"],
        )
        self.assertGreater(audit_repel["mean_distance_from_crash_actions_after"], 0.70)
        self.assertLess(audit_repel["final_safe_mse_loss"], 0.05)

        # Verify predicted control on post-split state actually avoids choke!
        s_post_q = torch.zeros(L, JOINT_FEATURE_DIM)
        s_post_q[:, 10] = 0.0
        s_post_q[:, 11] = 0.5
        s_post_q[:, 9] = torch.linspace(0.0, 1.0, L)
        c_post = net_repel.predict_control(s_post_q)
        self.assertGreater(sum(c_post.lr_damp) / L, 0.80)
        self.assertGreater(sum(c_post.split_protection_gate) / L, 0.70)
        self.assertLess(sum(c_post.p_drop) / L, 0.12)

    def test_06_protected_system_zero_shock_split_protection_and_hard_prune(self) -> None:
        rt = _MockRuntime(num_layers=8)
        wide = ProtectedExpandableSystem(rt.model, num_layers=8, r_init=12, r_max=24, alpha=1.0, seed=3)
        grow = ProtectedExpandableSystem(rt.model, num_layers=8, r_init=2, r_max=24, alpha=1.0, protection_horizon=8, seed=3)
        expected_params = wide.total_trainable_params

        with grow.attached():
            opt = grow.build_per_layer_optimizer(lr=1e-2, weight_decay=0.01)
            batch = [([2, 3, 4, 5], [6, 1]), ([3, 4, 5, 6], [7, 1])]

            # Train 2 steps before first split
            for st in (1, 2):
                grow.set_current_step(st)
                with grow.train_mode():
                    opt.zero_grad(set_to_none=True)
                    loss = -torch.cat(rt.teacher_forcing_batch(batch)).mean()
                    loss.backward()
                    opt.step()

            # Before split: steps_since_split_norm == 1.0, newly_split_fraction == 0.0
            tel0 = grow.collect_joint_telemetry(current_step=2)
            self.assertTrue(all(abs(v - 1.0) < 1e-6 for v in tel0["steps_since_split_norm"]))
            self.assertTrue(all(abs(v - 0.0) < 1e-6 for v in tel0["newly_split_fraction"]))

            # Split neuron 0 in layer 0 ONLY (leaving neuron 1 untouched/mature!)
            report = grow.apply_split_event(
                [(0, 0)],
                epsilon_scale=0.05,
                optimizer=opt,
                probe_logits_fn=lambda: rt.forward([2, 3, 4, 5]).logits,
                step=2,
            )
            self.assertIsNotNone(report.max_logit_shock)
            self.assertLess(report.max_logit_shock, 1e-5)

            # Right after split at step=2: layer 0 has steps_since_split_norm == 0.0 and newly_split_fraction == 1/3
            tel1 = grow.collect_joint_telemetry(current_step=2)
            self.assertAlmostEqual(tel1["steps_since_split_norm"][0], 0.0, places=6)
            self.assertAlmostEqual(tel1["newly_split_fraction"][0], 1.0 / 3.0, places=6)
            self.assertAlmostEqual(tel1["steps_since_split_norm"][1], 1.0, places=6)

            # Verify split_protection_gate=1.0 exempts newly-split channels (0 & 2) from L2-SP penalty while keeping mature channel 1 penalized!
            l0 = grow.layers[0]
            l0.update_anchor()
            l0.set_split_protection_gate(1.0)
            with torch.no_grad():
                l0.a.data[0].add_(0.5)   # protected split twin
                l0.a.data[2].add_(0.5)   # protected newly-born child
                # channel 1 unchanged from anchor -> zero drift
            pen_only_protected = float(l0.protected_l2_sp_penalty(current_step=2).item())
            self.assertAlmostEqual(pen_only_protected, 0.0, places=5)
            with torch.no_grad():
                l0.a.data[1].add_(0.5)   # mature channel drifted
            pen_with_mature = float(l0.protected_l2_sp_penalty(current_step=2).item())
            self.assertGreater(pen_with_mature, 1.0)

            # Verify split_protection_gate=1.0 exempts newly-split channels from lr_damp=0.40
            grow.set_current_step(3)
            l0.set_split_protection_gate(1.0)
            a_before = l0.a.data.clone()
            with grow.train_mode():
                opt.zero_grad(set_to_none=True)
                loss = -torch.cat(rt.teacher_forcing_batch(batch)).mean()
                loss.backward()
                grow.step_with_protected_lr_damp(opt, base_lr=1e-2, lr_damps=[0.40] * 8, current_step=3)
            # Ensure finite update happened
            self.assertTrue(torch.isfinite(l0.a.data).all())
            self.assertGreater(float((l0.a.data - a_before).abs().max().item()), 0.0)

            # Verify hard_prune_overfit_channels NEVER touches protected channels (0 & 2) at step=3,
            # and DOES zero b[:, j] == 0.0 on overfit mature channels once protection expires (step=20)!
            with torch.no_grad():
                # Give all 3 channels non-zero b norms & make channel 2 (protected!) have huge drift
                l0.b.data.fill_(0.5)
                l0.a.data[2].add_(5.0)
            # Grow layer 0 to rank 5 so min_keep allows pruning
            grow.apply_split_event([(0, 1), (0, 1)], optimizer=opt, step=2)
            with torch.no_grad():
                l0.b.data.fill_(0.5)
            # At step=3 ALL 5 channels in layer 0 were touched at step=2 -> 0 eligible -> 0 pruned!
            pruned_protected = l0.hard_prune_overfit_channels(
                prune_ratio=0.20,
                current_step=3,
                neg_val_signal=0.05,
                layer_idx=0,
                optimizer=opt,
            )
            self.assertEqual(len(pruned_protected), 0)

            # At step=20 (past protection_horizon=8), all channels are mature -> hard prune zeroes exact DeltaW_{l,j} -> 0!
            pruned_mature = l0.hard_prune_overfit_channels(
                prune_ratio=0.20,
                current_step=20,
                neg_val_signal=0.05,
                layer_idx=0,
                optimizer=opt,
            )
            self.assertEqual(len(pruned_mature), 1)
            pruned_ch = pruned_mature[0]["channel_idx"]
            self.assertEqual(float(l0.b.data[:, pruned_ch].abs().max().item()), 0.0)
            self.assertEqual(pruned_mature[0]["b_norm_after"], 0.0)

            # Verify 0.0-drift snapshot restore
            snap = grow.snapshot_state()
            with torch.no_grad():
                l0.b.data.add_(1.0)
            drift = grow.restore_state(snap, optimizer=opt)
            self.assertEqual(drift, 0.0)

            # Finish widening to exact 96 neurons parity
            rem = 96 - grow.total_neurons
            stats = grow.extract_neuron_features(
                lambda b: -torch.cat(rt.teacher_forcing_batch(b)).mean(),
                [batch[0]],
                [batch[1]],
            )
            sel = grow.select_top_k_eligible(stats.neuron_ids, stats.grad_conflicts, rem, allow_multi_round=True)
            rep_final = grow.apply_split_event(
                sel,
                conflict_dirs=stats.conflict_dirs,
                optimizer=opt,
                probe_logits_fn=lambda: rt.forward([2, 3, 4, 5]).logits,
                step=21,
            )
            self.assertLess(rep_final.max_logit_shock, 1e-5)
            self.assertEqual(grow.total_trainable_params, expected_params)

        assert_zero_hooks(rt.model)
        rt.assert_pristine(deep=True)

    def test_07_end_to_end_quick_5arm_benchmark_on_mock_runtime(self) -> None:
        rt = _MockRuntime(num_layers=8)
        cfg = BenchmarkConfigV3.quick_preset(num_layers=8)
        result = run_emergence_widening_v3_crash_neg_benchmark(
            rt,
            seeds=(0, 1),
            config=cfg,
            quick=True,
        )

        # Verify strict JSON serializability (no NaN/Inf)
        blob = json.dumps(result, ensure_ascii=False, allow_nan=False)
        self.assertGreater(len(blob), 1000)

        self.assertEqual(result["schema_version"], "emergence_widening_v3_crash_neg")
        self.assertTrue(result["dataset_audit"]["zero_overlap_audit"]["zero_overlap_verified"])

        phys = result["physics_and_controller_audit"]
        self.assertTrue(phys["zero_shock_verified"])
        self.assertTrue(phys["exact_final_param_parity_verified"])
        self.assertTrue(phys["zero_drift_rollback_verified"])
        self.assertTrue(phys["joint_controller_architecture"]["under_48kb_verified"])
        self.assertEqual(phys["lingering_hooks"], 0)

        # Verify Stage 1 Round 0 -> Round 1 -> Round 2 loop records
        co = result["co_training_crash_loop"]
        self.assertEqual(set(co["rounds"].keys()), {"round0", "round1", "round2"})
        self.assertEqual(len(co["crash_rate_curve"]), 3)
        self.assertEqual(len(co["distance_from_crash_curve"]), 3)
        self.assertIn("no_crash_ablation_meta_audit", co)

        # Verify all 5 arms present & exact param parity
        self.assertEqual(tuple(result["arm_summaries"].keys()), ARM_NAMES)
        p0 = result["arm_summaries"][PARITY_ARMS[0]]["final_trainable_params"]
        for arm in ARM_NAMES:
            s = result["arm_summaries"][arm]
            self.assertEqual(s["final_trainable_params"], p0)
            self.assertIn("overhead_pct_vs_arm0", s)
            self.assertIn("total_rollback_events", s)
            self.assertIn("total_crash_events", s)
            self.assertIn("hard_pruned_channels_count", s)
            self.assertIn("avg_active_params", s)

        # Verify all required litmus verdicts
        lv = result["litmus_verdicts"]
        for key in (
            "arm3_vs_arm2",
            "arm4_vs_arm2",
            "arm3_vs_arm1",
            "arm4_vs_arm1",
            "arm4_vs_arm3",
            "arm3_vs_arm0",
            "arm4_vs_arm0",
            "vs_item34_arm5_reference",
        ):
            self.assertIn(key, lv)


if __name__ == "__main__":
    unittest.main()
