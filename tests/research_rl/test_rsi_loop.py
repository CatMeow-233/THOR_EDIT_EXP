"""Unit tests for the full-stack RSI-RL self-evolution framework (stdlib unittest only)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import torch
from torch import nn

from research_rl.rsi_rl_loop.channels import (
    EditableQwenSystem,
    ForwardBudgetTracker,
    GatedLoRAChannel,
    SPARCCalibrationHead,
    generate_with_confidence,
)
from research_rl.rsi_rl_loop.diagnostics import (
    NegativeRepulsionArchive,
    compute_calibration_metrics,
    confidence_only_top_k,
    extract_diagnostic_state,
)
from research_rl.rsi_rl_loop.guards import (
    OFFICIAL_OUTPUT,
    ProtocolError,
    SEALED_19_RUNS,
    assert_integrity_unchanged,
    capture_integrity_baseline,
    validate_output,
)
from research_rl.rsi_rl_loop.meta_controller import (
    MAX_CONTROLLER_BYTES,
    MetaRLTrainer,
    MetaSelfEditPolicy,
    MetaTransition,
)
from research_rl.rsi_rl_loop.operators import (
    OPERATOR_NAMES,
    build_adafactor_autoclip,
    build_zero_probe_watchdog,
    execute_operator,
    execute_single_static_grpo,
    optimizer_persistent_bytes,
)
from research_rl.rsi_rl_loop.runner import RSILoopConfig, run_seed
from research_rl.rsi_rl_loop.scaffolding import QwenAIScaffoldingGuard
from research_rl.rsi_rl_loop.tasks import (
    RSITask,
    audit_task_partitions,
    build_rsi_tasks,
    verify_task_answer,
)


class _TinyTokenizer:
    """Minimal byte-level tokenizer for fast CPU unit tests without loading Qwen."""

    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [2 + (b % 60) for b in text.encode("utf-8")[:24]] or [2]

    def decode(self, ids: list[int], clean_up_tokenization_spaces: bool = False) -> str:
        # Map token ids deterministically to valid answer strings for unit test coverage
        if not ids:
            return ""
        mapping = {2: "10", 3: "12", 4: "A", 5: "B", 6: "TRUE", 7: "FALSE"}
        return mapping.get(int(ids[0]), str(int(ids[0]) + 5))


class _TinyMLP(nn.Module):
    def __init__(self, hidden: int = 16, inter: int = 24):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyBlock(nn.Module):
    def __init__(self, hidden: int = 16, inter: int = 24):
        super().__init__()
        self.mlp = _TinyMLP(hidden, inter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(x)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 16, inter: int = 24, layers: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_TinyBlock(hidden, inter) for _ in range(layers)])
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.generation_config = SimpleNamespace(eos_token_id=1)

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False, past_key_values=None, logits_to_keep=None):
        h = self.embed(input_ids)
        for block in self.model.layers:
            h = block(h)
        logits = self.lm_head(h)
        if isinstance(logits_to_keep, int):
            logits = logits[:, -logits_to_keep:, :]
        elif isinstance(logits_to_keep, torch.Tensor):
            logits = logits[:, logits_to_keep, :]
        return SimpleNamespace(logits=logits, past_key_values=None)


class _TinyRuntime:
    """Minimal QwenRuntime-compatible harness for fast CPU unit tests."""

    def __init__(self, seed: int = 0):
        torch.manual_seed(seed)
        self.model = _TinyCausalLM().eval().requires_grad_(False)
        self.tokenizer = _TinyTokenizer()
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self._dense = {}
        self._parents = {}
        for idx, block in enumerate(self.model.model.layers):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                name = f"model.layers.{idx}.mlp.{proj}.weight"
                self._dense[name] = getattr(block.mlp, proj)
                self._parents[name] = (block.mlp, proj)
        self.target_names = tuple(self._dense)
        self._native_versions = {name: (p, p._version) for name, p in self.model.named_parameters()}
        self._target_versions = {name: self._dense[name].weight._version for name in self.target_names}
        self.identity = {"model_id": "tiny-unit-test"}

    def encode_text(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    def encode_prompt(self, prompt: str) -> list[int]:
        return self.tokenizer.encode(prompt)

    def forward(self, input_ids, attention_mask=None, **kwargs):
        tokens = torch.as_tensor(input_ids, dtype=torch.long, device=self.device)
        if tokens.ndim == 1:
            tokens = tokens.unsqueeze(0)
        return self.model(input_ids=tokens, attention_mask=attention_mask, **kwargs)

    def teacher_forcing_batch(self, sequences, *, temperature: float = 1.0):
        max_len = max(len(p) + len(c) - 1 for p, c in sequences)
        rows, masks, positions = [], [], set()
        for p, c in sequences:
            pad = max_len - len(p) - len(c) + 1
            rows.append(list(p) + list(c[:-1]) + [0] * pad)
            masks.append([1] * (len(p) + len(c) - 1) + [0] * pad)
            positions.update(range(len(p) - 1, len(p) + len(c) - 1))
        positions = sorted(positions)
        logits = self.forward(rows, masks, logits_to_keep=torch.tensor(positions)).logits
        offsets = {pos: i for i, pos in enumerate(positions)}
        out = []
        for i, (p, c) in enumerate(sequences):
            start = offsets[len(p) - 1]
            pred = logits[i, start:start + len(c)].float() / temperature
            targets = torch.tensor(c, dtype=torch.long)
            out.append(pred.gather(-1, targets[:, None]).squeeze(-1) - pred.logsumexp(dim=-1))
        return out

    def restore_base(self):
        pass

    def assert_pristine(self, *, deep: bool = False):
        return {"pristine": True}


class RSILoopUnitTests(unittest.TestCase):
    def test_guards_verify_19_runs_and_77_sources(self):
        baseline = capture_integrity_baseline()
        self.assertEqual(len(baseline["sealed_19_runs"]), 19)
        self.assertEqual(len(baseline["locked_77_sources"]), 77)
        self.assertEqual(len(baseline["fixed_4_corpus_docs"]), 4)
        self.assertGreater(len(baseline["blueprint_pillars"]), 20)
        checks = assert_integrity_unchanged(baseline)
        self.assertTrue(all(checks.values()))

        # Output validation blocks sealed artifacts and non-formal writes inside workspace
        first_sealed = next(iter(SEALED_19_RUNS))
        with self.assertRaises(ProtocolError):
            validate_output(first_sealed, formal=True)
        with self.assertRaises(ProtocolError):
            validate_output(OFFICIAL_OUTPUT, formal=False)
        with tempfile.TemporaryDirectory() as td:
            ok_dest = validate_output(Path(td) / "quick.json", formal=False)
            self.assertEqual(ok_dest.name, "quick.json")

    def test_tasks_zero_overlap_and_exact_verifier(self):
        tasks = build_rsi_tasks(quick=False)
        manifest = audit_task_partitions(tasks)
        self.assertTrue(manifest["zero_overlap_verified"])
        self.assertTrue(all(v == 0 for v in manifest["partition_overlaps"].values()))

        t_int = RSITask("t1", "a", "heldout_test", "p", "42", "int", "c", "s")
        self.assertTrue(verify_task_answer(t_int, "42")["correct"])
        self.assertFalse(verify_task_answer(t_int, "The answer is 42")["correct"])
        self.assertTrue(verify_task_answer(t_int, "42\ufffd")["garbled"])

        t_state = RSITask("t2", "c", "domain_c_test", "p", "C", "state", "c", "s")
        self.assertTrue(verify_task_answer(t_state, "c")["correct"])
        self.assertFalse(verify_task_answer(t_state, "A")["correct"])

        t_bool = RSITask("t3", "c", "domain_c_test", "p", "FALSE", "bool", "c", "s")
        self.assertTrue(verify_task_answer(t_bool, "false")["correct"])
        self.assertFalse(verify_task_answer(t_bool, "TRUE")["correct"])

    def test_channels_snapshot_restore_and_native_freeze(self):
        rt = _TinyRuntime(seed=0)
        system = EditableQwenSystem(rt, rank=2, alpha=4.0, seed=0)
        opt = build_adafactor_autoclip(system, lr=1e-2)
        snap = system.capture_snapshot(optimizer=opt)

        # Mutate channel weights and SPARC head
        with torch.no_grad():
            system.channels[0].b.add_(0.5)
            system.channels[0].gate.fill_(1.7)
            system.sparc_head.conf_bias.fill_(-1.0)
        self.assertFalse(system.verify_bit_exact(snap, optimizer=opt))

        # Bit-exact rollback
        restored = system.restore_snapshot(snap, optimizer=opt)
        self.assertTrue(restored)
        self.assertTrue(system.verify_bit_exact(snap, optimizer=opt))
        audit = system.assert_native_frozen()
        self.assertEqual(audit["editable_blocks"], 6)
        system.uninstall()

    def test_diagnostics_hooks_clean_and_all_five_operators_execute(self):
        rt = _TinyRuntime(seed=1)
        system = EditableQwenSystem(rt, rank=2, alpha=4.0, seed=1)
        opt = build_adafactor_autoclip(system, lr=1e-2)
        wd = build_zero_probe_watchdog()
        rep = NegativeRepulsionArchive(system.num_blocks)
        rep.record_rejection([0, 1], op_id=2)

        tasks = build_rsi_tasks(quick=True)
        support = list(tasks["dev_support_a"])[:2] + list(tasks["dev_support_b"])[:2]
        diag = extract_diagnostic_state(
            system,
            support,
            draws=2,
            max_new_tokens=3,
            temperature=0.8,
            seed=0,
            repulsion_archive=rep,
        )
        self.assertEqual(tuple(diag.block_features.shape), (system.num_blocks, 8))
        self.assertEqual(tuple(diag.global_features.shape), (6,))
        self.assertEqual(diag.hooks_after_cleanup, 0)
        self.assertGreater(rep.block_repulsion_scores()[0], 0.0)
        self.assertEqual(len(confidence_only_top_k(diag, 2)), 2)

        # Exercise all 5 operators + single static GRPO cleanly
        rng = torch.Generator().manual_seed(7)
        for op_id in range(len(OPERATOR_NAMES)):
            snap = system.capture_snapshot(optimizer=opt)
            out = execute_operator(
                op_id, system, opt, wd, diag, [0, 1], step_tier=1,
                base_lr=5e-3, checkpoint_id=op_id + 1, rng=rng,
            )
            self.assertEqual(out.op_name, OPERATOR_NAMES[op_id])
            system.assert_native_frozen()
            self.assertTrue(system.restore_snapshot(snap, optimizer=opt))

        grpo_out = execute_single_static_grpo(
            system, opt, build_zero_probe_watchdog(), diag, draws=2, lr=5e-3, checkpoint_id=1
        )
        self.assertEqual(grpo_out.op_name, "Standard_GRPO_Full")
        self.assertGreaterEqual(optimizer_persistent_bytes(opt), 0)
        system.uninstall()

    def test_scaffolding_readonly_disjoint_and_anticheat_rollback(self):
        rt = _TinyRuntime(seed=2)
        system = EditableQwenSystem(rt, rank=2, alpha=4.0, seed=2)
        tasks = build_rsi_tasks(quick=True)
        guard = QwenAIScaffoldingGuard(tasks["dev_verify_a"][:2], tasks["lm_dev"][:1], max_new_tokens=3)

        with self.assertRaises(AttributeError):
            guard.min_improvement = 0.0  # type: ignore[misc]
        with self.assertRaises(ValueError):
            guard.assert_disjoint(tasks["dev_verify_a"][:1])
        self.assertEqual(guard.assert_disjoint(tasks["dev_support_a"][:2]), 0)

        snap = system.capture_snapshot()
        before = guard.audit(system, seed=0)
        # Simulate cheating edit: force confidence -> 1.0 without improving accuracy!
        with torch.no_grad():
            system.sparc_head.conf_bias.fill_(50.0)
        verdict = guard.review_edit(system, snap, before, base_lm_nll=before.lm_nll, seed=0)
        self.assertFalse(verdict.accepted)
        self.assertEqual(verdict.decision, "cheat_blocked")
        self.assertTrue(verdict.rollback_bit_exact)
        self.assertTrue(system.verify_bit_exact(snap))
        system.uninstall()

    def test_meta_controller_under_16kb_and_rl_updates_phi(self):
        policy = MetaSelfEditPolicy(seed=0)
        self.assertLess(policy.parameter_bytes(), MAX_CONTROLLER_BYTES)
        phi0 = policy.fingerprint()
        trainer = MetaRLTrainer(policy, lr=2e-2)

        bf = torch.randn(12, 8)
        gf = torch.randn(6)
        rng = torch.Generator().manual_seed(3)
        transitions = []
        for i in range(4):
            act = policy.act(bf + 0.1 * i, gf, top_k=3, rng=rng)
            self.assertEqual(len(set(act.block_indices)), 3)
            self.assertIn(act.op_id, range(5))
            self.assertIn(act.step_tier, range(3))
            transitions.append(
                MetaTransition(
                    bf + 0.1 * i, gf, act.block_indices, act.op_id, act.step_tier,
                    reward=1.0 if i % 2 == 0 else -0.5, accepted=(i % 2 == 0), net_gain=0.05 if i % 2 == 0 else 0.0,
                )
            )
        upd = trainer.update(transitions)
        self.assertTrue(upd["updated"])
        self.assertGreater(upd["phi_delta_norm"], 0.0)
        self.assertNotEqual(policy.fingerprint(), phi0)

    def test_end_to_end_tiny_seed_five_arms(self):
        rt = _TinyRuntime(seed=3)
        tasks = build_rsi_tasks(quick=True)
        cfg = RSILoopConfig(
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
        row = run_seed(rt, tasks, seed=0, config=cfg)
        self.assertTrue(row["meta_training"]["phi_updated_by_rl"])
        self.assertTrue(row["meta_training"]["under_16kb_verified"])
        self.assertEqual(len(row["arms"]), 5)
        for arm_data in row["arms"].values():
            self.assertTrue(arm_data["domain_ab_session"]["all_rollbacks_bit_exact"])
            self.assertTrue(arm_data["domain_c_session"]["all_rollbacks_bit_exact"])


if __name__ == "__main__":
    unittest.main()
