"""Standard-library unittest suite for Item #31 StagedApexPipeline (CPU-only, zero pytest dependency)."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
from pathlib import Path
import subprocess
import sys
import unittest

import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research_rl.staged_apex_pipeline.benchmark import (
    ARM_NAMES,
    run_six_arm_benchmark_with_runtime,
)
from research_rl.staged_apex_pipeline.data_mix import (
    ApexTask,
    MixedDatasetBuilder,
    verify_apex_answer,
)
from research_rl.staged_apex_pipeline.guards import (
    ROOT,
    SEALED_23_RUNS,
    assert_integrity_unchanged,
    capture_integrity_baseline,
    verify_sealed_23_runs,
)
from research_rl.staged_apex_pipeline.micro_sft_apex import (
    MicroSFTApexPolisher,
    MicroSFTConfig,
    snapshot_parameters,
)
from research_rl.staged_apex_pipeline.pipeline import (
    PipelineConfig,
    allocate_stage_budgets,
)
from research_rl.staged_apex_pipeline.standard_rl import (
    HighScoreTrajectory,
    StandardRLBackbone,
    compute_group_advantages,
)
from research_rl.staged_apex_pipeline.trajectory_warmup import SingleModelTrajectoryMiner


@dataclass(frozen=True)
class _FakeGeneration:
    prompt_index: int
    draw_index: int
    prompt_ids: list[int]
    completion_ids: list[int]
    text: str
    stop_reason: str
    model_logprobs: list[float]
    sampling_logprobs: list[float]


class _TinyLoRALM(nn.Module):
    """Minimal deterministic byte-level language model with frozen base + rank-4 LoRA for CPU smoke tests."""

    def __init__(self, vocab_size: int = 260, hidden: int = 24) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.emb = nn.Embedding(vocab_size, hidden)
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.head = nn.Linear(hidden, vocab_size, bias=False)
        for p in self.parameters():
            p.requires_grad_(False)
        self.adapter_a: nn.Parameter | None = None
        self.adapter_b: nn.Parameter | None = None
        self.adapter_scale: float = 2.0
        self.adapter_active: bool = False

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(input_ids)
        base = self.proj(h)
        if self.adapter_active and self.adapter_a is not None and self.adapter_b is not None:
            delta = F.linear(F.linear(h, self.adapter_a), self.adapter_b) * self.adapter_scale
            h = torch.tanh(base + delta)
        else:
            h = torch.tanh(base)
        return self.head(h)


class _FakeOutput:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _MockQwenRuntime:
    """CPU-only mock implementing the exact QwenRuntime interface used by StagedApexPipeline."""

    def __init__(self, *, vocab_size: int = 260, hidden: int = 24) -> None:
        torch.manual_seed(1234)
        self.model = _TinyLoRALM(vocab_size=vocab_size, hidden=hidden)
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.identity = {"model_id": "mock-cpu-qwen", "device": "cpu", "dtype": "torch.float32"}
        self._eos = 256
        self._pad = 257
        self._base_frozen = [p.detach().clone() for p in self.model.parameters()]
        self._has_adapter = False
        self._task_lookup: dict[str, ApexTask] = {}

    def register_tasks(self, tasks) -> None:
        for t in tasks:
            self._task_lookup[t.prompt] = t

    def encode_text(self, text: str) -> list[int]:
        raw = text.encode("utf-8")[:64]
        return [int(b) for b in raw] or [65, 66]

    def encode_prompt(self, prompt: str) -> list[int]:
        return self.encode_text(prompt)[-24:]

    def encode_completion(self, completion: str, *, eos: bool = True) -> list[int]:
        ids = [int(b) for b in completion.encode("utf-8")]
        if eos:
            ids.append(self._eos)
        return ids

    def forward(self, input_ids, attention_mask=None, **kwargs):
        tokens = torch.as_tensor(input_ids, dtype=torch.long, device=self.device)
        if tokens.ndim == 1:
            tokens = tokens.unsqueeze(0)
        return _FakeOutput(self.model(tokens))

    def teacher_forcing_batch(self, sequences, *, temperature: float = 1.0) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for prompt_ids, comp_ids in sequences:
            seq = list(prompt_ids) + list(comp_ids[:-1])
            logits = self.forward(seq).logits[0, len(prompt_ids) - 1 :] / float(temperature)
            targets = torch.tensor(comp_ids, dtype=torch.long, device=self.device)
            lp = logits.gather(-1, targets[:, None]).squeeze(-1) - logits.logsumexp(dim=-1)
            out.append(lp)
        return out

    @torch.no_grad()
    def generate(
        self,
        prompts,
        *,
        draws: int = 1,
        max_new_tokens: int = 10,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
        use_cache: bool = True,
    ) -> list[_FakeGeneration]:
        if isinstance(prompts, str):
            prompts = [prompts]
        results: list[_FakeGeneration] = []
        adapter_norm = 0.0
        if self.model.adapter_b is not None and self.model.adapter_active:
            adapter_norm = float(self.model.adapter_b.detach().abs().mean().item())
        for p_idx, prompt in enumerate(prompts):
            p_ids = self.encode_prompt(prompt)
            task = self._task_lookup.get(prompt)
            # Run a real forward so ForwardCallCounter captures generation forwards too.
            _ = self.forward(p_ids)
            for d_idx in range(draws):
                if task is not None:
                    # Deterministic mix of correct (Y+) and hard-negative (Y-) draws for realistic testing.
                    if temperature == 0.0:
                        emit_correct = ((p_idx + int(adapter_norm > 1e-4)) % 2 == 0)
                    else:
                        emit_correct = ((p_idx + d_idx + seed) % 2 == 0)
                    if emit_correct:
                        text = task.answer
                    elif task.answer_style == "int":
                        if d_idx % 3 == 0 and task.initial_hint and task.initial_hint != task.answer:
                            text = task.initial_hint
                        elif d_idx % 3 == 1:
                            text = str(int(task.answer) + 7)
                        else:
                            text = "answer is bad_fmt"
                    elif task.answer_style == "state":
                        text = "B" if task.answer != "B" else "A"
                    else:
                        text = "FALSE" if task.answer == "TRUE" else "TRUE"
                else:
                    text = "0"
                c_ids = self.encode_completion(text, eos=True)
                lps = [-0.4 - 0.1 * d_idx for _ in c_ids]
                results.append(
                    _FakeGeneration(
                        prompt_index=p_idx,
                        draw_index=d_idx,
                        prompt_ids=p_ids,
                        completion_ids=c_ids,
                        text=text,
                        stop_reason="eos",
                        model_logprobs=lps,
                        sampling_logprobs=lps,
                    )
                )
        return results

    def start_adapter(self, *, seed: int, rank: int = 4, alpha: float = 8.0):
        if self._has_adapter:
            raise RuntimeError("Adapter already mounted")
        g = torch.Generator(device="cpu").manual_seed(seed)
        h = self.model.proj.in_features
        a = torch.empty(rank, h, dtype=torch.float32)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=g)
        b = torch.zeros(h, rank, dtype=torch.float32)
        self.model.adapter_a = nn.Parameter(a)
        self.model.adapter_b = nn.Parameter(b)
        self.model.adapter_scale = float(alpha) / float(rank)
        self.model.adapter_active = True
        self._has_adapter = True
        return [self.model.adapter_a, self.model.adapter_b]

    @contextmanager
    def adapter_enabled(self, enabled: bool):
        prev = self.model.adapter_active
        self.model.adapter_active = bool(enabled)
        try:
            yield self
        finally:
            self.model.adapter_active = prev

    def restore_base(self) -> None:
        self.model.adapter_a = None
        self.model.adapter_b = None
        self.model.adapter_active = False
        self._has_adapter = False

    def assert_frozen(self) -> dict[str, object]:
        base_params = [self.model.emb.weight, self.model.proj.weight, self.model.head.weight]
        for cur, orig in zip(base_params, self._base_frozen, strict=True):
            if cur.requires_grad or cur.grad is not None or not torch.equal(cur, orig):
                raise RuntimeError("Frozen base parameter mutated")
        return {"native_versions_unchanged": True}

    def assert_pristine(self, *, deep: bool = False) -> dict[str, object]:
        self.assert_frozen()
        if self._has_adapter or self.model.adapter_a is not None or self.model.adapter_b is not None:
            raise RuntimeError("Runtime is not pristine (adapter still attached)")
        return {"pristine": True, "deep": deep}


class TestStagedApexPipeline(unittest.TestCase):
    """Comprehensive CPU stdlib unittest suite covering all 5 required acceptance checks."""

    def test_01_five_splits_zero_overlap_and_mix_ratio(self) -> None:
        """1. Verify 5-group splits have strictly 0 overlap and mixed stream honors anchor_ratio."""
        builder = MixedDatasetBuilder(anchor_ratio=0.20, quick=False)
        bundle = builder.build()

        self.assertTrue(bundle.overlap_audit["zero_overlap_verified"])
        self.assertTrue(all(v == 0 for v in bundle.overlap_audit["id_overlaps"].values()))
        self.assertTrue(all(v == 0 for v in bundle.overlap_audit["normalized_content_overlaps"].values()))

        # Domain C must appear ONLY in heldout_ood_test.
        self.assertTrue(all(t.domain in ("a", "b") for t in bundle.train_tasks))
        self.assertTrue(all(t.domain in ("a", "b") for t in bundle.val_tasks))
        self.assertTrue(all(t.domain in ("a", "b") for t in bundle.heldout_id_test))
        self.assertTrue(all(t.domain == "c" for t in bundle.heldout_ood_test))
        self.assertTrue(all(t.domain == "lm" for t in bundle.lm_anchor_train))
        self.assertTrue(all(t.domain == "lm" for t in bundle.lm_anchor_test))

        # Verify mixed stream anchor_ratio calibration.
        batches, stats = MixedDatasetBuilder.build_mixed_stream(
            bundle.train_tasks,
            bundle.lm_anchor_train,
            total_steps=40,
            batch_size=4,
            anchor_ratio=0.20,
            seed=0,
        )
        self.assertEqual(len(batches), 40)
        self.assertEqual(stats["total_slots"], 160)
        self.assertEqual(stats["lm_anchor_slots"], 32)
        self.assertAlmostEqual(float(stats["realized_anchor_ratio"]), 0.20, places=6)
        # Ensure every batch has at least 1 task item.
        for b in batches:
            self.assertGreaterEqual(sum(1 for item in b if item.kind == "task"), 1)

    def test_02_stage2_trajectory_filtering_and_budget_conservation(self) -> None:
        """2. Verify Stage 2 separates Y+/Y- cleanly and Stage 2+3+4 budgets sum exactly to total_budget."""
        for total_budget in (10, 20, 40, 60):
            alloc = allocate_stage_budgets(total_budget)
            self.assertEqual(
                alloc.stage2_steps + alloc.stage3_steps + alloc.stage4_steps,
                total_budget,
            )
            self.assertGreaterEqual(alloc.stage2_steps, 1)
            self.assertGreaterEqual(alloc.stage3_steps, 1)
            self.assertGreaterEqual(alloc.stage4_steps, 1)
        alloc40 = allocate_stage_budgets(40)
        self.assertEqual((alloc40.stage2_steps, alloc40.stage3_steps, alloc40.stage4_steps), (8, 26, 6))

        # Test Stage 2 mining separates Y+ and hard Y- (including initial_var_echo & format_error).
        bundle = MixedDatasetBuilder(anchor_ratio=0.20, quick=True).build()
        runtime = _MockQwenRuntime()
        runtime.register_tasks(bundle.train_tasks)
        miner = SingleModelTrajectoryMiner(draws=4, max_prompts=8)
        pool = miner.mine_trajectories(runtime, bundle.train_tasks, seed=0)

        self.assertGreater(len(pool.positives), 0)
        self.assertGreater(len(pool.hard_negatives), 0)
        self.assertTrue(all(t.correct and t.format_ok for t in pool.positives))
        self.assertTrue(all(not t.correct for t in pool.hard_negatives))
        self.assertGreater(len(pool.failure_breakdown), 0)

        # Verify group advantages & both CISPO and GRPO modes run cleanly on Stage 3.
        adv = compute_group_advantages([1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0], draws=4)
        self.assertAlmostEqual(adv[0], 1.0, places=4)
        self.assertAlmostEqual(adv[1], -1.0, places=4)
        self.assertEqual(adv[4:], [0.0, 0.0, 0.0, 0.0])

        for algo in ("cispo", "grpo"):
            params = runtime.start_adapter(seed=7, rank=4, alpha=8.0)
            try:
                rl = StandardRLBackbone(algo=algo, draws=4, prompts_per_rollout=2, updates_per_rollout=2)
                out = rl.run(runtime, params, bundle.train_tasks, steps=4, seed=0)
                self.assertEqual(out["steps_executed"], 4)
                self.assertEqual(out["algo"], algo)
                self.assertGreater(len(out["high_score_trajectories"]), 0)
            finally:
                runtime.restore_base()

    def test_03_stage4_micro_sft_degradation_triggers_bit_exact_rollback(self) -> None:
        """3. Verify Stage 4 triggers immediate 0.0 bit-exact rollback upon validation/LM degradation."""
        bundle = MixedDatasetBuilder(anchor_ratio=0.20, quick=True).build()
        runtime = _MockQwenRuntime()
        params = runtime.start_adapter(seed=99, rank=4, alpha=8.0)
        try:
            initial_snap = snapshot_parameters(params)
            # Synthesize a Stage 3 high-score trajectory for replay mixing.
            t0 = bundle.train_tasks[0]
            fake_replay = [
                HighScoreTrajectory(
                    task_id=t0.id,
                    domain=t0.domain,
                    prompt_ids=tuple(runtime.encode_prompt(t0.prompt)),
                    completion_ids=tuple(runtime.encode_completion(t0.answer)),
                    text=t0.answer,
                    mean_logprob=-0.2,
                )
            ]

            # Simulate worsening validation NLL and LM redline breach after baseline call 0!
            val_calls = {"n": 0}
            lm_calls = {"n": 0}

            def _degrading_val_nll() -> float:
                val_calls["n"] += 1
                if val_calls["n"] == 1:
                    return 1.20  # post_stage3 baseline
                return 1.85      # severe validation NLL degradation!

            def _breaching_lm_nll() -> float:
                lm_calls["n"] += 1
                if lm_calls["n"] == 1:
                    return 2.50  # baseline LM NLL
                return 2.75      # +0.25 > 0.08 redline!

            polisher = MicroSFTApexPolisher(
                MicroSFTConfig(
                    lr_ratio_to_standard=0.20,
                    max_budget_fraction=0.15,
                    replay_ratio=0.25,
                    anchor_ratio=0.20,
                    batch_size=4,
                    window_steps=1,
                    val_nll_tolerance=0.015,
                    max_lm_nll_drift=0.08,
                )
            )
            audit = polisher.run(
                runtime,
                params,
                train_tasks=bundle.train_tasks,
                stage3_replay=fake_replay,
                lm_anchors=bundle.lm_anchor_train,
                eval_val_nll=_degrading_val_nll,
                eval_guard_lm_nll=_breaching_lm_nll,
                steps=4,
                total_budget=40,
                standard_sft_lr=1.5e-3,
                seed=0,
            )

            self.assertTrue(audit["cosine_bo_reused"])
            self.assertGreaterEqual(int(audit["guard_rollbacks"]), 1)
            self.assertGreaterEqual(int(audit["lm_redline_breaches"]), 1)
            self.assertGreaterEqual(int(audit["val_degradation_breaches"]), 1)
            self.assertEqual(float(audit["max_rollback_weight_drift"]), 0.0)
            # Final adapter tensors must match pre-Stage-4 snapshot bit-for-bit!
            for p, snap in zip(params, initial_snap, strict=True):
                self.assertTrue(torch.equal(p.detach().cpu(), snap))
        finally:
            runtime.restore_base()

    def test_04_end_to_end_mini_six_arm_smoke(self) -> None:
        """4. End-to-end 6-arm matched-budget smoke benchmark on CPU mock runtime."""
        bundle = MixedDatasetBuilder(anchor_ratio=0.20, quick=True).build()
        runtime = _MockQwenRuntime()
        runtime.register_tasks(
            bundle.train_tasks + bundle.val_tasks + bundle.heldout_id_test + bundle.heldout_ood_test
        )

        cfg = PipelineConfig(
            total_budget=10,
            warmup_prompts=4,
            rl_prompts_per_rollout=2,
            rl_updates_per_rollout=2,
            sft_batch_size=4,
        )
        result = run_six_arm_benchmark_with_runtime(
            runtime,
            seeds=(0, 1),
            config=cfg,
            quick=True,
            verbose=False,
        )

        self.assertEqual(tuple(result["arm_names"]), ARM_NAMES)
        self.assertEqual(result["max_global_rollback_weight_drift"], 0.0)
        self.assertEqual(result["budget_allocation"], {"total_budget": 10, "stage2_steps": 2, "stage3_steps": 6, "stage4_steps": 2})

        # Verify all 5 trained arms stayed within exact matched budget <= 10 and arm0 executed 0 steps.
        for arm in ARM_NAMES:
            runs = result["per_arm_seed_runs"][arm]
            self.assertEqual(len(runs), 2)
            for run in runs:
                if arm == "arm0_frozen":
                    self.assertEqual(run["steps_executed"], 0)
                    self.assertEqual(run["grad_forward_calls"], 0)
                else:
                    self.assertLessEqual(run["steps_executed"], 10)
                    self.assertGreater(run["grad_forward_calls"], 0)
                self.assertEqual(run["max_rollback_weight_drift"], 0.0)

        # Verify Arm 5 contains Stage 2->3->4 trajectory and stage4_apex_delta.
        arm5_run0 = result["per_arm_seed_runs"]["arm5_staged_apex_ours"][0]
        self.assertIn("post_stage2", arm5_run0["stage_trajectory"])
        self.assertIn("post_stage3", arm5_run0["stage_trajectory"])
        self.assertIn("post_stage4", arm5_run0["stage_trajectory"])
        self.assertIn("stage4_apex_delta", arm5_run0)
        self.assertIn("pairwise_vs_arm5", result["litmus_verdicts"])
        self.assertEqual(len(result["litmus_verdicts"]["pairwise_vs_arm5"]), 4)
        self.assertIn("stage4_micro_sft_apex_verdict", result["litmus_verdicts"])
        runtime.assert_pristine(deep=True)

    def test_05_repository_invariants_23_sealed_jsons_and_isolation(self) -> None:
        """5. Verify all 23 sealed JSON hashes (incl. #29), 77 locked sources, 4 LM docs, and zero tracked edits."""
        sealed = verify_sealed_23_runs(root=ROOT)
        self.assertEqual(len(sealed), 23)
        self.assertEqual(set(sealed.keys()), set(SEALED_23_RUNS.keys()))
        self.assertIn("runs/cosine_bo_scheduler/results.json", sealed)

        baseline = capture_integrity_baseline(root=ROOT)
        self.assertEqual(len(baseline["sealed_23_runs"]), 23)
        self.assertEqual(len(baseline["locked_77_sources"]), 77)
        self.assertEqual(len(baseline["fixed_4_corpus_docs"]), 4)
        checks = assert_integrity_unchanged(baseline, root=ROOT)
        self.assertTrue(all(checks.values()))

        # Confirm zero git-tracked files were modified by Item #31
        # (explicitly ignoring pre-existing authorized BLUEPRINT.md edits and parallel #30 ticket_tracer_distill).
        proc = subprocess.run(
            ["git", "diff", "--name-only"],
            cwd=str(ROOT),
            check=True,
            capture_output=True,
            text=True,
        )
        modified = [
            line.strip()
            for line in proc.stdout.splitlines()
            if line.strip()
            and line.strip() != "BLUEPRINT.md"
            and "ticket_tracer_distill" not in line
        ]
        self.assertEqual(modified, [], f"Unexpected modifications to tracked repository files: {modified}")


if __name__ == "__main__":
    unittest.main()
