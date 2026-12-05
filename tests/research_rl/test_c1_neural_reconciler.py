"""Stdlib unittest suite for Item #46 (c1_neural_reconciler).

Verifies:
  1. Method 6 & Method 7 strictly enforce `real_old_replay_bytes == 0` and structurally never
     accept `cal_A / cal_B / train_A / train_B` or real dataset splits.
  2. Method 6 analytical folding numerical equivalence (`max_abs_err < 1e-5`) and
     `extra_inference_params == 0` (plus general affine `use_bias=True` folding check).
  3. Method 7 zero-initialization exact zero output shift (`0.0`), parameter count `< 40,000`
     at Qwen3.5-0.8B `D = 1024, rank = 16`, hijacking reduction, and LM zero-shift regularization.
  4. Method 1 (`linear_probe_64cal`), Method 2 (`twin_merging_neurips24` SVD compression,
     QR-SVD exact equivalence, dynamic router, exclusive wrapper), and Method 4 (`tlc_fold_stage1_only`).
  5. Full CPU mock 8-method end-to-end pipeline (`run_single_seed` + `aggregate_across_seeds`).
  6. Concurrent-safe repository integrity guards (`git diff --name-only == []`, protected
     `runs/c1_advisor_baselines/results.json`, `0o644` atomic publish, zero hardcoded `runs/` count).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import inspect
import json
import os
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from research_rl.blackbox_tlc_nsr.qwen_experts import LoRAFactors, materialize_delta
from research_rl.c1_advisor_baselines.datasets_400 import UNIFIED_LABELS, build_dataset_400
from research_rl.c1_neural_reconciler.benchmark import (
    METHOD_ORDER,
    ReconcilerBenchmarkConfig,
    aggregate_across_seeds,
    run_single_seed,
)
from research_rl.c1_neural_reconciler.datafree_synth import (
    DataFreeCorpus,
    audit_synthetic_zero_overlap,
    build_datafree_corpus,
)
from research_rl.c1_neural_reconciler.guards import (
    OFFICIAL_RESULTS_PATH,
    PROTECTED_PRIOR_C1_ARTIFACT,
    ProtocolError,
    ROOT,
    SEALED_31_RUNS,
    assert_integrity_unchanged,
    capture_integrity_baseline,
    publish_results_json,
    validate_output_path,
)
from research_rl.c1_neural_reconciler.methods import (
    DataFreeResidualMLPReconciler,
    FoldableLinearReconciler,
    TwinExclusiveLoRALinear,
    build_twin_merging_system,
    compress_exclusive_svd,
    fit_datafree_linear_foldable,
    fit_datafree_residual_mlp,
    fit_linear_probe_64cal,
)


def _make_synthetic_corpus(
    *,
    hidden_dim: int = 64,
    n_a: int = 32,
    n_b: int = 32,
    n_ab: int = 32,
    n_lm: int = 64,
    real_old_replay_bytes: int = 0,
    seed: int = 7,
) -> tuple[DataFreeCorpus, Tensor]:
    """Construct a clean synthetic DataFreeCorpus with strong Domain-B readout hijacking."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Orthogonal class prototypes in first 16 dims, LM signal in remaining dims
    w_ro = torch.randn(16, hidden_dim, generator=gen) * 0.05
    for c in range(16):
        w_ro[c, c] = 1.0
    # Induce severe Domain-B hijacking (2.5x scale on B rows + bias direction in dim 16)
    w_ro[8:] *= 2.5
    w_ro[8:, 16] = 1.8

    def _make_group(count: int, part: int) -> tuple[Tensor, Tensor]:
        h = torch.randn(count, hidden_dim, generator=gen) * 0.12
        q = torch.full((count, 16), 1e-3 / 8.0, dtype=torch.float32)
        for i in range(count):
            cls = (i % 8) + (0 if part == 0 else 8)
            h[i, cls] += 2.2
            h[i, 16] += 1.5  # triggers Domain-B hijacking!
            q[i, cls] = 1.0 - 1e-3
        return h, q

    h_a, q_a = _make_group(n_a, 0)
    h_b, q_b = _make_group(n_b, 1)
    h_ab_a, q_ab_a = _make_group(n_ab // 2, 0)
    h_ab_b, q_ab_b = _make_group(n_ab - n_ab // 2, 1)
    # Add distractor domain energy on AB
    h_ab_a[:, 8:16] += 0.9
    h_ab_b[:, :8] += 0.9
    h_ab = torch.cat([h_ab_a, h_ab_b], dim=0)
    q_ab = torch.cat([q_ab_a, q_ab_b], dim=0)
    ab_domains = ["A"] * (n_ab // 2) + ["B"] * (n_ab - n_ab // 2)

    h_lm = torch.zeros(n_lm, hidden_dim)
    h_lm[:, 17:] = torch.randn(n_lm, hidden_dim - 17, generator=gen) * 0.6

    corpus = DataFreeCorpus(
        syn_a_prompts=[f"syn-a-{i}" for i in range(n_a)],
        syn_b_prompts=[f"syn-b-{i}" for i in range(n_b)],
        syn_ab_prompts=[f"syn-ab-{i}" for i in range(n_ab)],
        syn_ab_target_domains=ab_domains,
        syn_lm_passages=[f"syn-lm-{i}" for i in range(8)],
        h_merged_a=h_a,
        h_merged_b=h_b,
        h_merged_ab=h_ab,
        h_merged_lm=h_lm,
        q_teacher_a=q_a,
        q_teacher_b=q_b,
        q_teacher_ab=q_ab,
        real_old_replay_bytes=real_old_replay_bytes,
        audit={"real_old_replay_bytes": real_old_replay_bytes},
    )
    return corpus, w_ro


class _TinyLoRAAdapter(nn.Module):
    def __init__(self, dense: nn.Linear, rank: int, alpha: float, seed: int) -> None:
        super().__init__()
        self.dense = dense
        self.scale = alpha / rank
        gen = torch.Generator(device="cpu").manual_seed(seed)
        a = torch.randn(rank, dense.in_features, generator=gen) * 0.05
        b = torch.zeros(dense.out_features, rank)
        self.a = nn.Parameter(a)
        self.b = nn.Parameter(b)

    def forward(self, x: Tensor) -> Tensor:
        return self.dense(x) + F.linear(F.linear(x.float(), self.a), self.b) * self.scale


class _TinyTokenizer:
    def __init__(self) -> None:
        self.pad_token_id = 0
        self.eos_token_id = 1
        # Reserve token ids 2..17 for UNIFIED_LABELS ('0'..'7', 'A'..'H')
        self._label_map = {lbl: 2 + i for i, lbl in enumerate(UNIFIED_LABELS)}
        self._vocab_size = 128

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._label_map:
            return [self._label_map[text]]
        # Deterministic lightweight token encoding preserving domain & channel/zone cues
        tokens = [18 + (sum(ord(ch) for ch in tok) % (self._vocab_size - 18)) for tok in text.split()[:28]]
        return tokens if tokens else [19]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(f"tok{i}" for i in ids)


class _TinyBackbone(nn.Module):
    def __init__(self, vocab_size: int = 128, hidden_dim: int = 32, inter_dim: int = 48) -> None:
        super().__init__()
        torch.manual_seed(123)
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "mlp": nn.ModuleDict(
                            {
                                "gate_proj": nn.Linear(hidden_dim, inter_dim, bias=False),
                                "up_proj": nn.Linear(hidden_dim, inter_dim, bias=False),
                                "down_proj": nn.Linear(inter_dim, hidden_dim, bias=False),
                            }
                        )
                    }
                )
            ]
        )
        # Allow attribute access layer.mlp.gate_proj etc.
        mlp_mod = nn.Module()
        mlp_mod.gate_proj = self.layers[0]["mlp"]["gate_proj"]
        mlp_mod.up_proj = self.layers[0]["mlp"]["up_proj"]
        mlp_mod.down_proj = self.layers[0]["mlp"]["down_proj"]
        layer_mod = nn.Module()
        layer_mod.mlp = mlp_mod
        self.layers = nn.ModuleList([layer_mod])
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None = None, use_cache: bool = False, **_kw):
        x = self.embed(input_ids)
        # Simple causal prefix mean so last token aggregates full prompt signal
        bsz, seqlen, dim = x.shape
        csum = x.cumsum(dim=1)
        denom = torch.arange(1, seqlen + 1, device=x.device, dtype=x.dtype).view(1, seqlen, 1)
        h = csum / denom
        mlp = self.layers[0].mlp
        h = h + mlp.down_proj(F.silu(mlp.gate_proj(h)) * mlp.up_proj(h)) * 0.25
        h = self.norm(h)
        return SimpleNamespace(last_hidden_state=h)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 128, hidden_dim: int = 32) -> None:
        super().__init__()
        self.model = _TinyBackbone(vocab_size=vocab_size, hidden_dim=hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
        self.generation_config = SimpleNamespace(eos_token_id=1)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        use_cache: bool = False,
        past_key_values=None,
        logits_to_keep: int | None = None,
    ):
        h = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
        if logits_to_keep == 1:
            logits = self.lm_head(h[:, -1:, :])
        else:
            logits = self.lm_head(h)
        return SimpleNamespace(logits=logits, past_key_values=None)


class _MockQwenRuntime:
    """Tiny CPU mock of QwenRuntime for end-to-end 8-method verification without MPS."""

    def __init__(self, hidden_dim: int = 32) -> None:
        self.model = _TinyCausalLM(vocab_size=128, hidden_dim=hidden_dim)
        self.model.eval().requires_grad_(False)
        self.tokenizer = _TinyTokenizer()
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self._dense: dict[str, nn.Linear] = {}
        self._parents: dict[str, tuple[nn.Module, str]] = {}
        mlp = self.model.model.layers[0].mlp
        for group in ("gate_proj", "up_proj", "down_proj"):
            name = f"model.layers.0.mlp.{group}.weight"
            self._dense[name] = getattr(mlp, group)
            self._parents[name] = (mlp, group)
        self.target_names = tuple(self._dense.keys())
        self._base = {k: v.weight.detach().clone() for k, v in self._dense.items()}
        self._adapters: dict[str, _TinyLoRAAdapter] = {}
        self._at_base = True

    def encode_text(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def encode_prompt(self, prompt: str) -> list[int]:
        return self.tokenizer.encode(prompt, add_special_tokens=False)

    def assert_frozen(self) -> None:
        for dense in self._dense.values():
            if dense.weight.requires_grad:
                raise RuntimeError("Base weight must remain frozen")

    def assert_pristine(self, *, deep: bool = False) -> None:
        self.assert_frozen()
        if self._adapters or not self._at_base:
            raise RuntimeError("Mock runtime is not pristine")
        for k, dense in self._dense.items():
            if not torch.equal(dense.weight, self._base[k]):
                raise RuntimeError(f"Base weight drifted at {k}")

    def start_adapter(self, *, seed: int, rank: int = 4, alpha: float = 8.0) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for idx, (name, dense) in enumerate(self._dense.items()):
            ad = _TinyLoRAAdapter(dense, rank=rank, alpha=alpha, seed=seed + idx)
            parent, group = self._parents[name]
            setattr(parent, group, ad)
            self._adapters[name] = ad
            params.extend([ad.a, ad.b])
        return params

    def export_factors(self) -> dict[str, LoRAFactors]:
        return {
            name: LoRAFactors(ad.a.detach().clone(), ad.b.detach().clone(), ad.scale)
            for name, ad in self._adapters.items()
        }

    @torch.no_grad()
    def restore_base(self) -> None:
        for name in list(self._adapters.keys()):
            parent, group = self._parents[name]
            setattr(parent, group, self._dense[name])
        self._adapters.clear()
        for name, dense in self._dense.items():
            dense.weight.copy_(self._base[name])
        self._at_base = True

    @contextmanager
    def use_delta(self, deltas: dict[str, Tensor]):
        self._at_base = False
        with torch.no_grad():
            for name, dense in self._dense.items():
                dense.weight.copy_(self._base[name] + deltas[name].to(dense.weight.dtype))
        try:
            yield self
        finally:
            self.restore_base()


class TestDataFreeMethodsAndInvariants(unittest.TestCase):
    def test_method6_and_method7_structurally_zero_real_replay(self) -> None:
        # Signature audit: build_datafree_corpus, fit_datafree_linear_foldable, fit_datafree_residual_mlp
        # must NEVER accept cal_A, cal_B, train_A, train_B, splits, or lm_test.
        forbidden = {"splits", "cal_a", "cal_b", "train_a", "train_b", "test_a", "test_b", "test_ab", "lm_test"}
        for fn in (build_datafree_corpus, fit_datafree_linear_foldable, fit_datafree_residual_mlp):
            params = {p.lower() for p in inspect.signature(fn).parameters}
            self.assertEqual(params & forbidden, set(), f"{fn.__name__} must not accept real dataset parameters")

        # Non-zero real_old_replay_bytes must be rejected immediately
        bad_corpus, w_ro = _make_synthetic_corpus(real_old_replay_bytes=128)
        with self.assertRaises(ValueError):
            fit_datafree_linear_foldable(w_ro, bad_corpus, steps=5)
        with self.assertRaises(ValueError):
            fit_datafree_residual_mlp(w_ro, bad_corpus, steps=5)

    def test_method6_linear_folding_numerical_equivalence_and_zero_extra_params(self) -> None:
        corpus, w_ro = _make_synthetic_corpus(hidden_dim=64, seed=11)
        # Before reconciliation: severe hijacking on syn_A
        hij_before = float((F.linear(corpus.h_merged_a, w_ro).argmax(dim=-1) >= 8).float().mean().item())
        self.assertGreater(hij_before, 0.7)

        w_folded, reconciler, audit = fit_datafree_linear_foldable(
            w_ro, corpus, steps=120, lr=5e-3, anchor_reg=0.2, lm_id_reg=2.0, seed=0
        )
        self.assertEqual(audit["real_old_replay_bytes"], 0)
        self.assertEqual(audit["extra_inference_params"], 0)
        self.assertLess(audit["fold_max_abs_err_fp32"], 1e-5)
        self.assertLess(audit["fold_max_abs_err_fp64"], 1e-10)
        self.assertTrue(audit["equivalence_lt_1e5"])
        self.assertLess(audit["syn_ce_after"], audit["syn_ce_before"])
        self.assertLess(audit["syn_a_hijack_after"], 0.05)

        # Also verify explicit pre-fold vs post-fold on fresh probe vectors
        probe = torch.randn(32, 64)
        z_unfolded = F.linear(reconciler(probe), w_ro)
        z_folded = F.linear(probe, w_folded)
        self.assertLess(float((z_unfolded - z_folded).abs().max().item()), 1e-5)

        # Also test general affine `use_bias=True` folding equivalence
        affine = FoldableLinearReconciler(hidden_dim=32, use_bias=True)
        with torch.no_grad():
            affine.delta_m.copy_(torch.randn(32, 32) * 0.05)
            affine.bias.copy_(torch.randn(32) * 0.2)
        w_small = torch.randn(16, 32)
        b_small = torch.randn(16)
        p_small = torch.randn(20, 32)
        wf, bf, aff_audit = affine.fold_into_readout(w_small, b_small, probe_hidden=p_small)
        self.assertIsNotNone(bf)
        self.assertLess(aff_audit["fold_max_abs_err_fp32"], 1e-5)
        self.assertEqual(wf.shape, w_small.shape)

    def test_method7_residual_mlp_zero_init_param_budget_and_lm_guard(self) -> None:
        # Check exact Qwen3.5-0.8B parameter budget (D=1024, rank=16 -> 35,857 < 40,000)
        qwen_rec = DataFreeResidualMLPReconciler(hidden_dim=1024, rank=16, seed=0)
        self.assertEqual(qwen_rec.parameter_count, 35857)
        self.assertLess(qwen_rec.parameter_count, 40000)
        self.assertEqual(float(qwen_rec.alpha.item()), 0.0)

        # Exact zero initial perturbation on arbitrary inputs
        x_qwen = torch.randn(16, 1024)
        y_qwen = qwen_rec(x_qwen)
        self.assertTrue(torch.equal(y_qwen, x_qwen))
        self.assertEqual(float((y_qwen - x_qwen).abs().max().item()), 0.0)

        # Train on synthetic hijacked corpus & verify hijacking crushed + LM shift tiny
        corpus, w_ro = _make_synthetic_corpus(hidden_dim=64, seed=13)
        rec, audit = fit_datafree_residual_mlp(
            w_ro, corpus, rank=16, steps=180, lr_mlp=5e-3, lr_alpha=5e-2, lm_zero_reg=10.0, seed=0
        )
        self.assertEqual(audit["real_old_replay_bytes"], 0)
        self.assertEqual(audit["init_output_shift_max_abs"], 0.0)
        self.assertEqual(audit["extra_inference_params"], rec.parameter_count)
        self.assertNotEqual(audit["final_alpha"], 0.0)
        self.assertLess(audit["syn_ce_after"], audit["syn_ce_before"])
        self.assertLess(audit["syn_a_hijack_after"], 0.05)
        self.assertLess(audit["syn_lm_relative_hidden_shift"], 0.15)


class TestFairnessBaselinesAndTwinMerging(unittest.TestCase):
    def test_method1_linear_probe_64cal(self) -> None:
        corpus, w_ro = _make_synthetic_corpus(hidden_dim=64, n_a=32, n_b=32, seed=21)
        h = torch.cat([corpus.h_merged_a, corpus.h_merged_b], dim=0)
        y = torch.cat([corpus.q_teacher_a.argmax(dim=-1), corpus.q_teacher_b.argmax(dim=-1)], dim=0)
        w_out, audit = fit_linear_probe_64cal(w_ro, h, y, steps=80, lr=1e-2)
        self.assertEqual(w_out.shape, w_ro.shape)
        self.assertEqual(audit["extra_inference_params"], 0)
        self.assertEqual(audit["cal_rows"], 64)
        self.assertLess(audit["nll_after"], audit["nll_before"])
        self.assertGreater(audit["acc_after"], 0.95)
        self.assertLess(audit["cal_hijack_after"], 0.05)

    def test_method2_twin_merging_svd_and_dynamic_routing(self) -> None:
        torch.manual_seed(5)
        # Verify QR-SVD matches full dense SVD exactly on low-rank LoRA differences
        fa = LoRAFactors(torch.randn(4, 32), torch.randn(48, 4), 2.0)
        fb = LoRAFactors(torch.randn(4, 32), torch.randn(48, 4), 2.0)
        da = materialize_delta({"w": fa})["w"]
        db = materialize_delta({"w": fb})["w"]
        excl = 0.5 * (da - db)

        comp_dense = compress_exclusive_svd(excl, rank=4)
        comp_fast = compress_exclusive_svd(excl, rank=4, lora_a=fa, lora_b=fb, sign_b=-1.0)
        recon_dense = comp_dense.b @ comp_dense.a
        recon_fast = comp_fast.b @ comp_fast.a
        self.assertTrue(torch.allclose(recon_dense, recon_fast, atol=1e-4))
        self.assertAlmostEqual(comp_dense.retained_energy, comp_fast.retained_energy, places=4)

        # Build full Twin-Merging system and verify routing & exclusive wrapper
        ro_a = torch.randn(16, 32)
        ro_b = torch.randn(16, 32)
        h_cal_a = torch.randn(32, 32) * 0.1
        h_cal_a[:, :16] += 1.5
        h_cal_b = torch.randn(32, 32) * 0.1
        h_cal_b[:, 16:] += 1.5
        cal_h = torch.cat([h_cal_a, h_cal_b], dim=0)
        cal_dom = torch.tensor([0] * 32 + [1] * 32, dtype=torch.long)

        art = build_twin_merging_system(
            {"w": da},
            {"w": db},
            ro_a,
            ro_b,
            cal_h,
            cal_dom,
            lora_factors_a={"w": fa},
            lora_factors_b={"w": fb},
            svd_rank=4,
            seed=0,
        )
        self.assertGreater(art.audit["router_cal_acc"], 0.95)
        self.assertGreater(art.extra_inference_params, 0)

        # Exclusive wrapper with (w_a=1, w_b=0) reconstructs shared + excl_a
        dense = nn.Linear(32, 48, bias=False)
        wrap = TwinExclusiveLoRALinear(dense, art.excl_a_factors["w"], art.excl_b_factors["w"])
        x = torch.randn(4, 3, 32)
        wrap.set_weights(torch.ones(4), torch.zeros(4))
        out = wrap(x)
        expected = dense(x) + F.linear(F.linear(x, art.excl_a_factors["w"].a), art.excl_a_factors["w"].b)
        self.assertTrue(torch.allclose(out, expected, atol=1e-5))


class TestEndToEndCPUMock(unittest.TestCase):
    def test_all_8_methods_cpu_mock_end_to_end(self) -> None:
        splits, lm_test, audit = build_dataset_400(
            seed=2026042,
            train_a_n=16,
            cal_a_n=16,
            test_a_n=16,
            train_b_n=16,
            cal_b_n=16,
            test_b_n=16,
            test_ab_n=16,
            lm_test_n=8,
        )
        runtime = _MockQwenRuntime(hidden_dim=32)
        task_token_ids = [runtime.tokenizer.encode(lbl)[0] for lbl in UNIFIED_LABELS]
        base_readout = runtime.model.lm_head.weight[task_token_ids].detach().clone()
        encoded_splits = {name: [runtime.encode_prompt(ex.prompt) for ex in exs] for name, exs in splits.items()}
        encoded_lm = [runtime.encode_text(p.text) for p in lm_test]

        def _extract_mock(enc_list: list[list[int]]) -> Tensor:
            max_l = max(len(s) for s in enc_list)
            rows = [s + [0] * (max_l - len(s)) for s in enc_list]
            masks = [[1] * len(s) + [0] * (max_l - len(s)) for s in enc_list]
            last = [len(s) - 1 for s in enc_list]
            h = runtime.model.model(torch.tensor(rows), torch.tensor(masks)).last_hidden_state
            return h[torch.arange(len(enc_list)), torch.tensor(last)].detach().clone()

        frozen_hidden_splits = {name: _extract_mock(enc) for name, enc in encoded_splits.items()}
        frozen_lm_hidden = _extract_mock(encoded_lm)

        cfg = ReconcilerBenchmarkConfig(
            quick=True,
            seeds=(0,),
            top_blocks=1,
            lora_rank=2,
            lora_alpha=4.0,
            expert_steps=4,
            expert_batch_size=8,
            expert_readout_polish_steps=5,
            eval_batch_size=16,
            lm_batch_size=8,
            bic_steps=20,
            probe_steps=15,
            twin_svd_rank=2,
            fold_pop_size=3,
            fold_generations=1,
            fold_nsr_steps=10,
            syn_a_n=8,
            syn_b_n=8,
            syn_ab_n=8,
            syn_lm_n=4,
            syn_max_new_tokens=6,
            df_linear_steps=20,
            df_mlp_rank=8,
            df_mlp_steps=20,
            n_bootstrap=200,
        )

        run = run_single_seed(
            runtime,
            seed=0,
            splits=splits,
            lm_test=lm_test,
            encoded_splits=encoded_splits,
            frozen_hidden_splits=frozen_hidden_splits,
            frozen_lm_hidden=frozen_lm_hidden,
            base_readout=base_readout,
            task_token_ids=task_token_ids,
            base_lm_nll=4.8,
            cal_a_bytes=int(audit["cal_A_utf8_bytes"]),
            cal_b_bytes=int(audit["cal_B_utf8_bytes"]),
            cfg=cfg,
        )
        runtime.assert_pristine()
        self.assertEqual(set(run["methods"].keys()), set(METHOD_ORDER))
        self.assertTrue(run["synthetic_zero_overlap_audit"]["zero_overlap_verified"])
        self.assertEqual(run["synthetic_zero_overlap_audit"]["real_old_replay_bytes"], 0)

        # Verify zero-replay and param invariants across methods
        for zero_rep_m in (
            "method3_tlc_assemble_sparc",
            "method6_datafree_linear_foldable",
            "method7_datafree_residual_mlp",
        ):
            self.assertEqual(run["methods"][zero_rep_m]["real_old_replay_bytes"], 0)
            self.assertEqual(run["methods"][zero_rep_m]["replay_bytes"], 0)
        for zero_param_m in (
            "method1_linear_probe_64cal",
            "method4_tlc_fold_stage1_only",
            "method5_tlc_fold_stage2_full",
            "method6_datafree_linear_foldable",
        ):
            self.assertEqual(run["methods"][zero_param_m]["extra_inference_params"], 0)

        self.assertFalse(run["methods"]["method4_tlc_fold_stage1_only"]["diagnostics"]["stage2_nsr_applied"])
        self.assertTrue(run["methods"]["method5_tlc_fold_stage2_full"]["diagnostics"]["stage2_nsr_applied"])
        self.assertTrue(run["methods"]["method6_datafree_linear_foldable"]["diagnostics"]["equivalence_lt_1e5"])
        self.assertEqual(run["methods"]["method7_datafree_residual_mlp"]["diagnostics"]["init_output_shift_max_abs"], 0.0)

        # Aggregation & paired McNemar/Bootstrap CI schema check
        summaries, pairs = aggregate_across_seeds([run], n_bootstrap=200)
        self.assertEqual(set(summaries.keys()), set(METHOD_ORDER))
        self.assertIn("method6_datafree_linear_foldable_vs_all", pairs)
        self.assertIn("method7_datafree_residual_mlp_vs_all", pairs)
        self.assertIn("tlc_fold_fairness_ablation", pairs)
        self.assertIn(
            "method5_tlc_fold_stage2_full__vs__method1_linear_probe_64cal",
            pairs["tlc_fold_fairness_ablation"],
        )


class TestConcurrencySafeGuards(unittest.TestCase):
    def test_guards_git_clean_and_atomic_publish(self) -> None:
        baseline = capture_integrity_baseline(root=ROOT)
        report = assert_integrity_unchanged(baseline, root=ROOT)
        self.assertTrue(report["git_diff_empty"])
        self.assertEqual(report["git_diff_tracked_files"], [])
        self.assertTrue(report["sealed_31_runs"])
        self.assertFalse(report["runs_total_count_hardcoded"])

        # Prior Item #43 artifact & sealed runs must be protected
        with self.assertRaises(ProtocolError):
            validate_output_path(ROOT / PROTECTED_PRIOR_C1_ARTIFACT, formal=True, root=ROOT)
        with self.assertRaises(ProtocolError):
            validate_output_path(ROOT / next(iter(SEALED_31_RUNS)), formal=True, root=ROOT)
        with self.assertRaises(ProtocolError):
            validate_output_path(ROOT / OFFICIAL_RESULTS_PATH, formal=False, root=ROOT)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "smoke46.json"
            dest = publish_results_json(out_file, {"item": 46}, formal=False, baseline=baseline, root=ROOT)
            self.assertTrue(dest.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(dest).st_mode), 0o644)
            self.assertEqual(json.loads(dest.read_text(encoding="utf-8")), {"item": 46})


if __name__ == "__main__":
    unittest.main()
