"""Stdlib unittest suite for the 6-paper OPD + RL fusion package (`research_rl.opd_rl_fusion`)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from research_rl.cosine_bo_scheduler import CosineWarmupOnlineBOScheduler
from research_rl.opd_rl_fusion import (
    ARM_NAMES_7,
    ARM_NAMES_9,
    ActGRAProjector,
    DynamicPhaseGate,
    ForkPointCausalWeighter,
    FusedTrainerConfig,
    ProtocolError,
    RSTGCISPOConfig,
    RSTGCISPOTrainer,
    SoftPromptExpert,
    StagedLitmusConfig,
    StagedOPDCache,
    TokenizerAlignmentError,
    analytic_tail_bucket_reverse_kl_loss,
    attach_actgra_hooks,
    audit_rlvr_reward_log,
    audit_teacher_student_alignment,
    biased_renorm_topk_reverse_kl_loss,
    bootstrap_ci_95,
    build_fused_dataset,
    build_shifted_response_mask,
    classify_rollout_groups,
    compose_soft_prompts,
    distill_soft_prompt_expert,
    estimate_bytes_per_million_tokens,
    exact_full_vocab_reverse_kl_loss,
    forward_kl_topk_tail_loss,
    hybrid_opd_tail_bucket_loss,
    paired_bootstrap_diff_ci_95,
    paired_mcnemar_test,
    run_fused_7arm_benchmark,
    run_three_arm_staged_litmus,
    sample_sparse_logit_proposal,
    sparse_logit_sampling_acl25_loss,
    tt_opd_unbiased_reverse_kl_loss,
    validate_output_path,
    verify_distinct_adapter_gradient_parity,
    verify_fused_answer,
    verify_repo_isolation,
    verify_shift_and_mask_alignment,
    verify_tt_opd_gradient_parity,
    wilson_ci_95,
)


class _ToyTokenizer:
    """Minimal deterministic byte/word tokenizer for CPU mock tests & alignment audits."""

    def __init__(
        self,
        *,
        vocab_size: int = 96,
        eos_token_id: int = 1,
        pad_token_id: int = 0,
        bos_token_id: int = 2,
        think_id: int = 3,
        end_think_id: int = 4,
        chat_template: str | None = "USER:{content}\nASSISTANT:",
        offset: int = 0,
    ) -> None:
        self._vocab_size = vocab_size
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.chat_template = chat_template
        self._offset = offset
        self._special = {"<think>": think_id, "</think>": end_think_id}

    def __len__(self) -> int:
        return self._vocab_size

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self._special.get(token)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._special:
            return [self._special[text]]
        base = self._vocab_size - 8
        ids = [5 + ((ord(ch) + self._offset) % max(base, 1)) for ch in text]
        return ids if ids else [self.eos_token_id]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        chars: list[str] = []
        for idx in ids:
            if skip_special_tokens and idx in (self.pad_token_id, self.eos_token_id, self.bos_token_id):
                continue
            chars.append(chr(32 + (idx % 90)))
        return "".join(chars)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = True,
        add_generation_prompt: bool = True,
    ) -> list[int] | str:
        content = messages[0]["content"]
        rendered = (self.chat_template or "{content}").format(content=content)
        return self.encode(rendered) if tokenize else rendered


class _ToyCausalLM(nn.Module):
    """Tiny causal Transformer-like LM supporting both `input_ids` and `inputs_embeds`."""

    def __init__(self, vocab_size: int = 96, hidden_size: int = 24, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            assert input_ids is not None
            h = self.embed(input_ids)
        else:
            h = inputs_embeds
        # Causal rolling context via cumulative average (strictly causal, depends on prefix tokens!).
        seq_len = h.shape[1]
        weights = torch.tril(torch.ones((seq_len, seq_len), device=h.device, dtype=h.dtype))
        weights = weights / weights.sum(dim=-1, keepdim=True)
        ctx = torch.matmul(weights, h)
        h = self.norm(h + torch.tanh(self.proj(ctx)))
        return self.lm_head(h)


class TestTTOPDMathAndCache(unittest.TestCase):
    def test_tt_opd_exact_expectation_matches_full_vocab_reverse_kl_to_machine_precision(self) -> None:
        """Exact sum_{y=0}^{V-1} p_s(y) * grad(L_TT_OPD(y)) == grad(D_KL(p_s || p_t)) identically."""
        torch.manual_seed(7)
        vocab = 24
        k = 5
        teacher_logits = torch.randn(1, 2, vocab) * 1.4
        student_base = torch.randn(1, 2, vocab) * 0.9

        z_exact = student_base.clone().requires_grad_(True)
        loss_exact = exact_full_vocab_reverse_kl_loss(z_exact, teacher_logits)
        grad_exact = torch.autograd.grad(loss_exact, z_exact)[0]

        log_p_t = F.log_softmax(teacher_logits, dim=-1)
        topk_t_lp, topk_ids = torch.topk(log_p_t, k=k, dim=-1)
        p_s = F.softmax(student_base, dim=-1)

        # Exact expectation over all V outcomes for position (0, 0) and (0, 1) independently.
        expected_grad = torch.zeros_like(grad_exact)
        expected_loss = 0.0
        for pos in range(2):
            mask = torch.zeros((1, 2), dtype=torch.bool)
            mask[0, pos] = True
            for v in range(vocab):
                sampled_ids = torch.full((1, 2), v, dtype=torch.long)
                sampled_t_lp = log_p_t.gather(-1, sampled_ids.unsqueeze(-1)).squeeze(-1)
                z = student_base.clone().requires_grad_(True)
                # Divide by 2 to match mean reduction over the 2 positions.
                loss_v = tt_opd_unbiased_reverse_kl_loss(
                    z, sampled_ids, topk_ids, topk_t_lp, sampled_t_lp, mask=mask
                ) / 2.0
                g_v = torch.autograd.grad(loss_v, z)[0]
                prob_v = float(p_s[0, pos, v].item())
                expected_grad += prob_v * g_v
                expected_loss += prob_v * float(loss_v.item())

        self.assertAlmostEqual(expected_loss, float(loss_exact.item()), places=5)
        self.assertLess(float((expected_grad - grad_exact).abs().max().item()), 1e-5)

    def test_tt_opd_monte_carlo_unbiasedness_beats_biased_renorm_topk(self) -> None:
        """Monte Carlo expected TT-OPD gradient strictly beats biased renormalized top-k."""
        torch.manual_seed(42)
        batch, seq_len, vocab, k = 2, 4, 128, 8
        teacher_logits = torch.randn(batch, seq_len, vocab) * 1.1
        # Deliberately give student nontrivial probability mass outside teacher top-k.
        student_base = torch.randn(batch, seq_len, vocab) * 1.2
        mask = torch.ones((batch, seq_len), dtype=torch.bool)

        z_exact = student_base.clone().requires_grad_(True)
        g_exact = torch.autograd.grad(exact_full_vocab_reverse_kl_loss(z_exact, teacher_logits, mask=mask), z_exact)[0]

        log_p_t = F.log_softmax(teacher_logits, dim=-1)
        topk_t_lp, topk_ids = torch.topk(log_p_t, k=k, dim=-1)

        z_biased = student_base.clone().requires_grad_(True)
        g_biased = torch.autograd.grad(
            biased_renorm_topk_reverse_kl_loss(z_biased, topk_ids, topk_t_lp, mask=mask), z_biased
        )[0]

        probs = F.softmax(student_base, dim=-1).reshape(-1, vocab)
        gen = torch.Generator().manual_seed(123)
        mc_trials = 512
        g_tt_sum = torch.zeros_like(g_exact)
        for _ in range(mc_trials):
            sampled = torch.multinomial(probs, num_samples=1, generator=gen).reshape(batch, seq_len)
            sampled_t_lp = log_p_t.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
            z_tt = student_base.clone().requires_grad_(True)
            loss_tt = tt_opd_unbiased_reverse_kl_loss(
                z_tt, sampled, topk_ids, topk_t_lp, sampled_t_lp, mask=mask
            )
            g_tt_sum += torch.autograd.grad(loss_tt, z_tt)[0]
        g_tt_mc = g_tt_sum / float(mc_trials)

        cos_tt = float(F.cosine_similarity(g_tt_mc.reshape(1, -1), g_exact.reshape(1, -1)).item())
        cos_biased = float(F.cosine_similarity(g_biased.reshape(1, -1), g_exact.reshape(1, -1)).item())
        rel_l2_tt = float((g_tt_mc - g_exact).norm().item() / g_exact.norm().item())
        rel_l2_biased = float((g_biased - g_exact).norm().item() / g_exact.norm().item())

        self.assertGreater(cos_tt, 0.98)
        self.assertGreater(cos_tt, cos_biased + 0.15)
        self.assertLess(rel_l2_tt, 0.20)
        self.assertLess(rel_l2_tt, rel_l2_biased * 0.3)

    def test_forward_kl_topk_tail_bucket_properties(self) -> None:
        torch.manual_seed(9)
        teacher_logits = torch.randn(2, 3, 64)
        log_p_t = F.log_softmax(teacher_logits, dim=-1)
        topk_t_lp, topk_ids = torch.topk(log_p_t, k=12, dim=-1)

        # Identical distributions yield ~0 loss.
        zero_loss = forward_kl_topk_tail_loss(teacher_logits.clone(), topk_ids, topk_t_lp)
        self.assertLess(abs(float(zero_loss.item())), 1e-5)

        # Distinct student yields strictly positive loss and finite gradients.
        student_logits = (torch.randn(2, 3, 64) * 1.5).requires_grad_(True)
        loss = forward_kl_topk_tail_loss(student_logits, topk_ids, topk_t_lp)
        self.assertGreater(float(loss.item()), 0.0)
        grad = torch.autograd.grad(loss, student_logits)[0]
        self.assertTrue(bool(torch.isfinite(grad).all().item()))

    def test_staged_opd_cache_compression_bytes_and_roundtrip(self) -> None:
        audit = estimate_bytes_per_million_tokens(k=32, vocab_size=151_936, logprob_dtype=torch.bfloat16)
        self.assertAlmostEqual(audit["full_vocab_bf16_gb_per_1m_tokens"], 303.872, places=3)
        self.assertAlmostEqual(audit["topk_only_mb_per_1m_tokens"], 192.0, places=3)
        self.assertGreaterEqual(audit["compact_cache_mb_per_1m_tokens"], 192.0)
        self.assertLessEqual(audit["compact_cache_mb_per_1m_tokens"], 220.0)
        self.assertGreater(audit["compression_ratio"], 1500.0)
        self.assertLess(audit["gigabit_lan_transfer_seconds_per_1m_tokens"], 2.0)

        teacher_logits = torch.randn(3, 5, 100)
        sampled_ids = torch.randint(0, 100, (3, 5))
        mask = torch.ones((3, 5), dtype=torch.bool)
        cache = StagedOPDCache.from_teacher_logits(
            teacher_logits, sampled_ids, mask, k=32, logprob_dtype=torch.bfloat16
        )
        # 32*4 + 32*2 + 4 + 2 + 1 = 199 bytes per token position.
        self.assertEqual(cache.supervision_bytes(), 3 * 5 * 199)

        with tempfile.TemporaryDirectory() as tmp:
            p = cache.save(Path(tmp) / "cache.pt")
            reloaded = StagedOPDCache.load(p)
            self.assertTrue(torch.equal(cache.topk_ids, reloaded.topk_ids))
            self.assertTrue(torch.equal(cache.sampled_ids, reloaded.sampled_ids))
            self.assertEqual(reloaded.topk_teacher_logprobs.dtype, torch.bfloat16)


class TestTokenizerAudit(unittest.TestCase):
    def test_alignment_pass_and_negative_rejections(self) -> None:
        prompts = ["What is 12 + 7?", "Explain <think> reasoning </think>."]
        t_tok = _ToyTokenizer()
        s_tok_ok = _ToyTokenizer()
        rep = audit_teacher_student_alignment(t_tok, s_tok_ok, prompts)
        self.assertTrue(rep.aligned)
        self.assertTrue(rep.chat_template_checked)

        # Vocab size mismatch.
        with self.assertRaises(TokenizerAlignmentError):
            audit_teacher_student_alignment(t_tok, _ToyTokenizer(vocab_size=128), prompts)

        # EOS / special ID mismatch.
        with self.assertRaises(TokenizerAlignmentError):
            audit_teacher_student_alignment(t_tok, _ToyTokenizer(eos_token_id=9), prompts)

        # <think> special token mismatch.
        with self.assertRaises(TokenizerAlignmentError):
            audit_teacher_student_alignment(t_tok, _ToyTokenizer(think_id=77), prompts)

        # Chat template mismatch.
        with self.assertRaises(TokenizerAlignmentError):
            audit_teacher_student_alignment(t_tok, _ToyTokenizer(chat_template="PROMPT:{content}"), prompts)

    def test_shift_and_prompt_mask_alignment_checks(self) -> None:
        input_ids = torch.tensor([[10, 11, 12, 20, 21, 22], [10, 11, 20, 21, 22, 0]], dtype=torch.long)
        logits = torch.randn(2, 6, 32)
        prompt_lens = [3, 2]
        tot_lens = [6, 5]
        good_mask = build_shifted_response_mask(6, prompt_lens, tot_lens)

        info = verify_shift_and_mask_alignment(
            logits, input_ids, good_mask, prompt_lengths=prompt_lens, sampled_ids=input_ids[:, 1:]
        )
        self.assertEqual(info["active_tokens"], 6)

        # Off-by-one shift bug: sampled_ids = input_ids[:, :-1] instead of [:, 1:].
        with self.assertRaises(TokenizerAlignmentError):
            verify_shift_and_mask_alignment(
                logits, input_ids, good_mask, prompt_lengths=prompt_lens, sampled_ids=input_ids[:, :-1]
            )

        # Prompt leak bug: unmask index 0 (which predicts prompt token 1).
        leaked_mask = good_mask.clone()
        leaked_mask[0, 0] = True
        with self.assertRaises(TokenizerAlignmentError):
            verify_shift_and_mask_alignment(
                logits, input_ids, leaked_mask, prompt_lengths=prompt_lens, sampled_ids=input_ids[:, 1:]
            )


class TestRSTGTrainer(unittest.TestCase):
    def test_group_classification_and_offline_log_audit(self) -> None:
        groups = [[0, 0, 0, 0], [1, 1, 1, 1], [1, 0, 1, 0], [0, 0, 0, 0]]
        rep = classify_rollout_groups(groups)
        self.assertEqual(rep.all_wrong_indices, (0, 3))
        self.assertEqual(rep.all_right_indices, (1,))
        self.assertEqual(rep.mixed_indices, (2,))
        self.assertAlmostEqual(rep.all_wrong_ratio, 0.5)

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "rlvr.jsonl"
            log_path.write_text("\n".join(json.dumps({"rewards": g}) for g in groups) + "\n", encoding="utf-8")
            audited = audit_rlvr_reward_log(log_path)
            self.assertEqual(audited["all_wrong_count"], 2)
            self.assertTrue(audited["rstg_recommended"])

    def test_rstg_only_distills_all_wrong_and_never_interferes_with_mixed(self) -> None:
        """Mutating teacher logprobs on `mixed` groups must cause 0.0 change in loss & gradients."""
        torch.manual_seed(11)
        # 2 groups of size 2 => 4 samples: group 0 = all_wrong [0, 0], group 1 = mixed [1, 0].
        group_rewards = [[0.0, 0.0], [1.0, 0.0]]
        n, seq_len, vocab, k = 4, 5, 32, 6
        student_base = torch.randn(n, seq_len, vocab)
        sampled_ids = torch.randint(0, vocab, (n, seq_len))
        old_lp = F.log_softmax(student_base, dim=-1).gather(-1, sampled_ids.unsqueeze(-1)).squeeze(-1).detach()
        mask = torch.ones((n, seq_len), dtype=torch.bool)

        teacher_logits_a = torch.randn(n, seq_len, vocab)
        log_p_t_a = F.log_softmax(teacher_logits_a, dim=-1)
        topk_lp_a, topk_ids_a = torch.topk(log_p_t_a, k=k, dim=-1)
        samp_lp_a = log_p_t_a.gather(-1, sampled_ids.unsqueeze(-1)).squeeze(-1)

        # Corrupt teacher supervision ONLY on mixed group rows (indices 2, 3).
        topk_lp_b = topk_lp_a.clone()
        samp_lp_b = samp_lp_a.clone()
        topk_lp_b[2:] = -9.5
        samp_lp_b[2:] = -9.5

        trainer = RSTGCISPOTrainer(RSTGCISPOConfig(group_size=2, algo="cispo", teacher_guidance_weight=0.8))

        z_a = student_base.clone().requires_grad_(True)
        out_a = trainer.compute_batch_loss(
            student_logits=z_a,
            sampled_ids=sampled_ids,
            old_logprobs=old_lp,
            response_mask=mask,
            group_rewards=group_rewards,
            teacher_topk_ids=topk_ids_a,
            teacher_topk_logprobs=topk_lp_a,
            teacher_sampled_logprobs=samp_lp_a,
        )
        grad_a = torch.autograd.grad(out_a.total_loss, z_a)[0]

        z_b = student_base.clone().requires_grad_(True)
        out_b = trainer.compute_batch_loss(
            student_logits=z_b,
            sampled_ids=sampled_ids,
            old_logprobs=old_lp,
            response_mask=mask,
            group_rewards=group_rewards,
            teacher_topk_ids=topk_ids_a,
            teacher_topk_logprobs=topk_lp_b,
            teacher_sampled_logprobs=samp_lp_b,
        )
        grad_b = torch.autograd.grad(out_b.total_loss, z_b)[0]

        self.assertEqual(out_a.active_teacher_samples, 2)
        self.assertEqual(out_a.active_rl_samples, 2)
        self.assertEqual(out_a.mixed_teacher_interference, 0.0)
        self.assertEqual(float((out_a.total_loss - out_b.total_loss).abs().item()), 0.0)
        self.assertEqual(float((grad_a - grad_b).abs().max().item()), 0.0)

        # Verify all_wrong rows received nonzero teacher gradient.
        self.assertGreater(float(grad_a[:2].norm().item()), 0.0)

    def test_kl_redline_guard_blocks_drifting_update_and_bo_scheduler_integrates(self) -> None:
        torch.manual_seed(5)
        model = _ToyCausalLM(vocab_size=32, hidden_size=16)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        scheduler = CosineWarmupOnlineBOScheduler(
            opt, total_steps=10, warmup_steps=2, window_steps=4, base_clip_norm=1.0
        )
        scheduler.observe_initial_validation(2.0)

        trainer = RSTGCISPOTrainer(RSTGCISPOConfig(group_size=2, kl_redline=0.05), scheduler=scheduler)
        inp = torch.randint(1, 30, (2, 5))
        logits = model(inp)[:, :-1, :]
        sampled = inp[:, 1:]
        mask = torch.ones_like(sampled, dtype=torch.bool)
        cur_lp = F.log_softmax(logits.detach(), dim=-1).gather(-1, sampled.unsqueeze(-1)).squeeze(-1)

        # Force huge KL vs reference -> redline must reject step with 0.0 weight change.
        before_w = model.lm_head.weight.detach().clone()
        out_red = trainer.compute_batch_loss(
            student_logits=logits,
            sampled_ids=sampled,
            old_logprobs=cur_lp,
            response_mask=mask,
            group_rewards=[[1.0, 0.0]],
            ref_logprobs=cur_lp + 3.0,
        )
        self.assertTrue(out_red.kl_redline_triggered)
        rec_red = trainer.optimization_step(params=list(model.parameters()), optimizer=opt, loss_output=out_red)
        self.assertFalse(rec_red["applied"])
        self.assertEqual(float((model.lm_head.weight.detach() - before_w).abs().max().item()), 0.0)

        # Clean low-KL batch -> update applies and ticks CosineWarmupOnlineBOScheduler.
        logits_ok = model(inp)[:, :-1, :]
        out_ok = trainer.compute_batch_loss(
            student_logits=logits_ok,
            sampled_ids=sampled,
            old_logprobs=cur_lp,
            response_mask=mask,
            group_rewards=[[1.0, 0.0]],
            ref_logprobs=cur_lp,
        )
        self.assertFalse(out_ok.kl_redline_triggered)
        rec_ok = trainer.optimization_step(params=list(model.parameters()), optimizer=opt, loss_output=out_ok)
        self.assertTrue(rec_ok["applied"])


class TestActGRAProjector(unittest.TestCase):
    def test_qr_orthonormality_projection_accuracy_and_memory_savings(self) -> None:
        torch.manual_seed(3)
        in_f, out_f, true_rank, proj_rank = 64, 48, 8, 12
        # Construct exact rank-8 activations X = U @ V^T.
        u = torch.randn(32, true_rank)
        v = torch.randn(true_rank, in_f)
        activations = u @ v
        # Any backprop weight gradient G = dL/dY^T @ X lies strictly in row(X).
        upstream = torch.randn(32, out_f)
        grad = upstream.t() @ activations

        proj = ActGRAProjector(in_f, out_f, rank=proj_rank, power_iters=2)
        proj.fit_from_activations(activations)
        self.assertLess(proj.orthogonality_error(), 1e-5)
        self.assertLess(proj.relative_projection_error(grad), 1e-4)

        # Verify subspace_step moves weights in the descent direction.
        w = torch.randn(out_f, in_f)
        w_before = w.clone()
        delta = proj.subspace_step(w, grad, lr=1e-2)
        self.assertGreater(float((w_before - w).norm().item()), 0.0)
        self.assertGreater(float((delta * grad).sum().item()), 0.0)

        # Verify realistic 7B linear layer (4096 x 4096, r=64) compression ratio.
        big = ActGRAProjector(4096, 4096, rank=64)
        mem = big.memory_report()
        self.assertGreater(mem.compression_ratio, 40.0)

        # Verify forward pre-hook attachment populates basis_q automatically.
        layer = nn.Linear(32, 16)
        projs, handles = attach_actgra_hooks([("fc", layer)], rank=8, refresh_every=2)
        try:
            _ = layer(torch.randn(10, 32))
            self.assertIsNotNone(projs["fc"].basis_q)
            self.assertLess(projs["fc"].orthogonality_error(), 1e-5)
        finally:
            for h in handles:
                h.remove()


class TestCSPDBaseline(unittest.TestCase):
    def test_cspd_distill_zero_backbone_drift_and_zero_retrain_composition(self) -> None:
        torch.manual_seed(17)
        backbone = _ToyCausalLM(vocab_size=48, hidden_size=20, seed=17)
        p_math = SoftPromptExpert(num_virtual_tokens=6, hidden_size=20, domain="math", seed=1)
        p_code = SoftPromptExpert(num_virtual_tokens=4, hidden_size=20, domain="code", seed=2)

        batch_math = {
            "input_ids": torch.randint(5, 45, (3, 10)),
            "response_mask": build_shifted_response_mask(10, [4, 4, 4]),
        }
        batch_code = {
            "input_ids": torch.randint(5, 45, (3, 10)),
            "response_mask": build_shifted_response_mask(10, [4, 4, 4]),
        }

        rep_math = distill_soft_prompt_expert(backbone, p_math, [batch_math], steps=15, lr=0.15)
        rep_code = distill_soft_prompt_expert(backbone, p_code, [batch_code], steps=15, lr=0.15)

        self.assertEqual(rep_math.backbone_max_drift, 0.0)
        self.assertEqual(rep_code.backbone_max_drift, 0.0)
        self.assertLess(rep_math.final_loss, rep_math.initial_loss)
        self.assertLess(rep_code.final_loss, rep_code.initial_loss)

        composed = compose_soft_prompts([p_math, p_code])
        self.assertEqual(composed.num_virtual_tokens, 10)
        self.assertEqual(composed.domains, ("math", "code"))
        out_logits = composed.forward_with_frozen_backbone(backbone, batch_math["input_ids"])
        self.assertEqual(tuple(out_logits.shape), (3, 10, 48))


class TestEndToEndStagedLitmusAndIsolation(unittest.TestCase):
    def test_three_arm_staged_litmus_with_chain_rl_cpu_mock(self) -> None:
        tok = _ToyTokenizer(vocab_size=96)
        teacher = _ToyCausalLM(vocab_size=96, hidden_size=24, seed=101)

        def _make_student() -> nn.Module:
            return _ToyCausalLM(vocab_size=96, hidden_size=24, seed=202)

        for kl_mode in ("tt_reverse", "forward"):
            cfg = StagedLitmusConfig(
                kl_mode=kl_mode,
                topk=12,
                steps=3,
                refresh_rounds=2,
                batch_size=2,
                lr=5e-3,
                max_new_tokens=6,
                chain_rl=True,
                rl_steps=2,
                rl_draws=2,
            )
            res = run_three_arm_staged_litmus(
                teacher_model=teacher,
                student_factory=_make_student,
                teacher_tokenizer=tok,
                student_tokenizer=tok,
                config=cfg,
                device="cpu",
                logprob_dtype=torch.bfloat16,
            )
            self.assertTrue(res["tokenizer_audit"]["aligned"])
            self.assertEqual(
                set(res["arms"].keys()),
                {"teacher_answer_sft", "teacher_answer_logit_kd", "student_prefix_opd"},
            )
            for arm_name, arm in res["arms"].items():
                self.assertIn("heldout_math_acc", arm)
                self.assertIn("lm_nll", arm)
                self.assertIn("peak_memory_bytes", arm)
                self.assertGreater(arm["timing"]["total_wall_sec"], 0.0)
                self.assertIn("chained_rl", arm)
                if arm_name != "teacher_answer_sft":
                    self.assertGreater(arm["cache_bytes"], 0)

    def test_verify_tt_opd_gradient_parity_cpu_mock(self) -> None:
        tok = _ToyTokenizer(vocab_size=96)
        student = _ToyCausalLM(vocab_size=96, hidden_size=24, seed=1)
        teacher = _ToyCausalLM(vocab_size=96, hidden_size=24, seed=2)
        report = verify_tt_opd_gradient_parity(
            student_model=student,
            teacher_model=teacher,
            tokenizer=tok,
            topk=8,
            mc_samples=256,
            device="cpu",
            seed=0,
        )
        self.assertTrue(report["gradient_parity"]["tt_opd_beats_biased_cosine"])
        self.assertTrue(report["gradient_parity"]["tt_opd_beats_biased_rel_l2"])
        self.assertGreater(report["gradient_parity"]["tt_opd_mc_expected"]["cosine_similarity"], 0.95)

    def test_repo_isolation_and_sealed_output_protection(self) -> None:
        iso = verify_repo_isolation()
        self.assertTrue(iso["sealed_20_runs_ok"])
        self.assertTrue(iso["locked_77_sources_ok"])
        self.assertTrue(iso["fixed_4_corpus_docs_ok"])
        self.assertTrue(iso["tracked_git_diff_clean"], f"Tracked files modified: {iso['tracked_git_diff_files']}")

        with self.assertRaises(ProtocolError):
            validate_output_path("runs/rsi_rl_loop/results.json")


class _MockGen:
    def __init__(self, prompt_index: int, prompt_ids: list[int], completion_ids: list[int], text: str) -> None:
        self.prompt_index = prompt_index
        self.prompt_ids = prompt_ids
        self.completion_ids = completion_ids
        self.text = text


class _MockAdapter:
    def __init__(self, hidden: int, rank: int, seed: int) -> None:
        g = torch.Generator().manual_seed(seed)
        self.a = nn.Parameter(torch.randn(rank, hidden, generator=g) * 0.05)
        self.b = nn.Parameter(torch.zeros(hidden, rank))
        self.scale = 2.0
        self.enabled = True


class _MockLoRALM(nn.Module):
    def __init__(self, vocab_size: int = 96, hidden_size: int = 24) -> None:
        super().__init__()
        torch.manual_seed(303)
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        for p in self.parameters():
            p.requires_grad_(False)
        self.adapter: _MockAdapter | None = None

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
        h = self.embed(input_ids)
        seq_len = h.shape[1]
        w = torch.tril(torch.ones((seq_len, seq_len), device=h.device, dtype=h.dtype))
        w = w / w.sum(dim=-1, keepdim=True)
        h = h + torch.tanh(self.proj(torch.matmul(w, h)))
        if self.adapter is not None and self.adapter.enabled:
            h = h + F.linear(F.linear(h, self.adapter.a), self.adapter.b) * self.adapter.scale
        return self.lm_head(h)


class _MockQwenRuntime:
    """Deterministic CPU mock matching QwenRuntime interface for 7-arm FusedOPDRSTGTrainer tests."""

    def __init__(self, vocab_size: int = 96, hidden_size: int = 24) -> None:
        self.tokenizer = _ToyTokenizer(vocab_size=vocab_size)
        self.model = _MockLoRALM(vocab_size=vocab_size, hidden_size=hidden_size)
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self._adapters: dict[str, _MockAdapter] = {}

    def encode_prompt(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    def encode_completion(self, text: str) -> list[int]:
        return self.tokenizer.encode(text) + [self.tokenizer.eos_token_id]

    def encode_text(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    def start_adapter(self, *, rank: int = 4, alpha: float = 8.0, seed: int = 0) -> list[nn.Parameter]:
        ad = _MockAdapter(24, rank, seed)
        self.model.adapter = ad
        self._adapters = {"layer0.mlp.down_proj.weight": ad}
        return [ad.a, ad.b]

    def export_factors(self) -> dict[str, object]:
        out: dict[str, object] = {}
        for k, ad in self._adapters.items():
            out[k] = type("F", (), {"a": ad.a.detach().clone(), "b": ad.b.detach().clone(), "scale": ad.scale})()
        return out

    def restore_base(self) -> None:
        self.model.adapter = None
        self._adapters = {}

    def adapter_enabled(self, flag: bool):
        from contextlib import contextmanager

        @contextmanager
        def _ctx():
            prev = {k: v.enabled for k, v in self._adapters.items()}
            for v in self._adapters.values():
                v.enabled = flag
            try:
                yield
            finally:
                for k, v in self._adapters.items():
                    v.enabled = prev[k]

        return _ctx()

    @torch.no_grad()
    def generate(
        self,
        prompts: list[str],
        *,
        draws: int = 1,
        max_new_tokens: int = 12,
        temperature: float = 0.7,
        top_p: float = 0.95,
        seed: int = 0,
        use_cache: bool = True,
    ) -> list[_MockGen]:
        gen = torch.Generator().manual_seed(seed)
        results: list[_MockGen] = []
        for p_idx, prompt in enumerate(prompts):
            p_ids = self.encode_prompt(prompt)
            for d in range(draws):
                # Produce deterministic multi-token trajectories (mix of right/wrong answers).
                comp_ids = torch.randint(5, 90, (max(8, min(max_new_tokens, 12)),), generator=gen).tolist()
                # Inject occasional valid answer pattern so both mixed & all_wrong groups occur!
                text = f"Step trace Answer: {d if (p_idx + d + seed) % 3 == 0 else 99999}"
                results.append(_MockGen(p_idx, p_ids, comp_ids, text))
        return results


class TestAnalyticTailBucketAndApexEvo(unittest.TestCase):
    def test_analytic_33rd_tail_bucket_zero_variance_beats_biased_topk(self) -> None:
        torch.manual_seed(21)
        batch, seq_len, vocab, k = 2, 4, 256, 16
        teacher_logits = torch.randn(batch, seq_len, vocab) * 2.2
        student_base = teacher_logits * 0.7 + torch.randn(batch, seq_len, vocab) * 0.15
        mask = torch.ones((batch, seq_len), dtype=torch.bool)

        log_p_t = F.log_softmax(teacher_logits, dim=-1)
        topk_t_lp, topk_ids = torch.topk(log_p_t, k=k, dim=-1)

        # Identical distributions give 0 loss.
        z_same = teacher_logits.clone()
        self.assertLess(abs(float(analytic_tail_bucket_reverse_kl_loss(z_same, topk_ids, topk_t_lp).item())), 1e-5)

        # Compare gradients vs exact full-vocab Reverse-KL.
        z_exact = student_base.clone().requires_grad_(True)
        g_exact = torch.autograd.grad(exact_full_vocab_reverse_kl_loss(z_exact, teacher_logits, mask=mask), z_exact)[0]

        z_biased = student_base.clone().requires_grad_(True)
        g_biased = torch.autograd.grad(
            biased_renorm_topk_reverse_kl_loss(z_biased, topk_ids, topk_t_lp, mask=mask), z_biased
        )[0]

        z_analytic = student_base.clone().requires_grad_(True)
        loss_an = analytic_tail_bucket_reverse_kl_loss(z_analytic, topk_ids, topk_t_lp, mask=mask)
        g_analytic = torch.autograd.grad(loss_an, z_analytic)[0]

        cos_an = float(F.cosine_similarity(g_analytic.reshape(1, -1), g_exact.reshape(1, -1)).item())
        cos_bi = float(F.cosine_similarity(g_biased.reshape(1, -1), g_exact.reshape(1, -1)).item())
        l2_an = float((g_analytic - g_exact).norm().item() / g_exact.norm().item())
        l2_bi = float((g_biased - g_exact).norm().item() / g_exact.norm().item())

        self.assertGreater(cos_an, 0.98)
        self.assertGreater(cos_an, cos_bi)
        self.assertLess(l2_an, l2_bi)

        # Hybrid Forward+Reverse 33-bucket loss is finite and non-negative.
        hyb = hybrid_opd_tail_bucket_loss(student_base, topk_ids, topk_t_lp, mask=mask, forward_weight=0.6)
        self.assertGreater(float(hyb.item()), 0.0)

    def test_fork_point_causal_weighter_earliest_fork_mean_norm_and_tail_suppression(self) -> None:
        weighter = ForkPointCausalWeighter(alpha=0.75, w_pre=2, w_post=4, lambda_decay=0.35, tail_floor=0.10)
        batch, seq_len, vocab = 2, 20, 32
        # Row 0: prompt positions 0..3 masked out; active positions 4..19 (length 16).
        # Make student uniform entropy across all active tokens, then inject TWO teacher surprisal spikes:
        #   - earliest fork spike at active offset k=3 (abs index 7), surprisal=8.0
        #   - later bigger off-track spike at active offset k=13 (abs index 17), surprisal=9.0
        # ForkPointCausalWeighter MUST pick the EARLIEST threshold-crossing fork point (abs index 7)!
        student_logits = torch.zeros(batch, seq_len, vocab)  # constant entropy log(32)
        teacher_lp = torch.full((batch, seq_len), -0.5)
        teacher_lp[0, 7] = -8.0
        teacher_lp[0, 17] = -9.0
        # Row 1: completely flat sequence -> deterministic argmax fallback (first active index 4).
        mask = torch.zeros((batch, seq_len), dtype=torch.bool)
        mask[:, 4:] = True

        res = weighter.compute_weights(student_logits, teacher_lp, mask)
        self.assertEqual(res.fork_token_indices[0], 7)
        self.assertEqual(res.fork_token_indices[1], 4)

        # Prompt positions strictly zeroed.
        self.assertEqual(float(res.weights[:, :4].abs().max().item()), 0.0)

        # Active mean strictly 1.0 on every row.
        for b in range(batch):
            act_mean = float(res.weights[b, mask[b]].mean().item())
            self.assertAlmostEqual(act_mean, 1.0, places=5)

        # Fork window average weight must be > 2x off-track post-fork tail average weight!
        self.assertGreater(res.mean_window_to_tail_ratio, 2.0)
        self.assertGreater(res.fork_window_weight_share, 0.5)

    def test_dynamic_phase_gate_bounds_early_switch_and_relapse_valve(self) -> None:
        # 1. Early emergence switch respects min_warm_frac=0.15 floor.
        gate = DynamicPhaseGate(total_steps=40, min_warm_frac=0.15, max_warm_frac=0.50)
        self.assertEqual(gate.min_warm_steps, 6)
        self.assertEqual(gate.max_warm_steps, 20)

        for step in range(5):
            dec = gate.observe_and_decide(step, mixed_ratio=0.9, all_wrong_ratio=0.1, opd_kl=1.0 - 0.1 * step)
            self.assertEqual(dec.phase, "opd_warmstart")
            self.assertFalse(dec.switched_now)

        # At step 5 (completed_steps == 6 == min_warm_steps), high mixed ratio triggers emergence switch!
        dec_sw = gate.observe_and_decide(5, mixed_ratio=0.8, all_wrong_ratio=0.2, opd_kl=0.5)
        self.assertTrue(dec_sw.switched_now)
        self.assertEqual(dec_sw.phase, "adaptive_rl")
        self.assertEqual(dec_sw.switch_reason, "mixed_ratio_emergence")
        self.assertEqual(gate.phase_switch_step, 6)

        # Relapse valve: feed sustained all_wrong_ratio=1.0 -> ramps lambda_rstg up (capped at max_lambda_rstg).
        lam_before = gate.lambda_rstg
        for step in range(6, 16):
            gate.observe_and_decide(step, mixed_ratio=0.0, all_wrong_ratio=1.0)
        self.assertGreater(gate.relapse_trigger_count, 0)
        self.assertGreater(gate.lambda_rstg, lam_before)
        self.assertLessEqual(gate.lambda_rstg, gate.max_lambda_rstg)

        # Recovery: feed healthy mixed_ratio=0.6 -> smoothly decays lambda_rstg back down.
        lam_peak = gate.lambda_rstg
        for step in range(16, 26):
            gate.observe_and_decide(step, mixed_ratio=0.6, all_wrong_ratio=0.2)
        self.assertLess(gate.lambda_rstg, lam_peak)

        # 2. Ceiling test: if mixed stays 0 and KL keeps dropping fast, guaranteed switch at max_warm_steps.
        gate2 = DynamicPhaseGate(total_steps=20, min_warm_frac=0.15, max_warm_frac=0.50)
        for step in range(9):
            d = gate2.observe_and_decide(step, mixed_ratio=0.0, all_wrong_ratio=1.0, opd_kl=10.0 * (0.6**step))
            self.assertEqual(d.phase, "opd_warmstart")
        d_ceil = gate2.observe_and_decide(9, mixed_ratio=0.0, all_wrong_ratio=1.0, opd_kl=0.01)
        self.assertTrue(d_ceil.switched_now)
        self.assertEqual(d_ceil.switch_reason, "max_warm_ceiling")

    def test_fused_7arm_benchmark_cpu_mock_end_to_end(self) -> None:
        ds_full = build_fused_dataset(quick=False)
        self.assertTrue(ds_full.overlap_audit["zero_id_overlap"])
        self.assertTrue(ds_full.overlap_audit["zero_prompt_overlap"])
        self.assertTrue(ds_full.overlap_audit["zero_content_overlap"])
        self.assertEqual(len(ds_full.heldout_id_test), 240)
        self.assertEqual(len(ds_full.heldout_ood_test), 120)

        ds = build_fused_dataset(quick=True)
        self.assertTrue(ds.overlap_audit["zero_id_overlap"])
        self.assertTrue(ds.overlap_audit["zero_prompt_overlap"])
        self.assertTrue(ds.overlap_audit["zero_content_overlap"])
        self.assertTrue(verify_fused_answer(ds.train_tasks[0], ds.train_tasks[0].solution)["correct"])

        runtime = _MockQwenRuntime(vocab_size=96, hidden_size=24)
        cfg = FusedTrainerConfig(
            total_steps=6,
            phase1_ratio=0.35,
            lora_rank=4,
            lora_alpha=8.0,
            topk=12,
            opd_prompts_per_rollout=2,
            opd_updates_per_rollout=2,
            rl_prompts_per_rollout=2,
            rl_draws=2,
            max_new_tokens=10,
            bo_window_steps=2,
            bo_warmup_steps=2,
            eval_pass_k=2,
        )
        res = run_fused_7arm_benchmark(
            runtime=runtime,
            dataset=ds,
            seeds=(0,),
            config=cfg,
            teacher_pretrain_steps=4,
            quick=True,
        )
        self.assertEqual(set(res["aggregated"].keys()), set(ARM_NAMES_9))
        self.assertIn("arm_sparse_logit_sampling_acl25", res["aggregated"])
        self.assertIn("arm_biased_renorm_topk", res["aggregated"])
        for arm_name in ARM_NAMES_9:
            ci = res["aggregated"][arm_name]["confidence_intervals_95"]
            self.assertIn("wilson_95", ci["overall_pass_at_1"])
            self.assertIn("bootstrap_95", ci["overall_pass_at_1"])
        self.assertEqual(res["aggregated"]["arm5_fused_opd_rstg_bo"]["max_rollback_weight_drift"], 0.0)
        self.assertEqual(res["aggregated"]["arm6_apex_evo_fork_gate"]["max_rollback_weight_drift"], 0.0)
        self.assertIn("apex_evo_summary", res["aggregated"]["arm6_apex_evo_fork_gate"])
        self.assertIn("paired_significance_tests", res["litmus_verdicts"])
        self.assertIn("arm6_vs_arm5", res["litmus_verdicts"])

        # Distinct adapter gradient parity audit works end-to-end without synthetic noise.
        dp = verify_distinct_adapter_gradient_parity(
            runtime=runtime, dataset=ds, teacher_pretrain_steps=4, topk=8, mc_samples=16, seed=0
        )
        self.assertEqual(dp["regime"], "distinct_adapter_parity")
        self.assertFalse(dp["optimistic_upper_bound"])
        self.assertIn("kl_chain_rule_decomposition", dp)
        self.assertIn("sparse_logit_sampling_acl25_single", dp["gradient_parity"])

    def test_sparse_logit_sampling_acl25_unbiasedness_forward_and_reverse(self) -> None:
        torch.manual_seed(31)
        vocab = 24
        teacher_logits = torch.randn(1, 2, vocab) * 0.9
        student_base = torch.randn(1, 2, vocab) * 0.8
        log_p_t = F.log_softmax(teacher_logits, dim=-1)
        p_t = log_p_t.exp()

        # 1. Exact Forward-KL reference.
        z_fwd_exact = student_base.clone().requires_grad_(True)
        loss_fwd_exact = (p_t * (log_p_t - F.log_softmax(z_fwd_exact, dim=-1))).sum(dim=-1).mean()
        g_fwd_exact = torch.autograd.grad(loss_fwd_exact, z_fwd_exact)[0]

        # 2. Exact Reverse-KL reference.
        z_rev_exact = student_base.clone().requires_grad_(True)
        loss_rev_exact = exact_full_vocab_reverse_kl_loss(z_rev_exact, teacher_logits)
        g_rev_exact = torch.autograd.grad(loss_rev_exact, z_rev_exact)[0]

        gen = torch.Generator().manual_seed(77)
        mc = 512
        g_fwd_sum = torch.zeros_like(g_fwd_exact)
        g_rev_t_sum = torch.zeros_like(g_rev_exact)
        g_rev_s_sum = torch.zeros_like(g_rev_exact)
        l_fwd_vals: list[float] = []
        l_rev_t_vals: list[float] = []
        l_rev_s_vals: list[float] = []

        for _ in range(mc):
            ids_t, q_t = sample_sparse_logit_proposal(teacher_logits, num_samples=8, generator=gen)
            zf = student_base.clone().requires_grad_(True)
            lf = sparse_logit_sampling_acl25_loss(zf, ids_t, q_t, q_t, kl_direction="forward", proposal_source="teacher")
            g_fwd_sum += torch.autograd.grad(lf, zf)[0]
            l_fwd_vals.append(float(lf.item()))

            zrt = student_base.clone().requires_grad_(True)
            lrt = sparse_logit_sampling_acl25_loss(zrt, ids_t, q_t, q_t, kl_direction="reverse", proposal_source="teacher")
            g_rev_t_sum += torch.autograd.grad(lrt, zrt)[0]
            l_rev_t_vals.append(float(lrt.item()))

            ids_s, q_s = sample_sparse_logit_proposal(student_base, num_samples=8, generator=gen)
            t_lp_s = log_p_t.gather(-1, ids_s)
            zrs = student_base.clone().requires_grad_(True)
            lrs = sparse_logit_sampling_acl25_loss(
                zrs, ids_s, t_lp_s, q_s, kl_direction="reverse", proposal_source="student", use_rloo_baseline=True
            )
            g_rev_s_sum += torch.autograd.grad(lrs, zrs)[0]
            l_rev_s_vals.append(float(lrs.item()))

        cos_fwd = float(F.cosine_similarity((g_fwd_sum / mc).reshape(1, -1), g_fwd_exact.reshape(1, -1)).item())
        cos_rev_t = float(F.cosine_similarity((g_rev_t_sum / mc).reshape(1, -1), g_rev_exact.reshape(1, -1)).item())
        cos_rev_s = float(F.cosine_similarity((g_rev_s_sum / mc).reshape(1, -1), g_rev_exact.reshape(1, -1)).item())
        self.assertGreater(cos_fwd, 0.99)
        self.assertGreater(cos_rev_t, 0.97)
        self.assertGreater(cos_rev_s, 0.99)
        self.assertLess(abs(sum(l_fwd_vals) / mc - float(loss_fwd_exact.item())), 0.05)
        self.assertLess(abs(sum(l_rev_t_vals) / mc - float(loss_rev_exact.item())), 0.05)
        self.assertLess(abs(sum(l_rev_s_vals) / mc - float(loss_rev_exact.item())), 0.05)

    def test_statistical_evaluation_ci_and_mcnemar_tools(self) -> None:
        w = wilson_ci_95(50, 100)
        self.assertAlmostEqual(w["proportion"], 0.5, places=4)
        self.assertAlmostEqual(w["ci95_low"], 0.4038, places=3)
        self.assertAlmostEqual(w["ci95_high"], 0.5962, places=3)

        # Larger N=360 yields tighter CI width than N=16.
        w_small = wilson_ci_95(8, 16)
        w_large = wilson_ci_95(180, 360)
        self.assertLess(w_large["ci95_high"] - w_large["ci95_low"], 0.12)
        self.assertLess(w_large["ci95_high"] - w_large["ci95_low"], (w_small["ci95_high"] - w_small["ci95_low"]) * 0.3)

        # Deterministic 2,000-resample Bootstrap CI.
        vals = [1.0] * 180 + [0.0] * 180
        b1 = bootstrap_ci_95(vals, n_resamples=2000, seed=42)
        b2 = bootstrap_ci_95(vals, n_resamples=2000, seed=42)
        self.assertEqual(b1, b2)
        self.assertLess(b1["ci95_low"], b1["mean"])
        self.assertGreater(b1["ci95_high"], b1["mean"])

        # Paired McNemar exact two-sided test.
        same = paired_mcnemar_test([1, 0, 1, 0], [1, 0, 1, 0])
        self.assertEqual(same["p_value"], 1.0)
        self.assertFalse(same["significant_at_005"])

        out_a = [1] * 40 + [1] * 20 + [0] * 2 + [0] * 38
        out_b = [1] * 40 + [0] * 20 + [1] * 2 + [0] * 38
        mc = paired_mcnemar_test(out_a, out_b)
        self.assertEqual(mc["a_only_wins"], 20)
        self.assertEqual(mc["b_only_wins"], 2)
        self.assertTrue(mc["significant_at_005"])
        self.assertLess(mc["p_value"], 0.001)

        diff_ci = paired_bootstrap_diff_ci_95(out_a, out_b, n_resamples=2000, seed=9)
        self.assertTrue(diff_ci["ci_excludes_zero"])
        self.assertGreater(diff_ci["ci95_low"], 0.0)
        self.assertLess(diff_ci["p_value_two_sided"], 0.01)


if __name__ == "__main__":
    unittest.main()
