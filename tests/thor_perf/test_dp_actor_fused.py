# -*- coding: utf-8 -*-
"""
V3 + V1 through the real DataParallelPPOActor._forward_micro_batch (dp_actor.py).

The actor is built around a tiny causal LM with the HF interface the actor uses
(get_output_embeddings, forward(...).logits). In FP64 the fused path
(actor.fused_logprob.enable=True) must give the stock path's per-token log-probs,
entropies and parameter gradients to < 1e-12, for: remove-padding and padded
layouts, tied and untied heads, a head bias, a LoRA-style (non-Linear) head,
temperature 1.0 and 0.7, and Ulysses sequence parallel sizes 2 and 3 (simulated
rank by rank). The fused path must never produce a [n_tokens, V] tensor.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _harness as H  # noqa: E402

HAS_TORCH = H.has_module("torch")
TOL = 1e-12


def _run(actor, model, mb, T, calc_entropy=True, entropy_grad=True, w_ent=0.3):
    import torch
    model.zero_grad(set_to_none=True)
    ent, lp = actor._forward_micro_batch(dict(mb), temperature=T, calc_entropy=calc_entropy,
                                         entropy_grad=entropy_grad)
    g = torch.Generator().manual_seed(11)
    wlp = torch.randn(lp.shape, generator=g, dtype=lp.dtype)
    loss = (lp * wlp).sum()
    if ent is not None and ent.requires_grad:
        loss = loss + w_ent * ent.sum()
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return (None if ent is None else ent.detach()), lp.detach(), grads


def _maxdiff(a, b):
    return (a - b).abs().max().item()


@unittest.skipUnless(HAS_TORCH, "needs torch (CPU)")
class TestFusedForwardMicroBatch(unittest.TestCase):

    def _compare(self, rmpad=True, tied=False, bias=False, lora=False, T=0.7, chunk=4):
        import torch
        model = H.tiny_lm(tied=tied, bias=bias, lora_head=lora, dtype=torch.float64)
        mb = H.micro_batch()
        stock = H.make_actor(model)
        fused = H.make_actor(model, fused=dict(chunk_size=chunk))
        stock.use_remove_padding = rmpad
        fused.use_remove_padding = rmpad
        es, ls, gs = _run(stock, model, mb, T)
        ef, lf, gf = _run(fused, model, mb, T)
        self.assertEqual(ls.shape, lf.shape)
        self.assertLess(_maxdiff(ls, lf), TOL)
        self.assertLess(_maxdiff(es, ef), TOL)
        self.assertEqual(set(gs), set(gf))
        for k in gs:
            scale = max(1.0, gs[k].abs().max().item())
            self.assertLess(_maxdiff(gs[k], gf[k]) / scale, TOL, k)
        # the head forward is restored after the call
        head = model.get_output_embeddings()
        self.assertNotIn("forward", head.__dict__)

    def test_rmpad_untied(self):
        for T in (1.0, 0.7):
            with self.subTest(T=T):
                self._compare(T=T)

    def test_rmpad_tied(self):
        self._compare(tied=True)

    def test_rmpad_bias(self):
        self._compare(bias=True, chunk=3)

    def test_rmpad_lora_head(self):
        self._compare(lora=True)

    def test_custom_linear_forward_and_adapter_gradients(self):
        import torch
        from torch import nn

        class AdaptedLinear(nn.Linear):
            def __init__(self):
                super().__init__(16, 64, bias=False)
                self.adapter = nn.Sequential(nn.Linear(16, 3, bias=False), nn.Linear(3, 64, bias=False))
                self.weight.requires_grad_(False)

            def forward(self, x):
                return super().forward(x) + self.adapter(x)

        model = H.tiny_lm(dtype=torch.float64)
        model.lm_head = AdaptedLinear().double()
        mb = H.micro_batch()
        stock = H.make_actor(model)
        fused = H.make_actor(model, fused=dict(chunk_size=4))
        for rmpad in (True, False):
            with self.subTest(remove_padding=rmpad):
                stock.use_remove_padding = fused.use_remove_padding = rmpad
                es, ls, gs = _run(stock, model, mb, 0.7)
                ef, lf, gf = _run(fused, model, mb, 0.7)
                self.assertLess(_maxdiff(ls, lf), TOL)
                self.assertLess(_maxdiff(es, ef), TOL)
                self.assertEqual(set(gs), set(gf))
                for name in gs:
                    self.assertLess(_maxdiff(gs[name], gf[name]), TOL, name)
                for i in (0, 1):
                    self.assertGreater(gf[f"lm_head.adapter.{i}.weight"].abs().max().item(), 0)
                self.assertNotIn("forward", model.lm_head.__dict__)

    def test_instance_forward_override_is_used_and_restored(self):
        import torch
        model = H.tiny_lm(dtype=torch.float64)
        head = model.lm_head
        original = head.forward

        def scaled(x):
            return 2 * original(x)

        head.forward = scaled
        mb = H.micro_batch()
        with torch.no_grad():
            ref = H.make_actor(model)._forward_micro_batch(mb, 1.0)[1]
            got = H.make_actor(model, fused=dict(chunk_size=3))._forward_micro_batch(mb, 1.0)[1]
        self.assertLess(_maxdiff(ref, got), TOL)
        self.assertIs(head.forward, scaled)

    def test_padded_layout(self):
        for tied in (False, True):
            with self.subTest(tied=tied):
                self._compare(rmpad=False, tied=tied)

    def test_calc_entropy_false_returns_none_and_same_logprob(self):
        import torch
        model = H.tiny_lm(dtype=torch.float64)
        mb = H.micro_batch()
        for fused in (None, dict(chunk_size=5)):
            actor = H.make_actor(model, fused=fused)
            with torch.no_grad():
                e1, l1 = actor._forward_micro_batch(dict(mb), temperature=0.7)
                e0, l0 = actor._forward_micro_batch(dict(mb), temperature=0.7, calc_entropy=False)
            self.assertIsNone(e0)
            self.assertTrue(torch.equal(l0, l1))

    def test_entropy_grad_false_keeps_entropy_out_of_graph(self):
        import torch
        model = H.tiny_lm(dtype=torch.float64)
        mb = H.micro_batch()
        for fused in (None, dict(chunk_size=5)):
            actor = H.make_actor(model, fused=fused)
            e_g, l_g = actor._forward_micro_batch(dict(mb), temperature=1.0)
            e_n, l_n = actor._forward_micro_batch(dict(mb), temperature=1.0, entropy_grad=False)
            self.assertTrue(e_g.requires_grad)
            self.assertFalse(e_n.requires_grad)
            self.assertTrue(l_n.requires_grad)
            self.assertTrue(torch.equal(e_g.detach(), e_n))
            self.assertTrue(torch.equal(l_g.detach(), l_n.detach()))

    def test_no_full_logits_tensor_in_fused_path(self):
        import torch
        from test_chunked_logprob import _Record
        V, chunk = 64, 4
        model = H.tiny_lm(vocab=V, dtype=torch.float32)
        mb = H.micro_batch(batch=4, prompt_len=6, resp_len=8, vocab=V)
        n_tokens = int(mb["attention_mask"].sum())
        for fused, expect_full in ((None, True), (dict(chunk_size=chunk), False)):
            actor = H.make_actor(model, fused=fused)
            rec = _Record()
            with rec.mode:
                ent, lp = actor._forward_micro_batch(dict(mb), temperature=1.0)
                (lp.sum() + ent.sum()).backward()
            big = [e for e in rec.events if e[1] >= n_tokens * V]
            if expect_full:
                self.assertTrue(big)
            else:
                self.assertEqual(big, [])
                self.assertLessEqual(max(e[1] for e in rec.events), max(chunk * V, V * 16, n_tokens * 16))


@unittest.skipUnless(HAS_TORCH, "needs torch (CPU)")
class TestTorchCompile(unittest.TestCase):

    def test_compiled_entropy_stock_vs_fused(self):
        """Stock path with the actor's own torch.compile(entropy_from_logits) (inductor)."""
        import torch
        model = H.tiny_lm(dtype=torch.float64)
        mb = H.micro_batch()
        stock = H.make_actor(model, eager_entropy=False)
        fused = H.make_actor(model, fused=dict(chunk_size=4))
        es, ls, gs = _run(stock, model, mb, 0.7)
        ef, lf, gf = _run(fused, model, mb, 0.7)
        self.assertLess(_maxdiff(ls, lf), TOL)
        self.assertLess(_maxdiff(es, ef), TOL)
        for k in gs:
            self.assertLess(_maxdiff(gs[k], gf[k]) / max(1.0, gs[k].abs().max().item()), TOL, k)

    def test_fused_forward_under_dynamo(self):
        """The whole fused _forward_micro_batch under torch.compile (aot_eager)."""
        self._compare_compiled(dict(chunk_size=4))

    def test_compiled_fused_forward_without_optional_keys(self):
        """Dynamo 2.6 must also accept enable=True with both optional keys absent."""
        self._compare_compiled({})

    def _compare_compiled(self, config):
        import torch
        model = H.tiny_lm(dtype=torch.float64)
        mb = H.micro_batch()
        fused = H.make_actor(model, fused=config)
        ef, lf, gf = _run(fused, model, mb, 0.7)
        compiled = H.make_actor(model, fused=config)
        compiled._forward_micro_batch = torch.compile(compiled._forward_micro_batch, backend="aot_eager")
        ec, lc, gc = _run(compiled, model, mb, 0.7)
        self.assertLess(_maxdiff(lf, lc), TOL)
        self.assertLess(_maxdiff(ef, ec), TOL)
        for k in gf:
            self.assertLess(_maxdiff(gf[k], gc[k]) / max(1.0, gf[k].abs().max().item()), TOL, k)


@unittest.skipUnless(HAS_TORCH, "needs torch (CPU)")
class TestUlyssesSimulated(unittest.TestCase):
    """Run every SP rank in turn with ulysses' rank/world size patched, then gather."""

    def _sp_run(self, fused, sp, T=0.8):
        import torch
        ul = H.load("verl.utils.ulysses")
        mod = H.dp_actor()
        model = H.tiny_lm(dtype=torch.float64)
        mb = H.micro_batch(batch=3, prompt_len=5, resp_len=7)
        actor = H.make_actor(model, fused=fused, sp=sp)
        saved = (ul.dist, ul._ULYSSES_SEQUENCE_PARALLEL_GROUP, mod.gather_outpus_and_unpad)
        locals_ = {}

        class FakeDist:
            rank = 0

            @staticmethod
            def get_world_size(group=None):
                return sp

            @staticmethod
            def get_rank(group=None):
                return FakeDist.rank

        def capture(x, gather_dim, unpad_dim=None, padding_size=0, **kw):
            locals_.setdefault(FakeDist.rank, []).append(x.detach())
            total = x.shape[0] * sp
            return x.new_zeros(total - padding_size)

        try:
            ul.dist = FakeDist
            ul._ULYSSES_SEQUENCE_PARALLEL_GROUP = object()
            mod.gather_outpus_and_unpad = capture
            for r in range(sp):
                FakeDist.rank = r
                with torch.no_grad():
                    actor._forward_micro_batch(dict(mb), temperature=T)
            # second pass: return the true gathered tensors
            calls = {}

            def gather(x, gather_dim, unpad_dim=None, padding_size=0, **kw):
                k = calls.get(FakeDist.rank, 0)
                calls[FakeDist.rank] = k + 1
                full = torch.cat([locals_[r][k] for r in range(sp)], dim=0)
                return full[:full.shape[0] - padding_size] if padding_size else full

            mod.gather_outpus_and_unpad = gather
            FakeDist.rank = 0
            with torch.no_grad():
                ent, lp = actor._forward_micro_batch(dict(mb), temperature=T)
        finally:
            ul.dist, ul._ULYSSES_SEQUENCE_PARALLEL_GROUP, mod.gather_outpus_and_unpad = saved
        ref_actor = H.make_actor(model, fused=None, sp=1)
        with torch.no_grad():
            ent1, lp1 = ref_actor._forward_micro_batch(dict(mb), temperature=T)
        return (ent, lp), (ent1, lp1)

    def test_sp_2_and_3(self):
        for sp in (2, 3):
            for fused in (None, dict(chunk_size=3)):
                with self.subTest(sp=sp, fused=fused is not None):
                    (e, l), (e1, l1) = self._sp_run(fused, sp)
                    self.assertLess(_maxdiff(l, l1), TOL)
                    self.assertLess(_maxdiff(e, e1), TOL)

    def _sp_grad_run(self, fused, sp, mb, lora=False, T=0.8):
        """Backward rank by rank: the gather returns the other ranks' outputs detached and this
        rank's own output live, so each rank's backward sees exactly the local slice of the
        output gradient (what the Ulysses Gather backward returns). Parameter gradients are
        summed over the ranks and compared with one unsharded stock pass."""
        import torch
        ul = H.load("verl.utils.ulysses")
        mod = H.dp_actor()
        model = H.tiny_lm(dtype=torch.float64, lora_head=lora)
        actor = H.make_actor(model, fused=fused, sp=sp)
        saved = (ul.dist, ul._ULYSSES_SEQUENCE_PARALLEL_GROUP, mod.gather_outpus_and_unpad)
        locals_ = {}
        keeps = {}

        class FakeDist:
            rank = 0

            @staticmethod
            def get_world_size(group=None):
                return sp

            @staticmethod
            def get_rank(group=None):
                return FakeDist.rank

        def capture(x, gather_dim, unpad_dim=None, padding_size=0, **kw):
            locals_.setdefault(FakeDist.rank, []).append(x.detach())
            return x.new_zeros(x.shape[0] * sp - padding_size)

        def loss_of(ent, lp):
            g = torch.Generator().manual_seed(11)
            wlp = torch.randn(lp.shape, generator=g, dtype=lp.dtype)
            return (lp * wlp).sum() + 0.3 * ent.sum()

        try:
            ul.dist = FakeDist
            ul._ULYSSES_SEQUENCE_PARALLEL_GROUP = object()
            mod.gather_outpus_and_unpad = capture
            for r in range(sp):
                FakeDist.rank = r
                with torch.no_grad():
                    actor._forward_micro_batch(dict(mb), temperature=T)
            calls = {}

            def gather(x, gather_dim, unpad_dim=None, padding_size=0, **kw):
                k = calls.get(FakeDist.rank, 0)
                calls[FakeDist.rank] = k + 1
                parts = [x if r == FakeDist.rank else locals_[r][k] for r in range(sp)]
                if k == 0:
                    keeps[FakeDist.rank] = bool(x.requires_grad)
                full = torch.cat(parts, dim=0)
                return full[:full.shape[0] - padding_size] if padding_size else full

            mod.gather_outpus_and_unpad = gather
            model.zero_grad(set_to_none=True)
            for r in range(sp):
                FakeDist.rank = r
                ent, lp = actor._forward_micro_batch(dict(mb), temperature=T, calc_entropy=True, entropy_grad=True)
                loss_of(ent, lp).backward()
            grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        finally:
            ul.dist, ul._ULYSSES_SEQUENCE_PARALLEL_GROUP, mod.gather_outpus_and_unpad = saved
        model.zero_grad(set_to_none=True)
        ref_actor = H.make_actor(model, fused=None, sp=1)
        ent1, lp1 = ref_actor._forward_micro_batch(dict(mb), temperature=T, calc_entropy=True, entropy_grad=True)
        loss_of(ent1, lp1).backward()
        ref = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        return grads, ref, keeps

    def _all_prompt_rank_batch(self):
        # one unpadded sample of 15 tokens, 3 response positions at the end: at SP 2 and 3
        # the first rank's slice holds prompt tokens only, so it keeps zero rows.
        import torch
        g = torch.Generator().manual_seed(5)
        seqlen, resp = 15, 3
        ids = torch.randint(1, 64, (1, seqlen), generator=g)
        return {"input_ids": ids, "attention_mask": torch.ones(1, seqlen, dtype=torch.long),
                "position_ids": torch.arange(seqlen).unsqueeze(0), "responses": ids[:, -resp:]}

    def test_sp_2_and_3_gradients(self):
        for sp in (2, 3):
            for lora in (False, True):
                for name, mb in (("mixed", H.micro_batch(batch=3, prompt_len=5, resp_len=7)),
                                 ("all_prompt_rank", self._all_prompt_rank_batch())):
                    for fused in (None, dict(chunk_size=3)):
                        with self.subTest(sp=sp, lora=lora, batch=name, fused=fused is not None):
                            grads, ref, keeps = self._sp_grad_run(fused, sp, mb, lora=lora)
                            self.assertEqual(set(grads), set(ref))
                            self.assertTrue(all(keeps.values()), keeps)  # every rank's output carries grad
                            for k in ref:
                                self.assertLess(_maxdiff(grads[k], ref[k]) / max(1.0, ref[k].abs().max().item()),
                                                TOL, k)


if __name__ == "__main__":
    unittest.main()
