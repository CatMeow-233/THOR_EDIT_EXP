# -*- coding: utf-8 -*-
"""
V3: verl/utils/chunked_logprob.py against FP64 oracles, plus memory properties.

- values and gradients (hidden, weight, bias, through log-prob and entropy) equal
  log_softmax(h @ W^T + b) / T to < 1e-12 in FP64;
- bytes kept for backward are O(n * d), not O(n * V);
- the backward allocates exactly one [V, d] tensor (the dW buffer);
- no tensor of n * V elements is ever produced, forward or backward;
- the generic (non-Linear head) path, a frozen head, CPU autocast and
  torch.compile give the same results.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _harness as H  # noqa: E402

HAS_TORCH = H.has_module("torch")


def _oracle(h, W, b, y, T):
    import torch
    z = h @ W.t()
    if b is not None:
        z = z + b
    z = z / T
    ls = torch.log_softmax(z, dim=-1)
    lp = ls.gather(1, y.unsqueeze(1)).squeeze(1)
    ent = -(ls.exp() * ls).sum(-1)
    return lp, ent


def _leaves(n, d, V, bias, dtype, seed=0):
    import torch
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(n, d, generator=g, dtype=dtype).requires_grad_()
    W = (torch.randn(V, d, generator=g, dtype=dtype) * 0.5).requires_grad_()
    b = torch.randn(V, generator=g, dtype=dtype).requires_grad_() if bias else None
    y = torch.randint(0, V, (n,), generator=g)
    return h, W, b, y


class _Record:
    """TorchDispatchMode that records every op output (numel, storage, whether it aliases an input)."""

    def __init__(self):
        import torch
        from torch.utils._python_dispatch import TorchDispatchMode

        rec = self

        class Mode(TorchDispatchMode):

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                out = func(*args, **kwargs)
                ins = set()
                for a in list(args) + list(kwargs.values()):
                    for t in (a if isinstance(a, (list, tuple)) else [a]):
                        if isinstance(t, torch.Tensor):
                            ins.add(t.untyped_storage().data_ptr())
                outs = out if isinstance(out, (list, tuple)) else [out]
                for t in outs:
                    if isinstance(t, torch.Tensor):
                        new = t.untyped_storage().data_ptr() not in ins
                        rec.events.append((str(func), t.numel(), new))
                return out

        self.events = []
        self.mode = Mode()


@unittest.skipUnless(HAS_TORCH, "needs torch (CPU)")
class TestChunkedLinearLogprob(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.cl = H.load("verl.utils.chunked_logprob")

    def _check(self, n, d, V, T, chunk, bias, ent_grad):
        import torch
        h, W, b, y = _leaves(n, d, V, bias, torch.float64, seed=n * 7 + chunk)
        g = torch.Generator().manual_seed(3)
        g1 = torch.randn(n, generator=g, dtype=torch.float64)
        g2 = torch.randn(n, generator=g, dtype=torch.float64)
        lp, ent = self.cl.chunked_linear_logprob(h, W, b, y, T, chunk, True, ent_grad)
        loss = (lp * g1).sum() + ((ent * g2).sum() if ent_grad else 0.0)
        loss.backward()
        got = [t.grad.clone() for t in (h, W, b) if t is not None]
        for t in (h, W, b):
            if t is not None:
                t.grad = None
        lpr, entr = _oracle(h, W, b, y, T)
        ((lpr * g1).sum() + ((entr * g2).sum() if ent_grad else 0.0)).backward()
        ref = [t.grad for t in (h, W, b) if t is not None]
        self.assertLess((lp - lpr).abs().max().item(), 1e-12)
        self.assertLess((ent - entr).abs().max().item(), 1e-12)
        for a, r in zip(got, ref):
            self.assertLess((a - r).abs().max().item(), 1e-12)
        if not ent_grad:
            self.assertFalse(ent.requires_grad)

    def test_fp64_oracle_values_and_gradients(self):
        for T in (1.0, 0.7):
            for chunk in (1, 7, 37, 100):
                for bias in (False, True):
                    for ent_grad in (False, True):
                        with self.subTest(T=T, chunk=chunk, bias=bias, ent_grad=ent_grad):
                            self._check(37, 8, 50, T, chunk, bias, ent_grad)

    def test_empty_selection(self):
        import torch
        h, W, b, y = _leaves(0, 8, 20, False, torch.float64)
        lp, ent = self.cl.chunked_linear_logprob(h, W, None, y, 1.0, 4, True, False)
        self.assertEqual(lp.shape, (0,))
        lp.sum().backward()
        self.assertEqual(float(W.grad.abs().sum()), 0.0)

    def test_module_path_empty_selection_stays_connected(self):
        # Ulysses: a rank whose slice holds only prompt tokens keeps zero rows. The module-head
        # result must still carry autograd history to hidden and to the head parameters.
        import torch
        from torch import nn

        class LoraHead(nn.Module):
            def __init__(self):
                super().__init__()
                self.base = nn.Linear(8, 20, bias=False).double()
                self.a = nn.Linear(8, 2, bias=False).double()
                self.b = nn.Linear(2, 20, bias=False).double()

            def forward(self, x):
                return self.base(x) + self.b(self.a(x))

        head = LoraHead()
        h = torch.randn(0, 8, dtype=torch.float64, requires_grad=True)
        y = torch.zeros(0, dtype=torch.long)
        for ent_grad in (False, True):
            with self.subTest(ent_grad=ent_grad):
                head.zero_grad(set_to_none=True)
                h.grad = None
                lp, ent = self.cl.chunked_module_logprob(head.forward, h, y, 1.0, 4, True, ent_grad)
                self.assertEqual(lp.shape, (0,))
                self.assertTrue(lp.requires_grad)
                self.assertEqual(ent.requires_grad, ent_grad)
                (lp.sum() + (ent.sum() if ent_grad else 0.0)).backward()
                for p in head.parameters():
                    self.assertIsNotNone(p.grad)
                    self.assertEqual(float(p.grad.abs().sum()), 0.0)
        with torch.no_grad():
            lp, ent = self.cl.chunked_module_logprob(head.forward, h, y, 1.0, 4, True, False)
        self.assertEqual((lp.shape, ent.shape), ((0,), (0,)))

    def test_tf32_only_around_fp32_buffer_gemm_on_cuda(self):
        import types
        import torch
        cl = self.cl
        prev = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            cuda_fp32 = types.SimpleNamespace(is_cuda=True, dtype=torch.float32)
            for dw, cdt, expect in ((cuda_fp32, torch.bfloat16, True), (cuda_fp32, torch.float16, True),
                                    (cuda_fp32, torch.float32, False),
                                    (types.SimpleNamespace(is_cuda=False, dtype=torch.float32), torch.bfloat16, False),
                                    (types.SimpleNamespace(is_cuda=True, dtype=torch.bfloat16), torch.bfloat16, False)):
                with self.subTest(dw=dw, cdt=cdt):
                    with cl._tf32_for_exact_16bit_operands(dw, cdt):
                        self.assertIs(torch.backends.cuda.matmul.allow_tf32, expect)
                    self.assertIs(torch.backends.cuda.matmul.allow_tf32, False)
            with self.assertRaises(RuntimeError):
                with cl._tf32_for_exact_16bit_operands(cuda_fp32, torch.bfloat16):
                    raise RuntimeError("x")
            self.assertIs(torch.backends.cuda.matmul.allow_tf32, False)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev

    def test_16bit_values_are_exact_in_tf32(self):
        # TF32 keeps the FP32 exponent and 10 mantissa bits: rounding an FP32 that holds a
        # BF16 or FP16 value to TF32 (round to nearest even on the 13 dropped bits) changes nothing.
        import torch
        g = torch.Generator().manual_seed(0)
        for dt in (torch.bfloat16, torch.float16):
            x = (torch.randn(1 << 16, generator=g) * 30).to(dt).float()
            x = torch.cat([x, torch.tensor([6.0e-8, -6.0e-8, 65504.0], dtype=dt).float()])
            bits = x.view(torch.int32)
            low = bits & 0x1FFF
            self.assertEqual(int((low != 0).sum()), 0, dt)

    def test_frozen_head_gets_no_weight_grad(self):
        import torch
        h, W, b, y = _leaves(20, 8, 30, False, torch.float64)
        W.requires_grad_(False)
        lp, _ = self.cl.chunked_linear_logprob(h, W, None, y, 1.0, 6)
        lp.sum().backward()
        h2 = h.detach().clone().requires_grad_()
        _oracle(h2, W, None, y, 1.0)[0].sum().backward()
        self.assertIsNone(W.grad)
        self.assertLess((h.grad - h2.grad).abs().max().item(), 1e-12)

    def test_saved_bytes_are_not_n_by_v(self):
        """saved_tensors_hooks byte count: stock keeps >= one [n, V]; fused keeps O(n * d)."""
        import torch
        n, d, V, chunk = 512, 16, 2048, 64
        h, W, b, y = _leaves(n, d, V, False, torch.float32)
        param_ptr = W.untyped_storage().data_ptr()

        def saved(fn):
            seen = {}

            def pack(t):
                ptr = t.untyped_storage().data_ptr()
                if ptr != param_ptr:
                    seen[ptr] = t.untyped_storage().nbytes()
                return t

            with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                out = fn()
            return sum(seen.values()), out

        stock_bytes, _ = saved(lambda: torch.log_softmax(h @ W.t(), -1).gather(1, y[:, None]))
        fused_bytes, _ = saved(lambda: self.cl.chunked_linear_logprob(h, W, None, y, 1.0, chunk)[0])
        nv = n * V * 4
        print(f"\n[saved for backward] n={n} d={d} V={V} chunk={chunk} fp32: "
              f"stock {stock_bytes / 2**20:.3f} MiB ({stock_bytes / nv:.2f} x [n,V]), "
              f"fused {fused_bytes / 2**20:.3f} MiB ({fused_bytes / nv:.4f} x [n,V])")
        self.assertGreaterEqual(stock_bytes, nv)
        self.assertLessEqual(fused_bytes, n * d * 4 + n * (8 + 4) + 4096)

    def test_backward_allocates_one_vd_buffer_and_never_n_by_v(self):
        import torch
        n, d, V, chunk = 256, 8, 512, 32
        h, W, b, y = _leaves(n, d, V, False, torch.float32)
        rec_f, rec_b = _Record(), _Record()
        with rec_f.mode:
            lp, ent = self.cl.chunked_linear_logprob(h, W, None, y, 0.8, chunk, True, True)
            loss = lp.sum() + 0.1 * ent.sum()
        with rec_b.mode:
            loss.backward()
        vd_new = [e for e in rec_b.events if e[1] == V * d and e[2]]
        biggest = max(e[1] for e in rec_f.events + rec_b.events)
        print(f"\n[backward] new [V,d] allocations: {len(vd_new)} ({[e[0] for e in vd_new]}); "
              f"largest op output {biggest} elements vs n*V={n * V}, chunk*V={chunk * V}")
        self.assertEqual(len(vd_new), 1)
        self.assertLessEqual(biggest, max(chunk * V, V * d, n * d))

        # control: plain autograd over per-chunk F.linear produces one [V, d] gradient per chunk
        W.grad = None
        rec_c = _Record()
        lps = [torch.log_softmax(h[s:s + chunk] @ W.t(), -1).gather(1, y[s:s + chunk, None])
               for s in range(0, n, chunk)]
        loss_c = torch.cat(lps).sum()
        with rec_c.mode:
            loss_c.backward()
        self.assertGreater(len([e for e in rec_c.events if e[1] == V * d and e[2]]), 1)

    def test_generic_module_path_matches_oracle(self):
        import torch
        from torch import nn
        h, W, b, y = _leaves(29, 8, 40, True, torch.float64)
        lin = nn.Linear(8, 40).double()
        with torch.no_grad():
            lin.weight.copy_(W)
            lin.bias.copy_(b)
        lp, ent = self.cl.chunked_module_logprob(lin.forward, h, y, 0.9, 5, True, True)
        (lp.sum() + ent.sum()).backward()
        g = [h.grad.clone(), lin.weight.grad.clone(), lin.bias.grad.clone()]
        h.grad = None
        lpr, entr = _oracle(h, W, b, y, 0.9)
        (lpr.sum() + entr.sum()).backward()
        self.assertLess((lp - lpr).abs().max().item(), 1e-12)
        self.assertLess((ent - entr).abs().max().item(), 1e-12)
        for a, r in zip(g, [h.grad, W.grad, b.grad]):
            self.assertLess((a - r).abs().max().item(), 1e-12)

    def test_cpu_autocast_backward_uses_forward_dtype(self):
        """Autocast is off in the backward thread; the recompute must still use bf16."""
        import torch
        n, d, V = 64, 16, 100
        h, W, _, y = _leaves(n, d, V, False, torch.float32)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            lp, _ = self.cl.chunked_linear_logprob(h, W, None, y, 1.0, 16)
        lp.sum().backward()
        g_fused = [h.grad.clone(), W.grad.clone()]
        h.grad = None
        W.grad = None
        with torch.autocast("cpu", dtype=torch.bfloat16):
            z = h @ W.t()  # bf16 under autocast, like the stock nn.Linear
        lpr = torch.log_softmax(z.float(), -1).gather(1, y[:, None]).squeeze(1)
        lpr.sum().backward()
        dlp = (lp - lpr).abs().max().item()
        dg = [((a - r).abs().max() / r.abs().max()).item() for a, r in zip(g_fused, [h.grad, W.grad])]
        print(f"\n[cpu autocast bf16] logprob max|diff| {dlp:.3e}, grad rel max|diff| h {dg[0]:.3e} W {dg[1]:.3e}")
        self.assertLess(dlp, 1e-5)
        # measured here: h 0.0, W 2.8e-3; recomputing in FP32 in backward gave h 1.1e-2, W 8.8e-3
        self.assertLess(dg[0], 1e-3)
        self.assertLess(dg[1], 5e-3)

    def test_bf16_against_stock_bf16_logits(self):
        """bf16 inputs: fused vs stock (bf16 logits, FP32 log-softmax) on the same rows."""
        import torch
        n, d, V = 256, 64, 4000
        g = torch.Generator().manual_seed(5)
        h = (torch.randn(n, d, generator=g)).bfloat16().requires_grad_()
        W = (torch.randn(V, d, generator=g) * 0.3).bfloat16().requires_grad_()
        y = torch.randint(0, V, (n,), generator=g)
        lp, _ = self.cl.chunked_linear_logprob(h, W, None, y, 1.0, 64)
        lp.sum().backward()
        gf = [h.grad.float().clone(), W.grad.float().clone()]
        h.grad = None
        W.grad = None
        lps = torch.log_softmax((h @ W.t()).float(), -1).gather(1, y[:, None]).squeeze(1)
        lps.sum().backward()
        dlp = (lp - lps).abs().max().item()
        dg = [((a - r.float()).abs().max() / r.float().abs().max()).item() for a, r in zip(gf, [h.grad, W.grad])]
        print(f"\n[bf16 vs stock bf16] logprob max|diff| {dlp:.3e}, grad rel max|diff| h {dg[0]:.3e} W {dg[1]:.3e}")
        self.assertLess(dlp, 1e-4)
        self.assertLess(max(dg), 2e-2)

    def test_torch_compile_aot_eager(self):
        import torch
        h, W, b, y = _leaves(33, 8, 40, False, torch.float64)

        def f(h, W, y):
            lp, ent = self.cl.chunked_linear_logprob(h, W, None, y, 0.7, 8, True, False)
            return lp.sum() + 0.0 * ent.sum()

        cf = torch.compile(f, backend="aot_eager")
        out = cf(h, W, y)
        out.backward()
        g = [h.grad.clone(), W.grad.clone()]
        h.grad = None
        W.grad = None
        _oracle(h, W, None, y, 0.7)[0].sum().backward()
        self.assertLess(abs(out.item() - _oracle(h, W, None, y, 0.7)[0].sum().item()), 1e-11)
        for a, r in zip(g, [h.grad, W.grad]):
            self.assertLess((a - r).abs().max().item(), 1e-12)



@unittest.skipUnless(HAS_TORCH, "needs torch (CPU)")
class TestDwBufferPrecision(unittest.TestCase):
    """BF16 head: the dW error of the fused path must not grow with n / chunk_size.

    A BF16 dW buffer is rounded once per chunk (64 times here); the stock path rounds
    once. Measured here (Frobenius relative error against an FP64 oracle on the same
    BF16 inputs, n=4096, d=16, V=500, chunk 64): stock 1.87e-3, default buffer 1.87e-3,
    BF16 buffer ('weight') 8.88e-3.
    """

    @classmethod
    def setUpClass(cls):
        cls.cl = H.load("verl.utils.chunked_logprob")

    def _errors(self, n=4096, d=16, V=500, chunk=64):
        import torch
        g = torch.Generator().manual_seed(5)
        h = torch.randn(n, d, generator=g, dtype=torch.float64).bfloat16()
        W = (torch.randn(V, d, generator=g, dtype=torch.float64) * 0.3).bfloat16().requires_grad_()
        y = torch.randint(0, V, (n,), generator=g)
        Wr = W.detach().double().requires_grad_()
        torch.log_softmax(h.double() @ Wr.t(), -1).gather(1, y[:, None]).sum().backward()
        ref = Wr.grad

        def err(a):
            return ((a.double() - ref).norm() / ref.norm()).item()

        W.grad = None
        torch.log_softmax((h @ W.t()).float(), -1).gather(1, y[:, None]).sum().backward()
        out = {"stock": err(W.grad)}
        for name, acc in (("default", None), ("weight", "weight"), ("fp32", torch.float32)):
            W.grad = None
            lp, _ = self.cl.chunked_linear_logprob(h, W, None, y, 1.0, chunk, accum_dtype=acc)
            lp.sum().backward()
            self.assertEqual(W.grad.dtype, torch.bfloat16)
            out[name] = err(W.grad)
        return out

    def test_default_buffer_error_matches_stock_at_64_chunks(self):
        e = self._errors()
        print("\n[dW BF16, 64 chunks] rel. Frobenius error vs FP64: " +
              ", ".join(f"{k} {v:.3e}" for k, v in e.items()))
        self.assertLessEqual(e["default"], 1.1 * e["stock"])
        self.assertLessEqual(e["fp32"], 1.1 * e["stock"])
        # the per-chunk rounding of a BF16 buffer is visible at this chunk count
        self.assertGreater(e["weight"], 2.0 * e["stock"])

    def test_default_buffer_dtype(self):
        import torch
        self.assertIs(self.cl._dw_dtype(None, torch.bfloat16), torch.float32)
        self.assertIs(self.cl._dw_dtype(None, torch.float16), torch.float32)
        self.assertIs(self.cl._dw_dtype(None, torch.float32), torch.float32)
        self.assertIs(self.cl._dw_dtype(None, torch.float64), torch.float64)
        self.assertIs(self.cl._dw_dtype("weight", torch.bfloat16), torch.bfloat16)


@unittest.skipUnless(HAS_TORCH, "needs torch (CPU)")
class TestPassthroughModelTypes(unittest.TestCase):
    """The patched head's output goes through the model forward: refuse models that change it."""

    @classmethod
    def setUpClass(cls):
        cls.cl = H.load("verl.utils.chunked_logprob")

    def _spec(self, n):
        import torch
        return self.cl.FusedLogprobSpec(labels=torch.zeros(n, dtype=torch.long), keep=torch.ones(n, dtype=torch.bool),
                                        temperature=1.0)

    def test_qwen2_accepted_and_others_refused(self):
        import torch
        for mt in ("qwen2", "llama"):
            model = H.tiny_lm(model_type=mt)
            with self.cl.patched_lm_head(model, self._spec(3)):
                out = model(input_ids=torch.ones(1, 3, dtype=torch.long)).logits
            self.assertEqual(tuple(out.shape), (1, 3, 2))
        for mt in ("gemma2", "cohere", "granite", None):
            model = H.tiny_lm(model_type=mt)
            with self.subTest(model_type=mt):
                with self.assertRaises(ValueError):
                    with self.cl.patched_lm_head(model, self._spec(3)):
                        pass
                # the head is left unpatched
                self.assertNotIn("forward", model.lm_head.__dict__)


if __name__ == "__main__":
    unittest.main()
