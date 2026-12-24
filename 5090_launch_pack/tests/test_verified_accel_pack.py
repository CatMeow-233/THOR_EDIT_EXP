"""CPU tests for the opt-in accelerators, including the launcher's tied-head Transformer."""

from __future__ import annotations

import copy
import math
import random
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

PACK = Path(__file__).resolve().parents[1]
if str(PACK) not in sys.path:
    sys.path.insert(0, str(PACK))

from normuon_sr import (  # noqa: E402
    NorMuonSR,
    _dequantize,
    _quantize,
    attach_inplace_grad_step,
    estimate_persistent_bytes_per_param,
    polar_factor,
    stochastic_round_bf16,
)
from run_5090_llm_speed_converged import MiniSwiGLULM  # noqa: E402
from speed_modules import ChunkedLinearCrossEntropy  # noqa: E402
from wsd_ema_doremi import AsyncCPUEMA, DoReMiExp3Mixer, WSDSchedule  # noqa: E402


def tensor_bytes(tensors):
    # Count backing storage, so an accidentally retained padded view also fails.
    stores = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}
    return sum(stores.values())


def state_tensors(opt):
    return [v for s in opt.state.values() for v in s.values() if isinstance(v, torch.Tensor)]


def small_model():
    return MiniSwiGLULM(vocab_size=64, d_model=16, n_heads=2, d_ff=48, n_layers=2).bfloat16()


class TestNorMuon(unittest.TestCase):
    def setUp(self):
        torch.random.default_generator.manual_seed(301)

    def test_sr_adjacent_values_and_mean(self):
        inputs = torch.tensor([1 + 1 / 512, -1 - 3 / 512, 2 + 1 / 128, -4.0, 0.0])
        samples = stochastic_round_bf16(inputs.expand(65536, -1))
        self.assertEqual(samples.dtype, torch.bfloat16)
        delta = (samples.float() - inputs).abs()
        self.assertTrue((delta <= torch.tensor([3 / 512, 3 / 512, 1 / 128, 0, 0])).all())
        torch.testing.assert_close(samples.float().mean(0), inputs, rtol=0, atol=0.00012)
        special = torch.tensor([float("nan"), float("inf"), -float("inf")])
        torch.testing.assert_close(stochastic_round_bf16(special).float(), special, equal_nan=True)

    def test_polar_errors_and_transpose(self):
        left = torch.linalg.qr(torch.randn(32, 16)).Q
        right = torch.linalg.qr(torch.randn(16, 16)).Q
        x = (left * torch.linspace(0.2, 1.0, 16)) @ right.T
        for method, target in (("ns5", 0.213861), ("polar_express_4", 0.068299)):
            u = polar_factor(x, method)
            error = torch.linalg.norm(u.T @ u - torch.eye(16)).item()
            self.assertAlmostEqual(error, target, delta=0.0002)
            torch.testing.assert_close(polar_factor(x.T, method), u.T)
            self.assertEqual(polar_factor(torch.zeros_like(x), method).count_nonzero(), 0)

    def test_matrix_row_normalization_and_no_master_copy(self):
        model = nn.Linear(11, 19).bfloat16()
        p = model.weight
        p.grad = torch.randn_like(p)
        opt = NorMuonSR(model, stochastic_rounding=False, weight_decay=0)
        initial = p.float()
        opt.step()
        m = p.grad.float() * 0.05
        q = polar_factor(0.05 * p.grad.float() + 0.95 * m)
        var = q.square().mean(1, keepdim=True) * 0.05
        corrected = q / (var + 1e-12).sqrt()
        corrected *= q.norm() / corrected.norm()
        expected = (initial - 0.02 * math.sqrt(19 / 11) * corrected).bfloat16()
        self.assertTrue(torch.equal(p, expected))
        self.assertEqual(set(opt.state[p]), {"momentum", "row_var"})
        self.assertEqual(opt.state[p]["momentum"].dtype, torch.bfloat16)
        self.assertTrue(torch.equal(opt.state[p]["momentum"], m.bfloat16()))
        torch.testing.assert_close(opt.state[p]["row_var"], var)
        self.assertNotIn(model.bias, opt.state)

    @patch("normuon_sr._ADAM_TILE", 13)
    def test_embedding_and_vector_match_adamw(self):
        model = nn.Sequential(nn.Embedding(9, 4), nn.LayerNorm(4)).bfloat16()
        opt = NorMuonSR(model, adamw_lr=0.01, stochastic_rounding=False)
        ref = copy.deepcopy(model).float()
        adam = torch.optim.AdamW(ref.parameters(), lr=0.01, betas=(0.9, 0.95), weight_decay=0.1)
        for _ in range(3):
            for p, r in zip(model.parameters(), ref.parameters(), strict=True):
                r.detach().copy_(p)
                p.grad = torch.randn_like(p)
                r.grad = p.grad.float()
            opt.step()
            adam.step()
            for p, r in zip(model.parameters(), ref.parameters(), strict=True):
                self.assertTrue(torch.equal(p, r.bfloat16()))
                self.assertEqual(set(opt.state[p]), {"step", "exp_avg", "exp_avg_sq"})

    def test_block_quantization_error_and_tail(self):
        m = torch.randn(7, 259)
        m[0].zero_()
        m[:, 128:256] *= 1000
        m[:, 256:] *= 1e-4
        codes, scales = _quantize(m)
        self.assertEqual(codes.dtype, torch.int8)
        self.assertEqual(scales.shape, (7, 3))
        self.assertEqual(tensor_bytes([codes, scales]), m.numel() + 7 * 3 * 4)
        reconstructed = _dequantize(codes, scales)
        self.assertTrue(torch.equal(reconstructed[0], m[0]))
        half_step = scales.repeat_interleave(128, 1)[:, :259] * 0.5001
        self.assertTrue(((reconstructed - m).abs() <= half_step).all())
        self.assertLess((reconstructed - m).norm() / m.norm(), 0.01)

    def test_int8_momentum_tracks_fp32_over_multiple_steps(self):
        layer = nn.Linear(259, 15, bias=False).bfloat16()
        p = layer.weight
        opt = NorMuonSR(layer, momentum_dtype="int8_block")
        ref = torch.zeros_like(p, dtype=torch.float32)
        for _ in range(20):
            p.grad = torch.randn_like(p)
            ref.lerp_(p.grad.float(), 0.05)
            opt.step()
            state = opt.state[p]
            m = _dequantize(state["momentum"], state["scale"])
            self.assertLess((m - ref).norm() / ref.norm(), 0.025)

    def test_state_bytes_match_estimate(self):
        model = nn.Sequential(nn.Linear(259, 7), nn.Embedding(3, 7)).bfloat16()
        model[0].bias.requires_grad_(False)
        params = [p for p in model.parameters() if p.requires_grad]
        n = sum(p.numel() for p in params)
        for mode, matrix_bytes in (("bf16", 2 * 7 * 259), ("int8_block", 7 * (259 + 3 * 4))):
            opt = NorMuonSR(model, momentum_dtype=mode)
            for p in params:
                p.grad = torch.randn_like(p)
            opt.step()
            expected = matrix_bytes + 4 * 7 + 8 * 3 * 7
            self.assertEqual(tensor_bytes(state_tensors(opt)), expected)
            for inplace in (True, False):
                actual = (2 if inplace else 4) * n + expected
                estimate = estimate_persistent_bytes_per_param(model, momentum_dtype=mode, inplace=inplace)
                self.assertEqual(estimate, actual / n)

    def test_resume_preserves_mixed_dtypes_and_updates(self):
        for mode in ("bf16", "int8_block"):
            model = small_model()
            opt = NorMuonSR(model, momentum_dtype=mode, stochastic_rounding=False)
            for p in model.parameters():
                p.grad = torch.randn_like(p)
            opt.step()
            restored = copy.deepcopy(model)
            other = NorMuonSR(restored)
            other.load_state_dict(copy.deepcopy(opt.state_dict()))
            for p, q in zip(model.parameters(), restored.parameters(), strict=True):
                torch.testing.assert_close(opt.state[p], other.state[q], rtol=0, atol=0)
                p.grad = q.grad = torch.randn_like(p)
            opt.step()
            other.step()
            torch.testing.assert_close(model.state_dict(), restored.state_dict(), rtol=0, atol=0)

    def test_inplace_matches_batch_step(self):
        x = torch.randint(0, 64, (2, 8))
        for mode in ("bf16", "int8_block"):
            for sr in (False, True):
                a = small_model()
                b = copy.deepcopy(a)
                opts = dict(momentum_dtype=mode, stochastic_rounding=sr, polar_method="polar_express_4")
                standard = NorMuonSR(a, **opts)
                hooked = NorMuonSR(b, **opts)
                with attach_inplace_grad_step(hooked):
                    for _ in range(1 if sr else 3):
                        standard.zero_grad(set_to_none=True)
                        a(x).float().square().mean().backward()
                        standard.step()
                        b(x).float().square().mean().backward()
                        for p, q in zip(a.parameters(), b.parameters(), strict=True):
                            self.assertIsNone(q.grad)
                            # Different backward order assigns SR draws to different elements.
                            torch.testing.assert_close(p, q, rtol=1 / 128 if sr else 0, atol=0)
                            torch.testing.assert_close(standard.state[p], hooked.state[q], rtol=0, atol=0)
                self.assertEqual(hooked.state[b.emb.weight]["step"], 1 if sr else 3)

    def test_live_gradients_and_budget_on_launcher_transformer(self):
        model = MiniSwiGLULM(vocab_size=1280, d_model=64, n_heads=4, d_ff=192, n_layers=6).bfloat16()
        params = list(model.parameters())
        n = sum(p.numel() for p in params)
        self.assertEqual(n, 402240)
        x = torch.randint(0, 1280, (2, 8))

        def grads():
            return [p.grad for p in params if p.grad is not None]

        standard = NorMuonSR(model)
        model(x).float().mean().backward()
        standard.step()
        self.assertEqual(tensor_bytes(grads()), 2 * n)
        standard_bpp = tensor_bytes(params + state_tensors(standard) + grads()) / n
        self.assertEqual(standard_bpp, estimate_persistent_bytes_per_param(model))
        standard.zero_grad(set_to_none=True)
        del standard
        observed = []

        def before_consume(_):
            live = grads()
            observed.append((len(live), tensor_bytes(live)))

        monitors = [p.register_post_accumulate_grad_hook(before_consume) for p in params]
        low = NorMuonSR(model, momentum_dtype="int8_block")
        with attach_inplace_grad_step(low):
            for _ in range(2):  # include a step with all optimizer state already resident
                model(x).float().mean().backward()
                self.assertEqual(grads(), [])
        for handle in monitors:
            handle.remove()
        self.assertEqual(len(observed), 2 * len(params))
        self.assertEqual(max(count for count, _ in observed), 1)
        peak = max(size for _, size in observed)
        self.assertEqual(peak, 2 * max(p.numel() for p in params))
        persistent = tensor_bytes(params + state_tensors(low))
        estimate = estimate_persistent_bytes_per_param(model, momentum_dtype="int8_block", inplace=True)
        self.assertEqual(estimate, persistent / n)
        self.assertLessEqual((persistent + peak) / n, 5.5)
        print(f"参数量 {n}，常规 {standard_bpp:.9f} B/参，原地 {persistent / n:.9f} B/参，"
              f"含最大 .grad {(persistent + peak) / n:.9f} B/参，最大 .grad {peak} B")

    def test_low_vram_with_recomputation_and_shared_embedding(self):
        a = small_model()
        b = copy.deepcopy(a)
        x = torch.randint(0, 64, (2, 8))
        labels = x.roll(-1, 1)
        kwargs = dict(momentum_dtype="int8_block", stochastic_rounding=False)
        standard = NorMuonSR(a, **kwargs)
        low = NorMuonSR(b, **kwargs)
        ce = ChunkedLinearCrossEntropy(chunk_size=5)
        with attach_inplace_grad_step(low):
            for _ in range(2):
                standard.zero_grad(set_to_none=True)
                ce(a.forward_hidden(x), a.lm_head.weight, labels).backward()
                standard.step()
                h = b.emb(x)
                for layer in b.blocks:
                    h = checkpoint(layer, h, use_reentrant=False)
                ce(b.norm_f(h), b.lm_head.weight, labels).backward()
                torch.testing.assert_close(a.state_dict(), b.state_dict(), rtol=0, atol=0)
        self.assertEqual(low.state[b.emb.weight]["step"], 2)

    def test_hook_cleanup_and_guards(self):
        model = nn.Linear(3, 2).bfloat16()
        opt = NorMuonSR(model)
        model.bias.grad = torch.ones_like(model.bias)
        with self.assertRaises(RuntimeError):
            attach_inplace_grad_step(opt)
        opt.zero_grad(set_to_none=True)
        with attach_inplace_grad_step(opt):
            with self.assertRaises(RuntimeError):
                attach_inplace_grad_step(opt)
            with self.assertRaises(RuntimeError):
                opt.step()
        model.weight.sum().backward()
        self.assertIsNotNone(model.weight.grad)
        self.assertFalse(opt.state)

    def test_bad_config_and_sparse_rejected(self):
        with self.assertRaises(ValueError):
            NorMuonSR(nn.Linear(4, 4))
        with self.assertRaises(ValueError):
            NorMuonSR(nn.Embedding(10, 2, sparse=True).bfloat16())
        for kw in (dict(momentum_dtype="int4"), dict(polar_method="wrong"), dict(lr=-1), dict(momentum=1)):
            with self.assertRaises(ValueError):
                NorMuonSR(small_model(), **kw)

    def test_fullgraph_update_kernels(self):
        x = torch.randn(6, 130)

        def kernels(t):
            codes, scales = _quantize(t)
            restored = _dequantize(codes, scales)
            return polar_factor(restored), polar_factor(t, "polar_express_4"), stochastic_round_bf16(t)

        compiled = torch.compile(kernels, backend="aot_eager", fullgraph=True)
        fast = compiled(x)
        torch.testing.assert_close(fast[:2], kernels(x)[:2])
        self.assertEqual(fast[2].dtype, torch.bfloat16)
        self.assertTrue(((fast[2].float() - x).abs() <= x.abs() / 128).all())

    def test_fullgraph_warm_optimizer_step(self):
        for mode in ("int8_block", "bf16"):
            a = nn.Linear(129, 8).bfloat16()
            b = copy.deepcopy(a)
            opts = dict(momentum_dtype=mode, stochastic_rounding=False)
            eager = NorMuonSR(a, **opts)
            other = NorMuonSR(b, **opts)
            for i in range(3):
                for p, q in zip(a.parameters(), b.parameters(), strict=True):
                    p.grad = q.grad = torch.randn_like(p)
                eager.step()
                if i == 0:
                    other.step()
                    compiled = torch.compile(other.step, backend="aot_eager", fullgraph=True)
                else:
                    compiled()
                torch.testing.assert_close(a.state_dict(), b.state_dict(), atol=0, rtol=0)
                for p, q in zip(a.parameters(), b.parameters(), strict=True):
                    # AOT can decompose addcmul. Allow FP32 rounding only for the moments and scales.
                    for key, value in eager.state[p].items():
                        fp32 = isinstance(value, torch.Tensor) and value.dtype == torch.float32
                        torch.testing.assert_close(
                            value, other.state[q][key], atol=1e-8 if fp32 else 0, rtol=1e-6 if fp32 else 0
                        )


class TestTrainingPolicies(unittest.TestCase):
    def test_wsd_plateau_and_decay(self):
        for kind, middle in (("linear", 0.75), ("cosine", 0.5 + math.sqrt(2) / 4), ("1-sqrt", 0.5)):
            schedule = WSDSchedule(100, warmup_steps=10, decay=kind, min_lr_ratio=0.1)
            self.assertEqual([schedule(i) for i in (0, 5, 10, 80, 100, 101)], [0, 0.5, 1, 1, 0.1, 0.1])
            self.assertAlmostEqual(schedule(85), 0.1 + 0.9 * middle)
            self.assertTrue(all(schedule(i + 1) < schedule(i) for i in range(80, 100)))
        for kw in (dict(warmup_steps=81), dict(decay_fraction=0), dict(decay="unknown")):
            with self.assertRaises(ValueError):
                WSDSchedule(100, **kw)

    def test_async_ema_snapshot_order_and_storage(self):
        for dtype in (torch.float32, torch.bfloat16):
            model = nn.Linear(2, 2, bias=False).bfloat16()
            p = model.weight
            with torch.no_grad():
                p.zero_()
            with AsyncCPUEMA(model, decay=0.75, dtype=dtype) as ema:
                for value in (4.0, 5.0, 10.0):
                    with torch.no_grad():
                        p.fill_(value)
                    ema.update(model)
                with torch.no_grad():
                    p.fill_(999)
                self.assertEqual(ema.shadow["weight"].dtype, dtype)
                self.assertTrue(torch.equal(ema.shadow["weight"], torch.full_like(p, 4)))
                self.assertTrue(all(t.device.type == "cpu" for t in [*ema.shadow.values(), *ema._snapshot.values()]))
                self.assertNotEqual(p.data_ptr(), ema.shadow["weight"].data_ptr())
                self.assertTrue((p == 999).all())
                saved = ema.state_dict()
                ema.update(model)
            self.assertTrue((saved["weight"] == 4).all())
            self.assertFalse(torch.equal(ema.shadow["weight"], saved["weight"]))
            with self.assertRaises(RuntimeError):
                ema.update(model)

    def test_exp3_simplex_floor_and_hard_domain(self):
        for seed in (101, 102, 300):
            rng = random.Random(seed)
            mixer = DoReMiExp3Mixer(3, eta=0.05, floor_weight=0.06)
            initial = mixer.weights[2]
            self.assertAlmostEqual(initial, 1 / 3)
            samples = []
            for _ in range(600):
                domain = rng.choices(range(3), weights=mixer.weights)[0]
                samples.append(domain)
                weights = mixer.update(domain, (1, 1, 5)[domain])
                self.assertAlmostEqual(sum(weights), 1)
                self.assertGreaterEqual(min(weights), 0.06)
            self.assertGreater(mixer.weights[2], 2 * initial)
            self.assertGreater(samples[-300:].count(2) / 300, 2 * initial)
            self.assertTrue(1 < mixer.reference_loss < 5)

    def test_exp3_equal_losses_and_invalid_feedback(self):
        mixer = DoReMiExp3Mixer(2)
        for i in range(100):
            self.assertEqual(mixer.update(i % 2, 3.0), (0.5, 0.5))
        for domain, loss in ((-1, 1), (2, 1), (0, float("nan"))):
            with self.assertRaises(ValueError):
                mixer.update(domain, loss)
        self.assertEqual(mixer.weights, (0.5, 0.5))
        with self.assertRaises(ValueError):
            DoReMiExp3Mixer(1)
        with self.assertRaises(ValueError):
            DoReMiExp3Mixer(4, floor_weight=0.26)


if __name__ == "__main__":
    unittest.main()
