# -*- coding: utf-8 -*-
"""
V1 regression tests.

1. actor.entropy_no_grad_if_coeff_zero: with entropy_coeff == 0, the real
   update_policy (dp_actor.py, real core_algos.compute_policy_loss) gives
   bit-identical gradients and pg_loss with the switch on and off, the
   entropy_loss metric is still reported (same value), and the entropy is no
   longer in the autograd graph. With entropy_coeff != 0 the switch does nothing.
2. compute_log_prob asks _forward_micro_batch for no entropy, and its log-probs
   are bit-identical to the ones computed with the entropy.
3. Temperature 1.0: skipping logits.div_(1.0) is bit-identical (values and grads).
4. trainer.reuse_first_reward (verl/trainer/ppo/reward_reuse.py): order of calls
   with mocks. The rows through the trainer's filters, concat and reorder are in
   test_reward_reuse_rows.py.
5. No logits.div_ at temperature 1.0 (counted with a patched Tensor.div_).
"""
import ast
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _harness as H  # noqa: E402

HAS_TORCH = H.has_module("torch")


class FakeTD(dict):
    """The parts of a TensorDict that update_policy / compute_log_prob use."""

    def __init__(self, d):
        super().__init__(d)
        self.batch_size = [next(iter(d.values())).shape[0]]

    def __getitem__(self, key):
        if isinstance(key, slice):
            return FakeTD({k: v[key] for k, v in self.items()})
        return super().__getitem__(key)

    def split(self, n):
        B = self.batch_size[0]
        return [FakeTD({k: v[i:i + n] for k, v in self.items()}) for i in range(0, B, n)]

    def cuda(self):
        return self


class FakeData:

    def __init__(self, td, meta):
        self.batch, self.meta_info, self.non_tensor_batch = td, meta, {}

    def select(self, batch_keys=None, non_tensor_batch_keys=None):
        return FakeData(FakeTD({k: self.batch[k] for k in batch_keys}), self.meta_info)


class RecordingOptimizer:
    """Records the gradients at every step and does not change the parameters."""

    def __init__(self, params):
        self.params = list(params)
        self.steps = []

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None

    def step(self):
        self.steps.append([None if p.grad is None else p.grad.detach().clone() for p in self.params])


def _ppo_data(vocab=64, batch=4, seed=3):
    import torch
    mb = H.micro_batch(batch=batch, prompt_len=5, resp_len=6, vocab=vocab, seed=seed)
    g = torch.Generator().manual_seed(seed)
    R = mb["responses"].shape[1]
    td = dict(mb)
    td["tool_output_masks"] = (torch.rand(batch, R, generator=g) > 0.2).long()
    td["pass_optim_mask"] = torch.ones(batch, R, dtype=torch.long)
    td["old_log_probs"] = -torch.rand(batch, R, generator=g, dtype=torch.float64) * 3
    td["advantages"] = torch.randn(batch, R, generator=g, dtype=torch.float64)
    return FakeData(FakeTD(td), {"temperature": 1.0})


def _update(model, switch, coeff, fused=None, data=None, **settings):
    actor = H.make_actor(model, fused=fused, entropy_no_grad=switch)
    actor.config.update(dict(update_steps_per_round=2, ppo_mini_batch_size=2, ppo_epochs=1, use_dynamic_bsz=False,
                             ppo_micro_batch_size_per_gpu=1, clip_ratio=0.2, clip_ratio_low=0.2,
                             clip_ratio_high=0.28, clip_ratio_c=3.0, loss_agg_mode="token-mean",
                             grpo_select_alpha=0.01, entropy_coeff=coeff, use_kl_loss=False, grad_clip=1.0))
    actor.config.update(settings)
    opt = RecordingOptimizer(model.parameters())
    actor.actor_optimizer = opt
    seen = []
    real = actor._forward_micro_batch

    def spy(*a, **kw):
        ent, lp = real(*a, **kw)
        seen.append(ent.requires_grad)
        return ent, lp

    actor._forward_micro_batch = spy
    metrics = actor.update_policy(_ppo_data() if data is None else data)
    return opt.steps, metrics, seen


@unittest.skipUnless(HAS_TORCH, "needs torch (CPU)")
class TestEntropySwitch(unittest.TestCase):

    def _bitwise_same(self, a, b):
        self.assertEqual(len(a), len(b))
        for sa, sb in zip(a, b):
            for ga, gb in zip(sa, sb):
                self.assertTrue(torch_equal(ga, gb))

    def test_uneven_minibatches_process_every_row_once(self):
        import torch
        for rows, steps, expected in [(5, 2, 2), (3, 40, 3), (5, None, 3)]:
            with self.subTest(rows=rows, steps=steps):
                grads, metrics, seen = _update(H.tiny_lm(dtype=torch.float64), True, 0,
                                               data=_ppo_data(batch=rows), update_steps_per_round=steps)
                self.assertEqual(len(seen), rows)
                self.assertEqual(len(grads), expected)
                self.assertEqual(metrics["actor/update_steps"], [expected])

    def test_dynamic_microbatch_weight_uses_row_count(self):
        from unittest.mock import patch
        import torch
        model = H.tiny_lm(dtype=torch.float64)
        data = _ppo_data(batch=5)
        settings = dict(data=data, update_steps_per_round=1, ppo_micro_batch_size_per_gpu=2)
        fixed, _, _ = _update(model, True, 0, **settings)
        # Force the same [2, 2, 1] split on both paths so gradients must agree.
        def split(batch, max_token_len):
            return batch.split(2), None
        with patch.object(H.dp_actor(), "rearrange_micro_batches", split):
            dynamic, _, _ = _update(model, True, 0, **settings, use_dynamic_bsz=True,
                                     ppo_max_token_len_per_gpu=32)
        self._bitwise_same(fixed, dynamic)

    def test_padding_only_rank_keeps_zero_gradients_finite(self):
        import torch
        for mode in ("token-mean", "seq-mean-token-sum", "seq-mean-token-mean", "seq-mean-token-sum-norm"):
            data = _ppo_data()
            data.batch["pass_optim_mask"].zero_()
            grads, metrics, _ = _update(H.tiny_lm(dtype=torch.float64), False, 0.2, data=data, loss_agg_mode=mode)
            for step in grads:
                self.assertTrue(any(g is not None for g in step))
                self.assertTrue(all(g is None or torch.equal(g, torch.zeros_like(g)) for g in step))
            self.assertTrue(all(torch.isfinite(torch.as_tensor(values)).all() for values in metrics.values()))

    def test_coeff_zero_bitwise_identical_and_metric_kept(self):
        import torch
        for dtype in (torch.float64, torch.float32):
            for fused in (None, dict(chunk_size=4)):
                with self.subTest(dtype=dtype, fused=fused is not None):
                    model = H.tiny_lm(dtype=dtype)
                    s_off, m_off, seen_off = _update(model, False, 0.0, fused)
                    s_on, m_on, seen_on = _update(model, True, 0.0, fused)
                    self._bitwise_same(s_off, s_on)
                    self.assertEqual(m_off["actor/pg_loss"], m_on["actor/pg_loss"])
                    self.assertEqual(m_off["actor/entropy_loss"], m_on["actor/entropy_loss"])
                    self.assertTrue(all(seen_off))
                    self.assertFalse(any(seen_on))

    def test_nonzero_coeff_unchanged_by_switch(self):
        model = H.tiny_lm()
        import torch
        model = model.double()
        s_off, m_off, seen_off = _update(model, False, 0.01)
        s_on, m_on, seen_on = _update(model, True, 0.01)
        self._bitwise_same(s_off, s_on)
        self.assertTrue(all(seen_on))


def torch_equal(a, b):
    import torch
    if a is None or b is None:
        return a is None and b is None
    return torch.equal(a, b)


@unittest.skipUnless(HAS_TORCH, "needs torch (CPU)")
class TestComputeLogProbAndTemperature(unittest.TestCase):

    def test_compute_log_prob_skips_entropy_bit_identically(self):
        import torch
        model = H.tiny_lm(dtype=torch.float32)
        for fused in (None, dict(chunk_size=4)):
            actor = H.make_actor(model, fused=fused)
            calls = []
            real = actor._forward_micro_batch

            def spy(*a, **kw):
                calls.append(kw.get("calc_entropy", True))
                return real(*a, **kw)

            actor._forward_micro_batch = spy
            data = _ppo_data()
            data.meta_info.update(micro_batch_size=2, use_dynamic_bsz=False, temperature=0.9)
            out = actor.compute_log_prob(data)
            self.assertEqual(calls, [False, False])
            with torch.no_grad():
                ref = torch.cat([real(dict(mb), temperature=0.9)[1] for mb in data.batch.split(2)])
            self.assertTrue(torch.equal(out, ref))

    def test_temperature_one_skip_is_bitwise(self):
        """The stock rmpad path with T=1.0 equals the old code (with div_(1.0))."""
        import torch
        import verl.utils.torch_functional as verl_F
        mod = H.dp_actor()
        for dtype in (torch.float32, torch.bfloat16):
            model = H.tiny_lm(dtype=dtype)
            mb = H.micro_batch()
            actor = H.make_actor(model)
            model.zero_grad(set_to_none=True)
            ent, lp = actor._forward_micro_batch(dict(mb), temperature=1.0)
            (lp.float().sum() + ent.float().sum()).backward()
            g_new = [p.grad.clone() for p in model.parameters()]
            # old code path, written out
            model.zero_grad(set_to_none=True)
            ids, attn = mb["input_ids"], mb["attention_mask"]
            bsz, seqlen = ids.shape
            R = mb["responses"].shape[1]
            ids_rmpad, idx, *_ = mod.unpad_input(ids.unsqueeze(-1), attn)
            ids_rmpad = ids_rmpad.transpose(0, 1)
            rolled = torch.roll(ids_rmpad, shifts=-1, dims=1).squeeze(0)
            logits = model(input_ids=ids_rmpad).logits.squeeze(0)
            logits.div_(1.0)
            e = verl_F.entropy_from_logits(logits)
            l = verl_F.logprobs_from_logits(logits=logits, labels=rolled)
            e = mod.pad_input(e.unsqueeze(-1), idx, bsz, seqlen).squeeze(-1)[:, -R - 1:-1]
            l = mod.pad_input(l.unsqueeze(-1), idx, bsz, seqlen).squeeze(-1)[:, -R - 1:-1]
            (l.float().sum() + e.float().sum()).backward()
            g_old = [p.grad.clone() for p in model.parameters()]
            self.assertTrue(torch.equal(lp.detach(), l.detach()))
            self.assertTrue(torch.equal(ent.detach(), e.detach()))
            for a, b in zip(g_new, g_old):
                self.assertTrue(torch.equal(a, b))

    def test_no_logits_division_at_temperature_one(self):
        """Counts Tensor.div_ calls on the [.., vocab] logits: 0 at T=1.0, 1 at T=0.7 (both stock layouts)."""
        import torch
        from unittest import mock
        V = 64
        real_div_ = torch.Tensor.div_
        for rmpad in (True, False):
            for T, expect in ((1.0, 0), (0.7, 1)):
                with self.subTest(rmpad=rmpad, T=T):
                    actor = H.make_actor(H.tiny_lm(vocab=V, dtype=torch.float32))
                    actor.use_remove_padding = rmpad
                    calls = []

                    def counting_div_(self_, *a, **k):
                        if self_.dim() >= 2 and self_.shape[-1] == V:
                            calls.append(a)
                        return real_div_(self_, *a, **k)

                    with mock.patch.object(torch.Tensor, "div_", counting_div_):
                        ent, lp = actor._forward_micro_batch(dict(H.micro_batch(vocab=V)), temperature=T)
                    self.assertEqual(len(calls), expect)
                    self.assertTrue(torch.isfinite(lp).all())


# ---------------------------------------------------------------------------
# reward reuse
# ---------------------------------------------------------------------------


class _Batch:

    def __init__(self, batch, log):
        self.batch, self.log = batch, log

    def union(self, other):
        self.log.append("union")
        self.batch.update(other)
        return self


@unittest.skipUnless(HAS_TORCH, "needs torch (CPU)")
class TestRewardReuse(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.rr = H.load("verl.trainer.ppo.reward_reuse")

    def _batch(self, log, with_scores=True):
        import torch
        b = {"responses": torch.zeros(3, 4, dtype=torch.long)}
        if with_scores:
            b["token_level_scores"] = torch.tensor([[0, 0, 1.0, 0], [0, 0, 0, 0], [0, 1.0, 0, 0]])
        return _Batch(b, log)

    def _fns(self, log):
        import torch

        def reward_fn(batch):
            log.append("reward_fn")
            return torch.full((3, 4), 7.0)

        class RM:

            def compute_rm_score(self, batch):
                log.append("rm")
                return {"rm_scores": torch.zeros(3, 4)}

        return reward_fn, RM()

    def test_switch_off_calls_exactly_as_before(self):
        import torch
        for use_rm, expect in ((False, ["reward_fn"]), (True, ["rm", "union", "reward_fn"])):
            log = []
            reward_fn, rm = self._fns(log)
            b = self.rr.final_token_level_scores(self._batch(log), reward_fn, reuse_first_reward=False,
                                                 use_rm=use_rm, rm_wg=rm)
            self.assertEqual(log, expect)
            self.assertTrue(torch.equal(b.batch["token_level_scores"], torch.full((3, 4), 7.0)))

    def test_switch_on_reuses_without_scoring(self):
        import torch
        log = []
        reward_fn, rm = self._fns(log)
        before = self._batch(log)
        first = before.batch["token_level_scores"].clone()
        b = self.rr.final_token_level_scores(before, reward_fn, reuse_first_reward=True, use_rm=True, rm_wg=rm)
        self.assertEqual(log, [])
        self.assertTrue(torch.equal(b.batch["token_level_scores"], first))

    def test_switch_on_without_first_scores_falls_back(self):
        log = []
        reward_fn, rm = self._fns(log)
        self.rr.final_token_level_scores(self._batch(log, with_scores=False), reward_fn, reuse_first_reward=True)
        self.assertEqual(log, ["reward_fn"])

    # The row bookkeeping with real DataProto rows is tested in test_reward_reuse_rows.py.


class TestRayTrainerUsesHelper(unittest.TestCase):

    def test_second_reward_pass_goes_through_helper(self):
        with open(H.repo_path("verl", "trainer", "ppo", "ray_trainer.py"), encoding="utf-8") as f:
            src = f.read()
        tree = ast.parse(src)
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) ==
                 "final_token_level_scores"]
        self.assertEqual(len(calls), 1)
        kws = {k.arg: ast.unparse(k.value) for k in calls[0].keywords}
        self.assertIn("reuse_first_reward", kws["reuse_first_reward"])
        self.assertIn("False", kws["reuse_first_reward"])  # default off


if __name__ == "__main__":
    unittest.main()
