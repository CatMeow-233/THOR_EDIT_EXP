# -*- coding: utf-8 -*-
"""
trainer.reuse_first_reward on real rows.

The row bookkeeping between the two reward passes of RayPPOTrainer.fit is run with
the repository's code: DataProto (verl/protocol.py: from_dict, indexing, concat,
reorder, union), RayPPOTrainer._balance_batch (extracted from ray_trainer.py with
ast, real get_seqlen_balanced_partitions), the real NaiveRewardManager and the real
verl math_verifier. The steps follow fit: first reward pass, code filter,
_balance_batch, group filter (std > 0), concat with the rows kept from an earlier
generation round, union with old_log_probs, then reward_reuse.final_token_level_scores
with the switch on and off.

Checks: with the switch on, reward_fn is not called again and token_level_scores
equal the recomputed ones (torch.equal). A control shows the data is order
sensitive: the scores of the same rows without the reorder differ.
"""
import ast
import os
import sys
import textwrap
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _harness as H  # noqa: E402

HAS = H.has_module("torch") and H.has_module("numpy") and H.has_module("math_verify")

P_LEN, R_LEN = 12, 48

# (prompt, ground truth, responses); groups of 3 responses per prompt
ROUND_1 = [
    ("q0", "0.5", ["so \\boxed{\\frac{1}{2}}", "\\boxed{2}", "\\boxed{0.5}"]),
    ("q1", "12", ["\\boxed{12}", "\\boxed{12}", "\\boxed{12}"]),  # all correct: dropped by the group filter
]
ROUND_2 = [
    ("q2", "6", ["```output\n6\n```\nhence \\boxed{6}", "no box here at all", "\\boxed{7}"]),
    ("q3", "\\sqrt{12}", ["\\boxed{2\\sqrt{3}}", "\\boxed{3\\sqrt{2}}", "x"]),
    ("q4", "1+x", ["long answer " * 3 + "\\boxed{x+1}", "\\boxed{x}", "\\boxed{1+x}"]),
    ("q5", "4", ["\\boxed{3}", "\\boxed{5}", "\\boxed{6}"]),  # all wrong: dropped
]
# rows whose code did not run (code filter drops them), by position in the round
CODE_FAILED = {1: [4], 2: [2, 7]}


class CharTokenizer:

    def decode(self, ids):
        return "".join(chr(int(i)) for i in ids)


def _encode(s, n, left):
    import torch
    ids = [ord(c) for c in s][:n]
    pad = [0] * (n - len(ids))
    t = torch.tensor(pad + ids if left else ids + pad, dtype=torch.long)
    m = torch.tensor(([0] * len(pad) + [1] * len(ids)) if left else ([1] * len(ids) + [0] * len(pad)),
                     dtype=torch.long)
    return t, m


@unittest.skipUnless(HAS, "needs torch, numpy and math_verify")
class TestRewardReuseRows(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import _dataproto
        import numpy as np
        import torch
        cls.np, cls.torch = np, torch
        cls.proto = _dataproto.load_protocol()
        cls.DataProto = cls.proto.DataProto
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "thor_fixes"))
        import _loader
        mv = _loader.load_verl_math_verifier()

        def compute_score(data_source, solution_str, ground_truth, extra_info=None, reward_type=None):
            return float(mv.compute_score(solution_str, ground_truth, reward_type))

        Naive = _dataproto.load_naive_reward_manager()
        cfg = H.Cfg(data=H.Cfg(reward_type="default"))
        cls.naive = Naive(config=cfg, tokenizer=CharTokenizer(), num_examine=0, compute_score=compute_score)
        cls.rr = H.load("verl.trainer.ppo.reward_reuse")
        cls.balance = staticmethod(cls._load_balance_batch())

    @staticmethod
    def _load_balance_batch():
        import torch
        sb = H.load("verl.utils.seqlen_balancing")
        path = H.repo_path("verl", "trainer", "ppo", "ray_trainer.py")
        with open(path, encoding="utf-8") as f:
            src = f.read()
        cls_node = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "RayPPOTrainer")
        fn = next(n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "_balance_batch")
        code = textwrap.dedent(" " * fn.col_offset + ast.get_source_segment(src, fn))
        ns = {"torch": torch, "DataProto": object, "get_seqlen_balanced_partitions": sb.get_seqlen_balanced_partitions,
              "log_seqlen_unbalance": sb.log_seqlen_unbalance}
        exec(code, ns)
        return ns["_balance_batch"]

    # -- the steps of RayPPOTrainer.fit ------------------------------------------------------

    def _generated(self, rnd, groups):
        np, torch = self.np, self.torch
        prompts, pm, resps, rm, uids, gts = [], [], [], [], [], []
        for q, gt, rs in groups:
            for r in rs:
                p_ids, p_m = _encode(q, P_LEN, left=True)
                r_ids, r_m = _encode(r, R_LEN, left=False)
                prompts.append(p_ids), pm.append(p_m), resps.append(r_ids), rm.append(r_m)
                uids.append(f"{rnd}-{q}"), gts.append(gt)
        prompts, resps = torch.stack(prompts), torch.stack(resps)
        attn = torch.cat([torch.stack(pm), torch.stack(rm)], dim=1)
        n = len(uids)
        flag = np.array([0 if i in CODE_FAILED[rnd] else 1 for i in range(n)], dtype=object)
        return self.DataProto.from_dict(
            tensors={"prompts": prompts, "responses": resps, "input_ids": torch.cat([prompts, resps], 1),
                     "attention_mask": attn},
            non_tensors={"uid": np.array(uids, dtype=object), "data_source": np.array(["thor"] * n, dtype=object),
                         "reward_model": np.array([{"ground_truth": g} for g in gts], dtype=object),
                         "code_filter_kept_flag": flag})

    def _filtered(self, rnd, groups, balance=True):
        """First reward pass, code filter, _balance_batch and group filter, as in fit."""
        np = self.np
        batch = self._generated(rnd, groups)
        batch.batch["token_level_scores"] = self.naive(batch)
        flags = batch.non_tensor_batch["code_filter_kept_flag"]
        batch = batch[np.array([i for i, f in enumerate(flags) if f == 1])]
        del batch.non_tensor_batch["code_filter_kept_flag"]
        if balance:
            trainer = H.Cfg(actor_rollout_ref=None)
            trainer.actor_rollout_wg = H.Cfg(world_size=2)
            self.balance(trainer, batch, metrics={})
        seq = batch.batch["token_level_scores"].sum(-1).numpy()
        vals = {}
        for uid, v in zip(batch.non_tensor_batch["uid"], seq):
            vals.setdefault(uid, []).append(v)
        kept_uids = [u for u, vs in vals.items() if np.std(vs) > 0 or len(vs) == 1]
        return batch[[i for i, u in enumerate(batch.non_tensor_batch["uid"]) if u in kept_uids]]

    def _final(self, reuse, balance=True):
        torch = self.torch
        pre_new_batch = self._filtered(1, ROUND_1, balance)
        batch = self.DataProto.concat([self._filtered(2, ROUND_2, balance), pre_new_batch])
        g = torch.Generator().manual_seed(0)
        old = self.DataProto.from_dict({"old_log_probs": -torch.rand(len(batch), R_LEN, generator=g)})
        batch = batch.union(old)
        calls = []

        def reward_fn(b):
            calls.append(len(b))
            return self.naive(b)

        batch = self.rr.final_token_level_scores(batch, reward_fn, reuse_first_reward=reuse, use_rm=False)
        return batch, calls

    # -- tests -------------------------------------------------------------------------------

    def test_reused_scores_equal_recomputed_scores(self):
        torch = self.torch
        off, calls_off = self._final(reuse=False)
        on, calls_on = self._final(reuse=True)
        self.assertEqual(calls_off, [len(off)])
        self.assertEqual(calls_on, [])  # no second scoring pass
        s_off, s_on = off.batch["token_level_scores"], on.batch["token_level_scores"]
        self.assertTrue(torch.equal(s_on, s_off))
        self.assertEqual(list(on.non_tensor_batch["uid"]), list(off.non_tensor_batch["uid"]))
        # the data is not trivial: some rows score 1, some 0, both rounds and the filters contribute
        seq = s_off.sum(-1)
        self.assertGreater(int((seq > 0).sum()), 0)
        self.assertGreater(int((seq == 0).sum()), 0)
        uids = set(off.non_tensor_batch["uid"])
        self.assertIn("1-q0", uids)
        self.assertNotIn("1-q1", uids)
        self.assertNotIn("2-q5", uids)

    def test_control_scores_are_order_sensitive(self):
        """Without _balance_batch the same rows come in another order and the scores differ.

        So a reuse that did not carry the scores with the rows would fail the test above.
        """
        torch = self.torch
        bal, _ = self._final(reuse=False, balance=True)
        unbal, _ = self._final(reuse=False, balance=False)
        self.assertEqual(sorted(bal.non_tensor_batch["uid"]), sorted(unbal.non_tensor_batch["uid"]))
        self.assertNotEqual(list(bal.non_tensor_batch["uid"]), list(unbal.non_tensor_batch["uid"]))
        self.assertFalse(torch.equal(bal.batch["token_level_scores"], unbal.batch["token_level_scores"]))


if __name__ == "__main__":
    unittest.main()
