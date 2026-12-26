"""Exercise generate_sequences and the trainer join with real DataProto rows and a scripted CPU engine."""
import copy
from collections import defaultdict
from types import SimpleNamespace
from contextlib import contextmanager
import math
import os
import random
import sys
from typing import List, Union
import unittest
from unittest.mock import Mock, patch
import uuid

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _loader
import _rollout_harness as H

DEPS = all(_loader.has_module(m) for m in ("torch", "tensordict", "ray", "pandas"))
if DEPS:
    import torch
    from tensordict import TensorDict
    from verl.protocol import DataProto, pad_dataproto_to_divisor, unpad_dataproto

TEXT = ("text", "stop", None)
FAILED = ("python\nraise ValueError\n```", "stop", "```")
SUCCESS = ("python\nprint(1)\n```", "stop", "```")


def make_prompts():
    ids = torch.tensor([[0, 65], [0, 66]])
    batch = DataProto.from_single_dict({
        "input_ids": ids, "attention_mask": ids.ne(0).long(), "position_ids": torch.zeros_like(ids),
        "raw_prompt_ids": np.array([[65], [66]], dtype=object),
        "data_source": np.array(["first", "second"]),
        "reward_model": np.array([{"ground_truth": "A"}, {"ground_truth": "B"}]),
        "extra_info": np.array([{"index": 5}, {"index": 9}]),
    })
    prompts = batch.pop(batch_keys=["input_ids", "attention_mask", "position_ids"],
                        non_tensor_batch_keys=["raw_prompt_ids"])
    prompts.batch["prompt_row"] = torch.arange(len(prompts))
    prompts.meta_info["eos_token_id"] = 1
    return batch, prompts


@unittest.skipUnless(DEPS, "requires torch, tensordict, pandas and ray")
class TestRetryRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ns = dict(globals(), vllm_version=None)
        exec(_loader.extract_nodes("verl/utils/torch_functional.py", ["get_eos_mask", "pad_2d_list_to_length", "masked_mean"]), ns)
        exec(_loader.extract_nodes(H.REL, ["_empty_rollout", "_pre_process_inputs"]), ns)
        exec(_loader.extract_nodes(H.REL, ["update_sampling_params", "remove_last_python_output",
                                           "generate_sequences"], class_name="vLLMRollout"), ns)
        exec(_loader.extract_nodes("verl/trainer/ppo/ray_trainer.py", ["_merge_pass_rate_rollout",
                                                                        "_pad_actor_dispatch"]), ns)
        exec(_loader.extract_nodes("verl/workers/reward_manager/naive.py", ["NaiveRewardManager"]), ns)
        exec(_loader.extract_nodes("verl/trainer/ppo/core_algos.py", ["compute_grpo_outcome_advantage"]), ns)
        cls.ns = ns
        cls.merge = staticmethod(ns["_merge_pass_rate_rollout"])

    def rollout(self, rounds, n=1, retry_n=2):
        ro = H.build_rollout(rounds)
        ro.config.update(n=n, pass_rate_n=retry_n, pass_rate_optimization=True, prompt_length=2,
                         response_length=96, filter_code=True, filter_abnormal_length=False,
                         filter_abnormal_boxed_string=False)
        ro.sampling_params = H.SamplingParams(n)
        ro.pad_token_id = 0
        ro.update_sampling_params = contextmanager(self.ns["update_sampling_params"]).__get__(ro)
        ro.remove_last_python_output = self.ns["remove_last_python_output"].__get__(ro)
        ro.generate_sequences = self.ns["generate_sequences"].__get__(ro)
        return ro

    def test_second_prompt_retry_owns_metadata(self):
        for n, retry_n in [(1, 1), (1, 2), (2, 2), (4, 1), (16, 16)]:
            with self.subTest(n=n, retry_n=retry_n):
                batch, prompts = make_prompts()
                ro = self.rollout([[TEXT] * (2 * n - 1) + [FAILED], [SUCCESS] * retry_n], n, retry_n)
                out = ro.generate_sequences(prompts, val=False)
                merged = self.merge(batch, out, prompts.batch["input_ids"], n, retry_n)
                merged.check_consistency()
                self.assertEqual(merged.batch["input_ids"].shape, (2 * n + retry_n, 98))
                self.assertEqual(merged.batch["prompts"][:, 1].tolist(), [65] * n + [66] * (n + retry_n))
                meta = merged.non_tensor_batch
                self.assertEqual(meta["data_source"].tolist(), ["first"] * n + ["second"] * (n + retry_n))
                self.assertEqual([row["ground_truth"] for row in meta["reward_model"]], ["A"] * n + ["B"] * (n + retry_n))
                self.assertEqual([row["index"] for row in meta["extra_info"][-retry_n:]], [9] * retry_n)
                self.assertEqual(len(set(meta["uid"])), 3)
                self.assertEqual(len(set(meta["uid"][-retry_n:])), 1)
                self.assertEqual(meta["pass_optim_flag"].tolist(), [0] * (2 * n) + [1] * retry_n)
                self.assertEqual(merged.batch["execution_passes"][-retry_n:].tolist(), [1] * retry_n)
                self.assertEqual(meta["code_filter_kept_flag"][-retry_n:].tolist(), [1] * retry_n)

    def test_gather_across_workers(self):
        batch, prompts = make_prompts()
        parts = [self.rollout([[FAILED], [SUCCESS, SUCCESS]]).generate_sequences(shard, val=False)
                 for shard in prompts.chunk(2)]
        merged = self.merge(batch, DataProto.concat(parts), prompts.batch["input_ids"], 1, 2)
        self.assertEqual(merged.non_tensor_batch["data_source"].tolist(),
                         ["first", "second", "first", "first", "second", "second"])
        self.assertEqual(len(set(merged.non_tensor_batch["uid"])), 4)

    def test_subsampled_proposals_from_same_prompt_keep_separate_groups(self):
        batch, prompts = make_prompts()
        ro = self.rollout([[FAILED] * 4, [SUCCESS] * 4], n=2)
        with patch.object(random, "sample", return_value=[3, 2]):
            out = ro.generate_sequences(prompts, val=False)
        merged = self.merge(batch, out, prompts.batch["input_ids"], 2, 2)
        meta = merged.non_tensor_batch
        self.assertEqual(meta["data_source"][-4:].tolist(), ["second"] * 4)
        self.assertNotEqual(meta["uid"][-3], meta["uid"][-2])

    def test_duplicate_prompt_tokens_do_not_merge_metadata(self):
        batch, prompts = make_prompts()
        prompts.batch["input_ids"][1] = prompts.batch["input_ids"][0]
        prompts.non_tensor_batch["raw_prompt_ids"][1] = [65]
        out = self.rollout([[TEXT, FAILED], [SUCCESS, SUCCESS]]).generate_sequences(prompts, val=False)
        merged = self.merge(batch, out, prompts.batch["input_ids"], 1, 2)
        self.assertEqual(merged.non_tensor_batch["data_source"].tolist(), ["first", "second", "second", "second"])
        out.batch["prompt_row"][-1] = 0
        with self.assertRaisesRegex(ValueError, "multiple source prompts"):
            self.merge(batch, out, prompts.batch["input_ids"], 1, 2)

    def test_reject_wrong_owner(self):
        batch, prompts = make_prompts()
        out = self.rollout([[TEXT, FAILED], [SUCCESS, SUCCESS]]).generate_sequences(prompts, val=False)
        out.batch["prompt_row"][-2:] = 0
        with self.assertRaisesRegex(ValueError, "source rows"):
            self.merge(batch, out, prompts.batch["input_ids"], 1, 2)

    def test_greedy_and_validation_do_not_append_training_retries(self):
        for validate, expected in [(False, 2), (True, 6)]:
            with self.subTest(validate=validate):
                _, prompts = make_prompts()
                prompts.meta_info.update(do_sample=False, validate=validate, sample_n=3)
                ro = self.rollout([[TEXT] * expected], n=16)
                ro.check_abnormal_boxed_response = lambda response: True
                out = ro.generate_sequences(prompts, val=validate)
                self.assertEqual(len(out), expected)
                self.assertNotIn("pass_optim_flag", out.non_tensor_batch)
                self.assertNotIn("prompt_row", out.batch.keys())
                self.assertEqual(ro.sampling_params.n, 16)

    def test_partial_retry_result_rejected_before_zip(self):
        _, prompts = make_prompts()
        ro = self.rollout([])
        ro._tir_generate = Mock(side_effect=[
            ([[1], [2]], [torch.ones(1)] * 2, torch.tensor([1, 0])),
            ([[3]], [torch.ones(1)], torch.tensor([1])),
        ])
        with self.assertRaisesRegex(ValueError, "Retry rollout row count"):
            ro.generate_sequences(prompts, val=False)

    def test_empty_input_and_empty_generation(self):
        _, prompts = make_prompts()
        for empty_input in (True, False):
            with self.subTest(empty_input=empty_input):
                ro = self.rollout([])
                ro.tokenizer = Mock(spec=[])
                ro._tir_generate = Mock(return_value=([], [], torch.empty(0, dtype=torch.long)))
                out = ro.generate_sequences(prompts[:0] if empty_input else prompts, val=False)
                self.assertEqual(ro._tir_generate.call_count, 0 if empty_input else 1)
                self.assertEqual(len(out), 0)
                self.assertEqual(out.batch["responses"].shape, (0, 96))
                self.assertEqual(out.batch["position_ids"].shape, (0, 98))
                self.assertEqual(out.batch["prompt_row"].shape, (0,))
                self.assertEqual(out.non_tensor_batch["pass_optim_flag"].shape, (0,))
                out.check_consistency()

    def test_training_padding_and_reward_placement(self):
        for eos in (0, 1):
            with self.subTest(eos=eos):
                batch, prompts = make_prompts()
                prompts.meta_info["eos_token_id"] = eos
                ro = self.rollout([[TEXT, FAILED], [SUCCESS, FAILED]])
                out = ro.generate_sequences(prompts, val=False)
                merged = self.merge(batch, out, prompts.batch["input_ids"], 1, 2)
                config = SimpleNamespace(data=SimpleNamespace(reward_type="test"))
                reward = self.ns["NaiveRewardManager"](config, ro.tokenizer, 0, lambda **kw: 0)(merged)
                mask = merged.batch["attention_mask"][:, 2:]
                active = mask & merged.batch["pass_optim_mask"] & merged.batch["tool_output_masks"]
                advantages, _ = self.ns["compute_grpo_outcome_advantage"](
                    reward, mask, merged.non_tensor_batch["uid"])
                emitted = len(SUCCESS[0])
                self.assertEqual(active[2].sum().item(), emitted)
                self.assertEqual(reward[2].nonzero().flatten().tolist(), [emitted - 1])
                self.assertTrue(advantages[2, :emitted].gt(0).all())
                self.assertFalse(advantages[2, emitted:].any())

    def test_over_budget_code_is_rejected_before_execution(self):
        for filters in (True, False):
            batch, prompts = make_prompts()
            opening = ("x" * 3130 + "\n```", "stop", "```")
            start = ("retry\n```", "stop", "```")
            common = "python\n#" + "x" * 255 + "\n"
            ok = (common + "print(1)\n```", "stop", "```")
            bad = (common + "raise ValueError\n```", "stop", "```")
            ro = self.rollout([[TEXT, opening], [FAILED], [start, start], [ok, bad]])
            ro.config.update(response_length=3200, prompt_length=800, del_last_token_num=100, filter_code=filters)
            # In unfiltered mode the failed main row also needs a final stop.
            if not filters:
                ro.inference_engine.rounds.insert(2, [TEXT])
            ro.code_interpreter_batch_call = Mock(wraps=ro.code_interpreter_batch_call)
            ro.inference_engine.generate = Mock(wraps=ro.inference_engine.generate)
            out = ro.generate_sequences(prompts, val=False)
            self.assertEqual(ro.code_interpreter_batch_call.call_count, 1)  # only the main program
            params = ro.inference_engine.generate.call_args.kwargs["sampling_params"]
            self.assertTrue(all(0 < param.max_tokens < len(ok[0]) for param in params))
            self.assertEqual(out.non_tensor_batch["code_filter_kept_flag"][-2:].tolist(), [0, 0])
            self.assertFalse(out.batch["pass_optim_mask"][-2:].any())
            self.assertFalse(out.batch["execution_passes"][-2:].any())

    def test_zero_trim_preserves_prefix_and_masks_only_prefix(self):
        _, prompts = make_prompts()
        ro = self.rollout([[TEXT, ("think\n```", "stop", "```")], [FAILED], [SUCCESS, FAILED]])
        ro.config["del_last_token_num"] = 0
        out = ro.generate_sequences(prompts, val=False)
        self.assertEqual(ro.tokenizer.decode(out.batch["responses"][2, :6]), "think\n")
        self.assertFalse(out.batch["pass_optim_mask"][2, :6].any())
        self.assertEqual(out.batch["pass_optim_mask"][2].sum(), len(SUCCESS[0]))
        with self.assertRaises(ValueError):
            ro.remove_last_python_output("abc", -1)

    def test_mixed_completion_order_has_independent_budgets(self):
        start = ("retry\n```", "stop", "```")
        _, alone, _, single = H.run([[start], [SUCCESS]], pass_rate_optimization=True)
        _, mixed, _, grouped = H.run([[start, FAILED], [SUCCESS]], n=2, pass_rate_optimization=True)
        self.assertEqual(alone[0], mixed[0])
        self.assertEqual(single.tolist(), [1])
        self.assertEqual(grouped.tolist(), [1, 0])

    def test_uneven_dp_dispatch_keeps_real_rows_exactly_once(self):
        for n in range(1, 10):
            data = DataProto.from_single_dict({"input_ids": torch.arange(n)[:, None], "uid": np.arange(n),
                                               "pass_optim_mask": torch.ones((n, 4), dtype=torch.long)})
            shards = data.chunk(4)
            self.assertEqual(len(shards), 4)
            for shard in shards:
                self.assertEqual(shard.batch["input_ids"].flatten().tolist(), shard.non_tensor_batch["uid"].tolist())
            self.assertEqual(DataProto.concat(shards).non_tensor_batch["uid"].tolist(), list(range(n)))
            padded, count = self.ns["_pad_actor_dispatch"](data, 4)
            self.assertEqual(len(set(map(len, padded.chunk(4)))), 1)
            self.assertEqual(padded.batch["pass_optim_mask"].sum(), n * 4)
            self.assertEqual(unpad_dataproto(padded, count).non_tensor_batch["uid"].tolist(), list(range(n)))
            self.assertTrue(data.batch["pass_optim_mask"].all())

    def test_zero_mask_keeps_backward_connected(self):
        values = torch.ones((2, 3), requires_grad=True)
        loss = self.ns["masked_mean"](values, torch.zeros_like(values))
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertFalse(values.grad.any())

    def test_sampling_restored_on_engine_failure(self):
        _, prompts = make_prompts()
        prompts.meta_info["do_sample"] = False
        ro = self.rollout([], n=16)
        ro.inference_engine.generate = Mock(side_effect=RuntimeError("generation failed"))
        with self.assertRaisesRegex(RuntimeError, "generation failed"):
            ro.generate_sequences(prompts, val=False)
        self.assertEqual(ro.sampling_params.n, 16)
