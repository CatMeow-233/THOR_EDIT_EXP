"""Exercise generate_sequences and the trainer join with real DataProto rows and a scripted CPU engine."""
import copy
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
    from verl.protocol import DataProto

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
        exec(_loader.extract_nodes("verl/utils/torch_functional.py", ["get_eos_mask", "pad_2d_list_to_length"]), ns)
        exec(_loader.extract_nodes(H.REL, ["_empty_rollout", "_pre_process_inputs"]), ns)
        exec(_loader.extract_nodes(H.REL, ["update_sampling_params", "remove_last_python_output",
                                           "generate_sequences"], class_name="vLLMRollout"), ns)
        exec(_loader.extract_nodes("verl/trainer/ppo/ray_trainer.py", ["_merge_pass_rate_rollout"]), ns)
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
