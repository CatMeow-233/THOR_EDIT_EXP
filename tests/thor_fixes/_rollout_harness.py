# -*- coding: utf-8 -*-
"""
用最小假物件執行 vllm_rollout_spmd.py 裡「真的」_tir_generate。

- 用 ast 從原始檔抽出 OBS_START、OBS_END、extract_program、_detect_tool，
  以及 vLLMRollout 的 _get_prompts_and_indices、_tokenize_and_find_mask_token_indices、
  _tir_generate 三個方法，掛到一個假的 rollout 類別上。
- 分詞器是「一個字元一個 token」並附 offset_mapping，方便直接比對字元區間。
- 推論引擎依腳本逐輪回傳 (text, finish_reason, stop_reason)。
- 沙盒：程式碼含 print 就回 (stdout, "Done")，否則回錯誤。
- json5 以標準庫 json 代替（這裡只用到 loads）。
不載入任何模型、不連網，只需要 torch（CPU）。
"""
import copy
import json
import os
import sys
import types
from typing import Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _loader  # noqa: E402

REL = os.path.join("verl", "workers", "rollout", "vllm_rollout", "vllm_rollout_spmd.py")


class CharTokenizer:
    """一個字元一個 token 的假分詞器。"""
    eos_token = "<EOS>"
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(int(i)) for i in ids)

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        out = {"input_ids": [ord(c) for c in text]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out


class Cfg(dict):
    """同時支援 cfg.key 與 cfg.get(key, default) 的假設定。"""
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)


class SamplingParams:
    def __init__(self, n):
        self.n = n
        self.detokenize = False
        self.include_stop_str_in_output = False
        self.stop = None


class _Out:
    def __init__(self, text, finish_reason, stop_reason):
        self.text = text
        self.finish_reason = finish_reason
        self.stop_reason = stop_reason


class _Req:
    def __init__(self, rid, out):
        self.request_id = str(rid)
        self.outputs = [out]


class ScriptedEngine:
    """
    rounds[k] 是第 k 次 generate 要回傳的清單，長度等於該輪送進來的 prompt 數，
    每個元素為 (text, finish_reason, stop_reason)。
    """
    def __init__(self, rounds):
        self.rounds = list(rounds)
        self.calls = 0

    def generate(self, prompts, sampling_params, use_tqdm=False):
        script = self.rounds[self.calls]
        self.calls += 1
        assert len(script) == len(prompts), (len(script), len(prompts))
        return [_Req(i, _Out(*s)) for i, s in enumerate(script)]


def build_rollout(rounds, num_llm_calls_available=3):
    """組出掛著真方法的假 rollout 物件。"""
    mod_src = _loader.extract_nodes(REL, ["OBS_START", "OBS_END", "extract_program", "_detect_tool"])
    cls_src = _loader.extract_nodes(
        REL,
        ["_get_prompts_and_indices", "_tokenize_and_find_mask_token_indices", "_tir_generate"],
        class_name="vLLMRollout",
    )
    import torch
    ns = {"copy": copy, "json": json, "json5": json, "torch": torch, "Tuple": Tuple}
    exec(mod_src, ns)
    # 方法原始碼已 dedent 到頂層，包進一個類別裡
    body = "\n".join("    " + line for line in cls_src.splitlines())
    exec("class FakeRollout:\n" + body, ns)
    obj = ns["FakeRollout"]()
    obj.tokenizer = CharTokenizer()
    obj.config = Cfg(num_llm_calls_available=num_llm_calls_available,
                     prompt_length=100000, response_length=100000,
                     use_remote_code=True)
    obj.inference_engine = ScriptedEngine(rounds)

    def code_interpreter_batch_call(call_list, timeout=30):
        res = []
        for code in call_list:
            if "print" in code:
                # 用 eval 算出 print 的引數，模擬沙盒 stdout
                arg = code.split("print(", 1)[1].rsplit(")", 1)[0]
                res.append((str(eval(arg)) + "\n", "Done"))
            else:
                res.append(("", "Traceback...\nValueError: boom"))
        return res

    obj.code_interpreter_batch_call = code_interpreter_batch_call
    obj.ns = ns
    return obj


def run(rounds, prompt="Q: ", n=1, num_llm_calls_available=3, pass_rate_optimization=False):
    """執行真的 _tir_generate，回傳 (rollout 物件, responses_ids, masks, execution_passes)。"""
    ro = build_rollout(rounds, num_llm_calls_available)
    prompts = [{"prompt_token_ids": ro.tokenizer.encode(prompt)}]
    ids, masks, passes = ro._tir_generate(prompts=prompts, sampling_params=SamplingParams(n),
                                          pass_rate_optimization=pass_rate_optimization)
    return ro, ids, masks, passes
