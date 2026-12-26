# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
The vllm_rollout that can be applied in different backend
When working with FSDP:
- Use DTensor weight loader (recommended) or HF weight loader
- Utilize state_dict from the FSDP to synchronize the weights among tp ranks in vLLM
When working with Megatron:
- Use Megatron weight loader
- During training, only the current pp stage holds the parameters
- Before inference, broadcast the parameters of the current pp rank to all other pp ranks (all pp ranks holds all the parameters)
- Bind the parameters to the inference engine
- Do inference in tp. pp is treated as additional dp
- After inference, all the parameters that doesn't belong to this pp rank is freed.
"""
import numpy as np
from typing import List
from contextlib import contextmanager
from omegaconf import DictConfig
import os
import torch
import torch.distributed
from tensordict import TensorDict
import requests
from multiprocessing import Pool
from functools import partial
from torch import nn
from verl import DataProto
from verl.utils.torch_functional import get_eos_mask, pad_2d_list_to_length
from verl.workers.rollout.base import BaseRollout
from vllm.distributed import parallel_state as vllm_ps
from vllm import LLM, SamplingParams
from verl.third_party.vllm import vllm_version
import math
import re
import random
# from verl.workers.rollout.vllm_rollout.qwen_agent.tools.python_executor import PythonExecutor
# from verl.workers.rollout.vllm_rollout.qwen_agent.tools.code_interpreter import CodeInterpreter
# from verl.workers.rollout.vllm_rollout.qwen_agent.utils.utils import print_traceback
from .code_excute import excute_code, PythonExecutor


from typing import Tuple
import json5
import pdb
import json
import copy
import os
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError
# TODO
# 1. support pp in vllm
# 2. passing tokenizer is not necessary? no encoding/decoding is happending here
# 3. simplify init logics


# NOTE(sgm): add for verl. We can optimize it by making the dataloader yield List[int] without padding.
def _pre_process_inputs(pad_token_id, prompt_token_ids: torch.Tensor) -> List[int]:
    # remove the left padding in the prompt token_id
    # pad_token_id = self.llm_engine.tokenizer.pad_token_id if self.llm_engine.tokenizer.pad_token_id is not None else self.llm_engine.tokenizer.eos_token_id
    non_pad_index = torch.nonzero(prompt_token_ids != pad_token_id, as_tuple=False)[0][0]
    token_ids = prompt_token_ids[non_pad_index:].tolist()
    return token_ids


def _empty_rollout(prompts: DataProto, response_length: int, retries: bool) -> DataProto:
    """Return the normal rollout schema without tokenizing or padding an empty list."""
    ids = prompts.batch["input_ids"][:0]
    mask = prompts.batch["attention_mask"][:0]
    positions = prompts.batch["position_ids"][:0]
    length = ids.size(-1) + response_length
    tensors = {
        "prompts": ids,
        "responses": ids.new_empty((0, response_length), dtype=torch.long),
        "input_ids": ids.new_empty((0, length)),
        "attention_mask": mask.new_empty((0, length)),
        "position_ids": positions.new_empty((*positions.shape[:-1], length)),
        "tool_output_masks": ids.new_empty((0, response_length), dtype=torch.int32),
        "pass_optim_mask": mask.new_empty((0, response_length)),
        "execution_passes": ids.new_empty((0,), dtype=torch.int32),
    }
    metadata = {key: value[:0] for key, value in prompts.non_tensor_batch.items()
                if key not in ("raw_prompt_ids", "multi_modal_data")}
    metadata["code_filter_kept_flag"] = np.empty(0, dtype=np.int64)
    if retries:
        tensors["prompt_row"] = ids.new_empty((0,), dtype=torch.long)
        metadata["pass_optim_flag"] = np.empty(0, dtype=np.int64)
    return DataProto(batch=TensorDict(tensors, batch_size=[0]), non_tensor_batch=metadata)


OBS_START = '```output'
OBS_END = '\n```\n'
def extract_program(result: str, last_only=True):
    """
    extract the program after "```python", and before "```"
    """
    program = ''
    start = False
    for line in result.split('\n'):
        if line.startswith('```python') or line.endswith('```python') or line.startswith('python') or line.endswith('python'):
            if last_only:
                program = ''  # only extract the last program
            else:
                program += '\n# ========\n'
            start = True
        elif line.startswith('```'):
            start = False
        elif start:
            program += line + '\n'
    if start:
        # the code is incomplete
        program = ''
    return program

def _detect_tool(text: str) -> Tuple[bool, str, str, str]:
    program = extract_program(text)
    if program:
        program = json.dumps({'code': program}, ensure_ascii=False)
        try:
            _x = json5.loads(program) # 过滤到无法被json解析的code
        except:
            program = ''

    return (program != ''), 'python_executor', program, text



class vLLMRollout(BaseRollout):

    def __init__(self, model_path: str, config: DictConfig, tokenizer, model_hf_config, **kwargs):
        """A vLLM rollout. It requires the module is supported by the vllm.

        Args:
            module: module here follows huggingface APIs
            config: DictConfig
            tokenizer: the task/model tokenizer
            model_hf_config: the huggingface config to initiallize the generating model in vllm
            **kwargs: train_tp, for Megatron Backend to initialize hybrid engine (zero redundancy) process group
        """
        super().__init__()
        self.config = config
        # free_cache_engine is only read for these vLLM versions (generate_sequences); with
        # sleep-mode vLLM it has no effect, so it no longer forces enforce_eager there.
        if vllm_version in ('0.3.1', '0.4.2', '0.5.4', '0.6.3'):
            assert not (not config.enforce_eager and config.free_cache_engine), \
                "disable CUDA graph (enforce_eager = False) if free cache engine"

        tensor_parallel_size = self.config.get('tensor_model_parallel_size', 1)
        assert tensor_parallel_size <= torch.distributed.get_world_size(), \
            "tensor parallel size should be less than or equal to the world size"
        max_num_batched_tokens = self.config.get('max_num_batched_tokens', 8192)

        if kwargs.get('train_tp', None) is not None:
            # deployed with megatron
            import os
            os.environ['CUDA_TIMER_STREAM_KAFKA_ENABLE'] = '0'
            os.environ['MEGATRON_IMPORT_TIMERS'] = '0'
            train_tp = kwargs.get('train_tp', None)
            num_tp_per_train_tp = train_tp // tensor_parallel_size
            vllm_ps.initialize_parallel_state(tensor_model_parallel_size=tensor_parallel_size,
                                              num_tp_per_train_tp=num_tp_per_train_tp)

        assert model_hf_config.max_position_embeddings >= config.prompt_length + config.response_length, \
            "model context length should be greater than total sequence length"
        
        self.inference_engine = LLM(
            model=model_path,
            enable_sleep_mode=True,
            tensor_parallel_size=tensor_parallel_size,
            distributed_executor_backend="external_launcher",
            dtype=config.dtype,
            enforce_eager=config.enforce_eager,
            gpu_memory_utilization=config.gpu_memory_utilization,
            disable_custom_all_reduce=True,
            skip_tokenizer_init=False,
            max_model_len=config.prompt_length + config.response_length,
            disable_log_stats=config.disable_log_stats,
            max_num_batched_tokens=max_num_batched_tokens,
            enable_chunked_prefill=config.enable_chunked_prefill,
            enable_prefix_caching=True,
            seed=42,
        )

        # Offload vllm model to reduce peak memory usage
        self.inference_engine.sleep(level=1)
        
        kwargs = dict(
            n=1,
            logprobs=0,  # can be set to 0 and let actor to recompute
            max_tokens=config.response_length,
        )

        # # we may detokenize the result all together later
        if vllm_version != '0.3.1':
            kwargs['detokenize'] = False

        # supporting adding any sampling params from the config file
        for k in config.keys():
            if hasattr(SamplingParams(), str(k)):
                kwargs[k] = config.get(k)

        print(f"kwargs: {kwargs}")
        self.sampling_params = SamplingParams(**kwargs)
        
        self.pad_token_id = tokenizer.pad_token_id
        self.tokenizer = tokenizer
        self.executor = PythonExecutor()
        # self.code_interpreter=CodeInterpreter()
    
    def _get_prompts_and_indices(self, samples_info, validate):
        prompts, indices=[], []
        filter_code = self.config.get("filter_code", True)
        for index, info in enumerate(samples_info): 
            # 如果存在代码执行失败的结果, 不继续往下推理
            # [item['execution_pass'] for item in samples_info]
            if (not validate) and filter_code: # 如果不过滤失败的代码, 应该都推理完
                if 0 in info['execution_pass']: # 推理时即使有执行失败的结果也推理完
                    continue 
            if not info['stop']:
                prompts.append(info['sequence'])
                indices.append(index)
        return prompts, indices

    # def code_interpreter_batch_call(self, tool_inputs):
    #     with Pool(processes=min(len(tool_inputs),os.cpu_count(), 32)) as pool:
    #         results = pool.map(self.code_interpreter.call, tool_inputs)
    #     def postproc(result):
    #         report=result.split("```")[0].strip()
    #         output=result.split("```")[-1].split("```")[-1].strip()
    #         if report=="stdout:": report="Done"
    #         return (output, report)
    #     results=[postproc(result) for result in results]
    #     return results

    def send_request(self, json_data):
        try:
            url = self.config.sandbox_url
            response = requests.post(url, json=json_data, timeout=self.config.get('sandbox_request_timeout', 20))
            return response.json()  # 返回响应的 JSON 数据
        except:
            return {"error": "unknown"}

    
    def code_interpreter_batch_call(self, tool_inputs, timeout=None):
        if timeout is None:
            timeout = self.config.get('sandbox_run_timeout', 30)
        tool_inputs=[{'code': tool_input, 'language': 'python', "run_timeout": timeout, "compile_timeout": timeout} for tool_input in tool_inputs]
        results = [None] * len(tool_inputs)
        max_workers = self.config.get('sandbox_max_workers', 8)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_index = {executor.submit(self.send_request, input): i for i, input in enumerate(tool_inputs)}
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                try:
                    result = future.result(timeout=timeout)
                    results[index] = result
                except:
                    results[index] = {"run_result": {"stdout": "Error", "stderr": "TimeoutError"}}
        
        def postproc(output):
            # breakpoint()
            try:
                if str(output['run_result']['return_code'])=='0' and len(str(output['run_result']['stdout'])) != 0:
                    return output['run_result']['stdout'], "Done"
                else:
                    return output['run_result']['stdout'], output['run_result']['stderr'].strip()
            except Exception:
                return "Error", "UnknownError"
        results=[postproc(result) for result in results]
        return results

    def _tokenize_and_find_mask_token_indices(self, sample_info):
        response=sample_info['response']
        mask_str_ranges=sample_info['mask_info']

        encoding=self.tokenizer(response, add_special_tokens=False, return_offsets_mapping=True)
        
        response_token_ids=encoding['input_ids']

        offset_mapping_tensor=torch.tensor(encoding['offset_mapping'], dtype=torch.long)
        if offset_mapping_tensor.ndim == 1:
            token_starts = offset_mapping_tensor
            token_ends = offset_mapping_tensor
        else:
            token_starts = offset_mapping_tensor[:,0]
            token_ends = offset_mapping_tensor[:,1]

        mask_tensor=torch.ones(len(response_token_ids))
        for mask_str_range in mask_str_ranges:
            start_index, end_index=mask_str_range[0], mask_str_range[1]
            mask = (token_starts < end_index) & (token_ends > start_index) & (token_starts >= start_index)
            mask_tensor[mask]=0 

        return response_token_ids, mask_tensor


    def _tir_generate(self, prompts=None, sampling_params=None, prompt_token_ids=None, use_tqdm=False, validate=False, pass_rate_optimization=False):
        # Track tool calls and the remaining continuation space per sequence. A peer
        # completing a tool must not stop a row that only emitted its opening fence.
        sampling_params = copy.deepcopy(sampling_params)
        samples_info = []
        for prompt in prompts:
            text = self.tokenizer.decode(prompt["prompt_token_ids"], skip_special_tokens=False)
            for _ in range(sampling_params.n):
                samples_info.append({
                    "sequence": text, "response": "", "stop": False, "finish_reason": None,
                    "mask_info": [], "execution_pass": [],
                    "budget": prompt.get("response_budget", self.config.response_length),
                    "used": 0,
                })
        sampling_params.n = 1
        sampling_params.detokenize = True
        sampling_params.include_stop_str_in_output = True
        stop_list = ["```"]
        max_calls = 1 if pass_rate_optimization else self.config.num_llm_calls_available
        context = self.config.prompt_length + self.config.response_length

        while True:
            texts, pending = self._get_prompts_and_indices(samples_info, validate)
            input_prompts, indices, params = [], [], []
            for text, index in zip(texts, pending):
                info = samples_info[index]
                ids = self.tokenizer.encode(text, add_special_tokens=False)
                remaining = min(info["budget"] - info["used"], context - len(ids))
                if remaining <= 0:
                    info["finish_reason"] = "length"
                    info["stop"] = True
                    continue
                row_params = copy.copy(sampling_params)
                row_params.stop = stop_list if len(info["execution_pass"]) < max_calls else []
                row_params.max_tokens = min(remaining, getattr(sampling_params, "max_tokens", None) or remaining)
                params.append(row_params)
                input_prompts.append({"prompt_token_ids": ids})
                indices.append(index)
            if not indices:
                break
            outputs = self.inference_engine.generate(prompts=input_prompts, sampling_params=params, use_tqdm=use_tqdm)
            if len(outputs) != len(indices):
                raise ValueError("Incomplete generation for active tool rows")
            sorted_outputs = sorted(outputs, key=lambda output: int(output.request_id))
            responses=[x.outputs[0].text for x in sorted_outputs]
            finish_reason=[x.outputs[0].finish_reason for x in sorted_outputs]
            stop_reason=[x.outputs[0].stop_reason for x in sorted_outputs]
            
            tool_indices = []
            tool_inputs = []
            for i, index in enumerate(indices):
                info = samples_info[index]
                # Re-tokenization of a complete turn can change its boundary. Never
                # execute code whose result would label a shorter, clipped program.
                used = len(self.tokenizer.encode(info["response"] + responses[i], add_special_tokens=False))
                over_budget = used > info["budget"]
                fence = finish_reason[i] == "stop" and stop_reason[i] in stop_list
                info["stop"] = (not fence or used >= info["budget"] or used <= info["used"]
                                or len(info["execution_pass"]) >= max_calls)
                info["used"] = used
                if over_budget:
                    finish_reason[i] = "length"
                elif fence and len(info["execution_pass"]) < max_calls:
                    is_tool, _, program, _ = _detect_tool(responses[i])
                    if is_tool:
                        tool_indices.append(i)
                        tool_inputs.append(program)
                        if pass_rate_optimization:
                            info["stop"] = True

            def postproc_observation(observation):
                execution_pass=0
                try:
                    observation_list=observation
                    if observation_list[-1] == 'Done':
                        observation = observation_list[0]
                        execution_pass=1
                    else:
                        observation = observation_list[-1]
                except Exception:
                    observation="Error"
                if "Error" in observation: observation=observation.strip().split("\n")[-1]
                if len(observation.strip())==0: observation="timeout_decorator.TimeoutError: 'Timed Out'"
                observation = observation.strip()
                if len(observation)>=256:
                    observation = observation[:128]+"..."+observation[-128:]
                observation = f'\n{OBS_START}\n{observation}{OBS_END}'
                return observation, execution_pass
            
            if len(tool_inputs) > 0:
                # execute python code
                use_remote_code = self.config.get("use_remote_code", True)
                call_list = []
                for x in tool_inputs:
                    call_list.append(json5.loads(x)['code'])

                if use_remote_code:
                    observations=self.code_interpreter_batch_call(call_list)
                else:
                    observations = self.executor.batch_apply(call_list)
            else:
                observations = []

            executed = set(tool_indices)
            # construction responses from observations
            # responses = [response+"\n" if not response.endswith('\n') else response for response in responses]
            responses_w_res=copy.deepcopy(responses)
            execution_passes=[[] for _ in range(len(responses))]
            for i, index in enumerate(tool_indices):
                processed_observation=postproc_observation(observations[i])
                if not pass_rate_optimization:
                    responses_w_res[index]+=processed_observation[0]
                execution_passes[index].append(processed_observation[1])
            
            
            # program2output.append([{"code": tool_input, "answer": postproc_observation(observations[idx])} for idx, tool_input in enumerate(tool_inputs)])
            # update samples_info
            for i ,index in enumerate(indices):
                # 偏移要加上前面各輪已累積的回應長度；遮掉整段環境插入的 observation（含開頭的 '\n```output'）
                base_offset = len(samples_info[index]['response'])
                if i in executed:
                    if len(responses_w_res[i]) > len(responses[i]):  # 通過率分支不接 observation，不產生空區間
                        mask = [ base_offset + len(responses[i]), base_offset + len(responses_w_res[i]) ]
                        samples_info[index]['mask_info'].append(mask)
                    samples_info[index]['execution_pass']+=execution_passes[i]
                samples_info[index]['response']+=responses_w_res[i]
                samples_info[index]['sequence']+=responses_w_res[i]
                samples_info[index]["finish_reason"] = finish_reason[i]
                if i in executed and not pass_rate_optimization:
                    info = samples_info[index]
                    info["used"] = len(self.tokenizer.encode(info["response"], add_special_tokens=False))
                    if info["used"] >= info["budget"]:
                        info["stop"] = True
                        info["finish_reason"] = "length"

        if not pass_rate_optimization:
            for i, line in enumerate(samples_info):
                if samples_info[i]['finish_reason']!='length': samples_info[i]['response']+=self.tokenizer.eos_token
        
        responses_ids=[]
        tool_output_masks=[]
        execution_passes=[]
        # breakpoint()
        for idx, sample_info in enumerate(samples_info):
            response_id, tool_output_mask = self._tokenize_and_find_mask_token_indices(sample_info)
            if pass_rate_optimization and (not sample_info["execution_pass"] or len(response_id) > sample_info["budget"]):
                # Preserve row/group cardinality for dispatch, but do not train on
                # an unevaluated fragment or assign a reward to a missing token.
                response_id, tool_output_mask = [], tool_output_mask[:0]
                sample_info["execution_pass"] = []
            responses_ids.append(response_id[:self.config.response_length])
            tool_output_masks.append(tool_output_mask[:self.config.response_length])
            if len(sample_info['execution_pass']) == 0:
                # 通過率優化分支以此值當獎勵（naive.py），沒執行過程式碼的樣本不可拿滿分；其他路徑維持 1.0
                execution_passes.append(0.0 if pass_rate_optimization else 1.0)
            else:
                execution_passes.append(sum(sample_info['execution_pass']) / len(sample_info['execution_pass']))
        
        return responses_ids, tool_output_masks, torch.tensor(execution_passes, dtype=torch.long)

    @contextmanager
    def update_sampling_params(self, **kwargs):
        # update sampling params
        old_sampling_params_args = {}
        if kwargs:
            for key, value in kwargs.items():
                if hasattr(self.sampling_params, key):
                    old_value = getattr(self.sampling_params, key)
                    old_sampling_params_args[key] = old_value
                    setattr(self.sampling_params, key, value)
        try:
            yield
        finally:
            for key, value in old_sampling_params_args.items():
                setattr(self.sampling_params, key, value)

    def check_abnormal_boxed_response(self, response, last_token_num=100):
        '''
        Args:
            response: Tensor
        
        Returns: 
            bool: if the response contain boxed{} response
        '''
        
        # breakpoint()
        pad_token_id = self.tokenizer.encode(self.tokenizer.pad_token)[0]
        response_mask = (response != pad_token_id)
        response_length = response_mask.sum(dim=-1)
        response = response[:response_length] # no pad token
        response = response[-last_token_num:] # the last 100 tokens
        response_str = self.tokenizer.decode(response)
        
        # 在最后100个token中没有boxed{}框的话, 就把结果过滤掉
        boxed_answer = re.findall(r"\\boxed{(.*)}", response_str, re.DOTALL)
        if len(boxed_answer) > 0 and len(boxed_answer[-1]) > 0:
            return True
        else:
            return False

    @torch.no_grad()
    def remove_last_python_output(self, response: str, del_last_token_num=50):
        # breakpoint()
        if response.endswith(self.tokenizer.eos_token):
            response = response.replace(self.tokenizer.eos_token, '')
        # 查找最后一个 ```output 的索引
        output_start_index = response.rfind('```output')
        if output_start_index != -1:
            remove_output_string = response[:output_start_index]
            # 在截断后的字符串中查找最后一个 ```python 的索引
            if "```python" in remove_output_string:
                python_start_index = remove_output_string.rfind('```python')
            elif "``` python" in remove_output_string:
                python_start_index = remove_output_string.rfind('``` python')
            else:
                python_start_index = None

            if python_start_index is not None and python_start_index != -1:
                final_string = remove_output_string[:python_start_index]
            else:
                final_string = remove_output_string
            # else:
            #     raise ValueError(f"Error in remove_last_python_output, response: {response}")
        else:
            final_string = response
            # raise ValueError(f"Error in remove_last_python_output, response: {response}")
        response = final_string
        # 截断时只去掉response, prompt部分保留, 防止prompt为空报错

        if del_last_token_num < 0:
            raise ValueError("del_last_token_num must be nonnegative")
        if del_last_token_num == 0:
            return response
        response_ids = self.tokenizer.encode(response, add_special_tokens=False)[:-del_last_token_num]
        response = self.tokenizer.decode(response_ids)
        return response


    @torch.no_grad()
    def generate_sequences(self, prompts: DataProto, val: bool, **kwargs) -> DataProto:
        do_sample = prompts.meta_info.get("do_sample", True)
        validate = prompts.meta_info.get("validate", False)
        pass_rate_optimization = self.config.get("pass_rate_optimization", False) and do_sample and not validate
        if len(prompts) == 0:
            return _empty_rollout(prompts, self.config.response_length, pass_rate_optimization)

        legacy_cache = vllm_version in ('0.3.1', '0.4.2', '0.5.4', '0.6.3') and self.config.free_cache_engine
        if legacy_cache:
            self.inference_engine.init_cache_engine()

        idx = prompts.batch['input_ids']  # (bs, prompt_length)
        # left-padded attention_mask
        attention_mask = prompts.batch['attention_mask']
        position_ids = prompts.batch['position_ids']

        # used to construct attention_mask
        eos_token_id = prompts.meta_info['eos_token_id']

        batch_size = idx.size(0)

        non_tensor_batch = prompts.non_tensor_batch.copy()
        if 'raw_prompt_ids' not in non_tensor_batch:
            non_tensor_batch['raw_prompt_ids'] = np.array(
                [_pre_process_inputs(self.pad_token_id, idx[i]) for i in range(batch_size)], dtype=object)

        if batch_size != len(non_tensor_batch['raw_prompt_ids']):
            raise RuntimeError('vllm sharding manager is not work properly.')

        if 'multi_modal_data' in non_tensor_batch:
            vllm_inputs = []
            for raw_prompt_ids, multi_modal_data in zip(non_tensor_batch.pop('raw_prompt_ids'),
                                                        non_tensor_batch.pop('multi_modal_data')):
                vllm_inputs.append({'prompt_token_ids': raw_prompt_ids, 'multi_modal_data': multi_modal_data})
        else:
            vllm_inputs = [{
                'prompt_token_ids': raw_prompt_ids
            } for raw_prompt_ids in non_tensor_batch.pop('raw_prompt_ids')]

        valid_n = prompts.meta_info.get('sample_n', 4)
        if not do_sample:
            kwargs = {
                'top_p': 1.0,
                'top_k': -1,
                'min_p': 0.0,
                'temperature': 0,
                'n': 1  # if greedy, only 1 response
            }
        if validate:
            kwargs = {
                'top_p': 1.0,
                'top_k': -1,
                'min_p': 0.0,
                'temperature': 0.6,
                'n': valid_n
            }
        
        # breakpoint()
        # users can customize different sampling_params at different run
        with self.update_sampling_params(**kwargs):
            group_num = self.sampling_params.n
            response, tool_output_masks, execution_passes = self._tir_generate(
                prompts=vllm_inputs,  # because we have already convert it to prompt token id
                sampling_params=self.sampling_params,
                use_tqdm=False,
                validate=validate)

        if not response:
            if legacy_cache:
                self.inference_engine.free_cache_engine()
            return _empty_rollout(prompts, self.config.response_length, pass_rate_optimization)
        if not (len(response) == len(tool_output_masks) == len(execution_passes) == batch_size * group_num):
            raise ValueError("Main rollout row count does not match prompts and sampling n")

        # _tir_generate emits consecutive samples for each local prompt. Keep that mapping through
        # proposal subsampling and retry expansion, including when the main sampling n is one.
        group_sizes = [group_num] * batch_size
        prompt_rows = np.repeat(np.arange(batch_size), group_num)
        if pass_rate_optimization:
            # view(-1)：恰好只有一條失敗時 squeeze() 會變成 0 維，tolist() 回傳 int，下一行 len() 會崩潰
            failed_pass_index = torch.nonzero(execution_passes == 0).view(-1).tolist()
            if not failed_pass_index and tool_output_masks:
                # 全部通过时优先选有工具输出的响应，纯文本批次则从全部响应中选一条。
                code_index = [i for i, mask in enumerate(tool_output_masks) if 0 in mask]
                failed_pass_index = random.sample(code_index or range(len(tool_output_masks)), k=1)

            failed_pass_index = [failed_pass_index] if isinstance(failed_pass_index, int) else failed_pass_index
            if len(failed_pass_index) > batch_size:
                failed_pass_index = random.sample(failed_pass_index, batch_size)
            retry_rows = prompt_rows[failed_pass_index]
            del_last_token_num = self.config.get("del_last_token_num", 200)
            proposals = [
                self.remove_last_python_output(self.tokenizer.decode(response[i]), del_last_token_num)
                for i in failed_pass_index
            ]
            prefixes = [self.tokenizer.encode(proposal, add_special_tokens=False) for proposal in proposals]
            retry_inputs = [
                {"prompt_token_ids": list(vllm_inputs[row]["prompt_token_ids"]) + prefix,
                 "response_budget": self.config.response_length - len(prefix)}
                for row, prefix in zip(retry_rows, prefixes)
            ]
            retry_params = copy.deepcopy(self.sampling_params)
            retry_params.n = self.config.get("pass_rate_n", 8)
            if retry_params.n < 1:
                raise ValueError("pass_rate_n must be positive")
            retry_response, _, retry_passes = self._tir_generate(
                prompts=retry_inputs, sampling_params=retry_params, use_tqdm=False,
                validate=False, pass_rate_optimization=True)
            group_sizes.extend([retry_params.n] * len(retry_rows))
            retry_rows = np.repeat(retry_rows, retry_params.n)
            if not (len(retry_response) == len(retry_passes) == len(retry_rows)):
                raise ValueError("Retry rollout row count does not match proposals and pass_rate_n")

            # The original prompt stays untouched. Only the proposal prefix is masked out of the retry.
            prefixes = [prefix for prefix in prefixes for _ in range(retry_params.n)]
            retry_valid = [bool(result) and len(prefix) + len(result) <= self.config.response_length
                           for prefix, result in zip(prefixes, retry_response)]
            main_count = len(response)
            retry_response = [prefix + result if valid else []
                              for prefix, result, valid in zip(prefixes, retry_response, retry_valid)]
            retry_passes = retry_passes.masked_fill(~torch.tensor(retry_valid, device=retry_passes.device,
                                                                  dtype=torch.bool), 0)
            pass_optim_proposals_len = [-1] * len(response) + [len(prefix) for prefix in prefixes]
            pass_optim_flag = [0] * len(response) + [1] * len(retry_response)
            prompt_rows = np.concatenate((prompt_rows, retry_rows))
            response = response + retry_response
            tool_output_masks = tool_output_masks + [torch.ones(len(item)) for item in retry_response]
            execution_passes = torch.cat((execution_passes, retry_passes), dim=0)

        lengths = torch.tensor([len(row) for row in response], device=idx.device)
        response = pad_2d_list_to_length(response, self.pad_token_id,
                                         max_length=self.config.response_length).to(idx.device)
        tool_output_masks = pad_2d_list_to_length(tool_output_masks, 1,
                                                  max_length=self.config.response_length).to(idx.device).int()
        execution_passes = execution_passes.to(idx.device).int()
        row_index = torch.as_tensor(prompt_rows, dtype=torch.long, device=idx.device)
        idx = idx.index_select(0, row_index)
        attention_mask = attention_mask.index_select(0, row_index)
        position_ids = position_ids.index_select(0, row_index)
        non_tensor_batch = {key: value[prompt_rows] for key, value in non_tensor_batch.items()}
        batch_size = len(prompt_rows)

        seq = torch.cat([idx, response], dim=-1)

        response_length = response.size(1)
        delta_position_id = torch.arange(1, response_length + 1, device=position_ids.device)
        delta_position_id = delta_position_id.unsqueeze(0).expand(batch_size, -1)
        if position_ids.dim() == 3:  # qwen2vl mrope
            delta_position_id = delta_position_id.view(batch_size, 1, -1).expand(batch_size, 3, -1)

        # TODO(sgm): fix position_ids on right_pad
        # prompt: left pad + response: right pad
        # attention_mask: [0,0,0,0,1,1,1,1, | 1,1,1,0,0,0,0,0]
        # position_ids:   [0,0,0,0,0,1,2,3, | 4,5,6,7,8,9,10,11]
        response_position_ids = position_ids[..., -1:] + delta_position_id
        position_ids = torch.cat([position_ids, response_position_ids], dim=-1)
        response_attention_mask = get_eos_mask(response_id=response, eos_token=eos_token_id, dtype=attention_mask.dtype)
        # Retry completions have no appended EOS. PAD can be distinct from EOS,
        # and even when equal the first padding token is not a generated token.
        response_attention_mask *= torch.arange(response_length, device=idx.device)[None, :] < lengths[:, None]
        pass_optim_mask = response_attention_mask.clone()
        if pass_rate_optimization:
            # An embedded EOS would also make the executed suffix invisible to the actor.
            complete = response_attention_mask[main_count:].sum(-1).eq(lengths[main_count:])
            retry_valid = (complete & (lengths[main_count:] > 0)).tolist()
            execution_passes[main_count:].masked_fill_(~complete, 0)
            starts = torch.tensor(pass_optim_proposals_len, device=idx.device)
            pass_optim_mask *= torch.arange(response_length, device=idx.device)[None, :] >= starts[:, None]
        

        attention_mask = torch.cat((attention_mask, response_attention_mask), dim=-1)
        

        # filter execution failed response
        if validate:
            filter_code = True
            filter_abnormal_length = True
            filter_abnormal_boxed_string = True
            filter_ratio = 0.0
            min_response_length = 150
        else:
            filter_code = self.config.get("filter_code", True)
            filter_abnormal_length = self.config.get("filter_abnormal_length", True)
            filter_abnormal_boxed_string = self.config.get("filter_abnormal_boxed_string", True)
            filter_ratio = 0.5
            min_response_length = 150

        # breakpoint()
        if filter_code or filter_abnormal_length or filter_abnormal_boxed_string:
            execution_passes_list = execution_passes.tolist()
            response_length_list = response_attention_mask.sum(dim=-1).tolist()
            kept_index = []
            for size in group_sizes:
                # Main and retry groups may have different sampling counts.
                prompt_kept_flag = []
                start = len(kept_index)
                for global_index in range(start, start + size):
                    flag_code = True
                    flag_length = True
                    flag_boxed_string = True
                    if filter_code:
                        flag_code = execution_passes_list[global_index] == 1
                    if filter_abnormal_length:
                        flag_length = response_length_list[global_index] > min_response_length
                    if filter_abnormal_boxed_string:
                        flag_boxed_string = self.check_abnormal_boxed_response(response[global_index])
                    
                    # pass rate optim部分不进行query内过滤
                    if pass_rate_optimization and pass_optim_flag[global_index]:
                        # _tir_generate marks missing/incomplete attempts with an empty row.
                        prompt_kept_flag.append(int(retry_valid[global_index - main_count]))
                    elif flag_code and flag_length and flag_boxed_string:
                        prompt_kept_flag.append(1)
                    else:
                        prompt_kept_flag.append(0)
                if sum(prompt_kept_flag) < math.ceil(filter_ratio * size):
                    prompt_kept_flag = [0] * size
                kept_index += prompt_kept_flag
        else:
            # kept_index = list(range(len(response)))
            kept_index = [1] * len(response)
            if pass_rate_optimization:
                kept_index[main_count:] = [int(valid) for valid in retry_valid]

        
        # =============== filter code debug ===============
        # breakpoint()
        # if filter_abnormal_boxed_string:
        #     _code_filter_kept_index = np.array([_id for _id, flag in enumerate(kept_index) if flag==1])
        #     _responses_str = self.tokenizer.batch_decode(response, skip_special_tokens=True)
        #     _responses_str = [_responses_str[index] for index in _code_filter_kept_index]
            
        #     for _str in _responses_str:
        #         boxed_answer = re.findall(r"\\boxed{(.*)}", _str, re.DOTALL)
        #         assert len(boxed_answer) > 0 and len(boxed_answer[-1]) > 0, f"{_str}"
        # =================================================


        # all the tp ranks should contain the same data here. data in all ranks are valid
        batch = TensorDict(
            {
                'prompts': idx,
                'responses': response,
                'input_ids': seq,  # here input_ids become the whole sentences
                # 'old_log_probs': log_probs, # we will recompute old log prob with actor
                'attention_mask': attention_mask,
                'tool_output_masks': tool_output_masks,
                'pass_optim_mask': pass_optim_mask,
                'position_ids': position_ids,
                'execution_passes': execution_passes,
            },
            batch_size=batch_size)

        # free vllm cache engine
        if legacy_cache:
            self.inference_engine.free_cache_engine()
        
        # breakpoint()
        non_tensor_batch['code_filter_kept_flag'] = np.array(kept_index)
        if pass_rate_optimization:
            non_tensor_batch['pass_optim_flag'] = np.array(pass_optim_flag)
            # Carry driver-assigned ids in the TensorDict so TP broadcasts them with the prompt tokens.
            source_rows = prompts.batch.get("prompt_row", None)
            batch["prompt_row"] = row_index if source_rows is None else source_rows.index_select(0, row_index)

        return DataProto(batch=batch, non_tensor_batch=non_tensor_batch)



