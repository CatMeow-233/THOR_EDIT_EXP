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
Single Process Actor
"""

import itertools
from typing import Iterable, Tuple
import math
import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from verl import DataProto
from verl.trainer.ppo import core_algos
from verl.workers.actor import BasePPOActor
from verl.utils.py_functional import append_to_dict
from verl.utils.torch_functional import logprobs_from_logits, masked_mean
from verl.utils.ulysses import ulysses_pad_and_slice_inputs, gather_outpus_and_unpad
from verl.utils.seqlen_balancing import rearrange_micro_batches, get_reverse_idx
import verl.utils.torch_functional as verl_F
from verl.utils import chunked_logprob

from flash_attn.bert_padding import pad_input, unpad_input, rearrange, index_first_axis

__all__ = ['DataParallelPPOActor']


class DataParallelPPOActor(BasePPOActor):

    def __init__(
        self,
        config,
        actor_module: nn.Module,
        actor_optimizer: torch.optim.Optimizer = None,
    ):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        self.use_remove_padding = self.config.get('use_remove_padding', False)
        print(f'Actor use_remove_padding={self.use_remove_padding}')
        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        self.compute_entropy_from_logits = torch.compile(verl_F.entropy_from_logits, dynamic=True)

        # Switch actor.fused_logprob.enable (default off): chunked hidden->logprob on the
        # response positions only, never building the [n_tokens, vocab] logits.
        fused_cfg = self.config.get('fused_logprob', None)
        self.fused_logprob = fused_cfg if (fused_cfg is not None and fused_cfg.get('enable', False)) else None
        # Switch actor.entropy_no_grad_if_coeff_zero (default off): with entropy_coeff == 0 the
        # entropy metric is computed without gradient and left out of the loss.
        self.entropy_no_grad_if_coeff_zero = self.config.get('entropy_no_grad_if_coeff_zero', False)

    def _fused_spec(self, labels, keep, temperature, calc_entropy, entropy_grad):
        cfg = self.fused_logprob
        # null/auto: FP32 dW buffer for BF16/FP16 heads; weight: buffer in the weight dtype
        # Dynamo 2.6 can raise KeyError while tracing .get() on a dict subclass
        # when an optional key is absent. Keep the same defaults for partial configs.
        accum = cfg['dw_accum_dtype'] if 'dw_accum_dtype' in cfg else None
        accum = {None: None, 'auto': None, 'weight': 'weight', 'fp32': torch.float32, 'float32': torch.float32}[accum]
        return chunked_logprob.FusedLogprobSpec(labels=labels,
                                                keep=keep,
                                                temperature=temperature,
                                                chunk_size=cfg['chunk_size'] if 'chunk_size' in cfg else 1024,
                                                compute_entropy=calc_entropy,
                                                entropy_grad=entropy_grad and torch.is_grad_enabled(),
                                                accum_dtype=accum)

    def _forward_micro_batch(self, micro_batch, temperature, calc_entropy=True,
                             entropy_grad=True) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns: 
            entropy: # (bs, response_len), None when calc_entropy is False
            log_probs: # (bs, response_len)
        """
        response_length = micro_batch['responses'].size(-1)
        multi_modal_inputs = {}
        if 'multi_modal_inputs' in micro_batch:
            for key in micro_batch['multi_modal_inputs'][0].keys():
                multi_modal_inputs[key] = torch.cat([inputs[key] for inputs in micro_batch['multi_modal_inputs']],
                                                    dim=0)

        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            input_ids = micro_batch['input_ids']
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch['attention_mask']
            position_ids = micro_batch['position_ids']
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)  # (bsz, 3, seqlen) -> (3, bsz, seqlen)

            if self.use_remove_padding:
                input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1),
                                                           attention_mask)  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                if position_ids.dim() == 3:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."),
                                                          indices).transpose(0, 1).unsqueeze(
                                                              1)  # (3, bsz, seqlen) -> (3, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."),
                                                          indices).transpose(0, 1)

                # for compute the log_prob
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

                # pad and slice the inputs if sp > 1
                if self.use_ulysses_sp:
                    input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(input_ids_rmpad, \
                                                                                                position_ids_rmpad, \
                                                                                                sp_size=self.ulysses_sequence_parallel_size)
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(input_ids_rmpad_rolled, None,
                                                                                self.ulysses_sequence_parallel_size)

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

                if self.fused_logprob is not None:
                    keep = chunked_logprob.response_keep_mask_rmpad(indices, seqlen, response_length)
                    if self.use_ulysses_sp:
                        keep, _, _ = ulysses_pad_and_slice_inputs(keep.long().unsqueeze(0), None,
                                                                  self.ulysses_sequence_parallel_size)
                    keep = keep.reshape(-1).bool()
                    spec = self._fused_spec(input_ids_rmpad_rolled, keep, temperature, calc_entropy, entropy_grad)
                    with chunked_logprob.patched_lm_head(self.actor_module, spec):
                        output = self.actor_module(input_ids=input_ids_rmpad,
                                                   attention_mask=None,
                                                   position_ids=position_ids_rmpad,
                                                   **multi_modal_inputs,
                                                   use_cache=False)
                    log_probs, entropy_rmpad = chunked_logprob.unpack_head_output(output.logits, spec)
                    if not calc_entropy:
                        entropy_rmpad = None
                else:
                    # only pass input_ids and position_ids to enable flash_attn_varlen
                    output = self.actor_module(input_ids=input_ids_rmpad,
                                               attention_mask=None,
                                               position_ids=position_ids_rmpad,
                                               **multi_modal_inputs,
                                               use_cache=False)  # prevent model thinks we are generating
                    logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)

                    if temperature != 1.0:  # x / 1.0 == x bit for bit
                        logits_rmpad.div_(temperature)

                    # compute entropy
                    entropy_rmpad = None
                    if calc_entropy:
                        with torch.set_grad_enabled(torch.is_grad_enabled() and entropy_grad):
                            entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)  # ((total_nnz / sp) + pad)

                    # if use_sp: ((total_nnz / sp) + pad) ; if not use_sp: (batch, seqlen)
                    log_probs = logprobs_from_logits(logits=logits_rmpad, labels=input_ids_rmpad_rolled)

                # gather log_prob if sp > 1
                if self.use_ulysses_sp:
                    # gather and unpad for the ulysses sp
                    log_probs = gather_outpus_and_unpad(log_probs, gather_dim=0, unpad_dim=0, padding_size=pad_size)
                    if entropy_rmpad is not None:
                        entropy_rmpad = gather_outpus_and_unpad(entropy_rmpad,
                                                                gather_dim=0,
                                                                unpad_dim=0,
                                                                padding_size=pad_size)
                # pad back to (bsz, seqlen)
                entropy = None
                if entropy_rmpad is not None:
                    full_entropy = pad_input(hidden_states=entropy_rmpad.unsqueeze(-1),
                                             indices=indices,
                                             batch=batch_size,
                                             seqlen=seqlen)
                    entropy = full_entropy.squeeze(-1)[:, -response_length - 1:-1]  # (bsz, response_length)
                full_log_probs = pad_input(hidden_states=log_probs.unsqueeze(-1),
                                           indices=indices,
                                           batch=batch_size,
                                           seqlen=seqlen)

                # only return response part:
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1:-1]  # (bsz, response_length)

            elif self.fused_logprob is not None:  # not using rmpad and no ulysses sp
                keep = chunked_logprob.response_keep_mask_padded(batch_size, seqlen, response_length,
                                                                 input_ids.device)
                labels = torch.roll(input_ids, shifts=-1, dims=1)
                spec = self._fused_spec(labels, keep, temperature, calc_entropy, entropy_grad)
                with chunked_logprob.patched_lm_head(self.actor_module, spec):
                    output = self.actor_module(input_ids=input_ids,
                                               attention_mask=attention_mask,
                                               position_ids=position_ids,
                                               **multi_modal_inputs,
                                               use_cache=False)
                log_probs, entropy = chunked_logprob.unpack_head_output(output.logits, spec)
                log_probs = log_probs.view(batch_size, seqlen)[:, -response_length - 1:-1]
                entropy = entropy.view(batch_size, seqlen)[:, -response_length - 1:-1] if calc_entropy else None
            else:  # not using rmpad and no ulysses sp
                output = self.actor_module(input_ids=input_ids,
                                           attention_mask=attention_mask,
                                           position_ids=position_ids,
                                           **multi_modal_inputs,
                                           use_cache=False)  # prevent model thinks we are generating
                logits = output.logits
                if temperature != 1.0:  # x / 1.0 == x bit for bit
                    logits.div_(temperature)
                logits = logits[:, -response_length - 1:-1, :]  # (bsz, response_length, vocab_size)
                log_probs = logprobs_from_logits(logits, micro_batch['responses'])
                entropy = None
                if calc_entropy:
                    with torch.set_grad_enabled(torch.is_grad_enabled() and entropy_grad):
                        entropy = verl_F.entropy_from_logits(logits)  # (bsz, response_length)

            return entropy, log_probs

    def _optimizer_step(self):
        assert self.config.grad_clip is not None

        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        self.actor_optimizer.step()
        return grad_norm

    def compute_log_prob(self, data: DataProto) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            torch.Tensor: the log_prob tensor
        """
        # set to eval
        self.actor_module.eval()

        micro_batch_size = data.meta_info['micro_batch_size']
        temperature = data.meta_info['temperature']  # temperature must be in the data.meta_info to avoid slient error
        use_dynamic_bsz = data.meta_info['use_dynamic_bsz']

        select_keys = ['responses', 'input_ids', 'attention_mask', 'position_ids']
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = 'multi_modal_inputs' in data.non_tensor_batch.keys()

        if has_multi_modal_inputs:
            num_micro_batches = data.batch.batch_size[0] // micro_batch_size
            non_tensor_select_keys = ['multi_modal_inputs']
            micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
        elif use_dynamic_bsz:
            # split using dynamic bsz
            max_token_len = data.meta_info['max_token_len'] * self.ulysses_sequence_parallel_size
            micro_batches, indices = rearrange_micro_batches(batch=batch, max_token_len=max_token_len)
        else:
            micro_batches = batch.split(micro_batch_size)

        log_probs_lst = []
        for micro_batch in micro_batches:
            if isinstance(micro_batch, DataProto):
                micro_batch = {**micro_batch.batch, **micro_batch.non_tensor_batch}

            with torch.no_grad():
                # the entropy is not used here; skipping it leaves log_probs bit-identical
                _, log_probs = self._forward_micro_batch(micro_batch, temperature=temperature, calc_entropy=False)
            log_probs_lst.append(log_probs)
        log_probs = torch.concat(log_probs_lst, dim=0)

        if use_dynamic_bsz:
            indices = list(itertools.chain.from_iterable(indices))
            assert len(indices) == log_probs.size(0), f"{len(indices)} vs. {log_probs.size()}"
            revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
            log_probs = log_probs[revert_indices]

        return log_probs

    def update_policy(self, data: DataProto):
        # make sure we are in training mode
        self.actor_module.train()
        temperature = data.meta_info['temperature']  # temperature must be in the data.meta_info to avoid slient error
        
        select_keys = ['responses', 'input_ids', 'attention_mask', 'tool_output_masks', 'position_ids', 'old_log_probs', 'advantages', 'pass_optim_mask']
        if self.config.use_kl_loss:
            select_keys.append('ref_log_prob')
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = 'multi_modal_inputs' in data.non_tensor_batch.keys()

        update_steps_per_round = self.config.get("update_steps_per_round", None)
        use_tool_output_mask = self.config.get("use_tool_output_mask", True)
        if update_steps_per_round:
            self.config.ppo_mini_batch_size = int(data.batch.batch_size[0] / update_steps_per_round)
        
        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        if has_multi_modal_inputs:
            num_mini_batches = data.batch.batch_size[0] // self.config.ppo_mini_batch_size
            non_tensor_select_keys = ['multi_modal_inputs']
            dataloader = data.select(select_keys, non_tensor_select_keys).chunk(num_mini_batches)
        else:
            dataloader = batch.split(self.config.ppo_mini_batch_size)
        
        if len(dataloader) > update_steps_per_round:
            dataloader = dataloader[:update_steps_per_round]

        
        metrics = {}
        for epoch in range(self.config.ppo_epochs):
            for batch_idx, data in enumerate(dataloader):
                # split batch into micro_batches
                mini_batch = data
                if has_multi_modal_inputs:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    num_micro_batches = mini_batch.batch.batch_size[0] // self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
                elif self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    # split batch into micro_batches
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                self.actor_optimizer.zero_grad()

                for data in micro_batches:
                    if isinstance(data, DataProto):
                        data = {**data.batch.cuda(), **data.non_tensor_batch}
                    else:
                        data = data.cuda()  # actor device is cpu when using offload

                    responses = data['responses']
                    response_length = responses.size(1)
                    attention_mask = data['attention_mask']
                    tool_output_masks = data['tool_output_masks'] if 'tool_output_masks' in data else None
                    pass_optim_mask = data['pass_optim_mask'] if 'pass_optim_mask' in data else None
                    response_mask = attention_mask[:, -response_length:]
                    if use_tool_output_mask:
                        response_mask = response_mask & tool_output_masks
                    response_mask = response_mask & pass_optim_mask
                    old_log_prob = data['old_log_probs']
                    advantages = data['advantages']

                    
                    clip_ratio = self.config.clip_ratio
                    entropy_coeff = self.config.entropy_coeff
                    clip_ratio_low = self.config.clip_ratio_low if self.config.clip_ratio_low is not None else clip_ratio
                    clip_ratio_high = self.config.clip_ratio_high if self.config.clip_ratio_high is not None else clip_ratio
                    clip_ratio_c = self.config.get("clip_ratio_c", 3.0)
                    loss_agg_mode = self.config.get("loss_agg_mode", "token-mean")
                    grpo_select_alpha = self.config.get("grpo_select_alpha", 0.0)

                    # entropy stays in the autograd graph unless the switch is on and the coefficient is 0
                    entropy_grad = not (self.entropy_no_grad_if_coeff_zero and entropy_coeff == 0)

                    # all return: (bsz, response_length)
                    entropy, log_prob = self._forward_micro_batch(micro_batch=data,
                                                                  temperature=temperature,
                                                                  entropy_grad=entropy_grad)

                    pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = core_algos.compute_policy_loss(
                        old_log_prob=old_log_prob,
                        log_prob=log_prob,
                        advantages=advantages,
                        response_mask=response_mask,
                        cliprange=clip_ratio,
                        cliprange_low=clip_ratio_low,
                        cliprange_high=clip_ratio_high,
                        clip_ratio_c=clip_ratio_c,
                        loss_agg_mode=loss_agg_mode,
                        )
                    # compute entropy loss from entropy
                    entropy_loss = verl_F.masked_mean(entropy, response_mask)
                    
                    # compute policy loss
                    if entropy_grad:
                        policy_loss = pg_loss - entropy_loss * entropy_coeff
                    else:
                        policy_loss = pg_loss  # == pg_loss - finite * 0.0

                    # reject sampling loss
                    if grpo_select_alpha != 0.0:
                        select_mask = advantages > 0.0000001
                        select_mask = select_mask * (response_mask > 0.)
                        select_loss = -1 * torch.sum(select_mask * log_prob) / select_mask.sum().clamp(min=1)
                        policy_loss = policy_loss + grpo_select_alpha * select_loss


                    if self.config.use_kl_loss:
                        ref_log_prob = data['ref_log_prob']
                        # compute kl loss
                        kld = core_algos.kl_penalty(logprob=log_prob,
                                                    ref_logprob=ref_log_prob,
                                                    kl_penalty=self.config.kl_loss_type)
                        kl_loss = masked_mean(kld, response_mask)

                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        metrics['actor/kl_loss'] = kl_loss.detach().item()
                        metrics['actor/kl_coef'] = self.config.kl_loss_coef

                    if self.config.use_dynamic_bsz:
                        # relative to the dynamic bsz
                        loss = policy_loss * (len(data) / self.config.ppo_mini_batch_size)
                    else:
                        loss = policy_loss / self.gradient_accumulation
                    
                    loss.backward()

                    data = {
                        'actor/entropy_loss': entropy_loss.detach().item(),
                        'actor/pg_loss': pg_loss.detach().item(),
                        'actor/pg_clipfrac': pg_clipfrac.detach().item(),
                        'actor/ppo_kl': ppo_kl.detach().item(),
                    }
                    append_to_dict(metrics, data)

                grad_norm = self._optimizer_step()
                data = {'actor/grad_norm': grad_norm.detach().item()}
            append_to_dict(metrics, data)
        
        _data = {'actor/update_steps': len(dataloader)}
        append_to_dict(metrics, _data)
        self.actor_optimizer.zero_grad()
        return metrics
