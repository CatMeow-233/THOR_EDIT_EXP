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
Order of the colocated actor -> vLLM hand-over (switch:
``actor_rollout_ref.rollout.offload_actor_before_kv_cache``, default off).

Stock order in ``FSDPVLLMShardingManager.__enter__`` plus
``ActorRolloutRefWorker.generate_sequences``::

    actor params loaded to GPU -> state_dict -> wake_up() (weights AND KV cache
    mapped) -> update_params -> offload actor

so the peak holds the actor parameters, the vLLM weights and the whole KV pool at
once. With the switch on (and a vLLM whose ``LLM.wake_up`` takes ``tags``; it does
in vLLM 0.8.5, vllm/entrypoints/llm.py)::

    wake_up(tags=['weights']) -> update_params -> drop the state_dict ->
    offload actor -> wake_up(tags=['kv_cache'])

The weights vLLM serves and the KV pool it maps are the same as before, so
generation is unchanged; only the peak during the hand-over is lower. Sleep stays
at level 1, so the level-1 CPU backup of the vLLM weights is still restored by
the first wake_up and then overwritten (that traffic is not removed here).
"""

import inspect

__all__ = ['wake_up_accepts_tags', 'sync_then_offload_then_kv']


def wake_up_accepts_tags(engine) -> bool:
    wake_up = getattr(engine, 'wake_up', None)
    if wake_up is None:
        return False
    try:
        return 'tags' in inspect.signature(wake_up).parameters
    except (TypeError, ValueError):
        return False


def sync_then_offload_then_kv(engine, params_box: list, update_params, offload_actor):
    """Map weights, load ``params_box.pop()``, release it, offload the actor, map the KV cache.

    ``params_box`` is a one-element list holding the actor state_dict; it is popped
    so that this function holds the last reference and the actor tensors it views
    can be freed before ``offload_actor`` runs.
    """
    engine.wake_up(tags=['weights'])
    params = params_box.pop()
    update_params(params)
    del params
    offload_actor()
    engine.wake_up(tags=['kv_cache'])
