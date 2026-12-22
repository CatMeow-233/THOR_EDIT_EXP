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
Second reward pass of RayPPOTrainer.fit (switch: ``trainer.reuse_first_reward``,
default off).

``fit`` scores every generated row once before the code filter and the group
filter, and stores the result in ``batch.batch['token_level_scores']``. Every row
that reaches the second scoring pass is one of those rows: the batch in between is
only indexed (code filter, group filter), concatenated with rows kept from earlier
generation rounds (which were scored the same way), reordered by
``_balance_batch`` and joined with ``old_log_probs``. All of these carry
``token_level_scores`` along with the row.

With the switch on, the second pass is skipped and the carried scores are used.
The result is identical whenever the reward function is a deterministic function
of the row. It differs only where today's two passes could already disagree: a
wall-clock verifier timeout that fires in one pass and not in the other. Then the
reused score is the one the filters were computed from.
"""

__all__ = ['final_token_level_scores']


def final_token_level_scores(batch, reward_fn, reuse_first_reward=False, use_rm=False, rm_wg=None):
    """Set ``batch.batch['token_level_scores']`` for the advantage step and return the batch.

    reuse_first_reward=False runs exactly the original code: the reward model (if
    any) and then ``reward_fn`` on the kept rows.
    """
    if reuse_first_reward and _has_first_scores(batch):
        return batch
    if use_rm:
        reward_tensor = rm_wg.compute_rm_score(batch)
        batch = batch.union(reward_tensor)
    # we combine with rule-based rm
    reward_tensor = reward_fn(batch)
    batch.batch['token_level_scores'] = reward_tensor
    return batch


def _has_first_scores(batch):
    keys = batch.batch.keys()
    if 'token_level_scores' not in keys or 'responses' not in keys:
        return False
    return tuple(batch.batch['token_level_scores'].shape) == tuple(batch.batch['responses'].shape)
