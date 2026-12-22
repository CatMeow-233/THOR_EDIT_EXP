"""Which prompt-level objective does an advantage rule climb? Exact audit for binary rewards.

Dividing by the group std, balancing classes, or stacking an
:class:`~research_rl.trainers.rl_common.AdvantageShaper` changes how strongly prompts of different
difficulty are weighted, and by how much the whole update is scaled. Without a check such a change is
easily reported as "better credit". This module computes both effects without training.

Identity
--------
Proposition 1 of "Which Way Does the Bias Go? The Implied Objectives of Reward-Dependent Sampling in
RLVR", arXiv:2612.14065v2 (2026-12-12), which credits Davis & Recht, arXiv:2510.13651, for groups of fixed
size. For one prompt with success probability ``p`` and ``q = 1 - p``, rollouts drawn i.i.d. from the
policy that is differentiated, and coefficients ``c_i`` that depend only on the group's rewards::

    E[sum_i c_i grad log pi(tau_i)] = w(p) grad p
    w(p) = E[sum_i c_i (y_i - p)] / (p q)        y_i = 1 if rollout i succeeded

so the rule climbs ``W(p)`` with ``W' = w``. For a group of ``G`` the expectation is a finite sum over the
reward vectors. Everything here is in *sum form*: RLOO has ``w = G``, a group-centred rule ``G - 1``. The
silent-group rate and the gradient mass ``w(p) p q`` by difficulty follow arXiv:2607.00152v1 (2026-06-30);
the mass uses its convention of one logit per prompt (``dp/dlogit = p q``).

Ours, not the papers': the gradient scale relative to RLOO, the stand-in trainer that runs real shapers, the
probes that refuse rules outside the identity, and the settings check :func:`audit_trainer`.

Use :func:`audit_rule` with a plain function on ``(groups, G)`` rewards, with :class:`TRLRule` (TRL 1.18's own
advantages) or with :class:`ShaperRule` (real shapers on top of them); :func:`audit_trainer` builds the
rule from a ResearchRL trainer. For rewards with more than two values :func:`implied_level_weights` gives one
weight per reward level (in general there is no scalar objective then).

Refused (:class:`NotAScalarObjectiveError`): batch-coupled rules (``scale_rewards="batch"``, RLOO
``normalize_advantages``, ``normalize_then_sum``, any shaper that mixes groups), advantages that change with
completion length or token ids, per-token advantages, random rules, losses that divide each row by its own
length (``grpo``, ``sapo``), and the trainer settings listed at :func:`audit_trainer`. The probes for coupling,
length and randomness test finitely many batches: they catch what they exercise, they are not a proof.

Read with care
--------------
* This is the expected direction of the *first* on-policy update for each prompt, before clipping, gradient
  clipping and the optimizer. It does not predict accuracy.
* :attr:`GradientMass.gradient_scale` acts like a learning-rate factor under SGD only. Adam and AdamW nearly
  cancel a constant factor; it then matters through gradient clipping, ``eps``, changes during training and
  other loss terms. arXiv:2612.14065v2 (App. D.2) shows the last case: shrinking the reward term next to a
  fixed KL term cost 9.0 (validation) and 11.8 (test) points of sampled accuracy; a constant factor that
  restored the ratio left 0.0 and 1.4 (greedy: -2.6 and +2.8; one seed, another learning-rate schedule).
  :func:`audit_trainer` accepts no KL term, so these numbers do not transfer to the runs it audits.
* A weight that is not constant means "the objective differs", not "the rule is wrong".
* TRL's default loss (``dapo``) divides by the random token count of the batch, so there ``w`` holds only up
  to a global factor and an error of order 1 / (number of groups) (App. G.5 of the paper; ``scope`` says so).
* Estimated pass rates are plugged in as they are. A prompt with 0 of 8 successes gets mass 0 although its
  true ``p`` may be 0.1, and with 10 or fewer rollouts per prompt the outer difficulty bins hold only rates
  of exactly 0 or 1, i.e. no mass at all. Use many rollouts (64 in arXiv:2607.00152), not the trained group.

NOT_TESTED: the effect of any implied objective on a language model, multi-process runs, vLLM.
"""

from __future__ import annotations

import copy
import itertools
import math
import random
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from trl.trainer.utils import nanstd

from research_rl.trainers.rl_common import (
    AdvantageShaper,
    LossReduction,
    RLRolloutMixin,
    ShapedAdvantages,
    ShaperContext,
    classify_loss_reduction,
    group_deviation_signal,
)

#: Maps ``(groups, G)`` rewards to ``(groups, G)`` advantages; each group on its own.
AdvantageRule = Callable[[torch.Tensor], torch.Tensor]

MAX_ENUMERATED = 4096  # reward vectors enumerated one by one (G <= 12 for binary rewards)
DIFFICULTY_BINS = ("p < 0.1", "0.1 <= p < 0.4", "0.4 <= p <= 0.6", "0.6 < p <= 0.9", "p > 0.9")
_REL_TOL = 1e-5  # relative to the rule's largest advantage; shapers run in float32
# Fields of ``model.generation_config`` that change the sampling distribution, with their inactive value.
# ``None`` is inactive too, except for ``top_k``, for which transformers then uses 50.
_SAMPLER_FIELDS: dict[str, Any] = {
    "top_k": 0,
    "top_p": 1.0,
    "min_p": 0.0,
    "top_h": None,
    "typical_p": 1.0,
    "epsilon_cutoff": 0.0,
    "eta_cutoff": 0.0,
    "repetition_penalty": 1.0,
    "no_repeat_ngram_size": 0,
    "num_beams": 1,
    "guidance_scale": 1.0,
    "min_length": 0,
    "min_new_tokens": 0,
    "bad_words_ids": None,
    "suppress_tokens": None,
    "begin_suppress_tokens": None,
    "sequence_bias": None,
    "forced_bos_token_id": None,
    "forced_eos_token_id": None,
    "exponential_decay_length_penalty": None,
    "watermarking_config": None,
}
_SCOPE: dict[str, str] = {
    "constant": "exact for the expected first on-policy update",
    "batch_tokens": "approximate: the loss divides by the batch's random token count, so w(p) holds up to a "
    "global factor and an error that vanishes for large batches",
}


class NotAScalarObjectiveError(ValueError):
    """The rule or the training setup is outside the identity, so a weight ``w(p)`` would be wrong."""


# ---------------------------------------------------------------------------------- rules
@dataclass(frozen=True)
class TRLRule:
    """TRL 1.18's own advantages for scorable rewards of one reward function, in TRL's order of operations.

    The input are the values the reward function returned. ``reward_weight`` and then ``reward_clip_range`` (RLOO
    only) turn them into the scalar that enters the advantage (:meth:`scalar`).

    ``algorithm="grpo"``: ``scale_rewards`` (``multi_objective_aggregation="sum_then_normalize"``), unbiased
    std, ``1e-4`` in the divisor. ``algorithm="rloo"``: leave-one-out baseline, ``normalize_advantages``.
    The batch-coupled modes are computed as TRL does; :func:`audit_rule` then refuses them.
    ``loss_type`` (GRPO only) decides the loss normaliser, see
    :func:`~research_rl.trainers.rl_common.classify_loss_reduction`.
    """

    algorithm: str = "grpo"
    scale_rewards: str = "group"
    normalize_advantages: bool = False
    loss_type: str = "dapo"
    reward_weight: float = 1.0
    reward_clip_range: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        _ = self.loss_reduction  # rejects unknown algorithms and loss types
        if self.scale_rewards not in ("group", "batch", "none"):
            raise ValueError(f"scale_rewards must be 'group', 'batch' or 'none', got {self.scale_rewards!r}")
        if self.reward_clip_range and self.algorithm != "rloo":
            raise ValueError("reward_clip_range exists for RLOO only")

    @property
    def loss_reduction(self) -> LossReduction:
        return classify_loss_reduction(self.algorithm, self.loss_type)

    def scalar(self, rewards: torch.Tensor) -> torch.Tensor:
        """The weighted (and clipped) rewards, i.e. ``ShaperContext.rewards``."""
        rewards = rewards * self.reward_weight
        return rewards.clamp(*self.reward_clip_range) if self.reward_clip_range else rewards

    def __call__(self, rewards: torch.Tensor) -> torch.Tensor:
        rewards = self.scalar(rewards)
        size = rewards.shape[1]
        if self.algorithm == "rloo":
            total = rewards.sum(dim=1, keepdim=True)
            advantages = rewards - (total - rewards) / (size - 1)
            if self.normalize_advantages:
                advantages = (advantages - torch.nanmean(advantages)) / (
                    nanstd(advantages.reshape(-1)) + 1e-4
                )
            return advantages
        advantages = rewards - torch.nanmean(rewards, dim=1, keepdim=True)
        if self.scale_rewards == "group":
            advantages = advantages / (nanstd(rewards, dim=1, keepdim=True) + 1e-4)
        elif self.scale_rewards == "batch":
            advantages = advantages / (nanstd(rewards.reshape(-1)) + 1e-4)
        return advantages


class _Batch(dict[str, Any]):
    """Generation batch of the stand-in. Looking for a field it does not have is recorded in ``missing``."""

    def __init__(self, missing: list[str], **fields: Any) -> None:
        super().__init__(**fields)
        self._missing = missing

    def __missing__(self, key: str) -> Any:
        self._missing.append(f"output[{key!r}]")
        raise KeyError(f"batch field {key!r}")

    def __contains__(self, key: object) -> bool:
        found = super().__contains__(key)
        if not found:
            self._missing.append(f"output[{key!r}]")
        return found

    def get(self, key: str, default: Any = None) -> Any:
        return super().get(key, default) if key in self else default


class _StandIn:
    """An object with the given attributes. Others come from ``fallback``, or are recorded in ``missing``."""

    trl_advantage_signal: Any

    def __init__(self, path: str, missing: list[str], fallback: Any = None, **fields: Any) -> None:
        self._path, self._missing, self._fallback = path, missing, fallback
        self.__dict__.update(fields)

    def __getattr__(self, name: str) -> Any:  # only called for attributes not set above
        if name.startswith("__"):
            raise AttributeError(name)
        if self._fallback is None:
            self._missing.append(f"{self._path}.{name}")
            raise AttributeError(f"{self._path}.{name}")
        return getattr(self._fallback, name)


def _audited_reward(completions: Any, **_: Any) -> list[float]:
    """Stands for the one reward function an audit assumes; the audit supplies its values, nobody calls it."""
    raise NotAScalarObjectiveError("the audit has no completions to score")


def _stand_in_trainer(
    real: Any, missing: list[str], context: ShaperContext, signal: torch.Tensor, base: TRLRule
) -> _StandIn:
    """What a shaper may read in a single training process; ``real`` (a trainer or ``None``) serves the rest.

    Without ``real``, the settings that ``base`` fixes (one reward function, no KL penalty) are served too.
    """
    fixed: dict[str, Any] = {}
    if real is None:
        fixed = {"reward_funcs": [_audited_reward], "reward_weights": torch.tensor([base.reward_weight])}
        fixed["beta"] = 0.0
        if base.algorithm == "rloo":
            fixed["normalize_advantages"] = base.normalize_advantages
            fixed["reward_clip_range"] = base.reward_clip_range
        else:
            fixed["scale_rewards"] = base.scale_rewards
            fixed["loss_type"] = base.loss_type
    accelerator = _StandIn(
        "trainer.accelerator",
        missing,
        process_index=0,
        local_process_index=0,
        num_processes=1,
        is_main_process=True,
        is_local_main_process=True,
        device=torch.device("cpu"),
        gather=lambda tensor: tensor,
        gather_for_metrics=lambda tensor, use_gather_object=False: tensor,
        reduce=lambda tensor, reduction="sum", scale=1.0: tensor,  # as accelerate does in one process
        pad_across_processes=lambda tensor, dim=0, pad_index=0, pad_first=False: tensor,
    )
    return _StandIn(
        "trainer",
        missing,
        real,
        model=_StandIn("trainer.model", missing, getattr(real, "model", None), training=True),
        accelerator=accelerator,
        num_generations=context.num_generations,
        num_generations_eval=context.num_generations,
        shaper_context=context,
        trl_advantage_signal=signal,
        _metrics={mode: defaultdict(list) for mode in ("train", "eval")},
        _rr_log=lambda mode, key, value: None,  # metrics of an audit go nowhere
        **fixed,
    )


def _copy_shapers(
    shapers: Sequence[AdvantageShaper],
) -> tuple[list[AdvantageShaper], list[Any]]:
    """Deep copies of the shapers, and the random generators among everything that was copied."""
    memo: dict[int, Any] = {}
    copies = copy.deepcopy(list(shapers), memo)
    kinds = (torch.Generator, np.random.Generator, np.random.RandomState, random.Random)
    return copies, [obj for obj in memo.values() if isinstance(obj, kinds)]


def _reseed(generator: Any) -> None:
    seed = int(torch.randint(2**31, ()))
    if isinstance(generator, torch.Generator):
        generator.manual_seed(seed)
    elif isinstance(generator, np.random.Generator):
        generator.bit_generator.state = type(generator.bit_generator)(seed).state
    else:
        generator.seed(seed)


@dataclass(frozen=True)
class ShaperRule:
    """Real :class:`~research_rl.trainers.rl_common.AdvantageShaper` objects on top of a :class:`TRLRule`.

    Every call works on a deep copy of the shapers, so each reward group meets the same frozen state (the
    identity needs state that was fixed before the group) and the originals never change. The shapers get
    float32 advantages, a :class:`~research_rl.trainers.rl_common.ShaperContext` and the running signal as in
    training, through a stand-in trainer that acts as a single process. A shaper that looks for anything else is
    refused; trainer and model attributes are read from ``trainer`` if it is given.

    A frozen state also freezes a random generator the shaper owns, which would pass one draw off as the
    expected weight. Generators of torch, numpy and ``random`` found in the shapers are therefore reseeded in an
    extra run, and the rule is refused if the advantages change. Pseudo-random numbers made from other state
    (say, a seed computed from a step counter) are not recognised.

    Each call runs the shapers on two synthetic completion layouts (4 tokens each; lengths from 1 to 2048
    with other token ids) and refuses if the advantages differ. The prompts are synthetic too: a shaper that
    keeps state per prompt is audited as for a prompt it has not seen yet.
    """

    shapers: Sequence[AdvantageShaper]
    base: TRLRule = TRLRule()
    trainer: Any = None

    @property
    def loss_reduction(self) -> LossReduction:
        return self.base.loss_reduction

    def __call__(self, rewards: torch.Tensor) -> torch.Tensor:
        n = rewards.numel()
        equal = self._run(rewards, torch.full((n,), 4), token=5)
        if _copy_shapers(self.shapers)[1]:
            redrawn = self._run(rewards, torch.full((n,), 4), token=5, reseed=True)
            if _differ(equal, redrawn, max(float(equal.abs().max()), float(redrawn.abs().max()))):
                raise NotAScalarObjectiveError(
                    f"{_name(self)} is random: its advantages change when its own generator is reseeded"
                )
        varied = self._run(rewards, 2 ** (torch.arange(n) * 11 % 12), token=6)  # 1, 2048, 1024, ..., 2
        if _differ(equal, varied, max(float(equal.abs().max()), float(varied.abs().max()))):
            raise NotAScalarObjectiveError(
                f"the advantages of {_name(self)} change with completion length or token ids"
            )
        return equal

    def _run(
        self, rewards: torch.Tensor, lengths: torch.Tensor, token: int, reseed: bool = False
    ) -> torch.Tensor:
        groups, size = rewards.shape
        raw = rewards.reshape(-1).to(torch.float32)
        flat = self.base.scalar(raw)
        mask = (torch.arange(int(lengths.max())) < lengths.unsqueeze(1)).long()
        prompts = (torch.arange(groups) + 1).repeat_interleave(size).unsqueeze(1)
        missing: list[str] = []
        output = _Batch(
            missing,
            prompt_ids=prompts,
            prompt_mask=torch.ones_like(prompts),
            completion_ids=mask * token,
            completion_mask=mask,
            advantages=self.base(rewards).reshape(-1).to(torch.float32),
        )
        is_grpo = self.base.algorithm == "grpo"
        if is_grpo:
            output["num_items_in_batch"] = mask.sum()
        context = ShaperContext(
            mode="train",
            num_generations=size,
            rewards=flat,
            rewards_per_func=raw.unsqueeze(1),
            local_slice=slice(0, flat.numel()),
            loss_reduction=self.loss_reduction,
            algorithm=self.base.algorithm,
            aggregation="sum_then_normalize" if is_grpo else None,
            scale_rewards=self.base.scale_rewards if is_grpo else None,
        )
        trainer = _stand_in_trainer(
            self.trainer, missing, context, group_deviation_signal(flat, size), self.base
        )
        hint = "; if it only needs a trainer setting, pass trainer=..." if self.trainer is None else ""
        shapers, generators = _copy_shapers(self.shapers)
        if reseed:
            for generator in generators:
                _reseed(generator)
        for shaper in shapers:
            try:
                result = shaper(output, trainer)
            except (AttributeError, KeyError, TypeError) as error:
                raise NotAScalarObjectiveError(
                    f"{_name(shaper)} cannot run on rewards alone: {type(error).__name__}: {error}{hint}"
                ) from error
            if missing:  # looked for with a default (getattr, .get, in): training might take another path
                raise NotAScalarObjectiveError(
                    f"{_name(shaper)} looked for {', '.join(missing)}, which the audit does not have{hint}"
                )
            if not isinstance(result, ShapedAdvantages):
                raise TypeError(f"{_name(shaper)} must return ShapedAdvantages, got {type(result).__name__}")
            allowed = [(flat.numel(),), tuple(mask.shape)] if is_grpo else [(flat.numel(),)]
            if tuple(result.advantages.shape) not in allowed:
                raise ValueError(
                    f"{_name(shaper)} returned shape {tuple(result.advantages.shape)}, not in {allowed}"
                )
            output["advantages"] = result.advantages.detach()
            trainer.trl_advantage_signal = RLRolloutMixin._rr_shaped_signal(
                output["advantages"], result.signal, mask
            )
        advantages = output["advantages"]
        if advantages.ndim == 2:
            if bool(((advantages != advantages[:, :1]) & mask.bool()).any()):
                raise NotAScalarObjectiveError(
                    f"{_name(self)} gives the tokens of one rollout different advantages; the identity "
                    "needs one coefficient per rollout"
                )
            advantages = advantages[:, 0]
        return advantages.reshape(groups, size)


def _name(rule: Any) -> str:
    if isinstance(rule, ShaperRule):
        return " + ".join([_name(rule.base), *(_name(s) for s in rule.shapers)])
    if isinstance(rule, TRLRule):
        if rule.algorithm == "rloo":
            text = f"normalize_advantages={rule.normalize_advantages}"
        else:
            text = f"scale_rewards={rule.scale_rewards!r}, loss_type={rule.loss_type!r}"
        if rule.reward_weight != 1.0:
            text += f", reward_weight={rule.reward_weight:g}"
        if rule.reward_clip_range:
            text += f", reward_clip_range={rule.reward_clip_range}"
        return f"TRL {rule.algorithm}({text})"
    name = getattr(rule, "name", None) or getattr(rule, "__name__", None)
    return name if isinstance(name, str) else type(rule).__name__


# ---------------------------------------------------------------------------------- probes and enumeration
def _differ(a: torch.Tensor, b: torch.Tensor, scale: float) -> bool:
    return bool(((a - b).abs() > _REL_TOL * scale).any())


def _apply(rule: AdvantageRule, groups: torch.Tensor) -> torch.Tensor:
    out = rule(groups.clone())
    if not isinstance(out, torch.Tensor) or out.shape != groups.shape:
        shape = tuple(out.shape) if isinstance(out, torch.Tensor) else type(out).__name__
        raise ValueError(f"{_name(rule)} must map {tuple(groups.shape)} rewards to that shape, got {shape}")
    if not bool(torch.isfinite(out).all()):
        raise ValueError(f"{_name(rule)} returned non-finite advantages for rewards {groups.tolist()}")
    return out.detach().to(torch.float64)


def _solo(rule: AdvantageRule, patterns: torch.Tensor) -> torch.Tensor:
    """The rule on every group, one group per call (so that groups cannot influence each other)."""
    return torch.cat([_apply(rule, group.unsqueeze(0)) for group in patterns])


def _shuffled(patterns: torch.Tensor, rng: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    order = torch.stack([torch.randperm(patterns.shape[1], generator=rng) for _ in patterns])
    return patterns.gather(1, order), order


def _refuse_outside_identity(rule: AdvantageRule, sorted_patterns: torch.Tensor) -> float:
    """Raise unless each group's advantages are a function of its own rewards; returns the largest one."""
    rng = torch.Generator().manual_seed(0)
    patterns = torch.cat([sorted_patterns, _shuffled(sorted_patterns, rng)[0]])
    alone = _solo(rule, patterns)
    scale = float(alone.abs().max())
    if scale == 0.0:
        raise ValueError(f"{_name(rule)} returned zero advantages for every probed reward group")
    if _differ(alone, _solo(rule, patterns), scale):
        raise NotAScalarObjectiveError(
            f"{_name(rule)} returns different advantages for the same rewards (random, or it keeps state "
            "between calls)"
        )
    companions = sorted_patterns[[0, -1, len(sorted_patterns) // 2]]
    for group, own in zip(patterns, alone):
        for other in companions:
            first = _apply(rule, torch.stack([group, other]))[0]
            second = _apply(rule, torch.stack([other, group]))[1]
            if _differ(first, own, scale) or _differ(second, own, scale):
                raise NotAScalarObjectiveError(
                    f"{_name(rule)} is batch-coupled: the advantages of {group.tolist()} change when the "
                    f"batch also holds {other.tolist()}, so no weight depends on p alone"
                )
    return scale


def _scope(rule: AdvantageRule) -> str:
    reduction = getattr(rule, "loss_reduction", "constant")
    if reduction not in _SCOPE:
        raise NotAScalarObjectiveError(
            f"the loss of {_name(rule)} divides every rollout by its own length, which reweights the "
            "scores of short and long rollouts; use loss_type='dr_grpo' (or RLOO) for an exact objective"
        )
    return _SCOPE[reduction]


def _check_group_size(num_generations: int) -> None:
    if num_generations < 2:
        raise ValueError(f"num_generations must be at least 2, got {num_generations}")


# ---------------------------------------------------------------------------------- results
@dataclass(frozen=True)
class GradientMass:
    """Expected gradient mass ``|w(p)| p q`` of a set of prompts, one logit per prompt.

    * ``gradient_scale``: ``sum w p q / (G sum p q)``, the expected gradient relative to TRL's RLOO with the same
      loss normaliser (negative if the rule descends). Not an update size under Adam/AdamW: see "Read with
      care" in the module docstring.
    * ``silent_fraction``: expected fraction of groups whose advantages are all zero.
    * ``prompt_share`` / ``mass_share`` / ``rloo_mass_share``: per difficulty bin, the share of
      the prompts, of the rule's mass and of RLOO's mass. The bins are :data:`DIFFICULTY_BINS`.
    """

    num_prompts: int
    gradient_scale: float
    silent_fraction: float
    prompt_share: tuple[float, ...]
    mass_share: tuple[float, ...]
    rloo_mass_share: tuple[float, ...]


@dataclass(frozen=True, eq=False)
class ObjectiveAudit:
    """Exact implied weight of one rule at one group size (see the module docstring).

    ``success_sum[k]`` and ``failure_sum[k]`` are the summed advantages of the successful and failed rollouts
    of a group with ``k`` successes, ``silent[k]`` the fraction of such groups whose advantages are all zero
    (averages over the arrangements). All curves are computed from these numbers.
    """

    label: str
    num_generations: int
    values: tuple[float, float]
    scope: str
    success_sum: tuple[float, ...]
    failure_sum: tuple[float, ...]
    silent: tuple[float, ...]

    def _probabilities(self, p: np.ndarray) -> np.ndarray:
        size = self.num_generations
        k = np.arange(size + 1)
        choose = np.array([float(math.comb(size, int(i))) for i in k])
        return np.asarray(choose * p[..., None] ** k * (1.0 - p[..., None]) ** (size - k))

    def mass(self, p: Any) -> np.ndarray:
        """``w(p) p (1 - p)``, defined on the closed interval (0 at ``p = 0`` and ``p = 1``)."""
        p = _rates(p)
        prob = self._probabilities(p)
        return np.asarray(
            (1.0 - p) * (prob @ np.array(self.success_sum)) - p * (prob @ np.array(self.failure_sum))
        )

    def weight(self, p: Any) -> np.ndarray:
        """``w(p)`` for ``0 < p < 1`` in sum form; divide by ``G`` for a loss that averages rollouts."""
        p = _rates(p)
        if bool(((p == 0.0) | (p == 1.0)).any()):
            raise ValueError("w(p) is defined for 0 < p < 1; use mass(p) at the ends")
        return np.asarray(self.mass(p) / (p * (1.0 - p)))

    def objective(self, p: Any) -> np.ndarray:
        """``W(p)``, the integral of ``w`` from 0 to ``p``."""
        p = _rates(p)
        # w is a polynomial of degree <= G - 1 (Theorem 3 of the paper), so the quadrature is exact.
        nodes, weights = np.polynomial.legendre.leggauss(self.num_generations // 2 + 1)
        inner = np.where(p > 0.0, p, 0.5)[..., None] * (nodes + 1.0) / 2.0
        return np.asarray(p / 2.0 * (self.weight(inner) @ weights))

    def silent_rate(self, p: Any) -> np.ndarray:
        """Probability that every advantage of the group is zero."""
        return np.asarray(self._probabilities(_rates(p)) @ np.array(self.silent))

    @property
    def unanimous_advantage(self) -> tuple[float, float]:
        """Advantage per rollout of an all-failed and of an all-successful group (paper formulas often
        leave this case open; here it is what the code does)."""
        return self.failure_sum[0] / self.num_generations, self.success_sum[-1] / self.num_generations

    @property
    def refill_keeps_weights(self) -> bool:
        """Does discarding unanimous groups and drawing new prompts (DAPO refill) only rescale ``w``?

        Proposition 2 of the paper. It needs zero advantages on unanimous groups and a filter that uses the
        same reward as the advantage (the second part is the caller's to check).
        """
        return self.silent[0] == 1.0 and self.silent[-1] == 1.0

    def _central_weight(self) -> np.ndarray:
        return self.weight(np.linspace(0.05, 0.95, 181))

    @property
    def weight_ratio(self) -> float:
        """``max |w| / min |w|`` over ``0.05 <= p <= 0.95``; ``inf`` if ``w`` is zero or changes sign there."""
        w = self._central_weight()
        if float(w.min()) <= 0.0 <= float(w.max()):
            return math.inf
        return float(np.abs(w).max() / np.abs(w).min())

    @property
    def descends_pass_rate(self) -> bool:
        """Is ``w`` negative over ``0.05 <= p <= 0.95``, i.e. does the rule *lower* every pass rate?"""
        return float(self._central_weight().max()) < 0.0

    def objective_differs(self, tolerance: float = 0.01) -> bool:
        """Is the implied objective something else than the mean pass rate (``w`` not constant, or negative)?"""
        return self.weight_ratio > 1.0 + tolerance or self.descends_pass_rate

    def gradient_mass(self, pass_rates: Any) -> GradientMass:
        """Where the update goes on prompts with these pass rates (one number in [0, 1] per prompt)."""
        p = _rates(pass_rates).reshape(-1)
        reference = p * (1.0 - p)
        mass = self.mass(p)
        if p.size == 0 or float(np.abs(mass).sum()) == 0.0 or float(reference.sum()) == 0.0:
            raise ValueError("the gradient mass is zero: every pass rate is 0 or 1, or there are none")
        index = (p >= 0.1).astype(int) + (p >= 0.4) + (p > 0.6) + (p > 0.9)

        def share(amount: np.ndarray) -> tuple[float, ...]:
            binned = np.bincount(index, weights=amount, minlength=len(DIFFICULTY_BINS))
            return tuple(float(x) for x in binned / amount.sum())

        return GradientMass(
            num_prompts=int(p.size),
            gradient_scale=float(mass.sum() / (self.num_generations * reference.sum())),
            silent_fraction=float(self.silent_rate(p).mean()),
            prompt_share=share(np.ones_like(p)),
            mass_share=share(np.abs(mass)),
            rloo_mass_share=share(reference),
        )

    def to_dict(self, pass_rates: Any = None) -> dict[str, Any]:
        """JSON-ready report on ``p = 0.05, 0.10, ..., 0.95`` (e.g. for ``ExperimentRecorder.set_extra``).

        Without ``pass_rates`` the gradient mass is that of a uniform grid of 1001 pass rates.
        """
        p = np.linspace(0.05, 0.95, 19)
        w, ratio, middle = self.weight(p), self.weight_ratio, float(self.weight(0.5))
        mass = asdict(self.gradient_mass(np.linspace(0.0, 1.0, 1001) if pass_rates is None else pass_rates))
        return {
            "rule": self.label,
            "scope": self.scope,
            "num_generations": self.num_generations,
            "reward_values": list(self.values),
            "pass_rates": "uniform on [0, 1]" if pass_rates is None else "supplied",
            "gradient_mass": {k: list(v) if isinstance(v, tuple) else v for k, v in mass.items()},
            "difficulty_bins": list(DIFFICULTY_BINS),
            "p": [round(float(x), 2) for x in p],
            "weight": w.tolist(),
            "relative_weight": (w / middle).tolist() if middle != 0.0 else None,
            "objective": self.objective(p).tolist(),
            "silent_rate": self.silent_rate(p).tolist(),
            "weight_ratio": ratio if math.isfinite(ratio) else None,
            "objective_differs": self.objective_differs(),
            "descends_pass_rate": self.descends_pass_rate,
            "unanimous_advantage": list(self.unanimous_advantage),
            "refill_keeps_weights": self.refill_keeps_weights,
        }

    def summary(self, pass_rates: Any = None) -> str:
        """The report as text."""
        r = self.to_dict(pass_rates)
        m = r["gradient_mass"]
        verdict = "DIFFERS from" if r["objective_differs"] else "is proportional to"
        if r["descends_pass_rate"]:
            verdict = "DESCENDS"
        lines = [
            f"{self.label}, G={self.num_generations} ({self.scope})",
            f"gradient scale relative to RLOO: {m['gradient_scale']:.3f} (pass rates: {r['pass_rates']})",
            "w(p)/w(0.5): "
            + ", ".join(
                f"{float(self.weight(p) / self.weight(0.5)):.3f} at p={p}" for p in (0.05, 0.2, 0.8, 0.95)
            )
            if r["relative_weight"]
            else "w(0.5) = 0",
            f"objective {verdict} the mean pass rate (max |w| / min |w| = {self.weight_ratio:.3f})",
            f"silent groups: {m['silent_fraction']:.1%}; advantage of all-failed / all-successful groups: "
            f"{self.unanimous_advantage[0]:.3g} / {self.unanimous_advantage[1]:.3g}",
            "share of gradient mass (RLOO's share):",
            *(
                f"  {name}: {own:.1%} ({rloo:.1%})"
                for name, own, rloo in zip(DIFFICULTY_BINS, m["mass_share"], m["rloo_mass_share"])
            ),
            "Expected direction per prompt, not a prediction of accuracy.",
        ]
        return "\n".join(lines)


def _rates(p: Any) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    if not bool(((p >= 0.0) & (p <= 1.0)).all()):  # also rejects NaN
        raise ValueError("pass rates must lie in [0, 1]")
    return p


# ---------------------------------------------------------------------------------- entry points
def audit_rule(
    rule: AdvantageRule, num_generations: int, *, values: tuple[float, float] = (0.0, 1.0)
) -> ObjectiveAudit:
    """Exact implied objective of ``rule`` for binary rewards.

    ``rule`` maps a float64 ``(groups, G)`` tensor of rewards to advantages of that shape, treating each row
    on its own. ``values`` are the rewards of a failed and of a successful rollout (for :class:`TRLRule` and
    :class:`ShaperRule`: before the reward weight). A plain function is
    audited as the token-sum estimator ``sum_i c_i grad log pi(tau_i)``; :class:`TRLRule` and
    :class:`ShaperRule` also know their loss normaliser.

    Up to ``G = 12`` all ``2^G`` reward vectors are evaluated, one group per call. Above, one vector per success
    count is used; the rule must then be permutation equivariant (tested on 4 random orders per count).
    Raises :class:`NotAScalarObjectiveError` for rules outside the identity. The global torch RNG is untouched.
    """
    _check_group_size(num_generations)
    low, high = (float(v) for v in values)
    if low == high or not (math.isfinite(low) and math.isfinite(high)):
        raise ValueError(f"values must be two different finite rewards, got {values}")
    scope = _scope(rule)
    size = num_generations
    # Row k: k successes first, then failures.
    by_count = (torch.arange(size) < torch.arange(size + 1).unsqueeze(1)).to(torch.float64)

    def reward(success: torch.Tensor) -> torch.Tensor:  # not torch.where with two floats: that is float32
        return torch.tensor([low, high], dtype=torch.float64)[success.long()]

    with torch.random.fork_rng(devices=[]):
        scale = _refuse_outside_identity(rule, reward(by_count))
        if 2**size <= MAX_ENUMERATED:
            success = torch.tensor(list(itertools.product((0.0, 1.0), repeat=size)), dtype=torch.float64)
            advantages = _solo(rule, reward(success))
        else:
            success, advantages = by_count, _solo(rule, reward(by_count))
            rng = torch.Generator().manual_seed(1)
            for _ in range(4):
                shuffled, order = _shuffled(by_count, rng)
                if _differ(_solo(rule, reward(shuffled)), advantages.gather(1, order), scale):
                    raise NotAScalarObjectiveError(
                        f"{_name(rule)} depends on the order of the rollouts; exact enumeration of such a rule "
                        f"needs 2^G <= {MAX_ENUMERATED} reward vectors, got G={size}"
                    )
    count = success.sum(dim=1).long()

    def average(per_group: torch.Tensor) -> tuple[float, ...]:
        total = torch.zeros(size + 1, dtype=torch.float64).index_add_(0, count, per_group)
        return tuple((total / torch.bincount(count, minlength=size + 1)).tolist())

    return ObjectiveAudit(
        label=_name(rule),
        num_generations=size,
        values=(low, high),
        scope=scope,
        success_sum=average((advantages * success).sum(dim=1)),
        failure_sum=average((advantages * (1.0 - success)).sum(dim=1)),
        silent=average((advantages.abs() <= _REL_TOL * scale).all(dim=1).to(torch.float64)),
    )


def implied_level_weights(
    rule: AdvantageRule, num_generations: int, values: Sequence[float], probabilities: Sequence[float]
) -> np.ndarray:
    """``W_l = E[sum_i c_i 1(r_i = values[l])]`` for rewards with finitely many levels, by enumeration.

    With ``P_l = P(r = values[l])`` the expected update is ``sum_l W_l grad log P_l``. In general it is not the
    gradient of a function of the mean reward, so no scalar objective is reported. (Extension of Proposition
    1 of arXiv:2612.14065 by the same conditioning argument.) Same refusals as :func:`audit_rule`.
    """
    _check_group_size(num_generations)
    levels = torch.tensor(list(values), dtype=torch.float64)
    prob = np.asarray(probabilities, dtype=np.float64)
    if len(set(levels.tolist())) != len(levels) or prob.shape != (len(levels),):
        raise ValueError("values must be distinct and probabilities must match them")
    if bool((prob < 0.0).any()) or abs(float(prob.sum()) - 1.0) > 1e-9:
        raise ValueError(f"probabilities must be non-negative and sum to 1, got {prob.tolist()}")
    if len(levels) ** num_generations > MAX_ENUMERATED:
        raise ValueError(f"{len(levels)}^{num_generations} reward vectors exceed the limit {MAX_ENUMERATED}")
    _scope(rule)

    def tensor(vectors: Iterable[tuple[int, ...]]) -> torch.Tensor:
        return torch.tensor(list(vectors))

    ordered = tensor(itertools.combinations_with_replacement(range(len(levels)), num_generations))
    every = tensor(itertools.product(range(len(levels)), repeat=num_generations))
    with torch.random.fork_rng(devices=[]):
        _refuse_outside_identity(rule, levels[ordered])
        advantages = _solo(rule, levels[every]).numpy()
    index = every.numpy()
    chance = prob[index].prod(axis=1)
    return np.array(
        [float(chance @ (advantages * (index == level)).sum(axis=1)) for level in range(len(levels))]
    )


def _inherited_sampler_settings(trainer: Any) -> dict[str, Any]:
    """Active sampler settings that ``generate`` takes from the model because TRL left them ``None``."""
    if trainer.use_vllm or getattr(trainer, "rollout_func", None) is not None:
        return {}  # generation_config is not used
    active = {}
    for name, inactive in _SAMPLER_FIELDS.items():
        if getattr(trainer.generation_config, name, None) is None:
            value = getattr(trainer.model.generation_config, name, None)
            if value is None and name == "top_k":
                value = 50
            if value is not None and value != inactive:
                active[name] = value
    return active


def _settings_outside_identity(trainer: Any) -> list[str]:
    """Settings of a ResearchRL GRPO/RLOO trainer under which the update is not ``w(p) grad p``."""
    args = trainer.args
    reasons = list(trainer._rr_skip_conflicts())  # loss terms besides the advantage: KL, entropy, MoE aux
    if trainer._rr_algorithm == "rloo" and trainer.beta != 0.0:
        reasons.append(f"RLOO beta={trainer.beta} puts log-probabilities into the reward")
    if len(trainer.reward_funcs) != 1:
        reasons.append(f"{len(trainer.reward_funcs)} reward functions: their sum is not binary in general")
    if trainer.reward_transforms:
        reasons.append("reward_transforms are not part of the audit")
    if getattr(trainer, "multi_objective_aggregation", None) == "normalize_then_sum":
        reasons.append("normalize_then_sum divides by the std of the whole batch")
    if trainer.mask_truncated_completions:
        reasons.append("mask_truncated_completions drops rollouts by their length")
    if trainer.num_iterations > 1 or args.gradient_accumulation_steps % args.steps_per_generation:
        reasons.append(
            "a generation batch is used by more than one update (off-policy after the first): needs "
            "num_iterations=1 and gradient_accumulation_steps a multiple of steps_per_generation"
        )
    if trainer.top_p < 1.0 or (trainer.top_k or 0) > 0 or (trainer.min_p or 0.0) > 0.0:
        reasons.append("top_p/top_k/min_p sample from another distribution than the loss differentiates")
    if trainer.repetition_penalty != 1.0 or args.generation_kwargs:
        reasons.append("repetition_penalty/generation_kwargs change the sampler but not the loss")
    inherited = _inherited_sampler_settings(trainer)
    if inherited:
        reasons.append(
            f"model.generation_config or transformers' defaults set {inherited}, which the loss ignores"
        )
    if getattr(trainer, "top_entropy_quantile", 1.0) < 1.0:
        reasons.append("top_entropy_quantile keeps tokens by their entropy")
    if trainer.use_vllm and getattr(trainer, "vllm_importance_sampling_correction", False):
        reasons.append("vllm_importance_sampling_correction multiplies tokens by importance ratios")
    return reasons


def audit_trainer(trainer: Any, *, values: tuple[float, float] = (0.0, 1.0)) -> ObjectiveAudit:
    """Audit a ``ResearchGRPOTrainer`` / ``ResearchRLOOTrainer``: its advantages, shapers and loss.

    ``values`` are what the single reward function returns for a failed and a successful rollout; the
    reward weight and RLOO's ``reward_clip_range`` are taken from the trainer. Assumed, not checked: the function
    returns only these two values; a custom ``rollout_func`` or a vLLM server samples from the current policy; for
    vision models, the image tokens TRL suppresses while sampling have negligible probability. The shapers' state
    is taken as it is now and left unchanged.

    Raises :class:`NotAScalarObjectiveError` naming every offending setting: KL penalty, entropy bonus, MoE
    aux loss, several reward functions, reward transforms, ``normalize_then_sum``, ``mask_truncated_completions``,
    a generation batch used by more than one update, truncated or penalised sampling (also if it comes from
    ``model.generation_config``), ``top_entropy_quantile``, vLLM importance correction; then the refusals of
    :func:`audit_rule`.
    """
    if not isinstance(trainer, RLRolloutMixin):
        raise TypeError(f"audit_trainer needs a ResearchRL GRPO/RLOO trainer, got {type(trainer).__name__}")
    t: Any = trainer
    reasons = _settings_outside_identity(t)
    if reasons:
        raise NotAScalarObjectiveError("no scalar objective for this trainer: " + "; ".join(reasons))
    weight = float(t.reward_weights[0])
    if t._rr_algorithm == "rloo":
        clip = tuple(t.reward_clip_range) if t.reward_clip_range else None
        base = TRLRule(
            "rloo",
            normalize_advantages=bool(t.normalize_advantages),
            reward_weight=weight,
            reward_clip_range=clip,
        )
    else:
        base = TRLRule("grpo", scale_rewards=t.scale_rewards, loss_type=t.loss_type, reward_weight=weight)
    rule = ShaperRule(tuple(t.advantage_shapers), base, trainer=t) if t.advantage_shapers else base
    return audit_rule(rule, int(t.num_generations), values=values)
