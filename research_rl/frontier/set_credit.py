"""Credit for set-level objectives: one leave-one-out core, two baseline shapers, one detector.

GRPO and RLOO subtract the mean reward of the groupmates. That is a valid baseline only if a groupmate's
reward does not depend on the response being scored. For a reward of the *set* (diversity, collisions,
best-of-K) it does, and the expected update is no longer the gradient of the objective.

Papers (text checked on 2026-12-22):

* Team-GRPO: "When Rewards Depend on the Group, GRPO Plays a Tournament", arXiv:2611.02404v1 (2026-11-02).
  For ``J = E[(1/K) sum_k r_k]`` with a reward ``r_k = r(y_k; {y_j}_{j != k})`` symmetric in the groupmates,
  Eq. 6 is ``A_k = R(G) - K/(K-1) R(G without y_k)``, ``R(S)`` = total reward recomputed as if ``S`` were the
  whole group. Proposition 6: ``E[sum_k A_k score_k] = K grad J``. App. A.7: the ``alpha`` form.
* MaxPO: "On Advantage Estimates for Max@K Policy Gradients", arXiv:2606.06080v1 (2026-06-04). Eq. 8,
  ``A_i = u_i - v_i``: mean of ``max_{j in S} r_j`` over the K-subsets ``S`` of the ``B`` samples that contain ``i``
  minus the same mean over those that do not. ``(K/B) sum_i A_i score_i`` is unbiased for ``grad E[max of K]``.

Both are "value with y_k minus value without y_k" (:func:`leave_one_out_credit`): giving every member the
group's mean K-subset maximum turns Eq. 6 into K times the max@K advantage (2611.02404, Section 3, names
max@k as a special case; the equality is checked by enumeration in the tests).

Ours, not the papers': the sorting formula for the subset means, the NaN rules, snapping round-off to
exact zeros, our variant of the ``K = 2`` baseline (:class:`TeamCreditShaper`), the refusals below, the detector
(:func:`probe_group_dependence`, :class:`GroupDependenceGuard`) and the metrics.

Assumptions. "Unbiased" needs i.i.d. on-policy samples and a loss with a constant normaliser: RLOO, or GRPO with
``loss_type="dr_grpo"`` or ``"luspo"``. TRL's default ``dapo`` divides by the random number of tokens, so it is
only approximate (warned once). ``grpo`` and ``sapo`` divide each row by its own length, which adds a length
bias (refused). Several epochs per batch, clipping and ``mask_truncated_completions`` bias it as they do GRPO.
Dropping unscorable (NaN) rows makes every baseline unbiased only conditionally on being scorable, as in TRL.

Refused with ``ValueError``: GRPO ``scale_rewards != "none"`` (its scaling would be silently discarded; for binary
rewards, dividing max@K advantages by their own group std returns plain z-scored GRPO) and
``normalize_then_sum``; RLOO ``beta != 0``, ``reward_clip_range`` and ``normalize_advantages``.

Importing this module registers ``"max_at_k"`` and ``"team_credit"`` in ``ADVANTAGE_SHAPERS``. Both are stateless.

NOT_TESTED: any effect on a real language model, multi-process runs, multimodal prompts, ``environment_factory``.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import torch
from trl.trainer.utils import get_callable_name, is_async_callable

from research_rl.core.registry import ADVANTAGE_SHAPERS
from research_rl.trainers.rl_common import AdvantageShaper, ShapedAdvantages, ShaperContext

# An advantage below this fraction of the terms it was computed from (float64) is round-off: set to 0.
_ROUND_OFF = 1e-12


# ---------------------------------------------------------------------------------- core
def leave_one_out_credit(rewards: torch.Tensor, without: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """Advantages ``(n,)`` of one group from its rewards and the rewards recomputed without each member.

    ``rewards[k] = r_k`` (whole group), ``without[j, k]`` = reward of ``j`` in the group without ``k`` (the
    diagonal is ignored). arXiv:2611.02404, App. A.7::

        A_k = r_k - mean_{j != k} without[j, k] + alpha * sum_{j != k} (r_j - without[j, k])

    ``alpha=1`` is Eq. 6 (gradient of the group's reward), ``alpha=0`` credits a response for its own reward
    only. If the rewards ignore the groupmates (``without[j, k] = r_j``) both are the RLOO advantage. Works for
    any set reward you can recompute on ``n - 1`` members, ``n >= 2``. Round-off is returned as exact 0.
    """
    n = rewards.shape[0]
    if n < 2 or tuple(without.shape) != (n, n):
        raise ValueError(f"need n >= 2 rewards and an (n, n) matrix, got {n} and {tuple(without.shape)}")
    r = rewards.to(torch.float64)
    others = ~torch.eye(n, dtype=torch.bool, device=r.device)
    w = torch.where(others, without.to(torch.float64), 0.0)
    r_others = torch.where(others, r.unsqueeze(1), 0.0)
    credit = r - w.sum(0) / (n - 1) + alpha * (r_others - w).sum(0)
    scale = r.abs() + w.abs().sum(0) / (n - 1) + abs(alpha) * (r_others.abs() + w.abs()).sum(0)
    return torch.where(credit.abs() <= _ROUND_OFF * scale, 0.0, credit)


def mean_subset_max(rewards: torch.Tensor, k: int) -> torch.Tensor:
    """Mean of ``max_{j in S} r_j`` over all size-``k`` subsets ``S``, in ``O(n log n)``.

    The ``j``-th smallest value (1-based) is the maximum of ``C(j-1, k-1)`` of the ``C(n, k)`` subsets.
    """
    n = rewards.shape[0]
    if not 1 <= k <= n:
        raise ValueError(f"subset size {k} must be in 1..{n}")
    x = rewards.to(torch.float64).sort().values
    total = math.comb(n, k)
    weights = [math.comb(j - 1, k - 1) / total for j in range(1, n + 1)]  # exact integers, rounded once
    return (torch.tensor(weights, dtype=torch.float64, device=x.device) * x).sum()


def max_at_k_advantage(rewards: torch.Tensor, k: int) -> torch.Tensor:
    """Canonical max@K advantage ``u_i - v_i`` of one group (arXiv:2606.06080, Eq. 8), ``1 <= k <= n - 1``.

    It sums to 0 over the group and ``k=1`` is RLOO. For binary rewards with ``c`` of ``n`` correct it is
    ``w(c) (r_i - c/n)``: a per-prompt weight that favours hard prompts and is 0 for ``c > n - k``.
    """
    n = rewards.shape[0]
    if not 1 <= k <= n - 1:
        raise ValueError(f"max@{k} needs a group of at least {k + 1} samples, got {n}")
    # Shifting by the maximum changes no advantage and makes groups whose k-subsets all have the same
    # maximum (constant, or c > n - k) exact zeros.
    x = rewards.to(torch.float64)
    x = x - x.max()
    drop = [mean_subset_max(torch.cat([x[:i], x[i + 1 :]]), k) for i in range(n)]
    shared = mean_subset_max(x, k).expand(n)
    return leave_one_out_credit(shared, torch.stack(drop).expand(n, n)) / k


# ---------------------------------------------------------------------------------- shapers
class _SetCreditShaper(AdvantageShaper):
    """Preconditions shared by the two front ends."""

    role: ClassVar[Literal["modifier", "baseline"]] = "baseline"

    def __init__(self) -> None:
        self._warned = False

    def _context(self, trainer: Any) -> ShaperContext:
        ctx: ShaperContext | None = trainer.shaper_context
        if ctx is None:
            raise ValueError(f"{self.name}: the trainer provides no rewards (shaper_context is None)")
        conflicts = []
        if ctx.algorithm == "grpo":
            if ctx.scale_rewards != "none":
                conflicts.append(f"scale_rewards={ctx.scale_rewards!r} (set 'none')")
            if ctx.aggregation != "sum_then_normalize":
                conflicts.append(
                    f"multi_objective_aggregation={ctx.aggregation!r} (set 'sum_then_normalize')"
                )
        else:
            if trainer.beta != 0.0:
                conflicts.append(f"beta={trainer.beta} (its KL penalty is a reward term; set 0)")
            if trainer.reward_clip_range:
                conflicts.append(
                    f"reward_clip_range={trainer.reward_clip_range} (clip in the reward function)"
                )
            if trainer.normalize_advantages:
                conflicts.append("normalize_advantages=True (set False)")
        if ctx.loss_reduction == "per_sequence":
            conflicts.append(
                f"loss_type={getattr(trainer, 'loss_type', None)!r} (divides each row by its own length, which "
                "adds a length bias; use 'dr_grpo')"
            )
        if conflicts:
            raise ValueError(
                f"{self.name} computes unnormalised advantages from raw rewards and is not compatible with "
                + "; ".join(conflicts)
            )
        if ctx.loss_reduction == "batch_tokens" and not self._warned:
            self._warned = True
            warnings.warn(
                f"{self.name}: loss_type={getattr(trainer, 'loss_type', None)!r} divides by the number of sampled "
                "tokens, so the gradient estimate is only approximately unbiased; use loss_type='dr_grpo'",
                UserWarning,
                stacklevel=3,
            )
        return ctx


@ADVANTAGE_SHAPERS.register("max_at_k")
class MaxAtKShaper(_SetCreditShaper):
    """Optimise ``E[max of k samples]`` (pass@k for binary rewards) instead of the mean reward.

    :func:`max_at_k_advantage` of every prompt group, from the final scalar rewards (after reward weights and
    reward transforms). ``k=1`` is RLOO. TRL averages over rows, which gives ``grad E[max@k] / k`` per prompt
    (times a constant for ``dr_grpo``).

    Training needs ``k < num_generations`` (``ValueError``); eval groups with too few samples get advantage 0.
    NaN rows get 0 and shrink their group; a group with at most ``k`` scorable rows gets 0.

    Metrics: ``max_at_k/zero_weight_group_frac``, share of the groups with unequal rewards whose advantages are
    all 0; ``max_at_k/weight_vs_rloo``, ``sum |A|`` relative to ``k=1`` on the same rewards. The second one drops
    with ``k``, which acts like a smaller learning rate: compare runs at matched update size.

    Limits. A trade, not a free gain: the paper reports lower pass@1 (39.9 vs 40.7 and 21.8 vs 22.4 for GRPO),
    and its LLM pass@k curves have no intervals. Fix the primary metric before the run.
    """

    name = "max_at_k"

    def __init__(self, k: int = 2) -> None:
        super().__init__()
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be an integer >= 1, got {k!r}")
        self.k = k
        self.name = f"max_at_k({k})"

    def __call__(self, output: Mapping[str, Any], trainer: Any) -> ShapedAdvantages:
        ctx = self._context(trainer)
        if any(isinstance(f, PairwiseReward) for f in trainer.reward_funcs):
            raise ValueError(
                f"{self.name} cannot be combined with a PairwiseReward: choose one set objective"
            )
        if ctx.mode == "train" and self.k >= ctx.num_generations:
            raise ValueError(f"{self.name} needs num_generations > {self.k}, got {ctx.num_generations}")
        groups = ctx.rewards.to("cpu", torch.float64).view(-1, ctx.num_generations)
        shaped = torch.zeros_like(groups)
        mixed = zero = 0
        mass = rloo_mass = 0.0
        for g, rewards in enumerate(groups):
            rows = (~torch.isnan(rewards)).nonzero().squeeze(1)
            r = rewards[rows]
            if len(r) < 2 or bool((r == r[0]).all()):
                continue
            mixed += 1
            if len(r) > self.k:
                shaped[g, rows] = max_at_k_advantage(r, self.k)
            zero += not bool(shaped[g].any())
            mass += float(shaped[g].abs().sum())
            rloo_mass += float((r - r.mean()).abs().sum()) * len(r) / (len(r) - 1)
        if mixed:
            trainer._rr_log(ctx.mode, "max_at_k/zero_weight_group_frac", zero / mixed)
            trainer._rr_log(ctx.mode, "max_at_k/weight_vs_rloo", mass / rloo_mass)
        reference = output["advantages"]
        return ShapedAdvantages(shaped.view(-1)[ctx.local_slice].to(reference))


@ADVANTAGE_SHAPERS.register("team_credit")
class TeamCreditShaper(_SetCreditShaper):
    """Team-GRPO (arXiv:2611.02404): credit each response with what it adds to the group's total reward.

    The group-dependent part of the reward must be a :class:`PairwiseReward` in ``reward_funcs``, which keeps the
    matrices needed to recompute it without a member. All other reward functions are taken to be
    groupmate-independent and get their RLOO advantage, which is what Eq. 6 gives for them; wrap them in
    :class:`GroupDependenceGuard` if unsure. The parts are added with TRL's reward weights.

    ``alpha=1``: gradient of the group's mean reward. Installing the shaper declares that this set-level
    objective is wanted. ``alpha=0``: each response is credited for its own reward only.

    Two scorable responses (``num_generations=2``, or a larger group shrunk by NaN): the teammate's reward
    without ``y_k`` has no pair term, so its mean kernel value is replaced by ``d`` = mean over the *other* prompts
    of this process (0 if there are none): ``b = f_j + lam d`` or ``f_j (1 + lam d)``, and
    ``A_k = r_k - b + alpha (r_j - b)``. ``b`` does not depend on ``y_k``, and ``lam=0`` is exactly RLOO. The
    paper's own baseline also uses the batch-mean distance, but shrinks the missing response's quality from the
    batch mean toward ``f_j`` with a correlation estimated on earlier steps; ours takes ``f_j`` itself (their
    formula at correlation 1), which needs no state. Their Table 14 does not contain this variant. Fewer than two
    scorable responses: 0.

    Also refused: reward transforms (a recomputed reward would miss them), a group split across processes, a
    batch without :class:`PairwiseReward`.

    Limits. Variance is 5.3x RLOO at K=3 and 1.1-2.1x for K >= 4 (paper). For a *symmetric* pairwise
    term and K > 2, GRPO with the coefficient multiplied by ``2(K-1)/(K-2)`` follows the same gradient. A bad
    diversity kernel is optimised more faithfully too. No independent replication known.
    """

    name = "team_credit"

    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        if not math.isfinite(alpha):
            raise ValueError(f"alpha must be finite, got {alpha}")
        self.alpha = float(alpha)
        self.name = f"team_credit({alpha:g})"

    def __call__(self, output: Mapping[str, Any], trainer: Any) -> ShapedAdvantages:
        ctx = self._context(trainer)
        n = ctx.num_generations
        rows = ctx.local_slice
        if rows.start % n or rows.stop % n:
            raise ValueError(
                f"{self.name}: local rows {rows.start}..{rows.stop} split a group of {n} across processes, but "
                "reward functions see local rows only; make the per-device batch a multiple of num_generations"
            )
        columns = [c for c, f in enumerate(trainer.reward_funcs) if isinstance(f, PairwiseReward)]
        if not columns:
            raise ValueError(
                f"{self.name} needs a PairwiseReward in reward_funcs: it cannot recompute other group-dependent "
                "rewards without a member (for ordinary rewards use the RLOO trainer)"
            )
        if trainer.reward_transforms:
            raise ValueError(
                f"{self.name} does not support reward_transforms: put them into the score function"
            )
        rpf = ctx.rewards_per_func.to("cpu", torch.float64)
        weights = trainer.reward_weights.to(rpf)
        ordinary = torch.where(torch.isnan(rpf), 0.0, rpf * weights)
        ordinary[:, columns] = 0.0
        ordinary = ordinary.sum(1)[rows]
        scorable = ~torch.isnan(rpf[rows]).all(1)
        shaped = torch.zeros_like(ordinary)
        for start in range(0, len(shaped), n):
            idx = start + scorable[start : start + n].nonzero().squeeze(1)
            if len(idx) >= 2:
                r = ordinary[idx]
                shaped[idx] = leave_one_out_credit(r, r.unsqueeze(1).expand(-1, len(r)), self.alpha)
        for c in columns:
            shaped += weights[c] * self._pairwise(trainer.reward_funcs[c], rpf[:, c], ctx)
        return ShapedAdvantages(shaped.to(output["advantages"]))

    def _pairwise(self, reward: PairwiseReward, column: torch.Tensor, ctx: ShaperContext) -> torch.Tensor:
        """Local unweighted advantages of one :class:`PairwiseReward`; ``column`` is its gathered reward."""
        n = ctx.num_generations
        local = column[ctx.local_slice]
        cached = torch.tensor(reward.last_rewards, dtype=ctx.rewards_per_func.dtype).to(local)
        same = cached.shape == local.shape and torch.allclose(cached, local, rtol=0, atol=0, equal_nan=True)
        if reward.last_group_size != n or not same:
            raise ValueError(
                f"{self.name}: the matrices kept by {reward.__name__!r} are not those of this batch (called again "
                f"in between, or grouped by {reward.last_group_size} instead of {n})"
            )
        shaped = torch.zeros_like(local)
        levels = [
            (g, group.mean_kernel()) for g, group in enumerate(reward.last_groups) if len(group.rows) > 1
        ]
        for g, group in enumerate(reward.last_groups):
            if len(group.rows) > 1:
                others = [level for h, level in levels if h != g]
                without = group.without(sum(others) / len(others) if others else 0.0)
                shaped[group.rows] = leave_one_out_credit(group.rewards(), without, self.alpha).to(local)
        return shaped


# ---------------------------------------------------------------------------------- pairwise group reward
@dataclass(frozen=True, eq=False)
class _PairGroup:
    """Scorable rows of one group: ``r_k = scores[k] + gain[k] * mean_{j != k} kernel[k, j]``."""

    rows: list[int]
    scores: torch.Tensor
    gain: torch.Tensor  # lam ("add") or lam * scores ("multiply")
    kernel: torch.Tensor  # zero diagonal

    def rewards(self) -> torch.Tensor:
        return self.scores + self.gain * self.kernel.sum(1) / max(len(self.rows) - 1, 1)

    def mean_kernel(self) -> float:
        """Mean over the ordered pairs (needs 2 members)."""
        return float(self.kernel.sum()) / (len(self.rows) * (len(self.rows) - 1))

    def without(self, pair_level: float) -> torch.Tensor:
        """``[j, k]``: reward of ``j`` in the group without ``k`` (needs 2 members).

        With 2 members ``j`` has no groupmate left; ``pair_level`` then stands in for its mean kernel value.
        """
        n = len(self.rows)
        if n == 2:
            pairs = torch.full_like(self.kernel, pair_level)
        else:
            pairs = (self.kernel.sum(1, keepdim=True) - self.kernel) / (n - 2)
        return self.scores.unsqueeze(1) + self.gain.unsqueeze(1) * pairs


def _trainer_of(columns: Mapping[str, Any]) -> Any:
    """The trainer calling a reward function: TRL 1.18 passes its bound ``_log_metric`` as ``log_metric``."""
    owner = getattr(columns.get("log_metric"), "__self__", None)
    return owner if hasattr(owner, "num_generations_eval") else None


def _group_size(prompts: Sequence[Any], columns: Mapping[str, Any]) -> int:
    """Group size of a reward call: the trainer's; outside a trainer the length of the equal-prompt runs."""
    trainer = _trainer_of(columns)
    if trainer is not None:
        n = int(trainer.num_generations if trainer.model.training else trainer.num_generations_eval)
    else:
        n = next((i for i, p in enumerate(prompts) if p != prompts[0]), len(prompts))
    if not prompts or len(prompts) % n or any(prompts[i] != prompts[i - i % n] for i in range(len(prompts))):
        raise ValueError(
            f"{len(prompts)} rows are not whole groups of {n} completions of one prompt (a group split across "
            "processes?); a group-dependent reward would be computed on wrong groups"
        )
    return n


class PairwiseReward:
    """TRL reward function ``score + pairwise term`` that keeps what :class:`TeamCreditShaper` needs.

    With ``f_k = score(...)[k]`` and ``p_k = mean_{j != k} kernel(y_k, y_j)`` over the scorable groupmates::

        combine="add":       r_k = f_k + lam * p_k
        combine="multiply":  r_k = f_k * (1 + lam * p_k)      (quality x distance, as in DARLING)

    ``score`` has TRL's reward signature (``prompts``, ``completions``, ``completion_ids``, dataset columns; ``None``
    = unscorable) and must not depend on groupmates. ``kernel(a, b)`` takes two completions as TRL
    passes them (strings or message lists) and returns a finite float; it need not be symmetric. It is called
    ``K(K-1)`` times per group, so memoise embeddings inside it. Unscorable rows stay ``None`` and are nobody's
    groupmate; a lone scorable row gets its score.

    Without a :class:`TeamCreditShaper` the trainer's own baseline is biased for this reward; it then warns once.
    """

    def __init__(
        self,
        score: Callable[..., Sequence[float | None]],
        kernel: Callable[[Any, Any], float],
        lam: float,
        *,
        combine: Literal["add", "multiply"],
        name: str = "pairwise_reward",
    ) -> None:
        if combine not in ("add", "multiply"):
            raise ValueError(f"combine must be 'add' or 'multiply', got {combine!r}")
        if not math.isfinite(lam):
            raise ValueError(f"lam must be finite, got {lam}")
        self.score = score
        self.kernel = kernel
        self.lam = float(lam)
        self.combine = combine
        self.__name__ = name  # TRL's metric name
        #: Groups, rewards (NaN = unscorable) and group size of the last call.
        self.last_groups: list[_PairGroup] = []
        self.last_rewards: list[float] = []
        self.last_group_size = 0
        self._warned = False

    def __call__(
        self, prompts: list[Any], completions: list[Any], completion_ids: Any = None, **columns: Any
    ) -> list[float | None]:
        self._warn_without_shaper(_trainer_of(columns))
        n = _group_size(prompts, columns)
        scores = self.score(
            prompts=prompts, completions=completions, completion_ids=completion_ids, **columns
        )
        values = [math.nan if s is None else float(s) for s in scores]
        if len(values) != len(prompts):
            raise ValueError(f"{self.__name__}: score returned {len(values)} values for {len(prompts)} rows")
        groups = []
        rewards = [math.nan] * len(values)
        for start in range(0, len(values), n):
            rows = [i for i in range(start, start + n) if not math.isnan(values[i])]
            f = torch.tensor([values[i] for i in rows], dtype=torch.float64)
            kernel = torch.tensor(
                [
                    [0.0 if i == j else float(self.kernel(completions[i], completions[j])) for j in rows]
                    for i in rows
                ],
                dtype=torch.float64,
            ).view(len(rows), len(rows))
            if not bool(torch.isfinite(kernel).all() and torch.isfinite(f).all()):
                raise ValueError(
                    f"{self.__name__}: score and kernel must return finite numbers (or None scores)"
                )
            gain = self.lam * (f if self.combine == "multiply" else torch.ones_like(f))
            group = _PairGroup(rows, f, gain, kernel)
            groups.append(group)
            for i, value in zip(rows, group.rewards().tolist()):
                rewards[i] = value
        self.last_groups, self.last_rewards, self.last_group_size = groups, rewards, n
        return [None if math.isnan(r) else r for r in rewards]

    def _warn_without_shaper(self, trainer: Any) -> None:
        if self._warned or trainer is None or not trainer.model.training:
            return
        if not any(isinstance(s, TeamCreditShaper) for s in getattr(trainer, "advantage_shapers", ())):
            self._warned = True
            warnings.warn(
                f"{self.__name__!r} depends on the groupmates but no TeamCreditShaper is installed: the group "
                "baseline of GRPO/RLOO is biased for it (at num_generations=2 a symmetric term has no effect at "
                "all). Pass advantage_shapers=[TeamCreditShaper()]",
                UserWarning,
                stacklevel=3,
            )


# ---------------------------------------------------------------------------------- detector
@dataclass(frozen=True)
class DependenceReport:
    """``verdict``: ``"dependent"`` (a counterexample was found), ``"not_detected"`` (NOT a proof of
    independence), ``"stochastic"`` (two identical calls differ, cannot be probed), ``"inconclusive"`` (no
    counterexample, but no probed group had unequal rewards, or none had a groupmate to replace)."""

    verdict: Literal["dependent", "not_detected", "stochastic", "inconclusive"]
    detail: str


def _ignore(*args: Any, **kwargs: Any) -> None:
    """``log_extra`` / ``log_metric`` of probe calls."""


def _nan_if_none(rewards: Sequence[float | None]) -> list[float]:
    return [math.nan if r is None else float(r) for r in rewards]


def _moved(a: list[float], b: list[float], tol: float) -> list[int]:
    """Indices where ``a`` and ``b`` differ by more than ``tol``, or where only one of them is NaN."""
    same = [x == y or abs(x - y) <= tol or (math.isnan(x) and math.isnan(y)) for x, y in zip(a, b)]
    return [i for i, s in enumerate(same) if not s]


def probe_group_dependence(
    reward_func: Callable[..., Sequence[float | None]],
    prompts: Sequence[Any],
    completions: Sequence[Any],
    completion_ids: Sequence[Any],
    num_generations: int,
    columns: Mapping[str, Any] | None = None,
    *,
    rewards: Sequence[float | None] | None = None,
    tol: float = 1e-6,
    max_groups: int = 2,
) -> DependenceReport:
    """Does a response's reward change when only a groupmate is replaced? (Our check, not the papers'.)

    For up to ``max_groups`` groups the function is called on that group alone: twice unchanged; then with a
    copy of the best-rewarded member, and with a copy of the worst-rewarded one, in place of a groupmate (creates
    a duplicate); then with a completion of another group in place of a member (creates a stranger). Any other
    member's reward moving by more than ``tol``, or between ``None`` and a number, is a counterexample. Members are
    replaced, not deleted, because a pairwise reward is undefined on one response.

    Groups with unequal rewards are probed first, and without one the verdict is at best ``"inconclusive"``: a
    bonus gated by correctness is invisible while every answer of the group is wrong. ``rewards``: what the
    function returned for this batch, used only for this choice (computed by one more call if missing).
    ``columns``: the other keywords TRL passes; lists with one entry per row are sliced. Costs up to
    ``5 * num_generations`` scored rows per group.

    A dependence that shows only for other contents is not found (for example, a bonus for a second, different
    correct answer while each probed group has one correct answer), nor is one across prompts.
    """
    n = num_generations
    columns = dict(columns or {})
    if columns.get("environments") is not None:
        return DependenceReport("inconclusive", "completions with live environments cannot be swapped")
    columns.update({key: _ignore for key in ("log_extra", "log_metric") if key in columns})

    def score(origin: Sequence[int], sliced: Mapping[str, Any], rows: Sequence[int]) -> list[float]:
        """Rewards of ``rows`` with the completions of the rows ``origin``."""
        return _nan_if_none(
            reward_func(
                prompts=[prompts[i] for i in rows],
                completions=[completions[i] for i in origin],
                completion_ids=[completion_ids[i] for i in origin],
                **sliced,
            )
        )

    everything = range(len(prompts))
    batch = score(everything, columns, everything) if rewards is None else _nan_if_none(rewards)
    ordered = sorted(
        range(0, len(prompts), n),
        key=lambda s: not _moved(batch[s : s + n], [batch[s]] * n, tol),  # unequal rewards first
    )
    probed = informative = 0
    for start in ordered:
        rows = range(start, start + n)
        group = [completions[i] for i in rows]
        rank = [-math.inf if math.isnan(batch[i]) else batch[i] for i in rows]
        best, worst = rank.index(max(rank)), rank.index(min(rank))
        swaps: list[tuple[int, int]] = []  # (member replaced, row its new content comes from)
        for copied in dict.fromkeys((best, worst)):
            swaps += [(m, start + copied) for m in range(n) if group[m] != group[copied]][:1]
        if n > 1:
            # keep the best member, and the worst one too if there is a third
            member = min(range(n), key=lambda m: (m == best, m == worst, -m))
            swaps += [(member, i) for i in everything if completions[i] not in group][:1]
        if not swaps or probed == max_groups:
            continue
        probed += 1
        sliced = {
            key: [v[i] for i in rows] if isinstance(v, (list, tuple)) and len(v) == len(prompts) else v
            for key, v in columns.items()
        }
        base = score(rows, sliced, rows)
        if _moved(base, score(rows, sliced, rows), tol):
            return DependenceReport(
                "stochastic", "two calls with the same arguments returned different rewards"
            )
        informative += bool(_moved(base, [base[0]] * n, tol))
        for member, source in swaps:
            new = score([source if i == rows[member] else i for i in rows], sliced, rows)
            for i in _moved(base, new, tol):
                if i != member:
                    return DependenceReport(
                        "dependent",
                        f"replacing only completion {start + member} (by completion {source}) changed the reward "
                        f"of completion {start + i} from {base[i]:.6g} to {new[i]:.6g}",
                    )
    if not probed:
        return DependenceReport("inconclusive", "no groupmate could be replaced by a different completion")
    if not informative:
        return DependenceReport("inconclusive", f"all rewards were equal within the {probed} probed group(s)")
    return DependenceReport("not_detected", f"no counterexample in {probed} group(s); this is not a proof")


class GroupDependenceGuard:
    """Wraps a TRL reward function and probes it for group dependence, until a batch gives a verdict.

    Opt-in: ``reward_funcs=[GroupDependenceGuard(my_reward)]``. Returned rewards and the metric name are
    unchanged. On ``"dependent"`` it raises ``ValueError`` (``on_dependence="warn"``: warns); a stochastic function
    gives a warning. An ``"inconclusive"`` batch (for example, all answers wrong) warns the first time and the next
    batch is probed again, so a reward that never differs within a group is probed on every batch.
    ``report`` holds the last :class:`DependenceReport`. The probe calls the function again (cost, its own state
    and random numbers). Not for :class:`PairwiseReward`, which is known to depend on the group, async functions
    and reward models (a model scores rows separately).
    """

    def __init__(
        self,
        reward_func: Callable[..., Sequence[float | None]],
        on_dependence: Literal["raise", "warn"] = "raise",
        *,
        tol: float = 1e-6,
        max_groups: int = 2,
    ) -> None:
        if isinstance(reward_func, (PairwiseReward, torch.nn.Module)) or not callable(reward_func):
            raise TypeError(f"cannot guard {type(reward_func).__name__}: expected a plain reward function")
        if is_async_callable(reward_func):
            raise TypeError("cannot guard an async reward function")
        if on_dependence not in ("raise", "warn"):
            raise ValueError(f"on_dependence must be 'raise' or 'warn', got {on_dependence!r}")
        self.reward_func = reward_func
        self.on_dependence = on_dependence
        self.tol = tol
        self.max_groups = max_groups
        self.report: DependenceReport | None = None
        self.__name__ = get_callable_name(reward_func)

    def __call__(
        self, prompts: list[Any], completions: list[Any], completion_ids: Any, **columns: Any
    ) -> Sequence[float | None]:
        rewards = self.reward_func(
            prompts=prompts, completions=completions, completion_ids=completion_ids, **columns
        )
        if self.report is None or self.report.verdict == "inconclusive":
            self._probe(prompts, completions, completion_ids, columns, rewards)
        return rewards

    def _probe(
        self, prompts: Any, completions: Any, completion_ids: Any, columns: dict[str, Any], rewards: Any
    ) -> None:
        first = self.report is None
        n = _group_size(prompts, columns)
        self.report = report = probe_group_dependence(
            self.reward_func,
            prompts,
            completions,
            completion_ids,
            n,
            columns,
            rewards=rewards,
            tol=self.tol,
            max_groups=self.max_groups,
        )
        if report.verdict == "dependent":
            message = (
                f"reward function {self.__name__!r} depends on the groupmates: {report.detail}. The group baseline "
                "of GRPO/RLOO is biased for such a reward; use PairwiseReward with TeamCreditShaper"
            )
            if self.on_dependence == "raise":
                raise ValueError(message)
            warnings.warn(message, UserWarning, stacklevel=3)
        elif report.verdict == "stochastic" or (report.verdict == "inconclusive" and first):
            warnings.warn(
                f"reward function {self.__name__!r} could not be probed for group dependence: {report.detail}",
                UserWarning,
                stacklevel=3,
            )


__all__ = [
    "DependenceReport",
    "GroupDependenceGuard",
    "MaxAtKShaper",
    "PairwiseReward",
    "TeamCreditShaper",
    "leave_one_out_credit",
    "max_at_k_advantage",
    "mean_subset_max",
    "probe_group_dependence",
]
