"""Reward transforms: rewrites of TRL's per-function reward matrix before it is normalised.

:class:`AnchorGate` stops an auxiliary reward (length, format) from paying wrong answers.

Problem. With ``reward_funcs=[correct, short]`` a prompt group without any correct answer varies only
in the auxiliary column. Group standardisation divides by that variation, so a short wrong answer
gets the full two-level advantage however small its weight is (8 rows, 2 short, none correct:
1.620, 1.617, 1.586 for weights 1, 0.1, 0.01 with TRL's formula).

Paper: "Multi-Reward Hacking: From Aggregation-Induced Drift to Trust-Anchored Defense",
arXiv:2610.21404 (2026-10-15), Eq. 6, with anchor channel ``k*`` and ``lambda_k >= 0``::

    f_TAG = R_k* (1 + sum_{k != k*} lambda_k R_k) / (1 + sum_{k != k*} lambda_k)

The gating idea is older: GDPO (arXiv:2601.05242, Eq. 8) conditions the easy reward on the hard one.

Ours, not the paper's:

* The gate is applied per column (``R_k -> R_k* R_k``) in front of TRL's own aggregation. For
  ``sum_then_normalize`` and RLOO the weighted sum is then ``(w* + sum_k w_k) f_TAG`` with
  ``lambda_k = w_k / w*``. For ``normalize_then_sum`` the columns are z-scored separately, so the
  result is *not* f_TAG; only "all rows that fail the anchor are tied" carries over.
* ``threshold``, the NaN rules, the refusal of negative auxiliaries, the metrics.
* The paper chooses the anchor with short probe runs. That election is NOT implemented: name the anchor.
"""

from __future__ import annotations

import torch

from research_rl.trainers.rl_common import RewardContext, RewardTransform, group_deviation_signal


class AnchorGate(RewardTransform):
    """Pay auxiliary rewards only on rows whose anchor reward (e.g. correctness) is positive.

    ``anchor``: name of the reward function (TRL's ``reward_func_names``, must be unique) or its column
    index. With ``a`` the anchor column, a row is *open* if ``a`` is finite and ``a > 0`` (``a >= threshold``
    if a positive ``threshold`` is given). Every other column becomes ``where(open, a * R_k, 0)``; the
    anchor column is unchanged, so a negative anchor value (a penalty) never meets the auxiliaries.

    NaN (= the reward function returned ``None``): a NaN anchor makes the whole row NaN, i.e. TRL
    treats it as unscorable (advantage 0). A NaN auxiliary stays NaN on an open row (TRL's nansum
    counts it as 0, in ``normalize_then_sum`` as the group mean) and becomes 0 on a closed row; the plain product
    ``0 * NaN`` would keep the NaN and untie that row from the other failures under ``normalize_then_sum``.

    Refused with ``ValueError``, because a passing row could then rank at or below a failing one:

    * anchor weight ``<= 0`` or a negative auxiliary weight;
    * a negative auxiliary value under ``normalize_then_sum`` (z-scoring erases its size) or with a
      ``threshold`` (a failing row keeps a positive anchor reward). Use a non-negative bonus instead,
      e.g. ``1`` if the answer is at most ``L`` tokens long;
    * otherwise (sum aggregation) an open row with ``w* + sum_k w_k R_k <= 0``.

    Metrics (over the gathered batch, before gating): ``reward_raw/<name>/mean`` per auxiliary (TRL's
    ``rewards/<name>/mean`` now shows the gated value), ``anchor_gate/all_fail_group_frac`` (groups with a
    scorable row but no open one) and ``anchor_gate/aux_only_group_frac`` (groups in which some weighted
    auxiliary varies and the anchor does not, as TRL would read the ungated columns: only the auxiliaries
    would rank the rows). The second includes groups in which every row passes, where that is
    intended; it does not see groups in which the anchor varies as well.

    Limits. A group without a passing row yields no gradient at all, so a format reward the verifier
    depends on must not be gated: check the format inside the verifier. In a group where every row passes the
    auxiliary still gets the full normalised weight; prefer bounded, binary auxiliaries. RLOO adds
    ``-beta * KL`` and ``reward_clip_range`` after the gate: failing rows are tied up to their KL terms, and
    clipping may merge passing with failing rows. The paper reports a cost: brevity with the gate still
    loses pass@1 against correctness-only training. NOT_TESTED: any effect on a real language model,
    multi-process runs (no test in the repository).
    """

    name = "anchor_gate"

    def __init__(self, anchor: str | int, threshold: float | None = None) -> None:
        if isinstance(anchor, bool) or not isinstance(anchor, (str, int)):
            raise TypeError(f"anchor must be a reward function name or a column index, got {anchor!r}")
        if threshold is not None and not threshold > 0:
            raise ValueError(f"threshold must be > 0 (failing rows must stay closed), got {threshold}")
        self.anchor = anchor
        self.threshold = threshold
        self.name = f"anchor_gate({anchor!r}" + ("" if threshold is None else f", {threshold}") + ")"

    def _column(self, names: tuple[str, ...]) -> int:
        if isinstance(self.anchor, int):
            if not 0 <= self.anchor < len(names):
                raise ValueError(f"anchor column {self.anchor} does not exist; reward functions: {names}")
            return self.anchor
        if names.count(self.anchor) != 1:
            raise ValueError(f"anchor {self.anchor!r} must name exactly one reward function of {names}")
        return names.index(self.anchor)

    def __call__(self, rewards_per_func: torch.Tensor, ctx: RewardContext) -> torch.Tensor:
        rpf = rewards_per_func
        k = self._column(ctx.reward_names)
        aux = [j for j in range(rpf.shape[1]) if j != k]
        weights = ctx.reward_weights.to(torch.float64)
        if not float(weights[k]) > 0 or any(float(weights[j]) < 0 for j in aux):
            raise ValueError(
                f"{self.name} needs a positive anchor weight and non-negative auxiliary weights, got "
                f"{dict(zip(ctx.reward_names, weights.tolist()))}; put the sign into the reward function"
            )
        a = rpf[:, k]
        is_open = torch.isfinite(a) & (a > 0 if self.threshold is None else a >= self.threshold)
        weighted = [j for j in aux if float(weights[j]) > 0]
        self._check_negative(rpf, is_open, k, weighted, weights, ctx)
        self._log(rpf, is_open, k, aux, weighted, ctx)

        out = torch.where(is_open.unsqueeze(1), a.unsqueeze(1) * rpf, torch.zeros_like(rpf))
        out[:, k] = a
        out[torch.isnan(a)] = float("nan")
        return out

    def _check_negative(
        self,
        rpf: torch.Tensor,
        is_open: torch.Tensor,
        k: int,
        weighted: list[int],
        weights: torch.Tensor,
        ctx: RewardContext,
    ) -> None:
        values = rpf[:, weighted].to(torch.float64)
        negative = values < 0  # NaN compares False
        if not bool(negative.any()):
            return
        names = [ctx.reward_names[j] for i, j in enumerate(weighted) if bool(negative[:, i].any())]
        if ctx.aggregation == "normalize_then_sum" or self.threshold is not None:
            why = "normalize_then_sum" if self.threshold is None else "a threshold"
            raise ValueError(
                f"{self.name}: auxiliary rewards {names} are negative on some rows; with {why} a passing "
                "answer could rank below a failing one. Return a non-negative bonus instead"
            )
        score = weights[k] + (values * weights[weighted]).nansum(dim=1)
        if bool((is_open & (score <= 0)).any()):
            raise ValueError(
                f"{self.name}: the auxiliary penalties {names} outweigh the anchor on a passing row "
                f"(anchor weight + weighted auxiliaries = {float(score[is_open].min()):.4g} <= 0), so it would "
                "rank at or below a failing one. Reduce their weights or bound the penalty"
            )

    @staticmethod
    def _log(
        rpf: torch.Tensor,
        is_open: torch.Tensor,
        k: int,
        aux: list[int],
        weighted: list[int],
        ctx: RewardContext,
    ) -> None:
        for j in aux:
            ctx.log_metric(f"reward_raw/{ctx.reward_names[j]}/mean", float(torch.nanmean(rpf[:, j])))

        def groups(row_flags: torch.Tensor) -> torch.Tensor:
            return row_flags.view(-1, ctx.num_generations).any(dim=1)

        def varies(j: int) -> torch.Tensor:
            column = rpf[:, j]
            if ctx.aggregation != "normalize_then_sum":  # nansum: a missing value of a scorable row is 0
                missing = torch.isnan(column) & ~torch.isnan(rpf).all(dim=1)
                column = torch.where(missing, torch.zeros_like(column), column)
            return groups(group_deviation_signal(column, ctx.num_generations))

        all_fail = groups(~torch.isnan(rpf[:, k])) & ~groups(is_open)
        ctx.log_metric("anchor_gate/all_fail_group_frac", float(all_fail.double().mean()))
        aux_varies = torch.zeros_like(all_fail)
        for j in weighted:
            aux_varies |= varies(j)
        ctx.log_metric("anchor_gate/aux_only_group_frac", float((aux_varies & ~varies(k)).double().mean()))
