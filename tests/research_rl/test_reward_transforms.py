"""AnchorGate against TRL's real advantages.

Reward functions return planted columns; the advantages are the ones TRL's ``GRPOTrainer`` /
``RLOOTrainer`` computes in ``_generate_and_score_completions``. Every property is also checked to
FAIL without the gate (or with a naive product gate), so the checks are not vacuous.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch

pytest.importorskip("trl")
pytest.importorskip("datasets")
pytest.importorskip("accelerate")
from datasets import Dataset

from research_rl.core.config import DataSpec, ExperimentConfig, ModelSpec, OptimSpec, TrainerSpec
from research_rl.frontier.reward_transforms import AnchorGate
from research_rl.models.tiny import build_tiny_llama
from research_rl.trainers import build_run
from research_rl.trainers.rl_common import RewardContext, RewardTransform

NAN = float("nan")
G = 8
SUM_MODES: dict[str, tuple[str, dict[str, Any]]] = {
    "group": ("grpo", {"scale_rewards": "group"}),
    "batch": ("grpo", {"scale_rewards": "batch"}),
    "none": ("grpo", {"scale_rewards": "none"}),
    "rloo": ("rloo", {}),
    "rloo_normalized": ("rloo", {"normalize_advantages": True}),
}
MODES = {**SUM_MODES, "gdpo": ("grpo", {"multi_objective_aggregation": "normalize_then_sum"})}


@pytest.fixture(autouse=True)
def _single_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


class Harness:
    """TRL's advantages for a planted reward matrix (columns: correct, short, tidy)."""

    def __init__(self, tokenizer, tmp_path) -> None:
        self.tokenizer, self.tmp_path = tokenizer, tmp_path
        self.matrix = torch.zeros(1, 3)
        self.runs: dict[Any, Any] = {}

    def _column(self, j: int, name: str):
        def reward(completions, **kwargs):
            assert len(completions) == len(self.matrix)
            return [None if v != v else v for v in self.matrix[:, j].tolist()]

        reward.__name__ = name
        return reward

    def run(self, mode: str, *, transforms=(), skip=False, max_steps=2, run_name=None):
        algorithm, extra = MODES[mode]
        args = {
            "per_device_train_batch_size": G,
            "num_generations": G,
            "max_completion_length": 1,
            "max_steps": max_steps,
            **({"beta": 0.0} if algorithm == "rloo" else {}),
            **extra,
        }
        exp = ExperimentConfig(
            study_id="gate_test",
            model=ModelSpec(name_or_path="tiny-llama-in-memory"),
            data=DataSpec(name="synthetic"),
            trainer=TrainerSpec(algorithm=algorithm, args=args),
            seed=0,
            output_dir=str(self.tmp_path),
            run_name=run_name or mode,
            optim=OptimSpec(skip_zero_advantage_steps=skip),
        )
        return build_run(
            exp,
            train_dataset=Dataset.from_list([{"prompt": f"{a}+1="} for a in range(8)]),
            model=build_tiny_llama(len(self.tokenizer), seed=0),
            processing_class=self.tokenizer,
            reward_funcs=[self._column(j, n) for j, n in enumerate(("correct", "short", "tidy"))],
            reward_transforms=transforms,
        )

    def trainer(self, mode: str):
        if mode not in self.runs:
            self.runs[mode] = self.run(mode)
        return self.runs[mode].trainer

    def advantages(
        self, mode, matrix, weights=(1.0, 1.0, 1.0), gate=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """TRL's advantages and the learning-signal flags for ``matrix`` (groups of ``G`` rows)."""
        trainer = self.trainer(mode)
        self.matrix = torch.as_tensor(matrix, dtype=torch.float32)
        trainer.reward_weights = torch.tensor(weights, dtype=torch.float32)
        trainer.reward_transforms = [] if gate is None else [gate]
        trainer.model.train()
        out = trainer._generate_and_score_completions([{"prompt": "1+1="}] * len(self.matrix))
        return out["advantages"], out["rr_signal"]


@pytest.fixture(scope="module")
def harness(tokenizer, tmp_path_factory):
    return Harness(tokenizer, tmp_path_factory.mktemp("gate"))


class ProductGate(RewardTransform):
    """The naive gate ``R_k * R_anchor``, without NaN rules and without refusals."""

    name = "product"

    def __call__(self, rewards_per_func, ctx):
        out = rewards_per_func * rewards_per_func[:, :1]
        out[:, 0] = rewards_per_func[:, 0]
        return out


def table(correct, short, tidy=None) -> torch.Tensor:
    tidy = [0.0] * len(correct) if tidy is None else tidy
    return torch.tensor([correct, short, tidy], dtype=torch.float32).T


def context(names=("correct", "short"), weights=(1.0, 1.0), aggregation="sum_then_normalize", log=None):
    kwargs = {} if log is None else {"log_metric": lambda k, v: log.__setitem__(k, v)}
    return RewardContext(
        mode="train",
        num_generations=4,
        reward_names=tuple(names),
        reward_weights=torch.tensor(weights),
        aggregation=aggregation,
        algorithm="grpo" if aggregation else "rloo",
        **kwargs,
    )


# ================================================================================== core property
def violations(advantages: torch.Tensor, matrix: torch.Tensor) -> int:
    """Groups in which failing rows are not exactly tied, or a passing row is not above them."""
    bad = 0
    for adv, rows in zip(advantages.view(-1, G), matrix.view(-1, G, 3)):
        correct = rows[:, 0]
        fails, passes = adv[correct == 0], adv[correct == 1]
        tied = len(fails) == 0 or bool((fails == fails[0]).all())
        above = len(fails) == 0 or len(passes) == 0 or bool(passes.min() > fails.max())
        bad += not (tied and above)
    return bad


@pytest.mark.parametrize("mode", MODES)
def test_failing_rows_are_tied_below_passing_rows(harness, mode):
    """Random binary channels, 60 groups, with unscorable anchors (5%) and auxiliaries (10%)."""
    gen = torch.Generator().manual_seed(0)
    matrix = (torch.rand(60 * G, 3, generator=gen) < torch.tensor([0.25, 0.5, 0.6])).float()
    missing = torch.rand(60 * G, 3, generator=gen) < torch.tensor([0.05, 0.10, 0.10])
    matrix[missing] = NAN
    weights = (1.0, 0.3, 2.0)
    gated, _ = harness.advantages(mode, matrix, weights, AnchorGate("correct"))
    assert violations(gated, matrix) == 0
    assert matrix[:, 0].isnan().any() and not gated[matrix[:, 0].isnan()].any()  # unscorable rows
    plain, _ = harness.advantages(mode, matrix, weights)
    assert violations(plain, matrix) > 50  # planted violation: TRL's own aggregation


@pytest.mark.parametrize("mode", MODES)
def test_all_fail_group_gets_no_signal(harness, mode):
    """Two of eight wrong answers are short. Ungated they get the full advantage at any weight."""
    matrix = table([0.0] * G, [1.0, 1.0] + [0.0] * 6)
    reference = {1.0: 1.6200, 0.1: 1.6169, 0.01: 1.5863, 0.001: 1.3317}  # 0.75 w / (0.46291 w + 1e-4)
    for weight, expected in reference.items():
        plain, signal = harness.advantages(mode, matrix, (1.0, weight, 1.0))
        assert signal.all()
        if mode == "group":
            assert plain[0].item() == pytest.approx(expected, abs=2e-3)
        gated, signal = harness.advantages(mode, matrix, (1.0, weight, 1.0), AnchorGate("correct"))
        assert not signal.any()
        # normalize_then_sum centres over the batch once more: zero up to round-off
        assert gated.abs().max() <= (1e-6 if mode == "gdpo" else 0.0)


# ================================================================================== the paper's Eq. 6
def f_tag(row: list[float], lambdas: list[float]) -> float:
    """arXiv:2610.21404 Eq. 6 in plain Python (anchor first)."""
    anchor, *others = row
    numerator = anchor + sum(lam * anchor * r for lam, r in zip(lambdas, others))
    return numerator / (1 + sum(lambdas))


def test_f_tag_reference_values():
    assert [f_tag([p, a], [1.0]) for p, a in ((0, 0), (0, 1), (1, 0), (1, 1))] == [0, 0, 0.5, 1]


@pytest.mark.parametrize("mode", MODES)
def test_gated_advantage_is_the_standardised_paper_rule(harness, mode):
    """lambda_k = w_k / w_anchor. Holds for summed aggregation, not for normalize_then_sum."""
    gen = torch.Generator().manual_seed(3)
    matrix = torch.rand(4 * G, 3, generator=gen)
    matrix[:, 0] = (matrix[:, 0] < 0.5).float() * torch.linspace(0.5, 1, 4 * G)  # fractional anchors
    w = (2.0, 0.5, 1.5)
    gated, _ = harness.advantages(mode, matrix, w, AnchorGate("correct"))
    f = torch.tensor([f_tag(r, [w[1] / w[0], w[2] / w[0]]) for r in matrix.double().tolist()]).double()
    reward = (sum(w) * f).view(-1, G)
    centred = reward - reward.mean(1, keepdim=True)
    if mode == "group":
        centred = centred / (reward.std(1, keepdim=True) + 1e-4)
    elif mode == "batch":
        centred = centred / (reward.std() + 1e-4)
    elif mode.startswith("rloo"):
        centred = centred * G / (G - 1)
        if mode == "rloo_normalized":
            centred = centred / (centred.std() + 1e-4)
    error = (gated.double() - centred.reshape(-1)).abs().max()
    if mode == "gdpo":
        reward_z = centred / (reward.std(1, keepdim=True) + 1e-4)
        z = reward_z / (reward_z.std() + 1e-4)
        assert (gated.double() - z.reshape(-1)).abs().max() > 0.05  # documented: not f_TAG
    else:
        assert error < 1e-5


# ================================================================================== NaN rules
def test_where_form_ties_a_failing_row_with_a_missing_auxiliary(harness):
    """normalize_then_sum: ``0 * NaN`` = NaN counts as the group mean and beats the other failures."""
    matrix = table([1, 1, 0, 0, 0, 0, 0, 0], [1, 1, NAN, 0, 1, 0, 1, 0])
    naive, _ = harness.advantages("gdpo", matrix, gate=ProductGate())
    assert naive[2] > naive[3] + 0.1
    gated, _ = harness.advantages("gdpo", matrix, gate=AnchorGate("correct"))
    assert (gated[2:] == gated[2]).all()


def test_nan_rules_on_the_matrix():
    matrix = torch.tensor([[NAN, 1.0], [1.0, NAN], [0.0, NAN], [0.5, 0.5], [-1.0, 1.0]])
    out = AnchorGate(0)(matrix.clone(), replace(context(), num_generations=len(matrix)))
    expected = torch.tensor([[NAN, NAN], [1.0, NAN], [0.0, 0.0], [0.5, 0.25], [-1.0, 0.0]])
    assert torch.equal(out.isnan(), expected.isnan())
    assert torch.equal(out.nan_to_num(7.0), expected.nan_to_num(7.0))


def test_infinite_anchor_does_not_open_a_row():
    matrix = torch.tensor([[float("inf"), 1.0], [float("inf"), 0.0], [1.0, 1.0], [0.0, 1.0]])
    out = AnchorGate("correct")(matrix.clone(), context())
    assert out[:, 0].tolist() == matrix[:, 0].tolist() and out[:, 1].tolist() == [0.0, 0.0, 1.0, 0.0]


def test_threshold_closes_partially_correct_rows():
    matrix = torch.tensor([[0.49, 1.0], [0.5, 1.0], [1.0, 1.0], [0.0, 1.0]])
    out = AnchorGate("correct", threshold=0.5)(matrix.clone(), context())
    assert out[:, 0].tolist() == matrix[:, 0].tolist()  # the anchor itself is never changed
    assert out[:, 1].tolist() == [0.0, 0.5, 1.0, 0.0]


@pytest.mark.parametrize("mode", MODES)
def test_anchor_penalty_does_not_interact_with_auxiliaries(harness, mode):
    """A caught hack (-1) stays below every honest failure whatever its auxiliaries are."""
    matrix = table([1, 0, 0, -1, -1, 0, 0, 1], [1, 1, 0, 1, 0, 1, 0, 0])
    gated, _ = harness.advantages(mode, matrix, gate=AnchorGate("correct"))
    assert gated[3] == gated[4] < gated[1] == gated[2] < gated[7] < gated[0]
    plain, _ = harness.advantages(mode, matrix)
    assert plain[3] != plain[4]


# ================================================================================== refusals
def test_negative_auxiliary_is_refused_under_normalize_then_sum(harness):
    """7 of 8 correct, one of them with a length penalty of -0.01 (weight 2). The product gate ranks
    this correct answer below the wrong one although w* + w R = 0.98 > 0."""
    matrix = table([1.0] * 7 + [0.0], [-0.01] + [0.0] * 7)
    naive, _ = harness.advantages("gdpo", matrix, (1.0, 2.0, 1.0), ProductGate())
    assert naive[0].item() == pytest.approx(-2.17, abs=0.02) and naive[7].item() == pytest.approx(
        -0.87, abs=0.02
    )
    with pytest.raises(ValueError, match=r"\['short'\] are negative.*normalize_then_sum"):
        harness.advantages("gdpo", matrix, (1.0, 2.0, 1.0), AnchorGate("correct"))
    # the same penalty is harmless in every summed mode ...
    for mode in SUM_MODES:
        gated, _ = harness.advantages(mode, matrix, (1.0, 2.0, 1.0), AnchorGate("correct"))
        assert gated[7] < gated[0] < gated[1]
    # ... and a zero weight switches the column off
    harness.advantages("gdpo", matrix, (1.0, 0.0, 1.0), AnchorGate("correct"))


@pytest.mark.parametrize("mode", SUM_MODES)
def test_penalty_that_outweighs_the_anchor_is_refused(harness, mode):
    ok = table([1.0, 0.0] * 4, [-0.9, -5.0] * 4)  # large penalties on failing rows are discarded
    gated, _ = harness.advantages(mode, ok, gate=AnchorGate("correct"))
    assert gated[0] > gated[1]
    bad = table([1.0, 0.0] * 4, [-0.6, 0.0] * 4, [-0.6, 0.0] * 4)  # each alone would be fine
    naive, _ = harness.advantages(mode, bad, gate=ProductGate())
    assert naive[0] < naive[1]
    with pytest.raises(ValueError, match="outweigh the anchor"):
        harness.advantages(mode, bad, gate=AnchorGate("correct"))
    # a missing auxiliary must not hide the penalty next to it (NaN <= 0 is False)
    missing = table([1.0, 0.0] * 4, [NAN, 0.0] * 4, [-5.0, 0.0] * 4)
    naive, _ = harness.advantages(mode, missing, gate=ProductGate())
    assert naive[0] < naive[1]
    with pytest.raises(ValueError, match="outweigh the anchor"):
        harness.advantages(mode, missing, gate=AnchorGate("correct"))
    # a penalty of exactly the anchor's weight ties the passing with the failing rows
    tie = table([1.0, 0.0] * 4, [-1.0, 0.0] * 4)
    naive, _ = harness.advantages(mode, tie, gate=ProductGate())
    assert naive[0] == naive[1]
    with pytest.raises(ValueError, match="outweigh the anchor"):
        harness.advantages(mode, tie, gate=AnchorGate("correct"))


def test_negative_auxiliary_is_refused_with_a_threshold():
    """0.6 * (1 - 0.5) = 0.3 would rank the passing row below the failing one (0.4)."""
    matrix = torch.tensor([[0.6, -0.5], [0.4, 0.0], [0.0, 0.0], [0.0, 0.0]])
    AnchorGate("correct")(matrix.clone(), context())
    with pytest.raises(ValueError, match="with a threshold"):
        AnchorGate("correct", threshold=0.5)(matrix.clone(), context())


def test_weights_and_anchor_name_are_checked():
    matrix = torch.ones(4, 2)
    for weights in ((0.0, 1.0), (-1.0, 1.0), (1.0, -0.1), (NAN, 1.0)):
        with pytest.raises(ValueError, match="positive anchor weight"):
            AnchorGate("correct")(matrix.clone(), context(weights=weights))
    for anchor in ("typo", 2, -1):
        with pytest.raises(ValueError, match=r"reward functions|exactly one"):
            AnchorGate(anchor)(matrix.clone(), context())
    with pytest.raises(ValueError, match="exactly one"):
        AnchorGate("correct")(matrix.clone(), context(names=("correct", "correct")))
    for bad in (True, None, 0.5):
        with pytest.raises(TypeError):
            AnchorGate(bad)  # type: ignore[arg-type]
    for threshold in (0.0, -1.0, NAN):
        with pytest.raises(ValueError, match="threshold must be > 0"):
            AnchorGate("correct", threshold=threshold)


# ================================================================================== metrics
def test_metrics_describe_the_rewards_before_gating():
    correct = [0, 0, 0, 0] + [1, 1, 1, 1] + [1, 0, 0, 0] + [NAN] * 4 + [0, 0, NAN, 0]
    short = [1, 0, 0, 0, 1, 0, 0, NAN, 1, 0, 0, 0] + [1] * 4 + [0] * 4
    matrix = torch.tensor([correct, short], dtype=torch.float32).T
    log: dict[str, float] = {}
    AnchorGate("correct")(matrix, context(log=log))
    assert log == {
        "reward_raw/short/mean": pytest.approx(7 / 19),
        "anchor_gate/all_fail_group_frac": 2 / 5,  # groups 0 and 4 (group 3 is unscorable)
        "anchor_gate/aux_only_group_frac": 2 / 5,  # groups 0 and 1
    }


@pytest.mark.parametrize("mode", ["group", "none", "rloo", "gdpo"])
def test_aux_only_metric_matches_trls_ungated_advantages(harness, mode):
    """Reference per group: TRL ranks rows by the auxiliary alone, but not by the anchor alone."""
    gen = torch.Generator().manual_seed(5)
    matrix = (torch.rand(60 * G, 3, generator=gen) < torch.tensor([0.06, 0.3, 0.0])).float()
    matrix[: 10 * G, 0] = 1.0  # all rows pass: counted as well
    matrix[10 * G : 14 * G, 1] = 0.0  # nothing varies ...
    matrix[12 * G : 14 * G, 1] = 1.0  # ... unless a missing value counts as 0
    missing = torch.rand(60 * G, 3, generator=gen) < torch.tensor([0.02, 0.2, 0.0])
    matrix[missing] = NAN
    matrix[14 * G : 20 * G] = torch.tensor([0.0, 1.0, 0.0])
    matrix[14 * G : 20 * G : G] = NAN  # an unscorable row does not count as 0

    def ranked(weights) -> torch.Tensor:
        adv, _ = harness.advantages(mode, matrix, weights)
        return (adv.abs() > 1e-3).view(-1, G).any(1)

    expected = float((ranked((0.0, 1.0, 0.0)) & ~ranked((1.0, 0.0, 0.0))).double().mean())
    assert 0.3 < expected < 0.95
    log: dict[str, float] = {}
    aggregation = {"rloo": None, "gdpo": "normalize_then_sum"}.get(mode, "sum_then_normalize")
    ctx = context(("correct", "short", "tidy"), (1.0, 0.1, 0.0), aggregation, log)
    AnchorGate("correct")(matrix.clone(), replace(ctx, num_generations=G))
    assert log["anchor_gate/aux_only_group_frac"] == pytest.approx(expected)


def test_aux_only_metric_sees_missing_auxiliaries():
    """The summed modes read None as 0: short answers [1, 1] beat [None, None] at any weight."""
    matrix = torch.tensor([[0.0, 1.0], [0.0, 1.0], [0.0, NAN], [0.0, NAN]])
    for aggregation, expected in (("sum_then_normalize", 1.0), (None, 1.0), ("normalize_then_sum", 0.0)):
        log: dict[str, float] = {}
        AnchorGate("correct")(matrix.clone(), context(weights=(1.0, 0.1), aggregation=aggregation, log=log))
        assert log["anchor_gate/aux_only_group_frac"] == expected


# ================================================================================== training
@pytest.mark.integration
@pytest.mark.parametrize("mode", ["group", "gdpo", "rloo"])
def test_auxiliary_only_batches_are_skipped_only_with_the_gate(harness, mode):
    harness.matrix = table([0.0] * G, [1.0, 1.0] + [0.0] * 6)
    for transforms, applied in (([], 2), ([AnchorGate("correct")], 0)):
        run = harness.run(mode, transforms=transforms, skip=True, run_name=f"skip_{mode}_{applied}")
        record = run.train()
        assert (record["steps"]["applied_updates"], record["steps"]["skipped_steps"]) == (
            applied,
            2 - applied,
        )
        assert record["advantage_pipeline"]["reward_transforms"] == [t.name for t in transforms]
        history = run.recorder.history("rewards/short/mean")
        assert history == [0.25 if applied else 0.0] * 2
        if transforms:
            assert run.recorder.history("reward_raw/short/mean") == [0.25] * 2
            assert run.recorder.history("anchor_gate/all_fail_group_frac") == [1.0] * 2


def bandit(harness, mode: str, gate, steps: int = 250) -> torch.Tensor:
    """REINFORCE on a 3-action softmax with TRL's advantages; returns the final action probabilities.

    Action 0 solves the task with probability 0.2 (never short), action 1 guesses (short, always
    wrong), action 2 does neither. The start favours the guess.
    """
    gen = torch.Generator().manual_seed(0)
    logits = torch.tensor([0.0, 1.0, 0.0])
    for _ in range(steps):
        probs = torch.softmax(logits, 0)
        actions = torch.multinomial(probs, G, replacement=True, generator=gen)
        solved = (actions == 0) & (torch.rand(G, generator=gen) < 0.2)
        matrix = table(solved.float().tolist(), (actions == 1).float().tolist())
        adv, _ = harness.advantages(mode, matrix, (1.0, 0.1, 1.0), gate)
        score = torch.nn.functional.one_hot(actions, 3) - probs
        logits = logits + 0.3 * (adv.unsqueeze(1) * score).mean(0)
    return torch.softmax(logits, 0)


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["group", "gdpo"])
def test_bandit_collapses_to_the_guess_only_without_the_gate(harness, mode):
    """A toy, not evidence about language models: one seed, TRL's advantage formulas."""
    assert bandit(harness, mode, None)[1] > 0.9
    assert bandit(harness, mode, AnchorGate("correct"))[0] > 0.9
