"""Set-level credit: max@K and Team-GRPO advantages, PairwiseReward, the group-dependence detector.

References are independent of the implementation: enumeration of all subsets / all answer tuples of a
tabular softmax policy, finite differences of the enumerated objective, closed forms and constants printed in
the papers, and TRL's own trainers on the tiny model.
"""

from __future__ import annotations

import itertools
import math
import warnings
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("trl")
pytest.importorskip("datasets")
pytest.importorskip("accelerate")
from datasets import Dataset

from research_rl.core.config import DataSpec, ExperimentConfig, ModelSpec, TrainerSpec
from research_rl.core.registry import ADVANTAGE_SHAPERS
from research_rl.frontier.set_credit import (
    GroupDependenceGuard,
    MaxAtKShaper,
    PairwiseReward,
    TeamCreditShaper,
    leave_one_out_credit,
    max_at_k_advantage,
    mean_subset_max,
    probe_group_dependence,
)
from research_rl.models.model_interface import snapshot
from research_rl.models.tiny import build_tiny_llama
from research_rl.trainers import build_run
from research_rl.trainers.rl_common import ShaperContext, classify_loss_reduction

NAN = float("nan")


@pytest.fixture(autouse=True)
def _single_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


# ---------------------------------------------------------------------------------- stub trainer
class StubTrainer(SimpleNamespace):
    """What the shapers read from a trainer; rewards in float64 so that identities hold to 1e-12."""

    def __init__(
        self, reward_funcs, n, *, weights=None, algorithm="rloo", loss_type=None, mode="train", **kw
    ):
        super().__init__(
            reward_funcs=reward_funcs,
            reward_weights=torch.tensor(weights or [1.0] * len(reward_funcs), dtype=torch.float64),
            reward_transforms=[],
            advantage_shapers=[],
            num_generations=n,
            num_generations_eval=n,
            model=SimpleNamespace(training=mode == "train"),
            beta=0.0,
            reward_clip_range=None,
            normalize_advantages=False,
            loss_type=loss_type,
            logs={},
        )
        self.algorithm, self.mode = algorithm, mode
        self.aggregation = "sum_then_normalize" if algorithm == "grpo" else None
        self.scale_rewards = "none" if algorithm == "grpo" else None
        self.__dict__.update(kw)

    def _log_metric(self, name, value):  # TRL passes this bound method to reward functions
        pass

    def _rr_log(self, mode, name, value):
        self.logs[name] = value

    def shape(self, shaper, matrix, local=None) -> torch.Tensor:
        matrix = matrix.to(torch.float64)
        rewards = (matrix * self.reward_weights).nansum(1)
        rewards[torch.isnan(matrix).all(1)] = NAN
        local = local or slice(0, len(matrix))
        self.shaper_context = ShaperContext(
            mode=self.mode,
            num_generations=self.num_generations if self.mode == "train" else self.num_generations_eval,
            rewards=rewards,
            rewards_per_func=matrix,
            local_slice=local,
            loss_reduction=classify_loss_reduction(self.algorithm, self.loss_type),
            algorithm=self.algorithm,
            aggregation=self.aggregation,
            scale_rewards=self.scale_rewards,
        )
        n_local = local.stop - local.start
        result = shaper({"advantages": torch.zeros(n_local, dtype=torch.float64)}, self)
        assert result.signal is None  # zeros are exact, so "advantage != 0" is the signal
        return result.advantages

    def run(self, shaper, prompts, completions) -> torch.Tensor:
        """Reward functions called as TRL calls them, then the shaper."""
        self.advantage_shapers = [shaper]
        columns = [
            f(
                prompts=prompts,
                completions=completions,
                completion_ids=completions,
                log_metric=self._log_metric,
            )
            for f in self.reward_funcs
        ]
        matrix = torch.tensor([[NAN if v is None else v for v in c] for c in columns], dtype=torch.float64).T
        return self.shape(shaper, matrix)


def table_reward(values):
    def table(completions, **kwargs):
        return [values[c] for c in completions]

    return table


# ---------------------------------------------------------------------------------- enumeration tools
def expected_update(advantage, logits: torch.Tensor, n: int) -> torch.Tensor:
    """``E[sum_k A_k score_k]`` over all ``n``-tuples of answers; ``score(y) = e_y - pi`` for softmax logits."""
    pi = logits.softmax(0)
    total = torch.zeros_like(pi)
    for ys in itertools.product(range(len(pi)), repeat=n):
        a = advantage(list(ys))
        prob = math.prod(float(pi[y]) for y in ys)
        for y, value in zip(ys, a.tolist()):
            total[y] += prob * value
            total -= prob * value * pi
    return total


def finite_difference(objective, logits: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    grad = torch.zeros_like(logits)
    for i in range(len(logits)):
        step = torch.zeros_like(logits)
        step[i] = eps
        grad[i] = (objective((logits + step).softmax(0)) - objective((logits - step).softmax(0))) / (2 * eps)
    return grad


def expectation(value, n: int):
    """``pi -> E[value(y_1..y_n)]`` by enumeration."""

    def objective(pi):
        return sum(
            math.prod(float(pi[y]) for y in ys) * value(ys)
            for ys in itertools.product(range(len(pi)), repeat=n)
        )

    return objective


LOGITS = torch.tensor([0.3, -0.7, 0.9, 0.1], dtype=torch.float64)
QUALITY = [1.0, 0.55, 0.2, -0.3]
DISTANCE = [[0.0, 0.9, 0.3, 0.5], [0.9, 0.0, 0.7, 0.2], [0.3, 0.7, 0.0, 1.1], [0.5, 0.2, 1.1, 0.0]]
SKEW = [[0.1, 0.9, 0.3, 0.5], [0.4, 0.0, 0.7, 0.2], [0.8, -0.7, 0.2, 1.1], [0.5, 0.6, 0.1, 0.3]]


def group_reward(ys, combine, kernel, lam):
    """Independent definition of the pairwise reward of every member of ``ys``."""
    out = []
    for k, y in enumerate(ys):
        mates = [m for j, m in enumerate(ys) if j != k]
        p = sum(kernel[y][m] for m in mates) / len(mates)
        out.append(QUALITY[y] + lam * p if combine == "add" else QUALITY[y] * (1 + lam * p))
    return out


def pairwise(combine="multiply", kernel=DISTANCE, lam=2.0, scores=QUALITY) -> PairwiseReward:
    return PairwiseReward(table_reward(scores), lambda a, b: kernel[a][b], lam, combine=combine)


def mean_centred(ys, combine, kernel, lam):
    r = torch.tensor(group_reward(ys, combine, kernel, lam), dtype=torch.float64)
    return r - r.mean()


# ---------------------------------------------------------------------------------- max@K
def brute_max_at_k(r, k):
    """arXiv:2606.06080, Eq. 8, by listing the subsets."""
    n = len(r)

    def mean_max(sets):
        sets = list(sets)
        return sum(max(r[j] for j in s) for s in sets) / len(sets)

    others = [[j for j in range(n) if j != i] for i in range(n)]
    u = [mean_max((*s, i) for s in itertools.combinations(others[i], k - 1)) for i in range(n)]
    v = [mean_max(itertools.combinations(others[i], k)) for i in range(n)]
    return torch.tensor([a - b for a, b in zip(u, v)], dtype=torch.float64)


@pytest.mark.parametrize("k", range(1, 8))
@pytest.mark.parametrize("ties", [False, True])
def test_max_at_k_equals_subset_enumeration(k, ties):
    g = torch.Generator().manual_seed(k)
    r = torch.randn(8, dtype=torch.float64, generator=g) * 3 + 5
    if ties:
        r = r.round()
    a = max_at_k_advantage(r, k)
    assert torch.allclose(a, brute_max_at_k(r.tolist(), k), rtol=0, atol=1e-13)
    assert abs(float(a.sum())) < 1e-12
    subsets = [max(s) for s in itertools.combinations(r.tolist(), k)]
    assert float(mean_subset_max(r, k)) == pytest.approx(sum(subsets) / len(subsets), abs=1e-13)
    if k == 1:
        assert torch.allclose(a, r - (r.sum() - r) / 7, rtol=0, atol=1e-13)


def test_binary_weights_and_exact_zeros():
    """``w(c) (r - c/B)`` with the weights of B=8, K=2 (hard-coded), 0 for constant groups and c > B - K."""
    expected = {1: 8 / 7, 2: 20 / 21, 3: 16 / 21, 4: 4 / 7, 5: 8 / 21, 6: 4 / 21, 7: 0.0}
    for c, w in expected.items():
        r = torch.tensor([1.0] * c + [0.0] * (8 - c), dtype=torch.float64)
        a = max_at_k_advantage(r, 2)
        assert torch.allclose(a, w * (r - c / 8), rtol=0, atol=1e-14)
        assert bool((a == 0).all()) == (w == 0)
    for value in (0.0, 0.1, 1e6 + 0.1):
        assert not max_at_k_advantage(torch.full((8,), value), 3).any()
    # A tiny but real weight is not mistaken for round-off: B=40, K=20, c=20 -> w = 40 / (20 * C(39, 19)).
    r = torch.tensor([1.0] * 20 + [0.0] * 20, dtype=torch.float64)
    w = 40 / (20 * math.comb(39, 19))
    assert torch.allclose(max_at_k_advantage(r, 20), w * (r - 0.5), rtol=1e-9, atol=0)
    assert w < 1e-10


@pytest.mark.parametrize("bad", [0, 4])
def test_max_at_k_rejects_impossible_sizes(bad):
    with pytest.raises(ValueError):
        max_at_k_advantage(torch.tensor([0.0, 1.0, 0.5, 0.2]), bad)
    with pytest.raises(ValueError):
        MaxAtKShaper(0)


@pytest.mark.parametrize(("n", "k"), [(4, 1), (4, 2), (4, 3), (3, 2)])
def test_max_at_k_gradient(n, k):
    """Real shaper: ``(K/B) E[sum A score]`` is the finite-difference gradient of ``E[max of K]``."""
    trainer = StubTrainer([table_reward(QUALITY)], n)
    shaper = MaxAtKShaper(k)
    got = expected_update(lambda ys: trainer.run(shaper, ["p"] * n, ys), LOGITS, n) * k / n
    true = finite_difference(expectation(lambda ys: max(QUALITY[y] for y in ys), k), LOGITS)
    assert torch.allclose(got, true, rtol=0, atol=1e-9)
    if k > 1:
        # Planted violation, the paper's biased L1O variant: mean of the others' expected improvements.
        def biased(ys):
            r = [QUALITY[y] for y in ys]
            s = torch.zeros(n, dtype=torch.float64)
            for i in range(n):
                sets = list(itertools.combinations([r[j] for j in range(n) if j != i], k - 1))
                s[i] = sum(max(r[i] - max(c), 0.0) for c in sets) / len(sets)
            return s - (s.sum() - s) / (n - 1)

        wrong = expected_update(biased, LOGITS, n) * k / n
        assert not torch.allclose(wrong, true, rtol=0, atol=1e-3)


def test_max_at_k_is_team_credit_of_the_shared_maximum():
    """2611.02404 Eq. 6 with every member paid the group's mean K-subset maximum = K times max@K."""
    r = torch.tensor([0.2, 1.4, 1.4, -0.5, 0.9, 0.0], dtype=torch.float64)
    n = len(r)

    def total(values, k):  # R(S) = |S| * mean of the subset maxima, by enumeration
        maxima = [max(s) for s in itertools.combinations(values, k)]
        return len(values) * sum(maxima) / len(maxima)

    for k in (1, 2, 5):
        values = r.tolist()
        eq6 = [total(values, k) - n / (n - 1) * total(values[:i] + values[i + 1 :], k) for i in range(n)]
        assert (max_at_k_advantage(r, k) * k).tolist() == pytest.approx(eq6, abs=1e-12)


def test_max_at_k_groups_nan_slice_and_metrics():
    trainer = StubTrainer([table_reward([])], 4)
    rewards = [1, 0, 0, 0] + [1, 1, 1, 0] + [NAN, 1, 0, 0] + [1, 0, NAN, NAN] + [0.1] * 4
    matrix = torch.tensor(rewards).unsqueeze(1)
    a = trainer.shape(MaxAtKShaper(2), matrix).view(5, 4)
    assert torch.allclose(a[0], brute_max_at_k([1.0, 0.0, 0.0, 0.0], 2))
    assert not a[1].any()  # c = 3 > B - K
    assert a[2, 0] == 0 and torch.allclose(a[2, 1:], brute_max_at_k([1.0, 0.0, 0.0], 2))
    assert not a[3].any() and not a[4].any()  # 2 scorable rows <= k; constant
    assert trainer.logs["max_at_k/zero_weight_group_frac"] == 2 / 4
    rloo = [brute_max_at_k(g, 1).abs().sum() for g in ([1, 0, 0, 0], [1, 1, 1, 0], [1, 0, 0], [1, 0])]
    assert trainer.logs["max_at_k/weight_vs_rloo"] == pytest.approx(float(a.abs().sum() / sum(rloo)))
    # another process's rows of the same gathered batch
    assert torch.equal(trainer.shape(MaxAtKShaper(2), matrix, local=slice(8, 12)), a[2])


def test_max_at_k_group_too_small_raises_in_training_only():
    matrix = torch.tensor([[1.0], [0.0]])
    with pytest.raises(ValueError, match="num_generations > 2"):
        StubTrainer([table_reward([])], 2).shape(MaxAtKShaper(2), matrix)
    assert not StubTrainer([table_reward([])], 2, mode="eval").shape(MaxAtKShaper(2), matrix).any()
    assert not StubTrainer([table_reward([])], 1, mode="eval").shape(MaxAtKShaper(1), matrix).any()


# ---------------------------------------------------------------------------------- team credit
REWARDS = [("multiply", DISTANCE), ("add", DISTANCE), ("add", SKEW), ("multiply", SKEW)]


@pytest.mark.parametrize(("combine", "kernel"), REWARDS)
@pytest.mark.parametrize("n", [2, 3, 4])
def test_team_credit_gradient(n, combine, kernel):
    """Real reward + real shaper: ``E[sum A score]`` is K times the finite-difference gradient of J.

    A single prompt, so the pair term of the n = 2 baseline is 0."""
    trainer = StubTrainer([pairwise(combine, kernel)], n)
    shaper = TeamCreditShaper()
    got = expected_update(lambda ys: trainer.run(shaper, ["p"] * n, ys), LOGITS, n)
    objective = expectation(lambda ys: sum(group_reward(ys, combine, kernel, 2.0)) / n, n)
    true = n * finite_difference(objective, LOGITS)
    assert torch.allclose(got, true, rtol=0, atol=1e-8)
    wrong = expected_update(lambda ys: mean_centred(ys, combine, kernel, 2.0), LOGITS, n)
    cosine = float(torch.nn.functional.cosine_similarity(wrong, true, dim=0))
    assert cosine < 0.999  # GRPO's estimator points elsewhere, whatever its scale


@pytest.mark.parametrize("alpha", [0.0, 0.5])
@pytest.mark.parametrize("n", [2, 3])
def test_alpha_is_the_weight_of_the_externality(n, alpha):
    """Theorem 1: the update is ``K g_alpha``, ``g_alpha = E[(own + alpha ext) score]`` (enumerated)."""
    trainer = StubTrainer([pairwise()], n)
    got = expected_update(lambda ys: trainer.run(TeamCreditShaper(alpha), ["p"] * n, ys), LOGITS, n)

    def uncentred(ys):  # r_k + alpha * (groupmates' rewards), no baseline
        r = torch.tensor(group_reward(ys, "multiply", DISTANCE, 2.0), dtype=torch.float64)
        return r + alpha * (r.sum() - r)

    assert torch.allclose(got, expected_update(uncentred, LOGITS, n), rtol=0, atol=1e-10)


@pytest.mark.parametrize(("combine", "kernel"), REWARDS)
def test_two_samples_take_the_pair_term_from_the_other_prompts(combine, kernel):
    """K=2 with a second prompt: exact values, and still unbiased for the first prompt's gradient."""
    trainer = StubTrainer([pairwise(combine, kernel)], 2)
    shaper = TeamCreditShaper()

    a = trainer.run(shaper, ["p", "p", "q", "q"], [1, 3, 0, 2])
    expected = []
    for ys, zs in (([1, 3], [0, 2]), ([0, 2], [1, 3])):
        d = 2.0 * (kernel[zs[0]][zs[1]] + kernel[zs[1]][zs[0]]) / 2  # lam * mean kernel of the other prompt
        for y in reversed(ys):  # the teammate
            b = QUALITY[y] + d if combine == "add" else QUALITY[y] * (1 + d)
            expected.append(sum(group_reward(ys, combine, kernel, 2.0)) - 2 * b)
    assert a.tolist() == pytest.approx(expected)

    pi = LOGITS.softmax(0)

    def averaged(ys):  # marginalise the other prompt's answers
        out = torch.zeros(2, dtype=torch.float64)
        for zs in itertools.product(range(4), repeat=2):
            weight = float(pi[zs[0]] * pi[zs[1]])
            out += weight * trainer.run(shaper, ["p", "p", "q", "q"], [*ys, *zs])[:2]
        return out

    got = expected_update(averaged, LOGITS, 2)
    objective = expectation(lambda ys: sum(group_reward(ys, combine, kernel, 2.0)) / 2, 2)
    assert torch.allclose(got, 2 * finite_difference(objective, LOGITS), rtol=0, atol=1e-8)


@pytest.mark.parametrize("combine", ["add", "multiply"])
def test_two_samples_are_compared_within_their_prompt(combine):
    """Pair term off (lam = 0): RLOO of every prompt. A saturated prompt gets 0 however the other prompts do;
    a baseline made of the other prompts' rewards would give +-2 here."""
    scores = [1.0, 1.0, 0.0, 0.0, 0.7, 0.2]
    ones = [[1.0] * 6] * 6
    trainer = StubTrainer([pairwise(combine, ones, 0.0, scores)], 2)
    a = trainer.run(TeamCreditShaper(), ["p", "p", "q", "q", "s", "s"], list(range(6)))
    assert a.tolist() == pytest.approx([0, 0, 0, 0, 0.5, -0.5])
    assert not a[:4].any()


@pytest.mark.parametrize("n", [2, 3])
def test_team_credit_on_the_second_process(n):
    """Rank 1 of 2: only its rows go through the reward, the gathered rewards hold both ranks. It gets the
    advantages of a process that has these rows alone (n = 2 takes its pair level from them), which for n > 2
    are also those of a single process with the whole batch."""
    ys = [1, 3, 0, 2, 2, 1, 0, 1, 2, 2, 1, 0, 0, 3, 3, 1, 2, 0, 1, 0, 2, 0, 1, 1]
    scores = [1.0, 0.55, 0.2, None]  # answer 3 is unscorable
    prompts = [f"p{i // n}" for i in range(24)]

    def trainer():
        return StubTrainer(
            [table_reward([0.3, 0.9, 0.1, None]), pairwise(scores=scores)], n, weights=[0.5, 1.5]
        )

    whole = trainer()
    full = whole.run(TeamCreditShaper(), prompts, ys)
    gathered = whole.shaper_context.rewards_per_func
    alone = trainer().run(TeamCreditShaper(), prompts[12:], ys[12:])
    rank1 = trainer()
    rank1.reward_funcs[1](prompts[12:], ys[12:], log_metric=rank1._log_metric)
    a = rank1.shape(TeamCreditShaper(), gathered, local=slice(12, 24))
    assert torch.equal(a, alone) and not torch.allclose(a, full[:12])
    if n > 2:
        assert torch.equal(a, full[12:])


def test_two_good_answers_are_told_apart():
    """Paper Fig. 2b: q = 0.8, lam = 2, K = 2. GRPO gives 0 to both pairs; the paper's Team values are +-1.6
    around the batch-mean distance 1/2, ours +-3.2 around the other prompt's distance."""
    reward = PairwiseReward(table_reward([0.8, 0.8]), lambda a, b: float(a != b), 2.0, combine="multiply")
    trainer = StubTrainer([reward], 2)
    a = trainer.run(TeamCreditShaper(), ["p", "p", "q", "q"], [0, 1, 0, 0])
    assert a.tolist() == pytest.approx([3.2, 3.2, -3.2, -3.2])
    r = torch.tensor(reward.last_rewards).view(2, 2)
    assert not (r - r.mean(1, keepdim=True)).any()
    half = trainer.run(TeamCreditShaper(), ["p", "p", "q", "q", "s", "s"], [0, 1, 0, 0, 0, 1])
    assert half[0] == half[4] > 0 > half[2]


@pytest.mark.parametrize("n", [2, 3, 4, 8])
def test_ordinary_rewards_get_the_rloo_advantage(n):
    """The core with groupmate-independent rewards, and a PairwiseReward whose pair term is switched off."""
    r = torch.randn(n, dtype=torch.float64, generator=torch.Generator().manual_seed(n))
    rloo = r - (r.sum() - r) / (n - 1)
    for alpha in (0.0, 1.0):
        without = r.unsqueeze(1).expand(n, n)
        assert torch.allclose(leave_one_out_credit(r, without, alpha), rloo, rtol=0, atol=1e-14)
    trainer = StubTrainer([pairwise(lam=0.0, scores=r.tolist(), kernel=torch.zeros(n, n).tolist())], n)
    a = trainer.run(TeamCreditShaper(), ["p"] * n, list(range(n)))
    assert torch.allclose(a, rloo, rtol=0, atol=1e-14)


def test_a_tiny_reward_difference_is_not_round_off():
    r = torch.tensor([1.0, 1.0 + 1e-9], dtype=torch.float64)
    a = leave_one_out_credit(r, r.unsqueeze(1).expand(2, 2))
    assert a.tolist() == pytest.approx([-1e-9, 1e-9], rel=1e-6)


@pytest.mark.parametrize("n", [3, 4, 8])
def test_symmetric_kernel_is_rloo_with_a_larger_coefficient(n):
    """2611.02404, Theorem 8 (m = 2): sample by sample, RLOO with lam * 2(K-1)/(K-2)."""
    g = torch.Generator().manual_seed(n)
    ys = torch.randint(0, 4, (n,), generator=g).tolist()
    a = StubTrainer([pairwise("add", DISTANCE, 0.7)], n).run(TeamCreditShaper(), ["p"] * n, ys)
    r = torch.tensor(group_reward(ys, "add", DISTANCE, 0.7 * 2 * (n - 1) / (n - 2)), dtype=torch.float64)
    assert torch.allclose(a, r - (r.sum() - r) / (n - 1), rtol=0, atol=1e-12)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_fixed_point_of_the_papers_sandbox(n):
    """f = (1, .5, .2, 0), diversity bonus 1[y != y'], lam = 1: the optimum is (.5375, .2875, .1375, .0375)
    for every K (Proposition 4a). The Team update vanishes there, GRPO's does not."""
    f = [1.0, 0.5, 0.2, 0.0]
    optimum = torch.tensor([0.5375, 0.2875, 0.1375, 0.0375], dtype=torch.float64)
    reward = PairwiseReward(table_reward(f), lambda a, b: float(a != b), 1.0, combine="add")
    trainer = StubTrainer([reward], n)

    def grpo(ys):
        r = torch.tensor([f[y] + sum(y != z for z in ys) / (n - 1) for y in ys], dtype=torch.float64)
        return r - r.mean()

    team = expected_update(lambda ys: trainer.run(TeamCreditShaper(), ["p"] * n, ys), optimum.log(), n)
    assert float(team.abs().max()) < 1e-12
    assert float(expected_update(grpo, optimum.log(), n).abs().max()) > 0.01


def test_mixed_reward_functions_weights_and_nan():
    """Ordinary part: RLOO on TRL's nansum; pair part: Eq. 6 on the scorable rows only."""
    scores = [1.0, 0.5, 0.25, None, 2.0]
    ordinary = [0.3, None, 0.9, 0.1, None]
    kernel = [[abs(i - j) / 2 for j in range(5)] for i in range(5)]
    reward = pairwise("multiply", kernel, 2.0, scores)
    trainer = StubTrainer([table_reward(ordinary), reward], 5, weights=[0.5, 3.0])
    a = trainer.run(TeamCreditShaper(), ["p"] * 5, list(range(5)))

    o = torch.tensor([0.15, 0.0, 0.45, 0.05, 0.0], dtype=torch.float64)  # weighted, None -> 0 (nansum)
    expected = o - (o.sum() - o) / 4

    def total(members):  # reward of the whole set, from the definition
        if len(members) == 1:
            return scores[members[0]]
        return sum(
            scores[i] * (1 + 2.0 * sum(kernel[i][j] for j in members if j != i) / (len(members) - 1))
            for i in members
        )

    valid = [0, 1, 2, 4]
    for i in valid:
        expected[i] += 3.0 * (total(valid) - 4 / 3 * total([j for j in valid if j != i]))
    assert torch.allclose(a, expected, rtol=0, atol=1e-12)

    # a row every function leaves unscored: advantage 0 and out of the baseline
    a = StubTrainer([reward], 5).run(TeamCreditShaper(), ["p"] * 5, list(range(5)))
    assert a[3] == 0 and bool((a[valid] != 0).all())


def test_group_shrunk_by_nan_and_eval_sizes():
    """Two scorable rows left: the K=2 rule. One left, or one generation: zeros, no error."""
    scores = [1.0, None, 0.5, None]
    kernel = [[0.7 * (i != j) for j in range(4)] for i in range(4)]
    trainer = StubTrainer([pairwise("add", kernel, 1.0, scores)], 4)
    a = trainer.run(TeamCreditShaper(), ["p"] * 4, [0, 1, 2, 3])
    # r = f + 0.7; single prompt: A_k = r_0 + r_2 - 2 f_j
    assert a.tolist() == pytest.approx([2.9 - 1.0, 0.0, 2.9 - 2.0, 0.0])
    a = trainer.run(TeamCreditShaper(), ["p"] * 4, [0, 1, 1, 3])
    assert not a.any()
    trainer = StubTrainer([pairwise("add", kernel, 1.0, scores)], 1, mode="eval")
    assert not trainer.run(TeamCreditShaper(), ["p", "q"], [0, 2]).any()


@pytest.mark.parametrize("alpha", [1.0, 0.3])
@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_constant_groups_carry_no_signal(n, alpha):
    """Rewards that are equal but not representable (0.1 + 0.3 * 0.7) must give exact zeros in float32 too."""
    reward = PairwiseReward(table_reward([0.1]), lambda a, b: 0.7, 0.3, combine="add")
    trainer = StubTrainer([reward], n)
    prompts, completions = [f"p{i // n}" for i in range(4 * n)], [0] * (4 * n)
    assert not trainer.run(TeamCreditShaper(alpha), prompts, completions).any()
    matrix = torch.tensor(reward.last_rewards, dtype=torch.float32).unsqueeze(1)  # as TRL stores them
    trainer.shaper_context = ShaperContext(
        "train", n, matrix[:, 0], matrix, slice(0, 4 * n), "constant", "rloo", None, None
    )
    assert not TeamCreditShaper(alpha)({"advantages": torch.zeros(4 * n)}, trainer).advantages.any()


# ---------------------------------------------------------------------------------- refusals
def test_team_credit_refuses_what_it_cannot_recompute():
    reward = pairwise()
    trainer = StubTrainer([reward], 2)
    prompts, completions = ["p", "p", "q", "q"], [0, 1, 2, 3]
    trainer.run(TeamCreditShaper(), prompts, completions)  # null case
    good = torch.tensor(reward.last_rewards, dtype=torch.float64).unsqueeze(1)
    with pytest.raises(ValueError, match="not those of this batch"):  # changed or stale rewards
        trainer.shape(TeamCreditShaper(), good * 1.5)
    with pytest.raises(ValueError, match="not those of this batch"):
        trainer.shape(TeamCreditShaper(), torch.where(good == good[0], NAN, good))
    with pytest.raises(ValueError, match="split a group"):
        trainer.shape(TeamCreditShaper(), torch.cat([good, good]), local=slice(3, 7))
    with pytest.raises(ValueError, match="split a group"):
        trainer.shape(TeamCreditShaper(), torch.cat([good, good]), local=slice(4, 7))
    grouped_by_4 = torch.tensor(reward(["p"] * 4, completions), dtype=torch.float64).unsqueeze(1)
    with pytest.raises(ValueError, match="grouped by 4 instead of 2"):  # same rewards, other matrices
        trainer.shape(TeamCreditShaper(), grouped_by_4)
    trainer.reward_transforms = [object()]
    with pytest.raises(ValueError, match="reward_transforms"):
        trainer.run(TeamCreditShaper(), prompts, completions)
    with pytest.raises(ValueError, match="needs a PairwiseReward"):
        StubTrainer([table_reward(QUALITY)], 2).run(TeamCreditShaper(), prompts, completions)
    with pytest.raises(ValueError, match="one set objective"):
        StubTrainer([reward], 2).run(MaxAtKShaper(1), prompts, completions)
    trainer.__dict__["shaper_context"] = None
    with pytest.raises(ValueError, match="no rewards"):
        MaxAtKShaper(1)({"advantages": torch.zeros(4)}, trainer)


@pytest.mark.parametrize("name", ["max_at_k", "team_credit"])
@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ({"algorithm": "grpo", "loss_type": "dr_grpo", "scale_rewards": "group"}, "scale_rewards"),
        ({"algorithm": "grpo", "loss_type": "dr_grpo", "scale_rewards": "batch"}, "scale_rewards"),
        ({"algorithm": "grpo", "loss_type": "dr_grpo", "aggregation": "normalize_then_sum"}, "aggregation"),
        ({"algorithm": "grpo", "loss_type": "grpo"}, "length bias"),
        ({"algorithm": "grpo", "loss_type": "sapo"}, "length bias"),
        ({"beta": 0.05}, "KL penalty"),
        ({"reward_clip_range": (-1.0, 1.0)}, "reward_clip_range"),
        ({"normalize_advantages": True}, "normalize_advantages"),
    ],
)
def test_conflicting_settings_are_refused(name, bad, message):
    def run(**settings):
        rewards = [pairwise()] if name == "team_credit" else [table_reward(QUALITY)]
        trainer = StubTrainer(rewards, 4, **settings)
        return trainer.run(ADVANTAGE_SHAPERS.build(name), ["p"] * 4, [0, 1, 2, 3])

    with pytest.raises(ValueError, match=message):
        run(**bad)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ok = run(algorithm="grpo", loss_type="dr_grpo")
    assert ok.any() and torch.equal(ok, run())  # both supported set-ups, same advantages


def test_token_normalised_loss_warns_once():
    trainer = StubTrainer([table_reward(QUALITY)], 4, algorithm="grpo", loss_type="dapo")
    shaper = MaxAtKShaper(2)
    with pytest.warns(UserWarning, match="approximately unbiased"):
        trainer.run(shaper, ["p"] * 4, [0, 1, 2, 3])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        trainer.run(shaper, ["p"] * 4, [0, 1, 2, 3])


# ---------------------------------------------------------------------------------- PairwiseReward
def test_pairwise_reward_values_and_grouping():
    reward = pairwise("multiply", SKEW, 0.5)
    ys = [0, 1, 3, 2, 2, 0]
    got = reward(["p"] * 3 + ["q"] * 3, ys)  # outside a trainer: runs of equal prompts
    expected = group_reward(ys[:3], "multiply", SKEW, 0.5) + group_reward(ys[3:], "multiply", SKEW, 0.5)
    assert got == pytest.approx(expected, abs=1e-14)
    trainer = StubTrainer([reward], 2)  # adjacent groups with the same prompt: the trainer's size wins
    trainer.advantage_shapers = [TeamCreditShaper()]
    got = reward(["p"] * 4, [0, 1, 3, 2], log_metric=trainer._log_metric)
    expected = group_reward([0, 1], "multiply", SKEW, 0.5) + group_reward([3, 2], "multiply", SKEW, 0.5)
    assert got == pytest.approx(expected, abs=1e-14)
    for prompts in (["p", "q", "q", "p"], ["p"] * 3):  # split groups
        with pytest.raises(ValueError, match="whole groups"):
            reward(prompts, [0] * len(prompts), log_metric=trainer._log_metric)
    with pytest.raises(ValueError, match="whole groups"):
        reward(["p", "p", "p", "q"], [0, 1, 2, 3])


def test_pairwise_reward_rejects_bad_input():
    with pytest.raises(ValueError, match="combine"):
        PairwiseReward(table_reward([]), lambda a, b: 0.0, 1.0, combine="max")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        PairwiseReward(table_reward([1.0]), lambda a, b: NAN, 1.0, combine="add")(["p", "p"], [0, 0])
    with pytest.raises(ValueError, match="2 rows"):
        PairwiseReward(lambda **k: [1.0], lambda a, b: 0.0, 1.0, combine="add")(["p", "p"], [0, 0])


def test_pairwise_reward_warns_without_its_shaper():
    reward = pairwise()
    trainer = StubTrainer([reward], 2)

    def call():
        reward(["p", "p"], [0, 1], log_metric=trainer._log_metric)

    trainer.advantage_shapers = [TeamCreditShaper()]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        call()
    trainer.advantage_shapers = [MaxAtKShaper(1)]
    with pytest.warns(UserWarning, match="no TeamCreditShaper"):
        call()


# ---------------------------------------------------------------------------------- detector
def unique_in_group(prompts, completions, **kwargs):
    """The typical trap: a bonus for answers nobody else in the group gave."""
    keys = list(zip(prompts, completions))
    return [1.0 if keys.count(k) == 1 else 0.0 for k in keys]


def length(completions, **kwargs):
    return [None if not c else 0.1 * len(c) for c in completions]


def distinct_from_mean(prompts, completions, **kwargs):
    """Depends on the groupmates' lengths, not on duplicates."""
    out = []
    for p, c in zip(prompts, completions):
        mates = [len(x) for q, x in zip(prompts, completions) if q == p]
        out.append(abs(len(c) - sum(mates) / len(mates)))
    return out


BATCH = (["p"] * 3 + ["q"] * 3, ["a", "bb", "ccc", "d", "", "ffff"], [[1], [2], [3], [4], [5], [6]])


def test_probe_finds_group_dependence_and_stays_silent_otherwise():
    for reward in (unique_in_group, distinct_from_mean):
        report = probe_group_dependence(reward, *BATCH, 3)
        assert report.verdict == "dependent" and "changed the reward" in report.detail
    pair = PairwiseReward(length, lambda a, b: float(a != b), 1.0, combine="multiply")
    assert probe_group_dependence(pair, *BATCH, 3).verdict == "dependent"
    assert probe_group_dependence(length, *BATCH, 3).verdict == "not_detected"
    # K = 2, where deleting a member would leave no pair at all
    two = (["p", "p", "q", "q"], ["a", "b", "c", "d"], [[1], [2], [3], [4]])
    assert probe_group_dependence(unique_in_group, *two, 2).verdict == "dependent"


def gated(prompts, completions, **kwargs):
    """Correctness x mean difference to the groupmates; answers that end in "+" are correct."""
    out = []
    for i, (p, c) in enumerate(zip(prompts, completions)):
        mates = [x for j, (q, x) in enumerate(zip(prompts, completions)) if q == p and j != i]
        out.append(c.endswith("+") * (1 + sum(m != c for m in mates) / len(mates)))
    return out


def correct(completions, **kwargs):
    return [float(c.endswith("+")) for c in completions]


ALL_WRONG = ["a", "b", "c", "d"]


@pytest.mark.parametrize(
    "mixed", [["1+", "2+", "3+", "x"], ["w", "x", "y", "1+"], ["1+", "x", "y", "z"], ["1+", "1+", "x", "y"]]
)
def test_a_bonus_gated_by_correctness_is_found_behind_wrong_groups(mixed):
    prompts = ["p"] * 4 + ["q"] * 4 + ["s"] * 4
    ids = [[i] for i in range(12)]
    batch = [*ALL_WRONG, "e", "f", "g", "h", *mixed]
    # in an all-wrong group the bonus cannot show itself: no verdict from it
    assert probe_group_dependence(gated, prompts[:8], batch[:8], ids[:8], 4).verdict == "inconclusive"
    assert probe_group_dependence(correct, prompts[:8], batch[:8], ids[:8], 4).verdict == "inconclusive"
    # not even if the swapped-in stranger is the first correct answer
    report = probe_group_dependence(correct, prompts, batch, ids, 4, rewards=[0.0] * 12, max_groups=2)
    assert report.verdict == "inconclusive"
    # the group with unequal rewards is probed although it comes last
    assert probe_group_dependence(gated, prompts, batch, ids, 4, max_groups=1).verdict == "dependent"
    assert probe_group_dependence(correct, prompts, batch, ids, 4, max_groups=1).verdict == "not_detected"


def test_guard_waits_for_a_group_with_unequal_rewards():
    prompts, ids = ["p"] * 4, [[i] for i in range(4)]
    for reward in (gated, correct):
        guard = GroupDependenceGuard(reward)
        with pytest.warns(UserWarning, match="all rewards were equal"):
            guard(prompts, ALL_WRONG, ids)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            guard(prompts, ALL_WRONG, ids)  # warned once
            assert guard.report is not None and guard.report.verdict == "inconclusive"
            if reward is gated:
                with pytest.raises(ValueError, match="'gated' depends on the groupmates"):
                    guard(prompts, ["1+", "2+", "3+", "x"], ids)
            else:
                guard(prompts, ["1+", "2+", "3+", "x"], ids)
                assert guard.report.verdict == "not_detected"


def test_probe_none_and_tolerance():
    batch = (["p"] * 3, ["a", "bb", "ccc"], [[1], [2], [3]])

    def none_for_duplicates(completions, **kwargs):
        return [None if completions.count(c) > 1 else float(len(c)) for c in completions]

    report = probe_group_dependence(none_for_duplicates, *batch, 3)
    assert report.verdict == "dependent" and "to nan" in report.detail

    def tiny(completions, **kwargs):  # duplicates cost 1e-9
        return [len(c) + 1e-9 * len(set(completions)) for c in completions]

    assert probe_group_dependence(tiny, *batch, 3).verdict == "not_detected"
    assert probe_group_dependence(tiny, *batch, 3, tol=0.0).verdict == "dependent"


def test_probe_passes_columns_and_swaps_ids_with_text():
    calls = []
    size = 6  # the whole batch first (to rank the groups), then one group per call

    def check(prompts, completions, completion_ids, answer, trainer_state, log_metric, log_extra, **kwargs):
        nonlocal size
        log_metric("x", 1.0)
        log_extra("y", [0])
        assert trainer_state == "state"
        assert len(prompts) == len(completions) == len(completion_ids) == len(answer) == size
        size = 3
        lookup = dict(zip(BATCH[1], (i[0] for i in BATCH[2])))
        assert [i[0] for i in completion_ids] == [lookup[c] for c in completions]
        assert answer == prompts  # columns stay with their rows
        calls.append(completions)
        return length(completions)

    def leak(*args):
        raise AssertionError("probe calls must not log into the trainer")

    columns = {"answer": BATCH[0], "trainer_state": "state", "log_metric": leak, "log_extra": leak}
    assert probe_group_dependence(check, *BATCH, 3, columns).verdict == "not_detected"
    assert len(calls) == 11  # batch + 2 groups x (2 unchanged + 2 duplicates + stranger)
    assert calls[1] == calls[2] == ["a", "bb", "ccc"]
    assert calls[3:6] == [["ccc", "bb", "ccc"], ["a", "a", "ccc"], ["a", "d", "ccc"]]
    calls.clear()
    known = length(BATCH[1])
    probe_group_dependence(check, *BATCH, 3, columns, rewards=known, max_groups=1)
    assert len(calls) == 5


def test_probe_verdicts_that_prove_nothing():
    counter = itertools.count()

    def noise(completions, **kwargs):
        return [float(next(counter)) for _ in completions]

    assert probe_group_dependence(noise, *BATCH, 3).verdict == "stochastic"
    same = (["p"] * 2, ["a", "a"], [[1], [1]])
    assert probe_group_dependence(unique_in_group, *same, 2).verdict == "inconclusive"
    assert probe_group_dependence(unique_in_group, ["p", "q"], ["a", "b"], [[1], [2]], 1).verdict == (
        "inconclusive"
    )
    live = {"environments": [object()] * 6}
    assert probe_group_dependence(unique_in_group, *BATCH, 3, live).verdict == "inconclusive"


def test_guard():
    prompts, completions, ids = BATCH
    with pytest.raises(ValueError, match="'unique_in_group' depends on the groupmates"):
        GroupDependenceGuard(unique_in_group)(prompts, completions, ids)
    guard = GroupDependenceGuard(unique_in_group, on_dependence="warn")
    with pytest.warns(UserWarning, match="depends on the groupmates"):
        assert guard(prompts, completions, ids) == unique_in_group(prompts, completions)

    calls = []

    def ordinary(completions, **kwargs):
        calls.append(len(completions))
        return length(completions)

    guard = GroupDependenceGuard(ordinary)
    assert guard.__name__ == "ordinary"
    with pytest.warns(UserWarning, match="could not be probed"):
        guard(["p", "p"], ["a", "a"], [[1], [1]])  # nothing to swap: tried again on the next batch
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert guard(prompts, completions, ids) == length(completions)
        assert guard.report is not None and guard.report.verdict == "not_detected"
        # the batch itself, then 5 calls for each of the 2 groups; no second scoring of the whole batch
        assert calls == [2, 6, *[3] * 10]
        guard(prompts, completions, ids)
    assert len(calls) == 13  # probed once

    async def later(**kwargs):
        return []

    for bad in (pairwise(), torch.nn.Linear(1, 1), later):
        with pytest.raises(TypeError, match="cannot guard"):
            GroupDependenceGuard(bad)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------- real trainers
def ids_reward(completion_ids, **kwargs):
    return [float(c[0] % 3) / 2 for c in completion_ids]


def different(a, b) -> float:
    return float(a != b)


def make_run(tokenizer, tmp_path, rewards, shaper, *, algorithm="grpo", n=4, **kw):
    args = {
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 4,
        "num_generations": n,
        "max_completion_length": 4,
        "max_steps": 2,
        "learning_rate": 1e-2,
        **({"beta": 0.0} if algorithm == "rloo" else {"loss_type": "dr_grpo", "scale_rewards": "none"}),
        **kw,
    }
    exp = ExperimentConfig(
        study_id="set_credit_test",
        model=ModelSpec(name_or_path="tiny-llama-in-memory"),
        data=DataSpec(name="synthetic"),
        trainer=TrainerSpec(algorithm=algorithm, args=args),
        seed=0,
        output_dir=str(tmp_path),
        run_name="run",
    )
    # only one distinct prompt: adjacent groups cannot be told apart by their text
    data = Dataset.from_list([{"prompt": "1+1="}] * 8)
    return build_run(
        exp,
        train_dataset=data,
        eval_dataset=data.select(range(4)),
        model=build_tiny_llama(len(tokenizer), seed=0),
        processing_class=tokenizer,
        reward_funcs=rewards,
        advantage_shapers=[shaper],
    )


def test_max_at_k_trains(tokenizer, tmp_path):
    """End to end by registry name: logged advantages are Eq. 8 of the logged rewards; eval with K=1 works."""
    run = make_run(tokenizer, tmp_path, ids_reward, "max_at_k", num_generations_eval=1)
    before = snapshot(run.trainer.model)
    run.trainer.train()
    run.trainer.evaluate()
    batches = list(run.trainer.trajectory_buffer)
    assert len(batches) == 2
    checked = 0
    for batch in batches:
        for r, a in zip(batch.rewards.view(-1, 4), batch.advantages.view(-1, 4)):
            assert torch.allclose(a.double(), brute_max_at_k(r.tolist(), 2), rtol=0, atol=1e-6)
            checked += bool(a.any())
    assert checked  # not all groups constant
    after = snapshot(run.trainer.model)
    assert any(not torch.equal(before[k], after[k]) for k in before)


def test_team_credit_trains_with_rloo(tokenizer, tmp_path):
    """RLOO, K=2, one repeated prompt: advantages follow from the logged rewards and the scores."""
    scores = []

    def score(completion_ids, **kwargs):
        scores.append(ids_reward(completion_ids))
        return scores[-1]

    reward = PairwiseReward(score, different, 1.0, combine="add", name="diverse")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", module="(?!research_rl).*")
        run = make_run(
            tokenizer, tmp_path, [reward], TeamCreditShaper(), algorithm="rloo", n=2, num_generations_eval=4
        )
        run.trainer.train()
    batches = list(run.trainer.trajectory_buffer)
    assert len(batches) == 2
    for batch, f in zip(batches, scores):
        r = batch.rewards.double().view(-1, 2)
        f = torch.tensor(f, dtype=torch.float64).view(-1, 2)
        d = r - f  # 0 or 1, the same for both members
        others = (d.sum(0) - d) / (len(d) - 1)
        expected = r.sum(1, keepdim=True) - 2 * (f.flip(1) + others)
        assert torch.allclose(batch.advantages.double().view(-1, 2), expected, rtol=0, atol=1e-6)
    assert any(bool(b.advantages.any()) for b in batches)
    run.trainer.evaluate()
    assert reward.last_group_size == 4  # eval uses num_generations_eval, although the prompts are all equal
    assert any("diverse" in key for row in run.trainer.state.log_history for key in row)


def test_trl_defaults_are_refused_by_the_real_trainer(tokenizer, tmp_path):
    run = make_run(tokenizer, tmp_path, ids_reward, MaxAtKShaper(2), scale_rewards="group")
    with pytest.raises(ValueError, match="scale_rewards='group'"):
        run.trainer.train()


def test_guard_in_the_real_trainer(tokenizer, tmp_path):
    def unique(prompts, completions, **kwargs):
        return [float(completions.count(c)) for c in completions]

    run = make_run(tokenizer, tmp_path, [GroupDependenceGuard(unique)], MaxAtKShaper(2))
    with pytest.raises(ValueError, match="'unique' depends on the groupmates"):
        run.trainer.train()
    guard = GroupDependenceGuard(ids_reward)
    run = make_run(tokenizer, tmp_path / "ok", [guard], MaxAtKShaper(2))
    run.trainer.train()
    assert guard.report is not None and guard.report.verdict == "not_detected"
