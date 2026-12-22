"""Extension points of the RL trainers: reward transforms, shaper context, roles, signal chaining,
state across misaligned resumes, run record.

References are independent of the implementation: TRL's own reward tensor (observed where TRL passes
it to ``nanstd``), TRL's own loss (differentiated w.r.t. the log-probs), uninterrupted runs.
"""

from __future__ import annotations

import inspect
import json
import re
import warnings
from types import SimpleNamespace
from typing import Any

import pytest
import torch

pytest.importorskip("trl")
pytest.importorskip("datasets")
pytest.importorskip("accelerate")
import trl.trainer.grpo_trainer as trl_grpo
import trl.trainer.rloo_trainer as trl_rloo
from datasets import Dataset
from transformers import AutoModelForCausalLM

from research_rl.core.config import DataSpec, ExperimentConfig, ModelSpec, OptimSpec, TrainerSpec
from research_rl.models.model_interface import snapshot
from research_rl.models.tiny import build_tiny_llama
from research_rl.trainers import build_run
from research_rl.trainers.rl_common import (
    GENERATION_ROLLBACK_COMPONENT,
    AdvantageShaper,
    RewardTransform,
    ShapedAdvantages,
    classify_loss_reduction,
)

GRPO_MODES = [
    {"scale_rewards": "group"},
    {"scale_rewards": "batch"},
    {"scale_rewards": "none"},
    {"multi_objective_aggregation": "normalize_then_sum"},
]


@pytest.fixture(autouse=True)
def _single_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def reward_a(completion_ids, **kwargs):
    return [float(len(c)) + 0.1 * float(c[0] % 7) for c in completion_ids]


def reward_b(completion_ids, **kwargs):
    """Contains ``None`` (NaN) entries."""
    return [None if c[-1] % 5 == 0 else 0.3 * float(c[-1] % 5) for c in completion_ids]


def first_row_missing(reward):
    """``reward`` with ``None`` for the first completion of the batch."""

    def wrapped(completion_ids, **kwargs):
        return [None, *reward(completion_ids, **kwargs)[1:]]

    wrapped.__name__ = reward.__name__
    return wrapped


def constant(completions, **kwargs):
    return [1.0] * len(completions)


def make_run(tokenizer, tmp_path, *, algorithm="grpo", rewards=constant, skip=False, model=None, **kw):
    """``kw`` holds the RL keywords (``reward_transforms``, ``advantage_shapers``) and TRL arguments."""
    extra = {k: kw.pop(k) for k in ("reward_transforms", "advantage_shapers", "eval_dataset") if k in kw}
    run_name = kw.pop("run_name", "run")
    prompts = [{"prompt": f"{a}+{b}="} for a in range(4) for b in range(4)][: kw.pop("n_prompts", 16)]
    args = {
        "per_device_train_batch_size": 4,
        "num_generations": 4,
        "max_completion_length": 4,
        "max_steps": 2,
        "learning_rate": 1e-2,
        **({"beta": 0.0} if algorithm == "rloo" else {}),
        **kw,
    }
    exp = ExperimentConfig(
        study_id="plumbing_test",
        model=ModelSpec(name_or_path="tiny-llama-in-memory"),
        data=DataSpec(name="synthetic"),
        trainer=TrainerSpec(algorithm=algorithm, args=args),
        seed=0,
        output_dir=str(tmp_path),
        run_name=run_name,
        optim=OptimSpec(skip_zero_advantage_steps=skip),
    )
    return build_run(
        exp,
        train_dataset=Dataset.from_list(prompts),
        model=model if model is not None else build_tiny_llama(len(tokenizer), seed=0),
        processing_class=tokenizer,
        reward_funcs=rewards,
        **extra,
    )


def steps(run) -> tuple[int, int, int]:
    opt = run.hooked_optimizer
    return opt.nominal_steps, opt.applied_updates, opt.skipped_steps


def generate(trainer, prompts=("1+1=", "2+2=")) -> dict[str, Any]:
    trainer.model.train()
    rows = [{"prompt": p} for p in prompts for _ in range(trainer.num_generations)]
    return trainer._generate_and_score_completions(rows)


def same(a, b) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


class Transform(RewardTransform):
    """Records its context; ``fn(matrix, ctx)`` is the transform."""

    name = "test_transform"

    def __init__(self, fn, name: str | None = None) -> None:
        self.fn = fn
        self.name = name or type(self).name
        self.contexts: list[Any] = []

    def __call__(self, rewards_per_func, ctx):
        self.contexts.append(ctx)
        return self.fn(rewards_per_func, ctx)


class Shaper(AdvantageShaper):
    """``fn(output, trainer)`` returns the ShapedAdvantages."""

    name = "test_shaper"

    def __init__(self, fn) -> None:
        self.fn = fn

    def __call__(self, output, trainer):
        return self.fn(output, trainer)


class Baseline(Shaper):
    """Replaces the advantages by 0.5 on every row (as an EMA baseline does on unanimous groups)."""

    name = "test_baseline"
    role = "baseline"

    def __init__(self) -> None:
        super().__init__(lambda o, t: ShapedAdvantages(torch.full_like(o["advantages"], 0.5)))


def keep_signal(output, trainer):
    """The documented pattern of a modifier that keeps zeros."""
    return ShapedAdvantages(2.0 * output["advantages"], signal=trainer.trl_advantage_signal)


# ================================================================================== reward transforms
@pytest.mark.integration
@pytest.mark.parametrize("algorithm", ["grpo", "rloo"])
def test_identity_transform_is_bit_identical_and_a_real_one_is_not(tokenizer, tmp_path, algorithm):
    params = []
    for i, transforms in enumerate(
        ([], [Transform(lambda r, c: r.clone())], [Transform(lambda r, c: r * r + r.roll(1, 0))])
    ):
        run = make_run(
            tokenizer,
            tmp_path,
            algorithm=algorithm,
            rewards=reward_a,
            reward_transforms=transforms,
            run_name=f"r{i}",
        )
        run.train()
        params.append(snapshot(run.trainer.model))
    assert same(params[0], params[1])
    assert not same(params[0], params[2])


@pytest.mark.parametrize("algorithm", ["grpo", "rloo"])
def test_transformed_rewards_reach_every_consumer(tokenizer, tmp_path, algorithm):
    """Advantages, TRL's metric, signal flags, trajectory log: all use the transformed matrix."""
    planted = torch.tensor([[1.0, 0.0], [0.0, 5.0], [0.0, 0.0], [0.0, 0.0]] + [[0.7, 0.1]] * 4)

    def plant(r, ctx):
        r.fill_(-99.0)  # the argument is a private copy: editing it must not leak
        return planted.to(r)

    second = Transform(lambda r, c: r * 2.0, "second")
    run = make_run(
        tokenizer,
        tmp_path,
        algorithm=algorithm,
        rewards=[reward_a, reward_b],
        reward_weights=[1.0, 0.1],
        per_device_train_batch_size=8,
        reward_transforms=[Transform(plant, "first"), second],
        **({"scale_rewards": "none"} if algorithm == "grpo" else {}),
    )
    trainer = run.trainer
    out = generate(trainer)
    total = planted[:, 0] * 2 + planted[:, 1] * 0.2
    group = total.view(2, 4)
    expected = group - group.mean(1, keepdim=True)
    if algorithm == "rloo":
        expected = expected * 4 / 3  # r - leave-one-out mean
    torch.testing.assert_close(out["advantages"], expected.view(-1), atol=1e-6, rtol=0)
    # 0.2 * 5 + 0 = 1 = 2 * 1 / 2: rows differ from the group mean except the constant second group
    assert out["rr_signal"].tolist() == [True] * 4 + [False] * 4
    batch = trainer.trajectory_buffer.latest()
    torch.testing.assert_close(batch.rewards, total)
    assert trainer._metrics["train"]["rewards/reward_a/mean"] == [
        pytest.approx(float(planted[:, 0].mean() * 2))
    ]

    ctx = second.contexts[0]
    assert (ctx.mode, ctx.num_generations, ctx.algorithm) == ("train", 4, algorithm)
    assert ctx.reward_names == ("reward_a", "reward_b") and ctx.reward_weights.tolist() == [
        1.0,
        pytest.approx(0.1),
    ]
    assert ctx.aggregation == ("sum_then_normalize" if algorithm == "grpo" else None)
    ctx.reward_weights.zero_()  # a copy, not TRL's tensor
    assert trainer.reward_weights.tolist() == [1.0, pytest.approx(0.1)]
    with pytest.raises(AttributeError):
        ctx.mode = "eval"


def test_transform_eval_context_and_metric(tokenizer, tmp_path):
    def fn(r, ctx):
        ctx.log_metric("probe", 3.0)
        return r

    transform = Transform(fn)
    run = make_run(
        tokenizer,
        tmp_path,
        reward_transforms=transform,  # a single transform is a one-element sequence
        eval_dataset=Dataset.from_list([{"prompt": "1+1="}, {"prompt": "2+1="}]),
        per_device_eval_batch_size=4,
        num_generations_eval=2,
    )
    metrics = run.trainer.evaluate()
    assert transform.contexts[0].mode == "eval" and transform.contexts[0].num_generations == 2
    assert metrics["eval_probe"] == 3.0


@pytest.mark.parametrize(
    ("fn", "error", "match"),
    [
        (lambda r, c: r[:-1], ValueError, "shape"),
        (lambda r, c: r[:, :1], ValueError, "shape"),
        (lambda r, c: r.double(), ValueError, "float64"),
        (lambda r, c: r.to("meta"), ValueError, "on meta"),
        (lambda r, c: r / 0.0, ValueError, "infinite"),
        (lambda r, c: r.div_(0.0), ValueError, "infinite"),  # in place: compared with the original
        (lambda r, c: r.tolist(), TypeError, "torch.Tensor"),
    ],
)
def test_transform_output_is_validated(tokenizer, tmp_path, fn, error, match):
    trainer = make_run(tokenizer, tmp_path, rewards=[reward_a, constant]).trainer
    trainer.reward_transforms = [Transform(fn, "broken")]
    with pytest.raises(error, match=match) as info:
        generate(trainer)
    assert "'broken'" in str(info.value)
    trainer.reward_transforms = [Transform(lambda r, c: r * float("nan"))]  # NaN is legal: unscorable
    out = generate(trainer)
    assert not out["advantages"].any() and not out["rr_signal"].any()


@pytest.mark.parametrize("given", ["anchor", Transform, [Transform], [lambda r, c: r], 3])
def test_non_transforms_are_rejected(tokenizer, tmp_path, given):
    with pytest.raises(TypeError, match="RewardTransform instance"):
        make_run(tokenizer, tmp_path, reward_transforms=given)


# ================================================================================== shaper context
def observe_trl_rewards(monkeypatch, module) -> list[torch.Tensor]:
    """Record every tensor TRL hands to ``nanstd``; the scalar ``rewards`` is one of them."""
    seen: list[torch.Tensor] = []
    original = module.nanstd

    def spy(tensor, *args, **kwargs):
        seen.append(tensor.detach().clone())
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(module, "nanstd", spy)
    return seen


@pytest.mark.parametrize(
    ("algorithm", "extra"),
    [("grpo", m) for m in GRPO_MODES]
    + [("rloo", {}), ("rloo", {"normalize_advantages": True}), ("rloo", {"reward_clip_range": (3.0, 4.2)})]
    + [("rloo", {"reward_clip_range": (3.0, 4.2), "beta": 0.3})],
    ids=lambda v: v if isinstance(v, str) else "-".join(map(str, v.values())) or "plain",
)
def test_context_rewards_are_trls_own_tensor(
    tokenizer, tmp_path, monkeypatch, tiny_model_dir, algorithm, extra
):
    contexts: list[Any] = []

    def record(output, trainer):
        contexts.append(trainer.shaper_context)
        return ShapedAdvantages(output["advantages"])

    model = None
    if extra.get("beta"):  # move the policy off the reference so that the KL is not zero
        model = AutoModelForCausalLM.from_pretrained(tiny_model_dir)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.05 * torch.randn(p.shape, generator=torch.Generator().manual_seed(1)))
    run = make_run(
        tokenizer,
        tmp_path,
        algorithm=algorithm,
        model=model,
        rewards=[first_row_missing(reward_a), first_row_missing(reward_b)],  # row 0 is unscorable
        reward_weights=[1.0, 0.3],
        per_device_train_batch_size=8,
        reward_transforms=[Transform(lambda r, c: r * 1.1)],
        advantage_shapers=[Shaper(record)],
        **extra,
    )
    seen = observe_trl_rewards(monkeypatch, trl_grpo if algorithm == "grpo" else trl_rloo)
    generate(run.trainer)
    (ctx,) = contexts
    assert run.trainer.shaper_context is None  # only set while the shapers run
    # TRL's logging passes the raw weighted sum last; normalize_then_sum passes the matrix first
    index = 1 if extra.get("multi_objective_aggregation") else 0
    trl_rewards = seen[index].reshape(-1)
    assert ctx.rewards.isnan().tolist() == trl_rewards.isnan().tolist() == [True] + [False] * 7
    assert torch.equal(ctx.rewards[1:], trl_rewards[1:])
    raw = (ctx.rewards_per_func * run.trainer.reward_weights).nansum(1)
    expect_raw = algorithm == "grpo" and "multi_objective_aggregation" not in extra
    expect_raw |= algorithm == "rloo" and set(extra) <= {"normalize_advantages"}
    assert torch.equal(ctx.rewards[1:], raw[1:]) == expect_raw  # clipping / KL / z-scores really matter here
    assert ctx.algorithm == algorithm and ctx.mode == "train" and ctx.num_generations == 4
    assert ctx.local_slice == slice(0, 8)
    if algorithm == "grpo":
        assert ctx.aggregation == extra.get("multi_objective_aggregation", "sum_then_normalize")
        assert ctx.scale_rewards == extra.get("scale_rewards", "group")
        assert ctx.loss_reduction == "batch_tokens"  # TRL's default loss is dapo
    else:
        assert ctx.aggregation is None and ctx.scale_rewards is None and ctx.loss_reduction == "constant"


def test_local_slice_of_another_rank(tokenizer, tmp_path):
    trainer = make_run(tokenizer, tmp_path).trainer
    generate(trainer)
    trainer.accelerator = SimpleNamespace(process_index=1)
    assert trainer._rr_shaper_context("train", 4).local_slice == slice(4, 8)


def observed_reduction(trainer) -> str:
    """Classify TRL's loss numerically: how does a token's gradient react to the completion lengths?"""

    def token_grad(len0: int, len1: int) -> float:
        """|d loss / d logp[0, 0]| on-policy, advantage 1, for completions of the given lengths."""
        mask = torch.zeros(2, 4)
        mask[0, :len0], mask[1, :len1] = 1, 1
        logps = torch.full((2, 4), -1.0, requires_grad=True)
        trainer._get_per_token_logps_and_entropies = lambda *a, **k: (logps, torch.ones(2, 4), None)
        ids = torch.zeros(2, 4, dtype=torch.long)
        inputs = {
            "prompt_ids": ids,
            "prompt_mask": torch.ones_like(ids),
            "completion_ids": ids,
            "completion_mask": mask,
            "advantages": torch.ones(2),
            "num_items_in_batch": mask.sum(),
            "old_logps": (logps.detach() * mask).sum(1),
        }
        trainer._compute_loss(trainer.model, inputs).backward()
        assert logps.grad is not None
        return float(logps.grad[0, 0].abs())

    trainer.model.train()
    trainer.current_gradient_accumulation_steps = 1
    base, other, own = token_grad(2, 4), token_grad(2, 1), token_grad(4, 4)
    assert base > 0
    if other != pytest.approx(base):
        assert other / base == pytest.approx(6 / 3) and own / base == pytest.approx(6 / 8)
        return "batch_tokens"
    if own != pytest.approx(base):
        assert own / base == pytest.approx(2 / 4)
        return "per_sequence"
    return "constant"


LOSS_TYPES = ["grpo", "bnpo", "dr_grpo", "dapo", "cispo", "sapo", "luspo", "vespo"]


@pytest.mark.parametrize("loss_type", [None, *LOSS_TYPES])
def test_loss_reduction_matches_trls_gradient(tokenizer, tmp_path, loss_type):
    if loss_type is None:
        trainer = make_run(tokenizer, tmp_path, algorithm="rloo").trainer
        assert classify_loss_reduction("rloo") == observed_reduction(trainer) == "constant"
        return
    trainer = make_run(tokenizer, tmp_path, loss_type=loss_type).trainer
    for level in ("token",) if loss_type == "vespo" else ("token", "sequence"):
        trainer.importance_sampling_level = level
        assert classify_loss_reduction("grpo", loss_type) == observed_reduction(trainer), level


def test_loss_reduction_knows_every_trl_loss_type():
    """A TRL upgrade that adds a loss type must fail here instead of being classified by accident."""
    source = inspect.getsource(trl_grpo.GRPOTrainer._compute_loss)
    in_trl = set(re.findall(r'self\.loss_type == "(\w+)"', source))
    for group in re.findall(r"self\.loss_type in \[([^\]]+)\]", source):
        in_trl |= set(re.findall(r'"(\w+)"', group))
    assert in_trl == set(LOSS_TYPES)
    assert {classify_loss_reduction("grpo", t) for t in in_trl} == {
        "constant",
        "batch_tokens",
        "per_sequence",
    }
    for bad in (("grpo", "new_loss"), ("grpo", None), ("ppo", "dapo")):
        with pytest.raises(ValueError, match="unknown loss normaliser"):
            classify_loss_reduction(*bad)


# ================================================================================== roles
def test_baseline_role_must_come_first_and_be_unique(tokenizer, tmp_path):
    keep = Shaper(keep_signal)
    assert keep.role == "modifier"
    make_run(tokenizer, tmp_path, advantage_shapers=[Baseline(), keep])
    for bad in ([keep, Baseline()], [Baseline(), Baseline()]):
        with pytest.raises(ValueError, match="at most one role='baseline'"):
            make_run(tokenizer, tmp_path, advantage_shapers=bad)
    typo = Baseline()
    typo.role = "base_line"  # type: ignore[misc,assignment]
    with pytest.raises(ValueError, match="'modifier' or 'baseline'"):
        make_run(tokenizer, tmp_path, advantage_shapers=[typo])


# ================================================================================== running signal
@pytest.mark.integration
@pytest.mark.parametrize("algorithm", ["grpo", "rloo"])
def test_modifier_behind_a_baseline_does_not_cancel_its_updates(tokenizer, tmp_path, algorithm):
    """Constant rewards: TRL's advantages carry no signal, the baseline's do."""
    originals: list[torch.Tensor] = []

    def remember(output, trainer):  # a baseline that also keeps TRL's original flags
        originals.append(trainer.trl_advantage_signal)
        return ShapedAdvantages(torch.full_like(output["advantages"], 0.5))

    def stale(output, trainer):
        return ShapedAdvantages(output["advantages"], signal=originals[-1])

    chains: dict[str, tuple[list[AdvantageShaper], int]] = {
        "baseline_alone": ([Baseline()], 3),
        "baseline_modifier": ([Baseline(), Shaper(keep_signal)], 3),
        "baseline_two_modifiers": ([Baseline(), Shaper(keep_signal), Shaper(keep_signal)], 3),
        "modifier_alone": ([Shaper(keep_signal)], 0),  # single shaper: TRL's reward-based flags
        "modifier_zeroes": (
            [Baseline(), Shaper(lambda o, t: ShapedAdvantages(o["advantages"] * 0)), Shaper(keep_signal)],
            0,
        ),
        # planted violation: TRL's original flags at the end of the chain drop every real update,
        # which is what trl_advantage_signal used to return there
        "stale_flags": (
            [Shaper(remember), Shaper(stale)],
            0,
        ),
    }
    for name, (shapers, applied) in chains.items():
        run = make_run(
            tokenizer,
            tmp_path,
            algorithm=algorithm,
            skip=True,
            max_steps=3,
            advantage_shapers=shapers,
            run_name=name,
        )
        run.train()
        assert steps(run) == (3, applied, 3 - applied), name
        assert run.trainer.trl_advantage_signal is None


def test_running_signal_per_row(tokenizer, tmp_path):
    seen: list[list[bool]] = []

    def look(output, trainer):
        seen.append(trainer.trl_advantage_signal.tolist())
        return ShapedAdvantages(output["advantages"], signal=trainer.trl_advantage_signal)

    def declare(output, trainer):
        return ShapedAdvantages(output["advantages"] + 1.0, signal=torch.tensor([True, False, True, False]))

    def undeclared(output, trainer):
        return ShapedAdvantages(torch.tensor([0.0, 2.0, 0.0, 0.0]))

    look_shaper = Shaper(look)
    trainer = make_run(
        tokenizer,
        tmp_path,
        advantage_shapers=[look_shaper, Shaper(declare), look_shaper, Shaper(undeclared), look_shaper],
    ).trainer
    out = generate(trainer, ["1+1="])
    assert seen == [[False] * 4, [True, False, True, False], [False, True, False, False]]
    assert out["rr_signal"].tolist() == seen[-1]
    # an empty completion mask is never signal, also for the shapers further down the chain
    output = {
        "completion_ids": torch.ones(4, 3, dtype=torch.long),
        "completion_mask": torch.tensor([[0, 0, 0], [1, 0, 0], [1, 1, 1], [1, 1, 1]]),
        "advantages": torch.zeros(4),
    }
    trainer.advantage_shapers = [Shaper(declare), look_shaper]
    trainer._rr_apply_shapers(output)
    assert seen[-1] == [False, False, True, False]


# ================================================================================== resume
class Counting:
    """Counts prompt observations of train batches in a tensor updated *in place*."""

    def __init__(self) -> None:
        self.seen = torch.zeros(1)

    def state_dict(self) -> dict:
        return {"seen": self.seen}  # a live reference: the framework must copy it

    def load_state_dict(self, state) -> None:
        self.seen = state["seen"].clone()


class CountingShaper(Counting, AdvantageShaper):
    name = "counting_shaper"

    def __call__(self, output, trainer):
        if trainer.shaper_context.mode == "train":
            self.seen += len(output["advantages"]) // trainer.shaper_context.num_generations
        return ShapedAdvantages(output["advantages"])


class CountingTransform(Counting, RewardTransform):
    name = "counting_transform"

    def __call__(self, rewards_per_func, ctx):
        if ctx.mode == "train":
            self.seen += len(rewards_per_func) // ctx.num_generations
        return rewards_per_func


@pytest.mark.integration
@pytest.mark.parametrize(
    ("save_at", "block"),
    [
        (1, {"steps_per_generation": 2}),
        (3, {"steps_per_generation": 2}),
        (2, {"steps_per_generation": 2}),  # aligned
        (1, {"steps_per_generation": 1, "num_iterations": 2}),
        # an evaluation inside the block (it runs before the checkpoint) must not move the restore point
        (1, {"steps_per_generation": 2, "eval_strategy": "steps", "eval_steps": 1}),
    ],
)
def test_stateful_objects_do_not_double_count_on_misaligned_resume(tokenizer, tmp_path, save_at, block):
    per_batch = block["steps_per_generation"]  # prompts per generation batch
    common: dict[str, Any] = {
        "rewards": reward_a,
        "max_steps": 4,
        "save_strategy": "steps",
        "save_steps": 1,
        "eval_dataset": Dataset.from_list([{"prompt": "1+1="}]),
        "per_device_eval_batch_size": 4,
        **block,
    }

    def objects():
        return {"reward_transforms": [CountingTransform()], "advantage_shapers": [CountingShaper()]}

    def counts(kw) -> list[float]:
        return [float(kw[k][0].seen) for k in ("reward_transforms", "advantage_shapers")]

    full = objects()
    run = make_run(tokenizer, tmp_path, **full, **common)
    run.train()
    assert counts(full) == [2 * per_batch] * 2
    keys = list(run.trainer.research_components)
    assert keys[-3:] == [
        "reward_transform/0/counting_transform",
        "advantage_shaper/0/counting_shaper",
        GENERATION_ROLLBACK_COMPONENT,
    ]
    ckpt = str(run.config.run_dir / "trainer" / f"checkpoint-{save_at}")

    resumed = objects()
    make_run(tokenizer, tmp_path, **resumed, **common).train(resume_from_checkpoint=ckpt)
    assert counts(resumed) == [2 * per_batch] * 2

    # planted violation: without the rollback a mid-block checkpoint counts its batch twice
    naive = objects()
    run = make_run(tokenizer, tmp_path, **naive, **common)
    del run.trainer.research_components[GENERATION_ROLLBACK_COMPONENT]
    run.train(resume_from_checkpoint=ckpt)
    aligned = save_at % 2 == 0
    assert counts(naive) == [(2 if aligned else 3) * per_batch] * 2


class PromptLog(AdvantageShaper):
    """Stateful shaper that logs the prompts it has seen (order inside a batch does not matter)."""

    name = "prompt_log"

    def __init__(self) -> None:
        self.seen: list[list[int]] = []

    def state_dict(self) -> dict:
        return {"seen": self.seen}

    def load_state_dict(self, state) -> None:
        self.seen = [list(row) for row in state["seen"]]

    def __call__(self, output, trainer):
        self.seen += output["prompt_ids"][:: trainer.num_generations].tolist()
        return ShapedAdvantages(output["advantages"])


def run_chain(tokenizer, tmp_path, points, *, broken_block=0, **kw) -> tuple[list[list[int]], list[bool]]:
    """Train, then resume from each checkpoint of ``points`` in turn (each one written by the previous run).

    Returns the prompts the final state has seen and, per resume, whether the misalignment warning came.
    """
    kw = {"rewards": reward_a, "save_strategy": "steps", "save_steps": 1, "max_completion_length": 2, **kw}
    checkpoint, warned = None, []
    for point in (*points, None):
        log = PromptLog()
        run = make_run(tokenizer, tmp_path, advantage_shapers=[log], **kw)
        trainer = run.trainer
        if broken_block:  # planted violation: position from TRL's counter, which restarts at 0
            trainer._rr_rollback._next_batch = lambda t=trainer: (0, t._step // broken_block)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run.train(resume_from_checkpoint=checkpoint)
        if checkpoint is not None:
            warned.append(any("not a generation boundary" in str(w.message) for w in caught))
        checkpoint = str(run.config.run_dir / "trainer" / f"checkpoint-{point}")
    return log.seen, warned


@pytest.mark.integration
@pytest.mark.parametrize("algorithm", ["grpo", "rloo"])
def test_second_resume_after_a_misaligned_one_loses_no_batch(tokenizer, tmp_path, algorithm):
    """Resume at step 2 of a block of 4: TRL's blocks are now shifted by 2 against the data loader's."""
    kw = {"algorithm": algorithm, "steps_per_generation": 2, "num_iterations": 2, "max_steps": 8}
    full, _ = run_chain(tokenizer, tmp_path / "full", [], **kw)
    assert len(full) == 4 and len({tuple(row) for row in full}) == 4
    assert run_chain(tokenizer, tmp_path / "a", [2, 4], **kw) == (full, [True, False])
    assert run_chain(tokenizer, tmp_path / "b", [1, 3, 5], **kw) == (full, [True] * 3)
    lost, _ = run_chain(tokenizer, tmp_path / "c", [2, 4], broken_block=4, **kw)
    assert lost == full[2:]


@pytest.mark.integration
def test_resume_position_when_the_last_window_of_an_epoch_is_short(tokenizer, tmp_path):
    """Epoch of 2 prompt batches x block 4 = 8 micro-batches, windows of 3 + 3 + 2: step 3 ends the epoch.

    Epoch-relative micro-batch position after step s: 3, 6, 0, 3, 6, 0; only 0 and 4 are boundaries.
    """
    kw = {
        "steps_per_generation": 2,
        "num_iterations": 2,
        "gradient_accumulation_steps": 3,
        "max_steps": 6,
        "n_prompts": 4,
    }
    full, _ = run_chain(tokenizer, tmp_path / "full", [], **kw)
    assert len(full) == 8 and sorted(full[:4]) == sorted(full[4:])
    for i, (points, warned) in enumerate([([3], [False]), ([4], [True]), ([2, 3], [True, False])]):
        seen, got = run_chain(tokenizer, tmp_path / str(i), points, **kw)
        assert got == warned, points
        # the first epoch is identical; in the second TRL replays the first epoch's order (documented)
        assert seen[:4] == full[:4] and seen[4:] == full[:4] != full[4:], points


def test_restore_point_of_an_earlier_train_call_is_forgotten(tokenizer, tmp_path):
    """Block of 4, 3 steps: the second ``train()`` starts at data batch 0 with the old buffer."""
    log = PromptLog()
    run = make_run(
        tokenizer,
        tmp_path,
        advantage_shapers=[log],
        steps_per_generation=4,
        max_steps=3,
        save_strategy="steps",
        save_steps=1,
    )
    saved = run.config.run_dir / "trainer" / "checkpoint-1" / "research_rl_components.pt"

    def restore_point():
        return torch.load(saved, weights_only=True)[GENERATION_ROLLBACK_COMPONENT]["before"]

    run.train()
    assert restore_point() == {"advantage_shaper/0/prompt_log": {"seen": []}}
    assert len(log.seen) == 4
    run.trainer.train()
    assert restore_point() is None  # the 4 prompts of the first call are not taken back


def test_stateless_objects_register_no_component(tokenizer, tmp_path):
    trainer = make_run(
        tokenizer, tmp_path, reward_transforms=[Transform(lambda r, c: r)], advantage_shapers=[Baseline()]
    ).trainer
    assert not [k for k in trainer.research_components if k != "rl_rollouts"]


# ================================================================================== record
def test_run_record_names_the_active_objects(tokenizer, tmp_path):
    run = make_run(
        tokenizer,
        tmp_path,
        reward_transforms=[Transform(lambda r, c: r, "gate")],
        advantage_shapers=[Baseline(), Shaper(keep_signal)],
        run_name="named",
    )
    assert run.recorder.record["advantage_pipeline"] == {
        "reward_transforms": ["gate"],
        "advantage_shapers": ["test_baseline", "test_shaper"],
    }
    plain = make_run(tokenizer, tmp_path, run_name="plain")
    assert plain.recorder.record["advantage_pipeline"] == {"reward_transforms": [], "advantage_shapers": []}


@pytest.mark.integration
def test_resume_with_another_pipeline_warns_and_is_recorded(tokenizer, tmp_path):
    gate = [Transform(lambda r, c: r.clone(), "gate")]
    kw: dict[str, Any] = {"rewards": reward_a, "save_strategy": "steps", "save_steps": 1}
    first = make_run(tokenizer, tmp_path, reward_transforms=gate, **kw)
    first.train()
    checkpoint = first.config.run_dir / "trainer" / "checkpoint-1"

    def resume(**objects) -> tuple[list[str], dict[str, Any]]:
        run = make_run(tokenizer, tmp_path, **objects, **kw)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run.train(resume_from_checkpoint=str(checkpoint))
        record = json.loads((run.config.run_dir / "record.json").read_text())
        return [str(w.message) for w in caught if "objective changes" in str(w.message)], record

    messages, record = resume(reward_transforms=gate)
    assert messages == [] and "advantage_pipeline_change" not in record["resume_history"][-1]
    messages, record = resume()
    assert len(messages) == 1 and "gate" in messages[0]
    none: dict[str, list[str]] = {"reward_transforms": [], "advantage_shapers": []}
    assert record["advantage_pipeline"] == none
    assert record["resume_history"][-1]["advantage_pipeline_change"] == {
        "checkpoint": {**none, "reward_transforms": ["gate"]},
        "now": none,
    }
    # a checkpoint written before the names were saved: nothing to compare
    path = checkpoint / "research_rl_state.json"
    state = json.loads(path.read_text())
    del state["algorithm_state"]["advantage_pipeline"]
    path.write_text(json.dumps(state))
    assert resume()[0] == []
