"""Compute ledger: counts against independent references, budget stop, resume, budgeted comparison.

References: what the reward function is given, a forward hook on the model, TRL's own ``num_tokens``
and ``_total_train_tokens``, an uninterrupted run, and brute-force recomputation.
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import random
import time
import warnings
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
import torch

pytest.importorskip("trl")
pytest.importorskip("datasets")
pytest.importorskip("accelerate")
from datasets import Dataset
from transformers import GenerationConfig, GenerationMixin, TrainerCallback

from research_rl.core.config import DataSpec, ExperimentConfig, ModelSpec, OptimSpec, TrainerSpec
from research_rl.core.experiment import _jsonable
from research_rl.frontier.compute_budget import (
    AUXILIARY_STAGE,
    LEDGER_KEY,
    BudgetNotReached,
    ComputeLedger,
    UncountedGenerationError,
    _watch_generate,
    calibrated_budget,
    control_checklist,
    evaluations_at_budget,
    first_evaluation_at,
    track_compute,
)
from research_rl.models.model_interface import snapshot
from research_rl.models.tiny import build_tiny_llama
from research_rl.trainers import build_run
from research_rl.trainers.rl_common import AdvantageShaper, ShapedAdvantages


# ================================================================================== helpers
class RewardSpy:
    """Reward function that remembers how many completion tokens it was shown (train and eval apart)."""

    __name__ = "reward_spy"

    def __init__(self):
        self.trainer: Any = None
        self.train_tokens: list[int] = []
        self.eval_tokens = 0

    def __call__(self, completion_ids, **kwargs):
        n = sum(len(c) for c in completion_ids)
        if self.trainer.model.training:
            self.train_tokens.append(n)
        else:
            self.eval_tokens += n
        return [float(len(c)) + float(c[0] % 3) for c in completion_ids]


def rows(n: int = 16) -> list[dict]:
    return [{"prompt": f"{'1' * (i % 5 + 1)}+{i % 4}="} for i in range(n)]


def make_run(
    tokenizer,
    tmp_path,
    algorithm="grpo",
    name="run",
    seed=0,
    eval_rows=0,
    reward=None,
    data=None,
    init=0,
    optim=None,
    **kwargs,
):
    build: dict[str, Any] = {
        k: kwargs.pop(k) for k in ("advantage_shapers", "callbacks", "rollout_func") if k in kwargs
    }
    args = {
        "per_device_train_batch_size": 4,
        "max_steps": 3,
        "learning_rate": 1e-2,
        "lr_scheduler_type": "constant",
        "logging_steps": 1,
    }
    if algorithm == "sft":
        data = data or [{"text": "12+34=46" * (i % 3 + 1)} for i in range(16)]
    else:
        args |= {"num_generations": 4, "max_completion_length": 5}
        data = data or rows()
        build["reward_funcs"] = reward if reward is not None else RewardSpy()
    if algorithm == "rloo":
        args["beta"] = 0.0
    if eval_rows:
        args["per_device_eval_batch_size"] = 4
        build["eval_dataset"] = Dataset.from_list(rows(eval_rows))
    exp = ExperimentConfig(
        study_id="ledger_test",
        model=ModelSpec(name_or_path="tiny-llama-in-memory"),
        data=DataSpec(name="synthetic"),
        trainer=TrainerSpec(
            algorithm=algorithm, args={k: v for k, v in {**args, **kwargs}.items() if v is not None}
        ),
        optim=optim or OptimSpec(),
        seed=seed,
        output_dir=str(tmp_path),
        run_name=name,
    )
    run = build_run(
        exp,
        train_dataset=Dataset.from_list(data),
        model=build_tiny_llama(len(tokenizer), seed=init),
        processing_class=tokenizer,
        **build,
    )
    if isinstance(build.get("reward_funcs"), RewardSpy):
        build["reward_funcs"].trainer = run.trainer
    return run


def count_grad_positions(model) -> list[int]:
    """Independent count: attended positions of every forward that builds a graph."""
    seen: list[int] = []

    def hook(module, args, kwargs):
        if module.training and torch.is_grad_enabled():
            mask = kwargs.get("attention_mask")
            seen.append(int(mask.sum()) if mask is not None else kwargs["input_ids"].numel())

    model.register_forward_pre_hook(hook, with_kwargs=True)
    return seen


def same_params(a, b) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[n], b[n]) for n in a)


class Probe(AdvantageShaper):
    """Samples ``rows x new`` extra tokens per batch (EOS disabled, so the count is known by hand)."""

    name = "probe"

    def __init__(self, new: int = 7, charge: bool = True, scope: bool = True, through_copy: bool = False):
        self.new, self.charge, self.scope, self.through_copy = new, charge, scope, through_copy
        self.calls = 0

    def _generate(self, trainer) -> int:
        model = copy.deepcopy(trainer.model) if self.through_copy else trainer.model
        ids = torch.full((2, 3), 5)
        config = GenerationConfig(max_new_tokens=self.new, do_sample=False, pad_token_id=0, eos_token_id=None)
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=config)
        assert out.shape == (2, 3 + self.new)
        return 2 * self.new

    def __call__(self, output, trainer):
        self.calls += 1
        if self.scope:
            with trainer.compute_ledger.auxiliary("probe"):
                n = self._generate(trainer)
                if self.charge:
                    trainer.compute_ledger.charge(n)
        else:
            self._generate(trainer)
        return ShapedAdvantages(output["advantages"])


# ================================================================================== unit: ledger
def test_stage_seconds_are_exclusive_and_complete():
    """Random nesting against a brute-force replay that bills every tick to the innermost open scope."""
    rng = random.Random(0)
    now = [0.0]
    ledger = ComputeLedger(clock=lambda: now[0])
    expected: dict[str, float] = {}

    def work(depth: int, billed_to: str | None) -> None:
        for _ in range(4):
            dt = rng.randint(1, 9)
            now[0] += dt
            if billed_to is not None:
                expected[billed_to] = expected.get(billed_to, 0.0) + dt
            if depth < 3:
                kind = rng.choice(["generation", "update", "aux", "eval"])
                locked = billed_to in ("evaluation", AUXILIARY_STAGE)
                if kind == "eval":
                    with ledger.evaluation():
                        work(depth + 1, "evaluation")
                elif kind == "aux":
                    with ledger.auxiliary("probe"):
                        work(depth + 1, "evaluation" if billed_to == "evaluation" else AUXILIARY_STAGE)
                else:
                    with ledger._scope(kind):
                        work(depth + 1, billed_to if locked else kind)

    for _ in range(10):
        work(0, None)
    assert ledger.seconds == expected and len(expected) == 4
    assert ledger.training_seconds == sum(v for k, v in expected.items() if k != "evaluation")


def test_budget_excludes_evaluation_and_includes_every_source():
    ledger = ComputeLedger()
    ledger.charge(10, "rollout")
    ledger.charge(3, "discarded")
    with ledger.auxiliary("probe"):
        ledger.charge(4, prompt_tokens=9)
        with ledger.auxiliary("branch"):
            ledger.charge(5)
    with ledger.evaluation(), ledger.auxiliary("probe"):  # a shaper that also runs on eval batches
        ledger.charge(1000)
    assert ledger.tokens == {"rollout": 10, "evaluation": 1000, "discarded": 3, "probe": 4, "branch": 5}
    assert ledger.generated_tokens == 22 and ledger.prompt_tokens["probe"] == 9


def test_every_uncharged_generate_call_is_counted_once():
    ledger = ComputeLedger(strict=False)
    with ledger.auxiliary("outer"):
        ledger._on_generate()
        with ledger.auxiliary("inner"):
            for _ in range(3):
                ledger._on_generate()
        assert ledger.uncounted_generate_calls == 3
    assert ledger.uncounted_generate_calls == 4
    with ledger.auxiliary("charged"):
        ledger._on_generate()
        ledger.charge(2)
    with ledger.evaluation(), ledger.auxiliary("probe"):  # not in the budget, so nothing to charge
        ledger._on_generate()
    assert ledger.uncounted_generate_calls == 4


@pytest.mark.parametrize("method", ["generate", "generate_batch"])
def test_the_watcher_sees_both_generate_methods(tokenizer, monkeypatch, method):
    owner = next(c for c in GenerationMixin.__mro__ if method in vars(c))
    monkeypatch.setattr(owner, method, lambda self: "generated")
    model, ledger = build_tiny_llama(len(tokenizer), seed=0), ComputeLedger()
    with _watch_generate(ledger), pytest.raises(UncountedGenerationError):
        getattr(model, method)()
    assert getattr(model, method)() == "generated"  # no longer watched


@pytest.mark.parametrize("bad", [-1, 1.5, True, "3"])
def test_bad_charges_are_refused(bad):
    ledger = ComputeLedger()
    with pytest.raises(ValueError, match="non-negative int"):
        ledger.charge(bad, "probe")
    with pytest.raises(ValueError, match="needs source"):
        ledger.charge(1)
    for reserved in ("rollout", "evaluation"):
        with pytest.raises(ValueError, match="reserved"), ledger.auxiliary(reserved):
            pass


def test_state_round_trip_is_json_and_independent():
    ledger = ComputeLedger()
    ledger.charge(5, "probe")
    ledger.trained_tokens = 7
    with ledger.evaluation():
        pass
    ledger.record_evaluation({"acc": 0.5, "name": "text", "flag": True}, step=2)
    state = json.loads(json.dumps(ledger.state_dict()))
    other = ComputeLedger()
    other.load_state_dict(state)
    assert other.state_dict() == ledger.state_dict()
    assert other.evaluations[0]["metrics"] == {"acc": 0.5}
    other.charge(1, "probe")
    assert state["tokens"]["probe"] == 5  # the saved state is not aliased
    with pytest.raises(ValueError, match=r"lacks \['trained_tokens'\]"):
        other.load_state_dict({k: v for k, v in state.items() if k != "trained_tokens"})
    ledger.record_evaluation(
        {
            "np": np.float32(0.5),
            "n": np.int64(3),
            "t": torch.tensor(0.25),
            "one": torch.tensor([2.0]),
            "vector": torch.ones(2),
            "flag": np.bool_(True),
            "none": None,
        }
    )
    assert ledger.evaluations[-1]["metrics"] == {"np": 0.5, "n": 3.0, "t": 0.25, "one": 2.0}
    state["hardware"] = ["another machine"]
    other.load_state_dict(state)
    assert len(other.hardware) == 2


# ================================================================================== unit: comparison
RUN_ID = itertools.count(1)


def record(
    seed=0,
    scores=((50, 0.1), (100, 0.2), (150, 0.9)),
    hardware="A",
    args=None,
    uncounted=0,
    aux=None,
    setup=None,
    shapers=(),
    dataset=None,
    model=None,
    **config,
):
    """A record.json as a separate run would write it (its seconds are its own)."""
    args = {"learning_rate": 1e-6, **(args or {})}
    ledger = ComputeLedger().summary()
    ledger["seconds"] = {"update": next(RUN_ID) / 7}
    ledger["tokens"] |= {"rollout": 100, **(aux or {})}
    ledger["setup"] = {
        "learning_rate": args["learning_rate"] or 1e-6,  # None: TRL's default, absent from the config
        "reward_funcs": ["reward"],
        "rollout_func": None,
        **(setup or {}),
    }
    ledger["hardware"] = [hardware]
    ledger["uncounted_generate_calls"] = uncounted
    ledger["evaluations"] = [
        {
            "step": i,
            "block_complete": True,
            "generated_tokens": used,
            "trained_tokens": 2 * used,
            "training_seconds": used / 10,
            "applied_updates": i,
            "metrics": {"acc": score},
        }
        for i, (used, score) in enumerate(scores)
    ]
    trainer = {"algorithm": "grpo", "args": {k: v for k, v in args.items() if v is not None}}
    return {
        "seed": seed,
        "config": {"trainer": trainer, "seed": seed, "model": {"name_or_path": "m"}, **config},
        "dataset": {"num_rows": 9, "content_sha256": "d0"} | (dataset or {}),
        "model": {"num_parameters": 5, "weights_sha256": f"w{seed}", "commit_hash": None} | (model or {}),
        "advantage_pipeline": {"reward_transforms": [], "advantage_shapers": list(shapers)},
        LEDGER_KEY: ledger,
    }


def test_first_evaluation_at_or_after_the_budget_is_not_the_best_one():
    ledger = record()[LEDGER_KEY]
    at = {b: first_evaluation_at(ledger, b, "acc") for b in (1, 50, 51, 100, 101)}
    assert {b: e["value"] for b, e in at.items()} == {1: 0.1, 50: 0.1, 51: 0.2, 100: 0.2, 101: 0.9}
    assert at[51]["overshoot"] == 49 and at[51]["trained_tokens"] == 200
    assert first_evaluation_at(ledger, 11, "acc", "training_seconds")["value"] == 0.9
    with pytest.raises(BudgetNotReached, match="at 150"):
        first_evaluation_at(ledger, 151, "acc")
    with pytest.raises(BudgetNotReached, match="no evaluation reports 'other'"):
        first_evaluation_at(ledger, 1, "other")
    with pytest.raises(ValueError, match="unknown budget unit"):
        first_evaluation_at(ledger, 1, "acc", "steps")
    ledger["evaluations"][1]["block_complete"] = False  # charged tokens whose updates are still to come
    assert first_evaluation_at(ledger, 51, "acc")["value"] == 0.9
    ledger["evaluations"][2]["block_complete"] = False
    with pytest.raises(BudgetNotReached, match="unfinished generation block"):
        first_evaluation_at(ledger, 51, "acc")


def test_comparison_refuses_unusable_runs():
    good = [record(0), record(1)]
    out = evaluations_at_budget({"a": good, "b": good}, 100, "acc")
    assert {arm: {s: e["value"] for s, e in p.items()} for arm, p in out.items()} == {
        "a": {0: 0.2, 1: 0.2},
        "b": {0: 0.2, 1: 0.2},
    }

    def refused(match, arm, error=ValueError, unit="generated_tokens"):
        with pytest.raises(error, match=match):
            evaluations_at_budget({"a": good, "b": arm}, 10 if "sec" in unit else 100, "acc", unit)

    refused("same seeds", [record(0)])
    refused("same seeds", [])
    refused("appears twice", [record(0), record(0)])
    refused(
        r"arm 'b', seed 1: the last evaluation is at 90",
        [record(0), record(1, scores=((90, 0.5),))],
        BudgetNotReached,
    )
    refused("no compute ledger", [record(0), {"seed": 1}])
    refused("lower bound", [record(0), record(1, uncounted=1)])
    for bad in (math.nan, math.inf):  # as a float, and as the string the recorder writes to record.json
        broken = record(1, scores=((100, bad),))
        refused(f"seed 1: 'acc' is {bad} at the budget", [record(0), broken])
        refused(
            f"seed 1: 'acc' is {bad} at the budget", [record(0), json.loads(json.dumps(_jsonable(broken)))]
        )
    refused("not in order", [record(0), record(1, scores=((100, 0.1), (50, 0.1)))])
    slow = [record(0, hardware="B"), record(1, hardware="B")]
    refused("one hardware", slow, unit="training_seconds")
    evaluations_at_budget({"a": good, "b": slow}, 100, "acc")  # tokens compare across hardware
    evaluations_at_budget({"a": good, "b": good}, 10, "acc", "training_seconds")


def test_calibrated_budget_matches_exact_arithmetic():
    rng = random.Random(1)
    for _ in range(300):
        tokens, its = rng.randint(1, 10**6), rng.randint(1, 5)
        multiple, step = rng.randint(1, 60), rng.randint(1, 10**5)
        got = calibrated_budget(tokens, its, multiple=multiple, round_to=step)
        exact = Fraction(multiple * tokens, its)
        assert got % step == 0 and got >= exact > got - step
    # paper, Qwen2.5-1.5B: B = 12.25M is the 250k-multiple above 48 x (about 253k tokens / iteration)
    assert calibrated_budget(3 * 253_000, 3) == 12_250_000
    with pytest.raises(ValueError):
        calibrated_budget(0, 3)


def test_missing_and_unfit_controls_are_not_passed():
    """Every case plants one violation into a complete set of controls."""

    def pair(**kwargs):
        return [record(s, **kwargs) for s in (0, 1)]

    arms = {"grpo": pair(), "mc": pair(aux={"mc": 900}, shapers=["mc"])}
    names = {"retuned_learning_rate": "lr", "uninformative_signal": "random"}
    lr2x = {"learning_rate": 2e-6}
    fit = {
        "lr": pair(args={**lr2x, "lr_scheduler_type": "linear", "max_steps": 9}, run_name="lr"),
        "random": pair(aux={"mc": 300}, shapers=["random"]),
    }

    def check(controls=names, verifier="strict", **runs):
        return control_checklist(
            {**arms, **fit, **runs},
            100,
            "acc",
            treatment="mc",
            baseline="grpo",
            controls=controls,
            verifier=verifier,
        )

    nothing = check({}, None)
    assert {c["status"] for c in nothing["controls"].values()} == {"missing"} and not nothing["complete"]
    full = check()
    assert {k: c["status"] for k, c in full["controls"].items()} == {
        "retuned_learning_rate": "present",
        "uninformative_signal": "declared",
        "verifier_identity": "declared",
    }
    assert full["complete"]
    assert "75%, 'mc' 90%" in full["controls"]["uninformative_signal"]["detail"]  # 300/400 and 900/1000

    def one(name, status="invalid", **kwargs):
        got = check(**kwargs)
        assert not got["complete"]
        assert [k for k, c in got["controls"].items() if c["status"] not in ("present", "declared")] == [name]
        assert got["controls"][name]["status"] == status
        return got["controls"][name]["detail"]

    one("uninformative_signal", "missing", controls={"retuned_learning_rate": "lr"})
    one("uninformative_signal", "missing", random=[])
    one("verifier_identity", "missing", verifier=None)

    def lr(**kwargs):
        return one("retuned_learning_rate", lr=pair(**kwargs))

    assert "baseline's" in lr()
    assert "baseline's" in lr(args={"lr_scheduler_type": "linear"})
    assert "baseline's" in lr(args={"learning_rate": None})  # TRL's default, spelled out only once
    assert "num_generations" in lr(args={**lr2x, "num_generations": 8})
    assert "advantage_pipeline" in lr(args=lr2x, shapers=["silent"])
    assert "reward_funcs" in lr(args=lr2x, setup={"reward_funcs": ["other"]})
    assert "rollout_func" in lr(args=lr2x, setup={"rollout_func": "tools"})
    assert "['probe']" in lr(args=lr2x, aux={"probe": 5})
    assert "dataset is not" in lr(args=lr2x, dataset={"content_sha256": "d1"})
    assert "dataset is not" in lr(args=lr2x, dataset={"num_rows": 8, "content_sha256": None})
    assert "model is not" in lr(args=lr2x, model={"weights_sha256": "other"})
    assert "track_compute" in one(
        "retuned_learning_rate", lr=[{**r, LEDGER_KEY: {**r[LEDGER_KEY], "setup": {}}} for r in fit["lr"]]
    )
    other_model = [copy.deepcopy(r) for r in fit["lr"]]
    other_model[1]["config"]["model"]["name_or_path"] = "n"
    assert "seed 1: it also changes ['model.name_or_path']" in one("retuned_learning_rate", lr=other_model)
    assert "same seeds" in one("retuned_learning_rate", lr=fit["lr"][:1])

    def signal(runs):
        return one("uninformative_signal", random=runs)

    assert "before the budget" in signal(pair(scores=((10, 0.1),)))
    assert "'acc' is nan" in signal([_jsonable(r) for r in pair(scores=((100, math.nan),))])
    assert "generates []" in signal(pair())  # does not cost what the treatment costs
    assert "dataset is not that of 'mc'" in signal(pair(aux={"mc": 1}, dataset={"content_sha256": "d1"}))
    # the runs of another arm under a new name, also read back from disk
    for arm in ("mc", "grpo"):
        runs = [record(0, aux={"mc": 1}), json.loads(json.dumps(arms[arm][1]))]
        assert f"runs of '{arm}'" in signal(runs)
    shared = check(random=fit["lr"])["controls"]  # one arm in two roles serves in neither
    assert [shared[k]["status"] for k in names] == ["invalid", "invalid"]
    one("uninformative_signal", controls={**names, "uninformative_signal": "mc"})
    assert "runs of 'grpo'" in one("retuned_learning_rate", lr=arms["grpo"])

    # what the records cannot show is declared, not checked
    for unhashed in (
        {"dataset": {"content_sha256": None}},
        {"model": {"weights_sha256": None}},
    ):
        got = check(lr=pair(args=lr2x, **unhashed))["controls"]["retuned_learning_rate"]
        assert got["status"] == "declared" and str(list(unhashed)) in got["detail"]

    with pytest.raises(ValueError, match="unknown controls"):
        check({"retuned_lr": "lr"})
    for same in ("grpo", "copy"):
        with pytest.raises(ValueError, match="are the same runs"):
            control_checklist(
                {**arms, "copy": arms["grpo"]}, 100, "acc", treatment=same, baseline="grpo", controls={}
            )
    with pytest.raises(BudgetNotReached):  # the claim itself needs both arms at the budget
        control_checklist(arms, 999, "acc", treatment="mc", baseline="grpo", controls={})


# ================================================================================== construction
def test_track_compute_refusals_and_schedule_warning(tokenizer, tmp_path, monkeypatch):
    run = make_run(tokenizer, tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(type(run.trainer.accelerator), "num_processes", property(lambda self: 2))
        with pytest.raises(NotImplementedError, match="one process"):
            track_compute(run)
    for kwargs, match in (
        ({"budget": 0}, "positive"),
        ({"budget": math.inf}, "positive"),
        ({"budget": 5, "unit": "steps"}, "unknown budget unit"),
        ({"evals_per_budget": 4}, "needs a budget"),
        ({"budget": 5, "evals_per_budget": 4}, "needs an eval_dataset"),
    ):
        with pytest.raises(ValueError, match=match):
            track_compute(run, **kwargs)
    with pytest.raises(TypeError, match="GRPO, RLOO and SFT"):
        track_compute(object())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        track_compute(run, budget=5)  # constant schedule: silent
    with pytest.raises(ValueError, match="already has"):
        track_compute(run)
    with pytest.warns(UserWarning, match="different learning rates"):
        track_compute(make_run(tokenizer, tmp_path, name="lin", lr_scheduler_type="linear"), budget=5)
    sft = make_run(tokenizer, tmp_path, "sft", name="sft")
    with pytest.raises(ValueError, match="use 'trained_tokens'"):
        track_compute(sft, budget=5)


# ================================================================================== integration
@pytest.mark.integration
@pytest.mark.parametrize(
    ("algorithm", "extra"),
    [("grpo", {}), ("rloo", {}), ("grpo", {"num_iterations": 2, "gradient_accumulation_steps": 2})],
)
def test_counts_match_independent_references(tokenizer, tmp_path, algorithm, extra):
    spy = RewardSpy()
    run = make_run(
        tokenizer,
        tmp_path,
        algorithm,
        reward=spy,
        max_steps=4,
        max_completion_length=40,
        eval_rows=4,
        eval_strategy="steps",
        eval_steps=2,
        **extra,
    )
    ledger = track_compute(run)
    positions = count_grad_positions(run.trainer.model)
    out = run.train()
    assert ledger.tokens["rollout"] == sum(spy.train_tokens)
    assert len(set(spy.train_tokens)) > 1  # some rows ended early at EOS, so padding is really excluded
    assert ledger.tokens["evaluation"] == spy.eval_tokens > 0
    # TRL's own counter mixes prompt and completion tokens
    assert (
        ledger.prompt_tokens["rollout"] + ledger.tokens["rollout"] == run.trainer.state.num_input_tokens_seen
    )
    assert ledger.trained_tokens == sum(positions) > 0  # the evaluation forwards are not in it
    # with two passes over every rollout, twice the generated context is trained on
    passes = extra.get("num_iterations", 1)
    assert ledger.trained_tokens == passes * run.trainer.state.num_input_tokens_seen
    assert ledger.applied_updates == run.hooked_optimizer.applied_updates == 4
    assert ledger.uncounted_generate_calls == 0
    saved = out[LEDGER_KEY]
    assert saved["generated_tokens"] == ledger.generated_tokens and saved["stop_rule"] is None


@pytest.mark.integration
def test_skipped_steps_are_trained_on_but_not_applied(tokenizer, tmp_path):
    batches = itertools.count()

    def reward(completions, **kwargs):  # every second batch has equal rewards, hence zero advantages
        return [float(i == 0 and flat) for flat in [next(batches) % 2] for i in range(len(completions))]

    run = make_run(
        tokenizer, tmp_path, reward=reward, max_steps=4, optim=OptimSpec(skip_zero_advantage_steps=True)
    )
    ledger, positions = track_compute(run), count_grad_positions(run.trainer.model)
    run.train()
    assert run.trainer.state.global_step == 4 and ledger.applied_updates == 2
    assert len(positions) == 4 and ledger.trained_tokens == sum(positions)


@pytest.mark.integration
@pytest.mark.parametrize("padding_free", [False, True])
def test_sft_counts_match_trl_and_stop_at_trained_budget(tokenizer, tmp_path, padding_free):
    full = make_run(tokenizer, tmp_path, "sft", name="full", max_steps=6, padding_free=padding_free)
    ledger = track_compute(full)
    positions = count_grad_positions(full.trainer.model)
    full.train()
    assert ledger.trained_tokens == full.trainer._total_train_tokens == sum(positions)
    assert len(positions) == 6 and ledger.generated_tokens == 0
    budget = sum(positions[:2]) + 1
    cut = make_run(tokenizer, tmp_path, "sft", name="cut", max_steps=6, padding_free=padding_free)
    track_compute(cut, budget=budget, unit="trained_tokens")
    out = cut.train()
    assert cut.trainer.state.global_step == 3
    assert out[LEDGER_KEY]["stop_rule"] == {"budget": budget, "unit": "trained_tokens", "reached": True}


@pytest.mark.integration
def test_ledger_does_not_change_training(tokenizer, tmp_path):
    params = []
    for tracked in (False, True):
        run = make_run(tokenizer, tmp_path, name=f"tracked{tracked}")
        before = snapshot(run.trainer.model)
        if tracked:
            track_compute(run)
        original = GenerationMixin.generate
        start = time.perf_counter()
        run.train()
        if tracked:
            seconds = run.trainer.compute_ledger.seconds
            assert min(seconds.values()) >= 0 and seconds["generation"] > 0 and seconds["update"] > 0
            wall = time.perf_counter() - start
            assert wall / 2 < sum(seconds.values()) <= wall
        assert GenerationMixin.generate is original
        params.append(snapshot(run.trainer.model))
        assert not same_params(before, params[-1])
    assert same_params(*params)


@pytest.mark.integration
def test_stops_at_the_generation_block_not_inside_it(tokenizer, tmp_path):
    """Two passes over each rollout batch, one optimizer step each. The budget is spent by the second
    generation (step 3); stopping there would drop step 4, whose tokens are already charged."""
    spy = RewardSpy()
    probe = make_run(tokenizer, tmp_path, name="probe", reward=spy, max_steps=6, num_iterations=2)
    probe.train()
    first, second = spy.train_tokens[:2]
    for budget, stop in ((1, 2), (first, 2), (first + 1, 4), (first + second, 4), (first + second + 1, 6)):
        run = make_run(tokenizer, tmp_path, name=f"b{budget}", max_steps=20, num_iterations=2)
        ledger = track_compute(run, budget=budget)
        run.train()
        assert run.trainer.state.global_step == stop, budget
        assert ledger.generated_tokens == sum(spy.train_tokens[: stop // 2]) >= budget
        assert run.trainer._step % 2 == 0
    # the same block, now made of two micro-batches of one pass (4 completions each)
    spy = RewardSpy()
    run = make_run(tokenizer, tmp_path, name="spg", reward=spy, max_steps=20, steps_per_generation=2)
    track_compute(run, budget=1)
    run.train()
    assert run.trainer.state.global_step == 2 and len(spy.train_tokens) == 1
    # a run that ends at max_steps says that it did not get there
    run = make_run(tokenizer, tmp_path, name="short", max_steps=1)
    track_compute(run, budget=10**6)
    assert run.train()[LEDGER_KEY]["stop_rule"]["reached"] is False


@pytest.mark.integration
@pytest.mark.parametrize("through_copy", [False, True])
def test_auxiliary_tokens_count_toward_the_budget(tokenizer, tmp_path, through_copy):
    spy, probe = RewardSpy(), Probe(through_copy=through_copy)
    run = make_run(tokenizer, tmp_path, reward=spy, advantage_shapers=[probe], max_steps=10)
    ledger = track_compute(run, budget=60)
    run.train()
    steps = run.trainer.state.global_step
    spent = [t + 14 for t in spy.train_tokens]
    assert ledger.tokens["probe"] == 14 * probe.calls == 14 * steps
    assert ledger.generated_tokens == sum(spent) >= 60 > sum(spent[:-1])
    # TRL's num_tokens cannot see the probe
    assert run.trainer.state.num_input_tokens_seen == ledger.prompt_tokens["rollout"] + sum(spy.train_tokens)
    assert ledger.seconds[AUXILIARY_STAGE] > 0


@pytest.mark.integration
@pytest.mark.parametrize(
    "probe", [{"scope": False}, {"charge": False}, {"scope": False, "through_copy": True}]
)
def test_uncounted_generation_is_detected(tokenizer, tmp_path, probe):
    original = GenerationMixin.generate
    run = make_run(tokenizer, tmp_path, name="strict", advantage_shapers=[Probe(**probe)])
    track_compute(run)
    with pytest.raises(UncountedGenerationError, match="auxiliary"):
        run.train()
    assert GenerationMixin.generate is original  # also restored after a failure
    assert LEDGER_KEY in json.loads((run.recorder.run_dir / "record.json").read_text())

    run = make_run(tokenizer, tmp_path, name="lax", advantage_shapers=[Probe(**probe)])
    ledger = track_compute(run, strict=False)
    out = run.train()
    assert ledger.uncounted_generate_calls == 3
    ledger.record_evaluation({"acc": 1.0})
    with pytest.raises(ValueError, match="lower bound"):
        evaluations_at_budget({"a": [{**out, LEDGER_KEY: ledger.summary()}]}, 1, "acc")


@pytest.mark.integration
def test_trainer_generation_turns_of_a_shaper_are_counted_automatically(tokenizer, tmp_path):
    shown = []

    class Turn(AdvantageShaper):
        name = "turn"

        def __init__(self, scoped):
            self.scoped = scoped

        def __call__(self, output, trainer):
            prompts = [[5, 6, 7], [8, 9]]
            if self.scoped:
                with trainer.compute_ledger.auxiliary("branch"):
                    ids = trainer._generate_single_turn(prompts, None, {})
            else:
                ids = trainer._generate_single_turn(prompts, None, {})
            shown.append(sum(len(c) for c in ids))
            return ShapedAdvantages(output["advantages"])

    for scoped, source in ((True, "branch"), (False, "unlabelled")):
        shown.clear()
        spy = RewardSpy()
        run = make_run(tokenizer, tmp_path, "rloo", source, reward=spy, advantage_shapers=[Turn(scoped)])
        ledger = track_compute(run)
        run.train()
        assert ledger.tokens == {"rollout": sum(spy.train_tokens), "evaluation": 0, source: sum(shown)}
        assert ledger.prompt_tokens[source] == 5 * len(shown)


@pytest.mark.integration
def test_rollout_func_counts_policy_tokens_and_charged_branches(tokenizer, tmp_path):
    """``env_mask`` marks tool observations; a branch the rollout_func charges stays separate."""

    def rollout(prompts, trainer):
        with trainer.compute_ledger.auxiliary("discarded"):
            trainer.compute_ledger.charge(11)
        ids = [tokenizer(p)["input_ids"] for p in prompts]
        return {
            "prompt_ids": ids,
            "completion_ids": [[5, 6, 7, 8, 9]] * len(prompts),
            "logprobs": None,
            "env_mask": [[1, 1, 0, 0, 1]] * len(prompts),
        }

    run = make_run(
        tokenizer, tmp_path, rollout_func=rollout, reward=lambda completions, **k: [1.0, 0.0, 0.0, 0.0]
    )
    ledger = track_compute(run)
    run.train()
    assert ledger.tokens == {"rollout": 3 * 4 * 3, "evaluation": 0, "discarded": 33}
    assert (
        ledger.prompt_tokens["rollout"] + ledger.tokens["rollout"] == run.trainer.state.num_input_tokens_seen
    )
    # the observations are generated by nobody but do pass through the update
    assert ledger.trained_tokens == ledger.prompt_tokens["rollout"] + 3 * 4 * 5


@pytest.mark.integration
def test_evaluations_are_outside_the_budget_and_scheduled_by_it(tokenizer, tmp_path):
    spy = RewardSpy()
    run = make_run(tokenizer, tmp_path, reward=spy, eval_rows=4, max_steps=50)
    ledger = track_compute(run, budget=100, evals_per_budget=4)
    out = run.train()
    assert ledger.tokens["evaluation"] == spy.eval_tokens > 0
    assert ledger.generated_tokens == sum(spy.train_tokens)
    # brute force: at which optimizer steps is a new quarter of the budget passed?
    due, used, quarters = [], 0, 0
    for step, n in enumerate(spy.train_tokens, start=1):
        used += n
        if used // 25 > quarters:
            quarters = used // 25
            due.append((step, used))
    assert [(e["step"], e["generated_tokens"]) for e in ledger.evaluations] == due and len(due) >= 3
    assert due[-1][0] == run.trainer.state.global_step and due[-1][1] >= 100 > used - spy.train_tokens[-1]
    metric = "eval_rewards/reward_spy/mean"
    chosen = evaluations_at_budget({"a": [out]}, 100, metric)["a"][0]
    assert chosen["generated_tokens"] == used and chosen["overshoot"] == used - 100
    # evaluating again after training adds a point that must not replace the first one
    run.trainer.evaluate()
    assert len(ledger.evaluations) == len(due) + 1
    assert first_evaluation_at(ledger.summary(), 100, metric) == chosen
    # neither evaluation nor prediction is training
    before = ledger.training_seconds, ledger.generated_tokens, ledger.tokens["evaluation"]
    run.trainer.predict(run.trainer.eval_dataset)
    assert (ledger.training_seconds, ledger.generated_tokens) == before[:2]
    assert ledger.tokens["evaluation"] == spy.eval_tokens > before[2]


@pytest.mark.integration
def test_one_evaluation_per_fraction_of_the_budget(tokenizer, tmp_path):
    """A step generates at most 20 tokens, so each half of this budget spans several steps."""
    spy = RewardSpy()
    run = make_run(tokenizer, tmp_path, reward=spy, eval_rows=4, max_steps=50)
    ledger = track_compute(run, budget=200, evals_per_budget=2)
    run.train()
    totals = list(itertools.accumulate(spy.train_tokens))
    first_past = [1 + next(i for i, used in enumerate(totals) if used >= b) for b in (100, 200)]
    assert [e["step"] for e in ledger.evaluations] == first_past and first_past[0] >= 5


@pytest.mark.integration
def test_the_budget_stop_is_evaluated_without_a_schedule(tokenizer, tmp_path):
    metric = "eval_rewards/reward_spy/mean"
    run = make_run(tokenizer, tmp_path, eval_rows=4, max_steps=50, eval_strategy="steps", eval_steps=4)
    track_compute(run, budget=100)
    out = run.train()
    stop = run.trainer.state.global_step
    assert stop % 4  # HF's own schedule has no evaluation here
    assert [e["step"] for e in out[LEDGER_KEY]["evaluations"]] == [*range(4, stop, 4), stop]
    assert evaluations_at_budget({"a": [out]}, 100, metric)["a"][0]["step"] == stop
    run = make_run(tokenizer, tmp_path, name="no_eval_data", max_steps=50)
    track_compute(run, budget=1)
    assert run.train()[LEDGER_KEY]["evaluations"] == []


@pytest.mark.integration
def test_an_evaluation_inside_a_generation_block_is_not_the_result(tokenizer, tmp_path):
    run = make_run(
        tokenizer,
        tmp_path,
        eval_rows=4,
        max_steps=50,
        num_iterations=4,
        eval_strategy="steps",
        eval_steps=1,
    )
    track_compute(run, budget=1)
    out = run.train()
    evaluations = out[LEDGER_KEY]["evaluations"]
    assert [(e["step"], e["block_complete"]) for e in evaluations] == [
        (1, False),
        (2, False),
        (3, False),
        (4, True),
    ]
    assert len({e["generated_tokens"] for e in evaluations}) == 1
    chosen = evaluations_at_budget({"a": [out]}, 1, "eval_rewards/reward_spy/mean")["a"][0]
    assert chosen["step"] == chosen["applied_updates"] == 4


@pytest.mark.integration
def test_resume_continues_the_counts(tokenizer, tmp_path):
    def start(name, **kwargs):
        run = make_run(
            tokenizer,
            tmp_path,
            name=name,
            advantage_shapers=[Probe()],
            save_strategy="steps",
            save_steps=2,
            **kwargs,
        )
        return run, track_compute(run, budget=10**6)

    full, reference = start("full", max_steps=4)
    full.train()
    cut, _ = start("cut", max_steps=4)

    class Stop(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            control.should_training_stop = state.global_step == 3  # after checkpoint-2: step 3 is lost

    cut.trainer.add_callback(Stop())
    cut.train()
    assert cut.trainer.state.global_step == 3
    checkpoint = f"{cut.trainer.args.output_dir}/checkpoint-2"
    resumed, ledger = start("cut", max_steps=4)
    resumed.train(resume_from_checkpoint=checkpoint)
    assert same_params(snapshot(full.trainer.model), snapshot(resumed.trainer.model))

    def counts(x):
        return {k: v for k, v in x.state_dict().items() if k != "seconds"}

    assert counts(ledger) == counts(reference) and ledger.tokens["probe"] == 4 * 14
    # a budget that the checkpoint has already spent must not buy another step
    late = make_run(
        tokenizer,
        tmp_path,
        name="cut",
        advantage_shapers=[Probe()],
        max_steps=4,
        save_strategy="steps",
        save_steps=2,
    )
    track_compute(late, budget=1)
    with pytest.raises(ValueError, match="already spent"):
        late.train(resume_from_checkpoint=checkpoint)
    assert late.trainer.state.global_step == 2


@pytest.mark.integration
def test_resume_keeps_the_evaluation_schedule_also_under_a_larger_budget(tokenizer, tmp_path):
    def start(budget):  # always the same run directory: ResearchRL resumes a run under its own name
        run = make_run(tokenizer, tmp_path, eval_rows=4, max_steps=60, save_strategy="steps", save_steps=1)
        return run, track_compute(run, budget=budget, evals_per_budget=2)

    def points(ledger):
        return [(e["step"], e["generated_tokens"]) for e in ledger.evaluations]

    full, reference = start(200)
    full.train()
    half = points(reference)[0][0]
    assert len(points(reference)) == 2
    # right after an evaluation: repeating it would be as wrong as forgetting it
    for step in (half - 1, half, half + 1):
        resumed, ledger = start(200)
        resumed.train(resume_from_checkpoint=f"{full.trainer.args.output_dir}/checkpoint-{step}")
        assert points(ledger) == points(reference), step

    # a finished run is continued to three times its budget (fractions of 100 become fractions of 300)
    last = full.trainer.state.global_step
    longer, ledger = start(600)
    out = longer.train(resume_from_checkpoint=f"{full.trainer.args.output_dir}/checkpoint-{last}")
    assert points(ledger)[:2] == points(reference) and len(points(ledger)) == 4
    middle, stop = points(ledger)[2:]
    assert 300 <= middle[1] < 320 and 600 <= stop[1] < 620  # a step generates at most 20 tokens
    chosen = evaluations_at_budget({"a": [out]}, 600, "eval_rewards/reward_spy/mean")["a"][0]
    assert chosen["step"] == longer.trainer.state.global_step == stop[0]


@pytest.mark.integration
def test_seconds_land_in_the_right_stage(tokenizer, tmp_path):
    """The clock moves only where this test moves it, so every stage has one exact expected value."""
    now = [0.0]
    spent: dict[str, float] = {}

    def work(what: str, seconds: float) -> None:
        now[0] += seconds
        spent[what] = spent.get(what, 0.0) + seconds

    def reward(completions, **kwargs):
        work("reward" if run.trainer.model.training else "evaluation", 3)
        return [float(i) for i in range(len(completions))]

    class Credit(AdvantageShaper):
        name = "credit"

        def __call__(self, output, trainer):
            work("credit" if trainer.model.training else "evaluation", 5)
            return ShapedAdvantages(output["advantages"])

    class Logging(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            work("evaluation" if "eval_loss" in logs else "other", 7)

    def forward(module, args):
        if not module.training:
            work("evaluation", 11)
        elif torch.is_grad_enabled():
            work("update", 13)
        else:
            work("generation" if generating else "scoring", 17)

    run = make_run(
        tokenizer,
        tmp_path,
        reward=reward,
        advantage_shapers=[Credit()],
        callbacks=[Logging()],
        max_steps=4,
        num_iterations=2,  # needs the old log-probs: a no-grad scoring pass
        eval_rows=4,
        eval_strategy="steps",
        eval_steps=2,
    )
    generating: list[bool] = []
    generate = run.trainer.model.generate

    def marked(*args, **kwargs):
        generating.append(True)
        try:
            return generate(*args, **kwargs)
        finally:
            generating.pop()

    run.trainer.model.generate = marked
    ledger = track_compute(run)
    ledger._clock, ledger._last = (lambda: now[0]), 0.0
    run.trainer.model.register_forward_pre_hook(forward)
    run.train()
    assert spent.keys() == {"generation", "scoring", "reward", "credit", "update", "evaluation", "other"}
    assert {k: v for k, v in ledger.seconds.items() if v} == spent
    # logging and evaluation are not training time; every other stage is
    assert ledger.training_seconds == now[0] - spent["other"] - spent["evaluation"]


@pytest.mark.integration
def test_checklist_reads_real_records(tokenizer, tmp_path):
    def train(arm, seed, **kwargs):
        run = make_run(
            tokenizer, tmp_path, name=f"{arm}{seed}", seed=seed, eval_rows=4, max_steps=20, **kwargs
        )
        track_compute(run, budget=50, evals_per_budget=1)
        return run.train()

    arms = {
        "grpo": [train("grpo", s) for s in (0, 1)],
        "probe": [train("probe", s, advantage_shapers=[Probe()]) for s in (0, 1)],
        "lr": [train("lr", s, learning_rate=2e-2) for s in (0, 1)],
    }
    arms = {arm: [json.loads(json.dumps(r)) for r in records] for arm, records in arms.items()}
    metric = "eval_rewards/reward_spy/mean"
    points = evaluations_at_budget(arms, 50, metric)
    assert (
        points["probe"][0]["applied_updates"] < points["grpo"][0]["applied_updates"]
    )  # same tokens, fewer updates
    got = control_checklist(
        arms, 50, metric, treatment="probe", baseline="grpo", controls={"retuned_learning_rate": "lr"}
    )
    assert {k: c["status"] for k, c in got["controls"].items()} == {
        "retuned_learning_rate": "present",
        "uninformative_signal": "missing",
        "verifier_identity": "missing",
    }
    assert not got["complete"]

    def status(baseline, **lr):
        got = control_checklist(
            {"grpo": baseline, "probe": arms["probe"][:1], "lr": [train("other", 0, **lr)]},
            50,
            "eval_reward",
            treatment="probe",
            baseline="grpo",
            controls={"retuned_learning_rate": "lr"},
        )["controls"]["retuned_learning_rate"]
        return got["status"], got["detail"]

    grpo = arms["grpo"][:1]
    for confound, detail in (
        ({"advantage_shapers": [Probe()]}, "advantage_pipeline"),
        ({"data": [{"prompt": "9+9="}] * 16}, "dataset"),
        ({"init": 1}, "model"),
        ({"reward": lambda completions, **k: [0.0] * len(completions)}, "reward_funcs"),
    ):
        got = status(grpo, learning_rate=2e-2, **confound)
        assert got[0] == "invalid" and detail in got[1]
    default = [train("default", 0, learning_rate=None)]  # the baseline leaves out TRL's default
    assert "learning_rate" not in default[0]["config"]["trainer"]["args"]
    assert "baseline's" in status(default, learning_rate=default[0]["final_metrics"]["learning_rate"])[1]
    assert status(default, learning_rate=2e-2)[0] == "present"
