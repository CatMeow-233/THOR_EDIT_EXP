"""The 2026 modules together: package exports, combinations across modules, the record, the example."""

from __future__ import annotations

import importlib
import importlib.util
import json
import pkgutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import TrainerCallback

import research_rl.evaluation as evaluation
import research_rl.frontier as frontier
from research_rl.core.config import DataSpec, ExperimentConfig, ModelSpec, OptimSpec, TrainerSpec
from research_rl.evaluation import LeakItem, audit_dataset
from research_rl.frontier import MaxAtKShaper, ServedDitherCallback, ShaperRule, TRLRule, audit_rule
from research_rl.frontier.objective_audit import NotAScalarObjectiveError
from research_rl.models.tiny import build_char_tokenizer, build_tiny_llama, save_tiny_model
from research_rl.trainers import build_run
from research_rl.trainers.rl_common import AdvantageShaper, ShapedAdvantages

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("package", [evaluation, frontier])
def test_exports_resolve(package):
    assert package.__all__ == sorted(set(package.__all__))
    assert all(hasattr(package, name) for name in package.__all__)
    # An exported function named like its module would hide the module from ``from package import module``.
    for module in pkgutil.iter_modules(package.__path__):
        full = f"{package.__name__}.{module.name}"
        assert getattr(package, module.name, None) in (None, importlib.import_module(full)), full


@pytest.mark.parametrize(
    "base",
    [TRLRule(loss_type="dr_grpo", scale_rewards="none"), TRLRule("rloo")],
    ids=["grpo", "rloo"],
)
def test_audit_of_max_at_k_ascends_pass_at_k(base):
    """d/dp [1 - (1 - p)**k] = k (1 - p)**(k - 1): the shaper's weight must be proportional to it."""
    p = [0.05, 0.3, 0.5, 0.9]
    for k in (2, 3):
        weight = audit_rule(ShaperRule([MaxAtKShaper(k=k)], base), num_generations=6).weight(p)
        exact = [k * (1 - x) ** (k - 1) for x in p]
        ratio = [w / e for w, e in zip(weight, exact)]
        assert ratio == pytest.approx([ratio[0]] * len(p), rel=1e-5)
        assert ratio[0] > 0


def test_audit_reports_the_settings_of_the_rule_not_defaults():
    """The stand-in trainer serves the rule's own settings, so a refusal of the shaper is still a refusal."""
    with pytest.raises(ValueError, match="scale_rewards='group'"):
        audit_rule(ShaperRule([MaxAtKShaper(k=2)], TRLRule(loss_type="dr_grpo")), num_generations=4)
    rloo = TRLRule("rloo", normalize_advantages=True)
    with pytest.raises((ValueError, NotAScalarObjectiveError), match="normalize_advantages"):
        audit_rule(ShaperRule([MaxAtKShaper(k=2)], rloo), num_generations=4)


def test_stand_in_serves_the_settings_of_the_rule():
    seen = {}

    class Spy(AdvantageShaper):
        def __call__(self, output, trainer):
            names = ("beta", "reward_weights", "reward_clip_range", "normalize_advantages")
            for name in names if trainer.shaper_context.algorithm == "rloo" else ("beta", "loss_type"):
                seen[name] = getattr(trainer, name)
            seen["n_rewards"] = len(trainer.reward_funcs)
            if trainer.shaper_context.algorithm == "grpo":
                seen["scale_rewards"] = trainer.scale_rewards
            return ShapedAdvantages(output["advantages"])

    grpo = TRLRule(loss_type="luspo", scale_rewards="none")
    ShaperRule([Spy()], grpo)(torch.tensor([[0.0, 1.0]]))
    assert seen == {"beta": 0.0, "loss_type": "luspo", "scale_rewards": "none", "n_rewards": 1}
    seen.clear()
    rloo = TRLRule("rloo", normalize_advantages=True, reward_weight=0.5, reward_clip_range=(-1.0, 0.4))
    ShaperRule([Spy()], rloo)(torch.tensor([[0.0, 1.0]]))
    assert seen.pop("reward_weights").tolist() == [0.5]
    assert seen == {
        "beta": 0.0,
        "reward_clip_range": (-1.0, 0.4),
        "normalize_advantages": True,
        "n_rewards": 1,
    }
    # A real trainer is the authority on its own settings.
    real = SimpleNamespace(model=None, reward_funcs=[1, 2], beta=0.7, loss_type="dapo", scale_rewards="group")
    seen.clear()
    ShaperRule([Spy()], grpo, trainer=real)(torch.tensor([[0.0, 1.0]]))
    assert seen == {"beta": 0.7, "loss_type": "dapo", "scale_rewards": "group", "n_rewards": 2}


def sft_run(out, callbacks=(), model=None, **args):
    from datasets import Dataset

    tokenizer = build_char_tokenizer()
    if model is None:
        model = build_tiny_llama(len(tokenizer))
        with torch.no_grad():
            for p in model.parameters():  # a released checkpoint sits on the bf16 grid
                p.copy_(p.to(torch.bfloat16))
    exp = ExperimentConfig(
        study_id="dither",
        output_dir=str(out),
        run_name="r",
        model=ModelSpec(name_or_path="research_rl:tiny"),
        data=DataSpec(name="synthetic"),
        trainer=TrainerSpec(algorithm="sft", args={"max_steps": 1, "bf16": True, "use_cpu": True} | args),
        optim=OptimSpec(),
    )
    return build_run(
        exp,
        model=model,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list([{"prompt": "1+1=", "completion": "2"}] * 16),
        callbacks=list(callbacks),
    )


def saved_record(run):
    return json.loads((run.config.run_dir / "record.json").read_text(encoding="utf-8"))


class Fail(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        raise RuntimeError("the original failure")


@pytest.mark.integration
@pytest.mark.parametrize("dither", [False, True])
def test_record_says_that_the_start_was_dithered(tmp_path, dither):
    run = sft_run(tmp_path, [ServedDitherCallback(seed=5)] if dither else [])
    run.train()
    saved = saved_record(run)
    assert saved["precision"]["param_dtypes"].keys() == {"float32"}
    if dither:
        assert saved["precision"]["served_dither"]["seed"] == 5
    else:
        assert "served_dither" not in saved["precision"]


@pytest.mark.integration
def test_record_keeps_the_dither_of_a_failed_run_and_of_a_careless_resume(tmp_path):
    failed = sft_run(tmp_path / "failed", [ServedDitherCallback(seed=5), Fail()])
    with pytest.raises(RuntimeError, match="the original failure"):
        failed.train()
    assert saved_record(failed)["status"] == "failed"
    assert saved_record(failed)["precision"]["served_dither"]["seed"] == 5

    steps = {"save_strategy": "steps", "save_steps": 1, "max_steps": 2, "per_device_train_batch_size": 4}
    sft_run(tmp_path / "resumed", [ServedDitherCallback(seed=5)], **steps).train()
    resumed = sft_run(tmp_path / "resumed", **steps)  # the callback was forgotten
    resumed.train(resume_from_checkpoint=str(next(resumed.config.run_dir.rglob("checkpoint-1"))))
    assert saved_record(resumed)["precision"]["served_dither"]["seed"] == 5


@pytest.mark.integration
@pytest.mark.parametrize("content", ['{"stateful_callbacks": ', "", "[]"])
@pytest.mark.parametrize("fails", [False, True])
def test_a_damaged_trainer_state_next_to_the_model_changes_nothing(tmp_path, content, fails):
    from transformers import AutoModelForCausalLM

    source = save_tiny_model(tmp_path / "source")
    (source / "trainer_state.json").write_text(content)
    run = sft_run(tmp_path, [Fail()] if fails else [], model=AutoModelForCausalLM.from_pretrained(source))
    if fails:
        with pytest.raises(RuntimeError, match="the original failure"):
            run.train()
        assert "the original failure" in json.dumps(saved_record(run)["error"])
    else:
        run.train()
    assert saved_record(run)["status"] == ("failed" if fails else "completed")


@pytest.mark.integration
def test_example_runs_the_whole_protocol(tmp_path):
    path = REPO / "examples" / "frontier_comparison_tiny.py"
    spec = importlib.util.spec_from_file_location("frontier_comparison_tiny", path)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    report = example.main(["--output-dir", str(tmp_path), "--max-steps", "2"])
    assert report["leaking_cues"] == [] and report["test_prompts_seen_in_training"] == 0.0
    assert report["controls"]["controls"]["retuned_learning_rate"]["status"] == "present"
    assert report["controls"]["complete"] is False  # two controls were not run, and the report says so
    assert report["primary"]["n_seeds"] == 2 and report["primary"]["n_items"] == 100
    grpo, maxk = report["implied_weight_at_pass_rate_0.1_0.5_0.9"].values()
    assert grpo == pytest.approx([grpo[0]] * 3) and maxk[0] > maxk[1] > maxk[2] > 0
    assert json.loads((tmp_path / "comparison.json").read_text())["primary"]["reject"] is False
    record = json.loads(next(tmp_path.rglob("max_at_2-seed0/record.json")).read_text())
    assert "compute_ledger" in record and record["advantage_pipeline"]["reward_transforms"]
    for bad in (["--seeds", "1"], ["--margin", "0"], ["--budget", "0"]):  # refused before any training
        with pytest.raises(SystemExit):
            example.main(["--output-dir", str(tmp_path), *bad])
    assert (tmp_path / "comparison.json").exists()


def test_leak_statement_names_verbatim_duplicates():
    def items(start, n):
        return [
            LeakItem(id=str(i), prompt=f"{i * 37 % 1009}+{i * 53 % 1013}=", answer="ab"[i * i % 7 % 2])
            for i in range(start, start + n)
        ]

    clean = audit_dataset(items(0, 200), items(200, 100), n_permutations=199)
    assert "verbatim" not in clean.statement
    dirty = audit_dataset(items(0, 200), items(150, 100), n_permutations=199)
    assert "CONTAMINATED: 50.0% of eval prompts occur verbatim in train" in dirty.statement
