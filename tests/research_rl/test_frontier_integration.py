"""The 2026 modules together: package exports, combinations across modules, the record, the example."""

from __future__ import annotations

import importlib
import importlib.util
import json
import pkgutil
from pathlib import Path

import pytest
import torch

import research_rl.evaluation as evaluation
import research_rl.frontier as frontier
from research_rl.core.config import DataSpec, ExperimentConfig, ModelSpec, OptimSpec, TrainerSpec
from research_rl.frontier import MaxAtKShaper, ServedDitherCallback, ShaperRule, TRLRule, audit_rule
from research_rl.frontier.objective_audit import NotAScalarObjectiveError
from research_rl.models.tiny import build_char_tokenizer, build_tiny_llama
from research_rl.trainers import build_run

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


@pytest.mark.integration
@pytest.mark.parametrize("dither", [False, True])
def test_record_says_that_the_start_was_dithered(tmp_path, dither):
    from datasets import Dataset

    tokenizer = build_char_tokenizer()
    model = build_tiny_llama(len(tokenizer))
    with torch.no_grad():
        for p in model.parameters():  # a released checkpoint sits on the bf16 grid
            p.copy_(p.to(torch.bfloat16))
    exp = ExperimentConfig(
        study_id="dither",
        output_dir=str(tmp_path),
        run_name="r",
        model=ModelSpec(name_or_path="research_rl:tiny"),
        data=DataSpec(name="synthetic"),
        trainer=TrainerSpec(algorithm="sft", args={"max_steps": 1, "bf16": True, "use_cpu": True}),
        optim=OptimSpec(),
    )
    run = build_run(
        exp,
        model=model,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list([{"prompt": "1+1=", "completion": "2"}] * 8),
        callbacks=[ServedDitherCallback(seed=5)] if dither else [],
    )
    run.train()
    saved = json.loads((exp.run_dir / "record.json").read_text(encoding="utf-8"))
    assert saved["precision"]["param_dtypes"].keys() == {"float32"}
    if dither:
        assert saved["precision"]["served_dither"]["seed"] == 5
    else:
        assert "served_dither" not in saved["precision"]


@pytest.mark.integration
def test_example_runs_the_whole_protocol(tmp_path):
    path = REPO / "examples" / "frontier_comparison_tiny.py"
    spec = importlib.util.spec_from_file_location("frontier_comparison_tiny", path)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    report = example.main(["--output-dir", str(tmp_path), "--max-steps", "2"])
    assert report["leaking_cues"] == []
    assert report["controls"]["controls"]["retuned_learning_rate"]["status"] == "present"
    assert report["controls"]["complete"] is False  # two controls were not run, and the report says so
    assert report["primary"]["n_seeds"] == 2 and report["primary"]["n_items"] == 100
    grpo, maxk = report["implied_weight_at_pass_rate_0.1_0.5_0.9"].values()
    assert grpo == pytest.approx([grpo[0]] * 3) and maxk[0] > maxk[1] > maxk[2] > 0
    assert json.loads((tmp_path / "comparison.json").read_text())["primary"]["reject"] is False
    record = json.loads(next(tmp_path.rglob("max_at_2-seed0/record.json")).read_text())
    assert "compute_ledger" in record and record["advantage_pipeline"]["reward_transforms"]
    with pytest.raises(SystemExit):
        example.main(["--seeds", "1"])
