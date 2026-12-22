#!/usr/bin/env python
"""How to compare two training methods with the 2026 tools: one small, complete protocol on CPU.

The question is "does max@K credit beat plain GRPO?", asked on a random tiny Llama and a toy task
(write a digit whose parity matches the sum in the prompt). The steps are the point, not the numbers:

1. audit the data for label leaks before training (``evaluation.leakage``);
2. compute which objective each advantage rule ascends (``frontier.objective_audit``);
3. train every arm with the same seeds up to the same number of generated tokens, with a brevity reward
   that counts only for correct answers (``frontier.compute_budget``, ``AnchorGate``, ``MaxAtKShaper``);
4. include a learning-rate control, and list the controls that are missing (``control_checklist``);
5. test the one contrast declared in advance over seeds *and* items (``evaluation.inference``).

Read ``mean_score.untrained`` before any "equivalent": arms that share their start and barely train are
equivalent for a trivial reason, and with a small ``--budget`` this script shows exactly that. The
``item_level`` row is about these checkpoints only; the claim about the method is ``crossed``.

A random tiny model says nothing about real LLM quality. NOT_TESTED on a GPU or a real checkpoint. The
report is written to ``<output_dir>/comparison.json``. See docs/research_rl/FRONTIER_2026.md.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Any

os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")

import numpy as np
import torch
from datasets import Dataset

from research_rl.core.config import DataSpec, ExperimentConfig, ModelSpec, OptimSpec, TrainerSpec
from research_rl.evaluation import (
    ItemOutcomes,
    LeakItem,
    PrimaryFamily,
    audit_dataset,
    crossed_paired_test,
    tost,
)
from research_rl.frontier import (
    AnchorGate,
    MaxAtKShaper,
    ShaperRule,
    TRLRule,
    audit_rule,
    control_checklist,
    evaluations_at_budget,
    track_compute,
)
from research_rl.models.tiny import build_char_tokenizer, build_tiny_llama
from research_rl.trainers import build_run

GROUP = 4  # completions per prompt
PRIMARY = "max_at_2 - grpo"  # declared before training; every other contrast is exploratory
METRIC = "eval_rewards/correct/mean"
# arm -> (learning rate, advantage shapers)
ARMS: dict[str, tuple[float, tuple[Any, ...]]] = {
    "grpo": (1e-3, ()),
    "grpo_lr2x": (2e-3, ()),
    "max_at_2": (1e-3, (MaxAtKShaper,)),
}


def problem_splits(sizes: dict[str, int], seed: int) -> dict[str, list[LeakItem]]:
    """Disjoint splits: drawing each split on its own would put some test prompts into the training set."""
    pairs = [(a, b) for a in range(10, 100) for b in range(10, 100)]
    drawn = iter(random.Random(seed).sample(pairs, sum(sizes.values())))
    return {
        split: [
            LeakItem(id=f"{split}-{i}", prompt=f"{a}+{b}=", answer="even" if (a + b) % 2 == 0 else "odd")
            for i, (a, b) in zip(range(n), drawn)
        ]
        for split, n in sizes.items()
    }


def is_correct(completion: str, answer: str) -> bool:
    """The first digit written has the parity of the sum."""
    digit = next((c for c in completion if c in "0123456789"), None)
    return digit is not None and ("even" if int(digit) % 2 == 0 else "odd") == answer


def correct(completions: list[str], answer: list[str], **_: Any) -> list[float]:
    return [float(is_correct(c, a)) for c, a in zip(completions, answer)]


def short(completions: list[str], **_: Any) -> list[float]:
    """Auxiliary reward; alone it would give wrong but short answers a positive advantage."""
    return [float(len(c) <= 4) for c in completions]


def as_dataset(items: list[LeakItem]) -> Dataset:
    return Dataset.from_list([{"prompt": item.prompt, "answer": item.answer} for item in items])


def train_arm(arm: str, seed: int, out: Path, data: tuple[Dataset, Dataset], budget: int) -> tuple[Any, dict]:
    learning_rate, shapers = ARMS[arm]
    tokenizer = build_char_tokenizer()
    exp = ExperimentConfig(
        study_id="frontier-comparison-tiny",
        seed=seed,
        output_dir=str(out),
        run_name=f"{arm}-seed{seed}",
        model=ModelSpec(name_or_path="research_rl:tiny"),
        data=DataSpec(name="synthetic-parity"),
        trainer=TrainerSpec(
            algorithm="grpo",
            args={
                "max_steps": 10_000,  # the token budget stops the run
                "per_device_train_batch_size": 4 * GROUP,
                "per_device_eval_batch_size": 4 * GROUP,
                "num_generations": GROUP,
                "max_completion_length": 8,
                "learning_rate": learning_rate,
                "lr_scheduler_type": "constant",  # arms stop at different steps: a decay would confound them
                "loss_type": "dr_grpo",  # constant normaliser: an unbiased advantage is an unbiased gradient
                "scale_rewards": "none",  # group std would turn a binary max@K credit back into plain GRPO
                "reward_weights": [1.0, 0.1],
                "use_cpu": True,
                "disable_tqdm": True,
            },
        ),
        optim=OptimSpec(skip_zero_advantage_steps=True),
    )
    run = build_run(
        exp,
        model=build_tiny_llama(len(tokenizer), seed=0),  # every arm and seed starts from the same weights
        processing_class=tokenizer,
        train_dataset=data[0],
        eval_dataset=data[1],
        reward_funcs=[correct, short],
        reward_transforms=[AnchorGate("correct")],
        advantage_shapers=[shaper(k=2) for shaper in shapers],
    )
    track_compute(run, budget=budget, evals_per_budget=2)
    return run.trainer, run.train(overwrite=True)


@torch.no_grad()
def item_scores(model: Any, items: list[LeakItem], seed: int, samples: int = 8) -> list[float]:
    """Pass rate per item over ``samples`` completions; repeats of one item are averaged, never pooled."""
    tokenizer = build_char_tokenizer()
    model.eval()
    torch.manual_seed(10_000 + seed)
    batch = tokenizer([i.prompt for i in items], return_tensors="pt", padding=True)
    out = model.generate(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        do_sample=True,
        top_k=0,
        max_new_tokens=8,
        num_return_sequences=samples,
    )
    texts = tokenizer.batch_decode(out[:, batch["input_ids"].shape[1] :], skip_special_tokens=True)
    hits = [is_correct(t, items[i // samples].answer) for i, t in enumerate(texts)]
    return np.reshape(hits, (len(items), samples)).mean(axis=1).tolist()


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-dir", default="runs/frontier_comparison_tiny")
    p.add_argument("--seeds", type=int, default=3, help="training seeds per arm (5 or more for a real study)")
    p.add_argument("--budget", type=int, default=12_000, help="generated tokens per run")
    p.add_argument("--margin", type=float, default=0.05, help="equivalence margin, fixed before training")
    p.add_argument("--max-steps", type=int, default=None, help="CI shorthand: 2 seeds and a tiny budget")
    args = p.parse_args(argv)
    if args.max_steps is not None:
        args.seeds, args.budget = 2, 100 * args.max_steps
    if args.budget <= 0:
        p.error("the token budget must be positive")
    if not (math.isfinite(args.margin) and args.margin > 0):
        p.error("--margin must be positive and finite")
    if args.seeds < 2:
        p.error("one seed cannot support a claim about a method; use --seeds 2 or more")
    return args


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    out = Path(args.output_dir)
    (out / "comparison.json").unlink(missing_ok=True)  # never leave an old report next to new outcomes
    family = PrimaryFamily((PRIMARY,))
    splits = problem_splits({"train": 200, "monitor": 8, "test": 100}, seed=1)
    train_items, eval_items = splits["train"], splits["test"]

    leaks = audit_dataset(train_items, eval_items, n_permutations=199)
    base = TRLRule(loss_type="dr_grpo", scale_rewards="none")
    rules: dict[str, Any] = {"grpo": base, "max_at_2": ShaperRule([MaxAtKShaper(k=2)], base)}
    # The audit takes one binary reward; behind AnchorGate the brevity term only separates correct answers.
    objectives = {name: audit_rule(rule, num_generations=GROUP) for name, rule in rules.items()}

    data = as_dataset(train_items), as_dataset(splits["monitor"])
    records: dict[str, list[dict]] = {}
    outcomes: dict[str, ItemOutcomes] = {}
    seeds = tuple(range(args.seeds))
    for arm in ARMS:
        scores = []
        records[arm] = []
        for seed in seeds:
            trainer, record = train_arm(arm, seed, out, data, args.budget)
            records[arm].append(record)
            scores.append(item_scores(trainer.model, eval_items, seed))
        # With several question templates, pass cluster_ids=skeleton_ids(prompts): variants are not independent.
        outcomes[arm] = ItemOutcomes(arm, seeds, tuple(i.id for i in eval_items), np.array(scores))
        outcomes[arm].save_jsonl(out / f"{arm}.jsonl")

    start = build_tiny_llama(len(build_char_tokenizer()), seed=0)
    untrained = np.mean([item_scores(start, eval_items, seed) for seed in seeds])
    result = crossed_paired_test(outcomes["max_at_2"], outcomes["grpo"])
    decision = family.decide({PRIMARY: result.crossed.p_value})[PRIMARY]
    report = {
        "leaking_cues": list(leaks.flagged),
        "test_prompts_seen_in_training": leaks.templates.exact_text_share,
        "leak_statement": leaks.statement,
        "implied_weight_at_pass_rate_0.1_0.5_0.9": {
            name: audit.weight([0.1, 0.5, 0.9]).tolist() for name, audit in objectives.items()
        },
        "monitor_at_budget": evaluations_at_budget(records, args.budget, METRIC),
        "controls": control_checklist(
            records,
            args.budget,
            METRIC,
            treatment="max_at_2",
            baseline="grpo",
            controls={"retuned_learning_rate": "grpo_lr2x"},
        ),
        "mean_score": {
            "untrained": float(untrained),
            **{arm: float(o.scores.mean()) for arm, o in outcomes.items()},
        },
        "primary": {
            "contrast": PRIMARY,
            **result.to_dict(),
            "reject": decision.reject,
            "equivalence": tost(result.crossed, margin=args.margin).verdict,
        },
    }
    (out / "comparison.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))
    return report


if __name__ == "__main__":
    main()
