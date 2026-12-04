#!/usr/bin/env python
"""Direct Preference Optimisation (offline preference optimisation, not RL) via the ``dpo`` adapter.

By default this writes a random tiny Llama + char tokenizer into the output dir and runs a few CPU
steps on in-memory arithmetic preference pairs (chosen = correct sum, rejected = off by one); this
is a smoke run and the numbers say nothing about real model quality. On a CUDA machine pass
``--model <hf id or path> --bf16`` (and optionally ``--dataset``) for real training through the same
adapter (NOT_TESTED: only CPU runs are exercised in CI). The reference model is a frozen copy of
the initial policy unless ``--ref-model`` is given. The experiment record is written to
``<output_dir>/<study_id>/<run_name>/record.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")

from datasets import Dataset, load_dataset

import research_rl.trainers.dpo_adapter  # noqa: F401  (registers "dpo")
from research_rl.core.checkpoint import CheckpointError
from research_rl.core.config import ExperimentConfig
from research_rl.models.tiny import save_tiny_model
from research_rl.trainers import build_run

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "dpo_tiny.yaml"
TINY = "research_rl:tiny"


def toy_dataset() -> Dataset:
    rows = [
        {"prompt": f"{a}+{b}=", "chosen": str(a + b), "rejected": str(a + b + 1)}
        for a in range(10)
        for b in range(10)
    ]
    return Dataset.from_list(rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_CONFIG), help="ExperimentConfig YAML/JSON")
    p.add_argument("--model", default=None, help="HF hub id or local path (default: offline tiny model)")
    p.add_argument(
        "--dataset",
        default=None,
        help="HF dataset with prompt/chosen/rejected columns, loaded with datasets.load_dataset (needs network or "
        "a local copy; not exercised in CI). Default: in-memory toy arithmetic.",
    )
    p.add_argument(
        "--ref-model", default=None, help="reference model id/path (default: frozen initial policy)"
    )
    p.add_argument("--output-dir", default=None, help="overrides config output_dir")
    p.add_argument("--max-steps", type=int, default=None, help="overrides trainer.args.max_steps")
    p.add_argument("--bf16", action="store_true", help="bf16 mixed precision (autocast; on CPU too)")
    # 修正：預設不存任何檔案，這兩個旗標讓訓練結果可以留下來／續訓
    p.add_argument("--save-steps", type=int, default=None, help="save a resumable checkpoint every N steps")
    p.add_argument(
        "--save-model", action="store_true", help="save the final model + tokenizer to <run_dir>/final_model"
    )
    again = p.add_mutually_exclusive_group()
    again.add_argument("--resume", action="store_true", help="continue from this run's newest checkpoint")
    again.add_argument(
        "--overwrite", action="store_true", help="start over; old checkpoints move to trainer/superseded-<n>/"
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    exp = ExperimentConfig.load(args.config)
    if args.output_dir is not None:
        exp.output_dir = args.output_dir
    if args.max_steps is not None:
        exp.trainer.args["max_steps"] = args.max_steps
    if args.bf16:
        exp.trainer.args["bf16"] = True
    if args.save_steps is not None:
        exp.trainer.args.update(save_strategy="steps", save_steps=args.save_steps)
    if args.model is not None:
        exp.model.name_or_path = args.model
    if exp.model.name_or_path == TINY:
        exp.model.name_or_path = str(save_tiny_model(Path(exp.output_dir) / "tiny_model", seed=exp.seed))
    if args.dataset is not None:
        dataset = load_dataset(args.dataset, split=exp.data.split)
        exp.data.name = args.dataset
    else:
        dataset = toy_dataset()

    run = build_run(exp, train_dataset=dataset, ref_model=args.ref_model)
    try:
        record = run.train(resume_from_checkpoint=args.resume or None, overwrite=args.overwrite)
    except CheckpointError:  # 修正：同目錄再跑一次時提示可用的旗標，錯誤仍照樣丟出
        hint = (
            "rerun with the original arguments, or start over with --overwrite"
            if args.resume
            else "add --resume to continue that run, --overwrite to start over, or use another --output-dir"
        )
        print(f"hint: {hint}", file=sys.stderr)
        raise
    if args.save_model:
        run.trainer.save_model(str(exp.run_dir / "final_model"))
    summary = {
        k: record[k] for k in ("study_id", "algorithm", "status", "steps", "training_tokens", "final_metrics")
    }
    print(json.dumps({"run_dir": str(exp.run_dir), **summary}, indent=2))
    return record


if __name__ == "__main__":
    main()
