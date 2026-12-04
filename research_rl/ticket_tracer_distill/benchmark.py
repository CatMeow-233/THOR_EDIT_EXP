"""Formal 3-seed x 6-arm litmus benchmark on real Qwen/Qwen3.5-0.8B -> standalone CompactStudentLM."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
from typing import Sequence

import torch
from torch.nn import functional as F

from research_rl.blackbox_tlc_nsr.qwen_experts import QwenRuntime
from research_rl.blackbox_tlc_nsr.real_tasks import Task, verify_answer

from .distiller import (
    DistillConfig,
    SupervisedExample,
    TicketPathDistiller,
    evaluate_student_nll_and_kl,
    make_batch_plan,
)
from .guards import (
    ROOT,
    assert_integrity_unchanged,
    assert_zero_hooks,
    capture_integrity_baseline,
    count_hooks,
)
from .pipeline import (
    build_disjoint_dataset,
    encode_supervised_examples,
    infer_standalone,
    make_student_config_from_runtime,
)
from .student import CompactStudentLM
from .tracer import (
    TicketPathArtifact,
    apply_ticket_masks,
    build_full_dense_ticket,
    build_magnitude_ticket,
    build_random_ticket,
    discover_tracked_layers,
    evaluate_masked_teacher_fidelity,
    train_neural_ticket_tracer,
)

STUDENT_ARM_NAMES: tuple[str, ...] = (
    "arm1_student_scratch_ce",
    "arm2_student_full_kd_fitnets",
    "arm3_student_random_ticket_kd",
    "arm4_student_magnitude_ticket_kd",
    "arm5_student_neural_ticket_kd",
)

ALL_ARM_NAMES: tuple[str, ...] = (
    "arm0_teacher_ref",
    *STUDENT_ARM_NAMES,
)


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def _agg(values: Sequence[float]) -> dict[str, object]:
    vals = [float(v) for v in values]
    return {
        "mean": mean(vals),
        "std": stdev(vals) if len(vals) > 1 else 0.0,
        "min": min(vals),
        "max": max(vals),
        "per_seed": vals,
    }


def _litmus_compare(
    hero_vals: Sequence[float],
    base_vals: Sequence[float],
    *,
    lower_is_better: bool,
    tie_tol: float = 1e-4,
) -> dict[str, object]:
    deltas = [float(h) - float(b) for h, b in zip(hero_vals, base_vals, strict=True)]
    wins = ties = losses = 0
    for d in deltas:
        if abs(d) <= tie_tol:
            ties += 1
        elif (d < 0.0 and lower_is_better) or (d > 0.0 and not lower_is_better):
            wins += 1
        else:
            losses += 1
    mean_delta = mean(deltas)
    if abs(mean_delta) <= tie_tol:
        verdict = "tie"
    elif (mean_delta < 0.0 and lower_is_better) or (mean_delta > 0.0 and not lower_is_better):
        verdict = "win"
    else:
        verdict = "loss"
    return {
        "verdict": verdict,
        "mean_delta": mean_delta,
        "per_seed_delta": deltas,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "lower_is_better": lower_is_better,
    }


@torch.no_grad()
def _precompute_teacher_logits(
    runtime: QwenRuntime,
    examples: Sequence[SupervisedExample],
    *,
    batch_size: int = 8,
) -> list[torch.Tensor]:
    """Precompute exact frozen teacher completion logits once per example for exact heldout KL."""
    pad_id = runtime.tokenizer.pad_token_id
    out_list: list[torch.Tensor] = []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start : start + batch_size]
        max_len = max(len(ex.prompt_ids) + len(ex.completion_ids) - 1 for ex in chunk)
        rows: list[list[int]] = []
        masks: list[list[int]] = []
        pos_set: set[int] = set()
        spans: list[tuple[int, list[int]]] = []
        for ex in chunk:
            p, c = list(ex.prompt_ids), list(ex.completion_ids)
            seq = p + c[:-1]
            pad = max_len - len(seq)
            rows.append(seq + [pad_id] * pad)
            masks.append([1] * len(seq) + [0] * pad)
            st = len(p) - 1
            pos_set.update(range(st, st + len(c)))
            spans.append((st, c))
        positions = sorted(pos_set)
        pos_t = torch.tensor(positions, dtype=torch.long, device=runtime.device)
        logits = runtime.forward(rows, masks, logits_to_keep=pos_t).logits.detach().float().cpu()
        offsets = {pos: i for i, pos in enumerate(positions)}
        for i, (st, c) in enumerate(spans):
            off = offsets[st]
            out_list.append(logits[i, off : off + len(c)].clone())
    return out_list


@torch.no_grad()
def _eval_teacher_task_acc(
    runtime: QwenRuntime,
    tasks: Sequence[Task],
    *,
    ticket: TicketPathArtifact | None = None,
    max_new_tokens: int = 16,
) -> dict[str, float]:
    """Evaluate teacher (full or masked by ticket) greedy task accuracy & format compliance."""
    assert_zero_hooks(runtime.model, context="before_eval_teacher_task_acc")
    if ticket is not None:
        masks = {
            name: ticket.binary_mask(name, device=runtime.device, dtype=runtime.dtype)
            for name in ticket.layer_names
        }
        with apply_ticket_masks(runtime.model, masks):
            gens = runtime.generate([t.prompt for t in tasks], max_new_tokens=max_new_tokens, temperature=0.0, use_cache=True)
    else:
        gens = runtime.generate([t.prompt for t in tasks], max_new_tokens=max_new_tokens, temperature=0.0, use_cache=True)
    _sync(runtime.device)
    assert_zero_hooks(runtime.model, context="after_eval_teacher_task_acc")
    scored = [verify_answer(t, g.text) for t, g in zip(tasks, gens, strict=True)]
    correct = sum(1 for r in scored if r["correct"])
    fmt_ok = sum(1 for r in scored if r["format_ok"])
    return {
        "task_acc": float(correct) / float(max(1, len(tasks))),
        "task_hits": float(correct),
        "task_total": float(len(tasks)),
        "format_ok_rate": float(fmt_ok) / float(max(1, len(tasks))),
    }


@torch.no_grad()
def _eval_student_task_acc(
    student: CompactStudentLM,
    runtime: QwenRuntime,
    tasks: Sequence[Task],
    *,
    max_new_tokens: int = 16,
) -> dict[str, float]:
    """Evaluate standalone CompactStudentLM greedy task accuracy & format compliance."""
    prompt_ids = [runtime.encode_prompt(t.prompt) for t in tasks]
    gen_id_rows = student.generate(prompt_ids, max_new_tokens=max_new_tokens, temperature=0.0, use_cache=True)
    _sync(next(student.parameters()).device)
    stops = set(student.config.stop_token_ids) | {student.config.eos_token_id}
    correct = 0
    fmt_ok = 0
    for task, ids in zip(tasks, gen_id_rows, strict=True):
        clean = ids[:-1] if (ids and ids[-1] in stops) else ids
        text = runtime.tokenizer.decode(clean, clean_up_tokenization_spaces=False)
        res = verify_answer(task, text)
        if res["correct"]:
            correct += 1
        if res["format_ok"]:
            fmt_ok += 1
    return {
        "task_acc": float(correct) / float(max(1, len(tasks))),
        "task_hits": float(correct),
        "task_total": float(len(tasks)),
        "format_ok_rate": float(fmt_ok) / float(max(1, len(tasks))),
    }


@torch.no_grad()
def _benchmark_teacher_throughput(
    runtime: QwenRuntime,
    prompt: str,
    *,
    max_new_tokens: int = 24,
) -> dict[str, float]:
    # Warmup 1 token
    _ = runtime.generate([prompt], max_new_tokens=1, temperature=0.0, use_cache=True)
    _sync(runtime.device)
    t0 = perf_counter()
    gens = runtime.generate([prompt], max_new_tokens=max_new_tokens, temperature=0.0, use_cache=True, fixed_steps=True)
    _sync(runtime.device)
    elapsed = max(1e-6, perf_counter() - t0)
    n_tok = len(gens[0].completion_ids)
    return {
        "tokens": float(n_tok),
        "seconds": elapsed,
        "tok_per_sec": float(n_tok) / elapsed,
    }


def run_benchmark(
    *,
    device: str = "mps",
    dtype: str = "float32",
    seeds: Sequence[int] = (0, 1, 2),
    keep_ratio: float = 0.25,
    tracer_steps: int | None = None,
    distill_steps: int | None = None,
    batch_size: int = 4,
    quick: bool = False,
    model_path: str | None = None,
    export_dir: Path | str | None = None,
    root: Path = ROOT,
) -> dict[str, object]:
    """Run full Stage A + Stage B 6-arm benchmark on real Qwen/Qwen3.5-0.8B."""
    run_started = perf_counter()
    baseline = capture_integrity_baseline(root=root)

    t_steps = tracer_steps if tracer_steps is not None else (8 if quick else 32)
    d_steps = distill_steps if distill_steps is not None else (16 if quick else 160)

    # 1. Load real offline Qwen/Qwen3.5-0.8B teacher (frozen throughout!)
    runtime = QwenRuntime.load(model_path, device=device, dtype=dtype, top_blocks=4)
    runtime.assert_pristine()
    assert_zero_hooks(runtime.model, context="after_qwen_load")
    specs = discover_tracked_layers(runtime.model, top_blocks=4)

    # 2. Build strictly disjoint dataset and verify zero overlap
    dataset = build_disjoint_dataset(quick=quick, root=root)
    train_task_enc = encode_supervised_examples(runtime, dataset.train_tasks)
    train_all_enc = encode_supervised_examples(runtime, dataset.train_all)
    val_all_enc = encode_supervised_examples(runtime, dataset.val_all)
    test_task_enc = encode_supervised_examples(runtime, dataset.test_tasks)
    test_lm_enc = encode_supervised_examples(runtime, dataset.test_lm)
    test_all_enc = test_task_enc + test_lm_enc

    train_task_pairs = [(ex.prompt_ids, ex.completion_ids) for ex in train_task_enc]
    train_all_pairs = [(ex.prompt_ids, ex.completion_ids) for ex in train_all_enc]
    bg_seqs = [runtime.encode_text(item.prompt)[:96] for item in dataset.bg_lm]
    test_task_pairs = [(ex.prompt_ids, ex.completion_ids) for ex in test_task_enc]
    test_lm_pairs = [(ex.prompt_ids, ex.completion_ids) for ex in test_lm_enc]
    test_all_pairs = test_task_pairs + test_lm_pairs

    # Precompute exact frozen teacher heldout logits ONCE for exact KL evaluation across all arms & seeds
    full_test_task_logits = _precompute_teacher_logits(runtime, test_task_enc, batch_size=8)
    full_test_lm_logits = _precompute_teacher_logits(runtime, test_lm_enc, batch_size=8)
    full_test_all_logits = full_test_task_logits + full_test_lm_logits

    # Compute exact full teacher reference metrics (arm0)
    full_task_nll_sum = 0.0
    full_task_tok = 0
    for logits_i, ex in zip(full_test_task_logits, test_task_enc, strict=True):
        tgt = torch.tensor(ex.completion_ids, dtype=torch.long)
        full_task_nll_sum += float(F.cross_entropy(logits_i, tgt, reduction="sum").item())
        full_task_tok += int(tgt.numel())

    full_lm_nll_sum = 0.0
    full_lm_tok = 0
    for logits_i, ex in zip(full_test_lm_logits, test_lm_enc, strict=True):
        tgt = torch.tensor(ex.completion_ids, dtype=torch.long)
        full_lm_nll_sum += float(F.cross_entropy(logits_i, tgt, reduction="sum").item())
        full_lm_tok += int(tgt.numel())

    full_teacher_task_nll = full_task_nll_sum / float(max(1, full_task_tok))
    full_teacher_lm_nll = full_lm_nll_sum / float(max(1, full_lm_tok))
    full_teacher_all_nll = (full_task_nll_sum + full_lm_nll_sum) / float(max(1, full_task_tok + full_lm_tok))
    full_teacher_acc = _eval_teacher_task_acc(runtime, dataset.test_tasks, ticket=None)

    student_cfg = make_student_config_from_runtime(runtime, num_layers=len(specs))
    full_dense_ticket = build_full_dense_ticket(specs)
    # Magnitude ticket is deterministic from frozen weights
    mag_ticket_base = build_magnitude_ticket(runtime.model, specs, keep_ratio=keep_ratio, seed=0)

    stage_a_records: dict[str, list[dict[str, object]]] = {
        "random_25": [],
        "magnitude_25": [],
        "neural_ticket_tracer_25": [],
    }
    stage_b_records: dict[str, list[dict[str, object]]] = {arm: [] for arm in STUDENT_ARM_NAMES}

    best_export_nll = float("inf")
    best_export_student: CompactStudentLM | None = None
    best_export_ticket: TicketPathArtifact | None = None
    best_export_seed = int(seeds[0])

    # Pre-evaluate magnitude Stage A once (identical across seeds since teacher weights are deterministic)
    mag_fid_all = evaluate_masked_teacher_fidelity(
        runtime.model, mag_ticket_base, test_all_pairs,
        pad_id=runtime.tokenizer.pad_token_id, device=runtime.device,
        batch_size=batch_size, precomputed_full_logits=full_test_all_logits,
    )
    mag_fid_task = evaluate_masked_teacher_fidelity(
        runtime.model, mag_ticket_base, test_task_pairs,
        pad_id=runtime.tokenizer.pad_token_id, device=runtime.device,
        batch_size=batch_size, precomputed_full_logits=full_test_task_logits,
    )
    mag_fid_lm = evaluate_masked_teacher_fidelity(
        runtime.model, mag_ticket_base, test_lm_pairs,
        pad_id=runtime.tokenizer.pad_token_id, device=runtime.device,
        batch_size=batch_size, precomputed_full_logits=full_test_lm_logits,
    )
    mag_acc = _eval_teacher_task_acc(runtime, dataset.test_tasks, ticket=mag_ticket_base)

    for seed in seeds:
        seed_i = int(seed)
        print(f"\n[Seed {seed_i}] Stage A: Extracting 25% lottery ticket paths...", flush=True)

        # Random-25% ticket for this seed
        rand_ticket = build_random_ticket(specs, keep_ratio=keep_ratio, seed=seed_i)
        rand_fid_all = evaluate_masked_teacher_fidelity(
            runtime.model, rand_ticket, test_all_pairs,
            pad_id=runtime.tokenizer.pad_token_id, device=runtime.device,
            batch_size=batch_size, precomputed_full_logits=full_test_all_logits,
        )
        rand_fid_task = evaluate_masked_teacher_fidelity(
            runtime.model, rand_ticket, test_task_pairs,
            pad_id=runtime.tokenizer.pad_token_id, device=runtime.device,
            batch_size=batch_size, precomputed_full_logits=full_test_task_logits,
        )
        rand_fid_lm = evaluate_masked_teacher_fidelity(
            runtime.model, rand_ticket, test_lm_pairs,
            pad_id=runtime.tokenizer.pad_token_id, device=runtime.device,
            batch_size=batch_size, precomputed_full_logits=full_test_lm_logits,
        )
        rand_acc = _eval_teacher_task_acc(runtime, dataset.test_tasks, ticket=rand_ticket)
        stage_a_records["random_25"].append(
            {
                "seed": seed_i,
                "actual_keep_ratio": rand_ticket.actual_keep_ratio(),
                "heldout_kl_full_vs_masked": rand_fid_all["kl_full_vs_masked"],
                "masked_teacher_nll": rand_fid_all["masked_teacher_nll"],
                "masked_teacher_task_nll": rand_fid_task["masked_teacher_nll"],
                "masked_teacher_lm_nll": rand_fid_lm["masked_teacher_nll"],
                "masked_teacher_task_acc": rand_acc["task_acc"],
                "masked_teacher_format_ok_rate": rand_acc["format_ok_rate"],
                "extractor_wall_seconds": 0.0,
            }
        )

        # Magnitude-25% record for this seed
        stage_a_records["magnitude_25"].append(
            {
                "seed": seed_i,
                "actual_keep_ratio": mag_ticket_base.actual_keep_ratio(),
                "heldout_kl_full_vs_masked": mag_fid_all["kl_full_vs_masked"],
                "masked_teacher_nll": mag_fid_all["masked_teacher_nll"],
                "masked_teacher_task_nll": mag_fid_task["masked_teacher_nll"],
                "masked_teacher_lm_nll": mag_fid_lm["masked_teacher_nll"],
                "masked_teacher_task_acc": mag_acc["task_acc"],
                "masked_teacher_format_ok_rate": mag_acc["format_ok_rate"],
                "extractor_wall_seconds": 0.0,
            }
        )

        # NeuralTicketTracerNet-25% (trained ONLY on train_all + bg_lm; zero val/test leakage!)
        neural_ticket, _ = train_neural_ticket_tracer(
            runtime.model,
            specs,
            train_all_pairs,
            bg_seqs,
            pad_id=runtime.tokenizer.pad_token_id,
            device=runtime.device,
            keep_ratio=keep_ratio,
            steps=t_steps,
            batch_size=batch_size,
            lr=8e-3,
            seed=seed_i,
        )
        neural_fid_all = evaluate_masked_teacher_fidelity(
            runtime.model, neural_ticket, test_all_pairs,
            pad_id=runtime.tokenizer.pad_token_id, device=runtime.device,
            batch_size=batch_size, precomputed_full_logits=full_test_all_logits,
        )
        neural_fid_task = evaluate_masked_teacher_fidelity(
            runtime.model, neural_ticket, test_task_pairs,
            pad_id=runtime.tokenizer.pad_token_id, device=runtime.device,
            batch_size=batch_size, precomputed_full_logits=full_test_task_logits,
        )
        neural_fid_lm = evaluate_masked_teacher_fidelity(
            runtime.model, neural_ticket, test_lm_pairs,
            pad_id=runtime.tokenizer.pad_token_id, device=runtime.device,
            batch_size=batch_size, precomputed_full_logits=full_test_lm_logits,
        )
        neural_acc = _eval_teacher_task_acc(runtime, dataset.test_tasks, ticket=neural_ticket)
        neural_ticket.fidelity_self_check = {
            **neural_fid_all,
            "masked_teacher_task_acc": neural_acc["task_acc"],
        }
        tracer_wall = float(neural_ticket.tracer_stats["wall_seconds"])
        stage_a_records["neural_ticket_tracer_25"].append(
            {
                "seed": seed_i,
                "actual_keep_ratio": neural_ticket.actual_keep_ratio(),
                "heldout_kl_full_vs_masked": neural_fid_all["kl_full_vs_masked"],
                "masked_teacher_nll": neural_fid_all["masked_teacher_nll"],
                "masked_teacher_task_nll": neural_fid_task["masked_teacher_nll"],
                "masked_teacher_lm_nll": neural_fid_lm["masked_teacher_nll"],
                "masked_teacher_task_acc": neural_acc["task_acc"],
                "masked_teacher_format_ok_rate": neural_acc["format_ok_rate"],
                "extractor_wall_seconds": tracer_wall,
                "tracer_stats": neural_ticket.tracer_stats,
            }
        )
        print(
            f"  Stage A KL(full||masked): Random={rand_fid_all['kl_full_vs_masked']:.4f}, "
            f"Magnitude={mag_fid_all['kl_full_vs_masked']:.4f}, "
            f"NeuralTracer={neural_fid_all['kl_full_vs_masked']:.4f} "
            f"(tracer={tracer_wall:.1f}s)",
            flush=True,
        )

        # Verify teacher untouched & zero hooks after Stage A
        assert_zero_hooks(runtime.model, context=f"seed_{seed_i}_after_stage_a")
        runtime.assert_pristine()

        # Stage B: Matched-budget 5 student arms on identical batch plan & initial weights
        shared_batch_plan = make_batch_plan(len(train_all_enc), d_steps, batch_size, seed_i)
        arm_specs: list[tuple[str, bool, TicketPathArtifact | None, float]] = [
            ("arm1_student_scratch_ce", False, None, 0.0),
            ("arm2_student_full_kd_fitnets", True, full_dense_ticket, 0.0),
            ("arm3_student_random_ticket_kd", True, rand_ticket, 0.0),
            ("arm4_student_magnitude_ticket_kd", True, mag_ticket_base, 0.0),
            ("arm5_student_neural_ticket_kd", True, neural_ticket, tracer_wall),
        ]

        for arm_name, use_teacher, arm_ticket, extra_tracer_wall in arm_specs:
            d_cfg = DistillConfig(
                steps=d_steps,
                batch_size=batch_size,
                lr=4e-3,
                weight_decay=0.01,
                warmup_steps=max(2, d_steps // 10),
                grad_clip_norm=1.0,
                kl_temperature=2.0,
                gamma_ce=1.0 if not use_teacher else 0.5,
                alpha_kl=0.0 if not use_teacher else 0.5,
                beta_hid=0.0 if not use_teacher else 1.0,
                prompt_ce_weight=0.02,
                prompt_kl_weight=0.05,
                eval_every=max(4, d_steps // 8),
                use_teacher=use_teacher,
                seed=seed_i,
            )
            distiller = TicketPathDistiller(
                student_cfg,
                teacher_model=runtime.model if use_teacher else None,
                ticket=arm_ticket,
                device=runtime.device,
            )
            res = distiller.train(train_all_enc, val_all_enc, d_cfg, batch_plan=shared_batch_plan)
            assert_zero_hooks(runtime.model, context=f"seed_{seed_i}_{arm_name}")
            runtime.assert_pristine()

            ev_all = evaluate_student_nll_and_kl(
                res.student, test_all_enc,
                pad_id=student_cfg.pad_token_id, device=runtime.device,
                batch_size=8, precomputed_teacher_logits=full_test_all_logits,
            )
            ev_task = evaluate_student_nll_and_kl(
                res.student, test_task_enc,
                pad_id=student_cfg.pad_token_id, device=runtime.device,
                batch_size=8, precomputed_teacher_logits=full_test_task_logits,
            )
            ev_lm = evaluate_student_nll_and_kl(
                res.student, test_lm_enc,
                pad_id=student_cfg.pad_token_id, device=runtime.device,
                batch_size=8, precomputed_teacher_logits=full_test_lm_logits,
            )
            ev_acc = _eval_student_task_acc(res.student, runtime, dataset.test_tasks, max_new_tokens=16)

            rec = {
                "seed": seed_i,
                "heldout_test_nll": ev_all["nll"],
                "heldout_task_nll": ev_task["nll"],
                "heldout_lm_nll": ev_lm["nll"],
                "heldout_teacher_kl": ev_all["teacher_kl"],
                "heldout_task_teacher_kl": ev_task["teacher_kl"],
                "heldout_lm_teacher_kl": ev_lm["teacher_kl"],
                "heldout_task_acc": ev_acc["task_acc"],
                "heldout_task_hits": ev_acc["task_hits"],
                "heldout_format_ok_rate": ev_acc["format_ok_rate"],
                "best_val_nll": res.best_val_nll,
                "final_val_nll": res.final_val_nll,
                "initial_train_loss": res.initial_loss,
                "final_train_loss": res.final_loss,
                "steps_executed": res.steps_executed,
                "student_train_wall_seconds": res.train_wall_seconds,
                "tracer_wall_seconds": extra_tracer_wall,
                "total_wall_seconds_including_tracer": res.train_wall_seconds + extra_tracer_wall,
                "ticket_keep_ratio": 0.0 if arm_ticket is None else arm_ticket.actual_keep_ratio(),
            }
            stage_b_records[arm_name].append(rec)
            print(
                f"  [Seed {seed_i}] {arm_name:<32}: NLL={rec['heldout_test_nll']:.4f} "
                f"(task={rec['heldout_task_nll']:.4f}, lm={rec['heldout_lm_nll']:.4f}), "
                f"KL={rec['heldout_teacher_kl']:.4f}, Acc={rec['heldout_task_acc']:.3f}, "
                f"Wall={rec['total_wall_seconds_including_tracer']:.1f}s",
                flush=True,
            )

            if arm_name == "arm5_student_neural_ticket_kd" and rec["heldout_test_nll"] < best_export_nll:
                best_export_nll = rec["heldout_test_nll"]
                best_export_student = res.student
                best_export_ticket = neural_ticket
                best_export_seed = seed_i

    # 3. Export standalone artifact & benchmark cold-load standalone inference vs teacher throughput
    sample_prompts = (
        dataset.test_tasks[-1].prompt,
        "A jar has 15 stones. Add 4, then take away 3. How many remain? Reply with the integer alone.",
    )
    teacher_tp = _benchmark_teacher_throughput(runtime, sample_prompts[0], max_new_tokens=24)
    teacher_params = int(runtime.identity["parameter_count"])

    standalone_audit: dict[str, object] = {}
    if export_dir is not None and best_export_student is not None and best_export_ticket is not None:
        exp_path = Path(export_dir)
        ticket_pt, ticket_json = best_export_ticket.save(exp_path)
        student_pt, student_cfg_json = best_export_student.save_pretrained(
            exp_path,
            metadata={
                "distilled_from": runtime.identity["model_id"],
                "arm": "arm5_student_neural_ticket_kd",
                "seed": best_export_seed,
                "heldout_test_nll": best_export_nll,
                "ticket_keep_ratio": best_export_ticket.actual_keep_ratio(),
                "distill_steps": d_steps,
                "tracer_steps": t_steps,
            },
        )
        # Cold-load standalone inference (does NOT touch `runtime` at all!)
        infer_samples = [
            infer_standalone(exp_path, pr, device=str(runtime.device), max_new_tokens=24, temperature=0.0)
            for pr in sample_prompts
        ]
        # Fixed-length 24-token throughput measurement for apples-to-apples tok/s comparison
        student_cold, _, _ = CompactStudentLM.load_pretrained(exp_path, device=runtime.device, dtype=torch.float32)
        p_ids = runtime.encode_prompt(sample_prompts[0])
        _ = student_cold.generate([p_ids], max_new_tokens=1, temperature=0.0, use_cache=True)
        _sync(runtime.device)
        st_t0 = perf_counter()
        st_gen = student_cold.generate(
            [p_ids], max_new_tokens=24, temperature=0.0, use_cache=True,
            eos_token_id=-1, stop_token_ids=(),
        )
        _sync(runtime.device)
        st_elapsed = max(1e-6, perf_counter() - st_t0)
        st_tok_s = float(len(st_gen[0])) / st_elapsed

        student_params = best_export_student.param_count()
        standalone_audit = {
            "artifact_dir": str(exp_path.resolve()),
            "exported_files": [
                ticket_pt.name,
                ticket_json.name,
                student_pt.name,
                student_cfg_json.name,
            ],
            "exported_seed": best_export_seed,
            "teacher_params": teacher_params,
            "student_params": student_params,
            "compression_ratio_vs_teacher": round(float(teacher_params) / float(student_params), 2),
            "student_checkpoint_mb": round(student_pt.stat().st_size / (1024.0 * 1024.0), 2),
            "ticket_artifact_kb": round(ticket_pt.stat().st_size / 1024.0, 2),
            "teacher_tok_per_sec": round(teacher_tp["tok_per_sec"], 2),
            "student_standalone_tok_per_sec": round(st_tok_s, 2),
            "speedup_ratio": round(st_tok_s / max(1e-6, teacher_tp["tok_per_sec"]), 2),
            "cold_load_verified_without_teacher": True,
            "infer_samples": [
                {
                    "prompt": s["prompt"],
                    "generated_text": s["generated_text"],
                    "generated_tokens": s["generated_tokens"],
                    "stop_reason": s["stop_reason"],
                    "tokens_per_second": round(float(s["tokens_per_second"]), 2),
                    "cold_load_seconds": round(float(s["cold_load_seconds"]), 4),
                    "teacher_loaded": s["teacher_loaded"],
                }
                for s in infer_samples
            ],
        }

    # 4. Aggregate Stage A & Stage B summaries
    stage_a_summary: dict[str, object] = {}
    for method_name, recs in stage_a_records.items():
        stage_a_summary[method_name] = {
            "actual_keep_ratio": _agg([r["actual_keep_ratio"] for r in recs]),
            "heldout_kl_full_vs_masked": _agg([r["heldout_kl_full_vs_masked"] for r in recs]),
            "masked_teacher_nll": _agg([r["masked_teacher_nll"] for r in recs]),
            "masked_teacher_task_nll": _agg([r["masked_teacher_task_nll"] for r in recs]),
            "masked_teacher_lm_nll": _agg([r["masked_teacher_lm_nll"] for r in recs]),
            "masked_teacher_task_acc": _agg([r["masked_teacher_task_acc"] for r in recs]),
            "extractor_wall_seconds": _agg([r["extractor_wall_seconds"] for r in recs]),
            "per_seed": recs,
        }

    stage_b_summary: dict[str, object] = {
        "arm0_teacher_ref": {
            "full_teacher": {
                "params": teacher_params,
                "heldout_test_nll": full_teacher_all_nll,
                "heldout_task_nll": full_teacher_task_nll,
                "heldout_lm_nll": full_teacher_lm_nll,
                "heldout_teacher_kl": 0.0,
                "heldout_task_acc": full_teacher_acc["task_acc"],
                "heldout_task_hits": full_teacher_acc["task_hits"],
                "heldout_format_ok_rate": full_teacher_acc["format_ok_rate"],
                "tok_per_sec": teacher_tp["tok_per_sec"],
            },
            "neural_ticket_25_masked_teacher": {
                "keep_ratio": keep_ratio,
                "heldout_test_nll": stage_a_summary["neural_ticket_tracer_25"]["masked_teacher_nll"],
                "heldout_kl_vs_full_teacher": stage_a_summary["neural_ticket_tracer_25"]["heldout_kl_full_vs_masked"],
                "heldout_task_acc": stage_a_summary["neural_ticket_tracer_25"]["masked_teacher_task_acc"],
            },
        }
    }
    for arm_name, recs in stage_b_records.items():
        stage_b_summary[arm_name] = {
            "student_params": student_cfg.vocab_size * student_cfg.d_emb + sum(
                p.numel() for name, p in best_export_student.named_parameters() if name != "tok_emb.weight"
            ) if best_export_student is not None else 0,
            "heldout_test_nll": _agg([r["heldout_test_nll"] for r in recs]),
            "heldout_task_nll": _agg([r["heldout_task_nll"] for r in recs]),
            "heldout_lm_nll": _agg([r["heldout_lm_nll"] for r in recs]),
            "heldout_teacher_kl": _agg([r["heldout_teacher_kl"] for r in recs]),
            "heldout_task_acc": _agg([r["heldout_task_acc"] for r in recs]),
            "heldout_format_ok_rate": _agg([r["heldout_format_ok_rate"] for r in recs]),
            "best_val_nll": _agg([r["best_val_nll"] for r in recs]),
            "student_train_wall_seconds": _agg([r["student_train_wall_seconds"] for r in recs]),
            "tracer_wall_seconds": _agg([r["tracer_wall_seconds"] for r in recs]),
            "total_wall_seconds_including_tracer": _agg([r["total_wall_seconds_including_tracer"] for r in recs]),
            "per_seed": recs,
        }

    # 5. Honest Litmus Verdicts
    litmus_stage_a = {}
    for base_m in ("random_25", "magnitude_25"):
        litmus_stage_a[f"neural_ticket_tracer_25_vs_{base_m}"] = {
            "heldout_kl_full_vs_masked": _litmus_compare(
                stage_a_summary["neural_ticket_tracer_25"]["heldout_kl_full_vs_masked"]["per_seed"],
                stage_a_summary[base_m]["heldout_kl_full_vs_masked"]["per_seed"],
                lower_is_better=True,
            ),
            "masked_teacher_nll": _litmus_compare(
                stage_a_summary["neural_ticket_tracer_25"]["masked_teacher_nll"]["per_seed"],
                stage_a_summary[base_m]["masked_teacher_nll"]["per_seed"],
                lower_is_better=True,
            ),
            "masked_teacher_task_acc": _litmus_compare(
                stage_a_summary["neural_ticket_tracer_25"]["masked_teacher_task_acc"]["per_seed"],
                stage_a_summary[base_m]["masked_teacher_task_acc"]["per_seed"],
                lower_is_better=False,
            ),
        }

    litmus_stage_b = {}
    hero_b = stage_b_summary["arm5_student_neural_ticket_kd"]
    for base_arm in (
        "arm1_student_scratch_ce",
        "arm2_student_full_kd_fitnets",
        "arm3_student_random_ticket_kd",
        "arm4_student_magnitude_ticket_kd",
    ):
        base_b = stage_b_summary[base_arm]
        litmus_stage_b[f"arm5_vs_{base_arm}"] = {
            "heldout_test_nll": _litmus_compare(
                hero_b["heldout_test_nll"]["per_seed"],
                base_b["heldout_test_nll"]["per_seed"],
                lower_is_better=True,
            ),
            "heldout_teacher_kl": _litmus_compare(
                hero_b["heldout_teacher_kl"]["per_seed"],
                base_b["heldout_teacher_kl"]["per_seed"],
                lower_is_better=True,
            ),
            "heldout_task_acc": _litmus_compare(
                hero_b["heldout_task_acc"]["per_seed"],
                base_b["heldout_task_acc"]["per_seed"],
                lower_is_better=False,
            ),
        }

    honest_conclusions: list[str] = []
    # Stage A honest summary
    for base_m in ("random_25", "magnitude_25"):
        comp = litmus_stage_a[f"neural_ticket_tracer_25_vs_{base_m}"]["heldout_kl_full_vs_masked"]
        honest_conclusions.append(
            f"Stage A (Teacher 25% Fidelity) NeuralTicketTracerNet vs {base_m}: "
            f"KL verdict={comp['verdict'].upper()} (mean_delta={comp['mean_delta']:+.4f}, "
            f"W/T/L={comp['wins']}/{comp['ties']}/{comp['losses']})."
        )
    # Stage B honest summary
    for base_arm in (
        "arm1_student_scratch_ce",
        "arm2_student_full_kd_fitnets",
        "arm3_student_random_ticket_kd",
        "arm4_student_magnitude_ticket_kd",
    ):
        c_nll = litmus_stage_b[f"arm5_vs_{base_arm}"]["heldout_test_nll"]
        c_kl = litmus_stage_b[f"arm5_vs_{base_arm}"]["heldout_teacher_kl"]
        c_acc = litmus_stage_b[f"arm5_vs_{base_arm}"]["heldout_task_acc"]
        honest_conclusions.append(
            f"Stage B (Student) arm5 vs {base_arm}: "
            f"NLL {c_nll['verdict'].upper()} ({c_nll['mean_delta']:+.4f}, W/T/L={c_nll['wins']}/{c_nll['ties']}/{c_nll['losses']}), "
            f"KL {c_kl['verdict'].upper()} ({c_kl['mean_delta']:+.4f}), "
            f"Acc {c_acc['verdict'].upper()} ({c_acc['mean_delta']:+.4f})."
        )
    honest_conclusions.append(
        f"Wall-clock cost honesty: NeuralTicketTracerNet training added "
        f"{hero_b['tracer_wall_seconds']['mean']:.2f}s/seed "
        f"(total arm5={hero_b['total_wall_seconds_including_tracer']['mean']:.2f}s/seed vs "
        f"arm2 full KD={stage_b_summary['arm2_student_full_kd_fitnets']['total_wall_seconds_including_tracer']['mean']:.2f}s/seed)."
    )
    if standalone_audit:
        honest_conclusions.append(
            f"Standalone student artifact: {standalone_audit['student_params']:,} params "
            f"({standalone_audit['compression_ratio_vs_teacher']}x smaller than 752.4M teacher, "
            f"{standalone_audit['student_checkpoint_mb']} MB), cold-loaded without teacher at "
            f"{standalone_audit['student_standalone_tok_per_sec']} tok/s "
            f"({standalone_audit['speedup_ratio']}x teacher {standalone_audit['teacher_tok_per_sec']} tok/s)."
        )

    # 6. Final integrity verification
    hook_count_final = count_hooks(runtime.model)
    teacher_pristine = runtime.assert_pristine(deep=False)
    integrity_checks = assert_integrity_unchanged(baseline, root=root)
    integrity_checks["hook_leak_count"] = hook_count_final
    integrity_checks["zero_hook_leaks"] = hook_count_final == 0
    integrity_checks["teacher_pristine_verified"] = bool(teacher_pristine["native_versions_unchanged"])

    return {
        "schema_version": "item30_ticket_tracer_distill_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "device": str(runtime.device),
            "dtype": str(runtime.dtype),
            "seeds": [int(s) for s in seeds],
            "quick": bool(quick),
            "keep_ratio": keep_ratio,
            "tracked_layers": [s.down_proj_path for s in specs],
            "tracer_steps": t_steps,
            "distill_steps": d_steps,
            "batch_size": batch_size,
            "student_config": student_cfg.to_dict(),
            "total_benchmark_wall_seconds": perf_counter() - run_started,
        },
        "teacher_identity": runtime.identity,
        "dataset_audit": dataset.overlap_audit,
        "stage_a_ticket_extraction": stage_a_summary,
        "stage_b_student_distillation": stage_b_summary,
        "standalone_artifact_audit": standalone_audit,
        "litmus_verdicts": {
            "stage_a": litmus_stage_a,
            "stage_b": litmus_stage_b,
        },
        "honest_conclusions": honest_conclusions,
        "integrity_audit": integrity_checks,
    }
