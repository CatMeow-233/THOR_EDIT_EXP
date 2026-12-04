#!/usr/bin/env python3
"""Item #32 Overnight Scale-Up Runner: Real Qwen/Qwen3.5-0.8B 4-track deep benchmark with atomic per-track publish."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import sys
from time import perf_counter

# Enforce strict offline mode before importing transformers/huggingface_hub
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from research_rl.blackbox_tlc_nsr.qwen_experts import QwenRuntime
from research_rl.overnight_scaleup.datasets import build_track_c_dataset
from research_rl.overnight_scaleup.guards import (
    MODEL_LOCK,
    OFFICIAL_DIR,
    OFFICIAL_EXPORT_DIR,
    assert_integrity_unchanged,
    assert_zero_hooks,
    capture_integrity_baseline,
    file_lock,
    publish_overnight_json,
    sha256,
    validate_export_dir,
    validate_overnight_output,
)
from research_rl.overnight_scaleup.track_a_cosine_bo import run_track_a
from research_rl.overnight_scaleup.track_b_staged_apex import run_track_b
from research_rl.overnight_scaleup.track_c_ticket_distill import (
    run_track_c,
    verify_standalone_student_cold_load,
)
from research_rl.overnight_scaleup.track_d_rsi_harder_c import run_track_d


TRACK_FILENAMES: dict[str, str] = {
    "a": "cosine_bo_long.json",
    "b": "staged_apex_long.json",
    "c": "ticket_distill_long.json",
    "d": "rsi_v2_harder_c.json",
}


def _log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts} UTC] {msg}", flush=True)


def _load_json_if_exists(path: Path) -> dict | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _build_master_summary(
    out_dir: Path,
    *,
    seeds: list[int],
    device: str,
    dtype: str,
    quick: bool,
    integrity_checks: dict[str, object],
    total_runner_wall: float,
) -> dict[str, object]:
    """Assemble master_summary.json comparing all 4 overnight scale-up tracks against sealed #28/#29/#30/#31."""
    track_data = {k: _load_json_if_exists(out_dir / fname) for k, fname in TRACK_FILENAMES.items()}
    prior_28 = _load_json_if_exists(ROOT / "runs/rsi_rl_loop_v2/results.json")
    prior_29 = _load_json_if_exists(ROOT / "runs/cosine_bo_scheduler/results.json")
    prior_30 = _load_json_if_exists(ROOT / "runs/ticket_tracer_distill/results.json")
    prior_31 = _load_json_if_exists(ROOT / "runs/staged_apex_pipeline/results.json")

    file_digests: dict[str, str] = {}
    for k, fname in TRACK_FILENAMES.items():
        p = out_dir / fname
        if p.is_file():
            file_digests[fname] = sha256(p)

    tracks_summary: dict[str, object] = {}

    # Track A vs #29
    if track_data["a"] is not None:
        da = track_data["a"]
        sc_sum = {}
        for sc_name, sc_val in da["scenarios"].items():
            arms = sc_val["arms"]
            a4 = arms["arm4_cosine_online_bo_es"]
            a1a = arms["arm1a_cosine_full_no_val"]
            a1b = arms["arm1b_cosine_full_matched_val"]
            sc_sum[sc_name] = {
                "arm0_frozen_pass_at_1": arms["arm0_frozen"]["heldout_pass_at_1"]["mean"],
                "arm1a_no_val_nll": a1a["heldout_test_nll"]["mean"],
                "arm1a_no_val_pass_at_1": a1a["heldout_pass_at_1"]["mean"],
                "arm1a_no_val_wall_s": a1a["wall_seconds"]["mean"],
                "arm1b_matched_val_nll": a1b["heldout_test_nll"]["mean"],
                "arm1b_matched_val_wall_s": a1b["wall_seconds"]["mean"],
                "arm4_bo_nll": a4["heldout_test_nll"]["mean"],
                "arm4_bo_pass_at_1": a4["heldout_pass_at_1"]["mean"],
                "arm4_bo_wall_s": a4["wall_seconds"]["mean"],
                "arm4_bo_val_wall_pct": a4["val_wall_pct"]["mean"],
                "arm4_wall_saved_vs_no_val_pct": a4["wall_saved_vs_no_val_cosine_pct"]["mean"],
                "arm4_wall_saved_vs_matched_pct": a4["wall_saved_vs_matched_cosine_pct"]["mean"],
                "arm4_steps_executed": a4["steps_executed"]["mean"],
                "arm4_bo_overhead_ms": a4["bo_overhead_ms_total"]["mean"],
            }
        prior_29_ref = None
        if prior_29 is not None:
            prior_29_ref = {
                sc: {
                    "arm4_nll": prior_29["scenarios"][sc]["arms"]["arm4_cosine_online_bo_es"]["heldout_test_nll"]["mean"],
                    "arm4_acc": prior_29["scenarios"][sc]["arms"]["arm4_cosine_online_bo_es"]["heldout_task_acc"]["mean"],
                    "val_wall_pct": round(
                        100.0
                        * prior_29["scenarios"][sc]["arms"]["arm4_cosine_online_bo_es"]["val_wall_seconds"]["mean"]
                        / max(prior_29["scenarios"][sc]["arms"]["arm4_cosine_online_bo_es"]["wall_seconds"]["mean"], 1e-6),
                        2,
                    ),
                }
                for sc in prior_29["scenarios"]
            }
        tracks_summary["track_a_cosine_bo_long"] = {
            "wall_seconds": da["total_wall_seconds"],
            "max_rollback_weight_drift": da["max_rollback_weight_drift"],
            "scenarios": sc_sum,
            "litmus_verdicts": da["litmus_verdicts"],
            "prior_item29_small_control": prior_29_ref,
        }

    # Track B vs #31
    if track_data["b"] is not None:
        db = track_data["b"]
        arms_b = {}
        for arm, ad in db["arm_summaries"].items():
            m = ad["metrics"]
            arms_b[arm] = {
                "id_pass_at_1": m["id_pass_at_1"]["mean"],
                "id_pass_at_4": m["id_pass_at_4"]["mean"],
                "id_test_nll": m["id_test_nll"]["mean"],
                "ood_c_pass_at_1": m["ood_c_pass_at_1"]["mean"],
                "ood_c_nll": m["ood_c_nll"]["mean"],
                "lm_test_nll": m["lm_test_nll"]["mean"],
                "delta_lm_nll": m["delta_lm_nll"]["mean"],
                "wall_seconds": ad["cost"]["wall_seconds"]["mean"],
            }
        prior_31_ref = None
        if prior_31 is not None:
            prior_31_ref = {
                arm: {
                    "id_pass_at_1": prior_31["arm_summaries"][arm]["metrics"]["id_pass_at_1"]["mean"],
                    "ood_c_pass_at_1": prior_31["arm_summaries"][arm]["metrics"]["ood_c_pass_at_1"]["mean"],
                    "delta_lm_nll": prior_31["arm_summaries"][arm]["metrics"]["delta_lm_nll"]["mean"],
                }
                for arm in prior_31["arm_summaries"]
            }
        tracks_summary["track_b_staged_apex_long"] = {
            "wall_seconds": db["total_wall_seconds"],
            "budget_allocation": db["budget_allocation"],
            "max_rollback_weight_drift": db["max_rollback_weight_drift"],
            "arms": arms_b,
            "arm5_stage4_apex_delta": db["arm_summaries"]["arm5_staged_apex_ours"].get("stage4_apex_delta_summary"),
            "litmus_verdicts": db["litmus_verdicts"],
            "prior_item31_small_control": prior_31_ref,
        }

    # Track C vs #30
    if track_data["c"] is not None:
        dc = track_data["c"]
        arms_c = {}
        for arm, ad in dc["stage_b_student_distillation"].items():
            arms_c[arm] = {
                "heldout_pass_at_1": ad["heldout_pass_at_1"]["mean"],
                "heldout_non_empty_rate": ad["heldout_non_empty_rate"]["mean"],
                "heldout_test_nll": ad["heldout_test_nll"]["mean"],
                "heldout_task_nll": ad["heldout_task_nll"]["mean"],
                "heldout_lm_nll": ad["heldout_lm_nll"]["mean"],
                "heldout_teacher_kl": ad["heldout_teacher_kl"]["mean"],
                "train_wall_seconds": ad["train_wall_seconds"]["mean"],
            }
        prior_30_ref = None
        if prior_30 is not None:
            prior_30_ref = {
                "stage_a_neural_kl": prior_30["stage_a_ticket_extraction"]["neural_ticket_tracer_25"]["heldout_kl_full_vs_masked"]["mean"],
                "stage_b_arm5_pass_at_1": prior_30["stage_b_student_distillation"]["arm5_student_neural_ticket_kd"]["heldout_task_acc"]["mean"],
                "stage_b_arm5_task_nll": prior_30["stage_b_student_distillation"]["arm5_student_neural_ticket_kd"]["heldout_task_nll"]["mean"],
                "stage_b_arm5_lm_nll": prior_30["stage_b_student_distillation"]["arm5_student_neural_ticket_kd"]["heldout_lm_nll"]["mean"],
            }
        tracks_summary["track_c_ticket_distill_long"] = {
            "wall_seconds": dc["total_wall_seconds"],
            "teacher_cache_audit": dc["teacher_cache_audit"],
            "stage_a_balanced_ticket": {
                m: {k: v["mean"] for k, v in md.items()} for m, md in dc["stage_a_balanced_ticket"].items()
            },
            "stage_b_arms": arms_c,
            "standalone_student_v2_audit": {
                k: v for k, v in dc["standalone_student_v2_audit"].items() if k != "showcase_samples"
            },
            "standalone_showcase_count": len(dc["standalone_student_v2_audit"]["showcase_samples"]),
            "litmus_verdicts": dc["litmus_verdicts"],
            "prior_item30_small_control": prior_30_ref,
        }

    # Track D vs #28
    if track_data["d"] is not None:
        dd = track_data["d"]
        arms_d = {}
        for arm, ad in dd["five_arm_table"].items():
            arms_d[arm] = {
                "ab_pass_at_1": ad["ab_pass_at_1"]["mean"],
                "domain_c_pass_at_1": ad["domain_c_pass_at_1"]["mean"],
                "domain_c_pass_at_4": ad["domain_c_pass_at_4"]["mean"],
                "domain_c_gold_prob": ad["domain_c_gold_prob"]["mean"],
                "domain_c_brier": ad["domain_c_brier"]["mean"],
                "domain_c_lm_test_nll": ad["domain_c_lm_test_nll"]["mean"],
                "domain_c_acceptance_rate": ad["domain_c_acceptance_rate"]["mean"],
                "domain_c_operator_distribution": ad["domain_c_operator_distribution"],
            }
        prior_28_ref = None
        if prior_28 is not None:
            prior_28_ref = {
                arm: {
                    "domain_c_pass_at_1": prior_28["five_arm_table"][arm]["domain_c_pass_at_1"]["mean"],
                    "domain_c_pass_at_4": prior_28["five_arm_table"][arm]["domain_c_pass_at_4"]["mean"],
                    "domain_c_brier": prior_28["five_arm_table"][arm]["domain_c_brier"]["mean"],
                }
                for arm in prior_28["five_arm_table"]
            }
        tracks_summary["track_d_rsi_v2_harder_c"] = {
            "wall_seconds": dd["total_wall_seconds"],
            "safety_and_integrity_gates": dd["safety_and_integrity_gates"],
            "five_arm_table": arms_d,
            "litmus_comparisons": dd["litmus_comparisons"],
            "prior_item28_small_control": prior_28_ref,
        }

    return {
        "schema_version": "overnight_scaleup_master_summary_v1",
        "item": "#32_overnight_scaleup",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "quick" if quick else "formal",
        "seeds": seeds,
        "device": device,
        "dtype": dtype,
        "total_runner_wall_seconds": float(total_runner_wall),
        "track_artifact_sha256": file_digests,
        "tracks": tracks_summary,
        "integrity_verification": integrity_checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Item #32 Overnight Scale-Up 4-Track Runner on real Qwen/Qwen3.5-0.8B")
    parser.add_argument("--tracks", default="a,b,c,d", help="Comma-separated tracks to execute (subset of a,b,c,d)")
    parser.add_argument("--device", default="mps", help="Compute device (mps, cuda, cpu)")
    parser.add_argument("--dtype", default="float32", help="Model dtype (float32, bfloat16, float16)")
    parser.add_argument("--seeds", default="0,1,2", help="Comma-separated integer seeds")
    parser.add_argument("--out-dir", default=None, help="Output directory (defaults to runs/overnight_scaleup for formal)")
    parser.add_argument("--quick", action="store_true", help="Fast smoke mode (must write outside workspace)")
    parser.add_argument("--model-path", default=None, help="Optional local Qwen snapshot override")
    parser.add_argument("--verify-standalone-only", action="store_true", help="Only run cold-load standalone student verification")
    args = parser.parse_args(argv)

    formal = not args.quick
    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / OFFICIAL_DIR)
    export_dir = (out_dir / "exported_student_v2") if args.out_dir else (ROOT / OFFICIAL_EXPORT_DIR)

    if args.verify_standalone_only:
        splits, _ = build_track_c_dataset(quick=args.quick)
        audit = verify_standalone_student_cold_load(export_dir, splits["test_tasks"], device=args.device)
        print(json.dumps(audit, ensure_ascii=False, indent=2))
        return 0

    requested = [t.strip().lower() for t in args.tracks.split(",") if t.strip()]
    for t in requested:
        if t not in TRACK_FILENAMES:
            raise ValueError(f"Unknown track '{t}'; expected subset of a,b,c,d")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise ValueError("At least one seed is required")

    # Pre-validate all output paths before touching the GPU
    for t in requested:
        validate_overnight_output(out_dir / TRACK_FILENAMES[t], formal=formal, root=ROOT)
    validate_overnight_output(out_dir / "master_summary.json", formal=formal, root=ROOT)
    if "c" in requested:
        validate_export_dir(export_dir, formal=formal, root=ROOT)

    t_runner_start = perf_counter()
    _log(f"Starting Item #32 Overnight Scale-Up Runner: tracks={requested}, seeds={seeds}, device={args.device}, dtype={args.dtype}, formal={formal}")
    _log("Capturing integrity baseline (25 sealed runs, 77 locked sources, 4 LM docs, prior packages)...")
    baseline = capture_integrity_baseline(root=ROOT)
    _log(f"Integrity baseline verified: {len(baseline['sealed_25_runs'])} sealed runs, {len(baseline['locked_77_sources'])} locked sources")

    with file_lock(MODEL_LOCK):
        _log("Acquired MODEL_LOCK. Loading real offline Qwen/Qwen3.5-0.8B...")
        runtime = QwenRuntime.load(args.model_path, device=args.device, dtype=args.dtype, top_blocks=4)
        runtime.assert_pristine(deep=True)
        assert_zero_hooks(runtime.model, context="after_qwen_load")
        _log(f"Loaded {runtime.identity['model_id']} ({runtime.identity['parameter_count']} params) on {runtime.device} ({runtime.dtype})")

        for track in requested:
            runtime.assert_pristine(deep=True)
            assert_zero_hooks(runtime.model, context=f"before_track_{track}")

            if track == "a":
                result = run_track_a(runtime, seeds=seeds, quick=args.quick, log=_log)
            elif track == "b":
                result = run_track_b(runtime, seeds=seeds, quick=args.quick, log=_log)
            elif track == "c":
                result = run_track_c(runtime, seeds=seeds, export_dir=export_dir, quick=args.quick, log=_log)
            elif track == "d":
                result = run_track_d(runtime, seeds=seeds, quick=args.quick, log=_log)
            else:
                raise AssertionError(f"Unhandled track {track}")

            runtime.assert_pristine(deep=True)
            assert_zero_hooks(runtime.model, context=f"after_track_{track}")
            dest = publish_overnight_json(
                out_dir / TRACK_FILENAMES[track],
                result,
                formal=formal,
                baseline=baseline,
                root=ROOT,
            )
            _log(f"Atomically published Track {track.upper()} -> {dest} (sha256={sha256(dest)[:16]}..., mode={oct(dest.stat().st_mode)[-3:]})")
            gc.collect()
            if runtime.device.type == "mps":
                torch.mps.empty_cache()

        integrity_checks = assert_integrity_unchanged(baseline, root=ROOT)
        total_wall = perf_counter() - t_runner_start
        master = _build_master_summary(
            out_dir,
            seeds=seeds,
            device=str(runtime.device),
            dtype=str(runtime.dtype),
            quick=args.quick,
            integrity_checks=integrity_checks,
            total_runner_wall=total_wall,
        )
        master_dest = publish_overnight_json(
            out_dir / "master_summary.json",
            master,
            formal=formal,
            baseline=baseline,
            root=ROOT,
        )
        _log(f"Atomically published master_summary.json -> {master_dest} (total_wall={total_wall:.1f}s)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
