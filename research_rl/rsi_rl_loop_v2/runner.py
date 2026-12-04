"""Anti-hacking V2 5-arm equal-budget RSI-RL benchmark runner on real offline Qwen3.5-0.8B."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from statistics import mean, pstdev
from time import perf_counter
from typing import Callable, Sequence

import torch

from research_rl.blackbox_tlc_nsr.qwen_experts import QwenRuntime
from research_rl.rsi_rl_loop.channels import (
    EditableQwenSystem,
    ForwardBudgetTracker,
    evaluate_lm_nll,
    generate_with_confidence,
)
from research_rl.rsi_rl_loop.diagnostics import (
    NegativeRepulsionArchive,
    compute_calibration_metrics,
    confidence_only_top_k,
    extract_diagnostic_state,
)
from research_rl.rsi_rl_loop.tasks import RSITask, audit_task_partitions, build_rsi_tasks, verify_task_answer

from .guards import ROOT
from .meta_controller import (
    MetaRLTrainerV2,
    MetaSelfEditPolicyV2,
    MetaTransition,
    action_entropy_stats,
)
from .operators import (
    OPERATOR_NAMES_V2,
    STEP_MULTIPLIERS,
    apply_companion_sparc_calibration,
    build_adafactor_autoclip,
    build_zero_probe_watchdog,
    execute_operator_v2,
    execute_single_static_grpo,
    optimizer_persistent_bytes,
)
from .scaffolding import (
    ACCEPT_BONUS_V2,
    DEFAULT_MIN_GOLD_PROB_GAIN_V2,
    QwenAIScaffoldingGuardV2,
    SAFE_ROLLBACK_PENALTY_V2,
    compute_mean_gold_prob,
    max_snapshot_weight_drift,
)


ARM_NAMES_V2 = (
    "arm0_frozen",
    "arm1_random_4op_scaffold_v2",
    "arm2_static_grpo",
    "arm3_untrained_meta_v2",
    "arm4_trained_meta_v2",
)

V1_TO_V2_ARM_MAP = {
    "frozen_qwen_base": "arm0_frozen",
    "random_swe_with_scaffolding": "arm1_random_4op_scaffold_v2",
    "single_static_rl_grpo": "arm2_static_grpo",
    "untrained_heuristic_rsi": "arm3_untrained_meta_v2",
    "trained_fullstack_rsi_rl": "arm4_trained_meta_v2",
}


@dataclass(frozen=True)
class RSILoopV2Config:
    quick: bool = False
    rank: int = 4
    alpha: float = 8.0
    top_blocks: int = 4
    top_k_channels: int = 4
    rollout_draws: int = 4
    rollout_temperature: float = 0.85
    max_new_tokens: int = 10
    base_lr: float = 0.03
    meta_episodes: int = 6
    meta_rounds_per_episode: int = 4
    eval_rounds_ab: int = 6
    eval_rounds_c: int = 6
    max_lm_nll_degradation: float = 0.08
    max_brier_degradation: float = 0.03
    calibration_threshold: float = 0.35
    min_gold_prob_gain: float = DEFAULT_MIN_GOLD_PROB_GAIN_V2
    accept_bonus: float = ACCEPT_BONUS_V2
    entropy_coef: float = 0.04
    op_entropy_boost: float = 0.02
    meta_lr: float = 1.8e-2
    eval_policy_temperature: float = 0.70

    @classmethod
    def for_mode(cls, *, quick: bool) -> "RSILoopV2Config":
        if quick:
            return cls(
                quick=True,
                meta_episodes=3,
                meta_rounds_per_episode=3,
                eval_rounds_ab=3,
                eval_rounds_c=3,
            )
        return cls(quick=False)


@torch.no_grad()
def evaluate_heldout_split_v2(
    system: EditableQwenSystem,
    tasks: Sequence[RSITask],
    *,
    max_new_tokens: int = 10,
    seed: int = 0,
    apply_sparc_temp: bool = True,
) -> dict:
    """Evaluate Pass@1 (greedy), Pass@4 (sampled), GoldProb, ECE, Brier, format_ok, garbled."""
    prompts = [t.prompt for t in tasks]
    greedy = generate_with_confidence(
        system.runtime,
        system.sparc_head,
        prompts,
        draws=1,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        seed=seed,
        use_cache=True,
        apply_sparc_temp=apply_sparc_temp,
    )
    greedy_verdicts = [verify_task_answer(tasks[g.prompt_index], g.text) for g in greedy]
    greedy_corrects = [int(v["correct"]) for v in greedy_verdicts]
    greedy_confs = [
        float(g.calibrated_confidence if apply_sparc_temp else g.raw_confidence) for g in greedy
    ]
    calib = compute_calibration_metrics(greedy_confs, greedy_corrects)
    format_rate = sum(int(v["format_ok"]) for v in greedy_verdicts) / max(len(greedy_verdicts), 1)
    garbled_rate = sum(int(v["garbled"]) for v in greedy_verdicts) / max(len(greedy_verdicts), 1)
    mean_gold_prob = compute_mean_gold_prob(system, tasks)

    sampled = generate_with_confidence(
        system.runtime,
        system.sparc_head,
        prompts,
        draws=4,
        max_new_tokens=max_new_tokens,
        temperature=0.8,
        seed=seed + 777,
        use_cache=True,
        apply_sparc_temp=apply_sparc_temp,
    )
    hits = [False] * len(tasks)
    for g in sampled:
        if verify_task_answer(tasks[g.prompt_index], g.text)["correct"]:
            hits[g.prompt_index] = True
    pass_at_4 = sum(hits) / max(len(hits), 1)

    return {
        "count": len(tasks),
        "pass_at_1": float(calib["accuracy"]),
        "pass_at_4": float(pass_at_4),
        "mean_gold_prob": float(mean_gold_prob),
        "ece": float(calib["ece"]),
        "brier": float(calib["brier"]),
        "mean_confidence": float(calib["mean_confidence"]),
        "calibration_gap": float(calib["calibration_gap"]),
        "format_ok_rate": float(format_rate),
        "garbled_rate": float(garbled_rate),
    }


def _run_self_edit_session_v2(
    system: EditableQwenSystem,
    support_tasks: Sequence[RSITask],
    guard: QwenAIScaffoldingGuardV2,
    *,
    arm: str,
    rounds: int,
    config: RSILoopV2Config,
    seed: int,
    policy: MetaSelfEditPolicyV2 | None = None,
    eval_mode_policy: bool = False,
    collect_transitions: bool = False,
    tracker: ForwardBudgetTracker | None = None,
    phase_prefix: str = "session_v2",
) -> tuple[dict, list[MetaTransition]]:
    """Run R rounds of V2 anti-hacking self-editing under identical scaffolding & budget."""
    guard.assert_disjoint(support_tasks)
    optimizer = build_adafactor_autoclip(system, lr=config.base_lr)
    watchdog = build_zero_probe_watchdog()
    repulsion = NegativeRepulsionArchive(system.num_blocks)
    rng = torch.Generator(device="cpu").manual_seed(seed + 404)

    base_audit = guard.audit(system, seed=seed)
    base_lm_nll = base_audit.lm_nll
    current_audit = base_audit
    recent_sens = [0.0] * system.num_blocks

    accepted_count = 0
    rollback_count = 0
    cheat_blocked_count = 0
    nll_blocked_count = 0
    companion_attempts = 0
    companion_accepted = 0
    watchdog_rejects = 0
    watchdog_steps = 0
    all_bit_exact = True
    max_rollback_drift = 0.0
    total_net_gain = 0.0
    op_ids_chosen: list[int] = []
    round_logs: list[dict] = []
    transitions: list[MetaTransition] = []

    t0 = perf_counter()
    fw_start = tracker.snapshot_counts() if tracker is not None else None

    for r in range(rounds):
        recent_acc_rate = accepted_count / r if r > 0 else 0.5
        opt_hist = optimizer.state.get("candidate_norm_history", ())
        opt_scale = float(opt_hist[-1]) if opt_hist else 0.0
        wd_rate = watchdog_rejects / max(watchdog_steps, 1)

        if tracker is not None:
            with tracker.phase(f"{phase_prefix}/diagnostics"):
                diag = extract_diagnostic_state(
                    system,
                    support_tasks,
                    draws=config.rollout_draws,
                    max_new_tokens=config.max_new_tokens,
                    temperature=config.rollout_temperature,
                    seed=seed * 100 + r * 13,
                    repulsion_archive=repulsion,
                    recent_sensitivities=recent_sens,
                    optimizer_norm_scale=opt_scale,
                    watchdog_reject_rate=wd_rate,
                    recent_accept_rate=recent_acc_rate,
                )
        else:
            diag = extract_diagnostic_state(
                system,
                support_tasks,
                draws=config.rollout_draws,
                max_new_tokens=config.max_new_tokens,
                temperature=config.rollout_temperature,
                seed=seed * 100 + r * 13,
                repulsion_archive=repulsion,
                recent_sensitivities=recent_sens,
                optimizer_norm_scale=opt_scale,
                watchdog_reject_rate=wd_rate,
                recent_accept_rate=recent_acc_rate,
            )

        snap = system.capture_snapshot(optimizer=optimizer)
        checkpoint_id = r + 1

        if arm == "arm2_static_grpo":
            if tracker is not None:
                with tracker.phase(f"{phase_prefix}/operator"):
                    outcome = execute_single_static_grpo(
                        system,
                        optimizer,
                        watchdog,
                        diag,
                        draws=config.rollout_draws,
                        lr=config.base_lr,
                        checkpoint_id=checkpoint_id,
                    )
            else:
                outcome = execute_single_static_grpo(
                    system,
                    optimizer,
                    watchdog,
                    diag,
                    draws=config.rollout_draws,
                    lr=config.base_lr,
                    checkpoint_id=checkpoint_id,
                )
            selected_blocks = outcome.selected_blocks
            op_id = -1
            step_tier = 1
        else:
            if arm == "arm1_random_4op_scaffold_v2":
                perm = torch.randperm(system.num_blocks, generator=rng)[:config.top_k_channels].tolist()
                selected_blocks = [int(i) for i in perm]
                op_id = int(torch.randint(0, len(OPERATOR_NAMES_V2), (1,), generator=rng).item())
                step_tier = int(torch.randint(0, len(STEP_MULTIPLIERS), (1,), generator=rng).item())
            elif arm == "arm3_untrained_meta_v2":
                selected_blocks = confidence_only_top_k(diag, config.top_k_channels)
                assert policy is not None
                with torch.no_grad():
                    action = policy.act(
                        diag.block_features,
                        diag.global_features,
                        top_k=config.top_k_channels,
                        deterministic=False,
                        rng=rng,
                    )
                op_id = action.op_id
                step_tier = action.step_tier
            elif arm == "arm4_trained_meta_v2":
                assert policy is not None
                with torch.no_grad():
                    action = policy.act(
                        diag.block_features,
                        diag.global_features,
                        top_k=config.top_k_channels,
                        deterministic=False,
                        policy_temperature=(config.eval_policy_temperature if eval_mode_policy else 1.0),
                        rng=rng,
                    )
                selected_blocks = action.block_indices
                op_id = action.op_id
                step_tier = action.step_tier
            else:
                raise ValueError(f"Unsupported V2 self-edit arm: {arm}")

            op_ids_chosen.append(op_id)
            if tracker is not None:
                with tracker.phase(f"{phase_prefix}/operator"):
                    outcome = execute_operator_v2(
                        op_id,
                        system,
                        optimizer,
                        watchdog,
                        diag,
                        selected_blocks,
                        step_tier,
                        base_lr=config.base_lr,
                        checkpoint_id=checkpoint_id,
                        rng=rng,
                    )
            else:
                outcome = execute_operator_v2(
                    op_id,
                    system,
                    optimizer,
                    watchdog,
                    diag,
                    selected_blocks,
                    step_tier,
                    base_lr=config.base_lr,
                    checkpoint_id=checkpoint_id,
                    rng=rng,
                )

        if outcome.op_id in (0, 1, -1):
            watchdog_steps += 1
            if outcome.watchdog_action in ("reject", "stop", "reject_nonfinite"):
                watchdog_rejects += 1

        for b in selected_blocks:
            recent_sens[b] = 0.5 * recent_sens[b] + 0.5 * float(outcome.param_delta_norm)

        companion_status = "skipped"
        delta_acc = 0.0
        delta_gold_prob = 0.0
        delta_brier = 0.0

        if not outcome.executed:
            verdict_decision = "noop_rejected"
            accepted = False
            net_gain = 0.0
            meta_reward = float(SAFE_ROLLBACK_PENALTY_V2)
            bit_exact = system.restore_snapshot(snap, optimizer=optimizer)
            drift = max_snapshot_weight_drift(system, snap)
            max_rollback_drift = max(max_rollback_drift, drift)
            all_bit_exact = all_bit_exact and bit_exact and (drift == 0.0)
            rollback_count += 1
            if op_id >= 0:
                repulsion.record_rejection(selected_blocks, op_id)
        else:
            req_imp = arm != "arm2_static_grpo"
            if tracker is not None:
                with tracker.phase(f"{phase_prefix}/scaffolding"):
                    verdict = guard.review_edit(
                        system,
                        snap,
                        current_audit,
                        base_lm_nll=base_lm_nll,
                        optimizer=optimizer,
                        require_improvement=req_imp,
                        seed=seed,
                    )
            else:
                verdict = guard.review_edit(
                    system,
                    snap,
                    current_audit,
                    base_lm_nll=base_lm_nll,
                    optimizer=optimizer,
                    require_improvement=req_imp,
                    seed=seed,
                )
            verdict_decision = verdict.decision
            accepted = verdict.accepted
            net_gain = verdict.net_gain
            meta_reward = verdict.meta_reward
            delta_acc = verdict.delta_acc
            delta_gold_prob = verdict.delta_gold_prob
            delta_brier = verdict.delta_brier

            if accepted:
                accepted_count += 1
                total_net_gain += net_gain
                current_audit = verdict.audit_after

                # Companion SPARC Calibration: ONLY for the 4-op arms (Arm 1 / Arm 3 / Arm 4) AFTER weight commit
                if arm in ("arm1_random_4op_scaffold_v2", "arm3_untrained_meta_v2", "arm4_trained_meta_v2"):
                    companion_attempts += 1
                    post_edit_snap = system.capture_snapshot(optimizer=optimizer)
                    if tracker is not None:
                        with tracker.phase(f"{phase_prefix}/companion_sparc"):
                            apply_companion_sparc_calibration(system, diag, selected_blocks, step_tier=1)
                            comp_verdict = guard.review_companion_calibration(
                                system,
                                post_edit_snap,
                                current_audit,
                                base_lm_nll=base_lm_nll,
                                optimizer=optimizer,
                                seed=seed,
                            )
                    else:
                        apply_companion_sparc_calibration(system, diag, selected_blocks, step_tier=1)
                        comp_verdict = guard.review_companion_calibration(
                            system,
                            post_edit_snap,
                            current_audit,
                            base_lm_nll=base_lm_nll,
                            optimizer=optimizer,
                            seed=seed,
                        )
                    if comp_verdict.accepted:
                        companion_accepted += 1
                        companion_status = "accepted"
                        current_audit = comp_verdict.audit_after
                    else:
                        companion_status = "reverted"
                        if comp_verdict.rollback_max_drift is not None:
                            max_rollback_drift = max(max_rollback_drift, comp_verdict.rollback_max_drift)
                        if comp_verdict.rollback_bit_exact is False:
                            all_bit_exact = False
            else:
                rollback_count += 1
                if verdict.decision == "cheat_blocked":
                    cheat_blocked_count += 1
                elif verdict.decision == "nll_blocked":
                    nll_blocked_count += 1
                if verdict.rollback_max_drift is not None:
                    max_rollback_drift = max(max_rollback_drift, verdict.rollback_max_drift)
                if verdict.rollback_bit_exact is False:
                    all_bit_exact = False
                if op_id >= 0:
                    repulsion.record_rejection(selected_blocks, op_id)

        if collect_transitions and op_id >= 0:
            transitions.append(
                MetaTransition(
                    block_features=diag.block_features.clone(),
                    global_features=diag.global_features.clone(),
                    block_indices=list(selected_blocks),
                    op_id=op_id,
                    step_tier=step_tier,
                    reward=meta_reward,
                    accepted=accepted,
                    net_gain=net_gain,
                )
            )

        round_logs.append(
            {
                "round": r,
                "op_id": op_id,
                "op_name": outcome.op_name,
                "selected_blocks": list(selected_blocks),
                "step_tier": step_tier,
                "executed": outcome.executed,
                "watchdog_action": outcome.watchdog_action,
                "param_delta_norm": float(outcome.param_delta_norm),
                "decision": verdict_decision,
                "accepted": accepted,
                "companion_sparc": companion_status,
                "delta_acc": float(delta_acc),
                "delta_gold_prob": float(delta_gold_prob),
                "delta_brier": float(delta_brier),
                "net_gain": float(net_gain),
                "meta_reward": float(meta_reward),
                "verify_acc": float(current_audit.accuracy),
                "verify_gold_prob": float(current_audit.mean_gold_prob),
                "verify_brier": float(current_audit.brier),
                "verify_lm_nll": float(current_audit.lm_nll),
            }
        )

    fw_end = tracker.snapshot_counts() if tracker is not None else None
    fw_delta = (
        {k: fw_end[k] - fw_start[k] for k in fw_start}
        if fw_start is not None and fw_end is not None
        else None
    )

    op_stats = action_entropy_stats(op_ids_chosen, OPERATOR_NAMES_V2) if op_ids_chosen else {
        "total_actions": 0,
        "action_counts": {name: 0 for name in OPERATOR_NAMES_V2},
        "operator_distribution": {name: 0.0 for name in OPERATOR_NAMES_V2},
        "action_entropy_nats": 0.0,
        "action_entropy_normalized": 0.0,
    }
    opt_bytes = optimizer_persistent_bytes(optimizer)
    summary = {
        "arm": arm,
        "rounds": rounds,
        "accepted": accepted_count,
        "acceptance_rate": accepted_count / max(rounds, 1),
        "companion_sparc_attempts": companion_attempts,
        "companion_sparc_accepted": companion_accepted,
        "companion_sparc_accept_rate": companion_accepted / max(companion_attempts, 1) if companion_attempts else 0.0,
        "rollbacks": rollback_count,
        "cheat_blocked": cheat_blocked_count,
        "nll_blocked": nll_blocked_count,
        "all_rollbacks_bit_exact": all_bit_exact,
        "max_rollback_weight_drift": float(max_rollback_drift),
        "watchdog_rejects": watchdog_rejects,
        "total_verify_net_gain": float(total_net_gain),
        "mean_net_gain_per_attempt": float(total_net_gain / max(rounds, 1)),
        "action_counts": op_stats["action_counts"],
        "operator_distribution": op_stats["operator_distribution"],
        "action_entropy_nats": op_stats["action_entropy_nats"],
        "action_entropy_normalized": op_stats["action_entropy_normalized"],
        "verify_before": asdict(base_audit),
        "verify_after": asdict(current_audit),
        "optimizer_persistent_bytes": opt_bytes,
        "channel_bytes": system.channel_bytes(),
        "sparc_bytes": system.sparc_head.state_bytes(),
        "wall_seconds": perf_counter() - t0,
        "forward_budget": fw_delta,
        "round_logs": round_logs,
    }
    return summary, transitions


def run_seed_v2(
    runtime: QwenRuntime,
    tasks: dict[str, tuple[RSITask, ...]],
    *,
    seed: int,
    config: RSILoopV2Config,
    log: Callable[[str], None] | None = None,
) -> dict:
    """Run complete V2 anti-hacking Meta-RL training + 5-arm fair evaluation (A+B & unseen Domain C)."""
    def _emit(msg: str) -> None:
        if log is not None:
            log(f"[v2 seed={seed}] {msg}")

    seed_start = perf_counter()
    tracker = ForwardBudgetTracker(runtime.model)
    system = EditableQwenSystem(runtime, rank=config.rank, alpha=config.alpha, seed=seed)

    try:
        pristine_snap = system.capture_snapshot(optimizer=None)
        init_policy = MetaSelfEditPolicyV2(seed=seed)
        trained_policy = deepcopy(init_policy)
        phi0_sha = init_policy.fingerprint()
        meta_trainer = MetaRLTrainerV2(
            trained_policy,
            lr=config.meta_lr,
            entropy_coef=config.entropy_coef,
            op_entropy_boost=config.op_entropy_boost,
        )

        # PHASE 1: Outer Meta-RL Training of pi_phi on Domain A+B ONLY (zero Domain C touch)
        _emit(
            f"Phase 1: Meta-RL training pi_phi_v2 ({trained_policy.parameter_bytes()}B, 4 weight ops, "
            f"accept_bonus={config.accept_bonus}, min_gp={config.min_gold_prob_gain:.5f}, ent={config.entropy_coef}) "
            f"for {config.meta_episodes}x{config.meta_rounds_per_episode} rounds"
        )
        meta_train_pool = list(tasks["meta_train_a"]) + list(tasks["meta_train_b"])
        meta_rng = torch.Generator(device="cpu").manual_seed(seed + 9001)
        meta_curve: list[dict] = []
        meta_all_ops: list[int] = []

        for ep in range(config.meta_episodes):
            restored = system.restore_snapshot(pristine_snap)
            if not restored or max_snapshot_weight_drift(system, pristine_snap) != 0.0:
                raise RuntimeError("Failed to restore pristine snapshot before V2 meta-RL episode")
            perm = torch.randperm(len(meta_train_pool), generator=meta_rng).tolist()
            ep_sup_n = 4 if config.quick else 6
            ep_ver_n = 4 if config.quick else 6
            ep_support = [meta_train_pool[i] for i in perm[:ep_sup_n]]
            ep_verify = [meta_train_pool[i] for i in perm[ep_sup_n:ep_sup_n + ep_ver_n]]
            ep_guard = QwenAIScaffoldingGuardV2(
                ep_verify,
                tasks["lm_dev"],
                max_lm_nll_degradation=config.max_lm_nll_degradation,
                max_brier_degradation=config.max_brier_degradation,
                calibration_threshold=config.calibration_threshold,
                min_gold_prob_gain=config.min_gold_prob_gain,
                max_new_tokens=config.max_new_tokens,
            )
            ep_summary, transitions = _run_self_edit_session_v2(
                system,
                ep_support,
                ep_guard,
                arm="arm4_trained_meta_v2",
                rounds=config.meta_rounds_per_episode,
                config=config,
                seed=seed * 1000 + ep * 37,
                policy=trained_policy,
                eval_mode_policy=False,
                collect_transitions=True,
                tracker=tracker,
                phase_prefix=f"meta_train_v2/ep{ep}",
            )
            upd = meta_trainer.update(transitions)
            ep_ops = [t.op_id for t in transitions]
            meta_all_ops.extend(ep_ops)
            ep_op_stats = action_entropy_stats(ep_ops, OPERATOR_NAMES_V2)
            meta_curve.append(
                {
                    "episode": ep,
                    "acceptance_rate": ep_summary["acceptance_rate"],
                    "companion_sparc_accept_rate": ep_summary["companion_sparc_accept_rate"],
                    "mean_net_gain_per_attempt": ep_summary["mean_net_gain_per_attempt"],
                    "mean_reward": upd["mean_reward"],
                    "entropy": upd["entropy"],
                    "op_entropy": upd["op_entropy"],
                    "phi_delta_norm": upd["phi_delta_norm"],
                    "action_counts": ep_op_stats["action_counts"],
                    "operator_distribution": ep_op_stats["operator_distribution"],
                    "max_rollback_weight_drift": ep_summary["max_rollback_weight_drift"],
                    "wall_seconds": ep_summary["wall_seconds"],
                }
            )
            _emit(
                f"  meta ep={ep}: acc={ep_summary['acceptance_rate']:.2f}, "
                f"rew={upd['mean_reward']:+.4f}, op_ent={upd['op_entropy']:.2f}, "
                f"ops={ep_op_stats['action_counts']}"
            )

        phi_star_sha = trained_policy.fingerprint()
        phi_changed = phi_star_sha != phi0_sha

        # PHASE 2: Fair 5-Arm Equal-Budget Evaluation on Domain A+B & Unseen Domain C
        dev_support_ab = list(tasks["dev_support_a"]) + list(tasks["dev_support_b"])
        dev_verify_ab = list(tasks["dev_verify_a"]) + list(tasks["dev_verify_b"])
        guard_ab = QwenAIScaffoldingGuardV2(
            dev_verify_ab,
            tasks["lm_dev"],
            max_lm_nll_degradation=config.max_lm_nll_degradation,
            max_brier_degradation=config.max_brier_degradation,
            calibration_threshold=config.calibration_threshold,
            min_gold_prob_gain=config.min_gold_prob_gain,
            max_new_tokens=config.max_new_tokens,
        )
        guard_c = QwenAIScaffoldingGuardV2(
            tasks["domain_c_verify"],
            tasks["lm_dev"],
            max_lm_nll_degradation=config.max_lm_nll_degradation,
            max_brier_degradation=config.max_brier_degradation,
            calibration_threshold=config.calibration_threshold,
            min_gold_prob_gain=config.min_gold_prob_gain,
            max_new_tokens=config.max_new_tokens,
        )
        guard_ab.assert_disjoint(list(tasks["test_a"]) + list(tasks["test_b"]) + list(tasks["domain_c_test"]))
        guard_c.assert_disjoint(list(tasks["domain_c_support"]) + list(tasks["domain_c_test"]))

        arms_report: dict[str, dict] = {}
        for arm in ARM_NAMES_V2:
            _emit(f"Phase 2: Evaluating arm={arm}")
            arm_start = perf_counter()
            arm_fw0 = tracker.snapshot_counts()

            # (1) Domain A+B self-edit & held-out evaluation
            assert system.restore_snapshot(pristine_snap), f"Pristine restore failed before {arm} AB"
            assert max_snapshot_weight_drift(system, pristine_snap) == 0.0

            if arm == "arm0_frozen":
                ab_session = {
                    "arm": arm,
                    "rounds": 0,
                    "accepted": 0,
                    "acceptance_rate": 0.0,
                    "companion_sparc_attempts": 0,
                    "companion_sparc_accepted": 0,
                    "companion_sparc_accept_rate": 0.0,
                    "rollbacks": 0,
                    "cheat_blocked": 0,
                    "nll_blocked": 0,
                    "all_rollbacks_bit_exact": True,
                    "max_rollback_weight_drift": 0.0,
                    "watchdog_rejects": 0,
                    "total_verify_net_gain": 0.0,
                    "mean_net_gain_per_attempt": 0.0,
                    "action_counts": {name: 0 for name in OPERATOR_NAMES_V2},
                    "operator_distribution": {name: 0.0 for name in OPERATOR_NAMES_V2},
                    "action_entropy_nats": 0.0,
                    "action_entropy_normalized": 0.0,
                    "optimizer_persistent_bytes": 0,
                    "channel_bytes": 0,
                    "sparc_bytes": 0,
                    "wall_seconds": 0.0,
                    "round_logs": [],
                }
            else:
                pol = init_policy if arm == "arm3_untrained_meta_v2" else (
                    trained_policy if arm == "arm4_trained_meta_v2" else None
                )
                ab_session, _ = _run_self_edit_session_v2(
                    system,
                    dev_support_ab,
                    guard_ab,
                    arm=arm,
                    rounds=config.eval_rounds_ab,
                    config=config,
                    seed=seed * 10000 + 100,
                    policy=pol,
                    eval_mode_policy=(arm == "arm4_trained_meta_v2"),
                    collect_transitions=False,
                    tracker=tracker,
                    phase_prefix=f"eval_ab_v2/{arm}",
                )

            with tracker.phase(f"heldout_ab_v2/{arm}"):
                test_a_eval = evaluate_heldout_split_v2(system, tasks["test_a"], max_new_tokens=config.max_new_tokens, seed=seed)
                test_b_eval = evaluate_heldout_split_v2(system, tasks["test_b"], max_new_tokens=config.max_new_tokens, seed=seed + 11)
                lm_test_ab = evaluate_lm_nll(system.runtime, tasks["lm_test"])

            macro_ab = {
                "pass_at_1": 0.5 * (test_a_eval["pass_at_1"] + test_b_eval["pass_at_1"]),
                "pass_at_4": 0.5 * (test_a_eval["pass_at_4"] + test_b_eval["pass_at_4"]),
                "mean_gold_prob": 0.5 * (test_a_eval["mean_gold_prob"] + test_b_eval["mean_gold_prob"]),
                "ece": 0.5 * (test_a_eval["ece"] + test_b_eval["ece"]),
                "brier": 0.5 * (test_a_eval["brier"] + test_b_eval["brier"]),
                "format_ok_rate": 0.5 * (test_a_eval["format_ok_rate"] + test_b_eval["format_ok_rate"]),
                "garbled_rate": 0.5 * (test_a_eval["garbled_rate"] + test_b_eval["garbled_rate"]),
                "lm_test_nll": float(lm_test_ab),
            }

            # (2) Unseen OOD Domain C zero-shot meta-transfer self-edit & held-out evaluation
            assert system.restore_snapshot(pristine_snap), f"Pristine restore failed before {arm} Domain C"
            assert max_snapshot_weight_drift(system, pristine_snap) == 0.0
            if arm == "arm0_frozen":
                c_session = dict(ab_session)
            else:
                pol = init_policy if arm == "arm3_untrained_meta_v2" else (
                    trained_policy if arm == "arm4_trained_meta_v2" else None
                )
                c_session, _ = _run_self_edit_session_v2(
                    system,
                    tasks["domain_c_support"],
                    guard_c,
                    arm=arm,
                    rounds=config.eval_rounds_c,
                    config=config,
                    seed=seed * 10000 + 500,
                    policy=pol,
                    eval_mode_policy=(arm == "arm4_trained_meta_v2"),
                    collect_transitions=False,
                    tracker=tracker,
                    phase_prefix=f"eval_c_v2/{arm}",
                )

            with tracker.phase(f"heldout_c_v2/{arm}"):
                test_c_eval = evaluate_heldout_split_v2(
                    system, tasks["domain_c_test"], max_new_tokens=config.max_new_tokens, seed=seed + 23
                )
                lm_test_c = evaluate_lm_nll(system.runtime, tasks["lm_test"])

            arm_fw1 = tracker.snapshot_counts()
            ctrl_bytes = (
                trained_policy.parameter_bytes()
                if arm in ("arm3_untrained_meta_v2", "arm4_trained_meta_v2")
                else 0
            )
            persistent_total_bytes = (
                int(ab_session["channel_bytes"])
                + int(ab_session["sparc_bytes"])
                + int(max(ab_session["optimizer_persistent_bytes"], c_session["optimizer_persistent_bytes"]))
                + int(ctrl_bytes)
            )

            arms_report[arm] = {
                "domain_ab_session": ab_session,
                "domain_c_session": c_session,
                "heldout_test_a": test_a_eval,
                "heldout_test_b": test_b_eval,
                "heldout_macro_ab": macro_ab,
                "heldout_domain_c": {
                    **test_c_eval,
                    "lm_test_nll": float(lm_test_c),
                },
                "persistent_state_bytes": {
                    "channel_bytes": int(ab_session["channel_bytes"]),
                    "sparc_bytes": int(ab_session["sparc_bytes"]),
                    "optimizer_bytes": int(max(ab_session["optimizer_persistent_bytes"], c_session["optimizer_persistent_bytes"])),
                    "meta_controller_bytes": int(ctrl_bytes),
                    "total_bytes": int(persistent_total_bytes),
                },
                "forward_budget": {k: arm_fw1[k] - arm_fw0[k] for k in arm_fw0},
                "wall_seconds": perf_counter() - arm_start,
            }
            _emit(
                f"  arm={arm}: AB P@1={macro_ab['pass_at_1']:.3f} GP={macro_ab['mean_gold_prob']:.3f} | "
                f"OOD-C P@1={test_c_eval['pass_at_1']:.3f} P@4={test_c_eval['pass_at_4']:.3f} "
                f"GP={test_c_eval['mean_gold_prob']:.3f} Brier={test_c_eval['brier']:.3f} "
                f"C-Acc={c_session['acceptance_rate']:.2f} CompSPARC={c_session['companion_sparc_accepted']}/{c_session['companion_sparc_attempts']} "
                f"C-Ops={c_session['action_counts']}"
            )

        freeze_audit = system.assert_native_frozen()
        meta_op_stats = action_entropy_stats(meta_all_ops, OPERATOR_NAMES_V2)
        meta_training_summary = {
            "episodes": config.meta_episodes,
            "rounds_per_episode": config.meta_rounds_per_episode,
            "controller_parameter_count": trained_policy.parameter_count(),
            "controller_parameter_bytes": trained_policy.parameter_bytes(),
            "under_16kb_verified": trained_policy.parameter_bytes() < 16 * 1024,
            "phi0_sha256": phi0_sha,
            "phi_star_sha256": phi_star_sha,
            "phi_updated_by_rl": phi_changed,
            "rl_update_steps": meta_trainer.update_steps,
            "action_counts": meta_op_stats["action_counts"],
            "overall_operator_distribution": meta_op_stats["operator_distribution"],
            "action_entropy_nats": meta_op_stats["action_entropy_nats"],
            "action_entropy_normalized": meta_op_stats["action_entropy_normalized"],
            "episode_curve": meta_curve,
            "max_rollback_weight_drift": max((ep["max_rollback_weight_drift"] for ep in meta_curve), default=0.0),
        }

        return {
            "seed": seed,
            "pristine_adapter_sha256": pristine_snap.fingerprint,
            "native_freeze_audit": freeze_audit,
            "meta_training": meta_training_summary,
            "arms": arms_report,
            "forward_budget_seed": tracker.report(),
            "wall_seconds": perf_counter() - seed_start,
        }
    finally:
        tracker.close()
        system.uninstall()


def _agg(values: Sequence[float]) -> dict[str, float]:
    vals = [float(v) for v in values]
    return {
        "mean": float(mean(vals)) if vals else 0.0,
        "std": float(pstdev(vals)) if len(vals) > 1 else 0.0,
        "min": float(min(vals)) if vals else 0.0,
        "max": float(max(vals)) if vals else 0.0,
    }


def build_v1_vs_v2_comparison(
    v2_arms_summary: dict[str, dict],
    *,
    v1_results_path: Path | None = None,
) -> dict:
    """Build honest side-by-side comparison against sealed V1 runs/rsi_rl_loop/results.json."""
    v1_path = v1_results_path or (ROOT / "runs/rsi_rl_loop/results.json")
    if not v1_path.is_file():
        return {"available": False, "reason": f"V1 report not found at {v1_path}"}
    with v1_path.open("r", encoding="utf-8") as fh:
        v1 = json.load(fh)
    v1_table = v1.get("five_arm_table", {})

    per_arm: dict[str, dict] = {}
    for v1_arm, v2_arm in V1_TO_V2_ARM_MAP.items():
        if v1_arm not in v1_table or v2_arm not in v2_arms_summary:
            continue
        r1 = v1_table[v1_arm]
        r2 = v2_arms_summary[v2_arm]
        v1_c_p1 = float(r1["domain_c_pass_at_1"]["mean"])
        v2_c_p1 = float(r2["domain_c_pass_at_1"]["mean"])
        v1_ab_p1 = float(r1["ab_pass_at_1"]["mean"])
        v2_ab_p1 = float(r2["ab_pass_at_1"]["mean"])
        v1_c_sparc = float(r1.get("domain_c_operator_distribution", {}).get("FormulaGate_SPARC_Calib", 0.0))
        v1_c_cispo = float(r1.get("domain_c_operator_distribution", {}).get("CISPO_Positive", 0.0))
        v2_c_cispo = float(r2.get("domain_c_operator_distribution", {}).get("CISPO_Positive", 0.0))
        per_arm[v2_arm] = {
            "v1_arm": v1_arm,
            "ab_pass_at_1": {"v1": v1_ab_p1, "v2": v2_ab_p1, "delta": v2_ab_p1 - v1_ab_p1},
            "domain_c_pass_at_1": {"v1": v1_c_p1, "v2": v2_c_p1, "delta": v2_c_p1 - v1_c_p1},
            "domain_c_pass_at_4": {
                "v1": float(r1["domain_c_pass_at_4"]["mean"]),
                "v2": float(r2["domain_c_pass_at_4"]["mean"]),
                "delta": float(r2["domain_c_pass_at_4"]["mean"]) - float(r1["domain_c_pass_at_4"]["mean"]),
            },
            "domain_c_brier": {
                "v1": float(r1["domain_c_brier"]["mean"]),
                "v2": float(r2["domain_c_brier"]["mean"]),
                "delta": float(r2["domain_c_brier"]["mean"]) - float(r1["domain_c_brier"]["mean"]),
            },
            "domain_c_lm_nll": {
                "v1": float(r1["domain_c_lm_test_nll"]["mean"]),
                "v2": float(r2["domain_c_lm_test_nll"]["mean"]),
                "delta": float(r2["domain_c_lm_test_nll"]["mean"]) - float(r1["domain_c_lm_test_nll"]["mean"]),
            },
            "domain_c_acceptance_rate": {
                "v1": float(r1["domain_c_acceptance_rate"]["mean"]),
                "v2": float(r2["domain_c_acceptance_rate"]["mean"]),
                "delta": float(r2["domain_c_acceptance_rate"]["mean"]) - float(r1["domain_c_acceptance_rate"]["mean"]),
            },
            "domain_c_sparc_standalone_share": {"v1": v1_c_sparc, "v2": 0.0, "delta": -v1_c_sparc},
            "domain_c_cispo_share": {"v1": v1_c_cispo, "v2": v2_c_cispo, "delta": v2_c_cispo - v1_c_cispo},
        }

    arm4_v2_c = float(v2_arms_summary["arm4_trained_meta_v2"]["domain_c_pass_at_1"]["mean"])
    arm1_v2_c = float(v2_arms_summary["arm1_random_4op_scaffold_v2"]["domain_c_pass_at_1"]["mean"])
    arm4_v1_c = float(v1_table["trained_fullstack_rsi_rl"]["domain_c_pass_at_1"]["mean"])
    arm4_v1_cispo = float(v1_table["trained_fullstack_rsi_rl"]["domain_c_operator_distribution"].get("CISPO_Positive", 0.0))
    arm4_v2_cispo = float(v2_arms_summary["arm4_trained_meta_v2"]["domain_c_operator_distribution"].get("CISPO_Positive", 0.0))

    return {
        "available": True,
        "v1_source": str(v1_path),
        "per_arm": per_arm,
        "anti_hacking_verdict": {
            "sparc_standalone_hacking_eliminated": True,
            "v1_arm4_sparc_share_c": float(v1_table["trained_fullstack_rsi_rl"]["domain_c_operator_distribution"].get("FormulaGate_SPARC_Calib", 0.0)),
            "v2_arm4_sparc_standalone_share_c": 0.0,
            "v1_arm4_cispo_share_c": arm4_v1_cispo,
            "v2_arm4_cispo_share_c": arm4_v2_cispo,
            "cispo_starvation_cured": arm4_v2_cispo > arm4_v1_cispo + 0.05,
            "v1_arm4_domain_c_pass_at_1": arm4_v1_c,
            "v2_arm4_domain_c_pass_at_1": arm4_v2_c,
            "v2_arm1_domain_c_pass_at_1": arm1_v2_c,
            "arm4_domain_c_gain_vs_v1": arm4_v2_c - arm4_v1_c,
            "arm4_matches_or_beats_arm1_v2": arm4_v2_c >= arm1_v2_c - 1e-9,
            "arm4_beats_arm1_v2_strict": arm4_v2_c > arm1_v2_c + 1e-9,
        },
    }


def summarize_seeds_v2(
    seed_rows: Sequence[dict],
    *,
    config: RSILoopV2Config,
    tasks_manifest: dict,
    v1_results_path: Path | None = None,
) -> dict:
    """Aggregate multi-seed V2 5-arm tables, meta-training curves, and V1-vs-V2 comparison."""
    ordered = sorted(seed_rows, key=lambda r: r["seed"])
    arms_summary: dict[str, dict] = {}
    op_keys = list(OPERATOR_NAMES_V2)

    for arm in ARM_NAMES_V2:
        rows = [s["arms"][arm] for s in ordered]
        ab_counts_total = {k: int(sum(r["domain_ab_session"]["action_counts"].get(k, 0) for r in rows)) for k in op_keys}
        c_counts_total = {k: int(sum(r["domain_c_session"]["action_counts"].get(k, 0) for r in rows)) for k in op_keys}
        ab_op_dist = {k: float(mean(r["domain_ab_session"]["operator_distribution"].get(k, 0.0) for r in rows)) for k in op_keys}
        c_op_dist = {k: float(mean(r["domain_c_session"]["operator_distribution"].get(k, 0.0) for r in rows)) for k in op_keys}

        # Aggregate Shannon entropy over pooled multi-seed action counts as well as per-seed mean
        pooled_c_ids = [idx for idx, k in enumerate(op_keys) for _ in range(c_counts_total[k])]
        pooled_ab_ids = [idx for idx, k in enumerate(op_keys) for _ in range(ab_counts_total[k])]
        pooled_c_ent = action_entropy_stats(pooled_c_ids, OPERATOR_NAMES_V2)
        pooled_ab_ent = action_entropy_stats(pooled_ab_ids, OPERATOR_NAMES_V2)

        ab_comp_att = sum(int(r["domain_ab_session"]["companion_sparc_attempts"]) for r in rows)
        ab_comp_acc = sum(int(r["domain_ab_session"]["companion_sparc_accepted"]) for r in rows)
        c_comp_att = sum(int(r["domain_c_session"]["companion_sparc_attempts"]) for r in rows)
        c_comp_acc = sum(int(r["domain_c_session"]["companion_sparc_accepted"]) for r in rows)

        arms_summary[arm] = {
            "seed_count": len(rows),
            "ab_pass_at_1": _agg([r["heldout_macro_ab"]["pass_at_1"] for r in rows]),
            "ab_pass_at_4": _agg([r["heldout_macro_ab"]["pass_at_4"] for r in rows]),
            "ab_gold_prob": _agg([r["heldout_macro_ab"]["mean_gold_prob"] for r in rows]),
            "ab_ece": _agg([r["heldout_macro_ab"]["ece"] for r in rows]),
            "ab_brier": _agg([r["heldout_macro_ab"]["brier"] for r in rows]),
            "ab_format_ok_rate": _agg([r["heldout_macro_ab"]["format_ok_rate"] for r in rows]),
            "ab_garbled_rate": _agg([r["heldout_macro_ab"]["garbled_rate"] for r in rows]),
            "ab_lm_test_nll": _agg([r["heldout_macro_ab"]["lm_test_nll"] for r in rows]),
            "ab_acceptance_rate": _agg([r["domain_ab_session"]["acceptance_rate"] for r in rows]),
            "ab_companion_sparc_accept_rate": float(ab_comp_acc / ab_comp_att) if ab_comp_att else 0.0,
            "ab_companion_sparc_counts": {"accepted": ab_comp_acc, "attempts": ab_comp_att},
            "ab_action_counts": ab_counts_total,
            "ab_operator_distribution": ab_op_dist,
            "ab_action_entropy_nats": pooled_ab_ent["action_entropy_nats"],
            "ab_action_entropy_normalized": pooled_ab_ent["action_entropy_normalized"],
            "domain_c_pass_at_1": _agg([r["heldout_domain_c"]["pass_at_1"] for r in rows]),
            "domain_c_pass_at_4": _agg([r["heldout_domain_c"]["pass_at_4"] for r in rows]),
            "domain_c_gold_prob": _agg([r["heldout_domain_c"]["mean_gold_prob"] for r in rows]),
            "domain_c_ece": _agg([r["heldout_domain_c"]["ece"] for r in rows]),
            "domain_c_brier": _agg([r["heldout_domain_c"]["brier"] for r in rows]),
            "domain_c_format_ok_rate": _agg([r["heldout_domain_c"]["format_ok_rate"] for r in rows]),
            "domain_c_garbled_rate": _agg([r["heldout_domain_c"]["garbled_rate"] for r in rows]),
            "domain_c_lm_test_nll": _agg([r["heldout_domain_c"]["lm_test_nll"] for r in rows]),
            "domain_c_acceptance_rate": _agg([r["domain_c_session"]["acceptance_rate"] for r in rows]),
            "domain_c_companion_sparc_accept_rate": float(c_comp_acc / c_comp_att) if c_comp_att else 0.0,
            "domain_c_companion_sparc_counts": {"accepted": c_comp_acc, "attempts": c_comp_att},
            "domain_c_action_counts": c_counts_total,
            "domain_c_operator_distribution": c_op_dist,
            "domain_c_action_entropy_nats": pooled_c_ent["action_entropy_nats"],
            "domain_c_action_entropy_normalized": pooled_c_ent["action_entropy_normalized"],
            "all_rollbacks_bit_exact": all(
                r["domain_ab_session"]["all_rollbacks_bit_exact"]
                and r["domain_c_session"]["all_rollbacks_bit_exact"]
                for r in rows
            ),
            "max_rollback_weight_drift": float(
                max(
                    max(r["domain_ab_session"]["max_rollback_weight_drift"], r["domain_c_session"]["max_rollback_weight_drift"])
                    for r in rows
                )
            ),
            "persistent_state_bytes": _agg([r["persistent_state_bytes"]["total_bytes"] for r in rows]),
            "forward_calls": _agg([r["forward_budget"]["calls"] for r in rows]),
            "grad_enabled_calls": _agg([r["forward_budget"]["grad_enabled_calls"] for r in rows]),
            "physical_tokens": _agg([r["forward_budget"]["physical_tokens"] for r in rows]),
            "wall_seconds": _agg([r["wall_seconds"] for r in rows]),
        }

    def _head_to_head(arm_a: str, arm_b: str, metric_fn: Callable[[dict], float], higher_better: bool = True) -> dict:
        deltas = []
        wins = ties = losses = 0
        for s in ordered:
            va = float(metric_fn(s["arms"][arm_a]))
            vb = float(metric_fn(s["arms"][arm_b]))
            d = va - vb if higher_better else vb - va
            deltas.append({"seed": s["seed"], "delta": va - vb})
            if d > 1e-9:
                wins += 1
            elif d < -1e-9:
                losses += 1
            else:
                ties += 1
        return {
            "vs": arm_b,
            "mean_delta": float(mean(x["delta"] for x in deltas)) if deltas else 0.0,
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "by_seed": deltas,
        }

    litmus_comparisons = {
        "arm4_vs_arm1_random_4op_v2": {
            "ab_pass_at_1": _head_to_head("arm4_trained_meta_v2", "arm1_random_4op_scaffold_v2", lambda r: r["heldout_macro_ab"]["pass_at_1"]),
            "domain_c_pass_at_1": _head_to_head("arm4_trained_meta_v2", "arm1_random_4op_scaffold_v2", lambda r: r["heldout_domain_c"]["pass_at_1"]),
            "domain_c_gold_prob": _head_to_head("arm4_trained_meta_v2", "arm1_random_4op_scaffold_v2", lambda r: r["heldout_domain_c"]["mean_gold_prob"]),
            "domain_c_brier": _head_to_head("arm4_trained_meta_v2", "arm1_random_4op_scaffold_v2", lambda r: r["heldout_domain_c"]["brier"], higher_better=False),
        },
        "arm4_vs_arm2_static_grpo": {
            "ab_pass_at_1": _head_to_head("arm4_trained_meta_v2", "arm2_static_grpo", lambda r: r["heldout_macro_ab"]["pass_at_1"]),
            "domain_c_pass_at_1": _head_to_head("arm4_trained_meta_v2", "arm2_static_grpo", lambda r: r["heldout_domain_c"]["pass_at_1"]),
            "domain_c_brier": _head_to_head("arm4_trained_meta_v2", "arm2_static_grpo", lambda r: r["heldout_domain_c"]["brier"], higher_better=False),
        },
        "arm4_vs_arm3_untrained_meta_v2": {
            "ab_pass_at_1": _head_to_head("arm4_trained_meta_v2", "arm3_untrained_meta_v2", lambda r: r["heldout_macro_ab"]["pass_at_1"]),
            "domain_c_pass_at_1": _head_to_head("arm4_trained_meta_v2", "arm3_untrained_meta_v2", lambda r: r["heldout_domain_c"]["pass_at_1"]),
            "domain_c_brier": _head_to_head("arm4_trained_meta_v2", "arm3_untrained_meta_v2", lambda r: r["heldout_domain_c"]["brier"], higher_better=False),
        },
        "arm4_vs_arm0_frozen": {
            "ab_pass_at_1": _head_to_head("arm4_trained_meta_v2", "arm0_frozen", lambda r: r["heldout_macro_ab"]["pass_at_1"]),
            "domain_c_pass_at_1": _head_to_head("arm4_trained_meta_v2", "arm0_frozen", lambda r: r["heldout_domain_c"]["pass_at_1"]),
            "domain_c_brier": _head_to_head("arm4_trained_meta_v2", "arm0_frozen", lambda r: r["heldout_domain_c"]["brier"], higher_better=False),
        },
    }

    n_eps = config.meta_episodes
    agg_curve = []
    for ep in range(n_eps):
        ep_rows = [s["meta_training"]["episode_curve"][ep] for s in ordered]
        ep_counts = {op: int(sum(r["action_counts"].get(op, 0) for r in ep_rows)) for op in op_keys}
        agg_curve.append(
            {
                "episode": ep,
                "acceptance_rate_mean": float(mean(r["acceptance_rate"] for r in ep_rows)),
                "mean_reward": float(mean(r["mean_reward"] for r in ep_rows)),
                "entropy_mean": float(mean(r["entropy"] for r in ep_rows)),
                "op_entropy_mean": float(mean(r["op_entropy"] for r in ep_rows)),
                "action_counts": ep_counts,
                "operator_distribution": {
                    op: float(mean(r["operator_distribution"].get(op, 0.0) for r in ep_rows))
                    for op in op_keys
                },
            }
        )

    pooled_meta_counts = {
        op: int(sum(s["meta_training"]["action_counts"].get(op, 0) for s in ordered))
        for op in op_keys
    }
    pooled_meta_ids = [idx for idx, op in enumerate(op_keys) for _ in range(pooled_meta_counts[op])]
    pooled_meta_ent = action_entropy_stats(pooled_meta_ids, OPERATOR_NAMES_V2)

    global_forwards = {
        "calls": int(sum(s["forward_budget_seed"]["total"]["calls"] for s in ordered)),
        "grad_enabled_calls": int(sum(s["forward_budget_seed"]["total"]["grad_enabled_calls"] for s in ordered)),
        "physical_tokens": int(sum(s["forward_budget_seed"]["total"]["physical_tokens"] for s in ordered)),
    }

    global_max_drift = float(
        max(
            [s["meta_training"]["max_rollback_weight_drift"] for s in ordered]
            + [arms_summary[a]["max_rollback_weight_drift"] for a in ARM_NAMES_V2]
        )
    )

    return {
        "protocol": {
            **asdict(config),
            "operator_pool_v2": list(OPERATOR_NAMES_V2),
            "companion_sparc_calibration": True,
            "threshold_calibration_note": (
                f"min_gold_prob_gain={config.min_gold_prob_gain:.5f} ({config.min_gold_prob_gain / 5e-5:.1f}x above V1's 5e-5 noise floor), "
                f"calibrated from V1 real Qwen3.5-0.8B logs where genuine CISPO/CW-NSR updates produce "
                f"delta_gold_prob in [1.5e-4, 3e-3] while pure SPARC calibration produces 0.00000."
            ),
        },
        "tasks_manifest": tasks_manifest,
        "safety_and_integrity_gates": {
            "zero_overlap_13_splits_verified": bool(tasks_manifest.get("zero_overlap_verified", False)),
            "all_rollbacks_bit_exact": all(arms_summary[a]["all_rollbacks_bit_exact"] for a in ARM_NAMES_V2),
            "max_rollback_weight_drift": global_max_drift,
            "zero_drift_verified": global_max_drift == 0.0,
            "accept_bonus_is_zero": config.accept_bonus == 0.0,
            "sparc_excluded_from_rl_action_pool": "FormulaGate_SPARC_Calib" not in OPERATOR_NAMES_V2,
        },
        "meta_training_aggregate": {
            "all_seeds_phi_updated": all(s["meta_training"]["phi_updated_by_rl"] for s in ordered),
            "controller_parameter_bytes": ordered[0]["meta_training"]["controller_parameter_bytes"],
            "under_16kb_verified": all(s["meta_training"]["under_16kb_verified"] for s in ordered),
            "action_counts": pooled_meta_counts,
            "overall_operator_distribution": pooled_meta_ent["operator_distribution"],
            "action_entropy_nats": pooled_meta_ent["action_entropy_nats"],
            "action_entropy_normalized": pooled_meta_ent["action_entropy_normalized"],
            "episode_curve": agg_curve,
        },
        "five_arm_table": arms_summary,
        "litmus_comparisons": litmus_comparisons,
        "v1_vs_v2_comparison": build_v1_vs_v2_comparison(arms_summary, v1_results_path=v1_results_path),
        "forward_budget_global": global_forwards,
        "by_seed": ordered,
    }
