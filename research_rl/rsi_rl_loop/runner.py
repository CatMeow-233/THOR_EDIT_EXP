"""Fair 5-arm equal-budget RSI-RL benchmark runner on real offline Qwen3.5-0.8B."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
import math
from statistics import mean, pstdev
from time import perf_counter
from typing import Callable, Sequence

import torch

from research_rl.blackbox_tlc_nsr.qwen_experts import QwenRuntime

from .channels import (
    EditableQwenSystem,
    ForwardBudgetTracker,
    evaluate_lm_nll,
    generate_with_confidence,
)
from .diagnostics import (
    NegativeRepulsionArchive,
    compute_calibration_metrics,
    confidence_only_top_k,
    extract_diagnostic_state,
)
from .meta_controller import MetaRLTrainer, MetaSelfEditPolicy, MetaTransition
from .operators import (
    OPERATOR_NAMES,
    STEP_MULTIPLIERS,
    build_adafactor_autoclip,
    build_zero_probe_watchdog,
    execute_operator,
    execute_single_static_grpo,
    optimizer_persistent_bytes,
)
from .scaffolding import QwenAIScaffoldingGuard
from .tasks import RSITask, audit_task_partitions, build_rsi_tasks, verify_task_answer


ARM_NAMES = (
    "frozen_qwen_base",
    "random_swe_with_scaffolding",
    "single_static_rl_grpo",
    "untrained_heuristic_rsi",
    "trained_fullstack_rsi_rl",
)


@dataclass(frozen=True)
class RSILoopConfig:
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
    min_improvement: float = 5e-5

    @classmethod
    def for_mode(cls, *, quick: bool) -> "RSILoopConfig":
        if quick:
            return cls(
                quick=True,
                meta_episodes=4,
                meta_rounds_per_episode=3,
                eval_rounds_ab=3,
                eval_rounds_c=3,
            )
        return cls(quick=False)


def _op_distribution(op_ids: Sequence[int]) -> dict[str, float]:
    total = len(op_ids)
    counts = Counter(int(i) for i in op_ids)
    return {
        name: (counts.get(idx, 0) / total if total else 0.0)
        for idx, name in enumerate(OPERATOR_NAMES)
    }


@torch.no_grad()
def evaluate_heldout_split(
    system: EditableQwenSystem,
    tasks: Sequence[RSITask],
    *,
    max_new_tokens: int = 10,
    seed: int = 0,
) -> dict:
    """Evaluate Pass@1 (greedy), Pass@4 (sampled), ECE, Brier, format_ok, garbled on untouched heldout."""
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
    )
    greedy_verdicts = [verify_task_answer(tasks[g.prompt_index], g.text) for g in greedy]
    greedy_corrects = [int(v["correct"]) for v in greedy_verdicts]
    greedy_confs = [float(g.calibrated_confidence) for g in greedy]
    calib = compute_calibration_metrics(greedy_confs, greedy_corrects)
    format_rate = sum(int(v["format_ok"]) for v in greedy_verdicts) / max(len(greedy_verdicts), 1)
    garbled_rate = sum(int(v["garbled"]) for v in greedy_verdicts) / max(len(greedy_verdicts), 1)

    sampled = generate_with_confidence(
        system.runtime,
        system.sparc_head,
        prompts,
        draws=4,
        max_new_tokens=max_new_tokens,
        temperature=0.8,
        seed=seed + 777,
        use_cache=True,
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
        "ece": float(calib["ece"]),
        "brier": float(calib["brier"]),
        "mean_confidence": float(calib["mean_confidence"]),
        "calibration_gap": float(calib["calibration_gap"]),
        "format_ok_rate": float(format_rate),
        "garbled_rate": float(garbled_rate),
    }


def _run_self_edit_session(
    system: EditableQwenSystem,
    support_tasks: Sequence[RSITask],
    guard: QwenAIScaffoldingGuard,
    *,
    arm: str,
    rounds: int,
    config: RSILoopConfig,
    seed: int,
    policy: MetaSelfEditPolicy | None = None,
    deterministic_policy: bool = False,
    collect_transitions: bool = False,
    tracker: ForwardBudgetTracker | None = None,
    phase_prefix: str = "session",
) -> tuple[dict, list[MetaTransition]]:
    """Run R rounds of self-editing for a given arm under identical scaffolding & budget."""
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
    watchdog_rejects = 0
    watchdog_steps = 0
    all_bit_exact = True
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

        # 1. Extract multi-source diagnostics strictly on dev_support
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

        # 2. Choose (blocks, op, step_tier) according to the arm
        if arm == "single_static_rl_grpo":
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
            if arm == "random_swe_with_scaffolding":
                perm = torch.randperm(system.num_blocks, generator=rng)[:config.top_k_channels].tolist()
                selected_blocks = [int(i) for i in perm]
                op_id = int(torch.randint(0, len(OPERATOR_NAMES), (1,), generator=rng).item())
                step_tier = int(torch.randint(0, len(STEP_MULTIPLIERS), (1,), generator=rng).item())
            elif arm == "untrained_heuristic_rsi":
                # Arm 3: confidence-only localization + untrained initial policy pi_phi0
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
            elif arm == "trained_fullstack_rsi_rl":
                assert policy is not None
                with torch.no_grad():
                    action = policy.act(
                        diag.block_features,
                        diag.global_features,
                        top_k=config.top_k_channels,
                        deterministic=False,
                        policy_temperature=(0.5 if deterministic_policy else 1.0),
                        rng=rng,
                    )
                selected_blocks = action.block_indices
                op_id = action.op_id
                step_tier = action.step_tier
            else:
                raise ValueError(f"Unsupported self-edit arm: {arm}")

            op_ids_chosen.append(op_id)
            if tracker is not None:
                with tracker.phase(f"{phase_prefix}/operator"):
                    outcome = execute_operator(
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
                outcome = execute_operator(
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

        # Update sensitivity tracker on touched blocks
        for b in selected_blocks:
            recent_sens[b] = 0.5 * recent_sens[b] + 0.5 * float(outcome.param_delta_norm)

        # 3. External Read-Only AIScaffoldingGuard Audit & Bit-Exact Rollback
        if not outcome.executed:
            verdict_decision = "noop_rejected"
            accepted = False
            net_gain = 0.0
            meta_reward = -0.35
            bit_exact = system.restore_snapshot(snap, optimizer=optimizer)
            all_bit_exact = all_bit_exact and bit_exact
            rollback_count += 1
            if op_id >= 0:
                repulsion.record_rejection(selected_blocks, op_id)
        else:
            # Arm 2 uses the same old-domain NLL & garbled/anti-cheat protection (without cherry-picking dev_verify gain)
            req_imp = arm != "single_static_rl_grpo"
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
            if accepted:
                accepted_count += 1
                total_net_gain += net_gain
                current_audit = verdict.audit_after
            else:
                rollback_count += 1
                if verdict.decision == "cheat_blocked":
                    cheat_blocked_count += 1
                elif verdict.decision == "nll_blocked":
                    nll_blocked_count += 1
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
                "net_gain": float(net_gain),
                "meta_reward": float(meta_reward),
                "verify_acc": float(current_audit.accuracy),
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

    opt_bytes = optimizer_persistent_bytes(optimizer)
    summary = {
        "arm": arm,
        "rounds": rounds,
        "accepted": accepted_count,
        "acceptance_rate": accepted_count / max(rounds, 1),
        "rollbacks": rollback_count,
        "cheat_blocked": cheat_blocked_count,
        "nll_blocked": nll_blocked_count,
        "all_rollbacks_bit_exact": all_bit_exact,
        "watchdog_rejects": watchdog_rejects,
        "total_verify_net_gain": float(total_net_gain),
        "mean_net_gain_per_attempt": float(total_net_gain / max(rounds, 1)),
        "operator_distribution": _op_distribution(op_ids_chosen) if op_ids_chosen else {},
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


def run_seed(
    runtime: QwenRuntime,
    tasks: dict[str, tuple[RSITask, ...]],
    *,
    seed: int,
    config: RSILoopConfig,
    log: Callable[[str], None] | None = None,
) -> dict:
    """Run complete Meta-RL training + 5-arm fair evaluation (A+B & unseen Domain C) for one seed."""
    def _emit(msg: str) -> None:
        if log is not None:
            log(f"[seed={seed}] {msg}")

    seed_start = perf_counter()
    tracker = ForwardBudgetTracker(runtime.model)
    system = EditableQwenSystem(runtime, rank=config.rank, alpha=config.alpha, seed=seed)

    try:
        # Capture exact initial pristine editable state (identical starting point for every arm!)
        pristine_snap = system.capture_snapshot(optimizer=None)
        init_policy = MetaSelfEditPolicy(seed=seed)
        trained_policy = deepcopy(init_policy)
        phi0_sha = init_policy.fingerprint()
        meta_trainer = MetaRLTrainer(trained_policy, lr=2e-2, entropy_coef=0.03)

        # =====================================================================
        # PHASE 1: Outer Meta-RL Training of pi_phi on Domain A+B ONLY!
        # Strictly NEVER touches dev_verify, heldout_test, or Domain C!
        # =====================================================================
        _emit(
            f"Phase 1: Meta-RL training pi_phi ({trained_policy.parameter_bytes()} bytes < 16 KB) "
            f"for {config.meta_episodes} episodes x {config.meta_rounds_per_episode} rounds on Domain A+B only"
        )
        meta_train_pool = list(tasks["meta_train_a"]) + list(tasks["meta_train_b"])
        meta_rng = torch.Generator(device="cpu").manual_seed(seed + 9001)
        meta_curve: list[dict] = []
        meta_all_ops: list[int] = []

        for ep in range(config.meta_episodes):
            # Restore exact pristine adapter state at start of each episode
            restored = system.restore_snapshot(pristine_snap)
            if not restored:
                raise RuntimeError("Failed to restore pristine snapshot before meta-RL episode")
            perm = torch.randperm(len(meta_train_pool), generator=meta_rng).tolist()
            # Disjoint episode support & episode verify slices drawn strictly from meta_train_pool
            ep_sup_n = 4 if config.quick else 6
            ep_ver_n = 4 if config.quick else 6
            ep_support = [meta_train_pool[i] for i in perm[:ep_sup_n]]
            ep_verify = [meta_train_pool[i] for i in perm[ep_sup_n:ep_sup_n + ep_ver_n]]
            ep_guard = QwenAIScaffoldingGuard(
                ep_verify,
                tasks["lm_dev"],
                max_lm_nll_degradation=config.max_lm_nll_degradation,
                max_brier_degradation=config.max_brier_degradation,
                calibration_threshold=config.calibration_threshold,
                min_improvement=config.min_improvement,
                max_new_tokens=config.max_new_tokens,
            )
            ep_summary, transitions = _run_self_edit_session(
                system,
                ep_support,
                ep_guard,
                arm="trained_fullstack_rsi_rl",
                rounds=config.meta_rounds_per_episode,
                config=config,
                seed=seed * 1000 + ep * 37,
                policy=trained_policy,
                deterministic_policy=False,
                collect_transitions=True,
                tracker=tracker,
                phase_prefix=f"meta_train/ep{ep}",
            )
            upd = meta_trainer.update(transitions)
            ep_ops = [t.op_id for t in transitions]
            meta_all_ops.extend(ep_ops)
            meta_curve.append(
                {
                    "episode": ep,
                    "acceptance_rate": ep_summary["acceptance_rate"],
                    "mean_net_gain_per_attempt": ep_summary["mean_net_gain_per_attempt"],
                    "mean_reward": upd["mean_reward"],
                    "entropy": upd["entropy"],
                    "phi_delta_norm": upd["phi_delta_norm"],
                    "operator_distribution": _op_distribution(ep_ops),
                    "wall_seconds": ep_summary["wall_seconds"],
                }
            )
            _emit(
                f"  meta ep={ep}: acc_rate={ep_summary['acceptance_rate']:.2f}, "
                f"gain/try={ep_summary['mean_net_gain_per_attempt']:+.4f}, "
                f"reward={upd['mean_reward']:+.3f}, ent={upd['entropy']:.2f}"
            )

        phi_star_sha = trained_policy.fingerprint()
        phi_changed = phi_star_sha != phi0_sha

        # =====================================================================
        # PHASE 2: Fair 5-Arm Equal-Budget Evaluation on Domain A+B & Unseen Domain C
        # =====================================================================
        dev_support_ab = list(tasks["dev_support_a"]) + list(tasks["dev_support_b"])
        dev_verify_ab = list(tasks["dev_verify_a"]) + list(tasks["dev_verify_b"])
        guard_ab = QwenAIScaffoldingGuard(
            dev_verify_ab,
            tasks["lm_dev"],
            max_lm_nll_degradation=config.max_lm_nll_degradation,
            max_brier_degradation=config.max_brier_degradation,
            calibration_threshold=config.calibration_threshold,
            min_improvement=config.min_improvement,
            max_new_tokens=config.max_new_tokens,
        )
        guard_c = QwenAIScaffoldingGuard(
            tasks["domain_c_verify"],
            tasks["lm_dev"],
            max_lm_nll_degradation=config.max_lm_nll_degradation,
            max_brier_degradation=config.max_brier_degradation,
            calibration_threshold=config.calibration_threshold,
            min_improvement=config.min_improvement,
            max_new_tokens=config.max_new_tokens,
        )
        # Enforce strict disjointness from held-out tests as well
        guard_ab.assert_disjoint(list(tasks["test_a"]) + list(tasks["test_b"]) + list(tasks["domain_c_test"]))
        guard_c.assert_disjoint(list(tasks["domain_c_support"]) + list(tasks["domain_c_test"]))

        arms_report: dict[str, dict] = {}
        for arm in ARM_NAMES:
            _emit(f"Phase 2: Evaluating arm={arm}")
            arm_start = perf_counter()
            arm_fw0 = tracker.snapshot_counts()

            # ---- (1) Domain A+B self-edit & held-out evaluation ----
            assert system.restore_snapshot(pristine_snap), f"Pristine restore failed before {arm} AB"
            assert system.capture_snapshot().fingerprint == pristine_snap.fingerprint

            if arm == "frozen_qwen_base":
                ab_session = {
                    "arm": arm,
                    "rounds": 0,
                    "accepted": 0,
                    "acceptance_rate": 0.0,
                    "rollbacks": 0,
                    "cheat_blocked": 0,
                    "nll_blocked": 0,
                    "all_rollbacks_bit_exact": True,
                    "watchdog_rejects": 0,
                    "total_verify_net_gain": 0.0,
                    "mean_net_gain_per_attempt": 0.0,
                    "operator_distribution": {},
                    "optimizer_persistent_bytes": 0,
                    "channel_bytes": 0,
                    "sparc_bytes": 0,
                    "wall_seconds": 0.0,
                    "round_logs": [],
                }
            else:
                pol = init_policy if arm == "untrained_heuristic_rsi" else (
                    trained_policy if arm == "trained_fullstack_rsi_rl" else None
                )
                ab_session, _ = _run_self_edit_session(
                    system,
                    dev_support_ab,
                    guard_ab,
                    arm=arm,
                    rounds=config.eval_rounds_ab,
                    config=config,
                    seed=seed * 10000 + 100,
                    policy=pol,
                    deterministic_policy=(arm == "trained_fullstack_rsi_rl"),
                    collect_transitions=False,
                    tracker=tracker,
                    phase_prefix=f"eval_ab/{arm}",
                )

            with tracker.phase(f"heldout_ab/{arm}"):
                test_a_eval = evaluate_heldout_split(system, tasks["test_a"], max_new_tokens=config.max_new_tokens, seed=seed)
                test_b_eval = evaluate_heldout_split(system, tasks["test_b"], max_new_tokens=config.max_new_tokens, seed=seed + 11)
                lm_test_ab = evaluate_lm_nll(system.runtime, tasks["lm_test"])

            macro_ab_p1 = 0.5 * (test_a_eval["pass_at_1"] + test_b_eval["pass_at_1"])
            macro_ab_p4 = 0.5 * (test_a_eval["pass_at_4"] + test_b_eval["pass_at_4"])
            macro_ab_ece = 0.5 * (test_a_eval["ece"] + test_b_eval["ece"])
            macro_ab_brier = 0.5 * (test_a_eval["brier"] + test_b_eval["brier"])
            macro_ab_fmt = 0.5 * (test_a_eval["format_ok_rate"] + test_b_eval["format_ok_rate"])
            macro_ab_garbled = 0.5 * (test_a_eval["garbled_rate"] + test_b_eval["garbled_rate"])

            # ---- (2) Unseen OOD Domain C zero-shot meta-transfer self-edit & held-out evaluation ----
            # Reset to exact pristine model weights so Domain C measures pure cross-domain RSI transfer!
            assert system.restore_snapshot(pristine_snap), f"Pristine restore failed before {arm} Domain C"
            if arm == "frozen_qwen_base":
                c_session = dict(ab_session)
            else:
                pol = init_policy if arm == "untrained_heuristic_rsi" else (
                    trained_policy if arm == "trained_fullstack_rsi_rl" else None
                )
                c_session, _ = _run_self_edit_session(
                    system,
                    tasks["domain_c_support"],
                    guard_c,
                    arm=arm,
                    rounds=config.eval_rounds_c,
                    config=config,
                    seed=seed * 10000 + 500,
                    policy=pol,
                    deterministic_policy=(arm == "trained_fullstack_rsi_rl"),
                    collect_transitions=False,
                    tracker=tracker,
                    phase_prefix=f"eval_c/{arm}",
                )

            with tracker.phase(f"heldout_c/{arm}"):
                test_c_eval = evaluate_heldout_split(
                    system, tasks["domain_c_test"], max_new_tokens=config.max_new_tokens, seed=seed + 23
                )
                lm_test_c = evaluate_lm_nll(system.runtime, tasks["lm_test"])

            arm_fw1 = tracker.snapshot_counts()
            ctrl_bytes = (
                trained_policy.parameter_bytes()
                if arm in ("untrained_heuristic_rsi", "trained_fullstack_rsi_rl")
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
                "heldout_macro_ab": {
                    "pass_at_1": float(macro_ab_p1),
                    "pass_at_4": float(macro_ab_p4),
                    "ece": float(macro_ab_ece),
                    "brier": float(macro_ab_brier),
                    "format_ok_rate": float(macro_ab_fmt),
                    "garbled_rate": float(macro_ab_garbled),
                    "lm_test_nll": float(lm_test_ab),
                },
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
                f"  arm={arm}: AB P@1={macro_ab_p1:.3f} P@4={macro_ab_p4:.3f} Brier={macro_ab_brier:.3f} | "
                f"OOD-C P@1={test_c_eval['pass_at_1']:.3f} P@4={test_c_eval['pass_at_4']:.3f} "
                f"C-AccRate={c_session['acceptance_rate']:.2f} LM-NLL={lm_test_c:.3f}"
            )

        # Verify native Qwen remained 100% frozen throughout
        freeze_audit = system.assert_native_frozen()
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
            "overall_operator_distribution": _op_distribution(meta_all_ops),
            "episode_curve": meta_curve,
            "first_half_accept_rate": mean(r["acceptance_rate"] for r in meta_curve[:max(1, len(meta_curve) // 2)]),
            "second_half_accept_rate": mean(r["acceptance_rate"] for r in meta_curve[len(meta_curve) // 2:]),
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


def summarize_seeds(seed_rows: Sequence[dict], *, config: RSILoopConfig, tasks_manifest: dict) -> dict:
    """Aggregate multi-seed 5-arm tables, meta-training curves, and honest win/tie/loss verdicts."""
    ordered = sorted(seed_rows, key=lambda r: r["seed"])
    arms_summary: dict[str, dict] = {}
    for arm in ARM_NAMES:
        rows = [s["arms"][arm] for s in ordered]
        op_keys = list(OPERATOR_NAMES)
        ab_op_dist = {
            k: float(mean(r["domain_ab_session"]["operator_distribution"].get(k, 0.0) for r in rows))
            for k in op_keys
        }
        c_op_dist = {
            k: float(mean(r["domain_c_session"]["operator_distribution"].get(k, 0.0) for r in rows))
            for k in op_keys
        }
        arms_summary[arm] = {
            "seed_count": len(rows),
            "ab_pass_at_1": _agg([r["heldout_macro_ab"]["pass_at_1"] for r in rows]),
            "ab_pass_at_4": _agg([r["heldout_macro_ab"]["pass_at_4"] for r in rows]),
            "ab_ece": _agg([r["heldout_macro_ab"]["ece"] for r in rows]),
            "ab_brier": _agg([r["heldout_macro_ab"]["brier"] for r in rows]),
            "ab_format_ok_rate": _agg([r["heldout_macro_ab"]["format_ok_rate"] for r in rows]),
            "ab_garbled_rate": _agg([r["heldout_macro_ab"]["garbled_rate"] for r in rows]),
            "ab_lm_test_nll": _agg([r["heldout_macro_ab"]["lm_test_nll"] for r in rows]),
            "ab_acceptance_rate": _agg([r["domain_ab_session"]["acceptance_rate"] for r in rows]),
            "ab_net_gain_per_attempt": _agg([r["domain_ab_session"]["mean_net_gain_per_attempt"] for r in rows]),
            "domain_c_pass_at_1": _agg([r["heldout_domain_c"]["pass_at_1"] for r in rows]),
            "domain_c_pass_at_4": _agg([r["heldout_domain_c"]["pass_at_4"] for r in rows]),
            "domain_c_ece": _agg([r["heldout_domain_c"]["ece"] for r in rows]),
            "domain_c_brier": _agg([r["heldout_domain_c"]["brier"] for r in rows]),
            "domain_c_format_ok_rate": _agg([r["heldout_domain_c"]["format_ok_rate"] for r in rows]),
            "domain_c_garbled_rate": _agg([r["heldout_domain_c"]["garbled_rate"] for r in rows]),
            "domain_c_lm_test_nll": _agg([r["heldout_domain_c"]["lm_test_nll"] for r in rows]),
            "domain_c_acceptance_rate": _agg([r["domain_c_session"]["acceptance_rate"] for r in rows]),
            "domain_c_net_gain_per_attempt": _agg([r["domain_c_session"]["mean_net_gain_per_attempt"] for r in rows]),
            "all_rollbacks_bit_exact": all(
                r["domain_ab_session"]["all_rollbacks_bit_exact"]
                and r["domain_c_session"]["all_rollbacks_bit_exact"]
                for r in rows
            ),
            "persistent_state_bytes": _agg([r["persistent_state_bytes"]["total_bytes"] for r in rows]),
            "forward_calls": _agg([r["forward_budget"]["calls"] for r in rows]),
            "grad_enabled_calls": _agg([r["forward_budget"]["grad_enabled_calls"] for r in rows]),
            "wall_seconds": _agg([r["wall_seconds"] for r in rows]),
            "ab_operator_distribution": ab_op_dist,
            "domain_c_operator_distribution": c_op_dist,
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
        "arm4_vs_arm1_random_scaffolding": {
            "ab_pass_at_1": _head_to_head("trained_fullstack_rsi_rl", "random_swe_with_scaffolding", lambda r: r["heldout_macro_ab"]["pass_at_1"]),
            "ab_brier": _head_to_head("trained_fullstack_rsi_rl", "random_swe_with_scaffolding", lambda r: r["heldout_macro_ab"]["brier"], higher_better=False),
            "domain_c_pass_at_1": _head_to_head("trained_fullstack_rsi_rl", "random_swe_with_scaffolding", lambda r: r["heldout_domain_c"]["pass_at_1"]),
            "domain_c_brier": _head_to_head("trained_fullstack_rsi_rl", "random_swe_with_scaffolding", lambda r: r["heldout_domain_c"]["brier"], higher_better=False),
            "domain_c_acceptance_rate": _head_to_head("trained_fullstack_rsi_rl", "random_swe_with_scaffolding", lambda r: r["domain_c_session"]["acceptance_rate"]),
        },
        "arm4_vs_arm2_single_grpo": {
            "ab_pass_at_1": _head_to_head("trained_fullstack_rsi_rl", "single_static_rl_grpo", lambda r: r["heldout_macro_ab"]["pass_at_1"]),
            "ab_brier": _head_to_head("trained_fullstack_rsi_rl", "single_static_rl_grpo", lambda r: r["heldout_macro_ab"]["brier"], higher_better=False),
            "domain_c_pass_at_1": _head_to_head("trained_fullstack_rsi_rl", "single_static_rl_grpo", lambda r: r["heldout_domain_c"]["pass_at_1"]),
            "domain_c_brier": _head_to_head("trained_fullstack_rsi_rl", "single_static_rl_grpo", lambda r: r["heldout_domain_c"]["brier"], higher_better=False),
        },
        "arm4_vs_arm3_untrained_pi0": {
            "ab_pass_at_1": _head_to_head("trained_fullstack_rsi_rl", "untrained_heuristic_rsi", lambda r: r["heldout_macro_ab"]["pass_at_1"]),
            "ab_brier": _head_to_head("trained_fullstack_rsi_rl", "untrained_heuristic_rsi", lambda r: r["heldout_macro_ab"]["brier"], higher_better=False),
            "domain_c_pass_at_1": _head_to_head("trained_fullstack_rsi_rl", "untrained_heuristic_rsi", lambda r: r["heldout_domain_c"]["pass_at_1"]),
            "domain_c_brier": _head_to_head("trained_fullstack_rsi_rl", "untrained_heuristic_rsi", lambda r: r["heldout_domain_c"]["brier"], higher_better=False),
            "domain_c_acceptance_rate": _head_to_head("trained_fullstack_rsi_rl", "untrained_heuristic_rsi", lambda r: r["domain_c_session"]["acceptance_rate"]),
        },
        "arm4_vs_arm0_frozen_base": {
            "ab_pass_at_1": _head_to_head("trained_fullstack_rsi_rl", "frozen_qwen_base", lambda r: r["heldout_macro_ab"]["pass_at_1"]),
            "ab_brier": _head_to_head("trained_fullstack_rsi_rl", "frozen_qwen_base", lambda r: r["heldout_macro_ab"]["brier"], higher_better=False),
            "domain_c_pass_at_1": _head_to_head("trained_fullstack_rsi_rl", "frozen_qwen_base", lambda r: r["heldout_domain_c"]["pass_at_1"]),
            "domain_c_brier": _head_to_head("trained_fullstack_rsi_rl", "frozen_qwen_base", lambda r: r["heldout_domain_c"]["brier"], higher_better=False),
        },
    }

    # Aggregate meta-training curve across seeds
    n_eps = config.meta_episodes
    agg_curve = []
    for ep in range(n_eps):
        ep_rows = [s["meta_training"]["episode_curve"][ep] for s in ordered]
        agg_curve.append(
            {
                "episode": ep,
                "acceptance_rate_mean": float(mean(r["acceptance_rate"] for r in ep_rows)),
                "mean_net_gain_per_attempt": float(mean(r["mean_net_gain_per_attempt"] for r in ep_rows)),
                "mean_reward": float(mean(r["mean_reward"] for r in ep_rows)),
                "entropy_mean": float(mean(r["entropy"] for r in ep_rows)),
                "operator_distribution": {
                    op: float(mean(r["operator_distribution"].get(op, 0.0) for r in ep_rows))
                    for op in OPERATOR_NAMES
                },
            }
        )

    global_forwards = {
        "calls": int(sum(s["forward_budget_seed"]["total"]["calls"] for s in ordered)),
        "grad_enabled_calls": int(sum(s["forward_budget_seed"]["total"]["grad_enabled_calls"] for s in ordered)),
        "physical_tokens": int(sum(s["forward_budget_seed"]["total"]["physical_tokens"] for s in ordered)),
    }

    return {
        "protocol": asdict(config),
        "tasks_manifest": tasks_manifest,
        "meta_training_aggregate": {
            "all_seeds_phi_updated": all(s["meta_training"]["phi_updated_by_rl"] for s in ordered),
            "controller_parameter_bytes": ordered[0]["meta_training"]["controller_parameter_bytes"],
            "under_16kb_verified": all(s["meta_training"]["under_16kb_verified"] for s in ordered),
            "overall_operator_distribution": {
                op: float(mean(s["meta_training"]["overall_operator_distribution"].get(op, 0.0) for s in ordered))
                for op in OPERATOR_NAMES
            },
            "episode_curve": agg_curve,
        },
        "five_arm_table": arms_summary,
        "litmus_comparisons": litmus_comparisons,
        "forward_budget_global": global_forwards,
        "by_seed": ordered,
    }
