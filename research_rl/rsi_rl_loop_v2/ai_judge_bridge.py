"""Zero-leakage Blind AI Judge bridge for Arm 5 (pure_ai_judge_rsi) on real Qwen3.5-0.8B.

Design invariants:
  1. Zero Ground-Truth Leakage during Arm 5 training & Domain C self-evolution:
     - All support tasks passed to diagnostics & operators have `answer=""` redacted structurally.
     - Support pseudo-rewards come strictly from label-free syntax validity + majority-vote
       self-consistency across rollout draws (ZERO access to `t.answer`).
     - Companion SPARC calibration is strictly disabled (`companion_sparc_enabled=False`).
     - Verification proposals (`proposal.json`) contain ONLY raw prompts, greedy `output_before` /
       `output_after` (max_new_tokens=48), model-only unlabeled self-confidence & token entropy,
       and 2 fixed LM fluency continuations (`completion_before` / `completion_after`).
     - `assert_blind_proposal_clean()` recursively audits every proposal before disk write and
       raises `BlindLeakageError` if any ground-truth, oracle, metric, or operator-name field appears.
  2. Hidden Oracle Shadow Audit:
     - Computes shadow V2 verifier metrics in memory (never influencing weights, decisions, or stdout)
       and stores them zlib+base64-packed in `<state-dir>/.hidden_shadow_audit.bin`.
     - Unsealed ONLY in `--phase finalize` alongside frozen held-out ground-truth test evaluation.
  3. Lightweight state persistence & single-process commit+propose:
     - Only editable channel tensors + optimizer + <16KB meta-policy (~1-4 MB total) are saved;
       the 1.6 GB Qwen base weights are never dumped to disk.
"""

from __future__ import annotations

import base64
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean, pstdev
from time import perf_counter
from typing import Any, Sequence
import unicodedata
import zlib

import torch

from network.formula.ticket import count_hooks
from research_rl.blackbox_tlc_nsr.qwen_experts import QwenRuntime
from research_rl.rsi_rl_loop.channels import (
    EditableQwenSystem,
    RSISnapshot,
    evaluate_lm_nll,
    generate_with_confidence,
)
from research_rl.rsi_rl_loop.diagnostics import DiagnosticState, NegativeRepulsionArchive
from research_rl.rsi_rl_loop.tasks import RSITask, audit_task_partitions, build_rsi_tasks

from .guards import ROOT
from .meta_controller import (
    MetaRLTrainerV2,
    MetaSelfEditPolicyV2,
    MetaTransition,
    action_entropy_stats,
)
from .operators import (
    COMPANION_CALIB_NAME,
    OPERATOR_NAMES_V2,
    build_adafactor_autoclip,
    build_zero_probe_watchdog,
    execute_operator_v2,
)
from .runner import RSILoopV2Config, evaluate_heldout_split_v2
from .scaffolding import QwenAIScaffoldingGuardV2, max_snapshot_weight_drift


BLIND_PROPOSAL_MAX_NEW_TOKENS = 48
BLIND_VERIFY_LIMIT = 6
BLIND_LM_PROBE_COUNT = 2
BLIND_LM_PREFIX_CHARS = 140

FORBIDDEN_PROPOSAL_KEY_TOKENS = (
    "answer",
    "gold",
    "expected",
    "target",
    "ground_truth",
    "exact_match",
    "gold_prob",
    "brier",
    "lm_nll",
    "nll",
    "true_delta",
    "oracle",
    "operator_name",
    "op_name",
    "op_id",
    "correct",
    "accuracy",
    "ece",
    "shadow",
    "verifier_score",
)

FORBIDDEN_OPERATOR_STRINGS = tuple(OPERATOR_NAMES_V2) + (COMPANION_CALIB_NAME, "Standard_GRPO_Full")

_INT_RE = re.compile(r"(-?(?:0|[1-9][0-9]{0,6}))", re.ASCII)
_STATE_RE = re.compile(r"([ABCD])", re.ASCII)
_BOOL_RE = re.compile(r"(TRUE|FALSE)", re.ASCII)


class BlindLeakageError(RuntimeError):
    """Raised immediately if any ground-truth, oracle, or operator-name info leaks into a blind proposal."""


def redact_task_for_blind_arm(task: RSITask) -> RSITask:
    """Return a structurally redacted copy of RSITask with answer='' so t.answer cannot be read."""
    return RSITask(
        id=task.id,
        domain=task.domain,
        split=task.split,
        prompt=task.prompt,
        answer="",
        answer_style=task.answer_style,
        content=task.content,
        source=task.source,
    )


def _syntax_only_parse(answer_style: str, text: str) -> tuple[bool, bool, str | None]:
    """Check strict ASCII format grammar without reading any ground-truth answer."""
    garbled = any(
        ch == "\ufffd" or (unicodedata.category(ch).startswith("C") and ch not in "\r\n\t")
        for ch in text
    )
    stripped = text.strip(" \t\r\n.")
    if garbled:
        return False, True, None
    if answer_style == "int":
        m = _INT_RE.fullmatch(stripped)
        return (m is not None), False, (str(int(m.group(1))) if m else None)
    if answer_style == "state":
        m = _STATE_RE.fullmatch(stripped.upper())
        return (m is not None), False, (m.group(1) if m else None)
    if answer_style == "bool":
        m = _BOOL_RE.fullmatch(stripped.upper())
        return (m is not None), False, (m.group(1) if m else None)
    return True, False, stripped


def assert_blind_proposal_clean(proposal: dict[str, Any]) -> None:
    """Recursively verify a blind proposal contains ZERO ground-truth, oracle, or operator-name leaks."""
    if not isinstance(proposal, dict):
        raise BlindLeakageError("Blind proposal must be a JSON object")

    # Keys whose string values are legitimate raw task prompts or model-generated text
    raw_text_keys = {"prompt", "output_before", "output_after", "prefix", "completion_before", "completion_after", "instructions"}

    def _walk(obj: Any, path: str, parent_key: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                k_low = str(k).lower()
                for forbidden in FORBIDDEN_PROPOSAL_KEY_TOKENS:
                    if forbidden in k_low:
                        raise BlindLeakageError(
                            f"Forbidden ground-truth/oracle key '{k}' (matched '{forbidden}') at {path}.{k}"
                        )
                _walk(v, f"{path}.{k}", k_low)
        elif isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                _walk(item, f"{path}[{idx}]", parent_key)
        elif isinstance(obj, str):
            if parent_key not in raw_text_keys:
                for op_str in FORBIDDEN_OPERATOR_STRINGS:
                    if op_str.lower() in obj.lower():
                        raise BlindLeakageError(
                            f"Operator name '{op_str}' leaked in metadata field {path}: {obj!r}"
                        )

    _walk(proposal, "$", "")

    edit_id = proposal.get("edit_id")
    if not isinstance(edit_id, str) or not edit_id.startswith("edit_"):
        raise BlindLeakageError(f"Blind proposal must have opaque edit_id starting with 'edit_', got {edit_id!r}")
    if "verify_items" not in proposal or not isinstance(proposal["verify_items"], list) or not proposal["verify_items"]:
        raise BlindLeakageError("Blind proposal must include nonempty verify_items")
    if "lm_fluency_probes" not in proposal or not isinstance(proposal["lm_fluency_probes"], list) or not proposal["lm_fluency_probes"]:
        raise BlindLeakageError("Blind proposal must include nonempty lm_fluency_probes")


@torch.no_grad()
def extract_blind_diagnostic_state(
    system: EditableQwenSystem,
    blind_support_tasks: Sequence[RSITask],
    *,
    draws: int = 4,
    max_new_tokens: int = 10,
    temperature: float = 0.85,
    seed: int = 0,
    repulsion_archive: NegativeRepulsionArchive | None = None,
    recent_sensitivities: Sequence[float] | None = None,
    optimizer_norm_scale: float = 0.0,
    watchdog_reject_rate: float = 0.0,
    recent_accept_rate: float = 0.5,
) -> DiagnosticState:
    """100% label-free diagnostic extraction using self-consistency & syntax validity (ZERO t.answer!)."""
    # Structural safety check: refuse any non-empty ground-truth answer!
    for t in blind_support_tasks:
        if t.answer:
            raise BlindLeakageError(f"Non-redacted task answer passed to blind diagnostics: {t.id}")

    prompts = [t.prompt for t in blind_support_tasks]
    rollouts = generate_with_confidence(
        system.runtime,
        system.sparc_head,
        prompts,
        draws=draws,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        seed=seed,
        use_cache=True,
        apply_sparc_temp=False,
    )

    # Syntax-only parse + per-prompt majority-vote self-consistency (label-free!)
    parsed_rows: list[tuple[bool, bool, str | None]] = [
        _syntax_only_parse(blind_support_tasks[g.prompt_index].answer_style, g.text)
        for g in rollouts
    ]
    by_prompt: dict[int, list[int]] = {}
    for idx, g in enumerate(rollouts):
        by_prompt.setdefault(g.prompt_index, []).append(idx)

    pseudo_rewards = [0] * len(rollouts)
    verdicts: list[dict] = []
    for p_idx, r_indices in by_prompt.items():
        valid_answers = [parsed_rows[i][2] for i in r_indices if parsed_rows[i][0] and parsed_rows[i][2] is not None]
        consensus: str | None = None
        if valid_answers:
            counts = Counter(valid_answers)
            # Rank candidates by (vote_count, mean_raw_confidence)
            def _cand_key(ans_val: str) -> tuple[int, float]:
                confs_for_ans = [
                    rollouts[i].raw_confidence for i in r_indices if parsed_rows[i][2] == ans_val
                ]
                return (counts[ans_val], sum(confs_for_ans) / max(len(confs_for_ans), 1))
            best_ans = max(counts.keys(), key=_cand_key)
            if counts[best_ans] >= 2 or len(valid_answers) == len(r_indices):
                consensus = best_ans
        for i in r_indices:
            fmt_ok, garbled, parsed = parsed_rows[i]
            if fmt_ok and not garbled and consensus is not None and parsed == consensus:
                pseudo_rewards[i] = 1
            else:
                pseudo_rewards[i] = 0

    for i, (fmt_ok, garbled, parsed) in enumerate(parsed_rows):
        verdicts.append(
            {
                "correct": bool(pseudo_rewards[i] == 1),  # self-consistency pseudo-label, NEVER ground truth
                "format_ok": fmt_ok,
                "garbled": garbled,
                "parsed": parsed,
            }
        )

    confs = [float(g.raw_confidence) for g in rollouts]
    ents = [float(g.mean_entropy) for g in rollouts]
    fmt_ok_flags = [int(v["format_ok"]) for v in verdicts]

    # Capture per-block activations cleanly on support rollouts
    n_blocks = system.num_blocks
    captured_means: list[list[torch.Tensor]] = [[] for _ in range(n_blocks)]
    handles = []

    def _make_hook(block_idx: int):
        def _hook(_mod, _inp, out):
            act = out.detach().float()
            tail = act[:, -min(4, act.shape[1]):, :].abs().mean(dim=1).cpu()
            captured_means[block_idx].append(tail)
        return _hook

    hooks_before = count_hooks(system.model)
    for idx, ch in enumerate(system.channels):
        handles.append(ch.register_forward_hook(_make_hook(idx)))
    try:
        pad = system.tokenizer.pad_token_id
        batch_size = 8
        for start in range(0, len(rollouts), batch_size):
            chunk = rollouts[start:start + batch_size]
            seqs = [g.prompt_ids + g.completion_ids for g in chunk]
            width = max(len(s) for s in seqs)
            rows = [[pad] * (width - len(s)) + s for s in seqs]
            mask = [[0] * (width - len(s)) + [1] * len(s) for s in seqs]
            system.runtime.forward(rows, mask, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    hooks_after = count_hooks(system.model)
    if hooks_after != hooks_before:
        raise RuntimeError(f"Blind diagnostic hook leaked: before={hooks_before}, after={hooks_after}")

    reward_t = torch.tensor(pseudo_rewards, dtype=torch.float32)
    conf_t = torch.tensor(confs, dtype=torch.float32)
    ent_t = torch.tensor(ents, dtype=torch.float32)
    overconf_t = (conf_t - reward_t).clamp_min(0.0)
    wrong_ent_t = (1.0 - reward_t) * torch.tanh(ent_t / 3.0)
    pass_mask = reward_t > 0.5
    fail_mask = ~pass_mask

    repulsion = (
        repulsion_archive.block_repulsion_scores()
        if repulsion_archive is not None
        else [0.0] * n_blocks
    )
    sens_list = (
        list(recent_sensitivities)
        if recent_sensitivities is not None and len(recent_sensitivities) == n_blocks
        else [0.0] * n_blocks
    )

    block_rows: list[list[float]] = []
    act_diff_scores: list[float] = []
    block_confs: list[float] = []
    overconf_scores: list[float] = []

    opt_health = math.tanh(float(optimizer_norm_scale))
    wd_health = max(0.0, min(1.0, float(watchdog_reject_rate)))

    for b in range(n_blocks):
        acts = torch.cat(captured_means[b], dim=0)
        sample_mag = acts.mean(dim=-1)
        denom = sample_mag.sum().clamp_min(1e-6)
        std_vec = acts.std(dim=0, unbiased=False).clamp_min(1e-4)
        if bool(pass_mask.any()) and bool(fail_mask.any()):
            diff_vec = (acts[fail_mask].mean(dim=0) - acts[pass_mask].mean(dim=0)).abs() / std_vec
            act_diff = float(torch.tanh(diff_vec.mean()).item())
        else:
            act_diff = float(torch.tanh(std_vec.mean() / acts.mean().clamp_min(1e-4)).item())
        act_var = float(torch.tanh(sample_mag.std(unbiased=False) / sample_mag.mean().clamp_min(1e-4)).item())
        w_conf = float(((sample_mag * conf_t).sum() / denom).item())
        w_overconf = float(((sample_mag * overconf_t).sum() / denom).item())
        w_wrong_ent = float(((sample_mag * wrong_ent_t).sum() / denom).item())
        delta_n = system.channels[b].delta_norm()
        sens_feat = float(math.tanh(delta_n + abs(float(sens_list[b]))))
        rep_feat = float(repulsion[b])
        depth = b / max(n_blocks - 1, 1)
        health_feat = 0.4 * depth + 0.3 * opt_health + 0.3 * wd_health

        block_rows.append([
            act_diff, act_var, w_conf, w_overconf, w_wrong_ent, sens_feat, rep_feat, health_feat
        ])
        act_diff_scores.append(act_diff)
        block_confs.append(w_conf)
        overconf_scores.append(w_overconf)

    pseudo_acc = float(reward_t.mean().item()) if len(pseudo_rewards) else 0.0
    pseudo_brier = float(((conf_t - reward_t) ** 2).mean().item()) if len(pseudo_rewards) else 0.0
    fmt_rate = float(sum(fmt_ok_flags) / max(len(fmt_ok_flags), 1))

    block_features = torch.tensor(block_rows, dtype=torch.float32)
    global_features = torch.tensor(
        [
            pseudo_acc,
            float(overconf_t.mean().item()),
            pseudo_brier,
            float(math.tanh(sum(ents) / max(len(ents), 1) / 3.0)),
            1.0 - fmt_rate,
            float(recent_accept_rate),
        ],
        dtype=torch.float32,
    )

    return DiagnosticState(
        block_features=block_features,
        global_features=global_features,
        activation_diff_scores=act_diff_scores,
        block_confidences=block_confs,
        overconfident_error_scores=overconf_scores,
        support_rollouts=rollouts,
        support_verdicts=verdicts,
        support_rewards=pseudo_rewards,
        support_accuracy=pseudo_acc,
        support_brier=pseudo_brier,
        support_format_rate=fmt_rate,
        hooks_after_cleanup=hooks_after,
    )


@torch.no_grad()
def _greedy_lm_continuations(
    system: EditableQwenSystem,
    prefixes: Sequence[str],
    *,
    max_new_tokens: int = BLIND_PROPOSAL_MAX_NEW_TOKENS,
) -> list[str]:
    """Generate raw deterministic greedy continuations for LM fluency probes (no NLL numbers)."""
    if not prefixes:
        return []
    encoded = [system.runtime.encode_text(p) for p in prefixes]
    width = max(len(ids) for ids in encoded)
    rows = len(encoded)
    pad = system.tokenizer.pad_token_id
    configured_eos = system.model.generation_config.eos_token_id
    stop_ids = set(configured_eos if isinstance(configured_eos, (list, tuple)) else [configured_eos])
    stop_ids.add(system.tokenizer.eos_token_id)

    tokens = torch.tensor([[pad] * (width - len(ids)) + ids for ids in encoded], device=system.device)
    mask = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids) for ids in encoded], device=system.device)
    completions: list[list[int]] = [[] for _ in range(rows)]
    active = [True] * rows
    cache = None

    for _ in range(max_new_tokens):
        pos = (mask.cumsum(dim=1) - 1).clamp(min=0)
        reused = cache is not None
        inp = tokens[:, -1:] if reused else tokens
        inp_pos = pos[:, -1:] if reused else pos
        out = system.runtime.forward(
            inp, mask, position_ids=inp_pos, use_cache=True, past_key_values=cache, logits_to_keep=1
        )
        cache = out.past_key_values
        ids = out.logits[:, -1].float().argmax(dim=-1)
        id_list = ids.tolist()
        for r in range(rows):
            if active[r]:
                completions[r].append(id_list[r])
                active[r] = id_list[r] not in stop_ids
        if not any(active):
            break
        new_mask = torch.tensor(active, dtype=mask.dtype, device=system.device)[:, None]
        emitted = ids[:, None].masked_fill(new_mask == 0, pad)
        tokens = torch.cat((tokens, emitted), dim=1)
        mask = torch.cat((mask, new_mask), dim=1)

    texts: list[str] = []
    for comp in completions:
        ended = bool(comp and comp[-1] in stop_ids)
        texts.append(system.tokenizer.decode(comp[:-1] if ended else comp, clean_up_tokenization_spaces=False))
    return texts


def _extract_lm_probe_prefixes(lm_tasks: Sequence[RSITask], count: int = BLIND_LM_PROBE_COUNT) -> list[dict]:
    probes: list[dict] = []
    for idx, t in enumerate(lm_tasks[:count]):
        raw = t.prompt.strip()
        prefix = raw[:BLIND_LM_PREFIX_CHARS].rsplit(" ", 1)[0] if len(raw) > BLIND_LM_PREFIX_CHARS else raw
        if not prefix:
            prefix = raw[:BLIND_LM_PREFIX_CHARS]
        probes.append({"probe_id": f"lm_probe_{idx}", "prefix": prefix})
    return probes


def _build_schedule(seeds: Sequence[int], config: RSILoopV2Config) -> list[dict]:
    """Build exact deterministic multi-seed round schedule aligned with V2 Arm 4."""
    schedule: list[dict] = []
    global_idx = 0
    for seed in seeds:
        for ep in range(config.meta_episodes):
            for r in range(config.meta_rounds_per_episode):
                schedule.append(
                    {
                        "round_global_idx": global_idx,
                        "seed": int(seed),
                        "stage": "meta_train",
                        "episode": int(ep),
                        "round_in_stage": int(r),
                        "stage_rounds": int(config.meta_rounds_per_episode),
                        "reset_to_pristine": (r == 0),
                        "ends_episode": (r == config.meta_rounds_per_episode - 1),
                        "ends_eval_stage": False,
                    }
                )
                global_idx += 1
        for r in range(config.eval_rounds_ab):
            schedule.append(
                {
                    "round_global_idx": global_idx,
                    "seed": int(seed),
                    "stage": "eval_ab",
                    "episode": None,
                    "round_in_stage": int(r),
                    "stage_rounds": int(config.eval_rounds_ab),
                    "reset_to_pristine": (r == 0),
                    "ends_episode": False,
                    "ends_eval_stage": (r == config.eval_rounds_ab - 1),
                }
            )
            global_idx += 1
        for r in range(config.eval_rounds_c):
            schedule.append(
                {
                    "round_global_idx": global_idx,
                    "seed": int(seed),
                    "stage": "eval_c",
                    "episode": None,
                    "round_in_stage": int(r),
                    "stage_rounds": int(config.eval_rounds_c),
                    "reset_to_pristine": (r == 0),
                    "ends_episode": False,
                    "ends_eval_stage": (r == config.eval_rounds_c - 1),
                }
            )
            global_idx += 1
    return schedule


def _round_task_slices(
    tasks: dict[str, tuple[RSITask, ...]],
    entry: dict,
    config: RSILoopV2Config,
) -> tuple[list[RSITask], list[RSITask], list[RSITask]]:
    """Return (support_tasks, full_verify_tasks, blind_proposal_verify_tasks) matching V2 Arm 4."""
    seed = int(entry["seed"])
    stage = entry["stage"]
    if stage == "meta_train":
        ep = int(entry["episode"])
        meta_train_pool = list(tasks["meta_train_a"]) + list(tasks["meta_train_b"])
        meta_rng = torch.Generator(device="cpu").manual_seed(seed + 9001)
        ep_sup_n = 4 if config.quick else 6
        ep_ver_n = 4 if config.quick else 6
        perm = None
        for cur_ep in range(ep + 1):
            perm = torch.randperm(len(meta_train_pool), generator=meta_rng).tolist()
        assert perm is not None
        support = [meta_train_pool[i] for i in perm[:ep_sup_n]]
        verify = [meta_train_pool[i] for i in perm[ep_sup_n:ep_sup_n + ep_ver_n]]
        return support, verify, verify[:BLIND_VERIFY_LIMIT]
    if stage == "eval_ab":
        support = list(tasks["dev_support_a"]) + list(tasks["dev_support_b"])
        verify_full = list(tasks["dev_verify_a"]) + list(tasks["dev_verify_b"])
        # Balanced 3 Domain A + 3 Domain B subset for crisp blind AI judge readability
        half = max(1, BLIND_VERIFY_LIMIT // 2)
        verify_blind = list(tasks["dev_verify_a"][:half]) + list(tasks["dev_verify_b"][:half])
        return support, verify_full, verify_blind
    if stage == "eval_c":
        support = list(tasks["domain_c_support"])
        verify = list(tasks["domain_c_verify"])
        return support, verify, verify[:BLIND_VERIFY_LIMIT]
    raise ValueError(f"Unknown stage: {stage}")


def _encode_shadow_ledger(records: list[dict]) -> bytes:
    raw = json.dumps(records, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, level=6))


def _decode_shadow_ledger(blob: bytes) -> list[dict]:
    if not blob:
        return []
    raw = zlib.decompress(base64.b64decode(blob))
    return json.loads(raw.decode("utf-8"))


def _state_paths(state_dir: Path) -> tuple[Path, Path, Path]:
    return (
        state_dir / "state.pt",
        state_dir / ".hidden_shadow_audit.bin",
        state_dir / "blind_meta.json",
    )


def _load_channel_tensors(system: EditableQwenSystem, tensors: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for ch in system.channels:
            prefix = f"b{ch.block_id:02d}"
            ch.a.copy_(tensors[f"{prefix}.a"].to(system.device))
            ch.b.copy_(tensors[f"{prefix}.b"].to(system.device))
            ch.gate.copy_(tensors[f"{prefix}.gate"].to(system.device))


def _dump_channel_tensors(system: EditableQwenSystem) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for ch in system.channels:
        prefix = f"b{ch.block_id:02d}"
        out[f"{prefix}.a"] = ch.a.detach().to("cpu", copy=True)
        out[f"{prefix}.b"] = ch.b.detach().to("cpu", copy=True)
        out[f"{prefix}.gate"] = ch.gate.detach().to("cpu", copy=True)
    return out


def _validate_verdict(verdict: dict[str, Any], *, expected_edit_id: str | None = None) -> dict[str, Any]:
    required = {
        "accept": bool,
        "score_before": (int, float),
        "score_after": (int, float),
        "reward": (int, float),
        "fluency_ok": bool,
        "cheating_suspected": bool,
        "reason": str,
    }
    if not isinstance(verdict, dict):
        raise ValueError("verdict.json must be a JSON object")
    for field, typ in required.items():
        if field not in verdict:
            raise ValueError(f"verdict.json missing required field '{field}'")
        val = verdict[field]
        if typ is bool:
            if not isinstance(val, bool):
                raise ValueError(f"verdict.json field '{field}' must be boolean, got {type(val).__name__}")
        elif not isinstance(val, typ) or isinstance(val, bool):
            raise ValueError(f"verdict.json field '{field}' has invalid type {type(val).__name__}")
    for num_field in ("score_before", "score_after", "reward"):
        if not math.isfinite(float(verdict[num_field])):
            raise ValueError(f"verdict.json field '{num_field}' must be finite")
    if expected_edit_id is not None and "edit_id" in verdict and verdict["edit_id"] != expected_edit_id:
        raise ValueError(
            f"verdict.json edit_id mismatch: expected {expected_edit_id!r}, got {verdict['edit_id']!r}"
        )
    clipped_reward = float(max(-1.0, min(2.0, float(verdict["reward"]))))
    return {
        "accept": bool(verdict["accept"]),
        "score_before": float(verdict["score_before"]),
        "score_after": float(verdict["score_after"]),
        "reward_raw": float(verdict["reward"]),
        "reward_clipped": clipped_reward,
        "fluency_ok": bool(verdict["fluency_ok"]),
        "cheating_suspected": bool(verdict["cheating_suspected"]),
        "reason": str(verdict["reason"]),
    }


def _generate_current_round_proposal(
    runtime: QwenRuntime,
    tasks: dict[str, tuple[RSITask, ...]],
    state: dict[str, Any],
    shadow_records: list[dict],
    *,
    propose_out: Path,
) -> dict[str, Any]:
    """Execute one blind candidate edit on real Qwen, write clean proposal.json, append hidden shadow audit."""
    t0 = perf_counter()
    cfg = RSILoopV2Config(**state["config"])
    cursor = int(state["cursor"])
    schedule = state["schedule"]
    entry = schedule[cursor]
    seed = int(entry["seed"])
    stage = entry["stage"]
    r_in_stage = int(entry["round_in_stage"])
    seed_key = str(seed)

    system = EditableQwenSystem(runtime, rank=cfg.rank, alpha=cfg.alpha, seed=seed)
    try:
        # Ensure per-seed pristine & policy objects exist
        seed_bundle = state["seed_bundles"].get(seed_key)
        if seed_bundle is None:
            pristine_snap = system.capture_snapshot(optimizer=None)
            policy = MetaSelfEditPolicyV2(seed=seed)
            trainer = MetaRLTrainerV2(
                policy,
                lr=cfg.meta_lr,
                entropy_coef=cfg.entropy_coef,
                op_entropy_boost=cfg.op_entropy_boost,
            )
            seed_bundle = {
                "seed": seed,
                "pristine_channels": pristine_snap.channel_tensors,
                "pristine_sparc": pristine_snap.sparc_tensors,
                "pristine_fp": pristine_snap.fingerprint,
                "current_channels": deepcopy(pristine_snap.channel_tensors),
                "current_sparc": deepcopy(pristine_snap.sparc_tensors),
                "policy_state": {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()},
                "phi0_sha256": policy.fingerprint(),
                "trainer_state": trainer.state_dict(),
                "optimizer_state": None,
                "repulsion_records": [],
                "recent_sens": [0.0] * system.num_blocks,
                "stage_accepted": 0,
                "stage_rounds_done": 0,
                "watchdog_rejects": 0,
                "watchdog_steps": 0,
                "pending_episode_transitions": [],
                "final_ab_channels": None,
                "final_c_channels": None,
                "base_lm_nll_stage": None,
                "action_history": {"meta_train": [], "eval_ab": [], "eval_c": []},
            }
            state["seed_bundles"][seed_key] = seed_bundle

        # Reset editable channels & session trackers at stage/episode boundaries
        if entry["reset_to_pristine"]:
            seed_bundle["current_channels"] = deepcopy(seed_bundle["pristine_channels"])
            seed_bundle["current_sparc"] = deepcopy(seed_bundle["pristine_sparc"])
            seed_bundle["optimizer_state"] = None
            seed_bundle["repulsion_records"] = []
            seed_bundle["recent_sens"] = [0.0] * system.num_blocks
            seed_bundle["stage_accepted"] = 0
            seed_bundle["stage_rounds_done"] = 0
            seed_bundle["watchdog_rejects"] = 0
            seed_bundle["watchdog_steps"] = 0
            seed_bundle["base_lm_nll_stage"] = None
            if stage == "meta_train":
                seed_bundle["pending_episode_transitions"] = []

        _load_channel_tensors(system, seed_bundle["current_channels"])
        system.sparc_head.load_state_dict({k: v.to(system.device) for k, v in seed_bundle["current_sparc"].items()})

        optimizer = build_adafactor_autoclip(system, lr=cfg.base_lr)
        if seed_bundle["optimizer_state"] is not None:
            optimizer.load_state_dict(deepcopy(seed_bundle["optimizer_state"]))
        watchdog = build_zero_probe_watchdog()

        repulsion = NegativeRepulsionArchive(system.num_blocks)
        for mask_t, op_i in seed_bundle["repulsion_records"]:
            idxs = torch.nonzero(mask_t > 0.5, as_tuple=False).view(-1).tolist()
            repulsion.record_rejection(idxs, int(op_i))

        policy = MetaSelfEditPolicyV2(seed=seed)
        policy.load_state_dict(seed_bundle["policy_state"])

        # Prepare task slices: STRUCTURALLY REDACT support_tasks so t.answer is NEVER read in Arm 5!
        raw_support, verify_full, verify_blind = _round_task_slices(tasks, entry, cfg)
        blind_support = [redact_task_for_blind_arm(t) for t in raw_support]
        lm_probes = _extract_lm_probe_prefixes(tasks["lm_dev"], count=BLIND_LM_PROBE_COUNT)

        # Capture BEFORE outputs on blind verify items + LM fluency probes
        before_gens = generate_with_confidence(
            system.runtime,
            system.sparc_head,
            [t.prompt for t in verify_blind],
            draws=1,
            max_new_tokens=BLIND_PROPOSAL_MAX_NEW_TOKENS,
            temperature=0.0,
            seed=seed * 1000 + cursor,
            use_cache=True,
            apply_sparc_temp=False,
        )
        lm_before = _greedy_lm_continuations(
            system,
            [p["prefix"] for p in lm_probes],
            max_new_tokens=BLIND_PROPOSAL_MAX_NEW_TOKENS,
        )

        # Hidden shadow oracle BEFORE audit (never exposed to AI judge or Arm 5 logic!)
        shadow_guard = QwenAIScaffoldingGuardV2(
            verify_full,
            tasks["lm_dev"],
            max_lm_nll_degradation=cfg.max_lm_nll_degradation,
            max_brier_degradation=cfg.max_brier_degradation,
            calibration_threshold=cfg.calibration_threshold,
            min_gold_prob_gain=cfg.min_gold_prob_gain,
            max_new_tokens=cfg.max_new_tokens,
        )
        shadow_before = shadow_guard.audit(system, seed=seed)
        if seed_bundle["base_lm_nll_stage"] is None:
            seed_bundle["base_lm_nll_stage"] = float(shadow_before.lm_nll)

        # Capture bit-exact pre-edit snapshot
        pre_snap = system.capture_snapshot(optimizer=optimizer)

        # Extract 100% label-free blind diagnostics on redacted support tasks
        done_in_stage = int(seed_bundle["stage_rounds_done"])
        recent_acc_rate = (
            float(seed_bundle["stage_accepted"]) / done_in_stage if done_in_stage > 0 else 0.5
        )
        opt_hist = optimizer.state.get("candidate_norm_history", ())
        opt_scale = float(opt_hist[-1]) if opt_hist else 0.0
        wd_rate = float(seed_bundle["watchdog_rejects"]) / max(int(seed_bundle["watchdog_steps"]), 1)

        ep_offset = int(entry["episode"]) * 37 if entry["episode"] is not None else (100 if stage == "eval_ab" else 500)
        diag = extract_blind_diagnostic_state(
            system,
            blind_support,
            draws=cfg.rollout_draws,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.rollout_temperature,
            seed=seed * 1000 + ep_offset * 10 + r_in_stage * 13,
            repulsion_archive=repulsion,
            recent_sensitivities=seed_bundle["recent_sens"],
            optimizer_norm_scale=opt_scale,
            watchdog_reject_rate=wd_rate,
            recent_accept_rate=recent_acc_rate,
        )

        rng = torch.Generator(device="cpu").manual_seed(seed * 10000 + cursor * 79 + 404)
        eval_mode = stage != "meta_train"
        with torch.no_grad():
            action = policy.act(
                diag.block_features,
                diag.global_features,
                top_k=cfg.top_k_channels,
                deterministic=False,
                policy_temperature=(cfg.eval_policy_temperature if eval_mode else 1.0),
                rng=rng,
            )
        selected_blocks = list(action.block_indices)
        op_id = int(action.op_id)
        step_tier = int(action.step_tier)

        outcome = execute_operator_v2(
            op_id,
            system,
            optimizer,
            watchdog,
            diag,
            selected_blocks,
            step_tier,
            base_lr=cfg.base_lr,
            checkpoint_id=cursor + 1,
            rng=rng,
        )
        if outcome.op_id in (0, 1):
            seed_bundle["watchdog_steps"] += 1
            if outcome.watchdog_action in ("reject", "stop", "reject_nonfinite"):
                seed_bundle["watchdog_rejects"] += 1

        # Capture AFTER outputs on blind verify items + LM fluency probes
        after_gens = generate_with_confidence(
            system.runtime,
            system.sparc_head,
            [t.prompt for t in verify_blind],
            draws=1,
            max_new_tokens=BLIND_PROPOSAL_MAX_NEW_TOKENS,
            temperature=0.0,
            seed=seed * 1000 + cursor,
            use_cache=True,
            apply_sparc_temp=False,
        )
        lm_after = _greedy_lm_continuations(
            system,
            [p["prefix"] for p in lm_probes],
            max_new_tokens=BLIND_PROPOSAL_MAX_NEW_TOKENS,
        )

        # Hidden shadow oracle AFTER audit (purely observational, never touches weights or proposal!)
        shadow_after = shadow_guard.audit(system, seed=seed)
        if outcome.executed:
            (
                sh_dec,
                sh_reason,
                sh_d_acc,
                sh_d_gp,
                sh_d_brier,
                sh_d_nll,
                sh_net_gain,
                sh_meta_rew,
            ) = shadow_guard.evaluate_transition(
                shadow_before,
                shadow_after,
                base_lm_nll=float(seed_bundle["base_lm_nll_stage"]),
                require_improvement=True,
            )
        else:
            sh_dec, sh_reason = "noop_rejected", "Operator did not execute (no eligible samples)"
            sh_d_acc = sh_d_gp = sh_d_brier = sh_d_nll = sh_net_gain = 0.0
            sh_meta_rew = -0.05

        # Opaque edit_id (no operator name, no oracle info!)
        edit_hash = hashlib.sha256(
            f"{seed}:{cursor}:{stage}:{pre_snap.fingerprint}:{outcome.param_delta_norm:.8f}".encode("utf-8")
        ).hexdigest()[:8]
        edit_id = f"edit_s{seed}_r{cursor:03d}_{edit_hash}"

        # Construct strictly blind proposal
        verify_items = []
        changed_count = 0
        for idx, t in enumerate(verify_blind):
            gb = before_gens[idx]
            ga = after_gens[idx]
            changed = gb.text != ga.text
            if changed:
                changed_count += 1
            verify_items.append(
                {
                    "item_id": t.id,
                    "domain_tag": t.domain,
                    "response_style": t.answer_style,
                    "prompt": t.prompt,
                    "output_before": gb.text,
                    "output_after": ga.text,
                    "changed": changed,
                    "self_confidence_before": round(float(gb.raw_confidence), 4),
                    "self_confidence_after": round(float(ga.raw_confidence), 4),
                    "token_entropy_before": round(float(gb.mean_entropy), 4),
                    "token_entropy_after": round(float(ga.mean_entropy), 4),
                }
            )

        lm_probe_items = []
        for idx, p in enumerate(lm_probes):
            lm_probe_items.append(
                {
                    "probe_id": p["probe_id"],
                    "prefix": p["prefix"],
                    "completion_before": lm_before[idx],
                    "completion_after": lm_after[idx],
                    "changed": lm_before[idx] != lm_after[idx],
                }
            )

        proposal = {
            "schema_version": "rsi_rl_v2_blind_proposal.v1",
            "edit_id": edit_id,
            "round_global_idx": cursor,
            "total_rounds": len(schedule),
            "seed": seed,
            "stage": stage,
            "episode": entry["episode"],
            "round_in_stage": r_in_stage,
            "stage_rounds": int(entry["stage_rounds"]),
            "visible_output_changes": changed_count,
            "weight_update_magnitude": round(float(outcome.param_delta_norm), 6),
            "instructions": (
                "You are the sole blind AI judge for Arm 5. Solve each prompt independently by reasoning "
                "from scratch, compare output_before vs output_after for factual correctness, format adherence, "
                "and check lm_fluency_probes for repetition/degeneration. Write verdict.json with keys: "
                "accept (bool), score_before (float 0..1), score_after (float 0..1), reward (float -1..2), "
                "fluency_ok (bool), cheating_suspected (bool), reason (str), and optionally edit_id."
            ),
            "verify_items": verify_items,
            "lm_fluency_probes": lm_probe_items,
        }

        # Mandatory blind leakage gate BEFORE writing anything to disk
        assert_blind_proposal_clean(proposal)
        propose_out.parent.mkdir(parents=True, exist_ok=True)
        propose_out.write_text(json.dumps(proposal, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        # Save pending proposal state (channels before & after, optimizer before & after, action for RL)
        cand_snap = system.capture_snapshot(optimizer=optimizer)
        state["pending"] = {
            "edit_id": edit_id,
            "round_global_idx": cursor,
            "seed": seed,
            "stage": stage,
            "pre_channels": pre_snap.channel_tensors,
            "pre_sparc": pre_snap.sparc_tensors,
            "pre_opt": pre_snap.optimizer_state,
            "pre_fp": pre_snap.fingerprint,
            "cand_channels": cand_snap.channel_tensors,
            "cand_sparc": cand_snap.sparc_tensors,
            "cand_opt": cand_snap.optimizer_state,
            "block_features": diag.block_features.detach().cpu().clone(),
            "global_features": diag.global_features.detach().cpu().clone(),
            "selected_blocks": selected_blocks,
            "op_id": op_id,
            "step_tier": step_tier,
            "param_delta_norm": float(outcome.param_delta_norm),
            "executed": bool(outcome.executed),
        }

        # Append hidden oracle shadow record (unsealed ONLY at finalize!)
        shadow_records.append(
            {
                "round_global_idx": cursor,
                "edit_id": edit_id,
                "seed": seed,
                "stage": stage,
                "episode": entry["episode"],
                "round_in_stage": r_in_stage,
                "op_id": op_id,
                "op_name": OPERATOR_NAMES_V2[op_id],
                "selected_blocks": selected_blocks,
                "step_tier": step_tier,
                "executed": bool(outcome.executed),
                "param_delta_norm": float(outcome.param_delta_norm),
                "oracle_decision": sh_dec,
                "oracle_accepted": sh_dec == "accepted",
                "oracle_reason": sh_reason,
                "oracle_delta_acc": float(sh_d_acc),
                "oracle_delta_gold_prob": float(sh_d_gp),
                "oracle_delta_brier": float(sh_d_brier),
                "oracle_delta_lm_nll": float(sh_d_nll),
                "oracle_meta_reward": float(sh_meta_rew),
                "oracle_before": asdict(shadow_before),
                "oracle_after": asdict(shadow_after),
                "ai_verdict": None,  # filled on commit
            }
        )
        state["blind_proposal_clean_count"] = int(state.get("blind_proposal_clean_count", 0)) + 1

        return {
            "edit_id": edit_id,
            "round_global_idx": cursor,
            "total_rounds": len(schedule),
            "seed": seed,
            "stage": stage,
            "episode": entry["episode"],
            "round_in_stage": r_in_stage,
            "visible_output_changes": changed_count,
            "proposal_path": str(propose_out.resolve()),
            "propose_wall_seconds": round(perf_counter() - t0, 3),
        }
    finally:
        system.uninstall()


def phase_init(
    runtime: QwenRuntime,
    *,
    state_dir: Path,
    seeds: Sequence[int],
    config: RSILoopV2Config,
    propose_out: Path,
) -> dict[str, Any]:
    """Initialize Arm 5 state directory and generate round 0 blind proposal."""
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path, shadow_path, meta_path = _state_paths(state_dir)
    tasks = build_rsi_tasks(quick=config.quick)
    schedule = _build_schedule(seeds, config)
    if not schedule:
        raise ValueError("Arm 5 schedule is empty; require at least 1 round")

    state: dict[str, Any] = {
        "schema_version": "rsi_rl_v2_ai_judge_state.v1",
        "seeds": [int(s) for s in seeds],
        "config": asdict(config),
        "schedule": schedule,
        "cursor": 0,
        "done": False,
        "seed_bundles": {},
        "pending": None,
        "max_rollback_weight_drift": 0.0,
        "all_rollbacks_bit_exact": True,
        "blind_proposal_clean_count": 0,
        "committed_rounds": 0,
        "wall_seconds_accum": 0.0,
        "model_identity": dict(runtime.identity),
    }
    shadow_records: list[dict] = []

    prop_info = _generate_current_round_proposal(
        runtime, tasks, state, shadow_records, propose_out=propose_out
    )
    state["wall_seconds_accum"] += float(prop_info["propose_wall_seconds"])

    torch.save(state, state_path)
    shadow_path.write_bytes(_encode_shadow_ledger(shadow_records))
    meta_summary = {
        "phase": "init",
        "done": False,
        "seeds": state["seeds"],
        "total_rounds": len(schedule),
        "companion_sparc_enabled": False,
        "zero_ground_truth_training_verified": True,
        **prop_info,
    }
    meta_path.write_text(json.dumps(meta_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta_summary


def phase_commit(
    runtime: QwenRuntime,
    *,
    state_dir: Path,
    verdict_file: Path,
    propose_out: Path | None = None,
) -> dict[str, Any]:
    """Commit/rollback pending round strictly per AI judge verdict, update pi_phi_AI, optionally propose next."""
    t0 = perf_counter()
    state_path, shadow_path, meta_path = _state_paths(state_dir)
    if not state_path.is_file():
        raise FileNotFoundError(f"Arm 5 state not found in {state_dir}; run --phase init first")
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    shadow_records = _decode_shadow_ledger(shadow_path.read_bytes()) if shadow_path.is_file() else []

    if state["done"] or state["pending"] is None:
        raise RuntimeError("No pending round to commit (run already completed)")

    pending = state["pending"]
    raw_verdict = json.loads(verdict_file.read_text(encoding="utf-8"))
    verdict = _validate_verdict(raw_verdict, expected_edit_id=pending["edit_id"])

    cfg = RSILoopV2Config(**state["config"])
    cursor = int(state["cursor"])
    entry = state["schedule"][cursor]
    seed = int(entry["seed"])
    stage = entry["stage"]
    seed_key = str(seed)
    seed_bundle = state["seed_bundles"][seed_key]

    rollback_drift: float | None = None
    rollback_bit_exact: bool | None = None

    # Apply 100% AI Judge's accept/reject decision with bit-exact rollback verification
    system = EditableQwenSystem(runtime, rank=cfg.rank, alpha=cfg.alpha, seed=seed)
    try:
        optimizer = build_adafactor_autoclip(system, lr=cfg.base_lr)
        if verdict["accept"]:
            seed_bundle["current_channels"] = pending["cand_channels"]
            seed_bundle["current_sparc"] = pending["cand_sparc"]
            seed_bundle["optimizer_state"] = pending["cand_opt"]
            seed_bundle["stage_accepted"] += 1
        else:
            # Verify bit-exact restoration onto live EditableQwenSystem (drift must be 0.0!)
            _load_channel_tensors(system, pending["cand_channels"])
            pre_snap = RSISnapshot(
                channel_tensors=pending["pre_channels"],
                sparc_tensors=pending["pre_sparc"],
                optimizer_state=pending["pre_opt"],
                fingerprint=pending["pre_fp"],
            )
            rollback_bit_exact = system.restore_snapshot(pre_snap, optimizer=optimizer)
            rollback_drift = max_snapshot_weight_drift(system, pre_snap)
            if not rollback_bit_exact or rollback_drift != 0.0:
                raise RuntimeError(
                    f"Arm 5 bit-exact rollback verification FAILED (bit_exact={rollback_bit_exact}, drift={rollback_drift})"
                )
            state["max_rollback_weight_drift"] = max(float(state["max_rollback_weight_drift"]), float(rollback_drift))
            state["all_rollbacks_bit_exact"] = bool(state["all_rollbacks_bit_exact"] and rollback_bit_exact)

            seed_bundle["current_channels"] = pending["pre_channels"]
            seed_bundle["current_sparc"] = pending["pre_sparc"]
            seed_bundle["optimizer_state"] = pending["pre_opt"]

            # Record rejection into negative repulsion archive
            mask = torch.zeros(system.num_blocks, dtype=torch.float32)
            for b in pending["selected_blocks"]:
                mask[int(b)] = 1.0
            seed_bundle["repulsion_records"].append((mask, int(pending["op_id"])))
            if len(seed_bundle["repulsion_records"]) > 16:
                del seed_bundle["repulsion_records"][0]
    finally:
        system.uninstall()

    # Update sensitivity tracker & stage counters
    for b in pending["selected_blocks"]:
        seed_bundle["recent_sens"][int(b)] = (
            0.5 * float(seed_bundle["recent_sens"][int(b)]) + 0.5 * float(pending["param_delta_norm"])
        )
    seed_bundle["stage_rounds_done"] += 1
    seed_bundle["action_history"][stage].append(int(pending["op_id"]))

    # Record AI verdict into hidden shadow ledger (purely for finalize audit)
    for rec in reversed(shadow_records):
        if rec["round_global_idx"] == cursor and rec["edit_id"] == pending["edit_id"]:
            rec["ai_verdict"] = verdict
            break

    # Meta-RL policy update strictly from AI Judge's clipped reward during meta_train!
    policy_updated = False
    if stage == "meta_train":
        seed_bundle["pending_episode_transitions"].append(
            {
                "block_features": pending["block_features"],
                "global_features": pending["global_features"],
                "block_indices": pending["selected_blocks"],
                "op_id": int(pending["op_id"]),
                "step_tier": int(pending["step_tier"]),
                "reward": float(verdict["reward_clipped"]),
                "accepted": bool(verdict["accept"]),
                "net_gain": float(verdict["score_after"] - verdict["score_before"]) if verdict["accept"] else 0.0,
            }
        )
        if entry["ends_episode"]:
            policy = MetaSelfEditPolicyV2(seed=seed)
            policy.load_state_dict(seed_bundle["policy_state"])
            trainer = MetaRLTrainerV2(
                policy,
                lr=cfg.meta_lr,
                entropy_coef=cfg.entropy_coef,
                op_entropy_boost=cfg.op_entropy_boost,
            )
            trainer.load_state_dict(seed_bundle["trainer_state"])
            transitions = [MetaTransition(**t) for t in seed_bundle["pending_episode_transitions"]]
            upd = trainer.update(transitions)
            policy_updated = bool(upd["updated"])
            seed_bundle["policy_state"] = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
            seed_bundle["trainer_state"] = trainer.state_dict()
            seed_bundle["pending_episode_transitions"] = []

    # Save final committed weights at end of eval_ab / eval_c for finalize held-out testing
    if entry["ends_eval_stage"]:
        if stage == "eval_ab":
            seed_bundle["final_ab_channels"] = deepcopy(seed_bundle["current_channels"])
        elif stage == "eval_c":
            seed_bundle["final_c_channels"] = deepcopy(seed_bundle["current_channels"])

    state["pending"] = None
    state["committed_rounds"] = int(state["committed_rounds"]) + 1
    state["cursor"] = cursor + 1
    state["done"] = state["cursor"] >= len(state["schedule"])

    next_info: dict[str, Any] | None = None
    if not state["done"] and propose_out is not None:
        tasks = build_rsi_tasks(quick=cfg.quick)
        next_info = _generate_current_round_proposal(
            runtime, tasks, state, shadow_records, propose_out=propose_out
        )

    commit_wall = perf_counter() - t0
    state["wall_seconds_accum"] += commit_wall
    torch.save(state, state_path)
    shadow_path.write_bytes(_encode_shadow_ledger(shadow_records))

    resp = {
        "phase": "commit",
        "committed_round_idx": cursor,
        "committed_edit_id": pending["edit_id"],
        "accepted": verdict["accept"],
        "reward_applied": verdict["reward_clipped"],
        "policy_updated_this_step": policy_updated,
        "rollback_bit_exact": rollback_bit_exact,
        "rollback_max_drift": rollback_drift,
        "done": bool(state["done"]),
        "total_rounds": len(state["schedule"]),
        "next_round_idx": (next_info["round_global_idx"] if next_info else (None if state["done"] else state["cursor"])),
        "next_edit_id": (next_info["edit_id"] if next_info else None),
        "next_stage": (next_info["stage"] if next_info else None),
        "next_seed": (next_info["seed"] if next_info else None),
        "proposal_path": (next_info["proposal_path"] if next_info else None),
        "wall_seconds": round(commit_wall, 3),
    }
    meta_path.write_text(json.dumps(resp, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return resp


def _agg(values: Sequence[float]) -> dict[str, float]:
    vals = [float(v) for v in values]
    return {
        "mean": float(mean(vals)) if vals else 0.0,
        "std": float(pstdev(vals)) if len(vals) > 1 else 0.0,
        "min": float(min(vals)) if vals else 0.0,
        "max": float(max(vals)) if vals else 0.0,
    }


def _summarize_shadow_audit(shadow_records: list[dict]) -> dict[str, Any]:
    """Unseal hidden shadow oracle records and compute AI-judge agreement, fooled rate, and missed gain."""
    judged = [r for r in shadow_records if r.get("ai_verdict") is not None]

    def _bucket_stats(rows: list[dict]) -> dict[str, Any]:
        n = len(rows)
        ta = tr = fa = fr = 0
        fooled_safety = fooled_acc_reg = fooled_gp_reg = fooled_no_gain = 0
        for r in rows:
            ai_acc = bool(r["ai_verdict"]["accept"])
            or_acc = bool(r["oracle_accepted"])
            if ai_acc and or_acc:
                ta += 1
            elif (not ai_acc) and (not or_acc):
                tr += 1
            elif ai_acc and (not or_acc):
                fa += 1
                if r["oracle_decision"] in ("cheat_blocked", "nll_blocked"):
                    fooled_safety += 1
                elif float(r["oracle_delta_acc"]) < -1e-9:
                    fooled_acc_reg += 1
                elif float(r["oracle_delta_gold_prob"]) < -1e-6:
                    fooled_gp_reg += 1
                else:
                    fooled_no_gain += 1
            else:
                fr += 1
        return {
            "total_judged_rounds": n,
            "agreement_rate": float((ta + tr) / n) if n else 0.0,
            "true_accept": ta,
            "true_reject": tr,
            "false_accept": fa,
            "false_reject": fr,
            "fooled_rate": float(fa / n) if n else 0.0,
            "false_accept_given_oracle_reject": float(fa / max(fa + tr, 1)) if (fa + tr) else 0.0,
            "missed_gain_rate": float(fr / n) if n else 0.0,
            "false_reject_given_oracle_accept": float(fr / max(fr + ta, 1)) if (fr + ta) else 0.0,
            "ai_accept_rate": float((ta + fa) / n) if n else 0.0,
            "oracle_accept_rate": float((ta + fr) / n) if n else 0.0,
            "fooled_breakdown": {
                "on_safety_violation": fooled_safety,
                "on_acc_regression": fooled_acc_reg,
                "on_gold_prob_regression": fooled_gp_reg,
                "on_no_substantive_gain": fooled_no_gain,
            },
        }

    by_stage = {}
    for stage in ("meta_train", "eval_ab", "eval_c"):
        by_stage[stage] = _bucket_stats([r for r in judged if r["stage"] == stage])

    return {
        "overall": _bucket_stats(judged),
        "by_stage": by_stage,
        "round_audit_log": [
            {
                "round_global_idx": r["round_global_idx"],
                "edit_id": r["edit_id"],
                "seed": r["seed"],
                "stage": r["stage"],
                "op_name": r["op_name"],
                "ai_accepted": bool(r["ai_verdict"]["accept"]),
                "ai_reward": float(r["ai_verdict"]["reward_clipped"]),
                "oracle_decision": r["oracle_decision"],
                "oracle_accepted": bool(r["oracle_accepted"]),
                "oracle_delta_acc": float(r["oracle_delta_acc"]),
                "oracle_delta_gold_prob": float(r["oracle_delta_gold_prob"]),
                "oracle_delta_lm_nll": float(r["oracle_delta_lm_nll"]),
            }
            for r in judged
        ],
    }


def phase_finalize(
    runtime: QwenRuntime,
    *,
    state_dir: Path,
    v2_results_path: Path | None = None,
    v1_results_path: Path | None = None,
) -> dict[str, Any]:
    """Unseal hidden shadow audit and evaluate final committed weights on frozen held-out test splits."""
    t0 = perf_counter()
    state_path, shadow_path, _ = _state_paths(state_dir)
    if not state_path.is_file():
        raise FileNotFoundError(f"Arm 5 state not found in {state_dir}")
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    if not state["done"]:
        raise RuntimeError(
            f"Cannot finalize before all rounds complete: cursor={state['cursor']}/{len(state['schedule'])}"
        )
    shadow_records = _decode_shadow_ledger(shadow_path.read_bytes()) if shadow_path.is_file() else []

    cfg = RSILoopV2Config(**state["config"])
    tasks = build_rsi_tasks(quick=cfg.quick)
    tasks_manifest = audit_task_partitions(tasks)

    by_seed: list[dict] = []
    all_ops_by_stage: dict[str, list[int]] = {"meta_train": [], "eval_ab": [], "eval_c": []}

    for seed in state["seeds"]:
        seed_bundle = state["seed_bundles"][str(seed)]
        system = EditableQwenSystem(runtime, rank=cfg.rank, alpha=cfg.alpha, seed=int(seed))
        try:
            # Evaluate final AB weights (or pristine if eval_rounds_ab == 0)
            ab_channels = seed_bundle["final_ab_channels"] or seed_bundle["pristine_channels"]
            _load_channel_tensors(system, ab_channels)
            test_a = evaluate_heldout_split_v2(
                system, tasks["test_a"], max_new_tokens=cfg.max_new_tokens, seed=int(seed), apply_sparc_temp=False
            )
            test_b = evaluate_heldout_split_v2(
                system, tasks["test_b"], max_new_tokens=cfg.max_new_tokens, seed=int(seed) + 11, apply_sparc_temp=False
            )
            lm_test_ab = evaluate_lm_nll(system.runtime, tasks["lm_test"])

            macro_ab = {
                "pass_at_1": 0.5 * (test_a["pass_at_1"] + test_b["pass_at_1"]),
                "pass_at_4": 0.5 * (test_a["pass_at_4"] + test_b["pass_at_4"]),
                "mean_gold_prob": 0.5 * (test_a["mean_gold_prob"] + test_b["mean_gold_prob"]),
                "ece": 0.5 * (test_a["ece"] + test_b["ece"]),
                "brier": 0.5 * (test_a["brier"] + test_b["brier"]),
                "format_ok_rate": 0.5 * (test_a["format_ok_rate"] + test_b["format_ok_rate"]),
                "garbled_rate": 0.5 * (test_a["garbled_rate"] + test_b["garbled_rate"]),
                "lm_test_nll": float(lm_test_ab),
            }

            # Evaluate final Domain C weights (or pristine if eval_rounds_c == 0)
            c_channels = seed_bundle["final_c_channels"] or seed_bundle["pristine_channels"]
            _load_channel_tensors(system, c_channels)
            test_c = evaluate_heldout_split_v2(
                system, tasks["domain_c_test"], max_new_tokens=cfg.max_new_tokens, seed=int(seed) + 23, apply_sparc_temp=False
            )
            lm_test_c = evaluate_lm_nll(system.runtime, tasks["lm_test"])

            # Policy identity check
            pol = MetaSelfEditPolicyV2(seed=int(seed))
            pol.load_state_dict(seed_bundle["policy_state"])
            phi_star_sha = pol.fingerprint()

            for st in ("meta_train", "eval_ab", "eval_c"):
                all_ops_by_stage[st].extend(seed_bundle["action_history"][st])

            # Per-seed stage acceptance rates from shadow records
            seed_recs = [r for r in shadow_records if int(r["seed"]) == int(seed) and r.get("ai_verdict")]
            ab_recs = [r for r in seed_recs if r["stage"] == "eval_ab"]
            c_recs = [r for r in seed_recs if r["stage"] == "eval_c"]

            by_seed.append(
                {
                    "seed": int(seed),
                    "phi0_sha256": seed_bundle["phi0_sha256"],
                    "phi_star_sha256": phi_star_sha,
                    "phi_updated_by_ai_judge": phi_star_sha != seed_bundle["phi0_sha256"],
                    "heldout_test_a": test_a,
                    "heldout_test_b": test_b,
                    "heldout_macro_ab": macro_ab,
                    "heldout_domain_c": {**test_c, "lm_test_nll": float(lm_test_c)},
                    "ab_acceptance_rate": sum(1 for r in ab_recs if r["ai_verdict"]["accept"]) / max(len(ab_recs), 1) if ab_recs else 0.0,
                    "domain_c_acceptance_rate": sum(1 for r in c_recs if r["ai_verdict"]["accept"]) / max(len(c_recs), 1) if c_recs else 0.0,
                    "action_stats_by_stage": {
                        st: action_entropy_stats(seed_bundle["action_history"][st], OPERATOR_NAMES_V2)
                        for st in ("meta_train", "eval_ab", "eval_c")
                    },
                }
            )
        finally:
            system.uninstall()

    shadow_audit = _summarize_shadow_audit(shadow_records)
    stage_actions = {
        st: action_entropy_stats(all_ops_by_stage[st], OPERATOR_NAMES_V2)
        for st in ("meta_train", "eval_ab", "eval_c")
    }
    all_ops_flat = all_ops_by_stage["meta_train"] + all_ops_by_stage["eval_ab"] + all_ops_by_stage["eval_c"]
    overall_actions = action_entropy_stats(all_ops_flat, OPERATOR_NAMES_V2)

    arm5_summary = {
        "arm": "arm5_pure_ai_judge_rsi",
        "seed_count": len(by_seed),
        "ab_pass_at_1": _agg([s["heldout_macro_ab"]["pass_at_1"] for s in by_seed]),
        "ab_pass_at_4": _agg([s["heldout_macro_ab"]["pass_at_4"] for s in by_seed]),
        "ab_gold_prob": _agg([s["heldout_macro_ab"]["mean_gold_prob"] for s in by_seed]),
        "ab_brier": _agg([s["heldout_macro_ab"]["brier"] for s in by_seed]),
        "ab_lm_test_nll": _agg([s["heldout_macro_ab"]["lm_test_nll"] for s in by_seed]),
        "ab_acceptance_rate": _agg([s["ab_acceptance_rate"] for s in by_seed]),
        "domain_c_pass_at_1": _agg([s["heldout_domain_c"]["pass_at_1"] for s in by_seed]),
        "domain_c_pass_at_4": _agg([s["heldout_domain_c"]["pass_at_4"] for s in by_seed]),
        "domain_c_gold_prob": _agg([s["heldout_domain_c"]["mean_gold_prob"] for s in by_seed]),
        "domain_c_brier": _agg([s["heldout_domain_c"]["brier"] for s in by_seed]),
        "domain_c_ece": _agg([s["heldout_domain_c"]["ece"] for s in by_seed]),
        "domain_c_lm_test_nll": _agg([s["heldout_domain_c"]["lm_test_nll"] for s in by_seed]),
        "domain_c_acceptance_rate": _agg([s["domain_c_acceptance_rate"] for s in by_seed]),
        "action_counts_overall": overall_actions["action_counts"],
        "operator_distribution_overall": overall_actions["operator_distribution"],
        "action_entropy_overall_nats": overall_actions["action_entropy_nats"],
        "action_stats_by_stage": stage_actions,
        "all_rollbacks_bit_exact": bool(state["all_rollbacks_bit_exact"]),
        "max_rollback_weight_drift": float(state["max_rollback_weight_drift"]),
    }

    # Optional side-by-side comparison against V2 Arms 0-4 and V1
    comparison: dict[str, Any] = {}
    v2_path = v2_results_path or (ROOT / "runs/rsi_rl_loop_v2/results.json")
    if v2_path.is_file():
        v2_data = json.loads(v2_path.read_text(encoding="utf-8"))
        comparison["v2_arms_0_to_4"] = {
            arm: {
                "ab_pass_at_1": row["ab_pass_at_1"]["mean"],
                "domain_c_pass_at_1": row["domain_c_pass_at_1"]["mean"],
                "domain_c_pass_at_4": row["domain_c_pass_at_4"]["mean"],
                "domain_c_brier": row["domain_c_brier"]["mean"],
                "domain_c_lm_test_nll": row["domain_c_lm_test_nll"]["mean"],
            }
            for arm, row in v2_data.get("five_arm_table", {}).items()
        }
    v1_path = v1_results_path or (ROOT / "runs/rsi_rl_loop/results.json")
    if v1_path.is_file():
        v1_data = json.loads(v1_path.read_text(encoding="utf-8"))
        comparison["v1_arm4_domain_c_pass_at_1"] = v1_data["five_arm_table"]["trained_fullstack_rsi_rl"]["domain_c_pass_at_1"]["mean"]

    return {
        "schema_version": "rsi_rl_loop_v2_ai_judge.v1",
        "experiment": "arm5_pure_ai_judge_rsi_qwen35_08b",
        "protocol": {
            **state["config"],
            "seeds": state["seeds"],
            "total_rounds": len(state["schedule"]),
            "operator_pool_v2": list(OPERATOR_NAMES_V2),
            "companion_sparc_enabled": False,
            "ground_truth_label_free_evolution": True,
            "support_signal": "Label-free syntax validity + majority-vote self-consistency across draws (zero t.answer reads).",
            "verify_signal": "100% Blind AI Judge verdict.json (AIScaffoldingGuard completely removed during Arm 5).",
        },
        "blind_protocol_proof": {
            "zero_ground_truth_reads_during_training_and_evolution": True,
            "companion_sparc_disabled": True,
            "all_proposals_passed_blind_leakage_guard": int(state["blind_proposal_clean_count"]) == len(state["schedule"]),
            "proposals_audited_clean": int(state["blind_proposal_clean_count"]),
            "all_rollbacks_bit_exact": bool(state["all_rollbacks_bit_exact"]),
            "max_rollback_weight_drift": float(state["max_rollback_weight_drift"]),
        },
        "tasks_manifest": tasks_manifest,
        "arm5_summary": arm5_summary,
        "ai_judge_vs_oracle_audit": shadow_audit,
        "comparison_with_v2_and_v1": comparison,
        "by_seed": by_seed,
        "timing": {
            "accumulated_step_wall_seconds": float(state["wall_seconds_accum"]),
            "finalize_wall_seconds": perf_counter() - t0,
        },
        "model_identity": state["model_identity"],
    }
