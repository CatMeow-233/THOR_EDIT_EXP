"""Track A: Real Qwen/Qwen3.5-0.8B RL Advantage/Weighting Formula RSI Benchmark (N=300 x 3 seeds = 900 pooled).

Strict zero-leakage two-tier protocol:
  - Tier 1 (Outer-loop formula discovery ONLY):
      * `meta_train` (48 ID problems: 24 Domain A + 24 Domain B)
      * `meta_val`   (48 ID problems: 24 Domain A + 24 Domain B)
      Discovers & hard-zero compiles `w*_compiled(p, r, H, A_hat)` (<= 5 terms) using verifier
      Pass@1 + entropy health ONLY (NEVER uses validation NLL as RL selection/rollback criterion!).
  - Tier 2 (Inner-loop 6-arm matched-budget showdown on completely unseen data):
      * `eval_train`      (64 ID problems: 32 Domain A + 32 Domain B)
      * `heldout_id_200`  (200 ID problems: 100 Domain A + 100 Domain B)
      * `heldout_ood_100` (100 OOD problems: 50 cyclic FSM + 50 3-var boolean rules)
      All 5 splits verified for 0 ID overlap and 0 normalized prompt/content overlap across all 10 pairs.

6 Matched-Budget Arms:
  1. `arm0_frozen_base`                 : Frozen Qwen3.5-0.8B baseline
  2. `arm1_dr_grpo`                     : Handcrafted Dr. GRPO (unbiased centered advantage, length-unbiased loss)
  3. `arm2_cispo_clip_higher`           : Handcrafted CISPO + DAPO Clip-Higher (eps_low=0.20, eps_high=0.28)
  4. `arm3_luffy_handcrafted`           : Handcrafted LUFFY rational policy shaping p / (p + gamma) with mixed replay
  5. `arm4_online_mlp_controller`       : Anti-pattern black-box online SiLU MLP controller (measures RSI Tax %)
  6. `arm5_compiled_hetero_formula_rsi` : Frozen FormulaCompiler closure w*_compiled(p, r, H, A_hat) (<= 5 terms, ~0% RSI Tax)
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
import random
import re
from statistics import mean, stdev
from time import perf_counter
from typing import Callable, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from research_rl.blackbox_tlc_nsr.qwen_runtime import Generation
from research_rl.blackbox_tlc_nsr.real_tasks import interpret as ast_interpret
from research_rl.c1_advisor_baselines.stats_ci import (
    paired_comparison_summary,
    summarize_binary_metric,
)
from research_rl.staged_apex_pipeline.trajectory_warmup import low_var_kl

from .compiler import CompiledFormula, FormulaCompiler
from .guards import (
    assert_zero_hooks,
    clear_device_cache,
    normalize_text,
    verify_zero_overlap_splits,
)
from .hetero_net import SafeHeteroFormulaNet, fit_safe_hetero_formula
from .track_b_distill import HomoSiLUMLP

TRACK_A_ARMS: tuple[str, ...] = (
    "arm0_frozen_base",
    "arm1_dr_grpo",
    "arm2_cispo_clip_higher",
    "arm3_luffy_handcrafted",
    "arm4_online_mlp_controller",
    "arm5_compiled_hetero_formula_rsi",
)

HANDCRAFTED_RL_ARMS: tuple[str, ...] = (
    "arm1_dr_grpo",
    "arm2_cispo_clip_higher",
    "arm3_luffy_handcrafted",
)

_INT_RE = re.compile(r"(-?(?:0|[1-9][0-9]{0,6}))", re.ASCII)
_STATE_RE = re.compile(r"\b([ABCD])\b", re.ASCII)
_BOOL_RE = re.compile(r"\b(TRUE|FALSE)\b", re.ASCII)


@dataclass(frozen=True, slots=True)
class RLTask:
    id: str
    domain: str        # "a", "b", "c_fsm", "c_bool"
    split: str         # "meta_train", "meta_val", "eval_train", "heldout_id_200", "heldout_ood_100"
    prompt: str
    answer: str
    answer_style: str  # "int", "state", "bool"
    content: str


@dataclass(frozen=True)
class TrackADatasetBundle:
    meta_train: tuple[RLTask, ...]
    meta_val: tuple[RLTask, ...]
    eval_train: tuple[RLTask, ...]
    heldout_id_200: tuple[RLTask, ...]
    heldout_ood_100: tuple[RLTask, ...]
    overlap_audit: dict[str, object]

    @property
    def heldout_all(self) -> tuple[RLTask, ...]:
        return self.heldout_id_200 + self.heldout_ood_100

    def as_split_dict(self) -> dict[str, tuple[RLTask, ...]]:
        return {
            "meta_train": self.meta_train,
            "meta_val": self.meta_val,
            "eval_train": self.eval_train,
            "heldout_id_200": self.heldout_id_200,
            "heldout_ood_100": self.heldout_ood_100,
        }


def verify_rl_answer(task: RLTask, text: str) -> dict[str, object]:
    """Exact deterministic verifier for Domain A (int), Domain B (int), and OOD Domain C (state/bool)."""
    cleaned = str(text).strip()
    upper = cleaned.upper()
    extracted = ""
    format_ok = False
    if task.answer_style == "int":
        matches = _INT_RE.findall(cleaned)
        if matches:
            extracted = matches[0]
            format_ok = cleaned == extracted or len(cleaned) <= len(extracted) + 4
    elif task.answer_style == "state":
        matches = _STATE_RE.findall(upper)
        if matches:
            extracted = matches[0]
            format_ok = upper == extracted or len(upper) <= 4
    elif task.answer_style == "bool":
        matches = _BOOL_RE.findall(upper)
        if matches:
            extracted = matches[0]
            format_ok = upper == extracted or len(upper) <= 8
    correct = extracted == task.answer
    garbled = (not cleaned) or (len(cleaned) > 48)
    reward = 1.0 if (correct and not garbled) else 0.0
    return {
        "correct": bool(correct),
        "format_ok": bool(format_ok),
        "garbled": bool(garbled),
        "extracted": extracted,
        "reward": float(reward),
    }


# ---------------------------------------------------------------------------
# 1. Strict Zero-Overlap 5-Split Dataset Generator
# ---------------------------------------------------------------------------

def _gen_unique_domain_a(count: int, split: str, rng: random.Random, used: set[str], serial_start: int) -> list[RLTask]:
    out: list[RLTask] = []
    idx = serial_start
    while len(out) < count:
        style = idx % 4
        a = rng.randint(7, 45)
        b = rng.randint(3, 25)
        c = rng.randint(2, 11)
        if style == 0:
            prompt = f"What is {a} + {b}? Reply with ONLY the integer."
            ans = str(a + b)
            content = f"h48_a0:{a}+{b}"
        elif style == 1:
            prompt = f"What is {a} + {b} - {c}? Reply with ONLY the integer."
            ans = str(a + b - c)
            content = f"h48_a1:{a}+{b}-{c}"
        elif style == 2:
            mod = c + 3
            prompt = f"What is ({a} + {b}) % {mod}? Reply with ONLY the integer."
            ans = str((a + b) % mod)
            content = f"h48_a2:({a}+{b})%{mod}"
        else:
            k = rng.randint(2, 5)
            prompt = f"What is ({k} * {b}) - {c}? Reply with ONLY the integer."
            ans = str(k * b - c)
            content = f"h48_a3:({k}*{b})-{c}"
        key = normalize_text(prompt)
        ckey = normalize_text(content)
        if key not in used and ckey not in used:
            used.add(key)
            used.add(ckey)
            out.append(
                RLTask(
                    id=f"h48-a-{split}-{len(out):03d}",
                    domain="a",
                    split=split,
                    prompt=prompt,
                    answer=ans,
                    answer_style="int",
                    content=content,
                )
            )
        idx += 1
    return out


def _gen_unique_domain_b(count: int, split: str, rng: random.Random, used: set[str], serial_start: int) -> list[RLTask]:
    out: list[RLTask] = []
    idx = serial_start
    while len(out) < count:
        style = idx % 4
        x = rng.randint(4, 38)
        d = rng.randint(2, 14)
        if style == 0:
            src = f"x = {x}\nx = x + {d}"
        elif style == 1:
            src = f"x = {x}\ny = {d}\nx = x - y"
        elif style == 2:
            thresh = rng.randint(8, 28)
            src = f"x = {x}\nif x > {thresh}:\n    x = x - {d}\nelse:\n    x = x + {d}"
        else:
            src = f"x = {x}\nif x % 2 == 0:\n    x = x // 2\nelse:\n    x = x + {d}"
        state = ast_interpret(src)
        ans = str(state["x"])
        prompt = f"Trace the Python code and reply with ONLY the final integer x:\n{src}"
        key = normalize_text(prompt)
        ckey = normalize_text(src)
        if key not in used and ckey not in used:
            used.add(key)
            used.add(ckey)
            out.append(
                RLTask(
                    id=f"h48-b-{split}-{len(out):03d}",
                    domain="b",
                    split=split,
                    prompt=prompt,
                    answer=ans,
                    answer_style="int",
                    content=src,
                )
            )
        idx += 1
    return out


def _gen_unique_domain_c_ood(count: int, split: str, rng: random.Random, used: set[str]) -> list[RLTask]:
    """Generate count unseen OOD Domain C tasks (half 4-state cyclic FSM, half 3-var boolean rules)."""
    n_fsm = count // 2
    n_bool = count - n_fsm
    states = ("A", "B", "C", "D")

    # Exhaustive 96-element pool of 2-step cyclic FSMs, shuffled deterministically
    fsm_pool: list[tuple[str, int, int, int, int]] = []
    for s0 in states:
        for step1 in (1, 2, 3):
            for step0 in (1, 2, 3):
                if step1 == step0:
                    continue
                for sig1 in (0, 1):
                    for sig2 in (0, 1):
                        fsm_pool.append((s0, step1, step0, sig1, sig2))
    rng.shuffle(fsm_pool)

    out: list[RLTask] = []
    for s0, step1, step0, sig1, sig2 in fsm_pool:
        if len(out) >= n_fsm:
            break
        idx = states.index(s0)
        idx = (idx + (step1 if sig1 == 1 else step0)) % 4
        idx = (idx + (step1 if sig2 == 1 else step0)) % 4
        ans = states[idx]
        prompt = (
            f"State cycle: A -> B -> C -> D -> A.\n"
            f"Rule: signal 1 moves +{step1} steps; signal 0 moves +{step0} steps.\n"
            f"Start at {s0}. Apply signals [{sig1}, {sig2}] in order.\n"
            f"Reply with ONLY the final state letter (A, B, C, or D)."
        )
        content = f"h48_fsm:{s0}:{step1}:{step0}:{sig1}:{sig2}"
        key, ckey = normalize_text(prompt), normalize_text(content)
        if key not in used and ckey not in used:
            used.add(key)
            used.add(ckey)
            out.append(
                RLTask(
                    id=f"h48-cfsm-{split}-{len(out):03d}",
                    domain="c_fsm",
                    split=split,
                    prompt=prompt,
                    answer=ans,
                    answer_style="state",
                    content=content,
                )
            )

    # 8 distinct 3-var boolean rules x 8 truth assignments = 64 unique boolean tasks
    bool_rules: tuple[tuple[str, Callable[[bool, bool, bool], bool]], ...] = (
        ("(P AND (NOT Q)) OR (Q AND R)", lambda p, q, r: (p and (not q)) or (q and r)),
        ("(P OR Q) AND (NOT R)", lambda p, q, r: (p or q) and (not r)),
        ("(NOT P) OR (Q AND (NOT R))", lambda p, q, r: (not p) or (q and (not r))),
        ("(P AND R) OR ((NOT P) AND Q)", lambda p, q, r: (p and r) or ((not p) and q)),
        ("(P AND Q) OR ((NOT Q) AND R)", lambda p, q, r: (p and q) or ((not q) and r)),
        ("((NOT P) AND (NOT R)) OR (P AND Q)", lambda p, q, r: ((not p) and (not r)) or (p and q)),
        ("(Q OR R) AND (NOT (P AND Q))", lambda p, q, r: (q or r) and (not (p and q))),
        ("(P OR (NOT R)) AND (Q OR R)", lambda p, q, r: (p or (not r)) and (q or r)),
    )
    bool_pool: list[tuple[int, bool, bool, bool]] = []
    for rid in range(len(bool_rules)):
        for p_v in (False, True):
            for q_v in (False, True):
                for r_v in (False, True):
                    bool_pool.append((rid, p_v, q_v, r_v))
    rng.shuffle(bool_pool)

    bool_added = 0
    for rid, p_v, q_v, r_v in bool_pool:
        if bool_added >= n_bool:
            break
        expr, fn = bool_rules[rid]
        ans = "TRUE" if fn(p_v, q_v, r_v) else "FALSE"
        prompt = (
            f"Evaluate the boolean rule: {expr}.\n"
            f"Given P={str(p_v).upper()}, Q={str(q_v).upper()}, R={str(r_v).upper()}.\n"
            f"Reply with ONLY TRUE or FALSE."
        )
        content = f"h48_bool:{rid}:{int(p_v)}{int(q_v)}{int(r_v)}"
        key, ckey = normalize_text(prompt), normalize_text(content)
        if key not in used and ckey not in used:
            used.add(key)
            used.add(ckey)
            bool_added += 1
            out.append(
                RLTask(
                    id=f"h48-cbool-{split}-{bool_added - 1:03d}",
                    domain="c_bool",
                    split=split,
                    prompt=prompt,
                    answer=ans,
                    answer_style="bool",
                    content=content,
                )
            )
    return out


def build_track_a_dataset(*, quick: bool = False, seed: int = 2026048) -> TrackADatasetBundle:
    """Build strict 5-split zero-leakage dataset (formal: 48/48/64/200/100 -> N=300 heldout)."""
    rng = random.Random(int(seed))
    used: set[str] = set()

    if quick:
        n_meta_tr, n_meta_va, n_eval_tr, n_id, n_ood = 12, 12, 16, 20, 10
    else:
        n_meta_tr, n_meta_va, n_eval_tr, n_id, n_ood = 48, 48, 64, 200, 100

    def _ab_pair(total: int, split: str, serial_base: int) -> tuple[RLTask, ...]:
        na = total // 2
        nb = total - na
        items = _gen_unique_domain_a(na, split, rng, used, serial_base) + _gen_unique_domain_b(
            nb, split, rng, used, serial_base + 1000
        )
        rng.shuffle(items)
        return tuple(items)

    meta_train = _ab_pair(n_meta_tr, "meta_train", 100)
    meta_val = _ab_pair(n_meta_va, "meta_val", 2000)
    eval_train = _ab_pair(n_eval_tr, "eval_train", 4000)
    heldout_id = _ab_pair(n_id, "heldout_id_200", 6000)
    heldout_ood = tuple(_gen_unique_domain_c_ood(n_ood, "heldout_ood_100", rng, used))

    splits = {
        "meta_train": meta_train,
        "meta_val": meta_val,
        "eval_train": eval_train,
        "heldout_id_200": heldout_id,
        "heldout_ood_100": heldout_ood,
    }
    audit = verify_zero_overlap_splits(splits)
    return TrackADatasetBundle(
        meta_train=meta_train,
        meta_val=meta_val,
        eval_train=eval_train,
        heldout_id_200=heldout_id,
        heldout_ood_100=heldout_ood,
        overlap_audit=audit,
    )


# ---------------------------------------------------------------------------
# 2. LoRA Context, Differentiable Teacher-Forcing with Top-64 Entropy, and Chunked Eval
# ---------------------------------------------------------------------------

@contextmanager
def active_lora_adapter(runtime, *, seed: int, rank: int = 8, alpha: float = 16.0):
    """Manage a temporary LoRA adapter and guarantee pristine base restoration on exit."""
    params = runtime.start_adapter(seed=seed, rank=rank, alpha=alpha)
    try:
        yield params
    finally:
        runtime.restore_base()
        runtime.assert_pristine()
        clear_device_cache(runtime.device)


def teacher_forcing_with_entropy(
    runtime,
    sequences: Sequence[tuple[list[int], list[int]]],
    *,
    temperature: float = 1.0,
) -> tuple[list[Tensor], list[Tensor]]:
    """Compute per-token differentiable logprobs AND normalized top-64 predictive entropy H in [0, 1]."""
    if hasattr(runtime, "teacher_forcing_with_entropy"):
        return runtime.teacher_forcing_with_entropy(sequences, temperature=temperature)

    max_length = max(len(p) + len(c) - 1 for p, c in sequences)
    pad_id = runtime.tokenizer.pad_token_id
    rows, masks, positions = [], [], set()
    for prompt, completion in sequences:
        p, c = list(prompt), list(completion)
        padding = max_length - len(p) - len(c) + 1
        rows.append(p + c[:-1] + [pad_id] * padding)
        masks.append([1] * (len(p) + len(c) - 1) + [0] * padding)
        positions.update(range(len(p) - 1, len(p) + len(c) - 1))
    positions_sorted = sorted(positions)
    logits = runtime.forward(
        rows,
        masks,
        logits_to_keep=torch.tensor(positions_sorted, device=runtime.device),
    ).logits
    offsets = {pos: i for i, pos in enumerate(positions_sorted)}

    lps: list[Tensor] = []
    ents: list[Tensor] = []
    log64 = math.log(64.0)
    for i, (prompt, completion) in enumerate(sequences):
        start = offsets[len(prompt) - 1]
        predicted = logits[i, start : start + len(completion)].float() / float(temperature)
        targets = torch.as_tensor(completion, dtype=torch.long, device=runtime.device)
        lp = predicted.gather(-1, targets[:, None]).squeeze(-1) - predicted.logsumexp(dim=-1)
        with torch.no_grad():
            k = min(64, predicted.shape[-1])
            top_l = torch.topk(predicted, k=k, dim=-1).values
            p_k = F.softmax(top_l, dim=-1)
            lp_k = F.log_softmax(top_l, dim=-1)
            ent = (-(p_k * lp_k).sum(dim=-1) / max(math.log(k), log64 * 0.5)).clamp(0.0, 1.0)
        lps.append(lp)
        ents.append(ent)
    return lps, ents


@torch.no_grad()
def evaluate_tasks_chunked(
    runtime,
    tasks: Sequence[RLTask],
    *,
    max_new_tokens: int = 10,
    chunk_size: int = 32,
    seed: int = 0,
) -> dict[str, object]:
    """Chunked greedy Pass@1 + completion-entropy evaluation with periodic MPS cache clearing."""
    outcomes: list[int] = []
    format_oks: list[int] = []
    entropies: list[float] = []
    mean_probs: list[float] = []

    for start in range(0, len(tasks), chunk_size):
        chunk = tasks[start : start + chunk_size]
        gens = runtime.generate(
            [t.prompt for t in chunk],
            draws=1,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            seed=seed + start,
            use_cache=True,
        )
        seqs = [
            (list(g.prompt_ids), list(g.completion_ids) if g.completion_ids else [runtime.tokenizer.eos_token_id])
            for g in gens
        ]
        _, chunk_ents = teacher_forcing_with_entropy(runtime, seqs)
        for t, g, ent_t in zip(chunk, gens, chunk_ents, strict=True):
            ver = verify_rl_answer(t, g.text)
            outcomes.append(1 if ver["reward"] > 0.5 else 0)
            format_oks.append(1 if ver["format_ok"] else 0)
            entropies.append(float(ent_t.mean().item()))
            if g.model_logprobs:
                mean_probs.append(float(math.exp(max(-20.0, sum(g.model_logprobs) / len(g.model_logprobs)))))
            else:
                mean_probs.append(0.0)
        clear_device_cache(runtime.device)

    n = max(len(outcomes), 1)
    return {
        "pass_at_1": float(sum(outcomes) / n),
        "format_rate": float(sum(format_oks) / n),
        "mean_entropy": float(sum(entropies) / n),
        "mean_token_prob": float(sum(mean_probs) / n),
        "correct_count": int(sum(outcomes)),
        "total": int(len(outcomes)),
        "outcomes": outcomes,
    }


def compute_centered_advantages(rewards: Sequence[float], draws: int) -> list[float]:
    """Dr. GRPO unbiased group-centered advantage A_i = R_i - mean(R_group) (NO std division bias)."""
    advs: list[float] = []
    for start in range(0, len(rewards), draws):
        grp = [float(r) for r in rewards[start : start + draws]]
        mu = sum(grp) / len(grp)
        advs.extend([r - mu for r in grp])
    return advs


def compute_standardized_advantages(rewards: Sequence[float], draws: int) -> list[float]:
    """Group-relative standardized advantage (R_i - mean) / (std + 1e-6)."""
    advs: list[float] = []
    for start in range(0, len(rewards), draws):
        grp = [float(r) for r in rewards[start : start + draws]]
        mu = sum(grp) / len(grp)
        std = math.sqrt(sum((r - mu) ** 2 for r in grp) / len(grp))
        if std < 1e-8:
            advs.extend([0.0] * len(grp))
        else:
            advs.extend([(r - mu) / (std + 1e-6) for r in grp])
    return advs


# ---------------------------------------------------------------------------
# 3. Unified Matched-Budget RL Runner Supporting All 5 Trained Arms
# ---------------------------------------------------------------------------

def run_single_rl_arm(
    runtime,
    train_tasks: Sequence[RLTask],
    *,
    arm_name: str,
    steps: int,
    draws: int = 4,
    prompts_per_rollout: int = 4,
    updates_per_rollout: int = 2,
    max_active_per_update: int = 8,
    lr: float = 2.8e-4,
    weight_decay: float = 0.01,
    kl_beta: float = 0.05,
    clip_norm: float = 1.0,
    max_new_tokens: int = 10,
    temperature: float = 0.75,
    top_p: float = 0.95,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    seed: int = 0,
    compiled_formula: CompiledFormula | None = None,
    online_mlp: nn.Module | None = None,
    eval_fn: Callable[[], dict[str, object]] | None = None,
) -> dict[str, object]:
    """Run one matched-budget RL arm with exact shared LoRA init, prompt order, and wall-clock/controller timing."""
    if arm_name not in TRACK_A_ARMS:
        raise ValueError(f"Unknown arm {arm_name}")

    adapter_seed = int(seed) * 10007 + 42
    prompt_gen = torch.Generator(device="cpu").manual_seed(int(seed) * 12347 + 53)
    train_started = perf_counter()
    controller_seconds = 0.0
    controller_calls = 0

    if arm_name == "arm0_frozen_base":
        runtime.assert_pristine()
        eval_out = eval_fn() if eval_fn is not None else {}
        return {
            "arm": arm_name,
            "seed": int(seed),
            "steps_executed": 0,
            "train_wall_seconds": 0.0,
            "controller_wall_seconds": 0.0,
            "controller_calls": 0,
            "controller_us_per_call": 0.0,
            "mean_rollout_reward": 0.0,
            "mean_kl": 0.0,
            "eval": eval_out,
        }

    if online_mlp is not None:
        online_mlp = online_mlp.eval().to(runtime.device)

    with active_lora_adapter(runtime, seed=adapter_seed, rank=lora_rank, alpha=lora_alpha) as params:
        optimizer = torch.optim.AdamW(list(params), lr=lr, weight_decay=weight_decay, foreach=False)
        prompt_order: list[int] = []
        verified_replay: list[tuple[list[int], list[int]]] = []
        rollout_rewards_all: list[float] = []
        kl_history: list[float] = []
        rollout_rounds = 0
        step_idx = 0

        while step_idx < steps:
            rollout_rounds += 1
            batch_p = min(prompts_per_rollout, len(train_tasks))
            while len(prompt_order) < batch_p:
                prompt_order.extend(torch.randperm(len(train_tasks), generator=prompt_gen).tolist())
            chosen = prompt_order[:batch_p]
            prompt_order = prompt_order[batch_p:]
            batch_tasks = [train_tasks[i] for i in chosen]

            generations = runtime.generate(
                [t.prompt for t in batch_tasks],
                draws=draws,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=int(seed) * 31337 + rollout_rounds * 97 + 7,
                use_cache=True,
            )

            rewards: list[float] = []
            for g in generations:
                task = batch_tasks[g.prompt_index]
                ver = verify_rl_answer(task, g.text)
                r = float(ver["reward"])
                rewards.append(r)
                if r > 0.5 and g.completion_ids:
                    verified_replay.append((list(g.prompt_ids), list(g.completion_ids)))
                    if len(verified_replay) > 32:
                        verified_replay = verified_replay[-32:]

            rollout_rewards_all.extend(rewards)
            if arm_name in ("arm1_dr_grpo", "arm4_online_mlp_controller", "arm5_compiled_hetero_formula_rsi"):
                advs = compute_centered_advantages(rewards, draws)
            else:
                advs = compute_standardized_advantages(rewards, draws)

            active_rows = [
                (g, advs[i])
                for i, g in enumerate(generations)
                if abs(advs[i]) > 1e-8 and len(g.completion_ids) > 0
            ]
            fallback_kl_only = False
            if not active_rows:
                fallback_kl_only = True
                active_rows = [
                    (g, 0.0)
                    for g in generations
                    if len(g.completion_ids) > 0
                ][: min(4, max_active_per_update)]
            else:
                pos_rows = [row for row in active_rows if row[1] > 0.0]
                neg_rows = [row for row in active_rows if row[1] < 0.0]
                half = max(1, max_active_per_update // 2)
                active_rows = pos_rows[:half] + neg_rows[: (max_active_per_update - min(len(pos_rows), half))]

            seqs = [(list(g.prompt_ids), list(g.completion_ids)) for g, _ in active_rows]
            row_advs = [adv for _, adv in active_rows]

            with torch.no_grad():
                old_lps, _ = teacher_forcing_with_entropy(runtime, seqs)
                old_lps = [lp.detach() for lp in old_lps]
                with runtime.adapter_enabled(False):
                    ref_lps, _ = teacher_forcing_with_entropy(runtime, seqs)
                    ref_lps = [lp.detach() for lp in ref_lps]

            n_updates = min(updates_per_rollout, steps - step_idx)
            for _micro in range(n_updates):
                prog_lr = step_idx / float(max(steps - 1, 1))
                lr_now = lr * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * prog_lr)))
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now
                optimizer.zero_grad(set_to_none=True)
                cur_lps, cur_ents = teacher_forcing_with_entropy(runtime, seqs)
                losses: list[Tensor] = []
                step_kls: list[float] = []

                for cur, old, ref, ent, adv in zip(cur_lps, old_lps, ref_lps, cur_ents, row_advs, strict=True):
                    kl = low_var_kl(cur, ref)
                    step_kls.append(float(kl.detach().item()))
                    if fallback_kl_only:
                        losses.append(kl_beta * kl)
                        continue

                    log_ratio = (cur - old).clamp(min=-8.0, max=8.0)
                    ratio = log_ratio.exp()
                    prob = cur.detach().clamp(min=-15.0, max=0.0).exp()

                    if arm_name == "arm1_dr_grpo":
                        # Dr. GRPO: unbiased centered advantage + length-unbiased sum / fixed reference length (4.0)
                        surr1 = ratio * float(adv)
                        surr2 = ratio.clamp(min=0.80, max=1.20) * float(adv)
                        pol = -torch.minimum(surr1, surr2).sum() / 4.0
                        losses.append(pol + kl_beta * kl)

                    elif arm_name == "arm2_cispo_clip_higher":
                        # CISPO + DAPO Clip-Higher: stop-grad clipped ratio [0.80, 1.28] preserves tail grads
                        t_c0 = perf_counter()
                        weight = ratio.detach().clamp(min=0.80, max=1.28) * float(adv)
                        controller_seconds += perf_counter() - t_c0
                        controller_calls += 1
                        pol = -(weight * cur).mean()
                        losses.append(pol + kl_beta * kl)

                    elif arm_name == "arm3_luffy_handcrafted":
                        # LUFFY handcrafted rational policy shaping f(p) = p / (p + gamma), gamma = 0.1
                        t_c0 = perf_counter()
                        luffy_shape = prob / (prob + 0.10)
                        weight = (ratio.detach().clamp(min=0.80, max=1.25) * luffy_shape * float(adv)).clamp(-2.0, 2.0)
                        controller_seconds += perf_counter() - t_c0
                        controller_calls += 1
                        pol = -(weight * cur).mean()
                        losses.append(pol + kl_beta * kl)

                    elif arm_name == "arm4_online_mlp_controller":
                        assert online_mlp is not None
                        t_c0 = perf_counter()
                        with torch.no_grad():
                            feat = torch.stack(
                                [
                                    prob,
                                    ratio.detach().clamp(min=0.2, max=2.5),
                                    ent.detach().clamp(min=0.0, max=1.0),
                                    torch.full_like(prob, float(adv)),
                                ],
                                dim=-1,
                            )
                            weight = online_mlp(feat).detach().clamp(-2.0, 2.0)
                        controller_seconds += perf_counter() - t_c0
                        controller_calls += 1
                        pol = -(weight * cur).mean()
                        losses.append(pol + kl_beta * kl)

                    elif arm_name == "arm5_compiled_hetero_formula_rsi":
                        assert compiled_formula is not None
                        t_c0 = perf_counter()
                        with torch.no_grad():
                            feat = torch.stack(
                                [
                                    prob,
                                    ratio.detach().clamp(min=0.2, max=2.5),
                                    ent.detach().clamp(min=0.0, max=1.0),
                                    torch.full_like(prob, float(adv)),
                                ],
                                dim=-1,
                            )
                            weight = compiled_formula(feat).detach().clamp(-2.0, 2.0)
                        controller_seconds += perf_counter() - t_c0
                        controller_calls += 1
                        pol = -(weight * cur).mean()
                        losses.append(pol + kl_beta * kl)

                # LUFFY mixed off-policy replay term (shaped by p / (p + 0.1)) when verified traces exist
                if arm_name == "arm3_luffy_handcrafted" and verified_replay and not fallback_kl_only:
                    rep_seq = [verified_replay[(step_idx + rollout_rounds) % len(verified_replay)]]
                    rep_lps, _ = teacher_forcing_with_entropy(runtime, rep_seq)
                    rp = rep_lps[0].detach().clamp(min=-15.0, max=0.0).exp()
                    luffy_w = (rp / (rp + 0.10)).detach()
                    losses.append(-0.20 * (luffy_w * rep_lps[0]).mean())

                loss = torch.stack(losses).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss in {arm_name} at step {step_idx}")
                loss.backward()
                runtime.assert_frozen()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(list(params), clip_norm).item())
                if not math.isfinite(grad_norm):
                    raise RuntimeError(f"Non-finite grad_norm in {arm_name} at step {step_idx}")
                optimizer.step()
                kl_history.append(sum(step_kls) / max(len(step_kls), 1))
                step_idx += 1

            clear_device_cache(runtime.device)

        train_wall = perf_counter() - train_started
        eval_out = eval_fn() if eval_fn is not None else {}

    return {
        "arm": arm_name,
        "seed": int(seed),
        "steps_executed": int(step_idx),
        "rollout_rounds": int(rollout_rounds),
        "train_wall_seconds": float(train_wall),
        "controller_wall_seconds": float(controller_seconds),
        "controller_wall_ms": float(controller_seconds * 1e3),
        "controller_calls": int(controller_calls),
        "controller_us_per_call": float(controller_seconds * 1e6 / max(controller_calls, 1)),
        "controller_share_of_train_pct": float(100.0 * controller_seconds / max(train_wall, 1e-9)),
        "mean_rollout_reward": float(sum(rollout_rewards_all) / max(len(rollout_rewards_all), 1)),
        "mean_kl": float(sum(kl_history) / max(len(kl_history), 1)),
        "eval": eval_out,
    }


# ---------------------------------------------------------------------------
# 4. Outer-Loop Formula Meta-Discovery (STRICTLY meta_train / meta_val ONLY)
# ---------------------------------------------------------------------------

def _meta_health_score(val_metrics: dict[str, object]) -> float:
    """Verifier Pass@1 + entropy health meta-objective (STRICTLY NO validation NLL!)."""
    p1 = float(val_metrics["pass_at_1"])
    ent = float(val_metrics["mean_entropy"])
    # Penalize severe entropy collapse (< 0.05) or runaway flat entropy (> 0.85)
    collapse_pen = 0.20 * max(0.0, 0.05 - ent)
    explode_pen = 0.10 * max(0.0, ent - 0.85)
    return float(p1 - collapse_pen - explode_pen)


def discover_rl_formula_outer_loop(
    runtime,
    dataset: TrackADatasetBundle,
    *,
    quick: bool = False,
    max_terms: int = 5,
    eval_chunk_size: int = 32,
    seed: int = 48,
) -> dict[str, object]:
    """Outer-loop meta-discovery on meta_train/meta_val ONLY using SafeHeteroFormulaNet + FormulaCompiler.

    NEVER touches eval_train, heldout_id_200, or heldout_ood_100.
    NEVER uses validation NLL as a selection or rollback criterion (Pass@1 + entropy health ONLY).
    Also trains the matched-budget `online_mlp_controller` on the exact same meta-discovered target.
    """
    t0 = perf_counter()
    feature_names = ("p", "r", "H", "A_hat")

    # Step 1: Collect real meta_train rollout feature distribution (p, r, H, A_hat)
    runtime.assert_pristine()
    n_probe = min(len(dataset.meta_train), 8 if quick else 24)
    probe_tasks = dataset.meta_train[:n_probe]
    gens = runtime.generate(
        [t.prompt for t in probe_tasks],
        draws=4,
        max_new_tokens=10,
        temperature=0.75,
        top_p=0.95,
        seed=seed * 131 + 1,
        use_cache=True,
    )
    rewards = [float(verify_rl_answer(probe_tasks[g.prompt_index], g.text)["reward"]) for g in gens]
    advs = compute_centered_advantages(rewards, 4)
    seqs = [
        (list(g.prompt_ids), list(g.completion_ids) if g.completion_ids else [runtime.tokenizer.eos_token_id])
        for g in gens
    ]
    with torch.no_grad():
        lps, ents = teacher_forcing_with_entropy(runtime, seqs)

    feat_rows: list[Tensor] = []
    rng_g = torch.Generator(device="cpu").manual_seed(seed * 919 + 3)
    for lp, ent, adv in zip(lps, ents, advs, strict=True):
        prob = lp.detach().cpu().clamp(min=-15.0, max=0.0).exp()
        # Simulate realistic on-policy ratio perturbation around 1.0 as seen during multi-microstep RL updates
        ratio = torch.exp(torch.randn(prob.shape, generator=rng_g) * 0.14).clamp(0.5, 1.8)
        ent_c = ent.detach().cpu().clamp(0.0, 1.0)
        adv_c = torch.full_like(prob, float(adv))
        feat_rows.append(torch.stack([prob, ratio, ent_c, adv_c], dim=-1))
    # Augment with boundary support points so the formula manifold is well-conditioned across all (p, r, H, A_hat)
    n_aug = 64 if quick else 192
    aug_p = torch.rand(n_aug, generator=rng_g) * 0.96 + 0.02
    aug_r = torch.rand(n_aug, generator=rng_g) * 1.4 + 0.4
    aug_h = torch.rand(n_aug, generator=rng_g) * 0.95 + 0.02
    aug_a = torch.rand(n_aug, generator=rng_g) * 2.0 - 1.0
    feat_rows.append(torch.stack([aug_p, aug_r, aug_h, aug_a], dim=-1))

    x_all = torch.cat(feat_rows, dim=0).float()
    perm = torch.randperm(x_all.shape[0], generator=rng_g)
    x_all = x_all[perm]
    n_split = max(16, int(0.75 * x_all.shape[0]))
    x_tr, x_va = x_all[:n_split], x_all[n_split:]

    # Frozen meta_val baseline for reference
    frozen_meta_val = evaluate_tasks_chunked(
        runtime,
        dataset.meta_val,
        max_new_tokens=10,
        chunk_size=eval_chunk_size,
        seed=seed + 500,
    )
    frozen_meta_score = _meta_health_score(frozen_meta_val)

    # Step 2: Continuous candidate hypothesis bank over RL shaping families
    # Each tuple: (cand_name, gamma_p, ent_beta, ratio_alpha, scale_a, pos_boost)
    # Candidate shaping law maps (p, r, H, A_hat) -> target weight in [-2, 2],
    # which SafeHeteroFormulaNet learns on its continuous primitive manifold and hard-zero compiles!
    base_candidates = [
        ("cand0_rational_ent_mild", 0.15, 0.35, 0.15, 1.15, 0.15),
        ("cand1_high_conf_rational", 0.08, 0.15, 0.25, 1.25, 0.10),
        ("cand2_entropy_explorative", 0.25, 0.55, 0.10, 1.10, 0.25),
        ("cand3_ratio_damped_luffy", 0.12, 0.25, 0.35, 1.20, 0.05),
    ]
    if quick:
        base_candidates = base_candidates[:3]

    def _target_fn(x: Tensor, params: tuple[float, float, float, float, float]) -> Tensor:
        gamma_p, ent_beta, ratio_alpha, scale_a, pos_boost = params
        p = x[:, 0]
        r = x[:, 1]
        h = x[:, 2]
        a = x[:, 3]
        # Smooth continuous shaping target combining rational probability weighting, entropy damping, and ratio moderation
        p_term = p / torch.sqrt((p + gamma_p) ** 2 + 1e-4)
        ent_gate = torch.tanh(1.0 / torch.sqrt((h + 0.35) ** 2 + 1e-4))
        r_mod = 1.0 + ratio_alpha * torch.tanh(r - 1.0)
        raw = scale_a * a * (0.55 + 0.45 * p_term) * (1.0 - ent_beta * h + 0.25 * ent_gate) * r_mod + pos_boost * a * (1.0 - p)
        return torch.clamp(raw, -2.0, 2.0)

    inner_meta_steps = 4 if quick else 10
    hetero_fit_steps = 110 if quick else 220

    trial_records: list[dict[str, object]] = []
    best_record: dict[str, object] | None = None
    best_net: SafeHeteroFormulaNet | None = None
    best_compiled: CompiledFormula | None = None
    best_target_params: tuple[float, float, float, float, float] | None = None

    def _eval_candidate(
        cand_name: str,
        t_params: tuple[float, float, float, float, float],
        cand_seed: int,
    ) -> tuple[dict[str, object], SafeHeteroFormulaNet, CompiledFormula]:
        y_tr = _target_fn(x_tr, t_params)
        y_va = _target_fn(x_va, t_params)
        fit_res = fit_safe_hetero_formula(
            x_tr,
            y_tr,
            x_va,
            y_va,
            feature_names=feature_names,
            out_clip=(-2.0, 2.0),
            steps=hetero_fit_steps,
            lr=0.03,
            max_terms=max_terms,
            seed=cand_seed,
            device="cpu",
        )
        net: SafeHeteroFormulaNet = fit_res["model"]  # type: ignore[assignment]
        comp = FormulaCompiler.compile(net, max_terms=max_terms)
        eq = FormulaCompiler.verify_equivalence(net, comp, x_va, atol=1e-6)
        if not eq["passed"]:
            raise RuntimeError(f"Outer-loop compiler equivalence failed on {cand_name}: {eq}")

        # Real inner RL trial on meta_train -> evaluated ONLY on meta_val via verifier Pass@1 + entropy health
        def _meta_val_eval() -> dict[str, object]:
            return evaluate_tasks_chunked(
                runtime,
                dataset.meta_val,
                max_new_tokens=10,
                chunk_size=eval_chunk_size,
                seed=seed + 500,
            )

        rl_res = run_single_rl_arm(
            runtime,
            dataset.meta_train,
            arm_name="arm5_compiled_hetero_formula_rsi",
            steps=inner_meta_steps,
            draws=4,
            prompts_per_rollout=4,
            updates_per_rollout=2,
            lr=2.8e-4,
            kl_beta=0.05,
            seed=seed,
            compiled_formula=comp,
            eval_fn=_meta_val_eval,
        )
        val_m = rl_res["eval"]
        m_score = _meta_health_score(val_m)  # type: ignore[arg-type]
        rec = {
            "candidate": cand_name,
            "expression": comp.expression,
            "active_terms": int(comp.active_term_count),
            "uses_kan_fallback": bool(comp.uses_kan_fallback),
            "compiler_max_abs_err": float(eq["max_abs_err"]),
            "meta_val_pass_at_1": float(val_m["pass_at_1"]),  # type: ignore[index]
            "meta_val_entropy": float(val_m["mean_entropy"]),  # type: ignore[index]
            "meta_health_score": float(m_score),
            "delta_vs_frozen_meta_val": float(val_m["pass_at_1"] - frozen_meta_val["pass_at_1"]),  # type: ignore[index]
            "train_wall_seconds": float(rl_res["train_wall_seconds"]),
        }
        return rec, net, comp

    for idx, (cname, *t_params_list) in enumerate(base_candidates):
        t_params = tuple(float(v) for v in t_params_list)
        rec, net, comp = _eval_candidate(cname, t_params, seed + idx * 17)  # type: ignore[arg-type]
        trial_records.append(rec)
        if best_record is None or float(rec["meta_health_score"]) > float(best_record["meta_health_score"]):
            best_record = rec
            best_net = net
            best_compiled = comp
            best_target_params = t_params  # type: ignore[assignment]

    # Step 3: One local evolutionary refinement round around the top meta_val winner (non-quick mode)
    assert best_target_params is not None and best_net is not None and best_compiled is not None and best_record is not None
    if not quick:
        g0, e0, r0, s0, b0 = best_target_params
        refined_params = (
            max(0.05, g0 * 0.85),
            max(0.05, min(0.65, e0 * 0.90)),
            r0,
            min(1.45, s0 * 1.08),
            b0 + 0.05,
        )
        rec_ref, net_ref, comp_ref = _eval_candidate("cand_refined_meta_opt", refined_params, seed + 99)
        trial_records.append(rec_ref)
        if float(rec_ref["meta_health_score"]) >= float(best_record["meta_health_score"]):
            best_record = rec_ref
            best_net = net_ref
            best_compiled = comp_ref
            best_target_params = refined_params

    # Step 4: Train matched-budget black-box online MLP controller (arm4) on the EXACT same best meta target!
    y_tr_best = _target_fn(x_tr, best_target_params)
    y_va_best = _target_fn(x_va, best_target_params)
    online_mlp = HomoSiLUMLP(in_features=4, hidden_dim=32, out_clip=(-2.0, 2.0), seed=seed)
    mlp_opt = torch.optim.AdamW(online_mlp.parameters(), lr=0.015, weight_decay=1e-4)
    for _ in range(hetero_fit_steps):
        mlp_opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(online_mlp(x_tr), y_tr_best)
        loss.backward()
        mlp_opt.step()
    online_mlp.eval()
    with torch.no_grad():
        mlp_val_mse = float(F.mse_loss(online_mlp(x_va), y_va_best).item())
        comp_val_mse = float(F.mse_loss(best_compiled(x_va), y_va_best).item())

    latency_audit = FormulaCompiler.benchmark_latency(
        best_net,
        best_compiled,
        online_mlp,
        x_va[:64],
        warmup=50 if quick else 150,
        iters=300 if quick else 1500,
    )

    return {
        "compiled_formula": best_compiled,
        "hetero_net": best_net,
        "online_mlp": online_mlp,
        "audit": {
            "val_nll_used_as_criterion": False,
            "meta_objective": "meta_val_verifier_pass_at_1_plus_entropy_health",
            "meta_splits_used_exclusively": ["meta_train", "meta_val"],
            "frozen_meta_val_pass_at_1": float(frozen_meta_val["pass_at_1"]),
            "frozen_meta_val_entropy": float(frozen_meta_val["mean_entropy"]),
            "frozen_meta_health_score": float(frozen_meta_score),
            "selected_candidate": best_record["candidate"],
            "compiled_expression": best_compiled.expression,
            "compiled_active_terms": int(best_compiled.active_term_count),
            "compiled_uses_kan_fallback": bool(best_compiled.uses_kan_fallback),
            "compiler_max_abs_err": float(best_record["compiler_max_abs_err"]),
            "compiled_meta_val_pass_at_1": float(best_record["meta_val_pass_at_1"]),
            "compiled_meta_val_entropy": float(best_record["meta_val_entropy"]),
            "compiled_meta_health_score": float(best_record["meta_health_score"]),
            "compiled_fit_val_mse": comp_val_mse,
            "online_mlp_fit_val_mse": mlp_val_mse,
            "latency_benchmark": latency_audit,
            "trials": trial_records,
            "outer_loop_wall_seconds": float(perf_counter() - t0),
        },
    }


# ---------------------------------------------------------------------------
# 5. Full Track A 6-Arm Showdown (eval_train -> N=300 heldout x 3 seeds)
# ---------------------------------------------------------------------------

def run_track_a_benchmark(
    runtime,
    *,
    seeds: Sequence[int] = (0, 1, 2),
    rl_steps: int = 20,
    max_terms: int = 5,
    eval_chunk_size: int = 32,
    quick: bool = False,
) -> dict[str, object]:
    """Execute full Track A two-tier RL RSI benchmark on unseen eval_train -> N=300 heldout x 3 seeds."""
    if quick:
        rl_steps = min(rl_steps, 4)
        eval_chunk_size = min(eval_chunk_size, 16)

    dataset = build_track_a_dataset(quick=quick)

    # Tier 1: Outer-loop meta-discovery (ONLY meta_train & meta_val)
    outer = discover_rl_formula_outer_loop(
        runtime,
        dataset,
        quick=quick,
        max_terms=max_terms,
        eval_chunk_size=eval_chunk_size,
        seed=48,
    )
    compiled_formula: CompiledFormula = outer["compiled_formula"]  # type: ignore[assignment]
    online_mlp: nn.Module = outer["online_mlp"]  # type: ignore[assignment]

    # Tier 2: Inner-loop 6-arm matched-budget showdown on completely unseen eval_train -> N=300 heldout
    arm_runs: dict[str, list[dict[str, object]]] = {arm: [] for arm in TRACK_A_ARMS}
    # Cache deterministic arm0_frozen_base evaluation once (greedy temp=0 is deterministic on identical weights!)
    frozen_eval_cache: dict[str, object] | None = None

    for seed in seeds:
        for arm_name in TRACK_A_ARMS:
            def _eval_heldout() -> dict[str, object]:
                nonlocal frozen_eval_cache
                if arm_name == "arm0_frozen_base" and frozen_eval_cache is not None:
                    return dict(frozen_eval_cache)
                id_res = evaluate_tasks_chunked(
                    runtime,
                    dataset.heldout_id_200,
                    max_new_tokens=10,
                    chunk_size=eval_chunk_size,
                    seed=int(seed) * 1000 + 1,
                )
                ood_res = evaluate_tasks_chunked(
                    runtime,
                    dataset.heldout_ood_100,
                    max_new_tokens=10,
                    chunk_size=eval_chunk_size,
                    seed=int(seed) * 1000 + 2,
                )
                all_outcomes = list(id_res["outcomes"]) + list(ood_res["outcomes"])  # type: ignore[arg-type]
                n_all = max(len(all_outcomes), 1)
                overall_p1 = float(sum(all_outcomes) / n_all)
                overall_ent = (
                    float(id_res["mean_entropy"]) * len(dataset.heldout_id_200)
                    + float(ood_res["mean_entropy"]) * len(dataset.heldout_ood_100)
                ) / float(n_all)
                packed = {
                    "overall_pass_at_1": overall_p1,
                    "overall_correct": int(sum(all_outcomes)),
                    "overall_total": int(len(all_outcomes)),
                    "overall_mean_entropy": float(overall_ent),
                    "overall_outcomes": all_outcomes,
                    "id_pass_at_1": float(id_res["pass_at_1"]),
                    "id_correct": int(id_res["correct_count"]),
                    "id_total": int(id_res["total"]),
                    "id_mean_entropy": float(id_res["mean_entropy"]),
                    "id_outcomes": list(id_res["outcomes"]),  # type: ignore[arg-type]
                    "ood_pass_at_1": float(ood_res["pass_at_1"]),
                    "ood_correct": int(ood_res["correct_count"]),
                    "ood_total": int(ood_res["total"]),
                    "ood_mean_entropy": float(ood_res["mean_entropy"]),
                    "ood_outcomes": list(ood_res["outcomes"]),  # type: ignore[arg-type]
                }
                if arm_name == "arm0_frozen_base":
                    frozen_eval_cache = dict(packed)
                return packed

            res = run_single_rl_arm(
                runtime,
                dataset.eval_train,
                arm_name=arm_name,
                steps=rl_steps,
                draws=4,
                prompts_per_rollout=4,
                updates_per_rollout=2,
                lr=2.8e-4,
                kl_beta=0.05,
                seed=int(seed),
                compiled_formula=compiled_formula if arm_name == "arm5_compiled_hetero_formula_rsi" else None,
                online_mlp=online_mlp if arm_name == "arm4_online_mlp_controller" else None,
                eval_fn=_eval_heldout,
            )
            arm_runs[arm_name].append(res)

    assert_zero_hooks(runtime.model, context="after Track A 6-arm benchmark")
    runtime.assert_pristine()

    # Aggregate 95% Wilson CI, 95% Bootstrap CI, wall-clock, and RSI Tax %
    ref_wall_dr_grpo = float(mean(float(r["train_wall_seconds"]) for r in arm_runs["arm1_dr_grpo"]))
    ref_wall_cispo = float(mean(float(r["train_wall_seconds"]) for r in arm_runs["arm2_cispo_clip_higher"]))

    arm_summaries: dict[str, dict[str, object]] = {}
    pooled_overall: dict[str, list[int]] = {}
    pooled_id: dict[str, list[int]] = {}
    pooled_ood: dict[str, list[int]] = {}

    for arm_name in TRACK_A_ARMS:
        runs = arm_runs[arm_name]
        per_seed_overall = [r["eval"]["overall_outcomes"] for r in runs]  # type: ignore[index]
        per_seed_id = [r["eval"]["id_outcomes"] for r in runs]            # type: ignore[index]
        per_seed_ood = [r["eval"]["ood_outcomes"] for r in runs]          # type: ignore[index]

        pooled_overall[arm_name] = [x for row in per_seed_overall for x in row]
        pooled_id[arm_name] = [x for row in per_seed_id for x in row]
        pooled_ood[arm_name] = [x for row in per_seed_ood for x in row]

        wall_vals = [float(r["train_wall_seconds"]) for r in runs]
        mean_wall = float(mean(wall_vals))
        ctrl_ms_vals = [float(r.get("controller_wall_ms", 0.0)) for r in runs]
        ctrl_us_vals = [float(r.get("controller_us_per_call", 0.0)) for r in runs]
        ctrl_share_vals = [float(r.get("controller_share_of_train_pct", 0.0)) for r in runs]

        rsi_tax_vs_dr_grpo = (
            float(100.0 * (mean_wall - ref_wall_dr_grpo) / max(ref_wall_dr_grpo, 1e-6))
            if arm_name != "arm0_frozen_base"
            else 0.0
        )
        rsi_tax_vs_cispo = (
            float(100.0 * (mean_wall - ref_wall_cispo) / max(ref_wall_cispo, 1e-6))
            if arm_name != "arm0_frozen_base"
            else 0.0
        )

        arm_summaries[arm_name] = {
            "overall": summarize_binary_metric(per_seed_overall, n_resamples=400 if quick else 2000, seed=48),
            "id_200": summarize_binary_metric(per_seed_id, n_resamples=400 if quick else 2000, seed=48),
            "ood_100": summarize_binary_metric(per_seed_ood, n_resamples=400 if quick else 2000, seed=48),
            "mean_entropy": float(mean(float(r["eval"]["overall_mean_entropy"]) for r in runs)),  # type: ignore[index]
            "train_wall_seconds_mean": mean_wall,
            "train_wall_seconds_std": float(stdev(wall_vals)) if len(wall_vals) > 1 else 0.0,
            "controller_wall_ms_mean": float(mean(ctrl_ms_vals)),
            "controller_us_per_call_mean": float(mean(ctrl_us_vals)),
            "controller_share_of_train_pct": float(mean(ctrl_share_vals)),
            "rsi_tax_pct_vs_dr_grpo": rsi_tax_vs_dr_grpo,
            "rsi_tax_pct_vs_cispo": rsi_tax_vs_cispo,
            "per_seed": [
                {
                    "seed": int(r["seed"]),
                    "steps_executed": int(r["steps_executed"]),
                    "train_wall_seconds": float(r["train_wall_seconds"]),
                    "controller_wall_ms": float(r.get("controller_wall_ms", 0.0)),
                    "controller_us_per_call": float(r.get("controller_us_per_call", 0.0)),
                    "mean_rollout_reward": float(r["mean_rollout_reward"]),
                    "mean_kl": float(r["mean_kl"]),
                    "overall_pass_at_1": float(r["eval"]["overall_pass_at_1"]),  # type: ignore[index]
                    "id_pass_at_1": float(r["eval"]["id_pass_at_1"]),            # type: ignore[index]
                    "ood_pass_at_1": float(r["eval"]["ood_pass_at_1"]),          # type: ignore[index]
                    "overall_mean_entropy": float(r["eval"]["overall_mean_entropy"]),  # type: ignore[index]
                }
                for r in runs
            ],
        }

    # Paired comparisons: arm5_compiled_hetero_formula_rsi vs every other arm (Overall, ID, OOD)
    n_boot = 400 if quick else 2000
    paired_vs_arm5: dict[str, dict[str, object]] = {}
    for other in TRACK_A_ARMS:
        if other == "arm5_compiled_hetero_formula_rsi":
            continue
        paired_vs_arm5[other] = {
            "overall": paired_comparison_summary(
                "arm5_compiled_hetero_formula_rsi",
                pooled_overall["arm5_compiled_hetero_formula_rsi"],
                other,
                pooled_overall[other],
                higher_is_better=True,
                n_resamples=n_boot,
                seed=48,
            ),
            "id_200": paired_comparison_summary(
                "arm5_compiled_hetero_formula_rsi",
                pooled_id["arm5_compiled_hetero_formula_rsi"],
                other,
                pooled_id[other],
                higher_is_better=True,
                n_resamples=n_boot,
                seed=48,
            ),
            "ood_100": paired_comparison_summary(
                "arm5_compiled_hetero_formula_rsi",
                pooled_ood["arm5_compiled_hetero_formula_rsi"],
                other,
                pooled_ood[other],
                higher_is_better=True,
                n_resamples=n_boot,
                seed=48,
            ),
        }

    # Identify strongest handcrafted RL baseline on overall pooled Pass@1
    strongest_handcrafted = max(
        HANDCRAFTED_RL_ARMS,
        key=lambda a: float(arm_summaries[a]["overall"]["mean"]),  # type: ignore[index]
    )
    cmp_best_hc = paired_vs_arm5[strongest_handcrafted]["overall"]
    diff_best_hc = float(cmp_best_hc["diff_a_minus_b"])  # type: ignore[index]
    p_best_hc = float(cmp_best_hc["mcnemar_exact_p"])   # type: ignore[index]

    if diff_best_hc > 0.0 and p_best_hc < 0.05:
        honest_verdict = "WIN"
    elif diff_best_hc < 0.0 and p_best_hc < 0.05:
        honest_verdict = "LOSS"
    else:
        honest_verdict = "TIE"

    return {
        "seeds": [int(s) for s in seeds],
        "rl_steps_per_seed": int(rl_steps),
        "dataset_overlap_audit": dataset.overlap_audit,
        "heldout_counts": {
            "heldout_id_200": len(dataset.heldout_id_200),
            "heldout_ood_100": len(dataset.heldout_ood_100),
            "heldout_total_per_seed": len(dataset.heldout_all),
            "pooled_total_across_seeds": len(dataset.heldout_all) * len(seeds),
        },
        "outer_loop_discovery": outer["audit"],
        "arms": arm_summaries,
        "paired_comparisons_arm5_vs_others": paired_vs_arm5,
        "honest_headline": {
            "discovered_compiled_formula": compiled_formula.expression,
            "discovered_active_terms": int(compiled_formula.active_term_count),
            "arm5_overall_pass_at_1": float(arm_summaries["arm5_compiled_hetero_formula_rsi"]["overall"]["mean"]),  # type: ignore[index]
            "arm5_overall_wilson_95_ci": arm_summaries["arm5_compiled_hetero_formula_rsi"]["overall"]["wilson_95_ci"],  # type: ignore[index]
            "strongest_handcrafted_arm": strongest_handcrafted,
            "strongest_handcrafted_overall_pass_at_1": float(arm_summaries[strongest_handcrafted]["overall"]["mean"]),  # type: ignore[index]
            "diff_arm5_minus_strongest_handcrafted": diff_best_hc,
            "mcnemar_exact_p_vs_strongest_handcrafted": p_best_hc,
            "verdict_vs_strongest_handcrafted": honest_verdict,
            "arm5_controller_share_of_train_pct": float(arm_summaries["arm5_compiled_hetero_formula_rsi"]["controller_share_of_train_pct"]),
            "arm4_online_mlp_controller_share_of_train_pct": float(arm_summaries["arm4_online_mlp_controller"]["controller_share_of_train_pct"]),
            "arm5_rsi_tax_pct_vs_cispo": float(arm_summaries["arm5_compiled_hetero_formula_rsi"]["rsi_tax_pct_vs_cispo"]),
            "arm4_rsi_tax_pct_vs_cispo": float(arm_summaries["arm4_online_mlp_controller"]["rsi_tax_pct_vs_cispo"]),
        },
    }


# ---------------------------------------------------------------------------
# 6. Lightweight Deterministic CPU Mock Runtime for Stdlib Unittests
# ---------------------------------------------------------------------------

class MockQwenRLRuntime:
    """Deterministic lightweight CPU mock matching QwenRuntime interface for end-to-end unittesting."""

    class _MockTokenizer:
        pad_token_id = 0
        eos_token_id = 1

    class _MockModel(nn.Module):
        def __init__(self, vocab: int = 32, hidden: int = 16) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, hidden)
            self.head = nn.Linear(hidden, vocab)
            self.adapter = nn.Parameter(torch.zeros(vocab))
            self.adapter_active = False

        def forward_logits(self, ids: Tensor) -> Tensor:
            h = self.embed(ids)
            logits = self.head(h)
            if self.adapter_active:
                logits = logits + self.adapter.view(1, 1, -1)
            return logits

    def __init__(self, *, vocab: int = 32) -> None:
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.tokenizer = self._MockTokenizer()
        self.model = self._MockModel(vocab=vocab)
        self._base_head = self.model.head.weight.detach().clone()
        self._has_adapter = False
        self._answer_pool = ("12", "18", "7", "A", "B", "TRUE", "FALSE")

    def assert_frozen(self) -> dict[str, object]:
        if not torch.equal(self.model.head.weight.detach(), self._base_head):
            raise RuntimeError("Mock frozen base weights drifted")
        return {"native_versions_unchanged": True}

    def assert_pristine(self, *, deep: bool = False) -> dict[str, object]:
        self.assert_frozen()
        if self._has_adapter:
            raise RuntimeError("Mock adapter was not cleaned up")
        return {"pristine": True}

    def start_adapter(self, *, seed: int, rank: int = 8, alpha: float = 16.0) -> list[nn.Parameter]:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        with torch.no_grad():
            self.model.adapter.copy_(torch.randn(self.model.adapter.shape, generator=gen) * 0.05)
        self.model.adapter.requires_grad_(True)
        self.model.adapter_active = True
        self._has_adapter = True
        return [self.model.adapter]

    def restore_base(self) -> None:
        with torch.no_grad():
            self.model.adapter.zero_()
        self.model.adapter.requires_grad_(False)
        self.model.adapter_active = False
        self._has_adapter = False

    @contextmanager
    def adapter_enabled(self, enabled: bool):
        prev = self.model.adapter_active
        self.model.adapter_active = bool(enabled)
        try:
            yield self
        finally:
            self.model.adapter_active = prev

    def _encode_prompt(self, prompt: str) -> list[int]:
        return [2 + (ord(ch) % 24) for ch in prompt[:16]] or [2]

    @torch.no_grad()
    def generate(
        self,
        prompts: Sequence[str],
        *,
        draws: int = 1,
        max_new_tokens: int = 10,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
        use_cache: bool = True,
    ) -> list[Generation]:
        rng = random.Random(int(seed))
        bias_boost = float(self.model.adapter.mean().item()) if self.model.adapter_active else 0.0
        out: list[Generation] = []
        for p_idx, prompt in enumerate(prompts):
            p_ids = self._encode_prompt(prompt)
            for d_idx in range(draws):
                # Infer expected answer style cleanly to test verifier paths deterministically
                if "TRUE or FALSE" in prompt:
                    pool = ("TRUE", "FALSE")
                elif "state letter" in prompt:
                    pool = ("A", "B", "C", "D")
                else:
                    # Extract numbers from prompt so some draws hit plausible integers
                    nums = [int(m) for m in re.findall(r"-?\d+", prompt)[:3]]
                    guess1 = str(sum(nums)) if nums else "10"
                    guess2 = str(nums[0] + nums[1] - nums[2]) if len(nums) >= 3 else "7"
                    guess3 = str(nums[0] - nums[1]) if len(nums) >= 2 else "4"
                    pool = (guess1, guess2, guess3, "0")
                idx = (p_idx + d_idx + (1 if bias_boost > 0.01 else 0)) % len(pool)
                if temperature > 0.0:
                    idx = rng.randrange(len(pool))
                text = pool[idx]
                c_ids = [2 + (ord(ch) % 24) for ch in text[:max_new_tokens]] or [3]
                out.append(
                    Generation(
                        prompt_index=p_idx,
                        draw_index=d_idx,
                        prompt_ids=p_ids,
                        completion_ids=c_ids,
                        text=text,
                        stop_reason="eos",
                        model_logprobs=[-0.7] * len(c_ids),
                        sampling_logprobs=[-0.7] * len(c_ids),
                    )
                )
        return out

    def teacher_forcing_with_entropy(
        self,
        sequences: Sequence[tuple[list[int], list[int]]],
        *,
        temperature: float = 1.0,
    ) -> tuple[list[Tensor], list[Tensor]]:
        lps: list[Tensor] = []
        ents: list[Tensor] = []
        for prompt, completion in sequences:
            seq = torch.tensor([prompt + completion[:-1]], dtype=torch.long)
            logits = self.model.forward_logits(seq)[0, len(prompt) - 1 :] / float(temperature)
            targets = torch.tensor(completion, dtype=torch.long)
            lp = logits.gather(-1, targets[:, None]).squeeze(-1) - logits.logsumexp(dim=-1)
            with torch.no_grad():
                p = F.softmax(logits, dim=-1)
                ent = (-(p * F.log_softmax(logits, dim=-1)).sum(dim=-1) / math.log(logits.shape[-1])).clamp(0.0, 1.0)
            lps.append(lp)
            ents.append(ent)
        return lps, ents


__all__ = [
    "HANDCRAFTED_RL_ARMS",
    "MockQwenRLRuntime",
    "RLTask",
    "TRACK_A_ARMS",
    "TrackADatasetBundle",
    "active_lora_adapter",
    "build_track_a_dataset",
    "compute_centered_advantages",
    "compute_standardized_advantages",
    "discover_rl_formula_outer_loop",
    "evaluate_tasks_chunked",
    "run_single_rl_arm",
    "run_track_a_benchmark",
    "teacher_forcing_with_entropy",
    "verify_rl_answer",
]
