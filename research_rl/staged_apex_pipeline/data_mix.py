"""Stage 1: Strict zero-overlap 5-partition dataset & configurable LM-anchor mixed training stream.

Constructs strictly disjoint partitions (verified for 0 ID & normalized prompt/content overlap):
  1. train_tasks      : Domain A (multi-step arithmetic/modular) + Domain B (Python AST code tracing)
  2. val_tasks        : Disjoint Domain A+B validation set (for early stopping / guard monitoring ONLY)
  3. heldout_id_test  : Disjoint Domain A+B held-out test set (in-domain capability ceiling)
  4. heldout_ood_test : Unseen OOD Domain C (4-state cyclic FSM + 3-var boolean rules; NEVER trained on)
  5. lm_anchor_train / lm_anchor_test : Disjoint general-prose LM anchor splits (never touches the 4 locked .md docs)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import re
import unicodedata
from typing import Sequence

import torch

from research_rl.blackbox_tlc_nsr.real_tasks import (
    build_tasks as build_predecessor_tasks,
    interpret as ast_interpret,
    normalize_content,
)

from .guards import verify_zero_overlap_splits


@dataclass(frozen=True, slots=True)
class ApexTask:
    """Single deterministic task or LM anchor item."""

    id: str
    domain: str           # "a", "b", "c", "lm"
    split: str            # "train_tasks", "val_tasks", "heldout_id_test", "heldout_ood_test",
                          # "lm_anchor_train", "lm_anchor_test"
    prompt: str
    answer: str
    answer_style: str     # "int", "state", "bool", "lm"
    content: str
    source: str
    initial_hint: str = ""  # Optional initial variable value for hard-negative echo diagnosis


@dataclass(frozen=True)
class MixedStreamItem:
    """One slot inside a mixed training stream."""

    kind: str  # "task" or "lm_anchor"
    task: ApexTask


@dataclass(frozen=True)
class MixedDatasetBundle:
    """Strict 5-group (6-split) zero-overlap dataset bundle."""

    train_tasks: tuple[ApexTask, ...]
    val_tasks: tuple[ApexTask, ...]
    heldout_id_test: tuple[ApexTask, ...]
    heldout_ood_test: tuple[ApexTask, ...]
    lm_anchor_train: tuple[ApexTask, ...]
    lm_anchor_test: tuple[ApexTask, ...]
    anchor_ratio: float
    overlap_audit: dict[str, object]
    split_manifest: dict[str, dict[str, object]]

    def as_split_dict(self) -> dict[str, tuple[ApexTask, ...]]:
        return {
            "train_tasks": self.train_tasks,
            "val_tasks": self.val_tasks,
            "heldout_id_test": self.heldout_id_test,
            "heldout_ood_test": self.heldout_ood_test,
            "lm_anchor_train": self.lm_anchor_train,
            "lm_anchor_test": self.lm_anchor_test,
        }


_SOURCES = {
    "a": "Deterministic multi-step integer arithmetic and modular reasoning calibrated to Qwen3.5-0.8B.",
    "b": "Deterministic multi-step Python code state traces independently labeled by bounded AST interpreter.",
    "c": "Unseen OOD symbolic boolean rules & 4-state cyclic finite state machine transitions.",
    "lm_extra": "Public-domain classical prose excerpts disjoint from held-out LM test and locked markdown docs.",
}

# Additional public-domain prose exclusively for lm_anchor_train (disjoint from real_tasks._LM["test"]).
_EXTRA_LM_TRAIN: tuple[tuple[str, str], ...] = (
    (
        "Charles Dickens, A Tale of Two Cities, chapter 1, opening",
        "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness, it was the epoch of belief, it was the epoch of incredulity.",
    ),
    (
        "Mary Shelley, Frankenstein, letter 1, opening",
        "You will rejoice to hear that no disaster has accompanied the commencement of an enterprise which you have regarded with such evil forebodings.",
    ),
    (
        "《道德经》第一章，简体字与现代标点",
        "道可道，非常道；名可名，非常名。无名天地之始，有名万物之母。故常无欲，以观其妙；常有欲，以观其徼。",
    ),
    (
        "范仲淹《岳阳楼记》选段，简体字与现代标点",
        "予观夫巴陵胜状，在洞庭一湖。衔远山，吞长江，浩浩汤汤，横无际涯；朝晖夕阴，气象万千。",
    ),
)

_INT_RE = re.compile(r"(-?(?:0|[1-9][0-9]{0,6}))", re.ASCII)
_STATE_RE = re.compile(r"([ABCD])", re.ASCII)
_BOOL_RE = re.compile(r"(TRUE|FALSE)", re.ASCII)


def _make_domain_a(index: int, split: str) -> ApexTask:
    """Exact integer arithmetic & modular reasoning calibrated to Qwen3.5-0.8B frontier (~40-65% frozen)."""
    a = 7 + (index * 11 + 3) % 29
    b = 3 + (index * 7 + 5) % 17
    c = 2 + (index * 5 + 1) % 7
    style = index % 4
    if style == 0:
        prompt = f"What is {a} + {b}? Reply with ONLY the integer."
        ans = str(a + b)
        content = f"apex_a0:{a}+{b}"
    elif style == 1:
        prompt = f"What is {a} + {b} - {c}? Reply with ONLY the integer."
        ans = str(a + b - c)
        content = f"apex_a1:{a}+{b}-{c}"
    elif style == 2:
        mod = c + 3
        prompt = f"What is ({a} + {b}) % {mod}? Reply with ONLY the integer."
        ans = str((a + b) % mod)
        content = f"apex_a2:({a}+{b})%{mod}"
    else:
        k = 2 + (index % 4)
        prompt = f"What is ({k} * {b}) - {c}? Reply with ONLY the integer."
        ans = str(k * b - c)
        content = f"apex_a3:({k}*{b})-{c}"
    return ApexTask(
        id=f"apex-a-{split}-{index:03d}",
        domain="a",
        split=split,
        prompt=prompt,
        answer=ans,
        answer_style="int",
        content=content,
        source=_SOURCES["a"],
        initial_hint=str(a),
    )


def _make_domain_b(index: int, split: str) -> ApexTask:
    """Python code state tracing independently verified by bounded AST interpreter (Qwen3.5-0.8B frontier)."""
    x = 4 + (index * 5 + 2) % 19
    d = 2 + (index * 3 + 1) % 8
    style = index % 4
    if style == 0:
        src = f"x = {x}\nx = x + {d}"
    elif style == 1:
        src = f"x = {x}\ny = {d}\nx = x - y"
    elif style == 2:
        thresh = 8 + (index % 5)
        src = f"x = {x}\nif x > {thresh}:\n    x = x - {d}\nelse:\n    x = x + {d}"
    else:
        src = f"x = {x}\nif x % 2 == 0:\n    x = x // 2\nelse:\n    x = x + {d}"
    state = ast_interpret(src)
    ans = str(state["x"])
    prompt = f"Trace the Python code and reply with ONLY the final integer x:\n{src}"
    return ApexTask(
        id=f"apex-b-{split}-{index:03d}",
        domain="b",
        split=split,
        prompt=prompt,
        answer=ans,
        answer_style="int",
        content=src,
        source=_SOURCES["b"],
        initial_hint=str(x),
    )


def _make_domain_c(index: int, split: str) -> ApexTask:
    """Unseen OOD Domain C: 4-state cyclic FSM transitions & 3-variable boolean logic rules."""
    states = ("A", "B", "C", "D")
    if index % 2 == 0:
        half = index // 2
        s0 = states[half % 4]
        sig1 = (half // 4) % 2
        sig2 = (half // 8) % 2
        step1 = 1 + ((half // 16) % 2)
        step0 = 2 + ((half // 32) % 2)
        if step1 == step0:
            step0 = (step0 % 3) + 1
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
        content = f"apex_fsm:{s0}:{step1}:{step0}:{sig1}:{sig2}"
        style = "state"
        hint = s0
    else:
        half = index // 2
        p_val = bool((half >> 0) & 1)
        q_val = bool((half >> 1) & 1)
        r_val = bool((half >> 2) & 1)
        rule_id = (half >> 3) % 4
        if rule_id == 0:
            expr = "(P AND (NOT Q)) OR (Q AND R)"
            out = (p_val and (not q_val)) or (q_val and r_val)
        elif rule_id == 1:
            expr = "(P OR Q) AND (NOT R)"
            out = (p_val or q_val) and (not r_val)
        elif rule_id == 2:
            expr = "(NOT P) OR (Q AND (NOT R))"
            out = (not p_val) or (q_val and (not r_val))
        else:
            expr = "(P AND R) OR ((NOT P) AND Q)"
            out = (p_val and r_val) or ((not p_val) and q_val)
        ans = "TRUE" if out else "FALSE"
        prompt = (
            f"Evaluate the boolean rule: {expr}.\n"
            f"Given P={str(p_val).upper()}, Q={str(q_val).upper()}, R={str(r_val).upper()}.\n"
            f"Reply with ONLY TRUE or FALSE."
        )
        content = f"apex_bool:{rule_id}:{int(p_val)}{int(q_val)}{int(r_val)}"
        style = "bool"
        hint = ""
    return ApexTask(
        id=f"apex-c-{split}-{index:03d}",
        domain="c",
        split=split,
        prompt=prompt,
        answer=ans,
        answer_style=style,
        content=content,
        source=_SOURCES["c"],
        initial_hint=hint,
    )


def _unique_sequence(
    maker,
    split: str,
    count: int,
    start_index: int,
    used_keys: set[str],
) -> tuple[ApexTask, ...]:
    items: list[ApexTask] = []
    idx = start_index
    while len(items) < count:
        task = maker(idx, split)
        idx += 1
        key_p = normalize_content(task.prompt)
        key_c = normalize_content(task.content)
        if key_p in used_keys or key_c in used_keys:
            continue
        used_keys.add(key_p)
        used_keys.add(key_c)
        items.append(task)
    return tuple(items)


def verify_apex_answer(task: ApexTask, text: str) -> dict[str, object]:
    """Strict deterministic verifier: exact ASCII grammar, zero garbled chars, exact match."""
    garbled = any(
        ch == "\ufffd" or (unicodedata.category(ch).startswith("C") and ch not in "\r\n\t")
        for ch in text
    )
    stripped = text.strip(" \t\r\n.")
    if task.answer_style == "int":
        match = _INT_RE.fullmatch(stripped) if not garbled else None
        parsed = int(match.group(1)) if match else None
        correct = bool(match is not None and parsed == int(task.answer))
    elif task.answer_style == "state":
        up = stripped.upper()
        match = _STATE_RE.fullmatch(up) if not garbled else None
        parsed = match.group(1) if match else None
        correct = bool(match is not None and parsed == task.answer)
    elif task.answer_style == "bool":
        up = stripped.upper()
        match = _BOOL_RE.fullmatch(up) if not garbled else None
        parsed = match.group(1) if match else None
        correct = bool(match is not None and parsed == task.answer)
    else:
        return {"correct": False, "format_ok": not garbled, "garbled": garbled, "parsed": stripped}

    failure_type = "ok"
    if not correct:
        if garbled:
            failure_type = "garbled"
        elif match is None:
            failure_type = "format_error"
        elif task.initial_hint and str(parsed) == task.initial_hint and task.initial_hint != task.answer:
            failure_type = "initial_var_echo"
        else:
            failure_type = "wrong_value"

    return {
        "correct": correct,
        "format_ok": match is not None,
        "garbled": garbled,
        "parsed": parsed,
        "failure_type": failure_type,
    }


def _build_split_manifest(splits: dict[str, tuple[ApexTask, ...]]) -> dict[str, dict[str, object]]:
    manifest: dict[str, dict[str, object]] = {}
    for name, tasks in splits.items():
        rows = [asdict(t) for t in tasks]
        blob = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        manifest[name] = {
            "count": len(rows),
            "sha256": sha256(blob).hexdigest(),
            "domains": sorted({t.domain for t in tasks}),
        }
    return manifest


class MixedDatasetBuilder:
    """Stage 1 builder: creates zero-overlap 5-group splits and deterministic mixed task/LM streams."""

    def __init__(self, *, anchor_ratio: float = 0.20, quick: bool = False) -> None:
        if not (0.0 <= anchor_ratio <= 0.5):
            raise ValueError(f"anchor_ratio must lie in [0.0, 0.5], got {anchor_ratio}")
        self.anchor_ratio = float(anchor_ratio)
        self.quick = bool(quick)

    def build(self) -> MixedDatasetBundle:
        """Build all 6 strictly disjoint splits and verify 0 overlap."""
        used: set[str] = set()
        if self.quick:
            n_train_each = 8
            n_val_each = 4
            n_id_test_each = 4
            n_ood_test = 8
        else:
            n_train_each = 24
            n_val_each = 8
            n_id_test_each = 12
            n_ood_test = 24

        train_a = _unique_sequence(_make_domain_a, "train_tasks", n_train_each, 0, used)
        val_a = _unique_sequence(_make_domain_a, "val_tasks", n_val_each, 200, used)
        test_a = _unique_sequence(_make_domain_a, "heldout_id_test", n_id_test_each, 400, used)

        train_b = _unique_sequence(_make_domain_b, "train_tasks", n_train_each, 0, used)
        val_b = _unique_sequence(_make_domain_b, "val_tasks", n_val_each, 200, used)
        test_b = _unique_sequence(_make_domain_b, "heldout_id_test", n_id_test_each, 400, used)

        # Interleave Domain A and Domain B deterministically for balanced batches.
        train_tasks = tuple(x for pair in zip(train_a, train_b, strict=True) for x in pair)
        val_tasks = tuple(x for pair in zip(val_a, val_b, strict=True) for x in pair)
        heldout_id_test = tuple(x for pair in zip(test_a, test_b, strict=True) for x in pair)

        # Unseen OOD Domain C (strictly isolated from train_tasks and val_tasks).
        heldout_ood_test = _unique_sequence(_make_domain_c, "heldout_ood_test", n_ood_test, 0, used)

        # Disjoint LM anchor splits: reuse predecessor lm_dev (+ extra disjoint prose) for train,
        # and predecessor lm_test exclusively for held-out lm_anchor_test. Never touches 4 locked .md files.
        pred = build_predecessor_tasks(quick=False)
        lm_train_list: list[ApexTask] = []
        for idx, t in enumerate(pred["lm_dev"]):
            lm_train_list.append(
                ApexTask(
                    id=f"apex-lm-train-{idx:02d}",
                    domain="lm",
                    split="lm_anchor_train",
                    prompt=t.prompt,
                    answer="",
                    answer_style="lm",
                    content=t.content,
                    source=t.source,
                )
            )
        for extra_idx, (src_label, excerpt) in enumerate(_EXTRA_LM_TRAIN):
            lm_train_list.append(
                ApexTask(
                    id=f"apex-lm-train-extra-{extra_idx:02d}",
                    domain="lm",
                    split="lm_anchor_train",
                    prompt=excerpt,
                    answer="",
                    answer_style="lm",
                    content=excerpt,
                    source=f"{src_label} ({_SOURCES['lm_extra']})",
                )
            )
        lm_anchor_train = tuple(lm_train_list[: (4 if self.quick else len(lm_train_list))])
        lm_anchor_test = tuple(
            ApexTask(
                id=f"apex-lm-test-{idx:02d}",
                domain="lm",
                split="lm_anchor_test",
                prompt=t.prompt,
                answer="",
                answer_style="lm",
                content=t.content,
                source=t.source,
            )
            for idx, t in enumerate(pred["lm_test"][: (4 if self.quick else len(pred["lm_test"]))])
        )

        splits = {
            "train_tasks": train_tasks,
            "val_tasks": val_tasks,
            "heldout_id_test": heldout_id_test,
            "heldout_ood_test": heldout_ood_test,
            "lm_anchor_train": lm_anchor_train,
            "lm_anchor_test": lm_anchor_test,
        }
        overlap_audit = verify_zero_overlap_splits(splits)
        manifest = _build_split_manifest(splits)
        return MixedDatasetBundle(
            train_tasks=train_tasks,
            val_tasks=val_tasks,
            heldout_id_test=heldout_id_test,
            heldout_ood_test=heldout_ood_test,
            lm_anchor_train=lm_anchor_train,
            lm_anchor_test=lm_anchor_test,
            anchor_ratio=self.anchor_ratio,
            overlap_audit=overlap_audit,
            split_manifest=manifest,
        )

    @staticmethod
    def build_mixed_stream(
        tasks: Sequence[ApexTask],
        lm_anchors: Sequence[ApexTask],
        *,
        total_steps: int,
        batch_size: int,
        anchor_ratio: float,
        seed: int = 0,
    ) -> tuple[list[list[MixedStreamItem]], dict[str, float | int]]:
        """Build a deterministic stratified stream mixing task examples and LM anchors at anchor_ratio."""
        if total_steps < 1 or batch_size < 1:
            raise ValueError("total_steps and batch_size must be >= 1")
        if not tasks:
            raise ValueError("tasks must be non-empty")
        if not (0.0 <= anchor_ratio <= 0.5):
            raise ValueError("anchor_ratio must lie in [0.0, 0.5]")
        if anchor_ratio > 0.0 and not lm_anchors:
            raise ValueError("lm_anchors must be non-empty when anchor_ratio > 0")

        total_slots = total_steps * batch_size
        target_anchors = int(round(total_slots * anchor_ratio)) if anchor_ratio > 0.0 else 0
        target_tasks = total_slots - target_anchors

        gen = torch.Generator(device="cpu").manual_seed(seed * 65537 + 17)

        def _cycle_order(n: int, need: int) -> list[int]:
            out: list[int] = []
            while len(out) < need:
                out.extend(torch.randperm(n, generator=gen).tolist())
            return out[:need]

        task_order = _cycle_order(len(tasks), max(target_tasks, 1))
        lm_order = _cycle_order(len(lm_anchors), max(target_anchors, 1)) if target_anchors > 0 else []

        # Distribute anchor slots evenly across batches using Bresenham accumulator,
        # ensuring at most 1 anchor per batch when batch_size >= 2 and anchor_ratio <= 0.5.
        anchor_per_step: list[int] = [0] * total_steps
        if target_anchors > 0:
            acc = 0.0
            assigned = 0
            per_step_quota = float(target_anchors) / float(total_steps)
            for s in range(total_steps):
                acc += per_step_quota
                take = int(acc + 1e-9)
                if batch_size >= 2:
                    take = min(take, batch_size - 1)
                take = min(take, target_anchors - assigned)
                anchor_per_step[s] = take
                acc -= take
                assigned += take
            # Place any remainder due to rounding cleanly.
            s = 0
            while assigned < target_anchors:
                cap = batch_size - 1 if batch_size >= 2 else batch_size
                if anchor_per_step[s] < cap:
                    anchor_per_step[s] += 1
                    assigned += 1
                s = (s + 1) % total_steps

        batches: list[list[MixedStreamItem]] = []
        t_ptr = 0
        lm_ptr = 0
        for s in range(total_steps):
            n_lm = anchor_per_step[s]
            n_task = batch_size - n_lm
            batch: list[MixedStreamItem] = []
            for _ in range(n_task):
                batch.append(MixedStreamItem(kind="task", task=tasks[task_order[t_ptr]]))
                t_ptr += 1
            for _ in range(n_lm):
                batch.append(MixedStreamItem(kind="lm_anchor", task=lm_anchors[lm_order[lm_ptr]]))
                lm_ptr += 1
            batches.append(batch)

        realized_ratio = float(lm_ptr) / float(total_slots)
        stats: dict[str, float | int] = {
            "total_steps": total_steps,
            "batch_size": batch_size,
            "total_slots": total_slots,
            "task_slots": t_ptr,
            "lm_anchor_slots": lm_ptr,
            "target_anchor_ratio": float(anchor_ratio),
            "realized_anchor_ratio": realized_ratio,
        }
        return batches, stats


def encode_lm_anchor_pair(runtime, lm_task: ApexTask, *, max_tokens: int = 64) -> tuple[list[int], list[int]]:
    """Split an LM anchor prose excerpt into (prefix_ids, continuation_ids) for causal teacher forcing."""
    ids = list(runtime.encode_text(lm_task.prompt))[:max_tokens]
    if len(ids) < 2:
        raise ValueError(f"LM anchor {lm_task.id} encoded to fewer than 2 tokens")
    split_at = max(1, min(len(ids) - 1, len(ids) // 4))
    return ids[:split_at], ids[split_at:]
