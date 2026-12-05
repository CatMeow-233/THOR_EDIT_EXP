"""Zero-overlap N=300 (200 ID + 100 OOD) dataset and exact verifier for Item #45.

Constructs 5 strictly disjoint partitions verified for zero ID, normalized prompt,
and normalized canonical content overlap:
  1. teacher_pretrain (160: 80 Domain A + 80 Domain B) — trains teacher LoRA only
  2. student_train    (160: 80 Domain A + 80 Domain B) — trains all 5 student arms
  3. student_val      ( 40: 20 Domain A + 20 Domain B) — Pass@1 guardrail & bridge selection ONLY
  4. heldout_id       (200: 100 Domain A + 100 Domain B) — held-out ID test set
  5. heldout_ood      (100: 50 OOD-FSM + 50 OOD-Ops)   — unseen OOD test set (NEVER trained on)

Calibrated to Qwen/Qwen3.5-0.8B's real capability frontier using natural multi-token
canonical responses `Answer: <final>` so:
  - The native Qwen3.5-0.8B teacher achieves high accuracy (~75-90% ID) and far exceeds
    the untrained cross-vocabulary student.
  - Both teacher (Qwen 248k) and student (custom 512 BPE) produce multi-token completions
    with 100% misaligned subword/byte boundaries for BLD, X-Token, and Fork-Prefix LUFFY.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import random
import re
from typing import Sequence

from research_rl.blackbox_tlc_nsr.real_tasks import (
    interpret as ast_interpret,
    normalize_content,
)

from .guards import verify_zero_overlap_splits

_ANS_TAG_RE = re.compile(r"answer\s*:\s*(-?(?:0|[1-9][0-9]{0,6})|[ABCD])\b", re.IGNORECASE | re.ASCII)
_PURE_INT_RE = re.compile(r"^\s*(-?(?:0|[1-9][0-9]{0,6}))\s*$", re.ASCII)
_PURE_STATE_RE = re.compile(r"^\s*([ABCD])\s*$", re.ASCII)


@dataclass(frozen=True, slots=True)
class CrossTokTask:
    """Single deterministic task with multi-token canonical completion and exact verifier target."""

    id: str
    domain: str          # "id_arith", "id_code", "ood_fsm", "ood_ops"
    split: str           # "teacher_pretrain", "student_train", "student_val", "heldout_id", "heldout_ood"
    prompt: str
    answer: str          # Canonical multi-token completion: "Answer: <final>"
    final_answer: str
    answer_type: str     # "int" or "state"
    content: str         # Canonical problem signature for strict zero-overlap auditing


@dataclass(frozen=True)
class CrossTokDatasetBundle:
    """Strict 5-split zero-overlap dataset bundle (N=300 held-out = 200 ID + 100 OOD)."""

    teacher_pretrain: tuple[CrossTokTask, ...]
    student_train: tuple[CrossTokTask, ...]
    student_val: tuple[CrossTokTask, ...]
    heldout_id: tuple[CrossTokTask, ...]
    heldout_ood: tuple[CrossTokTask, ...]
    overlap_audit: dict[str, object]
    split_manifest: dict[str, dict[str, object]]

    def as_split_dict(self) -> dict[str, tuple[CrossTokTask, ...]]:
        return {
            "teacher_pretrain": self.teacher_pretrain,
            "student_train": self.student_train,
            "student_val": self.student_val,
            "heldout_id": self.heldout_id,
            "heldout_ood": self.heldout_ood,
        }


def _generate_domain_a_pool(seed: int, total_needed: int) -> list[dict[str, str]]:
    """Generate unique arithmetic & modular reasoning tasks calibrated to Qwen3.5-0.8B."""
    rng = random.Random(seed + 101)
    seen: set[str] = set()
    items: list[dict[str, str]] = []
    idx = 0
    while len(items) < total_needed:
        style = idx % 4
        idx += 1
        if style == 0:
            a = rng.randint(6, 48)
            b = rng.randint(3, 32)
            final = a + b
            prompt = f"What is {a} + {b}? Reply as: Answer: <integer>"
            content = f"arith_s0:{a}+{b}"
        elif style == 1:
            a = rng.randint(10, 42)
            b = rng.randint(3, 24)
            c = rng.randint(2, 16)
            final = a + b - c
            prompt = f"What is {a} + {b} - {c}? Reply as: Answer: <integer>"
            content = f"arith_s1:{a}+{b}-{c}"
        elif style == 2:
            a = rng.randint(6, 39)
            b = rng.randint(4, 29)
            m = rng.randint(4, 10)
            final = (a + b) % m
            prompt = f"What is ({a} + {b}) % {m}? Reply as: Answer: <integer>"
            content = f"arith_s2:({a}+{b})%{m}"
        else:
            k = rng.randint(2, 6)
            b = rng.randint(3, 18)
            c = rng.randint(2, 15)
            final = (k * b) - c
            prompt = f"What is ({k} * {b}) - {c}? Reply as: Answer: <integer>"
            content = f"arith_s3:({k}*{b})-{c}"

        norm = normalize_content(content)
        if norm in seen:
            continue
        seen.add(norm)
        items.append(
            {
                "domain": "id_arith",
                "prompt": prompt,
                "answer": f"Answer: {final}",
                "final_answer": str(final),
                "answer_type": "int",
                "content": content,
            }
        )
    return items


def _generate_domain_b_pool(seed: int, total_needed: int) -> list[dict[str, str]]:
    """Generate unique Python code state-tracing tasks independently verified by bounded AST interpreter."""
    rng = random.Random(seed + 202)
    seen: set[str] = set()
    items: list[dict[str, str]] = []
    idx = 0
    while len(items) < total_needed:
        style = idx % 4
        idx += 1
        x = rng.randint(4, 34)
        d = rng.randint(2, 16)
        if style == 0:
            src = f"x = {x}\nx = x + {d}"
        elif style == 1:
            src = f"x = {x}\ny = {d}\nx = x - y"
        elif style == 2:
            t = rng.randint(8, 24)
            src = f"x = {x}\nif x > {t}:\n    x = x - {d}\nelse:\n    x = x + {d}"
        else:
            src = f"x = {x}\nif x % 2 == 0:\n    x = x // 2\nelse:\n    x = x + {d}"

        norm = normalize_content(src)
        if norm in seen:
            continue
        seen.add(norm)
        final_val = int(ast_interpret(src)["x"])
        prompt = f"Trace Python code for final x:\n{src}\nReply as: Answer: <integer>"
        items.append(
            {
                "domain": "id_code",
                "prompt": prompt,
                "answer": f"Answer: {final_val}",
                "final_answer": str(final_val),
                "answer_type": "int",
                "content": src,
            }
        )
    return items


def _generate_ood_fsm_pool(seed: int, total_needed: int) -> list[dict[str, str]]:
    """Unseen OOD Subtype 1: 4-state cyclic FSM 2-step transitions (A/B/C/D)."""
    states = ("A", "B", "C", "D")
    candidates: list[dict[str, str]] = []
    for s0_idx, s0 in enumerate(states):
        for sig1 in (0, 1):
            for sig2 in (0, 1):
                for step1 in (1, 2, 3):
                    for step0 in (1, 2, 3):
                        if step1 == step0:
                            continue
                        idx1 = (s0_idx + (step1 if sig1 == 1 else step0)) % 4
                        idx2 = (idx1 + (step1 if sig2 == 1 else step0)) % 4
                        s2 = states[idx2]
                        prompt = (
                            f"State cycle: A -> B -> C -> D -> A. "
                            f"Rule: signal 1 moves +{step1} steps; signal 0 moves +{step0} steps. "
                            f"Start at {s0}. Apply signals [{sig1}, {sig2}] in order. "
                            f"Reply as: Answer: <letter>"
                        )
                        content = f"ood_fsm:{s0}:{sig1},{sig2}:{step1}/{step0}"
                        candidates.append(
                            {
                                "domain": "ood_fsm",
                                "prompt": prompt,
                                "answer": f"Answer: {s2}",
                                "final_answer": s2,
                                "answer_type": "state",
                                "content": content,
                            }
                        )
    rng = random.Random(seed + 303)
    rng.shuffle(candidates)
    if len(candidates) < total_needed:
        raise ValueError(f"Requested {total_needed} OOD FSM items, only {len(candidates)} unique exist")
    return candidates[:total_needed]


def _generate_ood_ops_pool(seed: int, total_needed: int) -> list[dict[str, str]]:
    """Unseen OOD Subtype 2: Unseen operators abs/max/min never present in ID training splits."""
    rng = random.Random(seed + 404)
    seen: set[str] = set()
    items: list[dict[str, str]] = []
    idx = 0
    while len(items) < total_needed:
        style = idx % 3
        idx += 1
        a = rng.randint(4, 38)
        b = rng.randint(4, 38)
        c = rng.randint(2, 16)
        if a == b:
            b = a + 3
        if style == 0:
            final = abs(a - b) + c
            prompt = f"What is abs({a} - {b}) + {c}? Reply as: Answer: <integer>"
            content = f"ood_abs:|{a}-{b}|+{c}"
        elif style == 1:
            final = max(a, b) - c
            prompt = f"What is max({a}, {b}) - {c}? Reply as: Answer: <integer>"
            content = f"ood_max:max({a},{b})-{c}"
        else:
            final = min(a, b) + c
            prompt = f"What is min({a}, {b}) + {c}? Reply as: Answer: <integer>"
            content = f"ood_min:min({a},{b})+{c}"

        norm = normalize_content(content)
        if norm in seen:
            continue
        seen.add(norm)
        items.append(
            {
                "domain": "ood_ops",
                "prompt": prompt,
                "answer": f"Answer: {final}",
                "final_answer": str(final),
                "answer_type": "int",
                "content": content,
            }
        )
    return items


def _wrap_split(raw_items: Sequence[dict[str, str]], split: str) -> tuple[CrossTokTask, ...]:
    wrapped: list[CrossTokTask] = []
    for idx, row in enumerate(raw_items):
        wrapped.append(
            CrossTokTask(
                id=f"xtok-{split}-{row['domain']}-{idx:03d}",
                domain=row["domain"],
                split=split,
                prompt=row["prompt"],
                answer=row["answer"],
                final_answer=row["final_answer"],
                answer_type=row["answer_type"],
                content=row["content"],
            )
        )
    return tuple(wrapped)


def _split_fingerprint(tasks: Sequence[CrossTokTask]) -> str:
    payload = [
        {"id": t.id, "domain": t.domain, "prompt": t.prompt, "answer": t.answer, "content": t.content}
        for t in tasks
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def build_dataset_300(
    *,
    dataset_seed: int = 2026045,
    n_teacher_pretrain: int = 160,
    n_student_train: int = 160,
    n_student_val: int = 40,
    n_heldout_id: int = 200,
    n_heldout_ood: int = 100,
) -> CrossTokDatasetBundle:
    """Build strictly disjoint 5-split dataset bundle with N=300 held-out (200 ID + 100 OOD)."""
    for name, n in (
        ("n_teacher_pretrain", n_teacher_pretrain),
        ("n_student_train", n_student_train),
        ("n_student_val", n_student_val),
        ("n_heldout_id", n_heldout_id),
        ("n_heldout_ood", n_heldout_ood),
    ):
        if n <= 0 or n % 2 != 0:
            raise ValueError(f"{name} must be a positive even integer, got {n}")

    total_id_each = (n_teacher_pretrain + n_student_train + n_student_val + n_heldout_id) // 2
    pool_a = _generate_domain_a_pool(dataset_seed, total_id_each)
    pool_b = _generate_domain_b_pool(dataset_seed, total_id_each)

    rng_mix = random.Random(dataset_seed + 999)
    rng_mix.shuffle(pool_a)
    rng_mix.shuffle(pool_b)

    def _slice_balanced(offset: int, total: int) -> list[dict[str, str]]:
        half = total // 2
        interleaved: list[dict[str, str]] = []
        for i in range(half):
            interleaved.append(pool_a[offset + i])
            interleaved.append(pool_b[offset + i])
        return interleaved

    cur = 0
    raw_tp = _slice_balanced(cur, n_teacher_pretrain)
    cur += n_teacher_pretrain // 2
    raw_st = _slice_balanced(cur, n_student_train)
    cur += n_student_train // 2
    raw_sv = _slice_balanced(cur, n_student_val)
    cur += n_student_val // 2
    raw_id = _slice_balanced(cur, n_heldout_id)

    half_ood = n_heldout_ood // 2
    pool_fsm = _generate_ood_fsm_pool(dataset_seed, half_ood)
    pool_ops = _generate_ood_ops_pool(dataset_seed, half_ood)
    raw_ood: list[dict[str, str]] = []
    for i in range(half_ood):
        raw_ood.append(pool_fsm[i])
        raw_ood.append(pool_ops[i])

    teacher_pretrain = _wrap_split(raw_tp, "teacher_pretrain")
    student_train = _wrap_split(raw_st, "student_train")
    student_val = _wrap_split(raw_sv, "student_val")
    heldout_id = _wrap_split(raw_id, "heldout_id")
    heldout_ood = _wrap_split(raw_ood, "heldout_ood")

    splits = {
        "teacher_pretrain": teacher_pretrain,
        "student_train": student_train,
        "student_val": student_val,
        "heldout_id": heldout_id,
        "heldout_ood": heldout_ood,
    }

    # Formal zero-overlap audit across ALL 5 splits (IDs, normalized prompts, normalized canonical contents).
    overlap_audit = verify_zero_overlap_splits(splits)

    # Secondary strict check on normalized prompt & canonical content cross-split uniqueness.
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_contents: set[str] = set()
    for split_name, items in splits.items():
        for t in items:
            if t.id in seen_ids:
                raise AssertionError(f"Duplicate task ID across splits: {t.id}")
            nprompt = normalize_content(t.prompt)
            ncontent = normalize_content(t.content)
            if nprompt in seen_prompts:
                raise AssertionError(f"Duplicate normalized prompt in split {split_name}: {t.prompt}")
            if ncontent in seen_contents:
                raise AssertionError(f"Duplicate normalized content in split {split_name}: {t.content}")
            seen_ids.add(t.id)
            seen_prompts.add(nprompt)
            seen_contents.add(ncontent)

    manifest: dict[str, dict[str, object]] = {}
    for split_name, items in splits.items():
        domain_counts: dict[str, int] = {}
        for t in items:
            domain_counts[t.domain] = domain_counts.get(t.domain, 0) + 1
        manifest[split_name] = {
            "count": len(items),
            "domain_counts": domain_counts,
            "sha256": _split_fingerprint(items),
        }

    return CrossTokDatasetBundle(
        teacher_pretrain=teacher_pretrain,
        student_train=student_train,
        student_val=student_val,
        heldout_id=heldout_id,
        heldout_ood=heldout_ood,
        overlap_audit={
            **overlap_audit,
            "zero_id_overlap": True,
            "zero_prompt_overlap": True,
            "zero_content_overlap": True,
            "heldout_total": len(heldout_id) + len(heldout_ood),
            "heldout_id_count": len(heldout_id),
            "heldout_ood_count": len(heldout_ood),
        },
        split_manifest=manifest,
    )


def extract_final_answer(task: CrossTokTask, response: str) -> str | None:
    """Deterministically extract final answer from `Answer: <final>` or clean scalar response."""
    text = str(response).strip()
    if not text:
        return None
    matches = _ANS_TAG_RE.findall(text)
    if matches:
        cand = matches[-1].strip()
        if task.answer_type == "int":
            return cand if _PURE_INT_RE.match(cand) else None
        cand_upper = cand.upper()
        return cand_upper if _PURE_STATE_RE.match(cand_upper) else None
    if task.answer_type == "int":
        m = _PURE_INT_RE.match(text)
        return m.group(1) if m else None
    m = _PURE_STATE_RE.match(text.upper())
    return m.group(1) if m else None


def verify_cross_tok_answer(task: CrossTokTask, response: str) -> bool:
    """Exact deterministic verifier checking the extracted final answer against ground truth."""
    extracted = extract_final_answer(task, response)
    return extracted is not None and extracted == task.final_answer


__all__ = [
    "CrossTokDatasetBundle",
    "CrossTokTask",
    "build_dataset_300",
    "extract_final_answer",
    "verify_cross_tok_answer",
]
