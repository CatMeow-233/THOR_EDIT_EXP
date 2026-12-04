"""Deterministic, zero-leakage multi-domain task suite for RSI-RL on real Qwen.

Domains:
  - Domain A: Exact Arithmetic Reasoning (meta-training + in-domain held-out)
  - Domain B: Python Code State Tracing labeled by bounded AST interpreter
              (reusing ``research_rl.blackbox_tlc_nsr.real_tasks.interpret``)
  - Domain C: Unseen OOD Symbolic Logic & Finite State Machine Rules
              (NEVER touched during meta-controller training!)
  - Old-Domain LM Anchor: Directly imported from ``real_tasks.build_tasks``
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import re
import unicodedata

from research_rl.blackbox_tlc_nsr.real_tasks import (
    build_tasks as build_predecessor_tasks,
    interpret as ast_interpret,
    normalize_content,
)


@dataclass(frozen=True, slots=True)
class RSITask:
    id: str
    domain: str           # "a", "b", "c", "lm"
    split: str            # "meta_train", "dev_support", "dev_verify", "heldout_test",
                          # "domain_c_support", "domain_c_verify", "domain_c_test", "lm_dev", "lm_test"
    prompt: str
    answer: str
    answer_style: str     # "int", "state", "bool", "plain"
    content: str
    source: str


_SOURCES = {
    "a": "Deterministic exact integer arithmetic reasoning calibrated to Qwen3.5-0.8B frontier.",
    "b": "Deterministic Python code state traces independently labeled by bounded AST interpreter.",
    "c": "Unseen OOD symbolic boolean constraint & 4-state cyclic finite state machine rules.",
}

_INT_RE = re.compile(r"(-?(?:0|[1-9][0-9]{0,6}))", re.ASCII)
_STATE_RE = re.compile(r"([ABCD])", re.ASCII)
_BOOL_RE = re.compile(r"(TRUE|FALSE)", re.ASCII)


def _make_domain_a(index: int, split: str) -> RSITask:
    # Deterministic parameter generation with large stride to guarantee uniqueness across indices.
    a = 7 + (index * 11 + 3) % 29
    b = 3 + (index * 7 + 5) % 17
    c = 2 + (index * 5 + 1) % 7
    style = index % 4
    if style == 0:
        prompt = f"What is {a} + {b}? Reply with ONLY the integer."
        ans = str(a + b)
        content = f"a0:{a}+{b}"
    elif style == 1:
        prompt = f"What is {a} + {b} - {c}? Reply with ONLY the integer."
        ans = str(a + b - c)
        content = f"a1:{a}+{b}-{c}"
    elif style == 2:
        mod = c + 3
        prompt = f"What is ({a} + {b}) % {mod}? Reply with ONLY the integer."
        ans = str((a + b) % mod)
        content = f"a2:({a}+{b})%{mod}"
    else:
        k = 2 + (index % 4)
        prompt = f"What is ({k} * {b}) - {c}? Reply with ONLY the integer."
        ans = str(k * b - c)
        content = f"a3:({k}*{b})-{c}"
    return RSITask(
        id=f"a-{split}-{index:03d}",
        domain="a",
        split=split,
        prompt=prompt,
        answer=ans,
        answer_style="int",
        content=content,
        source=_SOURCES["a"],
    )


def _make_domain_b(index: int, split: str) -> RSITask:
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
    return RSITask(
        id=f"b-{split}-{index:03d}",
        domain="b",
        split=split,
        prompt=prompt,
        answer=ans,
        answer_style="int",
        content=src,
        source=_SOURCES["b"],
    )


def _make_domain_c(index: int, split: str) -> RSITask:
    """Unseen OOD Domain C: symbolic boolean constraints & finite state machine transitions."""
    states = ("A", "B", "C", "D")
    if index % 2 == 0:
        half = index // 2
        s0 = states[half % 4]
        sig1 = (half // 4) % 2
        sig2 = (half // 8) % 2
        step1 = 1 + ((half // 16) % 2)  # 1 or 2
        step0 = 2 + ((half // 32) % 2)  # 2 or 3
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
        content = f"fsm:{s0}:{step1}:{step0}:{sig1}:{sig2}"
        style = "state"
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
        content = f"bool:{rule_id}:{int(p_val)}{int(q_val)}{int(r_val)}"
        style = "bool"
    return RSITask(
        id=f"c-{split}-{index:03d}",
        domain="c",
        split=split,
        prompt=prompt,
        answer=ans,
        answer_style=style,
        content=content,
        source=_SOURCES["c"],
    )


def _unique_sequence(maker, split: str, count: int, start_index: int, used_keys: set[str]) -> tuple[RSITask, ...]:
    items: list[RSITask] = []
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


def build_rsi_tasks(*, quick: bool = False) -> dict[str, tuple[RSITask, ...]]:
    """Build strictly partitioned A, B, unseen OOD C, and reused LM anchor splits."""
    used: set[str] = set()
    if quick:
        n_meta_a, n_meta_b = 12, 12
        n_sup_ab, n_ver_ab, n_test_ab = 4, 4, 6
        n_sup_c, n_ver_c, n_test_c = 4, 4, 6
    else:
        n_meta_a, n_meta_b = 24, 24
        n_sup_ab, n_ver_ab, n_test_ab = 6, 6, 12
        n_sup_c, n_ver_c, n_test_c = 6, 6, 12

    splits: dict[str, tuple[RSITask, ...]] = {}
    # Domain A
    splits["meta_train_a"] = _unique_sequence(_make_domain_a, "meta_train", n_meta_a, 0, used)
    splits["dev_support_a"] = _unique_sequence(_make_domain_a, "dev_support", n_sup_ab, 100, used)
    splits["dev_verify_a"] = _unique_sequence(_make_domain_a, "dev_verify", n_ver_ab, 200, used)
    splits["test_a"] = _unique_sequence(_make_domain_a, "heldout_test", n_test_ab, 300, used)

    # Domain B
    splits["meta_train_b"] = _unique_sequence(_make_domain_b, "meta_train", n_meta_b, 0, used)
    splits["dev_support_b"] = _unique_sequence(_make_domain_b, "dev_support", n_sup_ab, 100, used)
    splits["dev_verify_b"] = _unique_sequence(_make_domain_b, "dev_verify", n_ver_ab, 200, used)
    splits["test_b"] = _unique_sequence(_make_domain_b, "heldout_test", n_test_ab, 300, used)

    # Unseen OOD Domain C (physically isolated from meta_train and A/B!)
    splits["domain_c_support"] = _unique_sequence(_make_domain_c, "domain_c_support", n_sup_c, 0, used)
    splits["domain_c_verify"] = _unique_sequence(_make_domain_c, "domain_c_verify", n_ver_c, 100, used)
    splits["domain_c_test"] = _unique_sequence(_make_domain_c, "domain_c_test", n_test_c, 200, used)

    # Reuse exact LM anchor texts from blackbox_tlc_nsr.real_tasks (zero duplication!)
    pred = build_predecessor_tasks(quick=quick)
    splits["lm_dev"] = tuple(
        RSITask(
            id=f"rsi-{t.id}",
            domain="lm",
            split="lm_dev",
            prompt=t.prompt,
            answer="",
            answer_style="plain",
            content=t.content,
            source=t.source,
        )
        for t in pred["lm_dev"]
    )
    splits["lm_test"] = tuple(
        RSITask(
            id=f"rsi-{t.id}",
            domain="lm",
            split="lm_test",
            prompt=t.prompt,
            answer="",
            answer_style="plain",
            content=t.content,
            source=t.source,
        )
        for t in pred["lm_test"]
    )

    audit_task_partitions(splits)
    return splits


def audit_task_partitions(splits: dict[str, tuple[RSITask, ...]]) -> dict:
    """Verify strict zero-overlap across all partitions and produce SHA-256 manifest."""
    by_split: dict[str, set[str]] = {}
    ids: set[str] = set()
    manifest: dict[str, dict] = {}
    for name, tasks in splits.items():
        rows = []
        for t in tasks:
            if t.id in ids:
                raise ValueError(f"Duplicate task id: {t.id}")
            ids.add(t.id)
            bucket = by_split.setdefault(t.split, set())
            bucket.add(normalize_content(t.prompt))
            bucket.add(normalize_content(t.content))
            rows.append(asdict(t))
        blob = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        manifest[name] = {
            "count": len(rows),
            "sha256": sha256(blob).hexdigest(),
            "domains": sorted({t.domain for t in tasks}),
            "splits": sorted({t.split for t in tasks}),
        }

    split_names = sorted(by_split)
    overlaps: dict[str, int] = {}
    for i, a in enumerate(split_names):
        for b in split_names[i + 1:]:
            overlaps[f"{a}/{b}"] = len(by_split[a] & by_split[b])
    if any(overlaps.values()):
        bad = {k: v for k, v in overlaps.items() if v > 0}
        raise ValueError(f"Partition overlap detected: {bad}")
    return {
        "groups": manifest,
        "partition_overlaps": overlaps,
        "zero_overlap_verified": True,
        "domain_c_isolated_from_meta_train": True,
    }


def verify_task_answer(task: RSITask, text: str) -> dict:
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
    return {
        "correct": correct,
        "format_ok": match is not None,
        "garbled": garbled,
        "parsed": parsed,
    }
