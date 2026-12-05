"""Strict zero-overlap multi-skill dataset builder for Item #33 (arith + Python code trace + bool/FSM logic + LM)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import re
import unicodedata
from typing import Callable

from research_rl.blackbox_tlc_nsr.real_tasks import interpret as ast_interpret, normalize_content

from .guards import verify_zero_overlap_splits

_INT_RE = re.compile(r"(-?(?:0|[1-9][0-9]{0,6}))", re.ASCII)
_STATE_RE = re.compile(r"([ABCD])", re.ASCII)
_BOOL_RE = re.compile(r"(TRUE|FALSE)", re.ASCII)


@dataclass(frozen=True, slots=True)
class EmergenceTask:
    """Unified multi-skill task or LM excerpt item."""

    id: str
    domain: str          # "arith", "code", "logic", "lm"
    split: str           # "meta_train", "meta_val", "eval_train", "eval_val", "heldout_test", "lm_test"
    prompt: str
    answer: str
    answer_style: str    # "int", "bool", "state", "lm"
    content: str
    source: str
    kind: str = "task"   # "task" or "lm"


@dataclass(frozen=True)
class EmergenceDatasetBundle:
    """Zero-overlap 6-way dataset bundle (meta_train/meta_val + eval_train/eval_val/heldout_test/lm_test)."""

    meta_train: tuple[EmergenceTask, ...]
    meta_val: tuple[EmergenceTask, ...]
    eval_train: tuple[EmergenceTask, ...]
    eval_val: tuple[EmergenceTask, ...]
    heldout_test: tuple[EmergenceTask, ...]
    lm_test: tuple[EmergenceTask, ...]
    zero_overlap_audit: dict[str, object]
    split_manifest: dict[str, dict[str, object]]


def verify_task_answer(task: EmergenceTask, text: str) -> dict[str, object]:
    """Strict deterministic verifier: exact ASCII grammar, zero garbled chars, exact match."""
    garbled = any(
        ch == "\ufffd" or (unicodedata.category(ch).startswith("C") and ch not in "\r\n\t")
        for ch in text
    )
    stripped = text.strip(" \t\r\n.")
    if task.answer_style == "int":
        match = _INT_RE.fullmatch(stripped) if not garbled else None
        parsed: object = int(match.group(1)) if match else None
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


def _make_arith_task(index: int, split: str) -> EmergenceTask:
    """Multi-step integer arithmetic & modular reasoning (non-trivial for 0.8B)."""
    a = 11 + (index * 19 + 7) % 53
    b = 4 + (index * 13 + 5) % 31
    c = 3 + (index * 11 + 2) % 19
    d = 2 + (index * 7 + 1) % 9
    style = index % 5
    if style == 0:
        expr = f"({a} + {b}) * {d} - {c}"
        ans = (a + b) * d - c
    elif style == 1:
        mod = 5 + (c % 9)
        expr = f"({a} * {d} + {b}) % {mod}"
        ans = (a * d + b) % mod
    elif style == 2:
        expr = f"{a} * {d} - {b} + {c}"
        ans = a * d - b + c
    elif style == 3:
        mod = 6 + (d % 7)
        expr = f"({a} + {b} + {c}) % {mod}"
        ans = (a + b + c) % mod
    else:
        expr = f"({a} - {c}) * {d} + {b}"
        ans = (a - c) * d + b
    prompt = f"Compute the exact integer value of {expr}. Reply with ONLY the integer."
    return EmergenceTask(
        id=f"ewt-arith-{split}-{index:04d}",
        domain="arith",
        split=split,
        prompt=prompt,
        answer=str(ans),
        answer_style="int",
        content=f"ewt_arith:{expr}",
        source="Deterministic multi-step integer arithmetic and modular arithmetic.",
        kind="task",
    )


def _make_code_task(index: int, split: str) -> EmergenceTask:
    """Multi-line Python state tracking with branches & arithmetic updates."""
    x = 5 + (index * 17 + 3) % 37
    y = 2 + (index * 11 + 4) % 17
    k = 2 + (index * 7 + 1) % 11
    style = index % 5
    if style == 0:
        thresh = 14 + (index % 13)
        src = (
            f"x = {x}\n"
            f"y = {y}\n"
            f"if x > {thresh}:\n"
            f"    x = x - y\n"
            f"else:\n"
            f"    x = x + y\n"
            f"x = x + {k}"
        )
    elif style == 1:
        src = (
            f"x = {x}\n"
            f"y = {y}\n"
            f"if x % 2 == 0:\n"
            f"    x = x // 2 + y\n"
            f"else:\n"
            f"    x = x - y + {k}"
        )
    elif style == 2:
        src = (
            f"x = {x}\n"
            f"y = {y}\n"
            f"x = x + y\n"
            f"if x > 25:\n"
            f"    x = x - {k}\n"
            f"else:\n"
            f"    x = x + {k}"
        )
    elif style == 3:
        m = 3 + (index % 4)
        src = (
            f"x = {x}\n"
            f"y = {y}\n"
            f"x = (x + {k}) % {m + 4}\n"
            f"x = x + y"
        )
    else:
        src = (
            f"x = {x}\n"
            f"y = {y}\n"
            f"x = x - {k}\n"
            f"if x < y:\n"
            f"    x = x + y\n"
            f"else:\n"
            f"    x = x - y"
        )
    state = ast_interpret(src)
    ans = str(state["x"])
    prompt = f"Trace the Python snippet below and reply with ONLY the final integer value of x:\n{src}"
    return EmergenceTask(
        id=f"ewt-code-{split}-{index:04d}",
        domain="code",
        split=split,
        prompt=prompt,
        answer=ans,
        answer_style="int",
        content=f"ewt_code:{src}",
        source="Deterministic stateful Python execution verified by bounded AST interpreter.",
        kind="task",
    )


_STATES = ("A", "B", "C", "D")
_FSM_TRANSITIONS: dict[str, dict[str, int]] = {
    "R": {"A": 1, "B": 1, "C": 1, "D": 1},     # +1 cyclic
    "L": {"A": -1, "B": -1, "C": -1, "D": -1},  # -1 cyclic
    "F": {"A": 2, "B": 2, "C": 2, "D": 2},     # opposite (+2)
    "S": {"A": 1, "B": -1, "C": 1, "D": -1},   # pair swap A<->B, C<->D
}


def _make_logic_task(index: int, split: str) -> EmergenceTask:
    """Alternating 4-variable Boolean algebra & 4-state finite state machine transitions."""
    if index % 2 == 0:
        # 4-var Boolean formula
        k = index // 2
        p = bool((k >> 0) & 1)
        q = bool((k >> 1) & 1)
        r = bool((k >> 2) & 1)
        s = bool((k >> 3) & 1)
        rule = (k >> 4) % 12
        rules = [
            ("((P AND Q) OR (NOT R)) XOR S", ((p and q) or (not r)) ^ s),
            ("(P XOR Q) AND (R OR (NOT S))", (p ^ q) and (r or (not s))),
            ("((NOT P) AND R) OR (Q XOR S)", ((not p) and r) or (q ^ s)),
            ("(P OR S) XOR (Q AND (NOT R))", (p or s) ^ (q and (not r))),
            ("((P XOR R) AND Q) OR (NOT S)", ((p ^ r) and q) or (not s)),
            ("(P AND (NOT S)) XOR (Q OR R)", (p and (not s)) ^ (q or r)),
            ("(NOT P) XOR ((Q OR R) AND S)", (not p) ^ ((q or r) and s)),
            ("((P OR Q) AND (R XOR S)) OR P", ((p or q) and (r ^ s)) or p),
            ("(P AND Q) XOR (R AND (NOT S))", (p and q) ^ (r and (not s))),
            ("((NOT Q) OR S) AND (P XOR R)", ((not q) or s) and (p ^ r)),
            ("(P AND R) XOR ((NOT Q) AND S)", (p and r) ^ ((not q) and s)),
            ("((P OR (NOT R)) AND Q) XOR S", ((p or (not r)) and q) ^ s),
        ]
        expr, out = rules[rule]
        prompt = (
            f"Evaluate the boolean expression: {expr}.\n"
            f"Given P={str(p).upper()}, Q={str(q).upper()}, R={str(r).upper()}, S={str(s).upper()}.\n"
            f"Reply with ONLY TRUE or FALSE."
        )
        return EmergenceTask(
            id=f"ewt-logic-bool-{split}-{index:04d}",
            domain="logic",
            split=split,
            prompt=prompt,
            answer="TRUE" if out else "FALSE",
            answer_style="bool",
            content=f"ewt_bool:{rule}:{int(p)}{int(q)}{int(r)}{int(s)}",
            source="Deterministic 4-variable propositional logic evaluation.",
            kind="task",
        )
    # 4-state cyclic/swap FSM (3-4 commands)
    k = index // 2
    start_idx = k % 4
    cmd_alphabet = ("R", "L", "F", "S")
    n_cmds = 3 + (k % 2)
    cmds: list[str] = []
    cur = k // 4 + 17
    for step_i in range(n_cmds):
        cur = (cur * 13 + step_i * 7 + 5) % 997
        cmds.append(cmd_alphabet[cur % 4])
    state_idx = start_idx
    for cmd in cmds:
        st_name = _STATES[state_idx]
        state_idx = (state_idx + _FSM_TRANSITIONS[cmd][st_name]) % 4
    final_state = _STATES[state_idx]
    cmd_str = " ".join(cmds)
    prompt = (
        "A 4-state cyclic machine has states A, B, C, D in clockwise order.\n"
        "Commands: R moves +1 clockwise, L moves -1 counterclockwise, "
        "F flips +2 opposite, S swaps A<->B and C<->D.\n"
        f"Start at state {_STATES[start_idx]} and apply commands in order: {cmd_str}.\n"
        "Reply with ONLY the final state letter (A, B, C, or D)."
    )
    return EmergenceTask(
        id=f"ewt-logic-fsm-{split}-{index:04d}",
        domain="logic",
        split=split,
        prompt=prompt,
        answer=final_state,
        answer_style="state",
        content=f"ewt_fsm:{_STATES[start_idx]}:{cmd_str}",
        source="Deterministic 4-state finite state machine transition tracing.",
        kind="task",
    )


# 16 unseen natural prose paragraphs (8 EN + 8 ZH), strictly disjoint from the 4 locked .md docs.
_UNSEEN_LM_EXCERPTS: tuple[tuple[str, str], ...] = (
    ("ewt_lm_en_01", "Submarine canyons funnel dense sediment-laden turbidity currents across continental slopes, sculpting meandering abyssal channels thousands of meters below sunlit surface waters."),
    ("ewt_lm_en_02", "Clockmakers in eighteenth-century workshops paired brass and steel strips inside balance wheels so opposing thermal expansion kept marine timekeepers steady across tropical latitudes."),
    ("ewt_lm_en_03", "Peat bogs preserve ancient pollen grains for millennia because waterlogged acidic layers starve aerobic microbes of the oxygen needed for rapid organic decay."),
    ("ewt_lm_en_04", "Piezoelectric quartz crystals vibrate at remarkably stable resonant frequencies when driven by alternating electric fields, anchoring timing circuits inside modern radios and computers."),
    ("ewt_lm_en_05", "Mountain rain shadows develop when moist maritime air climbs windward slopes, cools adiabatically to drop heavy rain, and descends the leeward ridge warm and dry."),
    ("ewt_lm_en_06", "Monarch butterflies navigate thousands of kilometers southward each autumn using a time-compensated sun compass linked to circadian clock neurons inside their antennae."),
    ("ewt_lm_en_07", "Porcelain glazes fuse finely ground feldspar, silica, and kaolin clay at high kiln temperatures into a glassy waterproof shell tightly bonded to the ceramic body."),
    ("ewt_lm_en_08", "Tidal bores surge upriver as steep breaking waves whenever an incoming spring tide enters a narrow funnel-shaped estuary against an outgoing freshwater current."),
    ("ewt_lm_zh_01", "深海浊流携带大量陆源泥沙沿大陆坡高速奔涌，在漆黑的海底冲刷出蜿蜒绵长的海底峡谷与冲积扇。"),
    ("ewt_lm_zh_02", "潮汐涌潮多出现在河口呈喇叭状收束的江段，大潮期间上涨的海水受到浅滩阻滞，叠聚成陡峭水墙逆流推进。"),
    ("ewt_lm_zh_03", "高寒泥炭沼泽长期处于积水缺氧和弱酸性环境，极大抑制了微生物分解速度，从而完好封存了数千年前的古植物花粉。"),
    ("ewt_lm_zh_04", "石英晶体具备稳定的压电效应，在交变电场激励下能以极高精度保持机械谐振，成为电子设备中不可或缺的时钟基准。"),
    ("ewt_lm_zh_05", "湿润气流翻越高大山脉时在迎风坡抬升凝结降雨，越过山脊下沉后水汽锐减且气温升高，从而在背风一侧形成干旱雨影区。"),
    ("ewt_lm_zh_06", "瓷器釉面由长石、石英与高岭土等矿物粉末经高温熔融而成，冷却后在胎体表面形成致密光滑且耐腐蚀的玻璃质保护层。"),
    ("ewt_lm_zh_07", "迁徙蝶类依赖触角内的生物钟神经元校准太阳方位角，即使日照角度随时间不断变化，依然能沿既定方向长途飞越山川。"),
    ("ewt_lm_zh_08", "精密航海天文钟通过双金属补偿摆轮抵消温度起伏带来的游丝弹性变化，使远洋船只在漫长航程中能够准确推算经度。"),
)


def _unique_balanced_split(
    split_name: str,
    total_count: int,
    start_offsets: dict[str, int],
    used_keys: set[str],
) -> tuple[tuple[EmergenceTask, ...], dict[str, int]]:
    """Build a domain-balanced (arith / code / logic) interleaved split with strict uniqueness."""
    makers: list[tuple[str, Callable[[int, str], EmergenceTask]]] = [
        ("arith", _make_arith_task),
        ("code", _make_code_task),
        ("logic", _make_logic_task),
    ]
    offsets = dict(start_offsets)
    items: list[EmergenceTask] = []
    for slot in range(total_count):
        domain, maker = makers[slot % 3]
        idx = offsets[domain]
        attempts = 0
        while True:
            if attempts > 5000:
                raise RuntimeError(f"Failed to sample unique {domain} item for {split_name}")
            attempts += 1
            cand = maker(idx, split_name)
            idx += 1
            kp = normalize_content(cand.prompt)
            kc = normalize_content(cand.content)
            if kp in used_keys or kc in used_keys:
                continue
            used_keys.add(kp)
            used_keys.add(kc)
            offsets[domain] = idx
            items.append(cand)
            break
    return tuple(items), offsets


def _split_manifest(splits: dict[str, tuple[EmergenceTask, ...]]) -> dict[str, dict[str, object]]:
    manifest: dict[str, dict[str, object]] = {}
    for name, items in splits.items():
        rows = [asdict(it) for it in items]
        blob = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        domain_counts: dict[str, int] = {}
        for it in items:
            domain_counts[it.domain] = domain_counts.get(it.domain, 0) + 1
        manifest[name] = {
            "count": len(rows),
            "sha256": sha256(blob).hexdigest(),
            "domain_counts": domain_counts,
        }
    return manifest


def build_emergence_dataset(*, quick: bool = False) -> EmergenceDatasetBundle:
    """Build strict zero-overlap 6-way dataset matching Item #33 exact specification.

    Formal counts (quick=False):
      - meta_train: 64
      - meta_val: 24
      - eval_train: 120
      - eval_val: 32
      - heldout_test: 64
      - lm_test: 16
    """
    if quick:
        counts = {
            "meta_train": 18,
            "meta_val": 9,
            "eval_train": 24,
            "eval_val": 9,
            "heldout_test": 12,
            "lm_test": 4,
        }
    else:
        counts = {
            "meta_train": 64,
            "meta_val": 24,
            "eval_train": 120,
            "eval_val": 32,
            "heldout_test": 64,
            "lm_test": 16,
        }

    used_keys: set[str] = set()
    offsets = {"arith": 100, "code": 100, "logic": 100}

    meta_train, offsets = _unique_balanced_split("meta_train", counts["meta_train"], offsets, used_keys)
    # Stride offsets generously between meta and eval domains for clean parametric separation
    offsets = {k: v + 137 for k, v in offsets.items()}
    meta_val, offsets = _unique_balanced_split("meta_val", counts["meta_val"], offsets, used_keys)
    offsets = {k: v + 211 for k, v in offsets.items()}
    eval_train, offsets = _unique_balanced_split("eval_train", counts["eval_train"], offsets, used_keys)
    offsets = {k: v + 173 for k, v in offsets.items()}
    eval_val, offsets = _unique_balanced_split("eval_val", counts["eval_val"], offsets, used_keys)
    offsets = {k: v + 199 for k, v in offsets.items()}
    heldout_test, offsets = _unique_balanced_split("heldout_test", counts["heldout_test"], offsets, used_keys)

    # Interleave EN & ZH excerpts for lm_test
    en_excerpts = [x for x in _UNSEEN_LM_EXCERPTS if "_en_" in x[0]]
    zh_excerpts = [x for x in _UNSEEN_LM_EXCERPTS if "_zh_" in x[0]]
    interleaved: list[tuple[str, str]] = []
    for e, z in zip(en_excerpts, zh_excerpts):
        interleaved.append(e)
        interleaved.append(z)
    lm_items: list[EmergenceTask] = []
    for label, text in interleaved[: counts["lm_test"]]:
        kt = normalize_content(text)
        if kt in used_keys:
            raise RuntimeError(f"Duplicate LM excerpt: {label}")
        used_keys.add(kt)
        lm_items.append(
            EmergenceTask(
                id=label,
                domain="lm",
                split="lm_test",
                prompt=text,
                answer="",
                answer_style="lm",
                content=f"ewt_lm:{text}",
                source="Unseen EN/ZH scientific & historical prose strictly disjoint from locked corpus docs.",
                kind="lm",
            )
        )
    lm_test = tuple(lm_items)

    splits_map: dict[str, tuple[EmergenceTask, ...]] = {
        "meta_train": meta_train,
        "meta_val": meta_val,
        "eval_train": eval_train,
        "eval_val": eval_val,
        "heldout_test": heldout_test,
        "lm_test": lm_test,
    }
    audit = verify_zero_overlap_splits(splits_map)
    manifest = _split_manifest(splits_map)
    return EmergenceDatasetBundle(
        meta_train=meta_train,
        meta_val=meta_val,
        eval_train=eval_train,
        eval_val=eval_val,
        heldout_test=heldout_test,
        lm_test=lm_test,
        zero_overlap_audit=audit,
        split_manifest=manifest,
    )
