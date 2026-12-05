"""Strict zero-overlap 4-skill capacity-pressure dataset builder for Item #34.

4 distinct skills interleaved 1:1:1:1 across every task split:
  1. arith: Multi-step compound integer & modular arithmetic
  2. code:  Multi-line Python branching & accumulator state tracing (AST verified)
  3. bool:  Compound 4-variable Boolean logic formulas (TRUE / FALSE)
  4. fsm:   Multi-step modular ring finite state machine (A / B / C / D)

Formal split sizes (exact multiples of 4 for perfect skill balance):
  - meta_train:   120 (30 per skill)
  - meta_val:      48 (12 per skill)
  - eval_train:   320 (80 per skill)
  - eval_val:      48 (12 per skill)
  - heldout_test:  96 (24 per skill)
  - lm_test:       16 (8 EN + 8 ZH unseen prose paragraphs)
"""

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

SKILL_DOMAINS: tuple[str, ...] = ("arith", "code", "bool", "fsm")


@dataclass(frozen=True, slots=True)
class EmergenceTaskV2:
    """Unified 4-skill task or LM excerpt item."""

    id: str
    domain: str          # "arith", "code", "bool", "fsm", "lm"
    split: str           # "meta_train", "meta_val", "eval_train", "eval_val", "heldout_test", "lm_test"
    prompt: str
    answer: str
    answer_style: str    # "int", "bool", "state", "lm"
    content: str
    source: str
    kind: str = "task"   # "task" or "lm"


@dataclass(frozen=True)
class EmergenceDatasetBundleV2:
    """Zero-overlap 6-way dataset bundle for Item #34."""

    meta_train: tuple[EmergenceTaskV2, ...]
    meta_val: tuple[EmergenceTaskV2, ...]
    eval_train: tuple[EmergenceTaskV2, ...]
    eval_val: tuple[EmergenceTaskV2, ...]
    heldout_test: tuple[EmergenceTaskV2, ...]
    lm_test: tuple[EmergenceTaskV2, ...]
    zero_overlap_audit: dict[str, object]
    split_manifest: dict[str, dict[str, object]]


def verify_task_answer(task: EmergenceTaskV2, text: str) -> dict[str, object]:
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


def _make_arith_task(index: int, split: str) -> EmergenceTaskV2:
    """Multi-step compound integer & modular arithmetic (richer 7-template family)."""
    a = 12 + (index * 23 + 11) % 67
    b = 5 + (index * 17 + 7) % 41
    c = 3 + (index * 13 + 5) % 29
    d = 2 + (index * 7 + 3) % 11
    e = 1 + (index * 5 + 2) % 13
    style = index % 7
    if style == 0:
        expr = f"({a} + {b}) * {d} - {c} + {e}"
        ans = (a + b) * d - c + e
    elif style == 1:
        mod = 7 + (c % 11)
        expr = f"({a} * {d} + {b} - {e}) % {mod}"
        ans = (a * d + b - e) % mod
    elif style == 2:
        expr = f"{a} * {d} - ({b} + {c}) + {e}"
        ans = a * d - (b + c) + e
    elif style == 3:
        mod = 6 + (d % 9)
        expr = f"(({a} + {b}) * {e} + {c}) % {mod}"
        ans = ((a + b) * e + c) % mod
    elif style == 4:
        expr = f"({a} - {c}) * {d} + {b} - {e}"
        ans = (a - c) * d + b - e
    elif style == 5:
        expr = f"({a} + {c}) // {d} + {b} - {e}"
        ans = (a + c) // d + b - e
    else:
        mod = 5 + (e % 11)
        expr = f"({a} * {e} + {b} * {d}) % {mod}"
        ans = (a * e + b * d) % mod
    prompt = f"Compute the exact integer value of {expr}. Reply with ONLY the integer."
    return EmergenceTaskV2(
        id=f"ewv2-arith-{split}-{index:04d}",
        domain="arith",
        split=split,
        prompt=prompt,
        answer=str(ans),
        answer_style="int",
        content=f"ewv2_arith:{expr}",
        source="Deterministic multi-step compound integer and modular arithmetic.",
        kind="task",
    )


def _make_code_task(index: int, split: str) -> EmergenceTaskV2:
    """Multi-line Python branching & accumulator state tracking verified by bounded AST interpreter."""
    x = 6 + (index * 19 + 5) % 43
    y = 3 + (index * 13 + 4) % 23
    z = 2 + (index * 11 + 3) % 15
    k = 2 + (index * 7 + 1) % 11
    style = index % 6
    if style == 0:
        thresh = 16 + (index % 17)
        src = (
            f"x = {x}\n"
            f"y = {y}\n"
            f"acc = {z}\n"
            f"if x > {thresh}:\n"
            f"    acc = acc + x - y\n"
            f"else:\n"
            f"    acc = acc + x + y\n"
            f"x = acc + {k}"
        )
    elif style == 1:
        src = (
            f"x = {x}\n"
            f"y = {y}\n"
            f"if x % 2 == 0:\n"
            f"    x = x // 2 + y\n"
            f"else:\n"
            f"    x = x - y + {k}\n"
            f"if x < {z + 10}:\n"
            f"    x = x + {z}\n"
            f"else:\n"
            f"    x = x - {z}"
        )
    elif style == 2:
        src = (
            f"x = {x}\n"
            f"y = {y}\n"
            f"acc = x + y\n"
            f"if acc > {22 + (index % 15)}:\n"
            f"    acc = acc - {k}\n"
            f"else:\n"
            f"    acc = acc + {k}\n"
            f"x = acc + {z}"
        )
    elif style == 3:
        m = 5 + (index % 7)
        src = (
            f"x = {x}\n"
            f"y = {y}\n"
            f"acc = (x + {k}) % {m}\n"
            f"acc = acc + y\n"
            f"if acc % 2 == 1:\n"
            f"    x = acc + {z}\n"
            f"else:\n"
            f"    x = acc - {z}"
        )
    elif style == 4:
        src = (
            f"x = {x}\n"
            f"y = {y}\n"
            f"x = x - {k}\n"
            f"if x < y:\n"
            f"    x = x + y + {z}\n"
            f"else:\n"
            f"    x = x - y + {z}"
        )
    else:
        src = (
            f"x = {x}\n"
            f"y = {y}\n"
            f"acc = {z}\n"
            f"if (x + y) % 3 == 0:\n"
            f"    acc = acc + x\n"
            f"else:\n"
            f"    acc = acc + y\n"
            f"x = acc * 2 - {k}"
        )
    state = ast_interpret(src)
    ans = str(state["x"])
    prompt = f"Trace the Python snippet below and reply with ONLY the final integer value of x:\n{src}"
    return EmergenceTaskV2(
        id=f"ewv2-code-{split}-{index:04d}",
        domain="code",
        split=split,
        prompt=prompt,
        answer=ans,
        answer_style="int",
        content=f"ewv2_code:{src}",
        source="Deterministic stateful Python branching and accumulator execution verified by AST interpreter.",
        kind="task",
    )


def _make_bool_task(index: int, split: str) -> EmergenceTaskV2:
    """Compound 4-variable propositional Boolean logic (24 distinct compound templates -> 384 unique instances)."""
    p = bool((index >> 0) & 1)
    q = bool((index >> 1) & 1)
    r = bool((index >> 2) & 1)
    s = bool((index >> 3) & 1)
    rule = (index >> 4) % 24
    rules: list[tuple[str, bool]] = [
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
        ("(NOT (P AND Q)) XOR (R OR S)", (not (p and q)) ^ (r or s)),
        ("(P XOR S) OR (NOT (Q OR R))", (p ^ s) or (not (q or r))),
        ("((P AND (NOT Q)) OR R) XOR S", ((p and (not q)) or r) ^ s),
        ("(NOT (P XOR R)) AND (Q OR S)", (not (p ^ r)) and (q or s)),
        ("((Q AND S) XOR P) OR (NOT R)", ((q and s) ^ p) or (not r)),
        ("(P OR (Q XOR R)) AND (NOT S)", (p or (q ^ r)) and (not s)),
        ("((NOT P) XOR Q) AND (R XOR S)", ((not p) ^ q) and (r ^ s)),
        ("(P AND (Q OR S)) XOR (NOT R)", (p and (q or s)) ^ (not r)),
        ("((R AND S) OR (NOT P)) XOR Q", ((r and s) or (not p)) ^ q),
        ("(NOT (Q AND S)) AND (P XOR R)", (not (q and s)) and (p ^ r)),
        ("((P XOR Q) OR S) XOR (R AND P)", ((p ^ q) or s) ^ (r and p)),
        ("((NOT R) AND (P OR Q)) XOR (NOT S)", ((not r) and (p or q)) ^ (not s)),
    ]
    expr, out = rules[rule]
    prompt = (
        f"Evaluate the boolean expression: {expr}.\n"
        f"Given P={str(p).upper()}, Q={str(q).upper()}, R={str(r).upper()}, S={str(s).upper()}.\n"
        f"Reply with ONLY TRUE or FALSE."
    )
    return EmergenceTaskV2(
        id=f"ewv2-bool-{split}-{index:04d}",
        domain="bool",
        split=split,
        prompt=prompt,
        answer="TRUE" if out else "FALSE",
        answer_style="bool",
        content=f"ewv2_bool:{rule}:{int(p)}{int(q)}{int(r)}{int(s)}",
        source="Deterministic 4-variable compound Boolean logic evaluation.",
        kind="task",
    )


_STATES = ("A", "B", "C", "D")
_FSM_TRANSITIONS: dict[str, dict[str, int]] = {
    "R": {"A": 1, "B": 1, "C": 1, "D": 1},     # +1 mod 4 clockwise
    "L": {"A": -1, "B": -1, "C": -1, "D": -1},  # -1 mod 4 counterclockwise
    "F": {"A": 2, "B": 2, "C": 2, "D": 2},     # +2 mod 4 opposite
    "S": {"A": 1, "B": -1, "C": 1, "D": -1},   # pair swap A<->B, C<->D
    "M": {"A": 0, "B": 2, "C": 0, "D": 2},     # mirror B<->D, keep A, C
}


def _make_fsm_task(index: int, split: str) -> EmergenceTaskV2:
    """Multi-step 4-state modular ring finite state machine (4-5 commands across 5 operators)."""
    start_idx = index % 4
    cmd_alphabet = ("R", "L", "F", "S", "M")
    n_cmds = 4 + ((index // 4) % 2)
    cmds: list[str] = []
    cur = index // 4 + 29
    for step_i in range(n_cmds):
        cur = (cur * 17 + step_i * 11 + 7) % 1009
        cmds.append(cmd_alphabet[cur % len(cmd_alphabet)])
    state_idx = start_idx
    for cmd in cmds:
        st_name = _STATES[state_idx]
        state_idx = (state_idx + _FSM_TRANSITIONS[cmd][st_name]) % 4
    final_state = _STATES[state_idx]
    cmd_str = " ".join(cmds)
    prompt = (
        "A 4-state modular ring machine has states A, B, C, D in clockwise order.\n"
        "Commands: R moves +1 clockwise, L moves -1 counterclockwise, "
        "F flips +2 opposite, S swaps A<->B and C<->D, M swaps B<->D (keeps A and C).\n"
        f"Start at state {_STATES[start_idx]} and apply commands in order: {cmd_str}.\n"
        "Reply with ONLY the final state letter (A, B, C, or D)."
    )
    return EmergenceTaskV2(
        id=f"ewv2-fsm-{split}-{index:04d}",
        domain="fsm",
        split=split,
        prompt=prompt,
        answer=final_state,
        answer_style="state",
        content=f"ewv2_fsm:{_STATES[start_idx]}:{cmd_str}",
        source="Deterministic multi-step 4-state modular ring finite state machine.",
        kind="task",
    )


# 16 unseen natural prose paragraphs (8 EN + 8 ZH), strictly disjoint from the 4 locked .md docs.
_UNSEEN_LM_EXCERPTS: tuple[tuple[str, str], ...] = (
    ("ewv2_lm_en_01", "Submarine canyons funnel dense sediment-laden turbidity currents across continental slopes, sculpting meandering abyssal channels thousands of meters below sunlit surface waters."),
    ("ewv2_lm_en_02", "Clockmakers in eighteenth-century workshops paired brass and steel strips inside balance wheels so opposing thermal expansion kept marine timekeepers steady across tropical latitudes."),
    ("ewv2_lm_en_03", "Peat bogs preserve ancient pollen grains for millennia because waterlogged acidic layers starve aerobic microbes of the oxygen needed for rapid organic decay."),
    ("ewv2_lm_en_04", "Piezoelectric quartz crystals vibrate at remarkably stable resonant frequencies when driven by alternating electric fields, anchoring timing circuits inside modern radios and computers."),
    ("ewv2_lm_en_05", "Mountain rain shadows develop when moist maritime air climbs windward slopes, cools adiabatically to drop heavy rain, and descends the leeward ridge warm and dry."),
    ("ewv2_lm_en_06", "Monarch butterflies navigate thousands of kilometers southward each autumn using a time-compensated sun compass linked to circadian clock neurons inside their antennae."),
    ("ewv2_lm_en_07", "Porcelain glazes fuse finely ground feldspar, silica, and kaolin clay at high kiln temperatures into a glassy waterproof shell tightly bonded to the ceramic body."),
    ("ewv2_lm_en_08", "Tidal bores surge upriver as steep breaking waves whenever an incoming spring tide enters a narrow funnel-shaped estuary against an outgoing freshwater current."),
    ("ewv2_lm_zh_01", "深海浊流携带大量陆源泥沙沿大陆坡高速奔涌，在漆黑的海底冲刷出蜿蜒绵长的海底峡谷与冲积扇。"),
    ("ewv2_lm_zh_02", "潮汐涌潮多出现在河口呈喇叭状收束的江段，大潮期间上涨的海水受到浅滩阻滞，叠聚成陡峭水墙逆流推进。"),
    ("ewv2_lm_zh_03", "高寒泥炭沼泽长期处于积水缺氧和弱酸性环境，极大抑制了微生物分解速度，从而完好封存了数千年前的古植物花粉。"),
    ("ewv2_lm_zh_04", "石英晶体具备稳定的压电效应，在交变电场激励下能以极高精度保持机械谐振，成为电子设备中不可或缺的时钟基准。"),
    ("ewv2_lm_zh_05", "湿润气流翻越高大山脉时在迎风坡抬升凝结降雨，越过山脊下沉后水汽锐减且气温升高，从而在背风一侧形成干旱雨影区。"),
    ("ewv2_lm_zh_06", "瓷器釉面由长石、石英与高岭土等矿物粉末经高温熔融而成，冷却后在胎体表面形成致密光滑且耐腐蚀的玻璃质保护层。"),
    ("ewv2_lm_zh_07", "迁徙蝶类依赖触角内的生物钟神经元校准太阳方位角，即使日照角度随时间不断变化，依然能沿既定方向长途飞越山川。"),
    ("ewv2_lm_zh_08", "精密航海天文钟通过双金属补偿摆轮抵消温度起伏带来的游丝弹性变化，使远洋船只在漫长航程中能够准确推算经度。"),
)


def _unique_balanced_split(
    split_name: str,
    total_count: int,
    start_offsets: dict[str, int],
    used_keys: set[str],
) -> tuple[tuple[EmergenceTaskV2, ...], dict[str, int]]:
    """Build a 4-skill balanced (arith / code / bool / fsm) interleaved split with strict uniqueness."""
    makers: list[tuple[str, Callable[[int, str], EmergenceTaskV2]]] = [
        ("arith", _make_arith_task),
        ("code", _make_code_task),
        ("bool", _make_bool_task),
        ("fsm", _make_fsm_task),
    ]
    offsets = dict(start_offsets)
    items: list[EmergenceTaskV2] = []
    for slot in range(total_count):
        domain, maker = makers[slot % 4]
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


def _split_manifest(splits: dict[str, tuple[EmergenceTaskV2, ...]]) -> dict[str, dict[str, object]]:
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


def build_emergence_dataset_v2(*, quick: bool = False) -> EmergenceDatasetBundleV2:
    """Build strict zero-overlap 6-way 4-skill dataset matching Item #34 specification.

    Formal counts (quick=False):
      - meta_train:   120
      - meta_val:      48
      - eval_train:   320
      - eval_val:      48
      - heldout_test:  96
      - lm_test:       16
    """
    if quick:
        counts = {
            "meta_train": 24,
            "meta_val": 12,
            "eval_train": 32,
            "eval_val": 12,
            "heldout_test": 16,
            "lm_test": 4,
        }
    else:
        counts = {
            "meta_train": 120,
            "meta_val": 48,
            "eval_train": 320,
            "eval_val": 48,
            "heldout_test": 96,
            "lm_test": 16,
        }

    used_keys: set[str] = set()
    # Note: bool has 384 unique (rule, p, q, r, s) combinations across 158 total bool tasks needed:
    # (120+48+320+48+96)/4 = 632/4 = 158 bool tasks! Start bool at 0 with small clean strides so we never wrap!
    offsets = {"arith": 200, "code": 200, "bool": 0, "fsm": 200}

    meta_train, offsets = _unique_balanced_split("meta_train", counts["meta_train"], offsets, used_keys)
    offsets["arith"] += 137
    offsets["code"] += 137
    offsets["bool"] += 16
    offsets["fsm"] += 137

    meta_val, offsets = _unique_balanced_split("meta_val", counts["meta_val"], offsets, used_keys)
    offsets["arith"] += 211
    offsets["code"] += 211
    offsets["bool"] += 16
    offsets["fsm"] += 211

    eval_train, offsets = _unique_balanced_split("eval_train", counts["eval_train"], offsets, used_keys)
    offsets["arith"] += 173
    offsets["code"] += 173
    offsets["bool"] += 16
    offsets["fsm"] += 173

    eval_val, offsets = _unique_balanced_split("eval_val", counts["eval_val"], offsets, used_keys)
    offsets["arith"] += 199
    offsets["code"] += 199
    offsets["bool"] += 16
    offsets["fsm"] += 199

    heldout_test, offsets = _unique_balanced_split("heldout_test", counts["heldout_test"], offsets, used_keys)

    # Interleave EN & ZH excerpts for lm_test
    en_excerpts = [x for x in _UNSEEN_LM_EXCERPTS if "_en_" in x[0]]
    zh_excerpts = [x for x in _UNSEEN_LM_EXCERPTS if "_zh_" in x[0]]
    interleaved: list[tuple[str, str]] = []
    for e, z in zip(en_excerpts, zh_excerpts):
        interleaved.append(e)
        interleaved.append(z)
    lm_items: list[EmergenceTaskV2] = []
    for label, text in interleaved[: counts["lm_test"]]:
        kt = normalize_content(text)
        if kt in used_keys:
            raise RuntimeError(f"Duplicate LM excerpt: {label}")
        used_keys.add(kt)
        lm_items.append(
            EmergenceTaskV2(
                id=label,
                domain="lm",
                split="lm_test",
                prompt=text,
                answer="",
                answer_style="lm",
                content=f"ewv2_lm:{text}",
                source="Unseen EN/ZH scientific & historical prose strictly disjoint from locked corpus docs.",
                kind="lm",
            )
        )
    lm_test = tuple(lm_items)

    splits_map: dict[str, tuple[EmergenceTaskV2, ...]] = {
        "meta_train": meta_train,
        "meta_val": meta_val,
        "eval_train": eval_train,
        "eval_val": eval_val,
        "heldout_test": heldout_test,
        "lm_test": lm_test,
    }
    audit = verify_zero_overlap_splits(splits_map)
    manifest = _split_manifest(splits_map)
    return EmergenceDatasetBundleV2(
        meta_train=meta_train,
        meta_val=meta_val,
        eval_train=eval_train,
        eval_val=eval_val,
        heldout_test=heldout_test,
        lm_test=lm_test,
        zero_overlap_audit=audit,
        split_manifest=manifest,
    )
