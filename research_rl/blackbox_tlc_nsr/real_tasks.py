"""Frozen text tasks, a restricted trace oracle, and exact output verification."""

import ast
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import operator
import re
import unicodedata


@dataclass(frozen=True, slots=True)
class Task:
    id: str
    domain: str
    split: str
    prompt: str
    answer: str
    answer_style: str
    source: str
    choices: tuple[str, ...] = ()
    content: str = ""


_SOURCES = {
    "a": "Original authored and deterministically instantiated arithmetic and symbol-tracking questions.",
    "b": "Original deterministic Python snippets, independently labeled by a bounded AST interpreter.",
    "combo": "Original single-prompt composition: an unobserved arithmetic result initializes a new code trace.",
    "commonsense": "Original four-option commonsense questions with fixed answers and option order.",
}
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}
_COMPARE = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
            ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne}
_AST_NODES = {
    ast.Module, ast.Assign, ast.If, ast.Name, ast.Load, ast.Store, ast.Constant,
    ast.BinOp, ast.UnaryOp, ast.USub, ast.Compare, *_BIN, *_COMPARE,
}


def interpret(program, initial=None):
    """Interpret bounded integer assignments and conditions without Python execution."""
    if len(program) > 1200:
        raise ValueError("trace source is too long")
    tree = ast.parse(program, mode="exec")
    nodes = tuple(ast.walk(tree))
    if len(nodes) > 128 or any(type(node) not in _AST_NODES for node in nodes):
        raise ValueError("unsupported trace syntax")
    values = dict(initial or {})

    def integer(value):
        if type(value) is not int or abs(value) > 1_000_000:
            raise ValueError("trace requires bounded integers")
        return value

    def expression(node):
        if isinstance(node, ast.Constant):
            return integer(node.value)
        if isinstance(node, ast.Name):
            if node.id not in values:
                raise ValueError("undefined trace variable")
            return integer(values[node.id])
        if isinstance(node, ast.UnaryOp):
            return integer(-expression(node.operand))
        if isinstance(node, ast.BinOp):
            return integer(_BIN[type(node.op)](expression(node.left), expression(node.right)))
        raise ValueError("unsupported trace expression")

    for node in nodes:
        if isinstance(node, ast.Assign) and (
            len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name)
        ):
            raise ValueError("trace assignment needs one variable")
        if isinstance(node, ast.If) and (
            not isinstance(node.test, ast.Compare) or len(node.test.ops) != 1
        ):
            raise ValueError("trace condition needs one comparison")

    def statements(body):
        for node in body:
            if isinstance(node, ast.Assign):
                values[node.targets[0].id] = expression(node.value)
            elif isinstance(node, ast.If):
                test = node.test
                condition = _COMPARE[type(test.ops[0])](
                    expression(test.left), expression(test.comparators[0]))
                statements(node.body if condition else node.orelse)
            else:
                raise ValueError("unsupported trace statement")

    for value in values.values():
        integer(value)
    statements(tree.body)
    return values


def _arithmetic(index):
    n = 10 + index
    k = 2 + index % 5
    offset = 3 + index % 7
    style = index % 6
    if style == 0:
        prompt = f"A jar has {n} stones. Add {offset}, then take away {k}. How many remain? Reply with the integer alone."
        answer = n + offset - k
    elif style == 1:
        prompt = f"Start at -{n}, multiply by {k}, then add {offset}. Give only the resulting signed integer."
        answer = -n * k + offset
    elif style == 2:
        prompt = f"Let p = {n} - {offset}. Let q = p * {k}. Write p and q in that order as [p, q], using numbers in place of names."
        return prompt, f"[{n - offset}, {(n - offset) * k}]", "list"
    elif style == 3:
        prompt = f"小安有 {n} 枚棋子，又收到 {offset} 枚，接着送出 {k} 枚。最后有多少枚？只写整数。"
        answer = n + offset - k
    elif style == 4:
        prompt = f"Take {n} modulo {k + 1}, then add {offset}. Give the final value on one line in the form result=<integer>."
        return prompt, f"result={n % (k + 1) + offset}", "label"
    else:
        prompt = f"A symbol T(x) means (x + {offset}) * {k}. Evaluate T({n}) - T({n-2}) + {offset}. Give just the integer."
        answer = 2 * k + offset
    return prompt, str(answer), "int"


def _trace(index):
    n = 5 + index
    k = 2 + index % 4
    offset = 1 + index % 7
    style = index % 5
    if style == 0:
        source = f"x = {n}\ny = x + {offset}\nif y % {k} == 0:\n    x = y // {k}\nelse:\n    x = y + {k}"
        query, keys, answer_style = "Give only the final integer x.", ("x",), "int"
    elif style == 1:
        source = f"x = {n}\ny = {offset}\nif x % {k} != 0:\n    y = x - y\nelse:\n    y = y + x\nx = y + {k}"
        query, keys, answer_style = "Give the final x and y as [x, y], substituting their values.", ("x", "y"), "list"
    elif style == 2:
        source = f"x = -{n}\ny = x + {offset}\nif y < -{k}:\n    x = x - y\nelse:\n    x = y * {k}"
        query, keys, answer_style = "Write the final x as result=<integer>.", ("x",), "label"
    elif style == 3:
        source = f"x = {n}\ny = x - {offset}\nif y >= {k}:\n    x = y + {k}\nelse:\n    x = {k} - y"
        query, keys, answer_style = "只写变量 x 的最后一个整数值。", ("x",), "int"
    else:
        source = f"x = {n}\ny = x % {k}\nif y != {offset}:\n    x = x + y\nelse:\n    x = x - {offset}\ny = x // {k}"
        query, keys, answer_style = "Report only the final integer y.", ("y",), "int"
    state = interpret(source)
    answer = _format_values(tuple(state[key] for key in keys), answer_style)
    header = "Trace the assignments as Python executes them." if style != 3 else "按 Python 的规则追踪以下赋值。"
    return f"{header}\n\n{source}\n\n{query}", answer, answer_style, source


def _format_values(values, style):
    if style == "list":
        return f"[{values[0]}, {values[1]}]"
    if style == "label":
        return f"result={values[0]}"
    return str(values[0])


def _combo(index):
    x = 16 + index * 2
    y = 2 + index % 4
    z = 1 + index * 3
    stage_one = f"Subtract {y} from {x}, then add {z}. The result is the initial value of v in the code below."
    if index % 2:
        program = f"u = v % {y + 1}\nif u <= {y // 2}:\n    v = v + u\nelse:\n    v = v - u\nu = v + {z}"
        query, keys, style = "Return the final v and u as [v, u] using numbers.", ("v", "u"), "list"
    else:
        program = f"u = v + {z}\nif u % {y + 1} == 0:\n    v = (u - v) * {y}\nelse:\n    v = v - u // {y}\nv = v + {y}"
        query, keys, style = "Return only the final integer v.", ("v",), "int"
    state = interpret(program, {"v": x - y + z})
    prompt = f"{stage_one}\n\n{program}\n\n{query}"
    return Task(f"combo-test-{index:02}", "combo", "test", prompt,
                _format_values(tuple(state[key] for key in keys), style), style,
                _SOURCES["combo"], content=f"{x}-{y}+{z}\n{program}")


_LM = {
    "dev": (
        ("Jane Austen, Pride and Prejudice, chapter 1",
         "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife. However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families, that he is considered as the rightful property of some one or other of their daughters."),
        ("《论语·学而》第一章，简体字与现代标点",
         "学而时习之，不亦说乎？有朋自远方来，不亦乐乎？人不知而不愠，不亦君子乎？"),
        ("Charlotte Brontë, Jane Eyre, chapter 1, opening",
         "There was no possibility of taking a walk that day. We had been wandering, indeed, in the leafless shrubbery an hour in the morning; but since dinner the cold winter wind had brought with it clouds so sombre, and a rain so penetrating, that further out-door exercise was now out of the question."),
        ("《孟子·梁惠王下》庄暴见孟子章，简体字与现代标点",
         "独乐乐，与人乐乐，孰乐？曰：不若与人。曰：与少乐乐，与众乐乐，孰乐？曰：不若与众。"),
    ),
    "test": (
        ("Lewis Carroll, Alice's Adventures in Wonderland, chapter 1, opening",
         "Alice was beginning to get very tired of sitting by her sister on the bank, and of having nothing to do: once or twice she had peeped into the book her sister was reading, but it had no pictures or conversations in it."),
        ("陶渊明《桃花源记》开头，简体字与现代标点",
         "晋太元中，武陵人捕鱼为业。缘溪行，忘路之远近。忽逢桃花林，夹岸数百步，中无杂树，芳草鲜美，落英缤纷。渔人甚异之，复前行，欲穷其林。"),
        ("Herman Melville, Moby-Dick, chapter 1, opening",
         "Call me Ishmael. Some years ago, never mind how long precisely, having little or no money in my purse, and nothing particular to interest me on shore, I thought I would sail about a little and see the watery part of the world."),
        ("朱自清《背影》首段，简体字",
         "我与父亲不相见已二年余了，我最不能忘记的是他的背影。"),
        ("Mark Twain, Adventures of Huckleberry Finn, chapter 1, opening",
         "You don't know about me without you have read a book by the name of The Adventures of Tom Sawyer; but that ain't no matter. That book was made by Mr. Mark Twain, and he told the truth, mainly."),
        ("柳宗元《小石潭记》开头，简体字与现代标点",
         "从小丘西行百二十步，隔篁竹，闻水声，如鸣珮环，心乐之。伐竹取道，下见小潭，水尤清冽。全石以为底，近岸，卷石底以出。"),
        ("Abraham Lincoln, Gettysburg Address, opening",
         "Four score and seven years ago our fathers brought forth on this continent, a new nation, conceived in Liberty, and dedicated to the proposition that all men are created equal."),
        ("欧阳修《醉翁亭记》开头，简体字与现代标点",
         "环滁皆山也。其西南诸峰，林壑尤美，望之蔚然而深秀者，琅琊也。山行六七里，渐闻水声潺潺，而泻出于两峰之间者，酿泉也。"),
    ),
}

_COMMONSENSE = (
    ("You have a wet towel and want it to dry sooner. What should you do?",
     ("Seal it in a plastic bag", "Hang it spread out in moving air", "Put it in a bucket of water", "Wrap it in wet newspaper"), "B"),
    ("要把书架上较高处的一本书取下来，哪样东西最有用？",
     ("围巾", "铅笔", "结实的梯凳", "纸巾"), "C"),
    ("A mug of tea is hotter than you'd like. Which action normally cools it?",
     ("Wait with the mug uncovered", "Heat it in a microwave", "Pour in boiling water", "Set it on an active hot plate"), "A"),
    ("你要从冰箱里取出的一袋冷冻蔬菜保持冷冻，随后应放在哪里？",
     ("阳台", "暖炉旁", "餐桌下", "冷冻室"), "D"),
    ("Which object would you use to fasten two sheets of paper temporarily?",
     ("A spoon", "A paper clip", "A sponge", "A glove"), "B"),
    ("雨天窗玻璃的外侧全是水滴。下列哪一种物品适合把玻璃刮干？",
     ("刮水器", "订书机", "塑料袋", "钥匙"), "A"),
    ("To find the size of a room along one wall, which tool is most useful?",
     ("A kitchen timer", "A thermometer", "A tape measure", "A bathroom scale"), "C"),
    ("要在安静的房间内听到小音量的录音，同时尽量不影响其他人，应该用什么？",
     ("扩音喇叭", "电扇", "手电筒", "耳机"), "D"),
)


def build_tasks(*, quick):
    result = {}
    for split, count, start in (("train", 4 if quick else 32, 0),
                                ("dev", 2 if quick else 4, 32),
                                ("test", 2 if quick else 8, 36)):
        a, b = [], []
        for index in range(start, start + count):
            prompt, answer, style = _arithmetic(index)
            a.append(Task(f"a-{split}-{index:02}", "a", split, prompt, answer, style,
                          _SOURCES["a"], content=prompt))
            prompt, answer, style, code = _trace(index)
            b.append(Task(f"b-{split}-{index:02}", "b", split, prompt, answer, style,
                          _SOURCES["b"], content=code))
        result.update({f"{split}_a": tuple(a), f"{split}_b": tuple(b)})
    result["test_combo"] = tuple(_combo(index) for index in range(2 if quick else 8))
    for split, rows in _LM.items():
        result[f"lm_{split}"] = tuple(
            Task(f"lm-{split}-{index:02}", "lm", split, excerpt, "", "plain", source, content=excerpt)
            for index, (source, excerpt) in enumerate(rows[:(2 if quick else len(rows))]))
    commonsense = []
    for index, (question, choices, answer) in enumerate(_COMMONSENSE[:(2 if quick else 8)]):
        options = "\n".join(f"{letter}. {option}" for letter, option in zip("ABCD", choices, strict=True))
        prompt = f"{question}\n{options}\nReply with only the option letter."
        commonsense.append(Task(f"commonsense-test-{index:02}", "commonsense", "test",
                                prompt, answer, "choice", _SOURCES["commonsense"],
                                choices, f"{question}\n{options}"))
    result["commonsense_test"] = tuple(commonsense)
    describe_tasks(result)
    return result


def normalize_content(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def describe_tasks(tasks):
    sets = {"train": set(), "dev": set(), "test": set()}
    ids = set()
    groups = {}
    for name, cases in tasks.items():
        rows = []
        for case in cases:
            if case.id in ids:
                raise ValueError(f"duplicate task id: {case.id}")
            if not case.content or (bool(case.choices) != (case.answer_style == "choice")):
                raise ValueError(f"invalid source content or choice fields: {case.id}")
            ids.add(case.id)
            sets[case.split].update((normalize_content(case.prompt), normalize_content(case.content)))
            rows.append(asdict(case))
        blob = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        groups[name] = {"count": len(rows), "sha256": sha256(blob).hexdigest(),
                        "sources": list(dict.fromkeys(case.source for case in cases)),
                        "answer_styles": sorted({case.answer_style for case in cases})}
    overlaps = {f"{a}/{b}": len(sets[a] & sets[b]) for a, b in
                (("train", "dev"), ("train", "test"), ("dev", "test"))}
    if any(overlaps.values()):
        raise ValueError(f"normalized partition overlap: {overlaps}")
    return {"groups": groups, "normalized_content_overlap": overlaps,
            "normalization": "Unicode NFKC, casefold, collapse whitespace over both prompt and task content; only full-content exact collision."}


_NUMBER = r"(?:0|-?[1-9][0-9]{0,6})"
_PATTERNS = {
    "int": re.compile(f"({_NUMBER})", re.ASCII),
    "list": re.compile(rf"\[ *({_NUMBER}) *, *({_NUMBER}) *\]", re.ASCII),
    "label": re.compile(rf"result *= *({_NUMBER})", re.ASCII),
    "choice": re.compile("[A-D]", re.ASCII),
}


def verify_answer(task, text):
    """Score the entire final text with ASCII grammar and typed exact match."""
    garbled = any(char == "\ufffd" or (
        unicodedata.category(char).startswith("C") and char not in "\r\n\t"
    ) for char in text)
    stripped = text.strip(" \t\r\n")
    pattern = _PATTERNS.get(task.answer_style)
    match = pattern.fullmatch(stripped) if pattern and not garbled else None
    parsed = None
    if match:
        fields = tuple(int(value) for value in match.groups())
        if task.answer_style == "choice":
            parsed = stripped
        elif task.answer_style == "list":
            parsed = list(fields)
        else:
            parsed = fields[0]
    target = pattern.fullmatch(task.answer) if pattern else None
    correct = bool(match and target and (match.group() == target.group() if task.answer_style == "choice"
                                         else match.groups() == target.groups()))
    return {"correct": correct, "format_ok": match is not None,
            "garbled": garbled, "parsed": parsed}

