"""Deterministic final-answer verifier for math RLVR (GSM8K / MATH style).

Pipeline for one completion (every step is plain string scanning or a linear, anchored regex on a
length-bounded string; nothing is ``eval``-ed, no sympy, no signal-based timeouts):

1. **Size guard** - only the first ``max_completion_chars`` characters (plus terminator slack) are ever
   scanned; a longer completion without an earlier terminator is a ``format_error``.
2. **Termination** - the text is cut at the *first* terminator string (``</s>``, ``<|im_end|>``, ...).
   ``verify(..., truncated=True)`` tells the verifier the generation was cut by the length limit; the
   flag is trusted even when a terminator string appears in the text (with TRL's
   ``skip_special_tokens=True`` decoding such a string came from ordinary tokens, so the generation did
   *not* stop there). ``terminator_overrides_truncated=True`` lets a textual terminator clear the flag -
   only meaningful for raw decoding that keeps special tokens. By default a truncated completion gets
   ``status="truncated"`` even if it contains an answer (the answer may be cut off, e.g. ``\\boxed{12``
   of ``\\boxed{123}``); ``grade_truncated=True`` grades it normally instead.
3. **Extraction** - extractors are tried in the configured order, the first one that finds something wins:

   * ``"boxed"``: ``\\boxed{...}`` / ``\\fbox{...}`` with nested braces (``\\{`` / ``\\}`` are escapes);
     the **last** box wins. An unbalanced box or an empty selected box is a ``format_error``. With
     ``strict_boxed=True`` exactly one *distinct* boxed answer must exist (distinct = different after
     normalisation and numeric canonicalisation, so ``\\boxed{1}`` and ``\\boxed{1.0}`` agree), and a
     completion without any box is a ``format_error``. ``\\boxed`` not followed by ``{`` is ignored.
   * ``"gsm8k"``: the answer span after the last ``####`` that is not a markdown heading. A heading is
     ``####`` followed by a word with more text after it (``#### Step 1: add``, ``#### Let's add``) or
     by a label and a title (``#### 2. Add``, ``#### (a) Add``, ``#### 1st step``). A label counts as a
     heading only if an answer (for a later extractor) or a word heading follows it, so ``#### 18. That is
     the total.`` stays an answer even after an earlier ``the answer is 17``. If all ``####`` are headings,
     the later extractors decide when their answer contains a digit or LaTeX, or is a text after
     ``Answer:`` below the headings; otherwise (nothing found, ``Because the answer is positive``) the
     last heading is read as a textual answer (``#### Yes`` -> ``Yes``). Heuristic: over a textual
     ``####`` answer with more text after it, a numeric ``####`` or ``the answer is 5`` elsewhere wins, and
     below a heading a purely textual ``the answer is Paris`` is not found. Not detected as headings: titles starting with a symbol, an emoji or
     an unpunctuated single letter or number (``#### A quick check``, ``#### 2 ways``).
   * ``"answer_phrase"``: the answer span after the last ``Answer:`` / ``answer is`` /
     ``final answer is`` (case-insensitive; markdown ``**Answer:**`` / ``**Final Answer**:`` included).

   For these two line-based extractors the answer span (:func:`_line_answer`) is bounded, not the whole
   rest of the line: after skipping whitespace and markdown ``*``, it is either a ``$...$`` / ``$$...$$``
   / ``\\(...\\)`` / ``\\[...\\]`` span closed on the same line, or a run of whitespace-separated
   tokens that stops *before* the first plain English word (2+ letters only, e.g. ``apples``,
   ``because``, ``(since``) and *after* a token ending in ``. , ; : ?`` - both only outside brackets, and
   the first token is always taken. So ``The answer is 42. Let me check`` -> ``42``, ``#### 5 apples``
   -> ``5``, ``Answer: (1, 2]`` -> ``(1,2]``, ``Answer: x^2 + 1`` -> ``x^2+1``, ``The answer is $18.``
   -> ``18`` (an unclosed ``$``, or one whose closing ``$`` is followed by a digit, is a currency sign). This is a heuristic: a multi-word textual answer
   keeps only its first word, and units written as words are dropped. The rest of the line is trailing
   text. A ``####`` reference is reduced with the same rules.

   Both keep *all* numeric candidates of a multi-candidate answer (``12 or 13``, ``12, 13``), so it
   never equals one of them unless all candidates have the same value. Detected is only a plain number
   on the same line right after ``or`` / ``and`` / ``vs`` / a comma, optionally with adverbs or ``else`` /
   ``even`` / ``also`` in between; a comma followed by a calculation (``7, 3 + 4 = 7``) is commentary. In all
   other cases (``7 dollars or 999 dollars``, ``7 or x``, ``7; 999``, ``7 or`` + newline + ``999``) the
   first candidate is graded: a policy can still hedge that way.

   ``"answer_phrase"`` additionally skips leading adverbs (``clearly 12`` / ``approximately 12`` ->
   ``12``). The answer must be on the same line as the phrase (``Answer:`` followed by a newline is a
   ``format_error``).

   Nothing found -> ``no_answer``.
4. **Trailing text** - default: reasoning text before/after the answer is allowed (for every extractor).
   ``strict_trailing=True`` rejects any non-whitespace after the answer span except closing math
   delimiters ``$``, ``\\]``, ``\\)``, markdown ``*`` and a period.
5. **Normalisation** (:func:`normalize_answer`) - see its docstring.
6. **Equivalence** - if both sides parse as exact rationals (:func:`parse_number`: integers, decimals,
   scientific notation with bounded exponent, ``a/b``, ``\\frac{a}{b}``, ``a\\times10^{k}``) they are
   compared with :class:`fractions.Fraction` (``1.0 == 1``, ``0.5 == 1/2``, ``-0 == 0``, ``007 == 7``).
   Otherwise the normalised strings are compared exactly (case-sensitive). That string fallback is a
   deliberate, documented limitation: symbolic equivalence (``2\\sqrt{2}`` vs ``\\sqrt{8}``), interval
   or set reordering, units other than degrees/percent and ``x=5`` vs ``5`` are **not** recognised.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from fractions import Fraction
from typing import Any, NamedTuple

from research_rl.core.registry import VERIFIERS
from research_rl.rewards.verifier_interface import BaseVerifier, RewardScheme, Status

DEFAULT_TERMINATORS: tuple[str, ...] = (
    "</s>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|eot_id|>",
    "<|end_of_text|>",
)
EXTRACTORS: tuple[str, ...] = ("boxed", "gsm8k", "answer_phrase")

_BOX_RE = re.compile(r"\\(?:boxed|fbox)")
_ANSWER_PHRASE_RE = re.compile(
    r"\b(?:final\s+)?answer(?:\s+is\b[ \t]*:?|[ \t]*(?:\*\*[ \t]*)?:)",
    re.IGNORECASE,  # no ambiguous runs
)
_HASHES_RE = re.compile(r"#{4,}")
# First token of a possible markdown heading: "Step" / "Let's" / "Step-by-step" / "Step1:" / "Answer:5" ...
_TITLE_WORD_RE = re.compile(r"[^\W\d_]{2,}(?:[-'’][^\W\d_]+)*[0-9]{0,2}(?:[:：].*)?")
# ... or a label before a title: "1." / "2)" / "(a)" / "A." / "1st"
_TITLE_LABEL_RE = re.compile(r"\(?(?:[0-9]{1,2}|[A-Za-z])[.):：]+|[0-9]{1,2}(?:st|nd|rd|th)[.:]?")
_NUMERIC_RE = re.compile(r"[0-9\\$]")
_ALLOWED_TRAILING_RE = re.compile(r"(?:\s|\$|\\\]|\\\)|\.|\*)*")
_LEFT_RIGHT_RE = re.compile(r"\\(?:left|right)(?:\.|(?![A-Za-z]))")  # "\left." / "\right." = null delimiter
_LEAD_RE = re.compile(r"[ \t*]*")
_TOKEN_RE = re.compile(r"[^ \t]+")
_WORD_RE = re.compile(r"[^\W\d_]{2,}")
_WORD_STRIP = "*()[]{}\"'.,;:!?"
_STOP_PUNCT = ".,;:?"
_DELIMS = (("$$", "$$"), ("$", "$"), ("\\(", "\\)"), ("\\[", "\\]"))
_TEXT_CMD_RE = re.compile(r"\\(?:text|textbf|textrm|textit|mathrm|mathbf|mbox|operatorname)\s*\{([^{}]*)\}")
_FRAC_SHORT_RE = re.compile(r"\\frac([0-9])([0-9])")
_FRAC_RE = re.compile(r"\\frac\{([^{}]*)\}\{([^{}]*)\}")
_DECIMAL_RE = re.compile(r"([-+]?)([0-9]*)(?:\.([0-9]*))?(?:[eE]([-+]?[0-9]{1,9}))?")
_THOUSANDS_RE = re.compile(r"-?[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?")
_WS_RE = re.compile(r"\s+")
_THIN_RE = re.compile(r"\\[,;: ]|~")
# 修正：帶分數 "1 1/2" 的空白要保留，否則會被併成 11/2（其他數字間的空白照舊合併）。
_MIXED_RE = re.compile(r"([-+]?[0-9]+)\s+([0-9]+)\s*/\s*([0-9]+)\.?")
# 修正：答案片語的候選偵測與開頭副詞（"12 or 13" 不可算 12；"clearly 12" 要抽出 12）。
_LEAD_ADVERBS = frozenset(
    "clearly approximately about around roughly exactly simply just obviously definitely probably likely "  # noqa: SIM905
    "possibly maybe perhaps therefore thus hence indeed actually precisely certainly surely evidently".split()
)
_HEDGE_SEPARATORS = frozenset(("or", "and", "vs", "vs.", "versus"))
_HEDGE_FILLERS = _LEAD_ADVERBS | {"else", "even", "also"}
_COPULAS = frozenset("is are was were isn't aren't would could can cannot".split())  # noqa: SIM905
_CANDIDATE_RE = re.compile(r"[-+]?\$?[-+]?(?:[0-9]+(?:[.,][0-9]+)*|\.[0-9]+)(?:/[0-9]+)?(?:\\?%)?")
_OPERATORS = frozenset("+ - * / = × · ÷ \\times \\cdot \\div".split())  # noqa: SIM905
_UNICODE_MINUS = ("\u2212", "\ufe63", "\uff0d")
_TIMES_TEN = ("\\times10^", "\\cdot10^", "×10^", "*10^")
_DEGREE_MARKERS = ("^{\\circ}", "^\\circ", "\\degree", "°")


class _FormatError(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _Found(NamedTuple):
    raw: str
    start: int  # of the marker / phrase / box
    end: int  # of the answer span
    extractor: str
    explicit: bool = True  # False: only words after "the answer is" ("... is positive"), maybe commentary

    @property
    def numeric(self) -> bool:
        return self.extractor == "boxed" or _NUMERIC_RE.search(self.raw) is not None


def normalize_answer(answer: str, *, strip_percent: bool = True, strip_degrees: bool = True) -> str:
    """Canonical string form of a final answer.

    Removes escaped dollars ``\\$`` (currency), surrounding ``$...$`` / ``\\(...\\)`` / ``\\[...\\]``,
    ``\\left`` / ``\\right`` (with the null delimiters ``\\left.`` / ``\\right.``), ``\\displaystyle``,
    LaTeX spacing (``\\!``, ``\\,``, ``\\;``, ``\\:``, ``\\ ``, ``~``), all whitespace, a leading ``+`` and
    trailing periods; maps ``\\dfrac`` / ``\\tfrac`` -> ``\\frac``, ``\\frac12`` -> ``\\frac{1}{2}``, unicode
    minus signs -> ``-``, ``\\text{x}`` (and ``\\mathrm``, ``\\textbf``, ...) -> ``x``, ``{,}`` -> ``,`` and
    ``1,234,567`` -> ``1234567`` (only when the whole answer is such a number); optionally drops degree
    (``^\\circ``, ``°``) and percent (``\\%``, ``%``) markers.

    Whitespace between digits is merged (``1 000`` -> ``1000``, ``4 2`` -> ``42``), with two exceptions:
    ``1 1/2`` keeps its space (it is not ``11/2`` and not read as a number), and ``1, 234`` (space next to
    the comma) is a list, not ``1234``.
    """
    s = answer.strip().replace("\\$", "")  # escaped dollar = currency sign, not a math delimiter
    for _ in range(4):  # nested delimiters such as "$\(5\)$"; bounded, each pass shrinks or stops
        before = s
        if len(s) >= 2 and s[0] == "$" and s[-1] == "$":
            s = s.strip("$").strip()
        if s.startswith(("\\(", "\\[")) and s.endswith(("\\)", "\\]")):
            s = s[2:-2].strip()
        if s == before:
            break
    for minus in _UNICODE_MINUS:
        s = s.replace(minus, "-")
    s = _LEFT_RIGHT_RE.sub("", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\displaystyle", "")
    s = s.replace("\\!", "")
    s = _THIN_RE.sub(" ", s)
    s = s.replace("{,}", ",")
    for _ in range(len(s)):  # strip text wrappers innermost-first until stable
        new = _TEXT_CMD_RE.sub(r"\1", s)
        if new == s:
            break
        s = new
    if strip_degrees:
        for marker in _DEGREE_MARKERS:
            s = s.replace(marker, "")
    if strip_percent:
        s = s.replace("\\%", "").replace("%", "")
    s = s.replace("$", "")
    compact = s.strip()
    s = _WS_RE.sub("", compact)
    mixed = _MIXED_RE.fullmatch(compact)
    if mixed is not None:
        s = f"{mixed.group(1)} {mixed.group(2)}/{mixed.group(3)}"
    s = _FRAC_SHORT_RE.sub(r"\\frac{\1}{\2}", s)
    if s.startswith("+"):
        s = s[1:]
    s = s.rstrip(".")
    if _THOUSANDS_RE.fullmatch(s):
        # 修正：只有逗號旁沒有空白的 "1,234" 才是千分位；"1, 234" 是兩個數字，保留成清單。
        spaced = re.search(r",\s|\s,", compact) is not None
        s = s.replace(",", ", " if spaced else "")
    return s


def _parse_decimal(token: str, max_digits: int, max_exponent: int) -> Fraction | None:
    m = _DECIMAL_RE.fullmatch(token)
    if m is None:
        return None
    sign, int_part, frac_part, exp = m.group(1), m.group(2), m.group(3) or "", m.group(4)
    if not int_part and not frac_part:
        return None
    if len(int_part) + len(frac_part) > max_digits:
        return None
    exponent = int(exp) if exp is not None else 0
    if abs(exponent) > max_exponent:
        return None
    value = Fraction(int(int_part + frac_part or "0"), 10 ** len(frac_part))
    value *= Fraction(10) ** exponent
    return -value if sign == "-" else value


def parse_number(s: str, *, max_digits: int = 1000, max_exponent: int = 400) -> Fraction | None:
    """Exact rational value of a normalised answer, or ``None`` if it is not a plain number.

    Accepts ``[-+]digits[.digits][e[-+]k]``, ``a/b``, ``\\frac{a}{b}``, a leading ``-`` before ``\\frac``
    and ``m\\times10^{k}`` / ``m\\cdot10^{k}``. Numbers with more than ``max_digits`` digits or ``|k| >
    max_exponent`` return ``None`` (they are then compared as strings), which bounds time and memory and
    stays below Python's 4300-digit int/str conversion limit.
    """
    if not s or len(s) > 4 * max_digits + 64:
        return None
    negative = False
    body = s
    if body.startswith("-") and (body.startswith("-\\frac") or "/" in body or "^" in body):
        negative, body = True, body[1:]
    value: Fraction | None = None
    frac_match = _FRAC_RE.fullmatch(body)
    if frac_match is not None:
        num = _parse_decimal(frac_match.group(1), max_digits, max_exponent)
        den = _parse_decimal(frac_match.group(2), max_digits, max_exponent)
        value = num / den if num is not None and den is not None and den != 0 else None
    elif body.count("/") == 1:
        a, b = body.split("/")
        num = _parse_decimal(a, max_digits, max_exponent)
        den = _parse_decimal(b, max_digits, max_exponent)
        value = num / den if num is not None and den is not None and den != 0 else None
    else:
        for marker in _TIMES_TEN:
            if marker in body:
                mantissa, _, exp = body.partition(marker)
                if exp.startswith("{") and exp.endswith("}"):
                    exp = exp[1:-1]
                base = _parse_decimal(mantissa, max_digits, max_exponent)
                if base is None or not re.fullmatch(r"[-+]?[0-9]{1,9}", exp) or abs(int(exp)) > max_exponent:
                    return None
                value = base * Fraction(10) ** int(exp)
                break
        else:
            value = _parse_decimal(body, max_digits, max_exponent)
    if value is None:
        return None
    return -value if negative else value


def _match_brace(text: str, open_idx: int) -> int:
    """Index of the ``}`` closing the ``{`` at ``open_idx`` (``\\x`` escapes skipped), or -1."""
    depth = 0
    k = open_idx
    n = len(text)
    while k < n:
        c = text[k]
        if c == "\\":
            k += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return k
        k += 1
    return -1


def _find_boxes(text: str) -> list[tuple[str, int]]:
    """All top-level ``\\boxed{...}`` contents with the index just past each box (linear scan)."""
    boxes: list[tuple[str, int]] = []
    pos = 0
    while True:
        m = _BOX_RE.search(text, pos)
        if m is None:
            return boxes
        k = m.end()
        while k < len(text) and text[k] in " \t":
            k += 1
        if k >= len(text) or text[k] != "{":
            pos = m.end()  # "\boxed" not followed by "{" is not a box
            continue
        close = _match_brace(text, k)
        if close < 0:
            raise _FormatError("unbalanced_braces")
        boxes.append((text[k + 1 : close], close + 1))
        pos = close + 1


def _unwrap_box(content: str, max_depth: int = 16) -> str:
    """``\\boxed{\\boxed{5}}`` -> ``5`` (content is already length-bounded)."""
    for _ in range(max_depth):
        stripped = content.strip()
        m = _BOX_RE.match(stripped)
        if m is None:
            return stripped
        k = m.end()
        while k < len(stripped) and stripped[k] in " \t":
            k += 1
        if k >= len(stripped) or stripped[k] != "{" or _match_brace(stripped, k) != len(stripped) - 1:
            return stripped
        content = stripped[k + 1 : -1]
    raise _FormatError("nested_boxes_too_deep")


def _find_closing(text: str, start: int, close: str, stop: int) -> int:
    """Index of ``close`` in ``text[start:stop]`` that is not preceded by a backslash escape, or -1."""
    k = start
    while k < stop:
        if text.startswith(close, k, stop):
            return k
        k += 2 if text[k] == "\\" else 1  # skip escapes such as "\\$"
    return -1


def _is_word(token: str) -> bool:
    return _WORD_RE.fullmatch(token.strip(_WORD_STRIP)) is not None


def _hash_markers(text: str) -> list[tuple[int, str]]:
    """``(end of the marker, kind)`` per ``####``; kind: ``"word"`` / ``"label"`` title, or ``""`` (an answer)."""
    content_end = len(text.rstrip())
    markers = []
    for m in _HASHES_RE.finditer(text):
        line_end = text.find("\n", m.end())
        line_end = len(text) if line_end < 0 else line_end
        window = min(line_end, m.end() + 256)  # bounded, so that many markers stay linear
        tokens = (t for t in _TOKEN_RE.finditer(text, m.end(), window) if t.group().strip("*"))
        first = next(tokens, None)
        core = "" if first is None else first.group().strip("*")
        kind = ""
        title = core.strip(_WORD_STRIP)
        if first is not None and _TITLE_WORD_RE.fullmatch(title):
            kind = (
                "word" if first.end() < content_end or ":" in title else ""
            )  # "#### Paris" at the end: answer
        elif _TITLE_LABEL_RE.fullmatch(core) and next(tokens, None) is not None:
            kind = "label"
        markers.append((m.end(), kind))
    return markers


def _answer_marker(markers: list[tuple[int, str]], later: _Found | None) -> int | None:
    """End of the ``####`` that holds the answer, or ``None`` if all are headings and ``later`` is the answer."""
    # 修正：Markdown 標題 "#### Step 1" 不是 GSM8K 的答案標記，不可蓋過後面的 "Answer: 5"；
    # 但 "#### 18. That is the total." 仍是答案，不可被更早的 "the answer is 17" 取代。
    title_follows = False
    for end, kind in reversed(markers):
        answered_below = later is not None and later.explicit and later.start >= end
        if not kind or (kind == "label" and not answered_below and not title_follows):
            return end
        title_follows = True
    last_end = markers[-1][0]  # a word title, or a label with an answer below it
    if later is not None and (later.numeric or (later.explicit and later.start >= last_end)):
        return None
    return last_end


def _hash_answer(text: str, start: int, max_chars: int) -> tuple[str, int]:
    """:func:`_line_answer` after a ``####`` marker, keeping every candidate of a hedged answer."""
    raw, end = _line_answer(text, start, max_chars)
    return _keep_candidates(text, start, raw, end, max_chars)


def _phrase_answer(text: str, start: int, max_chars: int) -> tuple[str, int]:
    """:func:`_line_answer` plus the ``answer_phrase`` rules (module docstring, step 3)."""
    line_end = text.find("\n", start)
    line_end = len(text) if line_end < 0 else line_end
    # 修正：跳過開頭的副詞（後面還有內容時），避免抽成 "clearly12"。
    for tok in _TOKEN_RE.finditer(text, start, line_end):
        core = tok.group().strip("*")
        if core and core.rstrip(",:").lower() not in _LEAD_ADVERBS:
            start = tok.start()
            break
    raw, end = _line_answer(text, start, max_chars)
    return _keep_candidates(text, start, raw, end, max_chars)


def _keep_candidates(text: str, start: int, raw: str, end: int, max_chars: int) -> tuple[str, int]:
    """Extend the answer span ``raw`` (ending at ``end``) by further candidates of the same line."""
    if not raw or len(raw) > max_chars:
        return raw, end
    line_end = text.find("\n", start)
    line_end = len(text) if line_end < 0 else line_end
    # 修正：「12 or 13」「12, 13」有多個候選，整段一起保留，不可只取第一個來給分。
    parts, span_end = [raw], end
    while True:
        nxt = _next_candidate(text, span_end, line_end)
        if nxt is None or span_end - start > max_chars:
            break
        sep, cand, span_end = nxt
        parts += [sep, cand]
    if len(parts) == 1:
        return raw, end
    values = {parse_number(normalize_answer(c)) for c in parts[::2]}
    if len(values) == 1 and None not in values:
        return raw, end
    return " ".join(parts), span_end


def _next_candidate(text: str, end: int, stop: int) -> tuple[str, str, int] | None:
    """``(separator, candidate, end)`` of a further answer candidate right after an answer span, or ``None``."""
    if text[end - 1 : end] in (".", "?", "!", ";", ":"):
        return None  # 句子已結束，後面是另一句
    comma = text[end - 1 : end] == "," or text[end - 3 : end] == ",**"
    sep = "," if comma else ""
    it = _TOKEN_RE.finditer(text, end, min(stop, end + 256))  # 有界掃描，維持線性時間
    for m in it:
        core = m.group().strip("*")
        word = core.strip("()").rstrip(",").lower()
        if not core:
            continue
        if core == "," and not sep:
            sep = ","
        elif word in _HEDGE_SEPARATORS:
            sep = word
        elif sep and word in _HEDGE_FILLERS:
            continue
        else:
            break
    else:
        return None
    if not sep:
        return None
    cand = core.strip("()")
    bare = cand.rstrip(_STOP_PUNCT).rstrip(")")
    cand_end = m.end()
    for open_, close in _DELIMS:
        if text.startswith(open_, m.start(), stop):
            k = _find_closing(text, m.start() + len(open_), close, stop)
            if k >= 0:
                bare, cand_end = text[m.start() : k + len(close)], k + len(close)
                break
    else:
        if _CANDIDATE_RE.fullmatch(bare) is None:
            return None  # "5, as shown above" / "5, 2+3=5": commentary, not a second candidate
    if cand.endswith((",", ".", ";", ":", "?")):
        return sep, bare, cand_end
    following = _TOKEN_RE.search(text, cand_end, stop)
    follower = "" if following is None else following.group()
    if sep == "," and follower in _OPERATORS:
        return None  # "7, 3 + 4 = 7": a calculation, not a second candidate
    word = follower.strip("*.,;:?!()").lower()
    if word in _COPULAS or (sep == "," and _is_word(word) and word not in ("or", "and")):
        return None  # "5, 6 is wrong" / "5, 2 more than 3": a new clause about another number
    return sep, bare, cand_end


def _line_answer(text: str, start: int, max_chars: int) -> tuple[str, int]:
    """Bounded answer span on the line starting at ``start``: ``(raw_answer, end_index_in_text)``.

    See the module docstring (step 3) for the rule. Linear in the line length; stops once the span
    exceeds ``max_chars`` (the caller then reports ``answer_too_long``).
    """
    line_end = text.find("\n", start)
    line_end = len(text) if line_end < 0 else line_end
    pos = _LEAD_RE.match(text, start, line_end).end()  # type: ignore[union-attr]  # always matches
    for open_, close in _DELIMS:
        if text.startswith(open_, pos, line_end):
            k = _find_closing(text, pos + len(open_), close, line_end)
            # "$18, since $20": a "$" followed by a digit opens an amount, it does not close math
            currency = close == "$" and k >= 0 and text[k + 1 : k + 2].isdigit()
            if k >= 0 and not currency:
                end = k + len(close)
                return text[pos:end], end
            break  # unclosed "$18" or "$18 ... $20": currency signs, scan tokens instead
    end = pos
    depth = 0
    taken = 0
    for m in _TOKEN_RE.finditer(text, pos, line_end):
        token = m.group()
        core = token.strip("*")
        if not core:  # stray markdown emphasis
            if taken:
                end = m.end()
            continue
        if taken and depth == 0 and _is_word(core):
            break
        taken += 1
        depth = max(0, depth + sum(core.count(c) for c in "([{") - sum(core.count(c) for c in ")]}"))
        end = m.end()
        if end - pos > max_chars or (depth == 0 and core[-1] in _STOP_PUNCT):
            break
    return _clean_line_answer(text[pos:end]), end


def _clean_line_answer(raw: str) -> str:
    """Drop markdown bold markers and sentence punctuation around a line answer."""
    raw = raw.replace("**", "").strip().strip("*").strip()
    return raw.rstrip(_STOP_PUNCT).rstrip()


class MathVerifier(BaseVerifier):
    """Final-answer math verifier; see the module docstring for the exact pipeline.

    All constructor arguments are plain JSON-able values so the verifier can be built from a config via
    ``VERIFIERS.build("math", **kwargs)``.
    """

    name = "math"

    def __init__(
        self,
        *,
        extractors: Sequence[str] = EXTRACTORS,
        strict_boxed: bool = False,
        strict_trailing: bool = False,
        terminators: Sequence[str] = DEFAULT_TERMINATORS,
        grade_truncated: bool = False,
        terminator_overrides_truncated: bool = False,
        strip_percent: bool = True,
        strip_degrees: bool = True,
        max_completion_chars: int = 32768,
        max_answer_chars: int = 512,
        max_number_digits: int = 1000,
        max_exponent: int = 400,
        rewards: RewardScheme | None = None,
    ) -> None:
        super().__init__(rewards)
        unknown = [e for e in extractors if e not in EXTRACTORS]
        if unknown or not extractors:
            raise ValueError(f"extractors must be a non-empty subset of {EXTRACTORS}, got {list(extractors)}")
        if strict_boxed and "boxed" not in extractors:
            raise ValueError("strict_boxed=True requires the 'boxed' extractor")
        if any(not t for t in terminators):
            raise ValueError("terminators must be non-empty strings")
        if min(max_completion_chars, max_answer_chars, max_number_digits) <= 0 or max_exponent < 0:
            raise ValueError("size limits must be positive")
        if max_number_digits > 4000:
            raise ValueError("max_number_digits must stay below Python's 4300-digit int conversion limit")
        self.extractors = tuple(extractors)
        self.strict_boxed = strict_boxed
        self.strict_trailing = strict_trailing
        self.terminators = tuple(terminators)
        self.grade_truncated = grade_truncated
        self.terminator_overrides_truncated = terminator_overrides_truncated
        self.strip_percent = strip_percent
        self.strip_degrees = strip_degrees
        self.max_completion_chars = max_completion_chars
        self.max_answer_chars = max_answer_chars
        self.max_number_digits = max_number_digits
        self.max_exponent = max_exponent

    def __repr__(self) -> str:
        return (
            f"MathVerifier(extractors={self.extractors}, strict_boxed={self.strict_boxed}, "
            f"strict_trailing={self.strict_trailing}, grade_truncated={self.grade_truncated})"
        )

    # ------------------------------------------------------------------ helpers
    def normalize(self, answer: str) -> str:
        return normalize_answer(answer, strip_percent=self.strip_percent, strip_degrees=self.strip_degrees)

    def canonical(self, normalized: str) -> Fraction | str:
        value = parse_number(normalized, max_digits=self.max_number_digits, max_exponent=self.max_exponent)
        return normalized if value is None else value

    def equivalent(self, answer: str, reference: str) -> bool:
        """Equivalence of two already-normalised answers (exact rational, else exact string)."""
        a, b = self.canonical(answer), self.canonical(reference)
        if isinstance(a, Fraction) and isinstance(b, Fraction):
            return a == b
        return answer == reference

    def strip_terminators(self, text: str) -> tuple[str, bool]:
        """Cut ``text`` at the first terminator; returns ``(text, terminated)``."""
        slack = max((len(t) for t in self.terminators), default=0)
        head = text[: self.max_completion_chars + slack]
        cut = -1
        for term in self.terminators:
            idx = head.find(term)
            if idx >= 0 and (cut < 0 or idx < cut):
                cut = idx
        return (text[:cut], True) if cut >= 0 else (text, False)

    def reference_answer(self, reference: Any) -> str:
        """Normalised reference. A raw GSM8K solution (``... #### 72``) or a ``\\boxed{}`` solution is reduced
        to its final answer; ints / floats / Fractions are stringified."""
        if reference is None or isinstance(reference, bool):
            raise ValueError(f"invalid reference {reference!r}")
        ref = reference if isinstance(reference, str) else str(reference)
        if len(ref) > self.max_completion_chars:
            raise ValueError("reference longer than max_completion_chars")
        boxes = _find_boxes(ref)
        if boxes:
            ref = _unwrap_box(boxes[-1][0])
        elif (markers := _hash_markers(ref)) and (start := _answer_marker(markers, None)) is not None:
            ref = _hash_answer(ref, start, self.max_answer_chars)[0]
        if len(ref) > self.max_answer_chars:
            raise ValueError("reference answer longer than max_answer_chars")
        normalized = self.normalize(ref)
        if not normalized:
            raise ValueError("empty reference answer")
        return normalized

    def _extract(self, text: str, extractors: Sequence[str]) -> _Found | None:
        """Answer of the first extractor that finds one, or ``None``; raises ``_FormatError``."""
        for i, extractor in enumerate(extractors):
            if extractor == "boxed":
                boxes = _find_boxes(text)
                if not boxes:
                    if self.strict_boxed:
                        raise _FormatError("no_box")
                    continue
                if self.strict_boxed:
                    keys = set()
                    for content, _ in boxes:
                        answer = self._checked_answer(_unwrap_box(self._bounded(content)))
                        keys.add(self.canonical(answer))
                    if len(keys) > 1:
                        raise _FormatError("conflicting_boxes")
                content, end = boxes[-1]
                return _Found(_unwrap_box(self._bounded(content)), end - len(content), end, "boxed")
            if extractor == "gsm8k":
                markers = _hash_markers(text)
                if not markers:
                    continue
                later = None
                if any(kind for _, kind in markers):
                    try:
                        later = self._extract(text, extractors[i + 1 :])
                    except _FormatError:  # e.g. no box: no evidence that a "####" is a heading
                        later = None
                start = _answer_marker(markers, later)
                if start is None:
                    return later
                answer, end = _hash_answer(text, start, self.max_answer_chars)
                return _Found(answer, start, end, "gsm8k")
            if extractor == "answer_phrase":
                last = None
                for last in _ANSWER_PHRASE_RE.finditer(text):  # noqa: B007 - we want the last match
                    pass
                if last is not None:
                    answer, end = _phrase_answer(text, last.end(), self.max_answer_chars)
                    explicit = bool(answer) and (
                        last.group().endswith(":") or _NUMERIC_RE.search(answer) is not None
                    )
                    return _Found(answer, last.start(), end, "answer_phrase", explicit)
        return None

    def _bounded(self, raw: str) -> str:
        if len(raw) > self.max_answer_chars:
            raise _FormatError("answer_too_long")
        return raw

    def _checked_answer(self, raw: str) -> str:
        answer = self.normalize(self._bounded(raw))
        if not answer:
            raise _FormatError("empty_answer")
        return answer

    # ------------------------------------------------------------------ verify
    def _verify(
        self, completion: str | None, reference: Any, *, truncated: bool = False, **meta: Any
    ) -> tuple[Status, str | None, str | None, dict[str, Any]]:
        try:
            ref = self.reference_answer(reference)
        except (ValueError, _FormatError) as exc:
            return "error", None, None, {"reason": "bad_reference", "message": str(exc)}
        text, terminated = self.strip_terminators(completion or "")
        cut = bool(truncated) and not (terminated and self.terminator_overrides_truncated)
        details: dict[str, Any] = {"terminated": terminated, "truncated": cut}
        if cut and not self.grade_truncated:
            return "truncated", None, ref, {**details, "reason": "cut_by_length"}
        if len(text) > self.max_completion_chars:
            return "format_error", None, ref, {**details, "reason": "completion_too_long"}
        if not text.strip():
            return "no_answer", None, ref, {**details, "reason": "empty_completion"}
        try:
            found = self._extract(text, self.extractors)
            if found is None:
                return "no_answer", None, ref, {**details, "reason": "no_answer_found"}
            details["extractor"] = found.extractor
            if self.strict_trailing and not _ALLOWED_TRAILING_RE.fullmatch(text, found.end):
                raise _FormatError("trailing_text")
            answer = self._checked_answer(found.raw)
        except _FormatError as exc:
            return "format_error", None, ref, {**details, "reason": exc.reason}
        status: Status = "correct" if self.equivalent(answer, ref) else "incorrect"
        return status, answer, ref, details


VERIFIERS.register("math")(MathVerifier)
