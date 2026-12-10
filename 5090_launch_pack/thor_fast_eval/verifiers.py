"""Auditable verifiers and exact pure-stdlib statistics for THOR Fast Eval.

Verifiers (linear-time scanning / bounded regexes, zero `eval`, zero ReDoS):
  - `boxed_math` / `exact_numeric` (handles \\boxed{...}, #### ..., Answer: ..., fractions, decimals, THOR labels)
  - `multiple_choice` (strict A/B/C/D extractor)
  - `exact_str` (whitespace-normalized exact match)
  - `auto` (infers verifier from item metadata & gold format)

Statistics (pure stdlib `math`):
  - Exact unbiased Pass@K: `1 - comb(n - c, k) / comb(n, k)`
  - Wilson 95% confidence interval
  - Per-domain / category breakdown
  - Exact two-sided paired McNemar binomial test (`compare_runs`)
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
import re
from typing import Any


WILSON_Z_95: float = 1.959963984540054
MAX_SCAN_CHARS: int = 32_768

_UNICODE_MINUS = ("\u2212", "\ufe63", "\uff0d")
_LEFT_RIGHT_RE = re.compile(r"\\(?:left|right)(?:\.|(?![A-Za-z]))")
_THIN_RE = re.compile(r"\\[,;:! ]|~")
_TEXT_CMD_RE = re.compile(
    r"\\(?:text|textbf|textrm|textit|mathrm|mathbf|mbox|operatorname)\s*\{([^{}]*)\}"
)
_FRAC_SHORT_RE = re.compile(r"\\frac([0-9])([0-9])")
_FRAC_RE = re.compile(r"\\frac\{([^{}]*)\}\{([^{}]*)\}")
_THOUSANDS_RE = re.compile(r"^[-+]?[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?$")
_MIXED_FRAC_RE = re.compile(r"^([-+]?[0-9]+)\s+([0-9]+)\s*/\s*([0-9]+)$")
_SIMPLE_FRAC_RE = re.compile(r"^([-+]?[0-9]+(?:\.[0-9]+)?)\s*/\s*([-+]?[0-9]+(?:\.[0-9]+)?)$")
_DECIMAL_RE = re.compile(r"^([-+]?)(?:([0-9]+)(?:\.([0-9]*))?|\.([0-9]+))(?:[eE]([-+]?[0-9]{1,6}))?$")
_WS_RE = re.compile(r"\s+")
_DEGREE_MARKERS = ("^{\\circ}", "^\\circ", "\\degree", "°")

_BOX_MARKER_RE = re.compile(r"\\(?:boxed|fbox)\s*\{")
_EXPLICIT_STRUCTURED_ANSWER_RE = re.compile(
    r"(?:final\s+answer(?:\s+is)?|the\s+answer(?:\s+is)?|answer(?:\s+is)?)\s*(?:\*\*)?\s*[:=]\s*"
    r"|final\s+answer\s+is\s*(?:\*\*)?\s+",
    re.IGNORECASE,
)
_PROSE_ANSWER_IS_RE = re.compile(
    r"(?:the\s+answer|answer)\s+is\s*(?:\*\*)?\s+",
    re.IGNORECASE,
)
_FALLBACK_RESULT_RE = re.compile(
    r"result\s*(?:\*\*)?\s*[:=]\s*",
    re.IGNORECASE,
)
_NUMBER_FALLBACK_RE = re.compile(
    r"[-+]?\\[dt]?frac\{[-+]?[0-9.]+\}\{[-+]?[0-9.]+\}"
    r"|[-+]?[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?"
    r"|[-+]?[0-9]+/[0-9]+"
    r"|[-+]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][-+]?[0-9]{1,4})?"
)
_GSM8K_LINE_RE = re.compile(r"(?m)^[ \t]*####[ \t]*([^\n]+)")
_LABEL_RE = re.compile(r"result\s*=\s*([-+]?[0-9]+)", re.IGNORECASE | re.ASCII)
_LIST_INT_RE = re.compile(r"\[\s*([-+]?[0-9]+)\s*,\s*([-+]?[0-9]+)\s*\]", re.ASCII)


@dataclass(frozen=True)
class VerificationResult:
    """Result of grading one completion against a gold reference."""

    correct: bool
    verifier: str
    extracted: str | None
    normalized_pred: str | None
    normalized_gold: str
    status: str  # "correct" | "incorrect" | "no_answer"


# ------------------------------------------------------------------ Normalization & Parsing
def _strip_outer_math_delimiters(s: str) -> str:
    s = s.strip()
    for _ in range(4):
        before = s
        if len(s) >= 2 and s[0] == "$" and s[-1] == "$":
            s = s.strip("$").strip()
        if s.startswith(("\\(", "\\[")) and s.endswith(("\\)", "\\]")):
            s = s[2:-2].strip()
        if s == before:
            break
    return s


def normalize_math_text(
    text: str,
    *,
    strip_percent: bool = True,
    strip_degrees: bool = True,
) -> str:
    """Canonicalize a math/numeric answer string deterministically in linear time."""
    s = text.strip().replace("\\$", "")
    s = _strip_outer_math_delimiters(s)
    for minus in _UNICODE_MINUS:
        s = s.replace(minus, "-")
    s = _LEFT_RIGHT_RE.sub("", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\displaystyle", "")
    s = _THIN_RE.sub(" ", s)
    s = s.replace("{,}", ",")
    for _ in range(8):
        new_s = _TEXT_CMD_RE.sub(r"\1", s)
        if new_s == s:
            break
        s = new_s
    if strip_degrees:
        for marker in _DEGREE_MARKERS:
            s = s.replace(marker, "")
    if strip_percent:
        s = s.replace("\\%", "").replace("%", "")
    s = s.replace("$", "").strip()
    s = s.rstrip(".")
    # Preserve mixed fraction "1 1/2" before removing internal whitespace.
    mixed = _MIXED_FRAC_RE.fullmatch(s)
    if mixed is not None:
        return f"{mixed.group(1)} {mixed.group(2)}/{mixed.group(3)}"
    s = _WS_RE.sub("", s)
    s = _FRAC_SHORT_RE.sub(r"\\frac{\1}{\2}", s)
    if s.startswith("+") and len(s) > 1:
        s = s[1:]
    if _THOUSANDS_RE.fullmatch(s):
        s = s.replace(",", "")
    return s


def parse_exact_number(text: str) -> Fraction | None:
    """Parse an integer, decimal, scientific notation, fraction, or \\frac{a}{b} into Fraction."""
    s = normalize_math_text(text)
    if not s or len(s) > 128:
        return None

    # Mixed fraction: "1 1/2" or "-2 3/4"
    mixed = _MIXED_FRAC_RE.fullmatch(s)
    if mixed is not None:
        whole = int(mixed.group(1))
        num = int(mixed.group(2))
        den = int(mixed.group(3))
        if den == 0:
            return None
        frac = Fraction(num, den)
        return Fraction(whole) - frac if mixed.group(1).startswith("-") else Fraction(whole) + frac

    # LaTeX \frac{a}{b} (handles optional leading minus sign)
    neg = False
    body = s
    if body.startswith("-"):
        neg = True
        body = body[1:]
    frac_m = _FRAC_RE.fullmatch(body)
    if frac_m is not None:
        a = parse_exact_number(frac_m.group(1))
        b = parse_exact_number(frac_m.group(2))
        if a is not None and b is not None and b != 0:
            val = a / b
            return -val if neg else val
        return None

    # Plain a/b
    plain_frac = _SIMPLE_FRAC_RE.fullmatch(s)
    if plain_frac is not None:
        a = parse_exact_number(plain_frac.group(1))
        b = parse_exact_number(plain_frac.group(2))
        if a is not None and b is not None and b != 0:
            return a / b
        return None

    # Integer / decimal / bounded scientific notation
    dec = _DECIMAL_RE.fullmatch(s)
    if dec is not None:
        sign, int_part, frac_part, lead_frac, exp_str = dec.groups()
        if exp_str is not None:
            exp = int(exp_str)
            if abs(exp) > 30:
                return None
        else:
            exp = 0
        digits_int = int_part or "0"
        digits_frac = (frac_part or "") if int_part is not None else (lead_frac or "")
        if len(digits_int) + len(digits_frac) > 64:
            return None
        raw_int = int(digits_int + digits_frac) if (digits_int or digits_frac) else 0
        if sign == "-":
            raw_int = -raw_int
        scale = exp - len(digits_frac)
        if scale >= 0:
            return Fraction(raw_int * (10**scale), 1)
        return Fraction(raw_int, 10 ** (-scale))

    return None


# ------------------------------------------------------------------ Answer Extraction
def extract_last_boxed(text: str) -> str | None:
    """Extract content of the last balanced \\boxed{...} or \\fbox{...}."""
    clipped = text[-MAX_SCAN_CHARS:] if len(text) > MAX_SCAN_CHARS else text
    matches = list(_BOX_MARKER_RE.finditer(clipped))
    if not matches:
        return None
    for m in reversed(matches):
        start = m.end()
        depth = 1
        i = start
        n = len(clipped)
        while i < n and depth > 0:
            ch = clipped[i]
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    inner = clipped[start:i].strip()
                    if inner:
                        return inner
                    break
            i += 1
    return None


def _trim_line_answer(raw_line: str) -> str | None:
    """Extract the leading answer token/expression from a line after #### or Answer:."""
    s = raw_line.strip()
    while s.startswith("*"):
        s = s[1:].strip()
    if not s:
        return None
    # Check if line starts with a boxed expression
    if s.startswith(("\\boxed{", "\\fbox{")):
        boxed = extract_last_boxed(s)
        if boxed is not None:
            return boxed
    # Check if line starts with $...$ or \(...\) or \[...\]
    for open_d, close_d in (("$$", "$$"), ("$", "$"), ("\\(", "\\)"), ("\\[", "\\]")):
        if s.startswith(open_d):
            end = s.find(close_d, len(open_d))
            if end != -1:
                inner = s[len(open_d) : end].strip()
                if inner:
                    return inner
    # If it looks like a list [a, b], keep it intact
    list_m = _LIST_INT_RE.match(s)
    if list_m:
        return f"[{list_m.group(1)}, {list_m.group(2)}]"
    # Otherwise collect tokens until sentence punctuation or trailing explanation word
    tokens = s.split()
    if not tokens:
        return None
    collected: list[str] = []
    for idx, tok in enumerate(tokens):
        clean_tok = tok.strip("*")
        if not clean_tok:
            continue
        if idx > 0 and re.fullmatch(r"[A-Za-z]{2,}[.,;:!?]*", clean_tok):
            break
        ends_sentence = clean_tok.endswith((".", ",", ";", ":", "?")) and not re.fullmatch(
            r"[-+]?[0-9]+(?:\.[0-9]+)?", clean_tok
        )
        cleaned = clean_tok.rstrip(".,;:?*")
        if cleaned:
            collected.append(cleaned)
        if ends_sentence:
            break
        if len(collected) >= 6:
            break
    if not collected:
        return None
    return " ".join(collected)


def extract_gsm8k_answer(text: str) -> str | None:
    """Extract the answer span following the last valid `####` answer marker (ignoring Markdown headings)."""
    clipped = text[-MAX_SCAN_CHARS:] if len(text) > MAX_SCAN_CHARS else text
    # Prefer line-anchored #### markers; skip Markdown headings like "#### Step 3: Add them" or "#### Final Answer".
    line_matches = list(_GSM8K_LINE_RE.finditer(clipped))
    for m in reversed(line_matches):
        raw_line = m.group(1).strip()
        if not raw_line:
            continue
        candidate = _trim_line_answer(raw_line)
        if candidate is None:
            continue
        # Reject obvious Markdown headings (multi-word prose or heading words without a numeric/option value)
        if (
            parse_exact_number(candidate) is not None
            or _LIST_INT_RE.fullmatch(candidate) is not None
            or _LABEL_RE.fullmatch(candidate) is not None
            or re.fullmatch(r"[\(\[]?[A-Ja-j][\)\]\.]?", candidate) is not None
            or raw_line.startswith(("$", "\\(", "\\[", "\\boxed", "\\fbox", "-", "+", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"))
        ):
            return candidate
    # Fallback for inline "#### 42" when not preceded by newline
    idx = clipped.rfind("####")
    if idx == -1:
        return None
    after = clipped[idx + 4 :]
    first_line = after.splitlines()[0] if after.splitlines() else after
    candidate = _trim_line_answer(first_line)
    if candidate is not None and (
        parse_exact_number(candidate) is not None
        or _LIST_INT_RE.fullmatch(candidate) is not None
        or _LABEL_RE.fullmatch(candidate) is not None
        or re.fullmatch(r"[\(\[]?[A-Ja-j][\)\]\.]?", candidate) is not None
    ):
        return candidate
    return None


def _is_plausible_math_candidate(candidate: str, raw_line: str) -> bool:
    """Return True if an extracted answer span looks like a math/value answer rather than prose."""
    if not candidate:
        return False
    if (
        parse_exact_number(candidate) is not None
        or _LIST_INT_RE.fullmatch(candidate) is not None
        or _LABEL_RE.fullmatch(candidate) is not None
        or re.fullmatch(r"(?:true|false|yes|no|[\(\[]?[A-Ja-j][\)\]\.]?)", candidate, re.IGNORECASE) is not None
    ):
        return True
    stripped_line = raw_line.lstrip("* \t")
    if stripped_line.startswith(("$", "\\(", "\\[", "\\boxed", "\\fbox")):
        return True
    if any(ch.isdigit() for ch in candidate) or "\\" in candidate or "/" in candidate or "^" in candidate:
        return True
    return False


def extract_answer_phrase(text: str) -> str | None:
    """Extract answer after the last explicit answer marker with structured-over-prose precedence.

    Structured markers (`Answer:`, `Final Answer:`, `Final answer is ...`) take precedence over
    informal trailing prose (`the answer is ...`), which in turn takes precedence over `result:`.
    Within each tier, matches are scanned in reverse preferring plausible math/value candidates so
    a trailing prose phrase like `"the answer is positive"` never overwrites `"Answer: 42"`.
    """
    clipped = text[-MAX_SCAN_CHARS:] if len(text) > MAX_SCAN_CHARS else text
    tiers = (_EXPLICIT_STRUCTURED_ANSWER_RE, _PROSE_ANSWER_IS_RE, _FALLBACK_RESULT_RE)
    first_fallback: str | None = None
    for pattern in tiers:
        matches = list(pattern.finditer(clipped))
        if not matches:
            continue
        tier_fallback: str | None = None
        for m in reversed(matches):
            after = clipped[m.end() :]
            first_line = after.splitlines()[0] if after.splitlines() else after
            candidate = _trim_line_answer(first_line)
            if candidate is None:
                continue
            if tier_fallback is None:
                tier_fallback = candidate
            if _is_plausible_math_candidate(candidate, first_line):
                return candidate
        if first_fallback is None and tier_fallback is not None:
            first_fallback = tier_fallback
    return first_fallback


def extract_math_answer(text: str, *, allow_fallback_number: bool = True) -> str | None:
    """Extract math/numeric answer in priority order: boxed -> #### -> Answer: -> last number."""
    if not text or not text.strip():
        return None
    boxed = extract_last_boxed(text)
    if boxed is not None:
        return boxed
    gsm = extract_gsm8k_answer(text)
    if gsm is not None:
        return gsm
    phrase = extract_answer_phrase(text)
    if phrase is not None:
        return phrase
    if allow_fallback_number:
        clipped = text[-MAX_SCAN_CHARS:] if len(text) > MAX_SCAN_CHARS else text
        nums = _NUMBER_FALLBACK_RE.findall(clipped)
        if nums:
            return nums[-1]
    stripped = text.strip()
    if len(stripped) <= 64 and "\n" not in stripped:
        return stripped
    return None


def extract_multiple_choice(text: str, *, valid_letters: str = "ABCD") -> str | None:
    """Strict multiple-choice option letter extractor (default A/B/C/D)."""
    if not text or not text.strip():
        return None
    letters = "".join(sorted(set(valid_letters.upper())))
    clipped = text[-MAX_SCAN_CHARS:] if len(text) > MAX_SCAN_CHARS else text
    letter_cls = f"[{re.escape(letters)}]"

    # 1. \boxed{A} or \boxed{(A)}
    boxed = extract_last_boxed(clipped)
    if boxed is not None:
        b = normalize_math_text(boxed)
        m = re.fullmatch(rf"[\(\[]?({letter_cls})[\)\]\.:]?", b, re.IGNORECASE)
        if m:
            return m.group(1).upper()

    # 2. #### A
    gsm = extract_gsm8k_answer(clipped)
    if gsm is not None:
        m = re.fullmatch(rf"[\(\[]?({letter_cls})[\)\]\.:]?", gsm.strip(), re.IGNORECASE)
        if m:
            return m.group(1).upper()

    # 3. Standalone short response: "A", "(B)", "C.", "D)"
    stripped = clipped.strip()
    m = re.fullmatch(rf"[\(\[\*]*({letter_cls})[\)\]\.\*:]?", stripped, re.IGNORECASE)
    if m:
        return m.group(1).upper()

    # 4a. Explicit answer phrasing (takes priority over bare "option X" / "choice X" in explanations).
    # Accept both uppercase and lowercase option letters, while skipping bare lowercase English
    # 1-letter words ('a'/'i') followed by prose words (e.g. "The answer is a bit subtle").
    def _pick_last_mc_match(pattern: re.Pattern[str]) -> str | None:
        matches = list(pattern.finditer(clipped))
        for m in reversed(matches):
            ch = m.group("letter")
            open_delim = m.group("open") or ""
            after = clipped[m.end() :]
            if ch in ("a", "i") and not open_delim:
                if after and not re.match(r"^[ \t]*(?:[\)\]\.\*:,;!?\r\n]|$)", after):
                    continue
            return ch.upper()
        return None

    explicit_phrase_re = re.compile(
        rf"(?:final\s+answer(?:\s+is)?|the\s+answer(?:\s+is)?|correct\s+(?:answer|option|choice)\s+is"
        rf"|answer(?:\s+is)?)\s*(?:\*\*)?\s*[:=]?\s*(?:\*\*)?\s*(?P<open>[\(\[]?)(?P<letter>{letter_cls})(?![A-Za-z])",
        re.IGNORECASE,
    )
    picked = _pick_last_mc_match(explicit_phrase_re)
    if picked is not None:
        return picked

    # 4b. Secondary "option X" / "choice X" phrasing only if no explicit answer phrase appeared
    secondary_phrase_re = re.compile(
        rf"(?:option|choice)\s*(?:\*\*)?\s*[:=]?\s*(?:\*\*)?\s*(?P<open>[\(\[]?)(?P<letter>{letter_cls})(?![A-Za-z])",
        re.IGNORECASE,
    )
    picked = _pick_last_mc_match(secondary_phrase_re)
    if picked is not None:
        return picked

    # 5. Final non-empty line is just a standalone letter like "B" or "(B)." or "B. explanation"
    lines = [ln.strip() for ln in clipped.splitlines() if ln.strip()]
    if lines:
        last_line = lines[-1]
        m = re.fullmatch(rf"[\(\[\*]*({letter_cls})[\)\]\.\*:]?", last_line, re.IGNORECASE)
        if m:
            return m.group(1).upper()
        m_prefix = re.match(rf"^[\(\[]?({letter_cls})[\)\]\.]\s+", last_line, re.IGNORECASE)
        if m_prefix:
            return m_prefix.group(1).upper()

    return None


# ------------------------------------------------------------------ Verifier Dispatch
def _normalize_str(text: str, *, case_sensitive: bool = True) -> str:
    collapsed = " ".join(text.strip().split())
    return collapsed if case_sensitive else collapsed.casefold()


def infer_verifier(
    gold: str,
    *,
    verifier: str = "auto",
    answer_style: str | None = None,
    answer_type: str | None = None,
    choices: Sequence[Any] | None = None,
) -> str:
    """Resolve `auto` into one of: `boxed_math`, `exact_numeric`, `multiple_choice`, `exact_str`."""
    v = (verifier or "auto").strip().lower()
    alias_map = {
        "math": "boxed_math",
        "gsm8k": "boxed_math",
        "boxed": "boxed_math",
        "boxed_math": "boxed_math",
        "numeric": "exact_numeric",
        "exact_numeric": "exact_numeric",
        "int": "exact_numeric",
        "mc": "multiple_choice",
        "choice": "multiple_choice",
        "multiple_choice": "multiple_choice",
        "exact": "exact_str",
        "exact_str": "exact_str",
        "str": "exact_str",
        "auto": "auto",
    }
    resolved = alias_map.get(v, v)
    if resolved != "auto":
        return resolved

    style = (answer_style or answer_type or "").strip().lower()
    if choices or style in ("choice", "state", "mc", "multiple_choice"):
        return "multiple_choice"
    if style in ("int", "number", "numeric", "label"):
        return "exact_numeric"
    if style in ("math", "boxed", "gsm8k"):
        return "boxed_math"
    if style == "bool":
        return "bool"
    if style in ("list", "plain", "str", "exact_str"):
        return "exact_str"

    g = gold.strip()
    if re.fullmatch(r"[A-D]", g):
        return "multiple_choice"
    if "####" in g or "\\boxed{" in g or parse_exact_number(g) is not None:
        return "boxed_math"
    if _LABEL_RE.fullmatch(g):
        return "exact_numeric"
    return "exact_str"


def verify_prediction(
    prediction: str,
    gold: str,
    *,
    verifier: str = "auto",
    answer_style: str | None = None,
    answer_type: str | None = None,
    choices: Sequence[Any] | None = None,
    case_sensitive: bool = True,
) -> VerificationResult:
    """Grade a single model prediction against a gold answer."""
    kind = infer_verifier(
        gold,
        verifier=verifier,
        answer_style=answer_style,
        answer_type=answer_type,
        choices=choices,
    )

    if kind == "bool":
        gold_clean = gold.strip(" \t\r\n.").upper()
        stripped = prediction.strip()
        if not stripped:
            return VerificationResult(
                correct=False,
                verifier="bool",
                extracted=None,
                normalized_pred=None,
                normalized_gold=gold_clean,
                status="no_answer",
            )
        boxed = extract_last_boxed(stripped)
        cand = (boxed if boxed is not None else stripped).strip(" \t\r\n.*").upper()
        if cand not in ("TRUE", "FALSE"):
            m_bool = list(re.finditer(r"\b(TRUE|FALSE)\b", stripped, re.IGNORECASE))
            if m_bool:
                cand = m_bool[-1].group(1).upper()
        correct = cand == gold_clean
        return VerificationResult(
            correct=correct,
            verifier="bool",
            extracted=cand,
            normalized_pred=cand,
            normalized_gold=gold_clean,
            status="correct" if correct else "incorrect",
        )

    if kind == "multiple_choice":
        n_choices = len(choices) if choices else 0
        # Map MMLU integer index gold ("0".."9") to option letter ("A".."J") when choices are present
        gold_stripped = gold.strip()
        if n_choices > 0 and gold_stripped.isdigit() and 0 <= int(gold_stripped) < min(10, n_choices):
            gold_clean = chr(65 + int(gold_stripped))
        else:
            gold_clean = extract_multiple_choice(gold, valid_letters="ABCDEFGHIJ") or gold_stripped.upper()
        if n_choices > 0:
            valid_letters = "ABCDEFGHIJ"[: max(4, min(10, n_choices))]
        else:
            valid_letters = "ABCD"
        if len(gold_clean) == 1 and gold_clean in "EFGHIJ" and gold_clean not in valid_letters:
            valid_letters = "ABCDEFGHIJ"
        extracted = extract_multiple_choice(prediction, valid_letters=valid_letters)
        if extracted is None:
            return VerificationResult(
                correct=False,
                verifier="multiple_choice",
                extracted=None,
                normalized_pred=None,
                normalized_gold=gold_clean,
                status="no_answer",
            )
        correct = extracted == gold_clean
        return VerificationResult(
            correct=correct,
            verifier="multiple_choice",
            extracted=extracted,
            normalized_pred=extracted,
            normalized_gold=gold_clean,
            status="correct" if correct else "incorrect",
        )

    if kind in ("boxed_math", "exact_numeric"):
        # Handle gold possibly formatted with ####, \boxed{}, or result=<int>
        gold_raw = extract_gsm8k_answer(gold) or extract_last_boxed(gold) or gold.strip()
        label_gold = _LABEL_RE.fullmatch(gold_raw)
        if label_gold is not None:
            gold_raw = label_gold.group(1)
        norm_gold = normalize_math_text(gold_raw)
        gold_num = parse_exact_number(gold_raw)

        extracted = extract_math_answer(prediction, allow_fallback_number=True)
        if extracted is None:
            return VerificationResult(
                correct=False,
                verifier=kind,
                extracted=None,
                normalized_pred=None,
                normalized_gold=norm_gold,
                status="no_answer",
            )
        label_pred = _LABEL_RE.fullmatch(extracted.strip())
        pred_raw = label_pred.group(1) if label_pred is not None else extracted
        norm_pred = normalize_math_text(pred_raw)
        pred_num = parse_exact_number(pred_raw)
        if gold_num is not None and pred_num is not None:
            correct = pred_num == gold_num
        else:
            correct = norm_pred == norm_gold
        return VerificationResult(
            correct=correct,
            verifier=kind,
            extracted=extracted,
            normalized_pred=norm_pred,
            normalized_gold=norm_gold,
            status="correct" if correct else "incorrect",
        )

    # Default: exact_str
    norm_gold = _normalize_str(gold, case_sensitive=case_sensitive)
    stripped = prediction.strip()
    if not stripped:
        return VerificationResult(
            correct=False,
            verifier="exact_str",
            extracted=None,
            normalized_pred=None,
            normalized_gold=norm_gold,
            status="no_answer",
        )
    norm_pred = _normalize_str(stripped, case_sensitive=case_sensitive)
    # Also support THOR [a, b] list normalization & Answer: prefix fallback when exact_str fails
    if norm_pred != norm_gold:
        list_g = _LIST_INT_RE.fullmatch(norm_gold)
        if list_g is not None:
            list_matches = list(_LIST_INT_RE.finditer(stripped))
            if list_matches:
                m = list_matches[-1]
                norm_pred = f"[{m.group(1)}, {m.group(2)}]"
                norm_gold = f"[{list_g.group(1)}, {list_g.group(2)}]"
    correct = norm_pred == norm_gold
    return VerificationResult(
        correct=correct,
        verifier="exact_str",
        extracted=stripped,
        normalized_pred=norm_pred,
        normalized_gold=norm_gold,
        status="correct" if correct else "incorrect",
    )


# ------------------------------------------------------------------ Pure-Stdlib Statistics
def pass_at_k(n: int, c: int, k: int) -> float:
    """Exact unbiased Pass@K estimator: `1 - comb(n - c, k) / comb(n, k)`."""
    if n < 1 or k < 1:
        raise ValueError(f"need n >= 1 and k >= 1, got n={n}, k={k}")
    if not 0 <= c <= n:
        raise ValueError(f"need 0 <= c <= n, got c={c}, n={n}")
    if k > n:
        raise ValueError(f"k={k} exceeds n={n}")
    if n - c < k:
        return 1.0
    if n <= 1000:
        return 1.0 - math.comb(n - c, k) / math.comb(n, k)
    prod = 1.0
    for i in range(n - c + 1, n + 1):
        prod *= 1.0 - k / i
    return 1.0 - prod


def wilson_ci(
    successes: int,
    total: int,
    *,
    z: float = WILSON_Z_95,
) -> tuple[float, float]:
    """Exact Wilson score confidence interval (default 95% two-sided)."""
    if total < 0 or successes < 0 or successes > total:
        raise ValueError(f"invalid counts: successes={successes}, total={total}")
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar(n10: int, n01: int) -> float:
    """Exact two-sided paired McNemar binomial p-value for discordant counts (n10, n01)."""
    if n10 < 0 or n01 < 0:
        raise ValueError(f"discordant counts must be non-negative, got n10={n10}, n01={n01}")
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    if n <= 1000:
        tail_sum = sum(math.comb(n, i) for i in range(k + 1))
        # Exact ratio: 2 * tail_sum / 2**n using arbitrary-precision int division via Fraction
        p = float(Fraction(2 * tail_sum, 1 << n))
        return min(1.0, p)
    # Log-space summation for very large n
    log2_n = n * math.log(2.0)
    log_fact_n = math.lgamma(n + 1)
    tail = 0.0
    for i in range(k + 1):
        log_prob = log_fact_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log2_n
        tail += math.exp(log_prob)
    return min(1.0, 2.0 * tail)


def _deduplicate_records(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Keep the latest record for each (item_id, sample_idx) pair, preserving order."""
    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for rec in records:
        item_id = str(rec.get("item_id", ""))
        sample_idx = int(rec.get("sample_idx", 0))
        by_key[(item_id, sample_idx)] = dict(rec)
    return list(by_key.values())


def _aggregate_group(items_map: Mapping[str, list[dict[str, Any]]], ks: Sequence[int]) -> dict[str, Any]:
    n_items = len(items_map)
    if n_items == 0:
        return {
            "n_items": 0,
            "n_samples": 0,
            "n_ok": 0,
            "n_errors": 0,
            "pass_at_1": 0.0,
            "wilson_ci_95": [0.0, 0.0],
            "pass_at_k": {},
        }

    n_samples = 0
    n_ok = 0
    n_errors = 0
    first_sample_correct = 0
    per_item_counts: list[tuple[int, int]] = []
    min_samples = None

    for item_id, samples in items_map.items():
        ordered = sorted(samples, key=lambda r: int(r.get("sample_idx", 0)))
        n_s = len(ordered)
        c_s = sum(1 for r in ordered if bool(r.get("correct")))
        n_samples += n_s
        n_ok += sum(1 for r in ordered if bool(r.get("ok", True)))
        n_errors += sum(1 for r in ordered if not bool(r.get("ok", True)))
        if ordered and bool(ordered[0].get("correct")):
            first_sample_correct += 1
        per_item_counts.append((n_s, c_s))
        min_samples = n_s if min_samples is None else min(min_samples, n_s)

    valid_ks = sorted({int(k) for k in ks if 1 <= int(k) <= (min_samples or 0)})
    if 1 not in valid_ks and (min_samples or 0) >= 1:
        valid_ks = [1] + valid_ks

    pass_at_k_scores: dict[str, float] = {}
    for k in valid_ks:
        score = sum(pass_at_k(n_s, c_s, k) for n_s, c_s in per_item_counts) / n_items
        pass_at_k_scores[str(k)] = round(score, 6)

    p1 = pass_at_k_scores.get("1", 0.0)
    # Wilson 95% CI on first-sample Pass@1 (exact binomial over independent items)
    ci_lo, ci_hi = wilson_ci(first_sample_correct, n_items)
    return {
        "n_items": n_items,
        "n_samples": n_samples,
        "n_ok": n_ok,
        "n_errors": n_errors,
        "first_sample_correct": first_sample_correct,
        "first_sample_acc": round(first_sample_correct / n_items, 6),
        "pass_at_1": p1,
        "wilson_ci_95": [round(ci_lo, 6), round(ci_hi, 6)],
        "pass_at_k": pass_at_k_scores,
    }


def aggregate_results(
    records: Iterable[Mapping[str, Any]],
    *,
    ks: Sequence[int] = (1,),
) -> dict[str, Any]:
    """Compute Pass@1, unbiased Pass@K, Wilson 95% CI, and per-domain breakdown."""
    deduped = _deduplicate_records(records)
    by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_domain_item: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for rec in deduped:
        item_id = str(rec.get("item_id", ""))
        domain = str(rec.get("domain") or "default")
        by_item[item_id].append(rec)
        by_domain_item[domain][item_id].append(rec)

    overall = _aggregate_group(by_item, ks)
    overall["error_rate"] = (
        round(overall["n_errors"] / overall["n_samples"], 6) if overall["n_samples"] else 0.0
    )
    overall["by_domain"] = {
        domain: _aggregate_group(items_map, ks)
        for domain, items_map in sorted(by_domain_item.items())
    }
    return overall


def _load_records_source(source: str | Path | Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(source, (str, Path)):
        path = Path(source)
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                rows.append(json.loads(s))
        return rows
    return [dict(r) for r in source]


def _pick_item_samples(
    records: Sequence[Mapping[str, Any]], *, sample_idx: int = 0
) -> dict[str, dict[str, Any]]:
    """Select one canonical sample per item_id (preferring `sample_idx`, else lowest index)."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in _deduplicate_records(records):
        grouped[str(rec.get("item_id", ""))].append(rec)
    picked: dict[str, dict[str, Any]] = {}
    for item_id, samples in grouped.items():
        exact = [s for s in samples if int(s.get("sample_idx", 0)) == sample_idx]
        if exact:
            picked[item_id] = exact[-1]
        else:
            picked[item_id] = min(samples, key=lambda r: int(r.get("sample_idx", 0)))
    return picked


def _pair_stats(
    paired_ids: Sequence[str],
    map_a: Mapping[str, Mapping[str, Any]],
    map_b: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    n = len(paired_ids)
    n11 = n10 = n01 = n00 = 0
    for item_id in paired_ids:
        ca = bool(map_a[item_id].get("correct"))
        cb = bool(map_b[item_id].get("correct"))
        if ca and cb:
            n11 += 1
        elif ca and not cb:
            n10 += 1
        elif not ca and cb:
            n01 += 1
        else:
            n00 += 1

    if n == 0:
        return {
            "n_paired": 0,
            "acc_a": 0.0,
            "acc_b": 0.0,
            "delta_pp": 0.0,
            "ci_a": [0.0, 0.0],
            "ci_b": [0.0, 0.0],
            "n11": 0,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "p_value": 1.0,
            "significant_05": False,
        }

    corr_a = n11 + n10
    corr_b = n11 + n01
    acc_a = corr_a / n
    acc_b = corr_b / n
    ci_a = wilson_ci(corr_a, n)
    ci_b = wilson_ci(corr_b, n)
    p_val = exact_mcnemar(n10, n01)
    return {
        "n_paired": n,
        "correct_a": corr_a,
        "correct_b": corr_b,
        "acc_a": round(acc_a, 6),
        "acc_b": round(acc_b, 6),
        "delta_pp": round((acc_b - acc_a) * 100.0, 4),
        "ci_a": [round(ci_a[0], 6), round(ci_a[1], 6)],
        "ci_b": [round(ci_b[0], 6), round(ci_b[1], 6)],
        "n11": n11,
        "n10": n10,
        "n01": n01,
        "n00": n00,
        "p_value": p_val,
        "significant_05": p_val < 0.05,
    }


def compare_runs(
    run_a: str | Path | Iterable[Mapping[str, Any]],
    run_b: str | Path | Iterable[Mapping[str, Any]],
    *,
    sample_idx: int = 0,
) -> dict[str, Any]:
    """Exact paired McNemar comparison of two eval runs (baseline A vs candidate B)."""
    rec_a = _load_records_source(run_a)
    rec_b = _load_records_source(run_b)
    raw_map_a = _pick_item_samples(rec_a, sample_idx=sample_idx)
    raw_map_b = _pick_item_samples(rec_b, sample_idx=sample_idx)

    n_errors_a = sum(1 for r in raw_map_a.values() if not bool(r.get("ok", True)))
    n_errors_b = sum(1 for r in raw_map_b.values() if not bool(r.get("ok", True)))
    map_a = {k: v for k, v in raw_map_a.items() if bool(v.get("ok", True))}
    map_b = {k: v for k, v in raw_map_b.items() if bool(v.get("ok", True))}

    paired_ids = sorted(set(map_a) & set(map_b))
    only_a = sorted(set(map_a) - set(map_b))
    only_b = sorted(set(map_b) - set(map_a))

    summary = _pair_stats(paired_ids, map_a, map_b)
    summary["n_only_a"] = len(only_a)
    summary["n_only_b"] = len(only_b)
    summary["n_errors_a"] = n_errors_a
    summary["n_errors_b"] = n_errors_b
    summary["run_a"] = str(run_a) if isinstance(run_a, (str, Path)) else "run_a"
    summary["run_b"] = str(run_b) if isinstance(run_b, (str, Path)) else "run_b"

    domains: dict[str, list[str]] = defaultdict(list)
    for item_id in paired_ids:
        dom = str(map_a[item_id].get("domain") or map_b[item_id].get("domain") or "default")
        domains[dom].append(item_id)
    summary["by_domain"] = {
        dom: _pair_stats(ids, map_a, map_b) for dom, ids in sorted(domains.items())
    }
    return summary
