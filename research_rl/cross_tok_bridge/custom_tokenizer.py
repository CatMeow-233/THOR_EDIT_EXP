"""Deterministic custom compact BPE / byte-subword hybrid tokenizer (V_S in [384, 1024]).

Designed specifically for true cross-vocabulary distillation (V_S != V_T):
  - Special tokens: PAD=0, BOS=1, EOS=2, UNK=3
  - Raw UTF-8 single-byte base vocabulary: IDs 4..259 (guarantees 100% lossless UTF-8 round-trip
    for ANY ASCII, mathematical, code, or multibyte Unicode string with zero UNK emissions).
  - Deterministically learned BPE byte-pair merge tokens: IDs 260..V_S-1 (default V_S=512),
    strictly decoupled from Qwen native token IDs and producing distinct token boundaries.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from typing import Sequence

import torch

PAD_ID: int = 0
BOS_ID: int = 1
EOS_ID: int = 2
UNK_ID: int = 3
BYTE_OFFSET: int = 4
BASE_VOCAB_SIZE: int = BYTE_OFFSET + 256  # 260
BYTE_EOS_CLASS: int = 256
NUM_BYTE_CLASSES: int = 257  # 256 raw UTF-8 bytes + 1 BYTE_EOS

SPECIAL_TOKENS: tuple[str, ...] = ("<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>")

# Generic deterministic training corpus (strictly independent of any held-out test instances).
_GENERIC_BPE_CORPUS: tuple[str, ...] = (
    "Compute the arithmetic expression step by step and reply with the canonical format.",
    "Trace the Python variables line by line and output the final integer value.",
    "Apply the finite state machine transitions in order and reply with the resulting state letter.",
    "Evaluate the expression using addition, subtraction, multiplication, modulo, absolute value, min, and max.",
    "Reply as: Answer: <integer>. Reply as: Answer: <letter>.",
    "Answer: 10 Answer: 25 Answer: 32 Answer: 14 Answer: 0 Answer: 7 Answer: -4 Answer: 19 Answer: 88 Answer: 42",
    "Answer: A Answer: B Answer: C Answer: D",
    "x = 12\ny = 7\nx = x + y\nif x > 10:\n    x = x - 3\nelse:\n    x = x + 5\n",
    "x = 9\nif x % 2 == 0:\n    x = x // 2\nelse:\n    x = x + 4\n",
    "State cycle: A -> B -> C -> D -> A. Rule: signal 1 moves +1 steps; signal 0 moves +2 steps.",
    "Start at A. Apply signals [1, 0] in order. Reply as: Answer: <letter>.",
    "What is 14 + 9? What is 14 + 9 - 5? What is (3 * 7) - 8? What is (18 + 6) % 7?",
    "Given numbers 0 1 2 3 4 5 6 7 8 9 and negative -1 -2 -3 -4 -5.",
    "The quick brown fox jumps over the lazy dog while solving symbolic reasoning tasks.",
    "Programming logic: while, for, if, else, return, def, value, result, step, state, rule, signal.",
    "abs(a - b) + c, max(a, b) - min(c, d), (a + b) % m, x = x * 2 - y.",
)


@dataclass(frozen=True)
class TokenizerMismatchAudit:
    """Formal audit proving teacher and student vocabularies & token boundaries differ."""

    teacher_vocab_size: int
    student_vocab_size: int
    vocab_size_mismatch: bool
    num_samples_audited: int
    mean_teacher_tokens: float
    mean_student_tokens: float
    mean_length_ratio_s_over_t: float
    length_diff_fraction: float
    boundary_mismatch_fraction: float
    utf8_roundtrip_exact_fraction: float
    tokenizer_mismatch_verified: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "teacher_vocab_size": self.teacher_vocab_size,
            "student_vocab_size": self.student_vocab_size,
            "vocab_size_mismatch": self.vocab_size_mismatch,
            "num_samples_audited": self.num_samples_audited,
            "mean_teacher_tokens": round(self.mean_teacher_tokens, 4),
            "mean_student_tokens": round(self.mean_student_tokens, 4),
            "mean_length_ratio_s_over_t": round(self.mean_length_ratio_s_over_t, 4),
            "length_diff_fraction": round(self.length_diff_fraction, 6),
            "boundary_mismatch_fraction": round(self.boundary_mismatch_fraction, 6),
            "utf8_roundtrip_exact_fraction": round(self.utf8_roundtrip_exact_fraction, 6),
            "tokenizer_mismatch_verified": self.tokenizer_mismatch_verified,
        }


def _split_pretokens(raw_bytes: bytes) -> list[list[int]]:
    """Deterministic byte-level pre-tokenization splitting on ASCII whitespace boundaries.

    Preserves every single byte (including spaces/newlines) so concatenation is 100% lossless.
    """
    if not raw_bytes:
        return []
    chunks: list[list[int]] = []
    cur: list[int] = []
    for b in raw_bytes:
        tok = BYTE_OFFSET + b
        if b in (32, 10, 9) and cur:
            # Start a new chunk beginning with the whitespace byte so word-boundary merges stay clean.
            chunks.append(cur)
            cur = [tok]
        else:
            cur.append(tok)
    if cur:
        chunks.append(cur)
    return chunks


class CustomHybridBPETokenizer:
    """Compact deterministic byte-level BPE tokenizer with V_S in [384, 1024] and 100% lossless UTF-8."""

    def __init__(
        self,
        *,
        vocab_size: int = 512,
        merges: Sequence[tuple[int, int]] | None = None,
        max_token_bytes: int = 5,
    ) -> None:
        if not (384 <= vocab_size <= 1024):
            raise ValueError(f"Custom tokenizer vocab_size must be in [384, 1024], got {vocab_size}")
        if max_token_bytes < 2:
            raise ValueError("max_token_bytes must be >= 2")

        self.pad_token_id: int = PAD_ID
        self.bos_token_id: int = BOS_ID
        self.eos_token_id: int = EOS_ID
        self.unk_token_id: int = UNK_ID
        self.max_token_bytes: int = int(max_token_bytes)

        # Map each token ID -> exact UTF-8 bytes (empty bytes for special tokens).
        self._id_to_bytes: list[bytes] = [b""] * BYTE_OFFSET + [bytes([b]) for b in range(256)]
        self._merges: list[tuple[int, int]] = []
        self._merge_rank: dict[tuple[int, int], int] = {}
        self._pair_to_id: dict[tuple[int, int], int] = {}

        if merges is None:
            self._train_deterministic_bpe(target_vocab_size=vocab_size)
        else:
            for pair in merges:
                left, right = int(pair[0]), int(pair[1])
                new_id = len(self._id_to_bytes)
                self._merges.append((left, right))
                self._merge_rank[(left, right)] = len(self._merges) - 1
                self._pair_to_id[(left, right)] = new_id
                self._id_to_bytes.append(self._id_to_bytes[left] + self._id_to_bytes[right])
            if len(self._id_to_bytes) != vocab_size:
                raise ValueError(
                    f"Provided merges produce vocab size {len(self._id_to_bytes)}, expected {vocab_size}"
                )

        self.vocab_size: int = len(self._id_to_bytes)
        if not (384 <= self.vocab_size <= 1024):
            raise ValueError(f"Resulting vocab_size {self.vocab_size} outside [384, 1024]")

        # Build fast lookup maps for bridge projections.
        self._bytes_to_id: dict[bytes, int] = {}
        for tid in range(BYTE_OFFSET, self.vocab_size):
            self._bytes_to_id[self._id_to_bytes[tid]] = tid
        self._first_byte_to_tokens: dict[int, list[tuple[int, bytes]]] = {b: [] for b in range(256)}
        for tid in range(BYTE_OFFSET, self.vocab_size):
            tb = self._id_to_bytes[tid]
            self._first_byte_to_tokens[tb[0]].append((tid, tb))

    def _train_deterministic_bpe(self, *, target_vocab_size: int) -> None:
        num_merges = target_vocab_size - BASE_VOCAB_SIZE
        sequences: list[list[int]] = []
        for line in _GENERIC_BPE_CORPUS:
            sequences.extend(_split_pretokens(line.encode("utf-8")))

        # Deterministic tie-breaking by (-count, pair) guarantees 100% identical vocabulary across platforms.
        for _ in range(num_merges):
            counts: Counter[tuple[int, int]] = Counter()
            for seq in sequences:
                for i in range(len(seq) - 1):
                    pair = (seq[i], seq[i + 1])
                    merged_len = len(self._id_to_bytes[pair[0]]) + len(self._id_to_bytes[pair[1]])
                    if merged_len <= self.max_token_bytes:
                        counts[pair] += 1
            if not counts:
                # Deterministic fallback: merge frequent ASCII bigrams if corpus exhausted.
                fallback_pair = self._next_fallback_pair()
                best_pair = fallback_pair
            else:
                best_pair = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]

            new_id = len(self._id_to_bytes)
            self._merges.append(best_pair)
            self._merge_rank[best_pair] = len(self._merges) - 1
            self._pair_to_id[best_pair] = new_id
            self._id_to_bytes.append(self._id_to_bytes[best_pair[0]] + self._id_to_bytes[best_pair[1]])

            # Apply merge to training sequences.
            a, b = best_pair
            new_sequences: list[list[int]] = []
            for seq in sequences:
                out: list[int] = []
                i = 0
                n = len(seq)
                while i < n:
                    if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(seq[i])
                        i += 1
                new_sequences.append(out)
            sequences = new_sequences

    def _next_fallback_pair(self) -> tuple[int, int]:
        alphabet = [BYTE_OFFSET + ord(c) for c in "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ=+-_:,() "]
        for a in alphabet:
            for b in alphabet:
                if (a, b) not in self._pair_to_id:
                    return (a, b)
        raise RuntimeError("Exhausted fallback pairs while constructing BPE vocabulary")

    def __len__(self) -> int:
        return self.vocab_size

    @property
    def merges(self) -> tuple[tuple[int, int], ...]:
        return tuple(self._merges)

    def token_bytes(self, token_id: int) -> bytes:
        if not (0 <= token_id < self.vocab_size):
            raise IndexError(f"token_id {token_id} out of range [0, {self.vocab_size})")
        return self._id_to_bytes[token_id]

    def tokens_starting_with_byte(self, first_byte: int) -> Sequence[tuple[int, bytes]]:
        return self._first_byte_to_tokens[int(first_byte)]

    def _encode_chunk(self, chunk: list[int]) -> list[int]:
        if len(chunk) <= 1:
            return chunk
        ids = list(chunk)
        merge_rank = self._merge_rank
        pair_to_id = self._pair_to_id
        while len(ids) >= 2:
            best_rank = None
            best_pair = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = merge_rank.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            merged_id = pair_to_id[best_pair]
            a, b = best_pair
            nxt: list[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                    nxt.append(merged_id)
                    i += 2
                else:
                    nxt.append(ids[i])
                    i += 1
            ids = nxt
        return ids

    def encode_with_byte_spans(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """Encode text into custom token IDs along with exact UTF-8 byte spans [start, end)."""
        raw = text.encode("utf-8")
        if not raw:
            return [], []
        ids: list[int] = []
        spans: list[tuple[int, int]] = []
        offset = 0
        for chunk in _split_pretokens(raw):
            encoded = self._encode_chunk(chunk)
            for tid in encoded:
                tb = self._id_to_bytes[tid]
                end = offset + len(tb)
                ids.append(tid)
                spans.append((offset, end))
                offset = end
        if offset != len(raw):
            raise RuntimeError(f"Byte-span mismatch during encode: {offset} != {len(raw)}")
        return ids, spans

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        ids, _ = self.encode_with_byte_spans(text)
        if add_bos:
            ids = [self.bos_token_id] + ids
        if add_eos:
            ids = ids + [self.eos_token_id]
        return ids

    def decode_bytes(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> bytes:
        parts: list[bytes] = []
        for tid in ids:
            t = int(tid)
            if t < BYTE_OFFSET:
                if not skip_special_tokens:
                    parts.append(SPECIAL_TOKENS[t].encode("utf-8"))
                continue
            parts.append(self._id_to_bytes[t])
        return b"".join(parts)

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        return self.decode_bytes(ids, skip_special_tokens=skip_special_tokens).decode("utf-8", errors="replace")

    def first_byte_incidence_matrix(self, *, device: torch.device | str = "cpu") -> torch.Tensor:
        """Return static binary matrix M in {0,1}^{V_S x 257} mapping student vocab to first UTF-8 byte / EOS."""
        mat = torch.zeros((self.vocab_size, NUM_BYTE_CLASSES), dtype=torch.float32)
        mat[self.eos_token_id, BYTE_EOS_CLASS] = 1.0
        for tid in range(BYTE_OFFSET, self.vocab_size):
            mat[tid, self._id_to_bytes[tid][0]] = 1.0
        return mat.to(device)

    def vocab_fingerprint(self) -> str:
        payload = json.dumps(
            {
                "vocab_size": self.vocab_size,
                "max_token_bytes": self.max_token_bytes,
                "merges": self._merges,
            },
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def verify_utf8_roundtrip(self, texts: Sequence[str]) -> dict[str, object]:
        """Verify 100% lossless UTF-8 encode -> decode and exact byte-span reconstruction."""
        if not texts:
            raise ValueError("texts must be non-empty")
        exact = 0
        span_exact = 0
        for text in texts:
            raw = text.encode("utf-8")
            ids, spans = self.encode_with_byte_spans(text)
            decoded_bytes = self.decode_bytes(ids, skip_special_tokens=True)
            if decoded_bytes == raw and decoded_bytes.decode("utf-8") == text:
                exact += 1
            reconstructed = b"".join(self.token_bytes(tid) for tid in ids)
            spans_ok = (
                reconstructed == raw
                and all(raw[s:e] == self.token_bytes(tid) for tid, (s, e) in zip(ids, spans))
                and (not spans or (spans[0][0] == 0 and spans[-1][1] == len(raw)))
            )
            if spans_ok:
                span_exact += 1
        n = len(texts)
        return {
            "num_texts": n,
            "exact_roundtrip_count": exact,
            "exact_roundtrip_rate": exact / n,
            "exact_span_count": span_exact,
            "exact_span_rate": span_exact / n,
            "lossless_verified": exact == n and span_exact == n,
        }


def compute_teacher_token_byte_spans(teacher_tokenizer, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    """Compute exact UTF-8 byte spans for teacher tokenizer IDs on `text`.

    Works cleanly with HuggingFace fast BPE tokenizers (e.g., Qwen3.5) AND lightweight mock tokenizers.
    """
    raw = text.encode("utf-8")
    if not raw:
        return [], []
    if hasattr(teacher_tokenizer, "encode_with_byte_spans"):
        return teacher_tokenizer.encode_with_byte_spans(text)

    ids = list(teacher_tokenizer.encode(text, add_special_tokens=False))
    if not ids:
        return [], []

    # Fast exact char-offset -> UTF-8 byte-offset alignment when HF return_offsets_mapping is available.
    if callable(teacher_tokenizer):
        try:
            enc = teacher_tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            offsets = enc.get("offset_mapping")
            enc_ids = list(enc["input_ids"])
            if offsets is not None and len(offsets) == len(enc_ids) and enc_ids == ids:
                char_to_byte = [0]
                for ch in text:
                    char_to_byte.append(char_to_byte[-1] + len(ch.encode("utf-8")))
                spans: list[tuple[int, int]] = []
                cursor = 0
                for c_start, c_end in offsets:
                    b_start = char_to_byte[max(0, min(int(c_start), len(text)))]
                    b_end = char_to_byte[max(0, min(int(c_end), len(text)))]
                    if b_start < cursor:
                        b_start = cursor
                    if b_end < b_start:
                        b_end = b_start
                    spans.append((b_start, b_end))
                    cursor = b_end
                if spans and spans[-1][1] == len(raw):
                    return ids, spans
        except Exception:  # noqa: BLE001 - fall back to incremental decode alignment
            pass

    # Fallback: incremental prefix decode alignment.
    spans = []
    prev_bytes = 0
    for idx in range(len(ids)):
        prefix_text = teacher_tokenizer.decode(ids[: idx + 1], clean_up_tokenization_spaces=False)
        cur_bytes = min(len(raw), len(prefix_text.encode("utf-8")))
        if cur_bytes < prev_bytes:
            cur_bytes = prev_bytes
        spans.append((prev_bytes, cur_bytes))
        prev_bytes = cur_bytes
    if spans:
        spans[-1] = (spans[-1][0], len(raw))
    return ids, spans


def audit_tokenizer_mismatch(
    teacher_tokenizer,
    student_tokenizer: CustomHybridBPETokenizer,
    texts: Sequence[str],
) -> TokenizerMismatchAudit:
    """Audit that teacher and student have distinct vocabularies, lengths, and token boundaries."""
    if not texts:
        raise ValueError("texts must be non-empty")
    teacher_vocab = int(len(teacher_tokenizer))
    student_vocab = int(len(student_tokenizer))
    vocab_mismatch = teacher_vocab != student_vocab

    t_lens: list[int] = []
    s_lens: list[int] = []
    len_diff = 0
    boundary_diff = 0
    roundtrip_ok = 0

    for text in texts:
        t_ids, t_spans = compute_teacher_token_byte_spans(teacher_tokenizer, text)
        s_ids, s_spans = student_tokenizer.encode_with_byte_spans(text)
        t_lens.append(len(t_ids))
        s_lens.append(len(s_ids))
        if len(t_ids) != len(s_ids):
            len_diff += 1
        t_bounds = {end for _, end in t_spans}
        s_bounds = {end for _, end in s_spans}
        if t_bounds != s_bounds:
            boundary_diff += 1
        if student_tokenizer.decode(s_ids, skip_special_tokens=True) == text:
            roundtrip_ok += 1

    n = len(texts)
    mean_t = sum(t_lens) / n
    mean_s = sum(s_lens) / n
    ratio = mean_s / max(1e-9, mean_t)
    len_diff_frac = len_diff / n
    boundary_diff_frac = boundary_diff / n
    roundtrip_frac = roundtrip_ok / n

    verified = (
        vocab_mismatch
        and (384 <= student_vocab <= 1024)
        and boundary_diff_frac >= 0.90
        and len_diff_frac >= 0.80
        and roundtrip_frac == 1.0
    )
    return TokenizerMismatchAudit(
        teacher_vocab_size=teacher_vocab,
        student_vocab_size=student_vocab,
        vocab_size_mismatch=vocab_mismatch,
        num_samples_audited=n,
        mean_teacher_tokens=mean_t,
        mean_student_tokens=mean_s,
        mean_length_ratio_s_over_t=ratio,
        length_diff_fraction=len_diff_frac,
        boundary_mismatch_fraction=boundary_diff_frac,
        utf8_roundtrip_exact_fraction=roundtrip_frac,
        tokenizer_mismatch_verified=verified,
    )


__all__ = [
    "BASE_VOCAB_SIZE",
    "BOS_ID",
    "BYTE_EOS_CLASS",
    "BYTE_OFFSET",
    "CustomHybridBPETokenizer",
    "EOS_ID",
    "NUM_BYTE_CLASSES",
    "PAD_ID",
    "SPECIAL_TOKENS",
    "TokenizerMismatchAudit",
    "UNK_ID",
    "audit_tokenizer_mismatch",
    "compute_teacher_token_byte_spans",
]
