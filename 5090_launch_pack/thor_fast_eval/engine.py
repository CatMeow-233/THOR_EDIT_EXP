"""High-concurrency ThreadPoolExecutor + bounded-queue evaluation engine.

Features:
  - Supports THOR dataset schemas (id/item_id, prompt/question/messages, gold/answer/final_answer,
    domain/category, answer_style/answer_type/choices) out-of-the-box.
  - Bounded queue + ThreadPoolExecutor worker pool (configurable up to 256+ concurrency).
  - Crash-safe incremental JSONL streaming with atomic line writes, corrupt-tail recovery,
    and zero-duplicate `(item_id, sample_idx)` `--resume`.
  - Zero-overhead wall-clock telemetry: output_tok/s, prompt_tok/s, req/s,
    p50/p95/p99/max latency, total retries, error rate.
  - Built-in live concurrency throughput sweep (`bench_throughput`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import queue
import re
import threading
import time
import warnings
from typing import Any

from .backends import BackendClient, BackendConfig, GenerationParams
from .verifiers import aggregate_results, verify_prediction


_SENTINEL = object()


@dataclass(frozen=True)
class EvalItem:
    """Normalized dataset item compatible with THOR and generic JSONL benchmarks."""

    item_id: str
    prompt: str | None
    gold: str
    domain: str = "default"
    verifier: str = "auto"
    answer_style: str | None = None
    answer_type: str | None = None
    choices: tuple[str, ...] = ()
    messages: tuple[dict[str, str], ...] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def parse_eval_item(row: dict[str, Any], index: int) -> EvalItem:
    """Parse one raw JSON dict from a THOR or generic JSONL dataset into EvalItem."""
    item_id = None
    for key in ("item_id", "id", "task_id", "qid", "idx"):
        if key in row and row[key] is not None and str(row[key]).strip():
            item_id = str(row[key])
            break
    if item_id is None:
        item_id = f"item_{index:06d}"

    raw_messages = row.get("messages")
    messages: tuple[dict[str, str], ...] | None = None
    if isinstance(raw_messages, list) and raw_messages:
        messages = tuple(
            {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
            for m in raw_messages
            if isinstance(m, dict)
        )

    prompt = None
    for key in ("prompt", "question", "input", "problem", "query"):
        if key in row and row[key] is not None:
            prompt = str(row[key])
            break

    # Prefer `gold` or `final_answer` (THOR CrossTokTask uses `final_answer` as exact target)
    gold = ""
    for key in ("gold", "final_answer", "answer", "target", "label", "ground_truth"):
        if key in row and row[key] is not None:
            gold = str(row[key])
            break

    domain = "default"
    for key in ("domain", "category", "subject", "task", "split"):
        if key in row and row[key] is not None and str(row[key]).strip():
            domain = str(row[key])
            break

    verifier = str(row.get("verifier") or "auto")
    answer_style = str(row["answer_style"]) if row.get("answer_style") is not None else None
    answer_type = str(row["answer_type"]) if row.get("answer_type") is not None else None

    raw_choices = row.get("choices")
    choices: tuple[str, ...] = ()
    if isinstance(raw_choices, (list, tuple)):
        choices = tuple(str(c) for c in raw_choices)
    elif isinstance(raw_choices, dict):
        choices = tuple(f"{k}. {v}" for k, v in raw_choices.items())

    # If prompt doesn't already include formatted option lines (e.g. "A. ..."), append choices cleanly
    if prompt is not None and choices:
        has_formatted_options = bool(
            re.search(r"(?m)^\s*\(?[AB][\.\)]\s+\S", prompt)
        )
        if not has_formatted_options:
            formatted = "\n".join(
                f"{chr(65 + i)}. {opt}" for i, opt in enumerate(choices)
            )
            prompt = f"{prompt}\n{formatted}\nReply with only the option letter."

    return EvalItem(
        item_id=item_id,
        prompt=prompt,
        gold=gold,
        domain=domain,
        verifier=verifier,
        answer_style=answer_style,
        answer_type=answer_type,
        choices=choices,
        messages=messages,
    )


def load_dataset(path: str | Path, *, limit: int | None = None) -> list[EvalItem]:
    """Load a JSONL (or JSON array) evaluation dataset."""
    p = Path(path)
    items: list[EvalItem] = []
    text_head = ""
    with p.open("r", encoding="utf-8") as f:
        for ch in iter(lambda: f.read(1), ""):
            if not ch.isspace():
                text_head = ch
                break
        f.seek(0)
        if text_head == "[":
            raw_rows = json.load(f)
            if not isinstance(raw_rows, list):
                raise ValueError(f"expected JSON list in {p}")
            for idx, row in enumerate(raw_rows):
                if limit is not None and len(items) >= limit:
                    break
                if isinstance(row, dict):
                    items.append(parse_eval_item(row, idx))
        else:
            for idx, line in enumerate(f):
                if limit is not None and len(items) >= limit:
                    break
                s = line.strip()
                if not s:
                    continue
                row = json.loads(s)
                if isinstance(row, dict):
                    items.append(parse_eval_item(row, idx))
    return items


@dataclass
class EvalConfig:
    """Configuration for FastEvalEngine."""

    backend_config: BackendConfig = field(default_factory=BackendConfig)
    generation_params: GenerationParams = field(default_factory=GenerationParams)
    concurrency: int = 64
    k: int = 1
    pass_ks: tuple[int, ...] = (1,)
    verifier: str = "auto"
    resume: bool = False
    resume_skip_errors: bool = False
    fsync_each_write: bool = False
    queue_factor: int = 2

    def __post_init__(self) -> None:
        if self.concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        if self.k < 1:
            raise ValueError("k must be >= 1")
        if not self.pass_ks:
            self.pass_ks = (1, self.k) if self.k > 1 else (1,)


@dataclass
class EvalRunSummary:
    """Complete accuracy + throughput telemetry returned by FastEvalEngine.run()."""

    backend: dict[str, Any]
    model: str
    mode: str
    output_path: str | None
    n_dataset_items: int
    k: int
    resumed_existing: int
    executed_this_run: int
    metrics: dict[str, Any]
    telemetry: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "model": self.model,
            "mode": self.mode,
            "output_path": self.output_path,
            "n_dataset_items": self.n_dataset_items,
            "k": self.k,
            "resumed_existing": self.resumed_existing,
            "executed_this_run": self.executed_this_run,
            "metrics": self.metrics,
            "telemetry": self.telemetry,
        }


def percentile(sorted_values: Sequence[float], p: float) -> float:
    """Exact linear-interpolation percentile on a pre-sorted sequence."""
    n = len(sorted_values)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_values[0])
    rank = (p / 100.0) * (n - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(sorted_values[lo])
    frac = rank - lo
    return float(sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo]))


def compute_telemetry(
    records: Sequence[dict[str, Any]],
    wall_time_s: float,
) -> dict[str, Any]:
    """Compute aggregate tok/s, req/s, latency percentiles, retries, and error rate."""
    n_reqs = len(records)
    prompt_tokens = 0
    completion_tokens = 0
    total_retries = 0
    n_errors = 0
    latencies: list[float] = []

    for rec in records:
        usage = rec.get("usage") or {}
        prompt_tokens += int(usage.get("prompt_tokens") or 0)
        completion_tokens += int(usage.get("completion_tokens") or 0)
        total_retries += int(rec.get("retries") or 0)
        if not bool(rec.get("ok", True)):
            n_errors += 1
        lat = rec.get("latency_ms")
        if lat is not None:
            latencies.append(float(lat))

    latencies.sort()
    denom = wall_time_s if wall_time_s > 1e-9 else 1e-9
    return {
        "wall_time_s": round(wall_time_s, 4),
        "requests": n_reqs,
        "req_per_s": round(n_reqs / denom, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tok_per_s": round(prompt_tokens / denom, 2),
        "output_tok_per_s": round(completion_tokens / denom, 2),
        "total_tok_per_s": round((prompt_tokens + completion_tokens) / denom, 2),
        "latency_mean_ms": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
        "latency_p50_ms": round(percentile(latencies, 50.0), 3),
        "latency_p95_ms": round(percentile(latencies, 95.0), 3),
        "latency_p99_ms": round(percentile(latencies, 99.0), 3),
        "latency_max_ms": round(latencies[-1], 3) if latencies else 0.0,
        "total_retries": total_retries,
        "n_errors": n_errors,
        "error_rate": round(n_errors / n_reqs, 6) if n_reqs else 0.0,
    }


def _load_existing_for_resume(
    output_path: Path,
    *,
    skip_errors: bool = False,
    expected_model: str | None = None,
) -> tuple[dict[tuple[str, int], dict[str, Any]], int]:
    """Read existing JSONL records, verifying model consistency and truncating corrupt tails."""
    if not output_path.exists():
        return {}, 0

    valid_lines: list[bytes] = []
    existing: dict[tuple[str, int], dict[str, Any]] = {}
    saved_models: set[str] = set()
    had_corruption = False

    with output_path.open("rb") as f:
        for raw_line in f:
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped.decode("utf-8"))
                if not isinstance(rec, dict) or "item_id" not in rec:
                    had_corruption = True
                    continue
                rec_model = rec.get("model")
                if isinstance(rec_model, str) and rec_model.strip():
                    saved_models.add(rec_model.strip())
                key = (str(rec["item_id"]), int(rec.get("sample_idx", 0)))
                is_ok = bool(rec.get("ok", True))
                if is_ok or skip_errors:
                    if key not in existing:
                        existing[key] = rec
                        valid_lines.append(stripped + b"\n")
                else:
                    # Drop failed record so it gets retried cleanly without duplicates
                    had_corruption = True
            except Exception:
                had_corruption = True

    if expected_model and saved_models and saved_models != {expected_model}:
        raise ValueError(
            f"Resume model mismatch for {output_path}: existing records belong to model(s) "
            f"{sorted(saved_models)}, but current run targets {expected_model!r}. "
            f"Use a new --output path or pass the matching --model."
        )

    if had_corruption:
        tmp_path = output_path.with_suffix(output_path.suffix + ".repair.tmp")
        with tmp_path.open("wb") as tf:
            for line_bytes in valid_lines:
                tf.write(line_bytes)
            tf.flush()
        os.replace(tmp_path, output_path)

    return existing, len(existing)


class _AtomicJSONLWriter:
    """Thread-safe incremental JSONL writer with single-write line framing."""

    def __init__(self, path: Path, *, append: bool, fsync_each: bool = False) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._fsync_each = fsync_each
        self._lock = threading.Lock()
        mode = "ab" if append else "wb"
        self._fh = path.open(mode, buffering=0)

    def write_record(self, record: dict[str, Any]) -> None:
        line = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
            "utf-8"
        )
        with self._lock:
            self._fh.write(line)
            if self._fsync_each:
                os.fsync(self._fh.fileno())

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                self._fh.close()

    def __enter__(self) -> _AtomicJSONLWriter:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class FastEvalEngine:
    """High-concurrency bounded-queue evaluation runner."""

    def __init__(self, config: EvalConfig) -> None:
        self.config = config

    def run(
        self,
        items: Sequence[EvalItem],
        *,
        output_path: str | Path | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> EvalRunSummary:
        """Evaluate all `(item, sample_idx)` pairs concurrently and stream JSONL output."""
        cfg = self.config
        out_p = Path(output_path) if output_path is not None else None

        existing_map: dict[tuple[str, int], dict[str, Any]] = {}
        resumed_count = 0
        total_tasks = len(items) * cfg.k
        executed_records: list[dict[str, Any]] = []
        records_lock = threading.Lock()
        counter_lock = threading.Lock()

        with BackendClient(cfg.backend_config) as client:
            resolved_model = (
                client.resolve_model()
                if cfg.backend_config.model == "auto" or total_tasks > 0
                else (cfg.backend_config.model or "unknown")
            )
            if out_p is not None and cfg.resume:
                existing_map, _ = _load_existing_for_resume(
                    out_p,
                    skip_errors=cfg.resume_skip_errors,
                    expected_model=resolved_model,
                )

            wanted_keys = {(item.item_id, sample_idx) for item in items for sample_idx in range(cfg.k)}
            filtered_existing = {k: v for k, v in existing_map.items() if k in wanted_keys}
            dropped_stale = len(existing_map) - len(filtered_existing)
            if dropped_stale > 0:
                warnings.warn(
                    f"Resume filtered out {dropped_stale} stale record(s) outside current (items, k={cfg.k}).",
                    RuntimeWarning,
                    stacklevel=2,
                )
            resumed_count = len(filtered_existing)

            # Build pending work list in deterministic order
            pending_tasks: list[tuple[EvalItem, int]] = []
            for item in items:
                for sample_idx in range(cfg.k):
                    key = (item.item_id, sample_idx)
                    if key in filtered_existing:
                        continue
                    pending_tasks.append((item, sample_idx))

            completed_counter = resumed_count
            resolved_mode = client.resolve_mode(
                has_messages=any(it.messages is not None for it in items),
                system_prompt=cfg.generation_params.system_prompt,
                model_name=resolved_model,
            )

            writer = (
                _AtomicJSONLWriter(
                    out_p,
                    append=bool(cfg.resume and out_p.exists()),
                    fsync_each=cfg.fsync_each_write,
                )
                if out_p is not None
                else None
            )

            t_start = time.perf_counter()
            try:
                if pending_tasks:
                    n_workers = min(cfg.concurrency, len(pending_tasks))
                    bounded_q: queue.Queue[Any] = queue.Queue(
                        maxsize=max(n_workers * cfg.queue_factor, n_workers + 4)
                    )

                    abort_event = threading.Event()

                    def worker_loop() -> None:
                        nonlocal completed_counter
                        base_params = cfg.generation_params
                        while not abort_event.is_set():
                            try:
                                task = bounded_q.get(timeout=0.05)
                            except queue.Empty:
                                continue
                            if task is _SENTINEL:
                                bounded_q.task_done()
                                break
                            item, sample_idx = task
                            try:
                                seed = (
                                    base_params.seed + sample_idx
                                    if base_params.seed is not None
                                    else None
                                )
                                req_params = GenerationParams(
                                    max_tokens=base_params.max_tokens,
                                    temperature=base_params.temperature,
                                    top_p=base_params.top_p,
                                    stop=base_params.stop,
                                    seed=seed,
                                    n=1,
                                    logprobs=base_params.logprobs,
                                    system_prompt=base_params.system_prompt,
                                    extra_body=base_params.extra_body,
                                )
                                resp = client.generate(
                                    prompt=item.prompt,
                                    messages=list(item.messages) if item.messages else None,
                                    params=req_params,
                                )
                                verifier_name = (
                                    cfg.verifier if cfg.verifier != "auto" else item.verifier
                                )
                                if resp.ok:
                                    ver = verify_prediction(
                                        resp.text,
                                        item.gold,
                                        verifier=verifier_name,
                                        answer_style=item.answer_style,
                                        answer_type=item.answer_type,
                                        choices=item.choices,
                                    )
                                    record = {
                                        "item_id": item.item_id,
                                        "sample_idx": sample_idx,
                                        "domain": item.domain,
                                        "verifier": ver.verifier,
                                        "gold": item.gold,
                                        "text": resp.text,
                                        "extracted": ver.extracted,
                                        "correct": ver.correct,
                                        "status": ver.status,
                                        "usage": {
                                            "prompt_tokens": resp.prompt_tokens,
                                            "completion_tokens": resp.completion_tokens,
                                            "total_tokens": resp.total_tokens,
                                        },
                                        "latency_ms": round(resp.latency_ms, 3),
                                        "ttft_or_req_ms": round(resp.ttft_or_req_ms, 3),
                                        "retries": resp.retries,
                                        "finish_reason": resp.finish_reason,
                                        "model": resp.model,
                                        "mode": resp.mode,
                                        "ok": True,
                                        "error": None,
                                    }
                                else:
                                    record = {
                                        "item_id": item.item_id,
                                        "sample_idx": sample_idx,
                                        "domain": item.domain,
                                        "verifier": verifier_name,
                                        "gold": item.gold,
                                        "text": "",
                                        "extracted": None,
                                        "correct": False,
                                        "status": "error",
                                        "usage": {
                                            "prompt_tokens": 0,
                                            "completion_tokens": 0,
                                            "total_tokens": 0,
                                        },
                                        "latency_ms": round(resp.latency_ms, 3),
                                        "ttft_or_req_ms": round(resp.ttft_or_req_ms, 3),
                                        "retries": resp.retries,
                                        "finish_reason": None,
                                        "model": resp.model,
                                        "mode": resp.mode,
                                        "ok": False,
                                        "error": resp.error,
                                    }

                                if writer is not None:
                                    writer.write_record(record)
                                with records_lock:
                                    executed_records.append(record)
                                if progress_callback is not None:
                                    with counter_lock:
                                        completed_counter += 1
                                        done_now = completed_counter
                                    progress_callback(done_now, total_tasks)
                            except BaseException:
                                abort_event.set()
                                raise
                            finally:
                                bounded_q.task_done()

                    def _put_unless_aborted(obj: Any) -> bool:
                        while not abort_event.is_set():
                            try:
                                bounded_q.put(obj, timeout=0.05)
                                return True
                            except queue.Full:
                                continue
                        return False

                    with ThreadPoolExecutor(max_workers=n_workers) as executor:
                        futures = [executor.submit(worker_loop) for _ in range(n_workers)]
                        for task in pending_tasks:
                            if not _put_unless_aborted(task):
                                break
                        for _ in range(n_workers):
                            if not _put_unless_aborted(_SENTINEL):
                                break
                        for fut in futures:
                            fut.result()
            finally:
                if writer is not None:
                    writer.close()

            wall_time_s = time.perf_counter() - t_start

        all_records = list(filtered_existing.values()) + executed_records
        ks = sorted(set(cfg.pass_ks) | {1, cfg.k})
        metrics = aggregate_results(all_records, ks=ks)
        telemetry = compute_telemetry(executed_records, wall_time_s)

        return EvalRunSummary(
            backend=cfg.backend_config.to_safe_dict(),
            model=resolved_model,
            mode=resolved_mode,
            output_path=str(out_p) if out_p is not None else None,
            n_dataset_items=len(items),
            k=cfg.k,
            resumed_existing=resumed_count,
            executed_this_run=len(executed_records),
            metrics=metrics,
            telemetry=telemetry,
        )


def bench_throughput(
    backend_config: BackendConfig,
    *,
    concurrencies: Sequence[int] = (1, 8, 32, 64),
    duration_per_level_s: float = 2.5,
    max_tokens: int = 128,
    temperature: float = 0.0,
    prompt: str = (
        "Compute the sum of all integers from 1 to 100 step by step "
        "and put the final answer in \\boxed{}."
    ),
) -> dict[str, Any]:
    """Run a live concurrency throughput sweep measuring real req/s, tok/s, and p99 latency."""
    levels: list[dict[str, Any]] = []
    params = GenerationParams(max_tokens=max_tokens, temperature=temperature, top_p=1.0, n=1)

    with BackendClient(backend_config) as client:
        model = client.resolve_model()
        mode = client.resolve_mode(model_name=model)

        for conc in concurrencies:
            if conc < 1:
                continue
            stop_event = threading.Event()
            records: list[dict[str, Any]] = []
            rec_lock = threading.Lock()

            def bench_worker() -> None:
                local_recs: list[dict[str, Any]] = []
                while not stop_event.is_set():
                    resp = client.generate(prompt=prompt, params=params, mode=mode)
                    local_recs.append(
                        {
                            "ok": resp.ok,
                            "retries": resp.retries,
                            "latency_ms": resp.latency_ms,
                            "usage": {
                                "prompt_tokens": resp.prompt_tokens,
                                "completion_tokens": resp.completion_tokens,
                                "total_tokens": resp.total_tokens,
                            },
                        }
                    )
                with rec_lock:
                    records.extend(local_recs)

            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=conc) as pool:
                futs = [pool.submit(bench_worker) for _ in range(conc)]
                time.sleep(max(0.05, duration_per_level_s))
                stop_event.set()
                for fut in futs:
                    fut.result()
            wall_s = time.perf_counter() - t0
            tel = compute_telemetry(records, wall_s)
            levels.append({"concurrency": conc, **tel})

    return {
        "backend": backend_config.to_safe_dict(),
        "model": model,
        "mode": mode,
        "duration_per_level_s": duration_per_level_s,
        "max_tokens": max_tokens,
        "levels": levels,
    }
