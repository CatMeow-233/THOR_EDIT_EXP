"""Concurrency-safe repository integrity guards, zero-overlap verification, MPS dtype probe, and atomic 0644 JSON publishing.

Isolation & concurrency rules (Item #48):
  - Verifies pinned prior sealed JSON runs (`sealed_31_runs`), 77 locked baseline sources,
    4 fixed LM corpus docs, and `git diff --name-only == []`.
  - NEVER scans or hardcodes total file counts under `runs/`.
  - Acquires repository-wide `MODEL_LOCK` (`/tmp/thor-blackbox-tlc-qwen-model.lock`) for real Qwen MPS runs.
  - Atomically publishes `runs/hetero_formula_rsi/results.json` with `0o644` permissions.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import stat
import sys
import unicodedata
from uuid import uuid4

import torch

from research_rl.blackbox_tlc_nsr import guards as blackbox_guards
from research_rl.c1_advisor_baselines import guards as c1_guards
from research_rl.overnight_scaleup import guards as overnight_guards
from research_rl.rsi_rl_loop import guards as rsi_v1_guards

ROOT: Path = overnight_guards.ROOT
MODEL_LOCK: Path = Path("/tmp/thor-blackbox-tlc-qwen-model.lock")
ProtocolError = overnight_guards.ProtocolError
file_lock = overnight_guards.file_lock
sha256 = overnight_guards.sha256
count_hooks = overnight_guards.count_hooks
assert_zero_hooks = overnight_guards.assert_zero_hooks
git_diff_tracked_files = overnight_guards.git_diff_tracked_files

OFFICIAL_DIR: Path = Path("runs/hetero_formula_rsi")
OFFICIAL_RESULTS_PATH: Path = OFFICIAL_DIR / "results.json"

SEALED_31_RUNS: dict[str, str] = dict(c1_guards.SEALED_31_RUNS)


def normalize_text(text: str) -> str:
    """Canonical text normalization for zero-overlap split checks."""
    norm = unicodedata.normalize("NFKC", str(text)).strip().casefold()
    return re.sub(r"\s+", " ", norm)


def verify_sealed_31_runs(*, root: Path = ROOT) -> dict[str, str]:
    """Verify all 31 pinned prior sealed JSON runs match exact SHA-256 digests."""
    if len(SEALED_31_RUNS) != 31:
        raise ProtocolError(f"Expected 31 sealed run digests, found {len(SEALED_31_RUNS)}")
    return blackbox_guards.protected_snapshot(root=root, history=SEALED_31_RUNS)


def capture_integrity_baseline(*, root: Path = ROOT) -> dict[str, object]:
    """Capture concurrency-safe repo integrity baseline (no hardcoded runs/ file count)."""
    git_dirty = git_diff_tracked_files(root=root)
    if git_dirty:
        raise ProtocolError(
            f"Expected clean git diff before execution, found modified tracked files: {git_dirty}"
        )
    return {
        "sealed_31_runs": verify_sealed_31_runs(root=root),
        "locked_77_sources": rsi_v1_guards.locked_77_sources(root=root),
        "fixed_4_corpus_docs": rsi_v1_guards.corpus_docs_snapshot(root=root),
        "git_diff_before": list(git_dirty),
    }


def assert_integrity_unchanged(
    baseline: dict[str, object],
    *,
    root: Path = ROOT,
) -> dict[str, object]:
    """Assert pinned sealed runs, locked sources, corpus docs, and git diff remain clean."""
    current_31 = verify_sealed_31_runs(root=root)
    if current_31 != baseline["sealed_31_runs"]:
        raise ProtocolError("Integrity check failed: sealed_31_runs changed during execution")
    current_77 = rsi_v1_guards.locked_77_sources(root=root)
    if current_77 != baseline["locked_77_sources"]:
        raise ProtocolError("Integrity check failed: locked_77_sources changed during execution")
    current_4 = rsi_v1_guards.corpus_docs_snapshot(root=root)
    if current_4 != baseline["fixed_4_corpus_docs"]:
        raise ProtocolError("Integrity check failed: fixed_4_corpus_docs changed during execution")
    current_diff = git_diff_tracked_files(root=root)
    if current_diff:
        raise ProtocolError(
            f"Integrity check failed: tracked files modified during execution: {current_diff}"
        )
    return {
        "sealed_31_runs": True,
        "sealed_31_verified_count": len(current_31),
        "locked_77_sources": True,
        "locked_77_sources_verified_count": len(current_77),
        "fixed_4_corpus_docs": True,
        "fixed_4_corpus_docs_verified_count": len(current_4),
        "git_diff_tracked_files": list(current_diff),
        "git_diff_empty": len(current_diff) == 0,
        "runs_total_count_hardcoded": False,
    }


def verify_zero_overlap_splits(splits: dict[str, tuple | list]) -> dict[str, object]:
    """Assert 100% zero ID overlap and zero normalized prompt/content overlap across all split pairs."""
    names = tuple(splits.keys())
    if len(names) < 2:
        raise ProtocolError("verify_zero_overlap_splits requires at least 2 named splits")

    id_sets: dict[str, set[str]] = {}
    prompt_sets: dict[str, set[str]] = {}
    content_sets: dict[str, set[str]] = {}

    for name in names:
        items = splits[name]
        if not items:
            raise ProtocolError(f"Split '{name}' is empty")
        ids: set[str] = set()
        prompts: set[str] = set()
        contents: set[str] = set()
        for item in items:
            item_id = str(getattr(item, "id"))
            if item_id in ids:
                raise ProtocolError(f"Duplicate item ID '{item_id}' inside split '{name}'")
            ids.add(item_id)
            p_norm = normalize_text(getattr(item, "prompt"))
            prompts.add(p_norm)
            content = getattr(item, "content", "")
            if content:
                contents.add(normalize_text(content))
        if len(prompts) != len(items):
            raise ProtocolError(f"Duplicate normalized prompts inside split '{name}'")
        id_sets[name] = ids
        prompt_sets[name] = prompts
        content_sets[name] = contents

    id_overlaps: dict[str, int] = {}
    prompt_overlaps: dict[str, int] = {}
    content_overlaps: dict[str, int] = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            pair = f"{a}/{b}"
            id_overlaps[pair] = len(id_sets[a] & id_sets[b])
            prompt_overlaps[pair] = len(prompt_sets[a] & prompt_sets[b])
            content_overlaps[pair] = len(content_sets[a] & content_sets[b])

    if any(id_overlaps.values()) or any(prompt_overlaps.values()) or any(content_overlaps.values()):
        bad_ids = {k: v for k, v in id_overlaps.items() if v > 0}
        bad_prompts = {k: v for k, v in prompt_overlaps.items() if v > 0}
        bad_contents = {k: v for k, v in content_overlaps.items() if v > 0}
        raise ProtocolError(
            f"Split leakage detected! id_overlaps={bad_ids}, "
            f"prompt_overlaps={bad_prompts}, content_overlaps={bad_contents}"
        )

    return {
        "counts": {name: len(splits[name]) for name in names},
        "pair_count": len(id_overlaps),
        "id_overlaps": id_overlaps,
        "prompt_overlaps": prompt_overlaps,
        "content_overlaps": content_overlaps,
        "zero_overlap_verified": True,
    }


def _path_key(path: Path) -> str:
    name = os.path.normpath(os.path.abspath(path))
    return name.casefold() if sys.platform == "darwin" else name


def _identity(info: os.stat_result) -> tuple[int, int]:
    return (info.st_dev, info.st_ino)


def validate_output_path(path: Path | str, *, formal: bool, root: Path = ROOT) -> Path:
    """Validate output path never touches any sealed run or unauthorized workspace file."""
    original = Path(path).absolute()
    if original.is_symlink():
        raise ProtocolError(f"Output path must not be a symlink: {original}")
    destination = original.resolve()
    info = original.stat() if original.exists() else None
    keys = {_path_key(original), _path_key(destination)}

    for rel in SEALED_31_RUNS:
        protected = root / rel
        if keys.intersection((_path_key(protected), _path_key(protected.resolve()))) or (
            info is not None and protected.exists() and _identity(info) == _identity(protected.stat())
        ):
            raise ProtocolError(f"Output path touches sealed run artifact: {rel}")

    official_key = _path_key(root / OFFICIAL_RESULTS_PATH)
    workspace = Path(_path_key(root.resolve()))

    if official_key in keys and not formal:
        raise ProtocolError(f"Official output path {original} is reserved for formal runs")
    if any(Path(name).is_relative_to(workspace) and name != official_key for name in keys):
        raise ProtocolError(
            f"Only official {OFFICIAL_RESULTS_PATH} may be written inside workspace; got {original}"
        )
    return destination


def publish_results_json(
    original: Path | str,
    result: dict,
    *,
    formal: bool,
    baseline: dict[str, object],
    root: Path = ROOT,
) -> Path:
    """Atomically publish JSON with 0o644 permissions after verifying repo invariants."""
    destination = validate_output_path(original, formal=formal, root=root)
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8") + b"\n"
    destination.parent.mkdir(parents=True, exist_ok=True)
    directory = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    pending = f".{destination.name}.{uuid4().hex}.tmp"
    created = False
    try:
        fd = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=directory)
        created = True
        os.fchmod(fd, 0o644)
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        assert_integrity_unchanged(baseline, root=root)
        current = os.fstat(directory)
        if not stat.S_ISDIR(current.st_mode) or _identity(current) != _identity(destination.parent.stat()):
            raise ProtocolError("Output directory changed before atomic commit")
        os.replace(pending, destination.name, src_dir_fd=directory, dst_dir_fd=directory)
        created = False
        os.fsync(directory)
    finally:
        if created:
            os.unlink(pending, dir_fd=directory)
        os.close(directory)
    return destination


def clear_device_cache(device: torch.device | str) -> None:
    """Safely release cached accelerator memory (MPS / CUDA) to prevent Mac Swap bloat."""
    dev = torch.device(device)
    if dev.type == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()
    elif dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()


def probe_qwen_runtime_with_dtype_fallback(
    *,
    model_path: str | Path | None = None,
    device: str = "auto",
    preferred_dtype: str = "bfloat16",
    top_blocks: int = 4,
):
    """Load QwenRuntime with preferred dtype (default bfloat16) and probe finite forward/backward.

    If bfloat16 produces any NaN/Inf on forward, generate, or LoRA backward, safely falls back to
    float32 with smaller recommended chunk batch size to prevent Mac Swap bloat.
    """
    from research_rl.blackbox_tlc_nsr.qwen_experts import QwenRuntime

    probe_prompts = [
        "What is 13 + 8 - 4? Reply with ONLY the integer.",
        "Trace the Python code and reply with ONLY the final integer x:\nx = 10\nx = x + 3",
    ]
    tried: list[dict[str, object]] = []
    candidates = [preferred_dtype] if preferred_dtype == "float32" else [preferred_dtype, "float32"]

    for cand in candidates:
        runtime = None
        try:
            runtime = QwenRuntime.load(
                model_path=model_path,
                device=device,
                dtype=cand,
                top_blocks=top_blocks,
            )
            gens = runtime.generate(
                probe_prompts,
                draws=1,
                max_new_tokens=6,
                temperature=0.0,
                use_cache=True,
            )
            params = runtime.start_adapter(seed=999, rank=4, alpha=8.0)
            seqs = [
                (g.prompt_ids, g.completion_ids or [runtime.tokenizer.eos_token_id])
                for g in gens
            ]
            lps = runtime.teacher_forcing_batch(seqs)
            loss = -torch.stack([lp.mean() for lp in lps]).mean()
            loss.backward()
            finite_loss = bool(torch.isfinite(loss).all().item())
            finite_grads = all(
                p.grad is not None and bool(torch.isfinite(p.grad).all().item())
                for p in params
            )
            runtime.restore_base()
            clear_device_cache(runtime.device)
            tried.append(
                {
                    "dtype": cand,
                    "finite_loss": finite_loss,
                    "finite_grads": finite_grads,
                    "accepted": finite_loss and finite_grads,
                }
            )
            if finite_loss and finite_grads:
                fallback_used = cand != preferred_dtype
                audit = {
                    "preferred_dtype": preferred_dtype,
                    "selected_dtype": cand,
                    "fallback_triggered": fallback_used,
                    "recommended_eval_chunk_size": 16 if fallback_used else 32,
                    "probes": tried,
                }
                return runtime, audit
        except Exception as exc:  # pragma: no cover - defensive MPS fallback
            tried.append({"dtype": cand, "error": str(exc), "accepted": False})
        if runtime is not None:
            try:
                runtime.restore_base()
            except Exception:
                pass
            clear_device_cache(runtime.device)
            del runtime

    raise ProtocolError(f"Failed to initialize stable QwenRuntime; probe attempts={tried}")


__all__ = [
    "MODEL_LOCK",
    "OFFICIAL_DIR",
    "OFFICIAL_RESULTS_PATH",
    "ProtocolError",
    "ROOT",
    "SEALED_31_RUNS",
    "assert_integrity_unchanged",
    "assert_zero_hooks",
    "capture_integrity_baseline",
    "clear_device_cache",
    "count_hooks",
    "file_lock",
    "git_diff_tracked_files",
    "normalize_text",
    "probe_qwen_runtime_with_dtype_fallback",
    "publish_results_json",
    "sha256",
    "validate_output_path",
    "verify_sealed_31_runs",
    "verify_zero_overlap_splits",
]
