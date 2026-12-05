"""Concurrent-safe repository integrity guards for Item #39 (nano_speed_fusion).

Strict concurrency discipline:
  - Verifies all 31 pinned prior sealed JSON runs (including Item #33) PLUS Item #34 sealed hash = 32 pinned runs.
  - Verifies locked_77_sources, fixed_4_corpus_docs, and `git diff --name-only == []`.
  - NEVER globs or hardcodes total JSON counts under `runs/`, so parallel tasks (#37 / #38)
    writing their own isolated run directories never trigger false integrity failures.
  - Enforces atomic 0644 JSON publishing and MODEL_LOCK serialization for MPS runs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
from uuid import uuid4

from research_rl.blackbox_tlc_nsr import guards as blackbox_guards
from research_rl.emergence_widening_v2 import guards as v2_guards
from research_rl.overnight_scaleup import guards as overnight_guards
from research_rl.rsi_rl_loop import guards as rsi_v1_guards

ROOT = overnight_guards.ROOT
MODEL_LOCK = overnight_guards.MODEL_LOCK
ProtocolError = overnight_guards.ProtocolError
file_lock = overnight_guards.file_lock
sha256 = overnight_guards.sha256
count_hooks = overnight_guards.count_hooks
assert_zero_hooks = overnight_guards.assert_zero_hooks
git_diff_tracked_files = overnight_guards.git_diff_tracked_files
verify_zero_overlap_splits = overnight_guards.verify_zero_overlap_splits

OFFICIAL_DIR = Path("runs/nano_speed_fusion")
OFFICIAL_RESULTS_PATH = OFFICIAL_DIR / "results.json"

ITEM_33_SHA256 = "68d911591da33b665ab52fbdb9b6a7599b3122cfd5e899711203d3946058df63"
ITEM_34_SHA256 = "7d25b83280ecfb2fe7063a15b8db72dd9e0aab7d855878f7e9dbb0cad2aabdde"

ITEM_34_RUN: dict[str, str] = {
    "runs/emergence_widening_v2/results.json": ITEM_34_SHA256,
}

# 31 pinned runs from #31/#32/#33 + Item #34 sealed run = 32 explicitly pinned sealed runs.
SEALED_32_RUNS: dict[str, str] = {
    **v2_guards.SEALED_31_RUNS,
    **ITEM_34_RUN,
}


def verify_sealed_32_runs(*, root: Path = ROOT) -> dict[str, str]:
    """Verify all 32 explicitly pinned sealed JSON artifacts (incl. #33 & #34) match exact SHA-256 digests."""
    if len(SEALED_32_RUNS) != 32:
        raise ProtocolError(f"Expected 32 sealed run digests, found {len(SEALED_32_RUNS)}")
    return blackbox_guards.protected_snapshot(root=root, history=SEALED_32_RUNS)


def capture_integrity_baseline(*, root: Path = ROOT) -> dict[str, object]:
    """Capture concurrent-safe integrity baseline (32 sealed runs, 77 locked sources, 4 LM docs, clean git diff)."""
    git_dirty = git_diff_tracked_files(root=root)
    if git_dirty:
        raise ProtocolError(f"Expected clean git diff before execution, found modified tracked files: {git_dirty}")
    return {
        "sealed_32_runs": verify_sealed_32_runs(root=root),
        "locked_77_sources": rsi_v1_guards.locked_77_sources(root=root),
        "fixed_4_corpus_docs": rsi_v1_guards.corpus_docs_snapshot(root=root),
        "git_diff_before": git_dirty,
    }


def assert_integrity_unchanged(
    baseline: dict[str, object],
    *,
    root: Path = ROOT,
) -> dict[str, object]:
    """Verify sealed_32_runs (#33/#34 included), locked_77_sources, fixed_4_corpus_docs, and git diff == []."""
    current_32 = verify_sealed_32_runs(root=root)
    if current_32 != baseline["sealed_32_runs"]:
        raise ProtocolError("Integrity check failed: sealed_32_runs changed during execution")
    current_77 = rsi_v1_guards.locked_77_sources(root=root)
    if current_77 != baseline["locked_77_sources"]:
        raise ProtocolError("Integrity check failed: locked_77_sources changed during execution")
    current_4 = rsi_v1_guards.corpus_docs_snapshot(root=root)
    if current_4 != baseline["fixed_4_corpus_docs"]:
        raise ProtocolError("Integrity check failed: fixed_4_corpus_docs changed during execution")
    current_diff = git_diff_tracked_files(root=root)
    if current_diff:
        raise ProtocolError(f"Integrity check failed: tracked files modified during execution: {current_diff}")
    return {
        "sealed_32_runs": True,
        "sealed_31_plus_34_verified_count": len(current_32),
        "item_33_sha256_verified": current_32.get("runs/emergence_widening_ticket/results.json") == ITEM_33_SHA256,
        "item_34_sha256_verified": current_32.get("runs/emergence_widening_v2/results.json") == ITEM_34_SHA256,
        "locked_77_sources": True,
        "locked_77_sources_verified_count": len(current_77),
        "fixed_4_corpus_docs": True,
        "fixed_4_corpus_docs_verified_count": len(current_4),
        "git_diff_tracked_files": current_diff,
        "git_diff_empty": len(current_diff) == 0,
    }


def _path_key(path: Path) -> str:
    name = os.path.normpath(os.path.abspath(path))
    return name.casefold() if sys.platform == "darwin" else name


def _identity(info: os.stat_result) -> tuple[int, int]:
    return (info.st_dev, info.st_ino)


def validate_output_path(path: Path | str, *, formal: bool, root: Path = ROOT) -> Path:
    """Validate output path never touches any sealed run or unauthorized workspace path."""
    original = Path(path).absolute()
    if original.is_symlink():
        raise ProtocolError(f"Output path must not be a symlink: {original}")
    destination = original.resolve()
    info = original.stat() if original.exists() else None
    keys = {_path_key(original), _path_key(destination)}

    for rel in SEALED_32_RUNS:
        protected = root / rel
        if (
            keys.intersection((_path_key(protected), _path_key(protected.resolve())))
            or (info is not None and protected.exists() and _identity(info) == _identity(protected.stat()))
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
    """Atomically publish JSON with 0o644 permissions after verifying concurrent-safe repo invariants."""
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
