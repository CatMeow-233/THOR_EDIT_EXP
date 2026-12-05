"""Concurrency-safe repository integrity guards for Item #38 (Emergence Widening v3 + Crash-Negative Data).

Unlike Item #34, this module intentionally avoids scanning or hardcoding the total count of JSON files
under `runs/` so that concurrent experiments (e.g., Item #37 `research_rl/opd_rl_fusion/`) can run
safely in parallel. It explicitly verifies:
  - All 31 prior sealed runs (including Item #33) + Item #34 sealed run = 32 pinned SHA-256 digests
  - 77 locked baseline source files + 4 fixed LM corpus docs + Item #33/#34 read-only packages
  - Zero tracked git modifications (`git diff --name-only == []`)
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

ROOT = overnight_guards.ROOT
MODEL_LOCK = overnight_guards.MODEL_LOCK
ProtocolError = overnight_guards.ProtocolError
file_lock = overnight_guards.file_lock
sha256 = overnight_guards.sha256
count_hooks = overnight_guards.count_hooks
assert_zero_hooks = overnight_guards.assert_zero_hooks
git_diff_tracked_files = overnight_guards.git_diff_tracked_files
verify_zero_overlap_splits = overnight_guards.verify_zero_overlap_splits

OFFICIAL_DIR = Path("runs/emergence_widening_v3_crash_neg")
OFFICIAL_RESULTS_PATH = OFFICIAL_DIR / "results.json"

ITEM_34_RUN: dict[str, str] = {
    "runs/emergence_widening_v2/results.json": "7d25b83280ecfb2fe7063a15b8db72dd9e0aab7d855878f7e9dbb0cad2aabdde",
}

SEALED_31_RUNS: dict[str, str] = dict(v2_guards.SEALED_31_RUNS)

# 31 pinned runs (through Item #33) + Item #34 sealed run = 32 explicitly pinned sealed artifacts.
SEALED_32_RUNS: dict[str, str] = {
    **SEALED_31_RUNS,
    **ITEM_34_RUN,
}


def verify_sealed_32_runs(*, root: Path = ROOT) -> dict[str, str]:
    """Verify all 32 pinned prior sealed JSON artifacts (incl. #33 and #34) match exact SHA-256 digests."""
    if len(SEALED_32_RUNS) != 32:
        raise ProtocolError(f"Expected 32 sealed run digests, found {len(SEALED_32_RUNS)}")
    return blackbox_guards.protected_snapshot(root=root, history=SEALED_32_RUNS)


def snapshot_v2_package(*, root: Path = ROOT) -> dict[str, str]:
    """Snapshot Item #34 source package & scripts to guarantee strictly read-only reuse."""
    snap: dict[str, str] = {}
    v2_dir = root / "research_rl" / "emergence_widening_v2"
    if v2_dir.is_dir():
        for p in sorted(v2_dir.rglob("*.py")):
            snap[str(p.relative_to(root))] = sha256(p)
    for extra in (
        "examples/emergence_widening_v2_benchmark.py",
        "tests/research_rl/test_emergence_widening_v2.py",
    ):
        ep = root / extra
        if ep.is_file():
            snap[extra] = sha256(ep)
    return snap


def capture_integrity_baseline(*, root: Path = ROOT) -> dict[str, object]:
    """Capture concurrency-safe integrity baseline (32 sealed runs, 77 locked sources, 4 LM docs, v1/v2 packages)."""
    base = overnight_guards.capture_integrity_baseline(root=root)
    base["sealed_32_runs"] = verify_sealed_32_runs(root=root)
    base["v1_package_files"] = v2_guards.snapshot_v1_package(root=root)
    base["v2_package_files"] = snapshot_v2_package(root=root)
    return base


def assert_integrity_unchanged(
    baseline: dict[str, object],
    *,
    root: Path = ROOT,
) -> dict[str, object]:
    """Verify none of the protected assets changed and git diff --name-only is empty (concurrent-run safe)."""
    checks = overnight_guards.assert_integrity_unchanged(
        {
            k: v
            for k, v in baseline.items()
            if k not in ("sealed_32_runs", "v1_package_files", "v2_package_files")
        },
        root=root,
    )
    current_32 = verify_sealed_32_runs(root=root)
    if current_32 != baseline["sealed_32_runs"]:
        raise ProtocolError("Integrity check failed: sealed_32_runs changed during execution")
    current_v1 = v2_guards.snapshot_v1_package(root=root)
    if current_v1 != baseline["v1_package_files"]:
        raise ProtocolError("Integrity check failed: Item #33 files changed during execution")
    current_v2 = snapshot_v2_package(root=root)
    if current_v2 != baseline["v2_package_files"]:
        raise ProtocolError("Integrity check failed: Item #34 files changed during execution")

    checks["sealed_31_runs"] = True
    checks["item_34_sealed_run"] = True
    checks["sealed_32_runs"] = True
    checks["v1_package_unchanged"] = True
    checks["v2_package_unchanged"] = True
    checks["sealed_32_verified_count"] = len(current_32)
    checks["v1_files_verified_count"] = len(current_v1)
    checks["v2_files_verified_count"] = len(current_v2)
    return checks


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
    """Atomically publish JSON with 0o644 permissions after verifying all sealed runs & repo invariants."""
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


__all__ = [
    "ITEM_34_RUN",
    "MODEL_LOCK",
    "OFFICIAL_DIR",
    "OFFICIAL_RESULTS_PATH",
    "ProtocolError",
    "ROOT",
    "SEALED_31_RUNS",
    "SEALED_32_RUNS",
    "assert_integrity_unchanged",
    "assert_zero_hooks",
    "capture_integrity_baseline",
    "count_hooks",
    "file_lock",
    "git_diff_tracked_files",
    "publish_results_json",
    "sha256",
    "snapshot_v2_package",
    "validate_output_path",
    "verify_sealed_32_runs",
    "verify_zero_overlap_splits",
]
