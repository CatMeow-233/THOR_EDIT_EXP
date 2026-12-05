"""Concurrency-safe repository integrity guards for Item #46 (c1_neural_reconciler).

Concurrency & isolation discipline:
  - Reuses the pinned sealed-run, locked-source, and fixed-LM-doc verification from
    `research_rl.c1_advisor_baselines.guards` without modifying any tracked file.
  - NEVER hardcodes total file counts under `runs/`.
  - Enforces atomic `0o644` JSON publishing to `runs/c1_neural_reconciler/results.json`
    and `MODEL_LOCK` serialization for real Qwen3.5-0.8B MPS runs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
from uuid import uuid4

from research_rl.c1_advisor_baselines import guards as advisor_guards

ROOT = advisor_guards.ROOT
MODEL_LOCK = advisor_guards.MODEL_LOCK
ProtocolError = advisor_guards.ProtocolError
SEALED_31_RUNS = advisor_guards.SEALED_31_RUNS
file_lock = advisor_guards.file_lock
sha256 = advisor_guards.sha256
count_hooks = advisor_guards.count_hooks
assert_zero_hooks = advisor_guards.assert_zero_hooks
git_diff_tracked_files = advisor_guards.git_diff_tracked_files
verify_sealed_31_runs = advisor_guards.verify_sealed_31_runs
capture_integrity_baseline = advisor_guards.capture_integrity_baseline
assert_integrity_unchanged = advisor_guards.assert_integrity_unchanged

OFFICIAL_DIR = Path("runs/c1_neural_reconciler")
OFFICIAL_RESULTS_PATH = OFFICIAL_DIR / "results.json"

# Also protect Item #43's sealed C1 advisor baseline artifact from accidental overwrite.
PROTECTED_PRIOR_C1_ARTIFACT = Path("runs/c1_advisor_baselines/results.json")


def _path_key(path: Path) -> str:
    name = os.path.normpath(os.path.abspath(path))
    return name.casefold() if sys.platform == "darwin" else name


def _identity(info: os.stat_result) -> tuple[int, int]:
    return (info.st_dev, info.st_ino)


def validate_output_path(path: Path | str, *, formal: bool, root: Path = ROOT) -> Path:
    """Validate output path never touches sealed runs, prior C1 artifacts, or unauthorized workspace paths."""
    original = Path(path).absolute()
    if original.is_symlink():
        raise ProtocolError(f"Output path must not be a symlink: {original}")
    destination = original.resolve()
    info = original.stat() if original.exists() else None
    keys = {_path_key(original), _path_key(destination)}

    protected_rels = list(SEALED_31_RUNS) + [str(PROTECTED_PRIOR_C1_ARTIFACT)]
    for rel in protected_rels:
        protected = root / rel
        if (
            keys.intersection((_path_key(protected), _path_key(protected.resolve())))
            or (info is not None and protected.exists() and _identity(info) == _identity(protected.stat()))
        ):
            raise ProtocolError(f"Output path touches protected run artifact: {rel}")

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


__all__ = [
    "MODEL_LOCK",
    "OFFICIAL_DIR",
    "OFFICIAL_RESULTS_PATH",
    "PROTECTED_PRIOR_C1_ARTIFACT",
    "ProtocolError",
    "ROOT",
    "SEALED_31_RUNS",
    "assert_integrity_unchanged",
    "assert_zero_hooks",
    "capture_integrity_baseline",
    "count_hooks",
    "file_lock",
    "git_diff_tracked_files",
    "publish_results_json",
    "sha256",
    "validate_output_path",
    "verify_sealed_31_runs",
]
