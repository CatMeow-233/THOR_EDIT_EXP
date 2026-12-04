"""Repository integrity guards, 23 sealed run verification, hook leak auditing, and atomic publication."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import unicodedata
from uuid import uuid4

from torch import nn

from research_rl.blackbox_tlc_nsr import guards as blackbox_guards
from research_rl.cosine_bo_scheduler import guards as cosine_guards
from research_rl.rsi_rl_loop import guards as v1_guards
from research_rl.rsi_rl_loop_v2 import guards as v2_guards

ROOT = cosine_guards.ROOT
MODEL_LOCK = cosine_guards.MODEL_LOCK
ProtocolError = cosine_guards.ProtocolError
file_lock = cosine_guards.file_lock
sha256 = cosine_guards.sha256

OFFICIAL_OUTPUT = Path("runs/ticket_tracer_distill/results.json")
OFFICIAL_ARTIFACT_DIR = Path("runs/ticket_tracer_distill/exported_artifact")
CLI_SCRIPT = Path("examples/ticket_tracer_distill_cli.py")
TEST_SCRIPT = Path("tests/research_rl/test_ticket_tracer_distill.py")

COSINE_BO_RUN_SHA256 = "22ed87293d3ac0e3f7b691617b0f5f80ca43cdedd0096eaedc290ffb6caa8e6e"

# All 23 sealed prior JSON artifacts under runs/ (22 from Item #29 + Item #29 cosine_bo_scheduler/results.json).
SEALED_23_RUNS: dict[str, str] = {
    **cosine_guards.SEALED_22_RUNS,
    "runs/cosine_bo_scheduler/results.json": COSINE_BO_RUN_SHA256,
}


def count_hooks(model: nn.Module) -> int:
    """Count all active forward, forward-pre, and backward hooks across every submodule."""
    total = 0
    for module in model.modules():
        total += len(module._forward_hooks)
        total += len(module._forward_pre_hooks)
        total += len(module._backward_hooks)
        total += len(getattr(module, "_full_backward_pre_hooks", ()))
    return total


def assert_zero_hooks(model: nn.Module, *, context: str = "") -> int:
    """Raise ProtocolError if any hook remains attached to the model."""
    remaining = count_hooks(model)
    if remaining != 0:
        label = f" ({context})" if context else ""
        raise ProtocolError(f"Hook leak detected{label}: {remaining} hooks still attached")
    return remaining


def verify_sealed_23_runs(*, root: Path = ROOT) -> dict[str, str]:
    """Verify all 23 sealed prior JSON artifacts match exact pinned SHA-256 digests."""
    if len(SEALED_23_RUNS) != 23:
        raise ProtocolError(f"Expected 23 sealed run digests, found {len(SEALED_23_RUNS)}")
    return blackbox_guards.protected_snapshot(root=root, history=SEALED_23_RUNS)


def ticket_tracer_source_snapshot(*, root: Path = ROOT) -> dict[str, str]:
    """Snapshot Item #30 ticket_tracer_distill source files."""
    paths: set[Path] = set()
    pkg = root / "research_rl/ticket_tracer_distill"
    if pkg.is_dir():
        paths.update(pkg.glob("*.py"))
    for rel in (CLI_SCRIPT, TEST_SCRIPT):
        p = root / rel
        if p.is_file():
            paths.add(p)
    return {str(p.relative_to(root)): sha256(p) for p in sorted(paths)}


def git_diff_tracked_files(*, root: Path = ROOT) -> list[str]:
    """Return list of modified tracked files via `git diff --name-only`."""
    proc = subprocess.run(
        ["git", "diff", "--name-only"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def blueprint_code_pillars_snapshot(*, root: Path = ROOT) -> dict[str, str]:
    """Snapshot read-only blueprint code/test directories (excluding externally updated BLUEPRINT.md log)."""
    full = v1_guards.blueprint_pillars_snapshot(root=root)
    return {k: v for k, v in full.items() if k != "BLUEPRINT.md"}


def capture_integrity_baseline(*, root: Path = ROOT) -> dict[str, object]:
    """Capture full integrity baseline covering all 23 sealed runs, 77 locked sources, and 4 LM docs."""
    return {
        "sealed_23_runs": verify_sealed_23_runs(root=root),
        "locked_77_sources": v1_guards.locked_77_sources(root=root),
        "fixed_4_corpus_docs": v1_guards.corpus_docs_snapshot(root=root),
        "blueprint_code_pillars": blueprint_code_pillars_snapshot(root=root),
        "rsi_loop_v1_sources": v1_guards.rsi_loop_source_snapshot(root=root),
        "rsi_loop_v2_sources": v2_guards.rsi_loop_v2_source_snapshot(root=root),
        "cosine_bo_sources": cosine_guards.cosine_bo_source_snapshot(root=root),
        "ticket_tracer_sources": ticket_tracer_source_snapshot(root=root),
        "git_diff_before": git_diff_tracked_files(root=root),
    }


def assert_integrity_unchanged(
    baseline: dict[str, object],
    *,
    root: Path = ROOT,
) -> dict[str, object]:
    """Verify none of the protected assets changed and no new tracked files were modified."""
    current = capture_integrity_baseline(root=root)
    checks: dict[str, object] = {}
    for key, before in baseline.items():
        if key == "git_diff_before":
            continue
        if current[key] != before:
            raise ProtocolError(f"Integrity check failed: {key} changed during execution")
        checks[key] = True
    before_dirty = set(baseline.get("git_diff_before", []))  # type: ignore[arg-type]
    after_dirty = set(current["git_diff_before"])  # type: ignore[arg-type]
    newly_dirty = sorted(after_dirty - before_dirty)
    if newly_dirty:
        raise ProtocolError(f"New tracked files modified during execution: {newly_dirty}")
    checks["no_new_tracked_modifications"] = True
    checks["git_diff_empty"] = len(after_dirty) == 0
    checks["git_diff_tracked_files"] = sorted(after_dirty)
    checks["sealed_runs_verified_count"] = len(baseline["sealed_23_runs"])  # type: ignore[arg-type]
    checks["locked_sources_verified_count"] = len(baseline["locked_77_sources"])  # type: ignore[arg-type]
    checks["fixed_corpus_docs_verified_count"] = len(baseline["fixed_4_corpus_docs"])  # type: ignore[arg-type]
    return checks


def normalize_text(text: str) -> str:
    """Canonical text normalization matching real_tasks.normalize_content."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def verify_zero_split_overlap(
    train_items: list | tuple,
    val_items: list | tuple,
    test_items: list | tuple,
) -> dict[str, object]:
    """Assert 100% zero ID and normalized prompt/content overlap across train, val, and test."""
    splits = {"train": train_items, "val": val_items, "test": test_items}
    id_sets: dict[str, set[str]] = {}
    text_sets: dict[str, set[str]] = {}
    for name, items in splits.items():
        if not items:
            raise ProtocolError(f"Split '{name}' is empty")
        ids = {str(item.id) for item in items}
        if len(ids) != len(items):
            raise ProtocolError(f"Duplicate item IDs inside split '{name}'")
        id_sets[name] = ids
        texts: set[str] = set()
        for item in items:
            texts.add(normalize_text(item.prompt))
            content = getattr(item, "content", "")
            if content:
                texts.add(normalize_text(content))
        text_sets[name] = texts

    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    id_overlaps = {f"{a}/{b}": len(id_sets[a] & id_sets[b]) for a, b in pairs}
    content_overlaps = {f"{a}/{b}": len(text_sets[a] & text_sets[b]) for a, b in pairs}
    if any(id_overlaps.values()) or any(content_overlaps.values()):
        raise ProtocolError(
            f"Data split overlap detected! id_overlaps={id_overlaps}, content_overlaps={content_overlaps}"
        )
    return {
        "counts": {name: len(items) for name, items in splits.items()},
        "id_overlaps": id_overlaps,
        "normalized_content_overlaps": content_overlaps,
        "zero_overlap_verified": True,
    }


def _path_key(path: Path) -> str:
    name = os.path.normpath(os.path.abspath(path))
    return name.casefold() if sys.platform == "darwin" else name


def _identity(info: os.stat_result) -> tuple[int, int]:
    return (info.st_dev, info.st_ino)


def validate_output(path: Path | str, *, formal: bool, root: Path = ROOT) -> Path:
    """Validate that output never touches any of the 23 sealed runs or non-official workspace files."""
    original = Path(path).absolute()
    destination = original.resolve()
    info = original.stat() if original.exists() else None
    keys = {_path_key(original), _path_key(destination)}
    for rel in SEALED_23_RUNS:
        protected = root / rel
        if (
            keys.intersection((_path_key(protected), _path_key(protected.resolve())))
            or (info is not None and protected.exists() and _identity(info) == _identity(protected.stat()))
        ):
            raise ProtocolError(f"Output path touches sealed run artifact: {rel}")

    official = _path_key(root / OFFICIAL_OUTPUT)
    workspace = Path(_path_key(root.resolve()))
    if official in keys and (keys != {official} or not formal):
        raise ProtocolError(
            "Official output path runs/ticket_tracer_distill/results.json is reserved for formal runs"
        )
    if any(Path(name).is_relative_to(workspace) and name != official for name in keys):
        raise ProtocolError(
            "Only the official formal report may be written inside the workspace; "
            "use an external path (e.g. /tmp/...) for quick/demo outputs."
        )
    if original.is_symlink():
        raise ProtocolError(f"Output path must not be a symlink: {original}")
    return destination


def validate_artifact_dir(path: Path | str, *, formal: bool, root: Path = ROOT) -> Path:
    """Validate artifact export directory is either the official export dir or outside the workspace."""
    original = Path(path).absolute()
    destination = original.resolve()
    if original.is_symlink():
        raise ProtocolError(f"Artifact directory must not be a symlink: {original}")
    keys = {_path_key(original), _path_key(destination)}
    official_dir = _path_key(root / OFFICIAL_ARTIFACT_DIR)
    workspace = Path(_path_key(root.resolve()))
    if official_dir in keys and not formal:
        raise ProtocolError(
            "Official artifact directory runs/ticket_tracer_distill/exported_artifact is reserved for formal runs"
        )
    if any(Path(name).is_relative_to(workspace) and name != official_dir for name in keys):
        raise ProtocolError(
            "Only the official artifact directory may be written inside the workspace; "
            "use an external path (e.g. /tmp/...) for quick/test exports."
        )
    return destination


def publish_result(
    original: Path | str,
    destination: Path,
    result: dict,
    *,
    formal: bool,
    baseline: dict[str, dict[str, str]],
    root: Path = ROOT,
) -> Path:
    """Atomically publish JSON report after verifying all 23 sealed runs and repo invariants."""
    if validate_output(original, formal=formal, root=root) != destination:
        raise ProtocolError("Output path changed during run")
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8") + b"\n"
    destination.parent.mkdir(parents=True, exist_ok=True)
    directory = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    pending = f".{destination.name}.{uuid4().hex}.tmp"
    created = False
    try:
        fd = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
        created = True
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
