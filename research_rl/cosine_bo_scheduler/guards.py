"""Integrity guards, 22 sealed run verification, zero-overlap checks, and atomic publication."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
import unicodedata
from uuid import uuid4

from research_rl.blackbox_tlc_nsr import guards as blackbox_guards
from research_rl.rsi_rl_loop import guards as v1_guards
from research_rl.rsi_rl_loop_v2 import guards as v2_guards

ROOT = v2_guards.ROOT
MODEL_LOCK = v2_guards.MODEL_LOCK
ProtocolError = v2_guards.ProtocolError
file_lock = v2_guards.file_lock
sha256 = v2_guards.sha256

OFFICIAL_OUTPUT = Path("runs/cosine_bo_scheduler/results.json")
BENCHMARK_SCRIPT = Path("examples/cosine_bo_benchmark.py")
TEST_SCRIPT = Path("tests/research_rl/test_cosine_bo_scheduler.py")

V2_RESULTS_SHA256 = "4d7ff1591dc1b35b8ee2d1bd90e09fa52140a42ed60e761070eab913eda6c270"
V2_AI_JUDGE_SHA256 = "3e89016d4582c2ba6ba8f32314f4e3d83e0097d65b8153fb93932cd53e1848f7"

# All 22 sealed prior JSON artifacts under runs/ (20 from V2 guard + V2 results + V2 ai_judge).
SEALED_22_RUNS: dict[str, str] = {
    **v2_guards.SEALED_20_RUNS,
    "runs/rsi_rl_loop_v2/results.json": V2_RESULTS_SHA256,
    "runs/rsi_rl_loop_v2/ai_judge_results.json": V2_AI_JUDGE_SHA256,
}


def verify_sealed_22_runs(*, root: Path = ROOT) -> dict[str, str]:
    """Verify all 22 sealed prior JSON artifacts match exact pinned SHA-256 digests."""
    if len(SEALED_22_RUNS) != 22:
        raise ProtocolError(f"Expected 22 sealed run digests, found {len(SEALED_22_RUNS)}")
    return blackbox_guards.protected_snapshot(root=root, history=SEALED_22_RUNS)


def cosine_bo_source_snapshot(*, root: Path = ROOT) -> dict[str, str]:
    """Snapshot the Item #29 cosine_bo_scheduler source files."""
    paths: set[Path] = set()
    pkg = root / "research_rl/cosine_bo_scheduler"
    if pkg.is_dir():
        paths.update(pkg.glob("*.py"))
    for rel in (BENCHMARK_SCRIPT, TEST_SCRIPT):
        p = root / rel
        if p.is_file():
            paths.add(p)
    return {str(p.relative_to(root)): sha256(p) for p in sorted(paths)}


def capture_integrity_baseline(*, root: Path = ROOT) -> dict[str, dict[str, str]]:
    """Capture full repository integrity baseline covering all 22 runs, 77 sources, and 4 LM docs."""
    return {
        "sealed_22_runs": verify_sealed_22_runs(root=root),
        "locked_77_sources": v1_guards.locked_77_sources(root=root),
        "fixed_4_corpus_docs": v1_guards.corpus_docs_snapshot(root=root),
        "blueprint_pillars": v1_guards.blueprint_pillars_snapshot(root=root),
        "rsi_loop_v1_sources": v1_guards.rsi_loop_source_snapshot(root=root),
        "rsi_loop_v2_sources": v2_guards.rsi_loop_v2_source_snapshot(root=root),
        "cosine_bo_sources": cosine_bo_source_snapshot(root=root),
    }


def assert_integrity_unchanged(
    baseline: dict[str, dict[str, str]],
    *,
    root: Path = ROOT,
) -> dict[str, bool]:
    """Verify none of the protected assets changed during execution."""
    current = capture_integrity_baseline(root=root)
    checks: dict[str, bool] = {}
    for key, before in baseline.items():
        if current[key] != before:
            raise ProtocolError(f"Integrity check failed: {key} changed during execution")
        checks[key] = True
    return checks


def normalize_text(text: str) -> str:
    """Canonical text normalization matching real_tasks.normalize_content."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def verify_zero_split_overlap(
    train_cases: list | tuple,
    val_cases: list | tuple,
    test_cases: list | tuple,
) -> dict[str, object]:
    """Assert 100% zero ID and normalized content/prompt overlap across train, val, and test."""
    splits = {"train": train_cases, "val": val_cases, "test": test_cases}
    id_sets: dict[str, set[str]] = {}
    text_sets: dict[str, set[str]] = {}
    for name, cases in splits.items():
        if not cases:
            raise ProtocolError(f"Split '{name}' is empty")
        ids = {str(c.id) for c in cases}
        if len(ids) != len(cases):
            raise ProtocolError(f"Duplicate task IDs inside split '{name}'")
        id_sets[name] = ids
        texts: set[str] = set()
        for c in cases:
            texts.add(normalize_text(c.prompt))
            content = getattr(c, "content", "")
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
        "counts": {name: len(cases) for name, cases in splits.items()},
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
    """Validate output path never touches any of the 22 sealed runs or non-official workspace files."""
    original = Path(path).absolute()
    destination = original.resolve()
    info = original.stat() if original.exists() else None
    keys = {_path_key(original), _path_key(destination)}
    for rel in SEALED_22_RUNS:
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
            "Official output path runs/cosine_bo_scheduler/results.json is reserved for formal runs"
        )
    if any(Path(name).is_relative_to(workspace) and name != official for name in keys):
        raise ProtocolError(
            "Only the official formal report may be written inside the workspace; "
            "use an external path (e.g. /tmp/...) for quick/demo outputs."
        )
    if original.is_symlink():
        raise ProtocolError(f"Output path must not be a symlink: {original}")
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
    """Atomically publish JSON report after verifying all 22 sealed runs and repo invariants."""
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
