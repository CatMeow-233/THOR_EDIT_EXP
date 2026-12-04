"""Repository integrity guards (25 sealed runs, 77 locked sources, 4 LM docs), zero-overlap & atomic 0644 publish."""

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
from research_rl.cosine_bo_scheduler import guards as bo_guards
from research_rl.rsi_rl_loop import guards as v1_guards
from research_rl.rsi_rl_loop_v2 import guards as v2_guards
from research_rl.staged_apex_pipeline import guards as apex_guards
from research_rl.ticket_tracer_distill import guards as ticket_guards

ROOT = v2_guards.ROOT
MODEL_LOCK = v2_guards.MODEL_LOCK
ProtocolError = v2_guards.ProtocolError
file_lock = v2_guards.file_lock
sha256 = v2_guards.sha256
count_hooks = ticket_guards.count_hooks
assert_zero_hooks = ticket_guards.assert_zero_hooks

OFFICIAL_DIR = Path("runs/overnight_scaleup")
OFFICIAL_EXPORT_DIR = OFFICIAL_DIR / "exported_student_v2"
OFFICIAL_FILES: dict[str, Path] = {
    "a": OFFICIAL_DIR / "cosine_bo_long.json",
    "b": OFFICIAL_DIR / "staged_apex_long.json",
    "c": OFFICIAL_DIR / "ticket_distill_long.json",
    "d": OFFICIAL_DIR / "rsi_v2_harder_c.json",
    "master": OFFICIAL_DIR / "master_summary.json",
}

RUNNER_SCRIPT = Path("examples/overnight_scaleup_runner.py")
TEST_SCRIPT = Path("tests/research_rl/test_overnight_scaleup.py")

TICKET_DISTILL_RESULTS_SHA256 = "40e4fc7cceae9df97d1298ab1ed7ae9b70e1826891b2cd8736800193aa19ceb3"
STAGED_APEX_RESULTS_SHA256 = "ee73b35ac4b56fa5d77af921137833689d776fc766a2bd406c275e907df2f8fd"

# All 25 sealed prior JSON artifacts under runs/ (23 from #30/#31 + #30 ticket_tracer_distill + #31 staged_apex_pipeline).
SEALED_25_RUNS: dict[str, str] = {
    **apex_guards.SEALED_23_RUNS,
    "runs/ticket_tracer_distill/results.json": TICKET_DISTILL_RESULTS_SHA256,
    "runs/staged_apex_pipeline/results.json": STAGED_APEX_RESULTS_SHA256,
}


def verify_sealed_25_runs(*, root: Path = ROOT) -> dict[str, str]:
    """Verify all 25 sealed prior JSON artifacts match exact pinned SHA-256 digests."""
    if len(SEALED_25_RUNS) != 25:
        raise ProtocolError(f"Expected 25 sealed run digests, found {len(SEALED_25_RUNS)}")
    return blackbox_guards.protected_snapshot(root=root, history=SEALED_25_RUNS)


def overnight_source_snapshot(*, root: Path = ROOT) -> dict[str, str]:
    """Snapshot Item #32 overnight_scaleup source files."""
    paths: set[Path] = set()
    pkg = root / "research_rl/overnight_scaleup"
    if pkg.is_dir():
        paths.update(pkg.glob("*.py"))
    for rel in (RUNNER_SCRIPT, TEST_SCRIPT):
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
    """Snapshot read-only blueprint code/test directories (excluding externally updated BLUEPRINT.md)."""
    full = v1_guards.blueprint_pillars_snapshot(root=root)
    return {k: v for k, v in full.items() if k != "BLUEPRINT.md"}


def capture_integrity_baseline(*, root: Path = ROOT) -> dict[str, object]:
    """Capture full integrity baseline covering all 25 sealed runs, 77 locked sources, 4 LM docs, and prior packages."""
    return {
        "sealed_25_runs": verify_sealed_25_runs(root=root),
        "locked_77_sources": v1_guards.locked_77_sources(root=root),
        "fixed_4_corpus_docs": v1_guards.corpus_docs_snapshot(root=root),
        "blueprint_code_pillars": blueprint_code_pillars_snapshot(root=root),
        "rsi_loop_v1_sources": v1_guards.rsi_loop_source_snapshot(root=root),
        "rsi_loop_v2_sources": v2_guards.rsi_loop_v2_source_snapshot(root=root),
        "cosine_bo_sources": bo_guards.cosine_bo_source_snapshot(root=root),
        "ticket_tracer_sources": ticket_guards.ticket_tracer_source_snapshot(root=root),
        "staged_apex_sources": apex_guards.staged_apex_source_snapshot(root=root),
        "overnight_sources": overnight_source_snapshot(root=root),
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
    checks["git_diff_tracked_files"] = sorted(after_dirty)
    checks["sealed_runs_verified_count"] = len(baseline["sealed_25_runs"])  # type: ignore[arg-type]
    checks["locked_sources_verified_count"] = len(baseline["locked_77_sources"])  # type: ignore[arg-type]
    checks["fixed_corpus_docs_verified_count"] = len(baseline["fixed_4_corpus_docs"])  # type: ignore[arg-type]
    return checks


def normalize_text(text: str) -> str:
    """Canonical text normalization matching real_tasks.normalize_content."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def verify_zero_overlap_splits(splits: dict[str, tuple | list]) -> dict[str, object]:
    """Assert 100% zero ID and normalized prompt/content overlap across all named splits."""
    names = tuple(splits.keys())
    id_sets: dict[str, set[str]] = {}
    text_sets: dict[str, set[str]] = {}

    for name in names:
        items = splits[name]
        if not items:
            raise ProtocolError(f"Split '{name}' is empty")
        ids = {str(item.id) for item in items}
        if len(ids) != len(items):
            raise ProtocolError(f"Duplicate IDs inside split '{name}'")
        id_sets[name] = ids
        texts: set[str] = set()
        for item in items:
            prompt = getattr(item, "prompt", "")
            if prompt:
                texts.add(normalize_text(str(prompt)))
            content = getattr(item, "content", "")
            if content:
                texts.add(normalize_text(str(content)))
        text_sets[name] = texts

    id_overlaps: dict[str, int] = {}
    content_overlaps: dict[str, int] = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            pair_key = f"{a}/{b}"
            id_overlaps[pair_key] = len(id_sets[a] & id_sets[b])
            content_overlaps[pair_key] = len(text_sets[a] & text_sets[b])

    if any(id_overlaps.values()) or any(content_overlaps.values()):
        bad_ids = {k: v for k, v in id_overlaps.items() if v > 0}
        bad_txt = {k: v for k, v in content_overlaps.items() if v > 0}
        raise ProtocolError(
            f"Split overlap detected! id_overlaps={bad_ids}, content_overlaps={bad_txt}"
        )

    return {
        "counts": {name: len(splits[name]) for name in names},
        "id_overlaps": id_overlaps,
        "normalized_content_overlaps": content_overlaps,
        "zero_overlap_verified": True,
    }


def _path_key(path: Path) -> str:
    name = os.path.normpath(os.path.abspath(path))
    return name.casefold() if sys.platform == "darwin" else name


def _identity(info: os.stat_result) -> tuple[int, int]:
    return (info.st_dev, info.st_ino)


def validate_overnight_output(path: Path | str, *, formal: bool, root: Path = ROOT) -> Path:
    """Validate output path never touches any of the 25 sealed runs or unauthorized workspace paths."""
    original = Path(path).absolute()
    destination = original.resolve()
    info = original.stat() if original.exists() else None
    keys = {_path_key(original), _path_key(destination)}

    for rel in SEALED_25_RUNS:
        protected = root / rel
        if (
            keys.intersection((_path_key(protected), _path_key(protected.resolve())))
            or (info is not None and protected.exists() and _identity(info) == _identity(protected.stat()))
        ):
            raise ProtocolError(f"Output path touches sealed run artifact: {rel}")

    allowed_official = {_path_key(root / p) for p in OFFICIAL_FILES.values()}
    workspace = Path(_path_key(root.resolve()))

    if keys.intersection(allowed_official) and not formal:
        raise ProtocolError(f"Official output path {original} is reserved for formal runs")
    if any(Path(name).is_relative_to(workspace) and name not in allowed_official for name in keys):
        raise ProtocolError(
            f"Only official runs/overnight_scaleup/*.json reports may be written inside workspace; got {original}"
        )
    if original.is_symlink():
        raise ProtocolError(f"Output path must not be a symlink: {original}")
    return destination


def validate_export_dir(path: Path | str, *, formal: bool, root: Path = ROOT) -> Path:
    """Validate exported_student_v2 directory is either official or outside workspace."""
    original = Path(path).absolute()
    destination = original.resolve()
    if original.is_symlink():
        raise ProtocolError(f"Export directory must not be a symlink: {original}")
    keys = {_path_key(original), _path_key(destination)}
    official_dir = _path_key(root / OFFICIAL_EXPORT_DIR)
    workspace = Path(_path_key(root.resolve()))
    if official_dir in keys and not formal:
        raise ProtocolError("Official export dir runs/overnight_scaleup/exported_student_v2 is reserved for formal runs")
    if any(Path(name).is_relative_to(workspace) and name != official_dir for name in keys):
        raise ProtocolError(f"Only official export dir may be written inside workspace; got {original}")
    return destination


def publish_overnight_json(
    original: Path | str,
    result: dict,
    *,
    formal: bool,
    baseline: dict[str, object],
    root: Path = ROOT,
) -> Path:
    """Atomically publish JSON with 0o644 permissions after verifying all 25 sealed runs & repo invariants."""
    destination = validate_overnight_output(original, formal=formal, root=root)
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
