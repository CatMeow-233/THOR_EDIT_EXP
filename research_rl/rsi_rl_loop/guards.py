"""Provenance, integrity verification, and atomic publication for RSI-RL loop."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
from uuid import uuid4

from research_rl.blackbox_tlc_nsr import guards as blackbox_guards
from research_rl.real_opt_watchdog import guards as realopt_guards

ROOT = realopt_guards.ROOT
MODEL_LOCK = realopt_guards.MODEL_LOCK
ProtocolError = realopt_guards.ProtocolError
file_lock = realopt_guards.file_lock
sha256 = realopt_guards.sha256

OFFICIAL_OUTPUT = Path("runs/rsi_rl_loop/results.json")
BENCHMARK = Path("examples/rsi_rl_loop_benchmark.py")
TESTS = Path("tests/research_rl/test_rsi_loop.py")

FIXED_CORPUS_DOCS = (
    "README.md",
    "docs/research_rl/README.md",
    "docs/research_rl/DEPLOY_GPU.md",
    "docs/research_rl/API.md",
)

# All 19 sealed prior JSON artifacts under runs/ (exact pinned SHA-256 digests).
SEALED_19_RUNS = {
    **realopt_guards.HISTORY_16,
    "runs/blackbox_tlc_nsr/results.json": "6267ffd3ab74dcf65580935c55f5fa780466d485a97f1e6f855645310fe32ce2",
    "runs/real_opt_watchdog/results.json": "28b73cbb172a2d56c308d6e0f7102f8caff8138576a6b92e495fb1a9e4c61cff",
    "runs/fast_matmul/discovered_algorithms.json": "56e493ff50db426b6eea7607911f154e1523213ce62f9df9e119cd04f3387ee4",
}

BLUEPRINT_PILLAR_ROOTS = (
    "BLUEPRINT.md",
    "traditional",
    "network",
    "RL",
    "RSI",
    "tests/blueprint",
)


def verify_sealed_19_runs(*, root: Path = ROOT) -> dict[str, str]:
    """Verify all 19 prior sealed JSON results match pinned SHA-256 digests."""
    return blackbox_guards.protected_snapshot(root=root, history=SEALED_19_RUNS)


def locked_77_sources(*, root: Path = ROOT) -> dict[str, str]:
    """Snapshot all 77 locked source files from real_opt_watchdog.guards."""
    snap = realopt_guards.source_snapshot(root=root)
    if len(snap) != 77:
        raise ProtocolError(f"Expected 77 locked source files, found {len(snap)}")
    return snap


def corpus_docs_snapshot(*, root: Path = ROOT) -> dict[str, str]:
    """Snapshot the 4 fixed evaluation markdown corpora."""
    result = {}
    for rel in FIXED_CORPUS_DOCS:
        path = root / rel
        if not path.is_file():
            raise ProtocolError(f"Missing fixed evaluation corpus doc: {rel}")
        result[rel] = sha256(path)
    return result


def blueprint_pillars_snapshot(*, root: Path = ROOT) -> dict[str, str]:
    """Snapshot read-only blueprint pillars so we prove zero modification."""
    paths: list[Path] = []
    for rel in BLUEPRINT_PILLAR_ROOTS:
        target = root / rel
        if target.is_file():
            paths.append(target)
        elif target.is_dir():
            paths.extend(p for p in target.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix in {".py", ".md", ".json"})
    return {str(p.relative_to(root)): sha256(p) for p in sorted(set(paths))}


def rsi_loop_source_snapshot(*, root: Path = ROOT) -> dict[str, str]:
    """Snapshot the newly created RSI-RL loop source files."""
    paths = set()
    pkg = root / "research_rl/rsi_rl_loop"
    if pkg.is_dir():
        paths.update(pkg.glob("*.py"))
    for rel in (BENCHMARK, TESTS):
        p = root / rel
        if p.is_file():
            paths.add(p)
    return {str(p.relative_to(root)): sha256(p) for p in sorted(paths)}


def capture_integrity_baseline(*, root: Path = ROOT) -> dict[str, dict[str, str]]:
    """Capture full integrity baseline before running experiments."""
    return {
        "sealed_19_runs": verify_sealed_19_runs(root=root),
        "locked_77_sources": locked_77_sources(root=root),
        "fixed_4_corpus_docs": corpus_docs_snapshot(root=root),
        "blueprint_pillars": blueprint_pillars_snapshot(root=root),
        "rsi_loop_sources": rsi_loop_source_snapshot(root=root),
    }


def assert_integrity_unchanged(baseline: dict[str, dict[str, str]], *, root: Path = ROOT) -> dict[str, bool]:
    """Verify none of the protected assets changed during the run."""
    current = capture_integrity_baseline(root=root)
    checks = {}
    for key, before in baseline.items():
        if current[key] != before:
            raise ProtocolError(f"Integrity check failed: {key} changed during execution")
        checks[key] = True
    return checks


def _path_key(path: Path) -> str:
    name = os.path.normpath(os.path.abspath(path))
    return name.casefold() if sys.platform == "darwin" else name


def _identity(info: os.stat_result) -> tuple[int, int]:
    return (info.st_dev, info.st_ino)


def validate_output(path: Path | str, *, formal: bool, root: Path = ROOT) -> Path:
    """Validate that output never touches any protected run or non-official workspace file."""
    original = Path(path).absolute()
    destination = original.resolve()
    info = original.stat() if original.exists() else None
    keys = {_path_key(original), _path_key(destination)}
    for rel in SEALED_19_RUNS:
        protected = root / rel
        if (
            keys.intersection((_path_key(protected), _path_key(protected.resolve())))
            or (info is not None and protected.exists() and _identity(info) == _identity(protected.stat()))
        ):
            raise ProtocolError(f"Output path touches sealed run artifact: {rel}")
    official = _path_key(root / OFFICIAL_OUTPUT)
    workspace = Path(_path_key(root.resolve()))
    if official in keys and (keys != {official} or not formal):
        raise ProtocolError("Official output path runs/rsi_rl_loop/results.json is reserved for formal runs")
    if any(Path(name).is_relative_to(workspace) and name != official for name in keys):
        raise ProtocolError(
            "Only the official formal report may be written inside the workspace; "
            "use an external path (e.g. /tmp/...) for quick/dev outputs."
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
    """Atomically publish JSON result after verifying all integrity invariants."""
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
