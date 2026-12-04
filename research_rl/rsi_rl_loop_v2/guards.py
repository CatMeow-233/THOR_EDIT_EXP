"""Provenance, integrity verification (all 20 sealed runs incl. V1), and atomic publication for V2."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
from uuid import uuid4

from research_rl.blackbox_tlc_nsr import guards as blackbox_guards
from research_rl.rsi_rl_loop import guards as v1_guards

ROOT = v1_guards.ROOT
MODEL_LOCK = v1_guards.MODEL_LOCK
ProtocolError = v1_guards.ProtocolError
file_lock = v1_guards.file_lock
sha256 = v1_guards.sha256

OFFICIAL_OUTPUT_V2 = Path("runs/rsi_rl_loop_v2/results.json")
OFFICIAL_AI_JUDGE_OUTPUT_V2 = Path("runs/rsi_rl_loop_v2/ai_judge_results.json")
BENCHMARK_V2 = Path("examples/rsi_rl_v2_benchmark.py")
AI_JUDGE_CLI_V2 = Path("examples/rsi_rl_v2_ai_judge_step.py")
TESTS_V2 = Path("tests/research_rl/test_rsi_loop_v2.py")

V1_OFFICIAL_RUN_SHA256 = "27091600d96adfbb54d25158de5728ac6da259d2da36e24ca6ab609f1e1eba2a"

# All 20 sealed prior JSON artifacts under runs/ (19 prior + V1 rsi_rl_loop/results.json).
SEALED_20_RUNS = {
    **v1_guards.SEALED_19_RUNS,
    "runs/rsi_rl_loop/results.json": V1_OFFICIAL_RUN_SHA256,
}


def verify_sealed_20_runs(*, root: Path = ROOT) -> dict[str, str]:
    """Verify all 20 sealed prior JSON results (incl. V1) match exact pinned SHA-256 digests."""
    return blackbox_guards.protected_snapshot(root=root, history=SEALED_20_RUNS)


def rsi_loop_v2_source_snapshot(*, root: Path = ROOT) -> dict[str, str]:
    """Snapshot the newly created V2 RSI-RL loop source files."""
    paths: set[Path] = set()
    pkg = root / "research_rl/rsi_rl_loop_v2"
    if pkg.is_dir():
        paths.update(pkg.glob("*.py"))
    for rel in (BENCHMARK_V2, AI_JUDGE_CLI_V2, TESTS_V2):
        p = root / rel
        if p.is_file():
            paths.add(p)
    return {str(p.relative_to(root)): sha256(p) for p in sorted(paths)}


def capture_integrity_baseline_v2(*, root: Path = ROOT) -> dict[str, dict[str, str]]:
    """Capture full integrity baseline covering all 20 sealed runs, V1 package, 77 sources, 4 docs."""
    return {
        "sealed_20_runs": verify_sealed_20_runs(root=root),
        "locked_77_sources": v1_guards.locked_77_sources(root=root),
        "fixed_4_corpus_docs": v1_guards.corpus_docs_snapshot(root=root),
        "blueprint_pillars": v1_guards.blueprint_pillars_snapshot(root=root),
        "rsi_loop_v1_sources": v1_guards.rsi_loop_source_snapshot(root=root),
        "rsi_loop_v2_sources": rsi_loop_v2_source_snapshot(root=root),
    }


def assert_integrity_unchanged_v2(
    baseline: dict[str, dict[str, str]],
    *,
    root: Path = ROOT,
) -> dict[str, bool]:
    """Verify none of the protected assets changed during execution."""
    current = capture_integrity_baseline_v2(root=root)
    checks: dict[str, bool] = {}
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


def validate_output_v2(
    path: Path | str,
    *,
    formal: bool,
    allow_ai_judge: bool = False,
    root: Path = ROOT,
) -> Path:
    """Validate that output never touches any of the 20 sealed runs or non-official workspace files."""
    original = Path(path).absolute()
    destination = original.resolve()
    info = original.stat() if original.exists() else None
    keys = {_path_key(original), _path_key(destination)}
    for rel in SEALED_20_RUNS:
        protected = root / rel
        if (
            keys.intersection((_path_key(protected), _path_key(protected.resolve())))
            or (info is not None and protected.exists() and _identity(info) == _identity(protected.stat()))
        ):
            raise ProtocolError(f"Output path touches sealed run artifact: {rel}")

    official_bench = _path_key(root / OFFICIAL_OUTPUT_V2)
    official_judge = _path_key(root / OFFICIAL_AI_JUDGE_OUTPUT_V2)
    workspace = Path(_path_key(root.resolve()))

    allowed_in_workspace: set[str] = set()
    if formal and not allow_ai_judge:
        allowed_in_workspace.add(official_bench)
    if formal and allow_ai_judge:
        allowed_in_workspace.add(official_judge)

    if official_bench in keys and (keys != {official_bench} or not formal or allow_ai_judge):
        raise ProtocolError(
            "Official output path runs/rsi_rl_loop_v2/results.json is reserved for formal 5-arm V2 runs"
        )
    if official_judge in keys and (keys != {official_judge} or not formal or not allow_ai_judge):
        raise ProtocolError(
            "Official output path runs/rsi_rl_loop_v2/ai_judge_results.json is reserved for formal Arm 5 runs"
        )
    if any(Path(name).is_relative_to(workspace) and name not in allowed_in_workspace for name in keys):
        raise ProtocolError(
            "Only official formal V2 reports may be written inside the workspace; "
            "use an external path (e.g. /tmp/...) for quick/dev/smoke outputs."
        )
    if original.is_symlink():
        raise ProtocolError(f"Output path must not be a symlink: {original}")
    return destination


def publish_result_v2(
    original: Path | str,
    destination: Path,
    result: dict,
    *,
    formal: bool,
    baseline: dict[str, dict[str, str]],
    allow_ai_judge: bool = False,
    root: Path = ROOT,
) -> Path:
    """Atomically publish V2 JSON result after verifying all 20 sealed runs & integrity invariants."""
    if validate_output_v2(original, formal=formal, allow_ai_judge=allow_ai_judge, root=root) != destination:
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
        assert_integrity_unchanged_v2(baseline, root=root)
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
