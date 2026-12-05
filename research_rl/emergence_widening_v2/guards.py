"""Repository integrity guards for Item #34 (all 35 prior sealed JSONs, 77 locked sources, 4 LM docs)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
from uuid import uuid4

from research_rl.blackbox_tlc_nsr import guards as blackbox_guards
from research_rl.emergence_widening_ticket import guards as v1_guards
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

OFFICIAL_DIR = Path("runs/emergence_widening_v2")
OFFICIAL_RESULTS_PATH = OFFICIAL_DIR / "results.json"

ITEM_33_RUN: dict[str, str] = {
    "runs/emergence_widening_ticket/results.json": "68d911591da33b665ab52fbdb9b6a7599b3122cfd5e899711203d3946058df63",
}

# 30 pinned runs from #31/#32 + Item #33 sealed run = 31 explicitly pinned runs.
SEALED_31_RUNS: dict[str, str] = {
    **v1_guards.SEALED_30_RUNS,
    **ITEM_33_RUN,
}


def verify_sealed_31_runs(*, root: Path = ROOT) -> dict[str, str]:
    """Verify all 31 pinned prior sealed JSON artifacts (including Item #33) match exact SHA-256 digests."""
    if len(SEALED_31_RUNS) != 31:
        raise ProtocolError(f"Expected 31 sealed run digests, found {len(SEALED_31_RUNS)}")
    return blackbox_guards.protected_snapshot(root=root, history=SEALED_31_RUNS)


def snapshot_all_prior_run_jsons(*, root: Path = ROOT) -> dict[str, str]:
    """Snapshot every existing JSON under runs/ (all 35 prior JSONs) excluding our own official v2 output."""
    runs_dir = root / "runs"
    if not runs_dir.is_dir():
        return {}
    own_rel = str(OFFICIAL_RESULTS_PATH)
    snap: dict[str, str] = {}
    for p in sorted(runs_dir.rglob("*.json")):
        rel = str(p.relative_to(root))
        if rel == own_rel:
            continue
        snap[rel] = sha256(p)
    return snap


def snapshot_v1_package(*, root: Path = ROOT) -> dict[str, str]:
    """Snapshot Item #33 source package & benchmark script to guarantee zero V1 modification."""
    snap: dict[str, str] = {}
    v1_dir = root / "research_rl" / "emergence_widening_ticket"
    if v1_dir.is_dir():
        for p in sorted(v1_dir.rglob("*.py")):
            snap[str(p.relative_to(root))] = sha256(p)
    for extra in (
        "examples/emergence_widening_benchmark.py",
        "tests/research_rl/test_emergence_widening_ticket.py",
    ):
        ep = root / extra
        if ep.is_file():
            snap[extra] = sha256(ep)
    return snap


def capture_integrity_baseline(*, root: Path = ROOT) -> dict[str, object]:
    """Capture full integrity baseline covering all 35 prior runs, Item #33 sources, 77 locked sources, 4 LM docs."""
    base = overnight_guards.capture_integrity_baseline(root=root)
    base["sealed_31_runs"] = verify_sealed_31_runs(root=root)
    base["all_prior_run_jsons"] = snapshot_all_prior_run_jsons(root=root)
    base["v1_package_files"] = snapshot_v1_package(root=root)
    return base


def assert_integrity_unchanged(
    baseline: dict[str, object],
    *,
    root: Path = ROOT,
) -> dict[str, object]:
    """Verify none of the protected assets changed and git diff --name-only is completely empty."""
    checks = overnight_guards.assert_integrity_unchanged(
        {
            k: v
            for k, v in baseline.items()
            if k not in ("sealed_31_runs", "all_prior_run_jsons", "v1_package_files")
        },
        root=root,
    )
    current_31 = verify_sealed_31_runs(root=root)
    if current_31 != baseline["sealed_31_runs"]:
        raise ProtocolError("Integrity check failed: sealed_31_runs changed during execution")
    current_all = snapshot_all_prior_run_jsons(root=root)
    if current_all != baseline["all_prior_run_jsons"]:
        raise ProtocolError("Integrity check failed: prior runs/*.json changed during execution")
    current_v1 = snapshot_v1_package(root=root)
    if current_v1 != baseline["v1_package_files"]:
        raise ProtocolError("Integrity check failed: Item #33 files changed during execution")
    checks["sealed_31_runs"] = True
    checks["all_prior_run_jsons"] = True
    checks["v1_package_unchanged"] = True
    checks["sealed_31_verified_count"] = len(current_31)
    checks["all_prior_run_jsons_verified_count"] = len(current_all)
    checks["v1_files_verified_count"] = len(current_v1)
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

    for rel in SEALED_31_RUNS:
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
