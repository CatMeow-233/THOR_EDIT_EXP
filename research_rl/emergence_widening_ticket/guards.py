"""Repository integrity guards (all prior sealed runs, 77 locked sources, 4 LM docs), zero-overlap & atomic 0644 publish."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
from uuid import uuid4

from research_rl.blackbox_tlc_nsr import guards as blackbox_guards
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

OFFICIAL_DIR = Path("runs/emergence_widening_ticket")
OFFICIAL_RESULTS_PATH = OFFICIAL_DIR / "results.json"

OVERNIGHT_5_RUNS: dict[str, str] = {
    "runs/overnight_scaleup/cosine_bo_long.json": "2cc448211b2e61f6f1a1294163735e27a1979ff2a30762c219925aacc5454c8d",
    "runs/overnight_scaleup/master_summary.json": "579a814915c9d69561388f26d183dd7ace67f7501e209622e13132a22c5ee585",
    "runs/overnight_scaleup/rsi_v2_harder_c.json": "400969243fe0aa46681daa91fddade4a2545e31d8e71520ecdeb473b7389baf7",
    "runs/overnight_scaleup/staged_apex_long.json": "f8ffab31fd2dbec5270d979a459c8e7f14838663c3f02de9b08086403d44631a",
    "runs/overnight_scaleup/ticket_distill_long.json": "82e17269aa66fa72e6ff722539a40b267ecc9ab88eb2bb12bdab0ecd5d0ff548",
}

# 25 sealed runs from #31 + 5 sealed overnight_scaleup runs from #32 = 30 pinned runs.
SEALED_30_RUNS: dict[str, str] = {
    **overnight_guards.SEALED_25_RUNS,
    **OVERNIGHT_5_RUNS,
}


def verify_sealed_30_runs(*, root: Path = ROOT) -> dict[str, str]:
    """Verify all 30 pinned prior sealed JSON artifacts match exact SHA-256 digests."""
    if len(SEALED_30_RUNS) != 30:
        raise ProtocolError(f"Expected 30 sealed run digests, found {len(SEALED_30_RUNS)}")
    return blackbox_guards.protected_snapshot(root=root, history=SEALED_30_RUNS)


def snapshot_all_prior_run_jsons(*, root: Path = ROOT) -> dict[str, str]:
    """Snapshot every existing JSON under runs/ excluding our own official output."""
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


def capture_integrity_baseline(*, root: Path = ROOT) -> dict[str, object]:
    """Capture full integrity baseline covering all prior runs, 77 locked sources, 4 LM docs, and prior packages."""
    base = overnight_guards.capture_integrity_baseline(root=root)
    base["sealed_30_runs"] = verify_sealed_30_runs(root=root)
    base["all_prior_run_jsons"] = snapshot_all_prior_run_jsons(root=root)
    return base


def assert_integrity_unchanged(
    baseline: dict[str, object],
    *,
    root: Path = ROOT,
) -> dict[str, object]:
    """Verify none of the protected assets changed and no tracked files were modified."""
    checks = overnight_guards.assert_integrity_unchanged(
        {k: v for k, v in baseline.items() if k not in ("sealed_30_runs", "all_prior_run_jsons")},
        root=root,
    )
    current_30 = verify_sealed_30_runs(root=root)
    if current_30 != baseline["sealed_30_runs"]:
        raise ProtocolError("Integrity check failed: sealed_30_runs changed during execution")
    current_all = snapshot_all_prior_run_jsons(root=root)
    if current_all != baseline["all_prior_run_jsons"]:
        raise ProtocolError("Integrity check failed: prior runs/*.json changed during execution")
    checks["sealed_30_runs"] = True
    checks["all_prior_run_jsons"] = True
    checks["sealed_30_verified_count"] = len(current_30)
    checks["all_prior_run_jsons_verified_count"] = len(current_all)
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

    for rel in SEALED_30_RUNS:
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
