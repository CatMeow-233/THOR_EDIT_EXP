"""Concurrency-safe repository integrity guards and MPS dtype audit for Item #45 (cross_tok_bridge).

Concurrency & isolation discipline:
  - Verifies all 31 pinned prior sealed JSON runs (`SEALED_31_RUNS`), 77 locked baseline
    source files (`locked_77_sources`), 4 fixed LM corpus docs (`fixed_4_corpus_docs`),
    and `git diff --name-only == []`.
  - NEVER scans or hardcodes total file counts under `runs/`, so parallel experiments
    writing their own isolated run directories never trigger false integrity failures.
  - Enforces atomic `0o644` JSON publishing and repo-level `MODEL_LOCK` serialization.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
from uuid import uuid4

import torch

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

OFFICIAL_DIR = Path("runs/cross_tok_bridge")
OFFICIAL_RESULTS_PATH = OFFICIAL_DIR / "results.json"

SEALED_31_RUNS: dict[str, str] = dict(v2_guards.SEALED_31_RUNS)


def verify_sealed_31_runs(*, root: Path = ROOT) -> dict[str, str]:
    """Verify all 31 explicitly pinned sealed JSON artifacts match exact SHA-256 digests."""
    if len(SEALED_31_RUNS) != 31:
        raise ProtocolError(f"Expected 31 sealed run digests, found {len(SEALED_31_RUNS)}")
    return blackbox_guards.protected_snapshot(root=root, history=SEALED_31_RUNS)


def capture_integrity_baseline(*, root: Path = ROOT) -> dict[str, object]:
    """Capture concurrent-safe integrity baseline (31 sealed runs, 77 locked sources, 4 LM docs, clean git diff)."""
    git_dirty = git_diff_tracked_files(root=root)
    if git_dirty:
        raise ProtocolError(f"Expected clean git diff before execution, found modified tracked files: {git_dirty}")
    return {
        "sealed_31_runs": verify_sealed_31_runs(root=root),
        "locked_77_sources": rsi_v1_guards.locked_77_sources(root=root),
        "fixed_4_corpus_docs": rsi_v1_guards.corpus_docs_snapshot(root=root),
        "git_diff_before": git_dirty,
    }


def assert_integrity_unchanged(
    baseline: dict[str, object],
    *,
    root: Path = ROOT,
) -> dict[str, object]:
    """Verify sealed_31_runs, locked_77_sources, fixed_4_corpus_docs, and git diff --name-only == []."""
    current_31 = verify_sealed_31_runs(root=root)
    if current_31 != baseline["sealed_31_runs"]:
        raise ProtocolError("Integrity check failed: sealed_31_runs changed during execution")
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
        "sealed_31_runs": True,
        "sealed_31_verified_count": len(current_31),
        "locked_77_sources": True,
        "locked_77_sources_verified_count": len(current_77),
        "fixed_4_corpus_docs": True,
        "fixed_4_corpus_docs_verified_count": len(current_4),
        "git_diff_tracked_files": current_diff,
        "git_diff_empty": len(current_diff) == 0,
        "runs_total_count_hardcoded": False,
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


def clear_device_cache(device: torch.device) -> None:
    """Release accelerator cache to prevent swap thrashing on unified memory."""
    if device.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()


def probe_mps_bfloat16_stability(model: torch.nn.Module, device: torch.device) -> tuple[bool, str]:
    """Verify forward + backward numerical stability of a Qwen model in bfloat16 on MPS."""
    if device.type != "mps":
        return True, "non_mps_device"
    try:
        hidden_size = int(model.config.hidden_size)
        backbone = getattr(model, "model", model)
        probe_emb = torch.randn(2, 16, hidden_size, device=device, dtype=torch.bfloat16, requires_grad=True)
        out = backbone(inputs_embeds=probe_emb, use_cache=False)
        h = out.last_hidden_state
        if not torch.isfinite(h).all().item():
            return False, "non_finite_forward_hidden_state"
        loss = h.float().pow(2).mean()
        loss.backward()
        if probe_emb.grad is None or not torch.isfinite(probe_emb.grad).all().item():
            return False, "non_finite_backward_gradient"
        del out, h, loss, probe_emb
        clear_device_cache(device)
        return True, "ok"
    except Exception as exc:  # noqa: BLE001 - explicit hardware fallback probe
        clear_device_cache(device)
        return False, f"{type(exc).__name__}: {exc}"


__all__ = [
    "MODEL_LOCK",
    "OFFICIAL_DIR",
    "OFFICIAL_RESULTS_PATH",
    "ProtocolError",
    "ROOT",
    "SEALED_31_RUNS",
    "assert_integrity_unchanged",
    "assert_zero_hooks",
    "capture_integrity_baseline",
    "clear_device_cache",
    "count_hooks",
    "file_lock",
    "git_diff_tracked_files",
    "probe_mps_bfloat16_stability",
    "publish_results_json",
    "sha256",
    "validate_output_path",
    "verify_sealed_31_runs",
    "verify_zero_overlap_splits",
]
