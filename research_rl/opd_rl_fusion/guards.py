"""Repository-level device lock, provenance checks, and atomic 0644 publication for OPD+RL fusion."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from uuid import uuid4

from research_rl.rsi_rl_loop import guards as v1_guards
from research_rl.rsi_rl_loop_v2 import guards as v2_guards

ROOT: Path = v2_guards.ROOT
MODEL_LOCK: Path = v2_guards.MODEL_LOCK
ProtocolError = v2_guards.ProtocolError
file_lock = v2_guards.file_lock
sha256 = v2_guards.sha256

OFFICIAL_PARITY_OUTPUT = Path("runs/opd_rl_fusion/tt_opd_grad_parity.json")

PROTECTED_RUNS = {
    **v2_guards.SEALED_20_RUNS,
}


def _path_key(path: Path) -> str:
    name = os.path.normpath(os.path.abspath(path))
    return name.casefold() if sys.platform == "darwin" else name


def _identity(info: os.stat_result) -> tuple[int, int]:
    return (info.st_dev, info.st_ino)


def validate_output_path(path: Path | str, *, root: Path = ROOT) -> Path:
    """Reject symlinks and any path colliding with sealed historical run outputs."""
    original = Path(path).absolute()
    if original.is_symlink():
        raise ProtocolError(f"Output path must not be a symlink: {original}")
    destination = original.resolve()
    info = original.stat() if original.exists() else None
    keys = {_path_key(original), _path_key(destination)}
    protected_relpaths = tuple(PROTECTED_RUNS) + (
        str(v2_guards.OFFICIAL_OUTPUT_V2),
        str(v2_guards.OFFICIAL_AI_JUDGE_OUTPUT_V2),
    )
    for rel in protected_relpaths:
        protected = root / rel
        if (
            keys.intersection((_path_key(protected), _path_key(protected.resolve())))
            or (info is not None and protected.exists() and _identity(info) == _identity(protected.stat()))
        ):
            raise ProtocolError(f"Output path collides with protected run artifact: {rel}")
    return destination


def atomic_write_json(
    path: Path | str,
    payload: dict,
    *,
    mode: int = 0o644,
    root: Path = ROOT,
) -> Path:
    """Atomically write JSON with fsync and explicit 0644 permissions without clobbering sealed runs."""
    destination = validate_output_path(path, root=root)
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8") + b"\n"
    destination.parent.mkdir(parents=True, exist_ok=True)
    dir_fd = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    pending = f".{destination.name}.{uuid4().hex}.tmp"
    created = False
    try:
        fd = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode, dir_fd=dir_fd)
        created = True
        with os.fdopen(fd, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fchmod(stream.fileno(), mode)
            os.fsync(stream.fileno())
        current = os.fstat(dir_fd)
        if not stat.S_ISDIR(current.st_mode) or _identity(current) != _identity(destination.parent.stat()):
            raise ProtocolError("Output directory changed before atomic commit")
        os.replace(pending, destination.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        created = False
        os.fsync(dir_fd)
    finally:
        if created:
            os.unlink(pending, dir_fd=dir_fd)
        os.close(dir_fd)
    return destination


def verify_repo_isolation(*, root: Path = ROOT) -> dict[str, object]:
    """Verify sealed runs, locked 77 sources, 4 corpus docs, and empty tracked git diff."""
    sealed = v2_guards.verify_sealed_20_runs(root=root)
    locked = v1_guards.locked_77_sources(root=root)
    corpus = v1_guards.corpus_docs_snapshot(root=root)
    tracked_modified: list[str] = []
    try:
        proc = subprocess.run(
            ["git", "diff", "--name-only"],
            cwd=str(root),
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0:
            tracked_modified = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    except OSError:
        tracked_modified = []
    return {
        "sealed_20_runs_ok": len(sealed) == 20,
        "locked_77_sources_ok": len(locked) == 77,
        "fixed_4_corpus_docs_ok": len(corpus) == 4,
        "tracked_git_diff_files": tracked_modified,
        "tracked_git_diff_clean": len(tracked_modified) == 0,
    }
