"""History integrity, exclusive output publication and shared formal CPU lock."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
from time import perf_counter
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[2]
OFFICIAL = Path("runs/failure_driven_seq/results.json")
PROTECTED_OTHER = Path("runs/hutter_nlu/results.json")
LOCK_PATH = Path("/tmp/thor-failure-seq-hutter-formal.lock")
HISTORICAL_SHA256 = {
    "runs/se_minimal/se_benchmark_results.json": "e3c1d5f2cd6f78f05ab795873a1f2fd650f74c786f78815d4728297df547aa55",
    "runs/core_algo_suite/results.json": "5cea2298b265f3dba88c094b4909415449ea8daacf39c32c2a7ad62c6328e247",
    "runs/synthesis_v2/results.json": "4f65f9eafe7b2d47b23d3ac59b97804293a02eb64c7dfaaded8d8ad4f99b1bd1",
    "runs/v2_followup/results.json": "a5d644a926796573f41928e3e7ee4ad61211ee92c5390445520bc895d46814bc",
    "runs/v3_bio_transfer/results.json": "839d7217c39c58208704d52c820f4de2c9ca0a8809550d5504fe00e5174877ed",
    "runs/fast_matmul/results.json": "2d00ca3112495995a27c298f7cfce556a0414f83cfd9d9639d4723ce97dd7297",
    "runs/efficient_train/results.json": "bd8f4fac99861f74d3d46e4c6244652a039d5b62954961550d74b71c4e0930fd",
    "runs/learned_lowmem_optim/results.json": "18e28d183e85c979a1c1e9d3add48dfbd8dffdd1d23e73948fbbe15f82e3f5a3",
    "runs/stabilizer_ufr/results.json": "668a13d7e025fcd5140b9844fd9762f60c5988d766d73183f5e1c514f7340780",
    "runs/forward_only/results.json": "d134f01b68c2ab14d66af9858dab2cdaa54b74454b66cc3d5f6880503b6fdf07",
    "runs/lottery_ternary/results.json": "6f15240a9f6c3778715653198f7928e974cd9708403b179050afe24068db06be",
    "runs/echo_replay/results.json": "116b43a4e0d1db4687500d542ff49c4f4783a7c45068a29cc3aa38012e412034",
    "runs/tlc_rote_sparc/results.json": "4e48831001878338fc70bb8a6d28d0e1cf5d4d6ab37335c6d4fc74fc27033a6f",
}


class GuardError(RuntimeError):
    """A benchmark invariant failed before publication."""


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def history_snapshot(stage, *, root=ROOT, expected=HISTORICAL_SHA256):
    actual = {}
    for name, digest in expected.items():
        try:
            observed = sha256_file(root / name)
        except OSError as error:
            raise GuardError(f"{stage}无法读取历史文件 {name}") from error
        if observed != digest:
            raise GuardError(f"{stage}历史文件 SHA-256 不符 {name}，实测为 {observed}")
        actual[name] = observed
    return actual


def identity(path):
    try:
        info = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return info.st_dev, info.st_ino


def name_key(name):
    return str(name).casefold() if sys.platform == "darwin" else str(name)


def aliases(path, resolved, protected):
    if name_key(path) == name_key(protected) or name_key(resolved) == name_key(protected.resolve()):
        return True
    existing = identity(path)
    if existing is not None and existing == identity(protected):
        return True
    parent = identity(resolved.parent)
    return (parent is not None and parent == identity(protected.parent)
            and name_key(resolved.name) == name_key(protected.name))


def validate_output(destination, *, formal, root=ROOT, expected=HISTORICAL_SHA256):
    path = Path(destination).absolute()
    resolved = path.resolve()
    for name in (*expected, PROTECTED_OTHER, LOCK_PATH):
        if aliases(path, resolved, root / name):
            raise GuardError(f"输出路径与保护目标重合 {name}")
    if not formal and aliases(path, resolved, root / OFFICIAL):
        raise GuardError("正式结果只允许三种子正式 CPU 模式发布")
    if path.is_symlink() or resolved.exists():
        raise GuardError(f"输出须为全新文件 {path}")
    return resolved


@contextmanager
def formal_lock(*, path=LOCK_PATH):
    """Hold the same persistent inode as the other project for the entire run."""
    descriptor = os.open(path, os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW, 0o600)
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise GuardError("正式计时锁必须是常规文件")
        wait = perf_counter()
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        waited = perf_counter() - wait
        if identity(path) != (before.st_dev, before.st_ino):
            raise GuardError("正式计时锁 inode 在等待期间发生变化")
        yield {"path": str(path), "st_dev": before.st_dev, "st_ino": before.st_ino, "wait_seconds": waited}
    finally:
        os.close(descriptor)


def atomic_publish(destination, resolved, payload, *, formal, root=ROOT, expected=HISTORICAL_SHA256):
    encoded = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False).encode() + b"\n"
    resolved.parent.mkdir(parents=True, exist_ok=True)
    directory = os.open(resolved.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    temporary = f".{resolved.name}.{uuid4().hex}.tmp"
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            history_snapshot("发布前", root=root, expected=expected)
            pinned = os.fstat(directory)
            current = validate_output(destination, formal=formal, root=root, expected=expected)
            if current != resolved or (pinned.st_dev, pinned.st_ino) != identity(resolved.parent):
                raise GuardError("输出目录在原子发布前被更换")
            # The public filename appears atomically, and a concurrently created target wins.
            os.link(temporary, resolved.name, src_dir_fd=directory, dst_dir_fd=directory)
        finally:
            os.unlink(temporary, dir_fd=directory)
    finally:
        os.close(directory)
