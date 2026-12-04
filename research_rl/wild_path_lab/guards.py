"""Protect prior results and publish the benchmark report atomically."""

from contextlib import contextmanager
import fcntl
from hashlib import file_digest
import json
import os
from pathlib import Path
import stat
import sys
from time import perf_counter
from uuid import uuid4

from research_rl.tlc_rote_sparc.guards import HISTORICAL_SHA256 as PRIOR_SHA256


ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_OUTPUT = Path("runs/wild_path_lab/results.json")
HISTORY = {
    **PRIOR_SHA256,
    "runs/tlc_rote_sparc/results.json": "4e48831001878338fc70bb8a6d28d0e1cf5d4d6ab37335c6d4fc74fc27033a6f",
}
OTHER_RESULTS = (
    "runs/failure_driven_seq/results.json",
    "runs/hutter_nlu/results.json",
)
FORMAL_LOCK = Path("/tmp/thor-failure-seq-hutter-formal.lock")


class ProtocolError(RuntimeError):
    """The invocation cannot produce verifiable benchmark evidence."""


def sha256(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def protected_snapshot(stage, *, root=ROOT, history=None):
    """Check the previously pinned digests and capture both closeout results."""
    history = HISTORY if history is None else history
    snapshot = {}
    for name in (*history, *OTHER_RESULTS):
        path = root / name
        try:
            if not path.is_file():
                raise ProtocolError(f"{stage}缺少受保护文件 {name}")
            snapshot[name] = digest = sha256(path)
        except OSError as error:
            raise ProtocolError(f"{stage}无法读取受保护文件 {name}") from error
        if name in history and digest != history[name]:
            raise ProtocolError(f"{stage}历史 SHA-256 不符 {name}（{digest}）")
    return snapshot


def check_unchanged(before, after, stage):
    changed = sorted(name for name in before.keys() | after.keys() if before.get(name) != after.get(name))
    if changed:
        raise ProtocolError(f"{stage}文件指纹发生变化：{', '.join(changed)}")


def _identity(info):
    return info.st_dev, info.st_ino


def _stat_or_missing(path):
    try:
        return path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None


def _name_key(path):
    absolute = os.path.abspath(path)
    return absolute.casefold() if sys.platform == "darwin" else absolute


def _aliases(path, resolved, info, target):
    if _name_key(path) == _name_key(target) or _name_key(resolved) == _name_key(target.resolve()):
        return True
    target_info = _stat_or_missing(target)
    return info is not None and target_info is not None and _identity(info) == _identity(target_info)


def validate_output(destination, *, formal, root=ROOT, history=None):
    """Resolve paths and check every protected name, target, and inode."""
    history = HISTORY if history is None else history
    path = Path(destination).absolute()
    try:
        resolved = path.resolve()
        info = _stat_or_missing(path)
        for relative in (*history, *OTHER_RESULTS):
            if _aliases(path, resolved, info, root / relative):
                raise ProtocolError(f"输出指向受保护文件 {relative}")
        if not formal and _aliases(path, resolved, info, root / OFFICIAL_OUTPUT):
            raise ProtocolError("正式结果路径要求 CPU 三种子 0,1,2 全量运行")
    except (OSError, RuntimeError) as error:
        if isinstance(error, ProtocolError):
            raise
        raise ProtocolError(f"无法解析输出路径 {path}") from error
    if info is not None and not stat.S_ISREG(info.st_mode):
        raise ProtocolError(f"输出须为普通文件 {path}")
    return resolved


@contextmanager
def formal_lock():
    """Serialize full runs on the same persistent inode as the closeout runs."""
    descriptor = os.open(FORMAL_LOCK, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        start = perf_counter()
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        waited = perf_counter() - start
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or _identity(info) != _identity(FORMAL_LOCK.stat()):
            raise ProtocolError("正式锁路径未指向预期文件")
        yield {"wait_seconds": waited, "path": str(FORMAL_LOCK), "device": info.st_dev, "inode": info.st_ino}
    finally:
        os.close(descriptor)


def publish_result(destination, resolved, report, *, formal, before, root=ROOT, history=None):
    """Stage strict JSON, then recheck input bytes and the destination before replace."""
    options = {"formal": formal, "root": root, "history": history}
    if validate_output(destination, **options) != resolved:
        raise ProtocolError("输出路径在运行期间发生变化")
    payload = (json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    directory = os.open(resolved.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    staged = f".{resolved.name}.{uuid4().hex}.tmp"
    created = False
    try:
        descriptor = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
        created = True
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        current = protected_snapshot("原子提交前", root=root, history=history)
        check_unchanged(before, current, "原子提交前")
        if (validate_output(destination, **options) != resolved
                or _identity(os.fstat(directory)) != _identity(resolved.parent.stat())):
            raise ProtocolError("输出路径在原子提交前发生变化")
        os.replace(staged, resolved.name, src_dir_fd=directory, dst_dir_fd=directory)
        created = False
    finally:
        if created:
            os.unlink(staged, dir_fd=directory)
        os.close(directory)
