"""Publication, provenance, and device-isolation checks for the Qwen experiment."""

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

from research_rl.wild_path_lab.guards import HISTORY as SEALED_HISTORY


ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_OUTPUT = Path("runs/blackbox_tlc_nsr/results.json")
BENCHMARK = Path("examples/blackbox_tlc_nsr_benchmark.py")
TESTS = Path("tests/research_rl/test_blackbox_tlc_nsr.py")
MODEL_LOCK = Path("/tmp/thor-blackbox-tlc-qwen-model.lock")
PREVIOUS_FORMAL_LOCK = Path("/tmp/thor-failure-seq-hutter-formal.lock")
HISTORY = {
    **SEALED_HISTORY,
    "runs/failure_driven_seq/results.json": "6ab2b8b6e310279349b79640a9b16974e1db84a182d010e69abe460df0c294b9",
    "runs/hutter_nlu/results.json": "b2a2fd6e063e31e3ea5168892bba83d9999ebf1ccb2c70051d7f3e749a8e9c31",
    "runs/wild_path_lab/results.json": "6eb101bba21e5b959a906eee64694e0b739cc5e483ad9046566c04f0c5fdf394",
}


class ProtocolError(RuntimeError):
    """The experiment cannot produce attributable evidence."""


def sha256(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def protected_snapshot(*, root=ROOT, history=HISTORY):
    snapshot = {}
    for relative, expected in history.items():
        try:
            actual = sha256(root / relative)
        except OSError as error:
            raise ProtocolError(f"无法读取历史结果 {relative}") from error
        if actual != expected:
            raise ProtocolError(f"历史结果 SHA-256 不符 {relative}，实际 {actual}")
        snapshot[relative] = actual
    return snapshot


def source_snapshot(root=ROOT):
    package = root / "research_rl/blackbox_tlc_nsr"
    paths = {root / BENCHMARK, root / TESTS, root / "research_rl/__init__.py",
             root / "research_rl/wild_path_lab/guards.py", root / "research_rl/tlc_rote_sparc/guards.py",
             root / "research_rl/hutter_nlu/pretrained.py", root / "research_rl/hutter_nlu/guards.py",
             root / "research_rl/forward_only/guards.py",
             root / "verl/trainer/ppo/core_algos.py", root / "verl/utils/torch_functional.py"}
    paths.update(package.glob("*.py"))
    for name in ("core", "rollout", "trainers", "rewards", "utils", "optim", "state", "models"):
        paths.update((root / "research_rl" / name).rglob("*.py"))
    return {str(path.relative_to(root)): sha256(path) for path in sorted(paths)}


def _path_key(path):
    name = os.path.normpath(os.path.abspath(path))
    return name.casefold() if sys.platform == "darwin" else name


def _identity(info):
    return info.st_dev, info.st_ino


def _existing(path):
    try:
        return path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None


def validate_output(path, *, formal, root=ROOT, history=HISTORY):
    original = Path(path).absolute()
    protected = tuple(history) + (() if formal else (OFFICIAL_OUTPUT,))
    try:
        destination = original.resolve()
        info = _existing(original)
        if info is not None and not stat.S_ISREG(info.st_mode):
            raise ProtocolError("输出路径须为普通文件")
        for relative in protected:
            old = root / relative
            old_info = _existing(old)
            if (_path_key(original) == _path_key(old)
                    or _path_key(destination) == _path_key(old.resolve())
                    or (info is not None and old_info is not None and _identity(info) == _identity(old_info))):
                raise ProtocolError(f"输出路径触及受保护文件 {relative}")
        workspace = Path(_path_key(root.resolve()))
        approved = Path(_path_key(root / OFFICIAL_OUTPUT))
        names = {Path(_path_key(name)) for name in (original, destination)}
        if approved in names and names != {approved}:
            raise ProtocolError("正式发布路径不可经符号链接重定向")
        if any(name.is_relative_to(workspace) and (name != approved or not formal) for name in names):
            raise ProtocolError("项目内唯一允许的输出是完整正式结果，开发输出请使用项目外目录")
    except (OSError, RuntimeError) as error:
        if isinstance(error, ProtocolError):
            raise
        raise ProtocolError(f"无法验证输出路径 {original}") from error
    return destination


@contextmanager
def file_lock(path):
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        start = perf_counter()
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or _identity(info) != _identity(path.stat()):
            raise ProtocolError(f"锁路径没有指向持有的普通文件 {path}")
        yield {"path": str(path), "wait_seconds": perf_counter() - start,
               "inode": info.st_ino, "device": info.st_dev}
    finally:
        os.close(descriptor)


def publish_result(original, destination, result, *, formal, history_before, sources_before,
                   root=ROOT, history=HISTORY):
    options = {"formal": formal, "root": root, "history": history}
    if validate_output(original, **options) != destination:
        raise ProtocolError("输出路径在运行期间发生变化")
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2).encode() + b"\n"
    destination.parent.mkdir(parents=True, exist_ok=True)
    directory = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    pending = f".{destination.name}.{uuid4().hex}.tmp"
    created = False
    try:
        descriptor = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=directory)
        created = True
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if (protected_snapshot(root=root, history=history) != history_before
                or source_snapshot(root) != sources_before):
            raise ProtocolError("源文件或历史结果在运行期间发生变化")
        if (validate_output(original, **options) != destination
                or _identity(os.fstat(directory)) != _identity(destination.parent.stat())):
            raise ProtocolError("输出路径在原子发布前发生变化")
        # A raced final-component link would be replaced, never dereferenced.
        os.replace(pending, destination.name, src_dir_fd=directory, dst_dir_fd=directory)
        created = False
        os.fsync(directory)
    finally:
        if created:
            os.unlink(pending, dir_fd=directory)
        os.close(directory)

