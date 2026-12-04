"""Provenance checks and no-clobber publication for the second Qwen experiment."""

import json
import os
from pathlib import Path
import re
import stat
import sys
from uuid import uuid4

from research_rl.blackbox_tlc_nsr import guards as predecessor


ROOT = predecessor.ROOT
MODEL_LOCK = predecessor.MODEL_LOCK
ProtocolError = predecessor.ProtocolError
file_lock = predecessor.file_lock
sha256 = predecessor.sha256
HISTORY_16 = predecessor.HISTORY
BLACKBOX_OUTPUT = predecessor.OFFICIAL_OUTPUT.as_posix()
OFFICIAL_OUTPUT = Path("runs/real_opt_watchdog/results.json")
BENCHMARK = Path("examples/real_opt_watchdog_benchmark.py")
TESTS = Path("tests/research_rl/test_real_opt_watchdog.py")
_SHA = re.compile(r"[0-9a-f]{64}\Z")


def read_object(path):
    def object_no_duplicate(pairs):
        values = dict(pairs)
        if len(values) != len(pairs):
            raise ValueError("duplicate JSON key")
        return values

    def reject_nonfinite(value):
        raise ValueError(f"nonfinite JSON constant {value}")

    try:
        value = json.loads(path.read_text(), object_pairs_hook=object_no_duplicate, parse_constant=reject_nonfinite)
        if not isinstance(value, dict):
            raise ValueError("expected a JSON object")
        return value
    except (OSError, ValueError) as error:
        raise ProtocolError(f"无法读取可信协调记录 {path}: {error}") from error


def accepted_history(coord_dir, *, root=ROOT, expected_history=HISTORY_16,
                     predecessor_sources=predecessor.source_snapshot):
    """Require an external, pinned acceptance before any real-model residency."""
    coord_dir = Path(coord_dir).resolve()
    if coord_dir.is_relative_to(root.resolve()):
        raise ProtocolError("可信验收目录须在项目外")
    old = read_object(coord_dir / "predecessor-16.json")
    if old != expected_history:
        raise ProtocolError("历史十六份清单与预钉值不一致")
    handoff = coord_dir / "blackbox-accepted.json"
    accepted = read_object(handoff)
    result = accepted.get("results_sha256")
    sources = accepted.get("source_sha256")
    exit_code = accepted.get("formal_exit_code")
    if (type(exit_code) is not int or exit_code != 0
            or accepted.get("independent_seed0_verified") is not True
            or accepted.get("ties_verified") is not True
            or not isinstance(result, str) or not _SHA.fullmatch(result)
            or not isinstance(sources, dict) or not sources):
        raise ProtocolError("验收记录缺少成功退出、独立种子 0、TIES，或可信 SHA-256")
    if predecessor_sources(root) != sources:
        raise ProtocolError("前序源码与已独立验收的固定清单不同")
    history = {**old, BLACKBOX_OUTPUT: result}
    return predecessor.protected_snapshot(root=root, history=history), accepted


def source_snapshot(root=ROOT):
    tracked = {str(BENCHMARK), str(TESTS), "research_rl/__init__.py",
               "research_rl/wild_path_lab/tri_hybrid_opt.py",
               "research_rl/wild_path_lab/optimizer_accounting.py",
               "research_rl/optim_lab/__init__.py", "research_rl/optim_lab/baselines.py",
               "research_rl/optim_lab/memory_audit.py"}
    tracked.update(str(path.relative_to(root)) for path in (root / "research_rl/real_opt_watchdog").glob("*.py"))
    tracked.update(str(path.relative_to(root)) for path in (root / "tests/research_rl").glob("test_real_opt_watchdog*.py"))
    # The previous source seal includes the runtime, tokenizer, tasks and guards used here.
    return {**predecessor.source_snapshot(root), **{name: sha256(root / name) for name in sorted(tracked)}}


def _path_key(path):
    name = os.path.normpath(os.path.abspath(path))
    return name.casefold() if sys.platform == "darwin" else name


def _identity(info):
    return (info.st_dev, info.st_ino)


def validate_output(path, *, formal, history, root=ROOT):
    original = Path(path).absolute()
    try:
        destination = original.resolve()
        info = original.stat() if original.exists() else None
        keys = {_path_key(original), _path_key(destination)}
        for relative in history:
            protected = root / relative
            if (keys.intersection((_path_key(protected), _path_key(protected.resolve())))
                    or (info is not None and protected.exists()
                        and _identity(info) == _identity(protected.stat()))):
                raise ProtocolError(f"输出路径触及受保护结果 {relative}")
        official = _path_key(root / OFFICIAL_OUTPUT)
        workspace = Path(_path_key(root.resolve()))
        if official in keys and (keys != {official} or not formal):
            raise ProtocolError("正式路径只接受完整正式报告的直接发布")
        if any(Path(name).is_relative_to(workspace) and name != official for name in keys):
            raise ProtocolError("项目内唯一允许的输出是完整正式报告")
        if original.is_symlink() or destination.exists():
            raise ProtocolError(f"输出已存在或是符号链接 {original}")
        return destination
    except (OSError, RuntimeError) as error:
        if isinstance(error, ProtocolError):
            raise
        raise ProtocolError(f"无法验证输出路径 {original}") from error


def publish_result(original, destination, result, *, formal, history, verify, root=ROOT):
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2).encode() + b"\n"
    publish_file(original, destination, lambda stream: stream.write(payload), formal=formal,
                 history=history, verify=verify, root=root)


def publish_file(original, destination, write, *, formal, history, verify, root=ROOT):
    """Commit a complete artifact atomically using a same-directory, no-replace link."""
    options = dict(formal=formal, history=history, root=root)
    if validate_output(original, **options) != destination:
        raise ProtocolError("输出路径在运行中变化")
    destination.parent.mkdir(parents=True, exist_ok=True)
    directory = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    pending = f".{destination.name}.{uuid4().hex}.tmp"
    created = False
    try:
        descriptor = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=directory)
        created = True
        with os.fdopen(descriptor, "wb") as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        verify()
        current = os.fstat(directory)
        if (not stat.S_ISDIR(current.st_mode) or _identity(current) != _identity(destination.parent.stat())
                or validate_output(original, **options) != destination):
            raise ProtocolError("输出路径在原子提交前变化")
        os.link(pending, destination.name, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
        os.fsync(directory)
    finally:
        if created:
            os.unlink(pending, dir_fd=directory)
        os.close(directory)


def verify_history(history, *, root=ROOT):
    return predecessor.protected_snapshot(root=root, history=history)
