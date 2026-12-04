"""File integrity and publication guards for the TLC benchmark."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import stat
import sys
from time import perf_counter
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_OUTPUT = Path("runs/tlc_rote_sparc/results.json")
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
}


class ProtocolError(RuntimeError):
    """The invocation cannot provide trustworthy benchmark evidence."""


def fingerprint(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def history_snapshot(stage, *, root=ROOT, expected=HISTORICAL_SHA256):
    hashes = {}
    for relative, reference in expected.items():
        try:
            path = root / relative
            if not path.is_file():
                raise ProtocolError(f"{stage}缺少历史结果文件 {relative}")
            actual = fingerprint(path)
        except OSError as error:
            raise ProtocolError(f"{stage}无法读取历史结果 {relative}") from error
        if actual != reference:
            raise ProtocolError(f"{stage}历史结果 SHA-256 不符 {relative}（{actual}）")
        hashes[relative] = actual
    return hashes


def _identity(info):
    return info.st_dev, info.st_ino


def _path_stat(path):
    try:
        return path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None


def _name_key(path):
    key = os.path.abspath(path)
    return key.casefold() if sys.platform == "darwin" else key


def _aliases(path, resolved, info, target):
    if _name_key(path) == _name_key(target) or _name_key(resolved) == _name_key(target.resolve()):
        return True
    target_info = _path_stat(target)
    return info is not None and target_info is not None and _identity(info) == _identity(target_info)


def validate_output(destination, *, formal, root=ROOT, expected=HISTORICAL_SHA256):
    """Reject protected names, resolved aliases, and live device/inode aliases."""
    path = Path(destination).absolute()
    resolved = path.resolve()
    info = _path_stat(path)
    for relative in expected:
        if _aliases(path, resolved, info, root / relative):
            raise ProtocolError(f"输出指向受保护的历史结果 {relative}")
    if not formal and _aliases(path, resolved, info, root / OFFICIAL_OUTPUT):
        raise ProtocolError("正式结果路径要求使用正式 CPU 配置和种子 0,1,2")
    if info is not None and not stat.S_ISREG(info.st_mode):
        raise ProtocolError(f"结果路径须为普通文件 {path}")
    return resolved


def publish_result(destination, resolved, payload, *, formal, deadline=None, root=ROOT, expected=HISTORICAL_SHA256):
    """Stage and fsync the report, then revalidate and atomically replace the file."""
    options = {"formal": formal, "root": root, "expected": expected}
    if validate_output(destination, **options) != resolved:
        raise ProtocolError("输出路径在启动之后发生变化")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    directory = os.open(resolved.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    temporary = f".{resolved.name}.{uuid4().hex}.tmp"
    created = False
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
        created = True
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        history_snapshot("原子提交前", root=root, expected=expected)
        current = validate_output(destination, **options)
        if current != resolved or _identity(os.fstat(directory)) != _identity(resolved.parent.stat()):
            raise ProtocolError("输出目录或路径在原子提交前发生变化")
        if deadline is not None and perf_counter() > deadline:
            raise ProtocolError("正式运行在原子提交前超过时间上限")
        os.replace(temporary, resolved.name, src_dir_fd=directory, dst_dir_fd=directory)
        created = False
    finally:
        if created:
            os.unlink(temporary, dir_fd=directory)
        os.close(directory)
