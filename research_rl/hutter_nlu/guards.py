"""Provenance, file protection and process-level benchmark isolation."""

from contextlib import contextmanager
from datetime import datetime, timezone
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
OFFICIAL_OUTPUT = Path("runs/hutter_nlu/results.json")
OTHER_OUTPUT = Path("runs/failure_driven_seq/results.json")
FORMAL_LOCK = Path("/tmp/thor-failure-seq-hutter-formal.lock")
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

ENVIRONMENT = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "RAYON_NUM_THREADS": "1",
    "ACCELERATE_NUM_CPU_THREADS": "1",
    "TOKENIZERS_PARALLELISM": "false",
}


class ProtocolError(RuntimeError):
    """The requested invocation cannot produce valid evidence."""


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def history_snapshot(*, root=ROOT, expected=HISTORICAL_SHA256):
    actual = {name: sha256_file(root / name) for name in expected}
    if actual != expected:
        changed = [name for name in expected if actual[name] != expected[name]]
        raise ProtocolError(f"历史结果 SHA-256 不符 {changed}")
    return actual


def _identity(info):
    return info.st_dev, info.st_ino


def _name(path):
    name = os.path.abspath(path)
    return name.casefold() if sys.platform == "darwin" else name


def _alias(path, resolved, reference):
    if _name(path) == _name(reference) or _name(resolved) == _name(reference.resolve()):
        return True
    try:
        return _identity(path.stat()) == _identity(reference.stat())
    except (FileNotFoundError, NotADirectoryError):
        return False


def validate_output(destination, *, formal, root=ROOT, expected=HISTORICAL_SHA256):
    path = Path(destination).absolute()
    resolved = path.resolve()
    for name in (*expected, OTHER_OUTPUT, FORMAL_LOCK):
        if _alias(path, resolved, root / name):
            raise ProtocolError(f"输出指向受保护的文件 {name}")
    official = root / OFFICIAL_OUTPUT
    if _alias(path, resolved, official):
        if not formal or _name(path) != _name(official) or _name(resolved) != _name(official):
            raise ProtocolError("正式输出只能由正式运行写入其规范路径")
    elif Path(_name(resolved)).is_relative_to(Path(_name(root.resolve()))):
        raise ProtocolError("项目内只能写入本实验的正式结果路径")
    if path.is_symlink() or (resolved.exists() and not resolved.is_file()):
        raise ProtocolError(f"输出必须是普通文件路径 {path}")
    return resolved


@contextmanager
def exclusive_formal_lock(path=FORMAL_LOCK):
    start = perf_counter()
    with os.fdopen(os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), "rb+") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ProtocolError("正式锁必须是普通文件")
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        if _identity(info) != _identity(os.stat(path, follow_symlinks=False)):
            raise ProtocolError("正式锁文件被替换")
        yield {"path": str(path), "device": info.st_dev, "inode": info.st_ino,
               "wait_seconds": perf_counter() - start, "acquired_utc": utc_now()}


def publish(destination, resolved, data, *, formal, root=ROOT, expected=HISTORICAL_SHA256):
    options = {"formal": formal, "root": root, "expected": expected}
    if validate_output(destination, **options) != resolved:
        raise ProtocolError("输出路径发生变化")
    payload = (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    directory = os.open(resolved.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    temporary = f".{resolved.name}.{uuid4().hex}.tmp"
    created = False
    try:
        descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=directory)
        created = True
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if (validate_output(destination, **options) != resolved
                or _identity(os.fstat(directory)) != _identity(resolved.parent.stat())):
            raise ProtocolError("输出路径在提交前发生变化")
        os.replace(temporary, resolved.name, src_dir_fd=directory, dst_dir_fd=directory)
        created = False
        os.fsync(directory)
    finally:
        if created:
            os.unlink(temporary, dir_fd=directory)
        os.close(directory)


class BackwardForbidden(ProtocolError):
    """Autograd was reached inside a frozen arm."""


@contextmanager
def frozen_autograd_guard():
    """Catch previously bound entry points without relying on monkey-patching names."""
    import torch

    entry_points = (torch.Tensor.backward, torch.autograd.backward, torch.autograd.grad)
    python_codes = {function.__code__ for function in entry_points}
    previous = sys.getprofile()

    def trap(frame, event, argument):
        if ((event == "call" and frame.f_code in python_codes)
                or (event == "c_call" and getattr(argument, "__name__", "") == "run_backward")):
            raise BackwardForbidden("冻结评测臂调用了反向传播入口")
        if previous is not None:
            previous(frame, event, argument)

    with torch.no_grad():
        sys.setprofile(trap)
        try:
            yield
        finally:
            sys.setprofile(previous)
