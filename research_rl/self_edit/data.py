"""Split-scoped sample generation and audit of input identity and content."""

import hashlib
import secrets
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

import torch


@dataclass(frozen=True)
class Batch:
    x: torch.Tensor
    y: torch.Tensor
    ids: tuple[str, ...]


@dataclass
class Ledger:
    role: str
    evaluation_secret: bytes | None
    records: dict[str, str] = field(default_factory=dict)
    batch_reads: int = 0
    blocked_reads: int = 0


_active_ledger: ContextVar[Ledger | None] = ContextVar("sample_ledger", default=None)


@contextmanager
def isolated_data(role: str, evaluation_secret: bytes | None = None):
    if role not in {"support", "evaluation"}:
        raise ValueError(f"Unknown data role: {role}")
    active = _active_ledger.get()
    if active is not None:
        active.blocked_reads += 1
        raise PermissionError("An active data role cannot open another data scope")
    if role == "evaluation":
        if evaluation_secret is None:
            evaluation_secret = secrets.token_bytes(32)
        elif len(evaluation_secret) != 32:
            raise ValueError("Evaluation replay key must contain 32 bytes")
    elif evaluation_secret is not None:
        raise PermissionError("The support role cannot receive an evaluation key")
    ledger = Ledger(role, evaluation_secret)
    token = _active_ledger.set(ledger)
    try:
        yield ledger
    finally:
        _active_ledger.reset(token)


def make_batch(seed, suite, split, task, device, features, count) -> Batch:
    ledger = _active_ledger.get()
    if ledger is None:
        raise PermissionError("Sample generation requires a data role")
    if split != ledger.role:
        ledger.blocked_reads += 1
        raise PermissionError(f"The {ledger.role} role cannot access {split} samples")
    prefix = f"{suite}/{seed}/{split}/{task}"
    key = ledger.evaluation_secret if split == "evaluation" else b"SE-support-v1"
    digest = hashlib.sha256(key + prefix.encode()).digest()
    generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], "big"))
    # Each row gets a fixed-width random draw. Increasing the batch size keeps
    # all overlapping IDs associated with the same input values.
    x = torch.stack([torch.randn(features, generator=generator) for _ in range(count)])
    ids = tuple(f"{prefix}/{i}" for i in range(count))
    for sample_id, row in zip(ids, x, strict=True):
        content = hashlib.sha256(row.numpy().tobytes()).hexdigest()
        previous = ledger.records.setdefault(sample_id, content)
        if previous != content:
            raise ValueError(f"Conflicting content for sample ID {sample_id}")
    ledger.batch_reads += 1
    return Batch(x.to(device), torch.zeros(count, device=device), ids)


def manifest(records):
    digest = hashlib.sha256()
    groups: dict[str, int] = {}
    for sample_id, content in sorted(records.items()):
        digest.update(f"{sample_id}:{content}\n".encode())
        group = sample_id.rsplit("/", 1)[0]
        groups[group] = groups.get(group, 0) + 1
    return {"samples": len(records), "sha256": digest.hexdigest(), "groups": groups}


def split_gate(support_records, evaluation_records):
    shared_ids = support_records.keys() & evaluation_records.keys()
    shared_content = set(support_records.values()) & set(evaluation_records.values())
    invalid_support_ids = sum(sample_id.split("/")[2:3] != ["support"] for sample_id in support_records)
    invalid_evaluation_ids = sum(
        sample_id.split("/")[2:3] != ["evaluation"] for sample_id in evaluation_records
    )
    return {
        "pass": bool(support_records and evaluation_records) and not (
            shared_ids or shared_content or invalid_support_ids or invalid_evaluation_ids
        ),
        "id_overlap": len(shared_ids),
        "content_overlap": len(shared_content),
        "invalid_support_ids": invalid_support_ids,
        "invalid_evaluation_ids": invalid_evaluation_ids,
        "support": manifest(support_records),
        "evaluation": manifest(evaluation_records),
    }
