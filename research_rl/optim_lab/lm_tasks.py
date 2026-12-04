"""Shared synthetic language model and audit helpers for optimizer experiments."""

from __future__ import annotations

import hashlib
import math
import struct
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class LMConfig:
    dim: int = 64
    layers: int = 2
    heads: int = 4
    vocab_size: int = 64
    seq_len: int = 16

    def __post_init__(self):
        if min(self.dim, self.layers, self.heads, self.seq_len) < 1 or self.dim % self.heads:
            raise ValueError("dimensions must be positive and dim must be divisible by heads")
        if self.vocab_size < 4:
            raise ValueError("vocab_size must be at least four")


class _CausalBlock(nn.Module):
    def __init__(self, config: LMConfig):
        super().__init__()
        self.heads = config.heads
        self.head_dim = config.dim // config.heads
        self.attention_norm = nn.RMSNorm(config.dim, eps=1e-5)
        self.qkv = nn.Linear(config.dim, 3 * config.dim, bias=False)
        self.attention_out = nn.Linear(config.dim, config.dim, bias=False)
        self.ffn_norm = nn.RMSNorm(config.dim, eps=1e-5)
        self.gate = nn.Linear(config.dim, 2 * config.dim, bias=False)
        self.up = nn.Linear(config.dim, 2 * config.dim, bias=False)
        self.down = nn.Linear(2 * config.dim, config.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        qkv = self.qkv(self.attention_norm(x))
        q, k, v = qkv.reshape(batch, length, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.attention_out(attended.transpose(1, 2).reshape(batch, length, dim))
        normalized = self.ffn_norm(x)
        return x + self.down(F.silu(self.gate(normalized)) * self.up(normalized))


class TinyCausalLM(nn.Module):
    def __init__(self, config: LMConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.dim)
        self.position_embedding = nn.Embedding(config.seq_len, config.dim)
        self.blocks = nn.ModuleList(_CausalBlock(config) for _ in range(config.layers))
        self.final_norm = nn.RMSNorm(config.dim, eps=1e-5)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.token_embedding(tokens) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.final_norm(x))


def make_model(config: LMConfig, seed: int, device: str | torch.device = "cpu") -> TinyCausalLM:
    """Initialize on CPU with a local RNG sequence and then move to the target device."""
    with torch.random.fork_rng(devices=[]), torch.device("cpu"), torch.no_grad():
        torch.random.default_generator.manual_seed(seed)
        model = TinyCausalLM(config)
        for module in model.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
    return model.to(device=device)


def fingerprint_tensors(obj) -> str:
    """Hash typed structure and exact bytes, independent of tensor device/layout strides."""
    digest = hashlib.sha256()

    def frame(tag: str, data: bytes = b"") -> None:
        digest.update(tag.encode("ascii") + b"\x00" + len(data).to_bytes(8, "big"))
        digest.update(data)

    def visit(value) -> None:
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().resolve_conj().resolve_neg().contiguous()
            frame("tensor", str(tensor.dtype).encode("ascii"))
            visit(tuple(tensor.shape))
            frame("raw", tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise TypeError("cannot fingerprint object arrays")
            frame("array", repr(value.dtype.descr).encode("ascii"))
            visit(value.shape)
            frame("raw", value.tobytes(order="C"))
        elif isinstance(value, np.generic):
            frame("numpy-scalar")
            visit(np.asarray(value))
        elif isinstance(value, Mapping):
            frame("mapping", str(len(value)).encode("ascii"))
            for key in sorted(value, key=fingerprint_tensors):
                visit(key)
                visit(value[key])
        elif isinstance(value, (tuple, list)):
            frame(type(value).__name__, str(len(value)).encode("ascii"))
            for item in value:
                visit(item)
        elif isinstance(value, float):
            frame("float", struct.pack(">d", value))
        elif isinstance(value, complex):
            frame("complex", struct.pack(">dd", value.real, value.imag))
        elif value is None or isinstance(value, (bool, int, str)):
            frame(type(value).__name__, repr(value).encode("utf-8"))
        elif isinstance(value, bytes):
            frame("bytes", value)
        else:
            raise TypeError(f"unsupported fingerprint type: {type(value).__name__}")

    visit(obj)
    return digest.hexdigest()


class BatchRecord(NamedTuple):
    record_id: str
    content_hash: str


@dataclass(frozen=True)
class BatchStream(Sequence):
    """Indexed tensor batch pairs with an independently inspectable sequence ledger."""

    batches: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    records: tuple[BatchRecord, ...]
    seed: int
    shard: str
    kind: str
    batch_order_hash: str

    def __getitem__(self, index):
        return self.batches[index]

    def __len__(self) -> int:
        return len(self.batches)

    @property
    def record_ids(self) -> tuple[str, ...]:
        return tuple(record.record_id for record in self.records)

    @property
    def content_hashes(self) -> tuple[str, ...]:
        return tuple(record.content_hash for record in self.records)

    @property
    def stream_hash(self) -> str:
        return fingerprint_tensors(self.records)

    @property
    def summary(self) -> dict:
        return {
            "seed": self.seed,
            "shard": self.shard,
            "kind": self.kind,
            "steps": len(self),
            "samples": len(self.records),
            "batch_order_hash": self.batch_order_hash,
            "stream_hash": self.stream_hash,
        }


_DISTRIBUTIONS = {
    "iid": "old",
    "id": "old",
    "in_distribution": "old",
    "old": "old",
    "ood": "new",
    "new": "new",
}


def _data_seed(seed: int, shard: str, kind: str, config: LMConfig) -> int:
    identity = fingerprint_tensors((seed, shard, kind, config.vocab_size, config.seq_len))
    return int(identity[:32], 16)


def _batch_order_hash(batches) -> str:
    return fingerprint_tensors(tuple(fingerprint_tensors((x, y)) for x, y in batches))


def _sample_hashes(batches):
    for x, y in batches:
        for sample_x, sample_y in zip(x.detach().cpu(), y.detach().cpu(), strict=True):
            yield fingerprint_tensors((sample_x, sample_y))


def make_batches(config: LMConfig, seed: int, shard: str, kind: str, *, steps: int,
                 batch_size: int = 2, device: str | torch.device = "cpu") -> BatchStream:
    """Generate IID sequences of next-token examples within a fixed grammar distribution.

    Each sequence starts with three random tokens, then draws at each position from a
    successor, a lag-three copy, and uniform noise. New/OOD shifts the initial-token
    frequencies and favors copying over the successor. Shards affect only the RNG.
    """
    if steps < 1 or batch_size < 1 or not isinstance(shard, str) or not shard:
        raise ValueError("steps and batch_size must be positive and shard must be a nonempty string")
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise ValueError("seed must be an integer")
    distribution = _DISTRIBUTIONS.get(kind.lower()) if isinstance(kind, str) else None
    if distribution is None:
        raise ValueError(f"unknown distribution {kind!r}; use iid/old or ood/new")

    seed = int(seed)
    data_seed = _data_seed(seed, shard, distribution, config)
    rng = np.random.default_rng(data_seed)
    # Draw per sequence to keep the prefix stable when requesting a larger budget.
    shape = (steps * batch_size, 2 * (config.seq_len + 1))
    draws = rng.random(shape).reshape(steps * batch_size, config.seq_len + 1, 2)
    uniform = (draws[..., 0] * config.vocab_size).astype(np.int64)
    choices = draws[..., 1]
    sequence = uniform.copy()
    if distribution == "new":
        hot_tokens = config.vocab_size // 2
        sequence[:, :3] = np.where(choices[:, :3] < 0.70, uniform[:, :3] % hot_tokens, uniform[:, :3])
    successor_rate, grammar_rate = (0.68, 0.94) if distribution == "old" else (0.34, 0.94)
    for position in range(3, config.seq_len + 1):
        choice = choices[:, position]
        successor = (sequence[:, position - 1] + 1) % config.vocab_size
        sequence[:, position] = np.where(
            choice < successor_rate, successor,
            np.where(choice < grammar_rate, sequence[:, position - 3], uniform[:, position]),
        )

    tensor = torch.from_numpy(sequence).reshape(steps, batch_size, config.seq_len + 1)
    x, y = tensor[..., :-1].contiguous(), tensor[..., 1:].contiguous()
    cpu_batches = tuple(zip(x.unbind(), y.unbind(), strict=True))
    records = tuple(BatchRecord(f"lm:{data_seed:032x}:{index}", content_hash)
                    for index, content_hash in enumerate(_sample_hashes(cpu_batches)))
    order_hash = _batch_order_hash(cpu_batches)
    batches = tuple(zip(x.to(device).unbind(), y.to(device).unbind(), strict=True))
    return BatchStream(batches, records, seed, shard, distribution, order_hash)


def _role_records(source):
    if isinstance(source, BatchStream):
        return (source,)
    if isinstance(source, Mapping):
        return source.items()
    return source


def check_isolation(records_by_role, seeds_by_role) -> dict:
    """Require disjoint seeds, record IDs and sample contents across supplied roles.

    Each role accepts a BatchStream, a list of streams/records, or an ID-to-hash
    mapping. Passing streams checks their declared records against the live batches.
    """
    roles = set(records_by_role) | set(seeds_by_role)
    errors = []
    if len(roles) < 2 or set(records_by_role) != set(seeds_by_role):
        errors.append("record and seed ledgers must identify the same two or more roles")

    owners = {field: {} for field in ("seed", "record_id", "content_hash")}

    def claim(field: str, value, role: str) -> None:
        owner = owners[field].setdefault(value, role)
        if owner != role:
            errors.append(f"{field} shared by {owner!r} and {role!r}: {value}")

    counts = {}
    for role in sorted(roles):
        supplied_seeds = seeds_by_role.get(role, ())
        if isinstance(supplied_seeds, Integral):
            supplied_seeds = (supplied_seeds,)
        seeds = set()
        for seed in supplied_seeds:
            if isinstance(seed, bool) or not isinstance(seed, Integral):
                errors.append(f"{role!r} has a non-integer seed")
                continue
            seeds.add(int(seed))
            claim("seed", int(seed), role)
        if not seeds:
            errors.append(f"{role!r} has no seeds")

        records = {}

        def add_record(record) -> None:
            if isinstance(record, Mapping):
                record = (record.get("record_id", record.get("id")), record.get("content_hash"))
            if (not isinstance(record, (tuple, list)) or len(record) != 2
                    or any(not isinstance(value, str) or not value for value in record)):
                errors.append(f"{role!r} has an invalid sample record")
                return
            record_id, content_hash = record
            if records.setdefault(record_id, content_hash) != content_hash:
                errors.append(f"{role!r} reuses ID {record_id!r} with different contents")
            claim("record_id", record_id, role)
            claim("content_hash", content_hash, role)

        for entry in _role_records(records_by_role.get(role, ())):
            if isinstance(entry, BatchStream):
                if entry.seed not in seeds:
                    errors.append(f"{role!r} stream seed {entry.seed} is absent from its seed ledger")
                if tuple(_sample_hashes(entry)) != entry.content_hashes:
                    errors.append(f"{role!r} stream {entry.shard!r} has mismatched live contents")
                for record in entry.records:
                    add_record(record)
            else:
                add_record(entry)
        if not records:
            errors.append(f"{role!r} has no sample records")
        counts[role] = {"seeds": sorted(seeds), "samples": len(records)}

    return {"passed": not errors, "status": "failed" if errors else "ok", "errors": errors, "roles": counts}


def _step_numbers(values, steps: int, *, allow_zero: bool = False) -> tuple[int, ...]:
    values = tuple(values)
    first = 0 if allow_zero else 1
    if any(isinstance(value, bool) or not isinstance(value, Integral) or not first <= value <= steps
           for value in values):
        raise ValueError(f"step numbers must be integers between {first} and {steps}")
    return tuple(sorted(set(map(int, values))))


def _spike_schedule(spike_steps, spike_factor: float, steps: int) -> dict:
    numbers = _step_numbers(spike_steps, steps)
    factor = float(spike_factor)
    if not math.isfinite(factor) or factor < 1 or (numbers and factor == 1):
        raise ValueError("spike_factor must be finite and greater than one for an active spike")
    return {"steps": list(numbers), "factor": factor if numbers else None}


def check_shared_inputs(cases) -> dict:
    """Compare named trial reports, or raw specifications containing live models/batches.

    A raw case takes ``model`` (or ``initial_state``), ``train_batches``, optional
    ``eval_batches``, and the same ``spike_steps``/``spike_factor`` as run_trial.
    Groups should contain only methods evaluated on the same task and seed.
    """
    items = tuple(cases.items()) if isinstance(cases, Mapping) else tuple(enumerate(cases))
    errors = []
    signatures = {}
    if len(items) < 2:
        errors.append("at least two cases are required")
    for name, case in items:
        if "train_batches" in case:
            batches = case["train_batches"]
            eval_batches = case.get("eval_batches")
            state = case["model"].state_dict() if "model" in case else case.get("initial_state")
            signature = {
                "initial_state_hash": fingerprint_tensors(state) if state is not None else None,
                "batch_order_hash": _batch_order_hash(batches) if len(batches) else None,
                "eval_batch_order_hash": _batch_order_hash(eval_batches) if eval_batches is not None else None,
                "spike_schedule": _spike_schedule(case.get("spike_steps", ()), case.get("spike_factor", 10.0),
                                                  len(batches)),
            }
        else:
            signature = {key: case.get(key) for key in (
                "initial_state_hash", "batch_order_hash", "eval_batch_order_hash", "spike_schedule",
            )}
            if "consumed_batch_order_hash" in case:
                if case["consumed_batch_order_hash"] != signature["batch_order_hash"]:
                    errors.append(f"{name!r} did not consume the full planned batch order")
            else:
                errors.append(f"{name!r} is missing its consumed batch evidence")
            if signature["spike_schedule"] is not None:
                if case.get("applied_spike_steps") != signature["spike_schedule"]["steps"]:
                    errors.append(f"{name!r} did not apply the full planned spike schedule")
        for field in ("initial_state_hash", "batch_order_hash", "spike_schedule"):
            if signature[field] is None:
                errors.append(f"{name!r} is missing {field}")
        if signatures:
            first_name = next(iter(signatures))
            reference = signatures[first_name]
            for field, value in signature.items():
                if value != reference[field]:
                    errors.append(f"{name!r} differs from {first_name!r} in {field}")
        signatures[str(name)] = signature
    return {"passed": not errors, "status": "failed" if errors else "ok", "errors": errors, "cases": signatures}


def _synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def _cross_entropy(model, x: torch.Tensor, y: torch.Tensor, *, reduction: str = "mean") -> torch.Tensor:
    logits = model(x)
    return F.cross_entropy(logits.flatten(0, -2), y.reshape(-1), reduction=reduction)


def validation_loss(model: nn.Module, batches, *, device: str | torch.device = "cpu") -> float | None:
    """Token-weighted validation NLL, with nonfinite values represented by None."""
    was_training = model.training
    model.eval()
    totals = []
    token_count = 0
    try:
        with torch.no_grad():
            for x, y in batches:
                totals.append(_cross_entropy(model, x.to(device), y.to(device), reduction="sum"))
                token_count += y.numel()
            if not token_count:
                raise ValueError("validation requires at least one target token")
            loss = (torch.stack(totals).sum() / token_count).item()
    finally:
        model.train(was_training)
    return loss if math.isfinite(loss) else None


def _ppl(loss: float | None) -> float | None:
    if loss is None:
        return None
    try:
        return math.exp(loss)
    except OverflowError:
        return None


def checkpoint_at_time(checkpoints, horizon_seconds: float) -> dict | None:
    """Pick the latest measured metric on or before a common training-time horizon."""
    if not math.isfinite(horizon_seconds) or horizon_seconds < 0:
        raise ValueError("the horizon must be finite and nonnegative")
    return max((row for row in checkpoints if row["train_seconds"] <= horizon_seconds
                and row["status"] == "ok"), key=lambda row: (row["train_seconds"], row["step"]), default=None)


def _tensor_norm(tensors, order: float) -> float:
    norms = torch.stack(torch._foreach_norm(tensors, ord=order))
    return torch.linalg.vector_norm(norms, ord=order).item()


def _gradient_norm(grads) -> float:
    norm = _tensor_norm(grads, 2.0)
    if not math.isfinite(norm):
        scale = _tensor_norm(grads, math.inf)
        if math.isfinite(scale) and scale > 0:
            norm = _tensor_norm(torch._foreach_div(grads, scale), 2.0) * scale
    return norm


def run_trial(model: nn.Module, optimizer, train_batches, eval_batches, *, device: str | torch.device = "cpu",
              spike_steps=(), spike_factor: float = 10.0, probes=(), observer=None,
              probe_interval_seconds: float | None = None,
              cpu_threads: int | None = 1) -> dict:
    """Run a single-budget trial with step-zero, requested, and final validation.

    Steps and spikes use one-based indexing. Pass ``observer(step, model,
    optimizer, detached_loss)`` to collect gradients after the optional spike
    and before the update. The optional optimizer ``observe_loss`` gets only
    the current training loss. An optional positive probe interval adds checkpoints
    as measured training time accumulates. Checkpoint times exclude validation and hashing.
    """
    device = torch.device(device)
    if cpu_threads is not None and cpu_threads < 1:
        raise ValueError("cpu_threads must be positive or None")
    previous_threads = torch.get_num_threads()
    change_cpu_threads = device.type == "cpu" and cpu_threads is not None and cpu_threads != previous_threads
    if change_cpu_threads:
        torch.set_num_threads(cpu_threads)
    try:
        return _run_trial(model, optimizer, train_batches, eval_batches, device=device,
                          spike_steps=spike_steps, spike_factor=spike_factor, probes=probes, observer=observer,
                          probe_interval_seconds=probe_interval_seconds)
    finally:
        if change_cpu_threads:
            torch.set_num_threads(previous_threads)


def _run_trial(model, optimizer, train_batches, eval_batches, *, device, spike_steps, spike_factor,
               probes, observer, probe_interval_seconds) -> dict:
    trial_start = time.perf_counter()
    steps = len(train_batches)
    if not steps or not len(eval_batches):
        raise ValueError("trial requires nonempty training and validation streams")
    schedule = _spike_schedule(spike_steps, spike_factor, steps)
    spike_lookup = set(schedule["steps"])
    probe_lookup = set(_step_numbers(probes, steps, allow_zero=True)) | {0, steps}
    if probe_interval_seconds is not None and (
            not math.isfinite(probe_interval_seconds) or probe_interval_seconds <= 0):
        raise ValueError("probe_interval_seconds must be positive and finite")
    initial_state_hash = fingerprint_tensors(model.state_dict())
    train_order_hash = _batch_order_hash(train_batches)
    eval_order_hash = _batch_order_hash(eval_batches)
    audit_seconds = time.perf_counter() - trial_start

    params = [param for param in model.parameters() if param.requires_grad]
    if not params:
        raise ValueError("trial requires trainable parameters")
    observe_loss = getattr(optimizer, "observe_loss", None)
    model.train()

    checkpoints = []
    step_metrics = []
    consumed_batches = []
    train_seconds = eval_seconds = 0.0
    train_tokens = train_samples = completed = eval_forwards = 0
    forwards = 0

    def count_forward(_module, _inputs):
        nonlocal forwards
        forwards += 1

    def checkpoint(step: int) -> dict:
        nonlocal eval_seconds, eval_forwards
        start = time.perf_counter()
        _synchronize(device)
        previous_forwards = forwards
        loss = validation_loss(model, eval_batches, device=device)
        _synchronize(device)
        elapsed = time.perf_counter() - start
        eval_seconds += elapsed
        eval_forwards += forwards - previous_forwards
        ppl = _ppl(loss)
        if loss is None:
            status = "nonfinite_eval"
        else:
            status = "ok" if ppl is not None else "ppl_overflow"
        result = {"step": step, "train_seconds": train_seconds, "eval_seconds": elapsed,
                  "loss": loss, "ppl": ppl, "status": status}
        checkpoints.append(result)
        return result

    hook = model.register_forward_pre_hook(count_forward)
    try:
        initial = checkpoint(0)
        status = "nonfinite_eval" if initial["loss"] is None else "ok"
        for step in range(1, steps + 1):
            if status != "ok":
                break
            audit_start = time.perf_counter()
            x, y = train_batches[step - 1]
            consumed_batches.append(fingerprint_tensors((x, y)))
            audit_seconds += time.perf_counter() - audit_start
            train_tokens += y.numel()
            train_samples += x.shape[0]
            previous_forwards = forwards
            start = time.perf_counter()
            _synchronize(device)
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            _synchronize(device)
            ready = time.perf_counter()
            loss = _cross_entropy(model, x, y)
            detached_loss = loss.detach()
            loss_value = detached_loss.item()
            after_forward = time.perf_counter()

            spike = step in spike_lookup
            spike_applied = False
            grad_norm = None
            backward_seconds = observer_seconds = optimizer_seconds = 0.0
            if not math.isfinite(loss_value):
                status = "nonfinite_loss"
                loss_value = None
            else:
                loss.backward()
                grads = [param.grad for param in params if param.grad is not None]
                if spike and grads:
                    factor = schedule["factor"]
                    # A factor outside the gradient dtype's range makes this update unsafe.
                    limit = min(torch.finfo(grad.dtype).max for grad in grads)
                    torch._foreach_mul_(grads, factor if factor <= limit else math.inf)
                    spike_applied = True
                if len(grads) != len(params):
                    status = "missing_gradient"
                else:
                    grad_norm = _gradient_norm(grads)
                    if not math.isfinite(grad_norm):
                        grad_norm = None
                        status = "nonfinite_gradient"
                _synchronize(device)
                backward_seconds = time.perf_counter() - after_forward

            applied = False
            if status == "ok":
                if observer is not None:
                    observer_start = time.perf_counter()
                    observer(step, model, optimizer, detached_loss)
                    _synchronize(device)
                    observer_seconds = time.perf_counter() - observer_start
                optimizer_start = time.perf_counter()
                if observe_loss is not None:
                    observe_loss(detached_loss)
                optimizer.step()
                _synchronize(device)
                optimizer_seconds = time.perf_counter() - optimizer_start
                applied = True
                completed += 1
                if not math.isfinite(_tensor_norm([param.detach() for param in params], math.inf)):
                    status = "nonfinite_parameter"

            step_forwards = forwards - previous_forwards
            if step_forwards != 1 and status == "ok":
                status = "forward_budget_exceeded"
            elapsed = time.perf_counter() - start
            train_seconds += elapsed
            step_metrics.append({
                "step": step, "status": status, "applied": applied, "loss": loss_value,
                "train_tokens": y.numel(), "grad_norm": grad_norm, "spike": spike, "spike_applied": spike_applied,
                "forward_calls": step_forwards, "step_wall_seconds": elapsed, "train_seconds": train_seconds,
                "setup_seconds": ready - start, "forward_seconds": after_forward - ready,
                "backward_seconds": backward_seconds, "observer_seconds": observer_seconds,
                "optimizer_seconds": optimizer_seconds,
            })
            timed_probe = (probe_interval_seconds is not None
                           and train_seconds - checkpoints[-1]["train_seconds"] >= probe_interval_seconds)
            if status == "ok" and (step in probe_lookup or timed_probe) and checkpoint(step)["loss"] is None:
                status = "nonfinite_eval"
    finally:
        hook.remove()

    final = checkpoints[-1] if status == "ok" and completed == steps else None
    if final is not None:
        status = final["status"]
    failure_step = None if status == "ok" else len(step_metrics)
    return {
        "status": status, "failed_step": failure_step, "steps_planned": steps, "steps_completed": completed,
        "steps_attempted": len(step_metrics), "train_tokens": train_tokens, "train_samples": train_samples,
        "initial_state_hash": initial_state_hash, "batch_order_hash": train_order_hash,
        "consumed_batch_order_hash": fingerprint_tensors(tuple(consumed_batches)),
        "eval_batch_order_hash": eval_order_hash, "spike_schedule": schedule,
        "applied_spike_steps": [row["step"] for row in step_metrics if row["spike_applied"]],
        "forward_calls_per_step": [row["forward_calls"] for row in step_metrics],
        "eval_forward_calls": eval_forwards,
        "step_metrics": step_metrics, "checkpoints": checkpoints,
        "train_seconds": train_seconds, "eval_seconds": eval_seconds, "audit_seconds": audit_seconds,
        "trial_wall_seconds": time.perf_counter() - trial_start,
        "initial_loss": initial["loss"], "initial_ppl": initial["ppl"],
        "final_loss": final["loss"] if final is not None else None,
        "final_ppl": final["ppl"] if final is not None else None,
    }
