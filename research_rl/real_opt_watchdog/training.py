"""Real Qwen LoRA training, trajectory capture and independent evaluation."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import random
from statistics import mean, median
from time import perf_counter

import torch

from research_rl.blackbox_tlc_nsr.real_tasks import verify_answer
from research_rl.hutter_nlu.pretrained import tensor_sha256

from .guards import ProtocolError
from .optimizers import audited_optimizer_step, make_optimizer, optimizer_state_ledger
from .watchdog import CheckpointStore, RootForwardLedger, WatchdogConfig, ZeroProbeWatchdog, execute_decision


@dataclass(frozen=True)
class Example:
    task: object
    prompt: tuple[int, ...]
    answer: tuple[int, ...]

    @property
    def pair(self):
        return self.prompt, self.answer


def encode(runtime, cases):
    rows = tuple(Example(case, tuple(runtime.encode_prompt(case.prompt)),
                         tuple(runtime.encode_completion(case.answer))) for case in cases)
    if not rows or any(not row.prompt or not row.answer for row in rows):
        raise ProtocolError("任务存在空提示或空目标 token")
    return rows


def batch_sequence(left, right, seed, count):
    if len(left) != len(right) or not left or count < 1:
        raise ValueError("需要两组等长的非空任务和正步数")
    rng = random.Random(seed)
    batches = []
    while len(batches) < count:
        a, b = list(left), list(right)
        rng.shuffle(a)
        rng.shuffle(b)
        batches.extend(zip(a, b, strict=True))
    return tuple(batches[:count])


def digest_json(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def batch_info(batch):
    return {"ids": [row.task.id for row in batch], "sha256": digest_json([row.pair for row in batch]),
            "input_tokens": sum(len(row.prompt) + len(row.answer) - 1 for row in batch),
            "target_tokens": sum(len(row.answer) for row in batch)}


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


@contextmanager
def counted(scope, ledger):
    try:
        with scope:
            yield
    except BaseException as error:
        error.add_note(f"实际根前向账目 {json.dumps(ledger.report(), ensure_ascii=False)}")
        raise


def finite(value):
    return value if math.isfinite(value) else None


def norm(tensors):
    values = tuple(tensors)
    if not values:
        return 0.0
    return float(torch.stack([torch.linalg.vector_norm(value.detach()) for value in values]).norm().item())


def adapter_digest(state):
    return digest_json({name: tensor_sha256(value) for name, value in state.items()})


def copy_parameters(named):
    return {name: parameter.detach().to("cpu", copy=True) for name, parameter in named.items()}


@torch.no_grad()
def install_parameters(named, state):
    if tuple(named) != tuple(state):
        raise ProtocolError("LoRA 快照与活动参数名称不一致")
    for name, param in named.items():
        if param.shape != state[name].shape or param.dtype != state[name].dtype:
            raise ProtocolError(f"LoRA 快照形状或精度不一致 {name}")
        param.copy_(state[name])


@contextmanager
def active_adapter(runtime, seed, *, rank, alpha):
    params = runtime.start_adapter(seed=seed, rank=rank, alpha=alpha)
    try:
        expected = {id(param) for param in params}
        named = {name: param for name, param in runtime.model.named_parameters() if id(param) in expected}
        if (len(named) != 2 * len(runtime.target_names)
                or any(param.dtype != torch.float32 or not param.requires_grad for param in named.values())
                or any(not name.endswith((".a", ".b")) for name in named)):
            raise ProtocolError("参数所有权或 LoRA 精度与规则不符")
        yield named
    finally:
        runtime.finish_adapter(fold=False)


def component_norms(named, *, gradients):
    return {factor: norm(value for name, param in named.items() if name.endswith(f".{factor}")
                         and (value := param.grad if gradients else param) is not None)
            for factor in ("a", "b")}


def factor_change(initial, final):
    return {factor: {"l2_change": norm(final[name] - original for name, original in initial.items()
                                       if name.endswith(f".{factor}")),
                     "initial_l2": norm(value for name, value in initial.items() if name.endswith(f".{factor}")),
                     "final_l2": norm(value for name, value in final.items() if name.endswith(f".{factor}"))}
            for factor in ("a", "b")}


@dataclass(frozen=True)
class Pressure:
    name: str
    start: int | None = None
    end: int | None = None
    scale: float = 1.0

    def at(self, attempt):
        if self.start is not None and self.start <= attempt <= self.end:
            return self.scale
        return 1.0


def loss_backward(runtime, batch, optimizer, multiplier):
    optimizer.zero_grad(set_to_none=True)
    values = runtime.teacher_forcing_batch([row.pair for row in batch])
    if len(values) != len(batch) or any(row.numel() != len(example.answer) for row, example in zip(values, batch, strict=True)):
        raise ProtocolError("真实 Qwen 目标 token 数与训练批次不符")
    loss = -torch.cat(values).mean()
    # Inject at the true backward edge. The watchdog sees the original NLL and
    # the actual optimizer-input gradient norm, with no scenario metadata.
    (loss * multiplier).backward()
    return float(loss.detach().item())


@dataclass
class Trajectory:
    report: dict
    snapshots: dict
    retained_optimizer: dict


def train(runtime, method, lr, batches, pressure, *, adapter_seed, rank, alpha,
          weight_decay, watch_config=None, capture_every=False, keep_steps=(), audit=True,
          progress=None):
    """Use one root forward per real attempt, with post-sync completion clocks."""
    sync = lambda: synchronize(runtime.device)
    records, snapshots, retained_optimizer = [], {}, {}
    keep_steps = set(keep_steps)
    with active_adapter(runtime, adapter_seed, rank=rank, alpha=alpha) as named:
        optimizer = make_optimizer(method, named, lr=lr, weight_decay=weight_decay)
        optimizer_class = f"{type(optimizer).__module__}.{type(optimizer).__qualname__}"
        optimizer_controls = [{key: value for key, value in group.items() if key != "params"}
                              for group in optimizer.param_groups]
        initial = copy_parameters(named)
        snapshots[0] = initial
        initial_sha = adapter_digest(initial)
        step_state = optimizer_state_ledger(optimizer) if audit else None
        initial_state = step_state
        logical_step = 0
        successful_updates = 0
        last_delta = initial
        initial_checkpoint_seconds = 0.0
        checkpoints = {}
        guard = None
        with RootForwardLedger(runtime.model, training_forwards=1, synchronize=sync) as ledger:
            if watch_config is not None:
                started = perf_counter()
                guard = ZeroProbeWatchdog(watch_config, initial_checkpoint=0)
                store = CheckpointStore(named, optimizer)
                checkpoints[0] = store.capture(0, step=0)
                sync()
                initial_checkpoint_seconds = perf_counter() - started
            for attempt, batch in enumerate(batches, 1):
                executed = False
                receipt = decision = None
                before_step = logical_step
                checkpoint_cost = restore_cost = 0.0
                advanced_gradient = None
                peak_temp = None
                multiplier = pressure.at(attempt)
                with counted(ledger.train_attempt(attempt), ledger):
                    step_started = perf_counter()
                    if guard is not None:
                        before = checkpoints[attempt] = store.capture(attempt, step=logical_step)
                        sync()
                        checkpoint_cost = perf_counter() - step_started
                    batch_evidence = batch_info(batch)
                    loss = loss_backward(runtime, batch, optimizer, multiplier)
                    grad_parts = component_norms(named, gradients=True)
                    grad_norm = math.hypot(*grad_parts.values())
                    gradients_present = all(param.grad is not None for param in named.values())
                    if not gradients_present:
                        raise ProtocolError("至少一个 LoRA 参数没有实际反传梯度")

                    def update():
                        nonlocal executed, successful_updates, step_state, advanced_gradient, peak_temp
                        advanced_gradient = component_norms(named, gradients=True)
                        if audit:
                            step_state = audited_optimizer_step(
                                optimizer, include_details=attempt == len(batches) or attempt in keep_steps,
                            )
                            peak_temp = step_state.get("sampled_peak_temporary_tensor_bytes")
                        else:
                            optimizer.step()
                        executed = True
                        successful_updates += 1

                    if guard is not None:
                        decision = guard.observe(loss, grad_norm, checkpoint_id=attempt)
                        action_started = perf_counter()
                        receipt = execute_decision(decision, store, checkpoints, before=before,
                                                   update=update, grad_norm=grad_norm)
                        logical_step = receipt.step
                        if not executed:
                            sync()
                            restore_cost = perf_counter() - action_started
                            step_state = optimizer_state_ledger(optimizer) if audit else None
                        live = {0, decision.safe_checkpoint, decision.best_checkpoint, attempt}
                        checkpoints = {key: value for key, value in checkpoints.items() if key in live}
                    elif math.isfinite(loss) and math.isfinite(grad_norm):
                        update()
                        logical_step += 1
                    else:
                        step_state = optimizer_state_ledger(optimizer) if audit else None
                    frozen = runtime.assert_frozen()
                    parameters_finite = math.isfinite(norm(named.values()))
                    if not parameters_finite:
                        raise ProtocolError(f"LoRA 参数在第 {attempt} 步后出现非有限值")
                    if capture_every or attempt in keep_steps or attempt == len(batches) or (
                            decision is not None and decision.action == "stop"):
                        last_delta = snapshots[attempt] = copy_parameters(named)
                        current_sha = adapter_digest(last_delta)
                    else:
                        current_sha = None
                    previous = snapshots.get(attempt - 1)
                    displacement = None
                    if executed and previous is not None and current_sha is not None and audit:
                        decay = 1 - lr * weight_decay
                        displacement = {
                            factor: norm(last_delta[name] - old * decay for name, old in previous.items()
                                         if name.endswith(f".{factor}")) for factor in ("a", "b")
                        }
                    records.append({"attempt": attempt, "batch": batch_evidence,
                                    "loss": finite(loss), "grad_norm": finite(grad_norm),
                                    "clean_gradient_norm_inferred_at_current_state": finite(grad_norm / abs(multiplier)),
                                    "injected_backward_multiplier": multiplier,
                                    "gradient_by_factor": {key: finite(value) for key, value in grad_parts.items()},
                                    "applied_gradient_by_factor": advanced_gradient,
                                    "displacement_l2_beyond_wd_by_factor": displacement,
                                    "optimizer_step_before": before_step, "optimizer_step": logical_step,
                                    "optimizer_updated": executed, "optimizer_state": step_state,
                                    "temporary_tensor_peak_bytes": peak_temp, "adapter_sha256": current_sha,
                                    "watchdog_decision": decision.report() if decision is not None else None,
                                    "action_receipt": receipt.report() if receipt is not None else None,
                                    "full_checkpoint_seconds": checkpoint_cost, "action_restore_seconds": restore_cost,
                                    "native_state_unchanged": frozen["native_versions_unchanged"]})
                if progress is not None:
                    progress(attempt)
                if decision is not None and decision.action == "stop":
                    break
            budget = ledger.report()
            if guard is not None:
                last_decision = decision
                if last_decision.best_checkpoint is not None:
                    retained_optimizer["best"] = checkpoints[last_decision.best_checkpoint]
        if not records or len(budget["training"]) != len(records):
            raise ProtocolError("训练根预算和实际步不一致")
        for row, clock in zip(records, budget["training"], strict=True):
            if clock["attempt"] != row["attempt"] or not clock["completed"] or clock["forwards"] != 1:
                raise ProtocolError("存在未同步完成或根前向不等于 1 的训练尝试")
            row.update(elapsed_seconds=clock["elapsed_seconds"], wall_end_seconds=clock["wall_end_seconds"])
        times = [row["elapsed_seconds"] for row in records]
        return Trajectory({"method": method, "lr": lr, "weight_decay": weight_decay,
                           "optimizer_class": optimizer_class, "optimizer_controls": optimizer_controls,
                           "pressure": pressure.name, "watchdog": watch_config is not None,
                           "planned_attempts": len(batches), "completed_attempts": len(records),
                           "committed_updates": successful_updates, "final_optimizer_step": logical_step,
                           "stopped": decision is not None and decision.action == "stop",
                           "start_adapter_sha256": initial_sha, "final_adapter_sha256": adapter_digest(last_delta),
                           "adapter_factor_change": factor_change(initial, last_delta),
                           "initial_optimizer_state": initial_state, "steps": records,
                           "training_root_budget": budget,
                           "mean_step_seconds": mean(times), "p50_step_seconds": median(times),
                           "sum_step_seconds": sum(times), "training_wall_seconds": records[-1]["wall_end_seconds"],
                           "initial_full_checkpoint_seconds": initial_checkpoint_seconds,
                           "checkpoint_seconds_total": initial_checkpoint_seconds + sum(row["full_checkpoint_seconds"] for row in records),
                           "restore_seconds_total": sum(row["action_restore_seconds"] for row in records),
                           "action_counts": dict(Counter(row["watchdog_decision"]["action"] for row in records
                                                         if row["watchdog_decision"] is not None))},
                          snapshots, retained_optimizer)


def chunks(values, size):
    return (values[index:index + size] for index in range(0, len(values), size))


@torch.no_grad()
def score(runtime, examples, *, generation, max_new_tokens, batch_size):
    rows = []
    for batch in chunks(examples, batch_size):
        values = runtime.teacher_forcing_batch([row.pair for row in batch])
        for example, logp in zip(batch, values, strict=True):
            if logp.numel() != len(example.answer):
                raise ProtocolError("留出目标 token 与模型返回不一致")
            rows.append({"id": example.task.id, "target_tokens": len(example.answer),
                         "negative_logprobs": (-logp).tolist()})
    generations = []
    if generation:
        for batch in chunks(examples, batch_size):
            outputs = runtime.generate([row.task.prompt for row in batch], max_new_tokens=max_new_tokens,
                                       temperature=0.0, use_cache=True, fixed_steps=True)
            for example, result in zip(batch, outputs, strict=True):
                verdict = verify_answer(example.task, result.text)
                generations.append({"id": example.task.id, "strict_correct": verdict["correct"] and result.eos,
                                    "strict_answer_text_correct": verdict["correct"], "format_ok": verdict["format_ok"],
                                    "expected": example.task.answer, "observed": result.text,
                                    "eos": result.eos, "generated_ids": result.completion_ids})
    nll_sum = math.fsum(value for row in rows for value in row["negative_logprobs"])
    tokens = sum(row["target_tokens"] for row in rows)
    correct = sum(row["strict_correct"] for row in generations)
    if not math.isfinite(nll_sum) or not tokens:
        raise ProtocolError("评测得到非有限 NLL 或空分母")
    return {"nll": nll_sum / tokens, "nll_sum": nll_sum, "target_tokens": tokens,
            "strict_correct": correct if generation else None, "total_answers": len(generations),
            "strict_accuracy": correct / len(generations) if generations else None,
            "token_rows": rows, "answer_rows": generations}


def score_states(runtime, states, examples, *, adapter_seed, rank, alpha, phase,
                 generation, max_new_tokens, batch_size):
    sync = lambda: synchronize(runtime.device)
    results, known = {}, {}
    batches = math.ceil(len(examples) / batch_size)
    expected = batches * (1 + max_new_tokens if generation else 1)
    with active_adapter(runtime, adapter_seed, rank=rank, alpha=alpha) as named:
        with RootForwardLedger(runtime.model, training_forwards=1, synchronize=sync) as ledger:
            for label, state in states.items():
                digest = adapter_digest(state)
                if phase == "fair_evaluation" and digest in known:
                    original = known[digest]
                    results[label] = {**results[original], "reused_from": original}
                    continue
                known[digest] = label
                with counted(ledger.phase(phase, label, expected=expected), ledger):
                    install_parameters(named, state)
                    result = score(runtime, examples, generation=generation, max_new_tokens=max_new_tokens,
                                   batch_size=batch_size)
                    runtime.assert_frozen()
                results[label] = {**result, "adapter_sha256": digest, "reused_from": None}
            return results, ledger.report()
