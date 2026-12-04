"""Frozen failure labeling and the online group-DRO training objective."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
import sys
from time import perf_counter
from types import FunctionType, MethodType, ModuleType
from weakref import ReferenceType, WeakValueDictionary

import torch
import torch.nn.functional as F


TEACHERS = ("pure_mamba_ssm", "pure_bounded_attn", "pure_delta_net", "local_conv")
WEAK_TEACHER_BY_GROUP = (0, 1, 3, 2)
DRO_RATE = 0.45
MARGIN = 0.75
MARGIN_WEIGHT = 0.35
RESOURCE_WEIGHT = 0.05
_EVALUATION_ATTEMPTS = ContextVar("failure_driven_seq_evaluation_attempts", default=None)
_TRAINING_TEACHERS = WeakValueDictionary()


class TeacherLeakError(RuntimeError):
    """A training-only teacher was reachable or called during evaluation."""


def _is_training_teacher(value):
    return value is not None and _TRAINING_TEACHERS.get(id(value)) is value


def reject_training_teacher_call(module, entry):
    attempts = _EVALUATION_ATTEMPTS.get()
    if attempts is not None and _is_training_teacher(module):
        attempts.append(f"{type(module).__name__}.{entry}")
        raise TeacherLeakError(f"评测期禁止调用训练专用冻结教师 {attempts[-1]}")


def _reject_teacher_forward(module, args):
    reject_training_teacher_call(module, "__call__")


def freeze_training_teacher(model):
    attempts = _EVALUATION_ATTEMPTS.get()
    if attempts is not None:
        attempts.append("freeze_training_teacher")
        raise TeacherLeakError("评测期禁止构建训练专用冻结教师")
    model.eval().requires_grad_(False)
    for module in model.modules():
        if not _is_training_teacher(module):
            _TRAINING_TEACHERS[id(module)] = module
            module.register_forward_pre_hook(_reject_teacher_forward)
    return model


def _teacher_reference(root):
    pending = [(root, "model")]
    visited = set()
    retained = []
    while pending:
        value, path = pending.pop()
        if _is_training_teacher(value):
            return path
        if id(value) in visited or isinstance(value, (str, bytes, int, float, torch.Tensor, type, ModuleType)):
            continue
        visited.add(id(value))
        retained.append(value)
        if isinstance(value, dict):
            pending.extend((item, f"{path}[{index}]") for index, item in enumerate(value.values()))
            pending.extend((item, f"{path}.key[{index}]") for index, item in enumerate(value))
        elif isinstance(value, (tuple, list, set, frozenset)):
            pending.extend((item, f"{path}[{index}]") for index, item in enumerate(value))
        elif isinstance(value, MethodType):
            pending.extend(((value.__self__, f"{path}.__self__"), (value.__func__, f"{path}.__func__")))
        elif isinstance(value, FunctionType):
            pending.extend((getattr(value, name), f"{path}.{name}") for name in ("__defaults__", "__kwdefaults__"))
            for name, cell in zip(value.__code__.co_freevars, value.__closure__ or (), strict=True):
                try:
                    item = cell.cell_contents
                except ValueError:
                    continue
                pending.append((item, f"{path}.closure.{name}"))
        elif isinstance(value, partial):
            pending.extend((getattr(value, name), f"{path}.{name}") for name in ("func", "args", "keywords"))
        elif isinstance(value, ReferenceType):
            pending.append((value(), f"{path}.referent"))
        else:
            if hasattr(value, "__dict__"):
                pending.extend((item, f"{path}.{name}") for name, item in vars(value).items())
            for cls in type(value).__mro__:
                if isinstance(value, torch.nn.Module) and not cls.__module__.startswith(("torch.", "builtins")):
                    pending.extend((item, f"{path}.{cls.__name__}.{name}") for name, item in vars(cls).items()
                                   if not name.startswith("__") and not isinstance(item, FunctionType))
                slots = cls.__dict__.get("__slots__", ())
                for slot in (slots,) if isinstance(slots, str) else slots:
                    name = f"_{cls.__name__.lstrip('_')}{slot}" if slot.startswith("__") and not slot.endswith("__") else slot
                    if hasattr(value, name):
                        pending.append((getattr(value, name), f"{path}.{name}"))
    return None


@contextmanager
def evaluation_scope(model):
    # The ordinary benchmark deletes teacher copies before it instantiates held-out data.
    # If a teacher remains live, examine the object graph and guard pre-bound/raw methods as well.
    have_teachers = bool(_TRAINING_TEACHERS)
    if have_teachers:
        reference = _teacher_reference(model)
        if reference is not None:
            raise TeacherLeakError(f"评测模型引用了训练专用冻结教师 {reference}")
    attempts = []
    token = _EVALUATION_ATTEMPTS.set(attempts)
    previous_trace, previous_profile = sys.gettrace(), sys.getprofile()

    def trace(frame, event, argument):
        code = frame.f_code
        if event == "call" and code.co_argcount and code.co_varnames[0] == "self":
            reject_training_teacher_call(frame.f_locals.get("self"), code.co_name)
        return previous_trace(frame, event, argument) if previous_trace is not None else None

    def profile(frame, event, argument):
        # CPython removes a tracer after its callback raises. Reinstall it if a caller
        # swallows that exception and attempts another pre-bound invocation.
        if attempts and sys.gettrace() is None:
            sys.settrace(trace)
        if previous_profile is not None:
            previous_profile(frame, event, argument)

    try:
        if have_teachers:
            sys.settrace(trace)
            sys.setprofile(profile)
        yield
    finally:
        if have_teachers:
            sys.setprofile(previous_profile)
            sys.settrace(previous_trace)
        _EVALUATION_ATTEMPTS.reset(token)
        if attempts:
            raise TeacherLeakError(f"评测期禁止调用训练专用冻结教师，检测到调用企图 {len(attempts)} 次：{', '.join(attempts)}")
        if have_teachers:
            reference = _teacher_reference(model)
            if reference is not None:
                raise TeacherLeakError(f"评测模型在运行中引用了训练专用冻结教师 {reference}")


def query_logits(model, batch, *, evidence=False):
    output = model(batch.features, return_evidence=True) if evidence else model(batch.features)
    logits = output[0] if evidence else output
    rows = torch.arange(len(batch.docs))
    selected = torch.stack([head[rows, batch.positions] for head in logits], dim=1)
    return (selected, output[1]) if evidence else selected


def supervised_terms(logits, targets):
    active = targets >= 0
    by_head = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-1,
                              reduction="none").reshape_as(targets)
    return active, by_head.sum(dim=1) / active.sum(dim=1)


@dataclass(frozen=True)
class Failures:
    fingerprints: tuple[str, ...]
    wrong_class: torch.Tensor
    failed: torch.Tensor


@torch.no_grad()
def label_failures(teachers, batches):
    """Call frozen models only here, on the prespecified, disjoint fitting data."""
    if tuple(teachers) != TEACHERS or any(
        model.training or any(parameter.requires_grad for parameter in model.parameters())
        for model in teachers.values()
    ):
        raise ValueError("挖难须包含四个冻结且处于评估模式的纯基线")
    start = perf_counter()
    records = []
    matrix = torch.zeros(len(TEACHERS), 4, 2, dtype=torch.int64)
    queries = torch.zeros(4, 2, dtype=torch.int64)
    for batch in batches:
        if any(doc.split != "fit" or doc.task >= 4 for doc in batch.docs):
            raise ValueError("冻结模型只能标注注册的拟合文档")
        wrong_class = torch.stack([query_logits(model, batch).argmax(-1) for model in teachers.values()])
        active = batch.targets >= 0
        failed = (wrong_class != batch.targets) & active
        for group in range(4):
            positions = batch.groups == group
            queries[group] += active[positions].sum(dim=0)
            matrix[:, group, :] += failed[:, positions, :].sum(dim=1)
        records.append(Failures(batch.fingerprints, wrong_class, failed))
    return tuple(records), {
        "teacher_names": list(TEACHERS),
        "failed_by_teacher_group_and_head": matrix.tolist(),
        "active_by_group_and_head": queries.tolist(),
        "fit_forward_calls": len(records) * len(TEACHERS),
        "fit_documents_scored_with_repeats": sum(len(record.fingerprints) for record in records),
        "seconds": perf_counter() - start,
    }


class GroupDRO:
    def __init__(self):
        self.log_weights = torch.zeros(4)

    def objective(self, logits, batch, failures, resource_cost):
        if failures.fingerprints != batch.fingerprints:
            raise ValueError("挖难结果和当前拟合批次指纹不一致")
        if not resource_cost.requires_grad or resource_cost.ndim != 0:
            raise ValueError("训练资源代价须为可微标量")
        active, terms = supervised_terms(logits, batch.targets)
        if len(batch.docs) != len(terms) or not all((batch.groups == group).any() for group in range(4)):
            raise ValueError("group-DRO 步需要四个已见任务都有观测")
        focused = []
        hard_count = 0
        for group, teacher in enumerate(WEAK_TEACHER_BY_GROUP):
            mask = batch.groups == group
            hard = failures.failed[teacher, mask].any(dim=-1)
            hard_count += int(hard.sum())
            example_weights = 1.0 + hard.float()
            focused.append((terms[mask] * example_weights).sum() / example_weights.sum())
        losses = torch.stack(focused)
        with torch.no_grad():
            self.log_weights.add_(DRO_RATE * losses.detach())
            self.log_weights.sub_(torch.logsumexp(self.log_weights, dim=0))
            weights = self.log_weights.exp()
        teacher_classes = failures.wrong_class.unsqueeze(-1)
        wrong = logits.unsqueeze(0).expand(len(TEACHERS), -1, -1, -1)
        wrong = wrong.gather(-1, teacher_classes).squeeze(-1)
        correct = logits.gather(-1, batch.targets.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        violations = F.relu(MARGIN + wrong - correct.unsqueeze(0)) * failures.failed
        margin = violations.sum() / failures.failed.sum().clamp_min(1)
        weighted = (losses * weights).sum()
        total = weighted + MARGIN_WEIGHT * margin + RESOURCE_WEIGHT * resource_cost
        return total, {
            "group_loss": losses.detach().tolist(),
            "weights": weights.tolist(),
            "nonuniform_weights": bool((weights - 0.25).abs().max() > 1e-7),
            "weighting_differs_from_uniform": bool((weighted - terms.mean()).detach().abs() > 1e-7),
            "failure_events": int(failures.failed.sum()),
            "failure_upweighted_documents": hard_count,
            "margin_nonzero_events": int((violations > 0).sum()),
            "resource_nonzero": bool(resource_cost.detach() > 0),
            "resource_cost": float(resource_cost.detach()),
            "margin": float(margin.detach()),
            "base_supervised": float(terms.mean().detach()),
            "active_components": int(active.sum()),
            "total": float(total.detach()),
        }
