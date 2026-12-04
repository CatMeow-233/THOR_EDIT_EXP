"""Deterministic lottery-ticket comparisons on actual MLP and language-model weights."""

from __future__ import annotations

import math
import platform
import statistics
import time
from copy import deepcopy
from dataclasses import dataclass, replace
from numbers import Integral

import torch
from torch import nn
from torch.nn import functional as F

from research_rl.optim_lab.lm_tasks import (
    BatchRecord,
    BatchStream,
    LMConfig,
    check_isolation,
    fingerprint_tensors,
    make_batches,
    make_model,
)

from .pruning_baselines import (
    assert_shuffled,
    assert_sparse_integrity,
    eligible_parameters,
    run_sparse,
    select_masks,
    validate_masks,
)

_DENSITY = 0.10
_LAYOUTS = (("unstructured", 1), ("block_8x8", 8))
_STAGE_SELECTION = ("init", "early_probe")
_TRANSFER_SEARCHERS = {
    "mlp_h128": ("mlp_h64", "equivariant_transfer_h64", "mlp_hidden_width_64_to_128"),
    "lm_4x128": ("lm_2x64", "equivariant_transfer_lm_2x64_to_4x128", "lm_depth_and_width_2x64_to_4x128"),
}


@dataclass(frozen=True)
class _Task:
    name: str
    kind: str
    width: int
    lm: LMConfig | None = None


_TASKS = (
    _Task("mlp_classification_h64", "classification", 64),
    _Task("mlp_classification_h128", "classification", 128),
    _Task("mlp_regression_h64", "regression", 64),
    _Task("mlp_regression_h128", "regression", 128),
    _Task("lm_2x64", "lm", 64, LMConfig(dim=64, layers=2, heads=4, seq_len=12)),
    _Task("lm_4x128", "lm", 128, LMConfig(dim=128, layers=4, heads=4, seq_len=12)),
)


def _seed(*parts):
    return int(fingerprint_tensors(parts)[:15], 16)


def _model(task, seed, device):
    if task.lm is not None:
        return make_model(task.lm, seed, device)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        model = nn.Sequential(nn.Linear(16, task.width), nn.GELU(),
                              nn.Linear(task.width, task.width), nn.GELU(),
                              nn.Linear(task.width, 8))
    return model.to(device)


def _batch_order_hash(batches):
    return fingerprint_tensors(tuple(fingerprint_tensors(pair) for pair in batches))


def _mlp_batches(task, seed, shard, kind, *, steps, batch_size, device):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    teacher_rng = torch.Generator(device="cpu").manual_seed(_seed("fixed-teacher", task.kind))
    x = torch.randn(steps, batch_size, 16, generator=generator)
    if kind == "new":
        x[..., ::2].mul_(1.45).add_(0.35)
        x[..., 1::2].mul_(0.75)
    w1 = torch.randn(16, 48, generator=teacher_rng) / math.sqrt(16)
    w2 = torch.randn(48, 32, generator=teacher_rng) / math.sqrt(48)
    w3 = torch.randn(32, 8, generator=teacher_rng) / math.sqrt(32)
    target = 1.7 * ((x @ w1).tanh() @ w2).tanh() @ w3 + 0.25 * x[..., :8]
    y = target.argmax(-1) if task.kind == "classification" else target
    cpu_batches = tuple(zip(x.unbind(), y.unbind(), strict=True))
    records = tuple(BatchRecord(f"{task.name}:{shard}:{seed}:{index}", fingerprint_tensors((a, b)))
                    for index, (a, b) in enumerate(zip(x.flatten(0, 1), y.flatten(0, 1), strict=True)))
    batches = tuple(zip(x.to(device).unbind(), y.to(device).unbind(), strict=True))
    return BatchStream(batches, records, seed, shard, kind, _batch_order_hash(cpu_batches))


def _stream(task, seed, role, device, *, steps, batch_size):
    kind = "new" if role == "eval_ood" else "old"
    if task.lm is not None:
        return make_batches(task.lm, seed, role, kind, steps=steps, batch_size=batch_size, device=device)
    return _mlp_batches(task, seed, role, kind, steps=steps, batch_size=batch_size, device=device)


def assert_role_stream(stream, *, seed, shard, kind=None):
    """Reject a wrong role, wrong seed, or mutated actual ordered batch tensor."""
    if not isinstance(stream, BatchStream) or (stream.seed, stream.shard) != (seed, shard):
        raise ValueError("seed or data shard differs from the preregistered role")
    if kind is not None and stream.kind != kind:
        raise ValueError("data distribution differs from the preregistered role")
    if _batch_order_hash(stream) != stream.batch_order_hash:
        raise ValueError("actual data order or content differs from its ledger")


def _validate_roles(streams, seed_manifest):
    if set(streams) != set(seed_manifest):
        raise ValueError("data roles and seed manifest differ")
    for role, stream in streams.items():
        assert_role_stream(stream, seed=seed_manifest[role], shard=role,
                           kind="new" if role == "eval_ood" else "old")
    result = check_isolation(streams, seed_manifest)
    if not result["passed"]:
        raise ValueError("data isolation failed: " + "; ".join(result["errors"]))
    return result


def _loss(task, model, batch):
    x, y = batch
    predictions = model(x)
    if task.kind == "regression":
        return F.mse_loss(predictions, y)
    return F.cross_entropy(predictions.reshape(-1, predictions.shape[-1]), y.reshape(-1))


@torch.no_grad()
def _evaluate(task, model, stream):
    model.eval()
    squared_or_nll = correct = count = 0
    for x, y in stream:
        prediction = model(x)
        count += y.numel()
        if task.kind == "regression":
            squared_or_nll += float(F.mse_loss(prediction, y, reduction="sum"))
        else:
            squared_or_nll += float(F.cross_entropy(
                prediction.reshape(-1, prediction.shape[-1]), y.reshape(-1), reduction="sum"))
            correct += int(torch.count_nonzero(prediction.argmax(dim=-1) == y))
    loss = squared_or_nll / count
    if not math.isfinite(loss):
        raise ValueError("nonfinite held-out loss")
    result = {"loss": loss, "samples_or_tokens": count}
    if task.kind == "regression":
        result["rmse"] = math.sqrt(loss)
    else:
        result["accuracy"] = correct / count
        if task.kind == "lm":
            result["perplexity"] = math.exp(loss)
    return result


def _parameter_accounting(model, units, block_size):
    eligible = eligible_parameters(model)
    common = {name: param.numel() for name, param in model.named_parameters() if name not in eligible}
    sizes = {name: param.numel() for name, param in eligible.items()}
    eligible_count = sum(sizes.values())
    common_count = sum(common.values())
    active = units * block_size**2
    total = eligible_count + common_count
    return {
        "eligible_weights": eligible_count, "eligible_by_tensor": sizes,
        "eligible_shapes": {name: list(param.shape) for name, param in eligible.items()},
        "common_uncompressed_parameters": common_count, "common_by_tensor": common,
        "public_parameters_frozen": True, "original_model_parameters": total,
        "active_eligible_weights": active, "active_units": units,
        "eligible_retention": active / eligible_count,
        "full_model_retained_with_common": active + common_count,
        "full_model_retention": (active + common_count) / total,
        "requested_eligible_retention": _DENSITY,
        "rounding": "nearest complete unit; ties round up",
    }


def _imp(initial, stream, loss_fn, *, block_size, keep_units, round_steps, lr):
    start = time.perf_counter()
    total_units = sum(weight.numel() for weight in eligible_parameters(initial).values()) // block_size**2
    masks = select_masks(initial, density=1.0, block_size=block_size)
    rounds = []
    original_fingerprint = fingerprint_tensors(initial.state_dict())
    for index in range(1, 4):
        model = deepcopy(initial)
        rewind_hash = fingerprint_tensors(model.state_dict())
        if rewind_hash != original_fingerprint:
            raise RuntimeError("IMP did not rewind the actual initial weights")
        used = stream[(index - 1) * round_steps:index * round_steps]
        trained = run_sparse(model, masks, used, loss_fn, lr=lr, block_size=block_size)
        scheduled = total_units * (keep_units / total_units)**(index / 3)
        target = min(sum(trained["layer_units"].values()), max(keep_units, math.floor(scheduled + 0.5)))
        if index == 3:
            target = keep_units
        # Score inactive coordinates below all magnitudes to preserve nested sets.
        scores = {name: weight.detach().abs().masked_fill(~masks[name], -1)
                  for name, weight in eligible_parameters(model).items()}
        narrowed = select_masks(model, "scores", scores=scores, block_size=block_size, keep_units=target)
        if any(torch.count_nonzero(narrowed[name] & ~masks[name]) for name in masks):
            raise RuntimeError("IMP selected coordinates outside the previous round mask")
        validate_masks(model, narrowed, block_size=block_size, expected_units=target)
        rounds.append({"round": index, "before_active_units": sum(trained["layer_units"].values()),
                       "after_active_units": target, "rewind_state_hash": rewind_hash,
                       "training_batch_order_hash": _batch_order_hash(used), "optimizer_steps": round_steps,
                       "training_forwards": trained["training_forwards"],
                       "training_backwards": trained["training_backwards"],
                       "sparse_step_audit": trained["step_audit"],
                       "training_seconds": trained["training_seconds"],
                       "before_mask_hash": trained["initial_mask_hash"],
                       "after_mask_hash": fingerprint_tensors(narrowed)})
        masks = narrowed
    return masks, {"rounds": rounds, "optimizer_steps": round_steps * len(rounds),
                   "training_forwards": round_steps * len(rounds),
                   "training_backwards": round_steps * len(rounds), "seconds": time.perf_counter() - start}


def _cost(start, *, forwards=0, backwards=0, optimizer_steps=0):
    return {"seconds": time.perf_counter() - start, "training_forwards": forwards,
            "training_backwards": backwards, "optimizer_steps": optimizer_steps}


def _distilled_targets(task, model, stream, lr):
    """Teacher scores from actual dense training, using only the supplied role stream."""
    weights = eligible_parameters(model)
    optimizer = torch.optim.SGD(weights.values(), lr=lr, momentum=0.9)
    initial = {name: weight.detach().clone() for name, weight in weights.items()}
    for batch in stream[2:]:
        grads = torch.autograd.grad(_loss(task, model, batch), tuple(weights.values()))
        for weight, grad in zip(weights.values(), grads, strict=True):
            weight.grad = grad
        optimizer.step()
    changes = tuple((weight.detach() - initial[name]).abs() for name, weight in weights.items())
    scale = sum(float(delta.sum()) for delta in changes) / sum(delta.numel() for delta in changes)
    return tuple(delta / (delta + max(scale, 1e-12)) for delta in changes)


def _assert_reinit(initial, reinit):
    eligible = eligible_parameters(initial)
    old = dict(initial.named_parameters())
    new = dict(reinit.named_parameters())
    if set(old) != set(new) or any(torch.equal(old[name], new[name]) for name in eligible):
        raise ValueError("fresh eligible initialization did not change each real weight tensor")
    if any(not torch.equal(old[name], new[name]) for name in old.keys() - eligible.keys()):
        raise ValueError("common initialization changed in the same-mask control")


def _negative_controls(device):
    def rejected(callback):
        try:
            callback()
        except ValueError:
            return True
        return False

    task = _TASKS[0]
    model = _model(task, 17, device)
    masks = select_masks(model, "random", seed=42)
    shuffled = select_masks(model, "shuffle", seed=7, reference=masks)
    altered = {name: mask.clone() for name, mask in shuffled.items()}
    entries = iter(altered.values())
    first, second = next(entries), next(entries)
    first.flatten()[(~first).flatten().nonzero()[0]] = True
    second.flatten()[second.flatten().nonzero()[0]] = False
    batch_stream = _stream(task, 11, "train", device, steps=2, batch_size=4)
    changed_x = batch_stream[0][0].clone()
    changed_x[0, 0] += 1
    changed_batches = ((changed_x, batch_stream[0][1]), *batch_stream[1:])
    corrupt = replace(batch_stream, batches=changed_batches)
    declarations = {"train": 11, "eval_iid": 12}
    eval_stream = _stream(task, 12, "eval_iid", device, steps=2, batch_size=4)
    injected = replace(batch_stream, seed=12, shard="eval_iid")
    probes = {
        "unshuffled_set_rejected": rejected(lambda: assert_shuffled(model, masks, masks)),
        "layer_count_mismatch_rejected": rejected(lambda: assert_shuffled(model, altered, masks)),
        "global_count_mismatch_rejected": rejected(lambda: validate_masks(
            model, masks, expected_units=sum(int(m.sum()) for m in masks.values()) - 1)),
        "wrong_seed_rejected": rejected(lambda: assert_role_stream(batch_stream, seed=12, shard="train")),
        "wrong_shard_rejected": rejected(lambda: assert_role_stream(eval_stream, seed=12, shard="train")),
        "mutated_data_rejected": rejected(lambda: assert_role_stream(corrupt, seed=11, shard="train")),
        "cross_role_data_reuse_rejected": rejected(lambda: _validate_roles(
            {"train": batch_stream, "eval_iid": injected}, declarations)),
    }
    weights = eligible_parameters(model)
    optimizer = torch.optim.SGD(weights.values(), lr=0.05, momentum=0.9)
    for name, weight in weights.items():
        weight.grad = torch.zeros_like(weight)
        optimizer.state[weight]["momentum_buffer"] = torch.zeros_like(weight)
        with torch.no_grad():
            weight.masked_fill_(~masks[name], 0)
    first_name, first_weight = next(iter(weights.items()))
    index = (~masks[first_name]).nonzero(as_tuple=True)
    actual_tensors = {"weight": first_weight, "gradient": first_weight.grad,
                      "momentum": optimizer.state[first_weight]["momentum_buffer"]}
    with torch.no_grad():
        for label, tensor in actual_tensors.items():
            tensor[index[0][0], index[1][0]] = 1
            probes[f"offmask_{label}_resurrection_rejected"] = rejected(
                lambda: assert_sparse_integrity(model, masks, optimizer, require_grad=True))
            tensor[index[0][0], index[1][0]] = 0
    return probes


def _fit_group(task):
    return task.name if task.lm is not None else f"mlp_h{task.width}"


def _settings(task, quick):
    if task.lm is not None:
        return {"steps": 3 if quick else 10, "round_steps": 1 if quick else 3, "batch_size": 4 if quick else 8,
                "evaluation_steps": 1 if quick else 3, "evaluation_batch_size": 8,
                "lr": 0.14, "rigl_steps": (2,) if quick else (3, 6, 8)}
    return {"steps": 4 if quick else 18, "round_steps": 1 if quick else 6, "batch_size": 12 if quick else 40,
            "evaluation_steps": 1 if quick else 4, "evaluation_batch_size": 64,
            "lr": 0.14, "rigl_steps": (2,) if quick else (5, 10, 14)}


def _search_axes(search, task, names):
    return (None, ()) if task.lm is None else search.tiny_causal_lm_axes(tuple(names))


def _fit_ticket_searchers(search, device, quick):
    groups = {}
    reports = {}
    all_streams = {"fit": [], "dev": []}
    representatives = [_TASKS[0], _TASKS[1], *_TASKS[-2:]]
    for representative in representatives:
        started = time.perf_counter()
        group = _fit_group(representative)
        episodes = (1, 1) if quick else ((4, 2) if representative.lm is None else (2, 1))
        examples = {"fit": [], "dev": []}
        records = {}
        seed_manifest = {}
        ledgers = []
        for partition, count in zip(examples, episodes, strict=True):
            for index in range(count):
                task = representative
                if representative.lm is None and index % 2:
                    task = next(candidate for candidate in _TASKS
                                if candidate.width == representative.width and candidate.kind == "regression")
                role = f"{partition}_{index}"
                model_seed = _seed("search-initialization", group, role)
                data_seed = _seed("search-data", group, role)
                stream = _stream(task, data_seed, role, device, steps=4 if quick else 7,
                                 batch_size=4 if task.lm is not None else 16)
                records[role], seed_manifest[role] = stream, data_seed
                all_streams[partition].append(stream)
                model = _model(task, model_seed, device)
                names = tuple(eligible_parameters(model))
                axes, fixed = _search_axes(search, task, names)
                lr = _settings(task, quick)["lr"]
                identity = f"{group}:{role}"
                probe = search.collect_probe(model, names, stream[:2], lambda net, batch: _loss(task, net, batch),
                                             lr=lr, axes=axes, fixed_axes=fixed, sample_id=identity)
                teacher_started = time.perf_counter()
                targets = _distilled_targets(task, model, stream, lr)
                teacher = _cost(teacher_started, forwards=len(stream) - 2, backwards=len(stream) - 2,
                                optimizer_steps=len(stream) - 2)
                examples[partition].append(search.FitExample(probe.snapshot, targets, identity))
                ledgers.append({"partition": partition, "task": task.name, "model_seed": model_seed,
                                "stream": stream.summary, "probe": probe.report(), "teacher": teacher})
        isolation = _validate_roles(records, seed_manifest)
        epochs = 1 if quick else (12 if representative.lm is None else 2)
        searchers = search.fit_searchers(examples["fit"], examples["dev"], seed=_seed("fit-models", group),
                                         epochs=epochs, width=8 if representative.lm is None else 4)
        groups[group] = searchers
        reports[group] = {"fit": searchers.fit_report, "isolated_episodes": isolation,
                          "episode_work": ledgers, "seconds": time.perf_counter() - started,
                          "flat_control_inputs": "identical named weight shape, stage features, and episodes",
                          "teacher_targets": "actual later dense SGD absolute movement, scaled by global mean movement"}
    return groups, reports, all_streams


def _frozen_state(fitted, method, stage, *, expected=None, phase):
    model = fitted.models[method, stage]
    if any(module.training for module in model.modules()) or any(p.requires_grad for p in model.parameters()):
        raise RuntimeError(f"searcher must remain frozen and in evaluation mode at {phase}: {stage}/{method}")
    state = fingerprint_tensors(model.state_dict())
    if expected is not None and state != expected:
        raise RuntimeError(f"frozen searcher state changed at {phase}: {stage}/{method}")
    return state


def _group_states(fitted, *, expected=None, phase):
    keys = {f"{stage}/{method}" for method, stage in fitted.models}
    if expected is not None and set(expected) != keys:
        raise RuntimeError(f"frozen searcher roster changed at {phase}")
    states = {}
    for method, stage in sorted(fitted.models):
        key = f"{stage}/{method}"
        reference = expected[key] if expected is not None else None
        states[key] = _frozen_state(fitted, method, stage, expected=reference, phase=phase)
    return states


def _guarded_predict(fitted, snapshot, *, method, stage, expected):
    before = _frozen_state(fitted, method, stage, expected=expected, phase="before prediction")
    scores = fitted.predict(snapshot, method=method, stage=stage)
    after = _frozen_state(fitted, method, stage, expected=expected, phase="after prediction")
    return scores, {"state_dict_before": before, "state_dict_after": after}


def _searcher_guard_negatives(search, fitted, device):
    # Exercise the actual production inference path on an isolated copy of a real fitted scorer.
    fitted = deepcopy(fitted)
    task = next(task for task in _TASKS if task.name == "lm_2x64")
    initial = _model(task, _seed("searcher-guard-negative-control"), device)
    weights = eligible_parameters(initial)
    axes, fixed = _search_axes(search, task, weights)
    snapshot = search.Snapshot(tuple(weights.values()), axes=axes, fixed_axes=fixed,
                               sample_id="searcher-guard-negative-control")
    method, stage = "equivariant", "init"
    expected = _frozen_state(fitted, method, stage, phase="before injection")
    model = fitted.models[method, stage]
    parameter = next(model.parameters()).view(-1)
    saved = parameter[0].detach().clone()

    def mutate(*_):
        with torch.no_grad():
            parameter[0].add_(1)

    def rejected(phase):
        try:
            _guarded_predict(fitted, snapshot, method=method, stage=stage, expected=expected)
        except RuntimeError as error:
            if str(error) == f"frozen searcher state changed at {phase}: {stage}/{method}":
                return True
            raise
        return False

    mutate()
    try:
        rejected_before = rejected("before prediction")
    finally:
        with torch.no_grad():
            parameter[0].copy_(saved)
    hook = model.register_forward_hook(mutate)
    try:
        rejected_after = rejected("after prediction")
    finally:
        hook.remove()
    return {
        "frozen_searcher_parameter_tamper_before_prediction_rejected": rejected_before,
        "frozen_searcher_parameter_tamper_during_prediction_rejected": rejected_after,
    }


def _case_inputs(task, replicate, device, quick):
    settings = _settings(task, quick)
    lengths = {"discovery": 2, "train": settings["steps"], "imp": 3 * settings["round_steps"],
               "eval_iid": settings["evaluation_steps"], "eval_ood": settings["evaluation_steps"]}
    data_seeds = {role: _seed("formal-data", task.name, replicate, role) for role in lengths}
    streams = {
        role: _stream(task, data_seeds[role], role, device, steps=steps,
                      batch_size=settings["evaluation_batch_size"] if role.startswith("eval")
                      else settings["batch_size"])
        for role, steps in lengths.items()
    }
    isolation = _validate_roles(streams, data_seeds)
    initial_seeds = {role: _seed("formal-model", task.name, replicate, role) for role in ("theta0", "theta0_prime")}
    initial = _model(task, initial_seeds["theta0"], device)
    independent = _model(task, initial_seeds["theta0_prime"], device)
    eligible = eligible_parameters(initial)
    independent_weights = eligible_parameters(independent)
    rerandomized = deepcopy(initial)
    with torch.no_grad():
        for name, param in eligible_parameters(rerandomized).items():
            param.copy_(independent_weights[name])
    _assert_reinit(initial, rerandomized)
    return {
        "initial": initial, "rerandomized": rerandomized, "streams": streams, "settings": settings,
        "data_isolation": isolation, "initial_seeds": initial_seeds,
        "initial_state_hashes": {"theta0": fingerprint_tensors(initial.state_dict()),
                                 "theta0_prime": fingerprint_tensors(rerandomized.state_dict())},
        "initial_eligible_hashes": {
            "theta0": fingerprint_tensors(tuple(eligible.values())),
            "theta0_prime": fingerprint_tensors(tuple(eligible_parameters(rerandomized).values())),
        },
        "common_initialization_hash": fingerprint_tensors(
            {name: param for name, param in initial.named_parameters() if name not in eligible}),
    }


def _learned_scores(search, task, replicate, case, searchers, fit_states, *, audit_permutation):
    initial, streams, settings = case["initial"], case["streams"], case["settings"]
    names = tuple(eligible_parameters(initial))
    axes, fixed = _search_axes(search, task, names)
    identity = f"{task.name}:formal:{replicate}"
    snapshots = {
        "init": search.Snapshot(tuple(eligible_parameters(initial).values()), axes=axes,
                                fixed_axes=fixed, sample_id=identity)
    }
    probe = search.collect_probe(initial, names, streams["discovery"],
                                 lambda net, batch: _loss(task, net, batch),
                                 lr=settings["lr"], axes=axes, fixed_axes=fixed, sample_id=identity)
    snapshots["early_probe"] = probe.snapshot
    if probe.theta0_hash != case["initial_state_hashes"]["theta0"] or (
            probe.theta0_hash != fingerprint_tensors(initial.state_dict())):
        raise RuntimeError("early probe modified the actual theta0 model")
    if (probe.forwards, probe.backwards, probe.optimizer_steps) != (2, 2, 2):
        raise RuntimeError("early probe must use exactly two training steps")
    target = _fit_group(task)
    invariance = None
    if audit_permutation:
        forward = (
            {"paired_forward": search.sequential_linear_forward(initial, names)} if task.lm is None
            else {"forward": search.tiny_causal_lm_forward(initial, names)}
        )
        before = _group_states(searchers[target], expected=fit_states[target], phase="before permutation audit")
        invariance = search.permutation_gates(
            searchers[target], probe.snapshot, inputs=streams["discovery"][0][0][:4],
            seed=_seed("permutation-audit", task.name, replicate), **forward,
        )
        after = _group_states(searchers[target], expected=fit_states[target], phase="after permutation audit")
        invariance["searcher_state_dicts"] = {"before": before, "after": after}
    sources = [(target, method, method, "same_shape") for method in ("equivariant", "flat_mlp")]
    if target in _TRANSFER_SEARCHERS:
        source, label, scope = _TRANSFER_SEARCHERS[target]
        sources.append((source, "equivariant", label, scope))
    rows = {}
    for source, method, label, scope in sources:
        scorer = searchers[source]
        for stage in _STAGE_SELECTION:
            started = time.perf_counter()
            scores, fingerprints = _guarded_predict(
                scorer, snapshots[stage], method=method, stage=stage, expected=fit_states[source][f"{stage}/{method}"],
            )
            provenance = {"scope": scope, "fit_group": source, "target_group": target, "method": method,
                          "feature_stage": stage, "fit_weight_shapes": scorer.flat_shape,
                          "target_weight_shapes": snapshots[stage].shape, **fingerprints}
            if source != target:
                provenance["same_shape_control"] = f"{method}_{stage}"
            rows[f"{label}_{stage}"] = {"scores": dict(zip(names, scores, strict=True)),
                                        "searcher": provenance, "scoring_seconds": time.perf_counter() - started}
    return rows, probe.report(), invariance


def _run_layout(task, replicate, case, layout, block_size, learned, probe, dense_reference=None):
    initial, streams, settings = case["initial"], case["streams"], case["settings"]
    loss_fn = lambda model, batch: _loss(task, model, batch)
    trial_rows, audit_pairs = {}, {}
    random_seed = _seed("mask-selection", task.name, replicate, layout)
    started = time.perf_counter()
    random_masks = select_masks(initial, "random", block_size=block_size, seed=random_seed)
    random_cost = _cost(started)
    counts = validate_masks(initial, random_masks, block_size=block_size)
    keep = sum(counts.values())

    def evaluate(name, masks, *, selection=None, variant="theta0", rigl=False):
        started = time.perf_counter()
        if name != "dense":
            validate_masks(initial, masks, block_size=block_size, expected_units=keep)
        net = deepcopy(initial if variant == "theta0" else case["rerandomized"])
        actual_state = fingerprint_tensors(net.state_dict())
        if actual_state != case["initial_state_hashes"][variant]:
            raise RuntimeError("actual branch initial state differs from the declared policy")
        trained = run_sparse(net, masks, streams["train"], loss_fn, lr=settings["lr"],
                             block_size=block_size, rigl_steps=settings["rigl_steps"] if rigl else ())
        actual_masks = trained.pop("masks")
        if not rigl and not all(torch.equal(masks[key], actual_masks[key]) for key in masks):
            raise RuntimeError("static training changed the actual mask set")
        end_eval_start = time.perf_counter()
        held_out = {split: _evaluate(task, net, streams[split]) for split in ("eval_iid", "eval_ood")}
        row = {"seed": case["initial_seeds"][variant], "initial_variant": variant,
               "initial_state_hash": actual_state,
               "train_order_hash": streams["train"].batch_order_hash,
               "selection": selection, "held_out": held_out,
               "evaluation_forwards": len(streams["eval_iid"]) + len(streams["eval_ood"]),
               "evaluation_seconds": time.perf_counter() - end_eval_start,
               "seconds_with_evaluation": time.perf_counter() - started, **trained}
        selection_cost = (selection or {}).get("cost", {})
        row["standalone_optimizer_steps_including_selection"] = (
            row["optimizer_steps"] + selection_cost.get("optimizer_steps", 0))
        row["standalone_forward_calls_including_selection"] = (
            row["training_forwards"] + selection_cost.get("training_forwards", 0))
        row["standalone_backward_calls_including_selection"] = (
            row["training_backwards"] + selection_cost.get("training_backwards", 0))
        trial_rows[name] = row
        return row

    def paired(name, masks, selection, *, shuffle=True):
        original = evaluate(name, masks, selection=selection)
        searcher = selection.get("searcher", {})
        shared = {}
        if searcher.get("fit_group") == "lm_2x64" and searcher.get("target_group") == "lm_4x128":
            shared = {"searcher": searcher, "shared_searcher_selection_from": name, "cost": selection["cost"]}
        rerandom = evaluate(f"{name}_theta0_prime", masks, selection={"shared_mask_from": name, **shared},
                            variant="theta0_prime")
        if original["initial_mask_hash"] != rerandom["initial_mask_hash"]:
            raise RuntimeError("same-mask reinitialization lost mask set equality")
        evidence = {"same_mask_reinit": True, "mask_source": name, "same_common_initialization": True,
                    "eligible_initialization_changed": True}
        if shuffle:
            started = time.perf_counter()
            shuffled = select_masks(initial, "shuffle", block_size=block_size, keep_units=keep,
                                    reference=masks, seed=_seed("shuffle", random_seed, name))
            moved = assert_shuffled(initial, shuffled, masks, block_size=block_size)
            shuffle_cost = _cost(started)
            if shared:
                shuffle_cost = {**shared["cost"], "seconds": shared["cost"]["seconds"] + shuffle_cost["seconds"]}
            evaluate(f"{name}_shuffle", shuffled, selection={"paired_to": name, **shared, "cost": shuffle_cost})
            evidence["shuffled_layer_moved_units"] = moved
        audit_pairs[name] = evidence

    if dense_reference is None:
        dense_masks = select_masks(initial, density=1.0, block_size=block_size)
        evaluate("dense", dense_masks, selection={"all_eligible_active": True})
    else:
        dense_row = dict(dense_reference)
        dense_row["step_audit"] = [
            {**row, "active_units": row["active_weights"] // block_size**2} for row in dense_row["step_audit"]
        ]
        dense_row["layer_units"] = {name: count // block_size**2 for name, count in dense_row["layer_units"].items()}
        dense_row["shared_actual_dense_reference"] = True
        trial_rows["dense"] = dense_row
    evaluate("random", random_masks, selection={"cost": random_cost})
    evaluate("rigl", random_masks, selection={"cost": random_cost, "starts_from": "random"}, rigl=True)
    if trial_rows["rigl"]["initial_mask_hash"] != trial_rows["random"]["initial_mask_hash"]:
        raise RuntimeError("RigL and random controls differ at initialization")
    for name in ("magnitude_init", "snip", "synflow"):
        started = time.perf_counter()
        masks = select_masks(initial, name, keep_units=keep, block_size=block_size,
                             loss_fn=loss_fn, batch=streams["discovery"][0])
        calls = int(name != "magnitude_init")
        evaluate(name, masks, selection={"cost": _cost(started, forwards=calls, backwards=calls)})
    masks, imp = _imp(initial, streams["imp"], loss_fn, block_size=block_size,
                      keep_units=keep, round_steps=settings["round_steps"], lr=settings["lr"])
    paired("imp", masks, {"cost": imp, "rewind": "full theta0 and fresh momentum at every round"}, shuffle=False)
    for name, method in learned.items():
        started = time.perf_counter()
        masks = select_masks(initial, "scores", scores=method["scores"], keep_units=keep, block_size=block_size)
        selection_cost = _cost(started)
        selection_cost["seconds"] += method["scoring_seconds"]
        searcher = method["searcher"]
        selection = {"cost": selection_cost, "fit_group": searcher["fit_group"],
                     "feature_stage": searcher["feature_stage"], "searcher": searcher}
        if searcher["feature_stage"] == "early_probe":
            selection["shared_two_step_probe"] = probe
            selection_cost["seconds"] += probe["elapsed_seconds"]
            selection_cost["training_forwards"] = probe["forwards"]
            selection_cost["training_backwards"] = probe["backwards"]
            selection_cost["optimizer_steps"] = probe["optimizer_steps"]
        paired(name, masks, selection)
    tables = _parameter_accounting(initial, keep, block_size)
    dense_loss = trial_rows["dense"]["held_out"]["eval_iid"]["loss"]
    for name, row in trial_rows.items():
        row["held_out_iid_loss_delta_vs_dense"] = row["held_out"]["eval_iid"]["loss"] - dense_loss
    return {"task": task.name, "seed": replicate, "layout": layout, "block_size": block_size,
            "parameter_accounting": tables, "trials": trial_rows, "same_mask_and_shuffle_audit": audit_pairs}


def _aggregate(cases):
    groups = {}
    for case in cases:
        groups.setdefault((case["task"], case["layout"]), []).append(case)
    results = []
    for (task, layout), group in groups.items():
        methods = {}
        for name in group[0]["trials"]:
            rows = [case["trials"][name] for case in group]
            iid = [row["held_out"]["eval_iid"]["loss"] for row in rows]
            ood = [row["held_out"]["eval_ood"]["loss"] for row in rows]
            delta = [row["held_out_iid_loss_delta_vs_dense"] for row in rows]
            result = {"median_iid_loss": statistics.median(iid), "median_ood_loss": statistics.median(ood),
                      "median_iid_loss_delta_vs_dense": statistics.median(delta),
                      "iid_wins_vs_dense": sum(value < 0 for value in delta)}
            comparisons = {}
            for label, control in (("same_mask_reinit", f"{name}_theta0_prime"),
                                   ("layerwise_shuffle", f"{name}_shuffle")):
                if control in group[0]["trials"]:
                    paired_deltas = [loss - case["trials"][control]["held_out"]["eval_iid"]["loss"]
                                     for loss, case in zip(iid, group, strict=True)]
                    comparisons[label] = {"median_loss_delta": statistics.median(paired_deltas),
                                          "wins": sum(value < 0 for value in paired_deltas),
                                          "ties": sum(value == 0 for value in paired_deltas),
                                          "losses": sum(value > 0 for value in paired_deltas)}
            if comparisons:
                result["paired_iid_comparison"] = comparisons
            methods[name] = result
        results.append({"task": task, "layout": layout, "seeds": [case["seed"] for case in group], "methods": methods})
    return results


def _transfer_results(cases):
    task_by_name = {task.name: task for task in _TASKS}
    results = []
    for case in cases:
        task = task_by_name[case["task"]]
        target = _fit_group(task)
        if target not in _TRANSFER_SEARCHERS:
            continue
        source, label, scope = _TRANSFER_SEARCHERS[target]
        keep = case["parameter_accounting"]["active_eligible_weights"]
        trials = case["trials"]
        for stage in _STAGE_SELECTION:
            arm = f"{label}_{stage}"
            same_shape = f"equivariant_{stage}"
            trained, shuffled, control = trials[arm], trials[f"{arm}_shuffle"], trials[same_shape]
            searcher = trained["selection"]["searcher"]
            control_searcher = control["selection"]["searcher"]
            schedules = {(row["initial_state_hash"], row["train_order_hash"], row["optimizer_steps"],
                          row["training_forwards"], row["training_backwards"])
                         for row in (trained, shuffled, control)}
            same_budget = len(schedules) == 1 and all(
                len(row["step_audit"]) == row["optimizer_steps"] > 0
                and all(step["active_weights"] == keep for step in row["step_audit"])
                for row in (trained, shuffled, control)
            )
            shuffle_verified = (shuffled["selection"]["paired_to"] == arm
                                and trained["layer_units"] == shuffled["layer_units"]
                                and arm in case["same_mask_and_shuffle_audit"]
                                and "shuffled_layer_moved_units" in case["same_mask_and_shuffle_audit"][arm])
            target_shapes = searcher["target_weight_shapes"]
            scope_verified = (searcher["scope"] == scope and searcher["fit_group"] == source
                              and searcher["target_group"] == control_searcher["fit_group"] == target
                              and control_searcher["scope"] == "same_shape"
                              and searcher["fit_weight_shapes"] != target_shapes
                              and control_searcher["fit_weight_shapes"] == target_shapes)
            comparisons = {}
            for name, reference in (("layerwise_shuffle", shuffled), ("same_shape_searcher", control)):
                comparisons[name] = {split: trained["held_out"][split]["loss"] - reference["held_out"][split]["loss"]
                                     for split in ("eval_iid", "eval_ood")}
            result = {"task": task.name, "layout": case["layout"], "seed": case["seed"], "arm": arm,
                      "scope": scope, "fit_group": source, "target_group": target, "feature_stage": stage,
                      "active_weights": keep, "same_budget_and_training": same_budget,
                      "shuffle_verified": shuffle_verified, "scope_verified": scope_verified,
                      "held_out_loss_deltas": comparisons}
            if task.lm is not None:
                probe_calls = 2 if stage == "early_probe" else 0
                result["matched_selection_optimizer_steps"] = all(
                    row["standalone_optimizer_steps_including_selection"] - row["optimizer_steps"] == probe_calls
                    for row in (trained, shuffled, control)
                )
            results.append(result)
    return results


def run_ticket(seeds, device="cpu", *, quick=False):
    """Run preregistered lottery baselines and learned selectors on CPU."""
    from . import equivariant_searcher as search

    seeds = tuple(seeds)
    if not seeds or any(isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0 for seed in seeds):
        raise ValueError("seeds must contain nonnegative integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate seed in the formal seed ledger")
    seeds = tuple(int(seed) for seed in seeds)
    device = torch.device(device)
    if device.type != "cpu":
        raise ValueError("the lottery protocol and search models require CPU")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    started = time.perf_counter()
    try:
        negatives = _negative_controls(device)
        searchers, fit, data_ledger = _fit_ticket_searchers(search, device, quick)
        fit_states = {group: _group_states(fitted, phase="after fitting")
                      for group, fitted in searchers.items()}
        guard_negatives = _searcher_guard_negatives(search, searchers["lm_2x64"], device)
        negatives.update(guard_negatives)
        if not all(negatives.values()):
            raise RuntimeError(f"negative controls were not detected: {negatives}")
        fit_seeds = {episode["stream"]["seed"] for details in fit.values() for episode in details["episode_work"]}
        fit_weights = {weight_hash for details in fit.values()
                       for key in ("fit_initialization_hashes", "dev_initialization_hashes")
                       for weight_hash in details["fit"][key]}
        formal_seeds = set()
        cases, inputs = [], []
        for task in _TASKS:
            for seed in seeds:
                case = _case_inputs(task, seed, device, quick)
                streams = case["streams"]
                incoming = {stream.seed for stream in streams.values()}
                if incoming & (fit_seeds | formal_seeds):
                    raise ValueError("formal streams reused fit or other formal task seeds")
                formal_seeds.update(incoming)
                if fit_weights & set(case["initial_eligible_hashes"].values()):
                    raise ValueError("formal initialization reused actual fitted/development weights")
                for role, stream in streams.items():
                    data_ledger.setdefault(f"formal_{role}", []).append(stream)
                scores, probe, invariance = _learned_scores(
                    search, task, seed, case, searchers, fit_states, audit_permutation=seed == seeds[0],
                )
                dense = None
                for layout, block_size in _LAYOUTS:
                    row = _run_layout(task, seed, case, layout, block_size, scores, probe, dense_reference=dense)
                    dense = row["trials"]["dense"]
                    cases.append(row)
                inputs.append({"task": task.name, "seed": seed, "settings": case["settings"],
                               "initial_seeds": case["initial_seeds"], "initial_state_hashes": case["initial_state_hashes"],
                               "initial_eligible_hashes": case["initial_eligible_hashes"],
                               "common_initialization_hash": case["common_initialization_hash"],
                               "data_isolation": case["data_isolation"],
                               "streams": {role: stream.summary for role, stream in streams.items()},
                               "early_probe": probe, "permutation_audit": invariance})
        # At this point each stream already passed live batch verification in its own case.
        global_isolation = check_isolation(
            {role: [record for stream in streams for record in stream.records]
             for role, streams in data_ledger.items()},
            {role: [stream.seed for stream in streams] for role, streams in data_ledger.items()},
        )
        if not global_isolation["passed"]:
            raise ValueError("global role isolation failed: " + "; ".join(global_isolation["errors"]))
        searcher_states = {
            group: {"before": fit_states[group],
                    "after": _group_states(fitted, expected=fit_states[group], phase="after formal training")}
            for group, fitted in searchers.items()
        }
        transfers = _transfer_results(cases)
        lm_transfers = [row for row in transfers if row["target_group"] == "lm_4x128"]
        gates = {"negative_controls_rejected": all(negatives.values()),
                 "frozen_searcher_parameter_tamper_rejected": all(guard_negatives.values()),
                 "searcher_state_dicts_unchanged": all(row["before"] == row["after"] for row in searcher_states.values()),
                 "lm_2x64_to_4x128_transfer_controls": (
                     len(lm_transfers) == len(seeds) * len(_LAYOUTS) * len(_STAGE_SELECTION)
                     and all(row["same_budget_and_training"] and row["shuffle_verified"] and row["scope_verified"]
                             and row["matched_selection_optimizer_steps"]
                             for row in lm_transfers)),
                 "fit_formal_data_seeds_disjoint": not bool(formal_seeds & fit_seeds),
                 "global_seed_sample_id_content_disjoint": global_isolation["passed"],
                 "actual_model_permutations_and_flat_negative_control": all(
                     entry["permutation_audit"]["passed"]
                     for entry in inputs if entry["permutation_audit"] is not None),
                 "every_task_seed_layout_present": len(cases) == len(seeds) * len(_TASKS) * len(_LAYOUTS),
                 "fixed_budget_at_every_step": all(
                     step["active_weights"] == case["parameter_accounting"]["active_eligible_weights"]
                     for case in cases for name, row in case["trials"].items() if name != "dense"
                     for step in row["step_audit"]),
                 "actual_offmask_tensors_clean": all(
                     not any(step[key] for key in ("weight", "gradient", "optimizer_state"))
                     for case in cases for row in case["trials"].values() for step in row["step_audit"]),
                 "same_mask_reinit_verified": all(
                     evidence["same_mask_reinit"] for case in cases
                     for evidence in case["same_mask_and_shuffle_audit"].values()),
                 "rigl_schedule_and_nonzero_growth_signal": all(
                     tuple(event["step"] for event in candidate["trials"]["rigl"]["rigl_events"])
                     == _settings(next(task for task in _TASKS if task.name == candidate["task"]), quick)["rigl_steps"]
                     and all(event["ephemeral_offmask_gradient_nonzeros"] > 0
                             for event in candidate["trials"]["rigl"]["rigl_events"])
                     for candidate in cases),
                 "common_parameters_frozen": all(row["common_unchanged"] for case in cases
                                                 for row in case["trials"].values())}
        return {
            "status": "ok" if all(gates.values()) else "failed", "seeds": list(seeds),
            "quick": quick, "gates": gates, "negative_controls": negatives,
            "cases": cases, "formal_inputs": inputs, "fit": fit, "global_role_isolation": global_isolation,
            "summary": _aggregate(cases), "searcher_state_dicts": searcher_states, "transfer_results": transfers,
            "protocol": {"device": str(device), "cpu_threads": torch.get_num_threads(),
                         "platform": platform.platform(), "torch": str(torch.__version__),
                         "requested_eligible_retention": _DENSITY, "common_frozen_for_comparison": True,
                         "learned_stages": list(_STAGE_SELECTION), "block_score_reduction": "mean",
                         "mask_train_representation": "dense eager over tensors with physical off-mask zeros",
                         "interpretation": "finite-step synthetic quality; no model-capability or hardware throughput claim"},
            "elapsed_seconds": time.perf_counter() - started,
        }
    finally:
        torch.set_num_threads(previous_threads)
