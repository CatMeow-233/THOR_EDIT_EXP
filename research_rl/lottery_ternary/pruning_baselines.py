"""Selection and audited SGD for actual Linear weight coordinates."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from numbers import Integral

import torch
from torch import nn
from torch.func import functional_call

from research_rl.optim_lab.lm_tasks import fingerprint_tensors


def eligible_parameters(model: nn.Module) -> dict[str, nn.Parameter]:
    """Include every distinct trainable Linear weight, including projection heads."""
    linear_weights = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, nn.Linear) and module.weight.ndim == 2
    }
    return {name: param for name, param in model.named_parameters()
            if param.requires_grad and id(param) in linear_weights}


def _check_block_size(weights, block_size):
    if not isinstance(block_size, Integral) or isinstance(block_size, bool) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if not weights or any(any(extent % block_size for extent in weight.shape) for weight in weights.values()):
        raise ValueError("every eligible matrix must tile exactly into complete square blocks")


def _mask_units(mask, block_size):
    return mask[::block_size, ::block_size]


def _expand(units, block_size):
    return units.repeat_interleave(block_size, dim=0).repeat_interleave(block_size, dim=1)


def _unit_scores(score, block_size):
    if block_size == 1:
        return score
    rows, columns = score.shape
    return score.reshape(rows // block_size, block_size, columns // block_size, block_size).mean((1, 3))


def validate_masks(model, masks, *, block_size=1, expected_units=None) -> dict[str, int]:
    """Validate the actual eligible tensors and return their active unit counts."""
    weights = eligible_parameters(model)
    _check_block_size(weights, block_size)
    if not isinstance(masks, Mapping) or set(masks) != set(weights):
        raise ValueError("mask names must equal the actual eligible weight names")
    counts = {}
    for name, weight in weights.items():
        mask = masks[name]
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.shape != weight.shape:
            raise ValueError(f"{name} must have a same-shape boolean mask")
        if mask.device != weight.device:
            raise ValueError(f"{name} mask device differs from the actual weight")
        units = _mask_units(mask, block_size)
        if block_size > 1 and not torch.equal(mask, _expand(units, block_size)):
            raise ValueError(f"{name} has partial blocks")
        counts[name] = int(torch.count_nonzero(units))
    if expected_units is not None and sum(counts.values()) != expected_units:
        raise ValueError("global active mask budget mismatch")
    return counts


def assert_shuffled(model, masks, reference, *, block_size=1) -> dict[str, int]:
    """Require identical layer counts and changed sets wherever a choice exists."""
    counts = validate_masks(model, masks, block_size=block_size)
    expected = validate_masks(model, reference, block_size=block_size)
    if counts != expected:
        raise ValueError("shuffled layer counts differ from reference")
    moved = {}
    for name, count in counts.items():
        original = _mask_units(reference[name], block_size)
        shuffled = _mask_units(masks[name], block_size)
        if 0 < count < original.numel() and torch.equal(original, shuffled):
            raise ValueError(f"{name} was left unshuffled despite available positions")
        moved[name] = int(torch.count_nonzero(original & ~shuffled))
    return moved


def _take_global(scores, keep, *, available=None, largest=True):
    names = list(scores)
    flat_scores = torch.cat([score.reshape(-1) for score in scores.values()])
    if available is None:
        ranked = flat_scores
    else:
        flat_allowed = torch.cat([available[name].reshape(-1) for name in names])
        ranked = flat_scores.masked_fill(~flat_allowed, -torch.inf if largest else torch.inf)
    selected = torch.zeros_like(flat_scores, dtype=torch.bool)
    if keep:
        selected[ranked.topk(keep, largest=largest, sorted=False).indices] = True
    return {name: part.reshape(scores[name].shape)
            for name, part in zip(names, selected.split([score.numel() for score in scores.values()]), strict=True)}


class _FunctionalModel:
    def __init__(self, model, replacements):
        self.model = model
        self.replacements = replacements

    def __getattr__(self, name):
        return getattr(self.model, name)

    def __call__(self, *args, **kwargs):
        return functional_call(self.model, self.replacements, args, kwargs)


def _check_seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("mask seed must be a nonnegative integer")


def select_masks(model, method="magnitude", *, density=0.10, block_size=1, seed=0,
                 loss_fn=None, batch=None, reference=None, scores=None, keep_units=None):
    """Return same-shape boolean masks using a global element or whole-block budget.

    A precise keep_units overrides density. Density rounds to the nearest integer
    unit with ties rounded up. In SynFlow, supply example input as batch or (x, y).
    """
    _check_seed(seed)
    weights = eligible_parameters(model)
    _check_block_size(weights, block_size)
    total_units = sum(weight.numel() for weight in weights.values()) // block_size**2
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    if method == "shuffle":
        counts = validate_masks(model, reference, block_size=block_size, expected_units=keep_units)
        result = {}
        for name, active in counts.items():
            original = _mask_units(reference[name], block_size)
            selected = torch.zeros(original.numel(), dtype=torch.bool)
            selected[torch.randperm(original.numel(), generator=generator)[:active]] = True
            selected = selected.reshape(original.shape).to(original.device)
            if 0 < active < original.numel() and torch.equal(original, selected):
                flat = selected.reshape(-1)
                removed = flat.nonzero()[0]
                grown = (~flat).nonzero()[0]
                flat[removed] = False
                flat[grown] = True
            result[name] = _expand(selected, block_size)
        assert_shuffled(model, result, reference, block_size=block_size)
        return result

    if keep_units is None:
        if isinstance(density, bool) or not (0 <= density <= 1):
            raise ValueError("density must be in [0, 1]")
        keep_units = math.floor(density * total_units + 0.5)
    if (isinstance(keep_units, bool) or not isinstance(keep_units, Integral)
            or not 0 <= keep_units <= total_units):
        raise ValueError("keep_units must be an integer within the eligible budget")
    keep_units = int(keep_units)

    if method == "random":
        flat = torch.zeros(total_units, dtype=torch.bool)
        flat[torch.randperm(total_units, generator=generator)[:keep_units]] = True
        shapes = {name: (weight.shape[0] // block_size, weight.shape[1] // block_size)
                  for name, weight in weights.items()}
        chunks = flat.split([math.prod(shape) for shape in shapes.values()])
        return {name: _expand(chunk.reshape(shapes[name]).to(weight.device), block_size)
                for (name, weight), chunk in zip(weights.items(), chunks, strict=True)}
    if method in {"magnitude", "magnitude_init"}:
        scores = {name: weight.detach().abs() for name, weight in weights.items()}
    elif method == "snip":
        if loss_fn is None or batch is None:
            raise ValueError("SNIP requires an actual loss function and training batch")
        grads = torch.autograd.grad(loss_fn(model, batch), tuple(weights.values()))
        scores = {name: (weight.detach() * grad).abs()
                  for (name, weight), grad in zip(weights.items(), grads, strict=True)}
    elif method == "synflow":
        if batch is None:
            raise ValueError("SynFlow requires an example input shape")
        inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
        if not isinstance(inputs, torch.Tensor):
            raise ValueError("SynFlow requires tensor inputs")
        # Absolute weights for the entire graph, with ephemeral eligible leaves.
        abs_params = {name: param.detach().abs().requires_grad_(name in weights)
                      for name, param in model.named_parameters()}
        prediction = functional_call(model, abs_params, (torch.ones_like(inputs[:1]),))
        grads = torch.autograd.grad(prediction.sum(), tuple(abs_params[name] for name in weights))
        scores = {name: (abs_params[name].detach() * grad).abs()
                  for name, grad in zip(weights, grads, strict=True)}
    elif method != "scores":
        raise ValueError(f"unknown selection method {method!r}")

    if not isinstance(scores, Mapping) or set(scores) != set(weights):
        raise ValueError("score names must equal the actual eligible weight names")
    aggregate = {}
    for name, weight in weights.items():
        score = scores[name]
        if (not isinstance(score, torch.Tensor) or score.shape != weight.shape or score.is_complex()
                or score.dtype == torch.bool):
            raise ValueError(f"{name} scores must be same-shape real values")
        score = score.detach().to(device=weight.device, dtype=torch.float32)
        if not torch.isfinite(score).all():
            raise ValueError(f"{name} scores must be finite")
        aggregate[name] = _unit_scores(score, block_size)
    units = _take_global(aggregate, keep_units)
    return {name: _expand(mask, block_size) for name, mask in units.items()}


def assert_sparse_integrity(model, masks, optimizer=None, *, require_grad=False) -> dict[str, int]:
    """Read the real parameter, gradient, and per-coordinate optimizer state."""
    weights = eligible_parameters(model)
    if set(weights) != set(masks):
        raise ValueError("audit masks must cover the actual eligible weights")
    counts = {"weight": 0, "gradient": 0, "optimizer_state": 0}
    for name, weight in weights.items():
        mask = masks[name]
        state = optimizer.state.get(weight, {}) if optimizer is not None else {}
        if mask.shape != weight.shape or mask.dtype != torch.bool:
            raise ValueError(f"invalid audit mask for {name}")
        tensors = {"weight": (weight.detach(),), "gradient": (weight.grad,),
                   "optimizer_state": tuple(value for value in state.values()
                                            if isinstance(value, torch.Tensor) and value.shape == weight.shape)}
        if require_grad and weight.grad is None:
            raise ValueError(f"missing actual gradient for {name}")
        for key, values in tensors.items():
            counts[key] += sum(int(torch.count_nonzero(value.masked_fill(mask, 0)))
                               for value in values if value is not None)
    if any(counts.values()):
        raise ValueError(f"off-mask resurrection in actual tensors: {counts}")
    return counts


def _regrow(model, masks, weights, common, optimizer, loss_fn, batch, block_size, drop_fraction):
    # Assign gradients only to independent leaves at the current zero-masked values.
    ephemeral = {name: weight.detach().clone().requires_grad_() for name, weight in weights.items()}
    loss = loss_fn(_FunctionalModel(model, common | ephemeral), batch)
    gradients = torch.autograd.grad(loss, tuple(ephemeral.values()))
    if any(weight.grad is not None for weight in ephemeral.values()):
        raise RuntimeError("dense growth backward unexpectedly populated a leaf gradient")
    assert_sparse_integrity(model, masks, optimizer, require_grad=True)
    unit_masks = {name: _mask_units(mask, block_size) for name, mask in masks.items()}
    active = sum(int(torch.count_nonzero(mask)) for mask in unit_masks.values())
    empty = sum(mask.numel() for mask in unit_masks.values()) - active
    count = min(max(1, math.floor(active * drop_fraction + 0.5)), active, empty)
    magnitude = {name: _unit_scores(weight.detach().abs(), block_size) for name, weight in weights.items()}
    growth = {name: _unit_scores(gradient.detach().abs(), block_size)
              for name, gradient in zip(weights, gradients, strict=True)}
    if not torch.isfinite(loss) or any(not torch.isfinite(gradient).all() for gradient in growth.values()):
        raise ValueError("nonfinite dense RigL growth signal")
    dormant = {name: ~mask for name, mask in unit_masks.items()}
    dropped = _take_global(magnitude, count, available=unit_masks, largest=False)
    grown = _take_global(growth, count, available=dormant)
    before = fingerprint_tensors(masks)
    dense_signal = sum(int(torch.count_nonzero(grad.masked_fill(masks[name], 0)))
                       for name, grad in zip(weights, gradients, strict=True))
    observed_drops = observed_grows = 0
    with torch.no_grad():
        for name, weight in weights.items():
            previous = unit_masks[name]
            new = (previous & ~dropped[name]) | grown[name]
            observed_drops += int(torch.count_nonzero(previous & ~new))
            observed_grows += int(torch.count_nonzero(new & ~previous))
            if not torch.equal(new & ~previous, grown[name]) or not torch.equal(previous & ~new, dropped[name]):
                raise RuntimeError("RigL actual coordinate changes disagree with selected sets")
            masks[name] = _expand(new, block_size)
            changed = _expand(dropped[name] | grown[name], block_size)
            weight.masked_fill_(changed, 0)
            weight.grad.masked_fill_(changed, 0)
            for value in optimizer.state[weight].values():
                if isinstance(value, torch.Tensor) and value.shape == weight.shape:
                    value.masked_fill_(changed, 0)
                    if torch.count_nonzero(value.masked_fill(~changed, 0)):
                        raise RuntimeError("RigL changed coordinates retained optimizer state")
            if (torch.count_nonzero(weight.masked_fill(~changed, 0))
                    or torch.count_nonzero(weight.grad.masked_fill(~changed, 0))):
                raise RuntimeError("RigL changed coordinates retained physical weights or gradients")
    if observed_drops != count or observed_grows != count:
        raise RuntimeError("RigL changed an incorrect count of coordinates")
    validate_masks(model, masks, block_size=block_size, expected_units=active)
    assert_sparse_integrity(model, masks, optimizer, require_grad=True)
    return {"dropped_units": observed_drops, "grown_units": observed_grows,
            "active_units": active, "ephemeral_offmask_gradient_nonzeros": dense_signal,
            "before_mask_hash": before, "after_mask_hash": fingerprint_tensors(masks)}


def run_sparse(model, masks, train_batches, loss_fn, *, lr=0.05, momentum=0.9,
               rigl_steps=(), block_size=1, transform=None, train_common=False,
               drop_fraction=0.25, probe_steps=(), probe=None):
    """Train the passed model in place and return audits plus the final masks.

    Loss takes (model, batch). A transform takes (name, masked_weight, mask).
    Public weights outside eligible Linear tensors are frozen by default.
    RigL step numbers are one-based, after that step's regular optimizer update.
    """
    start = time.perf_counter()
    weights = eligible_parameters(model)
    counts = validate_masks(model, masks, block_size=block_size)
    masks = {name: mask.clone() for name, mask in masks.items()}
    steps = len(train_batches)
    if not steps:
        raise ValueError("training requires a nonempty batch stream")
    rigl_steps, probe_steps = tuple(rigl_steps), tuple(probe_steps)
    if any(isinstance(step, bool) or not isinstance(step, Integral) or not 1 <= step <= steps
           for step in (*rigl_steps, *probe_steps)):
        raise ValueError("RigL and probe steps must be one-based within the actual training stream")
    if len(set(rigl_steps)) != len(rigl_steps) or len(set(probe_steps)) != len(probe_steps):
        raise ValueError("duplicate RigL or probe step")
    if not 0 < drop_fraction <= 1 or (probe_steps and probe is None):
        raise ValueError("drop_fraction must be in (0, 1] and probe steps need a callback")
    active_units = sum(counts.values())
    active_weights = active_units * block_size**2
    if rigl_steps and not 0 < active_weights < sum(weight.numel() for weight in weights.values()):
        raise ValueError("RigL needs both active and dormant coordinates")
    other = {name: p for name, p in model.named_parameters() if name not in weights}
    common = {name: param.detach() for name, param in other.items()}
    common_start = None if train_common else fingerprint_tensors(common)
    # The growth pass always receives detached common parameters.
    train_replacements = {} if train_common else common
    optimized = list(weights.values())
    if train_common:
        optimized.extend(param for param in other.values() if param.requires_grad)
    optimizer = torch.optim.SGD(optimized, lr=lr, momentum=momentum)
    with torch.no_grad():
        for name, weight in weights.items():
            weight.masked_fill_(~masks[name], 0)
    initial_mask_hash = fingerprint_tensors(masks)
    dense = active_weights == sum(weight.numel() for weight in weights.values())
    assert_sparse_integrity(model, masks, optimizer)
    audit = []
    events = []
    probes = {}
    losses = []
    training_seconds = probe_seconds = 0.0
    model.train()
    for step, batch in enumerate(train_batches, start=1):
        step_start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        replacements = dict(train_replacements)
        if not dense or transform is not None:
            for name, weight in weights.items():
                mask = masks[name]
                live = weight.masked_fill(~mask, 0)
                replacements[name] = live if transform is None else transform(name, live, mask).masked_fill(~mask, 0)
        loss = loss_fn(_FunctionalModel(model, replacements), batch)
        if not torch.isfinite(loss):
            raise ValueError(f"nonfinite training loss at step {step}")
        loss.backward()
        optimizer.step()
        if step in rigl_steps:
            event_start = time.perf_counter()
            event = _regrow(model, masks, weights, common, optimizer, loss_fn, batch, block_size, drop_fraction)
            events.append({"step": step, "seconds": time.perf_counter() - event_start, **event})
        audit_counts = assert_sparse_integrity(model, masks, optimizer, require_grad=True)
        step_counts = sum(int(torch.count_nonzero(_mask_units(mask, block_size))) for mask in masks.values())
        if step_counts != active_units:
            raise RuntimeError("training changed the active mask budget")
        audit.append({"step": step, "active_units": step_counts, "active_weights": active_weights,
                      "nonzero_eligible_weights": sum(int(torch.count_nonzero(weight.detach()))
                                                      for weight in weights.values()), **audit_counts})
        losses.append(float(loss.detach()))
        training_seconds += time.perf_counter() - step_start
        if step in probe_steps:
            probe_start = time.perf_counter()
            probes[step] = probe(model) if transform is None else probe(
                _FunctionalModel(model, {name: transform(name, weight.masked_fill(~masks[name], 0), masks[name])
                                         .masked_fill(~masks[name], 0) for name, weight in weights.items()}))
            probe_seconds += time.perf_counter() - probe_start
    final_counts = validate_masks(model, masks, block_size=block_size, expected_units=active_units)
    common_unchanged = common_start == fingerprint_tensors(common) if not train_common else None
    if common_unchanged is False:
        raise RuntimeError("frozen common parameters changed")
    return {"masks": masks, "initial_mask_hash": initial_mask_hash,
            "final_mask_hash": fingerprint_tensors(masks), "layer_units": final_counts,
            "steps": steps, "optimizer_steps": steps, "training_forwards": steps + len(events),
            "training_backwards": steps + len(events), "train_losses": losses, "step_audit": audit,
            "rigl_events": events, "probe_steps": probes, "probe_seconds": probe_seconds,
            "training_seconds": training_seconds, "wall_seconds": time.perf_counter() - start,
            "common_frozen": not train_common, "common_unchanged": common_unchanged}
