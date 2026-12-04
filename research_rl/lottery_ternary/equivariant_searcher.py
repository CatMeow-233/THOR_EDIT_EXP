"""Learn edge scores on weight graphs and audit the valid channel permutations.

``Snapshot`` takes real Linear weights in [out, in] order. For a chain, each
interior axis is shared by exactly two weights. Branching graphs declare shared
axes explicitly. A graph declaration describes parameter dependencies and does
not establish a symmetry of the model. The forward gate verifies that separately.
"""

from __future__ import annotations

import copy
import math
import re
import time
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.func import functional_call

from research_rl.optim_lab.lm_tasks import fingerprint_tensors


METHODS = ("equivariant", "flat_mlp")
STAGES = ("init", "early_probe")
_FEATURES = {"init": 2, "early_probe": 10}


class UnsupportedShapeError(ValueError):
    """The position-dependent MLP has no independently fitted exact-shape model."""


@dataclass(frozen=True)
class ProbeSummary:
    """Per-step input/output RMS and signed weight gradients from two SGD steps.

    Shapes per layer are [in, 2], [out, 2], and [out, in, 2] respectively.
    The same axis permutation acts on these tensors and their weight tensor.
    """

    inputs: Sequence[Tensor]
    outputs: Sequence[Tensor]
    gradients: Sequence[Tensor]
    batch_hashes: tuple[str, str] | None = None


@dataclass(frozen=True)
class Snapshot:
    weights: Sequence[Tensor]
    probe: ProbeSummary | None = None
    axes: Sequence[tuple[Hashable, Hashable]] | None = None
    fixed_axes: Sequence[Hashable] = ()
    sample_id: Hashable | None = None

    @property
    def shape(self) -> tuple[tuple[int, int], ...]:
        return tuple(tuple(w.shape) for w in self.weights)


@dataclass(frozen=True)
class FitExample:
    """A training-task initialization and its independent teacher edge targets."""

    snapshot: Snapshot
    targets: Sequence[Tensor]
    sample_id: Hashable


@dataclass(frozen=True)
class ProbeRun:
    snapshot: Snapshot
    elapsed_seconds: float
    forwards: int
    backwards: int
    optimizer_steps: int
    theta0_hash: str
    theta2_hash: str
    batch_hashes: tuple[str, str]

    def report(self) -> dict:
        return {
            "elapsed_seconds": self.elapsed_seconds,
            "forwards": self.forwards,
            "backwards": self.backwards,
            "optimizer_steps": self.optimizer_steps,
            "theta0_hash": self.theta0_hash,
            "theta2_hash": self.theta2_hash,
            "batch_hashes": self.batch_hashes,
            "probe_on_training_clone": True,
            "ranking_weights": "theta0",
        }


def _layout(snapshot):
    if not snapshot.weights or any(w.ndim != 2 or min(w.shape) < 1 for w in snapshot.weights):
        raise ValueError("snapshot requires nonempty two-dimensional weights")
    if any(not w.is_floating_point() or w.device.type != "cpu" for w in snapshot.weights):
        raise ValueError("searchers require real floating-point CPU weight tensors")
    axes = snapshot.axes
    if axes is None:
        axes = tuple((i + 1, i) for i in range(len(snapshot.weights)))
    if len(axes) != len(snapshot.weights):
        raise ValueError("each weight requires an output axis and an input axis")
    sizes = {}
    for weight, (row_axis, col_axis) in zip(snapshot.weights, axes, strict=True):
        for axis, size in zip((row_axis, col_axis), weight.shape, strict=True):
            if sizes.setdefault(axis, size) != size:
                raise ValueError(f"axis {axis!r} has inconsistent channel counts")
    if set(snapshot.fixed_axes) - sizes.keys():
        raise ValueError("fixed axes must occur in the graph")
    return tuple(tuple(pair) for pair in axes), sizes


def _permutable_axes(snapshot, axes):
    incoming = {row for row, _ in axes}
    outgoing = {col for _, col in axes}
    return (incoming & outgoing) - set(snapshot.fixed_axes)


def _probe_parts(snapshot):
    probe = snapshot.probe
    if probe is None:
        raise ValueError("early_probe requires summaries from two training steps")
    for part in (probe.inputs, probe.outputs, probe.gradients):
        if len(part) != len(snapshot.weights):
            raise ValueError("probe tensors must cover every weight")
    for weight, inputs, outputs, gradients in zip(
        snapshot.weights, probe.inputs, probe.outputs, probe.gradients, strict=True,
    ):
        nout, nin = weight.shape
        expected = ((nin, 2), (nout, 2), (nout, nin, 2))
        for tensor, shape in zip((inputs, outputs, gradients), expected, strict=True):
            if tensor.shape != shape or not tensor.is_floating_point() or tensor.device.type != "cpu":
                raise ValueError(f"expected a floating-point CPU probe tensor of shape {shape}")
        yield inputs, outputs, gradients


def _normalized(tensor, dim):
    value = tensor.detach().double()
    peak = value.abs().amax(dim=dim, keepdim=True)
    relative = value / peak.clamp_min(torch.finfo(value.dtype).tiny)
    rms = relative.square().mean(dim=dim, keepdim=True).sqrt().clamp_min(1e-20)
    return (relative / rms).tanh().float()


def _features(snapshot, stage):
    axes, _ = _layout(snapshot)
    probe = tuple(_probe_parts(snapshot)) if stage == "early_probe" else ()
    edges = []
    for i, weight in enumerate(snapshot.weights):
        value = _normalized(weight, (0, 1))
        parts = [value.unsqueeze(-1), value.abs().unsqueeze(-1)]
        if probe:
            inputs, outputs, gradients = probe[i]
            nout, nin = weight.shape
            scaled_grad = _normalized(gradients, (0, 1))
            parts.extend((
                _normalized(inputs, 0).unsqueeze(0).expand(nout, nin, 2),
                _normalized(outputs, 0).unsqueeze(1).expand(nout, nin, 2),
                scaled_grad,
                scaled_grad.abs(),
            ))
        edge = torch.cat(parts, dim=-1)
        if not torch.isfinite(edge).all():
            raise ValueError("weights and probe summaries must be finite")
        edges.append(edge)
    return axes, tuple(edges)


def _neighbor_mean(features, axes):
    # Accumulate in float64 so different traversal orders have negligible error.
    sums = {}
    counts = {}
    for edges, (row, col) in zip(features, axes, strict=True):
        for direction, axis, dim in ((0, row, 1), (1, col, 0)):
            key = (direction, axis)
            total = edges.sum(dim=dim, dtype=torch.float64)
            sums[key] = sums[key] + total if key in sums else total
            counts[key] = counts.get(key, 0) + edges.shape[dim]
    return {key: (total / counts[key]).float() for key, total in sums.items()}


class _EquivariantScorer(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.edge = nn.Linear(channels, width)
        self.node = nn.Linear(2 * width, width)
        self.row = nn.Linear(width, width, bias=False)
        self.col = nn.Linear(width, width, bias=False)
        self.readout = nn.Linear(width, 1)

    def forward(self, features, axes):
        local = tuple(F.gelu(self.edge(x)) for x in features)
        means = _neighbor_mean(local, axes)
        nodes = {}
        for (_, axis), present in means.items():
            if axis in nodes:
                continue
            empty = torch.zeros_like(present)
            message = torch.cat((means.get((0, axis), empty), means.get((1, axis), empty)), dim=-1)
            nodes[axis] = F.gelu(self.node(message))
        result = []
        for edge, (row, col) in zip(local, axes, strict=True):
            context = self.row(nodes[row]).unsqueeze(1) + self.col(nodes[col]).unsqueeze(0)
            result.append(self.readout(F.gelu(edge + context)).squeeze(-1))
        return tuple(result)


class _FlatScorer(nn.Module):
    def __init__(self, shape, channels, width):
        super().__init__()
        self.shape = shape
        self.sizes = tuple(rows * cols for rows, cols in shape)
        size = sum(self.sizes)
        self.mlp = nn.Sequential(nn.Linear(size * channels, width), nn.GELU(), nn.Linear(width, size))

    def forward(self, features, axes):
        flat = torch.cat(tuple(x.flatten() for x in features))
        return tuple(
            values.reshape(shape) for values, shape in zip(self.mlp(flat).split(self.sizes), self.shape, strict=True)
        )


@dataclass
class FittedSearchers:
    """Frozen scorers, disjointness evidence, and fit/development cost ledger."""

    models: dict[tuple[str, str], nn.Module] = field(repr=False)
    fit_report: dict
    flat_shape: tuple[tuple[int, int], ...]
    _seen_ids: frozenset = field(repr=False)
    _seen_weights: frozenset = field(repr=False)
    _seen_probe_batches: frozenset = field(repr=False)

    def assert_formal_disjoint(self, snapshot: Snapshot, *, stage="init") -> None:
        if snapshot.sample_id in self._seen_ids:
            raise ValueError("inference sample ID overlaps the fit/development partition")
        if fingerprint_tensors(tuple(snapshot.weights)) in self._seen_weights:
            raise ValueError("inference initialization overlaps the fit/development partition")
        if stage == "early_probe" and snapshot.probe is not None and self._seen_probe_batches.intersection(
            snapshot.probe.batch_hashes or (),
        ):
            raise ValueError("inference probe batch overlaps the fit/development partition")

    def supports(self, snapshot: Snapshot, *, method="equivariant", stage="init") -> bool:
        return (method, stage) in self.models and (method != "flat_mlp" or snapshot.shape == self.flat_shape)

    @torch.inference_mode()
    def predict(self, snapshot: Snapshot, *, method="equivariant", stage="init") -> tuple[Tensor, ...]:
        if method not in METHODS or stage not in STAGES:
            raise ValueError("unknown search method or feature stage")
        self.assert_formal_disjoint(snapshot, stage=stage)
        if method == "flat_mlp" and not self.supports(snapshot, method=method, stage=stage):
            raise UnsupportedShapeError(f"flat_mlp {stage} was fitted for {self.flat_shape}, received {snapshot.shape}")
        if (method, stage) not in self.models:
            raise ValueError(f"{method} was not fitted for {stage}")
        axes, features = _features(snapshot, stage)
        return self.models[method, stage](features, axes)

    def rank(self, snapshot: Snapshot, *, method="equivariant", stage="init", block_size=8,
             groups=None) -> tuple[Tensor, ...]:
        """Return block scores. Default grouping is the original physical grid."""
        return block_scores(self.predict(snapshot, method=method, stage=stage), block_size, groups=groups)


def _partition(examples):
    seen_ids, seen_weights, seen_probe_batches = set(), set(), set()
    for example in examples:
        snapshot = example.snapshot
        _layout(snapshot)
        if example.sample_id is None or snapshot.sample_id not in (None, example.sample_id):
            raise ValueError("fit/development sample IDs must be supplied consistently")
        weight_hash = fingerprint_tensors(tuple(snapshot.weights))
        if example.sample_id in seen_ids or weight_hash in seen_weights:
            raise ValueError("duplicate fit/development ID or initialization")
        seen_ids.add(example.sample_id)
        seen_weights.add(weight_hash)
        if snapshot.probe is not None:
            seen_probe_batches.update(snapshot.probe.batch_hashes or ())
        if len(example.targets) != len(snapshot.weights) or any(
            target.shape != w.shape or target.is_complex() or not torch.isfinite(target).all()
            for target, w in zip(example.targets, snapshot.weights, strict=True)
        ):
            raise ValueError("teacher targets must be finite tensors matching each weight")
    return seen_ids, seen_weights, seen_probe_batches


def _dataset(examples, stage):
    result = []
    for example in examples:
        axes, features = _features(example.snapshot, stage)
        target = torch.cat(tuple(t.detach().cpu().float().flatten() for t in example.targets))
        result.append((axes, features, target))
    return result


def _loss(model, sample):
    axes, features, target = sample
    predicted = torch.cat(tuple(p.flatten() for p in model(features, axes)))
    return F.mse_loss(predicted, target)


def _fit_model(model, train, dev, epochs, lr, generator):
    started = time.perf_counter()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        initial_dev_mse = sum(float(_loss(model, sample)) for sample in dev) / len(dev)
    best_loss = math.inf
    for epoch in range(1, epochs + 1):
        for index in torch.randperm(len(train), generator=generator).tolist():
            optimizer.zero_grad(set_to_none=True)
            _loss(model, train[index]).backward()
            optimizer.step()
        with torch.no_grad():
            dev_loss = sum(float(_loss(model, sample)) for sample in dev) / len(dev)
        if dev_loss < best_loss:
            best_loss, best_epoch = dev_loss, epoch
            best = {k: v.clone() for k, v in model.state_dict().items()}
    if not math.isfinite(best_loss):
        raise RuntimeError("searcher fit produced no finite development loss")
    model.load_state_dict(best)
    model.eval().requires_grad_(False)
    return {
        "train_examples": len(train),
        "dev_examples": len(dev),
        "parameters": sum(p.numel() for p in model.parameters()),
        "fit_forward_calls": epochs * len(train),
        "fit_backward_calls": epochs * len(train),
        "optimizer_steps": epochs * len(train),
        "dev_forward_calls": (epochs + 1) * len(dev),
        "initial_dev_mse": initial_dev_mse,
        "selected_dev_mse": best_loss,
        "selected_epoch": best_epoch,
        "parameter_max_abs_delta": max(float((v - initial[k]).abs().max()) for k, v in best.items()),
        "elapsed_seconds": time.perf_counter() - started,
    }


def fit_searchers(fit_examples: Sequence[FitExample], dev_examples: Sequence[FitExample], *,
                  seed=0, epochs=24, width=16, flat_shape=None, lr=0.003) -> FittedSearchers:
    """Fit separate init and two-step scorers on independent teacher tasks.

    The flat MLP sees the identical raw features and teacher examples whenever
    the ordered shape matches. It fits one exact shape (default: first fit task).
    If inputs contain several shapes, both scorers fit the exact matched cohort.
    The shared scorer can then transfer to a different shape without refitting.
    Probe hashes are checked when available. The caller owns teacher-data isolation.
    Freeze architecture and training choices before looking at formal results.
    """
    started = time.perf_counter()
    fit_examples, dev_examples = tuple(fit_examples), tuple(dev_examples)
    if not fit_examples or not dev_examples or epochs < 1 or width < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("fit/development tasks and positive fit settings are required")
    fit_ids, fit_weights, fit_batches = _partition(fit_examples)
    dev_ids, dev_weights, dev_batches = _partition(dev_examples)
    if fit_ids & dev_ids or fit_weights & dev_weights or fit_batches & dev_batches:
        raise ValueError("fit and development partitions overlap by ID, initialization or probe batch")
    flat_shape = fit_examples[0].snapshot.shape if flat_shape is None else tuple(tuple(x) for x in flat_shape)
    models, rows = {}, {}
    with torch.random.fork_rng(devices=[]), torch.device("cpu"), torch.enable_grad():
        for index, stage in enumerate(STAGES):
            fit = tuple(e for e in fit_examples if stage == "init" or e.snapshot.probe is not None)
            dev = tuple(e for e in dev_examples if stage == "init" or e.snapshot.probe is not None)
            if not fit and not dev:
                continue
            if not fit or not dev:
                raise ValueError("each fitted feature stage requires both fit and development tasks")
            matched_fit = tuple(e for e in fit if e.snapshot.shape == flat_shape)
            matched_dev = tuple(e for e in dev if e.snapshot.shape == flat_shape)
            matched = bool(matched_fit and matched_dev)
            if matched:
                fit, dev = matched_fit, matched_dev
            train_data, dev_data = _dataset(fit, stage), _dataset(dev, stage)
            for method_index, method in enumerate(METHODS):
                stage_seed = int(seed) + 2 * index
                torch.random.default_generator.manual_seed(stage_seed + method_index)
                generator = torch.Generator(device="cpu").manual_seed(stage_seed)
                if method == "equivariant":
                    model = _EquivariantScorer(_FEATURES[stage], width).float()
                else:
                    if not matched:
                        rows[f"{stage}/{method}"] = {"status": "unsupported_exact_shape"}
                        continue
                    edge_count = sum(rows * cols for rows, cols in flat_shape)
                    budget = rows[f"{stage}/equivariant"]["parameters"]
                    hidden = max(1, round((budget - edge_count) / (edge_count * (_FEATURES[stage] + 1) + 1)))
                    model = _FlatScorer(flat_shape, _FEATURES[stage], hidden).float()
                rows[f"{stage}/{method}"] = _fit_model(model, train_data, dev_data, epochs, lr, generator)
                rows[f"{stage}/{method}"].update(
                    train_ids=tuple(e.sample_id for e in fit), dev_ids=tuple(e.sample_id for e in dev),
                )
                models[method, stage] = model
    report = {
        "fit_ids": tuple(e.sample_id for e in fit_examples),
        "dev_ids": tuple(e.sample_id for e in dev_examples),
        "fit_initialization_hashes": tuple(sorted(fit_weights)),
        "dev_initialization_hashes": tuple(sorted(dev_weights)),
        "fit_probe_batch_hashes": tuple(sorted(fit_batches)),
        "dev_probe_batch_hashes": tuple(sorted(dev_batches)),
        "flat_shape": flat_shape,
        "flat_width_rule": "closest parameter count with at least one hidden unit",
        "learning_rate": lr,
        "seed": seed,
        "models": rows,
        "total_elapsed_seconds": time.perf_counter() - started,
    }
    return FittedSearchers(models, report, flat_shape, frozenset(fit_ids | dev_ids),
                           frozenset(fit_weights | dev_weights), frozenset(fit_batches | dev_batches))


def collect_probe(model: nn.Module, layers: Sequence[nn.Linear | str], batches: Sequence, loss_fn: Callable, *,
                  lr=0.05, axes=None, fixed_axes=(), sample_id=None, seed=0) -> ProbeRun:
    """Collect two actual SGD steps on a training clone using loss_fn(model, batch).

    The caller must pass exactly two training batches. ``layers`` are the ordered
    Linear modules or their weight/module names. Only their weights are updated.
    The returned snapshot has theta0 weights, and subsequent masked training can
    start from the untouched model.
    Time includes cloning, checks, activation hooks, forward/backward and updates.
    """
    started = time.perf_counter()
    batches = tuple(batches)
    if len(batches) != 2 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("a probe needs two training batches and a positive learning rate")
    modules = dict(model.named_modules())
    names_by_identity = {id(module): name for name, module in modules.items()}
    names = tuple(
        (layer if layer in modules else layer.removesuffix(".weight") if layer != "weight" else "")
        if isinstance(layer, str) else names_by_identity.get(id(layer))
        for layer in layers
    )
    if not names or len(set(names)) != len(names) or any(not isinstance(modules.get(name), nn.Linear) for name in names):
        raise ValueError("probe layers must identify distinct Linear modules of the model")
    originals = tuple(modules[name].weight for name in names)
    if any(not w.requires_grad or w.device.type != "cpu" for w in originals):
        raise ValueError("probe layers must have trainable CPU weights")
    if len({id(w) for w in originals}) != len(originals):
        raise ValueError("probe selection must list each weight tensor once")

    weights = tuple(w.detach().clone() for w in originals)
    theta0_hash = fingerprint_tensors(model.state_dict())
    batch_hashes = tuple(fingerprint_tensors(batch) for batch in batches)
    trained = copy.deepcopy(model).train()
    trained_modules = dict(trained.named_modules())
    selected = tuple(trained_modules[name] for name in names)
    selected_weights = tuple(layer.weight for layer in selected)
    trained.requires_grad_(False)
    for weight in selected_weights:
        weight.requires_grad_(True)
    collected_inputs = [[] for _ in names]
    collected_outputs = [[] for _ in names]
    collected_grads = [[] for _ in names]
    forwards = 0
    backwards = 0
    steps = 0

    def count_forward(_module, _input, _output):
        nonlocal forwards
        forwards += 1

    def rms(activation):
        width = activation.shape[-1]
        return activation.detach().double().reshape(-1, width).square().mean(dim=0).sqrt().float()

    def activation_hook(index):
        def collect(_module, inputs, output):
            collected_inputs[index].append(rms(inputs[0]))
            collected_outputs[index].append(rms(output))
        return collect

    hooks = [trained.register_forward_hook(count_forward)]
    hooks.extend(layer.register_forward_hook(activation_hook(i)) for i, layer in enumerate(selected))
    try:
        with torch.random.fork_rng(devices=[]), torch.enable_grad():
            torch.random.default_generator.manual_seed(int(seed))
            optimizer = torch.optim.SGD(selected_weights, lr=lr)
            for step, batch in enumerate(batches, 1):
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(trained, batch)
                if loss.ndim != 0 or not torch.isfinite(loss):
                    raise ValueError("a probe step must produce a finite scalar loss")
                if forwards != step or any(len(values) != step for values in collected_inputs):
                    raise ValueError("every probe step must run the model and selected Linear modules once")
                loss.backward()
                backwards += 1
                for i, layer in enumerate(selected):
                    grad = layer.weight.grad
                    if grad is None or not torch.isfinite(grad).all():
                        raise ValueError("a probe weight is missing a finite actual training gradient")
                    collected_grads[i].append(grad.detach().clone())
                optimizer.step()
                steps += 1
    finally:
        for hook in hooks:
            hook.remove()
    if fingerprint_tensors(model.state_dict()) != theta0_hash:
        raise RuntimeError("probe collection changed the original model")
    probe = ProbeSummary(
        inputs=tuple(torch.stack(history, dim=-1) for history in collected_inputs),
        outputs=tuple(torch.stack(history, dim=-1) for history in collected_outputs),
        gradients=tuple(torch.stack(history, dim=-1) for history in collected_grads),
        batch_hashes=batch_hashes,
    )
    snapshot = Snapshot(weights, probe, axes, fixed_axes, sample_id)
    _layout(snapshot)
    theta2_hash = fingerprint_tensors(trained.state_dict())
    return ProbeRun(snapshot, time.perf_counter() - started, forwards, backwards, steps,
                    theta0_hash, theta2_hash, batch_hashes)


def tiny_causal_lm_axes(names: Sequence[str]) -> tuple[tuple[tuple[str, str], ...], tuple[str, ...]]:
    """Return the TinyCausalLM Linear graph with only SwiGLU intermediate axes free.

    Within each block the gate/up rows and down columns share a permutation.
    Residual, embedding, vocabulary, packed QKV and attention head coordinates
    are fixed. Changing them requires dependencies outside this FFN symmetry.
    """
    edges = []
    ffns = {}
    for name in names:
        if name == "lm_head.weight":
            edges.append(("vocabulary", "residual"))
            continue
        match = re.fullmatch(r"blocks\.(\d+)\.(qkv|attention_out|gate|up|down)\.weight", name)
        if match is None:
            raise ValueError(f"unrecognized TinyCausalLM Linear weight {name!r}")
        block, kind = match.groups()
        hidden = f"ffn.{block}"
        match kind:
            case "qkv":
                edges.append((f"packed_qkv.{block}", "residual"))
            case "attention_out":
                edges.append(("residual", f"attention_heads.{block}"))
            case "gate" | "up":
                edges.append((hidden, "residual"))
            case "down":
                edges.append(("residual", hidden))
        if kind in {"gate", "up", "down"}:
            ffns.setdefault(block, set()).add(kind)
    if len(set(names)) != len(names) or any(kinds != {"gate", "up", "down"} for kinds in ffns.values()):
        raise ValueError("a TinyCausalLM FFN permutation requires all gate, up and down weights exactly once")
    fixed = tuple(sorted({axis for edge in edges for axis in edge if not axis.startswith("ffn.")}))
    return tuple(edges), fixed


def tiny_causal_lm_forward(model: nn.Module, names: Sequence[str]) -> Callable:
    """Build a real-logit forward callback for the bias-free TinyCausalLM layout."""
    names = tuple(names)
    tiny_causal_lm_axes(names)
    parameters = dict(model.named_parameters())
    if any(name not in parameters or name.removesuffix("weight") + "bias" in parameters for name in names):
        raise ValueError("the TinyCausalLM forward gate requires named bias-free projections")
    evaluation = copy.deepcopy(model).eval()

    def forward(weights, inputs):
        replacements = dict(zip(names, weights, strict=True))
        return functional_call(evaluation, replacements, (inputs,))

    return forward


def sequential_linear_forward(model: nn.Sequential, names: Sequence[str]) -> Callable:
    """Build a real-forward gate for a Linear chain with possible hidden biases.

    Pass the returned callable as ``paired_forward`` to ``permutation_gates``.
    Other actual modules (e.g. GELU) run through their usual forward path.
    """
    names = tuple(names)
    expected = tuple(f"{name}.weight" for name, layer in model.named_children() if isinstance(layer, nn.Linear))
    if not isinstance(model, nn.Sequential) or names != expected:
        raise ValueError("a chain gate needs all direct Sequential Linear weights in forward order")
    evaluation = copy.deepcopy(model).eval()
    parameters = dict(evaluation.named_parameters())

    def forward(weights, inputs, permutations):
        replacements = dict(zip(names, weights, strict=True))
        for layer, name in enumerate(names, 1):
            bias_name = name.removesuffix("weight") + "bias"
            if layer in permutations and bias_name in parameters:
                replacements[bias_name] = parameters[bias_name].index_select(0, permutations[layer])
        return functional_call(evaluation, replacements, (inputs,))

    return forward


def _check_block_size(block_size):
    if isinstance(block_size, bool) or not isinstance(block_size, Integral) or block_size < 1:
        raise ValueError("block size must be a positive integer")


def _is_permutation(order, size):
    return (order.shape == (size,) and order.dtype == torch.long and order.device.type == "cpu"
            and torch.equal(order.sort().values, torch.arange(size)))


def block_scores(scores: Sequence[Tensor], block_size=8, *, groups=None) -> tuple[Tensor, ...]:
    """Mean edge scores in physical blocks or in explicitly gathered coordinates.

    ``groups`` optionally supplies a (row_indices, column_indices) permutation
    for each weight. Consecutive groups in that order form the blocks. Trailing
    partial blocks can be measured, but the byte serializer uses complete 8×8
    blocks in the physical layout. Tracked groups here are for the symmetry gate.
    """
    _check_block_size(block_size)
    scores = tuple(scores)
    if groups is not None and len(groups) != len(scores):
        raise ValueError("block groups must cover all layers")
    result = []
    for i, score in enumerate(scores):
        if score.ndim != 2 or min(score.shape) < 1:
            raise ValueError("block aggregation requires nonempty two-dimensional scores")
        rows, cols = score.shape
        if groups is not None:
            row, col = groups[i]
            if not (_is_permutation(row, rows) and _is_permutation(col, cols)):
                raise ValueError("each block axis group order must be a complete permutation")
            score = score.index_select(0, row).index_select(1, col)
        if block_size == 1:
            averaged = score
        elif rows % block_size == 0 and cols % block_size == 0:
            averaged = score.double().reshape(rows // block_size, block_size, cols // block_size, block_size)
            averaged = averaged.mean((1, 3)).to(dtype=score.dtype)
        else:
            averaged = F.avg_pool2d(score[None, None].double(), block_size, ceil_mode=True)[0, 0].to(score.dtype)
        result.append(averaged)
    return tuple(result)


def _block_permutation(size, block_size, generator):
    full, tail = divmod(size, block_size)
    order = torch.randperm(full, generator=generator)
    parts = [index * block_size + torch.randperm(block_size, generator=generator) for index in order.tolist()]
    if tail:
        parts.append(full * block_size + torch.randperm(tail, generator=generator))
    return torch.cat(parts)


def random_hidden_permutations(snapshot: Snapshot, *, seed=0, block_size=None) -> dict[Hashable, Tensor]:
    """Draw an independent random permutation on each graph-declared hidden axis."""
    axes, sizes = _layout(snapshot)
    allowed = _permutable_axes(snapshot, axes)
    if block_size is not None:
        _check_block_size(block_size)
    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    return {
        axis: torch.randperm(size, generator=rng) if block_size is None else _block_permutation(size, block_size, rng)
        for axis, size in sizes.items() if axis in allowed
    }


def _orders(snapshot, permutations):
    axes, sizes = _layout(snapshot)
    if permutations.keys() - _permutable_axes(snapshot, axes):
        raise ValueError("permutations are limited to the graph's free hidden axes")
    orders = {}
    for axis, size in sizes.items():
        order = permutations.get(axis)
        if order is None:
            order = torch.arange(size)
        elif not _is_permutation(order, size):
            raise ValueError(f"invalid hidden axis permutation for {axis!r}")
        orders[axis] = order
    return tuple((orders[row], orders[col]) for row, col in axes)


def _permute_edges(tensors, orders):
    return tuple(w.index_select(0, row).index_select(1, col) for w, (row, col) in zip(tensors, orders, strict=True))


def permute_snapshot(snapshot: Snapshot, permutations: Mapping[Hashable, Tensor]) -> Snapshot:
    """Apply the same channel relabeling to the real weights and both probe steps."""
    orders = _orders(snapshot, permutations)
    probe = None
    if snapshot.probe is not None:
        parts = tuple(_probe_parts(snapshot))
        probe = ProbeSummary(
            tuple(part[0].index_select(0, col) for part, (_, col) in zip(parts, orders, strict=True)),
            tuple(part[1].index_select(0, row) for part, (row, _) in zip(parts, orders, strict=True)),
            _permute_edges(tuple(part[2] for part in parts), orders),
            snapshot.probe.batch_hashes,
        )
    return Snapshot(_permute_edges(snapshot.weights, orders), probe, snapshot.axes, snapshot.fixed_axes, snapshot.sample_id)


def _tanh_chain(weights, inputs):
    for weight in weights[:-1]:
        inputs = F.linear(inputs, weight).tanh()
    return F.linear(inputs, weights[-1])


def _max_error(left, right):
    errors = []
    for a, b in zip(left, right, strict=True):
        if a.shape != b.shape:
            raise ValueError("gate compared tensors of different shapes")
        error = float((a.double() - b.double()).abs().max())
        if not math.isfinite(error):
            raise ValueError("gate received nonfinite values")
        errors.append(error)
    return max(errors)


def _physical_block_order(order, block_size):
    old = order // block_size
    labels = tuple(part.unique() for part in old.split(block_size))
    return torch.cat(labels) if all(label.numel() == 1 for label in labels) else None


@torch.inference_mode()
def permutation_gates(fitted: FittedSearchers, snapshot: Snapshot, *, seed=0, block_size=8,
                      forward: Callable | None = None, inputs: Tensor | None = None,
                      paired_forward: Callable | None = None, tolerance=1e-5) -> dict:
    """Test actual edge, block-subgroup, tracked-group and model-forward outputs.

    Default forward is the bias-free tanh chain. Other models must pass their
    actual forward with substituted weights and representative model inputs.
    Use ``paired_forward(weights, inputs, permutations)`` when a permutation
    also needs to update common state, such as hidden bias coordinates.
    The flat MLP's error is an expected negative control when its shape fits.
    """
    started = time.perf_counter()
    if not math.isfinite(tolerance) or tolerance <= 0 or tolerance > 1e-5:
        raise ValueError("permutation tolerance must be in (0, 1e-5]")
    arbitrary = random_hidden_permutations(snapshot, seed=seed)
    preserving = random_hidden_permutations(snapshot, seed=seed + 1, block_size=block_size)
    if not any(p.numel() > 1 for p in arbitrary.values()):
        raise ValueError("a permutation gate requires a free hidden axis with at least two channels")
    arbitrary_orders = _orders(snapshot, arbitrary)
    preserving_orders = _orders(snapshot, preserving)
    block_orders = tuple(tuple(_physical_block_order(order, block_size) for order in pair) for pair in preserving_orders)
    if any(order is None for pair in block_orders for order in pair):
        raise RuntimeError("block-preserving sampler cut an original physical block")
    tracked_groups = tuple(tuple(order.argsort() for order in pair) for pair in arbitrary_orders)
    arbitrary_snapshot = permute_snapshot(snapshot, arbitrary)
    preserving_snapshot = permute_snapshot(snapshot, preserving)
    axes_are_moved = any(not torch.equal(p, torch.arange(p.numel())) for p in arbitrary.values())
    subgroup_nontrivial = any(not torch.equal(p, torch.arange(p.numel())) for p in preserving.values())
    cross_block_applicable = block_size > 1 and any(p.numel() > block_size for p in arbitrary.values())
    outside_block_subgroup = any(_physical_block_order(p, block_size) is None for p in arbitrary.values())
    if forward is not None and paired_forward is not None:
        raise ValueError("supply either a weight-only forward or a paired-state forward")
    if forward is None and paired_forward is None:
        if snapshot.axes is not None:
            raise ValueError("an explicitly wired graph requires the actual model forward callback")
        forward = _tanh_chain
    if inputs is None:
        if forward is not _tanh_chain:
            raise ValueError("an explicit model forward callback requires inputs")
        rng = torch.Generator(device="cpu").manual_seed(int(seed) + 2)
        inputs = torch.randn(8, snapshot.weights[0].shape[1], dtype=snapshot.weights[0].dtype, generator=rng)
    if paired_forward is None:
        actual = (forward(snapshot.weights, inputs), forward(arbitrary_snapshot.weights, inputs),
                  forward(preserving_snapshot.weights, inputs))
    else:
        actual = (paired_forward(snapshot.weights, inputs, {}),
                  paired_forward(arbitrary_snapshot.weights, inputs, arbitrary),
                  paired_forward(preserving_snapshot.weights, inputs, preserving))
    arbitrary_function_error = _max_error((actual[0],), (actual[1],))
    preserving_function_error = _max_error((actual[0],), (actual[2],))
    function_error = max(arbitrary_function_error, preserving_function_error)
    rows = {}
    for stage in STAGES:
        if stage == "early_probe" and snapshot.probe is None:
            continue
        original = fitted.predict(snapshot, stage=stage)
        permuted = fitted.predict(arbitrary_snapshot, stage=stage)
        block_permuted = fitted.predict(preserving_snapshot, stage=stage)
        edge_error = _max_error(_permute_edges(original, arbitrary_orders), permuted)
        physical = block_scores(original, block_size)
        block_error = _max_error(_permute_edges(physical, block_orders), block_scores(block_permuted, block_size))
        tracked_error = _max_error(physical, block_scores(permuted, block_size, groups=tracked_groups))
        row = {
            "edge_max_abs_error": edge_error,
            "edge_pass": edge_error <= tolerance,
            "block_max_abs_error": block_error,
            "block_pass": block_error <= tolerance,
            "tracked_block_max_abs_error": tracked_error,
            "tracked_block_pass": tracked_error <= tolerance,
            "fixed_grid_same_slot_max_abs_delta_under_arbitrary": _max_error(physical, block_scores(permuted, block_size)),
        }
        if fitted.supports(snapshot, method="flat_mlp", stage=stage):
            baseline = fitted.predict(snapshot, method="flat_mlp", stage=stage)
            baseline_permuted = fitted.predict(arbitrary_snapshot, method="flat_mlp", stage=stage)
            flat_error = _max_error(_permute_edges(baseline, arbitrary_orders), baseline_permuted)
            row.update(flat_status="same_shape_fitted", flat_max_abs_error=flat_error,
                       flat_negative_pass=flat_error > tolerance)
        else:
            row.update(flat_status="unsupported_exact_shape", flat_max_abs_error=None, flat_negative_pass=None)
        rows[stage] = row
    edge_pass = all(row["edge_pass"] for row in rows.values())
    block_pass = all(row["block_pass"] for row in rows.values())
    tracked_block_pass = all(row["tracked_block_pass"] for row in rows.values())
    negatives = [row["flat_negative_pass"] for row in rows.values() if row["flat_negative_pass"] is not None]
    function_pass = function_error <= tolerance
    return {
        "tolerance": tolerance,
        "block_size": int(block_size),
        "edge_pass": edge_pass,
        "block_pass": block_pass,
        "tracked_block_pass": tracked_block_pass,
        "function_pass": function_pass,
        "flat_negative_pass": all(negatives) if negatives else None,
        "passed": all((axes_are_moved, subgroup_nontrivial, edge_pass, block_pass,
                       tracked_block_pass, function_pass, all(negatives),
                       outside_block_subgroup or not cross_block_applicable)),
        "arbitrary_function_max_abs_error": arbitrary_function_error,
        "block_function_max_abs_error": preserving_function_error,
        "function_max_abs_error": function_error,
        "arbitrary_nontrivial": axes_are_moved,
        "block_subgroup_nontrivial": subgroup_nontrivial,
        "arbitrary_cross_block_applicable": cross_block_applicable,
        "arbitrary_left_block_subgroup": outside_block_subgroup,
        "permuted_axis_sizes": tuple(p.numel() for p in arbitrary.values()),
        "permutation_hashes": {
            "arbitrary": fingerprint_tensors(tuple(arbitrary.values())),
            "block_preserving": fingerprint_tensors(tuple(preserving.values())),
        },
        "tracked_groups_role": "equivariance audit only",
        "serialization_block_grid": "original physical coordinates",
        "stages": rows,
        "elapsed_seconds": time.perf_counter() - started,
    }
