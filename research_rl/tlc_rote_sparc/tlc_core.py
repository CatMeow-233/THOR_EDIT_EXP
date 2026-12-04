"""Four-task TLC classification with injectable routing and frozen SwiGLU experts."""

from __future__ import annotations

import hashlib
import json
from time import perf_counter
from types import MethodType

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from research_rl.algo_suite.three_interface_crest_icer import _fit_prototypes
from research_rl.models.efficient_ffn import CrestMarginExpertRouter, FusedSwiGLUMLP, backbone_snapshot

from .latent_replay import ReplayBuffer, pack_latent
from .oracle_guard import OracleAccessError, task_free_prediction
from .sparc_partition import PartitionedReadout, audit_feedback, block_feedback

HIDDEN_SIZE = 24
TASKS = 4
CLASSES = 2 * TASKS
CLASS_PARTITIONS = tuple((2 * task, 2 * task + 1) for task in range(TASKS))
REPLAY_BYTES_PER_TASK = 504
DEVELOPMENT_SEED = 20631


def tensor_sha256(*values: Tensor) -> str:
    digest = hashlib.sha256()
    for value in values:
        value = value.detach().cpu().contiguous()
        digest.update(repr((tuple(value.shape), str(value.dtype))).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def _mapping_sha256(mapping: dict) -> str:
    return hashlib.sha256(json.dumps(mapping, sort_keys=True).encode()).hexdigest()


def make_classification_data(seed, *, split="formal", scenario="balanced", quick=False) -> dict:
    """Generate ordered, independent support, model-local calibration and evaluation records."""
    if split not in {"formal", "development"} or scenario not in {"balanced", "overlap"}:
        raise ValueError("unknown classification split or scenario")
    generator = torch.Generator().manual_seed(seed + (1_000_003 if split == "development" else 91_099))
    axes = torch.linalg.qr(torch.randn(HIDDEN_SIZE, HIDDEN_SIZE, generator=generator))[0]
    task_axes = axes[:TASKS]
    class_axes = axes[TASKS:TASKS + CLASSES]
    modes = axes[TASKS + CLASSES:TASKS + CLASSES + 3]
    mixed = 0.25 if scenario == "overlap" else 0.07

    def make(rows_per_class, *, strength=1.5, variant="single"):
        xs, ys = [], []
        for label in range(CLASSES):
            slot = label // 2
            component = torch.randint(0, 3, (rows_per_class,), generator=generator)
            noise = 0.34 * torch.randn(rows_per_class, HIDDEN_SIZE, generator=generator)
            x = noise + strength * ((1 - mixed) * task_axes[slot] + mixed * task_axes[(slot + 1) % TASKS])
            x += 1.0 * class_axes[label] + 0.8 * modes[component]
            if variant == "composition":
                partner = (slot + 1 + torch.randint(0, TASKS - 1, (rows_per_class,), generator=generator)) % TASKS
                x += 1.12 * task_axes[partner] + 0.52 * class_axes[2 * partner + (1 - label % 2)]
            if variant == "unseen":
                x += 0.75 * axes[-2] - 1.30 * modes[component]
            xs.append(x)
            ys.append(torch.full((rows_per_class,), label, dtype=torch.long))
        return torch.cat(xs), torch.cat(ys)

    def book(batch):
        x, y = batch
        return tuple((x[y // 2 == task], y[y // 2 == task]) for task in range(TASKS))

    ood = (0.6 * torch.randn(96, HIDDEN_SIZE, generator=generator) + 1.4 * axes[-1], torch.full((96,), -1))
    joint = make(20 if quick else 44)
    return {"train": book(make(16 if quick else 32)), "calibration": book(make(12 if quick else 24)),
            "joint": joint, "test": joint, "composition": make(30, variant="composition"),
            "unseen": make(30, strength=1.23, variant="unseen"), "ood": ood}


class IncrementalTLC(nn.Module):
    """Frozen vocabulary, backbone, base SwiGLU and base head plus plastic TLC experts."""

    def __init__(self, seed, *, device="cpu", router_factory=None, partitioned=False, routing_mode="crest"):
        super().__init__()
        self.hidden_size = HIDDEN_SIZE
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 731)
            self.vocabulary = nn.Embedding(HIDDEN_SIZE, HIDDEN_SIZE)
            self.backbone = nn.Sequential(nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE), nn.Tanh())
            self.base_expert = FusedSwiGLUMLP(HIDDEN_SIZE, 32)
            self.base_head = nn.Linear(HIDDEN_SIZE, CLASSES)
            self.experts = nn.ModuleList(FusedSwiGLUMLP(HIDDEN_SIZE, 32) for _ in range(TASKS))
            self.head = nn.Linear(HIDDEN_SIZE, CLASSES)
            self.partitioned_head = PartitionedReadout(HIDDEN_SIZE, CLASS_PARTITIONS)
            with torch.no_grad():
                self.vocabulary.weight.copy_(torch.linalg.qr(self.vocabulary.weight)[0])
                self.backbone[0].weight.copy_(0.9 * torch.eye(HIDDEN_SIZE) + 0.12 * self.backbone[0].weight)
                self.backbone[0].bias.zero_()
                self.base_head.weight.mul_(0.15)
                self.base_head.bias.zero_()
                for block, head in zip(CLASS_PARTITIONS, self.partitioned_head.heads, strict=True):
                    head.weight.copy_(self.head.weight[list(block)])
                    head.bias.copy_(self.head.bias[list(block)])
            self.register_buffer("feedback_matrix", 2.0 * torch.randn(CLASSES, HIDDEN_SIZE))
        for module in (self.vocabulary, self.backbone, self.base_expert, self.base_head):
            module.requires_grad_(False).eval()
        self.register_buffer("channels", torch.arange(HIDDEN_SIZE) // (HIDDEN_SIZE // TASKS))
        self.register_buffer("classes", torch.arange(CLASSES) // 2)
        self.partitioned = partitioned
        if routing_mode not in {"crest", "soft"} or (routing_mode == "soft" and router_factory is None):
            raise ValueError("soft routing requires an injected router")
        self.routing_mode = routing_mode
        self.crest = None
        self.rote = None
        self.router_state = None
        if router_factory is not None:
            built = router_factory(hidden_size=HIDDEN_SIZE, n_experts=TASKS, device=device)
            if isinstance(built, tuple):
                self.rote, self.router_state = built
            else:
                self.rote = built
        self.to(device)

    def frozen_snapshot(self):
        return {name: backbone_snapshot(getattr(self, name)) for name in (
            "vocabulary", "backbone", "base_expert", "base_head")}

    def shared_initial_snapshot(self):
        return {"frozen": self.frozen_snapshot(), "experts": backbone_snapshot(self.experts),
                "shared_head": backbone_snapshot(self.head), "feedback": tensor_sha256(self.feedback_matrix)}

    def encode(self, x: Tensor) -> Tensor:
        return self.backbone(x @ self.vocabulary.weight)

    @torch.no_grad()
    def fit_crest(self, train_latents, calibration_latents, *, append=False) -> dict:
        keys = torch.as_tensor(np.stack([_fit_prototypes(F.normalize(x, dim=-1).cpu().double().numpy())
                                         for x in train_latents]), device=self.channels.device, dtype=torch.float32)
        if append and self.crest is not None:
            keys = torch.cat((self.crest.prototypes, keys))
        n = len(keys)
        self.crest = CrestMarginExpertRouter(self.base_expert, tuple(self.experts[:n]), keys)
        positives = torch.cat(calibration_latents)
        targets = torch.cat([torch.full((len(x),), task, device=x.device) for task, x in enumerate(calibration_latents)])
        # Reject non-task inputs alongside positive calibration examples using actual router calls.
        generator = torch.Generator(device="cpu").manual_seed(5366)
        nulls = torch.randn(positives.shape, generator=generator).to(positives.device) * 0.35
        candidates, best = [], -1.0
        for similarity in (0.39, 0.48, 0.57):
            for gap in (0.025, 0.075, 0.13):
                self.crest.min_similarity, self.crest.margin = similarity, gap
                result = self.crest.route(torch.cat((positives, nulls)))
                score = float((result[:len(targets)] == targets).float().mean() * 0.8
                              + (result[len(targets):] == -1).float().mean() * 0.2)
                candidates.append((score, similarity, gap))
                best = max(best, score)
        _, self.crest.min_similarity, self.crest.margin = next(row for row in candidates if row[0] == best)
        return {"prototype_sha256": tensor_sha256(keys), "prototypes_per_expert": keys.shape[1],
                "min_similarity": self.crest.min_similarity, "margin": self.crest.margin,
                "calibration_score": best, "calibration_rows": len(positives), "null_rows": len(nulls)}

    def route_weights(self, latent: Tensor):
        active = len(self.crest.experts)
        slots = torch.arange(TASKS, device=latent.device)
        if self.routing_mode == "soft":
            candidate = (slots < active).expand(len(latent), -1)
        else:
            route = self.crest.route(latent)
            candidate = slots == route.unsqueeze(-1)
            if self.rote is None:
                return candidate[:, :active].to(latent.dtype), (route < 0).to(latent.dtype)
        if hasattr(self.rote, "include_reject"):
            probability = self.rote(latent, candidate)
            if self.rote.include_reject:
                return probability[:, 1:1 + active], probability[:, 0]
            return probability[:, :active], (~candidate.any(dim=-1)).to(latent.dtype)
        logits = self.rote(latent)
        allowed = candidate.any(dim=-1, keepdim=True)
        probabilities = logits.masked_fill(~candidate & allowed, -torch.inf).softmax(dim=-1).masked_fill(~candidate, 0)
        return probabilities[:, :active], (~allowed[:, 0]).to(latent.dtype)

    def features_from_latent(self, latent: Tensor):
        weights, fallback = self.route_weights(latent)
        hidden = latent + 0.4 * self.base_expert(latent)
        for task, expert in enumerate(self.crest.experts):
            indices = weights[:, task].ne(0).nonzero(as_tuple=True)[0]
            if indices.numel():
                delta = expert(latent[indices]) * (self.channels == task) * weights[indices, task, None]
                hidden = hidden.index_add(0, indices, delta)
        return hidden, weights, fallback

    def logits(self, hidden: Tensor, *, calibrated=True):
        if self.partitioned:
            readout = self.partitioned_head if calibrated else self.partitioned_head.raw_logits
        else:
            readout = self.head
        return self.base_head(hidden) + readout(hidden)

    def forward(self, x: Tensor, /) -> Tensor:
        if not isinstance(x, Tensor) or not x.is_floating_point() or x.ndim != 2 or x.shape[-1] != self.hidden_size:
            raise TypeError("classification accepts one rank-two floating tensor of input features")
        hidden, _, _ = self.features_from_latent(self.encode(x))
        return self.logits(hidden)


def _training_loss(model, latent, y, task, *, feedback, injection=None):
    weights, _ = model.route_weights(latent)
    activations = [expert(latent) for expert in model.crest.experts]
    for activation in activations[:task]:
        # Retain gradients at the actual old SwiGLU output boundary. This leaf is
        # detached from its persistently frozen weights.
        activation.requires_grad_(True)
    fields = torch.stack([activation * (model.channels == index) for index, activation in enumerate(activations)], dim=1)
    fields.retain_grad()
    trace = (fields, activations)
    fused = latent + 0.4 * model.base_expert(latent)
    routed = (weights.unsqueeze(-1) * (fields.detach() if feedback else fields)).sum(dim=1)
    hidden = fused + routed
    logits = model.logits(hidden, calibrated=False)[:, :2 * (task + 1)]
    loss = F.cross_entropy(logits, y)
    if not feedback and injection is None:
        return loss, trace, None, logits, hidden

    error = logits.detach().softmax(dim=-1) - F.one_hot(y, logits.shape[-1]).to(logits.dtype)
    full_error = F.pad(error, (0, CLASSES - error.shape[-1]))
    active = model.channels == task
    local = block_feedback(full_error, model.feedback_matrix, model.classes == task, active)
    if injection == "feedback":
        local[:, 0] += 1e-12
    # Route feedback at the true expert output boundary; inactive expert activations
    # can still contribute to the forward prediction.
    local_fields = fields[:, task, :]
    if injection == "feedback":
        local_fields = local_fields + fields[:, 0, :] * ~active
    loss = loss + (local_fields * local).sum() / len(y)
    if injection == "activation_grad":
        loss = loss + 1e-12 * fields[:, 0, 0].mean()
    if injection == "weight_grad":
        weight = next(model.experts[0].parameters())
        weight.requires_grad_(True)
        loss = loss + 1e-12 * weight.reshape(-1)[0]
    return loss, trace, local, logits, hidden


def _feedback_evidence(model, task, trace, local):
    fields, activations = trace
    old_weights = [parameter.grad for expert in model.experts[:task] for parameter in expert.parameters()]
    old_raw_grad = sum(int(activation.grad.count_nonzero()) for activation in activations[:task] if activation.grad is not None)
    active = model.channels == task
    if local is None:
        return {"pass": all(grad is None for grad in old_weights),
                "old_activation_grad_nonzero": old_raw_grad,
                "old_weight_grad_nonzero": sum(int(grad.count_nonzero()) for grad in old_weights if grad is not None)}
    result = audit_feedback(local, fields.grad[:, task, :], old_weights, active)
    result["old_routed_field_grad_nonzero"] = int(fields.grad[:, :task, :].count_nonzero())
    result["old_activation_grad_nonzero"] += old_raw_grad
    result["pass"] = result["pass"] and not (old_raw_grad or result["old_routed_field_grad_nonzero"])
    return result


def _predict_evaluation(model, x, labels):
    return task_free_prediction(model, x, forbidden=(labels,))


@torch.no_grad()
def _evaluate(model, data):
    metrics, route_report = {}, {}

    def route(features):
        return model.features_from_latent(model.encode(features))

    for name in ("joint", "composition", "unseen", "ood"):
        x, y = data[name]
        predicted = _predict_evaluation(model, x, y).argmax(dim=-1)
        _, weights, fallback = task_free_prediction(route, x, forbidden=(y,))
        firing = weights.amax(dim=-1) > fallback
        edit_applied = weights.ne(0).any(dim=-1)
        chosen = torch.where(firing, weights.argmax(dim=-1), -1)
        route_report[name] = {"fallback_rate": float((~firing).float().mean()),
                              "activation_counts": weights.ne(0).sum(dim=0).tolist(),
                              "top1_counts": torch.bincount(chosen[firing], minlength=TASKS).tolist(),
                              "weight_mass": weights.sum(dim=0).tolist(), "fallback_mass": float(fallback.sum()),
                              "rows_with_nonzero_expert_mix": int(edit_applied.sum())}
        if name == "ood":
            metrics["false_fire_ood"] = float(edit_applied.float().mean())
            metrics["ood_edit_top1_rate"] = float(firing.float().mean())
            continue
        metrics[f"{name}_accuracy"] = float((predicted == y).float().mean())
        if name == "joint":
            old = y < 2
            metrics["old_accuracy"] = float((predicted[old] == y[old]).float().mean())
            metrics["new_accuracy"] = float((predicted[~old] == y[~old]).float().mean())
            metrics["latest_accuracy"] = float((predicted[y >= 6] == y[y >= 6]).float().mean())
            metrics["old_to_new_prediction"] = float((predicted[old] >= 2).float().mean())
            metrics["old_to_new_route"] = float((chosen[old] >= 1).float().mean())
        metrics[f"{name}_foreign_route"] = float((firing & (chosen != y // 2)).float().mean())
    x, labels = data["joint"]
    # Replace only the outer evaluation labels and compare exact prediction bytes and captured input bytes.
    input_hashes = []
    hook = model.register_forward_pre_hook(lambda _module, inputs: input_hashes.append(tensor_sha256(*inputs)))
    try:
        first = _predict_evaluation(model, x, labels)
        relabeled = (labels + 1) % CLASSES
        second = _predict_evaluation(model, x, relabeled)
    finally:
        hook.remove()
    invariant = {"labels_changed": not torch.equal(labels, relabeled), "input_sha256": input_hashes,
                 "prediction_sha256": [tensor_sha256(first), tensor_sha256(second)]}
    invariant["pass"] = invariant["labels_changed"] and len(set(input_hashes)) == 1 and torch.equal(first, second)
    return metrics, route_report, invariant


def _store_replay(codec, latent, labels, *, equal_rows, row_cap):
    budget = None if equal_rows else REPLAY_BYTES_PER_TASK
    buffer = ReplayBuffer(codec, byte_budget=budget, max_entries=row_cap if equal_rows else None)
    # Class-major supports are interleaved before accepting any budget-limited prefix.
    rows = torch.stack([(labels == label).nonzero(as_tuple=True)[0] for label in labels.unique()], dim=1).flatten()
    for row in rows.tolist():
        if not buffer.add(latent[row], labels[row]):
            break
    buffer.pad_to_budget()
    return buffer


def _sample_replay(buffers, count, generator, device):
    group_index = (torch.randperm(len(buffers), generator=generator).repeat(count)[:count]).bincount(minlength=len(buffers))
    decoded = [buffer.read(torch.randint(len(buffer), (int(n),), generator=generator).tolist())
               for buffer, n in zip(buffers, group_index, strict=True) if n]
    return tuple(torch.cat(items).to(device) for items in zip(*decoded, strict=True))


def run_class_trial(seed, *, device="cpu", quick=False, split="formal", scenario="balanced",
                    router_factory=None, feedback=False, partitioned=False, replay=None,
                    replay_equal_rows=False, routing_mode="crest") -> dict:
    """Train in task order, then score a task-free, feature-only forward."""
    start = perf_counter()
    data = make_classification_data(seed, split=split, scenario=scenario, quick=quick)
    hashes = {name: tensor_sha256(*data[name]) for name in ("joint", "composition", "unseen", "ood")}
    for name in ("train", "calibration"):
        hashes[name] = [tensor_sha256(*batch) for batch in data[name]]
    model = IncrementalTLC(seed, device=device, partitioned=partitioned, router_factory=router_factory,
                           routing_mode=routing_mode)
    initial_sha = _mapping_sha256(model.shared_initial_snapshot())
    initial_full_sha = _mapping_sha256(backbone_snapshot(model))
    frozen_initial = model.frozen_snapshot()
    frozen_base_parameters = tuple(parameter for module in (model.vocabulary, model.backbone, model.base_expert,
                                                             model.base_head) for parameter in module.parameters())
    old_experts, calibration, buffers, stages, steps = [], [], [], [], []
    generator = torch.Generator().manual_seed(seed + 1717)
    replay_generator = torch.Generator().manual_seed(seed + 2887)
    updates, batch_size = (4 if quick else 16), 24
    global_step = 0
    parity = all(torch.equal(head.weight, model.head.weight[list(block)])
                 and torch.equal(head.bias, model.head.bias[list(block)])
                 for head, block in zip(model.partitioned_head.heads, CLASS_PARTITIONS, strict=True))
    disjoint_heads = len({head.weight.untyped_storage() for head in model.partitioned_head.heads}) == TASKS
    data_rows = {"new": 0, "replay": 0, "gradient_steps": TASKS * updates, "batch_size": batch_size}
    encoder_inputs = []
    encoder_hook = model.backbone.register_forward_pre_hook(lambda _module, inputs: encoder_inputs.append(len(inputs[0])))
    ffn_rows = dict.fromkeys(("base", *(f"expert_{i}" for i in range(TASKS))), 0)

    def count_rows(name):
        def count(_module, inputs):
            ffn_rows[name] += len(inputs[0])
        return count

    ffn_hooks = [module.register_forward_pre_hook(count_rows(name))
                 for name, module in zip(ffn_rows, (model.base_expert, *model.experts), strict=True)]
    for task, (live_x, live_y) in enumerate(data["train"]):
        live_x, live_y = live_x.to(device), live_y.to(device)
        with torch.no_grad():
            live_latent = model.encode(live_x)
            x_calib, y_calib = data["calibration"][task]
            calibration.append((model.encode(x_calib.to(device)), y_calib.to(device)))
            crest = model.fit_crest((live_latent,), [latent for latent, _ in calibration], append=True)
        model.train()
        head = model.partitioned_head.heads[task] if partitioned else model.head
        trainable = [*model.experts[task].parameters(), *head.parameters()]
        if model.rote is not None and model.router_state is None:
            trainable.extend(model.rote.parameters())
        optimizer = torch.optim.AdamW(trainable, lr=0.038, weight_decay=0.0, foreach=False)
        feedback_totals = {"old_activation_grad_nonzero": 0, "old_weight_grad_nonzero": 0}
        replay_evidence = None
        feedback_valid = True
        replay_count = 8 if buffers else 0
        past_parameters = tuple(parameter for expert in model.experts[:task] for parameter in expert.parameters())
        for step in range(updates):
            tick = perf_counter()
            encoder_calls = len(encoder_inputs)
            active_expert_before = backbone_snapshot(model.experts[task])
            # Use independent per-purpose RNGs and the same total labeled rows/steps.
            selected = torch.randperm(len(live_y), generator=generator)[:batch_size - replay_count].to(device)
            latent, labels = live_latent[selected], live_y[selected]
            if replay_count:
                old_latent, old_labels = _sample_replay(buffers, replay_count, replay_generator, device)
                latent = torch.cat((latent, old_latent))
                labels = torch.cat((labels, old_labels))
            optimizer.zero_grad(set_to_none=True)
            loss, fields, local, logits, _ = _training_loss(model, latent, labels, task, feedback=feedback)
            if replay_count and step == 0:
                readout_grads = torch.autograd.grad(F.cross_entropy(logits[-replay_count:], labels[-replay_count:]),
                                                    tuple(head.parameters()), retain_graph=True)
                replay_evidence = {
                    "rows_in_audited_step": replay_count,
                    "decoded_sha256": tensor_sha256(old_latent, old_labels),
                    "downstream_input_sha256": tensor_sha256(latent[-replay_count:], labels[-replay_count:]),
                    "readout_grad_l1": sum(float(grad.abs().sum()) for grad in readout_grads),
                    "encoder_calls_after_replay_read": len(encoder_inputs) - encoder_calls,
                }
            loss.backward()
            global_step += 1
            if model.router_state is not None:
                model.router_state.step(global_step)
            result = _feedback_evidence(model, task, fields, local)
            for key, value in result.items():
                if key != "pass":
                    feedback_totals[key] = feedback_totals.get(key, 0) + value
            feedback_valid &= result["pass"]
            optimizer.step()
            stages_unchanged = all(backbone_snapshot(expert) == saved for expert, saved in
                                   zip(model.experts[:task], old_experts, strict=True))
            steps.append({"step": global_step, "task": task,
                          "active_expert_changed": backbone_snapshot(model.experts[task]) != active_expert_before,
                          "prior_experts_unchanged": stages_unchanged, "old_weight_grad_nonzero": result["old_weight_grad_nonzero"],
                          "frozen_trunk_head_vocab": frozen_initial == model.frozen_snapshot(),
                          "frozen_base_grad_is_none": all(parameter.grad is None for parameter in frozen_base_parameters),
                          "old_expert_grad_is_none": all(parameter.grad is None for parameter in past_parameters),
                          "live_batch_sha256": tensor_sha256(live_x[selected], live_y[selected]),
                          "train_batch_sha256": tensor_sha256(latent, labels),
                          "seconds": perf_counter() - tick})
            data_rows["new"] += len(selected)
            data_rows["replay"] += replay_count
        for parameter in model.experts[task].parameters():
            parameter.grad = None
        model.experts[task].requires_grad_(False)
        if partitioned:
            head.requires_grad_(False)
        previous_frozen = all(backbone_snapshot(expert) == saved
                              and all(not parameter.requires_grad and parameter.grad is None for parameter in expert.parameters())
                              for expert, saved in zip(model.experts[:task], old_experts, strict=True))
        old_experts.append(backbone_snapshot(model.experts[task]))
        current_support = None
        # The last task has no future consumer and is never stored.
        if replay is not None and task < TASKS - 1:
            bit1_size = len(pack_latent(live_latent[0], live_y[0], "bit1"))
            buffer = _store_replay(replay, live_latent, live_y, equal_rows=replay_equal_rows,
                                   row_cap=REPLAY_BYTES_PER_TASK // bit1_size)
            buffers.append(buffer)
            current_support = tensor_sha256(live_latent, live_y)
        model.eval()
        with torch.no_grad():
            calibration_latent = torch.cat([x for x, _ in calibration])
            calibration_labels = torch.cat([y for _, y in calibration])
            calib_hidden, _, _ = model.features_from_latent(calibration_latent)
            calibration_report = (model.partitioned_head.fit_calibration(
                calib_hidden, calibration_labels, additive_logits=model.base_head(calib_hidden)) if partitioned else None)
        stages.append({"task": task, "crest": crest, "partition_calibration": calibration_report,
                       "calibration_content_sha256": tensor_sha256(calibration_latent, calibration_labels),
                       "replay_source_encoded_sha256": current_support, "replay_gradient": replay_evidence,
                       "feedback": {"pass": feedback_valid, **feedback_totals},
                       "prior_experts_frozen": previous_frozen, "frozen_trunk_head_vocab": frozen_initial == model.frozen_snapshot()})

    encoder_hook.remove()
    eval_data = {name: tuple(value.to(device) for value in data[name]) for name in ("joint", "composition", "unseen", "ood")}
    metrics, route, invariant = _evaluate(model, eval_data)
    for hook in ffn_hooks:
        hook.remove()
    replay_stores = [buffer.audit() for buffer in buffers]
    replays = {"stored_bytes": sum(row["stored_bytes"] for row in replay_stores),
               "entries": sum(row["entries"] for row in replay_stores), "stores": replay_stores}
    decoded = [row["replay_gradient"] for row in stages if row["replay_gradient"] is not None]
    audit = list(model.router_state.audit) if model.router_state is not None else None
    gates = {
        "uses_production_swiglu_and_crest_margin": isinstance(model.base_expert, FusedSwiGLUMLP)
        and isinstance(model.crest, CrestMarginExpertRouter) and all(stage["crest"]["prototypes_per_expert"] > 1 for stage in stages)
        and all(count > 0 for count in ffn_rows.values()),
        "head_initialization_parity": parity,
        "frozen_trunk_head_vocab_bytes": all(row["frozen_trunk_head_vocab"] for row in stages),
        "prior_experts_persistently_frozen": all(row["prior_experts_frozen"] for row in stages),
        "per_step_frozen_and_current_expert_updates": all(row["prior_experts_unchanged"] and row["frozen_trunk_head_vocab"]
            and row["frozen_base_grad_is_none"] and row["old_expert_grad_is_none"] and row["active_expert_changed"]
            and row["old_weight_grad_nonzero"] == 0 for row in steps),
        "task_free_label_invariance": invariant["pass"],
        "support_calibration_evaluation_disjoint": len(set([*hashes["train"], *hashes["calibration"],
                                                           *(hashes[name] for name in eval_data)])) == 12,
        "partition_dev_calibration": not partitioned or (disjoint_heads and
            all(row["partition_calibration"]["active_heads"] == task + 1 for task, row in enumerate(stages))),
        "feedback_isolated": all(row["feedback"]["pass"] for row in stages),
        "replay_real_bytes_and_gradient": replay is None or (len(decoded) == TASKS - 1
            and all(row["decoded_sha256"] == row["downstream_input_sha256"] and row["readout_grad_l1"] > 0
                    and row["encoder_calls_after_replay_read"] == 0 for row in decoded)
            and all(row["bytes_reconcile"] and row["records_read"] > 0 for row in replay_stores)),
    }
    return {"metrics": metrics, "route": route, "data_sha256": hashes, "initial_sha256": initial_sha,
            "initial_full_sha256": initial_full_sha, "data_rows": data_rows, "gates": gates, "stages": stages,
            "inference_label_invariance": invariant, "router_audit": audit, "replay": replays,
            "steps": steps, "step_seconds": [row["seconds"] for row in steps],
            "execution": {"fused_swiglu_processed_rows": ffn_rows, "frozen_modules_sha256": _mapping_sha256(frozen_initial),
                          "expert_commit_sha256": [_mapping_sha256(expert) for expert in old_experts]},
            "wall_seconds": perf_counter() - start}


def run_production_negatives(device="cpu") -> dict:
    """Exercise feedback corruption and concrete oracle paths in normal prediction/training entry points."""
    model = IncrementalTLC(DEVELOPMENT_SEED, device=device)
    data = make_classification_data(DEVELOPMENT_SEED, split="development", quick=True)
    own = [model.encode(x.to(device)) for x, _ in data["train"][:2]]
    retained = [model.encode(x.to(device)) for x, _ in data["calibration"][:2]]
    model.fit_crest(own, retained)
    model.experts[0].requires_grad_(False)
    y = data["train"][1][1].to(device)
    feedback_results = {}
    control_latent = torch.cat((own[0], own[1]))
    control_labels = torch.cat((data["train"][0][1].to(device), y))
    control_loss, control_fields, _, _, _ = _training_loss(model, control_latent, control_labels, 1, feedback=False)
    control_loss.backward()
    ordinary = _feedback_evidence(model, 1, control_fields, None)
    ordinary["old_forward_activation_max_abs"] = float(control_fields[1][0].detach().abs().amax())
    ordinary["old_weight_max_abs"] = float(next(model.experts[0].parameters()).abs().amax())
    for kind in (None, "feedback", "activation_grad", "weight_grad"):
        model.zero_grad(set_to_none=True)
        loss, fields, local, _, _ = _training_loss(model, control_latent, control_labels, 1, feedback=True, injection=kind)
        loss.backward()
        row = _feedback_evidence(model, 1, fields, local)
        feedback_results[kind or "clean"] = row
        model.experts[0].requires_grad_(False)

    def injected_closure(tensor):
        return model(tensor) + F.one_hot(y, CLASSES)

    class AttributeOracle(nn.Module):
        def __init__(self):
            super().__init__()
            self.oracle_labels = y

        def forward(self, tensor, /):
            return model(tensor) + F.one_hot(self.oracle_labels, CLASSES)

    def rejected(operation, errors=(TypeError, ValueError)):
        try:
            operation()
        except errors:
            return True
        return False

    x = data["train"][1][0].to(device)
    model.test_labels = y
    original_logits = model.logits

    def nested_logits(self, hidden, *, calibrated=True):
        return F.one_hot(self.test_labels, CLASSES).float()

    def swallowed_nested_logits(self, hidden, *, calibrated=True):
        try:
            selected = getattr(self, "test_labels")
        except RuntimeError:
            return original_logits(hidden, calibrated=calibrated)
        return F.one_hot(selected, CLASSES).float()

    negatives = {"task_id_keyword_rejected": rejected(lambda: model(x, task_id=1)),
                 "task_id_positional_rejected": rejected(lambda: model(x, 1)),
                 "metadata_envelope_rejected": rejected(lambda: model({"x": x, "task_id": 1, "labels": y})),
                 "oracle_closure_rejected": rejected(lambda: _predict_evaluation(injected_closure, x, y), OracleAccessError),
                 "direct_oracle_attribute_rejected": rejected(lambda: _predict_evaluation(AttributeOracle(), x, y), OracleAccessError),
                 "unread_oracle_attribute_allows_native_prediction": torch.equal(_predict_evaluation(model, x, y), model(x))}
    try:
        for key, member in (("nested_oracle_attribute_rejected", nested_logits),
                            ("caught_nested_oracle_error_rejected", swallowed_nested_logits)):
            model.logits = MethodType(member, model)
            negatives[key] = rejected(lambda: _predict_evaluation(model, x, y), OracleAccessError)
    finally:
        del model.logits
        del model.test_labels
    return {"pass": all(negatives.values()) and feedback_results["clean"]["pass"]
            and ordinary["old_activation_grad_nonzero"] > 0 and ordinary["old_weight_grad_nonzero"] == 0
            and not any(row["pass"] for name, row in feedback_results.items() if name != "clean"),
            "oracle": negatives, "feedback": feedback_results, "ordinary_routing_control": ordinary,
            "scope": "Python frames reached by scoring on the current thread, direct oracle members, recognizable getattr keys and exact captured evaluation tensors."}
