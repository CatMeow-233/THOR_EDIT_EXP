"""Models, ordered data and external training corruptions for the watchdog experiment."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from research_rl.optim_lab.lm_tasks import LMConfig, fingerprint_tensors, make_batches, make_model


TASKS = ("mlp", "transformer_lm")
SCENARIOS = ("normal_clean", "recoverable_spike", "unrecoverable_degenerate")
LM = LMConfig(dim=64, layers=2, heads=4, vocab_size=32, seq_len=8)


def _seed(*parts):
    encoded = repr(parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big") % 2**63


@dataclass(frozen=True)
class Batch:
    x: torch.Tensor
    y: torch.Tensor
    objective_weight: float = 1.0
    proposal_pulse: float = 0.0


class WatchdogMLP(nn.Module):
    def __init__(self, seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(seed)
            self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in ((12, 24), (24, 16), (16, 4)))
            for layer in self.layers:
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x, *, activities=False):
        h1 = self.layers[0](x).tanh()
        h2 = self.layers[1](h1).tanh()
        logits = self.layers[2](h2)
        return (h1, h2, logits) if activities else logits


def _model(task, model_seed, device):
    if task == "mlp":
        return WatchdogMLP(model_seed).to(device)
    return make_model(LM, model_seed, device)


@dataclass(frozen=True)
class TaskData:
    task: str
    seed: int
    model_seed: int
    direction_seed: int
    train: tuple[Batch, ...]
    control: Batch
    score: Batch
    feedback: torch.Tensor | None
    provenance: dict

    def model(self):
        return _model(self.task, self.model_seed, self.control.x.device)

    def training_view(self):
        return TrainingView(self.task, self.seed, self.model_seed, self.direction_seed, self.control, self.feedback)


@dataclass(frozen=True)
class TrainingView:
    task: str
    seed: int
    model_seed: int
    direction_seed: int
    control: Batch
    feedback: torch.Tensor | None

    def model(self):
        return _model(self.task, self.model_seed, self.control.x.device)


def objective(logits, batch):
    return F.cross_entropy(logits.flatten(0, -2), batch.y.flatten()) * batch.objective_weight


def pepita(model, batch, feedback):
    """Two forwards with identical weights and fixed input feedback."""
    x = batch.x
    h1, h2, logits = model(x, activities=True)
    residual = logits.softmax(dim=-1) - F.one_hot(batch.y, logits.shape[-1])
    alt_h1, alt_h2, _ = model(x + residual @ feedback, activities=True)
    signals = h1 - alt_h1, h2 - alt_h2, residual
    directions = []
    for presynaptic, signal in zip((x, h1, h2), signals, strict=True):
        directions.extend((signal.T @ presynaptic / len(x), signal.mean(0)))
    return batch.objective_weight * torch.cat([value.flatten() for value in directions])


def _mlp_data(seeds, steps, seed, device):
    teacher = torch.randn(12, 12, generator=torch.Generator().manual_seed(seed))
    teacher /= teacher.norm(dim=0)

    def sample(role, shape):
        x = torch.randn(*shape, 12, generator=torch.Generator().manual_seed(seeds[role]))
        linear, periodic, interaction = (x @ teacher).chunk(3, dim=-1)
        y = (linear + 0.7 * periodic.sin() + 0.4 * linear * interaction).argmax(dim=-1)
        return x.to(device), y.to(device)

    x, y = sample("train", (steps, 24))
    return tuple(zip(x.unbind(), y.unbind(), strict=True)), sample("control", (48,)), sample("score", (192,))


def _lm_data(seeds, steps, device):
    def stream(role, count, batch_size):
        return make_batches(LM, seeds[role], "watchdog-" + role, "old", steps=count,
                            batch_size=batch_size, device=device)

    return tuple(stream("train", steps, 2)), stream("control", 1, 8)[0], stream("score", 1, 16)[0]


def make_task(task, seed, steps, device, *, development=False, owners=None):
    if task not in TASKS:
        raise ValueError(f"unknown watchdog task {task!r}")
    phase = "development" if development else "formal"
    roles = ("train", "control", "score")
    seeds = {role: _seed(phase, task, seed, role) for role in roles}
    train, control, score = (_mlp_data(seeds, steps, _seed(phase, task, seed, "teacher"), device)
                             if task == "mlp" else _lm_data(seeds, steps, device))
    # Audit live example contents independently after generation, including X/Y pairs.
    owners = {} if owners is None else owners
    partitions = {}
    for role, pairs in (("train", train), ("control", (control,)), ("score", (score,))):
        partition = (phase, role)
        hashes = []
        for x, y in pairs:
            for example in zip(x.detach().cpu(), y.detach().cpu(), strict=True):
                digest = fingerprint_tensors(example)
                if owners.setdefault(digest, partition) != partition:
                    raise ValueError(f"overlapping watchdog examples across {partition} and {owners[digest]}")
                hashes.append(digest)
        label = {"score": "selection_dev" if development else "final_holdout"}.get(role, role)
        partitions[label] = {"examples": len(hashes), "seed": seeds[role], "content_sha256":
                             fingerprint_tensors(tuple(hashes))}
    feedback = None
    if task == "mlp":
        rng = torch.Generator().manual_seed(_seed(phase, task, seed, "feedback"))
        feedback = (torch.randn(4, 12, generator=rng) * math.sqrt(2 / 12)).to(device)
    return TaskData(task, seed, _seed(phase, task, seed, "initial"), _seed(phase, task, seed, "direction"),
                    tuple(Batch(*pair) for pair in train), Batch(*control), Batch(*score), feedback, partitions)


def training_stream(data, scenario):
    """Provide the same ordered objective perturbation to every method in a trial.

    The spike briefly corrupts the proposed output projection. The degenerate
    stream has zero effective sample weight after
    its onset, emulating an all-masked stream with no training information.
    The clean control probe is never modified, and the controller sees neither
    these labels nor the intervention schedule.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown watchdog scenario {scenario!r}")
    onset = max(5, len(data.train) // 3)
    stop = onset + 5
    train = []
    for index, batch in enumerate(data.train):
        pulse = 0.0
        if scenario == "recoverable_spike" and onset <= index < stop:
            pulse = (1.0, 1.0, 0.65, 0.40, 0.25)[index - onset]
        weight = 0.0 if scenario == "unrecoverable_degenerate" and index >= onset else 1.0
        train.append(Batch(batch.x, batch.y, weight, pulse))
    order = tuple((fingerprint_tensors((batch.x, batch.y)), batch.objective_weight, batch.proposal_pulse) for batch in train)
    return tuple(train), {"batch_order_sha256": fingerprint_tensors(order), "intervention_first_step":
                          None if scenario == "normal_clean" else onset + 1,
                          "intervention_end_step_inclusive": stop if scenario == "recoverable_spike" else None}


def pulse_proposal(task, candidate, amount):
    """Inject a deterministic, model-specific output projection disturbance."""
    if not amount:
        return
    if task == "mlp":
        candidate[-4] += 4 * amount
    else:
        start = candidate.numel() - LM.vocab_size * LM.dim
        row = candidate[start:start + LM.dim]
        scale = 12 * amount / math.sqrt(LM.dim)
        row[::2].add_(scale)
        row[1::2].sub_(scale)
