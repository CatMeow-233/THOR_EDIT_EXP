"""Paired, content-sealed synthetic language-model tasks and gradient stress."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from research_rl.optim_lab.lm_tasks import BatchStream, LMConfig, check_isolation, fingerprint_tensors, make_batches


BATCH_SIZE = 1
SMALL = "small_2x64"
WIDE = "wide_4x128"
CONFIGS = {
    SMALL: LMConfig(dim=64, layers=2, heads=4, seq_len=8),
    WIDE: LMConfig(dim=128, layers=4, heads=4, seq_len=8),
}
FORMAL_STEPS = {SMALL: 168, WIDE: 48}
QUICK_STEPS = {SMALL: 8, WIDE: 4}
REGIMES = ("normal", "stress")
DOMAINS = ("old", "new")
ORIGINAL_PRESSURE_MULTIPLIER = 32.0
PRESSURE_MULTIPLIERS = (ORIGINAL_PRESSURE_MULTIPLIER, 64.0, 128.0)
PRESSURE = {
    "pulse_period_steps": 7,
    "first_pulse_step": 2,
    "amplification": 128.0,
    "attenuation": 1.0 / 32.0,
    "fraction_of_rows_or_columns": 0.25,
    "parameters": ("blocks.0.qkv.weight", "token_embedding.weight", "blocks.1.down.weight"),
    "application": "After backward, before optimizer state updates; fixed alternating row/column pulses.",
}


@dataclass(frozen=True)
class StressStream(BatchStream):
    rejected_duplicate_samples: int
    sealed_batch_hashes: tuple[str, ...]

    def audit(self) -> dict:
        return {
            **self.summary,
            "rejected_duplicate_samples": self.rejected_duplicate_samples,
            "record_ids": self.record_ids,
            "sample_content_hashes": self.content_hashes,
            "ordered_batch_hashes": self.sealed_batch_hashes,
        }


@dataclass(frozen=True)
class StressTrial:
    role: str
    seed: int
    architecture: str
    initial_seed: int
    train: StressStream
    validation: tuple[StressStream, ...]
    validation_batches: tuple[tuple[torch.Tensor, torch.Tensor], ...]

    @property
    def config(self) -> LMConfig:
        return CONFIGS[self.architecture]

    def audit(self) -> dict:
        return {
            "role": self.role,
            "seed": self.seed,
            "architecture": self.architecture,
            "initial_seed": self.initial_seed,
            "train": self.train.audit(),
            "validation": {domain: stream.audit() for domain, stream in zip(DOMAINS, self.validation, strict=True)},
        }


def make_trial(ledger: StressDataLedger, role: str, seed: int, architecture: str,
               *, steps: int, eval_steps: int) -> StressTrial:
    prefix = f"wild-path/{role}/{architecture}"
    config = CONFIGS[architecture]
    initial_seed = ledger.seed(f"{prefix}/initial", seed)

    def sample(shard, kind, length):
        namespace = f"{prefix}/{shard}/{seed}"
        return ledger.stream(config, ledger.seed(namespace, seed), namespace, kind, steps=length)

    train = sample("train", "old", steps)
    validation = tuple(sample(f"validation/{domain}", domain, eval_steps) for domain in DOMAINS)
    validation_batches = tuple(
        tuple(torch.cat(tensors) for tensors in zip(*stream.batches, strict=True))
        for stream in validation
    )
    return StressTrial(role, seed, architecture, initial_seed, train, validation, validation_batches)


class StressDataLedger:
    """Unique RNG seeds and exact sample contents shared across all trial phases."""

    def __init__(self, device: torch.device):
        self.device = device
        self.seen_content = set()
        self.seeds = set()

    def seed(self, namespace, seed):
        result = int(fingerprint_tensors(("wild-path/stress-v1", namespace, seed))[:15], 16)
        if result in self.seeds:
            raise RuntimeError(f"optimizer experiment seed collision: {namespace}")
        self.seeds.add(result)
        return result

    def stream(self, config, seed, shard, kind, *, steps):
        # Draw a deterministic prefix and top up only after a repeated content hash.
        batches, records = [], []
        generation = rejected = 0
        while len(batches) < steps:
            stream = make_batches(
                config, seed, f"{shard}/{generation}", kind,
                steps=steps - len(batches), batch_size=BATCH_SIZE,
            )
            for batch, record in zip(stream.batches, stream.records, strict=True):
                if record.content_hash in self.seen_content:
                    rejected += 1
                    continue
                self.seen_content.add(record.content_hash)
                batches.append(batch)
                records.append(record)
            generation += 1
        seals = tuple(fingerprint_tensors(batch) for batch in batches)
        device_batches = tuple(zip(
            *(torch.stack(tensors).to(self.device).unbind() for tensors in zip(*batches, strict=True)),
            strict=True,
        ))
        return StressStream(device_batches, tuple(records), seed, shard, kind,
                            fingerprint_tensors(seals), rejected, seals)


def audit_trial_isolation(trials: tuple[StressTrial, ...]) -> dict:
    """Recompute live content and batch order, and require each data stream to be disjoint."""
    streams, seeds, errors = {}, {}, []
    for trial in trials:
        prefix = f"{trial.role}/{trial.architecture}/{trial.seed}"
        for purpose, stream in zip(("train", *DOMAINS), (trial.train, *trial.validation), strict=True):
            key = f"{prefix}/{purpose}"
            if key in streams:
                errors.append(f"duplicate trial stream identity: {key}")
            streams[key] = stream
            seeds[key] = [stream.seed, trial.initial_seed] if purpose == "train" else [stream.seed]
            hashes = tuple(fingerprint_tensors(batch) for batch in stream)
            if hashes != stream.sealed_batch_hashes or fingerprint_tensors(hashes) != stream.batch_order_hash:
                errors.append(f"ordered batch content mismatch: {key}")
        for domain, stream, batch in zip(DOMAINS, trial.validation, trial.validation_batches, strict=True):
            expected = tuple(torch.cat(tensors) for tensors in zip(*stream.batches, strict=True))
            if fingerprint_tensors(batch) != fingerprint_tensors(expected):
                errors.append(f"evaluation batch content mismatch: {prefix}/{domain}")
    isolation = check_isolation(streams, seeds)
    isolation["errors"].extend(errors)
    isolation["passed"] = not isolation["errors"]
    isolation["status"] = "ok" if isolation["passed"] else "failed"
    return isolation


class GradientPressure:
    """Shared pressure schedule acting on actual optimizer input gradients."""

    def __init__(self, model):
        named_parameters = dict(model.named_parameters())
        self.parameters = tuple(named_parameters[name] for name in PRESSURE["parameters"])

    @torch.no_grad()
    def apply(self, step: int, *, witness: bool = False) -> dict | None:
        offset = step - PRESSURE["first_pulse_step"]
        if offset < 0 or offset % PRESSURE["pulse_period_steps"]:
            return None
        pulse = offset // PRESSURE["pulse_period_steps"]
        axis = pulse % 2
        evidence = {"step": step, "axis": "rows" if axis == 0 else "columns"}
        for index, parameter in enumerate(self.parameters):
            gradient = parameter.grad
            if gradient is None or gradient.ndim != 2:
                raise RuntimeError("gradient pressure requires a matrix gradient for each named weight")
            count = int(gradient.shape[axis] * PRESSURE["fraction_of_rows_or_columns"])
            high = gradient.narrow(axis, 0, count)
            low = gradient.narrow(axis, gradient.shape[axis] - count, count)
            if index == 0 and witness:
                evidence["first_weight_amplified_max_before"] = high.abs().amax().item()
                evidence["first_weight_attenuated_max_before"] = low.abs().amax().item()
            high.mul_(PRESSURE["amplification"])
            low.mul_(PRESSURE["attenuation"])
            if index == 0 and witness:
                evidence["first_weight_amplified_max_after"] = high.abs().amax().item()
                evidence["first_weight_attenuated_max_after"] = low.abs().amax().item()
        return evidence


def expected_pulses(steps: int) -> tuple[int, ...]:
    return tuple(range(PRESSURE["first_pulse_step"], steps + 1, PRESSURE["pulse_period_steps"]))
