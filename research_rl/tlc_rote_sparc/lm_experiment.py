"""Frozen causal Transformer adaptation on documentary text and Python bytes."""

from __future__ import annotations

import ast
import hashlib
import itertools
import math
import random
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import fmean
from time import perf_counter
from unittest.mock import patch

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from research_rl.forward_only.guards import AuditViolation
from research_rl.models.efficient_ffn import CrestMarginExpertRouter, FusedSwiGLUMLP
from research_rl.optim_lab.lm_tasks import LMConfig, fingerprint_tensors, make_model

from .latent_replay import CODECS, ReplayBuffer, pack_latent, replay_codec_audit, unpack_latent
from .oracle_guard import OracleAccessError, task_free_prediction
from .rote_router import RoteRouter, RouterStepState
from .sparc_partition import audit_feedback, block_feedback


_ROOT = Path(__file__).resolve().parents[2]
_LM = LMConfig(dim=64, layers=2, heads=4, vocab_size=256, seq_len=16)
_DEV_SEED = 314159
_CORPORA = {
    "development": {
        "old_fit": "docs/research_rl/README.md",
        "old_score": "docs/research_rl/DEPLOY_GPU.md",
        "new_fit": "research_rl/optim_lab/lm_tasks.py",
        "new_score": "research_rl/optim_lab/loss_predictor_opt.py",
    },
    "formal": {
        "old_fit": "docs/research_rl/API.md",
        "old_score": "README.md",
        "new_fit": "research_rl/forward_only/fitted_zo_update.py",
        "new_score": "research_rl/algo_suite/block_rl.py",
    },
}
_ROUTER_FAST = {"method": "timescale", "T": 1, "lr": 0.2, "ema": 0.9}
_FROZEN_HARD_G_CONFIG = {"method": "timescale", "T": 4, "lr": 0.24, "ema": 0.0}
_FROZEN_HARD_G_CLASSIFICATION_DEV_SEED = 104729
_HARD_G_ARMS = ("G_hard", "G_hard_fast_T1")


@dataclass(frozen=True)
class _Arm:
    feedback: bool = False
    domain_heads: bool = False
    codec: str | None = None
    matching: str | None = None
    rote: dict | None = None
    canonical_admission: bool = False


_BASE_ARMS = {
    "A": _Arm(),
    "B": _Arm(feedback=True),
    "C": _Arm(domain_heads=True),
    "E": _Arm(feedback=True, domain_heads=True),
    **{f"D_{codec}_{matching}": _Arm(codec=codec, matching=matching)
       for matching in ("equal_bytes", "equal_count") for codec in CODECS},
}


def _synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def _candidate_windows(raw: bytes, *, code: bool) -> list[bytes]:
    if code:
        tree = ast.parse(raw)
        ignored = set()
        for item in ast.walk(tree):
            items = getattr(item, "body", None)
            if isinstance(items, list) and items and isinstance(items[0], ast.Expr):
                first = items[0]
                if isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                    ignored.update(range(first.lineno, first.end_lineno + 1))
        lines = (line.rstrip() for i, line in enumerate(raw.splitlines(), 1)
                 if i not in ignored and not line.lstrip().startswith(b"#"))
    else:
        prose = []
        fenced = False
        for line in raw.splitlines():
            line = line.strip()
            if line.startswith(b"```"):
                fenced = not fenced
            elif not fenced and line[:1] not in (b"#", b"<", b"|", b"!", b"`"):
                prose.append(line)
        lines = prose
    width = _LM.seq_len + 1
    return [
        line[start:start + width]
        for line in lines
        for start in range(0, len(line) - width + 1, width)
        if line[start:start + width].strip()
    ]


class _Corpus:
    def __init__(self):
        self._seen_inputs: set[bytes] = set()
        self._sources = {}
        self.source_hashes = {}
    def _source(self, role, name):
        if (role, name) not in self._sources:
            path = _CORPORA[role][name]
            raw = (_ROOT / path).read_bytes()
            self.source_hashes[path] = hashlib.sha256(raw).hexdigest()
            self._sources[role, name] = _candidate_windows(raw, code=name.startswith("new"))
        return self._sources[role, name]

    def rows(self, role, seed, plan):
        rows, manifests = {}, {}
        for name, (source, count) in plan.items():
            pool = self._source(role, source).copy()
            random.Random(f"tlc-lm-v1:{role}:{seed}:{name}").shuffle(pool)
            selected = []
            for window in pool:
                prompt = window[:-1]
                if prompt in self._seen_inputs:
                    continue
                self._seen_inputs.add(prompt)
                selected.append(window)
                if len(selected) == count:
                    break
            if len(selected) != count:
                raise ValueError(f"corpus shard {role}/{name} has {len(selected)} of {count} unique windows")
            tensor = torch.tensor([list(window) for window in selected], dtype=torch.long)
            rows[name] = tensor
            manifests[name] = {
                "source": _CORPORA[role][source],
                "rows": count,
                "ordered_content_sha256": fingerprint_tensors(tensor),
                "content_sha256": [hashlib.sha256(window).hexdigest() for window in selected],
                "input_sha256": [hashlib.sha256(window[:-1]).hexdigest() for window in selected],
            }
        return rows, manifests


def _data_plan(quick):
    pretrain, warm, adapt, score, calibration, combination = (12, 4, 8, 12, 8, 4) if quick else (40, 16, 32, 24, 16, 12)
    plan = {
        "pretrain": ("old_fit", pretrain * 8),
        "old_train": ("old_fit", warm * 8),
        "new_train": ("new_fit", adapt * 8),
        "old_calibration": ("old_fit", calibration),
        "new_calibration": ("new_fit", calibration),
        "old_score": ("old_score", score),
        "new_score": ("new_score", score),
        "old_composition": ("old_score", combination),
        "new_composition": ("new_score", combination),
    }
    return plan, pretrain, warm, adapt


def _split(tokens):
    return tokens[..., :-1].contiguous(), tokens[..., 1:].contiguous()


def _hidden(backbone, tokens):
    positions = torch.arange(tokens.shape[-1], device=tokens.device)
    hidden = backbone.token_embedding(tokens) + backbone.position_embedding(positions)
    for block in backbone.blocks:
        hidden = block(hidden)
    return backbone.final_norm(hidden)


def _nll(logits, targets):
    return F.cross_entropy(logits.reshape(-1, _LM.vocab_size), targets.reshape(-1))


def _pretrain(seed, corpus, device):
    model = make_model(_LM, seed, device)
    starting_sha = fingerprint_tensors(model.state_dict())
    scorer = _split(corpus["old_score"])
    with torch.no_grad():
        before = float(_nll(model(scorer[0]), scorer[1]))
    opt = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=0.0)
    consumed = []
    for batch in corpus["pretrain"].split(8):
        consumed.append(fingerprint_tensors(batch))
        x, y = _split(batch)
        opt.zero_grad(set_to_none=True)
        _nll(model(x), y).backward()
        opt.step()
    model.zero_grad(set_to_none=True)
    model.requires_grad_(False).eval()
    frozen_sha = fingerprint_tensors(model.state_dict())
    with torch.no_grad():
        after_old = float(_nll(model(scorer[0]), scorer[1]))
        new_x, new_y = _split(corpus["new_score"])
        after_new = float(_nll(model(new_x), new_y))
    return model, {
        "before_pretrain_old_nll": before, "after_pretrain_old_nll": after_old,
        "after_pretrain_new_nll": after_new, "steps": len(consumed),
        "old_nll_improvement": before - after_old, "initial_sha256": starting_sha,
        "frozen_sha256": frozen_sha, "ordered_batch_sha256": fingerprint_tensors(tuple(consumed)),
        "no_backbone_grad": all(parameter.grad is None for parameter in model.parameters()),
    }


@torch.no_grad()
def _prototype_bank(hidden):
    rows = F.normalize(hidden.reshape(-1, _LM.dim), dim=-1)
    centers = [rows.mean(dim=0)]
    for _ in range(3):
        distances = rows @ F.normalize(torch.stack(centers), dim=-1).T
        centers.append(rows[distances.amax(dim=-1).argmin()])
    means = torch.stack(centers)
    for _ in range(3):
        indices = (rows @ F.normalize(means, dim=-1).T).argmax(dim=-1)
        means = torch.stack([
            rows[indices == i].mean(dim=0) if bool((indices == i).any()) else center
            for i, center in enumerate(means)
        ])
    return means


class _Adapter(nn.Module):
    def __init__(self, lm_head, seed, old_bank, route_center, arm, device):
        super().__init__()
        self.arm = arm
        self.lm_head = lm_head
        self.rote = RoteRouter(_LM.dim, num_experts=2, seed=seed, include_reject=True).to(device)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            experts = [FusedSwiGLUMLP(_LM.dim, _LM.dim, device="cpu") for _ in range(2)]
            self.heads = nn.ModuleList([
                nn.Linear(_LM.dim, _LM.vocab_size, bias=False, device="cpu") for _ in range(2)
            ]).to(device)
            for head in self.heads:
                nn.init.normal_(head.weight, std=0.01)
            local_map = torch.randn(2, _LM.vocab_size, _LM.dim) / math.sqrt(_LM.vocab_size)
        self.crest = CrestMarginExpertRouter(
            nn.Identity(), [expert.to(device) for expert in experts],
            torch.stack([old_bank, -old_bank]), min_similarity=0.24, margin=0.025,
        )
        self.register_buffer("route_center", route_center.detach().clone())
        self.register_buffer("feedback_map", torch.block_diag(*local_map).to(device))
        self.register_buffer("class_masks", F.one_hot(torch.arange(2, device=device), 2).bool()
                             .repeat_interleave(_LM.vocab_size, dim=1))
        self.register_buffer("channel_masks", F.one_hot(torch.arange(2, device=device), 2).bool()
                             .repeat_interleave(_LM.dim, dim=1))
        self.register_buffer("head_log_scale", torch.zeros(2, device=device))
        self.register_buffer("head_log_temps", torch.zeros(2, device=device))

    def weights(self, latent: Tensor) -> Tensor:
        if not isinstance(latent, Tensor) or latent.ndim != 3 or not latent.is_floating_point():
            raise TypeError("LM inference requires a float latent batch [batch, time, width]")
        features = latent - self.route_center
        if self.arm.rote is None:
            slots = self.crest.route(features)
            return F.one_hot(slots + 1, 3).to(latent.dtype)
        if self.arm.canonical_admission:
            slots = self.crest.route(features)
            candidates = slots.unsqueeze(-1) == torch.arange(self.rote.num_experts, device=features.device)
            return self.rote(features, candidates)
        keys = F.normalize(self.crest.prototypes, dim=-1).flatten(0, 1)
        similarities = (F.normalize(features, dim=-1) @ keys.T).unflatten(-1, (2, -1)).amax(dim=-1)
        eligible = similarities >= self.crest.min_similarity
        return self.rote(features, eligible)

    def expert_features(self, latent, *, probe_frozen=False):
        old, new = self.crest.experts
        old_features = old(latent)
        if probe_frozen:
            # Probe the activation gradient without reattaching the frozen parameter graph.
            old_features = old_features.detach().requires_grad_(True)
        return torch.cat((old_features, new(latent)), dim=-1)

    def corrections(self, features):
        return torch.stack([head(block) for head, block in zip(self.heads, features.chunk(2, dim=-1), strict=True)], dim=-2)

    def logits(self, base, correction, weights):
        if not self.arm.domain_heads:
            return base + (correction * weights[..., 1:, None]).sum(dim=-2)
        scale = self.head_log_scale.exp().unsqueeze(-1)
        temperature = self.head_log_temps.exp().unsqueeze(-1)
        alternatives = F.log_softmax((base.unsqueeze(-2) + correction * scale) / temperature, dim=-1)
        components = torch.cat([base.log_softmax(dim=-1).unsqueeze(-2), alternatives], dim=-2)
        log_weights = weights.clamp_min(1e-30).log()
        if self.arm.canonical_admission:
            log_weights = log_weights.masked_fill(weights == 0, -torch.inf)
        return (components + log_weights.unsqueeze(-1)).logsumexp(dim=-2)

    def forward(self, latent: Tensor):
        """The public adaptation inference path only accepts latent tensors."""
        weights = self.weights(latent)
        return self.logits(self.lm_head(latent), self.corrections(self.expert_features(latent)), weights), weights


@torch.no_grad()
def _canonical_scoring_evidence(slots, logits, weights, base):
    if weights.shape[:-1] != slots.shape or weights.shape[-1] != 3:
        raise AuditViolation("hard CREST+Margin admission returned an invalid weight shape")
    rejected = slots < 0
    allowed = slots.unsqueeze(-1) == torch.arange(2, device=slots.device)
    active = weights[..., 1:].ne(0)
    report = {
        "tokens": slots.numel(),
        "canonical_rejected_tokens": int(rejected.count_nonzero()),
        "canonical_admitted_tokens": int((~rejected).count_nonzero()),
        "canonical_route_sha256": fingerprint_tensors(slots),
        "admitted_expert_nonzero_tokens": int((active.any(dim=-1) & ~rejected).count_nonzero()),
        "native_rejected_expert_nonzero_elements": int(active[rejected].count_nonzero()),
        "native_rejected_fallback_not_one": int(weights[..., 0][rejected].ne(1).count_nonzero()),
        "outside_canonical_expert_nonzero_elements": int((active & ~allowed).count_nonzero()),
        "native_rejected_logits_match_frozen_base": torch.equal(logits[rejected], base[rejected]),
        "finite_nonnegative_normalized_weights": bool(torch.isfinite(weights).all() and weights.ge(0).all()
                                                   and torch.allclose(weights.sum(dim=-1),
                                                                      torch.ones_like(weights[..., 0]),
                                                                      atol=1e-6, rtol=0)),
    }
    if (report["native_rejected_expert_nonzero_elements"] or report["native_rejected_fallback_not_one"]
            or report["outside_canonical_expert_nonzero_elements"]
            or not report["native_rejected_logits_match_frozen_base"]
            or not report["finite_nonnegative_normalized_weights"]):
        raise AuditViolation("hard CREST+Margin admission violated by scored weights or rejected logits")
    return report


def _evaluation_prediction(adapter, latent, *, forbidden, hard_admission_audit=None):
    if not adapter.arm.canonical_admission:
        return task_free_prediction(adapter, latent, forbidden=forbidden)
    before = adapter.crest.route(latent - adapter.route_center)
    logits, weights = task_free_prediction(adapter, latent, forbidden=forbidden)
    after = adapter.crest.route(latent - adapter.route_center)
    if not torch.equal(before, after):
        raise AuditViolation("hard CREST+Margin admission changed while scoring the same input")
    base = adapter.lm_head(latent)
    if adapter.arm.domain_heads:
        base = base.log_softmax(dim=-1)
    evidence = _canonical_scoring_evidence(before, logits, weights, base)
    if hard_admission_audit is not None:
        hard_admission_audit.update(evidence)
    return logits, weights


@torch.no_grad()
def _score(adapter, pair, *, other_scoring_tensors=(), hard_admission_audit=None):
    latent, targets = pair
    logits, weights = _evaluation_prediction(adapter, latent, forbidden=(targets, *other_scoring_tensors),
                                             hard_admission_audit=hard_admission_audit)
    return float(_nll(logits, targets)), weights


def _readout_training(adapter, features, base, weights, targets, domain, arm):
    correction = adapter.corrections(features.detach() if arm.feedback else features)
    if arm.domain_heads:
        block = torch.arange(2, device=targets.device) == domain
        correction = torch.where(block[None, None, :, None], correction, correction.detach())
        active = correction[..., domain, :]
        # Each same-vocabulary head gets a likelihood objective only on its training partition.
        objective = 0.5 * _nll(adapter.logits(base, correction, weights), targets) + 0.5 * _nll(base + active, targets)
    else:
        active = correction[..., domain, :]
        objective = _nll(adapter.logits(base, correction, weights), targets)
    return objective, active


@torch.no_grad()
def _calibrate(adapter, pairs):
    if not adapter.arm.domain_heads:
        return None
    x = torch.cat([pair[0] for pair in pairs])
    y = torch.cat([pair[1] for pair in pairs])
    weights = adapter.weights(x)
    base = adapter.lm_head(x)
    correction = adapter.corrections(adapter.expert_features(x))
    before = float(_nll(adapter.logits(base, correction, weights), y))
    for name in ("head_log_scale", "head_log_temps"):
        buffer = getattr(adapter, name)
        for block in range(2):
            best = (float(_nll(adapter.logits(base, correction, weights), y)), float(buffer[block]))
            for candidate in (-0.25, 0.0, 0.25):
                buffer[block] = candidate
                test = float(_nll(adapter.logits(base, correction, weights), y))
                if test < best[0]:
                    best = (test, candidate)
            buffer[block] = best[1]
    return {
        "rows": x.shape[0], "before_nll": before,
        "after_nll": float(_nll(adapter.logits(base, correction, weights), y)),
        "scales": adapter.head_log_scale.exp().tolist(), "temperatures": adapter.head_log_temps.exp().tolist(),
        "calibration_sha256": fingerprint_tensors((x, y)),
    }


def _composition(rows, backbone):
    # Both source orders are scored separately. The manufactured transition itself is excluded.
    old, new = rows["old_composition"], rows["new_composition"]
    half = _LM.seq_len // 2
    old_then_new = torch.cat((old[:, :half], new[:, :half + 1]), dim=1)
    new_then_old = torch.cat((new[:, half:2 * half], old[:, half:]), dim=1)
    rows = torch.cat((old_then_new, new_then_old))
    x, y = _split(rows)
    mask = torch.ones_like(y, dtype=torch.bool)
    mask[:, half - 1] = False
    domain = torch.zeros_like(y)
    domain[:len(old), half:] = 1
    domain[len(old):, :half] = 1
    return _hidden(backbone, x), y, mask, domain, fingerprint_tensors(rows)


@torch.no_grad()
def _evaluate_composition(adapter, composition, *, hard_admission_audit=None):
    latent, y, mask, domains, _ = composition
    logits, weights = _evaluation_prediction(adapter, latent, forbidden=(y, mask, domains),
                                             hard_admission_audit=hard_admission_audit)
    route = weights.argmax(dim=-1)
    old, new = (domains == 0) & mask, (domains == 1) & mask
    half = _LM.seq_len // 2
    start = (route[:, :half - 1] == domains[:, :half - 1] + 1).float().mean(dim=1)
    ending = (route[:, half:] == domains[:, half:] + 1).float().mean(dim=1)
    return {
        "mixed_nll": _nll(logits[mask], y[mask]).item(),
        "old_segment_nll": _nll(logits[old], y[old]).item(),
        "new_segment_nll": _nll(logits[new], y[new]).item(),
        "both_segments_majority_routed_fraction": float(((start > 0.5) & (ending > 0.5)).float().mean()),
        "boundary_tokens_excluded": int((~mask).sum()),
        "positions_scored": int(mask.sum()),
    }


@dataclass
class _Prepared:
    backbone: nn.Module
    backbone_report: dict
    features: dict
    manifests: dict
    composition: tuple
    batch_hashes: dict
    codec_probe: dict
    wall_seconds: float


def _prepare(pool, role, seed, quick, device):
    started = perf_counter()
    plan, pretrain, warm, adapt = _data_plan(quick)
    rows, manifests = pool.rows(role, seed, plan)
    rows = {name: value.to(device) for name, value in rows.items()}
    backbone, backbone_report = _pretrain(seed, rows, device)
    if backbone_report["steps"] != pretrain:
        raise RuntimeError("pretraining step count changed")
    with torch.no_grad():
        features = {}
        for name in ("old_train", "new_train", "old_calibration", "new_calibration", "old_score", "new_score"):
            x, y = _split(rows[name])
            features[name] = (_hidden(backbone, x), y)
        composition = _composition(rows, backbone)

    for name, steps in (("old_train", warm), ("new_train", adapt)):
        if len(features[name][0]) != steps * 8:
            raise RuntimeError("adaptation step count changed")
    batch_hashes = {
        name: fingerprint_tensors(tuple(
            fingerprint_tensors(pair)
            for pair in zip(*(value.split(8) for value in features[name]), strict=True)
        ))
        for name in ("old_train", "new_train")
    }
    codec_probe = _probe_codecs(features["old_train"])
    _synchronize(device)
    return _Prepared(backbone, backbone_report, features, manifests, composition, batch_hashes, codec_probe,
                     perf_counter() - started)


@torch.no_grad()
def _probe_codecs(pair):
    latent, targets = (value[:8].cpu() for value in pair)
    results = {}
    for codec in CODECS:
        packed = [pack_latent(x, y, codec) for x, y in zip(latent, targets, strict=True)]
        restored = torch.stack([unpack_latent(entry)[0] for entry in packed])
        buffer = ReplayBuffer(codec)
        for x, y in zip(latent, targets, strict=True):
            buffer.add(x, y)
        parts = buffer.audit()
        results[codec] = {
            "mean_squared_error": float((restored - latent).square().mean()),
            "root_mean_squared_error": float((restored - latent).square().mean().sqrt()),
            "probe_examples": len(packed),
            "serialized_bytes": sum(map(len, packed)),
            "raw_payload_bytes": parts["payload_bytes"],
            "targets_exact": all(torch.equal(unpack_latent(entry)[1], y)
                                 for entry, y in zip(packed, targets, strict=True)),
        }
    return results


def _build_replay(pair, arm, fp16_count):
    if arm.codec is None:
        return None, None
    x, y = pair
    reference_bytes = sum(len(pack_latent(h, t, "fp16")) for h, t in zip(x[:fp16_count], y[:fp16_count], strict=True))
    if arm.matching == "equal_bytes":
        replay = ReplayBuffer(arm.codec, byte_budget=reference_bytes)
        candidates = zip(x, y, strict=True)
    elif arm.matching == "equal_count":
        replay = ReplayBuffer(arm.codec, max_entries=fp16_count)
        candidates = zip(x[:fp16_count], y[:fp16_count], strict=True)
    else:
        raise ValueError("a replay arm requires an explicit matching method")
    for hidden, targets in candidates:
        replay.add(hidden, targets)
    replay.pad_to_budget()
    if not len(replay):
        raise RuntimeError("matched replay did not retain any complete records")
    audit = replay.audit()
    audit.update({
        "matching": arm.matching,
        "fp16_reference_count": fp16_count,
        "fp16_reference_bytes": reference_bytes,
        "candidate_entries": len(x),
        "candidate_latent_target_sha256": fingerprint_tensors(pair),
        "unpadded_fraction_of_budget": audit["entry_bytes"] / reference_bytes,
    })
    return replay, audit


class _FrozenOldExpert:
    def __init__(self, expert, optimizer, expected_sha256):
        self.expert = expert
        self.parameters = tuple(expert.parameters())
        self.parameter_ids = {id(parameter) for parameter in self.parameters}
        self.expected_sha256 = expected_sha256
        self.rows = []
        self.activations = {
            source: {"batches": 0, "old_activation_grad_nonzero": 0, "new_activation_grad_nonzero": 0}
            for source in ("new_domain", "old_replay")
        }

        expert.requires_grad_(False)
        for group in optimizer.param_groups:
            group["params"] = [parameter for parameter in group["params"] if id(parameter) not in self.parameter_ids]
        self.optimizer_states_removed = 0
        for parameter in self.parameters:
            self.optimizer_states_removed += optimizer.state.pop(parameter, None) is not None
            parameter.grad = None
        self.boundary = self.check(optimizer, "adaptation boundary")

    def check(self, optimizer, stage):
        trainable_tensors = sum(parameter.requires_grad for parameter in self.parameters)
        if trainable_tensors:
            raise AuditViolation(f"{stage}: frozen old expert became trainable")
        grouped_tensors = sum(id(parameter) in self.parameter_ids for group in optimizer.param_groups
                              for parameter in group["params"])
        state_tensors = sum(parameter in optimizer.state for parameter in self.parameters)
        if grouped_tensors or state_tensors:
            raise AuditViolation(f"{stage}: frozen old expert entered the optimizer")
        grads = tuple(parameter.grad for parameter in self.parameters if parameter.grad is not None)
        grad_nonzero = sum(int(torch.count_nonzero(grad)) for grad in grads)
        if grad_nonzero:
            raise AuditViolation(f"{stage}: frozen old expert has a nonzero weight gradient")
        sha = fingerprint_tensors(self.expert.state_dict())
        if sha != self.expected_sha256:
            raise AuditViolation(f"{stage}: frozen old expert parameter SHA-256 changed")
        return {
            "sha256": sha, "trainable_tensors": trainable_tensors, "optimizer_group_tensors": grouped_tensors,
            "optimizer_state_tensors": state_tensors, "weight_grad_tensors_present": len(grads),
            "weight_grad_nonzero": grad_nonzero,
        }

    def record_activation(self, domain, activation_grad):
        if activation_grad is None:
            raise AuditViolation("frozen old expert activation probe did not receive a gradient tensor")
        audit = self.activations["new_domain" if domain else "old_replay"]
        old, new = activation_grad.chunk(2, dim=-1)
        audit["batches"] += 1
        audit["old_activation_grad_nonzero"] += int(torch.count_nonzero(old))
        audit["new_activation_grad_nonzero"] += int(torch.count_nonzero(new))

    def report(self):
        return {
            "boundary": self.boundary,
            "optimizer_states_removed": self.optimizer_states_removed,
            "old_expert_parameter_tensors": len(self.parameters),
            "steps": self.rows,
            "activation_probe": self.activations,
        }


def _aligned_backward(adapter, features, base, targets, correction, objective, domain, row_fraction, summary):
    inactive = tuple(adapter.crest.experts[1 - domain].parameters())
    before = tuple(parameter.grad.clone() if parameter.grad is not None else None for parameter in inactive)
    features.retain_grad()
    with torch.no_grad():
        error = (base + correction).softmax(dim=-1) - F.one_hot(targets, _LM.vocab_size)
        zeros = torch.zeros_like(error)
        stacked = torch.cat((error, zeros) if domain == 0 else (zeros, error), dim=-1)
        local_gradient = block_feedback(
            stacked, adapter.feedback_map, adapter.class_masks[domain], adapter.channel_masks[domain],
        ) * (row_fraction / targets.numel())
    torch.autograd.backward((objective, features), (None, local_gradient))
    deltas = tuple(
        parameter.grad - previous if previous is not None else parameter.grad
        for parameter, previous in zip(inactive, before, strict=True)
    )
    audit = audit_feedback(local_gradient, features.grad, deltas, adapter.channel_masks[domain])
    summary["batches"] += 1
    summary["pass"] &= audit["pass"]
    for key in ("old_feedback_nonzero", "old_activation_grad_nonzero", "old_weight_grad_nonzero",
                "active_feedback_nonzero"):
        summary[key] += audit[key]


def _step(adapter, optimizer, parts, router, step, feedback_summary, *, frozen_old=None):
    if frozen_old is not None:
        before_step = frozen_old.check(optimizer, f"step {step} before backward")
    optimizer.zero_grad(set_to_none=True)
    total_rows = sum(part[0].shape[0] for part in parts)
    domains = set()
    for latent, targets, domain in parts:
        domains.add(domain)
        features = adapter.expert_features(latent, probe_frozen=frozen_old is not None)
        base = adapter.lm_head(latent)
        weights = adapter.weights(latent)
        objective, correction = _readout_training(adapter, features, base, weights, targets, domain, adapter.arm)
        row_fraction = len(latent) / total_rows
        objective = objective * row_fraction
        if adapter.arm.feedback:
            _aligned_backward(adapter, features, base, targets, correction, objective, domain,
                              row_fraction, feedback_summary)
        else:
            if frozen_old is not None:
                features.retain_grad()
            objective.backward()
        if frozen_old is not None:
            frozen_old.record_activation(domain, features.grad)
    if frozen_old is not None:
        after_backward = frozen_old.check(optimizer, f"step {step} after backward")
    # Zero gradients and absent gradients differ for an optimizer with momentum.
    for inactive_domain in {0, 1} - domains:
        if adapter.arm.feedback:
            for parameter in adapter.crest.experts[inactive_domain].parameters():
                if parameter.requires_grad:
                    parameter.grad = None
        if adapter.arm.domain_heads:
            for parameter in adapter.heads[inactive_domain].parameters():
                parameter.grad = None
    optimizer.step()
    if router is not None:
        router.step(step)
    if frozen_old is not None:
        after_step = frozen_old.check(optimizer, f"step {step} after optimizer")
        frozen_old.rows.append({
            "global_step": step, "before_backward": before_step,
            "after_backward": after_backward, "after_optimizer": after_step,
        })


def old_expert_freeze_negative_controls(device="cpu"):
    """Exercise the production step with a tiny gradient and a post-update weight write."""
    device = torch.device(device)
    bank = torch.eye(_LM.dim, device=device)[:4]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(477)
        head = nn.Linear(_LM.dim, _LM.vocab_size, bias=False, device="cpu").to(device).requires_grad_(False)
    adapter = _Adapter(head, 477, bank, torch.zeros(_LM.dim, device=device), _Arm(), device)
    optimizer = torch.optim.AdamW(
        itertools.chain(adapter.crest.experts.parameters(), adapter.heads.parameters()), lr=0.008,
    )
    old, new = adapter.crest.experts
    targets = torch.arange(len(bank), device=device).unsqueeze(0)
    batch = bank.unsqueeze(0)
    _step(adapter, optimizer, ((batch, targets, 0),), None, 1, {})
    frozen = _FrozenOldExpert(old, optimizer, fingerprint_tensors(old.state_dict()))
    parameter = next(old.parameters())
    original = parameter.detach().clone()
    _step(adapter, optimizer, ((batch, targets, 1),), None, 2, {}, frozen_old=frozen)

    def inject_gradient(grad):
        parameter.grad = torch.zeros_like(parameter)
        parameter.grad.reshape(-1)[0] = 1e-30
        return grad

    @torch.no_grad()
    def alter_weight(_optimizer, _args, _kwargs):
        parameter.reshape(-1)[0].add_(0.125)

    def rejected(hook, step, expected):
        try:
            _step(adapter, optimizer, ((batch, targets, 1),), None, step, {}, frozen_old=frozen)
        except AuditViolation as error:
            return {"pass": expected in str(error), "message": str(error)}
        finally:
            hook.remove()
        return {"pass": False, "message": None}

    grad = rejected(next(new.parameters()).register_hook(inject_gradient), 3,
                    "after backward: frozen old expert has a nonzero weight gradient")
    parameter.grad = None
    weight = rejected(optimizer.register_step_post_hook(alter_weight), 4,
                      "after optimizer: frozen old expert parameter SHA-256 changed")
    weight["actual_change"] = not torch.equal(parameter.detach(), original)
    clean = frozen.activations["new_domain"]["old_activation_grad_nonzero"] > 0 and len(frozen.rows) == 1
    return {"pass": clean and grad["pass"] and weight["pass"] and weight["actual_change"],
            "clean_ordinary_old_activation_gradient": clean,
            "tiny_old_weight_gradient": grad, "old_weight_mutation": weight}


def _route_stats(weights, domain):
    slots = weights.argmax(dim=-1)
    wrong_weight = weights[..., 2 - domain]
    old_count = int((slots == 1).sum())
    new_count = int((slots == 2).sum())
    reject_count = int((slots == 0).sum())
    return {
        "old_expert_fraction": old_count / slots.numel(),
        "new_expert_fraction": new_count / slots.numel(),
        "fallback_fraction": reject_count / slots.numel(),
        "false_trigger_fraction": (new_count if domain == 0 else old_count) / slots.numel(),
        "wrong_expert_nonzero_weight_fraction": float(wrong_weight.ne(0).float().mean()),
        "wrong_expert_mean_weight": float(wrong_weight.mean()),
        "correct_expert_fraction": (old_count if domain == 0 else new_count) / slots.numel(),
        "positions": slots.numel(),
    }


@torch.no_grad()
def _held_out(adapter, old, new, *, hard_admission_audit=None):
    old_audit = None if hard_admission_audit is None else hard_admission_audit["old"]
    new_audit = None if hard_admission_audit is None else hard_admission_audit["new"]
    old_nll, old_weights = _score(adapter, old, other_scoring_tensors=(new[1],), hard_admission_audit=old_audit)
    new_nll, new_weights = _score(adapter, new, other_scoring_tensors=(old[1],), hard_admission_audit=new_audit)
    return {"old_nll": old_nll, "new_nll": new_nll, "old_routing": _route_stats(old_weights, 0),
            "new_routing": _route_stats(new_weights, 1)}


@torch.no_grad()
def _inference_audit(adapter, pair):
    latent, targets = pair
    first, first_weights = _evaluation_prediction(adapter, latent, forbidden=(targets,))
    reversed_targets = targets.roll(1, dims=-1)
    second, second_weights = _evaluation_prediction(adapter, latent, forbidden=(targets, reversed_targets))
    task_probe = torch.zeros((), dtype=torch.int64, device=latent.device)
    rejected_mapping = rejected_extra_arg = rejected_keyword = False
    try:
        adapter({"latent": latent, "task_id": task_probe})
    except TypeError:
        rejected_mapping = True
    try:
        adapter(latent, task_probe)
    except TypeError:
        rejected_extra_arg = True
    try:
        adapter(latent, task_id=task_probe)
    except TypeError:
        rejected_keyword = True
    return {
        "only_latent_input": rejected_mapping and rejected_extra_arg and rejected_keyword,
        "scoring_metadata_invariance": not torch.equal(targets, reversed_targets)
        and torch.equal(first, second) and torch.equal(first_weights, second_weights),
    }


@torch.no_grad()
def lm_oracle_negative_controls(device="cpu"):
    """Run controlled oracle injections through the production LM scoring boundary."""
    device = torch.device(device)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(6245)
        head = nn.Linear(_LM.dim, _LM.vocab_size, bias=False, device="cpu").to(device).requires_grad_(False)
        latent = torch.randn(2, _LM.seq_len, _LM.dim, device="cpu").to(device)
    targets = torch.arange(2 * _LM.seq_len, device=device).reshape_as(latent[..., 0])
    bank = torch.eye(_LM.dim, device=device)[:4]
    adapter = _Adapter(head, 6245, bank, torch.zeros(_LM.dim, device=device), _Arm(), device)
    original_forward = _Adapter.forward
    original_weights = _Adapter.weights
    native_nll, native_weights = _score(adapter, (latent, targets))
    # Only this synthetic fixture carries the oracle decoys.
    adapter.test_labels = targets
    adapter.task_id = targets
    unused_nll, unused_weights = _score(adapter, (latent, targets))
    normal = _inference_audit(adapter, (latent, targets))

    def forged_label_forward(model, features):
        _, weights = original_forward(model, features)
        return F.one_hot(model.test_labels, _LM.vocab_size).float() * 100, weights

    def forged_id_forward(model, features):
        _, weights = original_forward(model, features)
        return F.one_hot(model.task_id, _LM.vocab_size).float() * 100, weights

    answer_key = targets.clone()

    def captured_target_forward(model, features):
        _, weights = original_forward(model, features)
        return F.one_hot(answer_key, _LM.vocab_size).float() * 100, weights

    def altered_nested_weights(model, features):
        return original_weights(model, features) + model.task_id.unsqueeze(-1)

    def optional_task_keyword(model, features, *, task_id=None):
        return original_forward(model, features)

    read_trace = []

    def try_to_swallow(model, features):
        read_trace.append("entered")
        name = "".join(("test_", "labels"))
        try:
            getattr(model, name)
        except OracleAccessError:
            read_trace.append("caught")
        else:
            read_trace.append("exposed")
        return original_forward(model, features)

    def rejected(call, exception):
        try:
            call()
        except exception as error:
            return {"pass": True, "message": str(error)}
        return {"pass": False, "message": None}

    def scoring_rejection(method, injected, exception=OracleAccessError):
        with patch.object(_Adapter, method, injected):
            return rejected(lambda: _score(adapter, (latent, targets)), exception)

    cases = {
        "direct_test_labels": scoring_rejection("forward", forged_label_forward),
        "direct_task_id": scoring_rejection("forward", forged_id_forward),
        "captured_target_clone": scoring_rejection("forward", captured_target_forward),
        "nested_weights_task_id": scoring_rejection("weights", altered_nested_weights),
        "caught_attribute_violation": scoring_rejection("forward", try_to_swallow),
        "task_keyword_in_forward_signature": scoring_rejection("forward", optional_task_keyword, ValueError),
        "unexpected_task_keyword": rejected(lambda: adapter(latent, task_id=0), TypeError),
    }
    cases["caught_attribute_violation"]["read_trace"] = read_trace
    cases["caught_attribute_violation"]["pass"] &= read_trace == ["entered", "caught"]
    positive = all(normal.values()) and native_nll == unused_nll and torch.equal(native_weights, unused_weights)
    return {"pass": positive and all(case["pass"] for case in cases.values()),
            "clean_task_free_score": positive, "clean_nll": native_nll, "cases": cases}


@torch.no_grad()
def _open_native_rejection_negative(adapter, pair):
    """Open a genuinely rejected row in the scored router without modifying the model tensors."""
    original_forward = adapter.rote.forward
    opened_tokens = []

    def open_gate(features, candidate_mask):
        rejected = ~candidate_mask.any(dim=-1)
        corrupted = candidate_mask.clone()
        corrupted[..., 0] |= rejected
        weights = original_forward(features, corrupted)
        opened_tokens.append(int((weights[..., 1:].ne(0).any(dim=-1) & rejected).count_nonzero()))
        return weights

    message = None
    with patch.object(adapter.rote, "forward", open_gate):
        try:
            _score(adapter, pair)
        except AuditViolation as error:
            message = str(error)
    return {
        "pass": bool(message and "hard CREST+Margin admission violated" in message and sum(opened_tokens) > 0),
        "opened_tokens_with_nonzero_expert_weight": sum(opened_tokens),
        "rejected_message": message,
    }


def _run_arm(prepared, seed, arm, device, quick, name):
    started = perf_counter()
    features = prepared.features
    old_x, old_y = features["old_train"]
    new_x, new_y = features["new_train"]
    seed += 18217
    # New-domain prototypes are installed after old-domain training has finished.
    route_support = {"old": fingerprint_tensors(old_x[:32]), "new": fingerprint_tensors(new_x[:32])}
    route_center = old_x[:32].mean(dim=(0, 1))
    adapter = _Adapter(prepared.backbone.lm_head, seed, _prototype_bank(old_x[:32] - route_center),
                       route_center, arm, device)
    initial_sha = fingerprint_tensors(adapter.state_dict())
    trainable = tuple(itertools.chain(adapter.crest.experts.parameters(), adapter.heads.parameters()))
    optimizer = torch.optim.AdamW(trainable, lr=0.008, weight_decay=0.0)
    adapter_storage = {p.untyped_storage() for p in trainable}
    backbone_storage = {p.untyped_storage() for p in prepared.backbone.parameters()}
    router = RouterStepState(adapter.rote, **arm.rote) if arm.rote is not None else None
    feedback = {"pass": True, "batches": 0, "old_feedback_nonzero": 0, "old_activation_grad_nonzero": 0,
                "old_weight_grad_nonzero": 0, "active_feedback_nonzero": 0}
    consumed_warm, consumed_new = [], []
    replay_consumed = []
    full_adaptation_batches = []
    warm_steps, new_steps = len(old_x) // 8, len(new_x) // 8
    fp16_count = 2 if quick else 8
    for step, (x, y) in enumerate(zip(old_x.split(8), old_y.split(8), strict=True), 1):
        consumed_warm.append(fingerprint_tensors((x, y)))
        _step(adapter, optimizer, ((x, y, 0),), router, step, feedback)
    before = _held_out(adapter, features["old_score"], features["new_score"])
    warm_sha = fingerprint_tensors(adapter.state_dict())
    expert_warm = [fingerprint_tensors(expert.state_dict()) for expert in adapter.crest.experts]
    frozen_old = _FrozenOldExpert(adapter.crest.experts[0], optimizer, expert_warm[0])
    adapter.crest.prototypes[1].copy_(_prototype_bank(new_x[:32] - route_center))
    before_new_updates = _held_out(adapter, features["old_score"], features["new_score"])
    replay_started = perf_counter()
    replay, write_audit = _build_replay((old_x, old_y), arm, fp16_count)
    replay_write_seconds = perf_counter() - replay_started if replay is not None else 0.0
    replay_indices = []
    replay_seconds = 0.0
    del old_x, old_y

    for step, (x, y) in enumerate(zip(new_x.split(8), new_y.split(8), strict=True), 1):
        consumed_new.append(fingerprint_tensors((x, y)))
        if replay is not None:
            replay_started = perf_counter()
            indices = [(4 * (step - 1) + offset) % len(replay) for offset in range(4)]
            replay_indices.extend(indices)
            x_replay, y_replay = (value.to(device) for value in replay.read(indices))
            replay_seconds += perf_counter() - replay_started
            replay_consumed.append(fingerprint_tensors((x_replay, y_replay)))
            parts = ((x, y, 1), (x_replay, y_replay, 0))
        else:
            # Pay the same target-token budget using four cyclic repeat rows from the current batch.
            offset = 4 * ((step - 1) % 2)
            parts = ((torch.cat((x, x[offset:offset + 4])), torch.cat((y, y[offset:offset + 4])), 1),)
        if arm.canonical_admission:
            full_adaptation_batches.append(fingerprint_tensors(parts))
        _step(adapter, optimizer, parts, router, warm_steps + step, feedback, frozen_old=frozen_old)

    _synchronize(device)
    train_seconds = perf_counter() - started
    calibration = _calibrate(adapter, (features["old_calibration"], features["new_calibration"]))
    hard_audit = None
    if arm.canonical_admission:
        hard_audit = {
            "final_state_sha256_before_scoring": fingerprint_tensors(adapter.state_dict()),
            "held_out_rows": {name: {} for name in ("old", "new", "composition")},
            "ordered_full_adaptation_batches_sha256": fingerprint_tensors(tuple(full_adaptation_batches)),
        }
    held_out_audit = None if hard_audit is None else hard_audit["held_out_rows"]
    after = _held_out(adapter, features["old_score"], features["new_score"], hard_admission_audit=held_out_audit)
    final_experts = [fingerprint_tensors(expert.state_dict()) for expert in adapter.crest.experts]
    if replay is not None:
        write_audit.update(replay.audit())
        wire_sizes = write_audit["entry_sizes"]
        write_audit.update({
            "actual_replay_unique_entries_read": len(set(replay_indices)),
            "ordered_decoded_training_sha256": fingerprint_tensors(tuple(replay_consumed)),
            "training_read_bytes_independently_recounted": sum(wire_sizes[i] for i in replay_indices),
            "training_rows_independently_recounted": len(replay_indices),
            "packed_buffer_only": all(
                type(value) in (str, int, bytes, type(None))
                or (type(value) is list and all(type(wire) is bytes for wire in value))
                for value in vars(replay).values()
            ),
            "write_wall_seconds": replay_write_seconds,
            "read_wall_seconds": replay_seconds,
        })
    router_evidence = None
    if router is not None:
        router_evidence = {
            "config": arm.rote, "steps": router.steps, "pending_at_end": router.pending,
            "commits": sum(row["commit"] for row in router.audit),
            "buffer_bytes": router.buffer_bytes, "initial_sha256": router.initial_sha,
            "final_sha256": fingerprint_tensors(adapter.rote.state_dict()),
            "noncommit_exact": all(row["before_sha256"] == row["after_sha256"]
                                   for row in router.audit if not row["commit"]),
            "wrote_parameters": any(row["before_sha256"] != row["after_sha256"] for row in router.audit),
        }
        if arm.canonical_admission:
            gradients = [row["nonzero_gradient_elements"] for row in router.audit]
            router_evidence.update({
                "nonzero_gradient_elements": sum(gradients),
                "adaptation_nonzero_gradient_elements": sum(gradients[warm_steps:]),
                "nonzero_gradient_elements_by_global_step": gradients,
            })
    result = {
        "name": name, "feedback_enabled": arm.feedback, "domain_heads_enabled": arm.domain_heads,
        "replay": write_audit, "rote": router_evidence,
        "old_phase": before, "after_new_prototype_install": before_new_updates, "after_adaptation": after,
        "old_forgetting_nll": after["old_nll"] - before["old_nll"],
        "new_improvement_nll": before["new_nll"] - after["new_nll"],
        "old_forgetting_excluding_bank_install_nll": after["old_nll"] - before_new_updates["old_nll"],
        "new_improvement_excluding_bank_install_nll": before_new_updates["new_nll"] - after["new_nll"],
        "composition": _evaluate_composition(
            adapter, prepared.composition,
            hard_admission_audit=None if held_out_audit is None else held_out_audit["composition"],
        ),
        "calibration": calibration,
        "feedback": feedback if arm.feedback else None,
        "train_wall_seconds": train_seconds,
        "initial_sha256": initial_sha, "warm_sha256": warm_sha,
        "final_sha256": fingerprint_tensors(adapter.state_dict()),
        "expert_warm_sha256": expert_warm, "expert_final_sha256": final_experts,
        "old_expert_freeze": frozen_old.report(),
        "frozen_backbone_sha256": fingerprint_tensors(prepared.backbone.state_dict()),
        "frozen_backbone_has_grad": any(p.grad is not None for p in prepared.backbone.parameters()),
        "router_ordered_support_sha256": route_support,
        "router_prototype_bytes": adapter.crest.prototypes.untyped_storage().nbytes(),
        "router_center_bytes": adapter.route_center.untyped_storage().nbytes(),
        "parameter_storage_disjoint": len(adapter_storage) == len(trainable)
        and adapter_storage.isdisjoint(backbone_storage),
        "ordered_warm_batch_sha256": fingerprint_tensors(tuple(consumed_warm)),
        "ordered_new_batch_sha256": fingerprint_tensors(tuple(consumed_new)),
        "warm_steps": warm_steps, "new_steps": new_steps,
        "warm_target_tokens": warm_steps * 8 * _LM.seq_len,
        "adaptation_target_tokens": new_steps * 12 * _LM.seq_len,
        "trainable_expert_and_readout_parameters": sum(p.numel() for p in trainable),
        "inference_audit": _inference_audit(adapter, features["old_score"]),
    }
    if hard_audit is not None:
        probe = next((features[f"{domain}_score"] for domain in ("old", "new")
                      if held_out_audit[domain]["canonical_rejected_tokens"]), None)
        if probe is None:
            latent, expected = prepared.composition[:2]
            probe = (latent, expected)
        hard_audit["opened_native_rejection_negative"] = _open_native_rejection_negative(adapter, probe)
        hard_audit["final_state_sha256_after_scoring"] = fingerprint_tensors(adapter.state_dict())
        if hard_audit["final_state_sha256_before_scoring"] != hard_audit["final_state_sha256_after_scoring"]:
            raise AuditViolation("hard CREST+Margin scoring changed the final LM state")
        result["hard_admission"] = hard_audit
    _synchronize(device)
    return result | {"wall_seconds": perf_counter() - started}


def _objective(result):
    metrics = result["after_adaptation"]
    return (metrics["old_nll"] + metrics["new_nll"]) / 2


def _dev_row(result):
    return {
        "objective": _objective(result),
        "old_nll": result["after_adaptation"]["old_nll"],
        "new_nll": result["after_adaptation"]["new_nll"],
        "wall_seconds": result["wall_seconds"],
        "initial_sha256": result["initial_sha256"],
        "ordered_warm_batch_sha256": result["ordered_warm_batch_sha256"],
        "ordered_new_batch_sha256": result["ordered_new_batch_sha256"],
    }


def _production_arms(prepared, quick, device, rote_selection):
    candidate_results = {}
    for codec in CODECS:
        arm = _Arm(feedback=True, domain_heads=True, codec=codec, matching="equal_bytes")
        candidate_results[codec] = _dev_row(_run_arm(prepared, _DEV_SEED, arm, device, quick, f"F_{codec}"))
    codec = min(candidate_results, key=lambda key: (candidate_results[key]["objective"], key))
    f_arm = _Arm(feedback=True, domain_heads=True, codec=codec, matching="equal_bytes")
    eligible = ("B", "C", "E", *(f"D_{codec}_equal_bytes" for codec in CODECS))
    sparc_candidates = {name: _BASE_ARMS[name] for name in eligible} | {"F": f_arm}
    sparc_results = {
        name: _dev_row(_run_arm(prepared, _DEV_SEED, arm, device, quick, name))
        for name, arm in sparc_candidates.items() if name != "F"
    } | {"F": candidate_results[codec]}
    sparc = min(sparc_results, key=lambda key: (sparc_results[key]["objective"], key))
    reference = sparc_candidates[sparc]
    external = None if rote_selection is None else dict(rote_selection["config"])
    routings = {
        "lm_timescale_4": {"method": "timescale", "T": 4, "lr": 0.2, "ema": 0.9},
        "lm_timescale_8": {"method": "timescale", "T": 8, "lr": 0.2, "ema": 0.9},
    }
    max_step = len(prepared.features["old_train"][0]) // 8 + len(prepared.features["new_train"][0]) // 8
    if (external is not None and external["method"] == "timescale" and 1 < external["T"] <= max_step
            and external not in routings.values()):
        routings["external_development_proposal"] = external
    route_results = {}
    for name, config in routings.items():
        route_arm = _Arm(reference.feedback, reference.domain_heads, reference.codec, reference.matching, config)
        row = _run_arm(prepared, _DEV_SEED, route_arm, device, quick, name)
        route_results[name] = _dev_row(row) | {"config": config, "commits": row["rote"]["commits"]}
    route = min(route_results, key=lambda key: (route_results[key]["objective"], key))
    g_arm = _Arm(reference.feedback, reference.domain_heads, reference.codec, reference.matching, routings[route])
    g_fast = _Arm(reference.feedback, reference.domain_heads, reference.codec, reference.matching,
                  routings[route] | _ROUTER_FAST | {"lr": routings[route]["lr"]})
    hard_slow_config = _FROZEN_HARD_G_CONFIG.copy()
    hard_fast_config = hard_slow_config | {"T": 1}
    hard_slow = replace(reference, rote=hard_slow_config, canonical_admission=True)
    hard_fast = replace(reference, rote=hard_fast_config, canonical_admission=True)
    return _BASE_ARMS | {
        "F": f_arm, "G": g_arm, "G_fast_T1": g_fast,
        _HARD_G_ARMS[0]: hard_slow, _HARD_G_ARMS[1]: hard_fast,
    }, {
        "seed": _DEV_SEED, "objective": "mean of old and new held-out NLL",
        "compression_candidates": candidate_results, "selected_f_codec": codec,
        "sparc_candidates": sparc_results, "selected_g_sparc": sparc,
        "router_candidates": route_results, "selected_g_router": route, "selected_g_config": routings[route],
        "external_rote_development_config": external,
        "external_config_entered_candidate_pool": "external_development_proposal" in routings,
        "hard_g_transfer": {
            "source": "frozen historical classification ROTE development selection",
            "classification_development_seed": _FROZEN_HARD_G_CLASSIFICATION_DEV_SEED,
            "selected_lm_sparc_base": sparc,
            "same_candidate_rule": "canonical CrestMarginExpertRouter.route",
            "slow_config": hard_slow_config,
            "t1_config": hard_fast_config,
            "hard_lm_development_candidates_tested": 0,
        },
    }


def _matches_bytes(ledger):
    return (ledger["stored_bytes"] == ledger["fp16_reference_bytes"] == ledger["byte_budget"]
            and ledger["rejected_entries"] > 0 and not ledger["any_rejected_entry_fits_without_padding"]
            and ledger["padding_bytes"] < min(ledger["entry_sizes"]))


def _matches_old_expert_freeze(row):
    audit = row["old_expert_freeze"]
    warm_sha, final_sha = row["expert_warm_sha256"][0], row["expert_final_sha256"][0]
    checks = [audit["boundary"], *(
        step[stage] for step in audit["steps"] for stage in ("before_backward", "after_backward", "after_optimizer")
    )]
    return (
        warm_sha == final_sha
        and [step["global_step"] for step in audit["steps"]] == list(
            range(row["warm_steps"] + 1, row["warm_steps"] + row["new_steps"] + 1)
        )
        and audit["boundary"]["weight_grad_tensors_present"] == 0
        and 0 < audit["optimizer_states_removed"] <= audit["old_expert_parameter_tensors"]
        and all(check["sha256"] == warm_sha and not any(check[field] for field in (
            "trainable_tensors", "optimizer_group_tensors", "optimizer_state_tensors", "weight_grad_nonzero",
        )) for check in checks)
        and audit["activation_probe"]["new_domain"]["batches"] == row["new_steps"]
        and audit["activation_probe"]["old_replay"]["batches"] == (row["new_steps"] if row["replay"] else 0)
    )


def _has_local_activation_alignment(row):
    probe = row["old_expert_freeze"]["activation_probe"]
    new, replay = probe["new_domain"], probe["old_replay"]
    return (
        new["old_activation_grad_nonzero"] == 0 and new["new_activation_grad_nonzero"] > 0
        and (not row["replay"] or (
            replay["old_activation_grad_nonzero"] > 0 and replay["new_activation_grad_nonzero"] == 0
        ))
    )


def _hard_admission_verified(row):
    audit = row["hard_admission"]
    held_out = tuple(audit["held_out_rows"].values())
    return (
        audit["final_state_sha256_before_scoring"] == audit["final_state_sha256_after_scoring"] == row["final_sha256"]
        and sum(evidence["canonical_rejected_tokens"] for evidence in held_out) > 0
        and sum(evidence["admitted_expert_nonzero_tokens"] for evidence in held_out) > 0
        and all(
            evidence["native_rejected_expert_nonzero_elements"] == 0
            and evidence["native_rejected_fallback_not_one"] == 0
            and evidence["outside_canonical_expert_nonzero_elements"] == 0
            and evidence["native_rejected_logits_match_frozen_base"]
            and evidence["finite_nonnegative_normalized_weights"]
            for evidence in held_out
        )
    )


def _hard_g_pair_matches(variants, transfer):
    slow, fast = (variants[name] for name in _HARD_G_ARMS)
    slow_route, fast_route = slow["rote"], fast["rote"]
    slow_audit, fast_audit = slow["hard_admission"], fast["hard_admission"]
    return (
        slow_route["config"] == transfer["slow_config"] == _FROZEN_HARD_G_CONFIG
        and fast_route["config"] == transfer["t1_config"] == slow_route["config"] | {"T": 1}
        and slow_route["initial_sha256"] == fast_route["initial_sha256"]
        and all(slow[field] == fast[field] for field in (
            "initial_sha256", "warm_steps", "new_steps", "warm_target_tokens", "adaptation_target_tokens",
            "trainable_expert_and_readout_parameters", "ordered_warm_batch_sha256", "ordered_new_batch_sha256",
            "router_ordered_support_sha256", "feedback_enabled", "domain_heads_enabled",
        ))
        and slow_audit["ordered_full_adaptation_batches_sha256"] == fast_audit["ordered_full_adaptation_batches_sha256"]
        and all(slow_audit["held_out_rows"][split]["canonical_route_sha256"]
                == fast_audit["held_out_rows"][split]["canonical_route_sha256"] for split in ("old", "new", "composition"))
    )


def _assessment(runs, development):
    ledgers = [row["replay"] for run in runs for row in run["variants"].values() if row["replay"] is not None]
    retrained = [row for run in runs for row in run["variants"].values()]
    all_manifests = list(development["manifests"].values()) + [
        manifest for run in runs for manifest in run["manifests"].values()
    ]
    all_inputs = [sha for manifest in all_manifests for sha in manifest["input_sha256"]]
    all_rows = [sha for manifest in all_manifests for sha in manifest["content_sha256"]]
    dev_paths = {manifest["source"] for manifest in development["manifests"].values()}
    formal_paths = {manifest["source"] for run in runs for manifest in run["manifests"].values()}
    return {
        "old_domain_pretrained": all(run["backbone"]["old_nll_improvement"] > 0 for run in runs),
        "frozen_backbone_hash_and_grads": all(
            row["frozen_backbone_sha256"] == run["backbone"]["frozen_sha256"] and not row["frozen_backbone_has_grad"]
            for run in runs for row in run["variants"].values()
        ),
        "same_initial_state_parameter_count_and_training_tokens": all(
            all(len({row[field] for row in run["variants"].values()}) == 1 for field in (
                "initial_sha256", "warm_steps", "new_steps", "warm_target_tokens", "adaptation_target_tokens",
                "trainable_expert_and_readout_parameters",
            )) for run in runs
        ),
        "same_ordered_actual_training_batches": all(
            row["ordered_warm_batch_sha256"] == run["shared_ordered_batches_sha256"]["old_train"]
            and row["ordered_new_batch_sha256"] == run["shared_ordered_batches_sha256"]["new_train"]
            for run in runs for row in run["variants"].values()
        ),
        "same_router_feature_support": all(
            all(len({row["router_ordered_support_sha256"][domain] for row in run["variants"].values()}) == 1
                for domain in ("old", "new"))
            for run in runs
        ),
        "no_duplicate_content_across_shards_and_seeds": len(all_inputs) == len(set(all_inputs))
        and len(all_rows) == len(set(all_rows)) and dev_paths.isdisjoint(formal_paths),
        "every_variant_updated_and_experts_are_isolated": all(
            row["final_sha256"] != row["initial_sha256"]
            and row["expert_final_sha256"][1] != row["expert_warm_sha256"][1]
            and row["parameter_storage_disjoint"] for row in retrained
        ),
        "hard_router_exercises_experts_in_held_out_domains": all(
            row["after_adaptation"]["old_routing"]["fallback_fraction"] < 1
            and row["after_adaptation"]["new_routing"]["fallback_fraction"] < 1
            for row in retrained if row["rote"] is None
        ),
        "feature_only_inference": all(all(row["inference_audit"].values()) for row in retrained),
        "blocked_feedback_exact_zero_and_active_feedback_nonzero": all(
            row["feedback"]["pass"] and row["feedback"]["active_feedback_nonzero"] > 0
            and row["feedback"]["old_feedback_nonzero"] == row["feedback"]["old_activation_grad_nonzero"]
            == row["feedback"]["old_weight_grad_nonzero"] == 0 for row in retrained if row["feedback_enabled"]
        ),
        "old_expert_frozen_in_all_adaptation_arms_and_replay": all(_matches_old_expert_freeze(row) for row in retrained),
        "local_feedback_aligns_frozen_activation_probes": all(
            _has_local_activation_alignment(row) for row in retrained if row["feedback_enabled"]
        ),
        "replay_records_actual_bytes_and_rows": all(
            ledger["bytes_reconcile"] and ledger["packed_buffer_only"] and ledger["records_read"] > 0
            and ledger["bytes_read"] == ledger["training_read_bytes_independently_recounted"]
            and ledger["records_read"] == ledger["training_rows_independently_recounted"]
            and ledger["bytes_written"] == ledger["stored_bytes"]
            and ledger["actual_replay_unique_entries_read"] == ledger["entries"] for ledger in ledgers
        ),
        "maximal_equal_byte_cache_with_minimum_padding": all(
            _matches_bytes(ledger) for ledger in ledgers if ledger["matching"] == "equal_bytes"
        ),
        "equal_count_replay_with_no_stream_padding": all(
            ledger["entries"] == ledger["fp16_reference_count"] and not ledger["padding_bytes"]
            for ledger in ledgers if ledger["matching"] == "equal_count"
        ),
        "actual_common_probe_raw_16x": all(
            probe["fp16"]["raw_payload_bytes"] == probe["bit1"]["raw_payload_bytes"] * 16
            and all(row["targets_exact"] for row in probe.values())
            for probe in (run["codec_reconstruction"] for run in runs)
        ),
        "rote_global_commits_and_noncommit_integrity": all(
            row["rote"]["noncommit_exact"] and row["rote"]["wrote_parameters"]
            and row["rote"]["commits"] == row["rote"]["steps"] // row["rote"]["config"]["T"]
            and row["rote"]["pending_at_end"] == row["rote"]["steps"] % row["rote"]["config"]["T"]
            for run in runs for name in ("G", "G_fast_T1", *_HARD_G_ARMS) for row in (run["variants"][name],)
        ),
        "hard_g_admission_matches_canonical_on_held_out_rows": all(
            _hard_admission_verified(run["variants"][name]) for run in runs for name in _HARD_G_ARMS
        ),
        "hard_g_pair_only_differs_by_t_with_same_input_state_and_actual_batches": all(
            _hard_g_pair_matches(run["variants"], development["hard_g_transfer"]) for run in runs
        ),
        "hard_g_receives_real_router_gradients_and_rejects_opened_gate": all(
            row["rote"]["adaptation_nonzero_gradient_elements"] > 0
            and row["hard_admission"]["opened_native_rejection_negative"]["pass"]
            for run in runs for name in _HARD_G_ARMS for row in (run["variants"][name],)
        ),
    }


def _metrics(row):
    held_out = row["after_adaptation"]
    return {
        "old_nll": held_out["old_nll"],
        "new_nll": held_out["new_nll"],
        "old_forgetting_nll": row["old_forgetting_nll"],
        "new_improvement_nll": row["new_improvement_nll"],
        "old_false_trigger_fraction": held_out["old_routing"]["false_trigger_fraction"],
        "new_false_trigger_fraction": held_out["new_routing"]["false_trigger_fraction"],
        "old_wrong_expert_mean_weight": held_out["old_routing"]["wrong_expert_mean_weight"],
        "new_wrong_expert_mean_weight": held_out["new_routing"]["wrong_expert_mean_weight"],
        "composition_nll": row["composition"]["mixed_nll"],
        "composition_both_correct_majority": row["composition"]["both_segments_majority_routed_fraction"],
    }


def _summary(runs, development):
    methods = {
        name: [_metrics(run["variants"][name]) for run in runs]
        for name in runs[0]["variants"]
    }

    def means(names, coefficients):
        shards = [methods[name] for name in names]
        return {
            key: fmean(sum(coefficient * variant[key]
                            for variant, coefficient in zip(rows, coefficients, strict=True))
                       for rows in zip(*shards, strict=True))
            for key in shards[0][0]
        }

    hard_slow, hard_fast = _HARD_G_ARMS
    reference = development["selected_g_sparc"]
    return {
        "selected_f_codec": development["selected_f_codec"],
        "selected_g_sparc": development["selected_g_sparc"],
        "selected_g_config": development["selected_g_config"],
        "mean_metrics": {name: means((name,), (1,)) for name in methods},
        "mean_paired_delta_from_a": {
            name: means((name, "A"), (1, -1)) for name in methods if name != "A"
        },
        "mean_feedback_readout_interaction": means(("E", "B", "C", "A"), (1, -1, -1, 1)),
        "primary_g_comparison": {
            "arms": {"slow": hard_slow, "t1": hard_fast, "no_rote": reference},
            "slow_minus_no_rote": means((hard_slow, reference), (1, -1)),
            "slow_minus_t1": means((hard_slow, hard_fast), (1, -1)),
            "t1_minus_no_rote": means((hard_fast, reference), (1, -1)),
        },
        "auxiliary_soft_g_comparison": {
            "arms": {"slow": "G", "t1": "G_fast_T1", "no_rote": reference},
            "slow_minus_no_rote_also_changes_admission": means(("G", reference), (1, -1)),
            "slow_minus_t1": means(("G", "G_fast_T1"), (1, -1)),
        },
        "mean_g_delta_from_selected_sparc": means(("G", development["selected_g_sparc"]), (1, -1)),
        "mean_g_delta_from_matched_soft_t1": means(("G", "G_fast_T1"), (1, -1)),
        "mean_paired_equal_byte_minus_equal_count": {
            codec: means((f"D_{codec}_equal_bytes", f"D_{codec}_equal_count"), (1, -1)) for codec in CODECS
        },
        "mean_variant_wall_seconds": {
            name: fmean(run["variants"][name]["wall_seconds"] for run in runs) for name in methods
        },
    }


def _run(seeds, device, quick, rote_selection):
    started = perf_counter()
    pool = _Corpus()
    dev = _prepare(pool, "development", _DEV_SEED, quick, device)
    arms, development = _production_arms(dev, quick, device, rote_selection)
    development.update({"manifests": dev.manifests, "shared_preparation_wall_seconds": dev.wall_seconds,
                        "backbone": dev.backbone_report, "wall_seconds": perf_counter() - started})
    del dev
    runs = []
    for seed in seeds:
        prepared = _prepare(pool, "formal", seed, quick, device)
        variants = {name: _run_arm(prepared, seed, arm, device, quick, name) for name, arm in arms.items()}
        codec_probe = prepared.codec_probe
        old_freq, new_freq = [
            torch.bincount(prepared.features[name][1].flatten().cpu(), minlength=_LM.vocab_size).float()
            for name in ("old_train", "new_train")
        ]
        byte_shift = 0.5 * (old_freq / old_freq.sum() - new_freq / new_freq.sum()).abs().sum().item()
        counts = {codec: variants[f"D_{codec}_equal_bytes"]["replay"]["entries"] for codec in CODECS}
        g, reference = variants["G"], variants[development["selected_g_sparc"]]
        fast = variants["G_fast_T1"]
        hard_slow, hard_fast = (variants[name] for name in _HARD_G_ARMS)
        runs.append({
            "seed": seed, "backbone": prepared.backbone_report, "manifests": prepared.manifests,
            "shared_ordered_batches_sha256": prepared.batch_hashes,
            "composition_tokens_sha256": prepared.composition[-1],
            "codec_reconstruction": codec_probe, "variants": variants,
            "adaptation_domain_target_byte_total_variation": byte_shift,
            "replay_note": {
                "equal_bytes_maximum_entries": counts,
                "fp16_to_bit1_matched_shape_raw_payload_ratio": (
                    codec_probe["fp16"]["raw_payload_bytes"] / codec_probe["bit1"]["raw_payload_bytes"]
                ),
                "fp16_to_bit1_matched_shape_full_stream_ratio": (
                    codec_probe["fp16"]["serialized_bytes"] / codec_probe["bit1"]["serialized_bytes"]
                ),
                "fp16_to_int4_matched_shape_full_stream_ratio": (
                    codec_probe["fp16"]["serialized_bytes"] / codec_probe["int4"]["serialized_bytes"]
                ),
            },
            "g_comparison_balanced_nll": {
                "delta_from_development_selected_sparc": _objective(g) - _objective(reference),
                "delta_from_same_soft_router_T1": _objective(g) - _objective(fast),
            },
            "primary_g_comparison_balanced_nll": {
                "slow_minus_no_rote": _objective(hard_slow) - _objective(reference),
                "slow_minus_t1": _objective(hard_slow) - _objective(hard_fast),
                "t1_minus_no_rote": _objective(hard_fast) - _objective(reference),
            },
            "shared_preparation_wall_seconds": prepared.wall_seconds,
        })
    freeze_negative_controls = old_expert_freeze_negative_controls(device)
    oracle_negative_controls = lm_oracle_negative_controls(device)
    return {
        "seeds": list(seeds), "quick": quick, "device": str(device), "torch_intraop_threads": torch.get_num_threads(),
        "architecture": {"transformer_layers": _LM.layers, "hidden_size": _LM.dim,
                         "attention_heads": _LM.heads, "sequence_length": _LM.seq_len,
                         "vocabulary_size": _LM.vocab_size, "expert_class": "FusedSwiGLUMLP", "experts": 2,
                         "fixed_router_class": "CrestMarginExpertRouter"},
        "source_file_sha256": pool.source_hashes, "development_selection": development, "runs": runs,
        "summary": _summary(runs, development),
        "old_expert_freeze_negative_controls": freeze_negative_controls,
        "oracle_negative_controls": oracle_negative_controls,
        "gates": replay_codec_audit() | _assessment(runs, development) | {
            "old_expert_freeze_rejects_tiny_gradient_and_actual_write": freeze_negative_controls["pass"],
            "production_scoring_rejects_oracle_reads_and_task_keyword": oracle_negative_controls["pass"],
            "source_files_unchanged_during_lm": all(
                hashlib.sha256((_ROOT / path).read_bytes()).hexdigest() == expected
                for path, expected in pool.source_hashes.items()
            ),
        },
        "limitations": [
            "语料来自同一项目的文档和 Python 源码，域切换以字节级 NLL 衡量。",
            "预训练短，冻结主干及路由支持表征在独立实验框架中一次预计算。",
            "回放缓冲区本体只持久保存封包字节。共享实验输入、路由原型和临时解码工作集单列。",
            "C 使用各域完整字节词表的概率混合与单独校准，独立校准分片只参与该过程。",
            "组合评估拼接旧域和新域的未训练片段，排除人工拼接产生的跨边界目标。",
            "评分标签和组合域标记留在评分端，预测调用仅接收冻结潜变量，合法训练和校准仍使用各自分片目标。",
            "强对照使用相同的实时批次和总目标 token 预算。无回放对照用实时批次的重复行占满额外槽。",
            "暖启动后所有实验臂冻结旧专家权重。回放仍参与读出和相应训练目标，激活探针独立记录分区反馈。",
            "G 的拒绝阈值暴露与 CREST 相同的原型相似度，软路由可混合均符合阈值的专家。",
            "主结果使用两条硬准入 G，分类历史开发配置直接转移，T1 仅改变更新周期；旧 G 和 G_fast_T1 保留为软准入辅助对照。",
            "各路由从冻结表征减去同一个旧域支持均值，以去除公共方向。专家和回放仍使用未去均值的浮点表征。",
            "该轨只评估 TLC 的持续适应、压缩回放与分区反馈设计。",
        ],
        "wall_seconds": perf_counter() - started,
    }


def run_sparc_lm(seeds=(0, 1, 2), device="cpu", *, quick=False, rote_selection=None):
    """Run all continual LM controls after freezing development choices."""
    seeds = tuple(seeds)
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("formal seeds must be distinct nonnegative integers")
    if _DEV_SEED in seeds:
        raise ValueError("formal seeds must exclude the development seed")
    device = torch.device(device)
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        return _run(seeds, device, quick, rote_selection)
    finally:
        torch.set_num_threads(previous_threads)
