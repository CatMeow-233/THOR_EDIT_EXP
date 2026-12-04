"""Editable low-rank expert sub-channels, SPARC readout calibration, and bit-exact snapshots."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import math
from typing import Iterable, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from RSI.guard import tensor_fingerprint
from network.utils.bridges import sparc_readout as build_sparc_partition_readout
from research_rl.blackbox_tlc_nsr.qwen_experts import QwenRuntime


class GatedLoRAChannel(nn.Module):
    """Addressable low-rank expert channel block with explicit scalar formula gate.

    Forward:
        y = W_base x + gate * (alpha / rank) * B (A x)
    Native ``dense`` weights remain strictly frozen (requires_grad=False).
    """

    def __init__(
        self,
        dense: nn.Linear,
        *,
        block_id: int,
        name: str,
        rank: int = 4,
        alpha: float = 8.0,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        self.dense = dense
        self.block_id = int(block_id)
        self.channel_name = str(name)
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        self.enabled = True
        device = dense.weight.device

        a = torch.empty(rank, dense.in_features, dtype=torch.float32)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)
        self.a = nn.Parameter(a.to(device))
        self.b = nn.Parameter(torch.zeros(dense.out_features, rank, dtype=torch.float32, device=device))
        # Explicit scalar formula gate manipulated by FormulaGate_SPARC_Calib
        self.gate = nn.Parameter(torch.ones(1, dtype=torch.float32, device=device))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        base = self.dense(values)
        if not self.enabled:
            return base
        low_rank = F.linear(F.linear(values.float(), self.a), self.b)
        residual = low_rank * (self.scale * self.gate)
        return (base.float() + residual).to(base.dtype)

    def parameter_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in (self.a, self.b, self.gate))

    @torch.no_grad()
    def delta_norm(self) -> float:
        # Avoid materializing full dense [out, in] matrix: ||B A||_F <= ||B||_F ||A||_F
        # Compute exact Frobenius norm via trace((B^T B)(A A^T)) in O(r^2 (in + out))!
        btb = self.b.float().T @ self.b.float()
        aat = self.a.float() @ self.a.float().T
        sq = float((btb * aat).sum().clamp_min(0.0).item())
        return abs(float(self.gate.item()) * self.scale) * math.sqrt(sq)


class SPARCCalibrationHead(nn.Module):
    """SPARC independent readout temperature & confidence calibration head.

    Bridges ``research_rl.tlc_rote_sparc.sparc_partition.PartitionedReadout`` (via
    ``network.utils.bridges.sparc_readout``) for domain-partitioned confidence readout,
    and maintains lightweight affine temperature/confidence calibration parameters.
    """

    def __init__(self, hidden_size: int = 8, device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.device = torch.device(device)
        # Bridged real PartitionedReadout over 3 domain partitions (A: 0..1, B: 2..3, C: 4..5)
        self.partitioned = build_sparc_partition_readout(hidden_size, [(0, 1), (2, 3), (4, 5)]).to(self.device)
        # Lightweight logit temperature & confidence calibration parameters (FP32)
        self.log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float32, device=self.device))
        self.conf_weight = nn.Parameter(torch.tensor([1.0, -0.35], dtype=torch.float32, device=self.device))
        self.conf_bias = nn.Parameter(torch.tensor([0.35], dtype=torch.float32, device=self.device))

    @property
    def temperature(self) -> float:
        return float(self.log_temp.detach().clamp(-0.5, 0.7).exp().item())

    def predict_confidence(self, mean_logprob: torch.Tensor, mean_entropy: torch.Tensor) -> torch.Tensor:
        """Map sequence mean log-prob and token entropy to calibrated confidence in (0, 1)."""
        lp = mean_logprob.to(device=self.log_temp.device, dtype=torch.float32).clamp(-12.0, 0.0)
        ent = mean_entropy.to(device=self.log_temp.device, dtype=torch.float32).clamp(0.0, 12.0)
        logits = self.conf_weight[0] * lp + self.conf_weight[1] * ent + self.conf_bias[0]
        return torch.sigmoid(logits)

    @torch.no_grad()
    def fit_calibration(
        self,
        mean_logprobs: Sequence[float],
        mean_entropies: Sequence[float],
        labels: Sequence[int],
        *,
        domain_ids: Sequence[int] | None = None,
        steps: int = 25,
        lr: float = 0.25,
    ) -> dict:
        """Fit SPARC readout confidence calibration & partitioned readout on dev_support only."""
        if not labels:
            return {"updated": False, "rows": 0}
        lp = torch.tensor(list(mean_logprobs), dtype=torch.float32, device=self.log_temp.device).clamp(-12.0, 0.0)
        ent = torch.tensor(list(mean_entropies), dtype=torch.float32, device=self.log_temp.device).clamp(0.0, 12.0)
        y = torch.tensor(list(labels), dtype=torch.float32, device=self.log_temp.device)

        before_conf = self.predict_confidence(lp, ent)
        before_brier = float(((before_conf - y) ** 2).mean().item())

        w = self.conf_weight.detach().clone()
        b = self.conf_bias.detach().clone()
        x = torch.stack([lp, ent], dim=-1)  # [N, 2]
        # Regularized Newton/gradient steps toward calibrated Brier + BCE on dev_support
        for _ in range(steps):
            logits = x @ w + b[0]
            probs = torch.sigmoid(logits)
            err = probs - y
            grad_w = (x.T @ err) / len(labels) + 0.05 * (w - torch.tensor([1.0, -0.35], device=w.device))
            grad_b = err.mean() + 0.02 * b[0]
            w = (w - lr * grad_w).clamp(-4.0, 4.0)
            b = (b - lr * grad_b).clamp(-4.0, 4.0)
        # Keep positive dependence on logprob (higher logprob => higher confidence)
        w[0] = w[0].clamp(0.15, 4.0)
        w[1] = w[1].clamp(-4.0, 0.0)

        self.conf_weight.copy_(w)
        self.conf_bias.copy_(b)

        # Also adjust readout temperature gently if overconfident on errors
        overconf = float((before_conf - y).mean().item())
        new_log_temp = float(self.log_temp.item()) + 0.15 * max(-0.4, min(0.4, overconf))
        self.log_temp.fill_(max(-0.35, min(0.55, new_log_temp)))

        # Exercise the bridged PartitionedReadout calibration on compact feature vectors
        feat = torch.zeros((len(labels), 8), dtype=torch.float32, device=self.log_temp.device)
        feat[:, 0] = lp
        feat[:, 1] = ent
        feat[:, 2] = lp * lp
        feat[:, 3] = ent * ent
        feat[:, 4] = lp - ent
        feat[:, 5] = 1.0
        if domain_ids is None:
            dom = [0] * len(labels)
        else:
            dom = [max(0, min(2, int(d))) for d in domain_ids]
        part_labels = torch.tensor(
            [2 * d + int(lbl > 0.5) for d, lbl in zip(dom, labels, strict=True)],
            dtype=torch.long,
            device=self.log_temp.device,
        )
        sparc_info = self.partitioned.fit_calibration(feat, part_labels)

        after_conf = self.predict_confidence(lp, ent)
        after_brier = float(((after_conf - y) ** 2).mean().item())
        return {
            "updated": True,
            "rows": len(labels),
            "before_brier": before_brier,
            "after_brier": after_brier,
            "temperature": self.temperature,
            "sparc_active_heads": sparc_info["active_heads"],
        }

    def state_bytes(self) -> int:
        total = sum(p.numel() * p.element_size() for p in self.parameters())
        total += sum(b.numel() * b.element_size() for b in self.buffers())
        return int(total)


class ForwardBudgetTracker:
    """Exact root-model forward call counter using a removable forward pre-hook."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._phase = "default"
        self.total_calls = 0
        self.grad_enabled_calls = 0
        self.physical_tokens = 0
        self.by_phase: dict[str, dict[str, int]] = {}
        self._handle = model.register_forward_pre_hook(self._on_forward, with_kwargs=True)

    def _on_forward(self, _module, args, kwargs) -> None:
        tokens = 0
        inp = kwargs.get("input_ids") if kwargs else None
        if inp is None and args:
            inp = args[0]
        if isinstance(inp, torch.Tensor):
            tokens = int(inp.numel())
        is_grad = int(torch.is_grad_enabled())
        self.total_calls += 1
        self.grad_enabled_calls += is_grad
        self.physical_tokens += tokens
        bucket = self.by_phase.setdefault(
            self._phase, {"calls": 0, "grad_enabled_calls": 0, "physical_tokens": 0}
        )
        bucket["calls"] += 1
        bucket["grad_enabled_calls"] += is_grad
        bucket["physical_tokens"] += tokens

    @contextmanager
    def phase(self, name: str):
        previous = self._phase
        self._phase = str(name)
        try:
            yield self
        finally:
            self._phase = previous

    def snapshot_counts(self) -> dict[str, int]:
        return {
            "calls": self.total_calls,
            "grad_enabled_calls": self.grad_enabled_calls,
            "physical_tokens": self.physical_tokens,
        }

    def report(self) -> dict:
        return {
            "total": self.snapshot_counts(),
            "by_phase": {k: dict(v) for k, v in self.by_phase.items()},
        }

    def close(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


@dataclass(frozen=True)
class RSISnapshot:
    """Bit-exact snapshot of editable channels, SPARC head, and optimizer state."""

    channel_tensors: dict[str, torch.Tensor]
    sparc_tensors: dict[str, torch.Tensor]
    optimizer_state: dict | None
    fingerprint: str

    def state_bytes(self) -> int:
        total = sum(t.numel() * t.element_size() for t in self.channel_tensors.values())
        total += sum(t.numel() * t.element_size() for t in self.sparc_tensors.values())
        return int(total)


class EditableQwenSystem:
    """Mounts addressable gated low-rank expert channels + SPARC head on frozen QwenRuntime."""

    def __init__(
        self,
        runtime: QwenRuntime,
        *,
        rank: int = 4,
        alpha: float = 8.0,
        seed: int = 0,
    ) -> None:
        self.runtime = runtime
        self.model = runtime.model
        self.tokenizer = runtime.tokenizer
        self.device = runtime.device
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.channels: list[GatedLoRAChannel] = []
        self.channel_by_name: dict[str, GatedLoRAChannel] = {}
        self.sparc_head = SPARCCalibrationHead(hidden_size=8, device=self.device)
        self._installed = False
        self._install(seed=seed)

    def _install(self, *, seed: int) -> None:
        self.runtime.restore_base()
        gen = torch.Generator(device="cpu").manual_seed(seed + 17)
        for idx, name in enumerate(self.runtime.target_names):
            parent, attr = self.runtime._parents[name]
            dense = self.runtime._dense[name]
            channel = GatedLoRAChannel(
                dense,
                block_id=idx,
                name=name,
                rank=self.rank,
                alpha=self.alpha,
                generator=gen,
            )
            setattr(parent, attr, channel)
            self.channels.append(channel)
            self.channel_by_name[name] = channel
        self._installed = True
        self.assert_native_frozen()

    def uninstall(self) -> None:
        if not self._installed:
            return
        for name in self.runtime.target_names:
            parent, attr = self.runtime._parents[name]
            setattr(parent, attr, self.runtime._dense[name])
        self.channels.clear()
        self.channel_by_name.clear()
        self._installed = False
        self.runtime.assert_pristine()

    @property
    def num_blocks(self) -> int:
        return len(self.channels)

    def all_editable_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for ch in self.channels:
            params.extend((ch.a, ch.b, ch.gate))
        return params

    def block_parameters(self, block_indices: Iterable[int], *, include_gate: bool = False) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for idx in block_indices:
            ch = self.channels[int(idx)]
            params.extend((ch.a, ch.b))
            if include_gate:
                params.append(ch.gate)
        return params

    def set_active_blocks(self, active_indices: Iterable[int], *, include_gate: bool = False) -> None:
        active = {int(i) for i in active_indices}
        for idx, ch in enumerate(self.channels):
            flag = idx in active
            ch.a.requires_grad_(flag)
            ch.b.requires_grad_(flag)
            ch.gate.requires_grad_(flag and include_gate)

    def enable_all_grads(self, *, include_gate: bool = False) -> None:
        self.set_active_blocks(range(self.num_blocks), include_gate=include_gate)

    def assert_native_frozen(self) -> dict:
        """Verify EVERY native Qwen parameter is untouched and requires_grad=False."""
        for name, (param, version) in self.runtime._native_versions.items():
            expected_version = self.runtime._target_versions.get(name, version)
            if param._version != expected_version or param.requires_grad or param.grad is not None:
                raise RuntimeError(f"Frozen Qwen native parameter mutated or got grad: {name}")
        return {
            "native_parameters_frozen": len(self.runtime._native_versions),
            "editable_blocks": self.num_blocks,
            "editable_parameters": sum(p.numel() for p in self.all_editable_parameters()),
            "editable_bytes": sum(ch.parameter_bytes() for ch in self.channels),
            "sparc_bytes": self.sparc_head.state_bytes(),
        }

    def _state_tensors(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        ch_state: dict[str, torch.Tensor] = {}
        for ch in self.channels:
            prefix = f"b{ch.block_id:02d}"
            ch_state[f"{prefix}.a"] = ch.a.detach().to("cpu", copy=True)
            ch_state[f"{prefix}.b"] = ch.b.detach().to("cpu", copy=True)
            ch_state[f"{prefix}.gate"] = ch.gate.detach().to("cpu", copy=True)
        sparc_state = {k: v.detach().to("cpu", copy=True) for k, v in self.sparc_head.state_dict().items()}
        return ch_state, sparc_state

    @staticmethod
    def _opt_fingerprint(opt_state: dict | None) -> str:
        if opt_state is None:
            return "no_opt"
        h = hashlib.sha256()
        state = opt_state.get("state", {})
        for key in sorted(state, key=str):
            val = state[key]
            h.update(str(key).encode("utf-8"))
            if isinstance(val, dict):
                for sub_k in sorted(val, key=str):
                    sub_v = val[sub_k]
                    h.update(str(sub_k).encode("utf-8"))
                    if isinstance(sub_v, torch.Tensor):
                        t = sub_v.detach().contiguous().cpu()
                        h.update(t.numpy().tobytes() if t.numel() else b"")
                    else:
                        h.update(repr(sub_v).encode("utf-8"))
            else:
                h.update(repr(val).encode("utf-8"))
        return h.hexdigest()

    def capture_snapshot(self, optimizer: torch.optim.Optimizer | None = None) -> RSISnapshot:
        ch_state, sparc_state = self._state_tensors()
        opt_copy = deepcopy(optimizer.state_dict()) if optimizer is not None else None
        flat = {f"ch.{k}": v for k, v in ch_state.items()}
        flat.update({f"sparc.{k}": v for k, v in sparc_state.items()})
        fp = hashlib.sha256(
            (tensor_fingerprint(flat) + "|" + self._opt_fingerprint(opt_copy)).encode("utf-8")
        ).hexdigest()
        return RSISnapshot(ch_state, sparc_state, opt_copy, fp)

    @torch.no_grad()
    def restore_snapshot(self, snap: RSISnapshot, optimizer: torch.optim.Optimizer | None = None) -> bool:
        for ch in self.channels:
            prefix = f"b{ch.block_id:02d}"
            ch.a.copy_(snap.channel_tensors[f"{prefix}.a"].to(self.device))
            ch.b.copy_(snap.channel_tensors[f"{prefix}.b"].to(self.device))
            ch.gate.copy_(snap.channel_tensors[f"{prefix}.gate"].to(self.device))
        self.sparc_head.load_state_dict({k: v.to(self.device) for k, v in snap.sparc_tensors.items()})
        if optimizer is not None and snap.optimizer_state is not None:
            optimizer.load_state_dict(deepcopy(snap.optimizer_state))
        return self.verify_bit_exact(snap, optimizer=optimizer)

    def verify_bit_exact(self, snap: RSISnapshot, optimizer: torch.optim.Optimizer | None = None) -> bool:
        now = self.capture_snapshot(optimizer=optimizer)
        if now.fingerprint != snap.fingerprint:
            return False
        for k, v in snap.channel_tensors.items():
            if not torch.equal(now.channel_tensors[k], v):
                return False
        for k, v in snap.sparc_tensors.items():
            if not torch.equal(now.sparc_tensors[k], v):
                return False
        return True

    def channel_bytes(self) -> int:
        return int(sum(ch.parameter_bytes() for ch in self.channels))


@dataclass(frozen=True)
class ScoredGeneration:
    prompt_index: int
    draw_index: int
    prompt_ids: list[int]
    completion_ids: list[int]
    text: str
    mean_logprob: float
    mean_entropy: float
    raw_confidence: float
    calibrated_confidence: float


@torch.no_grad()
def generate_with_confidence(
    runtime: QwenRuntime,
    sparc_head: SPARCCalibrationHead,
    prompts: Sequence[str],
    *,
    draws: int = 1,
    max_new_tokens: int = 10,
    temperature: float = 0.0,
    seed: int = 0,
    use_cache: bool = True,
    apply_sparc_temp: bool = True,
) -> list[ScoredGeneration]:
    """Generate completions on real Qwen and compute exact token logprob, entropy, and SPARC confidence."""
    if not prompts:
        return []
    encoded = [runtime.encode_prompt(p) for p in prompts]
    prompt_ids = [ids for ids in encoded for _ in range(draws)]
    width = max(map(len, prompt_ids))
    rows = len(prompt_ids)
    pad = runtime.tokenizer.pad_token_id
    configured_eos = runtime.model.generation_config.eos_token_id
    stop_ids = set(configured_eos if isinstance(configured_eos, (list, tuple)) else [configured_eos])
    stop_ids.add(runtime.tokenizer.eos_token_id)

    tokens = torch.tensor([[pad] * (width - len(ids)) + ids for ids in prompt_ids], device=runtime.device)
    mask = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids) for ids in prompt_ids], device=runtime.device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    uniforms = torch.rand((max_new_tokens, rows, 1), generator=gen).to(runtime.device)

    completions: list[list[int]] = [[] for _ in range(rows)]
    seq_lps: list[list[float]] = [[] for _ in range(rows)]
    seq_ents: list[list[float]] = [[] for _ in range(rows)]
    active = [True] * rows
    cache = None
    sparc_tau = sparc_head.temperature if apply_sparc_temp else 1.0

    for step in range(max_new_tokens):
        pos = (mask.cumsum(dim=1) - 1).clamp(min=0)
        reused = cache is not None
        inp = tokens[:, -1:] if reused else tokens
        inp_pos = pos[:, -1:] if reused else pos
        out = runtime.forward(
            inp, mask, position_ids=inp_pos, use_cache=use_cache, past_key_values=cache, logits_to_keep=1
        )
        cache = out.past_key_values
        raw_logits = out.logits[:, -1].float()
        scaled_logits = raw_logits / sparc_tau

        log_probs_full = F.log_softmax(scaled_logits, dim=-1)
        probs_full = log_probs_full.exp()
        ent = -(probs_full * log_probs_full).sum(dim=-1)  # [rows]

        if temperature == 0.0:
            ids = scaled_logits.argmax(dim=-1)
        else:
            sample_probs = (scaled_logits / temperature).softmax(dim=-1)
            cdf = sample_probs.cumsum(dim=-1)
            idx = (cdf <= uniforms[step] * cdf[:, -1:]).sum(dim=-1).clamp(max=sample_probs.shape[-1] - 1)
            ids = idx

        chosen_lp = log_probs_full.gather(-1, ids[:, None]).squeeze(-1)
        id_list = ids.tolist()
        lp_list = chosen_lp.tolist()
        ent_list = ent.tolist()

        for r in range(rows):
            if active[r]:
                completions[r].append(id_list[r])
                seq_lps[r].append(lp_list[r])
                seq_ents[r].append(ent_list[r])
                active[r] = id_list[r] not in stop_ids
        if not any(active):
            break
        new_mask = torch.tensor(active, dtype=mask.dtype, device=runtime.device)[:, None]
        emitted = ids[:, None].masked_fill(new_mask == 0, pad)
        tokens = torch.cat((tokens, emitted), dim=1)
        mask = torch.cat((mask, new_mask), dim=1)

    mean_lps = [sum(v) / max(len(v), 1) for v in seq_lps]
    mean_ents = [sum(v) / max(len(v), 1) for v in seq_ents]
    cal_confs = sparc_head.predict_confidence(
        torch.tensor(mean_lps, dtype=torch.float32),
        torch.tensor(mean_ents, dtype=torch.float32),
    ).cpu().tolist()

    results: list[ScoredGeneration] = []
    for r, (prefix, comp) in enumerate(zip(prompt_ids, completions)):
        ended = bool(comp and comp[-1] in stop_ids)
        decoded = runtime.tokenizer.decode(comp[:-1] if ended else comp, clean_up_tokenization_spaces=False)
        raw_c = float(math.exp(max(-12.0, min(0.0, mean_lps[r]))))
        results.append(
            ScoredGeneration(
                prompt_index=r // draws,
                draw_index=r % draws,
                prompt_ids=prefix,
                completion_ids=comp,
                text=decoded,
                mean_logprob=float(mean_lps[r]),
                mean_entropy=float(mean_ents[r]),
                raw_confidence=raw_c,
                calibrated_confidence=float(cal_confs[r]),
            )
        )
    return results


@torch.no_grad()
def evaluate_lm_nll(runtime: QwenRuntime, lm_tasks: Sequence) -> float:
    """Compute exact token-averaged cross-entropy NLL on old-domain LM anchor texts."""
    total_nll = 0.0
    total_tokens = 0
    for task in lm_tasks:
        ids = runtime.encode_text(task.prompt)
        if len(ids) < 2:
            continue
        logits = runtime.forward(ids[:-1]).logits[0].float()
        targets = torch.tensor(ids[1:], dtype=torch.long, device=runtime.device)
        loss = F.cross_entropy(logits, targets, reduction="sum")
        total_nll += float(loss.item())
        total_tokens += len(ids) - 1
    if total_tokens == 0:
        return 0.0
    return total_nll / total_tokens
