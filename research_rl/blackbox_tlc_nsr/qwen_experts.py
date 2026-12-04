"""Train independent supervised LoRA experts on one verified offline Qwen."""

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from research_rl.hutter_nlu.pretrained import model_sha256, tensor_sha256

from .qwen_runtime import QwenIO, load_pretrained, select_device


@dataclass(frozen=True)
class LoRAFactors:
    a: torch.Tensor
    b: torch.Tensor
    scale: float


@dataclass(frozen=True)
class ExpertResult:
    factors: dict[str, LoRAFactors]
    audit: dict

    @property
    def deltas(self):
        return materialize_delta(self.factors)


@torch.no_grad()
def materialize_delta(factors):
    """Return each independently scaled B @ A in float32 before any merge."""
    return {name: (value.b.float() @ value.a.float()).mul_(value.scale) for name, value in factors.items()}


class _LoRAProjection(nn.Module):
    def __init__(self, dense, rank, alpha, generator):
        super().__init__()
        self.dense = dense
        self.scale = alpha / rank
        self.enabled = True
        a = torch.empty(rank, dense.in_features, dtype=torch.float32)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)
        self.a = nn.Parameter(a.to(dense.weight.device))
        self.b = nn.Parameter(torch.zeros(dense.out_features, rank, dtype=torch.float32, device=dense.weight.device))

    def forward(self, values):
        original = self.dense(values)
        if not self.enabled:
            return original
        residual = F.linear(F.linear(values.float(), self.a), self.b) * self.scale
        return (original.float() + residual).to(original.dtype)


def _factors_sha256(factors):
    parts = [(name, tensor_sha256(pair.a), tensor_sha256(pair.b), pair.scale) for name, pair in factors.items()]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def _comparison(expected, actual, *, atol, rtol):
    a, b = expected.float(), actual.float()
    error = (a - b).abs()
    finite = torch.isfinite(a) & torch.isfinite(b)
    mismatch = ~finite | (error > atol + rtol * a.abs())
    outside = int(mismatch.sum().item())
    return {
        "elementwise_close": outside == 0, "outside_tolerance": outside, "elements": a.numel(),
        "atol": atol, "rtol": rtol, "max_abs_error": error.max().item(), "mean_abs_error": error.mean().item(),
    }


class QwenRuntime(QwenIO):
    """Retain one model plus only immutable copies of the edited Dense targets."""

    @classmethod
    def load(cls, model_path=None, device="auto", *, local_rank=None, dtype=None, top_blocks=4):
        if top_blocks not in (4, 5, 6):
            raise ValueError("LoRA must target the MLP projections in the last 4–6 blocks")
        device = select_device(device, local_rank=local_rank)
        if dtype is None or dtype == "auto":
            dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        if isinstance(dtype, str):
            dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
        if dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise ValueError(f"Unsupported Qwen compute dtype {dtype}")
        model, tokenizer, identity = load_pretrained(model_path, device, dtype)
        return cls(model, tokenizer, identity, top_blocks)

    def __init__(self, model, tokenizer, identity, top_blocks):
        self.model, self.tokenizer, self.identity = model, tokenizer, identity
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self._dense = {}
        self._parents = {}
        for layer in range(model.config.num_hidden_layers - top_blocks, model.config.num_hidden_layers):
            for group in ("gate_proj", "up_proj", "down_proj"):
                path = f"model.layers.{layer}.mlp"
                parent = model.get_submodule(path)
                dense = getattr(parent, group)
                if type(dense) is not nn.Linear or dense.bias is not None:
                    raise TypeError(f"Expected native bias-free Dense at {path}.{group}")
                name = f"{path}.{group}.weight"
                self._dense[name] = dense
                self._parents[name] = (parent, group)
        self.target_names = tuple(self._dense)
        self._base = {name: layer.weight.detach().to("cpu", copy=True) for name, layer in self._dense.items()}
        self.target_manifest = {
            name: {"shape": list(weight.shape), "dtype": str(weight.dtype), "device": str(self.device),
                   "base_sha256": tensor_sha256(weight), "block": int(name.split(".")[2]), "projection": name.split(".")[-2]}
            for name, weight in self._base.items()
        }
        self.base_fingerprint = self.weight_fingerprint()
        self.identity["targets_sha256"] = self.base_fingerprint
        self.identity["target_backup_bytes"] = sum(t.numel() * t.element_size() for t in self._base.values())
        self._native_versions = {name: (p, p._version) for name, p in model.named_parameters()}
        self._target_versions = {name: self._dense[name].weight._version for name in self.target_names}
        self._adapters = {}
        self._at_base = True

    @property
    def adapter_parameters(self):
        return [param for adapter in self._adapters.values() for param in (adapter.a, adapter.b)]

    def weight_fingerprint(self):
        digest = hashlib.sha256()
        for name, dense in self._dense.items():
            digest.update(f"{name}:{tensor_sha256(dense.weight)}\n".encode())
        return digest.hexdigest()

    def assert_frozen(self):
        """Check exact native parameter objects, versions and gradient ownership."""
        params = dict(self.model.named_parameters())
        for name, (original, version) in self._native_versions.items():
            actual_name = name
            if name in self._adapters:
                actual_name = name.removesuffix("weight") + "dense.weight"
            actual = params.pop(actual_name, None)
            expected_version = self._target_versions.get(name, version)
            if actual is not original or original._version != expected_version or original.requires_grad or original.grad is not None:
                raise RuntimeError(f"The frozen Qwen parameter changed or received gradients: {name}")
        expected = {id(p) for p in self.adapter_parameters}
        if {id(p) for p in params.values()} != expected or any(not p.requires_grad for p in params.values()):
            raise RuntimeError("Unexpected trainable or extra Qwen parameters")
        return {"frozen_parameters": len(self._native_versions), "adapter_parameters": len(expected), "native_versions_unchanged": True}

    def assert_pristine(self, *, deep=False):
        audit = self.assert_frozen()
        if self._adapters or not self._at_base or self.weight_fingerprint() != self.base_fingerprint:
            raise RuntimeError("Qwen did not return to the immutable base weights")
        if deep and model_sha256(self.model) != self.identity["text_parameter_sha256"]:
            raise RuntimeError("Full Qwen text state differs from the verified checkpoint")
        return {**audit, "identity_sha256": self.identity["text_parameter_sha256"], "full_state_rehashed": deep}

    def _remove_adapters(self):
        for name in self._adapters:
            parent, group = self._parents[name]
            setattr(parent, group, self._dense[name])
        self._adapters.clear()

    @torch.no_grad()
    def restore_base(self):
        self._remove_adapters()
        if not self._at_base:
            for name, dense in self._dense.items():
                dense.weight.copy_(self._base[name])
                self._target_versions[name] = dense.weight._version
            self._at_base = True
        self.assert_frozen()

    @torch.no_grad()
    def apply_delta(self, deltas):
        """Install a complete candidate relative to the immutable base."""
        if self._adapters:
            raise RuntimeError("Remove the active adapter before installing another Dense candidate")
        if set(deltas) != set(self.target_names):
            raise ValueError("Candidate delta names do not match the Qwen target manifest")
        self.assert_frozen()
        self._at_base = False
        try:
            for name, dense in self._dense.items():
                delta = deltas[name].detach().to(device="cpu", dtype=torch.float32)
                if delta.shape != self._base[name].shape or not torch.isfinite(delta).all():
                    raise ValueError(f"Invalid Dense delta {name}")
                rounded = (self._base[name].float() + delta).to(dense.weight.dtype)
                if not torch.isfinite(rounded).all():
                    raise ValueError(f"Dense candidate overflow at {name}")
                dense.weight.copy_(rounded)
                self._target_versions[name] = dense.weight._version
        except BaseException:
            self.restore_base()
            raise

    @contextmanager
    def use_delta(self, deltas):
        self.apply_delta(deltas)
        try:
            yield self
        finally:
            self.restore_base()

    folded = use_delta

    def start_adapter(self, *, seed, rank=4, alpha=8.0):
        if self._adapters or not isinstance(rank, int) or rank < 1 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("Start a fresh LoRA adapter with positive rank and alpha")
        self.assert_frozen()
        generator = torch.Generator(device="cpu").manual_seed(seed)
        adapters = {name: _LoRAProjection(dense, rank, alpha, generator) for name, dense in self._dense.items()}
        for name, adapter in adapters.items():
            parent, group = self._parents[name]
            setattr(parent, group, adapter)
        self._adapters = adapters
        self.assert_frozen()
        return self.adapter_parameters

    @contextmanager
    def adapter_enabled(self, enabled):
        adapters = tuple(self._adapters.values())
        previous = [adapter.enabled for adapter in adapters]
        for adapter in adapters:
            adapter.enabled = enabled
        try:
            yield self
        finally:
            for adapter, value in zip(adapters, previous):
                adapter.enabled = value

    def export_factors(self):
        if not self._adapters:
            raise RuntimeError("There is no active Qwen adapter")
        return {
            name: LoRAFactors(adapter.a.detach().to("cpu", copy=True), adapter.b.detach().to("cpu", copy=True), adapter.scale)
            for name, adapter in self._adapters.items()
        }

    @torch.no_grad()
    def finish_adapter(self, *, fold, probes=None):
        """Remove LoRA or fold it into the current native weights, with output checks."""
        if not self._adapters:
            raise RuntimeError("There is no active Qwen adapter")
        frozen = self.assert_frozen()
        if not fold:
            self._remove_adapters()
            return {"folded": False, "native_dense": self.assert_frozen(), "before_removal": frozen}
        if not all(adapter.enabled for adapter in self._adapters.values()):
            raise RuntimeError("Fold requires all LoRA branches active for the comparison")

        if probes is None:
            probes = ["What is seven plus five?"]
        rows, logit_counts = [], []
        for probe in probes:
            if isinstance(probe, str):
                rows.append(self.encode_prompt(probe))
                logit_counts.append(1)
            elif isinstance(probe, tuple) and len(probe) == 2 and not isinstance(probe[0], int):
                prefix, completion = map(list, probe)
                if not prefix or not completion:
                    raise ValueError("A teacher-forced fold probe needs a prompt and completion")
                rows.append(prefix + completion[:-1])
                logit_counts.append(len(completion))
            else:
                rows.append(list(probe))
                logit_counts.append(1)
        if not rows or any(not row for row in rows):
            raise ValueError("A native Qwen fold requires a nonempty equivalence probe")
        width = max(map(len, rows))
        keep = max(logit_counts)
        mask = [[0] * (width - len(ids)) + [1] * len(ids) for ids in rows]
        padded = [[self.tokenizer.pad_token_id] * (width - len(ids)) + ids for ids in rows]
        captured = {}
        hooks = []

        def capture(name, inputs, output):
            captured[name] = (inputs[0].detach().cpu(), output.detach().cpu())

        for name, adapter in self._adapters.items():
            hooks.append(adapter.register_forward_hook(lambda _module, args, out, key=name: capture(key, args, out)))
        try:
            expected_logits = self.forward(padded, mask, logits_to_keep=keep).logits.cpu()
        finally:
            for hook in hooks:
                hook.remove()
        factors = self.export_factors()
        self._remove_adapters()
        self._at_base = False
        if self.dtype == torch.bfloat16:
            layer_tol, logits_tol = (0.05, 0.01), (0.35, 0.02)
        elif self.dtype == torch.float16:
            layer_tol, logits_tol = (0.008, 0.004), (0.05, 0.01)
        else:
            layer_tol, logits_tol = (5e-5, 2e-4), (2e-3, 2e-3)

        layers = {}
        try:
            for name, dense in self._dense.items():
                pair = factors[name]
                previous = dense.weight.detach().cpu().float()
                scaled = torch.addmm(previous, pair.b, pair.a, alpha=pair.scale)
                delta = (pair.b @ pair.a).mul_(pair.scale)
                mathematical = previous + delta
                rounded = mathematical.to(dense.weight.dtype)
                if not torch.isfinite(rounded).all():
                    raise ValueError(f"LoRA folding overflowed {name}")
                dense.weight.copy_(rounded)
                self._target_versions[name] = dense.weight._version
                actual = dense.weight.detach().cpu()
                inputs, before = captured.pop(name)
                after = dense(inputs.to(self.device)).cpu()
                layers[name] = {
                    "layer_output": _comparison(before, after, atol=layer_tol[0], rtol=layer_tol[1]),
                    "delta_max_abs": delta.abs().max().item(),
                    "changed_weight_entries": int((actual.float() != previous).sum().item()),
                    "factor_addmm_check": _comparison(mathematical, scaled, atol=1e-7, rtol=1e-6),
                    "rounding_max_abs": (mathematical - rounded.float()).abs().max().item(),
                    "stored_equals_rounded": actual.dtype == rounded.dtype and torch.equal(actual, rounded),
                }
            actual_logits = self.forward(padded, mask, logits_to_keep=keep).logits.cpu()
            expected = torch.cat([row[-count:] for row, count in zip(expected_logits, logit_counts)])
            actual = torch.cat([row[-count:] for row, count in zip(actual_logits, logit_counts)])
            comparison = _comparison(expected, actual, atol=logits_tol[0], rtol=logits_tol[1])
            native = self.assert_frozen()
        except BaseException:
            self.restore_base()
            raise
        no_wrappers = all(type(getattr(parent, attr)) is nn.Linear for parent, attr in self._parents.values())
        return {
            "folded": True, "dtype": str(self.dtype), "device": str(self.device), "probe_input_tokens": list(map(len, rows)),
            "probe_logit_positions": logit_counts,
            "single_dense_no_routing": no_wrappers and native["adapter_parameters"] == 0,
            "layers": layers, "model_logits": comparison, "frozen": native, "factors_sha256": _factors_sha256(factors),
            "passes": comparison["elementwise_close"] and no_wrappers and all(
                layer["stored_equals_rounded"] and layer["layer_output"]["elementwise_close"]
                and layer["factor_addmm_check"]["elementwise_close"] for layer in layers.values()
            ),
            "dense_sha256": self.weight_fingerprint(),
        }

    def train_expert(self, examples, *, seed, steps, lr=1e-3, rank=4, alpha=8.0, batch_size=2):
        """Fit completion tokens only, releasing the adapter and restoring base after each expert."""
        if steps < 1 or batch_size < 1 or not math.isfinite(lr) or lr <= 0:
            raise ValueError("SFT needs positive steps, batch size and learning rate")
        encoded, data = [], []
        for example in examples:
            field = example.get if isinstance(example, Mapping) else lambda key, default=None: getattr(example, key, default)
            if field("split", "train") not in ("train", "train_a", "train_b"):
                raise ValueError("Only training examples may be passed to SFT")
            prompt = field("prompt")
            completion = field("completion", field("answer"))
            if not isinstance(prompt, str) or not prompt or not isinstance(completion, str) or not completion:
                raise ValueError("Each supervised example requires nonempty prompt and gold completion strings")
            ids, answer = self.encode_prompt(prompt), self.encode_completion(completion)
            encoded.append((ids, answer))
            data.append({"id": field("id"), "prompt_tokens": len(ids), "completion_tokens": len(answer)})
        if not encoded:
            raise ValueError("SFT needs at least one real_tasks training example")
        self.assert_pristine()
        started = perf_counter()
        params = self.start_adapter(seed=seed, rank=rank, alpha=alpha)
        initial = self.export_factors()
        initial_sha = _factors_sha256(initial)
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, foreach=False)
        rng = torch.Generator(device="cpu").manual_seed(seed + 1)
        order = []
        history = []
        try:
            for step in range(steps):
                while len(order) < batch_size:
                    order.extend(torch.randperm(len(encoded), generator=rng).tolist())
                batch, order = order[:batch_size], order[batch_size:]
                optimizer.zero_grad(set_to_none=True)
                logprobs = self.teacher_forcing_batch([encoded[i] for i in batch])
                loss = -torch.cat(logprobs).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite SFT loss at step {step}")
                loss.backward()
                self.assert_frozen()
                # Reduce on the execution device, then move only small audit vectors.
                norms = torch.stack([p.grad.detach().norm() for p in params]).cpu().tolist()
                if not all(map(math.isfinite, norms)):
                    raise RuntimeError(f"Nonfinite SFT gradients at step {step}")
                optimizer.step()
                history.append({
                    "step": step, "batch_indices": batch, "loss": loss.item(), "targets": {
                        name: {"a_grad_norm": norms[2 * i], "b_grad_norm": norms[2 * i + 1]}
                        for i, name in enumerate(self.target_names)
                    },
                })
            factors = self.export_factors()
            changed = {
                name: {
                    "a_changed": not torch.equal(pair.a, initial[name].a),
                    "b_changed": not torch.equal(pair.b, initial[name].b),
                    "a_update_norm": (pair.a - initial[name].a).norm().item(),
                    "b_update_norm": (pair.b - initial[name].b).norm().item(),
                }
                for name, pair in factors.items()
            }
            fold = self.finish_adapter(fold=True, probes=[encoded[0]])
        finally:
            self.restore_base()
        restored = self.assert_pristine()
        return ExpertResult(factors, {
            "seed": seed, "rank": rank, "alpha": alpha, "lr": lr, "batch_size": batch_size,
            "dtype": str(self.dtype), "adapter_dtype": "torch.float32", "device": str(self.device),
            "base_sha256": self.base_fingerprint, "initial_factors_sha256": initial_sha,
            "factors_sha256": _factors_sha256(factors), "distinct_training_examples": len(encoded),
            "examples": data, "steps": history, "updates": changed, "fold": fold, "restored": restored,
            "wall_seconds": perf_counter() - started,
        })
