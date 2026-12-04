"""FP32 small-LM baselines with real optimizer steps and inspectable state."""

import math
from collections import ChainMap, defaultdict
from collections.abc import Mapping

import torch
from torch import nn


BASELINE_NAMES = (
    "adamw_fp32",
    "lion_fp32",
    "adafactor_factored",
    "adam_mini_block",
    "muon_adamw_hybrid",
)

_EMBEDDING_NAMES = {
    "embed", "emb", "embd", "embedding", "embeddings", "embed_tokens",
    "embed_positions", "token_emb", "token_embedding", "token_embeddings",
    "tok_emb", "tok_embed", "tok_embeddings", "word_embeddings", "wte",
    "pos_emb", "pos_embedding", "position_emb", "position_embedding",
    "position_embeddings", "pos_embed", "wpe",
}
_OUTPUT_NAMES = {
    "head", "lm_head", "output_head", "output", "output_projection", "unembed",
    "unembedding", "out_head", "readout", "logit_head", "logits", "classifier",
    "vocab_head", "vocab_proj", "vocab_projection", "output_layer",
}
_QUERY_NAMES = {"q", "wq", "query", "q_proj", "query_proj"}
_KEY_NAMES = {"k", "wk", "key", "k_proj", "key_proj"}
_FUSED_QKV_NAMES = {"qkv", "qkv_proj", "query_key_value", "in_proj_weight"}
_MUON_NS_STEPS = 5
_MUON_ADAMW_LR_RATIO = 1.0


def _named_parameters(source):
    if isinstance(source, nn.Module):
        entries = source.named_parameters()
    elif isinstance(source, Mapping):
        entries = source.items()
    else:
        entries = source

    seen = set()
    result = []
    for name, parameter in entries:
        if not isinstance(name, str) or not isinstance(parameter, nn.Parameter):
            raise TypeError("Expected a module or (name, torch.nn.Parameter) pairs")
        if id(parameter) in seen or not parameter.requires_grad:
            continue
        if parameter.dtype != torch.float32:
            raise ValueError(f"Optimizer Lab baselines require FP32 parameters: {name}")
        result.append((name, parameter))
        seen.add(id(parameter))
    if not result:
        raise ValueError("No trainable parameters for the optimizer baseline")
    return result


def _embedding_or_output(name, parameter, special_ids):
    if id(parameter) in special_ids:
        return True
    parts = name.lower().split(".")
    for part in parts:
        if part in _EMBEDDING_NAMES or "embedding" in part:
            return True
    # An internal attention `out_proj` is a hidden matrix. Recognize this
    # ambiguous name as an output head only when it is at the model root.
    if any(part in _OUTPUT_NAMES - {"output", "output_projection"} for part in parts):
        return True
    return bool(set(parts[-2:]) & {"output", "output_projection", "out_proj"}) and (
        len(parts) <= 2 or all(part in {"module", "model", "transformer"} for part in parts[:-2])
    )


def _special_parameter_ids(model):
    if not isinstance(model, nn.Module):
        return set()
    modules = [module for module in model.modules() if isinstance(module, nn.Embedding)]
    for getter_name in ("get_input_embeddings", "get_output_embeddings"):
        getter = getattr(model, getter_name, None)
        if callable(getter):
            module = getter()
            if isinstance(module, nn.Module):
                modules.append(module)
    return {id(parameter) for module in modules for parameter in module.parameters()}


def _moment_block_count(model, name, parameter):
    if parameter.ndim != 2 or not isinstance(model, nn.Module):
        return 1
    parent_name, _, leaf_name = name.rpartition(".")
    projection = parent_name.rsplit(".", 1)[-1].lower()
    fused = projection in _FUSED_QKV_NAMES or leaf_name.lower() in _FUSED_QKV_NAMES
    if not fused and projection not in _QUERY_NAMES | _KEY_NAMES:
        return 1

    attention_name = parent_name if leaf_name.lower() in _FUSED_QKV_NAMES else parent_name.rpartition(".")[0]
    attention = model.get_submodule(attention_name)
    settings = (attention, getattr(model, "config", None), model)
    attrs = ("num_heads", "num_attention_heads", "n_heads", "n_head", "heads")
    if projection in _KEY_NAMES:
        attrs = ("num_key_value_heads", "n_kv_heads", "kv_heads") + attrs
    # For a contiguous [Q; K; V] matrix in standard multi-head attention,
    # each projection's heads occupy consecutive and equally sized row blocks.
    if fused and parameter.shape[0] != 3 * parameter.shape[1]:
        return 1
    for attr in attrs:
        for setting in settings:
            count = getattr(setting, attr, None)
            if isinstance(count, int) and 0 < count <= parameter.shape[0]:
                count *= 3 if fused else 1
                return count if parameter.shape[0] % count == 0 else 1
    return 1


class _Lion(torch.optim.Optimizer):
    def __init__(self, parameters, lr, weight_decay):
        super().__init__(parameters, dict(lr=lr, weight_decay=weight_decay, betas=(0.9, 0.99)))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, decay = group["lr"], group["weight_decay"]
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.layout != torch.strided:
                    raise RuntimeError("Lion requires dense gradients")
                state = self.state[parameter]
                if not state:
                    state["exp_avg"] = torch.zeros_like(parameter)
                average = state["exp_avg"]
                update = average.lerp(gradient, 1.0 - beta1).sign_()
                parameter.mul_(1.0 - lr * decay).add_(update, alpha=-lr)
                average.lerp_(gradient, 1.0 - beta2)
        return loss


class _AdamMini(torch.optim.Optimizer):
    def __init__(self, parameter_groups, lr, weight_decay):
        defaults = dict(lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999), eps=1e-8)
        super().__init__(parameter_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, decay = group["lr"], group["weight_decay"]
            beta1, beta2 = group["betas"]
            eps, block_count = group["eps"], group["block_count"]
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None or parameter.numel() == 0:
                    continue
                if gradient.layout != torch.strided:
                    raise RuntimeError("Adam-mini requires dense gradients")
                state = self.state[parameter]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(parameter)
                    state["exp_avg_sq"] = (
                        torch.zeros_like(parameter) if block_count is None
                        else parameter.new_zeros((block_count, 1))
                    )
                state["step"] += 1
                step = state["step"]
                first, second = state["exp_avg"], state["exp_avg_sq"]
                first.lerp_(gradient, 1.0 - beta1)
                if block_count is None:
                    second.mul_(beta2).addcmul_(gradient, gradient, value=1.0 - beta2)
                    numerator = first
                else:
                    mean_square = gradient.reshape(block_count, -1).square().mean(1, keepdim=True)
                    second.lerp_(mean_square, 1.0 - beta2)
                    numerator = first.reshape(block_count, -1)
                denominator = second.sqrt().div_(math.sqrt(1.0 - beta2**step)).add_(eps)
                update = numerator.div(denominator).reshape_as(parameter)
                parameter.mul_(1.0 - lr * decay).add_(update, alpha=-lr / (1.0 - beta1**step))
        return loss


class _ChildState(ChainMap):
    def __getitem__(self, parameter):
        # Probing a different child's defaultdict must not insert empty state.
        for state in self.maps:
            if parameter in state:
                return state[parameter]
        raise KeyError(parameter)


class _MuonAdamW(torch.optim.Optimizer):
    """Expose both child optimizers through the standard param-group and state APIs."""

    def __init__(self, muon_parameters, adamw_parameters, lr, weight_decay):
        self.ns_steps = _MUON_NS_STEPS
        self.muon_to_adamw_lr_ratio = _MUON_ADAMW_LR_RATIO
        self.muon = None
        self.adamw = None
        if muon_parameters:
            self.muon = torch.optim.Muon(
                [{"params": muon_parameters, "algorithm": "muon"}],
                lr=lr * self.muon_to_adamw_lr_ratio, weight_decay=weight_decay,
                ns_steps=self.ns_steps, adjust_lr_fn="match_rms_adamw",
            )
        if adamw_parameters:
            self.adamw = torch.optim.AdamW(
                [{"params": adamw_parameters, "algorithm": "adamw"}],
                lr=lr, weight_decay=weight_decay, foreach=False, fused=False,
            )
        children = tuple(child for child in (self.muon, self.adamw) if child is not None)
        groups = [dict(group) for child in children for group in child.param_groups]
        super().__init__(groups, dict(lr=lr, weight_decay=weight_decay))
        self._children = children
        self._bind_children(self.state)

    def _bind_children(self, loaded_state):
        for child in self._children:
            algorithm = "muon" if child is self.muon else "adamw"
            child.param_groups = [group for group in self.param_groups if group["algorithm"] == algorithm]
            child.state = defaultdict(dict, {
                parameter: loaded_state[parameter]
                for group in child.param_groups for parameter in group["params"]
                if parameter in loaded_state
            })
        self.state = _ChildState(*(child.state for child in self._children))

    def add_param_group(self, param_group):
        if hasattr(self, "_children"):
            raise ValueError("Muon hybrid routing is fixed when the optimizer is constructed")
        super().add_param_group(param_group)

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self._bind_children(self.state)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for child in self._children:
            child.step()
        return loss


def build_baseline(name, model_or_named_parameters, lr, *, weight_decay=0.01):
    """Build a Torch optimizer using FP32 model weights and FP32 state.

    Adafactor uses the Torch convention ``min(lr, step**-0.5)`` scaled by
    parameter RMS (with the standard floor). Its LR has different units
    from AdamW and should be tuned on its own grid.

    Pass the module to use attention-head metadata for Adam-mini and to
    recognize embeddings even when their parameter names are unconventional.
    """
    if name not in BASELINE_NAMES:
        raise ValueError(f"Unknown baseline {name!r}. Expected one of {BASELINE_NAMES}")
    lr, weight_decay = float(lr), float(weight_decay)
    if not all(math.isfinite(value) and value >= 0 for value in (lr, weight_decay)):
        raise ValueError("Learning rate and weight decay must be finite and nonnegative")
    source = model_or_named_parameters
    parameters = _named_parameters(source)
    if name == "adamw_fp32":
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay, foreach=False, fused=False)
    if name == "lion_fp32":
        return _Lion(parameters, lr, weight_decay)
    if name == "adafactor_factored":
        return torch.optim.Adafactor(parameters, lr=lr, weight_decay=weight_decay, foreach=False)

    special_ids = _special_parameter_ids(source)
    if name == "adam_mini_block":
        by_block_count = defaultdict(list)
        for parameter_name, parameter in parameters:
            special = _embedding_or_output(parameter_name, parameter, special_ids)
            blocks = None if special else _moment_block_count(source, parameter_name, parameter)
            by_block_count[blocks].append((parameter_name, parameter))
        groups = [dict(params=items, block_count=blocks) for blocks, items in by_block_count.items()]
        return _AdamMini(groups, lr, weight_decay)

    muon_parameters, adamw_parameters = [], []
    for parameter_name, parameter in parameters:
        pair = (parameter_name, parameter)
        if parameter.ndim == 2 and min(parameter.shape) > 0 and not _embedding_or_output(
            parameter_name, parameter, special_ids
        ):
            muon_parameters.append(pair)
        else:
            adamw_parameters.append(pair)
    return _MuonAdamW(muon_parameters, adamw_parameters, lr, weight_decay)
