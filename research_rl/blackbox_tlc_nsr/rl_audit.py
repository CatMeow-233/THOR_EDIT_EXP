"""Read-only access to this checkout's production PPO tensor kernels."""

from __future__ import annotations

import ast
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import torch

from research_rl.trainers.rl_common import group_deviation_signal


_ROOT = Path(__file__).resolve().parents[2]
_CORE = "verl/trainer/ppo/core_algos.py"
_MASKS = "verl/utils/torch_functional.py"
_RESEARCH = "research_rl/trainers/rl_common.py"


def _load_functions(relative_path, names, namespace):
    # The numerical functions only need torch. Loading these unchanged definitions avoids
    # importing the distributed trainer's pandas/TensorDict/Ray stack on the offline host.
    path = _ROOT / relative_path
    raw = path.read_bytes()
    tree = ast.parse(raw, filename=str(path))
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    selected = [functions[name] for name in names]
    module = ast.Module(body=selected, type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)
    evidence = {
        "source": relative_path,
        "sha256": sha256(raw).hexdigest(),
        "functions": {node.name: node.lineno for node in selected},
    }
    return SimpleNamespace(**{name: namespace[name] for name in names}), evidence


@lru_cache(maxsize=1)
def production_kernels():
    masks, mask_evidence = _load_functions(_MASKS, ("masked_mean",), {"torch": torch})
    names = (
        "compute_grpo_outcome_advantage",
        "compute_rloo_outcome_advantage",
        "agg_loss",
        "compute_policy_loss",
        "kl_penalty",
    )
    core, core_evidence = _load_functions(
        _CORE, names, {"torch": torch, "defaultdict": defaultdict, "verl_F": masks}
    )
    research_evidence = {
        "source": _RESEARCH,
        "sha256": sha256((_ROOT / _RESEARCH).read_bytes()).hexdigest(),
        "functions": {group_deviation_signal.__name__: group_deviation_signal.__code__.co_firstlineno},
    }
    evidence = {
        "loading": "ResearchRL direct import; unchanged veRL tensor definitions loaded from local source",
        "reason": "the requested offline Python lacks TRL/Accelerate and distributed veRL dependencies",
        "research_rl_adapters_reviewed": [
            "research_rl/trainers/grpo_adapter.py::ResearchGRPOTrainer",
            "research_rl/trainers/rloo_adapter.py::ResearchRLOOTrainer",
        ],
        "research_rl_adapter_constructed": False,
        "sources": [research_evidence, core_evidence, mask_evidence],
        "grpo_std_epsilon": 1e-4,
        "ppo_aggregation": "token-mean",
        "ppo_dual_clip": "disabled",
        "rloo_usage": "diagnostic only (the protocol has no RLOO arm)",
        "kl_estimator": "veRL low_var_kl, clipped k3 on sampled tokens",
    }
    return core, evidence


def group_advantages(rewards, draws):
    """Call the real GRPO/RLOO estimators with stable Python group identifiers."""
    if draws < 2 or rewards.ndim != 1 or rewards.numel() % draws:
        raise ValueError("rewards must be flat and form complete groups of at least two")
    core, _ = production_kernels()
    # The production driver passes Python/NumPy IDs. Scalar Torch objects hash by
    # identity, so passing a tensor of group IDs would make every group a singleton.
    index = [position // draws for position in range(rewards.numel())]
    scores = rewards.detach().to(device="cpu", dtype=torch.float32)[:, None]
    mask = torch.ones_like(scores)
    grpo, _ = core.compute_grpo_outcome_advantage(scores, mask, index, epsilon=1e-4)
    rloo, _ = core.compute_rloo_outcome_advantage(scores, mask, index)
    has_signal = group_deviation_signal(scores[:, 0].contiguous(), draws)
    return grpo[:, 0].masked_fill(~has_signal, 0.0), rloo[:, 0].masked_fill(~has_signal, 0.0)
