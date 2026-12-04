"""Parameter-matched classifiers and evidence-driven compact recipe extraction."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Real

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .negative_synthesis import reject_training_teacher_call
from .primitives import CausalAttention, CausalDepthwiseConv, DeltaMatrixMemory, SelectiveSSM
from .resource_audit import audit_stream, check_stream_equivalence, parameter_activity


BRANCHES = ("attention", "ssm", "delta", "conv")
EDGES = ((0, 1), (1, 2), (2, 3), (3, 0))
STATIC = {
    "pure_bounded_attn": (("attention",), (1.0,)),
    "pure_mamba_ssm": (("ssm",), (1.0,)),
    "pure_delta_net": (("delta",), (1.0,)),
    "local_conv": (("conv",), (1.0,)),
    "unbounded_attention": (("attention",), (1.0,)),
}
ALIASES = {"erm": "super_operator", "negative_synthesis": "super_operator",
           "pure_local_conv": "local_conv", "unbounded_full_attention": "unbounded_attention",
           "superop_standard_erm": "super_operator", "superop_failure_negatives": "super_operator",
           "unbounded_full_attn_ref": "unbounded_attention"}
MODEL_NAMES = (*STATIC, "handcrafted_hybrid_3_1", "super_operator", "extracted_compact_operator")


@dataclass(frozen=True)
class ModelConfig:
    d_in: int
    num_classes: int | tuple[int, ...]
    d: int = 24
    layers: int = 4
    window: int = 8
    memory_dim: int = 8
    state_cap_bytes: int | None = None

    def __post_init__(self):
        dimensions = (self.d_in, self.d, self.layers, self.window, self.memory_dim, *self.class_counts)
        if not self.class_counts or any(type(n) is not int or n < 1 for n in dimensions):
            raise ValueError("model dimensions and class counts must be positive integers")
        if self.d < 2:
            raise ValueError("the normalized hidden width must be at least two")
        if self.state_cap_bytes is not None and (
            type(self.state_cap_bytes) is not int or self.state_cap_bytes < 1
        ):
            raise ValueError("state_cap_bytes must be a positive integer")

    @property
    def class_counts(self) -> tuple[int, ...]:
        return (self.num_classes,) if isinstance(self.num_classes, int) else tuple(self.num_classes)

    @property
    def branch_states(self) -> dict[str, int]:
        return {"attention": 2 * self.d * self.window, "ssm": self.d,
                "delta": self.memory_dim ** 2, "conv": 3 * self.d}

    @property
    def branch_compute(self) -> dict[str, int]:
        """Steady-state token arithmetic for each branch, without routing or FFN."""
        d, w, m = self.d, self.window, self.memory_dim
        return {"attention": 8 * d * d + (4 * d + 4) * w - 4 * d - 1,
                "ssm": 8 * d * d + 10 * d,
                "delta": 2 * d * (4 * m + 2) + 7 * m * m + 5 * m + 4,
                "conv": 8 * d}

    def cap_bytes(self, element_size: int = 4) -> int:
        return self.state_cap_bytes or element_size * sum(self.branch_states.values())


def _core_parameters(config: ModelConfig) -> dict[str, int]:
    d, m = config.d, config.memory_dim
    return {"attention": 4 * d * d + d, "ssm": 4 * d * d + 4 * d,
            "delta": (d + 1) * (3 * m + 2) + (m + 1) * d, "conv": 5 * d}


class MatchedFeedForward(nn.Module):
    """Use the full assigned budget in token-wise nonlinear computation."""

    def __init__(self, d: int, budget: int):
        super().__init__()
        width, remainder = divmod(budget, 2 * d + 1)
        self.up = nn.Linear(d, width)
        self.down = nn.Linear(width, d, bias=False)
        first = min(d, remainder)
        second = remainder - first
        self.tanh_gain = nn.Parameter(torch.zeros(first)) if first else None
        self.square_gain = nn.Parameter(torch.zeros(second)) if second else None

    @staticmethod
    def _increase_activation(h: Tensor, update: Tensor) -> Tensor:
        width = update.shape[-1]
        return torch.cat((h[..., :width] + update, h[..., width:]), dim=-1)

    def forward(self, x: Tensor) -> Tensor:
        reject_training_teacher_call(self, "forward")
        z = self.up(x)
        h = F.gelu(z)
        if self.tanh_gain is not None:
            h = self._increase_activation(h, self.tanh_gain * torch.tanh(z[..., :self.tanh_gain.numel()]))
        if self.square_gain is not None:
            z_part = z[..., :self.square_gain.numel()]
            h = self._increase_activation(h, self.square_gain * (z_part * z_part))
        return self.down(h)


class OperatorLayer(nn.Module):
    def __init__(self, config: ModelConfig, name: str, recipe: dict | None):
        super().__init__()
        self.input_norm = nn.LayerNorm(config.d)
        self.ffn_norm = nn.LayerNorm(config.d)
        self.dynamic = name == "super_operator"
        if self.dynamic:
            branches, self.mixture = BRANCHES, None
            self.router = nn.Linear(config.d, len(BRANCHES) - 1)
            self.edge_raw = nn.Parameter(torch.empty(len(EDGES)).uniform_(-0.2, 0.2))
            self.edges = EDGES
        elif recipe is None:
            branches, self.mixture = STATIC[name]
            self.edges = ()
        else:
            branches, self.mixture, self.edges = _recipe_layer(recipe)
        constructors = {
            "attention": lambda: CausalAttention(config.d, None if name == "unbounded_attention" else config.window),
            "ssm": lambda: SelectiveSSM(config.d),
            "delta": lambda: DeltaMatrixMemory(config.d, config.memory_dim),
            "conv": lambda: CausalDepthwiseConv(config.d),
        }
        self.branches = nn.ModuleDict({branch: constructors[branch]() for branch in branches})
        counts = _core_parameters(config)
        router_parameters = 3 * (config.d + 1) + len(EDGES)
        target = sum(counts.values()) + router_parameters + config.d * (2 * config.d + 1)
        allocated = sum(counts[branch] for branch in branches) + (router_parameters if self.dynamic else 0)
        self.ffn = MatchedFeedForward(config.d, target - allocated)

    def _mix(self, x: Tensor, y: tuple[Tensor, ...], evidence: bool):
        if self.dynamic:
            router_logits = self.router(x)
            weights = F.softmax(F.pad(router_logits, (0, 1)), dim=-1)
            values = torch.stack(y, dim=-2)
            mixed = (weights.unsqueeze(-1) * values).sum(-2)
            # The cyclic edge from i to i+1 multiplies the signed source and destination responses.
            next_values = torch.roll(values, -1, dims=-2)
            route_products = weights * torch.roll(weights, -1, dims=-1)
            coefficients = 0.25 * torch.tanh(self.edge_raw)
            edge_values = (route_products * coefficients).unsqueeze(-1) * torch.tanh(values) * next_values
            mixed = mixed + edge_values.sum(-2)
            details = None
            if evidence:
                details = {"route_weights": weights, "edge_strength": edge_values.abs().mean(dim=-1),
                           "edge_mix_coefficients": route_products * coefficients,
                           "branch_strength": values.abs().mean(dim=-1)}
            return mixed, details
        if len(y) == 1:
            return y[0], None
        mixed = self.mixture[0] * y[0] + self.mixture[1] * y[1]
        for src, dst, coefficient in self.edges:
            mixed = mixed + coefficient * torch.tanh(y[src]) * y[dst]
        return mixed, None

    def forward(self, x: Tensor, *, state: bool, evidence: bool):
        reject_training_teacher_call(self, "forward")
        h = self.input_norm(x)
        values, states = zip(*(branch(h, return_state=state) for branch in self.branches.values()))
        mixed, details = self._mix(h, values, evidence)
        x = x + mixed
        return x + self.ffn(self.ffn_norm(x)), states, details

    def step(self, x: Tensor, states):
        reject_training_teacher_call(self, "step")
        h = self.input_norm(x)
        branch_states = (None,) * len(self.branches) if states is None else states
        values, new_states = zip(*(branch.step(h, state) for branch, state in
                                   zip(self.branches.values(), branch_states, strict=True)))
        mixed, _ = self._mix(h, values, False)
        x = x + mixed
        return x + self.ffn(self.ffn_norm(x)), new_states


def _recipe_layer(recipe: dict):
    branches = tuple(recipe["branches"])
    weights = tuple(recipe["weights"])
    if len(branches) != 2 or len(set(branches)) != 2 or any(branch not in BRANCHES for branch in branches):
        raise ValueError("compact recipe must select two distinct known branches per layer")
    if len(weights) != len(branches) or any(not isinstance(w, Real) or not 0 < w < 1 for w in weights):
        raise ValueError("compact recipe weights must lie in (0, 1)")
    if not math.isclose(sum(weights), 1.0, abs_tol=1e-6):
        raise ValueError("compact recipe weights must sum to one")
    edges = []
    seen = set()
    for edge in recipe["edges"]:
        src, dst, coefficient = edge["source"], edge["destination"], edge["coefficient"]
        pair = (src, dst)
        if (pair in seen or src not in branches or dst not in branches or
            (BRANCHES.index(src), BRANCHES.index(dst)) not in EDGES or
            not isinstance(coefficient, Real) or not -0.25 <= coefficient <= 0.25):
            raise ValueError("compact residual must be a selected teacher edge with a finite coefficient")
        edges.append((branches.index(src), branches.index(dst), float(coefficient)))
        seen.add(pair)
    return branches, weights, tuple(edges)


class StateCapExceeded(RuntimeError):
    """The recurrent state budget was exceeded by at least one layer."""


class SequenceOperator(nn.Module):
    def __init__(self, name: str, config: ModelConfig, recipe: dict | None):
        super().__init__()
        self.name = name
        self.config = config
        self.bounded = name != "unbounded_attention"
        if name == "extracted_compact_operator":
            if recipe is None or recipe.get("version") != 1 or len(recipe["layers"]) != config.layers:
                raise ValueError("a version 1 compact recipe for every layer is required")
            layer_recipes = recipe["layers"]
        else:
            if recipe is not None:
                raise ValueError("a recipe applies only to extracted_compact_operator")
            layer_recipes = [None] * config.layers
        self.encoder = nn.Linear(config.d_in, config.d)
        names = [name] * config.layers
        if name == "handcrafted_hybrid_3_1":
            if config.layers % 4:
                raise ValueError("the static 3:1 hybrid requires a multiple of four layers")
            names = ["pure_mamba_ssm", "pure_mamba_ssm", "pure_mamba_ssm", "pure_bounded_attn"] * (config.layers // 4)
        self.layers = nn.ModuleList(OperatorLayer(config, layer_name, item)
                                   for layer_name, item in zip(names, layer_recipes, strict=True))
        self.final_norm = nn.LayerNorm(config.d)
        self.heads = nn.ModuleList(nn.Linear(config.d, n) for n in config.class_counts)
        self._state_elements = tuple(sum(config.branch_states[b] for b in layer.branches) for layer in self.layers)
        self._check_configured_cap(self.encoder.weight.element_size())

    @property
    def num_trainable_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def _check_configured_cap(self, element_size: int) -> None:
        ceiling = self.config.cap_bytes(element_size)
        if self.bounded and max(self._state_elements) * element_size > ceiling:
            raise StateCapExceeded(f"configured layer state exceeds {ceiling} bytes per example")

    def _logits(self, x: Tensor):
        h = self.final_norm(x)
        result = tuple(head(h) for head in self.heads)
        return result[0] if isinstance(self.config.num_classes, int) else result

    def _check_input(self, x: Tensor, rank: int):
        if x.ndim != rank or x.shape[-1] != self.config.d_in or min(x.shape[:-1]) < 1:
            raise ValueError(f"expected nonempty rank-{rank} features with width {self.config.d_in}")
        if x.dtype not in (torch.float32, torch.float64):
            raise ValueError("features must be float32 or float64")

    def _sequence(self, x: Tensor, *, state: bool, evidence: bool):
        self._check_input(x, 3)
        self._check_configured_cap(x.element_size())
        h = self.encoder(x)
        layer_states, layers = [], []
        for layer in self.layers:
            h, layer_state, layer_evidence = layer(h, state=state, evidence=evidence)
            layer_states.append(layer_state)
            if layer_evidence is not None:
                layers.append(layer_evidence)
        return self._logits(h), tuple(layer_states), layers

    def forward(self, x: Tensor, *, return_evidence: bool = False):
        reject_training_teacher_call(self, "forward")
        logits, _, layers = self._sequence(x, state=False, evidence=return_evidence)
        if not return_evidence:
            return logits
        scale = x.element_size() / self.config.cap_bytes(x.element_size())
        if layers:
            sizes = x.new_tensor([self.config.branch_states[branch] * scale for branch in BRANCHES])
            branch_compute = self.config.branch_compute
            total_compute = sum(branch_compute.values())
            costs = x.new_tensor([branch_compute[branch] / total_compute for branch in BRANCHES])
            mean_route = torch.stack([item["route_weights"].mean((0, 1)) for item in layers]).mean(0)
            soft_state_cost = (mean_route * sizes).sum()
            soft_compute_cost = (mean_route * costs).sum()
        else:
            soft_state_cost = x.new_tensor(sum(self._state_elements) * scale / len(self.layers))
            soft_compute_cost = x.new_tensor(0.0)
        return logits, {"layers": layers, "resource_cost": (soft_state_cost + soft_compute_cost) / 2,
                        "soft_state_cost": soft_state_cost, "soft_compute_cost": soft_compute_cost}

    def sequence_state(self, x: Tensor):
        reject_training_teacher_call(self, "sequence_state")
        logits, states, _ = self._sequence(x, state=True, evidence=False)
        return logits, states

    def step(self, x: Tensor, state=None):
        reject_training_teacher_call(self, "step")
        self._check_input(x, 2)
        self._check_configured_cap(x.element_size())
        h, new_states = self.encoder(x), []
        incoming = (None,) * len(self.layers) if state is None else state
        for layer, layer_state in zip(self.layers, incoming, strict=True):
            h, outgoing = layer.step(h, layer_state)
            new_states.append(outgoing)
        return self._logits(h), tuple(new_states)

    def stream(self, *, injection=None):
        """Prime with next(), then send individual [N,d_in] tokens for their logits."""
        reject_training_teacher_call(self, "stream")
        layer_states = None
        local_cache = {}
        token_index = 0
        token = yield
        while True:
            reject_training_teacher_call(self, "stream.send")
            with torch.inference_mode():
                logits, layer_states = self.step(token, layer_states)
            if injection is not None:
                secret = injection(self, layer_states, token_index)
                if secret is not None:
                    local_cache.update(secret)
                del secret
            token_index += 1
            del token
            # Yield from a pop so the suspended generator owns no transient logits tensor.
            output = [logits]
            del logits
            token = yield output.pop()


def build_model(name: str, config: ModelConfig, *, recipe: dict | None = None) -> SequenceOperator:
    name = ALIASES.get(name, name)
    if name not in MODEL_NAMES:
        raise ValueError(f"unknown sequence model {name!r}")
    return SequenceOperator(name, config, recipe)


@torch.no_grad()
def extract_recipe(frozen_teacher: SequenceOperator, training_features: Tensor | Iterable[Tensor]) -> dict:
    """Select two paths per layer with frozen, training-only routing and residual evidence."""
    if (frozen_teacher.name != "super_operator" or frozen_teacher.training or
            any(p.requires_grad for p in frozen_teacher.parameters())):
        raise ValueError("recipe evidence requires a frozen super operator in eval mode")
    batches = (training_features,) if isinstance(training_features, Tensor) else training_features
    keys = ("route_weights", "edge_strength", "edge_mix_coefficients", "branch_strength")
    sums = torch.zeros(frozen_teacher.config.layers, len(keys), len(BRANCHES), dtype=torch.float64)
    total_tokens = 0
    for features in batches:
        _, evidence = frozen_teacher(features, return_evidence=True)
        for layer_idx, layer in enumerate(evidence["layers"]):
            for key_idx, key in enumerate(keys):
                sums[layer_idx, key_idx] += layer[key].sum((0, 1), dtype=torch.float64).cpu()
        total_tokens += features.shape[0] * features.shape[1]
    if total_tokens == 0:
        raise ValueError("recipe extraction requires at least one training token")
    result = []
    for route, edge_effect, coefficients, branch_strength in (sums / total_tokens).tolist():
        evidence_scale = sum(branch_strength) + 1e-12
        candidates = []
        for a in range(len(BRANCHES)):
            for b in range(a + 1, len(BRANCHES)):
                edge_ids = [i for i, (src, dst) in enumerate(EDGES) if {src, dst} == {a, b}]
                bonus = min(0.10, sum(edge_effect[i] for i in edge_ids) / evidence_scale)
                candidates.append((route[a] + route[b] + bonus, (a, b), edge_ids))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        _, chosen, edge_ids = candidates[0]
        total_weight = sum(route[i] for i in chosen)
        result.append({
            "branches": [BRANCHES[i] for i in chosen],
            "weights": [route[i] / total_weight for i in chosen],
            "edges": [{"source": BRANCHES[EDGES[i][0]], "destination": BRANCHES[EDGES[i][1]],
                       "coefficient": coefficients[i], "mean_abs_contribution": edge_effect[i]}
                      for i in edge_ids],
            "mean_route": dict(zip(BRANCHES, route)),
            "pair_scores": {f"{BRANCHES[a]}+{BRANCHES[b]}": score for score, (a, b), _ in candidates},
        })
    return {"version": 1, "training_tokens": total_tokens, "layers": result,
            "selection": "top two by frozen mean route mass plus capped normalized mean absolute cross-edge contribution",
            "weight_source": "renormalized mean route mass and mean signed cross-edge mixing coefficient"}


