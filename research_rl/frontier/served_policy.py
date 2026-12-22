"""The served bf16 policy: lag diagnostics, a draw-once dither and a hashed bf16 export.

Problem
-------
With fp32 parameters and a bf16 forward (``TrainingArguments(bf16=True)``), autocast casts the
weights of every matrix product with round-to-nearest (RN) in *every* forward: loss, backward and
Transformers ``generate``. The policy that samples and is differentiated is ``q_t = RN(m_t)``, not
the fp32 weights ``m_t`` that the optimizer updates. A released checkpoint lies on the bf16 grid,
so ``q_t`` does not move until the accumulated update passes half a grid cell (≈ ``|w|/256``). At
RL learning rates that takes many steps, and the trainer/sampler ratio cannot show it because both
sides are functions of ``q_t`` (arXiv:2610.41073v1, 2026-10-29).

What comes from the papers
--------------------------
* arXiv:2610.41073v1: the lag, the hidden ratio ``rho = pi_m / pi_q`` with its per-token ESS (eqs.
  4-5, :func:`hidden_ratio_stats`), stochastic rounding (SR) of the export (sec. 5).
* arXiv:2611.39082v1 (2026-11-28), eq. 5 and Alg. 1: add ``o = (r - 1/2) s(w)``, r ~ U[0, 1), once
  to each fp32 weight at load, ``s(w) = 2**(floor(log2|w|) - 7)``, and train as usual. For a
  *fixed* update d independent of o, RN(w + o + d) then has the law of SR(w + d), so no update is
  withheld in expectation, and every use of the weights sees the same ``q_t``. :func:`dither`.

Our adaptation
--------------
* Only weights and biases of ``nn.Linear`` and of the Transformers ``Conv1D`` (GPT-2) are treated.
  Autocast leaves norm and embedding weights in fp32. It acts on operations, not on module classes,
  so raw parameters passed to ``F.linear`` (MoE routers and experts) may be rounded too. These are
  not treated but reported: :func:`unclassified_parameters`, a warning and a field in the records.
  Zeros, frozen parameters and masked elements keep their bits.
* The offset is drawn on the fp32 lattice inside the cell, without its two end points, so RN(w + o)
  equals w exactly for every bf16 w. At a power of two the cell on the side toward zero is half as
  wide; adding the integer to the bit pattern halves the offset there automatically. The price is
  an absolute error of about 2**-16 in the SR probabilities: an update of k fp32 lattice units
  (k/65536 of a cell) moves the served value with probability k/65535 if the bf16 mantissa is odd
  and (k-1)/65535 if it is even (the tie rounds back). Relative to the probability this is large
  only for tiny updates: -10% at k = 10, -0.15% at a hundredth of a cell.
* ``realised_share`` = <q_t - q_0, m_t - m_0> / ||m_t - m_0||² is our own summary, not the papers'.
* The hash of the exported files, and the flag that refuses a second dither.

Task vectors, priors and displacement
-------------------------------------
The dither moves m_0 by up to half a bf16 cell, often far more than one training step. Therefore:

* compute task vectors and any other difference to the base *before* dithering, or against the
  untouched base state dict. ``TaskVector.from_models(expert, dithered_model)`` contains the offset;
* ``P2PriorRule.materialize`` / ``TaskVectorPrior.apply_to`` rewrite W = B + Σ α τ and erase the
  dither: call them first. The dithered model then satisfies W = (B + o) + Σ α τ, and the rule's
  updates are unaffected (they are increments);
* displacement is ``m_t - m_0`` with the *dithered* m_0 (what :class:`ServedLagProbe` and
  ``DisplacementLedger`` use). If w was on the bf16 grid, ``m_0.to(bf16)`` gives w back.

Limits
------
* The SR law assumes an update that does not depend on the offset (in training it does, through the
  gradients) and a locally uniform grid (crossing a power of two is a second-order error).
* A tied embedding/lm_head tensor is dithered once, because lm_head rounds it. The embedding
  lookup is not autocast, so it sees the offset (listed in ``tied_outside_linear``).
* A sampler that holds a full bf16 copy (vLLM, ``model.to(bf16)``) also rounds norms and embeddings;
  these are not dithered. Use ``scope="all"`` in the probe to see their lag.
* The unclassified parameters above are neither dithered nor probed with ``scope="linear"``.
* HF does not reload ``config.json`` on resume. Pass :class:`ServedDitherCallback` (or
  :class:`ServedLagCallback`, which also restores the record) to *every* resume of a dithered run;
  otherwise later checkpoints have no flag in ``config.json``, only in ``trainer_state.json``.
* ``record.json`` gets the dither record (``precision.served_dither``) when ``train()`` ends or fails;
  before that read ``dither_record(model)``.
* Parameters *stored* in bf16 need ``HookedOptimizer(master_weights=True, write_rounding="stochastic")``.
* No claim about model quality. In 2611.39082v1 (Table 4) nearest rounding with twice the learning
  rate beat both unbiased rules, so any gain must be compared with a tuned learning rate.
* NOT_TESTED: GPU, DDP, vLLM, real checkpoints. FSDP/ZeRO shards are refused. A module that runs its
  Linear layers with autocast disabled is not detected. PEFT adapter checkpoints do not store the
  base config, so there only the callback state (``trainer_state.json``) carries the flag. With few
  trainable elements (LoRA) ``realised_share`` is noisy.
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from torch import nn
from transformers import PreTrainedConfig, TrainerCallback
from transformers.pytorch_utils import Conv1D
from transformers.trainer_callback import ExportableState

from research_rl.models.model_interface import fingerprint
from research_rl.models.parameter_mask import MaskError, ParameterMask
from research_rl.optim.optimizer_wrapper import unwrap_hooked
from research_rl.optim.precision import ROUNDING_MODES, is_low_precision, round_to, rounding_generator
from research_rl.optim.update_interface import MaskRule

DITHER_KEY = "research_rl_dither"  # attribute of model.config (saved in config.json) or of the module
EXPORT_MANIFEST = "research_rl_export.json"

# "Steps" reserved for rounding_generator, so that these draws never share bits with each other or
# with the per-step draws of HookedOptimizer under the same seed.
_DITHER_STEP = -1
_EXPORT_STEP = -2
_HALF_CELL = 1 << 15  # half a bf16 cell in units of the fp32 lattice


# ============================================================================ which parameters
def linear_parameters(model: nn.Module) -> dict[str, nn.Parameter]:
    """Trainable parameters of ``nn.Linear`` and Transformers ``Conv1D`` modules, by ``named_parameters`` name.

    bf16 autocast rounds all of these. It may round others: :func:`unclassified_parameters`. Tied
    tensors appear once. Sharded parameters (FSDP, ZeRO-3) raise ``ValueError``.
    """
    used: set[int] = set()
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            shape = (module.out_features, module.in_features)
        elif isinstance(module, Conv1D):
            shape = (module.nx, module.nf)
        else:
            continue
        w = module._parameters.get("weight")
        if w is not None and w.requires_grad and (tuple(w.shape) != shape or hasattr(w, "placements")):
            raise ValueError(f"{name}.weight looks sharded (shape {tuple(w.shape)}); not supported")
        used |= {id(p) for p in module._parameters.values() if p is not None and p.requires_grad}
    return {n: p for n, p in model.named_parameters() if id(p) in used}


def unclassified_parameters(model: nn.Module) -> dict[str, nn.Parameter]:
    """Trainable parameters with two or more dimensions outside linear and embedding modules.

    Autocast rounds them if the module passes them to a matrix product or convolution (e.g. the
    routers of Mixtral and Qwen3-MoE, and their experts in some implementations). The module class
    does not tell, so they are reported instead of guessed.
    """
    known = {id(p) for p in linear_parameters(model).values()}
    known |= {id(p) for m in model.modules() if isinstance(m, nn.Embedding) for p in m.parameters()}
    return {
        n: p
        for n, p in model.named_parameters()
        if p.requires_grad and p.is_floating_point() and p.ndim >= 2 and id(p) not in known
    }


def _warn_unclassified(names: list[str], what: str) -> None:
    if names:
        warnings.warn(
            f"{len(names)} trainable parameters outside nn.Linear/Conv1D/nn.Embedding are not {what}, although "
            f"bf16 autocast may round them: {names[:5]}{' ...' if len(names) > 5 else ''}",
            UserWarning,
            stacklevel=3,
        )


def _master(optimizer: Any, p: torch.Tensor) -> torch.Tensor | None:
    hooked = unwrap_hooked(optimizer)
    return None if hooked is None else hooked.master_of(p)


# ================================================================================= diagnostics
def served_change_frac(q: torch.Tensor, q_prev: torch.Tensor) -> float:
    """Fraction of elements whose served value changed between two exports (NaN to NaN is no change)."""
    return float(((q != q_prev) & ~(q.isnan() & q_prev.isnan())).double().mean())


def realised_share(q: torch.Tensor, q0: torch.Tensor, m: torch.Tensor, m0: torch.Tensor) -> float:
    """<q - q0, m - m0> / ||m - m0||²: the part of the master's movement that is served.

    About 1 for an unbiased export, 0 while every update is hidden by rounding. NaN if m == m0 or if
    an input is not finite. Our own summary, not from the papers. On few elements it is noisy.
    """
    dq, dm = q.double() - q0.double(), m.double() - m0.double()
    denom = float((dm * dm).sum())
    return float((dq * dm).sum()) / denom if denom else math.nan


def hidden_ratio_stats(
    logp_master: torch.Tensor, logp_served: torch.Tensor, mask: torch.Tensor | None = None
) -> dict[str, float]:
    """Mean |log rho| and ESS/N of rho_i = pi_master(y_i) / pi_served(y_i) (2610.41073v1, eqs. 4-5).

    Pass the per-token log-probabilities of one fixed probe batch, computed without autocast
    (master) and under bf16 autocast (served). The first forward also has fp32 activations, so the
    result includes that numerical noise; take the value at step 0 as its floor.
    """
    if logp_master.shape != logp_served.shape:
        raise ValueError("logp_master and logp_served must have the same shape")
    log_rho = logp_master.double() - logp_served.double()
    log_rho = log_rho[mask.bool()] if mask is not None else log_rho.reshape(-1)
    if log_rho.numel() == 0:
        raise ValueError("no response tokens in the probe batch")
    log_ess = 2 * torch.logsumexp(log_rho, 0) - torch.logsumexp(2 * log_rho, 0)
    return {
        "mean_abs_log_ratio": float(log_rho.abs().mean()),
        "ess_per_token": float(torch.exp(log_ess)) / log_rho.numel(),
    }


class ServedLagProbe:
    """Compares master and served values on a fixed random subset of about ``num_elements`` elements.

    ``scope="linear"``: the parameters of :func:`linear_parameters`, for a bf16 autocast forward;
    trainable elements it leaves out although autocast may round them are warned about and counted
    in ``unclassified_frac`` (their share of all trainable elements). ``scope="all"``: every trainable parameter, for a sampler that holds a full bf16 copy. For fp32
    parameters the served value is ``p.to(bf16)``. For parameters stored in bf16/fp16 it is ``p``
    itself and the master is read from ``optimizer`` (a ``HookedOptimizer`` with master weights);
    without masters there is nothing to compare and the constructor raises.

    The baseline (m_0, q_0) is the state at construction. Cost: one fp32 and two served values per
    probed element, and one indexed read per measurement.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        optimizer: Any = None,
        num_elements: int = 1_000_000,
        seed: int = 0,
        scope: str = "linear",
    ) -> None:
        if scope not in ("linear", "all"):
            raise ValueError(f"scope must be 'linear' or 'all', got {scope!r}")
        if num_elements < 1:
            raise ValueError("num_elements must be >= 1")
        linear = linear_parameters(model)  # also refuses shards when scope="all"
        params = linear if scope == "linear" else dict(model.named_parameters())
        self._optimizer = optimizer
        self._params = [p for p in params.values() if p.requires_grad and p.is_floating_point()]
        low = [p for p in self._params if is_low_precision(p.dtype) and _master(optimizer, p) is None]
        if low:
            raise ValueError(
                f"{len(low)} probed parameters are stored in {low[0].dtype} without fp32 masters: updates are "
                "rounded away inside the optimizer and there is no master to compare with. Use master_weights=True."
            )
        total = sum(p.numel() for p in self._params)
        if total == 0:
            raise ValueError(f"no trainable parameter in scope {scope!r}")
        missed = unclassified_parameters(model) if scope == "linear" else {}
        _warn_unclassified(list(missed), "probed")
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.unclassified_frac = sum(p.numel() for p in missed.values()) / trainable
        if total <= num_elements:
            chosen = torch.arange(total)
        else:  # with replacement, duplicates dropped: at most num_elements, no O(total) permutation
            gen = torch.Generator().manual_seed(seed)
            chosen = torch.randint(total, (num_elements,), generator=gen).unique()
        self._index: list[torch.Tensor] = []
        start = 0
        for p in self._params:
            inside = chosen[(chosen >= start) & (chosen < start + p.numel())] - start
            self._index.append(inside.to(p.device))
            start += p.numel()
        self.num_elements = int(chosen.numel())
        self.m0, self.q0 = self.read()
        self.q_prev = self.q0

    @torch.no_grad()
    def read(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(master, served) values of the probed elements, on CPU."""
        masters, served = [], []
        for p, idx in zip(self._params, self._index):
            values = p.detach().reshape(-1)[idx]
            if is_low_precision(p.dtype):
                source = _master(self._optimizer, p)
                assert source is not None
                masters.append(source.reshape(-1)[idx].cpu())
                served.append(values.float().cpu())
            else:
                masters.append(values.cpu())
                served.append(values.to(torch.bfloat16).float().cpu())
        return torch.cat(masters), torch.cat(served)

    def mark(self) -> None:
        """Make the current served values the reference q_{t-1} of the next :meth:`measure`."""
        self.q_prev = self.read()[1]

    def measure(self) -> dict[str, float]:
        """``served_change_frac`` since the last mark/measure, ``realised_share`` since the baseline.

        ``nonfinite`` counts the probed elements whose master or served value is NaN or infinite; if
        there are any, the share is NaN.
        """
        m, q = self.read()
        out = {
            "served_change_frac": served_change_frac(q, self.q_prev),
            "realised_share": realised_share(q, self.q0, m, self.m0),
            "nonfinite": int((~(m.isfinite() & q.isfinite())).sum()),
        }
        self.q_prev = q
        return out


class ServedLagCallback(TrainerCallback):
    """Runs a :class:`ServedLagProbe` every ``every`` optimizer steps (read-only, opt-in).

    ``served_change_frac`` is the change made by that one optimizer step. The metrics are appended to
    ``history`` and to ``state.log_history`` (hence ``trainer_state.json``) under ``served/``; they do
    not go to W&B-style reporters. The baseline is taken at the first step of each ``train()`` call,
    after any dither. After a resume it is the resumed state, not step 0:
    ``served/steps_since_baseline`` says so. An undefined share is left out: no movement, or NaN/inf
    weights, which ``served/nonfinite`` counts. A ``UserWarning`` is given once for a share below
    ``warn_below`` and once for non-finite weights.

    ``scope="linear"`` describes an autocast forward, so fp32 parameters with ``bf16=False`` are
    refused; use ``scope="all"`` for an external sampler that holds a bf16 copy. On resume the
    dither record of the checkpoint, if any, is put back on the model.
    """

    def __init__(
        self,
        every: int = 10,
        *,
        num_elements: int = 1_000_000,
        seed: int = 0,
        scope: str = "linear",
        warn_below: float = 0.5,
    ) -> None:
        if every < 1:
            raise ValueError("every must be >= 1")
        self.every = every
        self.warn_below = warn_below
        self._probe_args: dict[str, Any] = {"num_elements": num_elements, "seed": seed, "scope": scope}
        self.probe: ServedLagProbe | None = None
        self._baseline_step = 0
        self._warned: set[str] = set()
        self.history: list[dict[str, float]] = []

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.probe = None
        model = kwargs["model"]
        record = _saved_record(state.stateful_callbacks) if int(state.global_step) > 0 else None
        if record is not None:
            _set_dither_record(model, record)
        fp32 = [n for n, p in linear_parameters(model).items() if not is_low_precision(p.dtype)]
        if self._probe_args["scope"] == "linear" and fp32 and not args.bf16:
            raise ValueError(
                "ServedLagCallback(scope='linear') needs bf16=True: without bf16 autocast the fp32 weights are "
                "served as they are. For an external sampler that holds a bf16 copy use scope='all'."
            )

    def _warn_once(self, key: str, message: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            warnings.warn(message, UserWarning, stacklevel=3)

    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if self.probe is None:
            self.probe = ServedLagProbe(
                kwargs["model"], optimizer=kwargs.get("optimizer"), **self._probe_args
            )
            self._baseline_step = int(state.global_step)
        elif (state.global_step + 1) % self.every == 0:
            self.probe.mark()

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if self.probe is None or state.global_step % self.every != 0:
            return
        values = self.probe.measure()
        metrics = {f"served/{k}": v for k, v in values.items() if math.isfinite(v)}
        metrics["served/unclassified_frac"] = self.probe.unclassified_frac
        metrics["served/steps_since_baseline"] = int(state.global_step) - self._baseline_step
        self.history.append({**metrics, "step": int(state.global_step)})
        state.log_history.append(dict(self.history[-1]))
        if values["nonfinite"]:
            self._warn_once(
                "nonfinite",
                f"{values['nonfinite']} of {self.probe.num_elements} probed weights are NaN or infinite, "
                "realised_share is undefined",
            )
        if values["realised_share"] < self.warn_below:
            where, options = "bf16 weights that are sampled and differentiated", "ServedDitherCallback, "
            if self._probe_args["scope"] == "all":
                where, options = "bf16 copy that an external sampler would hold", ""
            self._warn_once(
                "lag",
                f"served policy lag: only {values['realised_share']:.0%} of the weight movement reaches the {where}. "
                f"Options: {options}a larger learning rate, or for parameters stored in bf16 master_weights=True "
                "with write_rounding='stochastic'.",
            )


# ============================================================================ draw-once dither
def dither(w: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """fp32 ``w`` plus an offset uniform over its bf16 rounding cell (2611.39082v1, eq. 5).

    An integer from {-32767, ..., 32767} is added to the fp32 bit pattern, i.e. (r - 1/2) s(w) on the
    fp32 lattice without the two rounding ties, halved toward zero at powers of two. Hence
    ``dither(w).to(bf16) == w`` for every w on the bf16 grid. ±0, NaN, ±inf and values below the
    smallest bf16 subnormal are returned unchanged. The noise is drawn on the CPU (``generator``
    must be a CPU generator), so a seed gives the same offsets on every device.
    """
    if w.dtype != torch.float32:
        raise ValueError(f"dither needs a float32 tensor, got {w.dtype}")
    src = w.contiguous()
    bits = src.view(torch.int32)
    noise = torch.randint(1 - _HALF_CELL, _HALF_CELL, src.shape, dtype=torch.int32, generator=generator)
    magnitude = bits & 0x7FFFFFFF
    usable = (magnitude >= 1 << 16) & (magnitude < 0x7F800000)
    moved = torch.where(usable, bits, torch.zeros_like(bits)) + noise.to(src.device)
    usable &= (moved & 0x7FFFFFFF) < 0x7F800000  # an off-grid value next to the fp32 maximum
    return torch.where(usable, moved, bits).view(torch.float32)


def _bits_changed(a: torch.Tensor, b: torch.Tensor, view: torch.dtype) -> int:
    return int((a.contiguous().view(view) != b.contiguous().view(view)).sum())  # NaN == NaN here


def _record_owner(model: nn.Module) -> Any:
    config = getattr(model, "config", None)
    return config if isinstance(config, PreTrainedConfig) else model


def _set_dither_record(model: nn.Module, record: dict[str, Any]) -> None:
    setattr(_record_owner(model), DITHER_KEY, record)


def _saved_record(stateful_callbacks: Any, name: str = "ServedDitherCallback") -> dict[str, Any] | None:
    """The record in the ``stateful_callbacks`` of a trainer state."""
    return ((stateful_callbacks or {}).get(name) or {}).get("attributes", {}).get("record")


def dither_record(model: nn.Module) -> dict[str, Any] | None:
    """The record left by :func:`dither_linear_parameters`, or ``None`` if there is none.

    Looked up on ``model.config`` (or the module), then in the ``trainer_state.json`` next to the
    checkpoint that ``model`` was loaded from: a checkpoint written after a resume without
    :class:`ServedDitherCallback` has the record only there.
    """
    record = getattr(_record_owner(model), DITHER_KEY, None)
    source = getattr(model, "name_or_path", None)
    if record is None and source:
        file = Path(str(source)) / "trainer_state.json"
        if file.is_file():
            record = _saved_record(json.loads(file.read_text(encoding="utf-8")).get("stateful_callbacks"))
    return record


@torch.no_grad()
def dither_linear_parameters(
    model: nn.Module, seed: int = 0, *, mask: ParameterMask | None = None
) -> dict[str, Any]:
    """Dither in place every fp32 parameter of :func:`linear_parameters`. Call once, at a fresh start.

    ``mask`` (``True`` = trainable element, as in :class:`MaskRule`): elements marked ``False`` keep
    their bits. The draw of a parameter depends on ``seed`` and its position in ``named_parameters()``.

    Returns the record, which is also stored on ``model.config`` (so ``save_pretrained`` and HF
    checkpoints write it to ``config.json``) or on the module if it has no HF config: seed, counts,
    ``sha256`` of the dithered parameters, ``served_changed`` (elements whose bf16 value changed at
    load: 0 if the model was on the bf16 grid), ``skipped_low_precision``, ``tied_outside_linear`` and
    ``unclassified`` (:func:`unclassified_parameters`, also a ``UserWarning``). A model that already
    has a record is refused with ``RuntimeError``. The record is stored before the first write, so an
    interrupted call (no ``sha256``) is refused as well: reload the model.
    """
    if dither_record(model) is not None:
        raise RuntimeError(
            f"this model was already dithered: {dither_record(model)}. A second offset would change the served "
            "weights. Continue training without dithering; export_served() writes an undithered bf16 model."
        )
    masks = dict(mask.items()) if mask is not None else {}
    shapes = {n: tuple(p.shape) for n, p in model.named_parameters()}
    bad = [n for n, m in masks.items() if shapes.get(n) != tuple(m.shape)]
    if bad:
        raise MaskError(f"mask names or shapes do not match the model parameters: {bad}")
    linear = linear_parameters(model)
    targets = {n: p for n, p in linear.items() if p.dtype == torch.float32}
    if not targets:
        raise ValueError(
            "no trainable float32 parameter in an nn.Linear or Conv1D, nothing to dither (parameters stored in "
            "bf16: use HookedOptimizer(master_weights=True, write_rounding='stochastic'))"
        )
    other_ids = {
        id(p)
        for m in model.modules()
        if not isinstance(m, (nn.Linear, Conv1D))
        for p in m._parameters.values()
        if p is not None
    }
    record: dict[str, Any] = {
        "method": "draw-once offset, arXiv:2611.39082v1 eq. 5",
        "seed": int(seed),
        "parameters": len(targets),
        "skipped_low_precision": sorted(set(linear) - set(targets)),
        "tied_outside_linear": [n for n, p in targets.items() if id(p) in other_ids],
        "unclassified": list(unclassified_parameters(model)),
    }
    _warn_unclassified(record["unclassified"], "dithered")
    _set_dither_record(model, record)
    elements = served_changed = 0
    for index, (name, p) in enumerate(model.named_parameters()):
        if name not in targets:
            continue
        new = dither(p.detach(), rounding_generator(seed, _DITHER_STEP, index))
        if name in masks:
            new = torch.where(masks[name].to(p.device), new, p)
        elements += _bits_changed(new, p, torch.int32)
        served_changed += _bits_changed(new.to(torch.bfloat16), p.to(torch.bfloat16), torch.int16)
        p.copy_(new)
    record.update(
        elements=elements,
        served_changed=served_changed,
        sha256=fingerprint({n: p.detach() for n, p in targets.items()}),
    )
    return record


class ServedDitherCallback(TrainerCallback, ExportableState):
    """Runs :func:`dither_linear_parameters` at the start of a fresh ``train()``, never on resume.

    Elements frozen by a ``MaskRule`` of the trainer's ``HookedOptimizer`` keep their bits. On resume
    the record is read from ``trainer_state.json`` and put back on the model, and a different ``seed``
    is ignored with a warning. Pass the callback to every resume: a resume without it loses the flag
    in ``config.json``. Resuming a checkpoint that was not dithered raises, and so does a fresh start
    from an already dithered model.
    Requires ``args.bf16``: with an fp32 forward the offset would only perturb the model.
    """

    def __init__(self, seed: int = 0) -> None:
        self.seed = int(seed)
        self.record: dict[str, Any] | None = None

    def state(self) -> dict[str, Any]:
        return {"args": {"seed": self.seed}, "attributes": {"record": self.record}}

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        model = kwargs["model"]
        if not args.bf16:
            raise ValueError("ServedDitherCallback needs bf16=True (bf16 autocast) in the training arguments")
        if int(state.global_step) > 0:
            # Read the state itself: HF restores callbacks only with restore_callback_states_from_checkpoint.
            self.record = _saved_record(state.stateful_callbacks, type(self).__name__)
            if self.record is None:
                raise RuntimeError(
                    "the resumed checkpoint was trained without the dither; it is only applied at a fresh start"
                )
            if self.record["seed"] != self.seed:
                warnings.warn(
                    f"seed={self.seed} is ignored: the checkpoint was dithered with seed {self.record['seed']}",
                    UserWarning,
                    stacklevel=2,
                )
            _set_dither_record(model, self.record)
            return
        hooked = unwrap_hooked(kwargs.get("optimizer"))
        mask: ParameterMask | None = None
        for rule in hooked.rules if hooked is not None else []:
            if isinstance(rule, MaskRule):
                mask = rule.mask if mask is None else mask.intersection(rule.mask)
        self.record = dither_linear_parameters(model, self.seed, mask=mask)


# ====================================================================================== export
@torch.no_grad()
def served_state_dict(
    model: nn.Module, rounding: str = "nearest", *, seed: int = 0, optimizer: Any = None
) -> dict[str, torch.Tensor]:
    """``model.state_dict()`` with every floating tensor rounded to bf16 (new tensors, on CPU).

    ``"nearest"`` gives the values of ``model.to(bf16)``. ``"stochastic"`` rounds parameters
    without bias, one draw per tensor (tied names share it), seeded by (seed, parameter index);
    buffers are rounded to nearest. With ``optimizer`` (a ``HookedOptimizer`` with master weights)
    parameters stored in bf16 are exported from their fp32 masters; without it, as they are.
    """
    if rounding not in ROUNDING_MODES:
        raise ValueError(f"rounding must be one of {ROUNDING_MODES}, got {rounding!r}")
    index = {id(p): i for i, p in enumerate(model.parameters())}
    params = dict(model.named_parameters(remove_duplicate=False))
    done: dict[int, torch.Tensor] = {}
    out: dict[str, torch.Tensor] = {}
    any_wide = False
    for name, tensor in model.state_dict().items():
        p = params.get(name)
        if p is None or not p.is_floating_point():
            out[name] = tensor.to("cpu", torch.bfloat16 if tensor.is_floating_point() else tensor.dtype)
            continue
        if id(p) not in done:
            master = _master(optimizer, p)
            source = (p if master is None else master).detach().cpu()
            any_wide |= not is_low_precision(source.dtype)
            gen = rounding_generator(seed, _EXPORT_STEP, index[id(p)])
            done[id(p)] = round_to(source, torch.bfloat16, rounding, gen)
        out[name] = done[id(p)]
    if rounding == "stochastic" and not any_wide:
        raise ValueError(
            "every parameter is already stored in low precision, stochastic rounding would do nothing; pass the "
            "HookedOptimizer that holds the fp32 masters"
        )
    return out


def _files_sha256(directory: Path) -> str:
    tensors: dict[str, torch.Tensor] = {}
    for file in sorted(directory.glob("*.safetensors")):
        tensors.update(load_file(file))
    if not tensors:
        raise ValueError(f"no safetensors weights in {directory}")
    return fingerprint(tensors)


def export_served(
    model: Any,
    directory: str | Path,
    *,
    rounding: str = "nearest",
    seed: int = 0,
    optimizer: Any = None,
) -> dict[str, Any]:
    """Write a bf16 checkpoint and a manifest with the hash of the weights in its files.

    ``model`` is a ``PreTrainedModel`` (merge PEFT adapters first), ``directory`` must be new or
    empty; the arguments are those of :func:`served_state_dict`. Evaluate the exported directory,
    not the live model, and check it with :func:`verify_export`: the fp32 weights, a nearest and a
    stochastic export are three different models. Which one to use:

    * trained with nearest rounding or with the dither: ``"nearest"`` is the policy that was served
      (autocast keeps norms and embeddings in fp32, the export rounds these too);
    * trained with nearest, one final stochastic cast: ``"stochastic"``. This delivers the hidden part
      of the updates but is a model that no forward pass of the training has seen.

    The manifest gives in ``from_masters`` the number of parameters that were read from fp32 masters.
    The export is on the bf16 grid again, so the dither record is moved from its config to the manifest.
    """
    if hasattr(model, "peft_config") or not hasattr(model, "save_pretrained"):
        raise TypeError("export_served needs a transformers PreTrainedModel (merge PEFT adapters first)")
    path = Path(directory)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"{path} is not empty")
    state = served_state_dict(model, rounding, seed=seed, optimizer=optimizer)
    model.save_pretrained(path, state_dict=state)
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    config["dtype"] = "bfloat16"  # save_pretrained wrote the dtype of the live model
    config.pop(DITHER_KEY, None)
    (path / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest: dict[str, Any] = {
        "dtype": "bfloat16",
        "rounding": rounding,
        "seed": int(seed) if rounding == "stochastic" else None,
        "from_masters": sum(_master(optimizer, p) is not None for p in model.parameters()),
        "dither": dither_record(model),
        "weights_sha256": _files_sha256(path),
    }
    (path / EXPORT_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_export(directory: str | Path) -> Mapping[str, Any]:
    """Re-hash the weight files of an export; returns its manifest or raises ``ValueError``."""
    path = Path(directory)
    manifest = json.loads((path / EXPORT_MANIFEST).read_text(encoding="utf-8"))
    found = _files_sha256(path)
    if found != manifest["weights_sha256"]:
        raise ValueError(
            f"weights in {path} do not match the manifest: {found} != {manifest['weights_sha256']}"
        )
    return manifest
