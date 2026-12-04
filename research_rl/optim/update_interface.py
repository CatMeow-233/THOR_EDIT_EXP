"""The update-rule contract of :class:`~research_rl.optim.optimizer_wrapper.HookedOptimizer`.

An optimizer step is decomposed into four observable/controllable stages::

    grads ready ──► (1) post_grad ──► [optional clip] ──► inner optimizer computes candidate
                                                            (Adam preconditioning, weight decay,
                                                             optimizer-state update)
              ──► (2) transform_update(candidate Δ) ──► (3) pre_write(final value)
              ──► parameters hold final value ──► (4) post_step(actual displacement)

* ``post_grad``      – edit ``p.grad`` in place (projection, masking, noise, ...).
* ``transform_update`` – receives the *preconditioned candidate update* Δ = θ_cand − θ_old
  (fp32) and may return a replacement Δ'. This is where STABLE / DeltaHippo-style constraints
  that act on the Adam update (not on the gradient) plug in.
* ``pre_write``      – receives θ_old and the proposed θ_new and may return the value that is
  actually written. Masks (``MaskRule``) live here.
* ``post_step``      – receives the *actual* displacement θ_final − θ_old for every tracked
  parameter, after everything else. Use it for statistics, ledgers, protection state.

With ``HookedOptimizer(master_weights=True)`` the stages after ``post_grad`` run on the fp32 master
of every bf16/fp16 parameter: ``param``, ``old`` and ``new`` are fp32 there, ``pre_write`` should
return fp32 for them, and ``post_step`` receives fp32 *master* displacements (the served
low-precision weight is ``round_to(master)``, see :mod:`research_rl.optim.precision`).

Rules are applied in registration order at every stage. A rule only pays for snapshots of the
parameters it declares via :meth:`UpdateRule.tracks`. All per-rule state that must survive a
checkpoint goes through :meth:`state_dict` / :meth:`load_state_dict`; it is stored inside the
optimizer state file, which Transformers reloads with ``torch.load(weights_only=True)``, so only
tensors, numbers, strings, lists and dicts are allowed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import torch

from research_rl.core.registry import UPDATE_RULES
from research_rl.models.parameter_mask import MaskError, ParameterMask


@dataclass
class StepContext:
    """Information handed to every rule hook."""

    nominal_step: int  # number of times optimizer.step() has been called (incl. this one, 1-based)
    update_step: int  # number of *applied* updates before this one (= policy version before the step)
    lrs: list[float]  # learning rate of each param group
    grad_norm: float | None = None  # post-hook norm when clipping happens inside the wrapper
    extras: dict[str, Any] = field(default_factory=dict)


class UpdateRule:
    """Base class; override any subset of the hooks."""

    name: str = "update_rule"
    #: ``True`` for a rule that must act on *every* nominal optimizer step, whatever the gradient
    #: (e.g. a drift-budget pull towards a reference, a scheduled decay or projection). A skipped step
    #: runs only :meth:`on_skip`, so such a rule cannot be combined with step skipping: the RL
    #: trainers raise ``ValueError`` at ``on_train_begin`` when ``skip_zero_advantage_steps=True``
    #: and any rule of the HookedOptimizer has this flag set.
    needs_every_step: bool = False
    #: Optional unique key of this rule's checkpoint state. Rules are otherwise keyed by ``name`` (plus
    #: an occurrence index among rules of the *same* name, so only same-named rules depend on order).
    # 修正：同名規則可用 state_key 取得完全不受清單順序影響的檢查點鍵。
    state_key: str | None = None

    # Which parameters need a pre-step snapshot (only those reach transform_update/pre_write/post_step).
    def tracks(self, name: str, param: torch.nn.Parameter) -> bool:
        return False

    def post_grad(self, ctx: StepContext, named_params: list[tuple[str, torch.nn.Parameter]]) -> None:
        return None

    def transform_update(
        self, ctx: StepContext, name: str, param: torch.nn.Parameter, old: torch.Tensor, delta: torch.Tensor
    ) -> torch.Tensor | None:
        """Return a replacement fp32 Δ, or ``None`` to keep it."""
        return None

    def pre_write(
        self, ctx: StepContext, name: str, param: torch.nn.Parameter, old: torch.Tensor, new: torch.Tensor
    ) -> torch.Tensor | None:
        """Return the tensor to write (same dtype as the parameter), or ``None`` to keep ``new``."""
        return None

    def post_step(self, ctx: StepContext, displacements: Mapping[str, torch.Tensor]) -> None:
        return None

    def on_attach(self, optimizer: Any) -> None:
        """Called once when the rule is added to a HookedOptimizer (validate / bind here)."""
        return None

    def on_skip(self, ctx: StepContext) -> None:
        """Called instead of the other hooks when the step is skipped."""
        return None

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        return None


@UPDATE_RULES.register("mask")
class MaskRule(UpdateRule):
    """Hard element-wise mask: masked-out elements are bit-identical before and after every step.

    Two stages are used on purpose:

    1. ``post_grad`` zeroes masked gradients so they do not accumulate into optimizer moments
       (keeps the optimizer state of frozen elements from drifting),
    2. ``pre_write`` restores ``old`` for masked elements with ``torch.where`` (not ``old + Δ``),
       which removes momentum- and weight-decay-driven motion and is exact in every dtype.

    Gradient clipping in the HF Trainer happens *before* ``optimizer.step()``; to keep masked
    gradients out of the clip norm, also register backward-time masks
    (:func:`research_rl.optim.gradient_hooks.register_gradient_masks`) or let the wrapper clip
    (``OptimSpec.clip_in_wrapper``).
    """

    name = "mask"

    def __init__(
        self, mask: ParameterMask, *, mask_gradients: bool = True, store_mask_in_checkpoint: bool = False
    ) -> None:
        self.mask = mask
        self.mask_gradients = mask_gradients
        # Full bool masks can be as large as the model (1 byte/element); by default only a SHA-256 of the
        # mask is checkpointed and verified on resume (the caller re-creates the same mask).
        self.store_mask_in_checkpoint = store_mask_in_checkpoint
        self._device_cache: dict[tuple[str, torch.device], torch.Tensor] = {}
        self._known_shapes: dict[str, tuple[int, ...]] | None = None  # filled by on_attach

    def on_attach(self, optimizer: Any) -> None:
        """Refuse masks whose names the optimizer was never told about (they would silently do nothing)."""
        known = getattr(optimizer, "known_parameters", None) or optimizer.named_parameters
        self._known_shapes = {n: tuple(p.shape) for n, p in known()}
        self._check_names()

    def _check_names(self) -> None:
        # 修正：遮罩名稱對不上（多了 module. 前綴、權重共用別名…）時報錯，不再安靜地不作用。
        if self._known_shapes is None:
            return
        unknown = [n for n in self.mask.names() if n not in self._known_shapes]
        if unknown:
            raise MaskError(
                f"MaskRule: {len(unknown)} mask names are not parameter names of this optimizer: {unknown}. "
                "The mask would silently do nothing for them; typical causes are a wrapper prefix (e.g. "
                "'module.') or the alias of a tied weight (use the name model.named_parameters() reports)."
            )
        wrong = [n for n, m in self.mask.items() if tuple(m.shape) != self._known_shapes[n]]
        if wrong:
            raise MaskError(f"MaskRule: mask shapes differ from the parameter shapes for {wrong}")

    def _m(self, name: str, device: torch.device) -> torch.Tensor:
        key = (name, device)
        if key not in self._device_cache:
            m = self.mask.get(name)
            assert m is not None
            self._device_cache[key] = m.to(device)
        return self._device_cache[key]

    def tracks(self, name: str, param: torch.nn.Parameter) -> bool:
        return name in self.mask

    def post_grad(self, ctx: StepContext, named_params: list[tuple[str, torch.nn.Parameter]]) -> None:
        if not self.mask_gradients:
            return
        for name, p in named_params:
            if p.grad is not None and name in self.mask:
                # 修正：就地歸零而不是相乘，被凍結元素上的 inf/NaN 不會變成 NaN 擴散出去。
                p.grad.masked_fill_(~self._m(name, p.grad.device), 0)

    def pre_write(
        self, ctx: StepContext, name: str, param: torch.nn.Parameter, old: torch.Tensor, new: torch.Tensor
    ) -> torch.Tensor | None:
        return torch.where(self._m(name, new.device), new, old)

    def mask_digest(self) -> str:
        from research_rl.models.model_interface import fingerprint

        return fingerprint(self.mask.state_dict())

    def state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {"mask_sha256": self.mask_digest()}
        if self.store_mask_in_checkpoint:
            state["mask"] = self.mask.state_dict()
        return state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if "mask" in state:
            self.mask = ParameterMask.from_state_dict(state["mask"])
            self._device_cache.clear()
            self._check_names()  # 修正：從檢查點換上的遮罩也要核對名稱
        saved = state.get("mask_sha256")
        if saved is not None and saved != self.mask_digest():
            raise ValueError(
                "MaskRule: the mask passed at resume differs from the one used when the checkpoint was "
                "written (SHA-256 mismatch). Re-create the original mask or pass store_mask_in_checkpoint=True."
            )


@UPDATE_RULES.register("displacement_ledger")
class DisplacementLedger(UpdateRule):
    """Accumulates the *actual* per-parameter displacement norm. Useful for diagnostics/tests."""

    name = "displacement_ledger"

    def __init__(self, names: list[str] | None = None) -> None:
        self.names = set(names) if names is not None else None
        self.total_sq_norm: dict[str, float] = {}
        self.last: dict[str, torch.Tensor] = {}

    def tracks(self, name: str, param: torch.nn.Parameter) -> bool:
        return self.names is None or name in self.names

    def post_step(self, ctx: StepContext, displacements: Mapping[str, torch.Tensor]) -> None:
        for name, d in displacements.items():
            if not self.tracks(name, None):  # type: ignore[arg-type]
                continue
            self.last[name] = d.detach().clone()
            self.total_sq_norm[name] = self.total_sq_norm.get(name, 0.0) + float(d.float().pow(2).sum())

    def state_dict(self) -> dict[str, Any]:
        return {"total_sq_norm": dict(self.total_sq_norm)}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.total_sq_norm = dict(state.get("total_sq_norm", {}))
