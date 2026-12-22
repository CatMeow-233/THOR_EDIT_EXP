"""Matched-compute ledger: what a training run really spent, a budget stop, and budgeted comparison.

Paper: arXiv 2611.13560v1 (2026-11-10), "Are Dense Rewards Worth Their Tokens in GRPO?". Comparing
interventions at equal optimizer steps hides the tokens an auxiliary method generates. From the paper:

* the budget ``B`` counts **every token generated during training**: rollouts, auxiliary continuations
  and discarded groups; prefill-only work is not in ``B`` and is charged as time instead;
* training time is the sum of the training stages, without evaluation, logging and checkpointing;
* the reported number is the **first evaluation at or after** ``B`` (evaluations every ``B/16``), without
  checkpoint selection; the unit of comparison is a seed;
* ``B`` = 48 iterations of the most expensive arm, rounded up (:func:`calibrated_budget`);
* controls: a baseline with a retuned learning rate, a control that keeps the cost but not the
  information (random choice, shuffled credit), and a named verifier.

Our adaptations: trained tokens are a separate counter (2611.35156v1, 2026-11-25, found 1.03x generated
but 1.48x trained tokens for a tree sampler, without defining the count; the definition below is ours);
the run stops at a *generation-block* boundary, so the tokens already charged have had all their
updates, and an evaluation inside a block is never the one compared; HF ``generate`` calls nobody
charged are detected; missing controls are reported as missing.

Usage (after ``build_run``, before ``train``)::

    ledger = track_compute(run, budget=12_250_000, evals_per_budget=16)
    run.train()                      # record.json gets "compute_ledger"

and inside an advantage shaper that samples (``trainer.compute_ledger`` is the ledger)::

    with trainer.compute_ledger.auxiliary("probe"):
        out = trainer.model.generate(...)
        trainer.compute_ledger.charge(number_of_new_tokens)

MEASURED (GRPO, RLOO, SFT; one process)

* ``tokens["rollout"]``: ids returned by the trainer's generation turns, up to and including the first
  EOS. Post-tool tokens that TRL truncates afterwards are included (they were generated); tool results
  are not (GRPO's ``tool_mask`` / ``env_mask``). With a ``rollout_func``: the policy tokens it returns.
* ``tokens[<source>]``: what is charged, and generation turns of the trainer called inside
  ``auxiliary(source)`` (counted automatically). Outside any scope they go to ``"unlabelled"``.
* ``tokens["evaluation"]``: generation during ``evaluate`` / ``ledger.evaluation()``; never in ``B``.
* ``prompt_tokens``: unpadded prompt tokens of those same turns, per row and per turn (a tool turn
  counts its whole context again). An upper bound on the real prefill if the engine shares prefixes.
* ``trained_tokens``: attended (non-padding) positions, prompt included, forwarded through the policy
  with gradient, once per optimizer pass (``num_iterations=2`` counts twice). A step skipped by
  ``skip_zero_advantage_steps`` still counts: its forward and backward ran.
* ``seconds``: exclusive wall time per stage. ``training_seconds`` adds the stages in
  :data:`TRAINING_STAGES`; ``other`` (data loading, logging, checkpointing, callbacks) and
  ``evaluation`` are left out. CUDA is synchronised at stage boundaries. The paper's training time
  includes prompt selection: scoring prompts in a sampler, collator or callback lands in ``other``
  here unless it runs inside ``ledger.auxiliary("prompt_selection")`` (no charge needed: no tokens).

NOT MEASURED: decode slots after a row's EOS; padding; tokens that a ``rollout_func`` or a reward
function generates and does not return, unless they are charged; whether a charged number is right
(only "an HF generate ran and nothing was charged" is detected); engines other than HF ``generate`` /
``generate_batch`` called directly (vLLM, HTTP: charge them); no-grad scoring passes, e.g. old or
reference log-probs (time only, stage ``scoring``); work lost between the last checkpoint and a crash.
A resume from inside a generation block regenerates that block, and the tokens are charged again.

NOT_TESTED: GPU timing, vLLM and its weight sync (training time in the paper), TRL's native tool loop,
several processes (refused). CPU seconds say nothing about GPU cost.
This module makes no statistical claim: it returns one value per arm and seed. Test the per-seed
differences with a seed-level method; items must not be pooled as if they were independent runs.
"""

from __future__ import annotations

import contextlib
import functools
import math
import os
import platform
import time
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from transformers import TrainerCallback

from research_rl.core.checkpoint import config_diff

LEDGER_KEY = "compute_ledger"  # component name in checkpoints and field in record.json
ROLLOUT = "rollout"
EVALUATION = "evaluation"
UNLABELLED = "unlabelled"
AUXILIARY_STAGE = "auxiliary_generation"
#: Stages that make up ``training_seconds``.
TRAINING_STAGES = ("generation", AUXILIARY_STAGE, "scoring", "reward", "credit", "update")
#: Axes on which a budget can be set and arms can be compared.
UNITS = ("generated_tokens", "trained_tokens", "training_seconds", "applied_updates")
REQUIRED_CONTROLS = ("retuned_learning_rate", "uninformative_signal", "verifier_identity")


class UncountedGenerationError(RuntimeError):
    """A model generated tokens during training that no ledger scope or charge accounts for."""


class BudgetNotReached(ValueError):
    """A run has no evaluation at or after the budget, so it cannot be compared there."""


@dataclass
class _Frame:
    stage: str
    source: str | None
    generate_calls: int = 0


def _number(value: Any) -> float | None:
    """A metric as float (one-element tensors and arrays too); ``None`` if it is not a number."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy() if value.numel() == 1 else None
    if isinstance(value, (np.ndarray, np.generic)):
        value = value.item() if value.size == 1 else None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _hardware() -> str:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return f"cpu:{platform.machine()}x{os.cpu_count()}"


def _wall_clock() -> float:
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()  # otherwise queued kernels are billed to the next stage
    return time.perf_counter()


class ComputeLedger:
    """Cumulative counters of one run (a ``StatefulComponent``). See the module docstring for definitions.

    ``strict=True`` raises :class:`UncountedGenerationError` for an uncharged HF ``generate`` during
    training; ``strict=False`` counts it in ``uncounted_generate_calls``, and
    :func:`evaluations_at_budget` then refuses the run on the token axis.
    """

    def __init__(self, *, strict: bool = True, clock: Callable[[], float] = _wall_clock) -> None:
        self.strict = strict
        self.tokens: dict[str, int] = {ROLLOUT: 0, EVALUATION: 0}
        self.prompt_tokens: dict[str, int] = {ROLLOUT: 0, EVALUATION: 0}
        self.trained_tokens = 0
        self.applied_updates = 0
        self.seconds: dict[str, float] = {}
        self.uncounted_generate_calls = 0
        self.evaluations: list[dict[str, Any]] = []
        self.scheduled_at: dict[str, float] = dict.fromkeys(UNITS, 0)  # use at the last scheduled one
        self.hardware: list[str] = [_hardware()]
        self.stop_rule: dict[str, Any] | None = None
        self.setup: dict[str, Any] = {}  # what track_compute saw on the trainer (see control_checklist)
        self._clock = clock
        self._frames: list[_Frame] = []
        self._last = clock()

    # ------------------------------------------------------------------ totals
    @property
    def generated_tokens(self) -> int:
        """The paper's budget coordinate: rollout plus all auxiliary tokens, without evaluation."""
        return sum(n for source, n in self.tokens.items() if source != EVALUATION)

    @property
    def training_seconds(self) -> float:
        self._tick()
        return sum(self.seconds.get(stage, 0.0) for stage in TRAINING_STAGES)

    def used(self, unit: str = "generated_tokens") -> float:
        if unit not in UNITS:
            raise ValueError(f"unknown budget unit {unit!r}; use one of {UNITS}")
        return getattr(self, unit)  # type: ignore[no-any-return]

    # ------------------------------------------------------------------ scopes
    def _tick(self) -> None:
        now = self._clock()
        if self._frames:
            stage = self._frames[-1].stage
            self.seconds[stage] = self.seconds.get(stage, 0.0) + (now - self._last)
        self._last = now

    def _source(self) -> str | None:
        return self._frames[-1].source if self._frames else None

    def _push(self, stage: str, source: str | None = None) -> _Frame:
        self._tick()
        top = self._frames[-1] if self._frames else None
        if top is not None and top.source == EVALUATION:  # everything inside an evaluation is evaluation
            stage, source = EVALUATION, EVALUATION
        elif top is not None and source is None:
            source = top.source
            if top.stage == AUXILIARY_STAGE:
                stage = AUXILIARY_STAGE
        frame = _Frame(stage, source)
        self._frames.append(frame)
        return frame

    def _pop(self, frame: _Frame) -> None:
        """Close ``frame`` and anything left open above it (no-op if it is already closed)."""
        depth = next((i for i, f in enumerate(self._frames) if f is frame), None)
        if depth is not None:
            self._tick()
            del self._frames[depth:]

    @contextlib.contextmanager
    def _scope(self, stage: str, source: str | None = None) -> Iterator[_Frame]:
        frame = self._push(stage, source)
        try:
            yield frame
        finally:
            self._pop(frame)

    @contextlib.contextmanager
    def auxiliary(self, source: str) -> Iterator[None]:
        """Scope of generation that is not the policy rollout (probe, branch, discarded group, judge).

        Its time goes to :data:`AUXILIARY_STAGE`. If an HF ``generate`` runs inside and nothing is
        charged before the scope ends, that is uncounted generation.
        """
        if source in (ROLLOUT, EVALUATION):
            raise ValueError(f"{source!r} is reserved; name the auxiliary source")
        before = sum(self.tokens.values())
        with self._scope(AUXILIARY_STAGE, source) as frame:
            yield
            if frame.source != EVALUATION and frame.generate_calls and sum(self.tokens.values()) == before:
                calls = frame.generate_calls
                for open_frame in self._frames:
                    open_frame.generate_calls -= calls  # reported here, not again by an enclosing scope
                self._uncounted(f"generate() ran inside auxiliary({source!r}) but nothing was charged", calls)

    @contextlib.contextmanager
    def evaluation(self) -> Iterator[None]:
        """Scope of generation that only measures the policy: excluded from the budget and from time."""
        with self._scope(EVALUATION, EVALUATION):
            yield

    # ------------------------------------------------------------------ counting
    def charge(self, tokens: int, source: str | None = None, *, prompt_tokens: int = 0) -> None:
        """Add generated tokens (count each row up to and including its EOS, not the padding).

        ``source`` defaults to the enclosing scope. Inside an evaluation everything is evaluation.
        """
        current = self._source()
        source = EVALUATION if current == EVALUATION else (source or current)
        if source is None:
            raise ValueError("charge() outside a ledger scope needs source='...'")
        for name, value in (("tokens", tokens), ("prompt_tokens", prompt_tokens)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative int, got {value!r}")
        self.tokens[source] = self.tokens.get(source, 0) + tokens
        self.prompt_tokens[source] = self.prompt_tokens.get(source, 0) + prompt_tokens

    def _on_generate(self) -> None:
        if self._source() is None:
            self._uncounted(
                "generate() ran during training outside the trainer's rollout and any ledger scope"
            )
        for frame in self._frames:
            frame.generate_calls += 1

    def _uncounted(self, what: str, calls: int = 1) -> None:
        if self.strict:
            raise UncountedGenerationError(
                f"{what}. Wrap it in ledger.auxiliary('<source>') and call ledger.charge(<new tokens>), or in "
                "ledger.evaluation() if it only measures the policy; strict=False counts such calls instead"
            )
        self.uncounted_generate_calls += calls

    def record_evaluation(
        self, metrics: Mapping[str, Any], step: int | None = None, *, block_complete: bool = True
    ) -> None:
        """Append the numeric ``metrics`` together with what the run has spent so far.

        ``block_complete=False``: some updates of the last charged generation block are still to come,
        so :func:`first_evaluation_at` does not use this point.
        """
        numbers = {k: _number(v) for k, v in metrics.items()}
        self.evaluations.append(
            {
                "step": step,
                "block_complete": bool(block_complete),
                **{unit: self.used(unit) for unit in UNITS},
                "metrics": {k: v for k, v in numbers.items() if v is not None},
            }
        )

    # ------------------------------------------------------------------ state
    _STATE = (
        "tokens",
        "prompt_tokens",
        "trained_tokens",
        "applied_updates",
        "seconds",
        "uncounted_generate_calls",
        "evaluations",
        "scheduled_at",
        "hardware",
    )

    def state_dict(self) -> dict[str, Any]:
        self._tick()
        copy = {k: getattr(self, k) for k in self._STATE}
        copy["evaluations"] = [{**e, "metrics": dict(e["metrics"])} for e in self.evaluations]
        return {k: type(v)(v) if isinstance(v, (dict, list)) else v for k, v in copy.items()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        missing = [k for k in self._STATE if k not in state]
        if missing:
            raise ValueError(f"compute ledger state lacks {missing}")
        here = self.hardware[-1]
        for key in self._STATE:
            value = state[key]
            setattr(self, key, type(value)(value) if isinstance(value, (dict, list)) else value)
        if here not in self.hardware:
            self.hardware.append(here)

    def summary(self) -> dict[str, Any]:
        """:meth:`state_dict`, totals, stop rule and :attr:`setup` (JSON; written to ``record.json``)."""
        rule = self.stop_rule
        if rule is not None:
            rule = {**rule, "reached": self.used(rule["unit"]) >= rule["budget"]}
        totals = {unit: self.used(unit) for unit in UNITS}
        return {**self.state_dict(), **totals, "stop_rule": rule, "setup": dict(self.setup)}


# ---------------------------------------------------------------------------------- live run
@contextlib.contextmanager
def _watch_generate(ledger: ComputeLedger) -> Iterator[None]:
    """Report every HF ``generate`` / ``generate_batch`` of the process to ``ledger`` while active.

    Patched on the class: a wrapper stored on one model instance would keep calling that instance
    from its ``copy.deepcopy``. A model class with its own ``generate`` that never calls HF's is missed.
    """
    from transformers import GenerationMixin

    def watch(original: Any) -> Any:
        @functools.wraps(original)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            ledger._on_generate()
            return original(*args, **kwargs)

        return wrapper

    patched = []
    for name in ("generate", "generate_batch"):
        owner = next((c for c in GenerationMixin.__mro__ if name in vars(c)), None)
        if owner is not None:
            patched.append((owner, name, vars(owner)[name]))
            setattr(owner, name, watch(vars(owner)[name]))
    try:
        yield
    finally:
        for owner, name, original in patched:
            setattr(owner, name, original)


def _attended_positions(inputs: Mapping[str, Any]) -> int:
    """Non-padding positions of a training micro-batch (TRL 1.18 GRPO/RLOO and SFT layouts)."""
    if "completion_mask" in inputs and "prompt_mask" in inputs:
        return int(inputs["prompt_mask"].sum()) + int(inputs["completion_mask"].sum())
    if "attention_mask" in inputs:
        return int(inputs["attention_mask"].sum())
    return int(inputs["position_ids"].size(1))  # padding-free SFT: one flattened row


class _LedgerCallback(TrainerCallback):
    def __init__(self, trainer: Any, ledger: ComputeLedger, evals_per_budget: int) -> None:
        self.trainer = trainer
        self.ledger = ledger
        self.evals_per_budget = evals_per_budget
        self._update: _Frame | None = None

    def _close_update(self) -> None:
        if self._update is not None:
            self.ledger._pop(self._update)
            self._update = None

    def _block_done(self) -> bool:
        """Will TRL's next micro-batch start from a new generation? (Always true for SFT.)"""
        step = getattr(self.trainer, "_step", None)
        if step is None:
            return True
        block = self.trainer.args.steps_per_generation * self.trainer.num_iterations
        return int(step) % int(block) == 0

    def on_train_begin(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
        rule = self.ledger.stop_rule
        if rule is not None and self.ledger.used(rule["unit"]) >= rule["budget"]:
            raise ValueError(
                f"the budget is already spent: {self.ledger.used(rule['unit'])} of {rule['budget']} "
                f"{rule['unit']}; there is nothing left to train"
            )

    def on_step_begin(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
        self._close_update()
        self._update = self.ledger._push("update")  # generation, scoring, reward, credit nest inside

    def on_optimizer_step(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
        self._close_update()

    def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
        ledger = self.ledger
        hooked = getattr(self.trainer, "hooked_optimizer", None)
        ledger.applied_updates = int(state.global_step if hooked is None else hooked.applied_updates)
        rule = ledger.stop_rule
        if rule is None or not self._block_done():
            return
        unit, budget = rule["unit"], rule["budget"]
        used = ledger.used(unit)
        stop = used >= budget
        # Fractions of the *current* budget: a resume may have changed the rule since the last one.
        passed, before = (int(x * self.evals_per_budget // budget) for x in (used, ledger.scheduled_at[unit]))
        if self.trainer.eval_dataset is not None and (stop or passed > before):
            ledger.scheduled_at = {u: ledger.used(u) for u in UNITS}
            control.should_evaluate = True
        if stop:
            control.should_training_stop = True

    def on_evaluate(
        self, args: Any, state: Any, control: Any, metrics: dict[str, Any] | None = None, **kw: Any
    ) -> None:
        self.ledger.record_evaluation(
            metrics or {}, step=int(state.global_step), block_complete=self._block_done()
        )


def track_compute(
    run: Any,
    *,
    budget: float | None = None,
    unit: str = "generated_tokens",
    evals_per_budget: int = 0,
    strict: bool = True,
) -> ComputeLedger:
    """Measure a GRPO, RLOO or SFT run and optionally stop it at a budget. Call before ``train``.

    ``run`` is a ``ResearchRun`` or a trainer. The ledger is returned, set as ``trainer.compute_ledger``,
    saved in ResearchRL checkpoints (restored on resume) and written to ``record.json`` when ``train``
    ends or fails. Counting never changes the trained weights.

    ``budget`` stops the run at the first optimizer step where ``used(unit) >= budget`` *and* every
    update of the current generation block has been applied, and evaluates there if the trainer has an
    ``eval_dataset`` (without one, call ``ledger.record_evaluation`` yourself). ``evals_per_budget``
    (paper: 16) also requests an evaluation at the first such boundary past each
    ``budget / evals_per_budget``; evaluation samples from the global RNG, so it does change later
    rollouts. A resume may use another budget. All ``on_evaluate`` metrics are recorded with the compute
    spent up to then.
    """
    from trl import GRPOTrainer, RLOOTrainer, SFTTrainer

    trainer = getattr(run, "trainer", run)
    recorder = getattr(run, "recorder", None)
    if not issubclass(type(trainer), (GRPOTrainer, RLOOTrainer, SFTTrainer)):
        raise TypeError(f"track_compute supports GRPO, RLOO and SFT trainers, got {type(trainer).__name__}")
    generates = not issubclass(type(trainer), SFTTrainer)
    if getattr(trainer, "compute_ledger", None) is not None:
        raise ValueError("this trainer already has a compute ledger")
    if int(trainer.accelerator.num_processes) > 1:
        raise NotImplementedError("the compute ledger counts one process only; multi-process is NOT_TESTED")
    if unit not in UNITS:
        raise ValueError(f"unknown budget unit {unit!r}; use one of {UNITS}")
    if evals_per_budget and budget is None:
        raise ValueError("evals_per_budget needs a budget")
    if evals_per_budget and trainer.eval_dataset is None:
        raise ValueError("evals_per_budget needs an eval_dataset")
    if budget is not None:
        if not (math.isfinite(budget) and budget > 0):
            raise ValueError(f"budget must be positive and finite, got {budget}")
        if unit == "generated_tokens" and not generates:
            raise ValueError(
                "SFT generates nothing, so this budget would never stop it; use 'trained_tokens'"
            )
        schedule = str(getattr(trainer.args.lr_scheduler_type, "value", trainer.args.lr_scheduler_type))
        if schedule != "constant":
            warnings.warn(
                f"lr_scheduler_type={schedule!r} is laid out over max_steps, not over the budget: arms that make "
                "a different number of updates stop at different learning rates (the paper uses 'constant')",
                UserWarning,
                stacklevel=2,
            )

    ledger = ComputeLedger(strict=strict)
    if budget is not None:
        ledger.stop_rule = {"budget": budget, "unit": unit}
    rollout_func = getattr(trainer, "rollout_func", None)
    ledger.setup = {
        "learning_rate": float(trainer.args.learning_rate),  # the config omits it if it is TRL's default
        "reward_funcs": list(getattr(trainer, "reward_func_names", ())),
        "rollout_func": rollout_func and getattr(rollout_func, "__name__", type(rollout_func).__name__),
    }

    def wrap(name: str, make: Callable[[Any], Any]) -> None:
        original = getattr(trainer, name)
        setattr(trainer, name, functools.wraps(original)(make(original)))

    def staged(stage: str, source: str | None = None) -> Callable[[Any], Any]:
        def make(original: Any) -> Any:
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                with ledger._scope(stage, source):
                    return original(*args, **kwargs)

            return wrapper

        return make

    def make_train(original: Any) -> Any:
        def train(*args: Any, **kwargs: Any) -> Any:
            with _watch_generate(ledger), ledger._scope("other"):
                try:
                    return original(*args, **kwargs)
                finally:
                    if recorder is not None:
                        recorder.set_extra(LEDGER_KEY, ledger.summary())

        return train

    def make_compute_loss(original: Any) -> Any:
        def compute_loss(model: Any, inputs: Any, *args: Any, **kwargs: Any) -> Any:
            if torch.is_grad_enabled():  # evaluation runs under no_grad
                ledger.trained_tokens += _attended_positions(inputs)
            return original(model, inputs, *args, **kwargs)

        return compute_loss

    def make_generate(original: Any) -> Any:
        def generate(*args: Any, **kwargs: Any) -> Any:
            source = ledger._source() or ROLLOUT
            tokens, prompts = ledger.tokens.get(source, 0), ledger.prompt_tokens.get(source, 0)
            with ledger._scope("generation", None if source == ledger._source() else source):
                out = original(*args, **kwargs)
                # GRPO: (prompt_ids, completion_ids, tool_mask, ...); RLOO: (prompt_ids, completion_ids, text)
                mask = out[2] if len(out) > 3 else None
                returned = sum(len(ids) for ids in out[1]) if mask is None else sum(int(sum(m)) for m in mask)
                # The turns below already charged themselves; only a rollout_func returns more than that.
                ledger.charge(
                    max(0, returned - (ledger.tokens.get(source, 0) - tokens)),
                    source,
                    prompt_tokens=max(
                        0, sum(len(ids) for ids in out[0]) - (ledger.prompt_tokens.get(source, 0) - prompts)
                    ),
                )
            return out

        return generate

    def make_single_turn(original: Any) -> Any:
        def generate_single_turn(prompt_ids: Any, *args: Any, **kwargs: Any) -> Any:
            source = None if ledger._source() else UNLABELLED
            stage = "generation" if source is None else AUXILIARY_STAGE
            with ledger._scope(stage, source):
                out = original(prompt_ids, *args, **kwargs)
                completion_ids = out[0] if isinstance(out, tuple) else out  # GRPO: tuple, RLOO: list
                ledger.charge(
                    sum(len(ids) for ids in completion_ids), prompt_tokens=sum(len(ids) for ids in prompt_ids)
                )
            return out

        return generate_single_turn

    wrap("train", make_train)
    wrap("evaluate", staged(EVALUATION, EVALUATION))
    wrap("predict", staged(EVALUATION, EVALUATION))
    wrap("compute_loss", make_compute_loss)
    if generates:
        wrap("_generate_and_score_completions", staged("scoring"))
        wrap("_generate", make_generate)
        wrap("_generate_single_turn", make_single_turn)
        wrap("_calculate_rewards", staged("reward"))
        if hasattr(trainer, "_rr_apply_shapers"):
            wrap("_rr_apply_shapers", staged("credit"))
    trainer.add_callback(_LedgerCallback(trainer, ledger, int(evals_per_budget)))
    components = getattr(trainer, "research_components", None)
    if components is not None:
        components[LEDGER_KEY] = ledger
    trainer.compute_ledger = ledger
    return ledger


# ---------------------------------------------------------------------------------- comparison
def calibrated_budget(
    generated_tokens: int, iterations: int, *, multiple: int = 48, round_to: int = 250_000
) -> int:
    """The paper's rule: ``multiple`` times the mean tokens per iteration, rounded up to ``round_to``.

    ``generated_tokens`` / ``iterations`` come from a short calibration run of the *most expensive* arm
    (paper: its first 3 iterations). ``round_to`` must be lowered for tiny runs.
    """
    if min(generated_tokens, iterations, multiple, round_to) < 1:
        raise ValueError("all arguments must be >= 1")
    return -(-multiple * generated_tokens // (iterations * round_to)) * round_to


def first_evaluation_at(
    ledger: Mapping[str, Any], budget: float, metric: str, unit: str = "generated_tokens"
) -> dict[str, Any]:
    """First evaluation reporting ``metric`` with ``unit >= budget`` in a :meth:`ComputeLedger.summary`.

    Never interpolates and never picks a better later evaluation; raises :class:`BudgetNotReached`.
    Ours: an evaluation inside a generation block (possible with HF's ``eval_strategy="steps"``) is
    skipped, because its tokens are charged but not all of their updates are applied.
    """
    if unit not in UNITS:
        raise ValueError(f"unknown budget unit {unit!r}; use one of {UNITS}")
    if unit == "generated_tokens" and ledger["uncounted_generate_calls"]:
        raise ValueError(
            f"{ledger['uncounted_generate_calls']} generate() calls were not charged: the token count of this "
            "run is only a lower bound"
        )
    points = [e for e in ledger["evaluations"] if metric in e["metrics"]]
    if not points:
        raise BudgetNotReached(f"no evaluation reports {metric!r}")
    used = [e[unit] for e in points]
    if used != sorted(used):
        raise ValueError(f"evaluations are not in order of {unit}: {used}")
    for e in points:
        if e[unit] >= budget and e["block_complete"]:
            value = float(e["metrics"][metric])  # ExperimentRecorder writes NaN and inf as strings
            if not math.isfinite(value):
                raise ValueError(f"{metric!r} is {value} at the budget")
            return {
                "value": value,
                "overshoot": e[unit] - budget,
                "step": e["step"],
                **{u: e[u] for u in UNITS},
            }
    if used[-1] >= budget:
        raise BudgetNotReached(
            f"the evaluations at or after the budget {budget} are inside an unfinished generation block"
        )
    raise BudgetNotReached(f"the last evaluation is at {used[-1]} {unit}, before the budget {budget}")


def evaluations_at_budget(
    arms: Mapping[str, Sequence[Mapping[str, Any]]],
    budget: float,
    metric: str,
    unit: str = "generated_tokens",
) -> dict[str, dict[int, dict[str, Any]]]:
    """``{arm: {seed: first evaluation at or after the budget}}`` from ``record.json`` dicts.

    Refuses arms with different or repeated seeds, runs without a ledger, runs that did not reach the
    budget, and, for ``training_seconds``, runs that were not all measured on one hardware. It cannot
    check that the arms used the same evaluation items and sampling seeds. The paper's equal-time
    contrast interpolates each seed's slower curve at the faster run's time; that is not done here.
    """
    if not arms:
        raise ValueError("no arms to compare")
    out: dict[str, dict[int, dict[str, Any]]] = {}
    hardware: set[str] = set()
    for arm, records in arms.items():
        out[arm] = {}
        for record in records:
            seed = int(record["seed"])
            where = f"arm {arm!r}, seed {seed}"
            if seed in out[arm]:
                raise ValueError(f"{where} appears twice: one run per arm and seed")
            ledger = record.get(LEDGER_KEY)
            if ledger is None:
                raise ValueError(f"{where} has no compute ledger (track_compute was not used)")
            try:
                out[arm][seed] = first_evaluation_at(ledger, budget, metric, unit)
            except ValueError as exc:
                raise type(exc)(f"{where}: {exc}") from exc
            hardware.update(ledger["hardware"])
    seeds = {arm: sorted(points) for arm, points in out.items()}
    if len({tuple(s) for s in seeds.values()}) != 1 or not all(seeds.values()):
        raise ValueError(f"the arms do not have the same seeds: {seeds}")
    if unit == "training_seconds" and len(hardware) != 1:
        raise ValueError(f"training time is only comparable on one hardware, found {sorted(hardware)}")
    return out


_LR_KEYS = ("learning_rate", "lr_scheduler_type", "lr_scheduler_kwargs", "warmup_steps", "warmup_ratio")
_LABEL_KEYS = ("run_name", "study_id", "trainer.args.max_steps")  # the budget ends the run, not max_steps


def _config_changes(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    return [k for k in config_diff(a["config"], b["config"]) if k not in _LABEL_KEYS]


def _learning_rate_problem(baseline: Mapping[str, Any], control: Mapping[str, Any]) -> str | None:
    before, after = baseline[LEDGER_KEY]["setup"], control[LEDGER_KEY]["setup"]
    if not before or not after:
        return "the ledger does not show the learning rate (track_compute was not used)"
    if before["learning_rate"] == after["learning_rate"]:
        return "its learning rate is the baseline's"
    changes = _config_changes(baseline, control)
    other = [k for k in changes if not k.removeprefix("trainer.args.").startswith(_LR_KEYS)]
    other += [k for k in ("reward_funcs", "rollout_func") if before[k] != after[k]]
    if baseline.get("advantage_pipeline") != control.get("advantage_pipeline"):
        other.append("advantage_pipeline")
    return f"it also changes {other}" if other else None


def _same_input(a: Mapping[str, Any], b: Mapping[str, Any], name: str) -> bool | None:
    """Do two records name the same ``dataset`` / initial ``model``? ``None``: they do not show it."""
    a, b = a.get(name) or {}, b.get(name) or {}
    size, hashes = {
        "dataset": ("num_rows", ("content_sha256",)),
        "model": ("num_parameters", ("weights_sha256", "commit_hash")),
    }[name]
    shown = [k for k in (size, *hashes) if a.get(k) is not None and b.get(k) is not None]
    if size in shown and a[size] != b[size]:
        return False
    return next((bool(a[k] == b[k]) for k in shown if k != size), None)


def _auxiliary_share(records: Sequence[Mapping[str, Any]]) -> tuple[list[str], float]:
    """Auxiliary sources that generated anything in these runs, and their share of the budget tokens."""
    sources: set[str] = set()
    auxiliary = total = 0
    for record in records:
        for source, n in record[LEDGER_KEY]["tokens"].items():
            if source == EVALUATION or not n:
                continue
            total += n
            if source != ROLLOUT:
                sources.add(source)
                auxiliary += n
    return sorted(sources), auxiliary / max(1, total)


def control_checklist(
    arms: Mapping[str, Sequence[Mapping[str, Any]]],
    budget: float,
    metric: str,
    *,
    treatment: str,
    baseline: str,
    controls: Mapping[str, str],
    verifier: str | None = None,
    unit: str = "generated_tokens",
) -> dict[str, Any]:
    """Status of each of :data:`REQUIRED_CONTROLS` for the claim "treatment beats baseline at the budget".

    ``controls`` maps ``retuned_learning_rate`` and ``uninformative_signal`` (random or shuffled reward /
    credit / choice at the treatment's cost) to names in ``arms``; ``verifier`` names the reward's
    verifier. Each status is

    * ``missing``: not named, or no runs for it;
    * ``invalid``: runs exist but do not serve as this control (see ``detail``): not the baseline's seeds,
      budget not reached, the very runs of another arm, another dataset or initial model, or a
      difference in kind described next;
    * ``present`` (learning rate only): the records show another effective learning rate and otherwise
      the same config, dataset, initial weights, auxiliary token sources and *names* of reward
      functions, rollout function, reward transforms and advantage shapers;
    * ``declared``: nothing in the records contradicts the control, and the rest is the caller's word:
      dataset or weights without a hash in the record (over 200k rows, over 50M parameters without a
      hub commit), whether a signal was really uninformative, which verifier ran.

    The uninformative arm must have the treatment's dataset, initial weights and auxiliary sources (same
    names); ``detail`` gives both auxiliary token shares and the config keys that differ, not judged.
    Never checked: the code behind a name, constructor arguments of shapers and reward functions,
    callbacks, custom optimizers, the evaluation set.
    ``complete`` is true only if nothing is missing or invalid. It says the controls were run, not that
    the treatment beat them.
    """
    unknown = sorted(set(controls) - set(REQUIRED_CONTROLS[:2]))
    if unknown:
        raise ValueError(f"unknown controls {unknown}; use {REQUIRED_CONTROLS[:2]}")

    def same_runs(a: str, b: str) -> bool:  # ledgers hold wall-clock times: equal means the same run
        return any(x[LEDGER_KEY] == y[LEDGER_KEY] for x in arms[a] for y in arms[b])

    evaluations_at_budget({k: arms[k] for k in (treatment, baseline)}, budget, metric, unit)
    if same_runs(treatment, baseline):
        raise ValueError(f"treatment {treatment!r} and baseline {baseline!r} are the same runs")

    def check(name: str) -> tuple[str, str]:
        arm = controls.get(name)
        if arm is None or not arms.get(arm):
            return "missing", "no such arm was given" if arm is None else f"arm {arm!r} has no runs"
        try:
            evaluations_at_budget({k: arms[k] for k in (baseline, arm)}, budget, metric, unit)
        except ValueError as exc:
            return "invalid", str(exc)
        others = [a for c, a in controls.items() if c != name and arms.get(a)]
        for other in (treatment, baseline, *others):
            if same_runs(arm, other):
                return "invalid", f"arm {arm!r} has the runs of {other!r}, which already has another role"
        # The learning-rate arm is the baseline with one change; the uninformative arm is the treatment's twin.
        reference = baseline if name == "retuned_learning_rate" else treatment
        by_seed = {int(r["seed"]): r for r in arms[reference]}
        unverified: set[str] = set()
        changes: set[str] = set()
        for record in arms[arm]:
            twin = by_seed[int(record["seed"])]
            problem = _learning_rate_problem(twin, record) if reference == baseline else None
            changes.update(_config_changes(twin, record))
            for field in ("dataset", "model"):
                same = _same_input(twin, record, field)
                if same is None:
                    unverified.add(field)
                elif not same:
                    problem = f"its {field} is not that of {reference!r}"
            if problem is not None:
                return "invalid", f"arm {arm!r}, seed {record['seed']}: {problem}"
        (sources, share), (wanted, target) = _auxiliary_share(arms[arm]), _auxiliary_share(arms[reference])
        if sources != wanted:
            return "invalid", f"arm {arm!r} generates {sources} beside the rollout, {reference!r} {wanted}"
        detail = f"arm {arm!r}"
        if unverified:
            detail += f"; the records do not show whether {sorted(unverified)} is that of {reference!r}"
        if name == "uninformative_signal":
            detail += (
                "; the record does not show what its signal was; auxiliary share of the generated tokens "
                f"{share:.0%}, {treatment!r} {target:.0%}; config differences {sorted(changes)}"
            )
        return ("declared" if unverified or name == "uninformative_signal" else "present"), detail

    status = {name: check(name) for name in REQUIRED_CONTROLS[:2]}
    status["verifier_identity"] = ("declared", verifier) if verifier else ("missing", "no verifier was named")
    return {
        "controls": {name: {"status": s, "detail": d} for name, (s, d) in status.items()},
        "complete": all(s in ("present", "declared") for s, _ in status.values()),
    }
