"""Glue between ResearchRL and TRL trainers.

* :class:`ResearchTrainerMixin` – mixed into any TRL trainer class; replaces the optimizer that
  TRL/Transformers creates with a :class:`HookedOptimizer` (works for every TRL trainer because
  it overrides ``create_optimizer`` instead of relying on ``optimizer_cls_and_kwargs``, which
  only ``SFTTrainer`` forwards), restores registered components on resume.
* :class:`ResearchCallback` – writes TRL log events, step counters and checkpoint extras to the
  :class:`ExperimentRecorder`.
* :class:`TrainerAdapter` – maps an :class:`ExperimentConfig` to a TRL ``*Config`` + trainer.
  Concrete adapters (``sft``, ``dpo``, ``grpo``, ``rloo``, ``distillation``) live next to this
  file and register themselves in :data:`research_rl.core.registry.TRAINERS`.
"""

from __future__ import annotations

import dataclasses
import os
import re
import uuid
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, TrainerCallback

from research_rl.core.checkpoint import (
    CheckpointError,
    StatefulComponent,
    archive_checkpoints,
    checkpoint_inventory,
    config_diff,
    find_resumable_checkpoint,
    load_components,
    load_research_state,
    missing_for_resume,
    refuse_foreign_checkpoints,
    save_components,
    save_research_state,
    write_run_marker,
)
from research_rl.core.config import (
    ConfigError,
    ExperimentConfig,
    ModelSpec,
    OptimSpec,
    numeric_string_error,
)
from research_rl.core.experiment import ExperimentRecorder, config_dict, config_sha256
from research_rl.optim.optimizer_wrapper import HookedOptimizer, unwrap_hooked
from research_rl.optim.update_interface import UpdateRule

_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def resolve_dtype(name: str) -> torch.dtype | str:
    return "auto" if name == "auto" else _DTYPES[name]


def load_causal_lm(spec: ModelSpec) -> PreTrainedModel:
    return AutoModelForCausalLM.from_pretrained(
        spec.name_or_path,
        revision=spec.revision,
        dtype=resolve_dtype(spec.dtype),
        trust_remote_code=spec.trust_remote_code,
    )


def load_tokenizer(spec: ModelSpec) -> Any:
    return AutoTokenizer.from_pretrained(
        spec.name_or_path, revision=spec.revision, trust_remote_code=spec.trust_remote_code
    )


def reject_data_parallel(n_gpu: int, model: Any = None) -> None:
    """Refuse HF's implicit ``nn.DataParallel`` (several visible GPUs, no distributed launcher).

    ``n_gpu`` is ``TrainingArguments.n_gpu``: above 1 only in that situation (and 1 for models that
    are split over devices). The refusal is tested with injected counts; NOT_TESTED on real GPUs.
    """
    # 修正：HF Trainer 會自動改用 nn.DataParallel，這條路徑從未驗證過，必須明確拒絕。
    quantized = getattr(model, "is_loaded_in_8bit", False) or getattr(model, "is_loaded_in_4bit", False)
    split = len(set((getattr(model, "hf_device_map", None) or {}).values())) > 1  # HF sets n_gpu=1 for these
    if n_gpu > 1 and not quantized and not split:
        raise RuntimeError(
            f"{n_gpu} GPUs are visible and the script was not started by a distributed launcher: HF Trainer "
            "would wrap the model in nn.DataParallel, which ResearchRL does not support. Select one GPU, "
            "e.g. CUDA_VISIBLE_DEVICES=0 python ... (or start it with torchrun / accelerate launch)"
        )


class ResearchTrainerMixin:
    """Mix *before* a TRL trainer class: ``class X(ResearchTrainerMixin, GRPOTrainer)``.

    ``master_weights``, ``write_rounding`` and ``precision_check`` are forwarded to
    :class:`HookedOptimizer` (see its docstring; ``rounding_seed`` is ``TrainingArguments.seed``).
    Setting ``master_weights=True`` or stochastic rounding implies the hooked optimizer. The
    precision check is done by :class:`HookedOptimizer`: without it, ``precision_check="warn"``
    does nothing and ``precision_check="error"`` is refused (``ValueError``).
    """

    def __init__(
        self,
        *args: Any,
        update_rules: Sequence[UpdateRule] = (),
        clip_in_wrapper: float | None = None,
        hooked_optimizer: bool = True,
        components: Mapping[str, StatefulComponent] | None = None,
        master_weights: bool = False,
        write_rounding: str = "nearest",
        precision_check: str = "warn",
        strict_rule_state: bool = False,
        **kwargs: Any,
    ) -> None:
        self._rr_rules = list(update_rules)
        self._rr_clip = clip_in_wrapper
        # Precision options of HookedOptimizer; stochastic rounding is seeded from TrainingArguments.seed.
        self._rr_precision: dict[str, Any] = {
            "master_weights": bool(master_weights),
            "write_rounding": write_rounding,
            "precision_check": precision_check,
        }
        self._rr_hooked = (
            hooked_optimizer
            or bool(update_rules)
            or clip_in_wrapper is not None
            or bool(master_weights)
            or write_rounding != "nearest"
        )
        if precision_check == "error" and not self._rr_hooked:
            raise ValueError(
                "precision_check='error' needs the HookedOptimizer (hooked_optimizer=True): the low-precision "
                "check is done by HookedOptimizer, without it the request would be silently ignored"
            )
        self._rr_strict_rule_state = bool(strict_rule_state)
        if self._rr_strict_rule_state and not self._rr_hooked:
            raise ValueError("strict_rule_state=True needs the HookedOptimizer (hooked_optimizer=True)")
        self.research_components: dict[str, StatefulComponent] = dict(components or {})
        if clip_in_wrapper is not None:
            training_args = kwargs.get("args")
            if training_args is not None and training_args.max_grad_norm not in (0, 0.0, None):
                raise ValueError(
                    "clip_in_wrapper is set: set the TRL config's max_grad_norm=0 so gradients are not "
                    "clipped twice (once by HF on unmasked grads, once inside HookedOptimizer)"
                )
        # TRL 1.18 也會拒絕，但要等載入與資料處理之後；這裡在建構前就擋下。
        reject_data_parallel(int(getattr(kwargs.get("args"), "n_gpu", 0)), kwargs.get("model"))
        # 修正：每一輪訓練有自己的識別碼；續訓時會改用檢查點裡的識別碼。
        self.research_run_id: str = uuid.uuid4().hex
        self._rr_resume_info: dict[str, Any] | None = None
        super().__init__(*args, **kwargs)
        reject_data_parallel(int(self.args.n_gpu), getattr(self, "model", None))  # type: ignore[attr-defined]
        if int(self.accelerator.num_processes) > 1:  # type: ignore[attr-defined]
            from accelerate.utils import broadcast_object_list

            ids = [self.research_run_id]  # 各行程共用主行程的識別碼（未在真實多 GPU 驗證）
            broadcast_object_list(ids)
            self.research_run_id = ids[0]

    def _rr_callback(self) -> ResearchCallback | None:
        for cb in self.callback_handler.callbacks:  # type: ignore[attr-defined]
            if isinstance(cb, ResearchCallback):
                return cb
        return None

    def create_optimizer(self, model: Any = None) -> Any:
        super().create_optimizer(model)  # type: ignore[misc]
        opt = self.optimizer  # type: ignore[has-type]
        # unwrap_hooked: a second train() hands back the AcceleratedOptimizer of the first one; wrapping it
        # again would run every rule twice and (master_weights) discard the inner wrapper's fp32 masters.
        if self._rr_hooked and unwrap_hooked(opt) is None:
            target = self.model if model is None else model  # type: ignore[attr-defined]
            hooked = HookedOptimizer(
                opt,
                target.named_parameters(),
                self._rr_rules,
                clip_norm=self._rr_clip,
                rounding_seed=int(self.args.seed),  # type: ignore[attr-defined]
                strict_rule_state=self._rr_strict_rule_state,
                **self._rr_precision,
            )
            # HF clips *before* optimizer.step(); rules that need unclipped gradients check this flag.
            hooked.step_extras["hf_max_grad_norm"] = float(self.args.max_grad_norm or 0.0)  # type: ignore[attr-defined]
            self.optimizer = hooked
        return self.optimizer

    @property
    def hooked_optimizer(self) -> HookedOptimizer | None:
        return unwrap_hooked(getattr(self, "optimizer", None))

    def train(
        self,
        resume_from_checkpoint: str | os.PathLike[str] | bool | None = None,
        *,
        overwrite: bool = False,
        allow_incomplete_checkpoint: bool = False,
        allow_config_change: bool = False,
        allow_legacy_checkpoint: bool = False,
        **kwargs: Any,
    ) -> Any:
        """TRL's ``train`` with resume checks.

        * A fresh start (no resume) in an ``output_dir`` with another run's checkpoints is refused;
          ``overwrite=True`` moves them to ``superseded-<n>/`` instead (nothing is deleted).
        * ``resume_from_checkpoint=True`` picks the newest checkpoint *of the run that owns the
          directory*; a path resumes exactly that checkpoint.
        * ``allow_incomplete_checkpoint``: resume although optimizer, scheduler, RNG, ResearchRL state or
          component files are missing (those parts restart from their initial state). Weights and
          ``trainer_state.json`` are always required.
        * ``allow_config_change``: resume although the experiment config differs from the checkpoint's.
          The optimizer and LR-scheduler state (including the learning rate) still come from the
          checkpoint; ``record.json`` says so under ``resume_history``.
        * ``allow_legacy_checkpoint``: resume checkpoints without run id / config hash (old format).
        """
        out_dir = self.args.output_dir  # type: ignore[attr-defined]
        self._rr_resume_info = None
        if overwrite and resume_from_checkpoint:
            raise ValueError(
                "overwrite=True starts a new run; it cannot be combined with resume_from_checkpoint"
            )
        if resume_from_checkpoint is True:
            resume_from_checkpoint = find_resumable_checkpoint(
                out_dir, allow_legacy=allow_legacy_checkpoint, allow_incomplete=allow_incomplete_checkpoint
            )
        if resume_from_checkpoint:
            resume_from_checkpoint = os.fspath(resume_from_checkpoint)  # type: ignore[arg-type]
            self._rr_prepare_resume(
                resume_from_checkpoint,
                allow_incomplete=allow_incomplete_checkpoint,
                allow_config_change=allow_config_change,
                allow_legacy=allow_legacy_checkpoint,
            )
        else:
            resume_from_checkpoint = None
            if overwrite:
                if self.is_world_process_zero():  # type: ignore[attr-defined]
                    archive_checkpoints(out_dir, self.research_run_id)
                self.accelerator.wait_for_everyone()  # type: ignore[attr-defined]
            refuse_foreign_checkpoints(out_dir, self.research_run_id)
        try:
            return super().train(resume_from_checkpoint=resume_from_checkpoint, **kwargs)  # type: ignore[misc]
        except BaseException as exc:  # 修正：訓練中斷時紀錄要變成失敗（含 KeyboardInterrupt），再原樣拋出
            callback = self._rr_callback()
            if callback is not None:
                callback.on_failure(self.state, exc)  # type: ignore[attr-defined]
            raise

    def _rr_prepare_resume(
        self, checkpoint: str, *, allow_incomplete: bool, allow_config_change: bool, allow_legacy: bool
    ) -> None:
        """Check completeness, run identity and config of ``checkpoint``, then restore the components."""
        callback = self._rr_callback()
        if not os.path.isdir(checkpoint):
            raise CheckpointError(f"checkpoint {checkpoint} does not exist")
        # 修正：續訓前核對完整性；HF 缺 optimizer.pt／scheduler.pt 時會安靜地從頭開始。
        missing = missing_for_resume(
            checkpoint,
            needs_components=bool(self.research_components),
            needs_research_state=callback is not None,
            process_index=int(self.args.process_index),  # type: ignore[attr-defined]
            world_size=int(self.args.world_size),  # type: ignore[attr-defined]
        )
        fatal = [m for m in missing if m in ("trainer_state.json", "model weights")]
        if missing and (fatal or not allow_incomplete):
            hint = (
                f"{fatal} cannot be done without"
                if fatal
                else "pass allow_incomplete_checkpoint=True to resume anyway (those parts then restart from "
                "their initial state and the result differs from an uninterrupted run)"
            )
            raise CheckpointError(
                f"checkpoint {checkpoint} is incomplete, missing: {', '.join(missing)} (interrupted save, "
                f"partial copy or save_only_model=True?); {hint}"
            )
        if missing:
            warnings.warn(
                f"resuming from the incomplete checkpoint {checkpoint}; missing: {', '.join(missing)}",
                UserWarning,
                stacklevel=3,
            )
        state = load_research_state(checkpoint)  # validates config_version
        diff: dict[str, list[Any]] = {}
        current = callback.config if callback is not None else None
        if state and callback is not None:
            unidentified = not state.get("run_id") or (current is not None and not state.get("config_sha256"))
            if unidentified and not allow_legacy:  # 修正：舊格式檢查點需要明確允許
                raise CheckpointError(
                    f"checkpoint {checkpoint} has no run id / config hash (old ResearchRL format), so it cannot "
                    "be checked which run and config wrote it; pass allow_legacy_checkpoint=True to resume it"
                )
            if current is not None and state.get("config_sha256") not in (None, callback.config_sha256):
                saved = state.get("config")
                try:  # 檢查點之後才新增的設定鍵，以預設值補上，不算設定改動
                    saved = config_dict(ExperimentConfig.from_dict(saved))  # type: ignore[arg-type]
                except (ConfigError, TypeError, ValueError):
                    pass  # 無法解析就直接比原始內容
                diff = (
                    config_diff(saved, current)
                    if isinstance(saved, Mapping)
                    else {"config_sha256": [state["config_sha256"], callback.config_sha256]}
                )
            if diff and not allow_config_change:  # 修正：設定被改動不可安靜續訓
                listing = "; ".join(f"{k}: {old!r} -> {new!r}" for k, (old, new) in diff.items())
                raise CheckpointError(
                    f"the config differs from the one checkpoint {checkpoint} was written with: {listing}. Use the "
                    "original config or another run_name, or pass allow_config_change=True (the optimizer and "
                    "LR-scheduler state, including the learning rate, still come from the checkpoint)"
                )
        # 元件最後才還原：前面的檢查都不會留下改了一半的狀態。
        load_components(checkpoint, self.research_components, strict=not allow_incomplete)
        if state.get("run_id"):
            self.research_run_id = str(state["run_id"])
        inv = checkpoint_inventory(checkpoint)
        # HF restores optimizer and scheduler only together.
        restored = inv["optimizer"] and inv["scheduler"]
        self._rr_resume_info = {
            "checkpoint": checkpoint,
            "run_id": state.get("run_id"),
            "missing": missing,
            "config_changes": diff,
            "optimizer_and_scheduler_state": "checkpoint" if restored else "reinitialized",
        }
        if diff:
            warnings.warn(
                f"resuming with a changed config ({', '.join(diff)}); the effective optimizer and scheduler state "
                f"is: {self._rr_resume_info['optimizer_and_scheduler_state']}",
                UserWarning,
                stacklevel=3,
            )

    def save_model(self, output_dir: str | None = None, _internal_call: bool = False) -> None:
        super().save_model(output_dir, _internal_call)  # type: ignore[misc]
        callback = self._rr_callback()
        if not _internal_call and callback is not None:  # 記錄使用者明確存下的模型
            callback.note_saved_model(output_dir or self.args.output_dir)  # type: ignore[attr-defined]


def precision_info(model: torch.nn.Module, optim: OptimSpec) -> dict[str, Any]:
    """``{"param_dtypes": {dtype: #trainable tensors}, "master_weights", "write_rounding"}`` for the record."""
    dtypes: dict[str, int] = {}
    for p in model.parameters():
        if p.requires_grad:
            key = str(p.dtype).removeprefix("torch.")
            dtypes[key] = dtypes.get(key, 0) + 1
    return {
        "param_dtypes": dict(sorted(dtypes.items())),
        "master_weights": bool(optim.master_weights),
        "write_rounding": optim.write_rounding,
    }


_CLASS_CACHE: dict[type, type] = {}


def research_trainer_class(trl_cls: type) -> type:
    """Return ``ResearchTrainerMixin`` combined with ``trl_cls`` (cached)."""
    if issubclass(trl_cls, ResearchTrainerMixin):
        return trl_cls
    if trl_cls not in _CLASS_CACHE:
        _CLASS_CACHE[trl_cls] = type(f"Research{trl_cls.__name__}", (ResearchTrainerMixin, trl_cls), {})
    return _CLASS_CACHE[trl_cls]


class ResearchCallback(TrainerCallback):
    """Feeds the experiment recorder and writes ResearchRL extras into each checkpoint."""

    def __init__(
        self, recorder: ExperimentRecorder | None = None, config: ExperimentConfig | None = None
    ) -> None:
        self.recorder = recorder
        # Snapshot of the config the run was built with; None for hand-built trainers (nothing to compare).
        self.config = None if config is None else config_dict(config)
        self.config_sha256 = None if config is None else config_sha256(config)
        self._training = False
        self._saved_checkpoints = 0
        self._saved_models: list[str] = []
        self.trainer: Any = None
        self.extra_state: dict[str, Any] = {}  # algorithm-specific JSON state (set by adapters)

    def bind(self, trainer: Any) -> None:
        self.trainer = trainer

    def _counters(self, state: Any) -> dict[str, int]:
        opt = unwrap_hooked(getattr(self.trainer, "optimizer", None)) if self.trainer is not None else None
        if opt is None:
            return {
                "nominal": int(state.global_step),
                "applied": int(state.global_step),
                "skipped": 0,
                "global_step": int(state.global_step),
            }
        return {
            "nominal": opt.nominal_steps,
            "applied": opt.applied_updates,
            "skipped": opt.skipped_steps,
            "global_step": int(state.global_step),
        }

    def on_train_begin(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
        check = getattr(self.trainer, "_rr_check_every_step_rules", None)
        if check is not None:  # 設定驗證要在動到舊紀錄之前完成
            check()
        self._training = True
        run_id = getattr(self.trainer, "research_run_id", None)
        if run_id is not None and state.is_world_process_zero:
            write_run_marker(args.output_dir, run_id, self.config_sha256)
        if self.recorder is None:
            return
        # HF has already restored trainer_state.json here when resuming from a checkpoint.
        if int(state.global_step) > 0:
            self.recorder.resume_from(int(state.global_step))
        else:
            self.recorder.begin()
        for stale in ("error", "finished_unix"):  # 同一個物件失敗後再訓練：不可留下上一次的錯誤
            self.recorder.record.pop(stale, None)
        self.recorder.record["status"] = "created"
        self.recorder.record["run_id"] = run_id
        self.recorder.record["num_processes"] = int(args.world_size)
        info = getattr(self.trainer, "_rr_resume_info", None)
        if info is not None:  # 修正：紀錄實際生效的最佳化器／排程狀態，而不是設定檔裡的數字
            optimizer = kw.get("optimizer")
            groups = getattr(optimizer, "param_groups", None) or []
            self.recorder.record.setdefault("resume_history", []).append(
                {
                    **info,
                    "global_step": int(state.global_step),
                    "effective_learning_rates": [float(g["lr"]) for g in groups],
                }
            )
        self.recorder._flush()

    def on_log(
        self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kw: Any
    ) -> None:
        if self.recorder is None or not logs:
            return
        counters = self._counters(state)
        self.recorder.log_metrics(
            state.global_step,
            {**logs, "rr/applied_updates": counters["applied"], "rr/skipped_steps": counters["skipped"]},
        )
        self.recorder.set_steps(**counters)

    def on_save(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
        self._saved_checkpoints += 1
        ckpt = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        counters = self._counters(state)
        if not state.is_world_process_zero:  # 修正：只有主行程寫框架狀態、元件檔與紀錄
            if self.recorder is not None:
                self.recorder.set_steps(**counters)
            return
        identity: dict[str, Any] = {}
        run_id = getattr(self.trainer, "research_run_id", None)
        if run_id is not None:  # 修正：檢查點要能辨識是哪一輪、哪一份設定寫的
            identity["run_id"] = run_id
        if self.config is not None:
            identity["config_sha256"] = self.config_sha256
            identity["config"] = self.config
        # 元件檔先寫、狀態檔最後寫：有狀態檔就代表框架的部分已寫完。
        if self.trainer is not None:
            save_components(ckpt, getattr(self.trainer, "research_components", {}))
        save_research_state(
            ckpt,
            {
                **identity,
                "global_step": int(state.global_step),
                "epoch": float(state.epoch or 0.0),
                "policy_version": counters["applied"],
                "steps": counters,
                "algorithm_state": dict(self.extra_state),
            },
        )
        if self.recorder is not None:
            self.recorder.set_steps(**counters)
            self.recorder.add_checkpoint(ckpt, state.global_step)

    def on_train_end(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
        self._training = False
        status = "completed"
        if int(state.global_step) == 0:  # 修正：0 步不可算完成
            status = "no_steps"
            warnings.warn(
                "training ended without a single optimizer step (too little data for one batch? max_steps=0?): "
                "nothing was learned; record.json status is 'no_steps'",
                UserWarning,
                stacklevel=2,
            )
        self._note_artifacts()
        if self._nothing_saved() and state.is_world_process_zero:  # 修正：整輪沒有存檔要明講
            warnings.warn(
                "this run saved no checkpoint and no model (save_strategy='no' is the default): the trained "
                "weights are lost when the process ends. Call run.trainer.save_model(<dir>) now, or set "
                "trainer.args.save_strategy='steps' / save_steps",
                UserWarning,
                stacklevel=2,
            )
        if self.recorder is not None:
            self.recorder.set_steps(**self._counters(state))
            self._note_dither()
            self.recorder.finalize(status)

    def _note_dither(self) -> None:
        """A dither changed the starting weights (``research_rl.frontier.served_policy``): keep it in the record.

        Never raises: it runs while a run is being closed, and must not hide the error that ended it.
        """
        if self.recorder is None or self.trainer is None:
            return
        try:
            from research_rl.frontier import served_policy  # lazy: frontier imports the trainers

            # The trainer state still has the record if a dithered run was resumed without its callback.
            dither = served_policy._saved_record(self.trainer.state.stateful_callbacks)
            dither = dither or served_policy.dither_record(self.trainer.model)
        except Exception as error:
            warnings.warn(f"could not read the dither record: {error!r}", UserWarning, stacklevel=2)
            return
        if dither is not None:
            self.recorder.record.setdefault("precision", {})["served_dither"] = dither

    def _nothing_saved(self) -> bool:
        earlier = self.recorder.record["checkpoints"] if self.recorder is not None else []
        return not (self._saved_checkpoints or self._saved_models or earlier)

    def _note_artifacts(self) -> None:
        if self.recorder is not None:
            self.recorder.record["saved_artifacts"] = {
                "checkpoints": len(self.recorder.record["checkpoints"]),
                "models": list(self._saved_models),
                "nothing_saved": self._nothing_saved(),
            }

    def note_saved_model(self, path: str) -> None:
        """A model was saved explicitly (``trainer.save_model``)."""
        self._saved_models.append(str(path))
        self._note_artifacts()
        if self.recorder is not None:
            self.recorder._flush()

    def on_failure(self, state: Any, exc: BaseException) -> None:
        """Mark the record ``failed``; an earlier run's files stay untouched if training never began."""
        recorder = self.recorder
        if recorder is None or recorder.deferred:
            return
        if self._training or recorder.record["status"] == "created":
            if self._training:
                recorder.set_steps(**self._counters(state))
                self._note_dither()
            self._training = False
            recorder.fail(exc)


@dataclass
class ResearchRun:
    """A configured run: the TRL trainer plus its recorder."""

    config: ExperimentConfig
    trainer: Any
    recorder: ExperimentRecorder | None
    callback: ResearchCallback
    info: dict[str, Any] = field(default_factory=dict)

    def train(
        self,
        resume_from_checkpoint: str | os.PathLike[str] | bool | None = None,
        *,
        overwrite: bool = False,
        allow_incomplete_checkpoint: bool = False,
        allow_config_change: bool = False,
        allow_legacy_checkpoint: bool = False,
    ) -> dict[str, Any]:
        """Train (or resume); the options are those of :meth:`ResearchTrainerMixin.train`."""
        self.trainer.train(
            resume_from_checkpoint=resume_from_checkpoint,
            overwrite=overwrite,
            allow_incomplete_checkpoint=allow_incomplete_checkpoint,
            allow_config_change=allow_config_change,
            allow_legacy_checkpoint=allow_legacy_checkpoint,
        )
        if self.recorder is None:
            return {}
        if not self.recorder.write:  # 非主行程沒有寫檔，不可讀主行程可能正在寫的檔案
            return dict(self.recorder.record)
        return ExperimentRecorder.load(self.recorder.run_dir)

    @property
    def hooked_optimizer(self) -> HookedOptimizer | None:
        return unwrap_hooked(getattr(self.trainer, "optimizer", None))


def check_arg_types(config_cls: type, args: Mapping[str, Any]) -> None:
    """Reject strings for purely numeric / boolean fields of a TRL config class (``ConfigError``)."""
    # 修正：YAML 把 1e-5 讀成字串時，以前要到建立最佳化器才報出看不懂的錯。
    for f in dataclasses.fields(config_cls):
        value = args.get(f.name)
        if not isinstance(value, str):
            continue
        text = f.type.__name__ if isinstance(f.type, type) else str(f.type)
        types = set(re.findall(r"[\w.]+", text)) - {"None", "NoneType", "Optional", "Union"}
        types -= {"typing.Optional", "typing.Union"}
        if types and types <= {"int", "float"}:
            raise numeric_string_error(f.name, value)
        if types == {"bool"}:
            raise ConfigError(
                f"trainer.args.{f.name} must be a bool without quotes, got the string {value!r}"
            )


class TrainerAdapter:
    """Base adapter. Subclasses set the class variables and may override ``trainer_kwargs``."""

    algorithm: ClassVar[str]
    trl_trainer_cls: ClassVar[type]
    trl_config_cls: ClassVar[type]
    # Honest labelling: SFT, DPO and distillation are *not* reinforcement learning.
    is_reinforcement_learning: ClassVar[bool] = False
    default_args: ClassVar[dict[str, Any]] = {}

    def build_trl_config(self, exp: ExperimentConfig) -> Any:
        args: dict[str, Any] = {
            "report_to": [],
            "save_strategy": "no",
            "logging_steps": 1,
            "use_cpu": not torch.cuda.is_available(),
            **self.default_args,
            **exp.trainer.args,
        }
        # 修正：這兩個欄位由框架決定，使用者寫了不同的值要警告。
        owned = {"seed": exp.seed, "output_dir": str(exp.run_dir / "trainer")}
        for key, used in owned.items():
            given = exp.trainer.args.get(key, used)
            if given != used:
                warnings.warn(
                    f"trainer.args.{key}={given!r} is ignored: ResearchRL uses {used!r} (set the top-level {key})",
                    UserWarning,
                    stacklevel=2,
                )
        args["output_dir"] = owned["output_dir"]
        args["seed"] = exp.seed
        args.setdefault("data_seed", exp.seed)
        if exp.optim.clip_in_wrapper is not None:
            args["max_grad_norm"] = 0.0
        valid = {f.name for f in dataclasses.fields(self.trl_config_cls)}
        unknown = set(args) - valid
        if unknown:
            raise ValueError(f"unknown {self.trl_config_cls.__name__} arguments: {sorted(unknown)}")
        check_arg_types(self.trl_config_cls, args)
        return self.trl_config_cls(**args)

    def trainer_kwargs(self, exp: ExperimentConfig, **algo_kwargs: Any) -> dict[str, Any]:
        """Algorithm-specific keyword arguments for the TRL trainer constructor."""
        return dict(algo_kwargs)

    def trainer_class(self) -> type:
        return research_trainer_class(self.trl_trainer_cls)

    def build(
        self,
        exp: ExperimentConfig,
        *,
        train_dataset: Any,
        model: PreTrainedModel | str | None = None,
        processing_class: Any = None,
        eval_dataset: Any = None,
        update_rules: Sequence[UpdateRule] = (),
        components: Mapping[str, StatefulComponent] | None = None,
        callbacks: Sequence[TrainerCallback] = (),
        record: bool = True,
        model_spec: ModelSpec | None = None,
        **algo_kwargs: Any,
    ) -> ResearchRun:
        if exp.trainer.algorithm != self.algorithm:
            raise ValueError(f"config asks for {exp.trainer.algorithm!r}, adapter is {self.algorithm!r}")
        # 修正：先驗證設定，才載入模型、建立紀錄器。
        exp.validate()
        if exp.optim.skip_zero_advantage_steps and not self.is_reinforcement_learning:
            raise ConfigError(
                f"optim.skip_zero_advantage_steps only applies to RL algorithms, not to {self.algorithm!r}"
            )
        trl_args = self.build_trl_config(exp)
        torch.manual_seed(exp.seed)
        # A model path passed here overrides exp.model for weights, tokenizer and the recorded identity.
        # ``model_spec``: where an already loaded ``model`` came from (tokenizer and recorded revision).
        spec = exp.model if model_spec is None else model_spec
        if isinstance(model, str):
            spec = dataclasses.replace(exp.model, name_or_path=model, revision=None)
        if model is None or isinstance(model, str):
            model = load_causal_lm(spec)
        if processing_class is None:
            processing_class = load_tokenizer(spec)
        # 修正：只有主行程寫紀錄；目錄裡的舊結果保留到訓練真的開始（defer）。
        is_main = int(trl_args.process_index) == 0
        recorder = ExperimentRecorder(exp, defer=True, write=is_main) if record else None
        callback = ResearchCallback(recorder, exp)
        trainer = self.trainer_class()(
            model=model,
            args=trl_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=[callback, *callbacks],
            update_rules=update_rules,
            clip_in_wrapper=exp.optim.clip_in_wrapper,
            hooked_optimizer=exp.optim.hooked,
            components=components,
            master_weights=exp.optim.master_weights,
            write_rounding=exp.optim.write_rounding,
            precision_check=exp.optim.precision_check,
            strict_rule_state=exp.optim.strict_rule_state,
            **self.trainer_kwargs(exp, **algo_kwargs),
        )
        callback.bind(trainer)
        if recorder is not None:
            recorder.set_model(trainer.model, spec.revision)
            recorder.set_dataset(train_dataset, exp.data.name)
            recorder.set_extra("precision", precision_info(trainer.model, exp.optim))
        return ResearchRun(config=exp, trainer=trainer, recorder=recorder, callback=callback)
