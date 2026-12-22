"""Versioned experiment configuration.

A single :class:`ExperimentConfig` describes one run of one study: which model, which data,
which (TRL) trainer, which ResearchRL extensions. It round-trips through JSON/YAML and carries a
``config_version`` so that stored runs can be re-read after the schema evolves.

The ``trainer.args`` mapping is passed to the corresponding TRL ``*Config`` class (``SFTConfig``,
``GRPOConfig``, ...); ResearchRL does not re-declare TRL's hundreds of options. Two keys are owned by
the framework: ``seed`` and ``output_dir`` are replaced (with a warning) by the top-level settings.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CONFIG_VERSION = "1.0"

_SUPPORTED_DTYPES = ("float32", "bfloat16", "float16", "auto")


class ConfigError(ValueError):
    pass


_SAFE_COMPONENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]{0,127}")


# 修正：載入階段就檢查常見的 HF 數值參數（PyYAML 會把 1e-5 讀成字串）；其餘欄位由介面卡依 TRL 型別檢查。
_NUMERIC_TRAINER_ARGS = frozenset(
    """learning_rate weight_decay adam_beta1 adam_beta2 adam_epsilon max_grad_norm num_train_epochs max_steps
    per_device_train_batch_size per_device_eval_batch_size gradient_accumulation_steps warmup_steps
    logging_steps save_steps eval_steps save_total_limit label_smoothing_factor temperature top_p top_k min_p
    beta epsilon num_generations num_iterations steps_per_generation max_completion_length max_length
    data_seed""".split()  # noqa: SIM905
)


def numeric_string_error(key: str, value: str) -> ConfigError:
    hint = ""
    with contextlib.suppress(ValueError):
        hint = f"; write {float(value)!r} without quotes (YAML 1.1 needs the dot: 1.0e-5, not 1e-5)"
    return ConfigError(f"trainer.args.{key} must be a number, got the string {value!r}{hint}")


def _require_bool(name: str, value: Any) -> None:
    if not isinstance(value, bool):  # 修正："false" 這種字串為真值，會安靜地啟用選項
        raise ConfigError(f"{name} must be a bool (true/false without quotes), got {value!r}")


def _is_safe_path_component(value: Any) -> bool:
    """study_id / run_name become directory names: no separators, no '..', no leading dot."""
    # 修正：用 fullmatch（"$" 會放過尾端換行）；非字串一律不合格。
    return isinstance(value, str) and bool(_SAFE_COMPONENT.fullmatch(value)) and ".." not in value


@dataclass
class ModelSpec:
    """Where the policy weights come from."""

    name_or_path: str
    revision: str | None = None  # HF commit / tag; recorded in the experiment record
    dtype: str = "float32"
    trust_remote_code: bool = False

    def __post_init__(self) -> None:
        if self.dtype not in _SUPPORTED_DTYPES:
            raise ConfigError(f"model.dtype must be one of {_SUPPORTED_DTYPES}, got {self.dtype!r}")
        _require_bool("model.trust_remote_code", self.trust_remote_code)


@dataclass
class DataSpec:
    """Identity of the training data (the dataset object itself is passed at run time)."""

    name: str
    split: str = "train"
    revision: str | None = None
    notes: str = ""


@dataclass
class TrainerSpec:
    """Which registered trainer adapter to use and the raw TRL config arguments."""

    algorithm: str  # registry key: "sft", "dpo", "grpo", "rloo", "distillation", ...
    args: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.args, dict):
            raise ConfigError(f"trainer.args must be a mapping, got {self.args!r}")
        for key, value in self.args.items():
            if key in _NUMERIC_TRAINER_ARGS and isinstance(value, str):
                raise numeric_string_error(key, value)


@dataclass
class OptimSpec:
    """ResearchRL optimizer-extension settings (see :mod:`research_rl.optim`)."""

    hooked: bool = True  # wrap the TRL-created optimizer in HookedOptimizer
    # If set, gradient clipping is performed *inside* HookedOptimizer, after post-grad hooks/masks,
    # and the HF/TRL ``max_grad_norm`` is forced to 0 so the norm is never computed on masked grads.
    clip_in_wrapper: float | None = None
    # Skip the optimizer step entirely when every advantage in the accumulation window is zero
    # (RL trainers only). Counted separately from nominal steps.
    skip_zero_advantage_steps: bool = False
    # Precision of low-precision (bf16/fp16) trainable parameters, see HookedOptimizer: keep fp32
    # master weights, how the served weights are rounded ("nearest" | "stochastic"), and what to do
    # when low-precision trainable parameters have no masters ("warn" | "error" | "off"; the check is
    # done by HookedOptimizer, so with hooked=False "warn" does nothing and "error" is refused).
    # Stochastic rounding is seeded from the experiment seed.
    master_weights: bool = False
    write_rounding: str = "nearest"
    precision_check: str = "warn"
    # 修正：檢查點裡的更新規則狀態對不上目前規則時，True 在載入前報錯，False 只警告（HookedOptimizer）。
    strict_rule_state: bool = False

    def __post_init__(self) -> None:
        if self.write_rounding not in ("nearest", "stochastic"):
            raise ConfigError(
                f"optim.write_rounding must be 'nearest' or 'stochastic', got {self.write_rounding!r}"
            )
        if self.precision_check not in ("warn", "error", "off"):
            raise ConfigError(
                f"optim.precision_check must be 'warn', 'error' or 'off', got {self.precision_check!r}"
            )
        for name in ("hooked", "skip_zero_advantage_steps", "master_weights", "strict_rule_state"):
            _require_bool(f"optim.{name}", getattr(self, name))
        clip = self.clip_in_wrapper
        if clip is not None and (isinstance(clip, bool) or not isinstance(clip, (int, float))):
            raise ConfigError(f"optim.clip_in_wrapper must be a number or null, got {clip!r}")
        if self.write_rounding == "stochastic" and not self.hooked:
            raise ConfigError("optim.write_rounding='stochastic' needs optim.hooked=True")
        if self.master_weights and not self.hooked:
            raise ConfigError("optim.master_weights=True needs optim.hooked=True")
        if self.strict_rule_state and not self.hooked:
            raise ConfigError("optim.strict_rule_state=True needs optim.hooked=True")
        if self.precision_check == "error" and not self.hooked:
            raise ConfigError(
                "optim.precision_check='error' needs optim.hooked=True: the check is done by HookedOptimizer "
                "(without it, 'warn' and 'error' do nothing)"
            )


@dataclass
class ExperimentConfig:
    study_id: str
    model: ModelSpec
    data: DataSpec
    trainer: TrainerSpec
    seed: int = 0
    output_dir: str = "runs"
    run_name: str | None = None
    optim: OptimSpec = field(default_factory=OptimSpec)
    tags: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)  # free-form per-study settings
    config_version: str = CONFIG_VERSION

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Check the values; also called when a run is built (configs may be edited after loading)."""
        for section in (self.model, self.trainer, self.optim):
            section.__post_init__()
        # 修正：字串或布林 seed 以前要到 numpy 才報出看不懂的錯。
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ConfigError(f"seed must be an integer, got {self.seed!r}")
        if not isinstance(self.tags, (list, tuple)) or not all(isinstance(t, str) for t in self.tags):
            raise ConfigError(f"tags must be a list of strings, got {self.tags!r}")
        if not isinstance(self.extra, dict):
            raise ConfigError(f"extra must be a mapping, got {self.extra!r}")
        if not _is_safe_path_component(self.study_id):
            raise ConfigError(f"invalid study_id {self.study_id!r} (letters, digits, '-', '_', '.' only)")
        if self.run_name is not None and not _is_safe_path_component(self.run_name):
            raise ConfigError(f"invalid run_name {self.run_name!r} (letters, digits, '-', '_', '.' only)")
        # 修正：沒給 run_name 時，目錄名由 trainer.algorithm 組成，同樣不可逃出 output_dir。
        if not _is_safe_path_component(self.resolved_run_name):
            raise ConfigError(
                f"trainer.algorithm {self.trainer.algorithm!r} gives the unsafe default run name "
                f"{self.resolved_run_name!r} (letters, digits, '-', '_', '.' only)"
            )
        if self.config_version != CONFIG_VERSION:
            raise ConfigError(
                f"config_version {self.config_version!r} is not supported (expected {CONFIG_VERSION!r})"
            )

    # ------------------------------------------------------------------ serialisation
    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ExperimentConfig:
        raw = dict(raw)
        if "config_version" not in raw:
            raise ConfigError(
                f"config has no 'config_version' (expected {CONFIG_VERSION!r}); pre-versioning configs are rejected"
            )
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ConfigError(f"unknown top-level config keys: {sorted(unknown)}")
        try:
            raw["model"] = ModelSpec(**raw["model"])
            raw["data"] = DataSpec(**raw["data"])
            raw["trainer"] = TrainerSpec(**raw["trainer"])
            if "optim" in raw:
                raw["optim"] = OptimSpec(**raw["optim"])
        except TypeError as exc:  # unknown nested keys
            raise ConfigError(str(exc)) from exc
        except KeyError as exc:
            raise ConfigError(f"missing required config section {exc}") from exc
        return cls(**raw)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix in (".yaml", ".yml"):
            import yaml

            path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))
        else:
            path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=False))
        return path

    @classmethod
    def load(cls, path: str | Path) -> ExperimentConfig:
        path = Path(path)
        text = path.read_text()
        if path.suffix in (".yaml", ".yml"):
            import yaml

            raw = yaml.safe_load(text)
        else:
            raw = json.loads(text)
        if not isinstance(raw, dict):
            raise ConfigError(f"{path} does not contain a mapping")
        return cls.from_dict(raw)

    @property
    def resolved_run_name(self) -> str:
        return self.run_name or f"{self.trainer.algorithm}-seed{self.seed}"

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.study_id / self.resolved_run_name
