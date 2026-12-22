"""Checkpoint contents and ResearchRL-specific resume state.

The HF ``Trainer`` (and therefore every TRL trainer) already saves, per ``checkpoint-<step>/``:

* model weights (``model.safetensors``),
* optimizer state (``optimizer.pt`` – for a ``HookedOptimizer`` this also holds the update-rule
  state and the nominal/applied/skipped step counters),
* LR scheduler (``scheduler.pt``), RNG states (``rng_state.pth``),
* ``trainer_state.json`` (global step, epoch, log history) from which the data-loader position is
  restored on resume.

ResearchRL adds ``research_rl_state.json`` (config version, policy version, step counters, data
progress, JSON algorithm state) and ``research_rl_components.pt`` (tensor state of registered
stateful components such as recurrent states or expert routers).

Run identity: ``research_rl_state.json`` also carries ``run_id``, ``config_sha256`` and ``config`` of the
run that wrote it, and ``<output_dir>/research_rl_run.json`` names the run that currently owns the
directory. ``resume_from_checkpoint=True`` only considers that run's checkpoints.
"""

from __future__ import annotations

import json
import os
import re
import warnings
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch

from research_rl.core.config import CONFIG_VERSION

RESEARCH_STATE_FILE = "research_rl_state.json"
COMPONENTS_FILE = "research_rl_components.pt"
RUN_MARKER_FILE = "research_rl_run.json"

# Files the HF Trainer writes that a full resume relies on.
REQUIRED_HF_FILES = {
    "optimizer": "optimizer.pt",
    "scheduler": "scheduler.pt",
    "rng_state": "rng_state.pth",
    "trainer_state": "trainer_state.json",
}
WEIGHT_FILES = (
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
    "adapter_model.safetensors",
    "adapter_model.bin",
)


class CheckpointError(ValueError):
    """A checkpoint must not be resumed (or a directory not be reused) without an explicit opt-in."""


def atomic_write_text(path: str | Path, text: str) -> Path:
    """Write via a temporary file + ``os.replace``: readers see the old or the new file, never half."""
    # 修正：直接 write_text 時若行程被殺，會留下半截檔案。
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)
    return path


@runtime_checkable
class StatefulComponent(Protocol):
    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state: Mapping[str, Any]) -> None: ...


def save_research_state(checkpoint_dir: str | Path, state: Mapping[str, Any]) -> Path:
    path = Path(checkpoint_dir)
    path.mkdir(parents=True, exist_ok=True)
    payload = {"config_version": CONFIG_VERSION, **state}
    out = path / RESEARCH_STATE_FILE
    return atomic_write_text(out, json.dumps(payload, indent=2, sort_keys=True))


def load_research_state(checkpoint_dir: str | Path) -> dict[str, Any]:
    path = Path(checkpoint_dir) / RESEARCH_STATE_FILE
    if not path.exists():
        return {}
    try:
        state = json.loads(path.read_text())
    except json.JSONDecodeError as exc:  # 修正：損壞的狀態檔要給出看得懂的錯誤
        raise CheckpointError(f"{path} is corrupt (not valid JSON): {exc}") from exc
    if not isinstance(state, dict):
        raise CheckpointError(f"{path} is corrupt (not a JSON object)")
    if state.get("config_version") != CONFIG_VERSION:
        raise ValueError(
            f"checkpoint {checkpoint_dir} has config_version {state.get('config_version')!r}, "
            f"this ResearchRL expects {CONFIG_VERSION!r}"
        )
    return state


def save_components(checkpoint_dir: str | Path, components: Mapping[str, StatefulComponent]) -> Path | None:
    if not components:
        return None
    out = Path(checkpoint_dir) / COMPONENTS_FILE
    tmp = out.with_name(f".{out.name}.tmp-{os.getpid()}")  # 修正：原子寫入
    torch.save({name: comp.state_dict() for name, comp in components.items()}, tmp)
    os.replace(tmp, out)
    return out


def load_components(
    checkpoint_dir: str | Path, components: Mapping[str, StatefulComponent], *, strict: bool = False
) -> list[str]:
    """Restore registered components; returns the names that were restored.

    ``strict=True`` raises :class:`CheckpointError` (before anything is restored) when a registered
    component has no saved state, including when the components file itself is missing.
    """
    path = Path(checkpoint_dir) / COMPONENTS_FILE
    if not components:
        return []
    if not path.exists():
        if strict:  # 修正：整個檔案不存在也是「沒有存檔狀態」
            raise CheckpointError(
                f"{path} does not exist, so the registered components {sorted(components)} have no saved "
                "state; pass allow_incomplete_checkpoint=True to resume with them in their initial state"
            )
        return []
    saved = torch.load(path, map_location="cpu", weights_only=True)
    missing = sorted(set(components) - set(saved))
    if strict and missing:  # 修正：少還原元件不可安靜通過；先檢查再動手，避免還原一半
        raise CheckpointError(
            f"{path} has no state for the registered components {missing} (saved: {sorted(saved)}); pass "
            "allow_incomplete_checkpoint=True to resume with those components in their initial state"
        )
    unused = sorted(set(saved) - set(components))
    if unused:
        warnings.warn(
            f"{path} holds state of components {unused} that are not registered in this run; it is ignored",
            UserWarning,
            stacklevel=2,
        )
    restored = []
    for name, comp in components.items():
        if name in saved:
            comp.load_state_dict(saved[name])
            restored.append(name)
    return restored


def checkpoint_inventory(checkpoint_dir: str | Path) -> dict[str, bool]:
    """Which resume-relevant artefacts exist in a checkpoint directory."""
    path = Path(checkpoint_dir)
    inv = {key: (path / fname).exists() for key, fname in REQUIRED_HF_FILES.items()}
    # 修正：多行程時 HF 寫的是 rng_state_<rank>.pth；optimizer 也可能是 .bin 或 FSDP／DeepSpeed 目錄。
    inv["rng_state"] = inv["rng_state"] or any(path.glob("rng_state_*.pth"))
    inv["optimizer"] = (
        inv["optimizer"]
        or (path / "optimizer.bin").exists()
        or any(d.is_dir() for pattern in ("optimizer_*", "global_step*") for d in path.glob(pattern))
    )
    inv["model_weights"] = any((path / f).exists() for f in WEIGHT_FILES)
    inv["research_state"] = (path / RESEARCH_STATE_FILE).exists()
    inv["components"] = (path / COMPONENTS_FILE).exists()
    return inv


def latest_checkpoint(output_dir: str | Path) -> str | None:
    from transformers.trainer_utils import get_last_checkpoint

    if not os.path.isdir(output_dir):
        return None
    return get_last_checkpoint(str(output_dir))


# ------------------------------------------------------------------ run identity / safe resume
def missing_for_resume(
    checkpoint_dir: str | Path,
    *,
    needs_components: bool,
    needs_research_state: bool = True,
    process_index: int = 0,
    world_size: int = 1,
) -> list[str]:
    """What an exact resume needs and ``checkpoint_dir`` lacks, as readable file names."""
    path = Path(checkpoint_dir)
    inv = checkpoint_inventory(path)
    rng = "rng_state.pth" if world_size <= 1 else f"rng_state_{process_index}.pth"
    inv["rng_state"] = (path / rng).exists()
    names = {**REQUIRED_HF_FILES, "rng_state": rng, "model_weights": "model weights"}
    if needs_research_state:
        names["research_state"] = RESEARCH_STATE_FILE
    if needs_components:
        names["components"] = COMPONENTS_FILE
    return [label for key, label in names.items() if not inv[key]]


def list_checkpoints(output_dir: str | Path) -> list[Path]:
    """``checkpoint-<step>`` directories in ``output_dir``, by increasing step."""
    found = []
    root = Path(output_dir)
    for d in root.iterdir() if root.is_dir() else ():
        m = re.fullmatch(r"checkpoint-(\d+)", d.name)
        if m and d.is_dir():
            found.append((int(m.group(1)), d))
    return [d for _, d in sorted(found)]


def checkpoint_run_id(checkpoint_dir: str | Path) -> str | None:
    """``run_id`` of the run that wrote the checkpoint (``None``: old format, no or unreadable state)."""
    try:
        state = json.loads((Path(checkpoint_dir) / RESEARCH_STATE_FILE).read_text())
    except (OSError, ValueError):
        return None
    run_id = state.get("run_id") if isinstance(state, dict) else None
    return run_id if isinstance(run_id, str) else None


def _corrupt_state(checkpoint_dir: Path) -> bool:
    """The state file exists but does not hold a JSON object (an old-format state is *not* corrupt)."""
    path = checkpoint_dir / RESEARCH_STATE_FILE
    try:
        return path.exists() and not isinstance(json.loads(path.read_text()), dict)
    except (OSError, ValueError):
        return True


def read_run_marker(output_dir: str | Path) -> str | None:
    """``run_id`` of the run that owns ``output_dir`` (``None`` if there is no readable marker)."""
    try:
        run_id = json.loads((Path(output_dir) / RUN_MARKER_FILE).read_text()).get("run_id")
    except (OSError, ValueError, AttributeError):
        return None
    return run_id if isinstance(run_id, str) else None


def write_run_marker(output_dir: str | Path, run_id: str, config_sha256: str | None) -> Path:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    payload = {"run_id": run_id, "config_sha256": config_sha256}
    return atomic_write_text(Path(output_dir) / RUN_MARKER_FILE, json.dumps(payload, indent=2))


def refuse_foreign_checkpoints(output_dir: str | Path, run_id: str) -> None:
    """Raise if ``output_dir`` already holds checkpoints that ``run_id`` did not write."""
    # 修正：新訓練混進舊檢查點後，resume_from_checkpoint=True 會安靜地接到另一輪。
    foreign = [d.name for d in list_checkpoints(output_dir) if checkpoint_run_id(d) != run_id]
    if foreign:
        raise CheckpointError(
            f"{output_dir} already holds checkpoints of another run ({', '.join(foreign)}). Use another "
            "run_name, resume that run with train(resume_from_checkpoint=True), or pass "
            "train(overwrite=True) to start over (the old checkpoints are moved to a superseded-* folder)"
        )


def archive_checkpoints(output_dir: str | Path, run_id: str) -> Path | None:
    """Move checkpoints not written by ``run_id`` to ``output_dir/superseded-<n>/`` (nothing is deleted)."""
    foreign = [d for d in list_checkpoints(output_dir) if checkpoint_run_id(d) != run_id]
    if not foreign:
        return None
    n = 1
    while (target := Path(output_dir) / f"superseded-{n}").exists():
        n += 1
    target.mkdir()
    for d in foreign:
        os.replace(d, target / d.name)
    return target


def find_resumable_checkpoint(
    output_dir: str | Path, *, allow_legacy: bool = False, allow_incomplete: bool = False
) -> str:
    """Newest checkpoint of the run that owns ``output_dir`` (what ``resume_from_checkpoint=True`` uses)."""
    dirs = list_checkpoints(output_dir)
    if not dirs:
        raise CheckpointError(f"no checkpoint found in {output_dir}")
    ids = {d: checkpoint_run_id(d) for d in dirs}
    owner = read_run_marker(output_dir)
    known = {i for i in ids.values() if i is not None}
    if owner is None and len(known) > 1:
        raise CheckpointError(
            f"{output_dir} holds checkpoints of several runs {sorted(known)} and no {RUN_MARKER_FILE}: pass the "
            "path of the checkpoint to resume explicitly"
        )
    if owner is None and known:
        owner = next(iter(known))
    own = [d for d in dirs if owner is not None and ids[d] == owner]
    # 沒有狀態檔＝存檔途中被中斷（或檔案遺失）：不可安靜跳過，交給完整性檢查報錯。
    # 修正：狀態檔損壞也一樣，不可安靜退回較舊的檢查點。
    stateless = [d for d in dirs if not (d / RESEARCH_STATE_FILE).exists() or _corrupt_state(d)]
    newest_own = own[-1] if own else None
    if stateless and (newest_own is None or dirs.index(stateless[-1]) > dirs.index(newest_own)):
        fallback = f" (the newest complete one of this run is {newest_own})" if newest_own else ""
        if _corrupt_state(stateless[-1]):  # allow_incomplete cannot help: loading it fails as well
            raise CheckpointError(
                f"{stateless[-1] / RESEARCH_STATE_FILE} is corrupt or unreadable, so it cannot be checked "
                f"which run wrote this checkpoint. Pass the path of a complete checkpoint{fallback}"
            )
        if not allow_incomplete:
            raise CheckpointError(
                f"checkpoint {stateless[-1]} is incomplete, missing: {RESEARCH_STATE_FILE}. Pass the path of a "
                f"complete checkpoint{fallback}, or allow_incomplete_checkpoint=True"
            )
        return str(stateless[-1])
    if newest_own is not None:
        return str(newest_own)
    legacy = [d for d in dirs if ids[d] is None]
    if legacy and allow_legacy:
        return str(legacy[-1])
    if legacy:
        raise CheckpointError(
            f"the checkpoints in {output_dir} ({', '.join(d.name for d in legacy)}) carry no run id (old "
            "ResearchRL format), so it cannot be checked which run wrote them; pass "
            "allow_legacy_checkpoint=True to resume from the newest one anyway"
        )
    raise CheckpointError(
        f"{output_dir} belongs to run {owner}, which has no checkpoint there; found only checkpoints of "
        f"other runs: {', '.join(f'{d.name} ({i})' for d, i in ids.items())}. Pass a path explicitly"
    )


# 這些欄位只是位置或標籤，不影響訓練，不列入續訓的設定比對。
_IGNORED_CONFIG_KEYS: frozenset[str] = frozenset({"output_dir", "tags", "data.notes"})


def config_diff(saved: Mapping[str, Any], current: Mapping[str, Any]) -> dict[str, list[Any]]:
    """``{"dotted.key": [saved, current]}`` of the training-relevant differences of two config dicts."""

    def flat(value: Any, prefix: str = "") -> Iterable[tuple[str, Any]]:
        if isinstance(value, Mapping) and value:
            for k, v in value.items():
                yield from flat(v, f"{prefix}.{k}" if prefix else str(k))
        else:
            yield prefix, value

    a, b = dict(flat(saved)), dict(flat(current))
    absent = "<absent>"
    return {
        k: [a.get(k, absent), b.get(k, absent)]
        for k in sorted(set(a) | set(b))
        if k not in _IGNORED_CONFIG_KEYS and a.get(k, absent) != b.get(k, absent)
    }
