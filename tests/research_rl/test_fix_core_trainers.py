"""Regression tests of the 2026-12-03 core/trainer fixes (see docs/research_rl/CHANGES_2026-12-03_core_trainers.md)."""

from __future__ import annotations

import importlib
import importlib.util
import json
import shutil
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

# ruff: noqa: E402, I001
for _module in ("trl", "datasets", "accelerate"):  # 缺套件時整檔跳過，而不是收集失敗
    pytest.importorskip(_module)

from datasets import Dataset
from transformers import TrainerCallback, TrainingArguments

from research_rl.core import checkpoint as ckpt
from research_rl.core.config import ConfigError, DataSpec, ExperimentConfig, ModelSpec, OptimSpec, TrainerSpec
from research_rl.core.experiment import ExperimentRecorder
from research_rl.core.registry import Registry, RegistryError
from research_rl.models.expert_manager import ExpertManager
from research_rl.models.model_interface import fingerprint
from research_rl.models.tiny import build_tiny_llama
from research_rl.trainers import base, build_run, rl_common
from research_rl.trainers.base import ResearchCallback
from research_rl.trainers.multi_teacher import TeacherEnsemble

REPO = Path(__file__).resolve().parents[2]
SFT = Dataset.from_list(
    [{"prompt": f"{a}+{b}=", "completion": str(a + b)} for a in range(4) for b in range(4)]
)
PROMPTS = Dataset.from_list([{"prompt": f"{a}+{b}="} for a in range(4) for b in range(4)])


def reward(completions, **kwargs):
    return [float(len(c) % 3) + float(c.count("1")) for c in completions]


class Crash(TrainerCallback):
    def __init__(self, step):
        self.step = step

    def on_step_begin(self, args, state, control, **kwargs):
        if state.global_step == self.step:
            raise RuntimeError("boom at step")


def make_exp(tmp_path, algorithm="sft", name="run", optim=None, seed=0, **args):
    base_args = {"max_steps": 4, "learning_rate": 1e-3, "per_device_train_batch_size": 4, "use_cpu": True}
    if algorithm in ("grpo", "rloo"):
        base_args |= {"num_generations": 4, "max_completion_length": 8}
    return ExperimentConfig(
        study_id="fix",
        run_name=name,
        model=ModelSpec("tiny"),
        data=DataSpec("toy"),
        trainer=TrainerSpec(algorithm, {**base_args, **args}),
        optim=optim or OptimSpec(),
        seed=seed,
        output_dir=str(tmp_path),
    )


SAVE = {"save_strategy": "steps", "save_steps": 2, "save_only_model": False}


def make_run(tok, tmp_path, algorithm="sft", name="run", crash=None, model_seed=0, data=None, **args):
    kwargs = args.pop("build", {})
    if algorithm in ("grpo", "rloo"):
        kwargs = {"reward_funcs": reward, **kwargs}
    return build_run(
        make_exp(tmp_path, algorithm, name, **args),
        train_dataset=data or (SFT if algorithm == "sft" else PROMPTS),
        model=kwargs.pop("model", None) or build_tiny_llama(len(tok), seed=model_seed),
        processing_class=tok,
        callbacks=[Crash(crash)] if crash is not None else [],
        **kwargs,
    )


def crashed(tok, tmp_path, algorithm="sft", **kw):
    """A run with checkpoint-2 that died before step 4 finished; returns its trainer dir."""
    run = make_run(tok, tmp_path, algorithm, crash=3, **{**SAVE, **kw})
    with pytest.raises(RuntimeError, match="boom"):
        run.train()
    return run.config.run_dir / "trainer"


def record_of(run_dir):
    return json.loads((Path(run_dir) / "record.json").read_text())


def tree(run_dir):
    files = ("metrics.jsonl", "record.json", "config.json")
    return {f: (Path(run_dir) / f).read_bytes() for f in files}


def make_legacy(trainer_dir):
    for d in trainer_dir.glob("checkpoint-*"):
        p = d / ckpt.RESEARCH_STATE_FILE
        state = json.loads(p.read_text())
        for key in ("run_id", "config_sha256", "config"):
            state.pop(key)
        p.write_text(json.dumps(state))
    (trainer_dir / ckpt.RUN_MARKER_FILE).unlink()


# ================================================================ 逐位重現
@pytest.mark.integration
@pytest.mark.parametrize("algorithm", ["sft", "grpo"])
def test_crash_and_resume_is_bit_identical(tokenizer, tmp_path, algorithm):
    full = make_run(tokenizer, tmp_path, algorithm, name="full", **SAVE)
    full.train()
    crashed(tokenizer, tmp_path, algorithm)
    resumed = make_run(tokenizer, tmp_path, algorithm, model_seed=99, **SAVE)
    record = resumed.train(resume_from_checkpoint=True)
    assert fingerprint(resumed.trainer.model) == fingerprint(full.trainer.model)
    assert record["status"] == "completed" and "error" not in record
    assert [c["global_step"] for c in record["checkpoints"]] == [2, 4]
    rows = [json.loads(x) for x in (resumed.config.run_dir / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows if "loss" in r] == [1, 2, 3, 4]
    (history,) = record["resume_history"]
    assert history["optimizer_and_scheduler_state"] == "checkpoint" and history["config_changes"] == {}
    state = ckpt.load_research_state(resumed.config.run_dir / "trainer" / "checkpoint-4")
    assert state["run_id"] == record["run_id"] and state["config_sha256"] == record["config_sha256"]


# ================================================================ 1. 別輪的檢查點
@pytest.mark.integration
def test_fresh_run_in_a_directory_with_foreign_checkpoints(tokenizer, tmp_path):
    old = make_run(tokenizer, tmp_path, **SAVE)
    old.train()
    old_files = tree(old.config.run_dir)
    out = old.config.run_dir / "trainer"

    new = make_run(tokenizer, tmp_path, learning_rate=2e-3, **SAVE)
    with pytest.raises(ckpt.CheckpointError, match=r"run_name.*overwrite=True"):
        new.train()
    assert tree(old.config.run_dir) == old_files and not (out / "superseded-1").exists()

    # 明確選擇覆蓋；新的一輪在步驟 2 當掉，續訓只能接自己的檢查點。
    new = make_run(tokenizer, tmp_path, learning_rate=2e-3, crash=2, **{**SAVE, "save_steps": 1})
    with pytest.raises(RuntimeError, match="boom"):
        new.train(overwrite=True)
    assert sorted(d.name for d in (out / "superseded-1").iterdir()) == ["checkpoint-2", "checkpoint-4"]
    resumed = make_run(tokenizer, tmp_path, learning_rate=2e-3, **{**SAVE, "save_steps": 1})
    record = resumed.train(resume_from_checkpoint=True)
    assert record["resumed_from_step"] == 2 and record["steps"]["applied_updates"] == 4
    assert record["run_id"] == new.trainer.research_run_id != old.trainer.research_run_id


@pytest.mark.integration
def test_resume_true_ignores_copied_in_checkpoints_of_another_run(tokenizer, tmp_path):
    old = make_run(tokenizer, tmp_path, name="old", **SAVE)
    old.train()
    out = crashed(tokenizer, tmp_path, learning_rate=2e-3)  # own checkpoint-2 only
    shutil.copytree(old.config.run_dir / "trainer" / "checkpoint-4", out / "checkpoint-4")
    resumed = make_run(tokenizer, tmp_path, learning_rate=2e-3, **SAVE)
    assert resumed.train(resume_from_checkpoint=True)["resumed_from_step"] == 2

    (out / ckpt.RUN_MARKER_FILE).write_text(json.dumps({"run_id": "someone-else"}))
    with pytest.raises(ckpt.CheckpointError, match="other runs"):
        ckpt.find_resumable_checkpoint(out)
    (out / ckpt.RUN_MARKER_FILE).unlink()
    shutil.copytree(old.config.run_dir / "trainer" / "checkpoint-2", out / "checkpoint-7")
    with pytest.raises(ckpt.CheckpointError, match="several runs"):
        ckpt.find_resumable_checkpoint(out)


def test_resume_true_without_checkpoints(tokenizer, tmp_path):
    run = make_run(tokenizer, tmp_path)
    with pytest.raises(ValueError, match="no checkpoint found"):
        run.train(resume_from_checkpoint=True)
    with pytest.raises(ValueError, match="overwrite"):
        run.train(resume_from_checkpoint=True, overwrite=True)


# ================================================================ 2. 完整性
@pytest.mark.integration
@pytest.mark.parametrize(
    "missing",
    ["optimizer.pt", "scheduler.pt", "rng_state.pth", ckpt.RESEARCH_STATE_FILE, ckpt.COMPONENTS_FILE],
)
def test_incomplete_checkpoint_is_refused_unless_allowed(tokenizer, tmp_path, missing):
    out = crashed(tokenizer, tmp_path, "grpo")
    (out / "checkpoint-2" / missing).unlink()
    before = tree(out.parent)
    for resume in (True, out / "checkpoint-2"):  # os.PathLike 也要檢查
        run = make_run(tokenizer, tmp_path, "grpo", **SAVE)
        with pytest.raises(ckpt.CheckpointError, match=missing.replace(".", r"\.")):
            run.train(resume_from_checkpoint=resume)
        assert tree(out.parent) == before
    run = make_run(tokenizer, tmp_path, "grpo", **SAVE)
    record = run.train(resume_from_checkpoint=True, allow_incomplete_checkpoint=True)
    (history,) = record["resume_history"]
    assert history["missing"] == [missing]
    expected = "reinitialized" if missing in ("optimizer.pt", "scheduler.pt") else "checkpoint"
    assert history["optimizer_and_scheduler_state"] == expected


@pytest.mark.integration
def test_weights_and_trainer_state_cannot_be_waived(tokenizer, tmp_path):
    out = crashed(tokenizer, tmp_path)
    (out / "checkpoint-2" / "trainer_state.json").unlink()
    run = make_run(tokenizer, tmp_path, **SAVE)
    with pytest.raises(ckpt.CheckpointError, match="cannot be done without"):
        run.train(resume_from_checkpoint=True, allow_incomplete_checkpoint=True)


def test_load_components_strict_checks_before_restoring(tmp_path):
    class Comp:
        def __init__(self, v):
            self.v = v

        def state_dict(self):
            return {"v": self.v}

        def load_state_dict(self, state):
            self.v = state["v"]

    ckpt.save_components(tmp_path, {"a": Comp(1)})
    a = Comp(0)
    with pytest.raises(ckpt.CheckpointError, match="'b'"):
        ckpt.load_components(tmp_path, {"a": a, "b": Comp(0)}, strict=True)
    assert a.v == 0
    with pytest.warns(UserWarning, match="not registered"):
        ckpt.load_components(tmp_path, {"c": Comp(0)})
    assert [p.name for p in tmp_path.iterdir()] == [ckpt.COMPONENTS_FILE]  # no temp file left


def test_inventory_accepts_per_rank_rng_files(tmp_path):
    (tmp_path / "rng_state_0.pth").write_text("x")
    assert ckpt.checkpoint_inventory(tmp_path)["rng_state"]
    one = ckpt.missing_for_resume(tmp_path, needs_components=False)
    two = ckpt.missing_for_resume(tmp_path, needs_components=False, process_index=1, world_size=2)
    assert "rng_state.pth" in one and "rng_state_1.pth" in two


# ================================================================ 3. 設定改動
@pytest.mark.integration
def test_changed_learning_rate_is_refused_then_recorded(tokenizer, tmp_path):
    out = crashed(tokenizer, tmp_path)
    before = tree(out.parent)
    run = make_run(tokenizer, tmp_path, learning_rate=5e-2, **SAVE)
    with pytest.raises(ckpt.CheckpointError, match=r"trainer\.args\.learning_rate: 0\.001 -> 0\.05"):
        run.train(resume_from_checkpoint=True)
    assert tree(out.parent) == before
    run = make_run(tokenizer, tmp_path, learning_rate=5e-2, **SAVE)
    record = run.train(resume_from_checkpoint=True, allow_config_change=True)
    (history,) = record["resume_history"]
    assert history["config_changes"] == {"trainer.args.learning_rate": [0.001, 0.05]}
    assert history["optimizer_and_scheduler_state"] == "checkpoint"
    assert history["effective_learning_rates"] and max(history["effective_learning_rates"]) <= 1e-3


def test_config_diff_ignores_location_and_labels(tmp_path):
    from research_rl.core.experiment import config_dict

    a, b = config_dict(make_exp(tmp_path)), config_dict(make_exp(tmp_path / "moved"))
    b["tags"], b["data"]["notes"] = ["x"], "n"
    assert ckpt.config_diff(a, b) == {}
    b["seed"] = 3
    assert ckpt.config_diff(a, b) == {"seed": [0, 3]}


# ================================================================ 4. 舊格式
@pytest.mark.integration
def test_legacy_checkpoints_need_an_explicit_opt_in(tokenizer, tmp_path):
    full = make_run(tokenizer, tmp_path, name="full", **SAVE)
    full.train()
    out = crashed(tokenizer, tmp_path)
    make_legacy(out)
    for resume in (True, str(out / "checkpoint-2")):
        with pytest.raises(ckpt.CheckpointError, match="allow_legacy_checkpoint"):
            make_run(tokenizer, tmp_path, **SAVE).train(resume_from_checkpoint=resume)
    run = make_run(tokenizer, tmp_path, model_seed=5, **SAVE)
    record = run.train(resume_from_checkpoint=True, allow_legacy_checkpoint=True)
    assert record["status"] == "completed" and record["resume_history"][0]["run_id"] is None
    assert fingerprint(run.trainer.model) == fingerprint(full.trainer.model)
    # 之後存下的檢查點已是新格式，可直接續訓。
    assert ckpt.find_resumable_checkpoint(out).endswith("checkpoint-4")


# ================================================================ 5-9. 紀錄檔
@pytest.mark.integration
def test_rebuild_does_not_touch_earlier_results(tokenizer, tmp_path):
    run = make_run(tokenizer, tmp_path)
    run.train()
    before = tree(run.config.run_dir)
    with pytest.raises(ValueError, match="lerning_rate"):
        make_run(tokenizer, tmp_path, lerning_rate=1)
    make_run(tokenizer, tmp_path)  # built, never trained
    assert tree(run.config.run_dir) == before
    make_run(tokenizer, tmp_path).train()  # fresh training replaces them, the old ones are kept aside
    assert (run.config.run_dir / "record.json.prev").read_bytes() == before["record.json"]
    assert (run.config.run_dir / "metrics.jsonl.prev").read_bytes() == before["metrics.jsonl"]


def test_failing_hf_load_leaves_the_record_alone(tokenizer, tmp_path):
    out = crashed(tokenizer, tmp_path)
    (out / "checkpoint-2" / "model.safetensors").write_text("garbage")
    before = tree(out.parent)
    with pytest.raises(Exception):  # noqa: B017  (whatever safetensors raises)
        make_run(tokenizer, tmp_path, **SAVE).train(resume_from_checkpoint=True)
    assert tree(out.parent) == before


def test_atomic_writes(tmp_path, monkeypatch):
    rec = ExperimentRecorder(make_exp(tmp_path))
    good = (rec.run_dir / "record.json").read_text()
    state = ckpt.save_research_state(tmp_path / "c", {"a": 1})
    good_state = state.read_text()
    monkeypatch.setattr(ckpt.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("killed")))
    with pytest.raises(OSError):
        rec.set_extra("x", 1)
    with pytest.raises(OSError):
        ckpt.save_research_state(tmp_path / "c", {"a": 2})
    assert (rec.run_dir / "record.json").read_text() == good and state.read_text() == good_state


def test_corrupt_record_and_metrics_warn(tmp_path):
    exp = make_exp(tmp_path)
    rec = ExperimentRecorder(exp)
    rec.log_metrics(1, {"loss": 1.0})
    torn = (rec.run_dir / "record.json").read_text()[:50]
    (rec.run_dir / "record.json").write_text(torn)
    with (rec.run_dir / "metrics.jsonl").open("a") as f:
        f.write('{"step": 2, "lo')
    with pytest.warns(UserWarning) as caught:
        again = ExperimentRecorder(exp)
    text = " ".join(str(w.message) for w in caught)
    assert "record.json is corrupt" in text and "ignored 1 corrupt line" in text
    assert (rec.run_dir / "record.json.corrupt").read_text() == torn
    again.resume_from(1)
    assert again.history("loss") == [1.0]
    (tmp_path / ckpt.RESEARCH_STATE_FILE).write_text("{")
    with pytest.raises(ckpt.CheckpointError, match="corrupt"):
        ckpt.load_research_state(tmp_path)


@pytest.mark.parametrize("exc", [RuntimeError, KeyboardInterrupt])
def test_crash_is_recorded_as_failed(tokenizer, tmp_path, exc):
    class Boom(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            if state.global_step == 3:
                raise exc("boom")

    run = make_run(tokenizer, tmp_path)
    run.trainer.add_callback(Boom())
    with pytest.raises(exc):
        run.train()
    record = record_of(run.config.run_dir)
    assert record["status"] == "failed" and record["steps"]["global_step"] == 3
    assert record["error"] == {"type": exc.__name__, "message": "boom"}


def test_resume_in_the_same_process_keeps_the_metric_history(tokenizer, tmp_path):
    run = make_run(tokenizer, tmp_path, crash=3, **SAVE)
    with pytest.raises(RuntimeError):
        run.train()
    run.trainer.callback_handler.callbacks = [
        c for c in run.trainer.callback_handler.callbacks if not isinstance(c, Crash)
    ]
    record = run.train(resume_from_checkpoint=True)
    rows = [json.loads(x) for x in (run.config.run_dir / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows if "loss" in r] == [1, 2, 3, 4] and record["status"] == "completed"
    assert "error" not in record


def test_zero_step_training_is_not_completed(tokenizer, tmp_path):
    with pytest.warns(UserWarning, match="without a single optimizer step"):
        run = make_run(tokenizer, tmp_path, "grpo", data=PROMPTS.select(range(1)), per_device_train_batch_size=8)
        record = run.train()
    assert record["steps"]["global_step"] == 0 and record["status"] == "no_steps"


def test_nothing_saved_is_flagged(tokenizer, tmp_path):
    run = make_run(tokenizer, tmp_path)
    with pytest.warns(UserWarning, match="saved no checkpoint"):
        record = run.train()
    assert record["status"] == "completed" and record["saved_artifacts"]["nothing_saved"] is True
    run.trainer.save_model(str(tmp_path / "final"))
    artifacts = record_of(run.config.run_dir)["saved_artifacts"]
    assert artifacts["nothing_saved"] is False and artifacts["models"] == [str(tmp_path / "final")]

    saved = make_run(tokenizer, tmp_path, name="saved", **SAVE)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        record = saved.train()
    assert not [w for w in caught if "saved no checkpoint" in str(w.message)]
    assert record["saved_artifacts"] == {"checkpoints": 2, "models": [], "nothing_saved": False}


# ================================================================ 10. 多行程（模擬，未跑真實 DDP）
def test_only_the_main_process_writes(tmp_path, monkeypatch):
    exp = make_exp(tmp_path)
    main = ExperimentRecorder(exp)
    main.log_metrics(1, {"loss": 1.0})
    monkeypatch.setenv("RANK", "1")
    other = ExperimentRecorder(exp)  # 預設由 rank 判斷
    monkeypatch.delenv("RANK")
    assert not other.write and len((main.run_dir / "metrics.jsonl").read_text().splitlines()) == 1

    args = SimpleNamespace(output_dir=str(tmp_path / "out"), world_size=2)
    callbacks = [ResearchCallback(main, exp), ResearchCallback(other, exp)]
    trainer = SimpleNamespace(optimizer=None, research_components={}, research_run_id="id")
    for cb, is_main in reversed(list(zip(callbacks, (True, False)))):
        cb.bind(trainer)
        state = SimpleNamespace(global_step=2, epoch=0.1, is_world_process_zero=is_main)
        cb.on_log(args, state, None, logs={"loss": 2.0})
        cb.on_save(args, state, None)
        exists = (tmp_path / "out" / "checkpoint-2" / ckpt.RESEARCH_STATE_FILE).exists()
        assert exists is is_main
        other.resume_from(2)
        other.finalize()
    rows = [json.loads(x) for x in (main.run_dir / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [1, 2]
    assert len(record_of(main.run_dir)["checkpoints"]) == 1


def test_rollout_counters_are_labelled_in_multi_process_runs(tmp_path):
    from research_rl.rollout.trajectory import TrajectoryBuffer

    for n in (1, 2):
        rec = ExperimentRecorder(make_exp(tmp_path, name=f"n{n}"))
        rl_common.RolloutRecordCallback(rec, TrajectoryBuffer(), n).record_counters()
        rollout = record_of(rec.run_dir)["rollout"]
        assert rollout.get("scope") == ("rank0_local" if n == 2 else None)


# ================================================================ 11-12. GPU（裝置數為注入值）
def test_data_parallel_is_refused(tokenizer, tmp_path, monkeypatch):
    base.reject_data_parallel(0)
    base.reject_data_parallel(1)
    base.reject_data_parallel(2, SimpleNamespace(is_loaded_in_4bit=True))  # HF does not wrap these
    monkeypatch.setattr(TrainingArguments, "n_gpu", property(lambda self: 2))
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
        make_run(tokenizer, tmp_path)


def smoke_script():
    spec = importlib.util.spec_from_file_location(
        "cuda_smoke_test", REPO / "scripts" / "gpu" / "cuda_smoke_test.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cuda_smoke_pins_and_verifies_the_requested_card(tmp_path, monkeypatch):
    smoke = smoke_script()
    assert smoke.visible_devices_for(1, None) == "1"
    assert smoke.visible_devices_for(1, "3, 5") == "5"
    with pytest.raises(ValueError):
        smoke.visible_devices_for(1, "3")
    ok = {"device": "cuda:0", "device_uuid": "u1"}
    assert smoke.on_requested_device(ok, "u1")
    assert not smoke.on_requested_device(ok, "u2")
    assert not smoke.on_requested_device({"device": "cuda:0", "device_uuid": None}, None)
    assert not smoke.on_requested_device({"device": "cpu", "device_uuid": "u1"}, "u1")

    seen = {}

    def fake_run(cmd, env, check):
        seen["cvd"] = env["CUDA_VISIBLE_DEVICES"]
        Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(ok))
        return SimpleNamespace(returncode=0)

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(smoke.subprocess, "run", fake_run)
    for device, count, expected in (("cuda:1", 2, "1"), ("cuda:0", 2, "0")):
        assert smoke.run_trl_step(tmp_path / "t", torch.device(device), count) == ok
        assert seen["cvd"] == expected
    monkeypatch.setattr(smoke.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1))
    failed = smoke.run_trl_step(tmp_path / "t", torch.device("cuda:1"), 2)
    assert not smoke.on_requested_device(failed, "u1")


# ================================================================ 13-19
def test_config_value_types(tmp_path):
    raw = make_exp(tmp_path).to_dict()
    for section, key, value in (
        (None, "seed", "0"),
        (None, "seed", True),
        (None, "seed", 1.0),
        (None, "tags", "example"),
        (None, "extra", []),
        ("optim", "hooked", "false"),
        ("optim", "skip_zero_advantage_steps", "true"),
        ("optim", "clip_in_wrapper", "1.0"),
        ("model", "trust_remote_code", "no"),
        ("trainer", "args", []),
    ):
        bad = json.loads(json.dumps(raw))
        (bad if section is None else bad[section])[key] = value
        with pytest.raises(ConfigError, match=key):
            ExperimentConfig.from_dict(bad)
    path = make_exp(tmp_path).save(tmp_path / "c.yaml")
    path.write_text(path.read_text().replace("learning_rate: 0.001", "learning_rate: 1e-5"))
    with pytest.raises(ConfigError, match=r"learning_rate must be a number.*1\.0e-5"):
        ExperimentConfig.load(path)


def test_values_edited_after_loading_are_checked_at_build(tokenizer, tmp_path):
    for key, value, match in (
        ("learning_rate", "1e-5", "learning_rate"),
        ("ddp_timeout", "10", "ddp_timeout"),  # not in the load-time list: checked by TRL's field types
        ("bf16", "false", "bf16 must be a bool"),
    ):
        exp = make_exp(tmp_path)
        exp.trainer.args[key] = value
        with pytest.raises(ConfigError, match=match):
            build_run(
                exp, train_dataset=SFT, model=build_tiny_llama(len(tokenizer)), processing_class=tokenizer
            )
    assert not (tmp_path / "fix").exists()  # nothing was created


def test_string_fields_stay_allowed(tmp_path):
    from research_rl.trainers import get_adapter

    cfg = get_adapter("sft").build_trl_config(make_exp(tmp_path, run_name="1e5", pad_token="1"))
    assert cfg.run_name == "1e5" and cfg.pad_token == "1"


def test_owned_trainer_args_warn(tmp_path):
    from research_rl.trainers import get_adapter

    exp = make_exp(tmp_path)
    exp.trainer.args |= {"seed": 42, "output_dir": "/elsewhere"}
    with pytest.warns(UserWarning) as caught:
        cfg = get_adapter("sft").build_trl_config(exp)
    text = " ".join(str(w.message) for w in caught)
    assert "trainer.args.seed=42" in text and "trainer.args.output_dir='/elsewhere'" in text
    assert cfg.seed == 0 and cfg.output_dir.endswith("trainer")


def test_skip_flag_is_refused_for_non_rl(tokenizer, tmp_path):
    with pytest.raises(ConfigError, match="skip_zero_advantage_steps"):
        make_run(tokenizer, tmp_path, optim=OptimSpec(skip_zero_advantage_steps=True))


@pytest.mark.parametrize("algorithm", ["sft", "dpo"])
def test_model_path_override_moves_tokenizer_and_revision(tokenizer, tmp_path, monkeypatch, algorithm):
    from research_rl.trainers import dpo_adapter

    calls = {}

    def load_model(spec):
        calls["model"] = (spec.name_or_path, spec.revision)
        return build_tiny_llama(len(tokenizer), seed=0)

    def load_tok(spec):
        calls["tokenizer"] = (spec.name_or_path, spec.revision)
        return tokenizer

    monkeypatch.setattr(base, "load_causal_lm", load_model)
    monkeypatch.setattr(dpo_adapter, "load_causal_lm", load_model)
    monkeypatch.setattr(base, "load_tokenizer", load_tok)
    exp = make_exp(tmp_path, algorithm)
    exp.model = ModelSpec("CONFIG/model", revision="cfg-rev")
    data = SFT
    if algorithm == "dpo":
        data = Dataset.from_list([{"prompt": "1+1=", "chosen": "2", "rejected": "3"}] * 4)
    run = build_run(exp, train_dataset=data, model="OVERRIDE/path")
    assert calls == {"model": ("OVERRIDE/path", None), "tokenizer": ("OVERRIDE/path", None)}
    assert run.recorder.record["model"]["requested_revision"] is None


@pytest.mark.integration
def test_expert_manager_travels_with_rl_checkpoints(tokenizer, tmp_path):
    def build(experts, **kw):
        model = build_tiny_llama(len(tokenizer), seed=0)
        mgr = ExpertManager(model)
        mgr.attach([0])
        for name in experts:
            mgr.create_expert(name)
        if experts:
            mgr.set_trainable(experts[0])
            mgr.freeze_backbone()
            mgr.activate(experts[0])
        run = make_run(
            tokenizer, tmp_path, "grpo", build={"model": model, "expert_manager": mgr}, **{**SAVE, **kw}
        )
        return run, mgr

    run, mgr = build(["math", "code"], crash=3)
    assert run.trainer.research_components[rl_common.EXPERT_COMPONENT] is mgr
    with pytest.raises(RuntimeError, match="boom"):
        run.train()
    resumed, new = build([])
    assert new.expert_names == ["base"]
    assert resumed.train(resume_from_checkpoint=True)["status"] == "completed"
    assert new.expert_names == ["base", "math", "code"] and new.trainable_expert == "math"
    assert new.active == "math"

    run, mgr = build(["math"], name="named")
    named = make_run(
        tokenizer,
        tmp_path,
        "grpo",
        name="named2",
        build={"model": run.trainer.model, "expert_manager": mgr, "components": {"experts": mgr}},
    )
    assert rl_common.EXPERT_COMPONENT not in named.trainer.research_components


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["mixture", "product"])
def test_distillation_accepts_a_teacher_ensemble(tokenizer, tmp_path, mode):
    ensemble = TeacherEnsemble([build_tiny_llama(len(tokenizer), seed=s) for s in (1, 2)], mode=mode)
    exp = make_exp(tmp_path, "distillation", max_steps=2, max_completion_length=6)
    student = build_tiny_llama(len(tokenizer), seed=0)
    start = fingerprint(student)
    run = build_run(
        exp, train_dataset=PROMPTS, model=student, processing_class=tokenizer, teacher_model=ensemble
    )
    record = run.train()
    assert record["steps"]["applied_updates"] == 2 and fingerprint(run.trainer.model) != start
    teacher = record["teacher_model"]
    assert teacher["class"] == "TeacherEnsemble" and teacher["mode"] == mode and len(teacher["teachers"]) == 2
    with pytest.raises(TypeError, match="TeacherEnsemble"):
        build_run(
            exp,
            train_dataset=PROMPTS,
            model=student,
            processing_class=tokenizer,
            teacher_model=torch.nn.Linear(2, 2),
        )


def test_registry_reload_replaces_but_duplicates_still_fail():
    from research_rl.core.registry import TRAINERS
    from research_rl.trainers import sft_adapter

    original = sft_adapter.SFTAdapter
    try:
        importlib.reload(sft_adapter)
        assert TRAINERS.get("sft") is sft_adapter.SFTAdapter is not original
    finally:
        sft_adapter.SFTAdapter = original  # 其他測試檔已匯入原本的類別
        TRAINERS.add("sft", original, overwrite=True)
    reg: Registry[object] = Registry("widget")
    reg.add("x", lambda: 1)
    with pytest.raises(RegistryError, match="already registered"):
        reg.add("x", lambda: 2)  # same qualname, but local: not a reload
    with pytest.raises(RegistryError, match="already registered"):
        reg.add("x", ExpertManager)


# ================================================================ optim.strict_rule_state
@pytest.mark.parametrize("optim", [OptimSpec(), OptimSpec(strict_rule_state=True)])
def test_strict_rule_state_reaches_the_optimizer(tokenizer, tmp_path, optim):
    expected = optim.strict_rule_state
    assert OptimSpec().strict_rule_state is False
    run = make_run(tokenizer, tmp_path, optim=optim)
    run.trainer.create_optimizer()
    assert run.hooked_optimizer.strict_rule_state is expected


@pytest.mark.parametrize("value", ["true", 1, None])
def test_strict_rule_state_must_be_a_bool(value):
    with pytest.raises(ConfigError, match="strict_rule_state must be a bool"):
        OptimSpec(strict_rule_state=value)


def test_strict_rule_state_needs_the_hooked_optimizer():
    with pytest.raises(ConfigError, match="strict_rule_state=True needs"):
        OptimSpec(strict_rule_state=True, hooked=False)


@pytest.mark.integration
def test_config_keys_added_after_a_checkpoint_are_not_a_change(tokenizer, tmp_path):
    """Checkpoints written before ``strict_rule_state`` existed lack the key and have another hash."""
    out = crashed(tokenizer, tmp_path)
    path = out / "checkpoint-2" / ckpt.RESEARCH_STATE_FILE
    state = json.loads(path.read_text())
    del state["config"]["optim"]["strict_rule_state"]
    state["config_sha256"] = "older-schema"
    path.write_text(json.dumps(state))
    strict = make_run(tokenizer, tmp_path, optim=OptimSpec(strict_rule_state=True), **SAVE)
    with pytest.raises(ckpt.CheckpointError, match=r"optim\.strict_rule_state: False -> True"):
        strict.train(resume_from_checkpoint=True)
    record = make_run(tokenizer, tmp_path, **SAVE).train(resume_from_checkpoint=True)
    assert record["status"] == "completed" and record["resume_history"][0]["config_changes"] == {}
