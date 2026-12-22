"""Regression tests for the verified audit findings (ids 010-* ... 060-*) and the hedged ``####`` answer.

Each finding has a planted violation (fails on the pre-fix code) and a null case that must keep working.
References are independent: the documented one-shot bootstrap formula, plain torch optimizers, closed-form EMAs.
"""

from __future__ import annotations

import json
import time
import tracemalloc
import warnings

import numpy as np
import pytest
import torch
from torch import nn

from research_rl.core import checkpoint as ckpt
from research_rl.core.config import ConfigError, DataSpec, ExperimentConfig, ModelSpec, TrainerSpec
from research_rl.core.experiment import ExperimentRecorder
from research_rl.evaluation import metrics
from research_rl.models.parameter_mask import MaskError, ParameterMask
from research_rl.optim import DisplacementLedger, HookedOptimizer, MaskRule, UpdateRule
from research_rl.rewards.math_verifier import MathVerifier
from research_rl.rollout.trajectory import RolloutBatch, TrajectoryBuffer
from research_rl.state.compute_controller import ComputeController, ComputeLedger, FixedDepth, run_looped
from research_rl.state.recurrent_interface import FastSlowMemory, StateStore


def make_cfg(tmp_path, algorithm="sft", **kwargs) -> ExperimentConfig:
    kwargs.setdefault("study_id", "s")
    return ExperimentConfig(
        model=ModelSpec(name_or_path="m"),
        data=DataSpec(name="d"),
        trainer=TrainerSpec(algorithm=algorithm),
        output_dir=str(tmp_path),
        **kwargs,
    )


# ----------------------------------------------------------------- 010-2 / 011-1: recorder keeps old results
def finished_run(tmp_path) -> tuple[ExperimentConfig, dict[str, bytes]]:
    cfg = make_cfg(tmp_path)
    rec = ExperimentRecorder(cfg)
    rec.log_metrics(1, {"loss": 2.0})
    rec.add_checkpoint(tmp_path / "checkpoint-1", 1)
    rec.add_evaluation("math", {"accuracy": 0.5}, step=1)
    rec.finalize()
    return cfg, {n: (cfg.run_dir / n).read_bytes() for n in ("metrics.jsonl", "record.json")}


def test_default_recorder_keeps_the_replaced_files(tmp_path):
    cfg, before = finished_run(tmp_path)
    assert not list(cfg.run_dir.glob("*.prev"))  # null case: a first run replaces nothing
    ExperimentRecorder(cfg)
    assert (cfg.run_dir / "metrics.jsonl").read_text() == ""  # still a fresh run
    for name, content in before.items():
        assert (cfg.run_dir / f"{name}.prev").read_bytes() == content


def test_repeated_empty_construction_does_not_overwrite_prev(tmp_path):
    cfg, before = finished_run(tmp_path)
    for _ in range(3):
        ExperimentRecorder(cfg)
    ExperimentRecorder(cfg, defer=True).begin()
    for name, content in before.items():
        assert (cfg.run_dir / f"{name}.prev").read_bytes() == content
    ExperimentRecorder(cfg).log_metrics(1, {"loss": 7.0})  # a run with results does become the next .prev
    ExperimentRecorder(cfg)
    assert json.loads((cfg.run_dir / "metrics.jsonl.prev").read_text())["loss"] == 7.0


def gpu_measured(rec):  # what record_gpu_metrics writes on a CUDA machine (it refuses on CPU)
    rec.record["hardware"]["gpu_metrics"] = {"measured": True, "max_memory_allocated": 1}
    rec._flush()


@pytest.mark.parametrize("older_prev", [False, True])
@pytest.mark.parametrize(
    ("write", "is_result"),
    [
        (lambda r: r.log_metrics(1, {"loss": 1.0}), True),
        (lambda r: r.add_checkpoint("checkpoint-1", 1), True),
        (lambda r: r.add_evaluation("math", {"accuracy": 0.5}), True),
        (lambda r: r.finalize("no_steps"), True),
        (gpu_measured, True),
        (lambda r: (r.run_dir / "record.json").write_text('{"torn'), True),
        # identity / extras only: copied, but never over the .prev of an earlier run
        (lambda r: r.set_model(nn.Linear(2, 2)), False),
        (lambda r: r.set_dataset([{"x": 1}]), False),
        (lambda r: r.set_extra("probe", {"result": 1}), False),
        (lambda r: None, None),  # null: an untouched record is not worth a copy
    ],
)
@pytest.mark.filterwarnings("ignore:.*record.json is corrupt")
def test_what_begin_backs_up(tmp_path, write, is_result, older_prev):
    cfg = make_cfg(tmp_path)
    write(ExperimentRecorder(cfg))
    old = (cfg.run_dir / "record.json").read_bytes()
    prev = cfg.run_dir / "record.json.prev"
    if older_prev:
        prev.write_text("older")
    ExperimentRecorder(cfg, defer=True).begin()
    if is_result or (is_result is False and not older_prev):
        assert prev.read_bytes() == old
    else:
        assert (prev.read_text() if prev.exists() else None) == ("older" if older_prev else None)


def test_reopen_only_adds_the_new_evaluation(tmp_path):
    cfg = make_cfg(tmp_path)
    rec = ExperimentRecorder(cfg)
    rec.set_model(nn.Linear(2, 2))
    rec.set_dataset([{"x": 1}])
    rec.set_extra("teacher_model", {"x": 1})
    rec.log_metrics(1, {"loss": 2.0, "num_tokens": 7})
    rec.log_metrics(2, {"loss": float("nan")})
    rec.set_steps(nominal=2, applied=1, skipped=1, global_step=2)
    gpu_measured(rec)
    rec.finalize()
    before = {p.name: p.read_bytes() for p in cfg.run_dir.iterdir()}
    for i in range(2):
        later = ExperimentRecorder.reopen(cfg)
        np.testing.assert_equal(later.history("loss"), [2.0, float("nan")])
        later.add_evaluation("math", {"accuracy": i}, step=2)
    after = {p.name: p.read_bytes() for p in cfg.run_dir.iterdir()}
    assert after.keys() == before.keys() and after["metrics.jsonl"] == before["metrics.jsonl"]
    old, new = json.loads(before["record.json"]), json.loads(after["record.json"])
    assert [e["results"]["accuracy"] for e in new.pop("evaluations")] == [0, 1]
    assert old.pop("evaluations") == [] and new == old
    assert old["steps"]["applied_updates"] == 1 and old["model"]["class"] == "Linear"  # not trivially empty

    with (cfg.run_dir / "metrics.jsonl").open("a") as f:
        f.write('{"step": 3, "lo')  # torn by a crash
    with pytest.warns(UserWarning, match="ignored 1 corrupt line"):
        ExperimentRecorder.reopen(cfg).log_metrics(4, {"loss": 1.0})
    assert json.loads((cfg.run_dir / "metrics.jsonl").read_text().splitlines()[-1]) == {
        "step": 4,
        "loss": 1.0,
    }


def test_reopen_refuses_what_it_cannot_append_to(tmp_path):
    cfg = make_cfg(tmp_path)
    with pytest.raises(FileNotFoundError, match="no run to reopen"):
        ExperimentRecorder.reopen(cfg)
    assert not cfg.run_dir.exists()
    ExperimentRecorder(cfg)
    other = make_cfg(tmp_path, seed=1, run_name=cfg.run_dir.name)  # same directory, another config
    with pytest.warns(UserWarning, match="another config"):
        assert ExperimentRecorder.reopen(other).record["seed"] == cfg.seed
    (cfg.run_dir / "record.json").write_text("{")
    with pytest.warns(UserWarning, match="corrupt"), pytest.raises(ValueError, match="unreadable"):
        ExperimentRecorder.reopen(cfg)
    assert (cfg.run_dir / "record.json").read_text() == "{"


# ----------------------------------------------------------------- 010-4: NaN history survives a resume
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_resumed_history_keeps_nonfinite_values(tmp_path, bad):
    cfg = make_cfg(tmp_path)
    rec = ExperimentRecorder(cfg)
    rec.log_metrics(1, {"loss": 1.0, "eval_loss": 0.5, "note": "text"})
    rec.log_metrics(2, {"loss": bad, "eval_loss": bad, "note": "text"})
    live_history = rec.history("loss")
    live = rec.finalize()["final_metrics"]
    assert live["eval_loss"] == str(bad)  # reference: what the uninterrupted recorder reports

    resumed = ExperimentRecorder(cfg, defer=True)
    resumed.resume_from(2)
    np.testing.assert_equal(resumed.history("loss"), live_history)
    assert resumed.history("note") == []
    assert resumed.finalize()["final_metrics"] == live

    earlier = ExperimentRecorder(cfg, defer=True)  # null case: resuming before the divergence
    earlier.resume_from(1)
    assert earlier.finalize()["final_metrics"] == {"loss": 1.0, "eval_loss": 0.5}


# ----------------------------------------------------------------- 010-3: corrupt newest checkpoint
def write_checkpoint(out, step: int, state: str | None) -> None:
    d = out / f"checkpoint-{step}"
    d.mkdir(parents=True)
    if state is not None:
        (d / ckpt.RESEARCH_STATE_FILE).write_text(state)


@pytest.mark.parametrize("corrupt", ['{"run_id": "A", "conf', "", "[1, 2]"])
@pytest.mark.parametrize("marker", [True, False])
def test_corrupt_newest_checkpoint_is_not_skipped(tmp_path, corrupt, marker):
    good = json.dumps({"run_id": "A"})
    write_checkpoint(tmp_path, 2, good)
    write_checkpoint(tmp_path, 10, corrupt)
    if marker:
        ckpt.write_run_marker(tmp_path, "A", None)
    for allow in (False, True):
        with pytest.raises(ckpt.CheckpointError, match=r"checkpoint-10.*corrupt.*checkpoint-2\)"):
            ckpt.find_resumable_checkpoint(tmp_path, allow_incomplete=allow, allow_legacy=allow)
    write_checkpoint(tmp_path, 12, good)  # null case: an older corrupt checkpoint does not block
    assert ckpt.find_resumable_checkpoint(tmp_path).endswith("checkpoint-12")


def test_old_format_and_foreign_checkpoints_are_not_called_corrupt(tmp_path):
    write_checkpoint(tmp_path, 2, json.dumps({"config_version": "1.0"}))  # valid, but no run id
    with pytest.raises(ckpt.CheckpointError, match="carry no run id"):
        ckpt.find_resumable_checkpoint(tmp_path)
    assert ckpt.find_resumable_checkpoint(tmp_path, allow_legacy=True).endswith("checkpoint-2")
    write_checkpoint(tmp_path, 4, None)  # missing state: unchanged behaviour
    with pytest.raises(ckpt.CheckpointError, match="incomplete, missing"):
        ckpt.find_resumable_checkpoint(tmp_path)
    assert ckpt.find_resumable_checkpoint(tmp_path, allow_incomplete=True).endswith("checkpoint-4")


# ----------------------------------------------------------------- 010-5: directory names
@pytest.mark.parametrize("bad", ["abc\n", "a/b\n", 123, True, ["r"]])
def test_unsafe_names_raise_config_error(tmp_path, bad):
    with pytest.raises(ConfigError, match="study_id"):
        make_cfg(tmp_path, study_id=bad)
    with pytest.raises(ConfigError, match="run_name"):
        make_cfg(tmp_path, run_name=bad)


@pytest.mark.parametrize("algorithm", ["../../../escaped", "/abs", "a\n", ".."])
def test_algorithm_cannot_move_the_run_dir_out_of_output_dir(tmp_path, algorithm):
    with pytest.raises(ConfigError, match=r"trainer\.algorithm"):
        make_cfg(tmp_path, algorithm=algorithm)
    named = make_cfg(tmp_path, algorithm=algorithm, run_name="r")  # not used in the path: accepted as before
    assert named.run_dir == tmp_path / "s" / "r"


def test_safe_names_still_accepted(tmp_path):
    cfg = make_cfg(tmp_path, algorithm="my_algo-2.1", study_id="Study_1.0-x")
    assert cfg.run_dir == tmp_path / "Study_1.0-x" / "my_algo-2.1-seed0"


# ----------------------------------------------------------------- 010-7: strict component restore
class Counter:
    def __init__(self, n: int) -> None:
        self.n = n

    def state_dict(self):
        return {"n": self.n}

    def load_state_dict(self, state):
        self.n = int(state["n"])


def test_strict_component_load_needs_the_file(tmp_path):
    comp = Counter(0)
    with pytest.raises(ckpt.CheckpointError, match=r"\['a'\] have no saved"):
        ckpt.load_components(tmp_path, {"a": comp}, strict=True)
    assert ckpt.load_components(tmp_path, {"a": comp}) == []  # non-strict and empty registries: unchanged
    assert ckpt.load_components(tmp_path, {}, strict=True) == []
    ckpt.save_components(tmp_path, {"a": Counter(3)})
    assert ckpt.load_components(tmp_path, {"a": comp}, strict=True) == ["a"] and comp.n == 3


# ----------------------------------------------------------------- 011-2 / 060-1: StateStore.step releases
class BadUpdate(FastSlowMemory):
    broken = "none"

    def update(self, state, inputs, active=None):
        if self.broken == "update":
            raise RuntimeError("update failed")
        new = super().update(state, inputs, active)
        return {k: v[:1] for k, v in new.items()} if self.broken == "scatter" else new


@pytest.mark.parametrize(
    ("broken", "error", "match"),
    [("scatter", ValueError, "batch size 1 for 2 ids"), ("update", RuntimeError, "update failed")],
)
def test_store_stays_usable_after_a_failed_step(broken, error, match):
    module = BadUpdate(3)
    store, reference = StateStore(module), StateStore(FastSlowMemory(3))
    x = torch.randn(2, 3, generator=torch.Generator().manual_seed(0))
    store.step(["a", "b"], x)
    reference.step(["a", "b"], x)
    module.broken = broken
    with pytest.raises(error, match=match):
        store.step(["a", "c"], x)
    module.broken = "none"
    assert store.ids() == ["a", "b"]  # the failed batch left no trace
    assert torch.equal(store.step(["a", "b"], x), reference.step(["a", "b"], x))


# ----------------------------------------------------------------- 011-3: warning matches the storage dtype
@pytest.mark.parametrize("slow_dtype", [torch.float32, None])
def test_small_fast_rate_in_bf16_warns_and_really_stalls(slow_dtype):
    def run(dtype) -> tuple[float, list[str]]:
        mem = FastSlowMemory(1, fast_rate=2e-3, slow_rate=0.1, consolidate_every=1, slow_dtype=slow_dtype)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            state = mem.init(1, dtype=dtype)
        state["fast"].fill_(1.0)
        for _ in range(2000):
            state = mem.update(state, torch.zeros(1, 1))
        return float(state["fast"]), [str(w.message) for w in caught]

    exact = 0.998**2000
    value, messages = run(torch.bfloat16)
    assert value > 40 * exact  # planted: the stall is real ...
    assert len(messages) == 1 and "fast_rate=0.002" in messages[0]  # ... and announced
    value, messages = run(torch.float32)  # null: the remedy named in the message works and is silent
    assert value == pytest.approx(exact, rel=1e-3) and messages == []


# ----------------------------------------------------------------- 060-3: active mask shape
def test_active_mask_is_never_broadcast():
    mem = FastSlowMemory(2)
    state, x = mem.init(3), torch.ones(3, 2)
    for bad in (torch.tensor([False]), torch.tensor(True), torch.ones(3, 1, dtype=torch.bool)):
        with pytest.raises(ValueError, match=r"active must have shape \(3,\)"):
            mem.update(state, x, active=bad)
    new = mem.update(state, x, active=torch.tensor([True, False, True]))
    assert new["steps"].tolist() == [1, 0, 1]


# ----------------------------------------------------------------- 022-4: bootstrap memory
def one_shot_bootstrap(x: np.ndarray, confidence: float, n_resamples: int, seed: int) -> tuple[float, float]:
    """The documented procedure with the whole index matrix at once (the pre-fix implementation)."""
    idx = np.random.default_rng(seed).integers(0, x.size, size=(n_resamples, x.size))
    means = x[idx].mean(axis=1)
    low, high = np.quantile(means, [(1 - confidence) / 2, 1 - (1 - confidence) / 2])
    return float(low), float(high)


@pytest.mark.parametrize("limit", [1, 7, 1000, 4_194_304])
def test_chunked_bootstrap_is_bit_identical(monkeypatch, limit):
    monkeypatch.setattr(metrics, "_MAX_FLOAT64_ELEMENTS", limit)
    rng = np.random.default_rng(5)
    for n in [*range(1, 20), 127, 128, 129, 255, 257, 1000, 1025]:  # odd n * rows: half-used 64-bit words
        x = rng.normal(size=n) * 10.0 ** rng.integers(-3, 4, size=n)
        for n_resamples in (1, 33, 200):
            for confidence, seed in ((0.95, 0), (0.5, 3)):
                ci = metrics.mean_with_bootstrap_ci(
                    x, confidence=confidence, n_resamples=n_resamples, seed=seed
                )
                assert (ci.low, ci.high) == one_shot_bootstrap(x, confidence, n_resamples, seed), n
                assert ci.mean == float(x.mean())


def test_bootstrap_memory_is_bounded():
    x = np.random.default_rng(0).random(20_000)

    def peak(fn) -> int:
        tracemalloc.start()
        try:
            fn()
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    bound = 100 * 2**20
    assert peak(lambda: one_shot_bootstrap(x, 0.95, 1000, 0)) > bound  # the check can fail (320 MB)
    assert peak(lambda: metrics.mean_with_bootstrap_ci(x, n_resamples=2000)) < bound
    ci = metrics.mean_with_bootstrap_ci(x, n_resamples=1000)  # several chunks at the default limit
    assert (ci.low, ci.high) == one_shot_bootstrap(x, 0.95, 1000, 0)


# ----------------------------------------------------------------- 045-1: one name per optimised parameter
class Tied(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.emb = nn.Embedding(5, 4)
        self.head = nn.Linear(4, 5, bias=False)
        self.head.weight = self.emb.weight

    def loss(self) -> torch.Tensor:
        return self.head(self.emb(torch.arange(5))).pow(2).sum()


class Halve(UpdateRule):
    name = "halve"

    def tracks(self, name, param):
        return True

    def transform_update(self, ctx, name, param, old, delta):
        return 0.5 * delta


def test_aliased_parameter_names_are_refused_and_single_names_apply_rules_once():
    model = Tied()
    before = model.emb.weight.detach().clone()
    aliased = list(model.named_parameters(remove_duplicate=False))
    assert len(aliased) == 2
    with pytest.raises(ValueError, match=r"emb\.weight.*head\.weight"):
        HookedOptimizer(torch.optim.SGD(model.parameters(), lr=1e-3), aliased, [Halve()])

    opt = HookedOptimizer(
        torch.optim.SGD(model.parameters(), lr=1e-3), model.named_parameters(), [Halve()], clip_norm=1e9
    )
    model.loss().backward()
    grad = model.emb.weight.grad
    assert grad is not None
    grad = grad.clone()
    opt.step()
    torch.testing.assert_close(model.emb.weight.detach() - before, -0.5e-3 * grad, rtol=1e-3, atol=1e-6)
    assert opt.last_grad_norm == pytest.approx(float(grad.norm()))


def test_aliases_are_refused_when_a_frozen_tied_weight_is_added_later():
    model, other = Tied(), nn.Parameter(torch.ones(2))
    names = [("other", other), *model.named_parameters(remove_duplicate=False)]
    inner = torch.optim.SGD([other], lr=0.1)
    opt = HookedOptimizer(
        inner, names
    )  # null case: aliases of a parameter that is not optimised are harmless
    with pytest.raises(ValueError, match="several names"):
        opt.add_param_group({"params": [model.emb.weight]})
    assert len(inner.param_groups) == 1 and [n for n, _ in opt.named_parameters()] == ["other"]
    extra = nn.Parameter(torch.ones(1))
    opt.add_param_group({"params": iter([extra])})
    assert opt.named_parameters()[-1][1] is extra


# ----------------------------------------------------------------- 045-2: load_state_dict is atomic
def trained(rules, *, dtype=torch.float32, seed=0, steps=3, **kwargs):
    torch.manual_seed(seed)
    model = nn.Linear(3, 2).to(dtype)
    opt = HookedOptimizer(
        torch.optim.AdamW(model.parameters(), lr=1e-2), model.named_parameters(), rules, **kwargs
    )
    for i in range(steps):
        model(torch.full((4, 3), 1.0 + i, dtype=dtype)).pow(2).sum().backward()
        opt.step()
        opt.zero_grad()
    return model, opt


def mask(value: bool, name: str = "weight") -> ParameterMask:
    return ParameterMask({name: torch.full((2, 3), value)})


def snapshot(obj):
    """Deep copy of a nested state dict, so that later in-place writes are visible as differences."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone()
    if isinstance(obj, dict):
        return {k: snapshot(v) for k, v in obj.items()}
    return [snapshot(v) for v in obj] if isinstance(obj, (list, tuple)) else obj


def assert_same(a, b):
    if isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_same(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_same(x, y)
    else:
        assert a == b


@pytest.mark.parametrize("master_weights", [False, True])
@pytest.mark.parametrize("own_steps", [0, 1])
def test_refused_rule_state_leaves_the_optimizer_untouched(master_weights, own_steps):
    kwargs = {"master_weights": master_weights, "dtype": torch.bfloat16 if master_weights else torch.float32}
    _, source = trained([DisplacementLedger(), MaskRule(mask(True))], **kwargs)
    saved = source.state_dict()
    ledger = DisplacementLedger()
    _, target = trained([ledger, MaskRule(mask(False))], seed=1, steps=own_steps, **kwargs)
    before = snapshot(target.state_dict())
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        target.load_state_dict(saved)
    assert_same(snapshot(target.state_dict()), before)
    assert target.nominal_steps == own_steps and len(target.inner.state) == (2 if own_steps else 0)

    # null case: with the right mask the same checkpoint loads completely
    _, matching = trained([DisplacementLedger(), MaskRule(mask(True))], seed=1, steps=0, **kwargs)
    matching.load_state_dict(saved)
    got, want = snapshot(matching.state_dict()), snapshot(source.state_dict())
    assert_same(got["state"], want["state"])
    assert_same(got["research_rl"], want["research_rl"])


@pytest.mark.parametrize("master_weights", [False, True])
def test_refused_inner_state_rolls_back_rules_and_masters(master_weights):
    kwargs = {"master_weights": master_weights, "dtype": torch.bfloat16 if master_weights else torch.float32}
    _, source = trained([DisplacementLedger()], **kwargs)
    saved = source.state_dict()
    saved["param_groups"] = saved["param_groups"] * 2  # torch refuses a different number of groups
    _, target = trained([DisplacementLedger()], seed=1, steps=1, **kwargs)
    before = snapshot(target.state_dict())
    with pytest.raises(ValueError, match="param"):
        target.load_state_dict(saved)
    assert_same(snapshot(target.state_dict()), before)


def test_rule_that_fails_halfway_gets_its_attributes_back():
    _, source = trained([MaskRule(mask(True), store_mask_in_checkpoint=True)])
    saved = source.state_dict()
    rule_state = saved["research_rl"]["rules"]["0:mask"]
    rule_state["mask"] = mask(
        True, "renamed"
    ).state_dict()  # MaskRule swaps the mask in, then finds the bad name
    original = mask(True)
    rule = MaskRule(original)
    _, target = trained([rule], steps=0)
    with pytest.raises(MaskError):
        target.load_state_dict(saved)
    assert rule.mask is original and target.nominal_steps == 0


class Fragile(UpdateRule):
    """Replaces an attribute and creates another one while loading."""

    def __init__(self, name: str) -> None:
        self.name, self.value = name, 0

    def state_dict(self):
        return {"value": 9}

    def load_state_dict(self, state):
        self.value = state["value"]
        self.loaded = True


class LateFailure(torch.optim.AdamW):
    """Loads everything, then raises."""

    armed = True

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        if self.armed:
            raise ValueError("late")


@pytest.mark.filterwarnings("ignore:.*modified outside the optimizer")
@pytest.mark.parametrize("external_write", [False, True])
@pytest.mark.parametrize("rounding", ["nearest", "stochastic"])
def test_failure_after_the_inner_load_restores_everything(rounding, external_write):
    """Reference: a twin that never saw the failed load continues bit-identically."""

    def build(lr, seed, steps):
        torch.manual_seed(seed)
        model = nn.Linear(3, 2).to(torch.bfloat16)
        rules = [Fragile("a"), Fragile("b")]
        opt = HookedOptimizer(
            LateFailure(model.parameters(), lr=lr),
            model.named_parameters(),
            rules,
            master_weights=True,
            write_rounding=rounding,
        )
        advance(model, opt, steps)
        return model, opt, rules

    def advance(model, opt, steps):
        for i in range(steps):
            model(torch.full((4, 3), 1.0 + i, dtype=torch.bfloat16)).pow(2).sum().backward()
            opt.step()
            opt.zero_grad()

    saved = build(1e-2, 0, 3)[1].state_dict()
    model, opt, rules = build(2e-2, 1, 1)
    twin, twin_opt, _ = build(2e-2, 1, 1)
    if external_write:  # not yet seen by the optimizer; the failed load must not hide it
        with torch.no_grad():
            model.weight.add_(1.0)
            twin.weight.add_(1.0)
    served = snapshot(list(opt._served.values()))
    with pytest.raises(ValueError, match="late"):
        opt.load_state_dict(saved)
    assert [vars(r) for r in rules] == [{"name": "a", "value": 0}, {"name": "b", "value": 0}]
    assert opt.param_groups[0]["lr"] == 2e-2 and opt.nominal_steps == 1
    assert_same(snapshot(list(opt._served.values())), served)
    assert opt._fingerprints.keys() == {id(p) for p in model.parameters()}
    assert_same(snapshot(opt.state_dict()), snapshot(twin_opt.state_dict()))
    advance(model, opt, 3)
    advance(twin, twin_opt, 3)
    assert_same(snapshot(opt.state_dict()), snapshot(twin_opt.state_dict()))
    assert torch.equal(model.weight, twin.weight)

    opt.inner.armed = False  # null case: the same state loads when nothing raises
    opt.load_state_dict(saved)
    assert [r.value for r in rules] == [9, 9] and opt.param_groups[0]["lr"] == 1e-2 and opt.nominal_steps == 3


# ----------------------------------------------------------------- 051-1 and hedged "####" answers
@pytest.mark.parametrize(
    ("completion", "reference", "status", "parsed", "extractor"),
    [
        # planted: markdown headings must not hide the answer (all "incorrect" before the fix)
        ("#### Step 1: add\n2+3=5\n\n**Final Answer:** 5", "5", "correct", "5", "answer_phrase"),
        ("#### Final Answer\nThe answer is 5.", "5", "correct", "5", "answer_phrase"),
        ("#### Final Answer: 5", "5", "correct", "5", "answer_phrase"),
        ("#### **Solution**\nSo 2+3.\nAnswer: 5", "5", "correct", "5", "answer_phrase"),
        ("#### 1. Understand\nx\n#### 2. Solve\nThe answer is 5", "5", "correct", "5", "answer_phrase"),
        ("#### 5\n\n#### Check\n2+3=5", "5", "correct", "5", "gsm8k"),
        ("#### Step 1\nadd\n#### 5", "5", "correct", "5", "gsm8k"),
        ("#### Step 1: add\nThe answer is 6.", "5", "incorrect", "6", "answer_phrase"),
        ("#### 5. Conclusion\nThe answer is 6", "5", "incorrect", "6", "answer_phrase"),  # was "correct"
        ("#### Step-by-step solution\n2+3=5\n\nAnswer: 5", "5", "correct", "5", "answer_phrase"),
        ("#### Let's solve it\n2+3=5\n\n**Final Answer:** 5", "5", "correct", "5", "answer_phrase"),
        ("#### 1. Let's add\nAnswer: 5", "5", "correct", "5", "answer_phrase"),
        ("#### 1. $2+3$\nAnswer: 5", "5", "correct", "5", "answer_phrase"),
        ("#### (a) Compute the sum\n\nAnswer: 5", "5", "correct", "5", "answer_phrase"),
        ("#### A. Compute\nAnswer: 5", "5", "correct", "5", "answer_phrase"),
        ("#### Step1: add\nAnswer: 5", "5", "correct", "5", "answer_phrase"),
        ("#### Pre-computation\nAnswer: 5", "5", "correct", "5", "answer_phrase"),
        ("#### 1st step\nAnswer: 5", "5", "correct", "5", "answer_phrase"),
        ("#### 解題步驟：\nAnswer: 5", "5", "correct", "5", "answer_phrase"),
        ("#### Answer:5", "5", "correct", "5", "answer_phrase"),
        ("#### 1. Capital\nAnswer: Paris", "Paris", "correct", "Paris", "answer_phrase"),
        ("#### 5\n\n#### 1. Check\n2+3=5\n#### Done\nBye", "5", "correct", "5", "gsm8k"),
        ("The answer is 5.\n\n#### Verification\n2+3=5", "5", "correct", "5", "answer_phrase"),
        # null: a numbered marker is the answer unless one follows it; an earlier (discarded) one never wins
        ("The answer is 17.\nWait no.\n#### 18. That is the total.\nHope", "18", "correct", "18", "gsm8k"),
        ("The answer is odd.\n#### 18. That is the total.\nHope", "18", "correct", "18", "gsm8k"),
        ("The answer is 18.\n#### 17. That is the total.\nBye", "18", "incorrect", "17", "gsm8k"),
        ("The answer is 5\n#### 18. Total", "18", "correct", "18", "gsm8k"),
        ("#### 17\nWait\n#### 18. That is the total.\nHope", "17", "incorrect", "18", "gsm8k"),
        ("#### 18. That is the total.\nThis answer is right.", "18", "correct", "18", "gsm8k"),
        ("#### 5\nNo.\n#### 18. That is the total.\nThe answer is right.", "18", "correct", "18", "gsm8k"),
        ("#### 3.\nCheck: the answer is 5", "3", "correct", "3", "gsm8k"),  # no title after the label
        ("The answer is 17? No.\n#### Paris", "Paris", "correct", "Paris", "gsm8k"),  # nothing after the word
        # null: words after "the answer is" are commentary on a textual "####" answer
        ("#### Yes\nBecause the answer is positive.", "Yes", "correct", "Yes", "gsm8k"),
        ("#### Paris\n\nI double-checked; the answer is right.", "Paris", "correct", "Paris", "gsm8k"),
        ("#### Paris\nThat was my answer:", "Paris", "correct", "Paris", "gsm8k"),
        ("Answer: London\n#### Paris\nHope", "Paris", "correct", "Paris", "gsm8k"),
        ("#### London\nNo.\n#### Paris\nHope", "Paris", "correct", "Paris", "gsm8k"),  # the last one
        ("#### Paris or 7\nHope", "Paris", "incorrect", "Parisor7", "gsm8k"),
        # null: answer markers keep working, inline and with textual answers
        ("2+3=5. #### 5", "5", "correct", "5", "gsm8k"),
        ("#### 5\nThe answer is 6", "5", "correct", "5", "gsm8k"),
        ("#### 18. That is the total.", "18", "correct", "18", "gsm8k"),
        ("#### 18. That is the total.\nHope this helps!", "18", "correct", "18", "gsm8k"),
        ("My first answer: London.\n#### Paris\n", "Paris", "correct", "Paris", "gsm8k"),
        ("#### Paris is the capital", "Paris", "correct", "Paris", "gsm8k"),
        ("##### 5", "5", "correct", "5", "gsm8k"),
        # planted: a hedged answer never equals one of its candidates
        ("#### 7 or 999", "7", "incorrect", "7or999", "gsm8k"),
        ("#### 7 or 999", "999", "incorrect", "7or999", "gsm8k"),
        ("#### 7, 999", "7", "incorrect", "7, 999", "gsm8k"),
        ("#### 7, 999", "7999", "incorrect", "7, 999", "gsm8k"),
        ("#### $7$ or $999$", "7", "incorrect", "7or999", "gsm8k"),
        ("#### **7** or **999**", "7", "incorrect", "7or999", "gsm8k"),
        ("#### 7 (or 999)", "7", "incorrect", "7or999", "gsm8k"),
        ("#### 7 vs 999", "7", "incorrect", "7vs999", "gsm8k"),
        ("#### 7 or 900 + 99", "7", "incorrect", "7or900", "gsm8k"),
        ("#### 7 or else 999", "7", "incorrect", "7or999", "gsm8k"),
        ("#### 7 or possibly even 999", "7", "incorrect", "7or999", "gsm8k"),
        # null: equal candidates and commentary are not hedging
        ("#### 7, 3 + 4 = 7", "7", "correct", "7", "gsm8k"),
        ("The answer is 7, 3 + 4 = 7", "7", "correct", "7", "answer_phrase"),
        ("#### 5 and even better", "5", "correct", "5", "gsm8k"),
        # documented limits: not detected, the first candidate is graded
        ("#### 7; 999", "7", "correct", "7", "gsm8k"),
        ("#### 7 or\n999", "7", "correct", "7", "gsm8k"),
        ("#### 7 dollars or 999 dollars", "7", "correct", "7", "gsm8k"),
        ("#### 0.5 or 1/2", "1/2", "correct", "0.5", "gsm8k"),
        ("#### 72, since 48+24=72", "72", "correct", "72", "gsm8k"),
        ("#### 5 apples and 3 pears", "5", "correct", "5", "gsm8k"),
        ("#### 1,234", "1234", "correct", "1234", "gsm8k"),
        ("#### 3, 4", "so\n#### 3, 4", "correct", "3,4", "gsm8k"),  # list references follow the same rule
        ("#### 3", "so\n#### 3, 4", "incorrect", "3", "gsm8k"),
    ],
)
def test_hash_marker_grading(completion, reference, status, parsed, extractor):
    result = MathVerifier().verify(completion, reference)
    assert (result.status, result.parsed_answer) == (status, parsed)
    assert result.details["extractor"] == extractor


def test_heading_falls_through_to_a_later_box_and_stays_linear():
    v = MathVerifier(extractors=("gsm8k", "boxed"))
    assert v.verify("#### Final Answer\n\\boxed{5}", "5").status == "correct"
    assert v.verify("#### 1. Add\n\\boxed{5}", "5").status == "correct"
    # a box above a numbered marker does not turn the marker into a heading
    assert v.verify("\\boxed{17}? No.\n#### 18. Total.\nBye", "18").status == "correct"
    strict = MathVerifier(extractors=("gsm8k", "boxed"), strict_boxed=True)
    assert strict.verify("#### Paris is it", "Paris").status == "correct"  # "no box" is not evidence
    assert v.verify("#### 5", "so\n#### 18. That is it.\nBye").reference_answer == "18"
    for text in ("####a" * 6500, "#### " * 6500, "#### Step\n" * 3200, "#### 1. Step\n" * 2400):
        start = time.perf_counter()
        assert MathVerifier().verify(text, "5").status != "correct"
        assert time.perf_counter() - start < 2.0


# ----------------------------------------------------------------- 052-1 / 052-2: rollout diagnostics
def rollout(advantages, completion_mask) -> RolloutBatch:
    m = torch.tensor(completion_mask)
    n = m.shape[0]
    return RolloutBatch(
        prompt_ids=torch.ones(n, 1, dtype=torch.long),
        prompt_mask=torch.ones(n, 1, dtype=torch.long),
        completion_ids=torch.zeros_like(m),
        completion_mask=m,
        rewards=torch.zeros(n),
        advantages=torch.tensor(advantages),
        policy_version=0,
    )


@pytest.mark.parametrize("length", [1, 2, 3])
def test_token_advantages_ignore_padding_for_every_completion_length(length):
    b = rollout([[0.5] * length, [-0.5] * length], [[0] * length, [1] * length])
    assert [t.advantage for t in b.trajectories()] == [0.0, -0.5]
    assert b.frac_zero_advantage == 0.5 and b.has_nonzero_advantage


def test_signal_derived_from_advantages_matches_enumeration():
    """Reference: loop over tokens; a sample has a signal iff some loss token has a non-zero advantage."""
    g = torch.Generator().manual_seed(0)
    m = torch.randint(0, 2, (64, 3), generator=g)
    token = torch.randint(-1, 2, (64, 3), generator=g).float()
    want = [not any(m[i, j] and token[i, j] != 0 for j in range(3)) for i in range(64)]
    assert 0 < sum(want) < 64
    assert rollout(token.tolist(), m.tolist()).frac_zero_advantage == sum(want) / 64
    seq = token[:, 0]  # sequence-level advantages apply to every loss token of the row
    want = [not (seq[i] != 0 and any(m[i, j] for j in range(3))) for i in range(64)]
    b = rollout(seq.tolist(), m.tolist())
    assert b.frac_zero_advantage == sum(want) / 64
    assert [t.advantage for t in b.trajectories()] == seq.tolist()


def test_buffer_counts_batches_without_loss_tokens_as_zero_signal():
    buffer = TrajectoryBuffer(4)
    buffer.append(rollout([0.5, -0.5], [[0, 0], [0, 0]]))
    assert buffer.zero_signal_batches == 1
    buffer.append(rollout([0.5, -0.5], [[1, 0], [0, 0]]))
    assert buffer.zero_signal_batches == 1


# ----------------------------------------------------------------- 060-2 / 060-4 / 060-5: compute ledger and halting
def test_rows_of_different_batches_are_different_samples():
    ledger = ComputeLedger()
    for depth in (2, 3):  # the same call_id twice must not merge rows either
        run_looped(lambda h: h, torch.zeros(2, 1), FixedDepth(depth), 5, ledger=ledger, call_id="eval")
    per = ledger.per_sample()
    assert sorted(r["iterations"] for r in per.values()) == [2, 2, 3, 3]
    assert all(r["calls"] == 1 for r in per.values())
    restored = ComputeLedger()
    restored.load_state_dict(ledger.state_dict())
    restored.record([7])
    assert len(restored.per_sample()) == 5
    for depth in (2, 3):  # null case: explicit ids are still summed over calls
        ledger.record([depth], sample_ids=["x"])
    assert ledger.per_sample()["x"] == {"iterations": 5, "cost": 5, "calls": 2}


class Returns(ComputeController):
    def __init__(self, value: torch.Tensor) -> None:
        self.value = value

    def halt(self, depth, previous, current):
        return self.value


@pytest.mark.parametrize("value", [torch.full((2,), 0.01), torch.zeros(2, dtype=torch.long)])
def test_halting_probabilities_are_refused(value):
    with pytest.raises(TypeError, match="bool"):
        run_looped(lambda h: h, torch.zeros(2, 1), Returns(value), 4)
    result = run_looped(lambda h: h, torch.zeros(2, 1), Returns(value > 0.5), 4)
    assert result.depths.tolist() == [4, 4]


def test_scalar_tensor_cost_broadcasts_like_a_float():
    ledger = ComputeLedger()
    assert ledger.record([1, 2], torch.tensor(2.0)).costs == ledger.record([1, 2], 2.0).costs == [2.0, 4.0]
    assert ledger.record([1, 2], torch.tensor([2.0, 3.0])).costs == [2.0, 6.0]
    with pytest.raises(
        ValueError, match="1 per-iteration costs for 2"
    ):  # a wrong-length vector stays an error
        ledger.record([1, 2], torch.tensor([2.0]))
