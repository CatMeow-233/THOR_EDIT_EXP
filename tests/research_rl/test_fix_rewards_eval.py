"""Regression tests for the 2026-12-03 audit fixes in rewards / rollout / evaluation (and the example save flags)."""

from __future__ import annotations

import pickle
import sys
import warnings
from pathlib import Path

import pytest
import torch

from research_rl import rewards as rewards_pkg
from research_rl.evaluation import capability_retention as cr
from research_rl.evaluation import metrics
from research_rl.evaluation.capability_retention import (
    ProbeTask,
    RetentionReport,
    RetentionSuite,
    logit_kl,
    prefix_match_scorer,
)
from research_rl.evaluation.metrics import sequence_nll
from research_rl.models.tiny import build_tiny_llama
from research_rl.rewards import (
    CodeExecutionVerifier,
    IsolationGuarantees,
    MathVerifier,
    SandboxFusionBackend,
    SandboxPolicy,
    as_trl_reward_func,
    normalize_answer,
)
from research_rl.rollout.agent_env import CalculatorEnv, ResearchEnvironment
from research_rl.rollout.trajectory import RolloutBatch

REPO = Path(__file__).resolve().parents[2]
FULL = IsolationGuarantees(True, True, True, True)
CODE = "```python\nprint(7)\n```"


# ------------------------------------------------------------------------------------ 1. 截斷訊號
def test_missing_truncation_signal_warns_exactly_once():
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        fn = as_trl_reward_func(MathVerifier())
        for _ in range(3):  # 重現審查情境：想寫 120，在 12 處被截斷
            fn(completions=["The answer is 12"], completion_ids=[[5, 6]], answer=["12"])
    assert len([w for w in seen if "eos_token_ids" in str(w.message)]) == 1


def test_truncated_completion_is_not_rewarded_with_eos_ids_and_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fn = as_trl_reward_func(MathVerifier(), eos_token_ids=[2])
        assert fn(completions=["The answer is 12"], completion_ids=[[5, 6]], answer=["12"]) == [0.0]
        as_trl_reward_func(MathVerifier(), truncated_key="cut")
    assert fn.last_results[0].status == "truncated"


def test_strict_mode_refuses_missing_truncation_signal():
    with pytest.raises(rewards_pkg.MissingTruncationSignalError):
        as_trl_reward_func(MathVerifier(), require_truncation_signal=True)
    fn = as_trl_reward_func(MathVerifier(), eos_token_ids=[2], require_truncation_signal=True)
    with pytest.raises(rewards_pkg.MissingTruncationSignalError):  # 有設定卻沒收到 completion_ids
        fn(completions=["The answer is 12"], answer=["12"])
    assert pickle.loads(pickle.dumps(fn)).require_truncation_signal


def test_collect_eos_token_ids():
    class Tok:
        eos_token_id = 2

    class Gen:
        eos_token_id = (2, 7)

    assert rewards_pkg.collect_eos_token_ids(Tok()) == [2]
    assert rewards_pkg.collect_eos_token_ids(Tok(), Gen()) == [2, 7]


# ------------------------------------------------------------------------------------ 2. 沙盒故障
def _backend(exc=None, **kw):
    def transport(url, body, headers, timeout):
        transport.timeouts.append(timeout)
        if exc is not None:
            raise exc
        return 200, b'{"run_result": {"return_code": 0, "stdout": "7"}}'

    transport.timeouts = []
    return SandboxFusionBackend("http://127.0.0.1:9/run_code", FULL, transport=transport, **kw), transport


def _code_reward(exc, **kw):
    verifier = CodeExecutionVerifier(SandboxPolicy(enabled=True), _backend(exc)[0])
    return as_trl_reward_func(verifier, eos_token_ids=[2], **kw)


@pytest.mark.parametrize("exc", [ConnectionRefusedError("down"), TimeoutError("slow")])
@pytest.mark.parametrize("none_on_error", [False, True])
def test_sandbox_outage_is_fatal_by_default(exc, none_on_error):
    with pytest.raises(rewards_pkg.VerifierOutageError, match="4/4"):
        _code_reward(exc, none_on_error=none_on_error)(
            completions=[CODE] * 4, completion_ids=[[2]] * 4, answer=["7"] * 4
        )


def test_sandbox_outage_check_can_be_disabled():
    fn = _code_reward(ConnectionRefusedError(), max_outage_frac=None)
    assert fn(completions=[CODE] * 2, completion_ids=[[2]] * 2, answer=["7"] * 2) == [0.0, 0.0]
    for bad in (1.0, -0.1):
        with pytest.raises(ValueError):
            _code_reward(None, max_outage_frac=bad)


def test_outage_fraction_has_a_default_limit_and_ignores_bad_references():
    class Flaky(MathVerifier):
        def _verify(self, completion, reference, **meta):
            if completion == "boom":
                raise RuntimeError("crash")
            return super()._verify(completion, reference, **meta)

    fn = as_trl_reward_func(Flaky(), eos_token_ids=[2])
    ids = [[2]] * 3
    assert fn(completions=["boom", "\\boxed{1}", "\\boxed{1}"], completion_ids=ids, answer=["1"] * 3)[0] == 0.0
    with pytest.raises(rewards_pkg.VerifierOutageError, match="2/3"):
        fn(completions=["boom", "boom", "\\boxed{1}"], completion_ids=ids, answer=["1"] * 3)
    with pytest.warns(UserWarning, match="every reference"):
        assert fn(completions=["\\boxed{1}"], completion_ids=[[2]], answer=[None]) == [0.0]


def test_http_timeout_is_never_shorter_than_the_time_limit():
    backend, transport = _backend()
    for limit in (10.0, 120.0, 600.0):
        v = CodeExecutionVerifier(SandboxPolicy(enabled=True, time_limit_s=limit), backend)
        assert v.verify(CODE, "7").status == "correct"
        assert transport.timeouts[-1] > limit
    assert transport.timeouts[0] == 60.0  # 預設時限下的 HTTP 逾時不變
    short, _ = _backend(request_timeout_s=60.0)
    with pytest.raises(ValueError, match="request_timeout_s"):
        CodeExecutionVerifier(SandboxPolicy(enabled=True, time_limit_s=120.0), short)


# -------------------------------------------------------------------------------- 3. 答案片語抽取
@pytest.mark.parametrize(
    "completion",
    [
        "The answer is 12 or 13",
        "The answer is 12, 13",
        "The answer is 12, 13.",
        "The answer is 12, 13, and 14",
        "The answer is 12 or maybe 13",
        "The answer is 12 (or 13)",
        "The answer is $12$ or $13$.",
        "The answer is **12** or **13**",
        "The answer is probably 12 or 13",
        "The answer is clearly not 12",
    ],
)
def test_hedged_answers_are_not_correct(completion):
    assert MathVerifier().verify(completion, "12").status == "incorrect"
    assert MathVerifier().verify(completion, "13").status == "incorrect"


@pytest.mark.parametrize(
    ("completion", "ref"),
    [
        ("The answer is clearly 12.", "12"),
        ("The answer is approximately 12", "12"),
        ("The answer is approximately $12$.", "12"),
        ("The answer is 12, 13", "12, 13"),
        ("The answer is 12 or 24/2", "12"),  # 兩個候選數值相同
        ("The answer is 5, 2 more than 3", "5"),
        ("The answer is 5 and 2 is the remainder", "5"),
        ("The answer is 5. And 6 remain", "5"),
        ("The answer is yes because 2>1", "yes"),
    ],
)
def test_answer_phrase_extraction(completion, ref):
    assert MathVerifier().verify(completion, ref).status == "correct"


def test_answer_must_be_on_the_same_line_as_the_phrase():
    # 既有設計：提示語後直接換行就是 format_error
    for text in ("Answer:", "Answer:\n  \n", "The answer is: **", "Answer:\n5", "The final answer is:\n\n5"):
        assert MathVerifier().verify(text, "5").status == "format_error"


# ------------------------------------------------------------------------------------ 4. 空白
@pytest.mark.parametrize(
    ("answer", "ref"),
    [
        ("1, 234", "1234"),
        ("3, 500", "3500"),
        ("1 , 234", "1234"),
        ("1 1/2", "11/2"),
        ("-1 1/2", "-11/2"),
        ("1 1 / 2", "11/2"),
        ("1\\ 1/2", "11/2"),
        ("1~1/2", "11/2"),
    ],
)
def test_lists_and_mixed_numbers_are_not_merged(answer, ref):
    assert MathVerifier().verify(f"\\boxed{{{answer}}}", ref).status == "incorrect"
    assert MathVerifier().verify(f"Answer: {answer}", ref).status != "correct"
    assert MathVerifier().verify(f"\\boxed{{{answer}}}", f"\\boxed{{{answer}}}").status == "correct"
    once = normalize_answer(answer)
    assert normalize_answer(once) == once


@pytest.mark.parametrize(
    ("answer", "ref"),
    [
        ("1,234", "1234"),
        ("1,000,000", "1000000"),
        ("1,\\!234", "1234"),
        ("1{,}234", "1234"),
        ("1\\,234\\,567", "1234567"),
        ("12~345", "12345"),
        ("1 234", "1234"),
        ("- 5", "-5"),
        ("\\frac 1 2", "0.5"),
        (" 1 2 ", "12"),  # 既有設計：數字間的一般空白會合併
        ("4 2", "42"),
        ("1 2 0", "120"),
        ("1 000", "1000"),
        ("4\\,2", "42"),
        ("4\n2", "42"),
        ("2.5 \\times 10^{2}", "250"),
        ("3 / 4", "0.75"),
    ],
)
def test_legitimate_spacing_still_grades_correct(answer, ref):
    assert MathVerifier().verify(f"\\boxed{{{answer}}}", ref).status == "correct"


# --------------------------------------------------------------------------- 5. float64 / MPS / 記憶體
DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
PAIRS = [("12+3=", "15"), ("abc", "defgh"), ("hello wor", "ld!")]
PROMPTS = ["12+3=", "hello world"]


@pytest.mark.parametrize("device", DEVICES)
def test_nll_and_kl_match_float64_cpu_reference(tokenizer, device):
    a = build_tiny_llama(len(tokenizer), seed=0)
    b = build_tiny_llama(len(tokenizer), seed=1)
    nll, kl = sequence_nll(a, tokenizer, PAIRS), logit_kl(a, b, tokenizer, PROMPTS)
    a, b = a.to(device), b.to(device)
    got = sequence_nll(a, tokenizer, PAIRS)
    assert got.per_example_nll == pytest.approx(nll.per_example_nll, rel=1e-4)
    assert got.per_example_tokens == nll.per_example_tokens
    assert logit_kl(a, b, tokenizer, PROMPTS).mean_kl == pytest.approx(kl.mean_kl, rel=1e-3)
    assert logit_kl(a, a, tokenizer, PROMPTS).mean_kl == 0.0


def test_float64_work_is_chunked_and_never_on_device(tokenizer, monkeypatch):
    model = build_tiny_llama(len(tokenizer), seed=0)
    other = build_tiny_llama(len(tokenizer), seed=1)
    expected = sequence_nll(model, tokenizer, PAIRS), logit_kl(model, other, tokenizer, PROMPTS)
    vocab = model.config.vocab_size
    sizes: list[int] = []
    original = torch.Tensor.double

    def spy(self, *args, **kwargs):
        assert self.device.type == "cpu"
        sizes.append(self.numel())
        return original(self, *args, **kwargs)

    monkeypatch.setattr(metrics, "_MAX_FLOAT64_ELEMENTS", 2 * vocab)
    monkeypatch.setattr(torch.Tensor, "double", spy)
    nll, kl = sequence_nll(model, tokenizer, PAIRS), logit_kl(model, other, tokenizer, PROMPTS)
    assert sizes and max(sizes) <= 2 * vocab
    assert nll.per_example_nll == pytest.approx(expected[0].per_example_nll, rel=1e-12)
    assert kl.mean_kl == pytest.approx(expected[1].mean_kl, rel=1e-12)


# ----------------------------------------------------------------------------------- 6. prefix scorer
@pytest.mark.parametrize(
    ("pred", "ref", "score"),
    [
        ("120", "12", 0.0),
        ("12.5", "12", 0.0),
        ("12,000", "12", 0.0),
        ("12/5", "12", 0.0),
        ("12e3", "12", 0.0),
        ("anything", "", 0.0),
        ("", "", 0.0),
        ("anything", "  ", 0.0),
        ("12", "12", 1.0),
        ("12.", "12", 1.0),
        ("12, then 13", "12", 1.0),
        ("12 apples", "12", 1.0),
        ("12  3x", "12 3", 1.0),
    ],
)
def test_prefix_match_scorer_boundaries(pred, ref, score):
    assert prefix_match_scorer(pred, ref) == score


# ----------------------------------------------------------------------------------- 7. trajectory
def test_trajectory_advantage_ignores_padding():
    batch = RolloutBatch(
        prompt_ids=torch.ones(3, 1, dtype=torch.long),
        prompt_mask=torch.ones(3, 1, dtype=torch.long),
        completion_ids=torch.ones(3, 4, dtype=torch.long),
        completion_mask=torch.tensor([[1, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]]),
        rewards=torch.zeros(3),
        advantages=torch.tensor([[2.0, 0, 0, 0], [1.0, 2, 3, 4], [5.0, 0, 0, 0]]),
        policy_version=0,
        global_step=0,
    )
    assert [t.advantage for t in batch.trajectories()] == [2.0, 2.5, 0.0]


# ----------------------------------------------------------------------------------- 8. agent env
def test_budget_exhaustion_ends_the_episode():
    env = CalculatorEnv(max_calls=2)
    env.reset(target=3)
    env.add(1, 1)
    assert not env.done
    env.add(1, 2)  # 最後一次呼叫命中目標：有效
    assert env.done and env.get_reward() == pytest.approx(0.98)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="budget"):
            env.add(0, 0)
    assert env.get_reward() == pytest.approx(0.98) and len(env.episode) == 2
    with pytest.raises(RuntimeError, match="over"):
        env._record("x", "y")
    env.reset(target=3)
    assert not env.done and env.get_reward() == 0.0


def test_get_reward_cache_is_invalidated_by_a_later_tool_call():
    env = CalculatorEnv()
    env.reset(target=17)
    env.add(1, 1)
    assert env.get_reward() == pytest.approx(-0.01)
    env.add(17, 0)
    assert env.get_reward() == pytest.approx(0.98)


def test_explicit_final_reward_survives_later_turns():
    env = ResearchEnvironment()
    env.reset()
    env.episode.set_final_reward(5.0)
    env._record("a", "b", 1.0)
    assert env.get_reward() == 6.0


# ----------------------------------------------------------------------------------- 9. retention report
def test_report_warns_about_an_aliased_baseline_and_small_probes(tokenizer, tiny_model):
    suite = RetentionSuite([ProbeTask("arith", (("1+1=", "2"), ("2+2=", "4")))], max_new_tokens=2)
    with pytest.warns(UserWarning, match="same object"):
        rep = suite.report(tiny_model, tiny_model, tokenizer)
    out = rep.to_dict()
    assert out["num_examples"] == {"arith": 2}
    assert any("same object" in w for w in out["warnings"])
    assert any("arith: n=2" in w for w in out["warnings"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        other = suite.report(tiny_model, build_tiny_llama(len(tokenizer), seed=1), tokenizer)
    assert not any("same object" in w for w in other.warnings)


def test_report_without_sample_sizes_is_unchanged_and_large_probes_are_not_flagged():
    assert RetentionReport.from_scores({"a": 1.0}, {"a": 1.0}).warnings == ()
    big = RetentionReport.from_scores({"a": 1.0}, {"a": 1.0}, num_examples={"a": cr.SMALL_SAMPLE_SIZE})
    assert big.warnings == () and big.num_examples == {"a": cr.SMALL_SAMPLE_SIZE}


# ----------------------------------------------------------------------------------- 15. 範例存檔旗標
@pytest.mark.integration
@pytest.mark.parametrize("name", ["sft", "dpo", "distillation", "grpo_math", "rloo_math"])
def test_example_save_flags(name, tmp_path, monkeypatch):
    for module in ("trl", "datasets", "accelerate"):
        pytest.importorskip(module)
    import importlib

    monkeypatch.syspath_prepend(str(REPO / "examples"))
    sys.modules.pop(f"{name}_tiny", None)
    main = importlib.import_module(f"{name}_tiny").main
    plain = ["--max-steps", "1", "--output-dir", str(tmp_path / "plain")]
    main(plain)
    assert not list((tmp_path / "plain").rglob("checkpoint-*"))
    assert not list((tmp_path / "plain").rglob("final_model"))  # 預設行為不變
    main(["--max-steps", "1", "--output-dir", str(tmp_path / "s"), "--save-steps", "1", "--save-model"])
    (final,) = (tmp_path / "s").rglob("final_model")
    assert (final / "model.safetensors").is_file() and (final / "tokenizer_config.json").is_file()
    (ckpt,) = (tmp_path / "s").rglob("checkpoint-1")
    assert (ckpt / "optimizer.pt").is_file()


@pytest.mark.integration
@pytest.mark.parametrize("name", ["sft", "dpo", "distillation", "grpo_math", "rloo_math"])
def test_example_resume_and_overwrite(name, tmp_path, monkeypatch, capsys):
    for module in ("trl", "datasets", "accelerate"):
        pytest.importorskip(module)
    import importlib

    from research_rl.core.checkpoint import CheckpointError

    monkeypatch.syspath_prepend(str(REPO / "examples"))
    sys.modules.pop(f"{name}_tiny", None)
    main = importlib.import_module(f"{name}_tiny").main
    args = ["--max-steps", "2", "--output-dir", str(tmp_path), "--save-steps", "1"]
    main(args)
    with pytest.raises(CheckpointError):
        main(args)
    err = capsys.readouterr().err
    assert "hint:" in err and "--resume" in err and "--overwrite" in err
    # 模擬中斷：移走最後一個檢查點，讓 --resume 真的從第 1 步接著跑
    (last,) = tmp_path.rglob("checkpoint-2")
    last.rename(tmp_path / "moved")
    assert main([*args, "--resume"])["steps"]["global_step"] == 2
    assert list(tmp_path.rglob("trainer/checkpoint-2"))
    record = main([*args, "--overwrite"])
    assert record["steps"]["global_step"] == 2 and list(tmp_path.rglob("superseded-*"))
    with pytest.raises(SystemExit):
        main([*args, "--resume", "--overwrite"])
