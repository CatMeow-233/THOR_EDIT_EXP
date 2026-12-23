#!/usr/bin/env python3
"""Comprehensive Regression Suite for the RTX 5090 Zero-Blocker Launch Pack.

Verifies 100% of:
  1. F003 + F001 + R2-main-verl-3-1 + F012: Zero stray breakpoint() in verl & safe my_metric fallback
  2. F005: Multi-turn TIR tool-call loss mask (100% assistant=1, 100% sandbox=0 across multi-turn boundaries)
  3. F020: Passrate reward inversion fix (long dtype; any failure->0; passrate branch maps no-exec->0 while main path stays 1)
  4. R2-main-verl-4-1 + R2-main-tools-1 + R3-dense-main-tools-1 + R3-vf-verl-1 + F019:
     >=45 adversarial math cases + repeating-decimal false-positive tests on BOTH math_verifier modules
  5. R3-dense-wt-fast-eval-60-1 + P1s: thor_fast_eval ambiguous --model auto refusal & extraction/resume fixes
  6. Lossless speed modules: fold_rmsnorm_pair FP64 < 1e-12, SparseMoE fold FP64 < 1e-12,
     ChunkedLinearCE loss & grad FP64 < 1e-12, pack_varlen_sequences
  7. bench_5090_roofline.py --dry-run & run_5090_llm_speed_converged.py --dry-run end-to-end execution
"""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
import os
import py_compile
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

PACK_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACK_DIR.parent
for p in (str(REPO_ROOT), str(PACK_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from speed_modules import (
    ChunkedLinearCrossEntropy,
    RMSNorm,
    UnitRMSNorm,
    chunked_linear_cross_entropy,
    fold_rmsnorm_into_linear_list,
    fold_rmsnorm_pair,
    pack_varlen_sequences,
    verify_chunked_ce_fp64,
    verify_rmsnorm_fold_fp64,
)
from bench_5090_roofline import DRY_RUN_PROFILES, SparseMoEBlock
from run_5090_llm_speed_converged import (
    make_synthetic_lm_batches,
    make_train_val_lm_splits,
    run_converged_benchmark,
)
from thor_fast_eval.backends import BackendClient, BackendConfig, BackendRequestError, GenerationParams
from thor_fast_eval.engine import EvalConfig, EvalItem, FastEvalEngine, parse_eval_item
from thor_fast_eval.verifiers import compare_runs, verify_prediction


def _load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_verl_math_verifier():
    # Stub optional heavy deps (jsonlines, pandas) if absent on lightweight CPU test hosts
    for opt_mod in ("jsonlines", "pandas"):
        if opt_mod not in sys.modules:
            try:
                __import__(opt_mod)
            except ImportError:
                sys.modules[opt_mod] = types.ModuleType(opt_mod)
    # Ensure lightweight package stubs for verl.utils.reward_score without pulling ray/vllm
    for pkg_name, pkg_path in [
        ("verl", REPO_ROOT / "verl"),
        ("verl.utils", REPO_ROOT / "verl" / "utils"),
        ("verl.utils.reward_score", REPO_ROOT / "verl" / "utils" / "reward_score"),
    ]:
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(pkg_path)]  # type: ignore[attr-defined]
            sys.modules[pkg_name] = pkg
    _load_module_from_path(
        "verl.utils.reward_score.eval", REPO_ROOT / "verl" / "utils" / "reward_score" / "eval.py"
    )
    return _load_module_from_path(
        "verl.utils.reward_score.math_verifier",
        REPO_ROOT / "verl" / "utils" / "reward_score" / "math_verifier.py",
    )


def _load_inference_math_verifier():
    return _load_module_from_path(
        "inference_math_verifier_under_test", REPO_ROOT / "inference" / "math_verifier.py"
    )


def _extract_vllm_rollout_harness():
    """Extract real `_tir_generate` & helpers from `vllm_rollout_spmd.py` via AST without requiring vllm/ray."""
    src_path = REPO_ROOT / "verl" / "workers" / "rollout" / "vllm_rollout" / "vllm_rollout_spmd.py"
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(src_path))

    ns: Dict[str, Any] = {
        "copy": copy,
        "json": json,
        "json5": json,  # stdlib json handles all valid JSON emitted by _detect_tool
        "torch": torch,
        "Tuple": Tuple,
        "List": List,
        "Any": Any,
    }

    # Execute top-level OBS_START, OBS_END, extract_program, _detect_tool
    wanted_top = {"OBS_START", "OBS_END", "extract_program", "_detect_tool"}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in wanted_top:
                    mod = ast.Module(body=[node], type_ignores=[])
                    exec(compile(mod, str(src_path), "exec"), ns)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted_top:
            mod = ast.Module(body=[node], type_ignores=[])
            exec(compile(mod, str(src_path), "exec"), ns)

    # Extract methods from vLLMRollout
    wanted_methods = {
        "_get_prompts_and_indices",
        "_tokenize_and_find_mask_token_indices",
        "_tir_generate",
    }
    methods: Dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "vLLMRollout":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in wanted_methods:
                    mod = ast.Module(body=[item], type_ignores=[])
                    local_ns: Dict[str, Any] = {}
                    exec(compile(mod, str(src_path), "exec"), ns, local_ns)
                    methods[item.name] = local_ns[item.name]

    assert set(methods.keys()) == wanted_methods, f"Missing methods: {wanted_methods - set(methods.keys())}"
    return ns, methods


class _CharTokenizer:
    """Deterministic 1-char-per-token tokenizer with exact character offset_mapping."""

    eos_token = "<EOS>"
    eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [ord(ch) for ch in text]

    def decode(self, token_ids: List[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr(t) for t in token_ids)

    def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False):
        ids = [ord(ch) for ch in text]
        out: Dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out


class _FakeConfig(dict):
    def __getattr__(self, item):
        return self[item]


class _FakeSamplingParams:
    def __init__(self, n: int = 1):
        self.n = n
        self.detokenize = True
        self.include_stop_str_in_output = True
        self.stop = None


class _FakeOutputItem:
    def __init__(self, text: str, finish_reason: str, stop_reason: Any):
        self.text = text
        self.finish_reason = finish_reason
        self.stop_reason = stop_reason


class _FakeRequestOutput:
    def __init__(self, request_id: int, text: str, finish_reason: str, stop_reason: Any):
        self.request_id = str(request_id)
        self.outputs = [_FakeOutputItem(text, finish_reason, stop_reason)]


class _ScriptedInferenceEngine:
    """Feeds predetermined multi-turn responses keyed by (round_idx, call_idx)."""

    def __init__(self, rounds: List[List[Tuple[str, str, Any]]]):
        self.rounds = rounds
        self.round_idx = 0

    def generate(self, prompts, sampling_params, use_tqdm=False):
        r = self.rounds[self.round_idx]
        self.round_idx += 1
        assert len(prompts) == len(r), f"Round {self.round_idx-1}: expected {len(r)} prompts, got {len(prompts)}"
        return [
            _FakeRequestOutput(i, text, fin, stop)
            for i, (text, fin, stop) in enumerate(r)
        ]


class TestVerlLaunchBlockers(unittest.TestCase):
    """Tests for F003, F001, R2-main-verl-3-1, F012."""

    def test_zero_active_breakpoints_in_entire_verl(self):
        verl_dir = REPO_ROOT / "verl"
        found: List[Tuple[str, int]] = []
        for py_file in sorted(verl_dir.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "breakpoint"
                ):
                    found.append((str(py_file.relative_to(REPO_ROOT)), node.lineno))
        self.assertEqual(found, [], f"Active breakpoint() calls still present: {found}")

    def test_modified_verl_files_compile_cleanly(self):
        targets = [
            REPO_ROOT / "verl/workers/actor/dp_actor.py",
            REPO_ROOT / "verl/trainer/main_ppo.py",
            REPO_ROOT / "verl/trainer/ppo/ray_trainer.py",
            REPO_ROOT / "verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py",
            REPO_ROOT / "verl/utils/reward_score/math_verifier.py",
            REPO_ROOT / "inference/math_verifier.py",
        ]
        for path in targets:
            py_compile.compile(str(path), doraise=True)

    def test_f012_ray_trainer_my_metric_fallback(self):
        """Verify ray_trainer.py handles missing my_metric cleanly without ModuleNotFoundError."""
        src = (REPO_ROOT / "verl/trainer/ppo/ray_trainer.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        # Ensure there is NO top-level bare `from my_metric.metric_utils import ...` outside Try
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("my_metric"):
                self.fail(f"Bare top-level import from my_metric at line {node.lineno}")
        # Execute the try/except block directly to prove fallback returns {} cleanly
        try_blocks = [
            n for n in tree.body
            if isinstance(n, ast.Try)
            and any(
                isinstance(st, ast.ImportFrom) and (st.module or "").startswith("my_metric")
                for st in n.body
            )
        ]
        self.assertEqual(len(try_blocks), 1, "Expected try/except wrapper around my_metric import")
        ns: Dict[str, Any] = {"warnings": __import__("warnings")}
        exec(compile(ast.Module(body=try_blocks, type_ignores=[]), "ray_trainer.py", "exec"), ns)
        self.assertIn("compute_code_metrics", ns)
        self.assertEqual(ns["compute_code_metrics"](batch=None, tokenizer=None), {})


class TestF005AndF020RolloutFixes(unittest.TestCase):
    """Tests for F005 (multi-turn tool loss mask) and F020 (passrate reward inversion)."""

    def _build_rollout(self, rounds, executor_fn, num_calls=5):
        ns, methods = _extract_vllm_rollout_harness()

        class DummyRollout:
            pass

        for name, fn in methods.items():
            setattr(DummyRollout, name, fn)

        r = DummyRollout()
        r.tokenizer = _CharTokenizer()
        r.config = _FakeConfig(
            num_llm_calls_available=num_calls,
            prompt_length=1024,
            response_length=2048,
            use_remote_code=True,
        )
        r.inference_engine = _ScriptedInferenceEngine(rounds)
        r.code_interpreter_batch_call = executor_fn
        return r, ns

    def test_f005_multiturn_loss_mask_exact_100pct_alignment(self):
        """100% of assistant tokens have mask=1 and 100% of sandbox output tokens have mask=0 across 2 tool turns."""
        t0 = "Let me compute step 1.\n```"
        t1 = "python\nprint(1+1)\n```"
        obs1 = "\n```output\n2\n```\n"
        t2 = "Great, now step 2.\n```"
        t3 = "python\nprint(2*3)\n```"
        obs2 = "\n```output\n6\n```\n"
        t4 = "Therefore the final answer is \\boxed{6}."

        rounds = [
            [(t0, "stop", "```")],
            [(t1, "stop", "```")],
            [(t2, "stop", "```")],
            [(t3, "stop", "```")],
            [(t4, "stop", None)],
        ]

        def fake_exec(codes: List[str]):
            out = []
            for c in codes:
                if "1+1" in c:
                    out.append(("2", "Done"))
                elif "2*3" in c:
                    out.append(("6", "Done"))
                else:
                    out.append(("Error", "SyntaxError"))
            return out

        rollout, _ = self._build_rollout(rounds, fake_exec, num_calls=5)
        prompt_ids = [{"prompt_token_ids": rollout.tokenizer.encode("Q: compute 2*(1+1)")}]
        resp_ids_list, masks_list, exec_passes = rollout._tir_generate(
            prompts=prompt_ids,
            sampling_params=_FakeSamplingParams(n=1),
            pass_rate_optimization=False,
        )

        resp_str = rollout.tokenizer.decode(resp_ids_list[0])
        mask = masks_list[0].tolist()
        expected_str = t0 + t1 + obs1 + t2 + t3 + obs2 + t4 + "<EOS>"
        self.assertEqual(resp_str, expected_str)
        self.assertEqual(len(mask), len(expected_str))

        expected_mask = (
            [1.0] * len(t0)
            + [1.0] * len(t1)
            + [0.0] * len(obs1)
            + [1.0] * len(t2)
            + [1.0] * len(t3)
            + [0.0] * len(obs2)
            + [1.0] * len(t4)
            + [1.0] * len("<EOS>")
        )
        self.assertEqual(mask, expected_mask)
        self.assertAlmostEqual(float(exec_passes[0].item()), 1.0, places=6)

    def test_f020_passrate_reward_all_five_regimes(self):
        """Verify b06d449 semantics: long dtype, any failure->0, only passrate branch maps no-exec->0."""
        # Test 1: pass_rate_optimization=True (single code-block attempt)
        rounds_pass_opt = [
            [
                ("", "stop", None),                                # 0: empty output -> 0
                ("Let me think without code...", "length", None),  # 1: truncated/no-code -> 0
                ("No code at all, just text.", "stop", None),      # 2: eos/no-code -> 0
                ("```python\n1/0\n```", "stop", "```"),            # 3: code failed -> 0
                ("```python\nprint(42)\n```", "stop", "```"),      # 4: code passed -> 1
            ]
        ]

        def fake_exec(codes: List[str]):
            return [("42", "Done") if "print(42)" in c else ("ZeroDivisionError", "ZeroDivisionError") for c in codes]

        rollout, _ = self._build_rollout(rounds_pass_opt, fake_exec, num_calls=3)
        prompts = [{"prompt_token_ids": rollout.tokenizer.encode(f"P{i}")} for i in range(5)]
        _, _, passes = rollout._tir_generate(
            prompts=prompts,
            sampling_params=_FakeSamplingParams(n=1),
            pass_rate_optimization=True,
        )
        self.assertEqual(passes.dtype, torch.long)
        self.assertEqual(passes.tolist(), [0, 0, 0, 0, 1])

        # Test 2: main sampling path (pass_rate_optimization=False)
        # - no execution records -> stays 1 (upstream bit-for-bit parity)
        # - any failure (1/2 or 2/3 -> truncated to long 0) -> 0
        # - all passed -> 1
        rounds_main = [
            [
                ("No code at all, just text.", "stop", None),      # sample 0: pure text -> 1
                ("```python\nprint(42)\n```", "stop", "```"),      # sample 1: turn 0 PASS
                ("```python\nprint(42)\n```", "stop", "```"),      # sample 2: turn 0 PASS
                ("```python\nprint(42)\n```", "stop", "```"),      # sample 3: turn 0 PASS
            ],
            [
                ("```python\n1/0\n```", "stop", "```"),            # sample 1: turn 1 FAIL (1/2 -> long 0)
                ("```python\nprint(42)\n```", "stop", "```"),      # sample 2: turn 1 PASS
                ("Therefore \\boxed{42}.", "stop", None),          # sample 3: done after 1/1 PASS -> 1
            ],
            [
                ("```python\n1/0\n```", "stop", "```"),            # sample 2: turn 2 FAIL (2/3 -> long 0)
            ],
        ]
        rollout2, _ = self._build_rollout(rounds_main, fake_exec, num_calls=5)
        prompts2 = [{"prompt_token_ids": rollout2.tokenizer.encode(f"Q{i}")} for i in range(4)]
        _, _, passes2 = rollout2._tir_generate(
            prompts=prompts2,
            sampling_params=_FakeSamplingParams(n=1),
            pass_rate_optimization=False,
        )
        self.assertEqual(passes2.dtype, torch.long)
        self.assertEqual(passes2.tolist(), [1, 0, 0, 1])


class TestMathVerifierFixes(unittest.TestCase):
    """Tests for R2-main-verl-4-1, R2-main-tools-1, R3-dense-main-tools-1, R3-vf-verl-1, F019."""

    @classmethod
    def setUpClass(cls):
        cls.verl_mv = _load_verl_math_verifier()
        cls.inf_mv = _load_inference_math_verifier()

    # >= 45 adversarial math equivalence pairs covering radicals, powers, fractions,
    # negatives, non-digit starts, symbolic expressions, intervals, tuples, sets, booleans, decimals
    ADVERSARIAL_CASES: List[Tuple[str, str, bool]] = [
        # --- Leading-integer FALSE POSITIVE traps (MUST be False) ---
        (r"2\sqrt{3}", r"2\sqrt{2}", False),
        (r"2\sqrt{2}", r"2\sqrt{3}", False),
        (r"2", r"2\sqrt{2}", False),
        (r"2\sqrt{2}", r"2", False),
        (r"10^5", r"10^3", False),
        (r"10^{5}", r"10^{3}", False),
        (r"2^{10}", r"2^{11}", False),
        (r"3\pi", r"3", False),
        (r"3", r"3\pi", False),
        (r"5\sqrt{7}", r"5\sqrt{5}", False),
        (r"-2\sqrt{3}", r"-2\sqrt{2}", False),
        (r"2x+1", r"2x+2", False),
        (r"4x^2", r"4x^3", False),
        (r"7^{2}", r"7^{3}", False),
        (r"3\pi + 1", r"3\pi + 2", False),
        # --- Radicals & Powers TRUE equivalences ---
        (r"2\sqrt{3}", r"\sqrt{12}", True),
        (r"10^5", r"100000", True),
        (r"10^{5}", r"100000", True),
        (r"2^{10}", r"1024", True),
        (r"\sqrt{2}", r"\sqrt 2", True),
        (r"\dfrac{\sqrt{3}}{2}", r"\frac{\sqrt{3}}{2}", True),
        (r"\tfrac{\sqrt{5}}{3}", r"\frac{\sqrt{5}}{3}", True),
        # --- Fractions & Decimals ---
        (r"\frac{1}{2}", r"0.5", True),
        (r"0.5", r"\frac{1}{2}", True),
        (r"-\frac{1}{2}", r"-0.5", True),
        (r"\frac{2}{4}", r"\frac{1}{2}", True),
        (r"\frac{1}{2}", r"\frac{1}{3}", False),
        (r"\frac{3}{4}", r"0.75", True),
        (r"0.33333333", r"0.33333333", True),
        (r"1.66666667", r"1.66666667", True),
        # --- Negative numbers & signs ---
        (r"-3", r"-3.0", True),
        (r"-3", r"3", False),
        (r"- 3", r"-3", True),
        (r"0", r"-0", True),
        # --- Non-digit-leading symbolic, intervals, coordinates, sets (FALSE NEGATIVE traps) ---
        (r"x+1", r"1+x", True),
        (r"x+1", r"x+2", False),
        (r"x^2+1", r"x^2 + 1", True),
        (r"p-q", r"p - q", True),
        (r"[-2,7]", r"[-2, 7]", True),
        (r"(3,\frac{\pi}{2})", r"\left( 3, \frac{\pi}{2} \right)", True),
        (r"\{1,2\}", r"\{1, 2\}", True),
        (r"\pi", r" \pi ", True),
        (r"\pi", r"2\pi", False),
        # --- Booleans & Choices ---
        (r"True", r"true", True),
        (r"\text{True}", r"true", True),
        (r"True", r"False", False),
        (r"A", r"A", True),
        (r"A", r"a", True),
        (r"A", r"B", False),
        (r"$\frac{1}{2}$", r"0.5", True),
    ]

    def test_adversarial_45plus_cases_both_verifiers(self):
        self.assertGreaterEqual(len(self.ADVERSARIAL_CASES), 45)
        for mod_name, mod in (("verl", self.verl_mv), ("inference", self.inf_mv)):
            for pred, gt, expected in self.ADVERSARIAL_CASES:
                with self.subTest(module=mod_name, pred=pred, gt=gt, expected=expected):
                    got = mod.is_equiv(pred, gt)
                    self.assertEqual(
                        got, expected, f"[{mod_name}] is_equiv({pred!r}, {gt!r})={got}, expected {expected}"
                    )

    def test_boxed_compute_score_end_to_end(self):
        for mod_name, mod in (("verl", self.verl_mv), ("inference", self.inf_mv)):
            self.assertEqual(mod.compute_score(r"Thus \boxed{2\sqrt{3}}.", r"2\sqrt{2}", "default"), 0.0)
            self.assertEqual(mod.compute_score(r"Thus \boxed{10^5}.", r"10^3", "default"), 0.0)
            self.assertEqual(mod.compute_score(r"Thus \boxed{2\sqrt{3}}.", r"\sqrt{12}", "default"), 1.0)
            self.assertEqual(mod.compute_score(r"Thus \boxed{\dfrac{\sqrt{3}}{2}}.", r"\frac{\sqrt{3}}{2}", "default"), 1.0)
            self.assertEqual(mod.compute_score(r"Thus \boxed{\left( 3, \frac{\pi}{2} \right)}.", r"(3,\frac{\pi}{2})", "default"), 1.0)
            self.assertEqual(mod.compute_score(r"Thus \boxed{2\sqrt{3}}.", r"2\sqrt{2}", "v2.wformat"), -0.5)

    def test_f019_repeating_decimal_not_flagged_but_looping_text_caught(self):
        """Verify b06d449 F019 semantics: check_repetition unchanged; compute_score strips ```output``` blocks."""
        # 1. Legitimate long repeating decimals inside ```output``` sandbox blocks (MUST score 1.0)
        rep_dec_sandbox_1 = (
            "Let's compute 1/3.\n```python\nfrom decimal import Decimal, getcontext\n"
            "getcontext().prec = 250\nprint(Decimal(1)/Decimal(3))\n```\n"
            "```output\n0." + "3" * 240 + "\n```\n"
            r"So the exact fraction is \boxed{\frac{1}{3}}."
        )
        rep_dec_sandbox_2 = (
            "Let's compute 5/13.\n```python\nprint(Decimal(5)/Decimal(13))\n```\n"
            "```output\n0." + "384615" * 40 + "\n```\n"
            r"The 534th digit is \boxed{6}."
        )
        # 2. Model-written digit loop and degenerate looping text OUTSIDE sandbox blocks (MUST be caught)
        model_digit_loop = "Computing 1/3 gives 0." + "3" * 240 + r", so the answer is \boxed{\frac{1}{3}}."
        looping = "Wait, let me reconsider this intermediate derivation carefully. " * 30 + r" \boxed{6}"

        # Raw check_repetition itself is unchanged (catches both model digit loops and degenerate text)
        for mod_name, mod in (("verl", self.verl_mv), ("inference", self.inf_mv)):
            self.assertTrue(mod.check_repetition(model_digit_loop), f"[{mod_name}] missed model digit loop")
            self.assertTrue(mod.check_repetition(looping), f"[{mod_name}] missed degenerate looping text")

        # End-to-end verl compute_score strips ```output...``` before repetition checking
        self.assertEqual(self.verl_mv.compute_score(rep_dec_sandbox_1, r"\frac{1}{3}", "default"), 1.0)
        self.assertEqual(self.verl_mv.compute_score(rep_dec_sandbox_2, "6", "default"), 1.0)
        self.assertEqual(self.verl_mv.compute_score(model_digit_loop, r"\frac{1}{3}", "default"), 0.0)
        self.assertEqual(self.verl_mv.compute_score(looping, "6", "default"), 0.0)


class _MultiModelMockHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send(self, code: int, payload: Dict[str, Any]):
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/v1/models":
            models = getattr(self.server, "mock_models", [])
            self._send(200, {"data": [{"id": m} for m in models]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        self.server.captured_payloads.append((self.path, body))  # type: ignore[attr-defined]
        if self.path == "/v1/chat/completions":
            self._send(
                200,
                {
                    "choices": [{"message": {"content": "42"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
                },
            )
        else:
            self._send(
                200,
                {
                    "choices": [{"text": "42", "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
                },
            )


class TestThorFastEvalFixes(unittest.TestCase):
    """Tests for R3-dense-wt-fast-eval-60-1 (P0) and high-impact P1 fixes in thor_fast_eval."""

    def setUp(self):
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), _MultiModelMockHandler)
        self.srv.mock_models = []  # type: ignore[attr-defined]
        self.srv.captured_payloads = []  # type: ignore[attr-defined]
        self.port = self.srv.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()

    def test_p0_mlx_auto_refuses_ambiguous_multi_model_list(self):
        self.srv.mock_models = [  # type: ignore[attr-defined]
            "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
            "mlx-community/Llama-3.2-1B-4bit",
            "/local/checkpoints/my_finetuned_model",
        ]
        cfg = BackendConfig(backend="mlx", base_url=self.base_url, model="auto")
        with BackendClient(cfg) as client:
            with self.assertRaises(BackendRequestError) as ctx:
                client.resolve_model()
            self.assertIn("Ambiguous --model auto", str(ctx.exception))

        # P1 fix: even a 1-item /v1/models list on mlx_lm.server can be an unrelated HF cache model,
        # so mlx --model auto MUST refuse and require an explicit --model (or default_model).
        self.srv.mock_models = ["/local/checkpoints/my_finetuned_model"]  # type: ignore[attr-defined]
        with BackendClient(cfg) as client:
            with self.assertRaises(BackendRequestError) as ctx:
                client.resolve_model()
            self.assertIn("Ambiguous --model auto", str(ctx.exception))

        # Explicit --model on mlx succeeds deterministically
        cfg_explicit = BackendConfig(
            backend="mlx", base_url=self.base_url, model="/local/checkpoints/my_finetuned_model"
        )
        with BackendClient(cfg_explicit) as client:
            self.assertEqual(client.resolve_model(), "/local/checkpoints/my_finetuned_model")

        # Single-item list on vllm/sglang still resolves deterministically under auto
        cfg_vllm = BackendConfig(backend="vllm", base_url=self.base_url, model="auto")
        with BackendClient(cfg_vllm) as client:
            self.assertEqual(client.resolve_model(), "/local/checkpoints/my_finetuned_model")

    def test_f135_lr1e_path_not_misclassified_as_chat(self):
        cfg = BackendConfig(backend="vllm", base_url=self.base_url, model="/ckpt/tlc_fold_lr1e-4", mode="auto")
        with BackendClient(cfg) as client:
            self.assertEqual(client.resolve_mode(model_name="/ckpt/tlc_fold_lr1e-4"), "completions")
            self.assertEqual(client.resolve_mode(model_name="DeepSeek-R1-Distill-Qwen-7B"), "chat")
            self.assertEqual(client.resolve_mode(model_name="Qwen2.5-7B-Instruct"), "chat")

    def test_r2_messages_plus_system_prompt_preserved(self):
        self.srv.mock_models = ["Qwen2.5-7B-Instruct"]  # type: ignore[attr-defined]
        cfg = BackendConfig(backend="vllm", base_url=self.base_url, model="Qwen2.5-7B-Instruct", mode="chat")
        with BackendClient(cfg) as client:
            resp = client.generate(
                messages=[{"role": "user", "content": "What is 6*7?"}],
                params=GenerationParams(system_prompt="Be concise."),
            )
            self.assertTrue(resp.ok)
        path, body = self.srv.captured_payloads[-1]  # type: ignore[attr-defined]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(body["messages"][0], {"role": "system", "content": "Be concise."})
        self.assertEqual(body["messages"][1], {"role": "user", "content": "What is 6*7?"})

    def test_f004_resume_filters_stale_records_outside_current_config(self):
        self.srv.mock_models = ["single-model"]  # type: ignore[attr-defined]
        with tempfile.TemporaryDirectory() as td:
            out_jsonl = Path(td) / "out.jsonl"
            # Pre-populate with 1 wanted record + 2 stale records (extra item + sample_idx=1 when k=1)
            stale_rows = [
                {"item_id": "item_0", "sample_idx": 0, "domain": "math", "correct": True, "ok": True},
                {"item_id": "item_0", "sample_idx": 1, "domain": "math", "correct": False, "ok": True},
                {"item_id": "stale_old_item", "sample_idx": 0, "domain": "other", "correct": False, "ok": True},
            ]
            out_jsonl.write_text("\n".join(json.dumps(r) for r in stale_rows) + "\n", encoding="utf-8")

            items = [
                EvalItem(item_id="item_0", prompt="6*7?", gold="42", domain="math"),
                EvalItem(item_id="item_1", prompt="6*7?", gold="42", domain="math"),
            ]
            cfg = EvalConfig(
                backend_config=BackendConfig(backend="vllm", base_url=self.base_url, model="single-model", mode="completions"),
                concurrency=2,
                k=1,
                resume=True,
            )
            summary = FastEvalEngine(cfg).run(items, output_path=out_jsonl)
            self.assertEqual(summary.n_dataset_items, 2)
            self.assertEqual(summary.resumed_existing, 1)
            self.assertEqual(summary.executed_this_run, 1)
            self.assertEqual(summary.metrics["n_items"], 2)
            self.assertEqual(summary.metrics["n_samples"], 2)
            self.assertAlmostEqual(summary.metrics["pass_at_k"]["1"], 1.0, places=6)

    def test_p1_extraction_mc_bool_and_compare_fixes(self):
        # F108 & R2-wt-fast-eval-60-2: choices appended despite "1" or "U.S.A." in stem
        item1 = parse_eval_item({"question": "What is 2-1?", "choices": ["1", "2", "3", "4"], "answer": "0"}, 0)
        self.assertIn("A. 1", item1.prompt or "")
        item2 = parse_eval_item({"question": "In the U.S.A., pick point B.", "choices": ["x", "y"], "answer": "A"}, 1)
        self.assertIn("A. x", item2.prompt or "")

        # R3-dense-wt-fast-eval-60-4: Markdown #### heading does NOT hijack Answer: 42
        r_md = verify_prediction("#### Step 3: Add them\n20 + 22 = 42.\n#### Final Answer\nAnswer: 42", "42")
        self.assertTrue(r_md.correct, f"Markdown heading hijacked extraction: {r_md}")

        # R3-dense-wt-fast-eval-60-5: mid-reasoning 'result: 30' does NOT beat 'the answer is 42.'
        r_phrase = verify_prediction("Intermediate result: 30.\nAdding 12, the answer is 42.", "42")
        self.assertTrue(r_phrase.correct, f"Mid-reasoning result: hijacked answer: {r_phrase}")

        # R3-vf-fast-eval-6: negative \frac and \dfrac
        r_neg = verify_prediction(r"We obtain -\frac{1}{2}", "1/2")
        self.assertFalse(r_neg.correct)
        r_neg_ok = verify_prediction(r"We obtain -\frac{1}{2}", "-1/2")
        self.assertTrue(r_neg_ok.correct)
        r_dfrac = verify_prediction(r"So $\dfrac{3}{4}$", "3/4")
        self.assertTrue(r_dfrac.correct)

        # F090 & R3-dense-wt-fast-eval-60-3: lowercase article 'a' & trailing 'Option C is wrong'
        r_art = verify_prediction("The answer is a bit subtle, but (C) is right.\nC", "C", verifier="mc")
        self.assertTrue(r_art.correct, f"Article 'a' hijacked MC: {r_art}")
        r_opt = verify_prediction(
            "The answer is (B).\nOption A is wrong; Option C is also wrong.", "B", verifier="mc"
        )
        self.assertTrue(r_opt.correct, f"Option C overwrote answer B: {r_opt}")

        # F057 & R2-wt-fast-eval-60-1: MMLU integer index gold + 5-choice valid_letters
        r_mmlu = verify_prediction("The answer is C.", "2", choices=["10", "20", "30", "40"])
        self.assertTrue(r_mmlu.correct)
        r_5opt = verify_prediction(
            "Option A looks plausible, but the answer is E.",
            "A",
            choices=["1", "2", "3", "4", "5"],
        )
        self.assertFalse(r_5opt.correct)
        self.assertEqual(r_5opt.extracted, "E")

        # R3-dense-wt-fast-eval-60-7: bool style
        r_bool = verify_prediction("False.", "FALSE", answer_style="bool")
        self.assertTrue(r_bool.correct)

        # F109: compare_runs excludes ok=False errors from paired McNemar
        cmp = compare_runs(
            [
                {"item_id": "q1", "sample_idx": 0, "correct": True, "ok": True},
                {"item_id": "q2", "sample_idx": 0, "correct": False, "ok": False},
            ],
            [
                {"item_id": "q1", "sample_idx": 0, "correct": True, "ok": True},
                {"item_id": "q2", "sample_idx": 0, "correct": True, "ok": True},
            ],
        )
        self.assertEqual(cmp["n_paired"], 1)
        self.assertEqual(cmp["n01"], 0)
        self.assertEqual(cmp["n_errors_a"], 1)
        self.assertEqual(cmp["n_errors_b"], 0)


class TestLosslessSpeedAndRooflineBench(unittest.TestCase):
    """Tests for fold_rmsnorm_pair, ChunkedLinearCrossEntropy, SparseMoE fold, and roofline --dry-run."""

    def test_fold_rmsnorm_pair_fp64_under_1e12(self):
        res = verify_rmsnorm_fold_fp64(d_in=128, d_out=256, batch=4, seq=16, seed=7)
        self.assertLess(res["max_abs_err"], 1e-12)
        self.assertLess(res["rel_l2_err"], 1e-12)

    def test_sparse_moe_rmsnorm_fold_fp64_under_1e12(self):
        prof = DRY_RUN_PROFILES[0]
        torch.manual_seed(11)
        blk = SparseMoEBlock(prof).double().eval()
        with torch.no_grad():
            blk.norm1.weight.copy_(torch.randn(prof.d_model, dtype=torch.float64) * 0.4 + 1.0)
            blk.norm2.weight.copy_(torch.randn(prof.d_model, dtype=torch.float64) * 0.4 + 1.0)
        folded = blk.fold_rmsnorms_lossless().double().eval()
        self.assertIsInstance(folded.norm1, UnitRMSNorm)
        self.assertIsInstance(folded.norm2, UnitRMSNorm)
        x = torch.randn(2, 16, prof.d_model, dtype=torch.float64)
        with torch.no_grad():
            y_ref = blk(x)
            y_fold = folded(x)
            max_abs = float((y_ref - y_fold).abs().max().item())
        self.assertLess(max_abs, 1e-12, f"SparseMoE RMSNorm fold error={max_abs}")

    def test_chunked_linear_ce_loss_and_grad_fp64_under_1e12(self):
        res = verify_chunked_ce_fp64(n_tokens=128, d_model=64, vocab_size=512, chunk_size=32, seed=19)
        self.assertLess(res["loss_abs_err"], 1e-12)
        self.assertLess(res["grad_hidden_max_abs_err"], 1e-12)
        self.assertLess(res["grad_weight_max_abs_err"], 1e-12)

    def test_chunked_linear_ce_backward_memory_and_grad_parity(self):
        """With gradients, autograd must not keep every chunk's `[chunk, V]` log-softmax."""
        n, d, v, chunk = 512, 16, 1024, 64
        g = torch.Generator().manual_seed(5)
        h0 = torch.randn(n, d, dtype=torch.float64, generator=g)
        w0 = torch.randn(v, d, dtype=torch.float64, generator=g) * 0.05
        b0 = torch.randn(v, dtype=torch.float64, generator=g) * 0.05
        tgt = torch.randint(0, v, (n,), generator=g)
        tgt[::13] = -100
        logits_bytes = n * v * 8  # fp64

        def run(fn):
            h, w, b = (t.clone().requires_grad_(True) for t in (h0, w0, b0))
            kept = {}

            def pack(t):
                st = t.untyped_storage()
                kept[st.data_ptr()] = (st.nbytes(), t)  # hold t so that no address is reused
                return t

            with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                loss = fn(h, w, b)
            n_bytes = sum(nb for nb, _ in kept.values())
            loss.backward()
            return n_bytes, loss.detach(), h.grad, w.grad, b.grad

        F = torch.nn.functional
        ref = run(lambda h, w, b: F.cross_entropy(F.linear(h, w, b), tgt))
        ckpt = run(lambda h, w, b: ChunkedLinearCrossEntropy(chunk_size=chunk)(h, w, tgt, bias=b))
        keep = run(
            lambda h, w, b: ChunkedLinearCrossEntropy(chunk_size=chunk, checkpoint_chunks=False)(h, w, tgt, bias=b)
        )
        self.assertGreaterEqual(ref[0], logits_bytes)
        self.assertGreaterEqual(keep[0], logits_bytes)  # the opt-out keeps all of [N, V]
        self.assertLess(ckpt[0], logits_bytes // 4)
        for got in (ckpt, keep):
            for a, b in zip(ref[1:], got[1:]):
                self.assertLess(float((a - b).abs().max().item()), 1e-12)

    def test_pack_varlen_sequences(self):
        packed = pack_varlen_sequences([[1, 2, 3], [4, 5, 6, 7, 8, 9]])
        self.assertEqual(packed.input_ids.tolist(), [1, 2, 3, 4, 5, 6, 7, 8, 9])
        self.assertEqual(packed.position_ids.tolist(), [0, 1, 2, 0, 1, 2, 3, 4, 5])
        self.assertEqual(packed.cu_seqlens.tolist(), [0, 3, 9])
        self.assertEqual(packed.padded_tokens_saved, 3)
        self.assertAlmostEqual(packed.pad_waste_eliminated_pct, 25.0, places=4)

    def test_p2_moe_realistic_routed_dispatch_exact_and_skewed(self):
        """Verify realistic_routed dispatches every token to its true top-k experts with Zipf skew."""
        prof = DRY_RUN_PROFILES[1]  # 8 experts, top_k=2
        torch.manual_seed(23)
        blk = SparseMoEBlock(prof, dispatch_mode="realistic_routed", router_skew_alpha=1.0).double().eval()
        x = torch.randn(4, 32, prof.d_model, dtype=torch.float64)

        stats = blk.measure_routing_imbalance(x)
        self.assertEqual(sum(stats["expert_counts"]), 4 * 32 * prof.top_k)
        self.assertGreater(stats["max_over_mean"], 1.15)
        self.assertGreater(stats["load_cv"], 0.05)

        # Verify exact match against naive token-by-token reference routing in FP64 (< 1e-12)
        with torch.no_grad():
            y_got = blk(x)
            x_attn = x + blk.forward_attention(x)
            h2 = blk.norm2(x_attn)
            sg, su = blk.shared_gate_up(h2).chunk(2, dim=-1)
            y_shared = blk.shared_down(torch.nn.functional.silu(sg) * su)

            h_flat = h2.reshape(-1, prof.d_model)
            logits = blk.router(h_flat) + blk.router_bias.to(dtype=h_flat.dtype)
            tk_v, tk_i = torch.topk(logits, k=prof.top_k, dim=-1)
            tk_w = torch.nn.functional.softmax(tk_v, dim=-1, dtype=torch.float32).to(h_flat.dtype)
            y_ref_routed = torch.zeros_like(h_flat)
            for t_idx in range(h_flat.size(0)):
                ht = h_flat[t_idx : t_idx + 1]
                for k_idx in range(prof.top_k):
                    e_id = int(tk_i[t_idx, k_idx].item())
                    gu = torch.nn.functional.linear(ht, blk.expert_gate_up[e_id])
                    eg, eu = gu.chunk(2, dim=-1)
                    eo = torch.nn.functional.linear(torch.nn.functional.silu(eg) * eu, blk.expert_down[e_id])
                    y_ref_routed[t_idx] += tk_w[t_idx, k_idx] * eo[0]
            y_ref = x_attn + y_shared + y_ref_routed.view_as(x)
            max_err = float((y_got - y_ref).abs().max().item())
        self.assertLess(max_err, 1e-12, f"realistic_routed mismatch vs exact reference: {max_err}")

    def test_p2_varlen_cu_seqlens_zero_cross_document_leakage(self):
        """Verify Stage 4 cu_seqlens attention has literally 0.0 cross-document attention leakage."""
        prof = DRY_RUN_PROFILES[0]
        torch.manual_seed(31)
        blk = SparseMoEBlock(prof, dispatch_mode="realistic_routed", router_skew_alpha=1.0).double().eval()
        packed = pack_varlen_sequences([[1, 2, 3, 4, 5], list(range(9)), list(range(7))])
        cu = packed.cu_seqlens  # [0, 5, 14, 21]

        x_a = torch.randn(1, 21, prof.d_model, dtype=torch.float64)
        x_b = x_a.clone()
        # Perturb Doc 0 [0:5] and Doc 2 [14:21] massively; keep Doc 1 [5:14] identical
        x_b[:, 0:5, :] += 10.0 * torch.randn(1, 5, prof.d_model, dtype=torch.float64)
        x_b[:, 14:21, :] -= 10.0 * torch.randn(1, 7, prof.d_model, dtype=torch.float64)

        with torch.no_grad():
            # 1. With cu_seqlens: attention leakage into Doc 1 MUST be literally 0.0
            attn_a = blk.forward_attention(x_a, cu_seqlens=cu)
            attn_b = blk.forward_attention(x_b, cu_seqlens=cu)
            doc1_leak = float((attn_a[:, 5:14, :] - attn_b[:, 5:14, :]).abs().max().item())
            self.assertEqual(doc1_leak, 0.0, f"Cross-document attention leakage detected: {doc1_leak}")

            # 2. Prove test sensitivity: WITHOUT cu_seqlens (flat attention), Doc 1 leaks > 1e-3
            flat_a = blk.forward_attention(x_a, cu_seqlens=None)
            flat_b = blk.forward_attention(x_b, cu_seqlens=None)
            flat_leak = float((flat_a[:, 5:14, :] - flat_b[:, 5:14, :]).abs().max().item())
            self.assertGreater(flat_leak, 1e-3)

            # 3. Full SparseMoEBlock with cu_seqlens matches per-document standalone forward (< 1e-12)
            y_packed = blk(x_a, cu_seqlens=cu)
            for s, e in ((0, 5), (5, 14), (14, 21)):
                y_single = blk(x_a[:, s:e, :], cu_seqlens=None)
                doc_err = float((y_packed[:, s:e, :] - y_single).abs().max().item())
                self.assertLess(doc_err, 1e-12, f"Packed vs standalone mismatch on [{s}:{e}]: {doc_err}")

    def test_p2_converged_benchmark_warmup_and_alternating_arm_order(self):
        """Verify explicit per-arm warmup and alternating arm execution order across seeds."""
        res = run_converged_benchmark(
            seeds=[0, 1],
            steps=2,
            batch_size=2,
            seq_len=16,
            vocab_size=128,
            d_model=32,
            n_heads=4,
            d_ff=64,
            n_layers=1,
            chunk_size=16,
            use_compile=False,
            force_cpu=True,
            out_path=None,
            warmup_steps=2,
        )
        self.assertEqual(res["meta"]["warmup_steps"], 2)
        self.assertEqual(res["meta"]["arm_order_policy"], "alternating_per_seed_with_per_arm_warmup")
        self.assertEqual(res["per_seed"][0]["arm_order"], ["baseline_eager", "chunked_ce_lossless"])
        self.assertEqual(res["per_seed"][1]["arm_order"], ["chunked_ce_lossless", "baseline_eager"])
        # Warmup ran on throwaway copies, so both timed arms start from identical weights & match in FP32
        for entry in res["per_seed"]:
            loss_base = entry["arms"]["baseline_eager"]["final_train_loss"]
            loss_chk = entry["arms"]["chunked_ce_lossless"]["final_train_loss"]
            self.assertAlmostEqual(loss_base, loss_chk, places=4)

    def test_bench_5090_roofline_dry_run_cli(self):
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "roofline_dry.json"
            env = dict(os.environ, OMP_NUM_THREADS="1")
            proc = subprocess.run(
                [sys.executable, str(PACK_DIR / "bench_5090_roofline.py"), "--dry-run", "--out", str(out_json)],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(data["meta"]["dry_run"])
            self.assertIn("moe_2.02B_1.15B_act_dryrun", data["profiles"])
            self.assertIn("moe_5.0B_1.0B_act_dryrun", data["profiles"])
            for pdata in data["profiles"].values():
                for stage in (
                    "1_baseline_bf16_eager",
                    "2_plus_rmsnorm_fold",
                    "3_plus_chunked_ce",
                    "4_plus_varlen_packing",
                    "5_plus_compile_cudagraphs",
                    "6_plus_fp8_scaled_mm",
                ):
                    self.assertIn(stage, pdata["stages"])
                st1 = pdata["stages"]["1_baseline_bf16_eager"]
                self.assertEqual(st1["dispatch_mode"], "realistic_routed")
                self.assertIn("balanced_ref_median_ms", st1)
                self.assertIn("routing_imbalance", st1)
                st4 = pdata["stages"]["4_plus_varlen_packing"]
                self.assertTrue(st4["varlen_cu_seqlens_applied"])

    def test_run_5090_llm_speed_converged_dry_run_cli(self):
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "speed_dry.json"
            env = dict(os.environ, OMP_NUM_THREADS="1")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(PACK_DIR / "run_5090_llm_speed_converged.py"),
                    "--dry-run",
                    "--out",
                    str(out_json),
                ],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertLess(data["fp64_parity_audits"]["rmsnorm_fold"]["max_abs_err"], 1e-12)
            self.assertLess(data["fp64_parity_audits"]["chunked_ce"]["loss_abs_err"], 1e-12)
            self.assertGreaterEqual(data["meta"]["warmup_steps"], 1)
            self.assertEqual(len(data["per_seed"][0]["arm_order"]), 2)
            self.assertEqual(
                data["meta"]["val_split_policy"], "shared_markov_table_disjoint_sequences"
            )


class TestStage1Bugfixes(unittest.TestCase):
    """Regression tests for Stage 1 RTX 5090 real-GPU bugs (ChunkedLinearCE host sync & val_batch mismatch)."""

    def test_bugfix_chunked_ce_ast_zero_host_sync_calls(self):
        """AST check: zero .item()/.tolist()/.cpu()/.numpy() calls in hot forward/backward paths of speed_modules.py."""
        src_path = PACK_DIR / "speed_modules.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        forbidden_attrs = {"item", "tolist", "cpu", "numpy"}
        hot_targets: List[Tuple[str, ast.AST]] = []

        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in ("chunked_linear_cross_entropy", "_chunk_ce_sum"):
                hot_targets.append((node.name, node))
            elif isinstance(node, ast.ClassDef) and node.name == "ChunkedLinearCrossEntropy":
                hot_targets.append((node.name, node))
            elif isinstance(node, ast.ClassDef) and node.name in ("RMSNorm", "UnitRMSNorm"):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "forward":
                        hot_targets.append((f"{node.name}.forward", item))

        self.assertGreaterEqual(len(hot_targets), 5)
        violations: List[Tuple[str, str, int]] = []
        for label, subtree in hot_targets:
            for sub in ast.walk(subtree):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr in forbidden_attrs
                ):
                    violations.append((label, f".{sub.func.attr}()", sub.lineno))
        self.assertEqual(
            violations,
            [],
            f"Forbidden host-sync / graph-break calls found in hot paths: {violations}",
        )

    def test_bugfix_chunked_ce_zero_dynamo_graph_breaks(self):
        """Verify torch._dynamo.explain reports graph_break_count == 0 and aot_eager fullgraph compiles cleanly."""
        import torch._dynamo

        ce = ChunkedLinearCrossEntropy(chunk_size=16, ignore_index=-100)
        g = torch.Generator().manual_seed(123)
        h = torch.randn(40, 32, generator=g, requires_grad=True)
        w = torch.randn(64, 32, generator=g, requires_grad=True)
        b = torch.randn(64, generator=g, requires_grad=True)
        t_partial = torch.randint(0, 64, (40,), generator=g)
        t_partial[::2] = -100
        t_all_ignored = torch.full((40,), -100, dtype=torch.long)

        for label, targets, bias in (
            ("partial_no_bias", t_partial, None),
            ("partial_with_bias", t_partial, b),
            ("all_ignored", t_all_ignored, b),
        ):
            torch._dynamo.reset()
            exp = torch._dynamo.explain(ce)(h, w, targets, bias)
            self.assertEqual(
                exp.graph_break_count,
                0,
                f"[{label}] Expected 0 Dynamo graph breaks, got {exp.graph_break_count}: {exp.break_reasons}",
            )
            self.assertEqual(exp.graph_count, 1, f"[{label}] Expected single compiled graph")

        # Verify fullgraph=True forward+backward with offline aot_eager backend (no inductor/network)
        torch._dynamo.reset()
        compiled_ce = torch.compile(ce, backend="aot_eager", fullgraph=True)
        for targets in (t_partial, t_all_ignored):
            h_e = h.detach().clone().requires_grad_(True)
            w_e = w.detach().clone().requires_grad_(True)
            b_e = b.detach().clone().requires_grad_(True)
            loss_e = ce(h_e, w_e, targets, b_e)
            loss_e.backward()

            h_c = h.detach().clone().requires_grad_(True)
            w_c = w.detach().clone().requires_grad_(True)
            b_c = b.detach().clone().requires_grad_(True)
            loss_c = compiled_ce(h_c, w_c, targets, b_c)
            loss_c.backward()

            self.assertTrue(torch.isfinite(loss_c).all())
            self.assertLess(float((loss_e - loss_c).abs().item()), 1e-6)
            self.assertLess(float((h_e.grad - h_c.grad).abs().max().item()), 1e-6)
            self.assertLess(float((w_e.grad - w_c.grad).abs().max().item()), 1e-6)
            self.assertLess(float((b_e.grad - b_c.grad).abs().max().item()), 1e-6)

    def test_bugfix_chunked_ce_exact_parity_and_all_ignored_edge_cases(self):
        """Verify ChunkedLinearCE loss & grad parity across dtypes, partial/all ignore, and non-divisible chunks."""
        n_tok, d_model, vocab_size, chunk_size = 53, 32, 97, 16  # 53 % 16 != 0
        g = torch.Generator().manual_seed(77)
        h_base = torch.randn(n_tok, d_model, dtype=torch.float64, generator=g)
        w_base = torch.randn(vocab_size, d_model, dtype=torch.float64, generator=g) * 0.1
        b_base = torch.randn(vocab_size, dtype=torch.float64, generator=g) * 0.1

        t_std = torch.randint(0, vocab_size, (n_tok,), generator=g)
        t_partial = t_std.clone()
        t_partial[::2] = -100
        # Also make one full interior chunk [16:32] 100% ignored
        t_partial[16:32] = -100
        t_all_ignored = torch.full((n_tok,), -100, dtype=torch.long)

        criterion = ChunkedLinearCrossEntropy(chunk_size=chunk_size, ignore_index=-100)

        dtype_tols = (
            (torch.float64, 1e-12),
            (torch.float32, 1e-6),
            (torch.bfloat16, 1e-3),
        )

        for dt, tol in dtype_tols:
            for mask_name, targets in (("standard", t_std), ("partial_50pct_and_empty_chunk", t_partial)):
                for use_bias in (False, True):
                    with self.subTest(dtype=str(dt), mask=mask_name, bias=use_bias):
                        h_ref = h_base.to(dt).clone().requires_grad_(True)
                        w_ref = w_base.to(dt).clone().requires_grad_(True)
                        b_ref = b_base.to(dt).clone().requires_grad_(True) if use_bias else None

                        logits_ref = torch.nn.functional.linear(h_ref, w_ref, b_ref)
                        if logits_ref.dtype != torch.float64:
                            logits_ref = logits_ref.float()
                        loss_ref = torch.nn.functional.cross_entropy(
                            logits_ref, targets, ignore_index=-100
                        )
                        loss_ref.backward()

                        h_chk = h_base.to(dt).clone().requires_grad_(True)
                        w_chk = w_base.to(dt).clone().requires_grad_(True)
                        b_chk = b_base.to(dt).clone().requires_grad_(True) if use_bias else None
                        loss_chk = criterion(h_chk, w_chk, targets, bias=b_chk)
                        loss_chk.backward()

                        self.assertTrue(torch.isfinite(loss_chk).all())
                        self.assertTrue(torch.isfinite(h_chk.grad).all())
                        self.assertTrue(torch.isfinite(w_chk.grad).all())
                        self.assertLess(float((loss_ref - loss_chk).abs().item()), tol)
                        self.assertLess(float((h_ref.grad - h_chk.grad).abs().max().item()), tol)
                        self.assertLess(float((w_ref.grad - w_chk.grad).abs().max().item()), tol)
                        if use_bias:
                            self.assertTrue(torch.isfinite(b_chk.grad).all())
                            self.assertLess(float((b_ref.grad - b_chk.grad).abs().max().item()), tol)

            # All-ignored edge case (valid_total == 0): exact 0.0 loss & exact 0.0 finite gradients
            for use_bias in (False, True):
                with self.subTest(dtype=str(dt), mask="all_ignored", bias=use_bias):
                    h_z = h_base.to(dt).clone().requires_grad_(True)
                    w_z = w_base.to(dt).clone().requires_grad_(True)
                    b_z = b_base.to(dt).clone().requires_grad_(True) if use_bias else None
                    loss_z = criterion(h_z, w_z, t_all_ignored, bias=b_z)
                    loss_z.backward()

                    self.assertTrue(torch.isfinite(loss_z).all())
                    self.assertEqual(float(loss_z.item()), 0.0)
                    self.assertTrue(torch.isfinite(h_z.grad).all())
                    self.assertTrue(torch.isfinite(w_z.grad).all())
                    self.assertTrue(bool((h_z.grad == 0).all().item()))
                    self.assertTrue(bool((w_z.grad == 0).all().item()))
                    if use_bias:
                        self.assertTrue(torch.isfinite(b_z.grad).all())
                        self.assertTrue(bool((b_z.grad == 0).all().item()))

        # Empty 0-token batch edge case
        h_empty = torch.empty((0, d_model), dtype=torch.float32, requires_grad=True)
        w_empty = w_base.to(torch.float32).clone().requires_grad_(True)
        b_empty = b_base.to(torch.float32).clone().requires_grad_(True)
        t_empty = torch.empty((0,), dtype=torch.long)
        loss_empty = chunked_linear_cross_entropy(h_empty, w_empty, t_empty, chunk_size=16, bias=b_empty)
        loss_empty.backward()
        self.assertEqual(float(loss_empty.item()), 0.0)
        self.assertTrue(bool((w_empty.grad == 0).all().item()))
        self.assertTrue(bool((b_empty.grad == 0).all().item()))

    def test_all_ignored_head_only_backward(self):
        # A zero built solely from frozen activations would disconnect the head.
        ce = ChunkedLinearCrossEntropy(chunk_size=4)
        compiled = torch.compile(ce, backend="aot_eager", fullgraph=True)
        for n, fn in ((0, ce), (3, ce), (9, ce), (9, compiled)):
            with self.subTest(tokens=n, compiled=fn is compiled):
                h = torch.randn(n, 5)
                w = torch.randn(11, 5, requires_grad=True)
                b = torch.randn(11, requires_grad=True)
                loss = fn(h, w, torch.full((n,), -100, dtype=torch.long), b)
                loss.backward()
                self.assertEqual(loss.item(), 0.0)
                self.assertIsNone(h.grad)
                for p in (w, b):
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.equal(p.grad, torch.zeros_like(p)))

    def test_mismatched_target_counts_rejected_before_reduction(self):
        h, w = torch.randn(2, 5, 3), torch.randn(7, 3)
        for count in (0, 9, 11, 15):
            for label in (1, -100):
                with self.subTest(count=count, label=label):
                    with self.assertRaisesRegex(ValueError, "one target per hidden row"):
                        chunked_linear_cross_entropy(h, w, torch.full((count,), label), chunk_size=4)

    def test_markov_split_rejects_impossible_disjoint_validation(self):
        with self.assertRaisesRegex(ValueError, "disjoint validation"):
            make_train_val_lm_splits(n_train_batches=1, batch_size=1, seq_len=2, vocab_size=1, seed=5)

    def test_bugfix_val_batch_shared_markov_table_and_disjoint_sequences(self):
        """Verify train and val batches share ONE Markov transition matrix while keeping sequences disjoint."""
        vocab_size = 64
        train_batches, val_batches, table = make_train_val_lm_splits(
            n_train_batches=24,
            n_val_batches=4,
            batch_size=8,
            seq_len=32,
            vocab_size=vocab_size,
            seed=7,
        )

        # 1. Exact membership: 100% of train AND val transitions obey the shared transition table
        allowed = [set(table[v].tolist()) for v in range(vocab_size)]
        for split_name, batches in (("train", train_batches), ("val", val_batches)):
            total_edges = 0
            valid_edges = 0
            for batch in batches:
                src = batch[:, :-1].reshape(-1).tolist()
                dst = batch[:, 1:].reshape(-1).tolist()
                for u, v in zip(src, dst):
                    total_edges += 1
                    if v in allowed[u]:
                        valid_edges += 1
            self.assertEqual(
                valid_edges,
                total_edges,
                f"[{split_name}] Found transitions outside shared Markov table",
            )

        # 2. Empirical transition distribution parity (smoothed KL near zero vs independent table)
        def _empirical_counts(batches: List[torch.Tensor]) -> torch.Tensor:
            counts = torch.zeros((vocab_size, vocab_size), dtype=torch.float64)
            for b in batches:
                src = b[:, :-1].reshape(-1)
                dst = b[:, 1:].reshape(-1)
                counts.index_put_((src, dst), torch.ones_like(src, dtype=torch.float64), accumulate=True)
            return counts

        c_train = _empirical_counts(train_batches)
        c_val = _empirical_counts(val_batches)
        # Support overlap: fraction of val transitions that also occurred in train
        val_total = float(c_val.sum().item())
        val_in_train_support = float(c_val[c_train > 0].sum().item()) / val_total
        self.assertGreater(
            val_in_train_support,
            0.95,
            f"Val transitions do not match train Markov support: {val_in_train_support:.4f}",
        )

        # Contrast with an independent random Markov table (old f1c4582 bug) to prove test sensitivity
        indep_val = make_synthetic_lm_batches(4, 8, 32, vocab_size, seed=7 * 997 + 99)
        c_indep = _empirical_counts(indep_val)
        indep_in_train_support = float(c_indep[c_train > 0].sum().item()) / float(c_indep.sum().item())
        self.assertLess(indep_in_train_support, 0.25)

        # Smoothed empirical transition KL(P_val || P_train) is small for shared table, large for independent
        eps = 1e-3
        p_train = (c_train + eps) / (c_train.sum(dim=-1, keepdim=True) + eps * vocab_size)
        p_val = (c_val + eps) / (c_val.sum(dim=-1, keepdim=True) + eps * vocab_size)
        p_indep = (c_indep + eps) / (c_indep.sum(dim=-1, keepdim=True) + eps * vocab_size)
        kl_shared = float((p_val * (p_val.log() - p_train.log())).sum(dim=-1).mean().item())
        kl_indep = float((p_indep * (p_indep.log() - p_train.log())).sum(dim=-1).mean().item())
        self.assertLess(kl_shared, 0.35, f"Shared-table empirical KL too high: {kl_shared:.4f}")
        self.assertGreater(kl_indep, 3.0, f"Independent-table KL unexpectedly low: {kl_indep:.4f}")

        # 3. Strict sequence disjointness (zero identical train/val windows)
        train_windows = {tuple(row.tolist()) for b in train_batches for row in b}
        val_windows = {tuple(row.tolist()) for b in val_batches for row in b}
        self.assertEqual(len(val_windows), sum(len(batch) for batch in val_batches))
        self.assertTrue(
            train_windows.isdisjoint(val_windows),
            f"Found leaked identical sequences between train and val: {len(train_windows & val_windows)}",
        )

    def test_bugfix_converged_val_nll_decreases_with_train_loss(self):
        """Fast CPU convergence smoke test: val_nll decreases alongside train_loss and matches across CE arms."""
        common_kwargs = dict(
            seeds=[0],
            batch_size=8,
            seq_len=32,
            vocab_size=64,
            d_model=64,
            n_heads=4,
            d_ff=128,
            n_layers=2,
            chunk_size=32,
            use_compile=False,
            force_cpu=True,
            out_path=None,
            warmup_steps=1,
        )
        res_init = run_converged_benchmark(steps=1, **common_kwargs)
        res_conv = run_converged_benchmark(steps=300, **common_kwargs)

        self.assertEqual(
            res_conv["meta"]["val_split_policy"], "shared_markov_table_disjoint_sequences"
        )
        init_base = res_init["per_seed"][0]["arms"]["baseline_eager"]
        conv_base = res_conv["per_seed"][0]["arms"]["baseline_eager"]
        conv_chk = res_conv["per_seed"][0]["arms"]["chunked_ce_lossless"]

        # Both train_loss and val_nll must decrease sharply (never diverge to ~34-37)
        self.assertLess(conv_base["final_train_loss"], 3.0)
        self.assertLess(conv_base["val_nll"], 3.0)
        self.assertLess(conv_base["val_nll"], init_base["val_nll"] * 0.1)
        self.assertLess(abs(conv_base["val_nll"] - conv_base["final_train_loss"]), 1.0)

        # Dense CE and ChunkedLinearCE must remain numerically consistent
        self.assertAlmostEqual(conv_base["final_train_loss"], conv_chk["final_train_loss"], places=3)
        self.assertAlmostEqual(conv_base["val_nll"], conv_chk["val_nll"], places=3)
        self.assertLess(conv_chk["fold_val_nll_delta"], 1e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
