"""Stdlib unittest + real local HTTP/1.1 stress suite for THOR Fast Eval.

Uses `http.server.ThreadingHTTPServer` on `127.0.0.1:0` (ephemeral port) with
true HTTP/1.1 Keep-Alive, zero third-party deps, zero GPU usage.
"""

from __future__ import annotations

import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
import sys
from pathlib import Path
import socket
import tempfile
import threading
import unittest
from typing import Any

_PACK_ROOT = str(Path(__file__).resolve().parents[1])
if _PACK_ROOT not in sys.path:
    sys.path.insert(0, _PACK_ROOT)

from thor_fast_eval.backends import (
    BACKEND_PRESETS,
    BackendClient,
    BackendConfig,
    BackendRequestError,
    GenerationParams,
    sglang_flush_cache,
    sglang_update_weights_from_disk,
    surogate_serve_command,
)
from thor_fast_eval.cli import main as cli_main
from thor_fast_eval.engine import (
    EvalConfig,
    EvalItem,
    FastEvalEngine,
    bench_throughput,
    load_dataset,
    parse_eval_item,
)
from thor_fast_eval.verifiers import (
    WILSON_Z_95,
    aggregate_results,
    compare_runs,
    exact_mcnemar,
    pass_at_k,
    verify_prediction,
    wilson_ci,
)


class _KeepAliveThreadingServer(ThreadingHTTPServer):
    """High-backlog multi-threaded HTTP/1.1 mock server for concurrency stress tests."""

    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 256

    def __init__(self, server_address: tuple[str, int], handler_cls: type[BaseHTTPRequestHandler]):
        self.state_lock = threading.Lock()
        self.models: list[str] = ["thor-tlc-qwen-base"]
        self.mode_hits: dict[str, int] = {"/v1/completions": 0, "/v1/chat/completions": 0}
        self.admin_hits: dict[str, int] = {"/flush_cache": 0, "/update_weights_from_disk": 0}
        self.last_payloads: list[dict[str, Any]] = []
        self.record_payloads: bool = True
        self.total_connections: int = 0
        self.total_requests: int = 0

        # Fault-injection controls
        self.fault_503_every: int = 0  # if >0, first-attempt fault pattern
        self.fault_drop_every: int = 0
        self.fault_rate_503: float = 0.0
        self.fault_rate_drop: float = 0.0
        self.seen_prompt_counts: dict[str, int] = {}
        self.injected_503: int = 0
        self.injected_drops: int = 0

        # Fixed token usage reported by mock server
        self.prompt_tokens: int = 32
        self.completion_tokens: int = 64

        # Custom responder: (prompt_str, payload) -> response_text
        self.answer_fn = None
        super().__init__(server_address, handler_cls)

    def get_request(self) -> tuple[socket.socket, Any]:
        sock, addr = super().get_request()
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        with self.state_lock:
            self.total_connections += 1
        return sock, addr


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, body: dict[str, Any], *, close: bool = False) -> None:
        raw = json.dumps(body, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        if close:
            self.send_header("Connection", "close")
            self.close_connection = True
        else:
            self.send_header("Connection", "keep-alive")
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()

    def do_GET(self) -> None:
        srv: _KeepAliveThreadingServer = self.server  # type: ignore[assignment]
        if self.path == "/v1/models":
            with srv.state_lock:
                models = list(srv.models)
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [{"id": m, "object": "model"} for m in models],
                },
            )
            return
        self._send_json(404, {"error": f"unknown GET path {self.path}"})

    def do_POST(self) -> None:
        srv: _KeepAliveThreadingServer = self.server  # type: ignore[assignment]
        length = int(self.headers.get("Content-Length") or "0")
        raw_body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except Exception:
            self._send_json(400, {"error": "invalid json"})
            return

        if self.path == "/flush_cache":
            with srv.state_lock:
                srv.admin_hits["/flush_cache"] += 1
            self._send_json(200, {"status": "flushed"})
            return

        if self.path == "/update_weights_from_disk":
            with srv.state_lock:
                srv.admin_hits["/update_weights_from_disk"] += 1
            self._send_json(
                200,
                {"success": True, "model_path": payload.get("model_path", "")},
            )
            return

        if self.path not in ("/v1/completions", "/v1/chat/completions"):
            self._send_json(404, {"error": f"unknown POST path {self.path}"})
            return

        # Extract prompt key for deterministic fault injection & response generation
        if self.path == "/v1/completions":
            prompt_text = str(payload.get("prompt", ""))
        else:
            msgs = payload.get("messages") or []
            prompt_text = str(msgs[-1].get("content", "")) if msgs else ""

        action = "ok"
        with srv.state_lock:
            srv.total_requests += 1
            srv.mode_hits[self.path] = srv.mode_hits.get(self.path, 0) + 1
            if srv.record_payloads:
                srv.last_payloads.append({"path": self.path, "payload": payload})
            attempt_idx = srv.seen_prompt_counts.get(prompt_text, 0)
            srv.seen_prompt_counts[prompt_text] = attempt_idx + 1
            req_num = srv.total_requests

            # Deterministic fault injection on first attempt of matching items
            if attempt_idx == 0 and (srv.fault_503_every > 0 or srv.fault_drop_every > 0):
                item_hash = sum(ord(ch) for ch in prompt_text) + req_num
                if srv.fault_503_every > 0 and (item_hash % srv.fault_503_every == 0):
                    action = "503"
                    srv.injected_503 += 1
                elif srv.fault_drop_every > 0 and (item_hash % srv.fault_drop_every == 1):
                    action = "drop"
                    srv.injected_drops += 1

        if action == "503":
            self._send_json(503, {"error": "server temporarily overloaded"})
            return

        if action == "drop":
            # Abruptly terminate socket without HTTP response to simulate broken keep-alive
            self.close_connection = True
            try:
                self.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self.connection.close()
            except OSError:
                pass
            return

        # Compute deterministic answer
        if srv.answer_fn is not None:
            answer_text = srv.answer_fn(prompt_text, payload)
        else:
            # Parse "Compute <a> + <b>" or echo marker
            answer_text = _default_mock_answer(prompt_text)

        n = int(payload.get("n") or 1)
        model = str(payload.get("model") or "mock-model")
        usage = {
            "prompt_tokens": srv.prompt_tokens,
            "completion_tokens": srv.completion_tokens * n,
            "total_tokens": srv.prompt_tokens + srv.completion_tokens * n,
        }

        if self.path == "/v1/completions":
            choices = [
                {
                    "index": i,
                    "text": answer_text,
                    "finish_reason": "stop",
                    "logprobs": {"tokens": ["42"]} if payload.get("logprobs") else None,
                }
                for i in range(n)
            ]
        else:
            choices = [
                {
                    "index": i,
                    "message": {"role": "assistant", "content": answer_text},
                    "finish_reason": "stop",
                    "logprobs": {"content": []} if payload.get("logprobs") else None,
                }
                for i in range(n)
            ]

        self._send_json(200, {"id": "cmpl-mock", "model": model, "choices": choices, "usage": usage})


def _default_mock_answer(prompt: str) -> str:
    # Supports prompts like "[id=42] What is 10 + 32?" or "GOLD=B"
    if "GOLD=" in prompt:
        val = prompt.split("GOLD=", 1)[1].split()[0].strip()
        if val in ("A", "B", "C", "D"):
            return f"Reasoning step. The answer is ({val})."
        return f"Step by step calculation yields \\boxed{{{val}}}."
    return "The result is \\boxed{5050}."


@contextlib.contextmanager
def run_mock_server():
    srv = _KeepAliveThreadingServer(("127.0.0.1", 0), _MockOpenAIHandler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        yield srv, f"http://127.0.0.1:{port}/v1"
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)


class TestBackendsAndProfiles(unittest.TestCase):
    def test_presets_and_serve_cmd_and_secret_safety(self) -> None:
        self.assertEqual(BACKEND_PRESETS["surogate"].default_base_url, "http://127.0.0.1:8080/v1")
        self.assertEqual(BACKEND_PRESETS["surogate"].default_model, "surogate")
        self.assertEqual(BACKEND_PRESETS["sglang"].default_base_url, "http://127.0.0.1:30000/v1")
        self.assertEqual(BACKEND_PRESETS["vllm"].default_base_url, "http://127.0.0.1:8000/v1")
        self.assertEqual(BACKEND_PRESETS["mlx"].default_base_url, "http://127.0.0.1:8080/v1")

        cmd = surogate_serve_command("/data/tlc_folded")
        self.assertIn("surogate serve /data/tlc_folded", cmd)
        self.assertIn("--served-model-name surogate", cmd)
        self.assertIn("--max-num-seqs 64", cmd)
        self.assertIn("--kv-capacity auto", cmd)

        # Ensure API key comes only from env var and is NEVER serialized in to_safe_dict()
        env_key = "THOR_FAST_EVAL_TEST_SECRET_KEY"
        os.environ[env_key] = "sk-super-secret-do-not-leak"
        try:
            cfg = BackendConfig(backend="openai", base_url="http://127.0.0.1:9999/v1", api_key_env=env_key)
            self.assertEqual(cfg.resolve_api_key(), "sk-super-secret-do-not-leak")
            safe = json.dumps(cfg.to_safe_dict())
            self.assertNotIn("sk-super-secret-do-not-leak", safe)
            self.assertTrue(cfg.to_safe_dict()["api_key_configured"])
        finally:
            os.environ.pop(env_key, None)

    def test_all_profiles_completions_chat_and_model_autodetect(self) -> None:
        with run_mock_server() as (srv, base_url):
            srv.models = ["Qwen2.5-7B-TLC-Base"]
            items = [
                EvalItem(item_id="m1", prompt="Solve: GOLD=42", gold="42", domain="math"),
                EvalItem(item_id="mc1", prompt="Pick option: GOLD=B", gold="B", domain="mc"),
            ]

            for backend_name, mode, req_model in (
                ("surogate", "completions", "auto"),
                ("sglang", "completions", "auto"),
                ("vllm", "chat", "auto"),
                ("mlx", "chat", "Qwen2.5-7B-TLC-Base"),
            ):
                cfg = EvalConfig(
                    backend_config=BackendConfig(
                        backend=backend_name,
                        base_url=base_url,
                        model=req_model,
                        mode=mode,
                    ),
                    generation_params=GenerationParams(
                        max_tokens=64, temperature=0.0, top_p=0.95, stop=("END",), seed=7, logprobs=2
                    ),
                    concurrency=4,
                    k=1,
                )
                summary = FastEvalEngine(cfg).run(items)
                self.assertEqual(summary.model, "Qwen2.5-7B-TLC-Base")
                self.assertEqual(summary.mode, mode)
                self.assertAlmostEqual(summary.metrics["pass_at_1"], 1.0)
                self.assertEqual(summary.telemetry["n_errors"], 0)

            self.assertGreaterEqual(srv.mode_hits["/v1/completions"], 4)
            self.assertGreaterEqual(srv.mode_hits["/v1/chat/completions"], 4)

            # Verify multi-choice n>1 and SGLang RLVR admin endpoints
            with BackendClient(
                BackendConfig(backend="sglang", base_url=base_url, model="auto", mode="completions")
            ) as client:
                hc = client.health_check()
                self.assertTrue(hc["healthy"])
                self.assertEqual(hc["models"], ["Qwen2.5-7B-TLC-Base"])
                resp = client.generate(
                    prompt="GOLD=123",
                    params=GenerationParams(max_tokens=32, temperature=0.7, n=3, seed=42),
                )
                self.assertTrue(resp.ok)
                self.assertEqual(len(resp.choices), 3)

            flush_res = sglang_flush_cache(base_url=base_url)
            self.assertTrue(flush_res["ok"])
            upd_res = sglang_update_weights_from_disk("/tmp/ckpt_step_100", base_url=base_url)
            self.assertTrue(upd_res["ok"])
            self.assertTrue(upd_res["flush_cache"]["ok"])
            self.assertEqual(srv.admin_hits["/flush_cache"], 2)
            self.assertEqual(srv.admin_hits["/update_weights_from_disk"], 1)

    def test_p1_mlx_auto_refuses_single_item_and_multi_item_lists(self) -> None:
        with run_mock_server() as (srv, base_url):
            # Even with 1 cached model in /v1/models, mlx --model auto MUST refuse
            srv.models = ["mlx-community/Unrelated-Cached-Model-4bit"]
            with BackendClient(BackendConfig(backend="mlx", base_url=base_url, model="auto")) as client:
                with self.assertRaises(BackendRequestError) as ctx:
                    client.resolve_model()
                self.assertIn("Ambiguous --model auto", str(ctx.exception))

            # Explicit --model (or default_model) succeeds cleanly on mlx
            with BackendClient(BackendConfig(backend="mlx", base_url=base_url, model="default_model")) as client:
                self.assertEqual(client.resolve_model(), "default_model")

            # Multi-item list still fails on mlx and vllm
            srv.models = ["model-a", "model-b"]
            for backend_name in ("mlx", "vllm"):
                with BackendClient(BackendConfig(backend=backend_name, base_url=base_url, model="auto")) as client:
                    with self.assertRaises(BackendRequestError):
                        client.resolve_model()

            # Single-item list still resolves deterministically on vllm / sglang
            srv.models = ["Qwen2.5-7B-Instruct"]
            with BackendClient(BackendConfig(backend="vllm", base_url=base_url, model="auto")) as client:
                self.assertEqual(client.resolve_model(), "Qwen2.5-7B-Instruct")


class TestFaultInjectionAndRetry(unittest.TestCase):
    def test_500_items_with_15pct_503_and_socket_drops_recovers_100pct(self) -> None:
        with run_mock_server() as (srv, base_url):
            srv.record_payloads = False
            # 1/6 (~16.7%) HTTP 503 + 1/10 (~10%) abrupt keep-alive socket drop -> >25% combined faults
            srv.fault_503_every = 6
            srv.fault_drop_every = 10

            items = [
                EvalItem(
                    item_id=f"item_{i:04d}",
                    prompt=f"Q{i}: GOLD={i}",
                    gold=str(i),
                    domain="math" if i % 2 == 0 else "algebra",
                )
                for i in range(500)
            ]

            cfg = EvalConfig(
                backend_config=BackendConfig(
                    backend="surogate",
                    base_url=base_url,
                    model="auto",
                    mode="completions",
                    max_retries=5,
                    retry_base_delay_s=0.005,
                    retry_max_delay_s=0.05,
                ),
                concurrency=64,
                k=1,
            )
            summary = FastEvalEngine(cfg).run(items)

            self.assertEqual(summary.executed_this_run, 500)
            self.assertEqual(summary.metrics["n_items"], 500)
            self.assertEqual(summary.telemetry["n_errors"], 0)
            self.assertAlmostEqual(summary.metrics["pass_at_1"], 1.0)
            # Verify both 503 and socket-drop faults actually occurred and were retried cleanly
            self.assertGreaterEqual(srv.injected_503, 50)
            self.assertGreaterEqual(srv.injected_drops, 30)
            self.assertGreaterEqual(
                summary.telemetry["total_retries"], srv.injected_503 + srv.injected_drops
            )


class TestResumeIdempotency(unittest.TestCase):
    def test_resume_half_dataset_plus_corrupt_tail_zero_duplicates(self) -> None:
        with run_mock_server() as (srv, base_url), tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "eval_out.jsonl"
            items = [
                EvalItem(
                    item_id=f"q_{i:03d}",
                    prompt=f"Item {i}: GOLD={i * 3}",
                    gold=str(i * 3),
                    domain="math" if i < 50 else "logic",
                )
                for i in range(100)
            ]
            # Make item 10 wrong deterministically so final accuracy is 0.99 (non-trivial check)
            srv.answer_fn = lambda p, _pl: "\\boxed{999999}" if "Item 10:" in p else _default_mock_answer(p)

            base_backend = BackendConfig(
                backend="surogate", base_url=base_url, model="surogate", mode="completions"
            )

            # Run 1: first half (50 items)
            s1 = FastEvalEngine(
                EvalConfig(backend_config=base_backend, concurrency=16, k=1, resume=False)
            ).run(items[:50], output_path=out_path)
            self.assertEqual(s1.executed_this_run, 50)
            self.assertEqual(s1.resumed_existing, 0)

            # Simulate crash leaving a truncated trailing line in JSONL
            with out_path.open("ab") as f:
                f.write(b'{"item_id":"q_050","sample_idx":0,"truncated')

            # Run 2: full dataset with --resume -> must execute only remaining 50 items
            s2 = FastEvalEngine(
                EvalConfig(backend_config=base_backend, concurrency=16, k=1, resume=True)
            ).run(items, output_path=out_path)
            self.assertEqual(s2.resumed_existing, 50)
            self.assertEqual(s2.executed_this_run, 50)
            self.assertEqual(s2.metrics["n_items"], 100)
            self.assertAlmostEqual(s2.metrics["pass_at_1"], 0.99)

            # Verify zero duplicate (item_id, sample_idx) lines in JSONL on disk
            raw_lines = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(raw_lines), 100)
            keys = [(r["item_id"], r["sample_idx"]) for r in raw_lines]
            self.assertEqual(len(set(keys)), 100)

            # Run 3: resume again -> 0 executed, identical results
            s3 = FastEvalEngine(
                EvalConfig(backend_config=base_backend, concurrency=16, k=1, resume=True)
            ).run(items, output_path=out_path)
            self.assertEqual(s3.resumed_existing, 100)
            self.assertEqual(s3.executed_this_run, 0)
            self.assertAlmostEqual(s3.metrics["pass_at_1"], 0.99)

    def test_resume_pass_at_k_multi_sample_and_error_retry(self) -> None:
        with run_mock_server() as (_srv, base_url), tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "passk.jsonl"
            items = [
                EvalItem(item_id=f"pk_{i}", prompt=f"GOLD={i}", gold=str(i), domain="math")
                for i in range(10)
            ]
            # Seed 2 ok samples + 1 failed sample (which must be retried on resume)
            seeded = [
                {"item_id": "pk_0", "sample_idx": 0, "domain": "math", "correct": True, "ok": True},
                {"item_id": "pk_0", "sample_idx": 1, "domain": "math", "correct": False, "ok": True},
                {"item_id": "pk_0", "sample_idx": 2, "domain": "math", "correct": False, "ok": False, "error": "timeout"},
            ]
            out_path.write_text("\n".join(json.dumps(r) for r in seeded) + "\n", encoding="utf-8")

            cfg = EvalConfig(
                backend_config=BackendConfig(
                    backend="surogate", base_url=base_url, model="surogate", mode="completions"
                ),
                generation_params=GenerationParams(max_tokens=32, temperature=0.7, seed=100),
                concurrency=8,
                k=4,
                pass_ks=(1, 2, 4),
                resume=True,
            )
            summary = FastEvalEngine(cfg).run(items, output_path=out_path)
            self.assertEqual(summary.resumed_existing, 2)
            self.assertEqual(summary.executed_this_run, 38)
            self.assertEqual(summary.metrics["n_items"], 10)
            self.assertEqual(summary.metrics["n_samples"], 40)
            self.assertEqual(summary.metrics["n_errors"], 0)
            self.assertAlmostEqual(summary.metrics["pass_at_k"]["4"], 1.0)
            lines = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), 40)
            self.assertEqual(len({(r["item_id"], r["sample_idx"]) for r in lines}), 40)

    def test_p2_resume_rejects_model_mismatch(self) -> None:
        with run_mock_server() as (srv, base_url), tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "model_a.jsonl"
            items = [
                EvalItem(item_id=f"mm_{i}", prompt=f"GOLD={i}", gold=str(i), domain="math")
                for i in range(6)
            ]
            # Run 1 with model-A on first 3 items
            cfg_a = EvalConfig(
                backend_config=BackendConfig(
                    backend="vllm", base_url=base_url, model="model-A", mode="completions"
                ),
                concurrency=4,
                k=1,
                resume=False,
            )
            s1 = FastEvalEngine(cfg_a).run(items[:3], output_path=out_path)
            self.assertEqual(s1.executed_this_run, 3)
            before_bytes = out_path.read_bytes()

            # Run 2: resume same file with model-B -> MUST raise ValueError without mutating file
            cfg_b = EvalConfig(
                backend_config=BackendConfig(
                    backend="vllm", base_url=base_url, model="model-B", mode="completions"
                ),
                concurrency=4,
                k=1,
                resume=True,
            )
            with self.assertRaises(ValueError) as ctx:
                FastEvalEngine(cfg_b).run(items, output_path=out_path)
            self.assertIn("Resume model mismatch", str(ctx.exception))
            self.assertIn("model-A", str(ctx.exception))
            self.assertIn("model-B", str(ctx.exception))
            self.assertEqual(out_path.read_bytes(), before_bytes)

            # Even when all items are already present, resuming with wrong model MUST fail
            with self.assertRaises(ValueError):
                FastEvalEngine(cfg_b).run(items[:3], output_path=out_path)

            # Resuming with matching model-A succeeds cleanly
            cfg_a_resume = EvalConfig(
                backend_config=BackendConfig(
                    backend="vllm", base_url=base_url, model="model-A", mode="completions"
                ),
                concurrency=4,
                k=1,
                resume=True,
            )
            s2 = FastEvalEngine(cfg_a_resume).run(items, output_path=out_path)
            self.assertEqual(s2.resumed_existing, 3)
            self.assertEqual(s2.executed_this_run, 3)
            self.assertEqual(s2.model, "model-A")


class TestConcurrencyThroughputProof(unittest.TestCase):
    def test_n500_concurrency64_client_overhead_ceiling(self) -> None:
        with run_mock_server() as (srv, base_url), tempfile.TemporaryDirectory() as td:
            srv.record_payloads = False
            srv.prompt_tokens = 32
            srv.completion_tokens = 64

            items = [
                EvalItem(
                    item_id=f"bench_{i:04d}",
                    prompt=f"Bench {i}: GOLD={i}",
                    gold=str(i),
                    domain="bench",
                )
                for i in range(500)
            ]
            out_path = Path(td) / "throughput.jsonl"

            cfg = EvalConfig(
                backend_config=BackendConfig(
                    backend="surogate",
                    base_url=base_url,
                    model="surogate",
                    mode="completions",
                ),
                concurrency=64,
                k=1,
            )
            summary = FastEvalEngine(cfg).run(items, output_path=out_path)
            tel = summary.telemetry

            # Print measured ceiling for diagnostic reporting
            print(
                f"\n[THROUGHPUT_PROOF] N=500 conc=64: "
                f"req/s={tel['req_per_s']:.1f}, "
                f"output_tok/s={tel['output_tok_per_s']:.1f}, "
                f"wall={tel['wall_time_s']:.4f}s, "
                f"p50={tel['latency_p50_ms']:.2f}ms, p99={tel['latency_p99_ms']:.2f}ms, "
                f"tcp_conns={srv.total_connections}/500"
            )

            self.assertEqual(summary.executed_this_run, 500)
            self.assertEqual(tel["n_errors"], 0)
            self.assertAlmostEqual(summary.metrics["pass_at_1"], 1.0)
            # Keep-alive pooling: far fewer TCP connections than total HTTP requests
            self.assertLessEqual(srv.total_connections, 128)
            # Wall-clock throughput floor (>= 500 req/s, >= 25,000 mock output tok/s): opt-in with
            # THOR_FAST_EVAL_THROUGHPUT_FLOOR=1. It measures the host, not the code, and fails on a
            # loaded machine; the numbers above are printed either way.
            if os.environ.get("THOR_FAST_EVAL_THROUGHPUT_FLOOR") == "1":
                self.assertGreaterEqual(tel["req_per_s"], 500.0)
                self.assertGreaterEqual(tel["output_tok_per_s"], 25_000.0)


class TestVerifiersAndStatistics(unittest.TestCase):
    def test_verifiers_math_mc_exact_and_redos_safety(self) -> None:
        # Boxed math & fractions & formatting
        self.assertTrue(verify_prediction("Therefore \\boxed{\\frac{3}{4}}.", "0.75", verifier="boxed_math").correct)
        self.assertTrue(verify_prediction("Work...\n#### 1,234", "1234", verifier="boxed_math").correct)
        self.assertTrue(verify_prediction("Final Answer: 1 1/2", "3/2", verifier="exact_numeric").correct)
        self.assertTrue(verify_prediction("Answer: -2.50", "-5/2", verifier="exact_numeric").correct)
        self.assertTrue(verify_prediction("result=42", "result=42", verifier="auto").correct)
        self.assertFalse(verify_prediction("Therefore \\boxed{99}.", "42", verifier="boxed_math").correct)

        # Multiple choice
        self.assertTrue(verify_prediction("The correct option is (C).", "C", verifier="multiple_choice").correct)
        self.assertTrue(verify_prediction("\\boxed{B}", "B", verifier="auto").correct)
        self.assertFalse(verify_prediction("Answer: A", "D", verifier="multiple_choice").correct)

        # Exact string & THOR list format
        self.assertTrue(verify_prediction("  hello   world  ", "hello world", verifier="exact_str").correct)
        self.assertTrue(verify_prediction("Result is [3, 7]", "[3, 7]", verifier="exact_str").correct)

        # Linear-time safety on huge pathological string (no regex backtracking hang)
        huge = ("\\boxed{" * 2000) + "junk " * 10000 + "\\boxed{42}"
        res = verify_prediction(huge, "42", verifier="boxed_math")
        self.assertTrue(res.correct)

    def test_p1_trailing_the_answer_is_does_not_overwrite_explicit_answer(self) -> None:
        # Explicit Answer: 42 followed by trailing prose mentioning "the answer is ..."
        cases = [
            "Work: 6 * 7 = 42.\nAnswer: 42\nNote that the answer is positive and unique.",
            "Answer: 42\nRecall that the answer is 2 digits long.",
            "Final Answer: 42\nDouble-checking, the answer is easy to verify.",
            "Answer: 42\nThe answer confirms our previous step.",
            "The answer is 42.\nNote that the answer is clearly positive.",
            "Intermediate result: 30.\nAdding 12, the answer is 42.",
            "Answer: 30.\nWait, I misadded; the final answer is 42.",
        ]
        for text in cases:
            with self.subTest(text=text):
                res = verify_prediction(text, "42", verifier="boxed_math")
                self.assertTrue(res.correct, f"Failed on {text!r}: got {res}")
                self.assertEqual(res.extracted, "42")

    def test_p2_mcq_lowercase_option_letters_and_article_guard(self) -> None:
        # Lowercase option letters MUST be extracted and normalized to uppercase
        lower_cases = [
            ("The answer is b.", "B"),
            ("The answer is a.", "A"),
            ("The answer is (a).", "A"),
            ("The answer is (c) because x > 0.", "C"),
            ("The answer is c", "C"),
            ("The answer is d because it satisfies all constraints.", "D"),
            ("Final answer: b", "B"),
            ("Final answer: a", "A"),
            ("Option d.", "D"),
            ("Reasoning complete.\nb. 42", "B"),
            ("The answer is a very simple one. Therefore the answer is a.", "A"),
            ("The answer is a positive integer, namely option b.", "B"),
        ]
        for text, expected in lower_cases:
            with self.subTest(text=text, expected=expected):
                res = verify_prediction(text, expected, verifier="multiple_choice")
                self.assertTrue(res.correct, f"Failed on {text!r}: got {res}")
                self.assertEqual(res.extracted, expected)

        # Bare English article "a" before prose words MUST NOT hijack extraction
        r_art = verify_prediction(
            "The answer is a bit subtle, but (C) is right.\nC", "C", verifier="multiple_choice"
        )
        self.assertTrue(r_art.correct, f"Article 'a' hijacked MC: {r_art}")
        self.assertEqual(r_art.extracted, "C")

    def test_unbiased_pass_at_k_analytical(self) -> None:
        self.assertAlmostEqual(pass_at_k(10, 0, 1), 0.0, places=12)
        self.assertAlmostEqual(pass_at_k(10, 3, 1), 0.3, places=12)
        # 1 - comb(7, 2) / comb(10, 2) = 1 - 21/45 = 24/45 = 8/15
        self.assertAlmostEqual(pass_at_k(10, 3, 2), 1.0 - math.comb(7, 2) / math.comb(10, 2), places=12)
        # 1 - comb(7, 5) / comb(10, 5) = 1 - 21/252 = 11/12
        self.assertAlmostEqual(pass_at_k(10, 3, 5), 11.0 / 12.0, places=12)
        # n - c < k => guaranteed 1.0
        self.assertAlmostEqual(pass_at_k(10, 3, 8), 1.0, places=12)

        # Aggregate check with k=4 across 2 items: item1 has 2/4 correct, item2 has 0/4 correct
        recs = [
            {"item_id": "a", "sample_idx": 0, "domain": "d1", "correct": True, "ok": True},
            {"item_id": "a", "sample_idx": 1, "domain": "d1", "correct": False, "ok": True},
            {"item_id": "a", "sample_idx": 2, "domain": "d1", "correct": True, "ok": True},
            {"item_id": "a", "sample_idx": 3, "domain": "d1", "correct": False, "ok": True},
            {"item_id": "b", "sample_idx": 0, "domain": "d2", "correct": False, "ok": True},
            {"item_id": "b", "sample_idx": 1, "domain": "d2", "correct": False, "ok": True},
            {"item_id": "b", "sample_idx": 2, "domain": "d2", "correct": False, "ok": True},
            {"item_id": "b", "sample_idx": 3, "domain": "d2", "correct": False, "ok": True},
        ]
        agg = aggregate_results(recs, ks=(1, 2, 4))
        # Item a: pass@1=0.5, pass@2=1 - 1/6 = 5/6, pass@4=1.0; Item b: all 0
        self.assertAlmostEqual(agg["pass_at_k"]["1"], 0.25, places=6)
        self.assertAlmostEqual(agg["pass_at_k"]["2"], (5.0 / 6.0) / 2.0, places=6)
        self.assertAlmostEqual(agg["pass_at_k"]["4"], 0.5, places=6)
        self.assertIn("d1", agg["by_domain"])
        self.assertIn("d2", agg["by_domain"])

    def test_wilson_ci_analytical(self) -> None:
        z = WILSON_Z_95
        z2 = z * z
        for s, n in ((0, 10), (10, 10), (50, 100), (80, 100)):
            p = s / n
            denom = 1.0 + z2 / n
            center = (p + z2 / (2.0 * n)) / denom
            half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
            expected_lo = max(0.0, center - half)
            expected_hi = min(1.0, center + half)
            lo, hi = wilson_ci(s, n)
            self.assertAlmostEqual(lo, expected_lo, places=12)
            self.assertAlmostEqual(hi, expected_hi, places=12)
        self.assertEqual(wilson_ci(0, 0), (0.0, 0.0))

    def test_exact_mcnemar_and_compare_runs_analytical(self) -> None:
        self.assertEqual(exact_mcnemar(0, 0), 1.0)
        self.assertEqual(exact_mcnemar(5, 5), 1.0)
        self.assertAlmostEqual(exact_mcnemar(0, 10), 2.0 / 1024.0, places=12)
        self.assertAlmostEqual(exact_mcnemar(1, 9), 22.0 / 1024.0, places=12)
        self.assertAlmostEqual(exact_mcnemar(2, 8), 112.0 / 1024.0, places=12)
        self.assertAlmostEqual(exact_mcnemar(9, 1), exact_mcnemar(1, 9), places=12)

        # End-to-end compare_runs on two JSONL files
        with tempfile.TemporaryDirectory() as td:
            pa = Path(td) / "baseline.jsonl"
            pb = Path(td) / "tlc_folded.jsonl"
            # 20 paired items: n11=8, n10=1, n01=9, n00=2 -> acc_a=9/20=45%, acc_b=17/20=85%, delta=+40pp
            rows_a, rows_b = [], []
            for i in range(20):
                ca = i < 9  # 0..8 True
                cb = (i < 8) or (9 <= i < 18)  # 0..7, 9..17 True => n11=8, n10=1 (idx 8), n01=9 (9..17), n00=2 (18..19)
                dom = "math" if i < 10 else "mc"
                rows_a.append({"item_id": f"id_{i}", "sample_idx": 0, "domain": dom, "correct": ca})
                rows_b.append({"item_id": f"id_{i}", "sample_idx": 0, "domain": dom, "correct": cb})
            pa.write_text("\n".join(json.dumps(r) for r in rows_a) + "\n", encoding="utf-8")
            pb.write_text("\n".join(json.dumps(r) for r in rows_b) + "\n", encoding="utf-8")

            cmp = compare_runs(pa, pb)
            self.assertEqual(cmp["n_paired"], 20)
            self.assertEqual(cmp["n11"], 8)
            self.assertEqual(cmp["n10"], 1)
            self.assertEqual(cmp["n01"], 9)
            self.assertEqual(cmp["n00"], 2)
            self.assertAlmostEqual(cmp["delta_pp"], 40.0, places=4)
            self.assertAlmostEqual(cmp["p_value"], 22.0 / 1024.0, places=12)
            self.assertTrue(cmp["significant_05"])
            self.assertIn("math", cmp["by_domain"])
            self.assertIn("mc", cmp["by_domain"])


class TestCLIEndToEnd(unittest.TestCase):
    def test_cli_eval_compare_and_bench(self) -> None:
        with run_mock_server() as (srv, base_url), tempfile.TemporaryDirectory() as td:
            ds_path = Path(td) / "dataset.jsonl"
            out_a = Path(td) / "run_a.jsonl"
            out_b = Path(td) / "run_b.jsonl"
            summary_json = Path(td) / "summary.json"

            ds_rows = [
                {"id": f"ex_{i}", "question": f"Compute GOLD={i}", "final_answer": str(i), "category": "math"}
                for i in range(16)
            ]
            ds_path.write_text("\n".join(json.dumps(r) for r in ds_rows) + "\n", encoding="utf-8")
            self.assertEqual(len(load_dataset(ds_path)), 16)

            # 1) CLI eval (run A with 50% accuracy)
            srv.answer_fn = lambda p, _pl: _default_mock_answer(p) if any(f"GOLD={i}" in p for i in range(8)) else "\\boxed{-1}"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    [
                        "eval",
                        "--backend",
                        "surogate",
                        "--base-url",
                        base_url,
                        "--model",
                        "auto",
                        "--mode",
                        "completions",
                        "--dataset",
                        str(ds_path),
                        "--output",
                        str(out_a),
                        "--summary-json",
                        str(summary_json),
                        "--concurrency",
                        "8",
                        "--k",
                        "1",
                        "--verifier",
                        "auto",
                        "--json",
                        "--quiet",
                    ]
                )
            self.assertEqual(rc, 0)
            res_a = json.loads(buf.getvalue())
            self.assertEqual(res_a["metrics"]["n_items"], 16)
            self.assertTrue(summary_json.exists())

            # 2) CLI eval (run B with 100% accuracy)
            srv.answer_fn = None
            buf_b = io.StringIO()
            with contextlib.redirect_stdout(buf_b):
                rc_b = cli_main(
                    [
                        "eval",
                        "--backend",
                        "sglang",
                        "--base-url",
                        base_url,
                        "--model",
                        "auto",
                        "--mode",
                        "chat",
                        "--dataset",
                        str(ds_path),
                        "--output",
                        str(out_b),
                        "--concurrency",
                        "8",
                        "--resume",
                        "--json",
                        "--quiet",
                    ]
                )
            self.assertEqual(rc_b, 0)
            res_b = json.loads(buf_b.getvalue())
            self.assertAlmostEqual(res_b["metrics"]["pass_at_1"], 1.0)

            # 3) CLI compare
            buf_c = io.StringIO()
            with contextlib.redirect_stdout(buf_c):
                rc_c = cli_main(["compare", str(out_a), str(out_b), "--json"])
            self.assertEqual(rc_c, 0)
            cmp = json.loads(buf_c.getvalue())
            self.assertEqual(cmp["n_paired"], 16)
            self.assertGreater(cmp["delta_pp"], 0.0)

            # 4) CLI bench
            buf_bench = io.StringIO()
            with contextlib.redirect_stdout(buf_bench):
                rc_bench = cli_main(
                    [
                        "bench",
                        "--backend",
                        "surogate",
                        "--base-url",
                        base_url,
                        "--model",
                        "surogate",
                        "--concurrencies",
                        "1,8",
                        "--total-duration",
                        "0.3",
                        "--json",
                    ]
                )
            self.assertEqual(rc_bench, 0)
            bench_res = json.loads(buf_bench.getvalue())
            self.assertEqual(len(bench_res["levels"]), 2)
            self.assertGreater(bench_res["levels"][1]["req_per_s"], 0.0)

            # 5) Human-readable report formatting (eval, compare, bench)
            buf_txt = io.StringIO()
            with contextlib.redirect_stdout(buf_txt):
                self.assertEqual(cli_main(["compare", str(out_a), str(out_b)]), 0)
                self.assertEqual(
                    cli_main(
                        [
                            "bench",
                            "--backend",
                            "surogate",
                            "--base-url",
                            base_url,
                            "--model",
                            "surogate",
                            "--concurrencies",
                            "4",
                            "--total-duration",
                            "0.1",
                        ]
                    ),
                    0,
                )
            txt = buf_txt.getvalue()
            self.assertIn("THOR Paired McNemar Comparison", txt)
            self.assertIn("THOR Live Throughput Sweep", txt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
