# -*- coding: utf-8 -*-
"""
V2 regression tests on the real vllm_rollout_spmd.py (methods extracted with ast,
run against stand-ins; no vLLM, no network).

1. The enforce_eager / free_cache_engine assert only applies to the vLLM versions
   for which generate_sequences reads free_cache_engine (0.3.1 ... 0.6.3). With
   sleep-mode vLLM (vllm_version None, e.g. 0.8.5), enforce_eager=False runs even
   with free_cache_engine=True.
2. Sandbox client: max_workers, the HTTP timeout and run/compile_timeout come from
   rollout.sandbox_max_workers / sandbox_request_timeout / sandbox_run_timeout,
   with the old values (8, 20, 30) when unset. With a mock sandbox of fixed delay,
   at most max_workers requests are in flight, and the results keep input order.
"""
import ast
import os
import sys
import textwrap
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _harness as H  # noqa: E402

REL = ("verl", "workers", "rollout", "vllm_rollout", "vllm_rollout_spmd.py")


def _src():
    with open(H.repo_path(*REL), encoding="utf-8") as f:
        return f.read()


def _method(name):
    src = _src()
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "vLLMRollout")
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    return textwrap.dedent(" " * node.col_offset + ast.get_source_segment(src, node))


def _assert_segment():
    lines = _src().splitlines()
    start = next(i for i, l in enumerate(lines) if "self.config = config" in l)
    end = next(i for i in range(start, len(lines)) if "disable CUDA graph (enforce_eager = False)" in lines[i])
    return textwrap.dedent("\n".join(lines[start:end + 1]))


class TestEagerAssertUntied(unittest.TestCase):

    def _run(self, vllm_version, enforce_eager, free_cache_engine):
        cfg = H.Cfg(enforce_eager=enforce_eager, free_cache_engine=free_cache_engine)
        ns = {"vllm_version": vllm_version, "config": cfg, "self": H.Cfg()}
        exec(_assert_segment(), ns)

    def test_sleep_mode_vllm_allows_cuda_graphs(self):
        self._run(None, False, True)  # before the change: AssertionError
        self._run(None, False, False)
        self._run(None, True, True)

    def test_legacy_vllm_keeps_the_assert(self):
        for v in ("0.3.1", "0.4.2", "0.5.4", "0.6.3"):
            with self.assertRaises(AssertionError):
                self._run(v, False, True)
            self._run(v, False, False)
            self._run(v, True, True)


class _Resp:

    def __init__(self, payload):
        self._p = payload

    def json(self):
        return self._p


class FakeRequests:
    """requests.post stand-in: fixed delay, counts the requests in flight."""

    def __init__(self, delay):
        self.delay = delay
        self.lock = threading.Lock()
        self.inflight = 0
        self.max_inflight = 0
        self.timeouts = []
        self.payloads = []

    def post(self, url, json=None, timeout=None):
        with self.lock:
            self.inflight += 1
            self.max_inflight = max(self.max_inflight, self.inflight)
            self.timeouts.append(timeout)
            self.payloads.append(json)
        time.sleep(self.delay)
        with self.lock:
            self.inflight -= 1
        code = json["code"]
        return _Resp({"run_result": {"return_code": 0, "stdout": "out:" + code, "stderr": ""}})


class TestSandboxConfig(unittest.TestCase):

    def _rollout(self, fake, **cfg):
        from concurrent.futures import ThreadPoolExecutor, as_completed
        ns = {"requests": fake, "ThreadPoolExecutor": ThreadPoolExecutor, "as_completed": as_completed}
        body = _method("send_request") + "\n\n" + _method("code_interpreter_batch_call")
        body = "\n".join("    " + l for l in body.splitlines())
        exec("class R:\n" + body, ns)
        r = ns["R"]()
        r.config = H.Cfg(sandbox_url="http://sandbox.invalid/run_code", **cfg)
        return r

    def test_defaults_are_the_old_hard_coded_values(self):
        fake = FakeRequests(0.0)
        r = self._rollout(fake)
        r.code_interpreter_batch_call(["a", "b"])
        self.assertEqual(set(fake.timeouts), {20})
        self.assertEqual({(p["run_timeout"], p["compile_timeout"]) for p in fake.payloads}, {(30, 30)})

    def test_configured_values_are_used(self):
        fake = FakeRequests(0.0)
        r = self._rollout(fake, sandbox_request_timeout=45, sandbox_run_timeout=40, sandbox_max_workers=3)
        r.code_interpreter_batch_call(["a", "b"])
        self.assertEqual(set(fake.timeouts), {45})
        self.assertEqual({(p["run_timeout"], p["compile_timeout"]) for p in fake.payloads}, {(40, 40)})
        # an explicit timeout argument still wins, as before
        fake2 = FakeRequests(0.0)
        self._rollout(fake2, sandbox_run_timeout=40).code_interpreter_batch_call(["a"], timeout=12)
        self.assertEqual(fake2.payloads[0]["run_timeout"], 12)

    def test_concurrency_bound_and_order(self):
        codes = [f"print({i})" for i in range(128)]
        expect = [("out:" + c, "Done") for c in codes]
        timings = {}
        for workers in (None, 32):
            fake = FakeRequests(0.01)
            cfg = {} if workers is None else {"sandbox_max_workers": workers}
            r = self._rollout(fake, **cfg)
            t = time.perf_counter()
            res = r.code_interpreter_batch_call(codes)
            timings[workers or 8] = time.perf_counter() - t
            self.assertEqual(res, expect)
            self.assertLessEqual(fake.max_inflight, workers or 8)
            if workers:
                self.assertGreater(fake.max_inflight, 8)
        print(f"\n[mock sandbox, 128 calls x 10 ms] wall s: max_workers=8 {timings[8]:.3f}, "
              f"max_workers=32 {timings[32]:.3f}")


if __name__ == "__main__":
    unittest.main()
