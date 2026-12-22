# -*- coding: utf-8 -*-
"""
V4 regression tests: order of the actor -> vLLM hand-over.

The real FSDPVLLMShardingManager.__enter__ (fsdp_vllm.py, extracted with ast and run
against stand-ins) and colocate_order.sync_then_offload_then_kv:

- switch off (offload_actor_before_kv_cache is None): wake_up() then
  update_params, no offload inside (stock order);
- switch on and wake_up(tags) available: wake_up(['weights']) -> update_params ->
  offload -> wake_up(['kv_cache']), and the state_dict is released before the
  offload runs;
- switch on but wake_up without tags: stock order.
If vLLM is installed, its LLM.wake_up must accept `tags`. That check runs in a
separate interpreter: this process has the harness stand-in for `transformers`, and
`import vllm` needs the real one (vllm/config.py imports PretrainedConfig).
"""
import ast
import gc
import os
import subprocess
import sys
import textwrap
import unittest
import weakref

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _harness as H  # noqa: E402

REL = ("verl", "workers", "sharding_manager", "fsdp_vllm.py")


class Params(dict):
    """state_dict stand-in that can be weak-referenced."""


class Engine:

    def __init__(self, log, tags=True):
        self.log = log
        if not tags:
            self.wake_up = self._wake_up_no_tags

    def wake_up(self, tags=None):
        self.log.append(("wake_up", tuple(tags) if tags else None))

    def _wake_up_no_tags(self):
        self.log.append(("wake_up", None))


def _load_enter():
    with open(H.repo_path(*REL), encoding="utf-8") as f:
        src = f.read()
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FSDPVLLMShardingManager")
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__enter__")
    code = textwrap.dedent(" " * node.col_offset + ast.get_source_segment(src, node))
    order = H.load("verl.workers.sharding_manager.colocate_order")

    class _Cuda:

        @staticmethod
        def empty_cache():
            pass

    class _Torch:
        cuda = _Cuda

    ns = {
        "torch": _Torch,
        "log_gpu_memory_usage": lambda *a, **k: None,
        "logger": None,
        "vllm_version": None,
        "wake_up_accepts_tags": order.wake_up_accepts_tags,
        "sync_then_offload_then_kv": order.sync_then_offload_then_kv,
    }
    exec(code, ns)
    return ns["__enter__"]


class Manager:

    def __init__(self, log, tags=True, hook=False):
        self.log = log
        self.inference_engine = Engine(log, tags)
        self.full_params = False
        self.device_mesh = None
        self.params_ref = None
        self.offload_actor_before_kv_cache = self._offload if hook else None
        outer = self

        class Module:

            def state_dict(self):
                p = Params(w=1)
                outer.params_ref = weakref.ref(p)
                return p

        self.module = Module()

    def update_params(self, params, peft_config=None):
        self.log.append(("update_params", sorted(params)))

    def _offload(self):
        gc.collect()
        self.log.append(("offload", self.params_ref() is None))


class TestColocateOrder(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.enter = staticmethod(_load_enter())

    def test_switch_off_is_stock_order(self):
        log = []
        self.enter(Manager(log, tags=True, hook=False))
        self.assertEqual(log, [("wake_up", None), ("update_params", ["w"])])

    def test_switch_on_offloads_between_weights_and_kv(self):
        log = []
        self.enter(Manager(log, tags=True, hook=True))
        self.assertEqual(log, [("wake_up", ("weights",)), ("update_params", ["w"]), ("offload", True),
                               ("wake_up", ("kv_cache",))])

    def test_switch_on_without_tag_support_is_stock_order(self):
        log = []
        self.enter(Manager(log, tags=False, hook=True))
        self.assertEqual(log, [("wake_up", None), ("update_params", ["w"])])

    def test_worker_wires_the_switch(self):
        with open(H.repo_path("verl", "workers", "fsdp_workers.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertIn("self.config.rollout.get('offload_actor_before_kv_cache', False)", src)
        self.assertIn("rollout_sharding_manager.offload_actor_before_kv_cache = self._offload_actor_for_rollout",
                      src)

    @unittest.skipUnless(H.has_module("vllm"), "vLLM not installed here; runs on the training machine")
    def test_installed_vllm_wake_up_takes_tags(self):
        code = ("import inspect\n"
                "from vllm import LLM\n"
                "print('WAKE_UP_TAGS=%s' % ('tags' in inspect.signature(LLM.wake_up).parameters))\n")
        r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=900,
                           cwd=H.REPO_ROOT)
        if r.returncode != 0:
            self.fail("IMPORT FAILED (says nothing about wake_up tags): `from vllm import LLM` failed in a clean "
                      "interpreter:\n" + r.stderr[-2000:])
        line = [ln for ln in r.stdout.splitlines() if ln.startswith("WAKE_UP_TAGS=")]
        self.assertEqual(line, ["WAKE_UP_TAGS=True"],
                         "NO TAGS: LLM.wake_up of the installed vLLM takes no `tags`; offload_actor_before_kv_cache "
                         "falls back to the stock order. stdout:\n" + r.stdout[-2000:])


if __name__ == "__main__":
    unittest.main()
