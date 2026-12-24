# -*- coding: utf-8 -*-
"""
Effective defaults of the new switches, read from where training reads them.

- verl/trainer/config/ppo_trainer.yaml: every new key keeps today's behaviour
  (fused_logprob off, entropy switch off, reuse_first_reward off,
  offload_actor_before_kv_cache off, enforce_eager True, sandbox 8 / 20 / 30).
- DataParallelPPOActor built from the yaml's actor section runs the stock path.
- The reuse_first_reward kwarg in ray_trainer.py, evaluated on a trainer config
  without the key, on the yaml's trainer section and with the key set.
- ActorRolloutRefWorker._offload_actor_for_rollout (extracted from
  fsdp_workers.py with ast) calls the offload functions the flags ask for.

The yaml is read with PyYAML when it is installed, otherwise with the small
block-mapping reader below (the file uses only block mappings and scalars).
"""
import ast
import os
import re
import sys
import textwrap
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _harness as H  # noqa: E402

YAML = H.repo_path("verl", "trainer", "config", "ppo_trainer.yaml")


def _scalar(v):
    v = v.strip()
    if v in ("True", "true"):
        return True
    if v in ("False", "false"):
        return False
    if v in ("null", "~", ""):
        return None
    if re.fullmatch(r"-?\d+", v):
        return int(v)
    try:
        return float(v)
    except ValueError:
        return v.strip("'\"")


def read_yaml(path):
    try:
        import yaml
    except ImportError:
        yaml = None
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if yaml is not None:
        return yaml.safe_load(text)
    root, stack = {}, [(-1, None)]
    nodes = {None: root}
    for raw in text.splitlines():
        line = raw.split(" #")[0].rstrip() if not raw.lstrip().startswith("#") else ""
        if not line.strip() or line.lstrip().startswith("- "):
            continue
        m = re.match(r"^(\s*)([A-Za-z_][\w]*):(.*)$", line)
        if not m:
            continue
        ind, key, val = len(m.group(1)), m.group(2), m.group(3)
        while stack[-1][0] >= ind:
            stack.pop()
        parent = nodes[stack[-1][1]] if stack[-1][1] is not None else root
        path = (stack[-1][1] or ()) + (key,)
        if val.strip() == "":
            parent[key] = {}
            nodes[path] = parent[key]
            stack.append((ind, path))
        else:
            parent[key] = _scalar(val)
    return root


def to_cfg(d):
    if isinstance(d, dict):
        return H.Cfg({k: to_cfg(v) for k, v in d.items()})
    return d


class TestYamlDefaults(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.y = read_yaml(YAML)

    def test_new_keys_keep_todays_behaviour(self):
        a = self.y["actor_rollout_ref"]["actor"]
        r = self.y["actor_rollout_ref"]["rollout"]
        t = self.y["trainer"]
        self.assertIs(a["fused_logprob"]["enable"], False)
        self.assertIs(a["entropy_no_grad_if_coeff_zero"], False)
        self.assertIs(t["reuse_first_reward"], False)
        self.assertIs(r["offload_actor_before_kv_cache"], False)
        self.assertIs(r["enforce_eager"], True)
        self.assertEqual((r["sandbox_max_workers"], r["sandbox_request_timeout"], r["sandbox_run_timeout"]),
                         (8, 20, 30))

    def test_fused_sub_defaults(self):
        f = self.y["actor_rollout_ref"]["actor"]["fused_logprob"]
        self.assertEqual(f["chunk_size"], 1024)
        self.assertIn(f["dw_accum_dtype"], (None, "auto"))  # FP32 dW buffer for a BF16 head

    def test_ref_fused_key_exists_and_is_off(self):
        # the ref worker reads ref.fused_logprob; the key must exist so that it can be set without '+'
        f = self.y["actor_rollout_ref"]["ref"]["fused_logprob"]
        self.assertEqual((f["enable"], f["chunk_size"]), (False, 1024))
        self.assertIn(f["dw_accum_dtype"], (None, "auto"))


@unittest.skipUnless(H.has_module("torch"), "needs torch (CPU)")
class TestActorFromYaml(unittest.TestCase):

    def test_actor_built_from_yaml_runs_stock_path(self):
        import torch
        mod = H.dp_actor()
        cfg = to_cfg(read_yaml(YAML)["actor_rollout_ref"]["actor"])
        actor = mod.DataParallelPPOActor(cfg, H.tiny_lm(), actor_optimizer=None)
        self.assertIsNone(actor.fused_logprob)
        self.assertIs(actor.entropy_no_grad_if_coeff_zero, False)
        # the fused sub-keys, if switched on, give an FP32 dW buffer for BF16 heads
        cfg.fused_logprob.enable = True
        actor = mod.DataParallelPPOActor(cfg, H.tiny_lm(), actor_optimizer=None)
        spec = actor._fused_spec(torch.zeros(2, dtype=torch.long), torch.ones(2, dtype=torch.bool), 1.0, False, True)
        cl = H.load("verl.utils.chunked_logprob")
        self.assertIs(cl._dw_dtype(spec.accum_dtype, torch.bfloat16), torch.float32)
        cfg.fused_logprob.dw_accum_dtype = "weight"
        actor = mod.DataParallelPPOActor(cfg, H.tiny_lm(), actor_optimizer=None)
        spec = actor._fused_spec(torch.zeros(2, dtype=torch.long), torch.ones(2, dtype=torch.bool), 1.0, False, True)
        self.assertIs(cl._dw_dtype(spec.accum_dtype, torch.bfloat16), torch.bfloat16)


class TestTrainerKwarg(unittest.TestCase):

    def test_reuse_first_reward_kwarg_evaluates_to_the_config(self):
        import types
        with open(H.repo_path("verl", "trainer", "ppo", "ray_trainer.py"), encoding="utf-8") as f:
            tree = ast.parse(f.read())
        calls = [n for n in ast.walk(tree)
                 if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "final_token_level_scores"]
        self.assertEqual(len(calls), 1)
        expr = next(k.value for k in calls[0].keywords if k.arg == "reuse_first_reward")
        code = compile(ast.Expression(expr), "<kwarg>", "eval")

        def value(trainer_cfg):
            return eval(code, {}, {"self": types.SimpleNamespace(config=H.Cfg(trainer=trainer_cfg))})

        self.assertIs(value(H.Cfg()), False)
        self.assertIs(value(to_cfg(read_yaml(YAML)["trainer"])), False)
        self.assertIs(value(H.Cfg(reuse_first_reward=True)), True)


class TestWorkerOffloadHook(unittest.TestCase):

    def _hook(self, log):
        path = H.repo_path("verl", "workers", "fsdp_workers.py")
        with open(path, encoding="utf-8") as f:
            src = f.read()
        cls = next(n for n in ast.parse(src).body
                   if isinstance(n, ast.ClassDef) and n.name == "ActorRolloutRefWorker")
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_offload_actor_for_rollout")
        ns = {
            "offload_fsdp_model_to_cpu": lambda m: log.append(("model", m)),
            "offload_fsdp_optimizer": lambda optimizer: log.append(("optimizer", optimizer)),
        }
        exec(textwrap.dedent(" " * fn.col_offset + ast.get_source_segment(src, fn)), ns)
        return ns["_offload_actor_for_rollout"]

    def test_offloads_what_the_flags_ask_for(self):
        import types
        for p, o, expect in ((True, True, [("model", "M"), ("optimizer", "O")]), (True, False, [("model", "M")]),
                             (False, True, [("optimizer", "O")]), (False, False, [])):
            log = []
            me = types.SimpleNamespace(_is_offload_param=p, _is_offload_optimizer=o, actor_module_fsdp="M",
                                       actor_optimizer="O")
            self._hook(log)(me)
            self.assertEqual(log, expect)


if __name__ == "__main__":
    unittest.main()
