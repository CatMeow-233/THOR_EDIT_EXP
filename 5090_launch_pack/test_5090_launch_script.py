#!/usr/bin/env python3
"""Checks of the single-GPU launch script and the 5090 requirements file (CPU only, no GPU).

- run_code_grpo_5090.sh runs with a stand-in ``python3`` on PATH that records the
  arguments of ``python3 -m verl.trainer.main_ppo`` and the environment instead of
  training. Checked: it refuses missing arguments and variables, sets one GPU and one
  node, VLLM_USE_V1=0, no cluster NCCL variables, and passes extra overrides last.
- If hydra-core is installed, the recorded override list is composed against
  verl/trainer/config/ppo_trainer.yaml (the same way main_ppo does), and so are the
  ref-policy fused_logprob key and ``+trainer.samples_save_path`` (null in the yaml).
- requirements_5090.txt: identical to ../requirements.txt except for the documented
  packages; the math-verify pin is unchanged.

Run: python3 -B -m unittest 5090_launch_pack/test_5090_launch_script.py -v
"""
import os
import re
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

PACK_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACK_DIR.parent
SCRIPT = PACK_DIR / "run_code_grpo_5090.sh"
CONFIG_DIR = REPO_ROOT / "verl" / "trainer" / "config"

_FAKE_PYTHON = """#!/bin/sh
if [ "$1" = "-" ]; then cat >/dev/null; exit 0; fi
if [ "$1" = "-m" ]; then
  shift 2
  printf '%s\\n' "$@" > "$ARGV_OUT"
  env > "$ENV_OUT"
  exit 0
fi
exit 3
"""


def _has(mod):
    try:
        __import__(mod)
        return True
    except ImportError:
        return False


class TestLaunchScript5090(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="thor5090_")
        bindir = os.path.join(self.tmp, "bin")
        os.makedirs(bindir)
        fake = os.path.join(bindir, "python3")
        with open(fake, "w") as f:
            f.write(_FAKE_PYTHON)
        os.chmod(fake, os.stat(fake).st_mode | stat.S_IEXEC)
        self.argv_out = os.path.join(self.tmp, "argv.txt")
        self.env_out = os.path.join(self.tmp, "env.txt")
        self.env = {
            "PATH": bindir + os.pathsep + os.environ.get("PATH", ""),
            "HOME": self.tmp,
            "ARGV_OUT": self.argv_out,
            "ENV_OUT": self.env_out,
            "MODEL_PATH": "/m",
            "TRAIN_FILES": "/d/train.parquet",
            "VAL_FILES": "/d/val.parquet",
            "OUT_ROOT": os.path.join(self.tmp, "out"),
            "NCCL_IB_HCA": "mlx5_2:1",  # a cluster leftover in the caller's shell must not matter
        }

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(self, *args, drop=()):
        env = {k: v for k, v in self.env.items() if k not in drop}
        return subprocess.run(["bash", str(SCRIPT), *args], env=env, capture_output=True, text=True, timeout=60)

    def _overrides(self):
        with open(self.argv_out) as f:
            return [l for l in f.read().splitlines() if l]

    def test_refuses_missing_names(self):
        r = self._run("proj")
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertFalse(os.path.exists(self.argv_out))

    def test_refuses_missing_paths(self):
        for var in ("MODEL_PATH", "TRAIN_FILES", "VAL_FILES", "OUT_ROOT"):
            r = self._run("proj", "exp", drop=(var,))
            self.assertNotEqual(r.returncode, 0, var)
            self.assertIn(var, r.stderr)
            self.assertFalse(os.path.exists(self.argv_out), var)

    def test_one_gpu_one_node_v0_engine(self):
        r = self._run("proj", "exp", "trainer.save_freq=5")
        self.assertEqual(r.returncode, 0, r.stderr)
        ov = self._overrides()
        self.assertIn("trainer.n_gpus_per_node=1", ov)
        self.assertIn("trainer.nnodes=1", ov)
        self.assertIn("trainer.project_name=proj", ov)
        self.assertIn("trainer.experiment_name=exp", ov)
        self.assertIn("actor_rollout_ref.model.path=/m", ov)
        self.assertEqual(ov[-1], "trainer.save_freq=5")  # extra overrides last, so they win
        self.assertFalse(any("/dmx-csy-mix01" in o for o in ov))
        cap = [o for o in ov if o.startswith("actor_rollout_ref.actor.ppo_max_token_len_per_gpu=")]
        self.assertEqual(cap, ["actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384"])
        with open(self.env_out) as f:
            env = dict(l.split("=", 1) for l in f.read().splitlines() if "=" in l)
        self.assertEqual(env.get("VLLM_USE_V1"), "0")
        self.assertEqual(env.get("VLLM_ATTENTION_BACKEND"), "FLASH_ATTN")
        self.assertNotIn("NCCL_SOCKET_IFNAME", env)
        self.assertEqual(os.path.realpath(env["PYTHONPATH"].split(os.pathsep)[0]), os.path.realpath(REPO_ROOT))
        self.assertTrue(os.path.isdir(os.path.join(self.env["OUT_ROOT"], "proj", "exp", "checkpoints")))

    def test_relative_paths_resolved_from_caller(self):
        # The script cds to the repository root; relative paths must still mean the caller's directory.
        work = os.path.join(self.tmp, "work")
        os.makedirs(os.path.join(work, "model"))
        self.env.update({"OUT_ROOT": "outs", "TRAIN_FILES": "./d/train.parquet",
                         "VAL_FILES": "[/d/a.parquet,/d/b.parquet]", "MODEL_PATH": "model"})
        r = subprocess.run(["bash", str(SCRIPT), "proj", "exp"], env=self.env, cwd=work,
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        ov = self._overrides()
        self.assertIn("trainer.default_local_dir=" + os.path.join(work, "outs", "proj", "exp", "checkpoints"), ov)
        self.assertIn("+trainer.samples_save_path=" + os.path.join(work, "outs", "proj", "exp", "rollout"), ov)
        self.assertIn("data.train_files=" + os.path.join(work, "d", "train.parquet"), ov)
        self.assertIn("data.val_files=[/d/a.parquet,/d/b.parquet]", ov)  # Hydra list left as given
        self.assertIn("actor_rollout_ref.model.path=" + os.path.join(work, "model"), ov)
        self.assertTrue(os.path.isdir(os.path.join(work, "outs", "proj", "exp", "checkpoints")))
        self.assertFalse(os.path.exists(REPO_ROOT / "outs"))
        # a relative MODEL_PATH that does not exist is a hub id and stays as given
        self.env["MODEL_PATH"] = "Qwen/Qwen2.5-Math-1.5B"
        r = subprocess.run(["bash", str(SCRIPT), "proj", "exp"], env=self.env, cwd=work,
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("actor_rollout_ref.model.path=Qwen/Qwen2.5-Math-1.5B", self._overrides())

    def test_smoke_round_size(self):
        # The runbook's smoke run: UPDATE_STEPS_PER_ROUND=1 GROUP_NUM=4 -> 128 prompts x 4 samples.
        self.env.update({"UPDATE_STEPS_PER_ROUND": "1", "GROUP_NUM": "4"})
        r = self._run("proj", "exp", "trainer.total_training_steps=1", "trainer.test_freq=-1")
        self.assertEqual(r.returncode, 0, r.stderr)
        ov = self._overrides()
        self.assertIn("data.train_batch_size=128", ov)
        self.assertIn("+data.gen_batch_size=128", ov)
        self.assertIn("actor_rollout_ref.rollout.n=4", ov)
        self.assertIn("+actor_rollout_ref.actor.update_steps_per_round=1", ov)
        self.assertEqual(ov[-2:], ["trainer.total_training_steps=1", "trainer.test_freq=-1"])

    @unittest.skipUnless(_has("hydra") and _has("omegaconf"), "needs hydra-core and omegaconf")
    def test_overrides_compose_with_hydra(self):
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra
        r = self._run("proj", "exp")
        self.assertEqual(r.returncode, 0, r.stderr)
        GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
            cfg = compose(config_name="ppo_trainer", overrides=self._overrides())
            self.assertEqual(cfg.trainer.n_gpus_per_node, 1)
            self.assertEqual(cfg.trainer.nnodes, 1)
            self.assertIs(cfg.actor_rollout_ref.actor.fused_logprob.enable, True)
            self.assertEqual(cfg.trainer.samples_save_path,
                             os.path.join(self.env["OUT_ROOT"], "proj", "exp", "rollout"))
            # the runbook's smoke-run overrides (keys exist in the yaml, no '+')
            cfg = compose(config_name="ppo_trainer",
                          overrides=self._overrides() + ["trainer.total_training_steps=1", "trainer.test_freq=-1"])
            self.assertEqual(cfg.trainer.total_training_steps, 1)
            self.assertEqual(cfg.trainer.test_freq, -1)
            # the ref policy key exists in the yaml, so no '+' is needed
            cfg = compose(config_name="ppo_trainer", overrides=["actor_rollout_ref.ref.fused_logprob.enable=True"])
            self.assertIs(cfg.actor_rollout_ref.ref.fused_logprob.enable, True)
            # '+' on a key whose default is null is accepted (run_code_grpo.sh does this)
            cfg = compose(config_name="ppo_trainer", overrides=["+trainer.samples_save_path=/x"])
            self.assertEqual(cfg.trainer.samples_save_path, "/x")
        GlobalHydra.instance().clear()


class TestRequirements5090(unittest.TestCase):

    CHANGED = {"torch", "torchaudio", "torchvision", "vllm", "xformers", "triton", "flash-attn", "flashinfer-python",
               "verl", "compressed-tensors", "sympy", "xgrammar", "pybase64"}

    @staticmethod
    def _lines(path):
        out = {}
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if not line or line.startswith(("#", "--")):
                continue
            name = re.split(r"\s*(==|@)\s*", line, maxsplit=1)[0].lower().replace("_", "-")
            out[name] = line
        return out

    def test_only_documented_pins_change(self):
        base = self._lines(REPO_ROOT / "requirements.txt")
        new = self._lines(PACK_DIR / "requirements_5090.txt")
        changed = {n for n in set(base) | set(new) if base.get(n) != new.get(n)}
        changed = {n for n in changed if not re.fullmatch(r"nvidia-.*-cu12", n)}
        self.assertEqual(changed - self.CHANGED, set())
        self.assertEqual(new["math-verify"], base["math-verify"])
        self.assertEqual(new["latex2sympy2-extended"], base["latex2sympy2-extended"])

    def test_no_cuda_12_4_or_torch_2_6_left(self):
        new = self._lines(PACK_DIR / "requirements_5090.txt")
        self.assertEqual(new["torch"], "torch==2.7.0+cu128")
        self.assertEqual(new["vllm"], "vllm==0.9.2")
        # the CUDA 12.8 runtime that torch 2.7.0+cu128 declares (wheel metadata)
        self.assertEqual(new["nvidia-cuda-runtime-cu12"], "nvidia-cuda-runtime-cu12==12.8.57")
        self.assertEqual(new["nvidia-nvjitlink-cu12"], "nvidia-nvjitlink-cu12==12.8.61")
        for name, line in new.items():
            self.assertNotRegex(line, r"cu124|torch2\.6|==12\.4\.", name)


if __name__ == "__main__":
    unittest.main()
