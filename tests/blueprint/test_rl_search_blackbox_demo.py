"""RL 套件：代理超參數搜尋與早停、Sep-CMA-ES 合併與 CW-NSR 橋接、示範輸出鍵名。"""

import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from RL.blackbox import run_cw_nsr, run_sep_cma_merge  # noqa: E402
from RL.hpo import RandomSearch, SurrogateSearch, _GaussianProcess, compare_search, default_space, make_objective  # noqa: E402


class TestHPO(unittest.TestCase):
    def test_gp_interpolates_observations(self):
        rng = np.random.default_rng(0)
        x = rng.random((8, 2))
        y = np.sin(3 * x[:, 0]) + x[:, 1]
        gp = _GaussianProcess().fit(x, y)
        mean, std = gp.predict(x)
        self.assertLess(float(np.abs(mean - y).max()), 0.05)
        far_mean, far_std = gp.predict(np.array([[5.0, 5.0]]))
        self.assertGreater(float(far_std[0]), float(std.max()))  # 遠離資料時不確定度較大

    def test_objective_distinguishes_good_and_bad_settings(self):
        f = make_objective(seed=0)
        good, _ = f({"log10_lr": -0.5, "momentum": 0.5})
        bad, info = f({"log10_lr": 0.5, "momentum": 0.5})
        self.assertLess(good, bad)
        self.assertTrue(math.isfinite(bad))

    def test_search_early_stop_versus_full_budget(self):
        space, f = default_space(), make_objective(seed=0)
        stopped = SurrogateSearch(space, seed=0, search_patience=2).run(f, 12)
        full = SurrogateSearch(space, seed=0).run(f, 12)
        self.assertIsNotNone(stopped["early_stopped_at"])
        self.assertLess(stopped["trials_run"], 12)
        # 對照：沒設 patience 就跑滿
        self.assertIsNone(full["early_stopped_at"])
        self.assertEqual(full["trials_run"], 12)
        for run in (stopped, full):
            self.assertTrue(all(a >= b for a, b in zip(run["history"], run["history"][1:])))

    def test_compare_reports_both_methods(self):
        out = compare_search(trials=5, seeds=(0, 1))
        self.assertEqual(len(out["history"]["surrogate"]), 5)
        self.assertEqual(len(out["history"]["random"]), 5)
        self.assertEqual(out["surrogate_best_mean"], out["history"]["surrogate"][-1])
        self.assertIn("隨機搜尋", out["note"])
        # test 分數是另外評的，且為有限值
        for key in ("surrogate", "random"):
            self.assertEqual(len(out["test_of_selected"][key]), 2)
            self.assertTrue(all(math.isfinite(v) for v in out["test_of_selected"][key]))
        r = RandomSearch(default_space(), seed=3).run(make_objective(seed=1), 3)
        self.assertEqual(r["trials_run"], 3)


class TestBlackbox(unittest.TestCase):
    def test_sep_cma_es_merge_improves_over_base(self):
        out = run_sep_cma_merge(seed=0, generations=15, population=10)
        self.assertTrue(out["bridged"])
        self.assertEqual(out["symbol"], "research_rl.blackbox_tlc_nsr.merge_search.SepCMAES")
        self.assertEqual(out["evaluations"], 150)
        # 對照：初始均值 0（只用基礎模型）與均勻平均
        self.assertLess(out["loss_final"], out["loss_initial"] * 0.6)
        self.assertLess(out["test_loss_final"], out["test_loss_uniform_average"])

    def test_cw_nsr_signed_advantages_from_bridge(self):
        from RL._bridge import bridge

        signed = bridge("research_rl.blackbox_tlc_nsr.negative_rl", "signed_advantages")
        rewards = torch.tensor([1.0, 0.0, 0.0, 0.0])
        conf = torch.tensor([0.9, 0.1, 0.9, 0.9])
        fmt = torch.tensor([True, True, True, False])
        adv = signed("w_reinforce_cw_nsr", rewards, torch.zeros(4), conf, fmt)
        self.assertGreater(float(adv[0]), 0)
        self.assertLess(float(adv[2]), float(adv[1]))  # 越自信的錯誤懲罰越重
        self.assertLess(float(adv[3]), float(adv[2]))  # 格式錯誤再加重

    def test_cw_nsr_training_beats_untrained_stage1(self):
        out = run_cw_nsr(seed=0, steps=25, arms=("stage1_only", "w_reinforce_cw_nsr"))
        self.assertIsNone(out["stage1_only"]["train_reward_mean_last5"])
        # 對照：沒有 RL 更新的 stage1
        self.assertGreater(out["w_reinforce_cw_nsr"]["heldout_accuracy"], out["stage1_only"]["heldout_accuracy"])


class TestDemoOutput(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from RL import demo

        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name) / "rl.json"
        with contextlib.redirect_stdout(io.StringIO()):
            demo.main(["--out", str(cls.path), "--seed", "0"])
        cls.data = json.loads(cls.path.read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_top_level_and_meta(self):
        self.assertEqual(set(self.data), {"meta", "results", "caveats"})
        meta = self.data["meta"]
        for key in ("package", "generated_at", "device", "torch", "python", "seed", "elapsed_sec", "scale_note"):
            self.assertIn(key, meta)
        self.assertEqual(meta["device"], "cpu")
        self.assertTrue(self.data["caveats"])

    def test_dashboard_keys(self):
        r = self.data["results"]
        need = {
            "watchdog": {"snapshot_interval", "snapshot_bytes", "rollbacks", "extra_forward_probes", "loss_curve",
                         "fault_steps", "rollback_steps", "bridged", "symbol"},
            "low_rank": {"rank", "base_params", "trainable_params", "merge_max_abs_diff", "loss_before",
                         "loss_after", "forward_grad_variance", "note"},
            "hpo": {"trials", "seeds", "surrogate_best_mean", "random_best_mean", "history", "early_stopped_at", "note"},
            "router": {"experts", "samples", "control"},
            "staged_schedule": {"stages", "peak_state_bytes", "loss_curve", "single_optimizer"},
        }
        for section, keys in need.items():
            self.assertTrue(keys <= set(r[section]), (section, keys - set(r[section])))
        names = {row["name"] for row in r["optimizers"]}
        self.assertTrue({"adafactor_autoclip", "adamw"} <= names)
        for row in r["optimizers"]:
            self.assertTrue({"name", "symbol", "bridged", "params", "state_bytes"} <= set(row))
        self.assertEqual(set(r["low_rank"]["forward_grad_variance"]) >= {"low_rank", "full", "n_samples"}, True)
        self.assertEqual(set(r["hpo"]["history"]), {"surrogate", "random"})
        self.assertTrue({"metric_name", "soft", "single_label", "note"} <= set(r["router"]["control"]))
        self.assertTrue({"symbol", "bridged", "dim", "generations", "loss_initial", "loss_final"}
                        <= set(r["blackbox"]["sep_cma_es"]))
        self.assertTrue({"symbol", "bridged", "note", "metrics"} <= set(r["blackbox"]["cw_nsr"]))
        for stage in r["staged_schedule"]["stages"]:
            self.assertTrue({"name", "steps", "lr", "note"} <= set(stage))
        self.assertEqual(r["watchdog"]["extra_forward_probes"], 0)
        self.assertTrue(r["staged_schedule"]["single_optimizer"])


if __name__ == "__main__":
    unittest.main()
