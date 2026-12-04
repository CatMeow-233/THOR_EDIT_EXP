"""RL 套件：橋接 Adafactor+AutoClip 狀態位元組、低頻快照看門狗、分階段調度（每個成功案例都有對照）。"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from RL._bridge import BridgeError, bridge  # noqa: E402
from RL.optimizers import compare_state_bytes, make_adafactor_autoclip, optimizer_state_bytes  # noqa: E402
from RL.staged import Stage, StagedTrainer, make_staged_task, run_staged  # noqa: E402
from RL.watchdog import SnapshotWatchdog, run_fault_injection  # noqa: E402


def _mlp():
    return torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.Tanh(), torch.nn.Linear(32, 4))


class TestBridgedOptimizer(unittest.TestCase):
    def test_adafactor_state_much_smaller_than_adamw(self):
        gen = torch.Generator().manual_seed(0)
        x, y = torch.randn(32, 16, generator=gen), torch.randn(32, 4, generator=gen)
        rows = compare_state_bytes(_mlp, lambda m: torch.nn.functional.mse_loss(m(x), y), steps=3, seed=0)
        by = {r["name"]: r for r in rows}
        self.assertEqual(by["adafactor_autoclip"]["actual_class"],
                         "research_rl.wild_path_lab.tri_hybrid_opt._AdafactorAutoClip")
        # 對照：AdamW 每個參數兩份 fp32 動量，狀態至少是參數位元組的 2 倍
        self.assertGreaterEqual(by["adamw"]["state_bytes"], 2 * by["adamw"]["params"] * 4)
        self.assertLess(by["adafactor_autoclip"]["state_bytes"] * 5, by["adamw"]["state_bytes"])
        for row in rows:  # 橋接帳本與獨立重算一致
            self.assertEqual(row["state_bytes"], row["independent_tensor_bytes"])
            self.assertLess(row["loss_last"], row["loss_first"])

    def test_bridge_failure_is_clear(self):
        with self.assertRaises(BridgeError):
            bridge("research_rl.does_not_exist", "Nothing")
        with self.assertRaises(BridgeError):
            bridge("research_rl.blackbox_tlc_nsr.merge_search", "NoSuchSymbol")


class TestSnapshotWatchdog(unittest.TestCase):
    def test_rollback_recovers_from_injected_faults(self):
        guarded = run_fault_injection(seed=0, steps=50, fault_steps=(25, 45))
        unguarded = run_fault_injection(seed=0, steps=50, fault_steps=(25, 45), use_watchdog=False)
        self.assertEqual(guarded["rollbacks"], 2)
        self.assertEqual(guarded["rollback_steps"], [25, 45])
        self.assertEqual(guarded["extra_forward_probes"], 0)
        self.assertGreater(guarded["snapshot_bytes"], 0)
        br = guarded["snapshot_breakdown"]
        one = br["parameters"] + br["optimizer"] + br["rng"] + br["scheduler_and_extra"]
        self.assertEqual(guarded["snapshot_bytes"], one * br["snapshots_held"])
        self.assertEqual(br["parameters"], guarded["params"] * 4)
        # 對照：沒有看門狗時，被打壞的權重留在模型裡，最終 loss 較高
        self.assertEqual(unguarded["rollbacks"], 0)
        self.assertLess(guarded["final_loss"], unguarded["final_loss"])
        # 回滾後下一步的 loss 等於最近快照（第 16 步、attempt 17）當時的 loss：狀態被完整還原
        self.assertAlmostEqual(guarded["loss_curve"][25], guarded["loss_curve"][16], places=6)

    def test_no_fault_no_rollback(self):
        clean = run_fault_injection(seed=1, steps=40, fault_steps=())
        self.assertEqual(clean["rollbacks"], 0)
        self.assertEqual(clean["extra_forward_probes"], 0)

    def test_snapshot_interval_controls_frequency_and_bytes_are_bounded(self):
        counts = {}
        for interval in (4, 8):
            torch.manual_seed(0)
            model = _mlp()
            opt = make_adafactor_autoclip(model.parameters(), lr=1e-2)
            x, y = torch.randn(16, 16), torch.randn(16, 4)
            dog = SnapshotWatchdog(model, opt, snapshot_interval=interval, max_snapshots=2)
            for _ in range(32):
                dog.step(lambda m: torch.nn.functional.mse_loss(m(x), y))
            rep = dog.report()
            dog.close()
            counts[interval] = rep["snapshots_taken"]
            self.assertEqual(rep["extra_forward_probes"], 0)
            self.assertEqual(rep["training_forwards"], 32)
            self.assertLessEqual(len(dog.snapshots), 2)
        # 間隔 4 拍的快照比間隔 8 多（對照）
        self.assertGreater(counts[4], counts[8])
        self.assertEqual(counts[8], 4)  # 第 0、8、16、24 步（第 32 步之前訓練已結束）

    def test_invalid_interval_rejected(self):
        model = _mlp()
        opt = make_adafactor_autoclip(model.parameters())
        with self.assertRaises(ValueError):
            SnapshotWatchdog(model, opt, snapshot_interval=0)


class TestStagedSchedule(unittest.TestCase):
    def test_single_optimizer_stage_switch_and_peak_bytes(self):
        result = run_staged(seed=0)
        self.assertTrue(result["single_optimizer"])
        self.assertEqual([s["name"] for s in result["stages"]], ["fast_descent", "stabilize", "conservative"])
        lrs = result["lr_per_step"]
        self.assertEqual(lrs[0], 0.05)
        self.assertEqual(lrs[25], 0.01)
        self.assertEqual(lrs[-1], 0.002)
        # 對照：同模型 AdamW 狀態位元組遠大於分階段整段峰值
        self.assertGreater(result["peak_state_bytes"], 0)
        self.assertLess(result["peak_state_bytes"] * 5, result["adamw_state_bytes_same_model"])
        self.assertLess(result["loss_curve"][-1], result["loss_curve"][0])

    def test_stage_changes_reach_the_same_optimizer(self):
        torch.manual_seed(0)
        model, (x, y), _ = make_staged_task(0)
        trainer = StagedTrainer(model, [Stage("a", 2, 0.03, 100.0), Stage("b", 2, 0.001, 70.0)])
        opt = trainer.optimizer
        trainer.fit(lambda m: torch.nn.functional.mse_loss(m(x), y))
        self.assertIs(trainer.optimizer, opt)
        self.assertEqual(opt.clip_percentile, 70.0)
        self.assertEqual(opt.param_groups[0]["lr"], 0.001)
        self.assertGreater(optimizer_state_bytes(opt)["state_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
