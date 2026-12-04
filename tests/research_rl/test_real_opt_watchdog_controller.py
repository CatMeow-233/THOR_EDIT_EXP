"""CPU-only decision, transaction, and entry-accounting tests."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

from research_rl.real_opt_watchdog.watchdog import (
    CheckpointStore,
    RootForwardLedger,
    WatchdogConfig,
    WatchdogProtocolError,
    ZeroProbeWatchdog,
    execute_decision,
    paired_cutoffs,
)


class _Root(torch.nn.Module):
    """A call-count fixture without model parameters or training."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, *, fail=False):
        self.calls += 1
        if fail:
            raise ArithmeticError("forward failed")


class _Clock:
    def __init__(self):
        self.now = 0.0

    def read(self):
        return self.now

    def advance(self, seconds=1.0):
        self.now += seconds


class WatchdogDecisionTests(unittest.TestCase):
    def test_rolling_statistics_exclude_spikes_and_update_after_observing(self):
        guard = ZeroProbeWatchdog(WatchdogConfig(min_history=2))
        guard.observe(2.0, 1.0, checkpoint_id=1)
        guard.observe(1.8, 1.0, checkpoint_id=2)
        spike = guard.observe(100.0, 100.0, checkpoint_id=3)
        self.assertEqual((spike.action, spike.trigger, spike.restore_to), ("reject", "training_loss_spike", 2))
        intermediate = guard.observe(2.2, 1.0, checkpoint_id=4)
        self.assertEqual((intermediate.action, intermediate.trusted, intermediate.recovery_misses),
                         ("accept", False, 1))
        recovered = guard.observe(1.9, 1.0, checkpoint_id=5)
        self.assertTrue(recovered.recovered)
        self.assertEqual(recovered.loss_center, 1.9)
        self.assertEqual((recovered.safe_checkpoint, recovered.best_checkpoint), (5, 2))
        self.assertEqual(recovered.recovery_misses, 0)

    def test_nonfinite_without_best_uses_seed_only_as_fallback(self):
        guard = ZeroProbeWatchdog(WatchdogConfig(patience=2))
        first = guard.observe(float("nan"), 1.0, checkpoint_id=1)
        self.assertEqual((first.action, first.restore_to, first.best_checkpoint), ("reject", 0, None))
        stop = guard.observe(1.0, float("inf"), checkpoint_id=2)
        self.assertEqual((stop.action, stop.restore_to, stop.best_checkpoint), ("stop", 0, None))
        self.assertIsNone(stop.grad_norm)
        with self.assertRaises(WatchdogProtocolError):
            guard.observe(1.0, 1.0, checkpoint_id=3)

    def test_only_scalar_values_and_new_attempts_are_accepted(self):
        guard = ZeroProbeWatchdog()
        with self.assertRaises(TypeError):
            guard.observe(torch.tensor(1.0), 1.0, checkpoint_id=1)
        guard.observe(1.0, 1.0, checkpoint_id=1)
        with self.assertRaises(WatchdogProtocolError):
            guard.observe(1.0, 1.0, checkpoint_id=1)


class CheckpointTransactionTests(unittest.TestCase):
    def setUp(self):
        self.parameter = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        self.optimizer = torch.optim.AdamW([self.parameter], lr=0.1)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=1, gamma=0.5)
        self.control = {"cursor": 0}
        self.store = CheckpointStore(
            {"adapter": self.parameter}, self.optimizer, scheduler=self.scheduler,
            extra_state=(lambda: self.control, self._set_control),
        )
        self.checkpoints = {0: self.store.capture(0, step=0)}
        self.guard = ZeroProbeWatchdog(WatchdogConfig(min_history=2, patience=2))

    def _set_control(self, state):
        self.control = state

    def _update(self):
        self.optimizer.step()
        self.scheduler.step()
        self.control["cursor"] += 1

    def _prepare(self, attempt, step, loss, grad_norm):
        before = self.checkpoints[attempt] = self.store.capture(attempt, step=step)
        self.parameter.grad = torch.tensor([grad_norm, 0.0])
        torch.rand(())
        return before, self.guard.observe(loss, grad_norm, checkpoint_id=attempt)

    def _apply(self, attempt, step, loss, grad_norm):
        before, decision = self._prepare(attempt, step, loss, grad_norm)
        return execute_decision(decision, self.store, self.checkpoints, before=before,
                                update=self._update, grad_norm=grad_norm)

    def test_stop_restores_best_scored_pre_update_checkpoint_and_optimizer(self):
        self.assertEqual(self._apply(1, 0, 2.0, 1.0).step, 1)
        self.assertEqual(self._apply(2, 1, 1.0, 1.0).step, 2)
        self.assertEqual(self._apply(3, 2, 1.1, 1.0).step, 3)
        reject = self._apply(4, 3, 100.0, 100.0)
        self.assertEqual((reject.restored_checkpoint, reject.step, reject.updated), (3, 2, False))
        self.assertEqual(reject.after, self.checkpoints[3].digest)
        self.assertNotEqual(reject.before.model_sha256, reject.after.model_sha256)
        self.assertNotEqual(reject.before.optimizer_sha256, reject.after.optimizer_sha256)
        stop = self._apply(5, 2, 100.0, 100.0)
        self.assertEqual(stop.report()["actual_stop_attempt"], 5)
        self.assertEqual(stop.report()["actual_stop_optimizer_step"], 1)
        self.assertEqual((stop.restored_checkpoint, self.scheduler.last_epoch, self.control["cursor"]), (2, 1, 1))
        self.assertEqual(self.store.verify_restore(self.checkpoints[2]), stop.after)
        self.assertEqual(self.optimizer.param_groups[0]["lr"], 0.05)
        self.assertNotEqual(self.checkpoints[3].digest.rng_sha256, stop.after.rng_sha256)

    def test_detects_fake_restore_and_wrong_best_selection(self):
        for attempt, loss in enumerate((2.0, 1.0, 1.1), 1):
            self._apply(attempt, attempt - 1, loss, 1.0)
        self._apply(4, 3, 100.0, 100.0)
        before, stop = self._prepare(5, 2, 100.0, 100.0)
        with self.assertRaisesRegex(WatchdogProtocolError, "selected checkpoint"):
            execute_decision(replace(stop, restore_to=3), self.store, self.checkpoints, before=before,
                             update=self._update, grad_norm=100.0)
        with patch.object(self.store, "restore", return_value=self.checkpoints[2].digest):
            with self.assertRaisesRegex(WatchdogProtocolError, "Restored"):
                execute_decision(stop, self.store, self.checkpoints, before=before,
                                 update=self._update, grad_norm=100.0)

    def test_clip_reduces_live_gradient_and_a_fake_clip_fails(self):
        self._apply(1, 0, 1.0, 1.0)
        self._apply(2, 1, 1.0, 1.0)
        before, decision = self._prepare(3, 2, 1.0, 6.0)
        self.assertEqual((decision.action, decision.grad_cap), ("clip", 4.0))
        with patch("torch.nn.utils.clip_grad_norm_", return_value=torch.tensor(6.0)):
            with self.assertRaisesRegex(WatchdogProtocolError, "applied norm"):
                execute_decision(decision, self.store, self.checkpoints, before=before,
                                 update=self._update, grad_norm=6.0)
        self.assertEqual(self.store.verify_restore(before), before.digest)
        self.parameter.grad = torch.tensor([6.0, 0.0])
        clipped = execute_decision(decision, self.store, self.checkpoints, before=before,
                                   update=self._update, grad_norm=6.0)
        self.assertTrue(clipped.updated)
        self.assertLess(clipped.applied_grad_norm, 6.0)
        self.assertAlmostEqual(self.parameter.grad.norm().item(), 4.0, places=5)

    def test_no_op_duplicate_missing_schedule_and_partial_update_fail_and_restore(self):
        before, decision = self._prepare(1, 0, 1.0, 1.0)

        def double():
            self._update()
            self._update()

        def partial():
            self._update()
            raise ArithmeticError("after parameter and scheduler update")

        for update, expected in (
            (lambda: None, WatchdogProtocolError), (double, WatchdogProtocolError),
            (self.optimizer.step, WatchdogProtocolError), (partial, ArithmeticError),
        ):
            with self.subTest(update=update.__name__):
                self.parameter.grad = torch.tensor([1.0, 0.0])
                with self.assertRaises(expected):
                    execute_decision(decision, self.store, self.checkpoints, before=before,
                                     update=update, grad_norm=1.0)
                self.assertEqual(self.store.verify_restore(before), before.digest)

    def test_original_optimizer_autoclip_history_is_restored(self):
        from research_rl.real_opt_watchdog.optimizers import audited_optimizer_step, make_optimizer

        parameter = torch.nn.Parameter(torch.ones(2, 3))
        optimizer = make_optimizer("adafactor_autoclip", [parameter], lr=0.1, weight_decay=0.0,
                                   record_update_evidence=True)
        store = CheckpointStore({"adapter": parameter}, optimizer)
        guard = ZeroProbeWatchdog(WatchdogConfig(min_history=2))
        checkpoints = {0: store.capture(0, step=0)}
        for attempt in range(1, 4):
            before = checkpoints[attempt] = store.capture(attempt, step=attempt - 1)
            parameter.grad = torch.full_like(parameter, 1.0 + attempt)
            grad_norm = parameter.grad.norm().item()
            decision = guard.observe(1.0, grad_norm, checkpoint_id=attempt)
            execute_decision(decision, store, checkpoints, before=before,
                             update=lambda: audited_optimizer_step(optimizer), grad_norm=grad_norm)
        self.assertEqual(len(optimizer.state["candidate_norm_history"]), 3)
        store.restore(checkpoints[2])
        self.assertEqual(len(optimizer.state["candidate_norm_history"]), 1)
        self.assertEqual(optimizer.state[parameter]["step"], 1)
        self.assertEqual(optimizer.last_step_evidence["history_size"], 1)


class ForwardBudgetTests(unittest.TestCase):
    def test_rejected_extra_root_forward_is_sticky_even_if_suppressed(self):
        model = _Root()
        ledger = RootForwardLedger(model)
        with self.assertRaises(WatchdogProtocolError), ledger:
            with ledger.train_attempt(1):
                model()
                with self.assertRaises(WatchdogProtocolError):
                    model.forward()
        row, = ledger.report()["training"]
        self.assertEqual((model.calls, row["forwards"], row["completed"]), (1, 2, False))
        self.assertFalse(ledger.report()["valid"])
        self.assertNotIn("forward", vars(model))

    def test_forward_exceptions_and_retries_are_counted_as_attempts(self):
        model = _Root()
        with RootForwardLedger(model) as ledger:
            with self.assertRaises(ArithmeticError), ledger.train_attempt(1):
                model(fail=True)
            with ledger.train_attempt(2):
                model.forward()
        rows = ledger.report()["training"]
        self.assertEqual([(row["attempt"], row["completed"], row["forwards"]) for row in rows],
                         [(1, False, 1), (2, True, 1)])
        self.assertEqual(ledger.report()["totals"]["training"], 2)
        self.assertEqual(paired_cutoffs(rows, rows)["equal_completed_attempts"], 0)

    def test_forward_outside_scopes_or_missing_forward_fails_closed(self):
        model = _Root()
        unscoped = RootForwardLedger(model)
        with self.assertRaises(WatchdogProtocolError), unscoped:
            model.forward()
        self.assertEqual(unscoped.report()["unscoped_forwards"], 1)
        missing = RootForwardLedger(model)
        with self.assertRaisesRegex(WatchdogProtocolError, "counted 0"), missing, missing.train_attempt(1):
            raise ArithmeticError("failed before forward")
        self.assertFalse(missing.report()["training"][0]["completed"])

    def test_synchronized_timing_separate_phases_and_equal_attempt_definition(self):
        model, clock = _Root(), _Clock()
        with RootForwardLedger(model, synchronize=clock.advance, clock=clock.read) as first:
            with first.train_attempt(1):
                model()
                clock.advance(2.0)
            with first.phase("public_holdout", "report", expected=2):
                model()
                model.forward()
                clock.advance(3.0)
            with first.train_attempt(2):
                model()
                clock.advance(2.0)
            with first.phase("fair_evaluation", "equal-wall", expected=1):
                model()
        self.assertEqual(first.report()["totals"],
                         {"training": 2, "development_evaluation": 0, "public_holdout": 2, "fair_evaluation": 1})
        first_rows = first.report()["training"]
        self.assertEqual([row["elapsed_seconds"] for row in first_rows], [4.0, 4.0])
        self.assertEqual([row["wall_end_seconds"] for row in first_rows], [4.0, 13.0])

        with RootForwardLedger(model, synchronize=clock.advance, clock=clock.read) as second:
            for attempt in range(1, 4):
                with second.train_attempt(attempt):
                    model()
                    clock.advance(4.0)
        paired = paired_cutoffs(first_rows, second.report()["training"])
        self.assertEqual(paired["equal_attempt"], 2)
        self.assertEqual(paired["common_wall_seconds"], 13.0)
        self.assertEqual(paired["wall_attempts"], [2, 2])
        self.assertEqual(paired["terminal_attempts"], [2, 3])
        with self.assertRaises(WatchdogProtocolError):
            paired_cutoffs(first_rows, [{**row, "forwards": 2} for row in second.report()["training"]])


if __name__ == "__main__":
    unittest.main()
