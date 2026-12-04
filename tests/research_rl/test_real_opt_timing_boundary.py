"""Exercise the sealed training scope with stubbed model and optimizer computation."""

from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from examples.real_opt_watchdog_audit import NAMES, trace_training_events, verify_events
from research_rl.real_opt_watchdog import training


def timed_steps(method, *, extra_copy=False):
    named = {f"lora.{factor}": torch.nn.Parameter(torch.zeros(1, 2)) for factor in ("a", "b")}
    optimizer = SimpleNamespace(param_groups=[{"params": list(named.values())}])
    runtime = SimpleNamespace(model=SimpleNamespace(forward=lambda: None), device=torch.device("cpu"),
                              assert_frozen=lambda: {"native_versions_unchanged": True})
    case = training.Example(SimpleNamespace(id="scope-fixture"), (1,), (2,))
    events = {}

    def backward(_runtime, _batch, _optimizer, _multiplier):
        runtime.model.forward()
        for parameter in named.values():
            parameter.grad = torch.ones_like(parameter)
        return 1.0

    def audited_step(_optimizer, *, include_details):
        if extra_copy:
            training.copy_parameters(named)
        return {"sampled_peak_temporary_tensor_bytes": 0}

    with (patch.object(training, "active_adapter", return_value=nullcontext(named)),
          patch.object(training, "make_optimizer", return_value=optimizer),
          patch.object(training, "optimizer_state_ledger", return_value={}),
          patch.object(training, "loss_backward", backward),
          patch.object(training, "audited_optimizer_step", audited_step),
          trace_training_events(events)):
        output = training.train(runtime, method, 0.01, ((case,),) * 4, training.Pressure("clean"),
                                adapter_seed=0, rank=4, alpha=8, weight_decay=0, capture_every=True, keep_steps=(2,))
    return events, output.report


class TimingBoundaryTests(unittest.TestCase):
    def test_four_arms_share_timed_copy_hash_and_audit_frequency(self):
        for method in NAMES:
            with self.subTest(method=method):
                events, result = timed_steps(method)
                self.assertEqual(tuple(events), (1, 2, 3, 4))
                verify_events(events, {2, 4})
                self.assertEqual(result["training_root_budget"]["totals"]["training"], 4)

    def test_extra_copy_inside_one_arms_timed_update_is_rejected(self):
        events, _ = timed_steps("adafactor_autoclip", extra_copy=True)
        self.assertTrue(all([name for name, _ in steps].count("snapshot") == 2 for steps in events.values()))
        with self.assertRaisesRegex(ValueError, "计时边界事件不一致"):
            verify_events(events, {2, 4})
