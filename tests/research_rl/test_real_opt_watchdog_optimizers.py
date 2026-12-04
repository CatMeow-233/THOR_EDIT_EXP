"""CPU formula and storage tests for the real LoRA optimizer arms."""

from copy import deepcopy
import math
import unittest

import torch
from torch import nn

from research_rl.real_opt_watchdog.optimizers import (
    OPTIMIZER_NAMES,
    assert_no_dense_matrix_state,
    audited_optimizer_step,
    make_optimizer,
    optimizer_state_ledger,
)
from research_rl.wild_path_lab.tri_hybrid_opt import make_optimizer as make_original


def _parameter(values):
    return nn.Parameter(torch.tensor(values, dtype=torch.float32))


def _original_formula(before, grad, step, moments, *, lr, wd):
    before, grad = before.double(), grad.double()
    row_observation = grad.square().mean(1, keepdim=True)
    col_observation = grad.square().mean(0, keepdim=True)
    if moments is None:
        row, col = row_observation, col_observation
    else:
        blend = step**-0.8
        row = moments[0] * (1 - blend) + row_observation * blend
        col = moments[1] * (1 - blend) + col_observation * blend
    eps = torch.finfo(torch.float32).eps
    variance = row * col / max(eps, row.mean().item())
    raw = grad / variance.clamp_min(eps**2).sqrt()
    internal_clip = max(1.0, raw.square().mean().sqrt().item())
    scale = min(lr, 1 / math.sqrt(step)) * max(0.001, before.square().mean().sqrt().item())
    return before * (1 - lr * wd), raw * (scale / internal_clip), (row, col), internal_clip


class RealOptimizerFormulaTests(unittest.TestCase):
    def test_factory_delegates_all_three_original_arms(self):
        for name in OPTIMIZER_NAMES[:3]:
            with self.subTest(name=name):
                initial = [[2.0, -1.0, 0.5], [0.0, -1.0, 3.0]]
                actual, reference = _parameter(initial), _parameter(initial)
                settings = dict(lr=0.03, weight_decay=0.08, clip_warmup=2, clip_percentile=40)
                optimizer = make_optimizer(name, [actual], **settings)
                original = make_original(name, [reference], **settings)
                self.assertIs(type(optimizer), type(original))
                for values in ([[1.0, 0.0, 2.0], [2.0, -1.0, 3.0]], [[0.0, 8.0, 0.0], [-3.0, 4.0, -9.0]]):
                    grad = torch.tensor(values)
                    actual.grad, reference.grad = grad.clone(), grad.clone()
                    audited_optimizer_step(optimizer)
                    original.step()
                    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
                    self.assertEqual(optimizer.state_dict()["param_groups"], original.state_dict()["param_groups"])
                    for key, value in original.state[reference].items():
                        torch.testing.assert_close(optimizer.state[actual][key], value, atol=0, rtol=0)

    def test_champion_beta_axes_clips_and_decoupled_decay(self):
        parameter = _parameter([[2.0, -2.0, 2.0], [-2.0, 2.0, -2.0]])
        optimizer = make_optimizer(
            "adafactor_autoclip", [parameter], lr=0.75, weight_decay=0.2,
            clip_warmup=2, clip_percentile=0, record_update_evidence=True,
        )
        moments = None
        norm_history = []
        for step, values in enumerate(([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], [[8.0] * 3] * 2), 1):
            grad = parameter.grad = torch.tensor(values)
            decayed, candidate, moments, inner = _original_formula(
                parameter.detach(), grad, step, moments, lr=0.75, wd=0.2,
            )
            norm = candidate.norm().item()
            norm_history.append(norm)
            clip = min(norm_history) / norm
            optimizer.step()
            evidence = optimizer.last_step_evidence
            self.assertAlmostEqual(evidence["candidate_delta_norm"], norm, places=5)
            self.assertAlmostEqual(evidence["clip_factor"], clip, places=6)
            torch.testing.assert_close(parameter, (decayed - candidate * clip).float())
            row, col = optimizer.state[parameter]["row_var"], optimizer.state[parameter]["col_var"]
            self.assertEqual((row.shape, col.shape), ((2, 1), (1, 3)))
            torch.testing.assert_close(row, moments[0].float())
            torch.testing.assert_close(col, moments[1].float())
        self.assertGreater(inner, 1.0)
        self.assertLess(clip, 1.0)

    def test_v2_uses_same_relative_scale_and_zero_b_floor(self):
        # Closed-form initial LoRA gradients for the direction sum(B @ A).
        for method in ("adafactor_autoclip", "tri_hybrid_opt_v2"):
            a = _parameter([[2.0, 2.0, 2.0], [1.0, 1.0, 1.0]])
            b = _parameter([[0.0, 0.0], [0.0, 0.0]])
            optimizer = make_optimizer(method, [a, b], lr=0.02, weight_decay=0, record_update_evidence=True)
            initial_a = a.detach().clone()
            a.grad = b.detach().sum(0)[:, None].expand_as(a).clone()
            b.grad = a.detach().sum(1).expand_as(b).clone()
            optimizer.step()
            torch.testing.assert_close(a, initial_a, atol=0, rtol=0)
            self.assertGreater(b.abs().min().item(), 0)
            self.assertLessEqual(b.abs().max().item(), 0.02 * 0.001 * (1 + 1e-6))
            if method == "tri_hybrid_opt_v2":
                row = optimizer.last_step_evidence["parameters"][1]
                self.assertEqual(row["parameter_rms"], 0)
                self.assertEqual(row["relative_scale"], 0.02 * 0.001)
            a.grad = b.detach().sum(0)[:, None].expand_as(a).clone()
            b.grad = a.detach().sum(1).expand_as(b).clone()
            optimizer.step()
            self.assertGreater((a - initial_a).abs().min().item(), 0)

    def test_v2_schedule_and_exact_ablation_to_original(self):
        parameter = _parameter([[1.0, 2.0], [3.0, 4.0]])
        v2 = make_optimizer(
            "tri_hybrid_opt_v2", [parameter], lr=0.04, weight_decay=0,
            short_window=2, transition_steps=2, record_update_evidence=True,
        )
        expected = 0.0
        for step, observation_weight in enumerate((1.0, 0.5, (1 / 3 + 3**-0.8) / 2, 4**-0.8, 5**-0.8), 1):
            # Axis-free constant square observations make the EMA hand-checkable.
            parameter.grad = torch.full_like(parameter, step)
            expected = observation_weight * step**2 + (1 - observation_weight) * expected
            v2.step()
            row = v2.last_step_evidence["parameters"][0]
            self.assertAlmostEqual(row["beta2"], 1 - observation_weight, places=9)
            torch.testing.assert_close(v2.state[parameter]["row_var"], torch.full((2, 1), expected))

        p, q = _parameter([[0.0, 0.0], [0.0, 0.0]]), _parameter([[0.0, 0.0], [0.0, 0.0]])
        common = dict(lr=0.04, weight_decay=0.2, clip_warmup=2, clip_percentile=35, record_update_evidence=True)
        original = make_optimizer("adafactor_autoclip", [p], **common)
        ablated = make_optimizer(
            "tri_hybrid_opt_v2", [q], short_window=0, transition_steps=0, confidence_strength=0, **common,
        )
        for values in ([[1.0, 2.0], [-3.0, 0.0]], [[0.0, -13.0], [6.0, 5.0]], [[0.0, 0.0], [0.0, 0.0]]):
            p.grad = torch.tensor(values)
            q.grad = p.grad.clone()
            original.step()
            ablated.step()
            torch.testing.assert_close(p, q, atol=0, rtol=0)
            self.assertEqual(original.state["candidate_norm_history"], ablated.state["candidate_norm_history"])

    def test_v2_trend_changes_direction_before_global_post_clip(self):
        parameter = _parameter([[2.0, 2.0], [2.0, 2.0]])
        both = dict(lr=0.1, weight_decay=0.2, confidence_beta=0.5, confidence_strength=1,
                    clip_percentile=0, clip_warmup=2, record_update_evidence=True)
        v2 = make_optimizer("tri_hybrid_opt_v2", [parameter], **both)
        parameter.grad = torch.tensor([[1.0, 1.0], [1.0, -1.0]])
        v2.step()
        factor = 2 / math.sqrt(5)
        first_direction = torch.tensor([[factor**2, factor], [factor, -1.0]])
        expected = 2 * 0.98 - 0.2 * first_direction
        torch.testing.assert_close(parameter, expected)
        first_event = v2.last_step_evidence
        self.assertAlmostEqual(first_event["candidate_delta_norm"], 0.2 * first_direction.norm().item())
        self.assertAlmostEqual(first_event["parameters"][0]["pre_trend_candidate_delta_norm"], 0.4)

        # A larger known starting norm creates a larger proposal on the next
        # step, so the historical threshold must scale the corrected direction.
        with torch.no_grad():
            parameter.copy_(torch.full_like(parameter, 10))
        v2.step()
        next_factor = 4 / math.sqrt(17)
        second_direction = torch.tensor([[next_factor**2, next_factor], [next_factor, -1.0]])
        post_trend_norm = second_direction.norm().item()
        clip = first_event["candidate_delta_norm"] / post_trend_norm
        expected = 10 * 0.98 - clip * second_direction
        torch.testing.assert_close(parameter, expected)
        self.assertAlmostEqual(v2.last_step_evidence["clip_factor"], clip)
        self.assertAlmostEqual(v2.last_step_evidence["candidate_delta_norm"], post_trend_norm, places=6)

        before = parameter.detach().clone()
        parameter.grad.zero_()
        v2.step()
        torch.testing.assert_close(parameter, before * 0.98, atol=0, rtol=0)

    def test_v2_resume_restores_trends_moments_steps_and_autoclip(self):
        weights = _parameter([[1.0, 2.0], [3.0, 4.0]])
        settings = dict(lr=0.08, short_window=2, transition_steps=2, clip_warmup=2, clip_percentile=30)
        uninterrupted = make_optimizer("tri_hybrid_opt_v2", [weights], **settings)
        for gradient in ([[0.0, 3.0], [1.0, -1.0]], [[3.0, -2.0], [-2.0, 1.0]]):
            weights.grad = torch.tensor(gradient)
            uninterrupted.step()
        checkpoint = deepcopy(uninterrupted.state_dict())
        restored_weights = nn.Parameter(weights.detach().clone())
        restored = make_optimizer("tri_hybrid_opt_v2", [restored_weights], **settings)
        restored.load_state_dict(checkpoint)
        for gradient in ([[11.0, 1.0], [-6.0, -8.0]], [[1.0, 2.0], [3.0, -4.0]]):
            weights.grad = torch.tensor(gradient)
            restored_weights.grad = weights.grad.clone()
            uninterrupted.step()
            restored.step()
        torch.testing.assert_close(weights, restored_weights, atol=0, rtol=0)
        self.assertEqual(uninterrupted.state["candidate_norm_history"], restored.state["candidate_norm_history"])


class RealOptimizerStorageTests(unittest.TestCase):
    def test_step_reports_dense_factored_vector_control_and_temporary_bytes(self):
        for method in OPTIMIZER_NAMES:
            with self.subTest(method=method):
                matrix = nn.Parameter(torch.ones(8, 12))
                vector = nn.Parameter(torch.ones(5))
                optimizer = make_optimizer(method, [("matrix", matrix), ("vector", vector)], lr=0.1)
                self.assertEqual(optimizer_state_ledger(optimizer)["persistent_tensor_bytes"], 0)
                for parameter in (matrix, vector):
                    parameter.grad = torch.full_like(parameter, 0.3)
                row = audited_optimizer_step(optimizer)
                calculations = {
                    "adamw_ref": 2 * (8 * 12 + 5) * 4,
                    "adafactor_autoclip": (8 + 12 + 5) * 4,
                    "tri_hybrid_opt": 2 * (8 + 12 + 5) * 4,
                    "tri_hybrid_opt_v2": (2 * (8 + 12) + 5 + 1) * 4,
                }
                self.assertEqual(row["tensor_state_bytes"], calculations[method])
                self.assertEqual(row["persistent_bytes"], row["tensor_state_bytes"] + row["control_bytes"])
                self.assertEqual(row["tensor_control_bytes"], 8 if method == "adamw_ref" else 0)
                self.assertGreater(row["python_control_bytes"], 0)
                self.assertGreaterEqual(row["sampled_peak_temporary_tensor_bytes"], 8 * 12 * 4)
                self.assertEqual(row["parameter_bytes"], (8 * 12 + 5) * 4)
                self.assertEqual(row["gradient_bytes"], (8 * 12 + 5) * 4)

    def test_v2_ledger_counts_aliased_views_once_and_rejects_hidden_storage(self):
        weight = nn.Parameter(torch.ones(8, 12))
        weight.grad = torch.ones_like(weight)
        optimizer = make_optimizer("tri_hybrid_opt_v2", [weight], lr=0.02, record_update_evidence=True)
        clean = audited_optimizer_step(optimizer)
        self.assertEqual(clean["simultaneous_candidate_storage_bytes"], weight.nbytes)
        self.assertGreater(clean["update_evidence"]["applied_candidate_delta_norm"], 0)
        hidden = torch.zeros_like(weight)
        optimizer._extra = hidden.view(-1)[:1]
        handle = optimizer.register_step_post_hook(lambda *args: hidden[-1, :1])
        try:
            ledger = optimizer_state_ledger(optimizer, include_details=True)
            self.assertIsNone(ledger["simultaneous_candidate_storage_bytes"])
            self.assertNotIn("update_evidence", ledger)
            self.assertEqual(ledger["persistent_tensor_bytes"] - clean["persistent_tensor_bytes"], hidden.nbytes)
            with self.assertRaisesRegex(AssertionError, "persistent tensor bytes"):
                assert_no_dense_matrix_state(optimizer, ledger=ledger)
        finally:
            handle.remove()


if __name__ == "__main__":
    unittest.main()
