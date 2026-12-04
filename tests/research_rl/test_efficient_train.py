"""CPU checks for fused SwiGLU and activation-only expert routing."""

from __future__ import annotations

import copy
import os
from pathlib import Path
import unittest

import torch
from torch import nn

from research_rl.models import efficient_ffn
from research_rl.models.efficient_ffn import FusedSwiGLUMLP


PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
MAX_ERROR = 1e-5


def setUpModule():
    global original_threads
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(original_threads)


class TinySwiGLU(nn.Module):
    def __init__(self, *, bias=True):
        super().__init__()
        self.gate_proj = nn.Linear(7, 13, bias=bias)
        self.up_proj = nn.Linear(7, 13, bias=bias)
        self.down_proj = nn.Linear(13, 7, bias=bias)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def _tensor_bytes(tensor):
    return tensor.detach().contiguous().view(torch.uint8)


def _layer_zero_assets():
    hubs = [Path.home() / ".cache" / "huggingface" / "hub"]
    if hf_home := os.getenv("HF_HOME"):
        hubs.insert(0, Path(hf_home).expanduser() / "hub")
    if hub := os.getenv("HF_HUB_CACHE") or os.getenv("HUGGINGFACE_HUB_CACHE"):
        hubs.insert(0, Path(hub).expanduser())
    for hub in dict.fromkeys(hubs):
        model_dir = hub / "models--Qwen--Qwen3.5-0.8B"
        for snapshot in sorted((model_dir / "snapshots").glob("*")):
            shards = sorted(path for path in snapshot.glob("*.safetensors") if path.is_file())
            if shards:
                yield shards


class FusionTests(unittest.TestCase):
    def assert_absolute_error(self, actual, expected, name):
        self.assertEqual(actual.device.type, "cpu")
        self.assertEqual(actual.dtype, torch.float32)
        self.assertEqual(actual.shape, expected.shape)
        max_error = (actual.detach() - expected.detach()).abs().max().item()
        self.assertLess(max_error, MAX_ERROR, name)
        return max_error

    def check_fusion(self, original, input_tensor):
        fused = FusedSwiGLUMLP.from_mlp(original)
        unfused = fused.to_unfused()
        ref_params = dict(original.named_parameters())
        split_params = dict(unfused.named_parameters())
        self.assertEqual(set(split_params), set(ref_params))
        for name, expected in ref_params.items():
            self.assertTrue(torch.equal(_tensor_bytes(split_params[name]), _tensor_bytes(expected)), name)

        repacked = FusedSwiGLUMLP.from_mlp(unfused)
        repacked_params = dict(repacked.named_parameters())
        self.assertEqual(set(dict(fused.named_parameters())), set(repacked_params))
        for name, parameter in fused.named_parameters():
            reloaded = repacked_params[name]
            self.assertTrue(torch.equal(_tensor_bytes(parameter), _tensor_bytes(reloaded)), name)
        errors = {}
        reference_input = input_tensor.detach().clone().requires_grad_()
        fused_input = input_tensor.detach().clone().requires_grad_()
        expected = original(reference_input)
        actual = fused(fused_input)
        errors["output"] = self.assert_absolute_error(actual, expected, "output")
        with torch.no_grad():
            self.assert_absolute_error(unfused(input_tensor), expected, "unfused output")
            self.assert_absolute_error(repacked(input_tensor), actual, "repacked output")

        upstream = torch.randn(expected.shape, generator=torch.Generator().manual_seed(307))
        expected.backward(upstream)
        actual.backward(upstream)
        errors["input.grad"] = self.assert_absolute_error(fused_input.grad, reference_input.grad, "input.grad")
        errors.update(self.check_parameter_gradients(fused, original))
        return errors

    def check_parameter_gradients(self, fused, original):
        errors = {}
        split_weights = fused.gate_up_proj.weight.grad.chunk(2, dim=0)
        for name, grad in zip(PROJECTIONS[:2], split_weights, strict=True):
            key = name + ".weight.grad"
            errors[key] = self.assert_absolute_error(grad, getattr(original, name).weight.grad, key)
        if original.gate_proj.bias is not None:
            split_biases = fused.gate_up_proj.bias.grad.chunk(2, dim=0)
            for name, grad in zip(PROJECTIONS[:2], split_biases, strict=True):
                key = name + ".bias.grad"
                errors[key] = self.assert_absolute_error(grad, getattr(original, name).bias.grad, key)
        key = "down_proj.weight.grad"
        errors[key] = self.assert_absolute_error(fused.down_proj.weight.grad, original.down_proj.weight.grad, key)
        if original.down_proj.bias is not None:
            key = "down_proj.bias.grad"
            errors[key] = self.assert_absolute_error(fused.down_proj.bias.grad, original.down_proj.bias.grad, key)
        return errors

    def test_cpu_fp32_biased_and_biasless_round_trip_and_gradients(self):
        generator = torch.Generator().manual_seed(306)
        for bias in (False, True):
            with self.subTest(bias=bias), torch.random.fork_rng(devices=[]):
                torch.manual_seed(305)
                errors = self.check_fusion(TinySwiGLU(bias=bias), torch.randn(2, 3, 7, generator=generator))
                print(f"CPU FP32 tiny, bias={bias}: {errors}", flush=True)

    def test_from_mlp_rejects_incompatible_projection_dimensions(self):
        original = TinySwiGLU()
        original.up_proj = nn.Linear(7, 12)
        with self.assertRaises(ValueError):
            FusedSwiGLUMLP.from_mlp(original)

    def test_real_cached_qwen3_5_layer_zero_cpu_fp32(self):
        assets = list(_layer_zero_assets())
        if not assets:
            self.skipTest("No local Hugging Face Qwen3.5-0.8B safetensors snapshot")

        from safetensors import safe_open
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5MLP

        prefix = "model.language_model.layers.0.mlp."
        keys = {prefix + name + ".weight": name + ".weight" for name in PROJECTIONS}
        for shards in assets:
            weights = {}
            for shard in shards:
                with safe_open(str(shard), framework="pt", device="cpu") as reader:
                    shard_keys = set(reader.keys())
                    for key, name in keys.items():
                        if key in shard_keys:
                            weights[name] = reader.get_tensor(key)
            if set(weights) == set(keys.values()):
                break
        else:
            self.skipTest("Local Qwen3.5-0.8B snapshots lack the three layer-zero FFN weights")

        self.assertEqual(weights["gate_proj.weight"].shape, (3584, 1024))
        self.assertEqual(weights["up_proj.weight"].shape, (3584, 1024))
        self.assertEqual(weights["down_proj.weight"].shape, (1024, 3584))
        config = Qwen3_5TextConfig(hidden_size=1024, intermediate_size=3584, hidden_act="silu")
        with torch.device("meta"):
            original = Qwen3_5MLP(config, intermediate_size=config.intermediate_size)
        original.load_state_dict({name: weight.float() for name, weight in weights.items()}, assign=True)
        input_tensor = torch.randn(2, 3, 1024, generator=torch.Generator().manual_seed(308)) * 0.2
        errors = self.check_fusion(original, input_tensor)
        print(
            f"Cached Qwen3.5-0.8B layer 0, 1024/3584, "
            f"{weights['gate_proj.weight'].dtype} checkpoint to CPU FP32: {errors}",
            flush=True,
        )


class RouterTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(401)
            self.base = nn.Linear(4, 4)
            self.original = copy.deepcopy(self.base)
            self.experts = [nn.Linear(4, 4), nn.Linear(4, 4)]
        self.axes = torch.eye(4)
        prototypes = self.axes.reshape(2, 2, 4) * torch.tensor([[5.0, 0.2], [2.0, 3.0]])[..., None]
        self.router = efficient_ffn.CrestMarginExpertRouter(
            self.base, self.experts, prototypes, min_similarity=0.5, margin=0.1,
        )

    def test_route_similarity_margin_and_fallback(self):
        a, b, c, d = self.axes
        x = torch.stack((a, b, a + b, c, d, a + c, a + 0.92 * c, a - 2.0 * b - c - d, torch.zeros_like(a)))
        expected_routes = torch.tensor([0, 0, 0, 1, 1, -1, -1, -1, -1])
        torch.testing.assert_close(self.router.route(x), expected_routes, rtol=0, atol=0)
        output = self.router(x)
        self.assertTrue(torch.equal(output[5:], self.original(x[5:])))
        torch.testing.assert_close(output[:3], self.experts[0](x[:3]), rtol=0, atol=1e-7)
        torch.testing.assert_close(output[3:5], self.experts[1](x[3:5]), rtol=0, atol=1e-7)

    def test_metadata_cannot_change_output_and_task_id_is_rejected(self):
        x = self.axes.clone()
        record = {"x": x, "task_id": 0, "metadata": {"provider": "third-party", "expert_hint": 0}}
        expected = self.router(record["x"])
        record["task_id"] = 1
        record["metadata"]["expert_hint"] = 1
        self.assertTrue(torch.equal(self.router(record["x"]), expected))
        record.pop("metadata")
        task_id = record.pop("task_id")
        self.assertTrue(torch.equal(self.router(**record), expected))
        with self.assertRaises(TypeError):
            self.router(x, task_id=task_id)

    def test_optimizer_changes_only_the_active_expert_and_preserves_old_outputs(self):
        backbone_before = efficient_ffn.backbone_snapshot(self.base)
        params_before = {
            name: _tensor_bytes(param).clone() for name, param in self.router.named_parameters()
        }
        active_ids = {id(param) for param in self.experts[0].parameters()}
        active_names = {
            name for name, param in self.router.named_parameters() if id(param) in active_ids
        }
        self.assertEqual(len(active_names), 2)
        old_x = -self.axes
        old_expected = self.original(old_x).detach()
        self.assertTrue(torch.equal(self.router(old_x), old_expected))
        training_x = torch.cat((self.axes[:2], old_x[:2]))
        self.assertEqual(self.router.route(training_x).tolist(), [0, 0, -1, -1])

        optimizer = torch.optim.AdamW(self.router.parameters(), lr=0.02, weight_decay=0.1)
        optimizer.zero_grad(set_to_none=True)
        self.router(training_x).square().mean().backward()
        for name, param in self.router.named_parameters():
            self.assertEqual(param.grad is not None, name in active_names, name)
        optimizer.step()

        self.assertTrue(efficient_ffn.check_backbone_unchanged(self.base, backbone_before))
        changed = {
            name for name, param in self.router.named_parameters()
            if not torch.equal(_tensor_bytes(param), params_before[name])
        }
        self.assertEqual(changed, active_names)
        self.assertTrue(torch.equal(self.router(old_x), old_expected))
        print(f"AdamW changed exactly {sorted(changed)}; 4 old rows matched elementwise", flush=True)

    def test_backbone_snapshot_detects_signed_zero_and_one_bit_mutations(self):
        with torch.no_grad():
            self.base.weight[0, 0] = 0.0
            self.base.weight[0, 1] = 1.0
        snapshot = efficient_ffn.backbone_snapshot(self.base)
        baseline = self.base.weight.detach().clone()
        self.assertTrue(efficient_ffn.check_backbone_unchanged(self.base, snapshot))
        with torch.no_grad():
            self.base.weight[0, 0] = -0.0
        self.assertTrue(torch.equal(self.base.weight, baseline))
        self.assertFalse(efficient_ffn.check_backbone_unchanged(self.base, snapshot))
        with torch.no_grad():
            self.base.weight[0, 0] = 0.0
        self.assertTrue(efficient_ffn.check_backbone_unchanged(self.base, snapshot))
        with torch.no_grad():
            self.base.weight.view(torch.int32)[0, 1].bitwise_xor_(1)
        self.assertFalse(efficient_ffn.check_backbone_unchanged(self.base, snapshot))
