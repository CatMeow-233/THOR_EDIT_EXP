"""Causal blockwise dynamic evaluation of a separate rank-two output-head adapter."""

from time import perf_counter

import torch
import torch.nn.functional as F

from .guards import ProtocolError
from .pretrained import tensor_sha256


class OutputHeadTTT:
    """LoRA on the tied output head; the pretrained projection and input embedding stay frozen."""

    def __init__(self, hidden_size, vocab_size, *, seed, learning_rate, block_size=16, rank=2):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.down = torch.randn(rank, hidden_size, generator=generator)
        self.down = F.normalize(self.down, dim=1)
        self.up = torch.nn.Parameter(torch.zeros(vocab_size, rank))
        self.learning_rate = learning_rate
        self.block_size = block_size
        self.reset()

    def reset(self):
        with torch.no_grad():
            self.up.zero_()
        self.up.grad = None
        self.updates = 0
        self.trained_tokens = 0
        self.update_seconds = 0.0
        self.gradient_peak_bytes = 0
        self.scratch_peak_bytes = 0
        self.score_seconds = 0.0

    def state_sha256(self):
        return tensor_sha256(self.up)

    def predict(self, logits, hidden, *, retain_graph=False):
        started = perf_counter()
        with torch.set_grad_enabled(retain_graph):
            features = F.linear(hidden.float(), self.down)
            predicted = logits + F.linear(features, self.up)
        self.score_seconds += perf_counter() - started
        self.scratch_peak_bytes = max(self.scratch_peak_bytes,
                                      predicted.numel() * predicted.element_size())
        return predicted

    def learn_arrived(self, predicted, arrived):
        if len(predicted) != len(arrived) or not 0 < len(arrived) <= self.block_size:
            raise ProtocolError("TTT 更新须使用已预测且到达的完整因果块")
        started = perf_counter()
        targets = torch.as_tensor(arrived, dtype=torch.long)
        loss = F.cross_entropy(predicted, targets)
        loss.backward()
        gradient = self.up.grad
        if gradient is None or not gradient.isfinite().all():
            raise ProtocolError("TTT 未产生有效的预训练输出头适配梯度")
        self.gradient_peak_bytes = max(self.gradient_peak_bytes, gradient.numel() * gradient.element_size())
        with torch.no_grad():
            self.up.add_(gradient, alpha=-self.learning_rate)
        self.up.grad = None
        self.trained_tokens += len(arrived)
        self.updates += 1
        self.update_seconds += perf_counter() - started

    def report(self):
        return {
            "trainable_parameter_bytes": self.up.numel() * self.up.element_size(),
            "fixed_down_parameter_bytes": self.down.numel() * self.down.element_size(),
            "gradient_peak_bytes": self.gradient_peak_bytes,
            "materialized_score_tensor_peak_bytes": self.scratch_peak_bytes,
            "optimizer_moment_bytes": 0, "rank": self.up.shape[1], "block_size": self.block_size,
            "learning_rate": self.learning_rate, "backward_and_write_count": self.updates,
            "trained_tokens": self.trained_tokens, "online_update_wall_seconds": self.update_seconds,
            "adapter_score_wall_seconds": self.score_seconds,
            "fixed_down_sha256": tensor_sha256(self.down), "adapter_sha256": self.state_sha256(),
        }
