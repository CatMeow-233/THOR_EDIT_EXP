"""Block-local feedback and independently calibrated class readouts."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def block_feedback(error: Tensor, feedback_matrix: Tensor, class_mask: Tensor, channel_mask: Tensor) -> Tensor:
    """Send only the active class block's error to the matching expert channels."""
    return ((error * class_mask) @ feedback_matrix) * channel_mask


def audit_feedback(feedback: Tensor, activation_grad: Tensor | None, weight_grads,
                   channel_mask: Tensor, *, active_required: bool = True) -> dict:
    """Check exact zeros on real tensors. A frozen parameter may have no gradient."""
    old_feedback = torch.count_nonzero(feedback[..., ~channel_mask]).item()
    old_activation_grad = (torch.count_nonzero(activation_grad[..., ~channel_mask]).item()
                           if activation_grad is not None else 0)
    old_weight_grad = sum(torch.count_nonzero(grad).item() for grad in weight_grads if grad is not None)
    active_feedback = torch.count_nonzero(feedback[..., channel_mask]).item()
    return {
        "pass": not (old_feedback or old_activation_grad or old_weight_grad)
        and (active_feedback > 0 or not active_required),
        "old_feedback_nonzero": old_feedback,
        "old_activation_grad_nonzero": old_activation_grad,
        "old_weight_grad_nonzero": old_weight_grad,
        "active_feedback_nonzero": active_feedback,
    }


class PartitionedReadout(nn.Module):
    """One independently trained head per class block, with one global logit vector."""

    def __init__(self, hidden_size: int, class_partitions) -> None:
        super().__init__()
        partitions = tuple(tuple(block) for block in class_partitions)
        order = [label for block in partitions for label in block]
        if not partitions or any(not block for block in partitions) or sorted(order) != list(range(len(order))):
            raise ValueError("class partitions must cover contiguous class IDs exactly once")
        self.heads = nn.ModuleList(nn.Linear(hidden_size, len(block)) for block in partitions)
        self.register_buffer("class_order", torch.tensor(order).argsort(), persistent=False)
        self.register_buffer("class_to_partition", torch.tensor([index for index, block in enumerate(partitions)
                                                               for _ in block])[self.class_order], persistent=False)
        self.register_buffer("log_scale", torch.zeros(len(partitions)))
        self.register_buffer("bias", torch.zeros(len(partitions)))

    def raw_logits(self, hidden: Tensor) -> Tensor:
        return torch.cat([head(hidden) for head in self.heads], dim=-1)[..., self.class_order]

    def forward(self, hidden: Tensor) -> Tensor:
        membership = self.class_to_partition
        return self.raw_logits(hidden) * self.log_scale[membership].exp() + self.bias[membership]

    @torch.no_grad()
    def fit_calibration(self, dev_hidden: Tensor, dev_labels: Tensor, *, additive_logits: Tensor | None = None) -> dict:
        """Fit per-partition affine scores from examples held out of head training."""
        membership = self.class_to_partition
        seen = torch.bincount(dev_labels, minlength=len(membership)) > 0
        active = torch.bincount(membership[seen], minlength=len(self.heads)) > 0
        logits = self.raw_logits(dev_hidden)
        residual = torch.zeros_like(logits) if additive_logits is None else additive_logits
        target = F.one_hot(dev_labels, len(membership)).to(dtype=logits.dtype)
        self.log_scale.zero_()
        self.bias.zero_()
        if active.sum() > 1:
            for _ in range(20):
                scaled = logits * self.log_scale[membership].exp()
                scores = (scaled + self.bias[membership] + residual).masked_fill(~seen, -torch.inf)
                error = scores.softmax(dim=-1) - target
                self.bias.scatter_add_(0, membership, -0.45 * error.mean(dim=0))
                self.log_scale.scatter_add_(0, membership, -0.22 * (error * scaled).mean(dim=0))
                self.log_scale.clamp_(-0.7, 1.0)
        return {"rows": int(dev_labels.numel()), "active_heads": int(active.sum()),
                "scales": self.log_scale.exp().tolist(), "offsets": self.bias.tolist()}
