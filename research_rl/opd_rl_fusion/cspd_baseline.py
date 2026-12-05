"""CSPD (Composable Soft Prompt Distillation) lightweight hard baseline for ICML TLC comparisons."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _snapshot_backbone_weights(backbone: nn.Module) -> dict[str, torch.Tensor]:
    return {name: p.detach().to(device="cpu", copy=True) for name, p in backbone.named_parameters()}


def max_backbone_drift(backbone: nn.Module, snapshot: dict[str, torch.Tensor]) -> float:
    """Measure bit-exact max abs drift across all backbone parameters (must be 0.0 for frozen CSPD)."""
    max_diff = 0.0
    for name, p in backbone.named_parameters():
        ref = snapshot[name]
        diff = float((p.detach().to(device="cpu") - ref).abs().max().item())
        if diff > max_diff:
            max_diff = diff
    return max_diff


def _extract_logits(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, dict) and "logits" in output:
        return output["logits"]
    raise TypeError(f"Unsupported backbone forward output type: {type(output)}")


class SoftPromptExpert(nn.Module):
    """Single-domain trainable soft prompt prefix attached to a strictly frozen backbone (CSPD)."""

    def __init__(
        self,
        num_virtual_tokens: int,
        hidden_size: int,
        *,
        domain: str = "default",
        init_std: float = 0.02,
        init_from_embeddings: torch.Tensor | None = None,
        seed: int | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if num_virtual_tokens < 1 or hidden_size < 1:
            raise ValueError("num_virtual_tokens and hidden_size must be positive")
        self.num_virtual_tokens = int(num_virtual_tokens)
        self.hidden_size = int(hidden_size)
        self.domain = str(domain)

        if init_from_embeddings is not None:
            if init_from_embeddings.shape != (self.num_virtual_tokens, self.hidden_size):
                raise ValueError(
                    f"init_from_embeddings shape {tuple(init_from_embeddings.shape)} "
                    f"must equal {(self.num_virtual_tokens, self.hidden_size)}"
                )
            init_tensor = init_from_embeddings.detach().clone().to(dtype=dtype, device=device)
        else:
            gen = torch.Generator(device="cpu")
            if seed is not None:
                gen.manual_seed(int(seed))
            init_tensor = (
                torch.randn((self.num_virtual_tokens, self.hidden_size), generator=gen, dtype=torch.float32) * init_std
            ).to(dtype=dtype, device=device)
        self.soft_prompt = nn.Parameter(init_tensor)

    def prepend_to_embeddings(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Prepend (M, D) soft prompt to (B, T, D) embeddings -> (B, M + T, D) and extend mask."""
        batch_size = int(inputs_embeds.shape[0])
        prefix = self.soft_prompt.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
        prefix_batch = prefix.unsqueeze(0).expand(batch_size, -1, -1)
        combined = torch.cat([prefix_batch, inputs_embeds], dim=1)
        if attention_mask is None:
            return combined, None
        prefix_mask = torch.ones(
            (batch_size, self.num_virtual_tokens),
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        return combined, torch.cat([prefix_mask, attention_mask], dim=1)

    def forward_with_frozen_backbone(
        self,
        backbone: nn.Module,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run frozen backbone with prepended soft prompt and slice logits aligned to real `input_ids`."""
        embed_layer = backbone.get_input_embeddings()
        token_embeds = embed_layer(input_ids)
        combined_embeds, combined_mask = self.prepend_to_embeddings(token_embeds, attention_mask)
        kwargs: dict[str, Any] = {"inputs_embeds": combined_embeds}
        if combined_mask is not None:
            kwargs["attention_mask"] = combined_mask
        out = backbone(**kwargs)
        full_logits = _extract_logits(out)
        # Strip the M virtual-token output positions so returned logits have shape (B, T, V) aligned to input_ids.
        return full_logits[:, self.num_virtual_tokens :, :]


class ComposedSoftPrompt(nn.Module):
    """Zero-retraining inference-time concatenation of multiple independent SoftPromptExperts."""

    def __init__(self, experts: Sequence[SoftPromptExpert], *, freeze: bool = True) -> None:
        super().__init__()
        if not experts:
            raise ValueError("compose_soft_prompts requires at least one SoftPromptExpert")
        hidden = experts[0].hidden_size
        if any(e.hidden_size != hidden for e in experts):
            raise ValueError("All SoftPromptExperts must share identical hidden_size")
        self.domains: tuple[str, ...] = tuple(e.domain for e in experts)
        self.hidden_size: int = hidden
        self.expert_lengths: tuple[int, ...] = tuple(e.num_virtual_tokens for e in experts)
        self.num_virtual_tokens: int = sum(self.expert_lengths)

        ref = experts[0].soft_prompt
        concat = torch.cat(
            [e.soft_prompt.detach().to(device=ref.device, dtype=ref.dtype) for e in experts],
            dim=0,
        ).contiguous()
        self.soft_prompt = nn.Parameter(concat, requires_grad=not freeze)

    def prepend_to_embeddings(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size = int(inputs_embeds.shape[0])
        prefix = self.soft_prompt.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
        prefix_batch = prefix.unsqueeze(0).expand(batch_size, -1, -1)
        combined = torch.cat([prefix_batch, inputs_embeds], dim=1)
        if attention_mask is None:
            return combined, None
        prefix_mask = torch.ones(
            (batch_size, self.num_virtual_tokens),
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        return combined, torch.cat([prefix_mask, attention_mask], dim=1)

    def forward_with_frozen_backbone(
        self,
        backbone: nn.Module,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        embed_layer = backbone.get_input_embeddings()
        token_embeds = embed_layer(input_ids)
        combined_embeds, combined_mask = self.prepend_to_embeddings(token_embeds, attention_mask)
        kwargs: dict[str, Any] = {"inputs_embeds": combined_embeds}
        if combined_mask is not None:
            kwargs["attention_mask"] = combined_mask
        out = backbone(**kwargs)
        full_logits = _extract_logits(out)
        return full_logits[:, self.num_virtual_tokens :, :]


def compose_soft_prompts(
    experts: Sequence[SoftPromptExpert],
    *,
    freeze: bool = True,
) -> ComposedSoftPrompt:
    """Concatenate multiple trained SoftPromptExperts for zero-retraining multi-domain inference."""
    return ComposedSoftPrompt(experts, freeze=freeze)


@dataclass(frozen=True)
class CSPDDistillReport:
    """Training telemetry for single-expert CSPD distillation with bit-exact backbone freeze proof."""

    domain: str
    steps: int
    initial_loss: float
    final_loss: float
    trainable_params: int
    backbone_max_drift: float


def distill_soft_prompt_expert(
    backbone: nn.Module,
    expert: SoftPromptExpert,
    batches: Sequence[dict[str, torch.Tensor]],
    *,
    steps: int = 20,
    lr: float = 5e-2,
    teacher_logits_fn: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor] | None = None,
    max_grad_norm: float = 1.0,
) -> CSPDDistillReport:
    """Distill filtered positive expert trajectories (or teacher logits) into a single SoftPromptExpert.

    Strictly freezes the entire backbone and verifies 0.0 bit-exact backbone weight drift.
    """
    if not batches or steps < 1:
        raise ValueError("batches must be non-empty and steps >= 1")

    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    snapshot = _snapshot_backbone_weights(backbone)

    expert.soft_prompt.requires_grad_(True)
    optimizer = torch.optim.AdamW([expert.soft_prompt], lr=float(lr), weight_decay=0.0)

    losses: list[float] = []
    for step in range(int(steps)):
        batch = batches[step % len(batches)]
        input_ids = batch["input_ids"]
        attn = batch.get("attention_mask")
        resp_mask = batch["response_mask"].to(device=input_ids.device, dtype=torch.float32)

        logits = expert.forward_with_frozen_backbone(backbone, input_ids, attention_mask=attn)
        shifted_logits = logits[:, :-1, :].float()
        targets = input_ids[:, 1:].long()

        if teacher_logits_fn is not None:
            with torch.no_grad():
                t_logits = teacher_logits_fn(input_ids, attn)[:, :-1, :].float()
                p_t = F.softmax(t_logits, dim=-1)
                log_p_t = F.log_softmax(t_logits, dim=-1)
            log_p_s = F.log_softmax(shifted_logits, dim=-1)
            per_tok = (p_t * (log_p_t - log_p_s)).sum(dim=-1)
        else:
            per_tok = F.cross_entropy(
                shifted_logits.reshape(-1, shifted_logits.shape[-1]),
                targets.reshape(-1),
                reduction="none",
            ).reshape(targets.shape)

        loss = (per_tok * resp_mask).sum() / resp_mask.sum().clamp_min(1.0)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([expert.soft_prompt], max_grad_norm)
        optimizer.step()
        losses.append(float(loss.detach().item()))

    drift = max_backbone_drift(backbone, snapshot)
    if drift != 0.0:
        raise RuntimeError(f"Frozen CSPD backbone drifted by {drift}")
    return CSPDDistillReport(
        domain=expert.domain,
        steps=int(steps),
        initial_loss=losses[0],
        final_loss=losses[-1],
        trainable_params=int(expert.soft_prompt.numel()),
        backbone_max_drift=drift,
    )
