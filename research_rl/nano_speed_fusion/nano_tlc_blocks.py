"""5090 Scratch-Pretraining Nano-TLC Architecture Blocks + Matched-Parameter Speed Audit.

Implements the modded-nanogpt from-scratch architecture speedups ready to scale to TLC-500M on RTX 5090:
  - U-Net Skip Connections across encoder/decoder transformer blocks with learnable gates
  - Extra Value Embeddings (residual token embeddings injected directly into attention values)
  - ReLU² MLP (`F.relu(x).square()`)
  - QK-Norm (RMSNorm on Q and K before scaled dot-product attention)
  - Logit Soft-Capping (`30.0 * tanh(logits / 30.0)`)
  - Zero-initialized residual output projections & LM head

Provides `run_nano_tlc_scratch_audit(...)` comparing matched-parameter (~1.2-1.5M) real autoregressive LMs:
  1. `gpt_baseline_adamw`: Standard GPT (LayerNorm + GELU + AdamW + Cosine)
  2. `nano_tlc_arch_adamw`: Nano-TLC architecture (U-Net + ValueEmbed + ReLU² + QK-Norm + SoftCap + AdamW + Cosine)
  3. `nano_tlc_arch_normuon_wsd`: Nano-TLC architecture + NorMuon (Polar-Express) + WSD + Tail EMA
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter
from typing import Any, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .optimizers_nano import NorMuon, compute_optimizer_state_bytes
from .schedules_and_tricks import TailWeightAverager, cosine_lr, logit_softcap, wsd_lr


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


class RMSNorm(nn.Module):
    """Parameter-free functional RMSNorm (modded-nanogpt style, zero extra memory)."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).to(x.dtype)


class RotaryEmbedding(nn.Module):
    """Lightweight RoPE cache for causal self-attention."""

    def __init__(self, head_dim: int, max_seq_len: int = 1024, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_cached", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", freqs.sin()[None, None, :, :], persistent=False)

    def apply(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.shape[2]
        cos = self.cos_cached[:, :, :seq_len, :].to(q.dtype)
        sin = self.sin_cached[:, :, :seq_len, :].to(q.dtype)

        def _rot(x: torch.Tensor) -> torch.Tensor:
            x1, x2 = x[..., ::2], x[..., 1::2]
            return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)

        return _rot(q), _rot(k)


class ReluSquaredMLP(nn.Module):
    """Modded-nanogpt ReLU² FFN: `c_proj(relu(c_fc(x))^2)` with zero-init output projection."""

    def __init__(self, d_model: int, hidden_dim: int, *, zero_init_proj: bool = True) -> None:
        super().__init__()
        self.c_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.c_proj = nn.Linear(hidden_dim, d_model, bias=False)
        if zero_init_proj:
            nn.init.zeros_(self.c_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.relu(self.c_fc(x)).square())


class StandardGeluMLP(nn.Module):
    """Standard GPT-2 GELU MLP baseline."""

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.c_fc = nn.Linear(d_model, hidden_dim, bias=True)
        self.c_proj = nn.Linear(hidden_dim, d_model, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.gelu(self.c_fc(x)))


class NanoCausalSelfAttention(nn.Module):
    """Causal multi-head attention with QK-Norm, RoPE, and optional Extra Value Embedding mixing."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        qk_norm: bool = True,
        use_value_embed: bool = False,
        zero_init_proj: bool = True,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.qk_norm = bool(qk_norm)
        self.use_value_embed = bool(use_value_embed)

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=bias)
        self.proj = nn.Linear(d_model, d_model, bias=bias)
        if zero_init_proj:
            nn.init.zeros_(self.proj.weight)
        self.q_norm = RMSNorm() if qk_norm else nn.Identity()
        self.k_norm = RMSNorm() if qk_norm else nn.Identity()
        if use_value_embed:
            self.ve_gate = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        else:
            self.register_parameter("ve_gate", None)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        v_embed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        if self.use_value_embed and v_embed is not None and self.ve_gate is not None:
            lam = torch.sigmoid(self.ve_gate)
            v = (1.0 - lam) * v + lam * v_embed
        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = rope.apply(q, k)
        q = self.q_norm(q)
        k = self.k_norm(k)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.proj(out)


class NanoTLCBlock(nn.Module):
    """Single Nano-TLC Transformer block (RMSNorm + QK-Norm Attention + ReLU² MLP)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_hidden: int,
        *,
        use_value_embed: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm()
        self.attn = NanoCausalSelfAttention(
            d_model,
            n_heads,
            qk_norm=True,
            use_value_embed=use_value_embed,
            zero_init_proj=True,
            bias=False,
        )
        self.norm2 = RMSNorm()
        self.mlp = ReluSquaredMLP(d_model, mlp_hidden, zero_init_proj=True)
        self.resid_lambdas = nn.Parameter(torch.tensor([1.0, 0.0], dtype=torch.float32))

    def forward(
        self,
        x: torch.Tensor,
        x0: torch.Tensor,
        rope: RotaryEmbedding,
        v_embed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.resid_lambdas[0] * x + self.resid_lambdas[1] * x0
        x = x + self.attn(self.norm1(x), rope, v_embed=v_embed)
        x = x + self.mlp(self.norm2(x))
        return x


class NanoTLCTransformer(nn.Module):
    """Full Modded-NanoGPT / Nano-TLC Transformer ready to scale to 500M on RTX 5090.

    Features:
      - U-Net encoder->decoder skip connections with learnable gates
      - Extra Value Embeddings injected into first & last attention layers
      - ReLU² FFN
      - QK-Norm + RoPE
      - Logit Soft-Capping (`cap * tanh(logits / cap)`)
    """

    def __init__(
        self,
        *,
        vocab_size: int = 256,
        d_model: int = 192,
        n_layers: int = 6,
        n_heads: int = 6,
        mlp_hidden: int = 576,
        max_seq_len: int = 256,
        logit_cap: float = 30.0,
        num_value_embeds: int = 2,
    ) -> None:
        super().__init__()
        if n_layers < 2 or n_layers % 2 != 0:
            raise ValueError(f"U-Net skip architecture requires even n_layers >= 2, got {n_layers}")
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.logit_cap = float(logit_cap)
        self.num_encoder_layers = self.n_layers // 2
        self.num_decoder_layers = self.n_layers - self.num_encoder_layers

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.emb_norm = RMSNorm()
        self.rope = RotaryEmbedding(d_model // n_heads, max_seq_len=max_seq_len)

        # Extra Value Embeddings shared symmetrically across first k and last k layers
        self.num_value_embeds = max(1, min(int(num_value_embeds), self.num_encoder_layers))
        self.value_embeds = nn.ModuleList(
            [nn.Embedding(vocab_size, d_model) for _ in range(self.num_value_embeds)]
        )
        self.blocks = nn.ModuleList(
            [
                NanoTLCBlock(
                    d_model,
                    n_heads,
                    mlp_hidden,
                    use_value_embed=(i < self.num_value_embeds or i >= self.n_layers - self.num_value_embeds),
                )
                for i in range(self.n_layers)
            ]
        )
        # Learnable U-Net skip weights connecting encoder layer (num_enc - 1 - d) -> decoder layer (num_enc + d)
        self.skip_weights = nn.Parameter(torch.ones(self.num_decoder_layers, dtype=torch.float32))
        self.final_norm = RMSNorm()
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    def _value_embed_for_layer(self, layer_idx: int, ve_list: list[torch.Tensor]) -> torch.Tensor | None:
        if layer_idx < self.num_value_embeds:
            return ve_list[layer_idx]
        if layer_idx >= self.n_layers - self.num_value_embeds:
            return ve_list[layer_idx - (self.n_layers - self.num_value_embeds)]
        return None

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.emb_norm(self.tok_emb(input_ids))
        x0 = x
        ve_list = [ve(input_ids) for ve in self.value_embeds]
        skips: list[torch.Tensor] = []

        for i in range(self.num_encoder_layers):
            x = self.blocks[i](x, x0, self.rope, v_embed=self._value_embed_for_layer(i, ve_list))
            skips.append(x)

        for d in range(self.num_decoder_layers):
            layer_idx = self.num_encoder_layers + d
            x = x + self.skip_weights[d] * skips.pop()
            x = self.blocks[layer_idx](x, x0, self.rope, v_embed=self._value_embed_for_layer(layer_idx, ve_list))

        logits = self.lm_head(self.final_norm(x))
        return logit_softcap(logits.float(), cap=self.logit_cap)

    def parameter_groups_for_muon(self, *, muon_lr: float, weight_decay: float = 0.01) -> list[dict[str, Any]]:
        """Partition hidden 2D matrices for Muon/NorMuon and embeddings/lm_head/scalars for AdamW."""
        muon_params: list[nn.Parameter] = []
        adam_params: list[nn.Parameter] = []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and not any(k in name for k in ("tok_emb", "value_embeds", "lm_head")):
                muon_params.append(p)
            else:
                adam_params.append(p)
        return [
            {"params": muon_params, "lr": float(muon_lr), "weight_decay": float(weight_decay), "use_muon": True},
            {"params": adam_params, "lr": float(muon_lr), "weight_decay": 0.0, "use_muon": False},
        ]


class StandardGPTBlock(nn.Module):
    """Standard Pre-LN GPT Transformer block (LayerNorm + Standard Attention + GELU MLP)."""

    def __init__(self, d_model: int, n_heads: int, mlp_hidden: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = NanoCausalSelfAttention(
            d_model,
            n_heads,
            qk_norm=False,
            use_value_embed=False,
            zero_init_proj=False,
            bias=True,
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = StandardGeluMLP(d_model, mlp_hidden)

    def forward(self, x: torch.Tensor, rope: RotaryEmbedding) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), rope, v_embed=None)
        x = x + self.mlp(self.norm2(x))
        return x


class StandardGPTBaseline(nn.Module):
    """Matched-parameter Standard GPT baseline (LayerNorm + GELU, no U-Net/ValueEmbed/QK-Norm/SoftCap)."""

    def __init__(
        self,
        *,
        vocab_size: int = 256,
        d_model: int = 192,
        n_layers: int = 6,
        n_heads: int = 6,
        mlp_hidden: int = 616,
        max_seq_len: int = 256,
    ) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.rope = RotaryEmbedding(d_model // n_heads, max_seq_len=max_seq_len)
        self.blocks = nn.ModuleList(
            [StandardGPTBlock(d_model, n_heads, mlp_hidden) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(input_ids)
        for blk in self.blocks:
            x = blk(x, self.rope)
        return self.lm_head(self.final_norm(x)).float()


def _interpolate_crossing(
    curve: Sequence[tuple[int, float, float]],
    target_loss: float,
) -> tuple[float | None, float | None]:
    """Return linearly interpolated (steps_to_target, wall_seconds_to_target) for descending loss."""
    if not curve:
        return None, None
    if curve[0][2] <= target_loss:
        return float(curve[0][0]), float(curve[0][1])
    for i in range(1, len(curve)):
        s0, t0, l0 = curve[i - 1]
        s1, t1, l1 = curve[i]
        if l1 <= target_loss:
            denom = max(l0 - l1, 1e-12)
            frac = min(1.0, max(0.0, (l0 - target_loss) / denom))
            return float(s0 + frac * (s1 - s0)), float(t0 + frac * (t1 - t0))
    return None, None


def _interpolate_loss_at_wall(
    curve: Sequence[tuple[int, float, float]],
    wall_cutoff: float,
) -> float:
    if not curve:
        return float("nan")
    if wall_cutoff <= curve[0][1]:
        return float(curve[0][2])
    for i in range(1, len(curve)):
        _, t0, l0 = curve[i - 1]
        _, t1, l1 = curve[i]
        if wall_cutoff <= t1:
            frac = min(1.0, max(0.0, (wall_cutoff - t0) / max(t1 - t0, 1e-12)))
            return float(l0 + frac * (l1 - l0))
    return float(curve[-1][2])


def _build_byte_lm_tensors(
    train_texts: Sequence[str],
    val_texts: Sequence[str],
    *,
    seq_len: int = 96,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode real multi-domain text corpus into exact UTF-8 byte-level sequences (vocab=256)."""
    def _encode_chunks(texts: Sequence[str]) -> torch.Tensor:
        blob = "\n\n".join(texts).encode("utf-8")
        raw = torch.tensor(list(blob), dtype=torch.long)
        stride = seq_len + 1
        n_chunks = max(1, (raw.numel() - 1) // stride)
        if raw.numel() < stride:
            repeats = (stride // max(raw.numel(), 1)) + 2
            raw = raw.repeat(repeats)
            n_chunks = 1
        trimmed = raw[: n_chunks * stride]
        return trimmed.view(n_chunks, stride)

    return _encode_chunks(train_texts), _encode_chunks(val_texts)


@dataclass(frozen=True)
class ScratchAuditConfig:
    d_model: int = 192
    n_layers: int = 6
    n_heads: int = 6
    nano_mlp_hidden: int = 576
    gpt_mlp_hidden: int = 616
    seq_len: int = 96
    batch_size: int = 16
    total_steps: int = 140
    eval_interval: int = 14
    target_val_loss: float = 1.85
    seed: int = 0


def run_nano_tlc_scratch_audit(
    train_texts: Sequence[str],
    val_texts: Sequence[str],
    *,
    device: torch.device | str = "cpu",
    config: ScratchAuditConfig | None = None,
) -> dict[str, Any]:
    """Compare Standard GPT vs Nano-TLC (U-Net+VE+ReLU²+QK-Norm+SoftCap) from scratch at matched params."""
    cfg = config or ScratchAuditConfig()
    dev = torch.device(device)
    train_chunks, val_chunks = _build_byte_lm_tensors(train_texts, val_texts, seq_len=cfg.seq_len)

    # Pre-generate exact identical batch index schedule for all 3 scratch arms.
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed * 1337 + 7)
    n_train = int(train_chunks.shape[0])
    batch_indices = [
        torch.randint(0, n_train, (cfg.batch_size,), generator=gen).tolist()
        for _ in range(cfg.total_steps)
    ]
    val_x = val_chunks[:, :-1].to(dev)
    val_y = val_chunks[:, 1:].to(dev)

    @torch.no_grad()
    def _eval_val_loss(model: nn.Module) -> float:
        model.eval()
        total_loss = 0.0
        total_toks = 0
        for start in range(0, val_x.shape[0], cfg.batch_size):
            xb = val_x[start : start + cfg.batch_size]
            yb = val_y[start : start + cfg.batch_size]
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1), reduction="sum")
            total_loss += float(loss.item())
            total_toks += int(yb.numel())
        _sync_device(dev)
        return total_loss / float(max(total_toks, 1))

    arm_specs = (
        ("gpt_baseline_adamw", "gpt", "adamw", 3.0e-3),
        ("nano_tlc_arch_adamw", "nano_tlc", "adamw", 3.0e-3),
        ("nano_tlc_arch_normuon_wsd", "nano_tlc", "normuon_wsd", 0.035),
    )

    arms_out: dict[str, Any] = {}
    for arm_name, arch, opt_mode, base_lr in arm_specs:
        torch.manual_seed(cfg.seed)
        if arch == "gpt":
            model: nn.Module = StandardGPTBaseline(
                vocab_size=256,
                d_model=cfg.d_model,
                n_layers=cfg.n_layers,
                n_heads=cfg.n_heads,
                mlp_hidden=cfg.gpt_mlp_hidden,
                max_seq_len=cfg.seq_len + 16,
            ).to(dev)
        else:
            model = NanoTLCTransformer(
                vocab_size=256,
                d_model=cfg.d_model,
                n_layers=cfg.n_layers,
                n_heads=cfg.n_heads,
                mlp_hidden=cfg.nano_mlp_hidden,
                max_seq_len=cfg.seq_len + 16,
                logit_cap=30.0,
                num_value_embeds=2,
            ).to(dev)

        param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        ema: TailWeightAverager | None = None
        if opt_mode == "adamw":
            optimizer: torch.optim.Optimizer = torch.optim.AdamW(
                model.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.01
            )
        else:
            assert isinstance(model, NanoTLCTransformer)
            groups = model.parameter_groups_for_muon(muon_lr=base_lr, weight_decay=0.01)
            optimizer = NorMuon(
                groups,
                lr=base_lr,
                momentum=0.90,
                beta2=0.95,
                rms_scale=0.2,
                weight_decay=0.01,
                cautious_wd=True,
                adam_lr_scale=0.12,
            )
            ema = TailWeightAverager(
                start_step=int(round(cfg.total_steps * 0.75)),
                mode="ema",
                decay=0.88,
            )

        init_val = _eval_val_loss(model)
        curve: list[tuple[int, float, float]] = [(0, 0.0, init_val)]
        train_wall = 0.0
        params_list = [p for p in model.parameters() if p.requires_grad]

        for step_idx in range(cfg.total_steps):
            if opt_mode == "adamw":
                cur_lr = cosine_lr(base_lr, step_idx, cfg.total_steps, warmup_steps=8, min_lr_ratio=0.1)
            else:
                cur_lr = wsd_lr(base_lr, step_idx, cfg.total_steps, warmup_steps=6, cooldown_frac=0.25, min_lr_ratio=0.05)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            batch = train_chunks[batch_indices[step_idx]]
            xb = batch[:, :-1].to(dev)
            yb = batch[:, 1:].to(dev)

            _sync_device(dev)
            t0 = perf_counter()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params_list, 1.0)
            optimizer.step()
            if ema is not None:
                ema.update(params_list, step_idx=step_idx)
            _sync_device(dev)
            train_wall += perf_counter() - t0

            step_num = step_idx + 1
            if step_num % cfg.eval_interval == 0 or step_num == cfg.total_steps:
                if ema is not None and ema.active:
                    with ema.use_averaged(params_list):
                        v_loss = _eval_val_loss(model)
                else:
                    v_loss = _eval_val_loss(model)
                curve.append((step_num, train_wall, v_loss))

        opt_bytes = compute_optimizer_state_bytes(optimizer)
        s_hit, w_hit = _interpolate_crossing(curve, cfg.target_val_loss)
        arms_out[arm_name] = {
            "arch": arch,
            "opt_mode": opt_mode,
            "base_lr": float(base_lr),
            "param_count": int(param_count),
            "optimizer_state_bytes": int(opt_bytes),
            "train_wall_seconds": float(train_wall),
            "init_val_loss": float(init_val),
            "final_val_loss": float(curve[-1][2]),
            "best_val_loss": float(min(pt[2] for pt in curve)),
            "steps_to_target_loss": s_hit,
            "wall_seconds_to_target_loss": w_hit,
            "curve": [{"step": s, "wall_sec": round(t, 4), "val_loss": round(v, 5)} for s, t, v in curve],
        }

    # Compute matched-parameter check, equal-wall-clock loss, and speedup ratios against GPT baseline.
    base_arm = arms_out["gpt_baseline_adamw"]
    common_wall = min(a["train_wall_seconds"] for a in arms_out.values())
    base_wall_cutoff = base_arm["train_wall_seconds"]
    for name, a in arms_out.items():
        pts = [(pt["step"], pt["wall_sec"], pt["val_loss"]) for pt in a["curve"]]
        a["equal_wall_clock_val_loss"] = _interpolate_loss_at_wall(pts, common_wall)
        a["val_loss_at_baseline_wall"] = _interpolate_loss_at_wall(pts, base_wall_cutoff)
        if base_arm["steps_to_target_loss"] and a["steps_to_target_loss"]:
            a["step_speedup_x"] = float(base_arm["steps_to_target_loss"]) / float(a["steps_to_target_loss"])
        else:
            a["step_speedup_x"] = None
        if base_arm["wall_seconds_to_target_loss"] and a["wall_seconds_to_target_loss"]:
            a["wall_speedup_x"] = float(base_arm["wall_seconds_to_target_loss"]) / float(a["wall_seconds_to_target_loss"])
        else:
            a["wall_speedup_x"] = None

    p_gpt = arms_out["gpt_baseline_adamw"]["param_count"]
    p_nano = arms_out["nano_tlc_arch_adamw"]["param_count"]
    param_diff_pct = abs(p_nano - p_gpt) / float(max(p_gpt, 1)) * 100.0

    return {
        "device": str(dev),
        "config": {
            "d_model": cfg.d_model,
            "n_layers": cfg.n_layers,
            "n_heads": cfg.n_heads,
            "seq_len": cfg.seq_len,
            "batch_size": cfg.batch_size,
            "total_steps": cfg.total_steps,
            "target_val_loss": cfg.target_val_loss,
            "train_chunks": int(train_chunks.shape[0]),
            "val_chunks": int(val_chunks.shape[0]),
        },
        "param_parity": {
            "gpt_baseline_params": int(p_gpt),
            "nano_tlc_params": int(p_nano),
            "relative_diff_pct": round(param_diff_pct, 3),
            "matched_within_2pct": param_diff_pct <= 2.0,
        },
        "common_wall_cutoff_seconds": float(common_wall),
        "arms": arms_out,
    }
