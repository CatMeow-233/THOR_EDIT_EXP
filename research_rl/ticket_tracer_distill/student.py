"""CompactStudentLM: standalone pure-PyTorch causal Transformer with factorized tied embeddings, RoPE, RMSNorm, SwiGLU."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class CompactStudentConfig:
    """Configuration for standalone CompactStudentLM (~13.7M params with Qwen3.5 248,320 vocab)."""

    vocab_size: int = 248320
    d_emb: int = 48
    d_model: int = 192
    num_layers: int = 4
    num_heads: int = 6
    mlp_dim: int = 512
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    eos_token_id: int = 248044
    pad_token_id: int = 248044
    stop_token_ids: tuple[int, ...] = (248044,)
    tokenizer_path: str = ""

    def __post_init__(self) -> None:
        if self.d_model % self.num_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by num_heads={self.num_heads}")
        if (self.d_model // self.num_heads) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["stop_token_ids"] = list(self.stop_token_ids)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "CompactStudentConfig":
        payload = dict(data)
        if "stop_token_ids" in payload:
            payload["stop_token_ids"] = tuple(int(x) for x in payload["stop_token_ids"])  # type: ignore[union-attr]
        return cls(**payload)  # type: ignore[arg-type]


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms).to(orig_dtype) * self.weight


def _build_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / float(half)))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # [T, head_dim // 2]
    cos = freqs.cos().to(dtype)
    sin = freqs.sin().to(dtype)
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to [B, H, T, head_dim] using cos/sin [B, 1, T, head_dim//2]."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE and exact KV-cache support."""

    def __init__(self, config: CompactStudentConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.d_model // config.num_heads
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        bsz, seq_len, dim = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, T, D]
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        new_cache = (k, v) if use_cache else None
        total_len = k.shape[2]
        past_len = total_len - seq_len

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B, H, T, S]

        # Causal mask for query positions [past_len .. past_len + seq_len - 1]
        if seq_len > 1:
            q_pos = torch.arange(past_len, past_len + seq_len, device=x.device)[:, None]
            k_pos = torch.arange(total_len, device=x.device)[None, :]
            causal_disallow = k_pos > q_pos
            scores = scores.masked_fill(causal_disallow[None, None, :, :], -1e9)

        if attention_mask is not None:
            # attention_mask: [B, total_len] with 1=valid, 0=pad
            key_disallow = (attention_mask == 0)[:, None, None, :]
            scores = scores.masked_fill(key_disallow, -1e9)

        attn_weights = F.softmax(scores, dim=-1).to(x.dtype)
        context = torch.matmul(attn_weights, v)  # [B, H, T, D]
        context = context.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.o_proj(context), new_cache


class SwiGLUMLP(nn.Module):
    """SwiGLU feedforward block."""

    def __init__(self, d_model: int, mlp_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, mlp_dim, bias=False)
        self.up_proj = nn.Linear(d_model, mlp_dim, bias=False)
        self.down_proj = nn.Linear(mlp_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class StudentTransformerBlock(nn.Module):
    """Pre-RMSNorm causal Transformer block."""

    def __init__(self, config: CompactStudentConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.attn = CausalSelfAttention(config)
        self.mlp_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.mlp = SwiGLUMLP(config.d_model, config.mlp_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        attn_out, new_cache = self.attn(
            self.attn_norm(x), cos, sin,
            attention_mask=attention_mask, past_kv=past_kv, use_cache=use_cache,
        )
        x = x + attn_out
        x = x + self.mlp(self.mlp_norm(x))
        return x, new_cache


@dataclass
class StudentOutput:
    logits: torch.Tensor
    hidden_states: tuple[torch.Tensor, ...] | None = None
    past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None


class CompactStudentLM(nn.Module):
    """Standalone compact causal Transformer LM with factorized tied embeddings."""

    def __init__(self, config: CompactStudentConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_emb)
        self.emb_in_proj = nn.Linear(config.d_emb, config.d_model, bias=False)
        self.blocks = nn.ModuleList([StudentTransformerBlock(config) for _ in range(config.num_layers)])
        self.final_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.emb_out_proj = nn.Linear(config.d_model, config.d_emb, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.emb_in_proj.weight, mean=0.0, std=1.0 / math.sqrt(self.config.d_emb))
        nn.init.normal_(self.emb_out_proj.weight, mean=0.0, std=1.0 / math.sqrt(self.config.d_model))
        resid_scale = 1.0 / math.sqrt(2.0 * self.config.num_layers)
        for block in self.blocks:
            for mod in (block.attn.q_proj, block.attn.k_proj, block.attn.v_proj, block.mlp.gate_proj, block.mlp.up_proj):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
            for mod in (block.attn.o_proj, block.mlp.down_proj):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02 * resid_scale)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _compute_position_ids(
        self,
        bsz: int,
        seq_len: int,
        attention_mask: torch.Tensor | None,
        past_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        if attention_mask is not None:
            pos = (attention_mask.cumsum(dim=1) - 1).clamp(min=0)
            return pos[:, -seq_len:]
        return torch.arange(past_len, past_len + seq_len, device=device, dtype=torch.long)[None, :].expand(bsz, -1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        position_ids: torch.Tensor | None = None,
        past_key_values: Sequence[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        return_hidden_states: bool = False,
        logits_to_keep: int | torch.Tensor | None = None,
    ) -> StudentOutput:
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        past_len = 0 if past_key_values is None else int(past_key_values[0][0].shape[2])

        if position_ids is None:
            position_ids = self._compute_position_ids(bsz, seq_len, attention_mask, past_len, device)

        max_pos = int(position_ids.max().item()) + 1
        head_dim = self.config.d_model // self.config.num_heads
        cos_table, sin_table = _build_rope_cache(
            max(max_pos, seq_len + past_len),
            head_dim,
            self.config.rope_theta,
            device=device,
            dtype=self.tok_emb.weight.dtype,
        )
        # Gather per-batch position cos/sin: [B, 1, T, head_dim//2]
        cos = cos_table[position_ids].unsqueeze(1)
        sin = sin_table[position_ids].unsqueeze(1)

        h = self.emb_in_proj(self.tok_emb(input_ids))
        hidden_states: list[torch.Tensor] = []
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []

        for idx, block in enumerate(self.blocks):
            layer_past = None if past_key_values is None else past_key_values[idx]
            h, layer_cache = block(
                h, cos, sin,
                attention_mask=attention_mask,
                past_kv=layer_past,
                use_cache=use_cache,
            )
            if return_hidden_states:
                hidden_states.append(h)
            if use_cache and layer_cache is not None:
                new_caches.append(layer_cache)

        h_norm = self.final_norm(h)
        if logits_to_keep is None:
            h_sel = h_norm
        elif isinstance(logits_to_keep, int):
            h_sel = h_norm[:, -logits_to_keep:, :]
        else:
            h_sel = h_norm[:, logits_to_keep, :]

        # Weight-tied factorized output head: [B, T_sel, d_model] -> [B, T_sel, d_emb] -> [B, T_sel, vocab_size]
        emb_out = self.emb_out_proj(h_sel)
        logits = F.linear(emb_out, self.tok_emb.weight)

        return StudentOutput(
            logits=logits,
            hidden_states=tuple(hidden_states) if return_hidden_states else None,
            past_key_values=tuple(new_caches) if use_cache else None,
        )

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: Sequence[Sequence[int]] | torch.Tensor,
        *,
        max_new_tokens: int = 24,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
        use_cache: bool = True,
        eos_token_id: int | None = None,
        stop_token_ids: Sequence[int] | None = None,
    ) -> list[list[int]]:
        """Standalone autoregressive token generation without any teacher dependency."""
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device

        if isinstance(prompt_ids, torch.Tensor):
            if prompt_ids.ndim == 1:
                batch_prompts = [prompt_ids.tolist()]
            else:
                batch_prompts = [row.tolist() for row in prompt_ids]
        else:
            batch_prompts = [list(p) for p in prompt_ids]

        if not batch_prompts or any(len(p) == 0 for p in batch_prompts):
            raise ValueError("generate requires nonempty prompt_ids")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")

        pad = self.config.pad_token_id
        stops = set(self.config.stop_token_ids)
        stops.add(self.config.eos_token_id if eos_token_id is None else int(eos_token_id))
        if stop_token_ids is not None:
            stops.update(int(s) for s in stop_token_ids)

        width = max(len(p) for p in batch_prompts)
        bsz = len(batch_prompts)
        tokens = torch.tensor(
            [[pad] * (width - len(p)) + p for p in batch_prompts],
            dtype=torch.long,
            device=device,
        )
        mask = torch.tensor(
            [[0] * (width - len(p)) + [1] * len(p) for p in batch_prompts],
            dtype=torch.long,
            device=device,
        )

        gen = torch.Generator(device="cpu").manual_seed(seed)
        uniforms = torch.rand((max_new_tokens, bsz, 1), generator=gen).to(device)
        completions: list[list[int]] = [[] for _ in range(bsz)]
        active = [True] * bsz
        cache = None

        try:
            for step in range(max_new_tokens):
                pos = (mask.cumsum(dim=1) - 1).clamp(min=0)
                if use_cache and cache is not None:
                    step_in = tokens[:, -1:]
                    step_pos = pos[:, -1:]
                else:
                    step_in = tokens
                    step_pos = pos

                out = self.forward(
                    step_in,
                    attention_mask=mask,
                    position_ids=step_pos,
                    past_key_values=cache if use_cache else None,
                    use_cache=use_cache,
                    logits_to_keep=1,
                )
                cache = out.past_key_values if use_cache else None
                next_logits = out.logits[:, -1, :].float()

                if temperature <= 0.0:
                    next_ids = next_logits.argmax(dim=-1)
                else:
                    scaled = next_logits / temperature
                    if top_p < 1.0:
                        ordered, order = scaled.sort(dim=-1, descending=True)
                        probs = ordered.softmax(dim=-1)
                        discard = probs.cumsum(dim=-1) - probs >= top_p
                        probs = probs.masked_fill(discard, 0.0)
                        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                        cdf = probs.cumsum(dim=-1)
                        idx = (cdf <= uniforms[step] * cdf[:, -1:]).sum(dim=-1, keepdim=True)
                        idx = idx.clamp(max=probs.shape[-1] - 1)
                        next_ids = order.gather(-1, idx).squeeze(-1)
                    else:
                        probs = scaled.softmax(dim=-1)
                        cdf = probs.cumsum(dim=-1)
                        idx = (cdf <= uniforms[step] * cdf[:, -1:]).sum(dim=-1, keepdim=True)
                        next_ids = idx.clamp(max=probs.shape[-1] - 1).squeeze(-1)

                emitted = next_ids.tolist()
                for row, tok in enumerate(emitted):
                    if active[row]:
                        completions[row].append(int(tok))
                        if int(tok) in stops:
                            active[row] = False

                if not any(active):
                    break

                active_t = torch.tensor(active, dtype=torch.long, device=device)[:, None]
                step_tok = next_ids[:, None].masked_fill(active_t == 0, pad)
                tokens = torch.cat([tokens, step_tok], dim=1)
                mask = torch.cat([mask, active_t], dim=1)
        finally:
            self.train(was_training)

        return completions

    def save_pretrained(
        self,
        artifact_dir: Path | str,
        *,
        metadata: dict[str, object] | None = None,
    ) -> tuple[Path, Path]:
        """Save standalone student checkpoint (student_model.pt + student_config.json)."""
        out_dir = Path(artifact_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        model_path = out_dir / "student_model.pt"
        cfg_path = out_dir / "student_config.json"

        state = {k: v.detach().cpu() for k, v in self.state_dict().items()}
        torch.save(state, model_path)

        payload = {
            "model_class": "CompactStudentLM",
            "param_count": self.param_count(),
            "config": self.config.to_dict(),
            "metadata": metadata or {},
        }
        cfg_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return model_path, cfg_path

    @classmethod
    def load_pretrained(
        cls,
        artifact_dir: Path | str,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> tuple["CompactStudentLM", CompactStudentConfig, dict[str, object]]:
        """Cold-load standalone CompactStudentLM from disk with zero teacher dependency."""
        in_dir = Path(artifact_dir)
        cfg_path = in_dir / "student_config.json"
        model_path = in_dir / "student_model.pt"
        payload = json.loads(cfg_path.read_text(encoding="utf-8"))
        config = CompactStudentConfig.from_dict(payload["config"])
        model = cls(config)
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.to(device=device, dtype=dtype)
        model.eval()
        return model, config, dict(payload.get("metadata", {}))
