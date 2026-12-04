"""位元組動態分塊骨架 ``DynamicHNetChunker`` 與 ``compute_bits_per_byte``（藍圖第三章「H-Net 管線」）。

管線（最小版本，自己實作，非橋接）：
    輸入位元組 → 位元組嵌入 + 因果卷積編碼 → 動態邊界（相鄰位置餘弦相似度）
    → 區塊向量（區塊內平均）→ 若干層因果 Transformer（在區塊序列上）→ 預測頭（下一個位元組）

    * 動態邊界參考 H-Net 的做法：p_t = ½·(1 − cos(q_t, k_{t−1}))，p_t ≥ 門檻即為新區塊起點；
      第一個位元組永遠是邊界。也可以由呼叫端傳入 ``boundaries``（例如離線的程式碼輔助監督）。
    * 硬邊界不可微；這裡用「直通估計」把邊界機率乘進區塊向量（前向值為 1、梯度流向 p_t），
      讓邊界打分器也收得到梯度。這是最小版本，沒有實作 H-Net 的壓縮比輔助損失與平滑去分塊。
    * 因果性：位元組 t 只看「它所在區塊之前、已經結束的區塊」經主幹處理後的向量，
      再加上自己的因果位元組編碼；不會偷看同一區塊內未來的位元組。
    * 使用 BOS（編號 256）開頭，所以文字的**每一個**原始位元組都會被預測、都有 NLL。

BPB（防碎詞作弊）：
    ``compute_bits_per_byte(總 NLL（nats）, 原始位元組數)`` = 總 NLL / (位元組數 · ln 2)。
    分母永遠是原始 UTF-8 位元組數，不是詞元數、不是字元數。
    ``segment_nll`` 把逐位元組 NLL 依任意切法加總成「每詞元 NLL」：同一個位元組模型下，
    詞元機率就是其位元組條件機率的乘積（連鎖律），所以切得越碎，每詞元 loss 越小，
    但總 NLL 不變，BPB 也不變——這正是用 BPB 防止「切碎刷低 per-token loss」的理由。
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

BOS = 256  # 序列開頭符號（位元組值只有 0～255）


def text_to_bytes(text: str) -> Tensor:
    """把文字轉成 UTF-8 位元組張量（LongTensor）。"""
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.long)


def compute_bits_per_byte(total_nll_nats: float | Tensor, num_bytes: int) -> float:
    """每位元組位元數：總 NLL（自然對數）除以（原始位元組數 × ln 2）。

    ``num_bytes`` 必須是原始 UTF-8 位元組數（例如 ``len(text.encode("utf-8"))``）。
    """
    if isinstance(num_bytes, bool) or not isinstance(num_bytes, int) or num_bytes <= 0:
        raise ValueError("num_bytes 必須是正整數（原始位元組數）")
    total = float(total_nll_nats.detach()) if isinstance(total_nll_nats, Tensor) else float(total_nll_nats)
    if not math.isfinite(total) or total < 0:
        raise ValueError("total_nll_nats 必須是有限非負數")
    return total / (num_bytes * math.log(2.0))


def bits_per_byte_from_segments(segment_nlls: list[float] | Tensor, segments: list[bytes], text: str) -> float:
    """以「詞元」為單位的 NLL 計算 BPB，並檢查詞元正好拼回原文的位元組（不多不少）。"""
    raw = text.encode("utf-8")
    if b"".join(segments) != raw:
        raise ValueError("詞元拼接後不等於原文的 UTF-8 位元組；BPB 的分母必須是原文位元組數")
    total = float(torch.as_tensor(segment_nlls, dtype=torch.float64).sum())
    return compute_bits_per_byte(total, len(raw))


def segment_nll(byte_nll: Tensor, boundaries: Tensor) -> Tensor:
    """把逐位元組 NLL（[T]）依邊界（[T] bool，True 為詞元起點）加總成每詞元 NLL。"""
    if byte_nll.ndim != 1 or boundaries.shape != byte_nll.shape:
        raise ValueError("byte_nll 與 boundaries 必須是同長度的一維張量")
    b = boundaries.clone().bool()
    b[0] = True
    seg_id = torch.cumsum(b.long(), 0) - 1
    out = torch.zeros(int(seg_id[-1]) + 1, dtype=byte_nll.dtype)
    return out.index_add_(0, seg_id, byte_nll)


def boundaries_from_segments(segments: list[bytes]) -> Tensor:
    """把詞元（位元組串）列表轉成逐位元組的邊界遮罩。"""
    flags = []
    for seg in segments:
        if not seg:
            raise ValueError("詞元不可為空")
        flags.extend([True] + [False] * (len(seg) - 1))
    return torch.tensor(flags, dtype=torch.bool)


class _CausalByteEncoder(nn.Module):
    """位元組層的因果編碼：深度可分離因果卷積 + 前饋殘差。"""

    def __init__(self, d: int, kernel: int) -> None:
        super().__init__()
        self.kernel = kernel
        self.conv = nn.Conv1d(d, d, kernel, groups=d)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, h: Tensor) -> Tensor:  # h: [B, T, d]
        x = F.pad(h.transpose(1, 2), (self.kernel - 1, 0))  # 左側補零 → 因果
        h = h + self.conv(x).transpose(1, 2)
        return h + self.ff(h)


class DynamicHNetChunker(nn.Module):
    """位元組輸入的動態分塊前向骨架（最小版 H-Net）。

    參數：
        d_model: 隱藏維度。
        n_layers: 主幹（區塊層級）Transformer 層數。
        n_heads: 注意力頭數。
        boundary_threshold: 邊界機率門檻（越低切得越碎）。
        conv_kernel: 位元組編碼器的因果卷積寬度。
    """

    def __init__(self, d_model: int = 32, n_layers: int = 2, n_heads: int = 2, *,
                 boundary_threshold: float = 0.5, conv_kernel: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.boundary_threshold = float(boundary_threshold)
        self.byte_emb = nn.Embedding(257, d_model)  # 256 個位元組 + BOS
        self.encoder = _CausalByteEncoder(d_model, conv_kernel)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 2 * d_model, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.main = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.chunk_start = nn.Parameter(torch.zeros(d_model))  # 第一個區塊之前的「空脈絡」
        self.ctx_proj = nn.Linear(d_model, d_model)
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 256)

    def boundary_probs(self, h: Tensor) -> Tensor:
        """p_t = ½(1 − cos(q_t, k_{t−1}))；p_0 = 1。h: [B, T, d] → [B, T]。"""
        q = F.normalize(self.q_proj(h[:, 1:]), dim=-1)
        k = F.normalize(self.k_proj(h[:, :-1]), dim=-1)
        p = 0.5 * (1.0 - (q * k).sum(-1))
        return torch.cat([torch.ones_like(h[:, :1, 0]), p], dim=1).clamp(0.0, 1.0)

    def forward(self, byte_ids: Tensor, boundaries: Tensor | None = None) -> dict:
        """byte_ids: [B, T] 的模型輸入（通常是 BOS + 文字位元組[:-1]）。

        回傳 ``logits``（[B, T, 256]，位置 t 預測下一個位元組）、``boundaries``、
        ``boundary_probs``、``n_chunks``（每列的區塊數）。
        """
        if byte_ids.ndim != 2:
            raise ValueError("byte_ids 必須是 [B, T]")
        bsz, length = byte_ids.shape
        h = self.encoder(self.byte_emb(byte_ids))  # [B, T, d]（因果）
        probs = self.boundary_probs(h)
        if boundaries is None:
            bnd = probs >= self.boundary_threshold
        else:
            if boundaries.shape != byte_ids.shape:
                raise ValueError("boundaries 形狀必須和 byte_ids 相同")
            bnd = boundaries.bool().clone()
        bnd[:, 0] = True
        chunk_id = torch.cumsum(bnd.long(), dim=1) - 1  # [B, T]
        n_chunks = chunk_id[:, -1] + 1
        c_max = int(n_chunks.max())

        # 區塊向量：區塊內平均（index_add 再除以長度）
        flat_id = (chunk_id + torch.arange(bsz).unsqueeze(1) * c_max).reshape(-1)
        sums = torch.zeros(bsz * c_max, self.d_model, dtype=h.dtype).index_add_(0, flat_id, h.reshape(-1, self.d_model))
        counts = torch.zeros(bsz * c_max, dtype=h.dtype).index_add_(0, flat_id, torch.ones(bsz * length, dtype=h.dtype))
        chunks = (sums / counts.clamp_min(1).unsqueeze(-1)).reshape(bsz, c_max, self.d_model)
        # 直通估計：前向值為 1，梯度流向區塊起點的邊界機率
        start_p = torch.zeros(bsz * c_max, dtype=h.dtype).index_put_(
            (flat_id[bnd.reshape(-1)],), probs.reshape(-1)[bnd.reshape(-1)])
        ste = (start_p + (1.0 - start_p).detach()).reshape(bsz, c_max, 1)
        chunks = chunks * ste

        # 主幹：在區塊序列上做因果 Transformer
        causal = torch.triu(torch.ones(c_max, c_max, dtype=torch.bool), diagonal=1)  # True = 不可看
        pad = torch.arange(c_max).unsqueeze(0) >= n_chunks.unsqueeze(1)
        main_out = self.main(chunks, mask=causal, src_key_padding_mask=pad)  # [B, C, d]

        # 位元組 t（在區塊 c）只取區塊 c−1 的主幹輸出（已完整結束的區塊），c=0 用 chunk_start
        prev = torch.cat([self.chunk_start.expand(bsz, 1, self.d_model), main_out], dim=1)  # [B, C+1, d]
        ctx = torch.gather(prev, 1, chunk_id.unsqueeze(-1).expand(-1, -1, self.d_model))
        logits = self.head(self.out_norm(h + self.ctx_proj(ctx)))
        return {"logits": logits, "boundaries": bnd, "boundary_probs": probs, "n_chunks": n_chunks}

    @staticmethod
    def model_inputs(raw: Tensor) -> Tensor:
        """原始位元組 [T] → 模型輸入 [1, T]：BOS + raw[:-1]（使每個原始位元組都會被預測）。"""
        return torch.cat([torch.tensor([BOS]), raw[:-1]]).unsqueeze(0)

    def byte_nll(self, raw: Tensor) -> tuple[Tensor, dict]:
        """對一段原始位元組（[T]）回傳逐位元組 NLL（nats，[T]）與前向輸出。"""
        out = self(self.model_inputs(raw))
        nll = F.cross_entropy(out["logits"][0], raw, reduction="none")
        return nll, out
