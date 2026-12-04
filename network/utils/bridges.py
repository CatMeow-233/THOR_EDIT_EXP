"""``research_rl`` 既有已驗證元件的薄橋接（藍圖第四章「模組化組裝防崩」軌道）。

需求用語 → 實際符號（全部以延遲匯入取得，只用元件層級的類別，不呼叫任何實驗 main/run_*）：
    * EfficientFFN（隔離 SwiGLU 專家）→ ``research_rl.models.efficient_ffn.FusedSwiGLUMLP``
      （``from_projections`` 由 gate/up/down 三個 ``nn.Linear`` 建立融合版）。
    * CREST-Margin（無 Oracle 路由）→ ``research_rl.models.efficient_ffn.CrestMarginExpertRouter``
      （以多原型餘弦相似度選專家，最佳與次佳差距不足 margin 時退回凍結的 base）。
    * SPARC 讀出頭（獨立分區讀出校準）→ ``research_rl.tlc_rote_sparc.sparc_partition.PartitionedReadout``
      （每個類別區塊一個獨立線性頭，``fit_calibration`` 擬合各區塊的仿射校準）。
    * AutoClip（作為 ``StatelessGuardNorm`` 的對照）→
      ``research_rl.wild_path_lab.tri_hybrid_opt.make_optimizer("adafactor_autoclip", ...)``，
      其歷史存在 ``optimizer.state["candidate_norm_history"]``。

每個橋接函式都在小張量上實際跑一次前向，並回傳檢查結果；匯入失敗時拋出 ``BridgeUnavailable``
並附上清楚訊息，不會讓 ``network`` 套件本身無法匯入。``bridge_report`` 把四個橋接都跑一次，
任一個失敗只會在該列記 ``available=False``。
"""

from __future__ import annotations

import importlib

import torch
from torch import nn
from torch.nn import functional as F


class BridgeUnavailable(ImportError):
    """既有元件無法匯入時拋出。"""


def _import(module: str, symbol: str):
    try:
        return getattr(importlib.import_module(module), symbol)
    except (ImportError, AttributeError) as err:  # 延遲匯入：失敗只影響這一個橋接
        raise BridgeUnavailable(f"無法從 {module} 匯入 {symbol}：{err}（請確認 research_rl 在專案根目錄可匯入）") from err


def efficient_ffn_from_projections(gate: nn.Linear, up: nn.Linear, down: nn.Linear) -> nn.Module:
    """EfficientFFN 橋接：把 SwiGLU 的三個投影包成融合版 ``FusedSwiGLUMLP``（不共享儲存體）。"""
    fused_cls = _import("research_rl.models.efficient_ffn", "FusedSwiGLUMLP")
    return fused_cls.from_projections(gate, up, down, act_fn=F.silu)


def crest_margin_router(base: nn.Module, experts: list[nn.Module], prototypes: torch.Tensor, *,
                        min_similarity: float = 0.5, margin: float = 0.1) -> nn.Module:
    """CREST-Margin 橋接：建立 ``CrestMarginExpertRouter``（prototypes 形狀 [專家, 原型, 隱藏]）。"""
    router_cls = _import("research_rl.models.efficient_ffn", "CrestMarginExpertRouter")
    return router_cls(base, experts, prototypes, min_similarity=min_similarity, margin=margin)


def sparc_readout(hidden_size: int, class_partitions) -> nn.Module:
    """SPARC 讀出頭橋接：建立 ``PartitionedReadout``（每個類別區塊一個獨立頭）。"""
    readout_cls = _import("research_rl.tlc_rote_sparc.sparc_partition", "PartitionedReadout")
    return readout_cls(hidden_size, class_partitions)


def autoclip_optimizer(model: nn.Module, *, lr: float = 1e-2, clip_window: int = 32, clip_warmup: int = 4,
                       record_update_evidence: bool = True):
    """AutoClip 橋接（對照用）：建立原版 ``Adafactor + AutoClip`` 最佳化器。"""
    make_optimizer = _import("research_rl.wild_path_lab.tri_hybrid_opt", "make_optimizer")
    return make_optimizer("adafactor_autoclip", model, lr=lr, clip_window=clip_window,
                          clip_warmup=clip_warmup, record_update_evidence=record_update_evidence)


# ---------------------------------------------------------------- 實跑檢查

def _check_efficient_ffn(seed: int) -> dict:
    torch.manual_seed(seed)
    hidden, inter = 8, 16
    gate, up, down = nn.Linear(hidden, inter, bias=False), nn.Linear(hidden, inter, bias=False), \
        nn.Linear(inter, hidden, bias=False)
    fused = efficient_ffn_from_projections(gate, up, down)
    x = torch.randn(3, 5, hidden)
    with torch.no_grad():
        reference = down(F.silu(gate(x)) * up(x))  # 未融合 SwiGLU 參考值
        out = fused(x)
    diff = float((out - reference).abs().max())
    return {"output_shape": list(out.shape), "max_abs_diff_vs_unfused": diff, "ok": diff < 1e-5,
            "params": int(sum(p.numel() for p in fused.parameters()))}


def _check_crest(seed: int) -> dict:
    torch.manual_seed(seed)
    hidden = 8
    base = nn.Linear(hidden, hidden)
    experts = [nn.Linear(hidden, hidden) for _ in range(2)]
    # 兩個專家各一個原型：互相正交的方向
    prototypes = torch.zeros(2, 1, hidden)
    prototypes[0, 0, 0] = 1.0
    prototypes[1, 0, 1] = 1.0
    router = crest_margin_router(base, experts, prototypes, min_similarity=0.5, margin=0.1)
    x = torch.randn(6, hidden) * 0.05
    x[0, 0] += 1.0  # 靠近專家 0
    x[1, 1] += 1.0  # 靠近專家 1
    x[2, 0] += 1.0
    x[2, 1] += 1.0  # 兩者等距：margin 不足 → 退回 base
    with torch.no_grad():
        slots = router.route(x)
        out = router(x)
        base_out = base(x)
    fallback_rows = (slots == -1)
    return {"output_shape": list(out.shape), "slots": slots.tolist(),
            "fallback_rows_match_base": bool(torch.allclose(out[fallback_rows], base_out[fallback_rows])),
            "ok": slots[0].item() == 0 and slots[1].item() == 1 and slots[2].item() == -1}


def _check_sparc(seed: int) -> dict:
    torch.manual_seed(seed)
    hidden = 8
    readout = sparc_readout(hidden, [(0, 1), (2, 3)])
    h = torch.randn(16, hidden)
    labels = torch.arange(16) % 4
    with torch.no_grad():
        logits = readout(h)
    calib = readout.fit_calibration(h, labels)
    return {"output_shape": list(logits.shape), "calibration_rows": calib["rows"],
            "active_heads": calib["active_heads"], "ok": list(logits.shape) == [16, 4]}


def _check_autoclip(seed: int) -> dict:
    torch.manual_seed(seed)
    model = nn.Linear(4, 2)
    opt = autoclip_optimizer(model, clip_window=8, clip_warmup=2)
    x, y = torch.randn(8, 4), torch.randn(8, 2)
    for _ in range(5):
        opt.zero_grad()
        (model(x) - y).pow(2).mean().backward()
        opt.step()
    history = list(opt.state.get("candidate_norm_history", ()))
    return {"history_len": len(history), "ok": len(history) == 5}


_BRIDGES = (
    ("EfficientFFN", "research_rl.models.efficient_ffn.FusedSwiGLUMLP", _check_efficient_ffn,
     "SwiGLU 三投影融合為一次 gate/up 線性運算；與未融合參考輸出比對。"),
    ("CREST-Margin", "research_rl.models.efficient_ffn.CrestMarginExpertRouter", _check_crest,
     "多原型餘弦路由；差距不足 margin 時退回凍結 base（無 Oracle）。"),
    ("SPARC 讀出頭", "research_rl.tlc_rote_sparc.sparc_partition.PartitionedReadout", _check_sparc,
     "每個類別區塊獨立的線性頭與仿射校準（這裡的校準資料是隨機小張量，只驗證可執行）。"),
    ("AutoClip（對照）", "research_rl.wild_path_lab.tri_hybrid_opt.make_optimizer('adafactor_autoclip')",
     _check_autoclip, "原版 Adafactor+AutoClip；保留更新範數歷史，作為 StatelessGuardNorm 的對照。"),
)


def bridge_report(seed: int = 0) -> list[dict]:
    """把每個橋接實際跑一次小張量前向；失敗只記在該列。"""
    rows = []
    for term, symbol, check, note in _BRIDGES:
        try:
            detail = check(seed)
            rows.append({"request_term": term, "symbol": symbol, "available": bool(detail.pop("ok")),
                         "note": note, "detail": detail})
        except Exception as err:  # 任一橋接失敗不影響其他橋接
            rows.append({"request_term": term, "symbol": symbol, "available": False,
                         "note": f"{note}（失敗：{type(err).__name__}: {err}）", "detail": None})
    return rows
