"""``network.utils`` 的示範（藍圖第二、三、四章）。

執行：``python3 -B -m network.demo --out <路徑> [--seed 0]``

``results`` 的鍵（看板讀取）：
    * ``guard_norm``：``StatelessGuardNorm`` 沒有參數／buffer，以及幾個輸入案例的前後範數；
      另附和原版 AutoClip 的對照（同一個梯度在不同歷史下被裁成不同大小）。
    * ``bpb``：小型 ``DynamicHNetChunker`` 在訓練文字上訓練後，對留出文字的同一組逐位元組 NLL
      用「粗切（以空白分詞）」與「細切（每個位元組一個詞元）」兩種切法計分。
    * ``arch_candidates``：四種候選算子的參數量、狀態位元組、每步耗時、隨長度的變化與負樣本標籤。
    * ``cnn_benchmark``：合成線條圖像辨識基準（含隨機猜測基準線與打亂標籤對照）。
    * ``bridges``：EfficientFFN／CREST-Margin／SPARC 讀出頭／AutoClip 的橋接實跑結果。

規模：所有模型都在數百到數萬個參數、數百筆資料、單一種子；CPU 機制示範，不是研究結論。
不包含 ``network.formula``（由另一位負責人示範）。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import platform
import re
import time

import torch
from torch import nn
from torch.nn import functional as F

from network.utils.arch_candidates import NegativeLabelRule, default_candidates, label_negatives, profile_candidate
from network.utils.bridges import autoclip_optimizer, bridge_report
from network.utils.cnn_benchmark import MLPBaseline, RowSequenceClassifier, SmallCNN, run_image_benchmark
from network.utils.arch_candidates import AttentionCandidate, MinimalSelectiveSSM
from network.utils.guard_norm import StatelessGuardNorm
from network.utils.hnet import (DynamicHNetChunker, bits_per_byte_from_segments, boundaries_from_segments,
                                compute_bits_per_byte, segment_nll, text_to_bytes)

TRAIN_TEXT = (
    "The quick brown fox jumps over the lazy dog. 敏捷的棕色狐狸跳過了懶狗。"
    "A small model reads raw bytes and learns where words begin. 模型直接讀取原始位元組，自己學會在哪裡切分。"
    "Bits per byte is measured on raw bytes, not on tokens. 每位元組位元數以原始位元組為分母。"
)
HELDOUT_TEXT = "The lazy dog reads raw bytes. 狐狸學會在哪裡切分位元組。"


def _norm_or_none(t: torch.Tensor) -> float | None:
    v = float(t.norm())
    return v if math.isfinite(v) else None


def _guard_section(seed: int) -> dict:
    gen = torch.Generator().manual_seed(seed)
    guard = StatelessGuardNorm(max_abs=1e3, percentile=50.0, multiple=4.0)
    base = torch.randn(16, 8, generator=gen)
    spike = base.clone()
    spike[3] *= 100.0
    bad = base.clone()
    bad[0, 0], bad[1, 1] = float("nan"), float("inf")
    uniform = base * 100.0
    capped = StatelessGuardNorm(max_abs=1e3, percentile=50.0, multiple=4.0, max_row_norm=20.0)
    cases = []
    for name, x, g, note in (
        ("normal_batch", base, guard, "正常輸入：相對門檻不觸發，輸出與輸入相同。"),
        ("one_row_x100", spike, guard, "單列放大 100 倍：只有該列被縮到『中位數列範數 × 4』。"),
        ("nan_and_inf", bad, guard, "含 NaN 與 +Inf：NaN→0、+Inf→max_abs，再被列範數規則縮小。輸入範數非有限，記為 null。"),
        ("all_rows_x100", uniform, guard, "整批一起放大 100 倍：相對規則不會觸發（這是無歷史的代價）。"),
        ("all_rows_x100_with_abs_cap", uniform, capped, "同上，但設定列範數絕對上限 20：由絕對規則擋下。"),
    ):
        y, rep = g.forward_with_report(x)
        cases.append({"name": name, "input_norm": _norm_or_none(x), "output_norm": _norm_or_none(y),
                      "rows_scaled": rep["rows_scaled"], "nonfinite_replaced": rep["nonfinite_replaced"],
                      "note": note})

    # 對照：原版 AutoClip 的裁剪門檻來自過去的歷史。兩份完全相同的模型與 Adafactor 狀態，
    # 只把其中一份的 AutoClip 歷史換成「過去範數都小 100 倍」，再對同一個損失做同一步。
    import copy

    torch.manual_seed(seed)
    model = nn.Linear(4, 2)
    opt = autoclip_optimizer(model, clip_window=8, clip_warmup=2)
    x = torch.randn(8, 4, generator=torch.Generator().manual_seed(seed + 1))
    for _ in range(4):
        opt.zero_grad()
        model(x).pow(2).mean().backward()
        opt.step()
    contrast = []
    for label, history_scale in (("recorded_history", 1.0), ("history_x0.01", 0.01)):
        m2 = copy.deepcopy(model)
        o2 = autoclip_optimizer(m2, clip_window=8, clip_warmup=2)
        o2.load_state_dict(copy.deepcopy(opt.state_dict()))
        o2.state["candidate_norm_history"] = [v * history_scale for v in opt.state["candidate_norm_history"]]
        o2.zero_grad()
        m2(x).pow(2).mean().backward()  # 完全相同的參數、資料與損失
        o2.step()
        ev = o2.last_step_evidence
        contrast.append({"history": label, "history_len": ev["history_size"],
                         "clip_threshold": ev["clip_threshold"], "clip_factor": ev["clip_factor"]})
    y1 = guard(spike)
    guard(torch.randn(16, 8, generator=gen) * 1e3)  # 中間餵一批完全不同的資料
    y2 = guard(spike)
    return {
        "has_parameters": any(True for _ in guard.parameters()),
        "has_buffers": any(True for _ in guard.buffers()),
        "state_dict_keys": len(guard.state_dict()),
        "cases": cases,
        "stateless_repeat_identical": bool(torch.equal(y1, y2)),
        "autoclip_contrast": contrast,
        "note": ("StatelessGuardNorm 只用當下張量的列範數百分位數（空間軸）與絕對上限；"
                 "AutoClip（research_rl.wild_path_lab.tri_hybrid_opt）用過去 clip_window 步的更新範數百分位數（時間軸），"
                 "同一個梯度在不同歷史下被裁成不同大小。"),
    }


def _bpb_section(seed: int) -> dict:
    torch.manual_seed(seed)
    model = DynamicHNetChunker(d_model=32, n_layers=2, n_heads=2, boundary_threshold=0.5)
    train_raw = text_to_bytes(TRAIN_TEXT)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    steps = 150
    for _ in range(steps):
        nll, _ = model.byte_nll(train_raw)
        loss = nll.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    raw = HELDOUT_TEXT.encode("utf-8")
    with torch.no_grad():
        held_nll, out = model.byte_nll(text_to_bytes(HELDOUT_TEXT))
        train_nll, _ = model.byte_nll(train_raw)
    held_nll = held_nll.double()
    # 粗切：以空白分詞（空白附在後一個詞前面；中文連續段落成為一個詞元）
    coarse_segments = re.findall(rb"\s*\S+|\s+", raw)
    fine_segments = [bytes([b]) for b in raw]  # 細切：每個位元組一個詞元

    def score(segments):
        per_token = segment_nll(held_nll, boundaries_from_segments(segments))
        return {"tokens": len(segments), "loss_per_token": float(per_token.mean()),
                "bpb": bits_per_byte_from_segments(per_token, segments, HELDOUT_TEXT)}

    coarse, fine = score(coarse_segments), score(fine_segments)
    dyn = int(out["n_chunks"][0])
    return {
        "text_bytes": len(raw),
        "text_chars": len(HELDOUT_TEXT),
        "coarse": coarse,
        "fine": fine,
        "dynamic_chunks_on_heldout": dyn,
        "train_bpb": compute_bits_per_byte(train_nll.sum(), len(train_raw)),
        "train_bytes": len(train_raw),
        "train_steps": steps,
        "params": int(sum(p.numel() for p in model.parameters())),
        "eval_split": "heldout",
        "note": ("同一個位元組模型、同一組逐位元組 NLL，只改切法：細切讓每詞元 loss 變小，"
                 "但總 NLL 不變，BPB（分母為原始 UTF-8 位元組數）完全相同。"
                 f"留出文字 {len(HELDOUT_TEXT)} 個字元、{len(raw)} 個位元組；模型只在 {len(train_raw)} 位元組的訓練文字上訓練。"),
    }


def _arch_section(seed: int) -> list[dict]:
    rule = NegativeLabelRule(max_state_bytes=4096, max_state_growth_exponent=0.5,
                             max_step_time_ms=None, max_time_growth_exponent=1.5)
    torch.manual_seed(seed)
    rows = []
    for op in default_candidates(16):
        prof = profile_candidate(op, seq_lens=(16, 32, 64, 128), seed=seed)
        prof["negative_labels"] = label_negatives(prof, rule)
        prof["rule"] = rule.__dict__
        rows.append(prof)
    return rows


def _cnn_section(seed: int) -> dict:
    candidates = {
        "small_cnn": lambda: SmallCNN(4, 8),
        "mlp_flatten": lambda: MLPBaseline(4, 12, 16),
        "row_seq_ssm_minimal": lambda: RowSequenceClassifier(lambda d: MinimalSelectiveSSM(d), 4, 12, 16),
        "row_seq_attention": lambda: RowSequenceClassifier(lambda d: AttentionCandidate(d), 4, 12, 16),
    }
    result = run_image_benchmark(candidates, seed=seed, epochs=15)
    control = run_image_benchmark({"small_cnn": candidates["small_cnn"]}, seed=seed, epochs=15, shuffle_labels=True)
    result["control_shuffled_labels"] = control["candidates"]
    return result


def run(seed: int = 0) -> dict:
    """實際執行所有示範，回傳可序列化成 JSON 的字典。"""
    start = time.perf_counter()
    results = {
        "guard_norm": _guard_section(seed),
        "bpb": _bpb_section(seed),
        "arch_candidates": _arch_section(seed),
        "cnn_benchmark": _cnn_section(seed),
        "bridges": bridge_report(seed),
    }
    caveats = [
        "全部是單一種子、數百筆資料、數百到數萬參數的 CPU 機制示範，不是研究結論。",
        "DynamicHNetChunker 是最小版本：沒有 H-Net 的壓縮比輔助損失與平滑去分塊，邊界門檻固定。",
        "BPB 粗細切對照用的是同一個位元組模型的同一組 NLL，BPB 相同是連鎖律的必然結果；"
        "它示範的是『分母必須是原始位元組數』，不是兩種分詞器實際訓練後的比較。",
        "狀態空間與液態候選都是最小版本（標記 minimal=true），不代表 Mamba／LNN 的完整實作或效能。",
        "耗時是共用 CPU 上的單次牆鐘量測，小長度下以 Python 迴圈開銷為主，時間增長指數只供參考。",
        "SPARC 讀出頭的橋接只用隨機小張量驗證可執行，沒有示範校準效果。",
    ]
    bpb = results["bpb"]
    if not math.isclose(bpb["coarse"]["bpb"], bpb["fine"]["bpb"], rel_tol=1e-9):
        caveats.append("粗切與細切的 BPB 不相同，和連鎖律預期不符，請檢查。")
    for row in results["arch_candidates"]:
        if row["name"] == "attention" and "time_superlinear" not in row["negative_labels"]:
            caveats.append("注意力候選在測到的長度（≤128）內沒有量到超線性時間增長；理論上每步 O(T)，"
                           "但小長度下被固定開銷蓋過。")
    cnn = results["cnn_benchmark"]
    for row in cnn["candidates"]:
        if row["heldout_accuracy"] < cnn["chance"] + 0.1:
            caveats.append(f"影像候選 {row['name']} 的留出準確率 {row['heldout_accuracy']:.3f} 接近隨機猜測 {cnn['chance']}。")
    for row in results["bridges"]:
        if not row["available"]:
            caveats.append(f"橋接 {row['request_term']} 不可用：{row['note']}")
    return {
        "meta": {
            "package": "network",
            "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "device": "cpu",
            "torch": torch.__version__,
            "python": platform.python_version(),
            "seed": seed,
            "elapsed_sec": round(time.perf_counter() - start, 3),
            "scale_note": "network.utils 機制示範：單一種子、數百筆合成資料／數百位元組文字、數百到數萬參數，CPU。",
        },
        "results": results,
        "caveats": caveats,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="network.utils 示範")
    parser.add_argument("--out", required=True, help="輸出 JSON 路徑")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    payload = run(seed=args.seed)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, allow_nan=False, indent=1)


if __name__ == "__main__":
    main()
