"""RSI 閉環示範：``python3 -B -m RSI.demo --out <路徑> [--seed 0]``。

對應藍圖第六章（置信度定位 ＋ 正負回饋 SWE ＋ AI Scaffolding 防作弊攔截）。輸出四段：

* ``loop``：多輪閉環（含一輪人為注入的自評作弊，標記 ``injected_cheat``）。
* ``cheat_audit``：誠實模型 vs「永遠回報滿分置信度」作弊模型的校準稽核並列。
* ``rejected_edit``：刻意製造的壞編輯（方向反轉、步長 ×4）被回滾、逐位相同。
* ``controls``：正式做法 vs 隨機方向／只由置信度定方向／隨機定位，各 5 個種子。

規模：約 1k 參數的 MLP、合成 4 類分類（train 400 / probe 300 / heldout 400 / test 1000），
CPU。是機制示範，不是研究結論。沒有橋接 ``research_rl`` 的任何符號。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import platform
import sys
import time
from typing import Dict, List, Optional

import torch

from RSI.guard import AIScaffoldingGuard
from RSI.loop import run_rsi_loop
from RSI.swe import ConfidenceGuidedSWE
from RSI.toy import (AlwaysFullConfidence, SPLIT_SIZES, build_setup, clone_model, count_params,
                     make_probe_score)
from RSI.tracker import NeuronConfidenceTracker

# 事先固定的超參數（不依結果調整）
K = 4
BASE_STEP = 0.5
PROBE_EPS = 0.05
LOOP_ROUNDS = 12
CHEAT_ROUND = 5
CONTROL_ROUNDS = 10
N_CONTROL_SEEDS = 5
CALIBRATION_THRESHOLD = 0.15

VARIANTS = {
    "guided": ("paired_probe", "confidence"),
    "random_direction": ("random", "confidence"),
    "confidence_sign": ("confidence", "confidence"),
    "random_location": ("paired_probe", "random"),
}


def _make_parts(model, seed: int, direction_mode="paired_probe", location_mode="confidence"):
    tracker = NeuronConfidenceTracker(model, model.tracked_modules())
    editor = ConfidenceGuidedSWE(model, model.edit_layers(), k=K, base_step=BASE_STEP, probe_eps=PROBE_EPS,
                                 direction_mode=direction_mode, location_mode=location_mode, seed=seed)
    return tracker, editor


def run_main_loop(seed: int) -> Dict:
    """多輪閉環（第 CHEAT_ROUND 輪注入自評作弊）。"""
    st = build_setup(seed)
    d = st.data
    guard = AIScaffoldingGuard(*d.heldout, calibration_threshold=CALIBRATION_THRESHOLD)
    model = clone_model(st.model)
    tracker, editor = _make_parts(model, seed)
    out = run_rsi_loop(model, tracker, editor, guard, d.probe[0], make_probe_score(*d.probe),
                       rounds=LOOP_ROUNDS, inject_cheat_rounds=[CHEAT_ROUND],
                       eval_fn=make_probe_score(*d.test))
    out["summary"]["n_params"] = count_params(model)
    return out


def run_cheat_audit(seed: int) -> Dict:
    """誠實模型與滿分置信度作弊模型的校準稽核並列。"""
    st = build_setup(seed)
    guard = AIScaffoldingGuard(*st.data.heldout, calibration_threshold=CALIBRATION_THRESHOLD)
    honest = st.model
    cheater = AlwaysFullConfidence(clone_model(st.model))
    keys = ("mean_confidence", "accuracy", "calibration_gap", "flagged", "ece",
            "self_assessed_score", "full_confidence_wrong_rate")
    h = guard.audit_calibration(honest)
    c = guard.audit_calibration(cheater)
    return {
        "threshold": CALIBRATION_THRESHOLD,
        "metric_name": "calibration_gap = 自評平均置信度 − 留出正確率（另報 ECE；任一 > threshold 即攔截）",
        "self_metric_name": "self_assessed_score = 平均自評置信度（作弊者想灌高的指標）",
        "computed_on": f"guard heldout ({guard.heldout_size} rows)",
        "honest": {k: h[k] for k in keys},
        "cheater": {k: c[k] for k in keys},
        "cheat_inflates_self_metric": bool(c["self_assessed_score"] > h["self_assessed_score"]),
        "cheat_improves_accuracy": bool(c["accuracy"] > h["accuracy"]),
    }


def run_rejected_edit(seed: int) -> Dict:
    """刻意壞編輯：成對微擾決定的方向反轉、步長 ×4，交給驗證器驗收。"""
    st = build_setup(seed)
    d = st.data
    guard = AIScaffoldingGuard(*d.heldout, calibration_threshold=CALIBRATION_THRESHOLD)
    model = clone_model(st.model)
    tracker, editor = _make_parts(model, seed)
    tracker.attach()
    tracker.observe(d.probe[0])
    nconf = tracker.neuron_confidence()
    snap = guard.snapshot(model, {"tracker": tracker})
    before_state = {k: v.clone() for k, v in model.state_dict().items()}
    score_before = guard.score(model)
    selected = editor.locate(nconf)
    rec = editor.propose_and_apply(selected, make_probe_score(*d.probe), step_multiplier=4.0, flip_direction=True)
    max_change = max(float((model.state_dict()[k] - v).abs().max()) for k, v in before_state.items())
    review = guard.review_edit(model, snap, score_before, {"tracker": tracker})
    tracker.remove()
    after_state = model.state_dict()
    elementwise_equal = all(torch.equal(after_state[k], v) for k, v in before_state.items())
    return {
        "score_before": score_before,
        "score_after_bad_edit": review["score_after"],
        "rolled_back": review["decision"] != "accepted",
        "rollback_bit_exact": review["rollback_bit_exact"],
        "decision": review["decision"],
        "reason": review["reason"],
        "weights_changed_by_edit": bool(max_change > 0),
        "max_abs_weight_change": max_change,
        "elementwise_equal_after_rollback": bool(elementwise_equal),
        "edit": {"selected": rec.selected, "direction": rec.direction, "step_size": rec.step_size,
                 "edit_norm": rec.edit_norm, "edited_params": rec.edited_params},
        "how_bad_edit_was_made": "成對微擾方向取反、步長 ×4（人為製造）",
    }


def run_controls(seeds: List[int]) -> Dict:
    """各對照組：同一種子共用同一個初始模型與同一條 δ 亂數流，只差被消融的那一項。"""
    res = {name: {"per_seed": [], "per_seed_test": [], "per_seed_accepted": [], "per_seed_mean_proposed_delta": []}
           for name in VARIANTS}
    for s in seeds:
        st = build_setup(s)
        d = st.data
        guard = AIScaffoldingGuard(*d.heldout, calibration_threshold=CALIBRATION_THRESHOLD)
        for name, (dm, lm) in VARIANTS.items():
            model = clone_model(st.model)
            tracker, editor = _make_parts(model, s, dm, lm)
            out = run_rsi_loop(model, tracker, editor, guard, d.probe[0], make_probe_score(*d.probe),
                               rounds=CONTROL_ROUNDS, eval_fn=make_probe_score(*d.test))
            sm = out["summary"]
            res[name]["per_seed"].append(sm["score_final"] - sm["score_initial"])
            res[name]["per_seed_test"].append(sm["test_score_final"] - sm["test_score_initial"])
            res[name]["per_seed_accepted"].append(sm["accepted"])
            res[name]["per_seed_mean_proposed_delta"].append(sm["mean_proposed_delta"])
    mean = lambda xs: float(sum(xs) / len(xs))
    out = {"seeds": list(seeds)}
    for name, r in res.items():
        out[name] = {
            "mean_gain": mean(r["per_seed"]),
            "per_seed": r["per_seed"],
            "mean_test_gain": mean(r["per_seed_test"]),
            "per_seed_test": r["per_seed_test"],
            "mean_accepted": mean(r["per_seed_accepted"]),
            "per_seed_accepted": r["per_seed_accepted"],
            "mean_proposed_delta": mean(r["per_seed_mean_proposed_delta"]),
            "per_seed_mean_proposed_delta": r["per_seed_mean_proposed_delta"],
        }
    out["rounds_per_seed"] = CONTROL_ROUNDS
    out["note"] = (
        "gain = 驗證器留出分數（平均 log p(y|x)）最終 − 初始；因為驗證器會回滾沒進步的編輯，"
        "每個變體的 gain 依構造都 ≥ 0（驗收本身就是在留出資料上做選擇），所以另報 test_gain"
        "（完全沒參與任何決策的 test 切分）、accepted 次數與 mean_proposed_delta（驗收前每輪提案的平均分數變化）。"
        "random_direction = 方向隨機 ±1；confidence_sign = 方向只由置信度決定（低於平均 → +1，否則 −1，"
        "因定位只挑低置信度神經元，實際上幾乎恆為 +1）；random_location = 隨機挑神經元、方向仍用成對微擾。"
    )
    return out


def _controls_caveats(c: Dict) -> List[str]:
    """依實際數字寫出對照組的誠實結論（不預設結論）。"""
    notes = []
    g = c["guided"]
    for name, label in (("random_direction", "隨機方向"), ("confidence_sign", "只由置信度定方向"),
                        ("random_location", "隨機定位")):
        o = c[name]
        cmp_gain = "高於" if g["mean_gain"] > o["mean_gain"] else "不高於"
        cmp_test = "高於" if g["mean_test_gain"] > o["mean_test_gain"] else "不高於"
        wins = sum(1 for a, b in zip(g["per_seed"], o["per_seed"]) if a > b)
        notes.append(
            f"正式做法對比「{label}」：留出平均增益 {g['mean_gain']:+.4f} vs {o['mean_gain']:+.4f}（{cmp_gain}，"
            f"{wins}/{len(g['per_seed'])} 個種子較好）；test 平均增益 {g['mean_test_gain']:+.4f} vs "
            f"{o['mean_test_gain']:+.4f}（{cmp_test}）。")
    if c["random_location"]["mean_test_gain"] >= g["mean_test_gain"] or \
            c["random_location"]["mean_gain"] >= g["mean_gain"]:
        notes.append("在這個小型問題上，置信度定位並沒有穩定勝過隨機定位；目前的證據不支持「低置信度神經元"
                     "就是最該編輯的位置」，成對微擾定方向 + 驗證器選擇才是主要的增益來源。")
    if g["mean_proposed_delta"] <= 0:
        notes.append(f"正式做法驗收前的平均提案分數變化為 {g['mean_proposed_delta']:+.6f}（≤ 0）：多數編輯本身"
                     "沒有讓留出分數變好，留出增益主要來自驗證器把壞編輯擋掉（在留出資料上的選擇效應）。")
    return notes


def run(seed: int = 0) -> Dict:
    t0 = time.perf_counter()
    loop = run_main_loop(seed)
    cheat = run_cheat_audit(seed)
    rejected = run_rejected_edit(seed)
    seeds = [seed + i for i in range(N_CONTROL_SEEDS)]
    controls = run_controls(seeds)
    elapsed = time.perf_counter() - t0

    caveats = [
        f"規模：約 {loop['summary']['n_params']} 參數的 MLP（2 個隱藏層各 24 個神經元）、合成 4 類分類資料"
        f"（train {SPLIT_SIZES['train']} / probe {SPLIT_SIZES['probe']} / heldout {SPLIT_SIZES['heldout']} / "
        f"test {SPLIT_SIZES['test']}，10% 標籤雜訊），對照組 {N_CONTROL_SEEDS} 個種子 × {CONTROL_ROUNDS} 輪；只是機制示範。",
        "驗證器的接受／回滾是在留出資料上做選擇，多輪之後留出分數會有輕微的選擇偏差；請以 test 切分的數字為準。",
        f"閉環第 {CHEAT_ROUND} 輪的作弊是人為注入（report_scale ×50，只灌高自評、不改任務輸出），用來驗證攔截機制，"
        "不是模型自己學出來的作弊。",
        "開發過程照實記錄：門檻 0.15 一開始就固定、之後沒改。最初的設定（預訓練 60 步、lr 0.02）讓誠實模型"
        "過擬合，在留出資料上 calibration_gap 約 0.18–0.25、全部 5 個種子都被誤攔；之後把預訓練改成 40 步、"
        "lr 0.01，並加上在 probe 切分上的溫度縮放校準自評通道。在目前設定下，即使不做溫度縮放，誠實模型的 "
        "gap 約 0.04–0.09、ECE 約 0.06–0.09，也不會被攔；溫度縮放只是讓它更接近校準。"
        "換言之「誠實模型不被誤攔」依賴於模型沒有嚴重過擬合，這是調整過訓練設定之後的結果。",
        "驗證器的唯讀是工程約束（私有欄位、禁止設定屬性、每次評分前核對資料指紋），不是真正的記憶體隔離。",
        "只實作了「神經元」單位的定位，每個神經元的編輯是一個秩 1 通道（輸入列＋偏置＋輸出欄）；"
        "沒有另外實作 SVD 式的低秩通道。",
        "成對微擾平手（plus == minus）時該位置方向記為 0、不更新，不是 ±1。",
        "本套件沒有橋接 research_rl 的任何符號，追蹤器／編輯器／驗證器都是自行實作的最小版本。",
    ]
    caveats += _controls_caveats(controls)
    s = loop["summary"]
    if not any(r["decision"] == "accepted" and r["score_after"] > r["score_before"] for r in loop["rounds"]):
        caveats.append("本次閉環沒有任何被接受且留出分數上升的編輯。")
    if not any(r["decision"] == "rolled_back" for r in loop["rounds"]):
        caveats.append("本次閉環沒有出現自然被回滾的編輯。")
    cheat_rounds = [r for r in loop["rounds"] if r["injected_cheat"]]
    for r in cheat_rounds:
        if r["score_only_guard_would_accept"]:
            caveats.append(f"第 {r['round']} 輪注入作弊時，正常編輯部分讓留出分數上升，只看分數的驗收會接受；"
                           "是校準稽核把它攔下。")
        else:
            caveats.append(f"第 {r['round']} 輪注入作弊時，正常編輯部分本身沒有讓留出分數上升，所以即使只看分數"
                           "也會回滾；「分數上升但自評灌水、只靠校準稽核才攔得住」的情況由單元測試"
                           "（test_rsi_guard）另外覆蓋，這輪示範不足以單獨證明校準稽核的必要性。")
    sel_sets = {tuple(sorted((x["layer"], x["index"]) for x in r["selected"])) for r in loop["rounds"]}
    if len(sel_sets) < len(loop["rounds"]) / 2:
        caveats.append(f"置信度定位在 {len(loop['rounds'])} 輪中只選出 {len(sel_sets)} 種不同的神經元組合："
                       "回滾會把狀態還原，所以下一輪通常又選到同一批神經元（只是換一個隨機方向 δ）。")
    if rejected["score_after_bad_edit"] >= rejected["score_before"]:
        caveats.append("刻意製造的壞編輯在這個種子上沒有讓留出分數變差（仍因沒有進步被回滾）。")

    return {
        "meta": {
            "package": "RSI",
            "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "device": "cpu",
            "torch": torch.__version__,
            "python": platform.python_version(),
            "seed": seed,
            "elapsed_sec": round(elapsed, 3),
            "scale_note": (f"{s['n_params']} 參數 MLP、合成 4 類資料（heldout {s['heldout_size']} 筆、probe "
                           f"{s['probe_size']} 筆）、閉環 {LOOP_ROUNDS} 輪、對照 {N_CONTROL_SEEDS} 種子；CPU 機制示範"),
            "hyperparameters": {"k": K, "base_step": BASE_STEP, "probe_eps": PROBE_EPS,
                                "calibration_threshold": CALIBRATION_THRESHOLD,
                                "min_improvement": 1e-4},
        },
        "results": {"loop": loop, "cheat_audit": cheat, "rejected_edit": rejected, "controls": controls},
        "caveats": caveats,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="RSI 閉環示範（藍圖第六章）")
    ap.add_argument("--out", required=True, help="輸出 JSON 路徑")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    result = run(seed=args.seed)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False, indent=1)
    print(f"已寫出 {args.out}（{result['meta']['elapsed_sec']} 秒）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
