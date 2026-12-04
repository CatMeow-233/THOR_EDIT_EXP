"""第五章完整流程：訓練 → 激活彩票 → 模仿 → 公式擬合 → 回插手術 → 量測（含對照組）。

示範（:mod:`network.formula.demo`）與測試共用這裡的案例定義與流程函數。

四個案例對應需求點名的演算法子電路：

=============  =================================  =========================================
案例 id         真實規律                            備註
=============  =================================  =========================================
arithmetic     y = 2·x1 − 3·x2 + x1·x2            x3 是干擾輸入；全部係數都能被庫表達
logic_xor      y = XOR(x1>0, x2>0)                輸入是 ±1 位元加高斯雜訊，網路做二元分類
gated_scalar   y = x1·σ(4·x2)                     閘門斜率 4 剛好在庫的格點 {1, 4} 上（照實揭露）
state_decay    y = y0·exp(−0.7·t)                 衰減率 0.7 不在格點 {0.25,0.5,1,2} 上
=============  =================================  =========================================

狀態判定（:func:`judge_status`，規則見 ``STATUS_RULE``）：

* ``ok``       ：公式留出 NMSE ≤ 0.05、回插後輸出 NMSE ≤ 0.05、得分保留率 ≥ 0.95，
                 而且（若案例宣告了真實形式）主要項與真實形式一致、係數相對誤差 ≤ 20%；
* ``failed``   ：得分保留率 < 0.80，或公式留出 NMSE > 0.30；
* ``imperfect``：其他情況。
數值門檻是事前寫定的；「形式一致」條件是第一次跑完後補上的（見 judge_status 說明）。

規模：每個案例一個單隱藏層 MLP（寬 64、約 200～300 個參數，訓練時加 L1 激活稀疏懲罰）、
訓練 2048 筆、留出 1024 筆、單一種子；這是機制示範，不是研究結論。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .distiller import SymbolicFormulaDistiller, nmse
from .imitator import PathImitator
from .surgery import PlugBackSurgery
from .ticket import ActivationTicketExtractor
from .toy import TinyMLP, count_params, train_tiny_mlp

__all__ = [
    "CaseSpec", "CASES", "get_case", "make_data", "train_case_network", "score_fn_for",
    "judge_status", "run_case", "run_merge", "STATUS_RULE",
]

STATUS_RULE = (
    "ok：公式留出 NMSE ≤ 0.05 且回插輸出 NMSE ≤ 0.05 且得分保留率 ≥ 0.95，"
    "而且（若案例宣告了真實公式形式）主要項集合與真實形式一致、係數相對誤差 ≤ 20%；"
    "failed：得分保留率 < 0.80 或公式留出 NMSE > 0.30；其餘為 imperfect。"
)


CONTROL_DESC = {
    "linear_only": "錯誤公式：只用線性項的基函數庫重新做同樣的稀疏擬合",
    "shuffled": "錯誤公式：保留選中的同一組項，但係數循環錯位（單項時變號）",
}


def judge_status(formula_heldout_error: float, plugged_output_error: float,
                 score_retention: Optional[float], form_recovered: Optional[bool] = None) -> str:
    """依固定門檻判定案例狀態。

    數值門檻在看結果前寫定；「形式一致」這一條是第一次跑完後加上的：當時發現狀態衰減律
    數值上很準，但公式形式並不是真實規律（0.7 不在格點上），只看數值會把它誤標為 ok。
    ``form_recovered=None`` 代表案例沒有可比對的唯一形式（例如 XOR），只看數值。
    """
    r = -math.inf if score_retention is None else score_retention
    if r < 0.80 or formula_heldout_error > 0.30:
        return "failed"
    if (formula_heldout_error <= 0.05 and plugged_output_error <= 0.05 and r >= 0.95
            and form_recovered is not False):
        return "ok"
    return "imperfect"


def check_form(formula, x: torch.Tensor, target: torch.Tensor,
               expected: Optional[Dict[str, float]], major_frac: float = 0.05,
               coef_tol: float = 0.20) -> Dict[str, object]:
    """比對公式的「主要項」與宣告的真實形式。

    主要項：在 x 上 ``|係數|·std(φ)`` ≥ ``major_frac``·std(target) 的項。
    形式一致：主要項名稱集合 == 宣告的項集合，且每項係數相對誤差 ≤ ``coef_tol``。
    宣告的項若不在基函數庫裡，``expressible_in_library`` 為 False，形式必然不一致。
    """
    lib = formula.library
    names = formula.term_names()
    phi = lib.features(x, formula.term_ids)
    tstd = float(target.to(torch.float64).std())
    contrib = [abs(float(c)) * float(phi[:, i].std()) for i, c in enumerate(formula.coefs.tolist())]
    major = {names[i]: float(formula.coefs[i]) for i in range(len(names))
             if tstd > 0 and contrib[i] >= major_frac * tstd}
    out: Dict[str, object] = {"major_terms": sorted(major)}
    if expected is None:
        out.update({"expected_terms": None, "expressible_in_library": None, "form_recovered": None,
                    "coef_rel_errors": None})
        return out
    lib_names = {t.name for t in lib.terms}
    expressible = all(k in lib_names for k in expected)
    rel = {k: (abs(major[k] - v) / abs(v) if k in major else None) for k, v in expected.items()}
    recovered = (expressible and set(major) == set(expected)
                 and all(e is not None and e <= coef_tol for e in rel.values()))
    out.update({"expected_terms": sorted(expected), "expressible_in_library": expressible,
                "form_recovered": bool(recovered),
                "coef_rel_errors": {k: (None if e is None else round(e, 4)) for k, e in rel.items()}})
    return out


# ---------------------------------------------------------------- 案例定義
@dataclass
class CaseSpec:
    id: str
    title: str
    true_rule: str
    input_dim: int
    var_names: List[str]
    task: str  # "regression" | "classification"
    sampler: Callable[[int, torch.Generator], torch.Tensor]
    truth: Callable[[torch.Tensor], torch.Tensor]  # 回歸：真實 y；分類：0/1 標籤
    slice_var: int
    slice_range: Tuple[float, float]
    slice_fixed: List[float]
    hidden: int = 64
    l1_act: float = 1e-2
    steps: int = 3000
    lr: float = 1e-2
    # 真實公式形式（項名 → 真實係數）；None 代表沒有唯一可比對的形式
    expected_terms: Optional[Dict[str, float]] = None
    # 主要對照組種類："linear_only"（只用線性項的庫重擬合）或 "shuffled"（同樣的項、係數錯位）
    control_kind: str = "linear_only"
    extra: Dict[str, object] = field(default_factory=dict)


def _uniform(lo: Sequence[float], hi: Sequence[float]):
    lo_t = torch.tensor(lo, dtype=torch.float32)
    hi_t = torch.tensor(hi, dtype=torch.float32)

    def f(n: int, g: torch.Generator) -> torch.Tensor:
        return lo_t + (hi_t - lo_t) * torch.rand(n, len(lo), generator=g)

    return f


def _xor_sampler(n: int, g: torch.Generator) -> torch.Tensor:
    bits = torch.randint(0, 2, (n, 2), generator=g).to(torch.float32) * 2 - 1
    x12 = bits + 0.25 * torch.randn(n, 2, generator=g)
    x3 = torch.rand(n, 1, generator=g) * 2 - 1
    return torch.cat([x12, x3], dim=1)


CASES: List[CaseSpec] = [
    CaseSpec(
        id="arithmetic", title="算術子電路：線性組合加乘積",
        true_rule="y = 2·x1 − 3·x2 + x1·x2（x3 為干擾輸入）",
        input_dim=3, var_names=["x1", "x2", "x3"], task="regression",
        sampler=_uniform([-1, -1, -1], [1, 1, 1]),
        truth=lambda x: 2 * x[:, 0] - 3 * x[:, 1] + x[:, 0] * x[:, 1],
        slice_var=0, slice_range=(-1.0, 1.0), slice_fixed=[0.0, 0.5, 0.0],
        # x1·x2 項的變異數只佔約 6%，「只用線性項」的對照差距不夠明顯，所以主要對照改用係數錯位
        control_kind="shuffled",
        expected_terms={"x1": 2.0, "x2": -3.0, "x1·x2": 1.0},
    ),
    CaseSpec(
        id="logic_xor", title="邏輯閘子電路：XOR",
        true_rule="y = XOR(x1>0, x2>0)（x1,x2 = ±1 位元 + N(0,0.25²) 雜訊，x3 為干擾）",
        input_dim=3, var_names=["x1", "x2", "x3"], task="classification",
        sampler=_xor_sampler,
        truth=lambda x: ((x[:, 0] > 0) != (x[:, 1] > 0)).to(torch.float32),
        slice_var=0, slice_range=(-1.5, 1.5), slice_fixed=[0.0, 1.0, 0.0],
    ),
    CaseSpec(
        id="gated_scalar", title="門控標量律：閘門控制的乘法",
        true_rule="y = x1·σ(4·x2)（σ 為 sigmoid；x3 為干擾輸入）",
        input_dim=3, var_names=["x1", "x2", "x3"], task="regression",
        sampler=_uniform([-2, -2, -2], [2, 2, 2]),
        truth=lambda x: x[:, 0] * torch.sigmoid(4 * x[:, 1]),
        slice_var=1, slice_range=(-2.0, 2.0), slice_fixed=[1.5, 0.0, 0.0],
        expected_terms={"x1·σ(4·x2)": 1.0},
    ),
    CaseSpec(
        id="state_decay", title="狀態衰減律：指數衰減",
        true_rule="y = y0·exp(−0.7·t)（y0 ∈ [0.5,2], t ∈ [0,3]）",
        input_dim=2, var_names=["y0", "t"], task="regression",
        sampler=_uniform([0.5, 0.0], [2.0, 3.0]),
        truth=lambda x: x[:, 0] * torch.exp(-0.7 * x[:, 1]),
        slice_var=1, slice_range=(0.0, 3.0), slice_fixed=[1.5, 0.0],
        expected_terms={"y0·exp(−0.7·t)": 1.0},
    ),
]


def get_case(case_id: str) -> CaseSpec:
    for c in CASES:
        if c.id == case_id:
            return c
    raise KeyError(case_id)


def make_data(spec: CaseSpec, n_train: int, n_held: int, seed: int):
    """產生訓練與留出資料（兩者用不同的亂數流，互不重疊）。"""
    g_tr = torch.Generator().manual_seed(10_000 + seed)
    g_he = torch.Generator().manual_seed(20_000 + seed)
    x_tr = spec.sampler(n_train, g_tr)
    x_he = spec.sampler(n_held, g_he)
    return x_tr, spec.truth(x_tr), x_he, spec.truth(x_he)


def score_fn_for(task: str) -> Tuple[Callable[[torch.Tensor, torch.Tensor], float], str]:
    """回歸用 R²（相對真實規律），分類用準確率（隨機猜為 0.5）。"""
    if task == "regression":
        def r2(out, y):
            out = out.reshape(-1).to(torch.float64)
            y = y.reshape(-1).to(torch.float64)
            return float(1 - torch.sum((out - y) ** 2) / torch.sum((y - y.mean()) ** 2))
        return r2, "R²（相對真實規律，留出資料）"

    def acc(out, y):
        return float(((out.reshape(-1) > 0).to(torch.float32) == y.reshape(-1)).to(torch.float32).mean())
    return acc, "準確率（留出資料，隨機猜 = 0.5）"


def train_case_network(spec: CaseSpec, x_tr, y_tr, seed: int, steps: Optional[int] = None) -> TinyMLP:
    net = TinyMLP(spec.input_dim, spec.hidden, 1, "relu", seed=seed)
    train_tiny_mlp(net, x_tr, y_tr, loss="mse" if spec.task == "regression" else "bce",
                   steps=steps or spec.steps, lr=spec.lr, l1_act=spec.l1_act)
    net.eval()
    return net


def _slice(spec: CaseSpec, n: int = 101) -> torch.Tensor:
    xs = torch.linspace(spec.slice_range[0], spec.slice_range[1], n)
    x = torch.tensor(spec.slice_fixed, dtype=torch.float32).repeat(n, 1)
    x[:, spec.slice_var] = xs
    return x


def _r(v, nd=6):
    if v is None:
        return None
    v = float(v)
    return round(v, nd) if math.isfinite(v) else None


# ---------------------------------------------------------------- 單一案例流程
def run_case(spec: CaseSpec, seed: int = 0, n_train: int = 2048, n_held: int = 1024,
             steps: Optional[int] = None, sufficiency: float = 0.001, n_probe: int = 256) -> Dict[str, object]:
    """跑完一個案例的第五章流程，回傳看板格式的字典（另附少量額外欄位）。"""
    x_tr, y_tr, x_he, y_he = make_data(spec, n_train, n_held, seed)
    score_fn, score_name = score_fn_for(spec.task)

    # 1) 訓練小網路學會規律
    net = train_case_network(spec, x_tr, y_tr, seed, steps)
    with torch.no_grad():
        net_score = score_fn(net(x_he)[:, 0], y_he)

    # 2) 激活彩票：在「這個問題」的探針輸入上統計 fc1 之後 ReLU 的激活
    probe = x_tr[:n_probe]
    ticket = ActivationTicketExtractor(net, "act").extract(probe, sufficiency=sufficiency)
    surgery = PlugBackSurgery(net, ticket.neuron_indices, "fc1", "fc2")

    # 對照：切掉同樣數量的「非彩票」神經元，輸出誤差應小得多
    g_ctrl = torch.Generator().manual_seed(30_000 + seed)
    rand_idx = ticket.complement(min(ticket.size, ticket.layer_width - ticket.size), g_ctrl)
    rand_surg = PlugBackSurgery(net, rand_idx, "fc1", "fc2")
    with torch.no_grad():
        f0_he = surgery.outputs(x_he, ablate=False)
        rand_abl_err = nmse(rand_surg.outputs(x_he, ablate=True), f0_he)

    # 3) 子路徑輸出（模仿與擬合的共同目標）；留出資料只用來評估
    t_tr = surgery.subpath_output(x_tr)
    t_he = surgery.subpath_output(x_he)

    # 4) 路徑模仿
    imit = PathImitator(spec.input_dim, hidden=8, seed=seed)
    imit_rep = imit.fit(x_tr, t_tr)
    imit_he = imit.evaluate(x_he, t_he)

    # 5) 符號公式擬合（只看訓練資料）
    dist = SymbolicFormulaDistiller(var_names=spec.var_names, seed=seed)
    formula = dist.fit(x_tr, t_tr)
    f_he_err = dist.evaluate(x_he, t_he)

    # 6) 回插手術（留出資料上量測）＋逐位還原檢查
    before = PlugBackSurgery.state_bytes(net)
    pb = surgery.measure(formula, x_he, y_he, score_fn)
    after = PlugBackSurgery.state_bytes(net)
    pb["restored_bit_exact"] = before == after

    # 7) 對照：錯誤的公式。兩種都算，依案例設定挑一種當主要對照，另一種放 control_alt
    controls = {}
    ldist = SymbolicFormulaDistiller(families=("linear",), var_names=spec.var_names, seed=seed)
    lform = ldist.fit(x_tr, t_tr)
    controls["linear_only"] = (CONTROL_DESC["linear_only"], lform)
    controls["shuffled"] = (CONTROL_DESC["shuffled"], formula.shuffled())
    ctrl_out = {}
    for kind, (desc, cf) in controls.items():
        cpb = surgery.measure(cf, x_he, y_he, score_fn)
        ctrl_out[kind] = {
            "kind": kind,
            "description": desc,
            "formula_text": cf.text(),
            "heldout_error": _r(nmse(cf(x_he), t_he)),
            "score_retention": _r(cpb["score_retention"]),
            "plugged_output_error": _r(cpb["plugged_output_error"]),
        }
    alt_kind = "shuffled" if spec.control_kind == "linear_only" else "linear_only"

    form = check_form(formula, x_he, t_he, spec.expected_terms)
    # 公式相對真實規律的誤差（扣掉常數偏移，因為子路徑輸出不含輸出偏置）
    if spec.task == "regression":
        with torch.no_grad():
            fx = formula(x_he).to(torch.float64)
            yt = y_he.to(torch.float64)
            truth_err = nmse(fx - (fx - yt).mean(), yt)
    else:
        truth_err = None
    status = judge_status(f_he_err, pb["plugged_output_error"], pb["score_retention"],
                          form["form_recovered"])

    # 8) 一維切線取樣（同一尺度：分類案例轉成機率）
    xs = _slice(spec)
    with torch.no_grad():
        truth_s = spec.truth(xs)
        net_s = surgery.outputs(xs, ablate=False)
        plug_s = surgery.outputs(xs, formula=formula, ablate=True)
    if spec.task == "classification":
        net_s, plug_s = torch.sigmoid(net_s), torch.sigmoid(plug_s)

    note = (
        f"{STATUS_RULE} 本案：公式留出 NMSE={f_he_err:.4f}、回插輸出 NMSE={pb['plugged_output_error']:.4f}、"
        f"保留率={_fmt(pb['score_retention'])}。samples.formula 是「切除子路徑＋接上公式」後整個網路的輸出"
        f"（與 network 同尺度）{'，分類案例已轉成 sigmoid 機率，truth 為 0/1 標籤' if spec.task == 'classification' else ''}。"
    )
    if form["form_recovered"] is None:
        note += " 本案沒有唯一可比對的公式形式（XOR 的真實規律是符號函數、網路輸出的是 logit），只依數值門檻判定。"
    elif form["form_recovered"]:
        note += f" 主要項 {form['major_terms']} 與真實形式一致，係數相對誤差 {form['coef_rel_errors']}。"
    elif not form["expressible_in_library"]:
        note += (f" 真實形式 {form['expected_terms']} 的常數不在基函數庫格點上，公式只能用其他項近似"
                 f"（主要項 {form['major_terms']}），數值可以很準但這不是規律的還原。")
    else:
        note += f" 主要項 {form['major_terms']} 與真實形式 {form['expected_terms']} 不一致或係數偏差過大。"
    if spec.task == "classification":
        note += (" 準確率保留率的參考點：常數公式約得 0.5（隨機猜）；系統性錯誤的公式可以低於 0.5"
                 "（例如係數錯位的對照）。")

    return {
        "id": spec.id,
        "title": spec.title,
        "true_rule": spec.true_rule,
        "input_dim": spec.input_dim,
        "network": {
            "params": count_params(net),
            "heldout_score": _r(net_score),
            "score_name": score_name,
            "hidden_width": spec.hidden,
            "l1_activation_penalty": spec.l1_act,
            "n_train": n_train,
            "n_heldout": n_held,
        },
        "ticket": {
            "layer": "act（fc1 之後的 ReLU 輸出）",
            "layer_width": ticket.layer_width,
            "neuron_indices": ticket.neuron_indices,
            "mask_size": ticket.size,
            "probe_inputs": ticket.n_probe,
            "selection_rule": "依平均絕對激活排序，取「只保留這些神經元時輸出 NMSE ≤ ε」的最小集合",
            "sufficiency_epsilon": sufficiency,
            "sufficiency_error": _r(ticket.sufficiency_error),
            "activation_mass_covered": _r(ticket.mass_covered),
            "random_same_size_ablation_output_error": _r(rand_abl_err),
            "random_ablation_count": len(rand_idx),
            "random_ablation_note": "對照：切掉同數量（非彩票不足時取全部非彩票）的隨機非彩票神經元。"
                                    "由於彩票是依「只保留彩票時輸出 NMSE ≤ ε」選的，這個對照幾乎必然很小，屬於近乎由構造決定的檢查。",
        },
        "imitation": {
            "error_name": "NMSE（相對子路徑輸出變異數）",
            "train_error": _r(imit_rep["train_error"]),
            "heldout_error": _r(imit_he),
            "imitator_params": imit.n_params,
        },
        "formula": {
            "text": formula.text(),
            "n_terms": formula.n_terms,
            "library_size": dist.report["library_size"],
            "fit_error": _r(dist.report["fit_error"]),
            "heldout_error": _r(f_he_err),
            "error_name": "NMSE（相對子路徑輸出變異數）",
            "terms": formula.term_names(),
            "truth_heldout_error": _r(truth_err),
            "truth_error_name": "公式（扣除常數偏移後）相對真實規律的 NMSE，留出資料；分類案例為 null",
            **form,
        },
        "plugback": {
            "ablated_output_error": _r(pb["ablated_output_error"]),
            "plugged_output_error": _r(pb["plugged_output_error"]),
            "score_original": _r(pb["score_original"]),
            "score_ablated": _r(pb["score_ablated"]),
            "score_plugged": _r(pb["score_plugged"]),
            "score_retention": _r(pb["score_retention"]),
            "replaced_params": pb["replaced_params"],
            "replaced_bytes": pb["replaced_bytes"],
            "formula_bytes": pb["formula_bytes"],
            "compression_ratio": _r(pb["compression_ratio"], 3),
            "restored_bit_exact": bool(pb["restored_bit_exact"]),
            "error_name": "NMSE（相對原網路輸出變異數，留出資料）",
        },
        "control": ctrl_out[spec.control_kind],
        "control_alt": ctrl_out[alt_kind],
        "samples": {
            "x_label": spec.var_names[spec.slice_var] + "（其餘輸入固定為 "
            + ", ".join(f"{n}={v:g}" for i, (n, v) in enumerate(zip(spec.var_names, spec.slice_fixed))
                        if i != spec.slice_var) + "）",
            "x": [round(float(v), 5) for v in xs[:, spec.slice_var]],
            "truth": [round(float(v), 5) for v in truth_s],
            "network": [round(float(v), 5) for v in net_s],
            "formula": [round(float(v), 5) for v in plug_s],
        },
        "status": status,
        "note": note,
    }


def _fmt(v):
    return "null" if v is None else f"{v:.4f}"


# ---------------------------------------------------------------- 子路徑合併
def run_merge(seed: int = 0, n_train: int = 2048, n_held: int = 1024, steps: int = 1500,
              hidden: int = 64) -> Dict[str, object]:
    """第五章第 1 點：把捐贈網路在問題 A 上的激活彩票直接合併進主模組。

    * 兩個網路同結構：``TinyMLP(3, 64, 2)``，輸出 0 = 問題 A（門控標量律 y = x1·σ(4·x2)），
      輸出 1 = 問題 B（y = sin(π·x3/2)），輸入都取自 [−2, 2]³。
    * 捐贈網路只在輸出 0 上訓練問題 A；主模組只在輸出 1 上訓練問題 B，
      其輸出 0 那一列初始化為 0 且不接收梯度，所以合併前完全沒有問題 A 的能力。
    * 合併：捐贈網路的彩票神經元 → 主模組在自己任務上最不活躍的神經元位置。
    * 對照：改合併同樣數量的捐贈網路「非彩票」神經元。
    """
    spec_a = get_case("gated_scalar")
    x_tr, ya_tr, x_he, ya_he = make_data(spec_a, n_train, n_held, seed)
    yb_tr = torch.sin(0.5 * math.pi * x_tr[:, 2])
    yb_he = torch.sin(0.5 * math.pi * x_he[:, 2])
    r2, _ = score_fn_for("regression")

    donor = TinyMLP(3, hidden, 2, seed=seed + 1, zero_out_rows=[1])
    train_tiny_mlp(donor, x_tr, ya_tr, steps=steps, l1_act=spec_a.l1_act, out_rows=[0])
    host = TinyMLP(3, hidden, 2, seed=seed + 2, zero_out_rows=[0])
    train_tiny_mlp(host, x_tr, yb_tr, steps=steps, l1_act=spec_a.l1_act, out_rows=[1])

    ticket = ActivationTicketExtractor(donor, "act").extract(x_tr[:256], sufficiency=0.001, out_index=0)
    slots = ActivationTicketExtractor(host, "act").free_slots(x_tr[:256], ticket.size)

    def scores(m):
        with torch.no_grad():
            out = m(x_he)
        return r2(out[:, 0], ya_he), r2(out[:, 1], yb_he)

    a_before, b_before = scores(host)
    merged = TinyMLP(3, hidden, 2, seed=0)
    merged.load_state_dict(host.state_dict())
    info = ActivationTicketExtractor.merge_into(donor, merged, ticket.neuron_indices, "fc1", "fc2",
                                                out_rows=[0], host_slots=slots)
    a_after, b_after = scores(merged)

    # 對照：同數量的非彩票神經元
    g = torch.Generator().manual_seed(40_000 + seed)
    k_ctrl = min(ticket.size, ticket.layer_width - ticket.size)
    ctrl_src = ticket.complement(k_ctrl, g)
    ctrl = TinyMLP(3, hidden, 2, seed=0)
    ctrl.load_state_dict(host.state_dict())
    ActivationTicketExtractor.merge_into(donor, ctrl, ctrl_src, "fc1", "fc2", out_rows=[0],
                                         host_slots=slots[:k_ctrl])
    a_ctrl, b_ctrl = scores(ctrl)
    donor_a, _ = scores(donor)

    return {
        "description": (
            "捐贈網路只學問題 A（y = x1·σ(4·x2)，輸出 0），主模組只學問題 B（y = sin(π·x3/2)，輸出 1），"
            f"兩者同為 TinyMLP(3→{hidden}→2)。把捐贈網路在問題 A 探針輸入上的 {ticket.size} 個高激活神經元"
            "（進入權重、偏置、輸出 0 的權重與偏置）直接搬進主模組最不活躍的神經元位置。"
        ),
        "score_before_merge": _r(a_before),
        "score_after_merge": _r(a_after),
        "score_name": "問題 A 的 R²（留出資料）",
        "donor_score": _r(donor_a),
        "ticket_size": ticket.size,
        "host_slots": info["dst"],
        "params_moved": info["params_moved"],
        "host_task_b_score_before": _r(b_before),
        "host_task_b_score_after": _r(b_after),
        "control_description": f"改搬捐贈網路 {k_ctrl} 個隨機非彩票神經元（同樣落點）",
        "control_score_after_merge": _r(a_ctrl),
        "control_task_b_score_after": _r(b_ctrl),
    }
