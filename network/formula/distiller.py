"""符號公式蒸餾器（藍圖第五章第 2 點：顯式公式擬合）。

做什麼
------
用一個「顯式基函數庫」把一個標量函數 ``y = g(x)``（通常是某條神經元子路徑對輸出的貢獻）
做稀疏擬合，自動篩掉不需要的項，輸出：

* 人類可讀的公式字串（例如 ``y = 2.003·x1 − 2.998·x2 + 0.997·x1·x2 + 0.012``）；
* 可呼叫的公式算子 :class:`SymbolicFormula`（輸入 ``[N, d]`` 張量，輸出 ``[N]`` 張量）；
* 擬合誤差、驗證誤差、選中項數與基函數庫大小；
* 真實的二進位編碼（:meth:`SymbolicFormula.to_bytes`），用來計算「公式所需位元組」。

基函數庫家族（:class:`BasisLibrary`）
-----------------------------------
* ``linear``   ：x_i
* ``poly``     ：x_i²、x_i·x_j、x_i³
* ``rational`` ：1/(1+x_i²)、x_i/(1+x_i²)
* ``periodic`` ：sin(π·x_i)、cos(π·x_i)
* ``exp_decay``：exp(−a·x_i)、x_i·exp(−a·x_j)，a ∈ {0.25, 0.5, 1, 2}
* ``gate``     ：σ(k·x_i)、x_i·σ(k·x_j)、σ(k·x_i)·σ(k·x_j)，k ∈ {1, 4}

這些常數格點（a、k）是固定的；真實規律的常數若不在格點上，擬合只能用多項近似，
示範裡刻意保留了一個不在格點上的案例（狀態衰減律 0.7），讓它照實呈現不完美。

稀疏篩選演算法（自己實作的最小版本，不是橋接）
---------------------------------------------
1. 把擬合資料再切成「擬合子集」與「驗證子集」（留出資料完全不參與）。
2. 貪婪前向選擇（正交匹配追蹤 OMP 的變體）：每一步挑與殘差相關性最高的項；
   相關性在最大值 1% 以內的候選，優先挑「複雜度」較低的項（簡單優先）。
3. 對 k = 1..max_terms 記錄驗證 NMSE；選「驗證誤差不超過最佳值 + 容忍度」的最小 k。
4. 反向剪枝：逐一嘗試移除每一項，若驗證誤差仍在容忍度內就移除。
5. 奧坎局部搜尋：在「驗證誤差仍在容忍度內」的前提下嘗試「移除一項／一換一／一換二」，
   接受總複雜度更低（或同複雜度、誤差更低）的公式。這一步是為了處理基函數庫裡高度相關的項
   （例如 −3·x2·exp(−x1/3) 幾乎等於 −3·x2 + x1·x2）：在數值上分不出來時偏好較簡單的寫法。
6. 用全部擬合資料（擬合子集 + 驗證子集）做最小平方重擬合，係數存成 float32。

容忍度預設 ``err ≤ best·1.1 + 5e-5``（NMSE）。絕對容忍度若太大（例如 2e-4），
``3.08·x1/(1+x1²)`` 這種「比較簡單的別名」就會取代 ``1.5·x1 + 0.5·sin(π·x1)``；
測試裡有這個案例。基函數庫高度相關這件事本身是限制：雜訊大時別名無法分辨。

對應藍圖：第五章「路徑模仿與顯式公式擬合（真知識蒸餾 network/formula）」。
規模：基函數庫在 d=3 時約 80 項，擬合資料數千筆，全部在 CPU、float64 上計算。
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

__all__ = [
    "BasisTerm",
    "BasisLibrary",
    "SymbolicFormula",
    "SymbolicFormulaDistiller",
    "nmse",
    "FAMILIES",
]

# 家族清單；順序固定，因為編碼時用位元遮罩記錄啟用了哪些家族
FAMILIES: Tuple[str, ...] = ("linear", "poly", "rational", "periodic", "exp_decay", "gate")

# 固定的常數格點（公開寫明，避免「格點剛好等於答案」被誤認為真的發現了常數）
DECAY_RATES: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0)
GATE_SLOPES: Tuple[float, ...] = (1.0, 4.0)

_FORMAT_VERSION = 1


def nmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """正規化均方誤差：MSE(pred, target) / Var(target)。

    目標變異數極小時退回原始 MSE（避免除以 0 產生 inf）。
    """
    pred = pred.detach().reshape(-1).to(torch.float64)
    target = target.detach().reshape(-1).to(torch.float64)
    mse = torch.mean((pred - target) ** 2).item()
    var = torch.var(target, unbiased=False).item()
    if var < 1e-12:
        return float(mse)
    return float(mse / var)


@dataclass(frozen=True)
class BasisTerm:
    """基函數庫中的一項。

    ``fn`` 接收 ``[N, d]`` 的 float64 張量、回傳 ``[N]``；``complexity`` 越小越簡單，
    在相關性接近時優先選簡單的項。
    """

    term_id: int
    family: str
    name: str
    complexity: int
    fn: Callable[[torch.Tensor], torch.Tensor] = field(compare=False, repr=False)


def _sig(z: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(z)


def _fmt_const(c: float) -> str:
    # 常數顯示：整數就不帶小數點
    return str(int(c)) if float(c).is_integer() else f"{c:g}"


class BasisLibrary:
    """顯式基函數庫。

    參數
    ----
    input_dim:   輸入維度 d。
    families:    要啟用的家族（預設全部）；對照組「只用線性項」就傳 ``("linear",)``。
    var_names:   變數顯示名稱（預設 x1..xd），只影響公式字串，不影響計算。

    項的編號（term_id）由 (input_dim, families) 決定且穩定，編碼與解碼兩端只要用同一組
    參數重建函數庫，就能還原同樣的項。
    """

    def __init__(
        self,
        input_dim: int,
        families: Sequence[str] = FAMILIES,
        var_names: Optional[Sequence[str]] = None,
    ) -> None:
        if input_dim < 1 or input_dim > 255:
            raise ValueError("input_dim 必須在 1..255 之間（編碼用一個位元組記錄）")
        unknown = [f for f in families if f not in FAMILIES]
        if unknown:
            raise ValueError(f"未知的基函數家族：{unknown}；可用：{FAMILIES}")
        self.input_dim = int(input_dim)
        # 依固定順序保存，確保 term_id 穩定
        self.families: Tuple[str, ...] = tuple(f for f in FAMILIES if f in set(families))
        self.var_names: List[str] = (
            list(var_names) if var_names is not None else [f"x{i + 1}" for i in range(input_dim)]
        )
        if len(self.var_names) != input_dim:
            raise ValueError("var_names 長度必須等於 input_dim")
        self.terms: List[BasisTerm] = []
        self._build()

    # ------------------------------------------------------------------ 建庫
    def _add(self, family: str, name: str, complexity: int, fn) -> None:
        self.terms.append(BasisTerm(len(self.terms), family, name, complexity, fn))

    def _build(self) -> None:
        d = self.input_dim
        v = self.var_names
        fams = set(self.families)
        if "linear" in fams:
            for i in range(d):
                self._add("linear", v[i], 1, lambda x, i=i: x[:, i])
        if "poly" in fams:
            for i in range(d):
                self._add("poly", f"{v[i]}²", 2, lambda x, i=i: x[:, i] ** 2)
            for i in range(d):
                for j in range(i + 1, d):
                    self._add("poly", f"{v[i]}·{v[j]}", 2, lambda x, i=i, j=j: x[:, i] * x[:, j])
            for i in range(d):
                self._add("poly", f"{v[i]}³", 3, lambda x, i=i: x[:, i] ** 3)
        if "rational" in fams:
            for i in range(d):
                self._add("rational", f"1/(1+{v[i]}²)", 3, lambda x, i=i: 1.0 / (1.0 + x[:, i] ** 2))
                self._add(
                    "rational", f"{v[i]}/(1+{v[i]}²)", 3, lambda x, i=i: x[:, i] / (1.0 + x[:, i] ** 2)
                )
        if "periodic" in fams:
            for i in range(d):
                self._add("periodic", f"sin(π·{v[i]})", 3, lambda x, i=i: torch.sin(math.pi * x[:, i]))
                self._add("periodic", f"cos(π·{v[i]})", 3, lambda x, i=i: torch.cos(math.pi * x[:, i]))
        if "exp_decay" in fams:
            for i in range(d):
                for a in DECAY_RATES:
                    self._add(
                        "exp_decay", f"exp(−{_fmt_const(a)}·{v[i]})", 3,
                        lambda x, i=i, a=a: torch.exp(-a * x[:, i]),
                    )
            for i in range(d):
                for j in range(d):
                    if i == j:
                        continue
                    for a in DECAY_RATES:
                        self._add(
                            "exp_decay", f"{v[i]}·exp(−{_fmt_const(a)}·{v[j]})", 4,
                            lambda x, i=i, j=j, a=a: x[:, i] * torch.exp(-a * x[:, j]),
                        )
        if "gate" in fams:
            for i in range(d):
                for k in GATE_SLOPES:
                    self._add(
                        "gate", f"σ({_fmt_const(k)}·{v[i]})", 3,
                        lambda x, i=i, k=k: _sig(k * x[:, i]),
                    )
            for i in range(d):
                for j in range(d):
                    if i == j:
                        continue
                    for k in GATE_SLOPES:
                        self._add(
                            "gate", f"{v[i]}·σ({_fmt_const(k)}·{v[j]})", 4,
                            lambda x, i=i, j=j, k=k: x[:, i] * _sig(k * x[:, j]),
                        )
            for i in range(d):
                for j in range(i + 1, d):
                    for k in GATE_SLOPES:
                        self._add(
                            "gate", f"σ({_fmt_const(k)}·{v[i]})·σ({_fmt_const(k)}·{v[j]})", 5,
                            lambda x, i=i, j=j, k=k: _sig(k * x[:, i]) * _sig(k * x[:, j]),
                        )

    # ------------------------------------------------------------------ 介面
    def __len__(self) -> int:
        return len(self.terms)

    @property
    def family_mask(self) -> int:
        """啟用家族的位元遮罩（寫進公式編碼的檔頭）。"""
        return sum(1 << FAMILIES.index(f) for f in self.families)

    @classmethod
    def from_mask(cls, input_dim: int, mask: int, var_names=None) -> "BasisLibrary":
        fams = [f for b, f in enumerate(FAMILIES) if mask & (1 << b)]
        return cls(input_dim, fams, var_names)

    def features(self, x: torch.Tensor, term_ids: Optional[Sequence[int]] = None) -> torch.Tensor:
        """計算特徵矩陣 ``[N, L]``（float64）。"""
        x = x.detach().to(torch.float64)
        if x.dim() != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"輸入必須是 [N, {self.input_dim}]，收到 {tuple(x.shape)}")
        ids = range(len(self.terms)) if term_ids is None else term_ids
        cols = [self.terms[t].fn(x) for t in ids]
        if not cols:
            return torch.zeros(x.shape[0], 0, dtype=torch.float64)
        return torch.stack(cols, dim=1)


class SymbolicFormula:
    """可呼叫的顯式公式算子：``y = intercept + Σ coef_t · φ_t(x)``。

    係數以 float32 儲存（與編碼格式一致，所以編碼→解碼是逐位元還原的）。
    呼叫時輸入 ``[N, d]`` 張量，輸出 ``[N]`` 張量，dtype 與輸入相同。
    """

    def __init__(self, library: BasisLibrary, term_ids: Sequence[int], coefs: Sequence[float], intercept: float):
        if len(term_ids) != len(coefs):
            raise ValueError("term_ids 與 coefs 長度不一致")
        self.library = library
        self.term_ids: List[int] = [int(t) for t in term_ids]
        # 先轉 float32 再存，確保與編碼內容完全一致
        self.coefs = torch.tensor(list(coefs), dtype=torch.float32)
        self.intercept = torch.tensor(float(intercept), dtype=torch.float32)

    @property
    def n_terms(self) -> int:
        return len(self.term_ids)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        phi = self.library.features(x, self.term_ids)  # float64
        y = phi @ self.coefs.to(torch.float64) + self.intercept.to(torch.float64)
        return y.to(x.dtype if x.is_floating_point() else torch.float32)

    # ---------------------------------------------------------------- 文字
    def text(self, digits: int = 3, lhs: str = "y") -> str:
        """人類可讀字串；項依係數絕對值由大到小排列，常數項放最後。"""
        order = sorted(range(self.n_terms), key=lambda i: -abs(float(self.coefs[i])))
        parts: List[str] = []
        for rank, i in enumerate(order):
            c = float(self.coefs[i])
            name = self.library.terms[self.term_ids[i]].name
            mag = f"{abs(c):.{digits}f}"
            if rank == 0:
                parts.append(f"{'−' if c < 0 else ''}{mag}·{name}")
            else:
                parts.append(f"{'−' if c < 0 else '+'} {mag}·{name}")
        b = float(self.intercept)
        if not parts:
            parts.append(f"{b:.{digits}f}")
        else:
            parts.append(f"{'−' if b < 0 else '+'} {abs(b):.{digits}f}")
        return f"{lhs} = " + " ".join(parts)

    def shuffled(self) -> "SymbolicFormula":
        """對照組用的「錯誤公式」：保留同樣的項，但把係數循環錯位（每一項都拿到別項的係數）。

        只有一項時無法錯位，改為把係數變號。常數項保持不變。
        """
        c = self.coefs.tolist()
        new = c[1:] + c[:1] if len(c) >= 2 else [-v for v in c]
        return SymbolicFormula(self.library, self.term_ids, new, float(self.intercept))

    def term_names(self) -> List[str]:
        return [self.library.terms[t].name for t in self.term_ids]

    # ---------------------------------------------------------------- 編碼
    def to_bytes(self) -> bytes:
        """真實二進位編碼：

        檔頭 ``<BBBH``（版本、輸入維度、家族遮罩、項數）共 5 位元組，
        接著 float32 常數項 4 位元組，再接每項 ``<Hf``（uint16 項編號 + float32 係數）6 位元組。
        基函數庫本身是共用程式碼（如同激活函數的程式碼），不計入。
        """
        out = bytearray(struct.pack("<BBBH", _FORMAT_VERSION, self.library.input_dim,
                                    self.library.family_mask, self.n_terms))
        out += struct.pack("<f", float(self.intercept))
        for t, c in zip(self.term_ids, self.coefs.tolist()):
            out += struct.pack("<Hf", t, c)
        return bytes(out)

    @classmethod
    def from_bytes(cls, blob: bytes, var_names=None) -> "SymbolicFormula":
        ver, d, mask, n = struct.unpack_from("<BBBH", blob, 0)
        if ver != _FORMAT_VERSION:
            raise ValueError(f"不支援的公式編碼版本 {ver}")
        (b,) = struct.unpack_from("<f", blob, 5)
        ids, coefs = [], []
        off = 9
        for _ in range(n):
            t, c = struct.unpack_from("<Hf", blob, off)
            ids.append(t)
            coefs.append(c)
            off += 6
        if off != len(blob):
            raise ValueError("公式編碼長度不符")
        lib = BasisLibrary.from_mask(d, mask, var_names)
        return cls(lib, ids, coefs, b)

    def n_bytes(self) -> int:
        return len(self.to_bytes())


def _lstsq(phi: torch.Tensor, y: torch.Tensor, ridge: float = 1e-8) -> Tuple[torch.Tensor, float]:
    """含常數項的最小平方（加極小嶺項提高數值穩定）。回傳 (係數, 常數項)。"""
    if phi.shape[1] == 0:
        return torch.zeros(0, dtype=torch.float64), float(y.mean())
    mu = phi.mean(0)
    ym = y.mean()
    a = phi - mu
    gram = a.T @ a + ridge * phi.shape[0] * torch.eye(a.shape[1], dtype=torch.float64)
    w = torch.linalg.solve(gram, a.T @ (y - ym))
    b = float(ym - mu @ w)
    return w, b


class SymbolicFormulaDistiller:
    """稀疏符號擬合器。

    參數
    ----
    max_terms:  前向選擇最多選幾項。
    val_fraction: 從擬合資料中切出多少比例做驗證（選項數、剪枝用）；留出資料不在這裡。
    rel_tol / abs_tol: 驗證 NMSE 的容忍度：``err ≤ best·(1+rel_tol) + abs_tol`` 視為「一樣好」。
    families:   基函數家族（對照組可只給 ``("linear",)``）。
    seed:       切分驗證子集的亂數種子（用本地 Generator，不動全域亂數）。
    """

    def __init__(
        self,
        max_terms: int = 6,
        val_fraction: float = 0.25,
        rel_tol: float = 0.10,
        abs_tol: float = 5e-5,
        families: Sequence[str] = FAMILIES,
        var_names: Optional[Sequence[str]] = None,
        seed: int = 0,
        local_search_rounds: int = 8,
        pair_pool: int = 8,
    ) -> None:
        self.local_search_rounds = int(local_search_rounds)
        self.pair_pool = int(pair_pool)
        self.max_terms = int(max_terms)
        self.val_fraction = float(val_fraction)
        self.rel_tol = float(rel_tol)
        self.abs_tol = float(abs_tol)
        self.families = tuple(families)
        self.var_names = var_names
        self.seed = int(seed)
        self.library: Optional[BasisLibrary] = None
        self.formula: Optional[SymbolicFormula] = None
        self.report: Dict[str, object] = {}

    def _ok(self, err: float, best: float) -> bool:
        return err <= best * (1.0 + self.rel_tol) + self.abs_tol

    def _top_corr(self, phi, z, y, sel, usable, exclude) -> List[int]:
        """與目前殘差相關性最高的前 ``pair_pool`` 個可用項（排除 ``exclude``）。"""
        w, b = _lstsq(phi[:, sel], y)
        resid = y - (phi[:, sel] @ w + b if sel else b)
        corr = (z.T @ (resid - resid.mean())).abs()
        corr[~usable] = -1.0
        for s_ in exclude:
            corr[s_] = -1.0
        return [int(t) for t in torch.argsort(corr, descending=True)[: self.pair_pool] if float(corr[t]) > 0]

    def fit(self, x: torch.Tensor, y: torch.Tensor) -> SymbolicFormula:
        """在 (x, y) 上做稀疏擬合，回傳公式算子；細節記錄在 ``self.report``。"""
        x = x.detach().to(torch.float64)
        y = y.detach().reshape(-1).to(torch.float64)
        if x.shape[0] != y.shape[0]:
            raise ValueError("x 與 y 筆數不一致")
        lib = BasisLibrary(x.shape[1], self.families, self.var_names)
        self.library = lib

        # 1) 切出驗證子集（本地亂數產生器）
        g = torch.Generator().manual_seed(self.seed)
        perm = torch.randperm(x.shape[0], generator=g)
        n_val = max(8, int(round(self.val_fraction * x.shape[0])))
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
        phi_all = lib.features(x)
        # 去掉在資料上幾乎是常數的特徵（無法與常數項區分）
        std = phi_all[tr_idx].std(0)
        usable = (std > 1e-9) & torch.isfinite(phi_all).all(0)
        phi_tr, y_tr = phi_all[tr_idx], y[tr_idx]
        phi_va, y_va = phi_all[val_idx], y[val_idx]
        z_tr = (phi_tr - phi_tr.mean(0)) / std.clamp_min(1e-12)
        complexity = torch.tensor([t.complexity for t in lib.terms], dtype=torch.float64)

        def val_err(sel: List[int]) -> float:
            w, b = _lstsq(phi_tr[:, sel], y_tr)
            pred = phi_va[:, sel] @ w + b if sel else torch.full_like(y_va, b)
            return nmse(pred, y_va)

        # 2) 貪婪前向選擇（OMP 變體），簡單優先打破平手
        selected: List[int] = []
        path: List[Tuple[List[int], float]] = [([], val_err([]))]
        for _ in range(min(self.max_terms, int(usable.sum()))):
            w, b = _lstsq(phi_tr[:, selected], y_tr)
            resid = y_tr - (phi_tr[:, selected] @ w + b if selected else b)
            corr = (z_tr.T @ (resid - resid.mean())).abs() / max(1, len(y_tr))
            corr[~usable] = -1.0
            for s in selected:
                corr[s] = -1.0
            top = float(corr.max())
            if top <= 1e-12:
                break
            near = torch.nonzero(corr >= 0.99 * top).reshape(-1)
            # 候選中取複雜度最低者；同複雜度取相關性最高者
            best = min(near.tolist(), key=lambda t: (float(complexity[t]), -float(corr[t])))
            selected = selected + [best]
            path.append((list(selected), val_err(selected)))

        # 3) 選「驗證誤差在容忍度內」的最小項數
        best_err = min(e for _, e in path)
        chosen = next(sel for sel, e in path if self._ok(e, best_err))

        # 4) 反向剪枝
        changed = True
        while changed and chosen:
            changed = False
            for t in sorted(chosen, key=lambda t: -float(complexity[t])):
                trial = [s for s in chosen if s != t]
                if self._ok(val_err(trial), best_err):
                    chosen = trial
                    changed = True
                    break

        # 4b) 奧坎局部搜尋：在「驗證誤差仍在容忍度內」的前提下，降低總複雜度
        #     動作：移除一項／一換一／一換二；接受條件：總複雜度更低，或同複雜度但驗證誤差更低。
        def total_c(sel: List[int]) -> float:
            return float(sum(float(complexity[t]) for t in sel))

        cand_all = [t for t in range(len(lib)) if bool(usable[t])]
        cur_err = val_err(chosen)
        for _ in range(self.local_search_rounds):
            best_move: Optional[Tuple[float, float, List[int]]] = None
            cur_key = (total_c(chosen), cur_err)
            moves: List[List[int]] = []
            for t in chosen:
                rest = [s for s in chosen if s != t]
                moves.append(rest)
                moves.extend(rest + [u] for u in cand_all if u not in chosen)
                # 一換二：先從「移除 t 後的殘差」最相關的前 M 項挑第一項 u，
                # 再從「加入 u 後的殘差」最相關的前 M 項挑第二項 v（貪婪兩步，控制計算量）
                for u in self._top_corr(phi_tr, z_tr, y_tr, rest, usable, chosen):
                    for v in self._top_corr(phi_tr, z_tr, y_tr, rest + [u], usable, chosen + [u]):
                        moves.append(rest + [u, v])
            for mv in moves:
                c = total_c(mv)
                if c > cur_key[0]:
                    continue
                e = val_err(mv)
                if not self._ok(e, best_err):
                    continue
                key = (c, e)
                if key < cur_key and (best_move is None or key < best_move[:2]):
                    best_move = (c, e, mv)
            if best_move is None:
                break
            chosen, cur_err = best_move[2], best_move[1]

        # 5) 用全部擬合資料重擬合
        chosen = sorted(chosen, key=lambda t: (float(complexity[t]), t))
        w, b = _lstsq(phi_all[:, chosen], y)
        formula = SymbolicFormula(lib, chosen, w.tolist(), b)
        self.formula = formula
        self.report = {
            "library_size": len(lib),
            "n_terms": formula.n_terms,
            "fit_error": nmse(formula(x), y),
            "val_error_path": [round(e, 6) for _, e in path],
            "n_fit": int(x.shape[0]),
            "n_val_inside_fit": int(n_val),
            "families": list(lib.families),
        }
        return formula

    def evaluate(self, x: torch.Tensor, y: torch.Tensor) -> float:
        """在任意資料（例如留出資料）上算公式 NMSE。"""
        if self.formula is None:
            raise RuntimeError("請先呼叫 fit()")
        return nmse(self.formula(x.to(torch.float64)), y)
