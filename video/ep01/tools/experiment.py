#!/usr/bin/env python3
"""第 01 集（修订版）的全部数学数据：精确有理数计算 + 断言。

输出:
  data/experiment.json   供文档与检查使用
  web/gen/data.js        供动画读取（window.EXP）

说明：交换输入、共享线性单元、具体更新值、联立求解是为拍摄补写的示例，
不是手稿原句，也不是训练实测。任何断言失败都以非零状态退出。
"""
from fractions import Fraction as Q
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent


def dec(fr):
    """有限小数的精确十进制字符串"""
    fr = Q(fr)
    den, k = fr.denominator, 0
    for p in (2, 5):
        while den % p == 0:
            den //= p
            k += 1
    assert den == 1, f"{fr} 不是有限小数"
    if k == 0:
        return str(fr.numerator)
    s = f"{abs(fr.numerator) * 10 ** k // fr.denominator:0{k + 1}d}"
    out = (s[:-k] + "." + s[-k:]).rstrip("0").rstrip(".")
    return ("-" if fr < 0 else "") + out


# ------------------------------------------------------------ 委托方提供的核对代码（逐字保留）
a = b = 0
x1, x2, y = 1, 2, 3
e = y - (a*x1 + b*x2)
eta = Q(1, 5)
a, b = a + eta*e*x1, b + eta*e*x2
assert (a,b) == (Q(3,5), Q(6,5))
assert a + 2*b == 3 and 2*a + b == Q(12,5)
assert 3 - (2*a + b) == Q(3,5)
assert all(u + 2*v == 3 for u,v in [(a,b),(1,1),(3,0)])
A1, B1 = a, b   # 一次更新后的权重

# ------------------------------------------------------------ 段 1：三道加法与数轴
SUMS = [(1, 1, 2), (1, 0, 1), (1, 2, 3)]
for p, q_, r in SUMS:
    assert p + q_ == r and p == 1, "三条数轴起点都在 1"
assert SUMS[1][1] == 0, "中间一行零位移"


# ------------------------------------------------------------ 段 4：单个神经元 ŷ = a·x1 + b·x2（无偏置、恒等输出）
def neuron(a, b, x1, x2):
    """线性回归形式的单个神经元；输入是数值，不解析算式字符串"""
    assert not isinstance(x1, str) and not isinstance(x2, str)
    return a * x1 + b * x2


assert neuron(Q(2), Q(-1), 0, 0) == 0, "偏置固定为零"

# ------------------------------------------------------------ 段 5：从 (0,0) 分别试探
PROBES = [(Q(1, 10), Q(0)), (Q(0), Q(1, 10))]
probe_out = {}
for pa, pb in PROBES:
    probe_out[(pa, pb)] = neuron(pa, pb, 1, 2)
assert probe_out[(Q(1, 10), 0)] == Q(1, 10) and probe_out[(0, Q(1, 10))] == Q(1, 5)
# 输入 (1,0)：第二条线的贡献为零，但权重 b 依然存在
assert neuron(Q(3), Q(7), 1, 0) == 3 and Q(7) * 0 == 0

# ------------------------------------------------------------ 段 6：单样本梯度下降
# L = (ŷ - y)^2 / 2  ⇒  ∂L/∂a = (ŷ - y)·x1 = -e·x1  ⇒  a ← a + η e x1
def grad_step(a, b, x1, x2, y, eta):
    yh = neuron(a, b, x1, x2)
    e = y - yh
    ga, gb = (yh - y) * x1, (yh - y) * x2            # 由 L 求导
    na, nb = a - eta * ga, b - eta * gb
    assert (na, nb) == (a + eta * e * x1, b + eta * e * x2), "梯度下降形式 = 误差更新形式"
    return na, nb, e, yh


a0 = b0 = Q(0)
na, nb, e0, yh0 = grad_step(a0, b0, 1, 2, 3, Q(1, 5))
assert (yh0, e0) == (0, 3)
assert (na, nb) == (A1, B1) == (Q(3, 5), Q(6, 5))
assert neuron(na, nb, 1, 2) == 3, "η=1/(1²+2²) 对输入 (1,2) 一步到位"
assert Q(1, 5) == Q(1, 1 ** 2 + 2 ** 2)
# 不承诺其他输入一步到位：同一 η 用在 (2,1)→3 上（仅验算，不在片中做第二次更新）
ta, tb, _, _ = grad_step(Q(0), Q(0), 2, 1, 3, Q(1, 5))
assert neuron(ta, tb, 2, 1) == 3  # 对称输入恰好也到位
ta, tb, _, _ = grad_step(Q(0), Q(0), 1, 1, 2, Q(1, 5))
assert neuron(ta, tb, 1, 1) != 2, "η=1/5 对 (1,1)→2 不是一步到位"
# 交换输入：复用同一组权重，不再更新
swap_pred = neuron(na, nb, 2, 1)
assert swap_pred == Q(12, 5) and 3 - swap_pred == Q(3, 5)

# ------------------------------------------------------------ 段 7：参数平面
LINE1 = "a + 2b = 3"   # 来自 1⊕2 → 3
LINE2 = "a = 1"         # 来自 1⊕0 → 1：a·1 + b·0 = 1
MARKS = [(A1, B1), (Q(1), Q(1)), (Q(3), Q(0))]
for u, v in MARKS:
    assert u + 2 * v == 3
# 联立求解：唯一交点（无偏置线性模型）
det = 1 * 0 - 2 * 1  # [[1,2],[1,0]]
assert det != 0
sa = Q(1)
sb = (3 - sa) / 2
assert (sa, sb) == (1, 1)
assert neuron(sa, sb, 1, 1) == 2, "交点同样满足 1⊕1 → 2"
assert neuron(sa, sb, 2, 1) == 3, "交点同样满足交换后的 2⊕1 → 3"
# 训练点仍停在 (0.6, 1.2)，与交点的距离
dist2 = (A1 - 1) ** 2 + (B1 - 1) ** 2
assert dist2 == Q(1, 5)

out = {
    "note": "补写示例：交换输入、共享线性单元、更新值与联立求解为拍摄补写，非手稿原句、非训练实测。",
    "sums": SUMS,
    "probes": [[float(p), float(q)] for p, q in PROBES],
    "update": {"x": [1, 2], "y": 3, "eta": "1/5", "a0": 0, "b0": 0, "yhat0": 0, "e": 3,
               "a1": dec(A1), "b1": dec(B1), "yhat1": dec(neuron(A1, B1, 1, 2))},
    "swap": {"x": [2, 1], "y": 3, "yhat": dec(swap_pred), "e": dec(3 - swap_pred)},
    "plane": {"line1": LINE1, "line2": LINE2, "marks": [[dec(u), dec(v)] for u, v in MARKS],
              "solution": [1, 1], "train_point": [dec(A1), dec(B1)], "dist2": "1/5"},
}
(ROOT / "data").mkdir(exist_ok=True)
(ROOT / "web" / "gen").mkdir(parents=True, exist_ok=True)
(ROOT / "data" / "experiment.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
(ROOT / "web" / "gen" / "data.js").write_text(
    "// 由 tools/experiment.py 生成，请勿手改\nwindow.EXP = " + json.dumps(out, ensure_ascii=False) + ";\n", encoding="utf-8")
print("experiment: all assertions passed")
print(f"  (1,2)→3: ŷ0=0, e=3, η=1/5 → a={dec(A1)}, b={dec(B1)}, ŷ1={dec(neuron(A1, B1, 1, 2))}")
print(f"  swap (2,1): ŷ={dec(swap_pred)}, e={dec(3 - swap_pred)}  (same weights, no 2nd update)")
print("  plane: a+2b=3 ∩ a=1 = (1,1); train point (0.6,1.2)")
