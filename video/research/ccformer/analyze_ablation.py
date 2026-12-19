"""汇总周期门控对照实验：复现核对、配对差值与 bootstrap 区间、配对判别准确率、门控距离曲线（跨种子）。"""
import csv
import numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(H / "ablation_scores.csv")))
orig = {r["seed"]: r for r in csv.DictReader(open(H / "pkg" / "scores.csv")) if r["mode"] == "full"}
arms = ["dir", "fixed", "gauss", "metric"]
get = lambda arm, key: np.array([float(r[key]) for r in sorted(rows, key=lambda r: r["seed"]) if r["arm"] == arm])
# 1. 复现
d = {r["seed"]: r for r in rows if r["arm"] == "dir"}
dn = max(abs(float(d[s]["nll"]) - float(orig[s]["nll"])) for s in orig)
same_dig = all(d[s]["digest"] == orig[s]["digest"] for s in orig)
per_seed = {}
for r in rows: per_seed.setdefault(r["seed"], set()).add(r["digest"])
print(f"复现：dir 组与原 full 行 nll 最大差 {dn:.2e}，批次摘要一致 {same_dig}；每个种子四组批次相同 {all(len(v)==1 for v in per_seed.values())}")
# 2. 指标与配对差值
print(f"\n{'组':7s} {'nll':>8s} {'acc':>7s} {'换上句nll':>9s} {'配对正确率':>8s}")
for a in arms:
    ok, n = get(a, "pair_ok"), get(a, "pair_n")
    print(f"{a:7s} {get(a,'nll').mean():8.4f} {get(a,'acc').mean():7.4f} {get(a,'swap_nll').mean():9.4f} {ok.sum()/n.sum():8.2%}")
ix = np.random.default_rng(50).integers(0, 8, (20000, 8))
print("\n配对差值（同一种子相减，负数表示前者更好）")
for a, b in [("dir", "metric"), ("gauss", "metric"), ("fixed", "metric"), ("dir", "gauss"), ("dir", "fixed")]:
    x = get(a, "nll") - get(b, "nll"); q = np.quantile(x[ix].mean(1), [.025, .975])
    print(f"  {a:5s} − {b:6s} {x.mean():+.4f}  95%区间 [{q[0]:+.4f}, {q[1]:+.4f}]  前者更好的种子 {int((x<0).sum())}/8")
# 3. 门控距离曲线（跨 8 个种子）
G = np.load(H / "ablation_gates.npz")
off = np.column_stack((5 + np.arange(5)[:, None] - np.arange(5), np.tile(np.arange(5, 0, -1), (5, 1)))).astype("d")
dists = np.arange(1, 10)
def profile(q, arm):
    amp, logw, ph = q.astype("d"); z = off[:, :, None] * np.exp(logw) + ph
    k = np.exp(-.5 * z * z) if arm == "gauss" else (1 + 2 * (np.cos(z) + np.cos(2 * z) + np.cos(3 * z))) / 7
    s = (1 + amp * k).mean(-1)
    return np.array([s[off == dd].mean() for dd in dists])
print("\n门控：按距离的平均缩放（16 维平均），8 个种子的均值；峰5 = 距离5 − (距离4+距离6)/2")
print("        " + " ".join(f"d{dd:<5d}" for dd in dists) + "  峰5>0的种子")
for a in ["dir", "fixed", "gauss"]:
    P = np.array([profile(G[f"{s}_{a}"], a) for s in range(19801, 19809)])
    pk = P[:, 4] - (P[:, 3] + P[:, 5]) / 2
    print(f"{a:7s} " + " ".join(f"{v:.3f} " for v in P.mean(0)) + f"  {int((pk>0).sum())}/8  (峰5 均值 {pk.mean():+.3f})")
