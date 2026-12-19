"""周期门控对照实验：dir（周期核）/ fixed（周期核、频率冻结）/ gauss（非周期高斯核）/ metric（无门控）。

协议与 pkg/run.py 完全一致：种子 19801–19808，1500 步，批量 128，学习率日程 block(..., 150, 1050, 'high')，
几何输出 α=1（full）。只换门控：
  - 四组都用 init(seed, 'dir') 初始化，所以随机数流、初始权重完全相同；metric 组带着 Q 但前向不使用，梯度为 0。
  - 每个种子四组的训练批次相同（批次摘要逐组核对）。
  - dir 组应当逐位复现 pkg/scores.csv 里的 full 行（作为正确性核对）。

用法（在本文件所在目录）：python3 ablate.py [--workers 4] [--seeds 19801-19808]
输出：ablation_scores.csv  ablation_curves.csv  ablation_gates.npz
"""
import csv
import hashlib
import os
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE / "pkg"
os.chdir(PKG)                  # core.py 用相对路径读 data.npz / chars.txt
sys.path.insert(0, str(PKG))

import core                   # noqa: E402
import experiment as ex       # noqa: E402
from core import np, train, val, features, fwd, evaluate, B   # noqa: E402

ARMS = ["dir", "fixed", "gauss", "metric"]
hold = np.delete(val, np.random.default_rng(198).choice(len(val), 640, False), axis=0)
swap = hold.copy()
swap[:, :5] = np.roll(hold[:, :5], 1, axis=0)
mon = core.mon


def block(state, t, onset, length, stream, mode, arm):
    """pkg/experiment.py 的 block 原样复制，只把固定的 'dir' 换成 arm。"""
    p, a, b, r = state
    losses = []
    for i in range(t - 49, t + 1):
        ids = r.integers(0, len(train) * 5, size=B); stream.update(ids.tobytes()); j = ids % 5; seq = train[ids // 5]
        y = seq[np.arange(B), j + 5]; x = features(seq, j)
        core.alpha = float(ex.strength("full", i))
        loss, grad = fwd(p, x, j, arm, y); losses.append(loss)
        rate = (.001 + .0035 * (1 + np.cos(np.pi * min(length, max(i - onset, 0)) / length))) * min(1, i / 40)
        if i > 1200:
            if mode == "high":
                rate = .00145
        lr = rate * np.sqrt(1 - .999 ** i) / (1 - .9 ** i)
        for k in p:
            g = grad[k]; a[k] *= .9; a[k] += .1 * g; b[k] *= .999; b[k] += .001 * g * g
            p[k] -= lr * a[k] / (np.sqrt(b[k]) + 1e-8)
    return np.mean(losses)


def pair_score(p, d, arm):
    out = []
    for i in range(0, len(d), 64):
        seq, j, y = core.batch(d[i:i + 64])
        l = fwd(p, features(seq, j), j, arm)
        l -= l.max(1, keepdims=True)
        out.extend((l[np.arange(len(y)), y] - np.log(np.exp(l).sum(1))).reshape(-1, 5).sum(1))
    return np.array(out)


def pairing(p, arm):
    """pkg/match.py 的随机双联配对：两上句两下句，原配 vs 交叉，按条件对数概率之和判别。"""
    d = hold[(hold >= 0).all(1)]
    d = d[np.random.default_rng(425).permutation(len(d))[:len(d) // 2 * 2]]
    a, b = d[::2].copy(), d[1::2].copy()
    good = pair_score(p, a, arm) + pair_score(p, b, arm)
    a[:, :5], b[:, :5] = b[:, :5].copy(), a[:, :5].copy()
    delta = good - pair_score(p, a, arm) - pair_score(p, b, arm)
    return int(np.sum(delta > 1e-5)), len(delta)


def trial(task):
    seed, arm = task
    core.alpha = 1.0
    s = ex.begin(seed)                       # init(seed,'dir')：四组初始权重相同
    h = hashlib.sha256(); rows = []
    for t in range(50, 1501, 50):
        loss = block(s, t, 150, 1050, h, "high", arm)
        if t % 150 == 0:
            rows.append([seed, arm, t, loss, *evaluate(s[0], mon, arm)])
    p = s[0]
    nll, acc = evaluate(p, hold, arm)
    snll, sacc = evaluate(p, swap, arm)
    ok, n = pairing(p, arm)
    print(seed, arm, round(nll, 4), flush=True)
    return [seed, arm, nll, acc, snll, sacc, ok, n, h.hexdigest()], rows, p["Q"].copy()


def main():
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
    lo, hi = 19801, 19808
    if "--seeds" in sys.argv:
        lo, hi = map(int, sys.argv[sys.argv.index("--seeds") + 1].split("-"))
    tasks = [(s, a) for s in range(lo, hi + 1) for a in ARMS]
    gates = {}
    with Pool(workers) as pool, open(HERE / "ablation_scores.csv", "w") as f, open(HERE / "ablation_curves.csv", "w") as g:
        w = csv.writer(f); z = csv.writer(g)
        w.writerow("seed arm nll acc swap_nll swap_acc pair_ok pair_n digest".split())
        z.writerow("seed arm step train mon_nll mon_acc".split())
        for res, rows, q in pool.imap(trial, tasks):
            w.writerow(res); z.writerows(rows); f.flush(); g.flush()
            gates[f"{res[0]}_{res[1]}"] = q
    np.savez(HERE / "ablation_gates.npz", **gates)


if __name__ == "__main__":
    main()
