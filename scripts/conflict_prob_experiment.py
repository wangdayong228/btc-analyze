"""实验（2026-12-13）：上涨概率模型里加入「周期层与趋势层冲突」，逐日样本外与现行单变量模型对比。

运行：.venv/bin/python scripts/conflict_prob_experiment.py（需要先跑过 report 存下历史分数；结论见 docs/analysis-framework.md 的 P5 记录）。
"""
import numpy as np, pandas as pd
from btc_analyze.storage import Store
from btc_analyze.backtest import load_panel, EVAL_START, PROB_TEST_START, _block_mean_ci
from btc_analyze.scoring import layer_scores, load_weights, prob, regime

def fit(X, y, w0=None, lam=prob.LAM):
    X1 = np.column_stack([np.ones(len(X)), X])
    reg = lam * len(X) / 365 * np.r_[1e-6, np.ones(X.shape[1])]
    w = np.zeros(X1.shape[1]) if w0 is None else w0.copy()
    for _ in range(50):
        p = 1 / (1 + np.exp(-(X1 @ w)))
        g = X1.T @ (p - y) + reg * w
        H = (X1 * (p * (1 - p))[:, None]).T @ X1 + np.diag(reg)
        s = np.linalg.lstsq(H, g, rcond=None)[0]; w -= s
        if np.abs(s).max() < 1e-8: break
    return w

def walk(F, px, h):
    fr = np.log(px.shift(-h) / px).reindex(F.index)
    X, y, ok = F.to_numpy(), (fr > 0).to_numpy(float), fr.notna().to_numpy()
    idx = F.index; cut = idx.searchsorted(idx - pd.Timedelta(days=h), side="right")
    rows, w = {}, None
    for i in np.flatnonzero((idx >= PROB_TEST_START) & ok):
        m = ok[:cut[i]]
        if m.sum() < prob.MIN_TRAIN: continue
        w = fit(X[:cut[i]][m], y[:cut[i]][m], w)
        rows[idx[i]] = (1 / (1 + np.exp(-(w[0] + X[i] @ w[1:]))), y[:cut[i]][m].mean(), y[i])
    return pd.DataFrame.from_dict(rows, orient="index", columns=["p", "base", "y"]), w

store = Store()
comp, price = load_panel(store)
cw, lw, _ = load_weights()
L = layer_scores(comp, cw, lw)
L = L[L.index >= EVAL_START].dropna(subset=["C", "T", "composite"])
px = price.reindex(pd.date_range(price.index.min(), price.index.max(), freq="D")).ffill()
c, C, T = L["composite"], L["C"], L["T"]
conflict = ((C * T < 0) & (C.abs() >= .5) & (T.abs() >= .5)).astype(float)
MODELS = {
    "A 综合分（现行）": pd.DataFrame({"c": c}),
    "B 综合分 + 冲突标记": pd.DataFrame({"c": c, "k": conflict}),
    "C 综合分 + 冲突标记 + 冲突×综合分": pd.DataFrame({"c": c, "k": conflict, "kc": conflict * c}),
    "D 周期层、趋势层分开": pd.DataFrame({"C": C, "T": T}),
    "E 综合分 + 周期层×趋势层": pd.DataFrame({"c": c, "ct": C * T}),
}
for h in (30, 90, 180):
    res = {n: walk(F, px, h) for n, F in MODELS.items()}
    ref = res["A 综合分（现行）"][0]; y, base = ref["y"], ref["base"]
    b0, bA = (base - y) ** 2, (ref["p"] - y) ** 2
    seg = ref.index < pd.Timestamp("2023-01-01")
    kk = conflict.reindex(ref.index).astype(bool)
    print(f"\n=== {h} 天  测试 {len(ref)} 天，实际上涨 {y.mean():.0%}；冲突日 {kk.sum()} 天 实际上涨 {y[kk].mean():.0%} ===")
    for n, (wf, wlast) in res.items():
        p = wf["p"].reindex(ref.index); bs = (p - y) ** 2
        ss = lambda m: 1 - bs[m].mean() / b0[m].mean()
        lo, hi = _block_mean_ci((bs - bA).to_numpy(), h)
        lo_m, hi_m = p < base - prob.EDGE, p > base + prob.EDGE
        t = lambda m: f"{int(m.sum())}({len(regime.episodes(ref.index[m]))})→{y[m].mean():.0%}" if m.any() else "—"
        print(f"{n:28s} BSS {ss(np.ones(len(bs),bool)):+.1%}  对A之差[{lo:+.4f},{hi:+.4f}]  19-22 {ss(seg):+.1%}  23- {ss(~seg):+.1%}"
              f" | 冲突日 预测{p[kk].mean():.0%} BSS {ss(kk):+.1%} 非冲突 {ss(~kk):+.1%} | 低于基准 {t(lo_m)} 高于 {t(hi_m)} | 末次系数 {np.round(wlast,2)}")

print("\n=== 现行模型 A 在样本外的校准：按置信度 × 方向 ===")
from btc_analyze.scoring import confidence_series
conf = confidence_series(L)
for h in (90,):
    wf, _ = walk(MODELS["A 综合分（现行）"], px, h)
    df = wf.assign(conf=conf.reindex(wf.index), bull=(c.reindex(wf.index) >= 0.3))
    g = df.groupby(["bull", "conf"]).agg(天数=("y", "size"), 预测=("p", "mean"), 实际=("y", "mean"))
    g["段"] = [len(regime.episodes(df[(df.bull == b) & (df.conf == k)].index)) for b, k in g.index]
    print(g.round(2))
    m = (df.bull) & (df.conf == "低") & (df.p >= 0.75)
    print("偏多+低置信度且预测≥75%：", int(m.sum()), "天", len(regime.episodes(df.index[m])), "段 预测", round(df.p[m].mean(),2), "实际", round(df.y[m].mean(),2))
