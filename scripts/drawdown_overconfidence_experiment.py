"""实验（2026-12-27）：90 天深跌概率在极端估值处是否过度自信，怎样修正。

起因：2026-12-25 日报给出「跌超 20% 的概率 5%」，而历史上价格 < 已实现价格 × 1.05 的日子约 15%～23% 发生过。

跑之前定好的候选（只比这几种，不再追加）：
- F  现行：周期层 + 趋势层 → 逻辑回归；
- M  F + 参数不确定性：按 90 天分块的稳健协方差估计线性预测值的方差 v，p = σ(η / √(1 + πv/8))（MacKay 近似）；
- V30 / V90  F + ln(30 / 90 天实现波动)；
- VM  V90 + 参数不确定性；
- X  F + 周期层 × 趋势层交互项；
- P  F 与历史基准率在对数几率上各取一半（最简单的收缩，作对照）。
评价：2019 年起逐日样本外；Brier、对数损失（对过度自信更敏感）、低概率档（p < 10%）的校准，分 2019–2022 / 2023 至今两段。
采用规则（事先定好）：Brier 和对数损失都比 F 低、两段的 Brier 都不比 F 差，且 Brier 之差的 90% 区间不含 0 → 替换；
只满足前两条 → 不替换，最多作为对照展示。
结果：没有一个候选满足前两条，模型不替换；日报只加 90% 参数区间和「价格在平均成本附近」的历史占比作对照。
现行模型在 p < 10% 的 48 天（只有 3 段）里预测 8.9%、实际 4.2%，回测没有显示它报低了，但段数太少，也不能证明它准。
运行：.venv/bin/python scripts/drawdown_overconfidence_experiment.py
"""
import numpy as np
import pandas as pd

from btc_analyze.backtest import EVAL_START, PROB_TEST_START, _block_mean_ci, load_panel
from btc_analyze.scoring import layer_scores, load_weights, prob, regime
from btc_analyze.storage import Store

H = regime.DD_H
sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731


def walk(F: pd.DataFrame, ev: pd.Series, moderate: bool = False) -> pd.DataFrame:
    X, ok = F.to_numpy(), (ev.notna() & F.notna().all(axis=1)).to_numpy()
    y = ev.fillna(0).to_numpy(float)
    idx = F.index
    cut = idx.searchsorted(idx - pd.Timedelta(days=H), side="right")
    block = ((idx - idx[0]).days // H).to_numpy()
    rows, w = {}, None
    for i in np.flatnonzero(idx >= PROB_TEST_START):
        m = ok[:cut[i]]
        if m.sum() < prob.MIN_TRAIN or not np.isfinite(X[i]).all():
            continue
        Xt, yt = X[:cut[i]][m], y[:cut[i]][m]
        w = prob.fit(Xt, yt, w)
        x = np.r_[1.0, X[i]]
        eta, v = x @ w, 0.0
        if moderate:
            v = prob.linear_se(Xt, yt, w, block[:cut[i]][m], X[i]) ** 2
        rows[idx[i]] = (sig(eta / np.sqrt(1 + np.pi * v / 8)), yt.mean(), sig(eta - 1.645 * v**.5), sig(eta + 1.645 * v**.5))
    return pd.DataFrame.from_dict(rows, orient="index", columns=["p", "base", "lo", "hi"])


def main():
    comp, price = load_panel(Store())
    cw, lw, _ = load_weights()
    L = layer_scores(comp, cw, lw)
    L = L[L.index >= EVAL_START].dropna(subset=["C", "T", "composite"])
    px = regime._daily(price)
    r = np.log(px).diff()
    dd = regime._fwd_max_drawdown(px, H).reindex(L.index)
    D = L[["C", "T"]].copy()
    D["CT"] = D["C"] * D["T"]
    for n in (30, 90):
        D[f"v{n}"] = np.log(r.rolling(n).std() * 365**.5).reindex(D.index)
    for thr in regime.DD_THRESHOLDS:
        ev = (dd < -thr).astype(float).where(dd.notna())
        W = {"F": walk(D[["C", "T"]], ev), "M": walk(D[["C", "T"]], ev, True),
             "V30": walk(D[["C", "T", "v30"]], ev), "V90": walk(D[["C", "T", "v90"]], ev),
             "VM": walk(D[["C", "T", "v90"]], ev, True), "X": walk(D[["C", "T", "CT"]], ev)}
        lo = lambda p: np.log(p / (1 - p))  # noqa: E731
        f = W["F"]
        W["P"] = f.assign(p=sig((lo(f["p"]) + lo(f["base"])) / 2))
        idx = f.index.intersection(ev.dropna().index)
        y, base = ev[idx], f.loc[idx, "base"]
        seg = idx < pd.Timestamp("2023-01-01")
        bs = {k: (w.loc[idx, "p"] - y) ** 2 for k, w in W.items()}
        b0 = (base - y) ** 2
        ll = {k: -(y * np.log(w.loc[idx, "p"].clip(1e-6)) + (1 - y) * np.log((1 - w.loc[idx, "p"]).clip(1e-6))) for k, w in W.items()}
        print(f"\n=== 跌超 {thr:.0%}：{len(idx)} 天，实际 {y.mean():.0%}，基准对数损失 "
              f"{-(y*np.log(base)+(1-y)*np.log(1-base)).mean():.4f} ===")
        for k, w in W.items():
            p = w.loc[idx, "p"]
            s = lambda m: 1 - bs[k][m].mean() / b0[m].mean()  # noqa: E731,B023
            c = _block_mean_ci((bs[k] - bs["F"]).to_numpy(), H)
            low = p < 0.10
            lt = f"p<10%：{int(low.sum())} 天/{len(regime.episodes(idx[low]))} 段 预测 {p[low].mean():.1%} 实际 {y[low].mean():.1%}" if low.any() else "p<10%：无"
            print(f"{k:4s} 技能 {s(np.ones(len(idx), bool)):+.3f} (19-22 {s(seg):+.3f} / 23- {s(~seg):+.3f}) 对数损失 {ll[k].mean():.4f} "
                  f"Brier差 [{c[0]:+.4f},{c[1]:+.4f}] {lt}")
        # 最新一天
        d = L.index[-1]
        print("最新", d.date(), {k: round(float(w["p"].iloc[-1]), 3) for k, w in W.items()},
              "M 90%% 区间 [%.3f, %.3f]" % tuple(W["M"][["lo", "hi"]].iloc[-1]))
        q = W["F"].loc[idx]
        print("F 校准:", "；".join(f"{iv.left:.0%}-{iv.right:.0%}: {len(g)}天/{len(regime.episodes(g.index))}段 {g.p.mean():.1%}→{y[g.index].mean():.1%}"
                                for iv, g in q.groupby(pd.cut(q["p"], [0, .05, .1, .2, .3, .5, 1]), observed=True)))


if __name__ == "__main__":
    main()
