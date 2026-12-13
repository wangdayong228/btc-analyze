"""实验（2026-12-13）：90 天深跌风险除了周期层，再看趋势层（两层冲突）能否更准。

现行：按周期层分 5 档，统计历史上未来 90 天最大回撤超过 30% / 20% 的比例。
对比（事先定好，只比这几种）：
- B 周期层 5 档 × 趋势层 3 档（≤ -0.5 / 中间 / ≥ 0.5），频率向所在周期层档收缩；
- C 7 种周期状态，频率向基准收缩；
- D 周期层 5 档 × 趋势层正负 2 档，频率向所在周期层档收缩；
- E / F 逻辑回归：只用周期层 / 周期层 + 趋势层。
2019 年起逐日样本外：每天只用已经走完 90 天的历史；有效样本 = 天数 / 90，先验 2 个独立窗口（与 prob.cell_walk_forward 一致）。
运行：.venv/bin/python scripts/drawdown_conflict_experiment.py（需要先跑过 report 存下历史分数）。
"""
import numpy as np
import pandas as pd

from btc_analyze.backtest import EVAL_START, PROB_TEST_START, _block_mean_ci, load_panel
from btc_analyze.scoring import layer_scores, load_weights, prob, regime
from btc_analyze.storage import Store

H, M_PRIOR = 90, 2.0


def cell_walk(cell: pd.Series, ev: pd.Series, parent: pd.Series | None = None) -> pd.Series:
    """同格子历史频率，向父格子（或基准）收缩；只用日期 ≤ 当天 − H 的样本。"""
    idx = cell.index
    ok = ev.notna().to_numpy(float)
    y = ev.fillna(0).to_numpy(float) * ok
    cut = idx.searchsorted(idx - pd.Timedelta(days=H), side="right") - 1
    n_all, k_all = np.cumsum(ok), np.cumsum(y)

    def cum(s):
        return {g: (np.cumsum(ok * (s == g).to_numpy()), np.cumsum(y * (s == g).to_numpy())) for g in s.unique()}

    pc, cc = (cum(parent) if parent is not None else None), cum(cell)
    shrink = lambda k, n, p0: (k / n * (n / H) + M_PRIOR * p0) / (n / H + M_PRIOR) if n > 0 else p0  # noqa: E731
    out = {}
    for i in np.flatnonzero(idx >= PROB_TEST_START):
        j = cut[i]
        if j < 0 or n_all[j] < prob.MIN_TRAIN:
            continue
        p0 = k_all[j] / n_all[j]
        if parent is not None:
            n, k = pc[parent.iloc[i]][0][j], pc[parent.iloc[i]][1][j]
            p0 = shrink(k, n, p0)
        n, k = cc[cell.iloc[i]][0][j], cc[cell.iloc[i]][1][j]
        out[idx[i]] = shrink(k, n, p0)
    return pd.Series(out, dtype=float)


def fit(X, y, w0=None):
    X1 = np.column_stack([np.ones(len(X)), X])
    reg = prob.LAM * len(X) / 365 * np.r_[1e-6, np.ones(X.shape[1])]
    w = np.zeros(X1.shape[1]) if w0 is None else w0.copy()
    for _ in range(50):
        p = 1 / (1 + np.exp(-(X1 @ w)))
        g = X1.T @ (p - y) + reg * w
        Hm = (X1 * (p * (1 - p))[:, None]).T @ X1 + np.diag(reg)
        s = np.linalg.lstsq(Hm, g, rcond=None)[0]
        w -= s
        if np.abs(s).max() < 1e-8:
            break
    return w


def logit_walk(F: pd.DataFrame, ev: pd.Series) -> pd.Series:
    X, ok = F.to_numpy(), ev.notna().to_numpy()
    y = ev.fillna(0).to_numpy(float)
    idx = F.index
    cut = idx.searchsorted(idx - pd.Timedelta(days=H), side="right")
    out, w = {}, None
    for i in np.flatnonzero(idx >= PROB_TEST_START):
        m = ok[:cut[i]]
        if m.sum() < prob.MIN_TRAIN:
            continue
        w = fit(X[:cut[i]][m], y[:cut[i]][m], w)
        out[idx[i]] = 1 / (1 + np.exp(-(w[0] + X[i] @ w[1:])))
    return pd.Series(out, dtype=float)


def main():
    comp, price = load_panel(Store())
    cw, lw, _ = load_weights()
    L = layer_scores(comp, cw, lw)
    L = L[L.index >= EVAL_START].dropna(subset=["C", "T", "composite"])
    C, T = L["C"], L["T"]
    dd = regime._fwd_max_drawdown(regime._daily(price), H).reindex(L.index)
    dd[L.index > price.index.max() - pd.Timedelta(days=H)] = np.nan
    cb = pd.cut(C, regime.RISK_BINS, labels=regime.RISK_LABELS).astype(str)
    tz = pd.Series(np.where(T >= regime.T_UP, "向上", np.where(T <= regime.T_DOWN, "向下", "不明")), index=L.index)
    ts = pd.Series(np.where(T >= 0, "T≥0", "T<0"), index=L.index)
    state = regime.state_series(L)
    for thr in (0.3, 0.2):
        ev = (dd < -thr).astype(float).where(dd.notna())
        base = cell_walk(pd.Series("all", index=L.index), ev)
        preds = {
            "基准（全部日子的频率）": base,
            "A 周期层 5 档（现行）": cell_walk(cb, ev),
            "B 周期层 5 档 × 趋势层 3 档": cell_walk(cb + "|" + tz, ev, cb),
            "C 7 种周期状态": cell_walk(state.astype(str), ev),
            "D 周期层 5 档 × 趋势层正负": cell_walk(cb + "|" + ts, ev, cb),
            "E 逻辑回归：周期层": logit_walk(L[["C"]], ev),
            "F 逻辑回归：周期层 + 趋势层": logit_walk(L[["C", "T"]], ev),
        }
        common = base.index.intersection(ev.dropna().index)
        y = ev[common]
        b0 = (base[common] - y) ** 2
        bA = (preds["A 周期层 5 档（现行）"][common] - y) ** 2
        seg = common < pd.Timestamp("2023-01-01")
        print(f"\n=== 90 天内跌超 {thr:.0%}：测试 {len(common)} 天，实际发生 {y.mean():.0%} ===")
        for n, p in preds.items():
            bs = (p[common] - y) ** 2
            ss = lambda m: 1 - bs[m].mean() / b0[m].mean()  # noqa: E731
            lo, hi = _block_mean_ci((bs - bA).to_numpy(), H)
            print(f"{n:24s} Brier {bs.mean():.4f} 技能分 {ss(np.ones(len(bs), bool)):+.1%}  "
                  f"19-22 {ss(seg):+.1%}  23- {ss(~seg):+.1%}  对 A 之差 [{lo:+.4f}, {hi:+.4f}]")
        for n in ("A 周期层 5 档（现行）", "F 逻辑回归：周期层 + 趋势层"):
            q = preds[n][common]
            g = pd.DataFrame({"p": q, "y": y}).groupby(pd.cut(q, [0, .05, .1, .2, .3, .5, 1]), observed=True)
            print(f"  校准 {n}：" + "；".join(f"{iv.left:.0%}～{iv.right:.0%} {len(x)} 天（{len(regime.episodes(x.index))} 段）预测 {x.p.mean():.0%} / 实际 {x.y.mean():.0%}"
                                         for iv, x in g))
        # 样本内：周期层档 × 趋势层档 的频率与段数（看格子是否有差异）
        df = pd.DataFrame({"cb": cb, "tz": tz, "ev": ev}).dropna()
        g = df.groupby(["cb", "tz"]).agg(天数=("ev", "size"), 发生=("ev", "mean"))
        g["段"] = [len(regime.episodes(df[(df.cb == a) & (df.tz == b)].index)) for a, b in g.index]
        print(g.reindex(regime.RISK_LABELS, level=0).round(2).to_string())
        d = L.index[-1]
        print("今天：", {n: round(float(p.iloc[-1]), 3) for n, p in preds.items()}, cb.iloc[-1], tz.iloc[-1])


if __name__ == "__main__":
    main()
