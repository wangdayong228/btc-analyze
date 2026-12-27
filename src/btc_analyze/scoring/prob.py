"""方向概率：把综合分换算成"未来 h 天上涨"的概率（逻辑回归，单变量）。

为什么这样做（P5 之后的实验，见回测报告第 12 节）：
- 原来的"综合分 → 结论标签"只有 5 档，固定阈值下"略偏空 / 偏空"很少出现，偏空的日子大多被并进"中性"，
  所以偏空几乎识别不出来；
- 按周期状态（7 格）或 周期层 × 趋势层 格子统计上涨频率，逐日样本外的 Brier 分数反而比历史基准率更差
  （每个格子历史上只有几段行情，格子里的频率不稳定）；
- 用综合分做单变量逻辑回归（2 个参数，单调、平滑），2019 年起逐日样本外：90 天 Brier 技能分 ≈ +16%（区间不含 0；2026-12-27 换成 MVRV 路径引力前为 +11%），
  两段（2019–2022、2023 至今）都为正；概率比基准低 10 个百分点以上的日子，90 天后实际上涨约 26%（基准约 58%），
  而结论标签做不到这一点。注意这是看过结果后从若干方案里选的，偏空的日子也只有约 6 段行情。

规则（与网页 app.js 的 upProb 一致）：
- 对日期 d 和期限 h，训练样本 = EVAL_START 之后、标签已经走完（日期 ≤ d − h）的日子，每天重新拟合；
- 标签 = 未来 h 天对数收益 > 0；
- 带 L2 收缩的逻辑回归，只收缩斜率，收缩强度 LAM × 样本天数 / 365：重叠窗口的日子高度相关，按天数计会高估信息量，
  收缩随天数同比增长，相当于每年样本只算一份证据，防止斜率拟合得过陡；训练样本少于 MIN_TRAIN 天时不给概率。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = (30, 90)   # 日报和网页展示的期限；180 天排序有效但高概率端偏乐观（回测第 12 节）
LAM = 1.0
MIN_TRAIN = 365
CLEAR_BSS = 0.10   # 区间不含 0 且技能分达到这个数才说"明显好于基准"，否则只说"略好于基准"
EDGE = 0.10   # 概率偏离基准率 10 个百分点以上才算"有倾向"

# 回测第 12 节（2026-12-27，换成 MVRV 路径引力后，2019 年起逐日样本外）的结果，日报和网页引用：
# bss = Brier 技能分；low / high = 概率低于 / 高于基准 EDGE 以上的日子，之后实际上涨的比例；base = 同期实际上涨比例
BACKTEST = {
    30: {"bss": 0.042, "significant": True, "low": 0.40, "high": 0.68, "base": 0.55},
    90: {"bss": 0.160, "significant": True, "low": 0.26, "high": 0.82, "base": 0.58},
}


def fit(x: np.ndarray, up: np.ndarray, w0: np.ndarray | None = None) -> np.ndarray:
    """逻辑回归 P(up) = 1 / (1 + exp(−(a + b·x)))，牛顿法；返回 [a, b, ...]。x 可以是一列或多列，只收缩斜率。"""
    X = np.column_stack([np.ones(len(x)), x])
    reg = LAM * len(x) / 365 * np.r_[1e-6, np.ones(X.shape[1] - 1)]
    w = np.zeros(X.shape[1]) if w0 is None else w0.copy()
    for _ in range(50):
        p = 1 / (1 + np.exp(-(X @ w)))
        g = X.T @ (p - up) + reg * w
        H = (X * (p * (1 - p))[:, None]).T @ X + np.diag(reg)
        step = np.linalg.lstsq(H, g, rcond=None)[0]
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def linear_se(x: np.ndarray, up: np.ndarray, w: np.ndarray, block: np.ndarray, x_now: np.ndarray) -> float:
    """x_now 处对数几率的标准误：按时间块聚类的稳健协方差，同一块里高度相关的日子只算一份证据。"""
    X = np.column_stack([np.ones(len(x)), x])
    reg = LAM * len(x) / 365 * np.r_[1e-6, np.ones(X.shape[1] - 1)]
    p = 1 / (1 + np.exp(-(X @ w)))
    bread = np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X + np.diag(reg))
    s = X * (up - p)[:, None]
    ids = np.unique(block)
    g = np.array([s[block == b].sum(axis=0) for b in ids])
    v = np.r_[1.0, x_now]
    return float(np.sqrt(v @ bread @ (g.T @ g) @ bread @ v * len(ids) / max(len(ids) - 1, 1)))


def _prepare(composite: pd.Series, price: pd.Series, start: pd.Timestamp) -> tuple[pd.Series, pd.Series]:
    px = price.reindex(pd.date_range(price.index.min(), price.index.max(), freq="D")).ffill()
    c = composite[composite.index >= start].dropna()
    return c, px


def up_probability(composite: pd.Series, price: pd.Series, date: pd.Timestamp, start: pd.Timestamp,
                   horizons=HORIZONS) -> list[dict]:
    """日期 date 的各期限上涨概率；只用 date 当天已经知道结果的样本。"""
    c, px = _prepare(composite, price, start)
    x_now = composite.get(date, np.nan)
    out = []
    for h in horizons:
        fr = np.log(px.shift(-h) / px).reindex(c.index)
        m = (c.index <= date - pd.Timedelta(days=h)) & fr.notna().to_numpy()
        row = {"h": h, "p": None, "base": None, "n": int(m.sum())}
        if m.sum() >= MIN_TRAIN and np.isfinite(x_now):
            up = (fr[m] > 0).to_numpy(dtype=float)
            a, b = fit(c[m].to_numpy(), up)
            row.update(p=float(1 / (1 + np.exp(-(a + b * x_now)))), base=float(up.mean()), a=float(a), b=float(b))
        out.append(row)
    return out


def walk_forward(composite: pd.Series, price: pd.Series, h: int, start: pd.Timestamp,
                 test_start: pd.Timestamp) -> pd.DataFrame:
    """逐日样本外：每个测试日只用截至当天已知结果的样本重新拟合。返回 p（概率）、base（基准率）、y（实际是否上涨）。"""
    c, px = _prepare(composite, price, start)
    fr = np.log(px.shift(-h) / px).reindex(c.index)
    xs, ys, ok = c.to_numpy(), (fr > 0).to_numpy(dtype=float), fr.notna().to_numpy()
    idx = c.index
    cut = idx.searchsorted(idx - pd.Timedelta(days=h), side="right")  # 训练样本 = 位置 < cut[i]
    rows, w = {}, None
    for i in np.flatnonzero((idx >= test_start) & ok):
        m = ok[:cut[i]]
        if m.sum() < MIN_TRAIN:
            continue
        x_tr, y_tr = xs[:cut[i]][m], ys[:cut[i]][m]
        w = fit(x_tr, y_tr, w)
        rows[idx[i]] = (1 / (1 + np.exp(-(w[0] + w[1] * xs[i]))), y_tr.mean(), ys[i])
    return pd.DataFrame.from_dict(rows, orient="index", columns=["p", "base", "y"])


def cell_walk_forward(cell: pd.Series, price: pd.Series, h: int, test_start: pd.Timestamp, m_prior: float = 2.0) -> pd.Series:
    """对照方案：同一格子（结论标签、周期状态等）历史上的上涨频率，向基准率收缩。
    有效样本数按 天数 / h 折算（重叠窗口高度相关），先验强度 m_prior 个独立窗口。"""
    px = price.reindex(pd.date_range(price.index.min(), price.index.max(), freq="D")).ffill()
    cell = cell.dropna()
    fr = np.log(px.shift(-h) / px).reindex(cell.index)
    return event_cell_walk_forward(cell, (fr > 0).astype(float).where(fr.notna()), h, test_start, m_prior)


def event_cell_walk_forward(cell: pd.Series, event: pd.Series, h: int, test_start: pd.Timestamp,
                            m_prior: float = 2.0) -> pd.Series:
    """同 cell_walk_forward，事件可以是任意 0/1 序列（NaN = 尚未揭晓），h 天后才揭晓。"""
    cell = cell.dropna()
    event = event.reindex(cell.index)
    ok = event.notna().to_numpy(dtype=float)
    up = event.fillna(0).to_numpy(dtype=float) * ok
    idx = cell.index
    cut = idx.searchsorted(idx - pd.Timedelta(days=h), side="right") - 1
    n_all, k_all = np.cumsum(ok), np.cumsum(up)
    per = {g: (np.cumsum(ok * (cell == g).to_numpy()), np.cumsum(up * (cell == g).to_numpy())) for g in cell.unique()}
    out = {}
    for i in np.flatnonzero(idx >= test_start):
        j = cut[i]
        if j < 0 or n_all[j] < MIN_TRAIN:
            continue
        p0 = k_all[j] / n_all[j]
        n, k = per[cell.iloc[i]][0][j], per[cell.iloc[i]][1][j]
        neff = n / h
        out[idx[i]] = (k / n * neff + m_prior * p0) / (neff + m_prior) if n > 0 else p0
    return pd.Series(out, dtype=float)
