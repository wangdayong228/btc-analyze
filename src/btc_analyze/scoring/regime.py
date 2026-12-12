"""周期状态、回撤风险、波动区间。

P5 之后的结论：方向预测只在长期限上有效（综合分 IC：7 天 ≈ 0.05，90 天 ≈ 0.3～0.4，365 天 ≈ 0.6），
而风险（回撤深度）和波动幅度比方向更容易预测。所以日报以这三样为主：

1. 周期状态：周期层（估值）× 趋势层 → 7 种状态，附历史上同一状态之后 90 / 180 / 365 天的表现；
   阈值事先取整（周期层 ±0.75 ≈ 历史上下各 10%，趋势层 ±0.5），不按结果挑选。
2. 回撤风险：按周期层分 5 档，给出历史上同档之后 90 天最大回撤的中位数和"跌超 30%"的比例。
3. 波动区间：DVOL（30 天隐含波动）换算 7 / 30 天的 ±1σ、±2σ 价格区间，并给出历史上实际落在区间内的比例
   （DVOL 30 天：±1σ 内 72%，±2σ 内 92%，校准良好）；没有 DVOL 时用 90 天实现波动（偏窄）。

所有统计都基于逐日、只用当时数据算出的分数；但统计本身是"事后汇总"，同一状态往往只有几段行情，
天数多不代表独立样本多，所以同时给出段数（相隔 60 天以上算新的一段），段数 < 3 时标注样本不足。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

C_CHEAP, C_EXPENSIVE = 0.75, -0.75
T_UP, T_DOWN = 0.5, -0.5
MIN_EPISODES = 3

STATES = {
    "bottom": ("熊市底部区域", "估值低估，趋势仍向下"),
    "recovery": ("底部复苏", "估值低估，趋势已企稳或转好"),
    "bull_mid": ("牛市中段", "估值中性，趋势向上"),
    "range": ("震荡过渡", "估值中性，趋势不明"),
    "downtrend": ("下跌趋势", "估值中性，趋势向下"),
    "bull_late": ("牛市后期", "估值偏贵，趋势仍向上"),
    "topping": ("见顶回落风险", "估值偏贵，趋势转弱"),
}
STATE_ORDER = list(STATES)


def classify(c: float, t: float) -> str | None:
    if not (np.isfinite(c) and np.isfinite(t)):
        return None
    if c >= C_CHEAP:
        return "bottom" if t <= T_DOWN else "recovery"
    if c <= C_EXPENSIVE:
        return "bull_late" if t >= T_UP else "topping"
    if t >= T_UP:
        return "bull_mid"
    if t <= T_DOWN:
        return "downtrend"
    return "range"


def state_series(layers: pd.DataFrame) -> pd.Series:
    return pd.Series([classify(c, t) for c, t in zip(layers["C"], layers["T"])], index=layers.index)


def episodes(idx: pd.DatetimeIndex, gap_days: int = 60) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    if not len(idx):
        return []
    out, start, prev = [], idx[0], idx[0]
    for d in idx[1:]:
        if (d - prev).days > gap_days:
            out.append((start, prev))
            start = d
        prev = d
    out.append((start, prev))
    return out


def _fwd_max_drawdown(price: pd.Series, h: int) -> pd.Series:
    """未来 h 天内相对当日收盘的最大跌幅（≤ 0）。"""
    p = price.to_numpy()
    out = np.full(len(p), np.nan)
    for i in range(len(p) - h):
        out[i] = p[i + 1 : i + h + 1].min() / p[i] - 1
    return pd.Series(out, index=price.index).clip(upper=0)


def _daily(price: pd.Series) -> pd.Series:
    return price.reindex(pd.date_range(price.index.min(), price.index.max(), freq="D")).ffill()


def state_stats(states: pd.Series, price: pd.Series, horizons=(90, 180, 365)) -> pd.DataFrame:
    price = _daily(price)
    dd = _fwd_max_drawdown(price, 90).reindex(states.index)
    rows = []
    for key in STATE_ORDER:
        idx = states.index[states == key]
        row = {"state": key, "name": STATES[key][0], "days": len(idx), "episodes": len(episodes(idx))}
        for h in horizons:
            f = np.log(price.shift(-h) / price).reindex(idx).dropna()
            row[f"n{h}"] = len(f)
            row[f"up{h}"] = (f > 0).mean() if len(f) else np.nan
            row[f"mean{h}"] = np.exp(f.mean()) - 1 if len(f) else np.nan
            row[f"ep{h}"] = len(episodes(f.index))
        d = dd.reindex(idx).dropna()
        row["dd90_median"] = d.median() if len(d) else np.nan
        row["dd90_gt30"] = (d < -0.3).mean() if len(d) else np.nan
        rows.append(row)
    base = {"state": "all", "name": "全部日子", "days": len(states.dropna()), "episodes": np.nan}
    for h in horizons:
        f = np.log(price.shift(-h) / price).reindex(states.dropna().index).dropna()
        base[f"n{h}"], base[f"up{h}"], base[f"mean{h}"] = len(f), (f > 0).mean(), np.exp(f.mean()) - 1
    d = dd.reindex(states.dropna().index).dropna()
    base["dd90_median"], base["dd90_gt30"] = d.median(), (d < -0.3).mean()
    rows.append(base)
    return pd.DataFrame(rows).set_index("state")


RISK_BINS = [-9, C_EXPENSIVE, -0.25, 0.25, C_CHEAP, 9]
RISK_LABELS = ["很贵", "偏贵", "中性", "偏低", "很低估"]


def drawdown_risk(c: pd.Series, price: pd.Series, h: int = 90) -> pd.DataFrame:
    price = _daily(price)
    dd = _fwd_max_drawdown(price, h).reindex(c.index)
    b = pd.cut(c, RISK_BINS, labels=RISK_LABELS)
    df = pd.DataFrame({"b": b, "dd": dd}).dropna()
    g = df.groupby("b", observed=True)["dd"]
    return pd.DataFrame({"days": g.size(), "median": g.median(), "p10": g.quantile(0.1),
                         "gt20": g.apply(lambda x: (x < -0.2).mean()), "gt30": g.apply(lambda x: (x < -0.3).mean())})


def risk_bucket(c: float) -> str | None:
    if not np.isfinite(c):
        return None
    return str(pd.cut([c], RISK_BINS, labels=RISK_LABELS)[0])


def vol_ranges(ind: pd.DataFrame, price: pd.Series, date: pd.Timestamp, close: float, horizons=(7, 30)) -> dict:
    """±1σ / ±2σ 价格区间（对数正态），以及该波动来源历史上实际落在区间内的比例。"""
    price = _daily(price)
    r = np.log(price).diff()
    rv90 = r.rolling(90).std() * np.sqrt(365)
    dvol = ind["dvol"] / 100 if "dvol" in ind else pd.Series(dtype=float)
    use_dvol = date in dvol.index and np.isfinite(dvol.get(date, np.nan))
    sig_series = dvol if use_dvol else rv90
    sigma = float(sig_series.get(date, np.nan))
    out = {"source": "DVOL（Deribit 30 天隐含波动）" if use_dvol else "90 天实现波动", "sigma_annual": sigma,
           "rv30": float((r.rolling(30).std() * np.sqrt(365)).get(date, np.nan)), "ranges": []}
    if not np.isfinite(sigma):
        return out
    s_hist = sig_series.reindex(price.index)
    for h in horizons:
        s = sigma * np.sqrt(h / 365)
        f = np.log(price.shift(-h) / price)
        z = (f / (s_hist * np.sqrt(h / 365)))
        z = z[z.notna() & (z.index < date)]
        out["ranges"].append({
            "days": h, "sigma": s,
            "lo1": close * np.exp(-s), "hi1": close * np.exp(s),
            "lo2": close * np.exp(-2 * s), "hi2": close * np.exp(2 * s),
            "hit1": float((z.abs() <= 1).mean()) if len(z) else np.nan,
            "hit2": float((z.abs() <= 2).mean()) if len(z) else np.nan,
            "n": int(len(z)),
        })
    return out
