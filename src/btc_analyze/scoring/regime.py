"""周期状态、回撤风险、波动区间。

P5 之后的结论：方向预测只在长期限上有效（综合分 IC：7 天 ≈ 0.05，90 天 ≈ 0.3～0.4，365 天 ≈ 0.6），
而风险（回撤深度）和波动幅度比方向更容易预测。所以日报以这三样为主：

1. 周期状态：周期层（估值）× 趋势层 → 7 种状态，附历史上同一状态之后 90 / 180 / 365 天的表现；
   阈值事先取整（周期层 ±0.75 ≈ 历史上下各 10%，趋势层 ±0.5），不按结果挑选。
   状态名只描述"估值 × 趋势"本身（如"中性·趋势向上"），不暗示处在减半周期的哪个阶段。
   为了不在阈值附近来回跳，加了缓冲（2026-12-13，回测比较了事先定好的几种方案）：
   - 滞后带：越过阈值才进入某一档，回到阈值内 BAND（0.2）以上才退出（如周期层 ≥ 0.75 进入低估，< 0.55 才退出）；
   - 确认期：新状态连续 CONFIRM_DAYS（3）天成立才切换。
   2015-07 至今：每年切换 24 次 → 8.5 次，不足 7 天的状态段 59% → 16%，状态对之后 90 / 180 / 365 天收益的区分度不降。
   缓冲只用当天及之前的数据，代价是切换平均晚几天。
2. 回撤风险：按周期层分 5 档，给出历史上同档之后 90 天最大回撤的中位数和"跌超 30%"的比例。
3. 波动区间：DVOL（30 天隐含波动）换算 7 / 30 天的 ±1σ、±2σ 价格区间，并给出历史上实际落在区间内的比例
   （DVOL 30 天：±1σ 内 72%，±2σ 内 92%，校准良好）；没有 DVOL 时用 90 天实现波动（偏窄）。

所有统计都基于逐日、只用当时数据算出的分数；但统计本身是"事后汇总"，同一状态往往只有几段行情，
天数多不代表独立样本多，所以同时给出段数（相隔 60 天以上算新的一段），段数 < 3 时标注样本不足。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from btc_analyze.scoring import prob

C_CHEAP, C_EXPENSIVE = 0.75, -0.75
T_UP, T_DOWN = 0.5, -0.5
BAND = 0.2          # 滞后带：退出某一档要回到阈值内这么多
CONFIRM_DAYS = 3    # 新状态连续成立这么多天才切换
MIN_EPISODES = 3

STATES = {
    "bottom": ("低估·趋势向下", "估值低估，趋势仍向下"),
    "recovery": ("低估·趋势企稳", "估值低估，趋势已企稳或转好"),
    "bull_mid": ("中性·趋势向上", "估值中性，趋势向上"),
    "range": ("中性·趋势不明", "估值中性，趋势不明"),
    "downtrend": ("中性·趋势向下", "估值中性，趋势向下"),
    "bull_late": ("偏贵·趋势向上", "估值偏贵，趋势仍向上"),
    "topping": ("偏贵·趋势转弱", "估值偏贵，趋势转弱"),
}
STATE_ORDER = list(STATES)
# (周期层档位, 趋势层档位) → 状态；周期层 +1 = 低估，-1 = 偏贵；趋势层 +1 = 向上，-1 = 向下
ZONE_STATE = {(1, -1): "bottom", (1, 0): "recovery", (1, 1): "recovery",
              (0, 1): "bull_mid", (0, 0): "range", (0, -1): "downtrend",
              (-1, 1): "bull_late", (-1, 0): "topping", (-1, -1): "topping"}


def _zone(v: float, lo: float, hi: float) -> int:
    return 1 if v >= hi else (-1 if v <= lo else 0)


def _step_zone(z: int, v: float, lo: float, hi: float) -> int:
    """滞后带：已在某一档时，回到阈值内 BAND 以上才退出；直接越过另一侧阈值则直接换档。"""
    if z == 1 and v < hi - BAND:
        z = 0
    elif z == -1 and v > lo + BAND:
        z = 0
    return _zone(v, lo, hi) if z == 0 or _zone(v, lo, hi) == -z else z


def state_frame(layers: pd.DataFrame) -> pd.DataFrame:
    """逐日状态（带滞后带和确认期，与网页 app.js 的 stateSeries 一致）。
    列：zc / zt = 两层当前档位，raw = 按档位的状态，state = 确认后的状态，pending = raw 已连续不同于 state 的天数。
    分数缺失的日子状态为 None，之后重新开始。"""
    zc = zt = 0
    cur, cand, cnt = None, None, 0
    rows = []
    for c, t in zip(layers["C"].to_numpy(dtype=float), layers["T"].to_numpy(dtype=float)):
        if not (np.isfinite(c) and np.isfinite(t)):
            zc = zt = 0
            cur, cand, cnt = None, None, 0
            rows.append((np.nan, np.nan, None, None, 0))
            continue
        zc, zt = _step_zone(zc, c, C_EXPENSIVE, C_CHEAP), _step_zone(zt, t, T_DOWN, T_UP)
        raw = ZONE_STATE[(zc, zt)]
        if cur is None or raw == cur:
            cur, cand, cnt = raw, None, 0
        else:
            cnt = cnt + 1 if raw == cand else 1
            cand = raw
            if cnt >= CONFIRM_DAYS:
                cur, cand, cnt = raw, None, 0
        rows.append((zc, zt, raw, cur, cnt))
    return pd.DataFrame(rows, index=layers.index, columns=["zc", "zt", "raw", "state", "pending"])


def state_series(layers: pd.DataFrame) -> pd.Series:
    return state_frame(layers)["state"]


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


# 90 天深跌概率：周期层 + 趋势层 → 逻辑回归（2026-12-13 起取代"周期层分档的历史频率"作为日报的深跌风险）。
# 趋势向下时中途深跌明显更多（很低估档例外），周期层分档频率看不到这一点；见回测第 10 节、scripts/drawdown_conflict_experiment.py。
DD_H = 90
DD_THRESHOLDS = (0.2, 0.3)
DD_LEVELS = ((0.4, "高"), (0.2, "中"), (0.0, "低"))   # 按"跌超 20%"的概率分档；全部日子约 33%
# 回测第 10 节（2019 年起逐日样本外）：bss = Brier 技能分（对基准率），old = 原周期层分档频率的技能分
DD_BACKTEST = {0.2: {"bss": 0.201, "old": 0.082, "significant": True},
               0.3: {"bss": 0.110, "old": 0.057, "significant": False}}


def dd_level(p20: float | None) -> str:
    if p20 is None or not np.isfinite(p20):
        return "—"
    return next(name for th, name in DD_LEVELS if p20 >= th)


def _dd_frame(layers: pd.DataFrame, price: pd.Series, start: pd.Timestamp, h: int) -> tuple[pd.DataFrame, pd.Series]:
    lay = layers[layers.index >= start].dropna(subset=["C", "T"])
    return lay, _fwd_max_drawdown(_daily(price), h).reindex(lay.index)


def drawdown_probability(layers: pd.DataFrame, price: pd.Series, date: pd.Timestamp, start: pd.Timestamp,
                         h: int = DD_H, thresholds=DD_THRESHOLDS) -> list[dict]:
    """日期 date 的"未来 h 天内最大跌幅超过 thr"的概率；只用 date 当天已经知道结果的样本（p、base 与网页 app.js 的 ddProb 一致）。
    lo / hi 是概率的 90% 参数不确定区间（按 h 天分块），只反映历史段数少，不含"这次和以往不同"的风险。"""
    lay, dd = _dd_frame(layers, price, start, h)
    m = (lay.index <= date - pd.Timedelta(days=h)) & dd.notna().to_numpy()
    x_now = layers.loc[date, ["C", "T"]].to_numpy(dtype=float) if date in layers.index else np.full(2, np.nan)
    out = []
    for thr in thresholds:
        row = {"thr": thr, "p": None, "base": None, "n": int(m.sum())}
        if m.sum() >= prob.MIN_TRAIN and np.isfinite(x_now).all():
            y = (dd[m] < -thr).to_numpy(dtype=float)
            X = lay.loc[m, ["C", "T"]].to_numpy()
            w = prob.fit(X, y)
            eta = w[0] + x_now @ w[1:]
            se = prob.linear_se(X, y, w, ((lay.index[m] - lay.index[0]).days // h).to_numpy(), x_now)
            p, lo, hi = (float(1 / (1 + np.exp(-(eta + k * se)))) for k in (0, -1.645, 1.645))
            row.update(p=p, base=float(y.mean()), lo=lo, hi=hi)
        out.append(row)
    return out


def drawdown_walk_forward(layers: pd.DataFrame, price: pd.Series, thr: float, start: pd.Timestamp,
                          test_start: pd.Timestamp, h: int = DD_H) -> pd.DataFrame:
    """逐日样本外：每个测试日只用截至当天已知结果的样本重新拟合。返回 p、base、y（是否跌超 thr）。"""
    lay, dd = _dd_frame(layers, price, start, h)
    X, ok = lay[["C", "T"]].to_numpy(), dd.notna().to_numpy()
    y = (dd < -thr).to_numpy(dtype=float)
    idx = lay.index
    cut = idx.searchsorted(idx - pd.Timedelta(days=h), side="right")
    rows, w = {}, None
    for i in np.flatnonzero((idx >= test_start) & ok):
        m = ok[:cut[i]]
        if m.sum() < prob.MIN_TRAIN:
            continue
        w = prob.fit(X[:cut[i]][m], y[:cut[i]][m], w)
        rows[idx[i]] = (1 / (1 + np.exp(-(w[0] + X[i] @ w[1:]))), y[:cut[i]][m].mean(), y[i])
    return pd.DataFrame.from_dict(rows, orient="index", columns=["p", "base", "y"])


NEAR_COST = 1.05                                # 价格 < 已实现价格 × 这个倍数，算"跌到平均成本附近"
NEAR_COST_SINCE = ("2013-01-01", "2018-01-01")  # 两个起点分开报：2014 年那轮深跌对结果影响很大


def near_cost_stats(ind: pd.DataFrame, price: pd.Series, date: pd.Timestamp, h: int = DD_H) -> list[dict]:
    """深跌概率的对照：今天价格在平均成本附近时，历史上同样情形的日子之后 h 天跌超各阈值的占比；不满足条件返回空。"""
    ratio = ind["price"] / ind["realized_price"]
    if not ratio.get(date, np.nan) < NEAR_COST:
        return []
    dd = _fwd_max_drawdown(_daily(price), h).reindex(ratio.index)
    dd = dd[(ratio < NEAR_COST) & dd.notna() & (ratio.index <= date - pd.Timedelta(days=h))]
    out = []
    for since in NEAR_COST_SINCE:
        x = dd[dd.index >= since]
        if len(x):
            out.append({"since": int(since[:4]), "days": len(x), "episodes": len(episodes(x.index)),
                        **{f"gt{thr * 100:.0f}": float((x < -thr).mean()) for thr in DD_THRESHOLDS}})
    return out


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
