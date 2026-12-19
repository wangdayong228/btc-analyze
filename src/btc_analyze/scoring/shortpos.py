"""短线位置：短线动能与多空拥挤（试用：日报展示当天档位并标明未经前向验证，同时存档做前向验证）。

来源：scripts/short_term_feasibility.py 的可行性回测（2026-12-13）。价格类短线指标表现为动量（越强之后越涨），
彼此高度相关；多空比是资金面里唯一有方向信息的信号（越拥挤之后越跌）。这两个结论是看过数据后得出的，
所以日报里标明"试用、未经前向验证"，同时每天存档做前向验证，用事后揭晓的成绩决定转正还是撤下。

信号（事先固定，不再调整）：
- 短线动能 mom：日线 RSI 14、在 30 天高低区间的位置、近 14 天涨跌、偏离 50 日 EMA，各自在最近 3 年里的分位，取平均；
- 多空拥挤 crowd：全市场多空人数比、大户多空持仓比，各自在最近 1 年里的分位，取平均。
两者都在 0～1 之间，按 0.2 / 0.4 / 0.6 / 0.8 分五档（很低 ↓↓、低 ↓、中、高 ↑、很高 ↑↑）。回测里动能越强、拥挤越低，之后越容易涨。
五档是 2026-12-19 从三档细分来的，只改展示和分档统计；转正 / 撤下规则看 IC，与分档无关。

为什么不给概率：把信号用逻辑回归换算成 7 / 14 天上涨概率后，逐日样本外的 Brier 技能分约为 0（概率只在基准率
±2 个百分点内摆动）。信号的价值在排序和两端分档上，所以前向验证看秩相关（IC）和各档的上涨比例，不看概率。
事件：Binance 日线收盘 d + h 天 > d 天（与 prob.py 的上涨口径一致）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SHADOW_H = (7, 14)
SIGNALS = {"mom": "短线动能", "crowd": "多空拥挤"}
SIGN = {"mom": 1, "crowd": -1}           # 回测中的方向：mom 越高越涨，crowd 越高越跌
LABELS = {"mom": ("很弱", "弱", "中", "强", "很强"), "crowd": ("很不拥挤", "不拥挤", "中性", "拥挤", "很拥挤")}
CUTS = (0.2, 0.4, 0.6, 0.8)
ARROWS = ("↓↓", "↓", "", "↑", "↑↑")  # 信号高低（与颜色无关）
# 各档的偏向（报告颜色）：回测里该档 7 / 14 天后上涨占比平均比基准高 / 低 5 个百分点以上的档为 +1 / -1，
# 并且只认回测的方向（SIGN），从着色的档往更极端一侧延伸（多空拥挤的「很拥挤」只低 4 个百分点，随「拥挤」记为 -1）。
# 两端优势只有 5～15 个百分点，颜色最多到 ±1，不用强烈偏多 / 偏空。
TONE = {"mom": (0, 0, 0, 0, 1), "crowd": (1, 0, 0, -1, -1)}
N_TIERS = len(CUTS) + 1
BLOCK = 30
RECENT = pd.Timestamp("2022-10-01")      # 回测里单独看的近期段

# 回测第 14 节（全样本）：IC 与全部日子的上涨占比为 2026-12-13 的结果；各档 h 天后上涨占比为 2026-12-19 按五档重算。日报引用
BACKTEST = {
    ("mom", 7): {"ic": 0.101, "up": (0.50, 0.50, 0.47, 0.53, 0.63), "base": 0.52},
    ("mom", 14): {"ic": 0.141, "up": (0.48, 0.54, 0.49, 0.51, 0.68), "base": 0.53},
    ("crowd", 7): {"ic": -0.099, "up": (0.60, 0.53, 0.55, 0.46, 0.50), "base": 0.52},
    ("crowd", 14): {"ic": -0.167, "up": (0.63, 0.59, 0.53, 0.42, 0.45), "base": 0.51},
}

def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def _pct(x: pd.Series, window: int) -> pd.Series:
    """x 在截至当天的最近 window 天里的分位（只用过去数据）。"""
    return x.rolling(window, min_periods=window // 3).rank(pct=True)


def features(ohlc: pd.DataFrame, ind: pd.DataFrame) -> pd.DataFrame:
    c, h, l = ohlc["close"], ohlc["high"], ohlc["low"]
    raw = pd.DataFrame(index=c.index)
    raw["rsi"] = _rsi(c)
    hi, lo = h.rolling(30).max(), l.rolling(30).min()
    raw["range_30"] = (c - lo) / (hi - lo)
    raw["ret_14"] = np.log(c / c.shift(14))
    raw["dist_ema50"] = c / c.ewm(span=50, adjust=False).mean() - 1
    g = lambda n: ind[n].reindex(c.index) if n in ind else pd.Series(np.nan, index=c.index)  # noqa: E731
    f = pd.DataFrame(index=c.index)
    f["mom"] = pd.concat([_pct(raw[k], 3 * 365) for k in raw], axis=1).mean(axis=1, skipna=False)
    f["crowd"] = pd.concat([_pct(np.log(g("global_ls_account_ratio")), 365),
                            _pct(np.log(g("top_ls_position_ratio")), 365)], axis=1).mean(axis=1, skipna=False)
    return f


def tier(v: float | pd.Series):
    """0～4 档（很低 / 低 / 中 / 高 / 很高）；缺值为 NaN。"""
    # 先舍到 9 位小数：分位均值常落在边界上（如 0.8 / 4 算出 0.19999999999999998），不能因浮点误差掉进下一档
    if isinstance(v, pd.Series):
        return pd.Series(np.digitize(v.round(9), CUTS), index=v.index).where(v.notna())
    return np.nan if v is None or not np.isfinite(v) else int(np.digitize(round(v, 9), CUTS))


def label(sig: str, v: float | None) -> str:
    t = tier(v)
    return "—" if not np.isfinite(t) else LABELS[sig][int(t)]


def tone(sig: str, v: float | None) -> int | None:
    t = tier(v)
    return None if not np.isfinite(t) else TONE[sig][int(t)]


def arrow(v: float | None) -> str:
    t = tier(v)
    return "" if not np.isfinite(t) else ARROWS[int(t)]


def up_target(close: pd.Series, h: int) -> pd.Series:
    """收盘 d + h 天 > d 天为 1；未走完的日子为 NaN。"""
    nxt = close.shift(-h)
    return (nxt > close).astype(float).where(nxt.notna())


def stats(x: pd.Series, close: pd.Series, h: int) -> dict:
    """信号 x 与未来 h 天的关系：秩相关（含块自助 90% 区间）与各档的上涨占比。"""
    from btc_analyze.backtest import bootstrap_ic, rank_ic  # 避免循环导入（backtest 也引用本模块）
    r = np.log(close.shift(-h) / close).reindex(x.index)
    y = up_target(close, h).reindex(x.index)
    m = x.notna() & r.notna()
    x, r, y = x[m], r[m], y[m]
    t = tier(x)
    lo, hi = bootstrap_ic(x, r, BLOCK) if len(x) >= 2 * BLOCK else (np.nan, np.nan)
    return {"n": int(len(x)), "ic": rank_ic(x, r) if len(x) >= 60 else np.nan, "ci": (lo, hi),
            "up": tuple(float(y[t == i].mean()) if (t == i).any() else np.nan for i in range(N_TIERS)),
            "cnt": tuple(int((t == i).sum()) for i in range(N_TIERS)), "up_all": float(y.mean()) if len(y) else np.nan}


def backtest_section(ohlc: pd.DataFrame, ind: pd.DataFrame) -> list[str]:
    """回测第 14 节：两个信号的全样本与近期段表现。"""
    f = features(ohlc, ind)
    c = ohlc["close"]
    md = ["| 信号 | 期限 | 区间 | 天数 | IC（90% 区间） | 各档 h 天后上涨占比（天数） | 全部日子上涨占比 |",
          "|---|---|---|---|---|---|---|"]
    for sig, name in SIGNALS.items():
        x = f[sig].dropna()
        for h in SHADOW_H:
            for lab, xx in ((f"{x.index.min():%Y-%m} 起", x), (f"{RECENT:%Y-%m} 起", x[x.index >= RECENT])):
                s = stats(xx, c, h)
                lo, hi = s["ci"]
                ups = " / ".join(f"{LABELS[sig][i]} {s['up'][i]:.0%}（{s['cnt'][i]}）" for i in range(N_TIERS))
                md.append(f"| {name} | {h} 天 | {lab} | {s['n']} | {s['ic']:+.3f}（[{lo:+.2f}, {hi:+.2f}]） | {ups} | {s['up_all']:.0%} |")
    return md


def values(ohlc: pd.DataFrame, ind: pd.DataFrame, d: pd.Timestamp) -> dict:
    """日期 d 的两个信号（只用截至 d 的数据）；缺数据的为 None。"""
    d = pd.Timestamp(d)
    k = ohlc.loc[:d]
    if d not in k.index:
        return {}
    f = features(k, ind)
    return {s: (float(f.loc[d, s]) if np.isfinite(f.loc[d, s]) else None) for s in SIGNALS}
