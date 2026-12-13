"""短线位置指标可行性回测（一次性研究脚本，不进入日报）。

问题：价格类 / 资金面类的"短线位置"指标，能否预测未来 1 / 3 / 7 / 14 天的涨跌？
在周期层低估时，能否帮助择时（改善 30 天后的收益或进场后的回撤）？

口径：
- 价格：2017-08-17 之前用 Coinbase 日线，之后用 Binance BTCUSDT 日线（UTC 收盘）。成交量特征只用 Binance 段。
- 特征只用截至当天收盘的数据；收益为未来 h 天对数收益（收盘到收盘）。
- IC 为秩相关；90% 区间用块长 30 天的循环块自助法（特征本身持续数周，块长取 h 会低估区间）。
- 分三段（2015–2018、2019–2022、2023 至今）看方向是否一致。
- 组合检验用逐年滚动样本外：每个测试年只用之前（再留 h 天）的数据决定用哪些指标、取什么符号。

用法：.venv/bin/python scripts/short_term_feasibility.py  → 写入 data/backtest/short-term-feasibility-<日期>.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from btc_analyze.backtest import PERIODS, bootstrap_ic, rank_ic
from btc_analyze.storage import Store

HS = (1, 3, 7, 14)
BLOCK = 30
START = pd.Timestamp("2015-08-01")


# ---------------- 数据 ----------------

def load_ohlcv(store: Store) -> pd.DataFrame:
    q = "SELECT ts, open, high, low, close, volume FROM ohlcv WHERE source=? AND interval='1d' ORDER BY ts"
    bn = store.con.execute(q, ["binance"]).df()
    cb = store.con.execute(q, ["coinbase"]).df()
    bn, cb = ((d.assign(ts=pd.to_datetime(d["ts"])).set_index("ts")) for d in (bn, cb))
    cb = cb[cb.index < bn.index[0]].copy()
    cb["volume"] = np.nan
    return pd.concat([cb, bn]).sort_index()


def load_ind(store: Store, names: list[str]) -> pd.DataFrame:
    df = store.con.execute(f"SELECT date, name, value FROM indicators WHERE name IN ({','.join('?' * len(names))})", names).df()
    w = df.pivot(index="date", columns="name", values="value")
    w.index = pd.DatetimeIndex(w.index)
    return w


def load_layers(store: Store) -> pd.DataFrame:
    df = store.con.execute("SELECT date, key, value FROM scores WHERE key IN ('C','T','composite')").df()
    w = df.pivot(index="date", columns="key", values="value")
    w.index = pd.DatetimeIndex(w.index)
    return w


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


# ---------------- 特征 ----------------
# 名称 → (中文说明, 分组)。正值的含义写在说明里；IC 正 = 值越大之后越涨（动量），负 = 均值回归。
FEATURES = {
    "ret_3": ("近 3 天涨跌", "动能"),
    "ret_7": ("近 7 天涨跌", "动能"),
    "ret_14": ("近 14 天涨跌", "动能"),
    "ret_30": ("近 30 天涨跌", "动能"),
    "streak": ("连涨（+）/ 连跌（−）天数", "动能"),
    "rsi_d": ("日线 RSI 14", "超买超卖"),
    "rsi_4h": ("4 小时 RSI 14（日收盘时）", "超买超卖"),
    "z_20": ("偏离 20 日均线（σ）", "超买超卖"),
    "dist_ema20": ("偏离 20 日 EMA（%）", "超买超卖"),
    "dist_ema50": ("偏离 50 日 EMA（%）", "超买超卖"),
    "range_30": ("在 30 天高低区间的位置（0～1）", "区间位置"),
    "range_90": ("在 90 天高低区间的位置（0～1）", "区间位置"),
    "dd_30": ("距 30 天最高价的回撤", "区间位置"),
    "rv_7_30": ("7 天 / 30 天实现波动（收窄 < 1）", "波动"),
    "bbw_pct": ("布林带宽度 1 年分位", "波动"),
    "vol_z": ("成交量相对 20 日（log，Binance）", "成交量"),
    "fund_z": ("资金费率 7 日均（1 年 z 分数）", "资金面"),
    "premium": ("永续溢价指数", "资金面"),
    "basis": ("季度合约年化基差", "资金面"),
    "oi_7d": ("持仓量 7 日变化", "资金面"),
    "ls": ("全市场多空人数比（log）", "资金面"),
    "top_ls": ("大户多空持仓比（log）", "资金面"),
    "fg": ("恐惧贪婪指数", "情绪"),
    "cb_prem": ("Coinbase 溢价 7 日均", "资金面"),
}


def build_features(store: Store) -> tuple[pd.DataFrame, pd.Series]:
    k = load_ohlcv(store)
    c, h, l = k["close"], k["high"], k["low"]
    lc = np.log(c)
    r = lc.diff()
    f = pd.DataFrame(index=k.index)
    for n in (3, 7, 14, 30):
        f[f"ret_{n}"] = lc - lc.shift(n)
    sgn = np.sign(r).fillna(0)
    grp = (sgn != sgn.shift()).cumsum()
    f["streak"] = sgn.groupby(grp).cumsum()
    f["rsi_d"] = rsi(c)
    k4 = store.con.execute("SELECT ts, close FROM ohlcv WHERE source='binance' AND interval='4h' ORDER BY ts").df()
    k4["ts"] = pd.to_datetime(k4["ts"])
    r4 = rsi(k4.set_index("ts")["close"])
    # 日线 d 的收盘 = d 日 20:00 那根 4h 的收盘
    r4.index = r4.index.normalize()
    f["rsi_4h"] = r4.groupby(level=0).last().reindex(f.index)
    sma, sd = c.rolling(20).mean(), c.rolling(20).std()
    f["z_20"] = (c - sma) / sd
    f["dist_ema20"] = c / c.ewm(span=20, adjust=False).mean() - 1
    f["dist_ema50"] = c / c.ewm(span=50, adjust=False).mean() - 1
    for n in (30, 90):
        hi, lo = h.rolling(n).max(), l.rolling(n).min()
        f[f"range_{n}"] = (c - lo) / (hi - lo)
    f["dd_30"] = c / h.rolling(30).max() - 1
    f["rv_7_30"] = r.rolling(7).std() / r.rolling(30).std()
    bbw = 4 * sd / sma
    f["bbw_pct"] = bbw.rolling(365, min_periods=180).rank(pct=True)
    f["vol_z"] = np.log(k["volume"] / k["volume"].rolling(20).mean())

    ind = load_ind(store, ["funding_rate_7d_avg", "premium_index", "basis_quarter_annualized", "oi_7d_change_pct",
                           "global_ls_account_ratio", "top_ls_position_ratio", "fear_greed", "coinbase_premium_7d_avg"]).reindex(f.index)
    fr = ind["funding_rate_7d_avg"]
    f["fund_z"] = (fr - fr.rolling(365, min_periods=180).mean()) / fr.rolling(365, min_periods=180).std()
    f["premium"] = ind["premium_index"]
    f["basis"] = ind["basis_quarter_annualized"]
    f["oi_7d"] = ind["oi_7d_change_pct"]
    f["ls"] = np.log(ind["global_ls_account_ratio"])
    f["top_ls"] = np.log(ind["top_ls_position_ratio"])
    f["fg"] = ind["fear_greed"]
    f["cb_prem"] = ind["coinbase_premium_7d_avg"]
    return f.loc[START:], c


def fwd(c: pd.Series, h: int) -> pd.Series:
    return np.log(c.shift(-h) / c)


# ---------------- 检验 ----------------

def ic_table(f: pd.DataFrame, c: pd.Series) -> pd.DataFrame:
    rows = []
    fr = {h: fwd(c, h).reindex(f.index) for h in HS}
    for name in FEATURES:
        x = f[name]
        row = {"name": name, "start": x.first_valid_index()}
        for h in HS:
            row[f"ic{h}"] = rank_ic(x, fr[h])
        row["lo7"], row["hi7"] = bootstrap_ic(x, fr[7], BLOCK)
        row["lo1"], row["hi1"] = bootstrap_ic(x, fr[1], BLOCK)
        for a, b, lab in PERIODS:
            m = (f.index >= a) & (f.index <= b)
            row[lab] = rank_ic(x[m], fr[7][m]) if x[m].notna().sum() >= 365 else np.nan
        # 极端分位：最低 / 最高 10% 的日子 7 天后上涨占比
        q = x.rank(pct=True)
        y7 = fr[7]
        row["lo_up"] = (y7[(q <= 0.1) & y7.notna()] > 0).mean()
        row["hi_up"] = (y7[(q >= 0.9) & y7.notna()] > 0).mean()
        row["base_up"] = (y7[x.notna() & y7.notna()] > 0).mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("name")


def verdict(r: pd.Series) -> str:
    segs = [r[p[2]] for p in PERIODS if np.isfinite(r[p[2]])]
    same = len(segs) >= 2 and (all(s > 0 for s in segs) or all(s < 0 for s in segs))
    if np.isfinite(r["lo7"]) and (r["lo7"] > 0 or r["hi7"] < 0):
        return "显著" + ("，各段一致" if same else "，各段不一致")
    return "方向一致但不显著" if same else "不显著"


def walk_forward(f: pd.DataFrame, c: pd.Series, h: int, thr: float = 0.03, years=range(2019, 2027)) -> tuple[pd.Series, dict]:
    """每个测试年：用之前（留 h 天）的数据算各特征 IC，|IC| ≥ thr 的特征按 IC 符号、按训练期分位标准化后等权平均。"""
    y = fwd(c, h).reindex(f.index)
    out, used = [], {}
    for Y in years:
        te = (f.index >= pd.Timestamp(f"{Y}-01-01")) & (f.index < pd.Timestamp(f"{Y + 1}-01-01"))
        tr = f.index < pd.Timestamp(f"{Y}-01-01") - pd.Timedelta(days=h)
        sel = {}
        for n in FEATURES:
            if f.loc[tr, n].notna().sum() < 730:
                continue
            ic = rank_ic(f.loc[tr, n], y[tr])
            if np.isfinite(ic) and abs(ic) >= thr:
                sel[n] = np.sign(ic)
        used[Y] = sel
        if not sel:
            continue
        parts = []
        for n, s in sel.items():
            trv = f.loc[tr, n].dropna().to_numpy()
            pct = np.searchsorted(np.sort(trv), f.loc[te, n].to_numpy()) / len(trv)
            parts.append(pd.Series(s * (pct - 0.5), index=f.index[te]).where(f.loc[te, n].notna()))
        out.append(pd.concat(parts, axis=1).mean(axis=1))
    return pd.concat(out), used


def timing_table(f: pd.DataFrame, c: pd.Series, lay: pd.DataFrame, feats: list[str]) -> list[str]:
    """周期层低估（C ≥ 0.75）的日子里，按短线特征三分位，看 30 天后收益和进场后 30 天最大回撤。"""
    y30 = fwd(c, 30).reindex(f.index)
    lowf = np.log(pd.concat([c.shift(-i) for i in range(1, 31)], axis=1).min(axis=1) / c).reindex(f.index)
    C = lay["C"].reindex(f.index)
    md = []
    for cond, lab in ((C >= 0.75, "周期层低估（C ≥ 0.75）"), (C.notna(), "全部日子")):
        md += [f"**{lab}**", "", "| 特征 | 三分位 | 天数 | 段数 | 30 天平均涨跌 | 30 天上涨占比 | 进场后 30 天最大回撤中位 |", "|---|---|---|---|---|---|---|"]
        for n in feats:
            m = cond & f[n].notna() & y30.notna()
            if m.sum() < 90:
                continue
            q = pd.qcut(f.loc[m, n].rank(method="first"), 3, labels=["低", "中", "高"])
            for t in ("低", "中", "高"):
                idx = q.index[q == t]
                eps = episodes(idx)
                md.append(f"| {FEATURES[n][0]} | {t} | {len(idx)} | {eps} | {np.expm1(y30[idx]).mean():+.1%} | "
                          f"{(y30[idx] > 0).mean():.0%} | {np.expm1(lowf[idx]).median():+.1%} |")
        md.append("")
    return md


def resid_rank(y: pd.Series, x: pd.Series) -> pd.Series:
    """y 的秩对 x 的秩做线性回归后的残差：去掉 y 中能由 x 解释的部分。"""
    m = y.notna() & x.notna()
    ry, rx = y[m].rank(), x[m].rank()
    b = np.polyfit(rx, ry, 1)
    return (ry - np.polyval(b, rx)).reindex(y.index)


def episodes(idx: pd.DatetimeIndex, gap: int = 30) -> int:
    if len(idx) == 0:
        return 0
    d = pd.Series(idx).diff().dt.days.fillna(gap + 1)
    return int((d > gap).sum())


def fmt(v, pct=False):
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v:+.1%}" if pct else f"{v:+.2f}"


def main() -> int:
    store = Store()
    f, c = build_features(store)
    lay = load_layers(store)
    t = ic_table(f, c)
    seg = [p[2] for p in PERIODS]
    today = pd.Timestamp.now("UTC").strftime("%Y-%m-%d")
    md = [f"# 短线位置指标可行性回测（{today}）", "",
          f"样本：{f.index[0]:%Y-%m-%d} 至 {f.index[-1]:%Y-%m-%d}，价格 2017-08 前用 Coinbase、之后用 Binance 日线。"
          "收益为未来 h 天对数收益（收盘到收盘）。IC 为秩相关，正 = 值越大之后越涨（动量），负 = 值越大之后越跌（均值回归）。"
          f"90% 区间用块长 {BLOCK} 天的块自助法。共比较 {len(FEATURES)} 个特征 × {len(HS)} 个期限，按 90% 区间偶然“显著”的约有 1/10。", "",
          "## 1. 逐个特征", "",
          "| 分组 | 特征 | 起始 | IC 1 | IC 3 | IC 7 | IC 14 | 7 天区间 | " + " | ".join(f"7 天 {s}" for s in seg) +
          " | 最低 10% → 7 天上涨 | 最高 10% → 7 天上涨 | 基准 | 判定 |",
          "|---|---|---|---|---|---|---|---|" + "---|" * len(seg) + "---|---|---|---|"]
    for n, r in t.iterrows():
        md.append(f"| {FEATURES[n][1]} | {FEATURES[n][0]} | {r['start']:%Y-%m} | " + " | ".join(fmt(r[f'ic{h}']) for h in HS) +
                  f" | [{fmt(r['lo7'])}, {fmt(r['hi7'])}] | " + " | ".join(fmt(r[s]) for s in seg) +
                  f" | {r['lo_up']:.0%} | {r['hi_up']:.0%} | {r['base_up']:.0%} | {verdict(r)} |")

    md += ["", "## 2. 组合：逐年滚动样本外", "",
           "每个测试年只用之前的数据挑特征（训练期 |IC| ≥ 0.03）并定符号，按训练期分位等权合成。表中是拼起来的样本外 IC，以及合成分最高 / 最低 20% 的日子在该期限上的上涨占比。", "",
           "| 期限 | 样本外 IC | 90% 区间 | 2019–2022 | 2023 至今 | 最低 20% 上涨 | 最高 20% 上涨 | 全部上涨 | 每年选中的特征数 |",
           "|---|---|---|---|---|---|---|---|---|"]
    wf_detail, combos = [], {}
    for h in HS:
        s, used = walk_forward(f, c, h)
        combos[h] = s
        y = fwd(c, h).reindex(s.index)
        lo, hi = bootstrap_ic(s, y, BLOCK)
        a = s.index < pd.Timestamp("2023-01-01")
        q = s.rank(pct=True)
        mm = y.notna()
        md.append(f"| {h} 天 | {fmt(rank_ic(s, y))} | [{fmt(lo)}, {fmt(hi)}] | {fmt(rank_ic(s[a], y[a]))} | {fmt(rank_ic(s[~a], y[~a]))} | "
                  f"{(y[(q <= .2) & mm] > 0).mean():.0%} | {(y[(q >= .8) & mm] > 0).mean():.0%} | {(y[mm] > 0).mean():.0%} | "
                  f"{'/'.join(str(len(v)) for v in used.values())} |")
        if h == 7:
            wf_detail = [f"- {Y}：" + ("、".join(f"{FEATURES[n][0]}（{'+' if sg > 0 else '−'}）" for n, sg in v.items()) or "无") for Y, v in used.items()]
    md += ["", "7 天期限每年选中的特征（+ 动量，− 均值回归）：", ""] + wf_detail

    md += ["", "## 3. 择时：周期层低估时，按短线位置分三档进场", "",
           "看在同样“周期层低估”的日子里，短线位置不同的进场时点，30 天后的结果有没有差别。段数 = 相隔 30 天以上算新的一段。", ""]
    md += timing_table(f, c, lay, ["rsi_d", "z_20", "range_30", "ret_14", "dd_30", "fund_z"])

    md += ["## 4. 增量：短线信号是否只是重复了现有的趋势层 / 综合分", "",
           "把短线信号对趋势层（或综合分）做秩回归，取残差再算 IC。残差 IC 仍显著 = 有现有评分里没有的信息。"
           "注意综合分的层权重是看过 2015 年起全部数据后选定的，它在这里的 IC 偏乐观。", "",
           "| 期限 | 信号 | IC | 与趋势层的秩相关 | 去掉趋势层后 IC（90% 区间） | 去掉综合分后 IC（90% 区间） | 对照：趋势层 IC | 对照：综合分 IC |",
           "|---|---|---|---|---|---|---|---|"]
    L = lay.reindex(f.index)
    sigs = [(h, "短线组合（第 2 节，样本外；以价格类为主，2023 年起含多空比）", combos[h]) for h in (3, 7, 14)]
    sigs += [(h, FEATURES[n][0], f[n]) for h in (7, 14) for n in ("ls", "top_ls")]
    for h, lab, x in sigs:
        x = x.dropna()
        y = fwd(c, h).reindex(x.index)
        T, comp = L["T"].reindex(x.index), L["composite"].reindex(x.index)
        r1, r2 = resid_rank(x, T), resid_rank(x, comp)
        a1, b1 = bootstrap_ic(r1, y, BLOCK)
        a2, b2 = bootstrap_ic(r2, y, BLOCK)
        md.append(f"| {h} 天 | {lab} | {fmt(rank_ic(x, y))} | {fmt(rank_ic(x, T))} | {fmt(rank_ic(r1, y))}（[{fmt(a1)}, {fmt(b1)}]） | "
                  f"{fmt(rank_ic(r2, y))}（[{fmt(a2)}, {fmt(b2)}]） | {fmt(rank_ic(T, y))} | {fmt(rank_ic(comp, y))} |")

    md += ["", "## 5. 结论（2026-12-13）", "",
           "- **价格类短线指标是动量，不是均值回归。**RSI、偏离均线、区间位置、近 14 / 30 天涨跌的 IC 都是正的：越强之后越涨。"
           "这些指标彼此高度相关（与日线 RSI 的秩相关 0.83～0.93），实际上是同一个信号。单个 7 天 IC 约 +0.08～+0.11，三段方向一致。",
           "- **能预测的主要是“强势之后继续涨”，弱势不太能预测下跌。**最高 10% 的日子 7 天后上涨约 60%～65%（基准 54%），最低 10% 与基准差不多。",
           "- **逐年滚动样本外组合**：7 天 IC +0.08（区间不含 0），14 天 +0.12；合成分最高 20% 的日子 7 天后上涨 60%，基准 52%。期限越短越弱，1 天基本无效。",
           "- **和现有评分是互补的。**短线组合与综合分几乎不相关（综合分里周期层与短线动量负相关），去掉综合分后 IC 基本不变，确实是新信息。2019 年起综合分自身的 7 天 IC 约 +0.11，比全样本的 +0.05 高，但其权重是看过全部数据选的。",
           "- **资金面里只有多空比有方向信息**：全市场多空人数比、大户多空持仓比越高，之后越跌（逆向），7 / 14 天 IC 约 −0.10～−0.16，去掉趋势层后仍显著。"
           "但只有 2020-08 以来的数据（约 6 年、两段），大户多空持仓比在 2019–2022 段较弱。资金费率、基差、持仓量变化、溢价指数对方向没有信息，与回测第 13 节一致。",
           "- **择时与直觉相反**：周期层低估时，在短线超卖（RSI 低、区间下沿、近 14 天大跌）时进场，30 天后平均涨幅约 +5%～+7%，"
           "在短线偏强时进场约 +11%～+13%，且超卖进场之后的回撤更深。但只有 8～12 段，差别未做显著性检验，只能当作方向性证据：至少“低估时等超卖再买”没有得到支持。",
           "- **注意**：24 个特征 × 4 个期限一共比较了 96 组，偶然显著的约有 10 组；结论只采信多个相关指标同时成立、三段方向一致、样本外也成立的部分。",
           ""]

    out = Path("data/backtest") / f"short-term-feasibility-{today}.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
