"""关键位：多来源候选价位 → 1.5% 内聚类 → 按来源权重打分，取现价上下最近的支撑与阻力。

来源与权重：
- 缠论中枢 ZG/ZD（周线 2.0，日线 1.5，4 小时 0.8）
- 摆动高低点 = 笔端点（周线 1.5，日线 1.2；各级别最近两个再加 0.5）
- 成交量分布 POC（1.5）/ 价值区上下沿 VAH、VAL（1.0），窗口 90 天、365 天，用 4 小时 K 线
- 斐波那契回撤（1.0）：最近一根周线笔、以及周期低点到历史高点
- 链上与均线成本线（1.5）：已实现价格、STH/LTH 成本、CVDD、Balanced 价格、200 周/200 日均线、牛市支撑带
- 整数关口（0.5）：1 万的整数倍
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FIB_RATIOS = [0.236, 0.382, 0.5, 0.618, 0.786]

ONCHAIN_LEVELS = {
    "realized_price": "已实现价格",
    "sth_realized_price": "STH 成本",
    "lth_realized_price": "LTH 成本",
    "cvdd": "CVDD",
    "balanced_price": "Balanced 价格",
    "wma_200": "200 周均线",
    "ma_200d": "200 日均线",
    "sma_20w": "20 周均线",
    "ema_21w": "21 周 EMA",
    "ma_730d": "730 日均线",
}


def volume_profile(bars: pd.DataFrame, days: int, bin_pct: float = 0.005, value_area: float = 0.7) -> dict | None:
    """把每根 K 线的成交额均匀分布在其高低区间内，求 POC 与 70% 价值区。"""
    if bars.empty:
        return None
    seg = bars[bars.index >= bars.index.max() - pd.Timedelta(days=days)]
    if seg.empty:
        return None
    lo, hi = float(seg["low"].min()), float(seg["high"].max())
    edges = np.exp(np.arange(np.log(lo), np.log(hi) + np.log1p(bin_pct), np.log1p(bin_pct)))
    vol = np.zeros(len(edges) - 1)
    qv = seg["quote_volume"].fillna(seg["volume"] * seg["close"]).to_numpy()
    for h, l, v in zip(seg["high"].to_numpy(), seg["low"].to_numpy(), qv):
        i0 = max(np.searchsorted(edges, l, side="right") - 1, 0)
        i1 = min(np.searchsorted(edges, h, side="right") - 1, len(vol) - 1)
        vol[i0 : i1 + 1] += v / (i1 - i0 + 1)
    poc = int(vol.argmax())
    lo_i, hi_i, acc, total = poc, poc, vol[poc], vol.sum()
    while acc < value_area * total and (lo_i > 0 or hi_i < len(vol) - 1):
        down = vol[lo_i - 1] if lo_i > 0 else -1
        up = vol[hi_i + 1] if hi_i < len(vol) - 1 else -1
        if up >= down:
            hi_i += 1
            acc += up
        else:
            lo_i -= 1
            acc += down
    mid = lambda i: float(np.sqrt(edges[i] * edges[i + 1]))  # noqa: E731
    return {"poc": mid(poc), "vah": float(edges[hi_i + 1]), "val": float(edges[lo_i])}


def fib_levels(low: float, high: float, label: str) -> list[tuple]:
    return [(high - r * (high - low), f"{label} 回撤 {r}") for r in FIB_RATIOS]


def collect(close: float, chan_frames: dict, bars_4h: pd.DataFrame, daily_bars: pd.DataFrame, indicators: dict) -> list[dict]:
    """候选价位列表：[{price, source, weight}]。"""
    c: list[dict] = []

    def add(price, source, weight):
        if price is not None and np.isfinite(price) and price > 0:
            c.append({"price": float(price), "source": source, "weight": weight})

    for level, w_zs, w_sw in (("1w", 2.0, 1.5), ("1d", 1.5, 1.2), ("4h", 0.8, 0.0)):
        f = chan_frames.get(level)
        if f is None:
            continue
        zs = f["zs"]
        for _, z in zs.tail(3).iterrows():
            add(z["zg"], f"{level} 中枢上沿 ZG", w_zs)
            add(z["zd"], f"{level} 中枢下沿 ZD", w_zs)
        if w_sw:
            bis = f["bis"].tail(8)
            for i, (_, b) in enumerate(bis.iterrows()):
                kind = "高点" if b["direction"] == "up" else "低点"
                recent = 0.5 if i >= len(bis) - 2 else 0.0  # 最近两个摆动点额外加权
                add(b["end_price"], f"{level} 摆动{kind} {b['end']:%Y-%m-%d}", w_sw + recent)

    for days in (90, 365):
        vp = volume_profile(bars_4h, days)
        if vp:
            add(vp["poc"], f"{days} 天成交量 POC", 1.5)
            add(vp["vah"], f"{days} 天价值区上沿", 1.0)
            add(vp["val"], f"{days} 天价值区下沿", 1.0)

    wk = chan_frames.get("1w", {}).get("bis")
    if wk is not None and not wk.empty:
        last = wk.iloc[-1]
        for p, label in fib_levels(min(last["start_price"], last["end_price"]), max(last["start_price"], last["end_price"]), "最近周线笔"):
            add(p, label, 1.0)
    if not daily_bars.empty:
        ath_time = daily_bars["high"].idxmax()
        ath = float(daily_bars["high"].max())
        window = daily_bars[(daily_bars.index >= ath_time - pd.Timedelta(days=4 * 365)) & (daily_bars.index <= ath_time)]
        cycle_low = float(window["low"].min())
        if close < ath:
            for p, label in fib_levels(cycle_low, ath, "周期低点→历史高点"):
                add(p, label, 1.0)

    for key, label in ONCHAIN_LEVELS.items():
        add(indicators.get(key), label, 1.5)

    step = 10_000
    for k in range(int(close * 0.5 // step), int(close * 1.6 // step) + 1):
        if k > 0:
            add(k * step, "整数关口", 0.5)
    return c


def cluster(cands: list[dict], close: float, tol: float = 0.015) -> list[dict]:
    cands = sorted(cands, key=lambda x: x["price"])
    groups: list[list[dict]] = []
    for x in cands:
        if groups:
            g = groups[-1]
            center = sum(y["price"] * y["weight"] for y in g) / sum(y["weight"] for y in g)
            if abs(x["price"] / center - 1) <= tol:
                g.append(x)
                continue
        groups.append([x])
    out = []
    for g in groups:
        w = sum(y["weight"] for y in g)
        price = sum(y["price"] * y["weight"] for y in g) / w
        out.append(
            {
                "price": price,
                "low": min(y["price"] for y in g),
                "high": max(y["price"] for y in g),
                "score": round(w, 2),
                "distance_pct": (price / close - 1) * 100,
                "sources": [y["source"] for y in sorted(g, key=lambda y: -y["weight"])],
            }
        )
    return out


def key_levels(clusters: list[dict], close: float, n: int = 4, min_score: float = 1.5) -> dict:
    strong = [c for c in clusters if c["score"] >= min_score]
    supports = sorted([c for c in strong if c["price"] < close], key=lambda c: -c["price"])[:n]
    resistances = sorted([c for c in strong if c["price"] > close], key=lambda c: c["price"])[:n]
    return {"supports": supports, "resistances": resistances}
