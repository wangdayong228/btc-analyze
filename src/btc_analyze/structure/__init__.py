"""结构识别：多级别缠论、道氏结构、RSI 背离、波浪计数、关键位。"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from btc_analyze.structure import chan, levels, waves
from btc_analyze.storage import Store

LEVELS = ["1w", "1d", "4h", "1h"]
LEVEL_NAMES = {"1w": "周线", "1d": "日线", "4h": "4 小时", "1h": "1 小时"}


@dataclass
class StructureResult:
    summary: dict                      # 可序列化为 JSON 的当前结构
    frames: dict[str, dict]            # level -> {"bis", "zs", "signals"} DataFrame


def dow_structure(bis_df: pd.DataFrame, close: float) -> dict:
    """道氏结构：最近两个摆动高点、两个摆动低点（笔端点）是否同时抬高/降低。"""
    highs = bis_df[bis_df["direction"] == "up"]["end_price"].tail(2).tolist()
    lows = bis_df[bis_df["direction"] == "down"]["end_price"].tail(2).tolist()
    if len(highs) < 2 or len(lows) < 2:
        return {"trend": "数据不足"}
    hh, hl = highs[1] > highs[0], lows[1] > lows[0]
    if hh and hl:
        trend = "上升（高点、低点抬高）"
        broken = close < lows[1]
        note = f"收盘跌破最近低点 {lows[1]:,.0f}，上升结构受损" if broken else ""
    elif not hh and not hl:
        trend = "下降（高点、低点降低）"
        broken = close > highs[1]
        note = f"收盘升破最近高点 {highs[1]:,.0f}，下降结构受损" if broken else ""
    else:
        trend = "震荡（高低点方向不一致）"
        note = ""
    return {"trend": trend, "last_highs": highs, "last_lows": lows, "note": note}


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn)


def rsi_divergence(r: chan.ChanResult) -> dict:
    """最近两个笔顶 / 笔底处的 RSI 背离。收盘已经越过第二个顶（底）时视为失效，不再输出。"""
    rs = rsi(r.bars["close"]).to_numpy()
    close = float(r.bars["close"].iloc[-1])
    tops = [b.end for b in r.bis if b.direction == "up"][-2:]
    bottoms = [b.end for b in r.bis if b.direction == "down"][-2:]
    out = {}
    if len(tops) == 2 and tops[1].price > tops[0].price and rs[tops[1].raw] < rs[tops[0].raw] and close < tops[1].price:
        out["bearish"] = f"顶背离：价格新高 {tops[1].price:,.0f}，RSI {rs[tops[0].raw]:.0f}→{rs[tops[1].raw]:.0f}"
    if len(bottoms) == 2 and bottoms[1].price < bottoms[0].price and rs[bottoms[1].raw] > rs[bottoms[0].raw] and close > bottoms[1].price:
        out["bullish"] = f"底背离：价格新低 {bottoms[1].price:,.0f}，RSI {rs[bottoms[0].raw]:.0f}→{rs[bottoms[1].raw]:.0f}"
    return out


def level_state(bars: pd.DataFrame) -> tuple[chan.ChanResult, dict, pd.DataFrame]:
    """单个级别的结构状态：缠论 + 道氏 + RSI 背离。"""
    r = chan.analyze(bars)
    st = chan.current_state(r)
    bis_df = chan.bis_frame(r)
    st["dow"] = dow_structure(bis_df, st["close"])
    st["rsi_divergence"] = rsi_divergence(r)
    return r, st, bis_df


def wave_counts(bis_df: pd.DataFrame, st: dict, close: float) -> list[dict]:
    """波浪：BTC 波动幅度大，各级别都用对数刻度（比例按涨跌幅计算，不会出现负目标价）。"""
    pend = st.get("pending", {}).get("extreme")
    counts = waves.count_waves(waves.swing_points(bis_df), close, log_scale=True, pending=pend)
    return [
        {
            "direction": c.direction, "score": c.score, "position": c.position,
            "invalidation": c.invalidation, "warning": c.warning, "targets": c.targets, "progress": c.progress, "ratios": c.ratios,
            "points": [{"time": t, "price": p, "label": lab} for t, p, lab in c.points],
        }
        for c in counts
    ]


def _ohlcv(store: Store, source: str, symbol: str, interval: str) -> pd.DataFrame:
    df = store.con.execute(
        "SELECT ts, open, high, low, close, volume, quote_volume FROM ohlcv "
        "WHERE source=? AND symbol=? AND interval=? ORDER BY ts",
        [source, symbol, interval],
    ).df()
    return df.set_index(pd.DatetimeIndex(df.pop("ts")))


def load_bars(store: Store, interval: str) -> pd.DataFrame:
    """Binance 现货 K 线。周线、日线在 Binance 开始（2017-08）之前用 Coinbase BTC-USD 日线补齐，
    周线由日线按周一开盘聚合（与 Binance 周线口径相同），这样结构识别能覆盖 2017 年那一轮。
    两者重叠期日收盘价相差 < 0.2%。"""
    bn = _ohlcv(store, "binance", "BTCUSDT", interval)
    if interval not in ("1d", "1w"):
        return bn
    cb = _ohlcv(store, "coinbase", "BTC-USD", "1d")
    if cb.empty or bn.empty:
        return bn
    if interval == "1d":
        early = cb[cb.index < bn.index[0]]
    else:
        wk = cb.resample("W-MON", label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "quote_volume": "sum"})
        # 只保留完整的周（第一周可能不完整，丢弃）
        wk = wk[wk.index >= cb.index[0]]
        early = wk[wk.index < bn.index[0]].dropna(subset=["close"])
    return pd.concat([early, bn])


_load_bars = load_bars


def _latest_indicators(store: Store) -> dict:
    rows = store.con.execute(
        "SELECT name, arg_max(value, date) FROM indicators WHERE value IS NOT NULL GROUP BY name"
    ).fetchall()
    return {k: v for k, v in rows}


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, pd.Timestamp):
        return x.strftime("%Y-%m-%d %H:%M") if (x.hour or x.minute) else x.strftime("%Y-%m-%d")
    if hasattr(x, "item"):
        return x.item()
    return x


def compute_structure(store: Store) -> StructureResult:
    bars = {iv: _load_bars(store, iv) for iv in LEVELS}
    summary: dict = {"levels": {}}
    frames: dict[str, dict] = {}
    for iv in LEVELS:
        b = bars[iv]
        if b.empty:
            continue
        r, st, bis_df = level_state(b)
        frames[iv] = {"bis": bis_df, "zs": chan.zs_frame(r), "signals": chan.signals_frame(r)}
        summary["levels"][iv] = st

    close = float(bars["1d"]["close"].iloc[-1])
    summary["close"] = close
    summary["as_of_bar"] = bars["1d"].index[-1]

    summary["waves"] = {
        iv: wave_counts(frames[iv]["bis"], summary["levels"][iv], close) for iv in ("1w", "1d", "4h") if iv in frames
    }

    ind = _latest_indicators(store)
    cands = levels.collect(close, frames, bars["4h"], bars["1d"], ind)
    summary["key_levels"] = levels.key_levels(levels.cluster(cands, close), close)
    return StructureResult(summary=_jsonable(summary), frames=frames)
