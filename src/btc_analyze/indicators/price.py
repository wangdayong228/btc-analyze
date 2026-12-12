"""Moving averages, cycle-top models on price, and classic technical indicators.

Everything is computed bar by bar from data available up to that day (no look-ahead).
Weekly averages include the current, still-forming week the way charting tools show it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def _week_start(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return (idx - pd.to_timedelta(idx.weekday, unit="D")).normalize()


def weekly_live(price: pd.Series, n: int, kind: str = "sma") -> pd.Series:
    """n-week SMA/EMA of weekly closes (weeks start Monday, UTC), where on each day the current
    week's close is that day's price. Equivalent to reading a weekly chart on that day."""
    weeks = _week_start(price.index)
    closes = price.groupby(weeks).last()  # 已完成周的收盘价（最后一周在当天是未完成的，下面只用之前的周）
    prev = pd.Series(weeks, index=price.index)
    if kind == "sma":
        prior_sum = closes.rolling(n - 1, min_periods=n - 1).sum().shift(1)
        return (prior_sum.reindex(prev).to_numpy() + price.to_numpy()) / n
    alpha = 2 / (n + 1)
    prior_ema = closes.ewm(span=n, adjust=False, min_periods=n - 1).mean().shift(1)
    return pd.Series(alpha * price.to_numpy() + (1 - alpha) * prior_ema.reindex(prev).to_numpy(), index=price.index)


def compute(price: pd.Series, ohlc: pd.DataFrame) -> pd.DataFrame:
    """price: daily close (long history). ohlc: daily OHLC (Binance) for range-based indicators."""
    out = pd.DataFrame(index=price.index)
    out["price"] = price

    # ---- 日线均线与周期顶部模型 ----
    for n in (50, 111, 200, 350, 730):
        out[f"ma_{n}d"] = sma(price, n)
    out["mayer_multiple"] = price / out["ma_200d"]
    out["pi_cycle_ratio"] = out["ma_111d"] / (2 * out["ma_350d"])  # ≥ 1 即 Pi Cycle Top 触发
    out["ma_730d_x5"] = out["ma_730d"] * 5
    out["two_year_ma_ratio"] = price / out["ma_730d"]  # < 1 低估区，> 5 过热区

    # ---- 周线：牛市支撑带、200 周均线 ----
    out["sma_20w"] = pd.Series(weekly_live(price, 20, "sma"), index=price.index)
    out["ema_21w"] = weekly_live(price, 21, "ema")
    out["wma_200"] = pd.Series(weekly_live(price, 200, "sma"), index=price.index)
    band_low = out[["sma_20w", "ema_21w"]].min(axis=1)
    band_high = out[["sma_20w", "ema_21w"]].max(axis=1)
    out["bull_band_position"] = np.select(
        [price > band_high, price < band_low], [1.0, -1.0], default=0.0
    )  # 1 在支撑带上方，-1 下方，0 带内
    out.loc[band_low.isna(), "bull_band_position"] = np.nan
    out["price_vs_wma_200"] = price / out["wma_200"]

    # ---- 动量 / 波动 ----
    delta = price.diff()
    rs = wilder(delta.clip(lower=0), 14) / wilder(-delta.clip(upper=0), 14)
    out["rsi_14d"] = 100 - 100 / (1 + rs)
    macd = ema(price, 12) - ema(price, 26)
    out["macd"] = macd
    out["macd_signal"] = ema(macd, 9)
    out["macd_hist"] = macd - out["macd_signal"]
    mid = sma(price, 20)
    out["bb_width_20d"] = 4 * price.rolling(20, min_periods=20).std() / mid

    # ATR 需要高低价，用 Binance 日线
    if not ohlc.empty:
        prev_close = ohlc["close"].shift(1)
        tr = pd.concat(
            [ohlc["high"] - ohlc["low"], (ohlc["high"] - prev_close).abs(), (ohlc["low"] - prev_close).abs()], axis=1
        ).max(axis=1)
        atr = wilder(tr, 14)
        out["atr_14d"] = atr.reindex(out.index)
        out["atr_14d_pct"] = (atr / ohlc["close"]).reindex(out.index)

    # ---- 历史高点与回撤 ----
    ath = price.cummax()
    out["ath"] = ath
    out["drawdown_from_ath"] = price / ath - 1
    is_ath = price >= ath
    last_ath_day = pd.Series(np.where(is_ath, np.arange(len(price)), np.nan), index=price.index).ffill()
    out["days_since_ath"] = np.arange(len(price)) - last_ath_day
    return out
