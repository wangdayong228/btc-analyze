"""Read stored data as daily pandas series aligned to UTC dates.

Date convention: a daily value labelled D describes the day D (UTC), i.e. as of its close at
D+1 00:00. Binance/Coinbase/Deribit bars are labelled by open time, Coin Metrics by day, so
they already agree. Snapshot-style series (open interest, long/short ratios, basis) are
stamped at the end of their period and are shifted back to the day they close.
"""

from __future__ import annotations

import pandas as pd

from btc_analyze.storage import Store

EMPTY = pd.Series(dtype="float64")


class Loader:
    def __init__(self, store: Store):
        self.store = store

    def raw(self, source: str, metric: str, interval: str = "1d") -> pd.Series:
        df = self.store.con.execute(
            "SELECT ts, value FROM series WHERE source=? AND metric=? AND interval=? ORDER BY ts",
            [source, metric, interval],
        ).df()
        if df.empty:
            return EMPTY.copy()
        return pd.Series(df["value"].to_numpy(dtype="float64"), index=pd.DatetimeIndex(df["ts"]), name=metric)

    def daily(self, source: str, metric: str, interval: str = "1d", how: str = "last", snapshot: bool = False) -> pd.Series:
        """Aggregate a series to one value per UTC day."""
        s = self.raw(source, metric, interval)
        if s.empty:
            return s
        idx = s.index - pd.Timedelta(milliseconds=1) if snapshot else s.index
        return s.groupby(idx.normalize()).agg(how)

    def ohlcv(self, source: str, symbol: str, interval: str = "1d") -> pd.DataFrame:
        df = self.store.con.execute(
            "SELECT ts, open, high, low, close, volume FROM ohlcv "
            "WHERE source=? AND symbol=? AND interval=? ORDER BY ts",
            [source, symbol, interval],
        ).df()
        return df.set_index(pd.DatetimeIndex(df.pop("ts")))

    def urpd(self, source: str = "bgeometrics") -> pd.DataFrame:
        return self.store.con.execute(
            "SELECT day, price_lower, price_upper, btc_supply FROM urpd WHERE source=? ORDER BY day, price_lower",
            [source],
        ).df()
