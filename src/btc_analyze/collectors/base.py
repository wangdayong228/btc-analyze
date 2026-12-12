"""Collector base class and time helpers."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pandas as pd

from btc_analyze.storage import Store

INTERVAL_MS = {
    "1m": 60_000,
    "1h": 3_600_000,
    "4h": 4 * 3_600_000,
    "8h": 8 * 3_600_000,
    "1d": 86_400_000,
    "1w": 7 * 86_400_000,
}


class CollectorError(RuntimeError):
    pass


class Collector:
    """A data source. `run` fetches new data (backfilling when the store is empty)."""

    name: str = ""
    description: str = ""
    note: str = ""  # 本次运行的附加说明（如额度不足、部分跳过），写入采集日志

    def run(self, store: Store) -> int:
        raise NotImplementedError


def now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


def to_ms(d: date | datetime) -> int:
    if isinstance(d, datetime):
        dt = d if d.tzinfo else d.replace(tzinfo=timezone.utc)
    else:
        dt = datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def ms_to_ts(values) -> pd.Series:
    """Epoch milliseconds -> naive UTC timestamps."""
    return pd.to_datetime(pd.Series(values, dtype="int64"), unit="ms")


def today_utc() -> date:
    return datetime.now(timezone.utc).date()


def resume_from(last: datetime | None, default_start: date | datetime, overlap: timedelta) -> datetime:
    """Start point for an incremental fetch: last stored point minus an overlap, or the default start."""
    if last is None:
        if isinstance(default_start, datetime):
            return default_start
        return datetime(default_start.year, default_start.month, default_start.day)
    return last - overlap


def series_frame(source: str, metric: str, interval: str, ts, values) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "source": source,
            "metric": metric,
            "interval": interval,
            "ts": pd.to_datetime(pd.Series(ts)).reset_index(drop=True),
            "value": pd.to_numeric(pd.Series(values), errors="coerce").reset_index(drop=True),
        }
    )
