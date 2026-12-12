"""Coinbase Exchange BTC-USD candles (for the Coinbase premium)."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone

import pandas as pd

from btc_analyze import config, http
from btc_analyze.collectors.base import Collector, resume_from
from btc_analyze.storage import Store

log = logging.getLogger(__name__)

BASE = "https://api.exchange.coinbase.com"
GRANULARITY = {"1d": 86400, "1h": 3600}
MAX_CANDLES = 300


class Coinbase(Collector):
    name = "coinbase"
    description = "Coinbase BTC-USD K 线（1d 自 2015-07，1h 自 2024-01），用于计算 Coinbase 溢价"

    def run(self, store: Store) -> int:
        total = 0
        product = config.COINBASE_PRODUCT
        starts = {"1d": config.COINBASE_1D_START, "1h": config.COINBASE_1H_START}
        for interval, gran in GRANULARITY.items():
            last = store.last_ohlcv_ts("coinbase", product, interval)
            cursor = resume_from(last, starts[interval], timedelta(seconds=2 * gran))
            now = datetime.now(timezone.utc).replace(tzinfo=None)
            rows: list[list] = []
            while cursor < now:
                end = min(cursor + timedelta(seconds=gran * MAX_CANDLES), now)
                batch = http.get_json(
                    f"{BASE}/products/{product}/candles",
                    {"granularity": gran, "start": cursor.isoformat() + "Z", "end": end.isoformat() + "Z"},
                )
                rows.extend(batch)
                cursor = end
                time.sleep(0.15)
            if not rows:
                continue
            # [time, low, high, open, close, volume]，按时间倒序；只保留已收盘的 K 线
            cutoff = datetime.now(timezone.utc).timestamp()
            rows = [r for r in rows if r[0] + gran <= cutoff]
            df = pd.DataFrame(rows, columns=["t", "low", "high", "open", "close", "volume"])
            df["ts"] = pd.to_datetime(df["t"], unit="s")
            df["source"], df["symbol"], df["interval"] = "coinbase", product, interval
            n = store.upsert_ohlcv(df)
            log.info("coinbase %s %s: %d bars", product, interval, n)
            total += n
        return total
