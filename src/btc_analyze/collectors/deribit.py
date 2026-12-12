"""Deribit DVOL (BTC implied volatility index)."""

from __future__ import annotations

import logging
import time
from datetime import timedelta

import pandas as pd

from btc_analyze import config, http
from btc_analyze.collectors.base import Collector, now_ms, resume_from, to_ms
from btc_analyze.storage import Store

log = logging.getLogger(__name__)

URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
DAY_MS = 86_400_000
WINDOW_DAYS = 900  # 接口单次最多返回约 1000 个点


class DeribitDvol(Collector):
    name = "deribit"
    description = "Deribit BTC DVOL 隐含波动率指数（日线，2021-03 起）"

    def run(self, store: Store) -> int:
        last = store.last_ohlcv_ts("deribit", "BTC-DVOL", "1d")
        cursor = to_ms(resume_from(last, config.DERIBIT_DVOL_START, timedelta(days=2)))
        end_all = now_ms()
        rows: list[list] = []
        while cursor < end_all:
            end = min(cursor + WINDOW_DAYS * DAY_MS, end_all)
            data = http.get_json(
                URL,
                {"currency": "BTC", "resolution": "1D", "start_timestamp": cursor, "end_timestamp": end},
            )
            rows.extend(data["result"]["data"])
            cursor = end + 1
            time.sleep(0.2)
        rows = [r for r in rows if r[0] + DAY_MS <= end_all]  # 丢掉未收盘的当天
        if not rows:
            return 0
        df = pd.DataFrame(rows, columns=["t", "open", "high", "low", "close"])
        df["ts"] = pd.to_datetime(df["t"], unit="ms")
        df["source"], df["symbol"], df["interval"] = "deribit", "BTC-DVOL", "1d"
        n = store.upsert_ohlcv(df)
        log.info("deribit dvol: %d bars", n)
        return n
