"""Coin Metrics Community API: free daily on-chain metrics for BTC."""

from __future__ import annotations

import logging
import time
from datetime import timedelta

import pandas as pd

from btc_analyze import config, http
from btc_analyze.collectors.base import Collector, resume_from
from btc_analyze.storage import Store

log = logging.getLogger(__name__)

URL = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"


class CoinMetrics(Collector):
    name = "coinmetrics"
    description = "Coin Metrics 社区版：价格、市值、MVRV、流通量、算力、活跃地址、交易所流量、发行量（2009 起）"

    def run(self, store: Store) -> int:
        last = store.last_series_ts("coinmetrics", "PriceUSD", "1d")
        start = resume_from(last, config.COINMETRICS_START, timedelta(days=config.COINMETRICS_REVISION_DAYS))
        params = {
            "assets": "btc",
            "metrics": ",".join(config.COINMETRICS_METRICS),
            "frequency": "1d",
            "page_size": 10000,
            "start_time": start.strftime("%Y-%m-%d"),
            "null_as_zero": "false",
        }
        records: list[dict] = []
        url, query = URL, params
        while url:
            payload = http.get_json(url, query)
            records.extend(payload.get("data", []))
            url, query = payload.get("next_page_url"), None
            if url:
                time.sleep(0.7)  # 社区版限频 10 次 / 6 秒
        if not records:
            return 0
        http.archive_raw("coinmetrics", f"asset-metrics_from_{params['start_time']}", records)
        wide = pd.DataFrame(records)
        wide["ts"] = pd.to_datetime(wide["time"]).dt.tz_localize(None)
        metrics = [m for m in config.COINMETRICS_METRICS if m in wide.columns]
        long = wide.melt(id_vars="ts", value_vars=metrics, var_name="metric", value_name="value")
        long["value"] = pd.to_numeric(long["value"], errors="coerce")
        long["source"], long["interval"] = "coinmetrics", "1d"
        n = store.upsert_series(long)
        log.info("coinmetrics: %d rows (%d days)", n, len(wide))
        return n
