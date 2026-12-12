"""Small free sources: Fear & Greed, mempool.space, DefiLlama stablecoins, FRED."""

from __future__ import annotations

import io
import logging
import time

import pandas as pd

from btc_analyze import config, http
from btc_analyze.collectors.base import Collector, series_frame, today_utc
from btc_analyze.storage import Store

log = logging.getLogger(__name__)


class FearGreed(Collector):
    name = "fear_greed"
    description = "alternative.me 恐惧贪婪指数（2018-02 起）"

    def run(self, store: Store) -> int:
        payload = http.get_json("https://api.alternative.me/fng/", {"limit": 0, "format": "json"})
        data = payload.get("data", [])
        http.archive_raw("alternative_me", "fng", data)
        ts = pd.to_datetime([int(d["timestamp"]) for d in data], unit="s")
        n = store.upsert_series(series_frame("alternative_me", "fear_greed", "1d", ts, [d["value"] for d in data]))
        log.info("fear & greed: %d rows", n)
        return n


class Mempool(Collector):
    name = "mempool"
    description = "mempool.space 全网算力与难度（用于 Hash Ribbons，与 Coin Metrics 互相校验）"

    def run(self, store: Store) -> int:
        payload = http.get_json("https://mempool.space/api/v1/mining/hashrate/all")
        http.archive_raw("mempool", "hashrate_all", payload)
        hr = payload.get("hashrates", [])
        diff = payload.get("difficulty", [])
        frames = [
            series_frame(
                "mempool", "hashrate", "1d",
                pd.to_datetime([h["timestamp"] for h in hr], unit="s").normalize(),
                [h["avgHashrate"] for h in hr],
            ),
            # 难度只在调整时变化，按调整时间记录
            series_frame(
                "mempool", "difficulty", "event",
                pd.to_datetime([d["time"] for d in diff], unit="s"),
                [d["difficulty"] for d in diff],
            ),
        ]
        n = store.upsert_series(pd.concat(frames))
        log.info("mempool: %d rows", n)
        return n


class DefiLlamaStablecoins(Collector):
    name = "defillama"
    description = "DefiLlama 稳定币流通量（总量、USDT、USDC）"

    def run(self, store: Store) -> int:
        frames = []
        for metric, coin_id in config.DEFILLAMA_STABLECOINS.items():
            params = {"stablecoin": coin_id} if coin_id is not None else None
            data = http.get_json("https://stablecoins.llama.fi/stablecoincharts/all", params)
            http.archive_raw("defillama", metric, data)
            ts = pd.to_datetime([int(d["date"]) for d in data], unit="s")
            values = [(d.get("totalCirculatingUSD") or {}).get("peggedUSD") for d in data]
            frames.append(series_frame("defillama", metric, "1d", ts, values))
            time.sleep(0.5)
        n = store.upsert_series(pd.concat(frames))
        log.info("defillama: %d rows", n)
        return n


class Fred(Collector):
    name = "fred"
    description = "FRED 宏观：美债收益率、实际利率、美元指数、联邦基金利率、纳指、标普、美联储资产、M2"

    def run(self, store: Store) -> int:
        total = 0
        for series_id, interval in config.FRED_SERIES.items():
            resp = http.get(
                "https://fred.stlouisfed.org/graph/fredgraph.csv",
                {"id": series_id, "cosd": "2010-01-01", "coed": today_utc().isoformat()},
            )
            df = pd.read_csv(io.StringIO(resp.text))
            date_col = df.columns[0]
            http.archive_raw("fred", series_id, resp.text)
            n = store.upsert_series(
                series_frame("fred", series_id, interval, pd.to_datetime(df[date_col]), df[series_id])
            )
            log.info("fred %s: %d rows", series_id, n)
            total += n
            time.sleep(0.5)
        return total
