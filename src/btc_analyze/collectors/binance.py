"""Binance spot klines and USDⓈ-M futures data (funding, OI, long/short ratios, basis)."""

from __future__ import annotations

import logging
import time
from datetime import timedelta

import pandas as pd
import requests

from btc_analyze import config, http
from btc_analyze.collectors.base import (
    INTERVAL_MS,
    Collector,
    CollectorError,
    ms_to_ts,
    now_ms,
    resume_from,
    series_frame,
    to_ms,
)
from btc_analyze.storage import Store

log = logging.getLogger(__name__)

SPOT_BASES = ["https://api.binance.com", "https://data-api.binance.vision"]
FAPI = "https://fapi.binance.com"


def _spot_get(path: str, params: dict) -> list:
    last_exc: Exception | None = None
    for base in SPOT_BASES:
        try:
            return http.get_json(base + path, params)
        except requests.RequestException as exc:  # 换备用域名再试
            last_exc = exc
            log.warning("binance spot %s failed on %s: %s", path, base, exc)
    raise CollectorError(f"binance spot {path} failed: {last_exc}")


def fetch_klines(get, path: str, params: dict, start_ms: int, interval: str, limit: int) -> list[list]:
    """Page forward through a Binance kline endpoint, returning only closed bars."""
    rows: list[list] = []
    cursor = start_ms
    cutoff = now_ms()
    while True:
        batch = get(path, {**params, "interval": interval, "startTime": cursor, "limit": limit})
        if not batch:
            break
        rows.extend(b for b in batch if int(b[6]) < cutoff)  # b[6] = 收盘时间
        last_open = int(batch[-1][0])
        if len(batch) < limit or last_open + INTERVAL_MS[interval] >= cutoff:
            break
        cursor = last_open + INTERVAL_MS[interval]
        time.sleep(0.1)
    return rows


class BinanceSpot(Collector):
    name = "binance_spot"
    description = "Binance 现货 BTCUSDT K 线（1w/1d/4h/1h，2017-08 起）"

    def run(self, store: Store) -> int:
        total = 0
        sym = config.BINANCE_SPOT_SYMBOL
        for interval in config.BINANCE_SPOT_INTERVALS:
            last = store.last_ohlcv_ts("binance", sym, interval)
            start = resume_from(last, config.BINANCE_SPOT_START, timedelta(milliseconds=2 * INTERVAL_MS[interval]))
            rows = fetch_klines(_spot_get, "/api/v3/klines", {"symbol": sym}, to_ms(start), interval, 1000)
            if not rows:
                continue
            df = pd.DataFrame(
                {
                    "source": "binance",
                    "symbol": sym,
                    "interval": interval,
                    "ts": ms_to_ts([r[0] for r in rows]),
                    "open": [float(r[1]) for r in rows],
                    "high": [float(r[2]) for r in rows],
                    "low": [float(r[3]) for r in rows],
                    "close": [float(r[4]) for r in rows],
                    "volume": [float(r[5]) for r in rows],
                    "quote_volume": [float(r[7]) for r in rows],
                    "trades": [int(r[8]) for r in rows],
                    "taker_buy_volume": [float(r[9]) for r in rows],
                }
            )
            n = store.upsert_ohlcv(df)
            log.info("binance spot %s %s: %d bars", sym, interval, n)
            total += n
        return total


def _fapi_get(path: str, params: dict):
    return http.get_json(FAPI + path, params)


# Binance 只保留最近 30 天的统计类接口：metric 名 -> (路径, 额外参数, 字段 -> metric 后缀)
RECENT_30D_ENDPOINTS = {
    "open_interest": ("/futures/data/openInterestHist", {}, {"sumOpenInterest": "oi_btc", "sumOpenInterestValue": "oi_usd"}),
    "global_ls": ("/futures/data/globalLongShortAccountRatio", {}, {"longShortRatio": "global_ls_account_ratio", "longAccount": "global_long_account_pct"}),
    "top_ls_account": ("/futures/data/topLongShortAccountRatio", {}, {"longShortRatio": "top_ls_account_ratio"}),
    "top_ls_position": ("/futures/data/topLongShortPositionRatio", {}, {"longShortRatio": "top_ls_position_ratio"}),
    "taker": ("/futures/data/takerlongshortRatio", {}, {"buySellRatio": "taker_buy_sell_ratio", "buyVol": "taker_buy_vol_btc", "sellVol": "taker_sell_vol_btc"}),
    "basis_quarter": ("/futures/data/basis", {"contractType": "CURRENT_QUARTER"}, {"basisRate": "quarter_basis_rate", "annualizedBasisRate": "quarter_annualized_basis_rate"}),
}
RECENT_PERIODS = ["1h", "1d"]


class BinanceFutures(Collector):
    name = "binance_futures"
    description = "Binance U 本位永续：资金费率、溢价指数、持仓量、多空比、主动买卖比、季度基差"

    def run(self, store: Store) -> int:
        sym = config.BINANCE_UM_SYMBOL
        total = self._funding(store, sym)
        total += self._premium(store, sym)
        total += self._recent(store, sym)
        return total

    def _funding(self, store: Store, sym: str) -> int:
        src = "binance_um"
        last = store.last_series_ts(src, "funding_rate", "8h")
        cursor = to_ms(resume_from(last, config.BINANCE_UM_START, timedelta(days=1)))
        frames = []
        while True:
            batch = _fapi_get("/fapi/v1/fundingRate", {"symbol": sym, "startTime": cursor, "limit": 1000})
            if not batch:
                break
            ts = ms_to_ts([b["fundingTime"] for b in batch])
            frames.append(series_frame(src, "funding_rate", "8h", ts, [b["fundingRate"] for b in batch]))
            if len(batch) < 1000:
                break
            cursor = int(batch[-1]["fundingTime"]) + 1
            time.sleep(0.2)
        n = store.upsert_series(pd.concat(frames)) if frames else 0
        log.info("binance funding: %d rows", n)
        return n

    def _premium(self, store: Store, sym: str) -> int:
        """溢价指数 K 线：永续价格相对指数价格的偏离（收盘值）。"""
        src = "binance_um"
        total = 0
        for interval in ["1d", "1h"]:
            last = store.last_series_ts(src, "premium_index", interval)
            start = resume_from(last, config.BINANCE_UM_START, timedelta(milliseconds=2 * INTERVAL_MS[interval]))
            rows = fetch_klines(_fapi_get, "/fapi/v1/premiumIndexKlines", {"symbol": sym}, to_ms(start), interval, 1500)
            if rows:
                df = series_frame(src, "premium_index", interval, ms_to_ts([r[0] for r in rows]), [r[4] for r in rows])
                total += store.upsert_series(df)
        log.info("binance premium index: %d rows", total)
        return total

    def _recent(self, store: Store, sym: str) -> int:
        src = "binance_um"
        total = 0
        floor = now_ms() - 29 * INTERVAL_MS["1d"]  # 接口只接受最近 30 天内的 startTime
        for key, (path, extra, fields) in RECENT_30D_ENDPOINTS.items():
            for period in RECENT_PERIODS:
                # 每次都重取整个 30 天窗口（请求很少），保证中间断采也不留缺口
                cursor = floor
                params = {**extra, "period": period, "limit": 500}
                params["pair" if key == "basis_quarter" else "symbol"] = sym
                rows: list[dict] = []
                # 这些接口只给 startTime 时会直接返回最新数据，必须带 endTime 按窗口分页
                window = 500 * INTERVAL_MS[period]
                end_all = now_ms()
                while cursor < end_all:
                    end = min(cursor + window - 1, end_all)
                    try:
                        batch = _fapi_get(path, {**params, "startTime": cursor, "endTime": end})
                    except requests.HTTPError as exc:
                        raise CollectorError(f"{path} {period}: {exc}") from exc
                    rows.extend(batch)
                    cursor = end + 1
                    time.sleep(0.2)
                if not rows:
                    continue
                ts = ms_to_ts([r["timestamp"] for r in rows])
                frames = [
                    series_frame(src, metric, period, ts, [r.get(field) or None for r in rows])
                    for field, metric in fields.items()
                ]
                n = store.upsert_series(pd.concat(frames))
                log.info("binance %s %s: %d rows", key, period, n)
                total += n
        return total
