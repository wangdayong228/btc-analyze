"""Binance spot klines and USDⓈ-M futures data (funding, OI, long/short ratios, basis).

持仓量、多空比、季度基差的统计接口只保留最近 30 天，更早的历史另外回补（每次运行只补缺的日子）：
- 持仓量、多空比：data.binance.vision 的每日 metrics 文件（2020-09 起，5 分钟快照），取每天 00:00 的快照，
  与接口的日数据口径一致（持仓量逐位相同，多空比相差 < 0.1%）；
- 季度基差：季度合约连续 K 线与指数价格 K 线的日收盘算出（2021-02 起），与接口的值相差约 0.0002（年化约 0.2 个百分点）；
  距交割不足 7 天的日子年化会被放大，跳过。
"""

from __future__ import annotations

import io
import logging
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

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
    today_utc,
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

VISION_BASE = "https://data.binance.vision/data/futures/um/daily/metrics"
VISION_START = date(2020, 9, 1)
VISION_STATE = "vision_metrics_checked_through"
VISION_FIELDS = {
    "sum_open_interest": "oi_btc",
    "sum_open_interest_value": "oi_usd",
    "count_toptrader_long_short_ratio": "top_ls_account_ratio",
    "sum_toptrader_long_short_ratio": "top_ls_position_ratio",
    "count_long_short_ratio": "global_ls_account_ratio",
}
BASIS_START = date(2021, 2, 1)


def _quarter_expiry(t: pd.Timestamp) -> pd.Timestamp:
    """t 之后最近一次季度合约交割：3 / 6 / 9 / 12 月最后一个周五 08:00 UTC。"""
    y, m = t.year, t.month
    while True:
        qm = ((m - 1) // 3 + 1) * 3
        last = pd.Timestamp(year=y, month=qm, day=1) + pd.offsets.MonthEnd(0)
        exp = last - pd.Timedelta(days=(last.weekday() - 4) % 7) + pd.Timedelta(hours=8)
        if exp > t:
            return exp
        m = qm + 1
        if m > 12:
            y, m = y + 1, 1


class BinanceFutures(Collector):
    name = "binance_futures"
    description = "Binance U 本位永续：资金费率、溢价指数、持仓量、多空比、主动买卖比、季度基差"

    def run(self, store: Store) -> int:
        sym = config.BINANCE_UM_SYMBOL
        total = self._funding(store, sym)
        total += self._premium(store, sym)
        total += self._recent(store, sym)
        total += self._vision_metrics(store, sym)
        total += self._basis_history(store, sym)
        return total

    def _vision_metrics(self, store: Store, sym: str) -> int:
        """持仓量、多空比的历史：data.binance.vision 每日 metrics 文件里当天 00:00 的快照（时间戳 = 当天 00:00，同接口）。"""
        src = "binance_um"
        have = {d.date() for (d,) in store._all(
            "SELECT ts FROM series WHERE source=? AND metric='oi_btc' AND interval='1d'", [src])}
        checked = store.last_success(src, VISION_STATE)
        last_day = today_utc() - timedelta(days=1)
        days = [d for d in (VISION_START + timedelta(days=i) for i in range((last_day - VISION_START).days + 1))
                if d not in have and (checked is None or d > checked.date())]
        if not days:
            return 0

        def fetch(d: date):
            url = f"{VISION_BASE}/{sym}/{sym}-metrics-{d:%Y-%m-%d}.zip"
            for attempt in range(3):
                try:
                    r = http.session().get(url, timeout=config.HTTP_TIMEOUT)
                    if r.status_code == 404:
                        return d, None
                    r.raise_for_status()
                    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                        df = pd.read_csv(z.open(z.namelist()[0]))
                    t = pd.to_datetime(df["create_time"])
                    row = df[(t >= pd.Timestamp(d)) & (t <= pd.Timestamp(d) + pd.Timedelta(minutes=30))]
                    if row.empty:
                        return d, None
                    return d, row.loc[t[row.index].idxmin()]
                except (requests.RequestException, zipfile.BadZipFile, KeyError, ValueError) as exc:
                    if attempt == 2:
                        log.warning("binance vision metrics %s: %s", d, exc)
                        return d, False
                    time.sleep(1 + attempt)

        log.info("binance vision metrics: backfilling %d days", len(days))
        with ThreadPoolExecutor(max_workers=8) as ex:
            got = list(ex.map(fetch, days))
        rows = [(d, r) for d, r in got if r is not None and r is not False]
        n = 0
        if rows:
            ts = [pd.Timestamp(d) for d, _ in rows]
            # 个别文件的持仓量是 0（数据缺失），按缺值处理
            val = lambda r, f: r.get(f) if pd.notna(r.get(f)) and float(r.get(f)) > 0 else None  # noqa: E731
            frames = [series_frame(src, metric, "1d", ts, [val(r, field) for _, r in rows]) for field, metric in VISION_FIELDS.items()]
            n = store.upsert_series(pd.concat(frames))
        # 下载失败的日子下次重试；最近几天的文件可能还没发布，不标记为已检查
        failed = [d for d, r in got if r is False]
        through = min([*failed, last_day - timedelta(days=3)]) - timedelta(days=1)
        if checked is None or through > checked.date():
            store.set_state(src, VISION_STATE, datetime(through.year, through.month, through.day))
        log.info("binance vision metrics: %d rows (%d days, %d missing files, %d failed)",
                 n, len(rows), sum(r is None for _, r in got), len(failed))
        return n

    def _basis_history(self, store: Store, sym: str) -> int:
        """季度基差的历史：季度合约连续 K 线与指数价格 K 线的日收盘。只写接口数据没有覆盖的日子。"""
        src = "binance_um"
        have = {d for (d,) in store._all(
            "SELECT ts FROM series WHERE source=? AND metric='quarter_basis_rate' AND interval='1d'", [src])}
        start = to_ms(BASIS_START)
        q = fetch_klines(_fapi_get, "/fapi/v1/continuousKlines", {"pair": sym, "contractType": "CURRENT_QUARTER"}, start, "1d", 1500)
        ix = fetch_klines(_fapi_get, "/fapi/v1/indexPriceKlines", {"pair": sym}, start, "1d", 1500)
        if not q or not ix:
            return 0
        qc = pd.Series({int(r[0]): float(r[4]) for r in q})
        ic = pd.Series({int(r[0]): float(r[4]) for r in ix})
        df = pd.DataFrame({"q": qc, "i": ic}).dropna()
        df.index = pd.to_datetime(df.index, unit="ms") + pd.Timedelta(days=1)  # 收盘快照 = 次日 00:00，同接口
        df = df[~df.index.isin(have)]
        df["rate"] = df["q"] / df["i"] - 1
        df["days_left"] = [(_quarter_expiry(t) - t).total_seconds() / 86400 for t in df.index]
        df = df[df["days_left"] >= 7]
        if df.empty:
            return 0
        df["ann"] = df["rate"] * 365 / df["days_left"]
        n = store.upsert_series(pd.concat([
            series_frame(src, "quarter_basis_rate", "1d", df.index, df["rate"]),
            series_frame(src, "quarter_annualized_basis_rate", "1d", df.index, df["ann"]),
        ]))
        log.info("binance basis history: %d rows", n)
        return n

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
