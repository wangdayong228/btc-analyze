"""bitcoin-data.com (BGeometrics) free API, run under a tight daily quota.

Free plan: 10 requests/hour, 15/day, last ~4 years of history, and some metrics hide the
latest 7 days. Each run spends what quota remains (keeping a reserve), stalest endpoint first,
so the first backfill finishes over a couple of days.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from btc_analyze import config, http
from btc_analyze.collectors.base import Collector, today_utc
from btc_analyze.storage import Store, utcnow

log = logging.getLogger(__name__)

BASE = "https://api.bitcoin-data.com/v1"
SOURCE = "bgeometrics"
BLOCKED_KEY = "_quota_blocked_until"


class QuotaExhausted(Exception):
    pass


class _Quota:
    def __init__(self) -> None:
        self.hour: int | None = None
        self.day: int | None = None
        self.reset_hour: datetime | None = None
        self.reset_day: datetime | None = None

    def update(self, resp: requests.Response) -> None:
        h = resp.headers
        if h.get("X-RateLimit-Remaining-Hour") is not None:
            self.hour = int(h["X-RateLimit-Remaining-Hour"])
        if h.get("X-RateLimit-Remaining-Day") is not None:
            self.day = int(h["X-RateLimit-Remaining-Day"])
        if h.get("X-RateLimit-Reset-Hour"):
            self.reset_hour = datetime.fromtimestamp(int(h["X-RateLimit-Reset-Hour"]), timezone.utc).replace(tzinfo=None)
        if h.get("X-RateLimit-Reset-Day"):
            self.reset_day = datetime.fromtimestamp(int(h["X-RateLimit-Reset-Day"]), timezone.utc).replace(tzinfo=None)

    def can_spend(self) -> bool:
        if self.hour is not None and self.hour <= 0:
            return False
        if self.day is not None and self.day <= config.BGEOMETRICS_DAILY_RESERVE:
            return False
        return True

    def blocked_until(self) -> datetime | None:
        """额度用尽时，到哪个时间点之前不要再发请求（被拒的请求也会扣当天额度）。"""
        if self.day is not None and self.day <= config.BGEOMETRICS_DAILY_RESERVE:
            return self.reset_day
        if self.hour is not None and self.hour <= 0:
            return self.reset_hour
        return None

    def __str__(self) -> str:
        return f"remaining hour={self.hour} day={self.day}"


def _get(quota: _Quota, path: str, params: dict | None = None):
    if not quota.can_spend():
        raise QuotaExhausted(str(quota))
    try:
        resp = http.get(f"{BASE}/{path}", params)
    except requests.HTTPError as exc:
        if exc.response is not None:
            quota.update(exc.response)
            if exc.response.status_code == 429:
                raise QuotaExhausted(str(quota)) from exc
        raise
    quota.update(resp)
    return resp.json()


def _refresh_hours(key: str) -> float:
    if key == "urpd":
        return config.BGEOMETRICS_URPD_REFRESH_HOURS
    return config.BGEOMETRICS_ENDPOINTS[key]


def _fresh(store: Store, key: str) -> bool:
    last = store.last_success(SOURCE, key)
    return last is not None and utcnow() - last < timedelta(hours=_refresh_hours(key))


def _to_series(endpoint: str, rows: list[dict]) -> pd.DataFrame:
    """Rows look like {"d": "2026-12-01", "unixTs": ..., "<field>": value}; one metric per numeric field."""
    df = pd.DataFrame(rows)
    if df.empty or "d" not in df.columns:
        return pd.DataFrame()
    fields = [c for c in df.columns if c not in ("d", "unixTs", "id")]
    long = df.melt(id_vars="d", value_vars=fields, var_name="field", value_name="value")
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    long["metric"] = endpoint if len(fields) == 1 else endpoint + "." + long["field"]
    long["ts"] = pd.to_datetime(long["d"])
    long["source"], long["interval"] = SOURCE, "1d"
    return long


class BGeometrics(Collector):
    name = "bgeometrics"
    description = "bitcoin-data.com：已实现价格(全网/STH/LTH)、盈利供应占比、CVDD、Transferred Price、SOPR、Reserve Risk、LTH 供应、URPD、现货 ETF 流向与持仓"

    def run(self, store: Store) -> int:
        quota = _Quota()
        self.note = ""
        total = 0
        blocked = store.last_success(SOURCE, BLOCKED_KEY)
        if blocked is not None and utcnow() < blocked:
            self.note = f"额度用尽，{blocked:%Y-%m-%d %H:%M} UTC 之前不再请求"
            log.info("bgeometrics: %s", self.note)
            return 0
        skipped: list[str] = []
        oldest = today_utc() - timedelta(days=config.BGEOMETRICS_HISTORY_DAYS)

        # 先补从未采集过的接口，再按最旧数据优先
        def staleness(ep: str):
            last = store.last_series_ts_like(SOURCE, ep)
            return (last is not None, last or datetime.min)

        try:
            for ep in sorted(config.BGEOMETRICS_ENDPOINTS, key=staleness):
                if _fresh(store, ep):
                    continue
                last = store.last_series_ts_like(SOURCE, ep)
                start = oldest if last is None else max(oldest, (last - timedelta(days=config.BGEOMETRICS_REVISION_DAYS)).date())
                rows = _get(quota, ep, {"startday": start.isoformat()})
                http.archive_raw(SOURCE, f"{ep}_from_{start.isoformat()}", rows)
                n = store.upsert_series(_to_series(ep, rows if isinstance(rows, list) else []))
                store.mark_success(SOURCE, ep)
                log.info("bgeometrics %s: %d rows (%s)", ep, n, quota)
                total += n
            total += self._urpd(store, quota)
        except QuotaExhausted as exc:
            pending = [ep for ep in config.BGEOMETRICS_ENDPOINTS if not _fresh(store, ep)]
            if not _fresh(store, "urpd"):
                pending.append("urpd")
            skipped = pending
            until = quota.blocked_until()
            if until is not None:
                store.set_state(SOURCE, BLOCKED_KEY, until)
            log.warning("bgeometrics quota reached (%s); pending: %s", exc, ", ".join(pending))
        if skipped:
            # 部分完成不算失败，下次运行继续
            self.note = f"额度用尽，待下次补采：{', '.join(skipped)}"
        return total

    def _urpd(self, store: Store, quota: _Quota) -> int:
        """最新一天的 URPD 筹码分布（用于计算筹码集中度），每天 1 次。"""
        if _fresh(store, "urpd"):
            return 0
        rows = _get(quota, "urpd")
        if not isinstance(rows, list) or not rows:
            return 0
        day = rows[0].get("theDate")
        http.archive_raw(SOURCE, f"urpd_{day}", rows)
        df = pd.DataFrame(rows).rename(
            columns={
                "theDate": "day",
                "priceLower": "price_lower",
                "priceUpper": "price_upper",
                "utxoCount": "utxo_count",
                "btcSupply": "btc_supply",
                "pctSupply": "pct_supply",
            }
        )
        df["day"] = pd.to_datetime(df["day"]).dt.date
        df["source"] = SOURCE
        n = store.upsert_urpd(df)
        store.mark_success(SOURCE, "urpd")
        log.info("bgeometrics urpd %s: %d buckets (%s)", day, n, quota)
        return n
