"""DuckDB storage: OHLCV bars, generic time series, URPD distributions, run log."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from btc_analyze import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS ohlcv (
    source VARCHAR NOT NULL,
    symbol VARCHAR NOT NULL,
    interval VARCHAR NOT NULL,
    ts TIMESTAMP NOT NULL,          -- 开盘时间，UTC
    open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
    volume DOUBLE,
    quote_volume DOUBLE,
    trades BIGINT,
    taker_buy_volume DOUBLE,
    PRIMARY KEY (source, symbol, interval, ts)
);

CREATE TABLE IF NOT EXISTS series (
    source VARCHAR NOT NULL,
    metric VARCHAR NOT NULL,
    interval VARCHAR NOT NULL,
    ts TIMESTAMP NOT NULL,          -- UTC；日级数据为当日 00:00
    value DOUBLE,
    PRIMARY KEY (source, metric, interval, ts)
);

CREATE TABLE IF NOT EXISTS urpd (
    source VARCHAR NOT NULL,
    day DATE NOT NULL,
    price_lower DOUBLE NOT NULL,
    price_upper DOUBLE,
    utxo_count BIGINT,
    btc_supply DOUBLE,
    pct_supply DOUBLE,
    PRIMARY KEY (source, day, price_lower)
);

CREATE TABLE IF NOT EXISTS fetch_state (
    source VARCHAR NOT NULL,
    key VARCHAR NOT NULL,
    last_success_at TIMESTAMP,
    PRIMARY KEY (source, key)
);

-- 计算结果：每次 compute 全量重算并替换
CREATE TABLE IF NOT EXISTS indicators (
    name VARCHAR NOT NULL,
    date DATE NOT NULL,
    value DOUBLE,
    PRIMARY KEY (name, date)
);

-- 每天计算时各指标的最新值存档（当天能看到什么），回测时用来避免数据回补修订带来的偏差
CREATE TABLE IF NOT EXISTS indicator_snapshots (
    as_of DATE NOT NULL,            -- 计算当天（UTC）
    name VARCHAR NOT NULL,
    value_date DATE,                -- 该值对应的数据日期
    value DOUBLE,
    computed_at TIMESTAMP,
    PRIMARY KEY (as_of, name)
);

CREATE TABLE IF NOT EXISTS halving_overlay (
    unit VARCHAR NOT NULL,          -- day / month_mean / month_last
    cycle INTEGER NOT NULL,         -- 减半年份
    "offset" INTEGER NOT NULL,      -- 减半后第几天 / 第几月
    value DOUBLE,
    PRIMARY KEY (unit, cycle, "offset")
);

-- 结构识别（缠论笔/中枢/买卖点），每次计算整表替换；latest 结构的 JSON 每天存档一份
CREATE TABLE IF NOT EXISTS chan_bis (
    level VARCHAR NOT NULL,
    start TIMESTAMP NOT NULL,
    "end" TIMESTAMP NOT NULL,
    direction VARCHAR,
    start_price DOUBLE,
    end_price DOUBLE,
    macd_area DOUBLE,
    confirmed_at TIMESTAMP,
    PRIMARY KEY (level, start)
);

CREATE TABLE IF NOT EXISTS chan_zs (
    level VARCHAR NOT NULL,
    start TIMESTAMP NOT NULL,
    "end" TIMESTAMP,
    zg DOUBLE,
    zd DOUBLE,
    gg DOUBLE,
    dd DOUBLE,
    bi_count INTEGER,
    PRIMARY KEY (level, start)
);

CREATE TABLE IF NOT EXISTS chan_signals (
    level VARCHAR NOT NULL,
    time TIMESTAMP NOT NULL,
    kind VARCHAR NOT NULL,
    price DOUBLE,
    confirmed_at TIMESTAMP,
    detail VARCHAR,
    PRIMARY KEY (level, time, kind)
);

CREATE TABLE IF NOT EXISTS structure_snapshots (
    as_of DATE NOT NULL PRIMARY KEY,  -- 计算当天（UTC），同一天多次计算以最后一次为准
    computed_at TIMESTAMP,
    summary JSON
);

-- 打分：结构子项逐日前推的历史分数（只依赖当时已收盘的 K 线，结果不变，增量缓存）
CREATE TABLE IF NOT EXISTS score_struct_history (
    date DATE NOT NULL,
    key VARCHAR NOT NULL,
    value DOUBLE,
    PRIMARY KEY (date, key)
);

-- 上面分数对应的判定说明（如「向下背驰（力度比 0.72）」），同样增量缓存，供网页的子项详情使用
CREATE TABLE IF NOT EXISTS score_struct_text (
    date DATE NOT NULL,
    key VARCHAR NOT NULL,
    text VARCHAR,
    PRIMARY KEY (date, key)
);

-- 全历史子项与层得分（每次整表替换）
CREATE TABLE IF NOT EXISTS scores (
    date DATE NOT NULL,
    key VARCHAR NOT NULL,           -- 子项 key，或 C/T/S/F、*_coverage、composite
    value DOUBLE,
    PRIMARY KEY (date, key)
);

-- 每日报告存档：data_date 为报告对应的日线收盘日，同一天多次生成以最后一次为准
CREATE TABLE IF NOT EXISTS daily_reports (
    data_date DATE NOT NULL PRIMARY KEY,
    generated_at TIMESTAMP,
    close DOUBLE,
    composite DOUBLE,
    c DOUBLE, t DOUBLE, s DOUBLE, f DOUBLE,
    conclusion VARCHAR,
    confidence VARCHAR,
    phase VARCHAR,
    detail JSON,
    markdown VARCHAR,
    state VARCHAR                   -- 周期状态（regime.STATES）
);

-- 前向验证：每天日报给出的上涨概率，每个数据日、每个期限只记第一次（之后重算日报不覆盖）
CREATE TABLE IF NOT EXISTS forecasts (
    data_date DATE NOT NULL,        -- 预测所依据的日线收盘日
    h INTEGER NOT NULL,             -- 期限（天）
    p DOUBLE,                       -- 上涨概率
    base DOUBLE,                    -- 当时的历史基准率
    composite DOUBLE,
    conclusion VARCHAR,
    weights_version VARCHAR,
    code_version VARCHAR,           -- git 短哈希，-dirty 表示有未提交改动
    made_at TIMESTAMP,              -- 生成时间（UTC）
    on_time BOOLEAN,                -- 是否在收盘后 48 小时内做出（补跑的不参与打分）
    PRIMARY KEY (data_date, h)
);

-- 前向验证：每天日报给出的 90 天深跌概率（周期层 + 趋势层 → 逻辑回归，口径见 scoring/regime.py），只记第一次
CREATE TABLE IF NOT EXISTS dd_forecasts (
    data_date DATE NOT NULL,
    h INTEGER NOT NULL,             -- 期限（天）
    thr DOUBLE NOT NULL,            -- 跌幅阈值，如 0.2 = 期限内收盘最低点比当天收盘低 20% 以上
    p DOUBLE,
    base DOUBLE,                    -- 当时的历史基准率
    c DOUBLE,                       -- 当天周期层、趋势层得分
    t DOUBLE,
    code_version VARCHAR,
    made_at TIMESTAMP,
    on_time BOOLEAN,
    PRIMARY KEY (data_date, h, thr)
);

CREATE TABLE IF NOT EXISTS shadow_forecasts (
    data_date DATE NOT NULL,        -- 影子预测（只存档、不展示），口径见 scoring/shortmove.py
    h INTEGER NOT NULL,
    event VARCHAR NOT NULL,         -- drop：最低价跌超 10%；big：涨或跌超 10%
    model VARCHAR NOT NULL,         -- dvol / dvol_ls
    p DOUBLE,
    base DOUBLE,
    code_version VARCHAR,
    made_at TIMESTAMP,
    on_time BOOLEAN,
    PRIMARY KEY (data_date, h, event, model)
);

CREATE TABLE IF NOT EXISTS short_position (
    data_date DATE PRIMARY KEY,     -- 短线位置（影子预测，只存档、不展示），口径见 scoring/shortpos.py
    mom DOUBLE,                     -- 短线动能（0～1）
    crowd DOUBLE,                   -- 多空拥挤（0～1）
    code_version VARCHAR,
    made_at TIMESTAMP,
    on_time BOOLEAN
);

CREATE TABLE IF NOT EXISTS collect_log (
    run_at TIMESTAMP NOT NULL,
    collector VARCHAR NOT NULL,
    status VARCHAR NOT NULL,
    rows BIGINT,
    duration_s DOUBLE,
    message VARCHAR
);
"""

OHLCV_COLS = [
    "source", "symbol", "interval", "ts", "open", "high", "low", "close",
    "volume", "quote_volume", "trades", "taker_buy_volume",
]
SERIES_COLS = ["source", "metric", "interval", "ts", "value"]
URPD_COLS = ["source", "day", "price_lower", "price_upper", "utxo_count", "btc_supply", "pct_supply"]


def utcnow() -> datetime:
    """Naive UTC now, matching how timestamps are stored."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Store:
    def __init__(self, path: Path = config.DB_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(path))
        self.con.execute(SCHEMA)
        self.con.execute("ALTER TABLE daily_reports ADD COLUMN IF NOT EXISTS state VARCHAR")

    def close(self) -> None:
        self.con.close()

    def _all(self, sql: str, params: list | None = None) -> list[tuple]:
        return self.con.execute(sql, params or []).fetchall()

    def _scalar(self, sql: str, params: list | None = None):
        rows = self._all(sql, params)
        return rows[0][0] if rows else None

    # ---- writes ----
    def _upsert(self, table: str, cols: list[str], keys: list[str], df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        df = df.reindex(columns=cols).drop_duplicates(subset=keys, keep="last")
        self.con.register("_incoming", df)
        try:
            self._all(
                f"INSERT OR REPLACE INTO {table} ({', '.join(cols)}) "
                f"SELECT {', '.join(cols)} FROM _incoming"
            )
        finally:
            self.con.unregister("_incoming")
        return len(df)

    def upsert_ohlcv(self, df: pd.DataFrame) -> int:
        return self._upsert("ohlcv", OHLCV_COLS, ["source", "symbol", "interval", "ts"], df)

    def upsert_series(self, df: pd.DataFrame) -> int:
        df = df.dropna(subset=["value"])
        return self._upsert("series", SERIES_COLS, ["source", "metric", "interval", "ts"], df)

    def upsert_urpd(self, df: pd.DataFrame) -> int:
        return self._upsert("urpd", URPD_COLS, ["source", "day", "price_lower"], df)

    def mark_success(self, source: str, key: str) -> None:
        self.set_state(source, key, utcnow())

    def set_state(self, source: str, key: str, at: datetime) -> None:
        self._all("INSERT OR REPLACE INTO fetch_state VALUES (?, ?, ?)", [source, key, at])

    def log_run(self, collector: str, status: str, rows: int, duration_s: float, message: str = "") -> None:
        self._all(
            "INSERT INTO collect_log VALUES (?, ?, ?, ?, ?, ?)",
            [utcnow(), collector, status, rows, duration_s, message],
        )

    def replace_indicators(self, daily: pd.DataFrame, overlay: pd.DataFrame) -> int:
        """Replace computed indicators and archive today's latest values."""
        long = (
            daily.rename_axis("date").reset_index()
            .melt(id_vars="date", var_name="name", value_name="value")
            .dropna(subset=["value"])
        )
        long["date"] = pd.to_datetime(long["date"]).dt.date
        latest = long.sort_values("date").groupby("name").tail(1)
        snap = pd.DataFrame(
            {
                "as_of": utcnow().date(),
                "name": latest["name"].to_numpy(),
                "value_date": latest["date"].to_numpy(),
                "value": latest["value"].to_numpy(),
                "computed_at": utcnow(),
            }
        )
        self._all("BEGIN TRANSACTION")
        try:
            self._all("DELETE FROM indicators")
            self.con.register("_ind", long[["name", "date", "value"]])
            self._all("INSERT INTO indicators SELECT name, date, value FROM _ind")
            self.con.unregister("_ind")
            self._all("DELETE FROM halving_overlay")
            self.con.register("_ov", overlay[["unit", "cycle", "offset", "value"]])
            self._all('INSERT INTO halving_overlay SELECT unit, cycle, "offset", value FROM _ov')
            self.con.unregister("_ov")
            self.con.register("_snap", snap)
            self._all(
                "INSERT OR REPLACE INTO indicator_snapshots SELECT as_of, name, value_date, value, computed_at FROM _snap"
            )
            self.con.unregister("_snap")
            self._all("COMMIT")
        except Exception:
            self._all("ROLLBACK")
            raise
        return len(long)

    # ---- reads ----
    def replace_structure(self, frames: dict, summary: dict) -> None:
        import json

        now = utcnow()
        tables = {"bis": ("chan_bis", ["start", "end", "direction", "start_price", "end_price", "macd_area", "confirmed_at"]),
                  "zs": ("chan_zs", ["start", "end", "zg", "zd", "gg", "dd", "bi_count"]),
                  "signals": ("chan_signals", ["time", "kind", "price", "confirmed_at", "detail"])}
        self.con.execute("BEGIN")
        try:
            for key, (table, cols) in tables.items():
                self.con.execute(f"DELETE FROM {table}")
                parts = [f[key].assign(level=lvl) for lvl, f in frames.items() if not f[key].empty]
                if not parts:
                    continue
                df = pd.concat(parts, ignore_index=True)[["level", *cols]]
                self.con.register("_s", df)
                collist = ", ".join(f'"{c}"' for c in ["level", *cols])
                self.con.execute(f"INSERT OR REPLACE INTO {table} ({collist}) SELECT {collist} FROM _s")
                self.con.unregister("_s")
            self.con.execute(
                "INSERT OR REPLACE INTO structure_snapshots VALUES (?, ?, ?)",
                [now.date(), now, json.dumps(summary, ensure_ascii=False)],
            )
            self.con.execute("COMMIT")
        except Exception:
            self.con.execute("ROLLBACK")
            raise

    def load_struct_history(self) -> pd.DataFrame:
        df = self.con.execute("SELECT date, key, value FROM score_struct_history").df()
        if df.empty:
            return pd.DataFrame()
        wide = df.pivot(index="date", columns="key", values="value")
        wide.index = pd.DatetimeIndex(wide.index)
        return wide

    def append_struct_history(self, wide: pd.DataFrame) -> None:
        if wide.empty:
            return
        long = wide.rename_axis("date").reset_index().melt(id_vars="date", var_name="key", value_name="value")
        long["date"] = pd.to_datetime(long["date"]).dt.date
        self.con.register("_h", long)
        self.con.execute("INSERT OR REPLACE INTO score_struct_history SELECT date, key, value FROM _h")
        self.con.unregister("_h")

    def load_struct_text(self) -> pd.DataFrame:
        df = self.con.execute("SELECT date, key, text FROM score_struct_text").df()
        if df.empty:
            return pd.DataFrame(index=pd.DatetimeIndex([]))
        wide = df.pivot(index="date", columns="key", values="text")
        wide.index = pd.DatetimeIndex(wide.index)
        return wide

    def append_struct_text(self, wide: pd.DataFrame) -> None:
        if wide.empty:
            return
        long = wide.rename_axis("date").reset_index().melt(id_vars="date", var_name="key", value_name="text")
        long["date"] = pd.to_datetime(long["date"]).dt.date
        self.con.register("_h", long)
        self.con.execute("INSERT OR REPLACE INTO score_struct_text SELECT date, key, text FROM _h")
        self.con.unregister("_h")

    def save_scores(self, comp: pd.DataFrame, layers: pd.DataFrame, report: dict) -> None:
        wide = comp.join(layers)
        long = wide.rename_axis("date").reset_index().melt(id_vars="date", var_name="key", value_name="value").dropna()
        long["date"] = pd.to_datetime(long["date"]).dt.date
        self.con.execute("BEGIN")
        try:
            self.con.execute("DELETE FROM scores")
            self.con.register("_sc", long)
            self.con.execute("INSERT INTO scores SELECT date, key, value FROM _sc")
            self.con.unregister("_sc")
            cols = ("data_date", "generated_at", "close", "composite", "c", "t", "s", "f",
                    "conclusion", "confidence", "phase", "detail", "markdown", "state")
            self.con.execute(
                f"INSERT OR REPLACE INTO daily_reports ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                [report.get(k) for k in cols],
            )
            self.con.execute("COMMIT")
        except Exception:
            self.con.execute("ROLLBACK")
            raise

    def previous_reports(self, before, limit: int = 10) -> pd.DataFrame:
        return self.con.execute(
            "SELECT data_date, close, composite, conclusion, confidence, phase, state FROM daily_reports "
            "WHERE data_date < ? ORDER BY data_date DESC LIMIT ?", [before, limit]).df()

    def last_ohlcv_ts(self, source: str, symbol: str, interval: str) -> datetime | None:
        return self._scalar("SELECT max(ts) FROM ohlcv WHERE source=? AND symbol=? AND interval=?", [source, symbol, interval])

    def last_series_ts(self, source: str, metric: str | None = None, interval: str | None = None) -> datetime | None:
        sql = "SELECT max(ts) FROM series WHERE source=?"
        params: list = [source]
        if metric is not None:
            sql += " AND metric=?"
            params.append(metric)
        if interval is not None:
            sql += " AND interval=?"
            params.append(interval)
        return self._scalar(sql, params)

    def last_series_ts_like(self, source: str, metric_prefix: str) -> datetime | None:
        return self._scalar("SELECT max(ts) FROM series WHERE source=? AND (metric=? OR metric LIKE ?)", [source, metric_prefix, metric_prefix + ".%"])

    def last_success(self, source: str, key: str) -> datetime | None:
        return self._scalar("SELECT last_success_at FROM fetch_state WHERE source=? AND key=?", [source, key])

    def urpd_days(self, source: str) -> set:
        return {r[0] for r in self._all("SELECT DISTINCT day FROM urpd WHERE source=?", [source])}

    def status(self) -> pd.DataFrame:
        return self.con.execute(
            """
            SELECT 'ohlcv' AS tbl, source, symbol || ' ' || interval AS item,
                   count(*) AS rows, min(ts) AS first, max(ts) AS last
            FROM ohlcv GROUP BY ALL
            UNION ALL
            SELECT 'series', source, metric || ' ' || interval,
                   count(*), min(ts), max(ts)
            FROM series GROUP BY ALL
            UNION ALL
            SELECT 'urpd', source, 'days', count(DISTINCT day), min(day)::TIMESTAMP, max(day)::TIMESTAMP
            FROM urpd GROUP BY ALL
            ORDER BY 1, 2, 3
            """
        ).df()

    def recent_runs(self, limit: int = 30) -> pd.DataFrame:
        return self.con.execute(
            "SELECT * FROM collect_log ORDER BY run_at DESC LIMIT ?", [limit]
        ).df()
