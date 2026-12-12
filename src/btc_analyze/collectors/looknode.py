"""Import CSV files exported by hand from LookNode chart pages.

Put exports in data/manual/looknode/. The file name (without .csv) becomes the metric
prefix, so name files after the chart slug, e.g. chipPriceDis5Per.csv, halvingMVRV2.csv.
Every numeric column becomes a series "<file stem>.<column>". Re-importing is idempotent.
"""

from __future__ import annotations

import logging
import re

import pandas as pd

from btc_analyze import config
from btc_analyze.collectors.base import Collector, CollectorError
from btc_analyze.storage import Store

log = logging.getLogger(__name__)

DATE_HINTS = re.compile(r"(date|time|day|日期|时间|ts)", re.IGNORECASE)


def _parse_dates(col: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(col, errors="coerce")
    if numeric.notna().all():
        unit = "ms" if numeric.abs().max() > 1e11 else "s"
        return pd.to_datetime(numeric, unit=unit)
    parsed = pd.to_datetime(col, errors="coerce", utc=True)
    return parsed.dt.tz_localize(None)


def _date_column(df: pd.DataFrame) -> str:
    candidates = [c for c in df.columns if DATE_HINTS.search(str(c))] + list(df.columns)
    for c in candidates:
        parsed = _parse_dates(df[c])
        if parsed.notna().mean() > 0.9:
            return c
    raise CollectorError("找不到日期列")


def _clean_name(name: str) -> str:
    return re.sub(r"\s+", "_", str(name).strip())


class LookNodeCsv(Collector):
    name = "looknode"
    description = "导入手动从 LookNode 导出的 CSV（data/manual/looknode/*.csv）"

    def run(self, store: Store) -> int:
        files = sorted(config.LOOKNODE_DIR.glob("*.csv"))
        if not files:
            log.info("looknode: %s 下没有 CSV，跳过", config.LOOKNODE_DIR)
            return 0
        total = 0
        problems = []
        for path in files:
            try:
                df = pd.read_csv(path, encoding="utf-8-sig")
                date_col = _date_column(df)
                ts = _parse_dates(df[date_col])
                frames = []
                for col in df.columns:
                    if col == date_col:
                        continue
                    values = pd.to_numeric(df[col].astype(str).str.replace(",", ""), errors="coerce")
                    if values.notna().sum() == 0:
                        continue
                    frames.append(
                        pd.DataFrame(
                            {
                                "source": "looknode",
                                "metric": f"{path.stem}.{_clean_name(col)}",
                                "interval": "1d",
                                "ts": ts.dt.normalize(),
                                "value": values,
                            }
                        )
                    )
                n = store.upsert_series(pd.concat(frames).dropna(subset=["ts"])) if frames else 0
                log.info("looknode %s: %d rows, date column %r", path.name, n, date_col)
                total += n
            except Exception as exc:  # 单个文件格式异常不影响其他文件
                problems.append(f"{path.name}: {exc}")
                log.warning("looknode %s skipped: %s", path.name, exc)
        if problems:
            self.note = "; ".join(problems)
        return total
