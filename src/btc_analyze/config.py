"""Paths and collection settings."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("BTC_DATA_DIR", PROJECT_ROOT / "data"))
DB_PATH = DATA_DIR / "btc.duckdb"
# 可能被数据商回补修订的原始响应，按采集日期归档，回测时以当日快照为准
RAW_DIR = DATA_DIR / "raw"
# 日报 Markdown 的输出目录，可用 BTC_REPORTS_DIR 单独指定（数据库等仍在 DATA_DIR）
REPORTS_DIR = Path(os.environ.get("BTC_REPORTS_DIR") or DATA_DIR / "reports").expanduser()
LOOKNODE_DIR = DATA_DIR / "manual" / "looknode"

USER_AGENT = "btc-analyze/0.1"
HTTP_TIMEOUT = 30

# ---- 行情 ----
BINANCE_SPOT_SYMBOL = "BTCUSDT"
BINANCE_SPOT_START = date(2017, 8, 17)
BINANCE_SPOT_INTERVALS = ["1w", "1d", "4h", "1h"]

BINANCE_UM_SYMBOL = "BTCUSDT"
BINANCE_UM_START = date(2019, 9, 10)

COINBASE_PRODUCT = "BTC-USD"
COINBASE_1D_START = date(2015, 7, 20)
COINBASE_1H_START = date(2024, 1, 1)

# ---- 链上 ----
COINMETRICS_START = date(2009, 1, 3)
# 社区版（免费）可用的日级指标；已实现市值 = 市值 / MVRV
COINMETRICS_METRICS = [
    "PriceUSD",
    "CapMrktCurUSD",
    "CapMVRVCur",
    "SplyCur",
    "HashRate",
    "AdrActCnt",
    "TxCnt",
    "FlowInExNtv",
    "FlowOutExNtv",
    "SplyExNtv",
    "IssTotNtv",
    "IssTotUSD",
]
# 链上数据会被回补修订，增量采集时回看的天数
COINMETRICS_REVISION_DAYS = 30

# bitcoin-data.com（BGeometrics）免费版：每小时 10 次、每天 15 次、最近 4 年历史；
# 部分指标（SOPR 等）最近 7 天需订阅。
# 接口 -> 两次成功采集的最小间隔（小时）。控制平均每天约 9 次请求，一次运行就能在每小时 10 次的限制内做完。
BGEOMETRICS_ENDPOINTS = {
    "realized-price": 20,
    "sth-realized-price": 20,
    "lth-realized-price": 20,
    "supply-in-profit-pct": 20,
    "cvdd": 20,
    # transfer-price 口径不明不再采集；Transferred Price 用 cvdd 字段（见 indicators/onchain.py）
    "sopr": 68,          # 最近 7 天需订阅，多刷也拿不到新数据
    "sth-sopr": 68,
    "lth-sopr": 68,
    "reserve-risk": 44,
    "long-term-hodler-supply-btc": 44,
    # 美国现货 ETF：每日净流入（BTC）与总持仓（BTC），2024-01 起
    "etf-flow-btc": 20,
    "etf-btc-total": 20,
}
BGEOMETRICS_URPD_REFRESH_HOURS = 20
BGEOMETRICS_HISTORY_DAYS = 4 * 365 - 2
BGEOMETRICS_REVISION_DAYS = 10
# 每天的免费额度留几次给手动排查
BGEOMETRICS_DAILY_RESERVE = 2

# ---- 衍生品 / 情绪 / 宏观 ----
DERIBIT_DVOL_START = date(2021, 3, 24)

# FRED 序列：id -> 频率
FRED_SERIES = {
    "DGS10": "1d",       # 美债 10 年收益率
    "DFII10": "1d",      # 10 年期实际利率（TIPS）
    "DTWEXBGS": "1d",    # 广义美元指数
    "DFF": "1d",         # 联邦基金有效利率
    "NASDAQ100": "1d",   # 纳斯达克 100
    "SP500": "1d",       # 标普 500
    "WALCL": "1w",       # 美联储总资产
    "M2SL": "1mo",       # 美国 M2
}
# FRED 按"观测日期"记值，公布要晚一些。计算指标时把每个值挪到"可以用的日期"（观测日期 + 天数），
# 回测和实盘看到的就是同样的信息。取偏保守的值：
# - 日度序列：当天的值次日才在 FRED 上更新；
# - DTWEXBGS：美联储 H.10 每周一发布上一周的数据，周一的值最晚 7 天后可得，遇节假日顺延 1 天；
# - WALCL：周三的值周四发布；
# - M2SL：H.6 约在次月第 4 个星期二发布，月初观测日之后 54～59 天，取 60。
FRED_RELEASE_LAG_DAYS = {"DGS10": 1, "DFII10": 1, "DTWEXBGS": 8, "DFF": 1, "NASDAQ100": 1, "SP500": 1,
                         "WALCL": 1, "M2SL": 60}

DEFILLAMA_STABLECOINS = {
    "stablecoin_total_usd": None,
    "usdt_usd": 1,
    "usdc_usd": 2,
}
