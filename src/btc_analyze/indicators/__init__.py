"""Compute all indicators from the stored data."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from btc_analyze.indicators import halving, market, onchain, price
from btc_analyze.indicators.loader import Loader
from btc_analyze.storage import Store

# bitcoin-data.com 接口 -> base 中的列名
BG_COLUMNS = {
    "cvdd": "bg_cvdd",
    "sth-realized-price": "bg_sth_realized_price",
    "lth-realized-price": "bg_lth_realized_price",
    "supply-in-profit-pct": "bg_supply_in_profit_pct",
    "sopr": "bg_sopr",
    "sth-sopr": "bg_sth_sopr",
    "lth-sopr": "bg_lth_sopr",
    "reserve-risk": "bg_reserve_risk",
    "long-term-hodler-supply-btc": "bg_lth_supply",
}


@dataclass
class Result:
    daily: pd.DataFrame          # 日期 × 指标
    overlay: pd.DataFrame        # MVRV 减半叠加长表


def compute_all(store: Store) -> Result:
    ld = Loader(store)
    cm = lambda m: ld.daily("coinmetrics", m)  # noqa: E731

    px = cm("PriceUSD").dropna()
    index = pd.date_range(px.index.min(), px.index.max(), freq="D")
    base = pd.DataFrame(index=index)
    base["price"] = px
    for col, metric in {
        "mcap": "CapMrktCurUSD",
        "mvrv": "CapMVRVCur",
        "supply": "SplyCur",
        "issuance_usd": "IssTotUSD",
        "hashrate": "HashRate",
        "flow_in": "FlowInExNtv",
        "flow_out": "FlowOutExNtv",
        "exchange_balance": "SplyExNtv",
        "active_addresses": "AdrActCnt",
    }.items():
        base[col] = cm(metric)
    for endpoint, col in BG_COLUMNS.items():
        base[col] = ld.daily("bgeometrics", endpoint)

    binance_1d = ld.ohlcv("binance", "BTCUSDT", "1d")
    coinbase_1d = ld.ohlcv("coinbase", "BTC-USD", "1d")
    dvol = ld.ohlcv("deribit", "BTC-DVOL", "1d")

    p = price.compute(base["price"], binance_1d[["high", "low", "close"]] if not binance_1d.empty else binance_1d)
    o = onchain.compute(base, ld.urpd())
    o = o.drop(columns=[c for c in o.columns if c in p.columns])

    um = "binance_um"
    funding = ld.raw(um, "funding_rate", "8h")
    m_inputs = {
        # 00:00 结算的资金费率属于前一天的最后一个 8h 区间
        "funding_daily_mean": funding.groupby((funding.index - pd.Timedelta(hours=8)).normalize()).mean() if not funding.empty else funding,
        "premium_index": ld.daily(um, "premium_index"),
        "oi_usd": ld.daily(um, "oi_usd", snapshot=True),
        "oi_btc": ld.daily(um, "oi_btc", snapshot=True),
        "basis_quarter_annualized": ld.daily(um, "quarter_annualized_basis_rate", snapshot=True),
        "global_ls_account_ratio": ld.daily(um, "global_ls_account_ratio", snapshot=True),
        "top_ls_position_ratio": ld.daily(um, "top_ls_position_ratio", snapshot=True),
        "taker_buy_sell_ratio": ld.daily(um, "taker_buy_sell_ratio"),
        "dvol": dvol["close"] if not dvol.empty else pd.Series(dtype="float64"),
        "coinbase_close": coinbase_1d["close"] if not coinbase_1d.empty else pd.Series(dtype="float64"),
        "binance_close": binance_1d["close"] if not binance_1d.empty else pd.Series(dtype="float64"),
        "fear_greed": ld.daily("alternative_me", "fear_greed"),
        "stablecoin_total_usd": ld.daily("defillama", "stablecoin_total_usd"),
        # 美国现货 ETF：按美股交易日，D 日的流向在 D 日美股收盘（UTC 21:00 前后）后公布，早于 D 日 UTC 收盘
        "etf_flow_btc": ld.daily("bgeometrics", "etf-flow-btc"),
        "etf_btc_total": ld.daily("bgeometrics", "etf-btc-total"),
        "mcap": base["mcap"],
    }
    for sid in ("DTWEXBGS", "DGS10", "DFII10", "NASDAQ100", "WALCL", "M2SL", "DFF"):
        m_inputs[sid] = ld.raw("fred", sid, {"WALCL": "1w", "M2SL": "1mo"}.get(sid, "1d"))
    m = market.compute(index, m_inputs)

    daily = pd.concat([p, o, m], axis=1)
    return Result(daily=daily, overlay=halving.overlay(daily["mvrv"]))
