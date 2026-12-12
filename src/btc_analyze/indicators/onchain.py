"""On-chain valuation and cycle indicators (the LookNode set and friends)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from btc_analyze.indicators.price import sma

GENESIS = pd.Timestamp("2009-01-03")
HALVINGS = [
    pd.Timestamp("2012-11-28"),
    pd.Timestamp("2016-07-09"),
    pd.Timestamp("2020-05-11"),
    pd.Timestamp("2024-04-20"),
]


def ahr999(price: pd.Series) -> pd.DataFrame:
    """九神的 AHR999：(价格 / 200 日定投成本) × (价格 / 指数增长估值)。
    定投成本用 200 日几何均价；估值 = 10^(5.84 × log10(币龄天数) − 17.01)。"""
    age_days = (price.index - GENESIS).days.to_numpy(dtype="float64")
    growth = pd.Series(10 ** (5.84 * np.log10(age_days) - 17.01), index=price.index)
    dca_cost = np.exp(np.log(price).rolling(200, min_periods=200).mean())
    return pd.DataFrame(
        {
            "ahr999": (price / dca_cost) * (price / growth),
            "ahr999_dca_cost": dca_cost,
            "ahr999_growth_value": growth,
        }
    )


def halving_position(index: pd.DatetimeIndex) -> pd.DataFrame:
    last_halving = pd.Series(pd.NaT, index=index, dtype="datetime64[ns]")
    for h in HALVINGS:
        last_halving[index >= h] = h
    days = (index - pd.DatetimeIndex(last_halving)).days
    return pd.DataFrame(
        {
            "halving_cycle": last_halving.dt.year.astype("float64"),
            "days_since_halving": pd.Series(days, index=index, dtype="float64"),
            "months_since_halving": np.floor(pd.Series(days, index=index, dtype="float64") / 30.44),
        },
        index=index,
    )


def chip_density(urpd: pd.DataFrame, price: pd.Series, supply: pd.Series, band: float) -> pd.Series:
    """筹码集中度：最后移动价格落在当前价格 ±band 内的 BTC / 流通量（%）。
    URPD 按固定价格区间分桶，与目标区间部分重叠的桶按重叠比例分摊，因此是近似值。"""
    if urpd.empty:
        return pd.Series(dtype="float64")
    values = {}
    for day, g in urpd.groupby("day"):
        ts = pd.Timestamp(day)
        if ts not in price.index or pd.isna(price.get(ts)) or pd.isna(supply.get(ts)):
            continue
        p = price[ts]
        lo, hi = p * (1 - band), p * (1 + band)
        upper = g["price_upper"].fillna(g["price_lower"])
        width = (upper - g["price_lower"]).replace(0, np.nan)
        overlap = (np.minimum(upper, hi) - np.maximum(g["price_lower"], lo)).clip(lower=0)
        btc = (g["btc_supply"] * (overlap / width)).fillna(0).sum()
        values[ts] = btc / supply[ts] * 100
    return pd.Series(values, dtype="float64").sort_index()


def hash_ribbons(hashrate: pd.Series, price: pd.Series, min_capitulation_days: int = 10) -> pd.DataFrame:
    """Hash Ribbons（Charles Edwards）：算力 30 日均线跌破 60 日均线 = 矿工投降；
    之后 30 日线重新上穿 60 日线、且价格 10 日均线 > 20 日均线时，记为买入信号。
    日度算力是估算值、噪音大，投降需持续 min_capitulation_days 天以上才算数。"""
    ma30, ma60 = sma(hashrate, 30), sma(hashrate, 60)
    px_up = (sma(price, 10) > sma(price, 20)).reindex(hashrate.index, fill_value=False)
    capitulation = ma30 < ma60
    buy = pd.Series(0.0, index=hashrate.index)
    armed = False  # 投降后进入恢复阶段、等待价格动能确认
    streak = 0     # 当前连续投降天数
    for i in range(len(hashrate)):
        if pd.isna(ma60.iloc[i]):
            continue
        cap = bool(capitulation.iloc[i])
        if not cap and streak >= min_capitulation_days:
            armed = True
        streak = streak + 1 if cap else 0
        if cap:
            armed = False
        if armed and bool(px_up.iloc[i]):
            buy.iloc[i] = 1.0
            armed = False
    buy[ma60.isna()] = np.nan
    return pd.DataFrame(
        {
            "hash_ribbon_spread": ma30 / ma60 - 1,
            "hash_ribbon_capitulation": capitulation.astype("float64").where(ma60.notna()),
            "hash_ribbon_buy": buy,
        }
    )


def compute(base: pd.DataFrame, urpd: pd.DataFrame) -> pd.DataFrame:
    """base 需要的列：price, mcap, mvrv, supply, issuance_usd, hashrate, flow_in, flow_out,
    exchange_balance, active_addresses，以及 bitcoin-data.com 的 bg_* 列。"""
    price = base["price"]
    out = pd.DataFrame(index=base.index)

    # ---- 已实现价格 / MVRV 家族 ----
    realized_cap = base["mcap"] / base["mvrv"]
    out["realized_price"] = realized_cap / base["supply"]
    out["mvrv"] = base["mvrv"]
    # Z-Score 分母用截至当日的市值标准差，避免使用未来数据（最新值与全历史口径一致）
    out["mvrv_z"] = (base["mcap"] - realized_cap) / base["mcap"].expanding(min_periods=365).std()
    out["nupl"] = 1 - 1 / base["mvrv"]
    out["price_vs_realized"] = price / out["realized_price"]

    # ---- 底部价格模型 ----
    out = out.join(ahr999(price))
    # bitcoin-data.com 的 "cvdd" 字段实为 Σ(币天销毁×价格)/(天数×流通量)，即 Puell 的 Transferred Price；
    # 换算回 Willy Woo 的 CVDD（分母 600 万）后与 Glassnode / CoinGlass 公布值相差 < 1%。
    # 它的 "transfer-price" 口径不明，不使用。
    out["transfer_price"] = base["bg_cvdd"]
    out["cvdd"] = base["bg_cvdd"] * base["supply"] / 6_000_000
    # David Puell 原始定义：Balanced Price = 已实现价格 − Transferred Price
    out["balanced_price"] = out["realized_price"] - out["transfer_price"]
    out["price_vs_cvdd"] = price / out["cvdd"]
    out["price_vs_balanced"] = price / out["balanced_price"]

    # ---- 持有者成本与盈亏 ----
    out["sth_realized_price"] = base.get("bg_sth_realized_price")
    out["lth_realized_price"] = base.get("bg_lth_realized_price")
    out["price_vs_sth_rp"] = price / out["sth_realized_price"]
    out["supply_in_profit_pct"] = base.get("bg_supply_in_profit_pct")
    out["sopr"] = base.get("bg_sopr")
    out["sth_sopr"] = base.get("bg_sth_sopr")
    out["lth_sopr"] = base.get("bg_lth_sopr")
    out["reserve_risk"] = base.get("bg_reserve_risk")
    out["lth_supply"] = base.get("bg_lth_supply")
    out["lth_supply_30d_change"] = out["lth_supply"].diff(30)

    # ---- 矿工 ----
    out["puell_multiple"] = base["issuance_usd"] / base["issuance_usd"].rolling(365, min_periods=365).mean()
    out = out.join(hash_ribbons(base["hashrate"].dropna(), price).reindex(base.index))

    # ---- 交易所与活跃度 ----
    netflow = base["flow_in"] - base["flow_out"]
    out["exchange_netflow_btc"] = netflow
    out["exchange_netflow_30d_btc"] = netflow.rolling(30, min_periods=30).sum()
    out["exchange_balance_btc"] = base["exchange_balance"]
    out["exchange_balance_30d_change_pct"] = base["exchange_balance"].pct_change(30, fill_method=None) * 100
    out["active_addresses_30d"] = sma(base["active_addresses"], 30)

    # ---- 筹码集中度（URPD 只从开始采集那天起才有） ----
    for band, name in ((0.05, "chip_density_5pct"), (0.10, "chip_density_10pct")):
        s = chip_density(urpd, price, base["supply"], band)
        out[name] = s.reindex(base.index)

    out = out.join(halving_position(base.index))
    return out
