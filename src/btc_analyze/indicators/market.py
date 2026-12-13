"""Derivatives, flows/sentiment and macro indicators."""

from __future__ import annotations

import pandas as pd

from btc_analyze import config


def compute(index: pd.DatetimeIndex, d: dict[str, pd.Series]) -> pd.DataFrame:
    """d: daily input series keyed by name (missing keys are fine)."""
    out = pd.DataFrame(index=index)

    def get(name: str) -> pd.Series:
        s = d.get(name)
        return s.reindex(index) if s is not None and not s.empty else pd.Series(float("nan"), index=index)

    # ---- 衍生品 ----
    funding = get("funding_daily_mean")  # 当日各次 8h 费率的均值
    out["funding_rate_8h_avg"] = funding
    out["funding_rate_7d_avg"] = funding.rolling(7, min_periods=5).mean()
    out["funding_rate_annualized_7d"] = out["funding_rate_7d_avg"] * 3 * 365
    out["premium_index"] = get("premium_index")
    out["oi_usd"] = get("oi_usd")
    out["oi_btc"] = get("oi_btc")
    out["oi_7d_change_pct"] = out["oi_btc"].pct_change(7, fill_method=None) * 100
    out["oi_to_mcap"] = out["oi_usd"] / get("mcap")
    out["basis_quarter_annualized"] = get("basis_quarter_annualized")
    out["global_ls_account_ratio"] = get("global_ls_account_ratio")
    out["top_ls_position_ratio"] = get("top_ls_position_ratio")
    out["taker_buy_sell_ratio"] = get("taker_buy_sell_ratio")
    out["dvol"] = get("dvol")

    # ---- 资金与情绪 ----
    cb, bn = get("coinbase_close"), get("binance_close")
    out["coinbase_premium_pct"] = (cb / bn - 1) * 100  # 对比的是 USD 与 USDT 报价，含 USDT 自身溢价
    out["coinbase_premium_7d_avg"] = out["coinbase_premium_pct"].rolling(7, min_periods=5).mean()
    out["fear_greed"] = get("fear_greed")
    out["fear_greed_7d_avg"] = out["fear_greed"].rolling(7, min_periods=5).mean()
    stable = get("stablecoin_total_usd")
    out["stablecoin_total_usd"] = stable
    out["stablecoin_30d_change_pct"] = stable.pct_change(30, fill_method=None) * 100
    # 现货 ETF：非交易日没有流向（记 0），最后一个数据日之后保持缺值，交给统一的滞后填充处理
    flow, total = get("etf_flow_btc"), get("etf_btc_total")
    known = flow.dropna()
    if not known.empty:
        span = (flow.index >= known.index[0]) & (flow.index <= known.index[-1])
        flow = flow.where(~span, flow.fillna(0))
    out["etf_flow_btc"] = flow
    out["etf_btc_total"] = total
    out["etf_flow_30d_btc"] = flow.rolling(30, min_periods=30).sum()
    out["etf_flow_30d_pct"] = out["etf_flow_30d_btc"] / total.ffill(limit=5) * 100

    # ---- 宏观（挪到公布后才可用的日期，非交易日向前填充） ----
    def macro(name: str) -> pd.Series:
        s = d.get(name)
        if s is None or s.empty:
            return pd.Series(float("nan"), index=index)
        s = s.copy()
        s.index = s.index + pd.Timedelta(days=config.FRED_RELEASE_LAG_DAYS.get(name, 1))
        return s.reindex(s.index.union(index)).ffill().reindex(index)

    dxy, us10y, real10y = macro("DTWEXBGS"), macro("DGS10"), macro("DFII10")
    ndx, walcl, m2 = macro("NASDAQ100"), macro("WALCL"), macro("M2SL")
    out["dxy"] = dxy
    out["dxy_30d_change_pct"] = dxy.pct_change(30, fill_method=None) * 100
    out["us10y"] = us10y
    out["us10y_30d_change_bp"] = us10y.diff(30) * 100
    out["real_yield_10y"] = real10y
    out["nasdaq100"] = ndx
    out["nasdaq100_30d_change_pct"] = ndx.pct_change(30, fill_method=None) * 100
    out["fed_balance_sheet"] = walcl
    out["fed_balance_sheet_90d_change_pct"] = walcl.pct_change(90, fill_method=None) * 100
    out["m2"] = m2
    out["m2_yoy_pct"] = m2.pct_change(365, fill_method=None) * 100
    out["fed_funds_rate"] = macro("DFF")
    return out
