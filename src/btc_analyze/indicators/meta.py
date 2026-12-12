"""Display names, categories and number formats of the indicators."""

from __future__ import annotations

CATEGORIES = ["周期估值", "持有者与链上", "均线趋势", "技术指标", "衍生品", "资金情绪", "宏观"]

# name -> (category, 中文名, 格式)；格式：price 美元价格、pct 百分数(值已是 %)、ratio 小数、
# frac 0~1 显示为 %、int 整数、big 大数、flag 0/1
META: dict[str, tuple[str, str, str]] = {
    # 周期估值（LookNode 的 11 个指标在这里）
    "ahr999": ("周期估值", "AHR999 指数", "ratio"),
    "ahr999_dca_cost": ("周期估值", "AHR999 200 日定投成本", "price"),
    "ahr999_growth_value": ("周期估值", "AHR999 指数增长估值", "price"),
    "realized_price": ("周期估值", "已实现价格", "price"),
    "price_vs_realized": ("周期估值", "价格 / 已实现价格", "ratio"),
    "mvrv": ("周期估值", "MVRV", "ratio"),
    "mvrv_z": ("周期估值", "MVRV Z-Score", "ratio"),
    "nupl": ("周期估值", "NUPL", "ratio"),
    "cvdd": ("周期估值", "CVDD", "price"),
    "price_vs_cvdd": ("周期估值", "价格 / CVDD", "ratio"),
    "transfer_price": ("周期估值", "Transferred Price", "price"),
    "balanced_price": ("周期估值", "Balanced 价格", "price"),
    "price_vs_balanced": ("周期估值", "价格 / Balanced 价格", "ratio"),
    "two_year_ma_ratio": ("周期估值", "2 年 MA 乘数（价格 / 730 日均线）", "ratio"),
    "ma_730d": ("周期估值", "730 日均线", "price"),
    "ma_730d_x5": ("周期估值", "730 日均线 × 5", "price"),
    "supply_in_profit_pct": ("周期估值", "盈利供应占比", "pct"),
    "chip_density_5pct": ("周期估值", "筹码集中度 ±5%", "pct"),
    "chip_density_10pct": ("周期估值", "筹码集中度 ±10%", "pct"),
    "mayer_multiple": ("周期估值", "梅耶倍数", "ratio"),
    "pi_cycle_ratio": ("周期估值", "Pi Cycle（111DMA / 2×350DMA）", "ratio"),
    "puell_multiple": ("周期估值", "普埃尔倍数", "ratio"),
    "reserve_risk": ("周期估值", "Reserve Risk", "sci"),
    "halving_cycle": ("周期估值", "所在减半周期", "int"),
    "days_since_halving": ("周期估值", "距上次减半天数", "int"),
    "months_since_halving": ("周期估值", "减半后第几个月", "int"),
    "ath": ("周期估值", "历史最高价", "price"),
    "drawdown_from_ath": ("周期估值", "距历史高点回撤", "frac"),
    "days_since_ath": ("周期估值", "距历史高点天数", "int"),
    # 持有者与链上
    "sth_realized_price": ("持有者与链上", "短期持有者成本（STH 已实现价格）", "price"),
    "lth_realized_price": ("持有者与链上", "长期持有者成本（LTH 已实现价格）", "price"),
    "price_vs_sth_rp": ("持有者与链上", "价格 / STH 成本", "ratio"),
    "sopr": ("持有者与链上", "SOPR", "ratio"),
    "sth_sopr": ("持有者与链上", "STH-SOPR", "ratio"),
    "lth_sopr": ("持有者与链上", "LTH-SOPR", "ratio"),
    "lth_supply": ("持有者与链上", "长期持有者供应量（BTC）", "big"),
    "lth_supply_30d_change": ("持有者与链上", "长期持有者供应 30 日变化（BTC）", "big"),
    "exchange_balance_btc": ("持有者与链上", "交易所余额（BTC）", "big"),
    "exchange_balance_30d_change_pct": ("持有者与链上", "交易所余额 30 日变化", "pct"),
    "exchange_netflow_btc": ("持有者与链上", "交易所净流入（BTC/日）", "big"),
    "exchange_netflow_30d_btc": ("持有者与链上", "交易所 30 日净流入（BTC）", "big"),
    "active_addresses_30d": ("持有者与链上", "活跃地址数（30 日均）", "big"),
    "hash_ribbon_spread": ("持有者与链上", "Hash Ribbons（30/60 日算力均线差）", "frac"),
    "hash_ribbon_capitulation": ("持有者与链上", "矿工投降中", "flag"),
    "hash_ribbon_buy": ("持有者与链上", "Hash Ribbons 买入信号（当日）", "flag"),
    # 均线趋势
    "price": ("均线趋势", "收盘价（Coin Metrics）", "price"),
    "ma_50d": ("均线趋势", "50 日均线", "price"),
    "ma_111d": ("均线趋势", "111 日均线", "price"),
    "ma_200d": ("均线趋势", "200 日均线", "price"),
    "ma_350d": ("均线趋势", "350 日均线", "price"),
    "sma_20w": ("均线趋势", "20 周均线", "price"),
    "ema_21w": ("均线趋势", "21 周 EMA", "price"),
    "bull_band_position": ("均线趋势", "相对牛市支撑带（1 上方 / 0 带内 / -1 下方）", "int"),
    "wma_200": ("均线趋势", "200 周均线", "price"),
    "price_vs_wma_200": ("均线趋势", "价格 / 200 周均线", "ratio"),
    # 技术指标
    "rsi_14d": ("技术指标", "RSI(14) 日线", "ratio"),
    "macd": ("技术指标", "MACD 日线", "big"),
    "macd_signal": ("技术指标", "MACD 信号线", "big"),
    "macd_hist": ("技术指标", "MACD 柱", "big"),
    "bb_width_20d": ("技术指标", "布林带宽度(20,2)", "frac"),
    "atr_14d": ("技术指标", "ATR(14) 日线", "price"),
    "atr_14d_pct": ("技术指标", "ATR / 价格", "frac"),
    # 衍生品
    "funding_rate_8h_avg": ("衍生品", "资金费率（当日 8h 均值）", "frac4"),
    "funding_rate_7d_avg": ("衍生品", "资金费率（7 日均值，8h）", "frac4"),
    "funding_rate_annualized_7d": ("衍生品", "资金费率年化（7 日）", "frac"),
    "premium_index": ("衍生品", "永续溢价指数", "frac4"),
    "oi_btc": ("衍生品", "Binance 持仓量（BTC）", "big"),
    "oi_usd": ("衍生品", "Binance 持仓量（USD）", "big"),
    "oi_7d_change_pct": ("衍生品", "持仓量 7 日变化", "pct"),
    "oi_to_mcap": ("衍生品", "Binance 持仓 / 市值", "frac"),
    "basis_quarter_annualized": ("衍生品", "季度合约年化基差", "frac"),
    "global_ls_account_ratio": ("衍生品", "全市场多空人数比", "ratio"),
    "top_ls_position_ratio": ("衍生品", "大户多空持仓比", "ratio"),
    "taker_buy_sell_ratio": ("衍生品", "主动买卖比", "ratio"),
    "dvol": ("衍生品", "DVOL 隐含波动率", "ratio"),
    # 资金情绪
    "coinbase_premium_pct": ("资金情绪", "Coinbase 溢价", "pct"),
    "coinbase_premium_7d_avg": ("资金情绪", "Coinbase 溢价（7 日均）", "pct"),
    "fear_greed": ("资金情绪", "恐惧贪婪指数", "int"),
    "fear_greed_7d_avg": ("资金情绪", "恐惧贪婪指数（7 日均）", "ratio"),
    "stablecoin_total_usd": ("资金情绪", "稳定币总流通量（USD）", "big"),
    "stablecoin_30d_change_pct": ("资金情绪", "稳定币 30 日变化", "pct"),
    "etf_flow_btc": ("资金情绪", "现货 ETF 当日净流入（BTC）", "big"),
    "etf_btc_total": ("资金情绪", "现货 ETF 总持仓（BTC）", "big"),
    "etf_flow_30d_btc": ("资金情绪", "现货 ETF 30 日净流入（BTC）", "big"),
    "etf_flow_30d_pct": ("资金情绪", "现货 ETF 30 日净流入 / 持仓", "pct"),
    # 宏观
    "dxy": ("宏观", "广义美元指数", "ratio"),
    "dxy_30d_change_pct": ("宏观", "美元指数 30 日变化", "pct"),
    "us10y": ("宏观", "美债 10 年收益率（%）", "ratio"),
    "us10y_30d_change_bp": ("宏观", "美债 10 年 30 日变化（bp）", "ratio"),
    "real_yield_10y": ("宏观", "10 年实际利率（%）", "ratio"),
    "fed_funds_rate": ("宏观", "联邦基金利率（%）", "ratio"),
    "nasdaq100": ("宏观", "纳斯达克 100", "big"),
    "nasdaq100_30d_change_pct": ("宏观", "纳指 30 日变化", "pct"),
    "fed_balance_sheet": ("宏观", "美联储总资产（百万美元）", "big"),
    "fed_balance_sheet_90d_change_pct": ("宏观", "美联储资产 90 日变化", "pct"),
    "m2": ("宏观", "美国 M2（十亿美元）", "big"),
    "m2_yoy_pct": ("宏观", "M2 同比", "pct"),
}


def fmt(name: str, value: float) -> str:
    if value is None or value != value:  # NaN
        return "—"
    kind = META.get(name, ("", "", "ratio"))[2]
    if kind == "price":
        return f"${value:,.0f}"
    if kind == "pct":
        return f"{value:.2f}%"
    if kind == "frac":
        return f"{value * 100:.2f}%"
    if kind == "frac4":
        return f"{value * 100:.4f}%"
    if kind == "int":
        return f"{value:.0f}"
    if kind == "flag":
        return "是" if value >= 0.5 else "否"
    if kind == "big":
        if abs(value) >= 1e9:
            return f"{value / 1e9:,.2f}B"
        if abs(value) >= 1e6:
            return f"{value / 1e6:,.2f}M"
        return f"{value:,.0f}"
    if kind == "sci":
        return f"{value:.2e}"
    return f"{value:.3f}"
