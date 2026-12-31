"""打分子项：每项映射到 -2 ～ +2（正 = 偏多 / 低估，负 = 偏空 / 高估），缺数据为 NaN。

两类输入：
- 指标（indicators 表，按日期的宽表）：向量化计算，得到每天的分数，可直接用于历史检验；
- 结构（缠论 / 道氏 / 背驰 / 买卖点 / 波浪）：由每个日期的结构状态逐日给分（features_from_structure）。

参数原则（框架文档 6.5）：周期样本只有 3～4 轮，阈值宁粗勿精；能用文献 / 社区公认阈值的不用拟合值。
估值类按文档 4.1 用截至当天的历史分位数，窗口为最近 4 年（约一轮减半周期，P5 检验比全历史扩展窗口更好：
全历史分位会被 2010～2013 年的超高增长拉高标准，在 2016～2017 年牛市里一直显示"偏贵"），不会用到未来数据。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from btc_analyze.indicators.onchain import HALVINGS


@dataclass(frozen=True)
class Component:
    key: str
    layer: str          # C / T / S / F
    label: str
    weight: float
    source: str         # 原始值取自哪个指标或结构字段（报告里显示）
    rule: str           # 打分规则说明


@dataclass(frozen=True)
class Zones:
    """按区间打分的子项：阈值、各区间分数和名称只在这里定义一次，打分、报告、网页都从这里读。

    区间 i 为 [edges[i-1], edges[i])（与 _bins 一致）；scale 先乘到原始值上再比较；
    disp / unit 只用于把阈值写成文字；ranges 可覆盖自动生成的区间文字。
    """
    edges: tuple[float, ...]
    scores: tuple[float, ...]
    names: tuple[str, ...]
    unit: str = ""
    scale: float = 1.0
    disp: float = 1.0
    ranges: tuple[str, ...] | None = None
    note: str = ""

    def range_texts(self) -> tuple[str, ...]:
        if self.ranges:
            return self.ranges
        e = [f"{x * self.disp:g}{self.unit}" for x in self.edges]
        return (f"<{e[0]}", *[f"{a}～{b}" for a, b in zip(e, e[1:])], f"≥{e[-1]}")

    def index(self, value: float) -> int:
        return int(np.searchsorted(np.asarray(self.edges), value * self.scale, side="right"))

    def score(self, x: pd.Series) -> pd.Series:
        return _bins(x * self.scale if self.scale != 1 else x, list(self.edges), list(self.scores))

    def rule(self) -> str:
        txt = "，".join(f"{r} {s:+g}（{n}）".replace(" +0（", " 0（") for r, s, n in zip(self.range_texts(), self.scores, self.names))
        return txt + (f"（{self.note}）" if self.note else "")


def _bins(x: pd.Series, edges: list[float], scores: list[float]) -> pd.Series:
    """按区间映射：edges 升序，len(scores) == len(edges) + 1。"""
    out = pd.Series(np.select([x < e for e in edges], scores[:-1], scores[-1]), index=x.index, dtype=float)
    return out.where(x.notna())


PCT_ZONES = Zones((0.1, 0.3, 0.7, 0.9), (2, 1, 0, -1, -2), ("极低估", "偏低估", "中性", "偏高估", "极高估"),
                  ranges=("分位 <10%", "分位 10～30%", "分位 30～70%", "分位 70～90%", "分位 ≥90%"))


PCT_WINDOW = 4 * 365


def pct_rank(x: pd.Series, window: int = PCT_WINDOW) -> pd.Series:
    """截至当天、最近 window 天内的分位数。"""
    return x.rolling(window, min_periods=window).rank(pct=True)


def pct_score(x: pd.Series, window: int = PCT_WINDOW) -> pd.Series:
    """分位数 → 分数（越高越贵 → 越负）。"""
    pct = pct_rank(x, window)
    return PCT_ZONES.score(pct).where(pct.notna())


C_PCT = {
    "mvrv_z": "MVRV Z-Score",
    "nupl": "NUPL",
    "puell_multiple": "普埃尔倍数",
    "mayer_multiple": "梅耶倍数",
    "two_year_ma_ratio": "2 年 MA 乘数",
    "price_vs_wma_200": "价格 / 200 周均线",
}

# 子项 key -> 区间定义（原始值取 raw[key]）
ZONES: dict[str, Zones] = {
    **{f"pct_{k}": PCT_ZONES for k in C_PCT},
    "ahr999": Zones((0.45, 1.2, 2.5, 4), (2, 1, 0, -1, -2), ("抄底区", "定投区", "观望区", "偏贵", "顶部区")),
    "supply_in_profit": Zones((55, 70, 90, 97), (2, 1, 0, -1, -2),
                              ("极低·底部特征", "偏低", "中性", "偏高", "极高·顶部特征"), unit="%"),
    "pi_cycle": Zones((0.85, 0.95), (0, -1, -2), ("未接近", "接近触发", "即将或已触发·顶部信号")),
    "halving_phase": Zones((365, 850), (1, -1, 1), ("减半后第一年", "历次顶部与熊市阶段", "进入历次底部时段"),
                           unit=" 天"),
    "mvrv_overlay": Zones((0.8, 1.2), (1, 0, -1), ("低于往轮同期", "与往轮同期相当", "高于往轮同期")),
    "funding": Zones((-0.01, 0, 0.03, 0.05), (2, 1, 0, -1, -2), ("空头拥挤", "偏空", "正常", "多头偏热", "多头拥挤"),
                     unit="%", scale=100, note="逆向"),
    "basis": Zones((0, 0.03, 0.12, 0.20), (2, 1, 0, -1, -2), ("贴水", "低升水", "正常", "偏高", "过热"),
                   unit="%", disp=100, note="逆向"),
    "oi_change": Zones((-15, 15), (1, 0, -1), ("去杠杆", "正常", "杠杆堆积"), unit="%"),
    "fear_greed": Zones((21, 36, 66, 81), (2, 1, 0, -1, -2), ("极度恐惧", "恐惧", "中性", "贪婪", "极度贪婪"),
                        ranges=("≤20", "21～35", "36～65", "66～80", "≥81"), note="逆向"),
    "ls_ratio": Zones((1, 2.5), (1, 0, -1), ("空方人数占优", "正常", "散户过度看多"), note="逆向"),
    "stablecoin": Zones((-2, 3), (-1, 0, 1), ("流出", "平稳", "场外资金流入"), unit="%"),
    "etf_flow": Zones((-5, -1.5, 1.5, 5), (-2, -1, 0, 1, 2), ("大幅流出", "流出", "平稳", "流入", "大幅流入"),
                      unit="%", note="顺势"),
    "cb_premium": Zones((-0.1, 0.1), (-1, 0, 1), ("折价·美国卖压", "无明显溢价", "溢价·美国买盘"), unit="%"),
    "dxy": Zones((-2, 2), (1, 0, -1), ("美元走弱", "平稳", "美元走强"), unit="%"),
    "m2": Zones((0, 5), (-1, 0, 1), ("收缩", "温和增长", "宽松"), unit="%"),
}

# 不按区间、按组合条件打分的子项：分数 -> 含义
SCORE_NAMES: dict[str, dict[float, str]] = {
    "cost_lines": {2: "接近底部成本线（CVDD / Balanced）", 1: "低于已实现价格", 0: "已实现价格 1～3 倍", -1: "高于已实现价格 3 倍"},
    "ma200": {2: "均线上方且均线上行", 1: "均线上方但均线下行", -1: "均线下方但均线上行", -2: "均线下方且均线下行"},
    "bull_band": {2: "支撑带上方", 0: "支撑带内", -2: "支撑带下方"},
}
# 权重为 0 的子项默认是回测无效；例外在这里说明
OFF_REASONS = {"mvrv_overlay": "旧版，留作对照"}
PATH_AHEAD = 90   # MVRV 路径引力：看往轮同一位置之后多少天（与主要预测期限一致）
GENERIC_NAMES = {2: "强烈偏多", 1: "偏多", 0: "中性", -1: "偏空", -2: "强烈偏空"}


def tone(score: float) -> int | None:
    """分数 → 5 档色调（2 / 1 / 0 / -1 / -2），缺数据为 None。"""
    if score is None or not np.isfinite(score):
        return None
    return 2 if score >= 1.5 else 1 if score >= 0.5 else 0 if score > -0.5 else -1 if score > -1.5 else -2


def zone_text(key: str, score: float, raw: float = np.nan) -> str:
    """子项当前所处区间的名称，如「抄底区（<0.45）」；缺数据为「—」。"""
    t = tone(score)
    if t is None:
        return "—"
    z = ZONES.get(key)
    if z is not None:
        if key.startswith("pct_") or raw is None or not np.isfinite(raw):
            if score not in z.scores:
                return GENERIC_NAMES[t]
            i = z.scores.index(score)
        else:
            i = z.index(raw)
        return f"{z.names[i]}（{z.range_texts()[i]}）"
    return SCORE_NAMES.get(key, {}).get(score) or GENERIC_NAMES[t]


COMPONENTS: list[Component] = [
    *[Component(f"pct_{k}", "C", v, 1.0, k, "最近 4 年" + PCT_ZONES.rule()) for k, v in C_PCT.items()],
    Component("ahr999", "C", "AHR999", 1.0, "ahr999", ZONES["ahr999"].rule()),
    Component("supply_in_profit", "C", "盈利供应占比", 1.0, "supply_in_profit_pct", ZONES["supply_in_profit"].rule()),
    Component("cost_lines", "C", "价格 vs 成本线", 1.0, "price / realized_price, cvdd, balanced_price",
              "≤ CVDD×1.1 或 ≤ Balanced×1.1 → +2；< 已实现价格 → +1；> 已实现价格 ×3 → -1；否则 0"),
    Component("pi_cycle", "C", "Pi Cycle", 1.0, "pi_cycle_ratio", ZONES["pi_cycle"].rule()),
    Component("halving_phase", "C", "减半周期位置", 1.0, "days_since_halving",
              ZONES["halving_phase"].rule() + "；历次顶部在 518～550 天、底部在 870～950 天"),
    Component("mvrv_path", "C", "MVRV 路径引力", 1.0, "mvrv（各轮减半后按天对齐）",
              f"同位置差距（往轮减半后同一天的 MVRV 均值比当前高多少）+ 往轮后续路径（往轮此后 {PATH_AHEAD} 天又走了多少），两段取对数相加，"
              "除以该值近 4 年的均方根，限制在 ±1 内再 ×2；正 = 当前低于往轮接下来的位置"),
    Component("mvrv_overlay", "C", "MVRV 减半叠加 v2（旧版）", 0.0, "mvrv（各轮减半后同月对比）",
              "当前 MVRV / 以往各轮同月均值：" + ZONES["mvrv_overlay"].rule() + "。2026-12-27 起由「MVRV 路径引力」取代，不计分，只用来算旧版概率作对照"),
    Component("ma200", "T", "200 日均线", 1.0, "price, ma_200d",
              "价格在上且均线 20 日上行 +2，在上但下行 +1，在下但上行 -1，在下且下行 -2"),
    Component("bull_band", "T", "牛市支撑带", 1.0, "bull_band_position", "带上方 +2，带内 0，带下方 -2"),
    Component("dow_1w", "T", "道氏结构（周线）", 2.0, "structure 1w", "上升 +2，下降 -2，震荡 0；结构受损时减半"),
    Component("dow_1d", "T", "道氏结构（日线）", 1.0, "structure 1d", "同上"),
    Component("chan_1w", "T", "缠论走势（周线）", 2.0, "structure 1w",
              "中枢上方 +1 / 中枢内 0 / 中枢下方 -1，再加 上涨趋势 +1 / 下跌趋势 -1，限制在 ±2"),
    Component("chan_1d", "T", "缠论走势（日线）", 1.0, "structure 1d", "同上"),
    Component("div_1w", "S", "背驰（周线）", 2.0, "structure 1w",
              "离开中枢并创新极值：向下背驰 +2，向上背驰 -2；未背驰时顺离开方向 ±1"),
    Component("div_1d", "S", "背驰（日线）", 1.5, "structure 1d", "同上"),
    Component("div_4h", "S", "背驰（4 小时）", 0.5, "structure 4h", "同上（只在当日报告中计算，历史检验不含）"),
    Component("sig_1w", "S", "买卖点（周线，4 周内）", 1.0, "structure 1w",
              "最近确认的买卖点：二买 +2，一买 / 三买 +1，卖点对称。逐 K 线检验显示单独使用几乎无优势，权重较低"),
    Component("sig_1d", "S", "买卖点（日线，10 天内）", 0.5, "structure 1d", "同上"),
    Component("sig_4h", "S", "买卖点（4 小时，5 天内）", 0.25, "structure 4h", "同上（只在当日报告中计算）"),
    Component("rsi_1w", "S", "RSI 背离（周线）", 1.0, "structure 1w", "底背离 +1，顶背离 -1（收盘越过背离点即失效）"),
    Component("rsi_1d", "S", "RSI 背离（日线）", 0.5, "structure 1d", "同上"),
    Component("wave_1w", "S", "波浪位置（周线主计数）", 0.5, "structure 1w",
              "下一浪方向：将要上涨 +1，将要下跌 -1（如向上推动浪中浪 2 / 浪 4 / B 回调后续看涨）"),
    Component("wave_1d", "S", "波浪位置（日线主计数）", 0.25, "structure 1d", "同上"),
    Component("funding", "F", "资金费率（7 日均，8h）", 1.0, "funding_rate_7d_avg",
              ZONES["funding"].rule()),
    Component("basis", "F", "季度合约年化基差", 1.0, "basis_quarter_annualized", ZONES["basis"].rule()),
    Component("oi_change", "F", "持仓量 7 日变化", 0.5, "oi_7d_change_pct", ZONES["oi_change"].rule()),
    Component("fear_greed", "F", "恐惧贪婪指数", 1.0, "fear_greed", ZONES["fear_greed"].rule()),
    Component("ls_ratio", "F", "全市场多空人数比", 0.5, "global_ls_account_ratio", ZONES["ls_ratio"].rule()),
    Component("stablecoin", "F", "稳定币 30 日变化", 0.5, "stablecoin_30d_change_pct", ZONES["stablecoin"].rule()),
    Component("cb_premium", "F", "Coinbase 溢价（7 日均）", 0.5, "coinbase_premium_7d_avg", ZONES["cb_premium"].rule()),
    Component("etf_flow", "F", "现货 ETF 30 日净流入 / 持仓", 1.0, "etf_flow_30d_pct",
              ZONES["etf_flow"].rule()),
    Component("dxy", "F", "美元指数 30 日变化", 0.5, "dxy_30d_change_pct", ZONES["dxy"].rule()),
    Component("m2", "F", "美国 M2 同比", 0.5, "m2_yoy_pct", ZONES["m2"].rule()),
]
BY_KEY = {c.key: c for c in COMPONENTS}
LAYERS = {"C": "周期层", "T": "趋势层", "S": "结构层", "F": "资金情绪层"}
LAYER_WEIGHTS = {"C": 0.3, "T": 0.3, "S": 0.2, "F": 0.2}
STRUCT_KEYS = [c.key for c in COMPONENTS if c.source.startswith("structure")]


def _mvrv_overlay(mvrv: pd.Series) -> pd.Series:
    """当前减半周期第 m 月的 MVRV，与以往各轮同月（月末值）均值之比。只用以往周期，没有未来数据。"""
    halvings = [pd.Timestamp(h) for h in HALVINGS]
    s = mvrv.dropna()
    cycle_start = pd.Series(pd.NaT, index=s.index)
    for h in halvings:
        cycle_start[s.index >= h] = h
    month = (pd.Series(s.index, index=s.index) - cycle_start).dt.days // 30.44
    df = pd.DataFrame({"v": s, "start": cycle_start, "m": month}).dropna(subset=["start"])
    # 每轮每月的月末值
    hist = df.groupby(["start", "m"])["v"].last()
    out = pd.Series(np.nan, index=mvrv.index)
    for h in halvings:
        prev = [p for p in halvings if p < h]
        if not prev:
            continue
        cur = df[df["start"] == h]
        ref = hist[hist.index.get_level_values(0).isin(prev)].groupby(level=1).mean()
        ratio = cur["v"] / cur["m"].map(ref)
        out.loc[ratio.index] = ratio
    return out


def mvrv_curves(mvrv: pd.Series) -> dict[pd.Timestamp, pd.Series]:
    """各轮减半后的 MVRV 曲线：index = 减半后第几天（0 起）。"""
    s, out = mvrv.dropna(), {}
    if s.empty:
        return out
    s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D")).ffill(limit=10)
    for h, nxt in zip(HALVINGS, [*HALVINGS[1:], None]):
        c = s[(s.index >= h) & ((s.index < nxt) if nxt is not None else True)]
        if len(c):
            out[h] = pd.Series(c.to_numpy(), index=(c.index - h).days)
    return out


def mvrv_path(mvrv: pd.Series, ahead: int = PATH_AHEAD) -> pd.DataFrame:
    """MVRV 路径引力：把各轮从减半日起按天对齐，当前 MVRV 与以往各轮均值比较。只用已走完的往轮，没有未来数据。

    gap = ln(往轮同一天均值 / 当前)：本轮会不会向往轮同位置靠拢；
    move = ln(往轮 ahead 天后均值 / 往轮同一天均值)：往轮从这里又走了多少；
    total = gap + move = ln(往轮 ahead 天后均值 / 当前)。
    往轮均值只算到最短一轮的长度，超出后停在最后一天。"""
    curves = mvrv_curves(mvrv)
    out = pd.DataFrame(np.nan, index=mvrv.index, columns=["ref", "ref_next", "gap", "move", "total"])
    for h, cur in curves.items():
        prev = [curves[p] for p in curves if p < h]
        if not prev:
            continue
        n = min(len(c) for c in prev)
        ref = pd.concat([c.iloc[:n] for c in prev], axis=1).mean(axis=1)
        day = pd.Series(cur.index, index=h + pd.to_timedelta(cur.index, unit="D"))
        day = day[day.index.isin(out.index)]
        out.loc[day.index, "ref"] = day.clip(upper=n - 1).map(ref)
        out.loc[day.index, "ref_next"] = (day + ahead).clip(upper=n - 1).map(ref)
    out["gap"] = np.log(out["ref"] / mvrv)
    out["move"] = np.log(out["ref_next"] / out["ref"])
    out["total"] = out["gap"] + out["move"]
    return out


def path_rms(total: pd.Series, window: int = 4 * 365) -> pd.Series:
    """截至当天、最近 window 天的均方根，作为路径引力「多大算大」的标尺。"""
    return np.sqrt((total ** 2).rolling(window, min_periods=365).mean())


def path_score(total: pd.Series, window: int = 4 * 365) -> pd.Series:
    """路径引力 → 连续分数：除以均方根，限制在 ±1 内再 ×2。"""
    return 2 * (total / path_rms(total, window)).clip(-1, 1)


def indicator_components(ind: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ind：index 为日期、列为指标名的宽表（已按需前向填充）。返回 (分数, 用于展示的原始值)。"""
    g = lambda k: ind[k] if k in ind else pd.Series(np.nan, index=ind.index)  # noqa: E731
    sc, raw = {}, {}
    for k in C_PCT:
        sc[f"pct_{k}"] = pct_score(g(k))
        raw[f"pct_{k}"] = g(k)
    sc["ahr999"] = ZONES["ahr999"].score(g("ahr999"))
    raw["ahr999"] = g("ahr999")
    sip = g("supply_in_profit_pct")
    sc["supply_in_profit"] = ZONES["supply_in_profit"].score(sip)
    raw["supply_in_profit"] = sip
    price = g("price")
    rp, cvdd, bal = g("realized_price"), g("cvdd"), g("balanced_price")
    cl = pd.Series(0.0, index=ind.index)
    cl[price > rp * 3] = -1
    cl[price < rp] = 1
    cl[(price <= cvdd * 1.1) | (price <= bal * 1.1)] = 2
    sc["cost_lines"] = cl.where(price.notna() & rp.notna())
    raw["cost_lines"] = price / rp
    sc["pi_cycle"] = ZONES["pi_cycle"].score(g("pi_cycle_ratio"))
    raw["pi_cycle"] = g("pi_cycle_ratio")
    dsh = g("days_since_halving")
    sc["halving_phase"] = ZONES["halving_phase"].score(dsh)
    raw["halving_phase"] = dsh
    ov = _mvrv_overlay(g("mvrv"))
    sc["mvrv_overlay"] = ZONES["mvrv_overlay"].score(ov)
    raw["mvrv_overlay"] = ov
    path = mvrv_path(g("mvrv"))
    sc["mvrv_path"] = path_score(path["total"])
    raw["mvrv_path"], raw["mvrv_path_gap"], raw["mvrv_path_move"] = path["total"], path["gap"], path["move"]

    ma = g("ma_200d")
    slope_up = ma > ma.shift(20)
    above = price > ma
    m2 = pd.Series(np.select([above & slope_up, above, slope_up], [2, 1, -1], -2), index=ind.index, dtype=float)
    sc["ma200"] = m2.where(price.notna() & ma.notna() & ma.shift(20).notna())
    raw["ma200"] = price / ma
    sc["bull_band"] = g("bull_band_position") * 2
    raw["bull_band"] = g("bull_band_position")

    sc["funding"] = ZONES["funding"].score(g("funding_rate_7d_avg"))  # 阈值按 %
    raw["funding"] = g("funding_rate_7d_avg")
    sc["basis"] = ZONES["basis"].score(g("basis_quarter_annualized"))
    raw["basis"] = g("basis_quarter_annualized")
    sc["oi_change"] = ZONES["oi_change"].score(g("oi_7d_change_pct"))
    raw["oi_change"] = g("oi_7d_change_pct")
    sc["fear_greed"] = ZONES["fear_greed"].score(g("fear_greed"))
    raw["fear_greed"] = g("fear_greed")
    sc["ls_ratio"] = ZONES["ls_ratio"].score(g("global_ls_account_ratio"))
    raw["ls_ratio"] = g("global_ls_account_ratio")
    sc["stablecoin"] = ZONES["stablecoin"].score(g("stablecoin_30d_change_pct"))
    raw["stablecoin"] = g("stablecoin_30d_change_pct")
    sc["etf_flow"] = ZONES["etf_flow"].score(g("etf_flow_30d_pct"))
    raw["etf_flow"] = g("etf_flow_30d_pct")
    sc["cb_premium"] = ZONES["cb_premium"].score(g("coinbase_premium_7d_avg"))
    raw["cb_premium"] = g("coinbase_premium_7d_avg")
    sc["dxy"] = ZONES["dxy"].score(g("dxy_30d_change_pct"))
    raw["dxy"] = g("dxy_30d_change_pct")
    sc["m2"] = ZONES["m2"].score(g("m2_yoy_pct"))
    raw["m2"] = g("m2_yoy_pct")
    return pd.DataFrame(sc), pd.DataFrame(raw)


# ---------------- 结构子项 ----------------

SIGNAL_SCORE = {"一买": 1, "二买": 2, "三买": 1, "一卖": -1, "二卖": -2, "三卖": -1}
SIGNAL_WINDOW = {"1w": pd.Timedelta(days=28), "1d": pd.Timedelta(days=10), "4h": pd.Timedelta(days=5)}
WAVE_NEXT = {"1": -1, "2": 1, "3": -1, "4": 1, "5": -1, "A": 1, "B": -1, "C": 1}


def _dow(st: dict) -> tuple[float, str]:
    d = st.get("dow", {})
    t = d.get("trend", "")
    v = 2.0 if t.startswith("上升") else (-2.0 if t.startswith("下降") else (0.0 if t.startswith("震荡") else np.nan))
    if d.get("note") and np.isfinite(v):
        v /= 2
    return v, t + (f"；{d['note']}" if d.get("note") else "")


def _chan(st: dict) -> tuple[float, str]:
    if "position" not in st:
        return np.nan, st.get("trend", "")
    v = {"中枢上方": 1, "中枢内": 0, "中枢下方": -1}[st["position"]] + {"上涨趋势": 1, "下跌趋势": -1}.get(st["trend"], 0)
    return float(np.clip(v, -2, 2)), f"{st['trend']}，{st['position']}"


def _div(st: dict) -> tuple[float, str]:
    d = st.get("divergence")
    if not d or not d.get("new_extreme"):
        return 0.0, "无离开段" if not d else "离开段未创新极值"
    up = d["direction"] == "up"
    if d["diverging"]:
        return (-2.0 if up else 2.0), f"{'向上' if up else '向下'}背驰（力度比 {abs(d['area_ratio']):.2f}）"
    return (1.0 if up else -1.0), f"{'向上' if up else '向下'}离开，力度未衰减（{abs(d['area_ratio']):.2f}）"


def _sig(st: dict, level: str, asof: pd.Timestamp) -> tuple[float, str]:
    sigs = [s for s in st.get("recent_signals", []) if pd.Timestamp(s["confirmed_at"]) >= asof - SIGNAL_WINDOW[level]]
    if not sigs:
        return 0.0, "无"
    s = sigs[-1]
    return float(SIGNAL_SCORE[s["kind"]]), f"{s['kind']} {s['price']:,.0f}（{pd.Timestamp(s['time']):%Y-%m-%d}）"


def _rsi(st: dict) -> tuple[float, str]:
    r = st.get("rsi_divergence", {})
    v = (1.0 if "bullish" in r else 0.0) - (1.0 if "bearish" in r else 0.0)
    return v, "；".join(r.values()) or "无"


def _wave(counts: list[dict]) -> tuple[float, str]:
    if not counts:
        return 0.0, "无有效计数"
    c = counts[0]
    nxt = WAVE_NEXT.get(c["points"][-1]["label"], 0) * (1 if c["direction"] == "up" else -1)
    return float(nxt), c["position"]


def features_from_structure(summary: dict, asof: pd.Timestamp) -> tuple[dict, dict]:
    """结构摘要（compute_structure 的 summary，或历史前推时的同结构字典）→ (分数, 说明)。"""
    sc, txt = {}, {}
    lv = summary.get("levels", {})
    for level in ("1w", "1d", "4h"):
        st = lv.get(level)
        if st is None:
            continue
        if level != "4h":
            sc[f"dow_{level}"], txt[f"dow_{level}"] = _dow(st)
            sc[f"chan_{level}"], txt[f"chan_{level}"] = _chan(st)
            sc[f"rsi_{level}"], txt[f"rsi_{level}"] = _rsi(st)
            sc[f"wave_{level}"], txt[f"wave_{level}"] = _wave(summary.get("waves", {}).get(level, []))
        sc[f"div_{level}"], txt[f"div_{level}"] = _div(st)
        sc[f"sig_{level}"], txt[f"sig_{level}"] = _sig(st, level, asof)
    return sc, txt
