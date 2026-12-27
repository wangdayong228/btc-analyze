"""每日报告（框架文档第 5 节模板）：Markdown，写入 data/reports/<日期>.md 并存档到 daily_reports 表。"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from btc_analyze import forward, migration
from btc_analyze.glossary import GLOSSARY
from btc_analyze.indicators.meta import META, fmt
from btc_analyze.scoring import (
    CONF_REASONS, CONF_SIDE, LEGACY_WEIGHTS, ScoreResult, conclusion, confidence_series, layer_scores, load_weights, prob,
    regime, shortmove, shortpos,
)
from btc_analyze.scoring.components import (
    COMPONENTS, LAYERS, OFF_REASONS, PATH_AHEAD, mvrv_curves, mvrv_path, tone, zone_text,
)
from btc_analyze.storage import Store, utcnow

log = logging.getLogger(__name__)

# 子项原始值对应的指标（用于格式化与数据新鲜度检查）
RAW_INDICATOR = {
    "pct_mvrv_z": "mvrv_z", "pct_nupl": "nupl", "pct_puell_multiple": "puell_multiple",
    "pct_mayer_multiple": "mayer_multiple", "pct_two_year_ma_ratio": "two_year_ma_ratio",
    "pct_price_vs_wma_200": "price_vs_wma_200", "ahr999": "ahr999", "supply_in_profit": "supply_in_profit_pct",
    "cost_lines": "realized_price", "pi_cycle": "pi_cycle_ratio", "halving_phase": "days_since_halving",
    "mvrv_overlay": "mvrv", "mvrv_path": "mvrv", "ma200": "ma_200d", "bull_band": "bull_band_position",
    "funding": "funding_rate_7d_avg", "basis": "basis_quarter_annualized", "oi_change": "oi_7d_change_pct",
    "fear_greed": "fear_greed", "ls_ratio": "global_ls_account_ratio", "stablecoin": "stablecoin_30d_change_pct",
    "cb_premium": "coinbase_premium_7d_avg", "dxy": "dxy_30d_change_pct", "m2": "m2_yoy_pct", "etf_flow": "etf_flow_30d_pct",
}
LEVEL_NAMES = {"1w": "周线", "1d": "日线", "4h": "4 小时", "1h": "1 小时"}


def _p(x) -> str:
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:,.0f}"


def _sc(x) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:+.2f}"


def _raw_text(key: str, r: ScoreResult, date: pd.Timestamp, stale: dict) -> str:
    if key in r.latest_text:
        return r.latest_text[key]
    v = r.raw[key].get(date, np.nan) if key in r.raw else np.nan
    ind = RAW_INDICATOR.get(key)
    if key.startswith("pct_"):
        s = r.raw[key].loc[date - pd.Timedelta(days=4 * 365 - 1):date].dropna()
        txt = f"{fmt(ind, v)}（近 4 年分位 {(s <= v).mean():.0%}）" if len(s) and np.isfinite(v) else "—"
    elif key == "cost_lines":
        txt = f"价格 / 已实现价格 {v:.2f}" if np.isfinite(v) else "—"
    elif key == "halving_phase":
        txt = f"减半后第 {v:.0f} 天" if np.isfinite(v) else "—"
    elif key == "mvrv_overlay":
        txt = f"当前 / 以往各轮同月 {v:.2f}" if np.isfinite(v) else "—"
    elif key == "mvrv_path":
        parts = [r.raw[k].get(date, np.nan) for k in ("mvrv_path_gap", "mvrv_path_move")]
        txt = (f"同位置差距 {np.expm1(parts[0]):+.1%}，往轮后续 {np.expm1(parts[1]):+.0%}，合计 {np.expm1(v):+.0%}"
               if np.isfinite(v) else "—")
    elif key == "ma200":
        txt = f"价格 / 200 日均线 {v:.2f}" if np.isfinite(v) else "—"
    elif key == "bull_band":
        txt = {1: "带上方", 0: "带内", -1: "带下方"}.get(int(v), "—") if np.isfinite(v) else "—"
    else:
        txt = fmt(ind, v)
    if ind in stale and txt != "—":
        txt += f"（数据截至 {stale[ind]:%m-%d}）"
    return txt


DOTS = {2: "🟢🟢", 1: "🟢", 0: "⚪", -1: "🔴", -2: "🔴🔴"}
COLOR_LEGEND = ("颜色：🟢🟢 强烈偏多 / 🟢 偏多 / ⚪ 中性 / 🔴 偏空 / 🔴🔴 强烈偏空。只表示该子项自身的偏向"
                "（逆向指标已换算好方向，如恐惧越深越绿），不是买卖建议；结论看各层加权后的周期状态。"
                "各子项的完整区间见文末附录。")


COST_LINES = (("wma_200", "200 周均线"), ("realized_price", "已实现价格"), ("sth_realized_price", "STH 成本"),
              ("lth_realized_price", "LTH 成本"), ("cvdd", "CVDD"), ("balanced_price", "Balanced 价格"))


def _cycle_detail(r: ScoreResult, close: float, stale: dict) -> dict:
    """周期层明细（成本线、MVRV 与往轮对比、距减半和高点、筹码集中度）。日报文字和网页总览都从这里取数。"""
    d, ind = r.date, r.indicators

    def g(k: str) -> float | None:
        v = float(ind[k].get(d, np.nan)) if k in ind else np.nan
        return v if np.isfinite(v) else None

    cost = [{"key": k, "label": label, "value": v, "dist": close / v - 1,
             "stale": f"{stale[k]:%m-%d}" if k in stale else None}
            for k, label in COST_LINES if (v := g(k))]

    mvrv, m = None, ind["mvrv"]
    x = mvrv_path(m).loc[d]
    if np.isfinite(x["total"]):
        curves = mvrv_curves(m.loc[:d])
        h = max(curves)
        n = (d - h).days
        at = lambda c, k: float(c[k]) if k in c.index and np.isfinite(c[k]) else None  # noqa: E731
        mvrv = {"day": n, "ahead": PATH_AHEAD, "now": float(m[d]), "ref": float(x["ref"]), "ref_next": float(x["ref_next"]),
                "gap": float(np.expm1(x["gap"])), "move": float(np.expm1(x["move"])), "total": float(np.expm1(x["total"])),
                "cycles": [{"year": p.year, "at": at(c, n), "next": at(c, n + PATH_AHEAD)} for p, c in curves.items() if p < h]}

    cd = ind["chip_density_5pct"].dropna() if "chip_density_5pct" in ind else pd.Series(dtype=float)
    chips = {"now": float(cd.iloc[-1]), "avg7": float(cd.tail(7).mean()), "days": min(len(cd), 7)} if len(cd) else None
    return {"cost": cost, "mvrv": mvrv, "chips": chips,
            "pos": {k: g(k) for k in ("halving_cycle", "days_since_halving", "months_since_halving",
                                      "ath", "days_since_ath", "drawdown_from_ath")}}


def _path_lines(x: dict | None) -> list[str]:
    """MVRV 路径引力的两段来源：同位置差距、往轮后续路径。"""
    if x is None:
        return []
    at = lambda k: " / ".join(f"{c['year']} 轮 {c[k]:.2f}" for c in x["cycles"] if c[k] is not None)  # noqa: E731
    return [f"- MVRV 同位置差距：减半后第 {x['day']} 天，本轮 {x['now']:.2f}，往轮同一天均值 {x['ref']:.2f}（{at('at')}）→ 要靠拢往轮需 {x['gap']:+.1%}",
            f"- MVRV 往轮后续路径：往轮再过 {x['ahead']} 天均值 {x['ref_next']:.2f}（{at('next')}）→ 往轮从这里又走了 {x['move']:+.0%}。"
            "两段合起来是「MVRV 路径引力」；往轮只有 3 轮，均值是参照，不是目标价"]


def _zone(key: str, r: ScoreResult, d: pd.Timestamp) -> tuple[str, int | None]:
    """子项当前所处区间（带颜色标记）和色调。"""
    v = r.components.at[d, key]
    raw = r.raw[key].get(d, np.nan) if key in r.raw else np.nan
    t = tone(v)
    return ("—" if t is None else f"{DOTS[t]} {zone_text(key, v, raw)}"), t


def _component_table(layer: str, r: ScoreResult, stale: dict) -> list[str]:
    d = r.date
    cw = load_weights()[0]
    rows = ["| 子项 | 当前值 | 所处区间 | 分数 | 权重 |", "|---|---|---|---|---|"]
    count = {1: 0, 0: 0, -1: 0}
    off = 0
    for c in COMPONENTS:
        if c.layer != layer or c.key not in r.components:
            continue
        v = r.components.at[d, c.key]
        w = cw.get(c.key, c.weight)
        zone, t = _zone(c.key, r, d)
        if t is not None:
            if w == 0:
                off += 1
            else:
                count[int(np.sign(t))] += 1
        wtxt = f"不计分（{OFF_REASONS.get(c.key, '回测无效')}）" if w == 0 else f"{w:g}"
        rows.append(f"| {c.label} | {_raw_text(c.key, r, d, stale)} | {zone} | {_sc(v) if np.isfinite(v) else '缺数据'} | {wtxt} |")
    head = f"计分子项：🟢 偏多 {count[1]} · ⚪ 中性 {count[0]} · 🔴 偏空 {count[-1]}" + (f"（另有 {off} 项不计分，只作参考）" if off else "")
    return [head, ""] + rows


def _glossary() -> list[str]:
    md = ["## 附录：术语表", "", "| 术语 | 是什么 | 怎么用 |", "|---|---|---|"]
    md += [f"| {g['term']} | {g['what']} | {g['use']} |" for g in GLOSSARY]
    return md + [""]


def _appendix() -> list[str]:
    cw = load_weights()[0]
    md = ["## 附录：子项判读规则", "",
          "分数范围 -2 ～ +2，正 = 偏多 / 低估，负 = 偏空 / 高估；「逆向」指标数值越极端越反着看（如资金费率越高越偏空）。"
          "区间名称沿用社区惯例（如 AHR999 的抄底区、定投区），不是操作建议。", ""]
    for l, name in LAYERS.items():
        md += [f"**{name}**", "", "| 子项 | 规则 | 权重 |", "|---|---|---|"]
        for c in COMPONENTS:
            if c.layer == l:
                w = cw.get(c.key, c.weight)
                md.append(f"| {c.label} | {c.rule} | {'不计分' if w == 0 else f'{w:g}'} |")
        md.append("")
    return md


def _stale(store: Store, date: pd.Timestamp) -> dict:
    rows = store._all("SELECT name, max(date) FROM indicators WHERE value IS NOT NULL GROUP BY name")
    return {k: pd.Timestamp(v) for k, v in rows if pd.Timestamp(v) < date - pd.Timedelta(days=2)}


def _scenarios(r: ScoreResult, close: float) -> list[str]:
    row = r.layers.loc[r.date]
    kl = r.structure.get("key_levels", {})
    sup, res = kl.get("supports", []), kl.get("resistances", [])
    lvl = lambda c: f"{_p(c['price'])}（{'、'.join(c['sources'][:2])}）"  # noqa: E731
    strong_res = max(res[:3], key=lambda c: c["score"]) if res else None
    strong_sup = max(sup[:3], key=lambda c: c["score"]) if sup else None
    out = []
    t, c = row["T"], row["C"]
    if np.isfinite(t) and t <= -0.5:
        out.append("- **主情景（趋势延续向下）**：反弹在 "
                   + (" ～ ".join(lvl(x) for x in res[:2]) or "上方阻力") + " 一带受阻后回落；"
                   + (f"日线收盘跌破 {lvl(sup[0])} 后，下看 " + "、".join(lvl(x) for x in sup[1:3]) if sup else "") + "。")
        if strong_res:
            out.append(f"- **备选情景（止跌反转）**：日线收盘站上 {lvl(strong_res)}，并出现日线二买或周线底背驰确认，"
                       f"上看 " + ("、".join(lvl(x) for x in res if x["price"] > strong_res["price"])[:200] or "更高阻力") + "。")
            out.append(f"- **主情景失效**：日线收盘站上 {_p(strong_res['price'])}。")
        if np.isfinite(c) and c >= 1:
            out.append("- 估值处于历史低位：继续下跌更可能是赶底而非新一轮熊市开端，按周期层看下行空间相对有限，适合分批而非一次性判断。")
    elif np.isfinite(t) and t >= 0.5:
        out.append("- **主情景（趋势延续向上）**：回调在 "
                   + (" ～ ".join(lvl(x) for x in sup[:2]) or "下方支撑") + " 一带获支撑后上行；"
                   + (f"日线收盘站上 {lvl(res[0])} 后，上看 " + "、".join(lvl(x) for x in res[1:3]) if res else "") + "。")
        if strong_sup:
            out.append(f"- **备选情景（见顶回落）**：日线收盘跌破 {lvl(strong_sup)}，并出现日线二卖或周线顶背驰，"
                       "下看 " + ("、".join(lvl(x) for x in sup if x["price"] < strong_sup["price"]) or "更低支撑") + "。")
            out.append(f"- **主情景失效**：日线收盘跌破 {_p(strong_sup['price'])}。")
        if np.isfinite(c) and c <= -1:
            out.append("- 估值处于历史高位：上涨延续时也要盯紧顶背离和卖点，控制仓位。")
    else:
        if sup and res:
            out.append(f"- **主情景（区间震荡）**：在 {lvl(sup[0])} ～ {lvl(res[0])} 之间震荡。")
            out.append(f"- **向上突破**：日线收盘站上 {_p(res[0]['price'])}，上看 " + "、".join(lvl(x) for x in res[1:3]) + "。")
            out.append(f"- **向下跌破**：日线收盘跌破 {_p(sup[0]['price'])}，下看 " + "、".join(lvl(x) for x in sup[1:3]) + "。")
    for lv in ("1w", "1d"):
        counts = r.structure.get("waves", {}).get(lv, [])
        if counts and counts[0].get("invalidation"):
            w = counts[0]
            out.append(f"- 波浪（{LEVEL_NAMES[lv]}主计数，{w['position']}）：失效价 {_p(w['invalidation'])}，警戒价 {_p(w['warning'])}。")
    out.append("- 情景只按规则由趋势层方向和关键位生成，没有经过概率校准。")
    return out


def _review(store: Store, r: ScoreResult, close: float) -> list[str]:
    out = []
    prev = store.previous_reports(r.date.date(), limit=1)
    if not prev.empty:
        p = prev.iloc[0]
        chg = (close / p["close"] - 1) * 100
        out.append(f"- 上次报告（{p['data_date']:%Y-%m-%d}）：周期状态 {p.get('state') or '—'}，短期倾向 {p['conclusion']}，综合分 {p['composite']:+.2f}，"
                   f"收盘 {_p(p['close'])} → 今日 {_p(close)}（{chg:+.1f}%）。")
    else:
        out.append("- 还没有往期报告存档；下面用历史分数（只用当时数据计算）回看。")
    price = r.indicators["price"]
    rows = ["| 回看 | 当时周期状态 | 当时综合分 | 当时短期倾向 | 此后涨跌 |", "|---|---|---|---|---|"]
    states = regime.state_series(r.layers)
    for days in (1, 7, 30, 90, 180, 365):
        d0 = r.date - pd.Timedelta(days=days)
        if d0 in r.layers.index and d0 in price.index:
            s0 = r.layers.at[d0, "composite"]
            chg = (price.loc[r.date] / price.loc[d0] - 1) * 100
            k0 = states.get(d0)
            rows.append(f"| {days} 天前（{d0:%m-%d}） | {regime.STATES[k0][0] if k0 else '—'} | {_sc(s0)} | {conclusion(s0)} | {chg:+.1f}% |")
    return out + [""] + rows


def _track_record(r: ScoreResult) -> list[str]:
    """历史上同类结论（按当前权重、只用当时数据算出的综合分）之后 30 / 90 天的表现。"""
    from btc_analyze.backtest import conclusion_stats

    hist = r.layers["composite"].iloc[:-1]
    st = conclusion_stats(hist, r.indicators["price"], horizons=(30, 90))
    mine = st[st["结论"] == r.conclusion]
    base = st[st["结论"] == "全部日子"].set_index("期限")
    if mine.empty:
        return []
    parts = []
    for _, x in mine.iterrows():
        up = (x["命中率"] if "多" in r.conclusion else 1 - x["命中率"]) if "命中率" in x and x["命中率"] == x["命中率"] else None
        up_txt = f"上涨占比 {up:.0%}（全部日子 {base.at[x['期限'], '命中率']:.0%}）" if up is not None else \
            f"平均绝对涨跌 {x['平均绝对涨跌']:.0%}"
        parts.append(f"{x['期限']}后平均 {x['平均涨跌']:+.1%}，{up_txt}")
    return [f"- 历史上同为「{r.conclusion}」的 {int(mine['天数'].max())} 天：" + "；".join(parts)
            + "。偏多结论有区分度；偏空标签很少出现、命中率接近随机，判断偏空请看上面的 90 天上涨概率。"]


def _states(r: ScoreResult) -> tuple[pd.Series, pd.DataFrame]:
    from btc_analyze.backtest import EVAL_START

    states = regime.state_series(r.layers)  # 缓冲有记忆，从头算再截取
    states = states[states.index >= EVAL_START]
    return states, regime.state_stats(states.iloc[:-1], r.indicators["price"])


def _transitions(z: pd.Series) -> list[str]:
    """当前档位下，两层分数到哪里会换状态（带滞后带；与网页 app.js 的 transitions 一致）。"""
    name = lambda zc, zt: regime.STATES[regime.ZONE_STATE[(zc, zt)]][0]  # noqa: E731
    zc, zt, b = int(z["zc"]), int(z["zt"]), regime.BAND
    out = []
    if zc == 1:
        out.append(f"周期层降到 {regime.C_CHEAP - b:.2f} 以下（价格回升或估值指标回到中性）→ {name(0, zt)}")
    elif zc == -1:
        out.append(f"周期层回到 {regime.C_EXPENSIVE + b:.2f} 以上 → {name(0, zt)}")
    else:
        out.append(f"周期层升到 {regime.C_CHEAP} 以上 → {name(1, zt)}；降到 {regime.C_EXPENSIVE} 以下 → {name(-1, zt)}")
    if zt == -1:
        out.append(f"趋势层回到 {regime.T_DOWN + b:.1f} 以上（如收复 200 日均线、道氏结构转为震荡或上升）→ {name(zc, 0)}")
    elif zt == 1:
        out.append(f"趋势层跌破 {regime.T_UP - b:.1f} → {name(zc, 0)}")
    else:
        out.append(f"趋势层升到 {regime.T_UP} 以上 → {name(zc, 1)}；降到 {regime.T_DOWN} 以下 → {name(zc, -1)}")
    out.append(f"新状态要连续 {regime.CONFIRM_DAYS} 天成立才会切换。")
    if z["raw"] != z["state"]:
        out.append(f"按今天的档位已是「{regime.STATES[z['raw']][0]}」（连续 {int(z['pending'])} 天），"
                   f"再持续 {regime.CONFIRM_DAYS - int(z['pending'])} 天就会切换。")
    return out


def _prob_text(pr: dict) -> str:
    return "—" if pr.get("p") is None else f"**{pr['p']:.0%}**（历史基准 {pr['base']:.0%}）"


def _tilt90(x: dict) -> str:
    """90 天上涨概率与基准的差距及回测含义。"""
    bt = prob.BACKTEST.get(90, {})
    d = x["p"] - x["base"]
    if not bt:
        return ""
    if d >= prob.EDGE:
        return f"比基准高 {d * 100:.0f} 个百分点：回测中这类日子之后 90 天实际上涨占比 {bt['high']:.0%}（同期全部日子 {bt['base']:.0%}）。"
    if d <= -prob.EDGE:
        return (f"比基准低 {-d * 100:.0f} 个百分点（偏空）：回测中这类日子之后 90 天实际上涨占比只有 {bt['low']:.0%}"
                f"（同期全部日子 {bt['base']:.0%}），但历史上只有约 7 段这样的行情。")
    return "与基准相差不到 10 个百分点：没有明显的方向倾向。"


LAYER_SHORT = {"C": "周期", "T": "趋势", "S": "结构", "F": "资金情绪"}
# 读数约定（网页 app.js 的 READING 与此一致）
READING = ("读数约定：带 +/- 号的百分数是涨跌幅（如 -2.6%）；不带符号的百分数是概率或占比"
           "（如「上涨概率 87%」= 87% 的可能涨，「上涨占比 60%」= 历史上 10 天里约 6 天涨）；综合分、技能分、IC 是分数，用小数。"
           "技能分、IC 等术语的含义和用法见文末「附录：术语表」。")


def contributions(row: pd.Series, lw: dict) -> dict:
    """各层对综合分的贡献 = 层得分 × 层权重（缺层时按剩余权重归一，与 layer_scores 一致），加总即综合分。"""
    avail = [l for l in LAYERS if np.isfinite(row.get(l, np.nan))]
    wsum = sum(lw.get(l, 0) for l in avail)
    return {l: row[l] * lw.get(l, 0) / wsum for l in avail} if wsum else {}


def conf_stats(layers: pd.DataFrame, price: pd.Series, bullish: bool, h: int = 90) -> pd.DataFrame:
    """与给定综合分方向相同的历史日子，按置信度统计 h 天后上涨比例（只用已走完的行情）。"""
    from btc_analyze.backtest import EVAL_START

    lay = layers[layers.index >= EVAL_START].dropna(subset=["C", "T", "composite"])
    lay = lay[(lay["composite"] >= CONF_SIDE) == bullish]
    price = regime._daily(price)
    fwd = (price.shift(-h) / price - 1).reindex(lay.index)
    df = pd.DataFrame({"conf": confidence_series(lay), "r": fwd}).dropna()
    rows = {}
    for lv in ("高", "中", "低"):
        g = df[df["conf"] == lv]
        rows[lv] = {"days": len(g), "episodes": len(regime.episodes(g.index)), "up": (g["r"] > 0).mean() if len(g) else np.nan}
    return pd.DataFrame(rows).T


def _score_lines(r: ScoreResult, probs: list[dict]) -> list[str]:
    row = r.layers.loc[r.date]
    comp = row["composite"]
    if not np.isfinite(comp):
        return []
    ct = contributions(row, r.layer_weights)
    parts = " · ".join(f"{LAYER_SHORT[l]} {v:+.2f}" for l, v in ct.items())
    out = [f"- 打分：综合分 **{comp:+.2f}**（{r.conclusion}）= {parts}（各层得分 × 权重）。90 天上涨概率就是由综合分换算的。"]
    bullish = comp >= CONF_SIDE
    cs = conf_stats(r.layers.iloc[:-1], r.indicators["price"], bullish)
    side = f"综合分 ≥ +{CONF_SIDE} 的" if bullish else f"综合分 < +{CONF_SIDE} 的"
    items = []
    for lv, x in cs.iterrows():
        if not x["days"]:
            continue
        t = f"{lv} {x['up']:.0%}（{int(x['episodes'])} 段）"
        items.append(f"**{t}**" if lv == r.confidence else t)
    line = f"- 置信度 **{r.confidence}**（{CONF_REASONS[r.confidence]}）。历史上{side}日子，90 天后上涨占比按置信度：" + " / ".join(items) + "。"
    p90 = next((x for x in probs if x["h"] == 90 and x.get("p") is not None), None)
    mine = cs.loc[r.confidence] if r.confidence in cs.index else None
    if p90 and mine is not None and mine["days"] and np.isfinite(mine["up"]):
        gap = mine["up"] - p90["p"]
        if abs(gap) >= prob.EDGE:
            line += (f"同类日子的实际上涨占比比今天的概率（{p90['p']:.0%}）{'低' if gap < 0 else '高'} {abs(gap) * 100:.0f} 个百分点，"
                     f"上面的概率可能偏{'乐观' if gap < 0 else '悲观'}。")
    return out + [line]


def _headline(r: ScoreResult, close: float, states: pd.Series, st: pd.DataFrame, vol: dict, dr: pd.DataFrame,
              probs: list[dict], ddp: list[dict], near: list[dict], mig: dict | None) -> list[str]:
    key = states.iloc[-1]
    md = ["## 一句话结论"]
    if key is None:
        md.append("周期状态：数据不足")
        return md
    name, desc = regime.STATES[key]
    d20 = next((x for x in ddp if x["thr"] == 0.2), {})
    level = regime.dd_level(d20.get("p"))
    v30 = next((x for x in vol.get("ranges", []) if x["days"] == 30), None)
    vtxt = f"±{(np.exp(v30['sigma']) - 1) * 100:.0f}%（1σ）" if v30 else "—"
    p90 = next((x for x in probs if x["h"] == 90), {})
    md.append(f"周期状态：**{name}**（{desc}）｜ 90 天深跌风险：**{level}**{f"（跌超 20% 的概率 {d20['p']:.0%}，区间 {d20['lo']:.0%}～{d20['hi']:.0%}）" if d20.get("p") is not None else ""} ｜ 30 天波动 **{vtxt}** ｜ "
              f"90 天上涨概率（参考）：{_prob_text(p90)}")
    md.append("")
    if p90.get("p") is not None:
        md.append(f"- 90 天上涨概率 {p90['p']:.0%} 指 90 天后收盘价高于今天（{_p(close)}）的可能性，不是涨幅；"
                  f"历史上任意一天 90 天后上涨的比例是 {p90['base']:.0%}。" + _tilt90(p90))
    md += _score_lines(r, probs)
    s, a = st.loc[key], st.loc["all"]
    md.append(f"- 历史上处于「{name}」的 {int(s['days'])} 天（{int(s['episodes'])} 段）：之后 180 天上涨占比 {s['up180']:.0%}、平均 {s['mean180']:+.0%}；"
              f"365 天上涨占比 {s['up365']:.0%}、平均 {s['mean365']:+.0%}（{int(s['ep365'])} 段）。全部日子分别为 {a['up180']:.0%} / {a['up365']:.0%}。")
    md += _dd_lines(r, ddp, near)
    if mig:
        md.append(f"- {migration.brief(mig)}明细见第 1 节。")
    if s["ep365"] < regime.MIN_EPISODES:
        md.append(f"- ⚠ 该状态历史上只有 {int(s['ep365'])} 段完整的一年后数据，统计参考价值有限。")
    else:
        md.append(f"- 注意：天数多不等于独立样本多，{int(s['ep365'])} 段行情才是实际的样本量；周期规律在 ETF 时代可能变化。")
    for n in r.notes:
        md.append(f"- {n}")
    return md


def _cycle_section(r: ScoreResult, states: pd.Series, st: pd.DataFrame) -> list[str]:
    row = r.layers.loc[r.date]
    key = states.iloc[-1]
    md = ["## 周期状态", "",
          f"周期层 **{row['C']:+.2f}**（≥ {regime.C_CHEAP} 低估，≤ {regime.C_EXPENSIVE} 偏贵）× 趋势层 **{row['T']:+.2f}**"
          f"（≥ {regime.T_UP} 向上，≤ {regime.T_DOWN} 向下）。进入某一档后，要回到阈值内 {regime.BAND} 以上才退出，"
          f"新状态连续 {regime.CONFIRM_DAYS} 天成立才切换，避免在阈值附近来回跳。"]
    prev = states.iloc[:-1][states.iloc[:-1] != key]
    if len(prev):
        since = states.index[states.index > prev.index[-1]][0]
        md.append(f"当前状态自 {since:%Y-%m-%d} 起已持续 {(r.date - since).days + 1} 天，之前是「{regime.STATES[prev.iloc[-1]][0]}」。"
                  if prev.iloc[-1] else "")
    md += ["", "状态如何变化："] + [f"- {x}" for x in _transitions(regime.state_frame(r.layers).loc[r.date])]
    md += ["", "各状态的历史表现（2015-07 起；只用当时数据判定状态）：", "",
           "| | 状态 | 段数 | 180 天后上涨占比 | 180 天平均涨跌 | 365 天后上涨占比 | 365 天平均涨跌 | 90 天内跌超 30% 的占比 |", "|---|---|---|---|---|---|---|---|"]
    for k in [*regime.STATE_ORDER, "all"]:
        x = st.loc[k]
        mark = "▶" if k == key else ""
        ep = "" if k == "all" else int(x["episodes"])
        md.append(f"| {mark} | {x['name']} | {ep} | {x['up180']:.0%} | {x['mean180']:+.0%} | {x['up365']:.0%} | {x['mean365']:+.0%} | {x['dd90_gt30']:.0%} |"
                  if np.isfinite(x["up365"]) else f"| {mark} | {x['name']} | {ep} | — | — | — | — | — |")
    return md + [""]


def _dd_text(ddp: list[dict]) -> str:
    return " / ".join(f"跌超 {x['thr']:.0%} 的概率 **{x['p']:.0%}**（历史平均 {x['base']:.0%}）" for x in ddp if x.get("p") is not None)


def _dd_context(ddp: list[dict], near: list[dict]) -> list[str]:
    """深跌概率的不确定性：参数区间 + 价格同样在平均成本附近的历史占比（日报与网页共用）。"""
    d20 = next((x for x in ddp if x["thr"] == 0.2 and x.get("p") is not None), None)
    if not d20:
        return []
    out = [f"这个概率很粗：因为历史上独立行情少，跌超 20% 的概率 90% 区间是 {d20['lo']:.0%}～{d20['hi']:.0%}，"
           "而且区间不包括「这次和以往不同」的风险。"]
    if near:
        parts = "；".join(f"{x['since']} 年起 {x['days']} 天（{x['episodes']} 段）里跌超 20% 占 **{x['gt20']:.0%}**、跌超 30% 占 {x['gt30']:.0%}" for x in near)
        txt = f"换个角度对照：价格跌到已实现价格（全网平均成本）的 {regime.NEAR_COST:g} 倍以下时，之后 90 天内——{parts}。"
        if min(x["gt20"] for x in near) > d20["hi"]:
            txt += "对照值高于模型区间，深跌风险宁可按对照值估计。"
        out.append(txt)
    return out


def _dd_lines(r: ScoreResult, ddp: list[dict], near: list[dict]) -> list[str]:
    """深跌风险：周期层 + 趋势层 → 逻辑回归的概率。"""
    if not any(x.get("p") is not None for x in ddp):
        return []
    row = r.layers.loc[r.date]
    bt = regime.DD_BACKTEST
    return [f"- 90 天内最大跌幅（相对今天收盘，看途中最低点）{_dd_text(ddp)}。由周期层（{row['C']:+.2f}）和趋势层（{row['T']:+.2f}）估计："
            "趋势向下时中途深跌明显更常见，估值越低越少见。"
            f"回测（2019 年起逐日样本外）技能分：跌超 20% {bt[0.2]['bss']:+.2f}（明显好于基准），跌超 30% {bt[0.3]['bss']:+.2f}（不显著）。"] + [f"- {x}" for x in _dd_context(ddp, near)[1:]]  # 区间已写在上面的风险档位里


def _risk_section(r: ScoreResult, close: float, vol: dict, dr: pd.DataFrame, ddp: list[dict], near: list[dict]) -> list[str]:
    bucket = regime.risk_bucket(r.layers.loc[r.date, "C"])
    bt = regime.DD_BACKTEST
    md = ["## 风险与波动", ""]
    if any(x.get("p") is not None for x in ddp):
        md += [f"未来 90 天内最大跌幅的概率（周期层 + 趋势层 → 逻辑回归，只用今天已知结果的历史，每天重新估计）：{_dd_text(ddp)}。"
               f"深跌风险的高 / 中 / 低按跌超 20% 的概率分：≥ {regime.DD_LEVELS[0][0]:.0%} 高，≥ {regime.DD_LEVELS[1][0]:.0%} 中，其余低。"
               f"回测技能分：跌超 20% {bt[0.2]['bss']:+.2f}（原来按周期层分档统计为 {bt[0.2]['old']:+.2f}），"
               f"跌超 30% {bt[0.3]['bss']:+.2f}（原来 {bt[0.3]['old']:+.2f}，两者与基准之差都不显著）。", ""]
        md += [f"- {x}" for x in _dd_context(ddp, near)] + [""]
    md += ["参考：按周期层分档的历史统计（不含趋势层；90 天内最大跌幅）：", "",
          "| | 周期层分档 | 最大跌幅中位数 | 最差一成的日子 | 跌超 20% 的占比 | 跌超 30% 的占比 |", "|---|---|---|---|---|---|"]
    for k, x in dr.iterrows():
        md.append(f"| {'▶' if k == bucket else ''} | {k} | {x['median']:+.0%} | {x['p10']:+.0%} | {x['gt20']:.0%} | {x['gt30']:.0%} |")
    md += ["", f"波动区间（{vol['source']}，年化 {vol['sigma_annual']:.0%}；近 30 天实现波动 {vol['rv30']:.0%}）：", "",
           "| 期限 | ±1σ 区间 | ±2σ 区间 | 历史上落在 ±1σ 内的占比 | ±2σ 内的占比 |", "|---|---|---|---|---|"]
    for x in vol["ranges"]:
        md.append(f"| {x['days']} 天 | {_p(x['lo1'])} ～ {_p(x['hi1'])} | {_p(x['lo2'])} ～ {_p(x['hi2'])} | {x['hit1']:.0%} | {x['hit2']:.0%} |")
    v30 = next((x for x in vol["ranges"] if x["days"] == 30), None)
    kl = r.structure.get("key_levels", {})
    if v30:
        inside = [c for c in kl.get("resistances", []) + kl.get("supports", []) if v30["lo1"] <= c["price"] <= v30["hi1"]]
        if inside:
            md.append("")
            md.append("30 天 ±1σ 区间内的关键位：" + "、".join(f"{_p(c['price'])}（{c['sources'][0]}）" for c in sorted(inside, key=lambda c: c["price"])))
    md.append("")
    md.append("BTC 有肥尾，±2σ 之外的大波动比正态分布更常见；DVOL 区间历史上校准良好，实现波动区间偏窄。")
    return md + [""]


def _prob_lines(probs: list[dict]) -> list[str]:
    md = ["| 期限 | 上涨概率 | 历史基准 | 回测（2019 年起逐日样本外） |", "|---|---|---|---|"]
    tilt = []
    for x in sorted(probs, key=lambda x: -x["h"]):
        bt = prob.BACKTEST.get(x["h"], {})
        ev = f"技能分 {bt['bss']:+.2f}，" + ("与基准差别不显著，只作参考" if not bt["significant"] else
                                               "明显好于基准" if bt["bss"] >= prob.CLEAR_BSS else "略好于基准，只作参考") if bt else "—"
        if x.get("p") is None:
            md.append(f"| {x['h']} 天 | — | — | {ev} |")
            continue
        md.append(f"| {x['h']} 天 | **{x['p']:.0%}** | {x['base']:.0%} | {ev} |")
        if x["h"] == 90 and bt:
            tilt.append("90 天上涨概率" + _tilt90(x))
    return md + [""] + [f"- {t}" for t in tilt] + [
        "- 上涨概率指到期时收盘价高于今天收盘价的可能性，不是涨幅。",
        "- 概率由综合分经逻辑回归换算（只用当天已知结果的历史，每天重新估计），取代原来按结论标签统计的命中率："
        "标签只有 5 档，偏空的日子大多被并进「中性」；按周期状态分格子统计在样本外反而更差（回测第 12 节）。"]


def _short_term(r: ScoreResult, probs: list[dict]) -> list[str]:
    row = r.layers.loc[r.date]
    md = ["## 方向概率与短期倾向（参考）", ""] + _prob_lines(probs) + ["",
          f"综合分 **{row['composite']:+.2f}** → {r.conclusion}，置信度{r.confidence}。综合分与未来涨跌的相关性：7 天约 0.05（无效），"
          "90 天约 0.4，365 天约 0.6——它本质上是周期定位，不是短线信号。", ""]
    md += _track_record(r)
    md += ["", "| 层 | 得分 | 权重 | 数据覆盖 |", "|---|---|---|---|"]
    for l, name in LAYERS.items():
        md.append(f"| {name} {l} | {_sc(row[l])} | {r.layer_weights.get(l, 0):.0%} | {row[f'{l}_coverage']:.0%} |")
    md += ["", f"权重版本：{r.weights_info.get('version', '')}（来自回测，详见 README）。标为「不计分」的子项不影响分数，只作参考展示。", ""]
    return md


def _shortpos_cell(sig: str, v: float | None) -> str:
    t = shortpos.tone(sig, v)
    if t is None:
        return "—"
    return f"{DOTS[t]} {shortpos.label(sig, v)}{shortpos.arrow(v)}"  # 箭头表示信号高低，颜色表示偏多 / 偏空


def _verdict(tone: int | None, ret: float) -> str:
    """到期回看：当时的偏向说对没有（无倾向的档不判断）。"""
    if tone is None:
        return ""
    if tone == 0:
        return "无倾向，不判断"
    side = "偏多" if tone > 0 else "偏空"
    return f"{side}，{'✓ 说对' if tone * ret > 0 else '✗ 说错'}"


def _shortpos_view(vals: dict | None, back: list[dict]) -> dict | None:
    """网页「短线位置」卡片的数据。"""
    if vals is None:
        return None
    def sig(s: str, v: float | None, ret: float | None = None) -> dict:
        t = shortpos.tier(v)
        x = {"key": s, "name": shortpos.SIGNALS[s], "value": v, "label": shortpos.label(s, v), "tone": shortpos.tone(s, v),
             "tier": int(t) if np.isfinite(t) else None, "arrow": shortpos.arrow(v)}
        if ret is not None:
            x["verdict"] = _verdict(x["tone"], ret)
        return x
    signals = []
    for s in shortpos.SIGNALS:
        x = sig(s, vals.get(s))
        if x["tone"] is not None:
            t = int(shortpos.tier(x["value"]))
            x["backtest"] = [{"h": h, "up": shortpos.BACKTEST[(s, h)]["up"][t], "base": shortpos.BACKTEST[(s, h)]["base"]}
                             for h in shortpos.SHADOW_H]
        signals.append(x)
    return {"tiers": len(shortpos.CUTS) + 1,
            "signals": signals,
            "lookback": [{"h": b["h"], "date": f"{b['date']:%Y-%m-%d}", "ret": b["ret"], "source": b["source"],
                          "close0": b.get("close0"), "close1": b.get("close1"),
                          "signals": [sig(s, b["vals"].get(s), b["ret"]) for s in shortpos.SIGNALS]} for b in back]}


def _shortpos_lines(vals: dict, back: list[dict]) -> list[str]:
    """短线位置（试用）：当天档位与 7 / 14 天前的回看。"""
    md = ["### 短线位置（试用，未经前向验证）", "",
          "| 信号 | 当前分位 | 档位 | 回测：该档 7 天后上涨占比 | 回测：该档 14 天后上涨占比 |", "|---|---|---|---|---|"]
    for sig, name in shortpos.SIGNALS.items():
        v = vals.get(sig)
        if v is None:
            md.append(f"| {name} | — | — | — | — |")
            continue
        t = int(shortpos.tier(v))
        cells = [f"{bt['up'][t]:.0%}（全部日子 {bt['base']:.0%}）" for bt in (shortpos.BACKTEST[(sig, h)] for h in shortpos.SHADOW_H)]
        md.append(f"| {name} | {np.floor(round(v * 100, 6)):.0f}% | {_shortpos_cell(sig, v)} | {' | '.join(cells)} |")  # 向下取整，与分档边界一致
    md.append("")
    if back:
        md += ["**到期回看**：拿 7 / 14 天前那天收盘时的档位，对照从那天收盘到今天收盘的实际涨跌，看当时的偏向说对没有"
               "（偏多看涨、偏空看跌）。单次对错接近抛硬币，要看第 9 节的累计成绩。", ""]
    for b in back:
        mark = {"on_time": "", "late": "（补记，不计入成绩）", "recomputed": "（回算：那天还没有存档，不计入成绩）"}[b["source"]]
        sigs = "；".join(f"{shortpos.SIGNALS[s]} {_shortpos_cell(s, b['vals'].get(s))}"
                        + (f"（{v}）" if (v := _verdict(shortpos.tone(s, b['vals'].get(s)), b['ret'])) else "")
                        for s in shortpos.SIGNALS)
        md.append(f"- {b['h']} 天前：{b['date']:%m-%d} 收盘 {_p(b['close0'])} → 今天 {b['date'] + pd.Timedelta(days=b['h']):%m-%d} 收盘 "
                  f"{_p(b['close1'])}，涨跌 **{b['ret']:+.1%}**。当时 {sigs}{mark}")
    md += ["- 档位分五档：↓↓ 很低、↓ 低、中、↑ 高、↑↑ 很高（按分位 20% / 40% / 60% / 80% 划分）；颜色是回测里该档之后的偏向："
           "🟢 偏多、🔴 偏空、⚪ 无明显倾向。",
           "- 短线动能：日线 RSI、30 天区间位置、近 14 天涨跌、偏离 50 日 EMA 在最近 3 年里的分位均值，越强之后越容易涨（动量，"
           "不是超买），效果集中在很强档；2022-10 以来效果减半、区间含 0。多空拥挤：全市场多空人数比、大户多空持仓比在最近 1 年里的分位均值，"
           "越拥挤之后越容易跌，近期依然成立。",
           "- 只是短线时机参考，不进综合分。两端档位与基准只差 5～15 个百分点，单次判断接近抛硬币；"
           "累计前向成绩见第 9 节，满一年后按事先定好的规则决定转正或撤下（回测第 14 节）。", ""]
    return md


def _view(store: Store, r: ScoreResult, stale: dict, bullets: dict, close: float, probs: list[dict]) -> dict:
    """网页用的结构化内容（存进 daily_reports.detail.view）：只放无法从历史分数重算的部分。"""
    d = r.date
    cw = load_weights()[0]
    comps = []
    for c in COMPONENTS:
        if c.key not in r.components:
            continue
        v = r.components.at[d, c.key]
        raw = r.raw[c.key].get(d, np.nan) if c.key in r.raw else np.nan
        comps.append({"key": c.key, "layer": c.layer, "label": c.label, "text": _raw_text(c.key, r, d, stale),
                      "zone": zone_text(c.key, v, raw), "tone": tone(v),
                      "score": None if not np.isfinite(v) else float(v), "weight": float(cw.get(c.key, c.weight)),
                      "off": OFF_REASONS.get(c.key)})
    kl = r.structure.get("key_levels", {})
    lv = lambda c: {"price": float(c["price"]), "distance_pct": float(c["distance_pct"]),  # noqa: E731
                    "score": float(c["score"]), "sources": list(c["sources"])}
    return {
        "close": close, "conclusion": r.conclusion, "confidence": r.confidence, "phase": r.phase,
        "notes": list(r.notes), "track_record": _track_record(r), "bullets": bullets, "components": comps,
        "key_levels": {"resistances": [lv(c) for c in kl.get("resistances", [])],
                       "supports": [lv(c) for c in kl.get("supports", [])]},
        "scenarios": [x[2:] if x.startswith("- ") else x for x in _scenarios(r, close)],
        "stale": [{"name": META.get(k, ("", k))[1], "date": f"{v:%Y-%m-%d}"} for k, v in sorted(stale.items())],
        "weights_version": r.weights_info.get("version", ""), "layer_weights": dict(r.layer_weights),
        "prob": [{"h": x["h"], "p": x.get("p"), "base": x.get("base")} for x in probs],
    }


def build(store: Store, r: ScoreResult) -> tuple[str, dict]:
    d = r.date
    ind = r.indicators.loc[d]
    row = r.layers.loc[d]
    close = float(r.structure["close"])
    stale = _stale(store, d)
    g = lambda k: ind.get(k, np.nan)  # noqa: E731
    md: list[str] = []
    md.append(f"# BTC 日报 {d:%Y-%m-%d}（UTC 收盘）")
    md.append("")
    md.append(f"收盘 **{_p(close)}**（Binance BTCUSDT）｜生成于 {utcnow():%Y-%m-%d %H:%M} UTC")
    md.append("")
    md.append(f"*{READING}*")
    md.append("")
    states, st = _states(r)
    vol = regime.vol_ranges(r.indicators, r.indicators["price"], d, close)
    from btc_analyze.backtest import EVAL_START
    dr = regime.drawdown_risk(r.layers["C"].iloc[:-1].loc[EVAL_START:], r.indicators["price"])
    probs = prob.up_probability(r.layers["composite"], r.indicators["price"], d, EVAL_START)
    # 先存档当天的预测（只记第一次），再统计截至当天的前向成绩
    forward.record(store, d, probs, float(row["composite"]), r.conclusion, r.weights_info.get("version", ""))
    fwd = forward.evaluate(store, r.indicators["price"], d)
    try:  # 影子预测出错不影响日报
        ohlc = shortmove.load_ohlc(store)
        forward.record_shadow(store, d, shortmove.shadow_probs(ohlc, r.indicators, d))
        shadow = forward.evaluate_shadow(store, ohlc, d)
    except Exception:  # noqa: BLE001
        log.exception("影子预测失败")
        shadow = None
    try:  # 短线位置（试用）出错不影响日报
        ohlc = shortmove.load_ohlc(store)
        spos_vals = shortpos.values(ohlc, r.indicators, d)
        forward.record_shortpos(store, d, spos_vals)
        spos_back = forward.shortpos_lookback(store, ohlc, r.indicators, d)
        spos = forward.evaluate_shortpos(store, ohlc["close"], d)
    except Exception:  # noqa: BLE001
        log.exception("短线位置记录失败")
        spos_vals, spos_back, spos = None, [], None
    ddp = regime.drawdown_probability(r.layers, r.indicators["price"], d, EVAL_START)
    forward.record_dd(store, d, ddp, float(row["C"]), float(row["T"]))
    try:  # 旧版对照出错不影响日报
        old = layer_scores(r.components, {**load_weights()[0], **LEGACY_WEIGHTS}, r.layer_weights)
        forward.record_legacy(store, d, prob.up_probability(old["composite"], r.indicators["price"], d, EVAL_START),
                              regime.drawdown_probability(old, r.indicators["price"], d, EVAL_START),
                              r.weights_info.get("version", ""))
        legacy = forward.evaluate_legacy(store, r.indicators["price"], d)
    except Exception:  # noqa: BLE001
        log.exception("旧版对照失败")
        legacy = None
    dd_ev = forward.evaluate_dd(store, r.indicators["price"], d)
    near = regime.near_cost_stats(r.indicators, r.indicators["price"], d)
    try:  # 迁移提示出错不影响日报
        mig = migration.assess(r)
    except Exception:  # noqa: BLE001
        log.exception("钱包迁移提示失败")
        mig = None
    md += _headline(r, close, states, st, vol, dr, probs, ddp, near, mig)
    md.append("")
    md += _cycle_section(r, states, st)
    md += _risk_section(r, close, vol, dr, ddp, near)
    md += [forward.dd_brief(dd_ev), ""]
    md += _short_term(r, probs)
    if spos_vals is not None:
        md += _shortpos_lines(spos_vals, spos_back)
    md += [forward.brief(fwd), ""]
    md.append("---")
    md.append("")
    md.append("以下为明细。")
    md.append("")
    md.append(COLOR_LEGEND)
    md.append("")

    # 1. 周期层
    md.append(f"## 1. 周期层（得分 {_sc(row['C'])}）")
    i0 = len(md)
    md.append(f"- 距 {int(g('halving_cycle')) if np.isfinite(g('halving_cycle')) else ''} 年减半 {fmt('days_since_halving', g('days_since_halving'))} 天（第 {fmt('months_since_halving', g('months_since_halving'))} 个月）；"
              f"距历史高点 {fmt('ath', g('ath'))} 已 {fmt('days_since_ath', g('days_since_ath'))} 天，回撤 {fmt('drawdown_from_ath', g('drawdown_from_ath'))}")
    cyc = _cycle_detail(r, close, stale)
    md += _path_lines(cyc["mvrv"])
    md.append("- 价格 vs 成本线：" + "；".join(f"{x['label']} {_p(x['value'])}（{x['dist'] * 100:+.1f}%）" for x in cyc["cost"]))
    if cd := cyc["chips"]:
        note = "（数据不足 7 天，暂按已有天数平均）" if cd["days"] < 7 else ""
        md.append(f"- 筹码集中度 ±5%：{cd['now']:.2f}%，7 日均 {cd['avg7']:.2f}%{note}")
    bullets = {"C": [x[2:] for x in md[i0:] if x.startswith("- ")]}
    md.append("")
    md += _component_table("C", r, stale)
    md.append("")
    if mig:
        md += migration.section(mig)

    # 2. 趋势层
    lv = r.structure["levels"]
    md.append(f"## 2. 趋势层（得分 {_sc(row['T'])}）")
    i0 = len(md)
    md.append(f"- 均线：200 日均线 {_p(g('ma_200d'))}，牛市支撑带 20 周 SMA {_p(g('sma_20w'))} / 21 周 EMA {_p(g('ema_21w'))}，200 周均线 {_p(g('wma_200'))}")
    bullets["T"] = [x[2:] for x in md[i0:] if x.startswith("- ")]
    md.append("")
    md += _component_table("T", r, stale)
    md.append("")

    # 3. 结构层
    md.append(f"## 3. 结构层（得分 {_sc(row['S'])}）")
    i0 = len(md)
    for level in ("1w", "1d", "4h"):
        st = lv.get(level)
        if not st or "last_zs" not in st:
            continue
        z = st["last_zs"]
        sig = st.get("recent_signals", [])
        last_sig = f"；最近买卖点 {sig[-1]['kind']} {_p(sig[-1]['price'])}（{str(sig[-1]['time'])[:10]}）" if sig else ""
        md.append(f"- 缠论（{LEVEL_NAMES[level]}）：中枢 [{_p(z['zd'])}, {_p(z['zg'])}]，现价在{st['position']}，{st['trend']}{last_sig}")
    for level in ("1w", "1d", "4h"):
        counts = r.structure.get("waves", {}).get(level, [])
        if not counts:
            continue
        for i, c in enumerate(counts):
            pts = " ".join(f"{p['label']}:{_p(p['price'])}" for p in c["points"])
            inval = f"，失效价 {_p(c['invalidation'])}" if c.get("invalidation") else ""
            md.append(f"- 波浪（{LEVEL_NAMES[level]}{'主计数' if i == 0 else '备选'}）：{c['position']}（{pts}{inval}）")
    bullets["S"] = [x[2:] for x in md[i0:] if x.startswith("- ")]
    md.append("")
    md += _component_table("S", r, stale)
    md.append("")

    # 4. 资金情绪层
    md.append(f"## 4. 资金情绪层（得分 {_sc(row['F'])}）")
    i0 = len(md)
    # 指标表里的值在数据源滞后时会被向前填充，最近一个交易日的流向直接读原始数据
    last = store.con.execute("SELECT ts, value FROM series WHERE source='bgeometrics' AND metric='etf-flow-btc' "
                             "AND ts <= ? ORDER BY ts DESC LIMIT 1", [d]).fetchone()
    if last:
        f30, p30, tot = g("etf_flow_30d_btc"), g("etf_flow_30d_pct"), g("etf_btc_total")
        head = f"- 美国现货 ETF（数据截至 {pd.Timestamp(last[0]):%m-%d}）：当日净流入 {last[1]:+,.0f} BTC"
        md.append(head + (f"；30 日累计 {f30:+,.0f} BTC（占持仓 {p30:+.1f}%）；总持仓 {tot:,.0f} BTC。"
                          "回测：2024 年以来该子项与未来 90 天涨跌负相关、不显著，暂不计分" if np.isfinite(f30) else ""))
    else:
        md.append("- 美国现货 ETF：暂无数据。")
    bullets["F"] = [x[2:] for x in md[i0:] if x.startswith("- ")]
    md.append("")
    md += _component_table("F", r, stale)
    md.append("")

    # 5. 关键位
    kl = r.structure.get("key_levels", {})
    md.append("## 5. 关键位")
    md.append("| | 价位 | 距现价 | 分数 | 来源 |")
    md.append("|---|---|---|---|---|")
    for i, c in enumerate(kl.get("resistances", [])):
        md.append(f"| R{i + 1} | {_p(c['price'])} | {c['distance_pct']:+.1f}% | {c['score']:g} | {'、'.join(c['sources'][:4])} |")
    for i, c in enumerate(kl.get("supports", [])):
        md.append(f"| S{i + 1} | {_p(c['price'])} | {c['distance_pct']:+.1f}% | {c['score']:g} | {'、'.join(c['sources'][:4])} |")
    md.append("")

    md.append("## 6. 情景")
    md += _scenarios(r, close)
    md.append("")
    md.append("## 7. 风险事件")
    md.append("- 未接入经济日历（FOMC、CPI 等），请自行查看。")
    md.append("")
    md.append("## 8. 判断复盘")
    md += _review(store, r, close)
    md.append("")
    md += forward.section(fwd)
    md += forward.dd_section(dd_ev)
    if legacy is not None:
        md += forward.legacy_section(legacy)
    if shadow is not None:
        md += forward.shadow_section(shadow)
    if spos is not None:
        md += forward.shortpos_section(spos)
    if stale:
        md.append("---")
        md.append("数据滞后（最新值早于报告日 2 天以上，已沿用最近值）：" + "、".join(f"{META.get(k, ('', k))[1]}（{v:%m-%d}）" for k, v in sorted(stale.items())))
        md.append("")
    md += _appendix()
    md += _glossary()
    md.append("*本报告由规则自动生成，用于记录与复盘，不构成投资建议。*")
    text = "\n".join(md)

    detail = {
        "components": {k: (None if not np.isfinite(v) else float(v)) for k, v in r.components.loc[d].items()},
        "texts": r.latest_text, "notes": r.notes,
        "coverage": {l: float(row[f"{l}_coverage"]) for l in LAYERS},
        "vol": {k: v for k, v in vol.items() if k != "ranges"} | {"ranges": vol.get("ranges", [])},
        "view": _view(store, r, stale, bullets, close, probs) | {
            "shortpos": _shortpos_view(spos_vals, spos_back), "migration": mig, "cycle": cyc,
            "dd": [{"thr": x["thr"], "lo": x.get("lo"), "hi": x.get("hi")} for x in ddp], "dd_context": _dd_context(ddp, near)},
    }
    rec = {
        "data_date": d.date(), "generated_at": utcnow(), "close": close, "composite": float(row["composite"]),
        "c": float(row["C"]), "t": float(row["T"]), "s": float(row["S"]), "f": float(row["F"]),
        "conclusion": r.conclusion, "confidence": r.confidence, "phase": r.phase,
        "state": regime.STATES[states.iloc[-1]][0] if states.iloc[-1] else None,
        "detail": json.dumps(detail, ensure_ascii=False), "markdown": text,
    }
    return text, rec
