"""打分与合成（框架文档第 4 节）：子项 → 四层得分 → 综合分 → 结论、置信度、市场阶段。

- 层得分 = 该层已有子项的加权平均（缺数据的子项不参与，同时记录覆盖率）；
- 综合分 = Σ 层得分 × 层权重（weights.json 里的 P5 权重 C 60% / T 20% / S 10% / F 10%；删掉该文件恢复初始的 30 / 30 / 20 / 20；
  缺层时按剩余权重归一）；
- 历史上每一天的分数都只用当天能看到的数据：指标本身无未来函数，结构子项逐日前推重算（周线只用已收盘的周 K）。
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from btc_analyze.scoring.components import (
    BY_KEY, COMPONENTS, LAYER_WEIGHTS, LAYERS, STRUCT_KEYS, features_from_structure, indicator_components,
)
from btc_analyze.storage import Store

log = logging.getLogger(__name__)

# 2026-12-27 换成 MVRV 路径引力之前的子项权重，只用来算旧版概率作影子对照（forward.record_legacy）
LEGACY_WEIGHTS = {"mvrv_path": 0.0, "mvrv_overlay": 0.5}

WEIGHTS_FILE = Path(__file__).with_name("weights.json")


def load_weights() -> tuple[dict, dict, dict]:
    """返回 (子项权重, 层权重, 说明)。weights.json 不存在时用框架初始权重（components.py）。"""
    if not WEIGHTS_FILE.exists():
        return {}, dict(LAYER_WEIGHTS), {"version": "initial", "note": "框架文档 4.2 初始权重"}
    w = json.loads(WEIGHTS_FILE.read_text(encoding="utf-8"))
    lw = {**LAYER_WEIGHTS, **w.get("layer_weights", {})}
    return w.get("component_weights", {}), lw, {"version": w.get("version", ""), "note": w.get("note", "")}


CONCLUSIONS = [(1.0, "偏多"), (0.3, "略偏多"), (-0.3, "中性 / 震荡"), (-1.0, "略偏空"), (-np.inf, "偏空")]
FFILL_LIMIT = 10          # 数据源滞后时最多沿用 10 天前的值
STRUCT_HISTORY_START = "2016-01-01"  # 周线、日线 K 线在 2017-08 之前由 Coinbase 补齐


def conclusion(x: float) -> str:
    if not np.isfinite(x):
        return "数据不足"
    return next(name for th, name in CONCLUSIONS if x >= th)


def load_indicators(store: Store) -> pd.DataFrame:
    df = store.con.execute("SELECT date, name, value FROM indicators").df()
    wide = df.pivot(index="date", columns="name", values="value")
    wide.index = pd.DatetimeIndex(wide.index)
    wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="D"))
    return wide.ffill(limit=FFILL_LIMIT)


def layer_scores(comp: pd.DataFrame, comp_weights: dict | None = None, layer_weights: dict | None = None) -> pd.DataFrame:
    """comp_weights / layer_weights 缺省时用 COMPONENTS 与 LAYER_WEIGHTS 中的权重；权重为 0 的子项不参与。"""
    comp_weights = comp_weights or {}
    out = {}
    for layer in LAYERS:
        keys = [c.key for c in COMPONENTS if c.layer == layer and c.key in comp and comp_weights.get(c.key, c.weight) > 0]
        w = pd.Series({k: comp_weights.get(k, BY_KEY[k].weight) for k in keys}, dtype=float)
        if not keys:
            out[layer] = pd.Series(np.nan, index=comp.index)
            out[f"{layer}_coverage"] = pd.Series(0.0, index=comp.index)
            continue
        vals = comp[keys]
        wsum = vals.notna().mul(w).sum(axis=1)
        out[layer] = vals.fillna(0).mul(w).sum(axis=1) / wsum.replace(0, np.nan)
        out[f"{layer}_coverage"] = wsum / w.sum()
    df = pd.DataFrame(out)
    lw = pd.Series(layer_weights or LAYER_WEIGHTS)
    avail = df[list(LAYERS)].notna()
    df["composite"] = df[list(LAYERS)].fillna(0).mul(lw).sum(axis=1) / avail.mul(lw).sum(axis=1).replace(0, np.nan)
    return df


CONF_SIDE = 0.3  # 统计置信度时按综合分方向分组：≥ +0.3（略偏多及以上）与其余
CONF_REASONS = {"高": "周期、趋势、结构层中有效的几层方向一致", "中": "各层方向不完全一致",
                "低": "周期层与趋势层方向相反"}


def confidence_level(c: float, t: float, s: float) -> str:
    """框架 4.3 的置信度档位，只看层得分：周期层与趋势层明显冲突 → 低；|得分| ≥ 0.3 的层有两层以上且方向一致 → 高。"""
    if np.isfinite(c) and np.isfinite(t) and c * t < 0 and abs(c) >= 0.5 and abs(t) >= 0.5:
        return "低"
    signs = {np.sign(x) for x in (c, t, s) if np.isfinite(x) and abs(x) >= 0.3}
    n = sum(1 for x in (c, t, s) if np.isfinite(x) and abs(x) >= 0.3)
    return "高" if n >= 2 and len(signs) == 1 else "中"


def confidence_series(layers: pd.DataFrame) -> pd.Series:
    return pd.Series([confidence_level(c, t, s) for c, t, s in layers[["C", "T", "S"]].to_numpy()], index=layers.index)


def confidence(row: pd.Series, comp: pd.Series) -> tuple[str, list[str]]:
    """框架 4.3：各层方向一致 → 高；周期层与趋势层冲突 → 低并等待结构确认；高级别优先。"""
    notes = []
    c, t = row.get("C", np.nan), row.get("T", np.nan)
    level = confidence_level(c, t, row.get("S", np.nan))
    if level == "低":
        if c > 0:
            notes.append("周期层偏低估而趋势仍向下：按框架规则等待结构确认（日线 / 周线一买、二买，或收复 200 日均线）。"
                         "P5 回测：2015 年以来 5 次此类情形，等到趋势层转正时价格多数已高出 8%～57%，但避开了期间最多 -33% 的回撤")
        else:
            notes.append("周期层偏高估而趋势仍向上：上涨可能延续，但要盯紧顶背离与卖点")
    weekly_down = (comp.get("dow_1w", 0) or 0) < 0 or (comp.get("chan_1w", 0) or 0) < 0
    daily_buy = (comp.get("sig_1d", 0) or 0) > 0 or (comp.get("div_1d", 0) or 0) > 0
    if weekly_down and daily_buy:
        notes.append("周线结构向下：日线的买点 / 底背驰只按反弹看待，不视为反转")
    weekly_up = (comp.get("dow_1w", 0) or 0) > 0 or (comp.get("chan_1w", 0) or 0) > 0
    daily_sell = (comp.get("sig_1d", 0) or 0) < 0 or (comp.get("div_1d", 0) or 0) < 0
    if weekly_up and daily_sell:
        notes.append("周线结构向上：日线的卖点 / 顶背驰只按回调看待")
    if np.isfinite(row.get("F", np.nan)) and abs(row["F"]) >= 1 and np.isfinite(row["composite"]) and np.sign(row["F"]) != np.sign(row["composite"]):
        notes.append("资金情绪层与综合方向相反：只作择时与风险提示，不改变结论")
    return level, notes


def phase(ind: pd.Series, row: pd.Series) -> str:
    """框架 4.4 市场阶段，按优先级判断。"""
    g = lambda k: ind.get(k, np.nan)  # noqa: E731
    price, rp, ma200, wma = g("price"), g("realized_price"), g("ma_200d"), g("wma_200")
    band = g("bull_band_position")
    c, t = row.get("C", np.nan), row.get("T", np.nan)
    hot = (g("funding_rate_7d_avg") or 0) > 0.0003 or (g("basis_quarter_annualized") or 0) > 0.15
    if (np.isfinite(c) and c <= -1.0) or g("pi_cycle_ratio") >= 0.95 or (np.isfinite(c) and c <= -0.6 and hot):
        return "牛市末期 / 派发"
    bottom = (g("mvrv") < 1.0 or price < rp or price < wma * 1.1) and (
        g("fear_greed") <= 25 or g("funding_rate_7d_avg") < 0 or g("nupl") < 0)
    if bottom:
        return "熊市底部区域（趋势仍向下）" if np.isfinite(t) and t < 0 else "熊市底部 / 吸筹"
    if price < ma200 and band == -1:
        return "熊市下跌"
    if price > ma200 and band >= 0:
        if np.isfinite(c) and c >= 0.5:
            return "牛市初期"
        return "牛市中期"
    return "过渡 / 震荡"


# ---------------- 结构子项的历史（逐日前推） ----------------

def structure_history(store: Store, dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    """对每个日期 d，只用 d 收盘前已完成的周 K / 日 K 计算结构子项，返回 (分数, 判定说明)。"""
    from btc_analyze.structure import level_state, load_bars, wave_counts

    wk, dy = load_bars(store, "1w"), load_bars(store, "1d")
    rows, texts = {}, {}
    t0 = time.time()
    for d in dates:
        summary = {"levels": {}, "waves": {}}
        for level, bars in (("1w", wk[wk.index + pd.Timedelta(days=7) <= d + pd.Timedelta(days=1)]), ("1d", dy[dy.index <= d])):
            if len(bars) < 30:
                continue
            _, st, bis_df = level_state(bars)
            summary["levels"][level] = st
            summary["waves"][level] = wave_counts(bis_df, st, float(bars["close"].iloc[-1]))
        rows[d], texts[d] = features_from_structure(summary, d)
    if len(dates):
        log.info("结构子项历史：%d 天，用时 %.0fs", len(dates), time.time() - t0)
    return pd.DataFrame.from_dict(rows, orient="index"), pd.DataFrame.from_dict(texts, orient="index")


def structure_texts(store: Store, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """结构子项的历史判定说明（日期 × 子项），增量计算并缓存在 score_struct_text 表。只有网页的子项详情用到。"""
    cached = store.load_struct_text()
    want = dates[dates >= STRUCT_HISTORY_START]
    missing = want.difference(cached.index)
    if len(missing):
        new = structure_history(store, missing)[1]
        store.append_struct_text(new)
        cached = pd.concat([cached, new])
    return cached.reindex(dates)


@dataclass
class ScoreResult:
    date: pd.Timestamp
    components: pd.DataFrame     # 全历史子项分数（日期 × 子项）
    raw: pd.DataFrame            # 指标类子项的原始值
    layers: pd.DataFrame         # 全历史层得分、覆盖率、综合分
    indicators: pd.DataFrame     # 指标宽表
    latest_text: dict            # 当日结构子项的说明
    confidence: str
    notes: list[str]
    phase: str
    conclusion: str
    structure: dict              # 当日结构摘要
    layer_weights: dict          # 使用的层权重
    weights_info: dict           # 权重版本与说明


def compute_scores(store: Store, structure_summary: dict) -> ScoreResult:
    ind = load_indicators(store)
    ind = ind[ind["price"].notna()] if "price" in ind else ind
    comp, raw = indicator_components(ind)

    # 结构子项：历史部分增量计算并缓存在 score_struct_history 表
    cached = store.load_struct_history()
    date = pd.Timestamp(structure_summary["as_of_bar"])
    want = ind.index[(ind.index >= STRUCT_HISTORY_START) & (ind.index < date)]
    missing = want.difference(cached.index) if not cached.empty else want
    if len(missing):
        new, texts = structure_history(store, missing)
        store.append_struct_history(new)
        store.append_struct_text(texts)
        cached = pd.concat([cached, new]) if not cached.empty else new
    hist = cached.reindex(columns=STRUCT_KEYS)

    # 当天用完整的结构摘要（含 4 小时）
    today_sc, today_txt = features_from_structure(structure_summary, date)
    hist.loc[date] = pd.Series(today_sc)
    comp = comp.join(hist.sort_index(), how="left")
    comp = comp.loc[:date]
    cw, lw, winfo = load_weights()
    layers = layer_scores(comp, cw, lw)

    row = layers.loc[date]
    level, notes = confidence(row, comp.loc[date])
    ph = phase(ind.loc[date], row)
    return ScoreResult(
        date=date, components=comp, raw=raw.loc[:date], layers=layers, indicators=ind.loc[:date],
        latest_text=today_txt, confidence=level, notes=notes, phase=ph,
        conclusion=conclusion(row["composite"]), structure=structure_summary,
        layer_weights=lw, weights_info=winfo,
    )
