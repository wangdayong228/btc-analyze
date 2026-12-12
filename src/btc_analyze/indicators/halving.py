"""MVRV halving overlay (LookNode 减半后的 MVRV 叠加指标 v1 / v2).

Each cycle runs from one halving to the next. v1 aligns cycles by days since the halving,
v2 by months since the halving (LookNode does not say whether a month is its mean or its
last value, so both are kept: month_mean and month_last).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from btc_analyze.indicators.onchain import HALVINGS

UNITS = ("day", "month_mean", "month_last")


def overlay(series: pd.Series) -> pd.DataFrame:
    """Long table: unit, cycle (halving year), offset (days or months since halving), value."""
    rows = []
    s = series.dropna()
    for i, start in enumerate(HALVINGS):
        end = HALVINGS[i + 1] if i + 1 < len(HALVINGS) else None
        seg = s[(s.index >= start) & ((s.index < end) if end is not None else True)]
        if seg.empty:
            continue
        days = (seg.index - start).days
        rows.append(pd.DataFrame({"unit": "day", "cycle": start.year, "offset": days, "value": seg.to_numpy()}))
        months = np.floor(days / 30.44).astype(int)
        grouped = seg.groupby(months)
        for unit, agg in (("month_mean", grouped.mean()), ("month_last", grouped.last())):
            rows.append(pd.DataFrame({"unit": unit, "cycle": start.year, "offset": agg.index, "value": agg.to_numpy()}))
    if not rows:
        return pd.DataFrame(columns=["unit", "cycle", "offset", "value"])
    return pd.concat(rows, ignore_index=True)


def summary(table: pd.DataFrame, unit: str = "month_last", horizons=(3, 6, 12)) -> dict:
    """本轮当前位置，与历史各轮同一时点的值，以及历史各轮在该时点之后的变化。
    horizons 的单位与 unit 一致（月；unit=day 时自动换算成天）。"""
    t = table[table["unit"] == unit]
    if t.empty:
        return {}
    current_cycle = int(t["cycle"].max())
    cur = t[t["cycle"] == current_cycle].sort_values("offset")
    offset = int(cur["offset"].iloc[-1])
    value = float(cur["value"].iloc[-1])
    step = 30 if unit == "day" else 1
    history = []
    for cycle, g in t[t["cycle"] < current_cycle].groupby("cycle"):
        g = g.set_index("offset")["value"]
        same = g.get(offset)
        row = {"cycle": int(cycle), "value_at_offset": None if same is None else float(same)}
        for h in horizons:
            later = g.get(offset + h * step)
            row[f"change_{h}"] = None if same is None or later is None else float(later - same)
        history.append(row)
    hist_vals = [h["value_at_offset"] for h in history if h["value_at_offset"] is not None]
    return {
        "unit": unit,
        "cycle": current_cycle,
        "offset": offset,
        "value": value,
        "history": history,
        "history_mean": float(np.mean(hist_vals)) if hist_vals else None,
        "diff_vs_history_mean": value - float(np.mean(hist_vals)) if hist_vals else None,
    }
