"""Text views of computed indicators for the CLI."""

from __future__ import annotations

import pandas as pd

from btc_analyze.indicators import halving
from btc_analyze.indicators.meta import CATEGORIES, META, fmt


def latest_table(daily: pd.DataFrame, on: pd.Timestamp | None = None) -> str:
    """每个指标在 on（默认最新一天）当天或之前最近一个有值的日期的值。"""
    data = daily if on is None else daily.loc[:on]
    lines = []
    asof = data.index.max()
    lines.append(f"指标截至 {asof:%Y-%m-%d}（UTC 日线）；日期列不同的表示该数据源更新较慢")
    for cat in CATEGORIES:
        names = [n for n, m in META.items() if m[0] == cat and n in data.columns]
        if not names:
            continue
        lines.append(f"\n[{cat}]")
        for n in names:
            s = data[n].dropna()
            if s.empty:
                lines.append(f"  {META[n][1]:<34} {'—':>14}")
                continue
            d = s.index[-1]
            stale = "" if d == asof else f"  ({d:%Y-%m-%d})"
            lines.append(f"  {META[n][1]:<34} {fmt(n, s.iloc[-1]):>14}{stale}")
    return "\n".join(lines)


def overlay_text(overlay: pd.DataFrame) -> str:
    lines = ["\n[MVRV 减半叠加]"]
    for unit, label, step_label in (("month_last", "v2 按月（月末值）", "月"), ("month_mean", "v2 按月（月均值）", "月"), ("day", "v1 按天", "天")):
        s = halving.summary(overlay, unit)
        if not s:
            continue
        lines.append(
            f"  {label}：本轮（{s['cycle']}）减半后第 {s['offset']} {step_label}，MVRV = {s['value']:.3f}；"
            f"历史同期均值 {s['history_mean']:.3f}，差 {s['diff_vs_history_mean']:+.3f}"
        )
        for h in s["history"]:
            same = "—" if h["value_at_offset"] is None else f"{h['value_at_offset']:.3f}"
            changes = "，".join(
                f"{k.split('_')[1]}{'月' if unit != 'day' else '个月'}后 {'—' if v is None else f'{v:+.3f}'}"
                for k, v in h.items() if k.startswith("change_")
            )
            lines.append(f"    {h['cycle']} 轮同期 {same}；之后变化：{changes}")
    return "\n".join(lines)
