"""导出网页数据到 data/site/。

- index.json：元数据（日期范围、存档日期、状态定义、阈值、子项与权重）
- history.json：逐日序列（价格、DVOL、四层得分、综合分、子项分数），列式存储
- detail.json：逐日的子项原始值、判定依据和结构说明（EVAL_START 起），点开子项详情或查看没有存档日报的日子时才加载
- reports/<日期>.json：存档日报（结论、结构化内容、Markdown 原文）
- index.json 的 forward：前向验证记录（每天第一次给出的上涨概率、深跌概率），打分在浏览器里按所选日期计算
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from btc_analyze import config, forward, migration
from btc_analyze.backtest import EVAL_START
from btc_analyze.glossary import GLOSSARY
from btc_analyze.indicators.meta import META
from btc_analyze.report import RAW_INDICATOR
from btc_analyze.scoring import (
    CONCLUSIONS, CONF_REASONS, CONF_SIDE, explain, load_indicators, load_weights, prob, regime, structure_texts,
)
from btc_analyze.scoring.components import (
    C_PCT, COMPONENTS, LAYERS, OFF_REASONS, PATH_AHEAD, STRUCT_KEYS, indicator_components, mvrv_path, path_rms, pct_rank,
)
from btc_analyze.storage import Store, utcnow

SITE_DIR = config.DATA_DIR / "site"


def _num(x, nd: int = 4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return None
    return round(float(x), nd)


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str), encoding="utf-8")
    os.replace(tmp, path)  # 原子替换，服务读取时不会读到半个文件


def _sig(s: pd.Series, digits: int = 5) -> list:
    """保留有效数字：各指标的量级差别很大。要拿来互相比较的数（aux）多留几位，免得很接近的两个数变成相等。"""
    return [float(f"{v:.{digits}g}") if math.isfinite(v) else None for v in s.to_numpy(dtype=float)]


def _detail(store: Store, ind: pd.DataFrame, end: pd.Timestamp) -> dict:
    """子项详情的逐日数据。计算口径与打分完全相同（同样先去掉没有价格的日子）。"""
    days = pd.date_range(EVAL_START, end, freq="D")
    ind = ind[ind["price"].notna()]
    raw = indicator_components(ind)[1]
    path = mvrv_path(ind["mvrv"])
    aux = {
        **{f"pct_{k}": pct_rank(ind[k]) for k in C_PCT if k in ind},
        **{k: ind[k] for k in ("price", "realized_price", "cvdd", "balanced_price", "ma_200d", "sma_20w", "ema_21w", "mvrv") if k in ind},
        "ma_200d_prev": ind["ma_200d"].shift(20),
        "path_ref": path["ref"], "path_ref_next": path["ref_next"], "path_rms": path_rms(path["total"]),
    }
    texts = structure_texts(store, days)
    struct = {}
    for k in STRUCT_KEYS:
        if k in texts:  # 同一句话会连续出现很多天，存成「文字表 + 序号」
            codes, words = pd.factorize(texts[k])
            struct[k] = {"words": list(words), "i": [int(c) if c >= 0 else None for c in codes]}
    return {"start": f"{EVAL_START:%Y-%m-%d}", "end": f"{end:%Y-%m-%d}",
            "raw": {k: _sig(raw[k].reindex(days)) for k in raw}, "aux": {k: _sig(v.reindex(days), 8) for k, v in aux.items()},
            "struct": struct}


def export(store: Store, site_dir: Path = SITE_DIR) -> dict:
    sc = store.con.execute("SELECT date, key, value FROM scores").df()
    if sc.empty:
        raise RuntimeError("还没有历史分数，先运行 report")
    wide = sc.pivot(index="date", columns="key", values="value")
    wide.index = pd.DatetimeIndex(wide.index)
    ind = load_indicators(store)
    start, end = wide.index.min(), wide.index.max()
    days = pd.date_range(start, end, freq="D")
    wide = wide.reindex(days)
    price = ind["price"].reindex(days).ffill()
    dvol = (ind["dvol"] / 100).reindex(days) if "dvol" in ind else pd.Series(np.nan, index=days)

    def col(s: pd.Series, nd: int) -> list:
        return [_num(v, nd) for v in s.to_numpy()]

    history = {
        "start": f"{start:%Y-%m-%d}", "end": f"{end:%Y-%m-%d}",
        "price": col(price, 2), "dvol": col(dvol, 4),
        "layers": {k: col(wide[k], 3) for k in ("C", "T", "S", "F", "composite") if k in wide},
        "components": {c.key: col(wide[c.key], 2) for c in COMPONENTS if c.key in wide},
    }

    reps = store.con.execute(
        "SELECT data_date, generated_at, close, composite, c, t, s, f, conclusion, confidence, phase, state, detail, markdown "
        "FROM daily_reports ORDER BY data_date").df()
    report_dates = []
    for _, r in reps.iterrows():
        d = pd.Timestamp(r["data_date"])
        detail = json.loads(r["detail"]) if r["detail"] else {}
        _write(site_dir / "reports" / f"{d:%Y-%m-%d}.json", {
            "date": f"{d:%Y-%m-%d}", "generated_at": f"{pd.Timestamp(r['generated_at']):%Y-%m-%d %H:%M} UTC",
            "close": _num(r["close"], 2), "composite": _num(r["composite"]), "conclusion": r["conclusion"],
            "confidence": r["confidence"], "phase": r["phase"], "state": r["state"],
            "view": detail.get("view"), "vol": detail.get("vol"), "markdown": r["markdown"],
        })
        report_dates.append(f"{d:%Y-%m-%d}")

    cw, lw, winfo = load_weights()
    index = {
        "generated_at": f"{utcnow():%Y-%m-%d %H:%M} UTC",
        "start": history["start"], "end": history["end"], "eval_start": f"{EVAL_START:%Y-%m-%d}",
        "report_dates": report_dates,
        "states": [{"key": k, "name": v[0], "desc": v[1]} for k, v in regime.STATES.items()],
        "thresholds": {"c_cheap": regime.C_CHEAP, "c_expensive": regime.C_EXPENSIVE, "t_up": regime.T_UP,
                       "t_down": regime.T_DOWN, "band": regime.BAND, "confirm_days": regime.CONFIRM_DAYS,
                       "min_episodes": regime.MIN_EPISODES},
        "risk_bins": regime.RISK_BINS[1:-1], "risk_labels": regime.RISK_LABELS,
        "drawdown": {"h": regime.DD_H, "thresholds": list(regime.DD_THRESHOLDS), "levels": [list(x) for x in regime.DD_LEVELS],
                     "backtest": {str(k): v for k, v in regime.DD_BACKTEST.items()}},
        "conclusions": [[(-1e9 if not math.isfinite(th) else th), name] for th, name in CONCLUSIONS],
        "layers": [{"key": k, "name": v, "weight": lw.get(k)} for k, v in LAYERS.items()],
        "components": [{"key": c.key, "layer": c.layer, "label": c.label, "weight": float(cw.get(c.key, c.weight)),
                        "rule": c.rule, "off": OFF_REASONS.get(c.key)} for c in COMPONENTS],
        "weights_version": winfo.get("version", ""),
        "confidence": {"side": CONF_SIDE, "reasons": CONF_REASONS},
        "prob": {"horizons": list(prob.HORIZONS), "lam": prob.LAM, "min_train": prob.MIN_TRAIN, "edge": prob.EDGE,
                 "backtest": {str(k): v for k, v in prob.BACKTEST.items()}},
    }
    index["glossary"] = GLOSSARY
    index["explain"] = {
        **explain.export(), "ahead": PATH_AHEAD,
        "formats": {k: META[v][2] for k, v in RAW_INDICATOR.items() if v in META},
        "migration": {"start": f"{migration.START:%Y-%m-%d}", "end": f"{migration.END:%Y-%m-%d}", "keys": list(migration.AFFECTED)},
    }
    fc = forward.load(store)
    index["forward"] = {
        "min_eff": forward.MIN_EFF, "on_time_hours": forward.ON_TIME_HOURS,
        "records": [[f"{r.data_date:%Y-%m-%d}", int(r.h), _num(r.p), _num(r.base), bool(r.on_time), r.weights_version]
                    for r in fc.itertuples()],
        "dd_records": [[f"{r.data_date:%Y-%m-%d}", int(r.h), float(r.thr), _num(r.p), _num(r.base), bool(r.on_time)]
                       for r in forward.load_dd(store).itertuples()],
    }
    _write(site_dir / "history.json", history)
    _write(site_dir / "detail.json", _detail(store, ind, end))
    _write(site_dir / "index.json", index)
    return {"days": len(days), "reports": len(report_dates), "dir": str(site_dir)}
