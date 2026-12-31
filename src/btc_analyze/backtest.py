"""P5 回测与校准（框架文档第 6 节）。

所有检验都基于 scores 表里逐日、只用当时数据算出的子项分数（见 scoring），收益用 Coin Metrics 日收盘价的
未来 h 天对数收益。BTC 只有约 3 轮周期，样本少且高度自相关，所以：
- 秩相关（IC）的置信区间用块自助法（块长 = 预测期 h），而不是把重叠的每一天当独立样本；
- 分三段（大致是三轮熊市底部之间）看方向是否一致，只有方向一致且区间不含 0 才算"有效"；
- 权重校准用逐年滚动的样本外检验：用 Y 年之前（再留出 h 天防止标签泄漏）的数据定权重，只在 Y 年评估，
  对比初始权重。校准规则刻意简单（只做"保留 / 剔除"，不拟合连续权重），以免过拟合。
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from btc_analyze.scoring import WEIGHTS_FILE, conclusion, layer_scores, load_indicators, load_weights
from btc_analyze.scoring import prob, regime, shortmove, shortpos
from btc_analyze.scoring.components import BY_KEY, COMPONENTS, LAYER_WEIGHTS, LAYERS, _bins, pct_score
from btc_analyze.storage import Store, utcnow

HORIZONS = (30, 90, 180)
MAIN_H = 90
EVAL_START = pd.Timestamp("2015-07-01")
PERIODS = [
    (pd.Timestamp("2015-07-01"), pd.Timestamp("2018-12-31"), "2015–2018"),
    (pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-31"), "2019–2022"),
    (pd.Timestamp("2023-01-01"), pd.Timestamp("2100-01-01"), "2023 至今"),
]
MIN_DAYS = 730          # 少于 2 年数据的子项不评估、不校准（保留初始权重）
KEEP_IC = 0.02          # 训练期 IC 低于该值的子项剔除


# ---------------- 基础统计 ----------------

def fwd_returns(price: pd.Series, h: int) -> pd.Series:
    return np.log(price.shift(-h) / price)


def rank_ic(x: pd.Series, y: pd.Series) -> float:
    m = x.notna() & y.notna()
    if m.sum() < 60 or x[m].nunique() < 2:
        return np.nan
    return float(x[m].rank().corr(y[m].rank()))


def bootstrap_ic(x: pd.Series, y: pd.Series, block: int, reps: int = 400, seed: int = 0) -> tuple[float, float]:
    """循环块自助法的 90% 区间。"""
    m = x.notna() & y.notna()
    a, b = x[m].to_numpy(), y[m].to_numpy()
    n = len(a)
    if n < 2 * block or len(np.unique(a)) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    out = []
    for _ in range(reps):
        idx = ((rng.integers(0, n, nb)[:, None] + np.arange(block)) % n).ravel()[:n]
        aa, bb = pd.Series(a[idx]).rank(), pd.Series(b[idx]).rank()
        out.append(aa.corr(bb))
    return float(np.nanpercentile(out, 5)), float(np.nanpercentile(out, 95))


def load_panel(store: Store) -> tuple[pd.DataFrame, pd.Series]:
    df = store.con.execute("SELECT date, key, value FROM scores").df()
    wide = df.pivot(index="date", columns="key", values="value")
    wide.index = pd.DatetimeIndex(wide.index)
    comp = wide[[c.key for c in COMPONENTS if c.key in wide]]
    px = store.con.execute("SELECT date, value FROM indicators WHERE name='price' ORDER BY date").df().set_index("date")["value"]
    px.index = pd.DatetimeIndex(px.index)
    return comp, px


# ---------------- 逐条规则 ----------------

def component_table(comp: pd.DataFrame, price: pd.Series) -> pd.DataFrame:
    fr = {h: fwd_returns(price, h).reindex(comp.index) for h in HORIZONS}
    base90 = fr[MAIN_H][comp.index >= EVAL_START]
    rows = []
    for c in COMPONENTS:
        if c.key not in comp:
            continue
        x = comp[c.key][comp.index >= EVAL_START]
        fx = {h: fr[h].reindex(x.index) for h in HORIZONS}
        n = int((x.notna() & base90.notna()).sum())
        row = {"key": c.key, "layer": c.layer, "label": c.label, "weight": c.weight, "days": n,
               "start": x.first_valid_index()}
        if n < MIN_DAYS:
            row["verdict"] = "数据不足"
            rows.append(row)
            continue
        for h in HORIZONS:
            row[f"ic{h}"] = rank_ic(x, fx[h])
        row["lo"], row["hi"] = bootstrap_ic(x, fx[MAIN_H], MAIN_H)
        pos = 0
        npd = 0
        for a, b, name in PERIODS:
            seg = (x.index >= a) & (x.index <= b)
            v = rank_ic(x[seg], fx[MAIN_H][seg])
            row[f"p_{name}"] = v
            if np.isfinite(v):
                npd += 1
                pos += v > 0
        y = fx[MAIN_H]
        allm = y[x.notna()].mean()
        row["bull_excess"] = y[x >= 1].mean() - allm if (x >= 1).sum() >= 30 else np.nan
        row["bear_excess"] = y[x <= -1].mean() - allm if (x <= -1).sum() >= 30 else np.nan
        if row["lo"] > 0 and pos >= max(2, npd - 1):
            row["verdict"] = "有效"
        elif row["hi"] < 0:
            row["verdict"] = "反向"
        elif row["ic90"] > 0 and pos == npd:
            row["verdict"] = "弱（方向一致但不显著）"
        else:
            row["verdict"] = "不显著"
        rows.append(row)
    return pd.DataFrame(rows).set_index("key")


def evidence(tab: pd.DataFrame, end: pd.Timestamp) -> dict:
    """逐条规则的检验结果，写入 scoring/evidence.json 供网页的子项详情使用。"""
    num = lambda v: round(float(v), 4) if isinstance(v, (int, float)) and np.isfinite(v) else None  # noqa: E731
    return {
        "start": f"{EVAL_START:%Y-%m-%d}", "end": f"{end:%Y-%m-%d}", "h": MAIN_H, "min_days": MIN_DAYS,
        "components": {key: {"verdict": r["verdict"], "days": int(r["days"]), "since": f"{pd.Timestamp(r['start']):%Y-%m}",
                             **({} if r["verdict"] == "数据不足" else
                                {"ic": num(r[f"ic{MAIN_H}"]), "lo": num(r["lo"]), "hi": num(r["hi"]),
                                 "bull": num(r["bull_excess"]), "bear": num(r["bear_excess"])})}
                       for key, r in tab.iterrows()},
    }


def sensitivity(store: Store, price: pd.Series) -> list[tuple[str, str, float]]:
    """阈值敏感性：换一组合理的阈值，IC 是否大致不变。"""
    ind = load_indicators(store)
    ind = ind[ind.index >= EVAL_START]
    y = fwd_returns(price, MAIN_H).reindex(ind.index)
    out = []
    dsh = ind["days_since_halving"]
    for lo, hi in ((365, 850), (300, 790), (425, 910), (365, 700), (365, 1000), (450, 850)):
        out.append(("减半周期位置", f"{lo} / {hi} 天", rank_ic(_bins(dsh, [lo, hi], [1, -1, 1]), y)))
    a = ind["ahr999"]
    for e in ([0.45, 1.2, 2.5, 4], [0.36, 0.96, 2.0, 3.2], [0.54, 1.44, 3.0, 4.8]):
        out.append(("AHR999", " / ".join(f"{v:g}" for v in e), rank_ic(_bins(a, e, [2, 1, 0, -1, -2]), y)))
    for k in ("mvrv_z", "price_vs_wma_200"):
        s = ind[k]
        out.append((f"{k} 分位", "最近 4 年分档（默认）", rank_ic(pct_score(s), y)))
        exp = s.expanding(min_periods=4 * 365).rank(pct=True)
        out.append((f"{k} 分位", "全历史扩展窗口分档（P4 原口径）", rank_ic(_bins(exp, [0.1, 0.3, 0.7, 0.9], [2, 1, 0, -1, -2]).where(exp.notna()), y)))
        roll = s.rolling(4 * 365, min_periods=4 * 365).rank(pct=True)
        out.append((f"{k} 分位", "最近 4 年连续（2 − 4 × 分位）", rank_ic(2 - 4 * roll, y)))
        out.append((f"{k} 分位", "最近 2 年分档", rank_ic(pct_score(s, 2 * 365), y)))
    fg = ind["fear_greed"]
    out.append(("恐惧贪婪", "逆向（默认）", rank_ic(_bins(fg, [21, 36, 66, 81], [2, 1, 0, -1, -2]), y)))
    out.append(("恐惧贪婪", "只看极端（≤10 +2，≥90 -2）", rank_ic(_bins(fg, [11, 90], [2, 0, -2]), y)))
    return out


# ---------------- 冲突处理与结论 ----------------

def conflict_table(layers: pd.DataFrame, price: pd.Series) -> pd.DataFrame:
    y = fwd_returns(price, MAIN_H).reindex(layers.index)
    d = layers[layers.index >= EVAL_START]
    cb = pd.cut(d["C"], [-9, -0.5, 0.5, 9], labels=["C 偏高估", "C 中性", "C 偏低估"])
    tb = pd.cut(d["T"], [-9, -0.5, 0.5, 9], labels=["T 向下", "T 中性", "T 向上"])
    g = pd.DataFrame({"c": cb, "t": tb, "y": y[d.index]}).dropna().groupby(["c", "t"], observed=True)["y"]
    return pd.DataFrame({"天数": g.size(), "90 天均值": g.mean().map(lambda v: np.exp(v) - 1),
                         "上涨占比": g.apply(lambda v: (v > 0).mean())})


def waiting_rule(layers: pd.DataFrame, price: pd.Series) -> pd.DataFrame:
    """框架 4.3"等待结构确认"：低估（C ≥ 1）但趋势向下（T ≤ -0.5）时，立刻行动 vs 等到趋势层转正（T ≥ 0）。"""
    d = layers[layers.index >= EVAL_START]
    cond = (d["C"] >= 1) & (d["T"] <= -0.5)
    rows = []
    days = d.index[cond]
    if not len(days):
        return pd.DataFrame()
    # 相隔不超过 60 天的算同一段
    starts = [days[0]] + [b for a, b in zip(days[:-1], days[1:]) if (b - a).days > 60]
    for s in starts:
        later = d.loc[s:s + pd.Timedelta(days=540)]
        turn = later.index[(later["T"] >= 0)]
        p0 = price.get(s)
        if not len(turn):
            rows.append({"开始": s.date(), "开始价": p0, "趋势转正": None})
            continue
        t = turn[0]
        p1 = price.get(t)
        path = price.loc[s:t]
        rows.append({"开始": s.date(), "开始价": p0, "趋势转正": t.date(), "转正价": p1,
                     "等待天数": (t - s).days, "转正价 / 开始价": p1 / p0 - 1,
                     "期间最大跌幅": path.min() / p0 - 1,
                     "开始后 180 天": price.get(s + pd.Timedelta(days=180), np.nan) / p0 - 1,
                     "转正后 180 天": price.get(t + pd.Timedelta(days=180), np.nan) / p1 - 1})
    return pd.DataFrame(rows)


def conclusion_stats(composite: pd.Series, price: pd.Series, horizons=(1, 7, 30, 90)) -> pd.DataFrame:
    """框架 6.2：各结论的命中率与盈亏比。偏多类以上涨为命中，偏空类以下跌为命中，中性只给涨跌幅绝对值。"""
    rows = []
    c = composite[composite.index >= EVAL_START].dropna()
    concl = c.map(conclusion)
    for h in horizons:
        r = (price.shift(-h) / price - 1).reindex(c.index)
        for name in ["偏多", "略偏多", "中性 / 震荡", "略偏空", "偏空"]:
            rr = r[(concl == name) & r.notna()]
            if rr.empty:
                continue
            row = {"结论": name, "期限": f"{h} 天", "天数": len(rr), "平均涨跌": rr.mean()}
            if name != "中性 / 震荡":
                sgn = 1 if "多" in name else -1
                win = rr * sgn
                row["命中率"] = (win > 0).mean()
                row["盈亏比"] = win[win > 0].mean() / -win[win < 0].mean() if (win < 0).any() else np.nan
            else:
                row["平均绝对涨跌"] = rr.abs().mean()
            rows.append(row)
    base = {f"{h} 天": (price.shift(-h) / price - 1).reindex(c.index).dropna() for h in horizons}
    for k, v in base.items():
        rows.append({"结论": "全部日子", "期限": k, "天数": len(v), "平均涨跌": v.mean(), "命中率": (v > 0).mean(),
                     "平均绝对涨跌": v.abs().mean()})
    return pd.DataFrame(rows)


# ---------------- 权重校准 ----------------

def calibrate(comp: pd.DataFrame, price: pd.Series, train_end: pd.Timestamp, method: str) -> tuple[dict, dict, dict]:
    """用 train_end 之前（含留出期）的数据定权重。返回 (子项权重, 层权重, 训练期 IC)。"""
    y = fwd_returns(price, MAIN_H).reindex(comp.index)
    m = (comp.index >= EVAL_START) & (comp.index <= train_end - pd.Timedelta(days=MAIN_H))
    ics = {}
    cw = {c.key: c.weight for c in COMPONENTS}
    lw = dict(LAYER_WEIGHTS)
    if method == "initial":
        return cw, lw, ics
    if method == "c_only":
        return cw, {"C": 1.0, "T": 0.0, "S": 0.0, "F": 0.0}, ics
    if method == "layers":
        lay = layer_scores(comp[m], cw, lw)
        lic = {l: rank_ic(lay[l], y[m]) for l in LAYERS}
        pos = {l: max(v, 0) if np.isfinite(v) else 0 for l, v in lic.items()}
        if sum(pos.values()) > 0:
            lw = {l: v / sum(pos.values()) for l, v in pos.items()}
        ics.update({f"layer_{l}": v for l, v in lic.items()})
        return cw, lw, ics
    for c in COMPONENTS:
        if c.key not in comp:
            continue
        x = comp.loc[m, c.key]
        n = int((x.notna() & y[m].notna()).sum())
        if n < MIN_DAYS:
            continue  # 证据不足：保留初始权重
        ic = rank_ic(x, y[m])
        ics[c.key] = ic
        if not np.isfinite(ic) or ic < KEEP_IC:
            cw[c.key] = 0.0
    if method == "select_layers":
        lay = layer_scores(comp[m], cw, lw)
        lic = {l: rank_ic(lay[l], y[m]) for l in LAYERS}
        pos = {l: max(v, 0) if np.isfinite(v) else 0 for l, v in lic.items()}
        if sum(pos.values()) > 0:
            lw = {l: v / sum(pos.values()) for l, v in pos.items()}
        ics.update({f"layer_{l}": v for l, v in lic.items()})
    return cw, lw, ics


METHODS = {
    "initial": "初始权重（框架文档 4.2）",
    "select": "剔除训练期 IC < 0.02 的子项，层权重不变",
    "select_layers": "剔除子项 + 层权重 ∝ 训练期层 IC（负的置 0）",
    "layers": "子项不变，层权重 ∝ 训练期层 IC（负的置 0）",
    "c_only": "只用周期层",
}


def walk_forward(comp: pd.DataFrame, price: pd.Series, years=range(2019, 2027)) -> tuple[pd.DataFrame, dict]:
    oos = {k: [] for k in METHODS}
    for yr in years:
        start, end = pd.Timestamp(f"{yr}-01-01"), pd.Timestamp(f"{yr}-12-31")
        for mth in METHODS:
            cw, lw, _ = calibrate(comp, price, start, mth)
            lay = layer_scores(comp, cw, lw)
            oos[mth].append(lay.loc[start:end, "composite"])
    series = {k: pd.concat(v) for k, v in oos.items()}
    rows = []
    for k, s in series.items():
        row = {"方法": METHODS[k]}
        for h in HORIZONS:
            row[f"IC {h} 天"] = rank_ic(s, fwd_returns(price, h).reindex(s.index))
        lo, hi = bootstrap_ic(s, fwd_returns(price, MAIN_H).reindex(s.index), MAIN_H)
        row["90 天 90% 区间"] = f"[{lo:+.2f}, {hi:+.2f}]"
        for yr in years:
            seg = s[str(yr)]
            row[str(yr)] = rank_ic(seg, fwd_returns(price, MAIN_H).reindex(seg.index))
        rows.append(row)
    return pd.DataFrame(rows), series


# 事先按理论设定的层权重方案（不做数据拟合，只比较）
FIXED_SCHEMES = {
    "初始 C30/T30/S20/F20": {"C": 0.3, "T": 0.3, "S": 0.2, "F": 0.2},
    "C50/T20/S10/F20": {"C": 0.5, "T": 0.2, "S": 0.1, "F": 0.2},
    "C60/T20/S10/F10": {"C": 0.6, "T": 0.2, "S": 0.1, "F": 0.1},
    "只用周期层": {"C": 1.0, "T": 0.0, "S": 0.0, "F": 0.0},
}


def prune(comp: pd.DataFrame, price: pd.Series, train_end: pd.Timestamp, h: int = MAIN_H) -> tuple[dict, dict]:
    """子项精简：训练期（截至 train_end 再留出 h 天）IC < KEEP_IC 的子项权重置 0；样本不足 2 年的保留。"""
    y = fwd_returns(price, h).reindex(comp.index)
    m = (comp.index >= EVAL_START) & (comp.index <= train_end - pd.Timedelta(days=h))
    drop, ics = {}, {}
    for c in COMPONENTS:
        if c.key not in comp or (comp.loc[m, c.key].notna() & y[m].notna()).sum() < MIN_DAYS:
            continue
        ic = rank_ic(comp.loc[m, c.key], y[m])
        ics[c.key] = ic
        if not np.isfinite(ic) or ic < KEEP_IC:
            drop[c.key] = 0.0
    return drop, ics


def prune_walk_forward(comp: pd.DataFrame, price: pd.Series, lw: dict, years=range(2019, 2027)) -> list[str]:
    """逐年滚动：只用 Y 年之前的数据决定剔除哪些子项，在 Y 年评估。"""
    md = ["| 方案 | 周期层 IC 90 | 综合分 IC 90 | 周期层 IC 365 | 综合分 IC 365 |", "|---|---|---|---|---|"]
    for name, do in (("不精简", False), (f"剔除训练期 IC < {KEEP_IC}", True)):
        parts = []
        for yr in years:
            start = pd.Timestamp(f"{yr}-01-01")
            drop = prune(comp, price, start)[0] if do else {}
            parts.append(layer_scores(comp, drop, lw).loc[str(yr)])
        L = pd.concat(parts)
        y90, y365 = fwd_returns(price, 90).reindex(L.index), fwd_returns(price, 365).reindex(L.index)
        md.append(f"| {name} | {_f(rank_ic(L['C'], y90))} | {_f(rank_ic(L['composite'], y90))} | "
                  f"{_f(rank_ic(L['C'], y365))} | {_f(rank_ic(L['composite'], y365))} |")
    return md


def write_pruned_weights(store: Store) -> dict:
    """用全部数据决定剔除的子项，写入 weights.json 的 component_weights（层权重与说明保留）。"""
    comp, price = load_panel(store)
    drop, ics = prune(comp, price, comp.index.max() + pd.Timedelta(days=1))
    w = json.loads(WEIGHTS_FILE.read_text(encoding="utf-8")) if WEIGHTS_FILE.exists() else {"layer_weights": dict(LAYER_WEIGHTS)}
    w["component_weights"] = drop
    w["component_note"] = (f"子项精简：用 {EVAL_START:%Y-%m-%d} 至 {comp.index.max() - pd.Timedelta(days=MAIN_H):%Y-%m-%d} 的数据，"
                           f"{MAIN_H} 天 IC < {KEEP_IC} 的子项不计分（仍在日报中作参考展示）。由 backtest --write-weights 生成，"
                           f"{utcnow():%Y-%m-%d}。逐年滚动样本外检验见回测报告第 8 节。")
    w["train_ic"] = {k: (None if not np.isfinite(v) else round(float(v), 4)) for k, v in ics.items()}
    WEIGHTS_FILE.write_text(json.dumps(w, ensure_ascii=False, indent=2), encoding="utf-8")
    return w


def fixed_schemes(comp: pd.DataFrame, price: pd.Series, current: dict, cw: dict | None = None) -> list[str]:
    y = {h: fwd_returns(price, h) for h in HORIZONS}
    years = list(range(2016, comp.index.max().year + 1))
    md = ["| 方案 | 2019 起 IC 30 | IC 90 | IC 180 | 90 天区间 | 全样本 IC 90 | " + " | ".join(map(str, years)) + " |",
          "|---|---|---|---|---|---|" + "---|" * len(years)]
    schemes = dict(FIXED_SCHEMES)
    if current not in schemes.values():
        schemes["当前配置"] = current
    for name, lw in schemes.items():
        c = layer_scores(comp, cw, lw)["composite"]
        oos, full = c["2019":], c[c.index >= EVAL_START]
        lo, hi = bootstrap_ic(oos, y[MAIN_H].reindex(oos.index), MAIN_H)
        yr = [rank_ic(c[str(t)], y[MAIN_H].reindex(c[str(t)].index)) for t in years]
        tag = "（当前）" if lw == current else ""
        md.append(f"| {name}{tag} | " + " | ".join(_f(rank_ic(oos, y[h].reindex(oos.index))) for h in HORIZONS)
                  + f" | [{_f(lo)}, {_f(hi)}] | {_f(rank_ic(full, y[MAIN_H].reindex(full.index)))} | " + " | ".join(_f(v) for v in yr) + " |")
    return md


@dataclass
class BacktestResult:
    markdown: str
    evidence: dict


# ---------------- 方向概率（第 12 节） ----------------

PROB_TEST_START = pd.Timestamp("2019-01-01")


def _block_mean_ci(x: np.ndarray, block: int, reps: int = 1000, seed: int = 0) -> tuple[float, float]:
    n = len(x)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    m = [x[((rng.integers(0, n, nb)[:, None] + np.arange(block)) % n).ravel()[:n]].mean() for _ in range(reps)]
    return float(np.percentile(m, 5)), float(np.percentile(m, 95))


def probability_section(lay: pd.DataFrame, price: pd.Series) -> list[str]:
    """把"上涨概率"当作预测来评估：2019 年起逐日样本外，每天只用当时已知结果的样本，Brier 分数越低越好。"""
    lay = lay[lay.index >= EVAL_START].dropna(subset=["C", "T", "composite"])
    cells = {
        "结论标签的历史频率（原短期倾向）": lay["composite"].map(conclusion),
        "周期状态（7 格）的历史频率": regime.state_series(lay),
        "周期层 × 趋势层（3 × 3 格）的历史频率": pd.cut(lay["C"], [-9, -0.5, 0.5, 9], labels=list("abc")).astype(str)
        + pd.cut(lay["T"], [-9, -0.5, 0.5, 9], labels=list("abc")).astype(str),
    }
    md = ["| 期限 | 方法 | Brier | 技能分 | 与基准之差 90% 区间 | 2019–2022 | 2023 至今 | 概率低于基准 10pp：天数（段）→ 实际上涨 | 高于基准 10pp：天数（段）→ 实际上涨 |",
          "|---|---|---|---|---|---|---|---|---|"]
    calib = []
    for h in (30, 90, 180):
        wf = prob.walk_forward(lay["composite"], price, h, EVAL_START, PROB_TEST_START)
        preds = {"历史基准率": wf["base"]}
        for name, c in cells.items():
            preds[name] = prob.cell_walk_forward(c, price, h, PROB_TEST_START).reindex(wf.index)
        preds["**逻辑回归：综合分 → 概率（采用）**"] = wf["p"]
        y, base = wf["y"], wf["base"]
        b0 = ((base - y) ** 2)
        seg = wf.index < pd.Timestamp("2023-01-01")
        for name, p in preds.items():
            bs = (p - y) ** 2
            lo, hi = _block_mean_ci((bs - b0).to_numpy(), h)
            ss = lambda m: 1 - bs[m].mean() / b0[m].mean()  # noqa: E731
            lo_m, hi_m = p < base - prob.EDGE, p > base + prob.EDGE
            tilt = lambda m: f"{int(m.sum())}（{len(regime.episodes(wf.index[m]))}）→ {y[m].mean():.0%}" if m.any() else "—"  # noqa: E731
            ci = "—" if name == "历史基准率" else f"[{lo:+.4f}, {hi:+.4f}]"
            md.append(f"| {h} 天 | {name} | {bs.mean():.4f} | {_f(ss(np.ones(len(bs), bool)), True)} | {ci} | {_f(ss(seg), True)} | {_f(ss(~seg), True)} | "
                      f"{tilt(lo_m)} | {tilt(hi_m)} |")
        b = pd.cut(wf["p"], [0, .3, .4, .5, .6, .7, .8, 1])
        g = wf.groupby(b, observed=True).agg(n=("y", "size"), pred=("p", "mean"), real=("y", "mean"))
        calib.append(f"| {h} 天 | " + "；".join(f"{iv.left:.0%}～{iv.right:.0%}：{int(r['n'])} 天，预测 {r['pred']:.0%} / 实际 {r['real']:.0%}"
                                               for iv, r in g.iterrows()) + f" | 实际上涨 {y.mean():.0%} |")
    return md + ["", "逻辑回归的校准（概率分档后，预测均值 vs 实际上涨比例）：", "", "| 期限 | 分档 | 全部 |", "|---|---|---|"] + calib


def drawdown_prob_section(lay: pd.DataFrame, price: pd.Series) -> list[str]:
    """深跌概率的逐日样本外检验：周期层分档频率（原日报口径）vs 周期层 + 趋势层逻辑回归（2026-12-13 起采用）。"""
    lay = lay[lay.index >= EVAL_START].dropna(subset=["C", "T", "composite"])
    dd = regime._fwd_max_drawdown(regime._daily(price), regime.DD_H).reindex(lay.index)
    bucket = pd.cut(lay["C"], regime.RISK_BINS, labels=regime.RISK_LABELS).astype(str)
    md = ["### 深跌概率：逐日样本外", "",
          f"{PROB_TEST_START:%Y} 年起每天只用已走完 {regime.DD_H} 天的历史重新估计\"未来 {regime.DD_H} 天内最大跌幅超过 20% / 30%\"的概率，"
          "与第 12 节同样用 Brier 技能分（对基准率）和块自助区间评价。分档频率向基准收缩（有效样本 = 天数 / 90，先验 2 个独立窗口）。"
          "方案是从 6 个事先定好的方案里选的（`scripts/drawdown_conflict_experiment.py`），有选择偏差。", "",
          "| 事件 | 方法 | Brier | 技能分 | 与基准之差 90% 区间 | 2019–2022 | 2023 至今 |", "|---|---|---|---|---|---|---|"]
    calib = []
    for thr in regime.DD_THRESHOLDS:
        wf = regime.drawdown_walk_forward(lay, price, thr, EVAL_START, PROB_TEST_START)
        ev = (dd < -thr).astype(float).where(dd.notna())
        y, base = wf["y"], wf["base"]
        preds = {"历史基准率": base,
                 "周期层 5 档的历史频率（原）": prob.event_cell_walk_forward(bucket, ev, regime.DD_H, PROB_TEST_START).reindex(wf.index),
                 "**逻辑回归：周期层 + 趋势层（采用）**": wf["p"]}
        b0 = (base - y) ** 2
        seg = wf.index < pd.Timestamp("2023-01-01")
        for name, q in preds.items():
            bs = (q - y) ** 2
            ss = lambda m: 1 - bs[m].mean() / b0[m].mean()  # noqa: E731
            ci = "—" if name == "历史基准率" else "[{:+.4f}, {:+.4f}]".format(*_block_mean_ci((bs - b0).to_numpy(), regime.DD_H))
            md.append(f"| 跌超 {thr:.0%}（实际 {y.mean():.0%}） | {name} | {bs.mean():.4f} | {_f(ss(np.ones(len(bs), bool)), True)} | {ci} | "
                      f"{_f(ss(seg), True)} | {_f(ss(~seg), True)} |")
        g = wf.groupby(pd.cut(wf["p"], [0, .05, .1, .2, .3, .5, 1]), observed=True)
        calib.append(f"| 跌超 {thr:.0%} | " + "；".join(f"{iv.left:.0%}～{iv.right:.0%}：{len(x)} 天（{len(regime.episodes(x.index))} 段），"
                                                     f"预测 {x['p'].mean():.0%} / 实际 {x['y'].mean():.0%}" for iv, x in g) + " |")
    return md + ["", "逻辑回归的校准：", "", "| 事件 | 分档 |", "|---|---|"] + calib + ["",
                 "结论：趋势向下时中途深跌明显更常见（很低估档例外），周期层分档看不到这一点。跌超 20% 的概率明显好于基准且两段都为正，"
                 "日报的深跌风险改用它；跌超 30% 只略好于基准、区间仍碰到 0，只作参考。", ""]


# ---------------- 13. 短期大波动与挤仓信号 ----------------
SHORT_TEST = pd.Timestamp("2022-04-01")
SHORT_MODELS = {
    "只用 DVOL": ["ldvol"],
    "DVOL + 资金费率": ["ldvol", "fund", "fund_abs"],
    "DVOL + 持仓量（7 日变化、持仓 / 市值分位）": ["ldvol", "oi7", "oi_mcap_pct"],
    "DVOL + 全市场多空人数比": ["ldvol", "ls"],
    "DVOL + 隐含 − 实现波动、近期波动变化": ["ldvol", "vrp", "rv7_30"],
    "DVOL + 以上全部 + 近 7 / 30 天涨跌": ["ldvol", "fund", "fund_abs", "oi7", "oi_mcap_pct", "ls", "vrp", "rv7_30", "ret7", "ret30"],
}


def short_move_section(store: Store, ind: pd.DataFrame) -> list[str]:
    k = shortmove.load_ohlc(store)
    f = shortmove.features(ind, k["close"])
    md = ["| 期限 | 事件 | 方法 | Brier | 技能分（对基准） | 对只用 DVOL：Brier 之差 90% 区间 | 2022-04～2023 | 2024 至今 |",
          "|---|---|---|---|---|---|---|---|"]
    names = shortmove.EVENT_NAMES
    for h in (7, 14):
        T = shortmove.targets(k["close"], k["high"], k["low"], h)
        for ev in ("big", "drop", "rise"):
            res = {n: shortmove.walk(f, cols, T[ev], h, SHORT_TEST) for n, cols in SHORT_MODELS.items()}
            common = None
            for v in res.values():
                common = v.index if common is None else common.intersection(v.index)
            ref = res["只用 DVOL"].loc[common]
            y = ref["y"]
            b0, bd = (ref["base"] - y) ** 2, (ref["p"] - y) ** 2
            seg = common < pd.Timestamp("2024-01-01")
            md.append(f"| {h} 天 | {names[ev]} | 历史基准率（{y.mean():.0%}） | {b0.mean():.4f} | — | — | — | — |")
            for n, v in res.items():
                bs = (v.loc[common, "p"] - y) ** 2
                ss = lambda m: 1 - bs[m].mean() / b0[m].mean()  # noqa: E731
                ci = "—" if n == "只用 DVOL" else "[{:+.4f}, {:+.4f}]".format(*_block_mean_ci((bs - bd).to_numpy(), 30))
                md.append(f"| {h} 天 | {names[ev]} | {n} | {bs.mean():.4f} | {_f(ss(np.ones(len(bs), bool)), True)} | {ci} | "
                          f"{_f(ss(seg), True)} | {_f(ss(~seg), True)} |")
    return md


def _f(v, pct=False, signed=True) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    if pct:
        return f"{v * 100:+.1f}%" if signed else f"{v * 100:.1f}%"
    return f"{v:+.2f}" if signed else f"{v:.2f}"


def run(store: Store) -> BacktestResult:
    comp, price = load_panel(store)
    tab = component_table(comp, price)
    lay0 = layer_scores(comp)
    cw_cfg, lw_cfg, winfo = load_weights()
    lay_cfg = layer_scores(comp, cw_cfg, lw_cfg)
    md = [f"# P5 回测与校准（{utcnow():%Y-%m-%d}）", "",
          f"样本：{EVAL_START:%Y-%m-%d} 至 {comp.index.max():%Y-%m-%d}，每天的分数只用当天可得的数据。"
          f"收益为 Coin Metrics 收盘价的未来 h 天对数收益。IC 为秩相关；90% 区间用块长 {MAIN_H} 天的块自助法。", ""]

    md += ["## 1. 逐条规则", "",
           "判定：**有效** = 90 天 IC 的 90% 区间在 0 以上，且分段方向基本一致；**反向** = 区间在 0 以下；"
           "**弱** = 各段方向一致但区间含 0；样本少于 2 年为**数据不足**。"
           "“≥+1 超额 / ≤-1 超额”= 该子项给出 ≥ +1（≤ -1）分的日子，未来 90 天对数收益比全部日子平均高（低）多少。", "",
           "| 层 | 子项 | 起始 | IC 30 | IC 90 | IC 180 | 90 天区间 | " + " | ".join(p[2] for p in PERIODS)
           + " | ≥+1 超额 | ≤-1 超额 | 判定 |",
           "|---|---|---|---|---|---|---|" + "---|" * len(PERIODS) + "---|---|---|"]
    for key, r in tab.iterrows():
        if r["verdict"] == "数据不足":
            md.append(f"| {r['layer']} | {r['label']} | {pd.Timestamp(r['start']):%Y-%m} | | | | | " + " | " * len(PERIODS) + f" | | 数据不足（{r['days']} 天） |")
            continue
        md.append(f"| {r['layer']} | {r['label']} | {pd.Timestamp(r['start']):%Y-%m} | {_f(r['ic30'])} | **{_f(r['ic90'])}** | {_f(r['ic180'])} | "
                  f"[{_f(r['lo'])}, {_f(r['hi'])}] | " + " | ".join(_f(r[f'p_{p[2]}']) for p in PERIODS)
                  + f" | {_f(r['bull_excess'], True)} | {_f(r['bear_excess'], True)} | {r['verdict']} |")
    md.append("")

    md += ["## 2. 阈值敏感性（90 天 IC）", "", "| 规则 | 阈值 | IC 90 |", "|---|---|---|"]
    for name, setting, v in sensitivity(store, price):
        md.append(f"| {name} | {setting} | {_f(v)} |")
    md.append("")

    md += ["## 3. 层得分", "", "| 层 | IC 30 | IC 90 | IC 180 | 90 天区间 | " + " | ".join(p[2] for p in PERIODS) + " |",
           "|---|---|---|---|---|" + "---|" * len(PERIODS)]
    for l in [*LAYERS, "composite"]:
        x = lay0[l][lay0.index >= EVAL_START]
        lo, hi = bootstrap_ic(x, fwd_returns(price, MAIN_H).reindex(x.index), MAIN_H)
        segs = [rank_ic(x[(x.index >= a) & (x.index <= b)], fwd_returns(price, MAIN_H).reindex(x.index)[(x.index >= a) & (x.index <= b)]) for a, b, _ in PERIODS]
        md.append(f"| {LAYERS.get(l, '综合分')} | " + " | ".join(_f(rank_ic(x, fwd_returns(price, h).reindex(x.index))) for h in HORIZONS)
                  + f" | [{_f(lo)}, {_f(hi)}] | " + " | ".join(_f(v) for v in segs) + " |")
    md.append("")

    md += ["## 4. 冲突处理（框架 4.3）", "", "### 周期层 × 趋势层：未来 90 天", "",
           "| 周期层 | 趋势层 | 天数 | 90 天平均涨跌 | 上涨占比 |", "|---|---|---|---|---|"]
    for (c, t), r in conflict_table(lay0, price).iterrows():
        md.append(f"| {c} | {t} | {r['天数']} | {_f(r['90 天均值'], True)} | {_f(r['上涨占比'], True, False)} |")
    md += ["", "### “低估但趋势向下时等待结构确认”：立即 vs 等趋势层转正", "",
           "| 开始 | 开始价 | 趋势转正 | 转正价 | 等待天数 | 转正价 / 开始价 | 期间最大跌幅 | 开始后 180 天 | 转正后 180 天 |",
           "|---|---|---|---|---|---|---|---|---|"]
    for _, r in waiting_rule(lay0, price).iterrows():
        if r.get("趋势转正") is None or (isinstance(r.get("趋势转正"), float)):
            md.append(f"| {r['开始']} | {r['开始价']:,.0f} | 540 天内未转正 | | | | | | |")
            continue
        md.append(f"| {r['开始']} | {r['开始价']:,.0f} | {r['趋势转正']} | {r['转正价']:,.0f} | {r['等待天数']:.0f} | "
                  f"{_f(r['转正价 / 开始价'], True)} | {_f(r['期间最大跌幅'], True)} | {_f(r['开始后 180 天'], True)} | {_f(r['转正后 180 天'], True)} |")
    md.append("")

    md += [f"## 5. 结论命中率与盈亏比（框架 6.2，当前权重 {winfo.get('version', '')}："
           + "，".join(f"{LAYERS[l]} {v:.0%}" for l, v in lw_cfg.items()) + "）", "",
           "| 结论 | 期限 | 天数 | 平均涨跌 | 命中率 | 盈亏比 | 平均绝对涨跌 |", "|---|---|---|---|---|---|---|"]
    for _, r in conclusion_stats(lay_cfg["composite"], price).iterrows():
        md.append(f"| {r['结论']} | {r['期限']} | {r['天数']} | {_f(r['平均涨跌'], True)} | {_f(r.get('命中率'), True, False)} | "
                  f"{_f(r.get('盈亏比'), signed=False)} | {_f(r.get('平均绝对涨跌'), True, False)} |")
    md.append("")

    wf, series = walk_forward(comp, price)
    years = [c for c in wf.columns if c.isdigit()]
    md += ["## 6. 数据拟合的权重：逐年滚动样本外", "",
           f"每个测试年 Y 只用 Y 年 1 月 1 日之前、再往前留出 {MAIN_H} 天的数据定权重，然后只在 Y 年评估。"
           "下表是把各测试年拼起来的综合分与未来收益的 IC，以及每年单独的 90 天 IC（每年只有约 4 个独立的 90 天窗口，单年数值波动很大）。", "",
           "| 方法 | IC 30 | IC 90 | IC 180 | 90 天区间 | " + " | ".join(years) + " |",
           "|---|---|---|---|---|" + "---|" * len(years)]
    for _, r in wf.iterrows():
        md.append(f"| {r['方法']} | {_f(r['IC 30 天'])} | **{_f(r['IC 90 天'])}** | {_f(r['IC 180 天'])} | {r['90 天 90% 区间']} | "
                  + " | ".join(_f(r[y]) for y in years) + " |")
    md.append("")
    md += ["### 样本外结论分布与命中率（各方法，90 天）", "", "| 方法 | 结论 | 天数 | 命中率 | 平均涨跌 |", "|---|---|---|---|---|"]
    for k, s in series.items():
        st = conclusion_stats(s, price, horizons=(MAIN_H,))
        for _, r in st[st["结论"] != "全部日子"].iterrows():
            md.append(f"| {METHODS[k]} | {r['结论']} | {r['天数']} | {_f(r.get('命中率'), True, False)} | {_f(r['平均涨跌'], True)} |")
    md.append("")

    md += ["## 7. 事先设定的层权重方案（固定权重，不拟合）", "",
           "数据拟合的权重在样本外都不优于初始权重，所以改为比较几组按理论事先设定的方案。"
           "注意：从这几组里挑最好的，本身仍有选择偏差。", ""]
    md += fixed_schemes(comp, price, lw_cfg, cw_cfg)
    md += ["", f"当前使用：{winfo.get('note', '')}", ""]

    md += ["## 8. 子项精简：逐年滚动样本外", "",
           "每个测试年只用之前的数据决定剔除哪些子项（训练期 90 天 IC 低于阈值），层权重用当前配置。", ""]
    md += prune_walk_forward(comp, price, lw_cfg)
    drop_now = [BY_KEY[k].label for k in prune(comp, price, comp.index.max() + pd.Timedelta(days=1))[0]]
    md += ["", f"用全部数据会剔除：{'、'.join(drop_now) or '无'}（`backtest --write-weights` 写入 weights.json）。",
           f"当前 weights.json 中不计分的子项：{'、'.join(BY_KEY[k].label for k, v in cw_cfg.items() if v == 0) or '无'}。", ""]

    states = regime.state_series(lay_cfg)
    states = states[states.index >= EVAL_START]
    st = regime.state_stats(states, price)
    md += ["## 9. 周期状态（当前权重）", "",
           f"周期层 ≥ {regime.C_CHEAP} 为低估、≤ {regime.C_EXPENSIVE} 为偏贵；趋势层 ≥ {regime.T_UP} 向上、≤ {regime.T_DOWN} 向下。"
           f"带缓冲：进入某一档后要回到阈值内 {regime.BAND} 以上才退出，新状态连续 {regime.CONFIRM_DAYS} 天成立才切换（每年切换约 24 次 → 8.5 次，区分度不降）。"
           "段数 = 相隔 60 天以上算新的一段，同一段里的日子高度相关，段数才接近独立样本数。", "",
           "| 状态 | 天数 | 段数 | 90 天上涨 | 90 天均值 | 180 天上涨 | 180 天均值 | 365 天上涨 | 365 天均值（段数） | 90 天最大回撤中位 | 90 天内跌超 30% |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in st.iterrows():
        ep = "" if k == "all" else f"（{int(r['ep365'])} 段）"
        md.append(f"| {r['name']} | {int(r['days'])} | {'' if k == 'all' else int(r['episodes'])} | {_f(r['up90'], True, False)} | {_f(r['mean90'], True)} | "
                  f"{_f(r['up180'], True, False)} | {_f(r['mean180'], True)} | {_f(r['up365'], True, False)} | {_f(r['mean365'], True)}{ep} | "
                  f"{_f(r['dd90_median'], True)} | {_f(r['dd90_gt30'], True, False)} |")
    md.append("")

    dr = regime.drawdown_risk(lay_cfg["C"][lay_cfg.index >= EVAL_START], price)
    md += ["## 10. 回撤风险：按周期层分档，未来 90 天最大回撤", "",
           "| 周期层分档 | 天数 | 中位数 | 最差 10% | 跌超 20% | 跌超 30% |", "|---|---|---|---|---|---|"]
    for k, r in dr.iterrows():
        md.append(f"| {k} | {int(r['days'])} | {_f(r['median'], True)} | {_f(r['p10'], True)} | {_f(r['gt20'], True, False)} | {_f(r['gt30'], True, False)} |")
    ind = load_indicators(store)
    dd = regime._fwd_max_drawdown(regime._daily(price), 90).reindex(lay_cfg.index)
    md += ["", f"周期层与未来 90 天最大回撤的秩相关：{_f(rank_ic(lay_cfg['C'][lay_cfg.index >= EVAL_START], dd[dd.index >= EVAL_START]))}"
           "（正数 = 越低估，之后回撤越浅）。", ""]
    md += drawdown_prob_section(lay_cfg, price)

    md += ["## 11. 波动区间校准", "", "理想情况：±1σ 内约 68%，±2σ 内约 95%。", "",
           "| 波动来源 | 期限 | ±1σ 内 | ±2σ 内 | 样本天数 |", "|---|---|---|---|---|"]
    pdaily = regime._daily(price)
    r_ = np.log(pdaily).diff()
    for name, sig in (("DVOL", ind["dvol"] / 100 if "dvol" in ind else None), ("90 天实现波动", r_.rolling(90).std() * np.sqrt(365))):
        if sig is None:
            continue
        sig = sig.reindex(pdaily.index)
        for h in (7, 30, 90):
            z = np.log(pdaily.shift(-h) / pdaily) / (sig * np.sqrt(h / 365))
            z = z[z.notna() & (z.index >= EVAL_START)]
            md.append(f"| {name} | {h} 天 | {_f((z.abs() <= 1).mean(), True, False)} | {_f((z.abs() <= 2).mean(), True, False)} | {len(z)} |")
    md.append("")

    md += ["## 12. 方向概率：逐日样本外", "",
           f"把\"未来 h 天上涨的概率\"当作预测来检验。{PROB_TEST_START:%Y} 年起的每一天，只用当天已经知道结果的样本"
           "（日期 ≤ 当天 − h）重新估计，再和实际结果比。Brier 分数 = (概率 − 实际 0/1)² 的平均，越低越好；"
           "技能分 = 1 − Brier / 基准率的 Brier，> 0 说明比\"永远报历史上涨比例\"更准。区间是与基准之差的 90% 块自助区间（块长 h），"
           "整个区间 < 0 才算明显好于基准。格子类方法的频率向基准率收缩（有效样本 = 天数 / h，先验 2 个独立窗口）。", ""]
    md += probability_section(lay_cfg, price)
    md += ["", "结论：按格子（结论标签、周期状态、周期层 × 趋势层）统计频率，格子越细样本外越差——每个格子历史上只有几段行情；"
           "综合分本身是连续的，用 2 个参数的逻辑回归平滑地换算成概率最稳。90 天明显好于基准（两段都为正），"
           "并且能识别出偏空的日子：概率比基准低 10pp 以上时实际上涨明显少于基准，结论标签做不到这一点；"
           "30 天只比基准略好（技能分约 +4%），只作参考；180 天中间档（50%～80%）校准差，日报不展示。"
           "注意：逻辑回归是看过结果后从几个方案里选的，偏空的日子也只有约 6 段行情。", ""]

    md += ["## 13. 短期大波动与挤仓信号：逐日样本外", "",
           f"检验资金面的\"拥挤\"信号能否预测短期剧烈波动及其方向。事件：未来 7 / 14 天内最高价涨超或最低价跌超 {shortmove.MOVE:.0%}"
           f"（Binance 日线高低点）。{SHORT_TEST:%Y-%m} 起逐日样本外（{shortmove.START:%Y-%m} DVOL 起有数据），每 7 天用已揭晓的样本重拟合岭回归逻辑模型。"
           "关键比较是\"加了资金面信号\"与\"只用 DVOL\"：DVOL 是期权市场对未来 30 天波动的报价，资金面信号只有在它之外还有信息才有用。"
           "区间是 Brier 之差（该方法 − 只用 DVOL）的 90% 块自助区间（块长 30 天），整个区间 < 0 才算明显更好。", ""]
    md += short_move_section(store, ind)
    md += ["", "结论：",
           "- DVOL 对\"会不会大波动\"有一定预测力（7 / 14 天涨或跌超 10%：技能分约 +8%，两段都为正），对\"往哪边\"很弱。",
           "- 持仓量、隐含与实现波动之差没有增量；资金费率只让\"大波动\"好约 1 个百分点，对方向没有帮助（加上后预测急涨反而变差）。",
           "- 唯一有方向的是全市场多空人数比：多空比高（散户偏多）时急跌更常见。7 天急跌技能分 +4.5% → +7.6%，区间刚好不含 0，"
           "增量主要来自 2024 年以后；14 天方向相同，区间含 0。",
           "- 这里一共比较了 36 组，按 90% 区间偶然\"显著\"的也会有三四组，增量又只集中在后一段，证据不足以直接上日报。"
           "更稳妥的做法是先作为候选只记录、不展示，用前向验证决定。",
           "- 全部信号一起放进去时，预测急涨明显变差：样本只有约 4 年，变量一多就过拟合。", ""]

    md += ["## 14. 短线位置：短线动能与多空拥挤", "",
           "来自 `scripts/short_term_feasibility.py` 的可行性回测（`data/backtest/short-term-feasibility-*.md`）。"
           "短线动能 = 日线 RSI 14、30 天区间位置、近 14 天涨跌、偏离 50 日 EMA 在最近 3 年里的分位均值；"
           "多空拥挤 = 全市场多空人数比、大户多空持仓比在最近 1 年里的分位均值；各按 0.2 / 0.4 / 0.6 / 0.8 分五档（2026-12-13 的初版是三档，2026-12-19 细分为五档）。"
           f"收益为 Binance 日线收盘的未来 h 天，IC 区间为块长 {shortpos.BLOCK} 天的块自助法。", ""]
    md += shortpos.backtest_section(shortmove.load_ohlc(store), ind)
    md += ["", "结论（2026-12-13）：",
           "- 短线动能是动量信号：效果集中在最高一档，很强档之后 7 / 14 天上涨占比约 63%～68%，其余四档都接近基准。"
           "2022-10 以来 IC 减半且区间含 0。",
           "- 多空拥挤是逆向信号：很不拥挤档之后上涨占比 60%～63%，拥挤、很拥挤两档只有 42%～50%，2022-10 以来依然成立。",
           "- 用逻辑回归把信号换算成上涨概率，逐日样本外 Brier 技能分约为 0（概率只在基准率 ±2 个百分点内摆动），"
           "所以不给概率，只记档位，前向验证看 IC 与各档上涨占比。",
           "- 信号是看过数据后选的，日报先试用展示档位（标明未经前向验证），同时存进 `short_position` 表做前向验证，按日报第 9 节里事先定好的规则决定转正或撤下。", ""]
    return BacktestResult(markdown="\n".join(md), evidence=evidence(tab, comp.index.max()))
