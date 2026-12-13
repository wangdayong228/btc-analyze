"""缠论买卖点的策略回测：看盈亏比和期望，而不只是方向命中率。

做法（规则事先定死，不做参数寻优）：
- 信号逐 K 线前推：每根 K 线收盘后只用截至这根（已收盘）K 线的数据重算缠论，信号第一次出现的那根 K 线
  才算"看到"，下一根开盘入场。之后被重绘掉的信号照样会被交易，这才是实盘能拿到的信号。
  各级别默认都用全部历史逐根重算（WINDOW_4H 可改为只用最近若干根以加速，但窗口起点会产生伪信号）。
  信号极值距出现时超过 MAX_LAG 根的视为窗口伪信号丢弃（报告里列出数量）。
- 止损（缠论各买卖点的失效条件）：一买 = 一买低点；二买 = 一买低点（二买的定义就是不破一买低点）；
  三买 = 中枢上沿 ZG（回到中枢即三买失败）。卖点对称，做空。入场价已越过止损的信号跳过。
- 出场两种：
  A. 反向信号：同级别出现任一反向买卖点，下一根开盘离场（或先触发止损）；
  B. 固定 2R：止盈 = 入场 ± 2 × 初始风险（或先触发止损）。同一根 K 线内止损和止盈都触及时按止损算（保守）。
- 成本：每边 0.1%（手续费 + 滑点）。R = 扣成本后的盈亏 / 初始风险。
- 随机基准 1：每笔交易保留方向、止损距离（%）和持有时长（A）或止盈止损距离（B），把入场时间随机换到同级别
  任意一根 K 线，重复 N_SIM 次。这样扣除了 BTC 长期上涨带来的做多优势和"止损 + 盈亏比"结构本身的效果，
  比较的才是"缠论选的入场点"有没有价值。p 值 = 随机期望 ≥ 实际期望的比例。
- 随机基准 2（只对出场 A）：随机入场 + 同样的止损距离 + 同样的缠论反向信号出场。基准 1 的时间出场不会"看信号
  离场"，所以 A 胜过基准 1 可能只是出场规则的功劳；胜过基准 2 才说明缠论买卖点本身选对了入场时机。
- 每个信号独立计一笔（可能重叠持仓），统计的是单笔期望，不是资金曲线。

两项补充检验（2026-12-13，方案事先定好、不做寻优，只看日线和 4 小时）：
- 出场方法对比（只做多）：同一批入场、同一初始止损，只换出场规则——缠论反向信号、持有固定根数
  （= 缠论出场的持有中位）、收盘跌破同级别 20 / 50 均线、吊灯止损（入场后最高收盘 − 3×ATR14）、固定 2R。
  入场用缠论买点，以及 EXIT_POOL 个随机入场（止损距离从缠论买点抽样）；比较配对差的 90% 区间、
  去掉最好 5 笔后的差，以及随机入场下缠论出场胜过其他出场的比例。开盘离场（信号 / 到期 / 均线）先于同根 K 线的
  盘中止损；盘中止损与止盈同根触及时按止损算。
- 周期状态过滤：买点只在"低估·趋势向下 / 低估·趋势企稳 / 中性·趋势向上"三种状态里接受，卖点只在其余状态里接受
  （状态 = 入场前最后一根已收盘日线的状态，与日报同一规则）。比较过滤内外的期望（置换检验），
  以及"同样状态里随机入场 + 同样的缠论出场"。
"""

from __future__ import annotations

import logging
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from btc_analyze.scoring import regime
from btc_analyze.structure import chan, load_bars

log = logging.getLogger(__name__)

COST = 0.001
TARGET_R = 2.0
N_SIM = 1000
WINDOW_4H = None  # None = 全部历史；设为整数则只用最近若干根（更快，但窗口起点会产生伪信号）
MAX_LAG = 40
WARMUP = 60
LEVEL_DURATION = {"1w": pd.Timedelta(days=7), "1d": pd.Timedelta(days=1), "4h": pd.Timedelta(hours=4)}
LEVEL_NAME = {"1w": "周线", "1d": "日线", "4h": "4 小时"}
BUY_KINDS = ("一买", "二买", "三买")
SELL_KINDS = ("一卖", "二卖", "三卖")
PERIODS = [
    (pd.Timestamp("2000-01-01"), pd.Timestamp("2018-12-31"), "2018 及以前"),
    (pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-31"), "2019–2022"),
    (pd.Timestamp("2023-01-01"), pd.Timestamp("2100-01-01"), "2023 至今"),
]
EXIT_LEVELS = ("1d", "4h")
EXIT_RULES = {"chan": "缠论反向信号", "hold": "持有固定根数", "ma20": "跌破 20 均线", "ma50": "跌破 50 均线",
              "atr3": "吊灯止损 3×ATR", "2R": "固定 2R"}
EXIT_POOL = 6000
EXIT_MAXH = 4000
FAV_STATES = ("bottom", "recovery", "bull_mid")
FILTER_SIM = 300
_NUM = re.compile(r"([\d,]+(?:\.\d+)?)\s*$")


# ---------------- 逐 K 线前推的信号 ----------------

_BARS: pd.DataFrame | None = None
_WINDOW: int | None = None


def _init(bars: pd.DataFrame, window: int | None) -> None:
    global _BARS, _WINDOW
    _BARS, _WINDOW = bars, window


def _scan(rng: tuple[int, int]) -> list[tuple]:
    out = []
    for t in range(*rng):
        lo = 0 if _WINDOW is None else max(0, t + 1 - _WINDOW)
        r = chan.analyze(_BARS.iloc[lo : t + 1])
        for s in r.signals:
            if s.confirm_raw <= t - lo:
                out.append((t, s.kind, lo + s.raw, s.price, s.detail))
    return out


def walk_forward_signals(bars: pd.DataFrame, window: int | None, workers: int | None = None) -> tuple[pd.DataFrame, int]:
    """返回每个信号第一次出现的 K 线位置 seen，以及被丢弃的窗口伪信号数。"""
    n = len(bars)
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    step = max(50, (n - WARMUP) // (workers * 8) + 1)
    chunks = [(a, min(a + step, n)) for a in range(WARMUP, n, step)]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(bars, window)) as ex:
        rows = [row for part in ex.map(_scan, chunks) for row in part]
    rows.sort()
    seen: dict[tuple, tuple] = {}
    for t, kind, raw, price, detail in rows:
        seen.setdefault((kind, raw), (t, kind, raw, price, detail))
    df = pd.DataFrame(list(seen.values()), columns=["seen", "kind", "raw", "price", "detail"]).sort_values("seen")
    df["lag"] = df["seen"] - df["raw"]
    dropped = int((df["lag"] > MAX_LAG).sum())
    return df[df["lag"] <= MAX_LAG].reset_index(drop=True), dropped


# ---------------- 交易模拟 ----------------

def _stop_for(kind: str, price: float, detail: str) -> float | None:
    if kind in ("一买", "一卖"):
        return price
    m = _NUM.search(detail)
    return float(m.group(1).replace(",", "")) if m else None


@dataclass
class Px:
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray


def simulate(px: Px, entry_i: int, side: int, stop: float, target: float | None, exit_i: int | None) -> tuple[float, int, str] | None:
    """返回 (出场价, 出场位置, 原因)。side: 1 做多 / -1 做空。"""
    n = len(px.o)
    for i in range(entry_i, n):
        if exit_i is not None and i == exit_i:
            return px.o[i], i, "反向信号"
        if side == 1:
            if px.l[i] <= stop:
                if target is not None and px.o[i] >= target:
                    return px.o[i], i, "止盈"
                return min(px.o[i], stop), i, "止损"
            if target is not None and px.h[i] >= target:
                return max(px.o[i], target), i, "止盈"
        else:
            if px.h[i] >= stop:
                if target is not None and px.o[i] <= target:
                    return px.o[i], i, "止盈"
                return max(px.o[i], stop), i, "止损"
            if target is not None and px.l[i] <= target:
                return min(px.o[i], target), i, "止盈"
    return px.c[n - 1], n - 1, "未平仓"


def _r(entry: float, exit_px: float, side: int, risk: float) -> tuple[float, float]:
    ret = side * (exit_px / entry - 1) - 2 * COST
    return ret, ret * entry / risk


def trades_for(px: Px, idx: pd.DatetimeIndex, sigs: pd.DataFrame, mode: str) -> pd.DataFrame:
    rows = []
    n = len(px.o)
    for s in sigs.itertuples():
        side = 1 if s.kind in BUY_KINDS else -1
        entry_i = s.seen + 1
        if entry_i >= n:
            continue
        stop = _stop_for(s.kind, s.price, s.detail)
        entry = px.o[entry_i]
        if stop is None or (entry - stop) * side <= 0:
            rows.append({"kind": s.kind, "side": side, "time": idx[entry_i], "skipped": True})
            continue
        risk = abs(entry - stop)
        target = entry + side * TARGET_R * risk if mode == "2R" else None
        exit_i = None
        if mode == "signal":
            opp = sigs[(sigs["seen"] > s.seen) & sigs["kind"].isin(SELL_KINDS if side == 1 else BUY_KINDS)]
            if not opp.empty:
                exit_i = int(opp["seen"].iloc[0]) + 1
                exit_i = exit_i if exit_i < n else None
        exit_px, ei, why = simulate(px, entry_i, side, stop, target, exit_i)
        ret, r = _r(entry, exit_px, side, risk)
        rows.append({"kind": s.kind, "side": side, "time": idx[entry_i], "skipped": False, "entry": entry, "stop": stop,
                     "risk_pct": risk / entry, "exit": exit_px, "why": why, "hold": ei - entry_i + 1, "ret": ret, "R": r})
    return pd.DataFrame(rows)


def random_baseline(px: Px, tr: pd.DataFrame, mode: str, lo: int, rng: np.random.Generator,
                    opp_seen: dict | None = None) -> np.ndarray:
    """每次模拟返回随机入场的平均 R；tr 为已成交的交易。
    mode = "signal"：持有同样根数后离场；"2R"：同样的止盈止损；"chan_exit"：随机入场 + 同样的缠论反向信号出场
    （opp_seen[side] 为反向信号出现位置的有序数组），用来区分功劳在入场点还是出场规则。"""
    n = len(px.o)
    sides, risks, holds = tr["side"].to_numpy(), tr["risk_pct"].to_numpy(), tr["hold"].to_numpy()
    means = np.empty(N_SIM)
    for k in range(N_SIM):
        rs = np.empty(len(tr))
        for j in range(len(tr)):
            side, rp = sides[j], risks[j]
            hi_entry = max(lo + 1, n - 1 - holds[j]) if mode == "signal" else n - 2
            e = int(rng.integers(lo, hi_entry + 1))
            entry = px.o[e]
            stop = entry * (1 - side * rp)
            target = entry * (1 + side * TARGET_R * rp) if mode == "2R" else None
            # 实际交易在第 hold 根（含入场根）内离场；随机交易持有同样根数后开盘离场（至少持有 1 根）
            exit_i = min(e + max(holds[j] - 1, 1), n - 1) if mode == "signal" else None
            if mode == "chan_exit":
                arr = opp_seen[side]
                k2 = np.searchsorted(arr, e)
                exit_i = int(arr[k2]) + 1 if k2 < len(arr) and arr[k2] + 1 < n else None
            exit_px, _, _ = simulate(px, e, side, stop, target, exit_i)
            rs[j] = _r(entry, exit_px, side, entry * rp)[1]
        means[k] = rs.mean()
    return means


# ---------------- 补充 1：出场方法对比（只做多） ----------------

def _ext(bars: pd.DataFrame) -> dict:
    o, h, l, c = (bars[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    cs = pd.Series(c)
    return {"o": o, "h": h, "l": l, "c": c, "n": len(o), "atr": pd.Series(tr).rolling(14).mean().to_numpy(),
            "ma20": cs.rolling(20).mean().to_numpy(), "ma50": cs.rolling(50).mean().to_numpy()}


def _first(mask: np.ndarray) -> int | None:
    i = int(np.argmax(mask)) if mask.size else 0
    return i if mask.size and mask[i] else None


def exit_trade(P: dict, e: int, rp: float, rule: str, sell_seen: np.ndarray, hold_n: int) -> tuple[float, float, int]:
    """位置 e 开盘做多、止损距离 rp，按 rule 出场；返回 (R, 扣成本收益, 持有根数)。"""
    end = min(P["n"], e + EXIT_MAXH)
    o, h, l, c = P["o"][e:end], P["h"][e:end], P["l"][e:end], P["c"][e:end]
    L, entry = len(o), o[0]
    stop, risk = entry * (1 - rp), entry * rp
    lvl = np.full(L, stop)
    if rule == "atr3":  # 吊灯止损随收盘上移，作用于下一根
        trail = np.nan_to_num(np.maximum.accumulate(c) - 3 * P["atr"][e:end], nan=-np.inf)
        lvl[1:] = np.maximum(stop, np.maximum.accumulate(trail[:-1]))
    cand = []  # (位置, 成交价, 同根优先级)：开盘离场 0 < 盘中止损 1 < 盘中止盈 2
    j = _first(l <= lvl)
    if j is not None:
        cand.append((j, min(o[j], lvl[j]), 1))
    if rule == "2R":
        j = _first(h >= entry + TARGET_R * risk)
        if j is not None:
            cand.append((j, max(o[j], entry + TARGET_R * risk), 2))
    elif rule == "chan":
        k = np.searchsorted(sell_seen, e)
        if k < len(sell_seen) and sell_seen[k] + 1 - e < L:
            cand.append((int(sell_seen[k]) + 1 - e, o[sell_seen[k] + 1 - e], 0))
    elif rule == "hold":
        j = max(hold_n - 1, 1)
        if j < L:
            cand.append((j, o[j], 0))
    elif rule in ("ma20", "ma50"):
        j = _first(c < P[rule][e:end])
        if j is not None and j + 1 < L:
            cand.append((j + 1, o[j + 1], 0))
    i, px = (min(cand, key=lambda x: (x[0], x[2]))[:2]) if cand else (L - 1, c[-1])
    ret = px / entry - 1 - 2 * COST
    return ret * entry / risk, ret, i + 1


def exit_section(res: "LevelResult", bars: pd.DataFrame, seed: int = 5) -> list[str]:
    rng = np.random.default_rng(seed)
    tr = res.trades["signal"]
    tr = tr[(~tr["skipped"]) & (tr["side"] == 1)]
    if len(tr) < 30:
        return []
    P = _ext(bars)
    sell_seen = np.sort(res.signals.loc[res.signals["kind"].isin(SELL_KINDS), "seen"].to_numpy())
    hold_n = int(tr["hold"].median())
    pos = {t: i for i, t in enumerate(bars.index)}
    ent, rps = np.array([pos[t] for t in tr["time"]]), tr["risk_pct"].to_numpy()
    rent, rrp = rng.integers(WARMUP, P["n"] - 2, EXIT_POOL), rng.choice(rps, EXIT_POOL)
    act = {r: np.array([exit_trade(P, e, rp, r, sell_seen, hold_n) for e, rp in zip(ent, rps)]) for r in EXIT_RULES}
    rnd = {r: np.array([exit_trade(P, e, rp, r, sell_seen, hold_n)[0] for e, rp in zip(rent, rrp)]) for r in EXIT_RULES}
    k = len(ent)
    idx = rng.integers(0, EXIT_POOL, (2000, k))
    c = act["chan"][:, 0]
    top = np.argsort(c)[-5:]
    keep = np.setdiff1d(np.arange(k), top)
    md = [f"### {LEVEL_NAME[res.level]}（缠论买点 {k} 笔，固定持有 {hold_n} 根）", "",
          "| 出场 | 期望（R） | 去掉最好 5 笔 | 胜率 | 平均单笔 | 持有中位（根） | 缠论出场 − 本方案（90% 区间） | 去掉缠论最好 5 笔后之差 | 随机入场：期望（R） | 随机入场下缠论出场更好的比例 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r, name in EXIT_RULES.items():
        a = act[r]
        d = c - a[:, 0]
        bs = [d[rng.integers(0, k, k)].mean() for _ in range(2000)]
        ex5 = np.sort(a[:, 0])[:-5].mean()
        diff = "—" if r == "chan" else f"{d.mean():+.2f} [{np.percentile(bs, 5):+.2f}, {np.percentile(bs, 95):+.2f}]"
        dk = "—" if r == "chan" else f"{d[keep].mean():+.2f}"
        win = "—" if r == "chan" else f"{(rnd['chan'][idx].mean(1) > rnd[r][idx].mean(1)).mean():.0%}"
        md.append(f"| {name} | **{a[:, 0].mean():+.2f}** | {ex5:+.2f} | {(a[:, 0] > 0).mean():.0%} | {a[:, 1].mean():+.1%} | "
                  f"{np.median(a[:, 2]):.0f} | {diff} | {dk} | {rnd[r].mean():+.2f} | {win} |")
    md += ["", f"缠论出场最好 5 笔：{', '.join(f'{x:.1f}R' for x in np.sort(c[top])[::-1])}，占总 R 的 {c[top].sum() / c.sum():.0%}。", "",
           "分段（期望 R）：", "", "| 时段 | 笔数 | " + " | ".join(EXIT_RULES.values()) + " |",
           "|---|---|" + "---|" * len(EXIT_RULES)]
    tt = tr["time"].to_numpy()
    for a0, b0, lab in PERIODS:
        m = (tt >= np.datetime64(a0)) & (tt <= np.datetime64(b0))
        if m.any():
            md.append(f"| {lab} | {m.sum()} | " + " | ".join(f"{act[r][m, 0].mean():+.2f}" for r in EXIT_RULES) + " |")
    return md + [""]


# ---------------- 补充 2：周期状态过滤 ----------------

def _state_at(states: pd.Series, t) -> str | None:
    """入场时已收盘的最后一根日线的状态。"""
    return states.get((pd.Timestamp(t) - pd.Timedelta(days=1)).floor("D"))


def _perm_p(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, reps: int = 5000) -> float:
    allr, d, k = np.r_[a, b], a.mean() - b.mean(), len(a)
    sims = [(lambda x: x[:k].mean() - x[k:].mean())(rng.permutation(allr)) for _ in range(reps)]
    return float((np.array(sims) >= d).mean())


def _random_in(px: Px, tr: pd.DataFrame, allowed: np.ndarray, opp_seen: dict, rng: np.random.Generator) -> np.ndarray:
    """随机入场限定在 allowed 位置，同止损距离 + 同样的缠论反向信号出场；返回每次模拟的平均 R。"""
    n = len(px.o)
    pool = allowed[allowed <= n - 2]
    means = np.empty(FILTER_SIM)
    for k in range(FILTER_SIM):
        rs = []
        for side, rp in zip(tr["side"].to_numpy(), tr["risk_pct"].to_numpy()):
            e = int(pool[rng.integers(len(pool))])
            entry = px.o[e]
            arr = opp_seen[side]
            k2 = np.searchsorted(arr, e)
            exit_i = int(arr[k2]) + 1 if k2 < len(arr) and arr[k2] + 1 < n else None
            exit_px, _, _ = simulate(px, e, side, entry * (1 - side * rp), None, exit_i)
            rs.append(_r(entry, exit_px, side, entry * rp)[1])
        means[k] = np.mean(rs)
    return means


def filter_section(res: "LevelResult", bars: pd.DataFrame, states: pd.Series, seed: int = 11) -> list[str]:
    rng = np.random.default_rng(seed)
    px = Px(*(bars[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close")))
    bar_state = np.array([_state_at(states, t) for t in bars.index], dtype=object)
    opp_seen = {1: np.sort(res.signals.loc[res.signals["kind"].isin(SELL_KINDS), "seen"].to_numpy()),
                -1: np.sort(res.signals.loc[res.signals["kind"].isin(BUY_KINDS), "seen"].to_numpy())}
    tr = res.trades["signal"]
    tr = tr[~tr["skipped"]].copy()
    tr["state"] = [_state_at(states, t) for t in tr["time"]]
    md = []
    for side, name in ((1, "买点"), (-1, "卖点")):
        g = tr[(tr["side"] == side) & tr["state"].notna()]
        ok = set(FAV_STATES) if side == 1 else set(regime.STATES) - set(FAV_STATES)
        inn = g["state"].isin(ok)
        gi, go = g[inn], g[~inn]
        if len(gi) < 5 or len(go) < 5:
            continue
        allowed = np.where(np.isin(bar_state, list(ok)))[0]
        allowed = allowed[allowed >= WARMUP]
        base = _random_in(px, gi, allowed, opp_seen, rng)
        segs = []
        for a0, b0, lab in PERIODS:
            si, so = gi[(gi["time"] >= a0) & (gi["time"] <= b0)], go[(go["time"] >= a0) & (go["time"] <= b0)]
            segs.append(f"{lab} {si['R'].mean():+.2f} / {so['R'].mean():+.2f}" if len(si) and len(so) else f"{lab} —")
        md.append(f"| {LEVEL_NAME[res.level]} | {name} | {len(gi)} 笔 **{gi['R'].mean():+.2f}** | {len(go)} 笔 {go['R'].mean():+.2f} | "
                  f"{_perm_p(gi['R'].to_numpy(), go['R'].to_numpy(), rng):.2f} | {base.mean():+.2f} | {(base >= gi['R'].mean()).mean():.2f} | "
                  + "；".join(segs) + " |")
    return md


def supplement(results: list["LevelResult"], bars_by_level: dict, states: pd.Series | None) -> str:
    md = ["## 补充 1：出场方法对比（只做多）", "",
          "同一批缠论买点、同一初始止损（缠论止损位），只换出场规则；另用 "
          f"{EXIT_POOL} 个随机入场（止损距离从缠论买点抽样）检验结论是否依赖缠论买点。"
          "参数都取常用默认值，不做寻优。90% 区间为逐笔配对差的自助法区间（同期持仓有重叠，区间偏窄）。", ""]
    for res in results:
        if res.level in EXIT_LEVELS:
            md += exit_section(res, bars_by_level[res.level])
    if states is not None:
        names = "、".join(regime.STATES[k][0] for k in FAV_STATES)
        md += ["## 补充 2：按周期状态过滤（出场 A）", "",
               f"买点只在 {names} 里接受，卖点只在其余状态里接受；状态 = 入场前最后一根已收盘日线的状态（含滞后带和确认期，与日报一致）。"
               f"置换检验 p = 随机分组后过滤内外之差 ≥ 实际之差的比例；同状态随机基准 {FILTER_SIM} 次。", "",
               "| 级别 | 方向 | 过滤内 | 过滤外 | 内外之差 p | 同状态随机入场 + 缠论出场 | p | 分段（内 / 外） |",
               "|---|---|---|---|---|---|---|---|"]
        for res in results:
            if res.level in EXIT_LEVELS:
                md += filter_section(res, bars_by_level[res.level], states)
        md.append("")
    return "\n".join(md)


# ---------------- 汇总 ----------------

def _stats(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"n": 0}
    win, loss = t[t["R"] > 0], t[t["R"] <= 0]
    avg_w = win["R"].mean() if len(win) else 0.0
    avg_l = -loss["R"].mean() if len(loss) else 0.0
    return {
        "n": len(t), "win": len(win) / len(t), "avg_w": avg_w, "avg_l": avg_l,
        "payoff": avg_w / avg_l if avg_l > 0 else float("inf"),
        "exp_R": t["R"].mean(), "med_R": t["R"].median(), "avg_ret": t["ret"].mean(),
        "risk": t["risk_pct"].median(), "hold": t["hold"].median(),
        "pf": win["R"].sum() / -loss["R"].sum() if len(loss) and loss["R"].sum() < 0 else float("inf"),
        "exp_R_ex5": t["R"].sort_values().iloc[:-5].mean() if len(t) > 10 else float("nan"),
    }


def _bp(base: np.ndarray | None, actual: float) -> tuple[str, str]:
    if base is None:
        return "", ""
    return f"{base.mean():+.2f}", f"{(base >= actual).mean():.2f}"


def _row(label: str, st: dict, bases: list) -> str:
    if st.get("n", 0) == 0:
        return f"| {label} | 0 |" + " |" * (9 + 2 * len(bases))
    ex5 = f"{st['exp_R_ex5']:+.2f}" if st["exp_R_ex5"] == st["exp_R_ex5"] else ""
    cells = [c for b in bases for c in _bp(b, st["exp_R"])]
    return (f"| {label} | {st['n']} | {st['win']:.0%} | {st['avg_w']:.2f} / {st['avg_l']:.2f} | {st['payoff']:.2f} | "
            f"**{st['exp_R']:+.2f}** | {ex5} | {st['avg_ret']:+.1%} | {st['risk']:.1%} | {st['hold']:.0f} | " + " | ".join(cells) + " |")


def _header(mode: str) -> str:
    cols = ["信号", "笔数", "胜率", "平均盈 / 亏（R）", "盈亏比", "期望（R）", "去掉最好 5 笔", "平均单笔", "止损距离中位", "持有中位（根）"]
    if mode == "signal":
        cols += ["随机入场 + 同持有期", "p", "随机入场 + 缠论出场", "p"]
    else:
        cols += ["随机入场 + 同止盈止损", "p"]
    return "| " + " | ".join(cols) + " |\n" + "|---" * len(cols) + "|"


@dataclass
class LevelResult:
    level: str
    bars: int
    start: pd.Timestamp
    signals: pd.DataFrame
    dropped: int
    trades: dict          # mode -> DataFrame
    seconds: float


def closed(bars: pd.DataFrame, level: str, now: pd.Timestamp) -> pd.DataFrame:
    return bars[bars.index + LEVEL_DURATION[level] <= now]


def run_level(bars: pd.DataFrame, level: str) -> LevelResult:
    t0 = time.time()
    window = WINDOW_4H if level == "4h" else None  # 周线、日线始终用全部历史
    sigs, dropped = walk_forward_signals(bars, window)
    px = Px(*(bars[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close")))
    trades = {m: trades_for(px, bars.index, sigs, m) for m in ("signal", "2R")}
    return LevelResult(level, len(bars), bars.index[0], sigs, dropped, trades, time.time() - t0)


def render(results: list[LevelResult], bars_by_level: dict, seed: int = 7) -> str:
    rng = np.random.default_rng(seed)
    md = ["# 缠论买卖点策略回测", "",
          f"生成于 {time.strftime('%Y-%m-%d %H:%M')}。规则见 `src/btc_analyze/chan_backtest.py` 开头说明。", "",
          "- 信号逐 K 线前推，第一次出现后下一根开盘入场（会交易到之后被重绘掉的信号）；",
          f"- 止损：一买 / 二买 = 一买低点，三买 = 中枢上沿 ZG（卖点对称做空）；每边成本 {COST:.1%}；",
          "- 出场 A：同级别反向信号下一根开盘离场；出场 B：固定 2R 止盈；",
          f"- 随机基准（{N_SIM} 次，入场时间随机，同方向、同止损距离）：A 有两种——同持有期离场、"
          "同样的缠论反向信号离场（后者区分功劳在入场点还是出场规则）；B 用同样的止盈止损。"
          "p 值 = 随机期望 ≥ 实际期望的比例，< 0.05 才算明显好于随机；",
          "- 「去掉最好 5 笔」看结果是否靠少数几笔大赚撑着；",
          "- 期望（R）> 0 只说明扣成本后赚钱；要和随机期望比，才知道是缠论的功劳还是 BTC 上涨 + 止损结构的功劳。", ""]
    summary = []
    for res in results:
        bars = bars_by_level[res.level]
        px = Px(*(bars[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close")))
        name = LEVEL_NAME[res.level]
        sig_counts = res.signals["kind"].value_counts()
        md += [f"## {name}", "",
               f"K 线 {res.bars} 根（{res.start:%Y-%m-%d} 起），前推信号 {len(res.signals)} 个"
               f"（{', '.join(f'{k} {sig_counts.get(k, 0)}' for k in BUY_KINDS + SELL_KINDS)}），"
               f"丢弃窗口伪信号 {res.dropped} 个；信号极值到出现的滞后中位 {res.signals['lag'].median():.0f} 根。用时 {res.seconds:.0f}s。", ""]
        for mode, title in (("signal", "出场 A：反向信号"), ("2R", "出场 B：固定 2R")):
            tr = res.trades[mode]
            if tr.empty:
                continue
            done = tr[~tr["skipped"]]
            skipped = int(tr["skipped"].sum())
            md += [f"### {title}", "", f"入场时已越过止损而跳过 {skipped} 个。", "", _header(mode)]
            opp_seen = {1: np.sort(res.signals.loc[res.signals["kind"].isin(SELL_KINDS), "seen"].to_numpy()),
                        -1: np.sort(res.signals.loc[res.signals["kind"].isin(BUY_KINDS), "seen"].to_numpy())}
            groups = [(k, done[done["kind"] == k]) for k in BUY_KINDS + SELL_KINDS]
            groups += [("**全部买点（做多）**", done[done["side"] == 1]), ("**全部卖点（做空）**", done[done["side"] == -1])]
            for label, g in groups:
                st = _stats(g)
                ok = len(g) >= 5
                bases = [random_baseline(px, g, mode, WARMUP, rng) if ok else None]
                if mode == "signal":
                    bases.append(random_baseline(px, g, "chan_exit", WARMUP, rng, opp_seen) if ok else None)
                md.append(_row(label, st, bases))
                if label.startswith("**") and st.get("n", 0):
                    summary.append((name, title, label.strip("*"), st, bases))
            md += ["", "分段（全部买点 / 全部卖点的期望 R）：", "",
                   "| 时段 | 买点笔数 | 买点期望 | 卖点笔数 | 卖点期望 |", "|---|---|---|---|---|"]
            for a, b, lab in PERIODS:
                seg = done[(done["time"] >= a) & (done["time"] <= b)]
                bs, ss = _stats(seg[seg["side"] == 1]), _stats(seg[seg["side"] == -1])
                f = lambda s: (str(s["n"]), f"{s['exp_R']:+.2f}") if s.get("n") else ("0", "")
                md.append(f"| {lab} | {f(bs)[0]} | {f(bs)[1]} | {f(ss)[0]} | {f(ss)[1]} |")
            why = done["why"].value_counts(normalize=True)
            md += ["", "出场原因：" + "、".join(f"{k} {v:.0%}" for k, v in why.items()), ""]
    md += ["## 汇总", "", "随机 1 = 同持有期（A）或同止盈止损（B）；随机 2 = 随机入场 + 同样的缠论反向信号出场（只对 A）。", "",
           "| 级别 | 出场 | 方向 | 笔数 | 胜率 | 盈亏比 | 期望（R） | 去掉最好 5 笔 | 随机 1 | p | 随机 2 | p |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, title, label, st, bases in summary:
        cells = [c for b in bases for c in _bp(b, st["exp_R"])] + ([""] * 2 if len(bases) == 1 else [])
        ex5 = f"{st['exp_R_ex5']:+.2f}" if st["exp_R_ex5"] == st["exp_R_ex5"] else ""
        md.append(f"| {name} | {title.split('：')[1]} | {label} | {st['n']} | {st['win']:.0%} | {st['payoff']:.2f} | "
                  f"{st['exp_R']:+.2f} | {ex5} | " + " | ".join(cells) + " |")
    md.append("")
    return "\n".join(md)


def run(store, levels=("1w", "1d", "4h")) -> tuple[str, dict]:
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    bars_by_level = {lv: closed(load_bars(store, lv), lv, now) for lv in levels}
    results = []
    for lv in levels:
        res = run_level(bars_by_level[lv], lv)
        log.info("%s：信号 %d 个，用时 %.0fs", lv, len(res.signals), res.seconds)
        results.append(res)
    states = None
    try:
        sc = store.con.execute("SELECT date, key, value FROM scores WHERE key IN ('C', 'T')").df()
        if not sc.empty:
            lay = sc.pivot(index="date", columns="key", values="value")
            lay.index = pd.DatetimeIndex(lay.index)
            states = regime.state_series(lay.sort_index()).dropna()
    except Exception:  # noqa: BLE001 —— 还没跑过 report 时没有分数
        log.warning("没有周期状态分数，跳过状态过滤检验")
    md = render(results, bars_by_level) + "\n" + supplement(results, bars_by_level, states)
    return md, {r.level: r for r in results}
