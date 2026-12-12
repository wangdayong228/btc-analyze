"""缠论（笔级别）：包含处理 → 分型 → 笔 → 中枢 → 走势类型 → 背驰 → 三类买卖点。

约定与取舍（流派分歧处取最常见、最易程序化的做法）：
- 包含处理：方向由前两根处理后 K 线的高点比较决定，向上取高高/低高，向下取高低/低低。
- 分型：处理后三根 K 线，中间一根高点最高为顶分型、低点最低为底分型。
- 笔：顶底分型方向相反、中间 K 线（处理后）的位置相差 ≥ min_gap（默认 3，即两个分型不共用 K 线，
  "新笔"标准；设为 4 即"老笔"，要求中间至少一根独立 K 线），两个分型中间 K 线的区间不互相包含，
  且向上笔终点高于起点。与 czsc 1.0.2 在 BTC 日线、4 小时上对照：czsc 的笔端点 97% 在这里出现，
  这里另有约 25% 的小幅次级笔（中位幅度约 7%）是 czsc 合并掉的。
  出现同向且更极端的分型时，上一笔的终点延伸到新分型。
- 中枢：连续三笔的价格重叠区间 [ZD, ZG]，ZG = 三笔高点的最小值，ZD = 三笔低点的最大值；之后与
  [ZD, ZG] 有重叠的笔都算中枢延伸。用笔中枢代替线段中枢，高级别方向由更大周期的笔中枢判断（区间套）。
- 走势类型：相邻中枢 [ZD, ZG] 不重叠且同向的 ≥ 2 个中枢为趋势，否则为盘整。
- 背驰：离开中枢的笔与进入中枢的笔同向、且创出新极值，但 MACD 柱面积更小。
- 买卖点（卖点对称）：
  一买 = 中枢的离开笔与进入笔同向（向下）并创新低，但力度更弱；二买 = 一买后第一个下跌笔不破一买低点；
  三买 = 向上离开中枢后，下一笔回调低点不回到 ZG 之下（即中枢之后第一个不重叠的下跌笔）。

注意：最后一笔可能继续延伸，分型也要后一根 K 线确认，所以最新的笔和信号会"重绘"。每个信号都记录了
确认时间（confirmed_at），回测时只能用确认之后的信息。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class MBar:
    """包含处理后的 K 线。*_idx 为原始 K 线位置。"""

    high: float
    low: float
    hi_idx: int
    lo_idx: int
    first_idx: int
    last_idx: int


@dataclass
class Fx:
    kind: str          # top / bottom
    m: int             # 处理后 K 线序号
    raw: int           # 极值所在的原始 K 线位置
    price: float       # 顶分型取高点，底分型取低点
    high: float        # 分型中间那根（处理后）K 线的区间，用于判断两个分型是否互相包含
    low: float
    confirm_raw: int   # 确认分型的原始 K 线位置（右侧 K 线出现）


@dataclass
class Bi:
    start: Fx
    end: Fx
    area: float = 0.0   # 同向 MACD 柱面积（力度）

    @property
    def direction(self) -> str:
        return "up" if self.start.kind == "bottom" else "down"

    @property
    def high(self) -> float:
        return max(self.start.price, self.end.price)

    @property
    def low(self) -> float:
        return min(self.start.price, self.end.price)


@dataclass
class Zs:
    """笔中枢：bis[start:end+1] 构成。"""

    start: int
    end: int
    zg: float
    zd: float
    gg: float
    dd: float


@dataclass
class Signal:
    kind: str           # 一买 / 二买 / 三买 / 一卖 / 二卖 / 三卖
    raw: int            # 信号所在 K 线（分型极值）
    price: float
    confirm_raw: int
    detail: str = ""


@dataclass
class ChanResult:
    bars: pd.DataFrame
    bis: list[Bi]
    zss: list[Zs]
    signals: list[Signal]
    macd_hist: np.ndarray
    extra: dict = field(default_factory=dict)


def _included(h1: float, l1: float, h2: float, l2: float) -> bool:
    return (h1 >= h2 and l1 <= l2) or (h1 <= h2 and l1 >= l2)


def merge_bars(high: np.ndarray, low: np.ndarray) -> list[MBar]:
    out: list[MBar] = []
    for i in range(len(high)):
        h, l = float(high[i]), float(low[i])
        if out and _included(out[-1].high, out[-1].low, h, l):
            last = out[-1]
            up = len(out) < 2 or out[-1].high > out[-2].high
            if up:
                nh, nl = max(last.high, h), max(last.low, l)
            else:
                nh, nl = min(last.high, h), min(last.low, l)
            out[-1] = MBar(
                nh, nl,
                last.hi_idx if nh == last.high else i,
                last.lo_idx if nl == last.low else i,
                last.first_idx, i,
            )
        else:
            out.append(MBar(h, l, i, i, i, i))
    return out


def find_fractals(mb: list[MBar]) -> list[Fx]:
    fxs: list[Fx] = []
    for i in range(1, len(mb) - 1):
        a, b, c = mb[i - 1], mb[i], mb[i + 1]
        if b.high > a.high and b.high > c.high:
            fxs.append(Fx("top", i, b.hi_idx, b.high, b.high, b.low, c.first_idx))
        elif b.low < a.low and b.low < c.low:
            fxs.append(Fx("bottom", i, b.lo_idx, b.low, b.high, b.low, c.first_idx))
    return fxs


def _valid_bi(a: Fx, b: Fx, min_gap: int) -> bool:
    if b.m - a.m < min_gap:
        return False
    if _included(a.high, a.low, b.high, b.low):
        return False
    return b.price > a.price if a.kind == "bottom" else b.price < a.price


def build_bis(fxs: list[Fx], min_gap: int = 3) -> list[Bi]:
    bis: list[Bi] = []
    anchor: Fx | None = None
    for fx in fxs:
        if anchor is None:
            anchor = fx
            continue
        if fx.kind == anchor.kind:
            more_extreme = fx.price > anchor.price if fx.kind == "top" else fx.price < anchor.price
            if more_extreme:
                if bis and bis[-1].end is anchor:
                    bis[-1].end = fx  # 笔的延伸
                anchor = fx
            continue
        if _valid_bi(anchor, fx, min_gap):
            bis.append(Bi(anchor, fx))
            anchor = fx
    return bis


def macd_hist(close: pd.Series) -> np.ndarray:
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    return (dif - dif.ewm(span=9, adjust=False).mean()).to_numpy()


def _area(hist: np.ndarray, start: int, end: int, direction: str) -> float:
    seg = hist[start : end + 1]
    return float(seg[seg > 0].sum()) if direction == "up" else float(-seg[seg < 0].sum())


def find_zhongshu(bis: list[Bi]) -> list[Zs]:
    zss: list[Zs] = []
    i = 0
    while i + 2 < len(bis):
        trio = bis[i : i + 3]
        zg = min(b.high for b in trio)
        zd = max(b.low for b in trio)
        if zg <= zd:
            i += 1
            continue
        j = i + 3
        while j < len(bis) and bis[j].low <= zg and bis[j].high >= zd:
            j += 1
        members = bis[i:j]
        zss.append(Zs(i, j - 1, zg, zd, max(b.high for b in members), min(b.low for b in members)))
        i = j  # 离开笔可以参与下一个中枢
    return zss


def zs_relation(prev: Zs, cur: Zs) -> str:
    if cur.zd > prev.zg:
        return "up"
    if cur.zg < prev.zd:
        return "down"
    return "overlap"


def trend_state(zss: list[Zs]) -> tuple[str, int]:
    """返回 (走势类型, 连续同向中枢个数)。"""
    if not zss:
        return "无中枢", 0
    n, direction = 1, None
    for k in range(len(zss) - 1, 0, -1):
        rel = zs_relation(zss[k - 1], zss[k])
        if rel == "overlap" or (direction is not None and rel != direction):
            break
        direction = rel
        n += 1
    if n >= 2:
        return ("上涨趋势" if direction == "up" else "下跌趋势"), n
    return "盘整", 1


def find_signals(bis: list[Bi], zss: list[Zs]) -> list[Signal]:
    """在每个中枢上找买卖点。中枢成员 bis[s..e]，进入笔 bis[s-1]。
    按中枢延伸规则，从中枢内部出发的笔都是成员，所以：
    - 离开笔是成员中核心三笔之后（s+3, s+5, ...）与进入笔同向、并创出新极值的笔；
    - 中枢之后第一笔 bis[e+1] 与中枢不重叠，它就是三买/三卖的回抽笔。"""
    sigs: list[Signal] = []
    for k, z in enumerate(zss):
        prev_rel = zs_relation(zss[k - 1], z) if k > 0 else None
        if z.start > 0:
            b_in = bis[z.start - 1]
            tag = "趋势" if prev_rel == ("down" if b_in.direction == "down" else "up") else "盘整"
            extreme = b_in.low if b_in.direction == "down" else b_in.high
            for m in range(z.start + 3, z.end + 1, 2):  # 与进入笔同向的非核心成员
                leave = bis[m]
                if b_in.direction == "down" and leave.low < extreme:
                    extreme = leave.low
                    ratio = leave.area / b_in.area if b_in.area > 0 else float("inf")
                    if ratio < 1:
                        sigs.append(Signal("一买", leave.end.raw, leave.end.price, leave.end.confirm_raw, f"{tag}背驰，力度比 {ratio:.2f}"))
                        _second_point(bis, m, sigs, buy=True)
                elif b_in.direction == "up" and leave.high > extreme:
                    extreme = leave.high
                    ratio = leave.area / b_in.area if b_in.area > 0 else float("inf")
                    if ratio < 1:
                        sigs.append(Signal("一卖", leave.end.raw, leave.end.price, leave.end.confirm_raw, f"{tag}背驰，力度比 {ratio:.2f}"))
                        _second_point(bis, m, sigs, buy=False)
        # 三买 / 三卖：中枢之后第一笔回抽不回到中枢
        if z.end + 1 < len(bis):
            back = bis[z.end + 1]
            if back.direction == "down" and back.low > z.zg:
                sigs.append(Signal("三买", back.end.raw, back.end.price, back.end.confirm_raw, f"回抽低点高于 ZG {z.zg:,.0f}"))
            if back.direction == "up" and back.high < z.zd:
                sigs.append(Signal("三卖", back.end.raw, back.end.price, back.end.confirm_raw, f"反抽高点低于 ZD {z.zd:,.0f}"))
    sigs.sort(key=lambda s: s.confirm_raw)
    return sigs


def _second_point(bis: list[Bi], first_idx: int, sigs: list[Signal], buy: bool) -> None:
    """一买（一卖）之后第一个同向回调笔不破一买低点（一卖高点）即二买（二卖）。"""
    j = first_idx + 2
    if j >= len(bis):
        return
    first, back = bis[first_idx], bis[j]
    if buy and back.low > first.low:
        sigs.append(Signal("二买", back.end.raw, back.end.price, back.end.confirm_raw, f"未破一买低点 {first.low:,.0f}"))
    if not buy and back.high < first.high:
        sigs.append(Signal("二卖", back.end.raw, back.end.price, back.end.confirm_raw, f"未破一卖高点 {first.high:,.0f}"))


def analyze(bars: pd.DataFrame, min_gap: int = 3) -> ChanResult:
    """bars: 按时间排序、index 为时间、含 high/low/close 列的 K 线。"""
    bars = bars.sort_index()
    mb = merge_bars(bars["high"].to_numpy(), bars["low"].to_numpy())
    fxs = find_fractals(mb)
    bis = build_bis(fxs, min_gap)
    hist = macd_hist(bars["close"])
    for b in bis:
        b.area = _area(hist, b.start.raw, b.end.raw, b.direction)
    zss = find_zhongshu(bis)
    signals = find_signals(bis, zss)
    return ChanResult(bars=bars, bis=bis, zss=zss, signals=signals, macd_hist=hist)


def current_state(r: ChanResult) -> dict:
    """当前结构：走势类型、最新中枢与价格位置、最后一笔、未完成的一段、离开段的背驰情况。"""
    bars, bis, zss = r.bars, r.bis, r.zss
    ts = bars.index
    close = float(bars["close"].iloc[-1])
    state: dict = {"close": close, "bar_time": ts[-1], "bi_count": len(bis), "zs_count": len(zss)}
    trend, n = trend_state(zss)
    state["trend"], state["trend_zs_count"] = trend, n
    if bis:
        last = bis[-1]
        state["last_bi"] = {
            "direction": last.direction,
            "start": ts[last.start.raw], "start_price": last.start.price,
            "end": ts[last.end.raw], "end_price": last.end.price,
            "change_pct": (last.end.price / last.start.price - 1) * 100,
        }
        # 最后一笔之后尚未成笔的走势
        seg = bars.iloc[last.end.raw + 1 :]
        if not seg.empty:
            if last.direction == "up":
                ext = float(seg["low"].min())
                state["pending"] = {"direction": "down", "extreme": ext, "extreme_time": seg["low"].idxmin(), "change_pct": (ext / last.end.price - 1) * 100,
                                    "bars": len(seg), "breaks_last_bi_start": ext < last.start.price}
            else:
                ext = float(seg["high"].max())
                state["pending"] = {"direction": "up", "extreme": ext, "extreme_time": seg["high"].idxmax(), "change_pct": (ext / last.end.price - 1) * 100,
                                    "bars": len(seg), "breaks_last_bi_start": ext > last.start.price}
    if zss:
        z = zss[-1]
        state["last_zs"] = {"zg": z.zg, "zd": z.zd, "gg": z.gg, "dd": z.dd,
                            "start": ts[bis[z.start].start.raw], "end": ts[bis[z.end].end.raw],
                            "bi_count": z.end - z.start + 1}
        state["position"] = "中枢上方" if close > z.zg else ("中枢下方" if close < z.zd else "中枢内")
        # 走势类型与当前位置矛盾时（趋势后跌破/升破最后中枢）标出转折
        if trend == "上涨趋势" and close < z.zd:
            state["trend_note"] = "上涨趋势后跌破最后中枢，转折中"
        elif trend == "下跌趋势" and close > z.zg:
            state["trend_note"] = "下跌趋势后升破最后中枢，转折中"
        # 当前离开段与进入段的力度比较（判断正在发生的背驰）
        leave_dir = "down" if close < z.zd else ("up" if close > z.zg else None)
        if z.start > 0 and bis and leave_dir is not None:
            b_in = bis[z.start - 1]
            last = bis[-1]
            if b_in.direction == leave_dir and b_in.area > 0:
                # 离开段从最后一个仍在中枢一侧的摆动点算起：向上离开取最后一个 ≤ ZG 的笔端点，向下取最后一个 ≥ ZD 的
                pts = [(bi.start.raw, bi.start.price) for bi in bis] + [(last.end.raw, last.end.price)]
                inside = [raw for raw, px in pts if (px <= z.zg if leave_dir == "up" else px >= z.zd)]
                start_raw = inside[-1] if inside else bis[z.end].end.raw
                area = _area(r.macd_hist, start_raw, len(bars) - 1, leave_dir)
                seg = bars.iloc[start_raw:]
                new_ext = (seg["low"].min() < b_in.low) if leave_dir == "down" else (seg["high"].max() > b_in.high)
                state["divergence"] = {
                    "direction": leave_dir,
                    "since": ts[start_raw],
                    "area_ratio": area / b_in.area,
                    "new_extreme": bool(new_ext),
                    "diverging": bool(new_ext and area < b_in.area),
                }
    state["recent_signals"] = [
        {"kind": s.kind, "time": ts[s.raw], "price": s.price, "confirmed_at": ts[min(s.confirm_raw, len(ts) - 1)], "detail": s.detail}
        for s in r.signals[-5:]
    ]
    return state


BI_COLS = ["start", "end", "direction", "start_price", "end_price", "macd_area", "confirmed_at"]
ZS_COLS = ["start", "end", "zg", "zd", "gg", "dd", "bi_count"]
SIGNAL_COLS = ["time", "kind", "price", "confirmed_at", "detail"]


def bis_frame(r: ChanResult) -> pd.DataFrame:
    ts = r.bars.index
    return pd.DataFrame(
        [
            {
                "start": ts[b.start.raw], "end": ts[b.end.raw], "direction": b.direction,
                "start_price": b.start.price, "end_price": b.end.price, "macd_area": b.area,
                "confirmed_at": ts[min(b.end.confirm_raw, len(ts) - 1)],
            }
            for b in r.bis
        ],
        columns=BI_COLS,
    )


def zs_frame(r: ChanResult) -> pd.DataFrame:
    ts = r.bars.index
    return pd.DataFrame(
        [
            {"start": ts[r.bis[z.start].start.raw], "end": ts[r.bis[z.end].end.raw],
             "zg": z.zg, "zd": z.zd, "gg": z.gg, "dd": z.dd, "bi_count": z.end - z.start + 1}
            for z in r.zss
        ],
        columns=ZS_COLS,
    )


def signals_frame(r: ChanResult) -> pd.DataFrame:
    ts = r.bars.index
    return pd.DataFrame(
        [
            {"time": ts[s.raw], "kind": s.kind, "price": s.price,
             "confirmed_at": ts[min(s.confirm_raw, len(ts) - 1)], "detail": s.detail}
            for s in r.signals
        ],
        columns=SIGNAL_COLS,
    )
