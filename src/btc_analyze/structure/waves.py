"""艾略特波浪：在摆动点（缠论笔的端点）上枚举计数，用铁律过滤、斐波那契比例打分。

只做两件事：给出最可能的 1～2 种计数，以及每种计数的失效价位和目标区间。波浪是所有理论里主观性
最强的，这里的结果只用于构建情景，不单独作为方向依据。

规则（向上推动浪，向下对称）：
- 铁律：浪 2 不破浪 1 起点；浪 3 不是 1/3/5 中最短的；浪 4 不进入浪 1 区间；浪 3、浪 5 创新高。
- 打分：浪 2 回撤浪 1 约 0.5～0.618；浪 3 约为浪 1 的 1.618 / 2.618 倍；浪 4 回撤浪 3 约 0.382；
  浪 5 约等于浪 1 或 0.618 ×（浪 0 到浪 3）；B 回撤 A 约 0.5～0.786；C 约等于 A 或 1.618 × A。
- 合理性上限（非铁律，用来排除明显不同级别的计数）：浪 3 ≤ 4.5 × 浪 1，浪 5 ≤ 4.5 × 浪 1，C ≤ 3 × A。
- 起点须是窗口内的极值；能解释更多摆动点、且起点更显著的计数加分。
- 最后一个摆动点之后尚未成笔的走势（pending）用来检验：已越过失效价的计数直接剔除。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

LABELS = ["0", "1", "2", "3", "4", "5", "A", "B", "C"]


@dataclass
class WaveCount:
    direction: str               # 推动浪方向 up / down
    points: list[tuple]          # [(time, price, label)]
    score: float
    position: str                # 当前所处位置的描述
    invalidation: float | None   # 跌破/升破即计数失效（铁律）
    warning: float | None        # 回到最近一个浪的端点，说明当前浪的假设存疑
    targets: list[tuple] = field(default_factory=list)  # [(说明, 价格)]
    progress: str = ""           # 当前未成笔的走势进行到哪里
    ratios: dict = field(default_factory=dict)


def _closeness(x: float, ideals: list[float], tol: float) -> float:
    """x 与最接近的理想比例的接近程度，0～1。"""
    if x is None or not math.isfinite(x) or x <= 0:
        return 0.0
    d = min(abs(math.log(x / i)) for i in ideals)
    return math.exp(-((d / tol) ** 2))


def _check(prices: list[float], up: bool) -> tuple[bool, dict, list[float]]:
    """检查一组点（从浪 0 开始）是否满足推动浪 + ABC 的规则，返回 (是否有效, 比例, 各项得分)。"""
    s = 1 if up else -1
    p = [s * x for x in prices]  # 统一成向上处理
    n = len(p)
    r, scores = {}, []
    if n < 3:
        return False, r, scores
    if not p[1] > p[0]:
        return False, r, scores
    w1 = p[1] - p[0]
    # 浪 2
    if not (p[0] < p[2] < p[1]):
        return False, r, scores
    r["r2"] = (p[1] - p[2]) / w1
    scores.append(_closeness(r["r2"], [0.5, 0.618], 0.35))
    if n >= 4:
        if not p[3] > p[1]:
            return False, r, scores
        w3 = p[3] - p[2]
        r["w3/w1"] = w3 / w1
        if r["w3/w1"] > 4.5:
            return False, r, scores
        scores.append(_closeness(r["w3/w1"], [1.618, 2.618], 0.4))
    if n >= 5:
        if not (p[1] < p[4] < p[3]):  # 浪 4 不进入浪 1 区间
            return False, r, scores
        r["r4"] = (p[3] - p[4]) / (p[3] - p[2])
        scores.append(_closeness(r["r4"], [0.382], 0.45))
        scores.append(0.7 if r["r4"] < 0.5 and r["r2"] > 0.5 or r["r4"] > 0.5 and r["r2"] < 0.5 else 0.4)  # 交替
    if n >= 6:
        if not p[5] > p[3]:
            return False, r, scores
        w3, w5 = p[3] - p[2], p[5] - p[4]
        if w3 < w1 and w3 < w5:  # 浪 3 不能最短
            return False, r, scores
        r["w5/w1"] = w5 / w1
        if r["w5/w1"] > 4.5:
            return False, r, scores
        scores.append(max(_closeness(r["w5/w1"], [1.0], 0.35), _closeness(w5 / (p[3] - p[0]), [0.618], 0.35)))
        if max(p[: 6]) != p[5]:
            return False, r, scores
    if n >= 7:  # A
        if not p[6] < p[5]:
            return False, r, scores
        a = p[5] - p[6]
        r["A/impulse"] = a / (p[5] - p[0])
        scores.append(_closeness(r["A/impulse"], [0.382, 0.5], 0.5))
    if n >= 8:  # B
        a = p[5] - p[6]
        if not (p[6] < p[7] <= p[5] + 0.05 * a):
            return False, r, scores
        r["B/A"] = (p[7] - p[6]) / a
        scores.append(_closeness(r["B/A"], [0.5, 0.618, 0.786], 0.4))
    if n >= 9:  # C
        a = p[5] - p[6]
        if not p[8] < p[7]:
            return False, r, scores
        r["C/A"] = (p[7] - p[8]) / a
        if r["C/A"] > 3.0:
            return False, r, scores
        scores.append(_closeness(r["C/A"], [1.0, 1.618], 0.35))
    if min(p[:n]) != p[0] and n <= 6:  # 推动浪阶段起点必须是最低点
        return False, r, scores
    return True, r, scores


def _describe(prices: list[float], up: bool, last_label: str, close: float) -> tuple[str, float | None, list[tuple]]:
    p = prices
    sgn = 1 if up else -1
    word_up, word_dn = ("上涨", "下跌") if up else ("下跌", "上涨")
    w1 = p[1] - p[0] if len(p) > 1 else None

    def lvl(x: float) -> float:
        return float(x)

    if last_label == "1":
        return f"浪 2 回调中（{word_dn}）", lvl(p[0]), [("浪 2 回撤 0.5", p[1] - 0.5 * w1), ("浪 2 回撤 0.618", p[1] - 0.618 * w1)]
    if last_label == "2":
        return f"浪 3 {word_up}中", lvl(p[0]), [("浪 3 = 1.618 × 浪 1", p[2] + 1.618 * w1), ("浪 3 = 2.618 × 浪 1", p[2] + 2.618 * w1)]
    if last_label == "3":
        w3 = p[3] - p[2]
        return f"浪 4 回调中（{word_dn}）", lvl(p[1]), [("浪 4 回撤 0.382", p[3] - 0.382 * w3), ("浪 4 回撤 0.5", p[3] - 0.5 * w3)]
    if last_label == "4":
        return f"浪 5 {word_up}中", lvl(p[1]), [("浪 5 = 浪 1", p[4] + w1), ("浪 5 = 0.618 × 浪 0-3", p[4] + 0.618 * (p[3] - p[0]))]
    if last_label == "5":
        span = p[5] - p[0]
        return f"推动浪可能已完成，A 浪{word_dn}中", lvl(p[5]), [("回撤 0.382", p[5] - 0.382 * span), ("回撤 0.5", p[5] - 0.5 * span), ("浪 4 低点", p[4])]
    if last_label == "A":
        a = p[5] - p[6]
        return f"B 浪反弹中（{word_up}）", lvl(p[5]), [("B 回撤 A 0.5", p[6] + 0.5 * a), ("B 回撤 A 0.618", p[6] + 0.618 * a)]
    if last_label == "B":
        a = p[5] - p[6]
        return f"C 浪{word_dn}中", lvl(p[7]), [("C = A", p[7] - a), ("C = 1.618 × A", p[7] - 1.618 * a)]
    if last_label == "C":
        return f"ABC 调整可能已完成，新一轮{word_up}或调整继续扩展", None, []
    return "", None, []


def count_waves(points: list[tuple], close: float, log_scale: bool = False, lookback: int = 12, top: int = 2,
                pending: float | None = None) -> list[WaveCount]:
    """points: 交替的摆动点 [(time, price)]，最后一个是最近确认的摆动点。
    pending: 最后一个摆动点之后、尚未成笔那段走势的极值。"""
    pts = points[-lookback:]
    if len(pts) < 3:
        return []
    tf = (lambda x: math.log(x)) if log_scale else (lambda x: x)
    itf = (lambda x: math.exp(x)) if log_scale else (lambda x: x)
    candidates: list[WaveCount] = []
    for s in range(0, len(pts) - 2):
        seq = pts[s:]
        if len(seq) > 9:
            continue
        prices = [tf(x[1]) for x in seq]
        up = prices[1] > prices[0]
        ok, ratios, scores = _check(prices, up)
        if not ok or not scores:
            continue
        # 起点显著性：起点之前的摆动点里不存在更极端的价格（在可见窗口内）
        before = [tf(x[1]) for x in pts[:s]]
        significant = all((p > prices[0]) if up else (p < prices[0]) for p in before)
        # 几何平均：任何一项比例严重偏离都会明显拉低总分
        fit = math.exp(sum(math.log(max(x, 0.02)) for x in scores) / len(scores))
        score = fit + 0.03 * len(seq) + (0.15 if significant else 0)
        labels = LABELS[: len(seq)]
        sgn = 1 if up else -1
        lin = [sgn * x for x in prices]
        position, inval, targets = _describe(lin, True, labels[-1], close)
        # 换回原始价格
        inval = None if inval is None else itf(sgn * inval)
        targets = [(name, itf(sgn * v)) for name, v in targets]
        if not up:
            position = position.replace("上涨", "@").replace("下跌", "上涨").replace("@", "下跌")
        last_px = seq[-1][1]
        progress = ""
        if inval is not None:
            for x in (pending, close):
                if x is not None and ((inval < last_px and x < inval) or (inval > last_px and x > inval)):
                    ok = False
        if not ok:
            continue
        if pending is not None:
            leg = abs(tf(pending) - tf(last_px))
            w1 = abs(prices[1] - prices[0])
            progress = f"当前段已到 {pending:,.0f}（{(pending / last_px - 1) * 100:+.1f}%，为浪 1 的 {leg / w1:.2f} 倍）"
        candidates.append(
            WaveCount(
                direction="up" if up else "down",
                points=[(t, px, lab) for (t, px), lab in zip(seq, labels)],
                score=round(score, 3),
                position=position,
                invalidation=inval,
                warning=float(seq[-1][1]),
                targets=targets,
                progress=progress,
                ratios={k: round(v, 3) for k, v in ratios.items()},
            )
        )
    candidates.sort(key=lambda c: c.score, reverse=True)
    out: list[WaveCount] = []
    for c in candidates:  # 去掉标签相同的重复解读
        if all(c.points[-1][2] != o.points[-1][2] or c.direction != o.direction for o in out):
            out.append(c)
        if len(out) >= top:
            break
    return out


def swing_points(bis_df: pd.DataFrame) -> list[tuple]:
    if bis_df.empty:
        return []
    pts = [(bis_df["start"].iloc[0], float(bis_df["start_price"].iloc[0]))]
    pts += [(t, float(p)) for t, p in zip(bis_df["end"], bis_df["end_price"])]
    return pts
