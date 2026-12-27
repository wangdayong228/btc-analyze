"""前向验证：把每天日报给出的上涨概率原样存下来，到期后用真实价格打分。

回测再严格也是"事后"做的：模型是看过历史结果后选出来的，有选择偏差。只有事先记下、之后才揭晓的预测才能说明真实水平。

- 每个数据日、每个期限只记第一次预测（之后重算日报不会覆盖），同时记下综合分、权重版本和代码版本；
- 预测必须在该日 K 线收盘后 ON_TIME_HOURS 小时内做出才算"按时"，补跑的旧日期照样记录但不参与打分；
- 到期（数据日 + h 天的收盘价已知）后，上涨 = 到期收盘价 > 数据日收盘价，与回测口径一致；
- 打分用 Brier 分数，和"永远报历史基准率"比较（技能分 = 1 − 模型 / 基准）。相邻日子的预测高度重叠，
  有效样本约为 已到期天数 / h，少于 MIN_EFF 段时只展示、不下结论。

影子预测（shadow_forecasts 表）：回测里证据不够硬的短期信号（scoring/shortmove.py），同样每天存档、到期打分，
但日报只展示到期成绩、不展示当天概率（网页不显示）。事先定好的转正规则：7 天"跌超 10%"已到期至少 SHADOW_DECIDE_DAYS 天后，
"DVOL + 多空人数比"的 Brier 比"只用 DVOL"低、且差值的 90% 区间不含 0，才考虑在日报里展示。

旧版对照（也在 shadow_forecasts 表，model = LEGACY_MODEL）：2026-12-27 周期层的 MVRV 子项由「减半叠加」换成「路径引力」，
旧版的上涨概率和深跌概率继续每天存档、不展示，到期后与同一天的正式概率比 Brier。只存正式概率由新版给出的日子。
事先定好的规则：90 天期限已到期满 LEGACY_DECIDE_DAYS 天后，90 天上涨或跌超 20% 任一项旧版明显更准（差值 90% 区间不含 0）就考虑换回；
两项都是新版更准或分不出高下则保留新版。

深跌概率（dd_forecasts 表）：日报的 90 天深跌风险（scoring/regime.py 的 drawdown_probability），每天第一次的概率原样存档。
到期（数据日 + 90 天的收盘价已知）后，发生 = 这 90 天里收盘最低点比数据日收盘低 thr 以上，与回测口径一致（用收盘价，不用盘中最低价）。
打分方法与上涨概率相同。这个模型是 2026-12-13 从 6 个方案里看过结果后选的，前向成绩是检验它的主要依据。

短线位置（short_position 表）：短线动能与多空拥挤两个信号（scoring/shortpos.py）。日报当天就展示档位（标明试用），
每天存档信号值，到期后回看 7 / 14 天前的档位与实际涨跌，并累计前向 IC 和三档的上涨比例。事先定好的规则：7 天期限已到期
满 SHORTPOS_DECIDE_DAYS 天后，前向 IC 与回测同号且 90% 区间不含 0 则去掉"试用"；前向 IC 与回测反号则撤下；其余继续试用。
"""

from __future__ import annotations

import logging
import subprocess
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from btc_analyze import config
from btc_analyze.scoring import prob, regime, shortmove, shortpos
from btc_analyze.storage import Store, utcnow

log = logging.getLogger(__name__)

ON_TIME_HOURS = 48
MIN_EFF = 5  # 有效样本（已到期天数 / h）少于这个数时只作观察
SHADOW_DECIDE_DAYS = 180  # 影子预测：7 天期限已到期这么多天（约 26 段）后按转正规则判断


def _on_time(date: pd.Timestamp, now: datetime) -> tuple[bool, float]:
    close_at = pd.Timestamp(date).normalize() + timedelta(days=1)  # 日线收盘 = 次日 00:00 UTC
    return now <= close_at + timedelta(hours=ON_TIME_HOURS), (now - close_at).total_seconds() / 3600


def code_version() -> str:
    """当前代码的 git 提交（短哈希），工作树有未提交改动时加 -dirty；拿不到时为空。"""
    try:
        run = lambda *a: subprocess.run(["git", *a], cwd=config.PROJECT_ROOT, capture_output=True,  # noqa: E731
                                        text=True, timeout=5, check=True).stdout.strip()
        rev = run("rev-parse", "--short", "HEAD")
        dirty = run("status", "--porcelain", "--untracked-files=no")
        return rev + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return ""


def record(store: Store, date: pd.Timestamp, probs: list[dict], composite: float, conclusion: str,
           weights_version: str, now: datetime | None = None) -> int:
    """记下 date 这天的预测；已有记录的期限保持不变。返回新写入的条数。"""
    now = now or utcnow()
    on_time, late_h = _on_time(date, now)
    ver = code_version()
    n = 0
    for x in probs:
        if x.get("p") is None:
            continue
        before = store._scalar("SELECT count(*) FROM forecasts WHERE data_date=? AND h=?", [date.date(), x["h"]])
        if before:
            continue
        store._all(
            "INSERT INTO forecasts (data_date, h, p, base, composite, conclusion, weights_version, code_version, made_at, on_time) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
            [date.date(), int(x["h"]), float(x["p"]), float(x["base"]), float(composite), conclusion,
             weights_version, ver, now, on_time])
        n += 1
    if n and not on_time:
        log.info("forecast %s 补记（收盘后 %.0f 小时），不参与前向打分", f"{date:%Y-%m-%d}", late_h)
    return n


def load(store: Store) -> pd.DataFrame:
    df = store.con.execute("SELECT * FROM forecasts ORDER BY data_date, h").df()
    if not df.empty:
        df["data_date"] = pd.to_datetime(df["data_date"])
    return df


def evaluate(store: Store, price: pd.Series, as_of: pd.Timestamp | None = None) -> dict:
    """截至 as_of（默认价格的最后一天）的前向成绩，按期限汇总。"""
    df = load(store)
    as_of = pd.Timestamp(as_of if as_of is not None else price.dropna().index.max())
    out: dict = {"first": None, "days": 0, "late": 0, "horizons": []}
    if df.empty:
        return out
    df = df[df["data_date"] <= as_of]
    if df.empty:
        return out
    out["first"] = df["data_date"].min()
    out["days"] = int(df["data_date"].nunique())
    out["late"] = int(df.loc[~df["on_time"], "data_date"].nunique())
    # 讲解用的例子：最长期限里最早一条按时的预测
    h_ex = max(prob.HORIZONS)
    ex = df[(df["h"] == h_ex) & df["on_time"]]
    if len(ex) and np.isfinite(price.get(ex["data_date"].iloc[0], np.nan)):
        d0 = ex["data_date"].iloc[0]
        due = d0 + pd.Timedelta(days=h_ex)
        p1 = price.get(due, np.nan) if due <= as_of else np.nan
        out["example"] = {"h": h_ex, "date": d0, "p": float(ex["p"].iloc[0]), "close": float(price[d0]), "due": due,
                          "close_due": float(p1) if np.isfinite(p1) else None}
    for h in prob.HORIZONS:
        g = df[(df["h"] == h) & df["on_time"]].copy()
        p0 = price.reindex(g["data_date"]).to_numpy()
        target = g["data_date"] + pd.Timedelta(days=h)
        p1 = price.reindex(target).to_numpy()
        done = (target <= as_of).to_numpy() & np.isfinite(p0) & np.isfinite(p1)
        g, y = g[done], (p1[done] > p0[done]).astype(float)
        pending = df[(df["h"] == h) & df["on_time"]]
        nxt = pending["data_date"][pending["data_date"] + pd.Timedelta(days=h) > as_of]
        row = {"h": h, "recorded": int(len(pending)), "resolved": int(len(g)),
               "next_due": (nxt.min() + pd.Timedelta(days=h)) if len(nxt) else None,
               "eff": len(g) / h, "enough": len(g) / h >= MIN_EFF, "backtest": prob.BACKTEST.get(h, {})}
        if len(g):
            p, b = g["p"].to_numpy(), g["base"].to_numpy()
            bs, bb = float(np.mean((p - y) ** 2)), float(np.mean((b - y) ** 2))
            hi, lo = p - b >= prob.EDGE, p - b <= -prob.EDGE
            row |= {"brier": bs, "brier_base": bb, "bss": (1 - bs / bb) if bb > 0 else None,
                    "up": float(y.mean()), "p_mean": float(p.mean()),
                    "hi_n": int(hi.sum()), "hi_up": float(y[hi].mean()) if hi.any() else None,
                    "lo_n": int(lo.sum()), "lo_up": float(y[lo].mean()) if lo.any() else None,
                    "versions": sorted(set(g["weights_version"]))}
        out["horizons"].append(row)
    return out


def brief(ev: dict) -> str:
    """一句话概括前向成绩（放在概率表下面）。"""
    if not ev["first"]:
        return "上涨概率的实盘记录：今天开始存档预测，到期后自动打分（见第 9 节）。"
    parts = []
    for x in sorted(ev["horizons"], key=lambda x: -x["h"]):
        if not x["resolved"]:
            due = f"，最早一条 {x['next_due']:%Y-%m-%d} 到期" if x["next_due"] is not None else ""
            parts.append(f"{x['h']} 天预测已存 {x['recorded']} 天{due}")
        else:
            bss = "—" if x.get("bss") is None else f"{x['bss']:+.2f}"
            parts.append(f"{x['h']} 天预测已有 {x['resolved']} 天到期、技能分 {bss}" + ("" if x["enough"] else "（样本不足）"))
    return (f"上涨概率的实盘记录：自 {ev['first']:%Y-%m-%d} 起每天存下当天的概率，等期限走完再用真实价格对答案——"
            + "；".join(parts) + "。详见第 9 节。")


def _due_text(x: dict) -> str:
    """还没有到期时的说明：最早一条哪天记的、哪天到期。"""
    if x["next_due"] is None:
        return "—"
    made = x["next_due"] - pd.Timedelta(days=x["h"])
    return f"还没有到期：最早一条（{made:%m-%d} 记的）{x['next_due']:%Y-%m-%d} 到期"


def example_text(ev: dict) -> str:
    """用最早一条预测讲清楚"跟什么时候比"。"""
    ex = ev.get("example")
    if not ex:
        return "- 对答案：每条预测各自跟它那天的收盘比，期满那天收盘更高就算上涨。"
    head = (f"- 对答案：每条预测各自跟它那天的收盘比。例：{ex['date']:%Y-%m-%d} 收盘 {ex['close']:,.0f}，当天记下"
            f"「{ex['h']} 天上涨概率 {ex['p']:.0%}」，要等到 {ex['due']:%Y-%m-%d}，看那天收盘是否高于 {ex['close']:,.0f}")
    if ex.get("close_due") is not None:
        hit = "高于，算上涨" if ex["close_due"] > ex["close"] else "没有高于，算没涨"
        return head + f"（实际 {ex['close_due']:,.0f}，{hit}）。之后每过一天，就多一条到期的记录。"
    return head + "。之后每过一天，就多一条到期的记录。"


def section(ev: dict) -> list[str]:
    """日报里的「实盘记录（前向验证）」一节。"""
    md = ["## 9. 实盘记录（前向验证）", "",
          "回测是事后拿历史算的，难免高估。实盘记录是把每天日报里的概率在当天原样存下来，等期限走完再用真实价格对答案，"
          "这才是真实成绩。", "",
          "### " + " / ".join(str(h) for h in sorted(prob.HORIZONS, reverse=True)) + " 天上涨概率"]
    if not ev["first"]:
        md += ["- 还没有记录。从今天起每份日报的上涨概率都会原样存档，到期后自动打分。", ""]
        return md
    md.append(example_text(ev))
    md.append(f"- 自 {ev['first']:%Y-%m-%d} 起已存 {ev['days']} 天的预测（只记每天第一次生成的日报，之后重算不覆盖）"
              + (f"；其中 {ev['late']} 天是补跑的，不参与打分" if ev["late"] else "") + "。")
    md.append("- 怎么看表：**已记录** = 存了多少天的预测；**已到期** = 其中期限已走完、能对答案的天数；"
              "**结果** = 已到期的那些天里实际上涨的占比，对比当时预测概率的平均（两者越接近说明概率越准）；"
              "**技能分** = 和「每天都报历史基准概率」比谁更准，> 0 更准、< 0 更差；最后一列是回测时的技能分，实盘接近它说明回测可信。")
    rows = []
    for x in sorted(ev["horizons"], key=lambda x: -x["h"]):
        bt = x["backtest"]
        bt_txt = f"{bt['bss']:+.2f}" if bt else "—"
        if not x["resolved"]:
            rows.append(f"| {x['h']} 天 | {x['recorded']} | 0 | {_due_text(x)} | — | {bt_txt} |")
            continue
        bss = "—" if x.get("bss") is None else f"{x['bss']:+.2f}"
        tilt = []
        if x["hi_n"]:
            tilt.append(f"偏多的 {x['hi_n']} 天里上涨占比 {x['hi_up']:.0%}")
        if x["lo_n"]:
            tilt.append(f"偏空的 {x['lo_n']} 天里上涨占比 {x['lo_up']:.0%}")
        note = f"实际上涨占比 {x['up']:.0%}，平均预测概率 {x['p_mean']:.0%}" + ("；" + "，".join(tilt) if tilt else "")
        flag = "" if x["enough"] else f"（约 {x['eff']:.1f} 段，样本不足）"
        rows.append(f"| {x['h']} 天 | {x['recorded']} | {x['resolved']} | {note} | {bss}{flag} | {bt_txt} |")
    md += ["", "| 期限 | 已记录（天） | 已到期（天） | 结果 | 技能分（实盘） | 技能分（回测，对照） |", "|---|---|---|---|---|---|", *rows, ""]
    md.append(f"- 相邻日子的预测高度重叠（今天和明天的 90 天窗口有 89 天相同），有效样本约为 已到期天数 ÷ 期限，"
              f"少于 {MIN_EFF} 段时只作观察，不能说明好坏。")
    md.append("")
    return md


# ---------------- 深跌概率 ----------------
def record_dd(store: Store, date: pd.Timestamp, ddp: list[dict], c: float, t: float, h: int = regime.DD_H,
              now: datetime | None = None) -> int:
    """存档 date 这天的深跌概率（regime.drawdown_probability 的输出）；已有记录的阈值保持不变。"""
    now = now or utcnow()
    on_time, _ = _on_time(date, now)
    ver = code_version()
    n = 0
    for x in ddp:
        if x.get("p") is None:
            continue
        key = [date.date(), int(h), float(x["thr"])]
        if store._scalar("SELECT count(*) FROM dd_forecasts WHERE data_date=? AND h=? AND thr=?", key):
            continue
        store._all("INSERT INTO dd_forecasts (data_date, h, thr, p, base, c, t, code_version, made_at, on_time) "
                   "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
                   key + [float(x["p"]), float(x["base"]), float(c), float(t), ver, now, on_time])
        n += 1
    return n


def load_dd(store: Store) -> pd.DataFrame:
    df = store.con.execute("SELECT * FROM dd_forecasts ORDER BY data_date, thr").df()
    if not df.empty:
        df["data_date"] = pd.to_datetime(df["data_date"])
    return df


def evaluate_dd(store: Store, price: pd.Series, as_of: pd.Timestamp) -> dict:
    """深跌概率截至 as_of 的前向成绩，按阈值汇总。"""
    df = load_dd(store)
    out: dict = {"first": None, "rows": []}
    df = df[df["data_date"] <= as_of] if not df.empty else df
    if df.empty:
        return out
    out["first"] = df["data_date"].min()
    px = regime._daily(price.loc[:as_of])
    for (h, thr), g0 in df[df["on_time"]].groupby(["h", "thr"]):
        target = g0["data_date"] + pd.Timedelta(days=int(h))
        done = (target <= as_of).to_numpy()
        g = g0[done]
        y = np.array([px.loc[d + pd.Timedelta(days=1): d + pd.Timedelta(days=int(h))].min() / px.loc[d] - 1 < -thr
                      for d in g["data_date"]], dtype=float)
        nxt = target[~done]
        row = {"h": int(h), "thr": float(thr), "recorded": int(len(g0)), "resolved": int(len(g)),
               "next_due": nxt.min() if len(nxt) else None, "eff": len(g) / h, "enough": len(g) / h >= MIN_EFF,
               "backtest": regime.DD_BACKTEST.get(float(thr), {})}
        if len(g):
            p, b = g["p"].to_numpy(), g["base"].to_numpy()
            bs, bb = float(np.mean((p - y) ** 2)), float(np.mean((b - y) ** 2))
            hi, lo = p - b >= prob.EDGE, p - b <= -prob.EDGE
            row |= {"bss": (1 - bs / bb) if bb > 0 else None, "rate": float(y.mean()), "p_mean": float(p.mean()),
                    "hi_n": int(hi.sum()), "hi_rate": float(y[hi].mean()) if hi.any() else None,
                    "lo_n": int(lo.sum()), "lo_rate": float(y[lo].mean()) if lo.any() else None}
        out["rows"].append(row)
    return out


def dd_brief(ev: dict) -> str:
    if not ev["first"]:
        return "深跌概率的实盘记录：今天开始存档，到期后自动打分（见第 9 节）。"
    parts = []
    for x in ev["rows"]:
        if not x["resolved"]:
            due = f"，最早一条 {x['next_due']:%Y-%m-%d} 到期" if x["next_due"] is not None else ""
            parts.append(f"跌超 {x['thr']:.0%} 已存 {x['recorded']} 天{due}")
        else:
            bss = "—" if x.get("bss") is None else f"{x['bss']:+.2f}"
            parts.append(f"跌超 {x['thr']:.0%} 已有 {x['resolved']} 天到期、技能分 {bss}" + ("" if x["enough"] else "（样本不足）"))
    return (f"深跌概率的实盘记录：自 {ev['first']:%Y-%m-%d} 起每天存下当天的概率，90 天后看途中是否真的跌到——"
            + "；".join(parts) + "。详见第 9 节。")


def dd_section(ev: dict) -> list[str]:
    """第 9 节里的深跌概率前向成绩。"""
    md = ["### 90 天深跌概率"]
    if not ev["first"]:
        return md + ["- 还没有记录。从今天起每份日报的深跌概率都会原样存档，到期后自动打分。", ""]
    md.append(f"- 自 {ev['first']:%Y-%m-%d} 起存档，做法同上。对答案：每条预测各自跟它那天的收盘比，"
              "之后 90 天里只要有一天收盘比那天低 20%（或 30%）以上，就算「发生」，与回测口径一致。")
    rows = []
    for x in ev["rows"]:
        bt = x["backtest"]
        bt_txt = f"{bt['bss']:+.2f}" if bt else "—"
        if not x["resolved"]:
            rows.append(f"| 跌超 {x['thr']:.0%} | {x['recorded']} | 0 | {_due_text(x)} | — | {bt_txt} |")
            continue
        tilt = []
        if x["hi_n"]:
            tilt.append(f"概率高于基准的 {x['hi_n']} 天里发生占比 {x['hi_rate']:.0%}")
        if x["lo_n"]:
            tilt.append(f"低于基准的 {x['lo_n']} 天里发生占比 {x['lo_rate']:.0%}")
        note = f"实际发生占比 {x['rate']:.0%}，平均预测概率 {x['p_mean']:.0%}" + ("；" + "，".join(tilt) if tilt else "")
        bss = "—" if x.get("bss") is None else f"{x['bss']:+.2f}"
        flag = "" if x["enough"] else f"（约 {x['eff']:.1f} 段，样本不足）"
        rows.append(f"| 跌超 {x['thr']:.0%} | {x['recorded']} | {x['resolved']} | {note} | {bss}{flag} | {bt_txt} |")
    return md + ["", "| 事件 | 已记录（天） | 已到期（天） | 结果 | 技能分（实盘） | 技能分（回测，对照） |", "|---|---|---|---|---|---|", *rows, ""]


# ---------------- 影子预测 ----------------
def record_shadow(store: Store, date: pd.Timestamp, probs: list[dict], now: datetime | None = None) -> int:
    """存档 date 这天的影子预测（shortmove.shadow_probs 的输出）；已有记录的组合保持不变。"""
    now = now or utcnow()
    on_time, _ = _on_time(date, now)
    ver = code_version()
    n = 0
    for x in probs:
        key = [date.date(), int(x["h"]), x["event"], x["model"]]
        if store._scalar("SELECT count(*) FROM shadow_forecasts WHERE data_date=? AND h=? AND event=? AND model=?", key):
            continue
        store._all("INSERT INTO shadow_forecasts (data_date, h, event, model, p, base, code_version, made_at, on_time) "
                   "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
                   key + [float(x["p"]), float(x["base"]), ver, now, on_time])
        n += 1
    return n


LEGACY_MODEL = "mvrv_overlay_v2"
LEGACY_DECIDE_DAYS = MIN_EFF * 90   # 90 天期限约 5 段独立样本
LEGACY_EVENTS = {(90, "up"): "90 天上涨", (90, "dd20"): "90 天跌超 20%", (90, "dd30"): "90 天跌超 30%", (30, "up"): "30 天上涨"}


def record_legacy(store: Store, date: pd.Timestamp, probs: list[dict], ddp: list[dict], weights_version: str,
                  now: datetime | None = None) -> int:
    """存档旧版概率。date 当天的正式概率若是换版前存下的（权重版本不同），新旧无从比较，不存。"""
    if store._scalar("SELECT count(*) FROM forecasts WHERE data_date=? AND weights_version=?", [date.date(), weights_version]) == 0:
        return 0
    rows = [{"h": x["h"], "event": "up", "p": x["p"], "base": x["base"]} for x in probs if x.get("p") is not None]
    rows += [{"h": regime.DD_H, "event": f"dd{x['thr'] * 100:.0f}", "p": x["p"], "base": x["base"]} for x in ddp if x.get("p") is not None]
    return record_shadow(store, date, [{**x, "model": LEGACY_MODEL} for x in rows], now)


def evaluate_legacy(store: Store, price: pd.Series, as_of: pd.Timestamp) -> dict:
    """旧版与正式概率截至 as_of 的对比：同一天、都按时、已到期的预测，diff = 正式版 Brier − 旧版 Brier（负 = 新版更准）。"""
    out: dict = {"first": None, "rows": []}
    old = store.con.execute("SELECT data_date, h, event, p FROM shadow_forecasts WHERE model=? AND on_time ORDER BY data_date",
                            [LEGACY_MODEL]).df()
    old["data_date"] = pd.to_datetime(old["data_date"])
    old = old[old["data_date"] <= as_of]
    if old.empty:
        return out
    out["first"] = old["data_date"].min()
    up, dd = load(store), load_dd(store)
    dd = dd.assign(event=[f"dd{t * 100:.0f}" for t in dd["thr"]]) if not dd.empty else dd
    new = pd.concat([x[x["on_time"]][["data_date", "h", "event", "p"]] for x in (up.assign(event="up"), dd) if not x.empty])
    px = regime._daily(price.loc[:as_of])
    for (h, ev), name in LEGACY_EVENTS.items():
        g = old[(old["h"] == h) & (old["event"] == ev)].merge(new, on=["data_date", "h", "event"], suffixes=("_old", "_new"))
        due = g["data_date"] + pd.Timedelta(days=h)
        done = g[due <= as_of]
        row = {"h": h, "event": ev, "name": name, "recorded": len(g), "resolved": len(done), "eff": len(done) / h,
               "next_due": due[due > as_of].min() if (due > as_of).any() else None}
        if len(done):
            if ev == "up":
                y = [px.loc[d + pd.Timedelta(days=h)] > px.loc[d] for d in done["data_date"]]
            else:
                thr = float(ev[2:]) / 100
                y = [px.loc[d + pd.Timedelta(days=1): d + pd.Timedelta(days=h)].min() / px.loc[d] - 1 < -thr for d in done["data_date"]]
            y = np.array(y, dtype=float)
            bn, bo = (done["p_new"].to_numpy() - y) ** 2, (done["p_old"].to_numpy() - y) ** 2
            row |= {"rate": float(y.mean()), "brier_new": float(bn.mean()), "brier_old": float(bo.mean()),
                    "diff": float((bn - bo).mean()), "ci": _diff_ci(bn - bo, h)}
        out["rows"].append(row)
    return out


def legacy_section(ev: dict) -> list[str]:
    """第 9 节里的新旧版对照（不展示旧版当天概率）。"""
    md = ["### 新旧版对照：MVRV 路径引力 vs 旧版减半叠加（只记录、不展示旧版概率）",
          "- 2026-12-27 起周期层用「MVRV 路径引力」取代「MVRV 减半叠加」。旧版概率每天照算存档，到期后与同一天的正式概率比谁更准。"]
    if not ev["first"]:
        return md + ["- 还没有记录：从正式概率第一次由新版给出的那天开始。", ""]
    md.append(f"- 规则（事先定好）：90 天期限已到期满 {LEGACY_DECIDE_DAYS} 天后，「90 天上涨」或「90 天跌超 20%」任一项旧版明显更准"
              "（Brier 差值的 90% 区间整个在 0 以上）就考虑换回，否则保留新版。")
    rows = []
    for x in ev["rows"]:
        if not x["resolved"]:
            rows.append(f"| {x['name']} | {x['recorded']} | 0 | {_due_text(x)} | — | — |")
            continue
        lo, hi = x["ci"]
        ci = "样本太少" if not np.isfinite(lo) else f"[{lo:+.4f}, {hi:+.4f}]"
        flag = "" if x["eff"] >= MIN_EFF else f"（约 {x['eff']:.1f} 段，样本不足）"
        rows.append(f"| {x['name']} | {x['recorded']} | {x['resolved']} | {x['rate']:.0%} | {x['brier_new']:.4f} / {x['brier_old']:.4f} | "
                    f"{x['diff']:+.4f} {ci}{flag} |")
    return md + ["", "| 预测 | 已记录 | 已到期 | 实际发生占比 | Brier：新版 / 旧版（低 = 准） | 新版 − 旧版（负 = 新版更准） |",
                 "|---|---|---|---|---|---|", *rows, ""]


def _diff_ci(x: np.ndarray, block: int, reps: int = 1000, seed: int = 0) -> tuple[float, float]:
    """重叠样本的块自助法 90% 区间（与回测 _block_mean_ci 相同）。"""
    rng, n = np.random.default_rng(seed), len(x)
    if n < 2 * block:
        return (np.nan, np.nan)
    starts = np.arange(n - block + 1)
    m = [x[np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, n // block + 1)])[:n]].mean() for _ in range(reps)]
    return tuple(np.percentile(m, [5, 95]))


def evaluate_shadow(store: Store, ohlc: pd.DataFrame, as_of: pd.Timestamp) -> dict:
    """影子预测截至 as_of 的成绩：每个 期限 × 事件，比较两个模型（只用两者都有、按时的日子）。"""
    df = store.con.execute("SELECT * FROM shadow_forecasts ORDER BY data_date").df()
    out: dict = {"first": None, "rows": []}
    if df.empty:
        return out
    df["data_date"] = pd.to_datetime(df["data_date"])
    df = df[df["data_date"] <= as_of]
    if df.empty:
        return out
    out["first"] = df["data_date"].min()
    k = ohlc.loc[:as_of]
    for h in shortmove.SHADOW_H:
        T = shortmove.targets(k["close"], k["high"], k["low"], h)
        for ev in shortmove.SHADOW_EVENTS:
            g = df[(df["h"] == h) & (df["event"] == ev) & df["on_time"]]
            w = g.pivot_table(index="data_date", columns="model", values="p")
            base = g[g["model"] == "dvol"].set_index("data_date")["base"]
            row = {"h": h, "event": ev, "recorded": int(len(w)), "resolved": 0, "eff": 0.0,
                   "backtest": shortmove.BACKTEST.get((h, ev), {})}
            if set(shortmove.SHADOW_MODELS) <= set(w.columns):
                w = w.dropna().join(base.rename("base")).join(T[ev].rename("y")).dropna()
                row |= {"resolved": int(len(w)), "eff": len(w) / h}
                if len(w):
                    y, b0 = w["y"], (w["base"] - w["y"]) ** 2
                    bs = {m: (w[m] - y) ** 2 for m in shortmove.SHADOW_MODELS}
                    bb = b0.mean()
                    row |= {"rate": float(y.mean()),
                            "bss": {m: (1 - v.mean() / bb) if bb > 0 else None for m, v in bs.items()},
                            "diff": float((bs["dvol_ls"] - bs["dvol"]).mean()),
                            "ci": _diff_ci((bs["dvol_ls"] - bs["dvol"]).to_numpy(), h)}
            out["rows"].append(row)
    return out


def shadow_section(ev: dict) -> list[str]:
    """第 9 节里的影子预测成绩（不展示当天概率）。"""
    md = ["### 影子预测（只记录、不展示）",
          f"- 回测里证据不够硬的短期信号：未来 7 / 14 天最低价跌超 {shortmove.MOVE:.0%}、或涨跌超 {shortmove.MOVE:.0%} 的概率，"
          "比较\"只用 DVOL\"和\"DVOL + 全市场多空人数比\"。每天存档，到期打分；当天的概率不展示。"]
    if not ev["first"]:
        return md + ["- 还没有记录。", ""]
    md.append(f"- 转正规则（事先定好）：7 天\"跌超 10%\"已到期满 {SHADOW_DECIDE_DAYS} 天后，若加多空比的 Brier 更低、"
              "且差值的 90% 区间不含 0，再考虑在日报里展示。")
    rows = []
    for x in ev["rows"]:
        bt = x["backtest"]
        bt_txt = " / ".join("—" if bt.get(m) is None else f"{bt[m]:+.2f}" for m in shortmove.SHADOW_MODELS)
        name = f"{x['h']} 天 {shortmove.EVENT_NAMES[x['event']]}"
        if not x["resolved"]:
            rows.append(f"| {name} | {x['recorded']} | 0 | — | — | — | {bt_txt} |")
            continue
        bss = " / ".join("—" if v is None else f"{v:+.2f}" for v in x["bss"].values())
        lo, hi = x["ci"]
        ci = "样本太少" if not np.isfinite(lo) else f"[{lo:+.4f}, {hi:+.4f}]"
        flag = "" if x["eff"] >= MIN_EFF else f"（约 {x['eff']:.1f} 段，样本不足）"
        rows.append(f"| {name} | {x['recorded']} | {x['resolved']} | {x['rate']:.0%} | {bss}{flag} | {x['diff']:+.4f} {ci} | {bt_txt} |")
    md += ["", "| 期限 / 事件 | 已记录 | 已到期 | 实际发生占比 | 技能分：只用 DVOL / 加多空比 | 加多空比后 Brier 之差（负 = 更好） | 回测技能分 |",
           "|---|---|---|---|---|---|---|", *rows, ""]
    return md


# ---------------- 短线位置（影子） ----------------
SHORTPOS_DECIDE_DAYS = 365  # 已到期这么多天（7 天期限约 52 段）后按转正规则判断


def record_shortpos(store: Store, date: pd.Timestamp, vals: dict, now: datetime | None = None) -> int:
    """存档 date 这天的短线位置信号（shortpos.values 的输出）；已有记录的日子保持不变。"""
    if not vals or store._scalar("SELECT count(*) FROM short_position WHERE data_date=?", [date.date()]):
        return 0
    now = now or utcnow()
    on_time, _ = _on_time(date, now)
    store._all("INSERT INTO short_position (data_date, mom, crowd, code_version, made_at, on_time) "
               "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
               [date.date(), vals.get("mom"), vals.get("crowd"), code_version(), now, on_time])
    return 1


def evaluate_shortpos(store: Store, close: pd.Series, as_of: pd.Timestamp) -> dict:
    """短线位置信号截至 as_of 的前向成绩：每个 信号 × 期限 的 IC 与三档上涨比例（只用按时记录的日子）。"""
    df = store.con.execute("SELECT * FROM short_position ORDER BY data_date").df()
    out: dict = {"first": None, "rows": []}
    if df.empty:
        return out
    df["data_date"] = pd.to_datetime(df["data_date"])
    df = df[df["data_date"] <= as_of]
    if df.empty:
        return out
    out["first"] = df["data_date"].min()
    df = df[df["on_time"]].set_index("data_date")
    c = close.loc[:as_of]
    for sig in shortpos.SIGNALS:
        for h in shortpos.SHADOW_H:
            x = df[sig].dropna()
            row = {"sig": sig, "h": h, "recorded": int(len(x)), "backtest": shortpos.BACKTEST.get((sig, h), {})}
            s = shortpos.stats(x, c, h)
            row |= s | {"eff": s["n"] / h}
            out["rows"].append(row)
    return out


def shortpos_lookback(store: Store, ohlc: pd.DataFrame, ind: pd.DataFrame, as_of: pd.Timestamp) -> list[dict]:
    """7 / 14 天前的短线位置，以及之后到 as_of 的实际涨跌，供日报回看。

    有存档用存档（source = "on_time" / "late"）；没有存档的日子用截至当天的数据回算（source = "recomputed"），
    回算只用当天已有的数据、与当天实时算的值一致，但不计入前向成绩。"""
    out = []
    c = ohlc["close"].loc[:as_of]
    if as_of not in c.index:
        return out
    for h in shortpos.SHADOW_H:
        d0 = as_of - pd.Timedelta(days=h)
        if d0 not in c.index:
            continue
        row = store.con.execute("SELECT * FROM short_position WHERE data_date=?", [d0.date()]).df()
        if row.empty:
            vals, src = shortpos.values(ohlc, ind, d0), "recomputed"
            if not vals:
                continue
        else:
            r = row.iloc[0]
            vals = {s: (None if pd.isna(r[s]) else float(r[s])) for s in shortpos.SIGNALS}
            src = "on_time" if bool(r["on_time"]) else "late"
        out.append({"h": h, "date": d0, "vals": vals, "close0": float(c[d0]), "close1": float(c[as_of]),
                    "ret": float(c[as_of] / c[d0] - 1), "source": src})
    return out


def shortpos_section(ev: dict) -> list[str]:
    """第 9 节里的短线位置前向成绩（当天档位与到期回看在"方向概率与短期倾向"一节）。"""
    md = ["### 短线位置（试用）的前向成绩",
          "- 每天存下当天两个信号的分位，7 / 14 天后对照那天收盘到期满那天收盘的涨跌。前面「到期回看」只看最近两条，这里累计所有已到期的记录。",
          "- **前向 IC**：档位高低与之后涨跌的排序相关（-1～+1）。回测里短线动能为正（越强越涨）、多空拥挤为负（越拥挤越跌），"
          "实盘 IC 与回测同号说明信号还有效。**各档上涨占比**：落在该档的日子里，期满时收盘高于当天的占比。"]
    if not ev["first"]:
        return md + ["- 还没有记录。", ""]
    md.append(f"- 事先定好的规则：7 天期限已到期满 {SHORTPOS_DECIDE_DAYS} 天后，前向 IC 与回测同号且 90% 区间不含 0 则去掉「试用」；"
              "前向 IC 与回测反号则撤下；其余继续试用。")
    rows = []
    for x in ev["rows"]:
        bt = x["backtest"]
        lab = shortpos.LABELS[x["sig"]]
        bt_txt = "—" if not bt else f"IC {bt['ic']:+.2f}；" + " / ".join(f"{lab[i]} {bt['up'][i]:.0%}" for i in range(shortpos.N_TIERS))
        name = f"{shortpos.SIGNALS[x['sig']]} {x['h']} 天"
        if not x["n"]:
            rows.append(f"| {name} | {x['recorded']} | 0 | — | — | {bt_txt} |")
            continue
        lo, hi = x["ci"]
        ic = "—" if not np.isfinite(x["ic"]) else f"{x['ic']:+.2f}" + ("" if not np.isfinite(lo) else f"（[{lo:+.2f}, {hi:+.2f}]）")
        flag = "" if x["eff"] >= MIN_EFF else f"（约 {x['eff']:.1f} 段，样本不足）"
        ups = " / ".join(f"{lab[i]} {'—' if not np.isfinite(x['up'][i]) else format(x['up'][i], '.0%')}（{x['cnt'][i]}）" for i in range(shortpos.N_TIERS))
        rows.append(f"| {name} | {x['recorded']} | {x['n']} | {ic}{flag} | {ups}；全部 {x['up_all']:.0%} | {bt_txt} |")
    md += ["", "| 信号 / 期限 | 已记录 | 已到期 | 前向 IC（90% 区间） | 各档上涨占比（天数） | 回测 |",
           "|---|---|---|---|---|---|", *rows, ""]
    return md
