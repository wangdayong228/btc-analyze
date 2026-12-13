"""前向验证：把每天日报给出的上涨概率原样存下来，到期后用真实价格打分。

回测再严格也是"事后"做的：模型是看过历史结果后选出来的，有选择偏差。只有事先记下、之后才揭晓的预测才能说明真实水平。

- 每个数据日、每个期限只记第一次预测（之后重算日报不会覆盖），同时记下综合分、权重版本和代码版本；
- 预测必须在该日 K 线收盘后 ON_TIME_HOURS 小时内做出才算"按时"，补跑的旧日期照样记录但不参与打分；
- 到期（数据日 + h 天的收盘价已知）后，上涨 = 到期收盘价 > 数据日收盘价，与回测口径一致；
- 打分用 Brier 分数，和"永远报历史基准率"比较（技能分 = 1 − 模型 / 基准）。相邻日子的预测高度重叠，
  有效样本约为 已到期天数 / h，少于 MIN_EFF 段时只展示、不下结论。

"""

from __future__ import annotations

import logging
import subprocess
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from btc_analyze import config
from btc_analyze.scoring import prob
from btc_analyze.storage import Store, utcnow

log = logging.getLogger(__name__)

ON_TIME_HOURS = 48
MIN_EFF = 5  # 有效样本（已到期天数 / h）少于这个数时只作观察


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
        return "实盘记录：今天开始存档预测，到期后自动打分（见第 9 节）。"
    parts = []
    for x in sorted(ev["horizons"], key=lambda x: -x["h"]):
        if not x["resolved"]:
            due = f"，{x['next_due']:%Y-%m-%d} 起陆续揭晓" if x["next_due"] is not None else ""
            parts.append(f"{x['h']} 天预测已记录 {x['recorded']} 天、尚无到期{due}")
        else:
            bss = "—" if x.get("bss") is None else f"{x['bss']:+.0%}"
            parts.append(f"{x['h']} 天已到期 {x['resolved']} 天、技能分 {bss}" + ("" if x["enough"] else "（样本不足）"))
    return f"实盘记录（自 {ev['first']:%Y-%m-%d}）：" + "；".join(parts) + "。详见第 9 节。"


def section(ev: dict) -> list[str]:
    """日报里的「实盘记录（前向验证）」一节。"""
    md = ["## 9. 实盘记录（前向验证）"]
    if not ev["first"]:
        md += ["- 还没有记录。从今天起每份日报的上涨概率都会原样存档，到期后自动打分。", ""]
        return md
    md.append(f"- 自 {ev['first']:%Y-%m-%d} 起已记录 {ev['days']} 天的预测（只记每天第一次生成的日报，之后重算不覆盖）"
              + (f"；其中 {ev['late']} 天是补跑的，不参与打分" if ev["late"] else "") + "。")
    rows = []
    for x in sorted(ev["horizons"], key=lambda x: -x["h"]):
        bt = x["backtest"]
        bt_txt = f"{bt['bss']:+.1%}" if bt else "—"
        if not x["resolved"]:
            due = f"{x['next_due']:%Y-%m-%d} 起" if x["next_due"] is not None else "—"
            rows.append(f"| {x['h']} 天 | {x['recorded']} | 0 | 第一批结果 {due} | — | {bt_txt} |")
            continue
        bss = "—" if x.get("bss") is None else f"{x['bss']:+.1%}"
        tilt = []
        if x["hi_n"]:
            tilt.append(f"偏多 {x['hi_n']} 天 → 上涨 {x['hi_up']:.0%}")
        if x["lo_n"]:
            tilt.append(f"偏空 {x['lo_n']} 天 → 上涨 {x['lo_up']:.0%}")
        note = f"实际上涨 {x['up']:.0%}，平均预测 {x['p_mean']:.0%}" + ("；" + "，".join(tilt) if tilt else "")
        flag = "" if x["enough"] else f"（约 {x['eff']:.1f} 段，样本不足）"
        rows.append(f"| {x['h']} 天 | {x['recorded']} | {x['resolved']} | {note} | {bss}{flag} | {bt_txt} |")
    md += ["", "| 期限 | 已记录 | 已到期 | 结果 | 技能分（实盘） | 技能分（回测） |", "|---|---|---|---|---|---|", *rows, ""]
    md.append(f"- 技能分 > 0 表示比\"永远报历史基准\"准。相邻日子的预测高度重叠，有效样本约为 已到期天数 ÷ 期限，"
              f"少于 {MIN_EFF} 段时只作观察，不能说明好坏。")
    md.append("")
    return md
