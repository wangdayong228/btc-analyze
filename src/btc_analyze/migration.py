"""钱包迁移提示：2026-12 起交易所和大户把币搬到公钥未暴露的新地址，部分链上指标因此失真。

币在自己的钱包之间移动也算一次链上转移，会把「最后移动价格 / 时间」重置为移动当天，并不代表买卖。
FACTS 里的数量是 2026-12-27 人工查证的，不会自动更新；每条都带日期和来源，日报超过 STALE_DAYS 天会注明数字已旧。
同一批币可能多次移动，各家口径也不同，这些数量互相重叠，不能相加。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from btc_analyze.scoring import layer_scores, load_weights, prob, regime
from btc_analyze.scoring.components import BY_KEY, COMPONENTS

START = pd.Timestamp("2026-12-06")   # 第一次大规模迁移（币安）
END = pd.Timestamp("2027-04-30")     # 币安计划 2027-03 底完成，再加 30 天让 30 日变化类指标走出窗口
CHECKED = pd.Timestamp("2026-12-27")
STALE_DAYS = 14

# 打分里受影响的子项；其余周期层子项只用价格、挖矿收入或日历
AFFECTED = ("pct_mvrv_z", "pct_nupl", "supply_in_profit", "cost_lines", "mvrv_overlay")
AFFECTED_OTHER = "LTH / STH 成本、LTH 供应、SOPR、CVDD、Balanced 价格、筹码集中度、交易所余额与净流入"

FACTS = [
    {"text": "全网：公钥已暴露的 BTC 在 30 天内减少 **177 万枚**，降到 546 万枚（占供应 27.1%），是有记录以来最大的 30 天降幅。"
             "这是净减少量，用来近似迁移规模",
     "asof": "2026-12-25", "source": "Glassnode", "url": "https://quantum.glassnode.com/"},
    {"text": "币安：12-06 把 **340,526 枚**转入 8 个新地址", "asof": "2026-12-06", "source": "Galaxy Research，CNBC 报道",
     "url": "https://www.cnbc.com/2026/12/08/binance-bitcoin-quantum-fears.html"},
    {"text": "币安：12-06、12-11、12-12 三天合计约 **506,400 枚**（已含上一条；其中部分币可能被多次移动）", "asof": "2026-12-12",
     "source": "CryptoQuant，CoinDesk 报道",
     "url": "https://www.coindesk.com/markets/2026/12/21/bitcoin-s-quantum-exposed-supply-falls-by-1-56-million-btc-in-a-month"},
    {"text": "币安 + Upbit：合计约 **706,000 枚**（Upbit 于 12-10 迁移，未查到它单独的数量；此数为媒体转述，未找到原始出处）",
     "asof": "2026-12-20", "source": "COINOTAG",
     "url": "https://en.coinotag.com/binance-upbit-move-706000-bitcoin-quantum-migration"},
    {"text": "Coinbase：12-16 开始，12-21 称 92% 的 BTC 已完成，其余计划 2027-01-19 前完成；未查到数量", "asof": "2026-12-21",
     "source": "Cryptonomist", "url": "https://en.cryptonomist.ch/2026/12/26/bitcoin-quantum-exposure/"},
]
NEXT = "迁移还没结束：交易所仍有约 155 万枚在公钥已暴露的地址上（Glassnode，2026-12-25），币安计划 2027 年 3 月底完成。"


def active(date: pd.Timestamp) -> bool:
    return START <= date <= END


def without_affected(components: pd.DataFrame) -> pd.DataFrame:
    """去掉受影响子项后的层得分（全历史，同一套权重），概率可用同一方法重新拟合。"""
    cw, lw, _ = load_weights()
    return layer_scores(components, {**cw, **{k: 0.0 for k in AFFECTED}}, lw)


def _probs(layers: pd.DataFrame, price: pd.Series, d: pd.Timestamp) -> dict:
    from btc_analyze.backtest import EVAL_START

    up = {x["h"]: x["p"] for x in prob.up_probability(layers["composite"], price, d, EVAL_START, horizons=(90,))}
    dd = {x["thr"]: x["p"] for x in regime.drawdown_probability(layers, price, d, EVAL_START, thresholds=(0.2,))}
    return {"c": float(layers.at[d, "C"]), "composite": float(layers.at[d, "composite"]), "up90": up[90], "dd20": dd[0.2]}


def assess(r) -> dict | None:
    """r 是 ScoreResult。不在迁移期返回 None；否则给出提示所需的全部文字和数字（日报与网页共用）。"""
    d = r.date
    if not active(d):
        return None
    price = r.indicators["price"]
    now, clean = _probs(r.layers, price, d), _probs(without_affected(r.components), price, d)
    cw = load_weights()[0]
    w = {c.key: cw.get(c.key, c.weight) for c in COMPONENTS if c.layer == "C"}
    out = {
        "facts": FACTS, "next": NEXT, "checked": f"{CHECKED:%Y-%m-%d}",
        "stale": bool((d - CHECKED).days > STALE_DAYS),
        "affected": "、".join(BY_KEY[k].label for k in AFFECTED), "affected_other": AFFECTED_OTHER,
        "weight": sum(w[k] for k in AFFECTED) / sum(w.values()), "now": now, "clean": clean,
    }
    out["impact"], out["traces"] = _impact(out), _traces(r.indicators, d)
    return out


def _impact(a: dict) -> str:
    n, c = a["now"], a["clean"]
    txt = (f"对结论的影响：受影响的子项占周期层权重 {a['weight']:.0%}。去掉它们、用同样方法重算，周期层 {n['c']:+.2f} → {c['c']:+.2f}，"
           f"综合分 {n['composite']:+.2f} → {c['composite']:+.2f}")
    if None not in (n["up90"], c["up90"], n["dd20"], c["dd20"]):
        txt += (f"，90 天上涨概率 {n['up90']:.0%} → {c['up90']:.0%}，90 天跌超 20% 的概率 {n['dd20']:.0%} → {c['dd20']:.0%}")
        same = (n["c"] >= regime.C_CHEAP) == (c["c"] >= regime.C_CHEAP) and (n["c"] <= regime.C_EXPENSIVE) == (c["c"] <= regime.C_EXPENSIVE) \
            and regime.dd_level(n["dd20"]) == regime.dd_level(c["dd20"]) and abs(n["up90"] - c["up90"]) < prob.EDGE
        txt += "。**结论不依赖这些子项**" if same else "。**两者差别较大，今天的周期判断和概率要打折看**"
    return txt + "。"


def _traces(ind: pd.DataFrame, d: pd.Timestamp) -> str:
    """本地数据里能看到的痕迹：提醒这些变化不能直接读成买卖。"""
    g = lambda k: ind.at[d, k] if k in ind and np.isfinite(ind.at[d, k]) else None  # noqa: E731
    parts = []
    if (v := g("lth_supply_30d_change")) is not None:
        parts.append(f"长期持有者供应 30 日变化 {v / 1e4:+,.0f} 万枚")
    if (v := g("exchange_balance_30d_change_pct")) is not None:
        parts.append(f"交易所余额 30 日变化 {v:+.1f}%")
    base = START - pd.Timedelta(days=1)
    for k, name in (("cvdd", "CVDD"), ("realized_price", "已实现价格")):
        if (v := g(k)) is not None and base in ind.index and np.isfinite(b := ind.at[base, k]):
            parts.append(f"{name}（自 {base:%m-%d}） {v / b - 1:+.1%}")
    return ("本库数据里的痕迹（迁移和真实买卖混在一起，不能直接读成抛售或提币囤积）：" + "，".join(parts) + "。") if parts else ""


def brief(a: dict) -> str:
    """一句话结论里的提示。"""
    return ("⚠ **链上数据受钱包迁移影响**：交易所和大户正把币搬到新地址，30 天内公钥已暴露的 BTC 减少 177 万枚（Glassnode，截至 2026-12-25），"
            "币安约搬了 50.6 万枚（CryptoQuant，截至 12-12）。搬家会让长期持有者供应、成本线、交易所净流出等看起来像抛售或提币。"
            + a["impact"])


def section(a: dict) -> list[str]:
    """周期层一节里的完整说明。"""
    md = ["### 链上数据受钱包迁移影响", "",
          "币在自己的钱包之间移动，也会把「最后移动价格 / 时间」重置为移动当天。下面这些指标因此失真，迁移期间不要单独拿来判断：",
          f"- 计分的：{a['affected']}；", f"- 只作参考的：{a['affected_other']}。", "",
          f"查到的迁移数量（{a['checked']} 人工查证，口径不同且互相重叠，不能相加）"
          + ("；**数字已超过两周未更新，请重新查证**：" if a["stale"] else "："), "",
          "| 数量 | 截至 | 来源 |", "|---|---|---|"]
    md += [f"| {f['text']} | {f['asof']} | [{f['source']}]({f['url']}) |" for f in a["facts"]]
    md += ["", f"- {a['next']}"]
    if a["traces"]:
        md.append(f"- {a['traces']}")
    return md + [f"- {a['impact']}", ""]
