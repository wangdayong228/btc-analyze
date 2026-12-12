"""结构识别结果的文本输出。"""

from __future__ import annotations

LEVEL_NAMES = {"1w": "周线", "1d": "日线", "4h": "4 小时", "1h": "1 小时"}
DIR = {"up": "向上", "down": "向下"}


def _p(x) -> str:
    return "-" if x is None else f"{x:,.0f}"


def render(sm: dict, levels: list[str] | None = None) -> str:
    out: list[str] = []
    out.append(f"BTC 结构识别  最新日线 {sm['as_of_bar']}  收盘 {_p(sm['close'])}")
    for lvl, st in sm["levels"].items():
        if levels and lvl not in levels:
            continue
        out.append("")
        out.append(f"【{LEVEL_NAMES.get(lvl, lvl)}】K 线截至 {st['bar_time']}，收盘 {_p(st['close'])}")
        trend = f"走势类型：{st['trend']}"
        if st.get("trend_zs_count", 0) >= 2:
            trend += f"（{st['trend_zs_count']} 个同向中枢）"
        if st.get("trend_note"):
            trend += f"；{st['trend_note']}"
        out.append("  " + trend)
        if "last_zs" in st:
            z = st["last_zs"]
            out.append(f"  最近中枢：{z['start']} ~ {z['end']}，{z['bi_count']} 笔，ZD {_p(z['zd'])} ~ ZG {_p(z['zg'])}"
                       f"（波动区间 {_p(z['dd'])} ~ {_p(z['gg'])}），现价在{st['position']}")
        if "last_bi" in st:
            b = st["last_bi"]
            out.append(f"  最后一笔：{DIR[b['direction']]} {b['start']} {_p(b['start_price'])} → {b['end']} {_p(b['end_price'])}"
                       f"（{b['change_pct']:+.1f}%）")
        if "pending" in st:
            pd_ = st["pending"]
            msg = f"  未成笔：{DIR[pd_['direction']]} {pd_['bars']} 根 K 线，极值 {_p(pd_['extreme'])}（{pd_['change_pct']:+.1f}%）"
            if pd_["breaks_last_bi_start"]:
                msg += "，已越过最后一笔起点（最后一笔可能被延伸或改写）"
            out.append(msg)
        if "divergence" in st:
            d = st["divergence"]
            verdict = "背驰成立" if d["diverging"] else ("未创新极值" if not d["new_extreme"] else "力度未衰减，无背驰")
            ratio = abs(d["area_ratio"])
            note = "（MACD 柱一直没有回到同侧，强背驰）" if d["diverging"] and ratio < 0.05 else ""
            out.append(f"  离开段力度：自 {d['since']} {DIR[d['direction']]}，MACD 面积为进入段的 {ratio:.2f} 倍，{verdict}{note}")
        dow = st.get("dow", {})
        if dow.get("trend"):
            msg = f"  道氏结构：{dow['trend']}"
            if dow.get("last_highs"):
                msg += f"，高点 {' → '.join(_p(x) for x in dow['last_highs'])}，低点 {' → '.join(_p(x) for x in dow['last_lows'])}"
            if dow.get("note"):
                msg += f"；{dow['note']}"
            out.append(msg)
        for v in st.get("rsi_divergence", {}).values():
            out.append(f"  RSI {v}")
        if st.get("recent_signals"):
            out.append("  最近买卖点：")
            for s in st["recent_signals"][-3:]:
                out.append(f"    {s['time']} {s['kind']} {_p(s['price'])}（确认于 {s['confirmed_at']}）{s['detail']}")

    if sm.get("waves"):
        out.append("")
        out.append("【波浪计数】（主观性最强，仅作情景参考）")
        for lvl, counts in sm["waves"].items():
            if not counts:
                out.append(f"  {LEVEL_NAMES.get(lvl, lvl)}：最近的摆动点找不到满足规则的计数（可能处于更大级别的浪中）")
            for i, c in enumerate(counts):
                tag = "主计数" if i == 0 else "备选"
                pts = " ".join(f"{p['label']}:{_p(p['price'])}" for p in c["points"])
                out.append(f"  {LEVEL_NAMES.get(lvl, lvl)}{tag}（{'推动向上' if c['direction'] == 'up' else '推动向下'}，得分 {c['score']}）：{c['position']}")
                out.append(f"    {pts}")
                if c.get("progress"):
                    out.append(f"    {c['progress']}")
                extra = []
                if c.get("invalidation") is not None:
                    extra.append(f"失效价 {_p(c['invalidation'])}")
                if c.get("warning") is not None:
                    extra.append(f"警戒价 {_p(c['warning'])}")
                if c.get("targets"):
                    extra.append("目标 " + "、".join(f"{n} {_p(v)}" for n, v in c["targets"]))
                if extra:
                    out.append("    " + "；".join(extra))

    kl = sm.get("key_levels")
    if kl:
        out.append("")
        out.append("【关键位】（多来源 1.5% 内聚类，分数越高越重要）")
        for side, name in (("resistances", "阻力"), ("supports", "支撑")):
            rows = kl[side] if side == "supports" else list(reversed(kl[side]))
            for c in rows:
                out.append(f"  {name} {_p(c['price']):>8}  {c['distance_pct']:+6.1f}%  分数 {c['score']:<4}  {'、'.join(c['sources'][:4])}")
            if side == "resistances":
                out.append(f"  ---- 现价 {_p(sm['close'])} ----")
    return "\n".join(out)
