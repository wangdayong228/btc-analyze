"""Command line: `python -m btc_analyze collect|status|sources|compute|show|compare|structure|report|backtest|chan-backtest`."""

from __future__ import annotations

import argparse
import logging
import sys
import time

import pandas as pd

from btc_analyze.collectors import ALL, REGISTRY
from btc_analyze.storage import Store

log = logging.getLogger("btc_analyze")


def cmd_collect(args: argparse.Namespace) -> int:
    names = args.sources or [c.name for c in ALL]
    unknown = [n for n in names if n not in REGISTRY]
    if unknown:
        print(f"未知数据源: {', '.join(unknown)}；可用: {', '.join(REGISTRY)}", file=sys.stderr)
        return 2
    store = Store()
    failed = []
    try:
        for name in names:
            collector = REGISTRY[name]
            collector.note = ""
            started = time.monotonic()
            try:
                rows = collector.run(store)
                status = "partial" if collector.note else "ok"
                store.log_run(name, status, rows, time.monotonic() - started, collector.note)
                log.info("[%s] %s: %d rows %s", status, name, rows, collector.note)
            except Exception as exc:  # 单个数据源失败不影响其他数据源
                failed.append(name)
                store.log_run(name, "error", 0, time.monotonic() - started, repr(exc)[:500])
                log.exception("[error] %s", name)
    finally:
        store.close()
    if failed:
        log.error("失败的数据源: %s", ", ".join(failed))
        return 1
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    store = Store()
    try:
        with pd.option_context("display.max_rows", None, "display.width", 200, "display.max_colwidth", 60):
            print(store.status().to_string(index=False))
            if args.runs:
                print()
                print(store.recent_runs(args.runs).to_string(index=False))
    finally:
        store.close()
    return 0


def cmd_compute(args: argparse.Namespace) -> int:
    from btc_analyze.indicators import compute_all
    from btc_analyze.indicators.view import latest_table, overlay_text

    store = Store()
    try:
        started = time.monotonic()
        result = compute_all(store)
        n = store.replace_indicators(result.daily, result.overlay)
        log.info("computed %d indicators, %d rows in %.1fs", result.daily.shape[1], n, time.monotonic() - started)
        if not args.quiet:
            print(latest_table(result.daily))
            print(overlay_text(result.overlay))
    finally:
        store.close()
    return 0


def _load_indicators(store: Store) -> pd.DataFrame:
    df = store.con.execute("SELECT name, date, value FROM indicators").df()
    if df.empty:
        raise SystemExit("还没有计算结果，请先运行 compute")
    wide = df.pivot(index="date", columns="name", values="value")
    wide.index = pd.DatetimeIndex(wide.index)
    return wide.sort_index()


def cmd_show(args: argparse.Namespace) -> int:
    from btc_analyze.indicators.view import latest_table, overlay_text

    store = Store()
    try:
        daily = _load_indicators(store)
        on = pd.Timestamp(args.date) if args.date else None
        print(latest_table(daily, on))
        if on is None:
            overlay = store.con.execute('SELECT unit, cycle, "offset", value FROM halving_overlay').df()
            print(overlay_text(overlay))
    finally:
        store.close()
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """对比自算指标与另一个数据源（如 LookNode CSV）的同名指标。"""
    store = Store()
    try:
        mine = _load_indicators(store).get(args.indicator)
        if mine is None:
            print(f"没有指标 {args.indicator}", file=sys.stderr)
            return 2
        source, _, metric = args.other.partition(":")
        other = store.con.execute(
            "SELECT ts::DATE AS date, value FROM series WHERE source=? AND metric=? ORDER BY ts", [source, metric]
        ).df()
        if other.empty:
            print(f"没有数据 {args.other}（格式 source:metric，如 looknode:chipPriceDis5Per.value）", file=sys.stderr)
            return 2
        other = pd.Series(other["value"].to_numpy(), index=pd.DatetimeIndex(other["date"]))
        both = pd.concat({"mine": mine, "other": other}, axis=1).dropna()
        if args.days:
            both = both.iloc[-args.days:]
        if both.empty:
            print("两者没有重叠的日期", file=sys.stderr)
            return 1
        rel = (both["mine"] / both["other"] - 1).abs() * 100
        print(f"重叠 {len(both)} 天：{both.index.min():%Y-%m-%d} ~ {both.index.max():%Y-%m-%d}")
        print(f"相对偏差：中位数 {rel.median():.2f}%，90 分位 {rel.quantile(0.9):.2f}%，最大 {rel.max():.2f}%（{rel.idxmax():%Y-%m-%d}）")
        tail = both.tail(5).assign(diff_pct=(both["mine"] / both["other"] - 1) * 100)
        print(tail.to_string())
        return 0 if rel.median() <= args.tolerance else 1
    finally:
        store.close()


def cmd_structure(args: argparse.Namespace) -> int:
    from btc_analyze.structure import compute_structure, view

    store = Store()
    try:
        if args.saved:
            import json

            row = store._all("SELECT summary FROM structure_snapshots ORDER BY as_of DESC LIMIT 1")
            if not row:
                print("还没有存档，先运行 structure")
                return 1
            summary = json.loads(row[0][0])
        else:
            t = time.time()
            res = compute_structure(store)
            store.replace_structure(res.frames, res.summary)
            summary = res.summary
            log.info("结构识别完成，用时 %.1fs", time.time() - t)
    finally:
        store.close()
    if not args.quiet:
        print(view.render(summary, args.level or None))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from btc_analyze import config, report
    from btc_analyze.scoring import compute_scores
    from btc_analyze.structure import compute_structure

    store = Store()
    try:
        if args.saved:
            row = store._all("SELECT markdown FROM daily_reports ORDER BY data_date DESC LIMIT 1")
            if not row:
                print("还没有报告存档，先运行 report")
                return 1
            print(row[0][0])
            return 0
        t = time.time()
        sr = compute_structure(store)
        store.replace_structure(sr.frames, sr.summary)
        res = compute_scores(store, sr.summary)
        text, rec = report.build(store, res)
        store.save_scores(res.components, res.layers, rec)
        from btc_analyze.web.export import export
        export(store)
    finally:
        store.close()
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.REPORTS_DIR / f"{res.date:%Y-%m-%d}.md"
    path.write_text(text, encoding="utf-8")
    log.info("报告 %s：%s，综合分 %+.2f，置信度 %s，用时 %.1fs", path, res.conclusion,
             rec["composite"], res.confidence, time.time() - t)
    if not args.quiet:
        print(text)
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from btc_analyze.web.export import export

    store = Store()
    try:
        info = export(store)
    finally:
        store.close()
    log.info("网页数据已导出：%d 天历史，%d 份存档日报 → %s", info["days"], info["reports"], info["dir"])
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from btc_analyze.web.export import SITE_DIR
    from btc_analyze.web.server import serve

    if not (SITE_DIR / "index.json").exists():
        log.info("还没有网页数据，先导出")
        if cmd_export(args):
            return 1
    serve(args.host, args.port)
    return 0


def cmd_chan_backtest(args: argparse.Namespace) -> int:
    from btc_analyze import chan_backtest, config

    t = time.time()
    store = Store()
    try:
        md, _ = chan_backtest.run(store, tuple(args.level or ("1w", "1d", "4h")))
    finally:
        store.close()
    out = config.DATA_DIR / "backtest"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"chan-strategy-{time.strftime('%Y-%m-%d')}.md"
    path.write_text(md, encoding="utf-8")
    log.info("缠论策略回测 %s，用时 %.0fs", path, time.time() - t)
    if not args.quiet:
        print(md)
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    import json

    from btc_analyze import backtest, config
    from btc_analyze.scoring.explain import EVIDENCE_FILE

    store = Store()
    try:
        if not store._scalar("SELECT count(*) FROM scores"):
            print("还没有历史分数，先运行 report")
            return 1
        t = time.time()
        if args.write_weights:
            w = backtest.write_pruned_weights(store)
            log.info("已写入 weights.json：%d 个子项不计分", sum(1 for v in w["component_weights"].values() if v == 0))
            log.info("权重变了，历史分数需要重算：请运行 report，然后再运行 backtest 查看新结果")
            return 0
        res = backtest.run(store)
    finally:
        store.close()
    out = config.DATA_DIR / "backtest"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{time.strftime('%Y-%m-%d')}.md"
    path.write_text(res.markdown, encoding="utf-8")
    EVIDENCE_FILE.write_text(json.dumps(res.evidence, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    log.info("回测报告 %s，用时 %.0fs", path, time.time() - t)
    if not args.quiet:
        print(res.markdown)
    return 0


def cmd_sources(_: argparse.Namespace) -> int:
    for c in ALL:
        print(f"{c.name:<16} {c.description}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="btc-analyze", description="BTC 每日分析")
    parser.add_argument("-v", "--verbose", action="store_true", help="输出调试日志")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("collect", help="采集数据（库为空时自动回补全部历史，之后增量）")
    p.add_argument("sources", nargs="*", help="只采集指定数据源，默认全部")
    p.set_defaults(func=cmd_collect)

    p = sub.add_parser("status", help="查看库中各数据的条数与时间范围")
    p.add_argument("--runs", type=int, default=0, metavar="N", help="同时显示最近 N 条采集日志")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("compute", help="计算全部指标并存库，输出最新值")
    p.add_argument("-q", "--quiet", action="store_true", help="只计算不输出")
    p.set_defaults(func=cmd_compute)

    p = sub.add_parser("show", help="查看已计算的指标")
    p.add_argument("--date", help="查看某一天（YYYY-MM-DD）的值，默认最新")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("compare", help="自算指标与其他来源对照，如 compare chip_density_5pct looknode:chipPriceDis5Per.value")
    p.add_argument("indicator", help="自算指标名（见 show 输出对应的英文名或 meta.py）")
    p.add_argument("other", help="对照数据 source:metric")
    p.add_argument("--days", type=int, default=0, help="只比较最近 N 个重叠日")
    p.add_argument("--tolerance", type=float, default=3.0, help="中位相对偏差超过该百分比时返回非 0")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("structure", help="结构识别：多级别缠论、道氏结构、波浪计数、关键位，存库并输出")
    p.add_argument("--level", action="append", choices=["1w", "1d", "4h", "1h"], help="只显示指定级别（可重复）")
    p.add_argument("--saved", action="store_true", help="不重新计算，显示最近一次存档")
    p.add_argument("-q", "--quiet", action="store_true", help="只计算不输出")
    p.set_defaults(func=cmd_structure)

    p = sub.add_parser("report", help="结构识别 + 打分 + 生成每日报告（data/reports/<日期>.md），并存档")
    p.add_argument("--saved", action="store_true", help="不重新生成，输出最近一次存档的报告")
    p.add_argument("-q", "--quiet", action="store_true", help="只生成不输出")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("backtest", help="P5 回测：逐条规则、阈值敏感性、冲突处理、结论命中率、权重方案对比（基于 report 存下的历史分数）")
    p.add_argument("-q", "--quiet", action="store_true", help="只生成不输出")
    p.add_argument("--write-weights", action="store_true", help="按全部历史重新决定剔除哪些子项，写入 scoring/weights.json")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("chan-backtest", help="缠论买卖点策略回测：逐 K 线前推信号，按止损 / 反向信号或 2R 出场，对比随机入场（data/backtest/chan-strategy-<日期>.md）")
    p.add_argument("--level", action="append", choices=["1w", "1d", "4h"], help="只测指定级别，可重复；默认 1w、1d、4h")
    p.add_argument("-q", "--quiet", action="store_true", help="只生成不输出")
    p.set_defaults(func=cmd_chan_backtest)

    p = sub.add_parser("export", help="把历史分数和存档日报导出为网页数据（data/site/；report 会自动执行）")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("serve", help="启动网页服务（只读 data/site/，不占用数据库）")
    p.add_argument("--host", default="127.0.0.1", help="监听地址；0.0.0.0 允许局域网内其他设备访问（默认只限本机）")
    p.add_argument("--port", type=int, default=8686)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("sources", help="列出全部数据源")
    p.set_defaults(func=cmd_sources)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    return args.func(args)
