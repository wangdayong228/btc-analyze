"""检查（2026-12-27）：钱包迁移对周期层打分和概率影响多大。

币在自己的钱包之间移动，也会把「最后移动价格 / 时间」重置为移动当天，已实现价格、MVRV、盈利供应占比等随之失真。
两种对照：
1. 剔除：去掉 5 个受影响的子项，周期层只用其余子项，概率用同一套方法重新拟合；
2. 冻结：受影响的链上量停在 2026-12-05（12-06 第一次大规模迁移的前一天），价格照常更新。
另外检验「剔除版」周期层在 2019 年起逐日样本外是否同样有用（没用的话，它也不能当对照）。
结果（2026-12-25）：受影响子项占周期层权重 43%；剔除后周期层 +1.62 → +1.50，冻结后不变，结论都不变。
剔除版的样本外技能不低于现行（跌超 20%：+0.164 对 +0.150，差值区间含 0），可以当对照，但不足以替换现行打分。
运行：.venv/bin/python scripts/migration_sensitivity.py
"""
import numpy as np
import pandas as pd

from btc_analyze.backtest import EVAL_START, PROB_TEST_START, _block_mean_ci, load_panel
from btc_analyze.migration import AFFECTED, without_affected
from btc_analyze.scoring import layer_scores, load_indicators, load_weights, prob, regime
from btc_analyze.scoring.components import COMPONENTS, indicator_components
from btc_analyze.storage import Store

FREEZE = pd.Timestamp("2026-12-05")


def line(name, lay, price, d):
    r = lay.loc[d]
    up = prob.up_probability(lay["composite"], price, d, EVAL_START)
    dd = regime.drawdown_probability(lay, price, d, EVAL_START)
    print(f"{name:10s} C {r['C']:+.2f} 综合 {r['composite']:+.2f} 上涨 " + " ".join(f"{x['h']}天 {x['p']:.0%}" for x in up)
          + "  90天跌超 " + " ".join(f"{x['thr']:.0%}: {x['p']:.1%}" for x in dd))


def main():
    store = Store()
    comp, price = load_panel(store)
    cw, lw, _ = load_weights()
    base = layer_scores(comp, cw, lw)
    clean = without_affected(comp)
    d = base.dropna(subset=["C", "T"]).index[-1]

    ind = load_indicators(store)
    fz, m = ind.copy(), ind.index > FREEZE
    for k in ("realized_price", "cvdd", "transfer_price", "supply_in_profit_pct"):
        fz.loc[m, k] = ind.loc[FREEZE, k]
    fz.loc[m, "balanced_price"] = fz["realized_price"] - fz["transfer_price"]
    fz.loc[m, "mvrv"] = fz["price"] / fz["realized_price"]
    fz.loc[m, "nupl"] = 1 - 1 / fz["mvrv"]
    scale = ind["mvrv_z"] / (ind["price"] - ind["realized_price"])      # = 流通量 / 市值标准差
    fz.loc[m, "mvrv_z"] = (fz["price"] - fz["realized_price"]) * scale
    c2, _ = indicator_components(fz)
    fcomp = comp.copy()
    fcomp.loc[fcomp.index > FREEZE, list(AFFECTED)] = c2.reindex(comp.index).loc[comp.index > FREEZE, list(AFFECTED)]
    frozen = layer_scores(fcomp, cw, lw)

    w = {c.key: cw.get(c.key, c.weight) for c in COMPONENTS if c.layer == "C"}
    print("受影响子项占周期层权重：%.0f%%" % (100 * sum(w[k] for k in AFFECTED) / sum(w.values())))
    print(d.date(), "子项 现行 / 冻结：", {k: (comp.loc[d, k], fcomp.loc[d, k]) for k in AFFECTED})
    print("其余子项：", {k: comp.loc[d, k] for k in w if k not in AFFECTED and w[k] > 0})
    for n, l in (("现行", base), ("剔除", clean), ("冻结", frozen)):
        line(n, l, price, d)
    x = (base["C"] - clean["C"])[base.index >= EVAL_START].dropna()
    print("历史上 现行−剔除 的周期层差：均值 %+.2f，10%%～90%% 分位 %+.2f～%+.2f，相关 %.2f" % (
        x.mean(), x.quantile(.1), x.quantile(.9), base["C"][x.index].corr(clean["C"][x.index])))

    print("\n样本外技能（对基准率），现行 vs 剔除：")
    for h in prob.HORIZONS:
        a, b = (prob.walk_forward(l["composite"], price, h, EVAL_START, PROB_TEST_START) for l in (base, clean))
        report(f"上涨 {h} 天", a, b, h)
    for thr in regime.DD_THRESHOLDS:
        a, b = (regime.drawdown_walk_forward(l, price, thr, EVAL_START, PROB_TEST_START) for l in (base, clean))
        report(f"跌超 {thr:.0%}", a, b, regime.DD_H)


def report(name, a, b, h):
    i = a.index.intersection(b.index)
    a, b = a.loc[i], b.loc[i]
    sk = lambda q, s=slice(None): 1 - ((q.p - q.y) ** 2)[s].mean() / ((q.base - q.y) ** 2)[s].mean()  # noqa: E731
    c = _block_mean_ci(((b.p - b.y) ** 2 - (a.p - a.y) ** 2).to_numpy(), h)
    s1, s2 = slice(None, "2022-12-31"), slice("2023-01-01", None)
    print(f"{name:8s} 现行 {sk(a):+.3f} ({sk(a, s1):+.3f}/{sk(a, s2):+.3f})  剔除 {sk(b):+.3f} ({sk(b, s1):+.3f}/{sk(b, s2):+.3f})"
          f"  Brier 差 [{c[0]:+.4f},{c[1]:+.4f}]")


if __name__ == "__main__":
    main()
