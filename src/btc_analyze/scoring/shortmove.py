"""短期大波动概率：未来 h 天内最高价涨超 / 最低价跌超 MOVE 的概率（多特征岭回归逻辑模型）。

回测第 13 节用这里的函数做逐日样本外检验，日报用同一套函数做"影子预测"（只存档、不展示）：
- 事件：未来 h 天内（不含当天）Binance 日线最高价 ≥ 收盘 ×(1+MOVE)，或最低价 ≤ 收盘 ×(1−MOVE)；
- 特征按训练集标准化；收缩强度 LAM × 样本天数 / 365（只收缩斜率），理由同 prob.py；
- 对日期 d，训练样本 = START 之后、结果已揭晓（日期 ≤ d − h）的日子。

检验结论（2026-12-12）：DVOL 能预测"会不会大波动"，但几乎不知道方向；资金费率、持仓量等没有增量；
全市场多空人数比是唯一对"急跌"有弱增量的信号，但比较了 36 组、且增量集中在 2024 年以后，证据不够硬，
所以只作为影子预测接入前向验证（见 forward.py），用事后揭晓的成绩决定是否展示。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from btc_analyze.storage import Store

START = pd.Timestamp("2021-03-24")   # DVOL 起点
MOVE = 0.10
LAM = 1.0
MIN_TRAIN = 365

# 影子预测：期限 × 事件 × 模型（模型名 → 特征列）
SHADOW_H = (7, 14)
SHADOW_EVENTS = ("drop", "big")
SHADOW_MODELS = {"dvol": ["ldvol"], "dvol_ls": ["ldvol", "ls"]}
EVENT_NAMES = {"big": f"涨或跌超 {MOVE:.0%}", "drop": f"跌超 {MOVE:.0%}", "rise": f"涨超 {MOVE:.0%}"}
MODEL_NAMES = {"dvol": "只用 DVOL", "dvol_ls": "DVOL + 多空人数比"}

# 回测第 13 节（2026-12-12，2022-04 起逐日样本外）的技能分，日报引用
BACKTEST = {
    (7, "drop"): {"dvol": 0.045, "dvol_ls": 0.076},
    (7, "big"): {"dvol": 0.083, "dvol_ls": 0.091},
    (14, "drop"): {"dvol": 0.043, "dvol_ls": 0.076},
    (14, "big"): {"dvol": 0.086, "dvol_ls": 0.094},
}


def load_ohlc(store: Store) -> pd.DataFrame:
    k = store.con.execute("SELECT ts, high, low, close FROM ohlcv WHERE source='binance' AND symbol='BTCUSDT' "
                          "AND interval='1d' ORDER BY ts").df()
    k["ts"] = pd.to_datetime(k["ts"])
    return k.set_index("ts")


def features(ind: pd.DataFrame, close: pd.Series) -> pd.DataFrame:
    idx = close.index
    g = lambda n: ind[n].reindex(idx) if n in ind else pd.Series(np.nan, index=idx)  # noqa: E731
    r = np.log(close).diff()
    rv30 = r.rolling(30).std() * np.sqrt(365)
    f = pd.DataFrame(index=idx)
    f["ldvol"] = np.log(g("dvol") / 100)
    f["vrp"] = f["ldvol"] - np.log(rv30)
    f["rv7_30"] = np.log(r.rolling(7).std() / r.rolling(30).std())
    f["fund"] = g("funding_rate_7d_avg") * 100
    f["fund_abs"] = f["fund"].abs()
    f["oi7"] = g("oi_7d_change_pct")
    f["oi_mcap_pct"] = g("oi_to_mcap").rolling(365, min_periods=180).rank(pct=True)
    f["ls"] = np.log(g("global_ls_account_ratio"))
    f["ret7"] = np.log(close / close.shift(7))
    f["ret30"] = np.log(close / close.shift(30))
    return f


def targets(close: pd.Series, high: pd.Series, low: pd.Series, h: int) -> pd.DataFrame:
    """未来 h 天内（不含当天）最高价涨超 / 最低价跌超 MOVE；未走完的日子为 NaN。"""
    fh = pd.concat([high.shift(-i) for i in range(1, h + 1)], axis=1).max(axis=1)
    fl = pd.concat([low.shift(-i) for i in range(1, h + 1)], axis=1).min(axis=1)
    up, dn = fh / close - 1 >= MOVE, fl / close - 1 <= -MOVE
    return pd.DataFrame({"big": (up | dn).astype(float), "drop": dn.astype(float), "rise": up.astype(float)}).where(close.shift(-h).notna())


def fit_logit(X: np.ndarray, y: np.ndarray, lam: float = LAM) -> np.ndarray:
    n, k = X.shape
    Xb = np.column_stack([np.ones(n), X])
    w = np.zeros(k + 1)
    w[0] = np.log((y.mean() + 1e-3) / (1 - y.mean() + 1e-3))
    reg = lam * n / 365 * np.r_[1e-6, np.ones(k)]
    for _ in range(30):
        pr = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        step = np.linalg.lstsq((Xb * (pr * (1 - pr))[:, None]).T @ Xb + np.diag(reg), Xb.T @ (pr - y) + reg * w, rcond=None)[0]
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


def _frame(f: pd.DataFrame, cols: list[str], y: pd.Series) -> pd.DataFrame:
    df = f[cols].join(y.rename("y")).loc[START:]
    return df[df[cols].notna().all(axis=1)]


def _predict_one(df: pd.DataFrame, cols: list[str], d: pd.Timestamp, h: int) -> tuple[float, float] | None:
    tr = df.loc[: d - pd.Timedelta(days=h)].dropna(subset=["y"])
    if len(tr) < MIN_TRAIN or d not in df.index:
        return None
    X = tr[cols].to_numpy()
    mu, sd = X.mean(0), X.std(0) + 1e-9
    w = fit_logit((X - mu) / sd, tr["y"].to_numpy())
    x = (df.loc[d, cols].to_numpy(dtype=float) - mu) / sd
    return float(1 / (1 + np.exp(-(w[0] + x @ w[1:])))), float(tr["y"].mean())


def walk(f: pd.DataFrame, cols: list[str], y: pd.Series, h: int, test_start: pd.Timestamp, refit: int = 7) -> pd.DataFrame:
    """逐日样本外：训练样本的结果日 ≤ 当天，每 refit 天重新拟合（特征按训练集标准化）。"""
    df = _frame(f, cols, y)
    out, w, last = {}, None, None
    for d in df.index[df.index >= test_start]:
        tr = df.loc[: d - pd.Timedelta(days=h)].dropna(subset=["y"])
        if len(tr) < MIN_TRAIN:
            continue
        if last is None or (d - last).days >= refit:
            X = tr[cols].to_numpy()
            mu, sd = X.mean(0), X.std(0) + 1e-9
            w, base, last = fit_logit((X - mu) / sd, tr["y"].to_numpy()), tr["y"].mean(), d
        x = (df.loc[d, cols].to_numpy(dtype=float) - mu) / sd
        out[d] = (1 / (1 + np.exp(-(w[0] + x @ w[1:]))), base, df.loc[d, "y"])
    return pd.DataFrame(out, index=["p", "base", "y"]).T.dropna()


def shadow_probs(ohlc: pd.DataFrame, ind: pd.DataFrame, d: pd.Timestamp) -> list[dict]:
    """日期 d 的影子预测（每天用截至 d 已揭晓的样本重新拟合）；数据缺失的组合不给。"""
    d = pd.Timestamp(d)
    k = ohlc.loc[:d]
    if d not in k.index:
        return []
    f = features(ind, k["close"])
    out = []
    for h in SHADOW_H:
        T = targets(k["close"], k["high"], k["low"], h)
        for ev in SHADOW_EVENTS:
            for m, cols in SHADOW_MODELS.items():
                r = _predict_one(_frame(f, cols, T[ev]), cols, d, h)
                if r is not None:
                    out.append({"h": h, "event": ev, "model": m, "p": r[0], "base": r[1]})
    return out
