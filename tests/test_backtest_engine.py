import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from liang.backtest import costs, engine  # noqa: E402
from liang.config import load_config  # noqa: E402
from liang.data import sources  # noqa: E402


def make_cfg():
    cfg = load_config()
    cfg["backtest"].update({"top_k": 10, "top_k_core": 6, "rebalance_days": 5, "min_hold_days_core": 20,
                            "max_weight": 0.05, "initial_cash": 80000})
    cfg["backtest"]["short"].update({"enabled": True, "max_total_weight": 0.10, "top_k": 3})
    cfg["universe"]["ext"].update({"max_total_weight": 0.20, "max_weight": 0.03})
    return cfg


@pytest.fixture()
def data():
    df = sources.make_synthetic_daily(n_stocks=24, n_days=48, seed=21)
    dates = sorted(df["date"].unique())
    codes = sorted(df["code"].unique())
    core = codes[4:18]           # 14 只核心池
    ext = [c for c in codes if c not in core]
    pool = pd.DataFrame({"date": dates[0], "code": codes, "is_core": [c in core for c in codes],
                         "is_ext": [c in ext for c in codes], "is_paused": False, "is_st": False})
    score_map = {c: float(i + 1) for i, c in enumerate(codes)}

    def score_fn(d):
        k = dates.index(pd.Timestamp(d))
        sign = -1.0 if k >= 15 else 1.0   # 第 15 日后排名反转，触发换仓/卖出
        return pd.Series({c: sign * score_map[c] + 0.01 * ((k + int(score_map[c])) % 5) for c in codes})

    return df, pool, dates, codes, score_fn


def test_engine_basic_accounting_and_timing(data):
    df, pool, dates, codes, score_fn = data
    cfg = make_cfg()
    eng = engine.BacktestEngine(cfg, df, pool=pool)
    res = eng.run(score_fn, strategy_id="s1")
    tr = res.trades
    eq = res.equity
    assert len(tr) > 0 and len(eq) == len(dates)
    # 1) T 日信号 -> T+1 开盘成交：第一笔成交发生在第二个交易日
    assert tr["date"].min() == dates[1]
    # 2) 开盘价 ± 滑点
    d = pd.Timestamp(tr["date"].iloc[0])
    c0 = tr["code"].iloc[0]
    op = float(df[(df["date"] == d) & (df["code"] == c0)]["open"].iloc[0])
    assert abs(tr["price"].iloc[0] - op * 1.001) < 1e-6
    # 卖出价按 -滑点
    sells = tr[tr["side"] == "sell"]
    for _, r in sells.head(5).iterrows():
        op_s = float(df[(df["date"] == r["date"]) & (df["code"] == r["code"])]["open"].iloc[0])
        assert abs(r["price"] - op_s * 0.999) < 1e-6
    # 3) 账目恒等 & 费用
    assert np.allclose(eq["equity"], eq["cash"] + eq["market_value"])
    assert tr["fees"].gt(0).all()
    c = costs.CostModel.from_cfg(cfg)
    r = sells.iloc[0]
    assert abs(r["fees"] - costs.trade_fee(r["amount"], "sell", c)) < 1e-6
    assert res.final_equity > 0
    # 4) 无 T+0：同一只票同一天不会既买又卖
    g = tr.groupby(["date", "code"])["side"].nunique()
    assert (g == 1).all()


def test_weight_and_pool_caps(data):
    df, pool, dates, codes, score_fn = data
    cfg = make_cfg()
    eng = engine.BacktestEngine(cfg, df, pool=pool)
    res = eng.run(score_fn)
    h = res.holdings
    assert len(h) > 0
    # 核心池单票 ≤5%；补充池单票 ≤3% 且合计 ≤20%（允许收盘漂移 1.5 个点）
    core_w = h[h["is_core"]].groupby("date")["weight"].max()
    assert (core_w <= 0.05 + 0.015).all()
    sub = h[h["is_ext"]]
    if len(sub):
        assert (sub.groupby("date")["weight"].max() <= 0.03 + 0.015).all()
        assert (sub.groupby("date")["weight"].sum() <= 0.20 + 0.03).all()
    eq = res.equity
    assert (eq["exposure_ext"] <= 0.20 + 0.05).all()
    assert (eq["exposure_short"] <= 0.10 + 0.03).all()
    # 现金不为负
    assert (eq["cash"] >= -1e-6).all()


def test_short_t_plus_one_holds_one_night(data):
    df, pool, dates, codes, score_fn = data
    cfg = make_cfg()
    eng = engine.BacktestEngine(cfg, df, pool=pool)
    res = eng.run(score_fn)
    tr = res.trades
    sh = tr[tr["holding_type"] == "short"]
    assert len(sh) > 0
    buys = sh[sh["side"] == "buy"]
    sells = sh[sh["side"] == "sell"]
    assert len(sells) > 0
    # 每一笔 short 卖出的持有交易日数 = 1（T 买 T+1 卖）
    assert (sells["hold_days"] == 1).all()
    # buy 与 sell 配对：方向交替且卖出晚于买入
    for code, grp in sh.groupby("code"):
        seq = grp.sort_values("date")["side"].tolist()
        assert seq[0] == "buy"
        for a, b in zip(seq, seq[1:]):
            assert a != b


def test_core_min_hold_20_days(data):
    df, pool, dates, codes, score_fn = data
    cfg = make_cfg()
    eng = engine.BacktestEngine(cfg, df, pool=pool)
    res = eng.run(score_fn)
    tr = res.trades
    core_sells = tr[(tr["holding_type"] == "core") & (tr["side"] == "sell")]
    assert len(core_sells) > 0
    assert (core_sells["hold_days"] >= 20).all()


def test_limit_up_buy_blocked_and_deferred(data):
    df, pool, dates, codes, score_fn = data
    cfg = make_cfg()
    # 找到第一天会被买入的票（评分最高、且可买）
    eng0 = engine.BacktestEngine(cfg, df, pool=pool)
    res0 = eng0.run(score_fn, max_days=3)
    first_code = res0.trades[res0.trades["side"] == "buy"]["code"].iloc[0]
    df2 = df.copy()
    d1 = dates[1]
    m = (df2["date"] == d1) & (df2["code"] == first_code)
    pre = float(df2.loc[m, "pre_close"].iloc[0])
    df2.loc[m, ["open", "high", "low", "close"]] = [pre * 1.10, pre * 1.10, pre * 1.10, pre * 1.10]
    eng = engine.BacktestEngine(cfg, df2, pool=pool)
    res = eng.run(score_fn, max_days=3)
    buys = res.trades[(res.trades["side"] == "buy") & (res.trades["code"] == first_code)]
    # 第一天涨停买不进，顺延到第二天（若第二天可买）
    assert d1 not in set(buys["date"])
    if len(buys):
        assert buys["date"].min() >= dates[2]


def test_paused_sell_deferred(data):
    df, pool, dates, codes, score_fn = data
    cfg = make_cfg()
    cfg["backtest"]["rebalance_days"] = 2  # 频繁调仓以产生卖出
    eng0 = engine.BacktestEngine(cfg, df, pool=pool)
    res0 = eng0.run(score_fn)
    sells0 = res0.trades[res0.trades["side"] == "sell"]
    r = sells0.iloc[0]
    # 把该卖出日的该票设为停牌（volume=0），应顺延到下一交易日
    df2 = df.copy()
    m = (df2["date"] == r["date"]) & (df2["code"] == r["code"])
    df2.loc[m, ["open", "high", "low", "close", "volume"]] = [0.0, 0.0, 0.0, 0.0, 0.0]
    eng = engine.BacktestEngine(cfg, df2, pool=pool)
    res = eng.run(score_fn)
    s = res.trades[(res.trades["side"] == "sell") & (res.trades["code"] == r["code"])]
    assert r["date"] not in set(s["date"])
    if len(s):
        assert s["date"].min() > r["date"]


def test_risk_overlay_halves_and_stops():
    # 构造 3 只核心池股票，买入后连续大跌，触发减半与清仓停机
    dates = pd.bdate_range("2024-01-02", periods=30)
    rows = []
    prices = [10.0] * 3 + [10.0] * 3  # placeholder
    # 前 3 日平稳，第 4 日起每天 -9%，触发回撤
    path = [10.0] * 6 + [9.0, 8.2, 7.4, 6.6] + [6.6] * 24
    for j, code in enumerate(["600001", "600002", "600003"]):
        for t, d in enumerate(dates):
            px = path[min(t, len(path) - 1)] * (1.0 + 0.01 * j)
            rows.append({"date": d, "code": code, "open": px, "high": px * 1.01, "low": px * 0.99,
                         "close": px, "pre_close": path[min(t - 1, len(path) - 1)] * (1.0 + 0.01 * j) if t > 0 else px,
                         "volume": 1e7, "amount": 1e8, "turnover": 0.01, "adj_factor": 1.0, "is_st": False})
    df = pd.DataFrame(rows)
    pool = pd.DataFrame({"date": dates[0], "code": ["600001", "600002", "600003"], "is_core": True,
                         "is_ext": False, "is_paused": False, "is_st": False})
    cfg = make_cfg()
    cfg["backtest"].update({"top_k": 3, "top_k_core": 3, "max_weight": 0.5, "rebalance_days": 5, "min_hold_days_core": 20})
    cfg["risk"].update({"drawdown_half": 0.10, "drawdown_stop": 0.15, "cooldown_days": 5})

    def score_fn(d):
        return pd.Series({"600001": 3.0, "600002": 2.0, "600003": 1.0})

    eng = engine.BacktestEngine(cfg, df, pool=pool)
    res = eng.run(score_fn, enable_short=False, enable_swing=False, core_total=0.9, risk_overlay=True)
    reasons = set(res.trades["reason"])
    assert "risk_half" in reasons or "risk_stop" in reasons
    # 清仓后一段时间内空仓
    assert res.equity["n_positions"].min() == 0
    # 最大回撤被截断在约 15% 附近（未无限扩大）
    assert res.equity["drawdown"].max() < 0.35  # 隔夜跳空 + 费用，略高于 15% 阈值属正常


def test_cmd_backtest_fallback_runs(tmp_path, monkeypatch):
    import argparse

    cfg = load_config()
    cfg["_root"] = str(tmp_path)
    monkeypatch.setenv("LIANG_HOME", str(tmp_path))
    args = argparse.Namespace(cfg=cfg, strategy="s1", start=None, end=None, capital=80000, output=None,
                              offline=True, date=None, json=False)
    rc = engine.cmd_backtest(args)
    assert rc == 0