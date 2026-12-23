"""T-1221 阈值触发/事件驱动回测测试。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang.backtest import engine  # noqa: E402
from liang.config import load_config  # noqa: E402
from liang.data import sources  # noqa: E402
from liang.strategies.threshold import make_threshold_trigger_fn  # noqa: E402


def _setup():
    df = sources.make_synthetic_daily(n_stocks=24, n_days=260, seed=8)
    dates = sorted(pd.to_datetime(df["date"]).dt.normalize().unique())
    codes = sorted(df["code"].astype(str).str.zfill(6).unique())
    pool = pd.DataFrame({"date": dates[0], "code": codes, "is_core": True, "is_ext": False,
                         "is_paused": False, "is_st": False})
    close = df.assign(date=pd.to_datetime(df["date"]).dt.normalize()).pivot_table(
        index="date", columns="code", values="close").sort_index()
    ret5 = close / close.shift(5) - 1.0
    z = ret5.sub(ret5.mean(axis=1), axis=0).div(ret5.std(axis=1).replace(0, np.nan), axis=0)

    def score_fn(d):
        ts = pd.Timestamp(d).normalize()
        if ts not in z.index:
            return pd.Series(dtype=float)
        s = z.loc[ts].dropna()
        s.index = s.index.astype(str).str.zfill(6)
        return s

    cfg = load_config()
    cfg["backtest"].update({"top_k": 8, "top_k_core": 4, "rebalance_days": 5, "min_hold_days_core": 10,
                            "max_weight": 0.08, "initial_cash": 200000})
    cfg["signal_engine"] = {
        "mode": "threshold_event",
        "filter": {"enter": 0.25, "exit": -0.2, "persistence_days": 1, "cooldown_days": 0},
        "max_new_per_day": 3,
    }
    return df, dates, codes, pool, cfg, score_fn


def test_threshold_mode_higher_frequency_and_cap():
    df, dates, codes, pool, cfg, score_fn = _setup()
    trig = make_threshold_trigger_fn(cfg, df, score_fn)
    # 直接检查触发器：每日 buy 不超过 max_new_per_day
    for d in dates:
        ev = trig(d)
        assert list(ev.columns) == ["code", "side", "score"]
        assert len(ev[ev["side"] == "buy"]) <= 3
    # 5 日调仓基准（关闭 threshold_event 自动模式）
    import copy
    cfg_rb = copy.deepcopy(cfg)
    cfg_rb["signal_engine"]["mode"] = "rebalance"
    res_rb = engine.BacktestEngine(cfg_rb, df, pool=pool).run(
        score_fn, enable_core=False, enable_short=False, risk_overlay=False, swing_total=0.8)
    # 事件驱动（显式 trigger_fn）
    trig2 = make_threshold_trigger_fn(cfg, df, score_fn)
    res_th = engine.BacktestEngine(cfg, df, pool=pool).run(
        score_fn, trigger_fn=trig2, enable_core=False, enable_short=False, risk_overlay=False, swing_total=0.8)
    assert len(res_th.trades) > 0
    assert len(res_th.trades) > len(res_rb.trades) * 1.2
    # 阈值买/卖方向有效，且有 threshold_exit 卖出理由
    assert (res_th.trades["side"] == "buy").any()
    assert (res_th.trades["reason"] == "threshold_exit").any()
    # 权重/仓位约束：单票权重不超过 max_weight（允许收盘漂移）
    h = res_th.holdings
    if len(h):
        assert h.groupby("date")["weight"].max().max() <= 0.08 + 0.02
    # 无 T+0
    g = res_th.trades.groupby(["date", "code"])["side"].nunique()
    assert (g == 1).all()
    # cfg mode 自动启用（无需显式 trigger_fn）结果一致
    res_auto = engine.BacktestEngine(cfg, df, pool=pool).run(
        score_fn, enable_core=False, enable_short=False, risk_overlay=False, swing_total=0.8)
    assert len(res_auto.trades) == len(res_th.trades)


def test_max_new_per_day_and_min_score():
    df = sources.make_synthetic_daily(n_stocks=24, n_days=30, seed=8)
    dates = sorted(pd.to_datetime(df["date"]).dt.normalize().unique())
    codes = sorted(df["code"].astype(str).str.zfill(6).unique())

    def jump_score(d):
        ts = pd.Timestamp(d).normalize()
        val = -1.0 if ts < dates[10] else 0.8
        return pd.Series({c: val for c in codes})

    cfg = load_config()
    cfg["signal_engine"] = {
        "filter": {"enter": 0.5, "exit": 0.2, "persistence_days": 1, "cooldown_days": 0},
        "threshold": {"min_score": 0.5},
        "max_new_per_day": 2,
    }
    trig = make_threshold_trigger_fn(cfg, df, jump_score)
    assert len(trig(dates[9])) == 0
    ev = trig(dates[10])
    buys = ev[ev["side"] == "buy"]
    assert len(buys) == 2
    assert buys["score"].tolist() == [0.8, 0.8]
    # min_score 更高时买入被过滤
    cfg["signal_engine"]["threshold"]["min_score"] = 1.0
    trig2 = make_threshold_trigger_fn(cfg, df, jump_score)
    ev2 = trig2(dates[10])
    assert len(ev2[ev2["side"] == "buy"]) == 0


def test_last_day_signal_not_traded_and_no_lookahead():
    # 最后一日才上穿阈值：只能在下一交易日成交，但数据已结束 -> 无成交
    df = sources.make_synthetic_daily(n_stocks=12, n_days=40, seed=3)
    dates = sorted(pd.to_datetime(df["date"]).dt.normalize().unique())
    codes = sorted(df["code"].astype(str).str.zfill(6).unique())

    def late_score(d):
        ts = pd.Timestamp(d).normalize()
        val = -1.0 if ts < dates[-1] else 1.5
        return pd.Series({c: val for c in codes})

    cfg = load_config()
    cfg["signal_engine"] = {"filter": {"enter": 0.5, "exit": 0.2, "persistence_days": 1, "cooldown_days": 0},
                            "max_new_per_day": 5}
    pool = pd.DataFrame({"date": dates[0], "code": codes, "is_core": True, "is_ext": False,
                         "is_paused": False, "is_st": False})
    trig = make_threshold_trigger_fn(cfg, df, late_score)
    ev = trig(dates[-1])
    assert len(ev[ev["side"] == "buy"]) > 0
    res = engine.BacktestEngine(cfg, df, pool=pool).run(
        late_score, trigger_fn=trig, enable_core=False, enable_short=False, risk_overlay=False)
    assert len(res.trades) == 0

    # 截断数据：未来价格扰动不改变历史成交
    df_full, dates2, codes2, pool2, cfg2, score_fn = _setup()
    cut = dates2[180]
    df_future = df_full.copy()
    mask = pd.to_datetime(df_future["date"]) > cut
    for col in ("open", "high", "low", "close", "pre_close"):
        df_future.loc[mask, col] *= 2.5
    df_future.loc[mask, "amount"] *= 2.5
    # score_fn 都基于原始（未扰动）价格，隔离执行层对未来的依赖
    cfg2 = {**cfg2, "signal_engine": {**cfg2["signal_engine"], "max_new_per_day": 3}}
    t_a = make_threshold_trigger_fn(cfg2, df_full, score_fn)
    res_a = engine.BacktestEngine(cfg2, df_full, pool=pool2).run(
        score_fn, trigger_fn=t_a, enable_core=False, enable_short=False, risk_overlay=False)
    t_b = make_threshold_trigger_fn(cfg2, df_future, score_fn)
    res_b = engine.BacktestEngine(cfg2, df_future, pool=pool2).run(
        score_fn, trigger_fn=t_b, enable_core=False, enable_short=False, risk_overlay=False)
    a = res_a.trades[res_a.trades["date"] <= cut].reset_index(drop=True)
    b = res_b.trades[res_b.trades["date"] <= cut].reset_index(drop=True)
    assert len(a) > 0 and len(a) == len(b)
    assert a["code"].tolist() == b["code"].tolist()
    assert a["side"].tolist() == b["side"].tolist()
    assert np.allclose(a["price"], b["price"])
    assert np.allclose(a["shares"], b["shares"])
