"""无未来函数测试：未来数据扰动不得影响历史信号/成交；T 日信号只能在 T+1 成交。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from liang.backtest import engine  # noqa: E402
from liang.config import load_config  # noqa: E402
from liang.data import auxdata, sources, store  # noqa: E402


def _setup(n=18, days=36, seed=5):
    df = sources.make_synthetic_daily(n_stocks=n, n_days=days, seed=seed)
    dates = sorted(df["date"].unique())
    codes = sorted(df["code"].unique())
    pool = pd.DataFrame({"date": dates[0], "code": codes, "is_core": True, "is_ext": False,
                         "is_paused": False, "is_st": False})
    cfg = load_config()
    cfg["backtest"].update({"top_k": 6, "top_k_core": 4, "rebalance_days": 5, "min_hold_days_core": 10,
                            "max_weight": 0.1, "initial_cash": 80000})
    return df, dates, codes, pool, cfg


def _momentum_score(daily: pd.DataFrame, lookback: int = 5):
    """只使用截至 d 的收盘价计算动量得分（严格因果）。"""
    close = daily.pivot_table(index="date", columns="code", values="close").sort_index()

    def score_fn(d):
        d = pd.Timestamp(d)
        idx = close.index.get_loc(d)
        if idx < lookback:
            return pd.Series(dtype=float)
        return close.iloc[idx] / close.iloc[idx - lookback] - 1.0

    return score_fn


def test_first_trade_is_next_day_and_uses_signal_day_data_only():
    df, dates, codes, pool, cfg = _setup()
    score_fn = _momentum_score(df)
    res = engine.BacktestEngine(cfg, df, pool=pool).run(score_fn, max_days=12, enable_short=False)
    tr = res.trades
    assert len(tr) > 0
    # 第一个可计算信号的日期是 dates[5]，只能在 dates[6] 成交
    assert tr["date"].min() == dates[6]
    assert tr["date"].min() > dates[5]


def test_future_price_perturbation_does_not_change_history():
    df, dates, codes, pool, cfg = _setup()
    cut = dates[15]
    df_future = df.copy()
    mask = df_future["date"] > cut
    for col in ("open", "high", "low", "close", "pre_close"):
        df_future.loc[mask, col] = df_future.loc[mask, col] * 3.7
    df_future.loc[mask, "amount"] = df_future.loc[mask, "amount"] * 3.7
    res_a = engine.BacktestEngine(cfg, df, pool=pool).run(_momentum_score(df), enable_short=False)
    res_b = engine.BacktestEngine(cfg, df_future, pool=pool).run(_momentum_score(df_future), enable_short=False)
    ta = res_a.trades[res_a.trades["date"] <= cut].reset_index(drop=True)
    tb = res_b.trades[res_b.trades["date"] <= cut].reset_index(drop=True)
    assert len(ta) == len(tb) and len(ta) > 0
    assert ta["code"].tolist() == tb["code"].tolist()
    assert ta["side"].tolist() == tb["side"].tolist()
    assert np.allclose(ta["price"], tb["price"])
    assert np.allclose(ta["shares"], tb["shares"])
    ea = res_a.equity[res_a.equity["date"] <= cut]["equity"].to_numpy()
    eb = res_b.equity[res_b.equity["date"] <= cut]["equity"].to_numpy()
    assert np.allclose(ea, eb)


def test_factor_uses_only_past_window():
    df = sources.make_synthetic_daily(n_stocks=6, n_days=30, seed=8)
    close = df.pivot_table(index="date", columns="code", values="close").sort_index()
    d = close.index[20]
    mom_before = close.loc[d] / close.iloc[15] - 1.0
    # 篡改 d 之后的数据，重新计算同一日因子不应变化
    df2 = df.copy()
    df2.loc[df2["date"] > d, ["open", "high", "low", "close"]] *= 5.0
    close2 = df2.pivot_table(index="date", columns="code", values="close").sort_index()
    mom_after = close2.loc[d] / close2.iloc[15] - 1.0
    assert np.allclose(mom_before.to_numpy(), mom_after.to_numpy())


def test_constituents_asof_ignores_future_snapshot(tmp_path):
    cfg = load_config()
    cfg["_root"] = str(tmp_path)
    store.write_daily(sources.make_synthetic_daily(n_stocks=10, n_days=20, seed=2), cfg)
    cons = auxdata.sync_constituents(cfg, offline=True, force=True)
    future = cons.copy()
    future["date"] = pd.Timestamp(store.latest_date(cfg)) + pd.Timedelta(days=10)
    future["code"] = "999999"
    store.write_aux(cfg, "index_constituents", pd.concat([cons, future], ignore_index=True))
    got = auxdata.constituents_asof(cfg, store.latest_date(cfg))
    assert "999999" not in got


def test_entry_price_uses_next_open_not_signal_close():
    df, dates, codes, pool, cfg = _setup()
    res = engine.BacktestEngine(cfg, df, pool=pool).run(_momentum_score(df), max_days=12, enable_short=False)
    r = res.trades[res.trades["side"] == "buy"].iloc[0]
    d = pd.Timestamp(r["date"])
    prev = dates[dates.index(d) - 1]
    row = df[(df["date"] == d) & (df["code"] == r["code"])].iloc[0]
    prev_row = df[(df["date"] == prev) & (df["code"] == r["code"])].iloc[0]
    assert abs(r["price"] - float(row["open"]) * 1.001) < 1e-6
    assert abs(r["price"] - float(prev_row["close"])) > 1e-9  # 不是按信号日收盘成交