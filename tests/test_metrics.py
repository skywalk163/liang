import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from liang.backtest import engine, metrics, report  # noqa: E402
from liang.config import load_config  # noqa: E402
from liang.data import sources  # noqa: E402


def test_basic_metrics_known_series():
    eq = pd.Series([100.0, 120.0, 90.0, 110.0, 130.0])
    assert abs(metrics.total_return(eq) - 0.30) < 1e-12
    assert abs(metrics.max_drawdown(eq) - 0.25) < 1e-12          # 120 -> 90 = -25%
    ann = metrics.annual_return(eq)
    assert abs(ann - (1.30 ** (252 / 4) - 1)) < 1e-9
    ret = metrics.daily_returns(eq)
    assert len(ret) == 4
    assert metrics.sharpe(ret) > 0
    assert metrics.volatility(ret) > 0
    assert metrics.calmar(ann, 0.25) == pytest.approx(ann / 0.25)


def test_monthly_returns():
    idx = pd.to_datetime(["2024-01-02", "2024-01-31", "2024-02-29", "2024-03-29"])
    eq = pd.Series([100, 110, 121, 108.9], index=idx)
    m = metrics.monthly_returns(eq)
    assert len(m) == 3
    assert m.iloc[0] == pytest.approx(0.10)
    assert m.iloc[1] == pytest.approx(0.10)
    assert m.iloc[2] == pytest.approx(-0.10)


def test_yearly_returns_and_report_section():
    idx = pd.to_datetime(["2023-12-29", "2024-06-28", "2024-09-30", "2024-12-31", "2025-06-30", "2025-09-30", "2025-12-31"])
    eq = pd.DataFrame({"date": idx, "equity": [100.0, 110.0, 130.0, 120.0, 118.0, 140.0, 132.0],
                       "benchmark_nav": [1.0, 1.05, 1.08, 1.10, 1.05, 1.15, 1.20]})
    yr = metrics.yearly_returns(eq, initial_cash=100.0)
    assert list(yr["year"]) == [2023, 2024, 2025]
    assert yr.loc[yr["year"] == 2023, "strategy_return"].iloc[0] == pytest.approx(0.0)
    assert yr.loc[yr["year"] == 2024, "strategy_return"].iloc[0] == pytest.approx(0.20)
    assert yr.loc[yr["year"] == 2025, "strategy_return"].iloc[0] == pytest.approx(0.10)
    assert yr.loc[yr["year"] == 2024, "benchmark_return"].iloc[0] == pytest.approx(0.10)
    assert yr.loc[yr["year"] == 2025, "excess"].iloc[0] == pytest.approx(0.10 - (1.20 / 1.10 - 1.0))
    assert yr.loc[yr["year"] == 2024, "max_drawdown"].iloc[0] == pytest.approx(1.0 - 120.0 / 130.0)
    assert yr.loc[yr["year"] == 2025, "max_drawdown"].iloc[0] == pytest.approx(1.0 - 132.0 / 140.0)
    assert metrics.yearly_returns(pd.DataFrame(columns=["date", "equity"])).empty


def test_ic_and_ranking():
    f = pd.Series([5, 4, 3, 2, 1], index=list("abcde"), dtype=float)
    r = pd.Series([0.05, 0.04, 0.03, 0.02, 0.01], index=list("abcde"))
    ic, ric = metrics.ic_series(f, r)
    assert ic == pytest.approx(1.0) and ric == pytest.approx(1.0)
    ic2, ric2 = metrics.ic_series(f, -r)
    assert ic2 == pytest.approx(-1.0) and ric2 == pytest.approx(-1.0)
    ic_s = pd.Series([0.05, 0.03, -0.01, 0.04, 0.02])
    s = metrics.ic_summary(ic_s, ic_s)
    assert s["periods"] == 5 and s["ic_mean"] == pytest.approx(0.026)
    assert s["icir"] > 0 and s["positive_rate"] == pytest.approx(0.8)
    assert s["rank_ic_mean"] == pytest.approx(0.026)


def test_holding_period_and_by_type():
    trades = pd.DataFrame({
        "holding_type": ["short", "short", "swing", "swing", "core", "core"],
        "side": ["buy", "sell", "buy", "sell", "buy", "sell"],
        "hold_days": [0, 1, 0, 5, 0, 25],
        "amount": [1000] * 6, "fees": [5] * 6, "pnl": [np.nan, 20, np.nan, -10, np.nan, 50],
    })
    hp = metrics.holding_period_distribution(trades)
    assert hp["count"] == 3
    assert hp["bins"]["1日"] == 1 and hp["bins"]["2-5日"] == 1 and hp["bins"][">20日"] == 1
    assert hp["by_type"]["short"]["mean"] == 1.0
    by = metrics.by_holding_type(trades)
    assert by["short"]["realized_pnl"] == 20 and by["swing"]["win_rate"] == 0.0 and by["core"]["win_rate"] == 1.0
    assert metrics.win_rate(trades) == pytest.approx(2 / 3)


def test_capacity():
    c = metrics.capacity_estimate(1e8, position_cap=0.05, names=20)
    assert c["per_name"] == pytest.approx(5e6)
    assert c["capacity"] == pytest.approx(1e8)


@pytest.fixture()
def small_result():
    df = sources.make_synthetic_daily(n_stocks=16, n_days=40, seed=31)
    dates = sorted(df["date"].unique())
    codes = sorted(df["code"].unique())
    pool = pd.DataFrame({"date": dates[0], "code": codes, "is_core": [i < 10 for i in range(16)],
                         "is_ext": [i >= 10 for i in range(16)], "is_paused": False, "is_st": False})
    cfg = load_config()
    cfg["backtest"].update({"top_k": 6, "top_k_core": 4, "rebalance_days": 5, "min_hold_days_core": 10,
                            "max_weight": 0.08, "initial_cash": 80000})
    smap = {c: float(i) for i, c in enumerate(codes)}

    def score_fn(d):
        k = dates.index(pd.Timestamp(d))
        sign = -1.0 if k >= 12 else 1.0
        return pd.Series({c: sign * smap[c] for c in codes})

    eng = engine.BacktestEngine(cfg, df, pool=pool)
    return cfg, eng.run(score_fn)


def test_summary_metrics_and_report(small_result, tmp_path):
    cfg, res = small_result
    cfg["_root"] = str(tmp_path)
    m = metrics.summary_metrics(res)
    for key in ("total_return", "annual_return", "max_drawdown", "sharpe", "holding_period", "by_holding_type", "by_pool"):
        assert key in m
    assert m["days"] == len(res.equity) and m["trades"] == len(res.trades)
    assert "short" in m["by_holding_type"]
    out = report.build_report(res, title="测试报告", strategy="s1", out_path=tmp_path / "r.html",
                              extras={"IC": [("20日动量 IC 均值", "0.031")]})
    html = Path(out).read_text(encoding="utf-8")
    assert "<svg" in html and "权益曲线" in html and "中证800" in html
    assert "持有期分布" in html and "short" in html and "核心池 vs 补充池" in html
    assert "纯虚拟资金" in html and "20日动量 IC 均值" in html
    assert "月度收益" in html
    assert "分年度" in html and "分年度表现" in html


def test_report_default_path_uses_outputs(small_result, tmp_path):
    cfg, res = small_result
    cfg["_root"] = str(tmp_path)
    p = report.build_report_from_backtest(res, strategy="s2")
    assert p.exists() and p.name.startswith("backtest_s2_") and p.suffix == ".html"
    assert "outputs" in p.parts and "reports" in p.parts
