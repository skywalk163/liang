"""T-1257 向量化参数扫描框架测试（合成小面板、快速）。"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang.backtest import xcheck  # noqa: E402
from liang.data import sources  # noqa: E402
from liang.strategies import baselines as B  # noqa: E402


def _load_scan():
    spec = importlib.util.spec_from_file_location("liang_research_parameter_scan", ROOT / "research" / "parameter_scan.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PS = _load_scan()


def _daily(n_stocks=24, n_days=160, seed=8):
    return sources.make_synthetic_daily(n_stocks=n_stocks, n_days=n_days, seed=seed)


def _dates_of(daily):
    return sorted(pd.to_datetime(daily["date"]).dt.normalize().unique())


# ---------------------------------------------------------------------------
# 网格展开与输出形状
# ---------------------------------------------------------------------------
def test_expand_param_grid_cartesian_and_list_dict():
    combos = PS.expand_param_grid({"top_k": [3, 5], "rebalance_days": [5, 10], "cost_bps": 12})
    assert len(combos) == 4
    assert {(c["top_k"], c["rebalance_days"], c["cost_bps"]) for c in combos} == {
        (3, 5, 12), (3, 10, 12), (5, 5, 12), (5, 10, 12)}
    lst = PS.expand_param_grid([{"top_k": 3, "rebalance_days": 5}, {"top_k": 4, "rebalance_days": 5}])
    assert len(lst) == 2 and lst[1]["top_k"] == 4
    # 去重保序
    dup = PS.expand_param_grid([{"top_k": 3, "rebalance_days": 5}, {"rebalance_days": 5, "top_k": 3}])
    assert len(dup) == 1
    for bad in (None, {}, {"top_k": []}, [], [{}], ["x"], 3):
        with pytest.raises(ValueError):
            PS.expand_param_grid(bad)


def test_scan_output_rows_param_cols_and_determinism():
    d = _daily()
    dates = _dates_of(d)
    grid = {"top_k": [4, 6], "rebalance_days": [5, 10]}
    r1 = PS.scan_parameter_grid(d, grid, start=str(dates[0].date()), end=str(dates[-1].date()),
                                initial_cash=80000, cost_bps=12)
    r2 = PS.scan_parameter_grid(d, grid, start=str(dates[0].date()), end=str(dates[-1].date()),
                                initial_cash=80000, cost_bps=12)
    assert len(r1) == 4
    for col in ("top_k", "rebalance_days", "cost_bps", "total_return", "annual_return", "excess_annual",
                "max_drawdown", "sharpe", "avg_turnover", "n_trades", "days"):
        assert col in r1.columns, col
    pd.testing.assert_frame_equal(r1, r2)
    # 默认按 excess_annual 降序
    vals = r1["excess_annual"].to_numpy(dtype=float)
    assert np.all(np.isfinite(vals))
    assert np.all(np.diff(vals) <= 1e-12)
    # 参数列正确
    assert set(zip(r1["top_k"], r1["rebalance_days"])) == {(4, 5), (4, 10), (6, 5), (6, 10)}
    assert (r1["days"] == len(dates)).all()
    # 指标有限
    for col in ("total_return", "annual_return", "max_drawdown", "sharpe", "benchmark_return", "excess_annual"):
        assert np.isfinite(r1[col]).all(), col
    assert (r1["max_drawdown"] >= 0).all() and (r1["max_drawdown"] <= 1).all()


def test_scan_sort_by_and_ascending_and_extra_param_passthrough():
    d = _daily(n_days=120)
    r = PS.scan_parameter_grid(d, [{"top_k": 5, "rebalance_days": 5, "tag": "a"},
                                   {"top_k": 5, "rebalance_days": 10, "tag": "b"}],
                               sort_by="sharpe", ascending=True, cost_bps=10)
    assert list(r["tag"]) == ["a", "b"] or list(r["tag"]) == ["b", "a"]
    sh = r["sharpe"].to_numpy(dtype=float)
    assert np.all(np.diff(sh) >= -1e-12)
    assert "tag" in r.columns
    with pytest.raises(ValueError):
        PS.scan_parameter_grid(d, {"top_k": [5]}, sort_by="not_a_metric")


# ---------------------------------------------------------------------------
# 与 xcheck / 事件引擎量级一致
# ---------------------------------------------------------------------------
def test_vectorized_scan_matches_xcheck_vectorized_close():
    d = _daily(n_stocks=24, n_days=160, seed=8)
    dates = _dates_of(d)
    score_fn = B.make_score_fn(d, list(B.S1_FACTORS))
    res = PS.scan_parameter_grid(d, {"top_k": [6], "rebalance_days": [5]}, score_fn=score_fn,
                                 start=str(dates[0].date()), end=str(dates[-1].date()),
                                 initial_cash=80000, cost_bps=12)
    eq = xcheck.vectorized_topk_equity(d, score_fn, dates, top_k=6, rebalance=5,
                                       cost_rate=0.0012, initial=80000.0)
    x_ret = float(eq.iloc[-1] / 80000.0 - 1.0)
    assert abs(float(res["total_return"].iloc[0]) - x_ret) < 1e-6
    # 事件引擎对拍（整手/最低佣金等差异，量级一致即可）
    xr = xcheck.run_xcheck({"backtest": {"top_k": 6, "rebalance_days": 5, "initial_cash": 80000}},
                           d, score_fn, top_k=6, rebalance=5)
    assert xr["days"] > 20
    assert abs(float(res["total_return"].iloc[0]) - xr["engine_return"]) < 0.20
    assert xr["passed"] is True, xr


def test_scan_score_factory_and_factor_weights_param():
    d = _daily(n_stocks=18, n_days=120, seed=3)
    seen = []

    def factory(params):
        seen.append(dict(params))
        names = list(B.S1_FACTORS)
        return B.make_score_fn(d, names, weights={nm: params.get("w", 1.0) for nm in names})

    r = PS.scan_parameter_grid(d, [{"top_k": 4, "rebalance_days": 5, "w": 1.0},
                                   {"top_k": 4, "rebalance_days": 5, "w": 2.0}], score_factory=factory)
    assert len(r) == 2 and len(seen) == 2
    r2 = PS.scan_parameter_grid(d, [{"top_k": 4, "rebalance_days": 5,
                                     "factor_weights": {"rev_20": 1.0, "vol_20": 0.5}}])
    assert len(r2) == 1 and np.isfinite(float(r2["total_return"].iloc[0]))


# ---------------------------------------------------------------------------
# 无未来函数
# ---------------------------------------------------------------------------
def test_no_lookahead_future_truncation_and_perturbation():
    d = _daily(n_stocks=20, n_days=140, seed=5)
    dates = _dates_of(d)
    cut = dates[95]
    grid = {"top_k": [5, 8], "rebalance_days": [5]}
    full_cut = PS.scan_parameter_grid(d, grid, start=str(dates[0].date()), end=str(cut.date()),
                                      cost_bps=12)
    # 1) 截断未来数据，结果应一致
    trunc = PS.scan_parameter_grid(d[d["date"] <= cut], grid, start=str(dates[0].date()),
                                   end=str(cut.date()), cost_bps=12)
    pd.testing.assert_frame_equal(full_cut, trunc)
    # 2) 扰动未来价格/成交量，过去评估结果不变
    pert = d.copy()
    fut = pert["date"] > cut
    for col in ("open", "high", "low", "close", "pre_close"):
        pert.loc[fut, col] = pert.loc[fut, col] * 3.7 + 11.0
    pert.loc[fut, "volume"] = pert.loc[fut, "volume"] * 0.01
    pert.loc[fut, "amount"] = pert.loc[fut, "amount"] * 5.0
    full_cut_p = PS.scan_parameter_grid(pert, grid, start=str(dates[0].date()), end=str(cut.date()),
                                        cost_bps=12)
    pd.testing.assert_frame_equal(full_cut, full_cut_p)


def test_scan_uses_t_plus_1_open_not_signal_close():
    """T 日信号 → T+1 开盘成交：把信号日次日开盘价抬升应改变收益，把信号日收盘价改为未来不应泄漏。"""
    d = _daily(n_stocks=16, n_days=80, seed=11)
    dates = _dates_of(d)
    base = PS.scan_parameter_grid(d, {"top_k": [5], "rebalance_days": [5]}, cost_bps=12)
    # 抬高所有开盘价：成交价变化 → 收益必然变化（不是按当日收盘买）
    up = d.copy()
    up["open"] = up["open"] * 1.5
    r_up = PS.scan_parameter_grid(up, {"top_k": [5], "rebalance_days": [5]}, cost_bps=12)
    assert not np.isclose(float(base["total_return"].iloc[0]), float(r_up["total_return"].iloc[0]))
    # 仅把最后一天收盘价大幅抬高：最后一天净值会受影响（持仓按收盘估值），但成交仍按 T+1 开盘
    last = dates[-1]
    tail = d.copy()
    m = tail["date"] == last
    tail.loc[m, "close"] = tail.loc[m, "close"] * 1.2
    r_tail = PS.scan_parameter_grid(tail, {"top_k": [5], "rebalance_days": [5]}, cost_bps=12)
    assert r_tail["days"].iloc[0] == base["days"].iloc[0]


# ---------------------------------------------------------------------------
# 参数/样本保护
# ---------------------------------------------------------------------------
def test_invalid_params_and_sample_guards():
    d = _daily(n_stocks=10, n_days=40, seed=2)
    for bad in ({"top_k": [0]}, {"rebalance_days": [0]}, {"top_k": ["x"]}, {"cost_bps": [-1]}):
        with pytest.raises(ValueError):
            PS.scan_parameter_grid(d, bad)
    with pytest.raises(ValueError):
        PS.scan_parameter_grid(d, {})
    with pytest.raises(ValueError):
        PS.scan_parameter_grid(pd.DataFrame(), {"top_k": [3]})
    with pytest.raises(ValueError):
        PS.scan_parameter_grid(d, {"top_k": [3]}, min_days=10000)
    with pytest.raises(ValueError):
        PS.scan_parameter_grid(d, {"top_k": [3]}, start="2030-01-01")
    with pytest.raises(ValueError):
        PS.scan_parameter_grid(d, {"top_k": [3], "rebalance_days": [5]}, warmup_days=100)
    # 大网格保护：报错 / 截断
    grid = {"top_k": [3, 4, 5], "rebalance_days": [3, 5, 7]}
    with pytest.raises(ValueError):
        PS.scan_parameter_grid(d, grid, max_combos=2)
    trunc = PS.scan_parameter_grid(d, grid, max_combos=2, on_exceed="truncate")
    assert len(trunc) == 2


def test_warmup_delays_trading():
    d = _daily(n_stocks=16, n_days=100, seed=4)
    dates = _dates_of(d)
    codes = sorted(d["code"].unique())
    # 常数打分面板：每个调仓期都有可买标的，便于断言 warmup 只减少交易次数
    panel = pd.DataFrame(1.0, index=pd.DatetimeIndex(dates), columns=codes)
    r0 = PS.scan_parameter_grid(d, {"top_k": [5], "rebalance_days": [5]}, score_panel=panel, warmup_days=0)
    r20 = PS.scan_parameter_grid(d, {"top_k": [5], "rebalance_days": [5]}, score_panel=panel, warmup_days=20)
    assert r0["n_rebalances"].iloc[0] > r20["n_rebalances"].iloc[0] >= 1
    # warmup 期间不交易：n_trades 明显更少
    assert r20["n_trades"].iloc[0] < r0["n_trades"].iloc[0]
    assert r20["n_trades"].iloc[0] == 5 * r20["n_rebalances"].iloc[0]


# ---------------------------------------------------------------------------
# 报告落盘
# ---------------------------------------------------------------------------
def test_write_scan_report_files_and_json(tmp_path):
    d = _daily(n_stocks=14, n_days=70, seed=13)
    res = PS.scan_parameter_grid(d, {"top_k": [4, 6], "rebalance_days": [5]}, cost_bps=12)
    paths = PS.write_scan_report(res, out_dir=tmp_path, tag="20261224",
                                 meta={"data_start": "2024-01-02", "data_end": "2024-04-30",
                                       "sort_by": "excess_annual"})
    for k in ("csv", "md", "json"):
        p = Path(paths[k])
        assert p.exists() and p.name.startswith("scan_20261224."), k
    back = pd.read_csv(paths["csv"])
    assert len(back) == len(res)
    assert "excess_annual" in back.columns
    js = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
    assert js["n_rows"] == len(res) and js["tag"] == "20261224" and js["top"]
    md = Path(paths["md"]).read_text(encoding="utf-8")
    assert "向量化参数扫描报告" in md and "excess_annual" in md
    # 空结果也能安全写报告
    empty = pd.DataFrame(columns=["top_k"] + PS.METRIC_COLS)
    paths_e = PS.write_scan_report(empty, out_dir=tmp_path, tag="empty")
    assert Path(paths_e["md"]).exists() and json.loads(Path(paths_e["json"]).read_text(encoding="utf-8"))["n_rows"] == 0