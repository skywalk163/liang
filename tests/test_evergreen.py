"""T-20 常青型策略库 v1（基本面 PIT 对齐 + 长期组合 + 季度检视 + 分账）单元测试。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang.config import load_config  # noqa: E402
from liang.data import fundamental as F  # noqa: E402
from liang.data import sources  # noqa: E402
from liang.strategies import evergreen as EG  # noqa: E402
from liang.strategies import registry as RG  # noqa: E402


def _cfg(tmp: Path) -> dict:
    cfg = load_config()
    cfg["_root"] = str(tmp)
    cfg["backtest"].update({"top_k": 8, "top_k_core": 8, "max_weight": 0.25, "rebalance_days": 60,
                            "initial_cash": 80000})
    cfg["backtest"]["short"]["enabled"] = False
    return cfg


def _daily(n=280, seed=5):
    return sources.make_synthetic_daily(n_stocks=20, n_days=n, seed=seed)


def _custom_fund():
    return pd.DataFrame([
        {"code": "000001", "ann_date": "2023-04-28", "report_date": "2023-03-31", "pe": 10.0, "pb": 1.0, "ps": 1.0,
         "dividend_yield": 0.04, "roe": 0.12, "roa": 0.06, "gross_margin": 0.3, "debt_ratio": 0.4, "ocf": 0.1,
         "rev_yoy": 0.1, "profit_yoy": 0.1},
        {"code": "000001", "ann_date": "2023-08-25", "report_date": "2023-06-30", "pe": 40.0, "pb": 2.5, "ps": 2.0,
         "dividend_yield": 0.005, "roe": -0.05, "roa": -0.02, "gross_margin": 0.2, "debt_ratio": 0.6, "ocf": -0.05,
         "rev_yoy": -0.2, "profit_yoy": -0.8},
    ], columns=F.FUND_COLS)


def test_point_in_time_alignment_by_announcement_date(tmp_path):
    fund = _custom_fund()
    snap_mid = F.point_in_time_snapshot(fund, "2023-07-15")
    # 6/30 报告期已结束但 8/25 才公告 → 7/15 只能用 4/28 公告的那期（pe=10）
    assert float(snap_mid.loc["000001", "pe"]) == pytest.approx(10.0)
    assert snap_mid.loc["000001", "ann_date"] == "2023-04-28"
    snap_after = F.point_in_time_snapshot(fund, "2023-09-01")
    assert float(snap_after.loc["000001", "pe"]) == pytest.approx(40.0)
    assert snap_after.loc["000001", "ann_date"] == "2023-08-25"
    snap_before = F.point_in_time_snapshot(fund, "2023-04-01")
    assert np.isnan(float(snap_before.loc["000001", "pe"]))  # 尚无公告 → NaN，不臆造
    # 截断数据集验证：把 ann_date > d 的行删掉后，d 日的快照完全一致（无未来函数）
    d = "2023-07-15"
    trunc = fund[pd.to_datetime(fund["ann_date"]) <= pd.Timestamp(d)]
    pd.testing.assert_frame_equal(F.point_in_time_snapshot(fund, d), F.point_in_time_snapshot(trunc, d))
    # 存储往返
    cfg = _cfg(tmp_path)
    F.write_fundamental(fund, cfg)
    back = F.read_fundamental(cfg)
    assert len(back) == 2 and list(back["code"]) == ["000001", "000001"]


def test_synthetic_fundamental_and_loader(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily(n=120)
    fund = F.load_or_make_fundamental(cfg, daily)
    assert len(fund) > 0 and set(F.FUND_COLS).issubset(fund.columns)
    # 公告日严格晚于报告期
    assert (pd.to_datetime(fund["ann_date"]) > pd.to_datetime(fund["report_date"])).all()
    # 落盘后可读
    assert len(F.read_fundamental(cfg)) == len(fund)


def test_evergreen_score_causal_and_snapshot(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily(n=280, seed=3)
    codes = sorted(daily["code"].astype(str).str.zfill(6).unique())
    dates = pd.to_datetime(daily["date"]).dt.normalize()
    fund = F.make_synthetic_fundamental(codes, start=(dates.min() - pd.Timedelta(days=400)).strftime("%Y-%m-%d"),
                                        end=dates.max().strftime("%Y-%m-%d"))
    ts = sorted(dates.unique())[200]
    fn = EG.make_evergreen_score_fn(cfg, daily, fund)
    s1 = fn(ts)
    assert len(s1) == len(codes) and s1.notna().all()
    # 改未来日线 + 删未来公告 → 当日打分不变
    d2 = daily.copy()
    d2["date"] = pd.to_datetime(d2["date"]).dt.normalize()
    fut = d2["date"] > ts
    d2.loc[fut, ["open", "high", "low", "close"]] *= 5.0
    f2 = fund[pd.to_datetime(fund["ann_date"]).dt.normalize() <= ts]
    s2 = EG.make_evergreen_score_fn(cfg, d2, f2)(ts)
    pd.testing.assert_series_equal(s1.sort_index(), s2.sort_index())
    # 基本面恶化惩罚：ROE 为负 / 净利大幅下滑 → 分数更低
    snap = pd.DataFrame({
        "pe": [10.0, 10.0, 10.0], "pb": [1.0, 1.0, 1.0], "dividend_yield": [0.03, 0.03, 0.03],
        "roe": [0.12, 0.12, -0.05], "profit_yoy": [0.1, 0.1, -0.8], "debt_ratio": [0.4, 0.4, 0.4],
    }, index=["000001", "000002", "000003"])
    sc = EG.score_from_snapshot(snap)
    assert sc["000003"] < sc["000002"] - 1.0


def test_run_evergreen_backtest_and_register(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily(n=280, seed=5)
    codes = sorted(daily["code"].astype(str).str.zfill(6).unique())
    dates = pd.to_datetime(daily["date"]).dt.normalize()
    fund = F.make_synthetic_fundamental(codes, start=(dates.min() - pd.Timedelta(days=400)).strftime("%Y-%m-%d"),
                                        end=dates.max().strftime("%Y-%m-%d"))
    out = EG.run_evergreen(cfg, daily, fund=fund, start=str(sorted(dates.unique())[150].date()),
                           end=str(sorted(dates.unique())[-1].date()), top_k=8, rebalance_days=60)
    sm = out["summary"]
    for k in ("annual_return", "excess_annual", "max_drawdown", "turnover", "annual_turnover", "trades"):
        assert k in sm and np.isfinite(sm[k])
    res = out["result"]
    assert len(res.equity) > 50 and len(res.trades) >= 1
    # 季度调仓：成交只应发生在少数调仓日（远少于交易日数）
    trade_days = pd.to_datetime(res.trades["date"]).dt.normalize().nunique()
    eq_days = res.equity["date"].nunique()
    assert trade_days <= eq_days * 0.2 + 1
    # 注册到 T-18 注册表
    reg = RG.StrategyRegistry(cfg)
    row = EG.register_evergreen(reg, "evergreen_v1")
    assert row["kind"] == "常青型" and row["status"] == "candidate" and row["holding_type"] == "core"
    reg.close()


def test_evergreen_review_alerts(tmp_path):
    fund = _custom_fund()
    daily = _daily(n=60, seed=1)
    r = EG.evergreen_review(fund, daily, "2023-09-01", holdings=["000001"],
                           metrics={"negative_years": 2, "rolling_excess_120d": -0.01})
    types = {a["type"] for a in r["alerts"]}
    assert "fundamental_deterioration" in types and "dividend_cut" in types
    assert "multi_year_underperform" in types and "underperform" in types
    assert r["status"] == "warn" and r["n_alerts"] == len(r["alerts"]) >= 4
    assert 0.0 <= r["valuation_pct"] <= 1.0
    # 正常持仓（4 月数据、基本面健康）→ 无基本面类告警
    r2 = EG.evergreen_review(fund, daily, "2023-05-10", holdings=["000001"], metrics={})
    t2 = {a["type"] for a in r2["alerts"]}
    assert "fundamental_deterioration" not in t2 and "dividend_cut" not in t2


def test_split_accounts_report(tmp_path):
    cfg = _cfg(tmp_path)
    dates = pd.bdate_range("2023-01-02", periods=250)
    rng = np.random.default_rng(1)
    t_nav = pd.Series(np.cumprod(1 + 0.0005 + rng.normal(0, 0.008, len(dates))), index=dates)
    e_nav = pd.Series(np.cumprod(1 + 0.0004 + rng.normal(0, 0.006, len(dates))), index=dates)
    b_nav = pd.Series(np.cumprod(1 + 0.0002 + rng.normal(0, 0.007, len(dates))), index=dates)
    tab, summary = EG.split_accounts_report(t_nav, e_nav, b_nav, cfg=cfg)
    assert list(tab.columns) == ["date", "tactical_nav", "evergreen_nav", "benchmark_nav", "tactical_excess", "evergreen_excess"]
    assert len(tab) == 250
    for k in ("tactical", "evergreen"):
        for m in ("annual_return", "max_drawdown", "excess_annual", "benchmark_annual"):
            assert np.isfinite(summary[k][m])
        assert summary[k]["max_drawdown"] >= 0
    assert summary["tactical"]["annual_return"] == pytest.approx((t_nav.iloc[-1] / t_nav.iloc[0]) ** (252 / 249) - 1, rel=1e-6)
    assert summary["weights"]["evergreen"] == pytest.approx(0.6)
    assert summary["weights"]["tactical"] == pytest.approx(0.4)
    # 支持直接传回测结果对象
    cfg2 = _cfg(tmp_path / "b")
    daily = _daily(n=160, seed=6)
    out = EG.run_evergreen(cfg2, daily, top_k=6, rebalance_days=60)
    tab2, sm2 = EG.split_accounts_report(out["result"], out["result"], out["result"], cfg=cfg2)
    assert sm2["days"] > 20 and np.isfinite(sm2["evergreen"]["excess_annual"])