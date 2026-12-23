"""T-1226 前向纸面测试统计判决器单元测试（合成数据，快速）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang.paper import verdict as V  # noqa: E402


def _returns(n: int = 80, mu: float = 0.002, sig: float = 0.004, seed: int = 7) -> pd.Series:
    rng = np.random.default_rng(seed)
    r = rng.normal(mu, sig, n)
    idx = pd.bdate_range("2025-01-02", periods=n)
    return pd.Series(r, index=idx, name="ret")


def _equity_from_returns(r: pd.Series, start: float = 80000.0) -> pd.Series:
    return pd.Series(start * (1.0 + r).cumprod().to_numpy(), index=r.index, name="equity")


def test_insufficient_samples_returns_insufficient():
    r = _returns(5)
    out = V.evaluate_forward_verdict(_equity_from_returns(r), expected={"sharpe": 1.0, "max_drawdown": 0.1})
    assert out["status"] == "insufficient" and out["verdict"] == "insufficient"
    assert out["sample_days"] == 4  # 5 个净值点 → 4 个收益观测
    assert "样本不足" in out["reason"]
    # 无数据同样安全返回
    out0 = V.evaluate_forward_verdict(pd.Series(dtype=float))
    assert out0["status"] == "insufficient"


def test_ok_trajectory_within_envelope():
    r = _returns(80, mu=0.002, sig=0.004)
    eq = _equity_from_returns(r)
    out = V.evaluate_forward_verdict(eq, expected={"sharpe": 0.0, "max_drawdown": 0.5})
    assert out["status"] == "ok", out
    assert out["sample_days"] == 79  # 80 个净值点 → 79 个收益观测
    assert out["rolling_sharpe_ci_low"] <= out["rolling_sharpe_mean"] <= out["rolling_sharpe_ci_high"]
    assert out["n_rolling"] >= 2
    assert out["max_drawdown"] <= out["mdd_limit"]
    assert out["mdd_breach"] is False
    json.dumps(out, ensure_ascii=False)  # 必须可 JSON 序列化


def test_review_when_sharpe_gap_moderate():
    r = _returns(100, mu=0.0015, sig=0.004)
    base = V.evaluate_forward_verdict(_equity_from_returns(r), expected={"sharpe": 0.0, "max_drawdown": 0.9})
    expected = float(base["sharpe"]) + 0.30  # 差距位于 review_gap 与 downgrade_gap 之间
    out = V.evaluate_forward_verdict(_equity_from_returns(r),
                                     expected={"sharpe": expected, "max_drawdown": 0.9})
    assert out["status"] == "review", out
    assert out["sharpe_gap"] == pytest.approx(0.30, abs=0.05)
    assert any("待复核" in s or "低于回测预期" in s for s in out["reasons"])


def test_downgrade_when_statistically_worse():
    r = _returns(120, mu=0.0015, sig=0.003, seed=11)
    base = V.evaluate_forward_verdict(_equity_from_returns(r), expected={"sharpe": 0.0, "max_drawdown": 0.9})
    expected = float(base["sharpe"]) + 1.0
    out = V.evaluate_forward_verdict(_equity_from_returns(r),
                                     expected={"sharpe": expected, "max_drawdown": 0.9})
    assert out["status"] == "downgrade", out
    assert out["significant_worse"] is True
    assert out["sharpe_gap"] >= 0.5


def test_drawdown_breach_triggers_review_or_downgrade():
    r = pd.Series([0.002] * 25 + [-0.22] + [0.001] * 10,
                  index=pd.bdate_range("2025-01-02", periods=36))
    eq = _equity_from_returns(r)
    out = V.evaluate_forward_verdict(eq, expected={"sharpe": 0.0, "max_drawdown": 0.05},
                                     mdd_tolerance=0.02, mdd_downgrade_extra=0.02)
    assert out["mdd_breach"] is True
    assert out["status"] in ("review", "downgrade"), out
    if out["mdd_severe"]:
        assert out["status"] == "downgrade"
    # 容忍度放大后不再因回撤触发降级
    out2 = V.evaluate_forward_verdict(eq, expected={"sharpe": 0.0, "max_drawdown": 0.05},
                                      mdd_tolerance=0.50)
    assert out2["mdd_breach"] is False and out2["status"] != "downgrade"


def test_backtest_expectation_can_be_derived_from_series():
    r = _returns(80)
    bt = _returns(80, mu=0.0025, sig=0.004, seed=3)
    out = V.evaluate_forward_verdict(returns=r, backtest_returns=bt)
    assert out["expected_source"] == "backtest_returns"
    assert np.isfinite(out["expected_sharpe"]) and np.isfinite(out["expected_max_drawdown"])
    out2 = V.evaluate_forward_verdict(returns=r, backtest_equity=_equity_from_returns(bt))
    assert out2["expected_source"] == "backtest_equity"
    # 由净值推导收益会少一个首日收益观测，统计量允许小幅数值差异
    assert out2["expected_sharpe"] == pytest.approx(out["expected_sharpe"], rel=0.05)
    assert out2["expected_max_drawdown"] == pytest.approx(out["expected_max_drawdown"], rel=0.05)


def test_dataframe_input_and_as_of_no_lookahead():
    r = _returns(60)
    eq = _equity_from_returns(r)
    df = pd.DataFrame({"date": eq.index, "equity": eq.values})
    cutoff = eq.index[39]
    out_a = V.evaluate_forward_verdict(df, expected={"sharpe": 0.0, "max_drawdown": 0.5}, as_of=cutoff)
    # 篡改 cutoff 之后的数据，as_of 之前的判决必须完全一致
    df_future = df.copy()
    mask = pd.to_datetime(df_future["date"]) > cutoff
    df_future.loc[mask, "equity"] = df_future.loc[mask, "equity"] * 0.01
    out_b = V.evaluate_forward_verdict(df_future, expected={"sharpe": 0.0, "max_drawdown": 0.5}, as_of=cutoff)
    assert out_a == out_b
    assert out_a["sample_days"] == 39  # cutoff 之前 40 个净值点 → 39 个收益观测
    assert out_a["as_of"] == cutoff.strftime("%Y-%m-%d")
    # 直接截断的序列与 as_of 结果一致
    out_c = V.evaluate_forward_verdict(eq[eq.index <= cutoff], expected={"sharpe": 0.0, "max_drawdown": 0.5})
    assert out_c["sharpe"] == pytest.approx(out_a["sharpe"])


def test_ledger_style_equity_and_params_and_markdown():
    r = _returns(60)
    eq = _equity_from_returns(r)
    df = pd.DataFrame({"date": eq.index.strftime("%Y-%m-%d"), "equity": eq.values,
                       "cash": 1000.0, "market_value": eq.values - 1000.0})
    out = V.evaluate_forward_verdict(df, cfg={"paper": {"forward_verdict": {
        "min_days": 10, "rolling_window": 10, "watch_gap": 0.2}}})
    assert out["params"]["min_days"] == 10 and out["params"]["rolling_window"] == 10
    assert out["params"]["watch_gap"] == 0.2
    md = V.format_verdict_markdown(out)
    assert "前向判决" in md and "最大回撤" in md and "原因" in md
    # max_drawdown 工具函数
    s = pd.Series([100.0, 120.0, 90.0, 95.0])
    assert V.max_drawdown(s) == pytest.approx(0.25)