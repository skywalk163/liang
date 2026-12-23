"""T-1220 信号滤波器单测。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang.strategies.filters import (EVENT_COLS, CooldownFilter, FilterChain,  # noqa: E402
                                      PersistenceFilter, ThresholdFilter,
                                      make_event_frame)


def _panel(vals, code="000001", start="2024-01-02"):
    dates = pd.bdate_range(start=start, periods=len(vals))
    return pd.DataFrame({code: [float(v) for v in vals]}, index=dates)


def test_threshold_hysteresis_no_repeat():
    p = _panel([0.1, 0.6, 0.3, 0.4, 0.1, 0.7, 0.65, 0.22, 0.1, 0.55])
    ev = ThresholdFilter(enter=0.5, exit=0.2).apply(p)
    assert list(ev.columns) == EVENT_COLS
    assert ev["side"].tolist() == ["buy", "sell", "buy", "sell", "buy"]
    assert ev["code"].unique().tolist() == ["000001"]
    # 0.3/0.4 在 [exit, enter] 间震荡：不重复 buy/sell
    assert len(ev) == 5
    # 下穿 exit 才卖：第 5 日 0.1 -> sell
    assert ev.iloc[1]["date"] == p.index[4]


def test_threshold_series_input_and_empty_nan():
    p = _panel([0.2, 0.8, 0.1], code="600000")
    ev = ThresholdFilter(0.5, 0.2).apply(p["600000"])
    assert len(ev) == 2 and ev["code"].iloc[0] == "600000"
    empty = pd.DataFrame(index=pd.DatetimeIndex([]), columns=["000001"])
    assert ThresholdFilter().apply(empty).empty
    nanp = pd.DataFrame({"000001": [np.nan, np.nan]}, index=pd.bdate_range("2024-01-02", periods=2))
    assert ThresholdFilter().apply(nanp).empty
    # 阈值参数非法
    try:
        ThresholdFilter(enter=0.2, exit=0.5).apply(p)
        assert False
    except ValueError:
        pass


def test_persistence_requires_consecutive_days():
    # 第2日首次上穿 0.5，但前一日仅 0.1 -> 不满足连续2日；后续保持>=0.5 -> 再触发? 阈值本身不重复
    p = _panel([0.1, 0.6, 0.7, 0.1, 0.05])
    ev = PersistenceFilter(days=2, enter=0.5, exit=0.2).apply(p)
    buys = ev[ev["side"] == "buy"]
    sells = ev[ev["side"] == "sell"]
    assert len(buys) == 1 and bool(buys.iloc[0]["passed"]) is True
    assert buys.iloc[0]["date"] == p.index[2]  # 连续两日 0.6/0.7，确认日触发
    # sell 连续两日 <= exit 才通过（0.1, 0.05 -> 第5日确认）
    assert len(sells) == 1 and bool(sells.iloc[0]["passed"]) is True
    assert sells.iloc[0]["date"] == p.index[4]


def test_cooldown_suppresses_same_side_reentry():
    p = _panel([0.1, 0.6, 0.1, 0.6, 0.1, 0.6, 0.1])
    ev = CooldownFilter(cooldown_days=3).apply(p)
    buys = ev[ev["side"] == "buy"].reset_index(drop=True)
    assert len(buys) == 3
    assert buys["passed"].tolist() == [True, False, True]
    assert "cooldown" in buys.iloc[1]["reason"]
    # sell 间隔2日也处于冷却，被抑制
    sells = ev[ev["side"] == "sell"].reset_index(drop=True)
    assert sells["passed"].tolist() == [True, False, True]


def test_filter_chain_from_cfg_and_trace():
    p = _panel([0.1, 0.6, 0.7, 0.1, 0.05, 0.6, 0.7])
    cfg = {"signal_engine": {"filter": {"enter": 0.5, "exit": 0.2, "persistence_days": 2, "cooldown_days": 3}}}
    chain = FilterChain.from_cfg(cfg)
    out = chain.apply(p)
    # 只保留通过事件，第一日 buy (0.6) 因持续性不足被过滤，0.1 后重新上穿 0.6/0.7 才通过
    assert list(out.columns) == EVENT_COLS
    assert (out["passed"].astype(bool)).all()
    assert out["side"].tolist() == ["buy", "sell", "buy"]
    tr = chain.apply(p, trace=True)
    assert len(tr) > len(out) and not tr["passed"].all()
    assert any("persistence_fail" in str(x) for x in tr["reason"])
    ev = make_event_frame(p, chain, start=p.index[3], end=p.index[5])
    assert ev.empty or ((ev["date"] >= p.index[3]) & (ev["date"] <= p.index[5])).all()


def test_causal_truncation_and_multistock():
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2024-01-02", periods=30)
    p = pd.DataFrame(rng.normal(0.3, 0.6, size=(30, 3)), index=dates, columns=["000001", "600000", "300001"])
    chain = FilterChain.from_cfg({"signal_engine": {"filter": {"enter": 0.5, "exit": 0.2,
                                                              "persistence_days": 2, "cooldown_days": 2}}})
    full = chain.apply(p)
    cut = chain.apply(p.iloc[:18])
    a = full[full["date"] <= dates[17]].reset_index(drop=True)
    b = cut.reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    assert a["date"].max() <= dates[17] if len(a) else True
