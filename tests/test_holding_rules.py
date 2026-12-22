import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from liang.backtest import rules  # noqa: E402


def _row(open_, close, pre_close, volume=1e6, is_st=False):
    return pd.Series({"open": open_, "close": close, "pre_close": pre_close, "volume": volume, "is_st": is_st})


def test_limit_pct_by_board():
    assert rules.limit_pct("600000") == 0.10
    assert rules.limit_pct("000001") == 0.10
    assert rules.limit_pct("300001") == 0.20
    assert rules.limit_pct("688001") == 0.20
    assert rules.limit_pct("830001") == 0.30
    assert rules.limit_pct("600000", is_st=True) == 0.05


def test_limit_up_down_close_and_open():
    up = _row(11.0, 11.0, 10.0)
    dn = _row(9.0, 9.0, 10.0)
    assert rules.is_limit_up(up)
    assert not rules.is_limit_down(up)
    assert rules.is_limit_down(dn)
    assert not rules.is_limit_up(dn)
    # 开盘一字涨停买不进；开盘跌停卖不出
    ok, why = rules.can_buy("600000", _row(11.0, 11.0, 10.0))
    assert not ok and why == "limit_up"
    ok, why = rules.can_sell("600000", _row(9.0, 9.0, 10.0))
    assert not ok and why == "limit_down"
    # 涨停可以卖，跌停可以买
    assert rules.can_sell("600000", _row(11.0, 11.0, 10.0))[0]
    assert rules.can_buy("600000", _row(9.0, 9.0, 10.0))[0]


def test_paused_blocked():
    assert rules.is_paused_row(None)
    assert rules.is_paused_row(_row(10.0, 10.2, 10.0, volume=0))
    assert rules.is_paused_row(_row(0.0, 10.2, 10.0))
    ok, why = rules.can_buy("600000", _row(0.0, 0.0, 10.0, volume=0))
    assert not ok and why == "paused"
    ok, why = rules.can_sell("600000", None)
    assert not ok and why == "paused"


def test_round_lot():
    assert rules.round_lot(1234, 100) == 1200
    assert rules.round_lot(99, 100) == 0
    assert rules.round_lot(-5, 100) == 0
    assert rules.round_lot(100, 100) == 100


def test_buffer_rule():
    ranked = [f"c{i:03d}" for i in range(100)]
    # enter_k=40, exit_k=75；持有 c060（在 75 内）保留，c080 卖；新买只在 top40
    got = rules.apply_buffer(ranked, ["c060", "c080"], enter_k=40, exit_k=75)
    assert "c000" in got and "c060" in got
    assert "c080" not in got
    assert "c045" not in got  # 45 不在 top40 且未持有 -> 不买
    assert "c070" not in got


def test_rebalance_day_calendar():
    dates = list(pd.date_range("2024-01-02", periods=23, freq="B"))
    r = [d for d in dates if rules.is_rebalance_day(dates, d, every=5)]
    assert r == [dates[i] for i in (0, 5, 10, 15, 20)]
    assert rules.next_trading_day(dates, dates[3]) == dates[4]
    assert rules.prev_trading_day(dates, dates[3]) == dates[2]
    assert rules.next_trading_day(dates, dates[-1]) is None