import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from liang.backtest import costs  # noqa: E402
from liang.config import load_config  # noqa: E402


def test_cost_model_defaults_from_config():
    c = costs.CostModel.from_cfg(load_config())
    assert c.commission_rate == 0.00025
    assert c.commission_min == 5.0
    assert c.stamp_tax_rate == 0.0005
    assert c.transfer_fee_rate == 0.00001
    assert c.slippage_rate == 0.001


def test_commission_minimum_and_rates():
    c = costs.CostModel()
    assert costs.commission(10000, c) == 5.0          # 2.5 < 5 -> 最低 5 元
    assert abs(costs.commission(100000, c) - 25.0) < 1e-9
    assert costs.commission(0, c) == 0.0


def test_stamp_tax_only_on_sell():
    c = costs.CostModel()
    assert costs.stamp_tax(100000, "buy", c) == 0.0
    assert abs(costs.stamp_tax(100000, "sell", c) - 50.0) < 1e-9


def test_transfer_fee_and_total_fee():
    c = costs.CostModel()
    assert abs(costs.transfer_fee(100000, c) - 1.0) < 1e-9
    buy = costs.trade_fee(100000, "buy", c)     # 25 + 0 + 1
    sell = costs.trade_fee(100000, "sell", c)   # 25 + 50 + 1
    assert abs(buy - 26.0) < 1e-9
    assert abs(sell - 76.0) < 1e-9
    assert abs(costs.total_round_trip_cost(100000, c) - 102.0) < 1e-9


def test_slippage_fill_price():
    c = costs.CostModel()
    assert abs(costs.fill_price(10.0, "buy", c) - 10.01) < 1e-12
    assert abs(costs.fill_price(10.0, "sell", c) - 9.99) < 1e-12
    assert abs(costs.slippage_cost(100000, "buy", c) - 100.0) < 1e-9


def test_fee_rate_bps_small_trade_dominated_by_min_commission():
    c = costs.CostModel()
    assert costs.fee_rate_bps(10000, "buy", c) == 5.1 / 10000 * 1e4  # 5 元最低佣金 + 0.1 过户费 = 5.1bp
    assert costs.fee_rate_bps(0, "buy", c) == 0.0