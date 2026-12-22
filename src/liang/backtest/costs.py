"""A 股交易成本：佣金（双边，最低 5 元）、印花税（卖出 0.05%）、过户费（双边 0.001%）、滑点（单边）。"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CostModel:
    commission_rate: float = 0.00025
    commission_min: float = 5.0
    stamp_tax_rate: float = 0.0005
    transfer_fee_rate: float = 0.00001
    slippage_rate: float = 0.001

    @classmethod
    def from_cfg(cls, cfg: dict) -> "CostModel":
        c = cfg.get("costs", {}) if cfg else {}
        return cls(
            commission_rate=float(c.get("commission_rate", 0.00025)),
            commission_min=float(c.get("commission_min", 5.0)),
            stamp_tax_rate=float(c.get("stamp_tax_rate", 0.0005)),
            transfer_fee_rate=float(c.get("transfer_fee_rate", 0.00001)),
            slippage_rate=float(c.get("slippage_rate", 0.001)),
        )


def commission(amount: float, c: CostModel) -> float:
    if amount <= 0:
        return 0.0
    return max(amount * c.commission_rate, c.commission_min)


def stamp_tax(amount: float, side: str, c: CostModel) -> float:
    if side != "sell" or amount <= 0:
        return 0.0
    return amount * c.stamp_tax_rate


def transfer_fee(amount: float, c: CostModel) -> float:
    if amount <= 0:
        return 0.0
    return amount * c.transfer_fee_rate


def trade_fee(amount: float, side: str, c: CostModel) -> float:
    """单笔费用合计（佣金 + 印花税[仅卖] + 过户费）。"""
    return commission(amount, c) + stamp_tax(amount, side, c) + transfer_fee(amount, c)


def fill_price(price: float, side: str, c: CostModel) -> float:
    """滑点后的成交价：买入上浮、卖出下调 slippage_rate。"""
    return price * (1.0 + c.slippage_rate) if side == "buy" else price * (1.0 - c.slippage_rate)


def total_round_trip_cost(amount: float, c: CostModel) -> float:
    """一次完整买卖（同金额）的总费用（供报告/容量估算）。"""
    return trade_fee(amount, "buy", c) + trade_fee(amount, "sell", c)


def fee_rate_bps(amount: float, side: str, c: CostModel) -> float:
    if amount <= 0:
        return 0.0
    return trade_fee(amount, side, c) / amount * 1e4


def slippage_cost(amount: float, side: str, c: CostModel) -> float:
    """滑点造成的额外成本（约 amount × slippage_rate）。"""
    return amount * c.slippage_rate