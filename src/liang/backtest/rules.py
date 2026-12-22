"""A 股交易规则：T+1、涨跌停、停牌、整手、调仓日。"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

DEFAULT_LOT = 100


def limit_pct(code: str, is_st: bool = False) -> float:
    """涨跌幅限制：主板 10%（ST 5%）、创业板/科创板 20%、北交所 30%。"""
    c = str(code)
    if c.startswith(("30", "68")):
        return 0.20
    if c.startswith(("4", "8")):
        return 0.30
    return 0.05 if is_st else 0.10


def pct_change(close: float, pre_close: float) -> float:
    if pre_close is None or pre_close <= 0 or close is None or (isinstance(close, float) and math.isnan(close)):
        return 0.0
    return close / pre_close - 1.0


def is_limit_up(row, code: str | None = None) -> bool:
    c = code or (row.get("code") if hasattr(row, "get") else None) or ""
    st = bool(row.get("is_st", False)) if hasattr(row, "get") else False
    pct = pct_change(float(row["close"]), float(row.get("pre_close", np.nan)))
    return pct >= limit_pct(c, st) - 0.005 and pct > 0


def is_limit_down(row, code: str | None = None) -> bool:
    c = code or (row.get("code") if hasattr(row, "get") else None) or ""
    st = bool(row.get("is_st", False)) if hasattr(row, "get") else False
    pct = pct_change(float(row["close"]), float(row.get("pre_close", np.nan)))
    return pct <= -limit_pct(c, st) + 0.005 and pct < 0


def is_paused_row(row) -> bool:
    """停牌：无行情行，或成交量 <= 0，或价格缺失。"""
    if row is None:
        return True
    vol = row.get("volume", np.nan)
    try:
        if vol is not None and not (isinstance(vol, float) and math.isnan(vol)) and float(vol) <= 0:
            return True
    except (TypeError, ValueError):
        pass
    px = row.get("open", np.nan)
    try:
        return px is None or float(px) <= 0 or math.isnan(float(px))
    except (TypeError, ValueError):
        return True


def can_buy(code: str, row, exclude_limit_up: bool = True, exclude_paused: bool = True) -> tuple[bool, str]:
    """开盘买入检查：用开盘价相对前收判断“一字涨停/涨停开盘”（不用当日收盘，避免未来函数）。"""
    if row is None or is_paused_row(row):
        return (False, "paused") if exclude_paused else (True, "")
    if exclude_limit_up:
        st = bool(row.get("is_st", False))
        pct_open = pct_change(float(row["open"]), float(row.get("pre_close", np.nan)))
        if pct_open >= limit_pct(code, st) - 0.005:
            return False, "limit_up"
    return True, ""


def can_sell(code: str, row, exclude_limit_down: bool = True, exclude_paused: bool = True) -> tuple[bool, str]:
    """开盘卖出检查：用开盘价相对前收判断“跌停开盘”（卖不出则顺延）。"""
    if row is None or is_paused_row(row):
        return (False, "paused") if exclude_paused else (True, "")
    if exclude_limit_down:
        st = bool(row.get("is_st", False))
        pct_open = pct_change(float(row["open"]), float(row.get("pre_close", np.nan)))
        if pct_open <= -limit_pct(code, st) + 0.005:
            return False, "limit_down"
    return True, ""


def round_lot(shares: float, lot: int = DEFAULT_LOT) -> int:
    """向下取整到整手（A 股买入必须 100 股整数倍；卖出零股可一次性卖出，这里统一按整手简化）。"""
    if shares is None or shares <= 0:
        return 0
    return int(math.floor(shares / lot) * lot)


def build_trade_dates(daily: pd.DataFrame) -> list[pd.Timestamp]:
    return sorted(pd.to_datetime(daily["date"]).dt.normalize().unique())


def next_trading_day(dates: list[pd.Timestamp], date) -> pd.Timestamp | None:
    d = pd.Timestamp(date).normalize()
    for x in dates:
        if x > d:
            return x
    return None


def prev_trading_day(dates: list[pd.Timestamp], date) -> pd.Timestamp | None:
    d = pd.Timestamp(date).normalize()
    prev = None
    for x in dates:
        if x >= d:
            break
        prev = x
    return prev


def is_rebalance_day(dates: list[pd.Timestamp], date, every: int = 5, anchor_idx: int = 0) -> bool:
    """从起点开始每 every 个交易日一次调仓。"""
    if every is None or every <= 0:
        return False
    d = pd.Timestamp(date).normalize()
    try:
        idx = dates.index(d)
    except ValueError:
        return False
    return idx >= anchor_idx and (idx - anchor_idx) % every == 0


def apply_buffer(new_ranked: list[str], held: list[str], enter_k: int, exit_k: int) -> list[str]:
    """缓冲区规则：排名 ≤ enter_k 才买；已持有者排名 ≤ exit_k 继续持有，否则卖出。"""
    enter = set(new_ranked[:enter_k])
    keep = set(new_ranked[:exit_k]) & set(held)
    return sorted(enter | keep)