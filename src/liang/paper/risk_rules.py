"""虚拟执行风控规则模板（纯本地，无新依赖，不接券商、不生成真实委托）。

配置读取 ``cfg["risk"]["rules"]``（缺失/非法时安全降级为「规则关闭」，不改变旧撮合行为）：

.. code-block:: yaml

    risk:
      rules:
        enabled: false              # 总开关，默认关闭
        max_orders_per_day: 0       # 单日最大成交笔数（含卖出；0/缺失=不限）
        max_buys_per_day: 0         # 单日最大买入笔数（0/缺失=不限）
        max_weight_per_stock: 0.0   # 单票集中度上限（成交后市值/权益；0/缺失=不限）
        max_order_amount: 0.0       # 单笔委托金额上限（元；0/缺失=不限）
        min_cash_reserve: 0.0       # 买入后最低现金保留（元；0/缺失=不限）
        enforce_sell_limits: false  # 是否对卖出也执行笔数/金额限制（默认卖出豁免）

规则语义：
  * 先卖后买由调用方（``broker_sim.run_paper``）保证；卖出默认优先且默认不阻断减仓；
  * 单票集中度是硬熔断：超限的**买单**直接拒绝；已有超限持仓的卖出/减仓永不被集中度阻断；
  * 所有判断基于「成交后」估算（成交后市值 / 权益）；
  * 拒绝原因码：``risk_max_orders_per_day`` / ``risk_max_buys_per_day`` /
    ``risk_concentration`` / ``risk_max_order_amount`` / ``risk_min_cash_reserve``；
    放行时 ``reason="ok"``。

红线：纯虚拟资金研究；不连接券商接口、不写真实委托、不保存账户密钥。
"""
from __future__ import annotations

import math
from typing import Any

DEFAULT_RULES: dict[str, Any] = {
    "enabled": False,
    "max_orders_per_day": 0,
    "max_buys_per_day": 0,
    "max_weight_per_stock": 0.0,
    "max_order_amount": 0.0,
    "min_cash_reserve": 0.0,
    "enforce_sell_limits": False,
}

REASON_CODES = {
    "ok": "放行",
    "risk_max_orders_per_day": "单日最大成交笔数超限",
    "risk_max_buys_per_day": "单日最大买入笔数超限",
    "risk_concentration": "单票集中度超限（硬熔断）",
    "risk_max_order_amount": "单笔委托金额超限",
    "risk_min_cash_reserve": "买入后现金低于最低保留",
}


def _to_bool(v: Any, default: bool = False) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("1", "true", "yes", "on"):
            return True
        if s in ("0", "false", "no", "off", ""):
            return False
    return default


def _to_nonneg_int(v: Any, warnings: list[str], name: str) -> int:
    if v is None or v == "" or isinstance(v, bool):
        return 0
    try:
        f = float(v)
        if not math.isfinite(f) or f < 0:
            warnings.append(f"risk.rules.{name}={v!r} 非法（需 >=0），已按 0=不限 处理")
            return 0
        return int(f)
    except (TypeError, ValueError):
        warnings.append(f"risk.rules.{name}={v!r} 非法（需数字），已按 0=不限 处理")
        return 0


def _to_nonneg_float(v: Any, warnings: list[str], name: str) -> float:
    if v is None or v == "" or isinstance(v, bool):
        return 0.0
    try:
        f = float(v)
        if not math.isfinite(f) or f < 0:
            warnings.append(f"risk.rules.{name}={v!r} 非法（需 >=0），已按 0=不限 处理")
            return 0.0
        return float(f)
    except (TypeError, ValueError):
        warnings.append(f"risk.rules.{name}={v!r} 非法（需数字），已按 0=不限 处理")
        return 0.0


def load_rules(cfg: dict | None = None, rules: dict | None = None) -> tuple[dict[str, Any], list[str]]:
    """读取并规范化 ``risk.rules``；任何异常/非法值都安全降级为默认（关闭/不限）并返回 warnings。"""
    warnings: list[str] = []
    raw: Any = rules
    if raw is None and cfg:
        risk = cfg.get("risk") if isinstance(cfg, dict) else None
        if isinstance(risk, dict):
            raw = risk.get("rules", None)
        elif risk is not None:
            warnings.append("cfg['risk'] 不是字典，风控规则已安全降级为关闭")
    out = dict(DEFAULT_RULES)
    if raw is None:
        return out, warnings
    if not isinstance(raw, dict):
        warnings.append(f"risk.rules 不是字典（{type(raw).__name__}），已安全降级为关闭")
        return out, warnings
    try:
        out["enabled"] = _to_bool(raw.get("enabled", False), False)
        out["enforce_sell_limits"] = _to_bool(raw.get("enforce_sell_limits", False), False)
        out["max_orders_per_day"] = _to_nonneg_int(raw.get("max_orders_per_day", 0), warnings, "max_orders_per_day")
        out["max_buys_per_day"] = _to_nonneg_int(raw.get("max_buys_per_day", 0), warnings, "max_buys_per_day")
        out["max_weight_per_stock"] = _to_nonneg_float(raw.get("max_weight_per_stock", 0.0), warnings, "max_weight_per_stock")
        out["max_order_amount"] = _to_nonneg_float(raw.get("max_order_amount", 0.0), warnings, "max_order_amount")
        out["min_cash_reserve"] = _to_nonneg_float(raw.get("min_cash_reserve", 0.0), warnings, "min_cash_reserve")
        if out["max_weight_per_stock"] > 1.0:
            warnings.append(f"risk.rules.max_weight_per_stock={out['max_weight_per_stock']} > 1.0，仍按原值执行")
    except Exception as e:  # noqa: BLE001 配置异常安全降级
        warnings.append(f"risk.rules 解析异常，已安全降级为关闭：{e}")
        return dict(DEFAULT_RULES), warnings
    return out, warnings


class RiskRuleEngine:
    """虚拟执行风控规则引擎（按交易日使用）。

    用法::

        eng = RiskRuleEngine(cfg, date=ds, equity=equity_open, cash=cash)
        ev = eng.evaluate_order("buy", code, amount=amount, price=px, shares=sh)
        if not ev["allow"]:
            ...  # 拒绝：不成交、不扣现金、不建仓
        else:
            ...  # 成交后 eng.record_fill("buy", code, amount)
        summary = eng.summary()
    """

    def __init__(self, cfg: dict | None = None, rules: dict | None = None, *,
                 date: str | None = None, equity: float = 0.0, cash: float | None = None,
                 positions: dict[str, float] | None = None):
        self.rules, self.warnings = load_rules(cfg, rules)
        self.date = str(date) if date is not None else None
        self.equity = float(equity or 0.0)
        self.cash = float(cash) if cash is not None else None
        self.positions: dict[str, float] = {str(k).zfill(6): float(v) for k, v in (positions or {}).items()}
        self.orders_today = 0
        self.buys_today = 0
        self.sells_today = 0
        self.rejects: list[dict[str, Any]] = []
        self.fills: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return bool(self.rules.get("enabled", False))

    def set_context(self, *, equity: float | None = None, cash: float | None = None,
                    positions: dict[str, float] | None = None) -> None:
        if equity is not None:
            self.equity = float(equity)
        if cash is not None:
            self.cash = float(cash)
        if positions is not None:
            self.positions = {str(k).zfill(6): float(v) for k, v in positions.items()}

    def _result(self, allow: bool, reason: str, *, side: str = "", code: str = "", amount: float = 0.0,
                rule: str | None = None, rule_value: Any = None, observed: Any = None,
                details: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "allow": bool(allow),
            "reason": reason,
            "reason_text": REASON_CODES.get(reason, reason),
            "rule": rule,
            "rule_value": rule_value,
            "observed": observed,
            "side": str(side).lower(), "code": str(code).zfill(6) if code else "",
            "amount": round(float(amount), 6), "date": self.date,
            "enabled": self.enabled,
            "details": dict(details or {}),
            "warnings": list(self.warnings),
        }

    def evaluate_order(self, side: str, code: str = "", *, amount: float = 0.0, price: float | None = None,
                       shares: float | None = None, equity: float | None = None, cash_after: float | None = None,
                       current_position_value: float | None = None) -> dict[str, Any]:
        """评估一笔虚拟委托（不改状态；成交后由调用方调用 ``record_fill``）。

        返回可 JSON 序列化的 dict：``allow / reason / reason_text / rule / rule_value /
        observed / details / side / code / amount / date / enabled / warnings``。
        """
        side = str(side).lower()
        try:
            amount = float(amount or 0.0)
        except (TypeError, ValueError):
            amount = 0.0
        if price is None and shares and amount > 0:
            price = amount / float(shares)
        if side not in ("buy", "sell"):
            return self._result(False, "risk_invalid_side", side=side, code=code, amount=amount,
                                rule="side", rule_value="buy|sell", observed=side)
        if not self.enabled:
            return self._result(True, "ok", side=side, code=code, amount=amount, rule="disabled")

        eq = float(equity if equity is not None else self.equity)
        r = self.rules
        is_buy = side == "buy"
        enforce_sell = bool(r.get("enforce_sell_limits", False))
        apply_limits = is_buy or enforce_sell

        # 1) 单日最大成交笔数（含买卖；卖出默认豁免，除非显式 enforce_sell_limits）
        max_orders = int(r.get("max_orders_per_day", 0) or 0)
        if apply_limits and max_orders > 0 and (self.orders_today + 1) > max_orders:
            return self._result(False, "risk_max_orders_per_day", side=side, code=code, amount=amount,
                                rule="max_orders_per_day", rule_value=max_orders,
                                observed=self.orders_today + 1,
                                details={"orders_today": self.orders_today, "next_orders": self.orders_today + 1,
                                         "max_orders_per_day": max_orders})

        # 2) 单日最大买入笔数（只约束买入）
        max_buys = int(r.get("max_buys_per_day", 0) or 0)
        if is_buy and max_buys > 0 and (self.buys_today + 1) > max_buys:
            return self._result(False, "risk_max_buys_per_day", side=side, code=code, amount=amount,
                                rule="max_buys_per_day", rule_value=max_buys,
                                observed=self.buys_today + 1,
                                details={"buys_today": self.buys_today, "next_buys": self.buys_today + 1,
                                         "max_buys_per_day": max_buys})

        # 3) 单笔委托金额上限（可对卖出显式生效）
        max_amt = float(r.get("max_order_amount", 0.0) or 0.0)
        if apply_limits and max_amt > 0 and amount > max_amt + 1e-9:
            return self._result(False, "risk_max_order_amount", side=side, code=code, amount=amount,
                                rule="max_order_amount", rule_value=max_amt, observed=round(amount, 6),
                                details={"order_amount": round(amount, 6), "max_order_amount": max_amt})

        # 4) 单票集中度硬熔断（成交后市值 / 权益；只阻断增加敞口的买入，永不阻断卖出/减仓）
        max_w = float(r.get("max_weight_per_stock", 0.0) or 0.0)
        if is_buy and max_w > 0 and eq > 0:
            cur_val = float(current_position_value if current_position_value is not None
                            else self.positions.get(str(code).zfill(6), 0.0))
            projected_val = cur_val + amount
            projected_w = projected_val / eq
            if projected_w > max_w + 1e-9:
                return self._result(False, "risk_concentration", side=side, code=code, amount=amount,
                                    rule="max_weight_per_stock", rule_value=max_w,
                                    observed=round(projected_w, 6),
                                    details={"current_position_value": round(cur_val, 6),
                                             "order_amount": round(amount, 6),
                                             "projected_value": round(projected_val, 6),
                                             "equity": round(eq, 6),
                                             "projected_weight": round(projected_w, 6),
                                             "max_weight_per_stock": max_w})

        # 5) 买入后最低现金保留（仅买入）
        min_cash = float(r.get("min_cash_reserve", 0.0) or 0.0)
        if is_buy and min_cash > 0 and cash_after is not None and float(cash_after) < min_cash - 1e-9:
            return self._result(False, "risk_min_cash_reserve", side=side, code=code, amount=amount,
                                rule="min_cash_reserve", rule_value=min_cash,
                                observed=round(float(cash_after), 6),
                                details={"cash_after": round(float(cash_after), 6),
                                         "min_cash_reserve": min_cash})

        return self._result(True, "ok", side=side, code=code, amount=amount, rule=None,
                            rule_value=None, observed=None,
                            details={"orders_today": self.orders_today, "buys_today": self.buys_today,
                                     "equity": round(eq, 6)})

    def record_fill(self, side: str, code: str = "", amount: float = 0.0, date: str | None = None) -> None:
        """成交后登记：更新当日成交/买入计数与持仓市值估算（供后续委托评估使用）。"""
        side = str(side).lower()
        try:
            amt = float(amount or 0.0)
        except (TypeError, ValueError):
            amt = 0.0
        self.orders_today += 1
        if side == "buy":
            self.buys_today += 1
            c = str(code).zfill(6)
            self.positions[c] = float(self.positions.get(c, 0.0)) + amt
        elif side == "sell":
            self.sells_today += 1
            c = str(code).zfill(6)
            self.positions[c] = max(0.0, float(self.positions.get(c, 0.0)) - amt)
        self.fills.append({"date": date or self.date, "side": side, "code": str(code).zfill(6),
                           "amount": round(amt, 6)})

    def record_reject(self, result: dict[str, Any]) -> None:
        """登记被拒委托（写入 summary / 结果摘要）。"""
        try:
            self.rejects.append({
                "date": result.get("date", self.date), "code": str(result.get("code", "")).zfill(6),
                "side": result.get("side"), "reason": result.get("reason"),
                "reason_text": result.get("reason_text"),
                "rule": result.get("rule"), "rule_value": result.get("rule_value"),
                "observed": result.get("observed"),
            })
        except Exception:  # noqa: BLE001
            pass

    def summary(self) -> dict[str, Any]:
        """风控摘要（可 JSON 序列化；保留给 run_paper 返回值与审计）。"""
        return {
            "enabled": self.enabled,
            "date": self.date,
            "orders_today": int(self.orders_today),
            "buys_today": int(self.buys_today),
            "sells_today": int(self.sells_today),
            "rejected": len(self.rejects),
            "rejects": list(self.rejects),
            "rules": dict(self.rules),
            "warnings": list(self.warnings),
            "reason_codes": dict(REASON_CODES),
        }


def evaluate_order(cfg: dict | None, side: str, code: str = "", amount: float = 0.0, *,
                   rules: dict | None = None, date: str | None = None, equity: float = 0.0,
                   cash: float | None = None, cash_after: float | None = None,
                   price: float | None = None, shares: float | None = None,
                   current_position_value: float | None = None,
                   positions: dict[str, float] | None = None,
                   orders_today: int = 0, buys_today: int = 0) -> dict[str, Any]:
    """一次性无状态评估接口（便于单测/外部调用）：按给定当日计数评估一笔委托。"""
    eng = RiskRuleEngine(cfg, rules, date=date, equity=equity, cash=cash, positions=positions)
    eng.orders_today = int(orders_today)
    eng.buys_today = int(buys_today)
    return eng.evaluate_order(side, code, amount=amount, price=price, shares=shares,
                              equity=equity, cash_after=cash_after,
                              current_position_value=current_position_value)


__all__ = ["DEFAULT_RULES", "REASON_CODES", "RiskRuleEngine", "evaluate_order", "load_rules"]