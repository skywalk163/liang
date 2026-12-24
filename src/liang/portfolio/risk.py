"""组合风控：回撤熔断（降半仓 / 清仓停机）、单日跌幅监控。

默认规则（与 configs/base.yaml 的 risk 段和回测引擎口径一致）：
- 组合回撤 >= drawdown_half（默认 10%）→ 次日开盘全部持仓减半（half）；
- 组合回撤 >= drawdown_stop（默认 15%）→ 次日开盘清仓并停机 cooldown_days（默认 5）个交易日；
- 回撤回到 half*0.5 以下 → 解除 half 标记（下次再触发）；回撤回到 0（创新高）→ 解除 stop 标记。

实时虚拟执行风控规则模板（T-1256，``cfg["risk"]["rules"]``，默认关闭）由
``liang.paper.risk_rules`` 实现；本模块提供薄适配入口（``rules_enabled`` /
``make_rule_engine`` / ``evaluate_paper_order``），避免本模块与 paper 包循环依赖。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_RISK: dict = {
    "drawdown_half": 0.10,
    "drawdown_stop": 0.15,
    "cooldown_days": 5,
    "daily_drop_alert": 0.03,  # 单日跌幅告警阈值
}


def risk_params(cfg: dict | None = None) -> dict:
    p = dict(DEFAULT_RISK)
    if cfg:
        r = cfg.get("risk", {}) or {}
        for k in ("drawdown_half", "drawdown_stop", "cooldown_days"):
            if k in r:
                p[k] = r[k]
    return p


def daily_drop_alert(prev_equity: float, equity: float, threshold: float = 0.03) -> dict:
    """单日跌幅监控：跌幅 >= threshold 则返回告警。"""
    if prev_equity is None or prev_equity <= 0 or equity is None:
        return {"alert": False, "drop": 0.0, "threshold": threshold}
    drop = 1.0 - float(equity) / float(prev_equity)
    return {"alert": bool(drop >= float(threshold)), "drop": float(drop), "threshold": float(threshold)}


class DrawdownCircuitBreaker:
    """逐日收盘调用的回撤熔断状态机。

    用法::

        br = DrawdownCircuitBreaker(cfg)
        action = br.step(equity)      # 收盘后调用，返回次日开盘要执行的动作
        # action: "normal" | "half" | "stop" | "cooldown"

    规则与回测引擎 ``risk_overlay`` 一致：触发 stop 的当天设置 cooldown=cooldown_days，
    之后每个交易日 step 递减 1，remaining() 为剩余停机交易日数（>0 表示次日不买）。
    """

    def __init__(self, cfg: dict | None = None, profile: dict | None = None,
                 half: float | None = None, stop: float | None = None,
                 cooldown_days: int | None = None,
                 daily_drop_threshold: float = 0.03):
        p = risk_params(cfg)
        if profile:
            p.update({k: v for k, v in profile.items() if k in p})
        if half is not None:
            p["drawdown_half"] = half
        if stop is not None:
            p["drawdown_stop"] = stop
        if cooldown_days is not None:
            p["cooldown_days"] = cooldown_days
        self.half = float(p["drawdown_half"])
        self.stop = float(p["drawdown_stop"])
        self.cooldown_days = int(p["cooldown_days"])
        self.daily_drop_threshold = float(daily_drop_threshold)
        self.peak: float = 0.0
        self.cooldown: int = 0
        self.half_done: bool = False
        self.stop_done: bool = False
        self.prev_equity: float | None = None
        self.history: list[dict] = []

    # ------------------------------------------------------------------
    def remaining(self) -> int:
        """剩余停机交易日数（>0 表示次日开盘禁止买入）。"""
        return int(self.cooldown)

    def state(self) -> dict:
        return {
            "peak": self.peak,
            "cooldown": self.cooldown,
            "half_done": self.half_done,
            "stop_done": self.stop_done,
            "prev_equity": self.prev_equity,
        }

    def step(self, equity: float, date=None) -> str:
        """收盘后推进一天，返回次日开盘动作。"""
        equity = float(equity)
        if self.peak <= 0:
            self.peak = equity
        else:
            self.peak = max(self.peak, equity)
        dd = 1.0 - equity / self.peak if self.peak > 0 else 0.0
        drop = daily_drop_alert(self.prev_equity, equity, self.daily_drop_threshold) if self.prev_equity is not None else {
            "alert": False, "drop": 0.0, "threshold": self.daily_drop_threshold}
        self.prev_equity = equity
        action = "normal"
        if dd >= self.stop and not self.stop_done:
            action = "stop"
            self.cooldown = self.cooldown_days
            self.stop_done = True
            self.half_done = True
        elif dd >= self.half and not self.half_done and not self.stop_done:
            action = "half"
            self.half_done = True
        elif self.cooldown > 0:
            action = "cooldown"
        if self.cooldown > 0:
            self.cooldown -= 1
        if dd < self.half * 0.5 and not self.stop_done:
            self.half_done = False
        if dd <= 1e-9 and self.stop_done:
            self.stop_done = False
            self.half_done = False
        self.history.append({"date": date, "equity": equity, "peak": self.peak, "drawdown": dd,
                             "action": action, "daily_drop_alert": bool(drop["alert"]),
                             "daily_drop": drop["drop"], "cooldown_left": self.cooldown})
        return action

    def frame(self) -> pd.DataFrame:
        cols = ["date", "equity", "peak", "drawdown", "action", "daily_drop_alert", "daily_drop", "cooldown_left"]
        return pd.DataFrame(self.history, columns=cols)


def risk_check_series(equity: pd.Series | pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """对净值序列逐日跑熔断状态机，返回 [date, equity, peak, drawdown, action, daily_drop_alert, daily_drop, cooldown_left]。"""
    if isinstance(equity, pd.DataFrame):
        s = equity.set_index("date")["equity"] if "equity" in equity.columns else equity.iloc[:, 0]
    else:
        s = equity
    br = DrawdownCircuitBreaker(cfg)
    for d, v in s.items():
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        br.step(float(v), date=d)
    return br.frame()

# ---------------------------------------------------------------------------
# 虚拟执行风控规则模板适配（T-1256；实现见 liang.paper.risk_rules）
# ---------------------------------------------------------------------------
def rules_enabled(cfg: dict | None = None) -> bool:
    """当前配置是否开启虚拟执行风控规则（默认 False；配置异常安全降级为 False）。"""
    try:
        from ..paper.risk_rules import load_rules
        return bool(load_rules(cfg)[0].get("enabled", False))
    except Exception:  # noqa: BLE001
        return False


def make_rule_engine(cfg: dict | None = None, **kwargs):
    """构造虚拟执行风控规则引擎（``liang.paper.risk_rules.RiskRuleEngine``）。"""
    from ..paper.risk_rules import RiskRuleEngine
    return RiskRuleEngine(cfg, **kwargs)


def evaluate_paper_order(cfg: dict | None, side: str, code: str = "", amount: float = 0.0, **kwargs) -> dict:
    """一次性评估一笔虚拟委托（放行/拒绝、原因码、规则值与计算依据；可 JSON 序列化）。"""
    from ..paper.risk_rules import evaluate_order
    return evaluate_order(cfg, side, code, amount, **kwargs)
