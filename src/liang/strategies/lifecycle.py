"""策略生命周期状态机：candidate → backtest_pass → paper → online → warning → retired；retired → candidate（复活）。

规则（默认，可配，见 configs/base.yaml 的 lifecycle 段）：
- 晋级 online 必须同时满足：paper 虚拟观察天数 ≥ paper_observe_days(20)、样本外/成本后回测通过（状态已到 paper）、
  压力区间检查通过、与在线策略相关性 < max_corr_with_online(0.7)、在线策略数 < max_online_strategies(10)。
- 衰减：滚动 60 日超额 < 0 或 IC 连续 2 期 < 0 → warning（权重 ×0.5）；
- 退役：滚动 120 日仍为负，或回撤超限 → retired（权重归零，保留历史）；
- 恢复：warning 状态下 60 日超额转正且 IC 不再连续为负且 120 日不为负 → 恢复 online（权重还原）；
- 常青型策略按季度/年度窗口检视（非季度切换日不自动处理，可用 force=True 强制）；
- 状态转换只做规则化决策，所有转换写入 strategy_events。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .registry import StrategyRegistry

STATUSES = ["candidate", "backtest_pass", "paper", "online", "warning", "retired"]
ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    "candidate": {"backtest_pass", "retired"},
    "backtest_pass": {"paper", "retired"},
    "paper": {"online", "retired"},
    "online": {"warning", "retired"},
    "warning": {"online", "retired"},
    "retired": {"candidate"},
}

DEFAULT_LIFECYCLE: dict = {
    "max_online_strategies": 10,
    "paper_observe_days": 20,
    "warn_window": 60,
    "warn_ic_periods": 2,
    "warn_weight_multiplier": 0.5,
    "retire_window": 120,
    "retire_drawdown": 0.20,
    "max_corr_with_online": 0.7,
    "evergreen_review": "quarterly",
    "default_online_weight": 1.0,
}


def lifecycle_params(cfg: dict | None = None) -> dict:
    p = dict(DEFAULT_LIFECYCLE)
    if cfg:
        lc = cfg.get("lifecycle", {}) or {}
        for k in p:
            if k in lc:
                p[k] = lc[k]
        if "paper_observe_days" not in lc:
            pd_ = (cfg.get("paper", {}) or {}).get("observe_days")
            if pd_ is not None:
                p["paper_observe_days"] = int(pd_)
    return p


def _norm_kind(kind) -> str:
    k = str(kind or "").strip().lower()
    if k in ("evergreen", "常青型", "常青"):
        return "常青型"
    return "时效型"


def _quarter(d) -> tuple[int, int] | None:
    if d is None or (isinstance(d, float) and np.isnan(d)):
        return None
    ts = pd.Timestamp(d)
    return (ts.year, (ts.month - 1) // 3 + 1)


# ---------------------------------------------------------------------------
# 晋级检查
# ---------------------------------------------------------------------------
def check_promotion(reg: StrategyRegistry, strategy_id: str, paper_days: float | None = None,
                    corr_with_online: float | None = None, stress_passed: bool | None = None,
                    cfg: dict | None = None) -> tuple[bool, list[str]]:
    """检查 paper → online 的晋级门槛（不修改状态）。返回 (是否通过, 未通过原因列表)。"""
    p = lifecycle_params(cfg)
    row = reg.get(strategy_id)
    reasons: list[str] = []
    if row is None:
        return False, [f"策略 {strategy_id} 未登记"]
    if row["status"] != "paper":
        reasons.append(f"当前状态 {row['status']} 不是 paper")
    if paper_days is None or paper_days < float(p["paper_observe_days"]):
        reasons.append(f"虚拟观察天数 {paper_days} < {p['paper_observe_days']}")
    if stress_passed is not True:
        reasons.append("压力区间检查未通过（或未提供）")
    if corr_with_online is None or not np.isfinite(corr_with_online) or corr_with_online >= float(p["max_corr_with_online"]):
        reasons.append(f"与在线策略相关性 {corr_with_online} ≥ {p['max_corr_with_online']}（或未提供）")
    if reg.count("online") >= int(p["max_online_strategies"]):
        reasons.append(f"在线策略数已达上限 {p['max_online_strategies']}")
    return (len(reasons) == 0), reasons


# ---------------------------------------------------------------------------
# 状态转换
# ---------------------------------------------------------------------------
def transition(reg: StrategyRegistry, strategy_id: str, to_status: str, reason: str = "",
               actor: str = "lifecycle", cfg: dict | None = None,
               paper_days: float | None = None, corr_with_online: float | None = None,
               stress_passed: bool | None = None, force: bool = False) -> dict:
    """执行一次状态转换（校验合法性 + 晋级门槛 + 权重联动 + 记事件）。"""
    p = lifecycle_params(cfg)
    row = reg.get(strategy_id)
    if row is None:
        raise KeyError(f"策略 {strategy_id} 未登记")
    if to_status not in STATUSES:
        raise ValueError(f"未知状态：{to_status}")
    frm = row["status"]
    if to_status not in ALLOWED_TRANSITIONS.get(frm, set()):
        raise ValueError(f"非法状态转换：{frm} → {to_status}（允许：{sorted(ALLOWED_TRANSITIONS.get(frm, set()))}）")
    if frm == "paper" and to_status == "online" and not force:
        ok, reasons = check_promotion(reg, strategy_id, paper_days=paper_days, corr_with_online=corr_with_online,
                                      stress_passed=stress_passed, cfg=cfg)
        if not ok:
            raise PermissionError("晋级条件不满足：" + "；".join(reasons))
    if frm == "warning" and to_status == "online" and not force:
        if reg.count("online") >= int(p["max_online_strategies"]):
            raise PermissionError(f"在线策略数已达上限 {p['max_online_strategies']}")

    upd: dict = {"status": to_status}
    w = float(row.get("weight") or 0.0)
    mult = float(p["warn_weight_multiplier"])
    if to_status == "online":
        if frm == "paper":
            upd["weight"] = w if w > 0 else float(p["default_online_weight"])
        elif frm == "warning":
            upd["weight"] = min(float(p["default_online_weight"]), w / mult) if mult > 0 else float(p["default_online_weight"])
        upd["retire_reason"] = ""
    elif to_status == "warning":
        upd["weight"] = w * mult
    elif to_status == "retired":
        upd["weight"] = 0.0
        upd["retire_reason"] = reason
    elif to_status == "candidate":
        upd["weight"] = 0.0
        upd["retire_reason"] = ""
    else:  # backtest_pass / paper
        upd["weight"] = 0.0
    reg.update(strategy_id, **upd)
    reg.log_event(strategy_id, frm, to_status, reason, actor=actor)
    return reg.get(strategy_id)


def revive(reg: StrategyRegistry, strategy_id: str, reason: str = "状态回归，复检复活",
           actor: str = "lifecycle", cfg: dict | None = None) -> dict:
    """retired → candidate（复检复活），记录原因。"""
    row = reg.get(strategy_id)
    if row is None:
        raise KeyError(f"策略 {strategy_id} 未登记")
    if row["status"] != "retired":
        raise ValueError(f"只有 retired 策略可复活，当前为 {row['status']}")
    return transition(reg, strategy_id, "candidate", reason=reason, actor=actor, cfg=cfg)


# ---------------------------------------------------------------------------
# 指标与衰减体检
# ---------------------------------------------------------------------------
def compute_metrics_from_series(excess: pd.Series | None = None, equity: pd.Series | None = None,
                                window60: int = 60, window120: int = 120,
                                ic: pd.Series | None = None) -> dict:
    """由日度超额/净值序列计算 60/120 日滚动超额与回撤（全部只用已实现数据）。"""
    out: dict = {"rolling_excess_60d": None, "rolling_excess_120d": None, "drawdown": None,
                 "rolling_ic_60d": None, "ic_negative_periods": 0}
    if excess is not None and len(excess):
        ex = pd.Series(excess, dtype=float).dropna()

        def _roll(w):
            if len(ex) < min(int(w), 5):
                return None
            return float(np.prod(1.0 + ex.iloc[-int(w):].values) - 1.0)

        out["rolling_excess_60d"] = _roll(window60)
        out["rolling_excess_120d"] = _roll(window120)
    if equity is not None and len(equity):
        eq = pd.Series(equity, dtype=float).dropna()
        peak = eq.cummax()
        out["drawdown"] = float((1.0 - eq / peak).max()) if len(eq) else None
    elif out["rolling_excess_60d"] is not None and excess is not None:
        ex = pd.Series(excess, dtype=float).dropna()
        nav = (1.0 + ex).cumprod()
        out["drawdown"] = float((1.0 - nav / nav.cummax()).max()) if len(nav) else None
    if ic is not None and len(ic):
        s = pd.Series(ic, dtype=float).dropna()
        out["rolling_ic_60d"] = float(s.iloc[-60:].mean()) if len(s) else None
        neg = 0
        for v in s.iloc[::-1]:
            if v < 0:
                neg += 1
            else:
                break
        out["ic_negative_periods"] = int(neg)
    return out


def evaluate_strategy(reg: StrategyRegistry, strategy_id: str, date, metrics: dict | None = None,
                      cfg: dict | None = None, force: bool = False, actor: str = "lifecycle") -> dict:
    """对单个策略做一次体检（写回指标并按规则转换状态）。返回 {"strategy_id","from","to","action","reason"}。"""
    p = lifecycle_params(cfg)
    row = reg.get(strategy_id)
    if row is None:
        raise KeyError(f"策略 {strategy_id} 未登记")
    ds = pd.Timestamp(date).strftime("%Y-%m-%d")
    m = dict(metrics or {})
    frm = row["status"]
    res = {"strategy_id": strategy_id, "from": frm, "to": frm, "action": "none", "reason": ""}
    eval_upd = {"last_eval_date": ds}
    for k in ("rolling_ic_60d", "rolling_excess_60d", "drawdown"):
        if k in m and m[k] is not None:
            eval_upd[k] = float(m[k])
    if frm not in ("online", "warning"):
        reg.update(strategy_id, **eval_upd)
        res["action"] = "skip"
        return res
    # 常青型：只在季度切换（或 force）时检视
    if _norm_kind(row.get("kind")) == "常青型" and not force:
        last_q = _quarter(row.get("last_eval_date"))
        cur_q = _quarter(ds)
        if last_q is not None and last_q == cur_q:
            reg.update(strategy_id, **eval_upd)
            res["action"] = "skip_evergreen"
            return res
    reg.update(strategy_id, **eval_upd)
    ex60 = m.get("rolling_excess_60d", row.get("rolling_excess_60d"))
    ex120 = m.get("rolling_excess_120d", None)
    dd = m.get("drawdown", row.get("drawdown"))
    ic_neg = int(m.get("ic_negative_periods", 0) or 0)
    ex60v = float(ex60) if ex60 is not None and np.isfinite(ex60) else None

    # 1) 回撤超限：直接退休（online / warning 均适用）
    if dd is not None and np.isfinite(dd) and float(dd) >= float(p["retire_drawdown"]):
        reason = f"回撤 {float(dd):.2%} ≥ 上限 {float(p['retire_drawdown']):.2%}"
        row2 = transition(reg, strategy_id, "retired", reason=reason, cfg=cfg, actor=actor)
        res.update({"to": row2["status"], "action": "retired", "reason": reason})
        return res
    if frm == "online":
        warn_cond = (ex60v is not None and ex60v < 0) or (ic_neg >= int(p["warn_ic_periods"]))
        if warn_cond:
            reason = f"滚动 {p['warn_window']} 日超额 {ex60v if ex60v is not None else float('nan'):.2%} / IC 连续负 {ic_neg} 期 → 预警降权"
            row2 = transition(reg, strategy_id, "warning", reason=reason, cfg=cfg, actor=actor)
            res.update({"to": row2["status"], "action": "warning", "reason": reason})
        return res
    # frm == "warning"
    ex120v = float(ex120) if ex120 is not None and np.isfinite(ex120) else None
    if ex120v is not None and ex120v < 0:
        reason = f"滚动 {p['retire_window']} 日超额 {ex120v:.2%} 仍为负 → 退役"
        row2 = transition(reg, strategy_id, "retired", reason=reason, cfg=cfg, actor=actor)
        res.update({"to": row2["status"], "action": "retired", "reason": reason})
        return res
    if ex60v is not None and ex60v > 0 and ic_neg == 0 and (ex120v is None or ex120v >= 0):
        reason = f"滚动 {p['warn_window']} 日超额转正 {ex60v:.2%} → 恢复在线"
        row2 = transition(reg, strategy_id, "online", reason=reason, cfg=cfg, actor=actor)
        res.update({"to": row2["status"], "action": "recovered", "reason": reason})
        return res
    res["action"] = "hold_warning"
    return res


def evaluate_all(reg: StrategyRegistry, date, metrics_by_strategy: dict | None = None,
                 series_by_strategy: dict | None = None, cfg: dict | None = None,
                 force: bool = False, actor: str = "lifecycle") -> pd.DataFrame:
    """每日/每周体检入口：对所有 online/warning 策略跑 evaluate_strategy。

    metrics_by_strategy: {sid: metrics dict}；series_by_strategy: {sid: {"excess": Series, "equity": Series, "ic": Series}}。
    """
    p = lifecycle_params(cfg)
    metrics_by_strategy = metrics_by_strategy or {}
    series_by_strategy = series_by_strategy or {}
    rows = []
    for _, r in reg.list().iterrows():
        sid = r["strategy_id"]
        if r["status"] not in ("online", "warning"):
            continue
        m = dict(metrics_by_strategy.get(sid, {}))
        if sid in series_by_strategy:
            ser = series_by_strategy[sid]
            m_series = compute_metrics_from_series(ser.get("excess"), ser.get("equity"),
                                                   window60=int(p["warn_window"]), window120=int(p["retire_window"]),
                                                   ic=ser.get("ic"))
            m = {**m_series, **{k: v for k, v in m.items() if v is not None}}
        rows.append(evaluate_strategy(reg, sid, date, metrics=m, cfg=cfg, force=force, actor=actor))
    return pd.DataFrame(rows, columns=["strategy_id", "from", "to", "action", "reason"])


def online_ids(reg: StrategyRegistry) -> list[str]:
    """当前在线策略 id 列表（供信号/研究/自动流水线使用）。"""
    return list(reg.list(status="online")["strategy_id"])


# ---------------------------------------------------------------------------
# CLI: liang strategies list / show <id>
# ---------------------------------------------------------------------------
def cmd_strategies(args) -> int:
    cfg = args.cfg
    reg = StrategyRegistry(cfg)
    action = getattr(args, "action", None) or "list"
    if action == "list":
        df = reg.list(status=getattr(args, "status", None))
        if len(df) == 0:
            print("[strategies] 注册表为空（尚无策略登记）")
            return 0
        cols = ["strategy_id", "name", "kind", "holding_type", "status", "weight", "last_eval_date",
                "rolling_ic_60d", "rolling_excess_60d", "drawdown", "retire_reason"]
        print(df[cols].to_string(index=False))
        return 0
    if action == "show":
        sid = args.strategy_id
        row = reg.get(sid)
        if row is None:
            print(f"[strategies] 未找到策略 {sid}")
            return 1
        for k, v in row.items():
            print(f"{k}: {v}")
        ev = reg.events(sid)
        if len(ev):
            print("\n事件记录：")
            print(ev[["ts", "from_status", "to_status", "reason", "actor"]].to_string(index=False))
        return 0
    print(f"[strategies] 未知子命令 {action}")
    return 1