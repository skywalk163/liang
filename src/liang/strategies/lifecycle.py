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
    # T-1286：paper → online 自动晋级总开关（默认允许；关闭时 evaluate_paper_promotions 不执行）
    "auto_promote_paper": True,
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
# paper → online 自动晋级（T-1286）
# ---------------------------------------------------------------------------
PROMOTION_COLS = ["strategy_id", "action", "promoted", "paper_days", "corr", "stress_passed", "reasons",
                  "paper_days_note", "corr_note", "stress_note", "corr_detail", "stress_detail", "spec_kind"]


def _norm_daily_lifecycle(daily: pd.DataFrame | None) -> pd.DataFrame | None:
    if daily is None or not isinstance(daily, pd.DataFrame) or len(daily) == 0 or "date" not in daily.columns:
        return None
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce").dt.normalize()
    d = d[d["date"].notna()]
    if len(d) and "code" in d.columns:
        d["code"] = d["code"].astype(str).str.zfill(6)
    return d if len(d) else None


def _load_daily_lifecycle(cfg: dict | None) -> pd.DataFrame | None:
    if not cfg:
        return None
    try:
        from ..data import store
        return _norm_daily_lifecycle(store.read_daily(cfg))
    except Exception:  # noqa: BLE001
        return None


def _paper_entry(reg: StrategyRegistry, sid: str):
    """最近一次进入 paper 的日期与说明。返回 (Timestamp | None, note)。"""
    try:
        ev = reg.events(sid)
    except Exception as e:  # noqa: BLE001
        return None, f"读取事件失败：{e}"
    if ev is None or len(ev) == 0 or "to_status" not in ev.columns:
        return None, "缺少策略事件记录"
    sub = ev[ev["to_status"].astype(str) == "paper"]
    if len(sub) == 0:
        return None, "缺少进入 paper 的事件记录"
    try:
        if "seq" in sub.columns:
            sub = sub.sort_values("seq")
        ts = sub.iloc[-1].get("ts")
        return pd.Timestamp(ts).normalize(), ""
    except Exception:  # noqa: BLE001
        return None, "进入 paper 事件时间无法解析"


def _stress_eval(cfg: dict, daily_use: pd.DataFrame, score_fn, windows=None, stress_fn=None,
                 mdd_limit: float | None = None, min_days: int = 10) -> tuple[bool | None, str, dict]:
    """压力区间检查。返回 (passed | None, note, detail)；数据未覆盖任何区间视为未通过。"""
    detail: dict = {}
    if stress_fn is not None:
        try:
            out = stress_fn(cfg, daily_use, score_fn)
        except Exception as e:  # noqa: BLE001
            return None, f"压力检查异常：{type(e).__name__}: {e}", {"error": str(e)}
        if isinstance(out, (bool, np.bool_)):
            return bool(out), ("压力检查通过（注入）" if out else "压力检查未通过（注入）"), {"injected": True}
        summary = None
        if isinstance(out, tuple) and len(out) == 2:
            _tab, summary = out
        elif isinstance(out, dict):
            summary = out
        if not isinstance(summary, dict):
            return None, "压力函数返回格式无法识别（应为 (df, summary) / summary dict / bool）", {}
        n_cov = summary.get("n_covered")
        n_win = summary.get("n_windows")
        if n_cov is not None and int(n_cov) <= 0:
            detail = {"n_windows": n_win, "n_covered": int(n_cov), "all_passed": False}
            return False, f"压力区间未覆盖任何窗口（0/{n_win if n_win is not None else '?'}）", detail
        if "all_passed" in summary:
            passed = bool(summary.get("all_passed"))
        elif "covered_passed" in summary:
            passed = bool(summary.get("covered_passed")) and (n_cov is None or int(n_cov) > 0)
        else:
            return None, "压力结果缺少 all_passed/covered_passed，无法判断", {}
        detail = {"n_windows": n_win, "n_covered": n_cov, "all_passed": passed,
                  "max_mdd": summary.get("max_mdd"), "mdd_limit": summary.get("mdd_limit")}
        if not passed:
            return False, (f"压力区间未通过（覆盖 {n_cov if n_cov is not None else '?'}/"
                           f"{n_win if n_win is not None else '?'}）"), detail
        return True, (f"压力区间通过（覆盖 {n_cov if n_cov is not None else '?'}/"
                      f"{n_win if n_win is not None else '?'}）"), detail
    # 默认：复用 portfolio.stress.stress_test
    try:
        from ..portfolio import stress as ST
        wins = list(windows) if windows is not None else list(ST.STRESS_WINDOWS)
        limit = float(mdd_limit if mdd_limit is not None else ST.STRESS_MDD_LIMIT)
        try:
            _tab, summary = ST.stress_test(cfg, daily_use, score_fn, windows=wins,
                                           min_days=int(min_days), mdd_limit=limit)
        except Exception as e:  # noqa: BLE001
            return None, f"压力检查异常：{type(e).__name__}: {e}", {"error": str(e)}
    except Exception as e:  # noqa: BLE001
        return None, f"压力模块不可用：{type(e).__name__}: {e}", {"error": str(e)}
    n_cov = int(summary.get("n_covered", 0) or 0)
    n_win = int(summary.get("n_windows", len(wins)) or 0)
    passed = bool(summary.get("all_passed")) and n_cov > 0 and n_cov == n_win
    detail = {"n_windows": n_win, "n_covered": n_cov, "all_passed": passed,
              "max_mdd": summary.get("max_mdd"), "mdd_limit": limit}
    if n_cov == 0:
        return False, f"压力区间未覆盖任何窗口（0/{n_win}），未通过", detail
    if not passed:
        mm = summary.get("max_mdd")
        mm_txt = f"{float(mm):.2%}" if mm is not None and np.isfinite(mm) else "—"
        return False, f"压力区间未通过（覆盖 {n_cov}/{n_win}，最大回撤 {mm_txt} ≥ {limit:.0%} 或未全部通过）", detail
    return True, f"压力区间通过（覆盖 {n_cov}/{n_win}）", detail


def _corr_eval(cfg: dict, reg: StrategyRegistry, daily_use: pd.DataFrame, target_ts: pd.Timestamp,
               cand_fn, online_ids: list[str], window_days: int = 60,
               min_days: int = 10) -> tuple[float | None, str, dict]:
    """候选 spec 得分与各在线策略 spec 得分的截面相关性均值，取最大。

    返回 (corr, note, detail)。无在线策略 → 0.0 通过并留痕（冷启动）；有在线但无法计算 → None（数据不足）。
    """
    if not online_ids:
        return 0.0, "无在线策略，冷启动按相关性 0.0 通过", {}
    try:
        from . import scoring as SC
    except Exception as e:  # noqa: BLE001
        return None, f"scoring 不可用：{e}", {}
    dates = sorted(pd.DatetimeIndex(daily_use["date"].unique()))
    days = [d for d in dates if d <= target_ts][-int(max(1, window_days)):]
    detail: dict = {}
    max_corr: float | None = None
    notes: list[str] = []
    for oid in online_ids:
        spec_o = None
        try:
            spec_o = reg.get_spec(oid)
        except Exception as e:  # noqa: BLE001
            detail[oid] = {"corr": None, "reason": f"读取 spec 失败：{e}"}
            notes.append(f"{oid}=读取 spec 失败")
            continue
        if spec_o is None:
            detail[oid] = {"corr": None, "reason": "在线策略未设置 spec"}
            notes.append(f"{oid}=无 spec")
            continue
        fn_o, reason = SC.build_score_fn(cfg, daily_use, spec_o)
        if fn_o is None:
            detail[oid] = {"corr": None, "reason": reason}
            notes.append(f"{oid}={reason}")
            continue
        per_day: list[float] = []
        for d in days:
            try:
                a = cand_fn(d)
                b = fn_o(d)
            except Exception:  # noqa: BLE001
                continue
            if not isinstance(a, pd.Series) or not isinstance(b, pd.Series) or not len(a) or not len(b):
                continue
            common = a.index.intersection(b.index)
            if len(common) < 3:
                continue
            av = pd.Series(a.reindex(common), dtype=float)
            bv = pd.Series(b.reindex(common), dtype=float)
            if not np.isfinite(av).all() or not np.isfinite(bv).all():
                m = np.isfinite(av) & np.isfinite(bv)
                av, bv = av[m], bv[m]
                if len(av) < 3:
                    continue
            if float(av.std()) == 0.0 or float(bv.std()) == 0.0:
                continue
            c = float(np.corrcoef(av.to_numpy(), bv.to_numpy())[0, 1])
            if np.isfinite(c):
                per_day.append(c)
        if len(per_day) < int(min_days):
            detail[oid] = {"corr": None, "n_days": len(per_day), "reason": f"共同有效交易日 {len(per_day)} < {min_days}"}
            notes.append(f"{oid}=共同有效交易日 {len(per_day)}<{min_days}")
            continue
        cm = float(np.mean(per_day))
        detail[oid] = {"corr": cm, "n_days": len(per_day)}
        max_corr = cm if max_corr is None or cm > max_corr else max_corr
    if max_corr is None:
        return None, "与在线策略相关性无法计算（" + "；".join(notes) + "）", detail
    return max_corr, "", detail


def evaluate_paper_promotions(cfg: dict, reg: StrategyRegistry, daily: pd.DataFrame | None = None,
                              now=None, dry_run: bool = False, windows=None, stress_fn=None,
                              min_days: int | None = None) -> pd.DataFrame:
    """paper → online 自动晋级评估（T-1286）。

    只处理 ``status=="paper"`` 策略；观察期用「最近一次进入 paper 的日期（含）到目标日」的**交易日数**，
    压力检查优先复用 ``portfolio.stress.stress_test``（可用 cfg.lifecycle.stress_fn / stress_windows 注入），
    相关性取与在线策略 spec 得分的共同交易日截面相关均值最大值；无在线策略时按 0.0 通过并留痕。
    通过者（非 dry_run）调 ``transition(..., actor="auto")`` 并记事件；dry_run 只返回计划不改状态。
    返回 DataFrame，列见 ``PROMOTION_COLS``；异常按单策略隔离。
    """
    p = lifecycle_params(cfg)
    lc = (cfg.get("lifecycle", {}) or {}) if isinstance(cfg, dict) else {}
    cols = list(PROMOTION_COLS)
    if not bool(lc.get("auto_promote_paper", p.get("auto_promote_paper", True))):
        rows = []
        try:
            papers = reg.list(status="paper")
        except Exception:  # noqa: BLE001
            papers = pd.DataFrame()
        for _, r in papers.iterrows():
            rows.append({"strategy_id": str(r["strategy_id"]), "action": "disabled", "promoted": False,
                         "paper_days": None, "corr": None, "stress_passed": None,
                         "reasons": "自动晋级已关闭（lifecycle.auto_promote_paper=false）",
                         "paper_days_note": "", "corr_note": "", "stress_note": "",
                         "corr_detail": {}, "stress_detail": {}, "spec_kind": ""})
        df = pd.DataFrame(rows, columns=cols)
        df.attrs["auto_promote_disabled"] = True
        return df

    d_norm = _norm_daily_lifecycle(daily) if daily is not None else None
    if d_norm is None:
        d_norm = _load_daily_lifecycle(cfg)
    trading_dates = sorted(pd.DatetimeIndex(d_norm["date"].unique())) if d_norm is not None else []
    if now is not None:
        try:
            target_ts = pd.Timestamp(now).normalize()
        except Exception:  # noqa: BLE001
            target_ts = None
    else:
        target_ts = trading_dates[-1] if trading_dates else None
    daily_use = d_norm[d_norm["date"] <= target_ts].copy() if (d_norm is not None and target_ts is not None) else None

    # cfg 覆盖项（测试可注入）
    wins = windows if windows is not None else (lc.get("stress_windows") or lc.get("promotion_stress_windows"))
    sfn = stress_fn if stress_fn is not None else lc.get("stress_fn")
    if not callable(sfn):
        sfn = None
    mdd_limit = lc.get("stress_mdd_limit", None)
    s_min_days = int(lc.get("stress_min_days", 10) if min_days is None else min_days)
    corr_window = int(lc.get("promotion_corr_window", 60))
    corr_min_days = int(lc.get("promotion_min_corr_days", 10))
    observe_days = float(p["paper_observe_days"])
    max_online = int(p["max_online_strategies"])
    max_corr = float(p["max_corr_with_online"])

    try:
        papers_df = reg.list(status="paper")
    except Exception as e:  # noqa: BLE001
        df = pd.DataFrame([], columns=cols)
        df.attrs["error"] = f"读取 paper 策略失败：{e}"
        return df
    try:
        online_list = online_ids(reg)
    except Exception:  # noqa: BLE001
        online_list = []
    rows: list[dict] = []
    sim_online = reg.count("online") if len(papers_df) else 0
    for _, rrow in papers_df.iterrows():
        sid = str(rrow["strategy_id"])
        rec = {"strategy_id": sid, "action": "hold", "promoted": False, "paper_days": None, "corr": None,
               "stress_passed": None, "reasons": "", "paper_days_note": "", "corr_note": "",
               "stress_note": "", "corr_detail": {}, "stress_detail": {}, "spec_kind": ""}
        extra_block: list[str] = []
        try:
            # 1) 观察期：进入 paper 日（含）到目标日的交易日数
            entry_ts, entry_note = _paper_entry(reg, sid)
            rec["paper_days_note"] = entry_note
            if entry_ts is None:
                paper_days = None
                extra_block.append(entry_note)
            elif target_ts is None or not trading_dates:
                paper_days = None
                rec["paper_days_note"] = "无法计算观察期交易日数（无目标交易日/本地日线）"
                extra_block.append(rec["paper_days_note"])
            elif target_ts < entry_ts:
                paper_days = 0
                rec["paper_days_note"] = f"目标日 {target_ts.date()} 早于进入 paper 日期 {entry_ts.date()}"
            else:
                paper_days = int(sum(1 for d in trading_dates if entry_ts <= d <= target_ts))
            rec["paper_days"] = paper_days
            if d_norm is None:
                extra_block.append("无可用日线数据，无法评估压力与相关性")

            # 2) spec & 打分函数
            spec = None
            try:
                spec = reg.get_spec(sid)
            except Exception as e:  # noqa: BLE001
                spec = None
                extra_block.append(f"读取策略 spec 失败：{e}")
            fn = None
            if spec is None:
                extra_block.append("缺少策略 spec，无法评估压力/相关性")
            else:
                rec["spec_kind"] = str(spec.get("kind") or "") if isinstance(spec, dict) else ""
                try:
                    from . import scoring as SC
                    fn, sreason = SC.build_score_fn(cfg, daily_use, spec) if daily_use is not None else (None, "无可用日线")
                except Exception as e:  # noqa: BLE001
                    fn, sreason = None, f"scoring 异常：{e}"
                if fn is None:
                    extra_block.append(f"策略 spec 不可用/降级：{sreason}")

            # 3) 压力检查
            stress_passed = None
            stress_note = ""
            if fn is not None and daily_use is not None:
                stress_passed, stress_note, sdetail = _stress_eval(
                    cfg, daily_use, fn, windows=wins, stress_fn=sfn, mdd_limit=mdd_limit, min_days=s_min_days)
                rec["stress_detail"] = sdetail
            elif daily_use is None:
                stress_note = "无可用日线，未执行压力检查"
            else:
                stress_note = "缺少可用策略 spec，未执行压力检查"
            rec["stress_passed"] = stress_passed
            rec["stress_note"] = stress_note

            # 4) 相关性
            if fn is not None and daily_use is not None and target_ts is not None:
                corr, corr_note, cdetail = _corr_eval(cfg, reg, daily_use, target_ts, fn, online_list,
                                                      window_days=corr_window, min_days=corr_min_days)
                rec["corr_detail"] = cdetail
            else:
                corr, corr_note = None, ("无可用日线，未计算相关性" if daily_use is None
                                         else "缺少可用策略 spec，未计算相关性")
            rec["corr"] = corr
            rec["corr_note"] = corr_note

            # 5) 门槛汇总
            check_ok, check_reasons = check_promotion(reg, sid, paper_days=paper_days,
                                                      corr_with_online=corr, stress_passed=stress_passed, cfg=cfg)
            reasons_all: list[str] = []
            for x in list(extra_block) + list(check_reasons):
                if x and x not in reasons_all:
                    reasons_all.append(x)
            ok = bool(check_ok) and not extra_block
            if ok and dry_run and sim_online >= max_online:
                ok = False
                cap_msg = f"在线策略数已达上限 {max_online}"
                if cap_msg not in reasons_all:
                    reasons_all.append(cap_msg)
            if ok and not dry_run and reg.count("online") >= max_online:
                ok = False
                cap_msg = f"在线策略数已达上限 {max_online}"
                if cap_msg not in reasons_all:
                    reasons_all.append(cap_msg)

            if not ok:
                rec["action"] = "hold"
                rec["reasons"] = "；".join(reasons_all) if reasons_all else "未通过晋级门槛"
            elif dry_run:
                rec["action"] = "would_promote"
                rec["promoted"] = False
                rec["reasons"] = ""
                sim_online += 1
            else:
                reason_txt = (f"自动晋级 online（T-1286）：观察 {paper_days} 交易日、压力通过、"
                              f"与在线最大相关 {float(corr):.3f}" if corr is not None
                              else f"自动晋级 online（T-1286）：观察 {paper_days} 交易日")
                row2 = transition(reg, sid, "online", reason=reason_txt, actor="auto", cfg=cfg,
                                  paper_days=paper_days, corr_with_online=corr, stress_passed=stress_passed)
                rec["action"] = "promoted"
                rec["promoted"] = True
                rec["reasons"] = ""
                rec["weight_after"] = float(row2.get("weight") or 0.0)
        except Exception as e:  # noqa: BLE001 单策略隔离
            rec["action"] = "error"
            rec["promoted"] = False
            rec["reasons"] = f"评估/晋级异常：{type(e).__name__}: {e}"
        rows.append(rec)
    extra_cols = ["weight_after"] if any("weight_after" in x for x in rows) else []
    df = pd.DataFrame(rows, columns=cols + extra_cols)
    return df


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