"""前向纸面测试统计判决器（T-1226）。

把虚拟盘的“模拟运行”升级为有统计判决力的验证环节：用虚拟盘已实现的日收益/净值轨迹，
对比回测阶段建立的统计预期（夏普、最大回撤等），判断样本外表现是否统计显著劣化。

原则：
- 只使用截至 as_of（缺省为数据最后一天）的数据，禁止未来函数；
- 样本不足返回 ``insufficient``，不把正常波动误判为失败；
- 纯函数、无网络、无 IO、不接实盘、不产生真实委托；
- 输出全部为 JSON 可序列化的 Python 原生类型。

配置可放在 ``cfg["paper"]["forward_verdict"]``，也可直接以关键字参数覆盖。
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import pandas as pd

TRADING_DAYS = 252

STATUS_INSUFFICIENT = "insufficient"
STATUS_OK = "ok"
STATUS_WATCH = "watch"
STATUS_REVIEW = "review"
STATUS_DOWNGRADE = "downgrade"

# 默认统计边界（可配置）
DEFAULT_PARAMS: dict[str, Any] = {
    "min_days": 20,              # 最少收益样本数
    "rolling_window": 20,        # 滚动夏普窗口（交易日）
    "confidence": 0.95,          # 置信区间水平（正态近似）
    "watch_gap": 0.10,           # 夏普低于预期的观察阈值（年化）
    "review_gap": 0.25,          # 夏普低于预期的待复核阈值（年化）
    "downgrade_gap": 0.50,       # 夏普低于预期的降级阈值（年化）
    "mdd_tolerance": 0.05,       # 最大回撤相对预期额外容忍度（绝对百分点）
    "mdd_downgrade_extra": 0.05, # 超过容忍度后再超此值 -> 降级
    "default_expected_sharpe": 0.0,
    "default_expected_max_drawdown": 0.15,
}


def verdict_params(cfg: Mapping | None = None) -> dict[str, Any]:
    """读取并合并默认参数（cfg["paper"]["forward_verdict"]）。"""
    p = dict(DEFAULT_PARAMS)
    if isinstance(cfg, Mapping):
        raw = ((cfg.get("paper") or {}).get("forward_verdict") or {})
        if isinstance(raw, Mapping):
            for k in list(p):
                if k in raw and raw[k] is not None:
                    p[k] = raw[k]
    return p


def _z_value(confidence: float) -> float:
    """常用置信水平的正态双侧临界值（避免引入 scipy）。"""
    c = float(confidence)
    if c >= 0.995:
        return 2.807
    if c >= 0.99:
        return 2.576
    if c >= 0.975:
        return 2.24
    if c >= 0.95:
        return 1.96
    if c >= 0.90:
        return 1.645
    if c >= 0.80:
        return 1.282
    return 1.96


def _norm_equity(equity: pd.Series | pd.DataFrame | None, as_of: Any = None) -> pd.Series:
    """把 Ledger/reconcile 风格的净值结构转成按日期排序的 float Series。"""
    if equity is None:
        return pd.Series(dtype=float)
    if isinstance(equity, pd.DataFrame):
        df = equity.copy()
        col = "equity" if "equity" in df.columns else ("nav" if "nav" in df.columns else None)
        if col is None:
            return pd.Series(dtype=float)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"]).dt.normalize()
            if as_of is not None:
                df = df[df["date"] <= pd.Timestamp(as_of).normalize()]
            df = df.sort_values("date").drop_duplicates("date", keep="last")
            s = pd.Series(pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float),
                          index=pd.DatetimeIndex(df["date"]), name="equity")
        else:
            s = pd.to_numeric(df[col], errors="coerce").astype(float)
    else:
        s = pd.Series(equity, dtype=float)
    # 若索引可解析为日期且提供 as_of，则截断到 as_of
    if not isinstance(s.index, pd.RangeIndex):
        try:
            idx = pd.to_datetime(s.index).normalize()
            s = pd.Series(s.to_numpy(dtype=float), index=idx)
            if as_of is not None:
                s = s[s.index <= pd.Timestamp(as_of).normalize()]
            s = s.sort_index(kind="mergesort")
        except Exception:  # noqa: BLE001
            pass
    s = pd.to_numeric(s, errors="coerce").astype(float)
    s = s[np.isfinite(s) & (s > 0)]
    return s.dropna()


def _norm_returns(returns: pd.Series | pd.DataFrame | None, as_of: Any = None) -> pd.Series:
    if returns is None:
        return pd.Series(dtype=float)
    if isinstance(returns, pd.DataFrame):
        df = returns.copy()
        col = "ret" if "ret" in df.columns else ("return" if "return" in df.columns else None)
        if col is None:
            return pd.Series(dtype=float)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"]).dt.normalize()
            if as_of is not None:
                df = df[df["date"] <= pd.Timestamp(as_of).normalize()]
            df = df.sort_values("date").drop_duplicates("date", keep="last")
            s = pd.Series(pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float),
                          index=pd.DatetimeIndex(df["date"]), name="ret")
        else:
            s = pd.to_numeric(df[col], errors="coerce").astype(float)
    else:
        s = pd.Series(returns, dtype=float)
    if not isinstance(s.index, pd.RangeIndex):
        try:
            idx = pd.to_datetime(s.index).normalize()
            s = pd.Series(s.to_numpy(dtype=float), index=idx)
            if as_of is not None:
                s = s[s.index <= pd.Timestamp(as_of).normalize()]
            s = s.sort_index(kind="mergesort")
        except Exception:  # noqa: BLE001
            pass
    s = pd.to_numeric(s, errors="coerce").astype(float)
    return s.replace([np.inf, -np.inf], np.nan).dropna()


def max_drawdown(equity: pd.Series | pd.DataFrame | None) -> float:
    """最大回撤（正数，例如 0.12 表示 12%）。"""
    s = _norm_equity(equity)
    if len(s) == 0:
        return float("nan")
    peak = s.cummax()
    dd = 1.0 - s / peak
    return float(dd.max()) if len(dd) else float("nan")


def _annualized_sharpe(r: pd.Series) -> float:
    r = pd.Series(r, dtype=float).dropna()
    if len(r) < 2:
        return float("nan")
    sd = float(r.std(ddof=1))
    if not np.isfinite(sd) or sd <= 0:
        return float("nan")
    return float(r.mean() / sd * math.sqrt(TRADING_DAYS))


def _resolve_expected(expected: Mapping | None, expected_sharpe: float | None,
                      expected_max_drawdown: float | None,
                      backtest_equity: Any, backtest_returns: Any,
                      params: Mapping) -> tuple[float, float, str]:
    """解析回测预期：显式参数 > expected dict > 回测净值/收益序列 > 默认边界。"""
    exp: Mapping = expected or {}
    es = expected_sharpe
    em = expected_max_drawdown
    src = "explicit"
    if es is None:
        es = exp.get("sharpe", exp.get("expected_sharpe"))
    if em is None:
        em = exp.get("max_drawdown", exp.get("expected_max_drawdown"))
    bt_r = _norm_returns(backtest_returns) if backtest_returns is not None else pd.Series(dtype=float)
    if backtest_equity is not None:
        be = _norm_equity(backtest_equity)
        if len(be) >= 2:
            bt_r = be.pct_change().dropna()
            if es is None:
                es = _annualized_sharpe(bt_r)
            if em is None:
                em = max_drawdown(be)
            src = "backtest_equity"
    elif len(bt_r) >= 2:
        if es is None:
            es = _annualized_sharpe(bt_r)
        if em is None:
            w = (1.0 + bt_r.fillna(0.0)).cumprod()
            em = max_drawdown(w)
        src = "backtest_returns"
    if es is None:
        es = params.get("default_expected_sharpe", 0.0)
        src = "default"
    if em is None:
        em = params.get("default_expected_max_drawdown", 0.15)
        if src == "default":
            src = "default"
    return float(es), float(em), str(src)


def _rolling_sharpe_stats(r: pd.Series, window: int, confidence: float) -> dict[str, Any]:
    """滚动夏普分布与均值置信区间（正态近似；样本不足时返回 NaN 并降低 n_rolling）。"""
    n = len(r)
    w = max(2, min(int(window), n))
    if n < w:
        return {"rolling_mean": float("nan"), "rolling_std": float("nan"),
                "ci_low": float("nan"), "ci_high": float("nan"), "n_rolling": 0}
    vals = []
    arr = r.to_numpy(dtype=float)
    for i in range(w, n + 1):
        seg = arr[i - w:i]
        sd = float(np.std(seg, ddof=1))
        if sd > 0 and np.isfinite(sd):
            vals.append(float(np.mean(seg) / sd * math.sqrt(TRADING_DAYS)))
    if not vals:
        return {"rolling_mean": float("nan"), "rolling_std": float("nan"),
                "ci_low": float("nan"), "ci_high": float("nan"), "n_rolling": 0}
    v = np.asarray(vals, dtype=float)
    mean = float(v.mean())
    n_roll = int(len(v))
    z = _z_value(confidence)
    if n_roll >= 2:
        std = float(v.std(ddof=1))
        se = std / math.sqrt(n_roll)
    else:
        std = 0.0
        # 单个窗口时用日收益夏普的近似标准误（Lo 2002 简化）
        seg = arr[-w:]
        sr_d = float(np.mean(seg) / np.std(seg, ddof=1)) if np.std(seg, ddof=1) > 0 else 0.0
        se = math.sqrt((1.0 + 0.5 * sr_d * sr_d) / max(w, 1)) * math.sqrt(TRADING_DAYS)
    return {"rolling_mean": mean, "rolling_std": std,
            "ci_low": mean - z * se, "ci_high": mean + z * se, "n_rolling": n_roll}


def evaluate_forward_verdict(
    equity: pd.Series | pd.DataFrame | None = None,
    *,
    returns: pd.Series | pd.DataFrame | None = None,
    expected: Mapping | None = None,
    expected_sharpe: float | None = None,
    expected_max_drawdown: float | None = None,
    backtest_equity: pd.Series | pd.DataFrame | None = None,
    backtest_returns: pd.Series | pd.DataFrame | None = None,
    cfg: Mapping | None = None,
    as_of: Any = None,
    **overrides: Any,
) -> dict[str, Any]:
    """评估虚拟盘前向轨迹是否仍落在回测建立的统计包络内。

    参数（任选其一提供实际轨迹）：
      - ``equity``：虚拟盘日净值（Series 或含 date/equity 的 DataFrame）；
      - ``returns``：虚拟盘日收益序列。
    预期（优先级从高到低）：显式 ``expected_sharpe`` / ``expected_max_drawdown`` >
    ``expected`` dict > ``backtest_equity`` / ``backtest_returns`` 推导 > 参数默认值。

    返回 dict 字段包括 ``status``（insufficient/ok/watch/review/downgrade）、
    ``sample_days``、``sharpe``、``rolling_sharpe_mean/std/ci_low/ci_high``、
    ``expected_sharpe``、``sharpe_gap``、``max_drawdown``、``expected_max_drawdown``、
    ``mdd_limit``、``reasons``/``reason``、``params``。
    """
    p = verdict_params(cfg)
    for k, v in (overrides or {}).items():
        if v is not None and k in p:
            p[k] = v
    if returns is None and equity is not None:
        eq = _norm_equity(equity, as_of=as_of)
        ret = eq.pct_change().dropna() if len(eq) >= 2 else pd.Series(dtype=float)
    else:
        ret = _norm_returns(returns, as_of=as_of)
        eq = _norm_equity(equity, as_of=as_of) if equity is not None else pd.Series(dtype=float)
    # 如果给了 returns 但没有 equity，用收益重建净值用于回撤
    if len(eq) == 0 and len(ret) >= 2:
        eq = (1.0 + ret.fillna(0.0)).cumprod()
    sample_days = int(len(ret))
    es, em, es_src = _resolve_expected(expected, expected_sharpe, expected_max_drawdown,
                                       backtest_equity, backtest_returns, p)
    min_days = int(p.get("min_days", 20))
    mdd_limit = float(em) + float(p.get("mdd_tolerance", 0.05))
    base: dict[str, Any] = {
        "status": STATUS_INSUFFICIENT,
        "verdict": STATUS_INSUFFICIENT,
        "sample_days": sample_days,
        "days": sample_days,
        "sharpe": float("nan"),
        "expected_sharpe": float(es),
        "expected_max_drawdown": float(em),
        "expected_source": es_src,
        "sharpe_gap": float("nan"),
        "rolling_sharpe_mean": float("nan"),
        "rolling_sharpe_std": float("nan"),
        "rolling_sharpe_ci_low": float("nan"),
        "rolling_sharpe_ci_high": float("nan"),
        "n_rolling": 0,
        "max_drawdown": max_drawdown(eq) if len(eq) else float("nan"),
        "mdd_limit": mdd_limit,
        "mdd_breach": False,
        "mdd_severe": False,
        "significant_worse": False,
        "reasons": [],
        "reason": "",
        "params": {k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
                   for k, v in p.items()},
        "as_of": _as_of_str(ret, eq, as_of),
    }
    if sample_days < min_days or sample_days < 2:
        msg = f"样本不足（{sample_days} 个收益日 < 最少 {min_days} 日），暂不判决，继续纸面观察"
        base["reasons"] = [msg]
        base["reason"] = msg
        return base

    actual_sharpe = _annualized_sharpe(ret)
    rs = _rolling_sharpe_stats(ret, int(p.get("rolling_window", 20)), float(p.get("confidence", 0.95)))
    actual_mdd = float(base["max_drawdown"]) if np.isfinite(base["max_drawdown"]) else float("nan")
    if not np.isfinite(actual_sharpe):
        msg = "实际收益序列波动为零或不可计算夏普，判决数据不足"
        base["reasons"] = [msg]
        base["reason"] = msg
        return base

    gap = float(es) - float(actual_sharpe)  # 正数=实际低于回测预期
    ci_high = rs["ci_high"]
    ci_low = rs["ci_low"]
    significant_worse = bool(np.isfinite(ci_high) and ci_high < float(es) - 1e-12)
    mdd_breach = bool(np.isfinite(actual_mdd) and actual_mdd > mdd_limit)
    mdd_severe = bool(np.isfinite(actual_mdd) and
                      actual_mdd > mdd_limit + float(p.get("mdd_downgrade_extra", 0.05)))

    reasons: list[str] = []
    watch_gap = float(p.get("watch_gap", 0.10))
    review_gap = float(p.get("review_gap", 0.25))
    downgrade_gap = float(p.get("downgrade_gap", 0.50))
    status = STATUS_OK
    if mdd_severe:
        status = STATUS_DOWNGRADE
        reasons.append(f"最大回撤 {actual_mdd:.2%} 显著超过容忍上限 {mdd_limit:.2%}（预期 {em:.2%}），触发降级")
    elif mdd_breach:
        status = STATUS_REVIEW
        reasons.append(f"最大回撤 {actual_mdd:.2%} 超过容忍上限 {mdd_limit:.2%}（预期 {em:.2%}），需待复核")
    if significant_worse and gap >= downgrade_gap:
        if status != STATUS_DOWNGRADE:
            status = STATUS_DOWNGRADE
        reasons.append(f"滚动夏普上界 {ci_high:.2f} 低于回测预期 {es:.2f}，且差距 {gap:.2f} ≥ 降级阈值 {downgrade_gap:.2f}")
    elif significant_worse or gap >= review_gap:
        if status in (STATUS_OK, STATUS_WATCH):
            status = STATUS_REVIEW
        reasons.append(f"实际夏普 {actual_sharpe:.2f} 低于回测预期 {es:.2f}（差距 {gap:.2f}，滚动夏普上界 {ci_high:.2f}），需待复核")
    elif gap >= watch_gap:
        if status == STATUS_OK:
            status = STATUS_WATCH
        reasons.append(f"实际夏普 {actual_sharpe:.2f} 略低于回测预期 {es:.2f}（差距 {gap:.2f}），进入观察")
    if not reasons:
        reasons.append(f"前向轨迹落在统计包络内：实际夏普 {actual_sharpe:.2f} vs 预期 {es:.2f}，最大回撤 {actual_mdd:.2%} ≤ 上限 {mdd_limit:.2%}")

    base.update({
        "status": status,
        "verdict": status,
        "sharpe": float(actual_sharpe),
        "sharpe_gap": float(gap),
        "rolling_sharpe_mean": float(rs["rolling_mean"]),
        "rolling_sharpe_std": float(rs["rolling_std"]),
        "rolling_sharpe_ci_low": float(ci_low),
        "rolling_sharpe_ci_high": float(ci_high),
        "n_rolling": int(rs["n_rolling"]),
        "max_drawdown": float(actual_mdd),
        "mdd_breach": mdd_breach,
        "mdd_severe": mdd_severe,
        "significant_worse": significant_worse,
        "reasons": reasons,
        "reason": "；".join(reasons),
    })
    return base


def _as_of_str(ret: pd.Series, eq: pd.Series, as_of: Any) -> str | None:
    if as_of is not None:
        try:
            return pd.Timestamp(as_of).strftime("%Y-%m-%d")
        except Exception:  # noqa: BLE001
            pass
    for s in (ret, eq):
        if len(s) and not isinstance(s.index, pd.RangeIndex):
            try:
                return pd.Timestamp(s.index[-1]).strftime("%Y-%m-%d")
            except Exception:  # noqa: BLE001
                pass
    return None


def format_verdict_markdown(v: Mapping[str, Any]) -> str:
    """把判决结果格式化为 Markdown 片段（日报/周报/CLI 复用）。"""
    st = str(v.get("status", STATUS_INSUFFICIENT))
    label = {"insufficient": "样本不足", "ok": "正常", "watch": "观察",
             "review": "待复核", "downgrade": "降级"}.get(st, st)
    lines = [f"- 前向判决：**{label}**（{st}）",
             f"- 样本日数：{v.get('sample_days', 0)}；实际夏普：{_fmt(v.get('sharpe'))}；"
             f"预期夏普：{_fmt(v.get('expected_sharpe'))}（差距 {_fmt(v.get('sharpe_gap'))}）",
             f"- 滚动夏普均值：{_fmt(v.get('rolling_sharpe_mean'))}，"
             f"置信区间 [{_fmt(v.get('rolling_sharpe_ci_low'))}, {_fmt(v.get('rolling_sharpe_ci_high'))}]",
             f"- 最大回撤：{_pct(v.get('max_drawdown'))}；容忍上限：{_pct(v.get('mdd_limit'))}"
             f"（预期 {_pct(v.get('expected_max_drawdown'))}）",
             f"- 原因：{v.get('reason', '')}"]
    return "\n".join(lines)


def _fmt(x: Any) -> str:
    try:
        f = float(x)
        return f"{f:.3f}" if np.isfinite(f) else "—"
    except Exception:  # noqa: BLE001
        return "—"


def _pct(x: Any) -> str:
    try:
        f = float(x)
        return f"{f:.2%}" if np.isfinite(f) else "—"
    except Exception:  # noqa: BLE001
        return "—"