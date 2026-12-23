"""阈值触发/事件驱动执行辅助：把日度打分面板转成每日触发事件。

设计：
  - 复用 strategies.filters 的滤波语义（Threshold/Persistence/Cooldown/FilterChain）；
  - trigger_fn(d) 只调用 <= d 的 score_fn，严格因果，返回当日事件表 code, side, score；
  - 默认链走增量状态机（O(交易日×股票数)，避免逐日重算整段面板）；
  - 不在信号日成交：由 BacktestEngine 把事件转成次日开盘 pending 单（T+1）。
"""
from __future__ import annotations

from typing import Callable

import pandas as pd

from .filters import (CooldownFilter, FilterChain, PersistenceFilter,
                      ThresholdFilter)
from ..regime.gate import RegimeGate


def _effective_filter_cfg(cfg: dict) -> dict:
    cfg = cfg or {}
    se = cfg.get("signal_engine", {}) or {}
    th = se.get("threshold", {}) or {}
    raw = dict(se.get("filter", {}) or {})
    for k in ("enter", "exit", "persistence_days", "persistence", "cooldown_days"):
        if k in se and k not in raw:
            raw[k] = se[k]
        if k in th and k not in raw:
            raw[k] = th[k]
    if "enter" not in raw and "min_score" in th:
        raw["enter"] = th["min_score"]
    if "exit" not in raw and "min_exit" in th:
        raw["exit"] = th["min_exit"]
    return {"signal_engine": {"filter": raw}}


def _trigger_params(cfg: dict) -> tuple[int, float | None, int]:
    se = (cfg or {}).get("signal_engine", {}) or {}
    th = se.get("threshold", {}) or {}
    max_new = int(se.get("max_new_per_day", th.get("max_new_per_day", 0)) or 0)
    min_score = th.get("min_score", se.get("min_score", None))
    min_score = None if min_score is None else float(min_score)
    cooldown_days = int(se.get("cooldown_days", th.get("cooldown_days", 0)) or 0)
    return max_new, min_score, cooldown_days


def _incremental_spec(filter_chain: FilterChain):
    """若 filter_chain 是内置 Threshold(+Persistence/+Cooldown) 顺序链，返回增量参数，否则 None。"""
    fs = list(getattr(filter_chain, "filters", []))
    if not fs or not isinstance(fs[0], ThresholdFilter):
        return None
    idx = 1
    thr = fs[0]
    enter = float(thr.params.get("enter", 0.5))
    exit_ = float(thr.params.get("exit", 0.2))
    persistence_days = 1
    cooldown_days = 0
    if idx < len(fs) and isinstance(fs[idx], PersistenceFilter):
        pf = fs[idx]
        persistence_days = max(1, int(pf.params.get("days", 2)))
        enter = float(pf.params.get("enter", enter))
        exit_ = float(pf.params.get("exit", exit_))
        idx += 1
    if idx < len(fs) and isinstance(fs[idx], CooldownFilter):
        cooldown_days = max(0, int(fs[idx].params.get("cooldown_days", 3)))
        idx += 1
    if idx != len(fs):
        return None
    return enter, exit_, persistence_days, cooldown_days


def make_threshold_trigger_fn(cfg: dict, daily: pd.DataFrame, score_fn: Callable,
                              filter_chain: FilterChain | None = None,
                              gate: RegimeGate | None = None,
                              regime_df: pd.DataFrame | None = None,
                              strategy_type: str | None = None,
                              strategy_id: str | None = None,
                              signal_source: str | None = None) -> Callable[[pd.Timestamp], pd.DataFrame]:
    """构造事件触发器：trigger_fn(d) -> DataFrame[code, side, score]（仅当日触发）。

    可选 regime 硬门控（默认 gate=None 时完全保持旧行为）：
    - 显式传入 `gate=RegimeGate(...)`，或
    - 在 cfg 的 `signal_engine.regime_gate` / 顶层 `regime_gate` 中启用并提供
      `regime_df`。
    被硬门控拒绝的触发事件不会进入返回结果（也不会改变持仓状态机）。
    """
    if daily is None or len(daily) == 0:
        raise ValueError("daily 不能为空")
    if gate is None:
        se_cfg = (cfg or {}).get("signal_engine", {}) or {}
        gate_cfg = se_cfg.get("regime_gate") or (cfg or {}).get("regime_gate")
        if isinstance(gate_cfg, dict) and bool(gate_cfg.get("enabled", True)) and regime_df is not None:
            gate = RegimeGate(gate_cfg, regime_df=regime_df)
    if gate is not None and regime_df is None:
        regime_df = getattr(gate, "regime_df", None)

    def _gate_allows(ts: pd.Timestamp, code: str, side: str, val: float) -> bool:
        if gate is None:
            return True
        dec = gate.check_event(
            ts, code, side, val, regime_df=regime_df,
            strategy_type=strategy_type, strategy_id=strategy_id,
            signal_source=signal_source,
        )
        return bool(dec.get("allowed", False))
    dts = pd.to_datetime(daily["date"]).dt.normalize()
    all_dates = sorted(dts.unique())
    max_new, min_score, cooldown_days = _trigger_params(cfg)
    if filter_chain is None:
        eff = _effective_filter_cfg(cfg)
        if cooldown_days > 0 and int(eff["signal_engine"]["filter"].get("cooldown_days", 0) or 0) <= 0:
            eff["signal_engine"]["filter"]["cooldown_days"] = cooldown_days
        filter_chain = FilterChain.from_cfg(eff)
    spec = _incremental_spec(filter_chain)

    result_cache: dict[pd.Timestamp, pd.DataFrame] = {}
    # 增量状态（spec 可用时）
    if spec is not None:
        enter, exit_, p_days, cd_days = spec
        holding: dict[str, bool] = {}
        streak: dict[str, int] = {}
        last_trigger: dict[tuple[str, str], int] = {}
        day_idx = -1
        processed_until: pd.Timestamp | None = None
        last_date_pos = {dt: i for i, dt in enumerate(all_dates)}
    else:
        scores_cache: dict[pd.Timestamp, pd.Series] = {}
        processed_until = None

    def _empty_result() -> pd.DataFrame:
        return pd.DataFrame(columns=["code", "side", "score"])

    def _finalize(rows: list[dict], ts: pd.Timestamp | None = None) -> pd.DataFrame:
        if not rows:
            return _empty_result()
        ev = pd.DataFrame(rows)
        if gate is not None:
            if ts is None:
                return _empty_result()
            ev = gate.filter_events(
                ts, ev, regime_df=regime_df, strategy_type=strategy_type,
                strategy_id=strategy_id, signal_source=signal_source,
            )
            if ev is None or len(ev) == 0:
                return _empty_result()
        ev = ev[ev["side"].isin(["buy", "sell"])]
        if len(ev) == 0:
            return _empty_result()
        ev["score"] = pd.to_numeric(ev["score"], errors="coerce").fillna(0.0).astype(float)
        if min_score is not None and len(ev):
            ev = ev[(ev["side"] == "sell") | (ev["score"] >= min_score)]
        if max_new > 0 and len(ev):
            buys = ev[ev["side"] == "buy"].sort_values(["score", "code"], ascending=[False, True]).head(max_new)
            sells = ev[ev["side"] == "sell"]
            ev = pd.concat([buys, sells], ignore_index=True)
        return ev[["code", "side", "score"]].reset_index(drop=True)

    def _eval_one_day(ts: pd.Timestamp, day_rows: list[dict]) -> None:
        rows: list[dict] = []
        if spec is not None:
            nonlocal day_idx
            sc = score_fn(ts)
            if sc is None:
                result_cache[ts] = _empty_result()
                return
            sc = pd.Series(sc).dropna().astype(float)
            if len(sc) == 0:
                result_cache[ts] = _empty_result()
                return
            day_idx += 1
            for code_raw, val in sc.items():
                code = str(code_raw).zfill(6)
                held = holding.get(code, False)
                if not held:
                    if p_days > 1:
                        streak[code] = streak.get(code, 0) + 1 if val >= enter else 0
                        if streak[code] >= p_days:
                            if _gate_allows(ts, code, "buy", float(val)):
                                holding[code] = True
                                streak[code] = 0
                                rows.append({"code": code, "side": "buy", "score": float(val)})
                            else:
                                streak[code] = 0
                    elif val >= enter:
                        if _gate_allows(ts, code, "buy", float(val)):
                            holding[code] = True
                            rows.append({"code": code, "side": "buy", "score": float(val)})
                else:
                    if p_days > 1:
                        streak[code] = streak.get(code, 0) + 1 if val <= exit_ else 0
                        if streak[code] >= p_days:
                            if _gate_allows(ts, code, "sell", float(val)):
                                holding[code] = False
                                streak[code] = 0
                                rows.append({"code": code, "side": "sell", "score": float(val)})
                            else:
                                streak[code] = 0
                    elif val <= exit_:
                        if _gate_allows(ts, code, "sell", float(val)):
                            holding[code] = False
                            rows.append({"code": code, "side": "sell", "score": float(val)})
            if rows and cd_days > 0:
                kept: list[dict] = []
                for r in rows:
                    key = (r["code"], r["side"])
                    last = last_trigger.get(key)
                    if last is not None and 0 < day_idx - last <= cd_days:
                        continue
                    last_trigger[key] = day_idx
                    kept.append(r)
                rows = kept
        else:  # 自定义/扩展滤波器：走完整 FilterChain，严格只用 <= ts 的面板
            sc = score_fn(ts)
            if sc is not None:
                sc = pd.Series(sc).dropna().astype(float)
                if len(sc):
                    sc.index = sc.index.astype(str).str.zfill(6)
                    scores_cache[ts] = sc
            if not scores_cache:
                result_cache[ts] = _empty_result()
                return
            panel = pd.DataFrame(scores_cache).T.sort_index()
            panel = panel.loc[panel.index <= ts]
            ev = filter_chain.apply(panel)
            if ev is not None and len(ev):
                ev = ev.copy()
                ev["date"] = pd.to_datetime(ev["date"]).dt.normalize()
                ev = ev[ev["date"] == ts]
                for _, r in ev.iterrows():
                    c = str(r["code"]).zfill(6)
                    s = str(r["side"]).lower()
                    try:
                        val = float(r["score"])
                    except (TypeError, ValueError):
                        val = 0.0
                    rows.append({"code": c, "side": s, "score": val})
        result_cache[ts] = _finalize(rows, ts)

    def trigger_fn(d) -> pd.DataFrame:
        nonlocal processed_until
        ts = pd.Timestamp(d).normalize()
        if ts in result_cache:
            return result_cache[ts].copy()
        if ts not in all_dates:
            out = _empty_result()
            result_cache[ts] = out
            return out.copy()
        start_pos = 0
        if processed_until is not None:
            start_pos = last_date_pos[processed_until] + 1
        end_pos = last_date_pos[ts]
        for dt in all_dates[start_pos:end_pos + 1]:
            if dt not in result_cache:
                _eval_one_day(dt, [])
            processed_until = dt
        return result_cache[ts].copy()

    trigger_fn.filter_chain = filter_chain  # type: ignore[attr-defined]
    trigger_fn.max_new_per_day = max_new  # type: ignore[attr-defined]
    trigger_fn.gate = gate  # type: ignore[attr-defined]
    return trigger_fn


__all__ = ["make_threshold_trigger_fn"]
