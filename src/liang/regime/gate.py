"""Regime 硬门控（RegimeGate）：把市场状态从「参考信息」升级为可插拔硬约束。

设计目标
--------
* 按 regime（至少 ``trend ∈ bull/bear/range``，可结合 ``vol_state`` / ``breadth``）
  为阈值触发信号设置不同的 ``enter`` / ``exit`` 阈值（例如牛市 enter=-0.003，
  熊市更严格），全部来自配置、不写死不可改；
* 提供按策略类型 / 策略 ID / 信号来源的禁用规则（例如 bear 或 high vol 下
  禁止某类策略的信号通过）；
* :func:`apply_regime_gate` 把 regime 与信号/事件按日期对齐：**只使用当日及以前
  已经确认的 regime**（``merge_asof(direction="backward")``），缺失/未知时保守
  处理（默认整条拒绝，可配置 ``on_unknown="strictest"|"pass"``），绝不使用未来函数；
* 同时支持两种输入：``signals`` DataFrame（date/code/score，可选 side）与阈值触发
  事件列表（list[dict] 或 DataFrame，含 date/code/side/score），输出全部可 JSON
  序列化（含允许/拒绝、中文拒绝原因、生效阈值）。

配置示例
--------
::

    regime_gate:
      enabled: true
      thresholds:
        bull:  {enter: -0.003, exit: -0.05}
        bear:  {enter: 0.05,   exit: 0.0}
        range: {enter: 0.02,   exit: -0.02}
        default: {enter: 0.03, exit: -0.01}
      # 可选复合键：先查 trend|vol_state|breadth，再查 trend|vol_state，再查 trend
      # 可选加性调整（在选中基础阈值上加减）
      vol_state_adjust:
        high: {enter_add: 0.02, exit_add: -0.01}
      breadth_adjust:
        cold: {enter_add: 0.01}
      on_unknown: reject          # reject（默认保守拒绝）| strictest | pass
      disable_rules:
        - trend: [bear]
          vol_state: [high]
          strategy_types: [momentum]
          reason: "熊市高波动禁止动量类策略"

纯本地规则判断，不联网、不接实盘。
"""
from __future__ import annotations

import math
from datetime import date as _date, datetime as _datetime
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

DEFAULT_THRESHOLDS: dict[str, dict[str, float]] = {
    "bull": {"enter": -0.003, "exit": -0.05},
    "bear": {"enter": 0.05, "exit": 0.0},
    "range": {"enter": 0.02, "exit": -0.02},
    "default": {"enter": 0.03, "exit": -0.01},
}

DEFAULT_REGIME_GATE_CFG: dict[str, Any] = {
    "enabled": True,
    "thresholds": {k: dict(v) for k, v in DEFAULT_THRESHOLDS.items()},
    "vol_state_adjust": {},
    "breadth_adjust": {},
    "on_unknown": "reject",
    "disable_rules": [],
}

_STATE_FIELDS = ("trend", "vol_state", "style", "breadth", "label")
_RULE_FIELD_ALIASES = {
    "trend": "trend",
    "vol_state": "vol_state",
    "vol": "vol_state",
    "style": "style",
    "breadth": "breadth",
    "label": "label",
    "regime": "label",
    "strategy_type": "strategy_type",
    "strategy_types": "strategy_type",
    "strategies": "strategy_type",
    "strategy_id": "strategy_id",
    "strategy_ids": "strategy_id",
    "signal_source": "signal_source",
    "signal_sources": "signal_source",
    "source": "signal_source",
    "sources": "signal_source",
}
_META_FIELDS = ("strategy_type", "strategy_id", "signal_source")


def _json_safe(value: Any) -> Any:
    """把 numpy/pandas 标量转成可 JSON 序列化的 Python 标量。"""
    if value is None:
        return None
    if isinstance(value, (pd.Timestamp, _datetime, _date)):
        return pd.Timestamp(value).strftime("%Y-%m-%d")
    if value is pd.NaT:
        return None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        fv = float(value)
        return None if (math.isnan(fv) or math.isinf(fv)) else fv
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set, frozenset, np.ndarray, pd.Series)):
        return list(value)
    return [value]


def _norm_text(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    s = str(value).strip()
    if not s or s.lower() in {"nan", "none", "null", "unknown"}:
        return None
    return s


def _deep_merge_gate_cfg(user: Mapping[str, Any] | None) -> dict[str, Any]:
    """把用户配置与默认配置合并；thresholds 按 key 细粒度合并。"""
    cfg: dict[str, Any] = {
        "enabled": bool(DEFAULT_REGIME_GATE_CFG["enabled"]),
        "thresholds": {k: dict(v) for k, v in DEFAULT_THRESHOLDS.items()},
        "vol_state_adjust": {},
        "breadth_adjust": {},
        "on_unknown": "reject",
        "disable_rules": [],
    }
    if not user:
        return cfg
    u = dict(user)
    if isinstance(u.get("regime_gate"), Mapping):
        u = dict(u["regime_gate"])
    if "enabled" in u:
        cfg["enabled"] = bool(u["enabled"])
    if isinstance(u.get("thresholds"), Mapping):
        for k, v in u["thresholds"].items():
            base = cfg["thresholds"].get(k, {})
            if isinstance(v, Mapping):
                cfg["thresholds"][k] = {**base, **dict(v)}
            elif v is not None:
                cfg["thresholds"][k] = dict(v)  # type: ignore[arg-type]
    for adj_key in ("vol_state_adjust", "breadth_adjust"):
        if isinstance(u.get(adj_key), Mapping):
            cfg[adj_key] = {k: dict(v) if isinstance(v, Mapping) else v
                            for k, v in u[adj_key].items()}
    if "on_unknown" in u:
        val = str(u["on_unknown"]).strip().lower()
        cfg["on_unknown"] = val if val in {"reject", "strictest", "pass"} else "reject"
    if "disable_rules" in u and isinstance(u["disable_rules"], (list, tuple)):
        cfg["disable_rules"] = [dict(r) for r in u["disable_rules"] if isinstance(r, Mapping)]
    return cfg


def _normalize_regime_df(regime_df: pd.DataFrame | None) -> pd.DataFrame | None:
    if regime_df is None or not isinstance(regime_df, pd.DataFrame) or len(regime_df) == 0:
        return None
    r = regime_df.copy()
    if "date" not in r.columns:
        if isinstance(r.index, pd.DatetimeIndex):
            r["date"] = r.index
        else:
            # 也接受索引本身就是日期字符串的形态
            idx = pd.to_datetime(r.index, errors="coerce")
            if idx.isna().all():
                return None
            r["date"] = idx
    r["_date"] = pd.to_datetime(r["date"], errors="coerce").dt.normalize()
    r = r.dropna(subset=["_date"]).sort_values("_date").drop_duplicates("_date", keep="last")
    for c in _STATE_FIELDS:
        if c not in r.columns:
            r[c] = None
    return r[["_date", *_STATE_FIELDS]].reset_index(drop=True)


def align_regime(regime_df: pd.DataFrame | None,
                 target_dates: Sequence[Any] | pd.Series) -> pd.DataFrame:
    """按目标日期对齐 regime：只取日期 <= 目标日的最近一条已确认 regime。

    返回 DataFrame：``_date, trend, vol_state, style, breadth, label, _matched``；
    无法匹配（早于最早 regime 或 regime 缺失）时 ``trend`` 为 None、``_matched=False``。
    """
    cols = ["_date", *_STATE_FIELDS, "_matched"]
    vals = list(target_dates)
    if not vals:
        return pd.DataFrame(columns=cols)
    tss = pd.to_datetime(pd.Series(vals), errors="coerce").dt.normalize()
    targets = sorted({ts for ts in tss.tolist() if not pd.isna(ts)})
    if not targets:
        return pd.DataFrame(columns=cols)
    left = pd.DataFrame({"_date": pd.to_datetime(targets)})
    r = _normalize_regime_df(regime_df)
    if r is None or len(r) == 0:
        out = left.copy()
        for c in _STATE_FIELDS:
            out[c] = None
        out["_matched"] = False
        return out[cols]
    merged = pd.merge_asof(left.sort_values("_date"), r, on="_date", direction="backward")
    matched = merged["trend"].map(lambda v: _norm_text(v) is not None)
    merged["_matched"] = matched.astype(bool)
    return merged[cols]


def _state_from_row(row: Mapping[str, Any]) -> dict[str, Any]:
    trend = _norm_text(row.get("trend")) or "unknown"
    state = {"trend": trend}
    for c in ("vol_state", "style", "breadth", "label"):
        state[c] = _norm_text(row.get(c))
    if not state.get("label"):
        parts = [p for p in (state["trend"], state.get("vol_state"), state.get("style"),
                             state.get("breadth")) if p]
        state["label"] = "|".join(parts) if parts else "unknown"
    return state


def _norm_side(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    s = str(value).strip().lower()
    if s in {"buy", "long", "b", "多", "做多", "1", "+1"}:
        return "buy"
    if s in {"sell", "short", "s", "空", "做空", "-1"}:
        return "sell"
    return ""


def _match_field(actual: Any, expected: Any) -> bool:
    actual_s = _norm_text(actual)
    if actual_s is None:
        return False
    wants = [w for w in (_norm_text(v) for v in _as_list(expected)) if w is not None]
    if not wants:
        return False
    a = actual_s.casefold()
    return any(a == w.casefold() for w in wants)


class RegimeGate:
    """regime 硬门控：按状态给阈值、按策略/来源禁用、缺失状态保守处理。"""

    def __init__(self, cfg: Mapping[str, Any] | None = None,
                 regime_df: pd.DataFrame | None = None):
        self.cfg = _deep_merge_gate_cfg(cfg)
        self.enabled = bool(self.cfg["enabled"])
        self.thresholds: dict[str, dict[str, Any]] = self.cfg["thresholds"]
        self.disable_rules: list[dict[str, Any]] = self.cfg["disable_rules"]
        self.on_unknown: str = self.cfg["on_unknown"]
        self.regime_df = regime_df

    @classmethod
    def from_cfg(cls, cfg: Mapping[str, Any] | None = None,
                 regime_df: pd.DataFrame | None = None) -> "RegimeGate":
        return cls(cfg, regime_df=regime_df)

    # -- 阈值 ---------------------------------------------------------------
    def _strictest_thresholds(self) -> dict[str, float | None]:
        entries = [v for k, v in self.thresholds.items()
                   if k not in ("default", "unknown") and isinstance(v, Mapping)]
        if not entries:
            entries = [v for v in self.thresholds.values() if isinstance(v, Mapping)]
        enters = [float(e["enter"]) for e in entries if e.get("enter") is not None]
        exits = [float(e["exit"]) for e in entries if e.get("exit") is not None]
        return {"enter": max(enters) if enters else 0.03,
                "exit": min(exits) if exits else 0.0}

    def _lookup_base(self, state: Mapping[str, Any]) -> Mapping[str, Any]:
        trend = state.get("trend") or "unknown"
        vol = state.get("vol_state")
        breadth = state.get("breadth")
        candidates: list[str] = []
        if vol and breadth:
            candidates.append(f"{trend}|{vol}|{breadth}")
        if vol:
            candidates.append(f"{trend}|{vol}")
        candidates.append(trend)
        candidates.append("default")
        candidates.append("unknown")
        for key in candidates:
            if key in self.thresholds and isinstance(self.thresholds[key], Mapping):
                return self.thresholds[key]
        return DEFAULT_THRESHOLDS["default"]

    def effective_thresholds(self, state: Mapping[str, Any]) -> dict[str, float | None]:
        """给状态计算生效阈值：复合键 > trend > default，再叠加 vol/breadth 调整。"""
        trend = state.get("trend") or "unknown"
        if trend == "unknown":
            if self.on_unknown == "reject":
                return self._strictest_thresholds()
            if self.on_unknown == "strictest":
                return self._strictest_thresholds()
            base = self._lookup_base({"trend": "unknown", "vol_state": None, "breadth": None})
        else:
            base = self._lookup_base(state)
        enter = float(base.get("enter", DEFAULT_THRESHOLDS["default"]["enter"]))
        exit_raw = base.get("exit", DEFAULT_THRESHOLDS["default"]["exit"])
        exit_v = None if exit_raw is None else float(exit_raw)
        for adj_key, actual in (("vol_state_adjust", state.get("vol_state")),
                                ("breadth_adjust", state.get("breadth"))):
            if not actual:
                continue
            adj = self.cfg.get(adj_key, {}).get(actual)
            if isinstance(adj, Mapping):
                enter += float(adj.get("enter_add", 0.0) or 0.0)
                if exit_v is not None and adj.get("exit_add") is not None:
                    exit_v += float(adj.get("exit_add") or 0.0)
        return {"enter": enter, "exit": exit_v}

    # -- 禁用规则 -----------------------------------------------------------
    def _match_disable_rule(self, state: Mapping[str, Any], meta: Mapping[str, Any]) -> dict[str, Any] | None:
        for rule in self.disable_rules:
            cond_raw: dict[str, Any] = {}
            for k, v in rule.items():
                if k in ("reason", "note", "desc"):
                    continue
                if k in ("regime", "when", "conditions") and isinstance(v, Mapping):
                    cond_raw.update(dict(v))
                else:
                    cond_raw[k] = v
            if not cond_raw:
                # 无条件规则视为全局禁用
                return rule
            matched = True
            for field_raw, expected in cond_raw.items():
                canonical = _RULE_FIELD_ALIASES.get(str(field_raw).strip().lower())
                if canonical is None:
                    # 未知字段不匹配（避免误伤）
                    matched = False
                    break
                actual = state.get(canonical) if canonical in _STATE_FIELDS else meta.get(canonical)
                if not _match_field(actual, expected):
                    matched = False
                    break
            if matched:
                return rule
        return None

    @staticmethod
    def _rule_reason(rule: Mapping[str, Any], state: Mapping[str, Any], meta: Mapping[str, Any]) -> str:
        why = rule.get("reason") or rule.get("note") or rule.get("desc")
        if why:
            return f"被 regime 禁用规则拒绝：{why}（regime={state.get('label')}）"
        parts: list[str] = []
        for k, v in rule.items():
            if k in ("reason", "note", "desc"):
                continue
            if k in ("regime", "when", "conditions") and isinstance(v, Mapping):
                for kk, vv in v.items():
                    parts.append(f"{kk}={'/'.join(map(str, _as_list(vv)))}")
            else:
                parts.append(f"{k}={'/'.join(map(str, _as_list(v)))}")
        desc = "，".join(parts)
        return f"被 regime 禁用规则拒绝：命中条件 {desc}（regime={state.get('label')}）"

    # -- 单条/批量评估 -------------------------------------------------------
    def _evaluate_records(self, records: list[dict[str, Any]],
                          regime_df: pd.DataFrame | None = None) -> list[dict[str, Any]]:
        rdf = regime_df if regime_df is not None else self.regime_df
        parsed_dates: list[pd.Timestamp | None] = []
        for rec in records:
            raw = rec.get("date")
            try:
                ts = pd.Timestamp(pd.to_datetime(raw, errors="coerce")).normalize()
            except (TypeError, ValueError):
                ts = pd.NaT
            parsed_dates.append(None if pd.isna(ts) else ts)
        valid_dates = [d for d in parsed_dates if d is not None]
        aligned = align_regime(rdf, valid_dates)
        state_map: dict[pd.Timestamp, dict[str, Any]] = {}
        for _, row in aligned.iterrows():
            dt = pd.Timestamp(row["_date"]).normalize()
            state = _state_from_row(row)
            if not bool(row.get("_matched", False)):
                state["trend"] = "unknown"
            state_map[dt] = state

        out: list[dict[str, Any]] = []
        for rec, ts in zip(records, parsed_dates):
            item: dict[str, Any] = {
                "date": str(rec.get("date"))[:10] if rec.get("date") is not None else None,
                "code": _json_safe(rec.get("code")),
                "side": _norm_side(rec.get("side")) if rec.get("side") is not None else None,
                "score": _json_safe(rec.get("score")),
            }
            for m in _META_FIELDS:
                if m in rec:
                    item[m] = _json_safe(rec.get(m))
            if "reason" in rec:
                item["input_reason"] = _json_safe(rec.get("reason"))
            if "passed" in rec:
                item["input_passed"] = _json_safe(rec.get("passed"))

            if not self.enabled:
                item.update({
                    "regime": {"trend": "disabled", "vol_state": None, "style": None,
                               "breadth": None, "label": "disabled"},
                    "allowed": True,
                    "reason": "regime 门控未启用（放行）",
                    "reject_stage": None,
                    "thresholds": None,
                    "effective_thresholds": None,
                })
                out.append(item)
                continue

            if ts is None:
                state = {"trend": "unknown", "vol_state": None, "style": None,
                         "breadth": None, "label": "unknown"}
            else:
                state = state_map.get(ts, {"trend": "unknown", "vol_state": None,
                                           "style": None, "breadth": None, "label": "unknown"})
            item["date"] = ts.strftime("%Y-%m-%d") if ts is not None else item["date"]
            item["regime"] = {k: state.get(k) for k in ("trend", "vol_state", "style", "breadth", "label")}
            thr = self.effective_thresholds(state)
            item["thresholds"] = dict(thr)
            item["effective_thresholds"] = dict(thr)

            # 1) 缺失/未知 regime：保守处理
            if state["trend"] == "unknown" and self.on_unknown == "reject":
                item.update({"allowed": False, "reject_stage": "unknown_regime",
                             "reason": "被 regime 硬门控拒绝：当日 regime 缺失或未知，保守拒绝"})
                out.append(item)
                continue

            # 2) 禁用规则（策略类型 / 策略 ID / 信号来源）
            meta = {m: _norm_text(rec.get(m)) for m in _META_FIELDS}
            rule = self._match_disable_rule(state, meta)
            if rule is not None:
                item.update({"allowed": False, "reject_stage": "disable_rule",
                             "reason": self._rule_reason(rule, state, meta)})
                out.append(item)
                continue

            # 3) score / side / 阈值
            score_raw = rec.get("score")
            try:
                score_v = float(score_raw)
            except (TypeError, ValueError):
                score_v = None
            if score_v is None or not math.isfinite(score_v):
                item.update({"allowed": False, "reject_stage": "invalid_score",
                             "reason": "被 regime 硬门控拒绝：信号 score 缺失或非法"})
                out.append(item)
                continue
            item["score"] = score_v

            enter = thr.get("enter")
            exit_v = thr.get("exit")
            side = item.get("side")
            if side == "":
                item.update({"allowed": False, "reject_stage": "invalid_side",
                             "reason": f"被 regime 硬门控拒绝：未知信号方向 side={rec.get('side')!r}"})
                out.append(item)
                continue
            if side is None:
                # 原始信号（无 side）：按当日 regime 生效阈值推断方向
                if enter is not None and score_v >= float(enter):
                    side = "buy"
                elif exit_v is not None and score_v <= float(exit_v):
                    side = "sell"
                else:
                    item.update({"allowed": False, "reject_stage": "threshold",
                                 "reason": (f"被 regime 硬门控拒绝：regime={state['label']} 下 "
                                            f"score={score_v:.4f} 未达到有效阈值 "
                                            f"enter={enter:.4f}, exit={exit_v:.4f}")})
                    out.append(item)
                    continue
                item["side"] = side

            if side == "buy":
                ok = enter is None or score_v >= float(enter)
                if ok:
                    reason = (f"通过 regime 硬门控：{state['label']} 下 buy score={score_v:.4f} "
                              f"满足 enter={enter:.4f}, exit={exit_v:.4f}")
                else:
                    reason = (f"被 regime 硬门控拒绝：{state['label']} 下 buy 需 "
                              f"score >= enter={enter:.4f}，实际 score={score_v:.4f}")
            else:  # sell
                ok = exit_v is None or score_v <= float(exit_v)
                if ok:
                    reason = (f"通过 regime 硬门控：{state['label']} 下 sell score={score_v:.4f} "
                              f"满足 enter={enter:.4f}, exit={exit_v:.4f}")
                else:
                    reason = (f"被 regime 硬门控拒绝：{state['label']} 下 sell 需 "
                              f"score <= exit={exit_v:.4f}，实际 score={score_v:.4f}")
            if state["trend"] == "unknown":
                reason = reason.replace("通过 regime 硬门控：", "通过 regime 硬门控（regime 未知按配置处理）：")
            item.update({"allowed": bool(ok),
                         "reject_stage": None if ok else "threshold",
                         "reason": reason})
            out.append(item)
        return out

    def check_event(self, date: Any, code: Any = "", side: Any = None,
                    score: Any = None, *, regime_df: pd.DataFrame | None = None,
                    strategy_type: str | None = None, strategy_id: str | None = None,
                    signal_source: str | None = None) -> dict[str, Any]:
        """单条信号/事件检查，返回含 allowed / reason / thresholds 的 dict。"""
        rec: dict[str, Any] = {"date": date, "code": code, "score": score}
        if side is not None:
            rec["side"] = side
        for k, v in (("strategy_type", strategy_type), ("strategy_id", strategy_id),
                     ("signal_source", signal_source)):
            if v is not None:
                rec[k] = v
        res = self._evaluate_records([rec], regime_df=regime_df)
        return res[0] if res else {
            "allowed": False, "reason": "被 regime 硬门控拒绝：空输入",
            "thresholds": self.effective_thresholds({"trend": "unknown"}),
        }

    def filter_events(self, date: Any, events: pd.DataFrame | Sequence[Mapping[str, Any]] | None,
                      *, regime_df: pd.DataFrame | None = None,
                      strategy_type: str | None = None, strategy_id: str | None = None,
                      signal_source: str | None = None) -> pd.DataFrame:
        """过滤单日阈值触发事件（DataFrame[code, side, score]），只返回被允许的事件。"""
        cols = ["code", "side", "score"]
        if events is None:
            return pd.DataFrame(columns=cols)
        if isinstance(events, pd.DataFrame):
            ev = events.copy()
        else:
            ev = pd.DataFrame(list(events), columns=cols)
        if len(ev) == 0:
            return pd.DataFrame(columns=cols)
        for c in cols:
            if c not in ev.columns:
                ev[c] = None
        ev["date"] = date
        for k, v in (("strategy_type", strategy_type), ("strategy_id", strategy_id),
                     ("signal_source", signal_source)):
            if k in ev.columns:
                continue
            if v is not None:
                ev[k] = v
        records = ev.to_dict("records")
        res = self._evaluate_records(records, regime_df=regime_df)
        self.last_result = {"enabled": self.enabled, "total": len(res),
                            "allowed": [r for r in res if r["allowed"]],
                            "rejected": [r for r in res if not r["allowed"]]}
        kept = [r for r in res if r["allowed"]]
        if not kept:
            return pd.DataFrame(columns=cols)
        out = pd.DataFrame([{"code": r["code"], "side": r["side"], "score": r["score"]}
                            for r in kept], columns=cols)
        # 保持原始 code 格式（避免 600000 变 600000.0 等）
        raw_codes = [str(x) for x in ev["code"].tolist()]
        code_map = {str(r["code"]): raw_codes[i] for i, r in enumerate(res)}
        out["code"] = out["code"].map(lambda c: code_map.get(str(c), c))
        return out


def _to_records(signals_or_events: Any) -> list[dict[str, Any]]:
    """把 signals DataFrame / 事件列表 / dict 统一转成 records 列表。"""
    obj = signals_or_events
    if isinstance(obj, Mapping):
        for key in ("events", "signals", "items", "rows"):
            if key in obj and isinstance(obj[key], (list, tuple, pd.DataFrame)):
                obj = obj[key]
                break
        else:
            obj = [dict(obj)]
    if isinstance(obj, pd.DataFrame):
        if len(obj) == 0:
            return []
        df = obj.copy()
        if "date" not in df.columns:
            if isinstance(df.index, pd.DatetimeIndex) or pd.api.types.is_datetime64_any_dtype(df.index):
                df["date"] = pd.to_datetime(df.index)
            else:
                raise ValueError("输入缺少 date 列（或日期索引），无法与 regime 按日对齐")
        if "score" not in df.columns:
            raise ValueError("输入缺少 score 列")
        if "code" not in df.columns:
            df["code"] = None
        return df.to_dict("records")
    if isinstance(obj, (list, tuple)):
        out: list[dict[str, Any]] = []
        for r in obj:
            if isinstance(r, Mapping):
                out.append(dict(r))
            else:
                raise TypeError("事件列表元素必须是 dict")
        return out
    if obj is None:
        return []
    raise TypeError("signals_or_events 必须是 DataFrame / list[dict] / dict")


def apply_regime_gate(signals_or_events: Any, regime_df: pd.DataFrame | None = None,
                      cfg: RegimeGate | Mapping[str, Any] | None = None) -> dict[str, Any]:
    """按日期对齐 regime 并对信号/事件执行硬门控。

    返回 JSON 可序列化 dict：
      ``enabled / total / allowed_count / rejected_count / results / allowed / rejected``
    每个元素包含 ``date, code, side, score, regime, allowed, reason, thresholds,
    reject_stage``（以及输入中的 strategy_type/strategy_id/signal_source）。
    """
    gate = cfg if isinstance(cfg, RegimeGate) else RegimeGate(cfg, regime_df=regime_df)
    records = _to_records(signals_or_events)
    results = gate._evaluate_records(records, regime_df=regime_df) if records else []
    allowed = [r for r in results if r["allowed"]]
    rejected = [r for r in results if not r["allowed"]]
    # 全部转成可 JSON 序列化值
    def _clean(item: dict[str, Any]) -> dict[str, Any]:
        return {k: (_json_safe(v) if not isinstance(v, (dict, list)) else
                    {kk: _json_safe(vv) for kk, vv in v.items()} if isinstance(v, dict)
                    else [_json_safe(x) for x in v])
                for k, v in item.items()}
    clean_results = [_clean(r) for r in results]
    return {
        "enabled": bool(gate.enabled),
        "total": len(clean_results),
        "allowed_count": len(allowed),
        "rejected_count": len(rejected),
        "results": clean_results,
        "allowed": [r for r in clean_results if r["allowed"]],
        "rejected": [r for r in clean_results if not r["allowed"]],
    }


__all__ = [
    "DEFAULT_THRESHOLDS",
    "DEFAULT_REGIME_GATE_CFG",
    "RegimeGate",
    "align_regime",
    "apply_regime_gate",
]