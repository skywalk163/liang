"""策略层可插拔信号滤波器：把连续打分面板滤波为事件/阈值触发信号。

严格因果：任意交易日 t 的事件仅依赖 <= t 的分数（不使用未来窗口、不 shift(-1)）。
统一事件表列：date, code, side, score, passed, reason。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable

import numpy as np
import pandas as pd

EVENT_COLS = ["date", "code", "side", "score", "passed", "reason"]

DEFAULT_FILTER_CONFIG: dict = {
    "enter": 0.5,
    "exit": 0.2,
    "persistence_days": 1,
    "cooldown_days": 0,
}


def empty_events() -> pd.DataFrame:
    return pd.DataFrame(columns=EVENT_COLS)


def _normalize_panel(panel: pd.DataFrame | pd.Series) -> pd.DataFrame:
    if panel is None:
        return pd.DataFrame()
    if isinstance(panel, pd.Series):
        nm = panel.name if panel.name is not None else "000001"
        df = panel.to_frame(name=nm)
    elif isinstance(panel, pd.DataFrame):
        df = panel.copy()
    else:
        raise TypeError("panel 必须是 DataFrame(date×code) 或 Series")
    if df.empty:
        return pd.DataFrame()
    idx = pd.to_datetime(df.index, errors="coerce")
    df.index = idx.normalize()
    df = df[~df.index.isna()]
    if df.empty:
        return pd.DataFrame()
    # 列名：纯数字统一补零到 6 位，其余保持字符串
    cols = [str(c).strip() for c in df.columns]
    if all(c.isdigit() for c in cols):
        cols = [c.zfill(6) for c in cols]
    df.columns = cols
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df.apply(pd.to_numeric, errors="coerce")


class SignalFilter(ABC):
    """信号滤波器基类。输入分数面板，输出统一事件表。"""

    def __init__(self, **params) -> None:
        self.params = dict(params)

    @abstractmethod
    def apply(self, panel: pd.DataFrame | pd.Series, config: dict | None = None) -> pd.DataFrame:
        raise NotImplementedError

    def _cfg(self, config: dict | None = None) -> dict:
        out = dict(DEFAULT_FILTER_CONFIG)
        out.update({k: v for k, v in self.params.items() if v is not None})
        if config:
            out.update(config)
        return out


class ThresholdFilter(SignalFilter):
    """滞回阈值滤波器：上穿 enter 产 buy，下穿 exit 且处于触发态产 sell；不重复同向触发。"""

    def __init__(self, enter: float = 0.5, exit: float = 0.2, **kwargs) -> None:
        super().__init__(enter=enter, exit=exit, **kwargs)

    def apply(self, panel: pd.DataFrame | pd.Series, config: dict | None = None,
              events: pd.DataFrame | None = None) -> pd.DataFrame:
        if events is not None:
            return events
        cfg = self._cfg(config)
        enter = float(cfg.get("enter", 0.5))
        exit_ = float(cfg.get("exit", 0.2))
        if exit_ > enter:
            raise ValueError("阈值滤波要求 exit <= enter")
        df = _normalize_panel(panel)
        if df.empty:
            return empty_events()
        rows: list[dict] = []
        for code in df.columns:
            s = df[code]
            state = False
            for dt, val in s.items():
                if pd.isna(val):
                    continue
                val = float(val)
                if not state and val >= enter:
                    state = True
                    rows.append({"date": pd.Timestamp(dt), "code": str(code), "side": "buy",
                                 "score": val, "passed": True, "reason": "threshold_enter"})
                elif state and val <= exit_:
                    state = False
                    rows.append({"date": pd.Timestamp(dt), "code": str(code), "side": "sell",
                                 "score": val, "passed": True, "reason": "threshold_exit"})
        if not rows:
            return empty_events()
        out = pd.DataFrame(rows, columns=EVENT_COLS)
        out["date"] = pd.to_datetime(out["date"]).dt.normalize()
        return out.sort_values(["date", "code", "side"]).reset_index(drop=True)


class PersistenceFilter(SignalFilter):
    """持续确认滤波器：要求连续 days 个交易日满足方向阈值才确认触发。

    flat 状态下连续 days 日 score >= enter 才产 buy（确认日=达到连续天数当日）；
    holding 状态下连续 days 日 score <= exit 才产 sell；中途断档则重新计数。
    严格因果：确认日只使用 <= 当日的历史。
    """

    def __init__(self, days: int = 2, **kwargs) -> None:
        super().__init__(days=int(days), **kwargs)

    def _generate(self, df: pd.DataFrame, days: int, enter: float, exit_: float) -> pd.DataFrame:
        rows: list[dict] = []
        if df.empty:
            return empty_events()
        for code in df.columns:
            s = df[code]
            state = False
            streak = 0
            for dt, val in s.items():
                if pd.isna(val):
                    streak = 0
                    continue
                val = float(val)
                if not state:
                    if val >= enter:
                        streak += 1
                    else:
                        streak = 0
                    if streak >= days:
                        state = True
                        streak = 0
                        rows.append({"date": pd.Timestamp(dt), "code": str(code), "side": "buy",
                                     "score": val, "passed": True, "reason": "threshold_enter|persistence_confirm"})
                else:
                    if val <= exit_:
                        streak += 1
                    else:
                        streak = 0
                    if streak >= days:
                        state = False
                        streak = 0
                        rows.append({"date": pd.Timestamp(dt), "code": str(code), "side": "sell",
                                     "score": val, "passed": True, "reason": "threshold_exit|persistence_confirm"})
        if not rows:
            return empty_events()
        out = pd.DataFrame(rows, columns=EVENT_COLS)
        out["date"] = pd.to_datetime(out["date"]).dt.normalize()
        return out.sort_values(["date", "code", "side"]).reset_index(drop=True)

    def apply(self, panel: pd.DataFrame | pd.Series, config: dict | None = None,
              events: pd.DataFrame | None = None) -> pd.DataFrame:
        cfg = self._cfg(config)
        days = max(1, int(cfg.get("days", cfg.get("persistence_days", 2))))
        enter = float(cfg.get("enter", 0.5))
        exit_ = float(cfg.get("exit", 0.2))
        df = _normalize_panel(panel)
        confirmed = self._generate(df, days, enter, exit_)
        if events is None:
            return confirmed
        # 在链式中保留上游未确认事件（passed=False）用于留痕，并追加确认后的事件
        out = events.copy()
        out["date"] = pd.to_datetime(out["date"]).dt.normalize()
        out["passed"] = False
        out["reason"] = [f"{r}|persistence_fail" for r in out.get("reason", [""] * len(out))]
        if confirmed is not None and len(confirmed):
            out = pd.concat([out[EVENT_COLS], confirmed[EVENT_COLS]], ignore_index=True)
        out = out.sort_values(["date", "code", "side"]).reset_index(drop=True)
        return out[EVENT_COLS]


class CooldownFilter(SignalFilter):
    """冷却滤波器：同一 code 同方向通过触发后 cooldown_days 个交易日内抑制重复事件。"""

    def __init__(self, cooldown_days: int = 3, **kwargs) -> None:
        super().__init__(cooldown_days=int(cooldown_days), **kwargs)

    def apply(self, panel: pd.DataFrame | pd.Series, config: dict | None = None,
              events: pd.DataFrame | None = None) -> pd.DataFrame:
        cfg = self._cfg(config)
        cd = max(0, int(cfg.get("cooldown_days", 3)))
        if events is None:
            events = ThresholdFilter(enter=float(cfg.get("enter", 0.5)),
                                     exit=float(cfg.get("exit", 0.2))).apply(panel, config)
        if events is None or len(events) == 0:
            return empty_events()
        df = _normalize_panel(panel)
        dates = list(df.index) if not df.empty else sorted(pd.to_datetime(events["date"]).dt.normalize().unique())
        pos_map = {pd.Timestamp(d).normalize(): i for i, d in enumerate(dates)}
        out = events.copy()
        out["date"] = pd.to_datetime(out["date"]).dt.normalize()
        out = out.sort_values(["date", "code", "side"]).reset_index(drop=True)
        last_trigger: dict[tuple[str, str], int] = {}
        passed_new: list[bool] = []
        reasons: list[str] = []
        for _, r in out.iterrows():
            ok = bool(r.get("passed", True))
            code, side = str(r.get("code")), str(r.get("side"))
            dt = pd.Timestamp(r["date"]).normalize()
            pos = pos_map.get(dt)
            if ok and cd > 0 and (code, side) in last_trigger and pos is not None:
                gap = pos - last_trigger[(code, side)]
                if 0 < gap <= cd:
                    ok = False
            if ok:
                if pos is not None:
                    last_trigger[(code, side)] = pos
                elif cd > 0:
                    # 若事件日期不在 panel 中，按自然日序号近似（只影响异常输入）
                    last_trigger[(code, side)] = int(dt.value // 86400_000_000_000)
            passed_new.append(ok)
            reasons.append(f"{r.get('reason', '')}|{'cooldown' if not ok else 'cooldown_ok'}")
        out["passed"] = passed_new
        out["reason"] = reasons
        return out[EVENT_COLS].reset_index(drop=True)


class FilterChain:
    """顺序组合多个滤波器；最终只返回 passed=True 的事件。"""

    def __init__(self, filters: Iterable[SignalFilter]) -> None:
        self.filters = list(filters)

    @classmethod
    def from_cfg(cls, cfg: dict | None = None, config: dict | None = None) -> "FilterChain":
        cfg = cfg or {}
        raw = cfg.get("signal_engine", {}).get("filter", {}) if isinstance(cfg, dict) else {}
        if config:
            raw = {**(raw or {}), **config}
        if isinstance(raw, dict) and "threshold" in raw and isinstance(raw["threshold"], dict):
            raw = {**raw, **raw["threshold"]}
        c = {**DEFAULT_FILTER_CONFIG, **(raw or {})}
        chain: list[SignalFilter] = [ThresholdFilter(enter=float(c["enter"]), exit=float(c["exit"]))]
        p_days = int(c.get("persistence_days", c.get("persistence", 1)) or 1)
        if p_days > 1:
            chain.append(PersistenceFilter(days=p_days, enter=float(c["enter"]), exit=float(c["exit"])))
        cd = int(c.get("cooldown_days", 0) or 0)
        if cd > 0:
            chain.append(CooldownFilter(cooldown_days=cd))
        return cls(chain)

    def apply(self, panel: pd.DataFrame | pd.Series, config: dict | None = None,
              trace: bool = False) -> pd.DataFrame:
        events: pd.DataFrame | None = None
        for f in self.filters:
            if events is None:
                events = f.apply(panel, config)
            else:
                # 把上一轮事件作为待滤波输入；每个内置过滤器均支持 events 参数
                try:
                    events = f.apply(panel, config, events=events)  # type: ignore[call-arg]
                except TypeError:
                    # 自定义过滤器仅实现 apply(panel, config)：先重算并与已有事件合并标记
                    sub = f.apply(panel, config)
                    keep = set(zip(sub.get("date", []), sub.get("code", []), sub.get("side", [])))
                    ev = events.copy()
                    ev["passed"] = [bool(p) and ((pd.Timestamp(d).normalize(), str(c), str(s)) in keep)
                                    for d, c, s, p in zip(ev["date"], ev["code"], ev["side"], ev["passed"])]
                    events = ev
            if events is None or len(events) == 0:
                return empty_events()
        if events is None or len(events) == 0:
            return empty_events()
        out = events[EVENT_COLS].copy()
        if not trace:
            out = out[out["passed"].astype(bool)].reset_index(drop=True)
        return out.reset_index(drop=True)


def make_event_frame(panel: pd.DataFrame | pd.Series, filter_chain: FilterChain | None = None,
                     start=None, end=None) -> pd.DataFrame:
    """便捷入口：对面板执行滤波器并可按日期闭区间过滤。"""
    chain = filter_chain if filter_chain is not None else FilterChain.from_cfg({})
    out = chain.apply(panel)
    if out is None or len(out) == 0:
        return empty_events()
    out = out.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    if start is not None:
        out = out[out["date"] >= pd.Timestamp(start).normalize()]
    if end is not None:
        out = out[out["date"] <= pd.Timestamp(end).normalize()]
    return out[EVENT_COLS].reset_index(drop=True)
