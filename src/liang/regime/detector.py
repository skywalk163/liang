"""市场状态识别（规则 + 统计，不做机器学习分类、不做宏观预测）。

输出每个交易日的状态（只用当日及以前数据，全部为因果滚动统计）：
- trend ∈ {bull, bear, range}：基准指数 MA20/MA60 位置与 MA20 斜率、20 日涨跌幅；
- vol_state ∈ {low, mid, high}：20 日已实现波动率在近 vol_lookback 日的分位；
- style ∈ {large, small, balanced}：大小盘相对强弱（基准 000300 vs 000852，缺失时用日线成交额分层代理）；
- breadth ∈ {warm, cold}：上涨家数占比（近 breadth_lookback 日均值）+ 成交额分位；
- **滞回确认**：原始状态需连续 confirm_days 日保持不变才切换，切换记录写入 regime_events。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REGIME_COLS = ["date", "trend", "vol_state", "style", "breadth", "label",
               "close", "ma20", "ma60", "ma20_slope", "ret20", "vol20", "vol_pct",
               "rs20", "rs60", "up_ratio", "up_ratio_ma", "amount_pct", "amount"]


def regime_params(cfg: dict | None = None) -> dict:
    p = {"confirm_days": 5, "style_lookback": [20, 60], "vol_window": 20, "vol_lookback": 250,
         "breadth_lookback": 20}
    if cfg:
        r = cfg.get("regime", {}) or {}
        for k in p:
            if k in r:
                p[k] = r[k]
    return p


def _benchmark_series(daily: pd.DataFrame, benchmark: pd.Series | None = None) -> pd.Series:
    if benchmark is not None and len(benchmark):
        s = pd.Series(benchmark, dtype=float)
        s.index = pd.to_datetime(s.index).normalize()
        return s.sort_index().dropna()
    # 全市场等权代理
    df = daily.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["code"] = df["code"].astype(str).str.zfill(6)
    piv = df.pivot_table(index="date", columns="code", values="close", aggfunc="last").sort_index()
    ret = piv.pct_change()
    eq = (1.0 + ret.mean(axis=1).fillna(0.0)).cumprod()
    return eq


def hysteresis(raw: pd.Series, confirm_days: int = 5) -> tuple[pd.Series, list[dict]]:
    """滞回确认：原始状态连续 confirm_days 日不变才切换到新状态。返回 (确认后序列, 切换事件列表)。"""
    confirm_days = max(1, int(confirm_days))
    vals = list(raw.values)
    idx = list(raw.index)
    out = []
    events: list[dict] = []
    cur = None
    pending = None
    pending_len = 0
    for i, v in enumerate(vals):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            out.append(cur)
            pending, pending_len = None, 0
            continue
        if cur is None:
            cur = v
            out.append(cur)
            pending, pending_len = None, 0
            continue
        if v == cur:
            pending, pending_len = None, 0
            out.append(cur)
            continue
        if pending == v:
            pending_len += 1
        else:
            pending, pending_len = v, 1
        if pending_len >= confirm_days:
            prev = cur
            cur = v
            events.append({"date": idx[i], "from": prev, "to": cur})
            pending, pending_len = None, 0
        out.append(cur)
    return pd.Series(out, index=raw.index, name=raw.name), events


def _style_series(daily: pd.DataFrame, bench: pd.Series, lookbacks=(20, 60),
                  bench300: pd.Series | None = None, bench1000: pd.Series | None = None) -> tuple[pd.Series, pd.Series]:
    """大小盘相对强弱（20/60 日）。优先用 300/1000 指数；缺失时用成交额分层代理（大票组 vs 小票组收益差）。"""
    if bench300 is not None and bench1000 is not None and len(bench300) > 60 and len(bench1000) > 60:
        b300 = pd.Series(bench300, dtype=float)
        b1000 = pd.Series(bench1000, dtype=float)
        b300.index = pd.to_datetime(b300.index).normalize()
        b1000.index = pd.to_datetime(b1000.index).normalize()
        rel = (b300 / b1000).dropna()
        rel = rel.reindex(bench.index).ffill()
    else:
        df = daily.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df["code"] = df["code"].astype(str).str.zfill(6)
        if "amount" in df.columns:
            avg_amt = df.groupby("code")["amount"].mean()
        else:
            avg_amt = pd.Series(1.0, index=df["code"].unique())
        codes = list(avg_amt.index)
        n_big = max(1, int(len(codes) * 0.3))
        big = list(avg_amt.sort_values(ascending=False).index[:n_big])
        small = list(avg_amt.sort_values(ascending=True).index[:n_big])
        piv = df.pivot_table(index="date", columns="code", values="close", aggfunc="last").sort_index()
        ret = piv.pct_change()
        big_ret = ret[[c for c in big if c in ret.columns]].mean(axis=1)
        small_ret = ret[[c for c in small if c in ret.columns]].mean(axis=1)
        rel = (1.0 + (big_ret - small_ret).fillna(0.0)).cumprod().reindex(bench.index).ffill()
    rs = {}
    for lb in lookbacks:
        lb = int(lb)
        rs[lb] = rel / rel.shift(lb) - 1.0
    rs20 = rs.get(20, rel / rel.shift(20) - 1.0)
    rs60 = rs.get(60, rel / rel.shift(60) - 1.0)
    return rs20, rs60


def detect_regime(daily: pd.DataFrame, benchmark: pd.Series | None = None, cfg: dict | None = None,
                  bench300: pd.Series | None = None, bench1000: pd.Series | None = None) -> pd.DataFrame:
    """逐日识别市场状态（含滞回确认）。返回 DataFrame[REGIME_COLS]，date 列归一化为 YYYY-MM-DD 字符串。"""
    p = regime_params(cfg)
    confirm = int(p["confirm_days"])
    lookbacks = list(p.get("style_lookback", [20, 60]))
    df = daily.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["code"] = df["code"].astype(str).str.zfill(6)
    bench = _benchmark_series(df, benchmark)
    ma20 = bench.rolling(20, min_periods=20).mean()
    ma60 = bench.rolling(60, min_periods=60).mean()
    slope = ma20 - ma20.shift(5)
    ret20 = bench / bench.shift(20) - 1.0
    raw_trend = pd.Series("range", index=bench.index, dtype=object)
    raw_trend[(bench > ma20) & (ma20 > ma60) & (slope > 0)] = "bull"
    raw_trend[(bench < ma20) & (ma20 < ma60) & (slope < 0)] = "bear"
    # ---- 波动率状态 ----
    r = bench.pct_change()
    vol_w = int(p["vol_window"])
    vol = r.rolling(vol_w, min_periods=max(5, vol_w // 2)).std() * np.sqrt(252)
    vol_lb = int(p["vol_lookback"])
    vol_pct = vol.rolling(vol_lb, min_periods=min(60, vol_lb)).apply(lambda a: float(np.mean(a <= a[-1])), raw=True)
    raw_vol = pd.Series("mid", index=bench.index, dtype=object)
    raw_vol[vol_pct < 1 / 3] = "low"
    raw_vol[vol_pct > 2 / 3] = "high"
    raw_vol[vol_pct.isna()] = "mid"
    # ---- 风格 ----
    if len(lookbacks) >= 2:
        lb1, lb2 = int(lookbacks[0]), int(lookbacks[1])
    else:
        lb1 = lb2 = int(lookbacks[0]) if lookbacks else 20
    rs20, rs60 = _style_series(df, bench, (lb1, lb2), bench300, bench1000)
    raw_style = pd.Series("balanced", index=bench.index, dtype=object)
    raw_style[(rs20 > 0) & (rs60 > 0)] = "large"
    raw_style[(rs20 < 0) & (rs60 < 0)] = "small"
    # ---- 广度 ----
    bl = int(p["breadth_lookback"])
    df = df.sort_values(["code", "date"])
    prev_close = df.groupby("code")["pre_close"].shift(1)
    up = ((df["close"] > prev_close) | (df.get("close", df["close"]) > df.groupby("code")["close"].shift(1))).astype(float)
    df["_up"] = up
    up_daily = df.groupby("date")["_up"].mean()
    up_ma = up_daily.rolling(bl, min_periods=max(3, bl // 2)).mean()
    if "amount" in df.columns:
        amt_daily = df.groupby("date")["amount"].sum()
    else:
        amt_daily = pd.Series(1.0, index=up_daily.index)
    amt_pct = amt_daily.rolling(vol_lb, min_periods=min(60, vol_lb)).apply(lambda a: float(np.mean(a <= a[-1])), raw=True)
    raw_breadth = pd.Series("cold", index=bench.index, dtype=object)
    raw_breadth[up_ma >= 0.5] = "warm"

    # ---- 滞回确认（trend/vol/style/breadth 各组件独立）----
    trend, ev_t = hysteresis(raw_trend.reindex(bench.index).ffill(), confirm)
    vol_s, ev_v = hysteresis(raw_vol.ffill(), confirm)
    style, ev_s = hysteresis(raw_style.ffill(), confirm)
    breadth, ev_b = hysteresis(raw_breadth.ffill(), confirm)
    out = pd.DataFrame({
        "date": bench.index.strftime("%Y-%m-%d"),
        "trend": trend.values, "vol_state": vol_s.values, "style": style.values, "breadth": breadth.values,
        "close": bench.values, "ma20": ma20.values, "ma60": ma60.values, "ma20_slope": slope.values,
        "ret20": ret20.values, "vol20": vol.values, "vol_pct": vol_pct.values,
        "rs20": rs20.reindex(bench.index).values, "rs60": rs60.reindex(bench.index).values,
        "up_ratio": up_daily.reindex(bench.index).values, "up_ratio_ma": up_ma.reindex(bench.index).values,
        "amount_pct": amt_pct.reindex(bench.index).values, "amount": amt_daily.reindex(bench.index).values,
    })
    out["label"] = out["trend"].astype(str) + "|" + out["vol_state"].astype(str) + "|" + out["style"].astype(str) + "|" + out["breadth"].astype(str)
    out.attrs["events"] = ([{**e, "component": "trend"} for e in ev_t] + [{**e, "component": "vol_state"} for e in ev_v] +
                           [{**e, "component": "style"} for e in ev_s] + [{**e, "component": "breadth"} for e in ev_b])
    return out[REGIME_COLS]


def regime_label(df: pd.DataFrame) -> pd.Series:
    """状态组合标签：trend|vol_state|style|breadth。"""
    return (df["trend"].astype(str) + "|" + df["vol_state"].astype(str) + "|" +
            df["style"].astype(str) + "|" + df["breadth"].astype(str))


def confirmed_states(df: pd.DataFrame) -> pd.DataFrame:
    """返回仅含 date/trend/vol_state/style/breadth/label 的状态表（丢弃中间指标列）。"""
    cols = ["date", "trend", "vol_state", "style", "breadth", "label"]
    out = df[[c for c in cols if c in df.columns]].copy()
    if "label" not in out.columns:
        out["label"] = regime_label(out)
    return out


def save_regime(cfg: dict, df: pd.DataFrame, per_date: bool = True) -> dict:
    """落盘：data/regime/{date}.parquet（逐日快照）、data/regime/regime_all.parquet、regime_events.parquet。"""
    root = Path(cfg.get("_root", "."))
    d = root / "data" / "regime"
    d.mkdir(parents=True, exist_ok=True)
    states = confirmed_states(df).copy()
    states.attrs = {}
    if per_date:
        for _, r in states.iterrows():
            states[states["date"] == r["date"]].to_parquet(d / f"{r['date']}.parquet", index=False)
    states.to_parquet(d / "regime_all.parquet", index=False)
    ev = pd.DataFrame(df.attrs.get("events", []), columns=["date", "component", "from", "to"])
    if len(ev):
        ev["date"] = pd.to_datetime(ev["date"]).dt.strftime("%Y-%m-%d")
    ev = ev.copy()
    ev.attrs = {}
    ev.to_parquet(d / "regime_events.parquet", index=False)
    return {"dir": str(d), "n_days": int(len(states)), "n_events": int(len(ev)), "events": str(d / "regime_events.parquet")}


def load_regime(cfg: dict) -> pd.DataFrame:
    root = Path(cfg.get("_root", "."))
    p = root / "data" / "regime" / "regime_all.parquet"
    if not p.exists():
        return pd.DataFrame(columns=["date", "trend", "vol_state", "style", "breadth", "label"])
    return pd.read_parquet(p)