"""常青型策略库 v1：基本面长线组合（虚拟账户压舱石，与时效型分账）。

- 常青因子：低估值（PE/PB 倒数）、高股息、高质量（ROE）、长期趋势（120/250 日动量）；
- 组合：季度调仓（默认 60 个交易日）、低换手（缓冲区）、等权、单票 ≤ 5%（走引擎 max_weight）；
- 检视：季度/年度体检（估值分位、基本面恶化、股息中断/大降、超额多年为负告警），不做短线择时；
- 分账：常青型 50–70% + 时效型 30–50%（configs/base.yaml allocate），分别报告净值/超额/回撤。
- 基本面数据严格按公告日 point-in-time 对齐（见 liang.data.fundamental.align_pit）。
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import fundamental as F
from ..strategies import baselines as B
from ..strategies import registry as RG

EV_FACTORS = ["low_pe", "low_pb", "high_dy", "high_roe", "mom_120", "mom_250"]


# ---------------------------------------------------------------------------
# 常青因子与打分
# ---------------------------------------------------------------------------
def _zs(s: pd.Series) -> pd.Series:
    s = pd.Series(s, dtype=float)
    v = s.dropna()
    if len(v) < 3:
        return pd.Series(0.0, index=s.index)
    sd = float(v.std(ddof=0))
    if not np.isfinite(sd) or sd <= 1e-12:
        return pd.Series(0.0, index=s.index)
    return ((v - v.mean()) / sd).clip(-3, 3).reindex(s.index)


def score_from_snapshot(snap: pd.DataFrame, mom120: pd.Series | None = None,
                        mom250: pd.Series | None = None) -> pd.Series:
    """由某日 point-in-time 快照 + 长期动量计算常青综合分（越大越好）。"""
    if snap is None or len(snap) == 0:
        return pd.Series(dtype=float)
    idx = snap.index.astype(str).str.zfill(6)
    s = snap.copy()
    s.index = idx
    pe = pd.to_numeric(s.get("pe", pd.Series(np.nan, index=s.index)), errors="coerce")
    pb = pd.to_numeric(s.get("pb", pd.Series(np.nan, index=s.index)), errors="coerce")
    dy = pd.to_numeric(s.get("dividend_yield", pd.Series(np.nan, index=s.index)), errors="coerce")
    roe = pd.to_numeric(s.get("roe", pd.Series(np.nan, index=s.index)), errors="coerce")
    pyoy = pd.to_numeric(s.get("profit_yoy", pd.Series(np.nan, index=s.index)), errors="coerce")
    debt = pd.to_numeric(s.get("debt_ratio", pd.Series(np.nan, index=s.index)), errors="coerce")
    ep = pd.Series(np.where(pe > 0, 1.0 / pe, np.nan), index=s.index)
    bp = pd.Series(np.where(pb > 0, 1.0 / pb, np.nan), index=s.index)
    z_ep = _zs(ep).fillna(-1.5)
    z_bp = _zs(bp).fillna(-1.5)
    z_dy = _zs(dy).fillna(0.0)
    z_roe = _zs(roe).fillna(0.0)
    m120 = pd.Series(mom120, dtype=float).reindex(s.index) if mom120 is not None else pd.Series(np.nan, index=s.index)
    m250 = pd.Series(mom250, dtype=float).reindex(s.index) if mom250 is not None else pd.Series(np.nan, index=s.index)
    mom = m120.fillna(m250).fillna(0.0)
    z_mom = _zs(mom).fillna(0.0)
    score = 0.2 * z_ep + 0.2 * z_bp + 0.2 * z_dy + 0.2 * z_roe + 0.2 * z_mom
    # 基本面恶化惩罚
    score = score - np.where(roe < 0, 1.5, 0.0) - np.where(pyoy < -0.5, 1.5, 0.0) - np.where(debt > 0.85, 0.5, 0.0)
    return pd.Series(score.values, index=s.index, name="score")


def _momentum_wide(daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = daily.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["code"] = df["code"].astype(str).str.zfill(6)
    cw = df.pivot_table(index="date", columns="code", values="close", aggfunc="last").sort_index()
    return cw / cw.shift(120) - 1.0, cw / cw.shift(250) - 1.0


def make_evergreen_score_fn(cfg: dict, daily: pd.DataFrame, fund: pd.DataFrame):
    """返回 score_fn(d)：只用 d 当日及以前的数据（公告日 PIT + 滚动动量，因果）。"""
    m120, m250 = _momentum_wide(daily)

    def fn(d):
        ts = pd.Timestamp(d).normalize()
        snap = F.point_in_time_snapshot(fund, ts)
        if len(snap) == 0:
            return pd.Series(dtype=float)
        rows = m120.loc[ts] if ts in m120.index else None
        rows250 = m250.loc[ts] if ts in m250.index else None
        return score_from_snapshot(snap, rows, rows250)

    return fn


# ---------------------------------------------------------------------------
# 回测
# ---------------------------------------------------------------------------
def run_evergreen(cfg: dict, daily: pd.DataFrame, fund: pd.DataFrame | None = None,
                  start: str | None = None, end: str | None = None, initial_cash: float | None = None,
                  benchmark: pd.Series | None = None, top_k: int = 20, rebalance_days: int = 60,
                  report: bool = False, **run_kwargs) -> dict:
    """常青型组合回测（季度调仓、低换手、等权）。返回 {"result","summary","report","fundamental"}。"""
    if fund is None:
        fund = F.load_or_make_fundamental(cfg, daily)
    if benchmark is None:
        benchmark = B.get_benchmark(cfg, daily)
    c2 = copy.deepcopy(cfg)
    b = c2.setdefault("backtest", {})
    b.update({"top_k": int(top_k), "top_k_core": int(top_k), "rebalance_days": int(rebalance_days),
              "min_hold_days_core": int(rebalance_days), "buffer_enter": 0.8, "buffer_exit": 1.5})
    score_fn = make_evergreen_score_fn(c2, daily, fund)
    res, rp = B.run_backtest(c2, daily, score_fn, strategy_id="evergreen", start=start, end=end,
                             initial_cash=initial_cash, benchmark=benchmark, report=report,
                             title="常青型基本面长线组合", enable_core=False, enable_swing=True,
                             enable_short=False, **run_kwargs)
    sm = res.summary()
    eq = res.equity
    days = max(1, int(eq["date"].nunique()) - 1)
    sm["annual_turnover"] = float(sm.get("turnover", 0.0)) * 252.0 / days
    return {"result": res, "summary": sm, "report": rp, "fundamental": fund}


def register_evergreen(reg: RG.StrategyRegistry, strategy_id: str = "evergreen_v1",
                       name: str = "常青型基本面长线组合", **fields) -> dict:
    """把常青型策略登记到 T-18 注册表（kind=常青型，默认 candidate）。"""
    base = {"name": name, "kind": "常青型", "holding_type": "core",
            "hypothesis": "低估值+高股息+高质量(ROE)+长期趋势，长期不会过时，季度调仓低换手",
            "applicable_regime": "all",
            "invalidation_rule": "季度检视：估值极端高估/基本面恶化/股息中断/超额多年为负"}
    base.update(fields)
    return reg.register(strategy_id, **base)


# ---------------------------------------------------------------------------
# 季度/年度检视
# ---------------------------------------------------------------------------
def evergreen_review(fund: pd.DataFrame, daily: pd.DataFrame, date, holdings: list[str] | None = None,
                     metrics: dict | None = None, cfg: dict | None = None) -> dict:
    """常青组合体检（季度/年度）：估值分位、基本面恶化、股息中断/大降、超额多年为负告警。"""
    ds = pd.Timestamp(date).strftime("%Y-%m-%d")
    snap = F.point_in_time_snapshot(fund, date)
    alerts: list[dict] = []
    # 历史估值分位：按公告日推进的截面 PE 中位数序列
    f = fund.copy()
    f["ann_date"] = pd.to_datetime(f["ann_date"]).dt.normalize()
    f = f[f["ann_date"] <= pd.Timestamp(date).normalize()]
    med_hist = []
    if len(f):
        for ad, g in f.groupby("ann_date"):
            pe = pd.to_numeric(g["pe"], errors="coerce")
            pe = pe[pe > 0]
            if len(pe):
                med_hist.append(float(pe.median()))
    cur_pe = pd.to_numeric(snap.get("pe"), errors="coerce") if len(snap) else pd.Series(dtype=float)
    cur_med = float(cur_pe[cur_pe > 0].median()) if len(cur_pe) else float("nan")
    val_pct = float(np.mean(np.array(med_hist) <= cur_med)) if (med_hist and np.isfinite(cur_med)) else float("nan")

    # 逐只：最新一期 vs 上一期
    if len(fund) and (holdings is None or len(holdings)):
        codes = [str(c).zfill(6) for c in holdings] if holdings is not None else list(snap.index)
        f2 = fund.copy()
        f2["code"] = f2["code"].astype(str).str.zfill(6)
        f2["ann_date"] = pd.to_datetime(f2["ann_date"]).dt.normalize()
        for code in codes:
            g = f2[f2["code"] == code].sort_values("ann_date")
            g = g[g["ann_date"] <= pd.Timestamp(date).normalize()]
            if len(g) == 0:
                alerts.append({"code": code, "type": "missing_data", "reason": "缺少基本面数据"})
                continue
            last = g.iloc[-1]
            prev = g.iloc[-2] if len(g) >= 2 else None
            roe = float(last.get("roe", np.nan)) if pd.notna(last.get("roe", np.nan)) else None
            pyoy = float(last.get("profit_yoy", np.nan)) if pd.notna(last.get("profit_yoy", np.nan)) else None
            dy = float(last.get("dividend_yield", np.nan)) if pd.notna(last.get("dividend_yield", np.nan)) else None
            if roe is not None and roe < 0:
                alerts.append({"code": code, "type": "fundamental_deterioration", "reason": f"ROE 为负 {roe:.2%}"})
            if pyoy is not None and pyoy < -0.5:
                alerts.append({"code": code, "type": "fundamental_deterioration", "reason": f"净利同比 {pyoy:.2%}"})
            if prev is not None and dy is not None:
                pdy = float(prev.get("dividend_yield", np.nan)) if pd.notna(prev.get("dividend_yield", np.nan)) else None
                if pdy is not None and pdy > 0.01 and dy < pdy * 0.5:
                    alerts.append({"code": code, "type": "dividend_cut",
                                   "reason": f"股息率由 {pdy:.2%} 降至 {dy:.2%}（降幅超 50%）"})
    if metrics:
        if metrics.get("negative_years", 0) >= 2:
            alerts.append({"code": "*", "type": "multi_year_underperform",
                           "reason": f"超额连续 {metrics['negative_years']} 年为负，触发年度检视告警"})
        if metrics.get("rolling_excess_120d") is not None and metrics["rolling_excess_120d"] < 0:
            alerts.append({"code": "*", "type": "underperform", "reason": "近 120 日超额为负"})
    if np.isfinite(val_pct) and val_pct > 0.9:
        alerts.append({"code": "*", "type": "valuation_high", "reason": f"市场 PE 中位数处于历史 {val_pct:.0%} 分位（高估）"})
    return {"date": ds, "valuation_pct": val_pct, "median_pe": cur_med, "alerts": alerts,
            "n_alerts": len(alerts), "status": "warn" if alerts else "ok"}


# ---------------------------------------------------------------------------
# 分账报告
# ---------------------------------------------------------------------------
def _nav(obj) -> pd.Series:
    if hasattr(obj, "equity"):
        eq = obj.equity
        s = pd.Series(eq["equity"].astype(float).values, index=pd.to_datetime(eq["date"]).dt.normalize())
    else:
        s = pd.Series(obj, dtype=float)
        s.index = pd.DatetimeIndex(pd.to_datetime(s.index)).normalize()
    s = s.dropna().sort_index()
    return s / float(s.iloc[0]) if len(s) else s


def _bench_nav(benchmark) -> pd.Series | None:
    if benchmark is None:
        return None
    if hasattr(benchmark, "equity") and "benchmark" in benchmark.equity.columns:
        eq = benchmark.equity
        s = pd.Series(eq["benchmark"].astype(float).values, index=pd.to_datetime(eq["date"]).dt.normalize()).dropna()
    else:
        s = pd.Series(benchmark, dtype=float)
        s.index = pd.DatetimeIndex(pd.to_datetime(s.index)).normalize()
        s = s.dropna().sort_index()
    return s / float(s.iloc[0]) if len(s) else None


def _perf(nav: pd.Series, bench_nav: pd.Series | None) -> dict:
    days = max(1, len(nav) - 1)
    total = float(nav.iloc[-1]) - 1.0
    ann = (1.0 + total) ** (252.0 / days) - 1.0
    mdd = float((1.0 - nav / nav.cummax()).max())
    out = {"days": days, "total_return": total, "annual_return": ann, "max_drawdown": mdd}
    if bench_nav is not None and len(bench_nav) > 1:
        bt = float(bench_nav.iloc[-1]) - 1.0
        bann = (1.0 + bt) ** (252.0 / max(1, len(bench_nav) - 1)) - 1.0
        out["benchmark_annual"] = bann
        out["excess_annual"] = ann - bann
    else:
        out["benchmark_annual"] = float("nan")
        out["excess_annual"] = float("nan")
    return out


def split_accounts_report(tactical_equity, evergreen_equity, benchmark=None, cfg: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """分账报告：常青型与时效型分别给出净值/超额/回撤，并给出配置比例（默认常青 0.6 / 时效 0.4）。"""
    t = _nav(tactical_equity)
    e = _nav(evergreen_equity)
    b = _bench_nav(benchmark)
    idx = t.index.intersection(e.index)
    if b is not None:
        idx = idx.intersection(b.index)
    tab = pd.DataFrame({"tactical_nav": t.reindex(idx), "evergreen_nav": e.reindex(idx)})
    if b is not None:
        tab["benchmark_nav"] = b.reindex(idx)
        tab["tactical_excess"] = tab["tactical_nav"] / tab["benchmark_nav"] - 1.0
        tab["evergreen_excess"] = tab["evergreen_nav"] / tab["benchmark_nav"] - 1.0
    else:
        tab["benchmark_nav"] = np.nan
        tab["tactical_excess"] = np.nan
        tab["evergreen_excess"] = np.nan
    tab = tab.reset_index().rename(columns={"index": "date"})
    tab["date"] = pd.to_datetime(tab["date"]).dt.strftime("%Y-%m-%d")
    b_aligned = tab.set_index("date")["benchmark_nav"] if b is not None else None
    t_nav = pd.Series(tab["tactical_nav"].values, index=tab["date"])
    e_nav = pd.Series(tab["evergreen_nav"].values, index=tab["date"])
    b_nav = pd.Series(tab["benchmark_nav"].values, index=tab["date"]) if b is not None else None
    alloc = ((cfg or {}).get("allocate", {}) or {})
    ew = alloc.get("evergreen_weight", [0.5, 0.7])
    tw = alloc.get("tactical_weight", [0.3, 0.5])
    summary = {
        "tactical": _perf(t_nav, b_nav),
        "evergreen": _perf(e_nav, b_nav),
        "weights": {"evergreen": float(np.mean(ew)), "tactical": float(np.mean(tw)),
                    "evergreen_range": list(ew), "tactical_range": list(tw)},
        "days": int(len(tab)),
    }
    return tab, summary


# ---------------------------------------------------------------------------
# CLI: liang backtest --strategy evergreen
# ---------------------------------------------------------------------------
def cmd_backtest_evergreen(cfg: dict, args) -> int:
    from ..data import store, sources
    daily = store.read_daily(cfg)
    if len(daily) == 0:
        daily = sources.make_synthetic_daily(n_stocks=40, n_days=420, seed=42)
        store.write_daily(daily, cfg)
    fund = F.load_or_make_fundamental(cfg, daily)
    out = run_evergreen(cfg, daily, fund=fund, start=getattr(args, "start", None), end=getattr(args, "end", None),
                        top_k=int(getattr(args, "top_k", 20) or 20))
    sm = out["summary"]
    print(f"[evergreen] 常青型季度调仓回测：年化 {sm['annual_return']:.2%}，超额 {sm['excess_annual']:.2%}，"
          f"最大回撤 {sm['max_drawdown']:.2%}，换手 {sm['turnover']:.2f}，年化换手 {sm['annual_turnover']:.2f}，成交 {sm['trades']} 笔")
    return 0