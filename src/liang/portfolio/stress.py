"""压力区间回测（S4-b）：在极端行情区间上检验策略超额与回撤。

默认四个压力区间（数据未覆盖则如实标记 ``数据未覆盖``，不臆造）：
2015 股灾后（2015-06~2015-09）、2018 全年、2021-12~2022-04、2024-01~2024-02（微盘股流动性危机）。
验收口径：压力区间最大回撤 < 25%。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..strategies import baselines as B

STRESS_WINDOWS: list[dict] = [
    {"name": "2015 股灾后", "start": "2015-06-01", "end": "2015-09-30"},
    {"name": "2018 全年", "start": "2018-01-01", "end": "2018-12-31"},
    {"name": "2021-12~2022-04", "start": "2021-12-01", "end": "2022-04-30"},
    {"name": "2024 微盘股流动性危机", "start": "2024-01-01", "end": "2024-02-28"},
]

STRESS_MDD_LIMIT = 0.25


def _date_coverage(daily: pd.DataFrame, start: str, end: str) -> int:
    d = pd.to_datetime(daily["date"]).dt.normalize()
    m = (d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))
    return int(d[m].nunique())


def stress_test(cfg: dict, daily: pd.DataFrame, score_fn, benchmark: pd.Series | None = None,
                windows: list[dict] | None = None, initial_cash: float | None = None,
                min_days: int = 10, mdd_limit: float = STRESS_MDD_LIMIT,
                **run_kwargs) -> tuple[pd.DataFrame, dict]:
    """逐压力区间回测，返回 (DataFrame, 汇总 dict)。

    DataFrame 列：window, start, end, days, status, strategy_return, benchmark_return, excess, max_drawdown, passed
    """
    wins = windows or STRESS_WINDOWS
    if benchmark is None:
        benchmark = B.get_benchmark(cfg, daily)
    cols = ["window", "start", "end", "days", "status", "strategy_return", "benchmark_return",
            "excess", "max_drawdown", "passed"]
    rows: list[dict] = []
    for w in wins:
        name, s, e = w.get("name", f"{w['start']}~{w['end']}"), str(w["start"]), str(w["end"])
        days = _date_coverage(daily, s, e)
        if days < int(min_days):
            rows.append({"window": name, "start": s, "end": e, "days": days, "status": "数据未覆盖",
                         "strategy_return": np.nan, "benchmark_return": np.nan, "excess": np.nan,
                         "max_drawdown": np.nan, "passed": None})
            continue
        res, _ = B.run_backtest(cfg, daily, score_fn, strategy_id="stress", start=s, end=e,
                                initial_cash=initial_cash, benchmark=benchmark, report=False, **run_kwargs)
        sm = res.summary()
        eq = res.equity
        mdd = float(sm.get("max_drawdown", np.nan))
        rows.append({"window": name, "start": s, "end": e, "days": days, "status": "已回测",
                     "strategy_return": float(sm.get("total_return", np.nan)),
                     "benchmark_return": float(sm.get("benchmark_return", np.nan)),
                     "excess": float(sm.get("total_return", np.nan) - (sm.get("benchmark_return", 0.0) or 0.0)),
                     "max_drawdown": mdd, "passed": bool(np.isfinite(mdd) and mdd < float(mdd_limit))})
    tab = pd.DataFrame(rows, columns=cols)
    covered = tab[tab["status"] == "已回测"]
    summary = {
        "n_windows": len(tab),
        "n_covered": int(len(covered)),
        "all_passed": bool(len(covered) > 0 and bool(covered["passed"].all()) and len(covered) == len(tab)),
        "covered_passed": bool(len(covered) > 0 and bool(covered["passed"].all())),
        "max_mdd": float(covered["max_drawdown"].max()) if len(covered) else float("nan"),
        "mdd_limit": float(mdd_limit),
    }
    return tab, summary


def stress_report(tab: pd.DataFrame, summary: dict | None = None, path=None) -> Path | None:
    lines = ["# 压力测试报告", "",
             "| 区间 | 起止 | 交易日数 | 状态 | 策略收益 | 基准收益 | 超额 | 最大回撤 | 是否通过(<25%) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for _, r in tab.iterrows():
        def fmt(v, pct=True):
            if v is None or (isinstance(v, float) and np.isnan(v)):
                return "—"
            return f"{v:.2%}" if pct else str(v)
        lines.append(f"| {r['window']} | {r['start']}~{r['end']} | {r['days']} | {r['status']} | "
                     f"{fmt(r['strategy_return'])} | {fmt(r['benchmark_return'])} | {fmt(r['excess'])} | "
                     f"{fmt(r['max_drawdown'])} | {'是' if r['passed'] else ('否' if r['passed'] is False else '—')} |")
    if summary:
        lines += ["", f"- 覆盖区间：{summary.get('n_covered')}/{summary.get('n_windows')}，"
                      f"覆盖区间最大回撤：{summary.get('max_mdd', float('nan')):.2%}（阈值 {summary.get('mdd_limit', 0.25):.0%}）",
                  f"- 覆盖区间是否全部通过：{'是' if summary.get('covered_passed') else '否'}"]
    if path is None:
        return None
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p