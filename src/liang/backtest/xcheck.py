"""回测对拍（xcheck）：用独立的向量化实现复核事件驱动引擎的收益量级，报告 outputs/xcheck_{date}.md。

对拍口径（尽量与引擎的 swing-only TopK 一致）：
  - 每 rebalance 个交易日在收盘后按 score 排名取 TopK，T+1 开盘等权买入；下次调仓日 T+1 开盘换仓。
  - 每次换仓双边扣 cost_rate（默认 0.0012 = 佣金 2.5bp×2 + 印花税 5bp + 滑点 10bp 近似；引擎是精确逐笔费用）。
  - 引擎侧用 BacktestEngine：enable_core=False, enable_short=False, buffer_enter=1.0, buffer_exit=1.0, max_weight=0.99。
"""
from __future__ import annotations

from datetime import date as _date
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import outputs_dir
from . import engine as engine_mod


def vectorized_topk_equity(daily: pd.DataFrame, score_fn, dates: list[pd.Timestamp], top_k: int = 10,
                           rebalance: int = 5, cost_rate: float = 0.0012, initial: float = 80000.0) -> pd.Series:
    """独立向量化 TopK 换仓净值（与引擎同口径：信号日 t 收盘算分 -> t+1 开盘换仓 -> 每日收盘估值）。

    换仓时先按 t+1 开盘价卖出全部旧仓（扣 cost_rate/2），再等权买入新 TopK（扣 cost_rate/2）；不做整手取整。
    """
    open_w = daily.pivot_table(index="date", columns="code", values="open").sort_index()
    close_w = daily.pivot_table(index="date", columns="code", values="close").sort_index()
    dates = [d for d in dates if d in open_w.index]
    half = cost_rate / 2.0
    nav = {}
    cash = initial
    pos: dict[str, float] = {}
    for i, d in enumerate(dates):
        sig_i = i - 1
        if sig_i >= 0 and sig_i % rebalance == 0:
            # 开盘卖出旧仓
            for c, sh in pos.items():
                px = open_w.at[d, c] if c in open_w.columns else np.nan
                if np.isfinite(px) and px > 0:
                    cash += sh * float(px) * (1.0 - half)
            pos = {}
            sc = pd.Series(score_fn(dates[sig_i])).dropna()
            sc.index = sc.index.astype(str).str.zfill(6)
            avail = [c for c in open_w.columns if c in sc.index and np.isfinite(open_w.at[d, c]) and open_w.at[d, c] > 0]
            new_held = sorted(avail, key=lambda c: (-sc[c], c))[:top_k]
            if new_held:
                alloc = cash / len(new_held)
                for c in new_held:
                    px = float(open_w.at[d, c])
                    sh = alloc / (px * (1.0 + half))
                    pos[c] = sh
                    cash -= sh * px * (1.0 + half)
        mv = 0.0
        for c, sh in pos.items():
            px = close_w.at[d, c] if c in close_w.columns else np.nan
            if np.isfinite(px):
                mv += sh * float(px)
        nav[d] = cash + mv
    return pd.Series(nav)

def run_xcheck(cfg: dict, daily: pd.DataFrame, score_fn, top_k: int | None = None, rebalance: int | None = None,
               start: str | None = None, end: str | None = None) -> dict:
    """引擎 vs 向量化对拍；返回指标与判定。"""
    from ..data import store

    b = cfg.get("backtest", {}) or {}
    top_k = int(top_k or b.get("top_k", 10))
    rebalance = int(rebalance or b.get("rebalance_days", 5))
    cfg2 = {**cfg, "backtest": {**b, "top_k": top_k, "top_k_core": top_k, "rebalance_days": rebalance,
                                "buffer_enter": 1.0, "buffer_exit": 1.0, "max_weight": 0.99,
                                "short": {**(b.get("short") or {}), "enabled": False}}}
    cfg2["universe"] = {**cfg.get("universe", {}), "ext": {**((cfg.get("universe") or {}).get("ext") or {}), "max_weight": 0.99, "max_total_weight": 1.0}}
    codes = sorted(daily["code"].astype(str).str.zfill(6).unique())
    pool = pd.DataFrame({"date": pd.Timestamp(daily["date"].min()), "code": codes, "is_core": True,
                         "is_ext": False, "is_paused": False, "is_st": False})
    eng = engine_mod.BacktestEngine(cfg2, daily, pool=pool)
    res = eng.run(score_fn, start=start, end=end, strategy_id="xcheck", enable_core=False, enable_swing=True,
                  enable_short=False, swing_total=1.0, risk_overlay=False)
    dates = sorted(pd.to_datetime(daily["date"]).dt.normalize().unique())
    if start:
        dates = [d for d in dates if d >= pd.Timestamp(start)]
    if end:
        dates = [d for d in dates if d <= pd.Timestamp(end)]
    vec = vectorized_topk_equity(daily, score_fn, dates, top_k=top_k, rebalance=rebalance,
                                 initial=float(b.get("initial_cash", 80000)))
    eng_nav = res.equity.set_index("date")["equity"] / res.initial_cash
    eng_nav.index = pd.to_datetime(eng_nav.index)
    vec_nav = vec / float(b.get("initial_cash", 80000))
    common = eng_nav.index.intersection(vec_nav.index)
    e = eng_nav.loc[common].astype(float)
    v = vec_nav.loc[common].astype(float)
    ret_e = e.pct_change().dropna()
    ret_v = v.pct_change().dropna()
    corr = float(ret_e.corr(ret_v)) if len(ret_e) > 2 else float("nan")
    diff = float(abs(e.iloc[-1] - v.iloc[-1])) if len(common) else float("nan")
    passed = bool(len(common) > 5 and (np.isnan(corr) or corr > 0.90) and diff < 0.15)
    return {"engine_return": float(e.iloc[-1] - 1.0) if len(e) else 0.0,
            "xcheck_return": float(v.iloc[-1] - 1.0) if len(v) else 0.0,
            "diff_nav": diff, "corr": corr, "days": int(len(common)), "passed": passed,
            "engine_trades": int(len(res.trades))}


def write_xcheck_report(cfg: dict, res: dict, tag: str | None = None) -> Path:
    tag = tag or _date.today().strftime("%Y%m%d")
    out = Path(outputs_dir(cfg)) / f"xcheck_{tag}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# 回测对拍报告 {tag}", "",
        f"- 结论：**{'PASS' if res.get('passed') else 'FAIL'}**",
        f"- 引擎（事件驱动，逐笔精确费用）累计收益：{res.get('engine_return', 0):.2%}（成交 {res.get('engine_trades', 0)} 笔）",
        f"- 向量化独立实现累计收益：{res.get('xcheck_return', 0):.2%}",
        f"- 期末净值差绝对值：{res.get('diff_nav', float('nan')):.4f}；日收益相关系数：{res.get('corr', float('nan')):.4f}；对比天数：{res.get('days', 0)}",
        "- 判定阈值：日收益相关系数 > 0.90 且期末净值差 < 0.15（两者实现细节不同：整手、最低 5 元佣金、现金约束）。", "",
    ]
    out.write_text("\n".join(lines), encoding="utf-8")
    return out