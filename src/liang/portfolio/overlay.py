"""多策略叠加（S4-a）：子策略标准化打分 → 等权/ICIR 加权 → 合成单一 score，不做资金分仓。

- 子策略对应三类持有：``core`` 长期趋势/质量倾向、``swing`` 反转/动量（5 日）、``short`` 短线（T 买 T+1 卖，独立统计）。
- 每个子策略的原始分数先做横截面 zscore，再按权重相加得到唯一 score 交给回测引擎（引擎内部仍按 core/swing/short 规则执行）。
- 短线子策略单独做成本后回测：年化为负则不参与合成（关闭）。
- 另提供持有期分布报告（1 日 / 2–5 日 / 6–20 日 / 20 日以上）。
"""
from __future__ import annotations

from typing import Callable, Mapping

import numpy as np
import pandas as pd

from ..strategies import baselines as B

ScoreFn = Callable[[object], pd.Series]


# ---------------------------------------------------------------------------
# 打分标准化与合成
# ---------------------------------------------------------------------------
def standardize_scores(scores: pd.Series | Mapping[str, float] | None) -> pd.Series:
    """横截面 zscore（sec 级）；标准差为 0 或样本不足时返回 0 分。"""
    if scores is None:
        return pd.Series(dtype=float)
    s = pd.Series(scores, dtype=float).dropna()
    if len(s) == 0:
        return pd.Series(dtype=float)
    s.index = s.index.astype(str).str.zfill(6)
    sd = float(s.std(ddof=0))
    if not np.isfinite(sd) or sd <= 1e-12:
        return pd.Series(0.0, index=s.index)
    z = (s - float(s.mean())) / sd
    return z.clip(-3.0, 3.0)


def zscore_score_fn(score_fn: ScoreFn) -> ScoreFn:
    """把任意原始打分函数包成每日横截面 zscore 版本。"""
    def fn(d):
        return standardize_scores(score_fn(d))
    return fn


def combine_score_fns(score_fns: Mapping[str, ScoreFn], weights: Mapping[str, float] | None = None) -> ScoreFn:
    """按权重合成多个子策略打分函数（各自先 zscore），返回单一 score_fn。"""
    names = list(score_fns)
    w = {k: float((weights or {}).get(k, 1.0)) for k in names}
    tot = sum(abs(v) for v in w.values())
    if tot <= 0:
        w = {k: 1.0 for k in names}
        tot = float(len(names))
    w = {k: v / tot for k, v in w.items()}

    def fn(d):
        acc: pd.Series | None = None
        for k in names:
            z = standardize_scores(score_fns[k](d))
            if len(z) == 0:
                continue
            z = z * w[k]
            acc = z if acc is None else acc.add(z, fill_value=0.0)
        return acc if acc is not None else pd.Series(dtype=float)

    return fn


def _close_wide(daily: pd.DataFrame) -> pd.DataFrame:
    df = daily.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["code"] = df["code"].astype(str).str.zfill(6)
    return df.pivot_table(index="date", columns="code", values="close", aggfunc="last").sort_index()


def _spearman(x: pd.Series, y: pd.Series) -> float:
    a = pd.concat([x, y], axis=1, join="inner").dropna()
    if len(a) < 5:
        return float("nan")
    return float(a.iloc[:, 0].corr(a.iloc[:, 1], method="spearman"))


def score_ic_series(score_fn: ScoreFn, daily: pd.DataFrame, horizon: int = 5,
                    dates: list | None = None) -> pd.Series:
    """逐日 RankIC 序列（score_fn 当日打分 vs 未来 horizon 日收益）。"""
    cw = _close_wide(daily)
    fwd = cw.shift(-horizon) / cw - 1.0
    if dates is None:
        dates = list(cw.index)
    out: dict = {}
    for d in dates:
        ts = pd.Timestamp(d).normalize()
        if ts not in fwd.index:
            continue
        try:
            s = score_fn(ts)
        except Exception:
            s = None
        if s is None or len(s) == 0:
            continue
        s = pd.Series(s, dtype=float).dropna()
        s.index = s.index.astype(str).str.zfill(6)
        ic = _spearman(s, fwd.loc[ts])
        if np.isfinite(ic):
            out[ts] = ic
    return pd.Series(out, dtype=float).sort_index()


def compute_icir_weights(score_fns: Mapping[str, ScoreFn], daily: pd.DataFrame, horizon: int = 5,
                         lookback: int = 120, as_of=None, min_obs: int = 8) -> pd.Series:
    """用历史已实现 IC 估计各子策略权重：weight = clip(ICIR, 0, ∞)，归一化；全 ≤0 时退化等权。

    as_of 给定时只使用 ≤ as_of 的日期（避免未来函数）；样本不足 min_obs 的子策略权重记 0（若全为 0 则等权）。
    """
    cw = _close_wide(daily)
    end_idx = cw.index[cw.index <= pd.Timestamp(as_of).normalize()] if as_of is not None else cw.index
    # 只用标签已实现的日期（留出 horizon 天）
    valid_dates = [d for d in end_idx if cw.index.get_loc(d) + horizon < len(cw)]
    if lookback and lookback > 0:
        valid_dates = valid_dates[-int(lookback):]
    icir = {}
    for k, fn in score_fns.items():
        ic = score_ic_series(fn, daily, horizon, valid_dates)
        if len(ic) < min_obs:
            icir[k] = 0.0
            continue
        sd = float(ic.std(ddof=1))
        icir[k] = float(ic.mean() / sd) if sd > 1e-12 else 0.0
    raw = pd.Series({k: max(0.0, float(v)) for k, v in icir.items()}, dtype=float)
    if raw.sum() <= 1e-12:
        return pd.Series(1.0 / len(score_fns), index=list(score_fns))
    return raw / raw.sum()


# ---------------------------------------------------------------------------
# 子策略默认构造
# ---------------------------------------------------------------------------
def default_sub_strategies(daily: pd.DataFrame) -> dict[str, ScoreFn]:
    """默认三类子策略：core=长期动量(60/120日)，swing=20日反转+低换手，short=5日强反转。"""
    return {
        "core": B.make_score_fn(daily, ["mom_120", "mom_60"]),
        "swing": B.make_score_fn(daily, ["rev_20", "turnover_mean_20"]),
        "short": B.make_score_fn(daily, ["rev_20"]),
    }


def _daily_returns(res) -> pd.Series:
    eq = res.equity.copy()
    eq["date"] = pd.to_datetime(eq["date"]).dt.normalize()
    s = eq.set_index("date")["equity"].astype(float)
    return s.pct_change()


def ensemble_backtest(cfg: dict, daily: pd.DataFrame, score_fns: Mapping[str, ScoreFn] | None = None,
                      weights: str | Mapping[str, float] = "equal",
                      horizon: int = 5, ic_lookback: int = 120,
                      start: str | None = None, end: str | None = None,
                      initial_cash: float | None = None, benchmark: pd.Series | None = None,
                      run_short: bool = True, short_strategy: str = "short",
                      **run_kwargs) -> dict:
    """多策略叠加回测（S4）。

    Returns dict:
      ensemble: BacktestResult（合成后的单一 score 回测）
      summary: 合成策略 summary
      subs: {name: {"summary", "result", "ic_mean", "weight"}}
      weights: {name: float}
      short: {"summary","annual_return_after_cost","enabled"}
      short_enabled: bool（短线成本后年化为负 → 关闭，不参与合成）
      corr: DataFrame（合成与各子策略日收益相关系数）
      beats_all_subs: bool（合成年化超额 ≥ 任一单子策略年化超额）
    """
    if score_fns is None:
        score_fns = default_sub_strategies(daily)
    score_fns = dict(score_fns)
    if benchmark is None:
        benchmark = B.get_benchmark(cfg, daily)
    # 1) 权重
    if isinstance(weights, str):
        if weights.lower() == "icir":
            w_s = compute_icir_weights(score_fns, daily, horizon=horizon, lookback=ic_lookback, as_of=start)
        else:
            w_s = pd.Series(1.0 / len(score_fns), index=list(score_fns))
    else:
        w_s = pd.Series({k: float(weights.get(k, 0.0)) for k in score_fns}, dtype=float)
        ssum = float(w_s.sum())
        w_s = w_s / ssum if ssum > 0 else pd.Series(1.0 / len(score_fns), index=list(score_fns))
    w_map = {k: float(v) for k, v in w_s.items()}

    # 2) 各子策略独立回测（同一引擎规则）
    subs: dict = {}
    rets: dict[str, pd.Series] = {}
    for k, fn in score_fns.items():
        res, _ = B.run_backtest(cfg, daily, zscore_score_fn(fn), strategy_id=f"sub_{k}", start=start, end=end,
                                initial_cash=initial_cash, benchmark=benchmark, report=False, **run_kwargs)
        sm = res.summary()
        ic = score_ic_series(fn, daily, horizon=horizon)
        subs[k] = {"summary": sm, "result": res, "ic_mean": float(ic.mean()) if len(ic) else float("nan"),
                   "weight": w_map.get(k, 0.0)}
        rets[k] = _daily_returns(res)

    # 3) 短线子策略单独核算：成本后年化为负 → 关闭
    short_on = bool(run_short and short_strategy in score_fns)
    short_report: dict = {"enabled": False, "annual_return_after_cost": float("nan")}
    if run_short and short_strategy in score_fns:
        sres, _ = B.run_backtest(cfg, daily, zscore_score_fn(score_fns[short_strategy]), strategy_id="short_only",
                                 start=start, end=end, initial_cash=initial_cash, benchmark=benchmark, report=False,
                                 enable_core=False, enable_swing=False, enable_short=True, **run_kwargs)
        ssm = sres.summary()
        short_report = {"summary": ssm, "annual_return_after_cost": float(ssm.get("annual_return", 0.0)),
                        "enabled": bool(float(ssm.get("annual_return", 0.0)) > 0)}
        if not short_report["enabled"]:
            short_on = False

    # 4) 合成单一 score 回测（不做资金分仓；short 成本后为负则关闭）
    comb = combine_score_fns(score_fns, w_map)
    kw = dict(run_kwargs)
    kw["enable_short"] = short_on
    ens_res, _ = B.run_backtest(cfg, daily, comb, strategy_id="ensemble", start=start, end=end,
                                initial_cash=initial_cash, benchmark=benchmark, report=False, **kw)
    ens_sm = ens_res.summary()
    rets["ensemble"] = _daily_returns(ens_res)
    ret_df = pd.DataFrame(rets).dropna(how="all")
    corr = ret_df.corr()

    sub_excess = [s["summary"].get("excess_annual", float("nan")) for s in subs.values()]
    ens_ex = ens_sm.get("excess_annual", float("nan"))
    finite_sub = [v for v in sub_excess if v is not None and np.isfinite(v)]
    beats_all = bool(np.isfinite(ens_ex) and all(ens_ex >= v - 1e-12 for v in finite_sub)) if finite_sub else False

    return {
        "ensemble": ens_res,
        "summary": ens_sm,
        "subs": subs,
        "weights": w_map,
        "short": short_report,
        "short_enabled": bool(short_on),
        "corr": corr,
        "beats_all_subs": beats_all,
    }


# ---------------------------------------------------------------------------
# 持有期分布
# ---------------------------------------------------------------------------
HOLD_BUCKETS = [("1日", 1, 1), ("2-5日", 2, 5), ("6-20日", 6, 20), ("20日以上", 21, 10**9)]


def hold_period_distribution(result_or_trades) -> pd.DataFrame:
    """持有期分布报告：1 日 / 2–5 日 / 6–20 日 / 20 日以上 各占比、收益贡献。"""
    tr = result_or_trades.trades if hasattr(result_or_trades, "trades") else result_or_trades
    cols = ["bucket", "trades", "pct", "pnl", "pnl_share", "avg_hold_days"]
    if tr is None or len(tr) == 0:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(tr).copy()
    if "side" in df.columns and len(df):
        # 回测 trades 同时含 buy/sell：持有期只统计已平仓的卖出单（买入单 hold_days=0，不能计入分母）
        df = df[df["side"].astype(str).str.lower() == "sell"].copy()
    if len(df) == 0 or "hold_days" not in df.columns:
        return pd.DataFrame(columns=cols)
    hd = pd.to_numeric(df["hold_days"], errors="coerce").fillna(0)
    pnl = pd.to_numeric(df.get("pnl", pd.Series(0.0, index=df.index)), errors="coerce").fillna(0.0)
    rows = []
    n = len(df)
    total_pnl = float(pnl.sum())
    for name, lo, hi in HOLD_BUCKETS:
        m = (hd >= lo) & (hd <= hi)
        cnt = int(m.sum())
        p = float(pnl[m].sum())
        rows.append({"bucket": name, "trades": cnt, "pct": cnt / n if n else 0.0, "pnl": p,
                     "pnl_share": (p / total_pnl) if abs(total_pnl) > 1e-12 else 0.0,
                     "avg_hold_days": float(hd[m].mean()) if cnt else 0.0})
    return pd.DataFrame(rows, columns=cols)


def hold_period_report(result_or_trades, path=None) -> pd.DataFrame:
    """生成持有期分布表（可选写 Markdown）。"""
    tab = hold_period_distribution(result_or_trades)
    if path:
        lines = ["# 持有期分布报告", "", "| 持有期 | 成交笔数 | 占比 | 收益贡献(金额) | 收益占比 | 平均持有天数 |",
                 "| --- | --- | --- | --- | --- | --- |"]
        for _, r in tab.iterrows():
            lines.append(f"| {r['bucket']} | {r['trades']} | {r['pct']:.2%} | {r['pnl']:.2f} | {r['pnl_share']:.2%} | {r['avg_hold_days']:.1f} |")
        from pathlib import Path
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tab