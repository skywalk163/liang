"""策略×状态绩效矩阵与状态自适应权重。

- strategy_regime_matrix：按 (strategy_id, regime) 统计历史超额年化/累计、最大回撤、胜率、样本天数；
  样本天数 < min_days（默认 60）标记 ``insufficient``，不参与加权。
- dynamic_weights：weight_i = base_weight_i × multiplier；状态匹配且样本充足 → 1.0；
  不匹配 → mismatch_mult（默认 0.5）；样本不足 → 1.0（不惩罚，不参与加权判断）；归一化到总仓位上限。
- adaptive_backtest：状态自适应模式回测 vs 静态模式对比（权重只用当日及以前的历史绩效矩阵，无未来函数）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..strategies import baselines as B
from . import detector as DET


def _max_drawdown(cum: pd.Series) -> float:
    if cum is None or len(cum) == 0:
        return float("nan")
    c = pd.Series(cum, dtype=float).dropna()
    if len(c) == 0:
        return float("nan")
    nav = 1.0 + c
    peak = nav.cummax()
    return float((1.0 - nav / peak).max())


def strategy_regime_matrix(excess: pd.DataFrame | dict, regime_df: pd.DataFrame,
                           regime_col: str = "label", min_days: int = 60,
                           periods_per_year: int = 252) -> pd.DataFrame:
    """按 (strategy_id, regime) 统计历史绩效。excess 为 index=date、columns=strategy_id 的日度超额收益。

    列：strategy_id, regime, days, annual_excess, total_excess, max_drawdown, win_rate, sufficient, status
    样本不足（days < min_days）→ sufficient=False, status="insufficient"。
    """
    ex = pd.DataFrame(excess).copy()
    if isinstance(ex, dict):
        ex = pd.DataFrame(ex)
    cols = ["strategy_id", "regime", "days", "annual_excess", "total_excess", "max_drawdown", "win_rate",
            "sufficient", "status"]
    if ex is None or len(ex) == 0 or regime_df is None or len(regime_df) == 0:
        return pd.DataFrame(columns=cols)
    ex.index = pd.to_datetime(ex.index).normalize()
    rg = regime_df.copy()
    rg["date"] = pd.to_datetime(rg["date"]).dt.normalize()
    if regime_col not in rg.columns:
        rg[regime_col] = DET.regime_label(rg)
    rg = rg.drop_duplicates("date", keep="last").set_index("date")[regime_col]
    common = ex.index.intersection(rg.index)
    ex = ex.loc[common]
    r = rg.loc[common]
    rows = []
    for sid in ex.columns:
        s = pd.to_numeric(ex[sid], errors="coerce").dropna()
        rr = r.reindex(s.index)
        for regime, grp in s.groupby(rr):
            if regime is None or (isinstance(regime, float) and np.isnan(regime)):
                continue
            g = grp.sort_index()
            n = int(len(g))
            tot = float(np.prod(1.0 + g.values) - 1.0) if n else float("nan")
            ann = float(np.mean(g.values) * periods_per_year) if n else float("nan")
            mdd = _max_drawdown((1.0 + g).cumprod() - 1.0)
            win = float((g > 0).mean()) if n else float("nan")
            suf = n >= int(min_days)
            rows.append({"strategy_id": str(sid), "regime": str(regime), "days": n, "annual_excess": ann,
                         "total_excess": tot, "max_drawdown": mdd, "win_rate": win, "sufficient": bool(suf),
                         "status": "ok" if suf else "insufficient"})
    out = pd.DataFrame(rows, columns=cols)
    if len(out):
        out = out.sort_values(["strategy_id", "days"], ascending=[True, False]).reset_index(drop=True)
    return out


def regime_multiplier(strategy_id: str, current_regime: str, matrix: pd.DataFrame,
                      applicable: set[str] | list[str] | str | None = None,
                      mismatch_mult: float = 0.5) -> tuple[float, str]:
    """返回 (乘数, 说明)。

    - applicable 指定该策略适用的状态（含当前状态的 trend/vol/style/breadth 子串或完整 label）且样本充足 → 1.0；
    - 样本不足 → (1.0, "insufficient")（不参与加权判断）；
    - 不匹配 → (mismatch_mult, "mismatch")；
    - applicable 为 None → 只要样本充足就视为匹配。
    """
    if matrix is None or len(matrix) == 0:
        return 1.0, "no_matrix"
    sub = matrix[(matrix["strategy_id"].astype(str) == str(strategy_id)) & (matrix["regime"].astype(str) == str(current_regime))]
    if len(sub) == 0:
        # 该策略在当前组合状态下没有历史样本（样本不足不惩罚）；但若明确不适用当前状态，仍按 mismatch 处理
        own = matrix[matrix["strategy_id"].astype(str) == str(strategy_id)]
        if len(own) == 0 or applicable is None:
            return 1.0, "no_history" if len(own) == 0 else "insufficient"
        if _matches(applicable, current_regime):
            return 1.0, "insufficient"
        return float(mismatch_mult), "mismatch"
    row = sub.iloc[0]
    if not bool(row["sufficient"]):
        return 1.0, "insufficient"
    if applicable is None:
        return 1.0, "match"
    if _matches(applicable, current_regime):
        return 1.0, "match"
    return float(mismatch_mult), "mismatch"


def _matches(applicable, current_regime: str) -> bool:
    if isinstance(applicable, str):
        apps = {x.strip() for x in applicable.replace("，", ",").split(",") if x.strip()}
    else:
        apps = set(applicable)
    cur_parts = set(str(current_regime).split("|"))
    for a in apps:
        a = str(a)
        if a == str(current_regime) or a in cur_parts or a in ("all", "any"):
            return True
    return False


def dynamic_weights(base_weights: dict[str, float], current_regime: str, matrix: pd.DataFrame,
                    applicable: dict[str, set | str] | None = None,
                    mismatch_mult: float = 0.5, total_cap: float = 1.0) -> dict[str, float]:
    """weight_i = base_i × regime_multiplier_i，归一化到 total_cap；确保结果不含主观预测。"""
    raw = {}
    for sid, bw in base_weights.items():
        bw = float(bw)
        if bw <= 0:
            continue
        app = None if applicable is None else applicable.get(sid)
        mult, _ = regime_multiplier(sid, current_regime, matrix, applicable=app, mismatch_mult=mismatch_mult)
        raw[sid] = bw * mult
    tot = sum(raw.values())
    if tot <= 1e-12:
        return {sid: 0.0 for sid in base_weights}
    scale = float(total_cap)
    if tot > scale:  # 归一化到总仓位上限
        return {sid: raw.get(sid, 0.0) * scale / tot for sid in base_weights}
    return {sid: raw.get(sid, 0.0) for sid in base_weights}


def _zscore_fn(fn, d):
    s = fn(pd.Timestamp(d).normalize())
    if s is None or len(s) == 0:
        return pd.Series(dtype=float)
    s = pd.Series(s, dtype=float).dropna()
    s.index = s.index.astype(str).str.zfill(6)
    sd = float(s.std(ddof=0))
    if not np.isfinite(sd) or sd <= 1e-12:
        return pd.Series(0.0, index=s.index)
    return ((s - s.mean()) / sd).clip(-3, 3)


def adaptive_backtest(cfg: dict, daily: pd.DataFrame, score_fns: dict, regime_df: pd.DataFrame | None = None,
                      base_weights: dict[str, float] | None = None,
                      applicable: dict[str, set | str] | None = None,
                      start: str | None = None, end: str | None = None,
                      initial_cash: float | None = None, benchmark: pd.Series | None = None,
                      min_days: int = 60, mismatch_mult: float = 0.5, total_cap: float = 1.0,
                      **run_kwargs) -> dict:
    """状态自适应模式 vs 静态模式回测对比。

    自适应：每个调仓日 d 用截至 d 前一交易日的历史超额 × 状态矩阵（无未来函数）决定各子策略权重，
    再对子策略横截面 zscore 加权合成单一 score 交给回测引擎。
    """
    if benchmark is None:
        benchmark = B.get_benchmark(cfg, daily)
    if regime_df is None:
        regime_df = DET.detect_regime(daily, benchmark=benchmark, cfg=cfg)
    bw = dict(base_weights) if base_weights else {k: 1.0 / len(score_fns) for k in score_fns}
    names = [k for k in score_fns if k in bw]

    # 子策略各自回测 → 日度超额收益（用于矩阵）
    sub_ex = {}
    for k in names:
        res, _ = B.run_backtest(cfg, daily, lambda d, _f=score_fns[k]: _zscore_fn(_f, d), strategy_id=f"sub_{k}",
                                start=start, end=end, initial_cash=initial_cash, benchmark=benchmark,
                                report=False, **run_kwargs)
        eq = res.equity.copy()
        eq["date"] = pd.to_datetime(eq["date"]).dt.normalize()
        e = eq.set_index("date")
        strat_r = e["equity"].astype(float).pct_change()
        bm_r = e["benchmark"].astype(float).pct_change() if "benchmark" in e.columns else 0.0
        sub_ex[k] = strat_r - bm_r
    ex_df = pd.DataFrame(sub_ex).dropna(how="all")

    rg = regime_df.copy()
    rg["date"] = pd.to_datetime(rg["date"]).dt.normalize()
    if "label" not in rg.columns:
        rg["label"] = DET.regime_label(rg)
    label_map = rg.drop_duplicates("date", keep="last").set_index("date")["label"]

    # 静态模式：固定 base_weights
    static_fn = _combine(score_fns, {k: bw[k] for k in names})
    static_res, _ = B.run_backtest(cfg, daily, static_fn, strategy_id="regime_static", start=start, end=end,
                                   initial_cash=initial_cash, benchmark=benchmark, report=False, **run_kwargs)
    static_sm = static_res.summary()

    # 自适应：按日期缓存权重（历史 ≤ 前一日）
    wt_cache: dict[pd.Timestamp, dict[str, float]] = {}

    def weights_for(ts: pd.Timestamp) -> dict[str, float]:
        ts = pd.Timestamp(ts).normalize()
        if ts in wt_cache:
            return wt_cache[ts]
        hist = ex_df[ex_df.index < ts]
        cur_label = label_map.get(ts)
        if len(hist) < 20 or cur_label is None:
            w = {k: bw[k] for k in names}
            w = {k: v * total_cap / max(sum(w.values()), 1e-12) for k, v in w.items()}
            wt_cache[ts] = w
            return w
        hist_rg = rg[rg["date"] <= hist.index.max()]
        mat = strategy_regime_matrix(hist, hist_rg, regime_col="label", min_days=min_days)
        w = dynamic_weights({k: bw[k] for k in names}, str(cur_label), mat, applicable=applicable,
                            mismatch_mult=mismatch_mult, total_cap=total_cap)
        w = {k: float(v) for k, v in w.items()}
        wt_cache[ts] = w
        return w

    timeline = {}

    def adaptive_fn(d):
        ts = pd.Timestamp(d).normalize()
        w = weights_for(ts)
        if ts not in timeline:
            timeline[ts] = {"date": ts.strftime("%Y-%m-%d"), **{f"w_{k}": w.get(k, 0.0) for k in names},
                            "regime": label_map.get(ts)}
        return _combine(score_fns, w)(ts)

    adap_res, _ = B.run_backtest(cfg, daily, adaptive_fn, strategy_id="regime_adaptive", start=start, end=end,
                                 initial_cash=initial_cash, benchmark=benchmark, report=False, **run_kwargs)
    adap_sm = adap_res.summary()
    mat_full = strategy_regime_matrix(ex_df, rg, regime_col="label", min_days=min_days)
    return {
        "adaptive": adap_res, "adaptive_summary": adap_sm,
        "static": static_res, "static_summary": static_sm,
        "weights_timeline": pd.DataFrame(list(timeline.values())),
        "matrix": mat_full,
        "sub_excess": ex_df,
    }


def _combine(score_fns: dict, weights: dict[str, float]):
    def fn(d):
        acc = None
        for k, w in weights.items():
            if w is None or w <= 0:
                continue
            z = _zscore_fn(score_fns[k], d)
            if len(z) == 0:
                continue
            z = z * float(w)
            acc = z if acc is None else acc.add(z, fill_value=0.0)
        return acc if acc is not None else pd.Series(dtype=float)
    return fn