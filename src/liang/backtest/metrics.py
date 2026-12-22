"""绩效指标：收益/回撤/夏普、持有期分布、短线单独、核心/补充拆解、IC/RankIC/ICIR、容量。"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def annual_return(equity: pd.Series, periods: int = TRADING_DAYS) -> float:
    eq = pd.Series(equity).dropna()
    if len(eq) < 2 or eq.iloc[0] <= 0:
        return 0.0
    total = eq.iloc[-1] / eq.iloc[0] - 1.0
    if total <= -1:
        return -1.0
    return float((1.0 + total) ** (periods / max(len(eq) - 1, 1)) - 1.0)


def total_return(equity: pd.Series) -> float:
    eq = pd.Series(equity).dropna()
    if len(eq) < 2 or eq.iloc[0] <= 0:
        return 0.0
    return float(eq.iloc[-1] / eq.iloc[0] - 1.0)


def max_drawdown(equity: pd.Series) -> float:
    eq = pd.Series(equity).dropna()
    if len(eq) == 0:
        return 0.0
    peak = eq.cummax()
    dd = 1.0 - eq / peak
    return float(dd.max())


def daily_returns(equity: pd.Series) -> pd.Series:
    eq = pd.Series(equity).dropna()
    return eq.pct_change().dropna()


def sharpe(ret: pd.Series, rf: float = 0.0, periods: int = TRADING_DAYS) -> float:
    r = pd.Series(ret).dropna()
    if len(r) < 2:
        return 0.0
    ex = r - rf / periods
    sd = ex.std()
    if sd == 0 or np.isnan(sd):
        return 0.0
    return float(ex.mean() / sd * np.sqrt(periods))


def sortino(ret: pd.Series, rf: float = 0.0, periods: int = TRADING_DAYS) -> float:
    r = pd.Series(ret).dropna()
    if len(r) < 2:
        return 0.0
    ex = r - rf / periods
    downside = ex[ex < 0].std()
    if not downside or np.isnan(downside) or downside == 0:
        return 0.0
    return float(ex.mean() / downside * np.sqrt(periods))


def calmar(annual: float, mdd: float) -> float:
    return float(annual / mdd) if mdd and mdd > 0 else 0.0


def volatility(ret: pd.Series, periods: int = TRADING_DAYS) -> float:
    r = pd.Series(ret).dropna()
    return float(r.std() * np.sqrt(periods)) if len(r) > 1 else 0.0


def win_rate(trades: pd.DataFrame) -> float:
    if trades is None or len(trades) == 0 or "pnl" not in trades.columns:
        return 0.0
    closed = trades[trades["side"] == "sell"]["pnl"].dropna()
    if len(closed) == 0:
        return 0.0
    return float((closed > 0).mean())


def holding_period_distribution(trades: pd.DataFrame) -> dict:
    """按卖出交易的 hold_days 统计持有期分布（交易日）。"""
    empty = {"count": 0, "mean": 0.0, "median": 0.0, "bins": {"1日": 0, "2-5日": 0, "6-20日": 0, ">20日": 0},
             "by_type": {}}
    if trades is None or len(trades) == 0:
        return empty
    sells = trades[trades["side"] == "sell"]
    if len(sells) == 0:
        return empty
    hd = sells["hold_days"].fillna(0).astype(int)
    out = {
        "count": int(len(hd)), "mean": float(hd.mean()), "median": float(hd.median()),
        "bins": {
            "1日": int((hd <= 1).sum()), "2-5日": int(((hd > 1) & (hd <= 5)).sum()),
            "6-20日": int(((hd > 5) & (hd <= 20)).sum()), ">20日": int((hd > 20).sum()),
        },
        "by_type": {},
    }
    for ht, grp in sells.groupby("holding_type"):
        h = grp["hold_days"].fillna(0).astype(int)
        out["by_type"][str(ht)] = {"count": int(len(h)), "mean": float(h.mean()), "median": float(h.median()),
                                   "max": int(h.max())}
    return out


def by_holding_type(trades: pd.DataFrame) -> dict:
    """分 holding_type（core/swing/short）统计：交易笔数、买卖金额、费用、已实现盈亏、胜率。"""
    if trades is None or len(trades) == 0:
        return {}
    out = {}
    for ht, grp in trades.groupby("holding_type"):
        sells = grp[grp["side"] == "sell"]
        pnl = sells["pnl"].dropna()
        out[str(ht)] = {
            "trades": int(len(grp)), "buys": int((grp["side"] == "buy").sum()), "sells": int(len(sells)),
            "amount": float(grp["amount"].sum()), "fees": float(grp["fees"].sum()),
            "realized_pnl": float(pnl.sum()), "win_rate": float((pnl > 0).mean()) if len(pnl) else 0.0,
            "trades_count": int(len(sells)),
        }
    return out


def by_pool(holdings: pd.DataFrame) -> dict:
    """核心池 / 补充池 拆解：平均合计权重、最大单票权重、持仓快照数。"""
    if holdings is None or len(holdings) == 0:
        return {}
    out = {}
    for flag, name in (("is_core", "core"), ("is_ext", "ext")):
        if flag not in holdings.columns:
            continue
        sub = holdings[holdings[flag].astype(bool)]
        if len(sub) == 0:
            out[name] = {"snapshots": 0, "holdings": 0, "avg_total_weight": 0.0, "max_weight": 0.0}
            continue
        per_date_w = sub.groupby("date")["weight"].sum()
        out[name] = {"snapshots": int(sub["date"].nunique()), "holdings": int(len(sub)),
                     "avg_total_weight": float(per_date_w.mean()), "max_weight": float(sub["weight"].max()),
                     "avg_names": float(sub.groupby("date")["code"].nunique().mean())}
    return out


def yearly_returns(equity, benchmark=None, initial_cash: float | None = None) -> pd.DataFrame:
    """按自然年聚合收益/超额/回撤。首年以 initial_cash（或首日权益）为基数，后续以上年末为基数。"""
    cols = ["year", "days", "strategy_return", "benchmark_return", "excess", "max_drawdown"]
    if equity is None or len(equity) == 0:
        return pd.DataFrame(columns=cols)
    bench_nav = None
    if isinstance(equity, pd.DataFrame):
        df = equity.copy()
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"]).dt.normalize()
            df = df.set_index("date")
        else:
            df.index = pd.to_datetime(df.index).normalize()
        df = df.sort_index()
        if "equity" not in df.columns:
            return pd.DataFrame(columns=cols)
        eq = pd.to_numeric(df["equity"], errors="coerce").dropna()
        if benchmark is not None:
            b = pd.Series(benchmark).dropna()
            b.index = pd.to_datetime(b.index).normalize()
            bench_nav = b.sort_index()
        elif "benchmark_nav" in df.columns and pd.to_numeric(df["benchmark_nav"], errors="coerce").notna().any():
            bench_nav = pd.to_numeric(df["benchmark_nav"], errors="coerce").dropna()
    else:
        eq = pd.Series(equity).dropna()
        eq.index = pd.to_datetime(eq.index).normalize()
        eq = eq.sort_index()
        if benchmark is not None:
            b = pd.Series(benchmark).dropna()
            b.index = pd.to_datetime(b.index).normalize()
            bench_nav = b.sort_index()
    if len(eq) == 0:
        return pd.DataFrame(columns=cols)
    rows = []
    first_year = int(eq.index.year.min())
    prev_eq = float(initial_cash) if initial_cash is not None else None
    prev_bench = None
    for year in sorted(eq.index.year.unique()):
        grp = eq[eq.index.year == year]
        if len(grp) == 0:
            continue
        base = prev_eq if prev_eq is not None else float(grp.iloc[0])
        sret = float(grp.iloc[-1]) / base - 1.0 if base else 0.0
        mdd = max_drawdown(grp) if len(grp) > 1 else 0.0
        bret = float("nan")
        if bench_nav is not None and len(bench_nav):
            bg = bench_nav[bench_nav.index.year == year]
            if len(bg):
                bbase = prev_bench if prev_bench is not None else float(bench_nav.iloc[0])
                if bbase:
                    bret = float(bg.iloc[-1]) / bbase - 1.0
                prev_bench = float(bg.iloc[-1])
        ex = (sret - bret) if np.isfinite(bret) else float("nan")
        rows.append({"year": int(year), "days": int(len(grp)), "strategy_return": float(sret),
                     "benchmark_return": float(bret), "excess": float(ex), "max_drawdown": float(mdd)})
        prev_eq = float(grp.iloc[-1])
    return pd.DataFrame(rows, columns=cols)


def monthly_returns(equity: pd.Series) -> pd.Series:
    eq = pd.Series(equity).dropna()
    if len(eq) < 2:
        return pd.Series(dtype=float)
    if not isinstance(eq.index, pd.DatetimeIndex):
        eq = eq.copy()
        eq.index = pd.to_datetime(eq.index)
    m = eq.resample("ME").last().dropna()
    first = eq.iloc[0]
    prev = pd.concat([pd.Series([first], index=[m.index[0] - pd.offsets.MonthEnd(1)]), m])
    return prev.pct_change().dropna()


def ic_series(factor: pd.Series, forward_ret: pd.Series) -> tuple[float, float]:
    """单期 IC（Pearson）与 RankIC（Spearman）。输入同一日的因子值与未来收益（按代码对齐）。"""
    df = pd.concat([pd.Series(factor).rename("f"), pd.Series(forward_ret).rename("r")], axis=1).dropna()
    if len(df) < 3:
        return float("nan"), float("nan")
    if df["f"].std() == 0 or df["r"].std() == 0:
        return float("nan"), float("nan")
    ic = float(df["f"].corr(df["r"], method="pearson"))
    rank_ic = float(df["f"].corr(df["r"], method="spearman"))
    return ic, rank_ic


def ic_summary(ic: pd.Series, rank_ic: pd.Series | None = None) -> dict:
    ic = pd.Series(ic).dropna()
    out = {"periods": int(len(ic))}
    if len(ic) == 0:
        return {"periods": 0, "ic_mean": None, "ic_std": None, "icir": None, "positive_rate": None,
                "rank_ic_mean": None, "rank_icir": None}
    std = ic.std()
    ir = ic.mean() / std if std and std > 0 else 0.0
    out.update({"ic_mean": float(ic.mean()), "ic_std": float(std) if not np.isnan(std) else 0.0,
                "icir": float(ir), "t_stat": float(ir * np.sqrt(len(ic))), "positive_rate": float((ic > 0).mean()),
                "ic_series": ic})
    if rank_ic is not None:
        r = pd.Series(rank_ic).dropna()
        if len(r):
            sd = r.std()
            out["rank_ic_mean"] = float(r.mean())
            out["rank_icir"] = float(r.mean() / sd) if sd and sd > 0 else 0.0
    return out


def capacity_estimate(avg_daily_amount: float, position_cap: float = 0.05, names: int = 20,
                      cost_bps: float = 12.0) -> dict:
    """容量估算：单票 ≤ 当日成交额 5%；粗略给出资金上限（各票日均成交额、成交参与率按换手天数摊薄）。"""
    if not avg_daily_amount or avg_daily_amount <= 0:
        return {"capacity": 0.0, "cost_bps": cost_bps}
    per_name = avg_daily_amount * position_cap
    return {"capacity": float(per_name * names), "per_name": float(per_name), "cost_bps": cost_bps}


def summary_metrics(result, benchmark_name: str = "中证800") -> dict:
    """对 BacktestResult 输出完整指标字典。"""
    eq = result.equity
    tr = result.trades
    eq_s = eq.set_index("date")["equity"]
    ret = eq_s.pct_change().fillna(eq_s.iloc[0] / result.initial_cash - 1.0) if len(eq_s) else pd.Series(dtype=float)
    ann = annual_return(eq_s)
    tot = total_return(eq_s)
    mdd = max_drawdown(eq_s)
    bench_ann = 0.0
    excess = float("nan")
    if "benchmark_nav" in eq.columns and eq["benchmark_nav"].notna().any():
        bn = eq["benchmark_nav"].dropna()
        b0 = float(eq["benchmark"].dropna().iloc[0])
        bench_ann = annual_return(pd.Series(np.r_[1.0, bn.to_numpy()]))
        excess = ann - bench_ann
    return {
        "benchmark": benchmark_name, "days": int(len(eq)), "initial_cash": result.initial_cash,
        "final_equity": result.final_equity, "total_return": tot, "annual_return": ann,
        "benchmark_annual": bench_ann, "excess_annual": excess, "max_drawdown": mdd,
        "sharpe": sharpe(ret), "sortino": sortino(ret), "calmar": calmar(ann, mdd), "volatility": volatility(ret),
        "win_rate": win_rate(tr), "trades": int(len(tr)),
        "fees": float(tr["fees"].sum()) if len(tr) else 0.0,
        "turnover": float(tr["amount"].sum() / max(eq["equity"].mean(), 1e-9)) if len(tr) else 0.0,
        "holding_period": holding_period_distribution(tr),
        "by_holding_type": by_holding_type(tr),
        "by_pool": by_pool(result.holdings),
        "monthly": monthly_returns(eq_s).to_dict(),
        "yearly": yearly_returns(eq, initial_cash=result.initial_cash).to_dict("records"),
    }