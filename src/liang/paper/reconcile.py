"""对账与定期报告：虚拟模拟盘 vs 同期回测净值偏差、缺跑(MISSED)检测、手工成交滑点统计、周报/月报。

- 偏差 > 5% 标红（阈值可配）；
- 任何交易日未完成闭环标 MISSED 并在周报中列出；
- 所有输出为 Markdown，落盘 outputs/reports/；纯虚拟资金研究记录，不构成投资建议。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import outputs_dir
from ..data import store
from ..strategies import baselines as B
from . import ledger as LG
from . import signals as SIG

DEVIATION_THRESHOLD = 0.05


def _ensure_ledger(cfg: dict, ledger=None) -> LG.Ledger:
    return ledger if ledger is not None else LG.Ledger(cfg)


def _daily_or_synthetic(cfg: dict, daily=None, offline: bool = False) -> pd.DataFrame:
    if daily is not None:
        d = daily.copy()
    else:
        d = store.read_daily(cfg)
        if len(d) == 0:
            d = SIG.ensure_daily(cfg, offline=offline)
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d["code"] = d["code"].astype(str).str.zfill(6)
    return d


# ---------------------------------------------------------------------------
# 1) 对账：模拟盘累计净值 vs 同期回测净值
# ---------------------------------------------------------------------------
def reconcile_paper_vs_backtest(cfg: dict, ledger: LG.Ledger | None = None, daily: pd.DataFrame | None = None,
                                start: str | None = None, end: str | None = None,
                                threshold: float = DEVIATION_THRESHOLD, offline: bool = False) -> tuple[pd.DataFrame, dict]:
    """用相同默认策略（S1 三因子复合分）在模拟盘同区间跑回测，逐日对比累计净值偏差。

    返回 (DataFrame[date, paper_equity, paper_nav, backtest_equity, backtest_nav, deviation, flagged], summary)。
    """
    L = _ensure_ledger(cfg, ledger)
    acc = L.equity_series()
    cols = ["date", "paper_equity", "paper_nav", "backtest_equity", "backtest_nav", "deviation", "flagged"]
    if acc is None or len(acc) == 0:
        return pd.DataFrame(columns=cols), {"days": 0, "max_abs_deviation": float("nan"), "final_deviation": float("nan"),
                                            "flagged": 0, "threshold": float(threshold)}
    a = acc.copy()
    a["date"] = pd.to_datetime(a["date"]).dt.normalize()
    if start:
        a = a[a["date"] >= pd.Timestamp(start).normalize()]
    if end:
        a = a[a["date"] <= pd.Timestamp(end).normalize()]
    if len(a) == 0:
        return pd.DataFrame(columns=cols), {"days": 0, "max_abs_deviation": float("nan"), "final_deviation": float("nan"),
                                            "flagged": 0, "threshold": float(threshold)}
    d = _daily_or_synthetic(cfg, daily, offline=offline)
    bench = B.get_benchmark(cfg, d)
    fn = B.make_score_fn(d, list(B.S1_FACTORS))
    init_cash = float(a["equity"].iloc[0]) if len(a) else 80000.0
    # 用初始虚拟资金（paper.initial_cash）作为回测起点资金，与模拟盘同口径
    init_cash = float((cfg.get("paper", {}) or {}).get("initial_cash", 80000))
    res, _ = B.run_backtest(cfg, d, fn, strategy_id="s1", start=a["date"].min().strftime("%Y-%m-%d"),
                            end=a["date"].max().strftime("%Y-%m-%d"), initial_cash=init_cash, benchmark=bench,
                            report=False)
    bt = res.equity.copy()
    bt["date"] = pd.to_datetime(bt["date"]).dt.normalize()
    bt = bt[["date", "equity"]].rename(columns={"equity": "backtest_equity"})
    out = a[["date", "equity"]].rename(columns={"equity": "paper_equity"}).merge(bt, on="date", how="left")
    out["paper_nav"] = out["paper_equity"] / init_cash
    out["backtest_nav"] = out["backtest_equity"] / init_cash
    out["deviation"] = out["paper_nav"] / out["backtest_nav"] - 1.0
    out["flagged"] = out["deviation"].abs() > float(threshold)
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out = out[cols]
    summary = {
        "days": int(len(out)),
        "max_abs_deviation": float(out["deviation"].abs().max()) if len(out) else float("nan"),
        "final_deviation": float(out["deviation"].iloc[-1]) if len(out) else float("nan"),
        "flagged": int(out["flagged"].sum()),
        "threshold": float(threshold),
        "pass": bool(len(out) > 0 and float(out["deviation"].abs().max()) <= float(threshold)),
    }
    return out, summary


def format_reconcile_table(tab: pd.DataFrame) -> str:
    if tab is None or len(tab) == 0:
        return "_无数据_"
    lines = ["| 日期 | 模拟盘净值 | 回测净值 | 偏差 | 标记 |", "| --- | --- | --- | --- | --- |"]
    for _, r in tab.iterrows():
        mark = "**标红**" if bool(r["flagged"]) else "正常"
        lines.append(f"| {r['date']} | {r['paper_nav']:.4f} | {r['backtest_nav']:.4f} | {r['deviation']:+.2%} | {mark} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2) 缺跑检测
# ---------------------------------------------------------------------------
def missed_detection(cfg: dict, ledger: LG.Ledger | None = None, daily: pd.DataFrame | None = None,
                     start: str | None = None, end: str | None = None, offline: bool = False) -> pd.DataFrame:
    """检查区间内每个交易日是否完成闭环（ledger 有 account 记录）；未完成标 MISSED 并在周报列出。"""
    L = _ensure_ledger(cfg, ledger)
    cols = ["date", "status", "note"]
    d = _daily_or_synthetic(cfg, daily, offline=offline)
    dates = sorted(pd.to_datetime(d["date"]).dt.normalize().unique())
    acc = L.equity_series()
    done = set(pd.to_datetime(acc["date"]).dt.normalize()) if len(acc) else set()
    if start is None and len(done):
        start_ts = min(done)
    else:
        start_ts = pd.Timestamp(start).normalize() if start else (dates[0] if dates else None)
    end_ts = pd.Timestamp(end).normalize() if end else (max(done) if len(done) else (dates[-1] if dates else None))
    if start_ts is None or end_ts is None:
        return pd.DataFrame(columns=cols)
    mr = L.missed()
    miss_note = {}
    if len(mr):
        for _, r in mr.iterrows():
            miss_note.setdefault(str(r["date"]), f"{r['stage']}: {r['error']}")
    rows = []
    for ts in dates:
        if ts < start_ts or ts > end_ts:
            continue
        ds = pd.Timestamp(ts).strftime("%Y-%m-%d")
        if ts in done:
            rows.append({"date": ds, "status": "ok", "note": ""})
        else:
            rows.append({"date": ds, "status": "MISSED", "note": miss_note.get(ds, "当日未完成数据→信号→虚拟成交→净值闭环")})
    return pd.DataFrame(rows, columns=cols)


def missed_summary(tab: pd.DataFrame) -> dict:
    if tab is None or len(tab) == 0:
        return {"n_days": 0, "n_missed": 0, "missed_dates": []}
    m = tab[tab["status"] == "MISSED"]
    return {"n_days": int(len(tab)), "n_missed": int(len(m)), "missed_dates": list(m["date"])}


# ---------------------------------------------------------------------------
# 3) 手工成交滑点统计
# ---------------------------------------------------------------------------
def manual_slippage_summary(cfg: dict, ledger: LG.Ledger | None = None) -> pd.DataFrame:
    """手工成交 vs 信号参考价 的滑点统计（单位 bp，正=不利滑点）。"""
    from . import broker_sim as BS
    L = _ensure_ledger(cfg, ledger)
    cmp = BS.compare_manual_vs_signal(cfg, ledger=L)
    cols = ["n_fills", "avg_slippage_bp", "median_slippage_bp", "max_slippage_bp", "min_slippage_bp",
            "avg_diff_vs_auto_bp"]
    if cmp is None or len(cmp) == 0:
        return pd.DataFrame(columns=cols)
    s = pd.to_numeric(cmp["slippage_bp"], errors="coerce").dropna()
    d = pd.to_numeric(cmp["diff_vs_auto_bp"], errors="coerce").dropna()
    row = {"n_fills": int(len(cmp)),
           "avg_slippage_bp": float(s.mean()) if len(s) else float("nan"),
           "median_slippage_bp": float(s.median()) if len(s) else float("nan"),
           "max_slippage_bp": float(s.max()) if len(s) else float("nan"),
           "min_slippage_bp": float(s.min()) if len(s) else float("nan"),
           "avg_diff_vs_auto_bp": float(d.mean()) if len(d) else float("nan")}
    return pd.DataFrame([row], columns=cols)


# ---------------------------------------------------------------------------
# 4) 成交配对（计算持有期）
# ---------------------------------------------------------------------------
def trades_with_hold_days(trades: pd.DataFrame | None) -> pd.DataFrame:
    """FIFO 配对买卖，给每笔成交补 hold_days（买入为 NaN，卖出为持有交易日数近似=自然日差）。"""
    if trades is None or len(trades) == 0:
        return pd.DataFrame(columns=["date", "code", "side", "price", "shares", "amount", "fees", "holding_type",
                                     "strategy_id", "reason", "pnl", "hold_days"])
    tr = trades.copy().reset_index(drop=True)
    tr["date"] = pd.to_datetime(tr["date"]).dt.normalize()
    tr = tr.sort_values(["date", "side"]).reset_index(drop=True)
    queues: dict[str, list[dict]] = {}
    hold = []
    for i, r in tr.iterrows():
        code = str(r["code"]).zfill(6)
        if r["side"] == "buy":
            queues.setdefault(code, []).append({"date": r["date"], "shares": int(r["shares"])})
            hold.append(np.nan)
        else:
            need = int(r["shares"])
            day_sum = 0.0
            sh_sum = 0
            q = queues.get(code, [])
            while need > 0 and q:
                lot = q[0]
                take = min(need, lot["shares"])
                day_sum += (r["date"] - lot["date"]).days * take  # 按股数加权
                sh_sum += take
                lot["shares"] -= take
                need -= take
                if lot["shares"] <= 0:
                    q.pop(0)
            hold.append((day_sum / sh_sum / 1.44) if sh_sum > 0 else np.nan)  # 自然日 → 交易日近似
    tr["hold_days"] = hold
    return tr


# ---------------------------------------------------------------------------
# 5) 周报 / 月报
# ---------------------------------------------------------------------------
def _ledger_period_stats(L: LG.Ledger, dates: list[str]) -> dict:
    acc = L.equity_series()
    acc["date"] = pd.to_datetime(acc["date"]).dt.normalize()
    win = acc[acc["date"].isin(pd.to_datetime(dates))].sort_values("date")
    all_sorted = acc.sort_values("date").reset_index(drop=True)
    if len(win) == 0:
        return {"n_days": 0}
    first_idx = all_sorted.index[all_sorted["date"] == win["date"].iloc[0]][0]
    start_eq = float(all_sorted.loc[first_idx - 1, "equity"]) if first_idx > 0 else float(win["equity"].iloc[0])
    end_eq = float(win["equity"].iloc[-1])
    ret = end_eq / start_eq - 1.0 if start_eq > 0 else float("nan")
    bm_start = float(all_sorted.loc[first_idx - 1, "benchmark"]) if first_idx > 0 and pd.notna(all_sorted.loc[first_idx - 1, "benchmark"]) else np.nan
    bm_end = float(win["benchmark"].iloc[-1]) if pd.notna(win["benchmark"].iloc[-1]) else np.nan
    bm_ret = bm_end / bm_start - 1.0 if np.isfinite(bm_start) and np.isfinite(bm_end) and bm_start > 0 else np.nan
    eq_win = pd.concat([pd.Series([start_eq]), win["equity"].astype(float)]).reset_index(drop=True)
    mdd = float((1.0 - eq_win / eq_win.cummax()).max()) if len(eq_win) else float("nan")
    tr_all = L.trades()
    tr_win = tr_all[pd.to_datetime(tr_all["date"]).dt.normalize().isin(pd.to_datetime(dates))] if len(tr_all) else tr_all
    turnover = float(tr_win["amount"].sum() / max(eq_win.mean(), 1e-9)) if len(tr_win) else 0.0
    buys = int((tr_win["side"] == "buy").sum()) if len(tr_win) else 0
    sells = int((tr_win["side"] == "sell").sum()) if len(tr_win) else 0
    short_tr = tr_win[tr_win["holding_type"] == "short"] if len(tr_win) else tr_win
    short_pnl = float(short_tr["pnl"].sum()) if len(short_tr) else 0.0
    return {"n_days": int(len(win)), "start_equity": start_eq, "end_equity": end_eq, "return": ret,
            "benchmark_return": bm_ret, "excess": (ret - bm_ret) if (np.isfinite(ret) and np.isfinite(bm_ret)) else float("nan"),
            "max_drawdown": mdd, "turnover": turnover, "buys": buys, "sells": sells,
            "short_pnl": short_pnl, "short_trades": int(len(short_tr)) if len(short_tr) else 0,
            "dates": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates]}


def _daily_series_df(cfg: dict, daily: pd.DataFrame | None, offline: bool) -> pd.DataFrame | None:
    if daily is not None:
        d = daily.copy()
    else:
        d = store.read_daily(cfg)
        if len(d) == 0:
            return None
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    return d


def build_weekly_report(cfg: dict, ledger: LG.Ledger | None = None, daily: pd.DataFrame | None = None,
                        week_end: str | None = None, out_path=None, offline: bool = False) -> dict:
    """周报：本周净值、相对基准超额、换手、持仓变动、持有期分布、短线单独收益、与回测净值偏差、MISSED。"""
    L = _ensure_ledger(cfg, ledger)
    acc = L.equity_series()
    if acc is None or len(acc) == 0:
        txt = "# 模拟盘周报\n\n_暂无模拟盘记录（尚未完成任何交易日的虚拟撮合）。_\n"
        p = None
        if out_path is not None:
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(txt, encoding="utf-8")
        return {"markdown": txt, "path": str(p) if p else None, "summary": {"n_days": 0}}
    acc = acc.sort_values("date").reset_index(drop=True)
    if week_end is not None:
        acc_w = acc[pd.to_datetime(acc["date"]) <= pd.Timestamp(week_end).normalize()]
        if len(acc_w) == 0:
            acc_w = acc
        week_dates = list(acc_w["date"].iloc[-5:])
    else:
        week_dates = list(acc["date"].iloc[-5:])
    st = _ledger_period_stats(L, week_dates)
    md = ["# 模拟盘周报", "",
          f"- 统计区间：{st.get('dates', ['—'])[0]} ~ {st.get('dates', ['—'])[-1]}（{st.get('n_days', 0)} 个交易日）",
          f"- 期末净值：{st.get('end_equity', float('nan')):,.2f} 元（期初 {st.get('start_equity', float('nan')):,.2f}）",
          f"- 本周收益：{st.get('return', float('nan')):.2%}；基准：{st.get('benchmark_return', float('nan')):.2%}；超额：{st.get('excess', float('nan')):.2%}",
          f"- 最大回撤（周内）：{st.get('max_drawdown', float('nan')):.2%}；换手：{st.get('turnover', float('nan')):.2f}",
          f"- 持仓变动：买入 {st.get('buys', 0)} 笔 / 卖出 {st.get('sells', 0)} 笔",
          f"- 短线子策略（单独核算）：成交 {st.get('short_trades', 0)} 笔，已实现盈亏 {st.get('short_pnl', 0.0):,.2f} 元", ""]
    # 持有期分布（全部历史成交）
    from ..portfolio import overlay as OV
    tr = trades_with_hold_days(L.trades())
    hp = OV.hold_period_distribution(tr)
    md += ["## 持有期分布（累计）", "", "| 持有期 | 笔数 | 占比 | 收益贡献 |", "| --- | --- | --- | --- |"]
    for _, r in hp.iterrows():
        md.append(f"| {r['bucket']} | {r['trades']} | {r['pct']:.1%} | {r['pnl']:.2f} |")
    md.append("")
    # 对账
    d = _daily_series_df(cfg, daily, offline)
    if d is not None:
        try:
            rec_tab, rec_sum = reconcile_paper_vs_backtest(cfg, ledger=L, daily=d, offline=offline)
            md += ["## 模拟盘 vs 回测净值偏差", "", f"最大偏差 {rec_sum['max_abs_deviation']:.2%}（阈值 {rec_sum['threshold']:.0%}，超阈标红）", "",
                   format_reconcile_table(rec_tab.tail(5)), ""]
            st["reconcile"] = rec_sum
        except Exception as e:  # noqa: BLE001
            md += ["## 模拟盘 vs 回测净值偏差", "", f"_对账失败：{e}_", ""]
        # MISSED
        ms = missed_detection(cfg, ledger=L, daily=d, start=st["dates"][0], end=st["dates"][-1], offline=offline)
        msum = missed_summary(ms)
        miss_dates = msum["missed_dates"]
        md += ["## 缺跑检测（MISSED）", "",
               ("全部交易日闭环完成，无 MISSED。" if not miss_dates else "未完成闭环交易日：" + "、".join(miss_dates)), ""]
        st["missed"] = msum
    else:
        md += ["## 缺跑检测（MISSED）", "", "_无日线数据，跳过。_", ""]
    txt = "\n".join(md)
    p = None
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt, encoding="utf-8")
    return {"markdown": txt, "path": str(p) if p else None, "summary": st}


def build_monthly_report(cfg: dict, ledger: LG.Ledger | None = None, daily: pd.DataFrame | None = None,
                         month_end: str | None = None, out_path=None, offline: bool = False) -> dict:
    """月报：本月净值、超额、回撤、换手、持仓变动、持有期分布、短线单独收益、对账偏差、MISSED。"""
    L = _ensure_ledger(cfg, ledger)
    acc = L.equity_series()
    if acc is None or len(acc) == 0:
        txt = "# 模拟盘月报\n\n_暂无模拟盘记录。_\n"
        p = None
        if out_path is not None:
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(txt, encoding="utf-8")
        return {"markdown": txt, "path": str(p) if p else None, "summary": {"n_days": 0}}
    acc = acc.sort_values("date").reset_index(drop=True)
    acc["_dt"] = pd.to_datetime(acc["date"])
    ref = pd.Timestamp(month_end).normalize() if month_end else acc["_dt"].iloc[-1]
    same = acc[(acc["_dt"].dt.year == ref.year) & (acc["_dt"].dt.month == ref.month)]
    if len(same) == 0:
        same = acc.iloc[-20:]
    month_dates = list(same["date"])
    st = _ledger_period_stats(L, month_dates)
    md = ["# 模拟盘月报", "",
          f"- 统计区间：{st['dates'][0]} ~ {st['dates'][-1]}（{st['n_days']} 个交易日）",
          f"- 期末净值：{st['end_equity']:,.2f} 元；本月收益：{st['return']:.2%}；基准：{st['benchmark_return']:.2%}；超额：{st['excess']:.2%}",
          f"- 月内最大回撤：{st['max_drawdown']:.2%}；换手：{st['turnover']:.2f}；买入 {st['buys']} 笔 / 卖出 {st['sells']} 笔",
          f"- 短线子策略（单独核算）：成交 {st['short_trades']} 笔，已实现盈亏 {st['short_pnl']:,.2f} 元", ""]
    from ..portfolio import overlay as OV
    hp = OV.hold_period_distribution(trades_with_hold_days(L.trades()))
    md += ["## 持有期分布（累计）", "", "| 持有期 | 笔数 | 占比 | 收益贡献 |", "| --- | --- | --- | --- |"]
    for _, r in hp.iterrows():
        md.append(f"| {r['bucket']} | {r['trades']} | {r['pct']:.1%} | {r['pnl']:.2f} |")
    md.append("")
    d = _daily_series_df(cfg, daily, offline)
    if d is not None:
        try:
            rec_tab, rec_sum = reconcile_paper_vs_backtest(cfg, ledger=L, daily=d, offline=offline)
            md += ["## 模拟盘 vs 回测净值偏差", "", f"最大偏差 {rec_sum['max_abs_deviation']:.2%}（阈值 {rec_sum['threshold']:.0%}）", "",
                   format_reconcile_table(rec_tab.tail(10)), ""]
            st["reconcile"] = rec_sum
        except Exception as e:  # noqa: BLE001
            md += ["## 模拟盘 vs 回测净值偏差", "", f"_对账失败：{e}_", ""]
        ms = missed_detection(cfg, ledger=L, daily=d, start=st["dates"][0], end=st["dates"][-1], offline=offline)
        st["missed"] = missed_summary(ms)
        md += ["## 缺跑检测（MISSED）", "",
               ("全部交易日闭环完成，无 MISSED。" if not st["missed"]["missed_dates"] else "未完成：" + "、".join(st["missed"]["missed_dates"])), ""]
    txt = "\n".join(md)
    p = None
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt, encoding="utf-8")
    return {"markdown": txt, "path": str(p) if p else None, "summary": st}


def paper_overview(cfg: dict, ledger: LG.Ledger | None = None, daily: pd.DataFrame | None = None,
                   offline: bool = False) -> dict:
    """liang report --paper：对账表 + 缺跑 + 手工滑点汇总。"""
    L = _ensure_ledger(cfg, ledger)
    d = _daily_series_df(cfg, daily, offline)
    rec_tab, rec_sum = reconcile_paper_vs_backtest(cfg, ledger=L, daily=d, offline=offline) if d is not None else (
        pd.DataFrame(), {"days": 0, "max_abs_deviation": float("nan"), "threshold": DEVIATION_THRESHOLD})
    ms = missed_detection(cfg, ledger=L, daily=d, offline=offline) if d is not None else pd.DataFrame()
    msum = missed_summary(ms) if len(ms) else {"n_days": 0, "n_missed": 0, "missed_dates": []}
    slip = manual_slippage_summary(cfg, ledger=L)
    return {"reconcile": rec_tab, "reconcile_summary": rec_sum, "missed": ms, "missed_summary": msum,
            "manual_slippage": slip}


def report_dir(cfg: dict) -> Path:
    p = outputs_dir(cfg, "reports")
    p.mkdir(parents=True, exist_ok=True)
    return p