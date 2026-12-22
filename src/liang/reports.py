"""报告入口（`liang report`）：模拟盘对账 / 周报 / 月报。

用法：
    liang report --paper            # 对账（模拟盘 vs 回测）、缺跑、手工成交滑点汇总
    liang report --weekly           # 周报（outputs/reports/weekly_{date}.md）
    liang report --monthly          # 月报（outputs/reports/monthly_{date}.md）
    liang report --paper --weekly --monthly  # 任意组合，全部输出
"""
from __future__ import annotations

import pandas as pd

from .data import store
from .paper import ledger as LG
from .paper import reconcile as RC


def _daily_or_none(cfg: dict, offline: bool):
    d = store.read_daily(cfg)
    if len(d) == 0:
        return None
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    return d


def cmd_report(args) -> int:
    cfg = args.cfg
    offline = bool(getattr(args, "offline", False))
    do_paper = bool(getattr(args, "paper", False))
    do_weekly = bool(getattr(args, "weekly", False))
    do_monthly = bool(getattr(args, "monthly", False))
    if not (do_paper or do_weekly or do_monthly):
        do_paper = True
    L = LG.Ledger(cfg)
    acc = L.equity_series()
    date = getattr(args, "date", None)
    if len(acc) == 0 and do_paper and not (do_weekly or do_monthly):
        print("[report] 模拟盘台账为空：尚无虚拟撮合记录（先跑 liang signal / liang paper）。")
        L.close()
        return 0
    daily = _daily_or_none(cfg, offline)
    rc = 0
    if do_paper:
        ov = RC.paper_overview(cfg, ledger=L, daily=daily, offline=offline)
        rs = ov["reconcile_summary"]
        ms = ov["missed_summary"]
        print(f"[report --paper] 对账 {rs.get('days', 0)} 天：最大偏差 {rs.get('max_abs_deviation', float('nan')):.2%}"
              f"（阈值 {rs.get('threshold', 0.05):.0%}，超阈 {rs.get('flagged', 0)} 天）；"
              f"缺跑 {ms.get('n_missed', 0)} 天（共 {ms.get('n_days', 0)} 个交易日）")
        if len(ov["manual_slippage"]):
            r = ov["manual_slippage"].iloc[0]
            print(f"  手工成交 {int(r['n_fills'])} 笔：平均滑点 {r['avg_slippage_bp']:+.1f} bp，"
                  f"最大 {r['max_slippage_bp']:+.1f} bp，相对自动撮合 {r['avg_diff_vs_auto_bp']:+.1f} bp")
        if len(ov["reconcile"]):
            print(RC.format_reconcile_table(ov["reconcile"].tail(5)))
    rdir = RC.report_dir(cfg)
    if do_weekly:
        day_tag = pd.Timestamp(date).strftime("%Y-%m-%d") if date else (pd.Timestamp(acc["date"].iloc[-1]).strftime("%Y-%m-%d") if len(acc) else pd.Timestamp.today().strftime("%Y-%m-%d"))
        out = RC.build_weekly_report(cfg, ledger=L, daily=daily, week_end=date,
                                     out_path=rdir / f"weekly_{day_tag}.md", offline=offline)
        print(f"[report --weekly] 已生成周报：{out['path']}")
    if do_monthly:
        day_tag = pd.Timestamp(date).strftime("%Y-%m-%d") if date else (pd.Timestamp(acc["date"].iloc[-1]).strftime("%Y-%m-%d") if len(acc) else pd.Timestamp.today().strftime("%Y-%m-%d"))
        out = RC.build_monthly_report(cfg, ledger=L, daily=daily, month_end=date,
                                      out_path=rdir / f"monthly_{day_tag}.md", offline=offline)
        print(f"[report --monthly] 已生成月报：{out['path']}")
    L.close()
    return rc


__all__ = ["cmd_report", "reconcile_paper_vs_backtest", "build_weekly_report", "build_monthly_report",
           "missed_detection", "manual_slippage_summary", "trades_with_hold_days"]

reconcile_paper_vs_backtest = RC.reconcile_paper_vs_backtest
build_weekly_report = RC.build_weekly_report
build_monthly_report = RC.build_monthly_report
missed_detection = RC.missed_detection
manual_slippage_summary = RC.manual_slippage_summary
trades_with_hold_days = RC.trades_with_hold_days