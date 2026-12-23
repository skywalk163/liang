"""验收补卡 T-1217：20 个连续交易日模拟盘端到端与对账测试（合成数据、离线、纯虚拟资金）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang import auto as AUTO  # noqa: E402
from liang.config import load_config  # noqa: E402
from liang.data import sources  # noqa: E402
from liang.paper import reconcile as REC  # noqa: E402
from liang.paper.ledger import Ledger  # noqa: E402


def _cfg(tmp: Path) -> dict:
    cfg = load_config()
    cfg["_root"] = str(tmp)
    cfg["backtest"].update({"top_k": 6, "top_k_core": 5, "rebalance_days": 5, "initial_cash": 80000, "max_weight": 0.3})
    if "short" in cfg.get("backtest", {}):
        cfg["backtest"]["short"]["enabled"] = False
    cfg["research"].update({"max_new_candidates_per_week": 2, "max_promotions_per_month": 1,
                            "daily_time_limit_min": 120, "experiment_log": "docs/实验记录.md"})
    return cfg


def test_20_trading_day_paper_loop_and_reconcile(tmp_path):
    cfg = _cfg(tmp_path)
    daily = sources.make_synthetic_daily(n_stocks=24, n_days=260, seed=8)
    all_dates = sorted(pd.to_datetime(daily["date"]).dt.normalize().unique())
    days = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in all_dates[-20:]]
    assert len(days) == 20

    reports = []
    for ds in days:
        out = AUTO.daily_run(cfg, date=ds, offline=True, daily=daily)
        assert out["ok"] is True, (ds, out["stages"])
        assert not out.get("fresh_run") is False  # 正常执行而非 dry-run
        assert out["paper"] and not out["paper"].get("error"), (ds, out["paper"])
        rp = Path(out["report_path"])
        assert rp.exists() and rp.name == f"daily_{ds}.md", rp
        reports.append(rp)

    assert len(reports) == 20 and all(p.exists() for p in reports)
    # 同日重复运行幂等：撮合跳过，台账行数不增
    again = AUTO.daily_run(cfg, date=days[-1], offline=True, daily=daily)
    assert again["ok"] is True
    assert again["paper"].get("skipped") is True

    L = Ledger(cfg)
    eq = L.equity_series()
    L.close()
    assert eq is not None and len(eq) == 20
    eq_dates = [pd.Timestamp(x).strftime("%Y-%m-%d") for x in eq["date"]]
    assert eq_dates == days
    vals = pd.to_numeric(eq["equity"], errors="coerce").to_numpy(dtype=float)
    assert np.isfinite(vals).all() and (vals > 0).all()

    miss = REC.missed_detection(cfg, daily=daily, start=days[0], end=days[-1], offline=True)
    ms = REC.missed_summary(miss)
    assert ms["n_missed"] == 0, ms

    tab, summary = REC.reconcile_paper_vs_backtest(cfg, daily=daily, start=days[0], end=days[-1], offline=True)
    assert summary["days"] == 20
    assert len(tab) == 20
    assert list(tab.columns) == ["date", "paper_equity", "paper_nav", "backtest_equity", "backtest_nav", "deviation", "flagged"]
    dev = pd.to_numeric(tab["deviation"], errors="coerce").to_numpy(dtype=float)
    assert np.isfinite(dev).all(), tab
    # 合成数据逐日模拟盘与同期回测同口径：首日可能存在建仓时点差异，整体偏差应很小
    assert summary["max_abs_deviation"] < 0.05, summary
