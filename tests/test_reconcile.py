"""T-16 对账、周报/月报 与 缺跑检测 单元测试。"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang import reports as RPT  # noqa: E402
from liang.config import load_config  # noqa: E402
from liang.data import sources  # noqa: E402
from liang.paper import broker_sim as BS  # noqa: E402
from liang.paper import ledger as LG  # noqa: E402
from liang.paper import reconcile as RC  # noqa: E402
from liang.paper import signals as SIG  # noqa: E402


def _cfg(tmp: Path) -> dict:
    cfg = load_config()
    cfg["_root"] = str(tmp)
    cfg["backtest"].update({"top_k": 2, "top_k_core": 2, "max_weight": 0.45, "rebalance_days": 5,
                            "initial_cash": 80000})
    cfg["backtest"]["short"]["enabled"] = False
    cfg["paper"]["initial_cash"] = 80000
    return cfg


def _daily():
    return sources.make_synthetic_daily(n_stocks=8, n_days=40, seed=3)


def _dates(daily):
    return sorted(pd.to_datetime(daily["date"]).dt.normalize().unique())


def _run_chain(tmp_path, n_days=8):
    """连续模拟盘：每个交易日盘后生成信号，次日开盘虚拟撮合。返回 (cfg, daily, ledger, dates)。"""
    cfg = _cfg(tmp_path)
    daily = _daily()
    dates = _dates(daily)
    L = LG.Ledger(cfg)
    for i in range(9, 9 + n_days):
        d = dates[i]
        prev_acc = L.latest_account(before=d.strftime("%Y-%m-%d"))
        holdings = L.get_positions(prev_acc["date"]) if prev_acc is not None else None
        sig = SIG.generate_signal(cfg, daily, d, holdings=holdings)
        SIG.write_signal(sig, cfg, d)
        res = BS.run_paper(cfg, daily, date=dates[i + 1], ledger=L)
        assert res["skipped"] is False and "error" not in res
    return cfg, daily, L, dates


def test_reports_on_empty_ledger(tmp_path):
    cfg = _cfg(tmp_path)
    L = LG.Ledger(cfg)
    wk = RC.build_weekly_report(cfg, ledger=L, daily=None, out_path=tmp_path / "outputs" / "w.md")
    assert "暂无模拟盘记录" in wk["markdown"] and wk["summary"]["n_days"] == 0
    assert Path(wk["path"]).exists()
    mo = RC.build_monthly_report(cfg, ledger=L, daily=None)
    assert "暂无模拟盘记录" in mo["markdown"]
    assert RPT.cmd_report(SimpleNamespace(cfg=cfg, paper=True, weekly=False, monthly=False, date=None, offline=True)) == 0
    assert RPT.cmd_report(SimpleNamespace(cfg=cfg, paper=False, weekly=True, monthly=False, date=None, offline=True)) == 0
    L.close()


def test_weekly_and_monthly_reports_content(tmp_path):
    cfg, daily, L, dates = _run_chain(tmp_path, n_days=8)
    acc = L.equity_series()
    assert len(acc) == 8
    wk = RC.build_weekly_report(cfg, ledger=L, daily=daily, out_path=tmp_path / "outputs" / "reports" / "weekly_x.md")
    md = wk["markdown"]
    for sec in ("模拟盘周报", "本周收益", "最大回撤", "换手", "持仓变动", "短线子策略", "持有期分布",
                "模拟盘 vs 回测净值偏差", "缺跑检测（MISSED）"):
        assert sec in md, f"周报缺少：{sec}"
    assert wk["summary"]["n_days"] == 5  # 最近 5 个交易日
    assert np.isfinite(wk["summary"]["return"]) and np.isfinite(wk["summary"]["turnover"])
    assert Path(wk["path"]).exists()
    assert "max_abs_deviation" in wk["summary"].get("reconcile", {})
    assert wk["summary"]["missed"]["n_missed"] == 0
    mo = RC.build_monthly_report(cfg, ledger=L, daily=daily, month_end=str(dates[-1].date()),
                                 out_path=tmp_path / "outputs" / "reports" / "monthly_x.md")
    for sec in ("模拟盘月报", "本月收益", "持有期分布", "模拟盘 vs 回测净值偏差"):
        assert sec in mo["markdown"], f"月报缺少：{sec}"
    assert mo["summary"]["n_days"] == 8 and np.isfinite(mo["summary"]["return"])
    L.close()


def test_reconcile_paper_vs_backtest(tmp_path):
    cfg, daily, L, dates = _run_chain(tmp_path, n_days=8)
    tab, sm = RC.reconcile_paper_vs_backtest(cfg, ledger=L, daily=daily, threshold=0.05)
    assert list(tab.columns) == ["date", "paper_equity", "paper_nav", "backtest_equity", "backtest_nav",
                                 "deviation", "flagged"]
    assert len(tab) == 8
    assert np.isfinite(tab["deviation"]).all()
    assert (tab["flagged"] == (tab["deviation"].abs() > 0.05)).all()
    assert sm["days"] == 8 and sm["threshold"] == 0.05
    assert sm["flagged"] == int(tab["flagged"].sum())
    assert sm["pass"] == bool(tab["deviation"].abs().max() <= 0.05)
    assert sm["max_abs_deviation"] == pytest.approx(float(tab["deviation"].abs().max()))
    assert sm["final_deviation"] == pytest.approx(float(tab["deviation"].iloc[-1]))
    # 偏差恒等式：paper_nav / backtest_nav - 1
    exp = tab["paper_nav"] / tab["backtest_nav"] - 1.0
    assert np.allclose(tab["deviation"], exp)
    # 阈值设为 -1 → 全部标红
    tab2, sm2 = RC.reconcile_paper_vs_backtest(cfg, ledger=L, daily=daily, threshold=-1.0)
    assert tab2["flagged"].all() and sm2["flagged"] == 8 and sm2["pass"] is False
    md_tbl = RC.format_reconcile_table(tab2)
    assert "标红" in md_tbl and "日期" in md_tbl
    # 空台账
    L2 = LG.Ledger(tmp_path / "empty.duckdb")
    t3, s3 = RC.reconcile_paper_vs_backtest(cfg, ledger=L2, daily=daily)
    assert len(t3) == 0 and s3["days"] == 0
    L2.close()
    L.close()


def test_missed_detection(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily()
    dates = _dates(daily)
    L = LG.Ledger(cfg)
    # 只在 3 天写入账户快照
    for i in (10, 11, 13):
        L.save_state(dates[i], 80000.0, [], 0.0, 80000.0, benchmark=None)
    L.record_missed(dates[12], "paper", "no_data: 模拟故障")
    tab = RC.missed_detection(cfg, ledger=L, daily=daily, start=str(dates[10].date()), end=str(dates[15].date()))
    assert list(tab.columns) == ["date", "status", "note"]
    assert len(tab) == 6
    assert tab["status"].tolist() == ["ok", "ok", "MISSED", "ok", "MISSED", "MISSED"]
    miss = tab[tab["status"] == "MISSED"]
    assert "模拟故障" in miss.iloc[0]["note"]
    assert "未完成" in miss.iloc[1]["note"]
    s = RC.missed_summary(tab)
    assert s["n_days"] == 6 and s["n_missed"] == 3 and len(s["missed_dates"]) == 3
    assert RC.missed_summary(pd.DataFrame(columns=["date", "status", "note"]))["n_missed"] == 0
    L.close()


def test_manual_slippage_summary(tmp_path):
    cfg = _cfg(tmp_path)
    dates = _dates(_daily())
    L = LG.Ledger(cfg)
    base = {"date": dates[12], "code": "000001", "side": "buy", "price": 10.0, "shares": 100, "fees": 5.0,
            "ref_price": 9.9, "ref_date": str(dates[11].date()), "note": ""}
    L.add_manual_fill({**base, "slippage_bp": 100.0})
    L.add_manual_fill({**base, "code": "000002", "side": "sell", "slippage_bp": -50.0})
    df = RC.manual_slippage_summary(cfg, ledger=L)
    r = df.iloc[0]
    assert int(r["n_fills"]) == 2
    assert r["avg_slippage_bp"] == pytest.approx(25.0)
    assert r["max_slippage_bp"] == pytest.approx(100.0) and r["min_slippage_bp"] == pytest.approx(-50.0)
    L2 = LG.Ledger(tmp_path / "empty2.duckdb")
    assert RC.manual_slippage_summary(cfg, ledger=L2).empty
    L2.close()
    L.close()


def test_trades_with_hold_days_fifo():
    tr = pd.DataFrame({
        "date": ["2024-01-02", "2024-01-04", "2024-01-08"],
        "code": ["000001", "000001", "000001"],
        "side": ["buy", "buy", "sell"],
        "price": [10.0, 11.0, 12.0],
        "shares": [100, 100, 150],
        "amount": [1000, 1100, 1800],
        "fees": [5, 5, 6],
        "holding_type": ["swing", "swing", "swing"],
        "strategy_id": ["s1", "s1", "s1"],
        "reason": ["buy", "buy", "sell"],
        "pnl": [0, 0, 200],
    })
    out = RC.trades_with_hold_days(tr)
    assert "hold_days" in out.columns
    sells = out[out["side"] == "sell"]
    buys = out[out["side"] == "buy"]
    assert buys["hold_days"].isna().all()
    assert len(sells) == 1 and np.isfinite(sells["hold_days"].iloc[0])
    # 150 股 = 100 股持 6 天 + 50 股持 4 天 → 自然日均 5.333 天 → /1.44
    assert sells["hold_days"].iloc[0] == pytest.approx(((6 * 100 + 4 * 50) / 150) / 1.44, rel=1e-6)
    assert RC.trades_with_hold_days(pd.DataFrame()).empty


def test_cmd_report_all_sections(tmp_path, capsys):
    cfg, daily, L, dates = _run_chain(tmp_path, n_days=6)
    from liang.data import store
    store.write_daily(daily, cfg)
    L.close()
    args = SimpleNamespace(cfg=cfg, paper=True, weekly=True, monthly=True, date=None, offline=True)
    rc = RPT.cmd_report(args)
    out = capsys.readouterr().out
    assert rc == 0
    assert "对账" in out and "已生成周报" in out and "已生成月报" in out
    rdir = tmp_path / "outputs" / "reports"
    assert any(p.name.startswith("weekly_") for p in rdir.glob("*.md"))
    assert any(p.name.startswith("monthly_") for p in rdir.glob("*.md"))