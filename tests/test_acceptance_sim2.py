"""验收补卡 T-1218：8 周自动研究闭环无人值守模拟测试（合成数据、离线）。"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang import auto as AUTO  # noqa: E402
from liang.config import load_config  # noqa: E402
from liang.data import sources  # noqa: E402


def _cfg(tmp: Path) -> dict:
    cfg = load_config()
    cfg["_root"] = str(tmp)
    cfg["backtest"].update({"top_k": 6, "top_k_core": 5, "rebalance_days": 5, "initial_cash": 80000, "max_weight": 0.3})
    if "short" in cfg.get("backtest", {}):
        cfg["backtest"]["short"]["enabled"] = False
    cfg["research"].update({"max_new_candidates_per_week": 2, "max_promotions_per_month": 1,
                            "daily_time_limit_min": 120, "experiment_log": "docs/实验记录.md"})
    return cfg


def _eight_week_dates(daily: pd.DataFrame) -> list[str]:
    dates = sorted(pd.to_datetime(daily["date"]).dt.normalize().unique())
    picked: dict[tuple[int, int], pd.Timestamp] = {}
    for d in reversed(dates):
        iso = pd.Timestamp(d).isocalendar()
        key = (int(iso[0]), int(iso[1]))
        if key not in picked:
            picked[key] = pd.Timestamp(d)
        if len(picked) >= 8:
            break
    assert len(picked) == 8
    return [d.strftime("%Y-%m-%d") for d in sorted(picked.values())]


def test_8_week_auto_research_closed_loop(tmp_path):
    cfg = _cfg(tmp_path)
    daily = sources.make_synthetic_daily(n_stocks=24, n_days=260, seed=8)
    weeks = _eight_week_dates(daily)
    assert len(weeks) == 8
    # 确认 8 个日期分属 8 个不同 ISO 周
    tags = {pd.Timestamp(d).strftime("%G-W%V") for d in weeks}
    assert len(tags) == 8

    log_path = tmp_path / "docs" / "实验记录.md"
    sizes = []
    for ds in weeks:
        out = AUTO.weekly_run(cfg, date=ds, offline=True, daily=daily, n_candidates=2, seed=5)
        assert out["ok"] is True, (ds, out["stages"])
        for st in AUTO.STAGES_WEEKLY:
            assert out["stages"][st]["ok"] is True, (ds, st, out["stages"][st])
        rp = Path(out["report_path"])
        assert rp.exists() and rp.name == f"weekly_{ds}.md", rp
        assert out["research"]["n_candidates"] == 2, (ds, out["research"])
        assert log_path.exists()
        sizes.append(log_path.stat().st_size)
    assert all(s > 0 for s in sizes) and sizes[-1] >= sizes[0]

    P = AUTO._load_pipeline()
    q = P.ResearchQueue(cfg)
    try:
        queued = q.list()
        assert len(queued) == 16
        assert queued["week"].nunique() == 8
        assert (queued.groupby("week").size() == 2).all()
        # 同一周重复运行：配额已耗尽，不再新增候选
        last = weeks[-1]
        out_again = AUTO.weekly_run(cfg, date=last, offline=True, daily=daily, n_candidates=2, seed=5)
        assert out_again["ok"] is True
        assert out_again["research"]["n_candidates"] == 0
        assert "上限" in (out_again["research"].get("stopped_reason") or "")
        assert len(q.list()) == 16
    finally:
        q.close()

    # 月度评审/月报闭环
    mout = AUTO.monthly_run(cfg, date=weeks[-1], offline=True, daily=daily, run_model_check=False)
    assert mout["ok"] is True, mout["stages"]
    assert mout["stages"]["research_monthly"]["ok"] is True
    mrp = Path(mout["report_path"])
    assert mrp.exists() and mrp.name == f"monthly_{weeks[-1]}.md" and "月报" in mrp.read_text(encoding="utf-8")
