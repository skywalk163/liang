"""真实数据覆盖与 PIT 可用性审计测试（T-1284）。全离线、tmp_path 快速。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang import auto as AUTO  # noqa: E402
from liang.config import load_config  # noqa: E402
from liang.data import auxdata, pit, real_audit as RDA, sources, store  # noqa: E402


def _cfg(root: Path, n_stocks: int = 12, n_days: int = 60, seed: int = 6, write_daily: bool = True) -> dict:
    cfg = load_config()
    cfg["_root"] = str(root)
    cfg["backtest"].update({"top_k": 6, "top_k_core": 4, "rebalance_days": 5, "initial_cash": 80000,
                            "max_weight": 0.30})
    cfg["backtest"].setdefault("short", {})["enabled"] = False
    cfg["paper"]["initial_cash"] = 80000
    cfg["research"].update({"max_new_candidates_per_week": 2, "max_promotions_per_month": 1,
                            "daily_time_limit_min": 120, "experiment_log": "docs/实验记录.md"})
    if write_daily:
        store.write_daily(sources.make_synthetic_daily(n_stocks=n_stocks, n_days=n_days, seed=seed), cfg)
    return cfg


def _warn_codes(rep: dict) -> list[str]:
    return [w["code"] if isinstance(w, dict) else str(w) for w in rep.get("warnings") or []]


def test_empty_data_and_no_snapshots_safe_and_readonly(tmp_path):
    cfg = _cfg(tmp_path, write_daily=False)
    rep = RDA.audit_real_data(cfg)
    json.dumps(rep, ensure_ascii=False)
    assert rep["ok"] is True
    assert rep["daily"]["n_rows"] == 0 and rep["daily"]["n_days"] == 0
    assert rep["snapshots"]["n_snapshot_dates"] == 0 and rep["snapshots"]["sources"] == {}
    fl = rep["flags"]
    assert fl["has_daily"] is False and fl["has_snapshots"] is False
    assert fl["synthetic_only"] is False and fl["has_real_history"] is False
    assert fl["history_short"] is True and fl["determinable"] is False
    assert rep["coverage"]["asof_coverage_ratio"] is None
    assert "无法判断" in rep["coverage"]["note"]
    codes = _warn_codes(rep)
    assert "PIT_NO_DAILY" in codes and "PIT_NO_SNAPSHOTS" in codes
    # 纯只读：不创建任何目录/文件
    assert not (tmp_path / "data").exists() and not (tmp_path / "outputs").exists()
    md = RDA.render_audit_markdown(rep)
    assert "## 真实数据覆盖审计" in md and "无法判断" in md
    assert RDA.render_audit_markdown(None).startswith("## 真实数据覆盖审计")
    assert "PIT_AUDIT_ERROR" in RDA.render_audit_markdown({"ok": False, "error": "boom"})


def test_synthetic_only_snapshots_trigger_warning(tmp_path):
    cfg = _cfg(tmp_path, n_stocks=12, n_days=90)
    auxdata.sync_constituents(cfg, offline=True, force=True)
    rep = RDA.audit_real_data(cfg)
    json.dumps(rep, ensure_ascii=False)
    assert rep["daily"]["n_codes"] == 12 and rep["daily"]["n_days"] == 90
    s = rep["snapshots"]
    assert s["n_snapshot_dates"] == 3
    assert s["sources"] == {"synthetic": 6}  # 3 期 × 2 指数
    assert s["source_basis"] == "per_period_table"
    fl = rep["flags"]
    assert fl["has_snapshots"] is True and fl["synthetic_only"] is True
    assert fl["has_real_history"] is False and fl["history_short"] is False
    assert fl["determinable"] is True
    codes = _warn_codes(rep)
    assert "PIT_SYNTHETIC_ONLY" in codes and "PIT_NO_SNAPSHOTS" not in codes
    c = rep["coverage"]
    assert c["trading_days"] == 90
    assert c["days_before_first_snapshot"] == 0
    assert c["days_with_asof_snapshot"] == 90 and c["asof_coverage_ratio"] == 1.0
    assert c["intersection_n"] == 12 and c["only_daily_n"] == 0 and c["only_snapshot_n"] == 0
    assert c["snapshot_covered_ratio"] == 1.0 and c["daily_covered_by_snapshot_ratio"] == 1.0
    md = RDA.render_audit_markdown(rep)
    assert "PIT_SYNTHETIC_ONLY" in md and "synthetic=6" in md


def test_multi_period_real_marked_snapshots_coverage_and_pool_diff(tmp_path):
    cfg = _cfg(tmp_path, n_stocks=10, n_days=40)
    dates = store.trade_dates(cfg)
    codes = sorted(store.list_codes(cfg))
    d1, d2 = dates[10], dates[-1]
    # 两期真实来源（akshare）快照：最新期缺 codes[-1] 一只 → 仅日线 1 只
    rows = []
    for d, cs in ((d1, codes[:9]), (d2, codes[:9])):
        for c in cs:
            rows.append({"date": d, "index_code": "000300", "code": c})
    pit.write_snapshots(cfg, pd.DataFrame(rows), mode="replace", source="akshare")
    rep = RDA.audit_real_data(cfg)
    s = rep["snapshots"]
    assert s["n_snapshot_dates"] == 2 and s["first_date"] == d1 and s["last_date"] == d2
    assert s["sources"] == {"akshare": 2} and s["source_basis"] == "per_period_table"
    assert s["by_index_latest"]["000300"] == {"date": d2, "n_codes": 9}
    fl = rep["flags"]
    assert fl["has_real_history"] is True and fl["synthetic_only"] is False
    assert fl["history_short"] is False and fl["before_first_snapshot"] is True
    assert fl["snapshot_covers_little"] is False and fl["meta_source_fallback"] is False
    c = rep["coverage"]
    assert c["trading_days"] == 40
    assert c["days_before_first_snapshot"] == 10
    assert c["days_with_asof_snapshot"] == 30 and c["days_without_asof_snapshot"] == 10
    assert c["asof_coverage_ratio"] == 0.75
    assert c["by_index"]["000300"]["days_with_asof_snapshot"] == 30
    assert c["by_index"]["000300"]["days_before_first_snapshot"] == 10
    assert c["latest_snapshot_n"] == 9 and c["daily_pool_n"] == 10
    assert c["intersection_n"] == 9 and c["only_daily_n"] == 1 and c["only_snapshot_n"] == 0
    assert c["only_daily"] == [codes[-1]]
    assert c["snapshot_covered_ratio"] == 1.0 and c["daily_covered_by_snapshot_ratio"] == 0.9
    codes_w = _warn_codes(rep)
    assert "PIT_BEFORE_FIRST_SNAPSHOT" in codes_w
    assert "PIT_SYNTHETIC_ONLY" not in codes_w and "PIT_HISTORY_SHORT" not in codes_w
    assert "PIT_SNAPSHOT_COVERS_LITTLE" not in codes_w
    md = RDA.render_audit_markdown(rep)
    assert "30/40" in md and "仅日线 1" in md and "PIT_BEFORE_FIRST_SNAPSHOT" in md


def test_meta_fallback_short_history_and_covers_little(tmp_path):
    # 1) 单一 meta 来源 + 单期快照 → meta_fallback + history_short
    cfg = _cfg(tmp_path / "a", n_stocks=10, n_days=30)
    dates = store.trade_dates(cfg)
    codes = sorted(store.list_codes(cfg))
    store.write_aux(cfg, "index_constituents", pd.DataFrame([
        {"date": dates[-1], "index_code": "000300", "code": c} for c in codes[:2]
    ]))
    store.write_aux(cfg, "index_constituents_meta", pd.DataFrame([{"source": "manual", "updated": "2026-01-01"}]))
    rep = RDA.audit_real_data(cfg)
    assert rep["snapshots"]["sources"] == {"manual": 1} and rep["snapshots"]["meta_fallback"] is True
    assert rep["snapshots"]["source_basis"] == "meta_fallback"
    assert rep["flags"]["has_real_history"] is True and rep["flags"]["synthetic_only"] is False
    assert rep["flags"]["history_short"] is True and rep["flags"]["meta_source_fallback"] is True
    codes_w = _warn_codes(rep)
    assert "PIT_META_SOURCE_FALLBACK" in codes_w and "PIT_HISTORY_SHORT" in codes_w
    # 最新快照仅 2 只 vs 日线 10 只 → covers_little
    assert rep["flags"]["snapshot_covers_little"] is True
    assert "PIT_SNAPSHOT_COVERS_LITTLE" in codes_w
    assert rep["coverage"]["intersection_n"] == 2 and rep["coverage"]["only_daily_n"] == 8


def test_auto_daily_report_contains_real_data_coverage_section(tmp_path):
    cfg = _cfg(tmp_path, n_stocks=12, n_days=90)
    auxdata.sync_constituents(cfg, offline=True, force=True)
    daily = store.read_daily(cfg)
    ds = pd.Timestamp(daily["date"].max()).strftime("%Y-%m-%d")

    # dry-run：不执行重计算、不写文件，返回契约保持
    dry = AUTO.daily_run(cfg, date=ds, dry_run=True)
    assert set(dry["stages"].keys()) == set(AUTO.STAGES_DAILY)
    assert dry["real_data_audit"]["status"] == "skipped_dry_run"

    out = AUTO.daily_run(cfg, date=ds, offline=True, daily=daily)
    assert out["ok"] is True, out["stages"]
    assert set(out["stages"].keys()) == set(AUTO.STAGES_DAILY)
    assert "real_data_audit" in out and isinstance(out["real_data_audit"], dict)
    assert out["real_data_audit"]["flags"]["synthetic_only"] is True
    txt = Path(out["report_path"]).read_text(encoding="utf-8")
    assert "## PIT 股票池" in txt and "## 真实数据覆盖审计" in txt
    assert txt.index("## PIT 股票池") < txt.index("## 真实数据覆盖审计")
    assert "PIT_SYNTHETIC_ONLY" in txt and "真实数据覆盖审计" in txt


def test_auto_weekly_monthly_reports_include_audit_and_exception_is_safe(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, n_stocks=12, n_days=90)
    daily = store.read_daily(cfg)
    ds = pd.Timestamp(daily["date"].max()).strftime("%Y-%m-%d")

    wk = AUTO.weekly_run(cfg, date=ds, offline=True, daily=daily, n_candidates=0, seed=5)
    assert wk["ok"] is True, wk["stages"]
    assert set(wk["stages"].keys()) == set(AUTO.STAGES_WEEKLY)
    assert "real_data_audit" in wk
    wtxt = Path(wk["report_path"]).read_text(encoding="utf-8")
    assert "## 真实数据覆盖审计" in wtxt and "PIT_NO_SNAPSHOTS" in wtxt  # 无快照 → 明确无法判断

    mo = AUTO.monthly_run(cfg, date=ds, offline=True, daily=daily, run_model_check=False)
    assert mo["ok"] is True, mo["stages"]
    assert set(mo["stages"].keys()) == set(AUTO.STAGES_MONTHLY)
    assert "real_data_audit" in mo
    mtxt = Path(mo["report_path"]).read_text(encoding="utf-8")
    assert "## 真实数据覆盖审计" in mtxt

    # 审计异常必须降级为报告 warning，不得让 auto 失败
    def boom(*a, **k):
        raise RuntimeError("audit boom")

    monkeypatch.setattr(RDA, "audit_real_data", boom)
    out = AUTO.daily_run(cfg, date=ds, offline=True, daily=daily)
    assert out["ok"] is True, out["stages"]
    assert out["real_data_audit"]["ok"] is False
    assert "PIT_AUDIT_ERROR" in out["real_data_audit"]["warning_codes"]
    rtxt = Path(out["report_path"]).read_text(encoding="utf-8")
    assert "## 真实数据覆盖审计" in rtxt and "audit boom" in rtxt