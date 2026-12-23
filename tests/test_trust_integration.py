"""T-1228 前向判决/一致性审计接入自动闭环的集成测试。"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang import alerts as AL  # noqa: E402
from liang import auto as AUTO  # noqa: E402
from liang.config import load_config  # noqa: E402
from liang.data import sources  # noqa: E402
from liang.paper import signals as SIG  # noqa: E402

_CACHE: dict = {}


def _daily():
    if "d" not in _CACHE:
        _CACHE["d"] = sources.make_synthetic_daily(n_stocks=24, n_days=90, seed=8)
    return _CACHE["d"].copy()


def _cfg(tmp: Path, **paper) -> dict:
    cfg = load_config()
    cfg["_root"] = str(tmp)
    cfg["backtest"].update({"top_k": 6, "top_k_core": 5, "rebalance_days": 5,
                            "initial_cash": 80000, "max_weight": 0.3})
    cfg["backtest"].setdefault("short", {})["enabled"] = False
    cfg["paper"]["initial_cash"] = 80000
    cfg["research"].update({"max_new_candidates_per_week": 2, "max_promotions_per_month": 1,
                            "daily_time_limit_min": 120, "experiment_log": "docs/实验记录.md"})
    for k, v in paper.items():
        cfg["paper"][k] = v
    return cfg


def _ds(daily, idx=-1) -> str:
    dates = sorted(pd.DatetimeIndex(pd.to_datetime(daily["date"])).normalize().unique())
    return pd.Timestamp(dates[idx]).strftime("%Y-%m-%d")


def _fake_verdict(status="downgrade", reason="测试劣化"):
    return {
        "status": status, "verdict": status, "sample_days": 30, "sharpe": -0.5,
        "expected_sharpe": 1.0, "sharpe_gap": 1.5,
        "rolling_sharpe_mean": -0.4, "rolling_sharpe_ci_low": -0.9, "rolling_sharpe_ci_high": 0.1,
        "max_drawdown": 0.18, "expected_max_drawdown": 0.10, "mdd_limit": 0.15,
        "reason": reason, "reasons": [reason],
    }


def _fake_audit_report(consistent=True):
    defects = [] if consistent else [{
        "key": {"date": "2026-01-05", "code": "000001", "side": "buy"},
        "field": "price", "backtest": 10.0, "paper": 10.1, "defect": True, "note": "测试差异",
    }]
    return {
        "consistent": consistent, "defects": defects, "defect_count": len(defects),
        "n_fills_backtest": 2, "n_fills_paper": 2, "n_rejects_backtest": 0, "n_rejects_paper": 0,
        "n_keys": 2, "max_price_diff": 0.0 if consistent else 0.1,
        "max_shares_diff": 0.0, "max_fees_diff": 0.0, "max_slippage_diff_bp": 0.0,
        "tolerances": {}, "signal_dates": ["2026-01-02"], "exec_dates": ["2026-01-05"],
        "start": "2026-01-02", "end": "2026-01-05",
        "compliance": "纯虚拟资金研究审计，不构成投资建议",
    }


def test_daily_real_flow_records_insufficient_verdict(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily()
    ds = _ds(daily)
    out = AUTO.daily_run(cfg, date=ds, offline=True, daily=daily)
    assert out["ok"] is True, out["stages"]
    assert out["stages"]["forward_verdict"]["ok"] is True
    assert out["forward_verdict"]["status"] == "insufficient"
    assert "样本不足" in out["forward_verdict"]["reason"]
    rp = Path(out["report_path"])
    txt = rp.read_text(encoding="utf-8")
    assert "## 前向验证判决" in txt and "样本不足" in txt
    assert any("前向判决" in s["note"] for s in [out["stages"]["forward_verdict"]])


def test_daily_review_downgrade_marks_and_alerts(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    daily = _daily()
    ds = _ds(daily)
    monkeypatch.setattr(AUTO.FV, "evaluate_forward_verdict", lambda *a, **k: _fake_verdict("downgrade", "夏普劣化测试"))
    out = AUTO.daily_run(cfg, date=ds, offline=True, daily=daily)
    assert "FORWARD_VERDICT_DOWNGRADE" in out["markers"]
    al = AL.load_alerts(cfg, date=ds)
    assert any(a["category"] == "forward_verdict" and a["level"] == "error" for a in al)
    txt = Path(out["report_path"]).read_text(encoding="utf-8")
    assert "降级" in txt or "downgrade" in txt
    assert "夏普劣化测试" in txt
    # 只做纸上标记与告警，不修改虚拟账户/真实交易：台账仍只有当日一条
    from liang.paper.ledger import Ledger
    L = Ledger(cfg)
    assert len(L.equity_series()) == 1
    L.close()


def test_daily_verdict_exception_safe_fallback(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    daily = _daily()
    ds = _ds(daily)

    def boom(*a, **k):
        raise RuntimeError("判决器异常")

    monkeypatch.setattr(AUTO.FV, "evaluate_forward_verdict", boom)
    out = AUTO.daily_run(cfg, date=ds, offline=True, daily=daily)
    assert out["forward_verdict"]["status"] == "error"
    assert out["stages"]["forward_verdict"]["ok"] is False
    assert "FORWARD_VERDICT_FAILED" in out["markers"]
    al = AL.load_alerts(cfg, date=ds)
    assert any(a["category"] == "forward_verdict" and a["level"] == "error" for a in al)
    rp = Path(out["report_path"])
    assert rp.exists()
    txt = rp.read_text(encoding="utf-8")
    assert "前向判决失败/跳过" in txt


def _write_signal(cfg, date_ts):
    sig = pd.DataFrame([{
        "date": pd.Timestamp(date_ts).strftime("%Y-%m-%d"), "code": "000001", "name": "测试",
        "action": "买", "target_weight": 0.1, "ref_price": 10.0, "score": 1.0,
        "holding_type": "swing", "pool": "core", "strategy_id": "s1", "reason": "test",
    }])
    SIG.write_signal(sig, cfg, date_ts)


def test_weekly_consistency_audit_disabled_by_default(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily()
    ds = _ds(daily)
    out = AUTO.weekly_run(cfg, date=ds, offline=True, daily=daily, n_candidates=0, seed=5)
    assert out["ok"] is True, out["stages"]
    assert out["consistency_audit"]["ran"] is False
    assert out["stages"]["consistency_audit"]["ok"] is True
    rp = Path(out["report_path"])
    txt = rp.read_text(encoding="utf-8")
    assert "## 回测-模拟盘一致性审计" in txt and "未运行" in txt


def test_weekly_consistency_audit_enabled_consistent(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, consistency_audit={"enabled": True})
    daily = _daily()
    ds = _ds(daily)
    dates = sorted(pd.DatetimeIndex(pd.to_datetime(daily["date"])).normalize().unique())
    _write_signal(cfg, dates[-2])
    captured = {}

    def fake_audit(cfg_, daily_, signals_, **kw):
        captured["n_signals"] = len(signals_)
        return _fake_audit_report(True)

    monkeypatch.setattr(AUTO.CA, "audit_consistency", fake_audit)
    out = AUTO.weekly_run(cfg, date=ds, offline=True, daily=daily, n_candidates=0, seed=5)
    assert out["consistency_audit"]["ran"] is True
    assert out["consistency_audit"]["consistent"] is True
    assert captured["n_signals"] >= 1
    assert out["stages"]["consistency_audit"]["ok"] is True
    assert out["ok"] is True, out["stages"]
    assert Path(out["consistency_audit"]["report_json"]).exists()
    txt = Path(out["report_path"]).read_text(encoding="utf-8")
    assert "## 回测-模拟盘一致性审计" in txt and "一致（通过）" in txt


def test_weekly_consistency_audit_defect_flagged_but_report_kept(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, consistency_audit={"enabled": True})
    daily = _daily()
    ds = _ds(daily)
    dates = sorted(pd.DatetimeIndex(pd.to_datetime(daily["date"])).normalize().unique())
    _write_signal(cfg, dates[-2])
    monkeypatch.setattr(AUTO.CA, "audit_consistency", lambda *a, **k: _fake_audit_report(False))
    out = AUTO.weekly_run(cfg, date=ds, offline=True, daily=daily, n_candidates=0, seed=5)
    assert out["consistency_audit"]["ran"] is True
    assert out["consistency_audit"]["consistent"] is False
    assert out["stages"]["consistency_audit"]["ok"] is False
    rp = Path(out["report_path"])
    assert rp.exists()
    txt = rp.read_text(encoding="utf-8")
    assert "发现不一致（工程缺陷）" in txt
    al = AL.load_alerts(cfg, date=ds)
    assert any(a["category"] == "consistency_audit" and a["level"] == "error" for a in al)
    # 周报仍正常生成（不阻断）
    assert out["stages"]["weekly_report"]["ok"] is True


def test_weekly_consistency_audit_exception_skips_safely(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, consistency_audit={"enabled": True})
    daily = _daily()
    ds = _ds(daily)
    dates = sorted(pd.DatetimeIndex(pd.to_datetime(daily["date"])).normalize().unique())
    _write_signal(cfg, dates[-2])

    def boom(*a, **k):
        raise RuntimeError("审计依赖缺失")

    monkeypatch.setattr(AUTO.CA, "audit_consistency", boom)
    out = AUTO.weekly_run(cfg, date=ds, offline=True, daily=daily, n_candidates=0, seed=5)
    assert out["consistency_audit"]["ran"] is False
    assert out["stages"]["consistency_audit"]["ok"] is True
    assert "跳过/失败" in out["stages"]["consistency_audit"]["note"]
    rp = Path(out["report_path"])
    assert rp.exists() and "回测-模拟盘一致性审计" in rp.read_text(encoding="utf-8")
    assert out["ok"] is True, out["stages"]