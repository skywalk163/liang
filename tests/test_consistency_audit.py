"""T-1227 回测-模拟盘逐笔一致性审计测试（合成数据、临时隔离账本）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang.config import load_config  # noqa: E402
from liang.data import sources  # noqa: E402
from liang.paper import consistency_audit as CA  # noqa: E402


def _cfg(tmp: Path) -> dict:
    cfg = load_config()
    cfg["_root"] = str(tmp)
    cfg["backtest"].update({"top_k": 2, "top_k_core": 2, "max_weight": 0.45,
                            "rebalance_days": 5, "initial_cash": 80000})
    cfg["backtest"].setdefault("short", {})["enabled"] = False
    cfg["paper"]["initial_cash"] = 80000
    return cfg


def _daily():
    return sources.make_synthetic_daily(n_stocks=8, n_days=40, seed=3)


def _dates(daily):
    return sorted(pd.DatetimeIndex(pd.to_datetime(daily["date"])).normalize().unique())


def _signals(daily):
    d = _dates(daily)
    codes = sorted(daily["code"].astype(str).str.zfill(6).unique())
    d1, d2 = d[29], d[30]
    df1 = pd.DataFrame([
        {"date": d1, "code": codes[0], "action": "买", "target_weight": 0.25, "ref_price": 10.0,
         "score": 1.0, "holding_type": "swing", "strategy_id": "s1", "reason": "t"},
        {"date": d1, "code": codes[1], "action": "买", "target_weight": 0.25, "ref_price": 10.0,
         "score": 0.9, "holding_type": "swing", "strategy_id": "s1", "reason": "t"},
    ])
    df2 = pd.DataFrame([
        {"date": d2, "code": codes[0], "action": "卖", "target_weight": 0.0, "ref_price": 10.0,
         "score": 0.0, "holding_type": "swing", "strategy_id": "s1", "reason": "t"},
        {"date": d2, "code": codes[1], "action": "持有", "target_weight": 0.25, "ref_price": 10.0,
         "score": 0.9, "holding_type": "swing", "strategy_id": "s1", "reason": "t"},
        {"date": d2, "code": codes[2], "action": "买", "target_weight": 0.20, "ref_price": 10.0,
         "score": 0.8, "holding_type": "swing", "strategy_id": "s1", "reason": "t"},
    ])
    return pd.concat([df1, df2], ignore_index=True)


def test_consistent_same_signals_and_isolation(tmp_path):
    cfg = _cfg(tmp_path / "prod")
    daily = _daily()
    sig = _signals(daily)
    cfg_before = json.loads(json.dumps({k: v for k, v in cfg.items() if k != "_root"}))
    report = CA.audit_consistency(cfg, daily, sig)
    assert report["consistent"] is True, report["defects"]
    assert report["defect_count"] == 0
    assert report["n_fills_backtest"] == report["n_fills_paper"] == 4
    assert report["n_rejects_backtest"] == report["n_rejects_paper"] == 0
    assert report["max_price_diff"] <= 1e-8
    assert report["max_shares_diff"] == 0
    assert report["max_slippage_diff_bp"] <= 1e-6
    json.dumps(report, ensure_ascii=False)
    # 隔离性：不污染调用方配置，不在生产根目录落账本/信号
    assert cfg["_root"] == str(tmp_path / "prod")
    assert {k: v for k, v in cfg.items() if k != "_root"} == cfg_before
    assert not (tmp_path / "prod" / "data" / "paper" / "ledger.duckdb").exists()
    assert not (tmp_path / "prod" / "outputs").exists()
    # 报告写出
    paths = CA.write_consistency_report(report, tmp_path / "audit_report")
    assert Path(paths["json"]).exists() and Path(paths["md"]).exists()
    md = Path(paths["md"]).read_text(encoding="utf-8")
    assert "一致（通过）" in md and "回测-模拟盘一致性审计报告" in md
    data = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
    assert data["consistent"] is True


def test_both_reject_same_reason_no_false_positive(tmp_path):
    cfg = _cfg(tmp_path / "prod")
    daily = _daily()
    sig = _signals(daily)
    d = _dates(daily)
    codes = sorted(daily["code"].astype(str).str.zfill(6).unique())
    # 移除执行日该股票行情：回测与模拟盘都应拒绝（no_open_price）
    daily2 = daily[~((pd.to_datetime(daily["date"]).dt.normalize() == d[30]) & (daily["code"].astype(str).str.zfill(6) == codes[0]))].copy()
    sig2 = sig[(sig["code"] == codes[0]) & (pd.to_datetime(sig["date"]).dt.normalize() == d[29])].copy()  # 只保留第一日买 codes[0]
    report = CA.audit_consistency(cfg, daily2, sig2)
    assert report["n_fills_backtest"] == 0 and report["n_fills_paper"] == 0
    assert report["n_rejects_backtest"] >= 1 and report["n_rejects_paper"] >= 1
    assert report["consistent"] is True, report["defects"]
    assert report["n_keys"] == 1


def test_detect_outcome_mismatch_limit_up_vs_paper(tmp_path):
    cfg = _cfg(tmp_path / "prod")
    daily = _daily()
    d = _dates(daily)
    code = sorted(daily["code"].astype(str).str.zfill(6).unique())[0]
    # 执行日开盘涨停：回测规则拒绝 limit_up；模拟盘当前只检查开盘价存在 -> 成交
    mask = (pd.to_datetime(daily["date"]).dt.normalize() == d[30]) & (daily["code"].astype(str).str.zfill(6) == code)
    daily.loc[mask, "open"] = daily.loc[mask, "pre_close"] * 1.10
    sig = pd.DataFrame([{"date": d[29], "code": code, "action": "买", "target_weight": 0.2,
                         "ref_price": 10.0, "score": 1.0, "holding_type": "swing",
                         "strategy_id": "s1", "reason": "t"}])
    report = CA.audit_consistency(cfg, daily, sig)
    assert report["consistent"] is False
    fields = [x["field"] for x in report["defects"]]
    assert "outcome" in fields, report["defects"]
    diff = report["defects"][0]
    assert diff["key"]["code"] == code and diff["key"]["side"] == "buy"
    assert diff["backtest"]["status"] == "rejected" and "limit_up" in diff["backtest"]["reasons"]
    assert diff["paper"]["status"] == "filled"


def test_detect_price_and_slippage_mismatch(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path / "prod")
    daily = _daily()
    sig = _signals(daily)
    orig = CA.BS.run_paper

    def tampered(cfg, daily, date=None, ledger=None, **kw):
        res = orig(cfg, daily, date=date, ledger=ledger, **kw)
        ds = pd.Timestamp(date).strftime("%Y-%m-%d")
        if ledger is not None:
            ledger.con.execute('UPDATE trades SET price = price * 1.01 WHERE "date" = ?', [ds])
        return res

    monkeypatch.setattr(CA.BS, "run_paper", tampered)
    report = CA.audit_consistency(cfg, daily, sig)
    assert report["consistent"] is False
    fields = {x["field"] for x in report["defects"]}
    assert "price" in fields and "slippage_bp" in fields, report["defects"]
    assert report["max_price_diff"] > 0 and report["max_slippage_diff_bp"] > 0
    md = CA.format_consistency_report(report)
    assert "发现不一致（工程缺陷）" in md and "差异明细" in md


def test_detect_reject_reason_mismatch(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path / "prod")
    daily = _daily()
    d = _dates(daily)
    code = sorted(daily["code"].astype(str).str.zfill(6).unique())[0]
    daily2 = daily[~((pd.to_datetime(daily["date"]).dt.normalize() == d[30]) & (daily["code"].astype(str).str.zfill(6) == code))].copy()
    sig = pd.DataFrame([{"date": d[29], "code": code, "action": "买", "target_weight": 0.2,
                         "ref_price": 10.0, "score": 1.0, "holding_type": "swing",
                         "strategy_id": "s1", "reason": "t"}])
    orig = CA.BS.run_paper

    def tampered(cfg, daily, date=None, ledger=None, audit=None, **kw):
        res = orig(cfg, daily, date=date, ledger=ledger, audit=audit, **kw)
        if audit is not None:
            for r in audit:
                r["reason"] = "custom_reason"
        return res

    monkeypatch.setattr(CA.BS, "run_paper", tampered)
    report = CA.audit_consistency(cfg, daily2, sig)
    assert report["consistent"] is False
    fields = [x["field"] for x in report["defects"]]
    assert "reject_reason" in fields, report["defects"]
    diff = [x for x in report["defects"] if x["field"] == "reject_reason"][0]
    assert diff["backtest"] == ["no_open_price"] and diff["paper"] == ["custom_reason"]


def test_empty_signals_and_input_errors(tmp_path):
    cfg = _cfg(tmp_path / "prod")
    daily = _daily()
    rep = CA.audit_consistency(cfg, daily, pd.DataFrame(columns=["date", "code", "action"]))
    assert rep["consistent"] is True and rep["n_fills_backtest"] == 0
    assert "note" in rep
    with pytest.raises(ValueError):
        CA.audit_consistency(cfg, daily, pd.DataFrame([{"code": "000001", "action": "买"}]))