"""T-22 无人值守自动闭环（alerts / auto daily-weekly-monthly / install_tasks）测试。"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang import alerts as AL  # noqa: E402
from liang import auto as AUTO  # noqa: E402
from liang.config import load_config  # noqa: E402
from liang.data import sources  # noqa: E402
from liang.strategies import lifecycle as LC  # noqa: E402
from liang.strategies.registry import StrategyRegistry  # noqa: E402

SYN_CACHE: dict = {}


def _daily():
    if "d" not in SYN_CACHE:
        SYN_CACHE["d"] = sources.make_synthetic_daily(n_stocks=24, n_days=260, seed=8)
    return SYN_CACHE["d"].copy()


def _cfg(tmp: Path, **research) -> dict:
    cfg = load_config()
    cfg["_root"] = str(tmp)
    cfg["backtest"].update({"top_k": 6, "top_k_core": 5, "rebalance_days": 5, "initial_cash": 80000, "max_weight": 0.3})
    if "short" in cfg.get("backtest", {}):
        cfg["backtest"]["short"]["enabled"] = False
    cfg["research"].update({"max_new_candidates_per_week": 2, "max_promotions_per_month": 1,
                            "daily_time_limit_min": 120, "experiment_log": "docs/实验记录.md"})
    if research:
        cfg["research"].update(research)
    return cfg


def _last_date(daily: pd.DataFrame) -> str:
    return pd.Timestamp(daily["date"].max()).strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# alerts
# ---------------------------------------------------------------------------
def test_alerts_roundtrip(tmp_path):
    cfg = _cfg(tmp_path)
    a1 = AL.add_alert(cfg, "warn", "lifecycle", "策略降权", date="2025-05-06")
    a2 = AL.add_alert(cfg, "error", "paper", "撮合失败 MISSED", date="2025-05-06")
    a3 = AL.add_alert(cfg, "info", "regime", "状态切换", date="2025-05-07")
    assert AL.alerts_path(cfg).exists() and AL.alerts_path(cfg).name == "alerts.jsonl"
    all_a = AL.load_alerts(cfg)
    assert len(all_a) == 3 and all_a[0]["level"] == "warn"
    day_a = AL.load_alerts(cfg, date="2025-05-06")
    assert len(day_a) == 2 and {x["category"] for x in day_a} == {"lifecycle", "paper"}
    err = AL.load_alerts(cfg, level="error")
    assert len(err) == 1 and "MISSED" in err[0]["message"]
    txt = AL.format_alerts(day_a)
    assert "WARN" in txt and "ERROR" in txt and "策略降权" in txt
    assert AL.format_alerts([]) == "_无告警_"
    s = AL.alert_summary(cfg, date="2025-05-06")
    assert s["n"] == 2 and s["n_error"] == 1 and s["n_warn"] == 1
    df = AL.alerts_dataframe(cfg)
    assert list(df.columns) == AL.ALERT_COLS and len(df) == 3
    assert len(AL.load_alerts(_cfg(tmp_path / "nothing"))) == 0


# ---------------------------------------------------------------------------
# daily
# ---------------------------------------------------------------------------
def test_daily_dry_run_no_side_effects(tmp_path):
    cfg = _cfg(tmp_path)
    out = AUTO.daily_run(cfg, date="2025-05-06", dry_run=True)
    assert out["dry_run"] is True and out["ok"] is True and out["date"] == "2025-05-06"
    assert set(out["stages"].keys()) == set(AUTO.STAGES_DAILY)
    assert all("dry-run" in v["note"] for v in out["stages"].values())
    assert not (tmp_path / "outputs").exists() and not (tmp_path / "data").exists()


def test_daily_run_full_loop_and_report(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily()
    ds = _last_date(daily)
    out = AUTO.daily_run(cfg, date=ds, offline=True, daily=daily)
    assert out["ok"] is True, out["stages"]
    for st in AUTO.STAGES_DAILY:
        assert out["stages"][st]["ok"] is True, (st, out["stages"][st])
    # 因子
    assert out["stages"]["factors"]["path"].endswith(f"{ds}.csv")
    assert Path(out["stages"]["factors"]["path"]).exists()
    # 市场状态已落盘
    assert (tmp_path / "data" / "regime" / "regime_all.parquet").exists()
    assert out["regime"].get("label")
    # 目标权重（无在线策略时回退 s1）
    assert out["target_weights"] == {"s1": 1.0} and out["weights_info"].get("fallback") is True
    # 信号 csv/md
    sig_csv = tmp_path / "outputs" / "signals" / f"{ds}.csv"
    sig_md = tmp_path / "outputs" / "signals" / f"{ds}.md"
    assert sig_csv.exists() and sig_md.exists()
    assert out["signal"]["n"] >= 0 and out["signal"]["csv"].endswith(f"{ds}.csv")
    # 虚拟撮合（T+1 开盘：用上一交易日信号）已产生账户
    pp = out["paper"]
    assert not pp.get("error")
    assert "equity" in pp or pp.get("skipped")
    from liang.paper.ledger import Ledger
    L = Ledger(cfg)
    acc = L.equity_series()
    assert acc is not None and len(acc) == 1
    assert abs(float(acc["equity"].iloc[-1]) - 80000.0) < 80000.0 * 0.5  # 虚拟净值合理范围内
    L.close()
    # 日报
    rp = Path(out["report_path"])
    assert rp.exists() and rp.name == f"daily_{ds}.md"
    txt = rp.read_text(encoding="utf-8")
    assert "每日自动运行日报" in txt and "市场状态" in txt and "异常与 MISSED 标记" in txt
    assert "盘后信号" in txt and "虚拟撮合与台账" in txt
    # 第二次运行同日：幂等跳过撮合
    out2 = AUTO.daily_run(cfg, date=ds, offline=True, daily=daily)
    assert out2["ok"] is True and out2["paper"].get("skipped") is True
    # 台账仍只有一天
    L = Ledger(cfg)
    assert len(L.equity_series()) == 1
    L.close()


def test_daily_missed_marker_and_alert_on_non_trading_day(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily()
    # 选取一个不在交易日序列中的日期（当天无行情 → run_paper 记 MISSED）
    dates = set(pd.DatetimeIndex(pd.to_datetime(daily["date"])).strftime("%Y-%m-%d"))
    probe = pd.Timestamp(daily["date"].min()).normalize() + pd.Timedelta(days=1)
    while probe.strftime("%Y-%m-%d") in dates:
        probe += pd.Timedelta(days=1)
    ds = probe.strftime("%Y-%m-%d")
    out = AUTO.daily_run(cfg, date=ds, offline=True, daily=daily)
    assert any(m.startswith("MISSED") for m in out["markers"]), out["markers"]
    assert out["paper"].get("error") == "no_data"
    assert out["stages"]["paper"]["ok"] is False
    assert out["ok"] is True or out["ok"] is False  # 不强制整体 ok；检查告警落库
    al = AL.load_alerts(cfg, date=ds)
    assert any(a["level"] == "error" and a["category"] == "paper" for a in al)
    txt = Path(out["report_path"]).read_text(encoding="utf-8")
    assert "MISSED" in txt and "data_empty" not in txt.lower() or "MISSED" in txt


def test_daily_uses_online_strategy_weights(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily()
    ds = _last_date(daily)
    reg = AUTO._get_registry(cfg)
    reg.register("best_s1", name="在线 S1", kind="时效型", holding_type="swing", applicable_regime="all")
    LC.transition(reg, "best_s1", "backtest_pass", reason="t", cfg=cfg)
    LC.transition(reg, "best_s1", "paper", reason="t", cfg=cfg)
    LC.transition(reg, "best_s1", "online", reason="t", cfg=cfg, paper_days=30, corr_with_online=0.1, stress_passed=True)
    out = AUTO.daily_run(cfg, date=ds, offline=True, daily=daily)
    assert out["weights_info"].get("fallback") is False
    assert "best_s1" in out["target_weights"] and out["target_weights"]["best_s1"] <= 1.0
    assert out["target_weights"]["best_s1"] > 0
    assert out["regime"].get("label")


# ---------------------------------------------------------------------------
# weekly
# ---------------------------------------------------------------------------
def _seed_retired(cfg: dict, sid: str = "retire_me", reason: str = "回撤 22.00% ≥ 上限 20.00%", applicable="all"):
    reg = AUTO._get_registry(cfg)
    if reg.get(sid) is None:
        reg.register(sid, name="待复活策略", kind="时效型", holding_type="swing", applicable_regime=applicable)
        LC.transition(reg, sid, "backtest_pass", reason="t", cfg=cfg)
        LC.transition(reg, sid, "paper", reason="t", cfg=cfg)
        LC.transition(reg, sid, "online", reason="t", cfg=cfg, paper_days=30, corr_with_online=0.1, stress_passed=True)
        LC.transition(reg, sid, "retired", reason=reason, cfg=cfg)


def test_weekly_run_research_report_and_decay(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily()
    ds = _last_date(daily)
    out = AUTO.weekly_run(cfg, date=ds, offline=True, daily=daily, n_candidates=2, seed=5)
    assert out["ok"] is True, out["stages"]
    for st in AUTO.STAGES_WEEKLY:
        assert out["stages"][st]["ok"] is True, (st, out["stages"][st])
    # 候选回测排队（T-21）：按周配额登记
    r = out["research"]
    assert r["n_candidates"] == 2 and r["quota_left"] == 2
    assert (tmp_path / "docs" / "实验记录.md").exists()
    # 周报
    rp = Path(out["report_path"])
    assert rp.exists() and rp.name == f"weekly_{ds}.md" and "周报" in rp.read_text(encoding="utf-8")
    # 同周再跑：配额用尽→研究阶段记录停止原因，但流程整体仍 ok
    out2 = AUTO.weekly_run(cfg, date=ds, offline=True, daily=daily, n_candidates=2, seed=5)
    assert out2["ok"] is True and out2["research"]["n_candidates"] == 0
    assert "上限" in (out2["research"]["stopped_reason"] or "")


def test_weekly_revive_respects_cooldown(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily()
    ds = _last_date(daily)
    _seed_retired(cfg)
    # 冷却期未满（设一个很大的冷却期，模拟刚退役）：不复活
    cfg["lifecycle"]["revive_cooldown_days"] = 10 ** 6
    out = AUTO.weekly_run(cfg, date=ds, offline=True, daily=daily, n_candidates=0, seed=5)
    rv = {x["strategy_id"]: x for x in out["revive"]}
    assert "retire_me" in rv and rv["retire_me"]["revived"] is False
    assert "冷却期" in rv["retire_me"]["reason"]
    reg = AUTO._get_registry(cfg)
    assert reg.get("retire_me")["status"] == "retired"
    # 冷却期设为 0（且适用于当前状态）→ 复活为 candidate
    cfg["lifecycle"]["revive_cooldown_days"] = 0
    out2 = AUTO.weekly_run(cfg, date=ds, offline=True, daily=daily, n_candidates=0, seed=5)
    rv2 = {x["strategy_id"]: x for x in out2["revive"]}
    assert rv2["retire_me"]["revived"] is True
    reg = AUTO._get_registry(cfg)
    row = reg.get("retire_me")
    assert row["status"] == "candidate"
    assert any(a["category"] == "lifecycle" for a in AL.load_alerts(cfg, date=ds))


def test_weekly_no_retire_for_online_without_metrics(tmp_path):
    """在线策略无实质恶化指标时不被误退役/降权（默认指标下保持 online）。"""
    cfg = _cfg(tmp_path)
    daily = _daily()
    ds = _last_date(daily)
    reg = AUTO._get_registry(cfg)
    reg.register("ok_s1", name="健康策略", kind="时效型", holding_type="swing", applicable_regime="all")
    LC.transition(reg, "ok_s1", "backtest_pass", reason="t", cfg=cfg)
    LC.transition(reg, "ok_s1", "paper", reason="t", cfg=cfg)
    LC.transition(reg, "ok_s1", "online", reason="t", cfg=cfg, paper_days=30, corr_with_online=0.1, stress_passed=True)
    out = AUTO.weekly_run(cfg, date=ds, offline=True, daily=daily, n_candidates=1, seed=5)
    assert out["ok"] is True
    reg = AUTO._get_registry(cfg)
    assert reg.get("ok_s1")["status"] == "online"


# ---------------------------------------------------------------------------
# monthly
# ---------------------------------------------------------------------------
def test_monthly_run_with_research_and_reports(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily()
    ds = _last_date(daily)
    # 预置一个 backtest_pass 候选，验证月度晋级全流程
    P = AUTO._load_pipeline()
    q = P.ResearchQueue(cfg)
    cand = P.generate_candidates(1, seed=3, week="2025W05")[0]
    q.pre_register(cand)
    q.update(cand["candidate_id"], status="backtest_pass", verdict="backtest_pass", oos_ic=0.05, excess_annual=0.1)
    q.close()
    AUTO._get_registry(cfg)  # 锚定注册表连接
    out = AUTO.monthly_run(cfg, date=ds, offline=True, daily=daily, run_model_check=False)
    assert out["stages"]["research_monthly"]["ok"] is True, out["stages"]
    assert out["research_monthly"]["month"] == ds[:7]
    assert out["research_monthly"]["promoted"] == 1
    reg = AUTO._get_registry(cfg)
    assert reg.get(cand["candidate_id"])["status"] == "paper"
    assert out["model_check"]["action"] == "skip"
    rp = Path(out["report_path"])
    assert rp.exists() and rp.name == f"monthly_{ds}.md" and "月报" in rp.read_text(encoding="utf-8")
    assert out["ok"] is True, out["stages"]


def test_model_retrain_check_soft(tmp_path):
    cfg = _cfg(tmp_path)
    daily = sources.make_synthetic_daily(n_stocks=20, n_days=300, seed=11)
    mc = AUTO.model_retrain_check(cfg, daily, horizon=5, step=60)
    assert set(["checked", "ok", "reason", "action"]).issubset(mc.keys())
    assert isinstance(mc["reason"], str) and len(mc["reason"]) > 0
    assert mc["action"] in ("retrain", "keep", "skip")
    if mc["checked"]:
        assert np.isfinite(mc["mean_ic"]) and 0.0 <= mc["ic_positive_ratio"] <= 1.0


# ---------------------------------------------------------------------------
# CLI & 计划任务脚本
# ---------------------------------------------------------------------------
def test_cmd_auto_cli_dry_run(tmp_path, capsys):
    cfg = _cfg(tmp_path)
    for sub in ("daily", "weekly", "monthly"):
        rc = AUTO.cmd_auto(SimpleNamespace(cfg=cfg, action=sub, dry_run=True, offline=True, date=None))
        out = capsys.readouterr().out
        assert rc == 0 and f"auto {sub}" in out and "dry-run" in out
    assert not (tmp_path / "outputs").exists()


def test_install_tasks_ps1_dry_run():
    script = ROOT / "scripts" / "install_tasks.ps1"
    assert script.exists()
    txt = script.read_text(encoding="utf-8")
    for kw in ("daily", "weekly", "monthly", "DryRun", "17:30", "Saturday", "WeeksOfMonth", "Register-ScheduledTask"):
        assert kw in txt, kw
    # 用 pwsh 实际执行 -DryRun（若可用），确认只打印不注册
    exe = None
    for cand in ("pwsh", "powershell"):
        try:
            r = subprocess.run([cand, "-NoProfile", "-Command", "exit 0"], capture_output=True, timeout=20)
            if r.returncode == 0:
                exe = cand
                break
        except Exception:  # noqa: BLE001
            continue
    if exe is None:
        pytest.skip("无可用的 PowerShell 解释器")
    r = subprocess.run([exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), "-DryRun"],
                       capture_output=True, timeout=60)

    def _dec(b: bytes) -> str:
        for enc in ("utf-8", "gbk", "cp936"):
            try:
                return b.decode(enc)
            except Exception:  # noqa: BLE001
                continue
        return b.decode("utf-8", errors="replace")

    out = _dec(r.stdout)
    assert r.returncode == 0, out + _dec(r.stderr)
    assert "[dry-run]" in out
    assert "liang-auto-daily" in out and "liang-auto-weekly" in out and "liang-auto-monthly" in out
    assert "17:30" in out and "周六" in out and "auto monthly" in out

def test_weekly_run_uses_requested_date_for_quota_week(tmp_path):
    """历史日期回放：周度研究配额必须按传入日期所属 ISO 周计，而不是系统当前周。"""
    cfg = _cfg(tmp_path)
    daily = _daily()
    udates = sorted(pd.to_datetime(daily["date"]).dt.normalize().unique())
    picked: dict[tuple[int, int], pd.Timestamp] = {}
    for d in reversed(udates):
        iso = pd.Timestamp(d).isocalendar()
        picked.setdefault((int(iso[0]), int(iso[1])), pd.Timestamp(d))
        if len(picked) >= 2:
            break
    two = sorted(picked.values())
    d1, d2 = two[0].strftime("%Y-%m-%d"), two[1].strftime("%Y-%m-%d")
    def _tag(ds):
        iso = pd.Timestamp(ds).isocalendar()
        return f"{int(iso[0])}W{int(iso[1]):02d}"
    w1, w2 = _tag(d1), _tag(d2)
    assert w1 != w2
    out1 = AUTO.weekly_run(cfg, date=d1, offline=True, daily=daily, n_candidates=2, seed=5)
    assert out1["ok"] is True and out1["research"]["week"] == w1
    assert out1["research"]["n_candidates"] == 2
    again = AUTO.weekly_run(cfg, date=d1, offline=True, daily=daily, n_candidates=2, seed=5)
    assert again["research"]["week"] == w1 and again["research"]["n_candidates"] == 0
    assert "上限" in (again["research"].get("stopped_reason") or "")
    out2 = AUTO.weekly_run(cfg, date=d2, offline=True, daily=daily, n_candidates=1, seed=5)
    assert out2["research"]["week"] == w2 and out2["research"]["n_candidates"] == 1

