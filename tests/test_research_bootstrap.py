"""T-1287 研究到上线端到端演练脚本测试（tmp_path、全离线快速）。"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from liang.config import load_config  # noqa: E402
from liang.data import auxdata, pit, sources, store  # noqa: E402
from liang.strategies import registry as RG  # noqa: E402

import research_bootstrap as RB  # noqa: E402


def _make_home(tmp_path: Path, *, daily: bool = True, synthetic_snapshots: bool = False,
               real_snapshots: bool = False, n_stocks: int = 12, n_days: int = 70,
               seed: int = 5) -> tuple[Path, dict]:
    home = tmp_path / "liang"
    home.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "configs", home / "configs", dirs_exist_ok=True)
    cfg = load_config(root=home)
    cfg["_root"] = str(home)
    if daily:
        store.write_daily(sources.make_synthetic_daily(n_stocks=n_stocks, n_days=n_days, seed=seed), cfg)
    if synthetic_snapshots:
        auxdata.sync_constituents(cfg, offline=True, force=True)
    if real_snapshots:
        dates = store.trade_dates(cfg)
        codes = sorted(store.list_codes(cfg))
        rows = []
        for d in (dates[5], dates[-1]):
            for c in codes[: max(2, len(codes) - 1)]:
                rows.append({"date": d, "index_code": "000300", "code": c})
        pit.write_snapshots(cfg, pd.DataFrame(rows), mode="replace", source="manual")
    return home, cfg


def _stub_weekly(order: list, **overrides):
    def fn(cfg, **kwargs):
        order.append("weekly")
        fn.kwargs = kwargs
        out = {
            "week": "2026W03", "requested": kwargs.get("n_candidates"), "quota_left": 3,
            "n_candidates": 2, "stopped_reason": None, "log_path": "",
            "results": pd.DataFrame([
                {"candidate_id": "cand_2026W03_01", "expr": "+0.5*rev_20", "signal_mode": "rebalance",
                 "verdict": "backtest_pass", "status": "backtest_pass", "reason": "样本外通过"},
                {"candidate_id": "cand_2026W03_02", "expr": "-0.5*vol_20", "signal_mode": "rebalance",
                 "verdict": "rejected", "status": "rejected", "reason": "样本外 IC 不足"},
            ]),
        }
        out.update(overrides)
        return out
    return fn


def _stub_monthly(order: list, **overrides):
    def fn(cfg, **kwargs):
        order.append("monthly")
        fn.kwargs = kwargs
        out = {
            "month": "2026-01", "quota_before": 2, "promoted": 1, "pending": 0, "spec_written": 1,
            "rows": pd.DataFrame([{"candidate_id": "cand_2026W03_01", "promoted": "是",
                                   "reason": "晋级 paper 虚拟观察", "spec_written": True, "spec_note": ""}]),
            "paper_promoted": 1,
            "paper_rows": pd.DataFrame([{"strategy_id": "paper_old", "action": "promoted", "promoted": True,
                                         "paper_days": 25, "corr": 0.0, "stress_passed": True, "reasons": "",
                                         "corr_note": "无在线策略，冷启动按相关性 0.0 通过"}]),
        }
        out.update(overrides)
        return out
    return fn


def _stage_names(rep: dict) -> list[str]:
    return [s["stage"] for s in rep["stages"]]


def test_synthetic_only_execute_rejected_real_data_required(tmp_path):
    home, cfg = _make_home(tmp_path, synthetic_snapshots=True)
    rep = RB.run_bootstrap(home=home, execute=True, timestamp="20260101_010101")
    assert rep["mode"] == "execute" and rep["ok"] is False and rep["exit_code"] == 2
    assert rep["real_data_required"] is True and rep["code"] == "REAL_DATA_REQUIRED"
    assert _stage_names(rep) == RB.STAGE_NAMES and len(rep["stages"]) == 5
    by = {s["stage"]: s for s in rep["stages"]}
    assert by["data_pit_check"]["status"] == "blocked" and by["data_pit_check"]["ok"] is False
    assert by["research_weekly"]["status"] == "skipped"
    assert by["monthly_review"]["status"] == "skipped"
    assert by["close_loop_check"]["status"] == "skipped"
    assert by["report_output"]["status"] == "ok"
    codes = [w["code"] for w in rep["warnings"]]
    assert "REAL_DATA_REQUIRED" in codes
    # execute 被拒时不写 queue/registry，但证据报告要落盘
    assert not (home / "data" / "research").exists() and not (home / "data" / "strategies").exists()
    jp = home / "outputs" / "reports" / "research_bootstrap_20260101_010101.json"
    mp = home / "outputs" / "reports" / "research_bootstrap_20260101_010101.md"
    assert jp.exists() and mp.exists()
    data = json.loads(jp.read_text(encoding="utf-8"))
    for name in RB.STAGE_NAMES:
        assert name in data and isinstance(data[name], dict)
    assert data["real_data_required"] is True and data["code"] == "REAL_DATA_REQUIRED"
    assert "REAL_DATA_REQUIRED" in jp.read_text(encoding="utf-8")
    assert "REAL_DATA_REQUIRED" in mp.read_text(encoding="utf-8")


def test_dry_run_plan_and_synthetic_preview_no_production_writes(tmp_path):
    home, cfg = _make_home(tmp_path, synthetic_snapshots=True)
    rep = RB.run_bootstrap(home=home, dry_run=True)
    assert rep["mode"] == "dry_run" and rep["ok"] is True and rep["exit_code"] == 0
    assert rep["synthetic_preview"] is True and rep["real_data_required"] is False
    assert _stage_names(rep) == RB.STAGE_NAMES and len(rep["stages"]) == 5
    by = {s["stage"]: s for s in rep["stages"]}
    assert by["data_pit_check"]["status"] == "ok"
    assert by["research_weekly"]["status"] == "planned"
    assert by["monthly_review"]["status"] == "planned"
    assert by["close_loop_check"]["status"] == "ok"
    assert by["report_output"]["status"] == "skipped"
    assert "SYNTHETIC_PREVIEW" in [w["code"] for w in rep["warnings"]]
    assert rep["weekly"].get("planned") == "run_weekly" or rep["research_weekly"]["details"].get("planned") == "run_weekly"
    assert rep["monthly"].get("planned") == "run_monthly" or rep["monthly_review"]["details"].get("planned") == "run_monthly"
    # dry-run 默认不写任何生产文件/报告
    assert not (home / "outputs").exists()
    assert not (home / "data" / "research").exists() and not (home / "data" / "strategies").exists()
    assert not (home / "data" / "paper").exists()
    # 可选：dry-run 显式写到 out-dir
    out_dir = tmp_path / "reports_out"
    rep2 = RB.run_bootstrap(home=home, dry_run=True, write_report=True, out_dir=out_dir, timestamp="20260102_020202")
    jp = out_dir / "research_bootstrap_20260102_020202.json"
    mp = out_dir / "research_bootstrap_20260102_020202.md"
    assert jp.exists() and mp.exists() and rep2["report_paths"]["json"] == str(jp)
    assert rep2["report_output"]["status"] == "ok"
    assert not (home / "outputs").exists()
    assert not (home / "data" / "research").exists() and not (home / "data" / "strategies").exists()


def test_execute_mock_order_promotions_and_report(tmp_path):
    home, cfg = _make_home(tmp_path, real_snapshots=True)
    order: list[str] = []
    wk = _stub_weekly(order)
    mo = _stub_monthly(order)
    rep = RB.run_bootstrap(home=home, execute=True, seed=7, max_candidates=2, now="2026-01-15",
                           weekly_fn=wk, monthly_fn=mo, timestamp="20260115_000000")
    assert order == ["weekly", "monthly"]
    assert wk.kwargs["offline"] is True and wk.kwargs["n_candidates"] == 2 and wk.kwargs["seed"] == 7
    assert mo.kwargs["offline"] is True and mo.kwargs["now"] == "2026-01-15"
    assert rep["ok"] is True and rep["exit_code"] == 0, rep
    assert _stage_names(rep) == RB.STAGE_NAMES
    by = {s["stage"]: s for s in rep["stages"]}
    assert by["data_pit_check"]["status"] == "ok" and by["research_weekly"]["status"] == "ok"
    assert by["monthly_review"]["status"] == "ok" and by["close_loop_check"]["status"] == "ok"
    assert by["report_output"]["status"] == "ok"
    # promoted / paper_promoted 写入报告
    assert rep["monthly"]["promoted"] == 1 and rep["monthly"]["paper_promoted"] == 1
    assert rep["monthly"]["spec_written"] == 1
    assert rep["monthly"]["rows"][0]["candidate_id"] == "cand_2026W03_01"
    assert rep["monthly"]["paper_rows"][0]["strategy_id"] == "paper_old"
    assert len(rep["candidates"]) == 2 and rep["candidates"][0]["status"] == "backtest_pass"
    # 收盘闭环绕回：无 online → 仍 fallback S1，且明确告警
    cl = rep["online"]
    assert cl["online_n"] == 0 and cl["fallback_s1"] is True and cl["routing_ok"] is False
    codes = [w["code"] for w in rep["warnings"]]
    assert "STILL_FALLBACK_S1" in codes
    # 报告 JSON/MD
    jp = home / "outputs" / "reports" / "research_bootstrap_20260115_000000.json"
    mp = home / "outputs" / "reports" / "research_bootstrap_20260115_000000.md"
    assert jp.exists() and mp.exists()
    data = json.loads(jp.read_text(encoding="utf-8"))
    for name in RB.STAGE_NAMES:
        assert name in data
    assert data["monthly"]["promoted"] == 1 and data["monthly"]["paper_promoted"] == 1
    md = mp.read_text(encoding="utf-8")
    for kw in ("research_weekly", "monthly_review", "close_loop_check", "report_output", "paper_old",
               "paper→online", "是否仍回退 S1"):
        assert kw in md
    # 不触碰生产台账/信号/撮合目录
    assert not (home / "data" / "paper").exists() and not (home / "outputs" / "signals").exists()
    assert not (home / "outputs" / "ledger").exists()


def test_execute_step_failure_captured_and_nonzero(tmp_path):
    # 1) 周度步骤异常 → 捕获、月度跳过、最终 exit_code=1，仍输出证据报告
    home1, _ = _make_home(tmp_path / "a", daily=False)
    order: list[str] = []
    mo = _stub_monthly(order)

    def _boom_weekly(cfg, **kwargs):
        order.append("weekly")
        raise RuntimeError("weekly boom")

    rep = RB.run_bootstrap(home=home1, execute=True, allow_synthetic=True,
                           weekly_fn=_boom_weekly, monthly_fn=mo, timestamp="t_fail1")
    assert order == ["weekly"]  # 周度失败后不再调用月度
    assert rep["ok"] is False and rep["exit_code"] == 1
    by = {s["stage"]: s for s in rep["stages"]}
    assert by["research_weekly"]["status"] == "failed"
    assert by["monthly_review"]["status"] == "skipped"
    assert by["close_loop_check"]["status"] == "skipped"
    assert "WEEKLY_FAILED" in [w["code"] for w in rep["warnings"]]
    assert any("weekly boom" in (w.get("message") or "") for w in rep["warnings"])
    jp = home1 / "outputs" / "reports" / "research_bootstrap_t_fail1.json"
    assert jp.exists() and "weekly boom" in jp.read_text(encoding="utf-8")

    # 2) 月度步骤异常 → 捕获、绕回跳过、exit_code=1
    home2, _ = _make_home(tmp_path / "b", daily=False)
    order2: list[str] = []
    wk = _stub_weekly(order2)

    def _boom_monthly(cfg, **kwargs):
        order2.append("monthly")
        raise RuntimeError("monthly boom")

    rep2 = RB.run_bootstrap(home=home2, execute=True, allow_synthetic=True,
                            weekly_fn=wk, monthly_fn=_boom_monthly, timestamp="t_fail2")
    assert order2 == ["weekly", "monthly"]
    assert rep2["ok"] is False and rep2["exit_code"] == 1
    by2 = {s["stage"]: s for s in rep2["stages"]}
    assert by2["research_weekly"]["status"] == "ok" and by2["monthly_review"]["status"] == "failed"
    assert by2["close_loop_check"]["status"] == "skipped"
    assert "MONTHLY_FAILED" in [w["code"] for w in rep2["warnings"]]


def test_close_loop_check_online_routing_not_fallback(tmp_path):
    home, cfg = _make_home(tmp_path, real_snapshots=True, n_stocks=12, n_days=100, seed=8)
    # 在 home 注册表写入一个 online 策略与可用 spec
    reg = RG.StrategyRegistry(cfg)
    reg.register("online_x", name="online_x", weight=1.0)
    reg.update("online_x", status="online", weight=1.0)
    reg.set_spec("online_x", {"version": 1, "kind": "factor_weight", "names": ["rev_20", "vol_20"],
                              "weights": {"rev_20": 0.5, "vol_20": 0.5}})
    reg.close()
    order: list[str] = []
    wk = _stub_weekly(order, n_candidates=0, results=pd.DataFrame())
    mo = _stub_monthly(order, promoted=0, spec_written=0, rows=pd.DataFrame(),
                       paper_promoted=0, paper_rows=pd.DataFrame())
    rep = RB.run_bootstrap(home=home, execute=True, weekly_fn=wk, monthly_fn=mo, timestamp="t_online")
    assert rep["ok"] is True and rep["exit_code"] == 0, rep
    cl = rep["online"]
    assert cl["online_n"] == 1 and cl["online_ids"] == ["online_x"]
    assert cl["target_weights_fallback"] is False and "online_x" in (cl["target_weights"] or {})
    assert cl["routing_ok"] is True and "online_x" in (cl["routing"].get("used") or [])
    assert cl["fallback_s1"] is False
    codes = [w["code"] for w in rep["warnings"]]
    assert "ONLINE_ROUTED" in codes and "STILL_FALLBACK_S1" not in codes
    # 只读核验：不下单、不改台账
    assert not (home / "data" / "paper").exists() and not (home / "outputs" / "signals").exists()
    md = (home / "outputs" / "reports" / "research_bootstrap_t_online.md").read_text(encoding="utf-8")
    assert "是否仍回退 S1：**False**" in md


def test_cli_main_dry_run_and_real_data_required(tmp_path, capsys):
    home, cfg = _make_home(tmp_path / "dry", synthetic_snapshots=True)
    rc = RB.main(["--home", str(home), "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0 and "research_bootstrap" in out and "mode=dry_run" in out and "dry_run" in out

    home2, _ = _make_home(tmp_path / "exec", synthetic_snapshots=True)
    rc2 = RB.main(["--home", str(home2), "--execute"])
    out2 = capsys.readouterr().out
    assert rc2 == 2 and "REAL_DATA_REQUIRED" in out2 and "exit_code=2" in out2

    # --execute --allow-synthetic 在 synthetic 上可继续（这里无调研参数保护：队列为空 → 0 产出如实记录）
    rc3 = RB.main(["--home", str(home2), "--execute", "--allow-synthetic", "--max-candidates", "0"])
    out3 = capsys.readouterr().out
    assert rc3 in (0, 1) and "mode=execute" in out3 and "REAL_DATA_REQUIRED" not in out3