"""T-1258 研究流水线批量参数曲面探索集成测试（合成小面板、快速）。"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liang.config import load_config  # noqa: E402
from liang.data import sources  # noqa: E402


def _load_pipeline():
    spec = importlib.util.spec_from_file_location("liang_research_pipeline_t1258", ROOT / "research" / "pipeline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = _load_pipeline()
GRID = {"top_k": [4, 6], "rebalance_days": [5, 10]}
NOW = pd.Timestamp("2026-12-24 09:30:00")


def _cfg(tmp: Path, **research) -> dict:
    cfg = load_config()
    cfg["_root"] = str(tmp)
    cfg["backtest"].update({"top_k": 8, "top_k_core": 6, "rebalance_days": 5, "initial_cash": 80000,
                            "max_weight": 0.25})
    cfg["backtest"]["short"]["enabled"] = False
    cfg["research"].update({"max_new_candidates_per_week": 3, "max_promotions_per_month": 2,
                            "daily_time_limit_min": 120, "experiment_log": "docs/实验记录.md"})
    cfg["research"].update(research)
    return cfg


def _daily():
    return sources.make_synthetic_daily(n_stocks=24, n_days=200, seed=8)


def test_end_to_end_scan_enqueues_preregistered_candidates(tmp_path):
    cfg = _cfg(tmp_path)
    out = P.run_parameter_scan(cfg, daily=_daily(), offline=True, param_grid=GRID, top_n=2, now=NOW)
    df = out["scan_results"]
    assert len(df) == 4 and list(out["selected"].index) == [0, 1]
    assert out["week"] == P.week_tag(NOW) and out["dry_run"] is False
    assert out["n_enqueued"] == 2 and len(out["preview"]) == 0
    assert out["quota_left"] == 1  # 3 - 2
    # 未进入 top_n 的组合记录了淘汰原因
    assert out["n_not_selected"] == 2
    reasons = [s["reason"] for s in out["skipped"]]
    assert any("未进入 top_n" in r for r in reasons)

    # 队列记录满足预注册必需字段
    q = P.ResearchQueue(cfg)
    rows = q.list()
    q.close()
    assert len(rows) == 2
    for _, r in rows.iterrows():
        assert str(r["candidate_id"]).startswith(f"scan_{out['week']}_")
        assert r["status"] == "pre_registered"
        for fld in ("hypothesis", "factors", "applicable_regime", "invalidation_rule", "metric_target"):
            assert str(r[fld]).strip() and str(r[fld]) != "nan", (fld, r[fld])
        fp = json.loads(r["filter_params"])
        assert set(fp) == {"top_k", "rebalance_days", "cost_bps"}
        fac = json.loads(r["factors"])
        assert fac["params"]["top_k"] == fp["top_k"] and "scan_metrics" in fac
        assert "oos_ic>=" in r["metric_target"]

    # 实验记录追加
    assert out["log_path"] and Path(out["log_path"]).exists()
    log_txt = Path(out["log_path"]).read_text(encoding="utf-8")
    assert "| 日期 | 候选 |" in log_txt
    for cid in rows["candidate_id"]:
        assert cid in log_txt
    assert "enqueued" in log_txt

    # 扫描报告三件套
    rp = out["report_path"]
    assert set(rp) == {"csv", "md", "json"}
    for k, pth in rp.items():
        assert Path(pth).exists() and Path(pth).name == f"scan_{NOW.strftime('%Y%m%d')}.{k}"
    back = pd.read_csv(rp["csv"])
    assert len(back) == 4 and "excess_annual" in back.columns

    # 不碰在线策略/注册表
    assert not (tmp_path / "data" / "strategies").exists()
    assert not (tmp_path / "data" / "paper").exists()


def test_weekly_quota_limits_enqueue(tmp_path):
    cfg = _cfg(tmp_path, max_new_candidates_per_week=1)
    out = P.run_parameter_scan(cfg, daily=_daily(), offline=True, param_grid=GRID, top_n=3, now=NOW)
    assert out["n_enqueued"] == 1 and out["quota_left"] == 0
    assert any("每周新候选上限" in s["reason"] for s in out["skipped"])
    q = P.ResearchQueue(cfg)
    assert q.count_week(out["week"]) == 1
    q.close()


def test_rerun_is_idempotent_and_dedupes(tmp_path):
    cfg = _cfg(tmp_path, max_new_candidates_per_week=5)
    out1 = P.run_parameter_scan(cfg, daily=_daily(), offline=True, param_grid=GRID, top_n=2, now=NOW)
    assert out1["n_enqueued"] == 2
    q = P.ResearchQueue(cfg)
    n1 = len(q.list())
    q.close()
    log1 = Path(out1["log_path"]).read_text(encoding="utf-8")

    out2 = P.run_parameter_scan(cfg, daily=_daily(), offline=True, param_grid=GRID, top_n=2, now=NOW)
    assert out2["n_enqueued"] == 0
    assert out2["log_path"] is None
    assert any("重复" in s["reason"] for s in out2["skipped"])
    q = P.ResearchQueue(cfg)
    assert len(q.list()) == n1 and q.count_week(out2["week"]) == 2
    q.close()
    assert Path(out1["log_path"]).read_text(encoding="utf-8") == log1  # 重复运行不追加实验记录

    # 显式 list[dict] 网格：用已入队组合的参数签名去重
    sel0 = out1["selected"].iloc[0]
    dup_params = {"top_k": int(sel0["top_k"]), "rebalance_days": int(sel0["rebalance_days"])}
    out3 = P.run_parameter_scan(cfg, daily=_daily(), offline=True,
                                param_grid=[dup_params], top_n=1, now=NOW)
    assert out3["n_enqueued"] == 0
    assert any("重复" in s["reason"] for s in out3["skipped"])


def test_dry_run_makes_no_persistent_writes(tmp_path):
    cfg = _cfg(tmp_path)
    out = P.run_parameter_scan(cfg, daily=_daily(), offline=True, param_grid=GRID, top_n=2,
                               dry_run=True, now=NOW)
    assert out["dry_run"] is True
    assert out["n_enqueued"] == 0 and len(out["preview"]) == 2
    assert out["report_path"] is None and out["log_path"] is None
    assert out["n_preview"] == 2 and out["quota_left"] == 1
    for pv in out["preview"]:
        assert pv["candidate_id"].startswith(f"scan_{out['week']}_")
        assert pv["status"] == "preview"
        assert "excess_annual" in pv["metrics"]
    # 目录/文件全未产生
    assert not (tmp_path / "data").exists()
    assert not (tmp_path / "docs").exists()
    assert not (tmp_path / "outputs").exists()
    # 既有队列存在时 dry_run 也不改动
    out_real = P.run_parameter_scan(cfg, daily=_daily(), offline=True, param_grid=GRID, top_n=1, now=NOW)
    assert out_real["n_enqueued"] == 1
    q = P.ResearchQueue(cfg)
    n_before = len(q.list())
    q.close()
    rp_before = Path(out_real["report_path"]["json"]).read_bytes()
    out_dry2 = P.run_parameter_scan(cfg, daily=_daily(), offline=True, param_grid=GRID, top_n=2,
                                    dry_run=True, now=NOW)
    assert out_dry2["n_enqueued"] == 0 and out_dry2["dry_run"] is True
    # 已存在的参数组合被去重跳过，预览下一个
    assert any("重复" in s["reason"] for s in out_dry2["skipped"])
    assert len(out_dry2["preview"]) == 1
    q = P.ResearchQueue(cfg)
    assert len(q.list()) == n_before
    q.close()
    assert Path(out_real["report_path"]["json"]).read_bytes() == rp_before


def test_time_limit_stops_remaining_enqueues(tmp_path):
    cfg = _cfg(tmp_path, daily_time_limit_min=0.000001)  # 约 0.00006 分钟
    out = P.run_parameter_scan(cfg, daily=_daily(), offline=True, param_grid=GRID, top_n=2, now=NOW)
    assert out["stopped_reason"] and "每日研究时长上限" in out["stopped_reason"]
    assert out["n_enqueued"] == 0
    assert any("每日研究时长上限" in s["reason"] for s in out["skipped"])


def test_scan_propagates_clear_errors(tmp_path):
    cfg = _cfg(tmp_path)
    d = _daily()
    with pytest.raises(ValueError):
        P.run_parameter_scan(cfg, daily=d, offline=True, param_grid={}, top_n=1, now=NOW)
    with pytest.raises(ValueError):
        P.run_parameter_scan(cfg, daily=d, offline=True, param_grid={"top_k": [0]}, top_n=1, now=NOW)
    with pytest.raises(ValueError):
        P.run_parameter_scan(cfg, daily=d, offline=True, param_grid=GRID, top_n=1, max_combos=1, now=NOW)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _cli(*args, env_extra=None, timeout=240):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    env.pop("LIANG_HOME", None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run([sys.executable, "-m", "liang", *args], cwd=str(ROOT), env=env,
                          capture_output=True, text=True, timeout=timeout)


def test_cli_research_scan_dry_run_and_legacy_run(tmp_path):
    # 参数网格文件
    gp = tmp_path / "grid.json"
    gp.write_text(json.dumps({"top_k": [4, 6], "rebalance_days": [5]}), encoding="utf-8")
    gt = tmp_path / "grid_list.json"
    gt.write_text(json.dumps([{"top_k": 4, "rebalance_days": 5}]), encoding="utf-8")

    before_files = {str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts}
    r = _cli("--home", str(ROOT), "research", "scan", "--grid", str(gp), "--dry-run",
             "--top-n", "2", "--max-combos", "10")
    assert r.returncode == 0, r.stderr[-2000:]
    assert "[research scan（dry-run）]" in r.stdout
    assert "dry-run" in r.stdout and "预览" in r.stdout and "跳过" in r.stdout
    assert "最佳组合" in r.stdout
    # dry-run 不写任何报告/实验记录
    assert not list((ROOT / "outputs" / "reports").glob("scan_*.csv")) if (ROOT / "outputs" / "reports").exists() else True
    after_files = {str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts}
    new_files = after_files - before_files
    assert not any(f.startswith(("outputs/reports/scan_", "data/research", "docs/实验记录")) for f in new_files), new_files

    # list[dict] 网格同样可跑；非法网格返回 2
    r2 = _cli("--home", str(ROOT), "research", "scan", "--grid", str(gt), "--dry-run", "--top-n", "1")
    assert r2.returncode == 0, r2.stderr[-2000:]
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    r3 = _cli("--home", str(ROOT), "research", "scan", "--grid", str(bad), "--dry-run")
    assert r3.returncode == 2 and "参数/样本错误" in r3.stderr
    r4 = _cli("--home", str(ROOT), "research", "scan", "--grid", str(tmp_path / "missing.json"), "--dry-run")
    assert r4.returncode == 2 and "读取参数网格失败" in r4.stderr

    # 既有 research run --dry-run 保持可用
    r5 = _cli("--home", str(ROOT), "research", "run", "--weekly", "--dry-run")
    assert r5.returncode == 0, r5.stderr[-2000:]
    assert "[research]" in r5.stdout and "周度挖掘" in r5.stdout

    # 帮助信息包含 scan 与既有 run
    rh = _cli("research", "--help")
    assert rh.returncode == 0 and "scan" in rh.stdout and "run" in rh.stdout
    rh2 = _cli("research", "scan", "--help")
    assert rh2.returncode == 0
    for flag in ("--grid", "--dry-run", "--top-n", "--start", "--end", "--max-combos", "--offline"):
        assert flag in rh2.stdout, flag