"""真实数据验收脚本测试（T-1283）。全离线、tmp_path 快速。"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import liang.data.sources as sources  # noqa: E402
from liang.config import load_config  # noqa: E402
from liang.data import auxdata, pit, store  # noqa: E402

_spec = importlib.util.spec_from_file_location("real_acceptance", ROOT / "scripts" / "real_acceptance.py")
real_acceptance = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(real_acceptance)
ra = real_acceptance


def _cfg(tmp_path, n_stocks=6, n_days=40, seed=9):
    c = load_config()
    c["_root"] = str(tmp_path)
    c["universe"]["ext"]["min_list_days"] = 5
    store.write_daily(sources.make_synthetic_daily(n_stocks=n_stocks, n_days=n_days, seed=seed), c)
    return c


def _real_marked_fixture(tmp_path, n_stocks=6, n_days=40, seed=9):
    """小型“真实标记”夹具：legacy meta.source=akshare + 2 期快照，少量股票/日期。"""
    cfg = _cfg(tmp_path, n_stocks=n_stocks, n_days=n_days, seed=seed)
    daily = store.read_daily(cfg, columns=["date", "code"])
    dates = sorted(pd.to_datetime(daily["date"]).dt.normalize().unique())
    d1, d2 = dates[len(dates) // 3], dates[-1]
    codes = sorted(daily["code"].astype(str).unique())[: max(2, n_stocks - 1)]
    rows = []
    for d in (d1, d2):
        for c in codes:
            rows.append({"date": d, "index_code": "000300", "code": c})
    snap = pd.DataFrame(rows)
    # 直接用旧式 meta（不写逐期来源表），验证兼容回退
    store.write_aux(cfg, "index_constituents", snap)
    store.write_aux(cfg, "index_constituents_meta", pd.DataFrame([
        {"source": "akshare", "updated": "2026-01-01T00:00:00", "n_snapshots": 2},
    ]))
    return cfg


def test_synthetic_snapshots_refused_with_real_data_required(tmp_path, capsys):
    cfg = _cfg(tmp_path)
    auxdata.sync_constituents(cfg, offline=True, force=True)
    assert pit.snapshot_sources(cfg)["synthetic_only"] is True

    report = ra.run_acceptance(tmp_path, dry_run=True, now="2026-01-01_010101")
    assert report["blocked"] is True
    assert report["code"] == "REAL_DATA_REQUIRED"
    assert report["exit_code"] != 0
    assert report["status"] == "blocked"
    assert any("synthetic" in r or "non-real" in r for r in report["reasons"])
    json_text = json.dumps(report, ensure_ascii=False)
    assert "REAL_DATA_REQUIRED" in json_text
    assert Path(report["report_paths"]["json"]).exists()
    md = Path(report["report_paths"]["md"]).read_text(encoding="utf-8")
    assert "REAL_DATA_REQUIRED" in md and "拒绝原因" in md
    # 被拒绝时不执行任何命令
    assert all(c["status"] in ("skipped", "manual") for c in report["commands"])

    # CLI 入口同样输出 REAL_DATA_REQUIRED 且非 0
    rc = ra.main(["--home", str(tmp_path), "--dry-run", "--out-dir", str(tmp_path / "out2")])
    out = capsys.readouterr().out
    assert rc != 0 and "REAL_DATA_REQUIRED" in out


def test_real_marked_fixture_dry_run_outputs_plan_and_report(tmp_path):
    _real_marked_fixture(tmp_path)
    # 受保护文件：脚本不得覆盖 docs/总验收报告.md
    docs = tmp_path / "docs"
    docs.mkdir(exist_ok=True)
    sentinel = "# 总验收报告（人工维护，脚本不得覆盖）\n"
    (docs / "总验收报告.md").write_text(sentinel, encoding="utf-8")

    report = ra.run_acceptance(tmp_path, dry_run=True, min_stocks=3, min_days=5,
                               now="2026-01-01_020202")
    assert report["blocked"] is False and report["exit_code"] == 0
    assert report["status"] == "dry_run" and report["mode"] == "dry_run"
    assert report["synthetic_preview"] is False
    # 结构化字段齐全且可 JSON 序列化
    json.dumps(report, ensure_ascii=False)
    assert report["daily_coverage"]["n_stocks"] == 6
    assert report["daily_coverage"]["n_days"] >= 5
    assert report["provenance"]["constituents"]["has_real_history"] is True
    assert report["provenance"]["constituents"]["meta_fallback"] is True
    pcov = report["pit_snapshot_coverage"]
    assert pcov["n_snapshot_dates"] == 2 and pcov["n_periods"] == 2
    assert pcov["sources"] == {"akshare": 2}
    assert report["provenance"]["checks"]["source_real"] is True

    ids = [c["id"] for c in report["commands"]]
    assert ids[:4] == ["data_pit_audit", "backtest_s1", "backtest_s2", "backtest_lgbm"]
    assert "full_tests" in ids and "docs_backfill" in ids
    lgbm = next(c for c in report["commands"] if c["id"] == "backtest_lgbm")
    assert lgbm["skipped"] is True and lgbm["skip_reason"]
    # dry-run 不真正执行
    assert all(c["status"] in ("planned", "skipped", "manual") for c in report["commands"])
    assert all(c["exit_code"] is None for c in report["commands"])
    assert not (tmp_path / "outputs" / "reports" / "logs").exists()

    jp, mp = Path(report["report_paths"]["json"]), Path(report["report_paths"]["md"])
    assert jp.exists() and mp.exists()
    loaded = json.loads(jp.read_text(encoding="utf-8"))
    assert loaded["daily_coverage"]["n_stocks"] == 6
    md = mp.read_text(encoding="utf-8")
    for word in ("日线覆盖", "PIT 成分快照覆盖", "命令计划与执行结果", "输出边界"):
        assert word in md
    # 未覆盖人工总验收报告
    assert (docs / "总验收报告.md").read_text(encoding="utf-8") == sentinel


def test_threshold_refusal_and_allow_synthetic_preview(tmp_path):
    cfg = _cfg(tmp_path)
    auxdata.sync_constituents(cfg, offline=True, force=True)
    # 阈值过高 → 即使 allow_synthetic 也因规模不足被拒
    rep_hi = ra.run_acceptance(tmp_path, dry_run=True, min_stocks=999, min_days=999,
                               allow_synthetic=True, now="2026-01-01_030303")
    assert rep_hi["blocked"] is True and rep_hi["code"] == "REAL_DATA_REQUIRED"

    rep = ra.run_acceptance(tmp_path, dry_run=True, min_stocks=3, min_days=5,
                            allow_synthetic=True, now="2026-01-01_040404")
    assert rep["blocked"] is False and rep["exit_code"] == 0
    assert rep["synthetic_preview"] is True
    assert any("ALLOW_SYNTHETIC" in w for w in rep["warnings"])
    assert "ALLOW_SYNTHETIC" in Path(rep["report_paths"]["md"]).read_text(encoding="utf-8")


def test_execute_with_mock_runner_order_failure_logs_and_exit_code(tmp_path):
    _real_marked_fixture(tmp_path)
    # 预置已保存预测 → lgbm 不因缺依赖/样本不足被 skipped
    pred = tmp_path / "outputs" / "pred"
    pred.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"date": ["2024-01-02"], "code": ["000001"], "score": [0.1]}).to_parquet(
        pred / "pred_all.parquet", index=False)

    calls = []

    def runner_fail_s2(cmd, **kwargs):
        calls.append({"cmd": list(cmd), "cwd": kwargs.get("cwd"), "env": kwargs.get("env")})
        if "s2" in cmd:
            return subprocess.CompletedProcess(cmd, 1, stdout="[liang] S2 模拟失败", stderr="boom")
        if "s1" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0,
                stdout="[liang] S1 沪深300：期末 80000.00 元，总收益 12.50%，年化 8.00%，超额 2.00%，回撤 5.00%，成交 10 笔",
                stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout='{"ok": true}', stderr="")

    report = ra.run_acceptance(tmp_path, dry_run=False, min_stocks=3, min_days=5,
                               runner=runner_fail_s2, now="2026-01-01_050505")
    assert report["mode"] == "execute"
    assert report["exit_code"] == 1 and report["status"] == "failed"
    assert Path(report["report_paths"]["json"]).exists()
    assert Path(report["report_paths"]["md"]).exists()

    planned_ids = [c["id"] for c in report["commands"]
                   if not c["manual"] and not c["skipped"] and not c["skipped"]]
    expected_ids = [c["id"] for c in report["commands"]
                    if not c["manual"] and not c.get("skipped")]
    assert planned_ids == expected_ids
    assert len(calls) == len(expected_ids)
    # 命令顺序：audit → s1 → s2 → lgbm → full_tests
    assert [c["id"] for c in report["commands"] if c["attempted"]] == expected_ids
    assert expected_ids.index("backtest_s1") < expected_ids.index("backtest_s2") < expected_ids.index("backtest_lgbm")
    # 全部继续执行：失败后仍执行后续核心/建议步骤
    by_id = {c["id"]: c for c in report["commands"]}
    assert by_id["backtest_s2"]["status"] == "failed" and by_id["backtest_s2"]["exit_code"] == 1
    assert by_id["backtest_lgbm"]["status"] == "ok"
    assert by_id["full_tests"]["status"] == "ok"
    # 指标解析（s1），s2 失败不写伪造指标
    assert by_id["backtest_s1"]["metrics"]["parsed"] is True
    assert by_id["backtest_s1"]["metrics"]["total_return_pct"] == 12.5
    assert by_id["backtest_s1"]["metrics"]["trades"] == 10
    assert by_id["backtest_s2"]["metrics"]["parsed"] is False
    # 日志落盘
    for cid in expected_ids:
        lp = tmp_path / "outputs" / "reports" / "logs" / f"{cid}.log"
        assert lp.exists(), cid
        txt = lp.read_text(encoding="utf-8")
        assert "exit_code:" in txt and txt.startswith("$ ")
    assert "boom" in (tmp_path / "outputs" / "reports" / "logs" / "backtest_s2.log").read_text(encoding="utf-8")
    # cwd/env 正确（在 home 下执行，且 LIANG_HOME=home）
    assert all(Path(c["cwd"]).resolve() == tmp_path.resolve() for c in calls)
    assert all(c["env"]["LIANG_HOME"] == str(tmp_path.resolve()) for c in calls)

    # 全成功时退出码 0
    report_ok = ra.run_acceptance(tmp_path, dry_run=False, min_stocks=3, min_days=5,
                                  runner=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr=""),
                                  now="2026-01-01_060606")
    assert report_ok["exit_code"] == 0 and report_ok["status"] == "ok"


def test_parse_metrics_unknown_does_not_fabricate():
    m = ra.parse_metrics("some random output without metrics")
    assert m == {"parsed": False, "source": "unknown"}
    m2 = ra.parse_metrics("[liang] S2：总收益 -3.2%，回撤 7.5%，成交 0 笔")
    assert m2["parsed"] is True and m2["total_return_pct"] == -3.2 and m2["max_drawdown_pct"] == 7.5