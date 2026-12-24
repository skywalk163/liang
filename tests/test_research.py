"""T-21 自动研究流水线（预注册/初筛/回测/评审/预算/实验记录）单元测试。"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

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
from liang.strategies import lifecycle as LC  # noqa: E402
from liang.strategies import registry as RG  # noqa: E402


def _load_pipeline():
    spec = importlib.util.spec_from_file_location("liang_research_pipeline", ROOT / "research" / "pipeline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = _load_pipeline()


def _cfg(tmp: Path, **research) -> dict:
    cfg = load_config()
    cfg["_root"] = str(tmp)
    cfg["backtest"].update({"top_k": 8, "top_k_core": 6, "rebalance_days": 5, "initial_cash": 80000, "max_weight": 0.25})
    cfg["backtest"]["short"]["enabled"] = False
    cfg["research"].update({"max_new_candidates_per_week": 3, "max_promotions_per_month": 2,
                            "daily_time_limit_min": 120, "experiment_log": "docs/实验记录.md"})
    cfg["research"].update(research)
    return cfg


def _daily():
    return sources.make_synthetic_daily(n_stocks=24, n_days=220, seed=8)


def test_pre_register_required_fields(tmp_path):
    cfg = _cfg(tmp_path)
    q = P.ResearchQueue(cfg)
    cid = "cand_test_01"
    with pytest.raises(ValueError) as e:
        q.pre_register({"candidate_id": cid, "hypothesis": "x"})
    assert "预注册缺失" in str(e.value)
    assert q.get(cid) is None
    cand = P.generate_candidates(1, seed=1, week="test")[0]
    cand["candidate_id"] = cid
    rec = q.pre_register(cand)
    assert rec["status"] == "pre_registered" and rec["factors"]
    with pytest.raises(ValueError):
        q.pre_register(cand)  # 重复注册
    with pytest.raises(KeyError):
        q.update("not_exist", status="rejected")  # 未预注册不可更新/回测
    q.close()

def test_generate_candidates_limited_random_combo():
    c1 = P.generate_candidates(5, seed=11, week="2025W03")
    c2 = P.generate_candidates(5, seed=11, week="2025W03")
    assert len(c1) == 5
    assert [c["candidate_id"] for c in c1] == [c["candidate_id"] for c in c2]
    assert [c["factors"]["expr"] for c in c1] == [c["factors"]["expr"] for c in c2]  # 可复现
    for c in c1:
        f = c["factors"]
        assert 2 <= len(f["names"]) <= 3 and len(f["names"]) == len(f["weights"])
        for k in P.REQUIRED_PREREG:
            assert c.get(k)
    # 至少有一半组合不同（不是重复枚举同一个）
    assert len({c["factors"]["expr"] for c in c1}) >= 3
    assert P.generate_candidates(0, seed=1) == []


def test_screen_score_and_review_metrics(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily()
    cand = P.generate_candidates(1, seed=5, week="w")[0]
    sw = P.candidate_score_wide(cand["factors"], daily)
    assert sw.index.is_monotonic_increasing and sw.notna().sum().sum() > 0
    sc = P.screen_score(sw, daily, benchmark=None, horizon=5, rebalance=5)
    for k in ("ins_ic", "oos_ic", "oos_icir", "monotonic", "turnover", "n_periods"):
        assert k in sc
    assert sc["n_periods"] >= 10
    assert np.isfinite(sc["oos_ic"]) and abs(sc["oos_ic"]) <= 1.0
    # 缓存复用
    cache = {}
    sw_a = P.candidate_score_wide(cand["factors"], daily, cache=cache)
    sw_b = P.candidate_score_wide(cand["factors"], daily, cache=cache)
    pd.testing.assert_frame_equal(sw_a, sw_b)
    # 评审：达标
    ok, score, why = P.review_metrics({"oos_ic": 0.05, "oos_icir": 0.6, "excess_annual": 0.08,
                                       "max_drawdown": 0.10, "corr_online": 0.2})
    assert ok is True and why == "通过" and score > 0
    # 不达标：OOS IC 为负
    ok2, _, why2 = P.review_metrics({"oos_ic": -0.02, "oos_icir": 0.1, "excess_annual": 0.05, "max_drawdown": 0.10})
    assert ok2 is False and "OOS IC" in why2
    # 回撤超限
    ok3, _, why3 = P.review_metrics({"oos_ic": 0.05, "oos_icir": 0.6, "excess_annual": 0.08, "max_drawdown": 0.30})
    assert ok3 is False and "回撤" in why3
    # 相关性过高
    ok4, _, why4 = P.review_metrics({"oos_ic": 0.05, "oos_icir": 0.6, "excess_annual": 0.08, "max_drawdown": 0.10,
                                     "corr_online": 0.85})
    assert ok4 is False and "相关性" in why4
    # 超额不足
    ok5, _, why5 = P.review_metrics({"oos_ic": 0.05, "oos_icir": 0.6, "excess_annual": -0.01, "max_drawdown": 0.10})
    assert ok5 is False and "超额" in why5


def test_run_weekly_full_cycle_budget_and_log(tmp_path):
    cfg = _cfg(tmp_path, max_new_candidates_per_week=3)
    daily = _daily()
    out = P.run_weekly(cfg, daily=daily, n_candidates=5, seed=7, now="2025-01-08")
    assert out["week"] == "2025W02" and out["quota_left"] == 3
    assert out["n_candidates"] == 3 and out["stopped_reason"] is None
    df = out["results"]
    assert len(df) == 3
    for _, r in df.iterrows():
        assert r["verdict"] in ("backtest_pass", "rejected")
        assert r["status"] in ("backtest_pass", "rejected")
        assert isinstance(r["reason"], str) and len(r["reason"]) > 0
    # 实验记录自动追加
    logp = tmp_path / "docs" / "实验记录.md"
    assert logp.exists()
    text = logp.read_text(encoding="utf-8")
    assert "样本外IC" in text and all(cid in text for cid in df["candidate_id"])
    assert out["log_path"] == str(logp)
    # 队列状态
    q = P.ResearchQueue(cfg)
    assert q.count_week("2025W02") == 3
    assert len(q.list()) == 3
    q.close()
    # 同周再次运行：配额用尽 → 不生成新候选并记录原因
    out2 = P.run_weekly(cfg, daily=daily, n_candidates=5, seed=7, now="2025-01-09")
    assert out2["n_candidates"] == 0 and "上限" in out2["stopped_reason"]
    # 下一周又有配额
    out3 = P.run_weekly(cfg, daily=daily, n_candidates=2, seed=9, now="2025-01-15")
    assert out3["week"] == "2025W03" and out3["n_candidates"] == 2
    # 预注册不允许绕过：候选 id 已存在会报错（再次生成同周同序号）
    q2 = P.ResearchQueue(cfg)
    with pytest.raises(ValueError):
        cand = P.generate_candidates(1, seed=7, week="2025W02")[0]
        q2.pre_register(cand)
    q2.close()


def test_weekly_time_budget_abort(tmp_path):
    cfg = _cfg(tmp_path, max_new_candidates_per_week=5)
    daily = _daily()
    out = P.run_weekly(cfg, daily=daily, n_candidates=3, seed=3, now="2025-01-08", time_limit_min=-1)
    assert out["n_candidates"] == 0
    assert "时长" in out["stopped_reason"]
    q = P.ResearchQueue(cfg)
    assert len(q.list()) == 0  # 超时即停，未登记任何候选
    q.close()
    assert not (tmp_path / "docs" / "实验记录.md").exists()


def test_monthly_promotion_and_cap(tmp_path):
    cfg = _cfg(tmp_path, max_promotions_per_month=2)
    q = P.ResearchQueue(cfg)
    cands = P.generate_candidates(3, seed=21, week="2025W02")
    for c in cands:
        q.pre_register(c)
        q.update(c["candidate_id"], status="backtest_pass", verdict="backtest_pass", oos_ic=0.05, excess_annual=0.08)
    reg = RG.StrategyRegistry(cfg)
    out = P.run_monthly(cfg, now="2025-02-10", queue=q, registry=reg)
    assert out["month"] == "2025-02" and out["quota_before"] == 2 and out["promoted"] == 2
    rows = out["rows"]
    assert list(rows["promoted"]).count("是") == 2 and list(rows["promoted"]).count("否") == 1
    assert "上限" in rows[rows["promoted"] == "否"].iloc[0]["reason"]
    # 注册表：已晋级者在 paper，失败者仍未登记
    statuses = reg.list()["strategy_id"].tolist()
    assert len(statuses) == 2
    for sid in statuses:
        assert reg.get(sid)["status"] == "paper"
        ev = reg.events(sid)
        assert list(ev["to_status"]) == ["candidate", "backtest_pass", "paper"]
    assert q.list().set_index("candidate_id").loc[cands[0]["candidate_id"], "promoted_at"] is not None
    # 同月再跑：配额已用完
    out2 = P.run_monthly(cfg, now="2025-02-20", queue=q, registry=reg)
    assert out2["quota_before"] == 0 and out2["promoted"] == 0
    # 下月配额恢复 → 剩余 1 个晋级
    out3 = P.run_monthly(cfg, now="2025-03-05", queue=q, registry=reg)
    assert out3["promoted"] == 1 and out3["pending"] == 1
    q.close()
    reg.close()


def test_experiment_log_appends(tmp_path):
    cfg = _cfg(tmp_path)
    p1 = P.append_experiment_log(cfg, [{"candidate_id": "c1", "hypothesis": "h1", "factors": "f1", "verdict": "rejected",
                                        "ins_ic": 0.01, "oos_ic": 0.02, "excess_annual": 0.03, "max_drawdown": 0.1}])
    p2 = P.append_experiment_log(cfg, [{"candidate_id": "c2", "hypothesis": "h2", "factors": "f2", "verdict": "backtest_pass",
                                        "promoted": "是"}])
    assert p1 == p2 and p1.exists()
    lines = [ln for ln in p1.read_text(encoding="utf-8").splitlines() if ln.startswith("| ") and ("| c1 " in ln or "| c2 " in ln)]
    assert len(lines) == 2 and "c1" in lines[0] and "c2" in lines[1]
    assert P.append_experiment_log(cfg, []) is None


def test_cmd_research_cli_dry_run(tmp_path, capsys):
    cfg = _cfg(tmp_path)
    mod = P
    rc = mod.cmd_research(SimpleNamespace(cfg=cfg, weekly=True, monthly=False, dry_run=True, offline=True, date=None))
    out = capsys.readouterr().out
    assert rc == 0 and "周度挖掘" in out
    # CLI 周度 dry-run 不得创建研究队列/目录或实验记录
    assert not (tmp_path / "data" / "research").exists()
    assert not (tmp_path / "docs" / "实验记录.md").exists()
    rc2 = mod.cmd_research(SimpleNamespace(cfg=cfg, weekly=False, monthly=True, dry_run=True, offline=True, date=None))
    out2 = capsys.readouterr().out
    assert rc2 == 0 and "月度评审" in out2