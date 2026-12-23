"""T-1222 研究流水线阈值候选与留痕测试。"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liang.config import load_config  # noqa: E402
from liang.data import sources  # noqa: E402


def _load_pipeline():
    spec = importlib.util.spec_from_file_location("liang_research_pipeline_t1222", ROOT / "research" / "pipeline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = _load_pipeline()


def _cfg(tmp: Path, **research) -> dict:
    cfg = load_config()
    cfg["_root"] = str(tmp)
    cfg["backtest"].update({"top_k": 6, "top_k_core": 5, "rebalance_days": 5,
                            "initial_cash": 80000, "max_weight": 0.25})
    cfg["backtest"]["short"]["enabled"] = False
    cfg["research"].update({"max_new_candidates_per_week": 3, "max_promotions_per_month": 2,
                            "daily_time_limit_min": 120, "experiment_log": "docs/实验记录.md"})
    cfg["research"].update(research)
    return cfg


def test_generate_candidates_threshold_fields_and_preregister(tmp_path):
    # 默认关闭：保持旧行为为主
    old = P.generate_candidates(4, seed=11, week="2025W03")
    assert len(old) == 4
    assert all(c.get("signal_mode") == "rebalance" for c in old)
    assert all(c.get("filter_params") == {} for c in old)

    # 显式开启：生成阈值触发候选，字段齐全且可 JSON 序列化
    cfg = _cfg(tmp_path, enable_threshold_candidates=True, threshold_prob=1.0)
    cands = P.generate_candidates(5, seed=11, week="2025W03", cfg=cfg)
    assert len(cands) == 5
    for c in cands:
        assert c["signal_mode"] == "threshold_event"
        fp = c["filter_params"]
        for k in ("enter", "exit", "persistence_days", "cooldown_days", "max_new_per_day"):
            assert k in fp
        assert fp["exit"] <= fp["enter"]
        assert 1 <= fp["persistence_days"] <= 2
        assert 0 <= fp["cooldown_days"] <= 3
        assert 2 <= fp["max_new_per_day"] <= 5
        for k in P.REQUIRED_PREREG:
            assert c.get(k)
        assert "阈值" in c["hypothesis"] or "enter" in c["hypothesis"]
        json.dumps(c, ensure_ascii=False)

    # 参数方式开启 + 混合比例
    mixed = P.generate_candidates(20, seed=4, week="2025W04", enable_threshold=True, threshold_prob=0.5)
    modes = {c["signal_mode"] for c in mixed}
    assert modes == {"rebalance", "threshold_event"}

    # pre_register 成功并在队列中保留 signal_mode / filter_params
    q = P.ResearchQueue(cfg)
    try:
        cand = cands[0]
        rec = q.pre_register(cand)
        assert rec["status"] == "pre_registered"
        assert rec["signal_mode"] == "threshold_event"
        assert json.loads(rec["filter_params"]) == cand["filter_params"]
        got = q.get(cand["candidate_id"])
        assert got["signal_mode"] == "threshold_event"
        df = q.list()
        assert "signal_mode" in df.columns and "filter_params" in df.columns
        assert df.iloc[0]["signal_mode"] == "threshold_event"
    finally:
        q.close()


def test_backtest_cfg_injection_for_threshold_candidate():
    cfg = _cfg(Path("."))
    cand = {
        "signal_mode": "threshold_event",
        "filter_params": {"enter": 0.6, "exit": 0.1, "persistence_days": 2,
                          "cooldown_days": 1, "max_new_per_day": 3},
    }
    run_cfg = P._backtest_cfg_for_candidate(cfg, cand)
    se = run_cfg["signal_engine"]
    assert se["mode"] == "threshold_event"
    assert se["filter"] == {"enter": 0.6, "exit": 0.1, "persistence_days": 2, "cooldown_days": 1}
    assert se["max_new_per_day"] == 3
    # 原 cfg 不被污染
    assert "signal_engine" not in cfg
    # rebalance 候选原样返回
    rb = {"signal_mode": "rebalance", "filter_params": {}}
    assert P._backtest_cfg_for_candidate(cfg, rb) is cfg


def test_weekly_threshold_candidate_eval_and_log(tmp_path):
    cfg = _cfg(tmp_path, max_new_candidates_per_week=2,
               enable_threshold_candidates=True, threshold_prob=1.0)
    daily = sources.make_synthetic_daily(n_stocks=24, n_days=130, seed=8)
    out = P.run_weekly(cfg, daily=daily, n_candidates=2, seed=7, now="2025-01-08",
                       thresholds={"min_oos_ic": -1.0, "min_icir": -10.0})
    assert out["week"] == "2025W02" and out["n_candidates"] == 2
    df = out["results"]
    assert len(df) == 2
    for _, r in df.iterrows():
        assert r["signal_mode"] == "threshold_event"
        fp = r["filter_params"]
        assert isinstance(fp, dict) and "enter" in fp and "exit" in fp
        assert r["verdict"] in ("backtest_pass", "rejected")
        assert isinstance(r["reason"], str) and len(r["reason"]) > 0
        assert not str(r["reason"]).startswith("回测失败"), r["reason"]  # 阈值回测路径实际跑通
    # 实验记录保留 signal_mode / filter_params
    logp = tmp_path / "docs" / "实验记录.md"
    assert logp.exists()
    text = logp.read_text(encoding="utf-8")
    assert "signal_mode=threshold_event" in text
    assert "filter_params=" in text and "enter" in text
    # 队列保留滤波参数
    q = P.ResearchQueue(cfg)
    try:
        rows = q.list()
        assert len(rows) == 2
        assert (rows["signal_mode"] == "threshold_event").all()
        for v in rows["filter_params"]:
            fp = json.loads(v)
            assert "enter" in fp and "exit" in fp and "persistence_days" in fp
    finally:
        q.close()
