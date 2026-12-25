"""T-1286 paper → online 自动晋级与观察期核验 单元测试（tmp_path、全离线快速）。"""
from __future__ import annotations

import importlib.util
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
from liang.strategies import lifecycle as LC  # noqa: E402
from liang.strategies import registry as RG  # noqa: E402
from liang.strategies import scoring as SC  # noqa: E402


def _load_pipeline():
    spec = importlib.util.spec_from_file_location("liang_research_pipeline", ROOT / "research" / "pipeline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = _load_pipeline()

SPEC_A = {"version": 1, "kind": "factor_weight", "names": ["rev_20", "vol_20"],
          "weights": {"rev_20": 0.6, "vol_20": 0.4}}
SPEC_B = {"version": 1, "kind": "factor_weight", "names": ["mom_60", "turnover_mean_20"],
          "weights": {"mom_60": 0.5, "turnover_mean_20": 0.5}}


def _stress_pass(cfg, daily, score_fn):
    return {"all_passed": True, "n_covered": 1, "n_windows": 1, "max_mdd": 0.05, "mdd_limit": 0.25}


def _cfg(tmp: Path, **lifecycle) -> dict:
    cfg = load_config()
    cfg["_root"] = str(tmp)
    cfg["backtest"].update({"top_k": 6, "top_k_core": 4, "rebalance_days": 5, "initial_cash": 80000,
                            "max_weight": 0.30})
    cfg["backtest"].setdefault("short", {})["enabled"] = False
    cfg["research"].update({"max_new_candidates_per_week": 3, "max_promotions_per_month": 2,
                            "daily_time_limit_min": 120, "experiment_log": "docs/实验记录.md"})
    lc = dict(cfg.get("lifecycle", {}) or {})
    lc.update(lifecycle)
    cfg["lifecycle"] = lc
    return cfg


def _daily(n_stocks: int = 16, n_days: int = 120, seed: int = 9) -> pd.DataFrame:
    return sources.make_synthetic_daily(n_stocks=n_stocks, n_days=n_days, seed=seed)


def _dates(daily: pd.DataFrame) -> list[pd.Timestamp]:
    return [pd.Timestamp(x) for x in sorted(pd.to_datetime(daily["date"]).dt.normalize().unique())]


def _make_paper(cfg: dict, reg: RG.StrategyRegistry, sid: str, entry_date, spec=SPEC_A) -> None:
    """登记并推进到 paper，并把最近一次进入 paper 的事件时间改到 entry_date（模拟历史观察期）。"""
    reg.register(sid, name=sid, status="candidate", weight=0.0)
    LC.transition(reg, sid, "backtest_pass", reason="回测通过", cfg=cfg)
    LC.transition(reg, sid, "paper", reason="进入虚拟观察", cfg=cfg)
    if spec is not None:
        reg.set_spec(sid, spec)
    ts = pd.Timestamp(entry_date).strftime("%Y-%m-%dT15:00:00")
    reg.con.execute("UPDATE strategy_events SET ts = ? WHERE strategy_id = ? AND to_status = 'paper'", [ts, sid])


def _make_online(cfg: dict, reg: RG.StrategyRegistry, sid: str, spec=SPEC_A, weight: float = 1.0) -> None:
    reg.register(sid, name=sid, status="candidate", weight=0.0)
    LC.transition(reg, sid, "backtest_pass", reason="t", cfg=cfg)
    LC.transition(reg, sid, "paper", reason="t", cfg=cfg)
    LC.transition(reg, sid, "online", reason="t", cfg=cfg, paper_days=30, corr_with_online=0.1, stress_passed=True)
    if spec is not None:
        reg.set_spec(sid, spec)
    if weight != 1.0:
        reg.update(sid, weight=weight)


def test_insufficient_observe_days_not_promoted(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily()
    dates = _dates(daily)
    reg = RG.StrategyRegistry(cfg)
    _make_paper(cfg, reg, "just_paper", dates[-5], SPEC_A)
    _make_paper(cfg, reg, "today_paper", dates[-1], SPEC_A)
    # 无进入 paper 事件：手工置状态为 paper（缺事件 → 无法计算观察期，不得按自然日硬充）
    reg.register("no_event", name="no_event")
    reg.update("no_event", status="paper", weight=0.0)

    out = LC.evaluate_paper_promotions(cfg, reg, daily=daily, now=dates[-1], stress_fn=_stress_pass)
    by = out.set_index("strategy_id")
    assert set(out["strategy_id"]) == {"just_paper", "today_paper", "no_event"}
    assert by.loc["just_paper", "paper_days"] == 5 and by.loc["just_paper", "action"] == "hold"
    assert by.loc["just_paper", "promoted"] == False  # noqa: E712
    assert by.loc["just_paper", "stress_passed"] == True  # noqa: E712
    assert by.loc["just_paper", "corr"] == pytest.approx(0.0)
    assert "观察" in by.loc["just_paper", "reasons"]
    assert by.loc["today_paper", "paper_days"] == 1 and by.loc["today_paper", "action"] == "hold"
    assert "观察" in by.loc["today_paper", "reasons"]
    assert pd.isna(by.loc["no_event", "paper_days"]) or by.loc["no_event", "paper_days"] != by.loc["no_event", "paper_days"]
    assert "缺少进入 paper" in by.loc["no_event", "reasons"]
    for sid in ("just_paper", "today_paper", "no_event"):
        assert reg.get(sid)["status"] == "paper"
        assert LC.online_ids(reg) == []


def test_sufficient_days_cold_start_promotes_with_event_and_weight(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily()
    dates = _dates(daily)
    reg = RG.StrategyRegistry(cfg)
    _make_paper(cfg, reg, "cand_ok", dates[-25], SPEC_A)
    out = LC.evaluate_paper_promotions(cfg, reg, daily=daily, now=dates[-1], stress_fn=_stress_pass)
    row = out.set_index("strategy_id").loc["cand_ok"]
    assert row["paper_days"] == 25 and row["action"] == "promoted" and row["promoted"] == True  # noqa: E712
    assert row["stress_passed"] == True  # noqa: E712
    assert row["corr"] == pytest.approx(0.0)
    assert "无在线策略" in row["corr_note"] and "冷启动" in row["corr_note"]
    assert row["reasons"] == ""
    assert row["weight_after"] > 0
    r = reg.get("cand_ok")
    assert r["status"] == "online" and r["weight"] == pytest.approx(1.0)
    ev = reg.events("cand_ok")
    last = ev.iloc[-1]
    assert last["from_status"] == "paper" and last["to_status"] == "online" and last["actor"] == "auto"
    assert "自动晋级" in str(last["reason"]) and "无在线策略" in row["corr_note"]
    assert LC.online_ids(reg) == ["cand_ok"]
    reg.close()


def test_default_stress_test_with_injected_window(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily(n_stocks=16, n_days=120, seed=21)
    dates = _dates(daily)
    cfg["lifecycle"].update({
        "stress_windows": [{"name": "合成窗口", "start": str(dates[20].date()), "end": str(dates[45].date())}],
        "stress_mdd_limit": 0.99,
        "stress_min_days": 10,
    })
    reg = RG.StrategyRegistry(cfg)
    _make_paper(cfg, reg, "cand_stress", dates[-25], SPEC_A)
    out = LC.evaluate_paper_promotions(cfg, reg, daily=daily, now=dates[-1])
    row = out.set_index("strategy_id").loc["cand_stress"]
    assert row["stress_passed"] == True  # noqa: E712
    assert row["stress_detail"]["n_windows"] == 1 and row["stress_detail"]["n_covered"] == 1
    assert row["action"] == "promoted"
    assert reg.get("cand_stress")["status"] == "online"
    reg.close()


def test_stress_not_covered_or_failed_or_error_blocks(tmp_path):
    daily = _daily()
    dates = _dates(daily)

    # 1) 压力区间完全未覆盖：不得伪造通过
    cfg1 = _cfg(tmp_path / "a")
    cfg1["lifecycle"]["stress_windows"] = [{"name": "未来区间", "start": "2030-01-01", "end": "2030-03-01"}]
    reg1 = RG.StrategyRegistry(cfg1)
    _make_paper(cfg1, reg1, "s1", dates[-25], SPEC_A)
    out1 = LC.evaluate_paper_promotions(cfg1, reg1, daily=daily, now=dates[-1])
    row1 = out1.set_index("strategy_id").loc["s1"]
    assert row1["stress_passed"] == False and row1["action"] == "hold"  # noqa: E712
    assert "压力" in row1["reasons"] and "未覆盖" in row1["stress_note"]
    assert reg1.get("s1")["status"] == "paper"
    reg1.close()

    # 2) 注入压力失败
    cfg2 = _cfg(tmp_path / "b")
    reg2 = RG.StrategyRegistry(cfg2)
    _make_paper(cfg2, reg2, "s2", dates[-25], SPEC_A)
    out2 = LC.evaluate_paper_promotions(
        cfg2, reg2, daily=daily, now=dates[-1],
        stress_fn=lambda c, d, f: {"all_passed": False, "n_covered": 2, "n_windows": 2, "max_mdd": 0.4})
    row2 = out2.set_index("strategy_id").loc["s2"]
    assert row2["stress_passed"] == False and row2["action"] == "hold"  # noqa: E712
    assert "压力" in row2["reasons"]
    assert reg2.get("s2")["status"] == "paper"
    reg2.close()

    # 3) 注入压力抛异常 → 视为未通过，不崩溃
    cfg3 = _cfg(tmp_path / "c")
    reg3 = RG.StrategyRegistry(cfg3)
    _make_paper(cfg3, reg3, "s3", dates[-25], SPEC_A)

    def _boom(c, d, f):
        raise RuntimeError("stress boom")

    out3 = LC.evaluate_paper_promotions(cfg3, reg3, daily=daily, now=dates[-1], stress_fn=_boom)
    row3 = out3.set_index("strategy_id").loc["s3"]
    assert row3["stress_passed"] is None and row3["action"] == "hold"
    assert "压力" in row3["reasons"]
    assert reg3.get("s3")["status"] == "paper"
    reg3.close()


def test_corr_high_blocks_and_insufficient_data_blocks(tmp_path):
    daily = _daily()
    dates = _dates(daily)
    # 候选与在线策略同 spec → 相关性 1.0 ≥ 0.7 → 不晋级
    cfg = _cfg(tmp_path / "a")
    reg = RG.StrategyRegistry(cfg)
    _make_online(cfg, reg, "on_a", SPEC_A)
    _make_paper(cfg, reg, "cand_same", dates[-25], SPEC_A)
    out = LC.evaluate_paper_promotions(cfg, reg, daily=daily, now=dates[-1], stress_fn=_stress_pass)
    row = out.set_index("strategy_id").loc["cand_same"]
    assert row["corr"] == pytest.approx(1.0, abs=1e-6)
    assert row["action"] == "hold" and row["promoted"] == False  # noqa: E712
    assert "相关性" in row["reasons"]
    assert reg.get("cand_same")["status"] == "paper"
    reg.close()

    # 相关性数据不足（要求 1000 个共同有效交易日）→ 未通过并说明
    cfg2 = _cfg(tmp_path / "b", promotion_min_corr_days=1000)
    reg2 = RG.StrategyRegistry(cfg2)
    _make_online(cfg2, reg2, "on_b", SPEC_A)
    _make_paper(cfg2, reg2, "cand_low", dates[-25], SPEC_B)
    out2 = LC.evaluate_paper_promotions(cfg2, reg2, daily=daily, now=dates[-1], stress_fn=_stress_pass)
    row2 = out2.set_index("strategy_id").loc["cand_low"]
    assert pd.isna(row2["corr"]) and row2["action"] == "hold"
    assert "相关性" in row2["reasons"] and "无法计算" in row2["corr_note"]
    assert reg2.get("cand_low")["status"] == "paper"
    reg2.close()


def test_online_cap_blocks(tmp_path):
    daily = _daily()
    dates = _dates(daily)
    cfg = _cfg(tmp_path, max_online_strategies=1, max_corr_with_online=1.1)
    reg = RG.StrategyRegistry(cfg)
    _make_online(cfg, reg, "on_cap", SPEC_A)
    _make_paper(cfg, reg, "cand_cap", dates[-25], SPEC_A)
    out = LC.evaluate_paper_promotions(cfg, reg, daily=daily, now=dates[-1], stress_fn=_stress_pass)
    row = out.set_index("strategy_id").loc["cand_cap"]
    assert row["action"] == "hold" and "上限" in row["reasons"]
    assert reg.get("cand_cap")["status"] == "paper"
    reg.close()


def test_missing_or_degraded_spec_not_promoted(tmp_path):
    daily = _daily()
    dates = _dates(daily)
    cfg = _cfg(tmp_path)
    reg = RG.StrategyRegistry(cfg)
    _make_paper(cfg, reg, "no_spec", dates[-25], spec=None)
    _make_paper(cfg, reg, "scan_spec", dates[-25],
                spec={"version": 1, "kind": "unknown", "source": "scan", "reason": "参数扫描候选"})
    _make_paper(cfg, reg, "bad_factor", dates[-25],
                spec={"version": 1, "kind": "factor_weight", "names": ["nope"], "weights": {"nope": 1.0}})
    out = LC.evaluate_paper_promotions(cfg, reg, daily=daily, now=dates[-1], stress_fn=_stress_pass)
    by = out.set_index("strategy_id")
    assert list(by["action"]) == ["hold", "hold", "hold"]
    assert list(by["promoted"]) == [False, False, False]
    assert "缺少策略 spec" in by.loc["no_spec", "reasons"]
    assert "不可用" in by.loc["scan_spec", "reasons"] or "降级" in by.loc["scan_spec", "reasons"]
    assert "不可用" in by.loc["bad_factor", "reasons"] or "降级" in by.loc["bad_factor", "reasons"]
    assert all(r["status"] == "paper" for r in [reg.get("no_spec"), reg.get("scan_spec"), reg.get("bad_factor")])
    assert LC.online_ids(reg) == []
    reg.close()


def test_dry_run_and_disabled_switch_do_not_change_status_or_events(tmp_path):
    daily = _daily()
    dates = _dates(daily)
    cfg = _cfg(tmp_path / "dry")
    reg = RG.StrategyRegistry(cfg)
    _make_paper(cfg, reg, "cand_dry", dates[-25], SPEC_A)
    ev_before = len(reg.events("cand_dry"))
    out = LC.evaluate_paper_promotions(cfg, reg, daily=daily, now=dates[-1], dry_run=True, stress_fn=_stress_pass)
    row = out.set_index("strategy_id").loc["cand_dry"]
    assert row["action"] == "would_promote" and row["promoted"] == False  # noqa: E712
    assert reg.get("cand_dry")["status"] == "paper"
    assert len(reg.events("cand_dry")) == ev_before
    # 非 dry-run 才真正晋级
    out2 = LC.evaluate_paper_promotions(cfg, reg, daily=daily, now=dates[-1], dry_run=False, stress_fn=_stress_pass)
    assert out2.set_index("strategy_id").loc["cand_dry", "promoted"] == True  # noqa: E712
    assert reg.get("cand_dry")["status"] == "online" and len(reg.events("cand_dry")) == ev_before + 1
    reg.close()

    # 开关关闭：即使条件满足也不执行
    cfg_off = _cfg(tmp_path / "off", auto_promote_paper=False)
    reg_off = RG.StrategyRegistry(cfg_off)
    _make_paper(cfg_off, reg_off, "cand_off", dates[-25], SPEC_A)
    ev0 = len(reg_off.events("cand_off"))
    out3 = LC.evaluate_paper_promotions(cfg_off, reg_off, daily=daily, now=dates[-1], stress_fn=_stress_pass)
    assert set(out3["action"]) == {"disabled"}
    assert out3.attrs.get("auto_promote_disabled") is True
    assert reg_off.get("cand_off")["status"] == "paper" and len(reg_off.events("cand_off")) == ev0
    reg_off.close()


def test_single_strategy_exception_isolated(tmp_path, monkeypatch):
    daily = _daily()
    dates = _dates(daily)
    cfg = _cfg(tmp_path)
    reg = RG.StrategyRegistry(cfg)
    _make_paper(cfg, reg, "bad_boom", dates[-25], SPEC_A)
    _make_paper(cfg, reg, "good_one", dates[-25], SPEC_B)
    orig = LC.check_promotion

    def _patched(reg_, strategy_id, *a, **k):
        if strategy_id == "bad_boom":
            raise RuntimeError("check boom")
        return orig(reg_, strategy_id, *a, **k)

    monkeypatch.setattr(LC, "check_promotion", _patched)
    out = LC.evaluate_paper_promotions(cfg, reg, daily=daily, now=dates[-1], stress_fn=_stress_pass)
    by = out.set_index("strategy_id")
    assert by.loc["bad_boom", "action"] == "error" and by.loc["bad_boom", "promoted"] == False  # noqa: E712
    assert "check boom" in by.loc["bad_boom", "reasons"]
    assert by.loc["good_one", "action"] == "promoted" and by.loc["good_one", "promoted"] == True  # noqa: E712
    assert reg.get("bad_boom")["status"] == "paper" and reg.get("good_one")["status"] == "online"
    reg.close()


def test_run_monthly_integrates_paper_promotions_and_keeps_old_fields(tmp_path):
    daily = _daily(n_stocks=20, n_days=140, seed=13)
    dates = _dates(daily)
    cfg = _cfg(tmp_path, stress_fn=_stress_pass)
    q = P.ResearchQueue(cfg)
    reg = RG.StrategyRegistry(cfg)
    # 已有 paper 策略（观察期足够、冷启动无在线 → 应自动晋级 online）
    _make_paper(cfg, reg, "paper_old", dates[-25], SPEC_A)
    # 新候选：本次月审 backtest_pass → paper
    cand = P.generate_candidates(1, seed=5, week="2025W05")[0]
    q.pre_register(cand)
    q.update(cand["candidate_id"], status="backtest_pass", verdict="backtest_pass", oos_ic=0.05, excess_annual=0.1)

    out = P.run_monthly(cfg, daily=daily, now=dates[-1], queue=q, registry=reg)
    # 旧字段契约
    for k in ("month", "quota_before", "promoted", "rows", "pending"):
        assert k in out
    assert out["promoted"] == 1 and out["quota_before"] == 2 and out["pending"] == 1
    assert out["rows"].iloc[0]["promoted"] == "是"
    assert reg.get(cand["candidate_id"])["status"] == "paper"
    assert reg.get(cand["candidate_id"])["status"] != "online"  # 刚进 paper 当日不满足观察期
    # 新增字段：paper → online 结果
    assert "paper_promoted" in out and "paper_rows" in out
    assert out["paper_promoted"] == 1
    pr = out["paper_rows"]
    assert isinstance(pr, pd.DataFrame) and "paper_old" in set(pr["strategy_id"])
    assert pr.set_index("strategy_id").loc["paper_old", "action"] == "promoted"
    assert reg.get("paper_old")["status"] == "online"
    assert LC.online_ids(reg) == ["paper_old"]
    # 新晋 paper 候选在 paper_rows 中保留且未强行上线
    assert pr.set_index("strategy_id").loc[cand["candidate_id"], "action"] == "hold"
    q.close()
    reg.close()

    # dry_run 集成：paper→online 只预览，不改状态/事件
    cfg2 = _cfg(tmp_path / "dry", stress_fn=_stress_pass)
    reg2 = RG.StrategyRegistry(cfg2)
    q2 = P.ResearchQueue(cfg2)
    _make_paper(cfg2, reg2, "paper_dry", dates[-25], SPEC_A)
    ev0 = len(reg2.events("paper_dry"))
    out2 = P.run_monthly(cfg2, daily=daily, now=dates[-1], queue=q2, registry=reg2, dry_run=True)
    assert out2["paper_promoted"] == 0
    assert out2["paper_rows"].set_index("strategy_id").loc["paper_dry", "action"] == "would_promote"
    assert reg2.get("paper_dry")["status"] == "paper" and len(reg2.events("paper_dry")) == ev0
    q2.close()
    reg2.close()