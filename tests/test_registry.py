"""T-18 策略注册表与生命周期状态机 单元测试。"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang.config import load_config  # noqa: E402
from liang.strategies import lifecycle as LC  # noqa: E402
from liang.strategies import registry as RG  # noqa: E402


def _cfg(tmp: Path) -> dict:
    cfg = load_config()
    cfg["_root"] = str(tmp)
    return cfg


def _reg(tmp: Path) -> RG.StrategyRegistry:
    return RG.StrategyRegistry(_cfg(tmp))


def _to_online(reg, sid, cfg, days=25, corr=0.3, stress=True):
    LC.transition(reg, sid, "backtest_pass", reason="样本外+成本后回测通过", cfg=cfg)
    LC.transition(reg, sid, "paper", reason="进入虚拟观察", cfg=cfg)
    return LC.transition(reg, sid, "online", reason="晋级", cfg=cfg, paper_days=days,
                         corr_with_online=corr, stress_passed=stress)


def test_register_get_list_and_events(tmp_path):
    cfg = _cfg(tmp_path)
    reg = RG.StrategyRegistry(cfg)
    assert len(reg.list()) == 0
    row = reg.register("s1_rev", name="反转20日", kind="时效型", holding_type="swing",
                       hypothesis="20日反转有效", applicable_regime="range",
                       invalidation_rule="60日超额为负", born_date="2024-01-02")
    assert row["strategy_id"] == "s1_rev" and row["status"] == "candidate" and row["weight"] == 0.0
    for c in RG.REGISTRY_COLS:
        assert c in row
    with pytest.raises(ValueError):
        reg.register("s1_rev")
    with pytest.raises(ValueError):
        reg.update("s1_rev", bogus=1)
    reg.update("s1_rev", rolling_ic_60d=0.05)
    assert reg.get("s1_rev")["rolling_ic_60d"] == pytest.approx(0.05)
    assert reg.get("nope") is None
    ev = reg.events("s1_rev")
    assert len(ev) == 1 and ev.iloc[0]["to_status"] == "candidate"
    assert list(ev.columns) == RG.EVENT_COLS
    # 新连接（重新打开文件）数据仍在
    reg.close()
    reg2 = RG.StrategyRegistry(cfg)
    assert reg2.count() == 1 and reg2.get("s1_rev")["name"] == "反转20日"
    reg2.close()


def test_state_machine_full_cycle_with_gates(tmp_path):
    cfg = _cfg(tmp_path)
    reg = _reg(tmp_path)
    reg.register("alpha", name="测试策略", weight=0.0)
    # 非法跳跃
    with pytest.raises(ValueError):
        LC.transition(reg, "alpha", "online", cfg=cfg)
    LC.transition(reg, "alpha", "backtest_pass", reason="回测通过", cfg=cfg)
    LC.transition(reg, "alpha", "paper", reason="虚拟观察", cfg=cfg)
    # 晋级门槛缺失 → 拒绝
    with pytest.raises(PermissionError) as e1:
        LC.transition(reg, "alpha", "online", cfg=cfg)
    assert "观察天数" in str(e1.value)
    with pytest.raises(PermissionError) as e2:
        LC.transition(reg, "alpha", "online", cfg=cfg, paper_days=25, corr_with_online=0.85, stress_passed=True)
    assert "相关性" in str(e2.value)
    with pytest.raises(PermissionError) as e3:
        LC.transition(reg, "alpha", "online", cfg=cfg, paper_days=25, corr_with_online=0.3, stress_passed=False)
    assert "压力" in str(e3.value)
    ok, reasons = LC.check_promotion(reg, "alpha", paper_days=25, corr_with_online=0.3, stress_passed=True, cfg=cfg)
    assert ok and reasons == []
    # 正常晋级
    r = LC.transition(reg, "alpha", "online", reason="晋级", cfg=cfg, paper_days=25, corr_with_online=0.3, stress_passed=True)
    assert r["status"] == "online" and r["weight"] == pytest.approx(1.0)
    assert LC.online_ids(reg) == ["alpha"]
    # 非法回退
    with pytest.raises(ValueError):
        LC.transition(reg, "alpha", "paper", cfg=cfg)
    # online → warning（权重 ×0.5）→ online（权重还原）
    r = LC.transition(reg, "alpha", "warning", reason="衰减", cfg=cfg)
    assert r["status"] == "warning" and r["weight"] == pytest.approx(0.5)
    r = LC.transition(reg, "alpha", "online", reason="恢复", cfg=cfg)
    assert r["status"] == "online" and r["weight"] == pytest.approx(1.0)
    # online → retired
    r = LC.transition(reg, "alpha", "retired", reason="长期衰减", cfg=cfg)
    assert r["status"] == "retired" and r["weight"] == 0.0 and r["retire_reason"] == "长期衰减"
    # retired → candidate（复活，记录原因）
    r = LC.revive(reg, "alpha", reason="市场状态回归，复检复活", cfg=cfg)
    assert r["status"] == "candidate" and r["weight"] == 0.0 and r["retire_reason"] == ""
    ev = reg.events("alpha")
    seqs = list(ev["seq"])
    assert seqs == sorted(seqs)
    pairs = list(zip(ev["from_status"].fillna("—"), ev["to_status"]))
    assert pairs[0] == ("—", "candidate")
    assert ("candidate", "backtest_pass") in pairs and ("paper", "online") in pairs
    assert ("warning", "online") in pairs and ("retired", "candidate") in pairs
    assert any(ev["reason"].fillna("").str.contains("复检复活"))
    with pytest.raises(ValueError):
        LC.revive(reg, "alpha")  # 只有 retired 可复活
    reg.close()


def test_online_cap_enforced(tmp_path):
    cfg = _cfg(tmp_path)
    reg = _reg(tmp_path)
    for i in range(10):
        sid = f"on_{i}"
        reg.register(sid)
        _to_online(reg, sid, cfg)
    assert reg.count("online") == 10
    reg.register("on_extra")
    LC.transition(reg, "on_extra", "backtest_pass", cfg=cfg)
    LC.transition(reg, "on_extra", "paper", cfg=cfg)
    with pytest.raises(PermissionError) as e:
        LC.transition(reg, "on_extra", "online", cfg=cfg, paper_days=30, corr_with_online=0.1, stress_passed=True)
    assert "上限" in str(e.value)
    ok, reasons = LC.check_promotion(reg, "on_extra", paper_days=30, corr_with_online=0.1, stress_passed=True, cfg=cfg)
    assert not ok and any("上限" in x for x in reasons)
    reg.close()


def test_evaluate_strategy_decay_warning_then_retired(tmp_path):
    cfg = _cfg(tmp_path)
    reg = _reg(tmp_path)
    reg.register("bad", name="业绩转差")
    _to_online(reg, "bad", cfg)
    # 1) 60 日超额为负 → warning，权重 ×0.5
    res = LC.evaluate_strategy(reg, "bad", "2024-03-01", {"rolling_excess_60d": -0.04, "drawdown": 0.05}, cfg=cfg)
    assert res["action"] == "warning" and res["to"] == "warning"
    row = reg.get("bad")
    assert row["status"] == "warning" and row["weight"] == pytest.approx(0.5)
    assert row["last_eval_date"] == "2024-03-01" and row["rolling_excess_60d"] == pytest.approx(-0.04)
    # 2) warning 且 120 日仍为负 → retired
    res = LC.evaluate_strategy(reg, "bad", "2024-05-01", {"rolling_excess_60d": -0.03, "rolling_excess_120d": -0.02,
                                                          "drawdown": 0.08}, cfg=cfg)
    assert res["action"] == "retired" and res["to"] == "retired"
    row = reg.get("bad")
    assert row["status"] == "retired" and row["weight"] == 0.0 and "120" in row["retire_reason"]
    # 3) 退役后不再被体检改变
    res = LC.evaluate_strategy(reg, "bad", "2024-06-01", {"rolling_excess_60d": 0.1}, cfg=cfg)
    assert res["action"] == "skip" and reg.get("bad")["status"] == "retired"
    reg.close()


def test_evaluate_warning_recovery_and_drawdown_stop(tmp_path):
    cfg = _cfg(tmp_path)
    reg = _reg(tmp_path)
    reg.register("rec")
    _to_online(reg, "rec", cfg)
    # IC 连续 2 期为负 → warning
    res = LC.evaluate_strategy(reg, "rec", "2024-03-01", {"ic_negative_periods": 2, "rolling_excess_60d": 0.01}, cfg=cfg)
    assert res["action"] == "warning" and reg.get("rec")["weight"] == pytest.approx(0.5)
    # 60 日超额转正、IC 不再连负、120 日不为负 → 恢复 online
    res = LC.evaluate_strategy(reg, "rec", "2024-04-01", {"ic_negative_periods": 0, "rolling_excess_60d": 0.05,
                                                          "rolling_excess_120d": 0.02, "drawdown": 0.03}, cfg=cfg)
    assert res["action"] == "recovered" and reg.get("rec")["status"] == "online"
    assert reg.get("rec")["weight"] == pytest.approx(1.0)
    # 回撤超限 → 直接 retired（即使超额为正）
    res = LC.evaluate_strategy(reg, "rec", "2024-05-01", {"rolling_excess_60d": 0.05, "drawdown": 0.25}, cfg=cfg)
    assert res["action"] == "retired" and reg.get("rec")["status"] == "retired"
    assert "回撤" in reg.get("rec")["retire_reason"]
    reg.close()


def test_compute_metrics_and_evaluate_all_with_series(tmp_path):
    cfg = _cfg(tmp_path)
    reg = _reg(tmp_path)
    # 日度超额序列：连续 130 天 -0.1% → 60/120 日均为负
    dates = pd.bdate_range("2023-06-01", periods=130)
    bad_ex = pd.Series(-0.001, index=dates)
    m = LC.compute_metrics_from_series(bad_ex)
    assert m["rolling_excess_60d"] < 0 and m["rolling_excess_120d"] < 0
    good_ex = pd.Series(0.001, index=dates)
    mg = LC.compute_metrics_from_series(good_ex)
    assert mg["rolling_excess_60d"] > 0 and mg["rolling_excess_120d"] > 0
    ic = pd.Series([0.05, 0.02, -0.01, -0.02], index=dates[-4:])
    assert LC.compute_metrics_from_series(ic=ic)["ic_negative_periods"] == 2
    # 注册表：online 策略 + 常青型（非季度切换日跳过）
    reg.register("tac1")
    _to_online(reg, "tac1", cfg)
    reg.register("ev1", kind="常青型")
    _to_online(reg, "ev1", cfg)
    reg.update("ev1", last_eval_date="2024-01-15")
    df = LC.evaluate_all(reg, "2024-02-20", series_by_strategy={
        "tac1": {"excess": bad_ex},
        "ev1": {"excess": bad_ex},
    }, cfg=cfg)
    acts = dict(zip(df["strategy_id"], df["action"]))
    assert acts["tac1"] == "warning" and acts["ev1"] == "skip_evergreen"
    # 季度切换日 → 常青型也体检
    df2 = LC.evaluate_all(reg, "2024-04-05", metrics_by_strategy={"tac1": {"rolling_excess_60d": -0.02, "rolling_excess_120d": -0.01}},
                          series_by_strategy={"ev1": {"excess": bad_ex}}, cfg=cfg)
    acts2 = dict(zip(df2["strategy_id"], df2["action"]))
    assert acts2["tac1"] == "retired" and acts2["ev1"] == "warning"
    reg.close()


def test_cmd_strategies_list_show(tmp_path, capsys):
    cfg = _cfg(tmp_path)
    reg = _reg(tmp_path)
    reg.register("s_list", name="列表测试")
    reg.close()
    rc = LC.cmd_strategies(SimpleNamespace(cfg=cfg, action="list", status=None))
    out = capsys.readouterr().out
    assert rc == 0 and "s_list" in out
    rc = LC.cmd_strategies(SimpleNamespace(cfg=cfg, action="show", strategy_id="s_list"))
    out = capsys.readouterr().out
    assert rc == 0 and "strategy_id: s_list" in out and "事件记录" in out
    rc = LC.cmd_strategies(SimpleNamespace(cfg=cfg, action="show", strategy_id="missing"))
    assert rc == 1