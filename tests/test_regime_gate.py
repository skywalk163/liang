"""T-1230：Regime 硬门控与阈值触发接线单元测试。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang.regime.gate import RegimeGate, apply_regime_gate  # noqa: E402
from liang.strategies.threshold import make_threshold_trigger_fn  # noqa: E402


def _regime(rows: list[tuple[str, str, str | None, str | None]]) -> pd.DataFrame:
    return pd.DataFrame([
        {"date": d, "trend": t, "vol_state": v, "breadth": b,
         "label": "|".join(x for x in (t, v, b) if x)}
        for d, t, v, b in rows
    ])


def _gate_cfg(**kw) -> dict:
    cfg = {
        "thresholds": {
            "bull": {"enter": -0.003, "exit": -0.05},
            "bear": {"enter": 0.05, "exit": 0.0},
            "range": {"enter": 0.02, "exit": -0.02},
            "default": {"enter": 0.03, "exit": -0.01},
        },
        "disable_rules": [],
        "on_unknown": "reject",
    }
    cfg.update(kw)
    return cfg


def test_bull_bear_different_thresholds_and_json_serializable():
    regime = _regime([
        ("2024-01-02", "bull", "low", "warm"),
        ("2024-01-03", "bear", "high", "cold"),
    ])
    signals = pd.DataFrame([
        {"date": "2024-01-02", "code": "600000", "score": 0.01, "side": "buy"},
        {"date": "2024-01-03", "code": "600000", "score": 0.01, "side": "buy"},
    ])
    res = apply_regime_gate(signals, regime, _gate_cfg())
    assert res["enabled"] is True and res["total"] == 2
    assert res["allowed_count"] == 1 and res["rejected_count"] == 1
    by_date = {r["date"]: r for r in res["results"]}
    # 牛市 enter=-0.003：0.01 放行；熊市 enter=0.05：0.01 被拒且给出中文原因
    assert by_date["2024-01-02"]["allowed"] is True
    assert by_date["2024-01-02"]["thresholds"] == {"enter": -0.003, "exit": -0.05}
    assert by_date["2024-01-03"]["allowed"] is False
    assert by_date["2024-01-03"]["thresholds"] == {"enter": 0.05, "exit": 0.0}
    assert "拒绝" in by_date["2024-01-03"]["reason"]
    # 输出可 JSON 序列化
    text = json.dumps(res, ensure_ascii=False)
    assert "熊" in text or "bear" in text
    assert len(res["allowed"]) == 1 and len(res["rejected"]) == 1

    # 事件列表输入（阈值触发事件形态）同样支持；不同阈值导致不同放行结果
    events = [
        {"date": "2024-01-02", "code": "000001", "side": "buy", "score": 0.01},
        {"date": "2024-01-03", "code": "000001", "side": "buy", "score": 0.01},
        {"date": "2024-01-02", "code": "000002", "side": "sell", "score": -0.06},
    ]
    res2 = apply_regime_gate(events, regime, _gate_cfg())
    assert res2["total"] == 3
    ok = {(r["date"], r["code"]): r["allowed"] for r in res2["results"]}
    assert ok[("2024-01-02", "000001")] is True
    assert ok[("2024-01-03", "000001")] is False
    assert ok[("2024-01-02", "000002")] is True  # bull exit=-0.05，-0.06 <= -0.05 触发卖出


def test_vol_state_adjustment_and_composite_override():
    regime = _regime([
        ("2024-01-02", "bull", "high", "warm"),
    ])
    cfg = _gate_cfg(
        vol_state_adjust={"high": {"enter_add": 0.02}},
        thresholds={"bull": {"enter": 0.01, "exit": -0.05}},
    )
    sig = pd.DataFrame([{"date": "2024-01-02", "code": "600000", "score": 0.02, "side": "buy"}])
    res = apply_regime_gate(sig, regime, cfg)
    # bull enter 0.01 + high 调整 0.02 = 0.03 > 0.02 → 拒绝
    assert res["results"][0]["thresholds"]["enter"] == pytest.approx(0.03)
    assert res["results"][0]["allowed"] is False


def test_disable_rule_by_strategy_type_id_and_source():
    regime = _regime([
        ("2024-01-02", "bull", "low", "warm"),
        ("2024-01-03", "bear", "high", "cold"),
    ])
    cfg = _gate_cfg(disable_rules=[
        {"trend": ["bear"], "vol_state": ["high"],
         "strategy_types": ["momentum"], "reason": "熊市高波动禁止动量类策略"},
        {"strategy_ids": ["s_banned"], "reason": "该策略已下线"},
        {"signal_sources": ["legacy_feed"], "reason": "旧信号源禁用"},
    ])
    events = [
        {"date": "2024-01-03", "code": "600000", "side": "buy", "score": 0.9,
         "strategy_type": "momentum", "strategy_id": "s1", "signal_source": "new"},
        {"date": "2024-01-02", "code": "600000", "side": "buy", "score": 0.9,
         "strategy_type": "momentum", "strategy_id": "s1", "signal_source": "new"},
        {"date": "2024-01-02", "code": "600001", "side": "buy", "score": 0.9,
         "strategy_type": "value", "strategy_id": "s_banned", "signal_source": "new"},
        {"date": "2024-01-02", "code": "600002", "side": "buy", "score": 0.9,
         "strategy_type": "value", "strategy_id": "s2", "signal_source": "legacy_feed"},
    ]
    res = apply_regime_gate(events, regime, cfg)
    r0, r1, r2, r3 = res["results"]
    # 熊+高波 + momentum 被禁用（即使分数很高）
    assert r0["allowed"] is False and "禁用" in r0["reason"]
    assert "动量" in r0["reason"]
    # 牛市同策略放行
    assert r1["allowed"] is True
    assert r2["allowed"] is False and "下线" in r2["reason"]
    assert r3["allowed"] is False and "旧信号源" in r3["reason"]


def test_unknown_missing_regime_conservative_and_no_lookahead():
    regime = _regime([
        ("2024-01-05", "bull", "low", "warm"),
        ("2024-01-10", "bear", "high", "cold"),
    ])
    # 1) 早于最早 regime 日期：缺失 → 默认保守拒绝
    early = pd.DataFrame([{"date": "2024-01-02", "code": "600000", "score": 0.9, "side": "buy"}])
    res_early = apply_regime_gate(early, regime, _gate_cfg())
    r = res_early["results"][0]
    assert r["allowed"] is False and r["reject_stage"] == "unknown_regime"
    assert "缺失或未知" in r["reason"]

    # 2) 只有未来 regime 行：不能拿来用（无未来函数）
    future_only = _regime([("2024-01-05", "bull", "low", "warm")])
    res_f = apply_regime_gate(early, future_only, _gate_cfg())
    assert res_f["results"][0]["allowed"] is False

    # 3) 日期对齐只用 <= 当日最近一条：01-07 应使用 01-05 的 bull，而不是 01-10 的 bear
    mid = pd.DataFrame([{"date": "2024-01-07", "code": "600000", "score": 0.01, "side": "buy"}])
    res_mid = apply_regime_gate(mid, regime, _gate_cfg())
    rmid = res_mid["results"][0]
    assert rmid["regime"]["trend"] == "bull"
    assert rmid["thresholds"]["enter"] == pytest.approx(-0.003)
    assert rmid["allowed"] is True
    # 修改未来 regime 行不影响过去判决
    reg2 = regime.copy()
    reg2.loc[reg2["date"] == "2024-01-10", "trend"] = "crash"
    res_mid2 = apply_regime_gate(mid, reg2, _gate_cfg())
    assert res_mid2["results"][0]["allowed"] == rmid["allowed"]
    assert res_mid2["results"][0]["thresholds"] == rmid["thresholds"]

    # 4) on_unknown="strictest"：使用最严阈值（bear enter=0.05），高分可过、低分被拒
    cfg_strict = _gate_cfg(on_unknown="strictest")
    low = pd.DataFrame([{"date": "2024-01-02", "code": "600000", "score": 0.01, "side": "buy"}])
    high = pd.DataFrame([{"date": "2024-01-02", "code": "600000", "score": 0.06, "side": "buy"}])
    assert apply_regime_gate(low, regime, cfg_strict)["results"][0]["allowed"] is False
    assert apply_regime_gate(high, regime, cfg_strict)["results"][0]["allowed"] is True
    assert apply_regime_gate(low, regime, cfg_strict)["results"][0]["thresholds"]["enter"] == pytest.approx(0.05)
    # 空 regime_df 同样保守处理不抛异常
    res_none = apply_regime_gate(low, None, _gate_cfg())
    assert res_none["results"][0]["allowed"] is False


def _trigger_setup(n: int = 30):
    dates = pd.bdate_range("2024-01-02", periods=n)
    daily = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "code": ["600000"] * n,
        "close": [10.0] * n,
    })
    code = "600000"

    def score_fn(d):
        ts = pd.Timestamp(d).normalize()
        idx = list(dates).index(ts) if ts in dates else -1
        if idx >= 5:
            return pd.Series({code: 0.6})
        return pd.Series({code: 0.0})

    cfg = {
        "signal_engine": {
            "filter": {"enter": 0.5, "exit": 0.2, "persistence_days": 1, "cooldown_days": 0},
            "max_new_per_day": 0,
        }
    }
    regime = _regime([
        (d.strftime("%Y-%m-%d"),
         "bear" if i < 10 else "bull", "low", "warm")
        for i, d in enumerate(dates)
    ])
    return daily, dates, score_fn, cfg, regime


def test_threshold_integration_gate_default_off_and_wiring():
    daily, dates, score_fn, cfg, regime = _trigger_setup()
    # 默认 gate=None：完全保持旧行为，第 5 天首次上穿 0.5 触发买入
    trig_old = make_threshold_trigger_fn(cfg, daily, score_fn)
    first_old = None
    for d in dates:
        ev = trig_old(d)
        if len(ev):
            first_old = pd.Timestamp(d).normalize()
            assert ev.iloc[0]["side"] == "buy"
            break
    assert first_old == dates[5]
    # 显式 gate=None 与不传参数等价
    trig_old2 = make_threshold_trigger_fn(cfg, daily, score_fn, gate=None)
    assert trig_old2(dates[5]).equals(trig_old(dates[5]))

    # 启用 regime 门控：bear 阈值 enter=0.8 拒绝 0.6 的买入，且不污染持仓状态；
    # 第 10 天切换 bull（enter=0.3）后同分数才触发买入
    gate_cfg = _gate_cfg(thresholds={
        "bull": {"enter": 0.3, "exit": 0.1},
        "bear": {"enter": 0.8, "exit": 0.4},
        "default": {"enter": 0.5, "exit": 0.2},
    })
    gate = RegimeGate(gate_cfg, regime_df=regime)
    trig_gated = make_threshold_trigger_fn(cfg, daily, score_fn, gate=gate, regime_df=regime)
    assert trig_gated.gate is gate
    for d in dates[:10]:
        assert len(trig_gated(d)) == 0
    ev10 = trig_gated(dates[10])
    assert len(ev10) == 1
    assert ev10.iloc[0]["code"] == "600000" and ev10.iloc[0]["side"] == "buy"

    # 通过 cfg 里的 signal_engine.regime_gate + regime_df（不显式传 gate）也可启用
    cfg2 = {**cfg, "signal_engine": {**cfg["signal_engine"], "regime_gate": gate_cfg}}
    trig_cfg = make_threshold_trigger_fn(cfg2, daily, score_fn, regime_df=regime)
    for d in dates[:10]:
        assert len(trig_cfg(d)) == 0
    assert len(trig_cfg(dates[10])) == 1
    # gate 关闭配置 → 恢复旧行为
    cfg_off = {**cfg, "signal_engine": {**cfg["signal_engine"],
                                        "regime_gate": {**gate_cfg, "enabled": False}}}
    trig_off = make_threshold_trigger_fn(cfg_off, daily, score_fn, regime_df=regime)
    assert len(trig_off(dates[5])) == 1

    # 禁用规则通过 threshold 接线同样生效：bear 下禁用该策略类型
    gate_disable = RegimeGate({
        **gate_cfg,
        "disable_rules": [{"trend": ["bear"], "strategy_types": ["momentum"],
                           "reason": "熊市禁用动量"}],
    }, regime_df=regime)
    trig_dis = make_threshold_trigger_fn(cfg, daily, score_fn, gate=gate_disable,
                                          regime_df=regime, strategy_type="momentum")
    for d in dates[:10]:
        assert len(trig_dis(d)) == 0
    assert len(trig_dis(dates[10])) == 1


def test_threshold_integration_gate_rejected_events_do_not_reach_backtest():
    """被硬门控拒绝的事件不会进入返回结果（下游成交/信号链拿不到）。"""
    from liang.backtest import engine
    from liang.config import load_config
    from liang.data import sources

    df = sources.make_synthetic_daily(n_stocks=24, n_days=260, seed=8)
    dates = sorted(pd.to_datetime(df["date"]).dt.normalize().unique())
    codes = sorted(df["code"].astype(str).str.zfill(6).unique())
    pool = pd.DataFrame({"date": dates[0], "code": codes, "is_core": True, "is_ext": False,
                         "is_paused": False, "is_st": False})
    close = df.assign(date=pd.to_datetime(df["date"]).dt.normalize()).pivot_table(
        index="date", columns="code", values="close").sort_index()
    ret5 = close / close.shift(5) - 1.0
    z = ret5.sub(ret5.mean(axis=1), axis=0).div(ret5.std(axis=1).replace(0, float("nan")), axis=0)

    def score_fn(d):
        ts = pd.Timestamp(d).normalize()
        if ts not in z.index:
            return pd.Series(dtype=float)
        s = z.loc[ts].dropna()
        s.index = s.index.astype(str).str.zfill(6)
        return s

    cfg = load_config()
    cfg["backtest"].update({"top_k": 8, "top_k_core": 4, "rebalance_days": 5,
                            "min_hold_days_core": 10, "max_weight": 0.08, "initial_cash": 200000})
    cfg["signal_engine"] = {
        "mode": "threshold_event",
        "filter": {"enter": 0.25, "exit": -0.2, "persistence_days": 1, "cooldown_days": 0},
        "max_new_per_day": 3,
    }
    # regime：前半段 bear（阈值极严，几乎全拒），后半段 bull（正常放行）
    cut = len(dates) // 2
    regimes = [{"date": d.strftime("%Y-%m-%d"), "trend": "bear" if i < cut else "bull",
                "vol_state": "mid", "breadth": "warm",
                "label": ("bear" if i < cut else "bull") + "|mid|warm"}
               for i, d in enumerate(dates)]
    regime_df = pd.DataFrame(regimes)
    gate = RegimeGate(_gate_cfg(thresholds={
        "bull": {"enter": 0.25, "exit": -0.2},
        "bear": {"enter": 99.0, "exit": -99.0},
        "default": {"enter": 0.25, "exit": -0.2},
    }), regime_df=regime_df)
    trig = make_threshold_trigger_fn(cfg, df, score_fn, gate=gate, regime_df=regime_df)
    # 前半段 bear 全拒 → 无任何事件
    for d in dates[:cut]:
        ev = trig(d)
        assert len(ev) == 0
    # 后半段 bull 正常触发
    later = sum(len(trig(d)) for d in dates[cut:])
    assert later > 0