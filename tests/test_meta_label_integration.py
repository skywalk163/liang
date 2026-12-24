"""T-1259 元标签信号滤波接入测试（合成数据、快速）。"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang import auto as AUTO  # noqa: E402
from liang.config import load_config  # noqa: E402
from liang.data import sources  # noqa: E402
from liang.paper import meta_filter as MF  # noqa: E402
from liang.paper import signals as SIG  # noqa: E402

FAST_META = {
    "enabled": True,
    "prob_threshold": 0.55,
    "veto_gate": True,
    "horizon": 3,
    "step": 20,
    "train_window_days": 120,
    "min_train_samples": 60,
    "history_days": 140,
    "vol_window": 10,
    "liq_window": 10,
    "filter_actions": ["买"],
    "params": {"n_estimators": 15, "num_leaves": 5, "min_child_samples": 10},
}


def _momentum_daily(n_codes=14, n_days=170, rho=0.7, seed=7):
    """构造日收益正自相关的合成日线：过去 5 日涨幅（因果）可预测未来收益。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    codes = [f"{i + 1:06d}" for i in range(n_codes)]
    ret = np.zeros((n_days, n_codes))
    ret[0] = rng.normal(0.0, 0.01, n_codes)
    for t in range(1, n_days):
        ret[t] = rho * ret[t - 1] + rng.normal(0.0, 0.008 + 0.004 * (t % 5 == 0), n_codes)
    close = 10.0 * np.cumprod(1.0 + ret, axis=0)
    pre = np.vstack([close[0] / (1.0 + ret[0]), close[:-1]])
    open_ = close * (1.0 + rng.normal(0.0, 0.001, (n_days, n_codes)))
    rows = []
    for di, dt in enumerate(dates):
        for ci, code in enumerate(codes):
            c = float(close[di, ci])
            o = float(open_[di, ci])
            vol = float(1e6 * (1.0 + rng.random()))
            rows.append({
                "date": dt, "code": code, "open": o, "high": max(o, c) * 1.005, "low": min(o, c) * 0.995,
                "close": c, "pre_close": float(pre[di, ci]), "volume": vol, "amount": vol * c,
                "turnover": vol / 1e8, "adj_factor": 1.0, "is_st": False,
            })
    return pd.DataFrame(rows)


def _mom_panel(daily, window=5):
    """因果动量打分面板：过去 window 日收益的截面 zscore（只用当日及以前）。"""
    close = daily.pivot_table(index="date", columns="code", values="close", aggfunc="last").sort_index()
    m = close.pct_change(window, fill_method=None)
    z = m.sub(m.mean(axis=1), axis=0).div(m.std(axis=1).replace(0, np.nan), axis=0)
    return z.dropna(how="all")


def _cfg_meta(meta: dict | None, **extra) -> dict:
    cfg = load_config()
    cfg["backtest"].update({"top_k": 6, "top_k_core": 4, "rebalance_days": 5, "initial_cash": 80000, "max_weight": 0.3})
    if "short" in cfg.get("backtest", {}):
        cfg["backtest"]["short"]["enabled"] = False
    if meta is not None:
        cfg["signal_engine"] = {"meta_label": {**FAST_META, **meta}}
    cfg.update(extra)
    return cfg


def _signal_frame(ts: str, codes: list[str], actions: list[str] | None = None) -> pd.DataFrame:
    n = len(codes)
    acts = actions or (["买"] * n)
    return pd.DataFrame({
        "date": ts, "code": codes, "name": codes, "action": acts,
        "target_weight": [0.1] * n, "ref_price": [10.0] * n,
        "score": np.linspace(1.0, 0.1, n), "holding_type": "swing", "pool": "core",
        "strategy_id": "test", "reason": [f"排名 {i + 1}" for i in range(n)],
    })


# ---------------------------------------------------------------------------
# 特征面板与因果性
# ---------------------------------------------------------------------------
def test_build_meta_feature_panel_causal_columns_and_window():
    d = _momentum_daily()
    dates = sorted(pd.to_datetime(d["date"]).unique())
    ts = dates[-30]
    panel = MF.build_meta_feature_panel(d, cfg=_cfg_meta({}), date=ts)
    assert len(panel) > 0
    for col in ("date", "code", "score", "vol_20", "liquidity_20", "side"):
        assert col in panel.columns, col
    assert panel["date"].max() <= pd.Timestamp(ts)
    assert len(panel["date"].unique()) <= FAST_META["history_days"]
    assert (panel["side"] == 1.0).all()
    assert panel["score"].notna().all() and panel["code"].str.len().eq(6).all()
    # 显式 score_panel 覆盖 + 当日 scores 覆盖
    mom = _mom_panel(d)
    panel2 = MF.build_meta_feature_panel(d, score_panel=mom, date=ts, cfg=_cfg_meta({}))
    assert len(panel2) > 0
    assert np.allclose(
        panel2.loc[panel2["date"] == ts, "score"].to_numpy(),
        mom.loc[pd.Timestamp(ts)].reindex(panel2.loc[panel2["date"] == ts, "code"]).to_numpy(), equal_nan=True)
    # 未来数据扰动/截断不影响特征面板
    pert = d.copy()
    fut = pert["date"] > ts
    for col in ("open", "high", "low", "close", "pre_close"):
        pert.loc[fut, col] = pert.loc[fut, col] * 2.5 + 3.0
    pert.loc[fut, "volume"] *= 0.02
    pert.loc[fut, "amount"] *= 4.0
    p_pert = MF.build_meta_feature_panel(pert, cfg=_cfg_meta({}), date=ts)
    pd.testing.assert_frame_equal(panel, p_pert)
    p_trunc = MF.build_meta_feature_panel(d[d["date"] <= ts], cfg=_cfg_meta({}), date=ts)
    pd.testing.assert_frame_equal(panel, p_trunc)


def test_empty_and_invalid_input_panel():
    assert len(MF.build_meta_feature_panel(pd.DataFrame(columns=["date", "code", "close"]))) == 0
    d = _momentum_daily(n_days=3)
    panel = MF.build_meta_feature_panel(d, cfg=_cfg_meta({}))
    assert panel.empty or panel["date"].nunique() <= 3
    with pytest.raises(ValueError):
        MF.get_meta_cfg({"signal_engine": {"meta_label": {"prob_threshold": 1.5}}})
    with pytest.raises(ValueError):
        MF.get_meta_cfg({"signal_engine": {"meta_label": {"horizon": 0}}})
    with pytest.raises(ValueError):
        MF.get_meta_cfg({"signal_engine": {"meta_label": "bad"}})


# ---------------------------------------------------------------------------
# 有效信号 vs 无效/反向信号 + 过滤语义
# ---------------------------------------------------------------------------
def test_filter_effective_signal_produces_probs_and_filters_buys():
    d = _momentum_daily(n_codes=14, n_days=170, rho=0.75, seed=11)
    dates = sorted(pd.to_datetime(d["date"]).unique())
    ts = dates[-1]
    mom = _mom_panel(d)
    codes = list(mom.columns)
    day_score = mom.loc[ts].dropna()
    top_codes = list(day_score.sort_values(ascending=False).index[:6])
    low_codes = list(day_score.sort_values(ascending=True).index[:3])
    sig = _signal_frame(ts.strftime("%Y-%m-%d"), top_codes + low_codes,
                        ["买"] * len(top_codes) + ["持有", "卖", "持有"])

    # 阈值 0.0：全部有概率的买入通过；卖出/持有不受影响
    res_lo = MF.filter_signals(sig, d, date=ts, cfg=_cfg_meta({"prob_threshold": 0.0}), score_panel=mom)
    s_lo = res_lo["summary"]
    assert s_lo["enabled"] is True and s_lo["degraded"] is False
    assert s_lo["n_scored"] >= 6 and s_lo["n_train"] and s_lo["n_train"] >= FAST_META["min_train_samples"]
    ann = res_lo["annotated"]
    assert set(["p_execute", "execute", "filter_reason", "meta_action", "retrain_date"]).issubset(ann.columns)
    probs = ann.loc[ann["action"] == "买", "p_execute"].astype(float)
    assert probs.notna().all() and probs.between(0, 1).all()
    assert len(res_lo["filtered"]) == len(sig)  # 低阈值无人被否决
    assert res_lo["filtered"]["reason"].str.contains("通过元标签过滤").sum() == len(top_codes)
    # 卖出/持有行 reason 原样保留
    nh = res_lo["filtered"][res_lo["filtered"]["action"] != "买"]
    assert len(nh) == 3 and not nh["reason"].str.contains("元标签").any()

    # 阈值 0.999：所有有限概率的买入都被否决；卖出/持有仍保留
    res_hi = MF.filter_signals(sig, d, date=ts, cfg=_cfg_meta({"prob_threshold": 0.999}), score_panel=mom)
    s_hi = res_hi["summary"]
    assert s_hi["n_filtered_buy"] >= 1 and s_hi["n_filtered"] == s_hi["n_filtered_buy"]
    kept = res_hi["filtered"]
    assert set(kept["action"]) == {"持有", "卖"}
    assert len(kept) == 3
    assert not (kept["action"] == "买").any()
    # 被否决的买入不再贡献目标权重；卖出/持有行权重原样保留
    assert np.isclose(kept["target_weight"].astype(float).sum(),
                      sig.loc[sig["action"] != "买", "target_weight"].astype(float).sum())
    ann_hi = res_hi["annotated"]
    buy_rows = ann_hi[ann_hi["action"] == "买"]
    assert (buy_rows["execute"] == False).all()  # noqa: E712
    assert buy_rows["filter_reason"].str.contains("被元标签否决").all()
    assert ann_hi.loc[ann_hi["action"] == "卖", "execute"].all()
    # JSON 友好输出
    recs = MF.annotated_records(res_hi)
    assert len(recs) == len(sig) and all("p_execute" in r for r in recs)


def test_effective_vs_wrongway_signal_probabilities():
    d = _momentum_daily(n_codes=16, n_days=180, rho=0.8, seed=17)
    dates = sorted(pd.to_datetime(d["date"]).unique())
    ts = dates[-1]
    mom = _mom_panel(d)
    day_score = mom.loc[ts].dropna()
    top_codes = list(day_score.sort_values(ascending=False).index[:6])
    sig = _signal_frame(ts.strftime("%Y-%m-%d"), top_codes)
    cfg = _cfg_meta({"prob_threshold": 0.0})

    def _mean_p(panel):
        res = MF.filter_signals(sig, d, date=ts, cfg=cfg, score_panel=panel)
        p = pd.to_numeric(res["annotated"]["p_execute"], errors="coerce")
        return res, float(p.mean())

    res_right, mean_right = _mean_p(mom)          # 顺势：过去涨 → 未来继续涨
    res_wrong, mean_wrong = _mean_p(-mom)          # 反向：选过去跌的
    assert np.isfinite(mean_right) and np.isfinite(mean_wrong)
    assert res_right["summary"]["n_scored"] == len(top_codes)
    assert mean_right > mean_wrong, (mean_right, mean_wrong)
    # 概率随行情变化的非退化性
    assert 0.0 <= mean_wrong <= 1.0 and 0.0 <= mean_right <= 1.0


# ---------------------------------------------------------------------------
# 无未来函数
# ---------------------------------------------------------------------------
def test_no_lookahead_filtering_stable_under_future_perturbation():
    d = _momentum_daily(n_days=160, seed=23)
    dates = sorted(pd.to_datetime(d["date"]).unique())
    ts = dates[130]
    mom = _mom_panel(d)
    day_score = mom.loc[ts].dropna()
    codes = list(day_score.sort_values(ascending=False).index[:5])
    sig = _signal_frame(ts.strftime("%Y-%m-%d"), codes)
    cfg = _cfg_meta({"prob_threshold": 0.5})

    r1 = MF.filter_signals(sig, d, date=ts, cfg=cfg, score_panel=mom)
    pert = d.copy()
    fut = pert["date"] > ts
    for col in ("open", "high", "low", "close", "pre_close"):
        pert.loc[fut, col] = pert.loc[fut, col] * 4.2 + 7.0
    pert.loc[fut, "volume"] *= 0.05
    pert.loc[fut, "amount"] *= 9.0
    r2 = MF.filter_signals(sig, pert, date=ts, cfg=cfg, score_panel=mom)
    r3 = MF.filter_signals(sig, d[d["date"] <= ts], date=ts, cfg=cfg, score_panel=mom)
    cols = ["code", "p_execute", "execute", "filter_reason", "meta_action"]
    pd.testing.assert_frame_equal(r1["annotated"][cols], r2["annotated"][cols])
    pd.testing.assert_frame_equal(r1["annotated"][cols], r3["annotated"][cols])
    assert r1["summary"] == r2["summary"] == r3["summary"]

    # generate_signal 路径同样不受未来行情影响
    score_fn = lambda t: mom.loc[t] if t in mom.index else None  # noqa: E731
    s1 = SIG.generate_signal(cfg, d, ts, score_fn=score_fn, top_k=5)
    s2 = SIG.generate_signal(cfg, pert, ts, score_fn=score_fn, top_k=5)
    pd.testing.assert_frame_equal(s1, s2)


# ---------------------------------------------------------------------------
# 安全降级 & 默认关闭兼容
# ---------------------------------------------------------------------------
def test_safe_degrade_insufficient_data_no_fake_probabilities():
    d = _momentum_daily(n_codes=8, n_days=8, seed=3)
    ts = pd.Timestamp(d["date"].max())
    sig = _signal_frame(ts.strftime("%Y-%m-%d"), ["000001", "000002", "000003"], ["买", "买", "卖"])
    cfg = _cfg_meta({"prob_threshold": 0.55})
    res = MF.filter_signals(sig, d, date=ts, cfg=cfg)
    s = res["summary"]
    assert s["enabled"] is True and s["degraded"] is True and s["reason"]
    assert res["degraded"] is True
    # 安全降级：保留原始信号（含买入）
    assert list(res["filtered"]["code"]) == list(sig["code"])
    assert list(res["filtered"]["action"]) == list(sig["action"])
    # 不伪造概率
    assert pd.to_numeric(res["annotated"]["p_execute"], errors="coerce").isna().all()
    assert res["annotated"]["meta_action"].isin(["pass", "degraded"]).all()
    assert res["annotated"].loc[res["annotated"]["action"] == "买", "filter_reason"].str.contains("降级").all()
    # 正常 0 概率缺失也不抛异常
    empty = MF.filter_signals(sig.iloc[0:0].copy(), d, date=ts, cfg=cfg)
    assert empty["summary"]["n_input"] == 0 and len(empty["filtered"]) == 0


def test_disabled_and_invalid_config_and_exception_degrade_safe():
    d = _momentum_daily(n_days=120, seed=5)
    ts = pd.Timestamp(d["date"].max())
    sig = _signal_frame(ts.strftime("%Y-%m-%d"), ["000001", "000002"], ["买", "卖"])
    # 关闭开关（缺省）
    res_off = MF.filter_signals(sig, d, date=ts, cfg=_cfg_meta(None))
    assert res_off["summary"]["enabled"] is False and res_off["degraded"] is False
    pd.testing.assert_frame_equal(res_off["filtered"], sig)
    assert "未启用" in res_off["summary"]["reason"]
    # 配置非法：filter_signal_frame 兜底保留原信号，不抛异常
    state: dict = {}
    out = MF.filter_signal_frame(sig, d, date=ts, cfg=_cfg_meta({"prob_threshold": 9.9}), state=state)
    assert len(out) == 2 and list(out["code"]) == ["000001", "000002"]
    assert state["degraded"] is True and "配置异常" in state["reason"] or "降级" in state.get("reason", "")
    # 适配层任意异常（monkeypatch walk_forward 抛错）→ 保留原信号 + 标记降级
    import liang.model.meta_label as ML
    orig = ML.walk_forward_meta_label

    def _boom(*a, **k):
        raise RuntimeError("boom for test")

    ML.walk_forward_meta_label = _boom
    try:
        st2: dict = {}
        out2 = MF.filter_signal_frame(sig, d, date=ts, cfg=_cfg_meta({"prob_threshold": 0.5}), state=st2)
    finally:
        ML.walk_forward_meta_label = orig
    assert list(out2["code"]) == ["000001", "000002"]
    assert st2["enabled"] is True and st2["degraded"] is True and "异常降级" in st2["reason"]


def test_generate_signal_default_off_matches_legacy_and_enabled_filters_only_buys():
    d = _momentum_daily(n_days=150, seed=31)
    dates = sorted(pd.to_datetime(d["date"]).unique())
    ts = dates[-1]
    mom = _mom_panel(d)
    score_fn = lambda t: mom.loc[t] if t in mom.index else None  # noqa: E731
    s_today = mom.loc[ts]
    # 持仓：一只在榜内（持有），一只榜外（卖）
    ranked = [c for c in s_today.sort_values(ascending=False).dropna().index]
    holdings = {ranked[0]: {"shares": 100, "holding_type": "core"},
                ranked[-1]: {"shares": 100, "holding_type": "swing"}}

    cfg_off = _cfg_meta({"enabled": False})
    base = SIG.generate_signal(cfg_off, d, ts, scores=s_today, score_fn=score_fn, holdings=holdings, top_k=6)
    state_off: dict = {}
    off2 = SIG.generate_signal(cfg_off, d, ts, scores=s_today, score_fn=score_fn, holdings=holdings,
                               top_k=6, meta_state=state_off)
    pd.testing.assert_frame_equal(base, off2)
    assert state_off["enabled"] is False
    assert set(base["action"]) >= {"买", "持有"}  # 有卖/持有可验证不被误伤

    # 阈值 0.0：所有买入通过 → 行集合与旧行为一致，仅买入 reason 追加说明
    cfg_pass = _cfg_meta({"enabled": True, "prob_threshold": 0.0})
    st_pass: dict = {}
    passed = SIG.generate_signal(cfg_pass, d, ts, scores=s_today, score_fn=score_fn, holdings=holdings,
                                 top_k=6, meta_state=st_pass)
    assert list(passed.columns) == SIG.SIGNAL_COLS
    assert set(passed["code"]) == set(base["code"])
    assert st_pass["enabled"] is True and st_pass["degraded"] is False and st_pass["n_scored"] > 0
    assert st_pass["n_filtered_buy"] == 0
    # 非买入行与旧行为逐字一致
    a = base[base["action"] != "买"].reset_index(drop=True)
    b = passed[passed["action"] != "买"].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)

    # 阈值 0.999：买入被否决，卖出/持有保留
    cfg_veto = _cfg_meta({"enabled": True, "prob_threshold": 0.999})
    st_veto: dict = {}
    vetoed = SIG.generate_signal(cfg_veto, d, ts, scores=s_today, score_fn=score_fn, holdings=holdings,
                                 top_k=6, meta_state=st_veto)
    assert list(vetoed.columns) == SIG.SIGNAL_COLS
    assert "买" not in set(vetoed["action"])
    assert set(vetoed["action"]) <= {"卖", "持有"}
    assert set(vetoed["code"]) == set(base[base["action"] != "买"]["code"])
    assert st_veto["n_filtered_buy"] > 0 and st_veto["n_filtered"] == st_veto["n_filtered_buy"]
    # 写出 CSV/MD 仍只用 SIGNAL_COLS（列兼容）
    assert list(vetoed.columns) == SIG.SIGNAL_COLS

    # 配置非法：generate_signal 安全降级保留原信号行集合
    st_bad: dict = {}
    bad = SIG.generate_signal(_cfg_meta({"enabled": True, "prob_threshold": -3}), d, ts, scores=s_today,
                              score_fn=score_fn, holdings=holdings, top_k=6, meta_state=st_bad)
    assert set(bad["code"]) == set(base["code"])
    assert st_bad["degraded"] is True and st_bad["reason"]


# ---------------------------------------------------------------------------
# auto.daily_run 集成
# ---------------------------------------------------------------------------
def _auto_cfg(tmp: Path, meta: dict | None) -> dict:
    cfg = load_config()
    cfg["_root"] = str(tmp)
    cfg["backtest"].update({"top_k": 6, "top_k_core": 5, "rebalance_days": 5, "initial_cash": 80000, "max_weight": 0.3})
    if "short" in cfg.get("backtest", {}):
        cfg["backtest"]["short"]["enabled"] = False
    cfg["research"].update({"max_new_candidates_per_week": 2, "max_promotions_per_month": 1,
                            "daily_time_limit_min": 120, "experiment_log": "docs/实验记录.md"})
    if meta is not None:
        cfg["signal_engine"] = {"meta_label": {**FAST_META, **meta}}
    return cfg


def test_auto_daily_run_records_meta_filter_summary_and_report(tmp_path):
    d = sources.make_synthetic_daily(n_stocks=24, n_days=260, seed=8)
    ds = pd.Timestamp(d["date"].max()).strftime("%Y-%m-%d")
    cfg = _auto_cfg(tmp_path, {"enabled": True, "prob_threshold": 0.999})
    out = AUTO.daily_run(cfg, date=ds, offline=True, daily=d)
    assert out["ok"] is True, out["stages"]
    mf = out["meta_filter"]
    assert mf["enabled"] is True and mf["degraded"] is False
    for k in ("threshold", "veto_gate", "n_input", "n_buy", "n_scored", "n_kept", "n_filtered",
              "n_filtered_buy", "n_degraded", "n_train", "reason"):
        assert k in mf, k
    assert mf["threshold"] == 0.999 and mf["n_scored"] > 0 and mf["n_train"] and mf["n_train"] > 0
    assert mf["n_filtered_buy"] >= 0
    # 日报包含元标签章节与摘要
    rp = Path(out["report_path"])
    txt = rp.read_text(encoding="utf-8")
    assert "## 元标签信号滤波" in txt and "已启用" in txt and str(mf["n_scored"]) in txt
    assert "阈值" in txt
    # 纯虚拟：台账/报告都在 tmp 下，没有任何真实交易字段
    assert str(rp).startswith(str(tmp_path))
    assert out["paper"] and "error" not in out["paper"], out["paper"]
    # 变量可 JSON 序列化
    import json
    json.dumps(mf, ensure_ascii=False)


def test_auto_daily_run_meta_degrade_marks_alert_and_does_not_block(tmp_path, monkeypatch):
    d = sources.make_synthetic_daily(n_stocks=24, n_days=260, seed=8)
    ds = pd.Timestamp(d["date"].max()).strftime("%Y-%m-%d")
    cfg = _auto_cfg(tmp_path, {"enabled": True, "prob_threshold": 0.55})

    import liang.model.meta_label as ML

    def _boom(*a, **k):
        raise RuntimeError("meta boom")

    monkeypatch.setattr(ML, "walk_forward_meta_label", _boom)
    out = AUTO.daily_run(cfg, date=ds, offline=True, daily=d)
    # 元标签异常降级：信号与后续闭环仍完成
    assert out["ok"] is True, out["stages"]
    mf = out["meta_filter"]
    assert mf["enabled"] is True and mf["degraded"] is True and "异常降级" in mf["reason"]
    assert "META_FILTER_DEGRADED" in out["markers"]
    assert out["stages"]["signal"]["ok"] is True
    assert out["stages"]["paper"]["ok"] is True
    # 告警记录 meta_filter warn
    import liang.alerts as AL
    al = AL.load_alerts(cfg, date=ds)
    assert any(a["category"] == "meta_filter" and a["level"] == "warn" for a in al)
    txt = Path(out["report_path"]).read_text(encoding="utf-8")
    assert "## 元标签信号滤波" in txt and "降级" in txt


def test_auto_daily_run_signal_stage_failure_with_meta_enabled(tmp_path, monkeypatch):
    d = sources.make_synthetic_daily(n_stocks=24, n_days=260, seed=8)
    ds = pd.Timestamp(d["date"].max()).strftime("%Y-%m-%d")
    cfg = _auto_cfg(tmp_path, {"enabled": True, "prob_threshold": 0.55})

    def _boom(*a, **k):
        raise RuntimeError("signal boom")

    monkeypatch.setattr(SIG, "generate_signal", _boom)
    out = AUTO.daily_run(cfg, date=ds, offline=True, daily=d)
    assert out["stages"]["signal"]["ok"] is False
    assert out["meta_filter"]["enabled"] is True and out["meta_filter"]["degraded"] is True
    assert "SIGNAL_FAILED" in out["markers"] and "META_FILTER_DEGRADED" in out["markers"]
    assert out["stages"]["report"]["ok"] is True
    txt = Path(out["report_path"]).read_text(encoding="utf-8")
    assert "降级" in txt or "未启用" in txt
    # 后续虚拟撮合/判决阶段不因元标签降级而中断（至少 stage 有结果）
    assert "paper" in out["stages"] and "forward_verdict" in out["stages"]


def test_auto_daily_run_meta_disabled_report_note(tmp_path):
    d = sources.make_synthetic_daily(n_stocks=24, n_days=260, seed=8)
    ds = pd.Timestamp(d["date"].max()).strftime("%Y-%m-%d")
    cfg = _auto_cfg(tmp_path, None)
    out = AUTO.daily_run(cfg, date=ds, offline=True, daily=d)
    assert out["ok"] is True
    assert out["meta_filter"]["enabled"] is False
    assert "META_FILTER_DEGRADED" not in out["markers"]
    txt = Path(out["report_path"]).read_text(encoding="utf-8")
    assert "## 元标签信号滤波" in txt and "未启用" in txt