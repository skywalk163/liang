"""T-13 组合构建与风控 v1 的单元测试。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang.portfolio import builder as B  # noqa: E402
from liang.portfolio import risk as R  # noqa: E402


def _signals(n_main=30, n_ext=10, n_short=5, seed=0):
    rng = np.random.default_rng(seed)
    codes = [f"{600000 + i:06d}" for i in range(n_main + n_ext)]
    df = pd.DataFrame({"code": codes, "score": rng.normal(size=len(codes)),
                       "is_ext": [False] * n_main + [True] * n_ext,
                       "industry": ["科技"] * (n_main // 2) + ["银行"] * (n_main - n_main // 2) + ["医药"] * n_ext})
    df["holding_type"] = np.where(np.isin(df["industry"], ["银行"]), "core", "swing")
    sh = pd.DataFrame({"code": [f"{300000 + i:06d}" for i in range(n_short)],
                       "score": rng.normal(size=n_short) + 3.0})
    return df, sh


def test_constraints_from_cfg():
    from liang.config import load_config
    c = B.constraints_from_cfg(load_config())
    assert c["max_weight"] == pytest.approx(0.05)
    assert c["ext_max_weight"] == pytest.approx(0.03)
    assert c["ext_max_total"] == pytest.approx(0.20)
    assert c["short_max_total"] == pytest.approx(0.10)
    assert c["top_k"] == 50 and c["top_k_core"] == 40


def test_build_topk_and_caps_respected():
    df, sh = _signals(n_main=60, n_ext=15, n_short=6, seed=1)
    cons = {"top_k": 50, "top_k_core": 40, "max_weight": 0.05, "ext_max_weight": 0.03,
            "ext_max_total": 0.20, "short_max_total": 0.10, "short_max_weight": 0.05,
            "max_turnover": 1.0, "industry_dev": 0.0, "buffer_enter": 1.0, "buffer_exit": 1.0}
    w = B.build_target_weights(df, cons, short_signals=sh)
    assert len(w) > 0
    assert w["weight"].sum() <= 1.0 + 1e-9
    main = w[w["holding_type"] != "short"]
    assert (main["weight"] <= 0.05 + 1e-9).all()
    ext = main[main["pool"] == "ext"]
    assert len(ext) <= 15
    assert (ext["weight"] <= 0.03 + 1e-9).all()
    assert ext["weight"].sum() <= 0.20 + 1e-9
    sh_part = w[w["holding_type"] == "short"]
    assert sh_part["weight"].sum() <= 0.10 + 1e-9
    assert (sh_part["weight"] <= 0.05 + 1e-9).all()
    assert B.constraint_violations(w, cons) == []
    # 选出的主池个数 = min(top_k, 核心+补充候选)
    assert len(main) <= 50


def test_select_topk_buffer():
    scores = {f"{i:06d}": float(1000 - i) for i in range(100)}
    # top_k=10, enter=8, exit=15：老仓 000010/000011 排名超出 enter 但在 exit 内 → 保留；000008/000009 新进被挤掉
    kept = B.select_topk(scores, top_k=10, prev_holdings=["000010", "000011"], buffer_enter=0.8, buffer_exit=1.5)
    assert len(kept) == 10
    assert "000010" in kept and "000011" in kept
    assert "000008" not in kept and "000009" not in kept
    # 老仓 000016 排名超过 exit_k(15) → 不保留，由 000008/000009 补齐
    kept2 = B.select_topk(scores, top_k=10, prev_holdings=["000016"], buffer_enter=0.8, buffer_exit=1.5)
    assert "000016" not in kept2
    assert "000008" in kept2 and "000009" in kept2 and len(kept2) == 10

def test_turnover_limit_cuts_lowest_score_additions():
    old = {f"{500000 + i:06d}": 0.05 for i in range(20)}  # 满仓 20 只
    df = pd.DataFrame({"code": [f"{600000 + i:06d}" for i in range(50)],
                       "score": np.linspace(10, 1, 50)})
    cons = {"top_k": 20, "top_k_core": 20, "max_weight": 0.05, "max_turnover": 0.40,
            "industry_dev": 0.0, "buffer_enter": 1.0, "buffer_exit": 1.0}
    w = B.build_target_weights(df, cons, old_weights=old)
    new_w = dict(zip(w["code"], w["weight"]))
    to = B.turnover_of(new_w, old)
    assert to <= 0.40 + 1e-6
    assert w["weight"].sum() <= 1.0 + 1e-9
    # 卖出 40% + 买入 40% = 换手 40%：保留 60% 老仓（分数相同的缺失分老仓按代码保留），新买入分数最高的 8 只
    added = {c: new_w[c] for c in new_w if c not in old}
    assert len(added) == 8
    assert set(added) == {f"{600000 + i:06d}" for i in range(8)}
    kept_old = sum(v for c, v in new_w.items() if c in old)
    assert kept_old == pytest.approx(0.60, abs=1e-6)
    assert B.constraint_violations(w, cons, old_weights=old) == []

def test_industry_neutral_enforced():
    rng = np.random.default_rng(3)
    bench = {"科技": 0.30, "银行": 0.35, "医药": 0.35}
    rows = []
    for ind, n, bonus in (("科技", 30, 10.0), ("银行", 15, 0.0), ("医药", 15, 0.0)):
        for i in range(n):
            rows.append({"code": f"{(abs(hash(ind)) % 800 + 1) * 100 + i:06d}", "score": bonus + rng.normal(),
                         "industry": ind})
    df = pd.DataFrame(rows).drop_duplicates("code").reset_index(drop=True)
    cons = {"top_k": 30, "top_k_core": 30, "max_weight": 0.05, "max_turnover": 1.0,
            "industry_dev": 0.05, "buffer_enter": 1.0, "buffer_exit": 1.0}
    w_no = B.build_target_weights(df, {**cons, "industry_dev": 0.0}, bench_industry=None)
    assert w_no["weight"].sum() <= 1.0 + 1e-9
    # 不做行业中性时科技权重会远超 0.30+0.05（TopK 全是科技）
    ind_no = B.industry_exposure(dict(zip(w_no["code"], w_no["weight"])), dict(zip(df["code"], df["industry"])))
    assert ind_no["科技"] > 0.5
    w = B.build_target_weights(df, cons, bench_industry=bench)
    wmap = dict(zip(w["code"], w["weight"]))
    dev = B.industry_deviation(wmap, dict(zip(df["code"], df["industry"])), bench)
    for k, d in dev.items():
        assert abs(d) <= 0.05 + 1e-6, f"{k} 偏离 {d}"
    assert B.constraint_violations(w, cons, bench_industry=bench) == []
    rep = B.exposure_report(w, pd.DataFrame({"industry": dict(zip(df["code"], df["industry"]))}), bench)
    assert max(abs(x) for x in rep["industry_deviation"].values()) <= 0.05 + 1e-6


def test_exposure_report_fields():
    meta = pd.DataFrame({
        "industry": ["科技", "银行", "医药", "科技", "银行"],
        "is_ext": [False, False, True, True, False],
        "mktcap": [3e11, 1e10, 3e9, 2e9, 1.2e11],
    }, index=["600001", "600002", "600003", "600004", "600005"])
    w = pd.DataFrame({
        "code": ["600001", "600002", "600003", "600004", "600005", "300001"],
        "weight": [0.25, 0.25, 0.03, 0.02, 0.20, 0.05],
        "holding_type": ["core", "core", "swing", "swing", "core", "short"],
        "pool": ["core", "core", "ext", "ext", "core", "core"],
        "industry": ["科技", "银行", "医药", "科技", "银行", "科技"],
    })
    bench = {"科技": 0.4, "银行": 0.4, "医药": 0.2}
    rep = B.exposure_report(w, meta, bench)
    assert rep["n_positions"] == 6
    assert rep["short_weight"] == pytest.approx(0.05)
    assert rep["main_weight"] == pytest.approx(0.75)
    assert rep["ext_weight"] == pytest.approx(0.05)
    assert rep["total_weight"] == pytest.approx(0.80)
    assert rep["cash_weight"] == pytest.approx(0.20)
    assert rep["industry"]["科技"] == pytest.approx(0.32)
    assert rep["industry_deviation"]["科技"] == pytest.approx(-0.08)
    assert rep["market_cap"]["small"] == pytest.approx(0.05)
    assert rep["market_cap"]["mid"] == pytest.approx(0.25)
    assert rep["market_cap"]["large"] == pytest.approx(0.45)
    assert rep["market_cap"]["unknown"] == pytest.approx(0.05)


def test_violations_detect_injection():
    df, sh = _signals(n_main=30, n_ext=10, n_short=5, seed=7)
    cons = {"top_k": 50, "top_k_core": 40, "max_weight": 0.05, "ext_max_weight": 0.03,
            "ext_max_total": 0.20, "short_max_total": 0.10, "max_turnover": 1.0, "industry_dev": 0.0,
            "buffer_enter": 1.0, "buffer_exit": 1.0}
    w = B.build_target_weights(df, cons, short_signals=sh)
    assert B.constraint_violations(w, cons) == []
    bad = w.copy()
    mi = bad.index[bad["holding_type"] != "short"][0]
    bad.loc[mi, "weight"] = 0.12
    v = B.constraint_violations(bad, cons)
    assert any("单票上限" in x for x in v)
    bad2 = w.copy()
    m = bad2["holding_type"] == "short"
    bad2.loc[m, "weight"] = 0.08
    v2 = B.constraint_violations(bad2, cons)
    assert any("短线合计" in x for x in v2)


def test_circuit_breaker_half_stop_cooldown_and_reset():
    br = R.DrawdownCircuitBreaker(half=0.10, stop=0.15, cooldown_days=5)
    eq = [100.0, 105.0, 94.0,   # 回撤 10.48% → half
          89.0,                 # 回撤 15.24% → stop
          89.0, 89.0, 89.0, 89.0,  # 停机期内
          89.0,                 # 停机期后（正常，但回撤仍大不重复触发）
          120.0,                # 创新高：重置 stop
          105.0,                # 回撤 12.5% → 再次 half
          100.0]                # 回撤 16.7% → 再次 stop
    acts = [br.step(float(x)) for x in eq]
    assert acts[0] == "normal" and acts[1] == "normal"
    assert acts[2] == "half"
    assert acts[3] == "stop"
    assert acts[4:8] == ["cooldown"] * 4
    assert acts[8] == "normal"
    assert acts[9] == "normal"
    assert acts[10] == "half"
    assert acts[11] == "stop"
    df = br.frame()
    assert list(df.columns) == ["date", "equity", "peak", "drawdown", "action", "daily_drop_alert", "daily_drop", "cooldown_left"]
    # 单日跌幅告警：120 → 105 跌 12.5% ≥ 3%
    assert bool(df["daily_drop_alert"].iloc[10]) is True
    assert R.daily_drop_alert(100.0, 98.0, 0.03)["alert"] is False
    assert R.daily_drop_alert(100.0, 95.0, 0.03)["alert"] is True


def test_risk_check_series_and_cfg():
    dates = pd.bdate_range("2024-01-02", periods=12)
    eq = pd.Series([100, 101, 102, 90, 86, 86, 86, 86, 86, 86, 86, 86], index=dates, dtype=float)
    df = R.risk_check_series(eq)
    assert len(df) == 12
    assert "half" in set(df["action"]) and "stop" in set(df["action"])
    assert (df.loc[df["action"] == "stop", "drawdown"] >= 0.15 - 1e-9).all()
    cfg = {"risk": {"drawdown_half": 0.05, "drawdown_stop": 0.08, "cooldown_days": 2}}
    br = R.DrawdownCircuitBreaker(cfg)
    assert br.half == 0.05 and br.stop == 0.08 and br.cooldown_days == 2
    br2 = R.DrawdownCircuitBreaker(cfg)
    br2.step(100.0)
    assert br2.step(93.0) == "half"  # 回撤 7%：≥5% 且 <8%
    assert br2.step(91.0) == "stop"  # 回撤 9%：≥8%