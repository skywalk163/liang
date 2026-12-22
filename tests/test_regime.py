"""T-19 市场状态识别与策略×状态绩效矩阵 单元测试。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang.config import load_config  # noqa: E402
from liang.data import sources  # noqa: E402
from liang.regime import detector as DET  # noqa: E402
from liang.regime import matrix as MX  # noqa: E402


def _cfg(tmp: Path) -> dict:
    cfg = load_config()
    cfg["_root"] = str(tmp)
    cfg["backtest"].update({"top_k": 6, "top_k_core": 4, "rebalance_days": 5, "initial_cash": 80000,
                            "max_weight": 0.3})
    cfg["backtest"]["short"]["enabled"] = False
    return cfg


def _daily(n=260, seed=9):
    return sources.make_synthetic_daily(n_stocks=20, n_days=n, seed=seed)


def _bench_path(n=200):
    """先涨 100 天再跌 100 天。"""
    up = 100.0 * (1.003 ** np.arange(100))
    down = up[-1] * (0.99 ** np.arange(1, n - 99))
    return pd.Series(np.concatenate([up, down]),
                     index=pd.bdate_range("2023-01-03", periods=n))


def test_hysteresis_requires_consecutive_confirm_days():
    idx = pd.bdate_range("2024-01-02", periods=39)
    raw = pd.Series(list(["bull"] * 20) + list(["bear"] * 4) + list(["bull"] * 5) + list(["bear"] * 10), index=idx)
    conf, events = DET.hysteresis(raw, confirm_days=5)
    # 4 天的 bear 不触发切换（不频繁翻转）
    assert conf.iloc[19] == "bull" and conf.iloc[23] == "bull"
    # 第二次连续 5 天 bear（index 29..33）→ 第 5 天（index 33）确认切换
    assert conf.iloc[32] == "bull" and conf.iloc[33] == "bear"
    assert len(events) == 1
    assert events[0]["from"] == "bull" and events[0]["to"] == "bear" and events[0]["date"] == idx[33]
    # 单日跳变不切换
    raw2 = pd.Series(["range"] * 10 + ["bull"] * 1 + ["range"] * 10, index=idx[:21])
    conf2, ev2 = DET.hysteresis(raw2, confirm_days=5)
    assert set(conf2) == {"range"} and ev2 == []


def _first_confirmed_switch_to_bear(tab: pd.DataFrame) -> str | None:
    raw_bear = (tab["close"] < tab["ma20"]) & (tab["ma20"] < tab["ma60"]) & (tab["ma20_slope"] < 0)
    vals = raw_bear.fillna(False).values
    conf = tab["trend"].values
    run = 0
    first_bear_idx = None
    for i, v in enumerate(vals):
        if v:
            run += 1
        else:
            run = 0
        if conf[i] == "bear" and first_bear_idx is None:
            first_bear_idx = i
    first_raw_bear = int(np.argmax(vals)) if vals.any() else None
    return first_bear_idx, first_raw_bear


def test_detect_regime_trend_switch_and_hysteresis_in_series():
    daily = _daily()
    dates = sorted(pd.to_datetime(daily["date"]).dt.normalize().unique())
    bench = _bench_path(len(dates))
    bench.index = dates
    tab = DET.detect_regime(daily, benchmark=bench, cfg={"regime": {"confirm_days": 5, "breadth_lookback": 10}},
                            bench300=bench, bench1000=bench * 0.9)
    assert list(tab.columns) == DET.REGIME_COLS
    assert set(tab["trend"]).issubset({"bull", "bear", "range"})
    assert set(tab["vol_state"]).issubset({"low", "mid", "high"})
    assert set(tab["style"]).issubset({"large", "small", "balanced"})
    assert set(tab["breadth"]).issubset({"warm", "cold"})
    # 上涨段后段为 bull，下跌段末尾为 bear
    assert tab["trend"].iloc[85] == "bull"
    assert tab["trend"].iloc[-1] == "bear"
    fb, frb = _first_confirmed_switch_to_bear(tab)
    assert fb is not None and frb is not None
    assert fb > frb  # 确认滞后于原始信号（滞回生效）
    assert tab["label"].iloc[-1] == "|".join([tab["trend"].iloc[-1], tab["vol_state"].iloc[-1],
                                              tab["style"].iloc[-1], tab["breadth"].iloc[-1]])


def test_detect_regime_causal_no_lookahead():
    daily = _daily(n=220, seed=4)
    full = DET.detect_regime(daily, cfg={"regime": {"confirm_days": 5, "breadth_lookback": 10}})
    cut = 150
    trunc = daily[pd.to_datetime(daily["date"]).dt.normalize() <= pd.to_datetime(full["date"].iloc[cut])]
    part = DET.detect_regime(trunc, cfg={"regime": {"confirm_days": 5, "breadth_lookback": 10}})
    a = full.iloc[: len(part)].reset_index(drop=True)
    b = part.reset_index(drop=True)
    assert len(b) == cut + 1
    for c in ["trend", "vol_state", "style", "breadth", "label", "close", "ma20", "ma60", "vol20", "up_ratio_ma"]:
        pd.testing.assert_series_equal(a[c], b[c], check_names=False)


def test_save_regime_files(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily(n=120, seed=2)
    tab = DET.detect_regime(daily, cfg=cfg)
    info = DET.save_regime(cfg, tab)
    d = tmp_path / "data" / "regime"
    assert (d / "regime_all.parquet").exists()
    assert (d / "regime_events.parquet").exists()
    assert (d / f"{tab['date'].iloc[0]}.parquet").exists()
    assert (d / f"{tab['date'].iloc[-1]}.parquet").exists()
    all_df = pd.read_parquet(d / "regime_all.parquet")
    assert len(all_df) == len(tab) == info["n_days"]
    ev = pd.read_parquet(d / "regime_events.parquet")
    assert list(ev.columns) == ["date", "component", "from", "to"]
    loaded = DET.load_regime(cfg)
    assert len(loaded) == len(tab) and "label" in loaded.columns


def test_strategy_regime_matrix_manual():
    dates = pd.bdate_range("2023-01-02", periods=120)
    ex = pd.DataFrame({
        "A": [0.001] * 70 + [-0.002] * 50,
        "B": [-0.0005] * 30 + [0.0008] * 90,
    }, index=dates)
    regime_df = pd.DataFrame({"date": dates, "label": ["X"] * 70 + ["Y"] * 50})
    mat = MX.strategy_regime_matrix(ex, regime_df, min_days=60)
    assert list(mat.columns) == ["strategy_id", "regime", "days", "annual_excess", "total_excess",
                                 "max_drawdown", "win_rate", "sufficient", "status"]
    r = mat[(mat["strategy_id"] == "A") & (mat["regime"] == "X")].iloc[0]
    assert r["days"] == 70 and bool(r["sufficient"]) and r["status"] == "ok"
    assert r["annual_excess"] == pytest.approx(0.001 * 252, rel=1e-9)
    assert r["win_rate"] == pytest.approx(1.0)
    assert r["max_drawdown"] == pytest.approx(0.0, abs=1e-9)
    r2 = mat[(mat["strategy_id"] == "A") & (mat["regime"] == "Y")].iloc[0]
    assert r2["days"] == 50 and bool(r2["sufficient"]) is False and r2["status"] == "insufficient"
    assert r2["win_rate"] == pytest.approx(0.0) and r2["max_drawdown"] > 0
    r3 = mat[(mat["strategy_id"] == "B") & (mat["regime"] == "X")].iloc[0]
    assert r3["days"] == 70 and r3["status"] == "ok"
    r4 = mat[(mat["strategy_id"] == "B") & (mat["regime"] == "Y")].iloc[0]
    assert r4["days"] == 50 and r4["status"] == "insufficient" and r4["annual_excess"] > 0


def test_regime_multiplier_and_dynamic_weights():
    mat = pd.DataFrame([
        {"strategy_id": "s1", "regime": "bull|low|large|warm", "days": 80, "annual_excess": 0.1, "total_excess": 0.03,
         "max_drawdown": 0.02, "win_rate": 0.55, "sufficient": True, "status": "ok"},
        {"strategy_id": "s2", "regime": "bull|low|large|warm", "days": 20, "annual_excess": 0.0, "total_excess": 0.0,
         "max_drawdown": 0.05, "win_rate": 0.5, "sufficient": False, "status": "insufficient"},
    ])
    # 匹配且样本充足 → 1.0
    assert MX.regime_multiplier("s1", "bull|low|large|warm", mat, applicable={"bull"})[0] == pytest.approx(1.0)
    # 样本不足 → 不参与加权判断（乘数 1.0）
    assert MX.regime_multiplier("s2", "bull|low|large|warm", mat, applicable={"bull"}) == (1.0, "insufficient")
    # 不匹配（s1 只适用 bull，当前 bear）→ 0.5
    m, why = MX.regime_multiplier("s1", "bear|high|small|cold", mat, applicable={"bull"})
    assert m == pytest.approx(0.5) and why == "mismatch"
    # dynamic_weights：s1、s2 均不适用当前状态 → 各 ×0.5 = 0.25
    w = MX.dynamic_weights({"s1": 0.5, "s2": 0.5}, "bear|high|small|cold", mat, applicable={"s1": {"bull"}, "s2": {"bull"}})
    assert w["s1"] == pytest.approx(0.25) and w["s2"] == pytest.approx(0.25)
    # 总仓位上限：cap=0.6 → 等比缩到 0.6
    w2 = MX.dynamic_weights({"s1": 0.5, "s2": 0.5}, "bear|high|small|cold", mat,
                            applicable={"s1": {"bull"}, "s2": {"bear"}}, total_cap=0.6)
    assert abs(sum(w2.values()) - 0.6) < 1e-9
    assert w2["s1"] == pytest.approx(0.2) and w2["s2"] == pytest.approx(0.4)


def test_adaptive_backtest_vs_static(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily(n=200, seed=11)
    codes = sorted(daily["code"].astype(str).str.zfill(6).unique())
    rng = np.random.default_rng(7)
    tables = [rng.normal(size=(60, len(codes))) for _ in range(2)]

    def mk(tab):
        return lambda d: pd.Series(tab[abs(hash(str(pd.Timestamp(d).normalize().date()))) % 60], index=codes)

    fns = {"mom": mk(tables[0]), "rev": mk(tables[1])}
    dates = sorted(pd.to_datetime(daily["date"]).dt.normalize().unique())
    # 前半段牛市状态、后半段熊市状态
    lab = ["bull|low|large|warm"] * (len(dates) // 2) + ["bear|high|small|cold"] * (len(dates) - len(dates) // 2)
    regime_df = pd.DataFrame({"date": dates, "trend": [x.split("|")[0] for x in lab], "vol_state": [x.split("|")[1] for x in lab],
                              "style": [x.split("|")[2] for x in lab], "breadth": [x.split("|")[3] for x in lab],
                              "label": lab})
    out = MX.adaptive_backtest(cfg, daily, fns, regime_df=regime_df, base_weights={"mom": 0.5, "rev": 0.5},
                               applicable={"mom": {"bull"}, "rev": {"bear"}}, start=str(dates[70].date()),
                               end=str(dates[-1].date()), min_days=20)
    assert {"adaptive", "adaptive_summary", "static", "static_summary", "weights_timeline", "matrix"} <= set(out)
    for sm in (out["adaptive_summary"], out["static_summary"]):
        assert np.isfinite(sm["annual_return"]) and np.isfinite(sm["excess_annual"])
    tl = out["weights_timeline"]
    assert len(tl) > 0
    assert list(tl.columns[:3]) == ["date", "w_mom", "w_rev"]
    wsum = tl["w_mom"] + tl["w_rev"]
    assert (wsum <= 1.0 + 1e-9).all()
    # 可复现
    out2 = MX.adaptive_backtest(cfg, daily, fns, regime_df=regime_df, base_weights={"mom": 0.5, "rev": 0.5},
                                applicable={"mom": {"bull"}, "rev": {"bear"}}, start=str(dates[70].date()),
                                end=str(dates[-1].date()), min_days=20)
    assert out2["adaptive_summary"]["annual_return"] == pytest.approx(out["adaptive_summary"]["annual_return"], rel=1e-12)
    assert out2["static_summary"]["annual_return"] == pytest.approx(out["static_summary"]["annual_return"], rel=1e-12)