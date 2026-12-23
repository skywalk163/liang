"""T-14 多策略叠加、压力测试与容量估算 的单元测试。"""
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
from liang.portfolio import capacity as CAP  # noqa: E402
from liang.portfolio import overlay as OV  # noqa: E402
from liang.portfolio import stress as ST  # noqa: E402


def _cfg(tmp: Path) -> dict:
    cfg = load_config()
    cfg["_root"] = str(tmp)
    cfg["backtest"].update({"top_k": 8, "top_k_core": 5, "rebalance_days": 5, "initial_cash": 80000,
                            "max_weight": 0.25, "buffer_enter": 0.8, "buffer_exit": 1.5})
    cfg["backtest"]["short"].update({"enabled": True, "max_total_weight": 0.10, "top_k": 3})
    return cfg


def _daily():
    return sources.make_synthetic_daily(n_stocks=30, n_days=240, seed=5)


def _fake_score_fn(codes, seed):
    rng = np.random.default_rng(seed)
    table = rng.normal(size=(60, len(codes)))

    def fn(d):
        i = abs(hash(str(pd.Timestamp(d).normalize().date()))) % 60
        return pd.Series(table[i], index=codes)

    return fn


def test_standardize_and_combine_scores():
    s = pd.Series({"000001": 1.0, "000002": 2.0, "000003": 3.0})
    z = OV.standardize_scores(s)
    assert abs(z.mean()) < 1e-9 and abs(z.std(ddof=0) - 1.0) < 1e-9
    assert OV.standardize_scores(pd.Series({"000001": 5.0, "000002": 5.0})).eq(0.0).all()
    a = lambda d: pd.Series({"000001": 1.0, "000002": 2.0, "000003": 3.0})
    b = lambda d: pd.Series({"000001": 3.0, "000002": 2.0, "000003": 1.0})
    comb = OV.combine_score_fns({"a": a, "b": b}, {"a": 0.7, "b": 0.3})
    got = comb("2024-01-02")
    exp = 0.7 * OV.standardize_scores(a(None)) + 0.3 * OV.standardize_scores(b(None))
    assert np.allclose(got.sort_index().values, exp.sort_index().values)
    # 全部子策略返回空 → 空 Series
    assert len(OV.combine_score_fns({"x": lambda d: pd.Series(dtype=float)})(None)) == 0


def test_icir_weights_and_ensemble_backtest(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily()
    codes = sorted(daily["code"].astype(str).str.zfill(6).unique())
    fns = {"core": _fake_score_fn(codes, 11), "swing": _fake_score_fn(codes, 22),
           "short": _fake_score_fn(codes, 33)}
    # ICIR 权重：非负、归一
    w = OV.compute_icir_weights(fns, daily, horizon=5, lookback=60)
    assert len(w) == 3 and (w >= 0).all() and abs(w.sum() - 1.0) < 1e-9
    # 等权合成回测
    out = OV.ensemble_backtest(cfg, daily, score_fns=fns, weights="equal",
                               start="2023-06-01", end="2024-01-15")
    assert set(out) >= {"ensemble", "summary", "subs", "weights", "short", "short_enabled", "corr", "beats_all_subs"}
    assert abs(sum(out["weights"].values()) - 1.0) < 1e-9
    assert all(abs(v - 1 / 3) < 1e-9 for v in out["weights"].values())
    for k in ("core", "swing", "short"):
        assert k in out["subs"]
        sm = out["subs"][k]["summary"]
        assert "annual_return" in sm and "excess_annual" in sm
        assert np.isfinite(sm["annual_return"])
    assert "annual_return" in out["summary"] and np.isfinite(out["summary"]["annual_return"])
    assert isinstance(out["short_enabled"], bool)
    assert out["short_enabled"] == out["short"]["enabled"]
    assert "annual_return_after_cost" in out["short"]
    assert isinstance(out["beats_all_subs"], bool)
    assert "ensemble" in out["corr"].columns and abs(out["corr"].loc["ensemble", "ensemble"] - 1.0) < 1e-9
    # ICIR 加权（用 start 之前的历史 IC 定权，不含未来）
    out2 = OV.ensemble_backtest(cfg, daily, score_fns=fns, weights="icir", ic_lookback=60,
                                start="2023-06-01", end="2024-01-15")
    assert abs(sum(out2["weights"].values()) - 1.0) < 1e-9
    assert all(v >= 0 for v in out2["weights"].values())


def test_hold_period_distribution():
    trades = pd.DataFrame({
        "hold_days": [1, 3, 10, 25, 2],
        "pnl": [10.0, -5.0, 20.0, 30.0, -2.0],
    })
    tab = OV.hold_period_distribution(trades)
    assert list(tab["bucket"]) == ["1日", "2-5日", "6-20日", "20日以上"]
    assert list(tab["trades"]) == [1, 2, 1, 1]
    assert abs(tab["pct"].sum() - 1.0) < 1e-12
    assert tab.loc[tab["bucket"] == "2-5日", "pnl"].iloc[0] == pytest.approx(-7.0)
    assert tab.loc[tab["bucket"] == "20日以上", "pnl_share"].iloc[0] == pytest.approx(30.0 / 53.0)
    # 空 trades
    assert OV.hold_period_distribution(pd.DataFrame(columns=["hold_days", "pnl"])).empty


def test_hold_period_distribution_excludes_buys():
    trades = pd.DataFrame({
        "side": ["buy", "buy", "sell", "sell", "sell"],
        "hold_days": [0, 0, 1, 3, 25],
        "pnl": [np.nan, np.nan, 10.0, -5.0, 30.0],
    })
    tab = OV.hold_period_distribution(trades)
    assert list(tab["trades"]) == [1, 1, 0, 1]
    assert tab["trades"].sum() == 3
    assert tab["pct"].sum() == pytest.approx(1.0)
    assert tab.loc[tab["bucket"] == "1日", "pnl"].iloc[0] == pytest.approx(10.0)
    assert tab.loc[tab["bucket"] == "2-5日", "pnl"].iloc[0] == pytest.approx(-5.0)
    assert tab.loc[tab["bucket"] == "20日以上", "pnl_share"].iloc[0] == pytest.approx(30.0 / 35.0)
    # 仅买入 → 空表
    only_buy = pd.DataFrame({"side": ["buy", "buy"], "hold_days": [0, 0], "pnl": [np.nan, np.nan]})
    assert OV.hold_period_distribution(only_buy).empty


def test_stress_test_windows_and_report(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily()
    codes = sorted(daily["code"].astype(str).str.zfill(6).unique())
    fn = _fake_score_fn(codes, 7)
    tab, summary = ST.stress_test(cfg, daily, fn)
    assert len(tab) == 4
    assert set(tab["status"]).issubset({"已回测", "数据未覆盖"})
    # 合成数据 2023-01 起 240 交易日 ≈ 到 2023-12，2024-01-01 只可能部分覆盖；至少不报错
    covered = tab[tab["status"] == "已回测"]
    for _, r in covered.iterrows():
        assert np.isfinite(r["strategy_return"]) and np.isfinite(r["max_drawdown"])
        assert r["passed"] == (r["max_drawdown"] < 0.25)
    assert summary["n_windows"] == 4 and summary["n_covered"] == len(covered)
    # 自定义窗口：确保覆盖逻辑和回撤阈值判定
    mid = str(pd.to_datetime(daily["date"]).dt.strftime("%Y-%m-%d").iloc[60])
    end = str(pd.to_datetime(daily["date"]).dt.strftime("%Y-%m-%d").iloc[200])
    tab2, sum2 = ST.stress_test(cfg, daily, fn, windows=[{"name": "自造区间", "start": mid, "end": end},
                                                          {"name": "无数据区间", "start": "2015-06-01", "end": "2015-09-30"}])
    assert tab2["status"].tolist() == ["已回测", "数据未覆盖"]
    rp = tmp_path / "outputs" / "stress.md"
    ST.stress_report(tab2, sum2, rp)
    text = rp.read_text(encoding="utf-8")
    assert "压力测试报告" in text and "自造区间" in text and "数据未覆盖" in text


def test_capacity_estimate_and_report(tmp_path):
    daily = _daily()
    codes = sorted(daily["code"].astype(str).str.zfill(6).unique())[:10]
    w = {c: 0.1 for c in codes}
    est = CAP.estimate_capacity(daily, weights=w, window=20, adv_pct=0.05)
    adv = CAP.latest_adv(daily, window=20)
    exp_cap = min(0.05 * adv[c] / 0.1 for c in codes)
    assert est["capacity"] == pytest.approx(exp_cap, rel=1e-9)
    assert est["binding_code"] == min(codes, key=lambda c: adv[c])
    t = est["tiers"]
    assert list(t["capital"]) == [80_000.0, 500_000.0, 3_000_000.0]
    assert t["est_impact_bps"].is_monotonic_increasing
    assert t["days_to_build"].is_monotonic_increasing
    assert t["capacity_utilization"].is_monotonic_increasing
    assert (t["est_impact_bps"].iloc[0] > 0)
    # 报告
    rp = tmp_path / "outputs" / "capacity.md"
    est2, p = CAP.capacity_report(None, daily, path=rp, top_n=15)
    assert p is not None and rp.exists()
    text = rp.read_text(encoding="utf-8")
    assert "容量估算报告" in text and "可承载资金上限" in text and "8 万" in text
    assert est2["n_holdings"] == 15