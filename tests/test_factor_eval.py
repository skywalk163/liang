"""T-10 标签、因子评价与 S1/S2 基线 的单元测试。"""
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
from liang.factors import evaluate as E  # noqa: E402
from liang.factors import expr as F  # noqa: E402
from liang.factors import labels as L  # noqa: E402
from liang.factors import library as LIB  # noqa: E402
from liang.strategies import baselines as B  # noqa: E402


def _small_daily(n_codes: int = 3, n_days: int = 8, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    codes = [f"00000{i+1}" for i in range(n_codes)]
    rows = []
    for c in codes:
        px = 10.0 * np.cumprod(1.0 + rng.normal(0.0, 0.02, size=n_days))
        for i, d in enumerate(dates):
            rows.append({"date": d, "code": c, "open": px[i] * 0.99, "high": px[i] * 1.02,
                         "low": px[i] * 0.98, "close": px[i],
                         "pre_close": px[i - 1] if i else px[i], "volume": 1e6, "amount": 1e7,
                         "turnover": 0.01, "adj_factor": 1.0, "is_st": False})
    return pd.DataFrame(rows)


def _cfg() -> dict:
    cfg = load_config()
    cfg["backtest"].update({"top_k": 8, "top_k_core": 6, "rebalance_days": 5, "initial_cash": 80000,
                            "max_weight": 0.25, "buffer_enter": 0.8, "buffer_exit": 1.5})
    cfg["backtest"]["short"]["enabled"] = False
    return cfg


# ---------------------------------------------------------------------------
# 标签
# ---------------------------------------------------------------------------
def test_forward_return_and_excess_labels():
    daily = _small_daily(n_codes=4, n_days=10, seed=3)
    fwd1 = L.forward_return(daily, horizon=1)
    c = daily.pivot_table(index="date", columns="code", values="close").sort_index()
    pd.testing.assert_frame_equal(fwd1.iloc[:-1], (c.shift(-1) / c - 1.0).iloc[:-1], check_names=False)
    assert fwd1.iloc[-1].isna().all(), "最后 1 行未来收益应为 NaN（标签不可得）"
    fwd5 = L.forward_return(daily, horizon=5)
    d0 = c.index[0]
    assert fwd5.loc[d0, "000001"] == pytest.approx(c["000001"].iloc[5] / c["000001"].iloc[0] - 1.0)
    assert fwd5.iloc[-5:].isna().all().all()

    # 无 benchmark：ex 为横截面去均值
    lab = L.build_labels(daily, horizons=(1, 5))
    assert set(lab) == {"fwd_1", "ex_1", "fwd_5", "ex_5"}
    row = lab["ex_1"].iloc[0].dropna()
    assert row.mean() == pytest.approx(0.0, abs=1e-12)

    # 有 benchmark：ex = fwd - 指数未来收益
    bench = pd.Series(c.mean(axis=1) * 1.1, index=c.index)
    lab_b = L.build_labels(daily, horizons=(3,), benchmark=bench)
    b_fwd = bench.shift(-3) / bench - 1.0
    exp = lab_b["fwd_3"].sub(b_fwd, axis=0)
    pd.testing.assert_frame_equal(lab_b["ex_3"], exp, check_names=False)

    ll = L.labels_long(daily, horizons=(1, 5))
    assert {"date", "code", "fwd_1", "ex_1", "fwd_5", "ex_5"} == set(ll.columns)
    assert len(ll) == 4 * 10


# ---------------------------------------------------------------------------
# 因子评价
# ---------------------------------------------------------------------------
def test_rank_ic_matches_manual_spearman_and_quantile_consistency():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2024-01-02", periods=30)
    codes = [f"{i:06d}" for i in range(20)]
    fac = pd.DataFrame(rng.normal(size=(30, 20)), index=dates, columns=codes)
    lab = pd.DataFrame(rng.normal(size=(30, 20)), index=dates, columns=codes)
    ic = E.rank_ic(fac, lab)
    for d in dates[:5]:
        exp = fac.loc[d].corr(lab.loc[d], method="spearman")
        assert ic.loc[d] == pytest.approx(exp, abs=1e-9)

    # 完美因子：IC=1，单调性>0.9，头部年化 > 底部年化
    perfect = lab.copy()
    out = E.evaluate_factor(perfect, lab, horizon=5, rebalance=1, n_groups=5)
    assert out["mean_ic"] == pytest.approx(1.0, abs=1e-9)
    assert out["monotonicity"] > 0.9
    hands = pd.Series([0, 0, 0, 0, 0], dtype=float)
    assert out["top_annual"] >= out["bottom_annual"]
    # 反向因子：IC=-1，单调性<-0.9
    out_neg = E.evaluate_factor(-perfect, lab, horizon=5, rebalance=1)
    assert out_neg["mean_ic"] == pytest.approx(-1.0, abs=1e-9)
    assert out_neg["monotonicity"] < -0.9

    # 分层收益：按 factor 分档，高分组均值 > 低分组
    f = pd.DataFrame(np.tile(np.arange(20.0), (30, 1)), index=dates, columns=codes)
    y = pd.DataFrame(np.tile(np.arange(20.0), (30, 1)), index=dates, columns=codes)
    q = E.quantile_returns(f, y, n_groups=5)
    assert q.iloc[0].is_monotonic_increasing
    # 换手：因子每天完全换一批时换手=1；不变时=0
    f_static = pd.DataFrame(np.tile(np.arange(20.0), (30, 1)), index=dates, columns=codes)
    assert E.quantile_turnover(f_static, n_groups=5, rebalance=1) == pytest.approx(0.0)
    f_flip = pd.DataFrame(np.where(np.arange(30)[:, None] % 2 == 0, 1.0, -1.0) * np.tile(np.arange(20.0), (30, 1)),
                          index=dates, columns=codes)
    assert E.quantile_turnover(f_flip, n_groups=5, rebalance=1) == pytest.approx(1.0)


def test_ic_decay_and_full_factor_eval(tmp_path):
    daily = sources.make_synthetic_daily(n_stocks=30, n_days=260, seed=9)
    cfg = _cfg()
    cfg["_root"] = str(tmp_path)
    ev, rp = E.full_factor_eval(cfg, daily, horizon=5, rebalance=5)
    assert rp.exists() and "因子评价报告" in rp.read_text(encoding="utf-8")
    assert len(ev) == len(LIB.LIBRARY)
    for col in ("factor", "mean_ic", "icir", "monotonicity", "top_annual", "long_short_annual", "turnover", "net_top_annual"):
        assert col in ev.columns
    assert ev["mean_ic"].notna().all() and ev["turnover"].notna().all()
    # 确定性：同输入同结果
    ev2, _ = E.full_factor_eval(cfg, daily, horizon=5, rebalance=5, out_path=tmp_path / "again.md")
    pd.testing.assert_frame_equal(ev, ev2)

    # IC 衰减
    panel = F.to_panel(daily)
    w = LIB.compute_all(panel, names=["rev_20"], orient=True)["rev_20"]
    dec = E.ic_decay(w, daily, horizons=(1, 5, 10))
    assert list(dec["horizon"]) == [1, 5, 10] and dec["mean_ic"].notna().all()


# ---------------------------------------------------------------------------
# S1 / S2 基线
# ---------------------------------------------------------------------------
def test_s2_scores_no_lookahead_under_future_perturbation():
    daily = sources.make_synthetic_daily(n_stocks=16, n_days=160, seed=4)
    dates = sorted(pd.to_datetime(daily["date"].unique()))
    cut = dates[110]
    a = B.compute_s2_scores(daily, names=["rev_20", "vol_20", "turnover_mean_20"], horizon=5, window=60)
    d2 = daily.copy()
    d2["date"] = pd.to_datetime(d2["date"])
    mask = d2["date"] > cut
    rng = np.random.default_rng(1)
    for col in ("open", "high", "low", "close", "pre_close", "volume", "amount", "turnover"):
        d2.loc[mask, col] = d2.loc[mask, col] * (1.0 + rng.normal(0, 0.03, size=int(mask.sum())))
    b = B.compute_s2_scores(d2, names=["rev_20", "vol_20", "turnover_mean_20"], horizon=5, window=60)
    pd.testing.assert_frame_equal(a.loc[:cut], b.loc[:cut], check_exact=False, rtol=1e-9, atol=1e-9)


def test_s1_s2_backtest_smoke_and_determinism(tmp_path):
    daily = sources.make_synthetic_daily(n_stocks=24, n_days=260, seed=13)
    cfg = _cfg()
    cfg["_root"] = str(tmp_path)
    bench = B.get_benchmark(cfg, daily)
    s1 = B.run_s1(cfg, daily, benchmark=bench, report=True)
    assert set(s1) == {"rev_20", "turnover_mean_20", "vol_20"}
    for nm, d in s1.items():
        res = d["result"]
        assert len(res.equity) > 100 and res.final_equity > 0
        assert d["report"] is not None and Path(d["report"]).exists()
        assert "annual_return" in d["summary"]
    s2_eq = B.run_s2(cfg, daily, equal_weight=True, benchmark=bench, report=True)
    assert Path(s2_eq["report"]).exists()
    s2_icir = B.run_s2(cfg, daily, equal_weight=False, benchmark=bench, report=True, window=60)
    assert len(s2_icir["result"].equity) == len(s2_eq["result"].equity)
    # 确定性：同种子同结果
    s2_again = B.run_s2(cfg, daily, equal_weight=False, benchmark=bench, report=False, window=60)
    assert s2_again["summary"]["final_equity"] == pytest.approx(s2_icir["summary"]["final_equity"])


def test_cli_backtest_s1_offline(tmp_path):
    import os
    import subprocess

    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "utf-8",
           "LIANG_HOME": str(tmp_path)}
    r = subprocess.run([sys.executable, "-m", "liang", "--home", str(tmp_path),
                        "backtest", "--strategy", "s1", "--offline"],
                       cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    assert r.returncode == 0, r.stderr
    assert "S1 rev_20" in r.stdout and "S1 vol_20" in r.stdout
    reports = list((tmp_path / "outputs" / "reports").glob("backtest_s1_*.html"))
    assert reports, "未生成 S1 HTML 报告"