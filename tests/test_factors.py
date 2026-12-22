"""T-09 因子表达式引擎与因子库 v0 的单元测试。"""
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
from liang.factors import expr as F  # noqa: E402
from liang.factors import library as L  # noqa: E402


# ---------------------------------------------------------------------------
# 小面板辅助
# ---------------------------------------------------------------------------
def _small_panel() -> dict[str, pd.DataFrame]:
    dates = pd.bdate_range("2024-01-02", periods=6)
    codes = ["000001", "600000", "300750"]
    close = pd.DataFrame(
        [[10.0, 20.0, 5.0], [11.0, 19.0, 5.5], [12.0, 18.0, 6.0],
         [11.0, 21.0, 6.5], [13.0, 20.0, 7.0], [14.0, 22.0, 6.0]],
        index=dates, columns=codes)
    volume = close * 100.0
    amount = close * volume
    return {
        "open": close.shift(1).fillna(close.iloc[0]),
        "high": close * 1.02, "low": close * 0.98, "close": close,
        "pre_close": close.shift(1).fillna(close.iloc[0]), "volume": volume,
        "amount": amount, "turnover": volume / 1e6, "adj_factor": close * 0 + 1.0,
    }


def _synthetic_panel(n_stocks: int = 24, n_days: int = 300, seed: int = 7):
    daily = sources.make_synthetic_daily(n_stocks=n_stocks, n_days=n_days, seed=seed)
    return daily, F.to_panel(daily)


# ---------------------------------------------------------------------------
# 表达式引擎
# ---------------------------------------------------------------------------
def test_expr_basic_ops_match_manual():
    p = _small_panel()
    c = p["close"]
    # ts_mean / pct / 算术
    v = F.eval_expr("ts_mean(close, 2)", p)
    exp = c.rolling(2).mean()
    pd.testing.assert_frame_equal(v, exp, check_freq=False)
    v = F.eval_expr("-pct(close, 1)", p)
    exp = -(c / c.shift(1) - 1.0)
    pd.testing.assert_frame_equal(v, exp)
    # rank：当日横截面百分比排名（越大排名越靠前=1.0）
    r = F.eval_expr("rank(close)", p)
    exp_rank = c.rank(axis=1, pct=True)
    pd.testing.assert_frame_equal(r, exp_rank)
    assert float(r.iloc[0].max()) == 1.0
    # zscore：当日均值≈0
    z = F.eval_expr("zscore(close)", p)
    assert np.allclose(z.iloc[0].mean(), 0.0, atol=1e-9)
    # where / clip / delay / delta / corr
    w = F.eval_expr("where(close > 11, 1, 0)", p)
    assert w.loc[w.index[1], "000001"] == 0.0
    assert w.loc[w.index[2], "000001"] == 1.0
    d = F.eval_expr("delta(close, 1)", p)
    pd.testing.assert_frame_equal(d, c.diff())
    cc = F.eval_expr("corr(close, volume, 3)", p)
    assert cc.iloc[-1, 0] == pytest.approx(1.0, abs=1e-6)  # 完全线性
    pd.testing.assert_frame_equal(F.eval_expr("delay(close, 2)", p), c.shift(2))


def test_expr_fields_and_validation():
    assert F.expr_fields("-pct(close, 20) + ts_mean(turnover, 5)") == ["close", "turnover"]
    with pytest.raises(F.ExprError):
        F.expr_fields("foo_bar(close)")
    with pytest.raises(F.ExprError):
        F.expr_fields("__import__('os').system('dir')")
    with pytest.raises(F.ExprError):
        F.expr_fields("close + no_such_field")
    with pytest.raises(F.ExprError):
        F.eval_expr("close[0]", _small_panel())
    with pytest.raises(F.ExprError):
        F.eval_expr("", _small_panel())


def test_engine_no_lookahead_random_future_perturbation():
    """把未来日期的行情随机扰动，过去日期的因子值必须完全不变。"""
    daily, panel = _synthetic_panel(n_stocks=10, n_days=140, seed=3)
    dates = list(panel["close"].index)
    cut = dates[100]
    rng = np.random.default_rng(0)
    panel2 = {k: v.copy() for k, v in panel.items()}
    for k, v in panel2.items():
        mask = v.index > cut
        v.loc[mask] = v.loc[mask] * (1.0 + rng.normal(0, 0.05, size=v.loc[mask].shape))
    a = L.compute_all(panel, orient=True)
    b = L.compute_all(panel2, orient=True)
    for name in L.DEFAULT_FACTOR_NAMES:
        xa, xb = a[name].loc[:cut], b[name].loc[:cut]
        pd.testing.assert_frame_equal(xa, xb, check_exact=False, rtol=1e-10, atol=1e-10,
                                      obj=f"因子 {name} 在 {cut} 之前受未来数据影响")


# ---------------------------------------------------------------------------
# 因子库
# ---------------------------------------------------------------------------
def test_library_size_and_dictionary():
    assert len(L.LIBRARY) >= 15
    d = L.factor_dict()
    assert {"name", "direction", "group", "expr", "fields", "description"}.issubset(d.columns)
    assert len(d) == len(L.LIBRARY)
    assert d["name"].is_unique
    assert set(d["direction"]).issubset({-1, 1})
    # 每个因子都能被表达式引擎解析，不引用未声明字段
    for row in d.itertuples():
        assert set(F.expr_fields(row.expr)) == set(str(row.fields).split(","))
        assert row.description


def test_all_factors_computable_and_missing_rate_low():
    daily, panel = _synthetic_panel(n_stocks=24, n_days=320, seed=11)
    frame = L.compute_frame(daily, orient=True)
    assert len(frame) == 24 * 320
    fcols = [c for c in frame.columns if c not in ("date", "code")]
    assert len(fcols) >= 15
    # 预热期（最长回看 120 日 + RSI14）之后，缺失率应远低于 5%
    dates = sorted(frame["date"].unique())
    warm = frame[frame["date"] >= dates[135]]
    mr = float(warm[fcols].isna().to_numpy().mean())
    assert mr < 0.05, f"缺失率过高: {mr:.4f}"
    vals = warm[fcols].to_numpy(dtype=float)
    assert np.isfinite(vals[~np.isnan(vals)]).all(), "因子中出现 inf"
    # direction 生效：定向后因子值应等于 raw × direction
    raw = L.compute_all(panel, orient=False)
    for nm in ["rev_20", "vol_20", "alpha006"]:
        d = L.get_factor(nm).direction
        s = frame[frame["date"] == dates[-1]].set_index("code")[nm].sort_index()
        exp = (raw[nm].iloc[-1].sort_index() * d)
        pd.testing.assert_series_equal(s.astype(float), exp.astype(float), check_names=False)


def _manual_factor(name: str, daily_one: pd.DataFrame) -> float:
    """独立手工口径（只用单只股票、按日期排序的最后一日）。"""
    d = daily_one.sort_values("date").reset_index(drop=True)
    close = d["close"].to_numpy(dtype=float)
    open_ = d["open"].to_numpy(dtype=float)
    vol = d["volume"].to_numpy(dtype=float)
    if name == "rev_20":
        return -(close[-1] / close[-21] - 1.0)
    if name == "vol_20":
        r = close[1:] / close[:-1] - 1.0
        return float(np.std(r[-20:], ddof=0))
    if name == "rsi_14":
        diff = np.diff(close)
        up = np.where(diff > 0, diff, 0.0)
        dn = np.where(diff < 0, -diff, 0.0)
        au = up[-14:].mean()
        ad = dn[-14:].mean()
        rs = au / (ad + 1e-12)
        return float(100.0 - 100.0 / (1.0 + rs))
    if name == "alpha006":
        o = open_[-10:]
        v = vol[-10:]
        return float(-np.corrcoef(o, v)[0, 1])
    raise KeyError(name)


def test_manual_check_three_random_factors_on_10_stocks():
    """随机 3 个因子在 10 只票上手工核对 1 日均值（按因子独立公式重算）。"""
    rng = np.random.default_rng(2024)
    daily, panel = _synthetic_panel(n_stocks=16, n_days=200, seed=5)
    codes = sorted(daily["code"].unique())[:10]
    names = list(rng.choice(["rev_20", "vol_20", "rsi_14", "alpha006"], size=3, replace=False))
    frame = L.compute_frame(daily, orient=True, dates=[sorted(daily["date"].unique())[-1]])
    last_date = sorted(daily["date"].unique())[-1]
    for nm in names:
        f = L.get_factor(nm)
        for code in codes:
            sub = daily[daily["code"] == code].copy()
            sub["date"] = pd.to_datetime(sub["date"])
            sub = sub[sub["date"] <= pd.Timestamp(last_date)]
            got = float(frame[(frame["code"] == code)][nm].iloc[0])
            exp = f.direction * _manual_factor(nm, sub)
            assert got == pytest.approx(exp, rel=1e-6, abs=1e-9), f"{nm} {code}: {got} vs {exp}"


def test_cross_section_ops():
    p = _small_panel()
    c = p["close"]
    # winsor：极端值被压回 MAD 范围，普通值不受影响
    x = c.copy()
    x.iloc[0, 0] = 1e6
    w = F._winsor(x, 3.0)
    assert w.iloc[0, 0] < 1e6
    assert w.iloc[0, 1] == x.iloc[0, 1]
    # neutralise：残差与暴露的逐日截面相关性≈0
    expo = pd.DataFrame(np.tile(np.arange(3.0), (len(c), 1)), index=c.index, columns=c.columns)
    res = F._neutralize(c, expo)
    assert abs(float(res.iloc[2].corr(expo.iloc[2]))) < 1e-6
    assert abs(res.iloc[2].mean()) < 1e-6
    # neutralize 宽表暴露（市值对数）
    logm = np.log(p["amount"])
    res2 = F.eval_expr("neutralize(close, log(amount))", {**p, "amount": p["amount"]})
    assert res2.shape == c.shape
    assert np.isfinite(res2.to_numpy()).all()


# ---------------------------------------------------------------------------
# 落盘与 CLI
# ---------------------------------------------------------------------------
def test_run_factors_write_incremental(tmp_path):
    cfg = load_config()
    cfg["_root"] = str(tmp_path)
    daily = sources.make_synthetic_daily(n_stocks=12, n_days=150, seed=2)
    r1 = L.run_factors(cfg, daily=daily, all_dates=False)
    assert Path(r1["path"]).exists()
    assert r1["n_codes"] == 12 and r1["n_factors"] >= 15
    assert r1["missing_rate"] < 0.05
    df1 = L.read_factors(cfg, r1["date"])
    # 重复运行：幂等（不重复叠加行）
    L.run_factors(cfg, daily=daily, all_dates=False)
    df2 = L.read_factors(cfg, r1["date"])
    assert len(df1) == len(df2) == 12
    # 再写下一个交易日：生成新快照文件
    dates = sorted(daily["date"].unique())
    r2 = L.run_factors(cfg, daily=daily, date=str(dates[-2])[:10], all_dates=False)
    assert Path(r2["path"]).exists() and r2["date"] != r1["date"]
    allf = L.load_factors(cfg)
    assert set(allf["date"]) == {r1["date"], r2["date"]}
    # --all 全量历史
    r3 = L.run_factors(cfg, daily=daily, all_dates=True)
    assert Path(r3["all_path"]).exists()
    all_hist = pd.read_parquet(r3["all_path"])
    assert len(all_hist) == 12 * 150


def test_cli_factor_run_offline(tmp_path):
    import os
    import subprocess

    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "utf-8",
           "LIANG_HOME": str(tmp_path)}
    r = subprocess.run([sys.executable, "-m", "liang", "--home", str(tmp_path),
                        "factor", "run", "--offline"],
                       cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env)
    assert r.returncode == 0, r.stderr
    assert "因子计算完成" in r.stdout
    files = list((tmp_path / "data" / "factors").glob("factors_*.parquet"))
    assert files, "CLI 未落盘因子文件"