"""T-11 LightGBM 横截面排序模型 的单元测试。"""
from __future__ import annotations

import argparse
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
from liang.factors import library as LIB  # noqa: E402
from liang.model import lgbm as M  # noqa: E402

FAST = {**M.QUICK_PARAMS, "n_estimators": 25, "min_child_samples": 10}


def _cfg(tmp_path: Path) -> dict:
    cfg = load_config()
    cfg["_root"] = str(tmp_path)
    cfg["backtest"].update({"top_k": 8, "top_k_core": 6, "rebalance_days": 5, "initial_cash": 80000,
                            "max_weight": 0.25})
    cfg["backtest"]["short"]["enabled"] = False
    return cfg


def _daily(n_stocks: int = 16, n_days: int = 240, seed: int = 17) -> pd.DataFrame:
    return sources.make_synthetic_daily(n_stocks=n_stocks, n_days=n_days, seed=seed)


def test_features_and_labels_shape_and_nan():
    daily = _daily(n_stocks=16, n_days=200, seed=1)
    feat, fcols = M.build_feature_frame(daily)
    assert len(fcols) == len(LIB.LIBRARY) + 1, "18 因子 + log_mktcap"
    assert "log_mktcap" in fcols and "rev_20" in fcols
    assert len(feat) == 16 * 200
    dates = sorted(feat["date"].unique())
    warm = feat[feat["date"] >= dates[125]]
    # 预热期后特征缺失很少（因子库缺失率<5%，规模代理 20 日滚动）
    assert float(warm[fcols].isna().to_numpy().mean()) < 0.05
    # 标签：横截面 rank 在每个日期上的有效值均值≈0.5（NaN 不计）
    lab = M.make_label_series(daily, horizon=5, method="rank")
    last_valid = lab.dropna(how="all").index[-1]
    row = lab.loc[last_valid].dropna()
    assert row.between(0.0, 1.0).all()
    assert row.mean() == pytest.approx(0.5, abs=0.05)
    # 标签尾部 h 行全 NaN（未来不可得）
    assert lab.iloc[-5:].isna().all().all()
    z = M.make_label_series(daily, horizon=5, method="zscore")
    assert float(z.iloc[0].dropna().mean()) == pytest.approx(0.0, abs=1e-9)


def test_scaler_uses_training_statistics_only():
    tr = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [10.0, 20.0, 30.0]})
    va = pd.DataFrame({"a": [4.0, 5.0], "b": [40.0, 50.0]})
    sc = M.FeatureScaler().fit(tr, ["a", "b"])
    out = sc.transform(va)
    # 均值/方差来自训练集（a: mean=2, std=0.8165）
    assert out["a"].iloc[0] == pytest.approx((4.0 - 2.0) / np.std([1.0, 2.0, 3.0]))
    assert sc.mean_["a"] == pytest.approx(2.0)


def test_walk_forward_no_lookahead_future_perturbation():
    daily = _daily(n_stocks=16, n_days=240, seed=7)
    dates = sorted(pd.to_datetime(daily["date"].unique()))
    cut = dates[170]
    kw = dict(horizon=5, step=40, train_window_days=200, train_min_days=100, params=FAST,
              label_method="rank")
    a = M.walk_forward_train(daily, **kw)
    assert len(a) > 0
    d2 = daily.copy()
    d2["date"] = pd.to_datetime(d2["date"])
    mask = d2["date"] > cut
    rng = np.random.default_rng(2)
    for col in ("open", "high", "low", "close", "pre_close", "volume", "amount", "turnover"):
        d2.loc[mask, col] = d2.loc[mask, col] * (1.0 + rng.normal(0, 0.05, size=int(mask.sum())))
    b = M.walk_forward_train(d2, **kw)
    a_cut = a[pd.to_datetime(a["date"]) <= cut].reset_index(drop=True)
    b_cut = b[pd.to_datetime(b["date"]) <= cut].reset_index(drop=True)
    assert len(a_cut) > 0
    pd.testing.assert_frame_equal(a_cut, b_cut, check_exact=False, rtol=1e-9, atol=1e-9)


def test_walk_forward_predictions_deterministic_and_cover_window():
    daily = _daily(n_stocks=12, n_days=240, seed=5)
    dates = sorted(pd.to_datetime(daily["date"].unique()))
    kw = dict(horizon=5, step=40, train_window_days=200, train_min_days=100, params=FAST)
    p1, infos = M.walk_forward_train(daily, return_info=True, **kw)
    p2 = M.walk_forward_train(daily, **kw)
    assert {"date", "code", "score"}.issubset(p1.columns)
    assert p1["score"].notna().all() and np.isfinite(p1["score"]).all()
    # 预测只从首次重训日开始（此前不产生信号，训练样本不足不做假预测）
    first_pred = pd.Timestamp(p1["date"].min())
    assert first_pred >= dates[100]
    assert len(infos) >= 2
    # 确定性：同种子同结果
    pd.testing.assert_frame_equal(p1[["date", "code", "score"]], p2[["date", "code", "score"]])
    # 每个预测窗口 span 不超过 step 日
    span = (p1.groupby("retrain_date")["date"].nunique()).max()
    assert span <= 40


def test_save_load_predictions_and_score_fn(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily(n_stocks=12, n_days=240, seed=6)
    pred = M.walk_forward_train(daily, step=40, train_window_days=200, train_min_days=100, params=FAST)
    info = M.save_predictions(pred, cfg)
    assert Path(info["all"]).exists()
    d = M.pred_dir(cfg)
    one_date = pred["date"].iloc[0]
    assert (d / f"{one_date}.parquet").exists()
    got = M.load_predictions(cfg)
    assert len(got) == len(pred)
    sub = M.load_predictions(cfg, date=one_date)
    assert set(sub["date"]) == {one_date} and len(sub) == pred[pred["date"] == one_date].shape[0] * 1
    sfn = M.make_lgbm_score_fn(pred)
    s = sfn(pd.Timestamp(one_date))
    assert len(s) == len(sub) and np.isfinite(s.to_numpy()).all()
    assert sfn(pd.Timestamp("1990-01-01")).empty
    # 单文件（无 pred_all 时）回退读取
    (d / "pred_all.parquet").unlink()
    got2 = M.load_predictions(cfg, date=one_date)
    assert len(got2) == len(sub)


def test_cmd_train_and_backtest_lgbm(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily(n_stocks=20, n_days=260, seed=8)
    from liang.data import store
    store.write_daily(daily, cfg)
    args = argparse.Namespace(cfg=cfg, offline=True, quick=True, start=None, end=None, window=40,
                              date=None, capital=None, output=None, strategy="lgbm")
    assert M.cmd_train(args) == 0
    pred = M.load_predictions(cfg)
    assert len(pred) > 0 and (M.pred_dir(cfg) / "pred_all.parquet").exists()
    assert M.cmd_backtest_lgbm(cfg, args) == 0
    reports = list((tmp_path / "outputs" / "reports").glob("backtest_lgbm_*.html"))
    assert reports, "未生成 lgbm 回测 HTML 报告"