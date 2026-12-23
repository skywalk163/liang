"""T-1229：元标签（Meta-Labeling）信号滤波器单元测试。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang.model.meta_label import (  # noqa: E402
    MetaLabelClassifier,
    MetaLabelConfig,
    apply_meta_filter,
    build_meta_labels,
    walk_forward_meta_label,
)

FAST_PARAMS = {"n_estimators": 12, "num_leaves": 7, "min_child_samples": 10, "learning_rate": 0.1}


def _panel(n_dates: int = 150, n_codes: int = 8, horizon: int = 5, seed: int = 11):
    """合成日线面板 + 一级打分（[date, code, score] 与 lgbm 输出同构）+ 特征列。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    codes = [f"{600000 + i:06d}" for i in range(n_codes)]
    rets = rng.normal(0.0, 0.02, size=(n_dates, n_codes))
    close = pd.DataFrame(10.0 * np.cumprod(1.0 + rets, axis=0), index=dates, columns=codes)
    fwd = close.shift(-horizon) / close - 1.0
    ex = fwd.sub(fwd.mean(axis=1), axis=0)
    rows = []
    for i, d in enumerate(dates):
        regime = "bull" if (i // 15) % 2 == 0 else "bear"
        start = max(0, i - 20)
        vol = rets[start:i + 1].std(axis=0)
        for j, c in enumerate(codes):
            rows.append({
                "date": d.strftime("%Y-%m-%d"),
                "code": c,
                "score": float(rng.normal(0.0, 1.0)),
                "regime": regime,
                "volatility": float(vol[j]),
                "amount": float(rng.uniform(1e7, 1e8)),
                "fwd_ret": float(ex.iloc[i, j]) if pd.notna(ex.iloc[i, j]) else np.nan,
            })
    df = pd.DataFrame(rows)
    daily = close.reset_index().melt(id_vars="index", var_name="code", value_name="close")
    daily = daily.rename(columns={"index": "date"})
    daily["date"] = pd.to_datetime(daily["date"]).dt.strftime("%Y-%m-%d")
    return df, daily


def _cfg(**kw) -> dict:
    base = dict(horizon=5, step=10, train_window_days=120, min_train_samples=60,
                prob_threshold=0.55, params=FAST_PARAMS)
    base.update(kw)
    return base


def test_walk_forward_schema_probability_range_and_threshold():
    df, _ = _panel()
    out = walk_forward_meta_label(df, _cfg())
    for col in ("p_execute", "execute", "meta_action", "filter_reason", "retrain_date"):
        assert col in out.columns
    pred = out[out["p_execute"].notna()]
    assert len(pred) > 0, "预热后应产生元标签概率"
    assert pred["p_execute"].between(0.0, 1.0).all()
    assert (pred["execute"] == (pred["p_execute"] >= 0.55)).all()
    # 未预测（样本不足/预热期）不造假信号
    miss = out[out["p_execute"].isna()]
    if len(miss):
        assert (~miss["execute"]).all()
        assert miss["filter_reason"].astype(str).str.len().gt(0).all()
    assert out["filter_reason"].astype(str).str.len().gt(0).all()
    # 阈值过滤生效：阈值越高执行越少
    f_low = apply_meta_filter(pred, threshold=0.30)
    f_high = apply_meta_filter(pred, threshold=0.75)
    assert f_low["execute"].sum() >= f_high["execute"].sum()
    assert (f_high["execute"] == (pred["p_execute"] >= 0.75)).all()
    # 确定性：同输入同结果
    out2 = walk_forward_meta_label(df, _cfg())
    pd.testing.assert_series_equal(out["p_execute"], out2["p_execute"])
    assert out["execute"].equals(out2["execute"])


def test_apply_meta_filter_veto_gate_and_signal_col():
    base = pd.DataFrame({
        "p_execute": [0.90, 0.20, np.nan, 0.80],
        "signal": [True, True, True, False],
    })
    allow = apply_meta_filter(base, threshold=0.55, signal_col="signal")
    assert allow["execute"].tolist() == [True, False, False, False]
    assert "样本不足" in allow.loc[2, "filter_reason"]

    veto = apply_meta_filter(base, threshold=0.55, veto_gate=True, signal_col="signal")
    # veto 模式：低概率否决，缺失概率不拦截，原始信号为 False 仍不执行
    assert veto["execute"].tolist() == [True, False, True, False]
    assert "不拦截" in veto.loc[2, "filter_reason"]

    nosig = pd.DataFrame({"p_execute": [0.9, 0.1, np.nan]})
    r_allow = apply_meta_filter(nosig, threshold=0.55)
    assert r_allow["execute"].tolist() == [True, False, False]
    r_veto = apply_meta_filter(nosig, threshold=0.55, veto_gate=True)
    assert r_veto["execute"].tolist() == [True, False, True]
    # 负数/空值概率不会报错且不执行
    weird = pd.DataFrame({"p_execute": [-0.1, None]})
    rw = apply_meta_filter(weird, threshold=0.55)
    assert rw["execute"].tolist() == [False, False]


def test_insufficient_samples_safe_return():
    df, _ = _panel(n_dates=30, n_codes=4)
    out = walk_forward_meta_label(df, _cfg(min_train_samples=10_000))
    assert len(out) == len(df)
    assert out["p_execute"].isna().all()
    assert (~out["execute"]).all()
    assert out["filter_reason"].astype(str).str.contains("样本不足").all()

    # 空输入 / 缺标签来源：不抛异常、不造假信号
    empty = df.iloc[0:0].copy()
    out_empty = walk_forward_meta_label(empty, _cfg())
    assert out_empty.empty and {"p_execute", "execute"}.issubset(out_empty.columns)

    no_label = df[["date", "code", "score"]].copy()
    out2 = walk_forward_meta_label(no_label, _cfg(min_train_samples=10))
    assert out2["p_execute"].isna().all() and (~out2["execute"]).all()


def test_no_lookahead_future_perturbation_does_not_change_past():
    df, _ = _panel(n_dates=160, n_codes=8, seed=5)
    cut = pd.Timestamp(sorted(df["date"].unique())[95])
    cfg = _cfg()
    a = walk_forward_meta_label(df, cfg)
    b_df = df.copy()
    mask = pd.to_datetime(b_df["date"]) > cut
    rng = np.random.default_rng(99)
    b_df.loc[mask, "fwd_ret"] = rng.normal(0.0, 0.5, int(mask.sum()))
    b_df.loc[mask, "score"] = rng.normal(0.0, 5.0, int(mask.sum()))
    b_df.loc[mask, "regime"] = "crash"
    b_df.loc[mask, "volatility"] = 999.0
    b_df.loc[mask, "amount"] = b_df.loc[mask, "amount"] * 1000.0
    b = walk_forward_meta_label(b_df, cfg)
    past = pd.to_datetime(a["date"]) <= cut
    assert a.loc[past, "p_execute"].notna().any()
    pd.testing.assert_series_equal(
        a.loc[past, "p_execute"], b.loc[past, "p_execute"],
        check_exact=False, rtol=1e-10, atol=1e-12)
    assert a.loc[past, "execute"].equals(b.loc[past, "execute"])
    assert a.loc[past, "retrain_date"].equals(b.loc[past, "retrain_date"])


def test_label_sources_daily_callback_and_regime_fn():
    df, daily = _panel(n_dates=140, n_codes=6, seed=21)
    score_df = df[["date", "code", "score"]].copy()

    # 1) 仅 [date, code, score] + daily：自动计算未来 h 日横截面超额收益作为标签
    out_daily = walk_forward_meta_label(score_df, _cfg(return_col=None), daily=daily)
    assert out_daily["p_execute"].notna().any()
    assert out_daily["p_execute"].dropna().between(0.0, 1.0).all()

    # 2) label_callback + regime_fn 回调
    def cb(d):
        return pd.Series((pd.to_numeric(d["score"]) > 0).astype(int), index=d.index)

    def rfn(dt):
        return "bull" if pd.Timestamp(dt).day % 2 == 0 else "bear"

    out_cb = walk_forward_meta_label(score_df, _cfg(), label_callback=cb, regime_fn=rfn)
    assert out_cb["p_execute"].notna().any()
    assert out_cb["p_execute"].dropna().between(0.0, 1.0).all()


def test_build_meta_labels_direction_side_and_missing():
    d = pd.DataFrame({
        "date": ["2024-01-02"] * 5,
        "code": ["600000"] * 5,
        "score": [0.8, -0.5, 0.1, np.nan, 0.4],
        "fwd_ret": [0.02, 0.03, -0.01, 0.05, 0.0],
        "side": ["buy", "sell", "buy", "buy", "sell"],
    })
    y = build_meta_labels(d, return_col="fwd_ret")
    # buy 涨→1；sell 涨→0；buy 跌→0；score 缺失但 side=buy → 1；sell 且收益 0→不>0→0
    assert y.tolist() == [1.0, 0.0, 0.0, 1.0, 0.0]

    # 无 side 列时按 score 符号定方向；score=NaN 方向未知 → 标签 NaN
    d2 = d.drop(columns=["side"])
    y2 = build_meta_labels(d2, return_col="fwd_ret")
    assert y2.iloc[0] == 1.0 and y2.iloc[1] == 0.0 and y2.iloc[2] == 0.0
    assert np.isnan(y2.iloc[3])

    # min_return 收紧：小正收益不算成功
    d3 = pd.DataFrame({"date": ["2024-01-02"], "code": ["600000"], "score": [1.0],
                       "fwd_ret": [0.005]})
    assert build_meta_labels(d3, return_col="fwd_ret", min_return=0.0).iloc[0] == 1.0
    assert build_meta_labels(d3, return_col="fwd_ret", min_return=0.01).iloc[0] == 0.0

    # 预计算 label 列
    d4 = pd.DataFrame({"date": ["2024-01-02"], "code": ["600000"], "score": [1.0],
                       "y_meta": [1]})
    assert build_meta_labels(d4, label_col="y_meta").iloc[0] == 1.0


def test_classifier_direct_fit_single_class_and_empty():
    X = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                      "b": [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]})
    y = np.array([0, 0, 0, 1, 1, 1])
    clf = MetaLabelClassifier(params=FAST_PARAMS, prob_threshold=0.6)
    clf.fit(X, y)
    assert clf.fitted_
    p = clf.predict_proba(X)
    assert p.shape == (6,) and np.all((p >= 0.0) & (p <= 1.0))
    assert clf.filter(X).shape == (6,)

    one = MetaLabelClassifier(params=FAST_PARAMS).fit(X, np.zeros(6))
    assert one.fitted_ and one.predict_proba(X).tolist() == [0.0] * 6

    empty = MetaLabelClassifier().fit(X.iloc[0:0], [])
    assert not empty.fitted_
    assert np.isnan(empty.predict_proba(X)).all()


def test_config_dataclass_and_aliases():
    cfg = MetaLabelConfig(horizon=3, prob_threshold=0.6)
    assert cfg.horizon == 3 and cfg.prob_threshold == 0.6
    df, _ = _panel(n_dates=60, n_codes=4)
    # 字典别名 threshold/h/train_window 可被识别
    out = walk_forward_meta_label(df, {"h": 3, "threshold": 0.6, "step": 10,
                                       "train_window": 60, "train_min_samples": 40,
                                       "params": FAST_PARAMS})
    assert "p_execute" in out.columns