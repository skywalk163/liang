"""S3：LightGBM 横截面排序模型（walk-forward，严格无未来函数）。

- 特征：T-09 全部因子（已按 direction 定向）+ 市值对数代理（20 日平均成交额取对数）+ 可选行业哑变量。
- 标签：未来 5 日（主）/10 日超额收益的横截面 rank（0~1，越大越好）。
- 训练：每 `step`（默认 60）个交易日重训一次；训练窗口 ≥ 3 年（默认 750 个交易日）；
  验证窗口 = 训练集末尾的上一段 `step` 日（用于 early stopping）；预测窗口 = 接下来的 `step` 日。
  训练样本只取「标签已实现」的日期：date t 的 h 日标签要到 t+h 才已知，所以重训日 R 的训练集只到 R-h。
  特征标准化（z-score）的均值/方差只用训练集计算，再套用到验证/预测集。
- 输出：outputs/pred/{date}.parquet（date, code, score）与 outputs/pred/pred_all.parquet。
- 接回测：`liang backtest --strategy lgbm`（`cmd_backtest_lgbm`）。
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as _config
from ..data import store
from ..factors import expr as _expr
from ..factors import labels as _labels
from ..factors import library as _library

DEFAULT_PARAMS: dict = {
    "objective": "regression",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "n_estimators": 300,
    "min_child_samples": 200,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}

# 小样本快速模式（测试 / 演示用，非默认生产超参）
QUICK_PARAMS: dict = {
    "objective": "regression",
    "num_leaves": 15,
    "learning_rate": 0.05,
    "n_estimators": 40,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": 1,
    "verbose": -1,
}


@dataclass
class FeatureScaler:
    """只用训练集统计量的 z-score 标准化器。"""
    mean_: pd.Series | None = None
    std_: pd.Series | None = None

    def fit(self, df: pd.DataFrame, cols: list[str]) -> "FeatureScaler":
        self.cols_ = list(cols)
        self.mean_ = df[cols].mean()
        self.std_ = df[cols].std(ddof=0).replace(0, 1.0).fillna(1.0)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out[self.cols_] = ((df[self.cols_] - self.mean_) / self.std_).fillna(0.0)
        return out


# ---------------------------------------------------------------------------
# 特征与标签
# ---------------------------------------------------------------------------
def build_feature_frame(daily: pd.DataFrame, panel: dict[str, pd.DataFrame] | None = None,
                        industry: pd.DataFrame | None = None, include_log_mktcap: bool = True,
                        names: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """构造特征长表 [date, code, f1..fk]，返回 (df, feature_cols)。date 为 Timestamp。"""
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d["code"] = d["code"].astype(str).str.zfill(6)
    if panel is None:
        panel = _expr.to_panel(d)
    fac = _library.compute_frame(d, names=names, orient=True, panel=panel)
    fac["date"] = pd.to_datetime(fac["date"])
    fcols = [c for c in fac.columns if c not in ("date", "code")]
    if include_log_mktcap:
        # 没有股本数据：用 20 日平均成交额的对数作为「市值/规模」代理
        amt = panel["amount"]
        size = np.log(amt.rolling(20, min_periods=10).mean().replace(0, np.nan))
        idx = pd.MultiIndex.from_product([size.index, size.columns], names=["date", "code"])
        s = (pd.Series(size.to_numpy(dtype=float).ravel(), index=idx).rename("log_mktcap")
             .reset_index())
        s["date"] = pd.to_datetime(s["date"])
        fac = fac.merge(s, on=["date", "code"], how="left")
        fcols.append("log_mktcap")
    if industry is not None and len(industry):
        ind = industry.copy()
        if "date" in ind.columns:
            ind["date"] = pd.to_datetime(ind["date"]).dt.normalize()
            ind = ind.sort_values("date").groupby("code").tail(1)
        ind["code"] = ind["code"].astype(str).str.zfill(6)
        key = "industry" if "industry" in ind.columns else ind.columns[-1]
        onehot = pd.get_dummies(ind[key].astype(str), prefix="ind").astype(float)
        onehot["code"] = ind["code"].to_numpy()
        fac = fac.merge(onehot, on="code", how="left")
        dum = [c for c in onehot.columns if c != "code"]
        fac[dum] = fac[dum].fillna(0.0)
        fcols += dum
    fac = fac.sort_values(["date", "code"]).reset_index(drop=True)
    return fac, fcols


def make_label_series(daily: pd.DataFrame, horizon: int = 5, method: str = "rank",
                      benchmark: pd.Series | pd.DataFrame | None = None) -> pd.DataFrame:
    """标签宽表：未来 horizon 日超额收益的横截面 rank（0~1）或 zscore。"""
    lab = _labels.build_labels(daily, horizons=(horizon,), benchmark=benchmark)[f"ex_{horizon}"]
    lab.index = pd.to_datetime(lab.index).normalize()
    if method == "rank":
        return lab.rank(axis=1, pct=True)
    if method == "zscore":
        mu = lab.mean(axis=1)
        sd = lab.std(axis=1, ddof=0).replace(0, np.nan)
        return lab.sub(mu, axis=0).div(sd, axis=0)
    if method == "raw":
        return lab
    raise ValueError(f"未知标签方式: {method}")


def _label_long(label_wide: pd.DataFrame, name: str = "y") -> pd.DataFrame:
    idx = pd.MultiIndex.from_product([label_wide.index, label_wide.columns], names=["date", "code"])
    s = pd.Series(label_wide.to_numpy(dtype=float).ravel(), index=idx).rename(name).reset_index()
    s["date"] = pd.to_datetime(s["date"]).dt.normalize()
    return s


# ---------------------------------------------------------------------------
# walk-forward 训练与预测
# ---------------------------------------------------------------------------
def _fit_predict(X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame, y_va: np.ndarray,
                 X_pr: pd.DataFrame, params: dict) -> tuple[np.ndarray, dict]:
    import lightgbm as lgb

    p = {**DEFAULT_PARAMS, **(params or {})}
    n_rounds = int(p.pop("n_estimators", 300))
    p.setdefault("verbose", -1)
    dtr = lgb.Dataset(X_tr, label=y_tr)
    callbacks = []
    valid_sets = []
    if len(X_va) > 0 and len(y_va) > 0:
        dva = lgb.Dataset(X_va, label=y_va, reference=dtr)
        valid_sets = [dva]
        callbacks = [lgb.early_stopping(30, verbose=False)]
    model = lgb.train(p, dtr, num_boost_round=n_rounds, valid_sets=valid_sets or None,
                      callbacks=callbacks)
    pred = model.predict(X_pr) if len(X_pr) else np.array([])
    info = {"best_iteration": int(getattr(model, "best_iteration", 0) or n_rounds),
            "feature_importance": dict(zip(X_tr.columns,
                                           model.feature_importance(importance_type="gain").tolist()))}
    return np.asarray(pred, dtype=float), info


def walk_forward_train(daily: pd.DataFrame, horizon: int = 5, step: int = 60,
                       train_window_days: int = 750, train_min_days: int = 250,
                       label_method: str = "rank", params: dict | None = None,
                       features: list[str] | None = None, industry: pd.DataFrame | None = None,
                       benchmark: pd.Series | pd.DataFrame | None = None,
                       start: str | None = None, end: str | None = None,
                       panel: dict[str, pd.DataFrame] | None = None,
                       return_info: bool = False):
    """滚动训练并输出预测长表 [date, code, score]。

    重训日 R_k 从 dates[start + max(train_min_days, horizon+20)] 开始每 step 个交易日一次；
    训练集：date <= R_k - horizon 且位于最近 train_window_days 内（末尾 step 日作验证集）；
    预测集：R_k .. R_{k+1}-1（最后一个窗口到 end）。
    """
    feat, fcols = build_feature_frame(daily, panel=panel, industry=industry)
    if features:
        fcols = [c for c in features if c in feat.columns]
    lab_wide = make_label_series(daily, horizon=horizon, method=label_method, benchmark=benchmark)
    data = feat.merge(_label_long(lab_wide), on=["date", "code"], how="left")
    dates = sorted(feat["date"].unique())
    n = len(dates)
    pos = {d: i for i, d in enumerate(dates)}
    s_i = pos[pd.Timestamp(start).normalize()] if start and pd.Timestamp(start).normalize() in pos else 0
    e_i = pos[pd.Timestamp(end).normalize()] if end and pd.Timestamp(end).normalize() in pos else n - 1
    k0 = s_i + max(int(train_min_days), int(horizon) + 20)
    if k0 > e_i:
        out = pd.DataFrame(columns=["date", "code", "score"])
        return (out, []) if return_info else out
    rebal_idx = list(range(k0, e_i + 1, max(int(step), 1)))
    preds: list[pd.DataFrame] = []
    infos: list[dict] = []
    for ri in rebal_idx:
        R = dates[ri]
        train_end = ri - int(horizon)          # 标签已实现的最后信号日
        if train_end < 0:
            continue
        val_len = min(int(step), train_end + 1)
        val_start = train_end - val_len + 1
        tr_start = max(0, val_start - int(train_window_days))
        tr_dates = set(dates[tr_start:val_start])
        va_dates = set(dates[val_start:train_end + 1])
        pr_end = min(ri + int(step), e_i + 1)
        pr_dates = set(dates[ri:pr_end])
        tr = data[data["date"].isin(tr_dates) & data["y"].notna()]
        va = data[data["date"].isin(va_dates) & data["y"].notna()]
        pr = data[data["date"].isin(pr_dates)]
        if len(tr) < 50 or len(pr) == 0:
            continue
        scaler = FeatureScaler().fit(tr, fcols)
        X_tr, y_tr = scaler.transform(tr)[fcols], tr["y"].to_numpy(dtype=float)
        X_va = scaler.transform(va)[fcols] if len(va) else pd.DataFrame(columns=fcols)
        y_va = va["y"].to_numpy(dtype=float) if len(va) else np.array([])
        X_pr = scaler.transform(pr)[fcols]
        pred, info = _fit_predict(X_tr, y_tr, X_va, y_va, X_pr, params or {})
        out = pr[["date", "code"]].copy()
        out["score"] = pred
        out["retrain_date"] = R
        preds.append(out)
        info["retrain_date"] = str(R)[:10]
        info["n_train"] = int(len(tr))
        info["n_val"] = int(len(va))
        infos.append(info)
    res = pd.concat(preds, ignore_index=True) if preds else pd.DataFrame(columns=["date", "code", "score"])
    res = res.drop_duplicates(subset=["date", "code"], keep="last")
    res["date"] = pd.to_datetime(res["date"]).dt.strftime("%Y-%m-%d")
    res = res.sort_values(["date", "code"]).reset_index(drop=True)
    if return_info:
        return res, infos
    return res


# ---------------------------------------------------------------------------
# 预测落盘 / 读取 / 回测
# ---------------------------------------------------------------------------
def pred_dir(cfg: dict) -> Path:
    return _config.outputs_dir(cfg, "pred")


def save_predictions(pred: pd.DataFrame, cfg: dict, per_date: bool = True) -> dict:
    """写 outputs/pred/pred_all.parquet 以及每个交易日的 outputs/pred/{date}.parquet。"""
    d = pred_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    p = pred.copy()
    p["date"] = pd.to_datetime(p["date"]).dt.strftime("%Y-%m-%d")
    p["code"] = p["code"].astype(str).str.zfill(6)
    cols = [c for c in ("date", "code", "score") if c in p.columns]
    p = p[cols].sort_values(["date", "code"]).reset_index(drop=True)
    store.save_table(p, d / "pred_all.parquet")
    n = 1
    if per_date:
        for dt, g in p.groupby("date"):
            store.save_table(g.reset_index(drop=True), d / f"{dt}.parquet")
            n += 1
    return {"all": str(d / "pred_all.parquet"), "files": n, "rows": int(len(p))}


def load_predictions(cfg: dict, date: str | None = None) -> pd.DataFrame:
    d = pred_dir(cfg)
    p_all = d / "pred_all.parquet"
    if p_all.exists():
        df = pd.read_parquet(p_all)
    elif date and (d / f"{str(date)[:10]}.parquet").exists():
        df = pd.read_parquet(d / f"{str(date)[:10]}.parquet")
    else:
        files = sorted(x for x in d.glob("*.parquet") if x.name != "pred_all.parquet") if d.exists() else []
        if not files:
            return pd.DataFrame(columns=["date", "code", "score"])
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["date"] = df["date"].astype(str).str[:10]
    df["code"] = df["code"].astype(str).str.zfill(6)
    if date:
        df = df[df["date"] == str(date)[:10]]
    return df.drop_duplicates(subset=["date", "code"], keep="last").sort_values(["date", "code"]).reset_index(drop=True)


def make_lgbm_score_fn(pred: pd.DataFrame):
    """把预测长表包成引擎的 score_fn(d) -> Series(index=code)。"""
    p = pred.copy()
    p["date"] = pd.to_datetime(p["date"]).dt.strftime("%Y-%m-%d")
    p["code"] = p["code"].astype(str).str.zfill(6)
    groups = {k: g.set_index("code")["score"].astype(float) for k, g in p.groupby("date")}

    def score_fn(d) -> pd.Series:
        key = str(pd.Timestamp(d))[:10]
        s = groups.get(key)
        return s.copy() if s is not None else pd.Series(dtype=float)

    return score_fn


def cmd_train(args) -> int:
    cfg = args.cfg
    offline = bool(getattr(args, "offline", False))
    quick = bool(getattr(args, "quick", False))
    end = getattr(args, "end", None)
    daily = store.read_daily(cfg, end=end)
    if len(daily) == 0 and offline:
        from ..data import sources
        daily = sources.make_synthetic_daily(n_stocks=60, n_days=420, seed=2024)
        store.write_daily(daily, cfg)
    if len(daily) == 0:
        print("[liang] 无本地日线数据：先 `liang data sync` 或加 --offline")
        return 1
    kw = dict(horizon=5, step=int(getattr(args, "window", 60) or 60))
    if quick:
        kw.update(step=40, train_min_days=120, train_window_days=250, params=QUICK_PARAMS)
    pred, infos = walk_forward_train(daily, start=getattr(args, "start", None), end=end,
                                     return_info=True, **kw)
    if len(pred) == 0:
        print("[liang] 训练样本不足，未产生预测")
        return 1
    info = save_predictions(pred, cfg)
    print(f"[liang] LightGBM walk-forward 完成：重训 {len(infos)} 次，预测 {len(pred)} 行"
          f"（{pred['date'].nunique()} 个交易日），最新预测日 {pred['date'].max()} -> {info['all']}")
    return 0


def cmd_backtest_lgbm(cfg: dict, args) -> int:
    """`liang backtest --strategy lgbm`：用已保存预测回测；没有预测则先跑一次快速训练。"""
    offline = bool(getattr(args, "offline", False))
    end = getattr(args, "end", None)
    daily = store.read_daily(cfg, end=end)
    if len(daily) == 0 and offline:
        from ..data import sources
        daily = sources.make_synthetic_daily(n_stocks=60, n_days=420, seed=2024)
        store.write_daily(daily, cfg)
    if len(daily) == 0:
        print("[liang] 无本地日线数据：先 `liang data sync` 或加 --offline")
        return 1
    pred = load_predictions(cfg)
    if len(pred) == 0:
        pred = walk_forward_train(daily, step=40, train_min_days=120, train_window_days=250,
                                  params=QUICK_PARAMS)
        if len(pred) == 0:
            print("[liang] 训练样本不足，无法回测 lgbm")
            return 1
        save_predictions(pred, cfg)
    from ..strategies import baselines as B
    sfn = make_lgbm_score_fn(pred)
    res, rp = B.run_backtest(cfg, daily, sfn, strategy_id="lgbm", start=getattr(args, "start", None),
                             end=end, initial_cash=getattr(args, "capital", None), report=True,
                             title="S3 LightGBM 横截面排序 TopK",
                             extras={"说明": [("模型", "LightGBM 回归（walk-forward，标签=5日超额 rank）"),
                                              ("预测", f"{pred['date'].nunique()} 个交易日，最新 {pred['date'].max()}")]})
    s = res.summary()
    print(f"[liang] lgbm：期末 {s['final_equity']:.2f} 元，总收益 {s['total_return']:.2%}，年化 {s['annual_return']:.2%}，"
          f"超额 {s['excess_annual']:.2%}，回撤 {s['max_drawdown']:.2%}，成交 {s['trades']} 笔"
          f" -> {rp.name if rp else '-'}")
    return 0


__all__ = [
    "DEFAULT_PARAMS", "QUICK_PARAMS", "FeatureScaler", "build_feature_frame", "make_label_series",
    "walk_forward_train", "pred_dir", "save_predictions", "load_predictions", "make_lgbm_score_fn",
    "cmd_train", "cmd_backtest_lgbm",
]