"""T-12 模型评估与防过拟合检查（S3 是否真实有效）。

产出 `outputs/s3_eval_{date}.md`：
  1. 特征重要性 Top20（walk-forward 各次模型 gain 重要性平均）
  2. 样本内 vs 样本外 IC 对比（样本内=单模型在训练区间自评；样本外=walk-forward 预测区间 RankIC）
  3. 分年度超额表（策略 vs 基准逐年收益、超额、最大回撤）
  4. 消融：去掉 Top5 重要特征后样本外 IC 变化；随机打乱标签后 IC ≈ 0（无泄漏）
  5. 成本敏感性：滑点 0.05% / 0.10% / 0.20% 三档的年化与超额
  6. 结论：通过 / 不通过（样本外超额是否 > 5%，消融/随机标签是否通过）
"""
from __future__ import annotations

import copy
import datetime as _dt
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as _config
from ..data import store
from ..factors import evaluate as _eval
from ..factors import labels as _labels
from . import lgbm as _lgbm


# ---------------------------------------------------------------------------
# 1. 特征重要性
# ---------------------------------------------------------------------------
def aggregate_importance(infos: list[dict], top_n: int = 20) -> pd.DataFrame:
    """把 walk-forward 各次重训的 gain 重要性求平均，返回按 gain 降序的 TopN 表。"""
    rows = []
    for info in infos or []:
        imp = info.get("feature_importance") or {}
        if imp:
            rows.append(pd.Series(imp, dtype=float))
    if not rows:
        return pd.DataFrame(columns=["feature", "gain", "pct"])
    df = pd.DataFrame(rows).fillna(0.0)
    mean_gain = df.mean(axis=0).sort_values(ascending=False)
    tot = float(mean_gain.sum()) or 1.0
    out = pd.DataFrame({"feature": mean_gain.index, "gain": mean_gain.to_numpy(),
                        "pct": mean_gain.to_numpy() / tot})
    return out.head(int(top_n)).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. 样本内 / 样本外 IC
# ---------------------------------------------------------------------------
def _pred_wide(pred: pd.DataFrame, col: str = "score") -> pd.DataFrame:
    p = pred.copy()
    p["date"] = pd.to_datetime(p["date"]).dt.normalize()
    p["code"] = p["code"].astype(str).str.zfill(6)
    return p.pivot_table(index="date", columns="code", values=col, aggfunc="last").sort_index()


def oos_ic(pred: pd.DataFrame, daily: pd.DataFrame, horizon: int = 5,
           benchmark: pd.Series | pd.DataFrame | None = None, rebalance: int = 5) -> dict:
    """样本外 RankIC：预测 score 对未来 horizon 日超额收益（5 日抽样）。"""
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(daily["date"]).unique()))
    lab = _labels.build_labels(daily, horizons=(horizon,), benchmark=benchmark)[f"ex_{horizon}"]
    lab.index = pd.to_datetime(lab.index).normalize()
    ic = _eval.rank_ic(_pred_wide(pred), lab).reindex(dates).iloc[::max(int(rebalance), 1)]
    return _eval.ic_metrics(ic.dropna(), periods_per_year=_eval.TRADING_DAYS / max(int(rebalance), 1))


def insample_model_ic(daily: pd.DataFrame, params: dict | None = None, horizon: int = 5,
                      benchmark: pd.Series | pd.DataFrame | None = None, train_frac: float = 0.7,
                      label_method: str = "rank", val_frac: float = 0.2) -> dict:
    """单模型样本内 IC：用前 train_frac 段数据（标签已实现部分）训练，再在训练区间自评。"""
    feat, fcols = _lgbm.build_feature_frame(daily)
    lab = _lgbm.make_label_series(daily, horizon=horizon, method=label_method, benchmark=benchmark)
    data = feat.merge(_lgbm._label_long(lab), on=["date", "code"], how="left")
    dates = sorted(feat["date"].unique())
    cut_i = int(len(dates) * train_frac)
    train_dates = set(dates[: max(cut_i - int(horizon), 1)])
    tr_all = data[data["date"].isin(train_dates) & data["y"].notna()]
    if len(tr_all) < 50:
        return {"insample_ic": float("nan"), "n": 0}
    d_sorted = sorted(train_dates)
    val_cut = d_sorted[max(int(len(d_sorted) * (1.0 - val_frac)), 0)]
    tr = tr_all[tr_all["date"] < val_cut]
    va = tr_all[tr_all["date"] >= val_cut]
    if len(tr) < 30:
        tr, va = tr_all, tr_all.iloc[0:0]
    sc = _lgbm.FeatureScaler().fit(tr, fcols)
    X_tr, y_tr = sc.transform(tr)[fcols], tr["y"].to_numpy(dtype=float)
    X_va = sc.transform(va)[fcols] if len(va) else pd.DataFrame(columns=fcols)
    y_va = va["y"].to_numpy(dtype=float) if len(va) else np.array([])
    pred_all, _ = _lgbm._fit_predict(X_tr, y_tr, X_va, y_va, sc.transform(tr_all)[fcols], params or {})
    p_df = tr_all[["date", "code"]].copy()
    p_df["score"] = pred_all
    ic = _eval.rank_ic(_pred_wide(p_df), lab).reindex(pd.DatetimeIndex(sorted(train_dates))).dropna()
    m = _eval.ic_metrics(ic)
    return {"insample_ic": m["mean_ic"], "icir": m["icir"], "n": m["n"]}


# ---------------------------------------------------------------------------
# 3. 分年度超额表
# ---------------------------------------------------------------------------
def yearly_excess_table(result) -> pd.DataFrame:
    """从回测结果 equity（date, equity, benchmark）生成分年度收益/超额/最大回撤表。"""
    eq = result.equity.copy()
    if len(eq) == 0:
        return pd.DataFrame(columns=["year", "strategy", "benchmark", "excess", "max_drawdown"])
    eq["date"] = pd.to_datetime(eq["date"])
    eq["year"] = eq["date"].dt.year
    rows = []
    prev_eq = float(result.initial_cash)
    prev_bm = None
    for y, g in eq.groupby("year"):
        end_eq = float(g["equity"].iloc[-1])
        s_ret = end_eq / prev_eq - 1.0 if prev_eq else float("nan")
        if "benchmark" in g.columns and g["benchmark"].notna().any():
            bm = g["benchmark"].dropna().astype(float)
            start_bm = prev_bm if prev_bm is not None else float(bm.iloc[0])
            b_ret = float(bm.iloc[-1]) / start_bm - 1.0 if start_bm else float("nan")
            prev_bm = float(bm.iloc[-1])
        else:
            b_ret = float("nan")
        mdd = float(g["drawdown"].max()) if "drawdown" in g.columns else float("nan")
        rows.append({"year": int(y), "strategy": s_ret,
                     "benchmark": b_ret, "excess": s_ret - b_ret, "max_drawdown": mdd})
        prev_eq = end_eq
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. 消融 / 随机标签
# ---------------------------------------------------------------------------
def ablation_drop_features(daily: pd.DataFrame, drop_features: list[str], horizon: int = 5,
                           params: dict | None = None, step: int = 40, train_min_days: int = 100,
                           train_window_days: int = 250, benchmark=None) -> dict:
    """去掉指定特征后重跑 walk-forward，返回样本外 IC。"""
    feat, fcols = _lgbm.build_feature_frame(daily)
    keep = [c for c in fcols if c not in set(drop_features)]
    pred = _lgbm.walk_forward_train(daily, horizon=horizon, step=step, train_min_days=train_min_days,
                                    train_window_days=train_window_days, params=params,
                                    features=keep, benchmark=benchmark)
    if len(pred) == 0:
        return {"mean_ic": float("nan"), "n": 0, "kept_features": keep}
    m = oos_ic(pred, daily, horizon=horizon, benchmark=benchmark)
    return {"mean_ic": m["mean_ic"], "icir": m["icir"], "n": m["n"], "kept_features": keep, "pred": pred}


def shuffle_label_ic(daily: pd.DataFrame, horizon: int = 5, params: dict | None = None,
                     train_frac: float = 0.7, seed: int = 0, benchmark=None) -> dict:
    """随机打乱训练标签后训练并做样本外预测：IC 应≈0（若显著偏离 0 说明有泄漏）。"""
    feat, fcols = _lgbm.build_feature_frame(daily)
    lab = _lgbm.make_label_series(daily, horizon=horizon, method="rank", benchmark=benchmark)
    data = feat.merge(_lgbm._label_long(lab), on=["date", "code"], how="left")
    dates = sorted(feat["date"].unique())
    cut_i = int(len(dates) * train_frac)
    train_dates = set(dates[: max(cut_i - int(horizon), 1)])
    test_dates = set(dates[cut_i:])
    tr_all = data[data["date"].isin(train_dates) & data["y"].notna()].copy()
    pr = data[data["date"].isin(test_dates)].copy()
    if len(tr_all) < 50 or len(pr) == 0:
        return {"shuffled_ic": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    tr_all["y"] = rng.permutation(tr_all["y"].to_numpy(dtype=float))
    d_sorted = sorted(train_dates)
    val_cut = d_sorted[max(int(len(d_sorted) * 0.8), 0)]
    tr = tr_all[tr_all["date"] < val_cut]
    va = tr_all[tr_all["date"] >= val_cut]
    sc = _lgbm.FeatureScaler().fit(tr, fcols)
    X_tr, y_tr = sc.transform(tr)[fcols], tr["y"].to_numpy(dtype=float)
    X_va = sc.transform(va)[fcols] if len(va) else pd.DataFrame(columns=fcols)
    y_va = va["y"].to_numpy(dtype=float) if len(va) else np.array([])
    pred_v, _ = _lgbm._fit_predict(X_tr, y_tr, X_va, y_va, sc.transform(pr)[fcols], params or {})
    p_df = pr[["date", "code"]].copy()
    p_df["score"] = pred_v
    ic = _eval.rank_ic(_pred_wide(p_df), lab).dropna()
    m = _eval.ic_metrics(ic)
    return {"shuffled_ic": m["mean_ic"], "icir": m["icir"], "n": m["n"]}


# ---------------------------------------------------------------------------
# 5. 成本敏感性
# ---------------------------------------------------------------------------
def cost_sensitivity(cfg: dict, daily: pd.DataFrame, pred: pd.DataFrame,
                     slippages: tuple[float, ...] = (0.0005, 0.001, 0.002),
                     horizon: int = 5, benchmark=None) -> pd.DataFrame:
    """滑点三档敏感性：返回每年化/超额/期末权益。"""
    from ..strategies import baselines as B

    sfn = _lgbm.make_lgbm_score_fn(pred)
    rows = []
    for s in slippages:
        c2 = copy.deepcopy(cfg)
        c2.setdefault("costs", {})["slippage_rate"] = float(s)
        res, _ = B.run_backtest(c2, daily, sfn, strategy_id="lgbm", benchmark=benchmark, report=False)
        sm = res.summary()
        rows.append({"slippage": float(s), "annual_return": sm["annual_return"],
                     "excess_annual": sm["excess_annual"], "final_equity": sm["final_equity"],
                     "max_drawdown": sm["max_drawdown"], "trades": sm["trades"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 汇总报告
# ---------------------------------------------------------------------------
def _pct(x) -> str:
    try:
        v = float(x)
        return f"{v:.2%}" if np.isfinite(v) else "-"
    except Exception:  # noqa: BLE001
        return "-"


def build_s3_eval_report(out_path: str | Path, *, date: str, importance: pd.DataFrame,
                         is_ic: dict, oos: dict, yearly: pd.DataFrame, ablation: dict,
                         baseline_ic: float, shuffle: dict, cost: pd.DataFrame,
                         excess_annual: float, threshold: float = 0.05) -> tuple[dict, Path]:
    """写 outputs/s3_eval_{date}.md 并返回结论 dict。"""
    passed_excess = bool(np.isfinite(excess_annual) and excess_annual > threshold)
    passed_shuffle = bool(np.isfinite(shuffle.get("shuffled_ic", float("nan")))
                          and abs(shuffle["shuffled_ic"]) < 0.05)
    passed_ablation = bool(np.isfinite(ablation.get("mean_ic", float("nan"))))
    passed = bool(passed_excess and passed_shuffle and passed_ablation
                  and np.isfinite(oos.get("mean_ic", float("nan"))) and oos["mean_ic"] > 0)
    verdict = "通过" if passed else "不通过"
    lines = [f"# S3 模型评估与防过拟合检查（{date}）", "",
             f"**结论：{verdict}**", ""]
    if not passed:
        reasons = []
        if not passed_excess:
            reasons.append(f"样本外年化超额 {_pct(excess_annual)} 未超过 {threshold:.0%} 门槛")
        if not passed_shuffle:
            reasons.append("随机标签 IC 偏离 0")
        if not (np.isfinite(oos.get("mean_ic", float("nan"))) and oos["mean_ic"] > 0):
            reasons.append("样本外 RankIC 非正")
        lines += ["原因：" + "；".join(reasons) + "。下一步：回退 S2 基线，不调参救结果。", ""]

    lines += ["## 1. 特征重要性 Top20（gain 平均）", "",
              "| 排名 | 特征 | 平均 gain | 占比 |", "|---|---|---|---|"]
    for i, r in enumerate(importance.itertuples(), 1):
        lines.append(f"| {i} | {r.feature} | {r.gain:.2f} | {_pct(r.pct)} |")

    lines += ["", "## 2. 样本内 vs 样本外 IC", "",
              "| 口径 | 平均 RankIC | ICIR | 期数 |", "|---|---|---|---|",
              f"| 样本内（单模型训练区间自评） | {is_ic.get('insample_ic', float('nan')):.4f} | "
              f"{is_ic.get('icir', float('nan')):.3f} | {is_ic.get('n', 0)} |",
              f"| 样本外（walk-forward 预测区间） | {oos.get('mean_ic', float('nan')):.4f} | "
              f"{oos.get('icir', float('nan')):.3f} | {oos.get('n', 0)} |", ""]

    lines += ["## 3. 分年度超额表", "", "| 年度 | 策略收益 | 基准收益 | 超额 | 最大回撤 |", "|---|---|---|---|---|"]
    for r in yearly.itertuples():
        lines.append(f"| {r.year} | {_pct(r.strategy)} | {_pct(r.benchmark)} | {_pct(r.excess)} | {_pct(r.max_drawdown)} |")

    lines += ["", "## 4. 消融与随机标签", "",
              f"- 基线 walk-forward 样本外 IC：{baseline_ic:.4f}",
              f"- 去掉 Top5 重要特征后样本外 IC：{ablation.get('mean_ic', float('nan')):.4f}"
              f"（特征：{', '.join(ablation.get('dropped_features', []))}）",
              f"- 随机打乱标签后样本外 IC：{shuffle.get('shuffled_ic', float('nan')):.4f}"
              f"（应≈0，当前{'通过' if passed_shuffle else '未通过'}）", ""]

    lines += ["## 5. 成本敏感性（滑点三档）", "", "| 单边滑点 | 年化收益 | 年化超额 | 期末权益 | 最大回撤 | 成交笔数 |",
              "|---|---|---|---|---|---|"]
    for r in cost.itertuples():
        lines.append(f"| {_pct(r.slippage)} | {_pct(r.annual_return)} | {_pct(r.excess_annual)} | "
                     f"{r.final_equity:.2f} | {_pct(r.max_drawdown)} | {r.trades} |")
    lines += ["", "说明：本报告由 `liang.model.evaluate` 自动生成；S3 样本外超额须 > 5% 才允许进入 S4。", ""]
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    conclusion = {"verdict": verdict, "passed": passed, "excess_annual": excess_annual,
                  "oos_ic": oos.get("mean_ic"), "shuffled_ic": shuffle.get("shuffled_ic"),
                  "ablation_ic": ablation.get("mean_ic"), "path": str(path)}
    return conclusion, path


def full_s3_eval(cfg: dict, daily: pd.DataFrame, pred: pd.DataFrame | None = None,
                 params: dict | None = None, horizon: int = 5, step: int = 40,
                 train_min_days: int = 100, train_window_days: int = 250,
                 benchmark=None, out_path: str | Path | None = None,
                 threshold: float = 0.05) -> dict:
    """一键完成 S3 评估：训练（若没给预测）→ 各检查 → 写报告 → 返回结论 dict。"""
    from ..strategies import baselines as B

    if benchmark is None:
        benchmark = B.get_benchmark(cfg, daily)
    infos: list[dict] = []
    if pred is None:
        pred, infos = _lgbm.walk_forward_train(daily, horizon=horizon, step=step,
                                               train_min_days=train_min_days,
                                               train_window_days=train_window_days,
                                               params=params, benchmark=benchmark, return_info=True)
    if len(pred) == 0:
        raise RuntimeError("S3 评估：没有可用的预测（训练样本不足）")
    imp = aggregate_importance(infos, top_n=20) if infos else pd.DataFrame(columns=["feature", "gain", "pct"])
    oos = oos_ic(pred, daily, horizon=horizon, benchmark=benchmark)
    is_ic = insample_model_ic(daily, params=params, horizon=horizon, benchmark=benchmark)
    sfn = _lgbm.make_lgbm_score_fn(pred)
    res, _ = B.run_backtest(cfg, daily, sfn, strategy_id="lgbm", benchmark=benchmark, report=False)
    ex_annual = float(res.summary()["excess_annual"])
    yearly = yearly_excess_table(res)
    top5 = list(imp["feature"].head(5))
    ablation = ablation_drop_features(daily, top5, horizon=horizon, params=params, step=step,
                                      train_min_days=train_min_days, train_window_days=train_window_days,
                                      benchmark=benchmark)
    ablation["dropped_features"] = top5
    shuffle = shuffle_label_ic(daily, horizon=horizon, params=params, benchmark=benchmark)
    cost = cost_sensitivity(cfg, daily, pred, benchmark=benchmark)
    date = str(pd.to_datetime(daily["date"]).max())[:10]
    if out_path is None:
        out_path = _config.outputs_dir(cfg, f"s3_eval_{date}.md")
    conclusion, path = build_s3_eval_report(
        out_path, date=date, importance=imp, is_ic=is_ic, oos=oos, yearly=yearly, ablation=ablation,
        baseline_ic=float(oos.get("mean_ic", float("nan"))), shuffle=shuffle, cost=cost,
        excess_annual=ex_annual, threshold=threshold)
    conclusion["oos"] = oos
    conclusion["yearly"] = yearly
    conclusion["cost"] = cost
    conclusion["importance"] = imp
    return conclusion


__all__ = [
    "aggregate_importance", "oos_ic", "insample_model_ic", "yearly_excess_table",
    "ablation_drop_features", "shuffle_label_ic", "cost_sensitivity", "build_s3_eval_report",
    "full_s3_eval",
]