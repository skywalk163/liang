"""因子评价：RankIC / ICIR / IC 衰减 / 五档分层年化 / 换手 / 成本后年化。

口径：
  - 评价节奏默认 5 日（rebalance=5）：取 信号日 = 交易日序列每隔 5 日，避免同日重叠标签自相关被高估；
  - IC 为 RankIC（Spearman）：当日因子值与当日 ex_h 标签的横截面秩相关；
  - ICIR = mean(IC)/std(IC)；分层：当日按因子值分 n_groups 档（rank 后 qcut），统计各档未来收益；
  - 单调性：档位序号与各档平均收益的 Spearman 相关（>0 表示因子越大越赚，方向已在因子侧统一为越大越好）；
  - 换手：相邻调仓日 Top 档成分的替换比例；成本后 = 毛利 - 换手 × 单次往返成本率。
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as _config
from . import labels as _labels
from . import library as _library

TRADING_DAYS = 252
DEFAULT_COST_RATE = 0.003  # 单边买卖往返粗成本（含滑点/印花税/佣金）


def _wide(x) -> pd.DataFrame:
    if isinstance(x, pd.DataFrame):
        df = x.copy()
        df.index = pd.to_datetime(df.index).normalize()
        return df.sort_index()
    raise TypeError("需要 date×code 宽表")


def _align(factor: pd.DataFrame, label: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    f = _wide(factor)
    y = _wide(label)
    idx = f.index.intersection(y.index)
    cols = f.columns.intersection(y.columns)
    return f.loc[idx, cols], y.loc[idx, cols]


def rank_ic(factor: pd.DataFrame, label: pd.DataFrame, min_names: int = 5) -> pd.Series:
    """逐日 RankIC（Spearman）：先横截面 rank(pct) 再算 Pearson。"""
    f, y = _align(factor, label)
    m = f.notna() & y.notna()
    xr = f.where(m).rank(axis=1, pct=True)
    yr = y.where(m).rank(axis=1, pct=True)
    n = m.sum(axis=1)
    xd = xr.sub(xr.mean(axis=1), axis=0)
    yd = yr.sub(yr.mean(axis=1), axis=0)
    num = (xd * yd).sum(axis=1)
    den = np.sqrt((xd ** 2).sum(axis=1) * (yd ** 2).sum(axis=1))
    ic = num / den.replace(0, np.nan)
    ic[n < min_names] = np.nan
    ic.name = "rank_ic"
    return ic


def ic_metrics(ic: pd.Series, periods_per_year: float | None = None) -> dict:
    ic = pd.Series(ic).dropna().astype(float)
    n = int(len(ic))
    if n == 0:
        return {"n": 0, "mean_ic": float("nan"), "std_ic": float("nan"), "icir": float("nan"),
                "t_stat": float("nan"), "pos_ratio": float("nan"), "ir_annual": float("nan")}
    mean = float(ic.mean())
    std = float(ic.std(ddof=1)) if n > 1 else 0.0
    icir = mean / std if std > 1e-12 else float("nan")
    out = {
        "n": n, "mean_ic": mean, "std_ic": std, "icir": icir,
        "t_stat": icir * np.sqrt(n) if np.isfinite(icir) else float("nan"),
        "pos_ratio": float((ic > 0).mean()),
    }
    if periods_per_year:
        out["ir_annual"] = icir * np.sqrt(periods_per_year) if np.isfinite(icir) else float("nan")
    return out


def ic_decay(factor: pd.DataFrame, daily: pd.DataFrame, horizons: tuple[int, ...] | list[int] = (1, 5, 10, 20),
             benchmark: pd.Series | pd.DataFrame | None = None, rebalance: int = 5) -> pd.DataFrame:
    """IC 衰减：不同 horizon 上的平均 RankIC（按 rebalance 抽样信号日）。"""
    rows = []
    lab = _labels.build_labels(daily, horizons=horizons, benchmark=benchmark)
    for h in horizons:
        h = int(h)
        ic = rank_ic(factor, lab[f"ex_{h}"])
        ic = ic.iloc[::max(int(rebalance), 1)]
        m = ic_metrics(ic)
        rows.append({"horizon": h, "mean_ic": m["mean_ic"], "icir": m["icir"], "n": m["n"]})
    return pd.DataFrame(rows)


def quantile_returns(factor: pd.DataFrame, label: pd.DataFrame, n_groups: int = 5) -> pd.DataFrame:
    """逐日分档平均标签收益：index=date，columns=0..n_groups-1（0 为因子值最小档）。"""
    f, y = _align(factor, label)
    g = int(n_groups)
    out = pd.DataFrame(np.nan, index=f.index, columns=list(range(g)), dtype=float)
    for d in f.index:
        x = f.loc[d].dropna()
        yy = y.loc[d].reindex(x.index)
        ok = yy.notna()
        x, yy = x[ok], yy[ok]
        if len(x) < g or x.nunique() < g:
            continue
        r = x.rank(method="first")
        buckets = pd.qcut(r, g, labels=False)
        out.loc[d] = yy.groupby(buckets).mean().reindex(range(g)).to_numpy()
    return out


def quantile_turnover(factor: pd.DataFrame, n_groups: int = 5, rebalance: int = 5) -> float:
    """相邻调仓日 Top 档（因子值最大档）成分换手率均值。"""
    f = _wide(factor).iloc[::max(int(rebalance), 1)]
    prev: set | None = None
    turns: list[float] = []
    for d in f.index:
        x = f.loc[d].dropna()
        if len(x) < n_groups:
            continue
        k = max(int(np.ceil(len(x) / n_groups)), 1)
        cur = set(x.sort_values(ascending=False).index[:k].astype(str))
        if prev:
            turns.append(1.0 - len(cur & prev) / max(len(prev), 1))
        prev = cur
    return float(np.mean(turns)) if turns else float("nan")


def quantile_summary(qret: pd.DataFrame, periods_per_year: float) -> dict:
    """分层年化：各档年化收益（均值 × 期数/年）、单调性、多空年化。"""
    if qret is None or len(qret) == 0:
        return {"n": 0}
    means = qret.mean(axis=0, skipna=True)
    ann = means * periods_per_year
    g = len(means)
    valid = means.dropna()
    mono = float(pd.Series(valid.index, index=valid.index).corr(valid, method="spearman")) if len(valid) >= 3 else float("nan")
    return {
        "n": int(qret.notna().any(axis=1).sum()),
        "group_annual": {int(k): float(v) for k, v in ann.items()},
        "top_annual": float(ann.iloc[-1]) if len(ann) else float("nan"),
        "bottom_annual": float(ann.iloc[0]) if len(ann) else float("nan"),
        "long_short_annual": float(ann.iloc[-1] - ann.iloc[0]) if len(ann) >= 2 else float("nan"),
        "monotonicity": mono,
    }


def evaluate_factor(factor: pd.DataFrame, labels: dict[str, pd.DataFrame] | pd.DataFrame,
                    horizon: int = 5, n_groups: int = 5, rebalance: int = 5,
                    cost_rate: float = DEFAULT_COST_RATE, kind: str = "ex") -> dict:
    """单个因子评价。labels 可为 build_labels 的字典或直接的 date×code 宽表。"""
    if isinstance(labels, dict):
        label = labels[f"{kind}_{int(horizon)}"]
    else:
        label = labels
    ppy = TRADING_DAYS / max(int(rebalance), 1)
    ic = rank_ic(factor, label).iloc[::max(int(rebalance), 1)]
    m = ic_metrics(ic, periods_per_year=ppy)
    qret = quantile_returns(_wide(factor).iloc[::max(int(rebalance), 1)], label.iloc[::max(int(rebalance), 1)],
                            n_groups=n_groups)
    qs = quantile_summary(qret, ppy)
    to = quantile_turnover(factor, n_groups=n_groups, rebalance=rebalance)
    top = qs.get("top_annual", float("nan"))
    net = top - to * cost_rate * ppy if np.isfinite(top) and np.isfinite(to) else float("nan")
    return {
        "horizon": int(horizon), "n": m["n"], "mean_ic": m["mean_ic"], "icir": m["icir"],
        "t_stat": m["t_stat"], "pos_ratio": m["pos_ratio"], "monotonicity": qs.get("monotonicity", float("nan")),
        "top_annual": top, "bottom_annual": qs.get("bottom_annual", float("nan")),
        "long_short_annual": qs.get("long_short_annual", float("nan")),
        "turnover": to, "net_top_annual": net,
        "group_annual": qs.get("group_annual", {}),
    }


def sample_dates(dates: pd.Index, rebalance: int = 5) -> pd.Index:
    return pd.DatetimeIndex(sorted(pd.to_datetime(dates)))[::max(int(rebalance), 1)]


def evaluate_frame(frame: pd.DataFrame, labels: dict[str, pd.DataFrame] | pd.DataFrame,
                   horizon: int = 5, n_groups: int = 5, rebalance: int = 5,
                   cost_rate: float = DEFAULT_COST_RATE, names: list[str] | None = None) -> pd.DataFrame:
    """对因子长表（date, code, <factor...>，已定向）批量评价，返回汇总表。"""
    df = frame.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["code"] = df["code"].astype(str).str.zfill(6)
    fcols = names or [c for c in df.columns if c not in ("date", "code")]
    rows = []
    for nm in fcols:
        w = df.pivot_table(index="date", columns="code", values=nm, aggfunc="last").sort_index()
        r = evaluate_factor(w, labels, horizon=horizon, n_groups=n_groups, rebalance=rebalance, cost_rate=cost_rate)
        r["factor"] = nm
        rows.append(r)
    out = pd.DataFrame(rows)
    front = ["factor", "horizon", "n", "mean_ic", "icir", "t_stat", "pos_ratio", "monotonicity",
             "top_annual", "bottom_annual", "long_short_annual", "turnover", "net_top_annual"]
    return out[front + [c for c in out.columns if c not in front]]


def write_factor_eval_report(ev: pd.DataFrame, path: str | Path, meta: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# 因子评价报告", ""]
    for k, v in (meta or {}).items():
        lines.append(f"- {k}: {v}")
    lines += ["", "| 因子 | RankIC | ICIR | t | 单调性 | 头部年化 | 多空年化 | 换手 | 成本后头部年化 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in ev.itertuples():
        lines.append(
            f"| {r.factor} | {r.mean_ic:.4f} | {r.icir:.3f} | {r.t_stat:.2f} | {r.monotonicity:.2f} | "
            f"{r.top_annual:.2%} | {r.long_short_annual:.2%} | {r.turnover:.2%} | {r.net_top_annual:.2%} |")
    lines += ["", "注：IC 为 RankIC（信号日每 5 日抽样，标签为未来 5 日超额收益，相对中证800 或全A等权）；"
                  "成本按单次往返 0.3% 估算。", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def full_factor_eval(cfg: dict, daily: pd.DataFrame, benchmark: pd.Series | pd.DataFrame | None = None,
                     horizon: int = 5, rebalance: int = 5, out_path: str | Path | None = None,
                     names: list[str] | None = None) -> tuple[pd.DataFrame, Path]:
    """全流程：因子库 -> 标签 -> 评价表 -> outputs/factor_eval_{date}.md。"""
    from . import expr as _expr

    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"]).dt.normalize()
    panel = _expr.to_panel(daily)
    frame = _library.compute_frame(daily, names=names, orient=True, panel=panel)
    lab = _labels.build_labels(daily, horizons=(horizon,), benchmark=benchmark)
    ev = evaluate_frame(frame, lab, horizon=horizon, rebalance=rebalance, names=names)
    date = str(daily["date"].max())[:10]
    if out_path is None:
        out_path = _config.outputs_dir(cfg, f"factor_eval_{date}.md")
    meta = {
        "日期": date, "股票数": int(daily["code"].nunique()), "交易日数": int(daily["date"].nunique()),
        "调仓频率": f"{rebalance} 日", "标签": f"未来 {horizon} 日超额收益（{'中证800' if benchmark is not None else '全A等权'}）",
    }
    write_factor_eval_report(ev, out_path, meta=meta)
    return ev, Path(out_path)


__all__ = [
    "TRADING_DAYS", "DEFAULT_COST_RATE", "rank_ic", "ic_metrics", "ic_decay", "quantile_returns",
    "quantile_turnover", "quantile_summary", "evaluate_factor", "evaluate_frame",
    "write_factor_eval_report", "full_factor_eval", "sample_dates",
]