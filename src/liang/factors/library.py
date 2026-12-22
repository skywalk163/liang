"""因子库 v0：18 个量价因子（表达式字符串 + 方向 + 分组 + 公式说明）。

约定：
  - 每个因子的 expr 只用 expr.BASE_FIELDS 里的价量字段（open/high/low/close/pre_close/volume/amount/turnover）。
  - direction = 预期 IC 的方向（+1 表示因子值越大未来收益越高；-1 表示越小越好）。
    `compute_frame(..., orient=True)` 会把因子值乘以 direction，得到「越大越好」的统一得分。
  - 计算只用到 T 日收盘及之前的数据（滚动窗口），T 日盘后可得，无未来函数。
  - 落盘：`data/factors/factors_{date}.parquet`（列：date, code, <因子名...>；每个交易日一份，支持增量）。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as _config
from ..data import store
from . import expr as _expr


@dataclass(frozen=True)
class Factor:
    name: str
    expr: str
    direction: int = 1
    group: str = "price"
    description: str = ""


_SPECS: list[Factor] = [
    Factor("rev_20", "-pct(close, 20)", 1, "reversal", "20 日反转：过去 20 日跌幅越大得分越高"),
    Factor("mom_60", "pct(close, 60)", 1, "momentum", "60 日动量：过去 60 日涨幅"),
    Factor("mom_120", "pct(close, 120)", 1, "momentum", "120 日动量：过去 120 日涨幅"),
    Factor("vol_20", "ts_std(pct(close, 1), 20)", -1, "volatility", "20 日收益波动率（低波动更优）"),
    Factor("turnover_mean_20", "ts_mean(turnover, 20)", -1, "liquidity", "20 日平均换手率（低换手更优）"),
    Factor("turnover_chg_5_20", "ts_mean(turnover, 5) / ts_mean(turnover, 20) - 1", -1, "liquidity",
           "换手率变化：近 5 日均换手 / 20 日均换手 - 1（缩量更优）"),
    Factor("pv_corr_20", "corr(pct(close, 1), pct(volume, 1), 20)", -1, "volume_price",
           "20 日量价相关性（量价背离更优）"),
    Factor("log_amount_20", "log(ts_mean(amount, 20))", -1, "liquidity", "20 日平均成交额的对数（小流动性溢价）"),
    Factor("amihud_20", "ts_mean(abs(pct(close, 1)) / (amount + 1), 20) * 1e9", 1, "liquidity",
           "Amihud 非流动性：20 日平均 |日收益|/成交额（非流动性溢价）"),
    Factor("shadow_ratio_20", "ts_mean((high - low - abs(close - open)) / (high - low + 1e-9), 20)", -1,
           "volume_price", "20 日平均上下影线占比（影线长说明抛压/分歧大）"),
    Factor("intraday_ret_20", "ts_mean(close / open - 1, 20)", -1, "reversal", "20 日日内收益均值（日内追高反转）"),
    Factor("overnight_ret_20", "ts_mean(open / pre_close - 1, 20)", -1, "reversal", "20 日隔夜收益均值"),
    Factor("rsi_14", "rsi(close, 14)", -1, "reversal", "14 日 RSI（超买反转）"),
    Factor("boll_pos_20", "(close - ts_mean(close, 20)) / (2 * ts_std(close, 20) + 1e-9)", -1, "reversal",
           "布林带位置：(close - MA20) / (2×STD20)"),
    Factor("aap_20", "volume / ts_mean(volume, 20) - 1", -1, "volume_price", "异常成交量 AAP：当日量 / 20 日均量 - 1"),
    Factor("alpha006", "-corr(open, volume, 10)", 1, "alpha101", "Alpha101 #006：-corr(open, volume, 10)"),
    Factor("alpha012", "sign(delta(volume, 1)) * (-delta(close, 1))", 1, "alpha101",
           "Alpha101 #012：sign(Δvolume) × (-Δclose)"),
    Factor("alpha033", "-rank(open / close)", 1, "alpha101", "Alpha101 #033 简化：-rank(open / close)"),
]

LIBRARY: dict[str, Factor] = {f.name: f for f in _SPECS}

DEFAULT_FACTOR_NAMES: list[str] = list(LIBRARY)


def get_factor(name: str) -> Factor:
    if name not in LIBRARY:
        raise KeyError(f"未知因子: {name}（可用：{', '.join(LIBRARY)}）")
    return LIBRARY[name]


def factor_dict() -> pd.DataFrame:
    """因子字典：名称/方向/分组/表达式/依赖字段/公式说明。"""
    rows = []
    for f in _SPECS:
        rows.append({
            "name": f.name,
            "direction": f.direction,
            "group": f.group,
            "expr": f.expr,
            "fields": ",".join(_expr.expr_fields(f.expr)),
            "description": f.description,
        })
    return pd.DataFrame(rows)


def compute_all(panel: dict[str, pd.DataFrame], names: list[str] | None = None,
                orient: bool = False) -> dict[str, pd.DataFrame]:
    """计算一批因子，返回 {name: date×code 宽表}。orient=True 时乘上 direction。"""
    names = list(names) if names else DEFAULT_FACTOR_NAMES
    out: dict[str, pd.DataFrame] = {}
    for nm in names:
        f = get_factor(nm)
        val = _expr.eval_expr(f.expr, panel)
        if orient:
            val = val * f.direction
        out[nm] = val
    return out


def compute_frame(daily: pd.DataFrame, names: list[str] | None = None,
                  orient: bool = True, dates: list | None = None,
                  panel: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """日线长表 -> 因子长表：列 [date, code, <因子名...>]；orient=True 时已按 direction 定向。"""
    if panel is None:
        panel = _expr.to_panel(daily)
    vals = compute_all(panel, names=names, orient=orient)
    names = list(vals)
    ref = next(iter(panel.values()))
    idx = pd.MultiIndex.from_product([ref.index, ref.columns], names=["date", "code"])
    wide = pd.DataFrame({nm: vals[nm].to_numpy(dtype=float).ravel() for nm in names}, index=idx)
    df = wide.reset_index()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    if dates is not None:
        keep = {str(pd.Timestamp(d))[:10] for d in dates}
        df = df[df["date"].isin(keep)]
    df = df.sort_values(["date", "code"]).reset_index(drop=True)
    return df[["date", "code", *names]]


def factor_dir(cfg: dict) -> Path:
    return _config.data_dir(cfg, "factors")


def factor_path(cfg: dict, date: str) -> Path:
    return factor_dir(cfg) / f"factors_{str(date)[:10]}.parquet"


def write_factors(cfg: dict, date: str, df: pd.DataFrame) -> Path:
    """写入并增量合并到 data/factors/factors_{date}.parquet（同日重复写按 date+code 去重取新）。"""
    path = factor_path(cfg, date)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df["date"] = df["date"].astype(str).str[:10]
    df["code"] = df["code"].astype(str).str.zfill(6)
    if path.exists():
        try:
            old = pd.read_parquet(path)
            old["date"] = old["date"].astype(str).str[:10]
            old["code"] = old["code"].astype(str).str.zfill(6)
            df = pd.concat([old, df], ignore_index=True)
        except Exception:  # noqa: BLE001 旧文件损坏则直接覆盖
            pass
    df = df.drop_duplicates(subset=["date", "code"], keep="last").sort_values(["date", "code"])
    store.save_table(df.reset_index(drop=True), path)
    return path


def read_factors(cfg: dict, date: str) -> pd.DataFrame:
    path = factor_path(cfg, date)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def load_factors(cfg: dict, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """读取 data/factors/ 下全部快照并合并（可选闭区间过滤）。"""
    d = factor_dir(cfg)
    if not d.exists():
        return pd.DataFrame()
    files = sorted(d.glob("factors_*.parquet"))
    if not files:
        return pd.DataFrame()
    frames = []
    for p in files:
        try:
            df = pd.read_parquet(p)
            if len(df):
                frames.append(df)
        except Exception:  # noqa: BLE001
            continue
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["date"] = out["date"].astype(str).str[:10]
    out["code"] = out["code"].astype(str).str.zfill(6)
    if start:
        out = out[out["date"] >= str(start)[:10]]
    if end:
        out = out[out["date"] <= str(end)[:10]]
    return out.drop_duplicates(subset=["date", "code"], keep="last").sort_values(["date", "code"]).reset_index(drop=True)


def missing_rate(df: pd.DataFrame, names: list[str] | None = None) -> float:
    """因子整体缺失率（NaN 占比）；names 默认取 df 中数值因子列。"""
    cols = names or [c for c in df.columns if c not in ("date", "code")]
    if not cols:
        return 1.0
    return float(df[cols].isna().to_numpy().mean())


def run_factors(cfg: dict, daily: pd.DataFrame | None = None, date: str | None = None,
                all_dates: bool = False, names: list[str] | None = None,
                offline: bool = False) -> dict:
    """计算因子并落盘。date 默认取本地日线最新交易日；all_dates=True 时对全部交易日重算。"""
    if daily is None:
        daily = store.read_daily(cfg)
    if (daily is None or len(daily) == 0) and offline:
        from ..data import sources
        daily = sources.make_synthetic_daily(n_stocks=60, n_days=420, seed=2024)
        store.write_daily(daily, cfg)
    if daily is None or len(daily) == 0:
        raise RuntimeError("本地无日线数据：请先 `liang data sync` 或加 --offline")
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"]).dt.strftime("%Y-%m-%d")
    all_d = sorted(daily["date"].unique())
    date = str(date)[:10] if date else all_d[-1]
    if date not in set(all_d):
        date = max([d for d in all_d if d <= date] or [all_d[-1]])
    if all_dates:
        frame = compute_frame(daily, names=names, orient=True)
        latest = frame[frame["date"] == date].reset_index(drop=True)
        p_all = factor_dir(cfg) / "factors_all.parquet"
        p_all.parent.mkdir(parents=True, exist_ok=True)
        store.save_table(frame, p_all)
        p = write_factors(cfg, date, latest)
        return {"date": date, "n_rows": int(len(latest)), "n_codes": int(latest["code"].nunique()),
                "n_factors": int(len(latest.columns) - 2),
                "missing_rate": missing_rate(latest), "path": str(p), "all_path": str(p_all)}
    frame = compute_frame(daily, names=names, orient=True, dates=[date])
    p = write_factors(cfg, date, frame)
    return {"date": date, "n_rows": int(len(frame)), "n_codes": int(frame["code"].nunique()),
            "n_factors": int(len(frame.columns) - 2), "missing_rate": missing_rate(frame),
            "path": str(p)}


def cmd_factor_run(args) -> int:
    cfg = args.cfg
    offline = bool(getattr(args, "offline", False))
    date = getattr(args, "date", None)
    res = run_factors(cfg, date=date, all_dates=bool(getattr(args, "all", False)), offline=offline)
    print(f"[liang] 因子计算完成：date={res['date']} 股票数={res['n_codes']} 因子数={res['n_factors']} "
          f"缺失率={res['missing_rate']:.4f} -> {res['path']}")
    if res.get("all_path"):
        print(f"[liang] 全部历史因子 -> {res['all_path']}")
    return 0


__all__ = [
    "Factor", "LIBRARY", "DEFAULT_FACTOR_NAMES", "get_factor", "factor_dict", "compute_all",
    "compute_frame", "factor_dir", "factor_path", "write_factors", "read_factors", "load_factors",
    "missing_rate", "run_factors", "cmd_factor_run",
]