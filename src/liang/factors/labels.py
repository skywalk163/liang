"""标签：未来 h 日收益 / 超额收益（对齐约定：T 日收盘后算的因子，只能预测 T+h 才实现的收益）。

- `forward_return(daily, h)`：date×code 宽表，close[t+h]/close[t] - 1（T 日收盘后可得因子 → T+h 收盘才知道标签）。
- `build_labels(daily, horizons=(1,5,10,20), benchmark=None)`：
    fwd_{h}：未来 h 日原始收益；
    ex_{h} ：超额收益 —— 给了 benchmark（指数收盘价 Series）就减指数未来 h 日收益，
             否则减当日全 A 等权平均未来 h 日收益（横截面去均值）。
- `labels_long(...)`：长表 [date, code, fwd_1, ex_1, fwd_5, ex_5, ...]，便于拼接与落盘。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_HORIZONS: tuple[int, ...] = (1, 5, 10, 20)


def _close_wide(daily: pd.DataFrame) -> pd.DataFrame:
    df = daily.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["code"] = df["code"].astype(str).str.zfill(6)
    w = df.pivot_table(index="date", columns="code", values="close", aggfunc="last").sort_index()
    w = w.sort_index(axis=1)
    w.index.name = "date"
    w.columns.name = None
    return w.astype(float)


def forward_return(daily: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """date×code 宽表：未来 horizon 日收益 close[t+h]/close[t]-1（最后 h 行为 NaN）。"""
    h = int(horizon)
    if h < 1:
        raise ValueError("horizon 必须 >= 1")
    c = _close_wide(daily)
    out = c.shift(-h) / c - 1.0
    out.index.name = "date"
    return out


def benchmark_forward(benchmark: pd.Series | pd.DataFrame, dates: pd.Index, horizon: int = 5) -> pd.Series:
    """指数未来 h 日收益（按交易日的位置 shift，与宽表 index 对齐）。"""
    if isinstance(benchmark, pd.DataFrame):
        benchmark = benchmark.set_index("date")["close"]
    b = benchmark.copy()
    b.index = pd.to_datetime(b.index).normalize()
    b = b.sort_index()
    # 只在给定交易日序列上做位移，避免按自然日错位
    b = b.reindex(pd.DatetimeIndex(dates)).astype(float)
    fwd = b.shift(-int(horizon)) / b - 1.0
    return fwd


def build_labels(daily: pd.DataFrame, horizons: tuple[int, ...] | list[int] = DEFAULT_HORIZONS,
                 benchmark: pd.Series | pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """返回 {'fwd_{h}': 宽表, 'ex_{h}': 宽表} 字典。"""
    c = _close_wide(daily)
    out: dict[str, pd.DataFrame] = {}
    for h in horizons:
        h = int(h)
        fwd = c.shift(-h) / c - 1.0
        if benchmark is not None:
            bf = benchmark_forward(benchmark, c.index, h)
            ex = fwd.sub(bf, axis=0)
        else:
            ex = fwd.sub(fwd.mean(axis=1), axis=0)  # 全 A 等权去均值
        ex.index.name = "date"
        out[f"fwd_{h}"] = fwd
        out[f"ex_{h}"] = ex
    return out


def labels_long(daily: pd.DataFrame, horizons: tuple[int, ...] | list[int] = DEFAULT_HORIZONS,
                benchmark: pd.Series | pd.DataFrame | None = None) -> pd.DataFrame:
    """长表：date, code, fwd_h..., ex_h..."""
    c = _close_wide(daily)
    lab = build_labels(daily, horizons=horizons, benchmark=benchmark)
    idx = pd.MultiIndex.from_product([c.index, c.columns], names=["date", "code"])
    cols = []
    for h in horizons:
        h = int(h)
        cols.append(lab[f"fwd_{h}"].to_numpy(dtype=float).ravel())
        cols.append(lab[f"ex_{h}"].to_numpy(dtype=float).ravel())
    df = pd.DataFrame(np.column_stack(cols), index=idx,
                      columns=[f"{k}_{int(h)}" for h in horizons for k in ("fwd", "ex")]).reset_index()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    return df.sort_values(["date", "code"]).reset_index(drop=True)


__all__ = ["DEFAULT_HORIZONS", "forward_return", "benchmark_forward", "build_labels", "labels_long"]