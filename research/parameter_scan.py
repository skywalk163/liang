#!/usr/bin/env python
"""向量化参数扫描框架（T-1257）。

目标：在不跑事件驱动逐笔循环的前提下，用矩阵/面板运算一次评估大量参数组合
（``top_k`` / ``rebalance_days`` / 交易成本等），输出 tidy 结果表并落盘报告。

口径（与 ``backtest.xcheck`` 的独立向量化实现保持一致，便于交叉校验）：
- 信号日 ``t`` 收盘按 ``score`` 排名；``t+1``（下一交易日）开盘换仓；
- 每次调仓：先按开盘价卖出全部旧仓（扣 ``cost_bps/2``），再等权买入新 TopK（扣 ``cost_bps/2``）；
- 持有期内每日按收盘价估值；停牌/缺失价格用过去值前向填充（因果），买入日必须开盘价有效；
- 不做整手取整 / 最低佣金（事件驱动引擎会做，所以两者只是量级一致，不要求逐分相等）。

严格无未来函数：T 日信号只使用 T 日及以前可得的数据（默认打分复用 ``strategies.baselines``
的因果滚动因子）；同时调仓只在 ``t -> t+1`` 发生。

接口：
- :func:`expand_param_grid` —— 参数网格展开（dict of lists / list[dict]）。
- :func:`default_score_panel` —— 默认 S1 三因子复合打分宽表（date×code），严格因果。
- :func:`scan_parameter_grid` —— 向量化网格扫描，返回排序后的 tidy DataFrame。
- :func:`write_scan_report` —— 写 ``outputs/reports/scan_*.csv/.md/.json``（原子替换）。

全部为本地离线研究，不联网、不接实盘、不产生真实委托。
"""
from __future__ import annotations

import itertools
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

# --- 动态加载入口自举：保证 `liang` 包可导入 ---------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from liang.backtest import metrics as M  # noqa: E402
from liang.data import store  # noqa: E402

# 指标列（统一命名；文档见 docs/向量化参数扫描.md）
METRIC_COLS = ["total_return", "annual_return", "benchmark_return", "benchmark_annual",
               "excess_annual", "max_drawdown", "sharpe", "avg_turnover",
               "n_rebalances", "n_trades", "days"]
DEFAULT_MAX_COMBOS = 500
DEFAULT_COST_BPS = 12.0  # 与 backtest.xcheck 默认 cost_rate=0.0012（双边 12bp）一致
DEFAULT_GRID = {"top_k": [5, 10], "rebalance_days": [5, 10]}


# ---------------------------------------------------------------------------
# 参数网格
# ---------------------------------------------------------------------------
def expand_param_grid(param_grid) -> list[dict]:
    """展开参数网格。

    - ``dict``：值为列表/元组/ndarray 时做笛卡尔积（标量视为单元素）；空 dict 或某键为空列表 → 空网格；
    - ``list[dict]``：逐项校验为 dict，去重（按排序后的 JSON 键）保序；
    - 其余类型 / 非法条目 → ``ValueError``。
    """
    if param_grid is None:
        raise ValueError("参数网格为空：param_grid 不能为 None")
    combos: list[dict] = []
    if isinstance(param_grid, dict):
        if not param_grid:
            raise ValueError("参数网格为空：param_grid 不能是空字典")
        keys = list(param_grid.keys())
        value_lists: list[list] = []
        for k in keys:
            v = param_grid[k]
            if isinstance(v, (list, tuple, np.ndarray)):
                value_lists.append(list(v))
            else:
                value_lists.append([v])
        for k, vals in zip(keys, value_lists):
            if len(vals) == 0:
                raise ValueError(f"参数网格为空：参数 {k!r} 的候选值列表为空")
        for tup in itertools.product(*value_lists):
            combos.append({k: _py(v) for k, v in zip(keys, tup)})
    elif isinstance(param_grid, (list, tuple)):
        if len(param_grid) == 0:
            raise ValueError("参数网格为空：param_grid 列表为空")
        for i, item in enumerate(param_grid):
            if not isinstance(item, dict) or len(item) == 0:
                raise ValueError(f"参数网格非法：第 {i} 项必须是冻结的非空 dict")
            combos.append({str(k): _py(v) for k, v in item.items()})
    else:
        raise ValueError(f"参数网格非法：期望 dict 或 list[dict]，得到 {type(param_grid).__name__}")

    if not combos:
        raise ValueError("参数网格为空：没有可评估的参数组合")
    # 去重（保序）
    seen: set[str] = set()
    out: list[dict] = []
    for c in combos:
        key = json.dumps(c, sort_keys=True, ensure_ascii=False, default=str)
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def _py(v):
    """把 numpy 标量转成 Python 原生类型（便于 JSON 序列化）。"""
    if isinstance(v, np.generic):
        return v.item()
    return v


def _out_value(v):
    """输出参数列的可排序/JSON 友好值：dict/list → 排序 JSON 字符串。"""
    v = _py(v)
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(v, sort_keys=True, ensure_ascii=False, default=str)
    return v


def _default_cost_bps(cfg: dict | None) -> float:
    if not cfg:
        return DEFAULT_COST_BPS
    c = cfg.get("costs") or {}
    try:
        rt = (float(c.get("commission_rate", 0.0)) * 2.0
              + float(c.get("stamp_tax_rate", 0.0))
              + float(c.get("slippage_rate", 0.0)) * 2.0)
        if rt > 0:
            return rt * 10000.0
    except (TypeError, ValueError):
        pass
    return DEFAULT_COST_BPS


def _resolve_combo(combo: dict, cfg: dict | None, cost_bps: float | None) -> tuple[dict, int, int, float]:
    """校验单个组合 → (输出参数 dict, top_k, rebalance_days, cost_bps)。"""
    b = (cfg or {}).get("backtest", {}) or {}
    p = dict(combo)
    tk_raw = p.get("top_k", b.get("top_k", 10))
    rb_raw = p.get("rebalance_days", b.get("rebalance_days", 5))
    cb_raw = p.get("cost_bps", cost_bps if cost_bps is not None else _default_cost_bps(cfg))

    try:
        if isinstance(tk_raw, bool) or float(tk_raw) != int(tk_raw):
            raise ValueError
        top_k = int(tk_raw)
    except (TypeError, ValueError):
        raise ValueError(f"非法参数 top_k={tk_raw!r}：必须是正整数") from None
    try:
        if isinstance(rb_raw, bool) or float(rb_raw) != int(rb_raw):
            raise ValueError
        rebalance = int(rb_raw)
    except (TypeError, ValueError):
        raise ValueError(f"非法参数 rebalance_days={rb_raw!r}：必须是正整数") from None
    try:
        cost = float(cb_raw)
    except (TypeError, ValueError):
        raise ValueError(f"非法参数 cost_bps={cb_raw!r}：必须是非负数值") from None
    if top_k < 1:
        raise ValueError(f"非法参数 top_k={top_k}：必须 >= 1")
    if rebalance < 1:
        raise ValueError(f"非法参数 rebalance_days={rebalance}：必须 >= 1")
    if not math.isfinite(cost) or cost < 0:
        raise ValueError(f"非法参数 cost_bps={cost}：必须是非负有限数值")

    p["top_k"] = top_k
    p["rebalance_days"] = rebalance
    p["cost_bps"] = cost
    return p, top_k, rebalance, cost


# ---------------------------------------------------------------------------
# 数据与打分面板
# ---------------------------------------------------------------------------
def _normalize_daily(daily: pd.DataFrame) -> pd.DataFrame:
    if daily is None or len(daily) == 0:
        raise ValueError("日线为空：无法进行参数扫描")
    need = {"date", "code", "open", "close"}
    missing = sorted(need - set(daily.columns))
    if missing:
        raise ValueError(f"日线缺少必要列：{missing}")
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d["code"] = d["code"].astype(str).str.zfill(6)
    d = store.apply_adj_prices(d)
    d = d.drop_duplicates(["date", "code"], keep="last")
    return d.sort_values(["date", "code"]).reset_index(drop=True)


def _coerce_score_panel(panel: pd.DataFrame, code_cols=None) -> pd.DataFrame:
    if not isinstance(panel, pd.DataFrame):
        raise ValueError("score_panel 必须是 date×code 的 DataFrame")
    w = panel.copy()
    w.index = pd.DatetimeIndex(pd.to_datetime(w.index)).normalize()
    w.columns = [str(c).zfill(6) for c in w.columns]
    w = w.sort_index()
    if code_cols is not None:
        w = w.reindex(columns=[str(c).zfill(6) for c in code_cols])
    return w.astype(float)


def default_score_panel(daily: pd.DataFrame, factor_names: list[str] | None = None,
                        weights: dict | list | None = None) -> pd.DataFrame:
    """默认因果打分宽表（date×code）：S1 三因子等权复合（复用 ``baselines.make_score_fn``）。

    每个日期的截面分数只依赖该日及以前的滚动因子，不含未来信息。
    """
    from liang.strategies import baselines as B

    d = _normalize_daily(daily)
    names = list(factor_names or B.S1_FACTORS)
    fn = B.make_score_fn(d, names, weights=weights)
    dates = sorted(pd.DatetimeIndex(d["date"].unique()))
    cols = sorted(d["code"].unique())
    rows = {}
    for ts in dates:
        s = fn(ts)
        if s is None or len(s) == 0:
            rows[ts] = pd.Series(np.nan, index=cols, dtype=float)
        else:
            s = pd.Series(s, dtype=float).dropna()
            s.index = s.index.astype(str).str.zfill(6)
            rows[ts] = s.reindex(cols)
    panel = pd.DataFrame.from_dict(rows, orient="index")
    panel.index = pd.DatetimeIndex(panel.index).normalize()
    panel = panel.reindex(index=pd.DatetimeIndex(dates), columns=cols).astype(float)
    return panel


def _score_panel_from_fn(score_fn, dates, codes) -> pd.DataFrame:
    codes = [str(c).zfill(6) for c in codes]
    rows = {}
    for ts in dates:
        s = score_fn(ts)
        if s is None:
            rows[ts] = pd.Series(np.nan, index=codes, dtype=float)
            continue
        s = pd.Series(s, dtype=float).dropna()
        s.index = s.index.astype(str).str.zfill(6)
        rows[ts] = s.reindex(codes)
    panel = pd.DataFrame.from_dict(rows, orient="index")
    panel.index = pd.DatetimeIndex(panel.index).normalize()
    return panel.reindex(index=pd.DatetimeIndex(dates), columns=codes).astype(float)


def _benchmark_series(daily: pd.DataFrame, dates: list[pd.Timestamp], benchmark=None,
                      cfg: dict | None = None) -> pd.Series:
    """对齐到 dates 的基准收盘价序列；缺省用全市场等权代理（与 baselines.get_benchmark 一致）。"""
    b = None
    if benchmark is not None:
        if isinstance(benchmark, pd.DataFrame):
            df = benchmark.copy()
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"]).dt.normalize()
                df = df.set_index("date")
            col = "close" if "close" in df.columns else df.columns[-1]
            b = pd.to_numeric(df[col], errors="coerce").astype(float)
        else:
            b = pd.Series(benchmark, dtype=float)
        b.index = pd.DatetimeIndex(pd.to_datetime(b.index)).normalize()
        b = b.sort_index()
    elif cfg is not None:
        try:
            from liang.strategies import baselines as B
            b = B.get_benchmark(cfg, daily)
            b.index = pd.DatetimeIndex(pd.to_datetime(b.index)).normalize()
            b = b.sort_index()
        except Exception:  # noqa: BLE001
            b = None
    if b is None or len(b) == 0:
        close = daily.pivot_table(index="date", columns="code", values="close", aggfunc="last").sort_index()
        first = close.bfill().iloc[0]
        b = (close / first).mean(axis=1) * 1000.0
    out = b.reindex(pd.DatetimeIndex(dates)).ffill().bfill()
    return out.astype(float)


# ---------------------------------------------------------------------------
# 向量化组合评估
# ---------------------------------------------------------------------------
def _exec_indices(n: int, rebalance: int, warmup: int) -> list[int]:
    """执行日索引 i：信号日 s=i-1，s>=warmup 且 (s-warmup) % rebalance == 0，i>=1。"""
    out = []
    i = max(1, warmup + 1)
    while i < n:
        out.append(i)
        i += rebalance
    return out


def _eval_combo(O: np.ndarray, C_ff: np.ndarray, O_ff: np.ndarray, S: np.ndarray,
                top_k: int, rebalance: int, cost_bps: float, initial: float,
                warmup: int, bench_total: float, bench_annual: float,
                dates: list[pd.Timestamp]) -> dict:
    n = len(dates)
    half = float(cost_bps) / 10000.0 / 2.0
    nav = np.full(n, float(initial), dtype=float)
    cash = float(initial)
    exec_idx = _exec_indices(n, rebalance, warmup)
    prev_sel: set[int] = set()
    turnover_list: list[float] = []
    n_trades = 0
    n_reb = 0

    for k, i in enumerate(exec_idx):
        j = exec_idx[k + 1] if k + 1 < len(exec_idx) else n
        s = i - 1
        row_s = S[s]
        avail = np.isfinite(O[i]) & (O[i] > 0) & np.isfinite(row_s)
        cand = np.where(avail)[0]
        if len(cand):
            order = cand[np.lexsort((cand, -row_s[cand]))][:max(1, int(top_k))]
        else:
            order = np.array([], dtype=int)
        n_reb += 1
        if len(order):
            n_trades += int(len(order))
            base_px = O[i, order]
            for dd in range(i, j):
                rel = C_ff[dd, order] / base_px
                mean_rel = float(np.nanmean(rel)) if np.isfinite(rel).any() else 0.0
                nav[dd] = cash / (1.0 + half) * mean_rel
            if j < n:
                rel_next = O_ff[j, order] / base_px
                mean_next = float(np.nanmean(rel_next)) if np.isfinite(rel_next).any() else 1.0
                cash = cash * (1.0 - half) / (1.0 + half) * mean_next
            sel = set(int(x) for x in order.tolist())
            if prev_sel:
                turnover_list.append(1.0 - len(sel & prev_sel) / float(max(1, len(prev_sel))))
            else:
                turnover_list.append(1.0)
            prev_sel = sel
        else:
            # 无可买标的：旧仓已按开盘清掉，资金保持现金直到下一次调仓
            for dd in range(i, j):
                nav[dd] = cash

    eq = pd.Series(nav, index=pd.DatetimeIndex(dates), dtype=float)
    total_ret = float(eq.iloc[-1] / initial - 1.0) if initial > 0 else 0.0
    annual = (1.0 + total_ret) ** (252.0 / max(n, 1)) - 1.0 if total_ret > -1 else -1.0
    ret = eq.pct_change().dropna()
    sharpe = float(ret.mean() / ret.std() * np.sqrt(252.0)) if len(ret) > 1 and ret.std() > 0 else 0.0
    mdd = M.max_drawdown(eq)
    return {
        "total_return": float(total_ret),
        "annual_return": float(annual),
        "benchmark_return": float(bench_total),
        "benchmark_annual": float(bench_annual),
        "excess_annual": float(annual - bench_annual),
        "max_drawdown": float(mdd),
        "sharpe": float(sharpe),
        "avg_turnover": float(np.mean(turnover_list)) if turnover_list else 0.0,
        "n_rebalances": int(n_reb),
        "n_trades": int(n_trades),
        "days": int(n),
    }


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def scan_parameter_grid(daily: pd.DataFrame, param_grid, *, score_panel: pd.DataFrame | None = None,
                        score_fn=None, cfg: dict | None = None, start=None, end=None,
                        initial_cash: float | None = None, cost_bps: float | None = None,
                        benchmark=None, top_k_param: str = "top_k",
                        rebalance_param: str = "rebalance_days", warmup_days: int = 0,
                        min_days: int = 10, sort_by: str = "excess_annual",
                        ascending: bool = False, max_combos: int = DEFAULT_MAX_COMBOS,
                        on_exceed: str = "error", score_factory=None) -> pd.DataFrame:
    """向量化参数网格扫描。

    Parameters
    ----------
    daily : DataFrame
        本地日线（含 date/code/open/close；可选 adj_factor/volume/amount）。
    param_grid : dict of lists | list[dict]
        参数网格；至少支持 ``top_k`` / ``rebalance_days``，可含 ``cost_bps``、``factor_weights``
        或任意自定义元数据键（原样写入结果参数列）。``score_factory(params) -> (score_panel|score_fn)``
        可为每个组合定制打分面板（如因子权重/阈值）。
    score_panel / score_fn : 可选
        复用同一打分面板（date×code 宽表或 ``score_fn(date)->Series``）；缺省用 S1 三因子复合。
    start / end : 回测评估区间（含端点；打分仍只用当日及以前数据）。
    initial_cash : 初始资金（默认取 cfg.backtest.initial_cash 或 80000）。
    cost_bps : 双边成本（bp，默认：有 cfg 用成本模型推导，否则 12bp，与 xcheck 口径一致）。
    benchmark : 可选基准收盘价 Series/DataFrame；缺省用全市场等权代理。
    warmup_days : 前 N 个交易日只观察不交易。
    min_days : 评估区间最少交易日数，不足直接 ``ValueError``（样本不足明确失败）。
    sort_by : 排序指标列（默认 ``excess_annual``）。
    max_combos : 最大组合数保护；``on_exceed="error"`` 超限报错，``"truncate"`` 截断。
    """
    if not isinstance(daily, pd.DataFrame) or len(daily) == 0:
        raise ValueError("日线为空：无法进行参数扫描")
    d = _normalize_daily(daily)
    b = (cfg or {}).get("backtest", {}) or {}
    if initial_cash is None:
        initial_cash = float(b.get("initial_cash", 80000.0))
    initial_cash = float(initial_cash)
    if not math.isfinite(initial_cash) or initial_cash <= 0:
        raise ValueError(f"非法参数 initial_cash={initial_cash}：必须是正数")
    if int(warmup_days) < 0:
        raise ValueError(f"非法参数 warmup_days={warmup_days}：必须 >= 0")
    warmup_days = int(warmup_days)
    min_days = max(2, int(min_days))

    combos = expand_param_grid(param_grid)
    if len(combos) > int(max_combos):
        if str(on_exceed) == "truncate":
            combos = combos[:int(max_combos)]
        else:
            raise ValueError(f"参数组合数 {len(combos)} 超过最大保护 {max_combos}（可设 on_exceed='truncate'）")

    dates_all = sorted(pd.DatetimeIndex(d["date"].unique()))
    dates = dates_all
    if start is not None:
        ts0 = pd.Timestamp(start).normalize()
        dates = [x for x in dates if x >= ts0]
    if end is not None:
        ts1 = pd.Timestamp(end).normalize()
        dates = [x for x in dates if x <= ts1]
    if len(dates) < min_days:
        raise ValueError(f"样本不足：评估区间有效交易日 {len(dates)} < 最小要求 {min_days}")
    if len(dates) <= warmup_days:
        raise ValueError(f"样本不足：warmup_days={warmup_days} 后无可交易交易日（共 {len(dates)} 日）")
    if (len(dates) - warmup_days) < min_days:
        raise ValueError(f"样本不足：warmup_days={warmup_days} 后剩余 {len(dates) - warmup_days} 日 < 最小要求 {min_days}")

    # 价格面板（date×code，按 dates 对齐）
    open_w = d.pivot_table(index="date", columns="code", values="open", aggfunc="last").sort_index()
    close_w = d.pivot_table(index="date", columns="code", values="close", aggfunc="last").sort_index()
    codes = sorted(close_w.columns)
    open_w = open_w.reindex(index=pd.DatetimeIndex(dates_all), columns=codes)
    close_w = close_w.reindex(index=pd.DatetimeIndex(dates_all), columns=codes)
    dates_idx = pd.DatetimeIndex(dates)
    O = open_w.reindex(dates_idx).to_numpy(dtype=float)
    C = close_w.reindex(dates_idx).to_numpy(dtype=float)
    O_ff = pd.DataFrame(O).ffill().to_numpy(dtype=float)
    C_ff = pd.DataFrame(C).ffill().to_numpy(dtype=float)

    # 基准
    bench = _benchmark_series(d, dates, benchmark=benchmark, cfg=cfg)
    if bench.isna().all() or float(bench.iloc[0]) == 0:
        bench_total = 0.0
        bench_annual = 0.0
    else:
        bench_total = float(bench.iloc[-1] / bench.iloc[0] - 1.0)
        bench_annual = ((1.0 + bench_total) ** (252.0 / max(len(dates), 1)) - 1.0
                        if bench_total > -1 else -1.0)

    # 默认打分面板（只算一次）
    base_panel = None
    S_base = None
    if score_factory is None:
        if score_panel is not None:
            base_panel = _coerce_score_panel(score_panel, codes)
        elif score_fn is not None:
            base_panel = _score_panel_from_fn(score_fn, dates_all, codes)
        else:
            base_panel = default_score_panel(d)
        base_panel = base_panel.reindex(index=pd.DatetimeIndex(dates_all), columns=codes).astype(float)
        S_base = base_panel.reindex(dates_idx).to_numpy(dtype=float)

    panel_cache: dict[str, pd.DataFrame] = {}
    rows: list[dict] = []
    param_keys: set[str] = set()
    for combo in combos:
        p, top_k, rebalance, cost = _resolve_combo(combo, cfg, cost_bps)
        param_keys.update(p.keys())
        S = S_base
        if score_factory is not None:
            custom = score_factory(dict(combo))
            if callable(custom):
                custom_panel = _score_panel_from_fn(custom, dates_all, codes)
            else:
                custom_panel = _coerce_score_panel(custom, codes)
            S = custom_panel.reindex(index=dates_all, columns=codes).reindex(dates_idx).to_numpy(dtype=float)
        elif "factor_weights" in p and p["factor_weights"]:
            fw = p["factor_weights"]
            key = json.dumps(fw, sort_keys=True, ensure_ascii=False)
            if key not in panel_cache:
                if isinstance(fw, dict):
                    names = list(fw.keys())
                    wts = [float(fw[k]) for k in names]
                    panel_cache[key] = default_score_panel(d, factor_names=names, weights=wts)
                else:
                    panel_cache[key] = default_score_panel(d)
            S_custom = panel_cache[key].reindex(index=dates_all, columns=codes).reindex(dates_idx).to_numpy(dtype=float)
            S = S_custom
        met = _eval_combo(O, C_ff, O_ff, S, top_k=top_k, rebalance=rebalance, cost_bps=cost,
                          initial=initial_cash, warmup=warmup_days,
                          bench_total=bench_total, bench_annual=bench_annual, dates=dates)
        row = {k: _out_value(p.get(k)) for k in p}
        row.update(met)
        rows.append(row)

    param_cols = sorted(param_keys)
    metric_cols = [c for c in METRIC_COLS if c not in param_cols]
    res = pd.DataFrame(rows)
    cols = [c for c in param_cols if c in res.columns] + [c for c in metric_cols if c in res.columns]
    res = res[cols]
    if sort_by not in res.columns:
        raise ValueError(f"sort_by={sort_by!r} 不在结果列中（可选：{', '.join(metric_cols)}）")
    by = [sort_by] + [c for c in param_cols if c != sort_by and c in res.columns]
    asc = [bool(ascending)] + [True] * (len(by) - 1)
    res = res.sort_values(by, ascending=asc, kind="mergesort", na_position="last").reset_index(drop=True)
    return res


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------
def _atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding=encoding)
    os.replace(tmp, path)


def _json_safe(v):
    if isinstance(v, dict):
        return {str(k): _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, (pd.Timestamp, datetime)):
        return v.isoformat()
    if v is None or isinstance(v, (str, bool, int)):
        return v
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return str(v)


def write_scan_report(result: pd.DataFrame, cfg: dict | None = None, out_dir: str | Path | None = None,
                      tag: str | None = None, meta: dict | None = None,
                      max_table_rows: int = 50) -> dict:
    """把扫描结果写成 ``scan_{tag}.csv / .md / .json``，返回三个路径（原子替换，不写半截文件）。"""
    if not isinstance(result, pd.DataFrame):
        result = pd.DataFrame(result)
    tag = str(tag) if tag else pd.Timestamp.today().strftime("%Y%m%d")
    if out_dir is not None:
        d = Path(out_dir)
    elif cfg is not None:
        from liang.config import outputs_dir
        d = outputs_dir(cfg, "reports")
    else:
        d = _REPO_ROOT / "outputs" / "reports"
    d.mkdir(parents=True, exist_ok=True)
    csv_p = d / f"scan_{tag}.csv"
    md_p = d / f"scan_{tag}.md"
    json_p = d / f"scan_{tag}.json"

    tmp_csv = csv_p.with_name(csv_p.name + ".tmp")
    result.to_csv(tmp_csv, index=False, encoding="utf-8-sig")
    os.replace(tmp_csv, csv_p)

    cols = list(result.columns)
    recs = [_json_safe(r) for r in result.head(max_table_rows).to_dict("records")]
    generated = datetime.now().isoformat(timespec="seconds")
    summary = {
        "tag": tag, "generated_at": generated, "n_rows": int(len(result)),
        "columns": cols, "meta": _json_safe(meta or {}), "top": recs,
    }
    _atomic_write_text(json_p, json.dumps(summary, ensure_ascii=False, indent=2))

    lines = [f"# 向量化参数扫描报告 {tag}", "",
             f"- 生成时间：{generated}",
             f"- 组合数：{len(result)}；列：{', '.join(cols)}",
             f"- 数据范围：{meta.get('data_start', '—')} ～ {meta.get('data_end', '—')}" if meta else "- 数据范围：—",
             f"- 排序口径：{meta.get('sort_by', '—')}" if meta else "- 排序口径：—",
             f"- 报告文件：`{csv_p.name}` / `{json_p.name}`", ""]
    if len(result) == 0:
        lines.append("_空结果：没有可展示的参数组合。_")
    else:
        show_cols = cols
        lines.append("| " + " | ".join(show_cols) + " |")
        lines.append("| " + " | ".join(["---"] * len(show_cols)) + " |")
        for r in recs:
            cells = []
            for c in show_cols:
                v = r.get(c)
                if isinstance(v, float):
                    cells.append(f"{v:.4f}" if c not in ("total_return", "annual_return", "benchmark_return",
                                                          "benchmark_annual", "excess_annual", "max_drawdown",
                                                          "avg_turnover") else f"{v:.2%}")
                elif v is None:
                    cells.append("—")
                else:
                    cells.append(str(v))
            lines.append("| " + " | ".join(cells) + " |")
        if len(result) > len(recs):
            lines.append(f"\n_仅展示前 {len(recs)} 行，完整见 CSV。_")
    lines += ["", "> 纯虚拟研究：T 日收盘信号 → T+1 开盘成交；不联网、不接实盘、不产生真实委托。", ""]
    _atomic_write_text(md_p, "\n".join(lines))
    return {"csv": str(csv_p), "md": str(md_p), "json": str(json_p)}


__all__ = [
    "DEFAULT_GRID", "DEFAULT_MAX_COMBOS", "DEFAULT_COST_BPS", "METRIC_COLS",
    "expand_param_grid", "default_score_panel", "scan_parameter_grid", "write_scan_report",
]

if __name__ == "__main__":  # pragma: no cover
    print("请通过 `liang research scan` 或在 Python 中 import research/parameter_scan.py 使用。")