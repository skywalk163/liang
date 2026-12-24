"""S1/S2 基线策略：把因子库接上回测引擎（T 日收盘算分 -> T+1 开盘成交，成本/规则由引擎统一处理）。

- S1 单因子 TopK：默认三个因子 —— rev_20（反转）、turnover_mean_20（低换手）、vol_20（低波动）；
  默认参数走 configs/base.yaml（top_k=50 / 核心池 / 5 日调仓 + 缓冲区）。
- S2 多因子 TopK：等权或 ICIR 加权。ICIR 权重只用「打分日之前已经实现的 IC」：
  信号日 t 的 IC 依赖 t+h 的标签，所以要等 h 个交易日后才可用；打分日 d 只使用 d-h 及更早的 IC 观测
  （rolling(window) 的 ICIR 取正权重，全非正则退化为等权），从源头上避免未来函数。
"""
from __future__ import annotations

import datetime as _dt
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as _config
from ..backtest import engine as _engine
from ..backtest import report as _report
from ..data import auxdata, pit, store
from ..factors import evaluate as _eval
from ..factors import expr as _expr
from ..factors import labels as _labels
from ..factors import library as _library

S1_FACTORS: dict[str, str] = {
    "rev_20": "反转（20 日）",
    "turnover_mean_20": "低换手（20 日均换手）",
    "vol_20": "低波动（20 日波动率）",
}


# ---------------------------------------------------------------------------
# 打分
# ---------------------------------------------------------------------------
def factor_panels(daily: pd.DataFrame, names: list[str] | None = None,
                  panel: dict[str, pd.DataFrame] | None = None) -> dict[str, pd.DataFrame]:
    """算定向后的因子宽表 {name: date×code}（已乘 direction：越大越好）。"""
    names = list(names) if names else list(S1_FACTORS)
    if panel is None:
        d = daily.copy()
        d["date"] = pd.to_datetime(d["date"]).dt.normalize()
        panel = _expr.to_panel(d)
    vals = _library.compute_all(panel, names=names, orient=True)
    out = {}
    for nm in names:
        w = vals[nm].copy()
        w.index = pd.to_datetime(w.index).normalize()
        out[nm] = w.sort_index()
    return out


def _norm(w: pd.DataFrame) -> pd.DataFrame:
    """截面标准化：MAD 3 倍去极值 + zscore（逐日，仅用当日截面，无未来信息）。"""
    return _expr._zscore(_expr._winsor(w, 3.0))


def make_score_fn(daily: pd.DataFrame, factor_names: list[str] | str | None = None,
                  weights: dict[str, float] | list[float] | None = None,
                  panel: dict[str, pd.DataFrame] | None = None):
    """等权/固定权重多因子打分函数：score_fn(d: Timestamp) -> Series(index=code)。"""
    if isinstance(factor_names, str):
        factor_names = [factor_names]
    names = list(factor_names) if factor_names else list(S1_FACTORS)
    ws = {}
    if weights is None:
        ws = {nm: 1.0 for nm in names}
    elif isinstance(weights, dict):
        ws = {nm: float(weights.get(nm, 1.0)) for nm in names}
    else:
        ws = {nm: float(w) for nm, w in zip(names, weights)}
    total = sum(ws.values()) or 1.0
    ws = {k: v / total for k, v in ws.items()}
    panels = factor_panels(daily, names=names, panel=panel)
    comp = None
    for nm in names:
        z = _norm(panels[nm]) * ws[nm]
        comp = z if comp is None else comp.add(z, fill_value=0.0)
    comp = comp.sort_index()

    def score_fn(d) -> pd.Series:
        ts = pd.Timestamp(d).normalize()
        if ts not in comp.index:
            return pd.Series(dtype=float)
        s = comp.loc[ts].dropna()
        s.index = s.index.astype(str).str.zfill(6)
        return s

    score_fn.weights = ws  # type: ignore[attr-defined]
    return score_fn


def compute_s2_scores(daily: pd.DataFrame, names: list[str] | None = None, horizon: int = 5,
                      window: int = 120, equal_weight: bool = False,
                      benchmark: pd.Series | pd.DataFrame | None = None,
                      panel: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """S2 多因子综合得分宽表（date×code）。ICIR 权重严格用「已实现」的 IC（shift(h)）。"""
    names = list(names) if names else _library.DEFAULT_FACTOR_NAMES
    panels = factor_panels(daily, names=names, panel=panel)
    normed = {nm: _norm(panels[nm]) for nm in names}
    ref = normed[names[0]]
    dates = ref.index
    if equal_weight:
        comp = sum(normed[nm] for nm in names) / float(len(names))
        return comp.sort_index()
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    lab = _labels.build_labels(d, horizons=(horizon,), benchmark=benchmark)[f"ex_{horizon}"]
    # 每个因子在信号日 t 的 IC，到 t+h 才实现 → 用位置 shift(h) 得到「打分日 d 可知的 IC」
    known_ic = {}
    for nm in names:
        ic = _eval.rank_ic(normed[nm], lab).reindex(dates)
        known_ic[nm] = ic.shift(int(horizon))
    ic_df = pd.DataFrame(known_ic).sort_index()
    min_n = max(10, min(int(window), 20))
    mean_ic = ic_df.rolling(int(window), min_periods=min_n).mean()
    std_ic = ic_df.rolling(int(window), min_periods=min_n).std(ddof=1)
    icir = mean_ic / std_ic.replace(0, np.nan)
    w = icir.clip(lower=0.0)
    has_hist = w.notna().any(axis=1) & (w.sum(axis=1) > 0)
    # 没有可用 IC 历史的日期：等权
    eq = pd.DataFrame(1.0 / len(names), index=w.index, columns=w.columns)
    w = w.copy()
    w.loc[~has_hist, :] = eq.loc[~has_hist, :]
    w = w.div(w.sum(axis=1).replace(0, np.nan), axis=0).fillna(1.0 / len(names))
    comp = pd.DataFrame(0.0, index=dates, columns=ref.columns)
    for nm in names:
        comp = comp.add(normed[nm].mul(w[nm].reindex(dates), axis=0).fillna(0.0), fill_value=0.0)
    comp.index.name = "date"
    return comp.sort_index()


def make_s2_score_fn(daily: pd.DataFrame, names: list[str] | None = None, horizon: int = 5,
                     window: int = 120, equal_weight: bool = False,
                     benchmark: pd.Series | pd.DataFrame | None = None,
                     panel: dict[str, pd.DataFrame] | None = None):
    comp = compute_s2_scores(daily, names=names, horizon=horizon, window=window,
                             equal_weight=equal_weight, benchmark=benchmark, panel=panel)

    def score_fn(d) -> pd.Series:
        ts = pd.Timestamp(d).normalize()
        if ts not in comp.index:
            return pd.Series(dtype=float)
        s = comp.loc[ts].dropna()
        s.index = s.index.astype(str).str.zfill(6)
        return s

    return score_fn


# ---------------------------------------------------------------------------
# 回测封装
# ---------------------------------------------------------------------------
def get_benchmark(cfg: dict, daily: pd.DataFrame) -> pd.Series:
    """基准收盘价 Series（优先本地中证800 指数；没有则用全市场等权代理，并注明）。"""
    code = str((cfg.get("backtest") or {}).get("benchmark", "000906"))
    try:
        b = auxdata.get_index_daily(cfg, code)
        if b is not None and len(b):
            s = b.set_index(pd.to_datetime(b["date"]).dt.normalize())["close"].astype(float)
            if len(s) >= 2:
                return s.sort_index()
    except Exception:  # noqa: BLE001 离线/缺失时用等权代理
        pass
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    close = d.pivot_table(index="date", columns="code", values="close").sort_index()
    rel = close / close.bfill().iloc[0]
    proxy = rel.mean(axis=1) * 1000.0
    proxy.name = "equal_weight_proxy"
    return proxy


def _pool_or_default(cfg: dict, daily: pd.DataFrame):
    """默认返回 None：由引擎按每个交易日做严格 PIT as-of 查询（不缓成单一最新池）。

    只有本地完全没有任何 PIT 历史成分快照、且无法离线合成时（例如调用方只传内存日线、
    未落盘），才退回显式标注为「非 PIT」的全市场静态池，并打 warning；绝不把最新一期
    快照回填历史，也不静默绕过 PIT。
    """
    snap = None
    try:
        snap = pit.read_snapshots(cfg)
    except Exception:  # noqa: BLE001
        snap = None
    if snap is None or len(snap) == 0:
        try:
            auxdata.sync_constituents(cfg, offline=True, force=False)
            snap = pit.read_snapshots(cfg)
        except Exception:  # noqa: BLE001
            snap = None
    if snap is not None and len(snap) > 0:
        return None
    warnings.warn(
        "未找到可用的 PIT 历史成分快照：回测股票池降级为全市场静态池（非 PIT，仅演示用）；"
        "请先构建多期成分快照（liang data sync/aux 或 pit.write_snapshots）",
        UserWarning, stacklevel=2)
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    dates = sorted(d["date"].unique())
    codes = sorted(d["code"].astype(str).str.zfill(6).unique())
    pool = pd.DataFrame({"date": dates[0], "code": codes, "is_core": True, "is_ext": False,
                         "is_paused": False, "is_st": False})
    pool.attrs["pit"] = "fallback_static_non_pit"
    return pool


def run_backtest(cfg: dict, daily: pd.DataFrame, score_fn, strategy_id: str = "s1",
                 start: str | None = None, end: str | None = None, initial_cash: float | None = None,
                 benchmark: pd.Series | None = None, report: bool = False, title: str | None = None,
                 extras: dict | None = None, out_path: str | Path | None = None,
                 rebalance_days: int | None = None, pool: pd.DataFrame | None = None, **run_kwargs):
    """构造引擎并回测；report=True 时输出 HTML 报告。返回 (BacktestResult, report_path|None)。"""
    if benchmark is None:
        benchmark = get_benchmark(cfg, daily)
    if pool is None:
        pool = _pool_or_default(cfg, daily)
    eng = _engine.BacktestEngine(cfg, daily, pool=pool, benchmark=benchmark)
    kw = dict(run_kwargs)
    if rebalance_days is not None:
        kw["rebalance_days"] = rebalance_days
    res = eng.run(score_fn, start=start, end=end, initial_cash=initial_cash,
                  strategy_id=strategy_id, **kw)
    pm = getattr(res, "pit_meta", {}) or {}
    if pm.get("mode") == "pit_per_date" and pm.get("missing_status"):
        warnings.warn("回测期间 PIT 股票池存在缺失日期（" + str(pm.get("missing_dates"))
                      + " 日）：" + "；".join(str(v) for v in pm["missing_status"].values()),
                      UserWarning, stacklevel=2)
    rp: Path | None = None
    if report:
        rp = _report.build_report(res, title=title or f"{strategy_id} 回测报告", strategy=strategy_id,
                                  extras=extras, out_path=out_path)
    return res, rp


def run_s1(cfg: dict, daily: pd.DataFrame, factors: list[str] | None = None, benchmark: pd.Series | None = None,
           start: str | None = None, end: str | None = None, initial_cash: float | None = None,
           report: bool = True, panel: dict[str, pd.DataFrame] | None = None, **run_kwargs) -> dict:
    """S1：分别跑每个单因子 TopK 回测。返回 {factor: {'result','summary','report'}}。"""
    factors = list(factors) if factors else list(S1_FACTORS)
    if benchmark is None:
        benchmark = get_benchmark(cfg, daily)
    panels = factor_panels(daily, names=factors, panel=panel)
    out: dict = {}
    for nm in factors:
        # 用已经算好的面板直接构造单因子打分函数
        w = _norm(panels[nm]).sort_index()

        def sfn(d, _w=w):  # noqa: ANN001
            ts = pd.Timestamp(d).normalize()
            if ts not in _w.index:
                return pd.Series(dtype=float)
            s = _w.loc[ts].dropna()
            s.index = s.index.astype(str).str.zfill(6)
            return s

        sfn.weights = {nm: 1.0}  # type: ignore[attr-defined]
        res, rp = run_backtest(cfg, daily, sfn, strategy_id=f"s1_{nm}", start=start, end=end,
                               initial_cash=initial_cash, benchmark=benchmark, report=report,
                               title=f"S1 单因子 {nm}（{S1_FACTORS.get(nm, nm)}）",
                               extras={"说明": [("因子", nm), ("说明", S1_FACTORS.get(nm, "")),
                                                ("调仓", "5 日 / 缓冲区 / 核心池")]}, **run_kwargs)
        out[nm] = {"result": res, "summary": res.summary(), "report": rp}
    return out


def run_s2(cfg: dict, daily: pd.DataFrame, names: list[str] | None = None, equal_weight: bool = False,
           benchmark: pd.Series | pd.DataFrame | None = None, start: str | None = None,
           end: str | None = None, initial_cash: float | None = None, report: bool = True,
           window: int = 120, horizon: int = 5, **run_kwargs) -> dict:
    """S2：多因子（ICIR 加权，默认）/ 等权 TopK 回测。"""
    if benchmark is None:
        benchmark = get_benchmark(cfg, daily)
    sfn = make_s2_score_fn(daily, names=names, horizon=horizon, window=window,
                           equal_weight=equal_weight, benchmark=benchmark)
    res, rp = run_backtest(cfg, daily, sfn, strategy_id="s2", start=start, end=end,
                           initial_cash=initial_cash, benchmark=benchmark, report=report,
                           title="S2 多因子 TopK（" + ("等权" if equal_weight else "ICIR 加权") + "）",
                           extras={"说明": [("因子数", str(len(names) if names else len(_library.DEFAULT_FACTOR_NAMES))),
                                            ("加权", "等权" if equal_weight else f"ICIR（窗口 {window} 日，仅用已实现 IC）"),
                                            ("调仓", "5 日 / 缓冲区 / 核心池")]}, **run_kwargs)
    return {"result": res, "summary": res.summary(), "report": rp}


# ---------------------------------------------------------------------------
# CLI 入口（engine.cmd_backtest 会优先调到这里）
# ---------------------------------------------------------------------------
def cmd_backtest_strategy(cfg: dict, args) -> int:
    strategy = str(getattr(args, "strategy", "s1") or "s1").lower()
    start = getattr(args, "start", None)
    end = getattr(args, "end", None)
    capital = getattr(args, "capital", None)
    offline = bool(getattr(args, "offline", False))
    daily = store.read_daily(cfg, end=end)
    if len(daily) == 0 and offline:
        from ..data import sources
        daily = sources.make_synthetic_daily(n_stocks=60, n_days=420, seed=2024)
        store.write_daily(daily, cfg)
    if len(daily) == 0:
        print("[liang] 本地无日线数据：先 `liang data sync` 或加 --offline")
        return 1
    bench = get_benchmark(cfg, daily)
    out = getattr(args, "output", None)
    out_path = Path(out) if out and out.lower().endswith(".html") else None

    def _print_pit(res_obj) -> None:
        pm = getattr(res_obj, "pit_meta", {}) or {}
        if not pm:
            return
        if pm.get("mode") == "pit_per_date":
            if pm.get("pit_enabled"):
                print(f"[liang] PIT 股票池（逐日严格 as-of）：{pm.get('pit_dates')} 日，"
                      f"快照日 {pm.get('snapshot_dates_used')}")
            else:
                ms = pm.get("missing_status") or {}
                print(f"[liang] ⚠ PIT 股票池缺失 {pm.get('missing_dates')} 日：" + "；".join(str(v) for v in ms.values()))
        elif pm.get("mode") == "fallback_static_non_pit":
            print("[liang] ⚠ 未找到 PIT 历史成分快照：股票池降级为全市场静态池（非 PIT，仅演示）")

    if strategy == "s1":
        r = run_s1(cfg, daily, benchmark=bench, start=start, end=end, initial_cash=capital, report=True)
        if r:
            _print_pit(next(iter(r.values()))["result"])
        for nm, d in r.items():
            s = d["summary"]
            print(f"[liang] S1 {nm}：期末 {s['final_equity']:.2f} 元，总收益 {s['total_return']:.2%}，"
                  f"年化 {s['annual_return']:.2%}，超额 {s['excess_annual']:.2%}，回撤 {s['max_drawdown']:.2%}，"
                  f"成交 {s['trades']} 笔 -> {d['report'].name if d['report'] else '-'}")
        return 0
    if strategy == "s2":
        eq = str(getattr(args, "weighting", "") or "").lower() == "equal"
        d = run_s2(cfg, daily, equal_weight=eq, benchmark=bench, start=start, end=end,
                   initial_cash=capital, report=True)
        _print_pit(d["result"])
        s = d["summary"]
        print(f"[liang] S2：期末 {s['final_equity']:.2f} 元，总收益 {s['total_return']:.2%}，"
              f"年化 {s['annual_return']:.2%}，超额 {s['excess_annual']:.2%}，回撤 {s['max_drawdown']:.2%}，"
              f"成交 {s['trades']} 笔 -> {d['report'].name if d['report'] else '-'}")
        return 0
    # 其他策略：交给对应模块（若尚未实现则如实报错）
    if strategy == "lgbm":
        try:
            from ..model import lgbm as _lgbm
            if hasattr(_lgbm, "cmd_backtest_lgbm"):
                return int(_lgbm.cmd_backtest_lgbm(cfg, args))
        except ImportError:
            pass
    if strategy in ("overlay", "auto"):
        try:
            from ..portfolio import overlay as _ov
            if hasattr(_ov, "cmd_backtest_overlay"):
                return int(_ov.cmd_backtest_overlay(cfg, args))
        except ImportError:
            pass
    if strategy == "evergreen":
        try:
            from ..strategies import evergreen as _eg
            if hasattr(_eg, "cmd_backtest_evergreen"):
                return int(_eg.cmd_backtest_evergreen(cfg, args))
        except ImportError:
            pass
    print(f"[liang] 策略 {strategy} 尚未实现（当前可用：s1 / s2）")
    return 1


__all__ = [
    "S1_FACTORS", "factor_panels", "make_score_fn", "compute_s2_scores", "make_s2_score_fn",
    "get_benchmark", "run_backtest", "run_s1", "run_s2", "cmd_backtest_strategy",
]