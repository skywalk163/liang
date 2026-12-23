"""因子表达式引擎：把「表达式字符串 + 依赖字段」安全地求值成 date×code 的宽表因子。

支持的语法（AST 白名单求值，不使用 eval）：
  - 字段名：open high low close pre_close volume amount turnover adj_factor
  - 运算：+ - * / ** 以及一元负号/正号
  - 数值常量
  - 函数：
      横截面：rank(x)  zscore(x)  winsor(x, k=3)  demean(x)  neutralize(x, expo)
      时序：  ts_mean ts_sum ts_std ts_min ts_max ts_rank delay delta pct corr cov rsi
      逐点：  abs log sqrt sign clip(x, lo, hi) where(cond, a, b)

所有逐日/时序计算只在「过去与当日」上滚动（rolling），天然无未来函数；
横截面（rank/zscore/winsor/neutralize）只用到当日的全市场快照。
"""
from __future__ import annotations

import ast
import math
from typing import Any, Callable

import numpy as np
import pandas as pd

from ..data import store as _store

BASE_FIELDS = (
    "open", "high", "low", "close", "pre_close",
    "volume", "amount", "turnover", "adj_factor",
)


class ExprError(ValueError):
    """表达式非法或求值失败。"""


# ---------------------------------------------------------------------------
# 面板构造
# ---------------------------------------------------------------------------
def to_panel(daily: pd.DataFrame, fields: tuple[str, ...] = BASE_FIELDS) -> dict[str, pd.DataFrame]:
    """日线长表 -> {field: date×code 宽表}（日期为索引，代码为列，升序）。"""
    if daily is None or len(daily) == 0:
        raise ExprError("日线为空，无法构造因子面板")
    df = _store.apply_adj_prices(daily.copy())
    df["date"] = pd.to_datetime(df["date"])
    df["code"] = df["code"].astype(str).str.zfill(6)
    panel: dict[str, pd.DataFrame] = {}
    for f in fields:
        if f not in df.columns:
            continue
        w = df.pivot_table(index="date", columns="code", values=f, aggfunc="last").sort_index()
        w = w.sort_index(axis=1)
        w.index.name = "date"
        w.columns.name = None
        panel[f] = w.astype(float)
    missing = [f for f in ("open", "close") if f not in panel]
    if missing:
        raise ExprError(f"日线缺少必要字段: {missing}")
    return panel


# ---------------------------------------------------------------------------
# 运算符与函数实现
# ---------------------------------------------------------------------------
def _as_df(x: Any) -> pd.DataFrame:
    if isinstance(x, pd.DataFrame):
        return x
    if isinstance(x, pd.Series):
        return x.to_frame().T
    raise ExprError(f"需要 DataFrame，得到 {type(x).__name__}")


def _rank(x: pd.DataFrame) -> pd.DataFrame:
    return _as_df(x).rank(axis=1, pct=True, method="average")


def _zscore(x: pd.DataFrame) -> pd.DataFrame:
    x = _as_df(x)
    mu = x.mean(axis=1)
    sd = x.std(axis=1, ddof=0)
    return x.sub(mu, axis=0).div(sd.replace(0, np.nan) + 1e-12, axis=0)


def _winsor(x: pd.DataFrame, k: float = 3.0) -> pd.DataFrame:
    """逐日横截面 MAD 去极值：中位数 ± k × 1.4826 × MAD。"""
    x = _as_df(x)
    med = x.median(axis=1)
    mad = x.sub(med, axis=0).abs().median(axis=1)
    scale = (1.4826 * mad).replace(0, np.nan)
    lo = med - k * scale
    hi = med + k * scale
    out = x.clip(lower=lo, upper=hi, axis=0)
    return out.where(scale.notna(), x)


def _demean(x: pd.DataFrame) -> pd.DataFrame:
    x = _as_df(x)
    return x.sub(x.mean(axis=1), axis=0)


def _neutralize(x: pd.DataFrame, expo: Any) -> pd.DataFrame:
    """逐日横截面 OLS 取残差：x = a + b·expo + e（expo 可为 date×code 宽表或 code→值的 Series）。"""
    x = _as_df(x)
    if isinstance(expo, pd.Series) and set(expo.index) & set(x.columns):
        e = pd.DataFrame(np.tile(expo.reindex(x.columns).to_numpy(dtype=float), (len(x), 1)),
                         index=x.index, columns=x.columns)
    elif isinstance(expo, pd.DataFrame):
        e = expo.reindex(index=x.index, columns=x.columns)
    else:
        raise ExprError("neutralize 的第二个参数必须是 date×code 宽表或 code 索引的 Series")
    out = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    xv = x.to_numpy(dtype=float)
    ev = e.to_numpy(dtype=float)
    res = np.full_like(xv, np.nan)
    for i in range(xv.shape[0]):
        y = xv[i]
        m = np.isfinite(y) & np.isfinite(ev[i])
        if m.sum() < 3:
            continue
        yy = y[m]
        X = np.column_stack([np.ones(m.sum()), ev[i][m]])
        beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
        res[i, m] = yy - X @ beta
    out.iloc[:, :] = res
    return out


def _ts_mean(x: pd.DataFrame, n: int) -> pd.DataFrame:
    return _as_df(x).rolling(int(n), min_periods=int(n)).mean()


def _ts_sum(x: pd.DataFrame, n: int) -> pd.DataFrame:
    return _as_df(x).rolling(int(n), min_periods=int(n)).sum()


def _ts_std(x: pd.DataFrame, n: int) -> pd.DataFrame:
    return _as_df(x).rolling(int(n), min_periods=int(n)).std(ddof=0)


def _ts_min(x: pd.DataFrame, n: int) -> pd.DataFrame:
    return _as_df(x).rolling(int(n), min_periods=int(n)).min()


def _ts_max(x: pd.DataFrame, n: int) -> pd.DataFrame:
    return _as_df(x).rolling(int(n), min_periods=int(n)).max()


def _ts_rank(x: pd.DataFrame, n: int) -> pd.DataFrame:
    return _as_df(x).rolling(int(n), min_periods=int(n)).rank(pct=True)


def _delay(x: pd.DataFrame, n: int = 1) -> pd.DataFrame:
    return _as_df(x).shift(int(n))


def _delta(x: pd.DataFrame, n: int = 1) -> pd.DataFrame:
    x = _as_df(x)
    return x - x.shift(int(n))


def _pct(x: pd.DataFrame, n: int = 1) -> pd.DataFrame:
    """过去 n 日涨跌幅：x / delay(x, n) - 1。"""
    x = _as_df(x)
    prev = x.shift(int(n))
    return x / prev.replace(0, np.nan) - 1.0


def _corr(x: pd.DataFrame, y: pd.DataFrame, n: int) -> pd.DataFrame:
    x, y = _as_df(x), _as_df(y).reindex_like(_as_df(x))
    n = int(n)
    mx = x.rolling(n, min_periods=n).mean()
    my = y.rolling(n, min_periods=n).mean()
    cov = (x * y).rolling(n, min_periods=n).mean() - mx * my
    sx = x.rolling(n, min_periods=n).std(ddof=0)
    sy = y.rolling(n, min_periods=n).std(ddof=0)
    return cov / (sx * sy + 1e-12)


def _cov(x: pd.DataFrame, y: pd.DataFrame, n: int) -> pd.DataFrame:
    x, y = _as_df(x), _as_df(y).reindex_like(_as_df(x))
    n = int(n)
    mx = x.rolling(n, min_periods=n).mean()
    my = y.rolling(n, min_periods=n).mean()
    return (x * y).rolling(n, min_periods=n).mean() - mx * my


def _rsi(close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    c = _as_df(close)
    d = c.diff()
    up = d.clip(lower=0).rolling(int(n), min_periods=int(n)).mean()
    down = (-d.clip(upper=0)).rolling(int(n), min_periods=int(n)).mean()
    rs = up / (down + 1e-12)
    return 100.0 - 100.0 / (1.0 + rs)


def _abs(x):
    return x.abs() if hasattr(x, "abs") else abs(x)


def _log(x: pd.DataFrame):
    x = _as_df(x)
    return np.log(x.where(x > 0))


def _sqrt(x: pd.DataFrame):
    x = _as_df(x)
    return np.sqrt(x.where(x >= 0))


def _sign(x):
    if isinstance(x, pd.DataFrame):
        return np.sign(x)
    return float(np.sign(x))


def _clip(x, lo, hi):
    if isinstance(x, pd.DataFrame):
        return x.clip(lower=lo, upper=hi)
    return min(max(x, lo), hi)


def _where(cond, a, b):
    cond = _as_df(cond).astype(bool)
    if not isinstance(a, pd.DataFrame):
        a = pd.DataFrame(a, index=cond.index, columns=cond.columns)
    if not isinstance(b, pd.DataFrame):
        b = pd.DataFrame(b, index=cond.index, columns=cond.columns)
    return a.reindex_like(cond).where(cond, b.reindex_like(cond))


FUNCS: dict[str, Callable[..., Any]] = {
    "rank": _rank,
    "zscore": _zscore,
    "winsor": _winsor,
    "demean": _demean,
    "neutralize": _neutralize,
    "ts_mean": _ts_mean,
    "ts_sum": _ts_sum,
    "ts_std": _ts_std,
    "ts_min": _ts_min,
    "ts_max": _ts_max,
    "ts_rank": _ts_rank,
    "delay": _delay,
    "delta": _delta,
    "pct": _pct,
    "corr": _corr,
    "cov": _cov,
    "rsi": _rsi,
    "abs": _abs,
    "log": _log,
    "sqrt": _sqrt,
    "sign": _sign,
    "clip": _clip,
    "where": _where,
}

_BIN_OPS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a ** b,
}

_CMP_OPS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Gt: lambda a, b: a > b,
    ast.Lt: lambda a, b: a < b,
    ast.GtE: lambda a, b: a >= b,
    ast.LtE: lambda a, b: a <= b,
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
}


def parse_expr(expr: str) -> ast.Expression:
    if not isinstance(expr, str) or not expr.strip():
        raise ExprError("表达式必须是非空字符串")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as e:  # noqa: PERF203
        raise ExprError(f"表达式语法错误: {expr!r}: {e}") from None
    for node in ast.walk(tree):
        if isinstance(node, (ast.Attribute, ast.Lambda, ast.ListComp, ast.DictComp,
                             ast.SetComp, ast.GeneratorExp, ast.Subscript, ast.Starred,
                             ast.BoolOp, ast.IfExp, ast.JoinedStr)):
            raise ExprError(f"表达式包含不允许的语法: {type(node).__name__}")
    return tree


def expr_fields(expr: str) -> list[str]:
    """返回表达式依赖的基础字段（升序去重），用于因子字典与依赖校验。"""
    tree = parse_expr(expr)
    called: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in FUNCS:
                fname = getattr(node.func, "id", type(node.func).__name__)
                raise ExprError(f"未知函数: {fname}")
            called.add(node.func.id)
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id in called:
                continue
            if node.id not in BASE_FIELDS:
                raise ExprError(f"未知字段: {node.id}（可用字段: {list(BASE_FIELDS)}）")
            names.add(node.id)
    return sorted(names)


def _eval_node(node: ast.AST, ctx: dict[str, Any]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, ctx)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        raise ExprError(f"不支持的常量: {node.value!r}")
    if isinstance(node, ast.Name):
        if node.id not in ctx:
            raise ExprError(f"未知字段: {node.id}")
        return ctx[node.id]
    if isinstance(node, ast.UnaryOp):
        v = _eval_node(node.operand, ctx)
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return v
        raise ExprError("不支持的一元运算")
    if isinstance(node, ast.BinOp):
        fn = _BIN_OPS.get(type(node.op))
        if fn is None:
            raise ExprError(f"不支持的二元运算: {type(node.op).__name__}")
        return fn(_eval_node(node.left, ctx), _eval_node(node.right, ctx))
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, ctx)
        out = None
        for op, comp in zip(node.ops, node.comparators):
            fn = _CMP_OPS.get(type(op))
            if fn is None:
                raise ExprError(f"不支持的比较运算: {type(op).__name__}")
            right = _eval_node(comp, ctx)
            cur = fn(left, right)
            out = cur if out is None else (out & cur)
            left = right
        return out
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in FUNCS:
            raise ExprError("只允许调用白名单函数")
        if node.keywords:
            raise ExprError("函数调用不支持关键字参数")
        args = [_eval_node(a, ctx) for a in node.args]
        return FUNCS[node.func.id](*args)
    raise ExprError(f"不支持的表达式节点: {type(node).__name__}")


def eval_expr(expr: str, panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """在面板上求值表达式，返回 date×code 宽表（float）。"""
    expr_fields(expr)  # 先做校验（未知函数/字段/语法）
    ctx: dict[str, Any] = {f: panel[f] for f in BASE_FIELDS if f in panel}
    try:
        val = _eval_node(parse_expr(expr), ctx)
    except ExprError:
        raise
    except Exception as e:  # noqa: BLE001
        raise ExprError(f"表达式求值失败 {expr!r}: {e}") from None
    if not isinstance(val, pd.DataFrame):
        raise ExprError(f"表达式结果不是面板（得到 {type(val).__name__}）: {expr!r}")
    ref = next(iter(panel.values()))
    out = val.reindex(index=ref.index, columns=ref.columns).astype(float)
    return out.replace([np.inf, -np.inf], np.nan)