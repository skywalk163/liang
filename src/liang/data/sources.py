"""数据源接入：AKShare 主源 + Baostock 备源，统一 schema。

统一日线 schema（store.DAILY_COLUMNS）：
  date, code(6位), open, high, low, close, pre_close, volume(股), amount(元),
  turnover(换手率, 小数), adj_factor(复权因子, 后复权/不复权), is_st
说明：
  - 价格一律为【不复权】；复权因子单独存 adj_factor，后复权价 ≈ close × adj_factor。
  - 单位：volume 股（AKShare hist 返回“手”，×100）；amount 元；turnover 小数（AKShare 返回百分数，/100）。
  - 任何抓取失败都抛异常，由上层决定重试/备源/离线降级；本模块不静默造假。
"""
from __future__ import annotations

import datetime as _dt
import time
from typing import Iterable

import numpy as np
import pandas as pd

from .store import DAILY_COLUMNS, normalize_code, normalize_daily

INDEX_CODES = {
    "000300": "沪深300",
    "000905": "中证500",
    "000906": "中证800",
    "000852": "中证1000",
    "000985": "中证全指",
}

AK_HIST_RENAME = {
    "日期": "date", "开盘": "open", "收盘": "close", "最高": "high", "最低": "low",
    "成交量": "volume", "成交额": "amount", "换手率": "turnover", "涨跌额": "change",
}


def _ymd(d: str | None) -> str:
    if not d:
        return ""
    return str(d).replace("-", "")[:8]


def to_bs_code(code: str) -> str:
    """6 位代码 -> baostock 代码（sh.600000 / sz.000001 / bj.830000）。"""
    c = normalize_code(code)
    if c.startswith(("6", "5", "9")):
        return f"sh.{c}"
    if c.startswith(("4", "8")):
        return f"bj.{c}"
    return f"sz.{c}"


def _retry(fn, retries: int = 3, wait: float = 1.0):
    last = None
    for i in range(retries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(wait * (i + 1))
    raise last  # type: ignore[misc]


# ---------------------------- AKShare ----------------------------

def _ak():
    import akshare as ak

    return ak


def _ak_hist(ak, **kw):
    """AKShare 1.20.46+ 把 stock_zh_a_hist 更名为 stock_zh_a_hist_em；两版都兼容。"""
    fn = getattr(ak, "stock_zh_a_hist_em", None) or getattr(ak, "stock_zh_a_hist")
    return fn(**kw)


def _ak_index_hist(ak, **kw):
    """AKShare 1.20.44+ 把 index_zh_a_hist 更名为 index_zh_hist_em；两版都兼容。"""
    fn = (getattr(ak, "index_zh_hist_em", None) or getattr(ak, "index_zh_a_hist", None))
    return fn(**kw)


def fetch_stock_list_ak() -> pd.DataFrame:
    """全 A 股票列表：code, name。"""
    ak = _ak()
    df = _retry(lambda: ak.stock_info_a_code_name())
    df = df.rename(columns={"code": "code", "name": "name"})
    df["code"] = df["code"].astype(str).map(normalize_code)
    df["name"] = df["name"].astype(str)
    return df[["code", "name"]].drop_duplicates("code").sort_values("code").reset_index(drop=True)


def fetch_daily_ak(code: str, start: str, end: str, with_adj: bool = True) -> pd.DataFrame:
    """AKShare 日线（不复权）+ 可选复权因子（后复权/不复权），统一 schema。"""
    ak = _ak()
    sym = normalize_code(code)
    raw = _retry(lambda: _ak_hist(ak, symbol=sym, period="daily", start_date=_ymd(start),
                                            end_date=_ymd(end), adjust=""))
    if raw is None or len(raw) == 0:
        return pd.DataFrame(columns=DAILY_COLUMNS)
    df = raw.rename(columns=AK_HIST_RENAME)
    out = pd.DataFrame({
        "date": pd.to_datetime(df["date"]).dt.normalize(),
        "code": sym,
        "open": pd.to_numeric(df["open"], errors="coerce"),
        "high": pd.to_numeric(df["high"], errors="coerce"),
        "low": pd.to_numeric(df["low"], errors="coerce"),
        "close": pd.to_numeric(df["close"], errors="coerce"),
        "volume": pd.to_numeric(df["volume"], errors="coerce") * 100.0,  # 手 -> 股
        "amount": pd.to_numeric(df["amount"], errors="coerce"),
        "turnover": pd.to_numeric(df.get("turnover"), errors="coerce") / 100.0,
    })
    if "change" in df.columns:
        chg = pd.to_numeric(df["change"], errors="coerce")
        out["pre_close"] = out["close"] - chg
    else:
        out["pre_close"] = out["close"].shift(1)
    out["adj_factor"] = 1.0
    out["is_st"] = False  # 名称含 ST 的标记由上层（sync）按股票列表补
    if with_adj:
        try:
            hfq = _retry(lambda: _ak_hist(ak, symbol=sym, period="daily", start_date=_ymd(start),
                                                    end_date=_ymd(end), adjust="hfq"), retries=2)
            if hfq is not None and len(hfq):
                h = hfq.rename(columns=AK_HIST_RENAME)[["date", "close"]].copy()
                h["date"] = pd.to_datetime(h["date"]).dt.normalize()
                h["close"] = pd.to_numeric(h["close"], errors="coerce")
                m = out.merge(h, on="date", how="left", suffixes=("", "_hfq"))
                ratio = m["close_hfq"] / m["close"].replace(0, np.nan)
                # 用最后一个有效比率做归一（基准日 adj_factor=1 附近）
                if ratio.notna().any():
                    last = ratio.dropna().iloc[-1]
                    if last and last > 0:
                        out["adj_factor"] = (ratio / last).fillna(1.0).to_numpy()
        except Exception:  # noqa: BLE001 复权因子失败不阻塞主流程
            pass
    return normalize_daily(out)


# ---------------------------- Baostock（备源） ----------------------------

def _bs():
    import baostock as bs

    return bs


def fetch_stock_list_bs() -> pd.DataFrame:
    bs = _bs()
    lg = bs.login()
    try:
        rows = []
        rs = bs.query_all_stock() if hasattr(bs, "query_all_stock") else None
        while rs is not None and rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
        if not rows:
            return pd.DataFrame(columns=["code", "name"])
        df = pd.DataFrame(rows, columns=rs.fields)
        code_col = "code" if "code" in df.columns else df.columns[0]
        name_col = "code_name" if "code_name" in df.columns else df.columns[-1]
        out = pd.DataFrame({"code": df[code_col].map(normalize_code), "name": df[name_col].astype(str)})
        return out.drop_duplicates("code").reset_index(drop=True)
    finally:
        try:
            bs.logout()
        except Exception:  # noqa: BLE001
            pass


def fetch_daily_bs(code: str, start: str, end: str, with_adj: bool = True) -> pd.DataFrame:
    """Baostock 日线（不复权 adjustflag=3）；复权因子用后复权 close / 不复权 close 近似。"""
    bs = _bs()
    bs.login()
    try:
        bs_code = to_bs_code(code)
        fields = "date,code,open,high,low,close,preclose,volume,amount,turn,isST"
        rs = bs.query_history_k_data_plus(bs_code, fields, start_date=str(start)[:10], end_date=str(end)[:10],
                                          frequency="d", adjustflag="3")
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
        if not rows:
            return pd.DataFrame(columns=DAILY_COLUMNS)
        d = pd.DataFrame(rows, columns=rs.fields)
        out = pd.DataFrame({
            "date": pd.to_datetime(d["date"]).dt.normalize(),
            "code": normalize_code(code),
            "open": pd.to_numeric(d["open"], errors="coerce"),
            "high": pd.to_numeric(d["high"], errors="coerce"),
            "low": pd.to_numeric(d["low"], errors="coerce"),
            "close": pd.to_numeric(d["close"], errors="coerce"),
            "pre_close": pd.to_numeric(d["preclose"], errors="coerce"),
            "volume": pd.to_numeric(d["volume"], errors="coerce"),
            "amount": pd.to_numeric(d["amount"], errors="coerce"),
            "turnover": pd.to_numeric(d["turn"], errors="coerce") / 100.0,
            "adj_factor": 1.0,
            "is_st": d["isST"].astype(str).isin(["1", "1.0", "True"]).to_numpy(),
        })
        out.loc[out["volume"] <= 0, "volume"] = np.nan
        if with_adj:
            try:
                rs2 = bs.query_history_k_data_plus(bs_code, "date,close", start_date=str(start)[:10],
                                                   end_date=str(end)[:10], frequency="d", adjustflag="1")
                r2 = []
                while rs2.error_code == "0" and rs2.next():
                    r2.append(rs2.get_row_data())
                if r2:
                    h = pd.DataFrame(r2, columns=["date", "close_hfq"])
                    h["date"] = pd.to_datetime(h["date"]).dt.normalize()
                    h["close_hfq"] = pd.to_numeric(h["close_hfq"], errors="coerce")
                    m = out.merge(h, on="date", how="left")
                    ratio = m["close_hfq"] / m["close"].replace(0, np.nan)
                    if ratio.notna().any():
                        last = ratio.dropna().iloc[-1]
                        if last and last > 0:
                            out["adj_factor"] = (ratio / last).fillna(1.0).to_numpy()
            except Exception:  # noqa: BLE001
                pass
        return normalize_daily(out)
    finally:
        try:
            bs.logout()
        except Exception:  # noqa: BLE001
            pass


def fetch_daily(code: str, start: str, end: str, prefer: str = "akshare", with_adj: bool = True) -> pd.DataFrame:
    """抓单只股票日线：主源失败自动切备源。两源都失败则抛异常。"""
    order = ["akshare", "baostock"] if prefer != "baostock" else ["baostock", "akshare"]
    errors = []
    for src in order:
        try:
            df = fetch_daily_ak(code, start, end, with_adj=with_adj) if src == "akshare" else fetch_daily_bs(code, start, end, with_adj=with_adj)
            if df is not None and len(df) > 0:
                return df
            errors.append(f"{src}: 空数据")
        except Exception as e:  # noqa: BLE001
            errors.append(f"{src}: {type(e).__name__}: {e}")
    raise RuntimeError(f"fetch_daily({code}) 失败: " + "; ".join(errors))


# ---------------------------- 指数日线 ----------------------------

INDEX_RENAME = {"日期": "date", "开盘": "open", "收盘": "close", "最高": "high", "最低": "low",
                "成交量": "volume", "成交额": "amount"}


def fetch_index_daily_ak(code: str, start: str, end: str) -> pd.DataFrame:
    ak = _ak()
    sym = normalize_code(code)
    raw = _retry(lambda: _ak_index_hist(ak, symbol=sym, period="daily", start_date=_ymd(start), end_date=_ymd(end)))
    if raw is None or len(raw) == 0:
        return pd.DataFrame(columns=["date", "code", "open", "high", "low", "close", "volume", "amount"])
    df = raw.rename(columns=INDEX_RENAME)
    out = pd.DataFrame({
        "date": pd.to_datetime(df["date"]).dt.normalize(),
        "code": sym,
        "open": pd.to_numeric(df["open"], errors="coerce"),
        "high": pd.to_numeric(df["high"], errors="coerce"),
        "low": pd.to_numeric(df["low"], errors="coerce"),
        "close": pd.to_numeric(df["close"], errors="coerce"),
        "volume": pd.to_numeric(df["volume"], errors="coerce"),
        "amount": pd.to_numeric(df["amount"], errors="coerce"),
    })
    return out.drop_duplicates("date").sort_values("date").reset_index(drop=True)


def fetch_index_daily_bs(code: str, start: str, end: str) -> pd.DataFrame:
    bs = _bs()
    bs.login()
    try:
        rs = bs.query_history_k_data_plus(to_bs_code(code), "date,open,high,low,close,volume,amount",
                                          start_date=str(start)[:10], end_date=str(end)[:10],
                                          frequency="d", adjustflag="3")
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
        if not rows:
            return pd.DataFrame(columns=["date", "code", "open", "high", "low", "close", "volume", "amount"])
        d = pd.DataFrame(rows, columns=rs.fields)
        out = pd.DataFrame({
            "date": pd.to_datetime(d["date"]).dt.normalize(), "code": normalize_code(code),
            "open": pd.to_numeric(d["open"], errors="coerce"), "high": pd.to_numeric(d["high"], errors="coerce"),
            "low": pd.to_numeric(d["low"], errors="coerce"), "close": pd.to_numeric(d["close"], errors="coerce"),
            "volume": pd.to_numeric(d["volume"], errors="coerce"), "amount": pd.to_numeric(d["amount"], errors="coerce"),
        })
        return out.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    finally:
        try:
            bs.logout()
        except Exception:  # noqa: BLE001
            pass


def fetch_index_daily(code: str, start: str, end: str, prefer: str = "akshare") -> pd.DataFrame:
    order = ["akshare", "baostock"] if prefer != "baostock" else ["baostock", "akshare"]
    errors = []
    for src in order:
        try:
            df = fetch_index_daily_ak(code, start, end) if src == "akshare" else fetch_index_daily_bs(code, start, end)
            if df is not None and len(df) > 0:
                return df
            errors.append(f"{src}: 空数据")
        except Exception as e:  # noqa: BLE001
            errors.append(f"{src}: {type(e).__name__}: {e}")
    raise RuntimeError(f"fetch_index_daily({code}) 失败: " + "; ".join(errors))


# ---------------------------- 离线合成数据（演示/测试） ----------------------------

def synthetic_codes(n_stocks: int = 40) -> list[str]:
    codes = []
    for i in range(n_stocks):
        if i % 2 == 0:
            codes.append(f"{600000 + i:06d}")
        else:
            codes.append(f"{i:06d}")
    return codes


def make_synthetic_daily(n_stocks: int = 40, n_days: int = 420, start: str = "2023-01-03",
                         seed: int = 42) -> pd.DataFrame:
    """生成带横截面动量/反转结构的确定性日线面板（仅用于离线演示与单元测试，非真实行情）。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n_days)
    codes = synthetic_codes(n_stocks)
    n = len(dates)

    # 市场因子 + 缓慢变化的个股 alpha（制造动量）+ 短期反转项
    mkt = rng.normal(0.0002, 0.009, size=n)
    alpha_state = np.zeros((n, n_stocks))
    a = rng.normal(0.0, 1.0, size=n_stocks)
    for t in range(n):
        a = 0.985 * a + rng.normal(0.0, 0.12, size=n_stocks)   # 半衰期约 45 日
        alpha_state[t] = a
    idio = rng.normal(0.0, 0.014, size=(n, n_stocks))
    rev = np.zeros((n, n_stocks))
    for t in range(1, n):
        rev[t] = -0.12 * idio[t - 1]
    beta = rng.uniform(0.7, 1.3, size=n_stocks)
    rets = beta[None, :] * mkt[:, None] + 0.00035 * alpha_state + idio + rev
    rets = np.clip(rets, -0.095, 0.095)
    close = 10.0 * np.exp(rng.uniform(0, 2.0, size=n_stocks))[None, :] * np.cumprod(1.0 + rets, axis=0)

    prev_close = np.vstack([close[0] / (1.0 + rets[0]), close[:-1]])
    open_ = prev_close * (1.0 + rng.normal(0.0, 0.004, size=(n, n_stocks)))
    hi = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.006, size=(n, n_stocks))))
    lo = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.006, size=(n, n_stocks))))
    base_vol = rng.uniform(2e6, 3e7, size=n_stocks)
    volume = base_vol[None, :] * np.exp(rng.normal(0.0, 0.4, size=(n, n_stocks))) * (1.0 + 4.0 * np.abs(rets))
    vwap = (open_ + close + hi + lo) / 4.0
    amount = volume * vwap
    float_shares = rng.uniform(5e8, 5e9, size=n_stocks)
    turnover = volume / float_shares[None, :]

    frames = []
    for j, code in enumerate(codes):
        frames.append(pd.DataFrame({
            "date": dates, "code": code,
            "open": open_[:, j], "high": hi[:, j], "low": lo[:, j], "close": close[:, j],
            "pre_close": prev_close[:, j], "volume": np.round(volume[:, j], 0),
            "amount": np.round(amount[:, j], 2), "turnover": turnover[:, j],
            "adj_factor": 1.0, "is_st": False,
        }))
    df = pd.concat(frames, ignore_index=True)
    return normalize_daily(df)