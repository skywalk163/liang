"""本地数据湖：Parquet 落盘（按年分区）+ DuckDB 视图查询。

目录约定（相对项目根，见 策划书 3.2）：
  data/raw/daily/{year}.parquet    全 A 日线（不复权 OHLCV + 复权因子 + 状态）
  data/ref/{name}.parquet          辅助表（index_daily / index_constituents / industry / daily_status / pool_flags ...）
  data/factors/factors_{date}.parquet 因子
  data/paper/ledger.duckdb         虚拟模拟盘台账
"""
from __future__ import annotations

import os
from pathlib import Path

import duckdb
import pandas as pd

from ..config import data_dir, ensure_dir

DAILY_COLUMNS = [
    "date", "code", "open", "high", "low", "close", "pre_close",
    "volume", "amount", "turnover", "adj_factor", "is_st",
]

CODE_COLUMNS = ("code",)
FLOAT_COLUMNS = ["open", "high", "low", "close", "pre_close", "volume", "amount", "turnover", "adj_factor"]


def normalize_code(code) -> str:
    """统一为 6 位数字代码：'sh600000'/'600000.SH'/600000 -> '600000'。"""
    s = str(code).strip()
    if "." in s:
        a, b = s.split(".", 1)
        s = b if b.isdigit() else a
    for pre in ("sh", "sz", "bj", "SH", "SZ", "BJ"):
        if s.startswith(pre):
            s = s[len(pre):]
    digits = "".join(ch for ch in s if ch.isdigit())
    return digits.zfill(6)[-6:] if digits else s


def normalize_daily(df: pd.DataFrame) -> pd.DataFrame:
    """补齐 schema、规范代码/日期/类型，排序去重。"""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=DAILY_COLUMNS)
    out = df.copy()
    for col in DAILY_COLUMNS:
        if col not in out.columns:
            if col == "adj_factor":
                out[col] = 1.0
            elif col == "is_st":
                out[col] = False
            elif col in ("turnover", "amount"):
                out[col] = float("nan")
            else:
                out[col] = float("nan")
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    out["code"] = out["code"].map(normalize_code)
    for col in FLOAT_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    out["is_st"] = out["is_st"].fillna(False).astype(bool)
    out = out[DAILY_COLUMNS]
    out = out.drop_duplicates(["date", "code"], keep="last")
    out = out.sort_values(["code", "date"]).reset_index(drop=True)
    # pre_close 缺失时用同股上一交易日 close 补（只向后看，绝不用未来）
    if out["pre_close"].isna().any():
        prev = out.groupby("code", sort=False)["close"].shift(1)
        out["pre_close"] = out["pre_close"].fillna(prev)
    return out


def daily_dir(cfg: dict) -> Path:
    return ensure_dir(data_dir(cfg, "raw", "daily"))


def aux_dir(cfg: dict) -> Path:
    return ensure_dir(data_dir(cfg, "ref"))  # 注意：Windows 保留名 aux 不能作目录名


def daily_path(cfg: dict, year: int | str) -> Path:
    return daily_dir(cfg) / f"{year}.parquet"


def daily_files(cfg: dict) -> list[Path]:
    d = daily_dir(cfg)
    return sorted(p for p in d.glob("*.parquet") if p.stat().st_size > 0)


def has_daily(cfg: dict) -> bool:
    return len(daily_files(cfg)) > 0


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def write_daily(df: pd.DataFrame, cfg: dict) -> dict[int, int]:
    """幂等写入：按年份分区，与已有文件合并去重后原子替换。返回 {year: 行数}。"""
    norm = normalize_daily(df)
    if len(norm) == 0:
        return {}
    written: dict[int, int] = {}
    for year, part in norm.groupby(norm["date"].dt.year):
        path = daily_path(cfg, int(year))
        if path.exists():
            old = pd.read_parquet(path)
            part = normalize_daily(pd.concat([old, part], ignore_index=True))
        part = part.sort_values(["code", "date"]).reset_index(drop=True)
        _atomic_write_parquet(part, path)
        written[int(year)] = len(part)
    return written


def _empty_daily() -> pd.DataFrame:
    return pd.DataFrame(columns=DAILY_COLUMNS)


def read_daily(cfg: dict, start: str | None = None, end: str | None = None,
               codes: list[str] | None = None, columns: list[str] | None = None) -> pd.DataFrame:
    """从 Parquet 读日线；start/end 为闭区间 YYYY-MM-DD；无数据返回空 schema。"""
    files = daily_files(cfg)
    if not files:
        return _empty_daily()
    sel = "*" if not columns else ", ".join(columns)
    con = duckdb.connect(":memory:")
    try:
        glob = str(daily_dir(cfg) / "*.parquet").replace("\\", "/")
        sql = f"SELECT {sel} FROM read_parquet('{glob}') WHERE 1=1"
        params: list = []
        if start:
            sql += " AND date >= CAST(? AS DATE)"
            params.append(str(start)[:10])
        if end:
            sql += " AND date <= CAST(? AS DATE)"
            params.append(str(end)[:10])
        if codes:
            ph = ", ".join(["?"] * len(codes))
            sql += f" AND code IN ({ph})"
            params.extend([normalize_code(c) for c in codes])
        sql += " ORDER BY date, code"
        df = con.execute(sql, params).fetchdf()
        return df
    finally:
        con.close()


def latest_date(cfg: dict, codes: list[str] | None = None) -> str | None:
    files = daily_files(cfg)
    if not files:
        return None
    con = duckdb.connect(":memory:")
    try:
        glob = str(daily_dir(cfg) / "*.parquet").replace("\\", "/")
        sql = f"SELECT MAX(date) FROM read_parquet('{glob}')"
        params: list = []
        if codes:
            ph = ", ".join(["?"] * len(codes))
            sql += f" WHERE code IN ({ph})"
            params.extend([normalize_code(c) for c in codes])
        val = con.execute(sql, params).fetchone()[0]
        if val is None:
            return None
        return str(val)[:10]
    finally:
        con.close()


def date_range(cfg: dict) -> tuple[str | None, str | None]:
    files = daily_files(cfg)
    if not files:
        return None, None
    con = duckdb.connect(":memory:")
    try:
        glob = str(daily_dir(cfg) / "*.parquet").replace("\\", "/")
        a, b = con.execute(f"SELECT MIN(date), MAX(date) FROM read_parquet('{glob}')").fetchone()
        return (str(a)[:10] if a else None, str(b)[:10] if b else None)
    finally:
        con.close()


def list_codes(cfg: dict) -> list[str]:
    if not has_daily(cfg):
        return []
    con = duckdb.connect(":memory:")
    try:
        glob = str(daily_dir(cfg) / "*.parquet").replace("\\", "/")
        return [r[0] for r in con.execute(f"SELECT DISTINCT code FROM read_parquet('{glob}') ORDER BY code").fetchall()]
    finally:
        con.close()


def trade_dates(cfg: dict, start: str | None = None, end: str | None = None) -> list[str]:
    if not has_daily(cfg):
        return []
    con = duckdb.connect(":memory:")
    try:
        glob = str(daily_dir(cfg) / "*.parquet").replace("\\", "/")
        sql = f"SELECT DISTINCT date FROM read_parquet('{glob}') WHERE 1=1"
        params: list = []
        if start:
            sql += " AND date >= CAST(? AS DATE)"
            params.append(str(start)[:10])
        if end:
            sql += " AND date <= CAST(? AS DATE)"
            params.append(str(end)[:10])
        sql += " ORDER BY date"
        return [str(r[0])[:10] for r in con.execute(sql, params).fetchall()]
    finally:
        con.close()


# ---------------------------- 辅助表（aux） ----------------------------

def write_aux(cfg: dict, name: str, df: pd.DataFrame) -> Path:
    path = aux_dir(cfg) / f"{name}.parquet"
    _atomic_write_parquet(df.reset_index(drop=True), path)
    return path


def read_aux(cfg: dict, name: str) -> pd.DataFrame | None:
    path = aux_dir(cfg) / f"{name}.parquet"
    if not path.exists() or path.stat().st_size == 0:
        return None
    return pd.read_parquet(path)


def aux_files(cfg: dict) -> dict[str, Path]:
    d = aux_dir(cfg)
    return {p.stem: p for p in sorted(d.glob("*.parquet")) if p.stat().st_size > 0}


# ---------------------------- DuckDB 视图 ----------------------------

def duck(cfg: dict) -> duckdb.DuckDBPyConnection:
    """返回带视图的 DuckDB 连接：daily（日线）、各 aux 表（index_daily 等）。"""
    con = duckdb.connect(":memory:")
    files = daily_files(cfg)
    if files:
        glob = str(daily_dir(cfg) / "*.parquet").replace("\\", "/")
        con.execute(f"CREATE VIEW daily AS SELECT * FROM read_parquet('{glob}')")
    else:
        con.execute("CREATE VIEW daily AS SELECT CAST(NULL AS DATE) AS date, CAST(NULL AS VARCHAR) AS code WHERE FALSE")
    for name, path in aux_files(cfg).items():
        p = str(path).replace("\\", "/")
        con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{p}')")
    return con


def save_table(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    _atomic_write_parquet(df.reset_index(drop=True), path)
    return path


def load_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)

def apply_adj_prices(daily: pd.DataFrame) -> pd.DataFrame:
    """把后复权因子应用到 OHLC/pre_close，返回新表（幂等）。

    adj_factor 为「后复权价 / 不复权价」按末日归一后的比值。价格乘因子后
    把 adj_factor 置 1.0，重复调用不会二次调整；volume/amount/turnover 不变。
    """
    if daily is None or len(daily) == 0 or "adj_factor" not in getattr(daily, "columns", []):
        return daily
    out = daily.copy()
    af = pd.to_numeric(out["adj_factor"], errors="coerce").fillna(1.0).astype(float)
    if bool((af == 1.0).all()):
        return out
    for col in ("open", "high", "low", "close", "pre_close"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce") * af
    out["adj_factor"] = 1.0
    return out
