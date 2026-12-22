"""基本面数据（估值/质量/成长），严格按公告日（ann_date）point-in-time 对齐，防未来函数。

数据落盘：data/fundamental/fundamental.parquet，长表列：
code, ann_date, report_date, pe, pb, ps, dividend_yield, roe, roa, gross_margin,
debt_ratio, ocf, rev_yoy, profit_yoy
- 真实数据可由 AKShare / 公开源补充，缺失年份如实留空，不臆造；
- 离线/演示模式提供 make_synthetic_fundamental（确定性合成，仅用于测试与研究骨架）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FUND_COLS = ["code", "ann_date", "report_date", "pe", "pb", "ps", "dividend_yield", "roe", "roa",
             "gross_margin", "debt_ratio", "ocf", "rev_yoy", "profit_yoy"]
VALUE_COLS = ["pe", "pb", "ps", "dividend_yield", "roe", "roa", "gross_margin", "debt_ratio", "ocf",
              "rev_yoy", "profit_yoy"]


def fundamental_path(cfg: dict) -> Path:
    p = Path(cfg.get("_root", ".")) / "data" / "fundamental"
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_fundamental(df: pd.DataFrame, cfg: dict) -> Path:
    out = df.copy()
    out["code"] = out["code"].astype(str).str.zfill(6)
    for c in ("ann_date", "report_date"):
        if c in out.columns:
            out[c] = pd.to_datetime(out[c]).dt.strftime("%Y-%m-%d")
    for c in FUND_COLS:
        if c not in out.columns:
            out[c] = np.nan
    out = out[FUND_COLS].sort_values(["code", "ann_date"]).reset_index(drop=True)
    p = fundamental_path(cfg) / "fundamental.parquet"
    out.to_parquet(p, index=False)
    return p


def read_fundamental(cfg: dict) -> pd.DataFrame:
    p = fundamental_path(cfg) / "fundamental.parquet"
    if not p.exists():
        return pd.DataFrame(columns=FUND_COLS)
    df = pd.read_parquet(p)
    df["code"] = df["code"].astype(str).str.zfill(6)
    return df


def make_synthetic_fundamental(codes: list[str], start: str = "2021-03-31", end: str = "2024-12-31",
                               seed: int = 42) -> pd.DataFrame:
    """确定性合成季度基本面（含公告日 = 报告期后 30–90 天），仅用于离线演示/测试。"""
    rng = np.random.default_rng(seed)
    codes = [str(c).zfill(6) for c in codes]
    # 报告期：季度末
    periods = pd.date_range(start=start, end=end, freq="QE")
    rows = []
    for code in codes:
        pe0 = float(np.exp(rng.normal(np.log(18.0), 0.5)))
        pb0 = float(np.exp(rng.normal(np.log(1.6), 0.4)))
        ps0 = float(np.exp(rng.normal(np.log(2.0), 0.6)))
        dy0 = float(np.clip(rng.normal(0.025, 0.015), 0.0, 0.08))
        roe0 = float(rng.normal(0.10, 0.07))
        roa0 = roe0 * rng.uniform(0.35, 0.65)
        gm0 = float(np.clip(rng.normal(0.30, 0.12), 0.02, 0.9))
        debt0 = float(np.clip(rng.normal(0.50, 0.15), 0.05, 0.95))
        ocf0 = roe0 * rng.uniform(0.5, 1.5)
        rev0 = float(rng.normal(0.10, 0.20))
        prof0 = float(rng.normal(0.10, 0.30))
        for per in periods:
            pe = pe0 * float(np.exp(rng.normal(0, 0.12)))
            pb = pb0 * float(np.exp(rng.normal(0, 0.08)))
            ps = ps0 * float(np.exp(rng.normal(0, 0.08)))
            dy = float(np.clip(dy0 * float(np.exp(rng.normal(0, 0.15))), 0.0, 0.12))
            roe = roe0 + float(rng.normal(0, 0.015))
            roa = roa0 + float(rng.normal(0, 0.008))
            gm = float(np.clip(gm0 + rng.normal(0, 0.02), 0.0, 0.95))
            debt = float(np.clip(debt0 + rng.normal(0, 0.03), 0.02, 0.98))
            ocf = ocf0 + float(rng.normal(0, 0.02))
            rev_yoy = rev0 + float(rng.normal(0, 0.10))
            profit_yoy = prof0 + float(rng.normal(0, 0.15))
            ann = per + pd.Timedelta(days=int(rng.integers(30, 91)))
            rows.append({"code": code, "ann_date": ann.strftime("%Y-%m-%d"), "report_date": per.strftime("%Y-%m-%d"),
                         "pe": pe, "pb": pb, "ps": ps, "dividend_yield": dy, "roe": roe, "roa": roa,
                         "gross_margin": gm, "debt_ratio": debt, "ocf": ocf, "rev_yoy": rev_yoy,
                         "profit_yoy": profit_yoy})
    return pd.DataFrame(rows, columns=FUND_COLS).sort_values(["code", "ann_date"]).reset_index(drop=True)


def load_or_make_fundamental(cfg: dict, daily: pd.DataFrame, offline: bool = False) -> pd.DataFrame:
    """读基本面；缺失则用日线股票池/时间范围生成合成基本面并落盘。"""
    fund = read_fundamental(cfg)
    if len(fund):
        return fund
    codes = sorted(pd.Series(daily["code"]).astype(str).str.zfill(6).unique())
    dates = pd.to_datetime(daily["date"])
    start = (dates.min() - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
    end = dates.max().strftime("%Y-%m-%d")
    fund = make_synthetic_fundamental(codes, start=start, end=end, seed=42)
    write_fundamental(fund, cfg)
    return fund


def align_pit(fund: pd.DataFrame, dates) -> pd.DataFrame:
    """按公告日 point-in-time 对齐：对每个估值日 d，每只股票取 ann_date <= d 的最新一期财报。

    返回长表 [date, code, ann_date, report_date, <VALUE_COLS>]；d 之前没有任何公告则值为 NaN。
    """
    cols = ["date", "code", "ann_date", "report_date"] + VALUE_COLS
    if fund is None or len(fund) == 0:
        return pd.DataFrame(columns=cols)
    f = fund.copy()
    f["code"] = f["code"].astype(str).str.zfill(6)
    f["ann_date"] = pd.to_datetime(f["ann_date"]).dt.normalize()
    if "report_date" in f.columns:
        f["report_date"] = pd.to_datetime(f["report_date"]).dt.normalize()
    else:
        f["report_date"] = pd.NaT
    dts = pd.to_datetime(pd.Series(list(dates))).dt.normalize().drop_duplicates().sort_values().values
    out = []
    for code, g in f.sort_values("ann_date").groupby("code", sort=True):
        ann = g["ann_date"].values.astype("datetime64[ns]")
        idx = ann.searchsorted(dts, side="right") - 1
        block = pd.DataFrame({"date": dts, "code": code})
        ok = idx >= 0
        safe = np.clip(idx, 0, len(g) - 1)
        block["ann_date"] = np.where(ok, ann[safe], np.datetime64("NaT"))
        block["report_date"] = np.where(ok, g["report_date"].values.astype("datetime64[ns]")[safe], np.datetime64("NaT"))
        for c in VALUE_COLS:
            vals = pd.to_numeric(g[c], errors="coerce").values if c in g.columns else np.full(len(g), np.nan)
            block[c] = np.where(ok, vals[safe], np.nan)
        out.append(block)
    res = pd.concat(out, ignore_index=True)
    res["date"] = pd.to_datetime(res["date"]).dt.strftime("%Y-%m-%d")
    res["ann_date"] = pd.to_datetime(res["ann_date"]).dt.strftime("%Y-%m-%d")
    res["report_date"] = pd.to_datetime(res["report_date"]).dt.strftime("%Y-%m-%d")
    return res[cols].sort_values(["date", "code"]).reset_index(drop=True)


def point_in_time_snapshot(fund: pd.DataFrame, date) -> pd.DataFrame:
    """某日 point-in-time 基本面快照（index=code）。"""
    ds = pd.Timestamp(date).strftime("%Y-%m-%d")
    long = align_pit(fund, [ds])
    if len(long) == 0:
        return pd.DataFrame(columns=VALUE_COLS)
    return long.set_index("code")[VALUE_COLS + ["ann_date", "report_date"]]