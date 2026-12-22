"""数据质检：每日报告 outputs/data_quality_{date}.md + Baostock 抽样对拍（>0.5% 报警）。"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import outputs_dir
from . import sources, store

# 质量阈值
LIMIT_UP_DOWN_TOL = 0.005
RET_OUTLIER = 0.25            # 单日涨跌超过 ±25% 视为异常（A 股主板 10%、双创 20%、北交所 30% 以内）
MIN_COVERAGE = 4500           # 全市场单日应覆盖 ≥ 4500 只
CROSS_CHECK_TOL = 0.005       # Baostock 对拍：收盘价偏差 > 0.5% 报警


def check_daily(cfg: dict, date: str | None = None, recent_days: int = 1) -> dict:
    """对最新一日（及近 recent_days 日）做结构与数值质检，返回指标与问题清单。"""
    d0, d1 = store.date_range(cfg)
    issues: list[str] = []
    warns: list[str] = []
    if not d0:
        return {"date": None, "ok": False, "issues": ["本地无日线数据"], "warns": [], "metrics": {}}
    date = date or d1
    df = store.read_daily(cfg, end=date)
    if len(df) == 0:
        return {"date": date, "ok": False, "issues": [f"{date} 无数据"], "warns": [], "metrics": {}}
    dates = store.trade_dates(cfg, end=date)
    last_dates = dates[-recent_days:]
    cur = df[df["date"] >= pd.Timestamp(last_dates[0])].copy()

    metrics: dict = {"date": date, "first_date": d0, "last_date": d1, "n_dates": len(dates),
                     "n_rows": int(len(df)), "n_codes": int(df["code"].nunique())}
    # 1) 覆盖度
    per_day = cur.groupby("date")["code"].nunique()
    metrics["latest_cover"] = int(per_day.iloc[-1])
    metrics["min_cover_recent"] = int(per_day.min())
    if metrics["latest_cover"] < MIN_COVERAGE:
        warns.append(f"最新日覆盖 {metrics['latest_cover']} 只 < {MIN_COVERAGE}（小样本/离线演示数据可忽略；真实全市场同步必须达标）")

    # 2) 结构异常
    bad_hl = cur["high"] < cur["low"]
    bad_price = (cur[["open", "high", "low", "close"]] <= 0).any(axis=1) | cur[["open", "high", "low", "close"]].isna().any(axis=1)
    metrics["bad_high_low"] = int(bad_hl.sum())
    metrics["bad_price"] = int(bad_price.sum())
    if metrics["bad_high_low"] > 0:
        issues.append(f"high<low 的行：{metrics['bad_high_low']} 条")
    if metrics["bad_price"] > 0:
        issues.append(f"价格 <=0 或缺失的行：{metrics['bad_price']} 条")

    # 3) 重复
    dup = int(cur.duplicated(["date", "code"]).sum())
    metrics["duplicates"] = dup
    if dup:
        issues.append(f"重复 (date, code) 行：{dup}")

    # 4) 收益异常
    ret = cur["close"] / cur["pre_close"].replace(0, np.nan) - 1.0
    outliers = int((ret.abs() > RET_OUTLIER).sum())
    metrics["ret_outliers"] = outliers
    if outliers:
        issues.append(f"|日涨跌| > {RET_OUTLIER:.0%} 的异常收益：{outliers} 条")

    # 5) 零成交/缺失
    zero_vol = int((cur["volume"].fillna(0) <= 0).sum())
    metrics["zero_volume"] = zero_vol
    if zero_vol > max(50, 0.02 * len(cur)):
        warns.append(f"零成交行偏多：{zero_vol}")

    # 6) 连续性：最近一日相对上一交易日的股票数骤降
    if len(per_day) >= 2:
        prev = int(per_day.iloc[-2])
        cur_n = int(per_day.iloc[-1])
        metrics["cover_change"] = cur_n - prev
        if prev > 100 and cur_n < prev * 0.8:
            issues.append(f"最新日股票数骤降：{prev} -> {cur_n}")
        elif prev > 100 and cur_n > prev * 1.5:
            warns.append(f"最新日股票数骤增：{prev} -> {cur_n}")

    ok = len(issues) == 0
    return {"date": date, "ok": ok, "issues": issues, "warns": warns, "metrics": metrics}


def cross_check_baostock(cfg: dict, date: str | None = None, sample: int = 50, seed: int = 0) -> dict:
    """随机抽样 Baostock 对拍收盘价：偏差 > 0.5% 的只数/占比，超阈值报警。"""
    date = date or store.latest_date(cfg)
    res = {"date": date, "sample": 0, "compared": 0, "mismatch": 0, "mismatch_ratio": 0.0, "alert": False, "note": ""}
    if not date:
        res["note"] = "无数据"
        return res
    day = store.read_daily(cfg, start=date, end=date)
    if len(day) == 0:
        res["note"] = "当日无数据"
        return res
    codes = sorted(day["code"].tolist())
    rng = random.Random(seed)
    picked = rng.sample(codes, min(sample, len(codes)))
    res["sample"] = len(picked)
    close_map = dict(zip(day["code"], day["close"]))
    mism = 0
    compared = 0
    errors = 0
    try:
        import baostock as bs

        bs.login()
    except Exception as e:  # noqa: BLE001
        res["note"] = f"baostock 不可用：{e}"
        return res
    try:
        for c in picked:
            try:
                rs = bs.query_history_k_data_plus(sources.to_bs_code(c), "date,close", start_date=date, end_date=date,
                                                  frequency="d", adjustflag="3")
                rows = []
                while rs.error_code == "0" and rs.next():
                    rows.append(rs.get_row_data())
                if not rows:
                    continue
                bclose = float(rows[0][1])
                aclose = float(close_map[c])
                compared += 1
                if aclose > 0 and abs(bclose - aclose) / aclose > CROSS_CHECK_TOL:
                    mism += 1
            except Exception:  # noqa: BLE001
                errors += 1
                continue
    finally:
        try:
            bs.logout()
        except Exception:  # noqa: BLE001
            pass
    res["compared"] = compared
    res["mismatch"] = mism
    res["errors"] = errors
    res["mismatch_ratio"] = (mism / compared) if compared else 0.0
    res["alert"] = compared > 0 and res["mismatch_ratio"] > CROSS_CHECK_TOL
    if compared == 0:
        res["note"] = "对拍无有效样本（网络/接口受限）"
    return res


def write_quality_report(cfg: dict, result: dict, cross: dict | None = None) -> Path:
    date = result.get("date") or "unknown"
    out_dir = outputs_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"data_quality_{date}.md"
    m = result.get("metrics", {})
    lines = [f"# 数据质检报告 {date}", "",
             f"- 结论：**{'PASS' if result.get('ok') else 'FAIL'}**（issues={len(result.get('issues', []))}, warns={len(result.get('warns', []))}）",
             f"- 数据区间：{m.get('first_date')} ~ {m.get('last_date')}，交易日 {m.get('n_dates')}，总行数 {m.get('n_rows')}，股票数 {m.get('n_codes')}",
             f"- 最新日覆盖：{m.get('latest_cover')} 只（阈值 {MIN_COVERAGE}）；近期最小覆盖 {m.get('min_cover_recent')}",
             f"- 结构异常：high<low {m.get('bad_high_low')}；价格缺失/<=0 {m.get('bad_price')}；重复 {m.get('duplicates')}；|涨跌|>{RET_OUTLIER:.0%} {m.get('ret_outliers')}；零成交 {m.get('zero_volume')}",
             ""]
    if result.get("issues"):
        lines += ["## 阻断问题", ""] + [f"- ❌ {x}" for x in result["issues"]] + [""]
    if result.get("warns"):
        lines += ["## 警告", ""] + [f"- ⚠️ {x}" for x in result["warns"]] + [""]
    if cross is not None:
        lines += ["## Baostock 抽样对拍", "",
                  f"- 抽样 {cross.get('sample')}，有效对比 {cross.get('compared')}，偏差>{CROSS_CHECK_TOL:.1%} 的 {cross.get('mismatch')} 只（{cross.get('mismatch_ratio', 0):.2%}）",
                  f"- 结论：{'🚨 报警' if cross.get('alert') else '正常'}" + (f"（{cross.get('note')}）" if cross.get("note") else ""), ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def run_quality(cfg: dict, date: str | None = None, cross_check: bool = True, sample: int = 50) -> dict:
    result = check_daily(cfg, date)
    cross = None
    if cross_check and result.get("date"):
        try:
            cross = cross_check_baostock(cfg, result["date"], sample=sample)
        except Exception as e:  # noqa: BLE001
            cross = {"date": result["date"], "sample": 0, "compared": 0, "mismatch": 0,
                     "mismatch_ratio": 0.0, "alert": False, "note": f"对拍异常：{e}"}
    path = write_quality_report(cfg, result, cross)
    result["cross"] = cross
    result["report"] = str(path)
    return result