"""真实数据覆盖与 PIT 可用性审计（T-1284，只读）。

回答四个问题：
  1. 本地日线覆盖多少行/股票/交易日；
  2. PIT 成分快照有多少期、来自哪里（逐期来源表优先，缺失回退 ``index_constituents_meta``）；
  3. 交易日中有多少天存在可用的 as-of 快照、多少天早于首个快照；
  4. 最新快照成分与日线股票池的交集 / 仅日线 / 仅快照差异。

约束：
  * **纯本地、严格只读**：不建目录、不写数据/台账/报告、不联网、不训练；
  * 不修改 ``pit.py`` / ``auxdata.py``（对来源表“有则用、无则回退 meta”）；
  * 异常/空数据安全：数据缺失或无法判断时明确写“无法判断”，不伪造覆盖率或结论；
  * 返回可 JSON 序列化 dict；``render_audit_markdown`` 输出紧凑 Markdown 片段。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SNAPSHOT_COLUMNS = ["date", "index_code", "code"]
SYNTHETIC_MARKERS = ("synthetic", "demo", "simulated", "fake", "offline")
MIN_HISTORY_SNAPSHOTS = 2          # 少于 2 期快照视为历史过短（无法区分历史与当前）
SNAPSHOT_SELF_COVERAGE_MIN = 0.8   # 最新快照成分在日线中的占比下限
DAILY_COVERED_BY_SNAPSHOT_MIN = 0.5  # 日线股票池被最新快照覆盖的占比下限

# 兼容旧审计字段（避免外部直接读顶层时缺字段）：核心结构见 audit_real_data
WARNING_DESCRIPTIONS = {
    "PIT_NO_DAILY": "本地没有日线数据，无法判断交易日覆盖与股票池交集",
    "PIT_NO_SNAPSHOTS": "没有任何指数成分快照，无法判断 PIT as-of 可用性",
    "PIT_SYNTHETIC_ONLY": "现有成分快照来源均为 synthetic/unknown，不是真实历史成分",
    "PIT_HISTORY_SHORT": "成分快照期数不足（<2），历史过短，无法区分历史与当前成分",
    "PIT_BEFORE_FIRST_SNAPSHOT": "审计区间内存在早于首个成分快照的交易日，严格 as-of 无可用成分",
    "PIT_SNAPSHOT_COVERS_LITTLE": "最新快照成分与日线股票池交集偏小，数据对齐存疑",
    "PIT_ASOF_COVERAGE_LOW": "有 as-of 快照可用的交易日占比偏低",
    "PIT_META_SOURCE_FALLBACK": "缺少逐期来源表，来源回退 index_constituents_meta 单一来源，无法逐期区分",
    "PIT_MIXED_SOURCES": "快照来源含真实与合成混合，真实历史覆盖不完整",
    "PIT_AUDIT_ERROR": "真实数据覆盖审计异常，已降级",
}


def _norm_source(source: Any) -> str:
    s = str(source or "").strip().lower()
    return s or "unknown"


def _is_synthetic_source(source: Any) -> bool:
    s = _norm_source(source)
    return any(m in s for m in SYNTHETIC_MARKERS)


def _is_real_source(source: Any) -> bool:
    s = _norm_source(source)
    return s not in ("", "unknown") and not _is_synthetic_source(s)


def _root_of(cfg: dict | None) -> Path:
    cfg = cfg or {}
    return Path(cfg.get("_root") or ".").resolve()


def _safe_num(v: Any) -> float | None:
    try:
        f = float(v)
        return f if np.isfinite(f) else None
    except Exception:  # noqa: BLE001
        return None


def _read_parquet_ro(path: Path) -> pd.DataFrame | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        return pd.read_parquet(path)
    except Exception:  # noqa: BLE001 坏文件按缺失处理（不抛异常、不写文件）
        return None


def _read_daily_ro(cfg: dict, start: str | None, end: str | None,
                   daily: pd.DataFrame | None = None) -> pd.DataFrame | None:
    """只读加载日线（存在分区文件才读）；返回 None 表示没有日线。"""
    if daily is not None:
        df = pd.DataFrame(daily)
    else:
        d = _root_of(cfg) / "data" / "raw" / "daily"
        files = sorted(p for p in d.glob("*.parquet") if p.stat().st_size > 0) if d.exists() else []
        if not files:
            return None
        try:
            import duckdb

            glob = str(d / "*.parquet").replace("\\", "/")
            con = duckdb.connect(":memory:")
            try:
                sql = f"SELECT * FROM read_parquet('{glob}') WHERE 1=1"
                params: list[Any] = []
                if start:
                    sql += " AND date >= CAST(? AS DATE)"
                    params.append(str(start)[:10])
                if end:
                    sql += " AND date <= CAST(? AS DATE)"
                    params.append(str(end)[:10])
                sql += " ORDER BY date, code"
                df = con.execute(sql, params).fetchdf()
            finally:
                con.close()
        except Exception:  # noqa: BLE001
            return None
    if df is None or len(df) == 0 or not {"date", "code"} <= set(df.columns):
        return pd.DataFrame(columns=["date", "code"])
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.normalize()
    out = out[out["date"].notna()].copy()
    out["code"] = out["code"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(6)
    if start:
        out = out[out["date"] >= pd.Timestamp(start).normalize()]
    if end:
        out = out[out["date"] <= pd.Timestamp(end).normalize()]
    return out


def _normalize_snap(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=SNAPSHOT_COLUMNS)
    try:
        d = pd.DataFrame(df).copy()
        d.columns = [str(c).strip() for c in d.columns]
        if not {"date", "index_code", "code"} <= set(d.columns):
            return pd.DataFrame(columns=SNAPSHOT_COLUMNS)
        d["date"] = pd.to_datetime(d["date"], errors="coerce").dt.normalize()
        d = d[d["date"].notna()].copy()
        d["index_code"] = d["index_code"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(6)
        d["code"] = d["code"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(6)
        d = d[SNAPSHOT_COLUMNS].drop_duplicates()
        return d.sort_values(SNAPSHOT_COLUMNS).reset_index(drop=True)
    except Exception:  # noqa: BLE001
        return pd.DataFrame(columns=SNAPSHOT_COLUMNS)


def _collect_snapshots(cfg: dict, end: str | None) -> dict[str, Any]:
    """读取成分快照并汇总来源：逐期来源表优先，缺失期回退 meta。"""
    ref = _root_of(cfg) / "data" / "ref"
    snap = _normalize_snap(_read_parquet_ro(ref / "index_constituents.parquet"))
    src_raw = _read_parquet_ro(ref / "index_constituents_sources.parquet")
    meta_raw = _read_parquet_ro(ref / "index_constituents_meta.parquet")
    meta_source, meta_updated = "unknown", ""
    if meta_raw is not None and len(meta_raw):
        try:
            if "source" in meta_raw.columns:
                meta_source = _norm_source(meta_raw["source"].iloc[0])
            if "updated" in meta_raw.columns:
                meta_updated = str(meta_raw["updated"].iloc[0])
        except Exception:  # noqa: BLE001
            pass

    end_ts = pd.Timestamp(end).normalize() if end else None
    if end_ts is not None and len(snap):
        snap = snap[snap["date"] <= end_ts].reset_index(drop=True)

    src_map: dict[tuple[str, str], str] = {}
    if src_raw is not None and len(src_raw):
        try:
            sd = pd.DataFrame(src_raw).copy()
            sd.columns = [str(c).strip() for c in sd.columns]
            if {"date", "index_code"} <= set(sd.columns):
                sd["date"] = pd.to_datetime(sd["date"], errors="coerce").dt.normalize()
                sd = sd[sd["date"].notna()]
                for _, r in sd.iterrows():
                    key = (str(pd.Timestamp(r["date"]).date()), str(r["index_code"]).zfill(6))
                    src_map[key] = _norm_source(r.get("source"))
        except Exception:  # noqa: BLE001
            src_map = {}

    periods: list[dict[str, Any]] = []
    if len(snap):
        for (d, idx), part in snap.groupby(["date", "index_code"], sort=True):
            key = (str(pd.Timestamp(d).date()), str(idx).zfill(6))
            from_meta = key not in src_map
            src = src_map.get(key, meta_source)
            periods.append({
                "date": key[0], "index_code": key[1], "n_codes": int(len(part)),
                "source": src, "real": _is_real_source(src), "synthetic": _is_synthetic_source(src),
                "from_meta": bool(from_meta),
            })

    snap_dates = sorted({p["date"] for p in periods})
    sources: dict[str, int] = {}
    for p in periods:
        sources[p["source"]] = sources.get(p["source"], 0) + 1
    meta_fallback = bool(periods) and any(p["from_meta"] for p in periods)
    source_basis = "none"
    if periods:
        source_basis = "per_period_table" if not meta_fallback and len(src_map) else (
            "meta_fallback" if meta_fallback else "per_period_table")
        if meta_fallback and src_map:
            source_basis = "mixed_period_table_meta_fallback"
    by_index_latest: dict[str, dict[str, Any]] = {}
    if len(snap):
        for idx, part in snap.groupby("index_code", sort=True):
            latest = part["date"].max()
            cur = part[part["date"] == latest]
            by_index_latest[str(idx).zfill(6)] = {
                "date": str(pd.Timestamp(latest).date()),
                "n_codes": int(cur["code"].nunique()),
            }
    has_real = any(p["real"] for p in periods)
    has_synthetic = any(p["synthetic"] for p in periods)
    n_dates = len(snap_dates)
    return {
        "snap": snap,
        "n_snapshot_dates": n_dates,
        "first_date": snap_dates[0] if snap_dates else None,
        "last_date": snap_dates[-1] if snap_dates else None,
        "snapshot_dates": snap_dates,
        "n_periods": len(periods),
        "by_index_latest": dict(sorted(by_index_latest.items())),
        "sources": dict(sorted(sources.items())),
        "source_basis": source_basis,
        "meta_source": meta_source,
        "meta_updated": meta_updated,
        "meta_fallback": bool(meta_fallback),
        "has_real_history": bool(has_real),
        "has_synthetic": bool(has_synthetic),
        "synthetic_only": bool(n_dates > 0 and not has_real),
        "periods": periods,
    }


def _warning(code: str, message: str | None = None, level: str = "warn") -> dict[str, str]:
    return {"code": code, "level": level, "message": message or WARNING_DESCRIPTIONS.get(code, code)}


def audit_real_data(cfg: dict, start: str | None = None, end: str | None = None,
                    daily: pd.DataFrame | None = None) -> dict[str, Any]:
    """真实数据覆盖与 PIT 可用性只读审计（异常/空数据安全，返回可 JSON 序列化 dict）。"""
    root = _root_of(cfg)
    daily_df = _read_daily_ro(cfg, start, end, daily=daily)
    has_daily_files = daily_df is not None and len(daily_df) > 0
    daily_info: dict[str, Any] = {
        "n_rows": 0, "n_codes": 0, "n_days": 0, "first_date": None, "last_date": None,
        "window_start": str(pd.Timestamp(start).date()) if start else None,
        "window_end": str(pd.Timestamp(end).date()) if end else None,
    }
    trade_dates: list[pd.Timestamp] = []
    daily_codes: set[str] = set()
    if has_daily_files:
        d = daily_df
        dates_s = d["date"].dt.strftime("%Y-%m-%d")
        trade_dates = sorted(pd.Timestamp(x).normalize() for x in d["date"].unique())
        daily_codes = set(d["code"].astype(str).unique())
        daily_info.update({
            "n_rows": int(len(d)),
            "n_codes": int(len(daily_codes)),
            "n_days": int(len(trade_dates)),
            "first_date": str(pd.Timestamp(trade_dates[0]).date()) if trade_dates else None,
            "last_date": str(pd.Timestamp(trade_dates[-1]).date()) if trade_dates else None,
        })
    snap_info = _collect_snapshots(cfg, end=end)
    snap = snap_info["snap"]
    snap_dates = [pd.Timestamp(x).normalize() for x in snap_info["snapshot_dates"]]

    # -------------------- 覆盖统计 --------------------
    n_trade = len(trade_dates)
    first_snap = snap_dates[0] if snap_dates else None
    latest_snap = snap_dates[-1] if snap_dates else None
    coverage: dict[str, Any] = {
        "trading_days": int(n_trade),
        "days_with_asof_snapshot": 0,
        "days_without_asof_snapshot": 0,
        "asof_coverage_ratio": None,
        "days_before_first_snapshot": None,
        "first_snapshot_date": str(first_snap.date()) if first_snap is not None else None,
        "latest_snapshot_date": str(latest_snap.date()) if latest_snap is not None else None,
        "latest_snapshot_n": 0,
        "daily_pool_n": int(len(daily_codes)),
        "intersection_n": 0,
        "only_daily_n": 0,
        "only_snapshot_n": 0,
        "only_daily": [],
        "only_snapshot": [],
        "snapshot_covered_ratio": None,
        "daily_covered_by_snapshot_ratio": None,
        "overlap_jaccard": None,
        "by_index": {},
        "coverage_status": "ok",
        "note": "",
    }
    if n_trade and snap_dates:
        arr = np.array([d.value for d in trade_dates], dtype="int64")
        sarr = np.array([d.value for d in snap_dates], dtype="int64")
        pos = np.searchsorted(sarr, arr, side="right")
        available = int((pos > 0).sum())
        before_first = int((arr < sarr[0]).sum())
        coverage["days_with_asof_snapshot"] = available
        coverage["days_without_asof_snapshot"] = int(n_trade - available)
        coverage["asof_coverage_ratio"] = round(available / n_trade, 6) if n_trade else None
        coverage["days_before_first_snapshot"] = before_first
        # 分指数 as-of 覆盖
        for idx, g in (snap.groupby("index_code", sort=True) if len(snap) else []):
            idx_dates = sorted(pd.Timestamp(x).normalize() for x in g["date"].unique())
            iarr = np.array([d.value for d in idx_dates], dtype="int64")
            ipos = np.searchsorted(iarr, arr, side="right")
            iav = int((ipos > 0).sum())
            coverage["by_index"][str(idx).zfill(6)] = {
                "n_snapshot_dates": len(idx_dates),
                "first_date": str(idx_dates[0].date()),
                "last_date": str(idx_dates[-1].date()),
                "days_with_asof_snapshot": iav,
                "asof_coverage_ratio": round(iav / n_trade, 6) if n_trade else None,
                "days_before_first_snapshot": int((arr < iarr[0]).sum()),
            }
        # 最新快照成分 vs 日线股票池（审计窗口内去重股票）
        latest_rows = snap[snap["date"] == latest_snap] if len(snap) else snap
        snap_codes = set(latest_rows["code"].astype(str).unique()) if len(latest_rows) else set()
        inter = snap_codes & daily_codes
        only_daily = sorted(daily_codes - snap_codes)
        only_snap = sorted(snap_codes - daily_codes)
        coverage.update({
            "latest_snapshot_n": int(len(snap_codes)),
            "intersection_n": int(len(inter)),
            "only_daily_n": int(len(only_daily)),
            "only_snapshot_n": int(len(only_snap)),
            "only_daily": only_daily[:20],
            "only_snapshot": only_snap[:20],
            "snapshot_covered_ratio": round(len(inter) / len(snap_codes), 6) if snap_codes else None,
            "daily_covered_by_snapshot_ratio": round(len(inter) / len(daily_codes), 6) if daily_codes else None,
            "overlap_jaccard": round(len(inter) / len(snap_codes | daily_codes), 6) if (snap_codes | daily_codes) else None,
        })
        coverage["coverage_status"] = "partial" if before_first > 0 else "ok"
    elif not n_trade and not snap_dates:
        coverage["coverage_status"] = "unable_to_determine"
        coverage["note"] = "无法判断：本地既无日线数据也无可用的成分快照"
    elif not n_trade:
        coverage["coverage_status"] = "no_daily"
        coverage["note"] = "无法判断：本地没有日线数据，无法计算交易日 as-of 覆盖与股票池交集"
    elif not snap_dates:
        coverage["coverage_status"] = "no_snapshots"
        coverage["note"] = "无法判断：没有任何指数成分快照，无法计算 as-of 覆盖与股票池交集"

    # -------------------- flags / warnings --------------------
    flags: dict[str, bool] = {
        "has_daily": bool(n_trade > 0),
        "has_snapshots": bool(snap_info["n_snapshot_dates"] > 0),
        "has_real_history": bool(snap_info["has_real_history"]),
        "synthetic_only": bool(snap_info["synthetic_only"]),
        "history_short": bool(snap_info["n_snapshot_dates"] < MIN_HISTORY_SNAPSHOTS),
        "before_first_snapshot": bool((coverage["days_before_first_snapshot"] or 0) > 0),
        "snapshot_covers_little": False,
        "meta_source_fallback": bool(snap_info["meta_fallback"]),
        "mixed_sources": bool(snap_info["has_real_history"] and snap_info["has_synthetic"]),
        "determinable": bool(n_trade > 0 and snap_info["n_snapshot_dates"] > 0),
    }
    if n_trade > 0 and coverage["latest_snapshot_n"] > 0:
        self_cov = coverage["snapshot_covered_ratio"]
        daily_cov = coverage["daily_covered_by_snapshot_ratio"]
        if (self_cov is not None and self_cov < SNAPSHOT_SELF_COVERAGE_MIN) or (
                daily_cov is not None and daily_cov < DAILY_COVERED_BY_SNAPSHOT_MIN):
            flags["snapshot_covers_little"] = True

    warnings: list[dict[str, str]] = []
    if n_trade == 0:
        warnings.append(_warning("PIT_NO_DAILY"))
    if snap_info["n_snapshot_dates"] == 0:
        warnings.append(_warning("PIT_NO_SNAPSHOTS"))
    else:
        if snap_info["synthetic_only"]:
            warnings.append(_warning(
                "PIT_SYNTHETIC_ONLY",
                f"现有 {snap_info['n_snapshot_dates']} 期成分快照来源均为非真实（sources={snap_info['sources']}），"
                "不是真实历史成分，PIT 覆盖仅演示"))
        elif flags["mixed_sources"]:
            warnings.append(_warning(
                "PIT_MIXED_SOURCES",
                f"成分快照来源含真实与合成混合（sources={snap_info['sources']}），真实历史覆盖不完整"))
        if flags["history_short"]:
            warnings.append(_warning(
                "PIT_HISTORY_SHORT",
                f"成分快照仅 {snap_info['n_snapshot_dates']} 期（<{MIN_HISTORY_SNAPSHOTS}），"
                "历史过短，无法区分历史与当前成分"))
    if snap_info["meta_fallback"]:
        warnings.append(_warning("PIT_META_SOURCE_FALLBACK"))
    if flags["before_first_snapshot"]:
        warnings.append(_warning(
            "PIT_BEFORE_FIRST_SNAPSHOT",
            f"审计区间内 {coverage['days_before_first_snapshot']} 个交易日早于首个成分快照 "
            f"{coverage['first_snapshot_date']}，严格 as-of 无可用成分（无法判断其真实历史成员）"))
    if n_trade > 0 and snap_info["n_snapshot_dates"] > 0 and not flags["before_first_snapshot"] and (
            coverage["asof_coverage_ratio"] is not None and coverage["asof_coverage_ratio"] < 0.5):
        warnings.append(_warning(
            "PIT_ASOF_COVERAGE_LOW",
            f"有 as-of 快照可用的交易日占比仅 {coverage['asof_coverage_ratio']:.1%}（<50%）"))
    if flags["snapshot_covers_little"]:
        warnings.append(_warning(
            "PIT_SNAPSHOT_COVERS_LITTLE",
            f"最新快照（{coverage['latest_snapshot_date']}）成分 {coverage['latest_snapshot_n']} 只与日线股票池 "
            f"{coverage['daily_pool_n']} 只交集仅 {coverage['intersection_n']} 只（快照覆盖 "
            f"{coverage['snapshot_covered_ratio']:.1%} / 日线覆盖 "
            f"{coverage['daily_covered_by_snapshot_ratio']:.1%}），数据对齐存疑"))

    # -------------------- 结论 --------------------
    if not flags["determinable"]:
        conclusion = "数据不足，无法判断 PIT 可用性（" + "；".join(
            str(w["code"]) for w in warnings) + "）"
    elif snap_info["synthetic_only"]:
        conclusion = "PIT 仅 synthetic/非真实演示来源，不能作为真实历史成分结论；需导入真实历史成分快照"
    elif flags["mixed_sources"]:
        conclusion = f"存在真实成分历史但含合成期；真实 as-of 覆盖 {coverage['asof_coverage_ratio']:.1%}，需补齐真实快照"
    else:
        conclusion = (
            f"真实成分历史 {snap_info['n_snapshot_dates']} 期；as-of 覆盖 "
            f"{coverage['days_with_asof_snapshot']}/{coverage['trading_days']} 交易日"
            f"（{coverage['asof_coverage_ratio']:.1%}），早于首个快照 "
            f"{coverage['days_before_first_snapshot']} 日；最新快照与日线交集 "
            f"{coverage['intersection_n']}/{coverage['daily_pool_n']}")

    report: dict[str, Any] = {
        "ok": True,
        "audit": "real_data_coverage",
        "generated_at": pd.Timestamp.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "home": str(root),
        "start": daily_info["window_start"],
        "end": daily_info["window_end"],
        "daily": daily_info,
        "snapshots": {
            "n_snapshot_dates": snap_info["n_snapshot_dates"],
            "first_date": snap_info["first_date"],
            "last_date": snap_info["last_date"],
            "by_index_latest": snap_info["by_index_latest"],
            "sources": snap_info["sources"],
            "source_basis": snap_info["source_basis"],
            "meta_source": snap_info["meta_source"],
            "meta_fallback": snap_info["meta_fallback"],
            "snapshot_dates": snap_info["snapshot_dates"],
            "n_periods": snap_info["n_periods"],
        },
        "coverage": coverage,
        "flags": flags,
        "warnings": warnings,
        "warning_codes": [w["code"] for w in warnings],
        "conclusion": conclusion,
    }
    try:
        return json.loads(json.dumps(report, ensure_ascii=False, default=_json_default))
    except Exception:  # noqa: BLE001 保证可序列化兜底
        return report


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o.date())
    return str(o)


def render_audit_markdown(report: dict[str, Any] | None) -> str:
    """真实数据覆盖审计紧凑 Markdown 片段（来源 / 覆盖 / 股票池差异 / warnings）。"""
    if not isinstance(report, dict) or not report:
        return "## 真实数据覆盖审计\n\n- ⚠ 无审计结果（未执行或数据不可用），无法判断"
    if report.get("ok") is False or report.get("error"):
        msg = report.get("error") or "审计失败"
        codes = report.get("warning_codes") or (["PIT_AUDIT_ERROR"] if report.get("error") else [])
        tag = f"[{'、'.join(str(c) for c in codes)}] " if codes else ""
        return f"## 真实数据覆盖审计\n\n- ⚠ {tag}{msg}"
    L: list[str] = ["## 真实数据覆盖审计", ""]
    d = report.get("daily") or {}
    L.append(f"- 日线：{d.get('n_rows', 0)} 行 / {d.get('n_codes', 0)} 只 / {d.get('n_days', 0)} 交易日"
             f"（{d.get('first_date') or '—'} ~ {d.get('last_date') or '—'}）")
    s = report.get("snapshots") or {}
    src_txt = "、".join(f"{k}={v}" for k, v in (s.get("sources") or {}).items()) or "无"
    L.append(f"- 成分快照：{s.get('n_snapshot_dates', 0)} 期"
             f"（{s.get('first_date') or '—'} ~ {s.get('last_date') or '—'}）；来源：{src_txt}"
             f"（basis={s.get('source_basis', 'none')}，meta_fallback={s.get('meta_fallback', False)}）")
    c = report.get("coverage") or {}
    if c.get("asof_coverage_ratio") is not None:
        L.append(f"- PIT as-of 覆盖：{c.get('days_with_asof_snapshot', 0)}/{c.get('trading_days', 0)} 交易日"
                 f"（{c.get('asof_coverage_ratio', 0.0):.1%}），早于首个快照 {c.get('days_before_first_snapshot', 0)} 日")
    else:
        L.append(f"- PIT as-of 覆盖：无法判断（{c.get('note') or '数据缺失'}）")
    if c.get("latest_snapshot_n"):
        L.append(f"- 最新快照（{c.get('latest_snapshot_date')}）成分 {c.get('latest_snapshot_n', 0)} 只；"
                 f"日线股票池 {c.get('daily_pool_n', 0)} 只；交集 {c.get('intersection_n', 0)}；"
                 f"仅日线 {c.get('only_daily_n', 0)}；仅快照 {c.get('only_snapshot_n', 0)}")
    else:
        L.append("- 最新快照 vs 日线股票池：无法判断（缺少快照或日线）")
    fl = report.get("flags") or {}
    if fl:
        L.append("- flags：" + "，".join(f"{k}={v}" for k, v in fl.items()))
    ws = report.get("warnings") or []
    if ws:
        L.append("- 警告：")
        for w in ws:
            if isinstance(w, dict):
                L.append(f"  - [{w.get('code', 'WARN')}] {w.get('message', '')}")
            else:
                L.append(f"  - {w}")
    else:
        L.append("- 警告：无")
    L.append(f"- 结论：{report.get('conclusion') or '—'}")
    L.append("")
    return "\n".join(L)


__all__ = ["audit_real_data", "render_audit_markdown", "WARNING_DESCRIPTIONS"]