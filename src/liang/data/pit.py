"""PIT（Point-in-Time）历史指数成分快照与幸存者偏差审计。

背景
----
`index_constituents` 是一张「快照日 -> 生效成分」的事实表。历史回测只能使用
``snapshot_date <= 目标日`` 的最近一期快照；如果回退到最新/未来快照，就等于
「用今天的成分股去回测过去」，会剔除后来被调出的股票、只留下活到今天的赢家，
产生幸存者偏差（survivorship bias）。

本模块提供：
  * 快照规范化 / 幂等 upsert / 读取（列统一为 ``date, index_code, code``）；
  * 严格 point-in-time 查询：``query_constituents`` / ``constituents_asof`` /
    ``universe_asof``，目标日早于首个快照时返回空并给出明确原因，不伪造历史成员；
  * 快照变更统计：``snapshot_changes`` / ``snapshot_change_history``（新增/剔除/保留）；
  * 幸存者偏差审计：``survivorship_bias_audit`` + ``render_audit_markdown``，
    比较「最新成分固定回看」与「PIT 历史快照回看」的股票池与收益覆盖差异。

所有函数纯本地、仅涉及虚拟研究，不联网、不接实盘；空数据/异常数据安全返回。
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import store
from .store import normalize_code

SNAPSHOT_COLUMNS = ["date", "index_code", "code"]
SOURCE_TABLE = "index_constituents_sources"
SOURCE_COLUMNS = ["date", "index_code", "source", "updated", "n_codes"]
DEFAULT_AUDIT_LOOKBACK = 20
_SYNTHETIC_MARKERS = ("synthetic", "demo", "simulated", "fake", "offline")


# ---------------------------- 规范化 / 读写 ----------------------------

def _norm_source(source: Any) -> str:
    """来源标记归一：去空白、小写；空值记为 ``unknown``。"""
    s = str(source or "").strip().lower()
    return s or "unknown"


def is_synthetic_source(source: Any) -> bool:
    """是否离线合成/演示来源（synthetic/demo/...）。"""
    s = _norm_source(source)
    return any(m in s for m in _SYNTHETIC_MARKERS)


def is_real_source(source: Any) -> bool:
    """是否真实来源（akshare/manual/real 等非 synthetic、非 unknown 标记）。"""
    s = _norm_source(source)
    if s in ("", "unknown"):
        return False
    return not is_synthetic_source(s)


def _normalize_date_values(values: pd.Series) -> pd.Series:
    """日期归一到日（去时区、去时分秒）；无法解析的记为 NaT。"""
    if len(values) == 0:
        return pd.Series([], index=values.index, dtype="datetime64[ns]")
    try:
        dt = pd.to_datetime(values, errors="coerce", format="mixed")
    except TypeError:  # 旧版 pandas 无 format="mixed"
        try:
            dt = pd.to_datetime(values, errors="coerce")
        except Exception:  # noqa: BLE001
            dt = None
    except Exception:  # noqa: BLE001 混合时区/脏数据走逐元素解析
        dt = None
    if dt is not None and isinstance(dt.dtype, pd.DatetimeTZDtype):
        return dt.dt.tz_localize(None).dt.normalize()
    if dt is None or dt.dtype == object:
        vals: list[Any] = []
        for v in values:
            try:
                t = pd.Timestamp(v)
                if t.tzinfo is not None:
                    t = t.tz_localize(None)
                vals.append(t.normalize())
            except Exception:  # noqa: BLE001
                vals.append(pd.NaT)
        return pd.Series(vals, index=values.index, dtype="datetime64[ns]")
    return dt.dt.normalize()


def normalize_snapshots(df: pd.DataFrame | None) -> pd.DataFrame:
    """规范化为 ``date, index_code, code``：date 归一到日（去时区）、code 补零 6 位、去重排序。

    空表/缺列返回空 schema 表，不抛异常。
    """
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=SNAPSHOT_COLUMNS)
    try:
        out = pd.DataFrame(df).copy()
        out.columns = [str(c).strip() for c in out.columns]
        if not {"date", "index_code", "code"} <= set(out.columns):
            return pd.DataFrame(columns=SNAPSHOT_COLUMNS)
        out = out.dropna(subset=["date", "code"])
        out["date"] = _normalize_date_values(out["date"])
        out = out[out["date"].notna()]
        out["code"] = out["code"].map(normalize_code).astype(str)
        out["index_code"] = out["index_code"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(6)
        out = out[out["code"].str.len() > 0]
        out = out[SNAPSHOT_COLUMNS].drop_duplicates(["date", "index_code", "code"])
        return out.sort_values(["date", "index_code", "code"]).reset_index(drop=True)
    except Exception:  # noqa: BLE001 坏数据安全返回空表
        return pd.DataFrame(columns=SNAPSHOT_COLUMNS)


def read_snapshots(cfg: dict) -> pd.DataFrame:
    """读取本地成分快照（规范化）；缺失或坏文件返回空 schema 表。"""
    try:
        df = store.read_aux(cfg, "index_constituents")
    except Exception:  # noqa: BLE001
        df = None
    return normalize_snapshots(df)


def read_snapshot_sources(cfg: dict) -> pd.DataFrame:
    """读取按 ``(date, index_code)`` 粒度的来源表；缺失/坏文件返回空表。"""
    try:
        df = store.read_aux(cfg, SOURCE_TABLE)
    except Exception:  # noqa: BLE001
        df = None
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=SOURCE_COLUMNS)
    try:
        out = pd.DataFrame(df).copy()
        out.columns = [str(c).strip() for c in out.columns]
        if not {"date", "index_code"} <= set(out.columns):
            return pd.DataFrame(columns=SOURCE_COLUMNS)
        out["date"] = _normalize_date_values(out["date"])
        out = out[out["date"].notna()]
        out["index_code"] = out["index_code"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(6)
        out["source"] = (out["source"] if "source" in out.columns else "unknown")
        out["source"] = out["source"].fillna("unknown").map(_norm_source)
        out["updated"] = (out["updated"] if "updated" in out.columns else "").fillna("").astype(str)
        out["n_codes"] = pd.to_numeric(out["n_codes"] if "n_codes" in out.columns else 0,
                                       errors="coerce").fillna(0).astype(int)
        return (out[SOURCE_COLUMNS]
                .drop_duplicates(["date", "index_code"], keep="last")
                .sort_values(["date", "index_code"]).reset_index(drop=True))
    except Exception:  # noqa: BLE001 坏来源表按缺失处理
        return pd.DataFrame(columns=SOURCE_COLUMNS)


def _legacy_meta(cfg: dict) -> tuple[str, str]:
    """兼容读取旧 ``index_constituents_meta``：返回 (source, updated)。"""
    try:
        meta = store.read_aux(cfg, "index_constituents_meta")
    except Exception:  # noqa: BLE001
        meta = None
    if meta is None or len(meta) == 0:
        return "unknown", ""
    try:
        src = _norm_source(meta["source"].iloc[0]) if "source" in meta.columns else "unknown"
        upd = str(meta["updated"].iloc[0]) if "updated" in meta.columns else ""
        return src, upd
    except Exception:  # noqa: BLE001
        return "unknown", ""


def _source_map(cfg: dict, snapshots: pd.DataFrame | None = None) -> tuple[dict[tuple, dict], bool]:
    """按 ``(date, index_code)`` 汇总来源；缺来源记录的期回退旧 meta。

    返回 (map, meta_fallback_used)。map 值含 source/updated/n_codes/from_meta。
    """
    snap = normalize_snapshots(snapshots) if snapshots is not None else read_snapshots(cfg)
    src_df = read_snapshot_sources(cfg)
    meta_src, meta_upd = _legacy_meta(cfg)
    out: dict[tuple, dict] = {}
    if len(snap):
        counts = snap.groupby(["date", "index_code"]).size().to_dict()
    else:
        counts = {}
    for row in src_df.itertuples(index=False):
        key = (pd.Timestamp(row.date).normalize(), str(row.index_code))
        out[key] = {"source": _norm_source(row.source), "updated": str(row.updated),
                    "n_codes": int(row.n_codes), "from_meta": False}
    fallback_used = False
    for key in counts:
        if key not in out:
            fallback_used = True
            out[key] = {"source": meta_src, "updated": meta_upd,
                        "n_codes": int(counts[key]), "from_meta": True}
        else:
            out[key]["n_codes"] = int(counts[key])
    return out, fallback_used


def snapshot_sources(cfg: dict) -> dict[str, Any]:
    """只读汇总：每期 ``(date, index_code)`` 的来源与 synthetic/real 标记。

    返回可 JSON 序列化字典：``ok / n_periods / n_dates / has_real / has_synthetic /
    synthetic_only / meta_fallback / by_source / periods / warnings``。
    旧数据没有来源表时兼容回退 ``index_constituents_meta`` 并标注 ``meta_fallback``。
    """
    snap = read_snapshots(cfg)
    smap, meta_fallback = _source_map(cfg, snap)
    periods: list[dict[str, Any]] = []
    by_source: dict[str, int] = {}
    for key in sorted(smap.keys()):
        date_ts, idx = key
        info = smap[key]
        src = info["source"]
        by_source[src] = by_source.get(src, 0) + 1
        periods.append({
            "date": str(pd.Timestamp(date_ts).date()),
            "index_code": str(idx),
            "source": src,
            "synthetic": is_synthetic_source(src),
            "real": is_real_source(src),
            "updated": info.get("updated", ""),
            "n_codes": int(info.get("n_codes", 0)),
            "from_meta": bool(info.get("from_meta", False)),
        })
    n_dates = len({p["date"] for p in periods})
    has_real = any(p["real"] for p in periods)
    has_synthetic = any(p["synthetic"] for p in periods)
    warnings_: list[str] = []
    if not periods:
        warnings_.append("没有任何指数成分快照")
    elif not has_real:
        warnings_.append("全部成分快照均为 synthetic/unknown 来源，不是真实历史成分")
    if meta_fallback and periods:
        warnings_.append("部分快照期缺少逐期来源记录，已兼容回退 index_constituents_meta")
    return {
        "ok": bool(periods),
        "n_periods": len(periods),
        "n_dates": n_dates,
        "has_real": bool(has_real),
        "has_synthetic": bool(has_synthetic),
        "synthetic_only": bool(periods) and not has_real,
        "meta_fallback": bool(meta_fallback),
        "by_source": dict(sorted(by_source.items())),
        "periods": periods,
        "warnings": warnings_,
    }


def snapshot_dates(cfg: dict, index_code: str | None = None) -> list[pd.Timestamp]:
    """返回已有快照日期（升序、去重）。"""
    snap = read_snapshots(cfg)
    if index_code:
        snap = snap[snap["index_code"] == str(index_code).zfill(6)]
    if len(snap) == 0:
        return []
    return [pd.Timestamp(d).normalize() for d in sorted(snap["date"].unique())]


def _write_sources(cfg: dict, snap: pd.DataFrame, smap: dict[tuple, dict],
                   written_keys: set[tuple], incoming_source: str, now_iso: str) -> pd.DataFrame:
    """按 out 快照重建来源表：新写入期用 incoming_source，保留期沿用原来源。"""
    counts = snap.groupby(["date", "index_code"]).size().to_dict() if len(snap) else {}
    rows: list[dict[str, Any]] = []
    for (date_ts, idx), n in counts.items():
        key = (pd.Timestamp(date_ts).normalize(), str(idx))
        if key in written_keys:
            src, upd = incoming_source, now_iso
        else:
            info = smap.get(key) or {}
            src = _norm_source(info.get("source", "unknown"))
            upd = str(info.get("updated", "")) or now_iso
        rows.append({"date": key[0], "index_code": key[1], "source": src,
                     "updated": upd, "n_codes": int(n)})
    out = pd.DataFrame(rows, columns=SOURCE_COLUMNS)
    if len(out):
        out = out.sort_values(["date", "index_code"]).reset_index(drop=True)
    store.write_aux(cfg, SOURCE_TABLE, out)
    return out


def _write_legacy_meta(cfg: dict, snap: pd.DataFrame, src_df: pd.DataFrame,
                       fallback_source: str) -> None:
    """兼容旧元信息表：单一来源写该来源，混合来源写 mixed。"""
    srcs = sorted(set(src_df["source"].astype(str))) if len(src_df) else []
    src = srcs[0] if len(srcs) == 1 else ("mixed" if len(srcs) > 1 else _norm_source(fallback_source))
    meta = {
        "source": src,
        "updated": pd.Timestamp.now().isoformat(),
        "n_snapshots": int(snap["date"].nunique()) if len(snap) else 0,
        "first_date": str(snap["date"].min().date()) if len(snap) else "",
        "last_date": str(snap["date"].max().date()) if len(snap) else "",
    }
    try:
        store.write_aux(cfg, "index_constituents_meta", pd.DataFrame([meta]))
    except Exception:  # noqa: BLE001 元信息写失败不影响快照事实
        pass


def write_snapshots(cfg: dict, snapshots: pd.DataFrame | None, mode: str = "upsert",
                    source: str | None = None, force: bool = False) -> pd.DataFrame:
    """写入历史成分快照，并按 ``(date, index_code)`` 记录来源。

    * ``mode="upsert"``（默认）：按 ``(date, index_code)`` 粒度替换/追加——同日同指数
      用新记录覆盖，其它历史日期与其它指数原样保留，**不删除已有历史快照**；
    * ``mode="replace"``：整体重建（仅供 ``force`` 离线重建或显式真实来源导入使用）。

    来源保护：
      * ``synthetic``（以及无来源 unknown）写入**不得覆盖**同一 ``(date, index_code)``
        已记录为真实来源（``akshare``/``manual``/``real`` 等非 synthetic）的快照；
        upsert 时跳过冲突期并保留真实快照，replace 时保留真实期、只重建合成期；
      * 真实快照只能被显式真实来源写入（或 ``force=True``）替换。

    幂等：重复写入同一批快照结果不变。返回写入后的全量快照。
    """
    new = normalize_snapshots(snapshots)
    incoming_source = _norm_source(source)
    incoming_real = is_real_source(incoming_source)
    can_overwrite_real = incoming_real or bool(force)
    existing = read_snapshots(cfg)
    smap, _ = _source_map(cfg, existing)
    real_keys = {k for k, v in smap.items() if is_real_source(v.get("source"))}
    new_keys = set(zip(new["date"], new["index_code"])) if len(new) else set()
    now_iso = pd.Timestamp.now().isoformat()

    if mode == "replace":
        if not can_overwrite_real and real_keys:
            preserve = existing[[(d, i) in real_keys
                                 for d, i in zip(existing["date"], existing["index_code"])]] if len(existing) else existing
            keep_new = new[[(d, i) not in real_keys
                            for d, i in zip(new["date"], new["index_code"])]] if len(new) else new
            parts = [x for x in (preserve, keep_new) if x is not None and len(x) > 0]
            out = normalize_snapshots(pd.concat(parts, ignore_index=True)) if parts else pd.DataFrame(columns=SNAPSHOT_COLUMNS)
            written_keys = new_keys - real_keys
        else:
            out = new
            written_keys = set(new_keys)
    else:
        if len(new) == 0:
            return existing
        block_keys = set() if can_overwrite_real else set(real_keys)
        keep_new = new[[(d, i) not in block_keys
                        for d, i in zip(new["date"], new["index_code"])]] if block_keys else new
        written_keys = new_keys - block_keys
        if len(existing) == 0:
            out = normalize_snapshots(keep_new)
        else:
            if len(written_keys):
                old_keep = existing[[(d, i) not in written_keys
                                     for d, i in zip(existing["date"], existing["index_code"])]]
            else:
                old_keep = existing
            parts = [x for x in (old_keep, keep_new) if x is not None and len(x) > 0]
            out = normalize_snapshots(pd.concat(parts, ignore_index=True)) if parts else existing

    store.write_aux(cfg, "index_constituents", out)
    out_keys = set(zip(out["date"], out["index_code"])) if len(out) else set()
    src_df = _write_sources(cfg, out, smap, written_keys & out_keys, incoming_source, now_iso)
    if source is not None or len(out):
        _write_legacy_meta(cfg, out, src_df, incoming_source)
    return out


def _load_import_frame(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            return pd.read_csv(path, dtype=str)
        if suffix in (".parquet", ".pq"):
            return pd.read_parquet(path)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"读取导入文件失败：{path}（{type(e).__name__}: {e}）") from e
    raise ValueError(f"不支持的文件格式：{suffix or '无扩展名'}（仅支持 .csv / .parquet）")


def import_snapshots(cfg: dict, path: str | Path, source: str = "manual") -> dict[str, Any]:
    """从本地 CSV/Parquet 导入真实历史成分快照（纯本地、不联网）。

    文件必须含 ``date,index_code,code`` 三列；规范化 code 补零 / date 去时区归一日；
    按 ``(date, index_code)`` upsert 幂等，保留其它历史日期与指数，并记录来源。
    空文件 / 缺列 / 无有效行 / 文件不存在均抛明确 ``ValueError``。
    返回可 JSON 序列化的导入摘要。
    """
    src = _norm_source(source)
    if src in ("", "unknown"):
        raise ValueError("source 不能为空（默认 manual）")
    if path is None or not str(path).strip():
        raise ValueError("缺少导入文件路径")
    p = Path(str(path)).expanduser()
    if not p.exists() or not p.is_file():
        raise ValueError(f"导入文件不存在：{p}")
    raw = _load_import_frame(p)
    if raw is None or len(raw) == 0:
        raise ValueError(f"导入文件为空：{p}")
    raw = pd.DataFrame(raw).copy()
    raw.columns = [str(c).strip() for c in raw.columns]
    required = ["date", "index_code", "code"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(
            f"导入文件缺少必需列：{', '.join(missing)}（需含 date,index_code,code；实际列：{list(raw.columns)}）")
    n_raw = int(len(raw))
    norm = normalize_snapshots(raw[required])
    if len(norm) == 0:
        raise ValueError("导入文件没有有效行（date/index_code/code 为空或无法解析）")

    # 写入前记录真实来源冲突（仅用于摘要说明，不影响真实/合成保护语义）
    existing_src, _ = _source_map(cfg)
    real_keys = {k for k, v in existing_src.items() if is_real_source(v.get("source"))}
    imp_keys = set(zip(norm["date"], norm["index_code"]))
    blocked_real = len(imp_keys & real_keys) if not is_real_source(src) else 0

    out = write_snapshots(cfg, norm, mode="upsert", source=src)
    dates = [str(pd.Timestamp(d).date()) for d in sorted(norm["date"].unique())]
    index_codes = sorted(norm["index_code"].astype(str).unique().tolist())
    periods = []
    for (d, idx), part in norm.groupby(["date", "index_code"], sort=True):
        periods.append({"date": str(pd.Timestamp(d).date()), "index_code": str(idx),
                        "n_codes": int(len(part))})
    by_date = {d: int((norm["date"] == pd.Timestamp(d)).sum()) for d in dates}
    return {
        "path": str(p),
        "source": src,
        "real": bool(is_real_source(src)),
        "n_raw_rows": n_raw,
        "n_rows": int(len(norm)),
        "n_dropped_rows": max(0, n_raw - int(len(norm))),
        "n_dates": len(dates),
        "dates": dates,
        "n_index_codes": len(index_codes),
        "index_codes": index_codes,
        "n_periods": len(periods),
        "periods": periods,
        "by_date": by_date,
        "n_blocked_real_periods": int(blocked_real),
        "n_total_rows": int(len(out)),
        "n_total_dates": int(out["date"].nunique()) if len(out) else 0,
        "n_total_periods": int(out.groupby(["date", "index_code"]).ngroups) if len(out) else 0,
        "updated": pd.Timestamp.now().isoformat(),
    }


# ---------------------------- 严格 PIT 查询 ----------------------------

def query_constituents(cfg: dict, date: str | pd.Timestamp, index_code: str | None = None,
                       snapshots: pd.DataFrame | None = None,
                       strict: bool = True) -> dict[str, Any]:
    """严格 as-of 查询：只使用 ``snapshot_date <= 目标日`` 的最近一期快照。

    返回可 JSON 序列化的明细字典：
      ``date / index_code / codes / snapshot_date / snapshot_dates / status / warning / strict``

    status:
      * ``ok``：查到快照；
      * ``no_snapshots``：本地没有任何快照；
      * ``before_first_snapshot``：目标日早于首个快照（严格模式下返回空并告警，
        不伪造历史成员）；
      * ``non_strict_latest_fallback``：仅 ``strict=False`` 兼容模式才会出现
        （回退到最新快照，明确标注含未来信息，不可用于回测）。
    """
    snap = normalize_snapshots(snapshots) if snapshots is not None else read_snapshots(cfg)
    target = pd.Timestamp(date).normalize()
    idx = str(index_code).zfill(6) if index_code else None
    res: dict[str, Any] = {
        "date": str(target.date()), "index_code": idx, "codes": [],
        "snapshot_date": None, "snapshot_dates": [], "status": "ok",
        "warning": None, "strict": bool(strict),
    }
    if len(snap) == 0:
        res["status"] = "no_snapshots"
        res["warning"] = "没有任何指数成分快照，无法执行 PIT 查询"
        return res

    sub = snap if idx is None else snap[snap["index_code"] == idx]
    if len(sub) == 0:
        res["status"] = "no_snapshots"
        res["warning"] = f"没有指数 {idx} 的成分快照，无法执行 PIT 查询"
        return res

    avail = sub[sub["date"] <= target]
    if len(avail) == 0:
        first = sub["date"].min()
        res["status"] = "before_first_snapshot"
        res["warning"] = (
            f"目标日 {target.date()} 早于首个成分快照 {first.date()}："
            "严格 as-of 返回空股票池，不回填历史成员，也不使用未来快照")
        if strict:
            return res
        # 仅非严格兼容模式：回退到最新快照（显式标注含未来信息）
        latest = sub["date"].max()
        cur = sub[sub["date"] == latest]
        res["codes"] = sorted(cur["code"].unique().tolist())
        res["snapshot_date"] = str(latest.date())
        res["snapshot_dates"] = [str(latest.date())]
        res["status"] = "non_strict_latest_fallback"
        res["warning"] = (
            f"目标日 {target.date()} 早于首个成分快照 {first.date()}，"
            f"非严格模式回退到最新快照 {latest.date()}（含未来信息，不可用于回测）")
        return res

    if idx is not None:
        used = avail["date"].max()
        cur = avail[avail["date"] == used]
        res["codes"] = sorted(cur["code"].unique().tolist())
        res["snapshot_date"] = str(used.date())
        res["snapshot_dates"] = [str(used.date())]
        return res

    # 未指定 index_code：对每个指数各自取 <= 目标日的最近快照后并集
    used_dates: list[pd.Timestamp] = []
    codes: set[str] = set()
    for _, part in avail.groupby("index_code"):
        used = part["date"].max()
        used_dates.append(pd.Timestamp(used).normalize())
        codes.update(part[part["date"] == used]["code"].unique().tolist())
    res["codes"] = sorted(codes)
    res["snapshot_date"] = str(max(used_dates).date())
    res["snapshot_dates"] = sorted({str(pd.Timestamp(d).date()) for d in used_dates})
    return res


def constituents_asof(cfg: dict, date: str | pd.Timestamp, index_code: str | None = None,
                      strict: bool = True, snapshots: pd.DataFrame | None = None,
                      warn: bool = True) -> list[str]:
    """严格 point-in-time 成分列表：仅用 ``snapshot_date <= 目标日`` 的最近快照。

    目标日早于首个快照时返回空列表，并通过 ``warnings.warn`` 显式告警（不伪造历史）。
    默认 ``strict=True``；``strict=False`` 仅供历史兼容，会回退到最新快照并告警。
    """
    res = query_constituents(cfg, date, index_code=index_code, snapshots=snapshots,
                             strict=strict)
    if warn and res.get("warning"):
        warnings.warn(str(res["warning"]), UserWarning, stacklevel=2)
    return list(res["codes"])


def universe_asof(cfg: dict, date: str | pd.Timestamp, index_code: str | None = None,
                  strict: bool = True, snapshots: pd.DataFrame | None = None,
                  warn: bool = True) -> pd.DataFrame:
    """按 PIT 语义返回目标日的成分股票池明细（表：``snapshot_date, index_code, code``）。

    无可用快照时返回空 schema 表并告警；不返回未来快照。
    """
    cols = ["snapshot_date", "index_code", "code"]
    snap = normalize_snapshots(snapshots) if snapshots is not None else read_snapshots(cfg)
    res = query_constituents(cfg, date, index_code=index_code, snapshots=snap, strict=strict)
    if warn and res.get("warning"):
        warnings.warn(str(res["warning"]), UserWarning, stacklevel=2)
    if not res["codes"]:
        return pd.DataFrame(columns=cols)
    target = pd.Timestamp(date).normalize()
    idx = str(index_code).zfill(6) if index_code else None
    sub = snap if idx is None else snap[snap["index_code"] == idx]
    sub = sub[sub["date"] <= target]
    rows: list[pd.DataFrame] = []
    for code_idx, part in sub.groupby("index_code"):
        used = part["date"].max()
        cur = part[part["date"] == used]
        n_cur = len(cur)
        rows.append(pd.DataFrame({
            "snapshot_date": [used] * n_cur,
            "index_code": cur["index_code"].to_numpy(),
            "code": cur["code"].to_numpy(),
        }))
    if not rows:
        return pd.DataFrame(columns=cols)
    out = pd.concat(rows, ignore_index=True).drop_duplicates(["snapshot_date", "index_code", "code"])
    out["snapshot_date"] = pd.to_datetime(out["snapshot_date"]).dt.normalize()
    # 与 query_constituents 的 codes 对齐（多指数并集）
    out = out[out["code"].isin(set(res["codes"]))]
    return out[cols].sort_values(["index_code", "code"]).reset_index(drop=True)


# ---------------------------- 快照变更统计 ----------------------------

def _diff_sets(prev_codes: list[str], curr_codes: list[str]) -> dict[str, Any]:
    p, c = set(prev_codes), set(curr_codes)
    added = sorted(c - p)
    removed = sorted(p - c)
    kept = sorted(p & c)
    denom = max(1, len(p))
    return {
        "added": added, "removed": removed, "kept": kept,
        "added_n": len(added), "removed_n": len(removed), "kept_n": len(kept),
        "total_from": len(p), "total_to": len(c),
        "turnover": round((len(added) + len(removed)) / denom, 6),
    }


def snapshot_changes(cfg: dict, date_from: str | pd.Timestamp, date_to: str | pd.Timestamp,
                     index_code: str | None = None,
                     snapshots: pd.DataFrame | None = None) -> dict[str, Any]:
    """两次快照之间的成分变更：新增 / 剔除 / 保留名单及换手率。"""
    prev = query_constituents(cfg, date_from, index_code=index_code, snapshots=snapshots)
    curr = query_constituents(cfg, date_to, index_code=index_code, snapshots=snapshots)
    if not prev["codes"] or not curr["codes"]:
        reason = prev.get("warning") or curr.get("warning") or "缺少可用快照"
        return {
            "date_from": prev["date"], "date_to": curr["date"], "index_code": prev["index_code"],
            "snapshot_from": prev["snapshot_date"], "snapshot_to": curr["snapshot_date"],
            "added": [], "removed": [], "kept": [], "added_n": 0, "removed_n": 0, "kept_n": 0,
            "total_from": len(prev["codes"]), "total_to": len(curr["codes"]),
            "turnover": 0.0, "status": "insufficient_snapshots", "warning": reason,
        }
    out = {
        "date_from": prev["date"], "date_to": curr["date"], "index_code": prev["index_code"],
        "snapshot_from": prev["snapshot_date"], "snapshot_to": curr["snapshot_date"],
        "status": "ok", "warning": None,
    }
    out.update(_diff_sets(prev["codes"], curr["codes"]))
    return out


def snapshot_change_history(cfg: dict, index_code: str | None = None,
                            snapshots: pd.DataFrame | None = None) -> list[dict[str, Any]]:
    """按已有快照日期顺序，逐期输出成分变更统计。"""
    snap = normalize_snapshots(snapshots) if snapshots is not None else read_snapshots(cfg)
    if index_code:
        snap = snap[snap["index_code"] == str(index_code).zfill(6)]
    dates = sorted(pd.Timestamp(d).normalize() for d in snap["date"].unique()) if len(snap) else []
    if len(dates) < 2:
        return []
    return [snapshot_changes(cfg, dates[i - 1], dates[i], index_code=index_code, snapshots=snap)
            for i in range(1, len(dates))]


# ---------------------------- 幸存者偏差审计 ----------------------------

def _json_num(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(v):
        return None
    return round(v, 6)


def _forward_returns(close: pd.DataFrame, date: pd.Timestamp,
                     codes: list[str], lookback: int) -> tuple[float | None, int]:
    """等权前瞻收益（审计用途，允许使用未来行情）：返回 (mean_return, n_with_data)。"""
    if len(close) == 0 or not codes:
        return None, 0
    idx = int(np.searchsorted(close.index.values, np.datetime64(date), side="left"))
    if idx >= len(close) or pd.Timestamp(close.index[idx]).normalize() != date:
        idx = int(np.searchsorted(close.index.values, np.datetime64(date), side="right")) - 1
    if idx < 0 or idx + lookback >= len(close):
        return None, 0
    present = [c for c in codes if c in close.columns]
    if not present:
        return None, 0
    r0 = close.iloc[idx][present].to_numpy(dtype=float)
    r1 = close.iloc[idx + lookback][present].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = r1 / r0 - 1.0
    ret = ret[np.isfinite(ret)]
    if len(ret) == 0:
        return None, 0
    return float(np.mean(ret)), int(len(ret))


def survivorship_bias_audit(cfg: dict, start: str | None = None, end: str | None = None,
                            index_code: str | None = None,
                            lookback: int = DEFAULT_AUDIT_LOOKBACK,
                            snapshots: pd.DataFrame | None = None) -> dict[str, Any]:
    """幸存者偏差审计：对比「最新成分固定回看」与「PIT 历史快照回看」。

    对每个快照日计算两套股票池（PIT as-of vs 最新快照固定池）的：
      * 名单差异（only_pit 历史存在但已调出 / only_fixed 今日在池但当时不在池）；
      * Jaccard 重合率；
      * 前瞻 ``lookback`` 个交易日的等权收益与覆盖只数。

    单快照/无快照/无日线时返回 ``ok=False`` 与明确 warning，不伪造审计结论。
    返回结果全部可 JSON 序列化。
    """
    snap = normalize_snapshots(snapshots) if snapshots is not None else read_snapshots(cfg)
    idx = str(index_code).zfill(6) if index_code else None
    sub = snap if idx is None else snap[snap["index_code"] == idx]
    all_dates = sorted(pd.Timestamp(d).normalize() for d in sub["date"].unique()) if len(sub) else []
    base: dict[str, Any] = {
        "ok": False, "status": "ok", "index_code": idx, "lookback": int(lookback),
        "start": None, "end": None, "snapshots": [str(d.date()) for d in all_dates],
        "warnings": [], "periods": [], "summary": {}, "conclusion": "",
    }
    if len(sub) == 0:
        base["status"] = "no_snapshots"
        base["warnings"] = ["没有任何指数成分快照，无法做幸存者偏差审计"]
        base["conclusion"] = "无快照，不做结论。"
        return base
    if len(all_dates) < 2:
        base["status"] = "single_snapshot"
        base["warnings"] = ["仅有单一成分快照（无法区分历史与今日成分），不输出幸存者偏差结论"]
        base["conclusion"] = "单快照，无法审计；需至少两期不同日期的历史快照。"
        return base

    daily = store.read_daily(cfg, end=end) if end else store.read_daily(cfg)
    if len(daily) == 0:
        base["status"] = "no_daily"
        base["warnings"] = ["本地没有日线数据，无法评估股票池收益覆盖差异"]
        base["conclusion"] = "无行情，不做结论。"
        return base

    close = daily.pivot_table(index="date", columns="code", values="close").sort_index()
    close.index = pd.to_datetime(close.index).normalize()

    # 最新快照（固定回看池）：每个指数取最新日期，未指定指数则并集
    latest_results = query_constituents(cfg, all_dates[-1], index_code=idx, snapshots=sub)
    fixed = set(latest_results["codes"])
    latest_date = latest_results.get("snapshot_date")

    # 审计区间
    start_ts = pd.Timestamp(start).normalize() if start else all_dates[0]
    end_ts = pd.Timestamp(end).normalize() if end else all_dates[-1]
    sample_dates = [d for d in all_dates if start_ts <= d <= end_ts]
    base["start"] = str(sample_dates[0].date()) if sample_dates else str(start_ts.date())
    base["end"] = str(sample_dates[-1].date()) if sample_dates else str(end_ts.date())
    if len(sample_dates) == 0:
        base["status"] = "no_sample_dates"
        base["warnings"] = ["审计区间内没有快照日期"]
        base["conclusion"] = "区间内无快照，不做结论。"
        return base

    periods: list[dict[str, Any]] = []
    for d in sample_dates:
        q = query_constituents(cfg, d, index_code=idx, snapshots=sub)
        pit_codes = list(q["codes"])
        if not pit_codes:
            base["warnings"].append(f"{d.date()} 无可用 PIT 快照，已跳过")
            continue
        diff = _diff_sets(pit_codes, list(fixed))
        pit_ret, pit_n = _forward_returns(close, d, pit_codes, int(lookback))
        fix_ret, fix_n = _forward_returns(close, d, list(fixed), int(lookback))
        overlap = len(set(pit_codes) & fixed)
        union = len(set(pit_codes) | fixed)
        periods.append({
            "date": str(d.date()),
            "snapshot_date": q.get("snapshot_date"),
            "pit_n": len(pit_codes), "latest_n": len(fixed),
            "overlap_n": overlap, "overlap_ratio": round(overlap / max(1, union), 6),
            "only_pit_n": len(diff["removed"]), "only_fixed_n": len(diff["added"]),
            "only_pit": diff["removed"], "only_fixed": diff["added"],
            "pit_forward_return": _json_num(pit_ret), "fixed_forward_return": _json_num(fix_ret),
            "return_diff": (_json_num(pit_ret - fix_ret)
                            if pit_ret is not None and fix_ret is not None else None),
            "pit_covered_n": pit_n, "fixed_covered_n": fix_n,
            "pit_coverage": round(pit_n / max(1, len(pit_codes)), 6),
            "fixed_coverage": round(fix_n / max(1, len(fixed)), 6),
        })

    if not periods:
        base["status"] = "no_valid_periods"
        base["warnings"].append("没有任何有效审计期")
        base["conclusion"] = "无有效审计期，不做结论。"
        return base

    diffs = [p["return_diff"] for p in periods if p["return_diff"] is not None]
    pit_rets = [p["pit_forward_return"] for p in periods if p["pit_forward_return"] is not None]
    fix_rets = [p["fixed_forward_return"] for p in periods if p["fixed_forward_return"] is not None]
    changed_periods = [p for p in periods if p["only_pit_n"] > 0 or p["only_fixed_n"] > 0]
    mean_diff = float(np.mean(diffs)) if diffs else None
    detected = bool(changed_periods) and (mean_diff is None or abs(mean_diff) > 1e-9)
    base["ok"] = True
    base["periods"] = periods
    base["summary"] = {
        "latest_snapshot_date": latest_date,
        "latest_pool_n": len(fixed),
        "n_periods": len(periods),
        "n_changed_periods": len(changed_periods),
        "avg_overlap_ratio": _json_num(np.mean([p["overlap_ratio"] for p in periods])),
        "max_only_pit_n": int(max(p["only_pit_n"] for p in periods)),
        "max_only_fixed_n": int(max(p["only_fixed_n"] for p in periods)),
        "mean_pit_forward_return": _json_num(np.mean(pit_rets)) if pit_rets else None,
        "mean_fixed_forward_return": _json_num(np.mean(fix_rets)) if fix_rets else None,
        "mean_return_diff": _json_num(mean_diff),
        "survivorship_detected": bool(detected),
    }
    if detected:
        base["conclusion"] = (
            f"检测到幸存者偏差风险：{len(changed_periods)}/{len(periods)} 个快照日的 PIT 池与最新固定池"
            f"存在名单差异（最大历史独有 {max(p['only_pit_n'] for p in periods)} 只、"
            f"今日独有 {max(p['only_fixed_n'] for p in periods)} 只），"
            f"平均前瞻收益差 {_json_num(mean_diff)}（PIT - 固定池）。回测应使用 PIT 池。")
    else:
        base["status"] = "no_detectable_difference"
        base["conclusion"] = "样本期内各期 PIT 池与最新固定池名单一致或收益不可比，未检出可量化差异。"
    return base


def render_audit_markdown(report: dict[str, Any]) -> str:
    """把 ``survivorship_bias_audit`` 的结构化结果渲染成 Markdown 摘要。"""
    lines = ["# 幸存者偏差审计摘要", ""]
    lines.append(f"- 状态：`{report.get('status')}` / ok={report.get('ok')}")
    lines.append(f"- 区间：{report.get('start')} ~ {report.get('end')}（lookback={report.get('lookback')} 交易日）")
    lines.append(f"- 快照期数：{len(report.get('snapshots') or [])}")
    warnings_ = report.get("warnings") or []
    if warnings_:
        lines.append("")
        lines.append("## 警告")
        for w in warnings_:
            lines.append(f"- {w}")
    periods = report.get("periods") or []
    if periods:
        lines.append("")
        lines.append("## 各期股票池与收益对比")
        lines.append("")
        lines.append("| 快照日 | PIT只数 | 最新池只数 | 重合率 | 仅PIT | 仅最新 | PIT前瞻收益 | 固定池前瞻收益 | 差(PIT-固定) |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for p in periods:
            lines.append(
                f"| {p['date']} | {p['pit_n']} | {p['latest_n']} | {p['overlap_ratio']} | "
                f"{p['only_pit_n']} | {p['only_fixed_n']} | {p['pit_forward_return']} | "
                f"{p['fixed_forward_return']} | {p['return_diff']} |")
    summary = report.get("summary") or {}
    if summary:
        lines.append("")
        lines.append("## 汇总")
        for k, v in summary.items():
            lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("## 结论")
    lines.append(str(report.get("conclusion") or "（无）"))
    lines.append("")
    return "\n".join(lines)


# 兼容别名
audit_survivorship_bias = survivorship_bias_audit