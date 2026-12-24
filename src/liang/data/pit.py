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
from typing import Any

import numpy as np
import pandas as pd

from . import store
from .store import normalize_code

SNAPSHOT_COLUMNS = ["date", "index_code", "code"]
DEFAULT_AUDIT_LOOKBACK = 20


# ---------------------------- 规范化 / 读写 ----------------------------

def normalize_snapshots(df: pd.DataFrame | None) -> pd.DataFrame:
    """规范化为 ``date, index_code, code``：date 归一到 Timestamp、code 补零 6 位、去重排序。

    空表/缺列返回空 schema 表，不抛异常。
    """
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=SNAPSHOT_COLUMNS)
    try:
        out = pd.DataFrame(df).copy()
        if not {"date", "index_code", "code"} <= set(out.columns):
            return pd.DataFrame(columns=SNAPSHOT_COLUMNS)
        out = out.dropna(subset=["date", "code"])
        out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.normalize()
        out = out[out["date"].notna()]
        out["code"] = out["code"].map(normalize_code).astype(str)
        out["index_code"] = out["index_code"].astype(str).str.zfill(6)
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


def snapshot_dates(cfg: dict, index_code: str | None = None) -> list[pd.Timestamp]:
    """返回已有快照日期（升序、去重）。"""
    snap = read_snapshots(cfg)
    if index_code:
        snap = snap[snap["index_code"] == str(index_code).zfill(6)]
    if len(snap) == 0:
        return []
    return [pd.Timestamp(d).normalize() for d in sorted(snap["date"].unique())]


def write_snapshots(cfg: dict, snapshots: pd.DataFrame | None, mode: str = "upsert",
                    source: str | None = None) -> pd.DataFrame:
    """写入历史成分快照。

    * ``mode="upsert"``（默认）：按 ``(date, index_code)`` 粒度替换/追加——同日同指数
      用新记录覆盖，其它历史日期与其它指数原样保留，**不删除已有历史快照**；
    * ``mode="replace"``：整体重建（仅供 ``force`` 离线重建使用）。

    幂等：重复写入同一批快照结果不变。返回写入后的全量快照。
    """
    new = normalize_snapshots(snapshots)
    existing = read_snapshots(cfg)
    if mode == "replace":
        out = new
    else:
        if len(new) == 0:
            return existing
        if len(existing) == 0:
            out = new
        else:
            keys = set(zip(new["date"], new["index_code"]))
            keep_mask = ~existing.apply(lambda r: (r["date"], r["index_code"]) in keys, axis=1)
            old_keep = existing[keep_mask] if len(existing) else existing
            out = pd.concat([old_keep, new], ignore_index=True)
            out = normalize_snapshots(out)
    store.write_aux(cfg, "index_constituents", out)
    if source is not None:
        meta = {
            "source": str(source),
            "updated": pd.Timestamp.now().isoformat(),
            "n_snapshots": int(out["date"].nunique()) if len(out) else 0,
            "first_date": str(out["date"].min().date()) if len(out) else "",
            "last_date": str(out["date"].max().date()) if len(out) else "",
        }
        try:
            store.write_aux(cfg, "index_constituents_meta", pd.DataFrame([meta]))
        except Exception:  # noqa: BLE001 元信息写失败不影响快照事实
            pass
    return out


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