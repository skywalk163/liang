#!/usr/bin/env python
"""研究到上线端到端演练 / 真实数据启动脚本（T-1287）。

把「数据与 PIT 体检 → 周度研究挖掘 → 月度评审晋级（含 T-1286 paper→online 自动晋级）→
收盘闭环只读核验（online / target_weights / scoring 路由）→ 证据报告」串成可复现入口。

用法：
    python scripts/research_bootstrap.py --dry-run            # 默认：只读快照 + 计划，不写任何生产状态
    python scripts/research_bootstrap.py --dry-run --write-report
    python scripts/research_bootstrap.py --execute            # 真实执行（默认要求真实数据；synthetic 拒绝 REAL_DATA_REQUIRED）
    python scripts/research_bootstrap.py --execute --allow-synthetic   # 仅演示/测试

红线：不联网、不接实盘/券商；未显式 `--execute` 不写 queue/registry/实验日志/台账；
不伪造候选/晋级/收益；真实数据缺失时明确拒绝（REAL_DATA_REQUIRED）而非静默回退。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

REAL_DATA_CODE = "REAL_DATA_REQUIRED"
STAGE_NAMES = ["data_pit_check", "research_weekly", "monthly_review", "close_loop_check", "report_output"]
STAGE_TITLES = {
    "data_pit_check": "数据与 PIT 体检",
    "research_weekly": "周度研究挖掘",
    "monthly_review": "月度评审与 paper→online 晋级",
    "close_loop_check": "收盘闭环绕回核验（只读）",
    "report_output": "证据报告输出",
}


# ---------------------------- 通用工具 ----------------------------
def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _jsonable(v: Any) -> Any:
    """递归转成可 JSON 序列化对象（numpy / pandas / Path / NaN）。"""
    if v is None or isinstance(v, (str, bool, int)):
        return v
    if isinstance(v, float):
        try:
            if v != v or v in (float("inf"), float("-inf")):
                return None
        except Exception:  # noqa: BLE001
            pass
        return v
    try:
        import numpy as np
        if isinstance(v, np.bool_):
            return bool(v)
        if isinstance(v, np.integer):
            return int(v)
        if isinstance(v, np.floating):
            f = float(v)
            return f if f == f else None
    except Exception:  # noqa: BLE001
        pass
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [_jsonable(x) for x in v]
    try:
        import pandas as pd
        if isinstance(v, pd.Timestamp):
            return v.isoformat()
        if v is pd.NaT:
            return None
        if isinstance(v, pd.Series):
            return _jsonable(v.to_dict())
        if isinstance(v, pd.DataFrame):
            return _jsonable(v.to_dict("records"))
    except Exception:  # noqa: BLE001
        pass
    return str(v)


def _df_records(obj: Any) -> list[dict]:
    try:
        import pandas as pd
        if isinstance(obj, pd.DataFrame):
            return _jsonable(obj.to_dict("records")) if len(obj) else []
    except Exception:  # noqa: BLE001
        pass
    if isinstance(obj, list):
        return _jsonable([x for x in obj if isinstance(x, dict)])
    return []


def _warn(code: str, message: str, level: str = "warn") -> dict:
    return {"code": str(code), "level": str(level), "message": str(message)}


def _stage(name: str, ok: bool, status: str, t0: float, summary: str, details: dict | None = None) -> dict:
    return {"stage": name, "title": STAGE_TITLES.get(name, name), "ok": bool(ok), "status": str(status),
            "elapsed_sec": round(max(0.0, time.time() - t0), 3), "summary": str(summary),
            "details": _jsonable(details or {})}


def _cfg_for(home: Path) -> dict:
    try:
        from liang.config import load_config
        return load_config(root=home)
    except Exception:  # noqa: BLE001
        return {"_root": str(home)}


def _load_pipeline(home: Path):
    p = Path(home) / "research" / "pipeline.py"
    if not p.exists():
        p = ROOT / "research" / "pipeline.py"
    spec = importlib.util.spec_from_file_location("liang_research_pipeline_bootstrap", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _read_daily_safe(cfg: dict):
    try:
        from liang.data import store
        d = store.read_daily(cfg)
        if d is not None and len(d):
            d = d.copy()
            d["date"] = __import__("pandas").to_datetime(d["date"]).dt.normalize()
            return d
    except Exception:  # noqa: BLE001
        pass
    return None


# ---------------------------- 阶段 a：数据与 PIT 体检 ----------------------------
def _data_pit_check(cfg: dict) -> dict:
    """读取日线与成分快照来源；优先复用 real_audit，缺失时自带轻量检查。"""
    from liang.data import store
    out: dict = {"audit_available": False, "has_daily": False, "n_stocks": 0, "n_days": 0,
                 "first_date": None, "last_date": None, "has_snapshots": False, "n_snapshot_dates": 0,
                 "sources": {}, "synthetic_only": False, "has_real_history": False, "warnings": []}
    try:
        audit = None
        try:
            from liang.data import real_audit as RDA
            audit = RDA.audit_real_data(cfg)
            out["audit_available"] = True
        except Exception as e:  # noqa: BLE001
            out["warnings"].append(_warn("REAL_AUDIT_UNAVAILABLE", f"real_audit 不可用，使用轻量检查：{e}", "info"))
        if isinstance(audit, dict) and audit.get("ok", True) is not False and "daily" in audit:
            d = audit.get("daily") or {}
            s = audit.get("snapshots") or {}
            fl = audit.get("flags") or {}
            out.update({
                "has_daily": bool(fl.get("has_daily", d.get("n_rows", 0) > 0)),
                "n_stocks": int(d.get("n_codes", 0) or 0), "n_days": int(d.get("n_days", 0) or 0),
                "first_date": d.get("first_date"), "last_date": d.get("last_date"),
                "has_snapshots": bool(fl.get("has_snapshots", s.get("n_snapshot_dates", 0) > 0)),
                "n_snapshot_dates": int(s.get("n_snapshot_dates", 0) or 0),
                "sources": dict(s.get("sources") or {}),
                "synthetic_only": bool(fl.get("synthetic_only", False)),
                "has_real_history": bool(fl.get("has_real_history", False)),
                "history_short": bool(fl.get("history_short", False)),
                "warning_codes": list(audit.get("warning_codes") or []),
            })
            for w in (audit.get("warnings") or []):
                if isinstance(w, dict):
                    out["warnings"].append(_warn(w.get("code", "AUDIT_WARNING"), w.get("message", ""), w.get("level", "warn")))
            return out
        # 轻量检查（real_audit 不可用/异常时）
        try:
            dd = store.read_daily(cfg, columns=["date", "code"])
        except Exception:  # noqa: BLE001
            dd = None
        if dd is not None and len(dd):
            dates = dd["date"].astype(str).str[:10]
            out.update({"has_daily": True, "n_stocks": int(dd["code"].astype(str).nunique()),
                        "n_days": int(dates.nunique()), "first_date": str(dates.min()), "last_date": str(dates.max())})
        src_map: dict[str, int] = {}
        ref = Path(cfg.get("_root", ".")) / "data" / "ref"
        snap_p = ref / "index_constituents.parquet"
        if snap_p.exists() and snap_p.stat().st_size > 0:
            try:
                snap = store.read_aux(cfg, "index_constituents") if hasattr(store, "read_aux") else None
            except Exception:  # noqa: BLE001
                snap = None
            if snap is None:
                try:
                    import pandas as pd
                    snap = pd.read_parquet(snap_p)
                except Exception:  # noqa: BLE001
                    snap = None
            if snap is not None and len(snap) and "date" in snap.columns:
                out["n_snapshot_dates"] = int(__import__("pandas").to_datetime(snap["date"]).dt.normalize().nunique())
                out["has_snapshots"] = out["n_snapshot_dates"] > 0
        for name, col in (("index_constituents_sources.parquet", "source"), ("index_constituents_meta.parquet", "source")):
            p = ref / name
            if p.exists() and p.stat().st_size > 0:
                try:
                    import pandas as pd
                    frame = pd.read_parquet(p)
                    if col in frame.columns and len(frame):
                        if name.endswith("meta.parquet") and "n_snapshot_dates" in out and out["n_snapshot_dates"]:
                            src_map[str(frame[col].iloc[0]).strip().lower() or "unknown"] = int(out["n_snapshot_dates"])
                        else:
                            for v, cnt in frame[col].astype(str).str.strip().str.lower().replace("", "unknown").value_counts().items():
                                src_map[str(v)] = int(cnt)
                except Exception:  # noqa: BLE001
                    pass
        out["sources"] = src_map
        syn = ("synthetic", "demo", "simulated", "fake", "offline")
        real = [k for k in src_map if k not in syn and k not in ("", "unknown")]
        synthetic_only = bool(src_map) and not real
        out["synthetic_only"] = synthetic_only
        out["has_real_history"] = bool(real)
        return out
    except Exception as e:  # noqa: BLE001
        out["warnings"].append(_warn("DATA_CHECK_ERROR", f"数据与 PIT 体检异常：{type(e).__name__}: {e}", "error"))
        out["error"] = str(e)
        return out


# ---------------------------- 只读数据库快照 ----------------------------
def _queue_path(cfg: dict, home: Path) -> Path:
    return Path(home) / "data" / "research" / "research.duckdb"


def _registry_path(cfg: dict, home: Path) -> Path:
    try:
        p = (cfg.get("registry", {}) or {}).get("path", "data/strategies/registry.duckdb")
        pp = Path(p)
        return pp if pp.is_absolute() else Path(cfg.get("_root", str(home))) / pp
    except Exception:  # noqa: BLE001
        return Path(home) / "data" / "strategies" / "registry.duckdb"


def _readonly_db_summary(path: Path, table: str, cols: list[str] | None = None,
                         where: str | None = None) -> dict:
    """只读查询 duckdb 表状态；不创建文件/目录，不修改库。"""
    res: dict = {"exists": Path(path).exists(), "path": str(path), "rows": [], "counts": {}}
    if not res["exists"]:
        return res
    try:
        import duckdb
        con = duckdb.connect(str(path), read_only=True)
        try:
            try:
                rows = con.execute(f"SELECT status, COUNT(*) AS n FROM {table} GROUP BY status").fetchall()
                res["counts"] = {str(r[0]): int(r[1]) for r in rows}
            except Exception as e:  # noqa: BLE001
                res["counts_error"] = str(e)
            if cols:
                sql = f"SELECT {', '.join(cols)} FROM {table}" + (f" WHERE {where}" if where else "")
                df = con.execute(sql).df()
                res["rows"] = _df_records(df)
        finally:
            con.close()
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
    return res


def _read_online_snapshot(cfg: dict, home: Path) -> dict:
    """只读读取注册表 online 策略及其 spec（不打开 StrategyRegistry、不建表）。"""
    p = _registry_path(cfg, home)
    out: dict = {"exists": p.exists(), "online_ids": [], "online_rows": [], "specs": {}}
    if not p.exists():
        return out
    try:
        import duckdb
        con = duckdb.connect(str(p), read_only=True)
        try:
            try:
                df = con.execute(
                    "SELECT strategy_id, weight, status FROM strategy_registry WHERE status = 'online' "
                    "ORDER BY strategy_id").df()
                out["online_rows"] = _df_records(df)
                out["online_ids"] = [str(x) for x in df["strategy_id"].tolist()] if len(df) else []
            except Exception as e:  # noqa: BLE001
                out["registry_error"] = str(e)
            try:
                sdf = con.execute("SELECT strategy_id, spec_json FROM strategy_specs").df()
                specs: dict[str, Any] = {}
                for _, r in sdf.iterrows():
                    try:
                        specs[str(r["strategy_id"])] = json.loads(str(r["spec_json"]))
                    except Exception:  # noqa: BLE001
                        specs[str(r["strategy_id"])] = None
                out["specs"] = specs
            except Exception:  # noqa: BLE001 旧库无 strategy_specs
                out["specs"] = {}
        finally:
            con.close()
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
    return out


# ---------------------------- 阶段 d：收盘闭环绕回核验（只读） ----------------------------
def _close_loop_check(cfg: dict, home: Path, daily, execute: bool) -> dict:
    """只读查询 online 列表、target_weights 是否 fallback、scoring 是否可路由；不下单不改台账。"""
    snap = _read_online_snapshot(cfg, home)
    online_ids = list(snap.get("online_ids") or [])
    specs = dict(snap.get("specs") or {})
    out: dict = {
        "online_n": len(online_ids), "online_ids": online_ids, "online_rows": snap.get("online_rows") or [],
        "specs_present": sorted(k for k, v in specs.items() if isinstance(v, dict)),
        "target_weights": {}, "target_weights_fallback": len(online_ids) == 0, "target_weights_note": "",
        "routing_ok": False, "routing": {}, "fallback_s1": True,
    }
    # target_weights：execute 时调用 auto 只读权重合成；dry-run 仅按 online 有无标记 fallback
    if execute and len(online_ids) > 0 and daily is not None and len(daily) > 0:
        try:
            from liang import auto as AUTO
            from liang.strategies import registry as RG
            reg = RG.StrategyRegistry(cfg)
            try:
                import pandas as pd
                ts = pd.Timestamp(daily["date"].max()).normalize()
                weights, winfo, _matrix = AUTO._compose_weights(
                    cfg, reg, pd.Series(dtype=float), daily, pd.DataFrame(), ts)
                out["target_weights"] = weights
                out["target_weights_fallback"] = bool(winfo.get("fallback"))
                out["target_weights_note"] = "auto._compose_weights 只读合成（未生成信号/未撮合）"
            finally:
                try:
                    reg.close()
                except Exception:  # noqa: BLE001
                    pass
        except Exception as e:  # noqa: BLE001
            out["target_weights_note"] = f"target_weights 只读合成异常（按 online 数量判断 fallback）：{type(e).__name__}: {e}"
            out["target_weights_fallback"] = len(online_ids) == 0
    elif not execute:
        out["target_weights_note"] = "dry-run 只读快照：未执行权重合成，按 online 数量判断 fallback"
    else:
        out["target_weights_note"] = "无 online 策略或无日线，未合成 target_weights"
    # scoring 路由核验（不生成信号）
    if len(online_ids) > 0:
        try:
            from liang.strategies import scoring as SC
            if execute:
                import pandas as pd
                d_use = daily
                if daily is not None and len(daily) > 0:
                    dates = sorted(pd.DatetimeIndex(daily["date"].unique()))[-250:]
                    d_use = daily[daily["date"] >= dates[0]]
                fn, info = SC.online_score_fn(cfg, d_use)
                out["routing_ok"] = fn is not None
                out["routing"] = _jsonable({
                    "mode": info.get("mode"), "used": info.get("used"), "degraded": info.get("degraded"),
                    "weights": info.get("weights"), "fallback": info.get("fallback"), "reason": info.get("reason"),
                })
            else:
                # dry-run：只用只读 spec 做可用性校验，不打开/不触碰注册表
                used, degraded = [], []
                for sid in online_ids:
                    spec = specs.get(sid)
                    if spec is None:
                        degraded.append({"strategy_id": sid, "reason": "未设置 spec"})
                        continue
                    ok, reason = SC.validate_spec(spec)
                    if ok:
                        used.append(sid)
                    else:
                        degraded.append({"strategy_id": sid, "reason": reason})
                out["routing_ok"] = bool(used)
                out["routing"] = _jsonable({"mode": "dry_run_preview", "used": used, "degraded": degraded,
                                            "reason": "" if used else "在线策略无可用 spec（运行时将回退 S1）"})
        except Exception as e:  # noqa: BLE001
            out["routing_ok"] = False
            out["routing"] = {"error": f"{type(e).__name__}: {e}"}
    else:
        out["routing"] = {"mode": "none", "used": [], "degraded": [], "reason": "无 online 策略"}
    # 有效是否仍回退 S1：无 online / target_weights fallback / scoring 无可用路由
    out["fallback_s1"] = bool(out["target_weights_fallback"] or not out["routing_ok"] or len(online_ids) == 0)
    return out


# ---------------------------- 报告渲染 ----------------------------
def _render_markdown(rep: dict) -> str:
    L: list[str] = ["# 研究到上线端到端演练报告", ""]
    L.append(f"- 生成时间：{rep.get('generated_at')}")
    L.append(f"- 模式：{rep.get('mode')}（dry-run 只读快照 / execute 真实执行）")
    L.append(f"- 工作目录：{rep.get('home')}")
    L.append(f"- 结果：ok={rep.get('ok')}，exit_code={rep.get('exit_code')}")
    L.append(f"- 真实数据要求：require_real={rep.get('require_real')}，allow_synthetic={rep.get('allow_synthetic')}，"
             f"synthetic_preview={rep.get('synthetic_preview')}，real_data_required={rep.get('real_data_required')}")
    L.append(f"- 参数：seed={rep.get('seed')}，max_candidates={rep.get('max_candidates')}，now={rep.get('now')}")
    if rep.get("real_data_required"):
        L.append("")
        L.append(f"> **{REAL_DATA_CODE}**：真实数据/真实 PIT 成分快照不足，execute 已拒绝；请先按 T-1282 导入真实历史成分与真实日线，"
                 "或仅演示时显式加 `--allow-synthetic`。")
    L.append("")
    L.append("## 阶段总览")
    L.append("")
    L.append("| 阶段 | 状态 | ok | 耗时(s) | 摘要 |")
    L.append("| --- | --- | --- | --- | --- |")
    for st in rep.get("stages") or []:
        L.append(f"| {st.get('stage')}（{st.get('title')}） | {st.get('status')} | {st.get('ok')} | "
                 f"{st.get('elapsed_sec')} | {st.get('summary')} |")
    L.append("")
    for i, st in enumerate(rep.get("stages") or [], start=1):
        key = st.get("stage")
        L.append(f"## 阶段 {i}/5：{st.get('title')}（{key}）")
        L.append("")
        L.append(f"- 状态：{st.get('status')}（ok={st.get('ok')}，耗时 {st.get('elapsed_sec')}s）")
        L.append(f"- 摘要：{st.get('summary')}")
        det = st.get("details") or {}
        if key == "data_pit_check":
            L.append(f"- 日线：{det.get('n_stocks', 0)} 只 × {det.get('n_days', 0)} 交易日"
                     f"（{det.get('first_date') or '—'} ~ {det.get('last_date') or '—'}）")
            L.append(f"- 成分快照：{det.get('n_snapshot_dates', 0)} 期；来源：{det.get('sources') or '无'}；"
                     f"synthetic_only={det.get('synthetic_only')}，has_real_history={det.get('has_real_history')}")
        elif key == "research_weekly":
            wk = det.get("weekly") or {}
            L.append(f"- 周度：week={wk.get('week')}，n_candidates={wk.get('n_candidates')}，"
                     f"quota_left={wk.get('quota_left')}，stopped_reason={wk.get('stopped_reason')}")
        elif key == "monthly_review":
            mo = det.get("monthly") or {}
            L.append(f"- 月度：month={mo.get('month')}，promoted_to_paper={mo.get('promoted')}，"
                     f"paper_to_online={mo.get('paper_promoted')}，pending={mo.get('pending')}，"
                     f"spec_written={mo.get('spec_written')}")
        elif key == "close_loop_check":
            cl = det.get("online") or {}
            L.append(f"- online 策略数：{cl.get('online_n')}（{', '.join(cl.get('online_ids') or []) or '无'}）")
            L.append(f"- target_weights：{cl.get('target_weights') or '{}'}；fallback={cl.get('target_weights_fallback')}"
                     f"（{cl.get('target_weights_note') or ''}）")
            L.append(f"- scoring 路由：routing_ok={cl.get('routing_ok')}，routing={json.dumps(cl.get('routing') or {}, ensure_ascii=False)}")
            L.append(f"- 是否仍回退 S1：**{cl.get('fallback_s1')}**")
        elif key == "report_output":
            L.append(f"- JSON：{det.get('json_path') or '（未写）'}")
            L.append(f"- Markdown：{det.get('md_path') or '（未写）'}")
        L.append("")
    # 候选明细
    cands = rep.get("candidates") or []
    L.append("## 周度候选明细")
    L.append("")
    if cands:
        L.append("| candidate_id | verdict | status | reason |")
        L.append("| --- | --- | --- | --- |")
        for c in cands:
            L.append(f"| {c.get('candidate_id')} | {c.get('verdict')} | {c.get('status')} | {c.get('reason', '')} |")
    else:
        L.append("- 无候选产出（0 个；原因见阶段摘要/stopped_reason）")
    L.append("")
    # 月度明细
    mo = rep.get("monthly") or {}
    L.append("## 月度评审与 paper→online 明细")
    L.append("")
    rows = mo.get("rows") or []
    L.append("### backtest_pass → paper")
    if rows:
        L.append("| candidate_id | promoted | spec_written | reason |")
        L.append("| --- | --- | --- | --- |")
        for r in rows:
            L.append(f"| {r.get('candidate_id')} | {r.get('promoted')} | {r.get('spec_written')} | {r.get('reason', '')} |")
    else:
        L.append("- 无月度晋级记录（0 个）")
    L.append("")
    prow = mo.get("paper_rows") or []
    L.append("### paper → online（T-1286 自动晋级）")
    if prow:
        L.append("| strategy_id | action | promoted | paper_days | corr | stress_passed | reasons |")
        L.append("| --- | --- | --- | --- | --- | --- | --- |")
        for r in prow:
            L.append(f"| {r.get('strategy_id')} | {r.get('action')} | {r.get('promoted')} | {r.get('paper_days')} | "
                     f"{r.get('corr')} | {r.get('stress_passed')} | {r.get('reasons', '')} |")
    else:
        L.append("- 无 paper 策略或未评估（0 个）")
    L.append("")
    # warnings
    L.append("## Warnings")
    L.append("")
    ws = rep.get("warnings") or []
    if ws:
        for w in ws:
            L.append(f"- [{w.get('level')}] {w.get('code')}：{w.get('message')}")
    else:
        L.append("- 无")
    L.append("")
    L.append("## 说明与红线")
    L.append("")
    L.append("- 本报告为研究到上线演练证据，全部为虚拟研究/模拟盘，不构成真实交易建议，不接实盘/券商。")
    L.append("- 不伪造候选/晋级/收益；无产出如实写 0 及原因。")
    L.append("- 样本不足时无法立即晋级 online：需要 ≥20 个交易日 paper 观察期、压力区间覆盖并通过、与在线策略相关性 <0.7（无在线时按 0.0 冷启动）。")
    L.append("- 报告可人工审阅后回填总验收报告；脚本不覆盖 `docs/总验收报告.md`。")
    return "\n".join(L) + "\n"


# ---------------------------- 主流程 ----------------------------
def run_bootstrap(home: str | Path | None = None, *, execute: bool = False, dry_run: bool | None = None,
                  allow_synthetic: bool = False, require_real: bool | None = None,
                  seed: int = 42, max_candidates: int = 3, now: str | None = None,
                  out_dir: str | Path | None = None, write_report: bool | None = None,
                  timestamp: str | None = None,
                  weekly_fn: Callable | None = None, monthly_fn: Callable | None = None) -> dict:
    """研究到上线端到端演练入口（可 import）。

    - ``execute=False``（默认）：dry-run，只读快照 + 计划，不写 queue/registry/实验日志；``write_report=True`` 时
      才把报告写到 ``out_dir``（默认不写）。
    - ``execute=True``：按 数据体检 → weekly → monthly（含 paper→online）→ 收盘闭环绕回核验 顺序执行；
      默认 ``require_real=True``（synthetic-only 数据拒绝并返回 REAL_DATA_REQUIRED，exit_code=2），
      ``allow_synthetic=True`` 仅用于演示/测试；最后写 JSON + Markdown 报告。
    - 返回报告 dict；``exit_code``：0 成功 / 2 真实数据被拒 / 1 步骤失败。
    """
    t_all = time.time()
    home_p = Path(home).resolve() if home is not None else ROOT
    if dry_run is True:
        execute = False
    mode = "execute" if execute else "dry_run"
    if require_real is None:
        require_real = bool(execute and not allow_synthetic)
    else:
        require_real = bool(require_real) and not allow_synthetic
    if write_report is None:
        write_report = bool(execute)
    out_p = Path(out_dir) if out_dir else (home_p / "outputs" / "reports")
    ts_tag = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    cfg = _cfg_for(home_p)
    cfg["_root"] = str(home_p)
    warnings: list[dict] = []
    stages: list[dict] = []
    report: dict = {
        "schema_version": 1, "kind": "research_bootstrap", "generated_at": _now_iso(),
        "home": str(home_p), "mode": mode, "ok": False, "exit_code": 1,
        "require_real": bool(require_real), "allow_synthetic": bool(allow_synthetic),
        "synthetic_preview": False, "real_data_required": False, "code": None,
        "seed": int(seed), "max_candidates": int(max_candidates), "now": now,
        "out_dir": str(out_p), "warnings": warnings, "candidates": [],
        "weekly": {}, "monthly": {}, "online": {}, "report_paths": {},
    }

    # ---------- a. 数据与 PIT 体检 ----------
    t0 = time.time()
    data_check = _data_pit_check(cfg)
    warnings.extend(data_check.pop("warnings", []))
    has_real = bool(data_check.get("has_real_history") and data_check.get("has_daily"))
    synthetic_like = bool(data_check.get("synthetic_only") or not data_check.get("has_real_history"))
    blocked = False
    if require_real and (synthetic_like or not has_real or not data_check.get("has_daily")):
        blocked = True
        report["real_data_required"] = True
        report["code"] = REAL_DATA_CODE
        detail_parts = []
        if data_check.get("synthetic_only"):
            detail_parts.append(f"成分快照来源={data_check.get('sources')}（synthetic-only）")
        elif not data_check.get("has_snapshots"):
            detail_parts.append("无成分快照")
        elif not data_check.get("has_real_history"):
            detail_parts.append("无真实历史成分快照")
        if not data_check.get("has_daily"):
            detail_parts.append("无本地日线")
        msg = "真实数据/真实 PIT 历史成分不足，拒绝执行：" + "；".join(detail_parts or ["未通过真实数据检查"])
        warnings.append(_warn(REAL_DATA_CODE, msg, "error"))
        stages.append(_stage("data_pit_check", False, "blocked", t0, msg, data_check))
    else:
        if not execute:
            report["synthetic_preview"] = bool(synthetic_like or not has_real)
            if report["synthetic_preview"]:
                warnings.append(_warn("SYNTHETIC_PREVIEW", "dry-run 在 synthetic/无真实历史成分数据上预览（synthetic_preview=True）", "info"))
            summary = (f"数据体检完成：日线 {data_check.get('n_stocks', 0)} 只 × {data_check.get('n_days', 0)} 交易日，"
                       f"成分快照 {data_check.get('n_snapshot_dates', 0)} 期，来源 {data_check.get('sources') or '无'}；"
                       + ("synthetic_preview（预览计划，不执行写操作）" if report["synthetic_preview"] else "可用于真实执行"))
            stages.append(_stage("data_pit_check", True, "ok", t0, summary, data_check))
        else:
            if allow_synthetic and synthetic_like:
                report["synthetic_preview"] = True
                warnings.append(_warn("ALLOW_SYNTHETIC", "显式 --allow-synthetic：在 synthetic/非真实数据上执行演练（仅演示/测试）", "warn"))
            summary = (f"数据体检通过：日线 {data_check.get('n_stocks', 0)} 只 × {data_check.get('n_days', 0)} 交易日，"
                       f"成分快照 {data_check.get('n_snapshot_dates', 0)} 期，来源 {data_check.get('sources') or '无'}")
            stages.append(_stage("data_pit_check", True, "ok", t0, summary, data_check))

    # ---------- 准备 pipeline / daily（只读；dry-run 不加载重计算） ----------
    pipeline = None
    daily = None
    try:
        pipeline = _load_pipeline(home_p)
    except Exception as e:  # noqa: BLE001
        warnings.append(_warn("PIPELINE_UNAVAILABLE", f"研究流水线加载失败：{type(e).__name__}: {e}", "error"))
        if not blocked:
            blocked = True
            report["code"] = report["code"] or "PIPELINE_UNAVAILABLE"

    # ---------- b. 周度研究挖掘 ----------
    t0 = time.time()
    if blocked:
        stages.append(_stage("research_weekly", False, "skipped", t0, "上游数据体检未通过（已拒绝/阻塞），未执行周度挖掘", {}))
    elif not execute:
        # dry-run：不执行 weekly，只给计划与只读队列快照
        q_snap = _readonly_db_summary(_queue_path(cfg, home_p), "research_queue")
        plan = {"planned": "run_weekly", "offline": True, "n_candidates": int(max_candidates), "seed": int(seed),
                "now": now, "queue_snapshot": q_snap,
                "note": "dry-run 不执行周度挖掘，不写 queue/实验日志"}
        report["research_weekly"] = plan
        stages.append(_stage("research_weekly", True, "planned", t0,
                             f"计划：调用 research.pipeline.run_weekly(offline=True, n_candidates={max_candidates}, seed={seed})"
                             f"；当前队列 {q_snap.get('counts') or '不存在/空'}", plan))
    else:
        wk_out: dict = {}
        try:
            if weekly_fn is not None:
                wk_out = weekly_fn(cfg, daily=None, offline=True, n_candidates=int(max_candidates),
                                   seed=int(seed), now=now)
            else:
                if pipeline is None:
                    raise RuntimeError("研究流水线不可用")
                wk_out = pipeline.run_weekly(cfg, daily=None, offline=True, n_candidates=int(max_candidates),
                                             seed=int(seed), now=now)
            wk_out = wk_out or {}
            cands = _df_records(wk_out.get("results"))
            report["candidates"] = cands
            report["weekly"] = _jsonable({
                "week": wk_out.get("week"), "requested": wk_out.get("requested"),
                "quota_left": wk_out.get("quota_left"), "n_candidates": int(wk_out.get("n_candidates") or 0),
                "stopped_reason": wk_out.get("stopped_reason"), "log_path": str(wk_out.get("log_path") or ""),
                "results": cands,
            })
            n_c = int(wk_out.get("n_candidates") or len(cands) or 0)
            n_ok = sum(1 for c in cands if c.get("status") == "backtest_pass" or c.get("verdict") == "backtest_pass")
            summary = (f"周度挖掘完成：week={wk_out.get('week')}，n_candidates={n_c}，"
                       f"backtest_pass={n_ok}，quota_left={wk_out.get('quota_left')}")
            if wk_out.get("stopped_reason"):
                warnings.append(_warn("WEEKLY_STOPPED", f"周度挖掘提前停止/无产出：{wk_out.get('stopped_reason')}", "info"))
            if n_c == 0:
                warnings.append(_warn("NO_CANDIDATES", "周度挖掘产出 0 个候选（如实记录，不伪造）", "info"))
            stages.append(_stage("research_weekly", True, "ok", t0, summary, report["weekly"]))
        except Exception as e:  # noqa: BLE001
            msg = f"周度挖掘失败：{type(e).__name__}: {e}"
            warnings.append(_warn("WEEKLY_FAILED", msg, "error"))
            report["weekly"] = {"error": msg}
            stages.append(_stage("research_weekly", False, "failed", t0, msg, report["weekly"]))
            blocked = True
            report["code"] = report["code"] or "WEEKLY_FAILED"

    # ---------- c. 月度评审与 paper→online ----------
    t0 = time.time()
    if blocked and mode == "execute" and report.get("code") == REAL_DATA_CODE:
        stages.append(_stage("monthly_review", False, "skipped", t0, "真实数据被拒（REAL_DATA_REQUIRED），未执行月度评审", {}))
    elif blocked:
        stages.append(_stage("monthly_review", False, "skipped", t0, "上游步骤失败，未执行月度评审", {}))
    elif not execute:
        r_snap = _readonly_db_summary(_registry_path(cfg, home_p), "strategy_registry")
        plan = {"planned": "run_monthly", "offline": True, "now": now, "registry_snapshot": r_snap,
                "note": "dry-run 不执行月度评审/自动晋级，不写 registry/事件/spec"}
        report["monthly"] = plan
        stages.append(_stage("monthly_review", True, "planned", t0,
                             f"计划：调用 research.pipeline.run_monthly(offline=True, now={now})（含 T-1286 paper→online 自动晋级）；"
                             f"当前注册表状态 {r_snap.get('counts') or '不存在/空'}", plan))
    else:
        mo_out: dict = {}
        try:
            if monthly_fn is not None:
                mo_out = monthly_fn(cfg, daily=None, offline=True, now=now)
            else:
                if pipeline is None:
                    raise RuntimeError("研究流水线不可用")
                mo_out = pipeline.run_monthly(cfg, daily=None, offline=True, now=now)
            mo_out = mo_out or {}
            rows = _df_records(mo_out.get("rows"))
            prow = _df_records(mo_out.get("paper_rows"))
            report["monthly"] = _jsonable({
                "month": mo_out.get("month"), "quota_before": mo_out.get("quota_before"),
                "promoted": int(mo_out.get("promoted") or 0), "pending": mo_out.get("pending"),
                "spec_written": int(mo_out.get("spec_written") or 0),
                "paper_promoted": int(mo_out.get("paper_promoted") or 0),
                "rows": rows, "paper_rows": prow,
            })
            summary = (f"月度评审完成：month={mo_out.get('month')}，promoted(paper)={mo_out.get('promoted', 0)}，"
                       f"paper_promoted(online)={mo_out.get('paper_promoted', 0)}，pending={mo_out.get('pending')}")
            if int(mo_out.get("promoted") or 0) == 0:
                warnings.append(_warn("NO_MONTHLY_PROMOTION", "月度评审晋级 paper 数量为 0（无 backtest_pass 或配额已满，如实记录）", "info"))
            if len(prow) and int(mo_out.get("paper_promoted") or 0) == 0:
                warnings.append(_warn("NO_ONLINE_PROMOTION",
                                      "有 paper 策略但本期未晋级 online（观察期不足/压力未覆盖/相关性/上限等原因，详见 paper_rows.reasons）", "info"))
            stages.append(_stage("monthly_review", True, "ok", t0, summary, report["monthly"]))
        except Exception as e:  # noqa: BLE001
            msg = f"月度评审失败：{type(e).__name__}: {e}"
            warnings.append(_warn("MONTHLY_FAILED", msg, "error"))
            report["monthly"] = {"error": msg}
            stages.append(_stage("monthly_review", False, "failed", t0, msg, report["monthly"]))
            blocked = True
            report["code"] = report["code"] or "MONTHLY_FAILED"

    # ---------- d. 收盘闭环绕回核验（只读） ----------
    t0 = time.time()
    if blocked and report.get("code") == REAL_DATA_CODE:
        stages.append(_stage("close_loop_check", False, "skipped", t0, "真实数据被拒（REAL_DATA_REQUIRED），未执行绕回核验", {}))
    elif blocked and report.get("code") in ("WEEKLY_FAILED", "MONTHLY_FAILED"):
        stages.append(_stage("close_loop_check", False, "skipped", t0, "上游步骤失败，未执行绕回核验", {}))
    else:
        try:
            if execute:
                daily = _read_daily_safe(cfg)
            cl = _close_loop_check(cfg, home_p, daily, execute=bool(execute))
            report["online"] = cl
            if cl["fallback_s1"]:
                warnings.append(_warn("STILL_FALLBACK_S1",
                                      f"当前仍回退 S1：online={cl['online_n']}，target_weights_fallback={cl['target_weights_fallback']}，"
                                      f"routing_ok={cl['routing_ok']}（不伪造上线/收益）", "warn"))
            elif cl.get("online_n", 0) > 0:
                warnings.append(_warn("ONLINE_ROUTED", f"online 策略 {cl.get('online_ids')} 已被 scoring 路由，target_weights 不再 fallback", "info"))
            summary = (f"online 策略数 {cl['online_n']}；target_weights fallback={cl['target_weights_fallback']}；"
                       f"scoring 路由可用={cl['routing_ok']}；仍回退 S1={cl['fallback_s1']}（只读核验，未下单/未改台账）")
            stages.append(_stage("close_loop_check", True, "ok", t0, summary, {"online": cl}))
        except Exception as e:  # noqa: BLE001
            msg = f"收盘闭环绕回核验异常：{type(e).__name__}: {e}"
            warnings.append(_warn("CLOSE_LOOP_FAILED", msg, "error"))
            report["online"] = {"error": msg}
            stages.append(_stage("close_loop_check", False, "failed", t0, msg, report["online"]))

    # ---------- e. 证据报告输出 ----------
    t0 = time.time()
    json_path = out_p / f"research_bootstrap_{ts_tag}.json"
    md_path = out_p / f"research_bootstrap_{ts_tag}.md"
    do_write = bool(write_report) if not execute else True
    report["stages"] = stages  # 先挂上阶段，便于报告包含 report_output
    report["exit_code"] = 2 if report.get("code") == REAL_DATA_CODE else (1 if any(not s["ok"] for s in stages) or blocked else 0)
    report["ok"] = report["exit_code"] == 0
    report["elapsed_sec"] = round(time.time() - t_all, 3)
    if do_write:
        try:
            out_p.mkdir(parents=True, exist_ok=True)
            stage_e = _stage("report_output", True, "ok", t0, f"报告已写入 {json_path} 与 {md_path}",
                             {"json_path": str(json_path), "md_path": str(md_path)})
            stages.append(stage_e)
            report["report_paths"] = {"json": str(json_path), "md": str(md_path)}
            report["stages"] = stages
            smap_w = {s["stage"]: s for s in stages}
            for _name in STAGE_NAMES:
                report[_name] = smap_w.get(_name, {})
            report["warnings"] = _jsonable(warnings)
            json_path.write_text(json.dumps(_jsonable(report), ensure_ascii=False, indent=2), encoding="utf-8")
            md_path.write_text(_render_markdown(report), encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            msg = f"报告写入失败：{type(e).__name__}: {e}"
            warnings.append(_warn("REPORT_WRITE_FAILED", msg, "error"))
            stages.append(_stage("report_output", False, "failed", t0, msg, {"json_path": str(json_path), "md_path": str(md_path)}))
            report["stages"] = stages
            report["ok"] = False
            report["exit_code"] = report["exit_code"] or 1
    else:
        stages.append(_stage("report_output", True, "skipped", t0,
                             "dry-run 未写报告（如需落盘请加 --write-report 或 out_dir 输出）",
                             {"json_path": None, "md_path": None}))
        report["stages"] = stages
    # 5 阶段同名字段（兼容按阶段字段读取）
    smap = {s["stage"]: s for s in stages}
    for name in STAGE_NAMES:
        report[name] = smap.get(name, {})
    report["warnings"] = _jsonable(warnings)
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="研究到上线端到端演练 / 真实数据启动脚本（T-1287）")
    p.add_argument("--home", default=str(ROOT), help="liang 仓库工作目录（默认脚本所在仓库根）")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true", help="默认模式：只读快照+计划，不写 queue/registry/日志/报告")
    g.add_argument("--execute", action="store_true", help="显式执行：weekly → monthly（含 paper→online）→ 绕回核验 → 报告")
    p.add_argument("--allow-synthetic", action="store_true", help="仅演示/测试：允许 synthetic 数据上 execute（绕过 REAL_DATA_REQUIRED）")
    p.add_argument("--require-real", action="store_true", help="强制要求真实数据（execute 默认已开启）")
    p.add_argument("--seed", type=int, default=42, help="周度候选随机种子（默认 42）")
    p.add_argument("--max-candidates", type=int, default=3, help="周度请求候选数（受周配额限制，默认 3）")
    p.add_argument("--now", default=None, help="演练目标日 YYYY-MM-DD（默认当前日期/本地最新交易日）")
    p.add_argument("--out-dir", default=None, help="报告输出目录（默认 <home>/outputs/reports）")
    p.add_argument("--write-report", action="store_true", help="dry-run 时也写 JSON/MD 报告到 out-dir")
    p.add_argument("--timestamp", default=None, help="报告文件名时间戳（默认当前时间 YYYYmmdd_HHMMSS）")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rep = run_bootstrap(
        home=args.home, execute=bool(args.execute), dry_run=bool(args.dry_run),
        allow_synthetic=bool(args.allow_synthetic), require_real=bool(args.require_real) or None,
        seed=args.seed, max_candidates=args.max_candidates, now=args.now,
        out_dir=args.out_dir, write_report=bool(args.write_report), timestamp=args.timestamp,
    )
    tag = "ok" if rep.get("ok") else "FAILED"
    print(f"[research_bootstrap] mode={rep.get('mode')} {tag} exit_code={rep.get('exit_code')} "
          f"real_data_required={rep.get('real_data_required')} synthetic_preview={rep.get('synthetic_preview')}")
    if rep.get("code"):
        print(f"[research_bootstrap] code={rep.get('code')}")
    for st in rep.get("stages") or []:
        print(f"  - {st.get('stage')}: {st.get('status')} | {st.get('summary')}")
    paths = rep.get("report_paths") or {}
    if paths.get("json"):
        print(f"[research_bootstrap] report: {paths.get('json')} / {paths.get('md')}")
    return int(rep.get("exit_code") or 0)


if __name__ == "__main__":
    sys.exit(main())