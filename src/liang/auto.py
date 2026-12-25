"""无人值守自动闭环（T-22）：daily / weekly / monthly。

- daily  ：同步数据 → 算因子 → 更新市场状态 → 策略体检 → 按在线策略与状态矩阵合成目标持仓
           → 输出盘后信号 → 虚拟账户按 T+1 开盘自动撮合 → 台账/净值 → 日报（含异常与 MISSED 标记）
- weekly ：衰减/退役/复活处理 → 候选回测排队（T-21 research.run_weekly）→ 周报
- monthly：触发 T-21 月度挖掘与评审 → 模型滚动重训校验 → 月报

约束：纯虚拟资金；不接券商接口、不写真实委托、不存密钥。所有写盘都落在 cfg["_root"] 下的
data/ 与 outputs/；dry-run 不产生任何写盘副作用。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import alerts as AL
from .config import outputs_dir, repo_root
from .data import auxdata, pit
from .data import real_audit as RDA
from .paper import broker_sim as BS
from .paper import consistency_audit as CA
from .paper import reconcile as RC
from .paper import signals as SIG
from .paper import verdict as FV
from .paper.ledger import Ledger
from .regime import detector as RD
from .regime import matrix as RM
from .strategies import baselines as B
from .strategies import lifecycle as LC
from .strategies.registry import StrategyRegistry


_REG_CACHE: dict = {}


def _get_registry(cfg: dict) -> StrategyRegistry:
    """进程内按注册表路径复用同一 StrategyRegistry 连接（规避 DuckDB 2.0.1 Windows 同进程反复
    close/reopen 时 WAL checkpoint 迭代号不一致；保持一条锚定连接，其他短连接开关不影响读取）。"""
    from .config import repo_root as _rr
    key = str((Path(cfg.get("_root", ".")) / "data" / "strategies" / "registry.duckdb").resolve())
    reg = _REG_CACHE.get(key)
    if reg is None or getattr(reg, "con", None) is None:
        reg = StrategyRegistry(cfg)
        try:  # 锚定连接：防止后续短连接关闭把底层库实例释放
            import duckdb as _dd
            _REG_CACHE[key + "::anchor"] = _dd.connect(str(reg_path(cfg)))
        except Exception:
            pass
        _REG_CACHE[key] = reg
    return reg


def reg_path(cfg: dict) -> Path:
    return Path(cfg.get("_root", ".")) / "data" / "strategies" / "registry.duckdb"


STAGES_DAILY = ["sync", "factors", "regime", "lifecycle", "target_weights", "signal", "paper", "forward_verdict", "report"]
STAGES_WEEKLY = ["decay", "revive", "research_queue", "consistency_audit", "weekly_report"]
STAGES_MONTHLY = ["research_monthly", "model_retrain_check", "monthly_report"]


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def _load_pipeline():
    """动态加载仓库根的 research/pipeline.py（T-21 流水线）。"""
    p = repo_root() / "research" / "pipeline.py"
    if not p.exists():
        raise FileNotFoundError(f"找不到研究流水线：{p}")
    spec = importlib.util.spec_from_file_location("liang_dyn_pipeline_auto", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _norm_daily(cfg: dict, daily: pd.DataFrame | None, offline: bool) -> pd.DataFrame:
    if daily is not None:
        d = daily.copy()
    else:
        d = SIG.ensure_daily(cfg, offline=offline)
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d["code"] = d["code"].astype(str).str.zfill(6)
    return d


def _run_real_audit(cfg: dict, end: str | None = None, daily: pd.DataFrame | None = None) -> dict:
    """真实数据覆盖审计（只读）；任何异常都降级为 warning，不得让 auto 失败。"""
    try:
        return RDA.audit_real_data(cfg, end=end, daily=daily)
    except Exception as e:  # noqa: BLE001
        msg = f"真实数据覆盖审计异常：{type(e).__name__}: {e}"
        return {"ok": False, "error": msg,
                "warnings": [{"code": "PIT_AUDIT_ERROR", "level": "warn", "message": msg}],
                "warning_codes": ["PIT_AUDIT_ERROR"]}


def _real_audit_md(audit: dict | None) -> str:
    """渲染真实数据覆盖审计 Markdown 片段；异常降级为一行 warning。"""
    try:
        return RDA.render_audit_markdown(audit or {})
    except Exception as e:  # noqa: BLE001
        return f"## 真实数据覆盖审计\n\n- ⚠ 真实数据覆盖审计异常：{type(e).__name__}: {e}"


def _resolve_date(daily: pd.DataFrame, date=None) -> pd.Timestamp:
    dates = sorted(pd.DatetimeIndex(pd.to_datetime(daily["date"]).unique()).normalize())
    if date is None:
        return pd.Timestamp(dates[-1])
    return pd.Timestamp(date).normalize()


def _parse_applicable(s) -> str:
    s = str(s or "all").strip().lower()
    return s if s else "all"


def _applicable_set(reg_row: dict) -> set[str] | str:
    """注册表的 applicable_regime 字段 → 集合或 "all"。"""
    raw = reg_row.get("applicable_regime")
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return "all"
    vals = [v.strip().lower() for v in str(raw).replace("|", ",").replace(";", ",").split(",") if v.strip()]
    if not vals or "all" in vals or "*" in vals:
        return "all"
    return set(vals)


def _ledger_excess_by_strategy(cfg: dict, ledger: Ledger, daily: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """由虚拟台账净值与基准构造日度超额收益（DataFrame index=date, columns=[strategy_id]）。

    台账为系统级净值（不按策略拆分），因此把在线/预警策略统一映射到同一账户超额序列（按策略 id 复制列），
    仅用于 regimes 矩阵/体检的保守代理；返回 (excess_df, info)。
    """
    acc = ledger.equity_series()
    if acc is None or len(acc) == 0:
        return pd.Series(dtype=float), {"n_days": 0}
    a = acc.copy()
    a["date"] = pd.to_datetime(a["date"]).dt.normalize()
    a = a.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
    eq_col = "equity" if "equity" in a.columns else a.columns[-1]
    eq = pd.Series(a[eq_col], dtype=float)
    bench = B.get_benchmark(cfg, daily)
    b = pd.Series(bench, dtype=float)
    b.index = pd.DatetimeIndex(pd.to_datetime(b.index)).normalize()
    b = b.sort_index().reindex(eq.index).ffill()
    ex = eq.pct_change() - b.pct_change()
    ex = ex.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    ex.name = "excess"
    return ex, {"n_days": int(len(ex)), "mean_daily": float(ex.mean()) if len(ex) else 0.0}


def _compose_weights(cfg: dict, reg: StrategyRegistry, excess: pd.Series, daily: pd.DataFrame,
                     regime_df: pd.DataFrame, date: pd.Timestamp) -> tuple[dict, dict, pd.DataFrame]:
    """按在线策略与状态矩阵合成目标权重。返回 (weights, info, matrix)。"""
    online = reg.list(status="online")
    ids = list(online["strategy_id"]) if len(online) else []
    if not ids:
        # 尚无在线策略：回退为默认 S1 引擎满权（虚拟模拟盘始终可运行）
        return {"s1": 1.0}, {"fallback": True, "online": [], "current_regime": None, "warn": "注册表无 online 策略，回退默认 s1"}, pd.DataFrame()
    base: dict[str, float] = {}
    applicable: dict[str, object] = {}
    for _, r in online.iterrows():
        sid = str(r["strategy_id"])
        w = None
        if "weight" in r.index:
            try:
                w = float(r["weight"])
            except Exception:  # noqa: BLE001
                w = None
        if w is None or not np.isfinite(w) or w <= 0:
            w = 1.0
        base[sid] = w
        applicable[sid] = _applicable_set(r.to_dict())
    tot = sum(base.values())
    base = {k: v / tot for k, v in base.items()} if tot > 0 else base
    current_label = str(regime_df["label"].iloc[-1]) if len(regime_df) and "label" in regime_df.columns else "unknown"
    if isinstance(excess, pd.Series) and len(excess) > 0 and len(regime_df) > 0:
        ex_df = pd.DataFrame({sid: excess for sid in ids})
        matrix = RM.strategy_regime_matrix(ex_df, regime_df)
    else:
        matrix = pd.DataFrame()
    lc_p = LC.lifecycle_params(cfg)
    mismatch = lc_p.get("regime_mismatch_mult", 0.5) if isinstance(lc_p, dict) else 0.5
    weights = RM.dynamic_weights(base, current_label, matrix, applicable=applicable, mismatch_mult=float(mismatch))
    return weights, {"fallback": False, "online": ids, "current_regime": current_label,
                     "base_weights": base, "applicable": {k: (v if isinstance(v, str) else sorted(v)) for k, v in applicable.items()}}, matrix


# ---------------------------------------------------------------------------
# daily
# ---------------------------------------------------------------------------
def _write_daily_report(cfg: dict, res: dict, ledger: Ledger, daily: pd.DataFrame, date: pd.Timestamp) -> Path:
    ds = date.strftime("%Y-%m-%d")
    rdir = RC.report_dir(cfg)
    rdir.mkdir(parents=True, exist_ok=True)
    p = rdir / f"daily_{ds}.md"
    L: list[str] = [f"# 每日自动运行日报 {ds}", ""]
    stages = res.get("stages", {})
    L.append("## 运行阶段")
    L.append("")
    for st in STAGES_DAILY:
        s = stages.get(st, {})
        ok = s.get("ok", True)
        L.append(f"- {st}：{'完成' if ok else '异常'} — {s.get('note', '')}")
    L.append("")
    L.append("## 市场状态")
    L.append("")
    rg = res.get("regime") or {}
    L.append(f"- 当前状态：{rg.get('label', '—')}；trend={rg.get('trend', '—')}，vol_state={rg.get('vol_state', '—')}，"
             f"style={rg.get('style', '—')}，breadth={rg.get('breadth', '—')}")
    if rg.get("events"):
        L.append(f"- 当日状态切换事件：{len(rg['events'])} 条")
        for e in rg["events"][:10]:
            L.append(f"  - {e.get('component')}: {e.get('from')} → {e.get('to')}")
    L.append("")
    pu = res.get("pit_universe") or {}
    L.append("## PIT 股票池")
    L.append("")
    if pu.get("enabled"):
        L.append(f"- 使用快照日：{pu.get('snapshot_date')}（快照期 {len(pu.get('snapshot_dates') or [])}）；"
                 f"成分 {pu.get('universe_n', 0)} 只，核心池 {pu.get('core_n', 0)} 只，补充池 {pu.get('ext_n', 0)} 只，"
                 f"可交易 {pu.get('tradable_n', 0)} 只")
        ch = pu.get("changes")
        if ch:
            L.append(f"- 最近一期变更（{ch.get('from')} → {ch.get('to')}）：新增 {ch.get('added_n')} 只，"
                     f"剔除 {ch.get('removed_n')} 只，保留 {ch.get('kept_n')} 只，换手 {ch.get('turnover')}")
        for w in pu.get("warnings") or []:
            L.append(f"- ⚠ {w}")
    else:
        L.append(f"- 未启用 PIT 过滤（status={pu.get('status')}）：{'；'.join(pu.get('warnings') or ['无快照'])}")
        L.append("- 已安全降级为当日可交易全集；信号 reason 中已标注降级。")
    L.append("")
    L.append(_real_audit_md(res.get("real_data_audit")).rstrip())
    L.append("")
    tw = res.get("target_weights") or {}
    L.append("## 目标权重（在线策略 × 状态矩阵）")
    L.append("")
    if tw:
        for sid, w in tw.items():
            L.append(f"- {sid}: {float(w):.2%}")
    else:
        L.append("- _无_")
    if res.get("weights_info", {}).get("fallback"):
        L.append(f"- 注：{res['weights_info'].get('warn')}")
    L.append("")
    L.append("## 策略体检")
    L.append("")
    lc = res.get("lifecycle")
    if isinstance(lc, pd.DataFrame) and len(lc):
        L.append("| 策略 | from | to | action | reason |")
        L.append("| --- | --- | --- | --- | --- |")
        for _, r in lc.iterrows():
            L.append(f"| {r['strategy_id']} | {r['from']} | {r['to']} | {r['action']} | {r['reason']} |")
    else:
        L.append("- _无在线/预警策略需体检_")
    L.append("")
    sg = res.get("signal") or {}
    L.append("## 盘后信号")
    L.append("")
    L.append(f"- {ds} 生成信号 {sg.get('n', 0)} 条（买 {sg.get('buys', 0)} / 卖 {sg.get('sells', 0)} / 持有 {sg.get('holds', 0)}），"
             f"csv={sg.get('csv', '—')}")
    L.append("")
    mf = res.get("meta_filter") or {}
    L.append("## 元标签信号滤波")
    L.append("")
    if mf.get("enabled"):
        status = "降级（保留原信号）" if mf.get("degraded") else "已启用"
        L.append(f"- 状态：{status}；阈值 {mf.get('threshold', '—')}；veto_gate={mf.get('veto_gate', '—')}；原因：{mf.get('reason', '—')}")
        L.append(f"- 输入 {mf.get('n_input', 0)} 条（买 {mf.get('n_buy', 0)}）；已打分 {mf.get('n_scored', 0)}；"
                 f"保留 {mf.get('n_kept', 0)}；过滤 {mf.get('n_filtered', 0)}（买入 {mf.get('n_filtered_buy', 0)}）；"
                 f"降级放行 {mf.get('n_degraded', 0)}")
        if mf.get("n_train") is not None or mf.get("prob_mean") is not None:
            L.append(f"- 最近训练样本 {mf.get('n_train', '—')}；重训日 {mf.get('retrain_date') or '—'}；"
                     f"概率 min/mean/max = {mf.get('prob_min', '—')} / {mf.get('prob_mean', '—')} / {mf.get('prob_max', '—')}")
    else:
        L.append(f"- 未启用：{mf.get('reason', 'signal_engine.meta_label.enabled=false')}")
    L.append("")
    pp = res.get("paper") or {}
    L.append("## 虚拟撮合与台账")
    L.append("")
    if pp.get("skipped"):
        L.append(f"- 已撮合过（幂等跳过），净值 {pp.get('equity', float('nan')):.2f}")
    elif pp.get("error"):
        L.append(f"- **MISSED**：{pp.get('error')}（已记入缺跑台账）")
    else:
        L.append(f"- 虚拟撮合完成：成交 {pp.get('trades', 0)} 笔（买 {pp.get('buys', 0)} / 卖 {pp.get('sells', 0)}），"
                 f"持仓 {pp.get('n_positions', 0)} 只，现金 {pp.get('cash', float('nan')):.2f}，净值 {pp.get('equity', float('nan')):.2f}")
    acc = ledger.equity_series()
    if acc is not None and len(acc):
        tail = acc.tail(5)
        L.append("")
        L.append("| 日期 | 净值 | 现金 | 持仓市值 |")
        L.append("| --- | --- | --- | --- |")
        for _, r in tail.iterrows():
            L.append(f"| {pd.Timestamp(r['date']).strftime('%Y-%m-%d')} | {float(r.get('equity', float('nan'))):.2f} | "
                     f"{float(r.get('cash', float('nan'))):.2f} | {float(r.get('market_value', float('nan'))):.2f} |")
    L.append("")
    fv = res.get("forward_verdict")
    if fv:
        L.append("## 前向验证判决")
        L.append("")
        if isinstance(fv, dict) and fv.get("status") == "error":
            L.append(f"- 前向判决失败/跳过：{fv.get('reason', '—')}")
        else:
            L.append(FV.format_verdict_markdown(fv))
        L.append("")
    L.append("## 异常与 MISSED 标记")
    L.append("")
    markers = res.get("markers") or []
    if markers:
        for m in markers:
            L.append(f"- **{m}**")
    else:
        L.append("- 无异常，无 MISSED")
    L.append("")
    L.append("## 告警")
    L.append("")
    L.append(AL.format_alerts(res.get("alerts") or []))
    L.append("")
    p.write_text("\n".join(L), encoding="utf-8")
    return p



def _pit_universe_info(cfg: dict, trunc: pd.DataFrame, ts: pd.Timestamp) -> dict:
    """当日 PIT 股票池摘要（用于 auto out / 日报；不修改 stages 契约）。"""
    info: dict = {"enabled": False, "status": "unavailable", "snapshot_date": None,
                  "snapshot_dates": [], "universe_n": 0, "core_n": 0, "ext_n": 0,
                  "tradable_n": 0, "changes": None, "warnings": []}
    try:
        q = pit.query_constituents(cfg, ts)
    except Exception as e:  # noqa: BLE001
        q = {"status": "error", "codes": [], "warning": f"PIT 查询异常：{e}"}
    st = str(q.get("status") or "unavailable")
    if st != "ok" or not q.get("codes"):
        info["status"] = st
        w = str(q.get("warning") or f"PIT 成分快照不可用（{st}）")
        if w:
            info["warnings"].append(w)
        return info
    info.update(enabled=True, status="ok", snapshot_date=q.get("snapshot_date"),
                snapshot_dates=list(q.get("snapshot_dates") or []),
                universe_n=len(q.get("codes") or []))
    try:
        pf = auxdata.compute_pool_flags(cfg, str(ts.date()), daily=trunc)
        if pf is not None and len(pf):
            core = pf["is_core"].astype(bool)
            ext = pf["is_ext"].astype(bool)
            ok = (~pf["is_paused"].astype(bool)) & (~pf["is_st"].astype(bool)) & (core | ext)
            info.update(core_n=int(core.sum()), ext_n=int(ext.sum()), tradable_n=int(ok.sum()))
            if int(ok.sum()) == 0:
                info["warnings"].append("PIT 快照存在但当日可交易股票池为空（不静默放行）")
        else:
            info["warnings"].append("PIT 股票池计算为空（无行情/状态数据）")
    except Exception as e:  # noqa: BLE001
        info["warnings"].append(f"PIT 股票池计算失败：{e}")
    try:
        dates = [d for d in pit.snapshot_dates(cfg) if pd.Timestamp(d) <= ts]
        if len(dates) >= 2:
            ch = pit.snapshot_changes(cfg, dates[-2], dates[-1])
            if ch.get("status") == "ok":
                info["changes"] = {"from": ch.get("snapshot_from"), "to": ch.get("snapshot_to"),
                                   "added_n": ch.get("added_n"), "removed_n": ch.get("removed_n"),
                                   "kept_n": ch.get("kept_n"), "turnover": ch.get("turnover")}
    except Exception as e:  # noqa: BLE001
        info["warnings"].append(f"成分变更统计失败：{e}")
    return info


def daily_run(cfg: dict, date=None, offline: bool = False, dry_run: bool = False,
              daily: pd.DataFrame | None = None, write_report: bool = True) -> dict:
    """每日盘后无人值守闭环。返回结果 dict（含各阶段状态、信号、撮合、报表路径、告警）。"""
    out: dict = {"date": None, "dry_run": bool(dry_run), "stages": {}, "regime": {}, "target_weights": {},
"weights_info": {}, "pit_universe": {}, "signal": {}, "meta_filter": {}, "paper": {}, "forward_verdict": {},
                 "lifecycle": pd.DataFrame(), "report_path": None, "alerts": [], "markers": [], "ok": True,
                 "real_data_audit": {}}
    if dry_run:
        out["stages"] = {st: {"ok": True, "note": "dry-run（未执行）"} for st in STAGES_DAILY}
        out["date"] = pd.Timestamp(date).strftime("%Y-%m-%d") if date is not None else None
        out["real_data_audit"] = {"status": "skipped_dry_run", "note": "dry-run（未执行真实数据覆盖审计）",
                                  "warnings": [], "warning_codes": []}
        return out
    d = _norm_daily(cfg, daily, offline)
    ts = _resolve_date(d, date)
    ds = ts.strftime("%Y-%m-%d")
    out["date"] = ds
    trunc = d[d["date"] <= ts].copy()
    if trunc.empty:
        out["ok"] = False
        out["stages"]["sync"] = {"ok": False, "note": f"{ds} 无数据"}
        out["markers"].append("DATA_EMPTY")
        out["real_data_audit"] = _run_real_audit(cfg, end=ds, daily=d)
        return out
    new_alerts: list[dict] = []

    def _alert(level: str, category: str, msg: str) -> None:
        rec = AL.add_alert(cfg, level, category, msg, date=ds)
        new_alerts.append(rec)

    out["real_data_audit"] = _run_real_audit(cfg, end=ds, daily=d)

    # 1) 同步数据（调用方未注入 daily 时由 ensure_daily 负责拉取/合成；此处只记录状态）
    out["stages"]["sync"] = {"ok": True, "note": f"数据 {len(trunc)} 行 / {trunc['code'].nunique()} 只股票 / {trunc['date'].nunique()} 个交易日"}
    if len(d) and trunc["date"].max() < pd.Timestamp(d["date"].max()):
        out["stages"]["sync"]["note"] += f"（注意：目标日 {ds} 早于本地最新数据日）"

    # 1.5) PIT 股票池摘要（记录当前成分快照日期、池数量/变更或缺失警告）
    pu = _pit_universe_info(cfg, trunc, ts)
    out["pit_universe"] = pu
    if not pu.get("enabled"):
        if "PIT_UNAVAILABLE" not in out["markers"]:
            out["markers"].append("PIT_UNAVAILABLE")
        msg = f"{ds} PIT 股票池不可用（{pu.get('status')}）：{'；'.join(pu.get('warnings') or [])}"
        _alert("warn", "pit", msg[:300])
    elif pu.get("tradable_n", 0) == 0:
        if "PIT_POOL_EMPTY" not in out["markers"]:
            out["markers"].append("PIT_POOL_EMPTY")
        _alert("warn", "pit", f"{ds} PIT 股票池为空：核心 {pu.get('core_n', 0)} / 补充 {pu.get('ext_n', 0)}")

    # 2) 算因子（S1 三因子复合打分，因果截断 ≤ ts）
    score_fn = SIG.default_score_fn(cfg, trunc)
    scores = pd.Series(score_fn(ts), dtype=float).dropna()
    scores.index = scores.index.astype(str).str.zfill(6)
    fdir = outputs_dir(cfg, "factors")
    fdir.mkdir(parents=True, exist_ok=True)
    fp = fdir / f"{ds}.csv"
    pd.DataFrame({"code": scores.index, "score": scores.values}).to_csv(fp, index=False, encoding="utf-8-sig")
    out["stages"]["factors"] = {"ok": True, "note": f"因子打分 {len(scores)} 只 → {fp}", "path": str(fp)}

    # 3) 更新市场状态
    try:
        rg = RD.detect_regime(trunc, cfg=cfg)
        RD.save_regime(cfg, rg)
        last = rg.iloc[-1].to_dict() if len(rg) else {}
        ev = list(rg.attrs.get("events", []) or [])
        ev_today = [e for e in ev if str(e.get("date"))[:10] == ds]
        out["regime"] = {"label": last.get("label"), "trend": last.get("trend"), "vol_state": last.get("vol_state"),
                         "style": last.get("style"), "breadth": last.get("breadth"), "events": ev_today}
        out["stages"]["regime"] = {"ok": True, "note": f"当前状态 {last.get('label')}；当日切换 {len(ev_today)} 条"}
        for e in ev_today:
            _alert("info", "regime", f"市场状态切换 {e.get('component')}: {e.get('from')} → {e.get('to')}")
    except Exception as e:  # noqa: BLE001
        rg = RD.load_regime(cfg)
        out["regime"] = {"label": str(rg["label"].iloc[-1]) if len(rg) and "label" in rg.columns else None, "events": []}
        out["stages"]["regime"] = {"ok": False, "note": f"状态检测失败：{e}"}
        out["markers"].append("REGIME_FAILED")
        _alert("error", "regime", f"市场状态检测失败：{e}")

    # 4) 策略体检 evaluate_all
    reg = _get_registry(cfg)
    L = Ledger(cfg)
    excess, ex_info = _ledger_excess_by_strategy(cfg, L, trunc)
    try:
        series_by: dict = {}
        for sid in LC.online_ids(reg) + list(reg.list(status="warning")["strategy_id"]):
            series_by[sid] = {"excess": excess if len(excess) else None, "equity": None}
        ev_df = LC.evaluate_all(reg, ds, series_by_strategy=series_by, cfg=cfg, actor="auto")
        out["lifecycle"] = ev_df
        changed = ev_df[~ev_df["action"].isin(["none", "skip", "skip_evergreen"])] if len(ev_df) else ev_df
        out["stages"]["lifecycle"] = {"ok": True, "note": f"体检 {len(ev_df)} 个策略，状态变更 {len(changed)} 个"}
        for _, r in changed.iterrows():
            _alert("warn", "lifecycle", f"{r['strategy_id']}: {r['from']} → {r['to']}（{r['reason']}）")
    except Exception as e:  # noqa: BLE001
        out["stages"]["lifecycle"] = {"ok": False, "note": f"体检失败：{e}"}
        out["markers"].append("LIFECYCLE_FAILED")
        _alert("error", "lifecycle", f"策略体检失败：{e}")

    # 5) 合成目标权重：在线策略 × 状态矩阵
    try:
        weights, winfo, _matrix = _compose_weights(cfg, reg, excess, trunc, rg, ts)
        out["target_weights"] = weights
        out["weights_info"] = winfo
        out["stages"]["target_weights"] = {"ok": True,
                                           "note": "回退默认 s1" if winfo.get("fallback") else f"在线策略 {len(winfo.get('online', []))} 个，状态 {winfo.get('current_regime')}"}
    except Exception as e:  # noqa: BLE001
        out["target_weights"] = {"s1": 1.0}
        out["weights_info"] = {"fallback": True, "warn": f"权重合成失败回退 s1：{e}"}
        out["stages"]["target_weights"] = {"ok": False, "note": f"权重合成失败，回退 s1：{e}"}
        out["markers"].append("WEIGHTS_FAILED")
        _alert("error", "weights", f"目标权重合成失败：{e}")

    # 6) 输出盘后信号（面向次日 T+1 开盘）
    try:
        prev_acc = L.latest_account(before=ds)
        holdings = L.get_positions(prev_acc["date"]) if prev_acc is not None else None
        sid_tag = "auto:" + "+".join(f"{k}={float(v):.2f}" for k, v in sorted(out["target_weights"].items()) if float(v) > 0) \
            if out["target_weights"] else "auto"
        meta_state: dict = {}
        sig = SIG.generate_signal(cfg, trunc, ts, scores=scores, holdings=holdings,
                                  strategy_id=sid_tag[:120], meta_state=meta_state)
        out["meta_filter"] = dict(meta_state or {})
        paths = SIG.write_signal(sig, cfg, ts)
        out["signal"] = {"n": int(len(sig)), "buys": int((sig["action"] == "买").sum()) if len(sig) else 0,
                         "sells": int((sig["action"] == "卖").sum()) if len(sig) else 0,
                         "holds": int((sig["action"] == "持有").sum()) if len(sig) else 0,
                         "csv": paths.get("csv"), "md": paths.get("md")}
        _mf = out["meta_filter"]
        _mf_note = ""
        if _mf.get("enabled"):
            if _mf.get("degraded"):
                if "META_FILTER_DEGRADED" not in out["markers"]:
                    out["markers"].append("META_FILTER_DEGRADED")
                _alert("warn", "meta_filter", f"{ds} 元标签滤波降级（保留原信号）：{_mf.get('reason', '')}")
            _mf_note = f"；元标签过滤买入 {_mf.get('n_filtered_buy', 0)} 条（阈值 {_mf.get('threshold')}）"
        out["stages"]["signal"] = {"ok": True,
                                   "note": f"{len(sig)} 条（买 {out['signal']['buys']} / 卖 {out['signal']['sells']}）{_mf_note}"}
        if len(sig) == 0:
            out["markers"].append("SIGNAL_EMPTY")
            _alert("warn", "signal", f"{ds} 盘后信号为空")
    except Exception as e:  # noqa: BLE001
        out["stages"]["signal"] = {"ok": False, "note": f"信号生成失败：{e}"}
        out["markers"].append("SIGNAL_FAILED")
        out["ok"] = False
        _alert("error", "signal", f"盘后信号生成失败：{e}")
        # 元标签开启但信号阶段整体失败：标记降级/告警，不阻断后续闭环节点
        try:
            _en = bool((((cfg.get("signal_engine") or {}).get("meta_label") or {}) or {}).get("enabled", False))
        except Exception:  # noqa: BLE001
            _en = False
        if not out.get("meta_filter"):
            out["meta_filter"] = {"enabled": _en, "degraded": _en,
                                  "reason": ("信号生成失败，元标签未执行，安全降级" if _en
                                             else "未启用（signal_engine.meta_label.enabled=false）")}
        if _en and "META_FILTER_DEGRADED" not in out["markers"]:
            out["markers"].append("META_FILTER_DEGRADED")
            _alert("warn", "meta_filter", f"{ds} 信号生成失败，元标签滤波降级")

    # 7) 虚拟账户按 T+1 开盘自动撮合（当日开盘价，用上一交易日盘后信号）
    try:
        res = BS.run_paper(cfg, d, date=ts, ledger=L)
        out["paper"] = res
        if res.get("error"):
            out["stages"]["paper"] = {"ok": False, "note": f"MISSED：{res.get('error')}"}
            out["markers"].append(f"MISSED:{ds}")
            _alert("error", "paper", f"{ds} 虚拟撮合失败，已记 MISSED：{res.get('error')}")
        elif res.get("skipped"):
            out["stages"]["paper"] = {"ok": True, "note": "已撮合过（幂等跳过）"}
        else:
            out["stages"]["paper"] = {"ok": True,
                                      "note": f"成交 {res.get('trades', 0)} 笔，持仓 {res.get('n_positions', 0)} 只，净值 {res.get('equity', float('nan')):.2f}"}
            if int(res.get("trades", 0) or 0) == 0:
                out["markers"].append("NO_TRADE")
    except Exception as e:  # noqa: BLE001
        out["stages"]["paper"] = {"ok": False, "note": f"撮合异常：{e}"}
        out["markers"].append("PAPER_FAILED")
        out["ok"] = False
        _alert("error", "paper", f"{ds} 虚拟撮合异常：{e}")

    # 7.5) 前向纸面测试统计判决（只做纸上判决/标记/告警，不做任何真实交易动作）
    try:
        fv_cfg = ((cfg.get("paper") or {}).get("forward_verdict") or {})
        expected: dict = {}
        if fv_cfg.get("expected_sharpe") is not None:
            expected["sharpe"] = float(fv_cfg["expected_sharpe"])
        if fv_cfg.get("expected_max_drawdown") is not None:
            expected["max_drawdown"] = float(fv_cfg["expected_max_drawdown"])
        eq_now = L.equity_series()
        verdict = FV.evaluate_forward_verdict(eq_now, expected=expected or None, cfg=cfg, as_of=ts)
        out["forward_verdict"] = verdict
        st = str(verdict.get("status", "insufficient"))
        out["stages"]["forward_verdict"] = {
            "ok": True,
            "note": f"前向判决 {st}（样本 {verdict.get('sample_days', 0)} 日）：{verdict.get('reason', '')}"[:300],
        }
        if st in ("review", "downgrade"):
            marker = "FORWARD_VERDICT_" + st.upper()
            if marker not in out["markers"]:
                out["markers"].append(marker)
            _alert("warn" if st == "review" else "error", "forward_verdict",
                   f"{ds} 前向判决 {st}：{verdict.get('reason', '')}")
    except Exception as e:  # noqa: BLE001
        out["forward_verdict"] = {"status": "error", "reason": str(e)}
        out["stages"]["forward_verdict"] = {"ok": False, "note": f"前向判决失败：{e}"}
        out["markers"].append("FORWARD_VERDICT_FAILED")
        _alert("error", "forward_verdict", f"{ds} 前向判决失败：{e}")

    # 漏跑检测：最近交易日若有未撮合且非当日 → 标 MISSED
    try:
        acc = L.equity_series()
        done = set(pd.DatetimeIndex(pd.to_datetime(acc["date"])).strftime("%Y-%m-%d")) if acc is not None and len(acc) else set()
        recent = [pd.Timestamp(x).strftime("%Y-%m-%d") for x in sorted(trunc["date"].unique())[-10:]]
        missing = [x for x in recent if x not in done and x != ds]
        if missing:
            out["markers"].append("MISSED_DAYS:" + ",".join(missing[-3:]))
            _alert("warn", "missed", f"近 10 个交易日存在未撮合日：{', '.join(missing)}")
    except Exception:  # noqa: BLE001
        pass
    for m in L.missed() if hasattr(L, "missed") else []:
        try:
            if str(m.get("date", m))[:10] == ds:
                out["markers"].append(f"MISSED_RECORD:{ds}")
        except Exception:  # noqa: BLE001
            pass

    # 8) 日报
    out["alerts"] = new_alerts
    if write_report:
        try:
            rp = _write_daily_report(cfg, out, L, trunc, ts)
            out["report_path"] = str(rp)
            out["stages"]["report"] = {"ok": True, "note": str(rp)}
        except Exception as e:  # noqa: BLE001
            out["stages"]["report"] = {"ok": False, "note": f"日报写入失败：{e}"}
            out["ok"] = False
    else:
        out["stages"]["report"] = {"ok": True, "note": "skipped"}
    return out


# ---------------------------------------------------------------------------
# weekly
# ---------------------------------------------------------------------------
def _revive_retired(cfg: dict, reg: StrategyRegistry, regime_label: str | None, ds: str) -> list[dict]:
    """复活处理：retired 且退役原因与回撤/状态失配相关、当前状态重新适用且冷却期（默认 20 自然日）已过的策略 → candidate。"""
    rows = reg.list(status="retired")
    out: list[dict] = []
    if len(rows) == 0:
        return out
    cooldown_days = int((cfg.get("lifecycle", {}) or {}).get("revive_cooldown_days", 20))
    for _, r in rows.iterrows():
        sid = str(r["strategy_id"])
        reason = str(r.get("retire_reason") or "")
        if not any(k in reason for k in ("回撤", "状态", "失配", "regime")):
            continue
        app = _applicable_set(r.to_dict())
        if regime_label and isinstance(app, set) and regime_label.lower() not in app:
            continue
        try:
            ev = reg.events(sid)
            last_ts = str(ev["ts"].iloc[-1]) if len(ev) else None
            if last_ts:
                age = abs((pd.Timestamp(ds) - pd.Timestamp(last_ts).normalize()).days)
                if age < cooldown_days:
                    out.append({"strategy_id": sid, "revived": False,
                                "reason": f"冷却期未满（{age}/{cooldown_days} 天）"})
                    continue
            LC.revive(reg, sid, reason=f"市场状态 {regime_label} 回归适用且冷却期已过，复检复活（{ds}）", actor="auto", cfg=cfg)
            out.append({"strategy_id": sid, "revived": True, "reason": f"retired → candidate（原退役原因：{reason}）"})
        except Exception as e:  # noqa: BLE001
            out.append({"strategy_id": sid, "revived": False, "reason": f"复活失败：{e}"})
    return out


def weekly_run(cfg: dict, date=None, offline: bool = False, dry_run: bool = False,
               daily: pd.DataFrame | None = None, n_candidates: int | None = None, seed: int | None = None,
               write_report: bool = True) -> dict:
    """每周：衰减/退役/复活处理 → 候选回测排队（T-21）→ 周报。"""
    out: dict = {"date": None, "dry_run": bool(dry_run), "stages": {}, "decay": pd.DataFrame(), "revive": [],
                 "research": {}, "consistency_audit": {}, "report_path": None, "alerts": [], "ok": True,
                 "real_data_audit": {}}
    if dry_run:
        out["stages"] = {st: {"ok": True, "note": "dry-run（未执行）"} for st in STAGES_WEEKLY}
        out["date"] = pd.Timestamp(date).strftime("%Y-%m-%d") if date is not None else None
        out["real_data_audit"] = {"status": "skipped_dry_run", "note": "dry-run（未执行真实数据覆盖审计）",
                                  "warnings": [], "warning_codes": []}
        return out
    d = _norm_daily(cfg, daily, offline)
    ts = _resolve_date(d, date)
    ds = ts.strftime("%Y-%m-%d")
    out["date"] = ds
    trunc = d[d["date"] <= ts].copy()
    new_alerts: list[dict] = []

    def _alert(level: str, category: str, msg: str) -> None:
        rec = AL.add_alert(cfg, level, category, msg, date=ds)
        new_alerts.append(rec)

    out["real_data_audit"] = _run_real_audit(cfg, end=ds, daily=d)

    reg = _get_registry(cfg)
    L = Ledger(cfg)
    excess, _ = _ledger_excess_by_strategy(cfg, L, trunc)
    rg = RD.load_regime(cfg)
    if len(rg) and "date" in rg.columns:
        rg = rg[pd.to_datetime(rg["date"]) <= ts]
    regime_label = str(rg["label"].iloc[-1]) if len(rg) and "label" in rg.columns else None

    # 1) 衰减/退役处理
    try:
        sids = LC.online_ids(reg) + list(reg.list(status="warning")["strategy_id"])
        series_by = {sid: {"excess": excess if len(excess) else None, "equity": None} for sid in sids}
        ev_df = LC.evaluate_all(reg, ds, series_by_strategy=series_by, cfg=cfg, actor="auto")
        out["decay"] = ev_df
        changed = ev_df[~ev_df["action"].isin(["none", "skip", "skip_evergreen"])] if len(ev_df) else ev_df
        out["stages"]["decay"] = {"ok": True, "note": f"体检 {len(ev_df)} 个策略，状态变更 {len(changed)} 个"}
        for _, r in changed.iterrows():
            _alert("warn", "lifecycle", f"{r['strategy_id']}: {r['from']} → {r['to']}（{r['reason']}）")
    except Exception as e:  # noqa: BLE001
        out["stages"]["decay"] = {"ok": False, "note": f"衰减体检失败：{e}"}
        _alert("error", "lifecycle", f"每周衰减体检失败：{e}")

    # 2) 复活处理
    try:
        rv = _revive_retired(cfg, reg, regime_label, ds)
        out["revive"] = rv
        n_rev = sum(1 for x in rv if x.get("revived"))
        out["stages"]["revive"] = {"ok": True, "note": f"候选检查 {len(rv)} 个，复活 {n_rev} 个"}
        for x in rv:
            if x.get("revived"):
                _alert("warn", "lifecycle", f"{x['strategy_id']} 复活：{x['reason']}")
    except Exception as e:  # noqa: BLE001
        out["stages"]["revive"] = {"ok": False, "note": f"复活处理失败：{e}"}
        _alert("error", "lifecycle", f"复活处理失败：{e}")

    # 3) 候选回测排队（T-21 自动研究流水线 · 周度挖掘）
    try:
        P = _load_pipeline()
        r = P.run_weekly(cfg, daily=d, offline=offline, n_candidates=n_candidates, seed=seed, now=ts)
        out["research"] = {"week": r.get("week"), "quota_left": r.get("quota_left"), "n_candidates": r.get("n_candidates"),
                           "stopped_reason": r.get("stopped_reason"), "log_path": r.get("log_path"),
                           "results": r.get("results").to_dict("records") if isinstance(r.get("results"), pd.DataFrame) and len(r.get("results")) else []}
        out["stages"]["research_queue"] = {"ok": True,
                                           "note": f"候选 {r.get('n_candidates', 0)} 个"
                                                   + (f"；停止：{r.get('stopped_reason')}" if r.get("stopped_reason") else "")}
        if r.get("stopped_reason"):
            _alert("info", "research", f"研究队列停止：{r.get('stopped_reason')}")
    except Exception as e:  # noqa: BLE001
        out["stages"]["research_queue"] = {"ok": False, "note": f"研究流水线失败：{e}"}
        _alert("error", "research", f"每周候选回测排队失败：{e}")

    # 3.5) 可选：回测-模拟盘一致性审计（默认关闭；失败/无数据安全降级，不阻断周报）
    try:
        ca_cfg = ((cfg.get("paper") or {}).get("consistency_audit") or {})
        enabled = bool(ca_cfg.get("enabled", False))
        if not enabled:
            out["consistency_audit"] = {"ran": False, "reason": "disabled"}
            out["stages"]["consistency_audit"] = {"ok": True, "note": "未启用（paper.consistency_audit.enabled=true 可开启）"}
        else:
            sig_dates = [x for x in SIG.list_signal_dates(cfg) if str(x) <= ds][-5:]
            frames = []
            for sd in sig_dates:
                sdf = SIG.load_signal(cfg, sd)
                if sdf is not None and len(sdf):
                    frames.append(sdf)
            if not frames:
                out["consistency_audit"] = {"ran": False, "reason": "no_signals"}
                out["stages"]["consistency_audit"] = {"ok": True, "note": "无盘后信号文件，跳过一致性审计"}
            else:
                signals = pd.concat(frames, ignore_index=True)
                report = CA.audit_consistency(cfg, trunc, signals)
                rdir = RC.report_dir(cfg)
                paths = CA.write_consistency_report(report, rdir / f"consistency_{ds}")
                summary = {k: report.get(k) for k in ("consistent", "defect_count", "n_fills_backtest",
                                                      "n_fills_paper", "n_rejects_backtest", "n_rejects_paper")}
                summary.update({"ran": True, "report_json": paths["json"], "report_md": paths["md"]})
                out["consistency_audit"] = summary
                ok_ca = bool(report.get("consistent"))
                out["stages"]["consistency_audit"] = {
                    "ok": ok_ca,
                    "note": f"一致性审计{'通过' if ok_ca else '发现工程缺陷'}：差异 {report.get('defect_count', 0)} 项，报告 {paths['json']}",
                }
                if not ok_ca:
                    _alert("error", "consistency_audit",
                           f"{ds} 回测-模拟盘一致性审计发现 {report.get('defect_count', 0)} 项差异")
    except Exception as e:  # noqa: BLE001
        out["consistency_audit"] = {"ran": False, "reason": f"error: {e}"}
        out["stages"]["consistency_audit"] = {"ok": True, "note": f"一致性审计跳过/失败：{e}"}
        _alert("warn", "consistency_audit", f"{ds} 一致性审计跳过/失败：{e}")

    # 4) 周报
    try:
        rdir = RC.report_dir(cfg)
        rdir.mkdir(parents=True, exist_ok=True)
        rp = rdir / f"weekly_{ds}.md"
        wr = RC.build_weekly_report(cfg, ledger=L, daily=d, week_end=ds, out_path=rp, offline=offline)
        out["report_path"] = wr.get("path") or str(rp)
        # 把前向一致性审计摘要追加进周报（不修改 reconcile 既有行为）
        ca = out.get("consistency_audit") or {}
        if ca is not None:
            try:
                txt = Path(out["report_path"]).read_text(encoding="utf-8")
                if "## 回测-模拟盘一致性审计" not in txt:
                    sec = ["", "## 回测-模拟盘一致性审计", ""]
                    if ca.get("ran"):
                        sec.append(f"- 结论：{'一致（通过）' if ca.get('consistent') else '发现不一致（工程缺陷）'}；差异 {ca.get('defect_count', 0)} 项")
                        sec.append(f"- 回测成交 {ca.get('n_fills_backtest', 0)} 笔 / 模拟成交 {ca.get('n_fills_paper', 0)} 笔；"
                                   f"拒绝 {ca.get('n_rejects_backtest', 0)} / {ca.get('n_rejects_paper', 0)} 笔")
                        sec.append(f"- 报告：{ca.get('report_md', '—')}")
                    else:
                        sec.append(f"- 未运行：{ca.get('reason', '—')}")
                    sec.append("")
                    Path(out["report_path"]).write_text(txt.rstrip() + "\n" + "\n".join(sec), encoding="utf-8")
            except Exception:  # noqa: BLE001
                pass
        try:
            txt = Path(out["report_path"]).read_text(encoding="utf-8")
            if "## 真实数据覆盖审计" not in txt:
                sec = _real_audit_md(out.get("real_data_audit")).rstrip()
                Path(out["report_path"]).write_text(txt.rstrip() + "\n\n" + sec + "\n", encoding="utf-8")
        except Exception:  # noqa: BLE001 审计片段追加失败不影响周报
            pass
        out["stages"]["weekly_report"] = {"ok": True, "note": out["report_path"]}
    except Exception as e:  # noqa: BLE001
        out["stages"]["weekly_report"] = {"ok": False, "note": f"周报失败：{e}"}
        _alert("error", "report", f"周报生成失败：{e}")

    out["alerts"] = new_alerts
    out["ok"] = all(s.get("ok", True) for s in out["stages"].values())
    return out


# ---------------------------------------------------------------------------
# monthly
# ---------------------------------------------------------------------------
def model_retrain_check(cfg: dict, daily: pd.DataFrame, date=None, horizon: int = 5, step: int = 60) -> dict:
    """模型滚动重训校验：在最近数据上做一次 walk-forward 重训（严格滚动，无未来函数），
    输出 OOS 预测的 RankIC 均值、正 IC 比例，并给出是否需要重训的建议。失败时安全降级（不中断月度流程）。"""
    out: dict = {"checked": False, "ok": False, "reason": "", "mean_ic": None, "ic_positive_ratio": None,
                 "n_pred_rows": 0, "action": "skip"}
    try:
        from .model import lgbm as LG
        res = LG.walk_forward_train(daily, horizon=horizon, step=step, return_info=True)
        pred, info = res if isinstance(res, tuple) else (res, {})
        pred = pd.DataFrame(pred)
        out["n_pred_rows"] = int(len(pred))
        if len(pred) == 0:
            out["reason"] = "预测为空（数据长度不足）"
            return out
        pred = pred.copy()
        pred["date"] = pd.to_datetime(pred["date"]).dt.normalize()
        pred["code"] = pred["code"].astype(str).str.zfill(6)
        d = daily.copy()
        d["date"] = pd.to_datetime(d["date"]).dt.normalize()
        d["code"] = d["code"].astype(str).str.zfill(6)
        cw = d.pivot_table(index="date", columns="code", values="close", aggfunc="last").sort_index()
        fwd = cw.shift(-horizon) / cw - 1.0
        ics = []
        for dt, g in pred.groupby("date"):
            if dt not in fwd.index:
                continue
            y = fwd.loc[dt].dropna()
            s = g.set_index("code")["score"]
            common = s.index.intersection(y.index)
            if len(common) >= 8:
                c = float(s.loc[common].corr(y.loc[common], method="spearman"))
                if np.isfinite(c):
                    ics.append(c)
        if not ics:
            out["reason"] = "有效 IC 样本不足"
            return out
        ics_s = pd.Series(ics)
        out.update({"checked": True, "ok": True, "mean_ic": float(ics_s.mean()),
                    "ic_positive_ratio": float((ics_s > 0).mean()), "n_ic_periods": int(len(ics_s))})
        out["action"] = "retrain" if out["mean_ic"] < 0 or out["ic_positive_ratio"] < 0.5 else "keep"
        out["reason"] = f"walk-forward OOS 均值 IC={out['mean_ic']:.4f}，正 IC 比例={out['ic_positive_ratio']:.2%} → {out['action']}"
    except Exception as e:  # noqa: BLE001
        out["reason"] = f"滚动重训校验跳过/失败：{e}"
    return out


def monthly_run(cfg: dict, date=None, offline: bool = False, dry_run: bool = False,
                daily: pd.DataFrame | None = None, write_report: bool = True, run_model_check: bool = True) -> dict:
    """每月：触发 T-21 月度挖掘与评审 → 模型滚动重训校验 → 月报。"""
    out: dict = {"date": None, "dry_run": bool(dry_run), "stages": {}, "research_weekly": {}, "research_monthly": {},
                 "model_check": {}, "report_path": None, "alerts": [], "ok": True, "real_data_audit": {}}
    if dry_run:
        out["stages"] = {st: {"ok": True, "note": "dry-run（未执行）"} for st in STAGES_MONTHLY}
        out["date"] = pd.Timestamp(date).strftime("%Y-%m-%d") if date is not None else None
        out["real_data_audit"] = {"status": "skipped_dry_run", "note": "dry-run（未执行真实数据覆盖审计）",
                                  "warnings": [], "warning_codes": []}
        return out
    d = _norm_daily(cfg, daily, offline)
    ts = _resolve_date(d, date)
    ds = ts.strftime("%Y-%m-%d")
    out["date"] = ds
    trunc = d[d["date"] <= ts].copy()
    new_alerts: list[dict] = []

    def _alert(level: str, category: str, msg: str) -> None:
        rec = AL.add_alert(cfg, level, category, msg, date=ds)
        new_alerts.append(rec)

    out["real_data_audit"] = _run_real_audit(cfg, end=ds, daily=d)

    # 1) 触发 T-21 月度挖掘与评审（先跑一轮周度挖掘，再做月度晋级评审）
    try:
        P = _load_pipeline()
        rw = P.run_weekly(cfg, daily=d, offline=offline, now=ts)
        out["research_weekly"] = {"week": rw.get("week"), "n_candidates": rw.get("n_candidates"),
                                  "stopped_reason": rw.get("stopped_reason")}
        rm = P.run_monthly(cfg, now=ts)
        out["research_monthly"] = {"month": rm.get("month"), "quota_before": rm.get("quota_before"),
                                   "promoted": rm.get("promoted"), "pending": rm.get("pending"),
                                   "rows": rm.get("rows").to_dict("records") if isinstance(rm.get("rows"), pd.DataFrame) and len(rm.get("rows")) else []}
        out["stages"]["research_monthly"] = {"ok": True,
                                             "note": f"周度挖掘 {rw.get('n_candidates', 0)} 个候选；月度评审待评审 {rm.get('pending', 0)}，晋级 {rm.get('promoted', 0)}"}
        if rm.get("promoted"):
            _alert("info", "research", f"月度晋级 {rm.get('promoted')} 个策略进入 paper 观察")
    except Exception as e:  # noqa: BLE001
        out["stages"]["research_monthly"] = {"ok": False, "note": f"月度挖掘/评审失败：{e}"}
        _alert("error", "research", f"月度挖掘/评审失败：{e}")

    # 2) 模型滚动重训校验
    try:
        if run_model_check:
            mc = model_retrain_check(cfg, trunc, date=ts)
        else:
            mc = {"checked": False, "ok": True, "action": "skip", "reason": "已配置跳过"}
        out["model_check"] = mc
        out["stages"]["model_retrain_check"] = {"ok": bool(mc.get("ok", False)), "note": mc.get("reason", "")}
        if mc.get("action") == "retrain":
            _alert("warn", "model", f"模型滚动重训校验建议重训：{mc.get('reason')}")
    except Exception as e:  # noqa: BLE001
        out["model_check"] = {"checked": False, "ok": False, "reason": str(e), "action": "skip"}
        out["stages"]["model_retrain_check"] = {"ok": False, "note": f"模型校验异常：{e}"}
        _alert("warn", "model", f"模型滚动重训校验异常：{e}")

    # 3) 月报
    try:
        L = Ledger(cfg)
        rdir = RC.report_dir(cfg)
        rdir.mkdir(parents=True, exist_ok=True)
        rp = rdir / f"monthly_{ds}.md"
        mr = RC.build_monthly_report(cfg, ledger=L, daily=d, month_end=ds, out_path=rp, offline=offline)
        out["report_path"] = mr.get("path") or str(rp)
        try:
            txt = Path(out["report_path"]).read_text(encoding="utf-8")
            if "## 真实数据覆盖审计" not in txt:
                sec = _real_audit_md(out.get("real_data_audit")).rstrip()
                Path(out["report_path"]).write_text(txt.rstrip() + "\n\n" + sec + "\n", encoding="utf-8")
        except Exception:  # noqa: BLE001 审计片段追加失败不影响月报
            pass
        out["stages"]["monthly_report"] = {"ok": True, "note": out["report_path"]}
    except Exception as e:  # noqa: BLE001
        out["stages"]["monthly_report"] = {"ok": False, "note": f"月报失败：{e}"}
        _alert("error", "report", f"月报生成失败：{e}")

    out["alerts"] = new_alerts
    out["ok"] = all(s.get("ok", True) for s in out["stages"].values())
    return out


# ---------------------------------------------------------------------------
# CLI: liang auto daily|weekly|monthly
# ---------------------------------------------------------------------------
def cmd_auto(args) -> int:
    cfg = args.cfg
    offline = bool(getattr(args, "offline", False))
    dry = bool(getattr(args, "dry_run", False))
    date = getattr(args, "date", None)
    sub = getattr(args, "action", None) or getattr(args, "auto_cmd", None) or getattr(args, "cmd", None)
    if sub is None:
        for k in ("daily", "weekly", "monthly"):
            if bool(getattr(args, k, False)):
                sub = k
                break
    if sub is None:
        sub = "daily"
    if sub == "weekly":
        res = weekly_run(cfg, date=date, offline=offline, dry_run=dry)
    elif sub == "monthly":
        res = monthly_run(cfg, date=date, offline=offline, dry_run=dry)
    else:
        res = daily_run(cfg, date=date, offline=offline, dry_run=dry)
    tag = "（dry-run）" if dry else ""
    print(f"[auto {sub}{tag}] 日期 {res.get('date')}：{'成功' if res.get('ok', True) else '存在异常'}")
    for st, info in (res.get("stages") or {}).items():
        print(f"  - {st}: {'OK' if info.get('ok', True) else 'FAIL'} — {info.get('note', '')}")
    if sub == "daily" and not dry:
        sg = res.get("signal") or {}
        pp = res.get("paper") or {}
        print(f"  信号 {sg.get('n', 0)} 条（买 {sg.get('buys', 0)}/卖 {sg.get('sells', 0)}）；"
              f"撮合：{'跳过' if pp.get('skipped') else ('MISSED ' + str(pp.get('error')) if pp.get('error') else str(pp.get('trades', 0)) + ' 笔')}")
        pu = res.get("pit_universe") or {}
        if pu.get("enabled"):
            print(f"  PIT 股票池：快照 {pu.get('snapshot_date')}，成分 {pu.get('universe_n', 0)} 只，"
                  f"可交易 {pu.get('tradable_n', 0)} 只")
        elif pu:
            print(f"  ⚠ PIT 股票池不可用（{pu.get('status')}）：{'；'.join(pu.get('warnings') or [])}")
        if res.get("markers"):
            print("  标记：" + ", ".join(res["markers"]))
        if res.get("report_path"):
            print(f"  日报：{res['report_path']}")
    if sub == "weekly" and not dry:
        r = res.get("research") or {}
        print(f"  候选回测排队：{r.get('n_candidates', 0)} 个（配额剩余 {r.get('quota_left')}）")
        if res.get("report_path"):
            print(f"  周报：{res['report_path']}")
    if sub == "monthly" and not dry:
        print(f"  模型滚动重训校验：{(res.get('model_check') or {}).get('reason', '')}")
        if res.get("report_path"):
            print(f"  月报：{res['report_path']}")
    for a in res.get("alerts") or []:
        if a.get("level") in ("warn", "error"):
            print(f"  ⚠ [{a['level']}] {a['category']}: {a['message']}")
    return 0 if res.get("ok", True) else 1