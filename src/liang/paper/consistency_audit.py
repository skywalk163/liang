"""回测-模拟盘逐笔一致性审计（T-1227）。

用同一组盘后信号，分别驱动：
- 回测引擎 `BacktestEngine.run(signal_fn=...)`（T+1 开盘成交、成本/滑点/规则）
- 虚拟撮合 `paper.broker_sim.run_paper(signal_df=...)`（隔离临时账本）
逐笔对比成交价格、数量、费用、滑点以及拒绝/跳过原因。

设计原则：
- 纯虚拟资金、不联网、不接实盘/券商；只在临时目录写临时账本，不污染生产 outputs/ledger；
- 任何不一致都视为工程缺陷并输出明细（``consistent=False``、``defects`` 列表）；
- 默认严格容差；容差可配置，但报告会记录所用容差；
- 输出全部 JSON 可序列化。
"""
from __future__ import annotations

import copy
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ..backtest.engine import BacktestEngine
from ..data import store as _store
from ..paper import broker_sim as BS
from ..paper import signals as SIG
from ..paper.ledger import Ledger
from ..strategies import baselines as B


def _norm_daily(daily: pd.DataFrame) -> pd.DataFrame:
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d["code"] = d["code"].astype(str).str.zfill(6)
    return d


def _norm_sig_df(sig: pd.DataFrame, default_strategy: str = "s1") -> pd.DataFrame:
    s = sig.copy()
    if len(s) == 0:
        return pd.DataFrame(columns=list(SIG.SIGNAL_COLS))
    s["code"] = s["code"].astype(str).str.zfill(6)
    s["action"] = s["action"].astype(str)
    if "target_weight" not in s.columns:
        s["target_weight"] = 0.0
    s["target_weight"] = pd.to_numeric(s["target_weight"], errors="coerce").fillna(0.0)
    if "holding_type" not in s.columns:
        s["holding_type"] = "swing"
    s["holding_type"] = s["holding_type"].fillna("swing").astype(str)
    if "strategy_id" not in s.columns:
        s["strategy_id"] = default_strategy
    s["strategy_id"] = s["strategy_id"].fillna(default_strategy).astype(str)
    if "score" not in s.columns:
        s["score"] = 0.0
    s["score"] = pd.to_numeric(s["score"], errors="coerce").fillna(0.0)
    return s


def _signals_by_date(signals: pd.DataFrame | Mapping) -> dict[pd.Timestamp, pd.DataFrame]:
    """把信号规范为 {信号日 Timestamp: 信号 DataFrame}。"""
    out: dict[pd.Timestamp, pd.DataFrame] = {}
    if isinstance(signals, Mapping):
        for k, v in signals.items():
            if isinstance(v, pd.DataFrame) and len(v):
                out[pd.Timestamp(k).normalize()] = _norm_sig_df(v)
        return out
    if not isinstance(signals, pd.DataFrame) or len(signals) == 0:
        return out
    if "date" not in signals.columns:
        raise ValueError("signals 缺少 date 列；或传入 {date: DataFrame} 映射")
    s = signals.copy()
    s["date"] = pd.to_datetime(s["date"]).dt.normalize()
    for dt, g in s.groupby("date", sort=True):
        out[pd.Timestamp(dt).normalize()] = _norm_sig_df(g.drop(columns=["date"]))
    return out


def _trade_frames(daily_adj: pd.DataFrame, trades: pd.DataFrame, source: str) -> list[dict]:
    """把成交明细转成统一审计记录，并补充原始开盘价与滑点(bp)。"""
    if trades is None or len(trades) == 0:
        return []
    op_map = {}
    for _, r in daily_adj.iterrows():
        ds = pd.Timestamp(r["date"]).strftime("%Y-%m-%d")
        code = str(r["code"]).zfill(6)
        try:
            op = float(r["open"])
        except (TypeError, ValueError):
            op = float("nan")
        op_map[(ds, code)] = op
    out: list[dict] = []
    for _, r in trades.iterrows():
        ds = pd.Timestamp(r["date"]).strftime("%Y-%m-%d") if not isinstance(r["date"], str) else str(r["date"])[:10]
        code = str(r["code"]).zfill(6)
        side = str(r["side"]).lower()
        px = _py(r.get("price", float("nan")))
        raw_open = _py(op_map.get((ds, code), float("nan")))
        slip = float("nan")
        if np.isfinite(raw_open) and raw_open > 0 and np.isfinite(px):
            slip = (px / raw_open - 1.0) * 1e4 if side == "buy" else (1.0 - px / raw_open) * 1e4
        reason = str(r.get("reason", "") or "")
        # 成交原因做语义归一：回测 signal / 模拟 signal_buy / signal_sell 都属正常信号成交
        reason_norm = "signal" if reason in ("signal", "signal_buy", "signal_sell") else reason
        out.append({
            "date": ds, "code": code, "side": side, "status": "filled", "source": source,
            "price": px, "shares": int(r.get("shares", 0) or 0), "amount": _py(r.get("amount", float("nan"))),
            "fees": _py(r.get("fees", float("nan"))), "slippage_bp": _py(slip),
            "raw_open": raw_open, "reason": reason_norm,
        })
    return out


def _norm_rejects(audit: list[dict] | None, source: str) -> list[dict]:
    out: list[dict] = []
    for r in audit or []:
        if str(r.get("status", "rejected")) != "rejected":
            continue
        ds = str(r.get("date", ""))[:10]
        out.append({
            "date": ds, "code": str(r.get("code", "")).zfill(6), "side": str(r.get("side", "")).lower(),
            "status": "rejected", "source": source, "reason": str(r.get("reason", "")),
        })
    return out


def _py(v: Any) -> Any:
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        f = float(v)
        return f if np.isfinite(f) else float("nan")
    if isinstance(v, float):
        return v if np.isfinite(v) else float("nan")
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def _num_close(a: Any, b: Any, tol: float) -> bool:
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return a == b
    if not np.isfinite(fa) and not np.isfinite(fb):
        return True
    if not np.isfinite(fa) or not np.isfinite(fb):
        return False
    return abs(fa - fb) <= tol


def _outcome_record(key: dict, fills: list[dict], rejects: list[dict]) -> Any:
    """用于差异报告的简洁结果表示。"""
    if fills:
        f = fills[0]
        return {"status": "filled", "price": f["price"], "shares": f["shares"],
                "fees": f["fees"], "slippage_bp": f["slippage_bp"], "reason": f["reason"]}
    if rejects:
        return {"status": "rejected", "reasons": sorted({r["reason"] for r in rejects})}
    return None


def audit_consistency(
    cfg: Mapping,
    daily: pd.DataFrame,
    signals: pd.DataFrame | Mapping,
    *,
    start: str | None = None,
    end: str | None = None,
    initial_cash: float | None = None,
    strategy_id: str = "s1",
    price_tol: float = 1e-6,
    shares_tol: float = 0.0,
    fees_tol: float = 1e-4,
    slippage_tol_bp: float = 1e-4,
    workdir: str | Path | None = None,
) -> dict[str, Any]:
    """用同一组信号跑回测引擎与虚拟撮合，并逐笔对账。

    参数：
      cfg: 配置 dict（不会修改调用方 dict，内部深拷贝并把模拟盘账本指向临时目录）
      daily: 日线行情（至少包含 date/open/close/volume/pre_close；缺失列由引擎/模拟盘按既有逻辑处理）
      signals: 含 date/code/action/target_weight/holding_type/... 的信号长表，或 {date: DataFrame} 映射
      start/end: 可选的信号日期过滤范围（含端点）
      workdir: 临时审计目录；缺省自动创建并在结束后清理

    返回报告 dict：``consistent``、``defects``（差异列表）、``n_fills_*``、``n_rejects_*``、
    tolerances、max_diff 等；``consistent=False`` 表示发现工程缺陷。
    """
    cfg = copy.deepcopy(dict(cfg))
    d = _norm_daily(daily)
    sig_map = _signals_by_date(signals)
    if start:
        st = pd.Timestamp(start).normalize()
        sig_map = {k: v for k, v in sig_map.items() if k >= st}
    if end:
        en = pd.Timestamp(end).normalize()
        sig_map = {k: v for k, v in sig_map.items() if k <= en}
    dates = sorted(pd.DatetimeIndex(d["date"].unique()).normalize())
    date_set = set(dates)
    sig_map = {k: v for k, v in sorted(sig_map.items()) if k in date_set}
    # 每个信号日对应的执行日 = 下一交易日
    exec_plan: list[tuple[pd.Timestamp, pd.Timestamp, pd.DataFrame]] = []
    for sd in sorted(sig_map):
        nxt = [x for x in dates if x > sd]
        if nxt:
            exec_plan.append((sd, nxt[0], sig_map[sd]))
    tolerances = {"price_abs": float(price_tol), "shares_abs": float(shares_tol),
                  "fees_abs": float(fees_tol), "slippage_bp_abs": float(slippage_tol_bp)}
    base_report: dict[str, Any] = {
        "consistent": True, "defects": [], "defect_count": 0, "n_keys": 0,
        "n_fills_backtest": 0, "n_fills_paper": 0, "n_rejects_backtest": 0, "n_rejects_paper": 0,
        "max_price_diff": 0.0, "max_shares_diff": 0.0, "max_fees_diff": 0.0, "max_slippage_diff_bp": 0.0,
        "tolerances": tolerances, "signal_dates": [x.strftime("%Y-%m-%d") for x in sorted(sig_map)],
        "exec_dates": [x[1].strftime("%Y-%m-%d") for x in exec_plan],
        "start": dates[0].strftime("%Y-%m-%d") if dates else None,
        "end": dates[-1].strftime("%Y-%m-%d") if dates else None,
        "compliance": "纯虚拟资金研究审计，不接实盘/券商、不产生真实委托、不构成投资建议",
    }
    if not exec_plan:
        base_report["note"] = "无可用信号或执行交易日，未产生成交"
        return base_report

    daily_adj = _store.apply_adj_prices(d.copy())
    init_cash = float(initial_cash if initial_cash is not None
                      else ((cfg.get("paper") or {}).get("initial_cash")
                            or (cfg.get("backtest") or {}).get("initial_cash", 80000)))
    own_tmp = workdir is None
    if own_tmp:
        tmp = tempfile.mkdtemp(prefix="liang_consist_")
    else:
        tmp = str(Path(workdir))
        Path(tmp).mkdir(parents=True, exist_ok=True)
    try:
        # ---------------- 回测引擎（信号回放） ----------------
        cfg_bt = copy.deepcopy(cfg)
        cfg_bt.setdefault("backtest", {})["initial_cash"] = init_cash
        pool = B._pool_or_default(cfg_bt, d)
        eng = BacktestEngine(cfg_bt, d, pool=pool, benchmark=None)
        bt_rej: list[dict] = []

        def _sig_fn(ts):
            return sig_map.get(pd.Timestamp(ts).normalize(), pd.DataFrame(columns=SIG.SIGNAL_COLS))

        bt_start = exec_plan[0][0].strftime("%Y-%m-%d")
        bt_end = exec_plan[-1][1].strftime("%Y-%m-%d")
        bt_res = eng.run(score_fn=None, signal_fn=_sig_fn, start=bt_start, end=bt_end,
                         initial_cash=init_cash, strategy_id=strategy_id,
                         risk_overlay=False, audit_log=bt_rej)
        bt_fills = _trade_frames(daily_adj, bt_res.trades, "backtest")
        bt_rejects = _norm_rejects(bt_rej, "backtest")

        # ---------------- 虚拟撮合（隔离临时账本） ----------------
        cfg_p = copy.deepcopy(cfg)
        cfg_p["_root"] = tmp
        cfg_p.setdefault("paper", {})["initial_cash"] = init_cash
        cfg_p["paper"]["ledger"] = "data/paper/ledger.duckdb"
        paper_rej: list[dict] = []
        paper_fills_raw: list[pd.DataFrame] = []
        L = Ledger(cfg_p)
        try:
            for sd, ed, sig_df in exec_plan:
                trunc = d[d["date"] <= ed].copy()
                BS.run_paper(cfg_p, trunc, date=ed, ledger=L, signal_df=sig_df,
                             auto_signal=False, strategy_id=strategy_id,
                             initial_cash=init_cash, audit=paper_rej)
                tr = L.trades(ed)
                if len(tr):
                    paper_fills_raw.append(tr.copy())
        finally:
            L.close()
        paper_trades = pd.concat(paper_fills_raw, ignore_index=True) if paper_fills_raw else pd.DataFrame()
        paper_fills = _trade_frames(daily_adj, paper_trades, "paper")
        paper_rejects = _norm_rejects(paper_rej, "paper")
    finally:
        if own_tmp:
            shutil.rmtree(tmp, ignore_errors=True)

    # ---------------- 逐笔对账 ----------------
    def _key(r: dict) -> tuple[str, str, str]:
        return (str(r["date"])[:10], str(r["code"]).zfill(6), str(r["side"]).lower())

    def _index(records: list[dict]):
        idx: dict[tuple[str, str, str], dict[str, list[dict]]] = {}
        for r in records:
            idx.setdefault(_key(r), {"fills": [], "rejects": []})
        for r in records:
            k = _key(r)
            if r.get("status") == "filled":
                idx[k]["fills"].append(r)
            else:
                idx[k]["rejects"].append(r)
        for k in idx:
            idx[k]["fills"].sort(key=lambda x: (int(x.get("shares", 0)), float(x.get("price", 0.0))))
            idx[k]["rejects"].sort(key=lambda x: str(x.get("reason", "")))
        return idx

    bt_idx = _index(bt_fills + bt_rejects)
    p_idx = _index(paper_fills + paper_rejects)
    keys = sorted(set(bt_idx) | set(p_idx))
    diffs: list[dict] = []
    max_px = max_sh = max_fee = max_slip = 0.0

    def _add_diff(key, field, bt_val, p_val, note=""):
        diffs.append({
            "key": {"date": key[0], "code": key[1], "side": key[2]},
            "field": field, "backtest": _py(bt_val), "paper": _py(p_val),
            "defect": True, "note": note,
        })

    for k in keys:
        b = bt_idx.get(k, {"fills": [], "rejects": []})
        p = p_idx.get(k, {"fills": [], "rejects": []})
        bf, pf = b["fills"], p["fills"]
        br, pr = b["rejects"], p["rejects"]
        if bf and pf:
            if len(bf) != len(pf):
                _add_diff(k, "fill_count", len(bf), len(pf), "同一键成交笔数不一致")
            for i in range(min(len(bf), len(pf))):
                x, y = bf[i], pf[i]
                dp = abs(float(x["price"]) - float(y["price"])) if np.isfinite(x["price"]) and np.isfinite(y["price"]) else 0.0
                ds = abs(float(x["shares"]) - float(y["shares"]))
                dfee = abs(float(x["fees"]) - float(y["fees"])) if np.isfinite(x["fees"]) and np.isfinite(y["fees"]) else 0.0
                dsl = abs(float(x["slippage_bp"]) - float(y["slippage_bp"])) if np.isfinite(x["slippage_bp"]) and np.isfinite(y["slippage_bp"]) else 0.0
                max_px, max_sh = max(max_px, dp), max(max_sh, ds)
                max_fee, max_slip = max(max_fee, dfee), max(max_slip, dsl)
                if not _num_close(x["price"], y["price"], price_tol):
                    _add_diff(k, "price", x["price"], y["price"], f"成交价不一致（差异 {dp:.6g}）")
                if not _num_close(x["shares"], y["shares"], shares_tol):
                    _add_diff(k, "shares", x["shares"], y["shares"], f"成交数量不一致（差异 {ds:.6g}）")
                if not _num_close(x["fees"], y["fees"], fees_tol):
                    _add_diff(k, "fees", x["fees"], y["fees"], f"费用不一致（差异 {dfee:.6g}）")
                if not _num_close(x["slippage_bp"], y["slippage_bp"], slippage_tol_bp):
                    _add_diff(k, "slippage_bp", x["slippage_bp"], y["slippage_bp"], f"滑点不一致（差异 {dsl:.6g}bp）")
                if str(x.get("reason", "")) != str(y.get("reason", "")):
                    _add_diff(k, "fill_reason", x.get("reason"), y.get("reason"), "成交原因分类不一致")
        elif bf or pf:
            # 一边成交、另一边拒绝或缺失：逐笔结果不一致，工程缺陷
            _add_diff(k, "outcome", _outcome_record(k, bf, br), _outcome_record(k, pf, pr),
                      "同一信号一边成交而另一边拒绝/缺失")
        else:
            # 两边都未成交：比较拒绝原因（排序去重）
            b_reasons = sorted({str(r.get("reason", "")) for r in br})
            p_reasons = sorted({str(r.get("reason", "")) for r in pr})
            if b_reasons != p_reasons:
                if not b_reasons or not p_reasons:
                    _add_diff(k, "reject_presence", b_reasons, p_reasons, "一边记录了拒绝原因，另一边缺失")
                else:
                    _add_diff(k, "reject_reason", b_reasons, p_reasons, "拒绝原因不一致")

    report = dict(base_report)
    report.update({
        "consistent": len(diffs) == 0,
        "defects": diffs,
        "defect_count": len(diffs),
        "n_keys": len(keys),
        "n_fills_backtest": len(bt_fills),
        "n_fills_paper": len(paper_fills),
        "n_rejects_backtest": len(bt_rejects),
        "n_rejects_paper": len(paper_rejects),
        "max_price_diff": float(max_px),
        "max_shares_diff": float(max_sh),
        "max_fees_diff": float(max_fee),
        "max_slippage_diff_bp": float(max_slip),
    })
    return report


def format_consistency_report(report: Mapping[str, Any]) -> str:
    """生成 Markdown 审计报告（周报/文档/人工检查复用）。"""
    ok = bool(report.get("consistent"))
    lines = [
        "# 回测-模拟盘一致性审计报告", "",
        f"- 结论：{'一致（通过）' if ok else '发现不一致（工程缺陷）'}",
        f"- 区间：{report.get('start', '—')} ~ {report.get('end', '—')}；信号日 {len(report.get('signal_dates') or [])} 个；执行日 {len(report.get('exec_dates') or [])} 个",
        f"- 回测成交 {report.get('n_fills_backtest', 0)} 笔 / 拒绝 {report.get('n_rejects_backtest', 0)} 笔；"
        f"模拟成交 {report.get('n_fills_paper', 0)} 笔 / 拒绝 {report.get('n_rejects_paper', 0)} 笔",
        f"- 最大差异：价格 {report.get('max_price_diff', 0.0):.6g}，数量 {report.get('max_shares_diff', 0.0):.6g}，"
        f"费用 {report.get('max_fees_diff', 0.0):.6g}，滑点 {report.get('max_slippage_diff_bp', 0.0):.6g}bp",
        f"- 差异/缺陷数：{report.get('defect_count', len(report.get('defects') or []))}", "",
    ]
    diffs = report.get("defects") or []
    if diffs:
        lines += ["## 差异明细", "", "| 日期 | 代码 | 方向 | 字段 | 回测 | 模拟 | 说明 |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for d in diffs:
            k = d.get("key") or {}
            lines.append(f"| {k.get('date')} | {k.get('code')} | {k.get('side')} | {d.get('field')} | "
                         f"{d.get('backtest')} | {d.get('paper')} | {d.get('note', '')} |")
        lines.append("")
    else:
        lines += ["_未发现逐笔差异。_", ""]
    lines += [f"> {report.get('compliance', '纯虚拟资金研究审计，不构成投资建议')}", ""]
    return "\n".join(lines)


def write_consistency_report(report: Mapping[str, Any], out_path: str | Path) -> dict[str, str]:
    """写出 JSON + Markdown 审计报告（同名前缀），返回两个路径。"""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    jp = p.with_suffix(".json") if p.suffix.lower() != ".json" else p
    mp = p.with_suffix(".md") if p.suffix.lower() != ".md" else p
    jp.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    mp.write_text(format_consistency_report(report), encoding="utf-8")
    return {"json": str(jp), "md": str(mp)}