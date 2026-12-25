"""盘后信号：只使用当日及以前数据（盲测友好）→ 输出次日目标持仓与调仓清单。

输出文件：``outputs/signals/{date}.csv`` 与 ``{date}.md``
字段：date, code, name, action(买/卖/持有), target_weight, ref_price, score, holding_type, pool, strategy_id, reason
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import outputs_dir
from ..data import auxdata, pit, store
from ..strategies import baselines as B

SIGNAL_COLS = ["date", "code", "name", "action", "target_weight", "ref_price", "score",
               "holding_type", "pool", "strategy_id", "reason"]

ACTION_ORDER = {"卖": 0, "买": 1, "持有": 2}


def signal_dir(cfg: dict) -> Path:
    d = outputs_dir(cfg, "signals")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _norm_dates(daily: pd.DataFrame) -> pd.DataFrame:
    df = daily.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["code"] = df["code"].astype(str).str.zfill(6)
    return df


def _trading_dates(daily: pd.DataFrame) -> list[pd.Timestamp]:
    return sorted(pd.to_datetime(daily["date"]).dt.normalize().unique())


def _s1_score_fn(daily_trunc: pd.DataFrame):
    """原 S1 三因子等权复合（反转/低换手/低波动），数值与权重保持与旧实现完全一致。"""
    names = list(B.S1_FACTORS)
    return B.make_score_fn(daily_trunc, names)


def default_score_fn(cfg: dict, daily_trunc: pd.DataFrame):
    """默认在线打分：优先按注册表 online 策略规格路由组合（T-1285），否则回退 S1 三因子。

    只用截断后的日线，保证因果。返回函数附带 ``.info``（路由/降级信息）；任何异常回退 S1，
    不影响盘后信号生成。
    """
    fn = None
    info: dict = {}
    try:
        from ..strategies import scoring as SC
        fn, info = SC.online_score_fn(cfg, daily_trunc)
    except Exception as e:  # noqa: BLE001 在线路由异常 → 回退 S1
        fn = None
        info = {"mode": "fallback_s1", "fallback": True,
                "reason": f"在线打分路由异常（回退 S1）：{type(e).__name__}: {e}"}
    if fn is not None:
        try:
            fn.info = info
        except Exception:  # noqa: BLE001
            pass
        return fn
    s1 = _s1_score_fn(daily_trunc)
    try:
        s1.info = {**({"mode": "fallback_s1", "fallback": True} if not info else {}), **info,
                   "fallback": True, "mode": "fallback_s1"}
    except Exception:  # noqa: BLE001
        pass
    return s1


def _meta_update_state(cfg: dict, meta_state: dict | None, note: str = "无信号") -> None:
    """元标签关闭/无信号时也把摘要写进 meta_state（供自动闭环记录），不改变信号输出。"""
    if meta_state is None:
        return
    try:
        from . import meta_filter as MF
        m = MF.get_meta_cfg(cfg)
        meta_state.update({
            "enabled": bool(m["enabled"]), "degraded": False,
            "reason": ("未启用（signal_engine.meta_label.enabled=false）" if not m["enabled"] else note),
            "threshold": float(m["prob_threshold"]), "veto_gate": bool(m["veto_gate"]),
            "n_input": 0, "n_buy": 0, "n_scored": 0, "n_kept": 0,
            "n_filtered": 0, "n_filtered_buy": 0, "n_degraded": 0,
        })
    except Exception as e:  # noqa: BLE001 配置异常时降级，不影响信号输出
        meta_state.update({"enabled": True, "degraded": True, "reason": f"元标签配置异常降级：{e}",
                           "n_input": 0, "n_buy": 0, "n_scored": 0, "n_kept": 0,
                           "n_filtered": 0, "n_filtered_buy": 0, "n_degraded": 0})


def _pit_universe_for_day(cfg: dict, df: pd.DataFrame, ts: pd.Timestamp):
    """某交易日的 PIT 可交易股票池（核心池/补充池 + 非停牌/非 ST）。

    返回 (info, allowed, pool_map)：
      * allowed=None：PIT 快照不可用 → 调用方安全降级为原「当日可交易全集」并标记；
      * allowed=set()：PIT 可用但当日无任何合格成员（如实为空，不静默放行）；
      * pool_map: code -> "core"/"ext"。
    """
    info: dict = {"enabled": False, "status": "unavailable", "snapshot_date": None,
                  "snapshot_dates": [], "universe_n": 0, "core_n": 0, "ext_n": 0,
                  "tradable_n": 0, "warning": None}
    try:
        q = pit.query_constituents(cfg, ts)
    except Exception as e:  # noqa: BLE001
        q = {"status": "error", "codes": [], "warning": f"PIT 查询异常：{e}"}
    status = str(q.get("status") or "unavailable")
    if status != "ok" or not q.get("codes"):
        info["status"] = status
        info["warning"] = q.get("warning") or f"PIT 成分快照不可用（{status}）"
        return info, None, {}
    info.update(enabled=True, status="ok", snapshot_date=q.get("snapshot_date"),
                snapshot_dates=list(q.get("snapshot_dates") or []),
                universe_n=len(q.get("codes") or []))
    try:
        pf = auxdata.compute_pool_flags(cfg, str(ts.date()), daily=df)
        if pf is None or len(pf) == 0:
            info["warning"] = "PIT 股票池计算为空（无行情/状态数据）"
            return info, set(), {}
        pfc = pf.copy()
        pfc["code"] = pfc["code"].astype(str).str.zfill(6)
        pfc = pfc.drop_duplicates("code", keep="last").set_index("code")
        for c in ("is_core", "is_ext", "is_st", "is_paused"):
            if c not in pfc.columns:
                pfc[c] = False
        core = pfc["is_core"].astype(bool)
        ext = pfc["is_ext"].astype(bool)
        ok = (~pfc["is_paused"].astype(bool)) & (~pfc["is_st"].astype(bool)) & (core | ext)
        allowed = set(pfc.index[ok].tolist())
        pool_map = {c: ("core" if bool(core.get(c)) else "ext")
                    for c in pfc.index if bool(core.get(c) or ext.get(c))}
        info.update(core_n=int(core.sum()), ext_n=int(ext.sum()), tradable_n=len(allowed))
        if len(allowed) == 0:
            info["warning"] = "PIT 快照存在但当日可交易股票池为空（不静默放行）"
        return info, allowed, pool_map
    except Exception as e:  # noqa: BLE001 计算异常 → 安全降级并标记
        info.update(enabled=False, status="pool_error", warning=f"PIT 股票池计算失败：{e}",
                    core_n=0, ext_n=0, tradable_n=0)
        return info, None, {}


def _with_pit(df: pd.DataFrame, pit_info: dict) -> pd.DataFrame:
    df.attrs["pit_universe"] = dict(pit_info)
    return df


def generate_signal(cfg: dict, daily: pd.DataFrame, date, scores: pd.Series | None = None,
                    holdings: pd.DataFrame | dict | None = None, strategy_id: str = "s1",
                    score_fn=None, top_k: int | None = None,
                    meta_state: dict | None = None) -> pd.DataFrame:
    """生成某日盘后信号（次日目标持仓/调仓清单）。

    - ``daily`` 会被截断到 ``<= date``，保证不使用未来数据（盲测重放）；
    - ``holdings``：当前虚拟账户持仓（DataFrame 含 code/shares/holding_type 或 dict code→info/权重）；
    - ``scores`` 给定则直接使用（视为该日已算好的分数），否则用 S1 三因子复合分（或传入的 score_fn）；
    - ``meta_state``：可选 dict 出参；元标签滤波（``cfg.signal_engine.meta_label.enabled``，默认关闭）
      启用时写入摘要（阈值/训练样本/过滤数量/降级原因等）。关闭时信号输出与旧行为逐列一致。
    """
    df = _norm_dates(daily)
    ts = pd.Timestamp(date).normalize()
    df = df[df["date"] <= ts]
    if len(df) == 0:
        _meta_update_state(cfg, meta_state, note="无信号（无数据）")
        return pd.DataFrame(columns=SIGNAL_COLS)
    day = df[df["date"] == ts]
    if len(day) == 0:
        _meta_update_state(cfg, meta_state, note="无信号（当日无数据）")
        return pd.DataFrame(columns=SIGNAL_COLS)
    day = day.drop_duplicates("code", keep="last").set_index("code")
    # PIT 股票池（严格 as-of）：可用时只允许当时可见的核心池/补充池进入候选与买入；
    # 不可用时安全降级为原「当日可交易全集」并在结果/理由中显式标记，不伪装已启用 PIT。
    pit_info, allowed, pool_map = _pit_universe_for_day(cfg, df, ts)
    if scores is None:
        if score_fn is None:
            score_fn = default_score_fn(cfg, df)
        scores = score_fn(ts)
    s = pd.Series(scores, dtype=float).dropna()
    s.index = s.index.astype(str).str.zfill(6)
    # 可交易股票池：当日有价格且成交（非停牌）
    if "volume" in day.columns:
        tradable = day[(day["close"] > 0) & (day.get("volume", 1) > 0)].index
    else:
        tradable = day[day["close"] > 0].index
    if allowed is not None:
        tradable = [c for c in tradable if c in allowed]
    codes = [c for c in tradable if c in s.index]
    if not codes:
        _meta_update_state(cfg, meta_state, note="无信号（无有效打分/可交易标的）")
        return _with_pit(pd.DataFrame(columns=SIGNAL_COLS), pit_info)
    b = cfg.get("backtest", {}) or {}
    k = int(top_k if top_k is not None else b.get("top_k", 50))
    k = max(1, min(k, len(codes)))
    core_k = int(b.get("top_k_core", k))
    max_w = float(b.get("max_weight", 0.05))
    ranked = sorted(codes, key=lambda c: (-float(s[c]), c))
    picked = ranked[:k]
    w = min(1.0 / k, max_w)
    # 权重按 max_weight 压缩后归一（若全部相同；超过 max_w 的按比例留现金）
    target = {c: w for c in picked}

    held: dict[str, dict] = {}
    if holdings is not None:
        if isinstance(holdings, pd.DataFrame):
            for _, r in holdings.iterrows():
                held[str(r["code"]).zfill(6)] = r.to_dict()
        elif isinstance(holdings, dict):
            for c, v in holdings.items():
                held[str(c).zfill(6)] = v if isinstance(v, dict) else {"shares": v}

    pit_on = bool(pit_info.get("enabled"))
    degraded_note = "" if pit_on else "；PIT股票池不可用，已降级为当日可交易全集"

    def _pool_of(code: str, held_info=None) -> str:
        if pit_on:
            if code in pool_map:
                return pool_map[code]
            if held_info is not None:
                return str(held_info.get("pool", "core") or "core")
            return "core"
        return "core"

    rows = []
    for i, c in enumerate(ranked):
        px = float(day.at[c, "close"])
        score = float(s[c])
        if c in target:
            ht = "core" if i < core_k and c in target else "swing"
            if c in held and str(held[c].get("holding_type", "")) == "core":
                ht = "core"
            action = "持有" if c in held else "买"
            tw = target[c]
            reason = f"排名 {i + 1}/{k}，score={score:.4f}" + ("" if action == "买" else f"，{action}")
        else:
            if c not in held:
                continue
            action, tw = "卖", 0.0
            ht = str(held[c].get("holding_type", "swing"))
            reason = "跌出 TopK，清仓"
        rows.append({"date": ts.strftime("%Y-%m-%d"), "code": c, "name": str(day.at[c, "name"]) if "name" in day.columns else c,
                     "action": action, "target_weight": round(float(tw), 6), "ref_price": px, "score": round(score, 6),
                     "holding_type": ht, "pool": _pool_of(c, held.get(c)), "strategy_id": strategy_id,
                     "reason": reason + degraded_note})
    # 持仓中未进入目标（含：无有效打分 / 不在 PIT 可交易池 / 停牌无成交）的标的给出卖出信号（确保不会永久遗留）
    in_rows = {r["code"] for r in rows}
    for c, h in held.items():
        if c in target or c in in_rows or c not in day.index:
            continue
        if c not in s.index:
            why = "跌出股票池/无有效打分"
        elif allowed is not None and c not in allowed:
            why = "不在 PIT 可交易股票池（核心/补充池/停牌/ST 过滤）"
        else:
            why = "不在当日可交易池（停牌/无成交）"
        rows.append({"date": ts.strftime("%Y-%m-%d"), "code": c, "name": str(day.at[c, "name"]) if "name" in day.columns else c,
                     "action": "卖", "target_weight": 0.0, "ref_price": float(day.at[c, "close"]),
                     "score": np.nan, "holding_type": str(h.get("holding_type", "swing")), "pool": _pool_of(c, h),
                     "strategy_id": strategy_id, "reason": why + degraded_note})
    out = pd.DataFrame(rows, columns=SIGNAL_COLS)
    if len(out):
        out["_o"] = out["action"].map(ACTION_ORDER).fillna(3)
        out = out.sort_values(["_o", "score", "code"], ascending=[True, False, True]).drop(columns="_o").reset_index(drop=True)
        out["score"] = out["score"].astype(float)
        # 可选：元标签信号滤波（默认关闭；开启后只否决买入候选，卖出/持有原样保留）
        from . import meta_filter as MF
        try:
            _mcfg = MF.get_meta_cfg(cfg)
        except Exception as e:  # noqa: BLE001 配置异常 → 安全降级，保留原始信号
            if isinstance(meta_state, dict):
                meta_state.update({"enabled": True, "degraded": True,
                                   "reason": f"元标签配置异常降级：{e}",
                                   "n_input": int(len(out)),
                                   "n_buy": int((out["action"] == "买").sum()),
                                   "n_scored": 0, "n_kept": int(len(out)),
                                   "n_filtered": 0, "n_filtered_buy": 0, "n_degraded": 0})
            return _with_pit(out, pit_info)
        if _mcfg.get("enabled"):
            out = MF.filter_signal_frame(out, df, date=ts, cfg=cfg, scores=scores, score_fn=score_fn, state=meta_state)
            if len(out):
                out = out[SIGNAL_COLS].reset_index(drop=True)
        else:
            _meta_update_state(cfg, meta_state, note="无信号")
    else:
        _meta_update_state(cfg, meta_state, note="无信号")
    return _with_pit(out, pit_info)


def write_signal(df: pd.DataFrame, cfg: dict, date) -> dict:
    """写 outputs/signals/{date}.csv 与 .md，返回 {"csv","md"} 路径。"""
    ds = pd.Timestamp(date).strftime("%Y-%m-%d")
    d = signal_dir(cfg)
    csv_p = d / f"{ds}.csv"
    md_p = d / f"{ds}.md"
    out = df.copy()
    if "code" in out.columns:
        out["code"] = out["code"].astype(str).str.zfill(6)
    for c in SIGNAL_COLS:
        if c not in out.columns:
            out[c] = np.nan
    out = out[SIGNAL_COLS]
    out.to_csv(csv_p, index=False, encoding="utf-8-sig")
    lines = [f"# 盘后信号 {ds}", "",
             f"策略：{', '.join(sorted(out['strategy_id'].dropna().astype(str).unique())) or '—'}；"
             f"共 {len(out)} 条（买 {int((out['action'] == '买').sum())} / 卖 {int((out['action'] == '卖').sum())} / 持有 {int((out['action'] == '持有').sum())}）", "",
             "| 代码 | 名称 | 动作 | 目标权重 | 参考价 | 分数 | 持有类型 | 策略 | 理由 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for _, r in out.iterrows():
        lines.append(f"| {r['code']} | {r['name']} | {r['action']} | {float(r['target_weight']):.2%} | "
                     f"{float(r['ref_price']):.2f} | {float(r['score']) if pd.notna(r['score']) else float('nan'):.4f} | "
                     f"{r['holding_type']} | {r['strategy_id']} | {r['reason']} |")
    lines += ["", "> 本文件仅为虚拟模拟盘研究信号（纯虚拟资金，不构成任何投资建议，不产生任何真实委托）。"]
    md_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"csv": str(csv_p), "md": str(md_p)}


def load_signal(cfg: dict, date) -> pd.DataFrame | None:
    ds = pd.Timestamp(date).strftime("%Y-%m-%d")
    p = signal_dir(cfg) / f"{ds}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, dtype={"code": str})
    df["code"] = df["code"].astype(str).str.zfill(6)
    return df


def list_signal_dates(cfg: dict) -> list[str]:
    d = signal_dir(cfg)
    return sorted(p.stem for p in d.glob("*.csv"))


def ensure_daily(cfg: dict, offline: bool = False) -> pd.DataFrame:
    """CLI 用：读取日线；若为空（首次/离线）则生成合成数据并落盘（仅研究/演示）。"""
    daily = store.read_daily(cfg)
    if len(daily) == 0:
        from ..data import sources
        daily = sources.make_synthetic_daily(n_stocks=40, n_days=420, seed=42)
        store.write_daily(daily, cfg)
    daily = _norm_dates(daily)
    return daily


def cmd_signal(args) -> int:
    cfg = args.cfg
    daily = ensure_daily(cfg, offline=bool(getattr(args, "offline", False)))
    dates = _trading_dates(daily)
    ts = pd.Timestamp(args.date).normalize() if getattr(args, "date", None) else dates[-1]
    if ts not in dates:
        print(f"[signal] {ts.date()} 不是交易日（最新 {dates[-1].date()}）")
        return 1
    from .ledger import Ledger
    lg = Ledger(cfg)
    prev_acc = lg.latest_account(before=ts.strftime("%Y-%m-%d"))
    holdings = None
    if prev_acc is not None:
        holdings = lg.get_positions(prev_acc["date"])
    sig = generate_signal(cfg, daily, ts, holdings=holdings)
    paths = write_signal(sig, cfg, ts)
    print(f"[signal] {ts.date()} 生成 {len(sig)} 条信号（买 {int((sig['action'] == '买').sum())} / 卖 {int((sig['action'] == '卖').sum())} / "
          f"持有 {int((sig['action'] == '持有').sum())}）")
    print(f"  csv: {paths['csv']}\n  md : {paths['md']}")
    return 0