"""盘后信号：只使用当日及以前数据（盲测友好）→ 输出次日目标持仓与调仓清单。

输出文件：``outputs/signals/{date}.csv`` 与 ``{date}.md``
字段：date, code, name, action(买/卖/持有), target_weight, ref_price, score, holding_type, pool, strategy_id, reason
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import outputs_dir
from ..data import store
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


def default_score_fn(cfg: dict, daily_trunc: pd.DataFrame):
    """默认在线打分：S1 三因子（反转/低换手/低波动）等权复合，只用截断后的日线，保证因果。"""
    names = list(B.S1_FACTORS)
    return B.make_score_fn(daily_trunc, names)


def generate_signal(cfg: dict, daily: pd.DataFrame, date, scores: pd.Series | None = None,
                    holdings: pd.DataFrame | dict | None = None, strategy_id: str = "s1",
                    score_fn=None, top_k: int | None = None) -> pd.DataFrame:
    """生成某日盘后信号（次日目标持仓/调仓清单）。

    - ``daily`` 会被截断到 ``<= date``，保证不使用未来数据（盲测重放）；
    - ``holdings``：当前虚拟账户持仓（DataFrame 含 code/shares/holding_type 或 dict code→info/权重）；
    - ``scores`` 给定则直接使用（视为该日已算好的分数），否则用 S1 三因子复合分（或传入的 score_fn）。
    """
    df = _norm_dates(daily)
    ts = pd.Timestamp(date).normalize()
    df = df[df["date"] <= ts]
    if len(df) == 0:
        return pd.DataFrame(columns=SIGNAL_COLS)
    day = df[df["date"] == ts]
    if len(day) == 0:
        return pd.DataFrame(columns=SIGNAL_COLS)
    day = day.drop_duplicates("code", keep="last").set_index("code")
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
    codes = [c for c in tradable if c in s.index]
    if not codes:
        return pd.DataFrame(columns=SIGNAL_COLS)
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
                     "holding_type": ht, "pool": "core", "strategy_id": strategy_id, "reason": reason})
    # 持仓中未出现在打分里的标的也给出卖出信号（确保不会永久遗留）
    for c, h in held.items():
        if c not in s.index and c not in target and c in day.index:
            if not any(r["code"] == c for r in rows):
                rows.append({"date": ts.strftime("%Y-%m-%d"), "code": c, "name": str(day.at[c, "name"]) if "name" in day.columns else c,
                             "action": "卖", "target_weight": 0.0, "ref_price": float(day.at[c, "close"]),
                             "score": np.nan, "holding_type": str(h.get("holding_type", "swing")), "pool": "core",
                             "strategy_id": strategy_id, "reason": "跌出股票池/无有效打分"})
    out = pd.DataFrame(rows, columns=SIGNAL_COLS)
    if len(out):
        out["_o"] = out["action"].map(ACTION_ORDER).fillna(3)
        out = out.sort_values(["_o", "score", "code"], ascending=[True, False, True]).drop(columns="_o").reset_index(drop=True)
        out["score"] = out["score"].astype(float)
    return out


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