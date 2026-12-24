"""虚拟模拟盘：按 T+1 开盘价自动撮合（规则与回测一致：佣金/印花税/过户费/滑点、整手 100 股），
以及手工成交回填对照（单独分账，不计入虚拟账户净值）。

红线：不连接券商、不写真实委托、不保存任何账户密钥/密码、不生成任何真实委托文件。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..backtest import costs as cost_mod
from ..data import store as _store
from ..strategies import baselines as B
from . import risk_rules as RR
from . import signals as SIG
from .ledger import Ledger

LOT = 100


def _round_lot(shares: float, lot: int = LOT) -> int:
    return int(np.floor(float(shares) / lot)) * lot if shares and shares > 0 else 0


def _day_prices(daily: pd.DataFrame, ds: str) -> pd.DataFrame:
    df = daily.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["code"] = df["code"].astype(str).str.zfill(6)
    day = df[df["date"] == pd.Timestamp(ds)].drop_duplicates("code", keep="last").set_index("code")
    return day


def _prev_date(daily: pd.DataFrame, ds: str) -> str | None:
    dates = sorted(pd.to_datetime(daily["date"]).dt.normalize().unique())
    ts = pd.Timestamp(ds).normalize()
    prev = [d for d in dates if d < ts]
    return pd.Timestamp(prev[-1]).strftime("%Y-%m-%d") if prev else None


def _benchmark_value(cfg: dict, daily: pd.DataFrame, ds: str) -> float | None:
    try:
        trunc = daily[pd.to_datetime(daily["date"]).dt.normalize() <= pd.Timestamp(ds)]
        bm = B.get_benchmark(cfg, trunc)
        if bm is None or len(bm) == 0:
            return None
        bsub = bm[bm.index <= pd.Timestamp(ds)]
        return float(bsub.iloc[-1]) if len(bsub) else None
    except Exception:
        return None


def run_paper(cfg: dict, daily: pd.DataFrame, date=None, ledger: Ledger | None = None,
              signal_df: pd.DataFrame | None = None, auto_signal: bool = True,
              strategy_id: str = "s1", initial_cash: float | None = None,
              audit: list[dict] | None = None) -> dict:
    """对某交易日执行虚拟撮合（用上一交易日的盘后信号，按当日开盘价成交），幂等。

    - 当日已撮合过 → 返回 {"skipped": True}；
    - 若上一交易日信号文件缺失且 auto_signal → 自动用 ≤ 上一日数据生成信号（盲测因果）；
    - 当日无行情 → 记 MISSED 并返回 {"error": "no_data"}；
    - ``audit`` 可选传入列表：记录无法成交的拒绝原因（供回测-模拟一致性审计逐笔对账），
      不改变既有撮合行为与返回结构。
    """
    def _reject(code: str, side: str, reason: str) -> None:
        if audit is not None:
            audit.append({"date": ds, "code": str(code).zfill(6), "side": side,
                          "status": "rejected", "reason": reason})
    L = ledger if ledger is not None else Ledger(cfg)
    daily = _store.apply_adj_prices(daily.copy())
    daily["date"] = pd.to_datetime(daily["date"]).dt.normalize()
    daily["code"] = daily["code"].astype(str).str.zfill(6)
    dates = sorted(daily["date"].unique())
    if date is None:
        ds = pd.Timestamp(dates[-1]).strftime("%Y-%m-%d")
    else:
        ds = pd.Timestamp(date).strftime("%Y-%m-%d")
    ts = pd.Timestamp(ds).normalize()
    if ts not in set(dates):
        L.record_missed(ds, "paper", f"no_data: {ds} 无行情")
        return {"date": ds, "error": "no_data", "missed": True, "skipped": False}
    if L.has_account(ds):
        acc = L.get_account(ds)
        _r = RR.load_rules(cfg)[0]
        return {"date": ds, "skipped": True, "reason": "already_done", "equity": acc["equity"], "cash": acc["cash"],
                "risk": {"enabled": bool(_r.get("enabled", False)), "skipped": True, "rejected": 0, "rejects": []}}
    prev_ds = _prev_date(daily, ds)
    acc = L.latest_account(before=ds)
    if acc is not None:
        cash = float(acc["cash"])
        pos_df = L.get_positions(acc["date"])
        positions: dict[str, dict] = {}
        for _, r in pos_df.iterrows():
            positions[str(r["code"])] = {"code": str(r["code"]), "shares": int(r["shares"]), "cost_price": float(r["cost_price"]),
                                         "last_price": float(r["last_price"]), "holding_type": str(r["holding_type"]),
                                         "entry_date": str(r["entry_date"]), "strategy_id": str(r["strategy_id"])}
    else:
        cash = float(initial_cash if initial_cash is not None else (cfg.get("paper", {}) or {}).get("initial_cash", 80000))
        positions = {}

    # 信号：优先外部传入 → 上一交易日信号文件 → 自动生成
    sig = signal_df
    if sig is None and prev_ds is not None:
        sig = SIG.load_signal(cfg, prev_ds)
        if sig is None and auto_signal:
            trunc = daily[daily["date"] <= pd.Timestamp(prev_ds)]
            hold_df = pd.DataFrame(list(positions.values())) if positions else None
            sig = SIG.generate_signal(cfg, trunc, prev_ds, holdings=hold_df, strategy_id=strategy_id)
            SIG.write_signal(sig, cfg, prev_ds)
    if sig is None:
        sig = pd.DataFrame(columns=SIG.SIGNAL_COLS)
    sig = sig.copy()
    if len(sig):
        sig["code"] = sig["code"].astype(str).str.zfill(6)
    sig_map = {r["code"]: r for _, r in sig.iterrows()}

    day = _day_prices(daily, ds)
    costs = cost_mod.CostModel.from_cfg(cfg)
    b = cfg.get("backtest", {}) or {}
    max_w = float(b.get("max_weight", 0.05))
    short_on = bool((b.get("short", {}) or {}).get("enabled", True))
    short_cap = float((b.get("short", {}) or {}).get("max_total_weight", 0.10))

    def open_px(code):
        if code in day.index:
            v = float(day.at[code, "open"]) if pd.notna(day.at[code, "open"]) else np.nan
            if v and v > 0:
                return v
        return None

    def close_px(code):
        if code in day.index:
            v = float(day.at[code, "close"]) if pd.notna(day.at[code, "close"]) else np.nan
            if v and v > 0:
                return v
        return None

    # ---------- 虚拟执行风控规则（默认 disabled，不改变旧撮合行为） ----------
    risk_engine = RR.RiskRuleEngine(
        cfg, date=ds, cash=cash,
        equity=cash + sum(p["shares"] * (open_px(c) or p["last_price"]) for c, p in positions.items()),
        positions={c: p["shares"] * (open_px(c) or p["last_price"]) for c, p in positions.items()})

    trades: list[dict] = []
    # ---------- 卖出（先卖后买；卖出默认优先且默认豁免笔数/集中度限制）----------
    sell_codes = [c for c in positions if c in sig_map and str(sig_map[c]["action"]) == "卖"]
    for c, p in positions.items():
        if p.get("holding_type") == "short" and str(p.get("entry_date", "")) < ds and c not in sell_codes:
            sell_codes.append(c)
    for c in sell_codes:
        p = positions.get(c)
        if p is None:
            continue
        op = open_px(c)
        if op is None:
            _reject(c, "sell", "no_open_price")
            continue  # 停牌/无开盘价：当日不成交
        px = cost_mod.fill_price(op, "sell", costs)
        sh = int(p["shares"])
        amount = sh * px
        fee = cost_mod.trade_fee(amount, "sell", costs)
        ev_sell = risk_engine.evaluate_order("sell", c, amount=amount, price=px, shares=sh,
                                             equity=risk_engine.equity, cash_after=None)
        if not ev_sell["allow"]:
            risk_engine.record_reject(ev_sell)
            _reject(c, "sell", str(ev_sell["reason"]))
            continue
        cash += amount - fee
        pnl = (px - float(p["cost_price"])) * sh - fee
        trades.append({"date": ds, "code": c, "side": "sell", "price": px, "shares": sh, "amount": amount, "fees": fee,
                       "holding_type": p["holding_type"], "strategy_id": p["strategy_id"], "reason": "signal_sell", "pnl": pnl})
        risk_engine.record_fill("sell", c, amount)
        del positions[c]

    # ---------- 买入 ----------
    equity_open = cash + sum(p["shares"] * (open_px(c) or p["last_price"]) for c, p in positions.items())
    risk_engine.set_context(equity=equity_open, cash=cash,
                            positions={c: p["shares"] * (open_px(c) or p["last_price"]) for c, p in positions.items()})
    short_val = sum(p["shares"] * (open_px(c) or p["last_price"]) for c, p in positions.items() if p["holding_type"] == "short")
    for c, r in sig_map.items():
        if str(r["action"]) != "买" or c in positions:
            continue
        op = open_px(c)
        if op is None:
            _reject(c, "buy", "no_open_price")
            continue
        px = cost_mod.fill_price(op, "buy", costs)
        w = min(float(r.get("target_weight", max_w)), max_w)
        if str(r.get("holding_type", "swing")) == "short" and not short_on:
            _reject(c, "buy", "short_disabled")
            continue  # 短线子策略关闭时不买短线仓
        budget = w * equity_open
        if budget <= 0:
            _reject(c, "buy", "budget_too_small")
            continue
        if str(r.get("holding_type", "swing")) == "short":
            budget = min(budget, max(0.0, short_cap * equity_open - short_val))
        sh0 = _round_lot(budget / px)
        sh = sh0
        while sh > 0:
            amount = sh * px
            fee = cost_mod.trade_fee(amount, "buy", costs)
            if amount + fee <= cash + 1e-9:
                break
            sh -= LOT
        if sh <= 0:
            _reject(c, "buy", "round_lot_zero" if sh0 <= 0 else "insufficient_cash")
            continue
        amount = sh * px
        fee = cost_mod.trade_fee(amount, "buy", costs)
        # 单票集中度硬熔断 / 笔数限制：被拒买单不成交、不扣现金、不建仓
        ev_buy = risk_engine.evaluate_order("buy", c, amount=amount, price=px, shares=sh,
                                            equity=equity_open, cash_after=cash - amount - fee,
                                            current_position_value=risk_engine.positions.get(c, 0.0))
        if not ev_buy["allow"]:
            risk_engine.record_reject(ev_buy)
            _reject(c, "buy", str(ev_buy["reason"]))
            continue
        cash -= amount + fee
        positions[c] = {"code": c, "shares": int(sh), "cost_price": px, "last_price": px,
                        "holding_type": str(r.get("holding_type", "swing")), "entry_date": ds,
                        "strategy_id": str(r.get("strategy_id", strategy_id))}
        trades.append({"date": ds, "code": c, "side": "buy", "price": px, "shares": int(sh), "amount": amount, "fees": fee,
                       "holding_type": positions[c]["holding_type"], "strategy_id": positions[c]["strategy_id"],
                       "reason": "signal_buy", "pnl": 0.0})
        risk_engine.record_fill("buy", c, amount)
        if positions[c]["holding_type"] == "short":
            short_val += amount

    # ---------- 收盘估值 ----------
    mv = 0.0
    for c, p in positions.items():
        cp = close_px(c)
        if cp is not None:
            p["last_price"] = cp
        mv += p["shares"] * float(p["last_price"])
    equity = cash + mv
    bm_val = _benchmark_value(cfg, daily, ds)
    pos_list = list(positions.values())
    L.save_state(ds, cash, pos_list, mv, equity, benchmark=bm_val)
    L.add_trades(trades)
    return {"date": ds, "skipped": False, "equity": float(equity), "cash": float(cash), "market_value": float(mv),
            "n_positions": len(pos_list), "trades": len(trades),
            "buys": sum(1 for t in trades if t["side"] == "buy"), "sells": sum(1 for t in trades if t["side"] == "sell"),
            "missed": False, "risk": risk_engine.summary()}


def cnt_short(positions: dict) -> int:
    return sum(1 for p in positions.values() if p.get("holding_type") == "short")


# ---------------------------------------------------------------------------
# 手工成交对照
# ---------------------------------------------------------------------------
def _find_ref_signal(cfg: dict, code: str, date: str, signal_date: str | None = None) -> tuple[float, str | None]:
    code = str(code).zfill(6)
    dates = [signal_date] if signal_date else [d for d in SIG.list_signal_dates(cfg) if d <= date]
    for d in sorted(dates, reverse=True):
        sig = SIG.load_signal(cfg, d)
        if sig is None or len(sig) == 0:
            continue
        row = sig[sig["code"].astype(str).str.zfill(6) == code]
        if len(row):
            return float(row.iloc[0]["ref_price"]), d
    return float("nan"), None


def record_manual_fill(cfg: dict, date, code: str, side: str, price: float, shares: int,
                       fees: float | None = None, note: str = "", ledger: Ledger | None = None,
                       signal_date: str | None = None) -> dict:
    """记录手工成交（单独分账），计算相对信号参考价的执行偏差（bp，正=不利滑点）。"""
    L = ledger if ledger is not None else Ledger(cfg)
    ds = pd.Timestamp(date).strftime("%Y-%m-%d")
    code = str(code).zfill(6)
    side = str(side).lower()
    if side not in ("buy", "sell"):
        raise ValueError("side 必须是 buy 或 sell")
    price = float(price)
    shares = int(shares)
    costs = cost_mod.CostModel.from_cfg(cfg)
    if fees is None:
        fees = float(cost_mod.trade_fee(price * shares, side, costs))
    ref_price, ref_date = _find_ref_signal(cfg, code, ds, signal_date)
    slip_bp = float("nan")
    if np.isfinite(ref_price) and ref_price > 0:
        if side == "buy":
            slip_bp = (price / ref_price - 1.0) * 1e4
        else:
            slip_bp = (1.0 - price / ref_price) * 1e4
    rec = {"date": ds, "code": code, "side": side, "price": price, "shares": shares, "fees": float(fees),
           "ref_price": ref_price, "ref_date": ref_date, "slippage_bp": slip_bp, "note": note}
    L.add_manual_fill(rec)
    return rec


def compare_manual_vs_signal(cfg: dict, ledger: Ledger | None = None, date=None) -> pd.DataFrame:
    """手工成交 vs 信号参考价（滑点 bp）以及 vs 虚拟自动成交价（差额 bp）。"""
    L = ledger if ledger is not None else Ledger(cfg)
    mf = L.manual_fills(date)
    cols = ["date", "code", "side", "price", "shares", "fees", "ref_price", "ref_date", "slippage_bp", "auto_price", "diff_vs_auto_bp", "note"]
    if len(mf) == 0:
        return pd.DataFrame(columns=cols)
    tr = L.trades()
    out = mf.copy()
    auto_px = []
    for _, r in out.iterrows():
        t = tr[(tr["date"] == r["date"]) & (tr["code"] == r["code"]) & (tr["side"] == r["side"])]
        auto_px.append(float(t.iloc[0]["price"]) if len(t) else float("nan"))
    out["auto_price"] = auto_px
    diff = []
    for _, r in out.iterrows():
        ap = r["auto_price"]
        if np.isfinite(ap) and ap > 0:
            diff.append(((float(r["price"]) / ap - 1.0) if r["side"] == "buy" else (1.0 - float(r["price"]) / ap)) * 1e4)
        else:
            diff.append(float("nan"))
    out["diff_vs_auto_bp"] = diff
    return out[cols]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def cmd_paper(args) -> int:
    cfg = args.cfg
    daily = SIG.ensure_daily(cfg, offline=bool(getattr(args, "offline", False)))
    res = run_paper(cfg, daily, date=getattr(args, "date", None))
    if res.get("skipped"):
        print(f"[paper] {res['date']} 已撮合过（幂等跳过），净值 {res.get('equity', float('nan')):.2f}")
    elif res.get("error"):
        print(f"[paper] {res['date']} 失败：{res['error']}（已记 MISSED）")
        return 1
    else:
        print(f"[paper] {res['date']} 虚拟撮合完成：成交 {res['trades']} 笔（买 {res['buys']} / 卖 {res['sells']}），"
              f"持仓 {res['n_positions']} 只，现金 {res['cash']:.2f}，净值 {res['equity']:.2f}")
    return 0


def cmd_fill(args) -> int:
    cfg = args.cfg
    rec = record_manual_fill(cfg, args.date, args.code, args.side, args.price, args.shares,
                             note=getattr(args, "note", "") or "")
    slip = rec["slippage_bp"]
    txt = f"{slip:+.1f} bp（参考价 {rec['ref_price']:.2f}，信号日 {rec['ref_date']}）" if np.isfinite(slip) else "无对应信号参考价"
    print(f"[fill] 已记录手工成交（单独分账，不计入虚拟净值）：{rec['date']} {rec['side']} {rec['code']} "
          f"{rec['shares']}股 @ {rec['price']:.2f}，费用 {rec['fees']:.2f}，执行偏差 {txt}")
    return 0