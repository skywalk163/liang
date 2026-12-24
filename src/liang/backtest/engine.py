"""回测引擎 v0（事件驱动，日线，T 日收盘信号 -> T+1 开盘价成交）。

核心口径（任务书 T-06）：
  - 股票池：核心池（沪深300+中证500 生效成分）为主；补充池可选，合计 ≤20%、单票 ≤3%；核心池单票 ≤5%。
  - 成交：T 日信号 -> T+1 开盘价（可加滑点）；先卖后买；跌停/停牌/涨停 不能成交则顺延。
  - 持仓类型：
      core  长期核心仓：每 min_hold_days_core(20) 日评估一次，TopK_core 缓冲区 0.8/1.5，最短持有 20 日
      swing 波段仓：每 rebalance_days(5) 日调仓，TopK 缓冲区 0.8/1.5
      short 1 日短线：T+1 开盘买入，持有 1 晚后于下一交易日开盘卖出（T买 T+1 卖），合计仓位 ≤10%，独立统计
  - 成本：佣金万 2.5（最低 5 元，双边）、印花税卖出 0.05%、过户费双边 0.001%、滑点 0.1%（单边）。
  - 风控叠加（可选，默认读 cfg.risk）：回撤 ≥10% 减半仓；≥15% 清仓并停机 cooldown_days 日。
  - 无 T+0：当日买入不可当日卖出（卖出阶段永远在买入阶段之前）。
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import load_config
from ..data import auxdata, pit, store
from . import costs as cost_mod
from . import rules


# ============================== 数据结构 ==============================

@dataclass
class Position:
    code: str
    shares: int
    cost_price: float          # 含买入费用的每股成本
    holding_type: str = "swing"
    strategy_id: str = "s1"
    entry_idx: int = 0
    entry_date: pd.Timestamp | None = None
    last_price: float = 0.0


@dataclass
class Target:
    code: str
    weight: float
    holding_type: str = "swing"
    strategy_id: str = "s1"
    score: float = 0.0
    retries: int = 0


@dataclass
class BacktestResult:
    equity: pd.DataFrame
    trades: pd.DataFrame
    holdings: pd.DataFrame
    initial_cash: float
    cfg: dict = field(default_factory=dict)
    pit_meta: dict = field(default_factory=dict)

    @property
    def final_equity(self) -> float:
        return float(self.equity["equity"].iloc[-1]) if len(self.equity) else self.initial_cash

    @property
    def total_return(self) -> float:
        return self.final_equity / self.initial_cash - 1.0 if self.initial_cash else 0.0

    def summary(self) -> dict:
        eq = self.equity
        if len(eq) == 0:
            return {"initial_cash": self.initial_cash, "final_equity": self.initial_cash, "total_return": 0.0}
        n = len(eq)
        total_ret = self.final_equity / self.initial_cash - 1.0
        annual = (1.0 + total_ret) ** (252.0 / max(n, 1)) - 1.0 if total_ret > -1 else -1.0
        mdd = float(eq["drawdown"].max()) if "drawdown" in eq.columns else 0.0
        ret = eq["equity"].pct_change().dropna()
        sharpe = float(ret.mean() / ret.std() * np.sqrt(252)) if len(ret) > 1 and ret.std() > 0 else 0.0
        bench_ret = float(eq["benchmark"].iloc[-1] / eq["benchmark"].iloc[0] - 1.0) if eq["benchmark"].notna().any() and eq["benchmark"].iloc[0] else 0.0
        bench_annual = (1.0 + bench_ret) ** (252.0 / max(n, 1)) - 1.0 if bench_ret > -1 else -1.0
        tr = self.trades
        fees = float(tr["fees"].sum()) if len(tr) else 0.0
        turnover = float(tr["amount"].sum() / max(eq["equity"].mean(), 1e-9)) if len(tr) else 0.0
        return {
            "initial_cash": self.initial_cash, "final_equity": self.final_equity, "days": int(n),
            "total_return": total_ret, "annual_return": annual, "max_drawdown": mdd, "sharpe": sharpe,
            "benchmark_return": bench_ret, "benchmark_annual": bench_annual, "excess_annual": annual - bench_annual,
            "trades": int(len(tr)), "fees": fees, "turnover": turnover,
        }


def _empty_trades() -> pd.DataFrame:
    return pd.DataFrame(columns=["date", "code", "side", "price", "shares", "amount", "fees", "holding_type",
                                 "strategy_id", "reason", "hold_days", "pnl", "entry_date"])


# ============================== 引擎 ==============================

class BacktestEngine:
    def __init__(self, cfg: dict, daily: pd.DataFrame, pool: pd.DataFrame | None = None,
                 benchmark: pd.Series | pd.DataFrame | None = None, universe_fn=None):
        self.cfg = cfg
        self.b = cfg.get("backtest", {}) or {}
        self.costs = cost_mod.CostModel.from_cfg(cfg)
        daily = store.apply_adj_prices(daily.copy())
        daily["date"] = pd.to_datetime(daily["date"]).dt.normalize()
        daily["code"] = daily["code"].astype(str).str.zfill(6)
        self.daily = daily
        self.dates: list[pd.Timestamp] = sorted(daily["date"].unique())
        self.date_idx = {d: i for i, d in enumerate(self.dates)}
        self.by_date = {d: df.set_index("code") for d, df in daily.groupby("date")}
        self.pool = pool
        self._pool_cache: dict = {}
        self.universe_fn = universe_fn
        # PIT 股票池追踪：默认池按每个交易日严格 as-of 查询，不缓成单一最新池
        self._pit_used: dict[str, str] = {}      # 日期 -> 使用的快照日
        self._pit_missing_dates: list[str] = []  # 无可用快照（as-of 为空）的日期
        self._pit_missing_status: dict[str, str] = {}  # status -> warning
        self._pit_warnings: list[str] = []
        if universe_fn is not None:
            self._pit_mode = "universe_fn"
        elif pool is not None:
            self._pit_mode = str((getattr(pool, "attrs", {}) or {}).get("pit") or "injected_pool")
        else:
            self._pit_mode = "pit_per_date"
        # benchmark: Series indexed Timestamp（收盘价）
        if isinstance(benchmark, pd.DataFrame):
            benchmark = benchmark.set_index("date")["close"]
        if benchmark is not None:
            benchmark = benchmark.copy()
            benchmark.index = pd.to_datetime(benchmark.index).normalize()
        self.benchmark = benchmark

    # ---------- 股票池 ----------
    def _pool_at(self, d: pd.Timestamp) -> pd.DataFrame:
        if d in self._pool_cache:
            return self._pool_cache[d]
        if self.universe_fn is not None:
            pf = self.universe_fn(d)
        elif self.pool is not None:
            p = self.pool.copy()
            p["date"] = pd.to_datetime(p["date"]).dt.normalize()
            sub = p[p["date"] <= d]
            if len(sub):
                snap = sub["date"].max()
                pf = sub[sub["date"] == snap]
            else:
                pf = p.iloc[0:0]
        else:
            # 默认：按交易日严格 PIT as-of（snapshot_date <= d 的最近快照）查询，
            # 使用引擎自身传入的 daily 计算状态/补充池，禁止回退到最新或未来快照。
            try:
                q = pit.query_constituents(self.cfg, str(d.date()))
            except Exception as e:  # noqa: BLE001
                q = {"status": "error", "codes": [], "snapshot_date": None,
                     "warning": f"PIT 查询异常：{e}"}
            pit_ok = q.get("status") == "ok" and bool(q.get("codes"))
            if pit_ok:
                self._pit_used[str(d.date())] = str(q.get("snapshot_date") or "")
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        pf = auxdata.compute_pool_flags(self.cfg, str(d.date()), daily=self.daily)
                except Exception as e:  # noqa: BLE001 异常安全：不回退全市场/最新池
                    pf = pd.DataFrame(columns=["date", "code", "is_core", "is_ext", "is_st", "is_paused"])
                    msg = f"{d.date()} PIT 股票池构建异常：{e}"
                    if msg not in self._pit_warnings:
                        self._pit_warnings.append(msg)
            else:
                # 严格 as-of：无可用快照（含早于首个快照）→ 当日股票池为空并标记告警，
                # 禁止回退到最新/未来快照，也不把全市场伪装成补充池。
                pf = pd.DataFrame(columns=["date", "code", "is_core", "is_ext", "is_st", "is_paused"])
                st = str(q.get("status") or "unavailable")
                if str(d.date()) not in self._pit_missing_dates:
                    self._pit_missing_dates.append(str(d.date()))
                if st not in self._pit_missing_status:
                    w = str(q.get("warning") or f"PIT 快照不可用（{st}）")
                    self._pit_missing_status[st] = w
                    if w not in self._pit_warnings:
                        self._pit_warnings.append(w)
            if pf is None or len(pf) == 0:
                msg = f"{d.date()} PIT 股票池为空（核心/补充池均无可用成员，不做静默补齐）"
                if msg not in self._pit_warnings:
                    self._pit_warnings.append(msg)
                if pf is None:
                    pf = pd.DataFrame(columns=["date", "code", "is_core", "is_ext", "is_st", "is_paused"])
        pf = pf.copy()
        if "code" in pf.columns:
            pf["code"] = pf["code"].astype(str).str.zfill(6)
            pf = pf.set_index("code")
        self._pool_cache[d] = pf
        return pf

    def _universe(self, d: pd.Timestamp) -> pd.DataFrame:
        """当日可交易宇宙：剔除停牌/ST，只保留 is_core / is_ext。"""
        pf = self._pool_at(d)
        if len(pf) == 0:
            return pf
        out = pf.copy()
        for col in ("is_core", "is_ext", "is_st", "is_paused"):
            if col not in out.columns:
                out[col] = False
        day = self.by_date.get(d)
        if day is not None:
            traded = set(day.index[day["volume"].fillna(0) > 0]) if "volume" in day.columns else set(day.index)
            out["is_paused"] = out["is_paused"].astype(bool) | ~out.index.isin(traded)
        return out[~out["is_paused"].astype(bool) & ~out["is_st"].astype(bool) & (out["is_core"].astype(bool) | out["is_ext"].astype(bool))]

    # ---------- 价格工具 ----------
    def _row(self, d: pd.Timestamp, code: str):
        day = self.by_date.get(d)
        if day is None or code not in day.index:
            return None
        return day.loc[code]

    def _open_price(self, d: pd.Timestamp, code: str):
        r = self._row(d, code)
        if r is None:
            return None
        try:
            op = float(r["open"])
            if op > 0 and not np.isnan(op):
                if self.fill_mode == "next_vwap" and "volume" in r and float(r.get("volume", 0) or 0) > 0 and float(r.get("amount", 0) or 0) > 0:
                    return float(r["amount"]) / float(r["volume"])
                return op
        except (TypeError, ValueError):
            return None
        return None

    @property
    def fill_mode(self) -> str:
        return str(self.b.get("fill", "next_open"))

    # ---------- 主循环 ----------
    def run(self, score_fn=None, targets_fn=None, start: str | None = None, end: str | None = None,
            initial_cash: float | None = None, strategy_id: str = "s1", rebalance_days: int | None = None,
            enable_core: bool = True, enable_swing: bool = True, enable_short: bool | None = None,
            core_total: float | None = None, swing_total: float | None = None, risk_overlay: bool = True,
            max_days: int | None = None, trigger_fn=None,
           signal_fn=None, audit_log: list[dict] | None = None) -> BacktestResult:
        b = self.b
        cash = float(initial_cash if initial_cash is not None else b.get("initial_cash", 80000))
        init_cash = cash
        replay_mode = signal_fn is not None

        def _audit_reject(d, code: str, side: str, reason: str) -> None:
            if audit_log is not None:
                audit_log.append({"date": pd.Timestamp(d).strftime("%Y-%m-%d"), "code": str(code).zfill(6),
                                  "side": side, "status": "rejected", "reason": reason})
        lot = int(b.get("lot_size", 100))
        top_k = int(b.get("top_k", 50))
        core_k = int(b.get("top_k_core", 40))
        core_hold = int(b.get("min_hold_days_core", 20))
        buffer_enter = float(b.get("buffer_enter", 0.8))
        buffer_exit = float(b.get("buffer_exit", 1.5))
        max_weight = float(b.get("max_weight", 0.05))
        rebal = int(rebalance_days if rebalance_days is not None else b.get("rebalance_days", 5))
        uni_cfg = self.cfg.get("universe", {}).get("ext", {}) or {}
        ext_max_total = float(uni_cfg.get("max_total_weight", 0.20))
        ext_max_weight = float(uni_cfg.get("max_weight", 0.03))
        short_cfg = b.get("short", {}) or {}
        short_on = bool(short_cfg.get("enabled", True)) if enable_short is None else bool(enable_short)
        short_total_max = float(short_cfg.get("max_total_weight", 0.10))
        short_k = int(short_cfg.get("top_k", 5))
        swing_total = float(swing_total if swing_total is not None else (0.40 if enable_core else 1.0))
        core_total = float(core_total if core_total is not None else (1.0 - swing_total))
        if not enable_core:
            core_total = 0.0
            swing_total = float(swing_total if swing_total is not None else 1.0)
        if not enable_swing:
            swing_total = 0.0
            if enable_core:
                core_total = max(core_total, 0.9)

        # 阈值触发/事件驱动模式：可显式传入 trigger_fn，或在配置 signal_engine.mode=threshold_event 时自动构造
        threshold_mode = trigger_fn is not None
        se_cfg = self.cfg.get("signal_engine", {}) or {}
        if trigger_fn is None and score_fn is not None:
            if str(se_cfg.get("mode", "") or "").lower() == "threshold_event":
                from ..strategies.threshold import make_threshold_trigger_fn
                trigger_fn = make_threshold_trigger_fn(self.cfg, self.daily, score_fn)
                threshold_mode = True
        th_cfg = se_cfg.get("threshold", {}) or {}
        max_new_per_day = int(se_cfg.get("max_new_per_day", th_cfg.get("max_new_per_day", 0)) or 0)

        s = self.date_idx[self._norm_date(start)] if start else 0
        e = self.date_idx[self._norm_date(end)] if end else len(self.dates) - 1
        if max_days:
            e = min(e, s + max_days - 1)
        risk_cfg = self.cfg.get("risk", {}) or {}
        dd_half = float(risk_cfg.get("drawdown_half", 0.10))
        dd_stop = float(risk_cfg.get("drawdown_stop", 0.15))
        cooldown_days = int(risk_cfg.get("cooldown_days", 5))

        positions: dict[str, Position] = {}
        pending_buys: list[Target] = []
        pending_sells: list[dict] = []
        cash = float(cash)
        peak = cash
        cooldown = 0
        half_done = False
        stop_done = False
        eq_rows: list[dict] = []
        trade_rows: list[dict] = []
        hold_rows: list[dict] = []

        for i in range(s, e + 1):
            d = self.dates[i]
            # ============ 开盘：先卖后买 ============
            # 1) 1 日短线到期自动卖出（前一日及更早买入的 short 仓）
            for code, pos in list(positions.items()):
                if pos.holding_type == "short" and pos.entry_idx < i and not any(x["code"] == code for x in pending_sells):
                    pending_sells.append({"code": code, "reason": "short_expire", "shares": None})

            carried_sells: list[dict] = []
            sold_codes: set[str] = set()
            for order in pending_sells:
                code = order["code"]
                pos = positions.get(code)
                if pos is None:
                    continue
                r = self._row(d, code)
                ok, why = rules.can_sell(code, r, exclude_limit_down=bool(self.cfg.get("universe", {}).get("exclude_limit_down_sell", True)),
                                         exclude_paused=bool(self.cfg.get("universe", {}).get("exclude_paused", True)))
                if not ok:
                    _audit_reject(d, code, "sell", "no_open_price" if why == "paused" else why)
                    if replay_mode:
                        continue  # 信号回放审计：与模拟盘一致，当日不成交不顺延
                    order["last_block"] = why
                    carried_sells.append(order)
                    continue
                px = cost_mod.fill_price(float(r["open"]), "sell", self.costs)
                want = order.get("shares")
                sh = pos.shares if want is None else min(int(want), pos.shares)
                sh = rules.round_lot(sh, lot) if want is not None else pos.shares
                if sh <= 0:
                    continue
                amount = sh * px
                fee = cost_mod.trade_fee(amount, "sell", self.costs)
                proceeds = amount - fee
                cash += proceeds
                pnl = (px - pos.cost_price) * sh - fee
                trade_rows.append({
                    "date": d, "code": code, "side": "sell", "price": px, "shares": sh, "amount": amount,
                    "fees": fee, "holding_type": pos.holding_type, "strategy_id": pos.strategy_id,
                    "reason": order.get("reason", "signal"), "hold_days": i - pos.entry_idx, "pnl": pnl,
                    "entry_date": pos.entry_date,
                })
                sold_codes.add(code)
                if sh >= pos.shares:
                    del positions[code]
                else:
                    pos.shares -= sh
            pending_sells = carried_sells

            # 2) 买入（T+1 开盘）；风控停机或冷却期内不买
            carried_buys: list[Target] = []
            if cooldown > 0:
                pending_buys = []
            else:
                # 开盘总权益
                mv_open = 0.0
                for code, pos in positions.items():
                    op = self._open_price(d, code)
                    mv_open += pos.shares * (op if op else pos.last_price)
                equity_open = cash + mv_open
                ext_value = 0.0
                for code, pos in positions.items():
                    pf = self._pool_at(d)
                    if len(pf) and code in pf.index and "is_ext" in pf.columns and bool(pf.at[code, "is_ext"]):
                        op = self._open_price(d, code)
                        ext_value += pos.shares * (op if op else pos.last_price)
                short_value = sum(p.shares * p.last_price for p in positions.values() if p.holding_type == "short")
                for t in pending_buys:
                    code = t.code
                    if code in sold_codes or code in positions:
                        continue  # 已有持仓（不论哪本账）不重复加仓，避免跨账叠加超限
                    if t.holding_type == "short" and not short_on:
                        _audit_reject(d, code, "buy", "short_disabled")
                        continue
                    r = self._row(d, code)
                    ok, why = rules.can_buy(code, r, exclude_limit_up=bool(self.cfg.get("universe", {}).get("exclude_limit_up_buy", True)),
                                            exclude_paused=bool(self.cfg.get("universe", {}).get("exclude_paused", True)))
                    if not ok:
                        _audit_reject(d, code, "buy", "no_open_price" if why == "paused" else why)
                        if replay_mode:
                            continue
                        t.retries += 1
                        if t.retries <= 3:  # 顺延（最多 3 日）
                            carried_buys.append(t)
                        continue
                    pf = self._pool_at(d)
                    is_ext = bool(len(pf) and code in pf.index and "is_ext" in pf.columns and bool(pf.at[code, "is_ext"]))
                    is_core = bool(len(pf) and code in pf.index and "is_core" in pf.columns and bool(pf.at[code, "is_core"]))
                    w_cap = ext_max_weight if is_ext else max_weight
                    if t.holding_type == "short":
                        w_cap = min(w_cap, max_weight)
                        budget_short = max(0.0, short_total_max * equity_open - short_value)
                        budget = min(t.weight, w_cap) * equity_open
                        budget = min(budget, budget_short)
                    else:
                        budget = min(t.weight, w_cap) * equity_open
                        if is_ext:
                            budget = min(budget, max(0.0, ext_max_total * equity_open - ext_value))
                        if threshold_mode:
                            # 阈值模式为 swing 仓设置总仓位上限
                            swing_val = 0.0
                            for _c, _p in positions.items():
                                if _p.holding_type == "swing":
                                    _op = self._open_price(d, _c)
                                    swing_val += _p.shares * (_op if _op else _p.last_price)
                            budget = min(budget, max(0.0, swing_total * equity_open - swing_val))
                    if budget <= 0:
                        _audit_reject(d, code, "buy", "budget_too_small")
                        continue
                    px = cost_mod.fill_price(float(r["open"]), "buy", self.costs)
                    shares = rules.round_lot(budget / px, lot)
                    sh0 = shares
                    # 现金约束（含费用）
                    while shares > 0:
                        amount = shares * px
                        fee = cost_mod.trade_fee(amount, "buy", self.costs)
                        if amount + fee <= cash + 1e-6:
                            break
                        shares -= lot
                    if shares <= 0:
                        _audit_reject(d, code, "buy",
                                      "round_lot_zero" if sh0 <= 0 else "insufficient_cash")
                        continue
                    amount = shares * px
                    fee = cost_mod.trade_fee(amount, "buy", self.costs)
                    cash -= amount + fee
                    if code in positions:
                        pos = positions[code]
                        tot_cost = pos.cost_price * pos.shares + amount + fee
                        pos.shares += shares
                        pos.cost_price = tot_cost / pos.shares
                        pos.holding_type = t.holding_type
                    else:
                        positions[code] = Position(code=code, shares=shares, cost_price=(amount + fee) / shares,
                                                   holding_type=t.holding_type, strategy_id=t.strategy_id,
                                                   entry_idx=i, entry_date=d, last_price=px)
                    if is_ext:
                        ext_value += amount
                    if t.holding_type == "short":
                        short_value += amount
                    trade_rows.append({
                        "date": d, "code": code, "side": "buy", "price": px, "shares": shares, "amount": amount,
                        "fees": fee, "holding_type": t.holding_type, "strategy_id": t.strategy_id,
                        "reason": "signal", "hold_days": 0, "pnl": np.nan, "entry_date": d,
                    })
            pending_buys = carried_buys

            # ============ 收盘：估值 ============
            day = self.by_date.get(d)
            mv = 0.0
            exp_core = exp_swing = exp_short = exp_ext = 0.0
            pf_d = self._pool_at(d)
            for code, pos in positions.items():
                if day is not None and code in day.index:
                    cl = float(day.at[code, "close"])
                    if cl > 0 and not np.isnan(cl):
                        pos.last_price = cl
                val = pos.shares * pos.last_price
                mv += val
                if pos.holding_type == "core":
                    exp_core += val
                elif pos.holding_type == "short":
                    exp_short += val
                else:
                    exp_swing += val
                if len(pf_d) and code in pf_d.index and "is_ext" in pf_d.columns and bool(pf_d.at[code, "is_ext"]):
                    exp_ext += val
            equity = cash + mv
            peak = max(peak, equity)
            dd = 1.0 - equity / peak if peak > 0 else 0.0
            bench_val = np.nan
            if self.benchmark is not None and len(self.benchmark):
                bsub = self.benchmark[self.benchmark.index <= d]
                if len(bsub):
                    bench_val = float(bsub.iloc[-1])
            eq_rows.append({
                "date": d, "equity": equity, "cash": cash, "market_value": mv, "benchmark": bench_val,
                "drawdown": dd, "n_positions": len(positions),
                "exposure_core": exp_core / equity if equity > 0 else 0.0,
                "exposure_swing": exp_swing / equity if equity > 0 else 0.0,
                "exposure_short": exp_short / equity if equity > 0 else 0.0,
                "exposure_ext": exp_ext / equity if equity > 0 else 0.0,
            })

            # 风控（收盘后触发，次日开盘执行）
            if risk_overlay and equity > 0:
                if dd >= dd_stop and not stop_done:
                    pending_sells = [{"code": c, "reason": "risk_stop", "shares": None} for c in positions]
                    pending_buys = []
                    cooldown = cooldown_days
                    stop_done = True
                    half_done = True
                elif dd >= dd_half and not half_done and not stop_done:
                    half_orders = []
                    for c, p in positions.items():
                        half = rules.round_lot(p.shares / 2.0, lot)
                        if half > 0:
                            half_orders.append({"code": c, "reason": "risk_half", "shares": half})
                    pending_sells.extend(half_orders)
                    pending_buys = []
                    half_done = True
                if dd < dd_half * 0.5 and not stop_done:
                    half_done = False
                if dd <= 1e-9 and stop_done:
                    stop_done = False
                    half_done = False
            if cooldown > 0:
                cooldown -= 1

            # ============ 收盘后：生成次日信号 ============
            is_rebal = (i - s) % max(rebal, 1) == 0
            is_core_rebal = (i - s) % max(core_hold, 1) == 0
            if threshold_mode:
                ev = trigger_fn(d)
                new_sells: list[dict] = []
                new_buys: list[Target] = []
                if ev is not None and len(ev):
                    ev = ev.copy()
                    ev["code"] = ev["code"].astype(str).str.zfill(6)
                    ev["side"] = ev["side"].astype(str).str.lower()
                    if "score" not in ev.columns:
                        ev["score"] = 0.0
                    ev["score"] = pd.to_numeric(ev["score"], errors="coerce").fillna(0.0)
                    pending_sell_codes = {o["code"] for o in pending_sells}
                    for _, r in ev[ev["side"] == "sell"].iterrows():
                        c = str(r["code"])
                        if c in positions and c not in pending_sell_codes:
                            new_sells.append({"code": c, "reason": "threshold_exit", "shares": None})
                            pending_sell_codes.add(c)
                    uni = self._universe(d)
                    buy_ev = ev[ev["side"] == "buy"].sort_values(["score", "code"], ascending=[False, True])
                    pending_buy_codes = {t.code for t in pending_buys}
                    n_new = 0
                    for _, r in buy_ev.iterrows():
                        if max_new_per_day > 0 and n_new >= max_new_per_day:
                            break
                        c = str(r["code"])
                        if c in positions or c in sold_codes or c in pending_sell_codes or c in pending_buy_codes:
                            continue
                        if len(uni) and c not in uni.index:
                            continue
                        w = float(min(max_weight, swing_total)) if swing_total > 0 else 0.0
                        if w <= 0:
                            continue
                        new_buys.append(Target(code=c, weight=w, holding_type="swing",
                                               strategy_id=strategy_id, score=float(r["score"])))
                        pending_buy_codes.add(c)
                        n_new += 1
                pending_sells = [o for o in pending_sells if o["code"] in positions]
                pending_sells = self._merge_sells(pending_sells, new_sells)
                sell_codes = {o["code"] for o in pending_sells}
                pending_buys = [t for t in pending_buys if t.code not in sell_codes and t.code not in positions]
                have_buy = {t.code for t in pending_buys}
                for t in new_buys:
                    if t.code not in have_buy:
                        pending_buys.append(t)
                        have_buy.add(t.code)
            elif replay_mode:
                sig = signal_fn(d)
                if sig is not None and len(sig) and "code" in sig.columns and "action" in sig.columns:
                    sig_df = sig.copy()
                    sig_df["code"] = sig_df["code"].astype(str).str.zfill(6)
                    new_sells: list[dict] = []
                    new_buys: list[Target] = []
                    for _, r in sig_df.iterrows():
                        c = str(r["code"])
                        act = str(r["action"]).strip().lower()
                        if act in ("卖", "sell") or act.startswith("卖"):
                            if c in positions and not any(o["code"] == c for o in pending_sells):
                                new_sells.append({"code": c, "reason": "signal_sell", "shares": None})
                        elif act in ("买", "buy") or act.startswith("买"):
                            if c in positions or c in sold_codes or any(t.code == c for t in pending_buys):
                                continue
                            ht = str(r.get("holding_type", "swing") or "swing")
                            try:
                                tw = float(r.get("target_weight", max_weight))
                            except (TypeError, ValueError):
                                tw = max_weight
                            w = min(max(tw, 0.0), max_weight)
                            try:
                                sc = float(r.get("score", 0.0) or 0.0)
                            except (TypeError, ValueError):
                                sc = 0.0
                            sid_r = str(r.get("strategy_id", strategy_id) or strategy_id)
                            new_buys.append(Target(code=c, weight=w, holding_type=ht, strategy_id=sid_r, score=sc))
                    pending_sells = [o for o in pending_sells if o["code"] in positions]
                    pending_sells = self._merge_sells(pending_sells, new_sells)
                    sell_codes = {o["code"] for o in pending_sells}
                    pending_buys = [t for t in pending_buys if t.code not in sell_codes and t.code not in positions]
                    have_buy = {t.code for t in pending_buys}
                    for t in new_buys:
                        if t.code not in have_buy and t.code not in sell_codes and t.code not in positions:
                            pending_buys.append(t)
                            have_buy.add(t.code)
            elif is_rebal and (score_fn is not None or targets_fn is not None):
                if targets_fn is not None:
                    targets = targets_fn(d, {"positions": positions, "equity": equity, "cash": cash, "day": i})
                    wanted = {t.code for t in targets}
                    new_sells = [{"code": c, "reason": "rebalance_out", "shares": None} for c in positions if c not in wanted]
                    pending_sells = self._merge_sells(pending_sells, new_sells)
                    pending_buys = list(targets)
                else:
                    scores = score_fn(d)
                    if scores is None or len(scores) == 0:
                        continue
                    scores = pd.Series(scores).astype(float).dropna()
                    scores.index = scores.index.astype(str).str.zfill(6)
                    uni = self._universe(d)
                    codes = [c for c in uni.index if c in scores.index]
                    ranked = sorted(codes, key=lambda c: (-scores[c], c))
                    if len(ranked) == 0:
                        continue
                    new_sells: list[dict] = []
                    new_buys: list[Target] = []
                    # 成本曲线/权重按持仓分组
                    # --- swing ---
                    if enable_swing and swing_total > 0:
                        enter_k = max(1, int(round(top_k * buffer_enter)))
                        exit_k = max(enter_k, int(round(top_k * buffer_exit)))
                        ranked_sw = [c for c in ranked if bool(uni.at[c, "is_core"]) or bool(uni.at[c, "is_ext"])]
                        held_sw = [c for c, p in positions.items() if p.holding_type == "swing"]
                        desired = rules.apply_buffer(ranked_sw, held_sw, enter_k, exit_k)
                        desired = sorted(desired, key=lambda c: ranked_sw.index(c))[:max(top_k, len([c for c in held_sw if c in set(desired)]))]
                        w = swing_total / max(len(desired), 1)
                        for c in held_sw:
                            if c not in desired and c not in [x["code"] for x in pending_sells]:
                                new_sells.append({"code": c, "reason": "rebalance_out", "shares": None})
                        for c in desired:
                            if c not in positions:
                                new_buys.append(Target(code=c, weight=w, holding_type="swing", strategy_id=strategy_id,
                                                       score=float(scores.get(c, 0.0))))
                    # --- core ---
                    if enable_core and core_total > 0 and is_core_rebal:
                        core_ranked = [c for c in ranked if bool(uni.at[c, "is_core"])]
                        enter_kc = max(1, int(round(core_k * buffer_enter)))
                        exit_kc = max(enter_kc, int(round(core_k * buffer_exit)))
                        held_core = [c for c, p in positions.items() if p.holding_type == "core"]
                        desired_core = rules.apply_buffer(core_ranked, held_core, enter_kc, exit_kc)[:core_k]
                        # 最短持有 20 日：未满 core_hold 日的持仓强制保留
                        for c in held_core:
                            if c not in desired_core and (i - positions[c].entry_idx) < core_hold:
                                desired_core.append(c)
                        w = core_total / max(len(desired_core), 1)
                        for c in held_core:
                            if c not in desired_core and (i - positions[c].entry_idx) >= core_hold:
                                new_sells.append({"code": c, "reason": "core_rebalance", "shares": None})
                        for c in desired_core:
                            if c not in positions:
                                new_buys.append(Target(code=c, weight=w, holding_type="core", strategy_id=strategy_id,
                                                       score=float(scores.get(c, 0.0))))
                    # --- short（1 日短线）---
                    if short_on and short_total_max > 0:
                        # 短线仓选排名靠前、且未被 swing/core 占用的票（避免跨账叠加超限）
                        cand = [c for c in ranked if c not in positions]
                        k = min(short_k, len(cand))
                        pick = cand[:k]
                        if pick:
                            w = min(short_total_max / len(pick), max_weight)
                            for c in pick:
                                if c not in positions:
                                    new_buys.append(Target(code=c, weight=w, holding_type="short", strategy_id=f"{strategy_id}-short",
                                                           score=float(scores.get(c, 0.0))))
                    # 撤掉已不在持仓的旧卖单；合并新卖单
                    pending_sells = [o for o in pending_sells if o["code"] in positions]
                    pending_sells = self._merge_sells(pending_sells, new_sells)
                    pend_buy_codes = {t.code for t in new_buys}
                    pending_buys = [t for t in pending_buys if t.code in pend_buy_codes]
                    have_buy = {t.code for t in pending_buys}
                    pending_buys.extend([t for t in new_buys if t.code not in have_buy])
                    # 卖出的票不再买
                    sell_codes = {o["code"] for o in pending_sells}
                    pending_buys = [t for t in pending_buys if t.code not in sell_codes]

            # 调仓日记录持仓快照
            if (is_rebal or threshold_mode or replay_mode) and positions:
                for c, p in positions.items():
                    val = p.shares * p.last_price
                    hold_rows.append({"date": d, "code": c, "weight": val / equity if equity > 0 else 0.0,
                                      "holding_type": p.holding_type, "strategy_id": p.strategy_id,
                                      "is_core": bool(len(pf_d) and c in pf_d.index and bool(pf_d.at[c, "is_core"])),
                                      "is_ext": bool(len(pf_d) and c in pf_d.index and bool(pf_d.at[c, "is_ext"]))})

        eq = pd.DataFrame(eq_rows)
        if len(eq):
            eq["ret"] = eq["equity"].pct_change().fillna(eq["equity"].iloc[0] / init_cash - 1.0)
            if eq["benchmark"].notna().any():
                b0 = eq["benchmark"].dropna().iloc[0]
                eq["benchmark_nav"] = eq["benchmark"].ffill() / b0
                eq["benchmark_ret"] = eq["benchmark_nav"].pct_change().fillna(0.0)
                eq["excess_ret"] = eq["ret"] - eq["benchmark_ret"]
            else:
                eq["benchmark_nav"] = np.nan
                eq["benchmark_ret"] = 0.0
                eq["excess_ret"] = eq["ret"]
        trades = pd.DataFrame(trade_rows) if trade_rows else _empty_trades()
        holdings = pd.DataFrame(hold_rows) if hold_rows else pd.DataFrame(
            columns=["date", "code", "weight", "holding_type", "strategy_id", "is_core", "is_ext"])
        if self._pit_mode == "pit_per_date":
            snap_used = sorted({v for v in self._pit_used.values() if v})
            pit_meta = {
                "mode": self._pit_mode,
                "pit_enabled": bool(self._pit_used) and not self._pit_missing_dates,
                "pit_dates": len(self._pit_used),
                "missing_dates": len(self._pit_missing_dates),
                "missing_status": dict(self._pit_missing_status),
                "snapshot_dates_used": snap_used,
                "warnings": list(self._pit_warnings),
            }
        elif self._pit_mode == "fallback_static_non_pit":
            pit_meta = {"mode": self._pit_mode, "pit_enabled": False, "pit_dates": 0,
                        "missing_dates": 0, "missing_status": {"fallback_static_non_pit": "未找到 PIT 历史成分快照，降级为全市场静态池（非 PIT）"},
                        "snapshot_dates_used": [], "warnings": list(self._pit_warnings)}
        else:
            pit_meta = {"mode": self._pit_mode, "pit_enabled": False, "pit_dates": len(self._pit_used),
                        "missing_dates": len(self._pit_missing_dates),
                        "missing_status": dict(self._pit_missing_status),
                        "snapshot_dates_used": sorted({v for v in self._pit_used.values() if v}),
                        "warnings": list(self._pit_warnings)}
        return BacktestResult(equity=eq, trades=trades, holdings=holdings, initial_cash=init_cash,
                              cfg=self.cfg, pit_meta=pit_meta)

    def _norm_date(self, d) -> pd.Timestamp:
        d = pd.Timestamp(d).normalize()
        if d in self.date_idx:
            return d
        later = [x for x in self.dates if x >= d]
        if later:
            return later[0]
        return self.dates[-1]

    @staticmethod
    def _merge_sells(existing: list[dict], new: list[dict]) -> list[dict]:
        seen = {}
        for o in existing + new:
            if o["code"] not in seen:
                seen[o["code"]] = o
        return list(seen.values())


# ============================== CLI ==============================

def _load_or_make_data(cfg: dict, offline: bool = False) -> None:
    if not store.has_daily(cfg):
        from ..data.sync import cmd_data_sync
        import argparse

        cmd_data_sync(argparse.Namespace(cfg=cfg, offline=True, limit=60, start=None, end=None,
                                         with_aux=True, quality=False, date=None, json=False))


def cmd_backtest(args) -> int:
    cfg = args.cfg
    _load_or_make_data(cfg, offline=bool(getattr(args, "offline", False)))
    # 优先交给策略层（T-10 起的 strategies.baselines 提供 s1/s2/lgbm/overlay/evergreen 的统一入口）
    try:
        from ..strategies import baselines

        if hasattr(baselines, "cmd_backtest_strategy"):
            return int(baselines.cmd_backtest_strategy(cfg, args))
    except (ImportError, AttributeError):
        pass
    # T-06 兜底：20 日动量得分
    daily = store.read_daily(cfg, start=getattr(args, "start", None), end=getattr(args, "end", None))
    if len(daily) == 0:
        print("[liang] 无本地数据，回测中止")
        return 1
    cfg = dict(cfg)
    cfg["_root"] = cfg.get("_root")
    bench = auxdata.get_index_daily(cfg, cfg.get("backtest", {}).get("benchmark", "000906"))
    bench_s = bench.set_index("date")["close"] if len(bench) else None
    eng = BacktestEngine(cfg, daily, benchmark=bench_s)
    close_wide = daily.pivot_table(index="date", columns="code", values="close").sort_index()

    def score_fn(d):
        if d not in close_wide.index:
            return pd.Series(dtype=float)
        idx = close_wide.index.get_loc(d)
        if isinstance(idx, slice) or idx < 20:
            return pd.Series(dtype=float)
        return close_wide.iloc[idx] / close_wide.iloc[idx - 20] - 1.0

    res = eng.run(score_fn, start=getattr(args, "start", None), end=getattr(args, "end", None),
                  initial_cash=getattr(args, "capital", None), strategy_id=getattr(args, "strategy", "s1"))
    s = res.summary()
    print(f"[liang] 回测完成（{getattr(args, 'strategy', 's1')}）：期末 {s['final_equity']:.2f} 元，"
          f"总收益 {s['total_return']:.2%}，年化 {s['annual_return']:.2%}，最大回撤 {s['max_drawdown']:.2%}，成交 {s['trades']} 笔")
    out = getattr(args, "output", None)
    if out:
        from pathlib import Path

        Path(out).parent.mkdir(parents=True, exist_ok=True)
        res.equity.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"[liang] 净值曲线已写出：{out}")
    return 0