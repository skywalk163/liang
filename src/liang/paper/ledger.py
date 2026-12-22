"""虚拟账户台账（DuckDB）：账户净值、持仓、成交流水、手工成交对照、MISSED 记录。

表：
- account(date PK, cash, market_value, equity, benchmark, n_positions)  每日收盘快照
- positions(date, code, shares, cost_price, last_price, holding_type, entry_date, strategy_id)  某日收盘持仓
- trades(date, code, side, price, shares, amount, fees, holding_type, strategy_id, reason, pnl)  虚拟成交
- manual_fills(date, code, side, price, shares, fees, ref_price, ref_date, slippage_bp, note, created_at)  手工成交（单独分账，不计入虚拟净值）
- missed(date, stage, error, created_at)  缺跑/失败标记
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd

ACCOUNT_COLS = ["date", "cash", "market_value", "equity", "benchmark", "n_positions"]
POSITION_COLS = ["date", "code", "shares", "cost_price", "last_price", "holding_type", "entry_date", "strategy_id"]
TRADE_COLS = ["date", "code", "side", "price", "shares", "amount", "fees", "holding_type", "strategy_id", "reason", "pnl"]
MANUAL_COLS = ["date", "code", "side", "price", "shares", "fees", "ref_price", "ref_date", "slippage_bp", "note", "created_at"]
MISSED_COLS = ["date", "stage", "error", "created_at"]


def ledger_path(cfg: dict) -> Path:
    p = (cfg.get("paper", {}) or {}).get("ledger", "data/paper/ledger.duckdb")
    pp = Path(p)
    if not pp.is_absolute():
        pp = Path(cfg.get("_root", ".")) / pp
    pp.parent.mkdir(parents=True, exist_ok=True)
    return pp


class Ledger:
    def __init__(self, cfg_or_path):
        self.path = ledger_path(cfg_or_path) if isinstance(cfg_or_path, dict) else Path(cfg_or_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(self.path))
        self._init_schema()

    def _init_schema(self) -> None:
        c = self.con
        c.execute('CREATE TABLE IF NOT EXISTS account ("date" VARCHAR PRIMARY KEY, cash DOUBLE, market_value DOUBLE, equity DOUBLE, benchmark DOUBLE, n_positions INTEGER)')
        c.execute('CREATE TABLE IF NOT EXISTS positions ("date" VARCHAR, code VARCHAR, shares BIGINT, cost_price DOUBLE, last_price DOUBLE, holding_type VARCHAR, entry_date VARCHAR, strategy_id VARCHAR)')
        c.execute('CREATE TABLE IF NOT EXISTS trades ("date" VARCHAR, code VARCHAR, side VARCHAR, price DOUBLE, shares BIGINT, amount DOUBLE, fees DOUBLE, holding_type VARCHAR, strategy_id VARCHAR, reason VARCHAR, pnl DOUBLE)')
        c.execute('CREATE TABLE IF NOT EXISTS manual_fills ("date" VARCHAR, code VARCHAR, side VARCHAR, price DOUBLE, shares BIGINT, fees DOUBLE, ref_price DOUBLE, ref_date VARCHAR, slippage_bp DOUBLE, note VARCHAR, created_at VARCHAR)')
        c.execute('CREATE TABLE IF NOT EXISTS missed ("date" VARCHAR, stage VARCHAR, error VARCHAR, created_at VARCHAR)')

    def close(self) -> None:
        try:
            self.con.close()
        except Exception:
            pass

    # ---------------- 账户 ----------------
    def has_account(self, date) -> bool:
        ds = pd.Timestamp(date).strftime("%Y-%m-%d")
        n = self.con.execute('SELECT COUNT(*) FROM account WHERE "date" = ?', [ds]).fetchone()[0]
        return bool(n)

    def get_account(self, date=None) -> dict | None:
        if date is None:
            df = self.con.execute('SELECT * FROM account ORDER BY "date" DESC LIMIT 1').df()
        else:
            ds = pd.Timestamp(date).strftime("%Y-%m-%d")
            df = self.con.execute('SELECT * FROM account WHERE "date" = ?', [ds]).df()
        if len(df) == 0:
            return None
        return df.iloc[0].to_dict()

    def latest_account(self, before=None) -> dict | None:
        if before is None:
            return self.get_account(None)
        ds = pd.Timestamp(before).strftime("%Y-%m-%d")
        df = self.con.execute('SELECT * FROM account WHERE "date" < ? ORDER BY "date" DESC LIMIT 1', [ds]).df()
        return df.iloc[0].to_dict() if len(df) else None

    def get_positions(self, date=None) -> pd.DataFrame:
        if date is None:
            acc = self.get_account(None)
            if acc is None:
                return pd.DataFrame(columns=POSITION_COLS)
            date = acc["date"]
        ds = pd.Timestamp(date).strftime("%Y-%m-%d")
        df = self.con.execute('SELECT * FROM positions WHERE "date" = ? ORDER BY code', [ds]).df()
        if len(df):
            df["code"] = df["code"].astype(str).str.zfill(6)
        return df

    def save_state(self, date, cash: float, positions: list[dict], market_value: float, equity: float,
                   benchmark: float | None = None) -> None:
        """幂等保存某日收盘状态（先删后插）。"""
        ds = pd.Timestamp(date).strftime("%Y-%m-%d")
        c = self.con
        c.execute('DELETE FROM account WHERE "date" = ?', [ds])
        c.execute('DELETE FROM positions WHERE "date" = ?', [ds])
        c.execute('INSERT INTO account VALUES (?,?,?,?,?,?)',
                  [ds, float(cash), float(market_value), float(equity),
                   float(benchmark) if benchmark is not None else None, int(len(positions))])
        for p in positions:
            c.execute('INSERT INTO positions VALUES (?,?,?,?,?,?,?,?)',
                      [ds, str(p["code"]).zfill(6), int(p["shares"]), float(p["cost_price"]), float(p["last_price"]),
                       str(p.get("holding_type", "swing")), str(p.get("entry_date", ds)), str(p.get("strategy_id", "s1"))])

    def equity_series(self) -> pd.DataFrame:
        df = self.con.execute('SELECT * FROM account ORDER BY "date"').df()
        return df[ACCOUNT_COLS] if len(df) else pd.DataFrame(columns=ACCOUNT_COLS)

    # ---------------- 成交 ----------------
    def add_trades(self, trades: list[dict]) -> None:
        for t in trades:
            self.con.execute('INSERT INTO trades VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                             [pd.Timestamp(t["date"]).strftime("%Y-%m-%d"), str(t["code"]).zfill(6), str(t["side"]),
                              float(t["price"]), int(t["shares"]), float(t["amount"]), float(t.get("fees", 0.0)),
                              str(t.get("holding_type", "swing")), str(t.get("strategy_id", "s1")),
                              str(t.get("reason", "")), float(t.get("pnl", 0.0))])

    def trades(self, date=None) -> pd.DataFrame:
        if date is None:
            df = self.con.execute('SELECT * FROM trades ORDER BY "date", code, side').df()
        else:
            ds = pd.Timestamp(date).strftime("%Y-%m-%d")
            df = self.con.execute('SELECT * FROM trades WHERE "date" = ? ORDER BY code, side', [ds]).df()
        if len(df) == 0:
            return pd.DataFrame(columns=TRADE_COLS)
        df["code"] = df["code"].astype(str).str.zfill(6)
        return df

    # ---------------- 手工成交对照 ----------------
    def add_manual_fill(self, rec: dict) -> None:
        self.con.execute('INSERT INTO manual_fills VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                         [rec["date"], str(rec["code"]).zfill(6), rec["side"], float(rec["price"]), int(rec["shares"]),
                          float(rec.get("fees", 0.0)), (float(rec["ref_price"]) if rec.get("ref_price") is not None and pd.notna(rec.get("ref_price")) else None),
                          rec.get("ref_date"), (float(rec["slippage_bp"]) if rec.get("slippage_bp") is not None and pd.notna(rec.get("slippage_bp")) else None),
                          rec.get("note", ""), rec.get("created_at") or datetime.now().isoformat(timespec="seconds")])

    def manual_fills(self, date=None) -> pd.DataFrame:
        if date is None:
            df = self.con.execute('SELECT * FROM manual_fills ORDER BY "date", code').df()
        else:
            ds = pd.Timestamp(date).strftime("%Y-%m-%d")
            df = self.con.execute('SELECT * FROM manual_fills WHERE "date" = ? ORDER BY code', [ds]).df()
        if len(df) == 0:
            return pd.DataFrame(columns=MANUAL_COLS)
        df["code"] = df["code"].astype(str).str.zfill(6)
        return df

    # ---------------- MISSED ----------------
    def record_missed(self, date, stage: str, error: str) -> None:
        ds = pd.Timestamp(date).strftime("%Y-%m-%d") if not isinstance(date, str) or len(str(date)) == 10 else str(date)
        n = self.con.execute('SELECT COUNT(*) FROM missed WHERE "date" = ? AND stage = ?', [ds, str(stage)]).fetchone()[0]
        if n:
            return
        self.con.execute('INSERT INTO missed VALUES (?,?,?,?)', [ds, str(stage), str(error)[:500], datetime.now().isoformat(timespec="seconds")])

    def missed(self, date=None) -> pd.DataFrame:
        if date is None:
            df = self.con.execute('SELECT * FROM missed ORDER BY "date", stage').df()
        else:
            ds = pd.Timestamp(date).strftime("%Y-%m-%d")
            df = self.con.execute('SELECT * FROM missed WHERE "date" = ? ORDER BY stage', [ds]).df()
        return df if len(df) else pd.DataFrame(columns=MISSED_COLS)