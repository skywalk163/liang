"""策略注册表（DuckDB）：strategy_registry + strategy_events。

表 strategy_registry 字段（任务书 T-18）：
strategy_id, name, kind(时效型/常青型), holding_type, hypothesis, applicable_regime,
invalidation_rule, born_date, status, weight, last_eval_date, rolling_ic_60d,
rolling_excess_60d, drawdown, retire_reason, parent_id
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd

REGISTRY_COLS = ["strategy_id", "name", "kind", "holding_type", "hypothesis", "applicable_regime",
                 "invalidation_rule", "born_date", "status", "weight", "last_eval_date",
                 "rolling_ic_60d", "rolling_excess_60d", "drawdown", "retire_reason", "parent_id"]
EVENT_COLS = ["seq", "ts", "strategy_id", "from_status", "to_status", "reason", "actor"]
_DEFAULTS = {"name": "", "kind": "时效型", "holding_type": "swing", "hypothesis": "", "applicable_regime": "all",
             "invalidation_rule": "", "born_date": "", "status": "candidate", "weight": 0.0, "last_eval_date": None,
             "rolling_ic_60d": None, "rolling_excess_60d": None, "drawdown": None, "retire_reason": "", "parent_id": None}
_UPDATABLE = {"name", "kind", "holding_type", "hypothesis", "applicable_regime", "invalidation_rule", "born_date",
              "status", "weight", "last_eval_date", "rolling_ic_60d", "rolling_excess_60d", "drawdown",
              "retire_reason", "parent_id"}


def _registry_path(cfg_or_path) -> Path:
    if isinstance(cfg_or_path, dict):
        p = (cfg_or_path.get("registry", {}) or {}).get("path", "data/strategies/registry.duckdb")
        pp = Path(p)
        if not pp.is_absolute():
            pp = Path(cfg_or_path.get("_root", ".")) / pp
        return pp
    return Path(cfg_or_path)


class StrategyRegistry:
    def __init__(self, cfg_or_path):
        self.path = _registry_path(cfg_or_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(self.path))
        self._init_schema()

    def _init_schema(self) -> None:
        self.con.execute('''CREATE TABLE IF NOT EXISTS strategy_registry (
            strategy_id VARCHAR PRIMARY KEY, name VARCHAR, kind VARCHAR, holding_type VARCHAR,
            hypothesis VARCHAR, applicable_regime VARCHAR, invalidation_rule VARCHAR, born_date VARCHAR,
            status VARCHAR, weight DOUBLE, last_eval_date VARCHAR, rolling_ic_60d DOUBLE,
            rolling_excess_60d DOUBLE, drawdown DOUBLE, retire_reason VARCHAR, parent_id VARCHAR)''')
        self.con.execute('''CREATE TABLE IF NOT EXISTS strategy_events (
            seq BIGINT, ts VARCHAR, strategy_id VARCHAR, from_status VARCHAR, to_status VARCHAR,
            reason VARCHAR, actor VARCHAR)''')

    def close(self) -> None:
        try:
            self.con.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    def register(self, strategy_id: str, **fields) -> dict:
        """登记新策略（默认 candidate）；strategy_id 已存在则报错。"""
        sid = str(strategy_id).strip()
        if not sid:
            raise ValueError("strategy_id 不能为空")
        if self.get(sid) is not None:
            raise ValueError(f"策略 {sid} 已登记")
        rec = {**_DEFAULTS, **{k: v for k, v in fields.items() if k in _UPDATABLE}}
        if not rec["born_date"]:
            rec["born_date"] = datetime.now().strftime("%Y-%m-%d")
        self.con.execute(f'INSERT INTO strategy_registry VALUES ({",".join(["?"] * len(REGISTRY_COLS))})',
                         [sid] + [rec[c] for c in REGISTRY_COLS[1:]])
        self.log_event(sid, None, rec["status"], "登记", actor="registry")
        return self.get(sid)

    def get(self, strategy_id: str) -> dict | None:
        df = self.con.execute('SELECT * FROM strategy_registry WHERE strategy_id = ?', [str(strategy_id)]).df()
        return df.iloc[0].to_dict() if len(df) else None

    def list(self, status: str | None = None, kind: str | None = None) -> pd.DataFrame:
        df = self.con.execute('SELECT * FROM strategy_registry ORDER BY strategy_id').df()
        if status:
            df = df[df["status"] == status]
        if kind:
            df = df[df["kind"] == kind]
        return df[REGISTRY_COLS].reset_index(drop=True) if len(df) else pd.DataFrame(columns=REGISTRY_COLS)

    def count(self, status: str | None = None) -> int:
        return int(len(self.list(status=status)))

    def update(self, strategy_id: str, **fields) -> dict:
        if self.get(strategy_id) is None:
            raise KeyError(f"策略 {strategy_id} 未登记")
        sets, vals = [], []
        for k, v in fields.items():
            if k not in _UPDATABLE:
                raise ValueError(f"不可更新字段：{k}")
            sets.append(f"{k} = ?")
            vals.append(v)
        if sets:
            self.con.execute(f'UPDATE strategy_registry SET {", ".join(sets)} WHERE strategy_id = ?', vals + [str(strategy_id)])
        return self.get(strategy_id)

    def next_seq(self) -> int:
        v = self.con.execute('SELECT COALESCE(MAX(seq), 0) FROM strategy_events').fetchone()[0]
        return int(v) + 1

    def log_event(self, strategy_id: str, from_status: str | None, to_status: str, reason: str = "",
                  actor: str = "lifecycle") -> None:
        self.con.execute('INSERT INTO strategy_events VALUES (?,?,?,?,?,?,?)',
                         [self.next_seq(), datetime.now().isoformat(timespec="seconds"), str(strategy_id),
                          from_status, to_status, reason, actor])

    def events(self, strategy_id: str | None = None) -> pd.DataFrame:
        if strategy_id is None:
            df = self.con.execute('SELECT * FROM strategy_events ORDER BY seq').df()
        else:
            df = self.con.execute('SELECT * FROM strategy_events WHERE strategy_id = ? ORDER BY seq', [str(strategy_id)]).df()
        return df[EVENT_COLS] if len(df) else pd.DataFrame(columns=EVENT_COLS)