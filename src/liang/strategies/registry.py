"""策略注册表（DuckDB）：strategy_registry + strategy_events。

表 strategy_registry 字段（任务书 T-18）：
strategy_id, name, kind(时效型/常青型), holding_type, hypothesis, applicable_regime,
invalidation_rule, born_date, status, weight, last_eval_date, rolling_ic_60d,
rolling_excess_60d, drawdown, retire_reason, parent_id
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd

REGISTRY_COLS = ["strategy_id", "name", "kind", "holding_type", "hypothesis", "applicable_regime",
                 "invalidation_rule", "born_date", "status", "weight", "last_eval_date",
                 "rolling_ic_60d", "rolling_excess_60d", "drawdown", "retire_reason", "parent_id"]
EVENT_COLS = ["seq", "ts", "strategy_id", "from_status", "to_status", "reason", "actor"]
SPEC_COLS = ["strategy_id", "spec_json", "updated_at"]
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


def _open_duckdb(path):
    """打开 DuckDB 连接（DuckDB 2.0.1 / Windows 跨进程 WAL 兼容包装）。

    已知问题：进程内 close 后 DuckDB 内部仍缓存数据库实例，遗留的 .wal 是已 checkpoint 的旧文件头，
    下一个进程 connect 时因 checkpoint iteration 不一致抛 IOException（Failure while replaying WAL file）。
    处理：连接前若存在残留 .wal，先重命名为 .wal.stale 备份（不直接删除，防意外数据丢失），再连接；
    若连接仍报 IOException，清理 .wal 后重试。
    """
    import time as _t

    p = Path(path) if not isinstance(path, Path) else path
    wp = Path(str(p) + ".wal")
    if wp.exists() and p.exists():
        try:
            bak = Path(str(p) + ".wal.stale")
            if bak.exists():
                bak.unlink()
            wp.replace(bak)
        except OSError:
            pass
    last = None
    for _ in range(4):
        try:
            return duckdb.connect(str(p))
        except duckdb.IOException as e:
            last = e
            try:
                if wp.exists():
                    bak = Path(str(p) + ".wal.stale")
                    if bak.exists():
                        bak.unlink()
                    wp.replace(bak)
            except OSError:
                _t.sleep(0.2)
            _t.sleep(0.1)
    raise last if last is not None else RuntimeError(f"无法打开 DuckDB：{p}")


def _close_duckdb(con, path=None):
    """关闭连接：尽量 CHECKPOINT 并清理遗留 .wal（已 checkpoint 的 WAL 仅残留文件头，删除不影响已提交数据）。"""
    import time as _t

    if con is None:
        return
    try:
        con.execute("CHECKPOINT")
    except Exception:
        pass
    try:
        con.close()
    except Exception:
        pass
    if path is not None:
        wp = Path(str(Path(path)) + ".wal")
        for _ in range(3):
            try:
                if wp.exists():
                    wp.unlink()
                break
            except OSError:
                _t.sleep(0.1)


class StrategyRegistry:
    def __init__(self, cfg_or_path):
        self.path = _registry_path(cfg_or_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = _open_duckdb(self.path)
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
        # T-1285 策略规格表（兼容旧库：IF NOT EXISTS 自动补建）
        self.con.execute('''CREATE TABLE IF NOT EXISTS strategy_specs (
            strategy_id VARCHAR PRIMARY KEY, spec_json VARCHAR, updated_at VARCHAR)''')

    def close(self) -> None:
        _close_duckdb(getattr(self, "con", None), self.path)
        self.con = None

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

    # ------------------------------------------------------------------
    # 策略规格（T-1285）：spec_json 保存可执行候选规格，供在线打分路由读取
    # ------------------------------------------------------------------
    def set_spec(self, strategy_id: str, spec: dict) -> dict:
        """写入/覆盖策略规格。要求策略已登记且 spec 可 JSON 序列化（幂等 upsert）。"""
        sid = str(strategy_id).strip()
        if not sid:
            raise ValueError("strategy_id 不能为空")
        if self.get(sid) is None:
            raise KeyError(f"策略 {sid} 未登记，无法写入 spec")
        if not isinstance(spec, dict):
            raise ValueError("spec 必须是 dict")
        try:
            spec_json = json.dumps(spec, ensure_ascii=False, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as e:
            raise ValueError(f"spec 不可 JSON 序列化：{e}") from e
        now = datetime.now().isoformat(timespec="seconds")
        self.con.execute(
            "INSERT INTO strategy_specs (strategy_id, spec_json, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(strategy_id) DO UPDATE SET spec_json = excluded.spec_json, updated_at = excluded.updated_at",
            [sid, spec_json, now])
        return {"strategy_id": sid, "spec": json.loads(spec_json), "updated_at": now}

    def get_spec(self, strategy_id: str) -> dict | None:
        """读取策略规格；未设置或旧库缺表/JSON 损坏时返回 None（不抛异常）。"""
        try:
            row = self.con.execute(
                "SELECT spec_json FROM strategy_specs WHERE strategy_id = ?", [str(strategy_id)]).fetchone()
        except Exception:  # noqa: BLE001 兼容旧库
            return None
        if not row or row[0] is None:
            return None
        try:
            spec = json.loads(str(row[0]))
        except (TypeError, ValueError):
            return None
        return spec if isinstance(spec, dict) else None

    def get_spec_row(self, strategy_id: str) -> dict | None:
        """读取规格原始行（含 updated_at），未设置返回 None。"""
        try:
            df = self.con.execute(
                "SELECT strategy_id, spec_json, updated_at FROM strategy_specs WHERE strategy_id = ?",
                [str(strategy_id)]).df()
        except Exception:  # noqa: BLE001
            return None
        if not len(df):
            return None
        r = df.iloc[0].to_dict()
        try:
            r["spec"] = json.loads(str(r.get("spec_json") or "null"))
        except (TypeError, ValueError):
            r["spec"] = None
        return r

    def list_specs(self, status: str | None = "online") -> list[dict]:
        """列出已设置 spec 的策略（默认只返回 online）；每项 {strategy_id, status, weight, spec, updated_at}。"""
        try:
            df = self.con.execute(
                "SELECT s.strategy_id AS strategy_id, r.status AS status, r.weight AS weight, "
                "s.spec_json AS spec_json, s.updated_at AS updated_at "
                "FROM strategy_specs s LEFT JOIN strategy_registry r ON r.strategy_id = s.strategy_id "
                "ORDER BY s.strategy_id").df()
        except Exception:  # noqa: BLE001
            return []
        out: list[dict] = []
        for _, r in df.iterrows():
            st = r.get("status")
            if status is not None and str(st) != str(status):
                continue
            try:
                spec = json.loads(str(r.get("spec_json") or "null"))
            except (TypeError, ValueError):
                spec = None
            out.append({"strategy_id": str(r["strategy_id"]), "status": None if pd.isna(st) else str(st),
                        "weight": float(r.get("weight") or 0.0), "spec": spec,
                        "updated_at": str(r.get("updated_at") or "")})
        return out

    def specs_by_strategy(self, status: str | None = "online") -> dict[str, dict]:
        """{strategy_id: spec} 视图（默认 online）。"""
        return {x["strategy_id"]: x["spec"] for x in self.list_specs(status=status) if isinstance(x.get("spec"), dict)}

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