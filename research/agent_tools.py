#!/usr/bin/env python
"""研究流水线 Agent/MCP 工具接口（liang-research agent tools）。

把 ``research/pipeline.py`` 的既有研究队列/实验记录/候选生成能力封装为**只读查询 + 受控写入**
的 JSON 可序列化工具，供外部 Agent 或 MCP 客户端通过 stdio JSON-RPC 调用。

合规边界（硬红线）
------------------
* 仅做本地虚拟研究与记录查询（回测 / paper 仿真 / 研究队列），**不联网**；
* 禁止真实资金、实盘、券商委托、程序化/高频交易通道；
* 不允许删除或修改生产账本（``data/paper/ledger.duckdb``、生产 ``strategy_registry``）；
* 所有写操作默认 dry-run，必须显式 ``dry_run=false`` 且 ``confirm_write=true``
  （或 ``confirm_run=true``）才会写入研究队列/实验记录，且受周配额与单次低配额限制；
* 输出不构成任何投资建议。

使用方式
--------
* Python: ``from research.agent_tools import ResearchAgentTools, list_tools, call_tool``
* CLI:    ``python research/agent_tools.py --list-tools``
           ``python research/agent_tools.py --call research_query_candidates --args '{"status":"backtest_pass"}'``
* MCP:    ``python research/agent_tools.py --stdio``（逐行 JSON-RPC 2.0：
           ``initialize`` / ``tools/list`` / ``tools/call`` / ``ping``）
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
_RESEARCH_DIR = Path(__file__).resolve().parent
if str(_RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(_RESEARCH_DIR))

import duckdb  # noqa: E402

from liang import config as _config  # noqa: E402


def _load_pipeline():
    """动态加载 research/pipeline.py（与既有测试加载方式一致，避免模块名冲突）。"""
    mod = sys.modules.get("liang_research_pipeline")
    if mod is not None:
        return mod
    spec = importlib.util.spec_from_file_location(
        "liang_research_pipeline", _RESEARCH_DIR / "pipeline.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["liang_research_pipeline"] = mod
    spec.loader.exec_module(mod)
    return mod


P = _load_pipeline()

COMPLIANCE_BOUNDARIES: dict[str, Any] = {
    "scope": "纯本地虚拟研究与记录查询（回测 / paper 仿真 / 研究队列），不联网、不接券商",
    "real_money": "forbidden",
    "broker_api": "none",
    "programmatic_or_hft": "forbidden",
    "forbidden_actions": [
        "真实资金 / 实盘交易",
        "券商委托 / 程序化或高频交易通道",
        "删除或篡改生产账本（data/paper/ledger.duckdb、生产策略注册表）",
        "对外网络请求 / 远程下单",
    ],
    "writes": "仅研究队列与实验记录；默认 dry-run，需 dry_run=false 且 confirm_write/confirm_run=true 显式开启",
    "disclaimer": "输出仅用于本地研究与记录查询，不构成投资建议",
}

# 禁止类工具名关键字（任何涉及真钱/实盘/券商委托/删除账本的调用直接结构化拒绝）
_FORBIDDEN_TOOL_KEYWORDS = (
    "broker", "order", "trade", "real_money", "live", "withdraw",
    "delete", "ledger", "hft", "realtime_order",
)

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "list_tools",
        "description": "列出可用的研究流水线工具、输入 JSON Schema 与合规边界（只读）。",
        "read_only": True,
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "research_query_candidates",
        "description": "只读查询研究队列/候选状态（可按 status、week、candidate_id、verdict、limit 过滤）。",
        "read_only": True,
        "inputSchema": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "description": "候选状态，如 pre_registered/backtest_pass/rejected/paper"},
                "week": {"type": "string", "description": "周标签，如 2025W02"},
                "candidate_id": {"type": "string", "description": "候选 ID"},
                "verdict": {"type": "string", "description": "评审结论，如 rejected/backtest_pass"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 1000, "description": "最多返回条数，默认 200"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "research_query_experiment_log",
        "description": "只读查询实验记录 docs/实验记录.md（可按 candidate_id、verdict、limit 过滤）。",
        "read_only": True,
        "inputSchema": {
            "type": "object",
            "properties": {
                "candidate_id": {"type": "string"},
                "verdict": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 1000},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "research_get_verdict",
        "description": "读取指定候选的回测评审/判决结果（队列指标 + 实验记录最近一条）；只读。",
        "read_only": True,
        "inputSchema": {
            "type": "object",
            "properties": {
                "candidate_id": {"type": "string", "description": "候选 ID"},
            },
            "required": ["candidate_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "research_generate_candidates",
        "description": "受限随机生成研究候选（纯计算、不写队列/日志，只读）。",
        "read_only": True,
        "inputSchema": {
            "type": "object",
            "properties": {
                "n": {"type": "integer", "minimum": 0, "maximum": 10, "description": "生成数量，默认 1"},
                "seed": {"type": "integer", "description": "随机种子（可复现）"},
                "week": {"type": "string", "description": "周标签，缺省当前周"},
                "enable_threshold": {"type": "boolean", "description": "是否允许生成阈值触发候选"},
                "threshold_prob": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "research_pre_register",
        "description": ("受控预注册候选：默认 dry_run=true 只返回计划、不写任何文件；"
                        "只有 dry_run=false 且 confirm_write=true 才写入研究队列并追加实验记录留痕；"
                        "受每周新候选配额限制。"),
        "read_only": False,
        "inputSchema": {
            "type": "object",
            "properties": {
                "candidate": {"type": "object", "description": "显式候选 dict（含 candidate_id 与预注册必需字段）"},
                "n": {"type": "integer", "minimum": 1, "maximum": 5, "description": "缺省自动生成候选数量，默认 1"},
                "seed": {"type": "integer"},
                "week": {"type": "string"},
                "enable_threshold": {"type": "boolean"},
                "threshold_prob": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "dry_run": {"type": "boolean", "description": "默认 true（不写入）"},
                "confirm_write": {"type": "boolean", "description": "真正写入时必须显式 true"},
                "now": {"type": "string", "description": "用于周标签/时间戳的 ISO 日期"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "research_run_weekly",
        "description": ("受控触发虚拟研究周度流程：默认 dry_run=true 且低配额（单次最多 2 个候选）；"
                        "只有 dry_run=false 且 confirm_run=true 才真正写研究队列/实验记录；"
                        "仅本地虚拟研究，离线默认 true。"),
        "read_only": False,
        "inputSchema": {
            "type": "object",
            "properties": {
                "dry_run": {"type": "boolean", "description": "默认 true（只做计划，不写任何文件）"},
                "confirm_run": {"type": "boolean", "description": "真正运行周度流程时必须显式 true"},
                "n_candidates": {"type": "integer", "minimum": 1, "maximum": 5,
                                 "description": "候选数（会被低配额上限截断，默认 2）"},
                "seed": {"type": "integer"},
                "now": {"type": "string", "description": "用于周标签的 ISO 日期"},
                "offline": {"type": "boolean", "description": "离线模式，默认 true"},
                "time_limit_min": {"type": "number", "minimum": 0},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "research_get_compliance",
        "description": "返回研究接口的合规边界与红线说明（纯虚拟研究、不碰真钱、不构成投资建议）。",
        "read_only": True,
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
]


class ToolError(Exception):
    """结构化工具错误（由 dispatcher 转为 JSON 错误返回，不向调用方裸抛）。"""

    def __init__(self, code: str, message: str, details: Any = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.details = details

    def to_dict(self) -> dict[str, Any]:
        err: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.details is not None:
            err["details"] = _json_safe(self.details)
        return {"ok": False, "error": err}


def _json_safe(obj: Any) -> Any:
    """递归转成可 JSON 序列化的纯 Python 对象（NaN/inf → None）。"""
    if obj is None:
        return None
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, pd.DataFrame):
        return [_json_safe(r) for r in obj.to_dict("records")]
    if isinstance(obj, pd.Series):
        return [_json_safe(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset, np.ndarray)):
        return [_json_safe(x) for x in list(obj)]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return None if (math.isnan(fv) or math.isinf(fv)) else fv
    if isinstance(obj, Path):
        return str(obj)
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(obj, (str, bytes)):
        return obj.decode("utf-8", "ignore") if isinstance(obj, bytes) else obj
    return str(obj)


def _parse_json_field(value: Any) -> Any:
    if isinstance(value, str):
        s = value.strip()
        if s[:1] in ("{", "["):
            try:
                return json.loads(s)
            except ValueError:
                return value
    return value


def _queue_db_path(cfg: Mapping[str, Any]) -> Path:
    """与 pipeline._queue_path 一致的路径计算，但**不创建目录**（只读安全）。"""
    return Path(cfg.get("_root", ".")) / "data" / "research" / "research.duckdb"


def _log_file_path(cfg: Mapping[str, Any]) -> Path:
    p = P.research_params(dict(cfg))["experiment_log"]
    lp = Path(p)
    if not lp.is_absolute():
        lp = Path(cfg.get("_root", ".")) / lp
    return lp


def _read_queue_rows(cfg: Mapping[str, Any]) -> tuple[list[dict[str, Any]], bool]:
    """只读读取 research_queue 全部记录。队列不存在时返回 ([], False)，不创建任何文件。"""
    path = _queue_db_path(cfg)
    if not path.exists():
        return [], False
    cache = getattr(P, "_CONN_CACHE", {}) or {}
    key = str(path.resolve())
    con = cache.get(key)
    close_after = False
    if con is None:
        try:
            con = duckdb.connect(str(path), read_only=True)
            close_after = True
        except Exception:  # noqa: BLE001
            try:
                con = duckdb.connect(str(path))
                close_after = True
            except Exception:
                return [], False
    try:
        tables = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
        if "research_queue" not in tables:
            return [], True
        df = con.execute("SELECT * FROM research_queue ORDER BY created_at, candidate_id").df()
        return [_json_safe(r) for r in df.to_dict("records")], True
    except Exception:  # noqa: BLE001
        return [], True
    finally:
        if close_after:
            try:
                con.close()
            except Exception:
                pass


def _decode_candidate_row(rec: Mapping[str, Any]) -> dict[str, Any]:
    out = _json_safe(dict(rec))
    for k in ("factors", "filter_params"):
        if k in out:
            out[k] = _parse_json_field(out[k])
    return out


def _parse_metric(value: Any) -> float | None:
    s = str(value).strip() if value is not None else ""
    if s in ("", "—", "-", "N/A", "nan", "None"):
        return None
    try:
        if s.endswith("%"):
            return float(s[:-1]) / 100.0
        f = float(s)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except ValueError:
        return None


_LOG_COLUMN_MAP = {
    "日期": "date", "候选": "candidate_id", "假设": "hypothesis", "参数": "params",
    "样本内IC": "ins_ic", "样本外IC": "oos_ic", "样本外超额": "excess_annual",
    "最大回撤": "max_drawdown", "结论": "verdict", "晋级": "promoted",
}


def _parse_experiment_log(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    header: list[str] | None = None
    records: list[dict[str, Any]] = []
    for raw in lines:
        s = raw.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if all(set(c) <= set("-: ") for c in cells) and any(c for c in cells):
            continue  # 分隔行
        if header is None:
            keys = [_LOG_COLUMN_MAP.get(c, c) for c in cells]
            if "candidate_id" in keys or "候选" in " ".join(cells):
                header = keys
            continue
        if len(cells) != len(header):
            continue
        rec: dict[str, Any] = {}
        for k, v in zip(header, cells):
            if k in ("ins_ic", "oos_ic", "excess_annual", "max_drawdown"):
                rec[k] = _parse_metric(v)
            else:
                rec[k] = v
        records.append(rec)
    return records


def _validate_against_schema(args: Any, schema: Mapping[str, Any], tool_name: str) -> dict[str, Any]:
    """轻量 JSON Schema 校验：类型/必填/未知字段/数值范围；失败抛 ToolError。"""
    if args is None:
        args = {}
    if not isinstance(args, Mapping):
        raise ToolError("invalid_args", f"工具 {tool_name} 的 arguments 必须是 JSON 对象")
    args = dict(args)
    props = schema.get("properties", {}) or {}
    required = list(schema.get("required", []) or [])
    if schema.get("additionalProperties") is False:
        unknown = [k for k in args.keys() if k not in props]
        if unknown:
            raise ToolError("unknown_param", f"工具 {tool_name} 收到未声明的参数: {', '.join(map(str, unknown))}",
                            {"unknown_params": unknown, "allowed_params": list(props.keys())})
    missing = [k for k in required if k not in args or args[k] is None]
    if missing:
        raise ToolError("missing_param", f"工具 {tool_name} 缺少必填参数: {', '.join(missing)}",
                        {"missing_params": missing})
    type_map = {
        "string": (str,),
        "integer": (int,),
        "number": (int, float),
        "boolean": (bool,),
        "object": (Mapping,),
        "array": (list, tuple),
    }
    for key, val in args.items():
        ps = props.get(key)
        if not isinstance(ps, Mapping):
            continue
        typ = ps.get("type")
        if typ in type_map:
            ok = isinstance(val, type_map[typ])
            if typ in ("integer", "number") and isinstance(val, bool):
                ok = False
            if not ok:
                raise ToolError("invalid_param",
                                f"参数 {key} 类型错误：期望 {typ}，实际 {type(val).__name__}",
                                {"param": key, "expected_type": typ})
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            if "minimum" in ps and val < ps["minimum"]:
                raise ToolError("invalid_param", f"参数 {key}={val} 小于最小值 {ps['minimum']}",
                                {"param": key, "minimum": ps["minimum"]})
            if "maximum" in ps and val > ps["maximum"]:
                raise ToolError("invalid_param", f"参数 {key}={val} 大于最大值 {ps['maximum']}",
                                {"param": key, "maximum": ps["maximum"]})
    return args


class ResearchAgentTools:
    """研究流水线 Agent/MCP 工具集（绑定一个 cfg 根目录，默认配置来自 liang.config）。"""

    def __init__(self, cfg: Mapping[str, Any] | None = None):
        if cfg is None:
            cfg = _config.load_config()
        else:
            cfg = copy.deepcopy(dict(cfg))
            cfg.setdefault("_root", str(_config.repo_root()))
        self.cfg: dict[str, Any] = cfg
        self._handlers = {
            "list_tools": self._tool_list_tools,
            "research_query_candidates": self._tool_query_candidates,
            "research_query_experiment_log": self._tool_query_experiment_log,
            "research_get_verdict": self._tool_get_verdict,
            "research_generate_candidates": self._tool_generate_candidates,
            "research_pre_register": self._tool_pre_register,
            "research_run_weekly": self._tool_run_weekly,
            "research_get_compliance": self._tool_get_compliance,
        }

    # -- 元信息 -------------------------------------------------------------
    @staticmethod
    def tool_specs() -> list[dict[str, Any]]:
        return copy.deepcopy(TOOL_SPECS)

    def list_tools(self) -> dict[str, Any]:
        tools = [{
            "name": s["name"],
            "description": s["description"],
            "inputSchema": copy.deepcopy(s["inputSchema"]),
            "read_only": bool(s.get("read_only", True)),
            "annotations": {"readOnlyHint": bool(s.get("read_only", True))},
        } for s in TOOL_SPECS]
        return {
            "ok": True,
            "count": len(tools),
            "tools": tools,
            "compliance": copy.deepcopy(COMPLIANCE_BOUNDARIES),
        }

    def call(self, name: str, args: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """统一调用入口：参数校验 + 异常兜底，始终返回 JSON 可序列化 dict。"""
        if not isinstance(name, str) or not name.strip():
            return ToolError("invalid_args", "工具名必须是非空字符串").to_dict()
        tool_name = name.strip()
        spec = next((s for s in TOOL_SPECS if s["name"] == tool_name), None)
        if spec is None:
            low = tool_name.lower()
            if any(k in low for k in _FORBIDDEN_TOOL_KEYWORDS):
                return ToolError(
                    "forbidden_tool",
                    f"禁止调用 {tool_name}：本接口仅支持本地虚拟研究与记录查询，"
                    "禁止真实资金/实盘/券商委托/删除生产账本类操作",
                ).to_dict()
            return ToolError("unknown_tool", f"未知工具: {tool_name}",
                             {"available_tools": [s["name"] for s in TOOL_SPECS]}).to_dict()
        try:
            clean_args = _validate_against_schema(args, spec["inputSchema"], tool_name)
            result = self._handlers[tool_name](clean_args)
            return _json_safe(result)
        except ToolError as exc:
            return exc.to_dict()
        except Exception as exc:  # noqa: BLE001 任何异常均结构化返回，不崩溃
            return ToolError("internal_error", f"{type(exc).__name__}: {exc}").to_dict()

    # -- 工具实现 -----------------------------------------------------------
    def _tool_list_tools(self, args: Mapping[str, Any]) -> dict[str, Any]:
        return self.list_tools()

    def _tool_get_compliance(self, args: Mapping[str, Any]) -> dict[str, Any]:
        return {"ok": True, "boundaries": copy.deepcopy(COMPLIANCE_BOUNDARIES)}

    def _tool_query_candidates(self, args: Mapping[str, Any]) -> dict[str, Any]:
        rows, exists = _read_queue_rows(self.cfg)
        out = []
        for r in rows:
            if args.get("status") is not None and str(r.get("status") or "") != str(args["status"]):
                continue
            if args.get("week") is not None and str(r.get("week") or "") != str(args["week"]):
                continue
            if args.get("candidate_id") is not None and str(r.get("candidate_id") or "") != str(args["candidate_id"]):
                continue
            if args.get("verdict") is not None and str(r.get("verdict") or "") != str(args["verdict"]):
                continue
            out.append(_decode_candidate_row(r))
        limit = int(args.get("limit", 200))
        out = out[:limit]
        return {"ok": True, "read_only": True, "queue_exists": bool(exists),
                "count": len(out), "candidates": out}

    def _tool_query_experiment_log(self, args: Mapping[str, Any]) -> dict[str, Any]:
        path = _log_file_path(self.cfg)
        records = _parse_experiment_log(path)
        if args.get("candidate_id") is not None:
            records = [r for r in records if str(r.get("candidate_id") or "") == str(args["candidate_id"])]
        if args.get("verdict") is not None:
            records = [r for r in records if str(r.get("verdict") or "") == str(args["verdict"])]
        limit = int(args.get("limit", 200))
        records = records[-limit:] if limit > 0 else []
        return {"ok": True, "read_only": True, "exists": bool(path.exists()),
                "path": str(path), "count": len(records), "records": _json_safe(records)}

    def _tool_get_verdict(self, args: Mapping[str, Any]) -> dict[str, Any]:
        cid = str(args["candidate_id"]).strip()
        if not cid:
            raise ToolError("invalid_param", "candidate_id 不能为空", {"param": "candidate_id"})
        rows, _exists = _read_queue_rows(self.cfg)
        row = next((r for r in rows if str(r.get("candidate_id") or "") == cid), None)
        logs = [r for r in _parse_experiment_log(_log_file_path(self.cfg))
                if str(r.get("candidate_id") or "") == cid]
        last_log = logs[-1] if logs else None
        if row is None and last_log is None:
            raise ToolError("not_found", f"未找到候选 {cid} 的队列记录或实验记录",
                            {"candidate_id": cid})
        candidate = None
        if row is not None:
            candidate = _decode_candidate_row(row)
            if last_log is not None and not candidate.get("verdict"):
                candidate["verdict"] = last_log.get("verdict")
        verdict = (candidate or {}).get("verdict") or (last_log or {}).get("verdict")
        reason = (candidate or {}).get("reason") or (
            f"实验记录结论：{last_log.get('verdict')}" if last_log else "")
        return {"ok": True, "read_only": True, "candidate_id": cid,
                "verdict": verdict, "status": (candidate or {}).get("status"),
                "reason": reason, "candidate": candidate, "log_record": _json_safe(last_log)}

    def _resolve_week(self, now: Any = None) -> str:
        return P.week_tag(now) if now else P.week_tag()

    def _tool_generate_candidates(self, args: Mapping[str, Any]) -> dict[str, Any]:
        n = int(args.get("n", 1))
        kwargs: dict[str, Any] = {"n": n, "seed": args.get("seed"), "week": args.get("week"),
                                  "cfg": self.cfg}
        if args.get("enable_threshold") is not None:
            kwargs["enable_threshold"] = bool(args["enable_threshold"])
        if args.get("threshold_prob") is not None:
            kwargs["threshold_prob"] = float(args["threshold_prob"])
        cands = P.generate_candidates(**kwargs)
        return {"ok": True, "read_only": True, "count": len(cands),
                "candidates": _json_safe(cands)}

    def _tool_pre_register(self, args: Mapping[str, Any]) -> dict[str, Any]:
        dry_run = bool(args.get("dry_run", True))
        confirm = bool(args.get("confirm_write", False))
        if args.get("candidate") is not None and args.get("n") is not None:
            raise ToolError("invalid_args", "candidate 与 n 不能同时提供")
        default_week = args.get("week") or self._resolve_week(args.get("now"))
        if args.get("candidate") is not None:
            cand_raw = args["candidate"]
            if not isinstance(cand_raw, Mapping):
                raise ToolError("invalid_param", "candidate 必须是 JSON 对象", {"param": "candidate"})
            candidates = [copy.deepcopy(dict(cand_raw))]
        else:
            n = int(args.get("n", 1))
            kwargs: dict[str, Any] = {"n": n, "seed": args.get("seed"), "week": args.get("week"),
                                      "cfg": self.cfg}
            if args.get("enable_threshold") is not None:
                kwargs["enable_threshold"] = bool(args["enable_threshold"])
            if args.get("threshold_prob") is not None:
                kwargs["threshold_prob"] = float(args["threshold_prob"])
            candidates = P.generate_candidates(**kwargs)
        for cand in candidates:
            if not cand.get("candidate_id"):
                raise ToolError("validation_error", "候选缺少 candidate_id", {"missing": ["candidate_id"]})
            missing = [k for k in P.REQUIRED_PREREG if not cand.get(k)]
            if missing:
                raise ToolError("validation_error", f"预注册缺失字段（拒绝登记/回测）：{', '.join(missing)}",
                                {"missing": missing, "candidate_id": cand.get("candidate_id")})
            if not cand.get("week"):
                cand["week"] = default_week
        week = str(candidates[0].get("week") or default_week) if candidates else str(default_week)

        # 周配额检查（只读）
        max_week = int(P.research_params(self.cfg).get("max_new_candidates_per_week", 0) or 0)
        rows, _exists = _read_queue_rows(self.cfg)
        existing_ids = {str(r.get("candidate_id")) for r in rows}
        dup = [c["candidate_id"] for c in candidates if str(c["candidate_id"]) in existing_ids]
        if dup:
            raise ToolError("duplicate_candidate", f"候选已预注册（拒绝重复登记）: {', '.join(dup)}",
                            {"duplicate_ids": dup})
        week_used = sum(1 for r in rows if str(r.get("week") or "") == str(week))
        if max_week > 0 and week_used + len(candidates) > max_week:
            raise ToolError("quota_exceeded",
                            f"超过每周新候选上限 {max_week}（本周已登记 {week_used}，本次请求 {len(candidates)}）",
                            {"week": week, "max_new_candidates_per_week": max_week,
                             "week_used": week_used, "requested": len(candidates)})
        plan = _json_safe(candidates)
        if dry_run:
            return {
                "ok": True, "dry_run": True, "wrote": False,
                "week": week, "quota_before": week_used, "quota_after": week_used + len(candidates),
                "count": len(candidates), "would_register": [c["candidate_id"] for c in plan],
                "candidates": plan,
                "note": "dry-run：未写入研究队列/实验记录；需 dry_run=false 且 confirm_write=true 才会写入",
            }
        if not confirm:
            raise ToolError("confirm_required",
                            "写入研究队列需显式设置 dry_run=false 且 confirm_write=true")

        q = P.ResearchQueue(self.cfg)
        registered: list[dict[str, Any]] = []
        try:
            for cand in candidates:
                rec = q.pre_register(cand)
                registered.append(_decode_candidate_row(rec))
        finally:
            try:
                q.close()
            except Exception:
                pass
        audit_rows = []
        for cand in candidates:
            f = cand.get("factors")
            expr = f.get("expr") if isinstance(f, Mapping) else f
            audit_rows.append({
                "candidate_id": cand.get("candidate_id"),
                "hypothesis": cand.get("hypothesis", ""),
                "factors": expr,
                "signal_mode": cand.get("signal_mode", "rebalance"),
                "filter_params": cand.get("filter_params") or {},
                "verdict": "pre_registered",
                "promoted": "",
            })
        logp = P.append_experiment_log(self.cfg, audit_rows)
        return {
            "ok": True, "dry_run": False, "wrote": True,
            "week": week, "quota_before": week_used, "quota_after": week_used + len(candidates),
            "count": len(registered), "registered": registered,
            "log_path": str(logp) if logp else None,
        }

    def _tool_run_weekly(self, args: Mapping[str, Any]) -> dict[str, Any]:
        dry_run = bool(args.get("dry_run", True))
        confirm = bool(args.get("confirm_run", False))
        params = P.research_params(self.cfg)
        max_week = int(params.get("max_new_candidates_per_week", 0) or 0)
        low_cap = int((self.cfg.get("research", {}) or {}).get("agent_max_candidates_per_call", 2) or 2)
        low_cap = max(1, min(5, low_cap))
        if max_week > 0:
            low_cap = min(low_cap, max_week)
        requested = int(args.get("n_candidates", min(2, low_cap)))
        n_eff = max(1, min(requested, low_cap))
        capped = n_eff < requested
        now = args.get("now")

        if dry_run:
            wk = P.week_tag(now) if now else P.week_tag()
            rows, _exists = _read_queue_rows(self.cfg)
            week_used = sum(1 for r in rows if str(r.get("week") or "") == str(wk))
            quota_left = max(0, max_week - week_used) if max_week > 0 else n_eff
            n_gen = min(n_eff, quota_left)
            if n_gen <= 0:
                return {
                    "ok": True, "dry_run": True, "wrote": False, "week": wk,
                    "requested_n": requested, "capped_to_low_quota": capped,
                    "n_candidates": 0, "quota_left": quota_left,
                    "stopped_reason": f"每周新候选上限 {max_week} 已达（本周已登记 {week_used}）",
                    "results": [], "note": "dry-run：未写入研究队列/实验记录/日志",
                }
            cands = P.generate_candidates(n_gen, seed=args.get("seed"), week=wk,
                                          start_index=week_used, cfg=self.cfg)
            results = [{
                "candidate_id": c["candidate_id"],
                "expr": (c.get("factors") or {}).get("expr"),
                "signal_mode": c.get("signal_mode", "rebalance"),
                "filter_params": c.get("filter_params") or {},
                "verdict": "dry-run", "status": "planned",
            } for c in cands]
            return {
                "ok": True, "dry_run": True, "wrote": False, "week": wk,
                "requested_n": requested, "capped_to_low_quota": capped,
                "n_candidates": len(results), "quota_left": quota_left,
                "stopped_reason": None, "results": _json_safe(results),
                "note": "dry-run：未写入研究队列/实验记录/日志",
            }

        if not confirm:
            raise ToolError("confirm_required",
                            "触发研究周度流程需显式设置 dry_run=false 且 confirm_run=true")
        run_kwargs: dict[str, Any] = {
            "daily": None,
            "offline": bool(args.get("offline", True)),
            "n_candidates": n_eff,
            "seed": args.get("seed"),
            "dry_run": False,
            "now": now,
        }
        if args.get("time_limit_min") is not None:
            run_kwargs["time_limit_min"] = float(args["time_limit_min"])
        out = P.run_weekly(self.cfg, **run_kwargs)
        results = out.get("results")
        if isinstance(results, pd.DataFrame):
            results_json = _json_safe(results)
        else:
            results_json = _json_safe(results)
        return {
            "ok": True, "dry_run": False, "wrote": True,
            "week": out.get("week"), "requested_n": requested,
            "capped_to_low_quota": capped, "n_candidates": out.get("n_candidates"),
            "quota_left": out.get("quota_left"), "stopped_reason": out.get("stopped_reason"),
            "results": results_json, "log_path": out.get("log_path"),
        }


# ---------------------------------------------------------------------------
# 模块级便捷函数（默认读取当前 LIANG_HOME / 仓库根配置；写操作默认 dry-run）
# ---------------------------------------------------------------------------
_DEFAULT_TOOLBOX: ResearchAgentTools | None = None


def default_toolbox() -> ResearchAgentTools:
    global _DEFAULT_TOOLBOX
    if _DEFAULT_TOOLBOX is None:
        _DEFAULT_TOOLBOX = ResearchAgentTools()
    return _DEFAULT_TOOLBOX


def list_tools() -> dict[str, Any]:
    return default_toolbox().list_tools()


def call_tool(name: str, args: Mapping[str, Any] | None = None,
              cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """调用工具；传入 cfg 时绑定该 cfg（临时目录/测试），否则用默认工具箱。"""
    box = ResearchAgentTools(cfg) if cfg is not None else default_toolbox()
    return box.call(name, args)


# ---------------------------------------------------------------------------
# 最小 MCP 兼容 stdio JSON-RPC 2.0
# ---------------------------------------------------------------------------
MCP_PROTOCOL_VERSION = "2024-11-05"
MCP_SERVER_INFO = {"name": "liang-research-agent-tools", "version": "1.0.0"}


def _rpc_error(mid: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": int(code), "message": str(message)}
    if data is not None:
        err["data"] = _json_safe(data)
    return {"jsonrpc": "2.0", "id": mid, "error": err}


def _rpc_result(mid: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": mid, "result": _json_safe(result)}


def mcp_handle_message(msg: Any, toolbox: ResearchAgentTools) -> dict[str, Any] | None:
    """处理一条 JSON-RPC 消息；通知类（无 id）返回 None。"""
    if not isinstance(msg, Mapping):
        return _rpc_error(None, -32600, "Invalid Request")
    mid = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") if isinstance(msg.get("params"), Mapping) else {}
    if not isinstance(method, str):
        return _rpc_error(mid, -32600, "Invalid Request: missing method")
    if method.startswith("notifications/"):
        return None
    if method == "initialize":
        return _rpc_result(mid, {
            "protocolVersion": params.get("protocolVersion", MCP_PROTOCOL_VERSION),
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": dict(MCP_SERVER_INFO),
        })
    if method == "ping":
        return _rpc_result(mid, {})
    if method == "tools/list":
        tools = []
        for s in TOOL_SPECS:
            tools.append({
                "name": s["name"],
                "description": s["description"],
                "inputSchema": copy.deepcopy(s["inputSchema"]),
                "annotations": {"readOnlyHint": bool(s.get("read_only", True))},
            })
        return _rpc_result(mid, {"tools": tools})
    if method == "resources/list":
        return _rpc_result(mid, {"resources": []})
    if method == "prompts/list":
        return _rpc_result(mid, {"prompts": []})
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments", {})
        if not isinstance(name, str) or not name:
            return _rpc_error(mid, -32602, "Invalid params: name required")
        result = toolbox.call(name, arguments)
        ok = bool(result.get("ok", True))
        text = json.dumps(result, ensure_ascii=False, allow_nan=False)
        return _rpc_result(mid, {
            "content": [{"type": "text", "text": text}],
            "isError": not ok,
        })
    return _rpc_error(mid, -32601, f"Method not found: {method}")


def mcp_handle_line(line: str, toolbox: ResearchAgentTools) -> str | None:
    """处理一行输入，返回一行 JSON 文本（空行/通知返回 None）。"""
    s = line.strip()
    if not s:
        return None
    try:
        msg = json.loads(s)
    except ValueError as exc:
        return json.dumps(_rpc_error(None, -32700, f"Parse error: {exc}"), ensure_ascii=False)
    if isinstance(msg, list):
        responses = [r for r in (mcp_handle_message(m, toolbox) for m in msg) if r is not None]
        return json.dumps(responses, ensure_ascii=False) if responses else None
    resp = mcp_handle_message(msg, toolbox)
    return json.dumps(resp, ensure_ascii=False, allow_nan=False) if resp is not None else None


def serve_stdio(toolbox: ResearchAgentTools, stdin=None, stdout=None) -> int:
    """最小 MCP 兼容 stdio 循环：逐行读 JSON-RPC，逐行写 JSON 响应。"""
    fin = stdin if stdin is not None else sys.stdin
    fout = stdout if stdout is not None else sys.stdout
    for line in fin:
        out = mcp_handle_line(line, toolbox)
        if out is not None:
            fout.write(out + "\n")
            fout.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="liang 研究流水线 Agent/MCP 工具接口（纯本地虚拟研究）")
    parser.add_argument("--stdio", action="store_true", help="启动最小 MCP stdio JSON-RPC 服务")
    parser.add_argument("--list-tools", action="store_true", help="输出 JSON 工具清单")
    parser.add_argument("--call", dest="call_name", default=None, help="调用指定工具名")
    parser.add_argument("--args", default=None, help="工具参数 JSON 字符串")
    parser.add_argument("--args-file", default=None, help="从文件读取工具参数 JSON")
    parser.add_argument("--root", default=None, help="覆盖研究根目录（cfg._root），默认仓库根/LIANG_HOME")
    args = parser.parse_args(argv)

    cfg = _config.load_config()
    if args.root:
        cfg["_root"] = str(Path(args.root).expanduser().resolve())
    toolbox = ResearchAgentTools(cfg)

    if args.stdio:
        return serve_stdio(toolbox)
    if args.list_tools:
        print(json.dumps(toolbox.list_tools(), ensure_ascii=False, allow_nan=False))
        return 0
    if args.call_name:
        raw_args: Any = {}
        try:
            if args.args_file:
                raw_args = json.loads(Path(args.args_file).read_text(encoding="utf-8"))
            elif args.args:
                raw_args = json.loads(args.args)
        except (OSError, ValueError) as exc:
            err = ToolError("invalid_json", f"工具参数 JSON 解析失败: {exc}").to_dict()
            print(json.dumps(err, ensure_ascii=False))
            return 2
        res = toolbox.call(args.call_name, raw_args)
        print(json.dumps(res, ensure_ascii=False, allow_nan=False))
        return 0 if res.get("ok", True) else 1
    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())