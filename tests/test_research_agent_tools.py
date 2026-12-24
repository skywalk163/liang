"""T-1232：研究流水线 Agent/MCP 工具接口单元测试。"""
from __future__ import annotations

import hashlib
import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liang.config import load_config  # noqa: E402
from research import agent_tools as AT  # noqa: E402

P = AT.P


def _cfg(tmp: Path, **research) -> dict:
    cfg = load_config()
    cfg["_root"] = str(tmp)
    cfg["backtest"].update({"top_k": 8, "top_k_core": 6, "rebalance_days": 5,
                            "initial_cash": 80000, "max_weight": 0.25})
    cfg["backtest"]["short"]["enabled"] = False
    cfg["research"].update({"max_new_candidates_per_week": 2, "max_promotions_per_month": 2,
                            "daily_time_limit_min": 120, "experiment_log": "docs/实验记录.md"})
    cfg["research"].update(research)
    return cfg


def _snapshot(root: Path) -> dict:
    out = {}
    if root.exists():
        for p in sorted(root.rglob("*")):
            if p.is_file():
                st = p.stat()
                out[p.relative_to(root).as_posix()] = (st.st_size, hashlib.sha256(p.read_bytes()).hexdigest())
    return out


def test_list_tools_schema_and_compliance(tmp_path):
    box = AT.ResearchAgentTools(_cfg(tmp_path))
    out = box.call("list_tools", {})
    assert out["ok"] is True and out["count"] == len(AT.TOOL_SPECS)
    names = {t["name"] for t in out["tools"]}
    assert {"list_tools", "research_query_candidates", "research_query_experiment_log",
            "research_get_verdict", "research_generate_candidates",
            "research_pre_register", "research_run_weekly",
            "research_get_compliance"}.issubset(names)
    for t in out["tools"]:
        assert t["description"] and t["inputSchema"]["type"] == "object"
        assert isinstance(t["annotations"]["readOnlyHint"], bool)
    assert out["compliance"]["real_money"] == "forbidden"
    assert out["compliance"]["broker_api"] == "none"
    json.dumps(out, ensure_ascii=False, allow_nan=False)
    comp = box.call("research_get_compliance", {})
    assert comp["ok"] and comp["boundaries"]["real_money"] == "forbidden"
    # 模块级 list_tools 可直接导入调用
    lt = AT.list_tools()
    assert lt["ok"] and any(t["name"] == "research_run_weekly" for t in lt["tools"])


def test_readonly_queries_and_verdict_without_modifying_files(tmp_path):
    cfg = _cfg(tmp_path)
    q = P.ResearchQueue(cfg)
    cands = P.generate_candidates(2, seed=21, week="2025W02")
    for c in cands:
        q.pre_register(c)
    cid_ok, cid_rej = cands[0]["candidate_id"], cands[1]["candidate_id"]
    q.update(cid_ok, status="backtest_pass", verdict="backtest_pass", reason="通过",
             score=0.8, oos_ic=0.05, oos_icir=0.6, excess_annual=0.08, max_drawdown=0.1)
    q.update(cid_rej, status="rejected", verdict="rejected", reason="OOS IC 不足",
             score=0.1, oos_ic=-0.01, oos_icir=0.0)
    P.append_experiment_log(cfg, [
        {"candidate_id": cid_ok, "hypothesis": "h1", "factors": "f1", "ins_ic": 0.02, "oos_ic": 0.05,
         "excess_annual": 0.08, "max_drawdown": 0.10, "verdict": "backtest_pass", "promoted": "是"},
        {"candidate_id": cid_rej, "hypothesis": "h2", "factors": "f2", "ins_ic": 0.01, "oos_ic": -0.01,
         "excess_annual": -0.01, "max_drawdown": 0.2, "verdict": "rejected", "promoted": ""},
    ])
    # Windows 上 DuckDB 连接持有文件锁，快照前先释放进程内缓存连接
    P.ResearchQueue._reset_cache()
    before = _snapshot(tmp_path)
    box = AT.ResearchAgentTools(cfg)

    res = box.call("research_query_candidates", {})
    assert res["ok"] and res["read_only"] and res["count"] == 2 and res["queue_exists"]
    assert {c["status"] for c in res["candidates"]} == {"backtest_pass", "rejected"}
    assert isinstance(res["candidates"][0]["factors"], dict)
    assert "names" in res["candidates"][0]["factors"]

    assert box.call("research_query_candidates", {"status": "backtest_pass"})["count"] == 1
    assert box.call("research_query_candidates", {"week": "2025W02"})["count"] == 2
    assert box.call("research_query_candidates", {"candidate_id": cid_rej})["count"] == 1
    assert box.call("research_query_candidates", {"verdict": "rejected"})["count"] == 1
    assert box.call("research_query_candidates", {"limit": 1})["count"] == 1

    log = box.call("research_query_experiment_log", {})
    assert log["ok"] and log["exists"] and log["count"] == 2
    recs = {r["candidate_id"]: r for r in log["records"]}
    assert recs[cid_ok]["verdict"] == "backtest_pass"
    assert recs[cid_ok]["oos_ic"] == pytest.approx(0.05)
    assert recs[cid_ok]["excess_annual"] == pytest.approx(0.08)
    assert box.call("research_query_experiment_log", {"verdict": "rejected"})["count"] == 1
    assert box.call("research_query_experiment_log", {"candidate_id": cid_ok})["count"] == 1
    assert box.call("research_query_experiment_log", {"limit": 1})["count"] == 1
    json.dumps(log, ensure_ascii=False, allow_nan=False)

    v = box.call("research_get_verdict", {"candidate_id": cid_ok})
    assert v["ok"] and v["verdict"] == "backtest_pass" and v["status"] == "backtest_pass"
    assert v["candidate"]["excess_annual"] == pytest.approx(0.08)
    assert v["log_record"]["hypothesis"] == "h1"
    v2 = box.call("research_get_verdict", {"candidate_id": cid_rej})
    assert v2["ok"] and "OOS IC" in v2["reason"]
    # 不存在的候选 → 结构化 not_found
    miss = box.call("research_get_verdict", {"candidate_id": "nope_999"})
    assert miss["ok"] is False and miss["error"]["code"] == "not_found"
    # 只读查询不改动任何文件
    assert _snapshot(tmp_path) == before


def test_generate_and_controlled_pre_register_with_audit(tmp_path):
    cfg = _cfg(tmp_path, max_new_candidates_per_week=1)
    box = AT.ResearchAgentTools(cfg)

    gen = box.call("research_generate_candidates",
                   {"n": 2, "seed": 7, "week": "2025W02", "enable_threshold": False})
    assert gen["ok"] and gen["count"] == 2
    c1, c2 = gen["candidates"]
    assert c1["candidate_id"] and c1["hypothesis"] and c1["factors"]["expr"]
    # 纯生成不写任何文件
    assert not (tmp_path / "data" / "research").exists()
    assert not (tmp_path / "docs" / "实验记录.md").exists()

    # dry_run 默认 true：只返回计划不写文件
    dry = box.call("research_pre_register", {"candidate": c1})
    assert dry["ok"] and dry["dry_run"] is True and dry["wrote"] is False
    assert dry["would_register"] == [c1["candidate_id"]]
    assert not (tmp_path / "data" / "research").exists()
    assert not (tmp_path / "docs" / "实验记录.md").exists()

    # dry_run=false 但无 confirm_write → 拒绝且不写
    refused = box.call("research_pre_register", {"candidate": c1, "dry_run": False})
    assert refused["ok"] is False and refused["error"]["code"] == "confirm_required"
    assert not (tmp_path / "data" / "research").exists()

    # 显式确认后才写入临时队列并追加实验记录留痕
    ok = box.call("research_pre_register", {"candidate": c1, "dry_run": False, "confirm_write": True})
    assert ok["ok"] and ok["wrote"] is True and ok["dry_run"] is False
    assert ok["count"] == 1 and ok["registered"][0]["candidate_id"] == c1["candidate_id"]
    assert ok["log_path"] and Path(ok["log_path"]).exists()
    qres = box.call("research_query_candidates", {})
    assert qres["count"] == 1 and qres["candidates"][0]["status"] == "pre_registered"
    lres = box.call("research_query_experiment_log", {"candidate_id": c1["candidate_id"]})
    assert lres["count"] == 1 and lres["records"][0]["verdict"] == "pre_registered"
    log_text = (tmp_path / "docs" / "实验记录.md").read_text(encoding="utf-8")
    assert c1["candidate_id"] in log_text and "pre_registered" in log_text

    # 重复预注册 → duplicate_candidate
    dup = box.call("research_pre_register", {"candidate": c1})
    assert dup["ok"] is False and dup["error"]["code"] == "duplicate_candidate"
    # 周配额 1 已用完：新候选同周 → quota_exceeded（dry-run 也提前拦截）
    quota = box.call("research_pre_register", {"candidate": c2})
    assert quota["ok"] is False and quota["error"]["code"] == "quota_exceeded"
    # 换一周则 dry-run 可过
    c3 = dict(c2)
    c3["candidate_id"] = "cand_2025W03_01"
    c3["week"] = "2025W03"
    assert box.call("research_pre_register", {"candidate": c3})["ok"] is True

    # 缺字段候选 → validation_error（结构化）
    bad = box.call("research_pre_register", {"candidate": {"candidate_id": "bad_1", "hypothesis": "x"}})
    assert bad["ok"] is False and bad["error"]["code"] == "validation_error"
    assert set(bad["error"]["details"]["missing"]) >= {"factors", "applicable_regime",
                                                       "invalidation_rule", "metric_target"}


def test_run_weekly_dry_run_low_quota_and_controlled_run(tmp_path):
    cfg = _cfg(tmp_path, max_new_candidates_per_week=2)
    box = AT.ResearchAgentTools(cfg)

    # 默认 dry-run：不写队列/日志/数据文件
    snap0 = _snapshot(tmp_path)
    plan = box.call("research_run_weekly", {"seed": 11, "now": "2025-01-08"})
    assert plan["ok"] and plan["dry_run"] is True and plan["wrote"] is False
    assert plan["week"] == "2025W02" and plan["n_candidates"] == 2
    assert [r["verdict"] for r in plan["results"]] == ["dry-run", "dry-run"]
    assert _snapshot(tmp_path) == snap0
    assert not (tmp_path / "data" / "research").exists()
    assert not (tmp_path / "docs" / "实验记录.md").exists()

    # 低配额保护：请求 5 个被截断到最多 2 个
    capped = box.call("research_run_weekly", {"n_candidates": 5, "seed": 11, "now": "2025-01-08"})
    assert capped["ok"] and capped["requested_n"] == 5 and capped["n_candidates"] == 2
    assert capped["capped_to_low_quota"] is True

    # dry_run=false 但无 confirm_run → 拒绝且不写任何文件
    refused = box.call("research_run_weekly", {"dry_run": False, "now": "2025-01-08"})
    assert refused["ok"] is False and refused["error"]["code"] == "confirm_required"
    assert _snapshot(tmp_path) == snap0

    # 显式确认后真正运行虚拟周度流程（写入临时队列与实验记录）
    run = box.call("research_run_weekly",
                   {"dry_run": False, "confirm_run": True, "n_candidates": 1,
                    "seed": 7, "now": "2025-01-08", "time_limit_min": 120})
    assert run["ok"] and run["wrote"] is True and run["dry_run"] is False
    assert run["week"] == "2025W02" and run["n_candidates"] == 1
    assert len(run["results"]) == 1
    assert run["results"][0]["verdict"] in ("backtest_pass", "rejected")
    assert run["log_path"] and Path(run["log_path"]).exists()
    qres = box.call("research_query_candidates", {})
    assert qres["count"] == 1 and qres["candidates"][0]["week"] == "2025W02"
    lres = box.call("research_query_experiment_log", {})
    assert lres["count"] >= 1
    json.dumps(run, ensure_ascii=False, allow_nan=False)


def test_invalid_params_forbidden_tools_and_no_network(tmp_path, monkeypatch):
    box = AT.ResearchAgentTools(_cfg(tmp_path))

    # 禁止任何网络连接
    def _blocked(*a, **k):
        raise AssertionError("不应发起网络请求")
    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)

    # 未知工具 & 禁止类工具
    unk = box.call("whatever_tool", {})
    assert unk["ok"] is False and unk["error"]["code"] == "unknown_tool"
    for bad_name in ("place_order", "broker_order", "real_money_buy", "delete_ledger"):
        res = box.call(bad_name, {})
        assert res["ok"] is False and res["error"]["code"] == "forbidden_tool"
        assert "禁止" in res["error"]["message"]

    # arguments 非对象 / 未知参数 / 缺必填 / 类型与范围错误
    assert box.call("research_query_candidates", ["x"])["error"]["code"] == "invalid_args"
    assert box.call("research_query_candidates", {"unknown": 1})["error"]["code"] == "unknown_param"
    assert box.call("research_get_verdict", {})["error"]["code"] == "missing_param"
    assert box.call("research_run_weekly", {"n_candidates": "x"})["error"]["code"] == "invalid_param"
    assert box.call("research_run_weekly", {"n_candidates": 0})["error"]["code"] == "invalid_param"
    assert box.call("research_run_weekly", {"n_candidates": True})["error"]["code"] == "invalid_param"
    assert box.call("research_generate_candidates", {"n": 99})["error"]["code"] == "invalid_param"
    assert box.call("research_query_candidates", {"limit": 0})["error"]["code"] == "invalid_param"
    assert box.call("research_query_candidates", {"limit": 10**9})["error"]["code"] == "invalid_param"
    bad = box.call("research_run_weekly", {"n_candidates": "x"})
    json.dumps(bad, ensure_ascii=False, allow_nan=False)
    assert bad["error"]["message"]

    # 无网络前提下仍可完成只读与 dry-run 调用
    assert box.call("list_tools", {})["ok"]
    assert box.call("research_query_candidates", {})["ok"]
    assert box.call("research_generate_candidates", {"n": 1, "seed": 1})["ok"]
    assert box.call("research_run_weekly", {"seed": 1, "now": "2025-01-08"})["ok"]
    # 临时目录仍未被写
    assert not (tmp_path / "data" / "research").exists()


def test_default_toolbox_does_not_touch_production_data():
    """不传 cfg 的默认工具箱：只读查询与默认 dry-run 不得创建/修改仓库生产数据。"""
    prod_root = Path(AT._config.repo_root())
    data_dir = prod_root / "data"
    log = prod_root / "docs" / "实验记录.md"
    research_dir = prod_root / "data" / "research"
    research_existed = research_dir.exists()

    def _snap():
        entries = []
        if data_dir.exists():
            for p in sorted(data_dir.rglob("*")):
                st = p.stat()
                entries.append((p.relative_to(prod_root).as_posix(), st.st_size, st.st_mtime_ns))
        log_info = (log.stat().st_size, log.stat().st_mtime_ns) if log.exists() else None
        return entries, log_info

    before = _snap()
    box = AT.default_toolbox()
    assert box.call("list_tools", {})["ok"]
    assert box.call("research_query_candidates", {})["ok"]
    assert box.call("research_query_experiment_log", {"limit": 3})["ok"]
    plan = box.call("research_run_weekly", {"seed": 3, "now": "2099-01-06"})
    assert plan["ok"] and plan["dry_run"] is True and plan["wrote"] is False
    dry = box.call("research_pre_register", {"n": 1, "seed": 3, "week": "2099W02"})
    assert dry["ok"] and dry["wrote"] is False
    assert _snap() == before
    # 生产目录允许已有真实队列；关键是不因只读/dry-run 调用而新建或改变它（新文件已由 _snap 捕获）。
    assert research_dir.exists() == research_existed


def test_mcp_stdio_jsonrpc_and_cli(tmp_path):
    cfg = _cfg(tmp_path)
    cfg_path = None  # 通过 --root 指向 tmp 根目录（配置仍用仓库默认值）
    lines = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2024-11-05", "clientInfo": {"name": "pytest"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "list_tools", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
         "params": {"name": "research_query_candidates", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call",
         "params": {"name": "research_run_weekly", "arguments": {"seed": 5, "now": "2025-01-08"}}},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call",
         "params": {"name": "research_query_candidates", "arguments": {"limit": 0}}},
        {"jsonrpc": "2.0", "id": 7, "method": "unknown/method"},
    ]
    payload = "\n".join(json.dumps(x, ensure_ascii=False) for x in lines) + "\nnot-json\n"
    script = ROOT / "research" / "agent_tools.py"
    p = subprocess.run([sys.executable, str(script), "--stdio", "--root", str(tmp_path)],
                       input=payload, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    outs = [json.loads(line) for line in p.stdout.splitlines() if line.strip()]
    # notification 不返回响应；其余 7 条 + 1 条 parse error
    assert len(outs) == 8
    by_id = {o.get("id"): o for o in outs if o.get("id") is not None}
    assert by_id[1]["result"]["protocolVersion"] == "2024-11-05"
    assert by_id[1]["result"]["serverInfo"]["name"] == "liang-research-agent-tools"
    tool_names = {t["name"] for t in by_id[2]["result"]["tools"]}
    assert "research_run_weekly" in tool_names and "list_tools" in tool_names
    call3 = by_id[3]["result"]
    assert call3["isError"] is False
    assert json.loads(call3["content"][0]["text"])["ok"] is True
    call4 = by_id[4]["result"]
    assert call4["isError"] is False
    assert json.loads(call4["content"][0]["text"])["count"] == 0
    call5 = by_id[5]["result"]
    body5 = json.loads(call5["content"][0]["text"])
    assert call5["isError"] is False and body5["dry_run"] is True
    call6 = by_id[6]["result"]
    assert call6["isError"] is True
    assert json.loads(call6["content"][0]["text"])["error"]["code"] == "invalid_param"
    assert by_id[7]["error"]["code"] == -32601
    parse_err = [o for o in outs if o.get("id") is None and "error" in o]
    assert parse_err and parse_err[0]["error"]["code"] == -32700
    # dry-run 未创建任何队列文件
    assert not (tmp_path / "data" / "research").exists()

    # CLI --list-tools / --call
    p2 = subprocess.run([sys.executable, str(script), "--list-tools", "--root", str(tmp_path)],
                        capture_output=True, text=True, timeout=60)
    assert p2.returncode == 0
    lt = json.loads(p2.stdout)
    assert lt["ok"] and lt["count"] == len(AT.TOOL_SPECS)
    p3 = subprocess.run([sys.executable, str(script), "--call", "research_get_compliance",
                         "--root", str(tmp_path)], capture_output=True, text=True, timeout=60)
    assert p3.returncode == 0
    comp = json.loads(p3.stdout)
    assert comp["ok"] and comp["boundaries"]["real_money"] == "forbidden"
    p4 = subprocess.run([sys.executable, str(script), "--call", "research_get_verdict",
                         "--args", '{"candidate_id":"missing"}', "--root", str(tmp_path)],
                        capture_output=True, text=True, timeout=60)
    assert p4.returncode == 1
    assert json.loads(p4.stdout)["error"]["code"] == "not_found"