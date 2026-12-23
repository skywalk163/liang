# Agentic 研究接口（研究流水线 Agent/MCP 工具）

本接口把 `research/pipeline.py` 的研究队列、实验记录、候选生成与周度研究流程封装为
**JSON 可序列化** 的工具函数，供外部 Agent 或 MCP 客户端调用。所有能力均限定在
**本地虚拟研究与记录查询** 范围内。

> 合规边界：纯本地虚拟研究（回测 / paper 仿真），不联网、不接券商、不碰真实资金、
> 不提供程序化/高频交易通道；不允许删除或修改生产账本（`data/paper/ledger.duckdb`、
> 生产策略注册表）；所有输出不构成投资建议。

## 1. 模块与入口

- 代码：`research/agent_tools.py`
- Python：
  ```python
  from research import agent_tools as AT

  tools = AT.ResearchAgentTools(cfg)          # cfg 可来自 liang.config.load_config()
  print(tools.call("list_tools", {}))
  print(tools.call("research_query_experiment_log", {"limit": 5}))
  print(tools.call("research_query_candidates", {"status": "backtest_pass", "limit": 20}))
  # 模块级便捷函数（默认使用当前 LIANG_HOME / 仓库根配置）
  AT.list_tools()
  AT.call_tool("research_get_verdict", {"candidate_id": "cand_2025W02_01"})
  ```
- CLI：
  ```bash
  python research/agent_tools.py --list-tools
  python research/agent_tools.py --call research_query_candidates --args '{"status":"backtest_pass"}'
  python research/agent_tools.py --call research_run_weekly --args '{"dry_run":true,"n_candidates":2}'
  # --root <dir> 可把 cfg._root 指向临时/沙箱目录（配置仍使用仓库默认值）
  python research/agent_tools.py --list-tools --root /tmp/liang_sandbox
  ```
- MCP 兼容 stdio JSON-RPC 2.0：
  ```bash
  python research/agent_tools.py --stdio [--root <dir>]
  ```

## 2. 工具清单

| 工具名 | 只读 | 说明 | 关键参数 |
| --- | --- | --- | --- |
| `list_tools` | 是 | 列出全部工具、输入 JSON Schema 与合规边界 | 无 |
| `research_query_candidates` | 是 | 查询研究队列/候选状态（不存在的队列返回空列表，不创建文件） | `status?` `week?` `candidate_id?` `verdict?` `limit?` |
| `research_query_experiment_log` | 是 | 查询 `docs/实验记录.md` 表格记录 | `candidate_id?` `verdict?` `limit?` |
| `research_get_verdict` | 是 | 读取单个候选的回测评审判决/指标/原因（队列 + 最近实验记录） | `candidate_id`（必填） |
| `research_generate_candidates` | 是 | 受限随机生成候选（纯计算，不写队列/日志） | `n?` `seed?` `week?` `enable_threshold?` `threshold_prob?` |
| `research_pre_register` | 否（默认 dry-run） | 受控预注册候选；默认只返回计划；显式写入时写研究队列并追加实验记录留痕；受周配额限制 | `candidate?` 或 `n?`/`seed?`/`week?`、`dry_run?`（默认 true）、`confirm_write?`（默认 false）、`now?` |
| `research_run_weekly` | 否（默认 dry-run） | 受控触发虚拟研究周度流程；默认只做计划且低配额（单次 ≤2 个候选）；显式确认后才写队列/日志 | `dry_run?`（默认 true）、`confirm_run?`（默认 false）、`n_candidates?`（1–5，会被低配额截断）、`seed?`、`now?`、`offline?`（默认 true）、`time_limit_min?` |
| `research_get_compliance` | 是 | 返回合规边界/红线说明 | 无 |

### 输入 Schema 示例

`research_query_candidates`：
```json
{
  "type": "object",
  "properties": {
    "status": {"type": "string"},
    "week": {"type": "string"},
    "candidate_id": {"type": "string"},
    "verdict": {"type": "string"},
    "limit": {"type": "integer", "minimum": 1, "maximum": 1000}
  },
  "additionalProperties": false
}
```

参数校验失败、未知参数、类型/范围错误、缺必填、未知工具、禁止类工具（如
`place_order` / `delete_ledger`）均返回**结构化 JSON 错误**，不抛裸异常：

```json
{
  "ok": false,
  "error": {
    "code": "invalid_param",
    "message": "参数 limit=0 小于最小值 1",
    "details": {"param": "limit", "minimum": 1}
  }
}
```
常见错误码：`invalid_args`、`unknown_param`、`missing_param`、`invalid_param`、
`validation_error`、`duplicate_candidate`、`quota_exceeded`、`confirm_required`、
`not_found`、`unknown_tool`、`forbidden_tool`、`invalid_json`、`internal_error`。

## 3. 调用示例（stdout JSON）

查询候选：
```bash
python research/agent_tools.py --call research_query_candidates \
  --args '{"status":"backtest_pass","limit":10}'
```
```json
{
  "ok": true,
  "read_only": true,
  "queue_exists": true,
  "count": 1,
  "candidates": [
    {
      "candidate_id": "cand_2025W02_01",
      "status": "backtest_pass",
      "verdict": "backtest_pass",
      "reason": "通过",
      "score": 0.82,
      "oos_ic": 0.05,
      "factors": {"names": ["rev_20", "mom_60"], "weights": [0.8, 0.6]}
    }
  ]
}
```

受控预注册（dry-run，默认不写文件）：
```bash
python research/agent_tools.py --call research_pre_register \
  --args '{"n":2,"seed":7,"week":"2025W02"}'
```
```json
{
  "ok": true,
  "dry_run": true,
  "wrote": false,
  "week": "2025W02",
  "quota_before": 0,
  "quota_after": 2,
  "count": 2,
  "would_register": ["cand_2025W02_01", "cand_2025W02_02"],
  "note": "dry-run：未写入研究队列/实验记录；需 dry_run=false 且 confirm_write=true 才会写入"
}
```

显式确认真实写入（写入研究队列并在 `docs/实验记录.md` 追加 `verdict=pre_registered` 留痕）：
```bash
python research/agent_tools.py --call research_pre_register \
  --args '{"candidate":{"candidate_id":"cand_2025W02_01","hypothesis":"...","factors":{"names":["rev_20","mom_60"],"weights":[0.8,0.6],"expr":"+0.80*rev_20 +0.60*mom_60"},"applicable_regime":"all","invalidation_rule":"...","metric_target":"..."},"dry_run":false,"confirm_write":true}'
```

受控触发周度流程（真实运行需 `dry_run=false` 且 `confirm_run=true`，且单次候选数被低配额上限
（默认 ≤2，且不超过 `research.max_new_candidates_per_week`）截断）：
```bash
python research/agent_tools.py --call research_run_weekly \
  --args '{"dry_run":false,"confirm_run":true,"n_candidates":1,"seed":7,"now":"2025-01-08","time_limit_min":120}'
```
```json
{
  "ok": true,
  "dry_run": false,
  "wrote": true,
  "week": "2025W02",
  "requested_n": 1,
  "capped_to_low_quota": false,
  "n_candidates": 1,
  "quota_left": 2,
  "stopped_reason": null,
  "results": [{"candidate_id": "cand_2025W02_01", "verdict": "rejected", "reason": "...", "status": "rejected"}],
  "log_path": "/path/to/docs/实验记录.md"
}
```

## 4. MCP 兼容 stdio JSON-RPC

启动：`python research/agent_tools.py --stdio`，stdin/stdout 逐行收发 JSON-RPC 2.0：

1) 初始化：
```json
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","clientInfo":{"name":"my-agent"}}}
```
响应：
```json
{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2024-11-05","capabilities":{"tools":{"listChanged":false}},"serverInfo":{"name":"liang-research-agent-tools","version":"1.0.0"}}}
```
（客户端可随后发送通知 `{"jsonrpc":"2.0","method":"notifications/initialized"}`，服务端不返回响应。）

2) 列出工具：
```json
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
```
响应 `result.tools` 为 MCP 标准 `{name, description, inputSchema}` 列表（并附 `annotations.readOnlyHint`）。

3) 调用工具：
```json
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"research_query_candidates","arguments":{"status":"backtest_pass"}}}
```
响应为 MCP `CallToolResult`：`content[0].text` 是工具返回的 JSON 字符串；
`isError` 为 `true` 时文本中 `ok=false` 且带结构化 `error`。

4) 其它：`ping` → `{}`；未知方法 → JSON-RPC `-32601`；解析失败 → `-32700`；
`resources/list`、`prompts/list` 返回空列表以保证最小 MCP 客户端兼容。

外部 Agent 接入建议：
- 启动子进程时将 `LIANG_HOME` 指向沙箱目录，或传 `--root <dir>`，避免误用生产目录；
- 写类工具先以默认 dry-run 调用展示计划，经人工/上层策略确认后再显式设置
  `dry_run=false` + `confirm_write=true` / `confirm_run=true`；
- 任何 `forbidden_tool` / `confirm_required` / `quota_exceeded` 错误都应原样记录并终止本次写操作。

## 5. dry-run、配额与审计保护

- **默认只读/不落盘**：只读查询发现队列文件不存在时直接返回 `queue_exists=false`，
  不会创建 `data/research/` 目录；`research_run_weekly` 默认 `dry_run=true` 只生成候选计划，
  不创建队列、不写实验记录、不写行情数据；
- **显式开关**：写研究队列/实验记录必须同时满足 `dry_run=false` 且
  `confirm_write=true`（预注册）或 `confirm_run=true`（周度流程），否则返回
  `confirm_required`；
- **低配额**：预注册受 `research.max_new_candidates_per_week` 周配额限制（超限返回
  `quota_exceeded`，重复候选返回 `duplicate_candidate`）；周度流程单次默认最多 2 个候选
  （可用 `research.agent_max_candidates_per_call` 配置，且不超过周配额），超出自动截断并在
  返回中标明 `capped_to_low_quota`；
- **留痕**：真实写入研究队列后会追加 `docs/实验记录.md`（预注册标记
  `verdict=pre_registered`；周度流程沿用既有实验记录），所有变更可通过
  `research_query_experiment_log` 查询；
- **不触碰生产账本**：接口不包含任何修改/删除 `data/paper/ledger.duckdb` 或生产策略注册表的
  能力；含 `order/broker/trade/ledger/delete/real_money/live` 等关键字的工具名直接返回
  `forbidden_tool`。

## 6. 合规边界

- 纯本地虚拟研究与记录查询，不联网、不生成任何真实委托文件、不保存账户密钥；
- `execution.real_money=forbidden`、`execution.broker_api=none`；
- 禁止真实资金/实盘、券商委托、程序化或高频交易通道；
- 所有输出仅供研究与记录核对，不构成投资建议。