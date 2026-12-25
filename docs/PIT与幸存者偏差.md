# PIT 历史成分快照与幸存者偏差审计

> 对应任务：T-1254（数据模型与审计能力）、T-1255（接入回测 / 盘后信号 / 自动闭环）。
> 合规边界：纯本地、纯虚拟资金的量化研究，不联网、不接券商、不生成真实委托，所有输出不构成投资建议。

## 1. 要解决什么问题

`src/liang/data/auxdata.py` 早期版本的 `sync_constituents` 只生成「最新一期」成分快照，
`constituents_asof` 在找不到 `<= 目标日` 的快照时会回退到全量/最新快照。这样历史回测会
用**今天的成分股**去交易**过去**的行情：

- 后来被调出指数（甚至退市）的股票被提前剔除 → 只留下活到今天的赢家（幸存者偏差）；
- 后来被调入/新上市的股票被提前放进历史股票池 → 未来信息泄漏。

T-1254/T-1255 把成分数据改成**多期历史快照**，并把所有核心链路改成**严格 point-in-time**。

## 2. 数据 schema

表：`data/ref/index_constituents.parquet`（经 `store.read_aux / write_aux` 访问）

| 列 | 类型 | 含义 |
| --- | --- | --- |
| `date` | datetime64（归一到日） | 快照生效日（snapshot_date） |
| `index_code` | str（6 位补零） | 指数代码：`000300`（沪深300）/ `000905`（中证500）等 |
| `code` | str（6 位补零） | 成分股代码（`normalize_code`：`sh600000`/`600000.SH`/`1` → `000001`） |

元信息表 `data/ref/index_constituents_meta.parquet`：`source`（`synthetic` / `akshare`）、
`updated`、`n_snapshots`、`first_date`、`last_date`。

读写工具（`src/liang/data/pit.py`）：

- `normalize_snapshots(df)`：统一三列、补零、归一日期、去重排序；空/缺列/坏数据安全返回空表。
- `read_snapshots(cfg)` / `snapshot_dates(cfg, index_code=None)`：读取规范化快照与已有快照日期。
- `write_snapshots(cfg, df, mode="upsert", source=...)`：默认 **upsert**（按 `(date, index_code)`
  粒度替换/追加），幂等，**不删除已有历史快照**；`mode="replace"` 仅用于 `force` 离线重建。

## 3. 严格 as-of（PIT）语义

查询入口：

- `query_constituents(cfg, date, index_code=None, strict=True)` → 结构化明细
  （`codes / snapshot_date / snapshot_dates / status / warning / strict`，可 JSON 序列化）；
- `constituents_asof(cfg, date, index_code=None, strict=True)` → 成分代码列表；
- `universe_asof(cfg, date, ...)` → 明细表 `snapshot_date, index_code, code`。

规则（默认 `strict=True`）：

1. 只使用 `snapshot_date <= 目标日` 的最近一期快照；
2. 未指定 `index_code` 时，对每个指数各取 `<= 目标日` 的最近一期快照后取并集；
3. **禁止回退到未来或最新快照**；
4. 目标日早于首个快照：返回空、`status="before_first_snapshot"`、`warning` 写明原因，
   并通过 `warnings.warn` 显式告警，不伪造历史成员；
5. 本地没有任何快照：`status="no_snapshots"`，同样返回空并告警。

> 兼容开关：`strict=False` 仅用于旧调用兼容——目标日早于首个快照时会回退到**最新**快照，
> 返回 `status="non_strict_latest_fallback"` 并显式告警「含未来信息，不可用于回测」。
> 回测 / 信号 / 自动闭环全部使用默认 `strict=True`。

`auxdata.constituents_asof` 委托 `pit.constituents_asof`；本地无快照时会先尝试离线合成
多期历史（`offline=True`，不联网），再按严格 as-of 查询。

## 4. 离线合成与真实历史快照的来源边界

| 来源 | `source` | 行为 | 能否当作真实历史 |
| --- | --- | --- | --- |
| 离线（`offline=True`） | `synthetic` | 基于本地日线跨度的交易轴取「起点 / 中间 / 最新」至少 3 期；最新一期覆盖全样本并按 60%/40% 划分 000300/000905；更早的期按确定性位移轮换，且少数代码只在更晚的期才出现（模拟新纳入/历史缺失） | **否**，仅用于离线演示与单测；明确标注 `synthetic`，绝不把最新一期冒充历史 |
| 联网抓取（`offline=False`） | `akshare` | AKShare 抓取当前真实成分，写入**真实抓取日期**（`Timestamp.today()`），按 upsert 追加，**不覆盖已有历史**；抓取失败时保留已有快照，没有历史则回退离线合成 | 当前期真实，但只代表抓取当日；无法追溯过去各期的真实成分 |
| 真实历史快照（后续接入） | `akshare` / 人工导入 | 用 `pit.write_snapshots(cfg, df, mode="upsert", source="<来源>")` 按真实生效日写入历史各期 | 是（需自行保证来源可靠性） |

> 重要：`akshare` 只能拿到「现在」的成分，拿不到「过去某日」的真实成分。要构造真正可回测
> 的历史 PIT 序列，需要外部历史成分数据（指数公司公告 / 历史成分数据库 / 逐期归档），
> 按真实生效日期写入，不要用最新一期回填过去。在真实历史补齐前，离线合成数据只证明
> 管线与语义正确，不构成对真实指数历史成分的声明。

`ensure_aux` / `data sync --offline` 构建后会保留多期快照；`compute_pool_flags(cfg, date)`
按目标日的 PIT 快照得到核心池（`is_core`）。`data sync --core-only` 只按最新一期快照
过滤当前核心股票列表（历史快照仅供回测）。

## 5. 快照变更统计

- `snapshot_changes(cfg, date_from, date_to, index_code=None)`：返回
  `added / removed / kept`（升序代码列表）、`added_n / removed_n / kept_n`、
  `total_from / total_to`、`turnover = (added + removed) / total_from`，
  以及实际使用的 `snapshot_from / snapshot_to`；
  任一端没有可用快照时返回 `status="insufficient_snapshots"` 与 `warning`，不编造差异。
- `snapshot_change_history(cfg, index_code=None)`：按已有快照日期顺序逐期输出变更统计。

## 6. 幸存者偏差审计

入口：`pit.survivorship_bias_audit(cfg, start=None, end=None, index_code=None, lookback=20)`，
Markdown 摘要：`pit.render_audit_markdown(report)`。别名 `audit_survivorship_bias`。

做法：以每期快照日为样本点，对比两套股票池：

- **PIT 池**：该快照日严格 as-of 查询到的历史成分；
- **最新固定池**：最新一期快照成分（即「用今天成分固定回看」的错误做法）。

每个样本期输出（全部可 JSON 序列化）：

| 字段 | 含义 |
| --- | --- |
| `pit_n / latest_n` | 两套股票池只数 |
| `overlap_n / overlap_ratio` | 交集只数 / Jaccard 重合率 `|A∩B| / |A∪B|` |
| `only_pit_n / only_fixed_n` | 仅 PIT 有（历史存在但今日已调出）/ 仅最新固定池有（今日在池但当时不在池）的只数，并附名单 |
| `pit_forward_return / fixed_forward_return` | 两套池等权前瞻 `lookback` 个交易日收益（审计用途，允许用未来行情） |
| `return_diff` | `pit - fixed` 收益差 |
| `pit_covered_n / fixed_covered_n / *_coverage` | 有行情数据的只数与覆盖率 |

`summary`：`latest_snapshot_date / latest_pool_n / n_periods / n_changed_periods /
avg_overlap_ratio / max_only_pit_n / max_only_fixed_n / mean_pit_forward_return /
mean_fixed_forward_return / mean_return_diff / survivorship_detected`。

边界条件（不伪造结论）：

- 没有任何快照 → `ok=False, status="no_snapshots"` + warning；
- 只有单一快照 → `ok=False, status="single_snapshot"` + 明确 warning「仅有单一成分快照，
  无法区分历史与今日成分，不输出幸存者偏差结论」；
- 无日线数据 → `status="no_daily"`；样本期内无可评估期 → `status="no_valid_periods"`；
- 两套池名单完全一致或收益不可比 → `status="no_detectable_difference"`，如实说明未检出差异。

## 7. 用法示例

```python
from liang.config import load_config
from liang.data import auxdata, pit

cfg = load_config()

# 离线合成多期历史快照（至少 3 期，source=synthetic）
auxdata.sync_constituents(cfg, offline=True, force=True)

# 严格 as-of 查询（目标日早于首个快照会得到空列表 + warning）
codes = auxdata.constituents_asof(cfg, "2024-06-03")
detail = pit.query_constituents(cfg, "2024-06-03")   # 含 snapshot_date / status / warning

# 快照变更统计
chg = pit.snapshot_changes(cfg, "2024-01-02", "2024-06-03")

# 幸存者偏差审计 + Markdown 摘要
report = pit.survivorship_bias_audit(cfg, lookback=20)
print(pit.render_audit_markdown(report))
```

## 8. 已知局限

1. **离线合成不是真实历史**：只验证 PIT 语义和差异可检出，不能用于声称真实指数的历史成分；
2. **真实历史快照依赖外部数据**：当前只有「当前真实成分 + 抓取日期」，要真做长周期回测需补齐
   各期真实历史成分（建议至少覆盖主要调仓日）；
3. **as-of 粒度到快照日**：两期快照之间的日期沿用上一期，不处理盘中成分变更；
4. **审计的前瞻收益使用了未来行情**：这是事后（ex-post）审计，不是交易信号，不能反过来当作
   选股信号使用；
5. **股票池只是「指数成分」**：停牌 / ST / 上市天数 / 成交额等过滤仍由 `daily_status` 与
   `pool_flags` 负责，PIT 不替代这些过滤；
6. **目标日早于首个快照时核心池为空**：这是诚实结果（不伪造历史成员）；回测会因此减少可交易
   股票，属于预期行为，可通过补充更早的历史快照解决。

## 9. 回测 / 盘后信号 / 自动闭环接入（T-1255）

### 9.1 回测引擎 `BacktestEngine`（`src/liang/backtest/engine.py`）

- 默认股票池（未注入 `pool` / `universe_fn`）**按每个交易日严格 PIT as-of 查询**：
  `pit.query_constituents(cfg, date)`（仅 `snapshot_date <= date`）+ `auxdata.compute_pool_flags(cfg, date, daily=逐日传入日线)`，
  按日缓存，绝不缓存成单一最新池；`pool` / `universe_fn` 注入接口保持兼容。
- 快照缺失（`no_snapshots` / `before_first_snapshot`）时：当日股票池为空并记录到 `res.pit_meta`，
  **不回退最新/未来快照，也不把全市场伪装成补充池**。
- `BacktestResult.pit_meta`（新增默认字段，向后兼容）：
  `mode`（`pit_per_date` / `injected_pool` / `universe_fn` / `fallback_static_non_pit`）、
  `pit_enabled`、`pit_dates`、`missing_dates`、`missing_status`（status → warning）、
  `snapshot_dates_used`、`warnings`。
- 无未来函数：未来快照与未来价格扰动不改变过去成交/净值（`tests/test_pit_integration.py` 有专门断言）。

### 9.2 回测入口 `run_backtest` / `_pool_or_default`（`src/liang/strategies/baselines.py`）

- `_pool_or_default` 默认返回 `None` → 交给引擎逐日 PIT 查询；
  只有本地完全没有快照且无法离线合成（例如只传内存日线未落盘）时，才退回
  `pool.attrs["pit"]="fallback_static_non_pit"` 的全市场静态池，并打 `UserWarning` 明确标注**非 PIT**。
- s1 / s2 / lgbm / overlay / evergreen 等入口统一经 `run_backtest`，不再绕过 PIT；
  `run_backtest` 在 PIT 缺失日期时额外 `warnings.warn`；`cmd_backtest_strategy` 打印
  `[liang] PIT 股票池（逐日严格 as-of）…` 或 `⚠ 缺失/降级`。

### 9.3 盘后信号 `generate_signal`（`src/liang/paper/signals.py`）

- PIT 数据可用时：`allowed = is_core | is_ext`（且非停牌、非 ST），只允许当时可见股票池进入候选与买入；
  `pool` 字段按成员来源标记 `core`/`ext`。
- 持有但不在 PIT 可交易池的股票：给出卖出信号，理由注明「不在 PIT 可交易股票池（核心/补充池/停牌/ST 过滤）」；
  持有且无有效打分/停牌无成交的同样补卖信号，避免永久遗留。
- 数据缺失时安全降级：退回原「当日可交易全集」（不崩溃），
  在 `sig.attrs["pit_universe"]` 标明 `enabled=False / status / warning`，`reason` 追加
  「；PIT股票池不可用，已降级为当日可交易全集」——不伪装成已启用 PIT；`SIGNAL_COLS` 不变。
- 虚拟撮合 `broker_sim.run_paper` 直接消费上述过滤后的信号；盲测（篡改未来价格/未来快照）信号不变。

### 9.4 自动闭环 `auto.daily_run`（`src/liang/auto.py`）

- 新增 `out["pit_universe"]`（不改动既有 `stages` 契约）：`enabled / status / snapshot_date / snapshot_dates /
  universe_n / core_n / ext_n / tradable_n / changes（最近一期 added_n/removed_n/kept_n/turnover）/ warnings`。
- 不可用时：`out["markers"]` 加 `PIT_UNAVAILABLE` 并记 `warn` 告警（category=`pit`）；
  可用但可交易池为空时加 `PIT_POOL_EMPTY` 告警。
- 日报 `_write_daily_report` 新增「## PIT 股票池」小节：当前快照日、成分/核心/补充/可交易只数、
  最近一期成分变更或缺失警告/降级说明。
- `cmd_auto daily` 打印 PIT 股票池摘要或 ⚠ 不可用原因。

### 9.5 已知局限与后续接入

- 离线合成快照只覆盖 3 期（起点/中间/最新），轮换为确定性模拟；真实历史需按生效日用
  `pit.write_snapshots(cfg, df, mode="upsert", source=...)` 逐期导入。
- 早于首个快照的日期核心池为空且会被标记（`res.pit_meta["missing_status"]` / `PIT_UNAVAILABLE`），
  属于诚实结果；补齐更早历史快照即可消除。
- `strict=False` 兼容模式仅保留给极旧调用，核心链路（回测/信号/自动闭环）均执行严格 as-of。
- 后续可把 `survivorship_bias_audit` 摘要写入周报/月报，并在研究流水线中作为回测前置门槛。
## 10. 真实历史成分快照导入（T-1282）

### 10.1 为什么需要导入

离线合成（`source=synthetic`）只用于演示与单测；AKShare 只能拿到“当前”成分，追不到过去各期的真实成分。
要把真实历史 PIT 序列补齐，需要从外部历史成分数据（指数公司公告、历史成分数据库、逐期归档）整理成
本地表格后用 `pit.import_snapshots` 按真实生效日导入。本卡**不负责联网抓历史**，只提供导入、来源追踪与
在线增量补齐；导入的数据是否真实由使用方保证，`source` 必须如实填写。

### 10.2 文件格式（CSV / Parquet）

必须包含三列（列名首尾空白会被清理）：

| 列 | 说明 |
| --- | --- |
| `date` | 快照生效日，如 `2024-06-03` 或 `2024-06-03T00:00:00+08:00`；会去时区并归一到日 |
| `index_code` | 指数代码，如 `000300` / `300`（自动 6 位补零） |
| `code` | 成分股代码，`600000` / `sh600000` / `000001.SZ` / `1` 均规范为 6 位数字代码 |

- 支持 `.csv`（utf-8 / utf-8-sig 建议）与 `.parquet`；其它后缀抛 `ValueError`。
- 空文件、缺列、无有效行（日期/代码无法解析）、文件不存在均抛明确 `ValueError`；不会写脏数据。
- 按 `(date, index_code)` upsert：同日同指数用新文件覆盖，其它历史日期与其它指数原样保留；重复导入幂等。

### 10.3 用法

CLI：

```bash
# 导入真实历史快照（默认 source=manual）
python -m liang data pit-import --file data/ref_import/csi300_2024.csv --source manual

# 也可显式标记来源（akshare / manual / real 均视为真实来源）
python -m liang data pit-import --file history.parquet --source real
```

Python（适合脚本/测试）：

```python
from liang.data import pit
summary = pit.import_snapshots(cfg, "history.csv", source="manual")
# summary: n_rows / dates / index_codes / periods / source / n_total_* 等，可 json.dumps
ss = pit.snapshot_sources(cfg)   # 每期 source 与 synthetic/real 标记
```

CLI 打印导入摘要（行数、日期、指数、来源、累计行数）；文件错误返回非 0。

### 10.4 来源语义与真实/合成边界

来源表：`data/ref/index_constituents_sources.parquet`，列
`date, index_code, source, updated, n_codes`，按 `(date, index_code)` 粒度记录；旧数据没有来源表时
`snapshot_sources(cfg)` 兼容回退 `index_constituents_meta`（`meta_fallback=True` 并给出 warning）。

- `synthetic`（含 `demo`/`offline` 等标记）与 `unknown` 归为非真实；
  `akshare` / `manual` / `real` 等非 synthetic 标记归为真实来源。
- `write_snapshots(..., source="synthetic")` 的保护：**不得覆盖**同一 `(date, index_code)` 已记录为真实来源的快照。
  - `mode="upsert"`：跳过与真实期冲突的写入，真实期原样保留，其它期正常追加；
  - `mode="replace"`：保留已有真实期，只重建合成演示期（没有真实期时等同整体重建）。
- 真实快照只能被显式真实来源写入（如 `manual` / `akshare` / `real`）或 `force=True` 替换。
- `auxdata.sync_constituents`：
  - `offline=False`：即使已有合成历史也**不再 early-return**，总是尝试抓取当前真实成分；成功后按抓取日
    upsert 追加 `source="akshare"`，保留全部历史（旧合成期仍标 `synthetic`）；抓取失败保留既有快照，
    不用合成覆盖真实；完全没有快照时才回退离线合成。
  - `offline=True`：无快照时生成多期合成演示；已有真实快照时不得覆盖真实日期（`force` 也只重建合成期，
    或保持不动）。
- `index_constituents_meta` 仍保留作兼容摘要：全部同一来源时写该来源，混合来源写 `mixed`。

> 诚实边界：**离线合成仍不是真实历史成员**。导入 `manual`/`real` 来源的数据只代表“你导入的就是这些”，
> 系统不校验其外部真实性；`akshare` 增量只代表抓取当日的当前成分，不能倒推历史。真实覆盖率与验收仍以
> 后续真实数据审计/验收脚本为准。

### 10.5 已知局限

1. 不联网抓历史，不内置任何指数公司历史成分数据；需要用户自行准备合法来源的 CSV/Parquet；
2. 只到 `(date, index_code)` 粒度，不处理盘中临时调整、公告生效时点差异；
3. 同一期内若新文件只包含部分成分，会按整期替换（不会与旧名单合并），导入前请保证是完整一期名单；
4. 来源分类基于标记字符串（`synthetic` 等为合成，其余非 unknown 为真实），不校验数据内容真实性；
5. 旧数据首次补来源表前，`snapshot_sources` 会回退 meta 的单一来源，无法逐期区分时如实标注 `meta_fallback`。
