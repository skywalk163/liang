# 梁（liang）

本地优先、开源优先、**会自己持续找方法的** A 股量化研究系统 —— 纯虚拟资金模拟；研究/回测/虚拟模拟盘内系统自动出信号并自动撮合；真实交易不碰。
方法论来源：梁文锋 2008–2019 年（个人阶段 → 幻方早期）公开演讲与访谈中体现的"初级阶段"做法。

## 已确认约束（2026-12-23，v0.3）

- **资金**：先用虚拟资金（初始虚拟 8 万）模拟，不投真钱。
- **股票池**：沪深 300 + 中证 500 为核心池，不严格局限（可启用补充池：全 A 中非 ST、上市满 120 日、20 日日均成交额 ≥ 5000 万；合计 ≤ 20%、单票 ≤ 3%）。
- **调仓**：默认 5 日；长期持仓优先（惰性缓冲区）；允许少数 T 日买、T+1 卖的短线策略（独立统计、仓位 ≤ 10%）。
- **两类方法**：时效型（套利/短线/风格轮动，有半衰期，失效即弃）+ 常青型（基本面长线持有，压舱石），分账并行。
- **活的系统**：没有一劳永逸的方法。每日盘后自动信号 + 虚拟撮合；每周策略体检/衰减/退役；每月新策略挖掘与重训；策略生命周期状态机 + 市场状态（Regime）自适应。
- **执行**：回测与虚拟模拟盘全自动撮合（允许大量自动化测试）；**真实交易不接 QMT/PTrade/vn.py，不写真实委托，不存账户密钥**；如未来启用真钱，仍为"盘后信号 + 手工下单"。
- **合规**：不荐股、不代客理财、不公开传播信号、不碰红线。

## v0.4 可信度与效率升级（2026-12-24）

- **PIT 历史成分股**：严格 as-of 查询历史成分快照，禁止用最新成分回填过去；提供幸存者偏差审计。离线模式生成多期合成历史快照（标记 `synthetic`），真实历史快照需本地日期快照输入；回测、盘后信号、自动闭环均已接入。
- **虚拟执行风控规则模板**：`configs/base.yaml` 的 `risk.rules` 支持单日成交/买入笔数、单票集中度、单笔金额与现金保留硬约束；默认 `enabled: false` 保持旧撮合行为，开启后卖出优先、超限买单拒绝并留痕。
- **向量化参数扫描**：`research/parameter_scan.py` + `liang research scan` 批量探索参数曲面，接入研究队列预注册、周配额与实验记录。
- **元标签信号滤波接入**：复用 `model/meta_label.py` 与 `regime/gate.py`，`signal_engine.meta_label` 可选开启；样本不足/无标签安全降级保留原信号。
- 详见：[docs/PIT与幸存者偏差.md](docs/PIT与幸存者偏差.md)、[docs/风控规则模板.md](docs/风控规则模板.md)、[docs/向量化参数扫描.md](docs/向量化参数扫描.md)、[docs/元标签信号滤波接入.md](docs/元标签信号滤波接入.md)。

## 安装

要求 Python ≥ 3.11（Windows / macOS / Linux 均可；离线模式不需要联网）。

```bash
git clone <repo-url> liang
cd liang
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

macOS / Linux（bash / zsh）：

```bash
./.venv/bin/python -m pip install -e ".[dev]"
```

- 依赖全部为开源栈：pandas / numpy / pyarrow / duckdb / lightgbm / scikit-learn / PyYAML / plotly / matplotlib / akshare / baostock / requests / pytest。
- 离线运行（`--offline`）不需要联网：已有本地数据时直接复用；在空数据目录下会用内置**合成演示数据**（60 只 × 420 交易日，非真实行情）跑通全链路。联网时去掉 `--offline` 通过 akshare/baostock 同步真实行情（首次较慢）。
- 跨平台测试统一用 `scripts/verify.py` 运行（任意 cwd 均可）：`python scripts/verify.py tests/test_cli.py`。脚本自动按 `LIANG_TMP` > `LIANG_SHORT_TMP` > 系统短临时目录解析 TMP/TEMP 与 pytest `cache_dir` / `basetemp`（Windows 优先已有的短目录或 `%TEMP%`，非 Windows 用 `/tmp` 或系统临时目录），并设置 `PYTHONPATH=src`、`LIANG_HOME=<仓库根>`；项目根由脚本位置自动定位，不含本机绝对路径。
- 若不执行 `pip install -e .`，可临时设置 `PYTHONPATH=src` 后用 `python -m liang ...` 调用（PowerShell：`$env:PYTHONPATH="$PWD\src"`；POSIX：`export PYTHONPATH="$PWD/src"`）。
- 根目录重定向：全局参数 `--home <dir>` 或环境变量 `LIANG_HOME`（默认仓库根）；短临时目录可用 `LIANG_TMP` / `LIANG_SHORT_TMP` 覆盖；详见 [docs/跨平台与扩展接口.md](docs/跨平台与扩展接口.md)。

## 快速开始（零环境 → 一条链复现）

```bash
cd liang
```

Windows PowerShell：

```powershell
$py = ".\.venv\Scripts\python.exe"
# 0) 让当前仓库源码立即可导入；即使还没成功执行 pip install -e . 也能直接运行
$env:PYTHONPATH = "$PWD\src"

# 1) 数据：离线同步/复用本地数据（真实同步去掉 --offline 与 --no-aux）
& $py -m liang data sync --offline --no-aux
# 2) 因子（18 个因子，落盘 data/factors）
& $py -m liang factor run --offline
# 3) LightGBM walk-forward 训练（--quick 缩短重训频率）
& $py -m liang train --quick --offline
# 4) 回测（s1 三因子基线 / lgbm 模型）；生产默认全区间，冒烟可加短区间
& $py -m liang backtest --strategy s1 --offline --start 2024-06-01 --end 2024-08-12
& $py -m liang backtest --strategy lgbm --offline --start 2024-06-01 --end 2024-08-12
# 5) 每日无人值守闭环：同步→因子→regime→生命周期→目标权重→盘后信号→虚拟撮合→日报/告警
& $py -m liang auto daily --offline
# 6) 模拟盘报告（先跑上一步 auto daily 填充虚拟台账；空台账会提示先跑 signal/paper）
& $py -m liang report --paper --offline
# 7) 周度/月度无人值守闭环（研究挖掘、衰减退役复活、模型重训体检、周报/月报）
& $py -m liang auto weekly --dry-run --offline
& $py -m liang auto monthly --dry-run --offline
```

macOS / Linux（bash / zsh）：

```bash
py="./.venv/bin/python"
# 0) 让当前仓库源码立即可导入；即使还没成功执行 pip install -e . 也能直接运行
export PYTHONPATH="$PWD/src"

# 1) 数据：离线同步/复用本地数据（真实同步去掉 --offline 与 --no-aux）
$py -m liang data sync --offline --no-aux
# 2) 因子（18 个因子，落盘 data/factors）
$py -m liang factor run --offline
# 3) LightGBM walk-forward 训练（--quick 缩短重训频率）
$py -m liang train --quick --offline
# 4) 回测（s1 三因子基线 / lgbm 模型）；生产默认全区间，冒烟可加短区间
$py -m liang backtest --strategy s1 --offline --start 2024-06-01 --end 2024-08-12
$py -m liang backtest --strategy lgbm --offline --start 2024-06-01 --end 2024-08-12
# 5) 每日无人值守闭环：同步→因子→regime→生命周期→目标权重→盘后信号→虚拟撮合→日报/告警
$py -m liang auto daily --offline
# 6) 模拟盘报告（先跑上一步 auto daily 填充虚拟台账；空台账会提示先跑 signal/paper）
$py -m liang report --paper --offline
# 7) 周度/月度无人值守闭环（研究挖掘、衰减退役复活、模型重训体检、周报/月报）
$py -m liang auto weekly --dry-run --offline
$py -m liang auto monthly --dry-run --offline
```

**预期效果**（下面是本机实测的参考输出，具体数字随日期与本地数据变化）：

```text
[liang] data sync 完成：codes=459 rows=834841 latest=2026-12-22
[liang] 因子计算完成：date=2026-12-22 股票数=459 因子数=18 缺失率=0.0011
[liang] LightGBM walk-forward 完成：重训 46 次，预测 832626 行（1814 个交易日）
[liang] S1 vol_20：总收益 -1.07%，超额 27.80%，回撤 1.73%，成交 121 笔 -> backtest_s1_vol_20_*.html
[liang] lgbm：总收益 -1.46%，年化 -7.15%，超额 25.92%，回撤 1.68%，成交 186 笔 -> backtest_lgbm_*.html
[auto daily] 日期 2026-12-22：成功
  - factors: OK — 因子打分 459 只
  - regime: OK — 当前状态 range|high|balanced|warm
  - signal: OK — 50 条（买 50 / 卖 0）
  - paper: OK — 成交 38 笔，持仓 38 只，净值 79920.16
  - forward_verdict: OK — 前向判决 insufficient（样本不足，继续纸面观察）
[report --paper] 对账 1 天：最大偏差 0.10%（阈值 5%，超阈 0 天）；缺跑 0 天
```

> 跑完后直接打开 `outputs/reports/backtest_*.html`（回测报告）与 `outputs/reports/daily_*.md`（每日闭环日报），即可看到完整链路结果。
> 注：`python -m liang` 需在 `src` 可导入时使用；上面快速开始已设置 `PYTHONPATH=src`，无需先装包。若已执行 `pip install -e .`，也可直接用 `liang` 命令。
> 全量测试：Windows `& $py scripts\verify.py`；POSIX `$py scripts/verify.py`（约数分钟；单文件：`python scripts/verify.py tests/test_e2e.py`）。

### 常用命令速查

| 命令 | 作用 |
|---|---|
| `liang data sync [--offline] [--no-aux]` | 同步/质检行情与辅助数据到 `data/` |
| `liang factor run [--offline]` | 计算因子并质检落盘 `data/factors/` |
| `liang train [--quick] [--offline]` | LightGBM walk-forward 训练与预测 `outputs/pred/` |
| `liang backtest --strategy s1\|lgbm [--start --end] [--offline]` | 成本后回测，输出 `outputs/reports/backtest_*.html` |
| `liang report --paper\|--weekly\|--monthly [--offline]` | 生成模拟盘/周度/月度报告 |
| `liang auto daily\|weekly\|monthly [--dry-run] [--offline]` | 无人值守自动闭环（推荐入口） |
| `liang research run --weekly\|--monthly [--dry-run] [--offline]` | 自动研究流水线（候选生成/预注册/初筛/回测/评审/晋级） |
| `liang research scan [--grid PATH] [--dry-run] [--offline] [--top-n N]` | 向量化参数网格扫描，top 组合按预注册入研究队列（支持 `--start/--end/--max-combos`） |
| `liang strategies list\|show` | 查看策略注册表与生命周期状态 |
| 全局参数 `--home <dir>` / `--config <yaml>` | 重定向项目根与配置（零环境验收用 `--home`） |

## 定时任务（Windows 任务计划程序）

`scripts\install_tasks.ps1` 会注册三个计划任务（默认按本机 `liang\.venv\Scripts\python.exe` 与仓库根）：

| 任务名 | 计划 | 命令 |
|---|---|---|
| `\liang\liang-auto-daily` | 工作日 17:30 | `python -m liang.cli auto daily` |
| `\liang\liang-auto-weekly` | 周六 09:00 | `python -m liang.cli auto weekly` |
| `\liang\liang-auto-monthly` | 每月第一个周六 10:00 | `python -m liang.cli auto monthly` |

```powershell
# 先预览（不落盘）
powershell -ExecutionPolicy Bypass -File scripts\install_tasks.ps1 -DryRun
# 安装
powershell -ExecutionPolicy Bypass -File scripts\install_tasks.ps1
# 需要离线参数时加 -Offline；卸载加 -Remove
powershell -ExecutionPolicy Bypass -File scripts\install_tasks.ps1 -Remove
```

## 目录说明

```
liang/
├── 策划书.md              # 思路 + 系统设计 + 策略路线 + 里程碑 + 总验收 KPI
├── 任务书.md              # T-01 ~ T-22 任务与验收标准
├── README.md
├── configs/
│   ├── base.yaml          # 资金/调仓/成本/风控/生命周期/执行守卫（real_money: forbidden, broker_api: none）
│   └── research.yaml      # 自动研究预算（周候选数、月晋级数、阈值、实验记录路径）
├── data/                  # 运行产物（不入库）：行情、因子、pred、regime、paper/ledger.duckdb、strategies/registry.duckdb、research/research.duckdb
├── docs/
│   ├── 梁文锋投资思想.md   # 方法论来源整理
│   ├── 实验记录.md         # 预注册账本 + 自动追加的 EXP 流水
│   ├── 决策日志.md         # 规则层 ADR
│   ├── 总验收报告.md       # T-17 最终验收报告（指标汇总 / KPI 对照 / 差距；v0.4 增量验收见 §8）
│   ├── 跨平台与扩展接口.md # 路径/临时目录约定 + 另类数据与模型扩展接口用法
│   ├── PIT与幸存者偏差.md   # 历史成分快照、严格 as-of、幸存者偏差审计与回测/信号/auto 接入
│   ├── 风控规则模板.md     # 虚拟撮合单日笔数/单票集中度硬熔断配置与拒绝原因
│   ├── 向量化参数扫描.md   # 参数曲面扫描 API、CLI research scan 与研究队列接入
│   └── 元标签信号滤波接入.md # meta_label + regime gate 接入盘后信号/自动闭环与安全降级
├── research/
│   ├── pipeline.py        # 自动研究流水线：候选生成、预注册、初筛、成本后回测、评审、周度挖掘、月度晋级
│   └── parameter_scan.py  # 向量化参数网格扫描（无未来函数、CSV/MD/JSON 报告）
├── src/liang/
│   ├── cli.py / config.py / auto.py / alerts.py / reports.py
│   ├── data/              # 行情源、同步、质检、辅助数据、基本面
│   ├── factors/           # 因子库/表达式/评价/标签
│   ├── model/             # LightGBM walk-forward 训练与评价
│   ├── backtest/          # 回测引擎、成本、指标、规则、报告、对账
│   ├── portfolio/         # 组合构建、容量、压力测试、风险、子策略叠加
│   ├── strategies/        # S1 基线、常青策略、生命周期状态机、策略注册表
│   ├── regime/            # 市场状态检测与 策略×状态矩阵
│   └── paper/             # 盘后信号、虚拟撮合、虚拟台账、归因/对账
├── scripts/
│   ├── verify.py          # 统一测试入口（短 TMP/TEMP + PYTHONPATH）
│   └── install_tasks.ps1  # Windows 计划任务安装/预览/卸载
├── tests/                 # 46 个测试文件（单元 + 无未来函数 + 端到端 test_e2e.py + v0.4 系列验收）
└── outputs/               # 运行产物（不入库）：reports/、signals/、factors/、alerts/、pred/
```

## 状态

- [x] 策划书 v0.3（已按"活的系统"意见更新）
- [x] 任务书 v0.3（新增 T-18 ~ T-22）
- [x] M0 → M8 实现完成（T-01 ~ T-22 全部合入；含 T-1211 DuckDB WAL 跨进程兼容修复）
- [x] T-17 总验收报告已生成：[docs/总验收报告.md](docs/总验收报告.md)
- [x] v0.4 可信度与效率升级（T-1254 ~ T-1259）完成：PIT 历史成分与幸存者偏差审计、虚拟执行风控规则模板、向量化参数扫描、元标签信号滤波接入；全量测试与文档收口完成（详见总验收报告 §8）

## 文档

| 文件 | 内容 |
|---|---|
| [策划书.md](策划书.md) | 思路篇（梁文锋初级阶段拆解、11 条原则、现实校准）+ 系统设计（含 3.6 两类方法 / 3.7 市场状态 / 3.8 自动研究闭环 / 3.9 执行三环境）+ 策略路线 S1–S6 + 虚拟资金阶梯 + 风险合规 + 里程碑 M0–M8 |
| [任务书.md](任务书.md) | 22 个可独立派发/验收的任务（T-01 ~ T-22），含交付物、验收标准、默认参数与指标定义 |
| [docs/总验收报告.md](docs/总验收报告.md) | 样本外指标、分年度、成本敏感性、压力测试、容量、持有期、常青/时效分账、策略×状态矩阵、生命周期事件、与策划书 §7 KPI 对照及差距 |
| [docs/跨平台与扩展接口.md](docs/跨平台与扩展接口.md) | 跨平台路径/短临时目录（`LIANG_TMP` / `LIANG_SHORT_TMP`）、`--home` / `LIANG_HOME` 重定向、`AlternativeDataProvider` 与 `ScoreModel` 扩展接口说明及可选依赖边界（纯虚拟资金研究，不接实盘） |
| [docs/实验记录.md](docs/实验记录.md) | 预注册账本（自动研究流水线写入） |
| [docs/梁文锋投资思想.md](docs/梁文锋投资思想.md) | 方法论来源与 11 条原则 |
| [docs/决策日志.md](docs/决策日志.md) | 规则层 ADR（如虚拟资金、常青/时效两本账） |
| [docs/PIT与幸存者偏差.md](docs/PIT与幸存者偏差.md) | 历史成分快照 schema、严格 as-of 语义、幸存者偏差审计与回测/信号/自动闭环接入 |
| [docs/风控规则模板.md](docs/风控规则模板.md) | 虚拟撮合风控规则配置、拒绝原因码、卖出优先豁免与真实执行差距 |
| [docs/向量化参数扫描.md](docs/向量化参数扫描.md) | 参数网格扫描 API、指标与成本假设、研究流水线/CLI 接入、性能边界 |
| [docs/元标签信号滤波接入.md](docs/元标签信号滤波接入.md) | 元标签滤波配置、因果/PIT 保证、安全降级矩阵与自动闭环接入 |
| [docs/前向判决与一致性审计.md](docs/前向判决与一致性审计.md) | 前向纸面测试统计判决、回测-模拟盘逐笔一致性审计与告警 |
| [docs/Agentic研究接口.md](docs/Agentic研究接口.md) | 研究流水线 Agent/MCP 只读查询与受控研究工具接口 |
