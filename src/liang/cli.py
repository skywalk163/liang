"""liang 命令行入口：python -m liang <子命令>。

子命令清单（任务书 §2）：
  data sync | data aux | factor run | train | backtest | signal | paper | fill | report
  strategies list|show | research run|scan | auto daily|weekly|monthly
每个子命令的实际实现放在各自模块中（按 "module:function" 懒加载），
这样 CLI 骨架先立起来，各里程碑逐步补齐实现。
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import sys
from pathlib import Path

from . import __version__
from .config import load_config, repo_root

# 子命令 -> 实现（"module:function" 或 "path/to/file.py:function"）
HANDLERS = {
    "data.sync": "liang.data.sync:cmd_data_sync",
    "data.aux": "liang.data.auxdata:cmd_data_aux",
    "data.pit-import": "liang.data.sync:cmd_data_pit_import",
    "factor.run": "liang.factors.library:cmd_factor_run",
    "train": "liang.model.lgbm:cmd_train",
    "backtest": "liang.backtest.engine:cmd_backtest",
    "signal": "liang.paper.signals:cmd_signal",
    "paper": "liang.paper.broker_sim:cmd_paper",
    "fill": "liang.paper.broker_sim:cmd_fill",
    "report": "liang.reports:cmd_report",
    "strategies": "liang.strategies.lifecycle:cmd_strategies",
    "research.run": "research/pipeline.py:cmd_research",
    "research.scan": "research/pipeline.py:cmd_research_scan",
    "auto": "liang.auto:cmd_auto",
}


def _add_common(p: argparse.ArgumentParser, with_date: bool = True, with_offline: bool = True) -> None:
    if with_date:
        p.add_argument("--date", default=None, help="交易日 YYYY-MM-DD（默认取本地数据最新日/今天）")
    if with_offline:
        p.add_argument("--offline", action="store_true", help="只读本地数据，不访问网络（缺失时用合成演示数据）")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="liang",
        description="梁 (liang)：本地优先、开源优先、纯虚拟资金的 A 股量化研究系统（不接券商、不碰真钱）",
    )
    p.add_argument("--version", action="version", version=f"liang {__version__}")
    p.add_argument("--config", default=None, help="覆盖配置文件（相对项目根，默认 configs/base.yaml）")
    p.add_argument("--home", default=None, help="项目根目录（默认自动探测）")
    p.add_argument("--json", action="store_true", help="机器可读输出（部分命令支持）")
    sub = p.add_subparsers(dest="command", required=True)

    # data
    pd = sub.add_parser("data", help="数据：同步日线/辅助数据、质量校验")
    sd = pd.add_subparsers(dest="action", required=True)
    s = sd.add_parser("sync", help="增量同步日线 + 辅助数据 + 质检报告")
    s.add_argument("--start", default=None)
    s.add_argument("--end", default=None)
    s.add_argument("--limit", type=int, default=0, help="只同步前 N 只股票（0=全部；调试/限流用）")
    s.add_argument("--core-only", dest="core_only", action="store_true",
                   help="仅同步指数核心池（沪深300 + 中证500 成分；需联网获取真实成分）")
    s.add_argument("--no-adj", dest="no_adj", action="store_true", help="不抓复权因子（默认抓 adj_factor）")
    s.add_argument("--incremental", action="store_true", default=True)
    s.add_argument("--with-aux", action="store_true", default=True)
    s.add_argument("--no-aux", dest="with_aux", action="store_false")
    s.add_argument("--quality", action="store_true", default=True)
    _add_common(s)

    s = sd.add_parser("aux", help="只同步辅助数据（指数/成分/行业/状态/股票池标记）")
    _add_common(s)

    s = sd.add_parser("pit-import", help="导入真实历史指数成分快照（CSV/Parquet：date,index_code,code）")
    s.add_argument("--file", required=True, help="本地 CSV/Parquet 文件路径")
    s.add_argument("--source", default="manual", help="来源标记（默认 manual；akshare/manual/real 视为真实来源）")
    _add_common(s, with_date=False, with_offline=False)

    # factor
    pf = sub.add_parser("factor", help="因子：计算因子库并落盘")
    sf = pf.add_subparsers(dest="action", required=True)
    s = sf.add_parser("run", help="计算全市场因子 -> data/factors/factors_{date}.parquet")
    s.add_argument("--all", action="store_true", help="对本地全部交易日重算（默认只算最新一日）")
    _add_common(s)

    # train
    s = sub.add_parser("train", help="训练 LightGBM 横截面排序模型（walk-forward）")
    s.add_argument("--start", default=None)
    s.add_argument("--end", default=None)
    s.add_argument("--window", type=int, default=60, help="每 60 交易日滚动重训")
    s.add_argument("--quick", action="store_true", help="小样本快速模式")
    _add_common(s)

    # backtest
    s = sub.add_parser("backtest", help="回测（T 日信号 -> T+1 开盘价成交，扣足成本）")
    s.add_argument("--strategy", default="s1", help="s1 | s2 | lgbm | overlay | evergreen | auto")
    s.add_argument("--start", default=None)
    s.add_argument("--end", default=None)
    s.add_argument("--capital", type=float, default=None, help="虚拟初始资金（默认 80000）")
    s.add_argument("--output", default=None, help="报告输出路径（默认 outputs/reports/）")
    _add_common(s)

    # signal
    s = sub.add_parser("signal", help="盘后生成次日信号 outputs/signals/{date}.csv/.md（全自动）")
    _add_common(s)

    # paper
    s = sub.add_parser("paper", help="虚拟账户按 T+1 开盘价自动撮合（全自动）")
    _add_common(s)

    # fill
    s = sub.add_parser("fill", help="手工成交对照回填（只做对照，不计入虚拟净值）")
    s.add_argument("--date", required=True)
    s.add_argument("--code", required=True)
    s.add_argument("--side", choices=["buy", "sell"], required=True)
    s.add_argument("--price", type=float, required=True)
    s.add_argument("--shares", type=int, required=True)
    s.add_argument("--note", default="")
    _add_common(s, with_date=False, with_offline=False)

    # report
    s = sub.add_parser("report", help="报告：回测/模拟盘对账/周报/月报")
    s.add_argument("--paper", action="store_true", help="虚拟模拟盘报告（对账、偏差、MISSED）")
    s.add_argument("--weekly", action="store_true")
    s.add_argument("--monthly", action="store_true")
    _add_common(s)

    # strategies
    ps = sub.add_parser("strategies", help="策略注册表与生命周期")
    ss = ps.add_subparsers(dest="action", required=True)
    s = ss.add_parser("list", help="列出全部策略及状态/权重")
    s.add_argument("--status", default=None)
    _add_common(s, with_date=False, with_offline=False)
    s = ss.add_parser("show", help="查看单个策略详情与事件")
    s.add_argument("strategy_id")
    _add_common(s, with_date=False, with_offline=False)

    # research
    pr = sub.add_parser("research", help="自动研究流水线（预注册 -> 初筛 -> 回测 -> 评审）")
    sr = pr.add_subparsers(dest="action", required=True)
    s = sr.add_parser("run", help="运行研究：--weekly 挖掘新候选 / --monthly 评审晋级")
    s.add_argument("--weekly", action="store_true")
    s.add_argument("--monthly", action="store_true")
    s.add_argument("--dry-run", action="store_true")
    _add_common(s, with_date=False)

    s = sr.add_parser("scan", help="向量化参数网格扫描（批量参数曲面探索，top 组合预注册入队）")
    s.add_argument("--grid", default=None, help="参数网格 JSON 文件（dict of lists 或 list[dict]；省略用内置默认小网格）")
    s.add_argument("--dry-run", action="store_true", help="只返回预览：不写队列/实验记录/报告")
    s.add_argument("--top-n", dest="top_n", type=int, default=5, help="取排序前 N 个组合尝试入队（默认 5）")
    s.add_argument("--start", default=None, help="评估区间起始日 YYYY-MM-DD（含）")
    s.add_argument("--end", default=None, help="评估区间结束日 YYYY-MM-DD（含）")
    s.add_argument("--max-combos", dest="max_combos", type=int, default=500, help="最大参数组合数保护（默认 500）")
    _add_common(s, with_date=False)

    # auto
    pa = sub.add_parser("auto", help="无人值守全自动模拟交易闭环")
    sa = pa.add_subparsers(dest="action", required=True)
    for name in ("daily", "weekly", "monthly"):
        s = sa.add_parser(name, help=f"自动 {name} 流程")
        s.add_argument("--dry-run", action="store_true")
        _add_common(s)

    return p


def _load_handler(spec: str):
    mod_part, func_name = spec.split(":", 1)
    if mod_part.endswith(".py"):
        path = Path(mod_part)
        if not path.is_absolute():
            path = repo_root() / path
        if not path.exists():
            raise FileNotFoundError(f"未实现：找不到 {path}")
        mod_name = "liang_dyn_" + path.stem
        m = importlib.import_module(mod_name) if mod_name in sys.modules else None
        if m is None:
            s = importlib.util.spec_from_file_location(mod_name, path)
            m = importlib.util.module_from_spec(s)
            sys.modules[mod_name] = m
            s.loader.exec_module(m)
    else:
        m = importlib.import_module(mod_part)
    return getattr(m, func_name)


def resolve_action(args: argparse.Namespace) -> str:
    cmd = args.command
    if cmd == "data":
        return f"data.{args.action}"
    if cmd == "factor":
        return "factor.run"
    if cmd == "research":
        return f"research.{args.action}"
    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.home:
        import os

        os.environ["LIANG_HOME"] = str(Path(args.home).resolve())
    try:
        cfg = load_config(args.config, root=repo_root())
    except Exception as e:  # 配置/红线错误
        print(f"[liang] 配置错误：{e}", file=sys.stderr)
        return 2
    args.cfg = cfg
    key = resolve_action(args)
    spec = HANDLERS.get(key)
    if not spec:
        parser.error(f"未知子命令 {key}")
    try:
        handler = _load_handler(spec)
    except (ImportError, FileNotFoundError, AttributeError) as e:
        print(f"[liang] 子命令 {key} 尚未实现或加载失败：{e}", file=sys.stderr)
        return 3
    rc = handler(args)
    return int(rc or 0)


if __name__ == "__main__":
    sys.exit(main())