"""回测 HTML 报告（自包含，无外网依赖；净值曲线用内联 SVG 绘制）。"""
from __future__ import annotations

import html
import json
from datetime import date as _date
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import outputs_dir
from . import metrics as M


def _pct(x) -> str:
    if x is None or (isinstance(x, float) and (np.isnan(x))):
        return "-"
    return f"{x * 100:.2f}%"


def _num(x, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{x:,.{nd}f}"


def _svg_equity(eq: pd.DataFrame, width: int = 920, height: int = 280) -> str:
    """内联 SVG：策略净值 vs 基准（中证800），归一化到 1。"""
    if eq is None or len(eq) < 2:
        return ""
    dates = pd.to_datetime(eq["date"])
    eqv = eq["equity"].astype(float).to_numpy()
    nav = eqv / eqv[0]
    bench = eq["benchmark_nav"].astype(float).to_numpy() if "benchmark_nav" in eq.columns else None
    n = len(nav)
    lo = float(np.nanmin([nav.min()] + ([np.nanmin(bench)] if bench is not None and np.isfinite(bench).any() else [])))
    hi = float(np.nanmax([nav.max()] + ([np.nanmax(bench)] if bench is not None and np.isfinite(bench).any() else [])))
    if hi <= lo:
        hi = lo + 0.01
    pad_l, pad_r, pad_t, pad_b = 46, 12, 12, 26
    W = width - pad_l - pad_r
    H = height - pad_t - pad_b

    def xy(i, v):
        x = pad_l + (W * i / max(n - 1, 1))
        y = pad_t + H * (1 - (v - lo) / (hi - lo))
        return x, y

    def path(vals):
        pts = []
        for i in range(n):
            if not np.isfinite(vals[i]):
                continue
            x, y = xy(i, vals[i])
            pts.append(f"{x:.1f},{y:.1f}")
        return "M" + " L".join(pts) if pts else ""

    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" xmlns="http://www.w3.org/2000/svg" style="background:#fbfbfd;border:1px solid #e3e6ee;border-radius:8px">']
    # 网格
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        _, y = xy(0, v)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="#e8eaf0" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 6}" y="{y + 4:.1f}" font-size="11" text-anchor="end" fill="#7a7f8c">{v:.2f}</text>')
    # 日期刻度
    for k in (0, n // 2, n - 1):
        x, _ = xy(k, lo)
        parts.append(f'<text x="{x:.1f}" y="{height - 8}" font-size="11" text-anchor="middle" fill="#7a7f8c">{str(dates.iloc[k])[:10]}</text>')
    if bench is not None and np.isfinite(bench).any():
        parts.append(f'<path d="{path(bench)}" fill="none" stroke="#98a2b3" stroke-width="1.5" stroke-dasharray="4 3"/>')
    parts.append(f'<path d="{path(nav)}" fill="none" stroke="#2f6fed" stroke-width="2.2"/>')
    parts.append(f'<text x="{pad_l + 8}" y="{pad_t + 14}" font-size="12" fill="#2f6fed">— 策略净值</text>')
    parts.append(f'<text x="{pad_l + 90}" y="{pad_t + 14}" font-size="12" fill="#7a7f8c">-- 基准(中证800)</text>')
    parts.append("</svg>")
    return "".join(parts)


def _table(headers: list[str], rows: list[list[str]]) -> str:
    h = "".join(f"<th>{html.escape(str(x))}</th>" for x in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>"


def build_report(result, title: str = "回测报告", strategy: str = "s1", extras: dict | None = None,
                 out_path: str | Path | None = None) -> Path:
    """生成自包含 HTML 报告，默认 outputs/reports/backtest_{strategy}_{date}.html。"""
    cfg = result.cfg or {}
    m = M.summary_metrics(result, benchmark_name=str(cfg.get("backtest", {}).get("benchmark", "000906")) + " 中证800")
    today = _date.today().strftime("%Y%m%d")
    if out_path is None:
        out_dir = outputs_dir(cfg, "reports") if cfg.get("_root") else Path("outputs/reports")
        out_dir = Path(out_dir)
        out_path = out_dir / f"backtest_{strategy}_{today}.html"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    kpi_rows = [
        ["初始虚拟资金", _num(m["initial_cash"]) + " 元", "期末权益", _num(m["final_equity"]) + " 元"],
        ["总收益", _pct(m["total_return"]), "年化收益", _pct(m["annual_return"])],
        ["基准（中证800）年化", _pct(m["benchmark_annual"]), "年化超额", _pct(m["excess_annual"])],
        ["最大回撤", _pct(m["max_drawdown"]), "卡玛比率", _num(m["calmar"])],
        ["夏普 / 索提诺", f'{_num(m["sharpe"])} / {_num(m["sortino"])}', "年化波动", _pct(m["volatility"])],
        ["成交笔数（费用）", f'{m["trades"]} 笔（{_num(m["fees"])} 元）', "换手（成交额/均权益）", _num(m["turnover"])],
        ["胜率（已平仓）", _pct(m["win_rate"]), "回测交易日", str(m["days"])],
    ]

    # 持有期分布
    hp = m["holding_period"]
    hp_rows = [[k, str(v)] for k, v in hp.get("bins", {}).items()] if hp.get("count") else []
    for ht, d in hp.get("by_type", {}).items():
        hp_rows.append([f"[{ht}] 笔数/均值/中位/最大", f'{d["count"]} / {d["mean"]:.1f} / {d["median"]:.1f} / {d["max"]}'])

    # 分 holding_type
    ht_rows = []
    for ht, d in m["by_holding_type"].items():
        ht_rows.append([ht, str(d["trades"]), str(d["buys"]), str(d["sells"]), _num(d["amount"]), _num(d["fees"]),
                        _num(d["realized_pnl"]), _pct(d["win_rate"])])
    if not ht_rows:
        ht_rows = [["（无成交）", "-", "-", "-", "-", "-", "-", "-"]]

    # 核心/补充拆解
    pool_rows = []
    for k, d in m["by_pool"].items():
        pool_rows.append([k, str(d["snapshots"]), str(d["holdings"]), _num(d.get("avg_names", 0), 1),
                          _pct(d["avg_total_weight"]), _pct(d["max_weight"])])
    if not pool_rows:
        pool_rows = [["（无持仓快照）", "-", "-", "-", "-", "-", "-"]]

    # 月度收益
    mon = m.get("monthly") or {}
    mon_rows = [[str(k)[:7], _pct(v)] for k, v in list(mon.items())[-24:]]

    # 分年度表现
    yr_rows = []
    for r in (m.get("yearly") or []):
        yr_rows.append([str(r.get("year", "")), str(r.get("days", "")), _pct(r.get("strategy_return")),
                        _pct(r.get("benchmark_return")), _pct(r.get("excess")), _pct(r.get("max_drawdown"))])

    extra_html = ""
    if extras:
        for name, rows in extras.items():
            if isinstance(rows, list) and rows:
                extra_html += f"<h2>{html.escape(str(name))}</h2>" + _table(["项", "值"], [[html.escape(str(a)), html.escape(str(b))] for a, b in rows])

    svg = _svg_equity(result.equity)
    style = """
    body{font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;margin:0;background:#f4f6fb;color:#1c2430}
    .wrap{max-width:1000px;margin:24px auto;padding:0 16px}
    h1{font-size:22px;margin:0 0 4px} .sub{color:#6b7280;font-size:12px;margin-bottom:18px}
    .card{background:#fff;border:1px solid #e3e6ee;border-radius:10px;padding:16px 18px;margin-bottom:16px}
    h2{font-size:15px;margin:0 0 10px;color:#2f3a4a}
    table{width:100%;border-collapse:collapse;font-size:13px}
    th,td{padding:6px 8px;border-bottom:1px solid #eef0f5;text-align:left}
    th{background:#f7f9fd;color:#4b5563;font-weight:600}
    .note{color:#6b7280;font-size:12px;margin-top:8px;line-height:1.6}
    .warn{color:#b42318} .tag{display:inline-block;padding:2px 8px;border-radius:10px;background:#eef4ff;color:#2f6fed;font-size:12px;margin-right:6px}
    """
    body = f"""
<div class="wrap">
  <h1>{html.escape(title)}</h1>
  <div class="sub">策略：{html.escape(strategy)} ｜ 生成日期：{_date.today().isoformat()} ｜ <span class="tag">纯虚拟资金</span><span class="tag">T日信号→T+1开盘成交</span><span class="tag">不接券商</span></div>

  <div class="card"><h2>权益曲线（策略 vs 中证800）</h2>{svg}</div>

  <div class="card"><h2>核心指标</h2>{_table(["指标", "数值", "指标", "数值"], [[html.escape(c) if i in (0, 2) else c for i, c in enumerate(r)] for r in kpi_rows])}
  <div class="note">口径：年化 = (1+累计收益)^(252/交易日数)-1；最大回撤按每日收盘权益峰值回撤；成本含佣金万2.5（最低5元，双边）、印花税卖出0.05%、过户费双边0.001%、滑点0.1%。</div></div>

  <div class="card"><h2>持有期分布（按卖出交易日数）</h2>{_table(["持有期", "笔数/统计"], hp_rows or [["-", "-"]])}</div>

  <div class="card"><h2>分子策略表现（core 长期 / swing 波段 / short 1 日短线单独核算）</h2>
  {_table(["holding_type", "笔数", "买", "卖", "成交额", "费用", "已实现盈亏", "胜率"], ht_rows)}</div>

  <div class="card"><h2>核心池 vs 补充池</h2>{_table(["池", "快照数", "持仓记录", "平均只数", "平均合计权重", "最大单票权重"], pool_rows)}</div>

  <div class="card"><h2>月度收益（近 24 月）</h2>{_table(["月份", "收益"], mon_rows or [["-", "-"]])}</div>
  <div class="card"><h2>分年度表现</h2>{_table(["年份", "交易日", "策略收益", "基准收益", "超额", "最大回撤"], yr_rows or [["-", "-", "-", "-", "-", "-"]])}</div>
  {extra_html}
  <div class="note">本报告由 liang（梁）自动生成，仅用于本地虚拟资金研究与复盘，不构成任何投资建议。</div>
</div>
"""
    out_path.write_text(f"<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{style}</style></head><body>{body}</body></html>", encoding="utf-8")
    return out_path


def build_report_from_backtest(result, strategy: str = "s1", extras: dict | None = None) -> Path:
    return build_report(result, title=f"「梁」回测报告 · {strategy}", strategy=strategy, extras=extras)