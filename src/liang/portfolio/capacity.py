"""容量估算（S4-c）：按“单票单日成交量 ≤ 当日成交额 5%”估算可承载资金上限，
并给出虚拟 8 万 / 50 万 / 300 万三档的冲击成本与建仓天数估算。

冲击成本用平方根经验模型（粗略量级，非精确预测）：
    participation = 单票持仓金额 / 该票 20 日日均成交额
    impact_bps = impact_coef * sqrt(participation) * 1e4
默认 impact_coef=0.05 → participation=5% 时约 112 bps 单边。
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

DEFAULT_TIERS = (80_000, 500_000, 3_000_000)


def daily_adv(daily: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """宽表：日期 × 代码 的滚动 window 日日均成交额（元）。"""
    df = daily.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["code"] = df["code"].astype(str).str.zfill(6)
    amt = df.pivot_table(index="date", columns="code", values="amount", aggfunc="last").sort_index()
    return amt.rolling(int(window), min_periods=max(1, int(window) // 2)).mean()


def latest_adv(daily: pd.DataFrame, window: int = 20, as_of=None) -> pd.Series:
    """每个代码在 as_of（默认最后一天）时的窗口日均成交额。"""
    adv = daily_adv(daily, window=window)
    if as_of is not None:
        adv = adv[adv.index <= pd.Timestamp(as_of).normalize()]
    if len(adv) == 0:
        return pd.Series(dtype=float)
    s = adv.ffill().iloc[-1].dropna()
    return s[s > 0]


def estimate_capacity(daily: pd.DataFrame, weights: Mapping[str, float] | None = None,
                      adv: pd.Series | None = None, window: int = 20, adv_pct: float = 0.05,
                      tiers: tuple[int, ...] = DEFAULT_TIERS, impact_coef: float = 0.05,
                      as_of=None) -> dict:
    """估算可承载资金上限与三档虚拟规模的冲击成本。

    weights: {code: 目标权重}；None 时用最近 window 日成交额最大的前 20 只等权（总仓 100%）。
    返回 dict：capacity(资金上限, 元), binding_code, n_holdings, adv_pct, window, tiers(DataFrame),
              tiers_raw(list of dict)。
    tier 列：capital, capacity_utilization, avg_participation, max_participation, days_to_build, est_impact_bps
    """
    if adv is None:
        adv = latest_adv(daily, window=window, as_of=as_of)
    adv = pd.Series(adv, dtype=float).dropna()
    adv.index = adv.index.astype(str).str.zfill(6)
    adv = adv[adv > 0]
    if len(adv) == 0:
        raise ValueError("无有效成交额数据，无法估算容量")
    if weights is None:
        top = adv.sort_values(ascending=False).head(20).index
        w = {c: 1.0 / len(top) for c in top}
    else:
        w = {str(k).zfill(6): float(v) for k, v in weights.items() if float(v) > 0}
    w = {c: v for c, v in w.items() if c in adv.index}
    if not w:
        raise ValueError("持仓标的均无成交额数据")
    tot = sum(w.values())
    w = {c: v / tot for c, v in w.items()}  # 按 100% 仓位口径折算
    # 单票可承载资金：w_i * A <= adv_pct * ADV_i  →  A_i = adv_pct*ADV_i / w_i
    caps = {c: float(adv_pct) * float(adv[c]) / w[c] for c in w}
    binding = min(caps, key=lambda c: caps[c])
    capacity = float(caps[binding])
    rows = []
    for cap in tiers:
        parts = {c: float(cap) * w[c] / float(adv[c]) for c in w}
        max_part = float(max(parts.values()))
        avg_part = float(np.mean(list(parts.values())))
        days = max_part / float(adv_pct)  # 每个交易日最多吃 5% 成交额 → 建仓需要的天数
        impact = float(impact_coef) * float(np.sqrt(max_part)) * 1e4
        rows.append({
            "capital": float(cap),
            "capacity_utilization": float(cap) / capacity if capacity > 0 else float("inf"),
            "avg_participation": avg_part,
            "max_participation": max_part,
            "days_to_build": days,
            "est_impact_bps": impact,
        })
    tiers_df = pd.DataFrame(rows, columns=["capital", "capacity_utilization", "avg_participation",
                                           "max_participation", "days_to_build", "est_impact_bps"])
    return {
        "capacity": capacity,
        "binding_code": binding,
        "n_holdings": len(w),
        "adv_pct": float(adv_pct),
        "window": int(window),
        "tiers": tiers_df,
        "tiers_raw": rows,
    }


def capacity_report(cfg: dict | None, daily: pd.DataFrame, weights: Mapping[str, float] | None = None,
                    path=None, top_n: int = 20, **kw) -> tuple[dict, Path | None]:
    """生成容量报告（可选写 Markdown），返回 (估算结果 dict, 路径)。"""
    if weights is None:
        adv = latest_adv(daily, window=int(kw.get("window", 20)))
        top = adv.sort_values(ascending=False).head(int(top_n)).index
        weights = {c: 1.0 / len(top) for c in top} if len(top) else None
    est = estimate_capacity(daily, weights=weights, **kw)
    p: Path | None = None
    if path:
        lines = ["# 容量估算报告", "",
                 f"- 口径：单票单日成交量 ≤ 当日成交额 {est['adv_pct']:.0%}（{est['window']} 日日均成交额），持仓 {est['n_holdings']} 只",
                 f"- **可承载资金上限（100% 仓位口径）：{est['capacity'] / 1e8:.3f} 亿元**（约束标的：{est['binding_code']}）",
                 "", "| 虚拟资金规模 | 容量占用 | 平均参与率 | 最大参与率 | 建仓天数 | 估算冲击成本(bps, 单边) |",
                 "| --- | --- | --- | --- | --- | --- |"]
        for r in est["tiers_raw"]:
            lines.append(f"| {r['capital'] / 1e4:.0f} 万 | {r['capacity_utilization']:.2%} | {r['avg_participation']:.4%} | "
                         f"{r['max_participation']:.4%} | {r['days_to_build']:.1f} | {r['est_impact_bps']:.1f} |")
        lines += ["", "> 说明：冲击成本为平方根经验模型的粗略量级估算，仅用于虚拟账户容量评估；不构成任何投资建议。"]
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return est, p