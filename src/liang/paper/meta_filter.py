#!/usr/bin/env python
"""元标签信号滤波接入层（T-1259）。

职责：把 ``model.meta_label.walk_forward_meta_label`` 的通用能力接到盘后信号生成与自动闭环上，
面向「买入候选」做二级概率过滤（只否决，不新建信号、不误伤卖出/持有）。

核心约定
- 配置位于 ``cfg["signal_engine"]["meta_label"]``，``enabled`` 默认 ``False``，关闭时输出与旧行为完全一致；
- 特征全部来自因果面板：主模型分数 ``score``（S1 因果复合分或调用方传入 score_fn/score_panel）、
  近 20 日波动率 ``vol_20``、近 20 日成交额对数均值 ``liquidity_20``、以及门控模块同源的市场状态
  （regime / trend / vol_state / breadth）；构造时先把日线截断到信号日 ``<= date``，不使用未来数据；
- 训练严格 walk-forward：只用 ``date_idx <= R - horizon`` 且标签已实现的样本，特征标准化只在训练集 fit；
  概率缺失/样本不足/无标签/配置异常时安全降级——保留原始信号并写明原因，不抛异常、不伪造概率；
- 默认 ``veto_gate=True``：概率缺失不拦截（沿用原信号）；有概率时 ``p_execute >= probability_threshold``
  才保留买入信号，低于阈值的买入被过滤并在 reason 写入中文原因；卖出/持有信号原样保留；
- 纯虚拟研究辅助：不联网、不接实盘、不产生任何真实委托；不修改在线策略参数或注册表。
"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd

from ..model import meta_label as ML
from ..regime import detector as RD
from ..strategies import baselines as B

DEFAULT_META_CFG: dict[str, Any] = {
    "enabled": False,
    "prob_threshold": 0.55,
    "veto_gate": True,
    "horizon": 5,
    "step": 20,
    "train_window_days": 250,
    "min_train_samples": 80,
    "history_days": 320,
    "vol_window": 20,
    "liq_window": 20,
    "filter_actions": ["买"],
    "params": {},
}

META_OUTPUT_COLS = ["p_execute", "execute", "filter_reason", "meta_action", "retrain_date"]
REGIME_FEATURE_COLS = ("regime", "trend", "vol_state", "breadth")
PANEL_COLS = ["date", "code", "score", "vol_20", "liquidity_20", "side"] + list(REGIME_FEATURE_COLS)
_EMPTY_PANEL_COLS = ["date", "code", "score", "vol_20", "liquidity_20", "side"]


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
def get_meta_cfg(cfg: dict | None) -> dict[str, Any]:
    """读取 ``cfg["signal_engine"]["meta_label"]`` 并合并默认值 / 做合法性校验。"""
    raw = None
    if isinstance(cfg, dict):
        se = cfg.get("signal_engine") or {}
        if isinstance(se, dict):
            raw = se.get("meta_label")
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"signal_engine.meta_label 必须是 dict，得到 {type(raw).__name__}")
    out = dict(DEFAULT_META_CFG)
    out.update(raw)
    out["enabled"] = bool(out.get("enabled", False))
    try:
        thr = float(out.get("prob_threshold", 0.55))
    except (TypeError, ValueError):
        raise ValueError(f"meta_label.prob_threshold 非法：{out.get('prob_threshold')!r}") from None
    if not math.isfinite(thr) or not (0.0 <= thr <= 1.0):
        raise ValueError(f"meta_label.prob_threshold 必须在 [0,1]：{thr}")
    out["prob_threshold"] = thr
    out["veto_gate"] = bool(out.get("veto_gate", True))
    for key, lo in (("horizon", 1), ("step", 1), ("min_train_samples", 1), ("vol_window", 2),
                    ("liq_window", 2), ("history_days", 0), ("train_window_days", 0)):
        try:
            v = int(out.get(key))
        except (TypeError, ValueError):
            raise ValueError(f"meta_label.{key} 非法：{out.get(key)!r}") from None
        if v < lo:
            raise ValueError(f"meta_label.{key} 必须 >= {lo}：{v}")
        out[key] = v
    fa = out.get("filter_actions")
    if isinstance(fa, str):
        fa = [fa]
    if not isinstance(fa, (list, tuple)) or not fa:
        raise ValueError("meta_label.filter_actions 必须是非空动作列表（如 ['买']）")
    out["filter_actions"] = [str(x) for x in fa]
    if not isinstance(out.get("params"), dict):
        raise ValueError("meta_label.params 必须是 dict（透传给 MetaLabelClassifier）")
    out["params"] = dict(out["params"])
    return out


# ---------------------------------------------------------------------------
# 特征面板（严格因果）
# ---------------------------------------------------------------------------
def _norm_daily(daily: pd.DataFrame) -> pd.DataFrame:
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d["code"] = d["code"].astype(str).str.zfill(6)
    d = d.drop_duplicates(["date", "code"], keep="last")
    return d.sort_values(["date", "code"]).reset_index(drop=True)


def _wide_panel(score_fn, dates: pd.DatetimeIndex, codes: list[str]) -> pd.DataFrame:
    rows = {}
    for ts in dates:
        s = score_fn(ts)
        if s is None:
            rows[ts] = pd.Series(np.nan, index=codes, dtype=float)
            continue
        s = pd.Series(s, dtype=float).dropna()
        s.index = s.index.astype(str).str.zfill(6)
        rows[ts] = s.reindex(codes)
    w = pd.DataFrame.from_dict(rows, orient="index")
    w.index = pd.DatetimeIndex(w.index).normalize()
    return w.reindex(index=dates, columns=codes).astype(float)


def build_meta_feature_panel(daily: pd.DataFrame, *, score_panel: pd.DataFrame | None = None,
                             score_fn=None, scores: pd.Series | None = None,
                             regime_df: pd.DataFrame | None = None, cfg: dict | None = None,
                             date=None, history_days: int | None = None) -> pd.DataFrame:
    """构造元标签特征长表（date×code）：严格只用 ``<= date`` 的数据且窗口有限。

    返回列：date / code / score / vol_20 / liquidity_20 / side（恒为 1，表示买入方向）
    以及可得的市场状态列 regime / trend / vol_state / breadth。
    """
    meta = get_meta_cfg(cfg)
    if not isinstance(daily, pd.DataFrame) or len(daily) == 0:
        return pd.DataFrame(columns=_EMPTY_PANEL_COLS)
    d = _norm_daily(daily)
    ts = pd.Timestamp(date).normalize() if date is not None else pd.Timestamp(d["date"].max()).normalize()
    d = d[d["date"] <= ts]
    if len(d) == 0:
        return pd.DataFrame(columns=_EMPTY_PANEL_COLS)
    dates = list(pd.DatetimeIndex(sorted(d["date"].unique())))
    hd = meta["history_days"] if history_days is None else int(history_days)
    if hd and hd > 0:
        dates = dates[-hd:]
    idx = pd.DatetimeIndex(dates)
    d = d[d["date"].isin(idx)].copy()

    close_w = d.pivot_table(index="date", columns="code", values="close", aggfunc="last").sort_index()
    close_w = close_w.reindex(index=idx)
    close_w.columns = [str(c).zfill(6) for c in close_w.columns]
    codes = list(close_w.columns)

    ret_w = close_w.pct_change(fill_method=None)
    vol_w = ret_w.rolling(meta["vol_window"], min_periods=max(2, meta["vol_window"] // 4)).std()

    liq_col = "amount" if "amount" in d.columns else ("turnover" if "turnover" in d.columns else None)
    if liq_col is not None:
        amt_w = d.pivot_table(index="date", columns="code", values=liq_col, aggfunc="last").sort_index()
        amt_w = amt_w.reindex(index=idx, columns=codes).astype(float).clip(lower=0.0)
        liq_w = np.log1p(amt_w.rolling(meta["liq_window"], min_periods=max(2, meta["liq_window"] // 4)).mean())
    else:
        liq_w = pd.DataFrame(1.0, index=idx, columns=codes)

    if score_panel is not None:
        sw = score_panel.copy()
        sw.index = pd.DatetimeIndex(pd.to_datetime(sw.index)).normalize()
        sw.columns = [str(c).zfill(6) for c in sw.columns]
        sw = sw.reindex(index=idx, columns=codes).astype(float)
    elif score_fn is not None:
        sw = _wide_panel(score_fn, idx, codes)
    else:
        sfn = B.make_score_fn(d, list(B.S1_FACTORS))
        sw = _wide_panel(sfn, idx, codes)
    if scores is not None:
        s_today = pd.Series(scores, dtype=float).dropna()
        s_today.index = s_today.index.astype(str).str.zfill(6)
        sw.loc[ts] = s_today.reindex(codes)

    frames = []
    full_idx = pd.MultiIndex.from_product([idx, codes], names=["date", "code"])
    for w, col in ((sw, "score"), (vol_w, "vol_20"), (liq_w, "liquidity_20")):
        ww = w.reindex(index=idx, columns=codes).astype(float)
        ww.index.name = "date"
        ww.columns.name = "code"
        s = ww.stack()
        s.index = s.index.set_names(["date", "code"])
        frames.append(s.reindex(full_idx).rename(col).reset_index())
    panel = frames[0]
    for f in frames[1:]:
        panel = panel.merge(f, on=["date", "code"], how="left")
    close_mask = close_w.stack()
    close_mask.index = close_mask.index.set_names(["date", "code"])
    close_mask = close_mask.rename("_has_close").reset_index()
    panel = panel.merge(close_mask, on=["date", "code"], how="left")
    has_close = panel["_has_close"].astype(object).where(panel["_has_close"].notna(), False).astype(bool)
    panel = panel[panel["score"].notna() & has_close].drop(columns=["_has_close"]).reset_index(drop=True)
    panel["side"] = 1.0
    panel["code"] = panel["code"].astype(str).str.zfill(6)

    rdf = regime_df
    if rdf is None:
        try:
            rdf = RD.detect_regime(d, cfg=cfg)
        except Exception:  # noqa: BLE001 状态失败不阻断元标签（退化为无状态特征）
            rdf = None
    if isinstance(rdf, pd.DataFrame) and len(rdf) and "date" in rdf.columns:
        r = rdf.copy()
        r["date"] = pd.to_datetime(r["date"]).dt.normalize()
        keep = [c for c in ("label", "trend", "vol_state", "breadth") if c in r.columns]
        if keep:
            r = r[["date"] + keep].drop_duplicates("date")
            r = r.rename(columns={"label": "regime"})
            panel = panel.merge(r, on="date", how="left")
            for c in keep:
                key = "regime" if c == "label" else c
                if key in panel.columns:
                    panel[key] = panel[key].astype(object).where(panel[key].notna(), "unknown")

    return panel


# ---------------------------------------------------------------------------
# 过滤
# ---------------------------------------------------------------------------
def _f(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def filter_signals(signals: pd.DataFrame, daily: pd.DataFrame, *, date=None, cfg: dict | None = None,
                   score_panel: pd.DataFrame | None = None, score_fn=None, scores: pd.Series | None = None,
                   regime_df: pd.DataFrame | None = None) -> dict:
    """对盘后信号表做元标签概率标注/买入否决（纯函数，不写盘、不联网）。

    返回 ``{"annotated": 带元标签列的完整信号, "filtered": 过滤后信号(SIGNAL 列保留),
    "summary": 可 JSON 序列化摘要, "degraded": bool, "reason": str}``。
    """
    meta = get_meta_cfg(cfg)
    sig = signals.copy() if isinstance(signals, pd.DataFrame) else pd.DataFrame(columns=["date", "code", "action", "reason"])
    orig_cols = list(sig.columns)
    for c in ("date", "code", "action", "reason"):
        if c not in sig.columns:
            sig[c] = np.nan
    sig["code"] = sig["code"].astype(str).str.zfill(6)
    n_input = int(len(sig))
    n_buy = int((sig["action"] == "买").sum())
    summary: dict[str, Any] = {
        "enabled": bool(meta["enabled"]), "degraded": False, "reason": "",
        "threshold": float(meta["prob_threshold"]), "veto_gate": bool(meta["veto_gate"]),
        "filter_actions": list(meta["filter_actions"]),
        "date": None, "n_input": n_input, "n_buy": n_buy, "n_scored": 0,
        "n_kept": n_input, "n_filtered": 0, "n_filtered_buy": 0, "n_degraded": 0,
        "n_train": None, "retrain_date": None,
        "prob_min": None, "prob_mean": None, "prob_max": None,
    }

    def _annotate_default(reason_all: str | None = None):
        ann = sig.copy()
        for c in ("p_execute", "retrain_date"):
            ann[c] = np.nan if c == "p_execute" else ""
        ann["execute"] = True
        ann["filter_reason"] = reason_all if reason_all else ""
        ann["meta_action"] = "pass"
        return ann

    if not meta["enabled"]:
        reason = "未启用（signal_engine.meta_label.enabled=false）"
        summary["reason"] = reason
        ann = _annotate_default(reason)
        return {"annotated": ann, "filtered": sig[orig_cols].copy(), "summary": summary,
                "degraded": False, "reason": reason}

    if n_input == 0:
        reason = "无信号输入"
        summary["reason"] = reason
        ann = _annotate_default(reason)
        return {"annotated": ann, "filtered": sig[orig_cols].copy(), "summary": summary,
                "degraded": False, "reason": reason}

    def _degrade(reason: str):
        summary["degraded"] = True
        summary["reason"] = reason
        ann = _annotate_default(reason)
        ann["meta_action"] = "degraded"
        return {"annotated": ann, "filtered": sig[orig_cols].copy(), "summary": summary,
                "degraded": True, "reason": reason}

    try:
        ts = pd.Timestamp(date).normalize() if date is not None else pd.Timestamp(str(sig["date"].iloc[0])).normalize()
    except Exception:  # noqa: BLE001
        return _degrade("信号日期无法解析，降级保留原信号")
    ds = ts.strftime("%Y-%m-%d")
    summary["date"] = ds

    try:
        panel = build_meta_feature_panel(
            daily, score_panel=score_panel, score_fn=score_fn, scores=scores,
            regime_df=regime_df, cfg=cfg, date=ts,
        )
        if len(panel) == 0:
            return _degrade("元标签特征面板为空（数据不足/无有效打分），降级保留原信号")
        reg_cols = tuple(c for c in REGIME_FEATURE_COLS if c in panel.columns)
        mcfg = ML.MetaLabelConfig(
            horizon=meta["horizon"], step=meta["step"], train_window_days=meta["train_window_days"],
            min_train_samples=meta["min_train_samples"], prob_threshold=meta["prob_threshold"],
            veto_gate=meta["veto_gate"], score_col="score", side_col="side",
            regime_cols=reg_cols or None, vol_col="vol_20", liquidity_col="liquidity_20",
            params=meta["params"],
        )
        d_trunc = _norm_daily(daily)
        d_trunc = d_trunc[d_trunc["date"] <= ts]
        out, infos = ML.walk_forward_meta_label(panel, mcfg, daily=d_trunc, return_info=True)
    except Exception as e:  # noqa: BLE001 安全降级：不阻断盘后信号
        return _degrade(f"元标签滤波异常降级：{type(e).__name__}: {e}")

    day_out = out[out["date"].astype(str) == ds] if len(out) else out.iloc[0:0]
    p_map: dict[str, float] = {}
    r_map: dict[str, str] = {}
    if len(day_out):
        for _, r in day_out.iterrows():
            c = str(r["code"]).zfill(6)
            pv = _f(r.get("p_execute"))
            if pv is not None:
                p_map[c] = pv
            rd_ = r.get("retrain_date")
            if rd_ is not None and str(rd_) and str(rd_) != "nan":
                r_map[c] = str(rd_)

    info_last = infos[-1] if infos else {}
    buy_mask = sig["action"].astype(str).isin(meta["filter_actions"])
    n_degraded = 0
    prob_vals: list[float] = []
    keep_flags: list[bool] = []
    reasons: list[str] = []
    actions: list[str] = []
    p_series: list[float] = []
    r_series: list[str] = []
    for i in range(n_input):
        c = str(sig["code"].iloc[i]).zfill(6)
        is_buy = bool(buy_mask.iloc[i])
        pv = p_map.get(c)
        if pv is not None:
            p_series.append(pv)
            prob_vals.append(pv)
        else:
            p_series.append(float("nan"))
        r_series.append(r_map.get(c, ""))
        if not is_buy:
            keep_flags.append(True)
            reasons.append("非买入信号，元标签不过滤（保持原信号）")
            actions.append("pass")
            continue
        if pv is None:
            # 样本不足/未预测/无标签：安全降级，保留原信号
            n_degraded += 1
            keep_flags.append(True)
            reasons.append("元标签样本不足/未预测，降级保留原信号")
            actions.append("degraded")
            continue
        if pv >= meta["prob_threshold"]:
            keep_flags.append(True)
            reasons.append(f"通过元标签过滤：p_execute={pv:.3f} >= 阈值 {meta['prob_threshold']:.2f}")
            actions.append("execute")
        else:
            keep_flags.append(False)
            reasons.append(f"被元标签否决：p_execute={pv:.3f} < 阈值 {meta['prob_threshold']:.2f}")
            actions.append("filter")

    ann = sig.copy()
    ann["p_execute"] = p_series
    ann["execute"] = keep_flags
    ann["filter_reason"] = reasons
    ann["meta_action"] = actions
    ann["retrain_date"] = r_series

    kept = ann[ann["execute"]].copy()
    # 保留信号的 reason 写中文元标签原因（仅买入行；卖出/持有原样不动）
    for idx in kept.index:
        act = str(kept.at[idx, "meta_action"])
        if act in ("execute", "degraded"):
            base = kept.at[idx, "reason"]
            base = "" if (base is None or (isinstance(base, float) and math.isnan(base)) or str(base) == "nan") else str(base)
            extra = str(kept.at[idx, "filter_reason"])
            kept.at[idx, "reason"] = (base + "；" + extra) if base else extra
    filtered = kept[orig_cols].copy()

    n_scored = len(prob_vals)
    summary.update({
        "degraded": n_scored == 0,
        "reason": ("样本不足/无有效预测，降级保留原信号" if n_scored == 0 else "已启用"),
        "n_scored": int(n_scored),
        "n_kept": int(len(filtered)),
        "n_filtered": int(n_input - len(filtered)),
        "n_filtered_buy": int(n_input - len(filtered)),
        "n_degraded": int(n_degraded),
        "n_train": int(info_last["n_train"]) if info_last.get("n_train") is not None else None,
        "retrain_date": str(info_last.get("retrain_date")) if info_last.get("retrain_date") else None,
        "prob_min": round(min(prob_vals), 4) if prob_vals else None,
        "prob_mean": round(float(np.mean(prob_vals)), 4) if prob_vals else None,
        "prob_max": round(max(prob_vals), 4) if prob_vals else None,
    })
    return {"annotated": ann, "filtered": filtered, "summary": summary,
            "degraded": bool(summary["degraded"]), "reason": summary["reason"]}


def filter_signal_frame(signals: pd.DataFrame, daily: pd.DataFrame, *, date=None, cfg: dict | None = None,
                        score_panel: pd.DataFrame | None = None, score_fn=None, scores: pd.Series | None = None,
                        regime_df: pd.DataFrame | None = None, state: dict | None = None) -> pd.DataFrame:
    """供 ``paper.signals.generate_signal`` 调用：过滤信号并把摘要写入 ``state``（若有）。"""
    def _fallback(reason: str) -> pd.DataFrame:
        if isinstance(state, dict):
            state.update({"enabled": True, "degraded": True, "reason": reason,
                          "threshold": None, "veto_gate": None, "n_input": int(len(signals)),
                          "n_buy": int((signals["action"] == "买").sum()) if "action" in signals.columns else 0,
                          "n_scored": 0, "n_kept": int(len(signals)), "n_filtered": 0, "n_filtered_buy": 0,
                          "n_degraded": 0})
        return signals.copy()

    try:
        res = filter_signals(signals, daily, date=date, cfg=cfg, score_panel=score_panel,
                             score_fn=score_fn, scores=scores, regime_df=regime_df)
        if isinstance(state, dict):
            state.update(res["summary"])
        return res["filtered"]
    except Exception as e:  # noqa: BLE001 最外层兜底：元标签故障绝不影响盘后信号
        return _fallback(f"元标签滤波异常降级：{type(e).__name__}: {e}")


def annotated_records(res: dict, max_rows: int | None = None) -> list[dict]:
    """把 ``filter_signals`` 返回的 annotated 表转成 JSON 友好记录（便于报告/审计）。"""
    ann = res.get("annotated")
    if not isinstance(ann, pd.DataFrame) or len(ann) == 0:
        return []
    df = ann.head(max_rows) if max_rows else ann
    out = []
    for r in df.to_dict("records"):
        rec = {}
        for k, v in r.items():
            if isinstance(v, (np.integer,)):
                rec[k] = int(v)
            elif isinstance(v, (np.floating,)):
                rec[k] = _f(v)
            elif isinstance(v, (np.bool_,)):
                rec[k] = bool(v)
            elif v is None or isinstance(v, (str, bool, int)):
                rec[k] = v
            else:
                try:
                    if pd.isna(v):
                        rec[k] = None
                        continue
                except (TypeError, ValueError):
                    pass
                rec[k] = v if isinstance(v, float) and math.isfinite(v) else str(v)
        out.append(rec)
    return out


def summary_json(summary: dict) -> str:
    """可 JSON 序列化摘要字符串。"""
    return json.dumps(summary, ensure_ascii=False, sort_keys=True, default=str)


__all__ = [
    "DEFAULT_META_CFG", "META_OUTPUT_COLS", "REGIME_FEATURE_COLS",
    "get_meta_cfg", "build_meta_feature_panel", "filter_signals", "filter_signal_frame",
    "annotated_records", "summary_json",
]