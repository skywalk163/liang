"""轻量告警模块（T-22）：把自动流水线的异常/状态变更写入 outputs/alerts/alerts.jsonl 并可汇总为文本。"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

ALERT_COLS = ["ts", "date", "level", "category", "message"]


def alerts_path(cfg: dict) -> Path:
    p = Path(cfg.get("_root", ".")) / "outputs" / "alerts"
    p.mkdir(parents=True, exist_ok=True)
    return p / "alerts.jsonl"


def add_alert(cfg: dict, level: str, category: str, message: str, date=None, meta: dict | None = None) -> dict:
    """追加一条告警（JSONL），返回记录。level: info / warn / error。"""
    ts = datetime.now().isoformat(timespec="seconds")
    ds = pd.Timestamp(date).strftime("%Y-%m-%d") if date is not None else ts[:10]
    rec = {"ts": ts, "date": ds, "level": str(level), "category": str(category), "message": str(message)}
    if meta:
        rec["meta"] = meta
    p = alerts_path(cfg)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def load_alerts(cfg: dict, date=None, level: str | None = None) -> list[dict]:
    p = alerts_path(cfg)
    if not p.exists():
        return []
    out: list[dict] = []
    ds = pd.Timestamp(date).strftime("%Y-%m-%d") if date is not None else None
    for ln in p.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            rec = json.loads(ln)
        except Exception:  # noqa: BLE001
            continue
        if ds is not None and rec.get("date") != ds:
            continue
        if level is not None and rec.get("level") != level:
            continue
        out.append(rec)
    return out


def format_alerts(alerts: list[dict] | None = None) -> str:
    alerts = alerts or []
    if not alerts:
        return "_无告警_"
    return "\n".join(f"- [{a.get('level', 'info').upper()}] {a.get('date', '')} {a.get('category', '')}：{a.get('message', '')}"
                     for a in alerts)


def alert_summary(cfg: dict, date=None) -> dict:
    al = load_alerts(cfg, date=date)
    n_err = sum(1 for a in al if a.get("level") == "error")
    n_warn = sum(1 for a in al if a.get("level") == "warn")
    return {"date": pd.Timestamp(date).strftime("%Y-%m-%d") if date is not None else None, "n": len(al),
            "n_error": n_err, "n_warn": n_warn, "alerts": al}


def alerts_dataframe(cfg: dict, date=None) -> pd.DataFrame:
    al = load_alerts(cfg, date=date)
    if not al:
        return pd.DataFrame(columns=ALERT_COLS)
    df = pd.DataFrame(al)
    for c in ALERT_COLS:
        if c not in df.columns:
            df[c] = None
    return df[ALERT_COLS].reset_index(drop=True)