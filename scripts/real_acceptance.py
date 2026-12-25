"""真实数据验收编排脚本（T-1283）。

定位：**验收编排 / 证据收集器**，不是新的回测引擎；不伪造收益/IC/成交数据，缺失结果写 skipped/unknown。

用法示例：
    python scripts/real_acceptance.py --dry-run
    python scripts/real_acceptance.py --dry-run --min-stocks 300 --min-days 500
    python scripts/real_acceptance.py --out-dir outputs/reports
    python scripts/real_acceptance.py --allow-synthetic --min-stocks 3 --min-days 5 --dry-run

默认拒绝 synthetic/unknown 成分来源、快照期数 < 2、股票数/交易日数低于阈值的数据，
明确输出 ``REAL_DATA_REQUIRED`` 并以非 0 退出码退出；不会静默回退到合成数据。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

DEFAULT_MIN_STOCKS = 300
DEFAULT_MIN_DAYS = 500
DEFAULT_MIN_SNAPSHOTS = 2
REAL_DATA_CODE = "REAL_DATA_REQUIRED"

BOUNDARIES = [
    "本脚本是验收编排/证据收集器，不是新的回测引擎；不计算、不伪造收益/IC/成交数据。",
    "默认拒绝 synthetic/unknown 成分来源与不达标的数据规模，绝不静默回退合成数据。",
    "不写台账、不覆盖 docs/总验收报告.md；验收报告写入 outputs/reports/ 供人工审阅后回填。",
    "不联网：子命令统一带 --offline；缺失结果写 skipped/unknown。",
]


# ---------------------------- 工具函数 ----------------------------

def _py_home_env(home: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["LIANG_HOME"] = str(home)
    src = str(home / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _load_cfg(home: Path) -> dict:
    from liang.config import load_config

    try:
        return load_config(root=home)
    except Exception:  # noqa: BLE001 缺失配置时退回最小 cfg（只读体检）
        return {"_root": str(home)}


def _collect_daily(cfg: dict) -> dict[str, Any]:
    """只读日线覆盖：股票数 / 交易日数 / 起止日。"""
    from liang.data import store

    try:
        daily = store.read_daily(cfg, columns=["date", "code"])
    except Exception:  # noqa: BLE001
        daily = None
    if daily is None or len(daily) == 0:
        return {"n_rows": 0, "n_stocks": 0, "n_days": 0, "first_date": None, "last_date": None}
    dates = daily["date"].astype(str).str[:10]
    codes = daily["code"].astype(str)
    return {
        "n_rows": int(len(daily)),
        "n_stocks": int(codes.nunique()),
        "n_days": int(dates.nunique()),
        "first_date": str(dates.min()) if len(dates) else None,
        "last_date": str(dates.max()) if len(dates) else None,
    }


def _collect_constituents(cfg: dict) -> dict[str, Any]:
    """只读成分快照来源体检：优先逐期来源表（T-1282），兼容旧 meta。"""
    from liang.data import store

    # 1) 逐期来源汇总（若 pit.snapshot_sources 可用）
    ss: dict[str, Any] | None = None
    try:
        from liang.data import pit as _pit

        if hasattr(_pit, "snapshot_sources"):
            ss = _pit.snapshot_sources(cfg)
            snap = _pit.read_snapshots(cfg)
        else:  # pragma: no cover - 兼容未接入 T-1282 的旧代码
            snap = None
    except Exception:  # noqa: BLE001
        ss = None
        snap = None

    # 2) 兼容回退：直接读 index_constituents + index_constituents_meta
    if snap is None:
        try:
            raw = store.read_aux(cfg, "index_constituents")
        except Exception:  # noqa: BLE001
            raw = None
        if raw is not None and len(raw):
            import pandas as pd

            s = pd.DataFrame(raw).copy()
            if {"date", "index_code", "code"} <= set(s.columns):
                s["date"] = pd.to_datetime(s["date"], errors="coerce").dt.normalize()
                s = s[s["date"].notna()].copy()
                s["index_code"] = s["index_code"].astype(str).str.zfill(6)
                s["code"] = s["code"].astype(str).str.zfill(6)
                snap = s[["date", "index_code", "code"]]
            else:
                snap = pd.DataFrame(columns=["date", "index_code", "code"])
        else:
            import pandas as pd

            snap = pd.DataFrame(columns=["date", "index_code", "code"])

    meta_source = "unknown"
    meta_fallback = False
    try:
        meta = store.read_aux(cfg, "index_constituents_meta")
        if meta is not None and len(meta) and "source" in meta.columns:
            meta_source = str(meta["source"].iloc[0] or "unknown").strip().lower() or "unknown"
    except Exception:  # noqa: BLE001
        meta_source = "unknown"

    if ss is None:  # 旧代码路径：所有期按 meta 单一来源
        import pandas as pd

        n_dates = int(snap["date"].nunique()) if len(snap) else 0
        synthetic_markers = ("synthetic", "demo", "simulated", "fake", "offline")
        is_syn = any(m in meta_source for m in synthetic_markers)
        is_real = meta_source not in ("", "unknown") and not is_syn
        meta_fallback = bool(n_dates > 0)
        periods = [{"source": meta_source, "real": is_real, "synthetic": is_syn}] * n_dates
        ss = {
            "n_periods": int(snap.groupby(["date", "index_code"]).ngroups) if len(snap) else 0,
            "n_dates": n_dates,
            "has_real": bool(is_real and n_dates > 0),
            "has_synthetic": bool(is_syn and n_dates > 0),
            "synthetic_only": bool(n_dates > 0 and not is_real),
            "meta_fallback": meta_fallback,
            "by_source": {meta_source: n_dates} if n_dates else {},
            "periods": periods,
        }

    snap_dates: list[str] = []
    by_index_latest: dict[str, dict[str, Any]] = {}
    if snap is not None and len(snap) and "date" in snap.columns:
        import pandas as pd

        dts = pd.to_datetime(snap["date"], errors="coerce").dt.normalize()
        snap_dates = sorted({str(pd.Timestamp(d).date()) for d in dts.dropna().unique()})
        tmp = snap.assign(_date=dts).dropna(subset=["_date"])
        for idx, part in tmp.groupby(tmp["index_code"].astype(str)):
            latest = part["_date"].max()
            cur = part[part["_date"] == latest]
            by_index_latest[str(idx).zfill(6)] = {
                "date": str(pd.Timestamp(latest).date()),
                "n_codes": int(cur["code"].astype(str).nunique()),
            }
    n_periods = int(ss.get("n_periods") or 0)
    periods = ss.get("periods") or []
    sources: dict[str, int] = {}
    for p in periods:
        src = str(p.get("source") or "unknown")
        sources[src] = sources.get(src, 0) + 1
    return {
        "source_mode": "per_period_table" if not ss.get("meta_fallback") else "meta_fallback",
        "meta_source": meta_source,
        "meta_fallback": bool(ss.get("meta_fallback", meta_fallback)),
        "n_snapshot_dates": len(snap_dates),
        "n_periods": n_periods,
        "first_date": snap_dates[0] if snap_dates else None,
        "last_date": snap_dates[-1] if snap_dates else None,
        "snapshot_dates": snap_dates,
        "by_index_latest": dict(sorted(by_index_latest.items())),
        "sources": dict(sorted(sources.items())),
        "by_source": dict(sorted((ss.get("by_source") or sources).items())),
        "has_real_history": bool(ss.get("has_real", False)),
        "has_synthetic": bool(ss.get("has_synthetic", False)),
        "synthetic_only": bool(ss.get("synthetic_only", n_periods > 0 and not ss.get("has_real", False))),
        "warnings": list(ss.get("warnings") or []),
    }


def check_provenance(home: str | Path, *, min_stocks: int = DEFAULT_MIN_STOCKS,
                     min_days: int = DEFAULT_MIN_DAYS,
                     min_snapshots: int = DEFAULT_MIN_SNAPSHOTS,
                     allow_synthetic: bool = False, cfg: dict | None = None) -> dict[str, Any]:
    """真实来源体检：返回结构化 provenance / coverage / warnings / blocked / reasons。"""
    home_p = Path(home).resolve()
    cfg = cfg if cfg is not None else _load_cfg(home_p)
    daily = _collect_daily(cfg)
    cons = _collect_constituents(cfg)
    warnings: list[str] = []
    reasons: list[str] = []

    source_real = bool(cons["has_real_history"] and not cons["synthetic_only"])
    if cons["n_periods"] == 0 or cons["n_snapshot_dates"] == 0:
        reasons.append("没有任何指数成分快照（需至少 2 期真实历史快照）")
    elif not source_real:
        if allow_synthetic:
            warnings.append(
                "ALLOW_SYNTHETIC：允许合成/演示成分来源（source="
                f"{cons['meta_source']}），本报告不构成真实数据验收结论")
        else:
            reasons.append(
                f"成分快照来源为 non-real（meta_source={cons['meta_source']}, "
                f"by_source={cons['by_source']}）；默认禁止 synthetic/unknown 进入真实验收")
    if cons["n_snapshot_dates"] < int(min_snapshots):
        reasons.append(f"成分快照期数不足：{cons['n_snapshot_dates']} < {int(min_snapshots)}")
    if daily["n_stocks"] < int(min_stocks):
        reasons.append(f"日线股票数不足：{daily['n_stocks']} < {int(min_stocks)}")
    if daily["n_days"] < int(min_days):
        reasons.append(f"日线交易日数不足：{daily['n_days']} < {int(min_days)}")

    # warnings（不阻断，但要让读者看见）
    if cons["has_real_history"] and cons["has_synthetic"]:
        warnings.append("成分快照为混合来源（含 synthetic 期），真实历史覆盖不完整")
    if cons["meta_fallback"]:
        warnings.append("部分快照期缺少逐期来源记录，已兼容回退 index_constituents_meta")
    for w in cons.get("warnings") or []:
        if w not in warnings and "没有任何指数成分快照" not in w:
            warnings.append(str(w))

    blocked = bool(reasons)
    return {
        "home": str(home_p),
        "provenance": {
            "daily_source": "local_parquet",
            "constituents": cons,
            "checks": {
                "source_real": source_real,
                "snapshot_periods_ok": cons["n_snapshot_dates"] >= int(min_snapshots),
                "stocks_ok": daily["n_stocks"] >= int(min_stocks),
                "days_ok": daily["n_days"] >= int(min_days),
            },
        },
        "daily_coverage": daily,
        "pit_snapshot_coverage": {
            "n_snapshot_dates": cons["n_snapshot_dates"],
            "n_periods": cons["n_periods"],
            "first_date": cons["first_date"],
            "last_date": cons["last_date"],
            "snapshot_dates": cons["snapshot_dates"],
            "by_index_latest": cons["by_index_latest"],
            "sources": cons["sources"],
            "has_real_history": cons["has_real_history"],
            "synthetic_only": cons["synthetic_only"],
            "meta_fallback": cons["meta_fallback"],
        },
        "warnings": warnings,
        "reasons": reasons,
        "blocked": blocked,
        "code": REAL_DATA_CODE if blocked else None,
        "synthetic_preview": bool(allow_synthetic and not source_real),
        "thresholds": {"min_stocks": int(min_stocks), "min_days": int(min_days),
                       "min_snapshots": int(min_snapshots), "allow_synthetic": bool(allow_synthetic)},
    }


# ---------------------------- 命令计划 ----------------------------

def _has_saved_predictions(home: Path) -> bool:
    d = home / "outputs" / "pred"
    if not d.exists():
        return False
    return (d / "pred_all.parquet").exists() or any(p.suffix == ".parquet" for p in d.glob("*.parquet"))


def _range_args(start: str | None, end: str | None) -> list[str]:
    out: list[str] = []
    if start:
        out += ["--start", str(start)]
    if end:
        out += ["--end", str(end)]
    return out


def build_command_plan(home: str | Path, *, start: str | None = None, end: str | None = None,
                       quick: bool = False, min_stocks: int = DEFAULT_MIN_STOCKS,
                       min_days: int = DEFAULT_MIN_DAYS, allow_synthetic: bool = False,
                       daily: dict | None = None, cfg: dict | None = None) -> list[dict[str, Any]]:
    """构建待执行命令计划（不执行）。"""
    home_p = Path(home).resolve()
    py = sys.executable
    me = str(Path(__file__).resolve())
    env_args = ["--home", str(home_p), "--min-stocks", str(int(min_stocks)),
                "--min-days", str(int(min_days))]
    if allow_synthetic:
        env_args.append("--allow-synthetic")
    rng = _range_args(start, end)

    commands: list[dict[str, Any]] = [{
        "id": "data_pit_audit", "title": "数据与 PIT 幸存者偏差审计（只读）",
        "cmd": [py, me, *env_args, "--audit-json"],
        "required": True, "manual": False, "skipped": False, "skip_reason": None,
    }]

    if daily is None:
        cfg2 = cfg if cfg is not None else _load_cfg(home_p)
        daily = _collect_daily(cfg2)
    n_days = int((daily or {}).get("n_days") or 0)
    has_pred = _has_saved_predictions(home_p)
    has_lgbm = importlib.util.find_spec("lightgbm") is not None
    lgbm_skip: str | None = None
    if not has_pred:
        if not has_lgbm:
            lgbm_skip = "缺少依赖 lightgbm 且无已保存预测（outputs/pred）"
        elif n_days < 130:
            lgbm_skip = f"无已保存预测且交易日数不足以 lgbm walk-forward 训练（需要≥130 日，当前 {n_days} 日）"

    if quick and lgbm_skip is None and not has_pred:
        commands.append({
            "id": "train_lgbm_quick", "title": "lgbm 快速训练（--quick，生成预测）",
            "cmd": [py, "-m", "liang", "train", "--quick", "--offline", *rng],
            "required": False, "manual": False, "skipped": False, "skip_reason": None,
        })

    for sid in ("s1", "s2"):
        commands.append({
            "id": f"backtest_{sid}", "title": f"回测策略 {sid}",
            "cmd": [py, "-m", "liang", "backtest", "--strategy", sid, "--offline", *rng],
            "required": True, "manual": False, "skipped": False, "skip_reason": None,
        })
    commands.append({
        "id": "backtest_lgbm", "title": "回测策略 lgbm",
        "cmd": [py, "-m", "liang", "backtest", "--strategy", "lgbm", "--offline", *rng],
        "required": True, "manual": False,
        "skipped": bool(lgbm_skip), "skip_reason": lgbm_skip,
    })
    commands.append({
        "id": "full_tests", "title": "全量测试回归（建议步骤，非核心）",
        "cmd": [py, "-m", "pytest", "-q", "tests"],
        "required": False, "manual": False, "skipped": False, "skip_reason": None,
    })
    commands.append({
        "id": "docs_backfill", "title": "人工审阅本报告后回填 docs/总验收报告.md（脚本不自动改写）",
        "cmd": None, "required": False, "manual": True, "skipped": False, "skip_reason": None,
    })
    return commands


# ---------------------------- 指标解析 ----------------------------

_PCT_PATTERNS = {
    "total_return_pct": r"总收益\s*(-?\d+(?:\.\d+)?)%",
    "annual_return_pct": r"年化\s*(-?\d+(?:\.\d+)?)%",
    "excess_annual_pct": r"超额\s*(-?\d+(?:\.\d+)?)%",
    "max_drawdown_pct": r"回撤\s*(-?\d+(?:\.\d+)?)%",
}
_Trades_PATTERN = r"成交\s*(\d+)\s*笔"


def parse_metrics(output: str) -> dict[str, Any]:
    """从回测 stdout 解析已知指标；解析不到的一律不写（unknown），不伪造。"""
    text = str(output or "")
    out: dict[str, Any] = {"parsed": False, "source": "stdout_regex"}
    for key, pat in _PCT_PATTERNS.items():
        m = re.search(pat, text)
        if m:
            try:
                out[key] = float(m.group(1))
            except ValueError:
                pass
    m = re.search(_Trades_PATTERN, text)
    if m:
        try:
            out["trades"] = int(m.group(1))
        except ValueError:
            pass
    out["parsed"] = any(k in out for k in (*_PCT_PATTERNS.keys(), "trades"))
    return out if out["parsed"] else {"parsed": False, "source": "unknown"}


# ---------------------------- Markdown ----------------------------

def render_markdown(report: dict[str, Any]) -> str:
    """把结构化验收报告渲染为紧凑 Markdown 清单。"""
    lines: list[str] = ["# 真实数据验收报告", ""]
    lines.append(f"- 生成时间：{report.get('generated_at')}")
    lines.append(f"- 模式：`{report.get('mode')}`；状态：`{report.get('status')}`；退出码：`{report.get('exit_code')}`")
    if report.get("code"):
        lines.append(f"- **{report['code']}**：拒绝进入真实验收（详见原因）")
    if report.get("synthetic_preview"):
        lines.append("- ⚠ 本报告使用 `--allow-synthetic` 预览，**不构成真实数据验收结论**")
    lines.append(f"- 仓库：`{report.get('home')}`")
    params = report.get("params") or {}
    lines.append(f"- 参数：start={params.get('start')} end={params.get('end')} quick={params.get('quick')} "
                 f"min_stocks={params.get('min_stocks')} min_days={params.get('min_days')} "
                 f"allow_synthetic={params.get('allow_synthetic')}")

    dc = report.get("daily_coverage") or {}
    lines += ["", "## 日线覆盖", "",
              "| 行数 | 股票数 | 交易日数 | 起止 |", "| ---: | ---: | ---: | --- |",
              f"| {dc.get('n_rows')} | {dc.get('n_stocks')} | {dc.get('n_days')} | "
              f"{dc.get('first_date')} ~ {dc.get('last_date')} |"]
    pc = report.get("pit_snapshot_coverage") or {}
    lines += ["", "## PIT 成分快照覆盖", "",
              f"- 快照期数：{pc.get('n_snapshot_dates')} 个日期 / {pc.get('n_periods')} 个 (date,index_code) 期",
              f"- 起止：{pc.get('first_date')} ~ {pc.get('last_date')}",
              f"- 来源：{pc.get('sources')}（real={pc.get('has_real_history')}, synthetic_only={pc.get('synthetic_only')}, "
              f"meta_fallback={pc.get('meta_fallback')}）"]
    latest = pc.get("by_index_latest") or {}
    if latest:
        lines.append("- 最新一期分指数：" + "；".join(
            f"{k}({v.get('date')}, {v.get('n_codes')}只)" for k, v in latest.items()))
    if pc.get("snapshot_dates"):
        ds = pc["snapshot_dates"]
        lines.append("- 快照日：" + ", ".join(ds[:12]) + (" ..." if len(ds) > 12 else ""))

    reasons = report.get("reasons") or []
    if reasons:
        lines += ["", "## 拒绝原因", ""]
        for r in reasons:
            lines.append(f"- {r}")
    warnings = report.get("warnings") or []
    if warnings:
        lines += ["", "## 警告", ""]
        for w in warnings:
            lines.append(f"- {w}")

    cmds = report.get("commands") or []
    lines += ["", "## 命令计划与执行结果", "",
              "| 步骤 | 状态 | 退出码 | 耗时(s) | 说明 |", "| --- | --- | ---: | ---: | --- |"]
    for c in cmds:
        line = c.get("cmd")
        cmd_s = " ".join(line) if isinstance(line, list) else ("（人工步骤）" if c.get("manual") else "（无）")
        note = c.get("skip_reason") or c.get("error") or cmd_s
        lines.append(f"| {c.get('id')} | {c.get('status')} | {c.get('exit_code') if c.get('exit_code') is not None else '-'} "
                     f"| {c.get('duration_s') if c.get('duration_s') is not None else '-'} | {note} |")
    metrics_rows = [c for c in cmds if (c.get("metrics") or {}).get("parsed")]
    if metrics_rows:
        lines += ["", "## 回测指标（stdout 解析，未解析即 unknown）", ""]
        for c in metrics_rows:
            m = c["metrics"]
            lines.append(f"- {c['id']}: 总收益={m.get('total_return_pct')}% 年化={m.get('annual_return_pct')}% "
                         f"超额={m.get('excess_annual_pct')}% 回撤={m.get('max_drawdown_pct')}% 成交={m.get('trades')} 笔")
    lines += ["", "## 输出边界", ""]
    for b in report.get("boundaries") or BOUNDARIES:
        lines.append(f"- {b}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------- 执行编排 ----------------------------

def _default_runner(cmd, **kwargs):
    return subprocess.run(cmd, **kwargs)


def _run_one(cmd: list[str], *, home: Path, runner: Callable, timeout: int,
             log_path: Path) -> dict[str, Any]:
    t0 = time.time()
    env = _py_home_env(home)
    try:
        proc = runner(cmd, cwd=str(home), env=env, capture_output=True, text=True,
                      encoding="utf-8", errors="replace", timeout=timeout)
        rc = int(getattr(proc, "returncode", 1) or 0)
        out = str(getattr(proc, "stdout", "") or "")
        err = str(getattr(proc, "stderr", "") or "")
        status = "ok" if rc == 0 else "failed"
        err_note = ""
    except subprocess.TimeoutExpired as e:
        rc, out, err = 124, str(e.stdout or ""), str(e.stderr or "")
        status = "failed"
        err_note = f"timeout after {timeout}s"
    except Exception as e:  # noqa: BLE001 子进程启动失败也要落证据，不中断整批
        rc, out, err = 127, "", f"{type(e).__name__}: {e}"
        status = "failed"
        err_note = f"{type(e).__name__}: {e}"
    dur = round(time.time() - t0, 3)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_text = (
        f"$ {' '.join(cmd)}\n"
        f"cwd: {home}\n"
        f"exit_code: {rc}\n"
        f"duration_s: {dur}\n"
        f"--- stdout ---\n{out}\n"
        f"--- stderr ---\n{err}\n"
    )
    try:
        log_path.write_text(log_text, encoding="utf-8")
    except OSError:
        pass
    return {
        "status": status, "exit_code": rc, "duration_s": dur,
        "metrics": parse_metrics(out) if rc == 0 else {"parsed": False, "source": "unknown"},
        "log": str(log_path),
        "stdout_tail": "\n".join(out.splitlines()[-15:]),
        "stderr_tail": "\n".join(err.splitlines()[-15:]),
        "error": err_note or ("" if rc == 0 else f"exit code {rc}"),
    }


def run_acceptance(home: str | Path | None = None, *, start: str | None = None,
                   end: str | None = None, quick: bool = False, dry_run: bool = False,
                   out_dir: str | Path | None = None,
                   min_stocks: int = DEFAULT_MIN_STOCKS, min_days: int = DEFAULT_MIN_DAYS,
                   allow_synthetic: bool = False,
                   runner: Callable | None = None, now: str | None = None,
                   timeout: int | None = None, cfg: dict | None = None) -> dict[str, Any]:
    """验收编排主入口：体检 → 命令计划 →（非 dry-run 时）执行 → 落盘 JSON/MD。

    返回 report 字典（含 ``exit_code``）。``runner`` 可注入 mock（签名同 subprocess.run）。
    """
    home_p = Path(home or ROOT).resolve()
    cfg_loc = cfg if cfg is not None else _load_cfg(home_p)
    out_p = Path(out_dir).resolve() if out_dir else (home_p / "outputs" / "reports")
    out_p.mkdir(parents=True, exist_ok=True)
    ts = str(now or time.strftime("%Y%m%d_%H%M%S"))
    ts = re.sub(r"[^0-9A-Za-z_\-]", "", ts) or time.strftime("%Y%m%d_%H%M%S")
    report_json = out_p / f"real_acceptance_{ts}.json"
    report_md = out_p / f"real_acceptance_{ts}.md"
    runner = runner or _default_runner
    timeout = int(timeout if timeout is not None else os.environ.get("REAL_ACCEPTANCE_TIMEOUT", "1800"))

    prov = check_provenance(home_p, min_stocks=min_stocks, min_days=min_days,
                            allow_synthetic=allow_synthetic, cfg=cfg_loc)
    commands = build_command_plan(home_p, start=start, end=end, quick=quick,
                                  min_stocks=min_stocks, min_days=min_days,
                                  allow_synthetic=allow_synthetic,
                                  daily=prov.get("daily_coverage"), cfg=cfg_loc)
    blocked = bool(prov["blocked"])
    mode = "dry_run" if dry_run else "execute"
    logs_dir = out_p / "logs"

    if blocked:
        for c in commands:
            c["status"] = "manual" if c.get("manual") else "skipped"
            c["exit_code"] = None
            c["duration_s"] = None
            c["metrics"] = None
            c["log"] = None
            if not c.get("manual"):
                c["skip_reason"] = REAL_DATA_CODE
            c["attempted"] = False
        exit_code = 2
        status = "blocked"
    elif dry_run:
        for c in commands:
            if c.get("manual"):
                c["status"] = "manual"
            elif c.get("skipped"):
                c["status"] = "skipped"
            else:
                c["status"] = "planned"
            c["exit_code"] = None
            c["duration_s"] = None
            c["metrics"] = None
            c["log"] = None
            c["attempted"] = False
        exit_code = 0
        status = "dry_run"
    else:
        required_failed = False
        for c in commands:
            if c.get("manual"):
                c["status"] = "manual"
                c["exit_code"] = None
                c["duration_s"] = None
                c["metrics"] = None
                c["log"] = None
                c["attempted"] = False
                continue
            if c.get("skipped"):
                c["status"] = "skipped"
                c["exit_code"] = None
                c["duration_s"] = None
                c["metrics"] = None
                c["log"] = None
                c["attempted"] = False
                continue
            res = _run_one(c["cmd"], home=home_p, runner=runner, timeout=timeout,
                           log_path=logs_dir / f"{c['id']}.log")
            c.update(res)
            c["attempted"] = True
            if c["status"] != "ok" and c.get("required"):
                required_failed = True
        exit_code = 1 if required_failed else 0
        status = "failed" if required_failed else "ok"

    cmd_summary = {
        "n_total": len(commands),
        "n_ok": sum(1 for c in commands if c.get("status") == "ok"),
        "n_failed": sum(1 for c in commands if c.get("status") == "failed"),
        "n_skipped": sum(1 for c in commands if c.get("status") in ("skipped", "manual")),
        "n_planned": sum(1 for c in commands if c.get("status") == "planned"),
    }
    report: dict[str, Any] = {
        "tool": "real_acceptance",
        "version": 1,
        "generated_at": now or time.strftime("%Y-%m-%dT%H:%M:%S"),
        "home": str(home_p),
        "mode": mode,
        "status": status,
        "exit_code": exit_code,
        "code": prov.get("code"),
        "blocked": blocked,
        "reasons": prov.get("reasons") or [],
        "synthetic_preview": prov.get("synthetic_preview", False),
        "params": {
            "start": start, "end": end, "quick": bool(quick), "out_dir": str(out_p),
            "min_stocks": int(min_stocks), "min_days": int(min_days),
            "allow_synthetic": bool(allow_synthetic),
        },
        "provenance": prov["provenance"],
        "daily_coverage": prov["daily_coverage"],
        "pit_snapshot_coverage": prov["pit_snapshot_coverage"],
        "warnings": prov["warnings"],
        "commands": commands,
        "summary": cmd_summary,
        "boundaries": BOUNDARIES,
        "report_paths": {"json": str(report_json), "md": str(report_md)},
    }
    try:
        report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        report_md.write_text(render_markdown(report), encoding="utf-8")
    except OSError as e:  # noqa: BLE001 报告落盘失败不掩盖验收状态，写入 warnings 返回
        report["warnings"].append(f"报告落盘失败：{e}")
    return report


# ---------------------------- CLI ----------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="real_acceptance",
        description="真实数据验收编排与报告生成（默认拒绝 synthetic；不联网、不接实盘）")
    p.add_argument("--home", default=str(ROOT), help="仓库根目录（默认脚本上一级）")
    p.add_argument("--start", default=None, help="回测区间起始 YYYY-MM-DD")
    p.add_argument("--end", default=None, help="回测区间结束 YYYY-MM-DD")
    p.add_argument("--quick", action="store_true", help="训练/回测快速模式（lgbm 先跑 --quick 训练）")
    p.add_argument("--dry-run", action="store_true", help="只体检+生成验收计划，不训练/不撮合")
    p.add_argument("--out-dir", default=None, help="报告与日志输出目录（默认 <home>/outputs/reports）")
    p.add_argument("--min-stocks", type=int, default=DEFAULT_MIN_STOCKS)
    p.add_argument("--min-days", type=int, default=DEFAULT_MIN_DAYS)
    p.add_argument("--allow-synthetic", action="store_true",
                   help="仅用于测试/演示：允许 synthetic 数据预览（不构成真实验收结论）")
    p.add_argument("--audit-json", action="store_true", help="只输出来源体检 JSON（供验收计划内部调用）")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    home = Path(args.home).resolve()
    if args.audit_json:
        prov = check_provenance(home, min_stocks=args.min_stocks, min_days=args.min_days,
                                allow_synthetic=args.allow_synthetic)
        print(json.dumps(prov, ensure_ascii=False, indent=2))
        if prov["blocked"]:
            print(f"{REAL_DATA_CODE}: " + "；".join(prov.get("reasons") or []), file=sys.stderr)
            return 2
        return 0
    report = run_acceptance(
        home, start=args.start, end=args.end, quick=args.quick, dry_run=args.dry_run,
        out_dir=args.out_dir, min_stocks=args.min_stocks, min_days=args.min_days,
        allow_synthetic=args.allow_synthetic)
    if report["blocked"]:
        print(f"{REAL_DATA_CODE}: " + "；".join(report.get("reasons") or []))
    print(f"[real_acceptance] mode={report['mode']} status={report['status']} "
          f"exit_code={report['exit_code']} -> {report['report_paths']['json']}")
    for c in report["commands"]:
        print(f"  - {c['id']}: {c['status']}"
              + (f"（{c.get('skip_reason')}）" if c.get("skip_reason") else "")
              + (f" rc={c.get('exit_code')}" if c.get("exit_code") is not None else ""))
    return int(report["exit_code"])


if __name__ == "__main__":
    sys.exit(main())