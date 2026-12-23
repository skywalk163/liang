#!/usr/bin/env python
"""自动研究流水线（T-21）：预注册 → 初筛 → 回测 → 评审 → 晋级/淘汰，并记录预算与实验日志。

- 候选来源：因子库因子随机线性组合（受限随机搜索，非无限枚举），每周新候选数受 max_new_candidates_per_week 限制；
- 预注册：候选必须先写入 research_queue（假设/适用状态/失效条件/评价指标）才允许回测，缺失即拒绝；
- 初筛：样本外 RankIC、ICIR、分组单调性、换手、与在线策略相关性（< 0.7）；
- 回测：标准成本后回测（样本外区间）；
- 评审：按规则打分，达标 → backtest_pass（月度再晋级 paper 虚拟观察）；不满足 → 记录原因淘汰；
- 预算：每日研究时长上限、每周新候选上限、每月晋级上限、在线策略上限；
- 自动追加 docs/实验记录.md；不做暴力枚举，不做深度学习因子生成，不自动修改在线策略参数。

本文件也作为 CLI 动态入口：``liang research run --weekly|--monthly [--dry-run]``。
"""
from __future__ import annotations

import json
import sys
import time as _time
from datetime import datetime
from pathlib import Path

# --- 动态加载入口自举：保证 `liang` 包可导入 ---------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from liang.strategies import baselines as B  # noqa: E402
from liang.strategies import lifecycle as LC  # noqa: E402
from liang.strategies import registry as RG  # noqa: E402

QUEUE_COLS = ["candidate_id", "created_at", "week", "hypothesis", "factors", "applicable_regime",
              "invalidation_rule", "metric_target", "status", "ins_ic", "oos_ic", "oos_icir", "monotonic",
              "turnover", "excess_annual", "max_drawdown", "corr_online", "score", "verdict", "reason",
              "reviewed_at", "promoted_at", "signal_mode", "filter_params"]
REQUIRED_PREREG = ["hypothesis", "factors", "applicable_regime", "invalidation_rule", "metric_target"]
DEFAULT_THRESHOLDS = {"min_oos_ic": 0.01, "min_excess": 0.02, "min_icir": 0.0, "max_drawdown": 0.25,
                      "max_corr": 0.7}

FACTOR_POOL = ["rev_20", "mom_60", "mom_120", "vol_20", "turnover_mean_20", "turnover_chg_5_20",
               "pv_corr_20", "log_amount_20", "amihud_20", "rsi_14", "boll_pos_20", "alpha006",
               "alpha012", "alpha033", "shadow_ratio_20", "intraday_ret_20", "overnight_ret_20"]


def research_params(cfg: dict) -> dict:
    p = {"daily_time_limit_min": 120, "cpu_threads": 4, "max_new_candidates_per_week": 5,
         "max_promotions_per_month": 2, "prerequisite_required": True,
         "experiment_log": "docs/实验记录.md",
         "enable_threshold_candidates": False, "threshold_prob": 0.25}
    if cfg:
        r = cfg.get("research", {}) or {}
        for k in p:
            if k in r:
                p[k] = r[k]
    return p


# ---------------------------------------------------------------------------
# 研究队列（DuckDB；进程内复用同一连接，规避 DuckDB 2.0.1 在 Windows 上
# 同进程反复 close/reopen 时 WAL checkpoint 迭代号不一致的兼容问题）
# ---------------------------------------------------------------------------
import duckdb  # noqa: E402


def _open_duckdb(path):
    """打开 DuckDB 连接（DuckDB 2.0.1 / Windows 跨进程 WAL 兼容包装）。

    已知问题：进程内 close 后 DuckDB 内部仍缓存数据库实例，遗留的 .wal 是已 checkpoint 的旧文件头，
    下一个进程 connect 时因 checkpoint iteration 不一致抛 IOException（Failure while replaying WAL file）。
    处理：连接前若存在残留 .wal，先重命名为 .wal.stale 备份（不直接删除，防意外数据丢失），再连接；
    若连接仍报 IOException，清理 .wal 后重试。
    """
    import time as _t

    p = Path(path) if not isinstance(path, Path) else path
    wp = Path(str(p) + ".wal")
    if wp.exists() and p.exists():
        try:
            bak = Path(str(p) + ".wal.stale")
            if bak.exists():
                bak.unlink()
            wp.replace(bak)
        except OSError:
            pass
    last = None
    for _ in range(4):
        try:
            return duckdb.connect(str(p))
        except duckdb.IOException as e:
            last = e
            try:
                if wp.exists():
                    bak = Path(str(p) + ".wal.stale")
                    if bak.exists():
                        bak.unlink()
                    wp.replace(bak)
            except OSError:
                _t.sleep(0.2)
            _t.sleep(0.1)
    raise last if last is not None else RuntimeError(f"无法打开 DuckDB：{p}")


def _close_duckdb(con, path=None):
    """关闭连接：尽量 CHECKPOINT 并清理遗留 .wal（已 checkpoint 的 WAL 仅残留文件头，删除不影响已提交数据）。"""
    import time as _t

    if con is None:
        return
    try:
        con.execute("CHECKPOINT")
    except Exception:
        pass
    try:
        con.close()
    except Exception:
        pass
    if path is not None:
        wp = Path(str(Path(path)) + ".wal")
        for _ in range(3):
            try:
                if wp.exists():
                    wp.unlink()
                break
            except OSError:
                _t.sleep(0.1)


_CONN_CACHE: dict = {}


def _queue_path(cfg: dict) -> Path:
    p = Path(cfg.get("_root", ".")) / "data" / "research"
    p.mkdir(parents=True, exist_ok=True)
    return p / "research.duckdb"


class ResearchQueue:
    def __init__(self, cfg: dict):
        self.path = _queue_path(cfg)
        key = str(self.path.resolve())
        con = _CONN_CACHE.get(key)
        if con is None:
            con = _open_duckdb(self.path)
            _CONN_CACHE[key] = con
        self.con = con
        self.con.execute(f'''CREATE TABLE IF NOT EXISTS research_queue (
            candidate_id VARCHAR PRIMARY KEY, created_at VARCHAR, week VARCHAR, hypothesis VARCHAR,
            factors VARCHAR, applicable_regime VARCHAR, invalidation_rule VARCHAR, metric_target VARCHAR,
            status VARCHAR, ins_ic DOUBLE, oos_ic DOUBLE, oos_icir DOUBLE, monotonic DOUBLE,
            turnover DOUBLE, excess_annual DOUBLE, max_drawdown DOUBLE, corr_online DOUBLE,
            score DOUBLE, verdict VARCHAR, reason VARCHAR, reviewed_at VARCHAR, promoted_at VARCHAR,
            signal_mode VARCHAR, filter_params VARCHAR)''')

        # 兼容旧库：补 signal_mode / filter_params 列
        try:
            existing = {r[1] for r in self.con.execute("PRAGMA table_info('research_queue')").fetchall()}
            for col in ("signal_mode", "filter_params"):
                if col not in existing:
                    self.con.execute(f"ALTER TABLE research_queue ADD COLUMN {col} VARCHAR")
        except Exception:  # noqa: BLE001
            pass

    def close(self) -> None:
        # 连接由进程内缓存持有，这里不真正关闭（见模块注释）；保留接口兼容。
        return None

    @staticmethod
    def _reset_cache() -> None:
        for key, con in list(_CONN_CACHE.items()):
            _close_duckdb(con, key.split("::")[0] if "::" in key else key)
        _CONN_CACHE.clear()

    def pre_register(self, cand: dict) -> dict:
        """预注册：必需字段缺失直接拒绝（不允许绕过预注册做回测）。"""
        missing = [k for k in REQUIRED_PREREG if not cand.get(k)]
        if missing:
            raise ValueError(f"预注册缺失字段（拒绝登记/回测）：{', '.join(missing)}")
        cid = str(cand["candidate_id"])
        if self.get(cid) is not None:
            raise ValueError(f"候选 {cid} 已预注册")
        rec = {c: None for c in QUEUE_COLS}
        rec.update({"candidate_id": cid, "created_at": cand.get("created_at") or datetime.now().isoformat(timespec="seconds"),
                    "week": str(cand.get("week", "")), "status": "pre_registered"})
        for k in ("hypothesis", "factors", "applicable_regime", "invalidation_rule", "metric_target"):
            v = cand.get(k)
            rec[k] = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
        rec["signal_mode"] = str(cand.get("signal_mode") or "rebalance")
        fp = cand.get("filter_params")
        rec["filter_params"] = json.dumps(fp, ensure_ascii=False, sort_keys=True) if isinstance(fp, (dict, list)) else (fp or None)
        self.con.execute(f"INSERT INTO research_queue ({','.join(QUEUE_COLS)}) VALUES ({','.join(['?'] * len(QUEUE_COLS))})",
                         [rec[c] for c in QUEUE_COLS])
        return self.get(cid)

    def get(self, cid: str) -> dict | None:
        df = self.con.execute("SELECT * FROM research_queue WHERE candidate_id = ?", [str(cid)]).df()
        return df.iloc[0].to_dict() if len(df) else None

    def update(self, cid: str, **fields) -> dict:
        if self.get(cid) is None:
            raise KeyError(f"候选 {cid} 未预注册，拒绝更新/回测")
        sets, vals = [], []
        for k, v in fields.items():
            if k not in QUEUE_COLS or k == "candidate_id":
                raise ValueError(f"不可更新字段：{k}")
            if k == "filter_params" and isinstance(v, (dict, list)):
                v = json.dumps(v, ensure_ascii=False, sort_keys=True)
            sets.append(f"{k} = ?")
            vals.append(v)
        self.con.execute(f"UPDATE research_queue SET {', '.join(sets)} WHERE candidate_id = ?", vals + [str(cid)])
        return self.get(cid)

    def list(self, status: str | None = None) -> pd.DataFrame:
        df = self.con.execute("SELECT * FROM research_queue ORDER BY created_at, candidate_id").df()
        if status:
            df = df[df["status"] == status]
        if len(df) == 0:
            return pd.DataFrame(columns=QUEUE_COLS)
        return df[QUEUE_COLS].reset_index(drop=True)

    def count_week(self, week: str) -> int:
        return int(self.con.execute("SELECT COUNT(*) FROM research_queue WHERE week = ?", [str(week)]).fetchone()[0])

    def count_promotions_month(self, ym: str) -> int:
        df = self.con.execute("SELECT promoted_at FROM research_queue WHERE promoted_at IS NOT NULL").df()
        return int(sum(1 for v in df["promoted_at"] if str(v)[:7] == ym))


# 候选生成（受限随机组合）
# ---------------------------------------------------------------------------
def week_tag(now=None) -> str:
    ts = pd.Timestamp(now) if now is not None else pd.Timestamp.today()
    iso = ts.isocalendar()
    return f"{int(iso[0])}W{int(iso[1]):02d}"


def today_ym(now=None) -> str:
    ts = pd.Timestamp(now) if now is not None else pd.Timestamp.today()
    return ts.strftime("%Y-%m")


def _threshold_filter_params(rng) -> dict:
    """生成一组可 JSON 序列化的滤波+阈值触发参数。"""
    enter = round(float(rng.uniform(0.35, 0.85)), 2)
    exit_ = round(float(rng.uniform(-0.2, min(0.25, enter - 0.1))), 2)
    return {
        "enter": enter,
        "exit": exit_,
        "persistence_days": int(rng.choice([1, 1, 2])),
        "cooldown_days": int(rng.choice([0, 1, 2, 3])),
        "max_new_per_day": int(rng.integers(2, 6)),
    }


def generate_candidates(n: int = 5, seed: int | None = None, week: str | None = None,
                        pool: list[str] | None = None, start_index: int = 0,
                        enable_threshold: bool | None = None,
                        threshold_prob: float | None = None,
                        cfg: dict | None = None,
                        enable_threshold_candidates: bool | None = None) -> list[dict]:
    """因子库因子随机线性组合候选（受限随机搜索，非无限枚举）。返回候选 dict 列表（未登记）。

    可通过 cfg research.enable_threshold_candidates / research.threshold_prob，或参数
    enable_threshold / threshold_prob 开启一部分「滤波 + 阈值触发」候选（signal_mode=threshold_event）。
    默认关闭阈值候选，保持旧行为为主。
    """
    wk = week or week_tag()
    rng = np.random.default_rng(int(seed) if seed is not None else (abs(hash(wk)) % (2**31)))
    pool = list(pool or FACTOR_POOL)
    research_cfg = (cfg or {}).get("research", {}) or {}
    flag = enable_threshold if enable_threshold is not None else enable_threshold_candidates
    if flag is None:
        if "enable_threshold_candidates" in research_cfg:
            flag = bool(research_cfg.get("enable_threshold_candidates"))
        elif threshold_prob is not None:
            flag = float(threshold_prob) > 0
        elif "threshold_prob" in research_cfg:
            flag = float(research_cfg.get("threshold_prob") or 0) > 0
        else:
            flag = False
    if threshold_prob is not None:
        prob = float(threshold_prob)
    else:
        prob = float(research_cfg.get("threshold_prob", 0.25))
    if not flag:
        prob = 0.0
    prob = float(max(0.0, min(1.0, prob)))
    out = []
    n = int(max(0, n))
    for i in range(n):
        k = int(rng.integers(2, 4))
        names = [str(x) for x in rng.choice(pool, size=k, replace=False)]
        wts = [float(round(float(s) * float(u), 2)) for s, u in zip(rng.choice([-1.0, 1.0], size=k), rng.uniform(0.5, 1.0, size=k))]
        expr = " + ".join(f"{w:+.2f}*{nm}" for w, nm in zip(wts, names))
        cid = f"cand_{wk}_{start_index + i + 1:02d}"
        is_th = prob > 0 and float(rng.random()) < prob
        cand = {
            "candidate_id": cid, "week": wk,
            "factors": {"names": names, "weights": wts, "expr": expr},
            "hypothesis": f"因子组合 {expr} 在样本外具有正 RankIC 与成本后超额",
            "applicable_regime": "all",
            "invalidation_rule": "滚动60日超额<0 或 IC 连续2期为负 或 回撤超限",
            "metric_target": "oos_ic>=0.01 且 样本外年化超额>=2% 且 最大回撤<=25%",
            "signal_mode": "rebalance",
            "filter_params": {},
        }
        if is_th:
            fp = _threshold_filter_params(rng)
            cand["signal_mode"] = "threshold_event"
            cand["filter_params"] = fp
            cand["hypothesis"] = (
                f"因子组合 {expr} 经滤波+阈值触发（enter={fp['enter']} exit={fp['exit']} "
                f"persistence_days={fp['persistence_days']} cooldown_days={fp['cooldown_days']} "
                f"max_new_per_day={fp['max_new_per_day']}）：仅在分数上穿 enter 时触发 swing 买入、"
                f"下穿 exit 时退出，以更高触发频率捕捉短周期价差并控制换手"
            )
            cand["invalidation_rule"] = (
                f"阈值触发后滚动60日超额<0 或 IC 连续2期为负 或 回撤超限（enter={fp['enter']}, exit={fp['exit']}）"
            )
        out.append(cand)
    return out


# ---------------------------------------------------------------------------
# 初筛：样本外 IC / ICIR / 分组单调性 / 换手
# ---------------------------------------------------------------------------
def _zscore_wide(w: pd.DataFrame) -> pd.DataFrame:
    mu = w.mean(axis=1)
    sd = w.std(axis=1, ddof=0)
    z = w.sub(mu, axis=0).div(sd.replace(0, np.nan), axis=0)
    return z.clip(-3, 3)


def candidate_score_wide(factors: dict | str, daily: pd.DataFrame, cache: dict | None = None) -> pd.DataFrame:
    """把候选的因子线性组合计算为宽表打分（date × code），全部为因果滚动因子。"""
    from liang.factors import library as LIB
    if isinstance(factors, str):
        import json
        factors = json.loads(factors)
    names = list(factors["names"])
    wts = list(factors["weights"])
    key = tuple(names)
    if cache is not None and key in cache:
        fw = cache[key]
    else:
        frame = LIB.compute_frame(daily, names=names, orient=True)
        fw = {}
        for nm in names:
            pw = frame.pivot_table(index="date", columns="code", values=nm, aggfunc="last").sort_index()
            pw.index = pd.DatetimeIndex(pd.to_datetime(pw.index)).normalize()
            fw[nm] = pw
        if cache is not None:
            cache[key] = fw
    score = None
    for nm, w in zip(names, wts):
        z = _zscore_wide(fw[nm])
        z = z * float(w)
        score = z if score is None else score.add(z, fill_value=0.0)
    return score.dropna(how="all")


def forward_excess_wide(daily: pd.DataFrame, horizon: int = 5, benchmark: pd.Series | None = None) -> pd.DataFrame:
    df = daily.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["code"] = df["code"].astype(str).str.zfill(6)
    cw = df.pivot_table(index="date", columns="code", values="close", aggfunc="last").sort_index()
    fwd = cw.shift(-horizon) / cw - 1.0
    if benchmark is not None and len(benchmark):
        bs = pd.Series(benchmark, dtype=float)
        bs.index = pd.DatetimeIndex(pd.to_datetime(bs.index)).normalize()
        bf = (bs.shift(-horizon) / bs - 1.0).reindex(fwd.index)
        fwd = fwd.sub(bf, axis=0)
    return fwd


def screen_score(score_wide: pd.DataFrame, daily: pd.DataFrame, benchmark: pd.Series | None = None,
                 horizon: int = 5, rebalance: int = 5, oos_frac: float = 0.4, n_groups: int = 5,
                 top_k: int = 10) -> dict:
    """样本外初筛指标：ins_ic、oos_ic、oos_icir、monotonic（分组收益单调性）、turnover（TopK 换手代理）。"""
    fwd = forward_excess_wide(daily, horizon=horizon, benchmark=benchmark)
    dates = [d for d in score_wide.index if d in fwd.index and fwd.loc[d].notna().sum() >= 6]
    dates = dates[::max(1, int(rebalance))]
    ics, groups, top_sets = [], [], []
    for d in dates:
        s = score_wide.loc[d].dropna()
        y = fwd.loc[d].dropna()
        common = s.index.intersection(y.index)
        if len(common) < 8:
            continue
        s2, y2 = s.loc[common], y.loc[common]
        ics.append(float(s2.corr(y2, method="spearman")))
        try:
            q = pd.qcut(s2.rank(method="first"), min(n_groups, len(common)), labels=False)
            groups.append(y2.groupby(q).mean().sort_index().values)
        except Exception:  # noqa: BLE001
            pass
        k = min(int(top_k), len(common))
        top_sets.append(set(s2.nlargest(k).index))
    ic_s = pd.Series(ics, dtype=float).dropna()
    n = len(ic_s)
    if n < 6:
        return {"ins_ic": float("nan"), "oos_ic": float("nan"), "oos_icir": float("nan"), "monotonic": float("nan"),
                "turnover": float("nan"), "n_periods": n}
    split = max(1, int(round(n * (1.0 - float(oos_frac)))))
    ins = ic_s.iloc[:split]
    oos = ic_s.iloc[split:]
    oos_ic = float(oos.mean())
    sd = float(oos.std(ddof=1)) if len(oos) > 1 else float("nan")
    oos_icir = oos_ic / sd if sd and np.isfinite(sd) and sd > 1e-12 else 0.0
    mono = float("nan")
    if groups:
        G = np.vstack([g for g in groups if len(g) == len(groups[0])])
        gm = G.mean(axis=0)
        mono = float(pd.Series(np.arange(len(gm))).corr(pd.Series(gm), method="spearman"))
        if not np.isfinite(mono):
            mono = float("nan")
    to = float("nan")
    if len(top_sets) >= 2:
        tos = []
        for a, b in zip(top_sets[:-1], top_sets[1:]):
            if len(a) and len(b):
                tos.append(1.0 - len(a & b) / max(1, len(a)))
        to = float(np.mean(tos)) if tos else float("nan")
    return {"ins_ic": float(ins.mean()), "oos_ic": oos_ic, "oos_icir": float(oos_icir), "monotonic": mono,
            "turnover": to, "n_periods": int(n)}


# ---------------------------------------------------------------------------
# 评审
# ---------------------------------------------------------------------------
def review_metrics(m: dict, thresholds: dict | None = None) -> tuple[bool, float, str]:
    """按规则评审：样本外超额、OOS IC/ICIR、回撤、相关性。返回 (是否通过, 综合分, 原因)。"""
    th = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    reasons: list[str] = []
    oos_ic = _f(m.get("oos_ic"))
    oos_icir = _f(m.get("oos_icir"))
    excess = _f(m.get("excess_annual"))
    mdd = _f(m.get("max_drawdown"))
    corr = m.get("corr_online")
    corr_v = _f(corr) if corr is not None else None
    if oos_ic is None or oos_ic < th["min_oos_ic"]:
        reasons.append(f"OOS IC {oos_ic if oos_ic is not None else float('nan'):.4f} < {th['min_oos_ic']}")
    if oos_icir is None or oos_icir < th["min_icir"]:
        reasons.append(f"ICIR {oos_icir if oos_icir is not None else float('nan'):.3f} < {th['min_icir']}")
    if excess is None or excess < th["min_excess"]:
        reasons.append(f"样本外年化超额 {excess if excess is not None else float('nan'):.2%} < {th['min_excess']:.0%}")
    if mdd is None or mdd > th["max_drawdown"]:
        reasons.append(f"最大回撤 {mdd if mdd is not None else float('nan'):.2%} > {th['max_drawdown']:.0%}")
    if corr_v is not None and corr_v >= th["max_corr"]:
        reasons.append(f"与在线策略相关性 {corr_v:.2f} ≥ {th['max_corr']}")
    ex_c = float(np.clip((excess or 0.0) / 0.10, -1, 1))
    ic_c = float(np.clip((oos_ic or 0.0) / 0.05, -1, 1))
    dd_c = 1.0 - float(np.clip((mdd if mdd is not None else 1.0) / 0.25, 0, 1))
    ir_c = float(np.clip((oos_icir or 0.0) / 1.0, -1, 1))
    score = float(0.35 * ex_c + 0.25 * ic_c + 0.20 * dd_c + 0.20 * ir_c)
    if reasons:
        return False, score, "；".join(reasons)
    return True, score, "通过"


def _f(v):
    if v is None:
        return None
    try:
        f = float(v)
    except Exception:  # noqa: BLE001
        return None
    return f if np.isfinite(f) else None


# ---------------------------------------------------------------------------
# 实验日志
# ---------------------------------------------------------------------------
def append_experiment_log(cfg: dict, rows: list[dict]) -> Path | None:
    if not rows:
        return None
    p = research_params(cfg)["experiment_log"]
    lp = Path(p)
    if not lp.is_absolute():
        lp = Path(cfg.get("_root", ".")) / lp
    lp.parent.mkdir(parents=True, exist_ok=True)
    header = ("# 实验记录\n\n| 日期 | 候选 | 假设 | 参数 | 样本内IC | 样本外IC | 样本外超额 | 最大回撤 | 结论 | 晋级 |\n"
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n")
    if not lp.exists() or lp.stat().st_size == 0:
        lp.write_text(header, encoding="utf-8")
    lines = []
    for r in rows:
        def _pct(v):
            v = _f(v)
            return f"{v:.2%}" if v is not None else "—"
        def _num(v, n=4):
            v = _f(v)
            return f"{v:.{n}f}" if v is not None else "—"
        params_txt = str(r.get("factors", ""))
        sm = r.get("signal_mode")
        fp = r.get("filter_params")
        if sm:
            params_txt += f" | signal_mode={sm}"
        if fp:
            if isinstance(fp, str):
                fp_txt = fp
            else:
                try:
                    fp_txt = json.dumps(fp, ensure_ascii=False, sort_keys=True)
                except Exception:  # noqa: BLE001
                    fp_txt = str(fp)
            params_txt += f" filter_params={fp_txt}"
        lines.append(f"| {r.get('date', datetime.now().strftime('%Y-%m-%d'))} | {r.get('candidate_id', '')} | "
                     f"{str(r.get('hypothesis', '')).replace('|', '/')} | {params_txt[:240].replace('|', '/')} | "
                     f"{_num(r.get('ins_ic'))} | {_num(r.get('oos_ic'))} | {_pct(r.get('excess_annual'))} | "
                     f"{_pct(r.get('max_drawdown'))} | {r.get('verdict', '')} | {r.get('promoted', '')} |")
    with lp.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return lp


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def _daily_for_research(cfg: dict, daily: pd.DataFrame | None = None, offline: bool = False) -> pd.DataFrame:
    if daily is not None:
        d = daily.copy()
    else:
        from liang.data import store
        d = store.read_daily(cfg)
        if len(d) == 0:
            from liang.data import sources
            d = sources.make_synthetic_daily(n_stocks=40, n_days=420, seed=42)
            store.write_daily(d, cfg)
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d["code"] = d["code"].astype(str).str.zfill(6)
    return d


def _online_corr(cfg: dict, score_wide: pd.DataFrame, daily: pd.DataFrame,
                 registry: RG.StrategyRegistry | None = None) -> float | None:
    """与在线策略的相关性（代理：与 S1 三因子复合打分的日截面秩相关均值）；无在线策略时返回 None。"""
    reg = registry if registry is not None else RG.StrategyRegistry(cfg)
    online = reg.list(status="online")
    if len(online) == 0:
        return None
    ref = B.make_score_fn(daily, list(B.S1_FACTORS))
    corrs = []
    for ts in list(score_wide.index)[::10]:
        a = score_wide.loc[ts].dropna()
        b = ref(ts)
        if b is None or len(b) == 0:
            continue
        b = pd.Series(b, dtype=float).dropna()
        b.index = b.index.astype(str).str.zfill(6)
        common = a.index.intersection(b.index)
        if len(common) >= 8:
            c = float(a.loc[common].corr(b.loc[common], method="spearman"))
            if np.isfinite(c):
                corrs.append(c)
    return float(np.mean(corrs)) if corrs else None


def run_weekly(cfg: dict, daily: pd.DataFrame | None = None, offline: bool = False, n_candidates: int | None = None,
               seed: int | None = None, dry_run: bool = False, now=None, time_limit_min: float | None = None,
               thresholds: dict | None = None, queue: ResearchQueue | None = None,
               registry: RG.StrategyRegistry | None = None) -> dict:
    """每周挖掘：预算检查 → 生成候选 → 预注册 → 初筛 → 回测 → 评审 → 写实验记录。"""
    t0 = _time.time()
    p = research_params(cfg)
    limit_min = float(p["daily_time_limit_min"] if time_limit_min is None else time_limit_min)
    wk = week_tag(now)
    own_q = queue is None
    q = queue if queue is not None else ResearchQueue(cfg)
    try:
        return _run_weekly_inner(cfg, daily, offline, dry_run, thresholds, q, registry, t0, p, limit_min, wk,
                                 n_candidates, seed)
    finally:
        if own_q:
            q.close()


def _run_weekly_inner(cfg, daily, offline, dry_run, thresholds, q, registry, t0, p, limit_min, wk, n_candidates, seed):
    week_used = q.count_week(wk)
    quota = max(0, int(p["max_new_candidates_per_week"]) - week_used)
    want = int(n_candidates if n_candidates is not None else p["max_new_candidates_per_week"])
    n_gen = min(want, quota)
    result = {"week": wk, "requested": want, "quota_left": quota, "n_candidates": 0, "results": pd.DataFrame(),
              "stopped_reason": None, "log_path": None}
    if n_gen <= 0:
        result["stopped_reason"] = f"每周新候选上限 {p['max_new_candidates_per_week']} 已达（本周已登记 {week_used}）"
        return result
    cands = generate_candidates(n_gen, seed=seed, week=wk,
                                start_index=week_used, cfg=cfg)
    if dry_run:
        result["n_candidates"] = len(cands)
        result["results"] = pd.DataFrame([{"candidate_id": c["candidate_id"], "expr": c["factors"]["expr"],
                                           "signal_mode": c.get("signal_mode", "rebalance"),
                                           "filter_params": c.get("filter_params") or {},
                                           "verdict": "dry-run", "status": "planned"} for c in cands])
        return result
    d = _daily_for_research(cfg, daily, offline)
    bench = B.get_benchmark(cfg, d)
    started = 0
    rows = []
    cache: dict = {}
    for c in cands:
        if _time.time() - t0 > limit_min * 60.0:
            result["stopped_reason"] = f"到达每日研究时长上限 {limit_min} 分钟（已处理 {started} 个候选）"
            break
        cid = c["candidate_id"]
        q.pre_register(c)  # 预注册缺失会抛 ValueError
        started += 1
        sw = candidate_score_wide(c["factors"], d, cache=cache)
        sc = screen_score(sw, d, benchmark=bench)
        m = {"ins_ic": sc["ins_ic"], "oos_ic": sc["oos_ic"], "oos_icir": sc["oos_icir"], "monotonic": sc["monotonic"],
             "turnover": sc["turnover"], "excess_annual": None, "max_drawdown": None, "corr_online": None}
        verdict, score, reason = "rejected", None, ""
        # 先按初筛门槛（IC/ICIR）判断，通过才做成本后回测
        th = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
        oos_ok = (_f(m["oos_ic"]) is not None and _f(m["oos_ic"]) >= th["min_oos_ic"]
                  and (_f(m["oos_icir"]) or 0.0) >= th["min_icir"])
        if not oos_ok:
            reason = f"初筛未通过：OOS IC {m['oos_ic']:.4f} / ICIR {m['oos_icir']:.3f}（阈值 IC≥{th['min_oos_ic']}）"
        else:
            # 回测区间：与初筛一致的样本外区间
            score_fn = _score_fn_from_wide(sw)
            n_dates = sw.index.nunique()
            oos_start = sw.index[int(n_dates * 0.6)] if n_dates > 10 else sw.index[0]
            try:
                run_cfg = _backtest_cfg_for_candidate(cfg, c)
                res, _ = B.run_backtest(run_cfg, d, score_fn, strategy_id=cid,
                                        start=pd.Timestamp(oos_start).strftime("%Y-%m-%d"),
                                        end=pd.Timestamp(sw.index[-1]).strftime("%Y-%m-%d"),
                                        benchmark=bench, report=False)
                sm = res.summary()
                m["excess_annual"] = sm.get("excess_annual")
                m["max_drawdown"] = sm.get("max_drawdown")
                m["turnover"] = sm.get("turnover", m["turnover"])
            except Exception as e:  # noqa: BLE001
                reason = f"回测失败：{e}"
            m["corr_online"] = _online_corr(cfg, sw, d, registry)
            if not reason:
                passed, score, why = review_metrics(m, thresholds)
                verdict = "backtest_pass" if passed else "rejected"
                reason = why
        status = "backtest_pass" if verdict == "backtest_pass" else "rejected"
        rec = q.update(cid, status=status, ins_ic=m["ins_ic"], oos_ic=m["oos_ic"], oos_icir=m["oos_icir"],
                       monotonic=m["monotonic"], turnover=m["turnover"], excess_annual=m["excess_annual"],
                       max_drawdown=m["max_drawdown"], corr_online=m["corr_online"], score=score,
                       verdict=verdict, reason=reason, reviewed_at=datetime.now().isoformat(timespec="seconds"))
        rows.append({"candidate_id": cid, "expr": c["factors"]["expr"], "hypothesis": c["hypothesis"],
                     "factors": c["factors"]["expr"], "signal_mode": c.get("signal_mode", "rebalance"),
                     "filter_params": c.get("filter_params") or {},
                     "ins_ic": m["ins_ic"], "oos_ic": m["oos_ic"],
                     "oos_icir": m["oos_icir"], "monotonic": m["monotonic"], "turnover": m["turnover"],
                     "excess_annual": m["excess_annual"], "max_drawdown": m["max_drawdown"],
                     "corr_online": m["corr_online"], "score": score, "verdict": verdict, "reason": reason,
                     "status": rec["status"], "promoted": ""})
    logp = append_experiment_log(cfg, rows)
    result["n_candidates"] = len(rows)
    result["results"] = pd.DataFrame(rows)
    result["log_path"] = str(logp) if logp else None
    return result


def _backtest_cfg_for_candidate(cfg: dict, cand: dict) -> dict:
    """为 threshold_event 候选注入 signal_engine 配置（其余候选保持原 cfg）。"""
    if str(cand.get("signal_mode", "rebalance")) != "threshold_event":
        return cfg
    fp = dict(cand.get("filter_params") or {})
    filter_cfg = {}
    for k in ("enter", "exit", "cooldown_days"):
        if k in fp:
            filter_cfg[k] = fp[k]
    p_days = fp.get("persistence_days", fp.get("persistence", 1))
    filter_cfg["persistence_days"] = int(p_days or 1)
    run_cfg = dict(cfg)
    se = {"mode": "threshold_event", "filter": filter_cfg,
          "max_new_per_day": int(fp.get("max_new_per_day", 0) or 0)}
    if "min_score" in fp:
        se["threshold"] = {"min_score": fp["min_score"]}
    run_cfg["signal_engine"] = se
    return run_cfg


def _score_fn_from_wide(sw: pd.DataFrame):
    def fn(d):
        ts = pd.Timestamp(d).normalize()
        if ts in sw.index:
            s = sw.loc[ts].dropna()
            s.index = s.index.astype(str).str.zfill(6)
            return s
        return pd.Series(dtype=float)
    return fn


def run_monthly(cfg: dict, daily: pd.DataFrame | None = None, offline: bool = False, now=None, dry_run: bool = False,
                queue: ResearchQueue | None = None, registry: RG.StrategyRegistry | None = None) -> dict:
    """每月评审晋级：把 status=backtest_pass 的候选按月度晋级上限晋升为 paper（登记注册表并留痕）。"""
    p = research_params(cfg)
    ts = pd.Timestamp(now) if now is not None else pd.Timestamp.now()
    ym = ts.strftime("%Y-%m")
    promoted_at = ts.isoformat(timespec="seconds")
    q = queue if queue is not None else ResearchQueue(cfg)
    reg = registry if registry is not None else RG.StrategyRegistry(cfg)
    used = q.count_promotions_month(ym)
    quota = max(0, int(p["max_promotions_per_month"]) - used)
    cand = q.list(status="backtest_pass")
    rows = []
    promoted = 0
    for _, r in cand.iterrows():
        cid = str(r["candidate_id"])
        if reg.get(cid) is None and promoted >= quota:
            rows.append({"candidate_id": cid, "promoted": "否", "reason": f"月度晋级上限 {p['max_promotions_per_month']} 已达，留待下月"})
            continue
        if dry_run:
            rows.append({"candidate_id": cid, "promoted": "dry-run", "reason": "可晋级 paper"})
            continue
        try:
            if reg.get(cid) is None:
                reg.register(cid, name=f"研究候选 {cid}", kind="时效型", holding_type="swing",
                             hypothesis=str(r.get("hypothesis", "")), applicable_regime=str(r.get("applicable_regime", "all")),
                             invalidation_rule=str(r.get("invalidation_rule", "")))
                LC.transition(reg, cid, "backtest_pass", reason="研究评审通过（样本外+成本后+相关性）", cfg=cfg, actor="research")
                LC.transition(reg, cid, "paper", reason="进入虚拟观察（paper，≥20 交易日）", cfg=cfg, actor="research")
            q.update(cid, status="paper", promoted_at=promoted_at)
            promoted += 1
            rows.append({"candidate_id": cid, "promoted": "是", "reason": "晋级 paper 虚拟观察"})
        except Exception as e:  # noqa: BLE001
            rows.append({"candidate_id": cid, "promoted": "否", "reason": f"晋级失败：{e}"})
    append_experiment_log(cfg, [{"candidate_id": x["candidate_id"], "hypothesis": "月度评审晋级", "factors": "—",
                                 "verdict": "promoted" if x["promoted"] == "是" else "stay",
                                 "promoted": x["promoted"], "reason": x["reason"]} for x in rows]) if rows else None
    if queue is None:
        q.close()
    if registry is None:
        reg.close()
    return {"month": ym, "quota_before": quota, "promoted": promoted, "rows": pd.DataFrame(rows),
            "pending": int(len(cand))}


# ---------------------------------------------------------------------------
# CLI: liang research run --weekly|--monthly [--dry-run]
# ---------------------------------------------------------------------------
def cmd_research(args) -> int:
    cfg = args.cfg
    offline = bool(getattr(args, "offline", False))
    dry = bool(getattr(args, "dry_run", False))
    weekly = bool(getattr(args, "weekly", False))
    monthly = bool(getattr(args, "monthly", False))
    if not (weekly or monthly):
        weekly = True
    if weekly:
        out = run_weekly(cfg, offline=offline, dry_run=dry)
        print(f"[research] 周度挖掘（{out['week']}）：配额剩余 {out['quota_left']}，生成候选 {out['n_candidates']} 个"
              + (f"，提前停止：{out['stopped_reason']}" if out["stopped_reason"] else ""))
        df = out["results"]
        if len(df):
            for _, r in df.iterrows():
                print(f"  - {r['candidate_id']}: {str(r.get('expr', ''))[:60]} → {r['verdict']} {r.get('reason', '')}")
        if out.get("log_path"):
            print(f"  实验记录已追加：{out['log_path']}")
    if monthly:
        out = run_monthly(cfg, offline=offline, dry_run=dry)
        print(f"[research] 月度评审（{out['month']}）：待评审 {out['pending']}，本月晋级 {out['promoted']}（配额 {out['quota_before']}）")
        df = out["rows"]
        if len(df):
            for _, r in df.iterrows():
                print(f"  - {r['candidate_id']}: {r['promoted']}（{r['reason']}）")
    return 0


if __name__ == "__main__":  # pragma: no cover
    print("请通过 `liang research run --weekly|--monthly` 调用")