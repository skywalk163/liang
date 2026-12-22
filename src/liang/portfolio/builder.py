"""组合构建：在信号分数之上加组合约束（TopK、单票、补充池、短线、行业中性、换手）。

输入统一为某一天的信号表 ``signals``（DataFrame），至少包含 ``code``、``score``，
可选列：``holding_type``（core/swing/short）、``is_ext``（是否补充池）、``industry``、``mktcap``。
输出为 ``DataFrame[code, weight, holding_type, score, pool, industry]``，权重合计 ≤ 1，其余为现金。
"""
from __future__ import annotations

import math
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

EPS = 1e-9

DEFAULT_CONSTRAINTS: dict = {
    "top_k": 50,             # 核心+swing 主池持股数上限
    "top_k_core": 40,
    "max_weight": 0.05,      # 单票上限（主池/核心）
    "ext_max_weight": 0.03,  # 补充池单票上限
    "ext_max_total": 0.20,   # 补充池合计上限
    "short_max_total": 0.10, # 短线子策略合计上限（独立核算）
    "short_max_weight": 0.05,
    "max_turnover": 0.40,    # 单期单边换手上限 0.5*Σ|Δw|
    "industry_dev": 0.05,    # 行业暴露相对基准偏离上限（0/None 关闭）
    "buffer_enter": 0.8,
    "buffer_exit": 1.5,
}


def constraints_from_cfg(cfg: dict | None) -> dict:
    """从 liang 配置里抽取组合约束参数（缺省用 DEFAULT_CONSTRAINTS 补齐）。"""
    c = dict(DEFAULT_CONSTRAINTS)
    if not cfg:
        return c
    b = cfg.get("backtest", {}) or {}
    uni = (cfg.get("universe", {}) or {}).get("ext", {}) or {}
    c["top_k"] = int(b.get("top_k", c["top_k"]))
    c["top_k_core"] = int(b.get("top_k_core", c["top_k_core"]))
    c["max_weight"] = float(b.get("max_weight", c["max_weight"]))
    c["buffer_enter"] = float(b.get("buffer_enter", c["buffer_enter"]))
    c["buffer_exit"] = float(b.get("buffer_exit", c["buffer_exit"]))
    c["ext_max_weight"] = float(uni.get("max_weight", c["ext_max_weight"]))
    c["ext_max_total"] = float(uni.get("max_total_weight", c["ext_max_total"]))
    sh = b.get("short", {}) or {}
    c["short_max_total"] = float(sh.get("max_total_weight", c["short_max_total"]))
    c["short_max_weight"] = min(float(sh.get("max_total_weight", c["short_max_weight"])), float(b.get("max_weight", 0.05)))
    return c


# ---------------------------------------------------------------------------
# 选股与权重工具
# ---------------------------------------------------------------------------
def select_topk(scores: Mapping[str, float] | pd.Series, top_k: int,
                prev_holdings: Iterable[str] | None = None,
                buffer_enter: float = 0.8, buffer_exit: float = 1.5) -> list[str]:
    """按分数取 TopK，带缓冲区：新进只看前 round(top_k*buffer_enter)，老仓可保留到 round(top_k*buffer_exit)。"""
    s = pd.Series(scores, dtype=float).dropna()
    s = s.sort_index()
    ranked = sorted(s.index.astype(str), key=lambda c: (-float(s[c]), c))
    top_k = int(max(0, top_k))
    if top_k == 0 or not ranked:
        return []
    held = set(str(c) for c in (prev_holdings or []))
    enter_k = max(1, int(round(top_k * buffer_enter)))
    exit_k = max(enter_k, int(round(top_k * buffer_exit)))
    rank_pos = {c: i for i, c in enumerate(ranked)}
    out: list[str] = []
    for c in ranked[:enter_k]:
        out.append(c)
    for c in ranked[enter_k:exit_k]:
        if c in held and len(out) < top_k:
            out.append(c)
    if len(out) < top_k:
        for c in ranked[enter_k:]:
            if c not in out:
                out.append(c)
            if len(out) >= top_k:
                break
    return out[:top_k]


def _waterfill_caps(weights: dict[str, float], caps: Mapping[str, float]) -> dict[str, float]:
    """把权重压到单票上限以内，溢出部分按比例分配给未触顶的标的（未触顶不足时留现金）。"""
    w = {c: max(0.0, float(v)) for c, v in weights.items()}
    for _ in range(60):
        over = [c for c in w if w[c] > caps.get(c, 1.0) + 1e-12]
        if not over:
            break
        freed = 0.0
        for c in over:
            freed += w[c] - caps[c]
            w[c] = caps[c]
        free = [c for c in w if w[c] < caps.get(c, 1.0) - 1e-12]
        if not free or freed <= EPS:
            break
        base = sum(w[c] for c in free)
        if base <= EPS:
            for c in free:
                w[c] += freed / len(free)
        else:
            for c in free:
                w[c] += freed * w[c] / base
    return w


def turnover_of(new_weights: Mapping[str, float], old_weights: Mapping[str, float] | None) -> float:
    """单边换手：0.5 * Σ|w_new - w_old|。"""
    old = old_weights or {}
    keys = set(new_weights) | set(old)
    return 0.5 * sum(abs(float(new_weights.get(k, 0.0)) - float(old.get(k, 0.0))) for k in keys)


def limit_turnover(new_weights: Mapping[str, float], old_weights: Mapping[str, float] | None,
                   max_turnover: float = 0.40,
                   scores: Mapping[str, float] | None = None) -> dict[str, float]:
    """换手约束：单期单边换手 0.5*(D+U) ≤ max_turnover。

    D 为卖出总额、U 为买入总额。超出时：
    1) 若卖出过多（D > max_turnover 且 D > 2*cap - U 的关系导致无买入空间），
       按分数从低到高撤销老仓的卖出（保留分数高的老仓）；
    2) 买入额度 U' = 2*cap - D'，按分数从低到高截断加仓（被截断部分留作现金）。
    """
    new = {str(k): float(v) for k, v in new_weights.items() if float(v) > EPS}
    old = {str(k): float(v) for k, v in (old_weights or {}).items() if float(v) > EPS}
    if max_turnover is None or max_turnover <= 0:
        return new
    to = turnover_of(new, old)
    if to <= max_turnover + 1e-12:
        return new
    sc = scores or {}
    out = dict(new)
    D = sum(max(old.get(c, 0.0) - out.get(c, 0.0), 0.0) for c in set(old) | set(out))
    U = sum(max(out.get(c, 0.0) - old.get(c, 0.0), 0.0) for c in set(old) | set(out))
    # 1) 卖出总额最多 cap（因为 turnover=0.5(D+U) ≥ 0.5*D）
    if D > max_turnover + 1e-12:
        sells = [c for c in old if out.get(c, 0.0) < old[c] - EPS]
        sells.sort(key=lambda c: (float(sc.get(c, -1e18)), c))  # 先撤销差票的卖出
        cut = D - max_turnover
        for c in sells:
            if cut <= EPS:
                break
            reduce_sell = min(old[c] - out.get(c, 0.0), cut)
            out[c] = out.get(c, 0.0) + reduce_sell
            D -= reduce_sell
            cut -= reduce_sell
    # 2) 买入预算
    budget_u = max(0.0, 2.0 * max_turnover - D)
    if U > budget_u + 1e-12:
        adds = [c for c in out if out[c] > old.get(c, 0.0) + EPS]
        adds.sort(key=lambda c: (float(sc.get(c, -1e18)), c))  # 分数低的先砍
        excess = U - budget_u
        for c in adds:
            if excess <= EPS:
                break
            inc = out[c] - old.get(c, 0.0)
            cutw = min(inc, excess)
            out[c] = out[c] - cutw
            excess -= cutw
    return {c: v for c, v in out.items() if v > EPS}


def industry_exposure(weights: Mapping[str, float], industry: Mapping[str, str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for c, w in weights.items():
        ind = str(industry.get(str(c), industry.get(c.zfill(6) if isinstance(c, str) else c, "UNKNOWN")))
        out[ind] = out.get(ind, 0.0) + float(w)
    return out


def _norm_bench(bench: Mapping[str, float] | None) -> dict[str, float]:
    if not bench:
        return {}
    s = sum(float(v) for v in bench.values())
    if s <= 0:
        return {}
    return {str(k): float(v) / s for k, v in bench.items()}


def industry_deviation(weights: Mapping[str, float], industry: Mapping[str, str],
                       bench_industry: Mapping[str, float] | None) -> dict[str, float]:
    """组合行业权重 - 基准行业权重（基准里没有的行业按 0 计）。"""
    bw = _norm_bench(bench_industry)
    iw = industry_exposure(weights, industry)
    keys = set(iw) | set(bw)
    return {k: iw.get(k, 0.0) - bw.get(k, 0.0) for k in keys}


def enforce_industry_neutral(weights: Mapping[str, float], industry: Mapping[str, str],
                             bench_industry: Mapping[str, float] | None,
                             max_dev: float = 0.05,
                             caps: Mapping[str, float] | None = None,
                             scores: Mapping[str, float] | None = None,
                             candidates: pd.DataFrame | None = None) -> dict[str, float]:
    """行业暴露约束：把每个行业权重拉回 [bench-dev, bench+dev]（按组合总仓位=1 口径）。

    - 超配行业：按比例缩减（不改变行业内相对权重）；
    - 腾出的权重优先补给低配行业里分数最高的标的（受单票上限 caps 约束）；
    - ``candidates``（含 code/industry 列）提供备选池：低配行业里没有/不够持仓时，
      从备选中按分数从高到低补入新标的（行业中性优先，持仓数可略超 top_k）；
    - 迭代若干轮直至没有超配或没有可承接的低配行业；无法承接的部分留现金。
    """
    w = {str(k): float(v) for k, v in weights.items() if float(v) > EPS}
    if not w or not bench_industry or not max_dev or max_dev <= 0:
        return w
    bw = _norm_bench(bench_industry)
    ind_of = {c: str(industry.get(c, industry.get(c.zfill(6), "UNKNOWN"))) for c in w}
    caps = dict(caps or {})
    sc = scores or {}
    cand_by_ind: dict[str, list[str]] = {}
    if candidates is not None and len(candidates):
        cdf = candidates.copy()
        cdf["code"] = cdf["code"].astype(str).str.zfill(6)
        if "industry" in cdf.columns:
            for code, ind in zip(cdf["code"], cdf["industry"].fillna("UNKNOWN").astype(str)):
                if code not in w:
                    cand_by_ind.setdefault(ind, []).append(code)
            for ind in cand_by_ind:
                cand_by_ind[ind].sort(key=lambda c: (-float(sc.get(c, 0.0)), c))
    for _ in range(40):
        iw = industry_exposure(w, ind_of)
        over = {i: v for i, v in iw.items() if v > bw.get(i, 0.0) + max_dev + 1e-10}
        under = {i: (bw.get(i, 0.0) - max_dev) - iw.get(i, 0.0)
                 for i in bw if (bw[i] - max_dev) - iw.get(i, 0.0) > 1e-10}
        if not over or not under:
            break
        freed = 0.0
        for i, v in over.items():
            hi = bw.get(i, 0.0) + max_dev
            f = hi / v
            for c in [c for c in w if ind_of[c] == i]:
                old = w[c]
                w[c] = old * f
                freed += old - w[c]
        # 分配 freed 到低配行业（按缺口比例），行业内按分数从高到低加仓，受 caps 约束
        total_need = sum(under.values())
        remain = freed
        for i, need in sorted(under.items(), key=lambda kv: -kv[1]):
            if remain <= EPS or freed <= EPS:
                break
            give = min(remain, need, freed * need / total_need if total_need > 0 else need)
            names = [c for c in w if ind_of[c] == i]
            # 行业内现有持仓的剩余空间
            room = {c: max(0.0, float(caps.get(c, 1.0)) - w[c]) for c in names}
            total_room = sum(room.values())
            # 不够则从备选池补新标的（每只按单票上限计空间；先补高分票）
            extra: list[str] = []
            for c in cand_by_ind.get(i, []):
                if total_room >= give - EPS:
                    break
                cap = float(caps.get(c, 1.0))
                if cap <= EPS:
                    continue
                extra.append(c)
                room[c] = cap
                total_room += cap
            if total_room <= EPS:
                continue
            give = min(give, total_room)
            for c in names + extra:
                if total_room <= EPS:
                    break
                add = give * room[c] / total_room
                w[c] = w.get(c, 0.0) + add
                ind_of[c] = i
                remain -= add
        if freed <= EPS:
            break
    return {c: v for c, v in w.items() if v > EPS}


def build_target_weights(signals: pd.DataFrame | None = None, constraints: dict | None = None,
                         old_weights: Mapping[str, float] | None = None,
                         prev_holdings: Iterable[str] | None = None,
                         bench_industry: Mapping[str, float] | None = None,
                         short_signals: pd.DataFrame | None = None,
                         allow_short: bool = True) -> pd.DataFrame:
    """在单日信号上生成满足全部组合约束的目标权重。

    Parameters
    ----------
    signals : DataFrame[code, score, (holding_type, is_ext, industry, mktcap)]
        主池（core/swing）候选，按 score 降序选 TopK。
    short_signals : DataFrame[code, score] | None
        短线候选（独立核算，合计 ≤ short_max_total）；不传则不配短线。
    old_weights : 上一期实际权重（用于换手约束）。
    prev_holdings : 上一期持仓代码（用于缓冲区；默认取 old_weights 的键）。
    bench_industry : 基准行业权重（用于行业中性约束；None 时跳过该约束）。
    """
    c = dict(DEFAULT_CONSTRAINTS)
    if constraints:
        c.update(constraints)
    cols = ["code", "weight", "holding_type", "score", "pool", "industry"]
    if signals is None or len(signals) == 0:
        return pd.DataFrame(columns=cols)

    df = signals.copy()
    df["code"] = df["code"].astype(str).str.zfill(6)
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df = df.dropna(subset=["score"])
    df = df.sort_values("score", ascending=False).drop_duplicates("code", keep="first").reset_index(drop=True)
    if "holding_type" not in df.columns:
        df["holding_type"] = "swing"
    df["holding_type"] = df["holding_type"].fillna("swing").astype(str).str.lower()
    if "is_ext" not in df.columns:
        df["is_ext"] = False
    df["is_ext"] = df["is_ext"].fillna(False).astype(bool)
    if "industry" not in df.columns:
        df["industry"] = "UNKNOWN"
    df["industry"] = df["industry"].fillna("UNKNOWN").astype(str)
    df["pool"] = np.where(df["is_ext"], "ext", "core")

    scores_all = dict(zip(df["code"], df["score"]))
    ind_map = dict(zip(df["code"], df["industry"]))
    ext_map = dict(zip(df["code"], df["is_ext"]))
    ht_map = dict(zip(df["code"], df["holding_type"]))

    prev = list(prev_holdings) if prev_holdings is not None else list((old_weights or {}).keys())
    core_k = int(c.get("top_k_core", c.get("top_k", 50)))
    top_k = int(c.get("top_k", 50))
    # 核心池按 top_k_core 选，补充池只作补充：先选非补充池，再按 top_k 总上限补 ext
    core_df = df[~df["is_ext"]]
    ext_df = df[df["is_ext"]]
    picked_core = select_topk(dict(zip(core_df["code"], core_df["score"])), core_k, prev,
                              float(c.get("buffer_enter", 0.8)), float(c.get("buffer_exit", 1.5)))
    room = max(0, top_k - len(picked_core))
    picked_ext = select_topk(dict(zip(ext_df["code"], ext_df["score"])), room, prev,
                             float(c.get("buffer_enter", 0.8)), float(c.get("buffer_exit", 1.5))) if room > 0 else []
    picked = picked_core + picked_ext
    if not picked:
        return pd.DataFrame(columns=cols)

    # 短线选股（不占用主池名额，独立仓位上限）
    short_pick: list[str] = []
    short_scores: dict[str, float] = {}
    if allow_short and short_signals is not None and len(short_signals) > 0 and float(c.get("short_max_total", 0.10)) > 0:
        sdf = short_signals.copy()
        sdf["code"] = sdf["code"].astype(str).str.zfill(6)
        sdf["score"] = pd.to_numeric(sdf["score"], errors="coerce")
        sdf = sdf.dropna(subset=["score"]).sort_values("score", ascending=False).drop_duplicates("code")
        sdf = sdf[~sdf["code"].isin(picked)]
        k_sh = int(max(1, math.floor(float(c.get("short_max_total", 0.10)) / max(float(c.get("short_max_weight", 0.05)), 1e-6))))
        short_pick = list(sdf["code"].head(k_sh))
        short_scores = dict(zip(sdf["code"], sdf["score"]))

    short_total = min(float(c.get("short_max_total", 0.10)), float(c.get("short_max_weight", 0.05)) * len(short_pick)) if short_pick else 0.0
    main_budget = max(0.0, 1.0 - short_total)

    # 主池等权 + 单票上限 + 补充池单票上限 + 补充池合计上限
    caps = {code: (float(c.get("ext_max_weight", 0.03)) if ext_map.get(code, False) else float(c.get("max_weight", 0.05)))
            for code in picked}
    n = len(picked)
    w_main = {code: main_budget / n for code in picked}
    w_main = _waterfill_caps(w_main, caps)
    ext_names = [code for code in picked if ext_map.get(code, False)]
    ext_sum = sum(w_main.get(code, 0.0) for code in ext_names)
    ext_total_cap = float(c.get("ext_max_total", 0.20))
    if ext_names and ext_sum > ext_total_cap + 1e-12:
        scale = ext_total_cap / ext_sum
        freed = ext_sum * (1 - scale)
        for code in ext_names:
            w_main[code] *= scale
        for code in picked:
            if not ext_map.get(code, False):
                w_main[code] += freed / max(1, n - len(ext_names))
        w_main = _waterfill_caps(w_main, caps)

    # 行业中性（只约束主池 + 短线同口径）
    w_all: dict[str, float] = dict(w_main)
    if short_pick:
        sw = short_total / len(short_pick)
        for code in short_pick:
            w_all[code] = sw
    ind_dev = c.get("industry_dev", 0.05)
    if bench_industry and ind_dev and float(ind_dev) > 0:
        caps_all = {code: (float(c.get("ext_max_weight", 0.03)) if ext_map.get(code, False) else float(c.get("max_weight", 0.05)))
                    for code in df["code"]}
        for code in short_pick:
            caps_all[code] = float(c.get("short_max_weight", 0.05))
        scores_ext = dict(scores_all)
        scores_ext.update(short_scores)
        cand_df = df[~df["code"].isin(short_pick)][["code", "industry"]]
        w_all = enforce_industry_neutral(w_all, ind_map, bench_industry, float(ind_dev), caps_all,
                                        scores_ext, candidates=cand_df)

    # 换手约束
    w_final = limit_turnover(w_all, old_weights, float(c.get("max_turnover", 0.40) or 0), {**scores_all, **short_scores})

    rows = []
    for code, w in w_final.items():
        if code in picked:
            rows.append({"code": code, "weight": w, "holding_type": ht_map.get(code, "swing"),
                         "score": scores_all.get(code, np.nan), "pool": "ext" if ext_map.get(code, False) else "core",
                         "industry": ind_map.get(code, "UNKNOWN")})
        elif code in short_scores:
            rows.append({"code": code, "weight": w, "holding_type": "short", "score": short_scores[code],
                         "pool": "core", "industry": ind_map.get(code, "UNKNOWN")})
        else:  # 旧仓被保留了一部分（换手截断时不会新增旧仓，这里兜底）
            rows.append({"code": code, "weight": w, "holding_type": ht_map.get(code, "swing"),
                         "score": scores_all.get(code, np.nan), "pool": "core", "industry": ind_map.get(code, "UNKNOWN")})
    out = pd.DataFrame(rows, columns=cols)
    if len(out):
        out = out.sort_values(["weight", "code"], ascending=[False, True]).reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# 暴露报告与违规检查
# ---------------------------------------------------------------------------
def exposure_report(weights: pd.DataFrame | Mapping[str, float],
                    meta: pd.DataFrame | None = None, bench_industry: Mapping[str, float] | None = None) -> dict:
    """行业/市值/分账暴露日报。

    meta: DataFrame(index=code) 列至少 industry，可选 is_ext、short、mktcap（总市值，元）。
    返回 dict：total_weight, cash_weight, n_positions, ext_weight, short_weight,
    industry (dict), industry_deviation (dict), market_cap (dict: large/mid/small), market_cap_weight.
    """
    if isinstance(weights, pd.DataFrame):
        wdf = weights[["code", "weight"] + [c for c in ("holding_type", "industry") if c in weights.columns]].copy()
        wdf["code"] = wdf["code"].astype(str).str.zfill(6)
        w = dict(zip(wdf["code"], wdf["weight"].astype(float)))
        ht = dict(zip(wdf["code"], wdf.get("holding_type", pd.Series("swing", index=wdf.index))))
        ind = dict(zip(wdf["code"], wdf["industry"].fillna("UNKNOWN").astype(str))) if "industry" in wdf.columns else {}
    else:
        w = {str(k).zfill(6): float(v) for k, v in weights.items()}
        ht = {}
        ind = {}
    mkt = {}
    is_ext = {}
    if meta is not None and len(meta):
        m = meta.copy()
        m.index = m.index.astype(str).str.zfill(6)
        if "industry" in m.columns:
            ind = {**ind, **m["industry"].fillna("UNKNOWN").astype(str).to_dict()}
        if "mktcap" in m.columns:
            mkt = pd.to_numeric(m["mktcap"], errors="coerce").to_dict()
        if "is_ext" in m.columns:
            is_ext = m["is_ext"].fillna(False).astype(bool).to_dict()
        if "holding_type" in m.columns:
            ht = {**m["holding_type"].astype(str).to_dict(), **ht}
    short_w = sum(v for k, v in w.items() if str(ht.get(k, "")).lower() == "short")
    ext_w = sum(v for k, v in w.items() if bool(is_ext.get(k, False)))
    tot = sum(w.values())
    iw = industry_exposure(w, ind)
    # 市值分档：默认 50 亿以下小盘、50-200 亿中盘、200 亿以上大盘
    mc_w = {"large": 0.0, "mid": 0.0, "small": 0.0, "unknown": 0.0}
    for k, v in w.items():
        cap = mkt.get(k)
        if cap is None or (isinstance(cap, float) and np.isnan(cap)) or not cap or cap <= 0:
            mc_w["unknown"] += v
        elif cap >= 2e10:
            mc_w["large"] += v
        elif cap >= 5e9:
            mc_w["mid"] += v
        else:
            mc_w["small"] += v
    return {
        "total_weight": float(tot),
        "cash_weight": float(max(0.0, 1.0 - tot)),
        "n_positions": int(len(w)),
        "ext_weight": float(ext_w),
        "short_weight": float(short_w),
        "main_weight": float(tot - short_w),
        "industry": {k: float(v) for k, v in sorted(iw.items(), key=lambda kv: -kv[1])},
        "industry_deviation": industry_deviation(w, ind, bench_industry) if bench_industry else {},
        "market_cap": mc_w,
    }


def constraint_violations(weights: pd.DataFrame, constraints: dict | None = None,
                          bench_industry: Mapping[str, float] | None = None,
                          old_weights: Mapping[str, float] | None = None,
                          tol: float = 1e-6) -> list[str]:
    """逐条检查组合权重是否越界，返回违规描述列表（空列表 = 全部满足）。"""
    c = dict(DEFAULT_CONSTRAINTS)
    if constraints:
        c.update(constraints)
    v: list[str] = []
    if weights is None or len(weights) == 0:
        return v
    df = weights.copy()
    df["code"] = df["code"].astype(str).str.zfill(6)
    total = float(df["weight"].sum())
    if total > 1.0 + 1e-6:
        v.append(f"总权重 {total:.4f} > 1")
    if "holding_type" not in df.columns:
        df["holding_type"] = "swing"
    ht = df["holding_type"].astype(str).str.lower()
    is_short = ht == "short"
    is_ext = (df["pool"].astype(str).str.lower() == "ext") if "pool" in df.columns else pd.Series(False, index=df.index)
    main = df[~is_short]
    for _, r in main.iterrows():
        cap = float(c.get("ext_max_weight", 0.03)) if is_ext.loc[r.name] else float(c.get("max_weight", 0.05))
        if r["weight"] > cap + tol:
            v.append(f"{r['code']} 权重 {r['weight']:.4f} > 单票上限 {cap:.4f}")
    ext_total = float(main.loc[is_ext.loc[main.index], "weight"].sum()) if len(main) else 0.0
    if ext_total > float(c.get("ext_max_total", 0.20)) + tol:
        v.append(f"补充池合计 {ext_total:.4f} > {c.get('ext_max_total')}")
    short_total = float(df.loc[is_short, "weight"].sum())
    if short_total > float(c.get("short_max_total", 0.10)) + tol:
        v.append(f"短线合计 {short_total:.4f} > {c.get('short_max_total')}")
    for _, r in df[is_short].iterrows():
        if r["weight"] > float(c.get("short_max_weight", 0.05)) + tol:
            v.append(f"短线 {r['code']} 权重 {r['weight']:.4f} > {c.get('short_max_weight')}")
    if len(main) and "holding_type" in main.columns:
        pass
    n_main = int((~is_short).sum())
    if n_main > int(c.get("top_k", 50)) + 0:
        # 换手截断后可能残留旧仓，这里只对“活跃目标”做主池数量提示（不视作硬违规）
        pass
    dev = c.get("industry_dev", 0.05)
    if bench_industry and dev and float(dev) > 0 and "industry" in df.columns:
        ind_map = dict(zip(df["code"], df["industry"].fillna("UNKNOWN").astype(str)))
        wmap = dict(zip(df["code"], df["weight"].astype(float)))
        for k, d in industry_deviation(wmap, ind_map, bench_industry).items():
            if d > float(dev) + tol:
                v.append(f"行业 {k} 超配 {d:.4f} > {dev}")
            elif d < -float(dev) - tol:
                v.append(f"行业 {k} 低配 {d:.4f} < -{dev}")
    if old_weights is not None and c.get("max_turnover"):
        to = turnover_of(dict(zip(df["code"], df["weight"].astype(float))), old_weights)
        if to > float(c["max_turnover"]) + 1e-4:
            v.append(f"换手 {to:.4f} > {c['max_turnover']}")
    return v