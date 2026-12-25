"""辅助数据：指数日线、指数成分（按日生效）、行业、每日状态（停牌/ST/涨跌停/上市日）、股票池标记。

注：模块原名 aux.py，因 Windows 保留设备名（AUX）无法创建文件，改名 auxdata.py；CLI 映射 data.aux -> 本模块。

表（data/ref/{name}.parquet，经 store.write_aux / read_aux / duck 视图访问）：
  index_daily        date, code, open, high, low, close, volume, amount   （000300/000905/000906/000852/000985）
  index_constituents index_code, code, date     —— 某快照日生效的成分（as-of：取 date ≤ 目标日的最近快照）
  industry           code, industry
  daily_status       date, code, is_paused, is_st, is_limit_up, is_limit_down, list_date, days_listed
  pool_flags         date, code, is_core, is_ext, is_st, is_paused, days_listed, avg_amount_20d

离线/网络不可用时：由本地日线推导代理数据（明确标注 source=synthetic），不阻塞回测与模拟盘。
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from . import pit, sources, store
from .store import normalize_code

INDEX_LIST = ["000300", "000905", "000906", "000852", "000985"]
SW_LIKE = ["银行", "非银金融", "食品饮料", "医药生物", "电子", "计算机", "电力设备", "机械设备",
           "化工", "汽车", "家用电器", "建筑装饰", "交通运输", "公用事业", "有色金属", "通信"]


# ---------------------------- 指数日线 ----------------------------

def _synthetic_index_from_daily(daily: pd.DataFrame) -> pd.DataFrame:
    """用本地日线等权合成指数（离线代理）：000906=全样本，000300=前60%，000905/000852=后40%，000985=全样本。"""
    if daily is None or len(daily) == 0:
        return pd.DataFrame(columns=["date", "code", "open", "high", "low", "close", "volume", "amount"])
    codes = sorted(daily["code"].unique())
    n = len(codes)
    k = max(1, int(round(n * 0.6)))
    buckets = {"000300": codes[:k], "000905": codes[k:], "000906": codes, "000852": codes[k:], "000985": codes}
    rows = []
    for idx_code, members in buckets.items():
        if not members:
            continue
        sub = daily[daily["code"].isin(members)].sort_values(["code", "date"])
        sub = sub.assign(ret=sub["close"] / sub["pre_close"] - 1.0)
        g = sub.groupby("date")["ret"].mean().sort_index().fillna(0.0)
        close = 1000.0 * (1.0 + g).cumprod()
        df = pd.DataFrame({
            "date": g.index, "code": idx_code,
            "open": close.shift(1).fillna(1000.0).to_numpy(), "high": close.to_numpy() * 1.002,
            "low": close.to_numpy() * 0.998, "close": close.to_numpy(),
            "volume": sub.groupby("date")["volume"].sum().reindex(g.index).fillna(0.0).to_numpy(),
            "amount": sub.groupby("date")["amount"].sum().reindex(g.index).fillna(0.0).to_numpy(),
        })
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def sync_index_daily(cfg: dict, start: str | None = None, end: str | None = None,
                     offline: bool = False, force: bool = False) -> pd.DataFrame:
    """同步指数日线到 data/ref/index_daily.parquet；线上失败自动用日线等权代理。"""
    have = store.read_aux(cfg, "index_daily")
    if have is not None and not force and not end:
        return have
    d0, d1 = store.date_range(cfg)
    start = start or d0
    end = end or d1
    frames = []
    source = "akshare"
    if not offline:
        for code in INDEX_LIST:
            try:
                df = sources.fetch_index_daily(code, start, end)
                if df is not None and len(df):
                    frames.append(df)
            except Exception:  # noqa: BLE001 单指数失败不阻塞
                continue
    if not frames:
        daily = store.read_daily(cfg)
        frames = [_synthetic_index_from_daily(daily)]
        source = "synthetic"
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    out["code"] = out["code"].astype(str).str.zfill(6)
    out = out.drop_duplicates(["date", "code"]).sort_values(["code", "date"]).reset_index(drop=True)
    store.write_aux(cfg, "index_daily", out)
    store.write_aux(cfg, "index_daily_meta", pd.DataFrame([{"source": source, "updated": pd.Timestamp.now().isoformat()}]))
    return out


def get_index_daily(cfg: dict, code: str = "000906") -> pd.DataFrame:
    df = store.read_aux(cfg, "index_daily")
    if df is None or len(df) == 0:
        df = sync_index_daily(cfg, offline=True, force=True)
    sub = df[df["code"].astype(str).str.zfill(6) == str(code).zfill(6)].sort_values("date").reset_index(drop=True)
    if len(sub) == 0:  # 回退：取任一可用指数
        sub = df[df["code"] == df["code"].iloc[0]].sort_values("date").reset_index(drop=True)
    return sub


# ---------------------------- 成分股 ----------------------------

def fetch_constituents_ak(index_code: str) -> pd.DataFrame:
    """AKShare 抓指数成分（多接口尝试），返回 code 列（6 位）。"""
    import akshare as ak

    code_cols = ["成分券代码", "品种代码", "股票代码", "证券代码", "code", "symbol", "证券代码(交易所)"]
    for name in ("index_stock_cons_csindex", "index_stock_cons", "index_stock_cons_sina"):
        fn = getattr(ak, name, None)
        if fn is None:
            continue
        try:
            df = fn(symbol=index_code)
            if df is None or len(df) == 0:
                continue
            for c in code_cols:
                if c in df.columns:
                    return pd.DataFrame({"code": df[c].astype(str).map(normalize_code)}).drop_duplicates()
            first = df.columns[0]
            return pd.DataFrame({"code": df[first].astype(str).map(normalize_code)}).drop_duplicates()
        except Exception:  # noqa: BLE001
            continue
    raise RuntimeError(f"fetch_constituents_ak({index_code}) 全部接口失败")


def _offline_snapshot_history(cfg: dict, codes: list[str]) -> pd.DataFrame:
    """离线合成多期历史成分快照（source=synthetic，确定性）。

    沿本地日线交易轴取「区间起点 / 中间 / 最新」至少三期；最新一期覆盖全部代码并
    沿用 000300=前 60% / 000905=后 40% 的划分；更早的期按确定性位移轮换，并让
    少数代码只在更晚的期才出现（模拟新纳入/历史缺失），从而构成真实可审计的
    成分轮换，且绝不把最新一期冒充历史。
    """
    if not codes:
        return pd.DataFrame(columns=pit.SNAPSHOT_COLUMNS)
    dates = store.trade_dates(cfg)
    if not dates:
        d0, d1 = store.date_range(cfg)
        dates = [d for d in (d0, d1) if d]
    if not dates:
        dates = [str(pd.Timestamp.today().date())]
    n = len(dates)
    idxs = sorted({0, n // 2, n - 1})
    snap_dates = [dates[i] for i in idxs]
    codes = sorted(codes)
    m = len(codes)
    k = max(1, int(round(m * 0.6)))
    rows: list[dict] = []
    for s, d in enumerate(snap_dates):
        if s == len(snap_dates) - 1:
            c300, c500 = codes[:k], codes[k:]
        else:
            # 越早的期漏掉的「后来者」越多；成员在剩余代码中确定性轮转
            drop = min(len(snap_dates) - 1 - s, max(0, m - 2))
            avail = codes[:m - drop] if drop else list(codes)
            shift = (s + 1) * max(1, m // 5) % max(1, len(avail))
            rot = avail[shift:] + avail[:shift]
            kk = max(1, int(round(len(rot) * 0.6)))
            c300, c500 = rot[:kk], rot[kk:]
        for c in c300:
            rows.append({"date": d, "index_code": "000300", "code": c})
        for c in c500:
            rows.append({"date": d, "index_code": "000905", "code": c})
    return pit.normalize_snapshots(pd.DataFrame(rows))


def sync_constituents(cfg: dict, offline: bool = False, force: bool = False) -> pd.DataFrame:
    """指数成分快照（PIT 多期历史语义）。

    * ``offline=True``：无快照时基于本地日线跨度生成确定性的多期合成快照（起点/中间/最新，
      source=synthetic）；已有快照且非 force 保持不动；force 时重建合成期但**保留真实来源期**
      （``pit.write_snapshots`` 的 synthetic 保护：不覆盖同 (date,index_code) 的真实快照）。
    * ``offline=False``：即使已有合成历史也**不再 early-return**，总是尝试抓取当前真实成分；
      成功后按当日 upsert 追加 ``source="akshare"`` 并保留全部历史；失败则保留既有快照
      （不用合成覆盖真实），没有任何快照时才回退离线合成演示。
    """
    have_norm = pit.read_snapshots(cfg)

    if offline:
        if len(have_norm) and not force:
            return have_norm
        d1 = store.latest_date(cfg) or str(pd.Timestamp.today().date())
        daily = store.read_daily(cfg, end=d1)
        codes = sorted(daily["code"].unique()) if len(daily) else []
        out = _offline_snapshot_history(cfg, codes)
        return pit.write_snapshots(cfg, out, mode="replace" if force else "upsert",
                                   source="synthetic")

    frames = []
    for idx in ("000300", "000905"):
        try:
            c = fetch_constituents_ak(idx)
            if c is None or len(c) == 0:
                continue
            c = pd.DataFrame(c).copy()
            c["index_code"] = idx
            frames.append(c[["code", "index_code"]])
        except Exception:  # noqa: BLE001 单指数失败不阻塞
            continue
    if frames:
        out = pd.concat(frames, ignore_index=True)
        out["code"] = out["code"].map(normalize_code)
        out["index_code"] = out["index_code"].astype(str).str.zfill(6)
        out["date"] = pd.Timestamp.today().normalize()  # 真实抓取日：只从今天起生效
        return pit.write_snapshots(cfg, out, mode="upsert", source="akshare")

    if len(have_norm):
        # 联网失败：保留已有快照（不覆盖真实，也不拿合成覆盖合法历史）
        return have_norm
    d1 = store.latest_date(cfg) or str(pd.Timestamp.today().date())
    daily = store.read_daily(cfg, end=d1)
    codes = sorted(daily["code"].unique()) if len(daily) else []
    out = _offline_snapshot_history(cfg, codes)
    return pit.write_snapshots(cfg, out, mode="replace" if force else "upsert",
                               source="synthetic")


def constituents_asof(cfg: dict, date: str, index_code: str | None = None,
                      strict: bool = True, warn: bool = True) -> list[str]:
    """严格 point-in-time 成分：仅用 snapshot_date <= 目标日的最近快照。

    * 目标日早于首个快照：返回空并显式告警（strict=True，默认），不回填未来/最新快照；
    * ``strict=False`` 仅作历史兼容（回退最新快照并告警，不可用于回测）；
    * 本地无快照时先尝试离线合成多期历史（不联网）。
    """
    if len(pit.read_snapshots(cfg)) == 0:
        try:
            sync_constituents(cfg, offline=True, force=False)
        except Exception:  # noqa: BLE001 合成失败不阻塞查询，由 pit 给出空/告警
            pass
    return pit.constituents_asof(cfg, date, index_code=index_code, strict=strict, warn=warn)


# ---------------------------- 行业 ----------------------------

def sync_industry(cfg: dict, offline: bool = False, force: bool = False) -> pd.DataFrame:
    have = store.read_aux(cfg, "industry")
    if have is not None and not force and len(have):
        return have
    codes = store.list_codes(cfg)
    frames = []
    source = "akshare"
    if not offline:
        try:
            import akshare as ak

            names = getattr(ak, "stock_board_industry_name_em", None)
            cons = getattr(ak, "stock_board_industry_cons_em", None)
            if names is not None and cons is not None:
                boards = names()
                name_col = "板块名称" if "板块名称" in boards.columns else boards.columns[0]
                for bname in list(boards[name_col].astype(str))[:20]:  # 前 20 个行业，避免全量抓取过慢
                    try:
                        c = cons(symbol=bname)
                        col = next((x for x in ("代码", "股票代码", "code") if x in c.columns), None)
                        if col:
                            frames.append(pd.DataFrame({"code": c[col].astype(str).map(normalize_code), "industry": bname}))
                    except Exception:  # noqa: BLE001
                        continue
        except Exception:  # noqa: BLE001
            frames = []
    if not frames:
        source = "synthetic"
        frames = [pd.DataFrame({"code": codes, "industry": [SW_LIKE[int(hashlib.md5(c.encode()).hexdigest(), 16) % len(SW_LIKE)] for c in codes]})]
    out = pd.concat(frames, ignore_index=True).drop_duplicates("code").sort_values("code").reset_index(drop=True)
    store.write_aux(cfg, "industry", out)
    store.write_aux(cfg, "industry_meta", pd.DataFrame([{"source": source, "updated": pd.Timestamp.now().isoformat()}]))
    return out


def get_industry(cfg: dict) -> pd.DataFrame:
    df = store.read_aux(cfg, "industry")
    if df is None or len(df) == 0:
        df = sync_industry(cfg, offline=True, force=True)
    return df


# ---------------------------- 每日状态 ----------------------------

def _limit_pct(code: str, is_st: bool) -> float:
    c = str(code)
    if c.startswith(("30", "68")):
        return 0.20
    if c.startswith(("4", "8")):
        return 0.30
    return 0.05 if is_st else 0.10


def compute_daily_status(cfg: dict, date: str, daily: pd.DataFrame | None = None,
                         all_codes: list[str] | None = None) -> pd.DataFrame:
    """某交易日的全代码状态：停牌（当日无成交）、ST、涨停/跌停（按板块涨跌幅限制）、上市天数。"""
    cols = ["date", "code", "is_paused", "is_st", "is_limit_up", "is_limit_down", "list_date", "days_listed"]
    if daily is None:
        daily = store.read_daily(cfg, end=date)
    if len(daily) == 0:
        return pd.DataFrame(columns=cols)
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"]).dt.normalize()
    all_codes = all_codes or sorted(daily["code"].unique())
    first_day = daily.groupby("code")["date"].min()
    target = pd.Timestamp(date).normalize()
    cur = daily[daily["date"] == target].copy()
    traded = set(cur["code"])
    rows = []
    if len(cur):
        pct = (cur["close"] / cur["pre_close"].replace(0, np.nan) - 1.0).to_numpy()
        lim = np.array([_limit_pct(c, bool(s)) for c, s in zip(cur["code"], cur["is_st"])])
        cur["is_limit_up"] = (pct >= lim - 0.005) & (cur["close"] > cur["pre_close"]).to_numpy()
        cur["is_limit_down"] = (pct <= -lim + 0.005) & (cur["close"] < cur["pre_close"]).to_numpy()
        cur["list_date"] = cur["code"].map(first_day)
        cur["days_listed"] = (cur["date"] - cur["list_date"]).dt.days
        cur["is_paused"] = False
        rows.append(cur[cols])
    missing = [c for c in all_codes if c not in traded]
    if missing:
        miss = pd.DataFrame({
            "date": target, "code": missing, "is_paused": True, "is_st": False,
            "is_limit_up": False, "is_limit_down": False,
            "list_date": [first_day.get(c, pd.NaT) for c in missing],
        })
        miss["days_listed"] = (miss["date"] - pd.to_datetime(miss["list_date"])).dt.days
        rows.append(miss[cols])
    out = pd.concat(rows, ignore_index=True)
    out["code"] = out["code"].map(normalize_code)
    out["days_listed"] = out["days_listed"].fillna(0).astype(int)
    out["is_paused"] = out["is_paused"].astype(bool)
    out["is_st"] = out["is_st"].fillna(False).astype(bool)
    out["is_limit_up"] = out["is_limit_up"].astype(bool)
    out["is_limit_down"] = out["is_limit_down"].astype(bool)
    return out.sort_values("code").reset_index(drop=True)


def sync_daily_status(cfg: dict, date: str | None = None) -> pd.DataFrame:
    date = date or store.latest_date(cfg)
    df = compute_daily_status(cfg, date)
    store.write_aux(cfg, "daily_status", df)
    return df


def get_daily_status(cfg: dict, date: str) -> pd.DataFrame:
    return compute_daily_status(cfg, date)


# ---------------------------- 股票池标记 ----------------------------

def compute_pool_flags(cfg: dict, date: str, daily: pd.DataFrame | None = None) -> pd.DataFrame:
    """核心池 = 调仓日生效的沪深300+中证500 成分；补充池 = 非核心、非ST、上市≥120日、20日日均成交额≥阈值。"""
    uni = cfg.get("universe", {})
    ext_cfg = uni.get("ext", {})
    if daily is None:
        daily = store.read_daily(cfg, end=date)
    if len(daily) == 0:
        return pd.DataFrame(columns=["date", "code", "is_core", "is_ext", "is_st", "is_paused", "days_listed", "avg_amount_20d"])
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"]).dt.normalize()
    target = pd.Timestamp(date).normalize()
    dates = [d for d in sorted(daily["date"].unique()) if d <= target]
    recent = daily[daily["date"].isin(dates[-20:])]
    avg_amount = recent.groupby("code")["amount"].mean()
    status = compute_daily_status(cfg, str(target.date()), daily=daily, all_codes=sorted(daily["code"].unique()))
    core = set(constituents_asof(cfg, str(target.date())))
    out = status[["date", "code", "is_paused", "is_st", "days_listed"]].copy()
    out["is_core"] = out["code"].isin(core)
    out["avg_amount_20d"] = out["code"].map(avg_amount).fillna(0.0)
    ext_ok = (~out["is_core"]) & (~out["is_st"]) & (~out["is_paused"]) & (
        out["days_listed"] >= int(ext_cfg.get("min_list_days", 120))) & (
        out["avg_amount_20d"] >= float(ext_cfg.get("min_avg_amount_20d", 50_000_000)))
    out["is_ext"] = bool(ext_cfg.get("enabled", True)) & ext_ok
    out["date"] = target
    return out[["date", "code", "is_core", "is_ext", "is_st", "is_paused", "days_listed", "avg_amount_20d"]].sort_values("code").reset_index(drop=True)


def get_pool_flags(cfg: dict, date: str) -> pd.DataFrame:
    return compute_pool_flags(cfg, date)


def get_universe(cfg: dict, date: str, include_ext: bool = True) -> pd.DataFrame:
    """可交易股票池（某日）：剔除停牌、ST；返回 code, is_core, is_ext, ..."""
    pf = get_pool_flags(cfg, date)
    out = pf[~pf["is_paused"] & ~pf["is_st"]]
    out = out[out["is_core"] | (out["is_ext"] if include_ext else False)]
    return out.reset_index(drop=True)


# ---------------------------- 一键构建 ----------------------------

def ensure_aux(cfg: dict, offline: bool = False, force: bool = False, date: str | None = None) -> dict[str, int]:
    """确保所有辅助表就绪（缺则建，force=True 重建）。返回各表行数。"""
    if not store.has_daily(cfg):
        raise RuntimeError("本地没有日线数据，请先运行 liang data sync 或离线合成数据")
    res: dict[str, int] = {}
    res["index_daily"] = len(sync_index_daily(cfg, offline=offline, force=force))
    res["index_constituents"] = len(sync_constituents(cfg, offline=offline, force=force))
    res["industry"] = len(sync_industry(cfg, offline=offline, force=force))
    latest = date or store.latest_date(cfg)
    res["daily_status"] = len(sync_daily_status(cfg, latest))
    pf = compute_pool_flags(cfg, latest)
    store.write_aux(cfg, "pool_flags", pf)
    res["pool_flags"] = len(pf)
    res["_latest"] = latest
    return res


def cmd_data_aux(args) -> int:
    cfg = args.cfg
    try:
        res = ensure_aux(cfg, offline=getattr(args, "offline", False), force=True, date=getattr(args, "date", None))
    except Exception as e:  # noqa: BLE001
        print(f"[liang] data aux 失败：{e}")
        return 1
    print(f"[liang] aux 已更新（最新日 {res.get('_latest')}）：" + ", ".join(f"{k}={v}" for k, v in res.items() if not k.startswith("_")))
    return 0