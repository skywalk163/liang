"""`liang data sync`：全 A 日线增量同步 + 辅助数据 + 质检。

线上：AKShare 股票列表 -> 并发抓日线（AKShare 主源 / Baostock 备源）-> 分批幂等写入 Parquet。
离线（--offline）：无本地数据时生成合成演示数据（明确标记 synthetic），再建辅助表与质检报告。
"""
from __future__ import annotations

import datetime as _dt
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from ..config import ensure_dir, outputs_dir
from . import auxdata, pit, quality, sources, store


def _today() -> str:
    return _dt.date.today().strftime("%Y-%m-%d")


def sync_stock_list(cfg: dict, offline: bool = False, limit: int = 0) -> pd.DataFrame:
    """获取全 A 列表（code, name）；线上失败或离线时回退为本地已有 codes / 合成 codes。"""
    if not offline:
        for fn in (sources.fetch_stock_list_ak, sources.fetch_stock_list_bs):
            try:
                df = fn()
                if df is not None and len(df) > 20:
                    if limit:
                        df = df.head(limit)
                    return df.reset_index(drop=True)
            except Exception:  # noqa: BLE001
                continue
    codes = store.list_codes(cfg)
    if not codes:
        codes = sources.synthetic_codes(60)
    names = ["ST演示" if i % 25 == 0 else f"演示{i}" for i in range(len(codes))]
    df = pd.DataFrame({"code": codes, "name": names})
    return (df.head(limit) if limit else df).reset_index(drop=True)


def filter_core_stock_list(stock_list: pd.DataFrame, constituents: pd.DataFrame) -> pd.DataFrame:
    """按指数成分（沪深300+中证500）过滤股票列表；成分中缺失名称的代码以 code 补 name。"""
    def _z(c):
        try:
            return store.normalize_code(c)
        except Exception:
            return str(c).zfill(6)

    cons = pd.DataFrame(constituents)
    if len(cons) == 0 or "code" not in cons.columns:
        return stock_list.iloc[0:0].copy().reset_index(drop=True)
    core = set(cons["code"].map(_z))
    sl = pd.DataFrame(stock_list).copy()
    if len(sl) == 0:
        sl = pd.DataFrame({"code": sorted(core), "name": sorted(core)})
    sl["code"] = sl["code"].map(_z)
    if "name" not in sl.columns:
        sl["name"] = sl["code"]
    out = sl[sl["code"].isin(core)].drop_duplicates("code", keep="first").reset_index(drop=True)
    missing = sorted(core - set(out["code"]))
    if missing:
        out = pd.concat([out, pd.DataFrame({"code": missing, "name": missing})], ignore_index=True)
    return out.drop_duplicates("code", keep="first").reset_index(drop=True)


def _fetch_one(code: str, name: str, start: str, end: str, with_adj: bool) -> tuple[str, pd.DataFrame | None, str]:
    try:
        df = sources.fetch_daily(code, start, end, with_adj=with_adj)
        if len(df):
            df = df.copy()
            df["is_st"] = ("ST" in str(name).upper()) or ("退" in str(name))
        return code, df, ""
    except Exception as e:  # noqa: BLE001
        return code, None, f"{type(e).__name__}: {str(e)[:120]}"


def cmd_data_sync(args) -> int:
    cfg = args.cfg
    offline = bool(getattr(args, "offline", False))
    limit = int(getattr(args, "limit", 0) or 0)
    with_aux = bool(getattr(args, "with_aux", True))
    do_quality = bool(getattr(args, "quality", True))
    core_only = bool(getattr(args, "core_only", False))

    has_local = store.has_daily(cfg)
    if offline and not has_local:
        # 离线演示：合成数据（明确非真实行情）
        n = limit if limit > 0 else 60
        df = sources.make_synthetic_daily(n_stocks=n, n_days=420, seed=2024)
        written = store.write_daily(df, cfg)
        print(f"[liang] offline：本地无数据，已生成合成演示数据（{n} 只 × 420 交易日；非真实行情）-> {written}")
    elif offline:
        print(f"[liang] offline：使用本地已有日线（最新 {store.latest_date(cfg)}）")

    if not offline:
        if core_only:
            cons = auxdata.sync_constituents(cfg, offline=False, force=True)
            # 只按最新一期快照过滤（历史快照仅供 PIT 回测，不代表当前核心池）
            latest_date = pd.to_datetime(cons["date"]).max() if len(cons) else None
            src = "unknown"
            if latest_date is not None and len(cons):
                periods = pit.snapshot_sources(cfg).get("periods") or []
                srcs = sorted({str(p["source"]) for p in periods
                               if p.get("date") == str(latest_date.date())})
                src = srcs[0] if len(srcs) == 1 else ("mixed" if len(srcs) > 1 else "unknown")
            if src != "akshare":
                print(f"[liang] --core-only：未能获取真实指数成分（source={src}），中止同步")
                return 2
            cons_latest = cons[pd.to_datetime(cons["date"]) == latest_date] if len(cons) else cons
            stock_list = sync_stock_list(cfg, offline=False, limit=0)
            stock_list = filter_core_stock_list(stock_list, cons_latest)
            if limit and limit > 0:
                stock_list = stock_list.head(limit).reset_index(drop=True)
            print(f"[liang] --core-only：核心池成分 {len(stock_list)} 只，本次同步 {len(stock_list)} 只")
        else:
            stock_list = sync_stock_list(cfg, offline=False, limit=limit)
        start = getattr(args, "start", None) or ("2016-01-01" if not has_local else None)
        end = getattr(args, "end", None) or _today()
        if not has_local:
            start = start or "2016-01-01"
        with_adj = not bool(getattr(args, "no_adj", False))
        workers = int((cfg.get("research") or {}).get("cpu_threads", 4) or 4)
        ok = fail = skipped = 0
        buf: list[pd.DataFrame] = []
        errs: list[str] = []
        t0 = time.time()
        jobs = []
        for _, row in stock_list.iterrows():
            jobs.append((str(row["code"]), str(row["name"])))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_fetch_one, c, n, start or "2024-01-01", end, with_adj): c for c, n in jobs}
            for fut in as_completed(futs):
                code, df, err = fut.result()
                if df is None or len(df) == 0:
                    fail += 1
                    if len(errs) < 20:
                        errs.append(f"{code}: {err or '空数据'}")
                else:
                    buf.append(df)
                    ok += 1
                if len(buf) >= 50:
                    store.write_daily(pd.concat(buf, ignore_index=True), cfg)
                    buf = []
                if (ok + fail) % 200 == 0:
                    print(f"[liang] sync 进度 {ok + fail}/{len(jobs)} ok={ok} fail={fail} elapsed={time.time() - t0:.0f}s")
        if buf:
            store.write_daily(pd.concat(buf, ignore_index=True), cfg)
        print(f"[liang] 线上同步：ok={ok} fail={fail} skip={skipped}，耗时 {time.time() - t0:.0f}s")
        if errs:
            print("[liang] 失败样例：" + "; ".join(errs[:5]))
        if ok == 0:
            print("[liang] ⚠ 线上抓取全部失败，回退为本地/合成演示数据")
            if not store.has_daily(cfg):
                df = sources.make_synthetic_daily(n_stocks=limit or 60, n_days=420, seed=2024)
                store.write_daily(df, cfg)

    latest = store.latest_date(cfg)
    if with_aux:
        try:
            res = auxdata.ensure_aux(cfg, offline=offline or not has_local, force=True, date=latest)
            print(f"[liang] aux：index_daily={res['index_daily']} constituents={res['index_constituents']} industry={res['industry']} status={res['daily_status']} pool={res['pool_flags']}")
            cons_tbl = store.read_aux(cfg, "index_constituents")
            if cons_tbl is not None and len(cons_tbl):
                n_snap = pd.to_datetime(cons_tbl["date"]).dt.normalize().nunique()
                first = str(pd.to_datetime(cons_tbl["date"]).min().date())
                last = str(pd.to_datetime(cons_tbl["date"]).max().date())
                print(f"[liang] 成分快照：{n_snap} 期（{first} ~ {last}，PIT 严格 as-of）")
        except Exception as e:  # noqa: BLE001
            print(f"[liang] aux 构建失败（不影响日线）：{e}")
    if do_quality:
        q = quality.run_quality(cfg, date=latest, cross_check=False)
        print(f"[liang] 质检：{'PASS' if q['ok'] else 'FAIL'} issues={len(q['issues'])} warns={len(q['warns'])} -> {q['report']}")
    print(f"[liang] data sync 完成：codes={len(store.list_codes(cfg))} rows={len(store.read_daily(cfg, columns=['date']))} latest={store.latest_date(cfg)}")
    return 0

def cmd_data_pit_import(args) -> int:
    """`liang data pit-import --file PATH [--source manual]`：导入真实历史成分快照。"""
    cfg = args.cfg
    path = getattr(args, "file", None)
    source = getattr(args, "source", None) or "manual"
    try:
        summary = pit.import_snapshots(cfg, path, source=source)
    except Exception as e:  # noqa: BLE001 文件/列/空数据错误统一非 0 退出
        print(f"[liang] data pit-import 失败：{e}")
        return 1
    print(
        f"[liang] PIT 快照导入完成 source={summary['source']} rows={summary['n_rows']} "
        f"dates={summary['n_dates']}({','.join(summary['dates'][:5])}{'...' if summary['n_dates'] > 5 else ''}) "
        f"indices={','.join(summary['index_codes'])} -> 累计 {summary['n_total_rows']} 行 / "
        f"{summary['n_total_dates']} 期")
    if getattr(args, "json", False):
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0
