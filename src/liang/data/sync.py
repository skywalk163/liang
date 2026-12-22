"""`liang data sync`：全 A 日线增量同步 + 辅助数据 + 质检。

线上：AKShare 股票列表 -> 并发抓日线（AKShare 主源 / Baostock 备源）-> 分批幂等写入 Parquet。
离线（--offline）：无本地数据时生成合成演示数据（明确标记 synthetic），再建辅助表与质检报告。
"""
from __future__ import annotations

import datetime as _dt
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from ..config import ensure_dir, outputs_dir
from . import auxdata, quality, sources, store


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
        stock_list = sync_stock_list(cfg, offline=False, limit=limit)
        start = getattr(args, "start", None) or ("2016-01-01" if not has_local else None)
        end = getattr(args, "end", None) or _today()
        if not has_local:
            start = start or "2016-01-01"
        with_adj = limit > 0 and limit <= 50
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
        except Exception as e:  # noqa: BLE001
            print(f"[liang] aux 构建失败（不影响日线）：{e}")
    if do_quality:
        q = quality.run_quality(cfg, date=latest, cross_check=False)
        print(f"[liang] 质检：{'PASS' if q['ok'] else 'FAIL'} issues={len(q['issues'])} warns={len(q['warns'])} -> {q['report']}")
    print(f"[liang] data sync 完成：codes={len(store.list_codes(cfg))} rows={len(store.read_daily(cfg, columns=['date']))} latest={store.latest_date(cfg)}")
    return 0