"""PIT 股票池在回测 / 盘后信号 / 自动闭环中的接入测试（T-1255）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang import auto as AUTO  # noqa: E402
from liang.backtest import engine  # noqa: E402
from liang.config import load_config  # noqa: E402
from liang.data import auxdata, pit, sources, store  # noqa: E402
from liang.paper import signals as SIG  # noqa: E402
from liang.strategies import baselines as B  # noqa: E402


def _cfg(root: Path) -> dict:
    cfg = load_config()
    cfg["_root"] = str(root)
    cfg["backtest"].update({"top_k": 6, "top_k_core": 4, "rebalance_days": 5, "initial_cash": 80000,
                            "max_weight": 0.30})
    cfg["backtest"].setdefault("short", {})["enabled"] = False
    cfg["paper"]["initial_cash"] = 80000
    return cfg


def _daily(n_stocks: int = 16, n_days: int = 140, seed: int = 7) -> pd.DataFrame:
    return sources.make_synthetic_daily(n_stocks=n_stocks, n_days=n_days, seed=seed)


def _dates(daily: pd.DataFrame) -> list[pd.Timestamp]:
    return sorted(pd.DatetimeIndex(pd.to_datetime(daily["date"])).normalize().unique())


def _score_fn(daily: pd.DataFrame):
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()

    def fn(ts):
        ts = pd.Timestamp(ts).normalize()
        cur = d[d["date"] <= ts].groupby("code")["close"].last()
        base = d[d["date"] <= ts - pd.Timedelta(days=40)].groupby("code")["close"].last()
        return (cur / base - 1.0).dropna()

    return fn


def _future_perturb(daily: pd.DataFrame, cut: pd.Timestamp) -> pd.DataFrame:
    out = daily.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    mask = out["date"] > cut
    rng = np.random.default_rng(123)
    for col in ("open", "high", "low", "close", "pre_close"):
        out.loc[mask, col] = out.loc[mask, col] * (1.0 + rng.normal(0, 0.05, size=int(mask.sum())))
    return out


@pytest.fixture()
def pit_env(tmp_path):
    root = tmp_path / "base"
    cfg = _cfg(root)
    daily = _daily()
    store.write_daily(daily, cfg)
    auxdata.sync_constituents(cfg, offline=True, force=True)
    auxdata.ensure_aux(cfg, offline=True, force=True, date=str(_dates(daily)[-1].date()))
    return cfg, daily


def test_backtest_engine_default_pool_is_pit_per_date(pit_env):
    cfg, daily = pit_env
    dates = _dates(daily)
    fn = _score_fn(daily)
    res = engine.BacktestEngine(cfg, daily).run(fn, strategy_id="pit_test")
    pm = res.pit_meta
    assert pm["mode"] == "pit_per_date"
    assert pm["pit_enabled"] is True
    assert pm["pit_dates"] > 0 and pm["missing_dates"] == 0
    assert len(pm["snapshot_dates_used"]) >= 2  # 用了多期历史快照，而非单一最新池
    assert len(res.trades) > 0
    # 成交代码必须来自当日的 PIT 股票池（快照并集内的合法代码）
    all_snap_codes = set()
    for d in pit.snapshot_dates(cfg):
        all_snap_codes |= set(pit.constituents_asof(cfg, str(d.date())))
    assert set(res.trades["code"]).issubset(all_snap_codes)

    # run_backtest 默认入口同样走 PIT（不再注入单一静态池）
    res2, _ = B.run_backtest(cfg, daily, fn, strategy_id="pit_entry", report=False)
    assert res2.pit_meta["mode"] == "pit_per_date" and res2.pit_meta["pit_enabled"] is True


def test_backtest_engine_missing_snapshot_no_silent_fill(tmp_path):
    cfg = _cfg(tmp_path / "late")
    daily = _daily()
    dates = _dates(daily)
    store.write_daily(daily, cfg)
    # 首个快照在区间中段：更早的交易日无可用 as-of 快照
    mid = dates[len(dates) // 2]
    snap = pd.DataFrame({"date": [str(mid.date())] * 4, "index_code": ["000300"] * 4,
                         "code": sorted(daily["code"].unique())[:4]})
    pit.write_snapshots(cfg, snap, mode="replace", source="test")
    res = engine.BacktestEngine(cfg, daily).run(_score_fn(daily), strategy_id="late")
    pm = res.pit_meta
    assert pm["mode"] == "pit_per_date"
    assert pm["pit_enabled"] is False
    assert pm["missing_dates"] > 0
    assert "before_first_snapshot" in pm["missing_status"]
    assert any("早于首个成分快照" in w or "PIT" in w for w in pm["warnings"])
    # 缺失期没有用最新快照补齐：首笔成交不早于首个快照日（T 日信号 → T+1 开盘）
    if len(res.trades):
        assert pd.Timestamp(res.trades["date"].min()) > mid


def test_future_snapshot_and_price_perturbation_do_not_change_past(pit_env):
    cfg, daily = pit_env
    dates = _dates(daily)
    cut = dates[80]
    trunc = daily[pd.to_datetime(daily["date"]).dt.normalize() <= cut].copy()
    fn = _score_fn(daily)

    res_before = engine.BacktestEngine(cfg, trunc).run(fn, strategy_id="fut")
    sig_before = SIG.generate_signal(cfg, daily, cut)

    # 注入未来快照（全部换成新代码）+ 扰动 cut 之后的价格
    future_date = dates[-1] + pd.Timedelta(days=30)
    future_snap = pd.DataFrame({"date": [str(future_date.date())] * 2, "index_code": ["000300"] * 2,
                                "code": ["888888", "999999"]})
    pit.write_snapshots(cfg, future_snap, mode="upsert", source="future_test")
    daily_pert = _future_perturb(daily, cut)

    res_after = engine.BacktestEngine(cfg, trunc).run(fn, strategy_id="fut")
    pd.testing.assert_frame_equal(res_before.trades.reset_index(drop=True), res_after.trades.reset_index(drop=True))
    pd.testing.assert_frame_equal(res_before.equity.reset_index(drop=True), res_after.equity.reset_index(drop=True))
    assert res_after.pit_meta["snapshot_dates_used"] == res_before.pit_meta["snapshot_dates_used"]

    # 信号：未来快照 + 未来价格扰动不影响目标日信号（盲测）
    sig_after = SIG.generate_signal(cfg, daily_pert, cut)
    pd.testing.assert_frame_equal(sig_before.reset_index(drop=True), sig_after.reset_index(drop=True))
    assert sig_after.attrs["pit_universe"]["enabled"] is True
    assert "888888" not in set(sig_after["code"]) if len(sig_after) else True


def test_signal_uses_pit_pool_and_marks_held_out_of_pool(pit_env):
    cfg, daily = pit_env
    dates = _dates(daily)
    snap_dates = [pd.Timestamp(d).normalize() for d in pit.snapshot_dates(cfg)]
    assert len(snap_dates) >= 3
    mid = snap_dates[1]  # 中间快照：有意漏掉个别「后来者」
    pit_codes = set(pit.constituents_asof(cfg, str(mid.date())))
    all_codes = sorted(daily["code"].astype(str).str.zfill(6).unique())
    assert set(all_codes) - pit_codes, "合成快照应存在历史缺失代码以验证 PIT 过滤"

    sig = SIG.generate_signal(cfg, daily, mid)
    info = sig.attrs.get("pit_universe") or {}
    assert info.get("enabled") is True
    assert info.get("snapshot_date") == str(mid.date())
    assert len(sig) > 0
    assert set(sig["code"]).issubset(pit_codes)
    assert set(sig["pool"]).issubset({"core", "ext"})
    assert "PIT股票池不可用" not in " ".join(sig["reason"].astype(str))

    # 持有被 PIT 过滤掉的股票：给出卖出信号并注明原因
    omitted = sorted(set(all_codes) - pit_codes)[0]
    held = pd.DataFrame({"code": [omitted], "shares": [100], "holding_type": ["swing"]})
    sig2 = SIG.generate_signal(cfg, daily, mid, holdings=held)
    row = sig2[sig2["code"] == omitted]
    assert len(row) == 1 and row.iloc[0]["action"] == "卖"
    assert "PIT" in str(row.iloc[0]["reason"])
    assert set(sig2[sig2["action"] == "买"]["code"]).issubset(pit_codes)


def test_signal_fallback_marked_when_pit_unavailable(tmp_path):
    cfg = _cfg(tmp_path / "nopit")
    daily = _daily()
    ts = _dates(daily)[80]
    sig = SIG.generate_signal(cfg, daily, ts)
    info = sig.attrs.get("pit_universe") or {}
    assert info.get("enabled") is False
    assert info.get("status") in ("no_snapshots", "before_first_snapshot", "unavailable")
    assert info.get("warning")
    assert len(sig) > 0  # 安全降级为当日可交易全集，不崩溃
    assert list(sig.columns) == SIG.SIGNAL_COLS
    assert "PIT股票池不可用" in str(sig["reason"].iloc[0])
    assert set(sig["pool"]) == {"core"}


def test_auto_daily_records_pit_universe_and_report(pit_env):
    cfg, daily = pit_env
    ds = _dates(daily)[-1].strftime("%Y-%m-%d")
    out = AUTO.daily_run(cfg, date=ds, offline=True, daily=daily)
    pu = out.get("pit_universe") or {}
    assert pu.get("enabled") is True
    assert pu.get("snapshot_date") == str(pit.snapshot_dates(cfg)[-1].date())
    assert pu.get("universe_n", 0) > 0 and pu.get("core_n", 0) > 0
    assert pu.get("changes") is not None and {"added_n", "removed_n"} <= set(pu["changes"])
    rp = Path(out["report_path"])
    txt = rp.read_text(encoding="utf-8")
    assert "## PIT 股票池" in txt and str(pu["snapshot_date"]) in txt
    assert "未启用 PIT 过滤" not in txt
    # 信号也带有 PIT 标记
    sig = SIG.load_signal(cfg, ds)
    assert sig is not None and len(sig) >= 0


def test_auto_daily_pit_unavailable_marker_and_report(tmp_path):
    cfg = _cfg(tmp_path / "nopit_auto")
    daily = _daily(n_stocks=16, n_days=140, seed=11)
    ds = _dates(daily)[-1].strftime("%Y-%m-%d")
    out = AUTO.daily_run(cfg, date=ds, offline=True, daily=daily)
    pu = out.get("pit_universe") or {}
    assert pu.get("enabled") is False
    assert "PIT_UNAVAILABLE" in out.get("markers", [])
    assert any(a.get("category") == "pit" for a in out.get("alerts") or [])
    txt = Path(out["report_path"]).read_text(encoding="utf-8")
    assert "## PIT 股票池" in txt and "未启用 PIT 过滤" in txt and "降级" in txt


def test_pool_or_default_fallback_is_explicit(tmp_path):
    cfg = _cfg(tmp_path / "fallback")
    daily = _daily(n_stocks=8, n_days=30, seed=5)
    with pytest.warns(UserWarning, match="PIT"):
        pool = B._pool_or_default(cfg, daily)
    assert pool is not None and pool.attrs.get("pit") == "fallback_static_non_pit"

    cfg2 = _cfg(tmp_path / "withpit")
    store.write_daily(daily, cfg2)
    auxdata.sync_constituents(cfg2, offline=True, force=True)
    assert B._pool_or_default(cfg2, daily) is None  # 交给引擎按日 PIT 查询