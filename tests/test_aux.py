import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from liang.config import load_config  # noqa: E402
from liang.data import auxdata as aux, sources, store  # noqa: E402


@pytest.fixture()
def cfg(tmp_path):
    c = load_config()
    c["_root"] = str(tmp_path)
    c["universe"]["ext"]["min_list_days"] = 5
    store.write_daily(sources.make_synthetic_daily(n_stocks=30, n_days=140, seed=11), c)
    return c


def test_ensure_aux_offline_builds_all_tables(cfg):
    res = aux.ensure_aux(cfg, offline=True, force=True)
    assert res["index_daily"] > 0
    idx = store.read_aux(cfg, "index_daily")
    assert set(aux.INDEX_LIST[:3]) <= set(idx["code"])
    assert (idx["close"] > 0).all()
    latest = store.latest_date(cfg)
    assert res["_latest"] == latest

    cons = store.read_aux(cfg, "index_constituents")
    assert set(cons["index_code"]) == {"000300", "000905"}
    codes = set(store.list_codes(cfg))
    c300 = set(aux.constituents_asof(cfg, latest, "000300"))
    c500 = set(aux.constituents_asof(cfg, latest, "000905"))
    assert c300 and c500 and c300.isdisjoint(c500) and (c300 | c500) <= codes

    status = store.read_aux(cfg, "daily_status")
    assert len(status) == len(codes)
    assert {"is_paused", "is_st", "is_limit_up", "is_limit_down", "days_listed"} <= set(status.columns)
    # 合成数据每天都有成交 -> 无停牌
    assert status["is_paused"].sum() == 0

    pf = store.read_aux(cfg, "pool_flags")
    assert set(pf["code"]) == codes
    assert pf["is_core"].any()
    assert (pf["is_core"] | pf["is_ext"]).sum() > pf["is_core"].sum() - 1
    assert not (pf["is_core"] & pf["is_ext"]).any()  # 核心池与补充池互斥
    ind = store.read_aux(cfg, "industry")
    assert set(ind["code"]) == codes


def test_limit_up_down_and_paused_detection(cfg):
    d = store.latest_date(cfg)
    daily = store.read_daily(cfg, end=d)
    cur = daily[daily["date"] == pd.Timestamp(d)].copy()
    c0 = cur["code"].iloc[0]
    # 人工构造：一只涨停、一只跌停、一只当日无数据（停牌）
    daily = daily[~((daily["date"] == pd.Timestamp(d)) & (daily["code"] == cur["code"].iloc[1]))]
    daily.loc[(daily["date"] == pd.Timestamp(d)) & (daily["code"] == c0), "close"] = (
        daily.loc[(daily["date"] == pd.Timestamp(d)) & (daily["code"] == c0), "pre_close"].iloc[0] * 1.10)
    c2 = cur["code"].iloc[2]
    daily.loc[(daily["date"] == pd.Timestamp(d)) & (daily["code"] == c2), "close"] = (
        daily.loc[(daily["date"] == pd.Timestamp(d)) & (daily["code"] == c2), "pre_close"].iloc[0] * 0.90)
    st = aux.compute_daily_status(cfg, d, daily=daily)
    row0 = st[st["code"] == c0].iloc[0]
    row2 = st[st["code"] == c2].iloc[0]
    row1 = st[st["code"] == cur["code"].iloc[1]].iloc[0]
    assert bool(row0["is_limit_up"]) and not bool(row0["is_limit_down"])
    assert bool(row2["is_limit_down"]) and not bool(row2["is_limit_up"])
    assert bool(row1["is_paused"])


def test_constituents_asof_no_lookahead(cfg):
    cons = aux.sync_constituents(cfg, offline=True, force=True)
    later = cons.copy()
    later["date"] = pd.Timestamp(store.latest_date(cfg)) + pd.Timedelta(days=30)
    later["code"] = ["999999"] * len(later)
    store.write_aux(cfg, "index_constituents", pd.concat([cons, later], ignore_index=True))
    latest = store.latest_date(cfg)
    got = aux.constituents_asof(cfg, latest)
    assert "999999" not in got  # 未来快照不可见
    assert set(got) == set(cons["code"])


def test_get_universe_excludes_st_and_paused(cfg):
    aux.ensure_aux(cfg, offline=True, force=True)
    latest = store.latest_date(cfg)
    u = aux.get_universe(cfg, latest)
    assert len(u) > 0
    assert u["is_core"].any()
    assert not u["is_st"].any() and not u["is_paused"].any()


def test_get_index_daily_returns_000906(cfg):
    aux.ensure_aux(cfg, offline=True, force=True)
    idx = aux.get_index_daily(cfg, "000906")
    assert len(idx) > 50 and idx["code"].iloc[0] == "000906"
    assert idx["close"].pct_change().abs().max() < 0.2