import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from liang.config import load_config  # noqa: E402
from liang.data import sources, store, sync  # noqa: E402


@pytest.fixture()
def cfg(tmp_path):
    c = load_config()
    c["_root"] = str(tmp_path)
    return c


def test_filter_core_stock_list():
    sl = pd.DataFrame({"code": ["600000", "000001", "300750", "688001"], "name": ["浦发", "平安", "宁德", "科创"]})
    cons = pd.DataFrame({"index_code": ["000300", "000300", "000905"], "code": ["600000", "000001", "300750"]})
    out = sync.filter_core_stock_list(sl, cons)
    assert list(out["code"]) == ["600000", "000001", "300750"]
    assert list(out["name"]) == ["浦发", "平安", "宁德"]
    # 成分中缺名称：补 code 作 name；带后缀/补零归一
    cons2 = pd.DataFrame({"code": ["sh600000", "1", "830000"]})
    out2 = sync.filter_core_stock_list(pd.DataFrame({"code": ["600000"], "name": ["浦发"]}), cons2)
    assert set(out2["code"]) == {"600000", "000001", "830000"}
    assert out2.loc[out2["code"] == "000001", "name"].iloc[0] == "000001"
    # 空成分 -> 空表
    assert sync.filter_core_stock_list(sl, pd.DataFrame(columns=["code"])).empty


def test_normalize_code_and_schema():
    assert store.normalize_code("sh600000") == "600000"
    assert store.normalize_code("000001.SZ") == "000001"
    assert store.normalize_code(1) == "000001"
    df = pd.DataFrame({"date": ["2024-01-02", "2024-01-02"], "code": ["sh600000", "600000"],
                       "open": [10, 10.1], "high": [11, 11], "low": [9, 9], "close": [10.5, 10.6]})
    out = store.normalize_daily(df)
    assert list(out.columns) == store.DAILY_COLUMNS
    assert len(out) == 1 and out.loc[0, "close"] == 10.6  # 重复保留最后一条
    assert out.loc[0, "adj_factor"] == 1.0 and bool(out.loc[0, "is_st"]) is False


def test_write_read_roundtrip_idempotent_and_filters(cfg):
    df = sources.make_synthetic_daily(n_stocks=6, n_days=300, seed=7)
    written = store.write_daily(df, cfg)
    assert set(written) == {2023, 2024}  # 300 个工作日从 2023-01-03 起，跨 2023->2024
    # 再次写入同一批数据：行数不变（幂等）
    n1 = len(store.read_daily(cfg))
    store.write_daily(df, cfg)
    n2 = len(store.read_daily(cfg))
    assert n1 == n2 == len(df)
    assert store.latest_date(cfg) == str(df["date"].max())[:10]
    d0, d1 = store.date_range(cfg)
    assert d0 == "2023-01-03" and d1 == str(df["date"].max())[:10]

    sub = store.read_daily(cfg, start="2023-06-01", end="2023-06-30", codes=[df["code"].iloc[0]])
    assert len(sub) > 0
    assert sub["code"].nunique() == 1
    assert sub["date"].min() >= pd.Timestamp("2023-06-01") and sub["date"].max() <= pd.Timestamp("2023-06-30")

    con = store.duck(cfg)
    n = con.execute("SELECT COUNT(*) FROM daily").fetchone()[0]
    con.close()
    assert n == n2


def test_year_partition(cfg):
    dates = pd.to_datetime(["2023-12-28", "2023-12-29", "2024-01-02", "2024-01-03"])
    df = pd.DataFrame({"date": dates, "code": "600000", "open": 10.0, "high": 10.5, "low": 9.8,
                       "close": 10.2, "pre_close": [10.0, 10.2, 10.2, 10.4],
                       "volume": 1e6, "amount": 1e7, "turnover": 0.01, "adj_factor": 1.0, "is_st": False})
    store.write_daily(df, cfg)
    files = [p.name for p in store.daily_files(cfg)]
    assert files == ["2023.parquet", "2024.parquet"]
    assert len(store.trade_dates(cfg, "2024-01-01", "2024-01-31")) == 2


def test_pre_close_filled_backward_only(cfg):
    df = pd.DataFrame({"date": pd.to_datetime(["2024-01-02", "2024-01-03"]), "code": "000001",
                       "open": [10.0, 10.3], "high": [10.5, 10.6], "low": [9.9, 10.0], "close": [10.2, 10.4]})
    out = store.normalize_daily(df)
    assert pd.isna(out.loc[0, "pre_close"])  # 第一日无前收，不伪造
    assert out.loc[1, "pre_close"] == 10.2


def test_synthetic_daily_invariants():
    df = sources.make_synthetic_daily(n_stocks=12, n_days=80, seed=1)
    assert len(df) == 12 * 80
    assert df["code"].nunique() == 12
    assert (df["high"] >= df[["open", "close"]].max(axis=1) - 1e-9).all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1) + 1e-9).all()
    assert (df["close"] > 0).all()
    assert df.groupby("code")["date"].nunique().eq(80).all()


def test_baostock_code_mapping():
    assert sources.to_bs_code("600000") == "sh.600000"
    assert sources.to_bs_code("000001") == "sz.000001"
    assert sources.to_bs_code("830000") == "bj.830000"


@pytest.mark.skipif(not os.environ.get("LIANG_LIVE"), reason="需 LIANG_LIVE=1 才跑真实网络抓取")
def test_live_akshare_smoke():
    df = sources.fetch_daily_ak("600000", "2024-01-02", "2024-01-31", with_adj=False)
    assert len(df) >= 15
    assert set(store.DAILY_COLUMNS) <= set(df.columns)
    idx = sources.fetch_index_daily_ak("000906", "2024-01-02", "2024-01-31")
    assert len(idx) >= 15 and idx["close"].gt(0).all()

def test_apply_adj_prices_scales_prices_idempotent_and_panel():
    from liang.data import store
    from liang.factors import expr
    df = pd.DataFrame({
        "date": ["2024-01-02", "2024-01-03"],
        "code": ["000001", "000001"],
        "open": [10.0, 8.0], "high": [11.0, 9.0], "low": [9.5, 7.5],
        "close": [10.5, 8.5], "pre_close": [10.0, 8.4],
        "volume": [1000.0, 1200.0], "amount": [1.0e4, 1.0e4],
        "turnover": [0.01, 0.02], "adj_factor": [1.0, 0.5], "is_st": [False, False],
    })
    out = store.apply_adj_prices(df)
    assert out.loc[1, "close"] == pytest.approx(4.25)
    assert out.loc[1, "open"] == pytest.approx(4.0)
    assert out.loc[1, "high"] == pytest.approx(4.5)
    assert out.loc[1, "low"] == pytest.approx(3.75)
    assert out.loc[1, "pre_close"] == pytest.approx(4.2)
    assert out.loc[1, "volume"] == 1200.0 and out.loc[1, "amount"] == 1.0e4
    assert (out["adj_factor"] == 1.0).all()
    out2 = store.apply_adj_prices(out)
    assert out2.loc[1, "close"] == pytest.approx(4.25)
    panel = expr.to_panel(df)
    assert panel["close"].iloc[-1, 0] == pytest.approx(4.25)
    assert df.loc[1, "close"] == pytest.approx(8.5)
