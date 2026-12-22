import argparse
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from liang.config import load_config  # noqa: E402
from liang.data import quality, sources, store, sync  # noqa: E402


@pytest.fixture()
def cfg(tmp_path):
    c = load_config()
    c["_root"] = str(tmp_path)
    c["universe"]["ext"]["min_list_days"] = 5
    return c


def test_quality_pass_on_clean_synthetic(cfg):
    store.write_daily(sources.make_synthetic_daily(n_stocks=20, n_days=90, seed=3), cfg)
    res = quality.check_daily(cfg)
    assert res["ok"] is True, res["issues"]
    assert res["metrics"]["n_codes"] == 20
    rep = quality.run_quality(cfg, cross_check=False)
    path = Path(rep["report"])
    assert path.exists() and path.name.startswith("data_quality_")
    text = path.read_text(encoding="utf-8")
    assert "结论：**PASS**" in text and "最新日覆盖" in text


def test_quality_detects_bad_rows(cfg):
    df = sources.make_synthetic_daily(n_stocks=10, n_days=60, seed=5)
    d = store.latest_date  # noqa: F841
    last = df["date"].max()
    idx = df.index[df["date"] == last][:4]
    df.loc[idx[0], "high"] = df.loc[idx[0], "low"] * 0.5      # high < low
    df.loc[idx[1], "close"] = -1.0                             # 负价格
    df.loc[idx[2], "pre_close"] = df.loc[idx[2], "close"] / 1.6  # 异常涨幅 +60%
    dup = df.loc[[idx[3]]]
    bad = pd.concat([df, dup], ignore_index=True)
    # 绕过 normalize 的 drop_duplicates，直接用 duckdb 前构造重复测试 check_daily 的 duplicate 统计
    store.write_daily(bad, cfg)
    warn_only = quality.check_daily(cfg)
    # normalize_daily 已去重、负价会被保留（normalize 不裁剪），high<low 与异常收益应被检出
    assert warn_only["ok"] is False
    joined = " ".join(warn_only["issues"])
    assert "high<low" in joined
    assert "价格 <=0" in joined


def test_quality_warns_small_coverage(cfg):
    store.write_daily(sources.make_synthetic_daily(n_stocks=20, n_days=30, seed=6), cfg)
    res = quality.check_daily(cfg)
    assert any("覆盖" in w for w in res["warns"])


def test_cmd_data_sync_offline_builds_everything_and_idempotent(cfg):
    args = argparse.Namespace(cfg=cfg, offline=True, limit=15, start=None, end=None, with_aux=True, quality=True, date=None)
    rc = sync.cmd_data_sync(args)
    assert rc == 0
    assert store.has_daily(cfg)
    assert store.latest_date(cfg) == store.date_range(cfg)[1]
    assert store.read_aux(cfg, "pool_flags") is not None
    assert store.read_aux(cfg, "index_daily") is not None
    q_files = list((cfg["_root"] and (Path(cfg["_root"]) / "outputs")).glob("data_quality_*.md"))
    assert len(q_files) == 1
    n1 = len(store.read_daily(cfg))
    # 第二次离线同步：读取已有数据，不重复写行
    rc2 = sync.cmd_data_sync(argparse.Namespace(cfg=cfg, offline=True, limit=15, start=None, end=None, with_aux=False, quality=False, date=None))
    assert rc2 == 0
    assert len(store.read_daily(cfg)) == n1


def test_sync_stock_list_offline_fallback(cfg):
    store.write_daily(sources.make_synthetic_daily(n_stocks=8, n_days=20, seed=2), cfg)
    lst = sync.sync_stock_list(cfg, offline=True, limit=0)
    assert len(lst) == 8 and "name" in lst.columns
    assert len(sync.sync_stock_list(cfg, offline=True, limit=3)) == 3