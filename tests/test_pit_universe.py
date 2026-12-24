"""PIT 历史成分快照与幸存者偏差审计测试（T-1254）。

全部使用临时目录/合成数据，快速、离线、纯虚拟研究。
"""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from liang.config import load_config  # noqa: E402
from liang.data import auxdata, pit, sources, store  # noqa: E402


@pytest.fixture()
def cfg(tmp_path):
    c = load_config()
    c["_root"] = str(tmp_path)
    c["universe"]["ext"]["min_list_days"] = 5
    store.write_daily(sources.make_synthetic_daily(n_stocks=12, n_days=90, seed=3), c)
    return c


def _manual_snapshots() -> pd.DataFrame:
    d1, d2, d3 = "2024-01-02", "2024-02-01", "2024-03-01"
    rows = []
    for d, c300, c500 in [
        (d1, ["000001", "000002", "000003"], ["000004", "000005"]),
        (d2, ["000002", "000003", "000004"], ["000005", "000006"]),
        (d3, ["000003", "000004", "000006"], ["000001", "000002"]),
    ]:
        for c in c300:
            rows.append({"date": d, "index_code": "000300", "code": c})
        for c in c500:
            rows.append({"date": d, "index_code": "000905", "code": c})
    return pd.DataFrame(rows)


def test_normalize_upsert_idempotent_and_keep_history(cfg):
    # 规范化：sh 前缀 / 整数 / 日期字符串
    raw = pd.DataFrame({
        "date": ["2024-01-02", "2024-01-02"],
        "index_code": ["300", "000905"],
        "code": ["sh600000", 1],
    })
    norm = pit.normalize_snapshots(raw)
    assert list(norm.columns) == pit.SNAPSHOT_COLUMNS
    assert set(norm["code"]) == {"600000", "000001"}
    assert set(norm["index_code"]) == {"000300", "000905"}
    assert pd.api.types.is_datetime64_any_dtype(norm["date"])

    snaps = _manual_snapshots()
    out1 = pit.write_snapshots(cfg, snaps, mode="upsert", source="test")
    out2 = pit.write_snapshots(cfg, snaps, mode="upsert", source="test")
    assert len(out1) == len(out2) == len(snaps)
    assert pit.snapshot_dates(cfg) == [pd.Timestamp(d) for d in ("2024-01-02", "2024-02-01", "2024-03-01")]

    # 已有更新期之后再 upsert 更早日期：不删除其它历史快照
    extra = pd.DataFrame({"date": ["2023-12-01"], "index_code": ["000300"], "code": ["000009"]})
    out3 = pit.write_snapshots(cfg, extra, mode="upsert")
    assert len(pit.snapshot_dates(cfg)) == 4
    assert "000009" in set(out3[out3["date"] == pd.Timestamp("2023-12-01")]["code"])
    assert len(out3[out3["date"] == pd.Timestamp("2024-03-01")]) == 5  # 旧历史仍在

    # replace 才会整体重建
    rebuilt = pit.write_snapshots(cfg, snaps, mode="replace", source="test")
    assert len(rebuilt) == len(snaps)
    assert len(pit.snapshot_dates(cfg)) == 3


def test_strict_asof_excludes_future_and_warns_before_first(cfg):
    pit.write_snapshots(cfg, _manual_snapshots(), mode="replace", source="test")
    # 未来快照：代码 999999
    future = pd.DataFrame({"date": ["2024-04-01"], "index_code": ["000300"], "code": ["999999"]})
    pit.write_snapshots(cfg, future, mode="upsert")

    # 精确日期 & 中间日期：取 <= 目标日的最近一期
    got_d2 = pit.constituents_asof(cfg, "2024-02-01")
    assert set(got_d2) == {"000002", "000003", "000004", "000005", "000006"}
    got_mid = pit.constituents_asof(cfg, "2024-02-15")
    assert set(got_mid) == set(got_d2)
    assert "999999" not in got_d2 and "999999" not in got_mid

    # 分指数查询
    assert set(pit.constituents_asof(cfg, "2024-02-15", "000300")) == {"000002", "000003", "000004"}
    assert set(pit.constituents_asof(cfg, "2024-02-15", "000905")) == {"000005", "000006"}

    # 首个快照前：返回空 + 显式 warning，不伪造历史成员
    with pytest.warns(UserWarning, match="早于首个成分快照"):
        before = pit.constituents_asof(cfg, "2023-12-15")
    assert before == []
    detail = pit.query_constituents(cfg, "2023-12-15")
    assert detail["status"] == "before_first_snapshot" and detail["codes"] == []
    assert "warning" in detail and detail["warning"]

    # 非严格兼容模式明确标注回退（含未来信息）
    with pytest.warns(UserWarning, match="非严格"):
        loose = pit.constituents_asof(cfg, "2023-12-15", strict=False)
    assert "999999" in loose
    assert pit.query_constituents(cfg, "2023-12-15", strict=False)["status"] == "non_strict_latest_fallback"


def test_universe_asof_and_snapshot_changes(cfg):
    pit.write_snapshots(cfg, _manual_snapshots(), mode="replace", source="test")
    uni = pit.universe_asof(cfg, "2024-02-15")
    assert list(uni.columns) == ["snapshot_date", "index_code", "code"]
    assert set(uni["code"]) == {"000002", "000003", "000004", "000005", "000006"}
    assert (uni["snapshot_date"] == pd.Timestamp("2024-02-01")).all()
    assert uni[uni["index_code"] == "000300"]["code"].tolist() == ["000002", "000003", "000004"]

    # 全市场并集：d1={1,2,3,4,5} -> d2={2,3,4,5,6}
    ch = pit.snapshot_changes(cfg, "2024-01-02", "2024-02-01")
    assert ch["status"] == "ok"
    assert ch["added"] == ["000006"]
    assert ch["removed"] == ["000001"]
    assert ch["kept"] == ["000002", "000003", "000004", "000005"]
    assert ch["added_n"] == 1 and ch["removed_n"] == 1 and ch["kept_n"] == 4
    assert ch["turnover"] == pytest.approx(2 / 5)
    json.dumps(ch)

    # 分指数：000300 d1={1,2,3} -> d2={2,3,4}
    ch300 = pit.snapshot_changes(cfg, "2024-01-02", "2024-02-01", index_code="000300")
    assert ch300["added"] == ["000004"] and ch300["removed"] == ["000001"]
    assert ch300["kept"] == ["000002", "000003"]
    assert ch300["turnover"] == pytest.approx(2 / 3)

    hist = pit.snapshot_change_history(cfg)
    assert len(hist) == 2 and all(h["status"] == "ok" for h in hist)

    # 缺快照日期：明确 insufficient，不编造
    bad = pit.snapshot_changes(cfg, "2023-01-01", "2024-02-01")
    assert bad["status"] == "insufficient_snapshots" and bad["warning"]


def test_offline_sync_builds_multi_snapshot_and_pit_pool_flags(cfg):
    cons = auxdata.sync_constituents(cfg, offline=True, force=True)
    dates = pit.snapshot_dates(cfg)
    assert len(dates) >= 2 and len(dates) == 3  # 起点 / 中间 / 最新
    meta = store.read_aux(cfg, "index_constituents_meta")
    assert meta is not None and str(meta["source"].iloc[0]) == "synthetic"
    assert cons["date"].nunique() == 3

    # PIT 查询不同日期得到不同核心池
    first, mid, latest = [str(d.date()) for d in dates]
    u_first = set(pit.constituents_asof(cfg, first))
    u_mid = set(pit.constituents_asof(cfg, mid))
    u_latest = set(pit.constituents_asof(cfg, latest))
    assert u_first != u_latest and u_mid != u_latest
    assert set(store.list_codes(cfg)) == u_latest  # 最新一期覆盖全样本
    assert len(u_first) < len(u_latest)

    # compute_pool_flags 按目标日快照取核心池
    pf_first = auxdata.compute_pool_flags(cfg, first)
    pf_latest = auxdata.compute_pool_flags(cfg, latest)
    core_first = set(pf_first[pf_first["is_core"]]["code"])
    core_latest = set(pf_latest[pf_latest["is_core"]]["code"])
    assert core_first == u_first and core_latest == u_latest
    assert core_first != core_latest

    # 目标日早于首个快照：返回空并显式告警，不伪造历史成员
    with pytest.warns(UserWarning, match="早于首个成分快照"):
        assert auxdata.constituents_asof(cfg, "2020-01-01") == []
    pf_before = auxdata.compute_pool_flags(cfg, "2020-01-01")
    assert pf_before.empty or pf_before["is_core"].sum() == 0
    # 落在日线区间内但早于首个快照：核心池为空
    first_ts = pd.Timestamp(first)
    before_in_range = str((first_ts - pd.Timedelta(days=1)).date())
    if before_in_range >= store.date_range(cfg)[0]:
        with pytest.warns(UserWarning, match="早于首个成分快照"):
            pf_b_i = auxdata.compute_pool_flags(cfg, before_in_range)
        assert pf_b_i["is_core"].sum() == 0


def test_survivorship_bias_audit_detects_difference_and_serializable(cfg):
    auxdata.sync_constituents(cfg, offline=True, force=True)
    report = pit.survivorship_bias_audit(cfg, lookback=5)
    assert report["ok"] is True
    assert report["summary"]["survivorship_detected"] is True
    assert report["summary"]["latest_pool_n"] == 12
    periods = report["periods"]
    assert len(periods) == 3
    assert any(p["only_fixed_n"] > 0 for p in periods)
    assert any(p["overlap_ratio"] < 1.0 for p in periods)
    # 结构化结果可 JSON 序列化
    text = json.dumps(report, ensure_ascii=False)
    assert "survivorship_detected" in text
    md = pit.render_audit_markdown(report)
    assert "幸存者偏差" in md and "结论" in md and "快照日" in md


def test_audit_single_snapshot_warns_not_fabricate(cfg):
    snap = pd.DataFrame({"date": ["2024-01-02"] * 2, "index_code": ["000300"] * 2, "code": ["000001", "000002"]})
    pit.write_snapshots(cfg, snap, mode="replace", source="test")
    report = pit.survivorship_bias_audit(cfg)
    assert report["ok"] is False
    assert report["status"] == "single_snapshot"
    assert report["warnings"] and "单一" in report["warnings"][0]
    assert report["periods"] == []
    assert report["conclusion"]
    json.dumps(report, ensure_ascii=False)
    assert "单快照" in pit.render_audit_markdown(report)


def test_empty_and_bad_data_are_safe(cfg):
    # 没有任何快照
    assert pit.normalize_snapshots(None).empty
    assert pit.normalize_snapshots(pd.DataFrame({"foo": [1]})).empty
    assert pit.normalize_snapshots(pd.DataFrame({"date": [None], "index_code": ["000300"], "code": ["1"]})).empty
    res = pit.query_constituents(cfg, "2024-01-02")
    assert res["status"] == "no_snapshots" and res["codes"] == []
    uni = pit.universe_asof(cfg, "2024-01-02", warn=False)
    assert uni.empty and list(uni.columns) == ["snapshot_date", "index_code", "code"]
    assert pit.constituents_asof(cfg, "2024-01-02", warn=False) == []

    # 无快照时审计不崩、不编结论
    rep = pit.survivorship_bias_audit(cfg)
    assert rep["ok"] is False and rep["status"] == "no_snapshots" and rep["warnings"]
    # 单快照/历史为空时变更统计安全
    ch = pit.snapshot_changes(cfg, "2024-01-02", "2024-02-01")
    assert ch["status"] == "insufficient_snapshots"
    assert pit.snapshot_change_history(cfg) == []