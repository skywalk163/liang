"""真实 PIT 成分快照导入、来源追踪与在线补齐测试（T-1282）。

全部使用临时目录/合成日线，快速、离线、纯虚拟研究。
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from liang.config import load_config  # noqa: E402
from liang.data import auxdata, pit, sources, store, sync  # noqa: E402


@pytest.fixture()
def cfg(tmp_path):
    c = load_config()
    c["_root"] = str(tmp_path)
    c["universe"]["ext"]["min_list_days"] = 5
    store.write_daily(sources.make_synthetic_daily(n_stocks=12, n_days=90, seed=5), c)
    return c


def _write_csv(path: Path, rows) -> Path:
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_import_csv_normalizes_tracks_source_and_json_summary(cfg, tmp_path):
    csv = _write_csv(tmp_path / "snap.csv", [
        {"date": "2024-01-02T00:00:00+08:00", "index_code": "300", "code": "sh600000"},
        {"date": "2024-01-02", "index_code": "000300", "code": "1"},
        {"date": "2024-01-02", "index_code": "000905", "code": "000002.SZ"},
        {"date": "2024-02-01", "index_code": "000300", "code": "600000"},
    ])
    summary = pit.import_snapshots(cfg, csv, source="manual")
    # 摘要可 JSON 序列化且字段齐全
    text = json.dumps(summary, ensure_ascii=False)
    assert "2024-01-02" in text and "manual" in text
    assert summary["source"] == "manual" and summary["real"] is True
    assert summary["n_rows"] == 4
    assert summary["dates"] == ["2024-01-02", "2024-02-01"]
    assert summary["index_codes"] == ["000300", "000905"]
    assert summary["n_periods"] == 3

    snap = pit.read_snapshots(cfg)
    assert set(snap["code"]) == {"600000", "000001", "000002"}
    d1 = snap[snap["date"] == pd.Timestamp("2024-01-02")]
    assert set(d1[d1["index_code"] == "000300"]["code"]) == {"600000", "000001"}
    assert pd.Timestamp("2024-01-02") == d1["date"].iloc[0]
    # date 去时区归一（tz-naive datetime64）
    assert not isinstance(snap["date"].dtype, pd.DatetimeTZDtype)

    ss = pit.snapshot_sources(cfg)
    assert ss["ok"] is True and ss["has_real"] is True and ss["synthetic_only"] is False
    assert ss["n_periods"] == 3 and ss["by_source"] == {"manual": 3}
    assert all(p["real"] and not p["synthetic"] for p in ss["periods"])
    json.dumps(ss, ensure_ascii=False)


def test_parquet_import_idempotent_and_keeps_other_periods(cfg, tmp_path):
    pq = tmp_path / "snap.parquet"
    pd.DataFrame([
        {"date": "2024-03-01", "index_code": "000300", "code": "000003"},
        {"date": "2024-03-01", "index_code": "000905", "code": "000004"},
    ]).to_parquet(pq, index=False)
    s1 = pit.import_snapshots(cfg, pq, source="real")
    s2 = pit.import_snapshots(cfg, pq, source="real")  # 幂等
    assert s1["n_total_rows"] == s2["n_total_rows"] == 2
    assert pit.read_snapshots(cfg).shape[0] == 2

    # 导入另一期/另一指数：保留既有期
    extra = _write_csv(tmp_path / "extra.csv", [
        {"date": "2024-01-05", "index_code": "000300", "code": "000005"},
    ])
    pit.import_snapshots(cfg, extra, source="manual")
    snap = pit.read_snapshots(cfg)
    assert snap["date"].nunique() == 2
    assert set(snap[snap["date"] == pd.Timestamp("2024-03-01")]["code"]) == {"000003", "000004"}
    assert set(snap[snap["date"] == pd.Timestamp("2024-01-05")]["code"]) == {"000005"}

    # 同 (date,index_code) 再导入：只替换该期该指数，其它指数保留
    repl = _write_csv(tmp_path / "repl.csv", [
        {"date": "2024-03-01", "index_code": "000300", "code": "000006"},
    ])
    pit.import_snapshots(cfg, repl, source="manual")
    snap2 = pit.read_snapshots(cfg)
    m = snap2[(snap2["date"] == pd.Timestamp("2024-03-01")) & (snap2["index_code"] == "000300")]
    assert list(m["code"]) == ["000006"]
    m2 = snap2[(snap2["date"] == pd.Timestamp("2024-03-01")) & (snap2["index_code"] == "000905")]
    assert list(m2["code"]) == ["000004"]

    by_key = {(p["date"], p["index_code"]): p["source"] for p in pit.snapshot_sources(cfg)["periods"]}
    assert by_key[("2024-03-01", "000300")] == "manual"
    assert by_key[("2024-03-01", "000905")] == "real"
    assert by_key[("2024-01-05", "000300")] == "manual"


def test_import_errors_are_explicit_value_errors(cfg, tmp_path):
    with pytest.raises(ValueError, match="不存在"):
        pit.import_snapshots(cfg, tmp_path / "missing.csv")

    empty = tmp_path / "empty.csv"
    empty.write_text("date,index_code,code\n", encoding="utf-8")
    with pytest.raises(ValueError, match="为空"):
        pit.import_snapshots(cfg, empty)

    missing_col = _write_csv(tmp_path / "nocol.csv", [{"date": "2024-01-02", "code": "000001"}])
    with pytest.raises(ValueError, match="缺少必需列"):
        pit.import_snapshots(cfg, missing_col)

    bad_rows = _write_csv(tmp_path / "bad.csv", [
        {"date": "not-a-date", "index_code": "000300", "code": "000001"},
        {"date": None, "index_code": "000300", "code": None},
    ])
    with pytest.raises(ValueError, match="没有有效行"):
        pit.import_snapshots(cfg, bad_rows)

    txt = tmp_path / "snap.txt"
    txt.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="不支持的文件格式"):
        pit.import_snapshots(cfg, txt)

    # 错误不落盘
    assert len(pit.read_snapshots(cfg)) == 0


def test_synthetic_write_cannot_overwrite_real_snapshots(cfg):
    real = pd.DataFrame({
        "date": ["2024-02-01", "2024-02-01"],
        "index_code": ["000300", "000300"],
        "code": ["000007", "000008"],
    })
    pit.write_snapshots(cfg, real, mode="upsert", source="manual")

    # upsert synthetic：同 key 被保护，其它 key 正常追加
    syn = pd.DataFrame([
        {"date": "2024-02-01", "index_code": "000300", "code": "999999"},
        {"date": "2024-02-01", "index_code": "000905", "code": "000009"},
        {"date": "2024-01-02", "index_code": "000300", "code": "000010"},
    ])
    out = pit.write_snapshots(cfg, syn, mode="upsert", source="synthetic")
    kept = out[(out["date"] == pd.Timestamp("2024-02-01")) & (out["index_code"] == "000300")]
    assert set(kept["code"]) == {"000007", "000008"}
    assert "999999" not in set(out["code"])
    assert "000009" in set(out["code"]) and "000010" in set(out["code"])
    src_map = {(p["date"], p["index_code"]): p["source"] for p in pit.snapshot_sources(cfg)["periods"]}
    assert src_map[("2024-02-01", "000300")] == "manual"
    assert src_map[("2024-02-01", "000905")] == "synthetic"
    assert src_map[("2024-01-02", "000300")] == "synthetic"

    # replace synthetic：真实期保留，合成期按新表重建
    rebuilt = pit.write_snapshots(cfg, pd.DataFrame([
        {"date": "2024-04-01", "index_code": "000300", "code": "000011"},
    ]), mode="replace", source="synthetic")
    assert set(rebuilt[rebuilt["date"] == pd.Timestamp("2024-02-01")]["code"]) == {"000007", "000008"}
    assert set(rebuilt[rebuilt["date"] == pd.Timestamp("2024-04-01")]["code"]) == {"000011"}
    assert pd.Timestamp("2024-01-02") not in set(rebuilt["date"])

    # 显式真实导入可替换真实期
    pit.write_snapshots(cfg, pd.DataFrame({
        "date": ["2024-02-01"], "index_code": ["000300"], "code": ["000012"],
    }), mode="upsert", source="real")
    cur = pit.read_snapshots(cfg)
    cur = cur[(cur["date"] == pd.Timestamp("2024-02-01")) & (cur["index_code"] == "000300")]
    assert set(cur["code"]) == {"000012"}


def test_online_sync_appends_real_after_synthetic_and_keeps_history(cfg, monkeypatch):
    auxdata.sync_constituents(cfg, offline=True, force=True)
    before = pit.read_snapshots(cfg)
    assert pit.snapshot_sources(cfg)["synthetic_only"] is True
    n_dates_before = before["date"].nunique()

    def fake_fetch(idx):
        return pd.DataFrame({"code": ["600000", "000001"] if idx == "000300" else ["000002"]})

    monkeypatch.setattr(auxdata, "fetch_constituents_ak", fake_fetch)
    out = auxdata.sync_constituents(cfg, offline=False)
    today = pd.Timestamp.today().normalize()
    assert today in set(out["date"])
    # 历史合成期全部保留
    assert set(before["date"]) <= set(out["date"])
    assert out["date"].nunique() == n_dates_before + (0 if today in set(before["date"]) else 1)

    ss = pit.snapshot_sources(cfg)
    by_date_src = {}
    for p in ss["periods"]:
        by_date_src.setdefault(p["date"], set()).add(p["source"])
    assert by_date_src[str(today.date())] == {"akshare"}
    # 旧合成期仍标注 synthetic（真实不被冒充，合成不被改标）
    old_dates = {str(pd.Timestamp(d).date()) for d in set(before["date"])} - {str(today.date())}
    for d in old_dates:
        assert by_date_src[d] == {"synthetic"}
    assert ss["has_real"] is True and ss["has_synthetic"] is True
    assert ss["synthetic_only"] is False
    # 真实抓取日写入最新一期，PIT 查询今日得到真实成分
    assert set(pit.constituents_asof(cfg, str(today.date()), "000300")) == {"600000", "000001"}


def test_online_failure_keeps_existing_without_synthetic_overwrite(cfg, monkeypatch):
    # 先写真实历史快照，再让联网抓取失败
    pit.import_snapshots(cfg, _write_csv(tmp_path := Path(str(store.aux_dir(cfg).parent.parent / "manual.csv")), [
        {"date": "2024-01-02", "index_code": "000300", "code": "000001"},
    ]), source="manual")
    before = pit.read_snapshots(cfg)

    def boom(idx):
        raise RuntimeError("network down")

    monkeypatch.setattr(auxdata, "fetch_constituents_ak", boom)
    out = auxdata.sync_constituents(cfg, offline=False)
    assert out.equals(before)
    assert set(pit.read_snapshots(cfg)["code"]) == {"000001"}
    src_map = {(p["date"], p["index_code"]): p["source"] for p in pit.snapshot_sources(cfg)["periods"]}
    assert src_map[("2024-01-02", "000300")] == "manual"


def test_offline_force_does_not_overwrite_real_dates(cfg):
    auxdata.sync_constituents(cfg, offline=True, force=True)
    dates = [str(d.date()) for d in pit.snapshot_dates(cfg)]
    assert len(dates) == 3
    first_date = dates[0]
    # 把首期 000300 标成真实人工导入（覆盖合成写入 → 真实允许）
    pit.import_snapshots(cfg, _write_csv(Path(str(store.aux_dir(cfg).parent.parent / "real_first.csv")), [
        {"date": first_date, "index_code": "000300", "code": "600000"},
    ]), source="manual")
    real_before = pit.read_snapshots(cfg)
    real_rows = real_before[(real_before["date"] == pd.Timestamp(first_date)) &
                            (real_before["index_code"] == "000300")]
    assert list(real_rows["code"]) == ["600000"]

    # 离线 force 重建：真实期不被 synthetic 覆盖
    out = auxdata.sync_constituents(cfg, offline=True, force=True)
    after = out[(out["date"] == pd.Timestamp(first_date)) & (out["index_code"] == "000300")]
    assert list(after["code"]) == ["600000"]
    src_map = {(p["date"], p["index_code"]): p["source"] for p in pit.snapshot_sources(cfg)["periods"]}
    assert src_map[(first_date, "000300")] == "manual"
    # 其它合成期仍是 synthetic
    assert src_map[(dates[1], "000300")] == "synthetic"


def test_cli_pit_import_handler_and_parser(cfg, tmp_path, capsys):
    csv = _write_csv(tmp_path / "cli.csv", [
        {"date": "2024-05-06", "index_code": "000300", "code": "600000"},
    ])
    rc = sync.cmd_data_pit_import(argparse.Namespace(cfg=cfg, file=str(csv), source="manual", json=True))
    out = capsys.readouterr().out
    assert rc == 0
    assert "PIT 快照导入完成" in out and "manual" in out
    assert set(pit.read_snapshots(cfg)["code"]) == {"600000"}
    payload = json.loads(out[out.index("{"):])
    assert payload["n_rows"] == 1 and payload["dates"] == ["2024-05-06"]

    # 文件错误 → 非 0
    rc_bad = sync.cmd_data_pit_import(argparse.Namespace(cfg=cfg, file=str(tmp_path / "nope.csv"), source="manual", json=False))
    assert rc_bad != 0

    # CLI 解析：data pit-import 参数与 data --help
    from liang.cli import build_parser
    args = build_parser().parse_args(["data", "pit-import", "--file", str(csv), "--source", "manual"])
    assert args.action == "pit-import" and args.file == str(csv) and args.source == "manual"