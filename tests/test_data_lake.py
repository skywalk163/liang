"""T-1231：本地 Parquet 数据湖 manifest / 血缘 / 断点续跑单元测试。"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import duckdb
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang.data import lake  # noqa: E402


@pytest.fixture()
def lake_root(tmp_path: Path) -> Path:
    raw = tmp_path / "data" / "raw"
    (raw / "sub").mkdir(parents=True)
    alt = tmp_path / "data" / "alternative" / "local_sentiment" / "news"
    alt.mkdir(parents=True)

    pd.DataFrame({
        "date": ["2024-01-02", "2024-01-03", "2024-01-04"],
        "code": ["600000", "600000", "000001"],
        "close": [10.0, 10.5, 20.0],
    }).to_csv(raw / "a.csv", index=False)

    pd.DataFrame({
        "date": ["2024-01-02", "2024-01-03"],
        "code": ["600519", "600519"],
        "value": [1.0, 2.0],
    }).to_parquet(raw / "sub" / "b.parquet", index=False)

    pd.DataFrame({
        "date": ["2024-01-02", "2024-01-03", "2024-01-04"],
        "available_date": ["2024-01-02", "2024-01-04", "2024-01-04"],
        "code": ["600000", "600000", "000001"],
        "feature": ["sentiment_score"] * 3,
        "value": [0.5, 0.6, 0.7],
        "source": ["news_sentiment"] * 3,
    }).to_csv(alt / "c.csv", index=False)
    return tmp_path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _by_path(m: dict) -> dict:
    return {e["path"]: e for e in m["files"]}


def test_build_manifest_records_lineage_fields(lake_root: Path):
    m = lake.build_manifest(root=lake_root, now="2026-01-01T00:00:00")
    assert m["version"] == lake.MANIFEST_VERSION
    assert len(m["files"]) == 3
    assert m["summary"] == {"total": 3, "pending": 3, "done": 0, "error": 0}
    assert m["root"] == str(lake_root.resolve())
    e = _by_path(m)

    a = e["data/raw/a.csv"]
    assert a["source"] == "raw"
    assert a["rows"] == 3 and "close" in a["columns"]
    assert a["sha256"] == _sha(lake_root / "data" / "raw" / "a.csv")
    assert a["size"] == (lake_root / "data" / "raw" / "a.csv").stat().st_size
    assert a["date_min"] == "2024-01-02" and a["date_max"] == "2024-01-04"
    assert a["available_date_min"] is None and a["available_date_max"] is None
    assert a["status"] == "pending" and a["error"] is None

    b = e["data/raw/sub/b.parquet"]
    assert b["source"] == "raw" and b["rows"] == 2
    assert b["date_min"] == "2024-01-02" and b["date_max"] == "2024-01-03"
    assert b["sha256"] == _sha(lake_root / "data" / "raw" / "sub" / "b.parquet")

    c = e["data/alternative/local_sentiment/news/c.csv"]
    assert c["source"] == "alternative" and c["rows"] == 3
    assert c["available_date_min"] == "2024-01-02"
    assert c["available_date_max"] == "2024-01-04"
    assert c["status"] == "pending"

    # 幂等：同输入重复构建，文件条目稳定（时间戳可变化）
    m2 = lake.build_manifest(root=lake_root, now="2026-01-01T00:00:00")
    assert [(x["path"], x["sha256"], x["rows"]) for x in m["files"]] == \
           [(x["path"], x["sha256"], x["rows"]) for x in m2["files"]]


def test_write_read_manifest_and_duckdb_readable(lake_root: Path):
    m = lake.build_manifest(root=lake_root)
    p = lake.write_manifest(m, cfg={"_root": str(lake_root)})
    expected = lake_root / "data" / "lake" / "manifest.json"
    assert p == expected and p.exists()
    pq = p.parent / "manifest_files.parquet"
    assert pq.exists()

    m2 = lake.read_manifest(cfg={"_root": str(lake_root)})
    assert m2["files"] == json.loads(p.read_text(encoding="utf-8"))["files"]
    assert len(m2["files"]) == 3
    assert m2["ingest_state"]["files"]["data/raw/a.csv"]["status"] == "pending"

    # DuckDB 可直接读取 parquet manifest 镜像
    con = duckdb.connect()
    cnt = con.execute(f"SELECT COUNT(*) FROM read_parquet('{pq.as_posix()}')").fetchone()[0]
    assert cnt == 3
    rows = con.execute(
        f"SELECT path, rows, sha256 FROM read_parquet('{pq.as_posix()}') ORDER BY path"
    ).fetchall()
    assert rows[0][0] == "data/alternative/local_sentiment/news/c.csv"
    assert {r[0] for r in rows} == {e["path"] for e in m["files"]}
    assert all(len(r[2]) == 64 for r in rows)
    con.close()

    # 不存在的 manifest：安全返回空结构
    empty = lake.read_manifest(cfg={"_root": str(lake_root / "nope")})
    assert empty["files"] == [] and lake.pending_files(empty) == []


def test_record_ingest_state_resume_idempotent_and_invalidation(lake_root: Path):
    m = lake.build_manifest(root=lake_root)
    first = "data/raw/a.csv"
    m1 = lake.record_ingest_state(
        first, "done", manifest=m, root=lake_root,
        target="lake/raw/a.parquet", note="ingested", now="2026-01-01T01:00:00")
    assert m["files"][0]["status"] == "pending"  # 入参不被污染（深拷贝）
    e1 = _by_path(m1)[first]
    assert e1["status"] == "done" and e1["target"] == "lake/raw/a.parquet"
    assert e1["ingested_at"].startswith("2026-01-01T01:00:00")
    assert m1["ingest_state"]["files"][first]["status"] == "done"
    assert set(lake.pending_files(m1)) == {
        "data/alternative/local_sentiment/news/c.csv", "data/raw/sub/b.parquet"}

    # 重跑 build_manifest（从已落盘 manifest 读回）：已完成文件保持 done
    m2 = lake.build_manifest(root=lake_root)
    assert _by_path(m2)[first]["status"] == "done"
    assert _by_path(m2)[first]["ingested_at"] == e1["ingested_at"]
    assert len(lake.pending_files(m2)) == 2
    # 继续续跑剩余文件
    for i, fp in enumerate(lake.pending_files(m2)):
        m2 = lake.record_ingest_state(fp, "done", manifest=m2, root=lake_root, now="2026-01-01T02:00:00")
    assert lake.pending_files(m2) == []
    assert m2["summary"] == {"total": 3, "pending": 0, "done": 3, "error": 0}
    # 全部完成后再重跑：幂等
    m3 = lake.build_manifest(root=lake_root)
    assert lake.pending_files(m3) == []
    assert all(e["status"] == "done" for e in m3["files"])

    # 修改源文件内容：sha256 变化 → 状态自动失效回 pending，并记录 previous_sha256/备注
    old_sha = _by_path(m3)[first]["sha256"]
    raw_a = lake_root / "data" / "raw" / "a.csv"
    with raw_a.open("a", encoding="utf-8") as fh:
        fh.write("2024-01-05,600000,11.0\n")
    m4 = lake.build_manifest(root=lake_root)
    e4 = _by_path(m4)[first]
    assert e4["sha256"] != old_sha
    assert e4["status"] == "pending"
    assert e4["previous_sha256"] == old_sha
    assert "失效" in e4["note"]
    assert first in lake.pending_files(m4)
    # 其它文件未变仍保持 done
    assert _by_path(m4)["data/raw/sub/b.parquet"]["status"] == "done"

    # 传入陈旧 sha256 拒绝标记 done（防止旧任务误写）
    with pytest.raises(ValueError):
        lake.record_ingest_state(first, "done", sha256=old_sha, manifest=m4, root=lake_root)
    # 传入正确 sha256 可恢复 done
    m5 = lake.record_ingest_state(first, "done", sha256=e4["sha256"], manifest=m4, root=lake_root)
    assert _by_path(m5)[first]["status"] == "done"
    assert lake.pending_files(m5) == []


def test_empty_corrupt_files_and_custom_dirs(tmp_path: Path):
    # 空根目录
    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    m0 = lake.build_manifest(root=empty_root)
    assert m0["files"] == [] and lake.pending_files(m0) == []
    lake.write_manifest(m0, root=empty_root, write_parquet=False)
    assert (empty_root / "data" / "lake" / "manifest.json").exists()

    # 损坏/空文件：安全登记，不抛异常
    bad_root = tmp_path / "bad"
    raw = bad_root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "corrupt.parquet").write_bytes(b"not a parquet")
    (raw / "zero.csv").write_bytes(b"")
    m1 = lake.build_manifest(root=bad_root)
    ents = _by_path(m1)
    bad = ents["data/raw/corrupt.parquet"]
    assert bad["status"] == "error" and bad["error"] is not None and bad["rows"] is None
    zero = ents["data/raw/zero.csv"]
    assert zero["rows"] == 0 and zero["error"] is None and zero["status"] == "pending"
    assert "data/raw/corrupt.parquet" in lake.pending_files(m1)

    # 自定义扫描目录与 source 标签
    custom = tmp_path / "custom"
    custom.mkdir()
    pd.DataFrame({"date": ["2024-02-01"], "code": ["600000"], "value": [1.0]}).to_csv(
        custom / "x.csv", index=False)
    m2 = lake.build_manifest(root=tmp_path / "bad", dirs={"my_source": custom})
    # root=bad 时 custom 为绝对路径，相对路径记录到 root 之外仍可被登记
    assert len(m2["files"]) == 1
    only = m2["files"][0]
    assert only["source"] == "my_source" and only["rows"] == 1
    assert "x.csv" in only["path"]
    # 新文件默认 pending，可登记 done
    m3 = lake.record_ingest_state(only["path"], "done", manifest=m2, root=tmp_path / "bad")
    assert lake.pending_files(m3) == []