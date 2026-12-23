"""本地 Parquet 数据湖最小 manifest：文件血缘 + 入库状态 + 断点续跑（JSON/Parquet）。

设计定位
--------
* 只写本地 ``data/lake/manifest.json``（以及同目录 ``manifest_files.parquet`` 镜像，
  可直接被 DuckDB ``read_parquet`` 读取）；**不改动既有行情同步主流程**；
* 扫描本地 CSV / Parquet / JSON / JSONL 原始与另类数据文件，登记：
  ``path, source, size, sha256, rows, columns, date_min/date_max,
  available_date_min/available_date_max, status, ingested_at, target, note, error``；
  这些字段即最小「行级血缘」（哪一文件、多少行、内容指纹、来源、日期覆盖区间）；
* 断点续跑：manifest 记录每个文件入库状态（``pending/done/failed/error``）；
  重跑 ``build_manifest`` 时若文件 sha256 未变则保留原 ``done`` 状态，文件变化则
  自动失效回 ``pending``（备注旧 sha256），配合 :func:`pending_files` 查询待处理项；
* 所有写入采用临时文件 + ``os.replace`` 原子替换，重复调用幂等（不会重复登记文件）；
* 纯本地工具，不联网、不造假数据、不删除任何原始文件。
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from datetime import datetime as _datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from .. import config as _config

MANIFEST_VERSION = 1
DEFAULT_EXTS = (".csv", ".parquet", ".json", ".jsonl", ".ndjson")

_DATE_CANDIDATES = ("date", "数据日期", "日期", "trade_date", "trade_dt", "day")
_AVAIL_CANDIDATES = ("available_date", "可用日期", "可得日期", "可获得日期",
                     "发布日期", "发布日", "release_date", "pub_date", "publish_date")

ENTRY_FIELDS = [
    "path", "source", "size", "sha256", "rows", "columns",
    "date_min", "date_max", "available_date_min", "available_date_max",
    "status", "ingested_at", "target", "note", "error", "previous_sha256",
]


def _now_iso(now: Any = None) -> str:
    if now is not None:
        try:
            return pd.Timestamp(now).isoformat()
        except (ValueError, TypeError):
            pass
    return _datetime.now().isoformat(timespec="seconds")


def _root_path(cfg: Any = None, root: str | Path | None = None) -> Path:
    if root is not None:
        return Path(root).expanduser().resolve()
    if isinstance(cfg, Mapping) and cfg.get("_root"):
        return Path(cfg["_root"]).expanduser().resolve()
    if cfg is not None and not isinstance(cfg, Mapping):
        return Path(cfg).expanduser().resolve()
    return _config.repo_root().resolve()


def manifest_path(cfg: Any = None, root: str | Path | None = None,
                  manifest_file: str | Path | None = None) -> Path:
    """manifest.json 路径：默认 ``<root>/data/lake/manifest.json``。"""
    if manifest_file is not None:
        return Path(manifest_file).expanduser()
    return _root_path(cfg, root) / "data" / "lake" / "manifest.json"


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """文件内容 sha256（分块读取，大文件友好）。"""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _read_table_any(path: Path) -> pd.DataFrame | None:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        try:
            return pd.read_csv(path, encoding="utf-8-sig")
        except UnicodeDecodeError:
            return pd.read_csv(path, encoding="gbk")
    if suffix in (".jsonl", ".ndjson"):
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        text = path.read_text(encoding="utf-8-sig")
        try:
            obj = json.loads(text)
        except ValueError:
            return pd.read_json(path, lines=True)
        if isinstance(obj, list):
            return pd.DataFrame(obj)
        if isinstance(obj, dict):
            for key in ("records", "data", "rows", "items"):
                if isinstance(obj.get(key), list):
                    return pd.DataFrame(obj[key])
            return pd.DataFrame(obj)
    return None


def _find_col(columns: Sequence[str], candidates: Sequence[str]) -> str | None:
    lower_map: dict[str, str] = {}
    for c in columns:
        lower_map.setdefault(str(c).strip().lower(), str(c))
    for cand in candidates:
        src = lower_map.get(cand.lower())
        if src is not None:
            return src
    return None


def _fmt_date(series: pd.Series) -> str | None:
    dt = pd.to_datetime(series, errors="coerce")
    dt = dt.dropna()
    if len(dt) == 0:
        return None
    return pd.Timestamp(dt.min()).strftime("%Y-%m-%d")


def _probe_file(path: Path) -> dict[str, Any]:
    """读取文件元数据：行数、列名、date / available_date 覆盖区间；损坏安全记录 error。"""
    info: dict[str, Any] = {
        "rows": None, "columns": None,
        "date_min": None, "date_max": None,
        "available_date_min": None, "available_date_max": None,
        "error": None,
    }
    try:
        if path.stat().st_size == 0:
            info["rows"] = 0
            info["columns"] = []
            return info
        df = _read_table_any(path)
        if df is None:
            return info
        info["rows"] = int(len(df))
        info["columns"] = [str(c) for c in df.columns]
        cols = list(info["columns"])
        dcol = _find_col(cols, _DATE_CANDIDATES)
        if dcol is not None:
            dt = pd.to_datetime(df[dcol], errors="coerce").dropna()
            if len(dt):
                info["date_min"] = pd.Timestamp(dt.min()).strftime("%Y-%m-%d")
                info["date_max"] = pd.Timestamp(dt.max()).strftime("%Y-%m-%d")
        acol = _find_col(cols, _AVAIL_CANDIDATES)
        if acol is not None:
            adt = pd.to_datetime(df[acol], errors="coerce").dropna()
            if len(adt):
                info["available_date_min"] = pd.Timestamp(adt.min()).strftime("%Y-%m-%d")
                info["available_date_max"] = pd.Timestamp(adt.max()).strftime("%Y-%m-%d")
    except Exception as exc:  # noqa: BLE001 损坏文件登记 error，不中断扫描
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def _rel_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        # 自定义目录在 root 之外：统一用 POSIX 风格绝对路径，保证跨平台可匹配
        return path.resolve().as_posix()


def _empty_manifest(root: Path | None = None) -> dict[str, Any]:
    return {
        "version": MANIFEST_VERSION,
        "generated_at": None,
        "root": str(root) if root is not None else None,
        "files": [],
        "ingest_state": {"updated_at": None, "files": {}},
        "summary": {"total": 0, "pending": 0, "done": 0, "error": 0},
    }


def _rebuild_ingest_state(manifest: dict[str, Any], updated_at: str | None = None) -> None:
    state_files: dict[str, dict[str, Any]] = {}
    counts = {"total": 0, "pending": 0, "done": 0, "error": 0}
    for e in manifest.get("files", []):
        status = str(e.get("status") or "pending")
        state_files[e["path"]] = {
            "sha256": e.get("sha256"),
            "status": status,
            "ingested_at": e.get("ingested_at"),
            "target": e.get("target"),
            "note": e.get("note"),
            "rows": e.get("rows"),
            "source": e.get("source"),
        }
        counts["total"] += 1
        if status == "done":
            counts["done"] += 1
        elif status in ("error", "failed"):
            counts["error"] += 1
        else:
            counts["pending"] += 1
    manifest["ingest_state"] = {"updated_at": updated_at, "files": state_files}
    manifest["summary"] = counts


def read_manifest(manifest_path: str | Path | None = None, cfg: Any = None,
                  root: str | Path | None = None) -> dict[str, Any]:
    """读取 manifest；不存在时返回空 manifest（不抛异常）。"""
    path = (Path(manifest_path).expanduser() if manifest_path is not None
            else (Path(cfg).expanduser() if isinstance(cfg, (str, Path)) and root is None and manifest_path is None
                  else globals()["manifest_path"](cfg=cfg, root=root)))
    if not path.exists():
        return _empty_manifest(_root_path(cfg, root) if (root is not None or cfg is not None) else None)
    try:
        m = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return _empty_manifest()
    if not isinstance(m, dict):
        return _empty_manifest()
    m.setdefault("version", MANIFEST_VERSION)
    m.setdefault("files", [])
    m.setdefault("ingest_state", {"updated_at": None, "files": {}})
    if "files" in m.get("ingest_state", {}) and not isinstance(m["ingest_state"]["files"], dict):
        m["ingest_state"]["files"] = {}
    if "summary" not in m:
        _rebuild_ingest_state(m, m["ingest_state"].get("updated_at"))
    return m


def write_manifest(manifest: dict[str, Any], manifest_path: str | Path | None = None,
                   cfg: Any = None, root: str | Path | None = None,
                   write_parquet: bool = True) -> Path:
    """原子写出 manifest.json（并默认写出 manifest_files.parquet 供 DuckDB 读取）。"""
    if manifest_path is not None and not isinstance(manifest_path, (str, Path)):
        # 兼容 write_manifest(manifest, cfg=...) 等关键字调用；纯位置路径仍优先
        pass
    if manifest_path is not None:
        path = Path(manifest_path).expanduser()
    elif root is not None or cfg is not None:
        path = globals()["manifest_path"](cfg=cfg, root=root)
    elif manifest.get("root"):
        path = Path(manifest["root"]) / "data" / "lake" / "manifest.json"
    else:
        path = globals()["manifest_path"]()
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, ensure_ascii=False, indent=2, default=str)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    if write_parquet:
        try:
            df = pd.DataFrame(manifest.get("files", []))
            if len(df) == 0:
                df = pd.DataFrame(columns=ENTRY_FIELDS)
            for c in ENTRY_FIELDS:
                if c not in df.columns:
                    df[c] = None
            df = df[ENTRY_FIELDS]
            pq = path.parent / "manifest_files.parquet"
            tmp_pq = path.parent / "manifest_files.parquet.tmp"
            df.to_parquet(tmp_pq, index=False)
            os.replace(tmp_pq, pq)
        except Exception:  # noqa: BLE001 parquet 镜像失败不影响 JSON manifest
            pass
    return path


def _make_entry(path: Path, root: Path, source: str) -> dict[str, Any]:
    rel = _rel_path(path, root)
    probe = _probe_file(path)
    entry = {
        "path": rel,
        "source": str(source),
        "size": int(path.stat().st_size) if path.exists() else None,
        "sha256": sha256_file(path) if path.exists() else None,
        "rows": probe["rows"],
        "columns": probe["columns"],
        "date_min": probe["date_min"],
        "date_max": probe["date_max"],
        "available_date_min": probe["available_date_min"],
        "available_date_max": probe["available_date_max"],
        "status": "error" if probe["error"] else "pending",
        "ingested_at": None,
        "target": None,
        "note": probe["error"],
        "error": probe["error"],
        "previous_sha256": None,
    }
    return entry


def build_manifest(cfg: Any = None, root: str | Path | None = None,
                   dirs: Mapping[str, str | Path] | None = None,
                   manifest_path: str | Path | None = None,
                   exts: Sequence[str] | None = None,
                   now: Any = None) -> dict[str, Any]:
    """扫描本地数据文件并构建 manifest（保留既有入库状态，幂等）。

    ``dirs`` 默认 ``{"raw": <root>/data/raw, "alternative": <root>/data/alternative}``；
    可传自定义 ``{"my_source": "/path"}``；相对路径按 root 解析。
    """
    r = _root_path(cfg, root)
    mp = Path(manifest_path).expanduser() if manifest_path is not None else globals()["manifest_path"](cfg=cfg, root=r)
    prev = read_manifest(mp)
    prev_entries = {str(e.get("path")): e for e in prev.get("files", [])
                    if isinstance(e, Mapping) and e.get("path") is not None}

    if dirs is None:
        scan_dirs: dict[str, Path] = {
            "raw": r / "data" / "raw",
            "alternative": r / "data" / "alternative",
        }
    else:
        scan_dirs = {}
        for label, p in dirs.items():
            pp = Path(p).expanduser()
            if not pp.is_absolute():
                pp = r / pp
            scan_dirs[str(label)] = pp
    allow_exts = {str(e).lower() for e in (exts if exts is not None else DEFAULT_EXTS)}

    entries: list[dict[str, Any]] = []
    for label in sorted(scan_dirs.keys()):
        base = scan_dirs[label]
        if not base.exists() or not base.is_dir():
            continue
        files = sorted(p for p in base.rglob("*")
                       if p.is_file() and p.suffix.lower() in allow_exts
                       and not p.name.startswith("."))
        for path in files:
            entry = _make_entry(path, r, label)
            old = prev_entries.get(entry["path"])
            if old is not None:
                if old.get("sha256") == entry["sha256"]:
                    # 内容未变：保留原入库状态（断点续跑/幂等）
                    for k in ("status", "ingested_at", "target", "note", "previous_sha256"):
                        if k in old:
                            entry[k] = old.get(k)
                    if entry["error"] and entry["status"] == "done":
                        # 文件内容相同但当前解析报错（如环境变化）：保守置 error
                        entry["status"] = "error"
                else:
                    entry["status"] = "error" if entry["error"] else "pending"
                    entry["ingested_at"] = None
                    entry["target"] = old.get("target")
                    entry["previous_sha256"] = old.get("sha256")
                    old_note = str(old.get("note") or "")
                    change_note = (f"源文件 sha256 变化，旧入库状态失效"
                                   f"（旧 sha256={str(old.get('sha256'))[:12]}…）")
                    entry["note"] = f"{old_note}；{change_note}" if old_note else change_note
            entries.append(entry)

    entries.sort(key=lambda e: (str(e["source"]), str(e["path"])))
    ts = _now_iso(now)
    manifest: dict[str, Any] = {
        "version": MANIFEST_VERSION,
        "generated_at": ts,
        "root": str(r),
        "files": entries,
        "ingest_state": {"updated_at": ts, "files": {}},
        "summary": {},
    }
    _rebuild_ingest_state(manifest, updated_at=ts)
    return manifest


def pending_files(manifest: Mapping[str, Any] | None) -> list[str]:
    """断点续跑查询：返回尚未入库成功（status != 'done'）的文件相对路径列表。"""
    if not manifest:
        return []
    out: list[str] = []
    for e in manifest.get("files", []):
        if isinstance(e, Mapping) and str(e.get("status") or "pending") != "done":
            out.append(str(e.get("path")))
    return sorted(out)


def _match_entry_path(manifest: dict[str, Any], path: str | Path,
                      root: Path | None = None) -> str:
    raw = str(path).replace("\\", "/")
    existing = {str(e.get("path")) for e in manifest.get("files", [])}
    if raw in existing:
        return raw
    p = Path(path).expanduser()
    abs_posix = p.resolve().as_posix()
    if abs_posix in existing:
        return abs_posix
    if root is not None:
        try:
            rel = p.resolve().relative_to(root.resolve()).as_posix()
            if rel in existing:
                return rel
            raw = rel
        except ValueError:
            pass
    return raw


def record_ingest_state(path: str | Path, status: str = "done", *,
                        sha256: str | None = None,
                        target: str | None = None,
                        note: str | None = None,
                        manifest: dict[str, Any] | None = None,
                        manifest_path: str | Path | None = None,
                        cfg: Any = None,
                        root: str | Path | None = None,
                        persist: bool = True,
                        now: Any = None) -> dict[str, Any]:
    """登记/更新某文件的入库状态（done / failed / pending），支持断点续跑。

    - ``sha256`` 传入时与 manifest 中登记值不一致将抛 ``ValueError``（防陈旧写覆盖）；
    - ``persist=True`` 时原子写回 manifest.json（含 parquet 镜像）；
    - 返回更新后的 manifest（深拷贝，不污染入参）。
    """
    if manifest is None:
        mpath = (Path(manifest_path).expanduser() if manifest_path is not None else None)
        if mpath is not None:
            m = read_manifest(mpath)
        elif root is not None or cfg is not None:
            m = read_manifest(cfg=cfg, root=root)
        else:
            m = _empty_manifest()
    else:
        m = copy.deepcopy(manifest)
    m.setdefault("files", [])
    m.setdefault("ingest_state", {"updated_at": None, "files": {}})
    r = _root_path(cfg, root) if (root is not None or cfg is not None) else (
        Path(m["root"]) if m.get("root") else None)
    rel = _match_entry_path(m, path, root=r)

    entry = next((e for e in m["files"] if str(e.get("path")) == rel), None)
    if entry is None:
        entry = {k: None for k in ENTRY_FIELDS}
        entry.update({"path": rel, "source": "manual", "status": "pending"})
        m["files"].append(entry)
    if sha256 is not None and entry.get("sha256") and str(sha256) != str(entry["sha256"]):
        raise ValueError(
            f"sha256 不一致：manifest 登记 {entry['sha256']}，传入 {sha256}；拒绝标记 {status}")
    if sha256 is not None and not entry.get("sha256"):
        entry["sha256"] = str(sha256)

    ts = _now_iso(now)
    entry["status"] = str(status)
    if status == "done":
        entry["ingested_at"] = ts
        if entry.get("error") and not note:
            entry["note"] = ""
            entry["error"] = None
    elif status == "pending":
        entry["ingested_at"] = None
    if target is not None:
        entry["target"] = str(target)
    if note is not None:
        entry["note"] = str(note)

    m["files"].sort(key=lambda e: (str(e.get("source")), str(e.get("path"))))
    ts_now = _now_iso(now)
    m["generated_at"] = ts_now
    _rebuild_ingest_state(m, updated_at=ts_now)
    if persist:
        if manifest_path is not None:
            out_path = Path(manifest_path).expanduser()
        elif root is not None or cfg is not None:
            out_path = globals()["manifest_path"](cfg=cfg, root=root)
        elif m.get("root"):
            out_path = Path(m["root"]) / "data" / "lake" / "manifest.json"
        else:
            out_path = None
        if out_path is not None:
            write_manifest(m, manifest_path=out_path)
    return m


__all__ = [
    "MANIFEST_VERSION",
    "DEFAULT_EXTS",
    "ENTRY_FIELDS",
    "manifest_path",
    "sha256_file",
    "read_manifest",
    "write_manifest",
    "build_manifest",
    "record_ingest_state",
    "pending_files",
]