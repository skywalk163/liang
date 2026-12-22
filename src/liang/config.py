"""配置与路径：configs/base.yaml + configs/research.yaml，所有模块统一从这里拿。"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml


def repo_root() -> Path:
    """项目根目录：优先 $LIANG_HOME，其次按包位置推断（src/liang/config.py -> 仓库根）。"""
    env = os.environ.get("LIANG_HOME")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parents[2]


def resolve(path: str | Path, root: Path | None = None) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return (root or repo_root()) / p


def _read_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(config_path: str | Path | None = None, root: str | Path | None = None) -> dict[str, Any]:
    """读取 base.yaml；若给了 config_path 则在其上深度合并（覆盖）。"""
    r = Path(root).resolve() if root else repo_root()
    base_file = r / "configs" / "base.yaml"
    cfg = _read_yaml(base_file)
    cfg.setdefault("research", {}).update(_read_yaml(r / "configs" / "research.yaml").get("research", {}))
    if config_path:
        p = Path(config_path)
        if not p.is_absolute():
            p = r / p
        cfg = deep_merge(cfg, _read_yaml(p))
    cfg["_root"] = str(r)
    enforce_redlines(cfg)
    return cfg


def enforce_redlines(cfg: dict) -> None:
    """红线守卫：execution.real_money 只能是 forbidden，broker_api 只能是 none（P9）。"""
    ex = cfg.get("execution") or {}
    if str(ex.get("real_money", "forbidden")).lower() != "forbidden":
        raise ValueError("合规红线：execution.real_money 必须为 forbidden（本项目只做虚拟资金）")
    if str(ex.get("broker_api", "none")).lower() != "none":
        raise ValueError("合规红线：execution.broker_api 必须为 none（禁止接入任何券商接口）")


def data_dir(cfg: dict | None = None, *parts: str) -> Path:
    root = Path((cfg or {}).get("_root") or repo_root())
    p = root / "data"
    for part in parts:
        p = p / part
    return p


def outputs_dir(cfg: dict | None = None, *parts: str) -> Path:
    root = Path((cfg or {}).get("_root") or repo_root())
    p = root / "outputs"
    for part in parts:
        p = p / part
    return p


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def ensure_data_dirs(cfg: dict | None = None) -> None:
    for sub in ("raw/daily", "aux", "factors", "fundamental", "regime", "paper", "signals", "cache"):
        ensure_dir(data_dir(cfg, sub))
    for sub in ("", "reports", "pred", "alerts", "signals"):
        ensure_dir(outputs_dir(cfg, sub))