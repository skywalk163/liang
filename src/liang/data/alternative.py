"""另类数据（Alternative Data）抽象接入层。

另类数据指新闻情绪、卫星图像、物流轨迹等非结构化 / 非传统数据，最终都归一到
统一长表：

  date           数据对应日期（业务日期）
  available_date 数据实际可得日期（point-in-time，防未来函数的关键字段）
  code           6 位证券代码字符串
  feature        特征名（如 sentiment_score / parking_lot_count）
  value          数值（或可转数值）
  source         提供方名（缺省为 provider name）

本模块只提供本地读取 + 接口占位，不联网、不造假真实数据。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Mapping

import pandas as pd

from .. import config as _config
from .store import normalize_code

ALT_COLS = ["date", "available_date", "code", "feature", "value", "source"]

# 中英文列名别名（大小写不敏感；统一映射到 ALT_COLS）
_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "date": ("date", "数据日期", "日期", "trade_date", "trade_dt", "day", "dt", "时间"),
    "available_date": (
        "available_date", "可用日期", "可得日期", "可获得日期", "发布日期", "发布日",
        "release_date", "pub_date", "publish_date", "as_of_date", "asof",
    ),
    "code": ("code", "股票代码", "证券代码", "代码", "symbol", "ticker", "ts_code", "stock_code"),
    "feature": ("feature", "特征", "特征名", "指标", "指标名", "因子", "factor", "feature_name"),
    "value": ("value", "值", "数值", "指标值", "score", "val"),
    "source": ("source", "来源", "数据源", "提供方", "provider", "publisher"),
}


def _empty_alt() -> pd.DataFrame:
    """空统一长表（保留 schema 列，不造假数据）。"""
    return pd.DataFrame(columns=ALT_COLS)


def _parse_dates(series: pd.Series) -> pd.Series:
    """容错日期解析，统一归一化到日粒度（NaT 保留）。"""
    try:
        return pd.to_datetime(series, errors="coerce", format="mixed").dt.normalize()
    except (TypeError, ValueError):
        return pd.to_datetime(series, errors="coerce").dt.normalize()


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """把中英文别名列名映射到统一 schema；只补缺失的目标列。"""
    out = df.copy()
    raw_cols = [str(c).strip() for c in out.columns]
    out.columns = raw_cols
    lower_map: dict[str, str] = {}
    for c in raw_cols:
        lower_map.setdefault(c.lower(), c)
    rename: dict[str, str] = {}
    for target, aliases in _COLUMN_ALIASES.items():
        if target in out.columns:
            continue
        for alias in aliases:
            src = lower_map.get(alias.lower())
            if src is not None and src not in rename:
                rename[src] = target
                break
    if rename:
        out = out.rename(columns=rename)
    return out


def normalize_alt(df: pd.DataFrame | None, source: str | None = None) -> pd.DataFrame | None:
    """把原始帧规范到 ALT_COLS 长表；缺关键列或损坏时返回 None（由调用方跳过）。"""
    if df is None or not isinstance(df, pd.DataFrame) or len(df) == 0:
        return None
    out = _normalize_columns(df)
    required = ("date", "available_date", "code", "feature", "value")
    if any(c not in out.columns for c in required):
        return None
    if "source" not in out.columns:
        out["source"] = source or ""
    out = out[ALT_COLS].copy()
    out["date"] = _parse_dates(out["date"])
    out["available_date"] = _parse_dates(out["available_date"])
    out["code"] = out["code"].map(lambda c: normalize_code(c) if pd.notna(c) else "")
    out["feature"] = out["feature"].map(lambda x: str(x).strip() if pd.notna(x) else "")
    out["source"] = out["source"].map(
        lambda x: str(x).strip() if pd.notna(x) and str(x).strip() else (source or ""))
    out["value"] = pd.to_numeric(out["value"], errors="coerce").astype("float64")
    out = out.dropna(subset=["date", "available_date", "value"])
    out = out[(out["code"].astype(str).str.len() > 0) & (out["feature"] != "")]
    if len(out) == 0:
        return None
    out = out.drop_duplicates(subset=ALT_COLS, keep="last")
    out = out.sort_values(["date", "available_date", "code", "feature", "source"])
    return out.reset_index(drop=True)


def _resolve_root(cfg: Any = None, root: str | Path | None = None) -> Path:
    if root is not None:
        return Path(root).expanduser()
    if isinstance(cfg, Mapping):
        r = cfg.get("_root")
        if r:
            return Path(r).expanduser()
        return _config.repo_root()
    if cfg is not None:
        return Path(cfg).expanduser()
    return _config.repo_root()


class AlternativeDataProvider(ABC):
    """另类数据提供方抽象接口。"""

    @property
    @abstractmethod
    def name(self) -> str:
        """提供方名称（也是本地目录名 / 注册名）。"""

    @property
    @abstractmethod
    def schema(self) -> list[str]:
        """统一长表 schema 列名。"""

    @abstractmethod
    def fetch(self, start: str | None = None, end: str | None = None,
              codes: list[str] | None = None, asof: str | None = None) -> pd.DataFrame:
        """返回统一长表 DataFrame（ALT_COLS）。"""

    def filter_point_in_time(self, df: pd.DataFrame | None, asof: Any = None) -> pd.DataFrame:
        """只保留 available_date <= asof 的行。

        - asof 为 None：不过滤，原样返回副本；
        - 空表 / 缺 available_date 列：返回空 schema（安全兜底）；
        - available_date 缺失或无法解析：asof 过滤时保守丢弃（无法证明可得，防未来函数）。
        """
        if df is None:
            return _empty_alt()
        if asof is None:
            return df.copy()
        if len(df) == 0:
            return df.copy()
        if "available_date" not in df.columns:
            return _empty_alt()
        out = df.copy()
        av = _parse_dates(out["available_date"])
        try:
            cutoff = pd.to_datetime(asof)
        except (ValueError, TypeError) as exc:  # noqa: BLE001
            raise ValueError(f"asof 无法解析为日期: {asof!r}") from exc
        if pd.isna(cutoff):
            raise ValueError(f"asof 无法解析为日期: {asof!r}")
        mask = av.notna() & (av.dt.normalize() <= cutoff.normalize())
        out = out.loc[mask].copy()
        out["available_date"] = av.loc[mask]
        return out.reset_index(drop=True)

    def to_panel(self, df: pd.DataFrame | None, feature: str | None = None) -> pd.DataFrame:
        """长表转 date × code 宽表；可指定 feature 过滤；空表返回空 DataFrame。"""
        if df is None or not isinstance(df, pd.DataFrame) or len(df) == 0:
            return pd.DataFrame()
        if not {"date", "code", "value"}.issubset(df.columns):
            return pd.DataFrame()
        d = df.copy()
        if feature is not None:
            if "feature" not in d.columns:
                return pd.DataFrame()
            d = d[d["feature"].astype(str) == str(feature)]
        elif "feature" in d.columns:
            feats = [f for f in d["feature"].dropna().astype(str).unique() if f]
            if len(feats) > 1:
                raise ValueError(
                    f"数据含多个 feature {feats[:5]}，请指定 feature=... 后再转宽表")
        if len(d) == 0:
            return pd.DataFrame()
        d["date"] = _parse_dates(d["date"])
        d["code"] = d["code"].map(normalize_code)
        d["value"] = pd.to_numeric(d["value"], errors="coerce")
        d = d.dropna(subset=["date", "code", "value"])
        if len(d) == 0:
            return pd.DataFrame()
        panel = d.pivot_table(index="date", columns="code", values="value", aggfunc="last")
        panel = panel.sort_index().reindex(sorted(panel.columns), axis=1)
        panel.index.name = "date"
        panel.columns.name = "code"
        return panel


class LocalAlternativeProvider(AlternativeDataProvider):
    """本地目录另类数据提供方：<cfg_root>/data/alternative/<name>/ 下递归读 csv/parquet/json。"""

    def __init__(self, name: str, cfg: Any = None, root: str | Path | None = None):
        self._name = str(name)
        base = _resolve_root(cfg, root)
        self.dir = base / "data" / "alternative" / self._name

    @property
    def name(self) -> str:
        return self._name

    @property
    def schema(self) -> list[str]:
        return list(ALT_COLS)

    def _files(self) -> list[Path]:
        if not self.dir.exists() or not self.dir.is_dir():
            return []
        exts = {".csv", ".parquet", ".json"}
        return sorted(p for p in self.dir.rglob("*")
                      if p.is_file() and p.suffix.lower() in exts)

    @staticmethod
    def _read_file(path: Path) -> pd.DataFrame | None:
        suffix = path.suffix.lower()
        try:
            if suffix == ".csv":
                try:
                    return pd.read_csv(path, encoding="utf-8-sig")
                except UnicodeDecodeError:
                    return pd.read_csv(path, encoding="gbk")
            if suffix == ".parquet":
                return pd.read_parquet(path)
            if suffix == ".json":
                return _read_json(path)
        except Exception:  # noqa: BLE001 损坏文件不阻塞其它文件，也不造假
            return None
        return None

    def fetch(self, start: str | None = None, end: str | None = None,
              codes: list[str] | None = None, asof: str | None = None) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for path in self._files():
            raw = self._read_file(path)
            if raw is None:
                continue
            norm = normalize_alt(raw, source=self._name)
            if norm is not None and len(norm):
                frames.append(norm)
        if not frames:
            return _empty_alt()
        df = pd.concat(frames, ignore_index=True)
        df = df.drop_duplicates(subset=ALT_COLS, keep="last").reset_index(drop=True)
        if start is not None:
            s = pd.to_datetime(start).normalize()
            df = df[df["date"] >= s]
        if end is not None:
            e = pd.to_datetime(end).normalize()
            df = df[df["date"] <= e]
        if codes:
            want = {normalize_code(c) for c in codes}
            df = df[df["code"].isin(want)]
        df = self.filter_point_in_time(df, asof)
        if len(df) == 0:
            return _empty_alt()
        cols = list(ALT_COLS) + [c for c in df.columns if c not in ALT_COLS]
        return df[cols].sort_values(["date", "available_date", "code", "feature", "source"]).reset_index(drop=True)


def _read_json(path: Path) -> pd.DataFrame | None:
    """读取 JSON：records 列表 / {records|data|rows: [...]} / 列式 dict / JSON Lines。"""
    import json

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


class ProviderRegistry:
    """另类数据提供方注册表：register/get/list/names；重复注册报错。"""

    def __init__(self) -> None:
        self._providers: dict[str, Any] = {}

    def register(self, provider: Any = None, name: str | None = None):
        """注册实例或类；支持 `@registry.register` / `@registry.register("x")` 装饰器。"""
        if provider is None:
            return lambda p: self.register(p, name=name)
        if isinstance(provider, str) and name is None:
            nm = provider
            return lambda p: self.register(p, name=nm)
        key = name or getattr(provider, "name", None)
        if isinstance(provider, type) and not isinstance(key, str):
            key = getattr(provider, "__name__", "").lower()
        if not key:
            raise ValueError("注册提供方需要显式 name 或提供方自带 name 属性")
        key = str(key)
        if key in self._providers:
            raise ValueError(f"提供方重复注册: {key}")
        self._providers[key] = provider
        return provider

    def get(self, name: str):
        key = str(name)
        if key not in self._providers:
            raise KeyError(f"未注册的另类数据提供方: {key}（可用: {self.names()}）")
        return self._providers[key]

    def names(self) -> list[str]:
        return list(self._providers.keys())

    def list(self) -> list[str]:
        return self.names()

    def __contains__(self, name: object) -> bool:
        return str(name) in self._providers

    def __len__(self) -> int:
        return len(self._providers)


REGISTRY = ProviderRegistry()


def register_provider(provider: Any = None, name: str | None = None):
    return REGISTRY.register(provider, name=name)


def get_provider(name: str):
    return REGISTRY.get(name)


def list_providers() -> list[str]:
    return REGISTRY.list()


class _PlaceholderAlternativeProvider(AlternativeDataProvider):
    """未配置具体数据源的另类数据接口占位：fetch 清晰抛 NotImplementedError，不造假数据。"""

    name: str = ""
    schema: list[str] = list(ALT_COLS)
    description: str = ""
    features: tuple[str, ...] = ()

    def __init__(self, source: Any = None):
        self._source = source

    def fetch(self, start: str | None = None, end: str | None = None,
              codes: list[str] | None = None, asof: str | None = None) -> pd.DataFrame:
        if self._source is None:
            raise NotImplementedError(
                f"{self.__class__.__name__}（{self.name}）尚未配置另类数据源："
                "请在构造时传入已配置的 AlternativeDataProvider / 数据读取函数，"
                "或改用 LocalAlternativeProvider 读取本地归一化数据；当前不生成任何占位数据。")
        if isinstance(self._source, AlternativeDataProvider):
            return self._source.fetch(start=start, end=end, codes=codes, asof=asof)
        if callable(self._source):
            df = self._source(start=start, end=end, codes=codes, asof=asof)
            return df if isinstance(df, pd.DataFrame) else _empty_alt()
        raise NotImplementedError(
            f"{self.__class__.__name__} 的 source 类型不受支持: {type(self._source).__name__}")


class NewsSentimentProvider(_PlaceholderAlternativeProvider):
    name = "news_sentiment"
    description = "新闻情绪另类数据接口占位（如新闻情绪得分、关注度）；未接具体数据源。"
    features = ("sentiment_score", "news_count", "attention")


class SatelliteImageryProvider(_PlaceholderAlternativeProvider):
    name = "satellite_imagery"
    description = "卫星图像另类数据接口占位（如停车场车辆数、工厂开工指数）；未接具体数据源。"
    features = ("parking_lot_count", "factory_activity_index")


class LogisticsProvider(_PlaceholderAlternativeProvider):
    name = "logistics"
    description = "物流轨迹另类数据接口占位（如货车流量指数、发货量）；未接具体数据源。"
    features = ("truck_flow_index", "shipment_volume")


# 预置默认注册表：三个占位 Provider（以及可选本地 Provider 工厂的注册入口）
for _cls in (NewsSentimentProvider, SatelliteImageryProvider, LogisticsProvider):
    if _cls.name not in REGISTRY:
        REGISTRY.register(_cls())

# 本地情绪提供方（T-1231）：导入时自动注册到全局 REGISTRY，保持既有接口不变
try:
    from .sentiment import LocalSentimentProvider  # noqa: F401,E402
except Exception:  # pragma: no cover - 防止循环导入时阻塞基础模块
    pass


def __getattr__(name: str):
    if name == "LocalSentimentProvider":
        from .sentiment import LocalSentimentProvider as _cls
        return _cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ALT_COLS",
    "AlternativeDataProvider",
    "LocalAlternativeProvider",
    "ProviderRegistry",
    "REGISTRY",
    "register_provider",
    "get_provider",
    "list_providers",
    "normalize_alt",
    "NewsSentimentProvider",
    "SatelliteImageryProvider",
    "LogisticsProvider",
    "LocalSentimentProvider",
]