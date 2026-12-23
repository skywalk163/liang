"""本地情绪数据接入：新闻情绪 / 财联社电报 / 互动易 → 统一另类数据长表（PIT）。

职责
----
* 具体实现 :class:`LocalSentimentProvider`（name = ``local_sentiment``），继承
  :class:`liang.data.alternative.AlternativeDataProvider`，读取本地目录
  ``<root>/data/alternative/local_sentiment/`` 下的 CSV / Parquet / JSON / JSONL；
* 复用 ``alternative.ALT_COLS`` 与 ``normalize_alt``（中文字段别名、代码归一化、
  schema 统一）把不同来源映射为统一长表：
  ``date, available_date, code, feature, value, source``；
* 来源识别：目录/文件名含 ``news``→``news_sentiment``、``cls/cailianpress/财联社``→
  ``cailianpress_telegraph``、``hudongyi/irm/互动易``→``hudongyi``；也支持构造时传
  ``source=...`` 显式指定；
* 支持宽表情绪文件（如 ``sentiment_score`` / ``news_count`` / ``interaction_count``
  列）自动熔炼成长表，以及传统长表（含 feature/value 列）；
* 严格 point-in-time：``asof`` 只保留 ``available_date <= asof``；``available_date``
  缺失或无法解析的行**保守丢弃**（文件整列缺失则该文件被跳过），绝不使用未来信息；
* 支持 ``start/end/codes/asof`` 过滤、多文件合并去重、空目录/损坏文件安全返回
  空 schema，不造假数据、不联网、不引入未声明依赖；
* 可选工具 :func:`to_wide_panel` / :meth:`LocalSentimentProvider.fetch_wide` 把 PIT
  情绪长表转为 date × code 宽表，供后续 LightGBM / 元标签特征输入（不依赖模型模块）。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from .. import config as _config
from .alternative import (ALT_COLS, AlternativeDataProvider, REGISTRY, _empty_alt,
                          _read_json, _resolve_root, normalize_alt)
from .store import normalize_code

PROVIDER_NAME = "local_sentiment"

# 统一核心列别名（在 alternative 既有别名基础上补充情绪场景中文列名）
_CORE_ALIASES: dict[str, tuple[str, ...]] = {
    "date": ("date", "数据日期", "日期", "trade_date", "trade_dt", "day", "dt", "时间", "交易日"),
    "available_date": (
        "available_date", "可用日期", "可得日期", "可获得日期", "发布日期", "发布日",
        "发布时间", "release_date", "pub_date", "publish_date", "as_of_date", "asof",
        "publish_time", "datetime", "发布时间戳", "上线日期",
    ),
    "code": ("code", "股票代码", "证券代码", "代码", "symbol", "ticker", "ts_code",
             "stock_code", "关联股票", "涉及股票", "涉及个股"),
    "feature": ("feature", "特征", "特征名", "指标", "指标名", "因子", "factor",
                "feature_name", "情绪指标", "数据类型"),
    "value": ("value", "值", "数值", "指标值", "val", "score", "情绪值",
              "情绪得分", "情感得分", "情绪分", "数值."),
    "source": ("source", "来源", "数据源", "提供方", "provider", "publisher"),
}

# 宽表情绪特征列 → 规范 feature 名
_WIDE_FEATURES: dict[str, tuple[str, ...]] = {
    "sentiment_score": ("sentiment_score", "sentiment", "情绪得分", "情感得分",
                        "情绪分", "情绪", "polarity", "新闻情绪", "情绪值"),
    "news_count": ("news_count", "新闻数", "新闻数量", "报道数", "article_count",
                   "新闻条数"),
    "attention": ("attention", "关注度", "热度指数", "attention_score"),
    "interaction_count": ("interaction_count", "qa_count", "提问数", "互动数",
                          "互动次数", "回复数", "reply_count", "问答数",
                          "互动问答数"),
}

_SOURCE_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("cailianpress_telegraph", ("cailianpress", "cls", "财联社", "电报")),
    ("hudongyi", ("hudongyi", "irm", "互动易")),
    ("news_sentiment", ("news", "sentiment_news", "新闻情绪", "新闻")),
)

_SOURCE_DEFAULT_FEATURE = {
    "news_sentiment": "sentiment_score",
    "cailianpress_telegraph": "sentiment_score",
    "hudongyi": "interaction_count",
    "local_sentiment": "sentiment_score",
}

_SUPPORTED_EXTS = {".csv", ".parquet", ".json", ".jsonl", ".ndjson"}


def canonical_source(value: Any) -> str | None:
    """把来源名/路径/中文别名映射到规范 source 名；未知来源原样返回。"""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    s = str(value).strip()
    if not s:
        return None
    low = s.lower()
    for canonical, keywords in _SOURCE_KEYWORDS:
        if any(k in low for k in keywords):
            return canonical
    return s


def _read_sentiment_file(path: Path) -> pd.DataFrame | None:
    """读取本地文件：CSV（utf-8-sig/gbk）、Parquet、JSON（records/列式）、JSONL。

    损坏或无法解析返回 None（跳过该文件，不阻塞其它文件，不造假）。
    """
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            try:
                return pd.read_csv(path, encoding="utf-8-sig")
            except UnicodeDecodeError:
                return pd.read_csv(path, encoding="gbk")
        if suffix == ".parquet":
            return pd.read_parquet(path)
        if suffix in (".jsonl", ".ndjson"):
            try:
                return pd.read_json(path, lines=True)
            except ValueError:
                import json
                rows = []
                with path.open("r", encoding="utf-8-sig") as fh:
                    for line in fh:
                        line = line.strip()
                        if line:
                            rows.append(json.loads(line))
                return pd.DataFrame(rows) if rows else None
        if suffix == ".json":
            return _read_json(path)
    except Exception:  # noqa: BLE001 损坏文件安全跳过
        return None
    return None


def _rename_aliases(df: pd.DataFrame, aliases: Mapping[str, Sequence[str]]) -> pd.DataFrame:
    """按别名把原始列名映射到目标列名（大小写不敏感，不覆盖已存在的目标列）。"""
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    lower_map: dict[str, str] = {}
    for c in out.columns:
        lower_map.setdefault(c.lower(), c)
    rename: dict[str, str] = {}
    used_src: set[str] = set()
    for target, names in aliases.items():
        if target in out.columns:
            continue
        for alias in names:
            src = lower_map.get(str(alias).strip().lower())
            if src is not None and src not in rename and src not in used_src:
                rename[src] = target
                used_src.add(src)
                break
    return out.rename(columns=rename) if rename else out


def _match_wide_columns(columns: Sequence[str]) -> list[tuple[str, str]]:
    """找出宽表里的情绪特征列 → [(原始列名, 规范 feature 名)]。"""
    lower_map: dict[str, str] = {}
    for c in columns:
        lower_map.setdefault(str(c).strip().lower(), str(c))
    matched: list[tuple[str, str]] = []
    used: set[str] = set()
    for canonical, aliases in _WIDE_FEATURES.items():
        for alias in aliases:
            src = lower_map.get(alias.lower())
            if src is not None and src not in used:
                matched.append((src, canonical))
                used.add(src)
                break
    return matched


def _normalize_sentiment_frame(raw: pd.DataFrame | None, *, source: str | None,
                               default_feature: str,
                               allow_market_level: bool = True,
                               market_code: str = "MARKET") -> pd.DataFrame | None:
    """把单文件原始帧规范成 ALT_COLS 长表；无法安全归一化时返回 None。"""
    if raw is None or not isinstance(raw, pd.DataFrame) or len(raw) == 0:
        return None
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]

    # 1) 先识别核心列（不含 feature/value 的宽表判定需要看原始列）
    core_for_ids = _rename_aliases(df, {k: v for k, v in _CORE_ALIASES.items()
                                        if k in ("date", "available_date", "code", "source")})
    has_feature_col = any(str(c).strip().lower() in
                          {x.lower() for x in _CORE_ALIASES["feature"]} for c in df.columns)
    has_value_col = any(str(c).strip().lower() in
                        {x.lower() for x in _CORE_ALIASES["value"]} for c in df.columns)
    wide_cols = _match_wide_columns(df.columns)

    if not has_feature_col and not has_value_col and wide_cols:
        # 2) 宽表模式：熔炼 feature/value
        base = core_for_ids
        if "date" not in base.columns or "available_date" not in base.columns:
            return None
        if "code" not in base.columns:
            if not allow_market_level:
                return None
            base["code"] = market_code
        if source and ("source" not in base.columns):
            base["source"] = source
        id_cols = [c for c in ("date", "available_date", "code", "source") if c in base.columns]
        parts: list[pd.DataFrame] = []
        for raw_col, feat in wide_cols:
            part = base[id_cols].copy()
            part["feature"] = feat
            part["value"] = pd.to_numeric(base[raw_col], errors="coerce")
            parts.append(part)
        long = pd.concat(parts, ignore_index=True)
    else:
        # 3) 长表模式：映射 feature/value
        long = _rename_aliases(df, _CORE_ALIASES)
        if "date" not in long.columns or "available_date" not in long.columns:
            # 整列缺失 available_date → 保守跳过，不做任何假设
            return None
        if "code" not in long.columns:
            if not allow_market_level:
                return None
            long["code"] = market_code
        if "feature" not in long.columns:
            # 仍有显式 feature 列别名在 _WIDE_FEATURES 中时（如单列 sentiment_score 长表）
            extra = _match_wide_columns(long.columns)
            if len(extra) == 1 and "value" not in long.columns:
                raw_col, feat = extra[0]
                long["feature"] = feat
                long["value"] = pd.to_numeric(long[raw_col], errors="coerce")
            else:
                long["feature"] = default_feature
        if "value" not in long.columns:
            # 若 feature 已确定但仍缺 value，尝试剩余数值列中唯一的情绪值列
            extra = _match_wide_columns(long.columns)
            if len(extra) == 1:
                long["value"] = pd.to_numeric(long[extra[0][0]], errors="coerce")
            else:
                return None

    # 4) 来源与 code 兜底
    if source:
        long["source"] = source
    elif "source" not in long.columns:
        long["source"] = PROVIDER_NAME
    else:
        long["source"] = long["source"].map(
            lambda x: canonical_source(x) or PROVIDER_NAME)
    if allow_market_level:
        codes = long["code"].map(lambda c: normalize_code(c) if pd.notna(c) and str(c).strip() else "")
        long["code"] = codes.where(codes.astype(str).str.len() > 0, market_code)

    norm = normalize_alt(long, source=source or PROVIDER_NAME)
    return norm


def to_wide_panel(df: pd.DataFrame | None,
                  features: Sequence[str] | str | None = None,
                  code_prefix: bool | None = None) -> pd.DataFrame:
    """把情绪 PIT 长表（date/code/feature/value）转成 date × code 宽表。

    - 单 feature（或 ``features=["x"]``）：列为 6 位 code；
    - 多 feature（或 ``features=None`` 且数据含多个 feature）：列为
      ``"<feature>__<code>"``，便于多特征拼接进 LightGBM / 元标签输入；
    - 空表 / 缺列安全返回空 DataFrame（不抛异常）。
    """
    if df is None or not isinstance(df, pd.DataFrame) or len(df) == 0:
        return pd.DataFrame()
    if not {"date", "code", "value"}.issubset(df.columns):
        return pd.DataFrame()
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce").dt.normalize()
    d["code"] = d["code"].map(lambda c: normalize_code(c) if pd.notna(c) else "")
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    d = d.dropna(subset=["date", "code", "value"])
    d = d[d["code"].astype(str).str.len() > 0]
    if len(d) == 0:
        return pd.DataFrame()
    if features is None:
        feats = sorted(d["feature"].dropna().astype(str).unique().tolist()) if "feature" in d.columns else []
    elif isinstance(features, str):
        feats = [features]
    else:
        feats = [str(f) for f in features]
    if not feats:
        return pd.DataFrame()
    multi = len(feats) > 1 if code_prefix is None else bool(code_prefix)
    parts: list[pd.DataFrame] = []
    for f in feats:
        sub = d[d["feature"].astype(str) == f] if "feature" in d.columns else d
        if len(sub) == 0:
            continue
        p = sub.pivot_table(index="date", columns="code", values="value", aggfunc="last")
        p = p.sort_index().reindex(sorted(p.columns), axis=1)
        if multi:
            p.columns = [f"{f}__{c}" for c in p.columns]
        parts.append(p)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, axis=1).sort_index()
    out.index.name = "date"
    out.columns.name = None
    return out


class LocalSentimentProvider(AlternativeDataProvider):
    """本地情绪数据提供方：新闻情绪 / 财联社电报 / 互动易（离线、PIT）。"""

    name = PROVIDER_NAME
    description = ("本地结构化情绪数据（新闻情绪、财联社电报、互动易）→ 统一 ALT_COLS 长表；"
                   "严格按 available_date 做 point-in-time 过滤。")

    def __init__(self, cfg: Any = None, root: str | Path | None = None,
                 dir: str | Path | None = None, source: str | None = None,
                 allow_market_level: bool = True, market_code: str = "MARKET"):
        self._cfg = cfg
        self._root = root
        self._source_arg = source
        self.allow_market_level = bool(allow_market_level)
        self.market_code = str(market_code or "MARKET")
        if dir is not None:
            self.dir = Path(dir).expanduser()
        else:
            base = _resolve_root(cfg, root)
            self.dir = base / "data" / "alternative" / PROVIDER_NAME
        self.last_report: list[dict[str, Any]] = []

    @property
    def schema(self) -> list[str]:
        return list(ALT_COLS)

    def _files(self) -> list[Path]:
        if not self.dir.exists() or not self.dir.is_dir():
            return []
        return sorted(p for p in self.dir.rglob("*")
                      if p.is_file() and p.suffix.lower() in _SUPPORTED_EXTS)

    def _detect_source(self, path: Path) -> str | None:
        if self._source_arg:
            return canonical_source(self._source_arg)
        try:
            rel = str(path.relative_to(self.dir))
        except ValueError:
            rel = str(path)
        low = rel.replace("\\", "/").lower()
        for canonical, keywords in _SOURCE_KEYWORDS:
            if any(k in low for k in keywords):
                return canonical
        return None

    def _normalize_one(self, path: Path) -> pd.DataFrame | None:
        raw = _read_sentiment_file(path)
        if raw is None:
            return None
        src = self._detect_source(path)
        default_feature = _SOURCE_DEFAULT_FEATURE.get(src or PROVIDER_NAME, "sentiment_score")
        return _normalize_sentiment_frame(
            raw, source=src, default_feature=default_feature,
            allow_market_level=self.allow_market_level, market_code=self.market_code,
        )

    def fetch(self, start: str | None = None, end: str | None = None,
              codes: list[str] | Sequence[str] | None = None,
              asof: str | None = None) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        report: list[dict[str, Any]] = []
        for path in self._files():
            norm = self._normalize_one(path)
            if norm is None or len(norm) == 0:
                report.append({"path": str(path), "status": "skipped"})
                continue
            frames.append(norm)
            report.append({"path": str(path), "status": "ok", "rows": int(len(norm))})
        self.last_report = report
        if not frames:
            return _empty_alt()
        df = pd.concat(frames, ignore_index=True)
        df = df.drop_duplicates(subset=ALT_COLS, keep="last")
        if start is not None:
            s = pd.to_datetime(start, errors="coerce")
            if pd.notna(s):
                df = df[df["date"] >= s.normalize()]
        if end is not None:
            e = pd.to_datetime(end, errors="coerce")
            if pd.notna(e):
                df = df[df["date"] <= e.normalize()]
        if codes is not None:
            if isinstance(codes, str):
                codes = [codes]
            want = {normalize_code(c) for c in codes}
            df = df[df["code"].isin(want)]
        df = self.filter_point_in_time(df, asof)  # available_date <= asof，缺失已在归一化时丢弃
        if len(df) == 0:
            return _empty_alt()
        df = df.drop_duplicates(subset=ALT_COLS, keep="last")
        return df.sort_values(["date", "available_date", "code", "feature", "source"]).reset_index(drop=True)

    def fetch_wide(self, feature: str | None = None, start: str | None = None,
                   end: str | None = None, codes: list[str] | None = None,
                   asof: str | None = None) -> pd.DataFrame:
        """便捷工具：fetch 后转 date × code 宽表（feature=None 时自动支持多特征列前缀）。"""
        df = self.fetch(start=start, end=end, codes=codes, asof=asof)
        return to_wide_panel(df, features=[feature] if feature is not None else None)


__all__ = [
    "PROVIDER_NAME",
    "LocalSentimentProvider",
    "canonical_source",
    "to_wide_panel",
]

# 预置注册：使 get_provider("local_sentiment") 可直接发现本地情绪提供方
if PROVIDER_NAME not in REGISTRY:
    REGISTRY.register(LocalSentimentProvider())