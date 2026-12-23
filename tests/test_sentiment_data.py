"""T-1231：本地情绪数据（新闻情绪/财联社电报/互动易）PIT 接入单元测试。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang.data import alternative as ALT  # noqa: E402
from liang.data.alternative import ALT_COLS, AlternativeDataProvider  # noqa: E402
from liang.data.sentiment import (  # noqa: E402
    LocalSentimentProvider,
    canonical_source,
    to_wide_panel,
)


@pytest.fixture()
def sent_root(tmp_path: Path) -> Path:
    base = tmp_path / "data" / "alternative" / "local_sentiment"
    (base / "news").mkdir(parents=True)
    (base / "cls").mkdir(parents=True)
    (base / "hudongyi").mkdir(parents=True)

    # 1) 新闻情绪：中文字段别名长表（含一条 available_date 缺失，应保守丢弃）
    news = pd.DataFrame({
        "数据日期": ["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03", "2024-01-04"],
        "可用日期": ["2024-01-02", "2024-01-03", "2024-01-03", "2024-01-03", None],
        "股票代码": ["sh600000", "600000.SH", "000001", "000001", "600000"],
        "指标": ["sentiment_score"] * 5,
        "数值": [0.8, 0.6, -0.2, 0.1, 0.99],
    })
    news.to_csv(base / "news" / "news_2024.csv", index=False, encoding="utf-8-sig")

    # 2) 新闻情绪宽表（多特征列熔炼）：中文列名 + JSON
    multi = [{"数据日期": "2024-01-04", "发布日期": "2024-01-04", "股票代码": "600000",
              "sentiment_score": 0.3, "news_count": 5}]
    (base / "news" / "multi_news.json").write_text(
        json.dumps(multi, ensure_ascii=False), encoding="utf-8")

    # 3) 财联社电报：Parquet 宽表，发布时间→available_date
    cls = pd.DataFrame({
        "数据日期": ["2024-01-02"],
        "发布时间": ["2024-01-02"],
        "股票代码": ["600519"],
        "sentiment_score": [0.5],
    })
    cls.to_parquet(base / "cls" / "telegraph.parquet", index=False)

    # 4) 互动易：JSONL 宽表（含一条缺 available_date 的行 + 多种代码格式）
    hd_rows = [
        {"date": "2024-01-02", "available_date": "2024-01-02", "code": "sh600000",
         "interaction_count": 12},
        {"date": "2024-01-03", "available_date": "2024-01-04", "code": "sz000002",
         "interaction_count": 7},
        {"date": "2024-01-03", "code": "600000", "interaction_count": 99},
    ]
    (base / "hudongyi" / "qa.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in hd_rows) + "\n", encoding="utf-8")

    # 5) 整列缺 available_date 的文件：必须保守跳过，不造假
    no_avail = pd.DataFrame({
        "date": ["2024-01-02"], "code": ["600000"],
        "feature": ["sentiment_score"], "value": [0.77],
    })
    no_avail.to_csv(base / "news" / "no_avail.csv", index=False)

    # 6) 损坏文件：跳过且不影响其它文件
    (base / "cls" / "broken.parquet").write_bytes(b"this is not a parquet file")
    return tmp_path


def test_fetch_multifile_alias_merge_sources_and_code_normalization(sent_root: Path):
    prov = LocalSentimentProvider(root=sent_root)
    assert prov.name == "local_sentiment"
    assert isinstance(prov, AlternativeDataProvider)
    assert prov.schema == ALT_COLS
    out = prov.fetch()
    assert list(out.columns) == ALT_COLS
    assert len(out) == 9  # 4 news + 1 cls + 2 hudongyi + 2 multi-feature wide
    assert out["code"].str.match(r"^\d{6}$").all()
    assert set(out["source"]) == {"news_sentiment", "cailianpress_telegraph", "hudongyi"}
    assert set(out["feature"]) == {"sentiment_score", "news_count", "interaction_count"}
    # 缺失 available_date 的行 / 文件都被丢弃
    assert 0.99 not in out["value"].tolist()
    assert 0.77 not in out["value"].tolist()
    assert 99 not in out["value"].tolist()
    assert out["available_date"].notna().all()
    # 多文件合并去重 & 排序稳定
    assert not out.duplicated(subset=ALT_COLS).any()
    assert out.equals(prov.fetch())
    # 宽表熔炼结果
    m = out[(out["date"] == pd.Timestamp("2024-01-04")) & (out["code"] == "600000")]
    assert set(m["feature"]) == {"sentiment_score", "news_count"}
    assert float(m.loc[m["feature"] == "news_count", "value"].iloc[0]) == 5.0


def test_point_in_time_asof_strict_and_missing_available_date(sent_root: Path):
    prov = LocalSentimentProvider(root=sent_root)
    full = prov.fetch()
    assert len(full) == 9
    pit = prov.fetch(asof="2024-01-02")
    assert len(pit) == 3
    assert (pit["available_date"] <= pd.Timestamp("2024-01-02")).all()
    # date=2024-01-02 但 available_date=2024-01-03 的未来可得数据不得出现
    assert float(0.6) not in pit["value"].tolist()
    # available_date=2024-01-04 的互动易也不得提前出现
    assert 7 not in pit["value"].tolist()
    # asof 过滤同样适用于缺行场景：全部 retained rows available_date 非空
    assert pit["available_date"].notna().all()
    # 直接调用基类 PIT 过滤：缺失 available_date 的行保守丢弃
    dirty = pd.DataFrame({
        "date": ["2024-01-02", "2024-01-02", "2024-01-02"],
        "available_date": ["2024-01-02", None, "2024-01-05"],
        "code": ["600000", "600000", "600000"],
        "feature": ["sentiment_score"] * 3,
        "value": [1.0, 2.0, 3.0],
        "source": ["news_sentiment"] * 3,
    })
    filtered = prov.filter_point_in_time(dirty, asof="2024-01-03")
    assert filtered["value"].tolist() == [1.0]


def test_start_end_and_codes_filters(sent_root: Path):
    prov = LocalSentimentProvider(root=sent_root)
    out = prov.fetch(start="2024-01-03", end="2024-01-03", codes=["000002.SZ"])
    assert len(out) == 1
    row = out.iloc[0]
    assert row["code"] == "000002" and row["feature"] == "interaction_count"
    assert float(row["value"]) == 7.0
    out2 = prov.fetch(codes=["sh600000"])
    assert set(out2["code"]) == {"600000"}
    assert len(out2) > 0


def test_empty_dir_and_missing_dir_safe(tmp_path: Path):
    prov = LocalSentimentProvider(root=tmp_path)  # 目录不存在
    out = prov.fetch()
    assert isinstance(out, pd.DataFrame) and len(out) == 0
    assert list(out.columns) == ALT_COLS
    empty = tmp_path / "data" / "alternative" / "local_sentiment"
    empty.mkdir(parents=True)
    prov2 = LocalSentimentProvider(root=tmp_path)
    out2 = prov2.fetch(asof="2024-01-01")
    assert len(out2) == 0 and list(out2.columns) == ALT_COLS
    # 宽表工具对空表安全
    assert to_wide_panel(out).empty
    assert prov.fetch_wide(feature="sentiment_score").empty


def test_to_wide_panel_and_fetch_wide(sent_root: Path):
    prov = LocalSentimentProvider(root=sent_root)
    df = prov.fetch()
    # 多特征 → <feature>__<code>
    multi = to_wide_panel(df, features=["sentiment_score", "interaction_count"])
    assert isinstance(multi.index, pd.DatetimeIndex)
    assert "sentiment_score__600000" in multi.columns
    assert "interaction_count__600000" in multi.columns
    assert pd.Timestamp("2024-01-02") in multi.index
    # 单特征 → 纯 code 列
    single = prov.fetch_wide(feature="sentiment_score", asof="2024-01-02")
    assert list(single.columns) == sorted(single.columns)
    assert "600000" in single.columns and not any("__" in c for c in single.columns)
    assert np.isclose(single.loc[pd.Timestamp("2024-01-02"), "600000"], 0.8)
    # 不硬依赖模型模块，仅返回 DataFrame
    assert isinstance(single, pd.DataFrame)


def test_provider_registry_and_source_aliases(sent_root: Path):
    # alternative 模块导入时自动注册本地情绪提供方，不破坏原有占位
    assert "local_sentiment" in ALT.list_providers()
    assert "news_sentiment" in ALT.list_providers()
    assert ALT.get_provider("local_sentiment").name == "local_sentiment"
    assert canonical_source("财联社电报") == "cailianpress_telegraph"
    assert canonical_source("互动易") == "hudongyi"
    assert canonical_source("news") == "news_sentiment"
    assert canonical_source("custom_feed") == "custom_feed"
    # 显式 source 覆盖目录推断
    prov = LocalSentimentProvider(root=sent_root, source="财联社")
    out = prov.fetch()
    assert set(out["source"]) == {"cailianpress_telegraph"}
    assert prov.last_report and any(r["status"] == "skipped" for r in prov.last_report)