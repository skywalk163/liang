"""T-1223：另类数据抽象接口 AlternativeDataProvider 的单元测试。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang.data import alternative as ALT  # noqa: E402


def _rows() -> list[dict]:
    return [
        # date, available_date, code, feature, value, source
        {"date": "2024-01-02", "available_date": "2024-01-02", "code": "600000",
         "feature": "sentiment_score", "value": 0.5, "source": "news"},
        {"date": "2024-01-02", "available_date": "2024-01-03", "code": "600000",
         "feature": "sentiment_score", "value": 0.7, "source": "news"},
        {"date": "2024-01-03", "available_date": "2024-01-04", "code": "000001",
         "feature": "sentiment_score", "value": -0.2, "source": "news"},
        {"date": "2024-01-04", "available_date": "2024-01-05", "code": "000001",
         "feature": "news_count", "value": 12, "source": "news"},
    ]


def _make_dir(tmp_path: Path, name: str = "news") -> Path:
    d = tmp_path / "data" / "alternative" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def test_alt_cols_and_empty_schema():
    assert ALT.ALT_COLS == ["date", "available_date", "code", "feature", "value", "source"]
    empty = ALT.LocalAlternativeProvider("news", cfg={"_root": "/nonexistent_zzz"}).fetch()
    assert empty.empty and list(empty.columns) == ALT.ALT_COLS


def test_local_read_csv_parquet_json_and_filters(tmp_path):
    d = _make_dir(tmp_path)
    rows = _rows()
    pd.DataFrame(rows[:2]).to_csv(d / "part1.csv", index=False, encoding="utf-8")
    pd.DataFrame(rows[2:3]).to_parquet(d / "part2.parquet", index=False)
    (d / "sub").mkdir()
    (d / "sub" / "part3.json").write_text(
        json.dumps({"records": rows[3:]}, ensure_ascii=False), encoding="utf-8")
    prov = ALT.LocalAlternativeProvider("news", cfg={"_root": str(tmp_path)})
    df = prov.fetch()
    assert list(df.columns) == ALT.ALT_COLS
    assert len(df) == 4
    assert df["code"].map(len).eq(6).all()
    assert pd.api.types.is_datetime64_any_dtype(df["date"])
    assert pd.api.types.is_datetime64_any_dtype(df["available_date"])

    # start/end 按数据日期闭区间
    sub = prov.fetch(start="2024-01-03", end="2024-01-03")
    assert len(sub) == 1 and sub.iloc[0]["code"] == "000001"
    # codes 过滤（兼容 sh600000 / 600000.SH 写法）
    one = prov.fetch(codes=["sh600000"])
    assert len(one) == 2 and set(one["code"]) == {"600000"}
    # asof point-in-time：2024-01-02 当日不可见 available_date=2024-01-03 的未来行
    pit = prov.fetch(asof="2024-01-02")
    assert len(pit) == 1
    assert (pit["available_date"] <= pd.Timestamp("2024-01-02")).all()
    assert 0.7 not in set(pit["value"])


def test_chinese_aliases_and_default_source(tmp_path):
    d = _make_dir(tmp_path, name="sat")
    df = pd.DataFrame({
        "日期": ["2024-02-01"], "可用日期": ["2024-02-02"], "股票代码": ["sz000001"],
        "指标": ["parking_lot_count"], "数值": ["123.5"],
    })
    df.to_csv(d / "cn.csv", index=False, encoding="utf-8")
    prov = ALT.LocalAlternativeProvider("sat", cfg={"_root": str(tmp_path)})
    out = prov.fetch()
    assert len(out) == 1
    assert out.iloc[0]["code"] == "000001"
    assert out.iloc[0]["feature"] == "parking_lot_count"
    assert out.iloc[0]["value"] == pytest.approx(123.5)
    assert out.iloc[0]["source"] == "sat"  # source 缺省填 provider name


def test_corrupt_and_missing_files_return_empty(tmp_path):
    d = _make_dir(tmp_path)
    (d / "broken.csv").write_text("not,a,valid\n1,2\n", encoding="utf-8")
    (d / "broken.parquet").write_bytes(b"not a parquet")
    (d / "broken.json").write_text("{bad json", encoding="utf-8")
    prov = ALT.LocalAlternativeProvider("news", cfg={"_root": str(tmp_path)})
    out = prov.fetch()
    assert out.empty and list(out.columns) == ALT.ALT_COLS
    # 目录不存在同样返回空 schema
    missing = ALT.LocalAlternativeProvider("nothing", cfg={"_root": str(tmp_path)})
    out2 = missing.fetch()
    assert out2.empty and list(out2.columns) == ALT.ALT_COLS


def test_filter_point_in_time_and_missing_dates():
    df = pd.DataFrame(_rows())
    prov = ALT.LocalAlternativeProvider("news", cfg={"_root": "/tmp/none"})
    assert prov.filter_point_in_time(df, None).equals(df)
    pit = prov.filter_point_in_time(df, "2024-01-03")
    assert len(pit) == 2
    assert pit["available_date"].max() <= pd.Timestamp("2024-01-03")
    # available_date 缺失/非法行在 asof 过滤时保守丢弃
    bad = pd.DataFrame({
        "date": ["2024-01-01", "2024-01-02", None],
        "available_date": [None, "bad-date", "2024-01-02"],
        "code": ["600000", "600000", "600000"],
        "feature": ["f", "f", "f"], "value": [1.0, 2.0, 3.0], "source": ["s", "s", "s"],
    })
    out = prov.filter_point_in_time(bad, "2024-01-02")
    assert len(out) == 1 and out.iloc[0]["value"] == 3.0
    # 空表 / 缺 available_date 列安全返回空 schema
    assert prov.filter_point_in_time(pd.DataFrame(), "2024-01-02").empty
    assert list(prov.filter_point_in_time(pd.DataFrame({"date": ["2024-01-01"]}), "2024-01-02").columns) == ALT.ALT_COLS


def test_to_panel_dimensions_and_missing_safety():
    prov = ALT.LocalAlternativeProvider("news", cfg={"_root": "/tmp/none"})
    df = pd.DataFrame([
        {"date": "2024-01-02", "available_date": "2024-01-02", "code": "600000", "feature": "sentiment_score", "value": 0.5},
        {"date": "2024-01-02", "available_date": "2024-01-02", "code": "000001", "feature": "sentiment_score", "value": 0.2},
        {"date": "2024-01-03", "available_date": "2024-01-03", "code": "600000", "feature": "sentiment_score", "value": 0.8},
        {"date": "2024-01-03", "available_date": "2024-01-03", "code": "600000", "feature": "news_count", "value": 10},
    ])
    p = prov.to_panel(df, feature="sentiment_score")
    assert p.shape == (2, 2)
    assert list(p.columns) == ["000001", "600000"]
    assert pd.isna(p.loc[pd.Timestamp("2024-01-03"), "000001"])  # 缺失安全（NaN 而非报错）
    assert p.loc[pd.Timestamp("2024-01-03"), "600000"] == pytest.approx(0.8)
    p2 = prov.to_panel(df, feature="news_count")
    assert p2.shape == (1, 1)
    with pytest.raises(ValueError):
        prov.to_panel(df)  # 多 feature 未指定不静默混合
    # 空表 -> 空 DataFrame
    assert prov.to_panel(pd.DataFrame()).empty
    assert prov.to_panel(None).empty


def test_registry_register_get_list_duplicate_and_decorator():
    reg = ALT.ProviderRegistry()
    p1 = ALT.LocalAlternativeProvider("news", cfg={"_root": "/tmp/none"})
    assert reg.register(p1) is p1
    assert reg.get("news") is p1
    assert reg.names() == ["news"] and reg.list() == ["news"]
    with pytest.raises(ValueError):
        reg.register(p1)
    with pytest.raises(KeyError):
        reg.get("missing")

    class MyProvider(ALT.AlternativeDataProvider):
        name = "my"

        @property
        def schema(self):
            return list(ALT.ALT_COLS)

        def fetch(self, start=None, end=None, codes=None, asof=None):
            return ALT._empty_alt()

    reg.register(MyProvider)
    assert "my" in reg.names()
    assert reg.get("my") is MyProvider

    reg2 = ALT.ProviderRegistry()

    @reg2.register
    class Another(MyProvider):
        name = "another"

    @reg2.register("explicit")
    class Third(MyProvider):
        name = "third"

    assert reg2.names() == ["another", "explicit"]
    assert reg2.get("another") is Another
    assert reg2.get("explicit") is Third


def test_default_registry_and_placeholder_providers():
    names = ALT.list_providers()
    for nm in ("news_sentiment", "satellite_imagery", "logistics"):
        assert nm in names
        prov = ALT.get_provider(nm)
        assert prov.name == nm
        assert list(prov.schema) == ALT.ALT_COLS
        with pytest.raises(NotImplementedError):
            prov.fetch()
        with pytest.raises(NotImplementedError):
            prov.fetch(start="2024-01-01", asof="2024-01-02")
    assert ALT.NewsSentimentProvider().name == "news_sentiment"
    assert ALT.SatelliteImageryProvider().name == "satellite_imagery"
    assert ALT.LogisticsProvider().name == "logistics"
    # 外部注入已配置 source 时可透传
    class FakeProv(ALT.AlternativeDataProvider):
        name = "fake"

        @property
        def schema(self):
            return list(ALT.ALT_COLS)

        def fetch(self, start=None, end=None, codes=None, asof=None):
            return pd.DataFrame(_rows())

    out = ALT.NewsSentimentProvider(source=FakeProv()).fetch(asof="2024-01-02")
    assert len(out) == 4