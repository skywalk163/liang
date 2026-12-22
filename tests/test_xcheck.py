import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from liang.backtest import xcheck  # noqa: E402
from liang.config import load_config  # noqa: E402
from liang.data import sources  # noqa: E402


def test_vectorized_topk_equity_runs():
    df = sources.make_synthetic_daily(n_stocks=12, n_days=30, seed=4)
    dates = sorted(df["date"].unique())
    codes = sorted(df["code"].unique())
    smap = {c: float(i) for i, c in enumerate(codes)}
    nav = xcheck.vectorized_topk_equity(df, lambda d: pd.Series(smap), dates, top_k=4, rebalance=5, initial=100000.0)
    assert len(nav) == len(dates)
    assert (nav > 0).all()
    assert nav.iloc[-1] != 100000.0


def test_engine_vs_vectorized_xcheck(tmp_path):
    df = sources.make_synthetic_daily(n_stocks=16, n_days=50, seed=12)
    dates = sorted(df["date"].unique())
    codes = sorted(df["code"].unique())
    close = df.pivot_table(index="date", columns="code", values="close").sort_index()

    def score_fn(d):
        idx = close.index.get_loc(pd.Timestamp(d))
        if idx < 5:
            return pd.Series(dtype=float)
        return close.iloc[idx] / close.iloc[idx - 5] - 1.0

    cfg = load_config()
    cfg["_root"] = str(tmp_path)
    cfg["backtest"].update({"top_k": 5, "rebalance_days": 5, "initial_cash": 80000})
    cfg["universe"]["ext"].update({"enabled": False})
    # 核心池=全部（xcheck 不依赖磁盘 aux）
    res = xcheck.run_xcheck(cfg, df, score_fn, top_k=5, rebalance=5)
    assert res["days"] > 20
    assert res["engine_trades"] > 0
    assert res["corr"] > 0.90, res
    assert res["diff_nav"] < 0.15, res
    assert res["passed"] is True
    p = xcheck.write_xcheck_report(cfg, res, tag="test")
    txt = Path(p).read_text(encoding="utf-8")
    assert "PASS" in txt and "相关系数" in txt and p.name == "xcheck_test.md"