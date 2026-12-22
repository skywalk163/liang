"""T-12 模型评估与防过拟合检查 的单元测试。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang.config import load_config  # noqa: E402
from liang.data import sources  # noqa: E402
from liang.model import evaluate as EV  # noqa: E402
from liang.model import lgbm as M  # noqa: E402

FAST = {**M.QUICK_PARAMS, "n_estimators": 25, "min_child_samples": 10}


def _cfg(tmp: Path) -> dict:
    cfg = load_config()
    cfg["_root"] = str(tmp)
    cfg["backtest"].update({"top_k": 8, "top_k_core": 6, "rebalance_days": 5, "initial_cash": 80000,
                            "max_weight": 0.25})
    cfg["backtest"]["short"]["enabled"] = False
    return cfg


def _daily() -> pd.DataFrame:
    return sources.make_synthetic_daily(n_stocks=16, n_days=240, seed=21)


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("s3")
    cfg = _cfg(tmp)
    daily = _daily()
    pred, infos = M.walk_forward_train(daily, horizon=5, step=40, train_min_days=100,
                                       train_window_days=200, params=FAST, return_info=True)
    return {"cfg": cfg, "daily": daily, "pred": pred, "infos": infos, "tmp": tmp}

# ---------------------------------------------------------------------------
def test_aggregate_importance_top_n_and_sorting():
    infos = [
        {"feature_importance": {"a": 10.0, "b": 5.0, "c": 1.0}},
        {"feature_importance": {"a": 30.0, "b": 5.0, "c": 3.0}},
    ]
    imp = EV.aggregate_importance(infos, top_n=2)
    assert list(imp["feature"]) == ["a", "b"]
    assert imp["gain"].iloc[0] == pytest.approx(20.0)
    assert imp["pct"].sum() <= 1.0 + 1e-9
    assert EV.aggregate_importance([]).empty


def test_oos_ic_and_yearly_excess_table(ctx):
    daily, pred = ctx["daily"], ctx["pred"]
    m = EV.oos_ic(pred, daily, horizon=5)
    assert m["n"] > 0 and -1.0 <= m["mean_ic"] <= 1.0
    from liang.strategies import baselines as B
    sfn = M.make_lgbm_score_fn(pred)
    res, _ = B.run_backtest(ctx["cfg"], daily, sfn, strategy_id="lgbm", report=False)
    yt = EV.yearly_excess_table(res)
    assert len(yt) >= 1
    assert {"year", "strategy", "benchmark", "excess", "max_drawdown"}.issubset(yt.columns)
    assert yt["excess"].notna().all()
    assert yt["year"].is_unique


def test_shuffle_label_ic_near_zero(tmp_path):
    daily = _daily()
    r = EV.shuffle_label_ic(daily, horizon=5, params=FAST, seed=1)
    assert r["n"] > 0
    assert abs(r["shuffled_ic"]) < 0.15, f"随机标签 IC 偏离 0：{r['shuffled_ic']}"


def test_cost_sensitivity_monotonic_in_slippage(ctx):
    tab = EV.cost_sensitivity(ctx["cfg"], ctx["daily"], ctx["pred"], slippages=(0.0005, 0.001, 0.002))
    assert len(tab) == 3 and list(tab["slippage"]) == [0.0005, 0.001, 0.002]
    assert tab["annual_return"].is_monotonic_decreasing or (
        tab["final_equity"].iloc[0] >= tab["final_equity"].iloc[-1] - 1e-6)
    assert (tab["final_equity"].iloc[0] >= tab["final_equity"].iloc[-1] - 1e-6)


def test_full_s3_eval_report(ctx):
    out = ctx["tmp"] / "outputs" / "s3_eval_test.md"
    concl = EV.full_s3_eval(ctx["cfg"], ctx["daily"], pred=ctx["pred"], params=FAST,
                            horizon=5, step=40, train_min_days=100, train_window_days=200,
                            out_path=out)
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    for sec in ("结论：", "特征重要性 Top20", "样本内 vs 样本外 IC", "分年度超额表",
                "消融与随机标签", "成本敏感性"):
        assert sec in text, f"报告缺少章节：{sec}"
    assert concl["verdict"] in ("通过", "不通过")
    assert isinstance(concl["passed"], bool)
    # 通过时必须满足样本外超额 > 5%，不通过时必须写明原因
    if concl["passed"]:
        assert concl["excess_annual"] > 0.05
    else:
        assert "原因：" in text
    assert len(concl["cost"]) == 3
    assert len(concl["yearly"]) >= 1
    assert len(concl["importance"]) <= 20