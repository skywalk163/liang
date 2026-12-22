"""T-15 虚拟模拟盘（信号/台账/虚拟撮合/手工回填对照）单元测试。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang.backtest import costs as cost_mod  # noqa: E402
from liang.config import load_config  # noqa: E402
from liang.data import sources  # noqa: E402
from liang.paper import broker_sim as BS  # noqa: E402
from liang.paper import ledger as LG  # noqa: E402
from liang.paper import signals as SIG  # noqa: E402


def _cfg(tmp: Path) -> dict:
    cfg = load_config()
    cfg["_root"] = str(tmp)
    cfg["backtest"].update({"top_k": 2, "top_k_core": 2, "max_weight": 0.45, "rebalance_days": 5,
                            "initial_cash": 80000})
    cfg["backtest"]["short"]["enabled"] = False
    cfg["paper"]["initial_cash"] = 80000
    return cfg


def _daily():
    return sources.make_synthetic_daily(n_stocks=8, n_days=40, seed=3)


def _dates(daily):
    return sorted(pd.to_datetime(daily["date"]).dt.normalize().unique())


def test_signal_fields_and_blind_replay(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily()
    ts = _dates(daily)[30]
    sig = SIG.generate_signal(cfg, daily, ts)
    assert list(sig.columns) == SIG.SIGNAL_COLS
    assert len(sig) == 2  # top_k=2
    assert (sig["action"] == "买").all()
    assert (sig["target_weight"] <= 0.45 + 1e-9).all()
    assert sig["target_weight"].sum() <= 1.0 + 1e-9
    assert (sig["ref_price"] > 0).all()
    # 盲测：篡改未来数据，信号完全不变
    d2 = daily.copy()
    d2["date"] = pd.to_datetime(d2["date"]).dt.normalize()
    fut = d2["date"] > ts
    d2.loc[fut, ["open", "high", "low", "close"]] *= 10.0
    sig2 = SIG.generate_signal(cfg, d2, ts)
    pd.testing.assert_frame_equal(sig, sig2)
    # 写文件并读回
    paths = SIG.write_signal(sig, cfg, ts)
    assert Path(paths["csv"]).exists() and Path(paths["md"]).exists()
    md = Path(paths["md"]).read_text(encoding="utf-8")
    assert "盘后信号" in md and "目标权重" in md and "买" in md
    back = SIG.load_signal(cfg, ts)
    assert len(back) == len(sig) and list(back["code"]) == list(sig["code"])
    assert ts.strftime("%Y-%m-%d") in SIG.list_signal_dates(cfg)


def test_signal_sell_actions_with_holdings(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily()
    ts = _dates(daily)[30]
    sig = SIG.generate_signal(cfg, daily, ts)
    held = pd.DataFrame({"code": ["999999"] + [sig["code"].iloc[0]], "shares": [500, 100],
                         "holding_type": ["swing", "core"], "entry_date": ["2023-01-01", "2023-01-01"]})
    # 999999 不在当日行情里也不在打分里 → 不产生信号行；已持有的 sig 第一只 → 持有
    sig2 = SIG.generate_signal(cfg, daily, ts, holdings=held)
    row0 = sig2[sig2["code"] == sig["code"].iloc[0]].iloc[0]
    assert row0["action"] == "持有" and row0["holding_type"] == "core"


def test_paper_buy_then_mark_and_idempotent(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily()
    d = _dates(daily)
    d1, d2, d3 = d[29], d[30], d[31]
    sig = SIG.generate_signal(cfg, daily, d1)
    SIG.write_signal(sig, cfg, d1)
    L = LG.Ledger(cfg)
    res = BS.run_paper(cfg, daily, date=d2, ledger=L)
    assert res["skipped"] is False and res["missed"] is False
    assert res["trades"] >= 1 and res["buys"] == res["trades"] and res["sells"] == 0
    costs = cost_mod.CostModel.from_cfg(cfg)
    day2 = daily[pd.to_datetime(daily["date"]).dt.normalize() == pd.Timestamp(d2)].set_index("code")
    tr = L.trades(d2)
    assert len(tr) == res["trades"]
    # 成交价 = 当日开盘价 × (1+滑点)；整手 100 股
    for _, t in tr.iterrows():
        op = float(day2.at[t["code"], "open"])
        exp_px = cost_mod.fill_price(op, "buy", costs)
        assert t["price"] == pytest.approx(exp_px, rel=1e-9)
        assert int(t["shares"]) % 100 == 0 and t["shares"] > 0
        assert t["fees"] == pytest.approx(cost_mod.trade_fee(t["amount"], "buy", costs), rel=1e-9)
    # 现金/净值会计恒等式
    spent = float((tr["amount"] + tr["fees"]).sum())
    acc = L.get_account(d2)
    assert acc["cash"] == pytest.approx(80000 - spent, abs=1e-6)
    pos = L.get_positions(d2)
    mv = sum(float(day2.at[r["code"], "close"]) * r["shares"] for _, r in pos.iterrows())
    assert acc["market_value"] == pytest.approx(mv, abs=1e-6)
    assert acc["equity"] == pytest.approx(acc["cash"] + acc["market_value"], abs=1e-6)
    # 幂等：重复运行跳过，账户不变
    res2 = BS.run_paper(cfg, daily, date=d2, ledger=L)
    assert res2["skipped"] is True
    assert len(L.equity_series()) == 1
    assert L.get_account(d2)["equity"] == acc["equity"]
    # 次日：先卖后买（若信号有卖）；这里只验证净值曲线推进
    res3 = BS.run_paper(cfg, daily, date=d3, ledger=L)
    assert res3["skipped"] is False
    assert len(L.equity_series()) == 2
    L.close()


def test_paper_sell_execution_and_pnl(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily()
    d = _dates(daily)
    d1, d2, d3 = d[29], d[30], d[31]
    L = LG.Ledger(cfg)
    # 第一日：信号手工指定买 1 只
    code = sorted(daily["code"].astype(str).str.zfill(6).unique())[0]
    sig1 = pd.DataFrame([{"date": d1.strftime("%Y-%m-%d"), "code": code, "name": code, "action": "买",
                          "target_weight": 0.4, "ref_price": 10.0, "score": 1.0, "holding_type": "swing",
                          "pool": "core", "strategy_id": "s1", "reason": "test"}])
    SIG.write_signal(sig1, cfg, d1)
    r2 = BS.run_paper(cfg, daily, date=d2, ledger=L)
    assert r2["buys"] == 1
    pos = L.get_positions(d2)
    sh = int(pos.iloc[0]["shares"])
    # 第二日：信号卖
    sig2 = pd.DataFrame([{"date": d2.strftime("%Y-%m-%d"), "code": code, "name": code, "action": "卖",
                          "target_weight": 0.0, "ref_price": 10.0, "score": 0.0, "holding_type": "swing",
                          "pool": "core", "strategy_id": "s1", "reason": "跌出TopK"}])
    SIG.write_signal(sig2, cfg, d2)
    r3 = BS.run_paper(cfg, daily, date=d3, ledger=L)
    assert r3["sells"] == 1 and r3["n_positions"] == 0
    tr3 = L.trades(d3)
    t = tr3.iloc[0]
    costs = cost_mod.CostModel.from_cfg(cfg)
    day3 = daily[pd.to_datetime(daily["date"]).dt.normalize() == pd.Timestamp(d3)].set_index("code")
    op = float(day3.at[code, "open"])
    assert t["price"] == pytest.approx(cost_mod.fill_price(op, "sell", costs), rel=1e-9)
    assert int(t["shares"]) == sh
    assert t["pnl"] == pytest.approx((t["price"] - pos.iloc[0]["cost_price"]) * sh - t["fees"], rel=1e-6)
    acc2, acc3 = L.get_account(d2), L.get_account(d3)
    assert acc3["cash"] == pytest.approx(acc2["cash"] + t["amount"] - t["fees"], abs=1e-6)
    assert acc3["equity"] == pytest.approx(acc3["cash"], abs=1e-6)
    L.close()


def test_paper_auto_signal_when_missing(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily()
    d = _dates(daily)
    L = LG.Ledger(cfg)
    res = BS.run_paper(cfg, daily, date=d[30], ledger=L)  # 无信号文件 → 自动生成 d[29] 信号
    assert res["skipped"] is False and res["trades"] >= 1
    assert d[29].strftime("%Y-%m-%d") in SIG.list_signal_dates(cfg)
    L.close()


def test_manual_fill_and_comparison(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily()
    d = _dates(daily)
    d1, d2 = d[30], d[31]
    sig = SIG.generate_signal(cfg, daily, d1)
    SIG.write_signal(sig, cfg, d1)
    L = LG.Ledger(cfg)
    res = BS.run_paper(cfg, daily, date=d2, ledger=L)
    eq_before = L.get_account(d2)["equity"]
    code = str(sig["code"].iloc[0])
    ref = float(sig["ref_price"].iloc[0])
    rec = BS.record_manual_fill(cfg, d2, code, "buy", price=ref * 1.01, shares=100, note="手工", ledger=L)
    assert rec["ref_date"] == d1.strftime("%Y-%m-%d")
    assert rec["ref_price"] == pytest.approx(ref)
    assert rec["slippage_bp"] == pytest.approx(100.0, abs=1e-6)  # 买贵 1% → +100bp 不利
    rec2 = BS.record_manual_fill(cfg, d2, code, "sell", price=ref * 0.99, shares=100, ledger=L)
    assert rec2["slippage_bp"] == pytest.approx(100.0, abs=1e-6)
    # 手工成交不计入虚拟账户净值
    assert L.get_account(d2)["equity"] == pytest.approx(eq_before)
    cmp = BS.compare_manual_vs_signal(cfg, ledger=L, date=d2)
    assert len(cmp) == 2
    buy_row = cmp[cmp["side"] == "buy"].iloc[0]
    assert np.isfinite(buy_row["auto_price"]) and np.isfinite(buy_row["diff_vs_auto_bp"])
    assert buy_row["auto_price"] == pytest.approx(res["equity"] and L.trades(d2).iloc[0]["price"], rel=1e-12)
    L.close()


def test_missed_recording(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily()
    L = LG.Ledger(cfg)
    res = BS.run_paper(cfg, daily, date="2023-01-01", ledger=L)  # 非交易日
    assert res["error"] == "no_data" and res["missed"] is True
    ms = L.missed("2023-01-01")
    assert len(ms) == 1 and ms.iloc[0]["stage"] == "paper"
    BS.run_paper(cfg, daily, date="2023-01-01", ledger=L)  # 去重
    assert len(L.missed()) == 1
    L.close()