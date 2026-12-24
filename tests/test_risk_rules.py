"""实时风控规则模板与虚拟撮合硬熔断测试（T-1256；临时账本/合成配置，快速）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang.config import load_config  # noqa: E402
from liang.data import sources  # noqa: E402
from liang.paper import broker_sim as BS  # noqa: E402
from liang.paper import risk_rules as RR  # noqa: E402
from liang.paper.ledger import Ledger  # noqa: E402
from liang.portfolio import risk as PR  # noqa: E402


def _cfg(tmp: Path, rules: dict | None = None) -> dict:
    cfg = load_config()
    cfg["_root"] = str(tmp)
    cfg["backtest"].update({"top_k": 2, "top_k_core": 2, "max_weight": 0.45,
                            "rebalance_days": 5, "initial_cash": 80000})
    cfg["backtest"].setdefault("short", {})["enabled"] = False
    cfg["paper"]["initial_cash"] = 80000
    if rules is not None:
        cfg.setdefault("risk", {})["rules"] = rules
    return cfg


def _daily(n_stocks: int = 8, n_days: int = 10, seed: int = 3) -> pd.DataFrame:
    return sources.make_synthetic_daily(n_stocks=n_stocks, n_days=n_days, seed=seed)


def _dates(daily: pd.DataFrame) -> list[pd.Timestamp]:
    return sorted(pd.DatetimeIndex(pd.to_datetime(daily["date"])).normalize().unique())


def _codes(daily: pd.DataFrame) -> list[str]:
    return sorted(daily["code"].astype(str).str.zfill(6).unique())


def _sig(ds: pd.Timestamp, rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    """rows: [(code, action, target_weight), ...]"""
    return pd.DataFrame([
        {"date": ds.strftime("%Y-%m-%d"), "code": c, "name": c, "action": act,
         "target_weight": tw, "ref_price": 10.0, "score": 1.0, "holding_type": "swing",
         "pool": "core", "strategy_id": "s1", "reason": "test"}
        for c, act, tw in rows
    ])


def test_max_buys_per_day_rejects_extra_buy_and_records_audit(tmp_path):
    cfg = _cfg(tmp_path, {"enabled": True, "max_buys_per_day": 1})
    daily = _daily()
    d = _dates(daily)
    codes = _codes(daily)
    L = Ledger(cfg)
    audit: list[dict] = []
    res = BS.run_paper(cfg, daily, date=d[5], ledger=L,
                       signal_df=_sig(d[5], [(codes[0], "买", 0.20), (codes[1], "买", 0.20)]),
                       audit=audit)
    assert res["skipped"] is False and not res.get("error")
    assert res["trades"] == 1 and res["buys"] == 1
    risk = res["risk"]
    assert risk["enabled"] is True
    assert risk["orders_today"] == 1 and risk["buys_today"] == 1
    assert risk["rejected"] == 1
    rej = risk["rejects"][0]
    assert rej["reason"] == "risk_max_buys_per_day" and rej["rule_value"] == 1
    assert rej["observed"] == 2 and rej["side"] == "buy"
    # 拒绝原因写入 audit 供一致性审计
    assert any(a.get("status") == "rejected" and a.get("reason") == "risk_max_buys_per_day"
               and a.get("code") == codes[1] for a in audit)
    # 被拒买单不成交、不建仓、不扣现金
    pos = L.get_positions(d[5])
    assert list(pos["code"]) == [codes[0]]
    assert len(L.trades(d[5])) == 1
    json.dumps(risk, ensure_ascii=False)
    L.close()


def test_max_orders_per_day_sell_first_then_buy_and_reject(tmp_path):
    cfg = _cfg(tmp_path, {"enabled": True, "max_orders_per_day": 2})
    daily = _daily()
    d = _dates(daily)
    codes = _codes(daily)
    L = Ledger(cfg)
    # day1：2 笔买入正好用满单日 2 笔上限（均成交）
    r1 = BS.run_paper(cfg, daily, date=d[5], ledger=L,
                      signal_df=_sig(d[5], [(codes[0], "买", 0.20), (codes[1], "买", 0.20)]))
    assert r1["trades"] == 2 and r1["risk"]["rejected"] == 0
    # day2：卖出优先（1 笔）→ 买 codes[2]（第 2 笔）→ 买 codes[3] 被单日笔数上限拒绝
    audit: list[dict] = []
    r2 = BS.run_paper(cfg, daily, date=d[6], ledger=L,
                      signal_df=_sig(d[6], [(codes[0], "卖", 0.0), (codes[2], "买", 0.20), (codes[3], "买", 0.20)]),
                      audit=audit)
    assert r2["trades"] == 2 and r2["sells"] == 1 and r2["buys"] == 1
    risk = r2["risk"]
    assert risk["orders_today"] == 2 and risk["sells_today"] == 1 and risk["buys_today"] == 1
    assert risk["rejected"] == 1
    rej = risk["rejects"][0]
    assert rej["reason"] == "risk_max_orders_per_day" and rej["code"] == codes[3]
    assert rej["rule_value"] == 2 and rej["observed"] == 3
    assert any(a.get("reason") == "risk_max_orders_per_day" and a.get("code") == codes[3] for a in audit)
    # 卖出正常成交、原持仓已清；被拒买单未建仓
    pos = L.get_positions(d[6])
    assert set(pos["code"]) == {codes[1], codes[2]}
    L.close()


def test_concentration_rejects_buy_but_never_blocks_sell(tmp_path):
    cfg = _cfg(tmp_path, {"enabled": True, "max_weight_per_stock": 0.30})
    daily = _daily()
    d = _dates(daily)
    codes = _codes(daily)
    L = Ledger(cfg)
    # 目标权重 0.45 × 权益 80000 = 36000 → 成交后占比约 45% > 30% → 拒绝
    audit: list[dict] = []
    r = BS.run_paper(cfg, daily, date=d[5], ledger=L,
                     signal_df=_sig(d[5], [(codes[0], "买", 0.45)]), audit=audit)
    assert r["trades"] == 0 and r["buys"] == 0
    risk = r["risk"]
    assert risk["rejected"] == 1
    rej = risk["rejects"][0]
    assert rej["reason"] == "risk_concentration" and rej["rule"] == "max_weight_per_stock"
    assert rej["rule_value"] == pytest.approx(0.30)
    obs = rej["observed"]
    assert 0.40 <= obs <= 0.46
    assert any(a.get("reason") == "risk_concentration" for a in audit)
    assert len(L.get_positions(d[5])) == 0 and len(L.trades(d[5])) == 0
    L.close()

    # 已有超限持仓的卖出/减仓不被集中度阻断
    cfg2 = _cfg(tmp_path / "sell_ok", {"enabled": False})
    daily2 = _daily()
    codes2 = _codes(daily2)
    L2 = Ledger(cfg2)
    r_buy = BS.run_paper(cfg2, daily2, date=d[5], ledger=L2,
                         signal_df=_sig(d[5], [(codes2[0], "买", 0.45)]))
    assert r_buy["trades"] == 1
    # 开启极低集中度上限（0.05），此时持仓占比远超上限；卖出仍必须放行
    cfg2["risk"]["rules"] = {"enabled": True, "max_weight_per_stock": 0.05}
    audit2: list[dict] = []
    r_sell = BS.run_paper(cfg2, daily2, date=d[6], ledger=L2,
                          signal_df=_sig(d[6], [(codes2[0], "卖", 0.0), (codes2[1], "买", 0.20)]),
                          audit=audit2)
    assert r_sell["sells"] == 1 and r_sell["buys"] == 0
    assert len(L2.get_positions(d[6])) == 0
    assert any(x["reason"] == "risk_concentration" for x in r_sell["risk"]["rejects"])
    assert any(a.get("reason") == "risk_concentration" and a.get("side") == "buy" for a in audit2)
    L2.close()


def test_rules_disabled_keep_old_behavior(tmp_path):
    daily = _daily()
    d = _dates(daily)
    codes = _codes(daily)
    rows = [(codes[0], "买", 0.20), (codes[1], "买", 0.20)]

    cfg_old = _cfg(tmp_path / "old")
    cfg_old.get("risk", {}).pop("rules", None)
    L_old = Ledger(cfg_old)
    r_old = BS.run_paper(cfg_old, daily, date=d[5], ledger=L_old, signal_df=_sig(d[5], rows))
    L_old.close()

    cfg_off = _cfg(tmp_path / "off", {"enabled": False, "max_buys_per_day": 1, "max_weight_per_stock": 0.01})
    L_off = Ledger(cfg_off)
    audit: list[dict] = []
    r_off = BS.run_paper(cfg_off, daily, date=d[5], ledger=L_off, signal_df=_sig(d[5], rows), audit=audit)
    L_off.close()

    assert r_old["trades"] == r_off["trades"] == 2
    assert r_old["equity"] == pytest.approx(r_off["equity"])
    assert r_off["risk"]["enabled"] is False and r_off["risk"]["rejected"] == 0
    assert not any(str(a.get("reason", "")).startswith("risk_") for a in audit)
    # 默认配置（configs/base.yaml）必须 enabled=false
    base_cfg = load_config()
    assert base_cfg["risk"]["rules"]["enabled"] is False
    assert RR.load_rules(base_cfg)[0]["enabled"] is False


def test_idempotent_rerun_no_duplicate_fills_or_rejects(tmp_path):
    cfg = _cfg(tmp_path, {"enabled": True, "max_buys_per_day": 1})
    daily = _daily()
    d = _dates(daily)
    codes = _codes(daily)
    L = Ledger(cfg)
    sig = _sig(d[5], [(codes[0], "买", 0.20), (codes[1], "买", 0.20)])
    audit: list[dict] = []
    r1 = BS.run_paper(cfg, daily, date=d[5], ledger=L, signal_df=sig, audit=audit)
    n_audit = len(audit)
    assert r1["trades"] == 1 and r1["risk"]["rejected"] == 1
    r2 = BS.run_paper(cfg, daily, date=d[5], ledger=L, signal_df=sig, audit=audit)
    assert r2["skipped"] is True and r2["reason"] == "already_done"
    assert r2["risk"]["rejected"] == 0 and r2["risk"]["skipped"] is True
    assert len(audit) == n_audit
    assert len(L.trades(d[5])) == 1 and len(L.get_positions(d[5])) == 1
    L.close()


def test_invalid_config_safe_degrade(tmp_path):
    # 非法数值：忽略为不限，不崩溃、不误拒绝，并给出 warnings
    cfg = _cfg(tmp_path / "bad1", {"enabled": True, "max_buys_per_day": "abc",
                                   "max_orders_per_day": -3, "max_weight_per_stock": "x",
                                   "max_order_amount": None, "min_cash_reserve": -1})
    daily = _daily()
    d = _dates(daily)
    codes = _codes(daily)
    L = Ledger(cfg)
    audit: list[dict] = []
    r = BS.run_paper(cfg, daily, date=d[5], ledger=L,
                     signal_df=_sig(d[5], [(codes[0], "买", 0.20), (codes[1], "买", 0.20)]), audit=audit)
    assert r["trades"] == 2 and r["risk"]["rejected"] == 0
    assert r["risk"]["enabled"] is True
    assert r["risk"]["warnings"]
    L.close()

    # rules 不是字典：整体降级为关闭
    cfg2 = _cfg(tmp_path / "bad2", "oops")
    rules, warns = RR.load_rules(cfg2)
    assert rules["enabled"] is False and warns
    assert PR.rules_enabled(cfg2) is False
    res = RR.evaluate_order(cfg2, "buy", codes[0], amount=999999, equity=80000)
    assert res["allow"] is True and res["reason"] == "ok"
    json.dumps(res, ensure_ascii=False)


def test_order_amount_min_cash_sell_override_and_engine_fields(tmp_path):
    cfg = _cfg(tmp_path, {"enabled": True, "max_order_amount": 20000, "min_cash_reserve": 5000})
    # 单笔金额超限
    ev = RR.evaluate_order(cfg, "buy", "600000", amount=25000, equity=80000, cash_after=55000)
    assert ev["allow"] is False and ev["reason"] == "risk_max_order_amount"
    assert ev["rule"] == "max_order_amount" and ev["rule_value"] == 20000 and ev["observed"] == 25000
    json.dumps(ev, ensure_ascii=False)
    # 现金保留不足
    ev2 = RR.evaluate_order(cfg, "buy", "600000", amount=10000, equity=80000, cash_after=4000)
    assert ev2["allow"] is False and ev2["reason"] == "risk_min_cash_reserve"
    assert ev2["rule_value"] == 5000 and ev2["observed"] == 4000
    # 卖出默认豁免金额限制；显式 enforce_sell_limits=true 才生效
    ev3 = RR.evaluate_order(cfg, "sell", "600000", amount=50000, equity=80000)
    assert ev3["allow"] is True and ev3["rule"] is None
    cfg2 = _cfg(tmp_path / "sell_limited", {"enabled": True, "max_order_amount": 20000, "enforce_sell_limits": True})
    ev4 = RR.evaluate_order(cfg2, "sell", "600000", amount=50000, equity=80000)
    assert ev4["allow"] is False and ev4["reason"] == "risk_max_order_amount"
    # 无状态计数接口 + 集中度计算依据
    cfg3 = _cfg(tmp_path / "conc", {"enabled": True, "max_weight_per_stock": 0.25, "max_buys_per_day": 1})
    ev5 = RR.evaluate_order(cfg3, "buy", "600000", amount=45000, equity=80000)
    assert ev5["allow"] is False and ev5["reason"] == "risk_concentration"
    det = ev5["details"]
    assert det["projected_weight"] == pytest.approx(45000 / 80000, rel=1e-6)
    assert det["current_position_value"] == 0.0 and det["order_amount"] == 45000
    ev6 = RR.evaluate_order(cfg3, "buy", "600000", amount=10000, equity=80000,
                            positions={"600000": 12000}, current_position_value=None)
    assert ev6["allow"] is False and ev6["details"]["current_position_value"] == 12000
    ev7 = RR.evaluate_order(cfg3, "buy", "600000", amount=10000, equity=80000, buys_today=1)
    assert ev7["allow"] is False and ev7["reason"] == "risk_max_buys_per_day"

    # portfolio.risk 薄适配入口
    assert PR.rules_enabled(cfg) is True
    eng = PR.make_rule_engine(cfg, date="2025-01-02", equity=80000, cash=80000)
    assert eng.evaluate_order("buy", "600000", amount=10000)["allow"] is True
    ev8 = PR.evaluate_paper_order(cfg, "buy", "600000", amount=10000, equity=80000, cash_after=80000)
    assert ev8["allow"] is True and ev8["reason"] == "ok"