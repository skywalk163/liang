"""T-1285 策略规格表与在线策略打分路由 单元测试（tmp_path、全离线快速）。"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liang.config import load_config  # noqa: E402
from liang.data import sources  # noqa: E402
from liang.paper import signals as SIG  # noqa: E402
from liang.strategies import baselines as B  # noqa: E402
from liang.strategies import registry as RG  # noqa: E402
from liang.strategies import scoring as SC  # noqa: E402


def _load_pipeline():
    spec = importlib.util.spec_from_file_location("liang_research_pipeline", ROOT / "research" / "pipeline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = _load_pipeline()


def _cfg(tmp: Path, **research) -> dict:
    cfg = load_config()
    cfg["_root"] = str(tmp)
    cfg["research"].update({"max_new_candidates_per_week": 3, "max_promotions_per_month": 2,
                            "daily_time_limit_min": 120, "experiment_log": "docs/实验记录.md"})
    cfg["research"].update(research)
    return cfg


def _daily(n_stocks: int = 12, n_days: int = 100, seed: int = 5) -> pd.DataFrame:
    return sources.make_synthetic_daily(n_stocks=n_stocks, n_days=n_days, seed=seed)


def _last_date(daily: pd.DataFrame) -> pd.Timestamp:
    return pd.Timestamp(pd.to_datetime(daily["date"]).max()).normalize()


def _online(reg: RG.StrategyRegistry, sid: str, weight: float = 1.0) -> None:
    if reg.get(sid) is None:
        reg.register(sid, name=sid, weight=0.0)
    reg.update(sid, status="online", weight=weight)


def test_registry_specs_crud_migration_and_idempotency(tmp_path):
    cfg = _cfg(tmp_path / "main")
    reg = RG.StrategyRegistry(cfg)
    reg.register("sid_a", name="A")
    assert reg.get_spec("sid_a") is None
    assert reg.list_specs(status="online") == []

    spec = {"version": 1, "kind": "factor_weight", "names": ["rev_20", "vol_20"],
            "weights": {"rev_20": 0.6, "vol_20": 0.4}}
    with pytest.raises(KeyError):
        reg.set_spec("nope", spec)  # 未登记策略明确报错
    with pytest.raises(ValueError):
        reg.set_spec("sid_a", {"bad": object()})  # 不可 JSON 序列化
    with pytest.raises(ValueError):
        reg.set_spec("sid_a", ["not", "dict"])  # 非 dict

    r1 = reg.set_spec("sid_a", spec)
    assert r1["spec"] == spec
    assert reg.get_spec("sid_a") == spec
    reg.set_spec("sid_a", spec)  # 重复写入幂等
    spec2 = {**spec, "weights": {"rev_20": 0.5, "vol_20": 0.5}}
    reg.set_spec("sid_a", spec2)
    assert reg.get_spec("sid_a") == spec2

    reg.update("sid_a", status="online", weight=1.0)
    reg.register("sid_b", name="B")
    reg.set_spec("sid_b", {"version": 1, "kind": "baseline", "name": "s1"})
    online_specs = reg.list_specs(status="online")
    assert [x["strategy_id"] for x in online_specs] == ["sid_a"]
    assert online_specs[0]["weight"] == pytest.approx(1.0)
    assert reg.specs_by_strategy(status="online") == {"sid_a": spec2}
    assert [x["strategy_id"] for x in reg.list_specs(status=None)] == ["sid_a", "sid_b"]
    reg.close()

    # 旧库迁移：库里只有 strategy_registry/strategy_events，没有 strategy_specs
    cfg2 = _cfg(tmp_path / "old")
    p = RG._registry_path(cfg2)
    p.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(p))
    con.execute(f"CREATE TABLE strategy_registry ({', '.join(c + (' DOUBLE' if c in ('weight', 'rolling_ic_60d', 'rolling_excess_60d', 'drawdown') else ' VARCHAR') for c in RG.REGISTRY_COLS)})")
    con.execute("INSERT INTO strategy_registry (strategy_id, status, weight) VALUES ('legacy', 'candidate', 0.0)")
    con.close()
    reg2 = RG.StrategyRegistry(cfg2)
    tables = {r[0] for r in reg2.con.execute("SHOW TABLES").fetchall()}
    assert "strategy_specs" in tables
    assert reg2.get_spec("legacy") is None
    reg2.set_spec("legacy", {"version": 1, "kind": "baseline", "name": "s1"})
    assert reg2.get_spec("legacy") == {"version": 1, "kind": "baseline", "name": "s1"}
    reg2.close()


def test_spec_validation_and_score_matches_make_score_fn(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily()
    ds = _last_date(daily)

    spec = {"version": 1, "kind": "factor_weight", "names": ["rev_20", "vol_20"],
            "weights": {"rev_20": 0.6, "vol_20": 0.4}}
    ok, reason = SC.validate_spec(spec)
    assert ok and reason == ""
    s_spec = SC.score_from_spec(cfg, daily, ds, spec)
    s_base = B.make_score_fn(daily, ["rev_20", "vol_20"], {"rev_20": 0.6, "vol_20": 0.4})(ds)
    assert len(s_spec) > 0 and list(s_spec.index) == list(s_base.index)
    assert np.allclose(s_spec.to_numpy(), s_base.to_numpy())
    assert all(len(c) == 6 and c.isdigit() for c in s_spec.index)

    # baseline s1 与 make_score_fn 对拍
    s1_spec = {"version": 1, "kind": "baseline", "name": "s1"}
    s_s1 = SC.score_from_spec(cfg, daily, ds, s1_spec)
    s_ref = B.make_score_fn(daily, list(B.S1_FACTORS))(ds)
    assert np.allclose(s_s1.to_numpy(), s_ref.to_numpy())
    assert SC.validate_spec({"version": 1, "kind": "baseline", "name": "s2"})[0] is True

    # 非法/不完整/未知 spec：安全降级为空 Series，不抛异常并给出原因
    bad_specs = [
        None, {}, "abc",
        {"version": 1, "kind": "factor_weight", "names": ["rev_20"]},  # 缺 weights
        {"version": 1, "kind": "factor_weight", "names": ["not_a_factor"], "weights": {"not_a_factor": 1.0}},
        {"version": 1, "kind": "factor_weight", "names": ["scan_param"], "weights": {"scan_param": 1.0}},
        {"version": 1, "kind": "factor_weight", "names": ["rev_20"], "weights": {"rev_20": 0.0}},
        {"version": 1, "kind": "factor_weight", "names": ["rev_20"], "weights": {"rev_20": float("nan")}},
        {"version": 1, "kind": "baseline", "name": "s9"},
        {"version": 1, "kind": "unknown", "source": "scan"},
        {"version": 2, "kind": "baseline", "name": "s1"},
        {"version": 1, "kind": "model", "model": "lgbm"},
    ]
    for bad in bad_specs:
        ok_b, reason_b = SC.validate_spec(bad)
        assert ok_b is False and isinstance(reason_b, str) and reason_b
        out = SC.score_from_spec(cfg, daily, ds, bad)
        assert isinstance(out, pd.Series) and len(out) == 0
        assert out.attrs.get("reason")


def test_online_score_fn_combines_weighted_and_degrades_partially(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily()
    ds = _last_date(daily)
    reg = RG.StrategyRegistry(cfg)
    spec_a = {"version": 1, "kind": "factor_weight", "names": ["rev_20", "mom_60"],
              "weights": {"rev_20": 0.7, "mom_60": 0.3}}
    spec_b = {"version": 1, "kind": "factor_weight", "names": ["rev_20", "vol_20"],
              "weights": {"rev_20": 0.5, "vol_20": 0.5}}
    _online(reg, "alpha", weight=3.0)
    _online(reg, "beta", weight=1.0)
    reg.set_spec("alpha", spec_a)
    reg.set_spec("beta", spec_b)

    fn, info = SC.online_score_fn(cfg, daily, registry=reg)
    assert fn is not None
    assert info["fallback"] is False and info["mode"] == "online_spec"
    assert info["online"] == ["alpha", "beta"] and info["used"] == ["alpha", "beta"]
    assert info["weights"] == {"alpha": pytest.approx(0.75), "beta": pytest.approx(0.25)}
    assert info["degraded"] == [] and info["has_degradation"] is False
    sa = B.make_score_fn(daily, spec_a["names"], spec_a["weights"])(ds)
    sb = B.make_score_fn(daily, spec_b["names"], spec_b["weights"])(ds)
    exp = 0.75 * sa + 0.25 * sb
    got = fn(ds)
    assert list(got.index) == list(exp.index)
    assert np.allclose(got.to_numpy(), exp.to_numpy())
    assert getattr(fn, "info", None)["used"] == ["alpha", "beta"]

    # 部分在线策略降级：不改变可用策略的归一权重，info 记录降级原因
    _online(reg, "gamma", weight=5.0)
    reg.set_spec("gamma", {"version": 1, "kind": "unknown", "source": "scan"})
    _online(reg, "delta", weight=2.0)  # 无 spec
    fn2, info2 = SC.online_score_fn(cfg, daily, registry=reg)
    assert fn2 is not None and info2["fallback"] is False
    assert info2["used"] == ["alpha", "beta"] and info2["has_degradation"] is True
    assert sorted(d["strategy_id"] for d in info2["degraded"]) == ["delta", "gamma"]
    assert "scan" in info2["degraded_reasons"]["gamma"]
    assert "未设置 spec" in info2["degraded_reasons"]["delta"]
    assert info2["weights"] == {"alpha": pytest.approx(0.75), "beta": pytest.approx(0.25)}
    assert np.allclose(fn2(ds).to_numpy(), exp.to_numpy())
    reg.close()


def test_online_score_fn_returns_none_when_no_online_or_all_degraded(tmp_path):
    daily = _daily()
    # 1) 注册表不存在：不创建任何文件/目录
    cfg0 = _cfg(tmp_path / "none")
    fn0, info0 = SC.online_score_fn(cfg0, daily)
    assert fn0 is None and info0["fallback"] is True and info0["used"] == []
    assert not RG._registry_path(cfg0).exists()

    # 2) 有注册表但无 online 策略
    cfg1 = _cfg(tmp_path / "no_online")
    reg1 = RG.StrategyRegistry(cfg1)
    reg1.register("cand", name="c")
    fn1, info1 = SC.online_score_fn(cfg1, daily, registry=reg1)
    assert fn1 is None and info1["fallback"] is True and info1["online"] == [] and info1["reason"]
    # 3) 在线策略全部降级
    _online(reg1, "cand", weight=1.0)
    reg1.set_spec("cand", {"version": 1, "kind": "unknown", "source": "scan"})
    fn2, info2 = SC.online_score_fn(cfg1, daily, registry=reg1)
    assert fn2 is None and info2["fallback"] is True and info2["used"] == []
    assert info2["degraded_ids"] == ["cand"] and "全部降级" in info2["reason"]
    reg1.close()


def test_default_score_fn_fallback_matches_s1_and_online_route(tmp_path):
    daily = _daily()
    ds = _last_date(daily)
    s1_ref = B.make_score_fn(daily, list(B.S1_FACTORS))(ds)

    # 无注册表 → 回退 S1，数值完全一致，且不创建 registry 文件
    cfg = _cfg(tmp_path / "none")
    fn = SIG.default_score_fn(cfg, daily)
    s = fn(ds)
    assert np.allclose(s.to_numpy(), s1_ref.to_numpy()) and list(s.index) == list(s1_ref.index)
    assert fn.info["fallback"] is True and fn.info["mode"] == "fallback_s1"
    assert not RG._registry_path(cfg).exists()

    # 有 online 但 spec 未知 → 回退 S1 且 info 记录原因
    cfg2 = _cfg(tmp_path / "bad")
    reg = RG.StrategyRegistry(cfg2)
    _online(reg, "broken", weight=1.0)
    reg.set_spec("broken", {"version": 1, "kind": "unknown", "source": "scan"})
    fn2 = SIG.default_score_fn(cfg2, daily)
    assert np.allclose(fn2(ds).to_numpy(), s1_ref.to_numpy())
    assert fn2.info["fallback"] is True and "broken" in fn2.info.get("reason", "")

    # 有可用 online spec → 走在线组合得分
    spec = {"version": 1, "kind": "factor_weight", "names": ["rev_20", "mom_60"],
            "weights": {"rev_20": 0.5, "mom_60": 0.5}}
    _online(reg, "good", weight=2.0)
    reg.set_spec("good", spec)
    fn3 = SIG.default_score_fn(cfg2, daily)
    exp = SC.score_from_spec(cfg2, daily, ds, spec)
    assert fn3.info["mode"] == "online_spec" and fn3.info["fallback"] is False
    assert fn3.info["used"] == ["good"]
    got = fn3(ds)
    assert np.allclose(got.to_numpy(), exp.to_numpy()) and list(got.index) == list(exp.index)
    assert not np.allclose(got.to_numpy(), s1_ref.to_numpy())
    reg.close()


def test_online_score_uses_only_truncated_daily(tmp_path):
    cfg = _cfg(tmp_path)
    daily = _daily(n_stocks=10, n_days=90, seed=11)
    dates = sorted(pd.DatetimeIndex(pd.to_datetime(daily["date"]).dt.normalize().unique()))
    cut = dates[-15]
    reg = RG.StrategyRegistry(cfg)
    _online(reg, "st", weight=1.0)
    reg.set_spec("st", {"version": 1, "kind": "factor_weight", "names": ["rev_20", "vol_20"],
                        "weights": {"rev_20": 0.5, "vol_20": 0.5}})
    trunc = daily[pd.to_datetime(daily["date"]).dt.normalize() <= cut].copy()
    fut = daily[pd.to_datetime(daily["date"]).dt.normalize() > cut].copy()
    rng = np.random.default_rng(7)
    for col in ("open", "high", "low", "close", "pre_close", "volume", "amount"):
        fut[col] = fut[col].astype(float) * (1.0 + rng.normal(0.0, 0.3, len(fut)))
    daily_pert = pd.concat([trunc, fut], ignore_index=True)

    fn, info = SC.online_score_fn(cfg, trunc, registry=reg)
    assert fn is not None and info["fallback"] is False
    s_trunc = fn(cut)
    # 用含未来扰动的更长日线，在 cut 日打分仍应一致（只用 <=cut 数据）
    s_pert = SC.score_from_spec(cfg, daily_pert, cut, reg.get_spec("st"))
    assert len(s_trunc) > 0
    assert list(s_trunc.index) == list(s_pert.index)
    assert np.allclose(s_trunc.to_numpy(), s_pert.to_numpy())
    # 截断日线以外不产生得分
    assert len(fn(cut + pd.Timedelta(days=1))) == 0 or cut + pd.Timedelta(days=1) in set(dates)
    reg.close()


def test_monthly_promotion_persists_specs_and_is_idempotent(tmp_path):
    cfg = _cfg(tmp_path, max_promotions_per_month=3)
    q = P.ResearchQueue(cfg)
    cands = P.generate_candidates(3, seed=21, week="2025W02")
    for c in cands:
        q.pre_register(c)
        q.update(c["candidate_id"], status="backtest_pass", verdict="backtest_pass", oos_ic=0.05, excess_annual=0.08)
    # 1) dry-run 不写 spec
    reg_dry = RG.StrategyRegistry(_cfg(tmp_path / "dry"))
    q_dry = P.ResearchQueue(_cfg(tmp_path / "dry"))
    q_dry.pre_register(cands[0])
    q_dry.update(cands[0]["candidate_id"], status="backtest_pass")
    out_dry = P.run_monthly(cfg, now="2025-02-10", queue=q_dry, registry=reg_dry, dry_run=True)
    assert out_dry["promoted"] == 0 and out_dry["spec_written"] == 0
    assert reg_dry.get_spec(cands[0]["candidate_id"]) is None
    reg_dry.close()

    reg = RG.StrategyRegistry(cfg)
    out = P.run_monthly(cfg, now="2025-02-10", queue=q, registry=reg)
    assert out["promoted"] == 3 and out["spec_written"] == 3
    assert list(out["rows"]["spec_written"]).count(True) == 3
    for c in cands:
        cid = c["candidate_id"]
        spec = reg.get_spec(cid)
        assert isinstance(spec, dict) and spec["kind"] == "factor_weight"
        assert spec["names"] == list(c["factors"]["names"])
        w = spec["weights"]
        assert set(w.keys()) == set(c["factors"]["names"])
        assert np.allclose([w[n] for n in spec["names"]], c["factors"]["weights"])
        assert spec["signal_mode"] == "rebalance" and isinstance(spec["filter_params"], dict)
        assert SC.validate_spec(spec)[0] is True
        # 晋级后可直接按 spec 打分且结果非空（最后一日）
        s = SC.score_from_spec(cfg, _daily(n_stocks=24, n_days=220, seed=8), _last_date(_daily(n_stocks=24, n_days=220, seed=8)), spec)
        assert len(s) > 0

    # 2) 已是 paper 且有 spec 的候选再次回到 backtest_pass：重复月审幂等，不报错、不重复计 spec_written
    cid0 = cands[0]["candidate_id"]
    q.update(cid0, status="backtest_pass")
    out2 = P.run_monthly(cfg, now="2025-03-05", queue=q, registry=reg)
    assert out2["promoted"] == 1 and out2["spec_written"] == 0
    row0 = out2["rows"].iloc[0]
    assert row0["promoted"] == "是" and bool(row0["spec_written"]) is False
    assert "幂等" in str(row0["spec_note"])
    assert reg.get_spec(cid0)["names"] == list(cands[0]["factors"]["names"])

    # 3) scan 参数扫描候选：显式降级 spec，不伪造因子名
    scan = {"candidate_id": "scan_2025W02_deadbeef", "created_at": "2025-03-01T10:00:00", "week": "2025W02",
            "hypothesis": "参数扫描入选", "factors": {"names": ["scan_param"], "weights": [1.0],
                                                   "expr": "scan top_k=5,rebalance_days=5", "params": {"top_k": 5}},
            "applicable_regime": "all", "invalidation_rule": "回撤超限", "metric_target": "超额>=2%",
            "signal_mode": "rebalance", "filter_params": {"top_k": 5}}
    q.pre_register(scan)
    q.update(scan["candidate_id"], status="backtest_pass")
    out3 = P.run_monthly(cfg, now="2025-04-05", queue=q, registry=reg)
    assert out3["promoted"] == 1 and out3["spec_written"] == 1
    sspec = reg.get_spec(scan["candidate_id"])
    assert sspec["kind"] == "unknown" and sspec["source"] == "scan"
    assert "reason" in sspec and SC.validate_spec(sspec)[0] is False
    assert sspec["filter_params"] == {"top_k": 5}
    q.close()
    reg.close()