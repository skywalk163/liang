"""策略规格（spec）与在线打分路由（T-1285）。

把「研究候选规格 → 策略注册表 strategy_specs → 在线按权重组合打分」打通：

* spec 是可 JSON 序列化的 dict，统一 ``version`` + ``kind``：
  - ``{"version": 1, "kind": "factor_weight", "names": ["rev_20", ...], "weights": {"rev_20": 0.6, ...}}``
    复用 :func:`liang.strategies.baselines.make_score_fn`（多因子加权、权重归一）；
  - ``{"version": 1, "kind": "baseline", "name": "s1"|"s2"}`` 复用现有 S1/S2 打分；
  - 未知/不完整/占位（如 scan ``names=["scan_param"]``）一律安全降级并给出原因，从不抛异常。
* :func:`online_score_fn` 读取注册表 ``status=online`` 的策略及其 spec，按 ``strategy_registry.weight``
  归一后加权组合；无在线策略 / 全部降级时返回 ``(None, info)``，由调用方（signals.default_score_fn）
  回退原 S1 三因子（行为与数值完全不变）。
* 只使用传入的截断日线 ``daily_trunc``，不读未来数据、不联网、不接实盘。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from ..factors import library as LIB
from . import baselines as B
from .registry import StrategyRegistry, _registry_path

SPEC_VERSION = 1

__all__ = [
    "SPEC_VERSION", "normalize_spec", "validate_spec", "spec_kind", "build_score_fn",
    "score_from_spec", "online_score_fn",
]


def _safe_float(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def spec_kind(spec: Any) -> str:
    """spec 的 kind（小写）；非 dict 返回空串。"""
    if not isinstance(spec, dict):
        return ""
    return str(spec.get("kind") or "").strip().lower()


def normalize_spec(spec: Any) -> tuple[dict | None, str]:
    """校验并规范化 spec。返回 ``(normalized_spec | None, reason)``；不抛异常。"""
    if not isinstance(spec, dict):
        return None, "spec 不是 dict"
    ver = spec.get("version", SPEC_VERSION)
    try:
        ver_i = int(ver)
    except (TypeError, ValueError):
        return None, f"spec version 非法：{ver!r}"
    if ver_i != SPEC_VERSION:
        return None, f"不支持的 spec version：{ver_i}"
    kind = spec_kind(spec)
    extra = {k: v for k, v in spec.items() if k not in ("version", "kind", "names", "weights", "name")}

    if kind in ("factor_weight", "factor", "factor_weights"):
        names = spec.get("names")
        weights = spec.get("weights")
        if isinstance(names, str):
            names = [names]
        if not isinstance(names, (list, tuple)) or not names:
            return None, "factor_weight 缺少 names"
        names_l = [str(n).strip() for n in names]
        if any(not n for n in names_l):
            return None, "factor_weight 含空因子名"
        if any(n == "scan_param" for n in names_l):
            return None, "factor_weight 含占位因子名 scan_param（scan 候选不可直接打分）"
        unknown = [n for n in names_l if n not in LIB.LIBRARY]
        if unknown:
            return None, f"未知因子：{','.join(unknown)}"
        wmap: dict[str, float] = {}
        if isinstance(weights, dict):
            for n in names_l:
                if n not in weights:
                    return None, f"weights 缺少因子 {n}"
                fv = _safe_float(weights[n])
                if fv is None:
                    return None, f"weights[{n}] 非数值"
                wmap[n] = fv
        elif isinstance(weights, (list, tuple)):
            if len(weights) != len(names_l):
                return None, "weights 与 names 长度不一致"
            for n, w in zip(names_l, weights):
                fv = _safe_float(w)
                if fv is None:
                    return None, f"weights[{n}] 非数值"
                wmap[n] = fv
        else:
            return None, "factor_weight 缺少 weights"
        if not any(abs(v) > 0 for v in wmap.values()):
            return None, "factor_weight 权重全为 0"
        return {**extra, "version": SPEC_VERSION, "kind": "factor_weight", "names": names_l,
                "weights": wmap}, ""

    if kind == "baseline":
        name = str(spec.get("name") or "").strip().lower()
        if name not in ("s1", "s2"):
            return None, f"未知 baseline：{name or '空'}"
        return {**extra, "version": SPEC_VERSION, "kind": "baseline", "name": name}, ""

    if kind == "unknown":
        src = spec.get("source") or spec.get("reason") or "unknown"
        return None, f"未知/降级 spec：{src}"
    return None, f"未知 spec kind：{kind or '空'}"


def validate_spec(spec: Any) -> tuple[bool, str]:
    """spec 是否可用于在线打分；返回 ``(ok, reason)``。"""
    norm, reason = normalize_spec(spec)
    return (norm is not None), ("" if norm is not None else reason)


def _safe_score_fn(fn: Callable[[Any], pd.Series]) -> Callable[[Any], pd.Series]:
    """包装底层 score_fn：异常返回空 Series；index 统一 6 位 code 字符串并排序。"""

    def _fn(d) -> pd.Series:
        try:
            s = fn(d)
            if not isinstance(s, pd.Series):
                s = pd.Series(s, dtype=float)
            s = pd.Series(s, dtype=float).dropna()
            if len(s) == 0:
                return pd.Series(dtype=float)
            s.index = s.index.astype(str).str.zfill(6)
            return s.sort_index()
        except Exception:  # noqa: BLE001 降级为空得分，不打断盘后闭环
            return pd.Series(dtype=float)

    return _fn


def build_score_fn(cfg: dict, daily_trunc: pd.DataFrame, spec: Any) -> tuple[Callable | None, str]:
    """按 spec 构建打分函数。返回 ``(score_fn | None, reason)``；不抛异常。"""
    norm, reason = normalize_spec(spec)
    if norm is None:
        return None, reason
    try:
        if norm["kind"] == "baseline":
            if norm["name"] == "s1":
                fn = B.make_score_fn(daily_trunc, list(B.S1_FACTORS))
            else:
                fn = B.make_s2_score_fn(daily_trunc)
        else:
            fn = B.make_score_fn(daily_trunc, list(norm["names"]), norm["weights"])
        return _safe_score_fn(fn), ""
    except Exception as e:  # noqa: BLE001 缺字段/因子计算异常 → 安全降级
        return None, f"构建打分失败：{type(e).__name__}: {e}"


def score_from_spec(cfg: dict, daily_trunc: pd.DataFrame, date, spec: Any) -> pd.Series:
    """按单个 spec 在 ``date`` 打分；未知/不完整 spec 或异常时返回空 Series（附 ``attrs['reason']``）。"""
    fn, reason = build_score_fn(cfg, daily_trunc, spec)
    if fn is None:
        out = pd.Series(dtype=float)
        try:
            out.attrs["reason"] = reason
        except Exception:  # noqa: BLE001
            pass
        return out
    try:
        s = fn(date)
        s.attrs["reason"] = ""
        return s
    except Exception as e:  # noqa: BLE001
        out = pd.Series(dtype=float)
        try:
            out.attrs["reason"] = f"打分异常：{type(e).__name__}: {e}"
        except Exception:  # noqa: BLE001
            pass
        return out


def _open_registry(cfg: dict):
    """优先复用 auto 的进程内注册表连接（若已加载且指向同一路径），否则自行打开。

    返回 ``(registry, own)``；``own=True`` 表示由本函数打开、调用方用完需 close。
    """
    target = _registry_path(cfg).resolve()
    try:
        import sys
        am = sys.modules.get("liang.auto")
        if am is not None and hasattr(am, "_get_registry") and hasattr(am, "reg_path"):
            if Path(am.reg_path(cfg)).resolve() == target:
                return am._get_registry(cfg), False
    except Exception:  # noqa: BLE001
        pass
    return StrategyRegistry(cfg), True


def _empty_info(reason: str) -> dict:
    return {
        "mode": "fallback_s1", "online": [], "used": [], "used_details": {},
        "degraded": [], "degraded_ids": [], "degraded_reasons": {},
        "fallback": True, "has_degradation": False, "reason": reason, "weights": {},
    }


def online_score_fn(cfg: dict, daily_trunc: pd.DataFrame, registry=None) -> tuple[Callable | None, dict]:
    """在线策略组合打分。

    返回 ``(score_fn | None, info)``：
      * 无 online 策略 / 注册表不存在 / 所有在线策略无可用 spec → ``(None, info)``，调用方回退 S1；
      * 否则返回组合 score_fn(d) -> Series(index=6 位 code)，并按 ``strategy_registry.weight`` 归一；
      * ``info`` 含 ``online``（全部在线 id）、``used``（参与打分 id）、``used_details``、
        ``degraded``（[{strategy_id, reason}]）/``degraded_reasons``、``weights``（归一权重）、
        ``fallback``、``has_degradation``、``reason``、``mode``。
    """
    info = _empty_info("无 online 策略（默认回退 S1）")
    own = False
    reg = registry
    try:
        if reg is None:
            rp = _registry_path(cfg)
            if not rp.exists():
                info["reason"] = "注册表不存在（无在线策略，默认回退 S1）"
                return None, info
            reg, own = _open_registry(cfg)
        online = reg.list(status="online")
        ids = [str(x) for x in online["strategy_id"].tolist()] if len(online) else []
        info["online"] = ids
        if not ids:
            return None, info
        specs: dict[str, Any] = {}
        weights_raw: dict[str, float] = {}
        for i, sid in enumerate(ids):
            row = online.iloc[i].to_dict()
            w = _safe_float(row.get("weight"))
            if w is None or w <= 0:
                w = 1.0
            weights_raw[sid] = w
            try:
                specs[sid] = reg.get_spec(sid)
            except Exception:  # noqa: BLE001
                specs[sid] = None
        comps: list[tuple[str, Callable, float]] = []
        degraded: list[dict] = []
        used_details: dict[str, dict] = {}
        for sid in ids:
            spec = specs.get(sid)
            if spec is None:
                degraded.append({"strategy_id": sid, "reason": "未设置 spec"})
                continue
            fn, reason = build_score_fn(cfg, daily_trunc, spec)
            if fn is None:
                degraded.append({"strategy_id": sid, "reason": reason})
                continue
            comps.append((sid, fn, weights_raw[sid]))
            used_details[sid] = {"kind": spec_kind(spec), "weight_raw": weights_raw[sid]}
        if not comps:
            info["degraded"] = degraded
            info["degraded_ids"] = [d["strategy_id"] for d in degraded]
            info["degraded_reasons"] = {d["strategy_id"]: d["reason"] for d in degraded}
            info["has_degradation"] = bool(degraded)
            info["reason"] = "在线策略无可用 spec（全部降级，回退 S1）：" + "；".join(
                f"{d['strategy_id']}={d['reason']}" for d in degraded)
            return None, info
        tot = sum(w for _, _, w in comps)
        wnorm = {sid: (w / tot if tot > 0 else 1.0 / len(comps)) for sid, _, w in comps}
        for sid in used_details:
            used_details[sid]["weight"] = float(wnorm[sid])

        def combined(d) -> pd.Series:
            ts = pd.Timestamp(d).normalize()
            cols: dict[str, pd.Series] = {}
            for sid, fn, _w in comps:
                try:
                    s = fn(ts)
                except Exception:  # noqa: BLE001
                    continue
                if isinstance(s, pd.Series) and len(s):
                    cols[sid] = pd.Series(s, dtype=float)
            if not cols:
                return pd.Series(dtype=float)
            df = pd.DataFrame(cols).sort_index()
            wv = pd.Series({sid: wnorm.get(sid, 0.0) for sid in df.columns}, dtype=float)
            present = df.notna().mul(wv, axis=1).sum(axis=1)
            num = df.fillna(0.0).mul(wv, axis=1).sum(axis=1)
            out = (num / present.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).dropna()
            out.index = out.index.astype(str).str.zfill(6)
            return out.sort_index()

        info.update({
            "mode": "online_spec", "used": [sid for sid, _, _ in comps], "used_details": used_details,
            "degraded": degraded, "degraded_ids": [d["strategy_id"] for d in degraded],
            "degraded_reasons": {d["strategy_id"]: d["reason"] for d in degraded},
            "fallback": False, "has_degradation": bool(degraded),
            "reason": ("部分在线策略降级：" + "；".join(f"{d['strategy_id']}={d['reason']}" for d in degraded))
            if degraded else "",
            "weights": {k: float(v) for k, v in wnorm.items()},
        })
        combined.info = info  # type: ignore[attr-defined]
        combined.weights = info["weights"]  # type: ignore[attr-defined]
        combined.strategies = info["used"]  # type: ignore[attr-defined]
        combined.mode = "online_spec"  # type: ignore[attr-defined]
        return combined, info
    except Exception as e:  # noqa: BLE001 读取注册表/组合异常 → 回退 S1
        info["reason"] = f"在线打分路由异常（回退 S1）：{type(e).__name__}: {e}"
        return None, info
    finally:
        if own and reg is not None:
            try:
                reg.close()
            except Exception:  # noqa: BLE001
                pass