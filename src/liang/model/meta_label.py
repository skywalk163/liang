"""元标签（Meta-Labeling）信号滤波器：二级分类器判断一级信号是否值得执行。

背景与定位
----------
一级模型（如 LightGBM 横截面排序 / 阈值触发策略）负责给出方向与信号强度；
本模块提供一个**独立的二级二分类器**（不修改 ``model/lgbm.py`` 任何既有接口），
学习「当一级信号出现时，未来 h 日是否真的能获得正收益/正超额」，并按概率阈值
执行 / 否决（veto gate）。全部计算均为本地离线、虚拟研究用途，不联网、不接实盘。

标签定义（清晰、可替换）
------------------------
对每一行（date, code）样本：

* 方向 ``direction``：
  - 若提供了 ``side`` 列（``buy/long/1`` → +1，``sell/short/-1`` → -1），按该方向；
  - 否则按一级 ``score`` 的符号：``score >= 0`` 视为做多（+1），``score < 0`` 视为做空（-1）。
* 未来收益 ``ret``（优先级从高到低）：
  1. ``label_callback(df)`` 直接返回 0/1 或布尔标签（>0 记为 1）；
  2. ``label_col`` 已算好的 0/1 标签列；
  3. ``return_col`` 指定的未来收益列（或自动探测 ``fwd_ret/fwd_return/excess_return`` 等）；
  4. 传入 ``daily`` 时，用 ``factors.labels.build_labels`` 计算未来 ``horizon`` 日
     横截面去均值超额收益（无 benchmark 时即全 A 等权超额）。
* 标签 ``y = 1`` 当且仅当 ``direction * ret > min_return``（默认 0，即方向正确且盈利），
  否则 ``y = 0``；``ret`` 缺失（未来窗口尚未实现）记为 NaN，不参与训练。

严格 walk-forward 与无未来函数
-------------------------------
* 重训日 ``R``（交易日序号 ``ri``）的训练集只取 ``date_idx <= ri - horizon`` 的样本
  —— 即这些日期的 h 日标签在 R 日已经实现；
* 特征标准化（z-score 均值/方差）与市场状态（regime）独热编码的词表只在训练集上
  ``fit``，再原样套用到预测集；
* 预测只使用该行当日及以前可得的数据（输入特征本身须为 point-in-time）；
* 每次重训后只预测接下来的 ``step`` 个交易日，逐段向前推进；
* 样本不足（不足 ``min_train_samples`` 行或没有可用标签）时不训练、不抛异常、
  不造假概率：``p_execute`` 为 NaN、``execute`` 为 False，并给出中文原因。

主要接口
--------
* :class:`MetaLabelClassifier` —— 二级二分类器（LightGBM，懒加载依赖）。
* :func:`build_meta_labels` —— 由收益列/回调/日线构造 0/1 元标签。
* :func:`walk_forward_meta_label` —— walk-forward 训练+预测，返回带
  ``p_execute / execute / meta_action / filter_reason / retrain_date`` 的 DataFrame。
* :func:`apply_meta_filter` —— 按概率阈值输出执行/过滤结果，支持 veto gate 语义。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

# 二级分类器默认超参：轻量、单线程、确定性（测试/研究用；可在 cfg.params 覆盖）
DEFAULT_META_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "learning_rate": 0.05,
    "n_estimators": 80,
    "num_leaves": 15,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": 1,
    "verbose": -1,
    "deterministic": True,
    "force_col_wise": True,
}

_DEFAULT_REGIME_COLS = ("regime", "regime_label", "trend", "vol_state", "breadth")
_DEFAULT_VOL_COLS = ("volatility", "vol", "vol20", "vol_20", "rv20")
_DEFAULT_LIQ_COLS = ("liquidity", "liq", "amount", "turnover", "turnover_rate", "adv20")
_DEFAULT_RETURN_COLS = ("fwd_ret", "fwd_return", "excess_return", "ret_fwd", "future_return")


@dataclass
class MetaLabelConfig:
    """元标签滤波配置（全部可覆盖，不写死）。"""

    horizon: int = 5                     # 标签持有期（交易日）
    step: int = 20                       # 重训间隔（交易日），也决定每次预测窗口长度
    train_window_days: int = 250         # 训练窗口交易日数；<=0 表示使用全部历史
    min_train_samples: int = 80          # 最少有效训练样本（行），不足则安全跳过
    prob_threshold: float = 0.55         # 执行阈值：p_execute >= 阈值才执行
    min_return: float = 0.0              # 方向收益需严格大于该阈值才记为成功
    score_col: str = "score"
    side_col: str | None = "side"
    label_col: str | None = None
    return_col: str | None = None
    regime_col: str | None = None
    regime_cols: tuple[str, ...] | None = None
    vol_col: str | None = None
    liquidity_col: str | None = None
    extra_features: tuple[str, ...] = ()
    signal_col: str | None = None        # 可选：一级信号布尔列；元标签只做否决不新建信号
    veto_gate: bool = False              # True: 概率缺失默认放行；False: 概率缺失不执行
    params: dict[str, Any] = field(default_factory=dict)


def _coerce_config(cfg: MetaLabelConfig | Mapping[str, Any] | None) -> MetaLabelConfig:
    if cfg is None:
        return MetaLabelConfig()
    if isinstance(cfg, MetaLabelConfig):
        return cfg
    if not isinstance(cfg, Mapping):
        raise TypeError(f"cfg 必须是 MetaLabelConfig 或映射，得到 {type(cfg).__name__}")
    data = dict(cfg)
    aliases = {
        "h": "horizon",
        "threshold": "prob_threshold",
        "train_min_samples": "min_train_samples",
        "train_window": "train_window_days",
        "features": "extra_features",
    }
    for old, new in aliases.items():
        if old in data and new not in data:
            data[new] = data.pop(old)
    allowed = set(MetaLabelConfig.__dataclass_fields__.keys())
    unknown = [k for k in data if k not in allowed]
    if unknown:
        raise ValueError(f"未知的 MetaLabel 配置项: {unknown}")
    if "extra_features" in data and data["extra_features"] is not None:
        val = data["extra_features"]
        data["extra_features"] = tuple(val) if isinstance(val, (list, tuple)) else (val,)
    if "regime_cols" in data and data["regime_cols"] is not None:
        val = data["regime_cols"]
        data["regime_cols"] = tuple(val) if isinstance(val, (list, tuple)) else (val,)
    return MetaLabelConfig(**data)


def _to_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "buy", "long", "signal"}
    try:
        return bool(float(value) != 0.0)
    except (TypeError, ValueError):
        return bool(value)


# ---------------------------------------------------------------------------
# 标签构造
# ---------------------------------------------------------------------------
def _normalize_dates(series: pd.Series) -> pd.Series:
    try:
        return pd.to_datetime(series, errors="coerce", format="mixed").dt.normalize()
    except (TypeError, ValueError):
        return pd.to_datetime(series, errors="coerce").dt.normalize()


def _direction_series(df: pd.DataFrame, score_col: str, side_col: str | None) -> pd.Series:
    """一级信号方向：+1 做多 / -1 做空；无法判定记 NaN。"""
    if side_col and side_col in df.columns:
        raw = df[side_col]

        def _map(v: Any) -> float:
            if v is None:
                return np.nan
            if isinstance(v, (int, float, np.integer, np.floating)) and not pd.isna(v):
                fv = float(v)
                if fv > 0:
                    return 1.0
                if fv < 0:
                    return -1.0
                return np.nan
            s = str(v).strip().lower()
            if s in {"buy", "long", "b", "多", "做多", "1", "true", "+1", "1.0"}:
                return 1.0
            if s in {"sell", "short", "s", "空", "做空", "-1", "false", "-1.0"}:
                return -1.0
            return np.nan

        return raw.map(_map).astype(float)
    if score_col not in df.columns:
        raise ValueError(f"缺少一级分数列 {score_col!r}，无法推导方向")
    sc = pd.to_numeric(df[score_col], errors="coerce").astype(float)
    return pd.Series(np.where(sc >= 0, 1.0, -1.0), index=df.index, dtype=float).where(sc.notna())


def _forward_excess_return(daily: pd.DataFrame, dates: pd.Series, codes: pd.Series,
                           horizon: int) -> pd.Series:
    """用日线计算未来 horizon 日横截面去均值超额收益，按 (date, code) 对齐回原索引。"""
    from ..factors import labels as _labels  # 延迟导入，复用既有标签口径

    lab = _labels.build_labels(daily, horizons=(int(horizon),))[f"ex_{int(horizon)}"]
    w = lab.copy()
    w.index = pd.DatetimeIndex(pd.to_datetime(w.index)).normalize()
    w.columns = [str(c).zfill(6) for c in w.columns]
    # pandas 2.x 支持 dropna=False 保留缺失组合；pandas 3.x 已移除该参数
    # （新 stack 实现默认保留完整索引组合），这里做跨版本兼容。
    try:
        stacked = w.stack(dropna=False)
    except (TypeError, ValueError):
        stacked = w.stack()
    mi = pd.MultiIndex.from_arrays([dates.to_numpy(), codes.to_numpy()])
    vals = stacked.reindex(mi).to_numpy(dtype=float)
    return pd.Series(vals, index=dates.index, dtype=float)


def build_meta_labels(df: pd.DataFrame, *, horizon: int = 5,
                      label_col: str | None = None,
                      return_col: str | None = None,
                      label_callback: Callable[[pd.DataFrame], Any] | None = None,
                      daily: pd.DataFrame | None = None,
                      score_col: str = "score",
                      side_col: str | None = "side",
                      min_return: float = 0.0) -> pd.Series:
    """构造二级分类标签（0/1，无法判定为 NaN），索引与 ``df`` 对齐。

    定义：``y = 1`` 当且仅当一级信号方向在未来 ``horizon`` 日获得
    ``direction * ret > min_return``（默认正收益/正超额），否则 0。
    标签来源优先级：``label_callback`` > ``label_col`` > ``return_col``（或自动探测）
    > ``daily`` 计算的未来 h 日横截面超额收益。
    """
    idx = df.index
    if label_callback is not None:
        raw = label_callback(df.copy())
        if isinstance(raw, pd.Series):
            if not raw.index.equals(idx) and len(raw) == len(df):
                raw = pd.Series(raw.to_numpy(), index=idx)
            vals = pd.to_numeric(raw, errors="coerce")
        else:
            arr = np.asarray(raw, dtype=float).reshape(-1)
            vals = pd.Series(arr, index=idx)
        out = vals.where(vals.isna(), (vals > 0).astype(float))
        return out.rename("meta_label")

    if label_col and label_col in df.columns:
        vals = pd.to_numeric(df[label_col], errors="coerce")
        out = vals.where(vals.isna(), (vals > 0.5).astype(float))
        return out.rename("meta_label")

    d = df.copy()
    if d.columns.duplicated().any():
        d = d.loc[:, ~d.columns.duplicated()]
    if "_dt" not in d.columns:
        if "date" not in d.columns:
            raise ValueError("缺少 date 列，无法构造元标签")
        d["_dt"] = _normalize_dates(d["date"])
    if "code" not in d.columns:
        raise ValueError("缺少 code 列，无法构造元标签")
    codes = d["code"].astype(str).str.zfill(6)

    ret: pd.Series | None = None
    chosen_col = return_col
    if chosen_col is None:
        for cand in _DEFAULT_RETURN_COLS:
            if cand in d.columns:
                chosen_col = cand
                break
    if chosen_col and chosen_col in d.columns:
        ret = pd.to_numeric(d[chosen_col], errors="coerce").astype(float)
    elif daily is not None:
        ret = _forward_excess_return(daily, d["_dt"], codes, int(horizon))
    elif chosen_col:
        raise ValueError(f"return_col={chosen_col!r} 不在 DataFrame 中，且未提供 daily")
    else:
        raise ValueError("缺少标签来源：请提供 label_callback / label_col / return_col / daily 之一")

    direction = _direction_series(d, score_col, side_col)
    signed = ret * direction
    y = pd.Series(np.where(signed.notna(), (signed > float(min_return)).astype(float), np.nan),
                  index=idx, dtype=float)
    return y.rename("meta_label")


# ---------------------------------------------------------------------------
# 特征预处理（只在训练集 fit）
# ---------------------------------------------------------------------------
class _FeaturePreprocessor:
    """数值特征 z-score + 类别特征独热；统计量与词表只来自训练集。"""

    def __init__(self) -> None:
        self.numeric_cols_: list[str] = []
        self.cat_cols_: list[str] = []
        self.mean_: dict[str, float] = {}
        self.std_: dict[str, float] = {}
        self.cat_values_: dict[str, list[str]] = {}
        self.output_cols_: list[str] = []

    @staticmethod
    def _cat_val(v: Any) -> str:
        if v is None:
            return "__missing__"
        try:
            if pd.isna(v):
                return "__missing__"
        except (TypeError, ValueError):
            pass
        return str(v)

    def fit(self, df: pd.DataFrame, numeric_cols: Sequence[str], cat_cols: Sequence[str]):
        self.numeric_cols_ = [c for c in numeric_cols if c in df.columns]
        self.cat_cols_ = [c for c in cat_cols if c in df.columns]
        for c in self.numeric_cols_:
            s = pd.to_numeric(df[c], errors="coerce").astype(float)
            mu = float(s.mean()) if s.notna().any() else 0.0
            sd = float(s.std(ddof=0)) if s.notna().any() else 1.0
            if not np.isfinite(mu):
                mu = 0.0
            if not np.isfinite(sd) or sd == 0.0:
                sd = 1.0
            self.mean_[c] = mu
            self.std_[c] = sd
        for c in self.cat_cols_:
            vals = sorted({self._cat_val(v) for v in df[c]})
            self.cat_values_[c] = [v for v in vals if v != "__missing__"]
        self.output_cols_ = list(self.numeric_cols_) + [
            f"{c}__{v}" for c in self.cat_cols_ for v in self.cat_values_[c]
        ]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        parts: dict[str, np.ndarray] = {}
        for c in self.numeric_cols_:
            s = pd.to_numeric(df[c], errors="coerce").astype(float)
            z = (s - self.mean_[c]) / self.std_[c]
            parts[c] = z.fillna(0.0).to_numpy(dtype=float)
        for c in self.cat_cols_:
            vals = df[c].map(self._cat_val)
            for v in self.cat_values_[c]:
                parts[f"{c}__{v}"] = (vals == v).astype(float).to_numpy()
        return pd.DataFrame(parts, columns=self.output_cols_, index=df.index)


# ---------------------------------------------------------------------------
# 二级分类器
# ---------------------------------------------------------------------------
class MetaLabelClassifier:
    """二级二分类器（LightGBM 懒加载）：判断一级信号是否值得执行。"""

    def __init__(self, params: Mapping[str, Any] | None = None,
                 prob_threshold: float = 0.55):
        self.params = {**DEFAULT_META_PARAMS, **dict(params or {})}
        self.prob_threshold = float(prob_threshold)
        self.model_: Any = None
        self.fitted_: bool = False
        self.constant_proba_: float | None = None
        self.feature_names_: list[str] = []
        self.feature_importance_: dict[str, float] = {}
        self.n_train_: int = 0
        self.n_pos_: int = 0

    def fit(self, X: Any, y: Any,
            feature_names: Sequence[str] | None = None) -> "MetaLabelClassifier":
        """训练二分类器；空样本时不拟合（fitted_=False），单类别时返回常数概率。"""
        if isinstance(X, pd.DataFrame):
            Xdf = X.copy()
            if feature_names is None:
                self.feature_names_ = [str(c) for c in Xdf.columns]
        else:
            arr = np.asarray(X, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            cols = [str(c) for c in feature_names] if feature_names is not None else [
                f"f{i}" for i in range(arr.shape[1])]
            Xdf = pd.DataFrame(arr, columns=cols)
            self.feature_names_ = cols
        yv = np.asarray(y, dtype=float).reshape(-1)
        if len(Xdf) != len(yv):
            raise ValueError(f"X 行数 {len(Xdf)} 与 y 长度 {len(yv)} 不一致")
        mask = np.isfinite(yv)
        Xdf = Xdf.loc[mask].reset_index(drop=True)
        yv = yv[mask]
        self.n_train_ = int(len(yv))
        if len(yv) == 0:
            self.fitted_ = False
            self.model_ = None
            self.constant_proba_ = None
            self.n_pos_ = 0
            return self
        ybin = (yv > 0.5).astype(int)
        self.n_pos_ = int(ybin.sum())
        uniq = np.unique(ybin)
        if len(uniq) < 2:
            # 训练集只有单一类别：返回经验基率（0 或 1），不抛异常
            self.model_ = None
            self.constant_proba_ = float(uniq[0])
            self.fitted_ = True
            self.feature_importance_ = {}
            return self

        try:
            import lightgbm as lgb
        except ImportError as exc:  # pragma: no cover - 依赖缺失时的清晰报错
            raise ImportError("元标签分类器需要 lightgbm（已在 requirements.lock 声明）") from exc

        p = dict(self.params)
        n_rounds = int(p.pop("n_estimators", 80))
        p.setdefault("verbose", -1)
        dtr = lgb.Dataset(Xdf.to_numpy(dtype=float), label=ybin)
        model = lgb.train(p, dtr, num_boost_round=max(1, n_rounds))
        self.model_ = model
        self.constant_proba_ = None
        self.fitted_ = True
        try:
            gains = model.feature_importance(importance_type="gain")
            self.feature_importance_ = {
                str(n): float(v) for n, v in zip(self.feature_names_, gains)
            }
        except Exception:  # noqa: BLE001
            self.feature_importance_ = {}
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """返回正类（可执行）概率；未拟合返回 NaN 数组，保证在 [0, 1]。"""
        if isinstance(X, pd.DataFrame):
            Xdf = X
        else:
            arr = np.asarray(X, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            Xdf = pd.DataFrame(arr, columns=self.feature_names_[:arr.shape[1]])
        n = len(Xdf)
        if not self.fitted_:
            return np.full(n, np.nan, dtype=float)
        if self.model_ is None:
            return np.full(n, float(self.constant_proba_ or 0.0), dtype=float)
        Xa = Xdf.reindex(columns=self.feature_names_, fill_value=0.0).to_numpy(dtype=float)
        pred = self.model_.predict(Xa)
        return np.clip(np.asarray(pred, dtype=float).reshape(-1), 0.0, 1.0)

    def filter(self, X: Any, threshold: float | None = None) -> np.ndarray:
        """布尔数组：概率 >= 阈值即允许执行。"""
        thr = self.prob_threshold if threshold is None else float(threshold)
        p = self.predict_proba(X)
        return np.where(np.isfinite(p), p >= thr, False)


# ---------------------------------------------------------------------------
# 阈值过滤 / veto gate
# ---------------------------------------------------------------------------
def apply_meta_filter(df: pd.DataFrame, threshold: float = 0.55,
                      p_col: str = "p_execute", veto_gate: bool = False,
                      signal_col: str | None = None,
                      inplace: bool = False) -> pd.DataFrame:
    """按元标签概率输出是否执行与中文原因。

    语义：
    * 默认（allow 模式）：``execute = p_execute >= threshold``；概率缺失不执行。
    * ``veto_gate=True``：元标签只做“否决”，概率缺失时不拦截（沿用原信号），
      概率低于阈值时否决。
    * 若给了 ``signal_col``：元标签只对已有的一级信号做过滤，绝不新建信号
      （``execute`` 还要与 ``signal_col`` 取与）。
    """
    out = df if inplace else df.copy()
    if p_col not in out.columns:
        out[p_col] = np.nan
    p = pd.to_numeric(out[p_col], errors="coerce").astype(float)
    thr = float(threshold)

    base: pd.Series | None = None
    if signal_col and signal_col in out.columns:
        base = out[signal_col].map(_to_bool).astype(bool)

    if veto_gate:
        execute = ~(p < thr)  # NaN < thr 为 False -> 放行
        if base is not None:
            execute = execute & base
    else:
        execute = p >= thr
        if base is not None:
            execute = execute & base

    execute = execute.fillna(False).astype(bool)
    out["execute"] = execute

    reasons: list[str] = []
    p_list = p.tolist()
    base_list = base.tolist() if base is not None else [True] * len(out)
    for pv, ex, bs in zip(p_list, execute.tolist(), base_list):
        finite = bool(np.isfinite(pv)) if pv is not None else False
        if not finite:
            if base is not None and not bs:
                reasons.append("原始信号未触发，元标签不新建信号")
            elif veto_gate:
                reasons.append("元标签概率缺失，veto 门控不拦截（沿用原信号）")
            else:
                reasons.append("元标签样本不足或未预测，不产生执行信号")
        elif base is not None and not bs:
            reasons.append("原始信号未触发，元标签不新建信号")
        elif pv < thr:
            reasons.append(f"被元标签否决：p_execute={pv:.3f} < 阈值 {thr:.2f}")
        elif ex:
            reasons.append(f"通过元标签过滤：p_execute={pv:.3f} >= 阈值 {thr:.2f}")
        else:
            reasons.append(f"未达执行阈值：p_execute={pv:.3f} < 阈值 {thr:.2f}")
    out["filter_reason"] = reasons
    if "meta_action" not in out.columns:
        out["meta_action"] = np.where(
            out["execute"].to_numpy(), "execute",
            np.where(p.isna().to_numpy(), "skip", "filter"))
    else:
        out["meta_action"] = np.where(
            out["execute"].to_numpy(), "execute",
            np.where(p.isna().to_numpy(), "skip", "filter"))
    return out


# ---------------------------------------------------------------------------
# walk-forward 主流程
# ---------------------------------------------------------------------------
def _detect_feature_columns(df: pd.DataFrame, cfg: MetaLabelConfig,
                            extra_features: Sequence[str] | None) -> tuple[list[str], list[str]]:
    """自动探测 + 显式指定数值特征与类别（regime）列，绝不自动纳入收益/标签列。"""
    numeric: list[str] = []
    if cfg.score_col in df.columns:
        numeric.append(cfg.score_col)

    vol_col = cfg.vol_col
    if vol_col is None:
        vol_col = next((c for c in _DEFAULT_VOL_COLS if c in df.columns), None)
    if vol_col and vol_col in df.columns and vol_col not in numeric:
        numeric.append(vol_col)

    liq_col = cfg.liquidity_col
    if liq_col is None:
        liq_col = next((c for c in _DEFAULT_LIQ_COLS if c in df.columns), None)
    if liq_col and liq_col in df.columns and liq_col not in numeric:
        numeric.append(liq_col)

    for c in list(cfg.extra_features) + list(extra_features or []):
        if c in df.columns and c not in numeric:
            numeric.append(c)

    cats: list[str] = []
    if cfg.regime_cols is not None:
        cats = [c for c in cfg.regime_cols if c in df.columns]
    elif cfg.regime_col is not None:
        cats = [cfg.regime_col] if cfg.regime_col in df.columns else []
    else:
        cats = [c for c in _DEFAULT_REGIME_COLS if c in df.columns]
    return numeric, cats


def walk_forward_meta_label(df: pd.DataFrame,
                            cfg: MetaLabelConfig | Mapping[str, Any] | None = None,
                            *,
                            daily: pd.DataFrame | None = None,
                            label_callback: Callable[[pd.DataFrame], Any] | None = None,
                            regime_fn: Callable[[pd.Timestamp], Any] | None = None,
                            feature_cols: Sequence[str] | None = None,
                            return_info: bool = False):
    """严格 walk-forward 的元标签训练与过滤，返回带概率/执行标记的结果表。

    输入 ``df`` 为长表，至少含 ``date``、``code``、``score``（可与
    ``model.lgbm.walk_forward_train`` 输出的 [date, code, score] 直接对接），
    可选含 regime / 波动率 / 流动性 / 因子特征列，以及未来收益列 ``fwd_ret`` 等。
    """
    cfg = _coerce_config(cfg)
    h = max(1, int(cfg.horizon))
    step = max(1, int(cfg.step))
    window = int(cfg.train_window_days)
    min_samples = max(1, int(cfg.min_train_samples))
    thr = float(cfg.prob_threshold)

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df 必须是 pandas DataFrame")
    if len(df) == 0:
        out = df.copy()
        out["p_execute"] = pd.Series(dtype=float)
        out["execute"] = pd.Series(dtype=bool)
        out["meta_action"] = pd.Series(dtype=object)
        out["filter_reason"] = pd.Series(dtype=object)
        out["retrain_date"] = pd.Series(dtype=object)
        return (out, []) if return_info else out

    required = {"date", "code", cfg.score_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"输入缺少必需列: {sorted(missing)}")

    d = df.copy().reset_index(drop=True)
    d["_dt"] = _normalize_dates(d["date"])
    if d["_dt"].isna().any():
        raise ValueError("date 列存在无法解析的日期")
    d["code"] = d["code"].astype(str).str.zfill(6)
    d = d.sort_values(["_dt", "code"]).reset_index(drop=True)

    if cfg.score_col not in d.columns:
        d[cfg.score_col] = np.nan

    # 市场状态回调 -> 合成类别列
    cat_cb_col: str | None = None
    if regime_fn is not None:
        cat_cb_col = "_regime_fn"
        uniq_dates = sorted(pd.to_datetime(d["_dt"].unique()))
        mapping = {dt: regime_fn(pd.Timestamp(dt)) for dt in uniq_dates}
        d[cat_cb_col] = d["_dt"].map(mapping)

    # 标签
    try:
        y = build_meta_labels(
            d, horizon=h, label_col=cfg.label_col, return_col=cfg.return_col,
            label_callback=label_callback, daily=daily, score_col=cfg.score_col,
            side_col=cfg.side_col, min_return=cfg.min_return,
        )
    except ValueError:
        # 没配标签来源：安全降级为全部无法判定，而不是抛一半异常
        y = pd.Series(np.nan, index=d.index, dtype=float)

    numeric_cols, cat_cols = _detect_feature_columns(d, cfg, feature_cols)
    if cat_cb_col:
        cat_cols.append(cat_cb_col)
    if not numeric_cols and not cat_cols:
        raise ValueError("没有可用特征列：至少需要 score 列或显式 extra_features/feature_cols")

    feat_raw = d[numeric_cols + cat_cols].copy()
    for c in numeric_cols:
        feat_raw[c] = pd.to_numeric(feat_raw[c], errors="coerce").astype(float)
    for c in cat_cols:
        feat_raw[c] = feat_raw[c].map(_FeaturePreprocessor._cat_val).astype(object)

    dates = sorted(pd.to_datetime(d["_dt"].unique()))
    n_dates = len(dates)
    date_pos = {dt: i for i, dt in enumerate(dates)}
    di = d["_dt"].map(date_pos).to_numpy(dtype=int)
    y_arr = y.to_numpy(dtype=float)

    n_rows = len(d)
    p_execute = np.full(n_rows, np.nan, dtype=float)
    retrain_idx = np.full(n_rows, -1, dtype=int)
    infos: list[dict[str, Any]] = []

    ri = h  # 最早重训日：至少需要 h 个历史交易日
    while ri < n_dates:
        train_max_idx = ri - h  # 只有 date_idx <= ri-h 的标签在 R 日已实现
        lo = 0 if window <= 0 else max(0, train_max_idx - window + 1)
        train_mask = (di >= lo) & (di <= train_max_idx) & np.isfinite(y_arr)
        n_train = int(train_mask.sum())
        if n_train < min_samples:
            ri += 1
            continue

        ytr = y_arr[train_mask]
        Xtr_raw = feat_raw.loc[train_mask]
        pre = _FeaturePreprocessor().fit(Xtr_raw, numeric_cols, cat_cols)
        Xtr = pre.transform(Xtr_raw)
        clf = MetaLabelClassifier(cfg.params, prob_threshold=thr)
        clf.fit(Xtr, ytr)
        if not clf.fitted_:
            ri += 1
            continue

        pr_lo = ri
        pr_hi = min(ri + step - 1, n_dates - 1)
        pred_mask = (di >= pr_lo) & (di <= pr_hi)
        if pred_mask.any():
            Xpr = pre.transform(feat_raw.loc[pred_mask])
            probs = clf.predict_proba(Xpr)
            p_execute[pred_mask] = probs
            retrain_idx[pred_mask] = ri
            infos.append({
                "retrain_date": pd.Timestamp(dates[ri]).strftime("%Y-%m-%d"),
                "n_train": n_train,
                "n_pos": int((ytr > 0.5).sum()),
                "n_pred": int(pred_mask.sum()),
                "constant_proba": clf.constant_proba_,
                "feature_importance": dict(clf.feature_importance_),
            })
        ri = pr_hi + 1

    out = d.drop(columns=["_dt"]).copy()
    out["date"] = pd.to_datetime(d["_dt"]).dt.strftime("%Y-%m-%d").to_numpy()
    out["p_execute"] = p_execute
    out["retrain_date"] = [
        pd.Timestamp(dates[i]).strftime("%Y-%m-%d") if i >= 0 else "" for i in retrain_idx
    ]
    out = apply_meta_filter(out, threshold=thr, p_col="p_execute",
                            veto_gate=cfg.veto_gate, signal_col=cfg.signal_col)
    if return_info:
        return out, infos
    return out


__all__ = [
    "DEFAULT_META_PARAMS",
    "MetaLabelConfig",
    "MetaLabelClassifier",
    "build_meta_labels",
    "walk_forward_meta_label",
    "apply_meta_filter",
]