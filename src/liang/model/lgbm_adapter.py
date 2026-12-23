"""LightGBM 表格模型适配器：把既有 lgbm.py 风格封装到 ScoreModel 接口。

不修改既有 `src/liang/model/lgbm.py` 的任何行为；仅复用其 FeatureScaler/参数。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .base import OptionalDependencyError, ScoreModel, _score_series
from .lgbm import DEFAULT_PARAMS, FeatureScaler


class LGBMModelAdapter(ScoreModel):
    """ScoreModel 的 LightGBM 适配：fit/predict/save/load。"""

    name = "lgbm"
    kind = "tabular"

    def __init__(self, params: dict | None = None, use_scaler: bool = True):
        self.params_ = dict(params or {})
        self.use_scaler = bool(use_scaler)
        self.feature_cols_: list[str] = []
        self.model_ = None
        self.scaler_: FeatureScaler | None = None

    def _require_lgbm(self):
        try:
            import lightgbm as lgb
            return lgb
        except Exception as exc:  # noqa: BLE001
            raise OptionalDependencyError(
                "LGBMModelAdapter 需要 lightgbm：请执行 `pip install lightgbm`") from exc

    def _features(self, df: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df 必须是 pandas.DataFrame")
        missing = [c for c in self.feature_cols_ if c not in df.columns]
        if missing:
            raise ValueError(f"输入缺少特征列: {missing}")
        X = df[self.feature_cols_].apply(pd.to_numeric, errors="coerce")
        if self.use_scaler and self.scaler_ is not None:
            X = self.scaler_.transform(X)
        return X

    def fit(self, train_df: pd.DataFrame, feature_cols: list[str],
            target_col: str | None = None, **kwargs) -> "LGBMModelAdapter":
        lgb = self._require_lgbm()
        if not isinstance(train_df, pd.DataFrame) or len(train_df) == 0:
            raise ValueError("train_df 不能为空")
        if target_col is None:
            target_col = "y"
        if target_col not in train_df.columns:
            raise ValueError(f"train_df 缺少目标列: {target_col}")
        cols = list(feature_cols or [])
        if not cols:
            raise ValueError("feature_cols 不能为空")
        self.feature_cols_ = cols
        X = train_df[cols].apply(pd.to_numeric, errors="coerce")
        y = pd.to_numeric(train_df[target_col], errors="coerce")
        mask = y.notna()
        X, y = X.loc[mask], y.loc[mask]
        if len(X) == 0:
            raise ValueError("没有有效的训练样本（目标列全为空）")
        if self.use_scaler:
            self.scaler_ = FeatureScaler().fit(X, cols)
            X = self.scaler_.transform(X)
        params = {**DEFAULT_PARAMS, **self.params_, **kwargs}
        self.model_ = lgb.LGBMRegressor(**params)
        self.model_.fit(X, y.to_numpy(dtype=float))
        return self

    def predict(self, df: pd.DataFrame) -> pd.Series:
        if self.model_ is None:
            raise RuntimeError("LGBMModelAdapter 尚未 fit")
        X = self._features(df)
        vals = self.model_.predict(X)
        return _score_series(df, vals)

    def save(self, path) -> None:
        if self.model_ is None:
            raise RuntimeError("LGBMModelAdapter 尚未 fit，无法保存")
        p = Path(path)
        if p.parent and not p.parent.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": self.name,
            "kind": self.kind,
            "model": self.model_,
            "scaler": self.scaler_,
            "feature_cols": list(self.feature_cols_),
            "params": dict(self.params_),
            "use_scaler": self.use_scaler,
        }
        try:
            import joblib
            joblib.dump(payload, p)
        except Exception:  # noqa: BLE001 joblib 不可用时退回 pickle
            import pickle
            with open(p, "wb") as fh:
                pickle.dump(payload, fh)

    @classmethod
    def load(cls, path) -> "LGBMModelAdapter":
        p = Path(path)
        try:
            import joblib
            payload = joblib.load(p)
        except Exception:  # noqa: BLE001
            import pickle
            with open(p, "rb") as fh:
                payload = pickle.load(fh)
        obj = cls(params=payload.get("params"), use_scaler=payload.get("use_scaler", True))
        obj.model_ = payload.get("model")
        obj.scaler_ = payload.get("scaler")
        obj.feature_cols_ = list(payload.get("feature_cols") or [])
        return obj


__all__ = ["LGBMModelAdapter"]