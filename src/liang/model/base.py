"""模型层统一抽象：ScoreModel / ModelRegistry / OptionalDependencyError。

只为量化打分模型提供稳定的扩展接口（表格 / 时序 / 强化学习），不改变既有
LightGBM 主流程。可选依赖（torch / stable-baselines3）一律懒加载，缺依赖时
抛清晰的 OptionalDependencyError，不在 import 阶段报错。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd


class OptionalDependencyError(ImportError):
    """缺少可选依赖时抛出：说明缺什么、怎么装、影响哪个能力。"""


class ScoreModel(ABC):
    """打分模型统一接口。"""

    @property
    @abstractmethod
    def name(self) -> str:
        """模型名（也是注册表键）。"""

    @property
    @abstractmethod
    def kind(self) -> str:
        """模型类型：tabular / sequence / rl。"""

    @abstractmethod
    def fit(self, train_df: pd.DataFrame, feature_cols: list[str],
            target_col: str | None = None, **kwargs) -> "ScoreModel":
        """训练模型；返回 self。"""

    @abstractmethod
    def predict(self, df: pd.DataFrame) -> pd.Series:
        """返回与 df 行对齐的分数 Series（index=code，无 code 列时沿用 df.index）。"""

    @abstractmethod
    def save(self, path) -> None:
        """把模型状态保存到指定路径。"""

    @classmethod
    @abstractmethod
    def load(cls, path) -> "ScoreModel":
        """从指定路径加载模型。"""

    def metadata(self) -> dict:
        """默认元信息：name / kind / feature_cols / params。"""
        return {
            "name": self.name,
            "kind": self.kind,
            "feature_cols": list(getattr(self, "feature_cols_", []) or []),
            "params": dict(getattr(self, "params_", {}) or {}),
        }


class ModelRegistry:
    """模型注册表：register/get/list/names；重复注册报错。"""

    def __init__(self) -> None:
        self._models: dict[str, Any] = {}

    def register(self, model: Any = None, name: str | None = None):
        """注册类或实例；支持 `@registry.register` / `@registry.register("x")`。"""
        if model is None:
            return lambda m: self.register(m, name=name)
        if isinstance(model, str) and name is None:
            nm = model
            return lambda m: self.register(m, name=nm)
        key = name or getattr(model, "name", None)
        if isinstance(model, type) and not isinstance(key, str):
            key = getattr(model, "__name__", "").lower()
        if not key:
            raise ValueError("注册模型需要显式 name 或模型自带 name 属性")
        key = str(key)
        if key in self._models:
            raise ValueError(f"模型重复注册: {key}")
        self._models[key] = model
        return model

    def get(self, name: str):
        key = str(name)
        if key not in self._models:
            raise KeyError(f"未注册的模型: {key}（可用: {self.names()}）")
        return self._models[key]

    def names(self) -> list[str]:
        return list(self._models.keys())

    def list(self) -> list[str]:
        return self.names()

    def __contains__(self, name: object) -> bool:
        return str(name) in self._models

    def __len__(self) -> int:
        return len(self._models)


REGISTRY = ModelRegistry()


def register_model(model: Any = None, name: str | None = None):
    return REGISTRY.register(model, name=name)


def get_model(name: str):
    return REGISTRY.get(name)


def list_models() -> list[str]:
    return REGISTRY.list()


def _score_series(df: pd.DataFrame, values) -> pd.Series:
    """把预测值包装成与 df 行对齐的 Series（index=code）。"""
    import numpy as np

    vals = np.asarray(values, dtype=float).reshape(-1)
    if "code" in df.columns:
        idx = pd.Index(df["code"].astype(str).str.zfill(6), name="code")
    else:
        idx = df.index
    return pd.Series(vals, index=idx, name="score")


__all__ = [
    "OptionalDependencyError",
    "ScoreModel",
    "ModelRegistry",
    "REGISTRY",
    "register_model",
    "get_model",
    "list_models",
]