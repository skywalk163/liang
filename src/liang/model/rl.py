"""强化学习策略适配器：EnvProtocol + RLPolicyAdapter（可选依赖懒加载）。

stable-baselines3 / torch 都是可选依赖：未安装时构造正常完成，
fit / predict_action / predict 抛出 OptionalDependencyError。
本模块不引入任何强制新依赖，也不接入实盘。
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import pandas as pd

from .base import OptionalDependencyError, ScoreModel, _score_series


@runtime_checkable
class EnvProtocol(Protocol):
    """强化学习环境协议。

    约定：
    - `reset()` 返回初始 observation（Gym 风格也可返回 (obs, info)）；
    - `step(action)` 返回 `(observation, reward, done, info)`，
      若为 Gymnasium 5 元组 `(obs, reward, terminated, truncated, info)` 也兼容。
    """

    def reset(self, *args, **kwargs) -> Any:
        ...

    def step(self, action: Any) -> tuple:
        ...


def _require_rl_deps():
    """懒加载 torch 与 stable-baselines3；缺任一给出可操作的安装提示。"""
    try:
        import torch  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        raise OptionalDependencyError(
            "RLPolicyAdapter 需要 PyTorch（可选依赖）：请执行 `pip install torch` 后启用。") from exc
    try:
        import stable_baselines3 as sb3
    except Exception as exc:  # noqa: BLE001
        raise OptionalDependencyError(
            "RLPolicyAdapter 需要 stable-baselines3（可选依赖）：请执行 "
            "`pip install stable-baselines3` 后启用；当前未安装，fit/predict_action 不可用。") from exc
    return sb3


class RLPolicyAdapter(ScoreModel):
    """ScoreModel 的强化学习策略适配（algorithm 可配置，依赖懒加载）。"""

    name = "rl"
    kind = "rl"

    def __init__(self, algorithm: str = "dqn", env: Any = None,
                 params: dict | None = None, **kwargs):
        self.algorithm = str(algorithm).lower()
        self.env = env
        self.params_ = {"algorithm": self.algorithm, **dict(params or {}), **kwargs}
        self.feature_cols_: list[str] = []
        self.model_ = None

    def fit(self, train_df: pd.DataFrame | None = None, feature_cols: list[str] | None = None,
            target_col: str | None = None, env: Any = None, **kwargs) -> "RLPolicyAdapter":
        sb3 = _require_rl_deps()
        env = env if env is not None else self.env
        if env is None:
            raise ValueError(
                "RLPolicyAdapter.fit 需要传入 env（实现 EnvProtocol 的环境）或构造时给 env=...")
        algo_map = {
            "dqn": getattr(sb3, "DQN", None),
            "ppo": getattr(sb3, "PPO", None),
            "a2c": getattr(sb3, "A2C", None),
            "sac": getattr(sb3, "SAC", None),
        }
        algo_cls = algo_map.get(self.algorithm)
        if algo_cls is None:
            raise ValueError(f"不支持的 RL algorithm: {self.algorithm}（可选 {sorted(algo_map)}）")
        total_timesteps = int(kwargs.pop("total_timesteps", 1000))
        params = {k: v for k, v in self.params_.items() if k != "algorithm"}
        model = algo_cls("MlpPolicy", env, verbose=0, **params)
        model.learn(total_timesteps=total_timesteps)
        self.model_ = model
        self.feature_cols_ = list(feature_cols or [])
        if train_df is not None and target_col is not None and target_col in train_df.columns \
                and not self.feature_cols_:
            self.feature_cols_ = [c for c in train_df.columns if c != target_col]
        return self

    def _predict_obs(self, observation, deterministic: bool = True):
        if self.model_ is None:
            raise RuntimeError("RLPolicyAdapter 尚未 fit")
        out = self.model_.predict(observation, deterministic=deterministic)
        if isinstance(out, tuple):
            return out[0]
        return out

    def predict_action(self, observation, deterministic: bool = True):
        _require_rl_deps()
        return self._predict_obs(observation, deterministic=deterministic)

    def predict(self, df: pd.DataFrame) -> pd.Series:
        _require_rl_deps()
        if self.model_ is None:
            raise RuntimeError("RLPolicyAdapter 尚未 fit")
        cols = list(self.feature_cols_)
        if cols:
            X = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy()
            acts = [self._predict_obs(row, deterministic=True) for row in X]
        else:
            acts = [self._predict_obs(row, deterministic=True) for _, row in df.iterrows()]
        vals = [float(a) if hasattr(a, "__float__") else a for a in acts]
        return _score_series(df, vals)

    def save(self, path) -> None:
        if self.model_ is None:
            raise RuntimeError("RLPolicyAdapter 尚未 fit，无法保存")
        p = Path(path)
        if p.parent and not p.parent.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": self.name, "kind": self.kind, "algorithm": self.algorithm,
            "model": self.model_, "feature_cols": list(self.feature_cols_),
            "params": dict(self.params_),
        }
        with open(p, "wb") as fh:
            pickle.dump(payload, fh)

    @classmethod
    def load(cls, path) -> "RLPolicyAdapter":
        try:
            with open(Path(path), "rb") as fh:
                payload = pickle.load(fh)
        except ImportError as exc:
            raise OptionalDependencyError(
                "加载 RLPolicyAdapter 需要其保存时使用的可选依赖（stable-baselines3 / torch）"
            ) from exc
        obj = cls(algorithm=payload.get("algorithm", "dqn"),
                  params=payload.get("params"))
        obj.model_ = payload.get("model")
        obj.feature_cols_ = list(payload.get("feature_cols") or [])
        return obj


__all__ = ["EnvProtocol", "RLPolicyAdapter"]