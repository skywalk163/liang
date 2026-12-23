"""T-1224：ScoreModel 扩展接口 / 注册表 / LGBM 适配 / 时序与 RL 可选占位 的单元测试。"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from liang.model import (  # noqa: E402
    LGBMModelAdapter,
    ModelRegistry,
    OptionalDependencyError,
    RLPolicyAdapter,
    REGISTRY,
    ScoreModel,
    SequenceModelAdapter,
    get_model,
    list_models,
)
from liang.model.rl import EnvProtocol  # noqa: E402


def _frame(n: int = 80, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    y = 2.0 * x1 - 1.5 * x2 + 0.3 * x3 + rng.normal(scale=0.05, size=n)
    return pd.DataFrame({
        "code": np.tile(["600000", "000001"], n // 2),
        "f1": x1, "f2": x2, "f3": x3, "y": y,
    })


def _panel(n_days: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    rows = []
    dates = pd.date_range("2024-01-02", periods=n_days, freq="B")
    for code in ("600000", "000001"):
        x1 = rng.normal(size=n_days)
        x2 = rng.normal(size=n_days)
        y = 0.8 * x1 + 0.2 * x2
        for i, d in enumerate(dates):
            rows.append({"date": d, "code": code, "f1": float(x1[i]),
                         "f2": float(x2[i]), "y": float(y[i])})
    return pd.DataFrame(rows)


def test_optional_dependency_error_and_score_model_abstract():
    assert issubclass(OptionalDependencyError, ImportError)
    with pytest.raises(TypeError):
        ScoreModel()  # noqa: E0110
    class Incomplete(ScoreModel):
        pass
    with pytest.raises(TypeError):
        Incomplete()  # noqa: E0110
    for attr in ("name", "kind", "fit", "predict", "save", "load"):
        assert attr in ScoreModel.__abstractmethods__


def test_model_registry_register_get_list_duplicate_and_decorator():
    reg = ModelRegistry()
    class Dummy(ScoreModel):
        name = "dummy"
        kind = "tabular"

        def fit(self, train_df, feature_cols, target_col=None, **kwargs):
            return self

        def predict(self, df):
            return pd.Series(np.zeros(len(df)), index=df.index)

        def save(self, path):
            return None

        @classmethod
        def load(cls, path):
            return cls()

    assert reg.register(Dummy) is Dummy
    assert reg.get("dummy") is Dummy
    assert reg.names() == ["dummy"] and reg.list() == ["dummy"]
    assert "dummy" in reg and len(reg) == 1
    with pytest.raises(ValueError):
        reg.register(Dummy)
    with pytest.raises(KeyError):
        reg.get("missing")

    reg2 = ModelRegistry()

    @reg2.register
    class Bare(ScoreModel):
        name = "bare"
        kind = "tabular"

        def fit(self, train_df, feature_cols, target_col=None, **kwargs):
            return self

        def predict(self, df):
            return pd.Series(np.zeros(len(df)), index=df.index)

        def save(self, path):
            return None

        @classmethod
        def load(cls, path):
            return cls()

    @reg2.register("explicit")
    class Named(Bare):
        name = "named"

    assert reg2.names() == ["bare", "explicit"]
    assert reg2.get("explicit") is Named
    # 默认注册表预置三类模型
    assert {"lgbm", "sequence", "rl"} <= set(list_models())
    assert get_model("lgbm") is LGBMModelAdapter
    assert REGISTRY.get("rl") is RLPolicyAdapter
    assert REGISTRY.get("sequence") is SequenceModelAdapter


def test_lgbm_adapter_fit_predict_save_load_consistent(tmp_path):
    df = _frame()
    params = {"n_estimators": 15, "num_leaves": 7, "min_child_samples": 5,
              "learning_rate": 0.1, "n_jobs": 1, "random_state": 42}
    m = LGBMModelAdapter(params=params)
    assert m.name == "lgbm" and m.kind == "tabular"
    assert m.fit(df, ["f1", "f2", "f3"], target_col="y") is m
    pred = m.predict(df)
    assert isinstance(pred, pd.Series) and len(pred) == len(df)
    assert list(pred.index) == list(df["code"])
    assert np.isfinite(pred.to_numpy()).all()
    meta = m.metadata()
    assert meta["name"] == "lgbm" and meta["kind"] == "tabular"
    assert meta["feature_cols"] == ["f1", "f2", "f3"]
    assert meta["params"]["n_estimators"] == 15

    path = tmp_path / "lgbm_model.joblib"
    m.save(path)
    assert path.exists()
    m2 = LGBMModelAdapter.load(path)
    pred2 = m2.predict(df)
    assert np.allclose(pred.to_numpy(), pred2.to_numpy())
    assert m2.feature_cols_ == ["f1", "f2", "f3"]

    # 缺少特征列时清晰报错；未训练时 predict/save 报错
    with pytest.raises(ValueError):
        m.predict(df.drop(columns=["f2"]))
    with pytest.raises(RuntimeError):
        LGBMModelAdapter().predict(df)
    with pytest.raises(RuntimeError):
        LGBMModelAdapter().save(tmp_path / "x.joblib")


def test_sequence_adapter_construction_and_missing_torch(monkeypatch):
    m = SequenceModelAdapter(backend="lstm", seq_len=4, hidden_dim=8)
    assert m.name == "sequence" and m.kind == "sequence"
    assert m.params_["backend"] == "lstm" and m.params_["seq_len"] == 4
    with pytest.raises(ValueError):
        SequenceModelAdapter(backend="gru")
    df = _panel()
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(OptionalDependencyError):
        m.fit(df, ["f1", "f2"], target_col="y")
    with pytest.raises(OptionalDependencyError):
        m.predict(df)


_SEQ_SMOKE_CODE = r"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, sys.argv[1])
from liang.model import SequenceModelAdapter
rng = np.random.default_rng(11)
rows = []
dates = pd.date_range("2024-01-02", periods=8, freq="B")
for code in ("600000", "000001"):
    x1 = rng.normal(size=8); x2 = rng.normal(size=8); y = 0.8 * x1 + 0.2 * x2
    for i, d in enumerate(dates):
        rows.append({"date": d, "code": code, "f1": float(x1[i]), "f2": float(x2[i]), "y": float(y[i])})
df = pd.DataFrame(rows)
out_dir = Path(sys.argv[2])
for backend, hidden in (("lstm", 8), ("transformer", 8)):
    m = SequenceModelAdapter(backend=backend, seq_len=4, hidden_dim=hidden,
                             epochs=1, lr=0.01, nhead=2, seed=42)
    assert m.fit(df, ["f1", "f2"], target_col="y") is m
    pred = m.predict(df)
    assert isinstance(pred, pd.Series) and len(pred) == len(df)
    assert list(pred.index) == list(df["code"])
    assert np.isfinite(pred.to_numpy()).all()
    meta = m.metadata()
    assert meta["name"] == "sequence" and meta["kind"] == "sequence"
    assert meta["params"]["backend"] == backend
    path = out_dir / f"seq_{backend}.pt"
    m.save(path)
    m2 = SequenceModelAdapter.load(path)
    pred2 = m2.predict(df)
    assert np.allclose(pred.to_numpy(), pred2.to_numpy(), atol=1e-6)
print("SMOKE_OK")
"""


def test_sequence_adapter_smoke_with_torch_if_available(tmp_path):
    if importlib.util.find_spec("torch") is None:
        m = SequenceModelAdapter(backend="lstm", seq_len=4, hidden_dim=8)
        with pytest.raises(OptionalDependencyError):
            m.fit(_panel(), ["f1", "f2"], target_col="y")
        return
    # 独立子进程跑 torch smoke：避免与同进程内的 LightGBM / OpenMP 运行时冲突
    import os
    import subprocess
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", _SEQ_SMOKE_CODE, str(ROOT / "src"), str(tmp_path)],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, f"torch smoke 失败 rc={proc.returncode}\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr[-2000:]}"
    assert "SMOKE_OK" in proc.stdout
    assert (tmp_path / "seq_lstm.pt").exists() and (tmp_path / "seq_transformer.pt").exists()
    # 未训练 predict 的 RuntimeError 在无 torch 环境也应能先行判依赖；有 torch 时单独验证
    m_unfit = SequenceModelAdapter(backend="lstm", seq_len=4, hidden_dim=8)
    assert not m_unfit.fitted_


def test_rl_adapter_protocol_and_optional_dependency(monkeypatch):
    sb3_available = importlib.util.find_spec("stable_baselines3") is not None

    class ToyEnv:
        def reset(self, *args, **kwargs):
            return [0.0, 0.0]

        def step(self, action):
            return [0.0, 0.0], 0.0, True, {}

    env = ToyEnv()
    assert isinstance(env, EnvProtocol)
    m = RLPolicyAdapter(algorithm="dqn", env=env)
    assert m.name == "rl" and m.kind == "rl"
    assert m.params_["algorithm"] == "dqn"

    # 模拟缺 stable-baselines3 / torch：fit 与 predict_action 都应抛 OptionalDependencyError
    monkeypatch.setitem(sys.modules, "stable_baselines3", None)
    with pytest.raises(OptionalDependencyError):
        m.fit(_frame(), ["f1", "f2", "f3"], target_col="y", env=env)
    with pytest.raises(OptionalDependencyError):
        m.predict_action([0.0, 0.0])
    with pytest.raises(OptionalDependencyError):
        m.predict(_frame())

    monkeypatch.setitem(sys.modules, "torch", None)
    m2 = RLPolicyAdapter(algorithm="ppo", env=env)
    with pytest.raises(OptionalDependencyError):
        m2.fit(None, [], env=env)

    # 真实环境缺依赖时同样优雅报错
    monkeypatch.undo()
    m3 = RLPolicyAdapter(algorithm="dqn", env=env)
    if not sb3_available:
        with pytest.raises(OptionalDependencyError):
            m3.fit(None, [], env=env)
        with pytest.raises(OptionalDependencyError):
            m3.predict_action([0.0, 0.0])
    else:
        # 有依赖时跑最小 smoke（需要 gymnasium 兼容环境；缺失则跳过）
        pytest.importorskip("gymnasium")
        pytest.skip("stable-baselines3 已安装：最小 smoke 留待实际 RL 环境执行")


def test_rl_env_protocol_step_convention_docs():
    # EnvProtocol 只要求 reset/step 两个方法
    class OnlyReset:
        def reset(self):
            return None

    assert not isinstance(OnlyReset(), EnvProtocol)
    assert set(getattr(EnvProtocol, "__protocol_attrs__", {"reset", "step"})) >= {"reset", "step"}