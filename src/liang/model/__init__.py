"""模型包：LightGBM 横截面排序（S3）+ 可扩展模型接口（tabular / sequence / rl）。"""
from .lgbm import (DEFAULT_PARAMS, QUICK_PARAMS, FeatureScaler, build_feature_frame,
                   make_label_series, make_lgbm_score_fn, save_predictions, load_predictions,
                   walk_forward_train)
from .base import (OptionalDependencyError, ScoreModel, ModelRegistry, REGISTRY,
                   register_model, get_model, list_models)
from .lgbm_adapter import LGBMModelAdapter
from .sequence import SequenceModelAdapter
from .rl import EnvProtocol, RLPolicyAdapter

# 默认注册表登记三类扩展模型（lgbm / sequence / rl）
for _cls in (LGBMModelAdapter, SequenceModelAdapter, RLPolicyAdapter):
    if _cls.name not in REGISTRY:
        REGISTRY.register(_cls, name=_cls.name)

__all__ = [
    "DEFAULT_PARAMS", "QUICK_PARAMS", "FeatureScaler", "build_feature_frame", "make_label_series",
    "walk_forward_train", "save_predictions", "load_predictions", "make_lgbm_score_fn",
    "OptionalDependencyError", "ScoreModel", "ModelRegistry", "REGISTRY",
    "register_model", "get_model", "list_models",
    "LGBMModelAdapter", "SequenceModelAdapter", "RLPolicyAdapter", "EnvProtocol",
]