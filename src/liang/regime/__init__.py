"""市场状态识别与策略×状态绩效矩阵。"""
from __future__ import annotations

from .detector import (  # noqa: F401
    REGIME_COLS,
    confirmed_states,
    detect_regime,
    hysteresis,
    regime_label,
    save_regime,
)
from .matrix import (  # noqa: F401
    adaptive_backtest,
    dynamic_weights,
    regime_multiplier,
    strategy_regime_matrix,
)

__all__ = ["REGIME_COLS", "confirmed_states", "detect_regime", "hysteresis", "regime_label", "save_regime",
           "adaptive_backtest", "dynamic_weights", "regime_multiplier", "strategy_regime_matrix"]