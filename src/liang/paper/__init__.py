"""虚拟模拟盘（全虚拟资金）：盘后信号 → T+1 开盘虚拟撮合 → 台账/净值 → 手工成交对照。

严格红线：不连接券商、不写真实委托、不保存任何账户密钥/密码、不生成任何真实委托文件。
"""
from __future__ import annotations

from .ledger import Ledger, ledger_path  # noqa: F401
from .signals import (  # noqa: F401
    SIGNAL_COLS,
    generate_signal,
    load_signal,
    list_signal_dates,
    signal_dir,
    write_signal,
)

__all__ = ["Ledger", "ledger_path", "SIGNAL_COLS", "generate_signal", "load_signal",
           "list_signal_dates", "signal_dir", "write_signal"]