"""数据层：本地数据湖（store）+ 数据源（sources）+ 辅助数据（aux）+ 同步与质检（sync/quality）。"""
from .store import (  # noqa: F401
    DAILY_COLUMNS,
    daily_dir,
    aux_dir,
    daily_files,
    date_range,
    duck,
    has_daily,
    latest_date,
    list_codes,
    load_table,
    normalize_code,
    normalize_daily,
    read_aux,
    read_daily,
    save_table,
    trade_dates,
    write_aux,
    write_daily,
)

# 另类数据抽象接口（T-1223）：只做导出，不改既有数据层函数
from .alternative import (  # noqa: F401,E402
    ALT_COLS,
    AlternativeDataProvider,
    LocalAlternativeProvider,
    LogisticsProvider,
    NewsSentimentProvider,
    ProviderRegistry,
    REGISTRY,
    SatelliteImageryProvider,
    get_provider,
    list_providers,
    register_provider,
)

__all__ = [
    "ALT_COLS", "AlternativeDataProvider", "LocalAlternativeProvider",
    "NewsSentimentProvider", "SatelliteImageryProvider", "LogisticsProvider",
    "ProviderRegistry", "REGISTRY", "register_provider", "get_provider", "list_providers",
]