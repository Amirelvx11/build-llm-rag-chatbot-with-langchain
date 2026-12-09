from functools import lru_cache
from sqlalchemy import Engine, create_engine
from src.core.config import get_settings


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Create and return the shared SQLAlchemy engine."""

    settings = get_settings()

    return create_engine(
        settings.database_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
        pool_recycle=1800,
        echo=settings.app_env == "development"
        and settings.log_level.upper() == "DEBUG",
    )


def dispose_engine() -> None:
    """Dispose of the shared connection pool."""

    if get_engine.cache_info().currsize:
        get_engine().dispose()
        get_engine.cache_clear()
