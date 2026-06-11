import os

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DB_URL", None)

if not DATABASE_URL:
    raise RuntimeError("DB_URL environment variable is not set.")


def _get_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default

engine = create_engine(
    DATABASE_URL,
    echo=False,
    future=True,
    pool_pre_ping=True,
    pool_recycle=_get_int_env("DB_POOL_RECYCLE_SECONDS", 1800),
    connect_args={
        "connect_timeout": _get_int_env("DB_CONNECT_TIMEOUT_SECONDS", 10),
        "keepalives": 1,
        "keepalives_idle": _get_int_env("DB_KEEPALIVES_IDLE_SECONDS", 30),
        "keepalives_interval": _get_int_env("DB_KEEPALIVES_INTERVAL_SECONDS", 10),
        "keepalives_count": _get_int_env("DB_KEEPALIVES_COUNT", 5),
        "application_name": os.getenv("DB_APPLICATION_NAME", "invoice_agent"),
    },
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
)


def get_db():
    """
    Yields a DB session and closes it afterwards.
    Useful for scripts, services, or FastAPI-style dependency injection.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
