import logging
import os
from pathlib import Path
import tempfile
from typing import Generator
from sqlalchemy import create_engine, text, inspect, event
from sqlalchemy.orm import sessionmaker, declarative_base
from app.core.config import settings

logger = logging.getLogger("sqlens.database")

def format_database_url(url_str: str) -> str:
    """Format and normalize database URL for PostgreSQL/Supabase compatibility."""
    if not url_str:
        return "sqlite:///./sqlens.db"

    url_str = url_str.strip()

    # Convert legacy postgres:// prefix to postgresql://
    if url_str.startswith("postgres://"):
        url_str = "postgresql://" + url_str[len("postgres://"):]

    if url_str.startswith("sqlite"):
        # On Vercel serverless, the deployment directory is read-only; redirect relative SQLite paths to /tmp.
        if os.environ.get("VERCEL") and not url_str.startswith("sqlite:////") and ":memory:" not in url_str:
            sqlite_path = (Path(tempfile.gettempdir()) / "sqlens.db").as_posix()
            logger.warning(f"Redirecting relative SQLite URL to writable temp path: sqlite:///{sqlite_path}")
            return f"sqlite:///{sqlite_path}"
        return url_str

    # Ensure sslmode=require for remote PostgreSQL / Supabase
    if "postgresql" in url_str and "localhost" not in url_str and "127.0.0.1" not in url_str and "sslmode=" not in url_str:
        delimiter = "&" if "?" in url_str else "?"
        url_str = f"{url_str}{delimiter}sslmode=require"

    return url_str

def create_app_engine(raw_url: str):
    """Initialize database engine with fallback to local SQLite if PostgreSQL is unavailable."""
    db_url = format_database_url(raw_url)
    connect_args = {"check_same_thread": False} if db_url.startswith("sqlite") else {}
    
    try:
        eng = create_engine(
            db_url,
            pool_pre_ping=True,
            connect_args=connect_args
        )
        # Test connection
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info(f"Database connected using dialect: {eng.name}")
        return eng
    except Exception as e:
        if not db_url.startswith("sqlite"):
            logger.warning(f"PostgreSQL connection failed ({e}). Falling back to local SQLite database.")
            sqlite_path = (Path(tempfile.gettempdir()) / "sqlens.db").as_posix()
            fallback_url = f"sqlite:///{sqlite_path}"
            return create_engine(fallback_url, pool_pre_ping=True, connect_args={"check_same_thread": False})
        else:
            raise e

engine = create_app_engine(settings.DATABASE_URL)

@event.listens_for(engine, "connect")
def register_sqlite_functions(dbapi_connection, connection_record):
    """Register PostgreSQL-compatible scalar functions in SQLite."""
    if not hasattr(dbapi_connection, "create_function"):
        return

    import re
    from datetime import datetime

    def ilike(a, b):
        if a is None or b is None:
            return False
        pattern = re.escape(str(b)).replace(r"\%", ".*").replace(r"\_", ".")
        return bool(re.match(f"^{pattern}$", str(a), re.IGNORECASE))

    def date_trunc(part, dt_val):
        if not dt_val:
            return None
        dt_str = str(dt_val)[:19]
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%Y-%m-%dT%H:%M:%S"):
            try:
                d = datetime.strptime(dt_str, fmt)
                p = str(part).lower()
                if p == "year":
                    return d.strftime("%Y-01-01 00:00:00")
                elif p == "month":
                    return d.strftime("%Y-%m-01 00:00:00")
                elif p == "day":
                    return d.strftime("%Y-%m-%d 00:00:00")
                elif p == "hour":
                    return d.strftime("%Y-%m-%d %H:00:00")
            except ValueError:
                pass
        return str(dt_val)

    def timestamp_trunc(dt_val, part):
        return date_trunc(part, dt_val)

    def extract(part, dt_val):
        if not dt_val:
            return None
        dt_str = str(dt_val)[:19]
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%Y-%m-%dT%H:%M:%S"):
            try:
                d = datetime.strptime(dt_str, fmt)
                p = str(part).lower()
                if "year" in p:
                    return d.year
                elif "month" in p:
                    return d.month
                elif "day" in p:
                    return d.day
                elif "hour" in p:
                    return d.hour
            except ValueError:
                pass
        return None

    try:
        dbapi_connection.create_function("ilike", 2, ilike)
        dbapi_connection.create_function("date_trunc", 2, date_trunc)
        dbapi_connection.create_function("timestamp_trunc", 2, timestamp_trunc)
        dbapi_connection.create_function("extract", 2, extract)
    except Exception as e:
        logger.warning(f"Could not register SQLite custom functions: {e}")
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def get_db() -> Generator:
    """FastAPI dependency yielding database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def check_db_connection() -> bool:
    """Verify application database connectivity."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as e:
        logger.error(f"Database connection check failed: {e}")
        return False

def create_dataset_schema(schema_name: str) -> None:
    """
    Create an isolated PostgreSQL schema for a dataset.
    If sqlite is used, schema creation is a no-op as tables will use schema_name prefix.
    """
    if engine.name == "postgresql":
        with engine.connect() as conn:
            conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema_name}"'))
            conn.commit()

def drop_dataset_schema(schema_name: str) -> None:
    """
    Safely drop an isolated dataset schema and all its tables (CASCADE).
    """
    if engine.name == "postgresql":
        with engine.connect() as conn:
            conn.execute(text(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE'))
            conn.commit()
    elif engine.name == "sqlite":
        inspector = inspect(engine)
        with engine.connect() as conn:
            for table_name in inspector.get_table_names():
                if table_name.startswith(f"{schema_name}__"):
                    conn.execute(text(f'DROP TABLE IF EXISTS "{table_name}"'))
            conn.commit()
