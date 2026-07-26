"""Database engine and session management - SQLite optimized."""

import asyncio
import sqlite3
from pathlib import Path

from sqlalchemy import event as sa_event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import settings

# SQLite needs special handling for concurrency
_is_sqlite = settings.database_url.startswith("sqlite")

# Extract raw database path for direct sqlite3 access
DB_PATH = ""
if _is_sqlite:
    DB_PATH = settings.database_url.replace("sqlite+aiosqlite:///", "").replace("sqlite:///", "")

_engine_kwargs: dict = {"echo": False}
if _is_sqlite:
    _engine_kwargs["connect_args"] = {"check_same_thread": False}

engine = create_async_engine(settings.database_url, **_engine_kwargs)
async_session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


@sa_event.listens_for(engine.sync_engine, "connect")
def _set_sqlite_pragma(dbapi_conn, connection_record):
    """Enable WAL mode and busy timeout for every new connection."""
    if _is_sqlite:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA busy_timeout=30000")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


# Ensure WAL at module load time
if _is_sqlite and DB_PATH:
    try:
        _conn = sqlite3.connect(DB_PATH, timeout=5)
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        _conn.close()
    except Exception:
        pass


def _sync_execute(sql: str, params: tuple = ()) -> list:
    """Execute SQL synchronously with its own connection (for write operations)."""
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    try:
        cursor = conn.execute(sql, params)
        result = cursor.fetchall()
        conn.commit()
        return result
    finally:
        conn.close()


async def execute_write(sql: str, params: tuple = ()) -> list:
    """Execute a write SQL statement in a thread to avoid blocking the event loop."""
    return await asyncio.to_thread(_sync_execute, sql, params)


async def init_db():
    """Create tables (for dev; production uses Alembic)."""
    from app.models.base import Base

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def close_db():
    await engine.dispose()


async def check_db() -> bool:
    try:
        async with engine.connect() as conn:
            await conn.execute(__import__("sqlalchemy").text("SELECT 1"))
        return True
    except Exception:
        return False


async def get_session() -> AsyncSession:
    async with async_session_factory() as session:
        try:
            yield session
            if session.in_transaction():
                await session.commit()
        except Exception:
            await session.rollback()
            raise
