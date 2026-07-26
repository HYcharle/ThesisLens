"""FinScope background worker.

This is a minimal worker process. In the current architecture, heavy work
(document parsing, agent runs) is executed inside the API process via
``asyncio.create_task``. This worker exists as a placeholder for a future
queue-based setup (Celery / arq) and currently only:

  - Verifies connectivity to Redis and the database
  - Runs a lightweight heartbeat loop

Run directly:
    python -m app.workers.worker

Environment:
    REDIS_URL   - Redis connection string
    DATABASE_URL - SQLAlchemy database URL
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal

logger = logging.getLogger("finscope.worker")

HEARTBEAT_INTERVAL = float(os.environ.get("WORKER_HEARTBEAT_INTERVAL", "30"))


async def _check_redis() -> bool:
    """Ping Redis to verify connectivity."""
    redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    try:
        import redis.asyncio as aioredis

        client = aioredis.from_url(redis_url)
        await client.ping()
        await client.aclose()
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("Redis check failed: %s", exc)
        return False


async def _check_database() -> bool:
    """Run a trivial query to verify DB connectivity."""
    try:
        from app.database import check_db

        return await check_db()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Database check failed: %s", exc)
        return False


async def run() -> None:
    """Main worker loop: periodic health heartbeat."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger.info("FinScope worker starting...")

    # Initial connectivity report
    redis_ok = await _check_redis()
    db_ok = await _check_database()
    logger.info("Initial checks - redis=%s database=%s", redis_ok, db_ok)

    # Graceful shutdown on SIGTERM/SIGINT
    stop = asyncio.Event()
    loop = asyncio.get_event_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:
            # Windows does not support add_signal_handler for all signals
            pass

    logger.info("Worker ready. Heartbeat every %.0fs. (Queue processing not yet implemented.)", HEARTBEAT_INTERVAL)

    tick = 0
    while not stop.is_set():
        try:
            await asyncio.wait_for(stop.wait(), timeout=HEARTBEAT_INTERVAL)
        except asyncio.TimeoutError:
            tick += 1
            logger.info("Worker heartbeat #%d", tick)

    logger.info("Worker shutting down.")


if __name__ == "__main__":
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass
