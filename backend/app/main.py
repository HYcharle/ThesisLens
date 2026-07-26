"""FinScope - Financial Long-Document Research & Risk Review Agent."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: startup and shutdown."""
    import asyncio

    from app.database import init_db

    await init_db()

    # Preload search engine in background so first query is fast
    async def _preload_engine():
        from app.services.local_engine import get_engine
        eng = get_engine()
        if not eng._loaded:
            await asyncio.to_thread(eng.load)

    asyncio.create_task(_preload_engine())

    yield
    # Shutdown
    from app.database import close_db

    await close_db()


app = FastAPI(
    title="FinScope",
    description="Financial Long-Document Research & Risk Review Agent",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok", "service": "finscope"}


@app.get("/ready")
async def ready():
    from app.database import check_db

    db_ok = await check_db()
    return {"status": "ok" if db_ok else "degraded", "database": db_ok}


@app.get("/", include_in_schema=False)
async def serve_frontend():
    """Serve the demo frontend directly."""
    from pathlib import Path

    from fastapi.responses import HTMLResponse

    demo_path = Path(__file__).parent.parent.parent / "frontend" / "demo.html"
    if demo_path.exists():
        return HTMLResponse(content=demo_path.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>FinScope API</h1><p>Visit /docs for API documentation.</p>")


# Register API routers
from app.api.router import api_router  # noqa: E402

app.include_router(api_router, prefix="/api")
