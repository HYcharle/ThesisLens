"""Shared test fixtures for FinScope backend tests.

Provides:
- Async SQLite in-memory test database
- TestClient (httpx AsyncClient with app)
- FakeModelProvider fixture
- Auth helper (register + login, return token)
- Workspace fixture
- Sample document fixture
"""

import asyncio
import os
import sys
from typing import AsyncGenerator

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

# Ensure app is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import app.models.agent  # noqa: E402, F401
import app.models.document  # noqa: E402, F401
import app.models.evidence  # noqa: E402, F401
import app.models.risk  # noqa: E402, F401

# Import all models so their tables are registered with Base.metadata
import app.models.user  # noqa: E402, F401
from app.models.base import Base  # noqa: E402

# ---------------------------------------------------------------------------
# Database fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def event_loop():
    """Create a session-scoped event loop for async tests."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture
async def db_engine():
    """Create an in-memory SQLite async engine with all tables."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture
async def db_session(db_engine) -> AsyncGenerator[AsyncSession, None]:
    """Provide a transactional async session for tests."""
    session_factory = async_sessionmaker(db_engine, class_=AsyncSession, expire_on_commit=False)
    async with session_factory() as session:
        yield session


# ---------------------------------------------------------------------------
# App / TestClient fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def app(db_engine):
    """Create the FastAPI app with overridden DB session."""
    from app.database import get_session
    from app.main import app as fastapi_app

    session_factory = async_sessionmaker(db_engine, class_=AsyncSession, expire_on_commit=False)

    async def override_get_session():
        async with session_factory() as session:
            yield session

    fastapi_app.dependency_overrides[get_session] = override_get_session
    yield fastapi_app
    fastapi_app.dependency_overrides.clear()


@pytest_asyncio.fixture
async def client(app) -> AsyncGenerator[AsyncClient, None]:
    """Provide an httpx AsyncClient bound to the test app."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


# ---------------------------------------------------------------------------
# FakeModelProvider fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_provider():
    """Provide a FakeModelProvider instance for testing."""
    from app.gateway.fake_provider import FakeModelProvider

    return FakeModelProvider(default_response="This is a test response.")


# ---------------------------------------------------------------------------
# Auth helpers
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def auth_token(client: AsyncClient) -> str:
    """Register a test user and return a valid JWT token."""
    resp = await client.post(
        "/api/auth/register",
        json={
            "email": "testuser@example.com",
            "username": "testuser",
            "password": "testpass123",
            "full_name": "Test User",
        },
    )
    assert resp.status_code == 201, f"Registration failed: {resp.text}"
    return resp.json()["access_token"]


@pytest_asyncio.fixture
async def auth_headers(auth_token: str) -> dict:
    """Return Authorization headers with a valid token."""
    return {"Authorization": f"Bearer {auth_token}"}


@pytest_asyncio.fixture
async def second_user_token(client: AsyncClient) -> str:
    """Register a second test user and return their JWT token."""
    resp = await client.post(
        "/api/auth/register",
        json={
            "email": "user2@example.com",
            "username": "user2",
            "password": "testpass456",
            "full_name": "Second User",
        },
    )
    assert resp.status_code == 201, f"Registration failed: {resp.text}"
    return resp.json()["access_token"]


@pytest_asyncio.fixture
async def second_user_headers(second_user_token: str) -> dict:
    """Return Authorization headers for the second user."""
    return {"Authorization": f"Bearer {second_user_token}"}


# ---------------------------------------------------------------------------
# Workspace fixture
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def workspace_id(client: AsyncClient, auth_headers: dict) -> str:
    """Create a workspace and return its ID."""
    resp = await client.post(
        "/api/workspaces",
        json={"name": "Test Workspace", "description": "A test workspace"},
        headers=auth_headers,
    )
    assert resp.status_code == 201, f"Workspace creation failed: {resp.text}"
    return resp.json()["id"]


# ---------------------------------------------------------------------------
# Sample document fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_text_file(tmp_path):
    """Create a sample text file for upload testing."""
    content = (
        "第一章 公司概况\n"
        "比亚迪股份有限公司2023年年度报告。\n"
        "一、主要会计数据\n"
        "营业收入为6023.15亿元，同比增长42.04%。\n"
        "净利润为300.41亿元，同比增长80.72%。\n"
        "二、业务回顾\n"
        "公司新能源汽车销量达到302.44万辆。\n"
    )
    file_path = tmp_path / "sample_report.txt"
    file_path.write_text(content, encoding="utf-8")
    return str(file_path)


# ---------------------------------------------------------------------------
# Tool registry fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def tool_registry():
    """Provide a ToolRegistry with the financial_calculator tool registered."""
    from app.tools.financial_calculator import FinancialCalculatorTool
    from app.tools.registry import ToolRegistry

    registry = ToolRegistry()
    registry.register(FinancialCalculatorTool())
    return registry
