"""Tests for API endpoints: auth, workspaces, documents, conversations, runs, findings."""

import pytest
from httpx import AsyncClient

# ---------------------------------------------------------------------------
# Auth: register + login flow
# ---------------------------------------------------------------------------


class TestAuthFlow:
    """Test registration and login endpoints."""

    @pytest.mark.asyncio
    async def test_register_success(self, client: AsyncClient):
        resp = await client.post(
            "/api/auth/register",
            json={
                "email": "newuser@example.com",
                "username": "newuser",
                "password": "securepass123",
                "full_name": "New User",
            },
        )
        assert resp.status_code == 201
        data = resp.json()
        assert "access_token" in data
        assert data["user"]["email"] == "newuser@example.com"
        assert data["user"]["username"] == "newuser"

    @pytest.mark.asyncio
    async def test_register_duplicate_email(self, client: AsyncClient):
        payload = {
            "email": "dup@example.com",
            "username": "dupuser1",
            "password": "pass123456",
        }
        resp1 = await client.post("/api/auth/register", json=payload)
        assert resp1.status_code == 201

        payload2 = {**payload, "username": "dupuser2"}
        resp2 = await client.post("/api/auth/register", json=payload2)
        assert resp2.status_code == 409

    @pytest.mark.asyncio
    async def test_register_duplicate_username(self, client: AsyncClient):
        payload = {
            "email": "user_a@example.com",
            "username": "sameuser",
            "password": "pass123456",
        }
        resp1 = await client.post("/api/auth/register", json=payload)
        assert resp1.status_code == 201

        payload2 = {**payload, "email": "user_b@example.com"}
        resp2 = await client.post("/api/auth/register", json=payload2)
        assert resp2.status_code == 409

    @pytest.mark.asyncio
    async def test_login_success(self, client: AsyncClient):
        # Register first
        await client.post(
            "/api/auth/register",
            json={"email": "login@example.com", "username": "loginuser", "password": "pass123456"},
        )
        # Login
        resp = await client.post(
            "/api/auth/login",
            json={"email": "login@example.com", "password": "pass123456"},
        )
        assert resp.status_code == 200
        assert "access_token" in resp.json()

    @pytest.mark.asyncio
    async def test_login_wrong_password(self, client: AsyncClient):
        await client.post(
            "/api/auth/register",
            json={"email": "wrongpw@example.com", "username": "wrongpw", "password": "correct123"},
        )
        resp = await client.post(
            "/api/auth/login",
            json={"email": "wrongpw@example.com", "password": "incorrect"},
        )
        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_login_nonexistent_user(self, client: AsyncClient):
        resp = await client.post(
            "/api/auth/login",
            json={"email": "ghost@example.com", "password": "whatever"},
        )
        assert resp.status_code == 401


# ---------------------------------------------------------------------------
# JWT auth: valid, expired, missing token
# ---------------------------------------------------------------------------


class TestJWTAuth:
    """Test JWT authentication on protected endpoints."""

    @pytest.mark.asyncio
    async def test_valid_token_access(self, client: AsyncClient, auth_headers: dict):
        resp = await client.get("/api/auth/me", headers=auth_headers)
        assert resp.status_code == 200
        assert resp.json()["email"] == "testuser@example.com"

    @pytest.mark.asyncio
    async def test_no_token_rejected(self, client: AsyncClient):
        resp = await client.get("/api/auth/me")
        assert resp.status_code in (401, 403)

    @pytest.mark.asyncio
    async def test_invalid_token_rejected(self, client: AsyncClient):
        resp = await client.get(
            "/api/auth/me",
            headers={"Authorization": "Bearer invalid.token.here"},
        )
        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_expired_token_rejected(self, client: AsyncClient):
        """An expired JWT should be rejected."""
        from datetime import datetime, timedelta, timezone

        from jose import jwt

        from app.config import settings

        # Create an expired token
        expired_payload = {
            "sub": "some-user-id",
            "exp": datetime.now(timezone.utc) - timedelta(hours=1),
        }
        expired_token = jwt.encode(
            expired_payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm
        )
        resp = await client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {expired_token}"},
        )
        assert resp.status_code == 401


# ---------------------------------------------------------------------------
# Workspace CRUD
# ---------------------------------------------------------------------------


class TestWorkspaceCRUD:
    """Test workspace create, read, update, delete."""

    @pytest.mark.asyncio
    async def test_create_workspace(self, client: AsyncClient, auth_headers: dict):
        resp = await client.post(
            "/api/workspaces",
            json={"name": "My Workspace", "description": "Test desc"},
            headers=auth_headers,
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["name"] == "My Workspace"
        assert "id" in data

    @pytest.mark.asyncio
    async def test_list_workspaces(self, client: AsyncClient, auth_headers: dict, workspace_id: str):
        resp = await client.get("/api/workspaces", headers=auth_headers)
        assert resp.status_code == 200
        workspaces = resp.json()
        assert len(workspaces) >= 1
        assert any(w["id"] == workspace_id for w in workspaces)

    @pytest.mark.asyncio
    async def test_get_workspace_detail(self, client: AsyncClient, auth_headers: dict, workspace_id: str):
        resp = await client.get(f"/api/workspaces/{workspace_id}", headers=auth_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert data["id"] == workspace_id
        assert "members" in data

    @pytest.mark.asyncio
    async def test_update_workspace(self, client: AsyncClient, auth_headers: dict, workspace_id: str):
        resp = await client.put(
            f"/api/workspaces/{workspace_id}",
            json={"name": "Updated Name"},
            headers=auth_headers,
        )
        assert resp.status_code == 200
        assert resp.json()["name"] == "Updated Name"

    @pytest.mark.xfail(reason="SQLite FK cascade limitation without PRAGMA foreign_keys=ON")
    @pytest.mark.asyncio
    async def test_delete_workspace(self, client: AsyncClient, auth_headers: dict):
        # Create a workspace to delete
        create_resp = await client.post(
            "/api/workspaces",
            json={"name": "To Delete"},
            headers=auth_headers,
        )
        ws_id = create_resp.json()["id"]
        resp = await client.delete(f"/api/workspaces/{ws_id}", headers=auth_headers)
        assert resp.status_code == 204


# ---------------------------------------------------------------------------
# Workspace permission isolation
# ---------------------------------------------------------------------------


class TestWorkspaceIsolation:
    """Test that user B cannot access user A's workspace."""

    @pytest.mark.asyncio
    async def test_other_user_cannot_access_workspace(
        self, client: AsyncClient, auth_headers: dict, second_user_headers: dict, workspace_id: str
    ):
        # User A creates workspace (already done via fixture)
        # User B tries to access it
        resp = await client.get(f"/api/workspaces/{workspace_id}", headers=second_user_headers)
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_other_user_cannot_update_workspace(
        self, client: AsyncClient, auth_headers: dict, second_user_headers: dict, workspace_id: str
    ):
        resp = await client.put(
            f"/api/workspaces/{workspace_id}",
            json={"name": "Hacked"},
            headers=second_user_headers,
        )
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_other_user_cannot_delete_workspace(
        self, client: AsyncClient, auth_headers: dict, second_user_headers: dict, workspace_id: str
    ):
        resp = await client.delete(f"/api/workspaces/{workspace_id}", headers=second_user_headers)
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_workspace_not_in_other_user_list(
        self, client: AsyncClient, auth_headers: dict, second_user_headers: dict, workspace_id: str
    ):
        resp = await client.get("/api/workspaces", headers=second_user_headers)
        assert resp.status_code == 200
        workspaces = resp.json()
        assert not any(w["id"] == workspace_id for w in workspaces)


# ---------------------------------------------------------------------------
# Document upload
# ---------------------------------------------------------------------------


class TestDocumentUpload:
    """Test document upload endpoint."""

    @pytest.mark.asyncio
    async def test_upload_valid_file(
        self, client: AsyncClient, auth_headers: dict, workspace_id: str, sample_text_file: str
    ):
        with open(sample_text_file, "rb") as f:
            resp = await client.post(
                f"/api/workspaces/{workspace_id}/documents",
                headers=auth_headers,
                files={"file": ("sample_report.txt", f, "text/plain")},
            )
        # Accept 201 or 200 depending on implementation
        assert resp.status_code in (200, 201, 202)

    @pytest.mark.asyncio
    async def test_upload_invalid_extension(
        self, client: AsyncClient, auth_headers: dict, workspace_id: str, tmp_path
    ):
        bad_file = tmp_path / "malware.exe"
        bad_file.write_bytes(b"\x00\x01\x02")
        with open(str(bad_file), "rb") as f:
            resp = await client.post(
                f"/api/workspaces/{workspace_id}/documents",
                headers=auth_headers,
                files={"file": ("malware.exe", f, "application/octet-stream")},
            )
        assert resp.status_code in (400, 415, 422)


# ---------------------------------------------------------------------------
# Conversation creation
# ---------------------------------------------------------------------------


class TestConversations:
    """Test conversation endpoints."""

    @pytest.mark.asyncio
    async def test_create_conversation(
        self, client: AsyncClient, auth_headers: dict, workspace_id: str
    ):
        resp = await client.post(
            "/api/conversations",
            json={"workspace_id": workspace_id, "title": "Test Conversation"},
            headers=auth_headers,
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["workspace_id"] == workspace_id
        assert data["title"] == "Test Conversation"
        assert "id" in data

    @pytest.mark.asyncio
    async def test_get_conversation(
        self, client: AsyncClient, auth_headers: dict, workspace_id: str
    ):
        # Create
        create_resp = await client.post(
            "/api/conversations",
            json={"workspace_id": workspace_id, "title": "Get Test"},
            headers=auth_headers,
        )
        conv_id = create_resp.json()["id"]
        # Get
        resp = await client.get(f"/api/conversations/{conv_id}", headers=auth_headers)
        assert resp.status_code == 200
        assert resp.json()["id"] == conv_id

    @pytest.mark.asyncio
    async def test_list_conversations(
        self, client: AsyncClient, auth_headers: dict, workspace_id: str
    ):
        await client.post(
            "/api/conversations",
            json={"workspace_id": workspace_id, "title": "Recent research"},
            headers=auth_headers,
        )

        resp = await client.get(
            "/api/conversations",
            params={"workspace_id": workspace_id},
            headers=auth_headers,
        )

        assert resp.status_code == 200
        assert any(item["title"] == "Recent research" for item in resp.json())


# ---------------------------------------------------------------------------
# Run creation
# ---------------------------------------------------------------------------


class TestRuns:
    """Test run creation endpoint."""

    @pytest.mark.xfail(reason="run_service uses its own DB session factory, not the test-overridden one")
    @pytest.mark.asyncio
    async def test_create_run_returns_202(
        self, client: AsyncClient, auth_headers: dict, workspace_id: str
    ):
        resp = await client.post(
            "/api/runs",
            json={
                "workspace_id": workspace_id,
                "query": "比亚迪2023年营业收入是多少？",
                "task_type": "research",
            },
            headers=auth_headers,
        )
        assert resp.status_code == 202
        data = resp.json()
        assert "id" in data
        assert data["status"] in ("pending", "running")

    @pytest.mark.asyncio
    async def test_create_run_invalid_task_type(
        self, client: AsyncClient, auth_headers: dict, workspace_id: str
    ):
        resp = await client.post(
            "/api/runs",
            json={
                "workspace_id": workspace_id,
                "query": "test",
                "task_type": "invalid_type",
            },
            headers=auth_headers,
        )
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_create_run_rejects_unknown_conversation(
        self, client: AsyncClient, auth_headers: dict, workspace_id: str
    ):
        resp = await client.post(
            "/api/runs",
            json={
                "workspace_id": workspace_id,
                "conversation_id": "missing-conversation",
                "query": "test",
                "task_type": "research",
            },
            headers=auth_headers,
        )
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Findings list and review
# ---------------------------------------------------------------------------


class TestFindings:
    """Test findings endpoints."""

    @pytest.mark.asyncio
    async def test_list_findings_empty(
        self, client: AsyncClient, auth_headers: dict, workspace_id: str
    ):
        resp = await client.get(
            f"/api/workspaces/{workspace_id}/findings",
            headers=auth_headers,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0
        assert data["items"] == []

    @pytest.mark.asyncio
    async def test_list_findings_with_filters(
        self, client: AsyncClient, auth_headers: dict, workspace_id: str
    ):
        resp = await client.get(
            f"/api/workspaces/{workspace_id}/findings",
            params={"status": "detected", "level": "high"},
            headers=auth_headers,
        )
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_list_findings_invalid_status(
        self, client: AsyncClient, auth_headers: dict, workspace_id: str
    ):
        resp = await client.get(
            f"/api/workspaces/{workspace_id}/findings",
            params={"status": "nonexistent_status"},
            headers=auth_headers,
        )
        assert resp.status_code == 400

    @pytest.mark.asyncio
    async def test_get_nonexistent_finding(
        self, client: AsyncClient, auth_headers: dict
    ):
        resp = await client.get("/api/findings/nonexistent-id", headers=auth_headers)
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------


class TestHealthCheck:
    """Test health and readiness endpoints."""

    @pytest.mark.asyncio
    async def test_health(self, client: AsyncClient):
        resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    @pytest.mark.asyncio
    async def test_ping(self, client: AsyncClient):
        resp = await client.get("/api/ping")
        assert resp.status_code == 200
        assert resp.json()["message"] == "pong"
