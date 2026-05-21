"""Tests for artifact ingestion API — issue #1542.

Covers: authorized upload, unauthorized access, oversized body (via header and
actual body), malformed requests, and confirmation that validation fires before
any store lookup or mutation.
"""

import pytest
from unittest.mock import patch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.artifacts import (
    MAX_ARTIFACT_BODY_SIZE,
    _artifact_store,
    router,
    validate_artifact_upload,
)
from src.api.middleware import AuthMiddleware


def _make_client(with_auth: bool = False) -> TestClient:
    app = FastAPI()
    if with_auth:
        app.add_middleware(AuthMiddleware)
    app.include_router(router, prefix="/api/v2")
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture(autouse=True)
def clear_store():
    _artifact_store.clear()
    yield
    _artifact_store.clear()


@pytest.fixture()
def client():
    return _make_client()


AUTH = {"Authorization": "Bearer test-token"}


class TestAuthorizedUpload:
    def test_upload_returns_201_with_metadata(self, client):
        resp = client.post("/api/v2/artifacts/run-abc", content=b"hello", headers=AUTH)
        assert resp.status_code == 201
        data = resp.json()
        assert data["run_id"] == "run-abc"
        assert data["size"] == 5
        assert "artifact_id" in data

    def test_uploaded_artifact_is_retrievable(self, client):
        resp = client.post("/api/v2/artifacts/run-xyz", content=b"data", headers=AUTH)
        artifact_id = resp.json()["artifact_id"]
        get_resp = client.get(f"/api/v2/artifacts/{artifact_id}", headers=AUTH)
        assert get_resp.status_code == 200
        assert get_resp.json()["run_id"] == "run-xyz"

    def test_empty_body_accepted(self, client):
        resp = client.post("/api/v2/artifacts/run-empty", content=b"", headers=AUTH)
        assert resp.status_code == 201
        assert resp.json()["size"] == 0

    def test_delete_artifact(self, client):
        artifact_id = client.post(
            "/api/v2/artifacts/run-del", content=b"x", headers=AUTH
        ).json()["artifact_id"]
        del_resp = client.delete(f"/api/v2/artifacts/{artifact_id}", headers=AUTH)
        assert del_resp.status_code == 204
        assert artifact_id not in _artifact_store


class TestUnauthorizedAccess:
    def test_upload_without_token_returns_401(self):
        c = _make_client(with_auth=True)
        resp = c.post("/api/v2/artifacts/run-secret", content=b"data")
        assert resp.status_code == 401
        assert len(_artifact_store) == 0

    def test_get_without_token_returns_401(self):
        c = _make_client(with_auth=True)
        resp = c.get("/api/v2/artifacts/some-id")
        assert resp.status_code == 401


class TestMaxBodySizeEnforcement:
    """Core requirement of issue #1542: validate BEFORE lookup or mutation."""

    def test_oversized_body_returns_413(self, client):
        """Actual oversized body is rejected with 413."""
        with patch("src.api.artifacts.MAX_ARTIFACT_BODY_SIZE", 50):
            resp = client.post(
                "/api/v2/artifacts/run-big",
                content=b"x" * 51,
                headers=AUTH,
            )
        assert resp.status_code == 413

    def test_oversized_body_does_not_store_artifact(self, client):
        """No artifact must be written when the upload is rejected."""
        with patch("src.api.artifacts.MAX_ARTIFACT_BODY_SIZE", 50):
            client.post(
                "/api/v2/artifacts/run-big",
                content=b"x" * 51,
                headers=AUTH,
            )
        assert len(_artifact_store) == 0

    def test_oversized_content_length_header_rejected_before_body_read(self, client):
        """Content-Length check fires before the body is read — no mutation occurs."""
        with patch("src.api.artifacts.MAX_ARTIFACT_BODY_SIZE", 50):
            # Body itself is small but Content-Length claims it's oversized
            resp = client.post(
                "/api/v2/artifacts/run-trick",
                content=b"small",
                headers={**AUTH, "content-length": "9999"},
            )
        assert resp.status_code == 413
        assert len(_artifact_store) == 0

    def test_exactly_at_limit_is_accepted(self, client):
        with patch("src.api.artifacts.MAX_ARTIFACT_BODY_SIZE", 50):
            resp = client.post(
                "/api/v2/artifacts/run-limit",
                content=b"y" * 50,
                headers=AUTH,
            )
        assert resp.status_code == 201


class TestMalformedRequests:
    def test_invalid_content_length_returns_400(self, client):
        resp = client.post(
            "/api/v2/artifacts/run-bad",
            content=b"data",
            headers={**AUTH, "content-length": "not-a-number"},
        )
        assert resp.status_code == 400

    def test_get_nonexistent_artifact_returns_404(self, client):
        resp = client.get("/api/v2/artifacts/ghost-id", headers=AUTH)
        assert resp.status_code == 404

    def test_delete_nonexistent_artifact_returns_404(self, client):
        resp = client.delete("/api/v2/artifacts/ghost-id", headers=AUTH)
        assert resp.status_code == 404
