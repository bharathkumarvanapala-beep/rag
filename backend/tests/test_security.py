import base64

from fastapi.testclient import TestClient

from rag_app import main
from rag_app.config import Settings


def make_protected_app(tmp_path, password="strong-secret-password"):
    return main.create_app(
        Settings(
            data_dir=tmp_path / "rag-data",
            app_password=password,
            app_session_secret="test-signing-secret-0123456789",
        )
    )


def test_protected_app_blocks_unauthenticated_api_and_docs(tmp_path):
    app = make_protected_app(tmp_path)

    with TestClient(app) as client:
        health = client.get("/api/health")
        auth_status = client.get("/api/auth/status")
        home = client.get("/")
        status = client.get("/api/status")
        docs = client.get("/docs")
        openapi = client.get("/openapi.json")
        query = client.post("/api/query", json={"question": "Hello?"})

    assert health.status_code == 200
    assert auth_status.json() == {"auth_enabled": True, "authenticated": False}
    assert home.status_code == 200
    assert status.status_code == 401
    assert query.status_code == 401
    assert docs.status_code == 404
    assert openapi.status_code == 404
    assert health.headers["x-content-type-options"] == "nosniff"
    assert health.headers["x-frame-options"] == "DENY"
    assert health.headers["cache-control"] == "no-store"


def test_login_cookie_allows_api_and_logout_revokes_access(tmp_path):
    app = make_protected_app(tmp_path, password="my-rag-password")

    with TestClient(app) as client:
        bad_login = client.post("/api/auth/login", json={"password": "wrong"})
        assert bad_login.status_code == 401

        good_login = client.post(
            "/api/auth/login", json={"password": "my-rag-password"}
        )
        assert good_login.status_code == 200
        assert good_login.json()["authenticated"] is True
        assert "rag_session" in client.cookies

        status = client.get("/api/status")
        assert status.status_code == 200
        assert status.json()["data_dir"] == "protected server storage"

        auth_status = client.get("/api/auth/status")
        assert auth_status.json() == {"auth_enabled": True, "authenticated": True}

        logout = client.post("/api/auth/logout")
        assert logout.status_code == 200
        assert client.get("/api/status").status_code == 401


def test_basic_and_bearer_auth_work_for_protected_api(tmp_path):
    app = make_protected_app(tmp_path, password="api-password")
    basic_token = base64.b64encode(b"admin:api-password").decode("ascii")

    with TestClient(app) as client:
        basic_resp = client.get(
            "/api/documents", headers={"Authorization": f"Basic {basic_token}"}
        )
        bearer_resp = client.get(
            "/api/documents", headers={"Authorization": "Bearer api-password"}
        )
        wrong_resp = client.get(
            "/api/documents", headers={"Authorization": "Bearer wrong"}
        )

    assert basic_resp.status_code == 200
    assert bearer_resp.status_code == 200
    assert wrong_resp.status_code == 401


def test_login_rate_limits_repeated_failures(tmp_path):
    app = make_protected_app(tmp_path, password="correct-password")

    with TestClient(app) as client:
        for _ in range(8):
            resp = client.post("/api/auth/login", json={"password": "wrong"})
            assert resp.status_code == 401

        locked = client.post("/api/auth/login", json={"password": "correct-password"})

    assert locked.status_code == 429
    assert "Retry-After" in locked.headers
