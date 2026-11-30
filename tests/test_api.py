import pytest
from fastapi.testclient import TestClient

from pdf_rag.api.main import app

PASSWORD = "correct-horse-battery"


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def auth_client(client, db):
    client.post("/auth/register", json={"email": "carol@example.com", "password": PASSWORD})
    token = client.post(
        "/auth/token", data={"username": "carol@example.com", "password": PASSWORD}
    ).json()["access_token"]
    client.headers["Authorization"] = f"Bearer {token}"
    return client


def test_health(client):
    assert client.get("/health").json()["status"] == "healthy"


# ---------------------------------------------------------------- auth


def test_register_login_me(client, db):
    created = client.post("/auth/register", json={"email": "Dave@Example.com", "password": PASSWORD})
    assert created.status_code == 201
    assert created.json()["email"] == "dave@example.com"

    token = client.post("/auth/token", data={"username": "dave@example.com", "password": PASSWORD})
    assert token.status_code == 200

    me = client.get("/auth/me", headers={"Authorization": f"Bearer {token.json()['access_token']}"})
    assert me.json()["email"] == "dave@example.com"


def test_register_rejects_duplicate_and_weak_passwords(client, db):
    client.post("/auth/register", json={"email": "eve@example.com", "password": PASSWORD})
    again = client.post("/auth/register", json={"email": "EVE@example.com", "password": PASSWORD})
    assert again.status_code == 409
    weak = client.post("/auth/register", json={"email": "frank@example.com", "password": "short"})
    assert weak.status_code == 422


def test_login_rejects_wrong_password(client, db):
    client.post("/auth/register", json={"email": "gina@example.com", "password": PASSWORD})
    response = client.post("/auth/token", data={"username": "gina@example.com", "password": "wrong-password"})
    assert response.status_code == 401


@pytest.mark.parametrize(
    ("method", "path"),
    [("GET", "/documents"), ("POST", "/chat"), ("POST", "/compare"), ("POST", "/summarize"), ("GET", "/auth/me")],
)
def test_protected_routes_require_token(client, method, path):
    assert client.request(method, path).status_code == 401


def test_invalid_token_is_rejected(client, db):
    response = client.get("/documents", headers={"Authorization": "Bearer not-a-token"})
    assert response.status_code == 401


# ---------------------------------------------------------------- documents


def test_upload_rejects_non_pdf(auth_client):
    response = auth_client.post("/documents", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 400


def test_upload_rejects_fake_pdf(auth_client):
    response = auth_client.post(
        "/documents", files={"file": ("fake.pdf", b"not a pdf", "application/pdf")}
    )
    assert response.status_code == 400


def test_upload_list_delete_roundtrip(auth_client, sample_pdf_bytes):
    upload = auth_client.post(
        "/documents", files={"file": ("my doc.pdf", sample_pdf_bytes, "application/pdf")}
    )
    assert upload.status_code == 201
    assert upload.json()["total_pages"] == 2

    duplicate = auth_client.post(
        "/documents", files={"file": ("my doc.pdf", sample_pdf_bytes, "application/pdf")}
    )
    assert duplicate.status_code == 409

    assert [d["filename"] for d in auth_client.get("/documents").json()] == ["my doc.pdf"]
    assert auth_client.delete("/documents/my%20doc.pdf").status_code == 200
    assert auth_client.delete("/documents/my%20doc.pdf").status_code == 404


def test_delete_blocks_path_traversal(auth_client, isolated_settings):
    victim = isolated_settings.data_dir / "victim.pdf"
    victim.write_bytes(b"%PDF")
    response = auth_client.delete("/documents/..%2F..%2Fvictim.pdf")
    assert response.status_code in (400, 404)
    assert victim.exists()


def test_compare_requires_two_files(auth_client):
    assert auth_client.post("/compare", json={"filenames": ["a.pdf"]}).status_code == 422


def test_compare_same_file(auth_client):
    response = auth_client.post("/compare", json={"filenames": ["a.pdf", "a.pdf"]})
    assert response.status_code == 400


def test_chat_stream_sse(auth_client, sample_pdf_bytes, monkeypatch):
    import json

    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from pdf_rag.agent import decisions
    from pdf_rag.core import llm

    auth_client.post("/documents", files={"file": ("doc.pdf", sample_pdf_bytes, "application/pdf")})
    monkeypatch.setattr(llm, "get_llm", lambda: FakeListChatModel(responses=["Hello there"]))
    monkeypatch.setattr(decisions, "route", lambda *a: decisions.Route(action="search"))
    monkeypatch.setattr(decisions, "grade", lambda q, docs: docs)

    with auth_client.stream("POST", "/chat/stream", json={"question": "What is RAG?"}) as response:
        assert response.headers["content-type"].startswith("text/event-stream")
        events = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]

    assert events[0]["type"] == "session"
    assert events[-1]["type"] == "done"
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Hello there"


def test_chat_stream_reports_errors_as_events(auth_client):
    import json
    import uuid

    body = {"question": "hi", "session_id": str(uuid.uuid4())}
    with auth_client.stream("POST", "/chat/stream", json=body) as response:
        events = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]
    assert events == [{"type": "error", "detail": "Chat session not found."}]


def test_usage_endpoint(auth_client):
    report = auth_client.get("/usage/me?days=7").json()
    assert report["days"] == 7
    assert report["calls"] == 0


def test_budget_exceeded_returns_402(auth_client, monkeypatch):
    from pdf_rag.core import usage

    monkeypatch.setattr(usage, "spent_this_month", lambda: 5.0)
    monkeypatch.setenv("BUDGET_USD", "1")
    from pdf_rag.core.config import get_settings

    get_settings.cache_clear()
    response = auth_client.post("/compare", json={"filenames": ["a.pdf", "b.pdf"]})
    assert response.status_code == 402
    assert "budget" in response.json()["detail"].lower()


def test_metrics_and_request_id(client):
    response = client.get("/health", headers={"X-Request-ID": "abc123"})
    assert response.headers["X-Request-ID"] == "abc123"
    assert "http_requests_total" in client.get("/metrics").text
