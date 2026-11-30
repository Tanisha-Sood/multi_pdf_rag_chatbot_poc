import pytest
from fastapi.testclient import TestClient

from pdf_rag.api.main import app
from pdf_rag.services import documents


@pytest.fixture
def client():
    return TestClient(app)


def test_health(client):
    assert client.get("/health").json()["status"] == "healthy"


def test_upload_rejects_non_pdf(client):
    response = client.post("/documents", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 400


def test_upload_rejects_fake_pdf(client):
    response = client.post(
        "/documents", files={"file": ("fake.pdf", b"not a pdf", "application/pdf")}
    )
    assert response.status_code == 400


def test_upload_rejects_duplicate(client, isolated_settings):
    (isolated_settings.upload_dir / "dup.pdf").write_bytes(b"%PDF-1.4")
    response = client.post(
        "/documents", files={"file": ("dup.pdf", b"%PDF-1.4 new", "application/pdf")}
    )
    assert response.status_code == 409


def test_delete_blocks_path_traversal(client, isolated_settings, monkeypatch):
    monkeypatch.setattr(documents.vector_store, "delete_source", lambda _: 0)
    victim = isolated_settings.data_dir / "victim.pdf"
    victim.write_bytes(b"%PDF")
    response = client.delete("/documents/..%2Fvictim.pdf")
    assert response.status_code in (400, 404)
    assert victim.exists()


def test_compare_requires_two_files(client):
    assert client.post("/compare", json={"filenames": ["a.pdf"]}).status_code == 422


def test_compare_same_file(client):
    response = client.post("/compare", json={"filenames": ["a.pdf", "a.pdf"]})
    assert response.status_code == 400
