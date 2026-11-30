import pytest
from fastapi.testclient import TestClient

from pdf_rag.api.main import app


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


def test_upload_list_delete_roundtrip(client, db, sample_pdf_bytes):
    upload = client.post(
        "/documents", files={"file": ("doc.pdf", sample_pdf_bytes, "application/pdf")}
    )
    assert upload.status_code == 201
    assert upload.json()["total_pages"] == 2

    duplicate = client.post(
        "/documents", files={"file": ("doc.pdf", sample_pdf_bytes, "application/pdf")}
    )
    assert duplicate.status_code == 409

    assert [d["filename"] for d in client.get("/documents").json()] == ["doc.pdf"]
    assert client.delete("/documents/doc.pdf").status_code == 200
    assert client.delete("/documents/doc.pdf").status_code == 404


def test_delete_blocks_path_traversal(client, db, isolated_settings):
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
