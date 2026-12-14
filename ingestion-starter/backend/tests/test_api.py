from fastapi.testclient import TestClient

from main import create_app


def test_txt_upload_extracts_and_persists_text_for_inspection(tmp_path):
    app = create_app(tmp_path / "data")
    text = "First line.\nThe extracted text is shown exactly.\n"

    with TestClient(app) as client:
        upload = client.post(
            "/api/documents",
            files={"file": ("learning-notes.txt", text.encode("utf-8"), "text/plain")},
        )
        document_id = upload.json()["document"]["id"]
        inspector = client.get(f"/api/documents/{document_id}")
        listing = client.get("/api/documents")

    assert upload.status_code == 201
    assert upload.json()["extracted_text"] == text
    assert upload.json()["document"]["filename"] == "learning-notes.txt"
    assert upload.json()["document"]["extraction_status"] == "complete"
    assert inspector.status_code == 200
    assert inspector.json()["extracted_text"] == text
    assert listing.json()["documents"][0]["id"] == document_id
    assert "extracted_text" not in listing.json()["documents"][0]


def test_upload_rejects_non_txt_and_invalid_utf8(tmp_path):
    app = create_app(tmp_path / "data")

    with TestClient(app) as client:
        unsupported = client.post(
            "/api/documents",
            files={"file": ("notes.pdf", b"not a text file", "application/pdf")},
        )
        invalid_text = client.post(
            "/api/documents",
            files={"file": ("notes.txt", b"\xff\xfe", "text/plain")},
        )

    assert unsupported.status_code == 415
    assert "Only .txt files" in unsupported.json()["detail"]
    assert invalid_text.status_code == 400
    assert "UTF-8" in invalid_text.json()["detail"]
