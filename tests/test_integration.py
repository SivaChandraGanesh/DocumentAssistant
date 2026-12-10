"""Automated database and FastAPI integration tests for Checkpoint 4."""

from contextlib import closing
import io
from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient
import pypdf
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
import pytest

import db
from main import app


def _build_pdf_bytes(pages_text: list[str], password: str | None = None) -> bytes:
    """Create a real in-memory PDF fixture using pypdf."""
    writer = pypdf.PdfWriter()
    for text in pages_text:
        page = writer.add_blank_page(width=612, height=792)
        if text:
            font_dict = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }
            )
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_dict})}
            )
            safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)
    if password is not None:
        writer.encrypt(password)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _build_deterministic_text(length: int) -> str:
    """Create deterministic, varied text of an exact length."""
    parts: list[str] = []
    idx = 0
    while sum(len(part) for part in parts) < length:
        parts.append(f"[chunk-seg-{idx:04d}]")
        idx += 1
    return "".join(parts)[:length]


@pytest.fixture()
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point DocumentAssistant at a temporary isolated SQLite database."""
    test_db = tmp_path / "isolated_test.db"
    monkeypatch.setenv(db.DB_PATH_ENV_VAR, str(test_db))
    return test_db


def test_init_db_creates_documents_and_chunks_tables(isolated_db: Path) -> None:
    db.init_db()

    with closing(sqlite3.connect(isolated_db)) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        assert {"documents", "chunks"}.issubset(tables)


def test_legacy_documents_survive_init_and_backfill_without_duplicates(
    isolated_db: Path,
) -> None:
    # Simulate a pre-Checkpoint-4 database containing only the documents table.
    legacy_id = "legacy-doc-001"
    legacy_text = _build_deterministic_text(2500)
    legacy_ts = "2026-12-08T10:00:00+00:00"

    with closing(sqlite3.connect(isolated_db)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE documents (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    filename TEXT,
                    text TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                INSERT INTO documents (id, title, filename, text, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (legacy_id, "Legacy Doc", "legacy.txt", legacy_text, legacy_ts),
            )

    # First initialization creates chunks table and backfills legacy_doc.
    db.init_db()
    # Second initialization must be idempotent and create no duplicate chunks.
    db.init_db()

    stored_doc = db.get_document(legacy_id)
    assert stored_doc is not None
    assert stored_doc["doc_id"] == legacy_id
    assert stored_doc["title"] == "Legacy Doc"
    assert stored_doc["text"] == legacy_text
    assert stored_doc["created_at"] == legacy_ts

    chunks = db.get_document_chunks(legacy_id)
    assert len(chunks) == 4
    assert [c["start_char"] for c in chunks] == [0, 800, 1600, 2400]
    assert [c["end_char"] for c in chunks] == [1000, 1800, 2500, 2500]


def test_failed_chunk_insertion_rolls_back_new_document(isolated_db: Path) -> None:
    db.init_db()

    bad_chunks = [
        {"chunk_index": 0, "text": "ok", "start_char": 0, "end_char": 2},
        # Duplicate chunk_index violates composite PRIMARY KEY (doc_id, chunk_index).
        {"chunk_index": 0, "text": "duplicate", "start_char": 0, "end_char": 9},
    ]

    with pytest.raises(sqlite3.IntegrityError):
        db.save_document(
            doc_id="atomic-fail-doc",
            title="Should Roll Back",
            text="ok duplicate",
            chunks=bad_chunks,
        )

    assert db.get_document("atomic-fail-doc") is None
    assert db.list_documents() == []
    assert db.get_document_chunks("atomic-fail-doc") == []


def test_foreign_key_enforcement_prevents_orphaned_chunks(isolated_db: Path) -> None:
    db.init_db()

    with pytest.raises(sqlite3.IntegrityError):
        with db._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO chunks (doc_id, chunk_index, text, start_char, end_char)
                VALUES (?, ?, ?, ?, ?)
                """,
                ("nonexistent-parent-id", 0, "orphan chunk", 0, 12),
            )


def test_json_txt_md_and_pdf_documents_are_chunked_and_isolated(
    isolated_db: Path,
) -> None:
    json_text = _build_deterministic_text(2500)
    txt_text = "TXT upload content: Hello 世界 🚀"
    md_text = "# Heading\n\nMarkdown body content."
    pdf_bytes = _build_pdf_bytes(["PDF Page 1 text.", "PDF Page 2 text."])

    with TestClient(app) as client:
        # JSON document (2,500 chars -> 4 chunks)
        r_json = client.post(
            "/documents",
            json={"title": "JSON 2500", "text": json_text},
        )
        assert r_json.status_code == 201
        json_id = r_json.json()["doc_id"]

        # TXT upload
        r_txt = client.post(
            "/documents/upload",
            files={"file": ("note.txt", txt_text.encode("utf-8"), "text/plain")},
        )
        assert r_txt.status_code == 201
        txt_id = r_txt.json()["doc_id"]

        # Markdown upload
        r_md = client.post(
            "/documents/upload",
            files={"file": ("readme.md", md_text.encode("utf-8"), "text/markdown")},
        )
        assert r_md.status_code == 201
        md_id = r_md.json()["doc_id"]

        # PDF upload
        r_pdf = client.post(
            "/documents/upload",
            files={"file": ("multi.pdf", pdf_bytes, "application/pdf")},
        )
        assert r_pdf.status_code == 201
        pdf_id = r_pdf.json()["doc_id"]

        # Verify JSON 2,500-char chunks
        c_json = client.get(f"/documents/{json_id}/chunks")
        assert c_json.status_code == 200
        json_chunks = c_json.json()
        assert [c["chunk_index"] for c in json_chunks] == [0, 1, 2, 3]
        assert [c["start_char"] for c in json_chunks] == [0, 800, 1600, 2400]
        assert [c["end_char"] for c in json_chunks] == [1000, 1800, 2500, 2500]
        for chunk in json_chunks:
            assert chunk["text"] == json_text[chunk["start_char"] : chunk["end_char"]]

        # Verify TXT, Markdown, and PDF chunks remain isolated per doc_id
        c_txt = client.get(f"/documents/{txt_id}/chunks")
        assert c_txt.status_code == 200
        assert c_txt.json() == [
            {
                "chunk_index": 0,
                "text": txt_text,
                "start_char": 0,
                "end_char": len(txt_text),
            }
        ]

        c_md = client.get(f"/documents/{md_id}/chunks")
        assert c_md.status_code == 200
        assert c_md.json()[0]["text"] == md_text

        c_pdf = client.get(f"/documents/{pdf_id}/chunks")
        assert c_pdf.status_code == 200
        expected_pdf_text = "PDF Page 1 text.\n\nPDF Page 2 text."
        assert c_pdf.json() == [
            {
                "chunk_index": 0,
                "text": expected_pdf_text,
                "start_char": 0,
                "end_char": len(expected_pdf_text),
            }
        ]


def test_empty_json_document_returns_empty_chunk_list_and_unknown_returns_404(
    isolated_db: Path,
) -> None:
    with TestClient(app) as client:
        r_empty = client.post("/documents", json={"title": "Empty", "text": ""})
        assert r_empty.status_code == 201
        empty_id = r_empty.json()["doc_id"]

        r_chunks = client.get(f"/documents/{empty_id}/chunks")
        assert r_chunks.status_code == 200
        assert r_chunks.json() == []

        r_missing = client.get("/documents/nonexistent-doc-id/chunks")
        assert r_missing.status_code == 404


def test_rejected_uploads_create_neither_documents_nor_chunks(
    isolated_db: Path,
) -> None:
    blank_pdf = _build_pdf_bytes([""])
    encrypted_pdf = _build_pdf_bytes(["Secret"], password="pw")

    with TestClient(app) as client:
        assert client.post(
            "/documents/upload",
            files={"file": ("empty.txt", b"", "text/plain")},
        ).status_code == 400
        assert client.post(
            "/documents/upload",
            files={"file": ("image.jpg", b"not-an-image", "image/jpeg")},
        ).status_code == 415
        assert client.post(
            "/documents/upload",
            files={"file": ("bad_utf8.txt", b"\xff\xfe\x80", "text/plain")},
        ).status_code == 400
        assert client.post(
            "/documents/upload",
            files={"file": ("blank.pdf", blank_pdf, "application/pdf")},
        ).status_code == 400
        assert client.post(
            "/documents/upload",
            files={"file": ("enc.pdf", encrypted_pdf, "application/pdf")},
        ).status_code == 400
        assert client.post(
            "/documents/upload",
            files={"file": ("bad.pdf", b"%PDF-1.4 corrupt", "application/pdf")},
        ).status_code == 400
        assert client.post(
            "/documents/upload",
            files={"file": ("big.txt", b"X" * (5 * 1024 * 1024 + 1), "text/plain")},
        ).status_code == 413

        assert client.get("/documents").json() == []

    with closing(sqlite3.connect(isolated_db)) as conn:
        doc_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        assert doc_count == 0
        assert chunk_count == 0
