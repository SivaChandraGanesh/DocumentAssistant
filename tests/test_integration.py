"""Automated database and FastAPI integration tests (Checkpoints 4 & 5).

Uses isolated temporary SQLite databases and controlled deterministic mock
embeddings so integration tests verify persistence, migration, rollback,
and HTTP endpoints quickly without repeatedly loading the PyTorch model.
"""

from contextlib import closing
import io
import json
from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient
import numpy as np
import pypdf
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
import pytest

import db
import embeddings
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


def _mock_embed_texts(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """Produce deterministic 384-D normalized topic vectors for fast tests."""
    results: list[list[float]] = []
    for text in texts:
        lower = text.lower()
        vec = np.zeros(embeddings.EMBEDDING_DIMENSION, dtype=np.float64)
        if any(word in lower for word in ("machine", "learning", "neural", "training")):
            vec[0] = 1.0
        elif any(word in lower for word in ("planet", "saturn", "solar", "rings", "astronomy")):
            vec[1] = 1.0
        else:
            vec[2 + (sum(ord(ch) for ch in text) % 50)] = 1.0
        vec = vec / np.linalg.norm(vec)
        results.append(vec.tolist())
    return results


@pytest.fixture()
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point DocumentAssistant at a temporary SQLite DB with controlled mock embeddings."""
    test_db = tmp_path / "isolated_test.db"
    monkeypatch.setenv(db.DB_PATH_ENV_VAR, str(test_db))
    monkeypatch.setattr(embeddings, "embed_texts", _mock_embed_texts)
    return test_db


def test_init_db_creates_documents_and_chunks_tables_with_embedding_columns(
    isolated_db: Path,
) -> None:
    db.init_db()

    with closing(sqlite3.connect(isolated_db)) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        cols = {
            row[1]
            for row in conn.execute("PRAGMA table_info(chunks)").fetchall()
        }
        assert {"documents", "chunks"}.issubset(tables)
        assert {"embedding", "embedding_model"}.issubset(cols)


def test_legacy_checkpoint4_migration_and_backfill_without_duplicates_or_regen(
    isolated_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Simulate a Checkpoint 4 database whose chunks table lacks embedding columns.
    legacy_id = "legacy-doc-001"
    legacy_text = _build_deterministic_text(2500)
    legacy_ts = "2026-12-08T10:00:00+00:00"
    legacy_chunkless_id = "legacy-doc-unchunked"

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
                CREATE TABLE chunks (
                    doc_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    start_char INTEGER NOT NULL,
                    end_char INTEGER NOT NULL,
                    PRIMARY KEY (doc_id, chunk_index),
                    FOREIGN KEY (doc_id) REFERENCES documents (id)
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
            conn.execute(
                """
                INSERT INTO chunks (doc_id, chunk_index, text, start_char, end_char)
                VALUES (?, ?, ?, ?, ?)
                """,
                (legacy_id, 0, legacy_text[:1000], 0, 1000),
            )
            conn.execute(
                """
                INSERT INTO documents (id, title, filename, text, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (legacy_chunkless_id, "Saturn Planet Guide", None, "Saturn has bright icy rings.", legacy_ts),
            )

    embed_calls = 0

    def _counting_embed(texts: list[str], batch_size: int = 32) -> list[list[float]]:
        nonlocal embed_calls
        embed_calls += len(texts)
        return _mock_embed_texts(texts, batch_size=batch_size)

    monkeypatch.setattr(embeddings, "embed_texts", _counting_embed)

    # First init migrates columns, backfills unchunked doc, and embeds both missing chunks.
    db.init_db()
    assert embed_calls == 2

    # Second init must be idempotent: zero new chunks and zero regenerated embeddings.
    db.init_db()
    assert embed_calls == 2

    stored_doc = db.get_document(legacy_id)
    assert stored_doc is not None
    assert stored_doc["title"] == "Legacy Doc"
    assert stored_doc["created_at"] == legacy_ts

    assert len(db.get_document_chunks(legacy_id)) == 1
    assert len(db.get_document_chunks(legacy_chunkless_id)) == 1

    # Verify backfilled legacy document is immediately searchable via POST /search.
    with TestClient(app) as client:
        r_search = client.post("/search", json={"question": "Which planet has rings?", "k": 3})
        assert r_search.status_code == 200
        results = r_search.json()["results"]
        assert results[0]["doc_id"] == legacy_chunkless_id


def test_failed_chunk_insertion_rolls_back_new_document(isolated_db: Path) -> None:
    db.init_db()

    bad_chunks = [
        {"chunk_index": 0, "text": "ok", "start_char": 0, "end_char": 2},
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


def test_json_txt_md_and_pdf_documents_are_chunked_embedded_and_searchable(
    isolated_db: Path,
) -> None:
    json_text = _build_deterministic_text(2500)
    txt_text = "Machine learning models learn patterns from training data."
    md_text = "# Astronomy\n\nSaturn is a gas giant planet famous for its rings."
    pdf_bytes = _build_pdf_bytes(["PDF Page 1 text.", "PDF Page 2 text."])

    with TestClient(app) as client:
        r_json = client.post("/documents", json={"title": "JSON 2500", "text": json_text})
        assert r_json.status_code == 201
        json_id = r_json.json()["doc_id"]

        r_txt = client.post(
            "/documents/upload",
            files={"file": ("ml_notes.txt", txt_text.encode("utf-8"), "text/plain")},
        )
        assert r_txt.status_code == 201
        txt_id = r_txt.json()["doc_id"]

        r_md = client.post(
            "/documents/upload",
            files={"file": ("space.md", md_text.encode("utf-8"), "text/markdown")},
        )
        assert r_md.status_code == 201
        md_id = r_md.json()["doc_id"]

        r_pdf = client.post(
            "/documents/upload",
            files={"file": ("multi.pdf", pdf_bytes, "application/pdf")},
        )
        assert r_pdf.status_code == 201
        pdf_id = r_pdf.json()["doc_id"]

        # Verify chunks endpoint does not expose raw embeddings.
        c_json = client.get(f"/documents/{json_id}/chunks")
        assert c_json.status_code == 200
        json_chunks = c_json.json()
        assert [c["start_char"] for c in json_chunks] == [0, 800, 1600, 2400]
        assert "embedding" not in json_chunks[0]

        # Verify document endpoint does not expose raw embeddings.
        d_txt = client.get(f"/documents/{txt_id}").json()
        assert "embedding" not in d_txt

        # Verify semantic search ranks matching documents cleanly.
        s_ml = client.post("/search", json={"question": "How does machine learning work?", "k": 2})
        assert s_ml.status_code == 200
        ml_results = s_ml.json()["results"]
        assert len(ml_results) == 2
        assert ml_results[0]["doc_id"] == txt_id
        assert ml_results[0]["title"] == "ml_notes.txt"
        assert "embedding" not in ml_results[0]

        s_space = client.post("/search", json={"question": "Which planet has rings?", "k": 2})
        assert s_space.status_code == 200
        assert s_space.json()["results"][0]["doc_id"] == md_id

        assert client.get(f"/documents/{pdf_id}/chunks").status_code == 200

    # Verify JSON embeddings persisted in SQLite with expected model and dimension.
    with closing(sqlite3.connect(isolated_db)) as conn:
        rows = conn.execute("SELECT embedding, embedding_model FROM chunks").fetchall()
        assert len(rows) == 7
        for raw_vec, model_name in rows:
            parsed = json.loads(raw_vec)
            assert len(parsed) == embeddings.EMBEDDING_DIMENSION
            assert model_name == embeddings.MODEL_NAME


def test_failed_embedding_generation_does_not_partially_save_document(
    isolated_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(app) as client:
        def _boom(texts: list[str], batch_size: int = 32) -> list[list[float]]:
            raise embeddings.EmbeddingError("Simulated model failure")

        monkeypatch.setattr(embeddings, "embed_texts", _boom)

        r_json = client.post("/documents", json={"title": "Should Not Persist", "text": "Hello world"})
        assert r_json.status_code == 503

        r_upload = client.post(
            "/documents/upload",
            files={"file": ("fail.txt", b"Hello upload", "text/plain")},
        )
        assert r_upload.status_code == 503

        assert client.get("/documents").json() == []


def test_empty_json_document_search_validation_and_rejected_uploads(
    isolated_db: Path,
) -> None:
    blank_pdf = _build_pdf_bytes([""])
    encrypted_pdf = _build_pdf_bytes(["Secret"], password="pw")

    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}

        r_empty = client.post("/documents", json={"title": "Empty", "text": ""})
        assert r_empty.status_code == 201
        empty_id = r_empty.json()["doc_id"]
        assert client.get(f"/documents/{empty_id}/chunks").json() == []
        assert client.get("/documents/nonexistent-doc-id/chunks").status_code == 404

        # Search validation (HTTP 422)
        assert client.post("/search", json={"question": "", "k": 3}).status_code == 422
        assert client.post("/search", json={"question": "   ", "k": 3}).status_code == 422
        assert client.post("/search", json={"question": "valid", "k": 0}).status_code == 422
        assert client.post("/search", json={"question": "valid", "k": -2}).status_code == 422
        assert client.post("/search", json={"question": "valid", "k": 101}).status_code == 422

        # Upload error regressions + 5 MB boundary (with mock embeddings for speed)
        assert client.post("/documents/upload", files={"file": ("empty.txt", b"", "text/plain")}).status_code == 400
        assert client.post("/documents/upload", files={"file": ("image.jpg", b"jpg", "image/jpeg")}).status_code == 415
        assert client.post("/documents/upload", files={"file": ("bad_utf8.txt", b"\xff\xfe", "text/plain")}).status_code == 400
        assert client.post("/documents/upload", files={"file": ("blank.pdf", blank_pdf, "application/pdf")}).status_code == 400
        assert client.post("/documents/upload", files={"file": ("enc.pdf", encrypted_pdf, "application/pdf")}).status_code == 400
        assert client.post("/documents/upload", files={"file": ("bad.pdf", b"%PDF-1.4 corrupt", "application/pdf")}).status_code == 400
        assert client.post("/documents/upload", files={"file": ("over.txt", b"X" * (5 * 1024 * 1024 + 1), "text/plain")}).status_code == 413
        assert client.post("/documents/upload", files={"file": ("exact.txt", b"X" * (5 * 1024 * 1024), "text/plain")}).status_code == 201
