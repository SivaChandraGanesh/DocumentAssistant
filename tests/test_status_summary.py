"""Unit and integration tests for processing lifecycle status and local AI summaries.

Uses isolated temporary SQLite databases, temporary ChromaDB directories,
deterministic fake embeddings, and mocked ``llm.generate`` calls. Live Ollama is
not required for this automated suite.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sqlite3
import threading

from fastapi.testclient import TestClient
import numpy as np
import pypdf
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
import io
import pytest

import db
import embeddings
import llm
from main import app
import summary
import vector_store


def _mock_embed_texts(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    results: list[list[float]] = []
    for text in texts:
        lower = text.lower()
        vec = np.zeros(embeddings.EMBEDDING_DIMENSION, dtype=np.float64)
        if any(word in lower for word in ("kestrel", "cooling", "cryogel")):
            vec[0] = 1.0
        elif any(word in lower for word in ("orchid", "terrace", "lantern")):
            vec[1] = 1.0
        else:
            vec[2 + (sum(ord(ch) for ch in text) % 40)] = 1.0
        vec = vec / np.linalg.norm(vec)
        results.append(vec.tolist())
    return results


def _build_pdf_bytes(text: str) -> bytes:
    writer = pypdf.PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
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
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


@pytest.fixture()
def isolated_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    test_db = tmp_path / "status_summary.db"
    test_chroma = tmp_path / "status_chroma"
    monkeypatch.setenv(db.DB_PATH_ENV_VAR, str(test_db))
    monkeypatch.setenv(vector_store.CHROMA_DIR_ENV_VAR, str(test_chroma))
    monkeypatch.setattr(embeddings, "embed_texts", _mock_embed_texts)
    vector_store.reset_cache()
    try:
        yield test_db, test_chroma
    finally:
        vector_store.reset_cache()


def test_select_summary_input_full_and_partial_long_document() -> None:
    short_text = "Short technical document."
    sample, is_partial = summary.select_summary_input(short_text, max_chars=200)
    assert sample == short_text
    assert is_partial is False

    long_text = (
        "START_MARKER "
        + ("A" * 3500)
        + " MIDDLE_MARKER "
        + ("B" * 3500)
        + " END_MARKER"
    )
    sample_long, is_partial_long = summary.select_summary_input(
        long_text, max_chars=summary.MAX_SUMMARY_INPUT_CHARS
    )
    assert is_partial_long is True
    assert len(sample_long) <= summary.MAX_SUMMARY_INPUT_CHARS
    assert "START_MARKER" in sample_long
    assert "MIDDLE_MARKER" in sample_long
    assert "END_MARKER" in sample_long
    assert "[Excerpt 1" in sample_long
    assert "[Excerpt 2" in sample_long
    assert "[Excerpt 3" in sample_long


def _chat_result(text: str) -> llm.ChatResult:
    return llm.ChatResult(text=text, provider="ollama", model="qwen2.5:1.5b")


def test_summary_messages_fence_untrusted_content_and_bound_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_calls: list[tuple[list[dict[str, str]], float]] = []

    def _capture_llm(
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        timeout: float | None = None,
    ) -> llm.ChatResult:
        captured_calls.append((messages, temperature))
        return _chat_result("word " * 400)

    monkeypatch.setattr(llm, "generate_chat", _capture_llm)
    long_text = "Document body. " * 600
    text_out, is_partial = summary.generate_summary(long_text)
    assert is_partial is True
    assert text_out.startswith(summary.PARTIAL_SUMMARY_PREFIX)
    assert len(text_out) <= summary.MAX_SUMMARY_OUTPUT_CHARS
    assert len(captured_calls) == 1
    messages, temp = captured_calls[0]
    assert temp == summary.SUMMARY_TEMPERATURE == 0.2
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "untrusted data" in messages[0]["content"].lower()
    assert "selected excerpts" in messages[0]["content"].lower()
    assert "<DOCUMENT>" in messages[1]["content"] and "</DOCUMENT>" in messages[1]["content"]


def test_lifecycle_transitions_pending_processing_done_and_sqlite_validation(
    isolated_env: tuple[Path, Path],
) -> None:
    test_db, _ = isolated_env
    db.init_db()

    created = db.save_document(
        doc_id="life-1",
        title="Lifecycle Doc",
        text="Kestrel uses CryoGel-42 cooling fluid.",
    )
    assert created["status"] == "pending"
    assert created["summary"] is None
    assert created["summary_is_partial"] is False
    assert created["processing_error"] is None

    # SQLite CHECK constraint rejects arbitrary status values.
    with pytest.raises(sqlite3.IntegrityError):
        with closing(sqlite3.connect(test_db)) as conn:
            with conn:
                conn.execute(
                    "UPDATE documents SET status = 'bogus' WHERE id = 'life-1'"
                )

    outcome, doc = db.claim_document_for_processing("life-1")
    assert outcome == "claimed"
    assert doc is not None and doc["status"] == "processing"

    # Second claim while already processing is rejected cleanly.
    outcome2, _ = db.claim_document_for_processing("life-1")
    assert outcome2 == "in_progress"

    assert db.complete_document_processing("life-1", "Summary text.", False) is True
    stored = db.get_document("life-1")
    assert stored is not None
    assert stored["status"] == "done"
    assert stored["summary"] == "Summary text."
    assert stored["summary_is_partial"] is False
    assert stored["processing_error"] is None

    # Claiming an already-done document returns already_done without overwriting.
    outcome3, _ = db.claim_document_for_processing("life-1")
    assert outcome3 == "already_done"


def test_upload_json_pdf_done_persistence_and_no_redundant_reprocessing(
    isolated_env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    llm_calls = 0

    def _fake_summary(
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        timeout: float | None = None,
    ) -> llm.ChatResult:
        nonlocal llm_calls
        llm_calls += 1
        return _chat_result("Kestrel-9 uses CryoGel-42 cooling fluid at up to 74 C.")

    monkeypatch.setattr(llm, "generate_chat", _fake_summary)
    pdf_bytes = _build_pdf_bytes("Kestrel-9 uses CryoGel-42 cooling fluid at 74 C.")

    with TestClient(app) as client:
        r_pdf = client.post(
            "/documents/upload",
            files={"file": ("kestrel.pdf", pdf_bytes, "application/pdf")},
        )
        assert r_pdf.status_code == 201
        pdf_body = r_pdf.json()
        pdf_id = pdf_body["doc_id"]
        assert pdf_body["status"] == "done"
        assert pdf_body["summary"] == "Kestrel-9 uses CryoGel-42 cooling fluid at up to 74 C."
        assert pdf_body["summary_is_partial"] is False
        assert pdf_body["processing_error"] is None
        assert llm_calls == 1

        # GET /documents and GET /documents/{id} expose status and summary.
        listed = client.get("/documents").json()
        assert len(listed) == 1
        assert listed[0]["doc_id"] == pdf_id
        assert listed[0]["status"] == "done"
        assert listed[0]["summary"] == pdf_body["summary"]
        assert "text" not in listed[0]

        fetched = client.get(f"/documents/{pdf_id}").json()
        assert fetched["status"] == "done"
        assert fetched["summary"] == pdf_body["summary"]

        # Calling POST /documents/{id}/process on a done doc skips LLM inference.
        r_retry = client.post(f"/documents/{pdf_id}/process")
        assert r_retry.status_code == 200
        assert r_retry.json()["status"] == "done"
        assert llm_calls == 1

        # Summary is never stored as a separate Chroma vector.
        assert vector_store.get_indexed_count() == 1

    # Restart app and verify status and summary persist in SQLite.
    vector_store.reset_cache()
    with TestClient(app) as restarted:
        fetched_after = restarted.get(f"/documents/{pdf_id}").json()
        assert fetched_after["status"] == "done"
        assert fetched_after["summary"] == "Kestrel-9 uses CryoGel-42 cooling fluid at up to 74 C."


def test_ollama_failure_keeps_doc_searchable_and_retry_succeeds_without_duplicates(
    isolated_env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    def _ollama_down(
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        timeout: float | None = None,
    ) -> llm.ChatResult:
        raise llm.LLMUnavailableError("Unable to connect to Ollama. Ensure the local Ollama service is running.")

    monkeypatch.setattr(llm, "generate_chat", _ollama_down)

    with TestClient(app) as client:
        r_up = client.post(
            "/documents/upload",
            files={
                "file": (
                    "kestrel.txt",
                    b"Kestrel uses CryoGel-42 cooling fluid.",
                    "text/plain",
                )
            },
        )
        assert r_up.status_code == 201
        body = r_up.json()
        doc_id = body["doc_id"]
        assert body["status"] == "failed"
        assert body["summary"] is None
        assert "Unable to connect to Ollama" in body["processing_error"]
        assert vector_store.get_indexed_ids() == {f"{doc_id}:0"}

        # Search still works even though summary generation failed.
        r_search = client.post("/search", json={"question": "cooling fluid", "k": 3})
        assert r_search.status_code == 200
        assert r_search.json()["results"][0]["doc_id"] == doc_id

        # Empty/invalid LLM output on retry returns 502 and remains failed.
        monkeypatch.setattr(
            llm,
            "generate_chat",
            lambda messages, temperature=0.0, timeout=None: _chat_result("   "),
        )
        r_bad = client.post(f"/documents/{doc_id}/process")
        assert r_bad.status_code == 502
        assert client.get(f"/documents/{doc_id}").json()["status"] == "failed"
        assert client.get(f"/documents/{doc_id}").json()["summary"] is None

        # Restore Ollama: retry finishes cleanly with status=done and zero duplicate vectors.
        embed_calls = 0

        def _count_embed(texts: list[str], batch_size: int = 32) -> list[list[float]]:
            nonlocal embed_calls
            embed_calls += 1
            return _mock_embed_texts(texts, batch_size=batch_size)

        monkeypatch.setattr(embeddings, "embed_texts", _count_embed)
        monkeypatch.setattr(
            llm,
            "generate_chat",
            lambda messages, temperature=0.0, timeout=None: _chat_result(
                "The note states Kestrel uses CryoGel-42 cooling fluid."
            ),
        )
        r_ok = client.post(f"/documents/{doc_id}/process")
        assert r_ok.status_code == 200
        assert r_ok.json()["status"] == "done"
        assert r_ok.json()["summary"] == "The note states Kestrel uses CryoGel-42 cooling fluid."
        assert r_ok.json()["processing_error"] is None
        assert vector_store.get_indexed_ids() == {f"{doc_id}:0"}
        assert embed_calls == 0

        # Unknown doc_id returns 404.
        assert client.post("/documents/no-such-id/process").status_code == 404


def test_empty_document_has_no_fabricated_summary_and_returns_400_on_retry(
    isolated_env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    def _no_llm(
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        timeout: float | None = None,
    ) -> llm.ChatResult:
        raise AssertionError("LLM must not be called for empty documents")

    monkeypatch.setattr(llm, "generate_chat", _no_llm)

    with TestClient(app) as client:
        r_empty = client.post("/documents", json={"title": "Empty", "text": ""})
        assert r_empty.status_code == 201
        body = r_empty.json()
        assert body["status"] == "failed"
        assert body["summary"] is None
        assert "no text" in body["processing_error"].lower()

        r_retry = client.post(f"/documents/{body['doc_id']}/process")
        assert r_retry.status_code == 400


def test_interrupted_processing_recovers_to_failed_on_restart(
    isolated_env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    test_db, _ = isolated_env
    monkeypatch.setattr(
        llm,
        "generate_chat",
        lambda messages, temperature=0.0, timeout=None: _chat_result("Recovered summary."),
    )

    with TestClient(app) as client:
        doc_id = client.post(
            "/documents",
            json={"title": "Interrupted", "text": "Kestrel cooling details."},
        ).json()["doc_id"]

    # Simulate crash while status='processing'.
    with closing(sqlite3.connect(test_db)) as conn:
        with conn:
            conn.execute(
                "UPDATE documents SET status = 'processing', summary = NULL WHERE id = ?",
                (doc_id,),
            )

    vector_store.reset_cache()
    with TestClient(app) as restarted:
        fetched = restarted.get(f"/documents/{doc_id}").json()
        assert fetched["status"] == "failed"
        assert "interrupted" in fetched["processing_error"].lower()

        retried = restarted.post(f"/documents/{doc_id}/process")
        assert retried.status_code == 200
        assert retried.json()["status"] == "done"
        assert retried.json()["summary"] == "Recovered summary."


def test_concurrent_processing_rejected_and_delete_during_summary_never_resurrects(
    isolated_env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    test_db, _ = isolated_env

    # First upload fails summary so it stays in 'failed' and ready to retry.
    def _offline(
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        timeout: float | None = None,
    ) -> llm.ChatResult:
        raise llm.LLMUnavailableError("Ollama offline")

    monkeypatch.setattr(llm, "generate_chat", _offline)
    with TestClient(app) as client:
        doc_id = client.post(
            "/documents",
            json={"title": "Race", "text": "Kestrel uses CryoGel-42."},
        ).json()["doc_id"]
        assert client.get(f"/documents/{doc_id}").json()["status"] == "failed"

        started = threading.Event()
        release = threading.Event()

        def _slow_summary(
            messages: list[dict[str, str]],
            temperature: float = 0.0,
            timeout: float | None = None,
        ) -> llm.ChatResult:
            started.set()
            assert release.wait(timeout=5)
            return _chat_result("Finished late summary.")

        monkeypatch.setattr(llm, "generate_chat", _slow_summary)

        with ThreadPoolExecutor(max_workers=2) as executor:
            f_proc = executor.submit(
                lambda: client.post(f"/documents/{doc_id}/process")
            )
            assert started.wait(timeout=5)

            # Concurrent retry while status='processing' must return HTTP 409.
            r_conflict = client.post(f"/documents/{doc_id}/process")
            assert r_conflict.status_code == 409

            # Deleting the document while summarization runs succeeds immediately (204).
            r_del = client.delete(f"/documents/{doc_id}")
            assert r_del.status_code == 204

            # Release late summary: must NOT recreate document or save orphaned summary.
            release.set()
            r_proc = f_proc.result(timeout=5)
            assert r_proc.status_code == 404

        assert db.get_document(doc_id) is None
        with closing(sqlite3.connect(test_db)) as conn:
            assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
        assert vector_store.get_indexed_count() == 0


def test_pending_delete_document_cannot_be_processed(
    isolated_env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    test_db, _ = isolated_env
    monkeypatch.setattr(
        llm,
        "generate_chat",
        lambda messages, temperature=0.0, timeout=None: _chat_result("Initial summary."),
    )

    with TestClient(app) as client:
        doc_id = client.post(
            "/documents",
            json={"title": "Pending Del", "text": "Kestrel uses CryoGel-42."},
        ).json()["doc_id"]

        with closing(sqlite3.connect(test_db)) as conn:
            with conn:
                conn.execute(
                    "UPDATE documents SET pending_delete = 1, status = 'failed' WHERE id = ?",
                    (doc_id,),
                )

        r_proc = client.post(f"/documents/{doc_id}/process")
        assert r_proc.status_code == 409


def test_deletion_removes_summary_and_processing_status(
    isolated_env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    test_db, _ = isolated_env
    monkeypatch.setattr(
        llm,
        "generate_chat",
        lambda messages, temperature=0.0, timeout=None: _chat_result("Concise summary."),
    )

    with TestClient(app) as client:
        doc_id = client.post(
            "/documents",
            json={"title": "Delete Me", "text": "Terrace B grows Blue Lantern orchids."},
        ).json()["doc_id"]
        assert client.get(f"/documents/{doc_id}").json()["summary"] == "Concise summary."
        assert client.delete(f"/documents/{doc_id}").status_code == 204
        assert client.get(f"/documents/{doc_id}").status_code == 404
        assert client.get(f"/documents/{doc_id}/summary").status_code == 404
        assert client.get("/documents").json() == []

    with closing(sqlite3.connect(test_db)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0


def test_get_summary_endpoint_all_states_and_never_calls_llm(
    isolated_env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    test_db, _ = isolated_env
    llm_calls = 0

    def _counting_llm(
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        timeout: float | None = None,
    ) -> llm.ChatResult:
        nonlocal llm_calls
        llm_calls += 1
        return _chat_result("Stored summary.")

    monkeypatch.setattr(llm, "generate_chat", _counting_llm)

    with TestClient(app) as client:
        doc_id = client.post(
            "/documents",
            json={"title": "Summary States", "text": "Kestrel uses CryoGel-42."},
        ).json()["doc_id"]
        assert llm_calls == 1

        # done state
        r_done = client.get(f"/documents/{doc_id}/summary")
        assert r_done.status_code == 200
        assert r_done.json()["status"] == "done"
        assert r_done.json()["summary"] == "Stored summary."
        assert r_done.json()["summary_is_partial"] is False
        assert r_done.json()["processing_error"] is None
        assert "text" not in r_done.json()

        # pending, processing, and failed states
        for state, expected_err in (
            ("pending", None),
            ("processing", None),
            ("failed", "Summary failed."),
        ):
            with closing(sqlite3.connect(test_db)) as conn:
                with conn:
                    conn.execute(
                        "UPDATE documents SET status = ?, summary = NULL, processing_error = ? WHERE id = ?",
                        (state, expected_err, doc_id),
                    )
            r_state = client.get(f"/documents/{doc_id}/summary")
            assert r_state.status_code == 200
            body = r_state.json()
            assert body["doc_id"] == doc_id
            assert body["status"] == state
            assert body["summary"] is None
            assert body["processing_error"] == expected_err

        # Unknown and deleted documents return 404.
        assert client.get("/documents/unknown-doc/summary").status_code == 404
        assert client.delete(f"/documents/{doc_id}").status_code == 204
        assert client.get(f"/documents/{doc_id}/summary").status_code == 404

        # GET /documents/{doc_id}/summary never invoked the LLM.
        assert llm_calls == 1
