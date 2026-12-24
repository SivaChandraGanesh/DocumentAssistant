"""Focused tests for the standalone Redis Streams background worker (worker.py)."""

from contextlib import closing
import io
from pathlib import Path
import sqlite3
import threading

from fastapi.testclient import TestClient
import numpy as np
import pypdf
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
import pytest

import db
import embeddings
import llm
from main import app
import queue_store
from tests.fake_queue import FakeRedisStream, drain_queue
import vector_store
import worker


def _mock_embed(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    out: list[list[float]] = []
    for text in texts:
        vec = np.zeros(embeddings.EMBEDDING_DIMENSION, dtype=np.float64)
        vec[0 if "kestrel" in text.lower() else 1] = 1.0
        out.append((vec / np.linalg.norm(vec)).tolist())
    return out


def _build_pdf(text: str) -> bytes:
    writer = pypdf.PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
    )
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


@pytest.fixture()
def worker_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, FakeRedisStream]:
    test_db = tmp_path / "worker.db"
    test_chroma = tmp_path / "worker_chroma"
    fake_redis = FakeRedisStream()
    monkeypatch.setenv(db.DB_PATH_ENV_VAR, str(test_db))
    monkeypatch.setenv(vector_store.CHROMA_DIR_ENV_VAR, str(test_chroma))
    monkeypatch.setattr(embeddings, "embed_texts", _mock_embed)
    monkeypatch.setattr(queue_store, "_get_client", lambda client=None: client or fake_redis)
    monkeypatch.setattr(
        llm,
        "generate_chat",
        lambda messages, temperature=0.0, timeout=None: llm.ChatResult(
            text="Concise worker summary.", provider="ollama", model="qwen2.5:1.5b"
        ),
    )
    vector_store.reset_cache()
    try:
        yield test_db, test_chroma, fake_redis
    finally:
        vector_store.reset_cache()


def test_upload_returns_pending_immediately_without_processing_or_running_worker(
    worker_env: tuple[Path, Path, FakeRedisStream], monkeypatch: pytest.MonkeyPatch
) -> None:
    test_db, _, fake_redis = worker_env
    monkeypatch.setattr(
        embeddings,
        "embed_texts",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("API must not embed")),
    )
    monkeypatch.setattr(
        llm,
        "generate_chat",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("API must not call LLM")),
    )
    pdf_bytes = _build_pdf("Kestrel turbine operates at 900 RPM.")

    with TestClient(app) as client:
        resp = client.post(
            "/documents/upload",
            files={"file": ("kestrel.pdf", pdf_bytes, "application/pdf")},
        )
        assert resp.status_code == 202
        body = resp.json()
        assert body["status"] == "pending"
        assert body["attempts"] == 0
        assert "character_count" not in body
        assert body["summary"] is None
        doc_id = body["doc_id"]

        # Job queued with only doc_id; staged bytes persisted in SQLite, hidden from API.
        assert fake_redis.streams["document_jobs"][0][1] == {"doc_id": doc_id}
        fetched = client.get(f"/documents/{doc_id}").json()
        assert fetched["status"] == "pending"
        assert fetched["text"] == ""
        assert "raw_bytes" not in fetched
        with closing(sqlite3.connect(test_db)) as conn:
            raw_len = conn.execute(
                "SELECT length(raw_bytes) FROM documents WHERE id = ?", (doc_id,)
            ).fetchone()[0]
        assert raw_len == len(pdf_bytes)

        # Ordinary search does not process pending uploads.
        assert client.post("/search", json={"question": "Kestrel"}).json() == {"results": []}

    # Worker pipeline extracts, persists text BEFORE clearing raw_bytes, indexes, summarizes, ACKs.
    monkeypatch.setattr(embeddings, "embed_texts", _mock_embed)
    monkeypatch.setattr(
        llm,
        "generate_chat",
        lambda messages, temperature=0.0, timeout=None: llm.ChatResult(
            text="Kestrel turbine runs at 900 RPM.", provider="ollama", model="qwen2.5:1.5b"
        ),
    )
    order: list[str] = []
    real_save = db.save_extracted_text_and_chunks

    def _spy_save(d_id: str, text: str, chunks: list[dict[str, object]], db_path: Path | str | None = None) -> bool:
        ok = real_save(d_id, text, chunks, db_path=db_path)
        with closing(sqlite3.connect(test_db)) as conn:
            row = conn.execute(
                "SELECT text, raw_bytes FROM documents WHERE id = ?", (d_id,)
            ).fetchone()
        assert "900 RPM" in row[0]
        assert row[1] is None
        order.append("extracted_then_cleared")
        return ok

    monkeypatch.setattr(db, "save_extracted_text_and_chunks", _spy_save)
    assert drain_queue(fake_redis) == [(doc_id, "done")]
    assert order == ["extracted_then_cleared"]
    assert vector_store.get_indexed_ids() == {f"{doc_id}:0"}
    assert fake_redis.pending[("document_jobs", "document_workers")] == []
    assert "document_jobs:queued:" + doc_id not in fake_redis.kv


def test_redis_enqueue_failure_retained_and_reconciled_by_worker(
    worker_env: tuple[Path, Path, FakeRedisStream], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, fake_redis = worker_env

    def _redis_down(*args: object, **kwargs: object) -> str | None:
        raise queue_store.QueueError("Redis offline")

    original_enqueue = queue_store.enqueue_document
    monkeypatch.setattr(queue_store, "enqueue_document", _redis_down)

    with TestClient(app) as client:
        resp = client.post(
            "/documents",
            json={"title": "Resilient", "text": "Kestrel cooling note."},
        )
        assert resp.status_code == 202
        doc_id = resp.json()["doc_id"]
        assert client.get(f"/documents/{doc_id}").json()["status"] == "pending"

    # Redis returns: worker reconciliation sweep enqueues the stranded pending doc safely.
    monkeypatch.setattr(queue_store, "enqueue_document", original_enqueue)
    assert worker.reconcile_pending_documents(queue_client=fake_redis) == 1
    assert worker.reconcile_pending_documents(queue_client=fake_redis) == 0  # idempotent
    assert drain_queue(fake_redis) == [(doc_id, "done")]
    assert db.get_document(doc_id)["status"] == "done"  # type: ignore[index]


def test_duplicate_delivery_and_ack_failure_after_commit_are_safe(
    worker_env: tuple[Path, Path, FakeRedisStream], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, fake_redis = worker_env
    llm_calls = 0

    def _count_llm(messages: object, temperature: float = 0.0, timeout: float | None = None) -> llm.ChatResult:
        nonlocal llm_calls
        llm_calls += 1
        return llm.ChatResult(text="Once only.", provider="ollama", model="qwen2.5:1.5b")

    monkeypatch.setattr(llm, "generate_chat", _count_llm)

    with TestClient(app) as client:
        doc_id = client.post(
            "/documents",
            json={"title": "Dup Test", "text": "Kestrel single summary."},
        ).json()["doc_id"]

    # Simulate ACK failure immediately after terminal 'done' commit.
    original_ack = queue_store.ack_job

    def _fail_ack(*args: object, **kwargs: object) -> int:
        raise queue_store.QueueError("Redis dropped before ACK")

    monkeypatch.setattr(queue_store, "ack_job", _fail_ack)
    assert drain_queue(fake_redis) == [(doc_id, "done")]
    assert db.get_document(doc_id)["status"] == "done"  # type: ignore[index]
    assert llm_calls == 1
    assert len(fake_redis.pending[("document_jobs", "document_workers")]) == 1

    # Redis returns: redelivery sees already_done, ACKs cleanly, zero extra LLM calls.
    monkeypatch.setattr(queue_store, "ack_job", original_ack)
    assert drain_queue(fake_redis) == [(doc_id, "already_done")]
    assert llm_calls == 1
    assert fake_redis.pending[("document_jobs", "document_workers")] == []

    # Re-delivering a message for a terminally failed doc also ACKs without re-running.
    with TestClient(app) as client:
        empty_id = client.post("/documents", json={"title": "Empty", "text": ""}).json()["doc_id"]
    assert drain_queue(fake_redis) == [(empty_id, "failed")]
    mid_dup = fake_redis.xadd("document_jobs", {"doc_id": empty_id})
    _, delivered_id = queue_store.read_job(client=fake_redis)  # type: ignore[misc]
    assert delivered_id == empty_id
    assert (
        worker.process_document_job(
            empty_id, message_id=mid_dup, queue_client=fake_redis
        )
        == "already_failed"
    )


def test_crash_after_upsert_before_mark_indexed_is_idempotent(
    worker_env: tuple[Path, Path, FakeRedisStream], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, fake_redis = worker_env
    original_mark = db.mark_chunks_indexed

    with TestClient(app) as client:
        doc_id = client.post(
            "/documents",
            json={"title": "Crash Index", "text": "Kestrel cooling fluid."},
        ).json()["doc_id"]

    # Crash after Chroma upsert succeeded, before SQLite chroma_indexed=1 committed.
    def _crash_mark(*args: object, **kwargs: object) -> None:
        raise RuntimeError("Simulated crash before mark_chunks_indexed")

    monkeypatch.setattr(db, "mark_chunks_indexed", _crash_mark)
    assert drain_queue(fake_redis) == [(doc_id, "retry")]
    assert vector_store.get_indexed_ids() == {f"{doc_id}:0"}

    # Retry completes cleanly with zero duplicate vectors.
    monkeypatch.setattr(db, "mark_chunks_indexed", original_mark)
    assert drain_queue(fake_redis) == [(doc_id, "done")]
    assert vector_store.get_indexed_ids() == {f"{doc_id}:0"}
    assert db.count_pending_vector_index() == 0


def test_pending_process_does_not_reset_attempts_mid_retry(
    worker_env: tuple[Path, Path, FakeRedisStream], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, fake_redis = worker_env
    monkeypatch.setattr(
        llm,
        "generate_chat",
        lambda *a, **kw: (_ for _ in ()).throw(llm.LLMUnavailableError("offline")),
    )

    with TestClient(app) as client:
        doc_id = client.post(
            "/documents", json={"title": "Retry", "text": "Kestrel text."}
        ).json()["doc_id"]
        assert drain_queue(fake_redis, max_attempts=3) == [(doc_id, "retry")]
        assert client.get(f"/documents/{doc_id}").json()["attempts"] == 1

        # Calling /process while doc is still 'pending' (mid-retry) must NOT reset attempts.
        r_proc = client.post(f"/documents/{doc_id}/process")
        assert r_proc.status_code == 202
        assert r_proc.json()["attempts"] == 1


def test_delete_during_pending_and_failed_and_worker_lock_and_http_requirement(
    worker_env: tuple[Path, Path, FakeRedisStream], monkeypatch: pytest.MonkeyPatch
) -> None:
    test_db, _, fake_redis = worker_env

    # Deletion while still pending -> worker sees not_found and ACKs cleanly.
    with TestClient(app) as client:
        doc_id = client.post(
            "/documents", json={"title": "Del Pending", "text": "Kestrel text."}
        ).json()["doc_id"]
        assert client.delete(f"/documents/{doc_id}").status_code == 204
    assert drain_queue(fake_redis) == [(doc_id, "deleted")]
    assert vector_store.get_indexed_count() == 0

    # Singleton worker lock prevents a second concurrent worker.
    with worker._WorkerSingletonLock(db_path=test_db):
        with pytest.raises(worker.WorkerAlreadyRunningError):
            worker._WorkerSingletonLock(db_path=test_db).acquire()

    # Worker requires CHROMA_SERVER_URL unless allow_embedded=True or persist_directory given.
    monkeypatch.delenv(vector_store.CHROMA_SERVER_URL_ENV_VAR, raising=False)
    with pytest.raises(vector_store.VectorStoreError, match="CHROMA_SERVER_URL"):
        worker.run_worker(allow_embedded=False, stop_event=threading.Event())

    # Exhausted interrupted processing row becomes 'failed' on worker startup reclaim.
    db.save_document("exh-1", "Exhausted", "Kestrel text.", chunks=[])
    with closing(sqlite3.connect(test_db)) as conn:
        with conn:
            conn.execute(
                "UPDATE documents SET status = 'processing', attempts = 3 WHERE id = 'exh-1'"
            )
    assert db.reclaim_interrupted_processing(max_attempts=3) == {"requeued": 0, "failed": 1}
    assert db.get_document("exh-1")["status"] == "failed"  # type: ignore[index]
