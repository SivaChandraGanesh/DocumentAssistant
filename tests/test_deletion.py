"""Tests for DELETE /documents/{doc_id}, crash/partial-failure recovery, and concurrency.

Uses isolated temporary SQLite databases and ChromaDB directories plus
deterministic fake embeddings and mocked LLM generation.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sqlite3
import threading

from fastapi.testclient import TestClient
import numpy as np
import pytest

import db
import embeddings
import llm
from main import app
import queue_store
import rag
import search
from tests.fake_queue import FakeRedisStream, drain_queue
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


@pytest.fixture()
def isolated_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    test_db = tmp_path / "delete_test.db"
    test_chroma = tmp_path / "delete_chroma"
    fake_redis = FakeRedisStream()
    monkeypatch.setenv(db.DB_PATH_ENV_VAR, str(test_db))
    monkeypatch.setenv(vector_store.CHROMA_DIR_ENV_VAR, str(test_chroma))
    monkeypatch.setattr(embeddings, "embed_texts", _mock_embed_texts)
    monkeypatch.setattr(queue_store, "_get_client", lambda client=None: client or fake_redis)
    monkeypatch.setattr(
        llm,
        "generate_chat",
        lambda messages, temperature=0.0, timeout=None: llm.ChatResult(
            text="Fake summary response.", provider="ollama", model="qwen2.5:1.5b"
        ),
    )
    vector_store.reset_cache()
    try:
        yield test_db, test_chroma
    finally:
        vector_store.reset_cache()


def _drain() -> list[tuple[str, str]]:
    return drain_queue(queue_store._get_client())


def test_delete_document_removes_from_both_stores_and_blocks_search_and_rag(
    isolated_env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    test_db, _ = isolated_env

    with TestClient(app) as client:
        r_upload = client.post(
            "/documents/upload",
            files={
                "file": (
                    "kestrel.txt",
                    b"Kestrel uses CryoGel-42 cooling fluid.",
                    "text/plain",
                )
            },
        )
        assert r_upload.status_code == 202
        assert r_upload.json()["status"] == "pending"
        doc_id = r_upload.json()["doc_id"]
        assert _drain() == [(doc_id, "done")]

        # Exists in both SQLite and ChromaDB using doc_id:chunk_index format.
        assert db.get_document(doc_id) is not None
        assert vector_store.get_indexed_ids() == {f"{doc_id}:0"}

        # DELETE succeeds with 204 and empty body.
        r_del = client.delete(f"/documents/{doc_id}")
        assert r_del.status_code == 204
        assert r_del.content == b""

        # Both SQLite tables and ChromaDB are clean.
        with closing(sqlite3.connect(test_db)) as conn:
            assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
        assert vector_store.get_indexed_count() == 0

        # GET returns 404; search returns empty; RAG abstains without calling LLM.
        assert client.get(f"/documents/{doc_id}").status_code == 404
        assert client.get(f"/documents/{doc_id}/chunks").status_code == 404
        assert (
            client.post("/search", json={"question": "cooling fluid", "k": 3}).json()
            == {"results": []}
        )

        def _no_llm(messages: object, temperature: float = 0.0, timeout: float | None = None) -> llm.ChatResult:
            raise AssertionError("LLM must not be called after all documents are deleted")

        monkeypatch.setattr(llm, "generate_chat", _no_llm)
        r_ask = client.post("/ask", json={"question": "What cooling fluid is used?"})
        assert r_ask.status_code == 200
        assert r_ask.json() == {"answer": rag.NOT_FOUND_ANSWER, "sources": []}

        # Unknown and repeated deletion return 404 with no side effects.
        assert client.delete("/documents/does-not-exist").status_code == 404
        r_repeat = client.delete(f"/documents/{doc_id}")
        assert r_repeat.status_code == 404


def test_delete_multi_document_isolation(
    isolated_env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(app) as client:
        r_first = client.post(
            "/documents",
            json={"title": "First", "text": "Kestrel uses CryoGel-42. " * 60},
        )
        r_second = client.post(
            "/documents",
            json={
                "title": "Second",
                "text": "Terrace B grows Blue Lantern orchids.",
            },
        )
        first_id = r_first.json()["doc_id"]
        second_id = r_second.json()["doc_id"]
        assert dict(_drain()) == {first_id: "done", second_id: "done"}
        assert len(vector_store.get_indexed_ids()) >= 3

        assert client.delete(f"/documents/{first_id}").status_code == 204
        assert vector_store.get_indexed_ids() == {f"{second_id}:0"}
        assert [doc["doc_id"] for doc in client.get("/documents").json()] == [second_id]

        search_res = client.post(
            "/search", json={"question": "Which orchid grows on Terrace B?", "k": 5}
        ).json()["results"]
        assert len(search_res) == 1
        assert search_res[0]["doc_id"] == second_id

        monkeypatch.setattr(
            llm,
            "generate_chat",
            lambda messages, temperature=0.0, timeout=None: llm.ChatResult(
                text="Terrace B grows Blue Lantern orchids. [1]",
                provider="ollama",
                model="qwen2.5:1.5b",
            ),
        )
        ask_res = client.post(
            "/ask", json={"question": "Which orchid grows on Terrace B?"}
        )
        assert ask_res.status_code == 200
        assert [src["doc_id"] for src in ask_res.json()["sources"]] == [second_id]


def test_partial_failure_chroma_delete_failure_and_retry(
    isolated_env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    test_db, _ = isolated_env
    original_delete = vector_store.delete_document_chunks

    with TestClient(app) as client:
        doc_id = client.post(
            "/documents",
            json={"title": "Kestrel", "text": "Kestrel uses CryoGel-42 cooling fluid."},
        ).json()["doc_id"]
        assert _drain() == [(doc_id, "done")]

        def _chroma_fail(doc_id: str, persist_directory: Path | str | None = None) -> None:
            raise vector_store.VectorStoreError("Simulated ChromaDB delete outage")

        monkeypatch.setattr(vector_store, "delete_document_chunks", _chroma_fail)
        r_fail = client.delete(f"/documents/{doc_id}")
        assert r_fail.status_code == 503

        # pending_delete=1 is durable; document hidden from reads; search/ask refuse to leak it.
        assert db.get_pending_deletion_ids() == [doc_id]
        assert client.get(f"/documents/{doc_id}").status_code == 404
        assert client.get("/documents").json() == []
        assert (
            client.post("/search", json={"question": "CryoGel cooling", "k": 3}).status_code
            == 503
        )
        assert (
            client.post("/ask", json={"question": "What cooling fluid is used?"}).status_code
            == 503
        )

        # Restore ChromaDB and retry DELETE -> finishes cleanly with 204.
        monkeypatch.setattr(vector_store, "delete_document_chunks", original_delete)
        assert client.delete(f"/documents/{doc_id}").status_code == 204
        assert db.get_pending_deletion_ids() == []
        assert vector_store.get_indexed_count() == 0
        with closing(sqlite3.connect(test_db)) as conn:
            assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0


def test_partial_chroma_delete_blocks_success_until_retried(
    isolated_env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(app) as client:
        doc_id = client.post(
            "/documents",
            json={"title": "Long", "text": "Kestrel cooling spec. " * 60},
        ).json()["doc_id"]
        assert _drain() == [(doc_id, "done")]
        assert vector_store.get_indexed_count(doc_id=doc_id) == 2

        collection = vector_store.get_collection()
        real_delete = collection.delete

        def _delete_only_first(*args: object, **kwargs: object) -> None:
            real_delete(ids=[f"{doc_id}:0"])

        monkeypatch.setattr(collection, "delete", _delete_only_first)
        r_partial = client.delete(f"/documents/{doc_id}")
        assert r_partial.status_code == 503
        assert db.get_pending_deletion_ids() == [doc_id]
        assert vector_store.get_indexed_count(doc_id=doc_id) == 1

        # Search while partial deletion is unresolved must NOT leak the remaining chunk.
        assert (
            client.post("/search", json={"question": "Kestrel cooling", "k": 5}).status_code
            == 503
        )

        monkeypatch.setattr(collection, "delete", real_delete)
        assert client.delete(f"/documents/{doc_id}").status_code == 204
        assert vector_store.get_indexed_count(doc_id=doc_id) == 0


def test_sqlite_failure_after_chroma_delete_does_not_resurrect_on_sync(
    isolated_env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    real_remove = db._remove_document_from_sqlite

    with TestClient(app) as client:
        doc_id = client.post(
            "/documents",
            json={"title": "Kestrel", "text": "Kestrel uses CryoGel-42."},
        ).json()["doc_id"]
        assert _drain() == [(doc_id, "done")]

        def _sqlite_fail(doc_id: str, db_path: Path | str | None = None) -> None:
            raise db.DeletionError("Simulated SQLite finalization failure")

        monkeypatch.setattr(db, "_remove_document_from_sqlite", _sqlite_fail)
        r_fail = client.delete(f"/documents/{doc_id}")
        assert r_fail.status_code == 503

        # Chroma is already clean, SQLite still holds pending_delete=1.
        assert vector_store.get_indexed_count(doc_id=doc_id) == 0
        assert db.get_pending_deletion_ids() == [doc_id]

        # Recovery must NOT resurrect pending-delete rows into ChromaDB.
        monkeypatch.setattr(db, "_remove_document_from_sqlite", real_remove)
        assert db.sync_vector_index() == 0
        assert vector_store.get_indexed_count(doc_id=doc_id) == 0
        assert db.get_pending_deletion_ids() == []
        assert client.delete(f"/documents/{doc_id}").status_code == 404


def test_pending_deletion_recovers_on_app_restart(
    isolated_env: tuple[Path, Path],
) -> None:
    test_db, _ = isolated_env

    with TestClient(app) as client:
        doc_id = client.post(
            "/documents",
            json={"title": "Crash Doc", "text": "Kestrel uses CryoGel-42."},
        ).json()["doc_id"]
        assert _drain() == [(doc_id, "done")]

    # Simulate crash after recording pending_delete=1 but before ChromaDB cleanup.
    with closing(sqlite3.connect(test_db)) as conn:
        with conn:
            conn.execute(
                "UPDATE documents SET pending_delete = 1 WHERE id = ?",
                (doc_id,),
            )

    vector_store.reset_cache()
    with TestClient(app) as restarted_client:
        assert db.get_pending_deletion_ids() == []
        assert vector_store.get_indexed_count() == 0
        assert restarted_client.get(f"/documents/{doc_id}").status_code == 404
        assert (
            restarted_client.post(
                "/search", json={"question": "Kestrel", "k": 3}
            ).json()
            == {"results": []}
        )


def test_equal_count_drift_is_reconciled_and_never_leaks_stale_doc(
    isolated_env: tuple[Path, Path],
) -> None:
    with TestClient(app) as client:
        d1 = client.post(
            "/documents",
            json={"title": "Keep 1", "text": "Kestrel uses CryoGel-42."},
        ).json()["doc_id"]
        d2 = client.post(
            "/documents",
            json={"title": "Keep 2", "text": "Terrace B grows Blue Lantern orchids."},
        ).json()["doc_id"]
        assert dict(_drain()) == {d1: "done", d2: "done"}

    # Force equal-count drift: remove d1:0 and insert a stale ghost:0 (count stays 2 == 2).
    collection = vector_store.get_collection()
    collection.delete(ids=[f"{d1}:0"])
    collection.upsert(
        ids=["ghost:0"],
        embeddings=_mock_embed_texts(["Kestrel uses CryoGel-42."]),
        documents=["DELETED SECRET Kestrel CryoGel-42"],
        metadatas=[
            {
                "doc_id": "ghost",
                "chunk_index": 0,
                "title": "Ghost",
                "start_char": 0,
                "end_char": 33,
            }
        ],
    )
    assert vector_store.get_indexed_count() == 2

    # Search hits ghost:0 first, detects stale doc_id via SQLite, reconciles, and returns d1!
    results = search.search("Kestrel cooling fluid", k=2)
    assert "ghost" not in {item["doc_id"] for item in results}
    assert results[0]["doc_id"] == d1
    assert vector_store.get_indexed_ids() == {f"{d1}:0", f"{d2}:0"}


def test_concurrent_deletes_and_sync_do_not_resurrect_or_error(
    isolated_env: tuple[Path, Path],
) -> None:
    with TestClient(app) as client:
        doc_id = client.post(
            "/documents",
            json={"title": "Race Doc", "text": "Kestrel uses CryoGel-42."},
        ).json()["doc_id"]
        assert _drain() == [(doc_id, "done")]

        def _do_delete(_: int) -> int:
            return client.delete(f"/documents/{doc_id}").status_code

        with ThreadPoolExecutor(max_workers=4) as executor:
            statuses = list(executor.map(_do_delete, range(4)))

        assert sorted(statuses) == [204, 404, 404, 404]
        assert vector_store.get_indexed_count() == 0
        assert db.get_document(doc_id) is None

        # Concurrent sync + delete on a second document must never resurrect it.
        doc2_id = client.post(
            "/documents",
            json={"title": "Sync Race", "text": "Terrace B grows Blue Lantern orchids."},
        ).json()["doc_id"]
        assert _drain() == [(doc2_id, "done")]

        barrier = threading.Barrier(2)

        def _delete_task() -> int:
            barrier.wait(timeout=5)
            return client.delete(f"/documents/{doc2_id}").status_code

        def _sync_task() -> int:
            barrier.wait(timeout=5)
            return db.sync_vector_index()

        with ThreadPoolExecutor(max_workers=2) as executor:
            f_del = executor.submit(_delete_task)
            f_sync = executor.submit(_sync_task)
            assert f_del.result(timeout=15) == 204
            f_sync.result(timeout=15)

        assert db.get_document(doc2_id) is None
        assert vector_store.get_indexed_ids() == set()


def test_llm_generation_does_not_hold_storage_lock(
    isolated_env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(app) as client:
        doc_id = client.post(
            "/documents",
            json={"title": "Kestrel", "text": "Kestrel uses CryoGel-42 cooling fluid."},
        ).json()["doc_id"]
        assert _drain() == [(doc_id, "done")]

        ask_started = threading.Event()
        release_llm = threading.Event()

        def _slow_fake_llm(messages: object, temperature: float = 0.0, timeout: float | None = None) -> llm.ChatResult:
            ask_started.set()
            assert release_llm.wait(timeout=5)
            return llm.ChatResult(
                text="Kestrel uses CryoGel-42. [1]",
                provider="ollama",
                model="qwen2.5:1.5b",
            )

        monkeypatch.setattr(llm, "generate_chat", _slow_fake_llm)

        with ThreadPoolExecutor(max_workers=2) as executor:
            ask_future = executor.submit(
                lambda: client.post("/ask", json={"question": "What cooling fluid is used?"})
            )
            assert ask_started.wait(timeout=5)

            # DELETE must complete immediately without waiting for slow LLM generation.
            del_future = executor.submit(lambda: client.delete(f"/documents/{doc_id}"))
            assert del_future.result(timeout=5).status_code == 204

            release_llm.set()
            ask_resp = ask_future.result(timeout=5)
            assert ask_resp.status_code == 200

        # Any search/ask started after successful deletion excludes the deleted doc.
        assert (
            client.post("/search", json={"question": "CryoGel cooling", "k": 3}).json()
            == {"results": []}
        )


def test_foreign_key_on_delete_cascade(isolated_env: tuple[Path, Path]) -> None:
    test_db, _ = isolated_env
    db.init_db()
    db.save_document(doc_id="cascade-doc", title="Cascade", text="Hello cascade test.")
    assert len(db.get_document_chunks("cascade-doc")) == 1

    with closing(sqlite3.connect(test_db)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        with conn:
            conn.execute("DELETE FROM documents WHERE id = ?", ("cascade-doc",))
        remaining = conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE doc_id = ?", ("cascade-doc",)
        ).fetchone()[0]
    assert remaining == 0
