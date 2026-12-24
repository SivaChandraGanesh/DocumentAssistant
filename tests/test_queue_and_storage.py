"""Focused tests for atomic Redis Streams queue, Chroma HTTP config, SQLite WAL, and OS lock."""

import os
from pathlib import Path
import subprocess
import sys

import pytest
import redis

import db
import queue_store
from tests.fake_queue import FakeRedisStream
import vector_store


def test_queue_atomic_enqueue_dedup_no_ttl_recovery_and_matching_ack() -> None:
    fake = FakeRedisStream()
    msg_id = queue_store.enqueue_document("doc-1", client=fake, stream="s", group="g")
    assert msg_id is not None

    # Dedup marker stores exact stream message ID with no expiry TTL.
    assert fake.kv["s:queued:doc-1"] == msg_id
    assert fake.ttls["s:queued:doc-1"] is None

    # Duplicate enqueue while queued/in-flight returns None (no duplicate entry).
    assert queue_store.enqueue_document("doc-1", client=fake, stream="s", group="g") is None
    assert len(fake.streams["s"]) == 1

    # Read new job without auto-acknowledging.
    job = queue_store.read_job(client=fake, stream="s", group="g", consumer="w1")
    assert job == (msg_id, "doc-1")
    assert queue_store.read_job(client=fake, stream="s", group="g", consumer="w1") is None

    # Recover unacknowledged pending job for the same stable consumer.
    recovered = queue_store.recover_pending_jobs(client=fake, stream="s", group="g", consumer="w1")
    assert recovered == [(msg_id, "doc-1")]

    # Still blocked from duplicate enqueue until matching ack clears dedup marker.
    assert queue_store.enqueue_document("doc-1", client=fake, stream="s", group="g") is None

    # Acknowledging a mismatched stale message ID must NOT clear the active dedup marker or entry.
    assert queue_store.ack_job("999-0", doc_id="doc-1", client=fake, stream="s", group="g") == 0
    assert fake.kv["s:queued:doc-1"] == msg_id
    assert len(fake.streams["s"]) == 1

    # Acknowledge with matching message ID clears pending entry, XDELs stream entry, and clears dedup.
    assert queue_store.ack_job(msg_id, doc_id="doc-1", client=fake, stream="s", group="g") == 1
    assert "s:queued:doc-1" not in fake.kv
    assert fake.streams["s"] == []
    assert queue_store.recover_pending_jobs(client=fake, stream="s", group="g", consumer="w1") == []

    # Subsequent retry can now enqueue a fresh entry with a new message ID.
    retry_id = queue_store.enqueue_document("doc-1", client=fake, stream="s", group="g")
    assert retry_id is not None and retry_id != msg_id
    assert fake.kv["s:queued:doc-1"] == retry_id


def test_queue_error_handling_leaves_no_orphan_dedup_key() -> None:
    fake = FakeRedisStream()

    def _boom_ping() -> bool:
        raise redis.ConnectionError("refused")

    fake.ping = _boom_ping  # type: ignore[method-assign]
    with pytest.raises(queue_store.QueueError, match="Redis"):
        queue_store.ping(client=fake)

    fake2 = FakeRedisStream()

    def _boom_eval(script: str, numkeys: int, *args: str) -> object:
        raise redis.ConnectionError("atomic script failed")

    fake2.eval = _boom_eval  # type: ignore[method-assign]
    with pytest.raises(queue_store.QueueError):
        queue_store.enqueue_document("doc-x", client=fake2, stream="s", group="g")
    assert "s:queued:doc-x" not in fake2.kv


def test_chroma_http_config_validation_and_embedded_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vector_store.reset_cache()
    try:
        monkeypatch.setenv(vector_store.CHROMA_SERVER_URL_ENV_VAR, "http://evil.example.com:8001")
        with pytest.raises(vector_store.VectorStoreError, match="blocked"):
            vector_store.get_client()

        called: dict[str, object] = {}

        def _fake_http(host: str, port: int, ssl: bool) -> object:
            called.update({"host": host, "port": port, "ssl": ssl})
            return object()

        monkeypatch.setenv(vector_store.CHROMA_SERVER_URL_ENV_VAR, "http://127.0.0.1:8001")
        monkeypatch.setattr(vector_store.chromadb, "HttpClient", _fake_http)
        assert vector_store.is_http_mode() is True
        vector_store.get_client()
        assert called == {"host": "127.0.0.1", "port": 8001, "ssl": False}

        mode, target, _ = vector_store._client_key(tmp_path / "emb")
        assert mode == "embedded"
        assert target == str((tmp_path / "emb").resolve())
    finally:
        vector_store.reset_cache()


def test_sqlite_wal_mode_busy_timeout_and_foreign_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    test_db = tmp_path / "wal_test.db"
    monkeypatch.setenv(db.DB_PATH_ENV_VAR, str(test_db))
    db.init_db(db_path=test_db, sync_vectors=False)

    with db._get_connection(test_db) as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        busy = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        fk = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
    assert str(mode).lower() == "wal"
    assert int(busy) == db.SQLITE_BUSY_TIMEOUT_MS
    assert int(fk) == 1


def test_interprocess_storage_lock_mutual_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    test_db = tmp_path / "lock_test.db"
    ready = tmp_path / "child_ready.txt"
    marker = tmp_path / "child_entered.txt"
    monkeypatch.setenv(db.DB_PATH_ENV_VAR, str(test_db))
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env[db.DB_PATH_ENV_VAR] = str(test_db)
    env["PYTHONPATH"] = str(repo_root)

    child_code = (
        "import db\n"
        "from pathlib import Path\n"
        f"Path(r'{ready}').write_text('ready', encoding='utf-8')\n"
        "with db.storage_lock:\n"
        f"    Path(r'{marker}').write_text('acquired', encoding='utf-8')\n"
    )
    with db.storage_lock:
        proc = subprocess.Popen(
            [sys.executable, "-c", child_code],
            cwd=str(repo_root),
            env=env,
        )
        deadline = time.monotonic() + 90
        while not ready.exists():
            assert proc.poll() is None, f"Child exited early ({proc.returncode})"
            assert time.monotonic() < deadline, "Child timed out importing db"
            time.sleep(0.1)

        time.sleep(0.5)
        assert not marker.exists(), "Child entered lock while parent held it!"

    assert proc.wait(timeout=30) == 0
    assert marker.read_text(encoding="utf-8") == "acquired"
