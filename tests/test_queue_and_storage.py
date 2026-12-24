"""Focused tests for Redis Streams queue, Chroma HTTP config, SQLite WAL, and OS lock."""

from contextlib import closing
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest
import redis

import db
import queue_store
import vector_store


class _FakeRedisStream:
    """In-memory minimal fake Redis supporting Streams, consumer groups, and dedup keys."""

    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.streams: dict[str, list[tuple[str, dict[str, str]]]] = {}
        self.groups: set[tuple[str, str]] = set()
        self.last_delivered: dict[tuple[str, str], int] = {}
        self.pending: dict[tuple[str, str], list[tuple[str, dict[str, str], str]]] = {}
        self._seq = 0

    def ping(self) -> bool:
        return True

    def xgroup_create(self, stream: str, group: str, id: str = "0", mkstream: bool = False) -> None:
        if (stream, group) in self.groups:
            raise redis.ResponseError("BUSYGROUP Consumer Group name already exists")
        if mkstream:
            self.streams.setdefault(stream, [])
        self.groups.add((stream, group))
        self.last_delivered[(stream, group)] = 0
        self.pending[(stream, group)] = []

    def set(self, key: str, value: str, nx: bool = False, ex: int | None = None) -> bool:
        if nx and key in self.kv:
            return False
        self.kv[key] = value
        return True

    def delete(self, key: str) -> int:
        return 1 if self.kv.pop(key, None) is not None else 0

    def xadd(self, stream: str, fields: dict[str, str]) -> str:
        self._seq += 1
        msg_id = f"{self._seq}-0"
        self.streams.setdefault(stream, []).append((msg_id, dict(fields)))
        return msg_id

    def xreadgroup(
        self,
        group: str,
        consumer: str,
        streams: dict[str, str],
        count: int = 1,
        block: int | None = None,
    ) -> list[tuple[str, list[tuple[str, dict[str, str]]]]]:
        stream, cursor = next(iter(streams.items()))
        key = (stream, group)
        if cursor == "0":
            items = [
                (mid, fields)
                for mid, fields, owner in self.pending[key]
                if owner == consumer
            ][:count]
            return [(stream, items)] if items else []
        idx = self.last_delivered[key]
        entries = self.streams.get(stream, [])[idx : idx + count]
        self.last_delivered[key] = idx + len(entries)
        for mid, fields in entries:
            self.pending[key].append((mid, fields, consumer))
        return [(stream, entries)] if entries else []

    def xack(self, stream: str, group: str, message_id: str) -> int:
        key = (stream, group)
        before = len(self.pending[key])
        self.pending[key] = [item for item in self.pending[key] if item[0] != message_id]
        return before - len(self.pending[key])


def test_queue_enqueue_dedup_read_pending_recovery_and_ack() -> None:
    fake = _FakeRedisStream()
    msg_id = queue_store.enqueue_document("doc-1", client=fake, stream="s", group="g")
    assert msg_id is not None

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

    # Still blocked from duplicate enqueue until ack clears dedup marker.
    assert queue_store.enqueue_document("doc-1", client=fake, stream="s", group="g") is None

    # Acknowledge clears pending entry and dedup marker, allowing future retry enqueue.
    assert queue_store.ack_job(msg_id, doc_id="doc-1", client=fake, stream="s", group="g") == 1
    assert queue_store.recover_pending_jobs(client=fake, stream="s", group="g", consumer="w1") == []
    retry_id = queue_store.enqueue_document("doc-1", client=fake, stream="s", group="g")
    assert retry_id is not None and retry_id != msg_id


def test_queue_error_handling_and_dedup_rollback_on_xadd_failure() -> None:
    fake = _FakeRedisStream()

    def _boom_ping() -> bool:
        raise redis.ConnectionError("refused")

    fake.ping = _boom_ping  # type: ignore[method-assign]
    with pytest.raises(queue_store.QueueError, match="Redis"):
        queue_store.ping(client=fake)

    fake2 = _FakeRedisStream()

    def _boom_xadd(stream: str, fields: dict[str, str]) -> str:
        raise redis.ConnectionError("stream write failed")

    fake2.xadd = _boom_xadd  # type: ignore[method-assign]
    with pytest.raises(queue_store.QueueError):
        queue_store.enqueue_document("doc-x", client=fake2, stream="s", group="g")
    # Dedup key must be rolled back on XADD failure so retries can enqueue.
    assert "s:queued:doc-x" not in fake2.kv


def test_chroma_http_config_validation_and_embedded_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vector_store.reset_cache()
    try:
        # External host blocked.
        monkeypatch.setenv(vector_store.CHROMA_SERVER_URL_ENV_VAR, "http://evil.example.com:8001")
        with pytest.raises(vector_store.VectorStoreError, match="blocked"):
            vector_store.get_client()

        # Valid local HTTP URL constructs HttpClient (mocked so no server needed).
        called: dict[str, object] = {}

        def _fake_http(host: str, port: int, ssl: bool) -> object:
            called.update({"host": host, "port": port, "ssl": ssl})
            return object()

        monkeypatch.setenv(vector_store.CHROMA_SERVER_URL_ENV_VAR, "http://127.0.0.1:8001")
        monkeypatch.setattr(vector_store.chromadb, "HttpClient", _fake_http)
        vector_store.get_client()
        assert called == {"host": "127.0.0.1", "port": 8001, "ssl": False}

        # Explicit persist_directory still selects isolated embedded mode.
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

    # Child signals ready.txt AFTER importing db so we prove it blocks specifically on the lock.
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

        # Child has finished importing db and is now actively trying to acquire db.storage_lock.
        time.sleep(0.5)
        assert not marker.exists(), "Child entered lock while parent held it!"

    assert proc.wait(timeout=30) == 0
    assert marker.read_text(encoding="utf-8") == "acquired"
