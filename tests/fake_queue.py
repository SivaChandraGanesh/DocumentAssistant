"""Minimal in-memory fake Redis Streams client for isolated unit/integration tests.

Executes the exact atomic enqueue and matching-ACK Lua semantics from
``queue_store.py`` without requiring a running Redis daemon.
"""

from pathlib import Path

import redis

import queue_store
import worker


class FakeRedisStream:
    """In-memory Redis Streams double with atomic Lua enqueue and matching ACK."""

    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.ttls: dict[str, int | None] = {}
        self.streams: dict[str, list[tuple[str, dict[str, str]]]] = {}
        self.groups: set[tuple[str, str]] = set()
        self.delivered_ids: dict[tuple[str, str], set[str]] = {}
        self.pending: dict[tuple[str, str], list[tuple[str, dict[str, str], str]]] = {}
        self._seq = 0

    def ping(self) -> bool:
        return True

    def xgroup_create(
        self, stream: str, group: str, id: str = "0", mkstream: bool = False
    ) -> None:
        if (stream, group) in self.groups:
            raise redis.ResponseError("BUSYGROUP Consumer Group name already exists")
        if mkstream:
            self.streams.setdefault(stream, [])
        self.groups.add((stream, group))
        self.delivered_ids[(stream, group)] = set()
        self.pending[(stream, group)] = []

    def xadd(self, stream: str, fields: dict[str, str]) -> str:
        self._seq += 1
        msg_id = f"{self._seq}-0"
        self.streams.setdefault(stream, []).append((msg_id, dict(fields)))
        return msg_id

    def eval(self, script: str, numkeys: int, *keys_and_args: str) -> object:
        """Emulate ``queue_store._ENQUEUE_LUA`` and ``queue_store._ACK_LUA`` atomically."""
        if script == queue_store._ENQUEUE_LUA and numkeys == 2:
            dedup_key, stream_key, doc_id = keys_and_args
            if dedup_key in self.kv:
                return None
            msg_id = self.xadd(stream_key, {"doc_id": doc_id})
            self.kv[dedup_key] = msg_id
            self.ttls[dedup_key] = None  # Explicitly no TTL on live jobs.
            return msg_id

        if script == queue_store._ACK_LUA and numkeys == 2:
            dedup_key, stream_key, group, message_id = keys_and_args
            acked = self.xack(stream_key, group, message_id)
            if acked > 0:
                self.xdel(stream_key, message_id)
            if self.kv.get(dedup_key) == message_id:
                self.kv.pop(dedup_key, None)
                self.ttls.pop(dedup_key, None)
            return acked

        raise AssertionError(f"Unexpected Lua script passed to FakeRedisStream.eval: {numkeys}")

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
        delivered = self.delivered_ids[key]
        entries = [
            item for item in self.streams.get(stream, []) if item[0] not in delivered
        ][:count]
        for mid, fields in entries:
            delivered.add(mid)
            self.pending[key].append((mid, fields, consumer))
        return [(stream, entries)] if entries else []

    def xack(self, stream: str, group: str, message_id: str) -> int:
        key = (stream, group)
        before = len(self.pending[key])
        self.pending[key] = [
            item for item in self.pending[key] if item[0] != message_id
        ]
        return before - len(self.pending[key])

    def xdel(self, stream: str, message_id: str) -> int:
        entries = self.streams.get(stream, [])
        before = len(entries)
        self.streams[stream] = [item for item in entries if item[0] != message_id]
        return before - len(self.streams[stream])


def drain_queue(
    fake_redis: FakeRedisStream,
    *,
    max_attempts: int = 3,
    max_steps: int = 50,
    db_path: Path | str | None = None,
    persist_directory: Path | str | None = None,
    stream: str | None = None,
    group: str | None = None,
    consumer: str | None = None,
) -> list[tuple[str, str]]:
    """Process each pending or newly queued message at most once per call.

    Keeping unacknowledged entries unvisited within the same call lets tests
    assert single-attempt ``retry`` and ACK-failure states deterministically.
    """
    outcomes: list[tuple[str, str]] = []
    attempted_mids: set[str] = set()
    for _ in range(max_steps):
        pending = queue_store.recover_pending_jobs(
            count=50,
            client=fake_redis,
            stream=stream,
            group=group,
            consumer=consumer,
        )
        next_job = next(
            ((mid, did) for mid, did in pending if mid not in attempted_mids),
            None,
        )
        if next_job is None:
            job = queue_store.read_job(
                block_ms=10,
                client=fake_redis,
                stream=stream,
                group=group,
                consumer=consumer,
            )
            if job is None:
                break
            next_job = job
        msg_id, doc_id = next_job
        attempted_mids.add(msg_id)
        outcome = worker.process_document_job(
            doc_id,
            message_id=msg_id,
            max_attempts=max_attempts,
            db_path=db_path,
            persist_directory=persist_directory,
            queue_client=fake_redis,
            stream=stream,
            group=group,
        )
        outcomes.append((doc_id, outcome))
    return outcomes
