"""Minimal Redis Streams job queue for DocumentAssistant.

Uses a single-worker consumer group with a stable consumer identity so pending
(unacknowledged) messages belonging to that worker are recovered cleanly after a
restart without trimming or discarding unacknowledged jobs.

Atomicity and dedup semantics:
- ``enqueue_document`` executes a single Lua script that checks the dedup key,
  appends ``doc_id`` to the stream (without trimming), and records the exact
  stream ``message_id`` in the dedup key with no TTL so live jobs never expire.
- ``ack_job`` executes a single Lua script that calls ``XACK``, deletes only
  that exact acknowledged stream entry with ``XDEL`` (appropriate for this
  single-consumer-group design; never uses ``MAXLEN`` trimming or touches
  unacknowledged messages), and removes the dedup marker only when its stored
  value matches the acknowledged ``message_id``.
- Duplicate delivery is handled safely at the worker/SQLite layer rather than
  claiming exactly-once execution.
- If SQLite commits ``status = 'pending'`` and enqueueing fails while Redis is
  unavailable, the worker's periodic pending-document reconciliation re-enqueues
  active ``pending`` records safely via the dedup marker.
"""

import os
from typing import Any

import redis

DEFAULT_REDIS_URL = "redis://127.0.0.1:6379/0"
DEFAULT_STREAM_NAME = "document_jobs"
DEFAULT_CONSUMER_GROUP = "document_workers"
DEFAULT_CONSUMER_NAME = "worker-1"

_ENQUEUE_LUA = """
local existing = redis.call('GET', KEYS[1])
if existing then
    return false
end
local msg_id = redis.call('XADD', KEYS[2], '*', 'doc_id', ARGV[1])
redis.call('SET', KEYS[1], msg_id)
return msg_id
"""

_ACK_LUA = """
local acked = redis.call('XACK', KEYS[2], ARGV[1], ARGV[2])
if acked > 0 then
    redis.call('XDEL', KEYS[2], ARGV[2])
end
local existing = redis.call('GET', KEYS[1])
if existing and existing == ARGV[2] then
    redis.call('DEL', KEYS[1])
end
return acked
"""


class QueueError(Exception):
    """Raised when Redis queue operations fail or Redis is unreachable."""


def _get_client(client: Any | None = None) -> Any:
    if client is not None:
        return client
    url = os.environ.get("REDIS_URL", DEFAULT_REDIS_URL)
    return redis.Redis.from_url(
        url,
        decode_responses=True,
        socket_connect_timeout=5,
        socket_timeout=5,
    )


def _stream_name(stream: str | None = None) -> str:
    return stream or os.environ.get("REDIS_STREAM_NAME", DEFAULT_STREAM_NAME)


def _group_name(group: str | None = None) -> str:
    return group or os.environ.get("REDIS_CONSUMER_GROUP", DEFAULT_CONSUMER_GROUP)


def _consumer_name(consumer: str | None = None) -> str:
    return consumer or os.environ.get("REDIS_CONSUMER_NAME", DEFAULT_CONSUMER_NAME)


def _dedup_key(stream: str, doc_id: str) -> str:
    return f"{stream}:queued:{doc_id}"


def ensure_group(
    *,
    client: Any | None = None,
    stream: str | None = None,
    group: str | None = None,
) -> None:
    """Create the consumer group and stream if missing (idempotent)."""
    r = _get_client(client)
    s = _stream_name(stream)
    g = _group_name(group)
    try:
        r.xgroup_create(s, g, id="0", mkstream=True)
    except redis.ResponseError as exc:
        if "BUSYGROUP" not in str(exc):
            raise QueueError("Failed to initialize Redis consumer group.") from exc
    except redis.RedisError as exc:
        raise QueueError("Unable to connect to Redis queue.") from exc


def ping(*, client: Any | None = None) -> bool:
    """Return True if Redis responds to PING; raise QueueError otherwise."""
    r = _get_client(client)
    try:
        return bool(r.ping())
    except redis.RedisError as exc:
        raise QueueError("Unable to connect to Redis queue.") from exc


def enqueue_document(
    doc_id: str,
    *,
    client: Any | None = None,
    stream: str | None = None,
    group: str | None = None,
) -> str | None:
    """Atomically enqueue ``doc_id`` once while not already queued/in-flight.

    Associates the per-document dedup key directly with the created Redis stream
    message ID without a TTL so live jobs cannot strand or unexpectedly duplicate.
    Returns the stream message ID, or ``None`` if a job for ``doc_id`` is already
    recorded as queued/in-flight. Never trims unacknowledged entries.
    """
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise ValueError("doc_id must not be empty or whitespace.")

    r = _get_client(client)
    s = _stream_name(stream)
    g = _group_name(group)
    ensure_group(client=r, stream=s, group=g)

    dedup = _dedup_key(s, doc_id)
    try:
        msg_id = r.eval(_ENQUEUE_LUA, 2, dedup, s, doc_id)
    except redis.RedisError as exc:
        raise QueueError("Unable to enqueue document job in Redis.") from exc

    if not msg_id:
        return None
    return str(msg_id)


def _parse_stream_entries(response: Any) -> list[tuple[str, str]]:
    """Extract ``(message_id, doc_id)`` tuples from ``XREADGROUP`` output."""
    if not response:
        return []
    jobs: list[tuple[str, str]] = []
    for _stream_name_item, entries in response:
        for message_id, fields in entries:
            doc_id = fields.get("doc_id") if isinstance(fields, dict) else None
            if doc_id:
                jobs.append((str(message_id), str(doc_id)))
    return jobs


def read_job(
    block_ms: int = 1000,
    *,
    client: Any | None = None,
    stream: str | None = None,
    group: str | None = None,
    consumer: str | None = None,
) -> tuple[str, str] | None:
    """Read one new job without acknowledging it; return ``(message_id, doc_id)``."""
    r = _get_client(client)
    s = _stream_name(stream)
    g = _group_name(group)
    c = _consumer_name(consumer)
    ensure_group(client=r, stream=s, group=g)

    try:
        response = r.xreadgroup(g, c, {s: ">"}, count=1, block=block_ms)
    except redis.RedisError as exc:
        raise QueueError("Failed to read job from Redis queue.") from exc

    jobs = _parse_stream_entries(response)
    return jobs[0] if jobs else None


def recover_pending_jobs(
    count: int = 10,
    *,
    client: Any | None = None,
    stream: str | None = None,
    group: str | None = None,
    consumer: str | None = None,
) -> list[tuple[str, str]]:
    """Return unacknowledged pending jobs assigned to this stable consumer."""
    if count <= 0:
        raise ValueError("count must be greater than 0.")

    r = _get_client(client)
    s = _stream_name(stream)
    g = _group_name(group)
    c = _consumer_name(consumer)
    ensure_group(client=r, stream=s, group=g)

    try:
        response = r.xreadgroup(g, c, {s: "0"}, count=count)
    except redis.RedisError as exc:
        raise QueueError("Failed to recover pending jobs from Redis queue.") from exc

    return _parse_stream_entries(response)


def ack_job(
    message_id: str,
    doc_id: str | None = None,
    *,
    client: Any | None = None,
    stream: str | None = None,
    group: str | None = None,
) -> int:
    """Acknowledge a terminal job, remove that exact stream entry, and clear matching dedup."""
    if not isinstance(message_id, str) or not message_id.strip():
        raise ValueError("message_id must not be empty or whitespace.")

    r = _get_client(client)
    s = _stream_name(stream)
    g = _group_name(group)
    try:
        if doc_id:
            dedup = _dedup_key(s, doc_id)
            return int(r.eval(_ACK_LUA, 2, dedup, s, g, message_id))
        acked = int(r.xack(s, g, message_id))
        if acked > 0:
            r.xdel(s, message_id)
        return acked
    except redis.RedisError as exc:
        raise QueueError("Failed to acknowledge job in Redis queue.") from exc
