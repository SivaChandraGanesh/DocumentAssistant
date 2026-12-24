"""Unit and persistence tests for ChromaDB vector_store.py."""

import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import chromadb
import numpy as np
import pytest

import embeddings
import vector_store


def _unit_vec(index_weights: dict[int, float]) -> list[float]:
    vec = np.zeros(embeddings.EMBEDDING_DIMENSION, dtype=np.float64)
    for idx, weight in index_weights.items():
        vec[idx] = weight
    norm = np.linalg.norm(vec)
    return (vec / norm).tolist()


@pytest.fixture()
def chroma_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "chroma_store"
    monkeypatch.setenv(vector_store.CHROMA_DIR_ENV_VAR, str(path))
    vector_store.reset_cache()
    try:
        yield path
    finally:
        vector_store.reset_cache()


def test_collection_creation_cosine_metadata_and_empty_query(chroma_dir: Path) -> None:
    collection = vector_store.get_collection()
    assert collection.name == "chunks"
    assert collection.metadata is not None
    assert collection.metadata["hnsw:space"] == "cosine"
    assert collection.metadata["embedding_model"] == embeddings.MODEL_NAME
    assert int(collection.metadata["embedding_dimension"]) == embeddings.EMBEDDING_DIMENSION
    assert vector_store.get_indexed_count() == 0

    assert vector_store.query_chunks(_unit_vec({0: 1.0}), k=3) == []


def test_explicit_upsert_chunk_ids_metadata_idempotency_and_reopen_persistence(
    chroma_dir: Path,
) -> None:
    vec_ml = _unit_vec({0: 1.0})
    vec_space = _unit_vec({1: 1.0})

    records = [
        {
            "doc_id": "doc-ml",
            "chunk_index": 0,
            "title": "ml.txt",
            "text": "Machine learning learns patterns.",
            "start_char": 0,
            "end_char": 33,
            "embedding": vec_ml,
        },
        {
            "doc_id": "doc-space",
            "chunk_index": 0,
            "title": "space.txt",
            "text": "Saturn has bright icy rings.",
            "start_char": 0,
            "end_char": 28,
            "embedding": vec_space,
        },
    ]

    assert vector_store.upsert_chunks(records, batch_size=1) == 2
    # Idempotent re-upsert must not duplicate chunk entries.
    assert vector_store.upsert_chunks(records, batch_size=2) == 2
    assert vector_store.get_indexed_count() == 2
    assert vector_store.get_indexed_ids() == {"doc-ml:0", "doc-space:0"}

    # Reopen PersistentClient from disk after clearing in-memory cache.
    vector_store.reset_cache()
    assert vector_store.get_indexed_count() == 2

    results = vector_store.query_chunks(vec_ml, k=5)
    assert len(results) == 2
    assert results[0]["doc_id"] == "doc-ml"
    assert results[0]["title"] == "ml.txt"
    assert results[0]["chunk_index"] == 0
    assert results[0]["start_char"] == 0
    assert results[0]["end_char"] == 33
    assert results[0]["score"] == pytest.approx(1.0)
    assert results[1]["doc_id"] == "doc-space"
    assert results[1]["score"] == pytest.approx(0.0)


def test_document_specific_filtering_and_empty_filter_results(
    chroma_dir: Path,
) -> None:
    vec_a = _unit_vec({0: 1.0})
    vec_b = _unit_vec({0: 0.9, 1: 0.43588989})

    vector_store.upsert_chunks(
        [
            {
                "doc_id": "doc-1",
                "chunk_index": 0,
                "title": "One",
                "text": "First doc text.",
                "start_char": 0,
                "end_char": 15,
                "embedding": vec_a,
            },
            {
                "doc_id": "doc-2",
                "chunk_index": 0,
                "title": "Two",
                "text": "Second doc text.",
                "start_char": 0,
                "end_char": 16,
                "embedding": vec_b,
            },
        ]
    )

    filtered = vector_store.query_chunks(vec_a, k=3, doc_id="doc-2")
    assert len(filtered) == 1
    assert filtered[0]["doc_id"] == "doc-2"

    assert vector_store.query_chunks(vec_a, k=3, doc_id="nonexistent-doc") == []


def test_incompatible_dimensions_and_non_finite_vectors_rejected(
    chroma_dir: Path,
) -> None:
    with pytest.raises(ValueError, match="dimension"):
        vector_store.upsert_chunks(
            [
                {
                    "doc_id": "bad",
                    "chunk_index": 0,
                    "title": "Bad",
                    "text": "Bad dim",
                    "start_char": 0,
                    "end_char": 7,
                    "embedding": [1.0, 2.0, 3.0],
                }
            ]
        )

    bad_nan = [0.0] * embeddings.EMBEDDING_DIMENSION
    bad_nan[0] = math.nan
    with pytest.raises(ValueError, match="non-finite"):
        vector_store.query_chunks(bad_nan, k=3)


def test_directory_recovery_recreates_missing_store(chroma_dir: Path) -> None:
    # Populate ChromaDB in an isolated subprocess so the OS guarantees all
    # Rust/SQLite handles on chroma.sqlite3 are closed before directory deletion.
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env[vector_store.CHROMA_DIR_ENV_VAR] = str(chroma_dir)
    env["PYTHONPATH"] = str(repo_root)
    populate_code = (
        "import vector_store; "
        "vec = [1.0] + [0.0] * 383; "
        "vector_store.upsert_chunks([{"
        "'doc_id': 'd1', 'chunk_index': 0, 'title': 'T1', "
        "'text': 'Some text', 'start_char': 0, 'end_char': 9, 'embedding': vec"
        "}]); "
        "assert vector_store.get_indexed_count() == 1; "
        "vector_store.reset_cache()"
    )
    completed = subprocess.run(
        [sys.executable, "-c", populate_code],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert completed.returncode == 0
    assert (chroma_dir / "chroma.sqlite3").exists()

    # Delete the ChromaDB directory cleanly now that the owning process exited.
    shutil.rmtree(chroma_dir)
    assert not chroma_dir.exists()

    # Re-accessing creates a fresh empty collection cleanly.
    assert vector_store.get_indexed_count() == 0


def test_delete_document_chunks_and_partial_delete_detection(
    chroma_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vec = _unit_vec({0: 1.0})
    vector_store.upsert_chunks(
        [
            {
                "doc_id": "doc-1",
                "chunk_index": 0,
                "title": "One",
                "text": "Chunk 0",
                "start_char": 0,
                "end_char": 7,
                "embedding": vec,
            },
            {
                "doc_id": "doc-1",
                "chunk_index": 1,
                "title": "One",
                "text": "Chunk 1",
                "start_char": 7,
                "end_char": 14,
                "embedding": vec,
            },
            {
                "doc_id": "doc-2",
                "chunk_index": 0,
                "title": "Two",
                "text": "Keep me",
                "start_char": 0,
                "end_char": 7,
                "embedding": vec,
            },
        ]
    )
    assert vector_store.get_indexed_ids() == {"doc-1:0", "doc-1:1", "doc-2:0"}

    # Simulate partial delete where one chunk remains in ChromaDB.
    collection = vector_store.get_collection()
    original_delete = collection.delete

    def _partial_delete(*args: object, **kwargs: object) -> None:
        original_delete(ids=["doc-1:0"])

    monkeypatch.setattr(collection, "delete", _partial_delete)
    with pytest.raises(vector_store.VectorStoreError, match="Incomplete ChromaDB deletion"):
        vector_store.delete_document_chunks("doc-1")
    assert vector_store.get_indexed_ids() == {"doc-1:1", "doc-2:0"}

    # Restoring delete finishes doc-1 removal without touching doc-2.
    monkeypatch.setattr(collection, "delete", original_delete)
    vector_store.delete_document_chunks("doc-1")
    assert vector_store.get_indexed_ids() == {"doc-2:0"}


def test_legacy_underscore_chunk_ids_are_rejected(chroma_dir: Path) -> None:
    client = chromadb.PersistentClient(path=str(chroma_dir))
    legacy_collection = client.get_or_create_collection(
        name=vector_store.COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": embeddings.MODEL_NAME,
            "embedding_dimension": embeddings.EMBEDDING_DIMENSION,
        },
        embedding_function=None,
    )
    legacy_collection.upsert(
        ids=["legacy_0"],
        embeddings=[_unit_vec({0: 1.0})],
        documents=["old format chunk"],
        metadatas=[
            {
                "doc_id": "legacy",
                "chunk_index": 0,
                "title": "Legacy",
                "start_char": 0,
                "end_char": 16,
            }
        ],
    )
    vector_store.reset_cache()

    with pytest.raises(vector_store.VectorStoreError, match="legacy"):
        vector_store.get_collection()


@pytest.mark.parametrize(
    "bad_id",
    [
        "legacy_0",
        "doc:abc",
        "doc:-1",
        ":0",
        "doc:",
        "doc: 0",
        "doc:\u00b2",
    ],
)
def test_parse_chunk_id_rejects_malformed_ids(bad_id: str) -> None:
    with pytest.raises(vector_store.VectorStoreError):
        vector_store.parse_chunk_id(bad_id)


def test_parse_chunk_id_accepts_valid_ids() -> None:
    assert vector_store.parse_chunk_id("doc:0") == ("doc", 0)
    assert vector_store.parse_chunk_id("my_doc:12") == ("my_doc", 12)
