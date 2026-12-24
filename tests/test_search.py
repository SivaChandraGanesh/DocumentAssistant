"""Unit tests for cosine similarity and ChromaDB-backed semantic search."""

import math
from pathlib import Path

import numpy as np
import pytest

import db
import embeddings
import search
import vector_store


def _unit_vec(index_weights: dict[int, float]) -> list[float]:
    vec = np.zeros(embeddings.EMBEDDING_DIMENSION, dtype=np.float64)
    for idx, weight in index_weights.items():
        vec[idx] = weight
    norm = np.linalg.norm(vec)
    return (vec / norm).tolist()


@pytest.fixture()
def isolated_stores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    test_db = tmp_path / "search_test.db"
    test_chroma = tmp_path / "search_chroma"
    monkeypatch.setenv(db.DB_PATH_ENV_VAR, str(test_db))
    monkeypatch.setenv(vector_store.CHROMA_DIR_ENV_VAR, str(test_chroma))
    vector_store.reset_cache()
    try:
        yield test_db, test_chroma
    finally:
        vector_store.reset_cache()


def test_cosine_similarity_identical_orthogonal_and_opposite() -> None:
    a = [1.0, 2.0, 3.0]
    assert search.cosine_similarity(a, a) == pytest.approx(1.0)
    assert search.cosine_similarity([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]) == pytest.approx(0.0)
    assert search.cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ([1.0, 2.0], [1.0, 2.0, 3.0]),  # dimension mismatch
        ([], []),  # zero-length
        ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),  # zero-norm
        ([1.0, math.nan], [1.0, 0.0]),  # NaN
        ([1.0, math.inf], [1.0, 0.0]),  # Inf
        ([[1.0, 0.0]], [[1.0, 0.0]]),  # non-1D
    ],
)
def test_cosine_similarity_rejects_invalid_inputs(a: object, b: object) -> None:
    with pytest.raises(ValueError):
        search.cosine_similarity(a, b)  # type: ignore[arg-type]


def test_search_empty_index_returns_empty_list(
    isolated_stores: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    test_db, test_chroma = isolated_stores
    db.init_db(db_path=test_db, persist_directory=test_chroma)

    def _should_not_run(texts: list[str], batch_size: int = 32) -> list[list[float]]:
        raise AssertionError("embed_texts should not be called on empty index")

    monkeypatch.setattr(embeddings, "embed_texts", _should_not_run)
    assert (
        search.search(
            "What is machine learning?",
            db_path=test_db,
            persist_directory=test_chroma,
        )
        == []
    )


def test_search_ranking_top_k_filtering_and_deterministic_tie_breaking(
    isolated_stores: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    test_db, test_chroma = isolated_stores
    db.init_db(db_path=test_db, persist_directory=test_chroma)

    v_high = _unit_vec({0: 1.0})  # cosine sim = 1.0
    v_mid_tie = _unit_vec({0: 0.6, 1: 0.8})  # cosine sim = 0.6
    v_low = _unit_vec({1: 1.0})  # cosine sim = 0.0

    # Insert doc-b before doc-a to verify deterministic tie-breaking by (doc_id, chunk_index).
    db.save_document(
        doc_id="doc-b",
        title="Doc B",
        text="chunk b0 | chunk b1",
        chunks=[
            {"chunk_index": 0, "text": "chunk b0", "start_char": 0, "end_char": 8},
            {"chunk_index": 1, "text": "chunk b1", "start_char": 11, "end_char": 19},
        ],
        db_path=test_db,
    )
    db.save_document(
        doc_id="doc-a",
        title="Doc A",
        text="chunk a0 | chunk a1",
        chunks=[
            {"chunk_index": 0, "text": "chunk a0", "start_char": 0, "end_char": 8},
            {"chunk_index": 1, "text": "chunk a1", "start_char": 11, "end_char": 19},
        ],
        db_path=test_db,
    )
    # Upsert explicit vectors directly into ChromaDB (no embeddings in SQLite).
    vector_store.upsert_chunks(
        [
            {"doc_id": "doc-b", "chunk_index": 0, "title": "Doc B", "text": "chunk b0", "start_char": 0, "end_char": 8, "embedding": v_mid_tie},
            {"doc_id": "doc-b", "chunk_index": 1, "title": "Doc B", "text": "chunk b1", "start_char": 11, "end_char": 19, "embedding": v_low},
            {"doc_id": "doc-a", "chunk_index": 0, "title": "Doc A", "text": "chunk a0", "start_char": 0, "end_char": 8, "embedding": v_mid_tie},
            {"doc_id": "doc-a", "chunk_index": 1, "title": "Doc A", "text": "chunk a1", "start_char": 11, "end_char": 19, "embedding": v_high},
        ],
        persist_directory=test_chroma,
    )
    db.mark_chunks_indexed(
        [("doc-b", 0), ("doc-b", 1), ("doc-a", 0), ("doc-a", 1)],
        db_path=test_db,
    )

    monkeypatch.setattr(
        embeddings,
        "embed_texts",
        lambda texts, batch_size=32: [v_high for _ in texts],
    )

    top3 = search.search("query", db_path=test_db, persist_directory=test_chroma)
    assert len(top3) == 3
    assert [(r["doc_id"], r["chunk_index"]) for r in top3] == [
        ("doc-a", 1),
        ("doc-a", 0),
        ("doc-b", 0),
    ]
    assert top3[0]["score"] == pytest.approx(1.0, abs=1e-5)
    assert top3[1]["score"] == pytest.approx(0.6, abs=1e-5)
    assert top3[2]["score"] == pytest.approx(0.6, abs=1e-5)
    for result in top3:
        assert set(result.keys()) == {
            "doc_id",
            "title",
            "chunk_index",
            "text",
            "start_char",
            "end_char",
            "score",
        }

    # k greater than total stored chunks returns all available chunks.
    all_results = search.search(
        "query", k=10, db_path=test_db, persist_directory=test_chroma
    )
    assert len(all_results) == 4
    assert all_results[-1]["score"] == pytest.approx(0.0, abs=1e-5)

    # Filtered search restricts results strictly to doc-b.
    filtered = search.search(
        "query", k=5, doc_id="doc-b", db_path=test_db, persist_directory=test_chroma
    )
    assert len(filtered) == 2
    assert all(item["doc_id"] == "doc-b" for item in filtered)


def test_search_validation_and_incompatible_collection_model_rejection(
    isolated_stores: tuple[Path, Path],
) -> None:
    import chromadb

    test_db, test_chroma = isolated_stores
    db.init_db(db_path=test_db, persist_directory=test_chroma)

    with pytest.raises(ValueError):
        search.search("   ", db_path=test_db, persist_directory=test_chroma)
    with pytest.raises(ValueError):
        search.search("valid", k=0, db_path=test_db, persist_directory=test_chroma)
    with pytest.raises(ValueError):
        search.search("valid", k=101, db_path=test_db, persist_directory=test_chroma)
    with pytest.raises(ValueError):
        search.search(
            "valid", doc_id="   ", db_path=test_db, persist_directory=test_chroma
        )

    # Recreate ChromaDB collection with incompatible model metadata.
    vector_store.reset_cache()
    import shutil

    shutil.rmtree(test_chroma)
    client = chromadb.PersistentClient(path=str(test_chroma))
    client.create_collection(
        name=vector_store.COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": "other/incompatible-model",
            "embedding_dimension": embeddings.EMBEDDING_DIMENSION,
        },
        embedding_function=None,
    )
    with pytest.raises(vector_store.VectorStoreError, match="Incompatible collection embedding model"):
        search.search("some text", db_path=test_db, persist_directory=test_chroma)
