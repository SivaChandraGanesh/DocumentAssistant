"""Unit tests for cosine similarity and semantic search using controlled mocks."""

import math
from pathlib import Path

import numpy as np
import pytest

import db
import embeddings
import search


def _unit_vec(index_weights: dict[int, float]) -> list[float]:
    vec = np.zeros(embeddings.EMBEDDING_DIMENSION, dtype=np.float64)
    for idx, weight in index_weights.items():
        vec[idx] = weight
    norm = np.linalg.norm(vec)
    return (vec / norm).tolist()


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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    test_db = tmp_path / "empty_search.db"
    db.init_db(db_path=test_db)

    def _should_not_run(texts: list[str], batch_size: int = 32) -> list[list[float]]:
        raise AssertionError("embed_texts should not be called on empty index")

    monkeypatch.setattr(embeddings, "embed_texts", _should_not_run)
    assert search.search("What is machine learning?", db_path=test_db) == []


def test_search_ranking_top_k_and_deterministic_tie_breaking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    test_db = tmp_path / "search_rank.db"
    db.init_db(db_path=test_db)

    # Create vectors with controlled angles relative to query vector [1, 0, ...].
    v_high = _unit_vec({0: 1.0})  # score = 1.0
    v_mid_tie = _unit_vec({0: 0.6, 1: 0.8})  # score = 0.6
    v_low = _unit_vec({1: 1.0})  # score = 0.0

    # Insert doc-b before doc-a so tie-breaking proves deterministic doc_id/chunk_index order.
    db.save_document(
        doc_id="doc-b",
        title="Doc B",
        text="chunk b0 | chunk b1",
        chunks=[
            {"chunk_index": 0, "text": "chunk b0", "start_char": 0, "end_char": 8},
            {"chunk_index": 1, "text": "chunk b1", "start_char": 11, "end_char": 19},
        ],
        chunk_embeddings=[v_mid_tie, v_low],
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
        chunk_embeddings=[v_mid_tie, v_high],
        db_path=test_db,
    )

    monkeypatch.setattr(
        embeddings,
        "embed_texts",
        lambda texts, batch_size=32: [v_high for _ in texts],
    )

    # Default k=3 returns top 3 in descending score order with doc-a before doc-b on 0.6 tie.
    top3 = search.search("query", db_path=test_db)
    assert len(top3) == 3
    assert [(r["doc_id"], r["chunk_index"]) for r in top3] == [
        ("doc-a", 1),
        ("doc-a", 0),
        ("doc-b", 0),
    ]
    assert top3[0]["score"] == pytest.approx(1.0)
    assert top3[1]["score"] == pytest.approx(0.6)
    assert top3[2]["score"] == pytest.approx(0.6)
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
    all_results = search.search("query", k=10, db_path=test_db)
    assert len(all_results) == 4
    assert all_results[-1]["score"] == pytest.approx(0.0)


def test_search_validation_and_incompatible_model_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    test_db = tmp_path / "search_validation.db"
    db.init_db(db_path=test_db)

    with pytest.raises(ValueError):
        search.search("   ", db_path=test_db)
    with pytest.raises(ValueError):
        search.search("valid", k=0, db_path=test_db)
    with pytest.raises(ValueError):
        search.search("valid", k=101, db_path=test_db)

    # Save a chunk with an incompatible embedding model name.
    db.save_document(
        doc_id="incompatible-doc",
        title="Old Model",
        text="some text",
        chunks=[{"chunk_index": 0, "text": "some text", "start_char": 0, "end_char": 9}],
        chunk_embeddings=[_unit_vec({0: 1.0})],
        embedding_model="other/incompatible-model",
        db_path=test_db,
    )

    monkeypatch.setattr(
        embeddings,
        "embed_texts",
        lambda texts, batch_size=32: [_unit_vec({0: 1.0}) for _ in texts],
    )
    with pytest.raises(ValueError, match="Incompatible embedding model"):
        search.search("some text", db_path=test_db)
