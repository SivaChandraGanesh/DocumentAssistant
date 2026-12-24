"""Unit tests for embeddings.py using controlled mocks (no model download)."""

import numpy as np
import pytest

import embeddings


class _FakeSentenceTransformer:
    """Minimal fake SentenceTransformer for fast deterministic unit tests."""

    init_calls = 0

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        _FakeSentenceTransformer.init_calls += 1
        self.model_name = model_name
        self.device = device
        self.recorded_batches: list[tuple[list[str], int]] = []

    def encode(
        self,
        texts: list[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        self.recorded_batches.append((list(texts), batch_size))
        rows = []
        for idx, text in enumerate(texts):
            vec = np.zeros(embeddings.EMBEDDING_DIMENSION, dtype=np.float64)
            vec[idx % embeddings.EMBEDDING_DIMENSION] = float(len(text) + 1)
            vec[(idx + 1) % embeddings.EMBEDDING_DIMENSION] = 1.0
            if normalize_embeddings:
                vec = vec / np.linalg.norm(vec)
            rows.append(vec)
        return np.vstack(rows)


@pytest.fixture(autouse=True)
def _reset_cached_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(embeddings, "_model", None)
    _FakeSentenceTransformer.init_calls = 0


def test_empty_embedding_input_returns_empty_without_loading_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(embeddings, "SentenceTransformer", _FakeSentenceTransformer)

    assert embeddings.embed_texts([]) == []
    assert _FakeSentenceTransformer.init_calls == 0


def test_embed_texts_dimensions_ordering_types_and_model_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(embeddings, "SentenceTransformer", _FakeSentenceTransformer)

    inputs = ["alpha", "beta text", "gamma longer text", "delta", "epsilon"]
    vectors = embeddings.embed_texts(inputs, batch_size=2)
    second_call = embeddings.embed_texts(["zeta"])

    assert _FakeSentenceTransformer.init_calls == 1
    assert isinstance(vectors, list)
    assert len(vectors) == len(inputs)
    assert len(second_call) == 1

    for idx, vec in enumerate(vectors):
        assert isinstance(vec, list)
        assert len(vec) == embeddings.EMBEDDING_DIMENSION
        assert all(isinstance(val, float) for val in vec)
        assert np.linalg.norm(vec) == pytest.approx(1.0)
        # Distinct input lengths produce distinct vectors preserving order.
        assert vec[idx % embeddings.EMBEDDING_DIMENSION] > 0.0


def test_embed_texts_validation_and_error_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError):
        embeddings.embed_texts(["ok"], batch_size=0)

    with pytest.raises(ValueError):
        embeddings.embed_texts("not-a-list")  # type: ignore[arg-type]

    class _BadShapeModel:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
            return np.ones((len(texts), 10), dtype=np.float64)

    monkeypatch.setattr(embeddings, "SentenceTransformer", _BadShapeModel)
    with pytest.raises(embeddings.EmbeddingError):
        embeddings.embed_texts(["hello"])

    monkeypatch.setattr(embeddings, "_model", None)

    class _NaNModel:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
            arr = np.ones((len(texts), embeddings.EMBEDDING_DIMENSION), dtype=np.float64)
            arr[0, 0] = np.nan
            return arr

    monkeypatch.setattr(embeddings, "SentenceTransformer", _NaNModel)
    with pytest.raises(embeddings.EmbeddingError):
        embeddings.embed_texts(["hello"])

    monkeypatch.setattr(embeddings, "_model", None)

    def _failing_loader(*args: object, **kwargs: object) -> object:
        raise RuntimeError("offline")

    monkeypatch.setattr(embeddings, "SentenceTransformer", _failing_loader)
    with pytest.raises(embeddings.EmbeddingError):
        embeddings.embed_texts(["hello"])
