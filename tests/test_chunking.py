"""Unit tests for text chunking behavior (written test-first for Checkpoint 4)."""

import pytest

from chunking import chunk_text


def _build_deterministic_text(length: int) -> str:
    """Create deterministic, non-uniform text of an exact character length."""
    parts: list[str] = []
    index = 0
    while sum(len(part) for part in parts) < length:
        parts.append(f"[{index:04d}:abcXYZ-]")
        index += 1
    return "".join(parts)[:length]


def test_empty_text_produces_no_chunks() -> None:
    assert chunk_text("") == []


def test_text_shorter_than_size_produces_single_chunk() -> None:
    text = "  Leading spaces and\nnewlines are preserved exactly.  "
    chunks = chunk_text(text, size=100, overlap=20)

    assert len(chunks) == 1
    assert chunks[0] == {
        "chunk_index": 0,
        "text": text,
        "start_char": 0,
        "end_char": len(text),
    }


def test_text_equal_to_size_produces_single_chunk() -> None:
    text = _build_deterministic_text(1000)
    chunks = chunk_text(text, size=1000, overlap=200)

    assert len(chunks) == 1
    assert chunks[0]["chunk_index"] == 0
    assert chunks[0]["start_char"] == 0
    assert chunks[0]["end_char"] == 1000
    assert chunks[0]["text"] == text


@pytest.mark.parametrize(
    ("length", "expected_starts", "expected_ends"),
    [
        (1000, [0], [1000]),
        (1001, [0, 800], [1000, 1001]),
        (1700, [0, 800], [1000, 1700]),
        (1800, [0, 800], [1000, 1800]),
        (1801, [0, 800, 1600], [1000, 1800, 1801]),
        (2500, [0, 800, 1600], [1000, 1800, 2500]),
    ],
)
def test_default_boundary_lengths_avoid_redundant_trailing_chunk(
    length: int,
    expected_starts: list[int],
    expected_ends: list[int],
) -> None:
    text = _build_deterministic_text(length)
    chunks = chunk_text(text, size=1000, overlap=200)

    assert [chunk["chunk_index"] for chunk in chunks] == list(range(len(expected_starts)))
    assert [chunk["start_char"] for chunk in chunks] == expected_starts
    assert [chunk["end_char"] for chunk in chunks] == expected_ends
    assert chunks[-1]["end_char"] == length

    for chunk in chunks:
        assert chunk["text"] == text[chunk["start_char"] : chunk["end_char"]]

    for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
        assert next_chunk["end_char"] > prev_chunk["end_char"]
        expected_overlap = prev_chunk["end_char"] - next_chunk["start_char"]
        assert expected_overlap == 200
        assert prev_chunk["text"][-200:] == next_chunk["text"][:200]


def test_2500_character_document_explicit_positions_and_overlaps() -> None:
    text = _build_deterministic_text(2500)
    chunks = chunk_text(text, size=1000, overlap=200)

    assert [chunk["chunk_index"] for chunk in chunks] == [0, 1, 2]
    assert [chunk["start_char"] for chunk in chunks] == [0, 800, 1600]
    assert [chunk["end_char"] for chunk in chunks] == [1000, 1800, 2500]
    assert [len(chunk["text"]) for chunk in chunks] == [1000, 1000, 900]

    for chunk in chunks:
        assert chunk["text"] == text[chunk["start_char"] : chunk["end_char"]]

    # Consecutive chunks share exactly 200 overlapping characters.
    assert chunks[0]["text"][-200:] == chunks[1]["text"][:200]
    assert chunks[1]["text"][-200:] == chunks[2]["text"][:200]


def test_zero_overlap_produces_contiguous_non_overlapping_chunks() -> None:
    text = _build_deterministic_text(250)
    chunks = chunk_text(text, size=100, overlap=0)

    assert [chunk["chunk_index"] for chunk in chunks] == [0, 1, 2]
    assert [chunk["start_char"] for chunk in chunks] == [0, 100, 200]
    assert [chunk["end_char"] for chunk in chunks] == [100, 200, 250]
    assert "".join(chunk["text"] for chunk in chunks) == text


def test_unicode_text_preservation_and_character_offsets() -> None:
    unit = "Hello 世界 café 🚀 résumé | "
    text = (unit * 12)[:250]
    chunks = chunk_text(text, size=100, overlap=20)

    assert len(chunks) == 3
    assert [chunk["start_char"] for chunk in chunks] == [0, 80, 160]
    assert [chunk["end_char"] for chunk in chunks] == [100, 180, 250]

    for idx, chunk in enumerate(chunks):
        assert chunk["chunk_index"] == idx
        assert chunk["text"] == text[chunk["start_char"] : chunk["end_char"]]
        assert len(chunk["text"]) == chunk["end_char"] - chunk["start_char"]

    assert chunks[0]["text"][-20:] == chunks[1]["text"][:20]
    assert chunks[1]["text"][-20:] == chunks[2]["text"][:20]


@pytest.mark.parametrize(
    ("size", "overlap"),
    [
        (0, 0),
        (-10, 0),
        (100, -1),
        (100, -50),
        (100, 100),
        (100, 150),
    ],
)
def test_invalid_chunking_configuration_raises_value_error(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_text("sample text", size=size, overlap=overlap)
