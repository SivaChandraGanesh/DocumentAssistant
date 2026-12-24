"""Character-based text chunking utility for DocumentAssistant (Checkpoint 4).

Provides an independent, deterministic sliding-window chunker with exact
character offsets, suitable for downstream persistence and RAG workflows.
"""


def chunk_text(
    text: str,
    size: int = 1000,
    overlap: int = 200,
) -> list[dict[str, str | int]]:
    """Split text into overlapping character chunks with exact offsets.

    Args:
        text: Input document text to split. Exact whitespace and characters
            are preserved so offsets remain valid slices of the original text.
        size: Maximum number of characters per chunk. Must be greater than 0.
        overlap: Number of overlapping characters between consecutive chunks.
            Must be at least 0 and strictly smaller than size.

    Returns:
        List of chunk dictionaries containing chunk_index, text, start_char,
        and end_char. Returns an empty list when text is empty.

    Raises:
        ValueError: If size <= 0, overlap < 0, or overlap >= size.
    """
    if size <= 0:
        raise ValueError("Chunk size must be greater than 0.")
    if overlap < 0:
        raise ValueError("Chunk overlap must be non-negative.")
    if overlap >= size:
        raise ValueError("Chunk overlap must be less than chunk size.")

    if not text:
        return []

    text_length = len(text)
    if text_length <= size:
        return [
            {
                "chunk_index": 0,
                "text": text,
                "start_char": 0,
                "end_char": text_length,
            }
        ]

    step = size - overlap
    chunks: list[dict[str, str | int]] = []
    start_char = 0
    chunk_index = 0
    while start_char < text_length:
        end_char = min(start_char + size, text_length)
        chunks.append(
            {
                "chunk_index": chunk_index,
                "text": text[start_char:end_char],
                "start_char": start_char,
                "end_char": end_char,
            }
        )
        # Stop as soon as the document end is covered to avoid a redundant trailing chunk.
        if end_char == text_length:
            break
        start_char += step
        chunk_index += 1

    return chunks
