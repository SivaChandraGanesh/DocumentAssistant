"""Text extraction utilities for uploaded documents (Checkpoint 2).

Supports plain text (.txt) and Markdown (.md) files decoded as UTF-8.
"""

from pathlib import Path

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".txt", ".md"})


class UnsupportedFileType(Exception):
    """Raised when an uploaded file has an unsupported file extension."""


def extract_text(filename: str, data: bytes) -> str:
    """Validate file extension and decode uploaded bytes as UTF-8 text.

    Args:
        filename: Original name of the uploaded file.
        data: Raw file contents in bytes.

    Returns:
        Decoded UTF-8 text string.

    Raises:
        UnsupportedFileType: If the file extension is not .txt or .md.
        UnicodeDecodeError: If the file bytes are not valid UTF-8.
    """
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileType(
            f"Unsupported file type '{extension or 'none'}'. Only .txt and .md files are supported."
        )

    return data.decode("utf-8")
