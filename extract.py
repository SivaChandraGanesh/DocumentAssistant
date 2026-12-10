"""Text extraction utilities for uploaded documents (Checkpoint 3).

Supports UTF-8 plain text (.txt), Markdown (.md), and text-based PDF (.pdf)
files.
"""

from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".txt", ".md", ".pdf"})


class UnsupportedFileType(Exception):
    """Raised when an uploaded file has an unsupported file extension."""


class PDFExtractionError(Exception):
    """Raised when text cannot be extracted from an uploaded PDF file."""


def _extract_pdf_text(data: bytes) -> str:
    """Extract and join readable text across all pages of a PDF document."""
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise PDFExtractionError(
                "Encrypted PDF documents are not supported."
            )

        page_texts: list[str] = []
        for page in reader.pages:
            extracted = (page.extract_text() or "").strip()
            if extracted:
                page_texts.append(extracted)
    except PDFExtractionError:
        raise
    except PyPdfError as exc:
        raise PDFExtractionError(
            "Unable to read PDF file; it may be corrupted or malformed."
        ) from exc
    except Exception as exc:
        raise PDFExtractionError(
            "Unable to read PDF file; it may be corrupted or malformed."
        ) from exc

    combined_text = "\n\n".join(page_texts).strip()
    if not combined_text:
        raise PDFExtractionError(
            "No text found; the PDF may contain scanned images."
        )

    return combined_text


def extract_text(filename: str, data: bytes) -> str:
    """Validate file extension and extract text from supported file bytes.

    Args:
        filename: Original name of the uploaded file.
        data: Raw file contents in bytes.

    Returns:
        Extracted text string.

    Raises:
        UnsupportedFileType: If the file extension is not .txt, .md, or .pdf.
        UnicodeDecodeError: If a .txt or .md file is not valid UTF-8.
        PDFExtractionError: If a .pdf file is unreadable, encrypted, or has no text.
    """
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileType(
            f"Unsupported file type '{extension or 'none'}'. Only .txt, .md, and .pdf files are supported."
        )

    if extension == ".pdf":
        return _extract_pdf_text(data)

    return data.decode("utf-8")
