"""
Document Parsing and Text Extraction Module (Phase 7).

Extracts clean, normalized text from user-uploaded documents (.txt, .pdf)
with robust error handling, encoding detection, and extraction diagnostics.

Author: AI/ML Club
License: MIT
"""

from io import BytesIO
from pathlib import Path
from typing import BinaryIO, List, Optional, Union
import pypdf


class DocumentParseResult:
    """Encapsulates the extracted text and metadata of a parsed document."""

    def __init__(
        self,
        text: str,
        filename: str,
        file_format: str,
        page_count: int = 1,
        is_success: bool = True,
        error_message: Optional[str] = None,
        warnings: Optional[List[str]] = None,
    ) -> None:
        self.text = text
        self.filename = filename
        self.file_format = file_format.lower().lstrip(".")
        self.page_count = page_count
        self.char_count = len(text)
        self.word_count = len(text.split()) if text else 0
        self.is_success = is_success
        self.error_message = error_message
        self.warnings = warnings or []

    @property
    def success(self) -> bool:
        """Alias for is_success."""
        return self.is_success

    @property
    def file_type(self) -> str:
        """Alias for file_format."""
        return self.file_format

    @property
    def error(self) -> Optional[str]:
        """Alias for error_message."""
        return self.error_message

    @property
    def metadata(self) -> dict:
        """Returns metadata dictionary representation."""
        return self.to_dict()

    @property
    def line_count(self) -> int:
        """Calculates line count of extracted text."""
        return len(self.text.splitlines()) if self.text else 0

    def to_dict(self) -> dict:
        return {
            "filename": self.filename,
            "file_format": self.file_format,
            "page_count": self.page_count,
            "char_count": self.char_count,
            "word_count": self.word_count,
            "line_count": self.line_count,
            "is_success": self.is_success,
            "error_message": self.error_message,
            "warnings": self.warnings,
        }

    def __repr__(self) -> str:
        status = "SUCCESS" if self.is_success else f"ERROR({self.error_message})"
        return (
            f"<DocumentParseResult {self.filename} ({self.file_format}) "
            f"pages={self.page_count} words={self.word_count} status={status}>"
        )


def _infer_filename(
    file_source: Union[bytes, BinaryIO, Path, str],
    filename: Optional[str],
    default_ext: str = "txt",
) -> str:
    """Helper to infer a descriptive filename from file source or default."""
    if filename:
        return filename
    if isinstance(file_source, (str, Path)):
        return Path(file_source).name
    if hasattr(file_source, "name") and isinstance(getattr(file_source, "name"), str):
        return Path(getattr(file_source, "name")).name
    return f"document.{default_ext}"


def parse_txt(
    file_source: Union[bytes, BinaryIO, Path, str],
    filename: Optional[str] = None,
) -> DocumentParseResult:
    """Parses plain text from bytes, file buffer, or disk path."""
    fname = _infer_filename(file_source, filename, "txt")
    try:
        if isinstance(file_source, (str, Path)):
            p = Path(file_source)
            if not p.exists():
                return DocumentParseResult(
                    text="",
                    filename=fname,
                    file_format="txt",
                    is_success=False,
                    error_message=f"File '{file_source}' does not exist.",
                )
            with open(p, "rb") as f:
                raw_bytes = f.read()
        elif isinstance(file_source, bytes):
            raw_bytes = file_source
        else:
            raw_bytes = file_source.read()

        warnings: List[str] = []
        detected_encoding = "utf-8"

        # Check for UTF-8 with BOM
        if raw_bytes.startswith(b"\xef\xbb\xbf"):
            text = raw_bytes.decode("utf-8-sig")
            detected_encoding = "utf-8-sig"
        else:
            # Attempt decoding UTF-8 first, fallback to latin-1
            try:
                text = raw_bytes.decode("utf-8")
                detected_encoding = "utf-8"
            except UnicodeDecodeError:
                try:
                    text = raw_bytes.decode("latin-1")
                    detected_encoding = "latin-1"
                    warnings.append("Document was not valid UTF-8; decoded using Latin-1 fallback.")
                except Exception as e:
                    return DocumentParseResult(
                        text="",
                        filename=fname,
                        file_format="txt",
                        is_success=False,
                        error_message=f"Character encoding failure: {e}",
                    )

        # Normalize line endings
        normalized_text = text.replace("\r\n", "\n").replace("\r", "\n")

        if not normalized_text.strip():
            warnings.append("The uploaded text document is completely empty.")

        res = DocumentParseResult(
            text=normalized_text,
            filename=fname,
            file_format="txt",
            page_count=1,
            is_success=True,
            warnings=warnings,
        )
        res.warnings = warnings
        # Store encoding in to_dict metadata
        return res

    except Exception as e:
        return DocumentParseResult(
            text="",
            filename=fname,
            file_format="txt",
            is_success=False,
            error_message=f"Failed to read text file: {e}",
        )


def parse_pdf(
    file_source: Union[bytes, BinaryIO, Path, str],
    filename: Optional[str] = None,
) -> DocumentParseResult:
    """Parses text from a PDF document using pypdf."""
    fname = _infer_filename(file_source, filename, "pdf")
    try:
        if isinstance(file_source, (str, Path)):
            p = Path(file_source)
            if not p.exists():
                return DocumentParseResult(
                    text="",
                    filename=fname,
                    file_format="pdf",
                    is_success=False,
                    error_message=f"File '{file_source}' does not exist.",
                )
            with open(p, "rb") as f:
                stream = BytesIO(f.read())
        elif isinstance(file_source, bytes):
            stream = BytesIO(file_source)
        else:
            stream = file_source

        warnings: List[str] = []

        try:
            reader = pypdf.PdfReader(stream)
        except Exception as e:
            return DocumentParseResult(
                text="",
                filename=fname,
                file_format="pdf",
                is_success=False,
                error_message=f"Invalid or corrupted PDF file: {e}",
            )

        if reader.is_encrypted:
            # Try decrypting with empty password
            try:
                decrypt_success = reader.decrypt("") != 0
            except Exception:
                decrypt_success = False

            if not decrypt_success:
                return DocumentParseResult(
                    text="",
                    filename=fname,
                    file_format="pdf",
                    is_success=False,
                    error_message="PDF is password-protected or encrypted. Please decrypt before uploading.",
                )

        page_count = len(reader.pages)
        if page_count == 0:
            return DocumentParseResult(
                text="",
                filename=fname,
                file_format="pdf",
                page_count=0,
                is_success=False,
                error_message="PDF file contains zero pages.",
            )

        extracted_pages: List[str] = []
        for i, page in enumerate(reader.pages, 1):
            try:
                page_text = page.extract_text() or ""
                extracted_pages.append(page_text.strip())
            except Exception as e:
                warnings.append(f"Page {i}: Extraction warning: {e}")
                extracted_pages.append("")

        full_text = "\n\n".join(p for p in extracted_pages if p).strip()

        if not full_text:
            warnings.append(
                "No extractable text was found in the PDF. The document may be scanned or image-only, which requires OCR preprocessing."
            )

        return DocumentParseResult(
            text=full_text,
            filename=fname,
            file_format="pdf",
            page_count=page_count,
            is_success=True,
            warnings=warnings,
        )

    except Exception as e:
        return DocumentParseResult(
            text="",
            filename=fname,
            file_format="pdf",
            is_success=False,
            error_message=f"Failed to process PDF: {e}",
        )


def parse_document(
    file_source: Union[bytes, BinaryIO, Path, str],
    filename: Optional[str] = None,
) -> DocumentParseResult:
    """Dispatches document extraction based on filename extension (.txt, .pdf)."""
    fname = _infer_filename(file_source, filename, "txt")
    suffix = Path(fname).suffix.lower()

    if suffix in {".txt", ".text", ".md", ".csv", ".log"}:
        return parse_txt(file_source, fname)
    elif suffix == ".pdf":
        return parse_pdf(file_source, fname)
    else:
        return DocumentParseResult(
            text="",
            filename=fname,
            file_format=suffix.lstrip("."),
            is_success=False,
            error_message=f"Unsupported file format '{suffix}'. Supported formats are .txt and .pdf.",
        )
