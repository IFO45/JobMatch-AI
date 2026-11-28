"""Safe text extraction for uploaded PDF, DOCX, and TXT resumes."""
from __future__ import annotations

import io
import os
from docx import Document
from pypdf import PdfReader

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_BYTES = 5 * 1024 * 1024  # 5 MB


class ResumeParseError(ValueError):
    """Raised when an uploaded resume file is unsupported, oversized, or unreadable."""


def extract_text_from_upload(uploaded_file) -> str:
    """Extract plain text from a Django UploadedFile or file-like object with `.name`."""
    filename = getattr(uploaded_file, "name", "") or ""
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ResumeParseError(
            f"Unsupported file type '{ext or 'unknown'}'. Upload a .pdf, .docx, or .txt file."
        )

    raw_bytes = uploaded_file.read()
    if not raw_bytes:
        raise ResumeParseError("Uploaded file is empty.")
    if len(raw_bytes) > MAX_BYTES:
        raise ResumeParseError("File exceeds the 5 MB size limit.")

    try:
        if ext == ".txt":
            text = raw_bytes.decode("utf-8", errors="ignore")
        elif ext == ".pdf":
            reader = PdfReader(io.BytesIO(raw_bytes))
            pages = [(page.extract_text() or "") for page in reader.pages]
            text = "\n".join(pages)
        elif ext == ".docx":
            doc = Document(io.BytesIO(raw_bytes))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            text = "\n".join(paragraphs)
        else:
            text = ""
    except Exception as exc:
        raise ResumeParseError(f"Could not parse {ext} file: {exc}") from exc

    cleaned = " ".join(text.split())
    if len(cleaned) < 10:
        raise ResumeParseError(
            "Could not extract enough readable text from the file. If it is a scanned PDF, paste text directly."
        )
    return cleaned
