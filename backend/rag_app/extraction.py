from io import BytesIO
from pathlib import Path
from typing import NamedTuple

from pypdf import PdfReader
from pypdf.errors import PdfReadError


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


class ExtractedDocument(NamedTuple):
    text: str
    metadata: dict
    pages: list[dict]


def extract_document(filename: str, content: bytes) -> ExtractedDocument:
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported document type. Use: {supported}")

    pages = []
    if extension == ".pdf":
        try:
            reader = PdfReader(BytesIO(content))
            page_texts = [page.extract_text() or "" for page in reader.pages]
        except PdfReadError as error:
            raise ValueError("The PDF could not be read") from error
        text_parts = []
        cursor = 0
        for page_number, page_text in enumerate(page_texts, start=1):
            if page_number > 1:
                text_parts.append("\n")
                cursor += 1
            start_char = cursor
            text_parts.append(page_text)
            cursor += len(page_text)
            pages.append(
                {
                    "page_number": page_number,
                    "start_char": start_char,
                    "end_char": cursor,
                    "characters": len(page_text),
                }
            )
        text = "".join(text_parts)
    else:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise ValueError("Text documents must use UTF-8 encoding") from error

    if not text.strip():
        raise ValueError("No extractable text was found in the document")
    return ExtractedDocument(
        text=text,
        metadata={
            "extension": extension,
            "page_count": len(pages) if extension == ".pdf" else None,
            "extraction_method": "pypdf text extraction"
            if extension == ".pdf"
            else "UTF-8 decoding",
        },
        pages=pages,
    )


def extract_text(filename: str, content: bytes) -> str:
    return extract_document(filename, content).text
