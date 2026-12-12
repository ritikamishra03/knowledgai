from io import BytesIO
from pathlib import Path

from docx import Document
from pydantic import BaseModel
from pypdf import PdfReader


class Passage(BaseModel):
    text: str
    page: int | None = None


class ExtractedDocument(BaseModel):
    filename: str
    passages: list[Passage]


class ExtractionError(ValueError):
    pass


def extract(filename: str, content: bytes) -> ExtractedDocument:
    suffix = Path(filename).suffix.lower()
    if suffix not in {".txt", ".pdf", ".docx"}:
        raise ExtractionError("Expected TXT, PDF or DOCX")

    try:
        if suffix == ".pdf":
            reader = PdfReader(BytesIO(content))
            passages = [
                Passage(text=text, page=number)
                for number, page in enumerate(reader.pages, start=1)
                if (text := page.extract_text().strip())
            ]
        else:
            if suffix == ".txt":
                text = content.decode("utf-8-sig")
            else:
                doc = Document(BytesIO(content))
                text = "\n".join(p.text for p in doc.paragraphs)
            passages = [Passage(text=text.strip())] if text.strip() else []
    except Exception as exc:
        # Parser libraries raise different exceptions for malformed inputs.
        raise ExtractionError("Cannot read document") from exc

    if not passages:
        raise ExtractionError("No extractable text")
    return ExtractedDocument(filename=filename, passages=passages)
