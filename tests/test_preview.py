from io import BytesIO

import pytest
from docx import Document
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.main import MAX_BYTES, MAX_FILES, app

client = TestClient(app)


def preview(*files):
    return client.post("/documents/preview", files=[("files", file) for file in files])


def test_mixed_upload():
    doc = Document()
    doc.add_paragraph("Alpha")
    doc.add_paragraph("Beta")
    buffer = BytesIO()
    doc.save(buffer)
    response = preview(("a.TXT", "Café".encode()), ("b.docx", buffer.getvalue()))
    assert response.status_code == 200
    assert response.json() == [
        {"filename": "a.TXT", "passages": [{"page": None, "text": "Café"}]},
        {"filename": "b.docx", "passages": [{"page": None, "text": "Alpha\nBeta"}]},
    ]


def test_pdf_preserves_page_after_blank():
    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    page = writer.add_blank_page(200, 200)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page["/Resources"][NameObject("/Font")] = DictionaryObject({NameObject("/F1"): font})
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 10 100 Td (Orion) Tj ET")
    page[NameObject("/Contents")] = stream
    buffer = BytesIO()
    writer.write(buffer)
    response = preview(("notes.pdf", buffer.getvalue()))
    assert response.json()[0]["passages"] == [{"page": 2, "text": "Orion"}]


@pytest.mark.parametrize("file", [
    ("empty.txt", b" "), ("bad.txt", b"\xff"), ("bad.pdf", b"invalid"),
    ("bad.docx", b"invalid"), ("other.csv", b"abc"),
])
def test_invalid_document_rejects_batch(file):
    response = preview(("good.txt", b"ok"), file)
    assert response.status_code == 422
    assert file[0] in response.json()["detail"]


def test_limits():
    assert preview(("big.txt", b"x" * (MAX_BYTES + 1))).status_code == 413
    assert preview(*[("a.txt", b"x")] * (MAX_FILES + 1)).status_code == 413
