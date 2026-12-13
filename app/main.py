import os
from secrets import compare_digest
from threading import Lock
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from app.answers import ask
from app.extraction import ExtractedDocument, ExtractionError, extract
from app.library import Library

def authorize(authorization: str | None = Header(default=None)):
    token = os.getenv("LIBRARY_TOKEN")
    if token and not compare_digest((authorization or "").encode(), f"Bearer {token}".encode()):
        raise HTTPException(401, "Library access required", headers={"WWW-Authenticate": "Bearer"})


app = FastAPI(title="KnowledgAI", dependencies=[Depends(authorize)])
MAX_FILES = 5
MAX_BYTES = 5 * 1024 * 1024


@app.post("/documents/preview")
def preview(files: list[UploadFile]) -> list[ExtractedDocument]:
    if len(files) > MAX_FILES:
        raise HTTPException(413, f"Limit of {MAX_FILES} documents per request")

    results = []
    for file in files:
        content = file.file.read(MAX_BYTES + 1)
        if len(content) > MAX_BYTES:
            raise HTTPException(413, "Document exceeds 5 MiB")
        try:
            results.append(extract(file.filename or "", content))
        except ExtractionError as exc:
            raise HTTPException(422, f"{file.filename}: {exc}") from exc
    return results


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    question: str = Field(min_length=1, max_length=1500)
    session_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1, max_length=80,
                            pattern=r"^[a-zA-Z0-9_-]+$")
    k: int = Field(default=4, ge=1, le=10)
    hybrid: bool = True
    rerank: bool = True
    rewrite: bool = True


_init = Lock()
_library = None


def library():
    global _library
    with _init:
        if _library is None:
            _library = Library(os.getenv("DATA_DIR", "data"), os.getenv("EMBED_MODEL", "hash"))
        return _library


@app.get("/health")
def health():
    return {"status": "ok", "encoder": library().encoder.name,
            "provider": os.getenv("LLM_PROVIDER", "local")}


@app.post("/documents")
def upload(files: list[UploadFile]):
    documents = preview(files)
    return library().add(documents)


@app.get("/documents")
def documents():
    return library().documents()


@app.delete("/documents/{document_id}")
def delete(document_id: str):
    result = library().delete(document_id)
    if result is None:
        raise HTTPException(404, "Document not found")
    return result


@app.post("/search")
def search(request: Question):
    store = library()
    return store.search(store.correct_question(request.question), request)


@app.post("/ask")
def answer(request: Question):
    return {"session_id": request.session_id, **ask(library(), request)}


@app.get("/sessions/{session_id}")
def history(session_id: str):
    return library().history(session_id)
