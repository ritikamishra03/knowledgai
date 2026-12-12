from fastapi import FastAPI, HTTPException, UploadFile

from app.extraction import ExtractedDocument, ExtractionError, extract

app = FastAPI(title="KnowledgAI")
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
