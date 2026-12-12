# KnowledgAI

A document assistant in development. The first milestone lets you inspect extracted text and source metadata before indexing. Question answering is planned.

## Run locally

Use Python 3.12 and uv. No API key is needed.

```sh
uv sync --locked
uv run pytest -q
uv run uvicorn app.main:app --reload
```

Open [Swagger UI](http://localhost:8000/docs) or try a synthetic upload in another terminal.

```sh
printf 'Orion launches in June.' > /tmp/orion.txt
printf 'Vega launches in August.' > /tmp/vega.txt
curl -F files=@/tmp/orion.txt -F files=@/tmp/vega.txt http://localhost:8000/documents/preview
```

The response contains one object per file in upload order. Each passage carries text and a one-based PDF page number. Skipping blank pages preserves the original numbering. TXT and DOCX have no stable page boundaries, so their page value is null.

Use trusted public or synthetic fixtures locally. Preview reads UTF-8 TXT, DOCX body paragraphs and PDFs with embedded text. It skips DOCX tables and does no OCR. Nothing is indexed or saved by the application. An invalid file rejects the batch with HTTP 422. The handler checks for at most five files of 5 MiB each after multipart parsing (HTTP 413). Public deployment will need request limits before parsing and resource limits for document processing.

## 14-day roadmap

| Days | Deliverable | How to verify |
| --- | --- | --- |
| 1 | FastAPI upload preview | Test mixed formats, malformed inputs and PDF numbering |
| 2–3 | Split passages with LangChain and store document and chunk IDs in SQLite | Trace each chunk to its source and test boundary cases |
| 4–5 | Embed with Sentence Transformers and index in ChromaDB | Measure top-3 retrieval on synthetic questions, including paraphrases |
| 6–7 | Add an OpenAI answer endpoint and Streamlit UI | Ask about two documents, check citations and test missing evidence |
| 8–9 | Compare hybrid search, reranking and rewriting individually | Keep changes that improve retrieval enough to justify latency |
| 10–11 | Add conversation history and prompt injection defenses | Test follow-ups, session isolation and conflicting document instructions |
| 12 | Evaluate with RAGAS and record tokens, cost and latency | Publish results with model, dataset and run settings |
| 13–14 | Package with Docker, run Pytest in GitHub Actions and prepare deployment | Reproduce from a clean checkout and record a demo |

Aim for a working cited-answer MVP by day 7. Defer optional retrieval experiments and a second provider (Anthropic) if the baseline needs more work.
