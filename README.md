# KnowledgAI

[![Verify KnowledgAI](https://github.com/ritikamishra03/knowledgai/actions/workflows/ci.yml/badge.svg)](https://github.com/ritikamishra03/knowledgai/actions/workflows/ci.yml)

A single-user document assistant with a FastAPI backend and a Streamlit chat interface. Upload PDF, DOCX and TXT files together, ask a question, then expand a citation to compare the answer with its source.

**Default mode runs locally without API keys.** It retrieves passages using hashed word counts and BM25, then quotes matching sentences. Enable MiniLM for semantic retrieval and OpenAI or Anthropic for generated answers. The three options can be tested independently.

[Quick start](#quick-start) · [REST API](#try-the-rest-api) · [Architecture](#design-decisions) · [Evaluation results](#evaluation) · [Operating limits](#operating-limits)

![Streamlit answering a follow-up about Orion’s budget and showing the passage from orion.txt](docs/demo.png)

## Quick start

Use Linux x86-64, Python 3.12 and uv. From the repository root run

```sh
uv sync --locked
uv run --locked pytest -q
uv run --locked uvicorn app.main:app
```

In a second terminal run

```sh
.venv/bin/streamlit run ui.py --server.address 127.0.0.1
```

Open [the UI](http://localhost:8501). Upload the files in [examples](examples), select **Index documents**, and ask “When does Orion launch?” followed by “What is its budget?” Expect June and seven credits. Start a new conversation to reset the question context. All conversations share the same document library.

### Try the REST API

See [interactive API documentation](http://localhost:8000/docs). The following commands use synthetic files.

```sh
api=http://127.0.0.1:8000
curl -F files=@examples/orion.txt -F files=@examples/vega.txt "$api/documents"
curl -H 'Content-Type: application/json' -d '{"question":"When does Orion launch?","session_id":"demo"}' "$api/ask"
curl -H 'Content-Type: application/json' -d '{"question":"What is its budget?","session_id":"demo"}' "$api/ask"
curl "$api/sessions/demo"
```

| Endpoint | Behavior |
| --- | --- |
| GET /health | Initializes local storage and reports encoder and provider settings |
| POST /documents/preview | Returns extracted text without indexing |
| POST /documents | Indexes multipart files, skipping repeated filename and content pairs |
| GET /documents | Lists document IDs, filenames and chunk counts |
| POST /search | Returns passages for the supplied question without generation or history |
| POST /ask | Returns an answer, citations, rewritten query, latency and usage |
| GET /sessions/{session_id} | Returns up to 20 recent turns in chronological order |

For search and chat, set `k` (1–10), `hybrid` and `rerank`. For chat, set `rewrite` to false to disable follow-up expansion. Omit `session_id` to receive a fresh ID.

## Design decisions

```mermaid
flowchart TD
    A[PDF, DOCX, TXT] --> B[Extract and split by source]
    B --> C[(SQLite chunks)]
    B --> D[Encode chunks] --> E[(Chroma vectors)]
    Q[Question + previous question] --> F[Query expansion]
    F --> G[BM25]
    C --> G
    F --> H[Cosine search]
    E --> H
    G --> I[Rank fusion and reranking]
    H --> I
    I --> J[Local excerpts or hosted generation]
    J --> K[Check source IDs and quotes]
    K --> L[Cited answer or abstention]
    L --> M[(SQLite chat history and usage)]
```

1. **Preserve sources before splitting.** LangChain recursively splits each passage into up to 650 characters with up to 100 characters of overlap. PDF pages stay separate, including the numbering gaps left by blank pages. TXT and DOCX have null page numbers.
2. **Keep a durable record.** SQLite holds chunks and conversations in `DATA_DIR` (default `data/`). Chroma stores cosine vectors in a collection per encoder. On startup the app indexes missing SQLite records. Changing the model can trigger re-embedding. Run a single API worker.
3. **Compare retrieval methods.** Candidate lists from Chroma and BM25 are combined with reciprocal rank fusion. A lightweight reranker favors passages covering more query terms in one sentence. BM25 scans the corpus per request, which suits small libraries. Follow-ups with pronouns can include the previous question.
4. **Check the evidence.** The app screens for common instruction patterns, separates system instructions from serialized passage data and only accepts generated claims with an existing source number and a verbatim quote. These checks cannot establish entailment or block every injection. Check citations before relying on an answer.
5. **Measure each turn.** Chat history includes input and output tokens reported by the provider and elapsed milliseconds for retrieval and answering. Estimated cost uses optional input and output USD rates per million tokens. Unpriced paid usage returns null. Estimates exclude discounts, retries and embedding costs.

## Semantic and generative modes

Install CPU Sentence Transformers and run the API with MiniLM. The first use downloads model weights. A local model directory also works.

```sh
uv sync --locked --extra ml
EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2 .venv/bin/uvicorn app.main:app
```

Use the installed executables after installing extras. A plain `uv sync` removes unselected extras.

For generated answers, export these variables in the API process before launch. Use your shell or secret manager for credentials. Native startup reads the environment directly.

| Variable | Value |
| --- | --- |
| LLM_PROVIDER | local (default), openai or anthropic |
| LLM_MODEL | Provider model ID supporting Chat Completions JSON output or Anthropic Messages |
| OPENAI_API_KEY or ANTHROPIC_API_KEY | Key for the selected provider |
| INPUT_USD_PER_MILLION and OUTPUT_USD_PER_MILLION | Optional numeric rates for the selected model |

Hosted generation sends the expanded question and retrieved text to the selected provider. Use public or synthetic documents only. The UI reads `API_URL` and defaults to localhost port 8000.

## Evaluation

```sh
.venv/bin/python evaluate.py
.venv/bin/python evaluate.py --vector-only --no-rerank
# With the ml extra installed
EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2 .venv/bin/python evaluate.py
```

The default suite skips two optional integration tests. Run `uv sync --locked --all-extras` followed by `.venv/bin/pytest -q` to include a tiny generated BERT round trip and the RAGAS setup check. Neither test uses paid inference.

The script indexes five synthetic documents in a temporary directory. It reports source hit rate at three, expected keyword plus correct cited filename, refusals on unsupported questions and median answer latency. Each case starts a fresh session.

| Metric | Hashed words | MiniLM |
| --- | --- | --- |
| Correct document in top three | 5/5 | 5/5 |
| Expected keyword and source | 4/5 | 5/5 |
| Unsupported question declined | 1/1 | 1/1 |
| Median answer time in one local run | 1.2 ms | 9.4 ms |

“Which month is the liftoff of Vega?” retrieves Vega in both modes. The lexical answer selector abstains because it cannot connect “liftoff” to “launches.” MiniLM's sentence similarity fallback selects “Vega launches in August.”

These are single CPU runs with local extractive answers, BM25 and reranking enabled. Timings exclude model loading, indexing, network and UI. MiniLM used downloaded all-MiniLM-L6-v2 weights and a cached PyTorch 2.15.0 build. The default Docker image uses hashed words. Disabling BM25 and reranking together left the lexical scores unchanged. This tiny regression set illustrates a failure mode. A broader benchmark is needed before drawing quality conclusions.

For an optional paid RAGAS run, supply `OPENAI_API_KEY` and `JUDGE_MODEL` for the OpenAI judge. The judge evaluates faithfulness and context recall on answerable examples. Setting a hosted answer provider also incurs generation charges.

```sh
uv sync --locked --extra evaluation
.venv/bin/python evaluate.py --ragas
```

## Container deployment

```sh
docker compose up --build -d --wait
docker compose logs api
docker compose down
```

Compose binds the API and UI to localhost and preserves the library in a named volume. Set `ML=true` and `EMBED_MODEL` before building to include semantic search. GitHub Actions runs tests, the synthetic benchmark and a Compose health check on pushes and pull requests.

## Operating limits

- Intended for a trusted local user. There is no authentication, per-user document isolation or automatic retention policy. Session IDs select history and provide no access control. Avoid exposing these services publicly.
- Supports UTF-8 text, DOCX body paragraphs and text PDFs. No OCR or DOCX tables. An unreadable document rejects the batch. The handler checks five files and 5 MiB per file after multipart parsing. Public deployment needs ingress limits and isolated parsing.
- Uploaded files are represented by extracted text. Modified content under the same filename creates another version. To use a fresh library, launch the API with a new `DATA_DIR`.
