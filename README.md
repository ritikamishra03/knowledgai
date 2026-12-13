# KnowledgAI

[![Verify KnowledgAI](https://github.com/ritikamishra03/knowledgai/actions/workflows/ci.yml/badge.svg)](https://github.com/ritikamishra03/knowledgai/actions/workflows/ci.yml)

[**Try the live demo**](https://ritikamishra03.github.io/knowledgai/) · [Quick start](#quick-start) · [Engineering walkthrough](docs/engineering.md) · [Evaluation](#evaluation) · [Rails client](integrations/rails/knowledg_ai_client.rb)

KnowledgAI answers questions about documents and links each claim to a passage you can inspect. A Ruby client and a Streamlit UI use the same FastAPI service.

- **Browser demo** runs BM25 locally on ten synthetic examples or your own TXT files. Try “What prevents duplicate charges?” and inspect the highlighted source. The demo makes no inference calls and uploads no documents.
- **Full Python app** handles PDF, DOCX and TXT, persists chunks in SQLite and vectors in ChromaDB, and supports hybrid search, conversational follow-ups, retrieval traces and document deletion.
- **Inference options** include local excerpts, MiniLM semantic search, CPU generation with FLAN-T5 and adapters for OpenAI and Anthropic. [Real model smoke test](https://github.com/ritikamishra03/knowledgai/actions/runs/49123733223) · [Source validation](app/answers.py)

### Try a conversation

Start with **Hii** or **What can you do?**. Then ask **What is the deploymend process?** Both apps show the correction, the three related facts in `releases.txt` and a notice that the passage has no step-by-step procedure. Compare this with **Who is the CEO?**, which has no evidence in the sample library.

![KnowledgAI answering a greeting and showing a corrected question with three cited details and a missing-steps notice](docs/demo.png)

[See the browser-only version with highlighted source text](docs/browser.png)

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

Open [the UI](http://localhost:8501). In an empty library select **Load sample library**, or upload up to five files at a time and select **Index documents**. Ask “When does Orion launch?” followed by “What is its budget?” Expect June and seven credits. Start a new conversation to reset the question context. All conversations share the same document library.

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
| DELETE /documents/{document_id} | Removes chunks, active vectors and chat turns citing this document |
| POST /search | Returns passages for the supplied question without generation or history |
| POST /ask | Returns an answer, citations, rewritten query, latency and usage |
| GET /sessions/{session_id} | Returns up to 20 recent turns in chronological order |

For search and chat, set `k` (1–10), `hybrid` and `rerank`. For chat, set `rewrite` to false to disable follow-up expansion. Omit `session_id` to receive a fresh ID.

### Interpreting an answer

`POST /ask` keeps its existing fields and adds `answer_type` and `corrected_question`. The correction is null when the original spelling was used. The original question remains visible in chat. Open **Retrieval details** to inspect the search query, processing mode, latency and token counts.

| Answer type | Meaning |
| --- | --- |
| `conversation` | A greeting, thanks or help message. No retrieval or inference. These turns never supply the topic for a follow-up. |
| `complete` | A direct answer with source evidence. This label describes the answer format and cannot guarantee factual completeness. |
| `partial` | A procedure question matched related text without an explicit sequence. The answer quotes the passage and flags the missing steps. |
| `insufficient` | No usable evidence. The answer has no citations. |

Spelling correction uses the current document vocabulary. Words of six or more letters qualify when there is a single close spelling. Corrections can still be wrong. Procedure detection looks for words such as “process” and “steps” and recognizes common ordering markers. A short related paragraph can contain incidental details. Check the source before treating it as a procedure.

### Private library

For optional shared access, supply the same random `LIBRARY_TOKEN` through the environment of the API and UI. The Streamlit screen then asks for the token and API calls require an `Authorization: Bearer <token>` header. The examples above assume local mode with no token. Keep credentials out of the repository. One token grants access to the whole library.

### Ruby integration

With a fresh API running, use `ruby integrations/rails/smoke.rb` to upload a document, ask a question and verify that a follow-up cites the same file. [Rails integration and trade-offs](docs/engineering.md#using-knowledgai-from-rails)

## Design decisions

```mermaid
flowchart TD
    A[PDF, DOCX, TXT] --> B[Extract and split by source]
    B --> C[(SQLite chunks)]
    B --> D[Encode chunks] --> E[(Chroma vectors)]
    Q[Question] --> R{Intent}
    R -->|Greeting or help| S[Conversation reply]
    R -->|Document question| F[Spelling correction and query expansion]
    F --> G[BM25]
    C --> G
    F --> H[Cosine search]
    E --> H
    G --> I[Rank fusion and reranking]
    H --> I
    I --> J[Excerpts, FLAN-T5 or hosted generation]
    J --> K[Check source IDs and quotes]
    K --> L[Cited answer or abstention]
    L --> M[(SQLite chat history and usage)]
```

1. **Preserve sources before splitting.** LangChain recursively splits each passage into up to 650 characters with up to 100 characters of overlap. PDF pages stay separate, including the numbering gaps left by blank pages. TXT and DOCX have null page numbers.
2. **Keep a durable record.** SQLite holds chunks and conversations in `DATA_DIR` (default `data/`). Chroma stores cosine vectors in a collection per encoder. On startup the app indexes missing SQLite records. Changing the model can trigger re-embedding. Run a single API worker.
3. **Compare retrieval methods.** Candidate lists from Chroma and BM25 are combined with reciprocal rank fusion. The reranker weights uncommon query terms and combines sentence coverage with passage coverage. BM25 scans the corpus per request, which suits small libraries. Follow-ups with pronouns can include the previous question.
4. **Check the evidence.** The app screens for common instruction patterns, separates system instructions from serialized passage data and only accepts generated claims with an existing source number and a verbatim quote. These checks cannot establish entailment or block every injection. Check citations before relying on an answer.
5. **Measure each turn.** Chat history includes input and output tokens reported by the provider and elapsed milliseconds for retrieval and answering. Estimated cost uses optional input and output USD rates per million tokens. Unpriced paid usage returns null. Estimates exclude discounts, retries and embedding costs.

## Semantic and generative modes

Install CPU Sentence Transformers and run the API with MiniLM. The first use downloads model weights. A local model directory also works.

```sh
uv sync --locked --extra ml
EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2 .venv/bin/uvicorn app.main:app
```

Use the installed executables after installing extras. A plain `uv sync` removes unselected extras.

For CPU generation without a paid key, use the ML extra and run this command in place of the API command above.

```sh
LLM_PROVIDER=flan EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2 .venv/bin/uvicorn app.main:app
```

The first supported factual question downloads `google/flan-t5-small` unless `LLM_MODEL` points to local weights. Prompts are truncated to 512 tokens. FLAN receives selected evidence sentences and must return a span contained in its cited sentence. If the model is unavailable or the span fails validation, the app returns the verified excerpts and records `extractive_fallback` in `trace.mode`. Greetings and procedure excerpts bypass generation. Test real inference with `RUN_GENERATION=1 .venv/bin/pytest -q tests/test_generation.py`.

For hosted answers, export these variables in the API process before launch. Use your shell or secret manager for credentials. Native startup reads the environment directly.

| Variable | Value |
| --- | --- |
| LLM_PROVIDER | local (default), flan, openai or anthropic |
| LLM_MODEL | Provider model ID supporting Chat Completions JSON output or Anthropic Messages |
| OPENAI_API_KEY or ANTHROPIC_API_KEY | Key for the selected provider |
| INPUT_USD_PER_MILLION and OUTPUT_USD_PER_MILLION | Optional numeric rates for the selected model |

Hosted generation sends the expanded question and retrieved text to the selected provider. Use public or synthetic documents only. The UI reads `API_URL` and defaults to localhost port 8000.

## Evaluation

```sh
uv sync --locked --all-extras
.venv/bin/pytest -q
.venv/bin/python evaluate.py --offline-ragas --check
.venv/bin/python evaluate.py --vector-only --no-rerank
EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2 .venv/bin/python evaluate.py --offline-ragas
```

The [development set](evaluate.py) includes ten synthetic documents, twenty answerable questions and five unsupported or adversarial prompts. The runs below used local extractive answers with hybrid retrieval and reranking. We used this set to tune the answer selector, so these scores measure regression behavior on known cases.

| Metric | Hashed words | MiniLM |
| --- | --- | --- |
| Expected document in top three | 20/20 | 20/20 |
| Expected keyword in answer and expected source quote | 19/20 | 20/20 |
| Unsupported prompts declined | 5/5 | 5/5 |
| RAGAS document ID precision | 0.683 | 0.533 |
| RAGAS document ID recall | 1.000 | 1.000 |

**What changed?** Both modes found Vega for “Which month is the liftoff of Vega?” Only the semantic fallback connected “liftoff” to “launches.” MiniLM also brought in more irrelevant documents, lowering precision. Matching verb forms such as “required” and “requires” increased the number of retrieved documents, reducing precision from 0.708 to 0.683 for hashed words and from 0.558 to 0.533 for MiniLM. Turning off both BM25 and reranking left the lexical hit and answer counts unchanged. [Read the failure analysis](docs/engineering.md#evaluation-lesson).

Offline RAGAS compares unique retrieved filenames with a single expected filename for each answerable question. These metrics do not assess generated answer faithfulness. CI checks that all expected documents are retrieved, at most one answer misses its expected keyword and quote, and every unsupported case is declined. ML and evaluation tests run in the optional integration job. The real FLAN-T5 smoke test is a separate manual workflow.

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

Compose binds the API and UI to localhost and preserves the library in a named volume. Set `ML=true` and `EMBED_MODEL` before building to include semantic search. Use `ML=true` with `LLM_PROVIDER=flan` for CPU generation. GitHub Actions runs tests, the synthetic benchmark and a Compose health check on pushes and pull requests.

## Operating limits

- Intended for a trusted local user. Access is open by default on localhost. The optional shared token does not provide per-user isolation or automatic retention. Session IDs select history and provide no access control. Avoid exposing these services publicly.
- Supports UTF-8 text, DOCX body paragraphs and text PDFs. No OCR or DOCX tables. An unreadable document rejects the batch. The handler checks five files and 5 MiB per file after multipart parsing. Public deployment needs ingress limits and isolated parsing.
- Uploaded files are represented by extracted text. Modified content under the same filename creates another version. Deletion is logical. Inactive encoder collections reconcile stale vectors the next time they open. Backups and previously downloaded files are outside this process. To use a fresh library, launch the API with a new `DATA_DIR`.
