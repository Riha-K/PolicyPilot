# PolicyPilot

Python assistant for customer-experience policy questions on shipping, billing, returns, and support. It retrieves the relevant policy text and answers only from that context, in a Streamlit chat.

## What it does

1. Read `.md`, `.txt`, and `.pdf` files from `knowledge_base/`
2. Split them into overlapping chunks (soft cut at a paragraph or sentence, then 120-character overlap so a rule on the seam is not lost)
3. Embed the chunks with a local `sentence-transformers` model
4. Store the vectors in ChromaDB (`data/chroma/`, cosine)
5. For a question: run dense (embedding) search and BM25 keyword search, merge them with Reciprocal Rank Fusion, and ask the chat model to answer from the top passages
6. If the best match score is below `MIN_RETRIEVAL_SCORE` (0.25 cosine similarity, `1 -` Chroma distance), refuse instead of guessing
7. Show the source passages in the Streamlit UI

Chat model: local **Ollama** (`OLLAMA_BASE_URL`, `OLLAMA_MODEL`).

PolicyPilot does not fine-tune a chat model. It is retrieval plus a local Ollama model. Optional embedding work is in [`docs/TRAINING_GUIDE.md`](docs/TRAINING_GUIDE.md).

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
copy .env.example .env
```

Start Ollama and pull a model:

```powershell
ollama pull llama3.2
streamlit run app/streamlit_app.py
```

Streamlit: `http://localhost:8501`.

HTTP API (same pipeline):

```powershell
uvicorn app.api:app --reload --port 8000
```

Then `GET http://127.0.0.1:8000/health` and docs at `http://127.0.0.1:8000/docs`.

```powershell
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d "{\"question\": \"What is the return window for electronics?\"}"
```

Command list, deploy steps, and fixes: [`RUNBOOK.md`](RUNBOOK.md).

Use **Python 3.11 or 3.12** if `torch`, `chromadb`, or `sentence-transformers` fail on 3.13.

## Defaults

Every value below can be overridden in `.env` (see `app/config.py`).

| Setting | Default |
| --- | --- |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 700 / 120 characters |
| `TOP_K` | 4 retrieved chunks |
| `MIN_RETRIEVAL_SCORE` | 0.25 (refuse if best `1 -` cosine distance is below this) |
| `HYBRID_SEARCH` | `true` (BM25 + dense with RRF; `false` = dense only) |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` |
| `COLLECTION_NAME` | `policy_pilot` |
| `OLLAMA_MODEL` / `OLLAMA_BASE_URL` | `llama3.2` / `http://127.0.0.1:11434` |

## Tests

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest
```

The tests cover the BM25 keyword index, the chunking and overlap logic, and the config defaults. They use small stand-in data, so no models or vector store have to be running.

## Layout

```text
app/streamlit_app.py          # chat UI
app/api.py                    # FastAPI GET /health and POST /ask
app/rag/                     # chunk, embed, store, BM25, answer
tests/                       # unit tests
knowledge_base/              # sample policy docs
data/chroma/                 # local index, created at runtime
docs/ARCHITECTURE.md
docs/DATA_SOURCES.md
docs/TRAINING_GUIDE.md
```

## Example questions

- What is the standard shipping time for domestic orders?
- How do I request a refund for a duplicate charge?
- What is the return window for electronics?
- How can I contact support for a damaged package?

<!-- refreshed: 2026-11-26 -->
