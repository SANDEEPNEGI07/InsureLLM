# Insurellm RAG Assistant

A FastAPI application that answers questions about Insurellm using Markdown documents. Chroma retrieves relevant passages, and Ollama runs Qwen 2.5 3B to answer using those passages and the conversation history.

## Run locally

Install Python 3.12 and uv, and start Ollama. Run these commands from the repository root.

```powershell
uv sync
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

Build the local search index and start the server. Ollama runs chat and embeddings locally with the default settings. Copy `.env.example` to `.env` if you need to override the defaults.

```powershell
uv run rag-ingest
uv run --no-sync python -m uvicorn rag.api:app
```

Open the [chat page](http://127.0.0.1:8000/) or the [interactive API docs](http://127.0.0.1:8000/docs). Rerun ingestion after changing the Markdown documents or switching embedding models.

## API

- `GET /health` checks whether the API process is responding.
- `POST /chat` accepts a question and an optional history of `user` and `assistant` messages. It returns the answer and retrieved passages with source paths.

```json
{
  "question": "What does Insurellm offer?",
  "history": []
}
```

## Project layout

```text
src/rag/
  api.py          FastAPI routes and server entry point
  chat.html       Browser chat and retrieved passages
  config.py      Model and local path settings
  schemas.py     API request and response types
  service.py     Retrieval and answer generation
  ingest.py      Markdown indexing
src/evaluation/  Sample questions, metrics, and dashboard
Tests/           Full local evaluation dataset, when present
knowledge-base/  Markdown source documents
notebooks/       Original experiment notebook
```

## Evaluation

The evaluator uses the bundled sample questions by default. If present, `Tests/tests.local.jsonl` takes precedence. The original local dataset includes personnel and contract questions and needs the full local corpus for comparable scores. Run `uv run eval` for the first question or pass a zero-based row number.

On Windows, use the server command above to keep the `rag.exe` launcher free during dependency sync. If a server is already running via `uv run rag`, stop it before syncing.

```powershell
uv sync --extra evaluation
uv run --no-sync eval 1
uv run --no-sync python -m evaluation.dashboard
```

## Repository and local data

`.env`, `vector_db/`, the full local evaluation dataset, and the local employee and contract directories are ignored by Git. Review the included Markdown and notebook for publication rights and sensitive content before making the repository public. Run the exploratory notebook with the repository root as its working directory.

The server binds to localhost. The chat API returns source passages, so use documents you intend API callers to read.
