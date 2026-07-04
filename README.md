# LangFlow

A production-oriented **Retrieval-Augmented Generation (RAG)** pipeline built on **Claude**.

LangFlow ingests your documents, retrieves the passages relevant to a question using a hybrid
of dense (embedding) and lexical (BM25) search, and has Claude generate a **structured, cited,
schema-validated answer** that is grounded in — and only in — your documents.

It is designed to be modular, cheap to run, and safe: retrieval and ingestion work fully
offline with **no API key**, and answer generation degrades gracefully when a key is absent.

```
ingest:  text → chunk → embed → vector store (persisted to disk)
query:   question → embed → dense retrieve → BM25 rerank → prompt → Claude → RAGAnswer
```

---

## Quick start

```bash
# 1. Install
python -m pip install -e '.[dev]'

# 2. (Optional) configure credentials for answer generation
cp .env.example .env      # then set ANTHROPIC_API_KEY

# 3. Ingest documents
langflow ingest examples/sample_docs

# 4. Ask a question
langflow query "How does reranking improve retrieval precision?"

# 5. Or chat interactively (requires ANTHROPIC_API_KEY)
langflow chat
```

Without an API key, `ingest`, `query --no-generate`, and `info` still work — you get the
retrieved passages, just not a generated answer.

## CLI

| Command | Purpose |
| --- | --- |
| `langflow ingest <path> [--pattern '*.txt']` | Chunk, embed, and store a file or directory. |
| `langflow query "<question>" [--source f.txt] [--no-generate]` | One-shot RAG answer. |
| `langflow chat` | Interactive, streaming, context-grounded conversation. |
| `langflow info` | Show effective (secret-redacted) config and store status. |

## Library usage

```python
from langflow_rag import RAGPipeline

pipe = RAGPipeline()
pipe.ingest_text(open("handbook.txt").read(), source="handbook.txt")
pipe.persist()

result = pipe.query("What is the refund policy?")
if result.answer:
    print(result.answer.answer)          # the grounded answer text
    print(result.answer.confidence)      # high | medium | low
    for c in result.answer.citations:    # source-tagged supporting quotes
        print(c.source_id, c.quote)
```

## Configuration

Everything is configured via environment variables (prefix `LANGFLOW_`) or a `.env` file; see
[`.env.example`](.env.example) and `langflow info`. Highlights:

| Variable | Default | Notes |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | — | Enables answer generation. Read directly by the SDK. |
| `LANGFLOW_MODEL` | `claude-opus-4-8` | Primary generation model. |
| `LANGFLOW_EMBEDDING_PROVIDER` | `hash` | `hash` (offline, zero-dep) or `voyage` (dense, needs key). |
| `LANGFLOW_TOP_K` | `5` | Passages fed to the model. |
| `LANGFLOW_RERANK` | `true` | BM25 reranking over the dense shortlist. |
| `LANGFLOW_STORE_PATH` | `.langflow/store.json` | Persisted vector store. |

## Security

- API keys are read from the environment only — never hardcoded, never logged (`info`
  reports a boolean presence flag, not the value).
- Answers are constrained to a JSON schema and instructed to refuse when context is
  insufficient, reducing hallucination and prompt-injection blast radius.

## Testing

```bash
python -m pytest
```

The suite runs fully offline (18 tests): chunking, embeddings, the vector store (including
persistence and dimension-mismatch guards), and the end-to-end pipeline with a stubbed model.

## Architecture & AI-engineering rationale

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full design: AI objectives, model
and embedding selection rationale, cost/latency strategy, the evaluation approach, and future
improvements.

## Project layout

```
src/langflow_rag/
  config.py       Settings (pydantic-settings), secret handling
  chunking.py     Sentence-aware, overlapping chunker
  embeddings.py   Pluggable embedders: HashingEmbedder (offline) | VoyageEmbedder
  vectorstore.py  numpy cosine store with atomic JSON persistence
  rerank.py       BM25 lexical reranker (hybrid retrieval)
  prompts.py      Versioned, cache-stable prompt architecture
  schemas.py      Pydantic contract for structured output (RAGAnswer, Citation)
  memory.py       Token-budgeted conversation memory
  llm.py          Claude wrapper: structured output, streaming, retries, model fallback
  pipeline.py     Orchestration (ingest / retrieve / query / chat)
  cli.py          Command-line interface
```

## License

MIT
