# LangFlow — Architecture & AI-Engineering Rationale

This document records the design decisions behind LangFlow: what it optimizes for, why each
component was chosen, and how cost, latency, quality, and safety are managed.

---

## 1. AI objectives

| Objective | How LangFlow meets it |
| --- | --- |
| Answer questions over a private corpus | RAG — retrieve relevant passages, generate from them. |
| Minimize hallucination | Grounding prompt + mandatory citations + "insufficient context" escape hatch + schema validation. |
| Predictable, machine-usable output | `RAGAnswer` JSON schema enforced via structured outputs. |
| Run without vendor lock-in for retrieval | Offline embedder + swappable vector store; only generation needs Claude. |
| Controllable cost & latency | Adaptive thinking, prompt-cache-stable prompts, model fallback, tunable `top_k`. |

## 2. System architecture

```
                 ┌──────────── Ingestion ────────────┐
   raw text ──▶  chunk (overlap) ──▶ embed ──▶ VectorStore ──▶ store.json
                 └───────────────────────────────────┘

                 ┌──────────────── Query ────────────────────────────┐
   question ──▶  embed ──▶ dense search (over-fetch k·m)              │
                                     │                                 │
                                     ▼                                 │
                              BM25 rerank → top-k                      │
                                     │                                 │
                                     ▼                                 │
                     prompt assembly (source-tagged context)          │
                                     │                                 │
                                     ▼                                 │
                  Claude (adaptive thinking, structured output)       │
                                     │                                 │
                                     ▼                                 │
                   RAGAnswer  { answer, citations[], confidence,       │
                                used_context }                         │
                 └───────────────────────────────────────────────────┘
```

Each stage is a small module with a narrow interface, so any one can be replaced without
touching the others (e.g. swap the vector store for pgvector/FAISS, or the embedder for an
API model).

## 3. Retrieval design

- **Chunking** is sentence-aware with character-bounded packing and overlap. Overlap keeps a
  fact that spans a boundary retrievable from either side; sentence-awareness avoids cutting
  mid-thought. Oversized single segments are emitted whole rather than dropped — no data loss.
- **Hybrid retrieval.** Dense embeddings capture semantic similarity but can miss exact-term
  matches; BM25 rewards precise keyword overlap. LangFlow over-fetches `top_k × multiplier`
  dense candidates, then reranks with BM25 to `top_k`. This is a standard, cheap precision win
  and needs no second model.
- **Metadata & filtering.** Each chunk carries `source` and `chunk_index`, enabling
  source-scoped retrieval (`--source`) and human-meaningful citation IDs (`file.txt#3`).

## 4. Model selection

| Concern | Choice | Rationale |
| --- | --- | --- |
| Generation | **Claude Opus 4.8** (`claude-opus-4-8`) | Strongest reasoning and instruction-following for grounded, cited synthesis; 1M context; native structured outputs. Configurable via `LANGFLOW_MODEL`. |
| Fallback | **Claude Sonnet 5** | Retried automatically on overload/5xx — preserves availability at lower cost. |
| Embeddings (default) | **Hashing bag-of-words** | Zero-dependency, offline, deterministic, free. Makes the whole system runnable and testable with no keys; captures the lexical signal that dominates small corpora. |
| Embeddings (production) | **Voyage AI** (`voyage-3`) | Anthropic's recommended embedding provider; dense semantic vectors for larger/nuanced corpora. Opt in with `LANGFLOW_EMBEDDING_PROVIDER=voyage`. |

The pipeline depends only on the `Embedder` protocol and the vector-store surface, so upgrading
from the offline embedder to Voyage (or plugging in a different LLM tier) is a config change.

## 5. Prompt architecture

- **Versioned** (`PROMPT_VERSION`) so prompt changes are traceable and comparable.
- **Cache-stable**: prompt builders are pure functions with no timestamps/UUIDs, keeping the
  system-prompt prefix byte-identical across requests so prompt caching can amortize it.
- **Anti-hallucination by construction**: the system prompt forbids using prior knowledge,
  requires citations with verbatim quotes, and mandates an explicit "insufficient context"
  response instead of guessing.
- **Ordering**: context is placed before the question in the user turn (stable prefix first),
  which is both cache-friendly and better for grounding.

## 6. Structured output & validation

Answers are generated through the SDK's schema-constrained path (`messages.parse` with
`output_format=RAGAnswer`) and validated by Pydantic. The application always receives a typed
object — `answer`, `citations[]`, `confidence`, `used_context` — never free-form text it must
parse defensively. The schema deliberately avoids constraints that structured outputs don't
support (min/max length, patterns); qualitative steering lives in the prompt.

## 7. Cost & latency strategy

- **Adaptive thinking** — the model spends reasoning effort only where it helps, rather than a
  fixed budget; `effort` is tunable (`LANGFLOW_EFFORT`).
- **Prompt caching** — the frozen system prompt is a cacheable prefix; keeping it byte-stable
  lets repeated queries read it from cache (~0.1× input cost).
- **Retrieve less, better** — reranking lets a smaller `top_k` carry the same answer quality,
  cutting input tokens per query.
- **Streaming** — the chat path streams tokens for low perceived latency.
- **Model fallback** — availability is preserved without paying Opus rates during incidents.
- **Offline retrieval** — ingestion and search cost nothing; only generation hits the API.

## 8. Evaluation methodology

Recommended evaluation loop (the harness is intentionally out of scope for the starter, but the
seams are in place):

1. **Retrieval quality** — build a small set of `(question, relevant_source_ids)` pairs and
   measure recall@k / MRR against `pipeline.retrieve()`. This is fully offline.
2. **Faithfulness** — for each generated answer, check that every citation quote actually
   appears in the cited chunk (mechanical), and use an LLM-as-judge to score whether the answer
   is entailed by the retrieved context.
3. **Answerability calibration** — verify `used_context=false` fires on out-of-corpus questions
   (a targeted "should refuse" set).
4. **Regression** — pin `PROMPT_VERSION`; when it changes, re-run the above and diff scores.

## 9. Security & privacy

- Keys come from the environment only; never logged (config reporting shows presence, not
  value). `.env` is gitignored.
- The grounding + refusal contract limits both hallucination and prompt-injection impact: the
  model is told to answer only from tagged passages.
- Persistence is a local JSON file written atomically (temp-file + rename) so an interrupted
  write can't corrupt the store. For sensitive corpora, point `LANGFLOW_STORE_PATH` at
  encrypted storage.

## 10. Future improvements

- Pluggable production vector stores (pgvector, FAISS, Pinecone) behind the existing surface.
- Cross-encoder or LLM-based reranking as an optional higher-precision tier.
- Incremental/­upsert ingestion with content hashing to avoid duplicate chunks.
- A built-in evaluation CLI implementing the methodology above.
- Streaming structured output and citation highlighting in a web UI.
- Multi-tenant memory stores and per-source access control.
