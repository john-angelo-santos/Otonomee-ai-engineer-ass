# Decisions

## Assumptions

- **Users are customers** asking natural-language questions, so answers should be concise and friendly — not overly technical.
- **"Grounded"** means every claim in the answer must come directly from a retrieved policy chunk. The model should not draw on its own prior knowledge to fill gaps.
- **Strict refusal is better than hallucination**: if the top retrieved chunk's cosine similarity is below a threshold (0.35), the request is declined before the LLM is even called. An empty `sources` list is the authoritative signal that the answer is out-of-KB.
- An in-memory vector index is appropriate — six short documents do not need external infrastructure, and the brief says so explicitly.

## What I built and prioritised

1. **Paragraph-level chunking** — each document is split on blank lines with heading lines stripped. At this document size it's nearly equivalent to full-doc retrieval, but it gives finer citation granularity and would scale better if the KB grew.
2. **Startup embedding** — all chunks are embedded once when the Flask process starts and stored as plain Python lists. `numpy` cosine similarity is fast enough for a KB of this size.
3. **Similarity threshold gate** — the threshold (`0.35`, overridable via `SIMILARITY_THRESHOLD` env var) rejects questions before calling the chat model, keeping cost low and making the guardrail explicit and testable.
4. **System-prompt grounding** — the LLM is instructed to answer only from the provided context and to use a known decline phrase if the context is insufficient. The app checks for that phrase as a secondary guardrail.
5. **Lazy header construction in `llm.py`** — moved `_HEADERS` into a function so the API key is read at call time, after `load_dotenv()` runs in `app.py`. The original module-level dict was built before the key was available.

## What I cut, and why

- **Top-k retrieval + reranking**: one best-match chunk is sufficient for a six-document KB. At scale I'd retrieve the top 3 and rerank with a cross-encoder.
- **Persistent vector store** (Chroma, Pinecone, etc.): out of scope for an in-memory prototype.
- **Overlap/sliding-window chunking**: not needed when each article fits comfortably in one or two paragraphs.
- **Auth, rate limiting, streaming**: not in the brief and would dilute focus within the timebox.
- **Caching embeddings to disk**: embedding six chunks is negligible; not worth the added complexity.

## How I'd know it works

- The smoke test passes all three checks: `/health`, grounded answer with source, and out-of-KB decline with empty sources.
- Manual spot-checks across all six policy articles — each article's key facts should be answerable with the correct source file cited.
- Guardrail checks: questions clearly outside the KB (e.g. "Do you offer a student discount?", "What's your phone number?") must consistently return `"sources": []`.
- Logging the similarity score for each request lets me verify the threshold cleanly separates in-KB from out-of-KB questions.

## With more time / to take it to production

- **Sliding-window chunking with overlap** so answers that span two paragraphs are not missed.
- **Top-k + cross-encoder reranking**: retrieve top 3 chunks, rerank, pass the best 1–2 as context.
- **Persistent vector store**: embed once, persist to Chroma (local) or Pinecone/Weaviate (managed) so startup is instant and re-indexing is event-driven when the KB changes.
- **Labelled evaluation set**: a small set of Q&A pairs to measure retrieval precision/recall and guardrail accuracy automatically — so threshold tuning is data-driven, not intuition.
- **Observability**: log question, retrieved source, similarity score, and answer per request; alert on high decline rates or latency spikes.
- **Multi-tenant namespacing**: separate KB index per client so one customer's documents cannot bleed into another's answers.
- **Cost tracking**: log token usage per request to control spend as volume grows.
