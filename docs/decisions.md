# Architecture and Engineering Decisions

## Decisions

### 1. PostgreSQL + pgvector (`pgvector/pgvector:1.0.0-pg17`) as the single store
- **What:** Store documents, index configurations, text chunks, `tsvector` full-text columns, and vector embeddings in one PostgreSQL database with `pgvector`.
- **Why:** Keeps vector search and keyword search (`tsvector`) in one transactional store with zero extra infrastructure to deploy or sync.
- **Alternative:** A dedicated vector DB (Qdrant/Chroma) alongside Postgres, which adds sync complexity and a second service to operate.

### 2. Hand-rolled ingestion, retrieval, fusion, and generation (no LangChain / LlamaIndex)
- **What:** Implement chunking, pgvector queries, Reciprocal Rank Fusion, prompting, and JSON parsing directly in small Python modules.
- **Why:** Makes every retrieval/scoring step transparent, testable, and easy to explain and defend in technical interviews.
- **Alternative:** Framework abstractions (`LangChain`/`LlamaIndex`), which obscure prompt/retrieval behavior and add heavy dependencies.

### 3. Deterministic raw-to-text normalization (`data/processed/<doc_id>.txt`) before chunking
- **What:** Convert raw HTML/PDF captures in `data/raw/` into normalized UTF-8 text files via a versioned, deterministic normalizer before any chunking or labeling.
- **Why:** Ensures character offsets remain stable across runs and removes navigation/footer boilerplate so retrieval isn't polluted.
- **Alternative:** Chunking directly from raw HTML/PDF on the fly, which breaks character-offset gold labels whenever extraction tweaks occur.

### 4. Multi-target offset gold labels instead of raw passage text or chunk IDs
- **What:** Store each eval gold answer as a list of `(doc_id, char_start, char_end, text_hash)` entries against normalized text, bumping the normalizer version when normalization changes.
- **Why:** Chunk IDs change across chunking experiments, registrar and CleanCatalog pages overlap on the same rules, and storing offsets/hashes avoids republishing WPI text in a public repo.
- **Alternative:** Storing full passage strings or chunk IDs directly in `questions.jsonl`.

### 5. Pin corpus to the 2026–27 academic year plus standing policies
- **What:** Collect public 2026–27 WPI catalog/conduct documents and active standing Registrar/Integrity policies, excluding older catalog years and login-gated pages.
- **Why:** Prevents contradictory answers caused by mixing policy rules across academic years.
- **Alternative:** Scraping all archived catalogs and pages regardless of year.

---

## Requirements for later steps

- **Temperature 0:** All LLM calls (generation and LLM-as-judge) must use `temperature=0`.
- **Exact model logging:** Every eval and API run must log the exact model identifier string returned/used alongside the full `PipelineConfig` and git commit SHA.
- **LLM response caching:** Cache LLM responses locally (keyed by `(model, prompt)` / temperature) so re-running an experiment does not re-bill or change outputs.
- **Provider & spend cap approval:** Before any paid LLM eval run, check current pricing, estimate cost for a full run + judge, and get Benson's approval for the provider and spend cap.
- **Judge independence:** Where practical, use a different model family for the LLM judge than for the generator, and record both models in run outputs.
