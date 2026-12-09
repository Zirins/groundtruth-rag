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

### 6. Plain SQL schema init script (`app/db/schema.sql`) with `psycopg` instead of SQLAlchemy + Alembic
- **What:** Define `documents`, `index_configs`, and `chunks` (with `pgvector` and stored `tsvector`) in an idempotent `app/db/schema.sql` applied directly via `psycopg`.
- **Why:** The schema has only three tables; plain SQL makes pgvector operators (`<=>`), HNSW/GIN indexes, and generated `tsvector` columns explicit, readable, and easy to defend in interviews without ORM/migration boilerplate.
- **Alternative:** SQLAlchemy ORM + Alembic migrations, which adds abstraction overhead for a small, stable research schema.

### 7. Local open-source embedding model: `BAAI/bge-small-en-v1.5` (384-dim, MIT license)
- **What:** Pin `BAAI/bge-small-en-v1.5` via `sentence-transformers` (384 dimensions, cosine-normalized embeddings, BGE query prefix `"Represent this sentence for searching relevant passages: "`), auto-selecting CUDA when available and falling back to CPU otherwise.
- **Why:** `BAAI/bge-small-en-v1.5` (~33M parameters, ~130 MB) is a strong, well-benchmarked open-source English retrieval model on MTEB that runs completely locally with zero API spend, embeds ~1,000 chunks in seconds on CPU (and sub-second on GPU), and keeps pgvector storage compact at 384 dimensions. Pinning this exact model ID ensures every retrieval experiment is reproducible and never silently swaps embedding spaces.
- **Alternative:** Larger models (`BAAI/bge-base-en-v1.5` at 768-dim, slower on CPU) or hosted API embeddings (adds cost and sends corpus text off-machine).

### 8. Retrieval-hit span coverage rule (`span_overlap_threshold = 0.8`)
- **What:** A retrieved chunk covers a gold span if `doc_id` matches and the chunk either fully contains `[char_start, char_end)` or overlaps at least `span_overlap_threshold` (default `0.8`, configurable in `PipelineConfig`) of the span's character length; a query is a hit iff every span of at least one `group` is covered.
- **Why:** Strict 100% containment penalizes chunkers unfairly when a boundary clips a few trailing characters of a long gold span, while 80% overlap prevents false hits from tiny incidental overlaps.
- **Alternative:** Exact 100% containment only (too brittle across chunk boundary sweeps) or any >0 overlap (too permissive).

### 9. PostgreSQL `fulltext` (`websearch_to_tsquery` + `ts_rank_cd`) and `hybrid` RRF (`rrf_k=60`, `N=20`)
- **What:** Add `fulltext` search over `chunks.tsv` using `websearch_to_tsquery('english', query)` (AND semantics) with an `OR`-relaxed fallback via `plainto_tsquery` when fewer than `top_k` rows match, ranked by `ts_rank_cd`. Add `hybrid` mode fusing top-`hybrid_candidate_k` (default `20`) `dense` and `fulltext` results via Reciprocal Rank Fusion (`1 / (rrf_k + rank)`, default `rrf_k = 60`).
- **Why:** Named `fulltext` (not BM25) because `ts_rank_cd` computes cover density without corpus-level IDF or Okapi length saturation. The `OR` fallback prevents 0-hit failures on long natural-language questions where one word is phrased differently, while RRF combines incompatible score scales (cosine similarity vs. `ts_rank_cd`) cleanly without tuning weights.
- **Alternative:** Installing a separate BM25 extension (`pg_search`/ParadeDB) or linear score interpolation (sensitive to score scale drift).

### 10. Heading chunks at 1024/200 after four unwinnable dev misses
- **What:** On the dev set, heading/hybrid@5 (`658495141c0c`) and heading/dense@10 (`1dc6a663dc8f`) missed q009, q015, q018, and q020 with no legal hit: `chunk_size=512` cut single policy paragraphs, including the 782-character graduate standing paragraph in q020, so no chunk covered 80% of the gold span. q009 was a heading with no body stored as its own 36-character chunk. The heading chunker now attaches that kind of orphan heading to the following section. A second index, heading `chunk_size=1024` / `chunk_overlap=200` (`index_config_id=bc92967c7a05`, 745 chunks), was ingested beside the untouched 512/64 indexes (fixed 1,143 chunks, heading 1,293). The 80% overlap rule and `questions.jsonl` were not changed. Dev grid for that index only: dense, fulltext, and hybrid at k=3, 5, and 10.
- **Why:** Every previously unwinnable span is now fully inside some 1024 chunk. Measured heading Recall@k (18 answerable): dense 6/18, 6/18, 7/18 at 512 became 9/18, 9/18, 12/18 at 1024; MRR 0.2778/0.2778/0.2857 became 0.4352/0.4352/0.4569. Fulltext 4/18, 4/18, 6/18 became 5/18, 7/18, 8/18 (MRR 0.1204/0.1204/0.1345 to 0.2130/0.2407/0.2500). Hybrid 6/18, 7/18, 7/18 became 5/18, 8/18, 12/18 (MRR 0.2315/0.2426/0.2426 to 0.2778/0.3194/0.3484). q018 is rank 1 in every 1024 mode. q009 is rank 2 for dense and rank 7 for hybrid. q015 and q020 still miss at k=10: the span fits, and the retriever still does not return a complete gold group. Hybrid@3 lost q008 and q022 while gaining q018.
- **Alternative:** Lower the 80% threshold or edit the gold spans. That would make the old chunks look better without showing whether a larger chunk actually holds the paragraph. Re-ingest of heading 512/64 was also rejected: that index id does not encode the orphan-heading change, so a new ingest would delete the saved baseline.

### 11. Grounded generation with `gemini-3.8-flash` on heading dense@10
- **What:** `POST /ask` retrieves with the best dev config (heading, 1024/200, dense, k=10) and calls `gemini-3.8-flash` through `google-genai==3.8.0` at temperature 0. The response schema is `{abstained, answer, citations}`. The model is told to use only the retrieved chunks and to abstain when they do not explicitly answer. Responses are cached under gitignored `.llm_cache/` by model, temperature, thinking level, and prompt. A process stops at `MAX_LLM_CALLS` (default 50) before another live call. Thinking level is `LOW` because this model rejects `minimal`, and output price includes thinking tokens.
- **Why:** Heading dense@10 was the strongest dev retriever (12/18 recall, MRR 0.4569). Paid price on 2026-12-09 is $0.75 per 1M input tokens and $3.75 per 1M output tokens through 2026-12-31. Thirty-one dev questions at roughly 4k input tokens and a short answer are about $0.15, under the $1 daily cap. The free tier for this model is 20 generate requests per day, so one 31-question run needs billing or a second day using the disk cache. Cache hits cost no further calls. The exact requested model id and any `model_version` returned by the API are stored on the run. A 429 is not retried, because the API counts those attempts toward the daily free-tier cap.
- **Alternative:** Leave generation on `client.interactions` only. `generate_content` with `response_json_schema` is still the documented structured-output path in google-genai 3.8.0 and stays fully supported. Loosening abstention into a free-form reply was rejected because the eval needs a deterministic abstained flag.

---

## Requirements for later steps

- **Temperature 0:** All LLM calls (generation and LLM-as-judge) must use `temperature=0`.
- **Exact model logging:** Every eval and API run must log the exact model identifier string returned/used alongside the full `PipelineConfig` and git commit SHA.
- **LLM response caching:** Cache LLM responses locally (keyed by `(model, prompt)` / temperature) so re-running an experiment does not re-bill or change outputs.
- **Provider & spend cap approval:** Before any paid LLM eval run, check current pricing, estimate cost for a full run + judge, and get Benson's approval for the provider and spend cap.
- **Judge independence:** Where practical, use a different model family for the LLM judge than for the generator, and record both models in run outputs.
