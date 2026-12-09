# How `groundtruth-rag` Works

A plain-English guide to every stage of the system, why each piece is built the way it is, and how to read and defend the evaluation results.

---

## 1. End-to-End Pipeline

1. **Fetch (`scripts/fetch_corpus.py`):** Downloads 76 approved public WPI 2026–27 catalog, Registrar, and conduct pages/PDFs into `data/raw/` (gitignored), honoring `robots.txt` at 1 request/sec and saving per-file copyright/source metadata.
2. **Normalize (`app/ingestion/normalize.py`, `scripts/normalize_corpus.py`):** Deterministically converts raw HTML/PDF files into clean UTF-8 plain text in `data/processed/<doc_id>.txt` (gitignored), stripping nav/footer/dead-link boilerplate, unwrapping PDF paragraphs, and formatting tables as pipe-delimited rows. Every file's SHA-256 hash and `normalizer_version` (`1.0.1`) are recorded in `data/manifest.json`.
3. **Chunk (`app/ingestion/chunker.py`):** Splits each normalized doc into chunks while preserving exact `[char_start, char_end)` character offsets into `data/processed/<doc_id>.txt`, so `doc_text[char_start:char_end] == chunk.text` always holds.
4. **Embed & Index (`app/ingestion/embedder.py`, `app/ingestion/loader.py`, `scripts/ingest_corpus.py`):** Embeds every chunk locally with `BAAI/bge-small-en-v1.5` (384 dims) and writes `documents`, `index_configs`, and `chunks` (with both a `pgvector` HNSW cosine index and a stored PostgreSQL `tsvector` GIN index) into PostgreSQL. Multiple chunker configs coexist side by side via `index_config_id`.
5. **Retrieve (`app/retrieval/`):** Given a question and a `PipelineConfig`, retrieves the top-`k` chunks using `dense`, `fulltext`, or `hybrid` (RRF) search, returning chunks with exact character offsets and scores.
6. **Evaluate (`evals/metrics.py`, `scripts/eval_retrieval.py`, `scripts/run_experiments.py`, `scripts/summarize_runs.py`):** Runs retrieval over Benson's hand-labeled `evals/dataset/questions.jsonl`, scores Recall@k, MRR, per-category metrics, and mean top-1 scores (answerable vs. unanswerable), and saves reproducible JSON run artifacts in `evals/results/`.

---

## 2. Fixed vs. Heading-Aware Chunkers

Both chunkers are hand-rolled and controlled by `PipelineConfig` (`chunk_size`, `chunk_overlap`):

- **`fixed` (`chunk_fixed`):** Slides a fixed character window (`512` chars, `64` char overlap) across the document, snapping to the nearest word/newline boundary in the last 20% of the window so words aren't chopped in half.
  - *Tradeoff:* Predictable chunk sizes and fewer total chunks (`1,143` across the 76 docs), but can split right across a policy heading and its body or mix two unrelated sections into one chunk.
- **`heading` (`chunk_heading`):** Splits first on Markdown headings (`#`–`######`). A heading with no body is attached to the following section. Short sections stay one chunk; longer ones fall back to `chunk_fixed`.
  - *Tradeoff:* Keeps a heading with the rule under it and avoids mixing adjacent sections. Brief sections can still be short. The saved 512/64 heading index has 1,293 chunks and was built before orphan headings were attached. The 1024/200 heading index has 745 chunks.

---

## 3. Why `BAAI/bge-small-en-v1.5`?

- **Local & private:** Runs completely on your machine (auto-detects CUDA GPU, falls back to CPU) with zero API spend and no corpus text leaving localhost.
- **Fast & compact:** ~33M parameters (~130 MB weights) producing 384-dim cosine-normalized vectors, so indexing all ~1,200 chunks takes ~18–20 seconds and pgvector storage stays small.
- **Strong baseline quality:** Well-benchmarked open-source English retrieval model (MIT license) that uses the recommended BGE query prefix (`"Represent this sentence for searching relevant passages: "`) for asymmetric query-to-passage matching.
- **Pinned:** The exact model ID is pinned in `PipelineConfig` and recorded in every `index_configs` row and run JSON so experiments are never silently mixed across models.

---

## 4. Retrieval Metrics: Recall@k, MRR, and the Group Rule

- **Span coverage:** Instead of matching by fragile chunk IDs (which change whenever chunking changes), gold answers are stored as `(doc_id, char_start, char_end, text_hash, group)` offsets into the frozen normalized text. A retrieved chunk **covers** a gold span if `doc_id` matches and the chunk either fully contains `[char_start, char_end)` or overlaps at least `span_overlap_threshold` (default `0.8`, i.e., 80%) of the span's length.
- **Group rule (AND within a group, OR across groups):**
  - Spans sharing the same `group` integer are **all required** (e.g., `multi_passage` questions where two facts from different paragraphs are both needed).
  - Different `group` integers are **alternatives** (e.g., `overlap_dup` questions where either the Registrar page or the CleanCatalog page answers the question).
  - A retrieved list is a **hit** iff every span of at least one `group` is covered.
- **Recall@k:** Fraction of *answerable* questions where the top-`k` chunks achieve a hit. Always reported with counts (`hits/total`), because on a ~60-question set one question is ~1.5 percentage points.
- **MRR (Mean Reciprocal Rank):** Average of `1 / first_hit_rank` over answerable questions (`0` if missed). Rewards putting the right chunk at rank 1 instead of rank 5.
- **Unanswerable questions & Top-1 score:** Unanswerable questions have no hit metric (there is no gold span to retrieve). Instead, we track the **mean top-1 retrieval score** separately for answerable vs. unanswerable questions so you can see whether retrieval scores separate answerable from unanswerable queries (useful later for abstention thresholds).

---

## 5. `fulltext` Search and `hybrid` (RRF)

- **`fulltext` (PostgreSQL `tsvector` + `ts_rank_cd`):**
  - Every chunk has a stored `tsv` column (`to_tsvector('english', text)`) with English Snowball stemming and stopword removal, indexed with GIN.
  - Queries are built with `websearch_to_tsquery('english', query)` (safe for natural-language punctuation/quotes, uses `AND` semantics). If fewer than `top_k` rows match (common when a user phrases one word differently from the policy), it supplements with an `OR`-relaxed `plainto_tsquery` ranked by `ts_rank_cd`.
  - **Why it is named `fulltext`, not BM25:** PostgreSQL's `ts_rank_cd` measures cover density (how close matching lexemes appear in a chunk) without corpus-wide inverse document frequency (IDF) or Okapi length saturation. Calling it BM25 would be inaccurate.
  - **Tokenization quirks:** English stemming maps plurals/tenses (`grading` → `grade`), stopwords (`the`, `of`, `in`) are dropped, and exact codes like `CS 1101` or `FERPA` match directly where dense embeddings sometimes blur course numbers.
- **`hybrid` (Reciprocal Rank Fusion):**
  - Fetches the top `hybrid_candidate_k` (default `20`) candidates from `dense` and the top `20` from `fulltext`, then fuses them by rank:
    $$\text{RRF}(d) = \sum_{r \in \{\text{dense}, \text{fulltext}\}} \frac{1}{\text{rrf\_k} + \text{rank}_r(d)}$$
    with default `rrf_k = 60`, keeping the top `k`.
  - RRF needs no score normalization (cosine similarity and `ts_rank_cd` live on completely different scales) and naturally boosts chunks that rank well in *both* semantic and exact-keyword search.

---

## 6. How to Read a Run JSON (`evals/results/<timestamp>_<config_hash>.json`)

Each saved run is self-contained and reproducible:
- **Provenance:** `timestamp`, `git_commit`, `split` (`dev` or `test`), `dataset_hash` (SHA-256 of `questions.jsonl`), `normalizer_version`, `config_hash`, `index_config_id`.
- **Config:** Full `PipelineConfig` (`chunker`, `chunk_size`, `chunk_overlap`, `retrieval_mode`, `top_k`, `rrf_k`, `hybrid_candidate_k`, `embedding_model`, `span_overlap_threshold`).
- **Metrics:** `answerable_count`, `unanswerable_count`, `recall` (`hits`, `total`, `rate` per `k`), `mrr`, `top1_score` (`answerable` vs. `unanswerable` with `n` and `mean`), and `by_category` (per-category breakdown with `n`).
- **Per-question `results`:** Question `id`, `answerable`, `category`, `top1_score`, `first_hit_rank`, and retrieved chunk IDs, offsets, and scores (no raw WPI passage text stored).

---

## 7. How the Eval Set Stays Honest

1. **Human-authored only:** Benson writes every question, reference answer, and gold span via the local labeling tool (`scripts/label_tool.py`); the agent never writes eval questions or labels.
2. **Frozen corpus (`corpus-v1`) + normalizer version lock:** Every label stores `normalizer_version` and SHA-256 hashes of normalized slices. Any normalizer output change bumps the version and `scripts/validate_gold.py` fails loudly until labels are re-verified.
3. **Offsets instead of raw text:** Storing `(doc_id, char_start, char_end, text_hash, group)` keeps copyrighted WPI text out of the public repo and decouples labels from chunk IDs.
4. **Sealed `test` split:** Both `scripts/eval_retrieval.py` and `scripts/run_experiments.py` default to `dev` and refuse to run on `test` unless `--allow-test` is passed explicitly.
5. **No fabricated numbers:** `scripts/summarize_runs.py` reads only real saved runs in `evals/results/` and refuses to emit placeholder metrics.
