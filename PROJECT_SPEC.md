# Groundtruth: a RAG system built around measurement

> Working name. Rename freely.
> **Read this whole file before writing any code.** If anything here conflicts with a user instruction in chat, the user wins.

## 0. Who this is for and why it exists

Benson is a new-grad SWE (backend-leaning: Python, FastAPI, PostgreSQL, Docker, pytest, GitHub Actions). This project goes on his resume and he will be grilled on it in interviews. So:

- **He must understand and be able to defend every design choice.** Prefer boring, explicit code over clever abstractions. Explain non-obvious choices in `docs/decisions.md` (2-4 lines each: what, why, what the alternative was).
- **The point of the project is measurement**, not a flashy chatbot. A RAG app with no numbers is the generic version everyone has. The eval harness and the before/after results are the product.
- **Never fabricate results.** Every number in the README or resume bullet must come from a saved eval run in the repo. Placeholders like `X` stay placeholders until a real run replaces them.

## 1. What we're building

A question-answering service over a fixed document corpus:

1. **Ingest** documents, chunk them, embed the chunks, store in PostgreSQL (pgvector).
2. **Retrieve** relevant chunks for a question (vector search, then hybrid search, then reranking as separate experiments).
3. **Generate** an answer from only the retrieved chunks, with citations, or refuse if the chunks don't support an answer.
4. **Evaluate** every pipeline configuration against a hand-labeled test set and record the results.

### Corpus
Default: public WPI academic policy / catalog pages (Benson can verify answers himself). Alternative: the FastAPI docs (open license). Pick one corpus, 30-150 pages is plenty. Check the source's terms before scraping; downloading public PDFs is fine. Do not include anything private.

## 2. Hard rules for the agent

1. **Benson writes the eval set. You do not.** Do not generate questions or gold labels (it makes the eval circular and meaningless). You may build tooling that makes labeling faster (a CLI that shows a chunk and records a question + gold passage he types) and validators that check the file format.
2. **No LangChain / LlamaIndex** in the core pipeline. Hand-roll ingestion, retrieval, fusion, and generation so each step is explainable. Small, well-known libraries are fine (psycopg/SQLAlchemy, sentence-transformers, an LLM provider SDK, pytest).
3. **Check current docs and pin versions at install time.** Do not rely on memory for library APIs, model names, or pricing.
4. **Work in small steps.** Each step ends with tests passing and a short summary of what changed and why. Ask before adding a dependency not listed here.
5. **No secrets in the repo.** Use `.env` plus a committed `.env.example`.
6. **Keep the LLM provider behind a small interface** (`generate(question, passages) -> Answer`) so it can be swapped and mocked in tests.
7. **Stay in scope** (see section 9). Do not add features that aren't listed.

## 3. Architecture

```
groundtruth/
  app/
    api.py              # FastAPI: POST /ask, GET /health
    ingestion/          # fetch/clean, chunker, embedder, loader
    retrieval/          # vector.py, keyword.py, hybrid.py (RRF), rerank.py
    generation/         # prompt.py, provider.py (interface + one impl), parse.py
    config.py           # PipelineConfig dataclass (the thing experiments vary)
  evals/
    dataset/            # questions.jsonl (written by Benson)
    label_tool.py       # CLI helper for labeling
    metrics.py          # pure functions, unit tested
    judge.py            # LLM-as-judge for faithfulness/correctness
    run.py              # runs a config over the dataset, writes results/
    results/            # one JSON per run + a generated summary.md
  tests/
  docs/decisions.md
  docker-compose.yml    # postgres with pgvector + app
  README.md
```

### Data model (Postgres)
- `documents(id, source, title, url)`
- `index_configs(id, chunk_size, chunk_overlap, embedding_model)`, so experiments can coexist
- `chunks(id, document_id, index_config_id, ordinal, text, tsv tsvector, embedding vector(dim))`

### Pipeline config (what experiments change, one variable at a time)
`chunk_size`, `chunk_overlap`, `top_k`, `retrieval_mode` (`vector` | `hybrid`), `rerank` (bool), `embedding_model`, `llm_model`.

### API contract
`POST /ask {question, config?}` returns:
```json
{"answer": "...", "refused": false, "citations": ["chunk_id"],
 "retrieved": [{"chunk_id": "...", "score": 0.0, "text": "..."}],
 "timings_ms": {"retrieve": 0, "generate": 0}}
```
Add a per-IP rate limit and a daily LLM spend cap so the public demo can't run up a bill.

### Generation contract
The prompt must instruct: answer only from the provided passages, cite passage ids, and if the passages don't contain the answer, set `refused: true`. Require structured JSON output; parse defensively and count parse failures as a tracked metric.

## 4. Retrieval variants (each is one experiment)

1. **Baseline:** embed chunks and question with a small local embedding model (free, runs on CPU), cosine top-k via pgvector.
2. **Chunking sweep:** vary `chunk_size` and `chunk_overlap`.
3. **Hybrid:** Postgres full-text search (`tsvector`) plus vector results, fused with Reciprocal Rank Fusion.
4. **Rerank:** retrieve a wider top-N, rerank with a cross-encoder, keep top-k.

## 5. Evaluation design (the important part)

### Dataset (`evals/dataset/questions.jsonl`, written by Benson)
~60 questions minimum:
- ~45 **answerable**: each has a `gold_passage` (exact text span from the source that contains the answer), `gold_source`, and a short `reference_answer`
- ~15 **unanswerable**: the corpus does not contain the answer; correct behavior is to refuse
- Each row: `id, question, answerable, gold_source, gold_passage, reference_answer, split`
- Split into `dev` (~2/3, used for tuning) and `test` (~1/3, touched only for final reported numbers) to avoid overfitting.

Label by **source + passage text, not chunk id**, because chunk ids change whenever chunking changes. A retrieved chunk counts as a hit if it contains the gold passage (normalized-text match or overlap above a threshold; document the choice).

### Metrics (`evals/metrics.py`, pure functions with hand-computed unit tests)
- **Retrieval:** Recall@1/3/5, MRR (answerable questions only)
- **Refusal:** treat "refused" as the positive class on unanswerable questions; report precision, recall, F1, plus false-refusal rate on answerable questions
- **Faithfulness:** is every claim in the answer supported by the retrieved chunks? (LLM judge with a written rubric)
- **Correctness:** does the answer match the reference answer? (LLM judge with a rubric)
- **Judge validation:** Benson hand-labels ~25 answers; report judge-vs-human agreement. An unvalidated judge is not a result.
- **Ops:** latency p50/p95, tokens and cost per query, JSON parse-failure rate

### Run protocol
- Each run writes `results/<timestamp>_<config-hash>.json` containing the full config, git commit, per-question outputs, and metrics.
- `run.py --summarize` generates a comparison table (`results/summary.md`).
- Change one variable per run. Tune on `dev`; report final numbers on `test`.
- With ~60 questions, one question is ~1.5 percentage points. **Report counts alongside percentages** and don't claim wins smaller than a few questions.

### Failure analysis (required deliverable)
For the best and baseline configs, read the misses and categorize them (e.g. answer split across chunks, wrong chunk outranked, vocabulary mismatch, over-refusal). Put the categories and counts in the README. This mirrors the failure analysis that cut false positives 65% on his Intune project, and it's the part interviewers ask about.

## 6. Testing and CI

- `pytest` against real Postgres (pgvector image), not mocks, for retrieval and ingestion
- Unit tests: chunker (boundaries, overlap), RRF fusion, every metric function, the generation parser
- LLM provider mocked in unit tests
- GitHub Actions: lint, tests, and a **retrieval-only smoke eval** on a tiny fixture corpus (no LLM calls, no cost)

## 7. Milestones (timebox: 2-3 weeks, alongside job applications)

**Week 1: foundation and the eval set**
- [ ] Repo, docker-compose with pgvector, config, CI skeleton
- [ ] Ingest corpus, chunker, embeddings, baseline vector retrieval
- [ ] `label_tool.py`; Benson labels the dataset (start immediately, this is the slow part)
- [ ] Retrieval metrics + first baseline run

**Week 2: generation and experiments**
- [ ] Generation with citations and refusal; answer metrics; judge + judge validation
- [ ] Experiments: chunk sweep, hybrid, rerank (one variable each)

**Week 3: ship it**
- [ ] Failure analysis; README with results table
- [ ] Dockerfile, deploy a public demo with rate limit + spend cap; link repo
- [ ] **Stretch (only if on schedule):** deploy on AWS (EC2 + RDS Postgres with pgvector). This fills the gap that his resume lists AWS but no project shows it.

**If behind, cut in this order:** AWS stretch, reranking, UI. **Never cut:** the eval set, metrics, before/after results, failure analysis.

## 8. README must contain

- One-paragraph pitch, architecture diagram, how to run locally
- Results table (baseline vs. each variant, `test` split, with counts)
- Failure analysis with categories and counts
- Limitations (small eval set, single corpus, judge model bias)
- How to reproduce any number in the table

## 9. Out of scope

Auth, user accounts, multi-tenancy, agents/tool use, fine-tuning, streaming, fancy front-end. A minimal page that shows the answer and sources is optional.

## 10. Resume bullet (fill in only from real runs)

> Built a RAG question-answering system (FastAPI, PostgreSQL/pgvector) with a hand-labeled **N**-question evaluation harness; hybrid search and cross-encoder reranking raised Recall@5 from **X%** to **Y%** and cut unsupported answers from **A%** to **B%**, with a validated LLM judge (**Z%** agreement with human labels).

## 11. Addendum (decisions made after the first read)

- Repo: `groundtruth-rag`, public. README states: "Unofficial project, not affiliated with WPI."
- Corpus: public pages only. Commit the source manifest, fetch script, and deterministic normalizer code; `data/raw/` and `data/processed/` stay gitignored.
- Eval gold label format: each gold answer in `evals/dataset/questions.jsonl` includes `id`, `question`, `answerable`, `split` (`dev` | `test`), `category` (`single_fact`, `table_lookup`, `overlap_dup`, `ug_vs_grad`, `multi_passage` when `answerable=true`; `unanswerable_near_miss`, `unanswerable_out_of_scope` when `answerable=false`), `reference_answer` (non-empty, max 40 words, paraphrased rather than pasted from docs when `answerable=true`; empty `""` when `answerable=false`), `normalizer_version`, `gold_spans`, and `notes`. Each `gold_spans` entry is `(doc_id, char_start, char_end, text_hash, group)` against `data/processed/<doc_id>.txt` (`group` defaults to `0`; full passage text is NOT stored because the repo is public). Any normalizer change bumps the normalizer version and invalidates labels.
- Retrieval-hit rule: spans sharing the same `group` are ALL required (AND within a group, e.g., multi-passage synthesis), while different `group` values are alternatives (OR across groups, e.g., overlapping Registrar vs. CleanCatalog pages). A retrieval result counts as a hit iff every span of at least one `group` is covered by the retrieved chunks.
- No public hosted demo serving WPI text unless Benson gets written permission from WPI.
- Reproducibility: temperature 0, log the exact model name per run, cache LLM responses keyed by `(model, prompt)` so re-runs don't re-bill or change outputs.
- LLM provider and budget: LLM provider and spend cap must be chosen by Benson before any eval run (not chosen yet); check current pricing and estimate the cost of one full run plus the judge before getting approval.
- Judge bias: use a judge model from a different family than the generator where practical, and record which models were used.
- Eval ownership: never write eval questions, gold labels, or reference answers; Benson writes those himself.
- Resume discipline: every resume number must come from a saved eval run. List only tools actually used.
- Git: small logical commits, no pushes without approval, confirm git email before the first commit.
- Optional stretch (only after the core is done and on schedule): expose `/ask` as a small MCP tool server, only after the core is done. Only listed on the resume if built and explainable.