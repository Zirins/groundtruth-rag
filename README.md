# groundtruth-rag

Groundtruth answers questions over **76 public WPI policy documents** from the 2026–27 catalog year. The manifest pins each page, and a versioned normalizer (`1.0.1`) freezes the text before anything is chunked or labeled. Ingest, chunking, search, and generation are hand-rolled. There is no LangChain or LlamaIndex.

FastAPI serves `POST /ask` and `GET /health`. Chunks live in PostgreSQL with pgvector. Questions and chunks are embedded locally with `BAAI/bge-small-en-v1.5` (384 dimensions). The answer step calls `gemini-3.8-flash` at temperature 0. The model may use only the retrieved chunks, must cite `doc_id`s from that list, and sets `abstained: true` when those chunks do not explicitly answer. The dev eval set is 31 hand-labeled questions (18 answerable, 13 unanswerable). Gold labels are character offsets into the normalized text, not chunk ids.

Unofficial project, not affiliated with WPI.

## Retrieval result

Best measured config on the **dev** split: heading chunks, dense search, k=10. Enlarging the heading window from 512 characters (64 overlap) to 1,024 characters (200 overlap) raised Recall@10 from **38.9% to 66.7%** (7/18 to 12/18) and MRR from **0.2857 to 0.4569**. Counts are out of 18 answerable questions. One question is about 5.6 points, so the gain is five questions, not a fraction of a point. Saved runs: `1dc6a663dc8f` and `360519a269df`.

| Heading config | Recall@10 | MRR |
|---|---:|---:|
| 512 / 64 | 7/18 (38.9%) | 0.2857 |
| 1,024 / 200 | 12/18 (66.7%) | 0.4569 |

The same dev grid, still heading chunks only:

| Mode | k | 512/64 Recall@k | 512/64 MRR | 1,024/200 Recall@k | 1,024/200 MRR |
|---|---:|---:|---:|---:|---:|
| dense | 3 | 6/18 (33.3%) | 0.2778 | 9/18 (50.0%) | 0.4352 |
| dense | 5 | 6/18 (33.3%) | 0.2778 | 9/18 (50.0%) | 0.4352 |
| dense | 10 | 7/18 (38.9%) | 0.2857 | 12/18 (66.7%) | 0.4569 |
| fulltext | 3 | 4/18 (22.2%) | 0.1204 | 5/18 (27.8%) | 0.2130 |
| fulltext | 5 | 4/18 (22.2%) | 0.1204 | 7/18 (38.9%) | 0.2407 |
| fulltext | 10 | 6/18 (33.3%) | 0.1345 | 8/18 (44.4%) | 0.2500 |
| hybrid | 3 | 6/18 (33.3%) | 0.2315 | 5/18 (27.8%) | 0.2778 |
| hybrid | 5 | 7/18 (38.9%) | 0.2426 | 8/18 (44.4%) | 0.3194 |
| hybrid | 10 | 7/18 (38.9%) | 0.2426 | 12/18 (66.7%) | 0.3484 |

Hybrid at k=3 is the one drop (6/18 to 5/18). Its MRR still rose. These numbers are dev-split tuning results. The held-out test split has not been scored.

### What the misses were

- Four gold spans (`q009`, `q015`, `q018`, `q020`) were unwinnable at 512 characters. A hit requires one chunk to cover at least 80% of the span, and the chunk boundary cut the paragraph, including a 782-character graduate standing rule. Moving heading chunks to 1,024 characters, and attaching a heading that has no body to the following section, put every one of those spans inside a single chunk. The 80% rule was not loosened, and the gold file was not edited.
- After that change, heading dense@10 picks up five answerable questions (7/18 to 12/18). `q018` is rank 1 and `q009` is rank 2. `q015` and `q020` still miss at k=10: the paragraph now fits, and the retriever still does not return a complete gold group.
- On the 512 heading dense@10 run, mean top-1 cosine is **0.780** for answerable questions, **0.732** for near misses, and **0.615** for out-of-scope questions. Near misses sit next to real answers, so a similarity cutoff alone does not decide abstention.

## Quickstart

From the repo root, with Docker running:

```powershell
docker compose up -d
python -m pip install -e ".[dev]"
copy .env.example .env
python scripts/ingest_corpus.py --chunker fixed --chunk-size 512 --chunk-overlap 64
python scripts/ingest_corpus.py --chunker heading --chunk-size 1024 --chunk-overlap 200
pytest
python scripts/run_experiments.py
python scripts/run_experiments.py --chunker heading --chunk-size 1024 --chunk-overlap 200
```

`pytest` skips tests marked `live` (a real database and the local embedding model). `python scripts/validate_gold.py` checks `evals/dataset/questions.jsonl` against the normalized corpus.

`POST /ask` also needs `GEMINI_API_KEY` in `.env`. A full 31-question generation run does not fit the free tier for `gemini-3.8-flash` (20 requests per day). This README does not report generation scores. Cached replies live in `.llm_cache/` and are not committed.

Do not re-run heading ingest at 512/64 if you want to keep the published baseline. That index id does not record the later orphan-heading change, so a new ingest would delete those chunks.

Raw and normalized WPI text (`data/raw/`, `data/processed/`) stay on disk only. `.env` stays local. Both are gitignored: the corpus is not relicensed into this repo, and the API key is not a source file. The committed manifest, fetch script, and normalizer are enough to rebuild the text. `evals/dataset/labeling_inbox.md` and `.llm_cache/` are gitignored for the same reason. They hold copied passages and model replies.
