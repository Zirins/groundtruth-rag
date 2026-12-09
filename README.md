# groundtruth-rag

A RAG question-answering system built around a hand-labeled evaluation harness, retrieval experiments (vector, hybrid RRF, cross-encoder reranking), and reproducible failure analysis.

Unofficial project, not affiliated with WPI.

## Local Labeling Tool (Windows PowerShell)

Launch the localhost-only labeling UI (`http://127.0.0.1:8765/`):
```powershell
python scripts/label_tool.py
```

Validate `evals/dataset/questions.jsonl` against `data/processed/` and `data/manifest.json`:
```powershell
python scripts/validate_gold.py
```
