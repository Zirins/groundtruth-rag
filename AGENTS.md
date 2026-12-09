# Agent Instructions (`groundtruth-rag`)

## Mandatory Rules

1. **Read `PROJECT_SPEC.md` first** before writing or modifying any code.
2. **Never write eval questions, gold passages, or reference answers.** Benson writes the eval set himself (`evals/dataset/questions.jsonl`).
3. **Use `verification-before-completion`** before claiming any step is done: run the relevant checks/tests after your final edit and report only directly observed output.
4. **No LangChain or LlamaIndex** in the core pipeline. Check current docs and pin versions at install time. Ask before adding any dependency not in `PROJECT_SPEC.md`.
5. **No secrets or raw/processed WPI corpus files in git.** Keep `.env`, `data/raw/`, and `data/processed/` untracked.
6. **Git discipline:** Small, logical commits; do not push without approval.

## Windows PowerShell Commands

Start PostgreSQL (`pgvector`):
```powershell
docker compose up -d
```

Stop PostgreSQL:
```powershell
docker compose down
```

Run tests:
```powershell
pytest
```

Run lint:
```powershell
ruff check .
```

Run local labeling UI (`127.0.0.1` only):
```powershell
python scripts/label_tool.py
```

Validate gold dataset:
```powershell
python scripts/validate_gold.py
```
