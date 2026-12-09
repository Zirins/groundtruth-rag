"""Summarize saved retrieval runs from evals/results/*.json into Markdown tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = ROOT_DIR / "evals" / "results"


def load_real_runs(results_dir: Path = DEFAULT_RESULTS_DIR) -> list[dict[str, Any]]:
    """Load saved run JSONs with at least 1 evaluated question (ignoring empty smoke runs)."""
    if not results_dir.exists():
        return []
    runs: list[dict[str, Any]] = []
    for path in sorted(results_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        metrics = data.get("metrics") or {}
        ans = int(metrics.get("answerable_count", 0))
        unans = int(metrics.get("unanswerable_count", 0))
        if ans + unans <= 0:
            continue
        runs.append(data)

    runs.sort(
        key=lambda r: (
            str(r.get("split", "")),
            str(r.get("chunker", "")),
            str(r.get("retrieval_mode") or r.get("config", {}).get("retrieval_mode", "")),
            int(r.get("top_k", 0)),
            str(r.get("timestamp", "")),
        )
    )
    return runs


def _fmt_score_mean(score_block: dict[str, Any] | None) -> str:
    if not score_block or score_block.get("mean") is None:
        return "n/a (n=0)"
    return f"{score_block['mean']:.3f} (n={score_block['n']})"


def render_summary_markdown(runs: list[dict[str, Any]]) -> str:
    """Render README-ready Markdown tables from saved runs (never placeholder numbers)."""
    if not runs:
        return "No real evaluation runs found in evals/results/ yet."

    lines = [
        "### Retrieval Runs Summary",
        "",
        "| Config | Split | Chunker | Mode | k | n (ans/unans) | Recall@k | MRR | Top-1 Score (Ans) | Top-1 Score (Unans) |",
        "|---|---|---|---|---:|---|---:|---:|---|---|",
    ]

    for run in runs:
        cfg_hash = str(run.get("config_hash", ""))
        split = str(run.get("split", ""))
        chunker = str(run.get("chunker", ""))
        mode = str(run.get("retrieval_mode") or run.get("config", {}).get("retrieval_mode", "dense"))
        k = int(run.get("top_k", 0))
        metrics = run["metrics"]
        n_ans = int(metrics.get("answerable_count", 0))
        n_unans = int(metrics.get("unanswerable_count", 0))
        rec_k = (metrics.get("recall") or {}).get(f"recall@{k}")
        if rec_k:
            rec_str = f"{rec_k['hits']}/{rec_k['total']} ({rec_k['rate'] * 100:.1f}%)"
        else:
            rec_str = "n/a"
        mrr_val = float(metrics.get("mrr", 0.0))
        top1 = metrics.get("top1_score") or {}
        ans_top1 = _fmt_score_mean(top1.get("answerable"))
        unans_top1 = _fmt_score_mean(top1.get("unanswerable"))
        lines.append(
            f"| `{cfg_hash}` | {split} | {chunker} | {mode} | {k} | "
            f"{n_ans + n_unans} ({n_ans}/{n_unans}) | {rec_str} | {mrr_val:.4f} (n={n_ans}) | "
            f"{ans_top1} | {unans_top1} |"
        )

    lines.extend([
        "",
        "### Per-Category Breakdown",
        "",
        "| Config | Chunker | Mode | k | Category | n | Recall@k | MRR | Mean Top-1 Score |",
        "|---|---|---|---:|---|---:|---:|---:|---|",
    ])

    for run in runs:
        cfg_hash = str(run.get("config_hash", ""))
        chunker = str(run.get("chunker", ""))
        mode = str(run.get("retrieval_mode") or run.get("config", {}).get("retrieval_mode", "dense"))
        k = int(run.get("top_k", 0))
        by_cat = (run["metrics"].get("by_category") or {})
        for cat, stats in sorted(by_cat.items()):
            n_cat = int(stats.get("n", 0))
            top1_str = _fmt_score_mean(stats.get("top1_score"))
            if stats.get("answerable") is True:
                rec_k = (stats.get("recall") or {}).get(f"recall@{k}")
                rec_str = (
                    f"{rec_k['hits']}/{rec_k['total']} ({rec_k['rate'] * 100:.1f}%)"
                    if rec_k
                    else "n/a"
                )
                mrr_str = f"{float(stats.get('mrr', 0.0)):.4f} (n={n_cat})"
            else:
                rec_str = "n/a (unanswerable)"
                mrr_str = "n/a"
            lines.append(
                f"| `{cfg_hash}` | {chunker} | {mode} | {k} | {cat} | {n_cat} | "
                f"{rec_str} | {mrr_str} | {top1_str} |"
            )

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize saved retrieval runs into Markdown tables.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args(argv)

    runs = load_real_runs(args.results_dir)
    print(render_summary_markdown(runs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
