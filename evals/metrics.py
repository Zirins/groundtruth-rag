"""Pure retrieval evaluation metrics using the group AND/OR span-coverage rule."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any


def span_covered_by_chunk(
    span: dict[str, Any],
    chunk: dict[str, Any],
    *,
    overlap_threshold: float = 0.8,
) -> bool:
    """Return True if chunk covers span (full containment or >= overlap_threshold of span)."""
    if span["doc_id"] != chunk["doc_id"]:
        return False
    s_start = int(span["char_start"])
    s_end = int(span["char_end"])
    c_start = int(chunk["char_start"])
    c_end = int(chunk["char_end"])
    span_len = s_end - s_start
    if span_len <= 0:
        return False
    if c_start <= s_start and c_end >= s_end:
        return True
    overlap = max(0, min(s_end, c_end) - max(s_start, c_start))
    return (overlap / span_len) >= overlap_threshold


def is_retrieval_hit(
    gold_spans: Sequence[dict[str, Any]],
    retrieved_chunks: Sequence[dict[str, Any]],
    *,
    overlap_threshold: float = 0.8,
) -> bool:
    """Hit iff every span of at least one group is covered by retrieved_chunks."""
    if not gold_spans or not retrieved_chunks:
        return False

    by_group: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for span in gold_spans:
        by_group[int(span.get("group", 0))].append(span)

    for group_spans in by_group.values():
        if all(
            any(
                span_covered_by_chunk(span, chunk, overlap_threshold=overlap_threshold)
                for chunk in retrieved_chunks
            )
            for span in group_spans
        ):
            return True
    return False


def first_hit_rank(
    gold_spans: Sequence[dict[str, Any]],
    retrieved_chunks: Sequence[dict[str, Any]],
    *,
    overlap_threshold: float = 0.8,
) -> int | None:
    """Smallest 1-based rank r where retrieved_chunks[:r] achieves a hit, else None."""
    for rank in range(1, len(retrieved_chunks) + 1):
        if is_retrieval_hit(
            gold_spans,
            retrieved_chunks[:rank],
            overlap_threshold=overlap_threshold,
        ):
            return rank
    return None


def _extract_top1_score(row: dict[str, Any]) -> float | None:
    if "top1_score" in row and row["top1_score"] is not None:
        return float(row["top1_score"])
    retrieved = row.get("retrieved") or []
    if retrieved and "score" in retrieved[0] and retrieved[0]["score"] is not None:
        return float(retrieved[0]["score"])
    return None


def _summarize_scores(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    scores = [s for r in rows if (s := _extract_top1_score(r)) is not None]
    mean = round(sum(scores) / len(scores), 6) if scores else None
    return {"n": len(scores), "total": len(rows), "mean": mean}


def _compute_answerable_block(
    rows: Sequence[dict[str, Any]],
    *,
    ks: Sequence[int],
    overlap_threshold: float,
) -> dict[str, Any]:
    total = len(rows)
    ranks: list[int | None] = [
        first_hit_rank(
            row.get("gold_spans", []),
            row.get("retrieved", []),
            overlap_threshold=overlap_threshold,
        )
        for row in rows
    ]
    recall_at_k: dict[str, dict[str, Any]] = {}
    for k in ks:
        hits = sum(1 for r in ranks if r is not None and r <= k)
        rate = round(hits / total, 4) if total > 0 else 0.0
        recall_at_k[f"recall@{k}"] = {"hits": hits, "total": total, "rate": rate}
    mrr = (
        round(sum((1.0 / r) for r in ranks if r is not None) / total, 4)
        if total > 0
        else 0.0
    )
    return {
        "n": total,
        "recall": recall_at_k,
        "mrr": mrr,
        "top1_score": _summarize_scores(rows),
    }


def compute_retrieval_metrics(
    per_question_results: Sequence[dict[str, Any]],
    *,
    ks: Sequence[int] = (1, 3, 5),
    overlap_threshold: float = 0.8,
) -> dict[str, Any]:
    """Compute Recall@k, MRR, per-category breakdown, and mean top-1 scores (ans vs unans)."""
    answerable_rows = [r for r in per_question_results if r.get("answerable") is True]
    unanswerable_rows = [r for r in per_question_results if r.get("answerable") is False]

    overall_ans = _compute_answerable_block(
        answerable_rows,
        ks=ks,
        overlap_threshold=overlap_threshold,
    )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_question_results:
        cat = str(row.get("category") or "uncategorized")
        grouped[cat].append(row)

    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted(grouped.keys()):
        cat_rows = grouped[cat]
        if all(r.get("answerable") is True for r in cat_rows):
            by_category[cat] = {
                "answerable": True,
                **_compute_answerable_block(cat_rows, ks=ks, overlap_threshold=overlap_threshold),
            }
        else:
            by_category[cat] = {
                "answerable": False,
                "n": len(cat_rows),
                "top1_score": _summarize_scores(cat_rows),
            }

    return {
        "answerable_count": len(answerable_rows),
        "unanswerable_count": len(unanswerable_rows),
        "recall": overall_ans["recall"],
        "mrr": overall_ans["mrr"],
        "top1_score": {
            "answerable": overall_ans["top1_score"],
            "unanswerable": _summarize_scores(unanswerable_rows),
        },
        "by_category": by_category,
    }
