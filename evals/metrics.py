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


def compute_retrieval_metrics(
    per_question_results: Sequence[dict[str, Any]],
    *,
    ks: Sequence[int] = (1, 3, 5),
    overlap_threshold: float = 0.8,
) -> dict[str, Any]:
    """Compute Recall@k and MRR on answerable rows; report unanswerable count separately."""
    answerable_rows = [r for r in per_question_results if r.get("answerable") is True]
    unanswerable_rows = [r for r in per_question_results if r.get("answerable") is False]

    total_ans = len(answerable_rows)
    recall_at_k: dict[str, dict[str, Any]] = {}
    ranks: list[int | None] = [
        first_hit_rank(
            row.get("gold_spans", []),
            row.get("retrieved", []),
            overlap_threshold=overlap_threshold,
        )
        for row in answerable_rows
    ]

    for k in ks:
        hits = sum(1 for r in ranks if r is not None and r <= k)
        rate = round(hits / total_ans, 4) if total_ans > 0 else 0.0
        recall_at_k[f"recall@{k}"] = {"hits": hits, "total": total_ans, "rate": rate}

    mrr = (
        round(sum((1.0 / r) for r in ranks if r is not None) / total_ans, 4)
        if total_ans > 0
        else 0.0
    )

    return {
        "answerable_count": total_ans,
        "unanswerable_count": len(unanswerable_rows),
        "recall": recall_at_k,
        "mrr": mrr,
    }
