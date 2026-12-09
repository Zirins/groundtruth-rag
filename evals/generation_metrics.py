"""Deterministic abstention and citation metrics. No model calls."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return round(numerator / denominator, 4)


def _block(numerator: int, denominator: int, *, numerator_key: str) -> dict[str, Any]:
    return {numerator_key: numerator, "total": denominator, "rate": _rate(numerator, denominator)}


def compute_generation_metrics(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Score abstention, citation validity, and gold-doc citations.

    A citation list is valid when every cited doc_id was in that question's retrieved
    top-k. An empty list is valid. An answerable question is a gold-doc citation hit
    when at least one citation is a gold doc_id.
    """
    unanswerable = [row for row in rows if row.get("answerable") is not True]
    answerable = [row for row in rows if row.get("answerable") is True]

    def abstained_count(group: Sequence[dict[str, Any]]) -> int:
        return sum(1 for row in group if row.get("abstained") is True)

    by_category: dict[str, Any] = {}
    for category in ("unanswerable_near_miss", "unanswerable_out_of_scope"):
        group = [row for row in unanswerable if row.get("category") == category]
        by_category[category] = _block(abstained_count(group), len(group), numerator_key="abstained")

    false_abstentions = abstained_count(answerable)
    responded = len(answerable) - false_abstentions

    valid = 0
    for row in rows:
        retrieved = set(row.get("retrieved_doc_ids") or [])
        citations = row.get("citations") or []
        if all(doc_id in retrieved for doc_id in citations):
            valid += 1

    gold_hits = 0
    for row in answerable:
        gold = set(row.get("gold_doc_ids") or [])
        citations = set(row.get("citations") or [])
        if gold & citations:
            gold_hits += 1

    return {
        "unanswerable_abstention": {
            "overall": _block(abstained_count(unanswerable), len(unanswerable), numerator_key="abstained"),
            **by_category,
        },
        "answerable_response": {
            "responded": responded,
            "total": len(answerable),
            "rate": _rate(responded, len(answerable)),
            "false_abstention_count": false_abstentions,
        },
        "citation_validity": _block(valid, len(rows), numerator_key="valid"),
        "gold_doc_citation": _block(gold_hits, len(answerable), numerator_key="hits"),
    }
