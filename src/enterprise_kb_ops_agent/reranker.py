from __future__ import annotations

from .logging_setup import get_logger
from .models import RetrievedChunk

logger = get_logger(__name__)


def rerank(
    query: str,
    candidates: list[RetrievedChunk],
    top_k: int = 5,
    enabled: bool = False,
) -> list[RetrievedChunk]:
    if not enabled or len(candidates) <= 1:
        return candidates[:top_k]

    try:
        scored = sorted(
            candidates,
            key=lambda item: (
                                     item.similarity or 0.0
                             ) + (item.bm25_score or 0.0) * 0.01,
            reverse=True,
        )
        for item in scored:
            item.rerank_score = float(
                (item.similarity or 0.0) + (item.bm25_score
                                            or 0.0) * 0.01,
            )
        return scored[:top_k]
    except Exception as exc:
        logger.error("rerank_failed_fallback", error=str(exc))
        return candidates[:top_k]
