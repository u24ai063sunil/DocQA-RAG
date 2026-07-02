"""
Redis-backed response caching for the RAG pipeline.

Design notes:
- Implements the "cache-aside" pattern: the caller checks the cache first,
  and on a miss, computes the answer and writes it back with a TTL. Redis
  itself has no idea a RAG chain exists — this keeps caching a pure
  cross-cutting concern, not entangled with rag/chain.py's logic.
- Cache key is a hash of the *normalized* question text (lowercased,
  whitespace-collapsed) rather than the raw string. Two users asking
  "What is the refund policy?" and "what is the refund policy?" should
  hit the same cache entry — treating them as different keys would waste
  cache capacity and silently reduce the hit rate.
- This is an EXACT-match cache, not semantic. "What's the refund policy?"
  and "Tell me about refunds" are semantically identical but would miss
  here. A semantic cache (embedding similarity lookup before falling back
  to exact match) is called out as a stretch goal in the README — good
  to have on hand as a "how would you improve this" answer.
- TTL-based expiry (not manual invalidation) is deliberate: if underlying
  documents change, a manual cache-bust would need to track which cached
  answers depended on which documents — complex for a resume project.
  TTL is the pragmatic tradeoff: staleness window bounded by
  settings.cache_ttl_seconds, in exchange for much simpler invalidation
  logic.
"""

import hashlib
import json
import re
from functools import lru_cache

import redis

from config import get_settings
from rag.chain import Citation, RAGResponse


class CacheManager:
    """Wraps a Redis client with cache-aside get/set for RAG query responses."""

    def __init__(self) -> None:
        settings = get_settings()
        self._client = redis.from_url(settings.redis_url, decode_responses=True)
        self._ttl = settings.cache_ttl_seconds

    @staticmethod
    def _normalize(question: str) -> str:
        """Lowercase + collapse whitespace so near-identical questions share a cache key."""
        return re.sub(r"\s+", " ", question.strip().lower())

    def _make_key(self, question: str, top_k: int) -> str:
        normalized = self._normalize(question)
        # Hash rather than using the raw string as the Redis key: keeps key
        # length bounded regardless of question length, and avoids any
        # character-escaping concerns with Redis key syntax.
        digest = hashlib.sha256(f"{normalized}:{top_k}".encode()).hexdigest()
        return f"rag:query:{digest}"

    def get(self, question: str, top_k: int) -> RAGResponse | None:
        """
        Look up a cached answer for this (question, top_k) pair.

        Returns None on a cache miss OR if Redis is unreachable — caching
        is a performance optimization, not a correctness dependency, so a
        Redis outage should degrade to "always recompute," never crash
        the request path.
        """
        key = self._make_key(question, top_k)
        try:
            raw = self._client.get(key)
        except redis.RedisError:
            return None

        if raw is None:
            return None

        data = json.loads(raw)
        citations = [Citation(**c) for c in data["citations"]]
        return RAGResponse(answer=data["answer"], citations=citations)

    def set(self, question: str, top_k: int, response: RAGResponse) -> None:
        """Persist a computed answer to cache, best-effort (failures are swallowed)."""
        key = self._make_key(question, top_k)
        payload = json.dumps(
            {
                "answer": response.answer,
                "citations": [
                    {
                        "source_filename": c.source_filename,
                        "doc_id": c.doc_id,
                        "chunk_index": c.chunk_index,
                        "excerpt": c.excerpt,
                    }
                    for c in response.citations
                ],
            }
        )
        try:
            self._client.set(key, payload, ex=self._ttl)
        except redis.RedisError:
            # Same reasoning as get(): a failed cache write should never
            # fail the user-facing request. Log in production; swallow here.
            pass


@lru_cache
def get_cache_manager() -> CacheManager:
    """Cached singleton accessor — one Redis connection pool per process."""
    return CacheManager()